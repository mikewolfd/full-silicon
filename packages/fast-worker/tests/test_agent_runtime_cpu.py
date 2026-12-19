"""Unit and integration tests for fast_worker.agent (pull worker & service units).

Pure CPU tests using Python 3.12+ stdlib + pytest only (zero MLX, numpy, or
fast_shared imports).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import fcntl
import hashlib
import http.server
import json
import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from fast_worker.agent import (
    AgentConfig,
    WorkerAgent,
    _probe_git_state,
    default_service_path,
    derive_node_id,
    discover_cached_weights,
    render_launchd_plist,
    render_systemd_unit,
)
from fast_worker.eviction import EvictionResult, IdleEvictHttpHook
from fast_worker.executor import ExecutionReceipt, ExecutionSpec, JobExecutor
from fast_worker.legacy_lock import (
    DEFAULT_M4_LOCK_PATH,
    DEFAULT_M5_LOCK_PATH,
    LegacyLockBusyError,
)
from fast_worker.models import (
    RECEIPT_SCHEMA_VERSION,
    BurdenState,
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    Profile,
    QueueConfig,
    QuiesceMode,
    WorkloadClass,
)
from fast_worker.placement import PlacementPlan
from fast_worker.protocol import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimResult,
    ClusterStatus,
    CoordinatorClient,
    FencingAbortError,
    GcResult,
    LeaseHeartbeatResult,
    LogChunk,
    NotFoundError,
    SubmitJobResult,
    ValidationError,
)
from fast_worker.quiescence import ContenderProcess, QuiescenceReport
from fast_worker.store import StateStore
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile, ProcessInfo


# ---------------------------------------------------------------------------
# Test Helpers & Fakes
# ---------------------------------------------------------------------------


def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 5.0,
    interval: float = 0.02,
    message: str = "condition timed out",
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    assert predicate(), message


def _wait_for_two_burden_ticks(agent: WorkerAgent, job_id: str) -> None:
    def ticks() -> int:
        with agent._state_lock:
            entry = agent._active_jobs.get(job_id)
            return entry.during_total_ticks if entry is not None else 0

    start = ticks()
    _wait_until(lambda: ticks() >= start + 2, message=f"Missing burden samples for {job_id}")


class FakeProbe:
    """Thread-safe configurable TelemetryProbe double."""

    def __init__(
        self,
        *,
        hw: HostHardwareProfile | None = None,
        sample: HostBurdenSample | None = None,
        processes: list[ProcessInfo] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.hw = hw or HostHardwareProfile(
            os="darwin",
            arch="arm64",
            hostname="studio-node.local",
            node_id="studio-node",
            brand="Apple M4 Max",
            chip_family="M4 Max",
            hw_model="Mac16,5",
            mem_gb=64.0,
            cpu_cores=16,
            perf_cores=12,
            eff_cores=4,
            has_eff_cores=True,
            gpu_cores=40,
            has_nax=False,
            ane_cores=16,
            os_version="15.0",
            has_weights=["model-a"],
        )
        self._sample = sample or HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=32.0,
            total_mem_gb=64.0,
            swap_used_mib=100.0,
            swap_total_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
            gpu_cltm_clamped_frac=0.0,
        )
        self._processes: list[ProcessInfo] = list(processes or ())

    def set_sample(self, sample: HostBurdenSample) -> None:
        with self._lock:
            self._sample = sample

    def update_sample(self, **kwargs: Any) -> None:
        with self._lock:
            self._sample = replace(self._sample, timestamp=time.time(), **kwargs)

    def set_processes(self, procs: list[ProcessInfo]) -> None:
        with self._lock:
            self._processes = list(procs)

    def probe_hardware(self) -> HostHardwareProfile:
        return self.hw

    def sample_burden(self) -> HostBurdenSample:
        with self._lock:
            return replace(self._sample, timestamp=time.time())

    def list_pgrp_pids(self, pgid: int) -> list[int]:
        return []

    def read_pgrp_footprint_mib(self, pgid: int) -> float:
        return 0.0

    def list_processes(self) -> list[ProcessInfo]:
        with self._lock:
            return list(self._processes)


class FakeCoordinatorClient:
    """Thread-safe mock CoordinatorClient conforming to protocol.CoordinatorClient."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.nodes: dict[str, NodeRecord] = {}
        self.jobs: dict[str, JobRecord] = {}
        self.register_calls: list[tuple[str, NodeCapabilities, NodeConfig | None]] = []
        self.node_heartbeats: list[tuple[str, NodeTelemetry]] = []
        self.claim_calls: list[tuple[str, NodeTelemetry | None]] = []
        self.job_heartbeats: list[tuple[str, str, int]] = []
        self.releases: list[tuple[str, str, int, str]] = []
        self.completions: list[dict[str, Any]] = []
        self.log_chunks: dict[str, list[bytes]] = {}
        self.log_timestamps: dict[str, list[float]] = {}
        self.complete_timestamps: dict[str, float] = {}
        self.uploaded_artifacts: list[tuple[str, str, bytes]] = []

        self.claim_handler: Callable[[str, float, NodeTelemetry | None], ClaimResult] | None = None
        self.heartbeat_node_handler: Callable[[str, NodeTelemetry], NodeRecord] | None = None
        self.heartbeat_job_handler: (
            Callable[[str, str, int, float], LeaseHeartbeatResult] | None
        ) = None

    def health(self) -> dict[str, Any]:
        return {"ok": True, "service": "fast-worker", "api_version": "v1"}

    def status(
        self,
        *,
        include_why: bool = False,
        include_terminal: bool = False,
        queue: str | None = None,
        tag: str | None = None,
        limit: int = 100,
    ) -> ClusterStatus:
        with self.lock:
            return ClusterStatus(
                nodes=list(self.nodes.values()),
                queues=[],
                jobs=list(self.jobs.values()),
                server_time=time.time(),
            )

    def register_node(
        self,
        node_id: str,
        caps: NodeCapabilities,
        *,
        config: NodeConfig | None = None,
        telemetry: NodeTelemetry | None = None,
    ) -> NodeRecord:
        with self.lock:
            self.register_calls.append((node_id, caps, config))
            rec = NodeRecord(
                node_id=node_id,
                caps=caps,
                config=config or NodeConfig(),
                telemetry=telemetry or NodeTelemetry(),
                status="online",
                registered_at=time.time(),
                last_heartbeat_at=time.time(),
            )
            self.nodes[node_id] = rec
            return rec

    def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
        with self.lock:
            self.node_heartbeats.append((node_id, telemetry))
            handler = self.heartbeat_node_handler
        if handler is not None:
            return handler(node_id, telemetry)
        with self.lock:
            rec = self.nodes.get(node_id)
            if rec is None:
                raise NotFoundError(f"node {node_id!r} not found")
            rec.telemetry = telemetry
            rec.last_heartbeat_at = time.time()
            return rec

    def list_nodes(self) -> list[NodeRecord]:
        with self.lock:
            return list(self.nodes.values())

    def update_node(self, node_id: str, updates: dict[str, Any]) -> NodeRecord:
        with self.lock:
            rec = self.nodes[node_id]
            for key, val in updates.items():
                setattr(rec.config, key, val)
            return rec

    def list_queues(self) -> list[QueueConfig]:
        return []

    def upsert_queue(self, config: QueueConfig) -> QueueConfig:
        return config

    def update_queue(self, name: str, updates: dict[str, Any]) -> QueueConfig:
        return QueueConfig(name=name)

    def submit_job(self, spec: JobSpec) -> JobRecord:
        with self.lock:
            jid = f"job-{len(self.jobs) + 1}"
            rec = JobRecord(job_id=jid, spec=spec, state=JobState.QUEUED, enqueued_at=time.time())
            self.jobs[jid] = rec
            return rec

    def submit_job_result(self, spec: JobSpec) -> SubmitJobResult:
        return SubmitJobResult(job=self.submit_job(spec), deduped=False)

    def list_jobs(
        self,
        *,
        state: str | None = None,
        queue: str | None = None,
        node_id: str | None = None,
        group: str | None = None,
        tag: str | None = None,
        include_terminal: bool = True,
        limit: int = 100,
    ) -> list[JobRecord]:
        with self.lock:
            jobs = list(self.jobs.values())
            if tag is not None:
                jobs = [j for j in jobs if tag in j.tags]
            return jobs

    def gc(
        self,
        *,
        older_than_sec: float = 7.0 * 86400.0,
        dry_run: bool = False,
        vacuum: bool = False,
    ) -> GcResult:
        return GcResult(
            dry_run=dry_run,
            older_than_sec=older_than_sec,
            vacuumed=bool(vacuum and not dry_run),
        )

    def get_job(self, job_id: str) -> JobRecord:
        with self.lock:
            rec = self.jobs.get(job_id)
            if rec is None:
                raise NotFoundError(f"job {job_id!r} not found")
            return rec

    def tune_job(self, job_id: str, updates: dict[str, Any]) -> JobRecord:
        return self.get_job(job_id)

    def cancel_job(self, job_id: str, *, reason: str | None = None) -> JobRecord:
        rec = self.get_job(job_id)
        rec.cancel_requested = True
        return rec

    def claim_job(
        self,
        node_id: str,
        *,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        telemetry: NodeTelemetry | None = None,
    ) -> ClaimResult:
        with self.lock:
            self.claim_calls.append((node_id, telemetry))
            handler = self.claim_handler
        if handler is not None:
            return handler(node_id, lease_ttl_sec, telemetry)
        return ClaimResult(job=None, retry_after_sec=0.05)

    def heartbeat_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
    ) -> LeaseHeartbeatResult:
        with self.lock:
            self.job_heartbeats.append((job_id, node_id, fencing_token))
            handler = self.heartbeat_job_handler
        if handler is not None:
            return handler(job_id, node_id, fencing_token, lease_ttl_sec)
        return LeaseHeartbeatResult(
            abort=False,
            cancel_requested=False,
            lease_expires_at=time.time() + lease_ttl_sec,
        )

    def release_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        reason: str = "external_flock_busy",
    ) -> JobRecord:
        with self.lock:
            self.releases.append((job_id, node_id, fencing_token, reason))
            rec = self.jobs.get(job_id)
            if rec is None:
                rec = JobRecord(
                    job_id=job_id,
                    spec=JobSpec(cmd=["true"]),
                    state=JobState.QUEUED,
                )
            else:
                rec.state = JobState.QUEUED
                rec.attempts = max(0, rec.attempts - 1)
                rec.node_id = None
            return rec

    def complete_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        state: JobState | str,
        exit_code: int | None = None,
        failure_reason: str | None = None,
        receipt: dict[str, Any] | JobReceipt | None = None,
        artifact_ids: list[str] | None = None,
    ) -> JobRecord:
        with self.lock:
            receipt_dict = receipt.to_dict() if isinstance(receipt, JobReceipt) else receipt
            self.complete_timestamps[job_id] = time.monotonic()
            self.completions.append(
                {
                    "job_id": job_id,
                    "node_id": node_id,
                    "fencing_token": fencing_token,
                    "state": str(state),
                    "exit_code": exit_code,
                    "failure_reason": failure_reason,
                    "receipt": receipt_dict,
                    "artifact_ids": list(artifact_ids or ()),
                }
            )
            rec = self.jobs.get(job_id)
            if rec is None:
                rec = JobRecord(
                    job_id=job_id,
                    spec=JobSpec(cmd=["true"]),
                    state=JobState(str(state)),
                )
            else:
                rec.state = JobState(str(state))
                rec.exit_code = exit_code
                rec.failure_reason = failure_reason
                rec.receipt = dict(receipt_dict) if receipt_dict is not None else None
                rec.artifact_ids = list(artifact_ids or ())
            return rec

    def append_job_logs(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        data: bytes | str,
    ) -> dict[str, Any]:
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        with self.lock:
            self.log_chunks.setdefault(job_id, []).append(raw)
            self.log_timestamps.setdefault(job_id, []).append(time.monotonic())
            total = sum(len(c) for c in self.log_chunks[job_id])
        return {"ok": True, "next_offset": total, "truncated": False}

    def read_job_logs(
        self,
        job_id: str,
        *,
        offset: int = 0,
        limit: int = 65536,
        wait_ms: int = 0,
    ) -> LogChunk:
        with self.lock:
            raw = b"".join(self.log_chunks.get(job_id, []))
        sliced = raw[offset : offset + limit]
        return LogChunk(
            offset=offset,
            next_offset=offset + len(sliced),
            data=sliced.decode("utf-8", errors="replace"),
            eof=True,
            truncated=False,
        )

    def upload_bundle(self, data: bytes, *, sha256: str | None = None) -> dict[str, Any]:
        return {"bundle_id": sha256 or "0" * 64, "sha256": sha256 or "0" * 64, "size_bytes": len(data)}

    def download_bundle(self, bundle_id: str) -> bytes:
        return b""

    def upload_artifact(
        self,
        job_id: str,
        name: str,
        data: bytes,
        *,
        node_id: str,
        fencing_token: int,
    ) -> dict[str, Any]:
        with self.lock:
            self.uploaded_artifacts.append((job_id, name, data))
        return {"job_id": job_id, "name": name, "size_bytes": len(data), "sha256": "0" * 64}

    def download_artifact(self, job_id: str, name: str) -> bytes:
        return b""


class MockHandle:
    """Deterministic RunningProcessHandle double with pause/demote/cancel tracking."""

    def __init__(
        self,
        spec: ExecutionSpec,
        *,
        pgid: int,
        finish_event: threading.Event | None = None,
        exit_code: int = 0,
        pinned_cores: list[int] | None = None,
    ) -> None:
        self.spec = spec
        self._pgid = pgid
        self._finish_event = finish_event or threading.Event()
        self._exit_code = exit_code
        self._plan = PlacementPlan(
            effective_tier=spec.placement.core_tier,
            preexec_affinity=pinned_cores,
        )
        self._lock = threading.Lock()
        self._running = True
        self._paused = False
        self._demoted = False
        self.pause_calls = 0
        self.resume_calls = 0
        self.demote_calls = 0
        self.promote_calls = 0
        self.cancel_reasons: list[str] = []
        self._started_at = time.time()
        self._started_mono = time.monotonic()

    @property
    def job_id(self) -> str:
        return self.spec.job_id

    @property
    def pid(self) -> int:
        return self._pgid

    @property
    def pgid(self) -> int:
        return self._pgid

    @property
    def plan(self) -> PlacementPlan:
        return self._plan

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def is_demoted(self) -> bool:
        with self._lock:
            return self._demoted

    def demote(self) -> list[int]:
        if not self.spec.demotable:
            raise RuntimeError(f"Job {self.spec.job_id} is not demotable")
        with self._lock:
            if not self._running:
                return []
            self._demoted = True
            self.demote_calls += 1
            return [self._pgid]

    def promote(self) -> list[int]:
        with self._lock:
            if not self._running:
                return []
            self._demoted = False
            self.promote_calls += 1
            return [self._pgid]

    def pause(self) -> bool:
        if not (self.spec.pausable or getattr(self.spec, "gpu_pausable", False)):
            raise RuntimeError(f"Job {self.spec.job_id} is not pausable")
        with self._lock:
            if not self._running:
                return False
            self._paused = True
            self.pause_calls += 1
            return True

    def resume(self) -> bool:
        with self._lock:
            if not self._running:
                return False
            self._paused = False
            self.resume_calls += 1
            return True

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            self.cancel_reasons.append(reason)
        self._finish_event.set()

    def finish(self) -> None:
        self._finish_event.set()

    def wait(self, timeout: float | None = None) -> ExecutionReceipt:
        done = self._finish_event.wait(timeout=timeout)
        if not done:
            raise TimeoutError(f"MockHandle({self.spec.job_id}) wait timed out")
        with self._lock:
            self._running = False
            self._paused = False
            self._demoted = False
            cancelled = bool(self.cancel_reasons)
            reason = self.cancel_reasons[0] if cancelled else None
            demoted_count = self.demote_calls
            paused_count = self.pause_calls
        state = "cancelled" if cancelled else ("succeeded" if self._exit_code == 0 else "failed")
        return ExecutionReceipt(
            schema_version=RECEIPT_SCHEMA_VERSION,
            job_id=self.spec.job_id,
            state=state,
            exit_code=None if cancelled else self._exit_code,
            failure_reason=reason,
            started_at=self._started_at,
            finished_at=time.time(),
            duration_s=max(0.0, time.monotonic() - self._started_mono),
            peak_pgrp_footprint_mib=12.5,
            end_pgrp_footprint_mib=8.0,
            placement_tier=self._plan.effective_tier,
            legacy_lock_path=self.spec.legacy_lock_path,
            demoted_count=demoted_count,
            paused_count=paused_count,
        )


class MockExecutor:
    """Executor double returning controllable MockHandle instances per job_id."""

    def __init__(
        self,
        *,
        on_launch: Callable[[ExecutionSpec], MockHandle] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._next_pgid = 50_000
        self.handles: dict[str, MockHandle] = {}
        self.specs: dict[str, ExecutionSpec] = {}
        self.finish_events: dict[str, threading.Event] = {}
        self._on_launch = on_launch

    def launch(self, spec: ExecutionSpec) -> MockHandle:
        with self._lock:
            self.specs[spec.job_id] = spec
            if self._on_launch is not None:
                handle = self._on_launch(spec)
            else:
                pgid = self._next_pgid
                self._next_pgid += 1
                ev = self.finish_events.setdefault(spec.job_id, threading.Event())
                handle = MockHandle(spec, pgid=pgid, finish_event=ev)
            self.handles[spec.job_id] = handle
            return handle


def _make_job(
    job_id: str,
    *,
    profile: Profile = Profile.CPU,
    cmd: list[str] | None = None,
    fencing_token: int = 1,
    attempts: int = 1,
    **overrides: Any,
) -> JobRecord:
    spec = JobSpec.from_profile(profile, cmd or [sys.executable, "-c", "print('ok')"], **overrides)
    now = time.time()
    return JobRecord(
        job_id=job_id,
        spec=spec,
        state=JobState.RUNNING,
        created_at=now - 1.0,
        enqueued_at=now - 0.5,
        started_at=now,
        fencing_token=fencing_token,
        attempts=attempts,
    )


def _start_mock_evict_server(
    responses: list[dict[str, Any]],
) -> tuple[http.server.ThreadingHTTPServer, str, list[str]]:
    """Run a tiny local HTTP server exposing /v1/lifecycle/evict and /v1/lifecycle."""
    calls: list[str] = []
    idx_lock = threading.Lock()
    state = {"idx": 0}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _reply(self) -> None:
            with idx_lock:
                calls.append(f"{self.command} {self.path}")
                pos = min(state["idx"], len(responses) - 1)
                payload = responses[pos]
                if self.command == "POST":
                    state["idx"] += 1
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length > 0:
                self.rfile.read(length)
            self._reply()

        def do_GET(self) -> None:  # noqa: N802
            self._reply()

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{port}", calls


# ---------------------------------------------------------------------------
# 1. Deterministic node_id, Boot Probe, Legacy Lock Auto-Resolution & Zero Deps
# ---------------------------------------------------------------------------


def test_derive_node_id_and_boot_probe_auto_lock(tmp_path: Path) -> None:
    # Hard invariant: zero forbidden ML/repo imports.
    assert "mlx" not in sys.modules
    assert "fast_shared" not in sys.modules
    assert "numpy" not in sys.modules

    assert isinstance(FakeCoordinatorClient(), CoordinatorClient)
    assert derive_node_id("My_Mac-Studio.local") == "my_mac-studio"
    assert derive_node_id("  GPU Node 01  ") == "gpu-node-01"
    derived_host = derive_node_id(None, hostname="Build-Box-02.example.lan")
    expected_suffix = hashlib.sha256(b"Build-Box-02.example.lan").hexdigest()[:6]
    assert derived_host.endswith(f"-{expected_suffix}")
    assert "build-box" not in derived_host
    assert "example" not in derived_host
    assert derive_node_id(None, hostname="Build-Box-02.example.lan") == derived_host
    assert (
        derive_node_id(None, hostname="Build-Box-02.example.lan", chip="M4 Pro", ram_gb=48.0)
        == f"m4pro-48g-{expected_suffix}"
    )
    assert derive_node_id("...") == "node"
    assert len(derive_node_id("a" * 200)) <= 128

    with pytest.raises(ValidationError):
        derive_node_id(123)  # type: ignore[arg-type]

    # Auto legacy lock resolution: M5 -> DEFAULT_M5_LOCK_PATH, M4 -> DEFAULT_M4_LOCK_PATH, Linux -> None.
    m5_probe = FakeProbe(
        hw=HostHardwareProfile(
            os="darwin",
            arch="arm64",
            hostname="m5-studio.local",
            node_id="m5-studio",
            brand="Apple M5 Max",
            chip_family="M5 Max",
            hw_model="Mac17,1",
            mem_gb=128.0,
            cpu_cores=16,
            perf_cores=16,
            eff_cores=0,
            has_eff_cores=False,
            gpu_cores=40,
            has_nax=True,
            ane_cores=16,
            os_version="16.0",
        )
    )
    client_m5 = FakeCoordinatorClient()
    agent_m5 = WorkerAgent(
        client_m5,
        AgentConfig(
            state_dir=tmp_path / "m5",
            tags=("lab",),
            has_weights=("w1",),
            auto_scan_weights=False,
        ),
        probe=m5_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    expected_m5_id = f"m5max-128g-{hashlib.sha256(b'm5-studio.local').hexdigest()[:6]}"
    assert agent_m5.node_id == expected_m5_id
    assert "m5-studio" not in agent_m5.node_id
    agent_m5.start()
    try:
        assert len(client_m5.register_calls) == 1
        reg_id, reg_caps, reg_cfg = client_m5.register_calls[0]
        assert reg_id == expected_m5_id
        assert reg_caps.has_nax is True
        assert reg_caps.gpu_cores == 40
        assert reg_caps.tags == ["lab"]
        assert reg_caps.has_weights == ["w1"]
        assert reg_cfg is not None
        assert reg_cfg.legacy_gpu_lock_path == DEFAULT_M5_LOCK_PATH
    finally:
        agent_m5.shutdown(grace_sec=0.5)

    # M4 Darwin -> DEFAULT_M4_LOCK_PATH.
    client_m4 = FakeCoordinatorClient()
    agent_m4 = WorkerAgent(
        client_m4,
        AgentConfig(state_dir=tmp_path / "m4", auto_scan_weights=False),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    agent_m4.start()
    try:
        assert client_m4.register_calls[0][2] is not None
        assert client_m4.register_calls[0][2].legacy_gpu_lock_path == DEFAULT_M4_LOCK_PATH
    finally:
        agent_m4.shutdown(grace_sec=0.5)

    # Linux / no GPU -> legacy_gpu_lock_path is None.
    linux_probe = FakeProbe(
        hw=HostHardwareProfile(
            os="linux",
            arch="x86_64",
            hostname="linux-worker.internal",
            node_id="linux-worker",
            brand="AMD EPYC",
            chip_family=None,
            hw_model="epyc",
            mem_gb=64.0,
            cpu_cores=32,
            perf_cores=32,
            eff_cores=0,
            has_eff_cores=False,
            gpu_cores=0,
            has_nax=False,
            ane_cores=0,
            os_version="6.8",
        )
    )
    client_lin = FakeCoordinatorClient()
    agent_lin = WorkerAgent(
        client_lin,
        AgentConfig(state_dir=tmp_path / "lin", auto_scan_weights=False),
        probe=linux_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    expected_lin_id = f"x86_64-64g-{hashlib.sha256(b'linux-worker.internal').hexdigest()[:6]}"
    agent_lin.start()
    try:
        assert agent_lin.node_id == expected_lin_id
        assert "linux-worker" not in agent_lin.node_id
        assert client_lin.register_calls[0][2] is not None
        assert client_lin.register_calls[0][2].legacy_gpu_lock_path is None
    finally:
        agent_lin.shutdown(grace_sec=0.5)


def test_heartbeat_404_reregisters_and_syncs_operator_drain(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    hb_count = 0

    def _hb_handler(node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
        nonlocal hb_count
        hb_count += 1
        if hb_count == 1:
            raise NotFoundError("coordinator restarted")
        rec = client.nodes[node_id]
        rec.telemetry = telemetry
        rec.config.drain = True
        return rec

    client.heartbeat_node_handler = _hb_handler
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            burden_interval_sec=0.05,
            claim_poll_sec=0.05,
            legacy_gpu_lock_path=None,
        ),
        probe=probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: len(client.register_calls) >= 2, message="expected 404 re-register")
        _wait_until(lambda: hb_count >= 2, message="expected 2nd heartbeat syncing drain")
        # After operator drain=True synced, claims stop.
        claims_after_drain = len(client.claim_calls)
        time.sleep(0.15)
        assert len(client.claim_calls) <= claims_after_drain + 1
    finally:
        agent.shutdown(grace_sec=0.5)


# ---------------------------------------------------------------------------
# 2. Strict Reservation State Machine (Pause + Drain + Evict + Quiesce + Resume)
# ---------------------------------------------------------------------------


def test_strict_reservation_pauses_drains_evicts_quiesces_and_resumes(tmp_path: Path) -> None:
    # Real local HTTP server verifying IdleEvictHttpHook P1-5 contract:
    # 1st POST returns evicted=False, state=LOADED, active_requests=1 -> must retry!
    # 2nd POST returns evicted=True, state=UNLOADED, active_requests=0 -> succeeds!
    httpd, server_url, evict_http_calls = _start_mock_evict_server(
        [
            {"evicted": False, "lifecycle": {"state": "LOADED", "active_requests": 1}},
            {"evicted": True, "lifecycle": {"state": "UNLOADED", "active_requests": 0}},
        ]
    )
    try:
        client = FakeCoordinatorClient()
        probe = FakeProbe()
        mock_exec = MockExecutor()

        cpu_pausable = _make_job("cpu-pause", profile=Profile.CPU, pausable=True)
        cpu_nonpausable = _make_job("cpu-drain", profile=Profile.CPU, pausable=False)
        bench_job = _make_job("bench-1", profile=Profile.BENCH, quiesce="strict", min_free_mem_gb=6.0)
        client.jobs["bench-1"] = bench_job

        # Contender present during initial quiescence checks, cleared once evictor runs.
        quiesce_checks = {"count": 0}
        quiesce_ready = threading.Event()

        def _quiesce_checker(**kwargs: Any) -> QuiescenceReport:
            quiesce_checks["count"] += 1
            if not quiesce_ready.is_set():
                return QuiescenceReport(
                    quiescent=False,
                    contender_count=1,
                    categories=["browser"],
                    contenders=[
                        ContenderProcess(
                            pid=9999,
                            ppid=1,
                            pgid=9999,
                            cpu_pct=12.0,
                            category="browser",
                            command="Chromium Helper",
                        )
                    ],
                    agx_util_pct=0.0,
                    external_flock_held=False,
                    reason="external_contenders:browser",
                )
            return QuiescenceReport(
                quiescent=True,
                contender_count=0,
                categories=[],
                contenders=[],
                agx_util_pct=1.0,
                external_flock_held=False,
                reason="quiescent",
            )

        claim_stage = {"n": 0}

        def _claim_handler(
            node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
        ) -> ClaimResult:
            claim_stage["n"] += 1
            n = claim_stage["n"]
            if n == 1:
                return ClaimResult(job=cpu_pausable)
            if n == 2:
                return ClaimResult(job=cpu_nonpausable)
            if n == 3:
                return ClaimResult(
                    job=None,
                    needs_strict_drain=True,
                    reserved_job_id="bench-1",
                    retry_after_sec=0.05,
                    reason="strict_needs_drain",
                )
            if n == 4:
                # Must only be called AFTER pause, drain, eviction, and strict quiescence!
                assert mock_exec.handles["cpu-pause"].is_paused is True
                assert mock_exec.handles["cpu-drain"].is_running is False
                assert len(evict_http_calls) >= 2
                assert quiesce_ready.is_set()
                return ClaimResult(job=bench_job)
            return ClaimResult(job=None, retry_after_sec=0.05)

        client.claim_handler = _claim_handler
        evictor = IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02, max_backoff_sec=0.05)

        agent = WorkerAgent(
            client,
            AgentConfig(
                state_dir=tmp_path / "state",
                legacy_gpu_lock_path=None,
                evict_server_urls=(server_url,),
                burden_interval_sec=0.5,
                claim_poll_sec=0.03,
                strict_drain_timeout_sec=5.0,
                strict_quiesce_wait_sec=5.0,
            ),
            probe=probe,
            executor=mock_exec,  # type: ignore[arg-type]
            evictor=evictor,
            quiescence_checker=_quiesce_checker,
        )
        agent.start()
        try:
            # Wait for cpu-pause to be paused while cpu-drain is still running.
            _wait_until(
                lambda: "cpu-pause" in mock_exec.handles and mock_exec.handles["cpu-pause"].is_paused,
                message="pausable CPU job was not paused during strict reservation",
            )
            assert mock_exec.handles["cpu-pause"].pause_calls == 1
            assert mock_exec.handles["cpu-drain"].pause_calls == 0
            assert "bench-1" not in mock_exec.handles

            # Let non-pausable CPU job finish draining.
            mock_exec.handles["cpu-drain"].finish()

            # Wait until HTTP eviction reaches UNLOADED (at least 2 POSTs).
            _wait_until(
                lambda: len(evict_http_calls) >= 2,
                message="IdleEvictHttpHook did not retry until UNLOADED",
            )
            # Bench must STILL wait while external contender is present.
            time.sleep(0.1)
            assert "bench-1" not in mock_exec.handles

            # Clear external contender -> strict quiescence passes -> bench launches!
            probe.update_sample(swap_used_mib=110.0, swap_delta_10s_mib=0.0)
            quiesce_ready.set()
            _wait_until(lambda: "bench-1" in mock_exec.handles, message="bench job did not launch")

            # While bench runs, cpu-pause stays paused.
            assert mock_exec.handles["cpu-pause"].is_paused is True
            assert mock_exec.handles["cpu-pause"].resume_calls == 0

            # Complete bench job -> cpu-pause MUST be resumed in finally!
            probe.update_sample(swap_used_mib=115.0, swap_delta_10s_mib=0.0)
            mock_exec.handles["bench-1"].finish()

            _wait_until(
                lambda: mock_exec.handles["cpu-pause"].resume_calls == 1,
                message="paused CPU job was not resumed after bench completion",
            )
            assert mock_exec.handles["cpu-pause"].is_paused is False

            # Finish paused CPU job cleanly and verify bench receipt.
            mock_exec.handles["cpu-pause"].finish()
            _wait_until(
                lambda: any(c["job_id"] == "bench-1" for c in client.completions),
                message="bench completion not recorded",
            )
            bench_comp = next(c for c in client.completions if c["job_id"] == "bench-1")
            assert bench_comp["state"] == "succeeded"
            receipt = JobReceipt.from_dict(bench_comp["receipt"])
            assert receipt.evicted_servers == [server_url]
            assert receipt.quiesce_mode == "strict"
            assert receipt.swap_delta_mib == pytest.approx(5.0)
        finally:
            for h in list(mock_exec.handles.values()):
                h.finish()
            agent.shutdown(grace_sec=1.0)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_strict_reservation_aborts_resumes_and_heartbeats_contended_on_timeout(
    tmp_path: Path,
) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    cpu_pausable = _make_job("cpu-p", profile=Profile.CPU, pausable=True)
    claim_stage = {"n": 0}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        claim_stage["n"] += 1
        if claim_stage["n"] == 1:
            return ClaimResult(job=cpu_pausable)
        if claim_stage["n"] == 2:
            return ClaimResult(
                job=None,
                needs_strict_drain=True,
                reserved_job_id="bench-blocked",
                retry_after_sec=0.05,
            )
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler

    # Permanent external contention blocks strict quiescence until timeout.
    always_contended = lambda **_: QuiescenceReport(  # noqa: E731
        quiescent=False,
        contender_count=1,
        categories=["browser"],
        contenders=[],
        agx_util_pct=20.0,
        external_flock_held=False,
        reason="external_contenders:browser",
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=1.0,
            claim_poll_sec=0.03,
            strict_drain_timeout_sec=1.0,
            strict_quiesce_wait_sec=0.12,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
        quiescence_checker=always_contended,
    )
    agent.start()
    try:
        # Paused CPU job should be paused then resumed once strict quiescence times out.
        _wait_until(
            lambda: (
                "cpu-p" in mock_exec.handles
                and mock_exec.handles["cpu-p"].pause_calls == 1
                and mock_exec.handles["cpu-p"].resume_calls == 1
            ),
            message="paused job was not resumed after strict quiescence timeout",
        )
        _wait_until(
            lambda: any(
                tel.burden_state == BurdenState.CONTENDED_EXTERNAL
                for _, tel in client.node_heartbeats
            ),
            message="CONTENDED_EXTERNAL heartbeat was not pushed on strict quiescence failure",
        )
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)


def test_direct_strict_claim_releases_when_eviction_or_quiescence_fails(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()
    bench_job = _make_job("bench-direct", profile=Profile.BENCH, quiesce="strict", fencing_token=3)

    dispatched = {"done": False}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        if not dispatched["done"]:
            dispatched["done"] = True
            return ClaimResult(job=bench_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler

    class _BusyEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=2,
                attempts=1,
                elapsed_ms=5.0,
                reason="server_busy",
            )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:9999",),
            claim_poll_sec=0.03,
            strict_quiesce_wait_sec=0.1,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
        evictor=_BusyEvictor(),
    )
    agent.start()
    try:
        _wait_until(
            lambda: len(client.releases) == 1,
            message="direct strict job was not released on eviction failure",
        )
        assert client.releases[0] == ("bench-direct", agent.node_id, 3, "strict_quiescence_contended")
        assert "bench-direct" not in mock_exec.handles
        assert any(
            tel.burden_state == BurdenState.CONTENDED_EXTERNAL
            for _, tel in client.node_heartbeats
        )
    finally:
        agent.shutdown(grace_sec=0.5)


# ---------------------------------------------------------------------------
# 3. PGID-Wide Soft Demotion & Refcounted Re-Promotion + Fork-Straggler Guard
# ---------------------------------------------------------------------------


def test_soft_demotion_refcounted_repromotion_and_straggler_guard(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    cpu_demotable = _make_job("cpu-dem", profile=Profile.CPU, demotable=True)
    cpu_pinned = _make_job("cpu-nodem", profile=Profile.CPU, demotable=False)
    gpu_1 = _make_job("gpu-1", profile=Profile.GPU, quiesce=QuiesceMode.SOFT)
    soft_2 = _make_job(
        "soft-2",
        profile=Profile.ANE,
        quiesce=QuiesceMode.SOFT,
        demotable=False,
    )

    queue_to_dispatch: list[JobRecord] = [cpu_demotable, cpu_pinned]
    q_lock = threading.Lock()

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        with q_lock:
            if queue_to_dispatch:
                return ClaimResult(job=queue_to_dispatch.pop(0))
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.06,
            claim_poll_sec=0.02,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(
            lambda: "cpu-dem" in mock_exec.handles and "cpu-nodem" in mock_exec.handles,
            message="initial CPU jobs did not start",
        )
        assert mock_exec.handles["cpu-dem"].is_demoted is False
        assert mock_exec.handles["cpu-nodem"].demote_calls == 0

        # Launch gpu-1 -> cpu-dem must be demoted; cpu-nodem must stay untouched.
        with q_lock:
            queue_to_dispatch.append(gpu_1)
        _wait_until(
            lambda: "gpu-1" in mock_exec.handles and mock_exec.handles["cpu-dem"].is_demoted,
            message="cpu-dem was not demoted when gpu-1 started",
        )
        assert mock_exec.handles["cpu-nodem"].demote_calls == 0

        # Launch overlapping soft-2 while gpu-1 is still active (refcount = 2).
        with q_lock:
            queue_to_dispatch.append(soft_2)
        _wait_until(lambda: "soft-2" in mock_exec.handles, message="soft-2 did not start")

        # Finish gpu-1: soft-2 is STILL active (refcount = 1), so cpu-dem MUST NOT be promoted!
        mock_exec.handles["gpu-1"].finish()
        _wait_until(
            lambda: any(c["job_id"] == "gpu-1" for c in client.completions),
            message="gpu-1 completion missing",
        )
        demotes_before_straggler = mock_exec.handles["cpu-dem"].demote_calls
        assert mock_exec.handles["cpu-dem"].is_demoted is True
        assert mock_exec.handles["cpu-dem"].promote_calls == 0

        # Fork-straggler guard in burden loop re-applies demote() while soft-2 stays active!
        _wait_until(
            lambda: mock_exec.handles["cpu-dem"].demote_calls > demotes_before_straggler,
            message="PGID fork-straggler guard did not re-apply demote()",
        )
        assert mock_exec.handles["cpu-dem"].promote_calls == 0

        # Finish soft-2 -> refcount hits 0 -> cpu-dem MUST be promoted!
        mock_exec.handles["soft-2"].finish()
        _wait_until(
            lambda: mock_exec.handles["cpu-dem"].promote_calls == 1,
            message="cpu-dem was not re-promoted after all overlapping soft/GPU jobs finished",
        )
        assert mock_exec.handles["cpu-dem"].is_demoted is False
        assert mock_exec.handles["cpu-nodem"].demote_calls == 0
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)


# ---------------------------------------------------------------------------
# 4. Non-Blocking LegacyLockBusyError -> CONTENDED_EXTERNAL + release_job
# ---------------------------------------------------------------------------


def test_legacy_lock_busy_pushes_contended_heartbeat_and_releases_without_burning_retries(
    tmp_path: Path,
) -> None:
    lock_file = tmp_path / "m4_test.lock"
    lock_file.write_text("", encoding="utf-8")

    # Hold exclusive flock externally (simulating a standalone legacy script).
    ext_fd = os.open(str(lock_file), os.O_RDWR)
    fcntl.flock(ext_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        client = FakeCoordinatorClient()
        probe = FakeProbe()
        gpu_job = _make_job(
            "gpu-lock-test",
            profile=Profile.GPU,
            cmd=[sys.executable, "-c", "print('should not run')"],
            fencing_token=7,
            attempts=1,
        )
        client.jobs["gpu-lock-test"] = gpu_job

        dispatched = {"done": False}

        def _claim_handler(
            node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
        ) -> ClaimResult:
            if not dispatched["done"]:
                dispatched["done"] = True
                return ClaimResult(job=gpu_job)
            return ClaimResult(job=None, retry_after_sec=0.05)

        client.claim_handler = _claim_handler

        # Use REAL JobExecutor so real LegacyFlockGuard raises LegacyLockBusyError!
        real_executor = JobExecutor()
        agent = WorkerAgent(
            client,
            AgentConfig(
                state_dir=tmp_path / "state",
                legacy_gpu_lock_path=str(lock_file),
                burden_interval_sec=1.0,
                claim_poll_sec=0.03,
            ),
            probe=probe,
            executor=real_executor,
        )
        agent.start()
        try:
            _wait_until(
                lambda: len(client.releases) == 1,
                message="job was not released on LegacyLockBusyError",
            )
            assert client.releases[0] == (
                "gpu-lock-test",
                agent.node_id,
                7,
                "external_flock_busy",
            )
            # Zero complete_job calls and zero retries burned!
            assert client.completions == []
            assert client.jobs["gpu-lock-test"].attempts == 0
            assert client.jobs["gpu-lock-test"].state == JobState.QUEUED

            # Immediate CONTENDED_EXTERNAL heartbeat with external_flock_held=True.
            contended_hbs = [
                tel
                for _, tel in client.node_heartbeats
                if tel.burden_state == BurdenState.CONTENDED_EXTERNAL
                and tel.external_flock_held is True
            ]
            assert len(contended_hbs) >= 1
        finally:
            agent.shutdown(grace_sec=1.0)
    finally:
        fcntl.flock(ext_fd, fcntl.LOCK_UN)
        os.close(ext_fd)


def test_legacy_lock_busy_mock_executor_raises_sets_cooldown(tmp_path: Path) -> None:
    """Also verify LegacyLockBusyError handling cleanly triggers cooldown even if flock releases immediately."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    gpu_job = _make_job("gpu-busy-2", profile=Profile.GPU, fencing_token=2)

    class _BusyLockExecutor:
        def launch(self, spec: ExecutionSpec) -> Any:
            raise LegacyLockBusyError("busy", lock_path=str(tmp_path / "l.lock"))

    dispatched = {"done": False}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        if not dispatched["done"]:
            dispatched["done"] = True
            return ClaimResult(job=gpu_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=str(tmp_path / "l.lock"),
            burden_interval_sec=0.05,
            claim_poll_sec=0.03,
        ),
        probe=probe,
        executor=_BusyLockExecutor(),  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: len(client.releases) == 1)
        assert client.releases[0][3] == "external_flock_busy"
        assert client.completions == []
        # Subsequent burden heartbeat within 5s cooldown keeps external_flock_held=True.
        _wait_until(lambda: len(client.node_heartbeats) >= 2)
        assert client.node_heartbeats[-1][1].external_flock_held is True
        assert client.node_heartbeats[-1][1].burden_state == BurdenState.CONTENDED_EXTERNAL
    finally:
        agent.shutdown(grace_sec=0.5)


# ---------------------------------------------------------------------------
# 5. Lease Heartbeat FencingAbortError (409) & cancel_requested=True
# ---------------------------------------------------------------------------


def test_lease_heartbeat_fencing_abort_cancels_and_skips_complete_logs_and_artifacts(
    tmp_path: Path,
) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    artifact_calls: list[str] = []

    class _SpySyncer:
        def materialize_for_job(self, job: JobRecord, c: CoordinatorClient, work_root: Path) -> Path:
            return tmp_path

        def collect_artifacts(
            self,
            job: JobRecord,
            workdir: Path,
            c: CoordinatorClient,
            *,
            node_id: str,
            fencing_token: int,
        ) -> list[str]:
            artifact_calls.append(job.job_id)
            return ["artifacts.tar.gz"]

        def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
            return None

    # Child prints a line, sleeps, and prints another line on SIGTERM (which must NOT be shipped after 409!).
    script = (
        "import signal, sys, time\n"
        "def _on_term(_s, _f):\n"
        "    print('AFTER_ABORT_MARKER', flush=True)\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, _on_term)\n"
        "print('STARTED_OK', flush=True)\n"
        "time.sleep(30)\n"
    )
    job = _make_job(
        "job-fence-409",
        profile=Profile.CPU,
        cmd=[sys.executable, "-c", script],
        fencing_token=4,
        kill_grace_sec=1.0,
        artifacts=["*.txt"],
    )

    dispatched = {"done": False}
    hb_calls = {"n": 0}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        if not dispatched["done"]:
            dispatched["done"] = True
            return ClaimResult(job=job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    def _hb_job_handler(
        job_id: str, node_id: str, fencing_token: int, lease_ttl_sec: float
    ) -> LeaseHeartbeatResult:
        hb_calls["n"] += 1
        if hb_calls["n"] >= 2:
            raise FencingAbortError("stale fencing_token")
        return LeaseHeartbeatResult(abort=False, cancel_requested=False)

    client.claim_handler = _claim_handler
    client.heartbeat_job_handler = _hb_job_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.03,
            lease_ttl_sec=0.3,
            lease_heartbeat_sec=0.05,
            log_flush_interval_sec=0.04,
        ),
        probe=probe,
        executor=JobExecutor(),
        syncer=_SpySyncer(),
    )
    agent.start()
    try:
        # Wait until heartbeat triggered 409 and job thread cleaned up.
        _wait_until(lambda: hb_calls["n"] >= 2, message="lease heartbeat did not fire")
        _wait_until(
            lambda: "job-fence-409" not in agent._active_jobs,  # noqa: SLF001
            message="job did not terminate promptly on 409 FencingAbortError",
        )
        # On 409: complete_job, artifact upload, and final log flush MUST be skipped!
        assert client.completions == []
        assert artifact_calls == []
        shipped = b"".join(client.log_chunks.get("job-fence-409", []))
        assert b"AFTER_ABORT_MARKER" not in shipped
    finally:
        agent.shutdown(grace_sec=1.0)


def test_lease_heartbeat_abort_flag_and_cancel_requested(tmp_path: Path) -> None:
    # Subtest A: LeaseHeartbeatResult(abort=True) skips complete_job just like 409.
    client_abort = FakeCoordinatorClient()
    mock_exec_abort = MockExecutor()
    job_a = _make_job("job-abort-flag", profile=Profile.CPU, fencing_token=1)
    sent_a = {"done": False}
    client_abort.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_a)
        if not sent_a["done"] and not sent_a.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    client_abort.heartbeat_job_handler = lambda jid, n, ft, ttl: LeaseHeartbeatResult(
        abort=True, reason="lease_reaped"
    )
    agent_a = WorkerAgent(
        client_abort,
        AgentConfig(
            state_dir=tmp_path / "a",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            lease_ttl_sec=0.3,
            lease_heartbeat_sec=0.03,
        ),
        probe=FakeProbe(),
        executor=mock_exec_abort,  # type: ignore[arg-type]
    )
    agent_a.start()
    try:
        _wait_until(
            lambda: "job-abort-flag" in mock_exec_abort.handles
            and "job-abort-flag" not in agent_a._active_jobs,  # noqa: SLF001
        )
        assert mock_exec_abort.handles["job-abort-flag"].cancel_reasons == ["fencing_abort"]
        assert client_abort.completions == []
    finally:
        agent_a.shutdown(grace_sec=0.5)

    # Subtest B: LeaseHeartbeatResult(cancel_requested=True) cancels handle AND calls complete_job(cancelled).
    client_cancel = FakeCoordinatorClient()
    mock_exec_cancel = MockExecutor()
    job_c = _make_job("job-cancel-req", profile=Profile.CPU, fencing_token=2)
    sent_c = {"done": False}
    client_cancel.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_c)
        if not sent_c["done"] and not sent_c.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    client_cancel.heartbeat_job_handler = lambda jid, n, ft, ttl: LeaseHeartbeatResult(
        abort=False, cancel_requested=True
    )
    agent_c = WorkerAgent(
        client_cancel,
        AgentConfig(
            state_dir=tmp_path / "c",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            lease_ttl_sec=0.3,
            lease_heartbeat_sec=0.03,
        ),
        probe=FakeProbe(),
        executor=mock_exec_cancel,  # type: ignore[arg-type]
    )
    agent_c.start()
    try:
        _wait_until(
            lambda: any(c["job_id"] == "job-cancel-req" for c in client_cancel.completions),
            message="cancelled job did not report complete_job",
        )
        assert mock_exec_cancel.handles["job-cancel-req"].cancel_reasons == ["cancelled"]
        comp = client_cancel.completions[0]
        assert comp["state"] == "cancelled"
        assert comp["failure_reason"] == "cancelled"
    finally:
        agent_c.shutdown(grace_sec=0.5)


# ---------------------------------------------------------------------------
# 6. Soft Backpressure (BurdenState.PRESSURED)
# ---------------------------------------------------------------------------


def test_soft_backpressure_leaves_running_jobs_untouched_and_pauses_claims(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    job_1 = _make_job("cpu-running", profile=Profile.CPU)
    job_2 = _make_job("cpu-waiting", profile=Profile.CPU)

    ready_queue: list[JobRecord] = [job_1]
    q_lock = threading.Lock()

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        with q_lock:
            if ready_queue:
                return ClaimResult(job=ready_queue.pop(0))
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: "cpu-running" in mock_exec.handles)

        # Trigger critical pressure (vm_pressure="critical" + thermal="critical") and enqueue job_2.
        probe.update_sample(vm_pressure="critical", thermal_state="critical")
        _wait_until(
            lambda: any(
                tel.burden_state == BurdenState.PRESSURED and tel.vm_pressure == "critical"
                for _, tel in client.node_heartbeats
            ),
            message="expected PRESSURED heartbeat with vm_pressure='critical'",
        )

        claims_while_pressured_start = len(client.claim_calls)
        with q_lock:
            ready_queue.append(job_2)

        time.sleep(0.15)
        # Running job MUST be completely untouched, and job_2 MUST NOT be claimed under critical pressure!
        assert mock_exec.handles["cpu-running"].is_running is True
        assert mock_exec.handles["cpu-running"].cancel_reasons == []
        assert mock_exec.handles["cpu-running"].pause_calls == 0
        assert "cpu-waiting" not in mock_exec.handles
        assert len(client.claim_calls) == claims_while_pressured_start

        # Clear pressure -> job_2 is immediately claimed!
        probe.update_sample(vm_pressure="normal", thermal_state="nominal")
        _wait_until(
            lambda: "cpu-waiting" in mock_exec.handles,
            message="job_2 was not claimed after pressure cleared",
        )
        mock_exec.handles["cpu-running"].finish()
        mock_exec.handles["cpu-waiting"].finish()
        _wait_until(lambda: len(client.completions) == 2)
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)


def test_soft_pressure_single_authority_blocks_normal_but_admits_urgent_gpu(
    tmp_path: Path,
) -> None:
    """Verify agent + real StateStore/scheduler parity under soft PRESSURED:
    normal priority>=0 CPU/GPU and strict bench jobs stay blocked while running jobs stay
    untouched, and an explicit urgent priority<0 non-strict GPU job (reported eligible by
    `status --why`) is admitted immediately without split-brain stalling.
    """
    store = StateStore(tmp_path / "soft_pressure.db")

    class _SoftStoreClient(FakeCoordinatorClient):
        def register_node(
            self,
            node_id: str,
            caps: NodeCapabilities,
            *,
            config: NodeConfig | None = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec)
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    client = _SoftStoreClient()
    probe = FakeProbe(
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=24.0,
            total_mem_gb=48.0,
            swap_used_mib=0.0,
            swap_total_mib=0.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="warning",
            thermal_state="serious",
            cpu_load_1m=1.0,
            cpu_util_pct=5.0,
            agx_device_util_pct=0.0,
            agx_renderer_util_pct=0.0,
            agx_alloc_mem_gb=0.0,
            agx_in_use_mem_gb=0.0,
            agx_recovery_count=0,
            gpu_active_mhz=0.0,
            gpu_cltm_clamped_frac=0.5,
            gpu_power_w=1.0,
            power_mode="automatic",
            sample_ms=0.2,
        )
    )
    mock_exec = MockExecutor()

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="m4-soft",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(
            lambda: (node := store.get_node("m4-soft")) is not None
            and node.telemetry.burden_state == BurdenState.PRESSURED
            and node.telemetry.vm_pressure == "warn",
            message="expected node registered in soft PRESSURED state with normalized vm_pressure='warn'",
        )
        normal_cpu = store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "cpu"], priority=0, min_free_mem_gb=1.0),
            job_id="normal-cpu",
        )
        normal_gpu = store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["echo", "gpu"], priority=0, min_free_mem_gb=1.0),
            job_id="normal-gpu",
        )
        strict_urgent = store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["echo", "bench"], quiesce="strict", priority=-5, min_free_mem_gb=1.0),
            job_id="strict-urgent",
        )
        time.sleep(0.15)
        assert store.get_job(normal_cpu.job_id).state == JobState.QUEUED
        assert store.get_job(normal_gpu.job_id).state == JobState.QUEUED
        assert store.get_job(strict_urgent.job_id).state == JobState.QUEUED

        # Urgent non-strict GPU job is eligible in status --why AND claimed by agent!
        # Verify eligibility deterministically before/around agent claim to avoid a load race
        # where the background claim loop pops urgent_gpu before build_cluster_status() runs.
        urgent_gpu = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["echo", "urgent"],
                priority=-5,
                quiesce=QuiesceMode.SOFT,
                min_free_mem_gb=1.0,
            ),
            job_id="urgent-gpu",
        )
        st = store.build_cluster_status(include_why=True)
        urg_rank = next((r for r in st.rankings if r["job_id"] == urgent_gpu.job_id), None)
        if urg_rank is not None:
            assert any(e["node_id"] == "m4-soft" for e in urg_rank["eligible_nodes"])
        else:
            # Already claimed by the agent loop on a fast tick -> verify running/finished state.
            assert store.get_job(urgent_gpu.job_id).state in (
                JobState.RUNNING,
                JobState.SUCCEEDED,
            )

        _wait_until(
            lambda: urgent_gpu.job_id in mock_exec.handles,
            timeout=3.0,
            message="expected urgent priority<0 non-strict GPU job to be claimed under soft pressure",
        )
        assert store.get_job(normal_cpu.job_id).state == JobState.QUEUED
        assert store.get_job(normal_gpu.job_id).state == JobState.QUEUED
        assert store.get_job(strict_urgent.job_id).state == JobState.QUEUED
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=2.0)
        store.close()


# ---------------------------------------------------------------------------
# 7. Graceful SIGTERM / Shutdown Drain (Within Grace & Past Grace)
# ---------------------------------------------------------------------------


def test_graceful_shutdown_drains_within_grace_and_stops_claiming(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    started_flag = tmp_path / "j1.started"
    j1 = _make_job(
        "drain-fast",
        profile=Profile.CPU,
        cmd=[
            sys.executable,
            "-c",
            f"from pathlib import Path; import time; Path({str(started_flag)!r}).write_text('1'); time.sleep(0.18); print('done')",
        ],
    )
    j2 = _make_job("drain-never-claimed", profile=Profile.CPU)

    queue_jobs = [j1, j2]
    q_lock = threading.Lock()
    allow_j2 = threading.Event()

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        with q_lock:
            if queue_jobs and (queue_jobs[0].job_id == "drain-fast" or allow_j2.is_set()):
                return ClaimResult(job=queue_jobs.pop(0))
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.1,
            claim_poll_sec=0.02,
            drain_grace_sec=3.0,
        ),
        probe=probe,
        executor=JobExecutor(),
    )
    agent.start()
    _wait_until(lambda: started_flag.exists(), message="drain-fast did not start")

    # Request drain + shutdown: allow_j2 becomes True right after drain starts, yet j2 MUST NOT be claimed!
    agent.request_drain()
    allow_j2.set()
    agent.shutdown(grace_sec=3.0)

    assert len(client.completions) == 1
    assert client.completions[0]["job_id"] == "drain-fast"
    assert client.completions[0]["state"] == "succeeded"
    assert any(tel.burden_state == BurdenState.DRAINING for _, tel in client.node_heartbeats)


def test_sigterm_run_forever_cancels_stragglers_past_grace(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    started_flag = tmp_path / "slow.started"
    slow_job = _make_job(
        "straggler-1",
        profile=Profile.CPU,
        cmd=[
            sys.executable,
            "-c",
            f"from pathlib import Path; import time; Path({str(started_flag)!r}).write_text('1'); time.sleep(30)",
        ],
        kill_grace_sec=0.3,
    )
    dispatched = {"done": False}
    client.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=slow_job)
        if not dispatched["done"] and not dispatched.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.1,
            claim_poll_sec=0.02,
            drain_grace_sec=0.15,
        ),
        probe=probe,
        executor=JobExecutor(),
    )

    def _send_sigterm_when_started() -> None:
        _wait_until(lambda: started_flag.exists(), timeout=5.0)
        os.kill(os.getpid(), signal.SIGTERM)

    trigger = threading.Thread(target=_send_sigterm_when_started, daemon=True)
    trigger.start()

    t0 = time.monotonic()
    agent.run_forever()
    elapsed = time.monotonic() - t0
    trigger.join(timeout=2.0)

    assert elapsed < 4.0
    assert len(client.completions) == 1
    comp = client.completions[0]
    assert comp["job_id"] == "straggler-1"
    assert comp["state"] == "cancelled"
    assert comp["failure_reason"] == "agent_shutdown"


# ---------------------------------------------------------------------------
# 8. Live Log Shipping, Artifact Upload & Full JobReceipt Assembly
# ---------------------------------------------------------------------------


def test_live_log_shipping_artifacts_and_full_job_receipt(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    probe.update_sample(
        free_uma_gb=40.0,
        swap_used_mib=200.0,
        agx_device_util_pct=2.0,
        gpu_cltm_clamped_frac=0.05,
        thermal_state="nominal",
    )

    workdir = tmp_path / "work_src"
    workdir.mkdir()
    sync_events: list[str] = []

    class _FakeSyncer:
        def materialize_for_job(self, job: JobRecord, c: CoordinatorClient, work_root: Path) -> Path:
            sync_events.append(f"materialize:{job.job_id}")
            return workdir

        def collect_artifacts(
            self,
            job: JobRecord,
            wd: Path,
            c: CoordinatorClient,
            *,
            node_id: str,
            fencing_token: int,
        ) -> list[str]:
            sync_events.append(f"collect:{job.job_id}:{node_id}:{fencing_token}")
            out_file = wd / "result.json"
            assert out_file.exists()
            c.upload_artifact(
                job.job_id,
                "artifacts.tar.gz",
                out_file.read_bytes(),
                node_id=node_id,
                fencing_token=fencing_token,
            )
            return ["artifacts.tar.gz"]

        def cleanup_workdir(self, job: JobRecord, wd: Path) -> None:
            sync_events.append(f"cleanup:{job.job_id}")

    script = (
        "from pathlib import Path; import sys\n"
        "print('LINE_ONE_STDOUT', flush=True)\n"
        "print('LINE_TWO_STDERR', file=sys.stderr, flush=True)\n"
        "Path('result.json').write_text('{\"ok\":true}', encoding='utf-8')\n"
    )
    job = _make_job(
        "job-full-receipt",
        profile=Profile.CPU,
        cmd=[sys.executable, "-c", script],
        cwd=str(workdir),
        fencing_token=9,
        attempts=2,
        artifacts=["result.json"],
    )
    dispatched = {"done": False}
    client.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job)
        if not dispatched["done"] and not dispatched.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            log_flush_interval_sec=0.05,
        ),
        probe=probe,
        executor=JobExecutor(),
        syncer=_FakeSyncer(),
    )
    agent.start()
    try:
        _wait_until(lambda: len(client.completions) == 1, message="job did not complete")
        _wait_until(
            lambda: "cleanup:job-full-receipt" in sync_events,
            message="cleanup_workdir did not run",
        )
    finally:
        agent.shutdown(grace_sec=1.0)

    # Verify all logs arrived BEFORE complete_job.
    raw_logs = b"".join(client.log_chunks["job-full-receipt"]).decode("utf-8")
    assert "LINE_ONE_STDOUT" in raw_logs
    assert "LINE_TWO_STDERR" in raw_logs
    assert max(client.log_timestamps["job-full-receipt"]) <= client.complete_timestamps["job-full-receipt"]

    # Verify syncer hooks and full JobReceipt schema.
    assert sync_events == [
        "materialize:job-full-receipt",
        f"collect:job-full-receipt:{agent.node_id}:9",
        "cleanup:job-full-receipt",
    ]
    comp = client.completions[0]
    assert comp["state"] == "succeeded"
    assert comp["exit_code"] == 0
    assert comp["artifact_ids"] == ["artifacts.tar.gz"]

    receipt = JobReceipt.from_dict(comp["receipt"])
    assert receipt.schema_version == RECEIPT_SCHEMA_VERSION
    assert receipt.job_id == "job-full-receipt"
    assert receipt.node_id == agent.node_id
    assert receipt.attempt == 2
    assert receipt.fencing_token == 9
    assert receipt.free_uma_start_gb == pytest.approx(40.0)
    assert receipt.swap_start_mib == pytest.approx(200.0)
    assert receipt.swap_delta_mib == pytest.approx(0.0)
    assert receipt.artifact_names == ["artifacts.tar.gz"]
    assert receipt.duration_sec is not None and receipt.duration_sec >= 0.0
    assert receipt.placement_backend != ""


# ---------------------------------------------------------------------------
# 9. launchd (ProcessType=Interactive) & Rootless systemd --user Templates
# ---------------------------------------------------------------------------


def test_render_launchd_plist_and_systemd_unit_and_default_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "fw state"
    state_dir.mkdir()
    program_args = [
        sys.executable,
        "-m",
        "fast_worker.cli",
        "agent",
        "--state-dir",
        str(state_dir),
        "--token-file",
        str(state_dir / "token"),
    ]

    # launchd plist checks (K10 ProcessType=Interactive, zero --token argv).
    plist_xml = render_launchd_plist(
        role="agent",
        program_args=program_args,
        state_dir=state_dir,
        env_path="/usr/local/bin:/usr/bin:/bin",
    )
    parsed = plistlib.loads(plist_xml.encode("utf-8"))
    assert parsed["ProcessType"] == "Interactive"
    assert parsed["Label"] == "com.fast-silicon.fast-worker.agent"
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["SoftResourceLimits"] == {"NumberOfFiles": 8192}
    assert parsed["ThrottleInterval"] == 5
    assert parsed["ProgramArguments"] == program_args
    assert parsed["EnvironmentVariables"]["PATH"] == "/usr/local/bin:/usr/bin:/bin"
    assert "--token" not in parsed["ProgramArguments"]
    assert not any(a.startswith("--token=") for a in parsed["ProgramArguments"])

    # Rootless systemd --user unit checks (KillMode=mixed, zero negative OOMScoreAdjust).
    unit_text = render_systemd_unit(
        role="up",
        program_args=program_args,
        state_dir=state_dir,
    )
    assert "[Unit]" in unit_text
    assert "[Service]" in unit_text
    assert "[Install]" in unit_text
    assert "Type=simple" in unit_text
    assert "KillMode=mixed" in unit_text
    assert "Restart=on-failure" in unit_text
    assert "RestartSec=5" in unit_text
    assert "TimeoutStopSec=45" in unit_text
    assert "LimitNOFILE=8192" in unit_text
    assert "WantedBy=default.target" in unit_text
    assert "OOMScoreAdjust=-" not in unit_text
    assert "OOMScoreAdjust" not in unit_text
    assert "--token " not in unit_text
    assert "--token=" not in unit_text
    # Space-containing state_dir: WorkingDirectory is unquoted (%-escaped); Environment quotes spaces without doubling $.
    canonical_state = os.path.realpath(str(state_dir))
    assert f"WorkingDirectory={canonical_state}" in unit_text
    assert f'WorkingDirectory="{canonical_state}"' not in unit_text
    assert f'Environment="FAST_WORKER_STATE_DIR={canonical_state}"' in unit_text

    # Special chars ($ and %) in state_dir: WorkingDirectory has no quotes & %% for %,
    # Environment does NOT double $ to $$, while ExecStart DOES double $ to $$.
    special_state = tmp_path / "fw $dir %1"
    special_state.mkdir()
    special_canonical = os.path.realpath(str(special_state))
    special_unit = render_systemd_unit(
        role="agent",
        program_args=[
            sys.executable,
            "-m",
            "fast_worker.cli",
            "agent",
            "--state-dir",
            str(special_state),
        ],
        state_dir=special_state,
    )
    special_wd = special_canonical.replace("%", "%%")
    assert f"WorkingDirectory={special_wd}\n" in special_unit
    assert f'WorkingDirectory="{special_wd}"' not in special_unit
    assert f'Environment="FAST_WORKER_STATE_DIR={special_wd}"\n' in special_unit
    assert "FAST_WORKER_STATE_DIR=" in special_unit and "$$dir" not in (
        next(line for line in special_unit.splitlines() if line.startswith("Environment="))
    )
    exec_line = next(line for line in special_unit.splitlines() if line.startswith("ExecStart="))
    assert "$$dir" in exec_line and "%%1" in exec_line

    # Forbidden control chars (\r, \n, \x00) in state_dir are rejected.
    for bad_state in (Path("/tmp/bad\rdir"), Path("/tmp/bad\ndir"), Path("/tmp/bad\x00dir")):
        with pytest.raises(ValidationError):
            render_systemd_unit(
                role="agent",
                program_args=["fast-worker", "agent"],
                state_dir=bad_state,
            )

    # Forbidden --token argv rejected in both generators.
    with pytest.raises(ValidationError):
        render_launchd_plist(
            role="serve",
            program_args=["fast-worker", "serve", "--token", "secret"],
            state_dir=state_dir,
        )
    with pytest.raises(ValidationError):
        render_systemd_unit(
            role="agent",
            program_args=["fast-worker", "agent", "--token=secret"],
            state_dir=state_dir,
        )
    with pytest.raises(ValidationError):
        render_systemd_unit(
            role="invalid",  # type: ignore[arg-type]
            program_args=["fast-worker", "agent"],
            state_dir=state_dir,
        )

    # default_service_path checks (using Path.home() / XDG_CONFIG_HOME).
    launchd_path = default_service_path(role="up", platform_kind="launchd")
    assert launchd_path == (
        Path.home() / "Library" / "LaunchAgents" / "com.fast-silicon.fast-worker.up.plist"
    )

    xdg_dir = tmp_path / "xdg_cfg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
    systemd_xdg = default_service_path(role="agent", platform_kind="systemd")
    assert systemd_xdg == xdg_dir / "systemd" / "user" / "fast-worker-agent.service"

    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    systemd_default = default_service_path(role="serve", platform_kind="systemd")
    assert systemd_default == (
        Path.home() / ".config" / "systemd" / "user" / "fast-worker-serve.service"
    )

    with pytest.raises(ValidationError):
        default_service_path(role="agent", platform_kind="windows")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 10. Pre-Launch Low Free-UMA Release, Non-Pausable GPU Defense & Real StateStore E2E
# ---------------------------------------------------------------------------


def test_prelaunch_low_free_uma_releases_job_and_heartbeats_pressured(tmp_path: Path) -> None:
    client = FakeCoordinatorClient()
    # Node is healthy at claim time (10 GiB free, > 2 GiB node floor), but job requires 24 GiB free.
    probe = FakeProbe(
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=18.0,
            total_mem_gb=64.0,
            swap_used_mib=0.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
        )
    )
    mock_exec = MockExecutor()
    big_job = _make_job(
        "gpu-big-uma",
        profile=Profile.GPU,
        min_free_mem_gb=24.0,
        fencing_token=5,
    )
    dispatched = {"done": False}
    client.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=big_job)
        if not dispatched["done"] and not dispatched.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.1,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: len(client.releases) == 1, message="expected low_free_uma release")
        assert client.releases[0] == ("gpu-big-uma", agent.node_id, 5, "low_free_uma")
        assert "gpu-big-uma" not in mock_exec.handles
        assert client.completions == []
        assert any(tel.burden_state == BurdenState.PRESSURED for _, tel in client.node_heartbeats)
    finally:
        agent.shutdown(grace_sec=0.5)


def test_strict_reservation_never_pauses_gpu_or_ane_jobs(tmp_path: Path) -> None:
    """Defense-in-depth: even if a non-CPU job arrives with pausable=True, NEVER pause it."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    # Construct unvalidated GPU job with pausable=True to test agent-level hard invariant.
    bad_gpu_spec = JobSpec(
        cmd=["true"],
        queue="gpu",
        workload_class=WorkloadClass.GPU_DECODE,
        pausable=True,
        demotable=False,
    )
    gpu_job = JobRecord(
        job_id="gpu-never-pause",
        spec=bad_gpu_spec,
        state=JobState.RUNNING,
        fencing_token=1,
        attempts=1,
    )
    bench_job = _make_job("bench-after-gpu", profile=Profile.BENCH, quiesce="strict")
    client.jobs["bench-after-gpu"] = bench_job

    stage = {"n": 0}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        stage["n"] += 1
        if stage["n"] == 1:
            return ClaimResult(job=gpu_job)
        if stage["n"] == 2:
            return ClaimResult(
                job=None,
                needs_strict_drain=True,
                reserved_job_id="bench-after-gpu",
                retry_after_sec=0.03,
            )
        if stage["n"] == 3:
            return ClaimResult(job=bench_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=3.0,
            strict_quiesce_wait_sec=2.0,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: "gpu-never-pause" in mock_exec.handles)
        # Wait until strict reservation begins.
        _wait_until(
            lambda: any(
                tel.burden_state == BurdenState.RESERVING_STRICT
                for _, tel in client.node_heartbeats
            ),
            message="strict reservation did not start",
        )
        time.sleep(0.08)
        # GPU job MUST NOT be paused and bench MUST wait for GPU job to drain naturally!
        assert mock_exec.handles["gpu-never-pause"].pause_calls == 0
        assert mock_exec.handles["gpu-never-pause"].is_paused is False
        assert "bench-after-gpu" not in mock_exec.handles

        # Finish GPU job -> bench launches cleanly.
        mock_exec.handles["gpu-never-pause"].finish()
        _wait_until(lambda: "bench-after-gpu" in mock_exec.handles)
        mock_exec.handles["bench-after-gpu"].finish()
        _wait_until(
            lambda: any(c["job_id"] == "bench-after-gpu" for c in client.completions),
        )
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)


def test_agent_end_to_end_with_real_state_store_and_job_executor(tmp_path: Path) -> None:
    """Verify WorkerAgent + real Wave 1A StateStore + real Wave 1C JobExecutor seamlessly cooperate."""
    store = StateStore(tmp_path / "queue.db")

    class _StoreClientAdapter(FakeCoordinatorClient):
        def register_node(
            self,
            node_id: str,
            caps: NodeCapabilities,
            *,
            config: NodeConfig | None = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec)
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "external_flock_busy",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: JobState | str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            rec_dict = receipt.to_dict() if isinstance(receipt, JobReceipt) else receipt
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=rec_dict,
                artifact_ids=artifact_ids,
            )

    adapter = _StoreClientAdapter()
    cpu_rec = store.submit_job(
        JobSpec.from_profile(
            Profile.CPU,
            [sys.executable, "-c", "import time; print('cpu-start', flush=True); time.sleep(0.15); print('cpu-end')"],
            est_sec=5.0,
        )
    )
    bench_rec = store.submit_job(
        JobSpec.from_profile(
            Profile.BENCH,
            [sys.executable, "-c", "print('bench-ok')"],
            quiesce="strict",
            est_sec=2.0,
        )
    )

    agent = WorkerAgent(
        adapter,
        AgentConfig(
            state_dir=tmp_path / "agent_state",
            node_id="e2e-node",
            legacy_gpu_lock_path=str(tmp_path / "e2e_gpu.lock"),
            burden_interval_sec=0.1,
            claim_poll_sec=0.03,
            lease_ttl_sec=10.0,
            lease_heartbeat_sec=0.2,
            log_flush_interval_sec=0.04,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=5.0,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent.start()
    try:
        _wait_until(
            lambda: (
                store.get_job(cpu_rec.job_id).state == JobState.SUCCEEDED
                and store.get_job(bench_rec.job_id).state == JobState.SUCCEEDED
            ),
            timeout=10.0,
            message="real StateStore jobs did not both succeed",
        )
        done_bench = store.get_job(bench_rec.job_id)
        assert done_bench.exit_code == 0
        assert done_bench.receipt is not None
        parsed_receipt = JobReceipt.from_dict(done_bench.receipt)
        assert parsed_receipt.node_id == "e2e-node"
        assert parsed_receipt.quiesce_mode == "strict"
        assert b"bench-ok" in b"".join(adapter.log_chunks[bench_rec.job_id])
        assert b"cpu-end" in b"".join(adapter.log_chunks[cpu_rec.job_id])
    finally:
        agent.shutdown(grace_sec=1.0)
        store.close()


# ---------------------------------------------------------------------------
# 11. Blind Code Review Regression Tests (P0-1 through P2-7)
# ---------------------------------------------------------------------------


def test_p0_1_strict_reservation_no_sigstop_sigcont_thrash_when_claim2_needs_drain(
    tmp_path: Path,
) -> None:
    """P0-1: when claim2 returns needs_strict_drain=True with paused CPU jobs, resume once and drain naturally."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    cpu_pausable = _make_job("cpu-pause-thrash", profile=Profile.CPU, pausable=True)
    bench_job = _make_job("bench-after-drain", profile=Profile.BENCH, quiesce="strict")
    client.jobs["bench-after-drain"] = bench_job

    claim_stage = {"n": 0}
    saw_claim2_needs_drain = threading.Event()

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        claim_stage["n"] += 1
        n = claim_stage["n"]
        if n == 1:
            return ClaimResult(job=cpu_pausable)
        if n == 2:
            return ClaimResult(
                job=None,
                needs_strict_drain=True,
                reserved_job_id="bench-after-drain",
                retry_after_sec=0.03,
                reason="strict_needs_drain",
            )
        if n == 3:
            # Simulate coordinator still seeing paused cpu_pausable as active -> needs_strict_drain!
            assert mock_exec.handles["cpu-pause-thrash"].is_paused is True
            saw_claim2_needs_drain.set()
            return ClaimResult(
                job=None,
                needs_strict_drain=True,
                reserved_job_id="bench-after-drain",
                retry_after_sec=0.03,
                reason="strict_needs_drain",
            )
        if n == 4:
            # Must only arrive AFTER cpu-pause-thrash finished naturally without re-pausing!
            assert mock_exec.handles["cpu-pause-thrash"].is_running is False
            return ClaimResult(job=bench_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.5,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=5.0,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        assert saw_claim2_needs_drain.wait(timeout=5.0), "claim2 was not called"
        # Wait until cpu-pause-thrash is resumed for natural drain.
        _wait_until(
            lambda: mock_exec.handles["cpu-pause-thrash"].resume_calls == 1
            and mock_exec.handles["cpu-pause-thrash"].is_paused is False,
            message="previously paused job was not resumed after claim2 needs_strict_drain",
        )
        # Let time pass while cpu-pause-thrash is still running -> MUST NOT re-pause / thrash!
        time.sleep(0.18)
        assert mock_exec.handles["cpu-pause-thrash"].pause_calls == 1
        assert mock_exec.handles["cpu-pause-thrash"].resume_calls == 1
        assert mock_exec.handles["cpu-pause-thrash"].is_paused is False
        assert "bench-after-drain" not in mock_exec.handles
        assert claim_stage["n"] == 3

        # Finish cpu-pause-thrash naturally -> quiescence + claim2 succeeds and launches bench!
        mock_exec.handles["cpu-pause-thrash"].finish()
        _wait_until(
            lambda: "bench-after-drain" in mock_exec.handles,
            message="bench job did not launch after previously paused CPU job finished naturally",
        )
        assert mock_exec.handles["cpu-pause-thrash"].pause_calls == 1
        assert mock_exec.handles["cpu-pause-thrash"].resume_calls == 1

        mock_exec.handles["bench-after-drain"].finish()
        _wait_until(
            lambda: any(c["job_id"] == "bench-after-drain" for c in client.completions),
            message="bench job did not complete",
        )
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)


def test_p1_2_shutdown_mid_claim_rpc_releases_late_job_and_closes_probe_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-2: shutdown() during in-flight claim_job releases the late job and closes probe strictly last."""

    class _SpyProbe(FakeProbe):
        def __init__(self) -> None:
            super().__init__()
            self.closed = False
            self.sample_after_close = False

        def sample_burden(self) -> HostBurdenSample:
            with self._lock:
                if self.closed:
                    self.sample_after_close = True
                return replace(self._sample, timestamp=time.time())

        def close(self) -> None:
            with self._lock:
                self.closed = True

    spy_probe = _SpyProbe()
    monkeypatch.setattr("fast_worker.agent.create_telemetry_probe", lambda **_: spy_probe)

    client = FakeCoordinatorClient()
    mock_exec = MockExecutor()
    late_job = _make_job("late-job-rpc", profile=Profile.CPU, fencing_token=11)

    in_claim_rpc = threading.Event()
    unblock_claim_rpc = threading.Event()
    returned_once = {"done": False}

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        if not returned_once["done"]:
            returned_once["done"] = True
            in_claim_rpc.set()
            unblock_claim_rpc.wait(timeout=5.0)
            return ClaimResult(job=late_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_handler

    # probe=None so WorkerAgent owns spy_probe and must close it strictly last.
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.04,
            claim_poll_sec=0.02,
        ),
        probe=None,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        assert in_claim_rpc.wait(timeout=5.0), "claim_job RPC did not start"

        # Invoke two concurrent shutdown() calls while claim_job is blocked mid-RPC.
        t1 = threading.Thread(target=lambda: agent.shutdown(grace_sec=0.1))
        t2 = threading.Thread(target=lambda: agent.shutdown(grace_sec=0.1))
        t1.start()
        t2.start()

        # While claim_job is still blocked, probe MUST NOT be closed yet!
        time.sleep(0.15)
        assert spy_probe.closed is False

        # Release the mid-flight claim_job RPC so it returns late_job during shutdown.
        unblock_claim_rpc.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not t1.is_alive() and not t2.is_alive()

        assert "late-job-rpc" not in mock_exec.handles
        assert ("late-job-rpc", agent.node_id, 11, "agent_shutdown") in client.releases
        assert spy_probe.closed is True
        assert spy_probe.sample_after_close is False
        assert agent._claim_thread is None  # noqa: SLF001
        assert agent._burden_thread is None  # noqa: SLF001
        assert len(agent._job_threads) == 0  # noqa: SLF001
    finally:
        unblock_claim_rpc.set()
        agent.shutdown(grace_sec=0.5)


def test_p1_3_eviction_failure_holds_contended_external_cooldown_without_hot_loop(
    tmp_path: Path,
) -> None:
    """P1-3: eviction failure sets 5s CONTENDED_EXTERNAL cooldown (external_flock_held=False) preventing hot-loop."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()
    bench_job = _make_job("bench-cooldown", profile=Profile.BENCH, quiesce="strict", fencing_token=6)

    evict_calls = {"count": 0}

    class _BusyEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            evict_calls["count"] += 1
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=1,
                attempts=1,
                elapsed_ms=2.0,
                reason="server_busy",
            )

    claim_telemetry_after_release: list[NodeTelemetry] = []

    def _claim_handler(
        node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None
    ) -> ClaimResult:
        if client.releases and telemetry is not None:
            claim_telemetry_after_release.append(telemetry)
        # Coordinator refuses to dispatch strict jobs while node reports CONTENDED_EXTERNAL.
        if telemetry is not None and telemetry.burden_state == BurdenState.CONTENDED_EXTERNAL:
            return ClaimResult(job=None, retry_after_sec=0.03)
        return ClaimResult(job=bench_job)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:19999",),
            burden_interval_sec=0.05,
            claim_poll_sec=0.03,
            strict_quiesce_wait_sec=0.08,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
        evictor=_BusyEvictor(),
    )
    agent.start()
    try:
        _wait_until(
            lambda: len(client.releases) == 1,
            message="initial strict job was not released on eviction failure",
        )
        evicts_after_first = evict_calls["count"]
        hbs_at_release = len(client.node_heartbeats)

        # Wait for several subsequent claim polls AND burden heartbeats during the 5s cooldown.
        _wait_until(
            lambda: len(claim_telemetry_after_release) >= 3
            and len(client.node_heartbeats) >= hbs_at_release + 2,
            message="expected subsequent claims and heartbeats during cooldown",
        )

        # Must NOT hot-loop re-claiming & re-evicting!
        assert len(client.releases) == 1
        assert evict_calls["count"] == evicts_after_first
        assert all(
            t.burden_state == BurdenState.CONTENDED_EXTERNAL and t.external_flock_held is False
            for t in claim_telemetry_after_release
        )
        post_hbs = [t for _, t in client.node_heartbeats[hbs_at_release:]]
        assert all(
            t.burden_state == BurdenState.CONTENDED_EXTERNAL and t.external_flock_held is False
            for t in post_hbs
        )
    finally:
        agent.shutdown(grace_sec=0.5)


def test_p1_4_direct_strict_precheck_handles_409_shutdown_and_cancel_promptly(
    tmp_path: Path,
) -> None:
    """P1-4: direct strict eviction slices timeout <= 1s and handles 409, shutdown, and cancel in strict order."""
    # Subtest A: 409 FencingAbortError during slow eviction -> wakes promptly, no release/complete, no materialize.
    client_a = FakeCoordinatorClient()
    mock_exec_a = MockExecutor()
    sync_calls_a: list[str] = []

    class _SpySyncer:
        def materialize_for_job(self, job: JobRecord, c: CoordinatorClient, work_root: Path) -> Path:
            sync_calls_a.append(job.job_id)
            return tmp_path

        def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
            return None

    observed_slices: list[float] = []

    class _SlowBusyEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            observed_slices.append(timeout_sec)
            time.sleep(min(timeout_sec, 0.12))
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=1,
                attempts=1,
                elapsed_ms=10.0,
                reason="server_busy",
            )

    job_a = _make_job("bench-409", profile=Profile.BENCH, quiesce="strict", fencing_token=2)
    sent_a = {"done": False}
    client_a.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_a)
        if not sent_a["done"] and not sent_a.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    client_a.heartbeat_job_handler = lambda jid, n, ft, ttl: (_ for _ in ()).throw(
        FencingAbortError("stale token")
    )

    agent_a = WorkerAgent(
        client_a,
        AgentConfig(
            state_dir=tmp_path / "a",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:19991",),
            claim_poll_sec=0.02,
            lease_ttl_sec=0.3,
            lease_heartbeat_sec=0.03,
            strict_quiesce_wait_sec=10.0,
        ),
        probe=FakeProbe(),
        executor=mock_exec_a,  # type: ignore[arg-type]
        syncer=_SpySyncer(),
        evictor=_SlowBusyEvictor(),
    )
    t0 = time.monotonic()
    agent_a.start()
    try:
        _wait_until(
            lambda: len(observed_slices) >= 1 and "bench-409" not in agent_a._active_jobs,  # noqa: SLF001
            timeout=2.5,
            message="409 FencingAbortError did not wake slow eviction promptly",
        )
        assert time.monotonic() - t0 < 2.0
        assert all(s <= 1.0 + 1e-6 for s in observed_slices)
        assert client_a.releases == []
        assert client_a.completions == []
        assert sync_calls_a == []
        assert not any(
            t.burden_state == BurdenState.CONTENDED_EXTERNAL
            for _, t in client_a.node_heartbeats
        )
    finally:
        agent_a.shutdown(grace_sec=0.5)

    # Subtest B: shutdown() during slow eviction -> wakes promptly and releases with agent_shutdown.
    client_b = FakeCoordinatorClient()
    evict_started = threading.Event()

    class _SlowShutdownEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            assert timeout_sec <= 1.0 + 1e-6
            evict_started.set()
            time.sleep(min(timeout_sec, 0.12))
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=1,
                attempts=1,
                elapsed_ms=10.0,
                reason="server_busy",
            )

    job_b = _make_job("bench-shut", profile=Profile.BENCH, quiesce="strict", fencing_token=3)
    sent_b = {"done": False}
    client_b.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_b)
        if not sent_b["done"] and not sent_b.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_b = WorkerAgent(
        client_b,
        AgentConfig(
            state_dir=tmp_path / "b",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:19992",),
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=10.0,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
        evictor=_SlowShutdownEvictor(),
    )
    agent_b.start()
    assert evict_started.wait(timeout=5.0)
    t_shut = time.monotonic()
    agent_b.shutdown(grace_sec=0.05)
    assert time.monotonic() - t_shut < 2.0
    assert ("bench-shut", agent_b.node_id, 3, "agent_shutdown") in client_b.releases
    assert client_b.completions == []

    # Subtest C: cancel_requested during slow eviction -> completes as CANCELLED (no release).
    client_c = FakeCoordinatorClient()
    job_c = _make_job("bench-cancel", profile=Profile.BENCH, quiesce="strict", fencing_token=4)
    sent_c = {"done": False}
    client_c.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_c)
        if not sent_c["done"] and not sent_c.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    client_c.heartbeat_job_handler = lambda jid, n, ft, ttl: LeaseHeartbeatResult(
        abort=False, cancel_requested=True
    )
    agent_c = WorkerAgent(
        client_c,
        AgentConfig(
            state_dir=tmp_path / "c",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:19993",),
            claim_poll_sec=0.02,
            lease_ttl_sec=0.3,
            lease_heartbeat_sec=0.03,
            strict_quiesce_wait_sec=10.0,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
        evictor=_SlowBusyEvictor(),
    )
    agent_c.start()
    try:
        _wait_until(
            lambda: len(client_c.completions) == 1,
            timeout=2.5,
            message="cancelled direct strict job did not complete as CANCELLED",
        )
        assert client_c.completions[0]["job_id"] == "bench-cancel"
        assert client_c.completions[0]["state"] == "cancelled"
        assert client_c.releases == []
    finally:
        agent_c.shutdown(grace_sec=0.5)


def test_p2_6_agent_config_slot_overrides_cpu_zero_clamp_and_linux_gpu_ane(
    tmp_path: Path,
) -> None:
    """P2-6: cpu_slots=0, cpu_slots < hw.cpu_cores clamping, and Linux gpu_slots/ane_slots overrides."""
    darwin_probe = FakeProbe()  # 16 cpu (12 perf, 4 eff), 40 gpu, 16 ane

    # cpu_slots=0 must keep cpu_cores=0 (not restored by NodeCapabilities.__post_init__!).
    c0 = FakeCoordinatorClient()
    a0 = WorkerAgent(
        c0,
        AgentConfig(state_dir=tmp_path / "c0", cpu_slots=0, legacy_gpu_lock_path=None),
        probe=darwin_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    assert a0._caps.cpu_cores == 0  # noqa: SLF001
    assert a0._caps.perf_cores == 0  # noqa: SLF001
    assert a0._caps.eff_cores == 0  # noqa: SLF001
    assert a0._caps.has_eff_cores is False  # noqa: SLF001

    # cpu_slots=6 (< perf_cores=12) clamps perf_cores=6, eff_cores=0, has_eff_cores=False.
    a6 = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(state_dir=tmp_path / "c6", cpu_slots=6, legacy_gpu_lock_path=None),
        probe=darwin_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    assert a6._caps.cpu_cores == 6  # noqa: SLF001
    assert a6._caps.perf_cores == 6  # noqa: SLF001
    assert a6._caps.eff_cores == 0  # noqa: SLF001
    assert a6._caps.has_eff_cores is False  # noqa: SLF001

    # cpu_slots=14 clamps perf_cores=12, eff_cores=2, has_eff_cores=True.
    a14 = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(state_dir=tmp_path / "c14", cpu_slots=14, legacy_gpu_lock_path=None),
        probe=darwin_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    assert a14._caps.cpu_cores == 14  # noqa: SLF001
    assert a14._caps.perf_cores == 12  # noqa: SLF001
    assert a14._caps.eff_cores == 2  # noqa: SLF001
    assert a14._caps.has_eff_cores is True  # noqa: SLF001

    # Linux hw with gpu_cores=0, ane_cores=0 + explicit gpu_slots=2, ane_slots=1.
    linux_probe = FakeProbe(
        hw=HostHardwareProfile(
            os="linux",
            arch="x86_64",
            hostname="linux-gpu.internal",
            node_id="linux-gpu",
            brand="AMD EPYC",
            chip_family=None,
            hw_model="epyc",
            mem_gb=64.0,
            cpu_cores=32,
            perf_cores=32,
            eff_cores=0,
            has_eff_cores=False,
            gpu_cores=0,
            has_nax=False,
            ane_cores=0,
            os_version="6.8",
        )
    )
    alin = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(
            state_dir=tmp_path / "lin",
            gpu_slots=2,
            ane_slots=1,
            legacy_gpu_lock_path=None,
        ),
        probe=linux_probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    assert alin._caps.gpu_cores == 2  # noqa: SLF001
    assert alin._caps.ane_cores == 1  # noqa: SLF001


def test_p2_7_hardening_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-7: unstarted shutdown heartbeat skip, acquiring_legacy_lock, permanent http_error, log retry, spawn rollback."""
    # 1. Unstarted agent.shutdown() skips DRAINING heartbeat, and 404 during shutdown skips re-register.
    client_unstarted = FakeCoordinatorClient()
    agent_unstarted = WorkerAgent(
        client_unstarted,
        AgentConfig(state_dir=tmp_path / "unstarted", legacy_gpu_lock_path=None),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    agent_unstarted.shutdown(grace_sec=0.1)
    assert client_unstarted.node_heartbeats == []
    assert client_unstarted.register_calls == []
    # Even if a status heartbeat fires while shutdown_requested=True and coordinator returns 404, never re-register.
    client_unstarted.heartbeat_node_handler = lambda nid, tel: (_ for _ in ()).throw(
        NotFoundError("gone")
    )
    agent_unstarted._push_status_heartbeat(override_state=BurdenState.DRAINING)  # noqa: SLF001
    assert client_unstarted.register_calls == []

    # 2. acquiring_legacy_lock prevents false external_flock=True while executor.launch() holds flock.
    lock_file = tmp_path / "self_gpu.lock"
    lock_file.write_text("", encoding="utf-8")
    in_launch = threading.Event()
    proceed_launch = threading.Event()
    observed_self_holds: list[bool] = []
    observed_ext_flock: list[bool] = []

    class _SlowLockExecutor:
        def launch(self, spec: ExecutionSpec) -> MockHandle:
            from fast_worker.legacy_lock import LegacyFlockGuard

            # Use bounded-retry LegacyFlockGuard (matching real JobExecutor) so a concurrent
            # burden-thread is_lock_busy() probe cannot trigger a spurious one-shot BlockingIOError.
            guard = LegacyFlockGuard(lock_file)
            guard.acquire_nonblocking(retry_sec=2.0, poll_sec=0.005)
            try:
                in_launch.set()
                proceed_launch.wait(timeout=5.0)
            finally:
                guard.release()
            ev = threading.Event()
            ev.set()
            return MockHandle(spec, pgid=55555, finish_event=ev)

    client_lk = FakeCoordinatorClient()
    gpu_j = _make_job("gpu-self-lock", profile=Profile.GPU)
    sent_lk = {"done": False}
    client_lk.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=gpu_j)
        if not sent_lk["done"] and not sent_lk.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_lk = WorkerAgent(
        client_lk,
        AgentConfig(
            state_dir=tmp_path / "lk",
            legacy_gpu_lock_path=str(lock_file),
            burden_interval_sec=1.0,
            claim_poll_sec=0.02,
        ),
        probe=FakeProbe(),
        executor=_SlowLockExecutor(),  # type: ignore[arg-type]
    )
    agent_lk.start()
    try:
        assert in_launch.wait(timeout=5.0)
        snap = agent_lk._snapshot_managed_state()  # noqa: SLF001
        observed_self_holds.append(snap["self_holds_lock"])
        observed_ext_flock.append(
            agent_lk._probe_external_flock(  # noqa: SLF001
                lock_path=snap["lock_path"],
                self_holds_lock=snap["self_holds_lock"],
                flock_cooldown=snap["flock_cooldown"],
            )
        )
        proceed_launch.set()
        _wait_until(lambda: len(client_lk.completions) == 1)
    finally:
        proceed_launch.set()
        agent_lk.shutdown(grace_sec=0.5)
    assert observed_self_holds == [True]
    assert observed_ext_flock == [False]

    # 3. Permanent http_error from evictor fails immediately on attempt 1 (no retry loop).
    http_err_calls = {"n": 0}

    class _HttpErrorEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            http_err_calls["n"] += 1
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=1,
                attempts=1,
                elapsed_ms=2.0,
                reason="http_error",
                detail="HTTP 500: Internal Server Error",
            )

    agent_ev = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(state_dir=tmp_path / "ev", legacy_gpu_lock_path=None),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
        evictor=_HttpErrorEvictor(),
    )
    ok_ev, servers_ev = agent_ev._run_eviction(  # noqa: SLF001
        ["http://127.0.0.1:19995"], timeout_sec=5.0
    )
    assert ok_ev is False
    assert servers_ev == []
    assert http_err_calls["n"] == 1

    # 4. _LocalLogShipper.stop_and_final_flush retries up to 3 times on transient errors.
    from fast_worker.agent import _ActiveJob, _LocalLogShipper

    flaky_client = FakeCoordinatorClient()
    append_attempts = {"n": 0}
    orig_append = flaky_client.append_job_logs

    def _flaky_append(jid: str, nid: str, ft: int, data: bytes | str) -> dict[str, Any]:
        append_attempts["n"] += 1
        if append_attempts["n"] < 3:
            raise OSError("transient network blip")
        return orig_append(jid, nid, ft, data)

    flaky_client.append_job_logs = _flaky_append  # type: ignore[method-assign]
    log_file = tmp_path / "retry.log"
    log_file.write_bytes(b"final-trailing-bytes\n")
    entry_log = _ActiveJob(job=_make_job("job-log-retry"), fencing_token=1)
    shipper = _LocalLogShipper(
        log_path=log_file,
        entry=entry_log,
        node_id="node-1",
        client=flaky_client,
        interval_sec=5.0,
        on_fencing_abort=lambda *_a, **_kw: None,
    )
    shipper.stop_and_final_flush()
    assert append_attempts["n"] == 3
    assert b"".join(flaky_client.log_chunks["job-log-retry"]) == b"final-trailing-bytes\n"

    # 5. _spawn_job rolls back _active_jobs/_job_threads/_reserving_strict_job_id if thread.start() raises,
    #    and _execute_strict_reservation resumes paused_handles instead of clearing them early.
    client_rb = FakeCoordinatorClient()
    agent_rb = WorkerAgent(
        client_rb,
        AgentConfig(state_dir=tmp_path / "rb", legacy_gpu_lock_path=None),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    strict_rb_job = _make_job("bench-spawn-fail", profile=Profile.BENCH, quiesce="strict")
    paused_handle = MockHandle(
        ExecutionSpec(job_id="cpu-paused-rb", cmd=["true"], pausable=True),
        pgid=60001,
    )
    assert paused_handle.pause() is True

    def _fail_start(self_thr: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", _fail_start)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        agent_rb._spawn_job(strict_rb_job, paused_handles=[paused_handle])  # noqa: SLF001

    assert "bench-spawn-fail" not in agent_rb._active_jobs  # noqa: SLF001
    assert len(agent_rb._job_threads) == 0  # noqa: SLF001
    assert agent_rb._reserving_strict_job_id is None  # noqa: SLF001

    # Also test _execute_strict_reservation rollback preserves and resumes paused_handles!
    cpu_entry = _ActiveJob(
        job=_make_job("cpu-paused-rb", profile=Profile.CPU, pausable=True),
        fencing_token=1,
        handle=paused_handle,  # type: ignore[arg-type]
        phase="running",
    )
    agent_rb._active_jobs["cpu-paused-rb"] = cpu_entry  # noqa: SLF001
    paused_handle.resume()  # reset to running unpaused so _execute_strict_reservation pauses it
    client_rb.claim_handler = lambda n, ttl, tel: ClaimResult(job=strict_rb_job)
    agent_rb._execute_strict_reservation("bench-spawn-fail")  # noqa: SLF001
    assert paused_handle.is_paused is False
    assert paused_handle.pause_calls == 2
    assert paused_handle.resume_calls == 2
    assert agent_rb._reserving_strict_job_id is None  # noqa: SLF001
    assert "bench-spawn-fail" not in agent_rb._active_jobs  # noqa: SLF001


def test_pausable_cpu_sigstop_strict_bench_and_sigcont_resume_real_store_and_executor(
    tmp_path: Path,
) -> None:
    """Real StateStore + real JobExecutor E2E: pausable=True CPU job is SIGSTOP'd while strict bench
    claims & runs cleanly with zero thrashing, then SIGCONT-resumed and completes after bench finishes."""
    from fast_worker.placement import list_pgid_pids

    store = StateStore(tmp_path / "pausable_strict_e2e.db")
    claim_events: list[tuple[str | None, bool, str | None]] = []

    class _TrackingStoreAdapter(FakeCoordinatorClient):
        def register_node(
            self,
            node_id: str,
            caps: NodeCapabilities,
            *,
            config: NodeConfig | None = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            res = store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)
            if res.job is not None or res.needs_strict_drain:
                claim_events.append(
                    (
                        res.job.job_id if res.job is not None else None,
                        res.needs_strict_drain,
                        res.reserved_job_id,
                    )
                )
            return res

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec)
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "external_flock_busy",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: JobState | str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            rec_dict = receipt.to_dict() if isinstance(receipt, JobReceipt) else receipt
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=rec_dict,
                artifact_ids=artifact_ids,
            )

    adapter = _TrackingStoreAdapter()
    cpu_ready = tmp_path / "cpu.ready"
    cpu_ticks = tmp_path / "cpu.ticks"
    cpu_stop = tmp_path / "cpu.stop"
    bench_report = tmp_path / "bench.report.json"

    cpu_script = (
        "import os, pathlib, time\n"
        f"ready = pathlib.Path({str(cpu_ready)!r})\n"
        f"ticks = pathlib.Path({str(cpu_ticks)!r})\n"
        f"stop = pathlib.Path({str(cpu_stop)!r})\n"
        "ready.write_text(str(os.getpgrp()), encoding='utf-8')\n"
        "while not stop.exists():\n"
        "    with open(ticks, 'a', encoding='utf-8') as fh:\n"
        "        fh.write(f'{time.monotonic():.6f}\\n')\n"
        "        fh.flush()\n"
        "    time.sleep(0.03)\n"
        "print('CPU_RESUMED_AND_DONE', flush=True)\n"
    )
    bench_script = (
        "import json, pathlib, time\n"
        f"ticks = pathlib.Path({str(cpu_ticks)!r})\n"
        f"report = pathlib.Path({str(bench_report)!r})\n"
        "def _count():\n"
        "    return len(ticks.read_text(encoding='utf-8').splitlines()) if ticks.exists() else 0\n"
        "start_n = _count()\n"
        "time.sleep(0.35)\n"
        "end_n = _count()\n"
        "report.write_text(json.dumps({'start_n': start_n, 'end_n': end_n}), encoding='utf-8')\n"
        "print('BENCH_STRICT_OK', flush=True)\n"
    )

    cpu_rec = store.submit_job(
        JobSpec.from_profile(
            Profile.CPU,
            [sys.executable, "-c", cpu_script],
            est_sec=20.0,
            mem_gb=2.0,
            pausable=True,
        ),
        job_id="cpu-pausable-e2e",
    )

    agent = WorkerAgent(
        adapter,
        AgentConfig(
            state_dir=tmp_path / "agent_state",
            node_id="e2e-pausable-node",
            legacy_gpu_lock_path=str(tmp_path / "pausable_gpu.lock"),
            burden_interval_sec=0.1,
            claim_poll_sec=0.03,
            lease_ttl_sec=10.0,
            lease_heartbeat_sec=0.2,
            log_flush_interval_sec=0.04,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=5.0,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent.start()
    cpu_pgid: int | None = None
    try:
        # 1. Wait until pausable CPU job is live and actively emitting ticks.
        _wait_until(
            lambda: cpu_ready.exists()
            and cpu_ticks.exists()
            and len(cpu_ticks.read_text(encoding="utf-8").splitlines()) >= 2,
            timeout=10.0,
            message="pausable CPU job did not start emitting ticks",
        )
        cpu_pgid = int(cpu_ready.read_text(encoding="utf-8").strip())

        # 2. Submit strict bench job -> agent must SIGSTOP cpu-pausable and claim/run bench immediately!
        bench_rec = store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                [sys.executable, "-c", bench_script],
                quiesce="strict",
                est_sec=2.0,
                mem_gb=8.0,
            ),
            job_id="bench-strict-e2e",
        )

        # Wait for bench to complete while cpu_stop does NOT yet exist (proving bench did NOT wait
        # for cpu-pausable to finish naturally!).
        _wait_until(
            lambda: store.get_job(bench_rec.job_id).state == JobState.SUCCEEDED,
            timeout=10.0,
            message="strict bench job did not succeed while pausable CPU job was paused",
        )
        assert bench_report.exists()
        bench_data = json.loads(bench_report.read_text(encoding="utf-8"))
        # Zero CPU ticks during the entire 350ms strict bench window proves real OS SIGSTOP!
        assert bench_data["end_n"] == bench_data["start_n"], (
            f"pausable CPU job continued ticking during strict bench: {bench_data}"
        )
        # CPU job must still be RUNNING (resumed after bench), NOT prematurely terminated.
        assert store.get_job(cpu_rec.job_id).state == JobState.RUNNING

        # 3. Verify CPU job genuinely resumed via SIGCONT (emits new ticks after bench ends).
        _wait_until(
            lambda: len(cpu_ticks.read_text(encoding="utf-8").splitlines())
            > bench_data["end_n"] + 1,
            timeout=10.0,
            message="pausable CPU job did not resume emitting ticks after strict bench completed",
        )

        # 4. Signal CPU job to exit cleanly and verify both receipts + zero thrashing.
        cpu_stop.write_text("STOP", encoding="utf-8")
        _wait_until(
            lambda: store.get_job(cpu_rec.job_id).state == JobState.SUCCEEDED,
            timeout=10.0,
            message="pausable CPU job did not succeed after resume",
        )

        done_cpu = store.get_job(cpu_rec.job_id)
        done_bench = store.get_job(bench_rec.job_id)
        assert done_cpu.exit_code == 0
        assert done_bench.exit_code == 0
        assert done_cpu.receipt is not None
        assert done_cpu.receipt["extra"]["paused_count"] == 1
        assert b"CPU_RESUMED_AND_DONE" in b"".join(adapter.log_chunks[cpu_rec.job_id])
        assert b"BENCH_STRICT_OK" in b"".join(adapter.log_chunks[bench_rec.job_id])

        # Exact claim sequence: cpu claimed -> single strict drain request -> bench claimed (zero thrash!).
        assert claim_events == [
            ("cpu-pausable-e2e", False, None),
            (None, True, "bench-strict-e2e"),
            ("bench-strict-e2e", False, None),
        ], f"Unexpected claim sequence (thrashing?): {claim_events}"
    finally:
        cpu_stop.write_text("STOP", encoding="utf-8")
        agent.shutdown(grace_sec=2.0)
        store.close()
        if cpu_pgid is not None:
            assert list_pgid_pids(cpu_pgid) == []


# ---------------------------------------------------------------------------
# 11. Iteration Features: Leak-Safe Node ID, Zero-Lock Preflight, Weight Auto-Scan,
#     Live Liveness & Flock Holder, Row-61 Receipts, APFS CoW Overlay & Rsync Pull
# ---------------------------------------------------------------------------


def test_derive_node_id_leak_safe_slug_and_lazy_probe_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fs-sgkq: leak-safe hardware slug, explicit override passthrough, lazy probe & fallback."""
    from fast_worker import telemetry as telemetry_mod

    secret_host = "private-workstation-99.corp.local"
    h6 = hashlib.sha256(secret_host.encode("utf-8")).hexdigest()[:6]

    # Explicit override always passes through verbatim (sanitized), never probing telemetry.
    probe_calls = {"n": 0}

    def _boom_probe() -> Any:
        probe_calls["n"] += 1
        raise AssertionError("probe_host_capabilities should not be called")

    monkeypatch.setattr(telemetry_mod, "probe_host_capabilities", _boom_probe, raising=False)
    assert derive_node_id("explicit-gpu-01", hostname=secret_host) == "explicit-gpu-01"
    assert (
        derive_node_id(None, hostname=secret_host, chip="Apple M4 Pro", ram_gb=48.0)
        == f"m4pro-48g-{h6}"
    )
    assert derive_node_id(None, hostname=secret_host, chip="arm64") == f"arm64-{h6}"
    assert derive_node_id(None, hostname=secret_host, chip="") == f"node-{h6}"
    assert probe_calls["n"] == 0

    # When neither explicit nor (chip, ram_gb) is given, lazily calls telemetry.probe_host_capabilities().
    def _fake_probe() -> NodeCapabilities:
        probe_calls["n"] += 1
        return NodeCapabilities(chip_family="M4 Pro", arch="arm64", mem_gb=48.0)

    monkeypatch.setattr(telemetry_mod, "probe_host_capabilities", _fake_probe, raising=False)
    slug = derive_node_id(None, hostname=secret_host)
    assert slug == f"m4pro-48g-{h6}"
    assert "private-workstation" not in slug
    assert "corp" not in slug
    assert probe_calls["n"] == 1
    # Deterministic across repeated calls.
    assert derive_node_id(None, hostname=secret_host) == slug

    # Fail-soft to platform.machine() when probe raises.
    def _failing_probe() -> Any:
        raise RuntimeError("sysctl unavailable")

    monkeypatch.setattr(telemetry_mod, "probe_host_capabilities", _failing_probe, raising=False)
    monkeypatch.setattr("fast_worker.agent.platform.machine", lambda: "arm64")
    fallback_slug = derive_node_id(None, hostname=secret_host)
    assert fallback_slug == f"arm64-{h6}"
    assert "private-workstation" not in fallback_slug

    # Fail-soft to node-<6hex> if platform.machine() is empty.
    monkeypatch.setattr("fast_worker.agent.platform.machine", lambda: "")
    assert derive_node_id(None, hostname=secret_host) == f"node-{h6}"


def test_zero_lock_preflight_fail_fast_timeout_and_success(tmp_path: Path) -> None:
    """fs-hv9y: preflight fails fast BEFORE eviction, quiescence, or flock, and runs normally on exit 0."""
    workdir = tmp_path / "job_wd"
    workdir.mkdir()
    lock_file = tmp_path / "held_gpu.lock"
    lock_file.write_text("", encoding="utf-8")

    # Hold external flock so any attempt to acquire legacy_flock would immediately raise LegacyLockBusyError!
    ext_fd = os.open(str(lock_file), os.O_RDWR)
    fcntl.flock(ext_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        evict_calls = {"n": 0}
        quiesce_calls = {"n": 0}

        class _NeverCalledEvictor:
            def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
                evict_calls["n"] += 1
                return EvictionResult(
                    url=url,
                    ok=True,
                    state="UNLOADED",
                    evicted=True,
                    active_requests=0,
                    attempts=1,
                    elapsed_ms=1.0,
                )

        def _counting_quiesce(**kwargs: Any) -> QuiescenceReport:
            quiesce_calls["n"] += 1
            return QuiescenceReport(
                quiescent=True,
                contender_count=0,
                categories=[],
                contenders=[],
                agx_util_pct=0.0,
                external_flock_held=False,
                reason="quiescent",
            )

        # Subtest A: strict BENCH job whose preflight exits 7 -> fails immediately with zero lock/evict/launch!
        client_a = FakeCoordinatorClient()
        mock_exec_a = MockExecutor()
        bad_bench = _make_job(
            "bench-preflight-fail",
            profile=Profile.BENCH,
            quiesce="strict",
            cwd=str(workdir),
            preflight_cmd="echo 'missing weights file' >&2; exit 7",
            fencing_token=3,
        )
        sent_a = {"done": False}
        client_a.claim_handler = lambda n, ttl, tel: (
            ClaimResult(job=bad_bench)
            if not sent_a["done"] and not sent_a.__setitem__("done", True)
            else ClaimResult(job=None, retry_after_sec=0.05)
        )

        agent_a = WorkerAgent(
            client_a,
            AgentConfig(
                state_dir=tmp_path / "state_a",
                legacy_gpu_lock_path=str(lock_file),
                evict_server_urls=("http://127.0.0.1:19997",),
                burden_interval_sec=5.0,
                claim_poll_sec=0.02,
                auto_scan_weights=False,
            ),
            probe=FakeProbe(),
            executor=mock_exec_a,  # type: ignore[arg-type]
            evictor=_NeverCalledEvictor(),
            quiescence_checker=_counting_quiesce,
        )
        agent_a.start()
        try:
            _wait_until(
                lambda: len(client_a.completions) == 1,
                timeout=5.0,
                message="preflight failure did not complete job promptly",
            )
        finally:
            agent_a.shutdown(grace_sec=0.5)

        comp_a = client_a.completions[0]
        assert comp_a["job_id"] == "bench-preflight-fail"
        assert comp_a["state"] == "failed"
        assert comp_a["exit_code"] == 7
        assert "preflight_failed" in (comp_a["failure_reason"] or "")
        assert "missing weights file" in (comp_a["failure_reason"] or "")
        assert client_a.releases == []
        assert mock_exec_a.handles == {}
        assert evict_calls["n"] == 0
        # Only registration/claim quiescence scan ran; never strict precheck eviction or executor launch!
        receipt_a = JobReceipt.from_dict(comp_a["receipt"])
        assert receipt_a.exit_code == 7
        assert receipt_a.extra.get("preflight_failed") is True
        assert receipt_a.valid_row61 is False
        shipped_a = b"".join(client_a.log_chunks.get("bench-preflight-fail", [])).decode("utf-8")
        assert "preflight failed" in shipped_a
        assert "missing weights file" in shipped_a

        # Subtest B: preflight timeout fails promptly and cleans up child PGID without locking/evicting.
        client_b = FakeCoordinatorClient()
        mock_exec_b = MockExecutor()
        slow_pf = _make_job(
            "bench-preflight-timeout",
            profile=Profile.BENCH,
            quiesce="strict",
            cwd=str(workdir),
            timeout_sec=0.25,
            preflight_cmd="sleep 30",
            fencing_token=4,
        )
        sent_b = {"done": False}
        client_b.claim_handler = lambda n, ttl, tel: (
            ClaimResult(job=slow_pf)
            if not sent_b["done"] and not sent_b.__setitem__("done", True)
            else ClaimResult(job=None, retry_after_sec=0.05)
        )
        agent_b = WorkerAgent(
            client_b,
            AgentConfig(
                state_dir=tmp_path / "state_b",
                legacy_gpu_lock_path=str(lock_file),
                evict_server_urls=("http://127.0.0.1:19998",),
                burden_interval_sec=5.0,
                claim_poll_sec=0.02,
                auto_scan_weights=False,
            ),
            probe=FakeProbe(),
            executor=mock_exec_b,  # type: ignore[arg-type]
            evictor=_NeverCalledEvictor(),
        )
        t0 = time.monotonic()
        agent_b.start()
        try:
            _wait_until(
                lambda: len(client_b.completions) == 1,
                timeout=4.0,
                message="preflight timeout did not fail promptly",
            )
            assert time.monotonic() - t0 < 3.5
        finally:
            agent_b.shutdown(grace_sec=0.5)

        comp_b = client_b.completions[0]
        assert comp_b["state"] == "failed"
        assert "preflight_timeout" in (comp_b["failure_reason"] or "")
        assert mock_exec_b.handles == {}
        assert evict_calls["n"] == 0
    finally:
        fcntl.flock(ext_fd, fcntl.LOCK_UN)
        os.close(ext_fd)

    # Subtest C: preflight exits 0 -> main command runs in workdir and succeeds!
    client_c = FakeCoordinatorClient()
    marker = workdir / "pf_ok.txt"
    good_job = _make_job(
        "cpu-preflight-ok",
        profile=Profile.CPU,
        cwd=str(workdir),
        preflight_cmd="echo READY > pf_ok.txt",
        cmd=[
            sys.executable,
            "-c",
            "from pathlib import Path; print('MAIN_SAW:' + Path('pf_ok.txt').read_text().strip())",
        ],
    )
    sent_c = {"done": False}
    client_c.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=good_job)
        if not sent_c["done"] and not sent_c.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_c = WorkerAgent(
        client_c,
        AgentConfig(
            state_dir=tmp_path / "state_c",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            log_flush_interval_sec=0.04,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent_c.start()
    try:
        _wait_until(lambda: len(client_c.completions) == 1, timeout=5.0)
    finally:
        agent_c.shutdown(grace_sec=1.0)

    assert marker.exists()
    assert client_c.completions[0]["state"] == "succeeded"
    assert client_c.completions[0]["exit_code"] == 0
    shipped_c = b"".join(client_c.log_chunks.get("cpu-preflight-ok", [])).decode("utf-8")
    assert "MAIN_SAW:READY" in shipped_c


def test_discover_cached_weights_filters_readme_only_and_registers_on_boot(
    tmp_path: Path,
) -> None:
    """fs-hv9y: discover_cached_weights detects real weights, rejects README-only/dangling snapshots."""
    hf_home = tmp_path / "hf_home"
    hub = hf_home / "hub"

    # 1. Valid safetensors snapshot.
    s1 = hub / "models--mlx-community--Qwen3-32B-4bit" / "snapshots" / "rev1"
    s1.mkdir(parents=True)
    (s1 / "model.safetensors").write_bytes(b"weights")

    # 2. Valid .mlmodelc directory bundle inside snapshot.
    s2 = hub / "models--acme--vision-ane" / "snapshots" / "rev2" / "encoder.mlmodelc"
    s2.mkdir(parents=True)
    (s2 / "model.mil").write_text("mil", encoding="utf-8")

    # 3. Valid Hugging Face relative symlink into blobs/.
    m3 = hub / "models--acme--sym-model"
    (m3 / "blobs").mkdir(parents=True)
    (m3 / "blobs" / "blob_abc").write_bytes(b"real-blob")
    s3 = m3 / "snapshots" / "rev3"
    s3.mkdir(parents=True)
    os.symlink("../../blobs/blob_abc", s3 / "model.bin")

    # 4. README-only incomplete snapshot (MUST be ignored!).
    s4 = hub / "models--openai--gpt-oss-20b" / "snapshots" / "rev4"
    s4.mkdir(parents=True)
    (s4 / "README.md").write_text("# incomplete", encoding="utf-8")
    (s4 / "config.json").write_text("{}", encoding="utf-8")

    # 5. Broken symlink snapshot (MUST be ignored!).
    s5 = hub / "models--broken--dangling-7b" / "snapshots" / "rev5"
    s5.mkdir(parents=True)
    os.symlink("../../blobs/does_not_exist", s5 / "model.safetensors")

    # 6. No snapshots directory at all (MUST be ignored!).
    (hub / "models--empty--no-snaps").mkdir(parents=True)

    # 7. Custom weights_dirs with valid .npz/.aimodel and invalid README-only dir.
    wdir = tmp_path / "local_weights"
    (wdir / "custom-npz").mkdir(parents=True)
    (wdir / "custom-npz" / "weights.npz").write_bytes(b"npz")
    (wdir / "custom-aimodel").mkdir(parents=True)
    (wdir / "custom-aimodel" / "net.aimodel").write_bytes(b"ai")
    (wdir / "readme-only-local").mkdir(parents=True)
    (wdir / "readme-only-local" / "README.md").write_text("only readme", encoding="utf-8")

    discovered = discover_cached_weights(
        [wdir],
        hf_home=hf_home,
        explicit=("pinned-first", "vision-ane"),
    )
    # Explicit entries come first in order, deduplicated.
    assert discovered[0] == "pinned-first"
    assert discovered[1] == "vision-ane"
    assert discovered.count("vision-ane") == 1
    assert "mlx-community/Qwen3-32B-4bit" in discovered
    assert "Qwen3-32B-4bit" in discovered
    assert "acme/vision-ane" in discovered
    assert "acme/sym-model" in discovered
    assert "sym-model" in discovered
    assert "custom-npz" in discovered
    assert "custom-aimodel" in discovered
    # README-only, dangling symlink, and empty models MUST be absent!
    assert "openai/gpt-oss-20b" not in discovered
    assert "gpt-oss-20b" not in discovered
    assert "broken/dangling-7b" not in discovered
    assert "dangling-7b" not in discovered
    assert "empty/no-snaps" not in discovered
    assert "readme-only-local" not in discovered

    # Bounded max_entries preserves explicit first.
    capped = discover_cached_weights([wdir], hf_home=hf_home, explicit=("pinned-first",), max_entries=3)
    assert len(capped) == 3
    assert capped[0] == "pinned-first"

    # WorkerAgent advertises auto-discovered weights on registration.
    client = FakeCoordinatorClient()
    probe = FakeProbe(
        hw=replace(FakeProbe().hw, has_weights=[]),
    )
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            has_weights=("explicit-w",),
            weights_dirs=(str(wdir),),
            hf_home=str(hf_home),
            auto_scan_weights=True,
        ),
        probe=probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    agent.start()
    try:
        reg_caps = client.register_calls[0][1]
        assert reg_caps.has_weights[0] == "explicit-w"
        assert "mlx-community/Qwen3-32B-4bit" in reg_caps.has_weights
        assert "Qwen3-32B-4bit" in reg_caps.has_weights
        assert "custom-npz" in reg_caps.has_weights
        assert "openai/gpt-oss-20b" not in reg_caps.has_weights
    finally:
        agent.shutdown(grace_sec=0.5)


def test_liveness_forwarding_overrun_cap_flock_holder_and_swap_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fs-tvaw: overrun cap, flock holder inspection, swap_free_mib, and live heartbeat liveness."""
    from fast_worker import legacy_lock as legacy_lock_mod

    # 1. External flock holder + swap_free_mib forwarded into NodeTelemetry.
    lock_file = tmp_path / "ext.lock"
    lock_file.write_text("", encoding="utf-8")
    ext_fd = os.open(str(lock_file), os.O_RDWR)
    fcntl.flock(ext_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        monkeypatch.setattr(
            legacy_lock_mod,
            "inspect_external_flock_holder",
            lambda path: f"pid=4242 bench.py ({Path(path).name})",
            raising=False,
        )

        class _SwapFreeProbe(FakeProbe):
            def sample_burden(self) -> Any:
                base = super().sample_burden()
                data = base.to_dict()
                data["swap_free_mib"] = 2048.5
                return SimpleNamespace(**data)

        client_t = FakeCoordinatorClient()
        agent_t = WorkerAgent(
            client_t,
            AgentConfig(
                state_dir=tmp_path / "state_t",
                legacy_gpu_lock_path=str(lock_file),
                auto_scan_weights=False,
            ),
            probe=_SwapFreeProbe(),
            executor=MockExecutor(),  # type: ignore[arg-type]
        )
        _, tel = agent_t._sample_and_assess_burden(force_quiescence_scan=True)  # noqa: SLF001
        assert tel.external_flock_held is True
        assert tel.external_flock_holder == "pid=4242 bench.py (ext.lock)"
        assert tel.swap_free_mib == pytest.approx(2048.5)
    finally:
        fcntl.flock(ext_fd, fcntl.LOCK_UN)
        os.close(ext_fd)

    # 2. Default overrun cap via effective_wall_timeout_sec (bounded vs unbounded vs explicit).
    client_cap = FakeCoordinatorClient()
    mock_exec_cap = MockExecutor()
    j_default = _make_job("j-default-cap", profile=Profile.CPU, est_sec=120.0)
    j_unbounded = _make_job("j-unbounded", profile=Profile.CPU, est_sec=120.0, unbounded=True)
    j_explicit = _make_job("j-explicit", profile=Profile.CPU, est_sec=120.0, timeout_sec=45.0)
    cap_q = [j_default, j_unbounded, j_explicit]
    cap_lock = threading.Lock()

    def _cap_claim(n: str, ttl: float, tel: NodeTelemetry | None) -> ClaimResult:
        with cap_lock:
            if cap_q:
                return ClaimResult(job=cap_q.pop(0))
        return ClaimResult(job=None, retry_after_sec=0.05)

    client_cap.claim_handler = _cap_claim
    agent_cap = WorkerAgent(
        client_cap,
        AgentConfig(
            state_dir=tmp_path / "state_cap",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=mock_exec_cap,  # type: ignore[arg-type]
    )
    agent_cap.start()
    try:
        _wait_until(lambda: len(mock_exec_cap.specs) == 3, timeout=5.0)
        assert mock_exec_cap.specs["j-default-cap"].timeout_sec == pytest.approx(720.0)
        assert mock_exec_cap.specs["j-unbounded"].timeout_sec is None
        assert mock_exec_cap.specs["j-explicit"].timeout_sec == pytest.approx(45.0)
    finally:
        for h in list(mock_exec_cap.handles.values()):
            h.finish()
        agent_cap.shutdown(grace_sec=1.0)

    # 3. Live liveness forwarding (last_output_at + last_log_line) to client.heartbeat_job!
    class _LivenessClient(FakeCoordinatorClient):
        def __init__(self) -> None:
            super().__init__()
            self.liveness_heartbeats: list[tuple[str, float | None, str | None]] = []

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            last_output_at: float | None = None,
            last_log_line: str | None = None,
        ) -> LeaseHeartbeatResult:
            with self.lock:
                self.liveness_heartbeats.append((job_id, last_output_at, last_log_line))
            return super().heartbeat_job(
                job_id,
                node_id,
                fencing_token,
                lease_ttl_sec=lease_ttl_sec,
            )

    client_live = _LivenessClient()
    stop_flag = tmp_path / "live.stop"
    live_script = (
        "import pathlib, time\n"
        f"stop = pathlib.Path({str(stop_flag)!r})\n"
        "print('\\x1b[32mepoch 1/3 loss=0.42\\x1b[0m', flush=True)\n"
        "while not stop.exists():\n"
        "    time.sleep(0.03)\n"
    )
    live_job = _make_job(
        "job-live-hb",
        profile=Profile.CPU,
        cmd=[sys.executable, "-c", live_script],
    )
    sent_live = {"done": False}
    client_live.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=live_job)
        if not sent_live["done"] and not sent_live.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_live = WorkerAgent(
        client_live,
        AgentConfig(
            state_dir=tmp_path / "state_live",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            lease_ttl_sec=0.6,
            lease_heartbeat_sec=0.04,
            log_flush_interval_sec=0.03,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent_live.start()
    try:
        _wait_until(
            lambda: any(
                out_at is not None and line == "epoch 1/3 loss=0.42"
                for _, out_at, line in client_live.liveness_heartbeats
            ),
            timeout=5.0,
            message=f"expected liveness heartbeat, saw {client_live.liveness_heartbeats!r}",
        )
        stop_flag.write_text("1", encoding="utf-8")
        _wait_until(lambda: len(client_live.completions) == 1, timeout=5.0)
    finally:
        stop_flag.write_text("1", encoding="utf-8")
        agent_live.shutdown(grace_sec=1.0)

    # 4. Also verify polling handle.last_output_at / handle.last_log_line forwards cleanly.
    from fast_worker.agent import _ActiveJob

    polled_handle = MockHandle(ExecutionSpec(job_id="j-poll", cmd=["true"]), pgid=51234)
    polled_handle.last_output_at = 1700000123.5  # type: ignore[attr-defined]
    polled_handle.last_log_line = "step=42 tok/s=98.4"  # type: ignore[attr-defined]
    entry_poll = _ActiveJob(job=_make_job("j-poll"), fencing_token=1, handle=polled_handle)  # type: ignore[arg-type]
    hb_kw = agent_live._heartbeat_liveness_kwargs(entry_poll)  # noqa: SLF001
    assert hb_kw == {"last_output_at": 1700000123.5, "last_log_line": "step=42 tok/s=98.4"}


def test_row61_receipt_git_state_and_valid_row61(tmp_path: Path) -> None:
    """fs-h6n7: _probe_git_state + JobReceipt git_head, git_dirty, and valid_row61."""
    # Non-git directory fails soft cleanly.
    non_git = tmp_path / "not_a_repo"
    non_git.mkdir()
    assert _probe_git_state(non_git) == (None, None)
    assert _probe_git_state(None) == (None, None)

    # Create a real temporary git repo.
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.test"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=str(repo), check=True)
    tracked = repo / "app.py"
    tracked.write_text("print('v1')\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

    head_sha, dirty = _probe_git_state(repo)
    assert head_sha is not None and len(head_sha) >= 7
    assert dirty is False

    # Run a clean Row-61 job in the clean repo -> valid_row61=True, git_dirty=False.
    client_clean = FakeCoordinatorClient()
    probe_clean = FakeProbe()
    probe_clean.update_sample(
        swap_used_mib=50.0,
        agx_device_util_pct=1.0,
        gpu_cltm_clamped_frac=0.0,
    )
    job_clean = _make_job(
        "row61-clean",
        profile=Profile.BENCH,
        quiesce="strict",
        cwd=str(repo),
        cmd=[sys.executable, "-c", "print('bench ok')"],
    )
    sent_clean = {"done": False}
    client_clean.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_clean)
        if not sent_clean["done"] and not sent_clean.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_clean = WorkerAgent(
        client_clean,
        AgentConfig(
            state_dir=tmp_path / "state_clean",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            auto_scan_weights=False,
        ),
        probe=probe_clean,
        executor=JobExecutor(),
    )
    agent_clean.start()
    try:
        _wait_until(lambda: len(client_clean.completions) == 1, timeout=5.0)
    finally:
        agent_clean.shutdown(grace_sec=1.0)

    r_clean = JobReceipt.from_dict(client_clean.completions[0]["receipt"])
    assert r_clean.git_head == head_sha
    assert r_clean.git_dirty is False
    assert r_clean.valid_row61 is True
    assert "git_dirty_note" not in r_clean.extra

    # Dirty the tracked file AND introduce swap growth during execution -> git_dirty=True, valid_row61=False.
    tracked.write_text("print('v2-dirty')\n", encoding="utf-8")
    client_dirty = FakeCoordinatorClient()
    probe_dirty = FakeProbe()
    probe_dirty.update_sample(swap_used_mib=50.0, agx_device_util_pct=0.5, gpu_cltm_clamped_frac=0.0)
    mock_exec_dirty = MockExecutor()
    job_dirty = _make_job("row61-dirty", profile=Profile.BENCH, quiesce="strict", cwd=str(repo))
    sent_dirty = {"done": False}
    client_dirty.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_dirty)
        if not sent_dirty["done"] and not sent_dirty.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_dirty = WorkerAgent(
        client_dirty,
        AgentConfig(
            state_dir=tmp_path / "state_dirty",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            auto_scan_weights=False,
        ),
        probe=probe_dirty,
        executor=mock_exec_dirty,  # type: ignore[arg-type]
    )
    agent_dirty.start()
    try:
        _wait_until(lambda: "row61-dirty" in mock_exec_dirty.handles, timeout=5.0)
        # Swap grows while job runs -> swap_delta_mib == +15.0 -> invalid Row-61!
        probe_dirty.update_sample(swap_used_mib=65.0)
        mock_exec_dirty.handles["row61-dirty"].finish()
        _wait_until(lambda: len(client_dirty.completions) == 1, timeout=5.0)
    finally:
        agent_dirty.shutdown(grace_sec=1.0)

    r_dirty = JobReceipt.from_dict(client_dirty.completions[0]["receipt"])
    assert r_dirty.git_head == head_sha
    assert r_dirty.git_dirty is True
    assert "git_dirty_note" in r_dirty.extra
    assert r_dirty.swap_delta_mib == pytest.approx(15.0)
    assert r_dirty.valid_row61 is False


def test_apfs_cow_overlay_and_symlink_escape_rejection(tmp_path: Path) -> None:
    """fs-hv9y: overlay_cow_artifacts clones packages/*/{artifacts,build}, rejects symlink escapes, wires into HttpBundleSyncer."""
    from fast_worker.sync import (
        BundleSecurityError,
        BundleWorkspaceSyncer,
        HttpBundleSyncer,
        overlay_cow_artifacts,
        pack_bundle,
    )

    assert BundleWorkspaceSyncer is HttpBundleSyncer

    base_repo = tmp_path / "base_repo"
    (base_repo / "packages" / "fast-bge-small" / "artifacts").mkdir(parents=True)
    (base_repo / "packages" / "fast-bge-small" / "artifacts" / "model.bin").write_bytes(b"bge-data")
    (base_repo / "packages" / "fast-bge-small" / "build").mkdir(parents=True)
    (base_repo / "packages" / "fast-bge-small" / "build" / "lib.o").write_bytes(b"obj-data")

    target_dir = tmp_path / "target"
    # Pre-create build/ in target to verify existing target subdirs are NOT overwritten.
    (target_dir / "packages" / "fast-bge-small" / "build").mkdir(parents=True)
    (target_dir / "packages" / "fast-bge-small" / "build" / "keep.txt").write_text("keep", encoding="utf-8")

    cloned = overlay_cow_artifacts(base_repo, target_dir)
    assert cloned == ["packages/fast-bge-small/artifacts"]
    assert (target_dir / "packages" / "fast-bge-small" / "artifacts" / "model.bin").read_bytes() == b"bge-data"
    assert (target_dir / "packages" / "fast-bge-small" / "build" / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not (target_dir / "packages" / "fast-bge-small" / "build" / "lib.o").exists()

    # Verify fallback when cp -cR fails (e.g. non-APFS volume) using injected runner stub.
    target_fb = tmp_path / "target_fb"
    target_fb.mkdir()
    invoked_cmds: list[list[str]] = []

    def _fallback_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        invoked_cmds.append(list(cmd))
        if cmd[:2] == ["cp", "-cR"]:
            return subprocess.CompletedProcess(cmd, 1, "", "Operation not supported")
        # Fall back to real cp -a (or copytree if cp -a fails)
        return subprocess.CompletedProcess(cmd, 1, "", "simulated fallback")

    cloned_fb = overlay_cow_artifacts(base_repo, target_fb, runner=_fallback_runner)
    assert cloned_fb == ["packages/fast-bge-small/artifacts", "packages/fast-bge-small/build"]
    if sys.platform == "darwin":
        assert any(c[:2] == ["cp", "-cR"] for c in invoked_cmds)
    assert any(c[:2] == ["cp", "-a"] for c in invoked_cmds)
    assert (target_fb / "packages" / "fast-bge-small" / "artifacts" / "model.bin").read_bytes() == b"bge-data"

    # Symlink escape rejection: top-level subdir symlink outside base_repo.
    outside = tmp_path / "outside_secret"
    outside.mkdir()
    (outside / "secret.txt").write_text("top-secret", encoding="utf-8")
    evil_base_1 = tmp_path / "evil_base_1"
    (evil_base_1 / "packages" / "pkg-a").mkdir(parents=True)
    os.symlink(str(outside), evil_base_1 / "packages" / "pkg-a" / "artifacts")
    t_evil_1 = tmp_path / "t_evil_1"
    t_evil_1.mkdir()
    with pytest.raises(BundleSecurityError):
        overlay_cow_artifacts(evil_base_1, t_evil_1)

    # Symlink escape rejection: nested file symlink escaping base_repo.
    evil_base_2 = tmp_path / "evil_base_2"
    (evil_base_2 / "packages" / "pkg-b" / "artifacts").mkdir(parents=True)
    os.symlink(str(outside / "secret.txt"), evil_base_2 / "packages" / "pkg-b" / "artifacts" / "leak.txt")
    t_evil_2 = tmp_path / "t_evil_2"
    t_evil_2.mkdir()
    with pytest.raises(BundleSecurityError):
        overlay_cow_artifacts(evil_base_2, t_evil_2)

    # Wired into HttpBundleSyncer.materialize_for_job when job.cow_overlay=True!
    bundle_src = tmp_path / "bundle_src"
    bundle_src.mkdir()
    (bundle_src / "script.py").write_text("print('hi')\n", encoding="utf-8")
    archive_bytes, bundle_sha = pack_bundle(bundle_src)

    class _BundleClient(FakeCoordinatorClient):
        def download_bundle(self, bundle_id: str) -> bytes:
            assert bundle_id == bundle_sha
            return archive_bytes

    syncer = HttpBundleSyncer(base_repo_dir=base_repo)
    cow_job = _make_job(
        "job-cow-bundle",
        profile=Profile.CPU,
        sync_mode="bundle",
        bundle_id=bundle_sha,
        cow_overlay=True,
    )
    work_root = tmp_path / "work_root"
    mat_dir = syncer.materialize_for_job(cow_job, _BundleClient(), work_root)
    try:
        assert (mat_dir / "script.py").exists()
        assert (mat_dir / "packages" / "fast-bge-small" / "artifacts" / "model.bin").read_bytes() == b"bge-data"
    finally:
        syncer.cleanup_workdir(cow_job, mat_dir)


def test_rsync_artifact_pull_sha256_verification_and_fail_closed_delete(tmp_path: Path) -> None:
    """fs-hv9y: pull_artifacts_rsync + SHA-256 verification (pass, mismatch fail-closed, delete_remote)."""
    from fast_worker.sync import (
        ArtifactSyncError,
        BundleSecurityError,
        RsyncArtifactSyncer,
        compute_file_sha256,
        pull_artifacts_rsync,
        verify_sha256_manifest,
    )

    # Helper payload & exact SHA-256.
    src_payload = b"large-model-checkpoint-bytes-1234567890"
    src_file = tmp_path / "source_weights.safetensors"
    src_file.write_bytes(src_payload)
    expected_digest = compute_file_sha256(src_file)
    assert expected_digest == hashlib.sha256(src_payload).hexdigest()

    # 1. Pass case (delete_remote=False) + exact rsync argv check (zero shell=True).
    dest_ok = tmp_path / "dest_ok"
    calls_ok: list[tuple[list[str], dict[str, Any]]] = []

    def _sim_rsync_ok(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls_ok.append((list(cmd), dict(kwargs)))
        assert kwargs.get("shell") is None or kwargs.get("shell") is False
        if cmd[0] == "rsync":
            stage_dir = Path(cmd[-1])
            assert stage_dir != dest_ok
            (stage_dir / "weights.safetensors").write_bytes(src_payload)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    res_ok = pull_artifacts_rsync(
        "worker@10.0.0.12",
        ["/var/tmp/fw/job-1/weights.safetensors"],
        dest_ok,
        expected_sha256={"weights.safetensors": expected_digest},
        delete_remote=False,
        runner=_sim_rsync_ok,
    )
    assert res_ok["ok"] is True
    assert res_ok["verified"] is True
    assert res_ok["deleted_remote"] is False
    assert res_ok["sha256"] == {"weights.safetensors": expected_digest}
    assert len(calls_ok) == 1
    rsync_argv = calls_ok[0][0]
    assert rsync_argv[:6] == [
        "rsync",
        "-rt",
        "--no-links",
        "--no-devices",
        "--no-specials",
        "--partial",
    ]
    e_idx = rsync_argv.index("-e")
    assert "ServerAliveInterval=15" in rsync_argv[e_idx + 1]
    assert "ServerAliveCountMax=3" in rsync_argv[e_idx + 1]
    assert "BatchMode=yes" in rsync_argv[e_idx + 1]
    assert "worker@10.0.0.12:/var/tmp/fw/job-1/weights.safetensors" in rsync_argv
    assert not any(p.name.startswith(".dest_ok.fw-stage-") for p in tmp_path.iterdir())
    assert verify_sha256_manifest(dest_ok, {"weights.safetensors": expected_digest}) == {
        "weights.safetensors": expected_digest
    }

    # 2. Pass case with delete_remote=True -> remote rm runs ONLY AFTER SHA-256 verified!
    dest_del = tmp_path / "dest_del"
    calls_del: list[list[str]] = []

    def _sim_rsync_del(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls_del.append(list(cmd))
        if cmd[0] == "rsync":
            (Path(cmd[-1]) / "weights.safetensors").write_bytes(src_payload)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    syncer = RsyncArtifactSyncer("worker@10.0.0.12", delete_remote=True, runner=_sim_rsync_del)
    res_del = syncer.pull(
        ["/var/tmp/fw/job-1/weights.safetensors"],
        dest_del,
        expected_sha256={"weights.safetensors": expected_digest},
    )
    assert res_del["deleted_remote"] is True
    assert len(calls_del) == 2
    assert calls_del[0][0] == "rsync"
    assert calls_del[1][0] == "ssh"
    assert "rm -rf -- /var/tmp/fw/job-1/weights.safetensors" in calls_del[1][-1]

    # 3. SHA-256 mismatch fail-closed: raises BundleSecurityError, cleans staging, NEVER pollutes dest or deletes remote!
    dest_bad = tmp_path / "dest_bad"
    calls_bad: list[list[str]] = []

    def _sim_rsync_corrupt(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls_bad.append(list(cmd))
        if cmd[0] == "rsync":
            (Path(cmd[-1]) / "weights.safetensors").write_bytes(b"CORRUPTED-BYTES")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(BundleSecurityError, match="SHA-256 mismatch"):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/job-1/weights.safetensors"],
            dest_bad,
            expected_sha256={"weights.safetensors": expected_digest},
            delete_remote=True,
            runner=_sim_rsync_corrupt,
        )
    # CRITICAL: ssh rm MUST NOT have been invoked, dest_bad MUST NOT be polluted, staging MUST be gone!
    assert len(calls_bad) == 1
    assert calls_bad[0][0] == "rsync"
    assert not (dest_bad / "weights.safetensors").exists()
    assert not any(p.name.startswith(".dest_bad.fw-stage-") for p in tmp_path.iterdir())

    # 4. Fail-closed validation: delete_remote=True without expected_sha256, traversal, and injection!
    never_called: list[list[str]] = []

    def _never_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        never_called.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(ValidationError, match="expected_sha256"):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/job-1/weights.safetensors"],
            tmp_path / "dest_no_hash",
            expected_sha256=None,
            delete_remote=True,
            runner=_never_run,
        )
    with pytest.raises(BundleSecurityError):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/../../etc/passwd"],
            tmp_path / "dest_trav",
            runner=_never_run,
        )
    with pytest.raises(BundleSecurityError):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/ok.bin"],
            tmp_path / "a" / ".." / "escape",
            runner=_never_run,
        )
    with pytest.raises(BundleSecurityError):
        pull_artifacts_rsync(
            "-oProxyCommand=evil",
            ["/var/tmp/fw/ok.bin"],
            tmp_path / "dest_host",
            runner=_never_run,
        )
    assert never_called == []

    # 5. Non-zero rsync exit raises ArtifactSyncError (subclass of RuntimeError & FastWorkerError).
    with pytest.raises(ArtifactSyncError, match="exit=23"):
        pull_artifacts_rsync(
            "worker@10.0.0.12",
            ["/var/tmp/fw/missing.bin"],
            tmp_path / "dest_err",
            runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 23, "", "file vanished"),
        )

    # 6. WorkerAgent with artifact_sync_mode="rsync" emits SHA-256 manifest in receipt instead of HTTP upload.
    art_wd = tmp_path / "rsync_art_wd"
    art_wd.mkdir()
    client_rs = FakeCoordinatorClient()
    rs_job = _make_job(
        "job-rsync-manifest",
        profile=Profile.CPU,
        cwd=str(art_wd),
        cmd=[
            sys.executable,
            "-c",
            "from pathlib import Path; Path('big.safetensors').write_bytes(b'big-weights-payload')",
        ],
        artifacts=["*.safetensors"],
        artifact_sync_mode="rsync",
    )
    sent_rs = {"done": False}
    client_rs.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=rs_job)
        if not sent_rs["done"] and not sent_rs.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_rs = WorkerAgent(
        client_rs,
        AgentConfig(
            state_dir=tmp_path / "state_rs",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent_rs.start()
    try:
        _wait_until(lambda: len(client_rs.completions) == 1, timeout=5.0)
    finally:
        agent_rs.shutdown(grace_sec=1.0)

    comp_rs = client_rs.completions[0]
    assert comp_rs["state"] == "succeeded"
    assert client_rs.uploaded_artifacts == []
    assert comp_rs["artifact_ids"] == ["big.safetensors"]
    receipt_rs = JobReceipt.from_dict(comp_rs["receipt"])
    assert receipt_rs.extra["artifact_sync_mode"] == "rsync"
    assert receipt_rs.extra["artifact_sha256"] == {
        "big.safetensors": hashlib.sha256(b"big-weights-payload").hexdigest()
    }


def test_preflight_abortable_pgid_reap_and_build_child_env_strips_stale_locks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blind review P1: preflight aborts promptly on abort_event, reaps grandchild PGID, strips stale lock env."""
    from fast_worker.agent import _run_preflight_cmd
    from fast_worker.legacy_lock import (
        GENERIC_GPU_LOCK_HELD_ENV,
        GPU_LOCK_HELD_PATH_ENV,
        M4_LOCK_HELD_ENV,
    )
    from fast_worker.placement import list_pgid_pids

    # 1. Direct abort_event interrupts hanging preflight with grandchild in < 1.0s and reaps full PGID.
    pid_marker = tmp_path / "pf_pgid.txt"
    abort_ev = threading.Event()
    result_holder: dict[str, Any] = {}

    def _run_pf() -> None:
        result_holder["res"] = _run_preflight_cmd(
            f"echo $$ > {pid_marker}; (sleep 30 & wait)",
            cwd=tmp_path,
            env=dict(os.environ),
            timeout_sec=20.0,
            abort_event=abort_ev,
        )

    t0 = time.monotonic()
    pf_thr = threading.Thread(target=_run_pf, daemon=True)
    pf_thr.start()
    _wait_until(
        lambda: pid_marker.exists() and pid_marker.read_text(encoding="utf-8").strip().isdigit(),
        timeout=3.0,
        message="preflight process did not record its pgid",
    )
    pf_pgid = int(pid_marker.read_text(encoding="utf-8").strip())
    t_abort = time.monotonic()
    abort_ev.set()
    pf_thr.join(timeout=2.0)
    assert not pf_thr.is_alive(), "preflight did not abort promptly"
    assert time.monotonic() - t_abort < 1.0
    assert time.monotonic() - t0 < 5.0
    pf_ok, pf_rc, pf_err, pf_log = result_holder["res"]
    assert pf_ok is False
    assert pf_rc is None
    assert pf_err == "preflight_aborted"
    assert "aborted" in pf_log.lower()
    assert list_pgid_pids(pf_pgid) == []

    # 2. WorkerAgent builds preflight_env via build_child_env and strips stale inherited GPU lock env vars.
    monkeypatch.setenv(M4_LOCK_HELD_ENV, "1")
    monkeypatch.setenv(GENERIC_GPU_LOCK_HELD_ENV, "1")
    monkeypatch.setenv(GPU_LOCK_HELD_PATH_ENV, "/tmp/m4_gpu_validation.lock")
    monkeypatch.setenv("TMPDIR", "/tmp")

    wd = tmp_path / "pf_env_wd"
    wd.mkdir()
    env_dump = wd / "pf_env.json"
    dump_script = (
        f"{sys.executable} -c "
        "\"import json, os; "
        f"open({str(env_dump)!r}, 'w').write(json.dumps(dict(os.environ)))\""
    )
    client_env = FakeCoordinatorClient()
    job_env = _make_job(
        "job-pf-env",
        profile=Profile.CPU,
        cwd=str(wd),
        preflight_cmd=dump_script,
        cmd=[sys.executable, "-c", "print('ok')"],
    )
    sent_env = {"done": False}
    client_env.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_env)
        if not sent_env["done"] and not sent_env.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_env = WorkerAgent(
        client_env,
        AgentConfig(
            state_dir=tmp_path / "state_pf_env",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=JobExecutor(),
    )
    agent_env.start()
    try:
        _wait_until(lambda: len(client_env.completions) == 1, timeout=5.0)
    finally:
        agent_env.shutdown(grace_sec=1.0)

    assert client_env.completions[0]["state"] == "succeeded"
    seen_env = json.loads(env_dump.read_text(encoding="utf-8"))
    assert M4_LOCK_HELD_ENV not in seen_env
    assert GENERIC_GPU_LOCK_HELD_ENV not in seen_env
    assert GPU_LOCK_HELD_PATH_ENV not in seen_env
    assert "127.0.0.1" in seen_env.get("NO_PROXY", "")
    assert "localhost" in seen_env.get("NO_PROXY", "")
    if sys.platform == "darwin":
        assert seen_env.get("TMPDIR") == "/private/tmp"

    # 3. WorkerAgent cancels a hanging preflight via lease-heartbeat cancel_requested in < 1.5s.
    client_cancel = FakeCoordinatorClient()
    cancel_flag = {"hit": False}

    def _cancel_on_hb(*_a: Any, **_k: Any) -> LeaseHeartbeatResult:
        cancel_flag["hit"] = True
        return LeaseHeartbeatResult(
            abort=False,
            cancel_requested=True,
            lease_expires_at=time.time() + 30.0,
        )

    client_cancel.heartbeat_job = _cancel_on_hb  # type: ignore[method-assign]
    job_cancel = _make_job(
        "job-pf-cancel",
        profile=Profile.CPU,
        cwd=str(wd),
        preflight_cmd="sleep 30",
        fencing_token=9,
    )
    sent_cancel = {"done": False}
    client_cancel.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job_cancel)
        if not sent_cancel["done"] and not sent_cancel.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_cancel = WorkerAgent(
        client_cancel,
        AgentConfig(
            state_dir=tmp_path / "state_pf_cancel",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            lease_ttl_sec=0.6,
            lease_heartbeat_sec=0.05,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    t_start = time.monotonic()
    agent_cancel.start()
    try:
        _wait_until(
            lambda: len(client_cancel.completions) == 1,
            timeout=3.0,
            message="hanging preflight did not cancel promptly on heartbeat cancel_requested",
        )
        assert time.monotonic() - t_start < 2.0
    finally:
        agent_cancel.shutdown(grace_sec=0.5)

    assert cancel_flag["hit"] is True
    assert client_cancel.completions[0]["state"] == "cancelled"
    assert client_cancel.completions[0]["receipt"]["extra"].get("preflight_aborted") is True


def test_agent_p2_hardening_weights_log_shipper_flock_nonblocking_cltm_quiescence_and_mem_heavy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blind review P2: .gguf/.mlx+bounds, log shipper liveness, non-blocking flock, max CLTM, quiescence fail-closed, MEM_HEAVY count."""
    from fast_worker import legacy_lock as legacy_lock_mod
    from fast_worker.agent import _ActiveJob, _LocalLogShipper

    # 1. discover_cached_weights detects .gguf & .mlx, respects per-dir cap, max_entries, and deadline.
    wdir = tmp_path / "weights_p2"
    (wdir / "llama3-gguf").mkdir(parents=True)
    (wdir / "llama3-gguf" / "model.q4.gguf").write_bytes(b"gguf")
    (wdir / "qwen-mlx").mkdir(parents=True)
    (wdir / "qwen-mlx" / "weights.mlx").write_bytes(b"mlx")
    (wdir / "standalone.gguf").write_bytes(b"solo-gguf")
    (wdir / "empty-readme").mkdir(parents=True)
    (wdir / "empty-readme" / "README.md").write_text("hi", encoding="utf-8")

    found = discover_cached_weights([wdir], hf_home=tmp_path / "no_hf")
    assert "llama3-gguf" in found
    assert "qwen-mlx" in found
    assert "standalone.gguf" in found
    assert "empty-readme" not in found

    # Immediate deadline_sec=0.0 returns cleanly without stalling and preserves explicit entries.
    expired = discover_cached_weights(
        [wdir],
        hf_home=tmp_path / "no_hf",
        explicit=("pinned-model",),
        deadline_sec=0.0,
    )
    assert expired == ("pinned-model",)

    # Per-dir entry cap bounds huge directories.
    capped_dir = tmp_path / "many_dirs"
    capped_dir.mkdir()
    for idx in range(15):
        d = capped_dir / f"m{idx:02d}"
        d.mkdir()
        (d / "w.gguf").write_bytes(b"g")
    bounded = discover_cached_weights(
        [capped_dir],
        hf_home=tmp_path / "no_hf",
        max_entries_per_dir=3,
    )
    assert len(bounded) <= 3

    # 2. _LocalLogShipper MUST NOT advance _line_tail or call _on_output_liveness when append_job_logs fails.
    log_file = tmp_path / "ship.log"
    log_file.write_bytes(b"step 1 ok\n")
    liveness_events: list[tuple[float, str | None]] = []

    class _FlakyLogClient(FakeCoordinatorClient):
        def __init__(self) -> None:
            super().__init__()
            self.should_fail = True

        def append_job_logs(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            data: bytes,
        ) -> Any:
            if self.should_fail:
                raise ConnectionError("transient coordinator blip")
            return super().append_job_logs(job_id, node_id, fencing_token, data)

    flaky_client = _FlakyLogClient()
    ship_entry = _ActiveJob(job=_make_job("j-ship"), fencing_token=1)
    shipper = _LocalLogShipper(
        log_path=log_file,
        entry=ship_entry,
        node_id="n1",
        client=flaky_client,
        interval_sec=1.0,
        on_fencing_abort=lambda *_a, **_k: None,
        on_output_liveness=lambda _e, ts, line: liveness_events.append((ts, line)),
    )
    shipper.flush_once()
    assert liveness_events == []
    assert shipper._offset == 0  # noqa: SLF001
    assert shipper._line_tail == ""  # noqa: SLF001

    # Once coordinator recovers, retry ships the chunk and records liveness exactly once.
    flaky_client.should_fail = False
    shipper.flush_once()
    assert len(liveness_events) == 1
    assert liveness_events[0][1] == "step 1 ok"
    assert shipper._offset == len(b"step 1 ok\n")  # noqa: SLF001

    # 3. Non-blocking single-flight external_flock_holder refresh NEVER blocks _claim_loop path.
    lock_file = tmp_path / "slow_lsof.lock"
    lock_file.write_text("", encoding="utf-8")
    ext_fd = os.open(str(lock_file), os.O_RDWR)
    fcntl.flock(ext_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inspect_started = threading.Event()
    release_inspect = threading.Event()
    inspect_calls = {"n": 0}
    try:
        def _slow_inspect(path: str) -> str:
            inspect_calls["n"] += 1
            inspect_started.set()
            release_inspect.wait(timeout=5.0)
            return f"pid=9999 slow.py ({Path(path).name})"

        monkeypatch.setattr(
            legacy_lock_mod,
            "inspect_external_flock_holder",
            _slow_inspect,
            raising=False,
        )
        agent_nb = WorkerAgent(
            FakeCoordinatorClient(),
            AgentConfig(
                state_dir=tmp_path / "state_nb",
                legacy_gpu_lock_path=str(lock_file),
                auto_scan_weights=False,
            ),
            probe=FakeProbe(),
            executor=MockExecutor(),  # type: ignore[arg-type]
        )
        t_nb = time.monotonic()
        for _ in range(3):
            _, tel_nb = agent_nb._sample_and_assess_burden(  # noqa: SLF001
                force_quiescence_scan=False,
                allow_flock_holder_probe=False,
            )
            assert tel_nb.external_flock_held is True
        elapsed_nb = time.monotonic() - t_nb
        assert elapsed_nb < 0.25, f"claim-loop telemetry blocked on lsof ({elapsed_nb:.2f}s)"
        assert inspect_started.wait(timeout=1.0)
        assert inspect_calls["n"] == 1  # Strictly single-flight!
        release_inspect.set()
        _wait_until(
            lambda: agent_nb._sample_and_assess_burden(  # noqa: SLF001
                force_quiescence_scan=False,
                allow_flock_holder_probe=False,
            )[1].external_flock_holder
            == "pid=9999 slow.py (slow_lsof.lock)",
            timeout=2.0,
        )
    finally:
        release_inspect.set()
        fcntl.flock(ext_fd, fcntl.LOCK_UN)
        os.close(ext_fd)

    # 4. _assemble_receipt uses max(pre, post) for gpu_cltm_clamped_frac (catching pre-launch clamping).
    agent_rec = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(
            state_dir=tmp_path / "state_rec",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    pre_clamped = HostBurdenSample(
        timestamp=time.time(),
        swap_used_mib=10.0,
        agx_device_util_pct=0.0,
        gpu_cltm_clamped_frac=0.35,
    )
    post_clear = HostBurdenSample(
        timestamp=time.time(),
        swap_used_mib=10.0,
        agx_device_util_pct=0.0,
        gpu_cltm_clamped_frac=0.0,
    )
    rec_cltm = agent_rec._assemble_receipt(  # noqa: SLF001
        entry=_ActiveJob(job=_make_job("j-cltm", profile=Profile.BENCH, quiesce="strict"), fencing_token=1),
        exec_receipt=None,
        state=str(JobState.SUCCEEDED),
        exit_code=0,
        failure_reason=None,
        pre_sample=pre_clamped,
        post_sample=post_clear,
        pre_contenders=0,
        artifact_names=[],
        pinned_cores=None,
    )
    assert rec_cltm.gpu_cltm_frac == pytest.approx(0.35)
    assert rec_cltm.valid_row61 is False

    # 5. _run_quiescence_scan raising during _run_job sets extra["quiescence_passed"]=False -> valid_row61=False!
    client_qfail = FakeCoordinatorClient()
    boom_armed = {"on": False}

    def _boom_quiesce_on_job(**_kwargs: Any) -> QuiescenceReport:
        if boom_armed["on"]:
            raise RuntimeError("ps scan failed")
        return QuiescenceReport(
            quiescent=True,
            contender_count=0,
            categories=[],
            contenders=[],
            agx_util_pct=0.0,
            external_flock_held=False,
            reason="quiescent",
        )

    qfail_job = _make_job(
        "job-qscan-err",
        profile=Profile.CPU,
        cmd=[sys.executable, "-c", "print('ran')"],
    )
    sent_qf = {"done": False}

    def _claim_qfail(n: str, ttl: float, tel: NodeTelemetry | None) -> ClaimResult:
        if not sent_qf["done"]:
            sent_qf["done"] = True
            boom_armed["on"] = True
            return ClaimResult(job=qfail_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client_qfail.claim_handler = _claim_qfail
    probe_qf = FakeProbe()
    probe_qf.update_sample(swap_used_mib=10.0, agx_device_util_pct=0.0, gpu_cltm_clamped_frac=0.0)
    agent_qf = WorkerAgent(
        client_qfail,
        AgentConfig(
            state_dir=tmp_path / "state_qf",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            burden_interval_sec=5.0,
            auto_scan_weights=False,
        ),
        probe=probe_qf,
        executor=JobExecutor(),
        quiescence_checker=_boom_quiesce_on_job,
    )
    agent_qf.start()
    try:
        _wait_until(lambda: len(client_qfail.completions) == 1, timeout=5.0)
    finally:
        agent_qf.shutdown(grace_sec=1.0)

    r_qf = JobReceipt.from_dict(client_qfail.completions[0]["receipt"])
    assert r_qf.exit_code == 0
    assert r_qf.extra.get("quiescence_passed") is False
    assert r_qf.valid_row61 is False

    # 6. MEM_WORKLOAD_CLASSES active job counts as managed -> busy_managed & allow_strict_bench=False!
    agent_mem = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(
            state_dir=tmp_path / "state_mem",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    mem_job = _make_job("j-mem-1", profile=Profile.MEM_HEAVY)
    with agent_mem._state_lock:  # noqa: SLF001
        agent_mem._active_jobs[mem_job.job_id] = _ActiveJob(job=mem_job, fencing_token=1)  # noqa: SLF001
    assessment_mem, tel_mem = agent_mem._sample_and_assess_burden(force_quiescence_scan=True)  # noqa: SLF001
    assert assessment_mem.burden_state == "busy_managed"
    assert assessment_mem.allow_strict_bench is False
    assert tel_mem.active_jobs == 1
    assert tel_mem.active_gpu_slots == 0


def test_fs_zk8k_agent_strict_reservation_waits_for_cltm_cooldown_without_gpu_livelock(
    tmp_path: Path,
) -> None:
    """fs-zk8k: WorkerAgent holds strict reservation across GPU drain + multi-slice CLTM cooldown
    without pushing fake CONTENDED_EXTERNAL or allowing gpu_decode jobs to cut ahead and re-heat."""
    store = StateStore(tmp_path / "zk8k_agent.db")
    heartbeats_seen: list[NodeTelemetry] = []

    class _StoreClient:
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            heartbeats_seen.append(telemetry)
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec)
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    probe = FakeProbe()
    probe.update_sample(
        free_uma_gb=32.0,
        total_mem_gb=48.0,
        swap_used_mib=0.0,
        swap_total_mib=4096.0,
        swap_free_mib=4096.0,
        swap_delta_10s_mib=0.0,
        vm_pressure="normal",
        thermal_state="nominal",
        agx_device_util_pct=0.0,
        gpu_cltm_clamped_frac=0.0,
    )
    mock_exec = MockExecutor()

    agent = WorkerAgent(
        _StoreClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="m4-zk8k",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=0.08,  # Intentionally shorter than CLTM cooldown to prove multi-slice safety!
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: store.get_node("m4-zk8k") is not None, timeout=3.0)

        # 1. Start active gpu_decode job -> heats GPU CLTM to 1.00 (thermal=fair, non-critical).
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "g1.py"], est_sec=60.0, mem_gb=4.0),
            job_id="gpu-active",
        )
        _wait_until(lambda: "gpu-active" in mock_exec.handles, timeout=3.0)
        probe.update_sample(thermal_state="fair", gpu_cltm_clamped_frac=1.0)

        # 2. Submit Rank-1 exclusive_bench + a shorter gpu_decode cutter.
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=180.0, mem_gb=4.0),
            job_id="bench-starved",
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "cutter.py"], est_sec=5.0, mem_gb=4.0),
            job_id="gpu-cutter",
        )

        # Coordinator MUST reserve strict drain for bench-starved even while gpu_cltm_frac == 1.0!
        _wait_until(
            lambda: (n := store.get_node("m4-zk8k")) is not None
            and n.reserved_strict_job_id == "bench-starved",
            timeout=3.0,
            message="expected strict reservation for bench-starved while gpu-active heated CLTM to 1.0",
        )

        # 3. Finish gpu-active while GPU CLTM stays at 0.80 > 0.15 for > 2x strict_quiesce_wait_sec (0.20s).
        mock_exec.handles["gpu-active"].finish()
        probe.update_sample(thermal_state="fair", gpu_cltm_clamped_frac=0.80, agx_device_util_pct=0.0)
        time.sleep(0.22)

        # MUST NOT push fake CONTENDED_EXTERNAL, MUST NOT admit gpu-cutter, MUST preserve reservation!
        assert not any(hb.burden_state == BurdenState.CONTENDED_EXTERNAL for hb in heartbeats_seen)
        assert "gpu-cutter" not in mock_exec.handles
        assert store.get_job("gpu-cutter").state == JobState.QUEUED
        assert store.get_node("m4-zk8k").reserved_strict_job_id == "bench-starved"

        # 4. GPU CLTM cools down to 0.05 <= 0.15 -> bench-starved MUST claim & run FIRST!
        probe.update_sample(thermal_state="nominal", gpu_cltm_clamped_frac=0.05)
        _wait_until(
            lambda: "bench-starved" in mock_exec.handles,
            timeout=3.0,
            message="expected bench-starved to claim immediately once CLTM cooled below threshold",
        )
        assert "gpu-cutter" not in mock_exec.handles
        mock_exec.handles["bench-starved"].finish()
        _wait_until(lambda: store.get_job("bench-starved").state == JobState.SUCCEEDED, timeout=3.0)
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


def test_burden_loop_emits_rate_limited_warning_on_consecutive_heartbeat_failures_fs_jnfe(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-jnfe: consecutive heartbeat failures emit a rate-limited stderr warning + recovery notice."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    fail_mode = {"active": True, "calls": 0}
    orig_hb = client.heartbeat_node

    def _flaky_hb(node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
        fail_mode["calls"] += 1
        if fail_mode["active"]:
            raise OSError(65, "No route to host")
        return orig_hb(node_id, telemetry)

    client.heartbeat_node = _flaky_hb  # type: ignore[method-assign]
    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m5-jnfe-test",
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.03,
            claim_poll_sec=0.5,
        ),
        probe=probe,
        executor=MockExecutor(),
    )
    agent.start()
    try:
        _wait_until(lambda: fail_mode["calls"] >= 5, timeout=3.0, message="expected >=5 heartbeat attempts")
        err1 = capsys.readouterr().err
        assert err1.count("WARNING: node m5-jnfe-test heartbeat failed") == 1
        assert "No route to host" in err1

        # Recovery logs a single recovery line.
        fail_mode["active"] = False
        before = fail_mode["calls"]
        _wait_until(lambda: fail_mode["calls"] >= before + 2, timeout=3.0)
        err2 = capsys.readouterr().err
        assert "coordinator heartbeat recovered" in err2
    finally:
        agent.shutdown(grace_sec=1.0)


def test_legacy_gpu_queue_sjf_ticket_bridge_handoff_fs_5fq9(tmp_path: Path) -> None:
    """fs-5fq9: fast-worker registers a pure-stdlib legacy SJF ticket while external flock is held and clears it on claim/shutdown."""
    from fast_worker.legacy_lock import (
        LegacyFlockGuard,
        LegacyQueueTicketBridge,
        legacy_queue_dir_for_lock,
    )

    lock_file = tmp_path / "m4_gpu_validation.lock"
    q_root = tmp_path / "legacy_queue"
    q_dir = legacy_queue_dir_for_lock(lock_file, queue_root=q_root)
    q_dir.mkdir(parents=True)

    # Simulate an active legacy gpu_queue holder + a legacy waiter ticket in q_dir.
    legacy_waiter = q_dir / "legacy_waiter_1.json"
    legacy_waiter.write_text(
        json.dumps(
            {
                "ticket_id": "legacy_waiter_1",
                "pid": os.getpid(),
                "est_sec": 600.0,
                "enqueued_at": time.time(),
                "priority": 0,
                "label": "legacy-slow",
                "cmd": "legacy",
                "state": "queued",
                "started_at": None,
            }
        ),
        encoding="utf-8",
    )

    # Unit check on LegacyQueueTicketBridge atomic upsert + clear.
    bridge = LegacyQueueTicketBridge(node_id="m4-test", queue_root=q_root)
    tpath = bridge.upsert(lock_file, est_sec=30.0, enqueued_at=1000.0, priority=0, label="fast-worker:short")
    assert tpath is not None and tpath.exists()
    data = json.loads(tpath.read_text(encoding="utf-8"))
    assert data["state"] == "queued"
    assert data["pid"] == os.getpid()
    assert data["est_sec"] == 30.0
    assert data["enqueued_at"] == 1000.0
    bridge.clear()
    assert not tpath.exists()

    # Integration check: WorkerAgent publishes bridge ticket while external flock is held and
    # clears it automatically once the external flock releases and fast-worker claims the job.
    store = StateStore(tmp_path / "fs5fq9.db")

    class _BridgeStoreClient:
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def status(
            self,
            *,
            include_why: bool = False,
            include_terminal: bool = False,
            queue: str | None = None,
            limit: int = 100,
        ) -> Any:
            return store.build_cluster_status(
                include_why=include_why,
                include_terminal=include_terminal,
                queue=queue,
                limit=limit,
            )

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
        ) -> LeaseHeartbeatResult:
            return LeaseHeartbeatResult.from_dict(
                store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec)
            )

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    client: Any = _BridgeStoreClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    # Hold the legacy flock from a child process so is_lock_busy(lock_file) is True.
    holder_ready = tmp_path / "holder.ready"
    holder_release = tmp_path / "holder.release"
    holder_code = (
        "import fcntl, pathlib, time\n"
        f"f = open({str(lock_file)!r}, 'a+')\n"
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX)\n"
        f"pathlib.Path({str(holder_ready)!r}).write_text('1')\n"
        f"while not pathlib.Path({str(holder_release)!r}).exists():\n"
        "    time.sleep(0.02)\n"
        "fcntl.flock(f.fileno(), fcntl.LOCK_UN)\n"
        "f.close()\n"
    )
    holder = subprocess.Popen([sys.executable, "-c", holder_code])
    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m4-5fq9",
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=str(lock_file),
            legacy_queue_root=q_root,
            burden_interval_sec=0.05,
            claim_poll_sec=0.03,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    try:
        _wait_until(lambda: holder_ready.exists(), timeout=3.0, message="holder did not acquire flock")
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["echo", "fast-job"],
                est_sec=20.0,
                label="aged-fast-worker-job",
            ),
            job_id="fw-gpu-1",
            now=time.time() - 2400.0,  # promoted (>1800s wait)
        )
        agent.start()
        _wait_until(
            lambda: agent._legacy_ticket_bridge.active
            and agent._legacy_ticket_bridge.active_path is not None
            and agent._legacy_ticket_bridge.active_path.exists(),
            timeout=3.0,
            message="expected WorkerAgent to publish legacy SJF bridge ticket while external flock held",
        )
        ticket_path = agent._legacy_ticket_bridge.active_path
        assert ticket_path is not None
        ticket_json = json.loads(ticket_path.read_text(encoding="utf-8"))
        assert ticket_json["label"] == "fast-worker:aged-fast-worker-job"
        assert ticket_json["est_sec"] == 20.0
        assert ticket_json["state"] == "queued"

        # Release external flock -> agent claims fw-gpu-1 and clears the bridge ticket!
        holder_release.write_text("1", encoding="utf-8")
        holder.wait(timeout=3.0)
        _wait_until(lambda: "fw-gpu-1" in mock_exec.handles, timeout=3.0, message="expected fw-gpu-1 claimed after flock release")
        _wait_until(lambda: not ticket_path.exists(), timeout=3.0, message="expected bridge ticket cleared after claim")
        mock_exec.handles["fw-gpu-1"].finish()
        _wait_until(lambda: store.get_job("fw-gpu-1").state == JobState.SUCCEEDED, timeout=3.0)
    finally:
        holder_release.write_text("1", encoding="utf-8")
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=2.0)
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


def test_burden_loop_skips_stale_pre_transition_heartbeat_after_status_push(
    tmp_path: Path,
) -> None:
    """In-flight _burden_loop sample taken before _push_status_heartbeat(CONTENDED_EXTERNAL) must not overwrite it."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.03,
            claim_poll_sec=1.0,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )

    entered_soft_demotion = threading.Event()
    release_soft_demotion = threading.Event()
    orig_sync_soft = agent._sync_soft_demotion
    paused_once = {"done": False}

    def _blocking_sync_soft(*, reapply_for_stragglers: bool = False) -> None:
        if reapply_for_stragglers and not paused_once["done"]:
            paused_once["done"] = True
            entered_soft_demotion.set()
            release_soft_demotion.wait(timeout=2.0)
        orig_sync_soft(reapply_for_stragglers=reapply_for_stragglers)

    agent._sync_soft_demotion = _blocking_sync_soft  # type: ignore[method-assign]
    agent.start()
    try:
        assert entered_soft_demotion.wait(timeout=2.0), "_burden_loop did not reach sampling window"
        # Simulate strict precheck failure occurring while _burden_loop holds a pre-cooldown IDLE sample.
        with agent._state_lock:
            agent._strict_contended_until = time.monotonic() + 5.0
            agent._heartbeat_epoch += 1
        agent._push_status_heartbeat(override_state=BurdenState.CONTENDED_EXTERNAL)
        hb_idx_after_push = len(client.node_heartbeats)
        assert hb_idx_after_push >= 1
        assert client.node_heartbeats[-1][1].burden_state == BurdenState.CONTENDED_EXTERNAL

        # Unblock the stale _burden_loop tick and wait for subsequent fresh heartbeats.
        release_soft_demotion.set()
        _wait_until(
            lambda: len(client.node_heartbeats) >= hb_idx_after_push + 2,
            timeout=2.0,
            message="expected fresh post-cooldown heartbeats",
        )
        post_states = [t.burden_state for _, t in client.node_heartbeats[hb_idx_after_push - 1 :]]
        assert all(st == BurdenState.CONTENDED_EXTERNAL for st in post_states), (
            f"Stale pre-cooldown heartbeat overwrote CONTENDED_EXTERNAL: {post_states}"
        )
    finally:
        release_soft_demotion.set()
        agent.shutdown(grace_sec=0.5)


def test_strict_quiescence_confirms_zero_agx_after_refresh_interval_fs_pw8p(
    tmp_path: Path,
) -> None:
    """fs-pw8p: _wait_for_strict_quiescence confirms a 0.0% AGX read after one refresh interval."""
    import dataclasses

    # Case 1: first read is a reset-on-read 0.0%, confirmatory read reveals true 28.0% GPU load -> rejected!
    client1 = FakeCoordinatorClient()
    probe1 = FakeProbe()
    probe1.agx_perf_min_interval_sec = 0.03  # type: ignore[attr-defined]
    reads1 = {"n": 0}
    orig_sample1 = probe1.sample_burden

    def _reset_then_busy() -> HostBurdenSample:
        reads1["n"] += 1
        base = orig_sample1()
        util = 0.0 if reads1["n"] == 1 else 28.0
        return dataclasses.replace(base, agx_device_util_pct=util)

    probe1.sample_burden = _reset_then_busy  # type: ignore[method-assign]
    agent1 = WorkerAgent(
        client1,
        AgentConfig(
            state_dir=tmp_path / "s1",
            legacy_gpu_lock_path=None,
            strict_quiesce_wait_sec=0.12,
        ),
        probe=probe1,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    ok1, tel1 = agent1._wait_for_strict_quiescence(min_free_mem_gb=4.0)
    assert ok1 is False
    assert reads1["n"] >= 2
    assert tel1 is not None and tel1.agx_util_pct == 28.0

    # Case 2: genuinely idle GPU (0.0% on both initial and confirmatory read) -> admitted!
    client2 = FakeCoordinatorClient()
    probe2 = FakeProbe()
    probe2.agx_perf_min_interval_sec = 0.02  # type: ignore[attr-defined]
    reads2 = {"n": 0}
    orig_sample2 = probe2.sample_burden

    def _genuinely_idle() -> HostBurdenSample:
        reads2["n"] += 1
        return dataclasses.replace(orig_sample2(), agx_device_util_pct=0.0)

    probe2.sample_burden = _genuinely_idle  # type: ignore[method-assign]
    agent2 = WorkerAgent(
        client2,
        AgentConfig(
            state_dir=tmp_path / "s2",
            legacy_gpu_lock_path=None,
            strict_quiesce_wait_sec=0.30,
        ),
        probe=probe2,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    ok2, tel2 = agent2._wait_for_strict_quiescence(min_free_mem_gb=4.0)
    assert ok2 is True
    assert reads2["n"] == 2
    assert tel2 is not None and tel2.agx_util_pct == 0.0


def test_strict_precheck_failure_clears_reserving_strict_before_release_heartbeats(
    tmp_path: Path,
) -> None:
    """Clearing _reserving_strict_job_id before release prevents RESERVING_STRICT heartbeats in finally window."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()
    bench_job = _make_job("bench-clear-reserving", profile=Profile.BENCH, quiesce="strict", fencing_token=9)

    class _BusyEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            return EvictionResult(
                url=url,
                ok=False,
                state="LOADED",
                evicted=False,
                active_requests=1,
                attempts=1,
                elapsed_ms=1.0,
                reason="server_busy",
            )

    release_seen = threading.Event()
    allow_finally = threading.Event()
    orig_release = client.release_job

    def _delayed_release(*args: Any, **kwargs: Any) -> Any:
        res = orig_release(*args, **kwargs)
        release_seen.set()
        allow_finally.wait(timeout=1.0)
        return res

    client.release_job = _delayed_release  # type: ignore[method-assign]
    client.claim_handler = lambda _nid, _ttl, t: (
        ClaimResult(job=None, retry_after_sec=0.03)
        if (t is not None and t.burden_state == BurdenState.CONTENDED_EXTERNAL)
        else ClaimResult(job=bench_job)
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:19999",),
            burden_interval_sec=0.02,
            claim_poll_sec=0.03,
            strict_quiesce_wait_sec=0.05,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
        evictor=_BusyEvictor(),
    )
    agent.start()
    try:
        assert release_seen.wait(timeout=3.0), "strict job was not released on eviction failure"
        hbs_at_release = len(client.node_heartbeats)
        _wait_until(
            lambda: len(client.node_heartbeats) >= hbs_at_release + 3,
            timeout=2.0,
            message="expected burden heartbeats while _run_job was stalled between release and finally",
        )
        post_states = [t.burden_state for _, t in client.node_heartbeats[hbs_at_release:]]
        assert all(st == BurdenState.CONTENDED_EXTERNAL for st in post_states), (
            f"Stale RESERVING_STRICT leaked into post-release heartbeats: {post_states}"
        )
    finally:
        allow_finally.set()
        agent.shutdown(grace_sec=0.5)


def test_rotating_macos_contenders_degrade_admission_and_annotate_receipt_fs_y6o7(
    tmp_path: Path,
) -> None:
    """fs-y6o7: rotating OS daemons degrade after max_strict_wait_sec and annotate receipt with quiesce_degraded + contender_samples."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    # Rotate macOS idle daemons continuously: mds -> bird -> XProtectRemediator -> knowledgeconstructiond.
    probe.set_processes(
        [
            ProcessInfo(
                pid=349,
                ppid=1,
                pgid=349,
                cpu_pct=65.0,
                rss_mib=40.0,
                phys_footprint_mib=30.0,
                command="/System/Library/Frameworks/CoreServices.framework/mds",
            ),
        ]
    )
    probe.update_sample(agx_device_util_pct=22.0)

    # Strict bench job that has already waited > max_strict_wait_sec=10s.
    spec = JobSpec.from_profile(
        Profile.BENCH,
        ["python", "bench.py"],
        quiesce="strict",
        max_strict_wait_sec=10.0,
        est_sec=60.0,
    )
    bench_job = JobRecord(
        job_id="bench-degraded-rot",
        spec=spec,
        state=JobState.RUNNING,
        created_at=time.time() - 120.0,
        enqueued_at=time.time() - 120.0,
        fencing_token=1,
    )
    dispatched = {"done": False}

    def _claim_once(_nid: str, _ttl: float, _tel: NodeTelemetry | None) -> ClaimResult:
        if not dispatched["done"]:
            dispatched["done"] = True
            return ClaimResult(job=bench_job)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client.claim_handler = _claim_once

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.03,
            claim_poll_sec=0.03,
            strict_quiesce_wait_sec=0.25,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(
            lambda: "bench-degraded-rot" in mock_exec.handles,
            timeout=3.0,
            message="degraded strict bench job failed to launch after exceeding max_strict_wait_sec",
        )
        # Rotate contenders while the job is running so _burden_loop captures mid-run samples.
        probe.set_processes(
            [
                ProcessInfo(
                    pid=711,
                    ppid=1,
                    pgid=711,
                    cpu_pct=35.0,
                    rss_mib=25.0,
                    phys_footprint_mib=20.0,
                    command="/System/Library/PrivateFrameworks/CloudDocsDaemon.framework/bird",
                ),
            ]
        )
        time.sleep(0.08)
        probe.set_processes(
            [
                ProcessInfo(
                    pid=922,
                    ppid=1,
                    pgid=922,
                    cpu_pct=52.0,
                    rss_mib=30.0,
                    phys_footprint_mib=25.0,
                    command="/Library/Apple/System/Library/CoreServices/XProtect.app/Contents/MacOS/XProtectRemediatorSnowflake",
                ),
                ProcessInfo(
                    pid=998,
                    ppid=1,
                    pgid=998,
                    cpu_pct=41.0,
                    rss_mib=35.0,
                    phys_footprint_mib=30.0,
                    command="/System/Library/PrivateFrameworks/IntelligencePlatformCore.framework/knowledgeconstructiond",
                ),
            ]
        )
        time.sleep(0.08)
        mock_exec.handles["bench-degraded-rot"].finish()

        _wait_until(
            lambda: len(client.completions) == 1,
            timeout=3.0,
            message="degraded strict bench job did not report completion",
        )
        comp = client.completions[0]
        assert comp["state"] == JobState.SUCCEEDED
        receipt = comp["receipt"]
        assert receipt is not None
        assert receipt["valid_row61"] is False
        extra = receipt.get("extra") or {}
        assert extra.get("quiesce_degraded") is True
        assert float(extra.get("quiesce_degraded_wait_sec", 0.0)) >= 10.0
        contenders_seen = extra.get("contenders_seen") or []
        samples = extra.get("contender_samples") or []
        assert len(samples) >= 2
        joined_seen = " ".join(contenders_seen)
        assert "os_indexing_or_backup:mds" in joined_seen
        assert any(
            token in joined_seen
            for token in (
                "os_indexing_or_backup:bird",
                "os_indexing_or_backup:xprotectremediatorsnowflake",
                "os_indexing_or_backup:knowledgeconstructiond",
            )
        ), f"Expected rotating OS daemons in contenders_seen, got: {contenders_seen}"
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=0.5)


def test_agent_midrun_own_agx_valid_and_sustained_contender_invalidates_fs_k8ad(
    tmp_path: Path,
) -> None:
    """fs-k8ad: managed GPU bench's own AGX util stays valid_row61=True; mid-run mediaanalysisd invalidates & heartbeats contended_midrun."""
    # Subtest A: Managed GPU bench drives AGX to 95% with zero external contenders -> valid_row61=True, zero 'during' samples.
    client_clean = FakeCoordinatorClient()
    mock_exec_clean = MockExecutor()
    probe_clean = FakeProbe()
    probe_clean.update_sample(agx_device_util_pct=0.0)
    probe_clean.set_processes([])

    bench_clean = JobRecord(
        job_id="bench-own-agx",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=60.0),
        state=JobState.RUNNING,
        created_at=time.time() - 5.0,
        enqueued_at=time.time() - 5.0,
        fencing_token=1,
    )
    sent_clean = {"done": False}
    client_clean.claim_handler = lambda _n, _ttl, _tel: (
        ClaimResult(job=bench_clean)
        if not sent_clean["done"] and not sent_clean.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_clean = WorkerAgent(
        client_clean,
        AgentConfig(
            state_dir=tmp_path / "clean",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.02,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.2,
        ),
        probe=probe_clean,
        executor=mock_exec_clean,  # type: ignore[arg-type]
    )
    agent_clean.start()
    try:
        _wait_until(
            lambda: "bench-own-agx" in mock_exec_clean.handles,
            timeout=3.0,
            message="clean strict bench did not launch",
        )
        # Simulate the managed GPU bench driving AGX to 96% with zero external contenders.
        probe_clean.update_sample(agx_device_util_pct=96.0)
        _wait_for_two_burden_ticks(agent_clean, "bench-own-agx")
        probe_clean.update_sample(agx_device_util_pct=0.0)
        mock_exec_clean.handles["bench-own-agx"].finish()
        _wait_until(
            lambda: len(client_clean.completions) == 1,
            timeout=3.0,
            message="clean strict bench did not complete",
        )
        rec_clean = client_clean.completions[0]["receipt"]
        assert rec_clean is not None
        assert rec_clean["valid_row61"] is True
        extra_clean = rec_clean.get("extra") or {}
        during_samples_clean = [
            s for s in (extra_clean.get("contender_samples") or []) if s.get("phase") == "during"
        ]
        assert during_samples_clean == []
        assert int(extra_clean.get("during_total_ticks", 0)) >= 2
        assert int(extra_clean.get("during_contended_ticks", 0)) == 0
    finally:
        for h in list(mock_exec_clean.handles.values()):
            h.finish()
        agent_clean.shutdown(grace_sec=0.5)

    # Subtest B: Clean startup followed by sustained mediaanalysisd mid-run -> valid_row61=False + contended_midrun heartbeat.
    client_bad = FakeCoordinatorClient()
    hb_contended_seen: list[bool] = []
    orig_hb = client_bad.heartbeat_job

    def _spy_hb(
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        lease_ttl_sec: float = 30.0,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
        phase: str | None = None,
        contended_midrun: bool | None = None,
    ) -> LeaseHeartbeatResult:
        if contended_midrun is True:
            hb_contended_seen.append(True)
        return orig_hb(
            job_id,
            node_id,
            fencing_token,
            lease_ttl_sec=lease_ttl_sec,
            last_output_at=last_output_at,
            last_log_line=last_log_line,
            phase=phase,
        )

    client_bad.heartbeat_job = _spy_hb  # type: ignore[method-assign]
    mock_exec_bad = MockExecutor()
    probe_bad = FakeProbe()
    probe_bad.update_sample(agx_device_util_pct=0.0)
    probe_bad.set_processes([])

    bench_bad = JobRecord(
        job_id="bench-midrun-bad",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=60.0),
        state=JobState.RUNNING,
        created_at=time.time() - 5.0,
        enqueued_at=time.time() - 5.0,
        fencing_token=1,
    )
    sent_bad = {"done": False}
    client_bad.claim_handler = lambda _n, _ttl, _tel: (
        ClaimResult(job=bench_bad)
        if not sent_bad["done"] and not sent_bad.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent_bad = WorkerAgent(
        client_bad,
        AgentConfig(
            state_dir=tmp_path / "bad",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.02,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.2,
        ),
        probe=probe_bad,
        executor=mock_exec_bad,  # type: ignore[arg-type]
    )
    agent_bad.start()
    try:
        _wait_until(
            lambda: "bench-midrun-bad" in mock_exec_bad.handles,
            timeout=3.0,
            message="midrun strict bench did not launch",
        )
        # Inject sustained mediaanalysisd mid-run.
        probe_bad.set_processes(
            [
                ProcessInfo(
                    pid=4242,
                    ppid=1,
                    pgid=4242,
                    cpu_pct=300.0,
                    rss_mib=180.0,
                    phys_footprint_mib=180.0,
                    command="/System/Library/PrivateFrameworks/MediaAnalysis.framework/Versions/A/mediaanalysisd",
                )
            ]
        )
        _wait_until(
            lambda: len(hb_contended_seen) >= 1,
            timeout=3.0,
            message="agent did not send contended_midrun=True heartbeat",
        )
        mock_exec_bad.handles["bench-midrun-bad"].finish()
        _wait_until(
            lambda: len(client_bad.completions) == 1,
            timeout=3.0,
            message="midrun strict bench did not complete",
        )
        rec_bad = client_bad.completions[0]["receipt"]
        assert rec_bad is not None
        assert rec_bad["valid_row61"] is False
        extra_bad = rec_bad.get("extra") or {}
        assert extra_bad.get("midrun_contended") is True
        assert extra_bad.get("invalid_reason") == "midrun_contention:os_indexing_or_backup"
        assert int(extra_bad.get("during_max_consec_contended", 0)) >= 2
    finally:
        for h in list(mock_exec_bad.handles.values()):
            h.finish()
        agent_bad.shutdown(grace_sec=0.5)


def test_agent_external_flock_holder_age_ownership_and_cwd_basename_fs_u41c(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fs-u41c: tracks external flock holder first-seen/age, resets on PID change or release, detects orphan vs external ownership, and keeps cwd PII-safe."""
    from fast_worker import agent as agent_mod
    from fast_worker import legacy_lock as ll

    # 1. Pure helper checks: PII-safe cwd basename & ownership classification.
    assert ll._sanitize_cwd_basename("/var/tmp/workspace/fast-silicon/") == "fast-silicon"  # noqa: SLF001
    assert ll._classify_env_text_ownership("python3.12 PATH=/usr/bin FAST_SILICON_GPU_LOCK_HELD=1") == "orphaned fast-worker child"  # noqa: SLF001
    assert ll._classify_env_text_ownership("PATH=/usr/bin\x00FAST_SILICON_GPU_LOCK_HELD_PATH=/tmp/m5.lock\x00") == "orphaned fast-worker child"  # noqa: SLF001
    assert ll._classify_env_text_ownership("python3.12 PATH=/usr/bin HOME=/var/empty") == "external"  # noqa: SLF001
    assert ll._classify_env_text_ownership("python3.12 run.py") == "unknown"  # noqa: SLF001

    # 2. Fake external lock holder tracked across heartbeats in WorkerAgent.
    lock_file = tmp_path / "m5_fake.lock"
    lock_file.write_text("", encoding="utf-8")

    state = {
        "busy": True,
        "info": ll.ExternalFlockHolderInfo(
            summary="pid=56578 cmd=python3.12",
            pid=56578,
            cmd="python3.12",
            cwd_basename="my-project",
            ownership="orphaned fast-worker child",
        ),
    }
    monkeypatch.setattr(agent_mod, "is_lock_busy", lambda _p: bool(state["busy"]))
    monkeypatch.setattr(ll, "is_lock_busy", lambda _p: bool(state["busy"]))
    monkeypatch.setattr(
        ll,
        "inspect_external_flock_holder_details",
        lambda _p, timeout_sec=2.0: state["info"] if state["busy"] else None,
    )

    client = FakeCoordinatorClient()
    probe = FakeProbe()
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "u41c",
            legacy_gpu_lock_path=str(lock_file),
            burden_interval_sec=0.5,
            claim_poll_sec=0.5,
        ),
        probe=probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )

    _, tel1 = agent._sample_and_assess_burden(force_quiescence_scan=True, allow_flock_holder_probe=True)  # noqa: SLF001
    assert tel1.external_flock_held is True
    assert tel1.external_flock_holder == "pid=56578 cmd=python3.12"
    assert tel1.external_flock_holder_cwd == "my-project"
    assert tel1.external_flock_holder_ownership == "orphaned fast-worker child"
    assert tel1.external_flock_holder_first_seen_at is not None
    assert tel1.external_flock_holder_age_sec is not None
    first_seen_1 = tel1.external_flock_holder_first_seen_at

    # Backdate internal monotonic clock by 200s to verify age advances without sleeping.
    agent._flock_holder_first_seen_mono = time.monotonic() - 200.0  # noqa: SLF001
    _, tel2 = agent._sample_and_assess_burden(force_quiescence_scan=True, allow_flock_holder_probe=True)  # noqa: SLF001
    assert tel2.external_flock_holder_first_seen_at == first_seen_1
    assert tel2.external_flock_holder_age_sec is not None and tel2.external_flock_holder_age_sec >= 199.0

    # PID change resets first_seen / age and updates ownership cleanly.
    state["info"] = ll.ExternalFlockHolderInfo(
        summary="pid=59910 cmd=python3.13",
        pid=59910,
        cmd="python3.13",
        cwd_basename="other-repo",
        ownership="external",
    )
    agent._cached_flock_holder_mono = 0.0  # force cache refresh  # noqa: SLF001
    _, tel3 = agent._sample_and_assess_burden(force_quiescence_scan=True, allow_flock_holder_probe=True)  # noqa: SLF001
    assert tel3.external_flock_holder == "pid=59910 cmd=python3.13"
    assert tel3.external_flock_holder_ownership == "external"
    assert tel3.external_flock_holder_cwd == "other-repo"
    assert tel3.external_flock_holder_age_sec is not None and tel3.external_flock_holder_age_sec < 5.0

    # Lock release clears all holder telemetry cleanly.
    state["busy"] = False
    _, tel4 = agent._sample_and_assess_burden(force_quiescence_scan=True, allow_flock_holder_probe=True)  # noqa: SLF001
    assert tel4.external_flock_held is False
    assert tel4.external_flock_holder is None
    assert tel4.external_flock_holder_first_seen_at is None
    assert tel4.external_flock_holder_age_sec is None
    assert tel4.external_flock_holder_cwd is None
    assert tel4.external_flock_holder_ownership is None


def test_agent_preemptible_victim_terminates_and_releases_lock_only_after_exit_fs_yard(
    tmp_path: Path,
) -> None:
    """fs-yard & $HOME fix: $HOME cwd redacts username; preempted victim receives cancel/SIGTERM, holds lock until PGID exits, then requeues via release_job."""
    from fast_worker import legacy_lock as ll

    # 1. $HOME redaction prevents OS username leaks in external_flock_holder_cwd.
    assert ll._sanitize_cwd_basename(str(Path.home())) == "$HOME"  # noqa: SLF001
    assert ll._sanitize_cwd_basename(os.path.join(os.sep, "Users", "someuser")) == "$HOME"  # noqa: SLF001
    assert ll._sanitize_cwd_basename("/home/someuser/") == "$HOME"  # noqa: SLF001
    assert ll._sanitize_cwd_basename(os.path.join(os.sep, "Users", "someuser", "Work", "my-repo")) == "my-repo"  # noqa: SLF001

    # 2. Fake executor holding a real LegacyFlockGuard until the child exits:
    #    verify lock stays held during SIGTERM grace and is released STRICTLY after PGID exit
    #    before the agent calls release_job(..., reason="preempted_by:job-urgent").
    lock_file = tmp_path / "gpu_preempt.lock"
    events: list[str] = []
    cancel_seen = threading.Event()
    allow_exit = threading.Event()

    class _LockHoldingHandle:
        def __init__(self, spec: ExecutionSpec) -> None:
            self.job_id = spec.job_id
            self.pgid = 77777
            self.plan = type("Plan", (), {"preexec_affinity": None})()
            self._guard = ll.LegacyFlockGuard(lock_file)
            self._guard.acquire_nonblocking()
            self.is_running = True
            self.cancel_reasons: list[str] = []
            self.last_output_at = time.time()
            self.last_log_line = "step 1"

        def cancel(self, reason: str = "cancelled") -> None:
            self.cancel_reasons.append(reason)
            events.append(f"cancel:{reason}")
            cancel_seen.set()

        def wait(self) -> ExecutionReceipt:
            assert cancel_seen.wait(timeout=3.0)
            # While the child process group is still checkpointing/exiting, the lock MUST still be held!
            assert ll.is_lock_busy(lock_file) is True
            allow_exit.wait(timeout=3.0)
            # Child exits first, THEN guard releases the lock.
            events.append("pgid_exited")
            self.is_running = False
            self._guard.release()
            events.append("lock_released")
            return ExecutionReceipt(
                job_id=self.job_id,
                state="cancelled",
                exit_code=-15,
                failure_reason="preempted_by:job-urgent",
                started_at=time.time() - 1.0,
                finished_at=time.time(),
                duration_s=1.0,
                legacy_lock_path=str(lock_file),
            )

    handle_box: list[_LockHoldingHandle] = []

    class _PreemptExecutor:
        def launch(self, spec: ExecutionSpec) -> _LockHoldingHandle:
            assert spec.env.get("FAST_WORKER_PREEMPTIBLE") == "1"
            assert spec.env.get("FAST_WORKER_PREEMPT_EXIT_CODE") == "75"
            h = _LockHoldingHandle(spec)
            handle_box.append(h)
            return h

    client = FakeCoordinatorClient()
    victim = JobRecord(
        job_id="job-victim",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], preemptible=True, owner="batch-1"),
        state=JobState.RUNNING,
        created_at=time.time() - 5.0,
        enqueued_at=time.time() - 5.0,
        fencing_token=1,
    )
    sent = {"done": False}
    client.claim_handler = lambda _n, _ttl, _tel: (
        ClaimResult(job=victim)
        if not sent["done"] and not sent.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    client.heartbeat_job_handler = lambda _jid, _nid, _ft, _ttl: LeaseHeartbeatResult(
        abort=False,
        cancel_requested=False,
        preempt_requested=True,
        preempted_by="job-urgent",
    )

    orig_release = client.release_job

    def _spy_release(job_id: str, node_id: str, fencing_token: int, *, reason: str = "external_flock_busy") -> JobRecord:
        assert ll.is_lock_busy(lock_file) is False
        events.append(f"release_job:{reason}")
        return orig_release(job_id, node_id, fencing_token, reason=reason)

    client.release_job = _spy_release  # type: ignore[method-assign]

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "yard_agent",
            legacy_gpu_lock_path=str(lock_file),
            burden_interval_sec=0.2,
            claim_poll_sec=0.02,
            lease_ttl_sec=0.6,
            lease_heartbeat_sec=0.03,
        ),
        probe=FakeProbe(),
        executor=_PreemptExecutor(),  # type: ignore[arg-type]
    )
    agent.start()
    try:
        assert cancel_seen.wait(timeout=3.0)
        # Lock MUST still be held and job MUST NOT be released while process group is still exiting.
        assert ll.is_lock_busy(lock_file) is True
        assert client.releases == []
        assert client.completions == []

        allow_exit.set()
        _wait_until(
            lambda: len(client.releases) == 1,
            timeout=3.0,
            message="preempted victim did not requeue via release_job",
        )
        assert client.completions == []
        assert client.releases[0][0] == "job-victim"
        assert client.releases[0][3] == "preempted_by:job-urgent"
        assert events == [
            "cancel:preempted_by:job-urgent",
            "pgid_exited",
            "lock_released",
            "release_job:preempted_by:job-urgent",
        ]
    finally:
        allow_exit.set()
        agent.shutdown(grace_sec=0.5)


def test_agent_midrun_mtl_compiler_service_preserves_valid_row61_fs_65t4(
    tmp_path: Path,
) -> None:
    """fs-65t4: MTLCompilerService XPC during strict GPU bench does not invalidate valid_row61."""
    from fast_worker.models import compute_valid_row61, evaluate_midrun_contention

    mtl_xpc = ProcessInfo(
        pid=28094,
        ppid=1,
        pgid=28094,
        cpu_pct=88.0,
        rss_mib=160.0,
        phys_footprint_mib=None,
        command=(
            "/System/Library/Frameworks/Metal.framework/Versions/A/XPCServices/"
            "MTLCompilerService.xpc/Contents/MacOS/MTLCompilerService"
        ),
    )

    client = FakeCoordinatorClient()
    mock_exec = MockExecutor()
    probe = FakeProbe()
    probe.update_sample(agx_device_util_pct=0.0)
    probe.set_processes([])

    bench_job = JobRecord(
        job_id="bench-mtl-xpc",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench_abba.py"], quiesce="strict", est_sec=60.0),
        state=JobState.RUNNING,
        created_at=time.time() - 5.0,
        enqueued_at=time.time() - 5.0,
        fencing_token=1,
    )
    sent = {"done": False}
    client.claim_handler = lambda _n, _ttl, _tel: (
        ClaimResult(job=bench_job)
        if not sent["done"] and not sent.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "mtl-xpc",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.02,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.2,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(
            lambda: "bench-mtl-xpc" in mock_exec.handles,
            timeout=3.0,
            message="strict GPU bench did not launch",
        )
        # Simulate Metal XPC shader compiler spiking to 88% CPU alongside managed GPU AGX util.
        probe.update_sample(agx_device_util_pct=94.0)
        probe.set_processes([mtl_xpc])
        _wait_for_two_burden_ticks(agent, "bench-mtl-xpc")
        probe.set_processes([])
        probe.update_sample(agx_device_util_pct=0.0)
        mock_exec.handles["bench-mtl-xpc"].finish()

        _wait_until(
            lambda: len(client.completions) == 1,
            timeout=3.0,
            message="strict GPU bench did not complete",
        )
        rec = client.completions[0]["receipt"]
        assert rec is not None
        assert rec["valid_row61"] is True
        assert compute_valid_row61(rec) is True
        assert evaluate_midrun_contention(rec) == (False, None)
        extra = rec.get("extra") or {}
        assert int(extra.get("during_total_ticks", 0)) >= 2
        assert int(extra.get("during_contended_ticks", 0)) == 0
        during_samples = [
            s for s in (extra.get("contender_samples") or []) if s.get("phase") == "during"
        ]
        assert during_samples == []
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=0.5)


def test_agent_aborts_reserving_strict_immediately_on_cancel_or_relax_fs_jkc4(
    tmp_path: Path,
) -> None:
    """fs-jkc4: cancelling or tuning a reserved strict job exits reserving_strict immediately."""
    from fast_worker.store import StateStore

    store = StateStore(tmp_path / "fs_jkc4.db")

    class _StoreClient(FakeCoordinatorClient):
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            last_output_at: float | None = None,
            last_log_line: str | None = None,
            phase: str | None = None,
            contended_midrun: bool | None = None,
        ) -> LeaseHeartbeatResult:
            return LeaseHeartbeatResult.from_dict(
                store.renew_lease(
                    job_id,
                    node_id,
                    fencing_token,
                    lease_ttl_sec=lease_ttl_sec,
                    last_output_at=last_output_at,
                    last_log_line=last_log_line,
                    phase=phase,
                    contended_midrun=contended_midrun,
                )
            )

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    client = _StoreClient()
    mock_exec = MockExecutor()
    probe = FakeProbe()
    probe.update_sample(agx_device_util_pct=0.0, free_uma_gb=32.0)
    probe.set_processes([])

    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m4-jkc4",
            state_dir=tmp_path / "agent",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.03,
            strict_drain_timeout_sec=30.0,
            strict_quiesce_wait_sec=30.0,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(
            lambda: any(n.node_id == "m4-jkc4" for n in store.list_nodes()),
            timeout=3.0,
            message="agent did not register node",
        )

        # Subtest A: Cancel a reserved strict job mid-drain while a non-pausable mem_heavy job runs.
        store.submit_job(
            JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build"], mem_gb=4.0, cpu_cores=1),
            job_id="job-mem-active",
        )
        _wait_until(
            lambda: "job-mem-active" in mock_exec.handles,
            timeout=3.0,
            message="mem_heavy job did not launch",
        )

        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "strict.py"], quiesce="strict", priority=-5),
            job_id="job-strict-cancel",
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "quick.py"], priority=0),
            job_id="job-cpu-waiter",
        )

        # Wait until agent has entered reserving_strict for job-strict-cancel.
        _wait_until(
            lambda: (
                agent._reserving_strict_job_id == "job-strict-cancel"
                and store.get_node("m4-jkc4").reserved_strict_job_id == "job-strict-cancel"
                and store.get_node("m4-jkc4").telemetry.burden_state == BurdenState.RESERVING_STRICT
            ),
            timeout=3.0,
            message="agent did not enter reserving_strict for job-strict-cancel",
        )
        assert "job-cpu-waiter" not in mock_exec.handles

        # Cancel job-strict-cancel while job-mem-active is STILL running!
        store.cancel_job("job-strict-cancel")

        # Agent must immediately exit reserving_strict and admit job-cpu-waiter (well under 30s drain timeout).
        _wait_until(
            lambda: (
                agent._reserving_strict_job_id is None
                and store.get_node("m4-jkc4").telemetry.burden_state != BurdenState.RESERVING_STRICT
                and "job-cpu-waiter" in mock_exec.handles
            ),
            timeout=2.5,
            message="agent stayed stuck in reserving_strict after strict job was cancelled",
        )

        # Finish Subtest A active jobs before Subtest B.
        mock_exec.handles["job-mem-active"].finish()
        mock_exec.handles["job-cpu-waiter"].finish()
        _wait_until(
            lambda: (
                store.get_job("job-mem-active").state == JobState.SUCCEEDED
                and store.get_job("job-cpu-waiter").state == JobState.SUCCEEDED
            ),
            timeout=3.0,
            message="Subtest A jobs did not complete",
        )

        # Subtest B: Relax a reserved strict job (--quiesce soft) mid-quiescence wait.
        # Hold external AGX busy so _wait_for_strict_quiescence cannot admit strict.
        probe.update_sample(agx_device_util_pct=55.0)
        # Keep a short pausable CPU job running briefly so the strict job triggers reserving_strict
        # while AGX is momentarily quiet, then raise AGX during quiescence wait.
        probe.update_sample(agx_device_util_pct=0.0)
        store.submit_job(
            JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build2"], mem_gb=4.0, cpu_cores=1),
            job_id="job-mem-brief",
        )
        _wait_until(
            lambda: "job-mem-brief" in mock_exec.handles,
            timeout=3.0,
            message="brief mem job did not launch",
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "strict2.py"], quiesce="strict", priority=-5),
            job_id="job-strict-relax",
        )
        _wait_until(
            lambda: (
                agent._reserving_strict_job_id == "job-strict-relax"
                and store.get_node("m4-jkc4").reserved_strict_job_id == "job-strict-relax"
            ),
            timeout=3.0,
            message="agent did not reserve job-strict-relax",
        )
        # Raise external AGX to 55% and finish job-mem-brief so agent enters _wait_for_strict_quiescence.
        probe.update_sample(agx_device_util_pct=55.0)
        mock_exec.handles["job-mem-brief"].finish()
        _wait_until(
            lambda: store.get_job("job-mem-brief").state == JobState.SUCCEEDED,
            timeout=3.0,
            message="brief mem job did not finish",
        )
        time.sleep(0.15)
        assert agent._reserving_strict_job_id == "job-strict-relax"

        # Tune job-strict-relax to --quiesce soft mid-quiescence wait -> must abort wait & run immediately!
        store.tune_job("job-strict-relax", {"quiesce": "soft"})
        _wait_until(
            lambda: (
                agent._reserving_strict_job_id is None
                and "job-strict-relax" in mock_exec.handles
            ),
            timeout=2.5,
            message="relaxed job-strict-relax did not abort quiescence wait and launch immediately",
        )
        mock_exec.handles["job-strict-relax"].finish()
        _wait_until(
            lambda: store.get_job("job-strict-relax").state == JobState.SUCCEEDED,
            timeout=3.0,
            message="relaxed job-strict-relax did not finish",
        )
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=0.5)
        store.close()


def test_agent_ships_fail_loud_logs_on_sync_launch_and_artifact_errors_fs_sm9y(
    tmp_path: Path,
) -> None:
    """Verify WorkerAgent ships '[fast-worker]' diagnostics into job logs on sync/launch/artifact errors (fs-sm9y)."""
    from fast_worker.placement import HostPlacementCaps, NoopPlacement

    client = FakeCoordinatorClient()
    queue_jobs: list[JobRecord] = []

    def _claim(node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None) -> ClaimResult:
        with client.lock:
            if queue_jobs:
                rec = queue_jobs.pop(0)
                rec.state = JobState.RUNNING
                rec.node_id = node_id
                rec.fencing_token += 1
                client.jobs[rec.job_id] = rec
                return ClaimResult(job=rec)
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim
    probe = FakeProbe()
    probe.update_sample(free_uma_gb=30.0, agx_device_util_pct=0.0)
    probe.set_processes([])

    class _SelectiveSyncer:
        def __init__(self) -> None:
            self.fail_materialize = False
            self.fail_artifacts = False

        def materialize_for_job(self, job: JobRecord, c: Any, work_root: Path) -> Path:
            if self.fail_materialize:
                raise RuntimeError("corrupt bundle payload")
            wd = work_root / f"{job.job_id}_wd"
            wd.mkdir(parents=True, exist_ok=True)
            return wd

        def collect_artifacts(
            self, job: JobRecord, workdir: Path, c: Any, *, node_id: str, fencing_token: int
        ) -> list[str]:
            if self.fail_artifacts:
                raise RuntimeError("artifact upload rejected")
            return []

        def cleanup_workdir(self, job: JobRecord, workdir: Path) -> None:
            return None

    syncer = _SelectiveSyncer()
    noop_caps = HostPlacementCaps(
        system="Linux",
        cpu_cores=4,
        perf_cores=4,
        eff_cores=0,
        has_taskpolicy=False,
        has_caffeinate=False,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
        mem_gb=32.0,
    )
    real_exec = JobExecutor(placement_backend=NoopPlacement(noop_caps))
    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m4-sm9y",
            state_dir=tmp_path / "agent",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            burden_interval_sec=0.05,
            lease_ttl_sec=5.0,
        ),
        probe=probe,
        executor=real_exec,
        syncer=syncer,
    )
    agent.start()
    try:
        # 1. Missing binary -> launch_error shipped into fast-worker logs.
        missing_bin = str(tmp_path / "definitely_does_not_exist_bin")
        with client.lock:
            queue_jobs.append(
                JobRecord(
                    job_id="job-sm9y-launch-err",
                    spec=JobSpec.from_profile(Profile.CPU, [missing_bin, "--version"]),
                    state=JobState.QUEUED,
                )
            )
        _wait_until(
            lambda: any(c["job_id"] == "job-sm9y-launch-err" for c in client.completions),
            timeout=5.0,
            message="missing-binary job did not fail",
        )
        c_launch = next(c for c in client.completions if c["job_id"] == "job-sm9y-launch-err")
        assert c_launch["state"] == "failed"
        assert c_launch["exit_code"] is None
        assert str(c_launch["failure_reason"]).startswith("launch_error:")
        launch_logs = client.read_job_logs("job-sm9y-launch-err").data
        assert "[fast-worker]" in launch_logs
        assert "launch_error:" in launch_logs

        # 2. Bad bundle / sync failure -> sync_error shipped into fast-worker logs.
        syncer.fail_materialize = True
        with client.lock:
            queue_jobs.append(
                JobRecord(
                    job_id="job-sm9y-sync-err",
                    spec=JobSpec.from_profile(Profile.CPU, [sys.executable, "-c", "print('x')"]),
                    state=JobState.QUEUED,
                )
            )
        _wait_until(
            lambda: any(c["job_id"] == "job-sm9y-sync-err" for c in client.completions),
            timeout=5.0,
            message="sync-error job did not fail",
        )
        c_sync = next(c for c in client.completions if c["job_id"] == "job-sm9y-sync-err")
        assert c_sync["state"] == "failed"
        assert c_sync["exit_code"] is None
        assert str(c_sync["failure_reason"]).startswith("sync_error:")
        sync_logs = client.read_job_logs("job-sm9y-sync-err").data
        assert "[fast-worker]" in sync_logs
        assert "sync_error:RuntimeError:corrupt bundle payload" in sync_logs

        # 3. Artifact collection failure -> artifact_error shipped into fast-worker logs.
        syncer.fail_materialize = False
        syncer.fail_artifacts = True
        with client.lock:
            queue_jobs.append(
                JobRecord(
                    job_id="job-sm9y-art-err",
                    spec=JobSpec.from_profile(
                        Profile.CPU,
                        [sys.executable, "-c", "print('child-ok')"],
                        artifacts=["out.txt"],
                    ),
                    state=JobState.QUEUED,
                )
            )
        _wait_until(
            lambda: any(c["job_id"] == "job-sm9y-art-err" for c in client.completions),
            timeout=5.0,
            message="artifact-error job did not fail",
        )
        c_art = next(c for c in client.completions if c["job_id"] == "job-sm9y-art-err")
        assert c_art["state"] == "failed"
        assert str(c_art["failure_reason"]).startswith("artifact_error:")
        art_logs = client.read_job_logs("job-sm9y-art-err").data
        assert "child-ok" in art_logs
        assert "[fast-worker]" in art_logs
        assert "artifact_error:RuntimeError:artifact upload rejected" in art_logs
    finally:
        agent.shutdown(grace_sec=0.5)


def test_agent_auto_discovers_and_evicts_registered_loopback_server_fs_dfwu(
    tmp_path: Path,
) -> None:
    """Verify WorkerAgent auto-discovers and evicts loopback servers without manual --evict-server (fs-dfwu)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    from fast_worker.eviction import SERVER_REGISTRY_SCHEMA

    lc_state = {"state": "READY", "evict_calls": 0}

    class _MockLifecycleHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/lifecycle":
                self._send(200, {"lifecycle": {"state": lc_state["state"], "active_requests": 0}})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path == "/v1/lifecycle/evict":
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length > 0:
                    _ = self.rfile.read(length)
                lc_state["evict_calls"] += 1
                was_ready = lc_state["state"] == "READY"
                lc_state["state"] = "UNLOADED"
                self._send(
                    200,
                    {"evicted": was_ready, "lifecycle": {"state": "UNLOADED", "active_requests": 0}},
                )
                return
            self._send(404, {"error": "not found"})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockLifecycleHandler)
    srv_port = int(httpd.server_address[1])
    srv_url = f"http://127.0.0.1:{srv_port}"
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    state_dir = tmp_path / "agent_state"
    servers_dir = state_dir / "servers"
    servers_dir.mkdir(parents=True)
    (servers_dir / f"{os.getpid()}_{srv_port}.json").write_text(
        json.dumps(
            {
                "schema": SERVER_REGISTRY_SCHEMA,
                "url": srv_url,
                "pid": os.getpid(),
                "port": srv_port,
                "lifecycle_evict": True,
            }
        ),
        encoding="utf-8",
    )

    client = FakeCoordinatorClient()
    queue_jobs: list[JobRecord] = [
        JobRecord(
            job_id="job-dfwu-strict",
            spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict"),
            state=JobState.QUEUED,
        )
    ]

    def _claim(node_id: str, lease_ttl_sec: float, telemetry: NodeTelemetry | None) -> ClaimResult:
        with client.lock:
            if queue_jobs:
                rec = queue_jobs.pop(0)
                rec.state = JobState.RUNNING
                rec.node_id = node_id
                rec.fencing_token += 1
                client.jobs[rec.job_id] = rec
                return ClaimResult(job=rec)
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim
    probe = FakeProbe()
    probe.update_sample(free_uma_gb=32.0, agx_device_util_pct=0.0)
    probe.set_processes([])
    mock_exec = MockExecutor()

    # Deliberately configure ZERO static evict_server_urls; eviction MUST come from auto-discovery!
    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m4-dfwu",
            state_dir=state_dir,
            legacy_gpu_lock_path=None,
            evict_server_urls=(),
            claim_poll_sec=0.02,
            burden_interval_sec=0.05,
            strict_quiesce_wait_sec=5.0,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
        evictor=IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.02),
    )
    agent.start()
    try:
        _wait_until(
            lambda: "job-dfwu-strict" in mock_exec.handles,
            timeout=5.0,
            message="strict bench job did not launch after auto-discovered eviction",
        )
        assert lc_state["state"] == "UNLOADED"
        assert lc_state["evict_calls"] >= 1
        mock_exec.handles["job-dfwu-strict"].finish()
        _wait_until(
            lambda: any(c["job_id"] == "job-dfwu-strict" for c in client.completions),
            timeout=5.0,
            message="strict bench job did not complete",
        )
        comp = next(c for c in client.completions if c["job_id"] == "job-dfwu-strict")
        assert comp["state"] == "succeeded"
        assert srv_url in (comp["receipt"].get("evicted_servers") or [])
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=0.5)
        httpd.shutdown()
        httpd.server_close()
        srv_thread.join(timeout=2.0)


def test_agent_live_status_scheduler_pause_and_timeout_receipt_fs_d9i1(tmp_path: Path) -> None:
    """End-to-end fake-clock test: live status identifies scheduler pause and timeout receipt splits exec vs paused time (fs-d9i1)."""
    from fast_worker.cli import (
        _format_pause_timeout_detail,
        _format_receipt_text,
        _format_status_text,
    )
    from fast_worker.executor import JobExecutor
    from fast_worker.models import JobReceipt, NodeCapabilities
    from fast_worker.protocol import ClusterStatus, JobHeartbeatPayload, LeaseHeartbeatResult
    from fast_worker.scheduler import estimate_queue_etas
    from fast_worker.store import StateStore

    class _FakeClock:
        def __init__(self, mono: float = 2000.0, wall: float = 1700010000.0) -> None:
            self._lock = threading.Lock()
            self._mono = mono
            self._wall = wall

        def monotonic(self) -> float:
            with self._lock:
                return self._mono

        def time(self) -> float:
            with self._lock:
                return self._wall

        def advance(self, seconds: float) -> None:
            with self._lock:
                self._mono += seconds
                self._wall += seconds

    clock = _FakeClock()
    store = StateStore(tmp_path / "state.db")
    try:
        node_id = "m4-d9i1"
        store.register_node(
            node_id,
            NodeCapabilities(os="darwin", arch="arm64", chip_family="M4 Pro", mem_gb=48.0, cpu_cores=14),
            now=clock.time(),
        )
        job_rec = store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                cmd=[sys.executable, "-c", "import sys, time; print('started', flush=True); time.sleep(60)"],
                cwd=str(tmp_path),
                pausable=True,
                timeout_sec=600.0,
                est_sec=120.0,
                label="gateway-cpu-paused-timeout",
            ),
            now=clock.time(),
        )

        class _StoreBridgeClient:
            def __init__(self) -> None:
                self.lock = threading.Lock()
                self.claimed_once = False

            def register_node(
                self,
                nid: str,
                caps: Any,
                *,
                config: Any = None,
                telemetry: Any = None,
            ) -> Any:
                return store.register_node(nid, caps, config=config, telemetry=telemetry, now=clock.time())

            def heartbeat_node(self, nid: str, telemetry: Any, **kw: Any) -> Any:
                return store.heartbeat_node(nid, telemetry, now=clock.time())

            def claim_job(
                self,
                nid: str,
                lease_ttl_sec: float = 30.0,
                telemetry: Any = None,
            ) -> ClaimResult:
                with self.lock:
                    if self.claimed_once:
                        return ClaimResult(job=None, retry_after_sec=0.05)
                    res = store.claim_next_job(
                        nid,
                        now=clock.time(),
                        lease_ttl_sec=lease_ttl_sec,
                        telemetry=telemetry,
                    )
                    if res.job is not None:
                        self.claimed_once = True
                    return res

            def heartbeat_job(
                self,
                job_id: str,
                nid: str,
                fencing_token: int,
                *,
                lease_ttl_sec: float = 30.0,
                last_output_at: float | None = None,
                last_log_line: str | None = None,
                phase: str | None = None,
                contended_midrun: bool | None = None,
                paused_since: float | None = None,
                paused_sec: float | None = None,
                paused_count: int | None = None,
            ) -> LeaseHeartbeatResult:
                # Exercise wire payload round-trip as well.
                wire = JobHeartbeatPayload.from_dict(
                    JobHeartbeatPayload(
                        node_id=nid,
                        fencing_token=fencing_token,
                        lease_ttl_sec=lease_ttl_sec,
                        last_output_at=last_output_at,
                        last_log_line=last_log_line,
                        phase=phase,
                        contended_midrun=contended_midrun,
                        paused_since=paused_since,
                        paused_sec=paused_sec,
                        paused_count=paused_count,
                    ).to_dict()
                )
                res = store.renew_lease(
                    job_id,
                    wire.node_id,
                    wire.fencing_token,
                    now=clock.time(),
                    lease_ttl_sec=wire.lease_ttl_sec,
                    last_output_at=wire.last_output_at,
                    last_log_line=wire.last_log_line,
                    phase=wire.phase,
                    contended_midrun=wire.contended_midrun,
                    paused_since=wire.paused_since,
                    paused_sec=wire.paused_sec,
                    paused_count=wire.paused_count,
                )
                return LeaseHeartbeatResult(
                    abort=bool(res["abort"]),
                    cancel_requested=bool(res["cancel_requested"]),
                    preempt_requested=bool(res.get("preempt_requested", False)),
                    preempted_by=res.get("preempted_by"),
                    lease_expires_at=res["lease_expires_at"],
                )

            def append_job_logs(self, job_id: str, nid: str, fencing_token: int, data: str, **kw: Any) -> dict[str, Any]:
                return {"bytes_written": len(data)}

            def complete_job(
                self,
                job_id: str,
                nid: str,
                fencing_token: int,
                *,
                state: JobState | str,
                exit_code: int | None = None,
                failure_reason: str | None = None,
                receipt: dict[str, Any] | None = None,
                artifact_ids: list[str] | None = None,
            ) -> JobRecord:
                return store.complete_job(
                    job_id,
                    nid,
                    fencing_token,
                    state=state,
                    exit_code=exit_code,
                    failure_reason=failure_reason,
                    receipt=receipt,
                    now=clock.time(),
                    artifact_ids=artifact_ids,
                )

            def get_job(self, job_id: str) -> JobRecord:
                return store.get_job(job_id)

        client = _StoreBridgeClient()
        probe = FakeProbe()
        probe.update_sample(free_uma_gb=32.0, agx_device_util_pct=0.0)
        probe.set_processes([])
        real_exec = JobExecutor(monotonic_fn=clock.monotonic, time_fn=clock.time)
        agent = WorkerAgent(
            client,  # type: ignore[arg-type]
            AgentConfig(
                node_id=node_id,
                state_dir=tmp_path / "agent-state",
                legacy_gpu_lock_path=None,
                claim_poll_sec=0.02,
                burden_interval_sec=0.1,
                lease_ttl_sec=3600.0,
            ),
            probe=probe,
            executor=real_exec,
        )
        agent.start()
        paused_handles: list[Any] = []
        try:
            _wait_until(
                lambda: (
                    job_rec.job_id in agent._active_jobs
                    and agent._active_jobs[job_rec.job_id].handle is not None
                    and agent._active_jobs[job_rec.job_id].phase == "running"
                ),
                timeout=5.0,
                message="pausable CPU job did not reach running phase",
            )

            # 1. Run 50s -> scheduler pause #1 (120s).
            clock.advance(50.0)
            remaining = agent._pause_eligible_cpu_jobs(paused_handles)
            assert remaining == []
            assert len(paused_handles) == 1

            # Immediately reflected in live store & CLI status as scheduler-paused (not running+idle).
            live_p1 = store.get_job(job_rec.job_id)
            assert live_p1.state == JobState.RUNNING
            assert live_p1.phase == "paused"
            assert live_p1.paused_count == 1
            assert live_p1.paused_since == pytest.approx(clock.time(), abs=0.1)

            clock.advance(120.0)
            nodes = store.list_nodes()
            queues = store.list_queues()
            queues_map = {q.name: q for q in queues}
            etas_p1 = estimate_queue_etas([live_p1], queues_map, nodes, clock.time())
            status_p1 = _format_status_text(
                ClusterStatus(
                    nodes=nodes,
                    queues=queues,
                    jobs=[live_p1],
                    etas=etas_p1,
                    server_time=clock.time(),
                )
            )
            assert "paused" in status_p1
            assert "scheduler-paused (2m)" in status_p1
            assert "idle=" not in status_p1

            # 2. Resume -> live status returns to running and records prior paused time without false overrun.
            agent._resume_handles(paused_handles)
            live_resumed = store.get_job(job_rec.job_id)
            assert live_resumed.phase == "running"
            assert live_resumed.paused_since is None
            assert live_resumed.paused_sec == pytest.approx(120.0, abs=0.1)
            assert live_resumed.paused_count == 1
            etas_resumed = estimate_queue_etas([live_resumed], queues_map, nodes, clock.time())
            assert etas_resumed[job_rec.job_id]["overrun_sec"] == 0.0
            status_resumed = _format_status_text(
                ClusterStatus(
                    nodes=nodes,
                    queues=queues,
                    jobs=[live_resumed],
                    etas=etas_resumed,
                    server_time=clock.time(),
                )
            )
            assert "paused=2m" in status_resumed
            assert "overrun" not in status_resumed

            # 3. Run 30s -> scheduler pause #2 -> advance 400s (wall=600s, paused=520s):
            #    worker deadline is frozen while paused, so job stays alive past 600s wall!
            clock.advance(30.0)
            agent._pause_eligible_cpu_jobs(paused_handles)
            live_p2 = store.get_job(job_rec.job_id)
            assert live_p2.phase == "paused"
            assert live_p2.paused_count == 2
            status_p2 = _format_status_text(
                ClusterStatus(
                    nodes=nodes,
                    queues=queues,
                    jobs=[live_p2],
                    etas=estimate_queue_etas([live_p2], queues_map, nodes, clock.time() + 40.0),
                    server_time=clock.time() + 40.0,
                )
            )
            assert "scheduler-paused (40s)" in status_p2
            assert "pauses=2" in status_p2

            clock.advance(400.0)
            time.sleep(0.08)
            still_alive = store.get_job(job_rec.job_id)
            assert still_alive.state == JobState.RUNNING
            assert still_alive.phase == "paused"

            # Advance past the cumulative pause safety cap (max(3600s, 4*600s) = 3600s -> +3080s)
            # so orphaned-pause safety timeout finalizes with timed_out_while_paused=True.
            clock.advance(3080.0)
            _wait_until(
                lambda: store.get_job(job_rec.job_id).state == JobState.TIMED_OUT,
                timeout=5.0,
                message="job did not finalize as timed_out after pause safety cap",
            )

            final = store.get_job(job_rec.job_id)
            assert final.state == JobState.TIMED_OUT
            assert final.failure_reason == "timed_out"
            assert final.phase is None
            assert final.paused_since is None
            assert final.receipt is not None

            rec = JobReceipt.from_dict(final.receipt)
            assert rec.duration_sec == pytest.approx(3680.0, abs=0.5)
            assert rec.paused_sec == pytest.approx(3600.0, abs=0.5)
            assert rec.exec_duration_sec == pytest.approx(80.0, abs=0.2)
            assert rec.paused_count == 2
            assert rec.timed_out_while_paused is True
            assert rec.extra["paused_sec"] == pytest.approx(3600.0, abs=0.5)
            assert rec.extra["exec_duration_sec"] == pytest.approx(80.0, abs=0.2)
            assert rec.extra["timed_out_while_paused"] is True

            receipt_txt = _format_receipt_text(final.receipt)
            assert "exec_duration_sec: 80.0" in receipt_txt
            assert "paused_sec: 3600.0" in receipt_txt
            assert "paused_count: 2" in receipt_txt
            assert "timed_out_while_paused: True" in receipt_txt

            detail = _format_pause_timeout_detail(final)
            assert detail is not None
            assert "exec=80.0s" in detail
            assert "scheduler_paused=3600.0s" in detail
            assert "2 pauses" in detail
            assert "timed out while paused" in detail
        finally:
            agent.shutdown(grace_sec=1.0)
    finally:
        store.close()


def test_agent_recovers_from_stalled_pre_exec_timeout_and_cancellation_fs_badk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WorkerAgent fails or cancels stalled pre-exec launches within deadline, reaps children, and runs the next CPU job (fs-badk)."""
    import fast_worker.executor as executor_mod
    from fast_worker.placement import CoreSetAllocator, HostPlacementCaps, LinuxAffinityPlacement

    available_cpus = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else [0]
    )
    pool_cpus = available_cpus[:1]
    alloc = CoreSetAllocator(pool_cpus)
    caps = HostPlacementCaps(
        system="Linux",
        cpu_cores=1,
        perf_cores=1,
        eff_cores=0,
        has_taskpolicy=False,
        has_caffeinate=False,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
    )
    real_executor = JobExecutor(
        placement_backend=LinuxAffinityPlacement(caps, allocator=alloc),
        default_launch_timeout_sec=0.35,
    )

    timeout_pid_file = tmp_path / "agent_timeout_pid.txt"
    cancel_pid_file = tmp_path / "agent_cancel_pid.txt"
    orig_script = executor_mod._POSIX_SPAWN_BOOTSTRAP_SCRIPT
    # Marker file selects whether a given launch should stall before setsid/exec.
    stall_mode: dict[str, Path | None] = {"pid_file": timeout_pid_file}
    orig_build = executor_mod._build_bootstrap_argv

    def _maybe_stalled_bootstrap(
        full_cmd: list[str],
        *,
        cwd: str | Path | None,
        affinity: list[int] | None,
        nice: int | None,
        keep_fds: tuple[int, ...] = (),
        script: str | None = None,
    ) -> list[str]:
        target_pid_file = stall_mode["pid_file"]
        if target_pid_file is not None and any("STALL_ME" in str(arg) for arg in full_cmd):
            stall_script = (
                "import os,pathlib,time\n"
                f"pathlib.Path({str(target_pid_file)!r}).write_text(str(os.getpid()))\n"
                "time.sleep(60)\n"
            )
            return orig_build(
                full_cmd,
                cwd=cwd,
                affinity=affinity,
                nice=nice,
                keep_fds=keep_fds,
                script=stall_script,
            )
        return orig_build(
            full_cmd,
            cwd=cwd,
            affinity=affinity,
            nice=nice,
            keep_fds=keep_fds,
            script=script or orig_script,
        )

    monkeypatch.setattr(executor_mod, "_build_bootstrap_argv", _maybe_stalled_bootstrap)

    def _cpu_job(jid: str, code: str) -> JobRecord:
        return JobRecord(
            job_id=jid,
            spec=JobSpec.from_profile(
                Profile.CPU,
                [sys.executable, "-c", code],
                cwd=str(tmp_path),
                cpu_cores=1,
            ),
            state=JobState.RUNNING,
            created_at=time.time(),
            enqueued_at=time.time(),
            fencing_token=1,
        )

    # Part A: Stalled pre-exec launch hits LaunchTimeoutError, reaps child, then next CPU job succeeds.
    queue_jobs: list[JobRecord] = [
        _cpu_job("badk-stall-timeout", "print('STALL_ME_TIMEOUT')"),
        _cpu_job("badk-next-after-timeout", "print('AFTER_TIMEOUT_OK')"),
    ]
    client = FakeCoordinatorClient()

    def _claim(_n: str, _ttl: float, _tel: Any) -> ClaimResult:
        if queue_jobs:
            return ClaimResult(job=queue_jobs.pop(0))
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim
    cancel_jid: dict[str, str | None] = {"target": None}

    def _hb_job(jid: str, _nid: str, _ft: int, _ttl: float) -> LeaseHeartbeatResult:
        return LeaseHeartbeatResult(
            abort=False,
            cancel_requested=(jid == cancel_jid["target"]),
        )

    client.heartbeat_job_handler = _hb_job

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "badk_agent",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.2,
            claim_poll_sec=0.02,
            lease_ttl_sec=2.0,
            lease_heartbeat_sec=0.03,
        ),
        probe=FakeProbe(),
        executor=real_executor,
    )
    agent.start()
    try:
        _wait_until(
            lambda: len(client.completions) >= 2,
            timeout=15.0,
            message="agent did not recover from stalled pre-exec launch timeout",
        )
        by_id = {c["job_id"]: c for c in client.completions}
        assert by_id["badk-stall-timeout"]["state"] == JobState.FAILED
        assert "LaunchTimeoutError" in str(by_id["badk-stall-timeout"]["failure_reason"])
        assert by_id["badk-next-after-timeout"]["state"] == JobState.SUCCEEDED
        assert timeout_pid_file.exists()
        stalled_timeout_pid = int(timeout_pid_file.read_text(encoding="utf-8").strip())
        with pytest.raises(ProcessLookupError):
            os.kill(stalled_timeout_pid, 0)
        assert all(v == 0 for v in alloc.in_use_counts().values())

        # Part B: Stalled pre-exec launch cancelled by coordinator heartbeat before timeout;
        # zero children survive cancellation and next CPU job succeeds.
        real_executor._default_launch_timeout_sec = 30.0  # noqa: SLF001
        stall_mode["pid_file"] = cancel_pid_file
        queue_jobs.append(_cpu_job("badk-stall-cancel", "print('STALL_ME_CANCEL')"))
        _wait_until(
            lambda: cancel_pid_file.exists() and cancel_pid_file.stat().st_size > 0,
            timeout=5.0,
            message="stalled cancel child did not write pid file",
        )
        stalled_cancel_pid = int(cancel_pid_file.read_text(encoding="utf-8").strip())
        cancel_jid["target"] = "badk-stall-cancel"
        queue_jobs.append(_cpu_job("badk-next-after-cancel", "print('AFTER_CANCEL_OK')"))

        _wait_until(
            lambda: len(client.completions) >= 4,
            timeout=15.0,
            message="agent did not cancel stalled pre-exec launch and run next CPU job",
        )
        by_id = {c["job_id"]: c for c in client.completions}
        assert by_id["badk-stall-cancel"]["state"] == JobState.CANCELLED
        assert by_id["badk-stall-cancel"]["failure_reason"] == "cancelled"
        assert by_id["badk-next-after-cancel"]["state"] == JobState.SUCCEEDED
        with pytest.raises(ProcessLookupError):
            os.kill(stalled_cancel_pid, 0)
        assert all(v == 0 for v in alloc.in_use_counts().values())
    finally:
        agent.shutdown(grace_sec=1.0)


def test_documented_non_pausable_cpu_job_waits_for_admission_and_never_suspends_fs_1qxd(
    tmp_path: Path,
) -> None:
    """fs-1qxd: documented non-pausable CPU invocation waits on strict reservation and is never SIGSTOP-paused."""
    from fast_worker import cli
    from fast_worker.store import StateStore

    parser = cli.build_parser()
    # 1. Verify both explicit --no-pausable and default --profile cpu keep pausable=False.
    args_explicit = parser.parse_args(
        ["run", "--profile", "cpu", "--no-pausable", "--cpu-cores", "4", "--", "echo", "ok"]
    )
    spec_explicit = cli._build_job_spec(args_explicit, ["echo", "ok"])
    assert spec_explicit.pausable is False
    assert spec_explicit.cpu_cores == 4

    args_default = parser.parse_args(
        ["run", "--profile", "cpu", "--cpu-cores", "4", "--", "echo", "ok"]
    )
    spec_default = cli._build_job_spec(args_default, ["echo", "ok"])
    assert spec_default.pausable is False
    assert spec_default.cpu_cores == 4

    # 2. Non-pausable CPU job waits for admission while strict reservation holds the node.
    store = StateStore(tmp_path / "fs_1qxd_non_pausable.sqlite3")
    try:
        t0 = 30000.0
        caps = NodeCapabilities(
            os="Darwin",
            arch="arm64",
            chip_family="M4 Pro",
            gpu_family="Apple9",
            mem_gb=48.0,
            cpu_cores=14,
            perf_cores=10,
            eff_cores=4,
            gpu_cores=20,
            ane_cores=16,
        )
        idle_tel = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=36.0,
            agx_util_pct=0.0,
            external_contenders=0,
            active_jobs=0,
            active_gpu_slots=0,
            idle_cpu_cores=14.0,
            sampled_at=t0,
        )
        busy_tel = NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=30.0,
            agx_util_pct=40.0,
            external_contenders=0,
            active_jobs=1,
            active_gpu_slots=1,
            idle_cpu_cores=12.0,
            sampled_at=t0 + 1.0,
        )
        store.register_node("m4-1qxd", caps, telemetry=idle_tel, now=t0)
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "prior.py"], est_sec=60.0),
            job_id="prior-gpu",
            now=t0,
        )
        c_prior = store.claim_next_job("m4-1qxd", now=t0 + 1.0, telemetry=idle_tel)
        assert c_prior.job is not None

        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "strict.py"], quiesce="strict", est_sec=60.0),
            job_id="strict-1",
            now=t0 + 2.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                [sys.executable, "-c", "import time; time.sleep(0.2); print('clean-check')"],
                cpu_cores=4,
                pausable=False,
                est_sec=30.0,
            ),
            job_id="cpu-non-pausable",
            now=t0 + 3.0,
        )
        drain_res = store.claim_next_job("m4-1qxd", now=t0 + 4.0, telemetry=busy_tel)
        assert drain_res.job is None
        assert drain_res.needs_strict_drain is True
        assert store.get_node("m4-1qxd").reserved_strict_job_id == "strict-1"

        # Non-pausable CPU job stays queued behind the strict reservation and strict job.
        store.complete_job(
            "prior-gpu",
            "m4-1qxd",
            c_prior.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=t0 + 5.0,
        )
        c_strict = store.claim_next_job("m4-1qxd", now=t0 + 6.0, telemetry=idle_tel)
        assert c_strict.job is not None and c_strict.job.job_id == "strict-1"
        assert store.get_job("cpu-non-pausable").state == JobState.QUEUED

        # Once strict job finishes, non-pausable CPU job admits and is NEVER suspended.
        store.complete_job(
            "strict-1",
            "m4-1qxd",
            c_strict.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=t0 + 10.0,
        )
        c_cpu = store.claim_next_job("m4-1qxd", now=t0 + 11.0, telemetry=idle_tel)
        assert c_cpu.job is not None and c_cpu.job.job_id == "cpu-non-pausable"

        # 3. Verify JobExecutor refuses pause() on non-pausable handle and completes with 0 pauses.
        executor = JobExecutor()
        handle = executor.launch(
            ExecutionSpec(
                job_id="cpu-non-pausable",
                cmd=[sys.executable, "-c", "import time; time.sleep(0.15); print('never-paused')"],
                cwd=str(tmp_path),
                pausable=False,
                log_path=str(tmp_path / "non_pausable.log"),
            )
        )
        try:
            with pytest.raises(RuntimeError, match="not pausable"):
                handle.pause()
            assert handle.is_paused is False
            assert handle.paused_count == 0
            assert handle.paused_sec == 0.0
            rec = handle.wait(timeout=10.0)
        finally:
            if handle.is_running:
                handle.cancel()
                handle.wait(timeout=5.0)
        assert rec.state == "succeeded"
        assert rec.paused_count == 0
        assert rec.paused_s == 0.0
        assert rec.paused_at_exit is False

        # Incoming strict bench while non-pausable CPU job is active triggers drain wait (does not run over it).
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "strict2.py"], quiesce="strict", est_sec=60.0),
            job_id="strict-2",
            now=t0 + 12.0,
        )
        cpu_busy_tel = NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=34.0,
            agx_util_pct=0.0,
            external_contenders=0,
            active_jobs=1,
            active_gpu_slots=0,
            active_cpu_cores=4,
            idle_cpu_cores=10.0,
            sampled_at=t0 + 12.0,
        )
        drain_after = store.claim_next_job("m4-1qxd", now=t0 + 13.0, telemetry=cpu_busy_tel)
        assert drain_after.job is None
        assert drain_after.needs_strict_drain is True
    finally:
        store.close()


def test_fs_hadt_legacy_queue_ticket_bridge_delegates_to_bopf_policy(tmp_path: Path) -> None:
    """fs-hadt: _sync_legacy_queue_ticket delegates to BoPFAgedSJFPolicy.score_job."""
    import json
    from types import SimpleNamespace

    from fast_worker import legacy_lock
    from fast_worker.models import QueueConfig
    from fast_worker.quiescence import BurdenAssessment, QuiescenceReport
    from fast_worker.scheduler import BoPFAgedSJFPolicy

    lock_path = tmp_path / "gpu.lock"
    lock_path.write_text("", encoding="utf-8")
    q_root = tmp_path / "legacy_queues"
    q_dir = legacy_lock.legacy_queue_dir_for_lock(lock_path, queue_root=q_root)
    q_dir.mkdir(parents=True)
    # Place an active legacy waiter ticket so has_legacy_queue_tickets returns True.
    (q_dir / "legacy_waiter_1.json").write_text(
        json.dumps(
            {
                "ticket_id": "legacy_waiter_1",
                "pid": os.getpid(),
                "state": "queued",
                "est_sec": 60.0,
                "enqueued_at": time.time(),
                "priority": 0,
            }
        ),
        encoding="utf-8",
    )

    state_holder: dict[str, Any] = {"status": None}

    class _StatusClient(FakeCoordinatorClient):
        def status(self, **_kw: Any) -> Any:
            return state_holder["status"]

    client = _StatusClient()
    probe = FakeProbe()
    agent = WorkerAgent(
        client,
        AgentConfig(
            node_id="m4-hadt",
            state_dir=tmp_path / "agent",
            legacy_gpu_lock_path=str(lock_path),
            legacy_queue_root=q_root,
        ),
        probe=probe,
        executor=MockExecutor(),
    )
    assessment = BurdenAssessment(
        burden_state="contended_external",
        allow_gpu=False,
        allow_cpu=True,
        allow_ane=True,
        allow_strict_bench=False,
        reasons=["external_flock_held"],
        telemetry=probe.sample_burden(),
        quiescence=QuiescenceReport(
            quiescent=False,
            contender_count=0,
            categories=[],
            contenders=[],
            agx_util_pct=0.0,
            external_flock_held=True,
            reason="external_flock_held",
        ),
    )
    snap = {
        "lock_path": str(lock_path),
        "self_holds_lock": False,
        "draining": False,
    }
    policy = BoPFAgedSJFPolicy()
    now_ts = time.time()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1, bopf_max_jumps=4, aging_half_life_sec=600.0)

    try:
        # Case A: explicit max_wait_sec=0.0 disables wait promotion (must NOT clobber to 1800.0).
        j_low_nowait = JobRecord(
            job_id="low-nowait",
            spec=JobSpec.from_profile(
                Profile.GPU,
                ["true"],
                est_sec=600.0,
                priority=1,
                max_jumps=4,
                max_wait_sec=0.0,
                label="low-nowait",
            ),
            state=JobState.QUEUED,
            enqueued_at=now_ts - 2400.0,
        )
        j_fresh_p0 = JobRecord(
            job_id="fresh-p0",
            spec=JobSpec.from_profile(
                Profile.GPU,
                ["true"],
                est_sec=30.0,
                priority=0,
                max_jumps=4,
                max_wait_sec=1800.0,
                label="fresh-p0",
            ),
            state=JobState.QUEUED,
            enqueued_at=now_ts - 1.0,
        )
        assert (
            policy.score_job(j_fresh_p0, q_gpu, now_ts).sort_key
            < policy.score_job(j_low_nowait, q_gpu, now_ts).sort_key
        )
        state_holder["status"] = SimpleNamespace(jobs=[j_low_nowait, j_fresh_p0], queues=[q_gpu])
        agent._sync_legacy_queue_ticket(assessment=assessment, snap=snap, external_flock=True)
        tpath = agent._legacy_ticket_bridge.active_path
        assert tpath is not None and tpath.exists()
        t_a = json.loads(tpath.read_text(encoding="utf-8"))
        assert t_a["label"] == "fast-worker:fresh-p0"
        assert t_a["priority"] == 0

        # Case B: jumps_suffered >= effective_max_jumps promotes long job ahead of short newcomer.
        j_jumped = JobRecord(
            job_id="jumped-4x",
            spec=JobSpec.from_profile(
                Profile.GPU,
                ["true"],
                est_sec=600.0,
                priority=1,
                max_jumps=4,
                max_wait_sec=1800.0,
                label="jumped-4x",
            ),
            state=JobState.QUEUED,
            enqueued_at=now_ts - 60.0,
            jumps_suffered=4,
        )
        j_short_new = JobRecord(
            job_id="short-new",
            spec=JobSpec.from_profile(
                Profile.GPU,
                ["true"],
                est_sec=5.0,
                priority=0,
                max_jumps=4,
                max_wait_sec=1800.0,
                label="short-new",
            ),
            state=JobState.QUEUED,
            enqueued_at=now_ts - 1.0,
        )
        sc_jumped = policy.score_job(j_jumped, q_gpu, now_ts)
        sc_short = policy.score_job(j_short_new, q_gpu, now_ts)
        assert sc_jumped.starvation_promoted is True
        assert sc_jumped.effective_priority == 0
        assert sc_jumped.sort_key < sc_short.sort_key
        state_holder["status"] = SimpleNamespace(jobs=[j_short_new, j_jumped], queues=[q_gpu])
        agent._sync_legacy_queue_ticket(assessment=assessment, snap=snap, external_flock=True)
        t_b = json.loads(tpath.read_text(encoding="utf-8"))
        assert t_b["label"] == "fast-worker:jumped-4x"
        assert t_b["priority"] == 0

        # Case C: queue.bopf_max_jumps == 0 enforces strict FIFO (older long beats younger short).
        q_fifo = QueueConfig(name="gpu", max_concurrent=1, bopf_max_jumps=0, aging_half_life_sec=600.0)
        j_old_long = JobRecord(
            job_id="old-long",
            spec=JobSpec.from_profile(Profile.GPU, ["true"], est_sec=900.0, priority=0, label="old-long"),
            state=JobState.QUEUED,
            enqueued_at=now_ts - 30.0,
        )
        state_holder["status"] = SimpleNamespace(jobs=[j_short_new, j_old_long], queues=[q_fifo])
        agent._sync_legacy_queue_ticket(assessment=assessment, snap=snap, external_flock=True)
        t_c = json.loads(tpath.read_text(encoding="utf-8"))
        assert t_c["label"] == "fast-worker:old-long"
    finally:
        agent._legacy_ticket_bridge.clear()


def test_agent_prespawn_timed_assessment_external_demotion_and_receipt_grade(
    tmp_path: Path,
) -> None:
    """WorkerAgent dynamic pre-spawn check for HEADROOM/PAIRED, automatic external-load
    soft demotion for untimed CPU jobs, and structured receipt timing_grade/paired_valid."""
    store = StateStore(tmp_path / "graduated_agent.db")
    released_reasons: list[str] = []

    class _StoreClient:
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            **kwargs: Any,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(
                job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec, **kwargs
            )
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            released_reasons.append(reason)
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    probe = FakeProbe()
    probe.update_sample(
        free_uma_gb=32.0,
        total_mem_gb=64.0,
        swap_used_mib=100.0,
        swap_total_mib=4096.0,
        swap_free_mib=3996.0,
        swap_delta_10s_mib=0.0,
        vm_pressure="normal",
        thermal_state="nominal",
        agx_device_util_pct=0.0,
        gpu_cltm_clamped_frac=0.0,
        cpu_util_pct=10.0,
    )
    mock_exec = MockExecutor()
    agent = WorkerAgent(
        _StoreClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="m4-grad",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.08,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )

    # 1. Verify _assess_prespawn_timed_blocker catches CLTM, AGX, swap_delta, and low CPU headroom.
    paired_rec = _make_job(
        "p-check", profile=Profile.BENCH, quiesce=QuiesceMode.PAIRED, cpu_cores=4
    )
    snap_idle = {"active_gpu": 0, "active_cpu_cores": 0}
    assert agent._assess_prespawn_timed_blocker(paired_rec, probe.sample_burden(), None, snap_idle) is None
    probe.update_sample(gpu_cltm_clamped_frac=0.55)
    assert (
        agent._assess_prespawn_timed_blocker(paired_rec, probe.sample_burden(), None, snap_idle)
        == "cltm_clamped(0.55>0.15)"
    )
    probe.update_sample(gpu_cltm_clamped_frac=0.0, swap_delta_10s_mib=8.0)
    assert (
        agent._assess_prespawn_timed_blocker(paired_rec, probe.sample_burden(), None, snap_idle)
        == "paired_swap_delta(8.0MiB)"
    )
    probe.update_sample(swap_delta_10s_mib=0.0, cpu_util_pct=90.0)  # 1.6 idle < 4 cores
    blk_cpu = agent._assess_prespawn_timed_blocker(paired_rec, probe.sample_burden(), None, snap_idle)
    assert blk_cpu is not None and blk_cpu.startswith("cpu_headroom(")

    # Restore clean probe before starting agent.
    probe.update_sample(
        gpu_cltm_clamped_frac=0.0,
        swap_delta_10s_mib=0.0,
        cpu_util_pct=10.0,
        agx_device_util_pct=0.0,
    )

    agent.start()
    try:
        _wait_until(lambda: store.get_node("m4-grad") is not None, timeout=3.0)

        # 2. Run a paired ABBA job with 1 steady external desktop contender -> executes & stamps
        #    receipt.extra['timing_grade'] == 'mild_noise' and paired_valid == True!
        probe.set_processes(
            [
                ProcessInfo(
                    pid=77777,
                    ppid=1,
                    pgid=77777,
                    cpu_pct=25.0,
                    rss_mib=256.0,
                    phys_footprint_mib=256.0,
                    command="Google Chrome Helper",
                )
            ]
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "abba_run.py"],
                quiesce="abba",
                cpu_cores=2,
                mem_gb=4.0,
            ),
            job_id="abba-job-1",
        )
        _wait_until(lambda: "abba-job-1" in mock_exec.handles, timeout=3.0)
        assert mock_exec.handles["abba-job-1"].spec.env.get("FAST_WORKER_QUIESCE_MODE") == "paired"
        time.sleep(0.12)
        mock_exec.handles["abba-job-1"].finish()
        _wait_until(
            lambda: store.get_job("abba-job-1").state == JobState.SUCCEEDED, timeout=3.0
        )
        rec = store.get_job("abba-job-1").receipt
        assert rec is not None
        assert rec["quiesce_mode"] == "paired"
        assert rec["valid_row61"] is False
        assert rec["extra"]["timing_grade"] == "mild_noise"
        assert rec["extra"]["paired_valid"] is True
        assert rec["extra"]["launch_assessment"]["suitable_for"]["paired"] is True

        # 3. Untimed demotable CPU job is automatically demoted under heavy external CPU load
        #    and re-promoted once external load clears!
        probe.set_processes([])
        probe.update_sample(cpu_util_pct=10.0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "build.py"], cpu_cores=2, mem_gb=2.0, demotable=True
            ),
            job_id="cpu-demote-ext",
        )
        _wait_until(lambda: "cpu-demote-ext" in mock_exec.handles, timeout=3.0)
        h_cpu = mock_exec.handles["cpu-demote-ext"]
        assert h_cpu.is_demoted is False

        # Spike external user/system CPU load (>80% CPU util + external contender) -> auto-demotes!
        probe.set_processes(
            [
                ProcessInfo(
                    pid=88888,
                    ppid=1,
                    pgid=88888,
                    cpu_pct=500.0,
                    rss_mib=512.0,
                    phys_footprint_mib=512.0,
                    command="python heavy_external.py",
                )
            ]
        )
        probe.update_sample(cpu_util_pct=92.0)
        _wait_until(lambda: h_cpu.is_demoted is True, timeout=3.0)

        # Clear external CPU load -> auto-promotes back!
        probe.set_processes([])
        probe.update_sample(cpu_util_pct=10.0)
        _wait_until(lambda: h_cpu.is_demoted is False, timeout=3.0)
        h_cpu.finish()
        _wait_until(
            lambda: store.get_job("cpu-demote-ext").state == JobState.SUCCEEDED, timeout=3.0
        )
        cpu_rec = store.get_job("cpu-demote-ext").receipt
        assert cpu_rec is not None
        assert cpu_rec["extra"]["timing_grade"] == "clean"
        assert cpu_rec["extra"]["launch_assessment"]["suitable_for"]["untimed"] is True

        # 4. Pre-spawn dynamic check: if CLTM spikes between claim and spawn for a HEADROOM job,
        #    agent settles briefly and cleanly releases (requeues with 0 attempt burn).
        orig_materialize = agent._materialize_workdir

        def _spike_cltm_on_materialize(job: JobRecord) -> tuple[Any, Path]:
            res = orig_materialize(job)
            if job.job_id == "headroom-prespawn-spike":
                probe.update_sample(gpu_cltm_clamped_frac=0.90, thermal_state="fair")
            return res

        agent._materialize_workdir = _spike_cltm_on_materialize  # type: ignore[method-assign]
        probe.update_sample(gpu_cltm_clamped_frac=0.0, thermal_state="nominal", cpu_util_pct=10.0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "bench_spike.py"], quiesce="headroom", cpu_cores=2
            ),
            job_id="headroom-prespawn-spike",
        )
        _wait_until(
            lambda: any(r.startswith("prespawn_cltm_clamped(") for r in released_reasons),
            timeout=3.0,
            message="expected headroom job to release cleanly on pre-spawn CLTM spike",
        )
        assert "headroom-prespawn-spike" not in mock_exec.handles
        assert store.get_job("headroom-prespawn-spike").state == JobState.QUEUED
        assert store.get_job("headroom-prespawn-spike").attempts == 0
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


def test_agent_cpu_headroom_agx_prespawn_and_midrun_surge_fs_srvz(tmp_path: Path) -> None:
    """fs-srvz: CPU headroom pre-spawn & admission reject 5%/18% external AGX, admit 4.9%
    even with an unrelated 1-core task, requeue cleanly on a pre-spawn surge, and stamp
    mid-run external AGX surges into the receipt."""
    store = StateStore(tmp_path / "srvz_agent.db")
    released_reasons: list[str] = []

    class _StoreClient:
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            **kwargs: Any,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(
                job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec, **kwargs
            )
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            released_reasons.append(reason)
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    probe = FakeProbe()
    probe.update_sample(
        free_uma_gb=32.0,
        total_mem_gb=64.0,
        swap_used_mib=100.0,
        swap_total_mib=4096.0,
        swap_free_mib=3996.0,
        swap_delta_10s_mib=0.0,
        vm_pressure="normal",
        thermal_state="nominal",
        agx_device_util_pct=4.9,
        gpu_cltm_clamped_frac=0.0,
        cpu_util_pct=10.0,
    )
    mock_exec = MockExecutor()
    agent = WorkerAgent(
        _StoreClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="m4-srvz",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.08,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )

    # 1. Direct _assess_prespawn_timed_blocker boundary checks for 4-thread CPU headroom.
    cpu_hr_rec = _make_job(
        "cpu-hr-check", profile=Profile.CPU, quiesce=QuiesceMode.HEADROOM, cpu_cores=4
    )
    snap_idle = {"active_gpu": 0, "active_cpu_cores": 0}
    snap_gpu_busy = {"active_gpu": 1, "active_cpu_cores": 1}

    probe.update_sample(agx_device_util_pct=4.9)
    assert agent._assess_prespawn_timed_blocker(cpu_hr_rec, probe.sample_burden(), None, snap_idle) is None
    probe.update_sample(agx_device_util_pct=5.0)
    assert (
        agent._assess_prespawn_timed_blocker(cpu_hr_rec, probe.sample_burden(), None, snap_idle)
        == "external_agx_busy(5.0%)"
    )
    probe.update_sample(agx_device_util_pct=18.0)
    assert (
        agent._assess_prespawn_timed_blocker(cpu_hr_rec, probe.sample_burden(), None, snap_idle)
        == "external_agx_busy(18.0%)"
    )
    assert (
        agent._assess_prespawn_timed_blocker(cpu_hr_rec, probe.sample_burden(), None, snap_gpu_busy)
        == "phasegate_headroom_during_gpu"
    )
    cpu_paired_rec = _make_job(
        "cpu-paired-check", profile=Profile.CPU, quiesce=QuiesceMode.PAIRED, cpu_cores=4
    )
    assert (
        agent._assess_prespawn_timed_blocker(
            cpu_paired_rec, probe.sample_burden(), None, snap_gpu_busy
        )
        == "phasegate_paired_during_gpu"
    )

    # 2. Live agent: at 18% external GPU, untimed 1-core CPU task runs while 4-thread CPU headroom
    #    stays queued; once GPU drops to 4.9% (with an unrelated 1-core external CPU task running),
    #    CPU headroom runs cleanly and gets suitable_for["headroom"] == True.
    probe.update_sample(agx_device_util_pct=18.0, cpu_util_pct=12.0)
    probe.set_processes(
        [
            ProcessInfo(
                pid=70001,
                ppid=1,
                pgid=70001,
                cpu_pct=100.0,
                rss_mib=128.0,
                phys_footprint_mib=128.0,
                command="python unrelated_1core.py",
            )
        ]
    )

    agent.start()
    try:
        _wait_until(lambda: store.get_node("m4-srvz") is not None, timeout=3.0)

        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "retrieval_hr.py"], quiesce="headroom", cpu_cores=4
            ),
            job_id="cpu-hr-clean",
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "untimed_1c.py"], cpu_cores=1),
            job_id="cpu-untimed-during-18",
        )
        _wait_until(lambda: "cpu-untimed-during-18" in mock_exec.handles, timeout=3.0)
        assert "cpu-hr-clean" not in mock_exec.handles
        assert store.get_job("cpu-hr-clean").state == JobState.QUEUED
        mock_exec.handles["cpu-untimed-during-18"].finish()
        _wait_until(
            lambda: store.get_job("cpu-untimed-during-18").state == JobState.SUCCEEDED,
            timeout=3.0,
        )

        # Boundary 5.0% still blocks CPU headroom.
        probe.update_sample(agx_device_util_pct=5.0)
        time.sleep(0.12)
        assert "cpu-hr-clean" not in mock_exec.handles
        assert store.get_job("cpu-hr-clean").state == JobState.QUEUED

        # Drop to 4.9% with unrelated 1-core external task still running -> admits & succeeds cleanly!
        probe.update_sample(agx_device_util_pct=4.9)
        _wait_until(lambda: "cpu-hr-clean" in mock_exec.handles, timeout=3.0)
        time.sleep(0.12)
        mock_exec.handles["cpu-hr-clean"].finish()
        _wait_until(
            lambda: store.get_job("cpu-hr-clean").state == JobState.SUCCEEDED,
            timeout=3.0,
        )
        clean_rec = store.get_job("cpu-hr-clean").receipt
        assert clean_rec is not None
        assert clean_rec["agx_util_start_pct"] == pytest.approx(4.9)
        assert clean_rec["quiescence_contenders_start"] == 1
        assert clean_rec["valid_row61"] is False
        assert "during_external_agx_ticks" not in clean_rec["extra"]
        clean_la = clean_rec["extra"]["launch_assessment"]
        assert clean_la["suitable_for"]["headroom"] is True
        assert not any(r.startswith("external_agx_start(") for r in clean_la["reasons"])
        assert not any(r.startswith("midrun_external_agx(") for r in clean_la["reasons"])

        # 3. Surge after admission BEFORE spawn (4.9% -> 18.0%): cleanly released with 0 attempts.
        probe.set_processes([])
        probe.update_sample(agx_device_util_pct=4.9, cpu_util_pct=10.0)
        orig_materialize = agent._materialize_workdir

        def _spike_agx_on_materialize(job: JobRecord) -> tuple[Any, Path]:
            res = orig_materialize(job)
            if job.job_id == "cpu-hr-prespawn-surge":
                probe.update_sample(agx_device_util_pct=18.0)
            return res

        agent._materialize_workdir = _spike_agx_on_materialize  # type: ignore[method-assign]
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "retrieval_prespawn.py"], quiesce="headroom", cpu_cores=4
            ),
            job_id="cpu-hr-prespawn-surge",
        )
        _wait_until(
            lambda: any(r.startswith("prespawn_external_agx_busy(") for r in released_reasons),
            timeout=3.0,
            message="expected CPU headroom job to release cleanly on pre-spawn AGX surge",
        )
        assert "cpu-hr-prespawn-surge" not in mock_exec.handles
        assert store.get_job("cpu-hr-prespawn-surge").state == JobState.QUEUED
        assert store.get_job("cpu-hr-prespawn-surge").attempts == 0
        store.cancel_job("cpu-hr-prespawn-surge")

        # 4. Surge after admission MID-RUN (admitted & spawned at 4.9%, then spikes to 18.0%):
        #    receipt preserves genuine mid-run contention evidence and marks headroom unsuitable.
        agent._materialize_workdir = orig_materialize  # type: ignore[method-assign]
        probe.update_sample(agx_device_util_pct=4.9, cpu_util_pct=10.0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "retrieval_midrun.py"], quiesce="headroom", cpu_cores=4
            ),
            job_id="cpu-hr-midrun-surge",
        )
        _wait_until(lambda: "cpu-hr-midrun-surge" in mock_exec.handles, timeout=3.0)

        # Trigger mid-run external GPU spike to 18.0% and wait until burden loop records it.
        probe.update_sample(agx_device_util_pct=18.0)
        _wait_until(
            lambda: (
                "cpu-hr-midrun-surge" in agent._active_jobs
                and agent._active_jobs["cpu-hr-midrun-surge"].during_external_agx_ticks >= 1
            ),
            timeout=3.0,
            message="expected burden loop to record mid-run external AGX spike",
        )
        mock_exec.handles["cpu-hr-midrun-surge"].finish()
        _wait_until(
            lambda: store.get_job("cpu-hr-midrun-surge").state == JobState.SUCCEEDED,
            timeout=3.0,
        )
        surge_rec = store.get_job("cpu-hr-midrun-surge").receipt
        assert surge_rec is not None
        assert surge_rec["agx_util_start_pct"] == pytest.approx(4.9)
        assert surge_rec["extra"]["during_external_agx_ticks"] >= 1
        assert "external_agx" in surge_rec["extra"]["midrun_contender_categories"]
        assert any(
            s.get("phase") == "during" and s.get("external_agx") is True
            for s in surge_rec["extra"].get("contender_samples", [])
        )
        assert surge_rec["extra"]["timing_grade"] == "contended"
        surge_la = surge_rec["extra"]["launch_assessment"]
        assert any(r.startswith("midrun_external_agx(") for r in surge_la["reasons"])
        assert not any(r.startswith("external_agx_start(") for r in surge_la["reasons"])
        assert surge_la["suitable_for"]["headroom"] is False
        assert surge_la["suitable_for"]["untimed"] is True
        assert surge_la["suitable_for"]["strict_row61"] is False
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


def test_agent_cpu_headroom_short_run_end_agx_and_strict_pause_no_livelock_fs_srvz(
    tmp_path: Path,
) -> None:
    """fs-srvz review regressions:
    1. Short CPU headroom run (0 during-ticks) spiking to 18% AGX before finish grades contended / headroom=False.
    2. Strict GPU job arriving during a pausable CPU headroom job pauses it and runs cleanly (no gpu_slot_resumed livelock),
       while a user-paused CPU headroom job still blocks GPU auto-resume.
    """
    store = StateStore(tmp_path / "srvz_review.db")
    released_reasons: list[str] = []

    class _StoreClient:
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            **kwargs: Any,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(
                job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec, **kwargs
            )
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            released_reasons.append(reason)
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    probe = FakeProbe()
    probe.update_sample(
        free_uma_gb=32.0,
        total_mem_gb=64.0,
        swap_used_mib=100.0,
        swap_total_mib=4096.0,
        swap_free_mib=3996.0,
        swap_delta_10s_mib=0.0,
        vm_pressure="normal",
        thermal_state="nominal",
        agx_device_util_pct=4.9,
        gpu_cltm_clamped_frac=0.0,
        cpu_util_pct=10.0,
    )
    mock_exec = MockExecutor()
    agent = WorkerAgent(
        _StoreClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="m4-srvz-rev",
            legacy_gpu_lock_path=None,
            burden_interval_sec=60.0,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.08,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )

    agent.start()
    try:
        _wait_until(lambda: store.get_node("m4-srvz-rev") is not None, timeout=3.0)

        # 1. Short CPU headroom run (0 during-ticks) that spikes to 18% external AGX before exit.
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "short_hr.py"], quiesce="headroom", cpu_cores=4
            ),
            job_id="cpu-hr-short-end-spike",
        )
        _wait_until(lambda: "cpu-hr-short-end-spike" in mock_exec.handles, timeout=3.0)
        probe.update_sample(agx_device_util_pct=18.0)
        mock_exec.handles["cpu-hr-short-end-spike"].finish()
        _wait_until(
            lambda: store.get_job("cpu-hr-short-end-spike").state == JobState.SUCCEEDED,
            timeout=3.0,
        )
        short_rec = store.get_job("cpu-hr-short-end-spike").receipt
        assert short_rec is not None
        assert short_rec["agx_util_start_pct"] == pytest.approx(4.9)
        assert short_rec["agx_util_end_pct"] == pytest.approx(18.0)
        assert short_rec["extra"].get("during_external_agx_ticks", 0) == 0
        assert short_rec["extra"].get("end_external_agx") is True
        assert any(
            s.get("phase") == "end" and s.get("external_agx") is True
            for s in short_rec["extra"].get("contender_samples", [])
        )
        short_la = short_rec["extra"]["launch_assessment"]
        assert short_rec["extra"]["timing_grade"] == "contended"
        assert short_la["suitable_for"]["headroom"] is False
        assert short_la["suitable_for"]["paired"] is False
        assert any(r.startswith("end_external_agx(") for r in short_la["reasons"])

        # 2. Pausable CPU headroom job + incoming strict GPU job must NOT livelock on gpu_slot_resumed.
        probe.update_sample(agx_device_util_pct=0.0, cpu_util_pct=10.0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["python", "pausable_hr.py"],
                quiesce="headroom",
                pausable=True,
                cpu_cores=4,
            ),
            job_id="cpu-hr-pausable",
        )
        _wait_until(lambda: "cpu-hr-pausable" in mock_exec.handles, timeout=3.0)

        # User-paused (not strict-paused) CPU headroom job still blocks other GPU launches/resumes.
        cpu_entry = agent._active_jobs["cpu-hr-pausable"]
        assert agent._pause_entry(cpu_entry, reason="user") is True
        with agent._state_lock:
            assert agent._has_other_active_gpu_job_locked("other-gpu-job") is True
        agent._resume_entry_if_eligible(cpu_entry, clear_user=True)
        _wait_until(
            lambda: mock_exec.handles["cpu-hr-pausable"].is_paused is False,
            timeout=3.0,
        )

        # Now submit a strict GPU benchmark: it should pause cpu-hr-pausable, spawn cleanly, and finish.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict_gpu.py"],
                quiesce="strict",
                cpu_cores=4,
                mem_gb=5.5,
            ),
            job_id="gpu-strict-over-pausable-hr",
        )
        _wait_until(
            lambda: "gpu-strict-over-pausable-hr" in mock_exec.handles,
            timeout=5.0,
            message="strict GPU job should spawn without gpu_slot_resumed livelock",
        )
        assert "gpu_slot_resumed" not in released_reasons
        assert mock_exec.handles["cpu-hr-pausable"].is_paused is True
        mock_exec.handles["gpu-strict-over-pausable-hr"].finish()
        _wait_until(
            lambda: store.get_job("gpu-strict-over-pausable-hr").state == JobState.SUCCEEDED,
            timeout=5.0,
        )
        _wait_until(
            lambda: mock_exec.handles["cpu-hr-pausable"].is_paused is False,
            timeout=5.0,
        )
        mock_exec.handles["cpu-hr-pausable"].finish()
        _wait_until(
            lambda: store.get_job("cpu-hr-pausable").state == JobState.SUCCEEDED,
            timeout=5.0,
        )
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


def test_agent_headroom_gpu_cooperative_cpu_pause_prespawn_and_receipt_fs_l46p(
    tmp_path: Path,
) -> None:
    """fs-l46p: end-to-end WorkerAgent verification for symmetric HEADROOM GPU admission:
    1. _assess_prespawn_timed_blocker catches unpaused managed CPU / MEM_HEAVY (-> BUSY_MANAGED)
       while ignoring paused CPU jobs and leaving CPU HEADROOM co-exec intact.
    2. Non-pausable CPU and MEM_HEAVY block incoming HEADROOM GPU bench until they finish.
    3. Active pausable=True CPU job (even 14/16 cores) cooperatively SIGSTOP-pauses, lets
       back-to-back HEADROOM GPU benches run cleanly, and auto-resumes via SIGCONT afterwards.
    4. User resume of a user-paused CPU job while HEADROOM GPU bench runs defers until bench exits.
    5. Unclaimed-waiter auto-resume with exponential backoff prevents indefinite pause hang.
    6. Untimed Profile.EXPRESS runs alongside pausable CPU without SIGSTOP-pausing it.
    7. Overlapping unpaused managed CPU during a HEADROOM GPU bench stamps managed_coexec_cpu_jobs
       and grades suitable_for['headroom'] = False / suitable_for['paired'] = False.
    8. Node drain auto-resumes preempt-paused CPU jobs cleanly.
    """
    from fast_worker.agent import _ActiveJob

    store = StateStore(tmp_path / "l46p_agent.db")
    released_reasons: list[str] = []
    block_claims_for_ids: set[str] = set()
    pause_events: list[str] = []

    class _StoreClient:
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def list_jobs(
            self,
            *,
            state: str | None = None,
            queue: str | None = None,
            node_id: str | None = None,
            group: str | None = None,
            tag: str | None = None,
            include_terminal: bool = True,
            limit: int = 100,
        ) -> list[JobRecord]:
            return store.list_jobs(
                state=state,
                queue=queue,
                node_id=node_id,
                group=group,
                tag=tag,
                include_terminal=include_terminal,
                limit=limit,
            )

        def list_queues(self) -> list[QueueConfig]:
            return store.list_queues()

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            if block_claims_for_ids:
                queued = store.list_jobs(state=str(JobState.QUEUED), include_terminal=False, limit=100)
                if any(q.job_id in block_claims_for_ids for q in queued):
                    return ClaimResult(job=None, retry_after_sec=0.02)
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            **kwargs: Any,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(
                job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec, **kwargs
            )
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            released_reasons.append(reason)
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    probe = FakeProbe()
    probe.update_sample(
        free_uma_gb=36.0,
        total_mem_gb=64.0,
        swap_used_mib=100.0,
        swap_total_mib=4096.0,
        swap_free_mib=3996.0,
        swap_delta_10s_mib=0.0,
        vm_pressure="normal",
        thermal_state="nominal",
        agx_device_util_pct=0.0,
        gpu_cltm_clamped_frac=0.0,
        cpu_util_pct=10.0,
    )

    class _TrackingExecutor(MockExecutor):
        def launch(self, spec: ExecutionSpec) -> MockHandle:
            h = super().launch(spec)
            orig_pause = h.pause

            def _tracked_pause() -> bool:
                ok = orig_pause()
                if ok:
                    pause_events.append(f"pause:{spec.job_id}")
                    if spec.job_id == "cpu-pausable-14c":
                        # Pausing the 14-core CPU worker immediately drops host CPU util.
                        probe.update_sample(cpu_util_pct=5.0)
                return ok

            h.pause = _tracked_pause  # type: ignore[method-assign]
            return h

    mock_exec = _TrackingExecutor()
    agent = WorkerAgent(
        _StoreClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="m4-l46p",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.08,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )

    # 1. Direct _assess_prespawn_timed_blocker checks.
    gpu_hr_rec = _make_job("gpu-hr-pre", profile=Profile.BENCH, quiesce=QuiesceMode.HEADROOM, cpu_cores=4)
    cpu_hr_rec = _make_job("cpu-hr-pre", profile=Profile.CPU, quiesce=QuiesceMode.HEADROOM, cpu_cores=4)
    clean_sample = probe.sample_burden()
    assert (
        agent._assess_prespawn_timed_blocker(
            gpu_hr_rec, clean_sample, None, {"active_gpu": 0, "active_cpu": 1, "active_mem": 0, "active_cpu_cores": 1}
        )
        == "phasegate_headroom_active_cpu"
    )
    assert (
        agent._assess_prespawn_timed_blocker(
            gpu_hr_rec, clean_sample, None, {"active_gpu": 0, "active_cpu": 1, "active_mem": 1, "active_cpu_cores": 4}
        )
        == "phasegate_headroom_active_mem_heavy"
    )
    assert (
        agent._assess_prespawn_timed_blocker(
            gpu_hr_rec, clean_sample, None, {"active_gpu": 0, "active_cpu": 0, "active_mem": 0, "active_cpu_cores": 0}
        )
        is None
    )
    # CPU HEADROOM still co-executes with an unrelated 1-core CPU task (fs-srvz).
    assert (
        agent._assess_prespawn_timed_blocker(
            cpu_hr_rec, clean_sample, None, {"active_gpu": 0, "active_cpu": 1, "active_mem": 0, "active_cpu_cores": 1}
        )
        is None
    )

    agent.start()
    try:
        _wait_until(lambda: store.get_node("m4-l46p") is not None, timeout=3.0)

        # 2. Non-pausable CPU blocks incoming HEADROOM GPU bench until CPU finishes.
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "cpu_np.py"], cpu_cores=2, pausable=False),
            job_id="cpu-nonpausable",
        )
        _wait_until(lambda: "cpu-nonpausable" in mock_exec.handles, timeout=3.0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench_after_np.py"], cpu_cores=4, mem_gb=5.5),
            job_id="bench-after-np",
        )
        time.sleep(0.15)
        assert "bench-after-np" not in mock_exec.handles
        assert store.get_job("bench-after-np").state == JobState.QUEUED
        assert mock_exec.handles["cpu-nonpausable"].is_paused is False

        mock_exec.handles["cpu-nonpausable"].finish()
        _wait_until(lambda: "bench-after-np" in mock_exec.handles, timeout=3.0)
        mock_exec.handles["bench-after-np"].finish()
        _wait_until(lambda: store.get_job("bench-after-np").state == JobState.SUCCEEDED, timeout=3.0)
        rec_np = store.get_job("bench-after-np").receipt
        assert rec_np is not None
        assert rec_np["extra"]["launch_assessment"]["suitable_for"]["headroom"] is True
        assert "managed_coexec_cpu_jobs" not in rec_np["extra"]

        # 3. MEM_HEAVY blocks incoming HEADROOM GPU bench until MEM_HEAVY finishes.
        store.submit_job(
            JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build"], cpu_cores=4, mem_gb=6.0),
            job_id="mem-heavy-active",
        )
        _wait_until(lambda: "mem-heavy-active" in mock_exec.handles, timeout=3.0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench_after_mem.py"], cpu_cores=4, mem_gb=5.5),
            job_id="bench-after-mem",
        )
        time.sleep(0.15)
        assert "bench-after-mem" not in mock_exec.handles
        assert store.get_job("bench-after-mem").state == JobState.QUEUED
        mock_exec.handles["mem-heavy-active"].finish()
        _wait_until(lambda: "bench-after-mem" in mock_exec.handles, timeout=3.0)
        mock_exec.handles["bench-after-mem"].finish()
        _wait_until(lambda: store.get_job("bench-after-mem").state == JobState.SUCCEEDED, timeout=3.0)

        # 4. Active pausable=True 14-core CPU job (saturating CPU util to 87.5% -> 2.0 idle cores)
        #    cooperatively SIGSTOP-pauses for back-to-back HEADROOM GPU benches and auto-resumes!
        probe.update_sample(cpu_util_pct=87.5)
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=14, mem_gb=2.0, pausable=True),
            job_id="cpu-pausable-14c",
        )
        _wait_until(lambda: "cpu-pausable-14c" in mock_exec.handles, timeout=3.0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "b1.py"], cpu_cores=4, mem_gb=5.5),
            job_id="bench-over-pausable-1",
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "b2.py"], cpu_cores=4, mem_gb=5.5),
            job_id="bench-over-pausable-2",
        )
        _wait_until(lambda: "bench-over-pausable-1" in mock_exec.handles, timeout=4.0)
        assert mock_exec.handles["cpu-pausable-14c"].is_paused is True
        assert store.get_job("cpu-pausable-14c").paused is True

        # Finish 1st bench -> 2nd bench claims cleanly while CPU stays paused.
        mock_exec.handles["bench-over-pausable-1"].finish()
        _wait_until(lambda: "bench-over-pausable-2" in mock_exec.handles, timeout=4.0)
        assert mock_exec.handles["cpu-pausable-14c"].is_paused is True

        # Finish 2nd bench -> CPU auto-resumes via SIGCONT cleanly!
        mock_exec.handles["bench-over-pausable-2"].finish()
        _wait_until(
            lambda: store.get_job("bench-over-pausable-2").state == JobState.SUCCEEDED,
            timeout=4.0,
        )
        _wait_until(lambda: mock_exec.handles["cpu-pausable-14c"].is_paused is False, timeout=4.0)
        rec_b1 = store.get_job("bench-over-pausable-1").receipt
        assert rec_b1 is not None
        assert rec_b1["extra"]["launch_assessment"]["suitable_for"]["headroom"] is True
        assert "managed_coexec_cpu_jobs" not in rec_b1["extra"]

        # 5. Untimed Profile.EXPRESS runs alongside pausable CPU WITHOUT SIGSTOP-pausing it.
        probe.update_sample(cpu_util_pct=10.0)
        pause_count_before_exp = len(pause_events)
        store.submit_job(
            JobSpec.from_profile(Profile.EXPRESS, ["python", "express.py"], cpu_cores=1, mem_gb=4.0),
            job_id="gpu-express-co",
        )
        _wait_until(lambda: "gpu-express-co" in mock_exec.handles, timeout=3.0)
        assert mock_exec.handles["cpu-pausable-14c"].is_paused is False
        assert len(pause_events) == pause_count_before_exp
        mock_exec.handles["gpu-express-co"].finish()
        _wait_until(lambda: store.get_job("gpu-express-co").state == JobState.SUCCEEDED, timeout=3.0)

        # 6. User-paused CPU job: if user resumes it WHILE a HEADROOM GPU bench is running,
        #    resume is deferred until the HEADROOM GPU bench finishes (no mid-run SIGCONT!).
        cpu_entry = agent._active_jobs["cpu-pausable-14c"]
        assert agent._pause_entry(cpu_entry, reason="user") is True
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "b_user_res.py"], cpu_cores=4, mem_gb=5.5),
            job_id="bench-while-user-paused",
        )
        _wait_until(lambda: "bench-while-user-paused" in mock_exec.handles, timeout=4.0)
        assert agent._resume_entry_if_eligible(cpu_entry, clear_user=True) is False
        assert mock_exec.handles["cpu-pausable-14c"].is_paused is True
        assert cpu_entry.resume_pending is True
        mock_exec.handles["bench-while-user-paused"].finish()
        _wait_until(
            lambda: store.get_job("bench-while-user-paused").state == JobState.SUCCEEDED,
            timeout=4.0,
        )
        _wait_until(lambda: mock_exec.handles["cpu-pausable-14c"].is_paused is False, timeout=4.0)

        # 7. Unclaimed-waiter anti-deadlock backoff: if waiter cannot be claimed after pause,
        #    CPU auto-resumes after 2 unclaimed polls with exponential backoff!
        block_claims_for_ids.add("bench-unclaimable")
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "unclaimable.py"], cpu_cores=4, mem_gb=5.5),
            job_id="bench-unclaimable",
        )
        _wait_until(lambda: cpu_entry.preempt_backoff_strikes >= 1, timeout=4.0)
        _wait_until(lambda: mock_exec.handles["cpu-pausable-14c"].is_paused is False, timeout=4.0)
        assert cpu_entry.preempt_cooldown_until > time.monotonic()
        block_claims_for_ids.clear()
        store.cancel_job("bench-unclaimable")

        # 8. Mid-run receipt audit: if an unpaused managed CPU job overlaps a running HEADROOM
        #    GPU bench, receipt stamps managed_coexec_cpu_jobs and marks headroom/paired False.
        mock_exec.handles["cpu-pausable-14c"].finish()
        _wait_until(lambda: store.get_job("cpu-pausable-14c").state == JobState.SUCCEEDED, timeout=3.0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "b_overlap.py"], cpu_cores=4, mem_gb=5.5),
            job_id="bench-overlap-audit",
        )
        _wait_until(lambda: "bench-overlap-audit" in mock_exec.handles, timeout=4.0)
        rogue_cpu_job = _make_job("rogue-cpu", profile=Profile.CPU, cpu_cores=2, pausable=False)
        rogue_handle = MockHandle(ExecutionSpec(job_id="rogue-cpu", cmd=["true"]), pgid=99991)
        rogue_mem_job = _make_job("rogue-mem", profile=Profile.MEM_HEAVY, cpu_cores=2, pausable=False)
        rogue_mem_handle = MockHandle(ExecutionSpec(job_id="rogue-mem", cmd=["true"]), pgid=99992)
        with agent._state_lock:
            agent._active_jobs["rogue-cpu"] = _ActiveJob(
                job=rogue_cpu_job,
                fencing_token=1,
                handle=rogue_handle,  # type: ignore[arg-type]
                phase="running",
            )
            agent._active_jobs["rogue-mem"] = _ActiveJob(
                job=rogue_mem_job,
                fencing_token=1,
                handle=rogue_mem_handle,  # type: ignore[arg-type]
                phase="running",
            )
        _wait_until(
            lambda: (
                agent._active_jobs["bench-overlap-audit"].managed_coexec_cpu_jobs >= 1
                and agent._active_jobs["bench-overlap-audit"].managed_coexec_mem_jobs >= 1
            ),
            timeout=3.0,
        )
        with agent._state_lock:
            agent._active_jobs.pop("rogue-cpu", None)
            agent._active_jobs.pop("rogue-mem", None)
        mock_exec.handles["bench-overlap-audit"].finish()
        _wait_until(lambda: store.get_job("bench-overlap-audit").state == JobState.SUCCEEDED, timeout=4.0)
        rec_ov = store.get_job("bench-overlap-audit").receipt
        assert rec_ov is not None
        assert rec_ov["extra"]["managed_coexec_cpu_jobs"] == 1
        assert rec_ov["extra"]["managed_coexec_mem_jobs"] == 1
        assert rec_ov["extra"]["timing_grade"] == "contended"
        la_ov = rec_ov["extra"]["launch_assessment"]
        assert la_ov["suitable_for"]["headroom"] is False
        assert la_ov["suitable_for"]["paired"] is False
        assert "managed_cpu_coexec(1)" in la_ov["reasons"]
        assert "managed_mem_coexec(1)" in la_ov["reasons"]

        # 9. Pre-spawn release backoff-resume (review #3): 2 consecutive pre-spawn CLTM spikes
        #    must escalate preempt_backoff_strikes 1 -> 2 (backoff 2.0s -> 4.0s, not flat 2.0s),
        #    and reset back to 0 once a HEADROOM GPU bench actually enters phase == "running".
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, pausable=True),
            job_id="cpu-prespawn-backoff",
        )
        _wait_until(lambda: "cpu-prespawn-backoff" in mock_exec.handles, timeout=3.0)
        pb_entry = agent._active_jobs["cpu-prespawn-backoff"]
        orig_sample = probe.sample_burden
        spike_armed = [True]

        def _spike_on_claim_prespawn() -> HostBurdenSample:
            s = orig_sample()
            if spike_armed[0] and "bench-prespawn-fail" in agent._active_jobs:
                return replace(s, gpu_cltm_clamped_frac=0.40)
            return s

        probe.sample_burden = _spike_on_claim_prespawn  # type: ignore[method-assign]
        try:
            store.submit_job(
                JobSpec.from_profile(Profile.BENCH, ["python", "b_pre_fail.py"], cpu_cores=4, mem_gb=5.5),
                job_id="bench-prespawn-fail",
            )
            _wait_until(
                lambda: sum(1 for r in released_reasons if r.startswith("prespawn_cltm_clamped(")) >= 1,
                timeout=4.0,
            )
            _wait_until(
                lambda: mock_exec.handles["cpu-prespawn-backoff"].is_paused is False,
                timeout=4.0,
            )
            assert pb_entry.preempt_backoff_strikes == 1
            assert pb_entry.preempt_cooldown_until > time.monotonic()

            # Expire cooldown artificially so 2nd pre-spawn failure runs immediately and escalates strikes -> 2.
            with agent._state_lock:
                pb_entry.preempt_cooldown_until = 0.0
                agent._state_cv.notify_all()
            _wait_until(
                lambda: sum(1 for r in released_reasons if r.startswith("prespawn_cltm_clamped(")) >= 2,
                timeout=4.0,
            )
            _wait_until(
                lambda: mock_exec.handles["cpu-prespawn-backoff"].is_paused is False,
                timeout=4.0,
            )
            t_after_2nd = time.monotonic()
            assert pb_entry.preempt_backoff_strikes == 2
            assert pb_entry.preempt_cooldown_until - t_after_2nd >= 3.0
            assert "bench-prespawn-fail" not in mock_exec.handles
            assert store.get_job("bench-prespawn-fail").attempts == 0

            # Disarm CLTM spike & expire cooldown -> bench passes pre-spawn, reaches phase="running",
            # and clears preempt_backoff_strikes back to 0!
            spike_armed[0] = False
            with agent._state_lock:
                pb_entry.preempt_cooldown_until = 0.0
                agent._state_cv.notify_all()
            _wait_until(lambda: "bench-prespawn-fail" in mock_exec.handles, timeout=4.0)
            _wait_until(lambda: pb_entry.preempt_backoff_strikes == 0, timeout=3.0)
            mock_exec.handles["bench-prespawn-fail"].finish()
            _wait_until(
                lambda: store.get_job("bench-prespawn-fail").state == JobState.SUCCEEDED,
                timeout=4.0,
            )
            _wait_until(
                lambda: mock_exec.handles["cpu-prespawn-backoff"].is_paused is False,
                timeout=4.0,
            )
        finally:
            spike_armed[0] = False
            probe.sample_burden = orig_sample  # type: ignore[method-assign]
            if store.get_job("bench-prespawn-fail").state not in (
                JobState.SUCCEEDED,
                JobState.CANCELLED,
            ):
                store.cancel_job("bench-prespawn-fail")
            mock_exec.handles["cpu-prespawn-backoff"].finish()
            _wait_until(
                lambda: store.get_job("cpu-prespawn-backoff").state == JobState.SUCCEEDED,
                timeout=3.0,
            )

        # 10. Node drain auto-resumes preempt-paused CPU jobs so drain never hangs.
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, pausable=True),
            job_id="cpu-drain-resume",
        )
        _wait_until(lambda: "cpu-drain-resume" in mock_exec.handles, timeout=3.0)
        drain_entry = agent._active_jobs["cpu-drain-resume"]
        assert agent._pause_entry(drain_entry, reason="preempt") is True
        assert mock_exec.handles["cpu-drain-resume"].is_paused is True
        store.update_node_config("m4-l46p", {"drain": True})
        _wait_until(lambda: mock_exec.handles["cpu-drain-resume"].is_paused is False, timeout=4.0)
        mock_exec.handles["cpu-drain-resume"].finish()
        _wait_until(lambda: store.get_job("cpu-drain-resume").state == JobState.SUCCEEDED, timeout=3.0)
    finally:
        block_claims_for_ids.clear()
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


def test_agent_headroom_cpu_pause_review_regressions_fs_l46p(tmp_path: Path) -> None:
    """fs-l46p review regressions (#2, #4, #5, #6):
    1. (#2) P0-1 natural-drain fallback in _execute_strict_reservation clears preempt_paused
       so a preempt_paused + strict_paused CPU job resumes & drains instead of deadlocking,
       and immediately aborts if a handle stays frozen (e.g. user_paused).
    2. (#4) _sync_headroom_cpu_pause skips Step B when paused_any=True on the same tick,
       and Step B mixed-priority resume is all-or-nothing with zero spurious backoff strikes.
    3. (#5) Post-SIGSTOP baseline + settle window clears 10 ms kernel CPU tick floor so a
       100 Hz tick probe refreshes idle_cpu_cores before the first claim_job call.
    4. (#6) _resume_entry_if_eligible defers CPU/MEM resume while _gpu_claim_in_flight=True
       and drains resume_pending once the claim finishes without launching a HEADROOM GPU job.
    """
    from fast_worker.agent import _ActiveJob

    store = StateStore(tmp_path / "l46p_rev.db")
    p01_forced_drain_remaining = [0]
    claim_idle_cores_seen: list[float | None] = []

    class _RevClient:
        def register_node(self, node_id: str, caps: Any, *, config: Any = None, telemetry: NodeTelemetry | None = None) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def list_jobs(self, **kwargs: Any) -> list[JobRecord]:
            return store.list_jobs(**kwargs)

        def list_queues(self) -> list[QueueConfig]:
            return store.list_queues()

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            claim_idle_cores_seen.append(telemetry.idle_cpu_cores if telemetry is not None else None)
            if p01_forced_drain_remaining[0] > 0:
                p01_forced_drain_remaining[0] -= 1
                return ClaimResult(job=None, needs_strict_drain=True, reserved_job_id="strict-p01", retry_after_sec=0.02)
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(self, job_id: str, node_id: str, fencing_token: int, *, lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC, **kwargs: Any) -> LeaseHeartbeatResult:
            return LeaseHeartbeatResult.from_dict(
                store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec, **kwargs)
            )

        def release_job(self, job_id: str, node_id: str, fencing_token: int, *, reason: str = "released") -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(self, job_id: str, node_id: str, fencing_token: int, *, state: str, exit_code: int | None = None, failure_reason: str | None = None, receipt: dict[str, Any] | JobReceipt | None = None, artifact_ids: list[str] | None = None) -> JobRecord:
            return store.complete_job(
                job_id, node_id, fencing_token, state=state, exit_code=exit_code,
                failure_reason=failure_reason, receipt=receipt, artifact_ids=artifact_ids,
            )

    probe = FakeProbe()
    probe.update_sample(
        free_uma_gb=36.0,
        total_mem_gb=64.0,
        swap_used_mib=100.0,
        swap_total_mib=4096.0,
        swap_free_mib=3996.0,
        swap_delta_10s_mib=0.0,
        vm_pressure="normal",
        thermal_state="nominal",
        agx_device_util_pct=0.0,
        gpu_cltm_clamped_frac=0.0,
        cpu_util_pct=10.0,
    )
    mock_exec = MockExecutor()
    agent = WorkerAgent(
        _RevClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="m4-l46p-rev",
            legacy_gpu_lock_path=None,
            burden_interval_sec=60.0,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=0.1,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    store.register_node("m4-l46p-rev", agent._caps, config=agent._node_config, telemetry=NodeTelemetry(free_uma_gb=36.0, idle_cpu_cores=14.0))

    try:
        # 1a (#2): P0-1 natural-drain fallback clears preempt_paused so preempt+strict CPU resumes & exits!
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, pausable=True),
            job_id="cpu-p01",
        )
        c_claim = store.claim_next_job("m4-l46p-rev")
        assert c_claim.job is not None
        h_p01 = mock_exec.launch(ExecutionSpec(job_id="cpu-p01", cmd=["pytest"], pausable=True))
        e_p01 = _ActiveJob(job=c_claim.job, fencing_token=c_claim.job.fencing_token, handle=h_p01, phase="running")  # type: ignore[arg-type]
        with agent._state_lock:
            agent._active_jobs["cpu-p01"] = e_p01
        assert agent._pause_entry(e_p01, reason="preempt") is True
        assert e_p01.preempt_paused is True and h_p01.is_paused is True

        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "strict.py"], quiesce="strict", cpu_cores=4, mem_gb=5.5),
            job_id="strict-p01",
        )
        p01_forced_drain_remaining[0] = 1
        resumed_event = threading.Event()
        orig_resume = h_p01.resume

        def _finish_once_resumed() -> bool:
            ok = orig_resume()
            if ok:
                resumed_event.set()
                # Simulate natural exit right after P0-1 resumes the CPU job.
                h_p01.finish()
                with agent._state_lock:
                    agent._active_jobs.pop("cpu-p01", None)
                    agent._state_cv.notify_all()
                store.complete_job("cpu-p01", "m4-l46p-rev", e_p01.fencing_token, JobState.SUCCEEDED, exit_code=0)
            return ok

        h_p01.resume = _finish_once_resumed  # type: ignore[method-assign]
        t_start = time.monotonic()
        agent._execute_strict_reservation("strict-p01")
        elapsed = time.monotonic() - t_start
        assert resumed_event.is_set(), "P0-1 fallback must clear preempt_paused and resume cpu-p01"
        assert elapsed < 3.0, f"P0-1 fallback deadlocked ({elapsed:.2f}s)"
        _wait_until(lambda: "strict-p01" in mock_exec.handles, timeout=3.0)
        mock_exec.handles["strict-p01"].finish()
        _wait_until(lambda: store.get_job("strict-p01").state == JobState.SUCCEEDED, timeout=3.0)

        # 1b (#2): P0-1 natural-drain fallback aborts promptly if handle remains frozen (user_paused).
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, pausable=True),
            job_id="cpu-p01-user",
        )
        cu_claim = store.claim_next_job(
            "m4-l46p-rev",
            telemetry=NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=36.0,
                idle_cpu_cores=14.0,
            ),
        )
        assert cu_claim.job is not None
        h_u = mock_exec.launch(ExecutionSpec(job_id="cpu-p01-user", cmd=["pytest"], pausable=True))
        e_u = _ActiveJob(job=cu_claim.job, fencing_token=cu_claim.job.fencing_token, handle=h_u, phase="running")  # type: ignore[arg-type]
        with agent._state_lock:
            agent._active_jobs["cpu-p01-user"] = e_u
        assert agent._pause_entry(e_u, reason="user") is True
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "strict2.py"], quiesce="strict", cpu_cores=4, mem_gb=5.5),
            job_id="strict-p01-u",
        )
        p01_forced_drain_remaining[0] = 1
        t_u0 = time.monotonic()
        agent._execute_strict_reservation("strict-p01-u")
        assert (time.monotonic() - t_u0) < 1.5, "P0-1 must abort instead of waiting on a user-paused handle"
        assert h_u.is_paused is True and e_u.user_paused is True
        with agent._state_lock:
            agent._active_jobs.pop("cpu-p01-user", None)
        h_u.finish()
        store.cancel_job("strict-p01-u")
        store.complete_job("cpu-p01-user", "m4-l46p-rev", e_u.fencing_token, JobState.SUCCEEDED, exit_code=0)

        # 2a (#4): _sync_headroom_cpu_pause skips Step B when paused_any=True on the same tick.
        idle_tel_reg = NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0, idle_cpu_cores=14.0)
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, pausable=True, priority=0),
            job_id="cpu-sib-paused",
        )
        j_paused_sib = store.claim_next_job("m4-l46p-rev", telemetry=idle_tel_reg).job
        assert j_paused_sib is not None
        h_paused_sib = mock_exec.launch(ExecutionSpec(job_id="cpu-sib-paused", cmd=["pytest"], pausable=True))
        e_paused_sib = _ActiveJob(job=j_paused_sib, fencing_token=j_paused_sib.fencing_token, handle=h_paused_sib, phase="running")  # type: ignore[arg-type]
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=12, pausable=True, priority=0),
            job_id="cpu-sib-run",
        )
        j_running_sib = store.claim_next_job("m4-l46p-rev", telemetry=idle_tel_reg).job
        assert j_running_sib is not None
        h_running_sib = mock_exec.launch(ExecutionSpec(job_id="cpu-sib-run", cmd=["pytest"], pausable=True))
        e_running_sib = _ActiveJob(job=j_running_sib, fencing_token=j_running_sib.fencing_token, handle=h_running_sib, phase="running")  # type: ignore[arg-type]
        with agent._state_lock:
            agent._active_jobs["cpu-sib-paused"] = e_paused_sib
            agent._active_jobs["cpu-sib-run"] = e_running_sib
        assert agent._pause_entry(e_paused_sib, reason="preempt") is True
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "hr_sib.py"], cpu_cores=4, mem_gb=5.5, priority=0),
            job_id="bench-hr-sib",
        )
        # Pre-Step-A stale telemetry has idle_cpu_cores=2.0 (< 4) due to cpu-sib-run; Step A pauses cpu-sib-run,
        # and Step B MUST NOT run on stale idle_cpu_cores=2.0 and resume cpu-sib-paused!
        stale_tel = NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            idle_cpu_cores=2.0,
            active_cpu_cores=12,
            active_jobs=1,
            free_uma_gb=36.0,
            swap_total_mib=4096.0,
            swap_free_mib=3996.0,
            thermal_state="nominal",
            vm_pressure="normal",
        )
        assert agent._sync_headroom_cpu_pause(telemetry=stale_tel) is True
        assert h_running_sib.is_paused is True
        assert h_paused_sib.is_paused is True, "Step B must not resume cpu-sib-paused on stale pre-Step-A telemetry"

        # 2b (#4): Mixed-priority Step B resumes ALL paused CPU siblings together with ZERO spurious strikes.
        with agent._state_lock:
            e_paused_sib.job = replace(e_paused_sib.job, spec=replace(e_paused_sib.job.spec, priority=-5))
            e_paused_sib.preempt_backoff_strikes = 0
            e_running_sib.preempt_backoff_strikes = 0
        fresh_tel = replace(stale_tel, burden_state=BurdenState.IDLE, idle_cpu_cores=14.0, active_cpu_cores=0, active_jobs=0)
        assert agent._sync_headroom_cpu_pause(telemetry=fresh_tel) is False
        assert h_paused_sib.is_paused is False and h_running_sib.is_paused is False
        assert e_paused_sib.preempt_backoff_strikes == 0 and e_running_sib.preempt_backoff_strikes == 0
        with agent._state_lock:
            agent._active_jobs.pop("cpu-sib-paused", None)
            agent._active_jobs.pop("cpu-sib-run", None)
        h_paused_sib.finish()
        h_running_sib.finish()
        store.complete_job("cpu-sib-paused", "m4-l46p-rev", e_paused_sib.fencing_token, JobState.SUCCEEDED, exit_code=0)
        store.complete_job("cpu-sib-run", "m4-l46p-rev", e_running_sib.fencing_token, JobState.SUCCEEDED, exit_code=0)
        store.cancel_job("bench-hr-sib")

        # 3 (#6): _gpu_claim_in_flight defers CPU (and defensively any paused MEM_HEAVY) resume cleanly via resume_pending.
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, pausable=True),
            job_id="cpu-toctou",
        )
        j_toctou_cpu = store.claim_next_job("m4-l46p-rev", telemetry=idle_tel_reg).job
        assert j_toctou_cpu is not None
        h_toctou_cpu = mock_exec.launch(ExecutionSpec(job_id="cpu-toctou", cmd=["pytest"], pausable=True))
        e_toctou_cpu = _ActiveJob(job=j_toctou_cpu, fencing_token=j_toctou_cpu.fencing_token, handle=h_toctou_cpu, phase="running")  # type: ignore[arg-type]
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["lake"], cpu_cores=2, pausable=True),
            job_id="mem-toctou",
        )
        j_toctou_mem_raw = store.claim_next_job("m4-l46p-rev", telemetry=idle_tel_reg).job
        assert j_toctou_mem_raw is not None
        j_toctou_mem = replace(
            j_toctou_mem_raw,
            spec=replace(j_toctou_mem_raw.spec, workload_class=WorkloadClass.MEM_HEAVY),
        )
        h_toctou_mem = mock_exec.launch(ExecutionSpec(job_id="mem-toctou", cmd=["lake"], pausable=True))
        e_toctou_mem = _ActiveJob(job=j_toctou_mem, fencing_token=j_toctou_mem_raw.fencing_token, handle=h_toctou_mem, phase="running")  # type: ignore[arg-type]
        with agent._state_lock:
            agent._active_jobs["cpu-toctou"] = e_toctou_cpu
            agent._active_jobs["mem-toctou"] = e_toctou_mem
        assert agent._pause_entry(e_toctou_cpu, reason="user") is True
        assert agent._pause_entry(e_toctou_mem, reason="user") is True
        with agent._state_lock:
            agent._gpu_claim_in_flight = True
        assert agent._resume_entry_if_eligible(e_toctou_cpu, clear_user=True) is False
        assert agent._resume_entry_if_eligible(e_toctou_mem, clear_user=True) is False
        assert e_toctou_cpu.resume_pending is True and h_toctou_cpu.is_paused is True
        assert e_toctou_mem.resume_pending is True and h_toctou_mem.is_paused is True
        with agent._state_lock:
            agent._gpu_claim_in_flight = False
        agent._resume_preempt_paused_cpu_jobs(clear_preempt=False)
        assert h_toctou_cpu.is_paused is False and e_toctou_cpu.resume_pending is False
        assert h_toctou_mem.is_paused is False and e_toctou_mem.resume_pending is False
        with agent._state_lock:
            agent._active_jobs.pop("cpu-toctou", None)
            agent._active_jobs.pop("mem-toctou", None)
        h_toctou_cpu.finish()
        h_toctou_mem.finish()
        store.complete_job("cpu-toctou", "m4-l46p-rev", e_toctou_cpu.fencing_token, JobState.SUCCEEDED, exit_code=0)
        store.complete_job("mem-toctou", "m4-l46p-rev", e_toctou_mem.fencing_token, JobState.SUCCEEDED, exit_code=0)

        # 4 (#5): Post-SIGSTOP 10 ms kernel CPU tick floor test — 100 Hz tick probe only drops
        #    cpu_util_pct from stale 87.5% to 5.0% once a baseline sample AND >= 20 ms elapse after SIGSTOP!
        pause_mono = [0.0]
        baseline_after_pause_mono = [0.0]
        orig_sample_fn = probe.sample_burden

        def _tick_floor_sample() -> HostBurdenSample:
            s = orig_sample_fn()
            now_m = time.monotonic()
            if pause_mono[0] <= 0.0:
                return replace(s, cpu_util_pct=87.5)
            if baseline_after_pause_mono[0] <= 0.0:
                baseline_after_pause_mono[0] = now_m
                return replace(s, cpu_util_pct=87.5)  # 1st post-SIGSTOP sample still spans pre-SIGSTOP ticks!
            if (now_m - baseline_after_pause_mono[0]) < 0.02:
                return replace(s, cpu_util_pct=87.5)  # < 20 ms: d_total == 0 reuses stale _last_cpu_util_pct
            return replace(s, cpu_util_pct=5.0)

        probe.sample_burden = _tick_floor_sample  # type: ignore[method-assign]
        orig_launch = mock_exec.launch

        def _track_pause_launch(spec: ExecutionSpec) -> MockHandle:
            h = orig_launch(spec)
            if spec.job_id == "cpu-tick-floor":
                orig_p = h.pause

                def _p() -> bool:
                    ok = orig_p()
                    if ok:
                        pause_mono[0] = time.monotonic()
                    return ok

                h.pause = _p  # type: ignore[method-assign]
            return h

        mock_exec.launch = _track_pause_launch  # type: ignore[method-assign]
        claim_idle_cores_seen.clear()
        agent.start()
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=14, mem_gb=2.0, pausable=True),
            job_id="cpu-tick-floor",
        )
        _wait_until(lambda: "cpu-tick-floor" in mock_exec.handles, timeout=3.0)
        claim_idle_cores_seen.clear()
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "b_tick.py"], cpu_cores=4, mem_gb=5.5),
            job_id="bench-tick-floor",
        )
        _wait_until(lambda: "bench-tick-floor" in mock_exec.handles, timeout=4.0)
        assert any(ic is not None and ic >= 14.0 for ic in claim_idle_cores_seen)
        assert mock_exec.handles["cpu-tick-floor"].is_paused is True
        mock_exec.handles["bench-tick-floor"].finish()
        _wait_until(lambda: store.get_job("bench-tick-floor").state == JobState.SUCCEEDED, timeout=4.0)
        _wait_until(lambda: mock_exec.handles["cpu-tick-floor"].is_paused is False, timeout=4.0)
        mock_exec.handles["cpu-tick-floor"].finish()
        _wait_until(lambda: store.get_job("cpu-tick-floor").state == JobState.SUCCEEDED, timeout=3.0)
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


def test_fs_pgqh_flock_ownership_classifies_managed_child_grandchild_and_subsession(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fs-pgqh: paused/running --pausable CPU child, PGID grandchild, and sub-session descendant classify as managed_paused/managed_running, while genuine external holders stay external."""
    import shutil

    from fast_worker import legacy_lock as ll
    from fast_worker.agent import _ActiveJob
    from fast_worker.executor import JobExecutor

    if not shutil.which("lsof"):
        pytest.skip("lsof binary unavailable on host")

    def _wait_file_text(path: Path, timeout: float = 5.0) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if path.exists():
                txt = path.read_text(encoding="utf-8").strip()
                if txt:
                    return txt
            time.sleep(0.02)
        raise TimeoutError(f"timed out waiting for {path}")

    def _make_agent(lock_path: Path, name: str) -> WorkerAgent:
        return WorkerAgent(
            FakeCoordinatorClient(),
            AgentConfig(
                state_dir=tmp_path / f"state_{name}",
                node_id=f"m4-{name}",
                legacy_gpu_lock_path=str(lock_path),
                burden_interval_sec=60.0,
                claim_poll_sec=0.5,
                auto_scan_weights=False,
            ),
            probe=FakeProbe(),
            executor=JobExecutor(),
        )

    executor = JobExecutor()

    # 1a. Direct child (--pausable CPU) holding the lock: running -> managed_running; SIGSTOP paused -> managed_paused.
    lock_child = tmp_path / "pgqh_child.lock"
    ready_child = tmp_path / "ready_child.txt"
    child_code = (
        "import fcntl, os, pathlib, sys, time; "
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o666); "
        "fcntl.flock(fd, fcntl.LOCK_EX); "
        "pathlib.Path(sys.argv[2]).write_text(str(os.getpid()), encoding='utf-8'); "
        "time.sleep(30)"
    )
    h_child = executor.launch(
        ExecutionSpec(
            job_id="cpu-direct-holder",
            cmd=[sys.executable, "-c", child_code, str(lock_child), str(ready_child)],
            log_path=str(tmp_path / "child.log"),
            pausable=True,
        )
    )
    agent_child = _make_agent(lock_child, "child")
    try:
        child_pid = int(_wait_file_text(ready_child))
        j_child = _make_job("cpu-direct-holder", profile=Profile.CPU, pausable=True)
        e_child = _ActiveJob(job=j_child, fencing_token=1, handle=h_child, phase="running")
        with agent_child._state_lock:  # noqa: SLF001
            agent_child._active_jobs[j_child.job_id] = e_child  # noqa: SLF001

        _, tel_run = agent_child._sample_and_assess_burden(  # noqa: SLF001
            force_quiescence_scan=True,
            allow_flock_holder_probe=True,
        )
        assert tel_run.external_flock_held is True
        assert tel_run.external_flock_holder is not None
        assert f"pid={child_pid}" in tel_run.external_flock_holder
        assert tel_run.external_flock_holder_ownership == "managed_running"

        # SIGSTOP-pause child: even with warm 10s cache, ownership immediately becomes managed_paused.
        assert agent_child._pause_entry(e_child, reason="strict") is True  # noqa: SLF001
        assert h_child.is_paused is True
        _, tel_paused = agent_child._sample_and_assess_burden(  # noqa: SLF001
            force_quiescence_scan=True,
            allow_flock_holder_probe=True,
        )
        assert tel_paused.external_flock_held is True
        assert tel_paused.external_flock_holder_ownership == "managed_paused"

        # Multi-holder & mixed-holder classification checks against live paused job.
        mixed_ext_first = ll.ExternalFlockHolderInfo(
            summary="pid=999991 cmd=ext (+1)",
            pid=999991,
            cmd="ext",
            ownership="external",
            holder_pids=(999991, child_pid),
        )
        cls_mixed = agent_child._classify_flock_holder_info(mixed_ext_first)  # noqa: SLF001
        assert [e.job.job_id for e in cls_mixed.paused_entries] == ["cpu-direct-holder"]
        assert cls_mixed.unmatched_pids == (999991,)
        assert cls_mixed.info is not None and cls_mixed.info.ownership == "external"

        # 1b. Independent external process holding a separate lock classifies as "external" even with paused job active.
        lock_ext = tmp_path / "pgqh_ext.lock"
        ready_ext = tmp_path / "ready_ext.txt"
        ext_proc = subprocess.Popen(
            [sys.executable, "-c", child_code, str(lock_ext), str(ready_ext)],
            start_new_session=True,
        )
        try:
            ext_pid = int(_wait_file_text(ready_ext))
            agent_ext = _make_agent(lock_ext, "ext")
            with agent_ext._state_lock:  # noqa: SLF001
                agent_ext._active_jobs[j_child.job_id] = e_child  # noqa: SLF001
            _, tel_ext = agent_ext._sample_and_assess_burden(  # noqa: SLF001
                force_quiescence_scan=True,
                allow_flock_holder_probe=True,
            )
            assert tel_ext.external_flock_held is True
            assert tel_ext.external_flock_holder is not None
            assert f"pid={ext_pid}" in tel_ext.external_flock_holder
            assert tel_ext.external_flock_holder_ownership == "external"
        finally:
            try:
                os.killpg(ext_proc.pid, signal.SIGKILL)
            except OSError:
                pass
            ext_proc.wait(timeout=5.0)
    finally:
        if h_child.is_paused:
            h_child.resume()
        h_child.cancel("cleanup")
        h_child.wait(timeout=5.0)

    # 1c. Grandchild in same process group holding the lock (parent does NOT open the lock).
    lock_gc = tmp_path / "pgqh_gc.lock"
    ready_gc = tmp_path / "ready_gc.txt"
    gc_parent_code = (
        "import subprocess, sys; "
        "gc = subprocess.Popen([sys.executable, '-c', "
        "\"import fcntl, os, pathlib, sys, time; "
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o666); "
        "fcntl.flock(fd, fcntl.LOCK_EX); "
        "pathlib.Path(sys.argv[2]).write_text(f'{os.getpid()} {os.getpgrp()}', encoding='utf-8'); "
        "time.sleep(30)\", sys.argv[1], sys.argv[2]]); "
        "gc.wait()"
    )
    h_gc = executor.launch(
        ExecutionSpec(
            job_id="cpu-pgid-grandchild",
            cmd=[sys.executable, "-c", gc_parent_code, str(lock_gc), str(ready_gc)],
            log_path=str(tmp_path / "gc.log"),
            pausable=True,
        )
    )
    agent_gc = _make_agent(lock_gc, "gc")
    try:
        gc_pid_s, gc_pgid_s = _wait_file_text(ready_gc).split()
        gc_pid, gc_pgid = int(gc_pid_s), int(gc_pgid_s)
        assert gc_pid != h_gc.pid
        assert gc_pgid == h_gc.pgid
        j_gc = _make_job("cpu-pgid-grandchild", profile=Profile.CPU, pausable=True)
        e_gc = _ActiveJob(job=j_gc, fencing_token=1, handle=h_gc, phase="running")
        with agent_gc._state_lock:  # noqa: SLF001
            agent_gc._active_jobs[j_gc.job_id] = e_gc  # noqa: SLF001
        assert agent_gc._pause_entry(e_gc, reason="strict") is True  # noqa: SLF001
        _, tel_gc = agent_gc._sample_and_assess_burden(  # noqa: SLF001
            force_quiescence_scan=True,
            allow_flock_holder_probe=True,
        )
        assert tel_gc.external_flock_held is True
        assert tel_gc.external_flock_holder is not None and f"pid={gc_pid}" in tel_gc.external_flock_holder
        assert tel_gc.external_flock_holder_ownership == "managed_paused"
    finally:
        if h_gc.is_paused:
            h_gc.resume()
        h_gc.cancel("cleanup")
        h_gc.wait(timeout=5.0)

    # 1d. Sub-session grandchild (start_new_session=True, distinct PGID) resolved via bounded ppid ancestor walk.
    lock_sub = tmp_path / "pgqh_subsess.lock"
    ready_sub = tmp_path / "ready_subsess.txt"
    sub_parent_code = (
        "import subprocess, sys; "
        "gc = subprocess.Popen([sys.executable, '-c', "
        "\"import fcntl, os, pathlib, sys, time; "
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o666); "
        "fcntl.flock(fd, fcntl.LOCK_EX); "
        "pathlib.Path(sys.argv[2]).write_text(f'{os.getpid()} {os.getpgrp()}', encoding='utf-8'); "
        "time.sleep(30)\", sys.argv[1], sys.argv[2]], start_new_session=True); "
        "gc.wait()"
    )
    h_sub = executor.launch(
        ExecutionSpec(
            job_id="cpu-subsession-grandchild",
            cmd=[sys.executable, "-c", sub_parent_code, str(lock_sub), str(ready_sub)],
            log_path=str(tmp_path / "sub.log"),
            pausable=True,
        )
    )
    agent_sub = _make_agent(lock_sub, "sub")
    try:
        sub_pid_s, sub_pgid_s = _wait_file_text(ready_sub).split()
        sub_pid, sub_pgid = int(sub_pid_s), int(sub_pgid_s)
        assert sub_pid != h_sub.pid
        assert sub_pgid != h_sub.pgid
        j_sub = _make_job("cpu-subsession-grandchild", profile=Profile.CPU, pausable=True)
        e_sub = _ActiveJob(job=j_sub, fencing_token=1, handle=h_sub, phase="running")
        with agent_sub._state_lock:  # noqa: SLF001
            agent_sub._active_jobs[j_sub.job_id] = e_sub  # noqa: SLF001
        assert agent_sub._pause_entry(e_sub, reason="strict") is True  # noqa: SLF001

        # Disable snapshot_detached_ids to prove the bounded ancestor ppid walk itself matches sub-session descendants.
        monkeypatch.setattr(h_sub, "snapshot_detached_ids", lambda: (set(), set()))
        _, tel_sub = agent_sub._sample_and_assess_burden(  # noqa: SLF001
            force_quiescence_scan=True,
            allow_flock_holder_probe=True,
        )
        assert tel_sub.external_flock_held is True
        assert tel_sub.external_flock_holder is not None and f"pid={sub_pid}" in tel_sub.external_flock_holder
        assert tel_sub.external_flock_holder_ownership == "managed_paused"

        # Verify cycle-safety and hop bound (max 32 hops) on synthetic ancestor chains.
        cycle_calls = {"n": 0}

        def _cyclic_ppid(pid: int, *, timeout_sec: float = 0.5) -> tuple[int | None, int | None]:
            cycle_calls["n"] += 1
            if pid == 90003:
                return 90002, 90003
            if pid == 90002:
                return 90003, 90002
            return (pid - 1, pid) if pid > 100000 else (1, 1)

        monkeypatch.setattr(ll, "read_process_ppid_pgid", _cyclic_ppid)
        cyc_chain = WorkerAgent._walk_pid_ancestors(  # noqa: SLF001
            90003, self_pid=os.getpid(), ppid_cache={}, allow_subprocess_walk=True
        )
        assert len(cyc_chain) == 2
        assert cycle_calls["n"] == 2
        long_chain = WorkerAgent._walk_pid_ancestors(  # noqa: SLF001
            100100, self_pid=os.getpid(), ppid_cache={}, allow_subprocess_walk=True
        )
        assert len(long_chain) == 32
    finally:
        if h_sub.is_paused:
            h_sub.resume()
        h_sub.cancel("cleanup")
        h_sub.wait(timeout=5.0)


def test_fs_pgqh_strict_reservation_resolves_priority_inversion_release_and_exit(
    tmp_path: Path,
) -> None:
    """fs-pgqh: strict reservation detects SIGSTOP-paused child/grandchild holding flock, resumes to release (both keep-running + re-pause AND exit-on-release), and runs strict bench without deadlocking."""
    import shutil

    from fast_worker.executor import JobExecutor

    if not shutil.which("lsof"):
        pytest.skip("lsof binary unavailable on host")

    def _wait_file_exists(path: Path, timeout: float = 5.0) -> None:
        _wait_until(lambda: path.exists(), timeout=timeout, message=f"missing sentinel {path}")

    def _make_store_client(store: StateStore) -> Any:
        class _StoreClient:
            def register_node(self, node_id: str, caps: Any, *, config: Any = None, telemetry: NodeTelemetry | None = None) -> NodeRecord:
                return store.register_node(node_id, caps, config=config, telemetry=telemetry)

            def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
                return store.heartbeat_node(node_id, telemetry)

            def get_job(self, job_id: str) -> JobRecord:
                return store.get_job(job_id)

            def list_jobs(self, **kwargs: Any) -> list[JobRecord]:
                return store.list_jobs(**kwargs)

            def list_queues(self) -> list[QueueConfig]:
                return store.list_queues()

            def claim_job(self, node_id: str, *, lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC, telemetry: NodeTelemetry | None = None) -> ClaimResult:
                return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

            def heartbeat_job(self, job_id: str, node_id: str, fencing_token: int, *, lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC, **kwargs: Any) -> LeaseHeartbeatResult:
                return LeaseHeartbeatResult.from_dict(
                    store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec, **kwargs)
                )

            def release_job(self, job_id: str, node_id: str, fencing_token: int, *, reason: str = "released") -> JobRecord:
                return store.release_claim(job_id, node_id, fencing_token, reason=reason)

            def complete_job(self, job_id: str, node_id: str, fencing_token: int, *, state: str, exit_code: int | None = None, failure_reason: str | None = None, receipt: dict[str, Any] | JobReceipt | None = None, artifact_ids: list[str] | None = None) -> JobRecord:
                return store.complete_job(
                    job_id, node_id, fencing_token, state=state, exit_code=exit_code,
                    failure_reason=failure_reason, receipt=receipt, artifact_ids=artifact_ids,
                )

            def append_job_logs(self, job_id: str, node_id: str, fencing_token: int, data: bytes | str) -> dict[str, Any]:
                return {"ok": True, "next_offset": 0, "truncated": False}

        return _StoreClient()

    # 2a. Child releases flock and KEEPS RUNNING: resumed -> releases flock -> re-paused -> strict bench succeeds -> child resumes & succeeds.
    store_keep = StateStore(tmp_path / "pgqh_keep.db")
    lock_keep = tmp_path / "pgqh_keep.lock"
    started_flag = tmp_path / "keep_started"
    acquire_flag = tmp_path / "keep_acquire"
    locked_flag = tmp_path / "keep_locked"
    release_flag = tmp_path / "keep_release"
    released_flag = tmp_path / "keep_released"
    finish_flag = tmp_path / "keep_finish"
    keep_code = (
        "import fcntl, os, pathlib, sys, time\n"
        "pathlib.Path(sys.argv[2]).write_text(str(os.getpid()), encoding='utf-8')\n"
        "while not os.path.exists(sys.argv[3]):\n"
        "    time.sleep(0.01)\n"
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o666)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "pathlib.Path(sys.argv[4]).write_text(str(os.getpid()), encoding='utf-8')\n"
        "while not os.path.exists(sys.argv[5]):\n"
        "    time.sleep(0.01)\n"
        "fcntl.flock(fd, fcntl.LOCK_UN)\n"
        "os.close(fd)\n"
        "pathlib.Path(sys.argv[6]).write_text('released', encoding='utf-8')\n"
        "while not os.path.exists(sys.argv[7]):\n"
        "    time.sleep(0.01)\n"
    )
    probe_keep = FakeProbe()
    probe_keep.update_sample(free_uma_gb=36.0, agx_device_util_pct=0.0, cpu_util_pct=5.0)
    exec_keep = JobExecutor()
    agent_keep = WorkerAgent(
        _make_store_client(store_keep),
        AgentConfig(
            state_dir=tmp_path / "state_keep",
            node_id="m4-pgqh-keep",
            legacy_gpu_lock_path=str(lock_keep),
            burden_interval_sec=60.0,
            claim_poll_sec=0.05,
            strict_drain_timeout_sec=10.0,
            strict_quiesce_wait_sec=5.0,
            auto_scan_weights=False,
        ),
        probe=probe_keep,
        executor=exec_keep,
    )
    orig_pause_eligible_keep = agent_keep._pause_eligible_cpu_jobs  # noqa: SLF001
    orig_pause_keep = agent_keep._pause_entry  # noqa: SLF001
    pause_events_keep: list[str] = []

    def _race_acquire_before_pause_keep(paused_handles: list[Any]) -> list[Any]:
        # Reproduces the exact real-world race: child acquires the legacy flock right before SIGSTOP lands.
        if not acquire_flag.exists():
            acquire_flag.write_text("lock", encoding="utf-8")
            _wait_file_exists(locked_flag, timeout=5.0)
        return orig_pause_eligible_keep(paused_handles)

    def _hooked_pause_keep(entry: Any, *, reason: str, ack_timeout_sec: float | None = None) -> bool:
        ok = orig_pause_keep(entry, reason=reason, ack_timeout_sec=ack_timeout_sec)  # type: ignore[arg-type]
        if ok and entry.job.job_id == "cpu-keep-holder":
            pause_events_keep.append(reason)
            # Trigger release_flag ONLY AFTER first SIGSTOP so the child is deterministically paused while holding flock.
            if len(pause_events_keep) == 1:
                release_flag.write_text("go", encoding="utf-8")
        return ok

    agent_keep._pause_eligible_cpu_jobs = _race_acquire_before_pause_keep  # type: ignore[method-assign]  # noqa: SLF001
    agent_keep._pause_entry = _hooked_pause_keep  # type: ignore[method-assign]  # noqa: SLF001
    agent_keep.start()
    try:
        store_keep.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                [
                    sys.executable,
                    "-c",
                    keep_code,
                    str(lock_keep),
                    str(started_flag),
                    str(acquire_flag),
                    str(locked_flag),
                    str(release_flag),
                    str(released_flag),
                    str(finish_flag),
                ],
                pausable=True,
                cpu_cores=1,
            ),
            job_id="cpu-keep-holder",
        )
        _wait_file_exists(started_flag, timeout=5.0)

        store_keep.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                [sys.executable, "-c", "print('strict-ok')"],
                quiesce="strict",
                cpu_cores=1,
                mem_gb=2.0,
                min_free_mem_gb=2.0,
            ),
            job_id="strict-keep-bench",
        )
        t0 = time.monotonic()
        _wait_until(
            lambda: store_keep.get_job("strict-keep-bench").state == JobState.SUCCEEDED,
            timeout=8.0,
            message="strict-keep-bench deadlocked instead of resolving paused-child flock inversion",
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 7.0
        assert released_flag.exists()
        # Child was paused initially (while holding flock) AND re-paused after releasing flock while strict bench ran.
        assert len(pause_events_keep) == 2

        # Strict bench finished -> child must be resumed cleanly and finish when finish_flag is set.
        finish_flag.write_text("done", encoding="utf-8")
        _wait_until(
            lambda: store_keep.get_job("cpu-keep-holder").state == JobState.SUCCEEDED,
            timeout=5.0,
            message="cpu-keep-holder did not resume and finish after strict bench",
        )
        rec_cpu = store_keep.get_job("cpu-keep-holder")
        assert rec_cpu.receipt is not None and int(rec_cpu.receipt.get("paused_count", 0)) >= 2
    finally:
        acquire_flag.write_text("lock", encoding="utf-8")
        release_flag.write_text("go", encoding="utf-8")
        finish_flag.write_text("done", encoding="utf-8")
        agent_keep.shutdown(grace_sec=1.0)
        store_keep.close()

    # 2b. Grandchild in same PGID releases flock AND EXITS immediately -> strict bench proceeds without deadlock.
    store_exit = StateStore(tmp_path / "pgqh_exit.db")
    lock_exit = tmp_path / "pgqh_exit.lock"
    exit_started = tmp_path / "exit_started"
    exit_acquire = tmp_path / "exit_acquire"
    exit_locked = tmp_path / "exit_locked"
    exit_release = tmp_path / "exit_release"
    gc_inner_code = (
        "import fcntl, os, pathlib, sys, time\n"
        "pathlib.Path(sys.argv[2]).write_text(str(os.getpid()), encoding='utf-8')\n"
        "while not os.path.exists(sys.argv[3]):\n"
        "    time.sleep(0.01)\n"
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o666)\n"
        "fcntl.flock(fd, fcntl.LOCK_EX)\n"
        "pathlib.Path(sys.argv[4]).write_text(str(os.getpid()), encoding='utf-8')\n"
        "while not os.path.exists(sys.argv[5]):\n"
        "    time.sleep(0.01)\n"
        "fcntl.flock(fd, fcntl.LOCK_UN)\n"
        "os.close(fd)\n"
    )
    gc_exit_code = (
        "import subprocess, sys\n"
        "gc = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]])\n"
        "sys.exit(gc.wait())\n"
    )
    probe_exit = FakeProbe()
    probe_exit.update_sample(free_uma_gb=36.0, agx_device_util_pct=0.0, cpu_util_pct=5.0)
    agent_exit = WorkerAgent(
        _make_store_client(store_exit),
        AgentConfig(
            state_dir=tmp_path / "state_exit",
            node_id="m4-pgqh-exit",
            legacy_gpu_lock_path=str(lock_exit),
            burden_interval_sec=60.0,
            claim_poll_sec=0.05,
            strict_drain_timeout_sec=10.0,
            strict_quiesce_wait_sec=5.0,
            auto_scan_weights=False,
        ),
        probe=probe_exit,
        executor=JobExecutor(),
    )
    orig_pause_eligible_exit = agent_exit._pause_eligible_cpu_jobs  # noqa: SLF001
    orig_pause_exit = agent_exit._pause_entry  # noqa: SLF001

    def _race_acquire_before_pause_exit(paused_handles: list[Any]) -> list[Any]:
        if not exit_acquire.exists():
            exit_acquire.write_text("lock", encoding="utf-8")
            _wait_file_exists(exit_locked, timeout=5.0)
        return orig_pause_eligible_exit(paused_handles)

    def _hooked_pause_exit(entry: Any, *, reason: str, ack_timeout_sec: float | None = None) -> bool:
        ok = orig_pause_exit(entry, reason=reason, ack_timeout_sec=ack_timeout_sec)  # type: ignore[arg-type]
        if ok and entry.job.job_id == "cpu-gc-exit-holder" and not exit_release.exists():
            exit_release.write_text("go", encoding="utf-8")
        return ok

    agent_exit._pause_eligible_cpu_jobs = _race_acquire_before_pause_exit  # type: ignore[method-assign]  # noqa: SLF001
    agent_exit._pause_entry = _hooked_pause_exit  # type: ignore[method-assign]  # noqa: SLF001
    agent_exit.start()
    try:
        store_exit.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                [
                    sys.executable,
                    "-c",
                    gc_exit_code,
                    gc_inner_code,
                    str(lock_exit),
                    str(exit_started),
                    str(exit_acquire),
                    str(exit_locked),
                    str(exit_release),
                ],
                pausable=True,
                cpu_cores=1,
            ),
            job_id="cpu-gc-exit-holder",
        )
        _wait_file_exists(exit_started, timeout=5.0)
        store_exit.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                [sys.executable, "-c", "print('strict-exit-ok')"],
                quiesce="strict",
                cpu_cores=1,
                mem_gb=2.0,
                min_free_mem_gb=2.0,
            ),
            job_id="strict-exit-bench",
        )
        _wait_until(
            lambda: (
                store_exit.get_job("strict-exit-bench").state == JobState.SUCCEEDED
                and store_exit.get_job("cpu-gc-exit-holder").state == JobState.SUCCEEDED
            ),
            timeout=8.0,
            message="strict-exit-bench or cpu-gc-exit-holder failed to complete after grandchild inversion recovery",
        )
    finally:
        exit_acquire.write_text("lock", encoding="utf-8")
        exit_release.write_text("go", encoding="utf-8")
        agent_exit.shutdown(grace_sec=1.0)
        store_exit.close()


def test_fs_pgqh_strict_quiescence_repause_cap_user_paused_direct_claim_and_external(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fs-pgqh: bounded re-pause cap prevents SIGSTOP/SIGCONT livelock, user_paused is never auto-resumed, stale cache is bypassed, direct strict claims recover preempt_paused holders, and genuine external holders still block cleanly."""
    from fast_worker import agent as agent_mod
    from fast_worker import legacy_lock as ll
    from fast_worker.agent import _ActiveJob

    lock_file = tmp_path / "pgqh_mock.lock"
    lock_file.write_text("", encoding="utf-8")

    # 3a. Re-pause cap bounds SIGSTOP/SIGCONT cycles and falls back to natural drain within drain_deadline.
    #     Also verifies stale 10s cache (pointing to an unrelated PID) is bypassed inside _wait_for_strict_quiescence.
    flock_state: dict[str, Any] = {"busy": True, "holder_pid": 0, "ownership": "external"}
    monkeypatch.setattr(agent_mod, "is_lock_busy", lambda _p: bool(flock_state["busy"]))
    monkeypatch.setattr(ll, "is_lock_busy", lambda _p: bool(flock_state["busy"]))

    def _fake_details(_p: Any, timeout_sec: float = 2.0) -> ll.ExternalFlockHolderInfo | None:
        if not flock_state["busy"]:
            return None
        hp = int(flock_state["holder_pid"])
        return ll.ExternalFlockHolderInfo(
            summary=f"pid={hp} cmd=python3",
            pid=hp,
            cmd="python3",
            ownership=str(flock_state["ownership"]),
            holder_pids=(hp,),
        )

    monkeypatch.setattr(ll, "inspect_external_flock_holder_details", _fake_details)

    probe = FakeProbe()
    probe.update_sample(free_uma_gb=36.0, agx_device_util_pct=0.0, cpu_util_pct=5.0)
    mock_exec = MockExecutor()
    client = FakeCoordinatorClient()
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state_cap",
            node_id="m4-pgqh-cap",
            legacy_gpu_lock_path=str(lock_file),
            burden_interval_sec=60.0,
            claim_poll_sec=0.05,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=0.5,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )

    h_loop = mock_exec.launch(ExecutionSpec(job_id="cpu-reacquire-loop", cmd=["pytest"], pausable=True))
    j_loop = _make_job("cpu-reacquire-loop", profile=Profile.CPU, pausable=True)
    e_loop = _ActiveJob(job=j_loop, fencing_token=1, handle=h_loop, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_loop.job_id] = e_loop  # noqa: SLF001
    flock_state["holder_pid"] = h_loop.pid
    assert agent._pause_entry(e_loop, reason="strict") is True  # noqa: SLF001

    # Seed a STALE (fresh-timestamp) 10s cache pointing to an unrelated external PID to verify bypass!
    with agent._state_lock:  # noqa: SLF001
        agent._cached_flock_holder_path = str(lock_file)  # noqa: SLF001
        agent._cached_flock_holder_mono = time.monotonic()  # noqa: SLF001
        agent._cached_flock_holder_info = ll.ExternalFlockHolderInfo(  # noqa: SLF001
            summary="pid=888888 cmd=stale", pid=888888, cmd="stale", ownership="external"
        )

    orig_pause_loop = h_loop.pause
    orig_resume_loop = h_loop.resume
    resumes_seen = {"n": 0}

    def _reacquire_on_repause() -> bool:
        ok = orig_pause_loop()
        if ok:
            # Simulate racing and re-acquiring the flock right as SIGSTOP lands.
            flock_state["busy"] = True
        return ok

    def _release_on_resume() -> bool:
        ok = orig_resume_loop()
        if ok:
            resumes_seen["n"] += 1
            if resumes_seen["n"] <= 2:
                # Momentarily releases flock so agent attempts bounded re-pause.
                flock_state["busy"] = False
            else:
                # On the 3rd resume (exceeded re-pause cap), finish naturally on a background thread.
                def _finish_soon() -> None:
                    time.sleep(0.05)
                    flock_state["busy"] = False
                    h_loop.finish()
                    with agent._state_lock:  # noqa: SLF001
                        agent._active_jobs.pop(j_loop.job_id, None)  # noqa: SLF001
                        agent._state_cv.notify_all()  # noqa: SLF001

                threading.Thread(target=_finish_soon, daemon=True).start()
        return ok

    h_loop.pause = _reacquire_on_repause  # type: ignore[method-assign]
    h_loop.resume = _release_on_resume  # type: ignore[method-assign]

    paused_handles_cap: list[Any] = [h_loop]
    ok_cap, tel_cap = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=paused_handles_cap,
        drain_deadline=time.monotonic() + 5.0,
    )
    assert ok_cap is True
    assert tel_cap is not None and tel_cap.external_flock_held is False
    # 1 initial pause + max 2 bounded re-pauses = 3 total pauses (no livelock!).
    assert h_loop.pause_calls == 3
    assert h_loop.resume_calls == 3
    assert paused_handles_cap == []

    # 3b. user_paused job holding flock is classified as managed_paused and NEVER auto-resumed.
    h_user = mock_exec.launch(ExecutionSpec(job_id="cpu-user-paused", cmd=["pytest"], pausable=True))
    j_user = _make_job("cpu-user-paused", profile=Profile.CPU, pausable=True)
    e_user = _ActiveJob(job=j_user, fencing_token=1, handle=h_user, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_user.job_id] = e_user  # noqa: SLF001
    assert agent._pause_entry(e_user, reason="user") is True  # noqa: SLF001
    assert agent._pause_entry(e_user, reason="strict") is True  # noqa: SLF001
    flock_state["busy"] = True
    flock_state["holder_pid"] = h_user.pid
    paused_handles_user: list[Any] = [h_user]
    ok_user, tel_user = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=paused_handles_user,
        drain_deadline=time.monotonic() + 0.35,
    )
    assert ok_user is False
    assert h_user.is_paused is True
    assert e_user.user_paused is True
    assert h_user.resume_calls == 0
    assert tel_user is not None and tel_user.external_flock_holder_ownership == "managed_paused"
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs.pop(j_user.job_id, None)  # noqa: SLF001
    h_user.finish()

    # 3c. Direct strict claim (_run_job Call site 2) resolves priority inversion on a preempt_paused CPU job
    #     even while the quiescing strict job itself is already registered in _active_jobs.
    h_pre = mock_exec.launch(ExecutionSpec(job_id="cpu-preempt-paused", cmd=["pytest"], pausable=True))
    j_pre = _make_job("cpu-preempt-paused", profile=Profile.CPU, pausable=True)
    e_pre = _ActiveJob(job=j_pre, fencing_token=1, handle=h_pre, phase="running")  # type: ignore[arg-type]
    j_strict_direct = _make_job(
        "strict-direct-job",
        profile=Profile.BENCH,
        quiesce="strict",
        cpu_cores=1,
        mem_gb=2.0,
        min_free_mem_gb=2.0,
    )
    e_strict_direct = _ActiveJob(job=j_strict_direct, fencing_token=2, handle=None, phase="quiescing")
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_pre.job_id] = e_pre  # noqa: SLF001
        agent._active_jobs[j_strict_direct.job_id] = e_strict_direct  # noqa: SLF001
        agent._reserving_strict_job_id = j_strict_direct.job_id  # noqa: SLF001
    assert agent._pause_entry(e_pre, reason="preempt") is True  # noqa: SLF001
    flock_state["busy"] = True
    flock_state["holder_pid"] = h_pre.pid

    orig_resume_pre = h_pre.resume

    def _release_pre_on_resume() -> bool:
        ok = orig_resume_pre()
        if ok:
            flock_state["busy"] = False
        return ok

    h_pre.resume = _release_pre_on_resume  # type: ignore[method-assign]
    ok_direct, tel_direct = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        exclude_job_id=j_strict_direct.job_id,
        job=j_strict_direct,
        entry=e_strict_direct,
        paused_handles=e_strict_direct.paused_handles,
        drain_deadline=time.monotonic() + 5.0,
    )
    assert ok_direct is True
    assert tel_direct is not None and tel_direct.external_flock_held is False
    assert h_pre.resume_calls == 1
    assert h_pre.is_paused is True  # re-paused cleanly after releasing flock
    assert e_strict_direct.paused_handles == [h_pre]
    # Simulate _run_job finally setting phase="finishing" before resuming entry.paused_handles.
    with agent._state_lock:  # noqa: SLF001
        e_strict_direct.phase = "finishing"
        paused_to_resume = list(e_strict_direct.paused_handles)
        e_strict_direct.paused_handles.clear()
    agent._resume_handles(paused_to_resume)  # noqa: SLF001
    assert h_pre.is_paused is False
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs.pop(j_pre.job_id, None)  # noqa: SLF001
        agent._active_jobs.pop(j_strict_direct.job_id, None)  # noqa: SLF001
        agent._reserving_strict_job_id = None  # noqa: SLF001
    h_pre.finish()

    # 3d. Genuine external flock holder (independent PID outside managed jobs) keeps ownership="external"
    #     and blocks strict quiescence WITHOUT spuriously resuming an unrelated paused CPU job.
    h_bystander = mock_exec.launch(ExecutionSpec(job_id="cpu-bystander", cmd=["pytest"], pausable=True))
    j_bystander = _make_job("cpu-bystander", profile=Profile.CPU, pausable=True)
    e_bystander = _ActiveJob(job=j_bystander, fencing_token=1, handle=h_bystander, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_bystander.job_id] = e_bystander  # noqa: SLF001
    assert agent._pause_entry(e_bystander, reason="strict") is True  # noqa: SLF001
    flock_state["busy"] = True
    flock_state["holder_pid"] = 777777
    flock_state["ownership"] = "external"
    paused_handles_ext: list[Any] = [h_bystander]

    ok_ext, tel_ext = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=paused_handles_ext,
        drain_deadline=time.monotonic() + 5.0,
    )
    assert ok_ext is False
    assert h_bystander.is_paused is True
    assert h_bystander.resume_calls == 0
    assert paused_handles_ext == [h_bystander]
    assert tel_ext is not None
    assert tel_ext.external_flock_held is True
    assert tel_ext.external_flock_holder_ownership == "external"

    # Aborting strict reservation resumes the bystander cleanly.
    agent._abort_strict_reservation(paused_handles_ext, push_contended_heartbeat=False)  # noqa: SLF001
    assert h_bystander.is_paused is False
    assert h_bystander.resume_calls == 1
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs.pop(j_bystander.job_id, None)  # noqa: SLF001
    h_bystander.finish()

    # 3e. Mixed holders (both a paused managed job AND an external process open the lock):
    #     still resumes the paused job to break any inversion, yet bounds wait to strict_quiesce_wait_sec
    #     (NOT drain_deadline) and reports ownership="external" when the external holder remains.
    h_mix = mock_exec.launch(ExecutionSpec(job_id="cpu-mixed-holder", cmd=["pytest"], pausable=True))
    j_mix = _make_job("cpu-mixed-holder", profile=Profile.CPU, pausable=True)
    e_mix = _ActiveJob(job=j_mix, fencing_token=1, handle=h_mix, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_mix.job_id] = e_mix  # noqa: SLF001
    assert agent._pause_entry(e_mix, reason="strict") is True  # noqa: SLF001

    def _fake_mixed_details(_p: Any, timeout_sec: float = 2.0) -> ll.ExternalFlockHolderInfo | None:
        return ll.ExternalFlockHolderInfo(
            summary=f"pid=777778 cmd=ext (+1)",
            pid=777778,
            cmd="ext",
            ownership="external",
            holder_pids=(777778, h_mix.pid),
        )

    monkeypatch.setattr(ll, "inspect_external_flock_holder_details", _fake_mixed_details)
    flock_state["busy"] = True
    paused_handles_mix: list[Any] = [h_mix]
    t_mix0 = time.monotonic()
    ok_mix, tel_mix = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=paused_handles_mix,
        drain_deadline=time.monotonic() + 30.0,
    )
    elapsed_mix = time.monotonic() - t_mix0
    assert ok_mix is False
    assert elapsed_mix < 2.0, f"mixed external holder must not wait for 30s drain_deadline ({elapsed_mix:.2f}s)"
    assert h_mix.resume_calls == 1
    assert h_mix.is_paused is False
    assert paused_handles_mix == []
    assert tel_mix is not None and tel_mix.external_flock_holder_ownership == "external"
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs.pop(j_mix.job_id, None)  # noqa: SLF001
    h_mix.finish()


def test_fs_pgqh_blind_review_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fs-pgqh blind-review regressions:
    (a) mid-recovery user_paused / critical pressure_paused breaks immediately (no 300s drain stall),
    (b) mixed user_paused + strict_paused co-holder caps recovery at strict_quiesce_wait_sec,
    (c) resumed job exiting while external holder remains invalidates dead-PID cache and returns fresh external telemetry,
    (d) single ancestor walk per probe (zero duplicate read_process_ppid_pgid walks) + async cache freshness guard,
    (e) pressure_paused under _kernel_memory_critical=True never auto-resumed (TOCTOU-safe under _state_lock),
    (g) paused_handles=None never re-pauses a resumed job into an untracked strict_paused orphan.
    """
    from fast_worker import agent as agent_mod
    from fast_worker import legacy_lock as ll
    from fast_worker.agent import _ActiveJob

    lock_file = tmp_path / "pgqh_rev.lock"
    lock_file.write_text("", encoding="utf-8")

    flock_state: dict[str, Any] = {"busy": True, "info": None}
    monkeypatch.setattr(agent_mod, "is_lock_busy", lambda _p: bool(flock_state["busy"]))
    monkeypatch.setattr(ll, "is_lock_busy", lambda _p: bool(flock_state["busy"]))
    monkeypatch.setattr(
        ll,
        "inspect_external_flock_holder_details",
        lambda _p, timeout_sec=2.0: flock_state["info"] if flock_state["busy"] else None,
    )

    probe = FakeProbe()
    probe.update_sample(free_uma_gb=36.0, agx_device_util_pct=0.0, cpu_util_pct=5.0)
    mock_exec = MockExecutor()
    client = FakeCoordinatorClient()
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "state_rev",
            node_id="m4-pgqh-rev",
            legacy_gpu_lock_path=str(lock_file),
            burden_interval_sec=60.0,
            claim_poll_sec=0.05,
            strict_drain_timeout_sec=30.0,
            strict_quiesce_wait_sec=0.25,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )

    # (a1) Mid-recovery user_paused breaks immediately instead of stalling until 30s drain_deadline.
    h_mid_u = mock_exec.launch(ExecutionSpec(job_id="cpu-mid-user", cmd=["pytest"], pausable=True))
    j_mid_u = _make_job("cpu-mid-user", profile=Profile.CPU, pausable=True)
    e_mid_u = _ActiveJob(job=j_mid_u, fencing_token=1, handle=h_mid_u, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_mid_u.job_id] = e_mid_u  # noqa: SLF001
    assert agent._pause_entry(e_mid_u, reason="strict") is True  # noqa: SLF001
    flock_state["busy"] = True
    flock_state["info"] = ll.ExternalFlockHolderInfo(
        summary=f"pid={h_mid_u.pid} cmd=python3",
        pid=h_mid_u.pid,
        cmd="python3",
        ownership="external",
        holder_pids=(h_mid_u.pid,),
    )
    orig_res_mid_u = h_mid_u.resume

    def _user_pause_right_after_resume() -> bool:
        ok = orig_res_mid_u()
        if ok:
            def _pause_soon() -> None:
                time.sleep(0.03)
                agent._pause_entry(e_mid_u, reason="user")  # noqa: SLF001

            threading.Thread(target=_pause_soon, daemon=True).start()
        return ok

    h_mid_u.resume = _user_pause_right_after_resume  # type: ignore[method-assign]
    t_a1 = time.monotonic()
    ok_a1, tel_a1 = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=[h_mid_u],
        drain_deadline=time.monotonic() + 30.0,
    )
    assert ok_a1 is False
    assert (time.monotonic() - t_a1) < 1.5, "mid-recovery user_paused must not stall until drain_deadline"
    assert h_mid_u.is_paused is True and e_mid_u.user_paused is True
    assert tel_a1 is not None and tel_a1.external_flock_holder_ownership == "managed_paused"
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs.pop(j_mid_u.job_id, None)  # noqa: SLF001
    h_mid_u.finish()

    # (a2) Mid-recovery critical pressure_paused during natural_drain breaks immediately (no 30s stall).
    h_mid_p = mock_exec.launch(ExecutionSpec(job_id="cpu-mid-press", cmd=["pytest"], pausable=True))
    j_mid_p = _make_job("cpu-mid-press", profile=Profile.CPU, pausable=True)
    e_mid_p = _ActiveJob(job=j_mid_p, fencing_token=1, handle=h_mid_p, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_mid_p.job_id] = e_mid_p  # noqa: SLF001
    assert agent._pause_entry(e_mid_p, reason="strict") is True  # noqa: SLF001
    flock_state["busy"] = True
    flock_state["info"] = ll.ExternalFlockHolderInfo(
        summary=f"pid={h_mid_p.pid} cmd=python3",
        pid=h_mid_p.pid,
        cmd="python3",
        ownership="external",
        holder_pids=(h_mid_p.pid,),
    )
    orig_pause_mid_p = h_mid_p.pause
    orig_res_mid_p = h_mid_p.resume
    mid_p_resumes = {"n": 0}

    def _reacq_mid_p() -> bool:
        ok = orig_pause_mid_p()
        if ok and not e_mid_p.pressure_paused:
            flock_state["busy"] = True
        return ok

    def _res_mid_p() -> bool:
        ok = orig_res_mid_p()
        if ok:
            mid_p_resumes["n"] += 1
            if mid_p_resumes["n"] <= 2:
                flock_state["busy"] = False
            else:
                # Enter natural_drain, release flock, then get hit by critical kernel memory pressure pause!
                def _press_pause_soon() -> None:
                    time.sleep(0.03)
                    flock_state["busy"] = False
                    probe.update_sample(vm_pressure="critical")
                    with agent._state_lock:  # noqa: SLF001
                        agent._kernel_memory_critical = True  # noqa: SLF001
                    agent._pause_entry(e_mid_p, reason="pressure")  # noqa: SLF001

                threading.Thread(target=_press_pause_soon, daemon=True).start()
        return ok

    h_mid_p.pause = _reacq_mid_p  # type: ignore[method-assign]
    h_mid_p.resume = _res_mid_p  # type: ignore[method-assign]
    t_a2 = time.monotonic()
    ok_a2, _tel_a2 = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=[h_mid_p],
        drain_deadline=time.monotonic() + 30.0,
    )
    assert ok_a2 is False
    assert (time.monotonic() - t_a2) < 1.5, "mid-recovery critical pressure_paused in natural_drain must not stall"
    assert h_mid_p.is_paused is True and e_mid_p.pressure_paused is True
    probe.update_sample(vm_pressure="normal")
    with agent._state_lock:  # noqa: SLF001
        agent._kernel_memory_critical = False  # noqa: SLF001
        agent._active_jobs.pop(j_mid_p.job_id, None)  # noqa: SLF001
    h_mid_p.finish()

    # (b) Mixed user_paused + strict_paused co-holders (no unmatched external PIDs):
    #     resumes strict_paused, leaves user_paused untouched, and caps wait at strict_quiesce_wait_sec (NOT 30s drain_deadline).
    h_co_strict = mock_exec.launch(ExecutionSpec(job_id="cpu-co-strict", cmd=["pytest"], pausable=True))
    j_co_strict = _make_job("cpu-co-strict", profile=Profile.CPU, pausable=True)
    e_co_strict = _ActiveJob(job=j_co_strict, fencing_token=1, handle=h_co_strict, phase="running")  # type: ignore[arg-type]
    h_co_user = mock_exec.launch(ExecutionSpec(job_id="cpu-co-user", cmd=["pytest"], pausable=True))
    j_co_user = _make_job("cpu-co-user", profile=Profile.CPU, pausable=True)
    e_co_user = _ActiveJob(job=j_co_user, fencing_token=2, handle=h_co_user, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_co_strict.job_id] = e_co_strict  # noqa: SLF001
        agent._active_jobs[j_co_user.job_id] = e_co_user  # noqa: SLF001
    assert agent._pause_entry(e_co_strict, reason="strict") is True  # noqa: SLF001
    assert agent._pause_entry(e_co_user, reason="user") is True  # noqa: SLF001
    flock_state["busy"] = True
    flock_state["info"] = ll.ExternalFlockHolderInfo(
        summary=f"pid={h_co_strict.pid} cmd=python3 (+1)",
        pid=h_co_strict.pid,
        cmd="python3",
        ownership="external",
        holder_pids=(h_co_strict.pid, h_co_user.pid),
    )
    paused_co: list[Any] = [h_co_strict, h_co_user]
    t_b = time.monotonic()
    ok_b, _tel_b = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=paused_co,
        drain_deadline=time.monotonic() + 30.0,
    )
    assert ok_b is False
    assert (time.monotonic() - t_b) < 1.5, "unresumed user_paused co-holder must not stretch wait to 30s drain_deadline"
    assert h_co_strict.resume_calls == 1 and h_co_strict.is_paused is False
    assert h_co_user.resume_calls == 0 and h_co_user.is_paused is True
    assert paused_co == [h_co_user]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs.pop(j_co_strict.job_id, None)  # noqa: SLF001
        agent._active_jobs.pop(j_co_user.job_id, None)  # noqa: SLF001
    h_co_strict.finish()
    h_co_user.finish()

    # (c) Resumed job exiting while an external holder remains (even past deadline) invalidates dead-PID cache
    #     and returns fresh external telemetry instead of stale managed_paused for the exited PID.
    h_exit_ext = mock_exec.launch(ExecutionSpec(job_id="cpu-exit-ext", cmd=["pytest"], pausable=True))
    j_exit_ext = _make_job("cpu-exit-ext", profile=Profile.CPU, pausable=True)
    e_exit_ext = _ActiveJob(job=j_exit_ext, fencing_token=1, handle=h_exit_ext, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_exit_ext.job_id] = e_exit_ext  # noqa: SLF001
    assert agent._pause_entry(e_exit_ext, reason="strict") is True  # noqa: SLF001
    flock_state["busy"] = True
    flock_state["info"] = ll.ExternalFlockHolderInfo(
        summary=f"pid={h_exit_ext.pid} cmd=python3",
        pid=h_exit_ext.pid,
        cmd="python3",
        ownership="external",
        holder_pids=(h_exit_ext.pid,),
    )
    orig_res_exit_ext = h_exit_ext.resume

    def _exit_after_deadline_while_ext_takes_lock() -> bool:
        ok = orig_res_exit_ext()
        if ok:
            def _handoff_and_exit() -> None:
                # Wait past strict_quiesce_wait_sec (0.25s) so deadline is already expired on exit!
                time.sleep(0.30)
                flock_state["info"] = ll.ExternalFlockHolderInfo(
                    summary="pid=666666 cmd=ext_holder",
                    pid=666666,
                    cmd="ext_holder",
                    ownership="external",
                    holder_pids=(666666,),
                )
                h_exit_ext.finish()
                with agent._state_lock:  # noqa: SLF001
                    agent._active_jobs.pop(j_exit_ext.job_id, None)  # noqa: SLF001
                    agent._state_cv.notify_all()  # noqa: SLF001

            threading.Thread(target=_handoff_and_exit, daemon=True).start()
        return ok

    h_exit_ext.resume = _exit_after_deadline_while_ext_takes_lock  # type: ignore[method-assign]
    ok_c, tel_c = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=[h_exit_ext],
        drain_deadline=time.monotonic() + 10.0,
    )
    assert ok_c is False
    assert tel_c is not None
    assert tel_c.external_flock_held is True
    assert tel_c.external_flock_holder == "pid=666666 cmd=ext_holder"
    assert tel_c.external_flock_holder_ownership == "external"
    with agent._state_lock:  # noqa: SLF001
        assert agent._cached_flock_holder_info is not None  # noqa: SLF001
        assert agent._cached_flock_holder_info.pid == 666666  # noqa: SLF001

    # (d1) Single ancestor walk per inversion probe (no redundant read_process_ppid_pgid walks).
    h_walk = mock_exec.launch(ExecutionSpec(job_id="cpu-single-walk", cmd=["pytest"], pausable=True))
    j_walk = _make_job("cpu-single-walk", profile=Profile.CPU, pausable=True)
    e_walk = _ActiveJob(job=j_walk, fencing_token=1, handle=h_walk, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_walk.job_id] = e_walk  # noqa: SLF001
        agent._invalidate_flock_holder_cache_locked()  # noqa: SLF001
    assert agent._pause_entry(e_walk, reason="strict") is True  # noqa: SLF001

    walk_calls: list[int] = []

    def _spy_ppid_pgid(pid: int, *, timeout_sec: float = 0.5) -> tuple[int | None, int | None]:
        walk_calls.append(pid)
        if pid == 91003:
            return 91002, 91003
        if pid == 91002:
            return h_walk.pid, 91002
        return 1, 1

    monkeypatch.setattr(ll, "read_process_ppid_pgid", _spy_ppid_pgid)
    flock_state["busy"] = True
    flock_state["info"] = ll.ExternalFlockHolderInfo(
        summary="pid=91003 cmd=sub_gc",
        pid=91003,
        cmd="sub_gc",
        ownership="external",
        holder_pids=(91003,),
    )
    orig_res_walk = h_walk.resume

    def _release_walk_on_resume() -> bool:
        ok = orig_res_walk()
        if ok:
            flock_state["busy"] = False
        return ok

    h_walk.resume = _release_walk_on_resume  # type: ignore[method-assign]
    paused_walk: list[Any] = [h_walk]
    ok_d1, tel_d1 = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=paused_walk,
        drain_deadline=time.monotonic() + 5.0,
    )
    assert ok_d1 is True
    assert tel_d1 is not None and tel_d1.external_flock_held is False
    # Exactly one ancestor walk (91003 -> 91002 -> h_walk.pid), zero duplicate walks!
    assert walk_calls == [91003, 91002]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs.pop(j_walk.job_id, None)  # noqa: SLF001
    h_walk.finish()

    # (d2) Async freshness guard: older slow async probe cannot overwrite newer sync probe OR invalidation.
    async_started = threading.Event()
    async_release = threading.Event()
    probe_mode = {"sync_next": False}

    def _racy_probe(lock_path_str: str, *, timeout_sec: float | None = None) -> ll.ExternalFlockHolderInfo | None:
        if not probe_mode["sync_next"]:
            async_started.set()
            async_release.wait(timeout=3.0)
            return ll.ExternalFlockHolderInfo(
                summary="pid=111111 cmd=stale_async",
                pid=111111,
                cmd="stale_async",
                ownership="external",
                holder_pids=(111111,),
            )
        return ll.ExternalFlockHolderInfo(
            summary="pid=222222 cmd=fresh_sync",
            pid=222222,
            cmd="fresh_sync",
            ownership="external",
            holder_pids=(222222,),
        )

    orig_probe_info = agent._probe_flock_holder_info  # noqa: SLF001
    monkeypatch.setattr(agent, "_probe_flock_holder_info", _racy_probe)
    with agent._state_lock:  # noqa: SLF001
        agent._invalidate_flock_holder_cache_locked()  # noqa: SLF001
    agent._schedule_flock_holder_refresh_async(str(lock_file))  # noqa: SLF001
    assert async_started.wait(timeout=2.0)

    # Newer sync probe finishes BEFORE the older async probe returns.
    probe_mode["sync_next"] = True
    sync_info, _ = agent._probe_flock_holder_info_fresh(str(lock_file))  # noqa: SLF001
    assert sync_info is not None and sync_info.pid == 222222
    async_release.set()
    _wait_until(lambda: not agent._flock_holder_refreshing, timeout=2.0)  # noqa: SLF001
    with agent._state_lock:  # noqa: SLF001
        assert agent._cached_flock_holder_info is not None  # noqa: SLF001
        assert agent._cached_flock_holder_info.pid == 222222  # noqa: SLF001

    # Cache invalidation while an older async probe is in flight must NOT be overwritten.
    async_started.clear()
    async_release.clear()
    probe_mode["sync_next"] = False
    with agent._state_lock:  # noqa: SLF001
        agent._invalidate_flock_holder_cache_locked()  # noqa: SLF001
    agent._schedule_flock_holder_refresh_async(str(lock_file))  # noqa: SLF001
    assert async_started.wait(timeout=2.0)
    with agent._state_lock:  # noqa: SLF001
        agent._invalidate_flock_holder_cache_locked()  # noqa: SLF001
    async_release.set()
    _wait_until(lambda: not agent._flock_holder_refreshing, timeout=2.0)  # noqa: SLF001
    with agent._state_lock:  # noqa: SLF001
        assert agent._cached_flock_holder_info is None  # noqa: SLF001
    monkeypatch.setattr(agent, "_probe_flock_holder_info", orig_probe_info)

    # (e) pressure_paused under _kernel_memory_critical=True is NEVER auto-resumed
    #     (both directly via _resume_entry_if_eligible TOCTOU guard and via _wait_for_strict_quiescence).
    h_crit = mock_exec.launch(ExecutionSpec(job_id="cpu-crit-press", cmd=["pytest"], pausable=True))
    j_crit = _make_job("cpu-crit-press", profile=Profile.CPU, pausable=True)
    e_crit = _ActiveJob(job=j_crit, fencing_token=1, handle=h_crit, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_crit.job_id] = e_crit  # noqa: SLF001
        agent._kernel_memory_critical = True  # noqa: SLF001
    assert agent._pause_entry(e_crit, reason="pressure") is True  # noqa: SLF001
    assert agent._pause_entry(e_crit, reason="strict") is True  # noqa: SLF001
    assert (
        agent._resume_entry_if_eligible(  # noqa: SLF001
            e_crit,
            clear_strict=True,
            clear_preempt=True,
            clear_pressure=True,
            allow_during_strict_quiesce=True,
        )
        is False
    )
    assert e_crit.pressure_paused is True and e_crit.strict_paused is True
    assert h_crit.is_paused is True and h_crit.resume_calls == 0

    flock_state["busy"] = True
    flock_state["info"] = ll.ExternalFlockHolderInfo(
        summary=f"pid={h_crit.pid} cmd=python3",
        pid=h_crit.pid,
        cmd="python3",
        ownership="external",
        holder_pids=(h_crit.pid,),
    )
    ok_e, tel_e = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=[h_crit],
        drain_deadline=time.monotonic() + 5.0,
    )
    assert ok_e is False
    assert h_crit.is_paused is True and h_crit.resume_calls == 0
    assert tel_e is not None and tel_e.external_flock_holder_ownership == "managed_paused"
    with agent._state_lock:  # noqa: SLF001
        agent._kernel_memory_critical = False  # noqa: SLF001
        agent._active_jobs.pop(j_crit.job_id, None)  # noqa: SLF001
    h_crit.finish()

    # (g) paused_handles=None never re-pauses a resumed job into an untracked strict_paused orphan.
    h_untr = mock_exec.launch(ExecutionSpec(job_id="cpu-untracked", cmd=["pytest"], pausable=True))
    j_untr = _make_job("cpu-untracked", profile=Profile.CPU, pausable=True)
    e_untr = _ActiveJob(job=j_untr, fencing_token=1, handle=h_untr, phase="running")  # type: ignore[arg-type]
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs[j_untr.job_id] = e_untr  # noqa: SLF001
    assert agent._pause_entry(e_untr, reason="strict") is True  # noqa: SLF001
    flock_state["busy"] = True
    flock_state["info"] = ll.ExternalFlockHolderInfo(
        summary=f"pid={h_untr.pid} cmd=python3",
        pid=h_untr.pid,
        cmd="python3",
        ownership="external",
        holder_pids=(h_untr.pid,),
    )
    orig_res_untr = h_untr.resume

    def _rel_keep_untr() -> bool:
        ok = orig_res_untr()
        if ok:
            flock_state["busy"] = False
        return ok

    h_untr.resume = _rel_keep_untr  # type: ignore[method-assign]
    ok_g, _tel_g = agent._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=2.0,
        paused_handles=None,
        drain_deadline=time.monotonic() + 0.3,
    )
    assert ok_g is False
    assert h_untr.resume_calls == 1
    assert h_untr.pause_calls == 1  # initial pause only; never re-paused untracked!
    assert h_untr.is_paused is False and e_untr.strict_paused is False
    with agent._state_lock:  # noqa: SLF001
        agent._active_jobs.pop(j_untr.job_id, None)  # noqa: SLF001
    h_untr.finish()


def test_fs_f3q3_real_subsession_grandchild_excluded_zero_extra_subprocesses_and_agent_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fs-f3q3: real setsid() grandchild of a managed mem_heavy job is excluded via single-ps ppid walk with 0 extra subprocesses, while an unmanaged same-binary process is still caught."""
    import dataclasses
    import subprocess as sp_mod
    import fast_worker.telemetry as tel_mod
    from fast_worker.agent import _ActiveJob
    from fast_worker.executor import JobExecutor
    from fast_worker.telemetry import create_telemetry_probe

    def _wait_text(path: Path, timeout: float = 10.0) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if path.exists():
                txt = path.read_text(encoding="utf-8").strip()
                if txt:
                    return txt
            time.sleep(0.02)
        raise AssertionError(f"timed out waiting for {path}")

    real_probe = create_telemetry_probe(enable_ioreport=False)
    executor = JobExecutor()
    ready_gc = tmp_path / "f3q3_gc.txt"
    ready_ext = tmp_path / "f3q3_ext.txt"

    # Managed mem_heavy job spawns a child which spawns a setsid() grandchild (distinct PGID!).
    parent_code = (
        "import subprocess, sys; "
        "gc = subprocess.Popen([sys.executable, '-c', "
        "\"import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {os.getpgrp()}', encoding='utf-8'); "
        "time.sleep(30)\", sys.argv[1]], start_new_session=True); "
        "gc.wait()"
    )
    ext_code = (
        "import os, pathlib, sys, time; "
        "pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {os.getpgrp()}', encoding='utf-8'); "
        "time.sleep(30)"
    )

    h_managed = executor.launch(
        ExecutionSpec(
            job_id="mem-lake-f3q3",
            cmd=[sys.executable, "-c", parent_code, str(ready_gc)],
            log_path=str(tmp_path / "managed_f3q3.log"),
        )
    )
    ext_proc = sp_mod.Popen(
        [sys.executable, "-c", ext_code, str(ready_ext)],
        start_new_session=True,
    )
    try:
        gc_pid_s, gc_pgid_s = _wait_text(ready_gc).split()
        gc_pid, gc_pgid = int(gc_pid_s), int(gc_pgid_s)
        ext_pid_s, ext_pgid_s = _wait_text(ready_ext).split()
        ext_pid, ext_pgid = int(ext_pid_s), int(ext_pgid_s)

        assert gc_pid != h_managed.pid
        assert gc_pgid != h_managed.pgid
        assert ext_pid != h_managed.pid and ext_pgid != h_managed.pgid

        # Wrap real_probe so it returns real OS (pid, ppid, pgid) rows with deterministic high CPU on
        # our two test processes, plus a healthy sample_burden and subprocess-spawn counter.
        base_sample = HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=32.0,
            total_mem_gb=48.0,
            swap_used_mib=0.0,
            swap_total_mib=4096.0,
            swap_free_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            cpu_load_1m=1.0,
            cpu_util_pct=15.0,
            agx_device_util_pct=0.0,
            gpu_cltm_clamped_frac=0.0,
        )
        mid_scan_hook: list[Callable[[], None]] = []

        class _LivePidTableProbe:
            agx_perf_min_interval_sec = 0.0

            def probe_hardware(self) -> HostHardwareProfile:
                return FakeProbe().probe_hardware()

            def sample_burden(self) -> HostBurdenSample:
                return base_sample

            def list_processes(self) -> list[ProcessInfo]:
                procs = real_probe.list_processes()
                if mid_scan_hook:
                    mid_scan_hook.pop(0)()
                out: list[ProcessInfo] = []
                for p in procs:
                    if p.pid in (gc_pid, ext_pid, h_managed.pid):
                        out.append(dataclasses.replace(p, cpu_pct=95.0))
                    else:
                        # Keep unrelated host processes quiet so assertions isolate gc_pid vs ext_pid.
                        out.append(dataclasses.replace(p, cpu_pct=0.0))
                return out

        agent = WorkerAgent(
            FakeCoordinatorClient(),  # type: ignore[arg-type]
            AgentConfig(
                state_dir=tmp_path / "agent_f3q3",
                node_id="node-f3q3",
                legacy_gpu_lock_path=None,
                auto_scan_weights=False,
                enable_kernel_events=False,
            ),
            probe=_LivePidTableProbe(),  # type: ignore[arg-type]
            executor=executor,
        )
        j_managed = _make_job("mem-lake-f3q3", profile=Profile.MEM_HEAVY)
        e_managed = _ActiveJob(job=j_managed, fencing_token=1, handle=h_managed, phase="running")
        with agent._state_lock:  # noqa: SLF001
            agent._active_jobs[j_managed.job_id] = e_managed  # noqa: SLF001

        # 1. Disable snapshot_detached_ids to prove the single-ps in-memory ppid walk alone excludes gc_pid
        #    with zero extra subprocesses beyond list_processes()'s single ps call (or 0 on Linux /proc).
        orig_snap_det = h_managed.snapshot_detached_ids
        monkeypatch.setattr(h_managed, "snapshot_detached_ids", lambda: (set(), set()))

        ps_calls: list[list[str]] = []
        orig_check_output = tel_mod.subprocess.check_output

        def _counting_check_output(cmd: Any, *args: Any, **kwargs: Any) -> Any:
            ps_calls.append(list(cmd) if isinstance(cmd, (list, tuple)) else [str(cmd)])
            return orig_check_output(cmd, *args, **kwargs)

        monkeypatch.setattr(tel_mod.subprocess, "check_output", _counting_check_output)

        assessment, tel = agent._sample_and_assess_burden(force_quiescence_scan=True)  # noqa: SLF001
        assert len(ps_calls) <= 1, f"expected <=1 single ps call, saw {ps_calls!r}"
        contender_pids = [c.pid for c in assessment.quiescence.contenders]
        assert gc_pid not in contender_pids
        assert h_managed.pid not in contender_pids
        # Independent unmanaged process with exact same python binary (and ppid == self_pid!) MUST be caught.
        assert contender_pids == [ext_pid]
        assert tel.external_contenders == 1

        # 2. Terminate unmanaged external process -> managed mem_heavy job + setsid grandchild yield 0 contenders!
        try:
            os.killpg(ext_proc.pid, signal.SIGKILL)
        except OSError:
            pass
        ext_proc.wait(timeout=5.0)
        ext_proc = None  # type: ignore[assignment]

        ps_calls.clear()
        assessment_clean, tel_clean = agent._sample_and_assess_burden(force_quiescence_scan=True)  # noqa: SLF001
        assert len(ps_calls) <= 1
        assert assessment_clean.quiescence.quiescent is True
        assert assessment_clean.quiescence.contender_count == 0
        assert assessment_clean.burden_state == "busy_managed"
        assert tel_clean.external_contenders == 0

        # 3. _snapshot_managed_state(exclude_job_id=...) excludes job from counts while KEEPING live PID/PGID
        #    in managed_pids/managed_pgids, and filters out self_pid, self_pgid, and <=1 sentinels.
        monkeypatch.setattr(h_managed, "snapshot_detached_ids", orig_snap_det)
        snap_excl = agent._snapshot_managed_state(exclude_job_id=j_managed.job_id)  # noqa: SLF001
        assert snap_excl["active_jobs"] == 0
        assert snap_excl["active_mem"] == 0
        assert h_managed.pid in snap_excl["managed_pids"]
        assert h_managed.pgid in snap_excl["managed_pgids"]

        self_pid = os.getpid()
        self_pgid = os.getpgrp()

        class _DirtyHandle:
            pid = self_pid
            pgid = self_pgid
            is_running = True
            is_paused = False
            paused_gpu_uma_mib = 0.0

            def snapshot_detached_ids(self) -> tuple[set[int], set[int]]:
                return {self_pid, 0, 1, -2}, {self_pgid, 0, 1, -3}

        j_dirty = _make_job("cpu-dirty-ids", profile=Profile.CPU)
        pf_pid = self_pid + 333333
        launch_pid = self_pid + 333334
        with agent._state_lock:  # noqa: SLF001
            agent._active_jobs[j_dirty.job_id] = _ActiveJob(  # noqa: SLF001
                job=j_dirty,
                fencing_token=1,
                handle=_DirtyHandle(),  # type: ignore[arg-type]
                phase="running",
                preflight_pid=pf_pid,
                preflight_pgid=pf_pid,
            )
        assert executor.snapshot_launching_ids() == (set(), set())
        with executor._launching_lock:  # noqa: SLF001
            executor._launching_pids.add(launch_pid)  # noqa: SLF001
        try:
            snap_dirty = agent._snapshot_managed_state()  # noqa: SLF001
        finally:
            with executor._launching_lock:  # noqa: SLF001
                executor._launching_pids.discard(launch_pid)  # noqa: SLF001
        assert self_pid not in snap_dirty["managed_pids"]
        assert self_pgid not in snap_dirty["managed_pgids"]
        assert pf_pid in snap_dirty["managed_pids"] and pf_pid in snap_dirty["managed_pgids"]
        assert launch_pid in snap_dirty["managed_pids"] and launch_pid in snap_dirty["managed_pgids"]
        assert all(p > 1 for p in snap_dirty["managed_pids"])
        assert all(g > 1 for g in snap_dirty["managed_pgids"])

        # 4. Mid-scan launch race: job registers into _active_jobs DURING list_processes() ->
        #    managed_ids_refresh still excludes both the job root and its setsid() grandchild.
        with agent._state_lock:  # noqa: SLF001
            agent._active_jobs.clear()  # noqa: SLF001

        def _register_mid_scan() -> None:
            with agent._state_lock:  # noqa: SLF001
                agent._active_jobs[j_managed.job_id] = e_managed  # noqa: SLF001

        mid_scan_hook.append(_register_mid_scan)
        assessment_mid, tel_mid = agent._sample_and_assess_burden(force_quiescence_scan=True)  # noqa: SLF001
        assert assessment_mid.quiescence.contender_count == 0
        assert tel_mid.external_contenders == 0
    finally:
        if ext_proc is not None:
            try:
                os.killpg(ext_proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                ext_proc.wait(timeout=5.0)
            except Exception:
                pass
        h_managed.cancel("cleanup")
        h_managed.wait(timeout=5.0)
        close_fn = getattr(real_probe, "close", None)
        if callable(close_fn):
            close_fn()


def test_agent_local_update_drain_race_guard_and_operator_undrain_isolation(
    tmp_path: Path,
) -> None:
    """Local --auto-update drain finishes active job untouched, blocks new claims, resists operator undrain, and guards _claim_in_flight."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    j1 = _make_job("upd-job-1", profile=Profile.CPU, fencing_token=1)
    j2 = _make_job("upd-job-2", profile=Profile.CPU, fencing_token=2)
    queue_jobs: list[JobRecord] = [j1, j2]
    allow_j2 = threading.Event()
    claim_lock = threading.Lock()

    def _claim_handler(
        node_id: str,
        lease_ttl_sec: float,
        telemetry: NodeTelemetry | None,
    ) -> ClaimResult:
        del node_id, lease_ttl_sec, telemetry
        with claim_lock:
            if queue_jobs and (queue_jobs[0].job_id == "upd-job-1" or allow_j2.is_set()):
                return ClaimResult(job=queue_jobs.pop(0))
        return ClaimResult(job=None, retry_after_sec=0.02)

    client.claim_handler = _claim_handler

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "agent_upd_drain",
            node_id="m4-upd-test",
            claim_poll_sec=0.02,
            burden_interval_sec=0.05,
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,
    )

    try:
        agent.start()
        _wait_until(lambda: "upd-job-1" in mock_exec.handles, message="upd-job-1 did not start")
        h1 = mock_exec.handles["upd-job-1"]

        # Arm local auto-update drain while job 1 is running; allow job 2 in queue.
        assert agent.begin_update_drain() is True
        assert agent.begin_update_drain() is False  # idempotent
        allow_j2.set()

        assert agent.is_update_draining is True
        assert agent.is_idle_for_update() is False
        assert h1.cancel_reasons == []
        assert h1.pause_calls == 0

        # Heartbeat reports DRAINING locally.
        _wait_until(
            lambda: any(
                tel is not None and tel.burden_state == BurdenState.DRAINING
                for _nid, tel in client.node_heartbeats
            ),
            message="expected DRAINING heartbeat while update-draining",
        )

        # Operator undrain (rec.config.drain=False) MUST NOT clear local _update_draining!
        undrain_rec = NodeRecord(
            node_id="m4-upd-test",
            caps=NodeCapabilities(),
            config=NodeConfig(drain=False),
        )
        agent._apply_node_record(undrain_rec)  # noqa: SLF001
        assert agent.is_update_draining is True

        # Wait briefly and confirm job 2 is NOT claimed while update drain is active.
        time.sleep(0.12)
        assert "upd-job-2" not in mock_exec.handles
        assert agent.is_idle_for_update() is False

        # Finish job 1 -> agent becomes idle for update without claiming job 2.
        h1.finish()
        _wait_until(
            lambda: agent.is_idle_for_update(),
            message="agent did not become idle for update after job 1 completed",
        )
        assert "upd-job-2" not in mock_exec.handles
        assert len(client.completions) == 1
        assert client.completions[0]["job_id"] == "upd-job-1"
        assert client.completions[0]["state"] == str(JobState.SUCCEEDED)

        # Cancel update drain (e.g. symlink reverted) -> immediately claims and completes job 2!
        assert agent.cancel_update_drain() is True
        assert agent.cancel_update_drain() is False
        assert agent.is_update_draining is False
        assert agent.is_idle_for_update() is False
        _wait_until(lambda: "upd-job-2" in mock_exec.handles, message="upd-job-2 did not start after cancel")
        mock_exec.handles["upd-job-2"].finish()
        _wait_until(lambda: len(client.completions) == 2, message="upd-job-2 did not complete")
        assert client.completions[1]["job_id"] == "upd-job-2"
    finally:
        agent.shutdown(grace_sec=1.0)

    # Subtest B: _claim_in_flight race guard — begin_update_drain() during in-flight claim_job RPC
    # holds is_idle_for_update()==False until the returned job is released unspawned!
    client_race = FakeCoordinatorClient()
    mock_exec_race = MockExecutor()
    j_race = _make_job("race-job", profile=Profile.CPU, fencing_token=9)
    claim_entered = threading.Event()
    release_claim = threading.Event()
    returned_once = {"done": False}

    def _blocking_claim(
        node_id: str,
        lease_ttl_sec: float,
        telemetry: NodeTelemetry | None,
    ) -> ClaimResult:
        del node_id, lease_ttl_sec, telemetry
        if not returned_once["done"]:
            returned_once["done"] = True
            claim_entered.set()
            release_claim.wait(timeout=5.0)
            return ClaimResult(job=j_race)
        return ClaimResult(job=None, retry_after_sec=0.05)

    client_race.claim_handler = _blocking_claim
    agent_race = WorkerAgent(
        client_race,
        AgentConfig(
            state_dir=tmp_path / "agent_upd_race",
            node_id="m4-upd-race",
            claim_poll_sec=0.02,
            burden_interval_sec=0.1,
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=mock_exec_race,
    )
    try:
        agent_race.start()
        assert claim_entered.wait(timeout=3.0), "claim_job was never entered"

        # Arm update drain while claim_job RPC is blocked in-flight!
        assert agent_race.begin_update_drain() is True
        assert agent_race.is_idle_for_update() is False

        # Unblock claim_job returning j_race -> MUST release unspawned, NEVER spawn!
        release_claim.set()
        _wait_until(
            lambda: agent_race.is_idle_for_update(),
            message="agent did not become idle after releasing in-flight claimed job",
        )
        assert "race-job" not in mock_exec_race.handles
        assert any(
            jid == "race-job" and reason == "update_drain"
            for jid, _nid, _tok, reason in client_race.releases
        ), f"Expected update_drain release, got {client_race.releases}"
    finally:
        release_claim.set()
        agent_race.shutdown(grace_sec=1.0)


def test_safe_complete_job_retries_transient_errors_and_never_retries_permanent_errors(
    tmp_path: Path,
) -> None:
    """_safe_complete_job retries transport/5xx errors across coordinator re-execs and fails fast on 4xx/FencingAbort."""
    from fast_worker.agent import _ActiveJob
    from fast_worker.client import CoordinatorUnreachableError
    from fast_worker.protocol import AuthError, FastWorkerError

    client = FakeCoordinatorClient()
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "agent_complete_retry",
            node_id="m5-retry-test",
            lease_ttl_sec=10.0,
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=MockExecutor(),
    )
    # Use short sleeps so unit tests run in milliseconds while preserving retry semantics.
    agent._complete_retry_initial_sleep_sec = 0.01  # type: ignore[attr-defined]  # noqa: SLF001
    agent._complete_retry_max_sleep_sec = 0.02  # type: ignore[attr-defined]  # noqa: SLF001
    agent._complete_retry_budget_sec = 2.0  # type: ignore[attr-defined]  # noqa: SLF001

    def _mk_entry(jid: str) -> _ActiveJob:
        return _ActiveJob(job=_make_job(jid, profile=Profile.CPU, fencing_token=3), fencing_token=3)

    # 1. Transient errors (ConnectionRefused, CoordinatorUnreachable, Timeout, 503) retry and succeed!
    transient_plan: list[BaseException | None] = [
        ConnectionRefusedError("coordinator re-execing"),
        CoordinatorUnreachableError("connection refused"),
        TimeoutError("socket timeout"),
        FastWorkerError("service unavailable", status_code=503),
        None,
    ]
    attempts = {"n": 0}
    orig_complete = client.complete_job

    def _flaky_complete(*args: Any, **kwargs: Any) -> JobRecord:
        idx = attempts["n"]
        attempts["n"] += 1
        err = transient_plan[idx] if idx < len(transient_plan) else None
        if err is not None:
            raise err
        return orig_complete(*args, **kwargs)

    client.complete_job = _flaky_complete  # type: ignore[method-assign]
    entry_ok = _mk_entry("job-transient-ok")
    agent._safe_complete_job(  # noqa: SLF001
        entry_ok,
        state=JobState.SUCCEEDED,
        exit_code=0,
        failure_reason=None,
        receipt=JobReceipt(),
        artifact_ids=[],
    )
    assert attempts["n"] == 5
    assert entry_ok.fencing_aborted is False
    assert len(client.completions) == 1
    assert client.completions[0]["job_id"] == "job-transient-ok"

    # 2. Permanent / 4xx / FencingAbort errors MUST NOT retry (strictly 1 attempt each).
    permanent_cases: list[tuple[str, BaseException, bool]] = [
        ("job-fencing", FencingAbortError("stale fencing token"), True),
        ("job-404", NotFoundError("job not found"), False),
        ("job-400", ValidationError("bad receipt"), False),
        ("job-401", AuthError("bad token"), False),
        ("job-422", FastWorkerError("unprocessable", status_code=422), False),
    ]
    for jid, perm_exc, expect_fenced in permanent_cases:
        calls = {"n": 0}

        def _raise_perm(*args: Any, _exc: BaseException = perm_exc, _calls: dict[str, int] = calls, **kwargs: Any) -> JobRecord:
            del args, kwargs
            _calls["n"] += 1
            raise _exc

        client.complete_job = _raise_perm  # type: ignore[method-assign]
        ent = _mk_entry(jid)
        t0 = time.monotonic()
        agent._safe_complete_job(  # noqa: SLF001
            ent,
            state=JobState.SUCCEEDED,
            exit_code=0,
            failure_reason=None,
            receipt=JobReceipt(),
            artifact_ids=[],
        )
        elapsed = time.monotonic() - t0
        assert calls["n"] == 1, f"{jid} retried unexpectedly ({calls['n']} calls)"
        assert elapsed < 0.2, f"{jid} slept unexpectedly ({elapsed:.2f}s)"
        assert ent.fencing_aborted is expect_fenced

    # 3. Exhausted transient budget returns cleanly without hanging or raising.
    agent._complete_retry_budget_sec = 0.05  # type: ignore[attr-defined]  # noqa: SLF001
    always_fail_calls = {"n": 0}

    def _always_503(*args: Any, **kwargs: Any) -> JobRecord:
        del args, kwargs
        always_fail_calls["n"] += 1
        raise CoordinatorUnreachableError("still restarting")

    client.complete_job = _always_503  # type: ignore[method-assign]
    ent_exhaust = _mk_entry("job-exhaust")
    agent._safe_complete_job(  # noqa: SLF001
        ent_exhaust,
        state=JobState.SUCCEEDED,
        exit_code=0,
        failure_reason=None,
        receipt=JobReceipt(),
        artifact_ids=[],
    )
    assert always_fail_calls["n"] >= 2
    assert ent_exhaust.fencing_aborted is False


def test_agent_update_drain_resumes_preempt_paused_gpu_pausable_job(tmp_path: Path) -> None:
    """P1 regression (fs-jxyc): update/operator drain resumes preempt-paused gpu_pausable jobs instead of deadlocking."""
    client = FakeCoordinatorClient()
    probe = FakeProbe()
    mock_exec = MockExecutor()

    gpu_job = _make_job(
        "gpu-pausable-drain-1",
        profile=Profile.GPU,
        gpu_pausable=True,
        fencing_token=1,
    )
    dispatched = {"done": False}
    client.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=gpu_job)
        if not dispatched["done"] and not dispatched.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.02)
    )

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "agent_gpu_drain",
            node_id="m4-gpu-drain-test",
            claim_poll_sec=0.5,
            burden_interval_sec=0.05,
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,
    )

    try:
        agent.start()
        _wait_until(
            lambda: (
                "gpu-pausable-drain-1" in mock_exec.handles
                and "gpu-pausable-drain-1" in agent._active_jobs  # noqa: SLF001
                and agent._active_jobs["gpu-pausable-drain-1"].handle is not None  # noqa: SLF001
            ),
            message="gpu_pausable job did not start",
        )
        handle = mock_exec.handles["gpu-pausable-drain-1"]
        with agent._state_lock:  # noqa: SLF001
            entry = agent._active_jobs["gpu-pausable-drain-1"]  # noqa: SLF001

        # Keep a higher-priority GPU waiter queued so normal _sync_gpu_pause_preemption holds the job paused.
        urgent_waiter = replace(
            _make_job("gpu-urgent-waiter", profile=Profile.GPU, priority=-5, fencing_token=2),
            state=JobState.QUEUED,
        )
        with client.lock:
            client.jobs[urgent_waiter.job_id] = urgent_waiter

        # Simulate cooperative preemption pause of the gpu_pausable job for the urgent waiter.
        assert agent._pause_entry(entry, reason="preempt") is True  # noqa: SLF001
        assert handle.is_paused is True
        assert entry.preempt_paused is True

        # Arm local auto-update drain -> MUST immediately resume the preempt-paused GPU job!
        t_drain = time.monotonic()
        assert agent.begin_update_drain() is True
        assert handle.is_paused is False and handle.resume_calls >= 1
        assert (time.monotonic() - t_drain) < 0.3
        assert entry.preempt_paused is False
        assert agent.is_idle_for_update() is False

        # Once resumed job finishes, agent reaches is_idle_for_update() == True cleanly.
        handle.finish()
        _wait_until(
            lambda: agent.is_idle_for_update(),
            timeout=2.0,
            message="agent did not reach is_idle_for_update() after resumed GPU job finished",
        )
        assert len(client.completions) == 1
        assert client.completions[0]["job_id"] == "gpu-pausable-drain-1"
        assert client.completions[0]["state"] == str(JobState.SUCCEEDED)
    finally:
        agent.shutdown(grace_sec=1.0)

    # Subtest B: A preempt-paused GPU job waiting behind an active urgent GPU job resumes once the
    # urgent job finishes during update drain!
    client2 = FakeCoordinatorClient()
    mock_exec2 = MockExecutor()
    j_low = _make_job("gpu-low-paused", profile=Profile.GPU, gpu_pausable=True, priority=0, fencing_token=1)
    j_high = _make_job("gpu-high-active", profile=Profile.GPU, gpu_pausable=False, priority=-5, fencing_token=2)
    j_high_queued = replace(j_high, state=JobState.QUEUED)
    queue2 = [j_low, j_high]
    allow_high = threading.Event()
    qlock2 = threading.Lock()

    def _claim2(n: str, ttl: float, tel: NodeTelemetry | None) -> ClaimResult:
        del n, ttl, tel
        with qlock2:
            if queue2 and (queue2[0].job_id == "gpu-low-paused" or allow_high.is_set()):
                claimed = queue2.pop(0)
                if claimed.job_id == "gpu-high-active":
                    with client2.lock:
                        client2.jobs.pop("gpu-high-active", None)
                return ClaimResult(job=claimed)
        return ClaimResult(job=None, retry_after_sec=0.02)

    client2.claim_handler = _claim2
    agent2 = WorkerAgent(
        client2,
        AgentConfig(
            state_dir=tmp_path / "agent_gpu_drain_pair",
            node_id="m4-gpu-drain-pair",
            claim_poll_sec=0.02,
            burden_interval_sec=0.05,
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=mock_exec2,
    )
    try:
        agent2.start()
        _wait_until(
            lambda: (
                "gpu-low-paused" in mock_exec2.handles
                and "gpu-low-paused" in agent2._active_jobs  # noqa: SLF001
                and agent2._active_jobs["gpu-low-paused"].handle is not None  # noqa: SLF001
            )
        )
        h_low = mock_exec2.handles["gpu-low-paused"]
        with agent2._state_lock:  # noqa: SLF001
            e_low = agent2._active_jobs["gpu-low-paused"]  # noqa: SLF001
        with client2.lock:
            client2.jobs["gpu-high-active"] = j_high_queued
        assert agent2._pause_entry(e_low, reason="preempt") is True  # noqa: SLF001
        allow_high.set()
        _wait_until(
            lambda: (
                "gpu-high-active" in mock_exec2.handles
                and "gpu-high-active" in agent2._active_jobs  # noqa: SLF001
                and agent2._active_jobs["gpu-high-active"].handle is not None  # noqa: SLF001
            )
        )
        h_high = mock_exec2.handles["gpu-high-active"]

        # Enter update drain while gpu-high-active holds GPU slot and gpu-low-paused is preempt_paused.
        assert agent2.begin_update_drain() is True
        assert h_low.is_paused is True  # cannot resume while gpu-high-active still runs

        # Finish gpu-high-active -> gpu-low-paused MUST auto-resume and drain to idle!
        h_high.finish()
        _wait_until(
            lambda: h_low.is_paused is False and h_low.resume_calls >= 1,
            timeout=2.0,
            message="gpu-low-paused did not resume after gpu-high-active finished during drain",
        )
        h_low.finish()
        _wait_until(lambda: agent2.is_idle_for_update(), timeout=2.0)
        assert {c["job_id"] for c in client2.completions} == {"gpu-low-paused", "gpu-high-active"}
    finally:
        agent2.shutdown(grace_sec=1.0)


def test_agent_shutdown_interrupts_safe_complete_job_retry_loop_promptly(tmp_path: Path) -> None:
    """P1 regression (fs-jxyc): agent.shutdown(grace_sec=0.0) interrupts _safe_complete_job retries in < 1.0s while graceful shutdown preserves retries within grace."""
    from fast_worker.client import CoordinatorUnreachableError

    # 1. Immediate shutdown(grace_sec=0.0) aborts a 5.0s retry loop in < 1.0s!
    client = FakeCoordinatorClient()
    mock_exec = MockExecutor()
    job1 = _make_job("retry-abort-job", profile=Profile.CPU, fencing_token=1)
    sent1 = {"done": False}
    client.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job1)
        if not sent1["done"] and not sent1.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )

    first_attempt_seen = threading.Event()
    attempt_count = {"n": 0}

    def _unreachable_complete(*args: Any, **kwargs: Any) -> JobRecord:
        del args, kwargs
        attempt_count["n"] += 1
        first_attempt_seen.set()
        raise CoordinatorUnreachableError("coordinator down")

    client.complete_job = _unreachable_complete  # type: ignore[method-assign]

    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "agent_shutdown_retry",
            node_id="m5-shutdown-retry",
            claim_poll_sec=0.02,
            burden_interval_sec=0.1,
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=mock_exec,
    )
    agent._complete_retry_budget_sec = 5.0  # type: ignore[attr-defined]  # noqa: SLF001
    agent._complete_retry_initial_sleep_sec = 0.5  # type: ignore[attr-defined]  # noqa: SLF001
    agent._complete_retry_max_sleep_sec = 1.0  # type: ignore[attr-defined]  # noqa: SLF001

    try:
        agent.start()
        _wait_until(lambda: "retry-abort-job" in mock_exec.handles)
        mock_exec.handles["retry-abort-job"].finish()
        assert first_attempt_seen.wait(timeout=3.0), "complete_job attempt 1 never started"

        t0 = time.monotonic()
        agent.shutdown(grace_sec=0.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"shutdown(grace_sec=0.0) stalled for {elapsed:.2f}s waiting on retry loop"
        assert attempt_count["n"] >= 1
    finally:
        agent.shutdown(grace_sec=0.0)

    # 2. Graceful shutdown(grace_sec=1.5) still allows completion retries during grace and delivers receipt on recovery!
    client2 = FakeCoordinatorClient()
    mock_exec2 = MockExecutor()
    job2 = _make_job("retry-grace-job", profile=Profile.CPU, fencing_token=1)
    sent2 = {"done": False}
    client2.claim_handler = lambda n, ttl, tel: (
        ClaimResult(job=job2)
        if not sent2["done"] and not sent2.__setitem__("done", True)
        else ClaimResult(job=None, retry_after_sec=0.05)
    )

    first_attempt2 = threading.Event()
    calls2 = {"n": 0}
    orig_complete2 = client2.complete_job

    def _recover_on_third(*args: Any, **kwargs: Any) -> JobRecord:
        calls2["n"] += 1
        first_attempt2.set()
        if calls2["n"] < 3:
            raise CoordinatorUnreachableError("brief coordinator restart")
        return orig_complete2(*args, **kwargs)

    client2.complete_job = _recover_on_third  # type: ignore[method-assign]
    agent2 = WorkerAgent(
        client2,
        AgentConfig(
            state_dir=tmp_path / "agent_shutdown_grace_retry",
            node_id="m5-shutdown-grace",
            claim_poll_sec=0.02,
            burden_interval_sec=0.1,
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=FakeProbe(),
        executor=mock_exec2,
    )
    agent2._complete_retry_budget_sec = 5.0  # type: ignore[attr-defined]  # noqa: SLF001
    agent2._complete_retry_initial_sleep_sec = 0.03  # type: ignore[attr-defined]  # noqa: SLF001
    agent2._complete_retry_max_sleep_sec = 0.06  # type: ignore[attr-defined]  # noqa: SLF001
    try:
        agent2.start()
        _wait_until(lambda: "retry-grace-job" in mock_exec2.handles)
        mock_exec2.handles["retry-grace-job"].finish()
        assert first_attempt2.wait(timeout=3.0)
        agent2.shutdown(grace_sec=1.5)
        assert len(client2.completions) == 1
        assert client2.completions[0]["job_id"] == "retry-grace-job"
        assert calls2["n"] == 3
    finally:
        agent2.shutdown(grace_sec=0.0)


def test_fs_bhhg_assemble_receipt_mem_under_declared_warnings(tmp_path: Path) -> None:
    """_assemble_receipt emits mem_under_declared on peak > max(4.0, 1.5*declared) across terminal states."""
    from fast_worker.agent import _ActiveJob

    client = FakeCoordinatorClient()
    probe = FakeProbe()
    agent = WorkerAgent(
        client,
        AgentConfig(state_dir=tmp_path / "state", legacy_gpu_lock_path=None),
        probe=probe,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )

    def _build_receipt(
        *,
        job_id: str,
        mem_gb: float,
        peak_gb: float | None,
        state: str = "succeeded",
        mem_gb_declared: float | None = None,
        mem_gb_auto: bool = False,
        mem_gb_calibrated_from: str | None = None,
    ) -> JobReceipt:
        overrides: dict[str, Any] = {"mem_gb": mem_gb, "mem_gb_auto": mem_gb_auto}
        if mem_gb_declared is not None:
            overrides["mem_gb_declared"] = mem_gb_declared
        if mem_gb_calibrated_from is not None:
            overrides["mem_gb_calibrated_from"] = mem_gb_calibrated_from
        job = _make_job(job_id, profile=Profile.GPU, **overrides)
        entry = _ActiveJob(job=job, fencing_token=1, handle=None)  # type: ignore[arg-type]
        exec_rec = ExecutionReceipt(
            schema_version=RECEIPT_SCHEMA_VERSION,
            job_id=job_id,
            state=state,
            exit_code=0 if state == "succeeded" else 1,
            started_at=100.0,
            finished_at=110.0,
            duration_s=10.0,
            peak_pgrp_footprint_mib=(peak_gb * 1024.0) if peak_gb is not None else None,
        )
        return agent._assemble_receipt(  # noqa: SLF001
            entry=entry,
            exec_receipt=exec_rec,
            state=state,
            exit_code=0 if state == "succeeded" else 1,
            failure_reason=None if state == "succeeded" else "wall_timeout",
            pre_sample=None,
            post_sample=None,
            pre_contenders=0,
            artifact_names=[],
            pinned_cores=None,
        )

    # 1. Severe under-declaration on SUCCEEDED (declared 5.5 GiB, peak 36.64 GiB -> 6.66x).
    r_big = _build_receipt(job_id="j-big", mem_gb=5.5, peak_gb=36.64, state="succeeded")
    warn_big = r_big.extra.get("mem_under_declared")
    assert isinstance(warn_big, dict)
    assert warn_big["declared_mem_gb"] == pytest.approx(5.5)
    assert warn_big["peak_phys_footprint_gb"] == pytest.approx(36.64)
    assert warn_big["ratio"] == pytest.approx(6.66, abs=0.01)
    assert warn_big["recommended_mem_gb"] == pytest.approx(40.4)

    # 2. Also fires on non-succeeded terminal outcomes (e.g., timed_out, failed, mem_limit_exceeded).
    for term_state in ("failed", "timed_out", "mem_limit_exceeded"):
        r_term = _build_receipt(job_id=f"j-{term_state}", mem_gb=6.0, peak_gb=20.0, state=term_state)
        assert "mem_under_declared" in r_term.extra
        assert r_term.extra["mem_under_declared"]["recommended_mem_gb"] == pytest.approx(22.0)

    # 3. Explicit --mem-gb (mem_gb_auto=False) still compares against mem_gb_declared even after
    #    calibration so hardcoded under-declarations keep warning.
    r_cal_explicit = _build_receipt(
        job_id="j-cal-explicit",
        mem_gb=22.0,
        mem_gb_declared=5.5,
        mem_gb_auto=False,
        mem_gb_calibrated_from="label:m26b:n=2:peak=20.00g",
        peak_gb=20.0,
        state="succeeded",
    )
    assert "mem_under_declared" in r_cal_explicit.extra
    assert r_cal_explicit.extra["mem_under_declared"]["declared_mem_gb"] == pytest.approx(5.5)

    # 4. Finding 3 (P1): Omitted --mem-gb (mem_gb_auto=True) AFTER auto-calibration compares
    #    against effective calibrated mem_gb (22.0 GiB), silencing perpetual nagging when peak fits!
    r_cal_auto_ok = _build_receipt(
        job_id="j-cal-auto-ok",
        mem_gb=22.0,
        mem_gb_declared=6.0,
        mem_gb_auto=True,
        mem_gb_calibrated_from="label:m26b:n=2:peak=20.00g",
        peak_gb=20.5,
        state="succeeded",
    )
    assert "mem_under_declared" not in r_cal_auto_ok.extra
    # If peak later spikes > 1.5x above the calibrated floor itself (e.g., 35 GiB > 1.5 * 22 = 33),
    # it warns against the calibrated floor (22.0).
    r_cal_auto_spike = _build_receipt(
        job_id="j-cal-auto-spike",
        mem_gb=22.0,
        mem_gb_declared=6.0,
        mem_gb_auto=True,
        mem_gb_calibrated_from="label:m26b:n=2:peak=20.00g",
        peak_gb=35.0,
        state="succeeded",
    )
    assert "mem_under_declared" in r_cal_auto_spike.extra
    assert r_cal_auto_spike.extra["mem_under_declared"]["declared_mem_gb"] == pytest.approx(22.0)

    # 5. Quiet when peak <= 1.5 * declared OR peak <= 4.0 GiB OR peak is None/NaN/<=0/bool.
    r_within_ratio = _build_receipt(job_id="j-ok-ratio", mem_gb=10.0, peak_gb=15.0)
    assert "mem_under_declared" not in r_within_ratio.extra
    r_small_peak = _build_receipt(job_id="j-ok-small", mem_gb=1.0, peak_gb=4.0)
    assert "mem_under_declared" not in r_small_peak.extra
    r_none_peak = _build_receipt(job_id="j-none", mem_gb=5.5, peak_gb=None)
    assert "mem_under_declared" not in r_none_peak.extra
    r_nan_peak = _build_receipt(job_id="j-nan", mem_gb=5.5, peak_gb=float("nan"))
    assert "mem_under_declared" not in r_nan_peak.extra
    r_zero_peak = _build_receipt(job_id="j-zero", mem_gb=5.5, peak_gb=0.0)
    assert "mem_under_declared" not in r_zero_peak.extra
    # Boolean peak_pgrp_footprint_mib is safely ignored.
    j_bool = _make_job("j-bool-fp", profile=Profile.GPU, mem_gb=5.5)
    e_bool = _ActiveJob(job=j_bool, fencing_token=1, handle=None)  # type: ignore[arg-type]
    er_bool = ExecutionReceipt(
        schema_version=RECEIPT_SCHEMA_VERSION,
        job_id="j-bool-fp",
        state="succeeded",
        exit_code=0,
        started_at=100.0,
        finished_at=110.0,
        duration_s=10.0,
        peak_pgrp_footprint_mib=True,  # type: ignore[arg-type]
    )
    r_bool = agent._assemble_receipt(  # noqa: SLF001
        entry=e_bool,
        exec_receipt=er_bool,
        state="succeeded",
        exit_code=0,
        failure_reason=None,
        pre_sample=None,
        post_sample=None,
        pre_contenders=0,
        artifact_names=[],
        pinned_cores=None,
    )
    assert "mem_under_declared" not in r_bool.extra


def test_strict_reservation_drains_large_gpu_and_overbudget_pausable_cpu_fs_ttgn(
    tmp_path: Path,
) -> None:
    """fs-ttgn: WorkerAgent + StateStore end-to-end strict reservation & drain on a 24 GiB node.

    1. 6 GiB strict bench reserves and drains an active 14 GiB GPU job (even when live
       free_uma_gb drops to 4.5 GiB while the GPU job is running) and runs ahead of
       competing CPU jobs once the GPU job finishes.
    2. When an active 14 GiB pausable=True CPU job exceeds the 18.72 GiB UMA cap alongside
       the 6 GiB strict bench, _execute_strict_reservation refuses to SIGSTOP it (preventing
       SIGSTOP/SIGCONT thrash on claim2) and instead drains it naturally to completion.
    """
    store = StateStore(tmp_path / "fs_ttgn_agent.db")

    class _StoreClient:
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return store.register_node(node_id, caps, config=config, telemetry=telemetry)

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            return store.heartbeat_node(node_id, telemetry)

        def get_job(self, job_id: str) -> JobRecord:
            return store.get_job(job_id)

        def claim_job(
            self,
            node_id: str,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            telemetry: NodeTelemetry | None = None,
        ) -> ClaimResult:
            return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
            **kwargs: Any,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec, **kwargs)
            return LeaseHeartbeatResult.from_dict(raw)

        def release_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            reason: str = "released",
        ) -> JobRecord:
            return store.release_claim(job_id, node_id, fencing_token, reason=reason)

        def complete_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            state: str,
            exit_code: int | None = None,
            failure_reason: str | None = None,
            receipt: dict[str, Any] | JobReceipt | None = None,
            artifact_ids: list[str] | None = None,
        ) -> JobRecord:
            return store.complete_job(
                job_id,
                node_id,
                fencing_token,
                state=state,
                exit_code=exit_code,
                failure_reason=failure_reason,
                receipt=receipt,
                artifact_ids=artifact_ids,
            )

    hw_24g = HostHardwareProfile(
        os="darwin",
        arch="arm64",
        hostname="m5-24.local",
        node_id="m5-ttgn",
        brand="Apple M5",
        chip_family="M5",
        hw_model="Mac17,1",
        mem_gb=24.0,
        cpu_cores=10,
        perf_cores=4,
        eff_cores=6,
        has_eff_cores=True,
        gpu_cores=10,
        has_nax=True,
        ane_cores=16,
        os_version="15.0",
        has_weights=[],
    )
    probe = FakeProbe(
        hw=hw_24g,
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=18.5,
            total_mem_gb=24.0,
            swap_used_mib=0.0,
            swap_total_mib=4096.0,
            swap_free_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
            gpu_cltm_clamped_frac=0.0,
        ),
    )
    mock_exec = MockExecutor()

    agent = WorkerAgent(
        _StoreClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="m5-ttgn",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=5.0,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: store.get_node("m5-ttgn") is not None, timeout=3.0)

        # Part 1: 14 GiB GPU job running (live free_uma drops to 4.5 GiB) + 6 GiB strict bench + competing CPU job.
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "gpu14.py"], mem_gb=14.0),
            job_id="gpu-14g",
        )
        _wait_until(lambda: "gpu-14g" in mock_exec.handles, timeout=3.0)
        probe.update_sample(free_uma_gb=4.5, agx_device_util_pct=80.0)

        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench6.py"],
                quiesce=QuiesceMode.STRICT,
                mem_gb=6.0,
                min_free_mem_gb=6.0,
            ),
            job_id="strict-6g-1",
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=1.0, cpu_cores=1),
            job_id="cpu-cutter",
        )

        _wait_until(
            lambda: (n := store.get_node("m5-ttgn")) is not None
            and n.reserved_strict_job_id == "strict-6g-1",
            timeout=3.0,
            message="expected strict reservation for strict-6g-1 while gpu-14g was active",
        )
        assert "cpu-cutter" not in mock_exec.handles

        # Finish gpu-14g and restore UMA headroom -> strict-6g-1 runs FIRST, not cpu-cutter!
        mock_exec.handles["gpu-14g"].finish()
        probe.update_sample(free_uma_gb=18.5, agx_device_util_pct=0.0)
        _wait_until(
            lambda: "strict-6g-1" in mock_exec.handles,
            timeout=5.0,
            message="strict-6g-1 did not start after gpu-14g drained",
        )
        assert "cpu-cutter" not in mock_exec.handles

        mock_exec.handles["strict-6g-1"].finish()
        _wait_until(
            lambda: store.get_job("strict-6g-1").state == JobState.SUCCEEDED,
            timeout=5.0,
        )
        # Drain cpu-cutter before Part 2.
        _wait_until(lambda: "cpu-cutter" in mock_exec.handles, timeout=3.0)
        mock_exec.handles["cpu-cutter"].finish()
        _wait_until(
            lambda: store.get_job("cpu-cutter").state == JobState.SUCCEEDED,
            timeout=5.0,
        )

        # Part 2: 14 GiB pausable=True CPU job on 24 GiB node + 6 GiB strict bench (14 + 6 > 18.72).
        # Agent MUST reserve the node, NOT SIGSTOP the 14 GiB CPU job (pause_calls == 0), drain it
        # naturally to completion, and then launch strict-6g-2 without SIGSTOP/SIGCONT thrash!
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "big_cpu.py"], mem_gb=14.0, pausable=True),
            job_id="cpu-pausable-14g",
        )
        _wait_until(lambda: "cpu-pausable-14g" in mock_exec.handles, timeout=3.0)
        probe.update_sample(free_uma_gb=4.5)

        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench6_2.py"],
                quiesce=QuiesceMode.STRICT,
                mem_gb=6.0,
                min_free_mem_gb=6.0,
            ),
            job_id="strict-6g-2",
        )
        _wait_until(
            lambda: (n := store.get_node("m5-ttgn")) is not None
            and n.reserved_strict_job_id == "strict-6g-2",
            timeout=3.0,
            message="expected strict reservation for strict-6g-2 while cpu-pausable-14g was active",
        )
        time.sleep(0.15)
        assert mock_exec.handles["cpu-pausable-14g"].pause_calls == 0
        assert mock_exec.handles["cpu-pausable-14g"].is_paused is False
        assert "strict-6g-2" not in mock_exec.handles

        mock_exec.handles["cpu-pausable-14g"].finish()
        probe.update_sample(free_uma_gb=18.5)
        _wait_until(
            lambda: "strict-6g-2" in mock_exec.handles,
            timeout=5.0,
            message="strict-6g-2 did not start after over-budget pausable CPU job drained naturally",
        )
        assert mock_exec.handles["cpu-pausable-14g"].pause_calls == 0

        mock_exec.handles["strict-6g-2"].finish()
        _wait_until(
            lambda: store.get_job("strict-6g-2").state == JobState.SUCCEEDED,
            timeout=5.0,
        )
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


def test_fs_ttgn_round1_review_probes_live_uma_user_paused_greedy_and_repause(
    tmp_path: Path,
) -> None:
    """fs-ttgn Round-1 blind-review regressions across Probes 1, 2, 3b, multi-CPU greedy,
    preempt-only resume, Step-5 UMA defense-in-depth, and fs-pgqh can_repause UMA-fit."""
    from fast_worker.agent import _ActiveJob

    def _hw_24g(node_id: str) -> HostHardwareProfile:
        return HostHardwareProfile(
            os="darwin",
            arch="arm64",
            hostname=f"{node_id}.local",
            node_id=node_id,
            brand="Apple M5",
            chip_family="M5",
            hw_model="Mac17,1",
            mem_gb=24.0,
            cpu_cores=10,
            perf_cores=4,
            eff_cores=6,
            has_eff_cores=True,
            gpu_cores=10,
            has_nax=True,
            ane_cores=16,
            os_version="15.0",
            has_weights=[],
        )

    def _make_store_client(store: StateStore, heartbeats: list[NodeTelemetry]) -> Any:
        class _StoreClient:
            def register_node(
                self,
                node_id: str,
                caps: Any,
                *,
                config: Any = None,
                telemetry: NodeTelemetry | None = None,
            ) -> NodeRecord:
                return store.register_node(node_id, caps, config=config, telemetry=telemetry)

            def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
                heartbeats.append(telemetry)
                return store.heartbeat_node(node_id, telemetry)

            def get_job(self, job_id: str) -> JobRecord:
                return store.get_job(job_id)

            def claim_job(
                self,
                node_id: str,
                *,
                lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
                telemetry: NodeTelemetry | None = None,
            ) -> ClaimResult:
                return store.claim_next_job(node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry)

            def heartbeat_job(
                self,
                job_id: str,
                node_id: str,
                fencing_token: int,
                *,
                lease_ttl_sec: float = DEFAULT_LEASE_TTL_SEC,
                **kwargs: Any,
            ) -> LeaseHeartbeatResult:
                raw = store.renew_lease(
                    job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec, **kwargs
                )
                return LeaseHeartbeatResult.from_dict(raw)

            def release_job(
                self,
                job_id: str,
                node_id: str,
                fencing_token: int,
                *,
                reason: str = "released",
            ) -> JobRecord:
                return store.release_claim(job_id, node_id, fencing_token, reason=reason)

            def complete_job(
                self,
                job_id: str,
                node_id: str,
                fencing_token: int,
                *,
                state: str,
                exit_code: int | None = None,
                failure_reason: str | None = None,
                receipt: dict[str, Any] | JobReceipt | None = None,
                artifact_ids: list[str] | None = None,
            ) -> JobRecord:
                return store.complete_job(
                    job_id,
                    node_id,
                    fencing_token,
                    state=state,
                    exit_code=exit_code,
                    failure_reason=failure_reason,
                    receipt=receipt,
                    artifact_ids=artifact_ids,
                )

        return _StoreClient()

    # ------------------------------------------------------------------
    # Probe 1: BUSY_MANAGED 24 GiB M5, cpu-6g pausable=True, tight live
    # free_uma_gb=8.0, strict-12g (min_free=12.0) -> MUST NOT SIGSTOP cpu-6g
    # and MUST NOT push bogus CONTENDED_EXTERNAL; drains naturally!
    # ------------------------------------------------------------------
    store_p1 = StateStore(tmp_path / "probe1.db")
    hb_p1: list[NodeTelemetry] = []
    probe_p1 = FakeProbe(
        hw=_hw_24g("m5-p1"),
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=14.0,
            total_mem_gb=24.0,
            swap_used_mib=0.0,
            swap_total_mib=4096.0,
            swap_free_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
            gpu_cltm_clamped_frac=0.0,
        ),
    )
    exec_p1 = MockExecutor()
    agent_p1 = WorkerAgent(
        _make_store_client(store_p1, hb_p1),
        AgentConfig(
            state_dir=tmp_path / "st_p1",
            node_id="m5-p1",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=0.25,
            auto_scan_weights=False,
        ),
        probe=probe_p1,
        executor=exec_p1,  # type: ignore[arg-type]
    )
    agent_p1.start()
    try:
        _wait_until(lambda: store_p1.get_node("m5-p1") is not None, timeout=3.0)
        store_p1.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "cpu6.py"], mem_gb=6.0, pausable=True),
            job_id="cpu-6g-p1",
        )
        _wait_until(lambda: "cpu-6g-p1" in exec_p1.handles, timeout=3.0)
        probe_p1.update_sample(free_uma_gb=8.0)

        store_p1.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict12.py"],
                quiesce=QuiesceMode.STRICT,
                mem_gb=12.0,
                min_free_mem_gb=12.0,
            ),
            job_id="strict-12g-p1",
        )
        _wait_until(
            lambda: (n := store_p1.get_node("m5-p1")) is not None
            and n.reserved_strict_job_id == "strict-12g-p1",
            timeout=3.0,
        )
        time.sleep(0.15)
        assert exec_p1.handles["cpu-6g-p1"].pause_calls == 0
        assert exec_p1.handles["cpu-6g-p1"].is_paused is False
        assert not any(t.burden_state == BurdenState.CONTENDED_EXTERNAL for t in hb_p1)

        exec_p1.handles["cpu-6g-p1"].finish()
        probe_p1.update_sample(free_uma_gb=14.0)
        _wait_until(lambda: "strict-12g-p1" in exec_p1.handles, timeout=5.0)
        assert exec_p1.handles["cpu-6g-p1"].pause_calls == 0
        assert not any(t.burden_state == BurdenState.CONTENDED_EXTERNAL for t in hb_p1)
        exec_p1.handles["strict-12g-p1"].finish()
        _wait_until(lambda: store_p1.get_job("strict-12g-p1").state == JobState.SUCCEEDED, timeout=5.0)
    finally:
        for h in list(exec_p1.handles.values()):
            h.finish()
        agent_p1.shutdown(grace_sec=1.0)
        store_p1.close()

    # ------------------------------------------------------------------
    # Probe 2: PRESSURED uma_over_cap (free_uma_gb=4.5 -> 0.8125 > 0.78),
    # cpu-6g pausable=True, strict-4g -> MUST NOT enter zero-cooldown
    # SIGSTOP/SIGCONT thrash loop; drains naturally!
    # ------------------------------------------------------------------
    store_p2 = StateStore(tmp_path / "probe2.db")
    hb_p2: list[NodeTelemetry] = []
    probe_p2 = FakeProbe(
        hw=_hw_24g("m5-p2"),
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=10.5,
            total_mem_gb=24.0,
            swap_used_mib=0.0,
            swap_total_mib=4096.0,
            swap_free_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
            gpu_cltm_clamped_frac=0.0,
        ),
    )
    exec_p2 = MockExecutor()
    agent_p2 = WorkerAgent(
        _make_store_client(store_p2, hb_p2),
        AgentConfig(
            state_dir=tmp_path / "st_p2",
            node_id="m5-p2",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=0.15,
            auto_scan_weights=False,
        ),
        probe=probe_p2,
        executor=exec_p2,  # type: ignore[arg-type]
    )
    agent_p2.start()
    try:
        _wait_until(lambda: store_p2.get_node("m5-p2") is not None, timeout=3.0)
        store_p2.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "cpu6.py"], mem_gb=6.0, pausable=True),
            job_id="cpu-6g-p2",
        )
        _wait_until(lambda: "cpu-6g-p2" in exec_p2.handles, timeout=3.0)
        probe_p2.update_sample(free_uma_gb=4.5)  # 19.5/24 = 0.8125 > 0.78 -> PRESSURED uma_over_cap

        store_p2.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict4.py"],
                quiesce=QuiesceMode.STRICT,
                mem_gb=4.0,
                min_free_mem_gb=4.0,
            ),
            job_id="strict-4g-p2",
        )
        _wait_until(
            lambda: (n := store_p2.get_node("m5-p2")) is not None
            and n.reserved_strict_job_id == "strict-4g-p2",
            timeout=3.0,
        )
        time.sleep(0.25)
        assert exec_p2.handles["cpu-6g-p2"].pause_calls == 0
        assert exec_p2.handles["cpu-6g-p2"].is_paused is False
        assert not any(t.burden_state == BurdenState.CONTENDED_EXTERNAL for t in hb_p2)

        exec_p2.handles["cpu-6g-p2"].finish()
        probe_p2.update_sample(free_uma_gb=10.5)
        _wait_until(lambda: "strict-4g-p2" in exec_p2.handles, timeout=5.0)
        assert exec_p2.handles["cpu-6g-p2"].pause_calls == 0
        exec_p2.handles["strict-4g-p2"].finish()
        _wait_until(lambda: store_p2.get_job("strict-4g-p2").state == JobState.SUCCEEDED, timeout=5.0)
    finally:
        for h in list(exec_p2.handles.values()):
            h.finish()
        agent_p2.shutdown(grace_sec=1.0)
        store_p2.close()

    # ------------------------------------------------------------------
    # Probe 3b: WorkerAgent + StateStore E2E with user-paused cpu-up-14g
    # (paused=True, pause_requested=True), queued strict-6g + cpu-comp ->
    # strict-6g stays blocked as uma_budget_exceeded, zero claim2 loop,
    # zero bogus CONTENDED_EXTERNAL, cpu-comp runs & succeeds cleanly!
    # ------------------------------------------------------------------
    store_p3 = StateStore(tmp_path / "probe3b.db")
    hb_p3: list[NodeTelemetry] = []
    probe_p3 = FakeProbe(
        hw=_hw_24g("m5-p3"),
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=18.0,
            total_mem_gb=24.0,
            swap_used_mib=0.0,
            swap_total_mib=4096.0,
            swap_free_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
            gpu_cltm_clamped_frac=0.0,
        ),
    )
    exec_p3 = MockExecutor()
    agent_p3 = WorkerAgent(
        _make_store_client(store_p3, hb_p3),
        AgentConfig(
            state_dir=tmp_path / "st_p3",
            node_id="m5-p3",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            lease_heartbeat_sec=0.05,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=0.25,
            auto_scan_weights=False,
        ),
        probe=probe_p3,
        executor=exec_p3,  # type: ignore[arg-type]
    )
    agent_p3.start()
    try:
        _wait_until(lambda: store_p3.get_node("m5-p3") is not None, timeout=3.0)
        store_p3.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "up14.py"], mem_gb=14.0, pausable=True),
            job_id="cpu-up-14g",
        )
        _wait_until(lambda: "cpu-up-14g" in exec_p3.handles, timeout=3.0)
        probe_p3.update_sample(free_uma_gb=8.0)
        store_p3.request_pause_job("cpu-up-14g", paused=True)
        _wait_until(
            lambda: exec_p3.handles["cpu-up-14g"].is_paused is True
            and store_p3.get_job("cpu-up-14g").paused is True,
            timeout=3.0,
        )

        store_p3.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict6.py"],
                quiesce=QuiesceMode.STRICT,
                priority=-5,
                mem_gb=6.0,
                min_free_mem_gb=6.0,
            ),
            job_id="strict-6g-p3",
        )
        store_p3.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=1.0, cpu_cores=1),
            job_id="cpu-comp-p3",
        )
        _wait_until(lambda: "cpu-comp-p3" in exec_p3.handles, timeout=3.0)
        exec_p3.handles["cpu-comp-p3"].finish()
        _wait_until(
            lambda: store_p3.get_job("cpu-comp-p3").state == JobState.SUCCEEDED,
            timeout=5.0,
        )
        time.sleep(0.15)
        assert store_p3.get_job("strict-6g-p3").state == JobState.QUEUED
        assert store_p3.get_node("m5-p3").reserved_strict_job_id is None
        assert not any(t.burden_state == BurdenState.CONTENDED_EXTERNAL for t in hb_p3)
    finally:
        for h in list(exec_p3.handles.values()):
            h.finish()
        agent_p3.shutdown(grace_sec=1.0)
        store_p3.close()

    # ------------------------------------------------------------------
    # Multi-CPU greedy pause (10 GiB + 6 GiB pausable CPU jobs with 6 GiB
    # strict bench on 24 GiB M5) + preempt-only over-budget resume!
    # ------------------------------------------------------------------
    probe_g = FakeProbe(
        hw=_hw_24g("m5-greedy"),
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=12.0,
            total_mem_gb=24.0,
            swap_used_mib=0.0,
            swap_total_mib=4096.0,
            swap_free_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
        ),
    )
    agent_g = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(
            state_dir=tmp_path / "st_greedy",
            node_id="m5-greedy",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=probe_g,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    strict_6g_rec = JobRecord(
        "strict-6g-g",
        JobSpec.from_profile(
            Profile.BENCH, ["python", "b.py"], quiesce=QuiesceMode.STRICT, mem_gb=6.0, min_free_mem_gb=6.0
        ),
    )
    agent_g._reserving_strict_job_id = strict_6g_rec.job_id  # noqa: SLF001
    agent_g._reserving_strict_job = strict_6g_rec  # noqa: SLF001

    class _SimpleCpuHandle:
        def __init__(self, job_id: str, *, paused: bool = False) -> None:
            self.job_id = job_id
            self.pid = 12345
            self.pgid = 12345
            self.is_running = True
            self.is_paused = paused
            self.is_demoted = False
            self.pause_calls = 0
            self.resume_calls = 0

        def pause(self) -> bool:
            self.pause_calls += 1
            self.is_paused = True
            return True

        def resume(self) -> bool:
            self.resume_calls += 1
            self.is_paused = False
            return True

    h_10g = _SimpleCpuHandle("cpu-10g")
    h_6g = _SimpleCpuHandle("cpu-6g")
    e_10g = _ActiveJob(
        job=JobRecord("cpu-10g", JobSpec.from_profile(Profile.CPU, ["true"], mem_gb=10.0, pausable=True)),
        fencing_token=1,
        handle=h_10g,  # type: ignore[arg-type]
    )
    e_6g = _ActiveJob(
        job=JobRecord("cpu-6g", JobSpec.from_profile(Profile.CPU, ["true"], mem_gb=6.0, pausable=True)),
        fencing_token=1,
        handle=h_6g,  # type: ignore[arg-type]
    )
    agent_g._active_jobs = {"cpu-10g": e_10g, "cpu-6g": e_6g}  # noqa: SLF001
    paused_list: list[Any] = []
    remaining = agent_g._pause_eligible_cpu_jobs(paused_list)  # noqa: SLF001
    # 6 + 6 = 12 <= 18.72 pauses cpu-6g; 12 + 10 = 22 > 18.72 leaves cpu-10g draining naturally!
    assert h_6g.is_paused is True and h_6g.pause_calls == 1
    assert h_10g.is_paused is False and h_10g.pause_calls == 0
    assert [e.job.job_id for e in remaining] == ["cpu-10g"]
    assert paused_list == [h_6g]

    # Preempt-only already-paused 14 GiB CPU job MUST be resumed to drain naturally instead of
    # being stamped strict_paused=True (14 + 6 = 20 > 18.72).
    h_pre = _SimpleCpuHandle("cpu-preempt-14g", paused=True)
    e_pre = _ActiveJob(
        job=JobRecord("cpu-preempt-14g", JobSpec.from_profile(Profile.CPU, ["true"], mem_gb=14.0, pausable=True)),
        fencing_token=1,
        handle=h_pre,  # type: ignore[arg-type]
        preempt_paused=True,
    )
    agent_g._active_jobs = {"cpu-preempt-14g": e_pre}  # noqa: SLF001
    paused_pre: list[Any] = []
    rem_pre = agent_g._pause_eligible_cpu_jobs(paused_pre)  # noqa: SLF001
    assert h_pre.resume_calls == 1 and h_pre.is_paused is False
    assert e_pre.strict_paused is False and e_pre.preempt_paused is False
    assert [e.job.job_id for e in rem_pre] == ["cpu-preempt-14g"]
    assert paused_pre == []

    # ------------------------------------------------------------------
    # Step-5 Defense-in-depth: under-declared CPU job (declared 2 GiB,
    # paused while free_uma was briefly 10 GiB) dips free_uma to 4.0 < 6.0
    # during quiescence -> agent resumes it once, drains naturally, re-quiesces,
    # and runs strict-6g without CONTENDED_EXTERNAL!
    # ------------------------------------------------------------------
    probe_def = FakeProbe(
        hw=_hw_24g("m5-def"),
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=10.0,
            total_mem_gb=24.0,
            swap_used_mib=0.0,
            swap_total_mib=4096.0,
            swap_free_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
        ),
    )
    client_def = FakeCoordinatorClient()
    strict_def = JobRecord(
        "strict-def",
        JobSpec.from_profile(
            Profile.BENCH, ["python", "b.py"], quiesce=QuiesceMode.STRICT, mem_gb=6.0, min_free_mem_gb=6.0
        ),
    )
    client_def.jobs["strict-def"] = strict_def
    claim_def_n = {"n": 0}
    client_def.claim_handler = lambda _nid, _ttl, _tel: (  # type: ignore[assignment]
        claim_def_n.__setitem__("n", claim_def_n["n"] + 1) or ClaimResult(job=strict_def)
    )
    exec_def = MockExecutor()
    agent_def = WorkerAgent(
        client_def,
        AgentConfig(
            state_dir=tmp_path / "st_def",
            node_id="m5-def",
            legacy_gpu_lock_path=None,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=0.08,
            auto_scan_weights=False,
        ),
        probe=probe_def,
        executor=exec_def,  # type: ignore[arg-type]
    )
    h_under = _SimpleCpuHandle("cpu-under-2g")
    orig_resume_under = h_under.resume

    def _resume_and_finish_under() -> bool:
        ok = orig_resume_under()
        # Simulate CPU job finishing naturally right after resume and releasing its RSS!
        h_under.is_running = False
        agent_def._active_jobs.pop("cpu-under-2g", None)  # noqa: SLF001
        probe_def.update_sample(free_uma_gb=14.0)
        return ok

    h_under.resume = _resume_and_finish_under  # type: ignore[method-assign]
    e_under = _ActiveJob(
        job=JobRecord("cpu-under-2g", JobSpec.from_profile(Profile.CPU, ["true"], mem_gb=2.0, pausable=True)),
        fencing_token=1,
        handle=h_under,  # type: ignore[arg-type]
    )
    agent_def._active_jobs = {"cpu-under-2g": e_under}  # noqa: SLF001
    orig_pause_def = agent_def._pause_eligible_cpu_jobs  # noqa: SLF001

    def _pause_then_dip_uma(ph: list[Any]) -> list[Any]:
        rem = orig_pause_def(ph)
        # Simulate live UMA dipping to 4.0 < 6.0 after SIGSTOP (under-declared RSS).
        probe_def.update_sample(free_uma_gb=4.0)
        return rem

    agent_def._pause_eligible_cpu_jobs = _pause_then_dip_uma  # type: ignore[method-assign]  # noqa: SLF001
    try:
        agent_def._execute_strict_reservation("strict-def")  # noqa: SLF001
        assert h_under.pause_calls == 1
        assert h_under.resume_calls == 1
        assert claim_def_n["n"] == 1
        _wait_until(lambda: "strict-def" in exec_def.handles, timeout=3.0)
        assert not any(
            t.burden_state == BurdenState.CONTENDED_EXTERNAL
            for _nid, t in client_def.node_heartbeats
        )
    finally:
        for h in list(exec_def.handles.values()):
            h.finish()
        agent_def.shutdown(grace_sec=1.0)

    # ------------------------------------------------------------------
    # P2 #3: fs-pgqh priority-inversion can_repause UMA-fit guard!
    # When a paused CPU job is resumed to release the legacy flock and
    # now fails _can_keep_cpu_paused_for_strict (14 GiB + 6 GiB > 18.72 GiB),
    # can_repause MUST NOT re-pause it; it drains naturally instead!
    # ------------------------------------------------------------------
    lock_inv = str(tmp_path / "inv.lock")
    probe_inv = FakeProbe(
        hw=_hw_24g("m5-inv"),
        sample=HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=14.0,
            total_mem_gb=24.0,
            swap_used_mib=0.0,
            swap_total_mib=4096.0,
            swap_free_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
            gpu_cltm_clamped_frac=0.0,
        ),
    )
    agent_inv = WorkerAgent(
        FakeCoordinatorClient(),
        AgentConfig(
            state_dir=tmp_path / "st_inv",
            node_id="m5-inv",
            legacy_gpu_lock_path=lock_inv,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=1.0,
            auto_scan_weights=False,
        ),
        probe=probe_inv,
        executor=MockExecutor(),  # type: ignore[arg-type]
    )
    strict_inv = JobRecord(
        "strict-inv",
        JobSpec.from_profile(
            Profile.BENCH, ["python", "b.py"], quiesce=QuiesceMode.STRICT, mem_gb=6.0, min_free_mem_gb=6.0
        ),
    )
    agent_inv._reserving_strict_job_id = strict_inv.job_id  # noqa: SLF001
    agent_inv._reserving_strict_job = strict_inv  # noqa: SLF001

    h_inv = _SimpleCpuHandle("cpu-inv-14g", paused=True)
    e_inv = _ActiveJob(
        job=JobRecord("cpu-inv-14g", JobSpec.from_profile(Profile.CPU, ["true"], mem_gb=14.0, pausable=True)),
        fencing_token=1,
        handle=h_inv,  # type: ignore[arg-type]
        strict_paused=True,
    )
    flock_state = {"held": True}
    orig_inv_resume = h_inv.resume

    def _inv_resume() -> bool:
        ok = orig_inv_resume()
        # Releasing the flock immediately, then finishing naturally on a background thread.
        flock_state["held"] = False

        def _finish_soon() -> None:
            time.sleep(0.06)
            h_inv.is_running = False
            with agent_inv._state_lock:  # noqa: SLF001
                agent_inv._active_jobs.pop("cpu-inv-14g", None)  # noqa: SLF001
                agent_inv._state_cv.notify_all()  # noqa: SLF001

        threading.Thread(target=_finish_soon, daemon=True).start()
        return ok

    h_inv.resume = _inv_resume  # type: ignore[method-assign]
    agent_inv._active_jobs = {"cpu-inv-14g": e_inv}  # noqa: SLF001
    agent_inv._probe_external_flock = lambda **_kw: flock_state["held"]  # type: ignore[method-assign]  # noqa: SLF001

    fake_holder_info = SimpleNamespace(
        summary="pid=12345",
        cwd_basename=None,
        ownership="managed_paused",
    )
    agent_inv._probe_flock_holder_info_fresh = lambda *_a, **_kw: (fake_holder_info, {})  # type: ignore[method-assign]  # noqa: SLF001
    agent_inv._classify_flock_holder_info = lambda info, **_kw: SimpleNamespace(  # type: ignore[method-assign]  # noqa: SLF001
        info=info,
        paused_entries=[e_inv],
        unmatched_pids=[],
    )
    paused_inv: list[Any] = [h_inv]
    q_ok, _q_tel = agent_inv._wait_for_strict_quiescence(  # noqa: SLF001
        min_free_mem_gb=6.0,
        job=strict_inv,
        paused_handles=paused_inv,
        drain_deadline=time.monotonic() + 5.0,
    )
    assert q_ok is True
    assert h_inv.resume_calls == 1
    assert h_inv.pause_calls == 0  # can_repause refused to re-pause 14 GiB CPU job!
    assert "cpu-inv-14g" not in agent_inv._active_jobs  # noqa: SLF001
    assert paused_inv == []
