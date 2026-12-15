"""CPU-only tests for Wave 2B: pause/resume HTTP & CLI, Bonjour discovery/failover,
cooperative GPU pause/preemption, and instant Darwin kernel pressure events.

Pure Python 3.12+ stdlib + pytest only (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import http.client
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any
from unittest import mock

import pytest

from fast_worker import cli
from fast_worker.agent import AgentConfig, WorkerAgent
from fast_worker.client import (
    CoordinatorUnreachableError,
    HttpCoordinatorClient,
    connect_or_autostart,
    resolve_coordinator_url,
)
from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
from fast_worker.discovery import DiscoveredCoordinator
from fast_worker.executor import ExecutionSpec, JobExecutor
from fast_worker.models import (
    BurdenState,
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
from fast_worker.placement import NoopPlacement
from fast_worker.protocol import (
    ROUTE_JOB_PAUSE,
    ROUTE_JOB_RESUME,
    ClusterStatus,
    ConflictError,
    JobHeartbeatPayload,
    LeaseHeartbeatResult,
    NotFoundError,
    SubmitJobResult,
    ValidationError,
    job_pause_path,
    job_resume_path,
)
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile, ProcessInfo


# ---------------------------------------------------------------------------
# Shared Helpers & Test Doubles
# ---------------------------------------------------------------------------


def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 8.0,
    interval: float = 0.02,
    message: str = "condition timed out",
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    assert predicate(), message


def _gpu_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="darwin",
        arch="arm64",
        chip_family="M4 Max",
        hw_model="TestMac",
        mem_gb=64.0,
        cpu_cores=16,
        perf_cores=12,
        eff_cores=4,
        gpu_cores=40,
        ane_cores=16,
    )


def _write_fake_mlx_package(root: Path) -> Path:
    """Create a synthetic ``mlx.core`` package supporting pause/resume verification."""
    mlx_dir = root / "mlx"
    mlx_dir.mkdir(parents=True, exist_ok=True)
    (mlx_dir / "__init__.py").write_text("from . import core\n", encoding="utf-8")
    (mlx_dir / "core.py").write_text(
        "from __future__ import annotations\n"
        "_active_bytes = 256 * 1024 * 1024\n"
        "_cache_bytes = 128 * 1024 * 1024\n"
        "_wired_limit = 512 * 1024 * 1024\n"
        "clear_cache_calls = 0\n"
        "wired_history = []\n"
        "def eval(*args, **kwargs):\n"
        "    return args\n"
        "def async_eval(*args, **kwargs):\n"
        "    return args\n"
        "def synchronize(*args, **kwargs):\n"
        "    return None\n"
        "def get_active_memory():\n"
        "    return _active_bytes\n"
        "def get_cache_memory():\n"
        "    return _cache_bytes\n"
        "def clear_cache():\n"
        "    global _cache_bytes, _active_bytes, clear_cache_calls\n"
        "    clear_cache_calls += 1\n"
        "    _cache_bytes = 0\n"
        "    _active_bytes = 64 * 1024 * 1024\n"
        "def set_wired_limit(limit):\n"
        "    global _wired_limit\n"
        "    prev = _wired_limit\n"
        "    _wired_limit = int(limit)\n"
        "    wired_history.append(int(limit))\n"
        "    return prev\n",
        encoding="utf-8",
    )
    return root


def _write_mlx_loop_script(
    script_path: Path,
    *,
    ready_file: Path,
    done_file: Path,
    out_file: Path,
) -> Path:
    script_path.write_text(
        "import json, pathlib, time\n"
        "import mlx.core as mx\n"
        f"pathlib.Path({str(ready_file)!r}).write_text(str(getattr(mx, '_fw_wrapped', False)), encoding='utf-8')\n"
        "steps = 0\n"
        f"done_p = pathlib.Path({str(done_file)!r})\n"
        "while not done_p.exists():\n"
        "    mx.eval(steps)\n"
        "    steps += 1\n"
        "    time.sleep(0.01)\n"
        f"pathlib.Path({str(out_file)!r}).write_text(json.dumps({{\n"
        "    'wrapped': getattr(mx, '_fw_wrapped', False),\n"
        "    'clear_cache_calls': mx.clear_cache_calls,\n"
        "    'wired_history': mx.wired_history,\n"
        "    'steps': steps,\n"
        "}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    return script_path


class _FakeProbe:
    """Thread-safe configurable TelemetryProbe double."""

    def __init__(
        self,
        *,
        node_id: str = "studio-node",
        sample: HostBurdenSample | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.sample_calls = 0
        self.hw = HostHardwareProfile(
            os="darwin",
            arch="arm64",
            hostname=f"{node_id}.local",
            node_id=node_id,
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
            has_weights=[],
        )
        self._sample = sample or HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=36.0,
            total_mem_gb=64.0,
            swap_used_mib=0.0,
            swap_total_mib=4096.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
            gpu_cltm_clamped_frac=0.0,
        )

    def update_sample(self, **kwargs: Any) -> None:
        with self._lock:
            self._sample = replace(self._sample, timestamp=time.time(), **kwargs)

    def probe_hardware(self) -> HostHardwareProfile:
        return self.hw

    def sample_burden(self) -> HostBurdenSample:
        with self._lock:
            self.sample_calls += 1
            return replace(self._sample, timestamp=time.time())

    def list_pgrp_pids(self, pgid: int) -> list[int]:
        return []

    def read_pgrp_footprint_mib(self, pgid: int) -> float:
        return 0.0

    def list_processes(self) -> list[ProcessInfo]:
        return []


class _FakeKernelEventMonitor:
    """Synthetic ``DarwinKernelEventMonitor`` for instant kernel-push tests."""

    def __init__(self, *, supported: bool = True) -> None:
        self._supported = supported
        self._q: queue.Queue[list[str] | None] = queue.Queue()
        self.closed = False

    @property
    def is_supported(self) -> bool:
        return self._supported

    def push(self, *events: str) -> None:
        self._q.put(list(events))

    def wait(self, timeout_sec: float = 1.0) -> list[str]:
        if self.closed or not self._supported:
            return []
        try:
            item = self._q.get(timeout=max(0.01, float(timeout_sec)))
        except queue.Empty:
            return []
        return list(item) if item else []

    def close(self) -> None:
        self.closed = True
        self._q.put(None)


def _start_server(
    tmp_path: Path,
    *,
    bind_host: str = "127.0.0.1",
    port: int = 0,
    token: str | None = None,
    advertise_bonjour: bool | None = None,
) -> CoordinatorServer:
    server = CoordinatorServer(
        CoordinatorConfig(
            state_dir=tmp_path,
            bind_host=bind_host,
            port=port,
            token=token,
            write_daemon_json=False,
            reap_interval_sec=2.0,
            node_stale_sec=30.0,
            gc_interval_sec=60.0,
            advertise_bonjour=advertise_bonjour,
        )
    )
    server.start()
    return server


# ---------------------------------------------------------------------------
# 1. protocol.py: JobHeartbeatPayload, LeaseHeartbeatResult & Pause Routes
# ---------------------------------------------------------------------------


def test_protocol_job_heartbeat_payload_pause_roundtrip_and_validation() -> None:
    # Default backward-compatible serialization omits optional pause fields.
    base = JobHeartbeatPayload(node_id="n1", fencing_token=3, lease_ttl_sec=15.0)
    d_base = base.to_dict()
    assert "paused" not in d_base
    assert "paused_gpu_uma_mib" not in d_base
    rt_base = JobHeartbeatPayload.from_dict(d_base)
    assert rt_base.paused is None
    assert rt_base.paused_gpu_uma_mib is None

    # Explicit pause state round-trips cleanly.
    paused_payload = JobHeartbeatPayload(
        node_id="n1",
        fencing_token=4,
        lease_ttl_sec=15.0,
        paused=True,
        paused_gpu_uma_mib=1536.5,
    )
    d_paused = paused_payload.to_dict()
    assert d_paused["paused"] is True
    assert d_paused["paused_gpu_uma_mib"] == pytest.approx(1536.5)
    rt_paused = JobHeartbeatPayload.from_dict(d_paused)
    assert rt_paused.paused is True
    assert rt_paused.paused_gpu_uma_mib == pytest.approx(1536.5)

    # Unpaused explicit False + 0.0 round-trips cleanly.
    unpaused_payload = JobHeartbeatPayload.from_dict(
        {
            "node_id": "n1",
            "fencing_token": 5,
            "lease_ttl_sec": 15.0,
            "paused": False,
            "paused_gpu_uma_mib": 0.0,
        }
    )
    assert unpaused_payload.paused is False
    assert unpaused_payload.paused_gpu_uma_mib == 0.0

    # Strict validation rejects bad types / negative values.
    with pytest.raises(ValidationError, match="paused"):
        JobHeartbeatPayload.from_dict(
            {"node_id": "n1", "fencing_token": 1, "paused": "yes"}
        )
    with pytest.raises(ValidationError, match="paused"):
        JobHeartbeatPayload.from_dict(
            {"node_id": "n1", "fencing_token": 1, "paused": 1}
        )
    with pytest.raises(ValidationError, match="paused_gpu_uma_mib"):
        JobHeartbeatPayload.from_dict(
            {"node_id": "n1", "fencing_token": 1, "paused_gpu_uma_mib": -1.0}
        )
    with pytest.raises(ValidationError, match="paused_gpu_uma_mib"):
        JobHeartbeatPayload.from_dict(
            {"node_id": "n1", "fencing_token": 1, "paused_gpu_uma_mib": True}
        )


def test_protocol_lease_heartbeat_result_pause_requested_and_routes() -> None:
    # Default False + backward-compatible from_dict without pause_requested.
    res_default = LeaseHeartbeatResult.from_dict({"abort": False, "cancel_requested": False})
    assert res_default.pause_requested is False
    assert res_default.to_dict()["pause_requested"] is False

    # Explicit True round-trips cleanly.
    res_paused = LeaseHeartbeatResult(
        abort=False,
        cancel_requested=False,
        lease_expires_at=1234.5,
        pause_requested=True,
    )
    rt = LeaseHeartbeatResult.from_dict(res_paused.to_dict())
    assert rt.pause_requested is True
    assert rt.lease_expires_at == pytest.approx(1234.5)

    with pytest.raises(ValidationError, match="pause_requested"):
        LeaseHeartbeatResult.from_dict({"abort": False, "pause_requested": "true"})

    assert ROUTE_JOB_PAUSE == "/v1/jobs/{job_id}/pause"
    assert ROUTE_JOB_RESUME == "/v1/jobs/{job_id}/resume"
    assert job_pause_path("j-123") == "/v1/jobs/j-123/pause"
    assert job_resume_path("j-123") == "/v1/jobs/j-123/resume"


# ---------------------------------------------------------------------------
# 2. coordinator.py & client.py: HTTP Pause/Resume & Heartbeat Delivery
# ---------------------------------------------------------------------------


def test_coordinator_http_pause_resume_and_heartbeat_pause_requested(tmp_path: Path) -> None:
    server = _start_server(tmp_path / "coord")
    try:
        # Loopback bind MUST NOT spam Bonjour by default.
        assert server.bonjour_advertising is False

        client = HttpCoordinatorClient(server.url, token=server.token)
        client.register_node("n-gpu", _gpu_caps())

        # Submit a gpu_pausable job and a non-pausable GPU job.
        job1_id = client.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True)
        ).job_id
        job2_id = client.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "other.py"], gpu_pausable=False)
        ).job_id

        # Pausing a queued (non-running) job is rejected with 409 ConflictError.
        with pytest.raises(ConflictError):
            client.pause_job(job1_id)

        # Claim job1.
        claim = client.claim_job("n-gpu", lease_ttl_sec=20.0)
        assert claim.job is not None and claim.job.job_id == job1_id
        tok = claim.job.fencing_token

        # Request pause via HTTP POST /v1/jobs/<id>/pause.
        paused_rec = client.pause_job(job1_id)
        assert paused_rec.job_id == job1_id
        assert paused_rec.pause_requested is True

        # Heartbeat immediately delivers pause_requested=True and persists paused + UMA.
        hb1 = client.heartbeat_job(
            job1_id,
            "n-gpu",
            tok,
            lease_ttl_sec=20.0,
            paused=False,
            paused_gpu_uma_mib=0.0,
        )
        assert hb1.abort is False
        assert hb1.pause_requested is True

        hb2 = client.heartbeat_job(
            job1_id,
            "n-gpu",
            tok,
            lease_ttl_sec=20.0,
            paused=True,
            paused_gpu_uma_mib=768.25,
        )
        assert hb2.pause_requested is True

        live = client.get_job(job1_id)
        assert live.paused is True
        assert live.pause_requested is True
        assert live.paused_gpu_uma_mib == pytest.approx(768.25)

        # Request resume via HTTP POST /v1/jobs/<id>/resume.
        resumed_rec = client.resume_job(job1_id)
        assert resumed_rec.pause_requested is False

        hb3 = client.heartbeat_job(
            job1_id,
            "n-gpu",
            tok,
            lease_ttl_sec=20.0,
            paused=False,
            paused_gpu_uma_mib=0.0,
        )
        assert hb3.pause_requested is False
        live2 = client.get_job(job1_id)
        assert live2.paused is False
        assert live2.paused_gpu_uma_mib == 0.0

        # Missing job returns 404 NotFoundError.
        with pytest.raises(NotFoundError):
            client.pause_job("j-does-not-exist")
        with pytest.raises(NotFoundError):
            client.resume_job("j-does-not-exist")

        # Complete job1, claim non-pausable job2, verify pause_job rejects it with 400!
        client.complete_job(job1_id, "n-gpu", tok, state=JobState.SUCCEEDED, exit_code=0)
        claim2 = client.claim_job("n-gpu", lease_ttl_sec=20.0)
        assert claim2.job is not None and claim2.job.job_id == job2_id
        with pytest.raises(ValidationError):
            client.pause_job(job2_id)

        # GET on /v1/jobs/<id>/pause returns 405 Method Not Allowed.
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=3.0)
        try:
            conn.request(
                "GET",
                f"/v1/jobs/{job2_id}/pause",
                headers={"Authorization": f"Bearer {server.token}"},
            )
            resp = conn.getresponse()
            assert resp.status == 405
        finally:
            conn.close()

        # Unauthenticated POST on /pause and /resume MUST return 401 Unauthorized.
        for endpoint in (f"/v1/jobs/{job2_id}/pause", f"/v1/jobs/{job2_id}/resume"):
            conn_unauth = http.client.HTTPConnection("127.0.0.1", server.port, timeout=3.0)
            try:
                conn_unauth.request("POST", endpoint, body=b"{}", headers={"Content-Type": "application/json"})
                resp_u = conn_unauth.getresponse()
                assert resp_u.status == 401
                assert resp_u.getheader("WWW-Authenticate") == "Bearer"
            finally:
                conn_unauth.close()
    finally:
        server.shutdown()


# ---------------------------------------------------------------------------
# 3. Bonjour Advertisement, URL Resolution & Live Darwin Round-Trip
# ---------------------------------------------------------------------------


def test_coordinator_bonjour_loopback_disabled_and_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeAdvertiser:
        def __init__(
            self,
            name: str,
            port: int,
            *,
            service_type: str = "_fast-worker._tcp",
            txt: dict[str, str] | None = None,
            scheme: str = "http",
        ) -> None:
            self.name = name
            self.port = port
            self.service_type = service_type
            self.txt = dict(txt or {})
            self.scheme = scheme
            self.started = False
            self.stopped = False
            self.is_running = False
            calls.append({"action": "init", "obj": self})

        def start(self) -> bool:
            self.started = True
            self.is_running = True
            calls.append({"action": "start", "name": self.name, "port": self.port, "txt": dict(self.txt)})
            return True

        def stop(self) -> None:
            self.stopped = True
            self.is_running = False
            calls.append({"action": "stop", "name": self.name})

    monkeypatch.setattr("fast_worker.discovery.BonjourAdvertiser", _FakeAdvertiser)

    # 1. Loopback bind with advertise_bonjour=None NEVER starts BonjourAdvertiser.
    s_loop = _start_server(tmp_path / "loop", bind_host="127.0.0.1", advertise_bonjour=None)
    try:
        assert s_loop.bonjour_advertising is False
        assert calls == []
    finally:
        s_loop.shutdown()

    # 2. Explicit advertise_bonjour=True starts advertiser with safe TXT (NO token/secret!),
    #    refreshes on set_local_node_id, and ALWAYS stops on shutdown.
    s_adv = _start_server(
        tmp_path / "adv",
        bind_host="127.0.0.1",
        token="secret-should-never-leak-into-mdns-txt",
        advertise_bonjour=True,
    )
    try:
        assert s_adv.bonjour_advertising is True
        start_events = [c for c in calls if c["action"] == "start"]
        assert len(start_events) == 1
        assert start_events[0]["port"] == s_adv.port
        txt0 = start_events[0]["txt"]
        assert txt0["proto"] == "http"
        assert "ver" in txt0
        assert "node_id" in txt0
        for forbidden in ("token", "secret", "auth", "bearer"):
            assert forbidden not in {k.lower() for k in txt0}
        assert "secret-should-never-leak" not in json.dumps(txt0)

        # Updating local node_id refreshes the Bonjour advertisement cleanly.
        s_adv.set_local_node_id("lab-m5")
        start_events = [c for c in calls if c["action"] == "start"]
        assert len(start_events) == 2
        assert start_events[-1]["name"] == "fast-worker-lab-m5"
        assert start_events[-1]["txt"]["node_id"] == "lab-m5"
    finally:
        s_adv.shutdown()

    assert s_adv.bonjour_advertising is False
    adv_objs = [c["obj"] for c in calls if c["action"] == "init"]
    assert len(adv_objs) == 2
    assert all(obj.stopped for obj in adv_objs)

    # 3. Auto-enable rule: non-loopback on darwin respects FAST_WORKER_BONJOUR=0 and explicit False.
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("FAST_WORKER_BONJOUR", "1")
    cfg_lan = CoordinatorConfig(
        state_dir=tmp_path / "lan",
        bind_host="0.0.0.0",
        token="lan-token-abc123",
        advertise_bonjour=None,
    )
    srv_lan = CoordinatorServer(cfg_lan)
    assert srv_lan._should_advertise_bonjour() is True

    monkeypatch.setenv("FAST_WORKER_BONJOUR", "0")
    assert srv_lan._should_advertise_bonjour() is False

    monkeypatch.setenv("FAST_WORKER_BONJOUR", "1")
    cfg_no = CoordinatorConfig(
        state_dir=tmp_path / "lan_no",
        bind_host="0.0.0.0",
        token="lan-token-abc123",
        advertise_bonjour=False,
    )
    assert CoordinatorServer(cfg_no)._should_advertise_bonjour() is False

    # Off-Darwin auto-disables when advertise_bonjour=None.
    monkeypatch.setattr(sys, "platform", "linux")
    assert srv_lan._should_advertise_bonjour() is False


def test_resolve_coordinator_url_bonjour_mocked_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Non-bonjour URLs pass through unmodified.
    assert resolve_coordinator_url("http://127.0.0.1:7742/") == "http://127.0.0.1:7742/"

    seen_calls: list[dict[str, Any]] = []

    def _fake_discover(
        *,
        timeout_sec: float = 2.0,
        service_type: str = "_fast-worker._tcp",
        node_id: str | None = None,
    ) -> list[DiscoveredCoordinator]:
        seen_calls.append({"timeout_sec": timeout_sec, "node_id": node_id})
        if node_id == "missing-node":
            return []
        return [
            DiscoveredCoordinator(
                name="fast-worker-studio-m5",
                host="studio-m5.local",
                port=7742,
                url="http://studio-m5.local:7742",
                node_id="studio-m5",
                version="0.1.0",
                txt={"node_id": "studio-m5", "ver": "0.1.0", "proto": "http"},
            )
        ]

    monkeypatch.setattr("fast_worker.discovery.discover_coordinators", _fake_discover)

    assert resolve_coordinator_url("bonjour", timeout_sec=1.2) == "http://studio-m5.local:7742"
    assert seen_calls[-1] == {"timeout_sec": 1.2, "node_id": None}

    assert resolve_coordinator_url("bonjour://") == "http://studio-m5.local:7742"
    assert seen_calls[-1]["node_id"] is None

    assert resolve_coordinator_url("bonjour://studio-m5", timeout_sec=0.8) == "http://studio-m5.local:7742"
    assert seen_calls[-1] == {"timeout_sec": 0.8, "node_id": "studio-m5"}

    with pytest.raises(CoordinatorUnreachableError) as exc_info:
        resolve_coordinator_url("bonjour://missing-node", timeout_sec=0.5)
    assert isinstance(exc_info.value, ConnectionError)
    assert "missing-node" in str(exc_info.value)

    # connect_or_autostart integrates resolve_coordinator_url cleanly.
    server = _start_server(tmp_path / "coord_bonjour_connect")
    try:
        monkeypatch.setattr(
            "fast_worker.discovery.discover_coordinators",
            lambda **kw: [
                DiscoveredCoordinator(
                    name="fast-worker-local",
                    host="127.0.0.1",
                    port=server.port,
                    url=server.url,
                    node_id="local-node",
                )
            ],
        )
        tok_file = tmp_path / "bonjour_tok"
        tok_file.write_text(server.token + "\n", encoding="utf-8")
        os.chmod(tok_file, 0o600)
        client = connect_or_autostart(url="bonjour://local-node", token_file=tok_file, auto_start=False)
        assert client is not None
        assert client.base_url == server.url
        assert client.health()["ok"] is True
    finally:
        server.shutdown()


@pytest.mark.skipif(sys.platform != "darwin", reason="Live mDNSResponder Bonjour test is Darwin-only")
def test_bonjour_live_darwin_coordinator_discovery_roundtrip(tmp_path: Path) -> None:
    unique_node = f"fw-w2b-{os.getpid()}-{int(time.time() * 1000) % 100000}"
    server = _start_server(tmp_path / "live_bonjour", bind_host="127.0.0.1", advertise_bonjour=True)
    try:
        server.set_local_node_id(unique_node)
        if not server.bonjour_advertising:
            pytest.skip("mDNSResponder registration unavailable in this environment")
        resolved = resolve_coordinator_url(f"bonjour://{unique_node}", timeout_sec=3.0)
        assert resolved.endswith(f":{server.port}")
    finally:
        server.shutdown()
    assert server.bonjour_advertising is False


# ---------------------------------------------------------------------------
# 4. E2E WorkerAgent Cooperative GPU Pause & Resume (User + Slot Reuse)
# ---------------------------------------------------------------------------


def test_agent_e2e_user_gpu_pause_frees_slot_for_second_gpu_job_then_resumes(
    tmp_path: Path,
) -> None:
    fake_pkg_root = _write_fake_mlx_package(tmp_path / "fake_site")
    ready1 = tmp_path / "ready1.flag"
    done1 = tmp_path / "done1.flag"
    out1 = tmp_path / "out1.json"
    script1 = _write_mlx_loop_script(
        tmp_path / "mlx_job1.py",
        ready_file=ready1,
        done_file=done1,
        out_file=out1,
    )
    lock_path = tmp_path / "gpu_e2e.lock"

    server = _start_server(tmp_path / "coord_e2e")
    probe = _FakeProbe(node_id="studio-e2e")
    client = HttpCoordinatorClient(server.url, token=server.token)
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "agent_e2e",
            node_id="studio-e2e",
            legacy_gpu_lock_path=str(lock_path),
            burden_interval_sec=0.15,
            claim_poll_sec=0.05,
            lease_ttl_sec=10.0,
            lease_heartbeat_sec=0.08,
            enable_kernel_events=True,
        ),
        probe=probe,
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    agent.start()
    try:
        _wait_until(
            lambda: any(n.node_id == "studio-e2e" for n in client.status().nodes),
            message="agent failed to register",
        )

        # Submit Job 1 (gpu_pausable=True) with synthetic mlx.core.
        spec1 = JobSpec.from_profile(
            Profile.GPU,
            [sys.executable, str(script1)],
            gpu_pausable=True,
            est_sec=300.0,
            sync_mode="none",
            python_mode="none",
            env={"PYTHONPATH": str(fake_pkg_root)},
            cwd=str(tmp_path),
        )
        job1_id = client.submit_job(spec1).job_id

        _wait_until(lambda: ready1.exists(), message="Job 1 did not start fake mlx loop")
        assert ready1.read_text(encoding="utf-8") == "True"

        # User pauses Job 1 via coordinator HTTP API.
        client.pause_job(job1_id)
        _wait_until(
            lambda: client.get_job(job1_id).paused is True,
            message="Job 1 did not enter paused state on coordinator",
        )
        j1_paused = client.get_job(job1_id)
        assert j1_paused.paused is True
        assert j1_paused.paused_gpu_uma_mib == pytest.approx(64.0, abs=1.0)

        # Submit Job 2 (GPU) that waits on a flag so we can ALSO verify resume_job
        # waits safely while Job 2 holds the GPU, then resumes after Job 2 finishes!
        ready2 = tmp_path / "ready2.flag"
        done2 = tmp_path / "done2.flag"
        script2 = tmp_path / "gpu_job2.py"
        script2.write_text(
            "import pathlib, time\n"
            f"pathlib.Path({str(ready2)!r}).write_text('running', encoding='utf-8')\n"
            f"p = pathlib.Path({str(done2)!r})\n"
            "while not p.exists():\n"
            "    time.sleep(0.01)\n"
            "print('job2-complete', flush=True)\n",
            encoding="utf-8",
        )
        spec2 = JobSpec.from_profile(
            Profile.GPU,
            [sys.executable, str(script2)],
            est_sec=10.0,
            sync_mode="none",
            python_mode="none",
            cwd=str(tmp_path),
        )
        job2_id = client.submit_job(spec2).job_id

        # Job 2 MUST start and run on the SAME node while Job 1 is paused!
        _wait_until(lambda: ready2.exists(), message="Job 2 did not run while Job 1 was paused")
        assert client.get_job(job2_id).node_id == "studio-e2e"
        assert client.get_job(job1_id).paused is True

        # Request resume of Job 1 WHILE Job 2 is still actively holding the GPU:
        # Job 1 MUST stay paused until Job 2 completes!
        client.resume_job(job1_id)
        time.sleep(0.25)
        assert client.get_job(job1_id).paused is True

        # Let Job 2 finish; Job 1 should now automatically resume and complete cleanly.
        done2.write_text("ok", encoding="utf-8")
        _wait_until(
            lambda: client.get_job(job2_id).state == JobState.SUCCEEDED,
            message="Job 2 did not succeed",
        )
        assert client.get_job(job2_id).exit_code == 0

        _wait_until(
            lambda: client.get_job(job1_id).paused is False,
            message="Job 1 did not resume after Job 2 finished",
        )
        assert client.get_job(job1_id).paused_gpu_uma_mib == 0.0

        done1.write_text("ok", encoding="utf-8")
        _wait_until(
            lambda: client.get_job(job1_id).state == JobState.SUCCEEDED,
            message="Job 1 did not succeed after resume",
        )
        j1_done = client.get_job(job1_id)
        assert j1_done.exit_code == 0

        child_res = json.loads(out1.read_text(encoding="utf-8"))
        assert child_res["wrapped"] is True
        assert child_res["clear_cache_calls"] >= 1
        assert 0 in child_res["wired_history"]
        assert child_res["wired_history"][-1] == 512 * 1024 * 1024
    finally:
        agent.shutdown()
        server.shutdown()


# ---------------------------------------------------------------------------
# 5. E2E WorkerAgent Automatic GPU Pause Preemption & Auto-Resume
# ---------------------------------------------------------------------------


def test_agent_e2e_auto_gpu_preemption_for_urgent_job_then_auto_resume(
    tmp_path: Path,
) -> None:
    fake_pkg_root = _write_fake_mlx_package(tmp_path / "fake_site_preempt")
    ready1 = tmp_path / "ready_p1.flag"
    done1 = tmp_path / "done_p1.flag"
    out1 = tmp_path / "out_p1.json"
    script1 = _write_mlx_loop_script(
        tmp_path / "mlx_p1.py",
        ready_file=ready1,
        done_file=done1,
        out_file=out1,
    )
    lock_path = tmp_path / "gpu_preempt.lock"

    server = _start_server(tmp_path / "coord_preempt")
    probe = _FakeProbe(node_id="studio-preempt")
    client = HttpCoordinatorClient(server.url, token=server.token)
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "agent_preempt",
            node_id="studio-preempt",
            legacy_gpu_lock_path=str(lock_path),
            burden_interval_sec=0.15,
            claim_poll_sec=0.05,
            lease_ttl_sec=10.0,
            lease_heartbeat_sec=0.08,
            enable_kernel_events=False,
        ),
        probe=probe,
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    agent.start()
    try:
        _wait_until(
            lambda: any(n.node_id == "studio-preempt" for n in client.status().nodes),
            message="agent failed to register",
        )

        # Submit lower-priority long gpu_pausable job (priority=0).
        spec1 = JobSpec.from_profile(
            Profile.GPU,
            [sys.executable, str(script1)],
            gpu_pausable=True,
            priority=0,
            est_sec=600.0,
            sync_mode="none",
            python_mode="none",
            env={"PYTHONPATH": str(fake_pkg_root)},
            cwd=str(tmp_path),
        )
        job1_id = client.submit_job(spec1).job_id
        _wait_until(lambda: ready1.exists(), message="Job 1 did not start")

        # Submit higher-priority urgent GPU job (priority=-10, lower int = more urgent).
        urgent_ran = tmp_path / "urgent_ran.flag"
        urgent_script = tmp_path / "urgent_gpu.py"
        urgent_script.write_text(
            "import pathlib, time\n"
            f"pathlib.Path({str(urgent_ran)!r}).write_text('ran', encoding='utf-8')\n"
            "time.sleep(0.12)\n"
            "print('urgent-done', flush=True)\n",
            encoding="utf-8",
        )
        spec_urgent = JobSpec.from_profile(
            Profile.GPU,
            [sys.executable, str(urgent_script)],
            priority=-10,
            est_sec=10.0,
            sync_mode="none",
            python_mode="none",
            cwd=str(tmp_path),
        )
        urgent_id = client.submit_job(spec_urgent).job_id

        # Agent MUST automatically pause Job 1, run urgent job to SUCCEEDED on the SAME node,
        # and then automatically resume Job 1!
        _wait_until(
            lambda: client.get_job(urgent_id).state == JobState.SUCCEEDED,
            timeout=10.0,
            message="Urgent GPU job did not preempt and finish",
        )
        assert urgent_ran.exists()
        assert client.get_job(urgent_id).node_id == "studio-preempt"
        assert client.get_job(urgent_id).exit_code == 0

        _wait_until(
            lambda: client.get_job(job1_id).paused is False,
            timeout=8.0,
            message="Job 1 did not auto-resume after urgent job finished",
        )

        done1.write_text("ok", encoding="utf-8")
        _wait_until(
            lambda: client.get_job(job1_id).state == JobState.SUCCEEDED,
            timeout=8.0,
            message="Job 1 did not succeed after auto-resume",
        )
        assert client.get_job(job1_id).exit_code == 0

        child_res = json.loads(out1.read_text(encoding="utf-8"))
        assert child_res["clear_cache_calls"] >= 1
        assert 0 in child_res["wired_history"]
    finally:
        agent.shutdown()
        server.shutdown()


# ---------------------------------------------------------------------------
# 6. Instant Kernel Event Push (DarwinKernelEventMonitor) in WorkerAgent
# ---------------------------------------------------------------------------


def test_agent_kernel_events_memory_pressure_and_thermal_instant_reaction(
    tmp_path: Path,
) -> None:
    server = _start_server(tmp_path / "coord_ke")
    probe = _FakeProbe(node_id="studio-ke")
    monitor = _FakeKernelEventMonitor(supported=True)
    client = HttpCoordinatorClient(server.url, token=server.token)

    # Spy placement backend to track demote/promote calls cleanly.
    demote_events: list[int] = []
    promote_events: list[int] = []

    class _SpyPlacement(NoopPlacement):
        def demote_pgid(self, pgid: int) -> list[int]:
            demote_events.append(pgid)
            return [pgid]

        def promote_pgid(self, pgid: int) -> list[int]:
            promote_events.append(pgid)
            return [pgid]

    # Long burden interval (30s) so ONLY instant kernel push wakes thermal/pressure heartbeats!
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "agent_ke",
            node_id="studio-ke",
            legacy_gpu_lock_path=str(tmp_path / "ke.lock"),
            burden_interval_sec=30.0,
            claim_poll_sec=0.05,
            lease_ttl_sec=10.0,
            lease_heartbeat_sec=0.1,
            enable_kernel_events=True,
        ),
        probe=probe,
        executor=JobExecutor(placement_backend=_SpyPlacement()),
        kernel_event_monitor=monitor,
    )
    agent.start()
    try:
        _wait_until(
            lambda: any(n.node_id == "studio-ke" for n in client.status().nodes),
            message="agent failed to register",
        )

        # Launch a pausable + demotable untimed CPU job and a non-pausable CPU job.
        ready_p = tmp_path / "cpu_p_ready.flag"
        done_all = tmp_path / "cpu_done.flag"
        cpu_script = tmp_path / "cpu_loop.py"
        cpu_script.write_text(
            "import pathlib, sys, time\n"
            "pathlib.Path(sys.argv[1]).write_text('ok', encoding='utf-8')\n"
            "p = pathlib.Path(sys.argv[2])\n"
            "while not p.exists():\n"
            "    time.sleep(0.02)\n",
            encoding="utf-8",
        )
        ready_np = tmp_path / "cpu_np_ready.flag"

        j_pausable_id = client.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                [sys.executable, str(cpu_script), str(ready_p), str(done_all)],
                pausable=True,
                demotable=True,
                sync_mode="none",
                python_mode="none",
                cwd=str(tmp_path),
            )
        ).job_id
        j_nonpausable_id = client.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                [sys.executable, str(cpu_script), str(ready_np), str(done_all)],
                pausable=False,
                demotable=False,
                sync_mode="none",
                python_mode="none",
                cwd=str(tmp_path),
            )
        ).job_id

        _wait_until(
            lambda: ready_p.exists() and ready_np.exists(),
            message="CPU test jobs did not start",
        )

        # Grab active handles to inspect trigger_watchdog_now() reaction directly.
        with agent._state_lock:
            h_pausable = agent._active_jobs[j_pausable_id].handle
            h_nonpausable = agent._active_jobs[j_nonpausable_id].handle
        assert h_pausable is not None and h_nonpausable is not None

        watchdog_calls: list[str] = []
        orig_trig_p = h_pausable.trigger_watchdog_now
        orig_trig_np = h_nonpausable.trigger_watchdog_now

        def _spy_trig_p() -> None:
            watchdog_calls.append(j_pausable_id)
            orig_trig_p()

        def _spy_trig_np() -> None:
            watchdog_calls.append(j_nonpausable_id)
            orig_trig_np()

        h_pausable.trigger_watchdog_now = _spy_trig_p  # type: ignore[method-assign]
        h_nonpausable.trigger_watchdog_now = _spy_trig_np  # type: ignore[method-assign]

        # 1. memory_pressure_warn -> triggers watchdogs + samples burden + demotes immediately!
        samples_before = probe.sample_calls
        t_warn = time.monotonic()
        monitor.push("memory_pressure_warn")
        _wait_until(
            lambda: (
                j_pausable_id in watchdog_calls
                and j_nonpausable_id in watchdog_calls
                and len(demote_events) >= 1
                and probe.sample_calls > samples_before
            ),
            timeout=2.0,
            message="memory_pressure_warn did not trigger immediate watchdog + demotion",
        )
        assert (time.monotonic() - t_warn) < 1.5
        assert h_pausable.is_demoted is True
        assert h_pausable.is_paused is False

        # 2. memory_pressure_critical -> triggers watchdogs + pauses pausable job only!
        watchdog_calls.clear()
        monitor.push("memory_pressure_critical")
        _wait_until(
            lambda: h_pausable.is_paused is True and j_pausable_id in watchdog_calls,
            timeout=2.0,
            message="memory_pressure_critical did not pause untimed pausable job",
        )
        assert h_nonpausable.is_paused is False

        # 3. memory_pressure_normal -> resumes pressure-paused job & promotes!
        monitor.push("memory_pressure_normal")
        _wait_until(
            lambda: h_pausable.is_paused is False and h_pausable.is_demoted is False,
            timeout=2.0,
            message="memory_pressure_normal did not resume/promote job",
        )
        assert len(promote_events) >= 1

        # 4. thermal_pressure_changed -> immediately refreshes & pushes node heartbeat
        #    well before the 30s burden_interval_sec!
        probe.update_sample(thermal_state="serious")
        t_therm = time.monotonic()
        monitor.push("thermal_pressure_changed")
        _wait_until(
            lambda: any(
                n.node_id == "studio-ke" and n.telemetry.thermal_state == "serious"
                for n in client.status().nodes
            ),
            timeout=2.0,
            message="thermal_pressure_changed did not push fresh node heartbeat promptly",
        )
        assert (time.monotonic() - t_therm) < 2.0

        # Finish jobs cleanly.
        done_all.write_text("ok", encoding="utf-8")
        _wait_until(
            lambda: (
                client.get_job(j_pausable_id).state == JobState.SUCCEEDED
                and client.get_job(j_nonpausable_id).state == JobState.SUCCEEDED
            ),
            timeout=6.0,
        )
    finally:
        agent.shutdown()
        server.shutdown()

    assert monitor.closed is True


def test_agent_kernel_memory_pressure_critical_pauses_gpu_pausable_job(
    tmp_path: Path,
) -> None:
    fake_pkg_root = _write_fake_mlx_package(tmp_path / "fake_site_ke_gpu")
    ready1 = tmp_path / "ke_gpu_ready.flag"
    done1 = tmp_path / "ke_gpu_done.flag"
    out1 = tmp_path / "ke_gpu_out.json"
    script1 = _write_mlx_loop_script(
        tmp_path / "ke_gpu_loop.py",
        ready_file=ready1,
        done_file=done1,
        out_file=out1,
    )
    server = _start_server(tmp_path / "coord_ke_gpu")
    monitor = _FakeKernelEventMonitor(supported=True)
    client = HttpCoordinatorClient(server.url, token=server.token)
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "agent_ke_gpu",
            node_id="studio-ke-gpu",
            legacy_gpu_lock_path=str(tmp_path / "ke_gpu.lock"),
            burden_interval_sec=30.0,
            claim_poll_sec=0.05,
            lease_ttl_sec=10.0,
            lease_heartbeat_sec=0.08,
            enable_kernel_events=True,
        ),
        probe=_FakeProbe(node_id="studio-ke-gpu"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
        kernel_event_monitor=monitor,
    )
    agent.start()
    try:
        _wait_until(
            lambda: any(n.node_id == "studio-ke-gpu" for n in client.status().nodes),
            message="agent failed to register",
        )
        job_id = client.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                [sys.executable, str(script1)],
                gpu_pausable=True,
                sync_mode="none",
                python_mode="none",
                env={"PYTHONPATH": str(fake_pkg_root)},
                cwd=str(tmp_path),
            )
        ).job_id
        _wait_until(lambda: ready1.exists(), message="gpu_pausable job did not start")

        # Critical memory pressure cooperatively pauses the untimed gpu_pausable job!
        monitor.push("memory_pressure_critical")
        _wait_until(
            lambda: client.get_job(job_id).paused is True,
            timeout=3.0,
            message="memory_pressure_critical did not cooperatively pause gpu_pausable job",
        )
        assert client.get_job(job_id).paused_gpu_uma_mib == pytest.approx(64.0, abs=1.0)

        # Returning to normal memory pressure resumes it automatically!
        monitor.push("memory_pressure_normal")
        _wait_until(
            lambda: client.get_job(job_id).paused is False,
            timeout=3.0,
            message="memory_pressure_normal did not resume gpu_pausable job",
        )

        done1.write_text("ok", encoding="utf-8")
        _wait_until(
            lambda: client.get_job(job_id).state == JobState.SUCCEEDED,
            timeout=6.0,
        )
        child_res = json.loads(out1.read_text(encoding="utf-8"))
        assert child_res["clear_cache_calls"] >= 1
        assert 0 in child_res["wired_history"]
    finally:
        agent.shutdown()
        server.shutdown()
    assert monitor.closed is True


# ---------------------------------------------------------------------------
# 7. WorkerAgent Bonjour Startup & DHCP Failover Re-Discovery
# ---------------------------------------------------------------------------


def test_agent_bonjour_startup_and_dhcp_failover_rediscovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared_tok = "shared-dhcp-failover-token-123456"
    srv_a = _start_server(tmp_path / "coord_a", token=shared_tok)
    srv_b = _start_server(tmp_path / "coord_b", token=shared_tok)
    try:
        srv_a.set_local_node_id("coord-main")
        srv_b.set_local_node_id("coord-main")

        target_box = {"url": srv_a.url, "port": srv_a.port}

        def _fake_discover(**kw: Any) -> list[DiscoveredCoordinator]:
            return [
                DiscoveredCoordinator(
                    name="fast-worker-coord-main",
                    host="127.0.0.1",
                    port=target_box["port"],
                    url=target_box["url"],
                    node_id="coord-main",
                    version="0.1.0",
                )
            ]

        monkeypatch.setattr("fast_worker.discovery.discover_coordinators", _fake_discover)

        # Start with a stale client URL; agent resolves bonjour://coord-main at startup to srv_a!
        client = HttpCoordinatorClient("http://127.0.0.1:1", token=shared_tok, timeout_sec=0.4)
        agent = WorkerAgent(
            client,
            AgentConfig(
                state_dir=tmp_path / "agent_failover",
                node_id="worker-dhcp",
                legacy_gpu_lock_path=str(tmp_path / "dhcp.lock"),
                burden_interval_sec=0.08,
                claim_poll_sec=0.1,
                enable_kernel_events=False,
                coordinator_url="bonjour://coord-main",
                bonjour_failover_threshold=2,
            ),
            probe=_FakeProbe(node_id="worker-dhcp"),
            executor=JobExecutor(placement_backend=NoopPlacement()),
        )
        agent.start()
        try:
            # Verify initial startup bound to Coordinator A and registered.
            client_a = HttpCoordinatorClient(srv_a.url, token=shared_tok)
            _wait_until(
                lambda: any(n.node_id == "worker-dhcp" for n in client_a.status().nodes),
                timeout=5.0,
                message="agent did not bind/register on Coordinator A via Bonjour",
            )
            assert client.base_url == srv_a.url

            # Simulate DHCP IP/port change: shut down Coordinator A and advertise Coordinator B!
            target_box["url"] = srv_b.url
            target_box["port"] = srv_b.port
            srv_a.shutdown()

            # After consecutive transport failures, agent MUST automatically re-discover & re-bind to B!
            client_b = HttpCoordinatorClient(srv_b.url, token=shared_tok)
            _wait_until(
                lambda: (
                    client.base_url == srv_b.url
                    and any(n.node_id == "worker-dhcp" for n in client_b.status().nodes)
                ),
                timeout=6.0,
                message="agent did not failover via Bonjour to Coordinator B",
            )
        finally:
            agent.shutdown()
    finally:
        srv_a.shutdown()
        srv_b.shutdown()


def test_agent_remote_lan_bonjour_fallback_rediscovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    srv_b = _start_server(tmp_path / "coord_lan_b")
    try:
        srv_b.set_local_node_id("lab-coord")
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(
            "fast_worker.discovery.discover_coordinators",
            lambda **kw: [
                DiscoveredCoordinator(
                    name="fast-worker-lab-coord",
                    host="127.0.0.1",
                    port=srv_b.port,
                    url=srv_b.url,
                    node_id="lab-coord",
                    version="0.1.0",
                )
            ],
        )
        # RFC-1918 LAN IP simulating a coordinator whose DHCP address moved.
        client = HttpCoordinatorClient("http://192.168.1.20:7742", token=srv_b.token, timeout_sec=0.3)
        agent = WorkerAgent(
            client,
            AgentConfig(
                state_dir=tmp_path / "agent_lan_fallback",
                node_id="worker-lan",
                enable_kernel_events=False,
                coordinator_url="http://192.168.1.20:7742",
                bonjour_fallback=True,
                bonjour_failover_threshold=2,
            ),
            probe=_FakeProbe(node_id="worker-lan"),
            executor=JobExecutor(placement_backend=NoopPlacement()),
        )
        agent._known_coordinator_node_id = "lab-coord"
        assert agent._try_bonjour_rebind(reason="test_dhcp_change") is True
        assert client.base_url == srv_b.url
    finally:
        srv_b.shutdown()


# ---------------------------------------------------------------------------
# 8. CLI Tests: --gpu-pausable, pause/resume, discover, --bonjour, status
# ---------------------------------------------------------------------------


class _CliFakeClient:
    """Minimal fake client implementing job pause/resume + queue update + status."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.jobs: dict[str, JobRecord] = {}
        self.queues: dict[str, QueueConfig] = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}
        self.nodes: list[NodeRecord] = []

    def submit_job(self, spec: JobSpec) -> JobRecord:
        self.calls.append(("submit_job", {"spec": spec}))
        rec = JobRecord(
            job_id="j-cli-1",
            spec=spec,
            state=JobState.QUEUED,
            created_at=1700000000.0,
            enqueued_at=1700000000.0,
        )
        self.jobs[rec.job_id] = rec
        return rec

    def submit_job_result(self, spec: JobSpec) -> SubmitJobResult:
        return SubmitJobResult(job=self.submit_job(spec), deduped=False)

    def get_job(self, job_id: str) -> JobRecord:
        if job_id not in self.jobs:
            raise NotFoundError(f"Job {job_id!r} not found")
        rec = self.jobs[job_id]
        # For `run` tests, immediately transition to SUCCEEDED on first poll.
        done = replace(rec, state=JobState.SUCCEEDED, exit_code=0)
        self.jobs[job_id] = done
        return done

    def read_job_logs(
        self,
        job_id: str,
        *,
        offset: int = 0,
        limit: int = 65536,
        wait_ms: int = 0,
    ) -> Any:
        from fast_worker.protocol import LogChunk

        return LogChunk(data=b"", next_offset=offset, eof=True)

    def pause_job(self, job_id: str) -> JobRecord:
        self.calls.append(("pause_job", {"job_id": job_id}))
        if job_id not in self.jobs:
            raise NotFoundError(f"Job {job_id!r} not found")
        rec = replace(self.jobs[job_id], pause_requested=True)
        self.jobs[job_id] = rec
        return rec

    def resume_job(self, job_id: str) -> JobRecord:
        self.calls.append(("resume_job", {"job_id": job_id}))
        if job_id not in self.jobs:
            raise NotFoundError(f"Job {job_id!r} not found")
        rec = replace(self.jobs[job_id], pause_requested=False)
        self.jobs[job_id] = rec
        return rec

    def update_queue(self, name: str, updates: dict[str, Any]) -> QueueConfig:
        self.calls.append(("update_queue", {"name": name, "updates": dict(updates)}))
        if name not in self.queues:
            raise NotFoundError(f"Queue {name!r} not found")
        q = self.queues[name]
        q2 = replace(q, paused=bool(updates.get("paused", q.paused)))
        self.queues[name] = q2
        return q2

    def status(self, **kwargs: Any) -> ClusterStatus:
        return ClusterStatus(
            nodes=list(self.nodes),
            queues=list(self.queues.values()),
            jobs=list(self.jobs.values()),
            server_time=1700000100.0,
        )


def test_cli_gpu_pausable_flag_on_submit_and_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = _CliFakeClient()
    monkeypatch.setattr(cli, "_connect_client", lambda args, **kw: fake)

    rc = cli.main(["submit", "--profile", "gpu", "--gpu-pausable", "--sync", "none", "--", "python", "train.py"])
    assert rc == 0
    spec_sub = fake.calls[-1][1]["spec"]
    assert isinstance(spec_sub, JobSpec)
    assert spec_sub.gpu_pausable is True
    assert spec_sub.pausable is False

    rc2 = cli.main(["submit", "--profile", "gpu", "--no-gpu-pausable", "--sync", "none", "--", "python", "train.py"])
    assert rc2 == 0
    assert fake.calls[-1][1]["spec"].gpu_pausable is False

    rc3 = cli.main(["run", "--profile", "gpu", "--gpu-pausable", "--sync", "none", "--", "python", "train.py"])
    assert rc3 == 0
    assert fake.calls[-1][1]["spec"].gpu_pausable is True
    capsys.readouterr()


def test_cli_pause_and_resume_job_text_json_and_queue_compat(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = _CliFakeClient()
    fake.jobs["j-gpu-9"] = JobRecord(
        job_id="j-gpu-9",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True),
        state=JobState.RUNNING,
        node_id="studio-node",
        created_at=1700000000.0,
        enqueued_at=1700000000.0,
    )
    monkeypatch.setattr(cli, "_connect_client", lambda args, **kw: fake)

    # Job pause text & JSON.
    assert cli.main(["pause", "j-gpu-9"]) == 0
    out = capsys.readouterr().out
    assert "j-gpu-9" in out and "pause_requested=True" in out

    assert cli.main(["pause", "j-gpu-9", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["job_id"] == "j-gpu-9"
    assert payload["pause_requested"] is True

    # Job resume text & JSON.
    assert cli.main(["resume", "j-gpu-9"]) == 0
    out = capsys.readouterr().out
    assert "j-gpu-9" in out and "pause_requested=False" in out

    assert cli.main(["resume", "j-gpu-9", "--json"]) == 0
    payload_r = json.loads(capsys.readouterr().out)
    assert payload_r["job_id"] == "j-gpu-9"
    assert payload_r["pause_requested"] is False

    # Backward-compatible queue pause/resume still works when target is a queue name!
    assert cli.main(["pause", "gpu"]) == 0
    assert "queue gpu: paused" in capsys.readouterr().out
    assert fake.queues["gpu"].paused is True

    assert cli.main(["resume", "gpu", "--json"]) == 0
    q_json = json.loads(capsys.readouterr().out)
    assert q_json["name"] == "gpu"
    assert q_json["paused"] is False

    # Mistyped target MUST fail with non-zero exit & NotFound error (never fabricate queue!).
    assert cli.main(["pause", "typo-nonexistent"]) == 1
    err_p = capsys.readouterr().err
    assert "not found" in err_p.lower()
    assert "typo-nonexistent" not in fake.queues

    assert cli.main(["resume", "typo-nonexistent"]) == 1
    err_r = capsys.readouterr().err
    assert "not found" in err_r.lower()

    # Explicit --job and --queue disambiguation flags strictly scope the lookup.
    assert cli.main(["pause", "--job", "gpu"]) == 1
    capsys.readouterr()
    assert fake.queues["gpu"].paused is False

    assert cli.main(["pause", "--queue", "j-gpu-9"]) == 1
    capsys.readouterr()
    assert fake.jobs["j-gpu-9"].pause_requested is False

    assert cli.main(["pause", "--job", "j-gpu-9"]) == 0
    capsys.readouterr()
    assert fake.jobs["j-gpu-9"].pause_requested is True
    assert cli.main(["resume", "--job", "j-gpu-9"]) == 0
    capsys.readouterr()
    assert fake.jobs["j-gpu-9"].pause_requested is False

    assert cli.main(["pause", "--queue", "gpu"]) == 0
    capsys.readouterr()
    assert fake.queues["gpu"].paused is True
    assert cli.main(["resume", "--queue", "gpu"]) == 0
    capsys.readouterr()
    assert fake.queues["gpu"].paused is False


def test_cli_discover_text_and_json(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sample_coords = [
        DiscoveredCoordinator(
            name="fast-worker-lab-m5",
            host="lab-m5.local",
            port=7742,
            url="http://lab-m5.local:7742",
            node_id="lab-m5",
            version="0.1.0",
            txt={"node_id": "lab-m5", "ver": "0.1.0", "proto": "http"},
        )
    ]
    seen_kw: list[dict[str, Any]] = []

    def _fake_discover(**kw: Any) -> list[DiscoveredCoordinator]:
        seen_kw.append(kw)
        return sample_coords

    monkeypatch.setattr("fast_worker.discovery.discover_coordinators", _fake_discover)

    assert cli.main(["discover", "--timeout", "1.5"]) == 0
    out = capsys.readouterr().out
    assert "NAME" in out and "NODE_ID" in out and "URL" in out and "VERSION" in out
    assert "fast-worker-lab-m5" in out
    assert "lab-m5" in out
    assert "http://lab-m5.local:7742" in out
    assert "0.1.0" in out
    assert seen_kw[-1]["timeout_sec"] == pytest.approx(1.5)

    assert cli.main(["discover", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data, dict) and isinstance(data.get("coordinators"), list)
    assert len(data["coordinators"]) == 1
    assert data["coordinators"][0]["node_id"] == "lab-m5"
    assert data["coordinators"][0]["url"] == "http://lab-m5.local:7742"

    monkeypatch.setattr("fast_worker.discovery.discover_coordinators", lambda **kw: [])
    assert cli.main(["discover"]) == 0
    assert "(no coordinators discovered)" in capsys.readouterr().out
    assert cli.main(["discover", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"coordinators": []}


def test_cli_bonjour_flags_and_status_paused_gpu_display(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = cli.build_parser()

    args_serve = parser.parse_args(["serve", "--bonjour"])
    assert args_serve.bonjour is True
    args_serve_no = parser.parse_args(["serve", "--no-bonjour"])
    assert args_serve_no.bonjour is False
    args_coord = parser.parse_args(["coordinator", "--bonjour"])
    assert args_coord.bonjour is True
    args_up = parser.parse_args(["up", "--no-bonjour"])
    assert args_up.bonjour is False
    args_agent = parser.parse_args(["agent", "--coordinator", "bonjour://lab-m5"])
    assert args_agent.coordinator == "bonjour://lab-m5"

    # Status shows [PAUSED] and `paused (1.5G live)` / `paused` for paused GPU jobs!
    fake = _CliFakeClient()
    fake.jobs["j-paused-uma"] = JobRecord(
        job_id="j-paused-uma",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True),
        state=JobState.RUNNING,
        node_id="studio-node",
        created_at=1700000000.0,
        enqueued_at=1700000000.0,
        started_at=1700000010.0,
        paused=True,
        pause_requested=True,
        paused_gpu_uma_mib=1536.0,
    )
    fake.jobs["j-paused-zero"] = JobRecord(
        job_id="j-paused-zero",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train2.py"], gpu_pausable=True),
        state=JobState.RUNNING,
        node_id="studio-node",
        created_at=1700000001.0,
        enqueued_at=1700000001.0,
        started_at=1700000011.0,
        paused=True,
        pause_requested=True,
        paused_gpu_uma_mib=0.0,
    )
    monkeypatch.setattr(cli, "_connect_client", lambda args, **kw: fake)

    assert cli.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "[PAUSED]" in out
    assert "paused (1.5G live)" in out
    assert "j-paused-zero" in out
    assert "paused" in out


# ---------------------------------------------------------------------------
# 9. Blind Review 2 Security, Concurrency & Edge-Case Regression Tests
# ---------------------------------------------------------------------------


def test_bonjour_security_fail_closed_pinning_ambiguity_and_tls_downgrade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_worker.agent import _is_remote_lan_url

    # 1. _is_remote_lan_url accepts ONLY RFC-1918, link-local, ULA, and .local mDNS hostnames.
    for allowed in (
        "http://10.0.0.5:7842",
        "http://172.16.0.5:7842",
        "http://172.31.255.1:7842",
        "http://192.168.1.20:7842",
        "http://169.254.1.2:7842",
        "http://[fe80::1]:7842",
        "http://[fd12:3456::1]:7842",
        "http://[fc00::1]:7842",
        "http://studio-m5.local:7842",
        "https://192.168.1.20:7842",
    ):
        assert _is_remote_lan_url(allowed) is True, f"expected LAN URL to be accepted: {allowed}"
    for rejected in (
        "http://127.0.0.1:7842",
        "http://localhost:7842",
        "http://[::1]:7842",
        "http://example.com:7842",
        "https://coord.public.example:7842",
        "http://192.0.2.10:7842",
        "http://100.64.1.2:7842",
        "http://8.8.8.8:7842",
        "http://172.15.0.1:7842",
        "http://172.32.0.1:7842",
        "http://.local:7842",
        "bonjour://lab-m5",
    ):
        assert _is_remote_lan_url(rejected) is False, f"expected non-LAN URL to be rejected: {rejected}"

    # 2. HttpCoordinatorClient.set_base_url forbids https:// -> http:// downgrade.
    tls_client = HttpCoordinatorClient("https://192.168.1.20:7842", token="tok-tls-123")
    with pytest.raises(ValidationError, match="downgrade"):
        tls_client.set_base_url("http://192.168.1.21:7842")
    assert tls_client.base_url == "https://192.168.1.20:7842"
    # Same-scheme https:// -> https:// update still succeeds.
    assert tls_client.set_base_url("https://192.168.1.21:7842") == "https://192.168.1.21:7842"

    # 3. resolve_coordinator_url fails closed on multi-responder ambiguity (both bare and pinned).
    two_coords = [
        DiscoveredCoordinator(
            name="fast-worker-alpha",
            host="alpha.local",
            port=7842,
            url="http://alpha.local:7842",
            node_id="alpha",
        ),
        DiscoveredCoordinator(
            name="fast-worker-beta",
            host="beta.local",
            port=7842,
            url="http://beta.local:7842",
            node_id="beta",
        ),
    ]
    monkeypatch.setattr("fast_worker.discovery.discover_coordinators", lambda **kw: list(two_coords))
    with pytest.raises(CoordinatorUnreachableError) as exc_ambig:
        resolve_coordinator_url("bonjour://")
    msg = str(exc_ambig.value)
    assert "alpha" in msg and "beta" in msg and "bonjour://<node_id>" in msg

    with pytest.raises(CoordinatorUnreachableError, match="Ambiguous|Multiple"):
        resolve_coordinator_url("bonjour://alpha")

    # 4. AgentConfig.bonjour_fallback defaults to False: static URL NEVER redirects by default.
    monkeypatch.setattr(sys, "platform", "darwin")
    single_lan = [
        DiscoveredCoordinator(
            name="fast-worker-lab-coord",
            host="192.168.1.99",
            port=7842,
            url="http://192.168.1.99:7842",
            node_id="lab-coord",
        )
    ]
    monkeypatch.setattr("fast_worker.discovery.discover_coordinators", lambda **kw: list(single_lan))

    cfg_default = AgentConfig(
        state_dir=tmp_path / "sec_default",
        node_id="w-sec",
        enable_kernel_events=False,
        coordinator_url="http://192.168.1.20:7842",
    )
    assert cfg_default.bonjour_fallback is False
    c_default = HttpCoordinatorClient("http://192.168.1.20:7842", token="tok-sec-1")
    ag_default = WorkerAgent(
        c_default,
        cfg_default,
        probe=_FakeProbe(node_id="w-sec"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    ag_default._known_coordinator_node_id = "lab-coord"
    assert ag_default._try_bonjour_rebind(reason="default_off", force=True) is False
    assert c_default.base_url == "http://192.168.1.20:7842"

    # 5. Opt-in bonjour_fallback=True with unpinned _known_coordinator_node_id=None fails closed!
    c_unpinned = HttpCoordinatorClient("http://192.168.1.20:7842", token="tok-sec-2")
    ag_unpinned = WorkerAgent(
        c_unpinned,
        AgentConfig(
            state_dir=tmp_path / "sec_unpinned",
            node_id="w-sec",
            enable_kernel_events=False,
            coordinator_url="http://192.168.1.20:7842",
            bonjour_fallback=True,
        ),
        probe=_FakeProbe(node_id="w-sec"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    assert ag_unpinned._known_coordinator_node_id is None
    assert ag_unpinned._try_bonjour_rebind(reason="unpinned", force=True) is False
    assert c_unpinned.base_url == "http://192.168.1.20:7842"

    # 6. Opt-in bonjour_fallback=True on a public domain fails closed even when pinned.
    c_pub = HttpCoordinatorClient("http://coord.example.com:7842", token="tok-sec-3")
    ag_pub = WorkerAgent(
        c_pub,
        AgentConfig(
            state_dir=tmp_path / "sec_pub",
            node_id="w-sec",
            enable_kernel_events=False,
            coordinator_url="http://coord.example.com:7842",
            bonjour_fallback=True,
        ),
        probe=_FakeProbe(node_id="w-sec"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    ag_pub._known_coordinator_node_id = "lab-coord"
    assert ag_pub._try_bonjour_rebind(reason="public_domain", force=True) is False
    assert c_pub.base_url == "http://coord.example.com:7842"

    # 7. _try_bonjour_rebind rejects ambiguous multi-responder LAN advertisements (len(found) != 1).
    monkeypatch.setattr("fast_worker.discovery.discover_coordinators", lambda **kw: list(two_coords))
    c_multi = HttpCoordinatorClient("http://192.168.1.20:7842", token="tok-sec-4")
    ag_multi = WorkerAgent(
        c_multi,
        AgentConfig(
            state_dir=tmp_path / "sec_multi",
            node_id="w-sec",
            enable_kernel_events=False,
            coordinator_url="http://192.168.1.20:7842",
            bonjour_fallback=True,
        ),
        probe=_FakeProbe(node_id="w-sec"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    ag_multi._known_coordinator_node_id = "alpha"
    assert ag_multi._try_bonjour_rebind(reason="multi_responder", force=True) is False
    assert c_multi.base_url == "http://192.168.1.20:7842"

    # 8. _try_bonjour_rebind refuses https:// -> http:// scheme downgrade!
    monkeypatch.setattr("fast_worker.discovery.discover_coordinators", lambda **kw: list(single_lan))
    c_https = HttpCoordinatorClient("https://192.168.1.20:7842", token="tok-sec-5")
    ag_https = WorkerAgent(
        c_https,
        AgentConfig(
            state_dir=tmp_path / "sec_https",
            node_id="w-sec",
            enable_kernel_events=False,
            coordinator_url="https://192.168.1.20:7842",
            bonjour_fallback=True,
        ),
        probe=_FakeProbe(node_id="w-sec"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    ag_https._known_coordinator_node_id = "lab-coord"
    assert ag_https._try_bonjour_rebind(reason="https_downgrade", force=True) is False
    assert c_https.base_url == "https://192.168.1.20:7842"

    # 9. Bare bonjour:// with 1 unique responder captures its node_id for subsequent pinned rebinds.
    c_bare = HttpCoordinatorClient("http://127.0.0.1:1", token="tok-sec-6")
    ag_bare = WorkerAgent(
        c_bare,
        AgentConfig(
            state_dir=tmp_path / "sec_bare",
            node_id="w-sec",
            enable_kernel_events=False,
            coordinator_url="bonjour://",
        ),
        probe=_FakeProbe(node_id="w-sec"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    assert ag_bare._known_coordinator_node_id is None
    assert ag_bare._try_bonjour_rebind(reason="bare_startup", force=True) is True
    assert c_bare.base_url == "http://192.168.1.99:7842"
    assert ag_bare._known_coordinator_node_id == "lab-coord"


def test_coordinator_standalone_health_bonjour_node_id_and_lock_free_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_free_observed: list[bool] = []
    srv_ref: list[CoordinatorServer] = []

    class _LockCheckAdvertiser:
        def __init__(self, name: str, port: int, **kw: Any) -> None:
            self.name = name
            self.port = port
            self.txt = dict(kw.get("txt") or {})
            self.is_running = False

        def start(self) -> bool:
            self.is_running = True
            return True

        def stop(self) -> None:
            self.is_running = False
            if srv_ref:
                # Verify another thread can acquire _lifecycle_lock while old_adv.stop() executes!
                acquired = [False]

                def _try_lock() -> None:
                    if srv_ref[0]._lifecycle_lock.acquire(blocking=False):
                        acquired[0] = True
                        srv_ref[0]._lifecycle_lock.release()

                t = threading.Thread(target=_try_lock)
                t.start()
                t.join(timeout=1.0)
                lock_free_observed.append(acquired[0])

    monkeypatch.setattr("fast_worker.discovery.BonjourAdvertiser", _LockCheckAdvertiser)

    srv = _start_server(tmp_path / "standalone_health", advertise_bonjour=True)
    srv_ref.append(srv)
    try:
        client = HttpCoordinatorClient(srv.url, token=srv.token)
        # Standalone `serve` (without set_local_node_id) MUST emit canonical bonjour_node_id!
        health = client.health()
        assert health["node_id"] == srv.bonjour_node_id
        assert isinstance(health["node_id"], str) and len(health["node_id"]) > 0

        # set_local_node_id must call old_adv.stop() OUTSIDE _lifecycle_lock.
        srv.set_local_node_id("explicit-coord-nid")
        assert srv.bonjour_node_id == "explicit-coord-nid"
        assert client.health()["node_id"] == "explicit-coord-nid"
        assert lock_free_observed and lock_free_observed[0] is True
    finally:
        srv.shutdown()


def test_kernel_pressure_coalesced_batch_critical_claim_gate_and_deferred_gpu_resume(
    tmp_path: Path,
) -> None:
    from fast_worker.agent import _ActiveJob

    class _StubHandle:
        def __init__(self, job_id: str, *, paused: bool = False) -> None:
            self.job_id = job_id
            self.pid = 42000
            self.pgid = 42000
            self.is_running = True
            self.is_paused = paused
            self.is_demoted = False
            self.paused_gpu_uma_mib = 64.0
            self.pause_calls = 0
            self.resume_calls = 0
            self.demote_calls = 0
            self.promote_calls = 0
            self.watchdog_triggers = 0
            self.fail_next_resume = False

        def trigger_watchdog_now(self) -> None:
            self.watchdog_triggers += 1

        def demote(self) -> list[int]:
            self.demote_calls += 1
            self.is_demoted = True
            return [self.pid]

        def promote(self) -> list[int]:
            self.promote_calls += 1
            self.is_demoted = False
            return [self.pid]

        def pause(self, ack_timeout_sec: float = 5.0) -> bool:
            self.pause_calls += 1
            self.is_paused = True
            return True

        def resume(self, ack_timeout_sec: float = 5.0) -> bool:
            self.resume_calls += 1
            if self.fail_next_resume:
                self.fail_next_resume = False
                return False
            self.is_paused = False
            return True

    class _NoopHbClient:
        def heartbeat_job(self, *args: Any, **kwargs: Any) -> LeaseHeartbeatResult:
            return LeaseHeartbeatResult(abort=False, cancel_requested=False)

    probe = _FakeProbe(node_id="studio-p02")
    agent = WorkerAgent(
        _NoopHbClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "agent_p02",
            node_id="studio-p02",
            legacy_gpu_lock_path=None,
            burden_interval_sec=30.0,
            claim_poll_sec=0.05,
            enable_kernel_events=False,
        ),
        probe=probe,
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    cpu_job = JobRecord(
        job_id="j-cpu-p",
        spec=JobSpec.from_profile(Profile.CPU, ["sleep", "10"], pausable=True, demotable=True),
        state=JobState.RUNNING,
        node_id="studio-p02",
    )
    h_cpu = _StubHandle("j-cpu-p")
    e_cpu = _ActiveJob(job=cpu_job, fencing_token=1, handle=h_cpu, phase="running")  # type: ignore[arg-type]

    gpu1_job = JobRecord(
        job_id="j-gpu-p1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True),
        state=JobState.RUNNING,
        node_id="studio-p02",
    )
    h_gpu1 = _StubHandle("j-gpu-p1")
    e_gpu1 = _ActiveJob(job=gpu1_job, fencing_token=1, handle=h_gpu1, phase="running")  # type: ignore[arg-type]

    agent._active_jobs["j-cpu-p"] = e_cpu
    agent._active_jobs["j-gpu-p1"] = e_gpu1

    # (a) Coalesced ["memory_pressure_critical", "memory_pressure_normal"] batch when live
    #     vm_pressure == "normal" MUST treat final state as NORMAL (NOT stuck paused!).
    probe.update_sample(vm_pressure="normal")
    # Even if previously pressure-paused, coalesced batch ending in live normal resumes it!
    assert agent._pause_entry(e_cpu, reason="pressure") is True
    assert e_cpu.pressure_paused is True and h_cpu.is_paused is True

    agent._handle_kernel_events(["memory_pressure_critical", "memory_pressure_normal"])
    assert agent._kernel_memory_pressured is False
    assert agent._kernel_memory_critical is False
    assert h_cpu.watchdog_triggers >= 1
    assert h_cpu.is_paused is False
    assert e_cpu.pressure_paused is False
    assert h_gpu1.is_paused is False

    # (b) Critical pressure sets _kernel_memory_critical=True and pauses gpu1;
    #     memory_pressure_normal while another GPU job is running sets resume_pending=True
    #     (NEVER re-setting pressure_paused=True!), then _sync_gpu_pause_preemption resumes
    #     gpu1 once the other GPU job finishes!
    probe.update_sample(vm_pressure="critical")
    agent._handle_kernel_events(["memory_pressure_critical"])
    assert agent._kernel_memory_pressured is True
    assert agent._kernel_memory_critical is True
    assert h_gpu1.is_paused is True and e_gpu1.pressure_paused is True
    assert h_cpu.is_paused is True and e_cpu.pressure_paused is True

    # Add a second active GPU job holding the GPU slot when memory_pressure_normal fires.
    gpu2_job = JobRecord(
        job_id="j-gpu-p2",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "other.py"]),
        state=JobState.RUNNING,
        node_id="studio-p02",
    )
    h_gpu2 = _StubHandle("j-gpu-p2", paused=False)
    e_gpu2 = _ActiveJob(job=gpu2_job, fencing_token=1, handle=h_gpu2, phase="running")  # type: ignore[arg-type]
    agent._active_jobs["j-gpu-p2"] = e_gpu2

    # Also simulate a transient CPU resume failure so CPU sets resume_pending=True too!
    h_cpu.fail_next_resume = True

    probe.update_sample(vm_pressure="normal")
    agent._handle_kernel_events(["memory_pressure_normal"])
    assert agent._kernel_memory_pressured is False
    assert agent._kernel_memory_critical is False
    # GPU 1: pressure_paused cleared, resume_pending=True (deferred because GPU 2 active).
    assert e_gpu1.pressure_paused is False
    assert e_gpu1.resume_pending is True
    assert h_gpu1.is_paused is True
    # CPU: pressure_paused cleared, resume_pending=True after transient resume failure.
    assert e_cpu.pressure_paused is False
    assert e_cpu.resume_pending is True
    assert h_cpu.is_paused is True

    # Retry CPU resume_pending -> succeeds cleanly.
    assert agent._resume_entry_if_eligible(e_cpu) is True
    assert e_cpu.resume_pending is False and h_cpu.is_paused is False

    # Once GPU 2 finishes, _sync_gpu_pause_preemption automatically resumes GPU 1!
    agent._active_jobs.pop("j-gpu-p2")
    agent._sync_gpu_pause_preemption()
    assert e_gpu1.resume_pending is False
    assert h_gpu1.is_paused is False


def test_kernel_memory_critical_gates_claim_loop(tmp_path: Path) -> None:
    server = _start_server(tmp_path / "coord_crit_gate")
    probe = _FakeProbe(node_id="studio-crit-gate")
    monitor = _FakeKernelEventMonitor(supported=True)
    client = HttpCoordinatorClient(server.url, token=server.token)
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "agent_crit_gate",
            node_id="studio-crit-gate",
            legacy_gpu_lock_path=None,
            burden_interval_sec=30.0,
            claim_poll_sec=0.03,
            enable_kernel_events=True,
        ),
        probe=probe,
        executor=JobExecutor(placement_backend=NoopPlacement()),
        kernel_event_monitor=monitor,
    )
    agent.start()
    try:
        _wait_until(
            lambda: any(n.node_id == "studio-crit-gate" for n in client.status().nodes),
            message="agent failed to register",
        )
        # Push critical kernel memory pressure (even while probe's cached vm_pressure is normal).
        monitor.push("memory_pressure_critical")
        _wait_until(lambda: agent._kernel_memory_critical is True, timeout=2.0)

        # Submit a quick GPU job: _claim_loop MUST defer claiming while _kernel_memory_critical=True!
        job_id = client.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                [sys.executable, "-c", "print('ran')"],
                sync_mode="none",
                python_mode="none",
                cwd=str(tmp_path),
            )
        ).job_id
        time.sleep(0.25)
        assert client.get_job(job_id).state == JobState.QUEUED

        # Once memory_pressure_normal clears _kernel_memory_critical, _claim_loop claims & runs it!
        monitor.push("memory_pressure_normal")
        _wait_until(
            lambda: client.get_job(job_id).state == JobState.SUCCEEDED,
            timeout=5.0,
            message="job was not claimed after memory_pressure_normal",
        )
    finally:
        agent.shutdown()
        server.shutdown()


def test_strict_pause_two_way_non_interference_with_user_and_pressure_pause(
    tmp_path: Path,
) -> None:
    from fast_worker.agent import _ActiveJob

    class _StubCpuHandle:
        def __init__(self, job_id: str) -> None:
            self.job_id = job_id
            self.pid = 51000
            self.pgid = 51000
            self.is_running = True
            self.is_paused = False
            self.is_demoted = False
            self.pause_calls = 0
            self.resume_calls = 0

        def pause(self, ack_timeout_sec: float = 5.0) -> bool:
            self.pause_calls += 1
            self.is_paused = True
            return True

        def resume(self, ack_timeout_sec: float = 5.0) -> bool:
            self.resume_calls += 1
            self.is_paused = False
            return True

        def demote(self) -> list[int]:
            self.is_demoted = True
            return [self.pid]

        def promote(self) -> list[int]:
            self.is_demoted = False
            return [self.pid]

    class _NoopHbClient:
        def heartbeat_job(self, *args: Any, **kwargs: Any) -> LeaseHeartbeatResult:
            return LeaseHeartbeatResult(abort=False, cancel_requested=False)

    agent = WorkerAgent(
        _NoopHbClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "agent_strict_p11",
            node_id="studio-strict-p11",
            legacy_gpu_lock_path=None,
            enable_kernel_events=False,
        ),
        probe=_FakeProbe(node_id="studio-strict-p11"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    cpu_job = JobRecord(
        job_id="j-cpu-strict",
        spec=JobSpec.from_profile(Profile.CPU, ["sleep", "30"], pausable=True),
        state=JobState.RUNNING,
        node_id="studio-strict-p11",
    )
    handle = _StubCpuHandle("j-cpu-strict")
    entry = _ActiveJob(job=cpu_job, fencing_token=1, handle=handle, phase="running")  # type: ignore[arg-type]
    agent._active_jobs["j-cpu-strict"] = entry

    # Case A: Strict bench pauses CPU job -> user pause + user resume during strict bench
    #         MUST NOT wake the CPU job while strict_paused=True; strict exit wakes it!
    paused_handles: list[Any] = []
    remaining = agent._pause_eligible_cpu_jobs(paused_handles)
    assert remaining == []
    assert len(paused_handles) == 1
    assert entry.strict_paused is True and handle.is_paused is True

    assert agent._pause_entry(entry, reason="user") is True
    assert entry.user_paused is True and entry.strict_paused is True
    # User resumes during strict bench -> blocked because strict_paused is still True!
    assert agent._resume_entry_if_eligible(entry, clear_user=True) is False
    assert entry.user_paused is False
    assert entry.strict_paused is True
    assert handle.is_paused is True

    # Pressure normal during strict bench -> also blocked because strict_paused is True!
    assert agent._pause_entry(entry, reason="pressure") is True
    assert agent._resume_entry_if_eligible(entry, clear_pressure=True) is False
    assert handle.is_paused is True

    # Strict bench finishes -> clears strict_paused and wakes job cleanly!
    agent._resume_handles(paused_handles)
    assert entry.strict_paused is False
    assert handle.is_paused is False

    # Case B: Job is ALREADY user-paused before strict bench starts -> strict bench exits
    #         MUST NOT wake the still-user-paused job!
    assert agent._pause_entry(entry, reason="user") is True
    assert entry.user_paused is True and handle.is_paused is True
    paused_handles_b: list[Any] = []
    remaining_b = agent._pause_eligible_cpu_jobs(paused_handles_b)
    assert remaining_b == []
    assert len(paused_handles_b) == 1
    assert entry.strict_paused is True and entry.user_paused is True

    # Strict bench finishes -> clears strict_paused, but user_paused keeps job paused!
    agent._resume_handles(paused_handles_b)
    assert entry.strict_paused is False
    assert entry.user_paused is True
    assert handle.is_paused is True

    # Only when user resumes does the job actually wake!
    assert agent._resume_entry_if_eligible(entry, clear_user=True) is True
    assert entry.user_paused is False
    assert handle.is_paused is False


def test_gpu_claim_resume_race_protection_and_resuming_flock_snapshot(
    tmp_path: Path,
) -> None:
    from fast_worker.agent import _ActiveJob

    class _StubGpuHandle:
        def __init__(self, job_id: str, *, paused: bool = True) -> None:
            self.job_id = job_id
            self.pid = 52000
            self.pgid = 52000
            self.is_running = True
            self.is_paused = paused
            self.is_demoted = False
            self.paused_gpu_uma_mib = 128.0
            self.resume_calls = 0

        def resume(self, ack_timeout_sec: float = 5.0) -> bool:
            self.resume_calls += 1
            self.is_paused = False
            return True

    released: list[tuple[str, str]] = []

    class _MinimalClient:
        def release_job(self, job_id: str, node_id: str, fencing_token: int, *, reason: str = "") -> Any:
            released.append((job_id, reason))
            return None

    agent = WorkerAgent(
        _MinimalClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "agent_race",
            node_id="studio-race",
            legacy_gpu_lock_path=str(tmp_path / "race.lock"),
            enable_kernel_events=False,
        ),
        probe=_FakeProbe(node_id="studio-race"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )

    gpu1 = JobRecord(
        job_id="j-gpu-1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True),
        state=JobState.RUNNING,
        node_id="studio-race",
    )
    h1 = _StubGpuHandle("j-gpu-1", paused=True)
    e1 = _ActiveJob(
        job=gpu1,
        fencing_token=1,
        handle=h1,  # type: ignore[arg-type]
        phase="running",
        uses_legacy_lock=True,
        user_paused=True,
    )
    agent._active_jobs["j-gpu-1"] = e1

    # 1. While _gpu_claim_in_flight=True, _resume_entry_if_eligible MUST defer (resume_pending=True)!
    agent._gpu_claim_in_flight = True
    assert agent._resume_entry_if_eligible(e1, clear_user=True) is False
    assert e1.user_paused is False
    assert e1.resume_pending is True
    assert h1.resume_calls == 0
    agent._gpu_claim_in_flight = False

    # 2. While j-gpu-1 is in _gpu_resuming_job_ids:
    #    (a) _snapshot_managed_state treats it as active (is_paused_gpu=False, self_holds_lock=True)
    #        so _probe_external_flock NEVER falsely blames our own resuming job!
    #    (b) _spawn_job for a second GPU job aborts cleanly and calls release_job(reason="gpu_slot_resumed")!
    agent._gpu_resuming_job_ids.add("j-gpu-1")
    snap = agent._snapshot_managed_state()
    assert snap["self_holds_lock"] is True
    assert snap["active_gpu"] == 1
    assert agent._probe_external_flock(
        lock_path=snap["lock_path"],
        self_holds_lock=snap["self_holds_lock"],
        flock_cooldown=False,
    ) is False

    gpu2 = JobRecord(
        job_id="j-gpu-2",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "other.py"]),
        state=JobState.RUNNING,
        node_id="studio-race",
        fencing_token=2,
    )
    spawned = agent._spawn_job(gpu2)
    assert spawned is None
    assert "j-gpu-2" not in agent._active_jobs
    assert ("j-gpu-2", "gpu_slot_resumed") in released
    agent._gpu_resuming_job_ids.discard("j-gpu-1")


def test_sync_gpu_pause_preemption_respects_paused_queues_backoff_and_step_b_waiters(
    tmp_path: Path,
) -> None:
    from fast_worker.agent import _ActiveJob

    class _StubGpuHandle:
        def __init__(self, job_id: str) -> None:
            self.job_id = job_id
            self.pid = 53000
            self.pgid = 53000
            self.is_running = True
            self.is_paused = False
            self.is_demoted = False
            self.paused_gpu_uma_mib = 64.0
            self.pause_calls = 0
            self.resume_calls = 0

        def pause(self, ack_timeout_sec: float = 5.0) -> bool:
            self.pause_calls += 1
            self.is_paused = True
            return True

        def resume(self, ack_timeout_sec: float = 5.0) -> bool:
            self.resume_calls += 1
            self.is_paused = False
            return True

    server = _start_server(tmp_path / "coord_p13")
    client = HttpCoordinatorClient(server.url, token=server.token)
    probe = _FakeProbe(node_id="studio-p13")
    agent = WorkerAgent(
        client,
        AgentConfig(
            state_dir=tmp_path / "agent_p13",
            node_id="studio-p13",
            legacy_gpu_lock_path=None,
            enable_kernel_events=False,
        ),
        probe=probe,
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    try:
        client.register_node("studio-p13", _gpu_caps())
        # Submit and claim the running low-priority gpu_pausable job on the real coordinator!
        low_spec = JobSpec.from_profile(
            Profile.GPU,
            ["python", "train.py"],
            queue="gpu",
            priority=0,
            gpu_pausable=True,
            est_sec=600.0,
        )
        client.submit_job(low_spec)
        claim_low = client.claim_job("studio-p13", lease_ttl_sec=30.0)
        assert claim_low.job is not None
        running_low = claim_low.job

        # Pause the 'gpu' queue on the coordinator!
        client.update_queue("gpu", {"paused": True})

        # Enqueue an urgent priority=-10 GPU waiter inside the PAUSED queue.
        urgent_rec = client.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "urgent.py"],
                queue="gpu",
                priority=-10,
                est_sec=10.0,
            )
        )
        assert urgent_rec.state == JobState.QUEUED

        h_low = _StubGpuHandle(running_low.job_id)
        e_low = _ActiveJob(
            job=running_low,
            fencing_token=int(running_low.fencing_token),
            handle=h_low,  # type: ignore[arg-type]
            phase="running",
        )
        agent._active_jobs[running_low.job_id] = e_low

        # 1. Because queue 'gpu' is paused, _sync_gpu_pause_preemption MUST NOT pause running_low!
        agent._sync_gpu_pause_preemption()
        assert h_low.pause_calls == 0
        assert h_low.is_paused is False

        # 2. Unpause queue 'gpu' -> NOW _sync_gpu_pause_preemption pauses running_low!
        client.update_queue("gpu", {"paused": False})
        agent._sync_gpu_pause_preemption()
        assert h_low.pause_calls == 1
        assert h_low.is_paused is True
        assert e_low.preempt_paused is True

        # P3-2: Already-paused fast path resets preempt_unclaimed_ticks = 0.
        e_low.preempt_unclaimed_ticks = 5
        assert agent._pause_entry(e_low, reason="preempt") is True
        assert e_low.preempt_unclaimed_ticks == 0

        # 3. Step B: even if running_low is resume_pending=True (not preempt_paused),
        #    it MUST NOT auto-resume while an eligible higher-priority waiter is ready!
        e_low.preempt_paused = False
        e_low.resume_pending = True
        agent._sync_gpu_pause_preemption()
        assert h_low.is_paused is True
        assert h_low.resume_calls == 0

        # Once the urgent waiter is cancelled, Step B resumes running_low!
        client.cancel_job(urgent_rec.job_id)
        agent._sync_gpu_pause_preemption()
        assert h_low.is_paused is False
        assert h_low.resume_calls == 1
        assert e_low.resume_pending is False

        # 4. Exponential backoff resets when queued waiters change!
        e_low.preempt_backoff_strikes = 3
        e_low.preempt_cooldown_until = time.monotonic() + 16.0
        e_low.preempt_last_waiter_sig = ("old-waiter",)
        urgent2 = client.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "urgent2.py"],
                queue="gpu",
                priority=-10,
                est_sec=10.0,
            )
        )
        agent._sync_gpu_pause_preemption()
        assert e_low.preempt_backoff_strikes == 0
        assert h_low.is_paused is True
        client.cancel_job(urgent2.job_id)
    finally:
        server.shutdown()


def test_cli_p2_5_p3_4_bonjour_flags_install_service_help_and_no_redundant_discover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. _TOP_LEVEL_HELP usage line includes 'coordinator'.
    usage_line = cli._TOP_LEVEL_HELP.split("\n\n", 1)[0]
    assert "coordinator" in usage_line

    # 2. _is_lan_or_mdns_url returns True for 'bonjour' and 'bonjour://...'.
    assert cli._is_lan_or_mdns_url("bonjour") is True
    assert cli._is_lan_or_mdns_url("bonjour://lab-m5") is True

    # 3. `agent` accepts --bonjour-fallback / --no-bonjour-fallback (default False).
    parser = cli.build_parser()
    assert parser.parse_args(["agent"]).bonjour_fallback is False
    assert parser.parse_args(["agent", "--bonjour-fallback"]).bonjour_fallback is True
    assert parser.parse_args(["agent", "--no-bonjour-fallback"]).bonjour_fallback is False

    # 4. `install-service` forwards --bonjour / --no-bonjour for up/serve and warns on bonjour:// agent!
    rc_s1 = cli.main(
        ["install-service", "--role", "serve", "--platform", "launchd", "--print", "--bonjour"]
    )
    assert rc_s1 == 0
    assert "<string>--bonjour</string>" in capsys.readouterr().out

    rc_s2 = cli.main(
        ["install-service", "--role", "up", "--platform", "launchd", "--print", "--no-bonjour"]
    )
    assert rc_s2 == 0
    assert "<string>--no-bonjour</string>" in capsys.readouterr().out

    rc_ag = cli.main(
        [
            "install-service",
            "--role",
            "agent",
            "--platform",
            "launchd",
            "--print",
            "--coordinator",
            "bonjour://lab-m5",
            "--bonjour-fallback",
        ]
    )
    assert rc_ag == 0
    captured_ag = capsys.readouterr()
    assert "<string>bonjour://lab-m5</string>" in captured_ag.out
    assert "<string>--bonjour-fallback</string>" in captured_ag.out
    assert "Local Network Privacy" in captured_ag.err

    # 5. connect_or_autostart -> WorkerAgent.start() with bonjour:// does NOT run redundant Bonjour discovery!
    srv = _start_server(tmp_path / "coord_nodup_bonjour")
    try:
        srv.set_local_node_id("nodup-coord")
        discover_calls = [0]

        def _count_discover(**kw: Any) -> list[DiscoveredCoordinator]:
            discover_calls[0] += 1
            return [
                DiscoveredCoordinator(
                    name="fast-worker-nodup-coord",
                    host="127.0.0.1",
                    port=srv.port,
                    url=srv.url,
                    node_id="nodup-coord",
                )
            ]

        monkeypatch.setattr("fast_worker.discovery.discover_coordinators", _count_discover)
        tok_file = tmp_path / "nodup_tok"
        tok_file.write_text(srv.token + "\n", encoding="utf-8")
        os.chmod(tok_file, 0o600)

        client = connect_or_autostart(
            url="bonjour://nodup-coord",
            token_file=tok_file,
            auto_start=False,
        )
        assert client is not None
        assert discover_calls[0] == 1

        agent = WorkerAgent(
            client,
            AgentConfig(
                state_dir=tmp_path / "agent_nodup",
                node_id="w-nodup",
                legacy_gpu_lock_path=None,
                enable_kernel_events=False,
                coordinator_url="bonjour://nodup-coord",
            ),
            probe=_FakeProbe(node_id="w-nodup"),
            executor=JobExecutor(placement_backend=NoopPlacement()),
        )
        agent.start()
        try:
            assert discover_calls[0] == 1, "agent.start() must not run redundant Bonjour discovery"
        finally:
            agent.shutdown()
    finally:
        srv.shutdown()


def test_agent_p2_3_heartbeat_ack_timeout_cap_and_p3_1_early_stop(
    tmp_path: Path,
) -> None:
    from fast_worker.agent import _ActiveJob

    # P2-3: _job_lease_heartbeat_loop passes bounded ack_timeout_sec into handle.pause()/resume().
    seen_pause_timeouts: list[float] = []
    seen_resume_timeouts: list[float] = []

    class _TimeoutSpyHandle:
        def __init__(self, job_id: str) -> None:
            self.job_id = job_id
            self.pid = 54000
            self.pgid = 54000
            self.is_running = True
            self.is_paused = False
            self.is_demoted = False
            self.paused_gpu_uma_mib = 0.0

        def pause(self, ack_timeout_sec: float = 5.0) -> bool:
            seen_pause_timeouts.append(float(ack_timeout_sec))
            self.is_paused = True
            return True

        def resume(self, ack_timeout_sec: float = 5.0) -> bool:
            seen_resume_timeouts.append(float(ack_timeout_sec))
            self.is_paused = False
            return True

    pause_flag = {"val": True}
    hb_ticks = [0]

    class _HbClient:
        def heartbeat_job(self, *args: Any, **kwargs: Any) -> LeaseHeartbeatResult:
            hb_ticks[0] += 1
            return LeaseHeartbeatResult(
                abort=False,
                cancel_requested=False,
                pause_requested=pause_flag["val"],
            )

    agent = WorkerAgent(
        _HbClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "agent_hb_cap",
            node_id="studio-hb-cap",
            legacy_gpu_lock_path=None,
            lease_ttl_sec=4.0,
            lease_heartbeat_sec=0.02,
            enable_kernel_events=False,
        ),
        probe=_FakeProbe(node_id="studio-hb-cap"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    job = JobRecord(
        job_id="j-hb-cap",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True),
        state=JobState.RUNNING,
        node_id="studio-hb-cap",
    )
    spy_h = _TimeoutSpyHandle("j-hb-cap")
    entry = _ActiveJob(job=job, fencing_token=1, handle=spy_h, phase="running")  # type: ignore[arg-type]
    agent._active_jobs["j-hb-cap"] = entry

    stop_ev = threading.Event()
    thr = threading.Thread(target=agent._job_lease_heartbeat_loop, args=(entry, stop_ev), daemon=True)
    thr.start()
    try:
        _wait_until(lambda: len(seen_pause_timeouts) >= 1, timeout=2.0)
        assert seen_pause_timeouts[0] == pytest.approx(1.0)  # min(2.0, max(0.5, 4.0 / 4.0))

        pause_flag["val"] = False
        _wait_until(lambda: len(seen_resume_timeouts) >= 1, timeout=2.0)
        assert seen_resume_timeouts[0] == pytest.approx(1.0)
    finally:
        stop_ev.set()
        thr.join(timeout=2.0)

    # P3-1: Stopping agent during _register_with_backoff() exits start() BEFORE calling health().
    health_calls = [0]

    class _AbortRegClient:
        base_url = "http://192.168.1.20:7842"

        def register_node(self, *args: Any, **kwargs: Any) -> NodeRecord:
            # Simulate drain requested during register retry.
            ag_early.request_drain()
            raise ConnectionError("coord down")

        def health(self) -> dict[str, Any]:
            health_calls[0] += 1
            return {"ok": True}

    ag_early = WorkerAgent(
        _AbortRegClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "agent_early_stop",
            node_id="studio-early-stop",
            legacy_gpu_lock_path=None,
            coordinator_url="http://192.168.1.20:7842",
            bonjour_fallback=True,
            enable_kernel_events=False,
        ),
        probe=_FakeProbe(node_id="studio-early-stop"),
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    ag_early.start()
    assert health_calls[0] == 0
    assert ag_early._started is False
