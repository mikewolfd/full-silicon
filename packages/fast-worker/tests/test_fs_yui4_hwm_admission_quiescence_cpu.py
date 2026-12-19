"""Pure-CPU unit tests for fs-yui4 (FW-1 HWM, FW-2 Two-Cap/admission/eviction, FW-3 swapouts/post_sample, FW-4 quiescence)."""

from __future__ import annotations

import ctypes
import dataclasses
import http.server
import json
import math
import os
from pathlib import Path
import socketserver
import struct
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import fast_worker.agent as agent_mod
from fast_worker.agent import AgentConfig, WorkerAgent
from fast_worker.eviction import SERVER_REGISTRY_SCHEMA, EvictionResult, IdleEvictHttpHook
import fast_worker.executor as executor_mod
from fast_worker.executor import (
    DEFAULT_WATCHDOG_INTERVAL_SEC,
    ExecutionReceipt,
    ExecutionSpec,
    RunningProcessHandle,
    execute_job,
)
from fast_worker.models import (
    PROFILE_PRESETS,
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
import fast_worker.placement as placement_mod
from fast_worker.placement import (
    DECIMAL_MEMORY_BUCKETS_GB,
    SAFE_WIRED_LIMIT_BYTES_ENV,
    PlacementRequest,
    build_child_env,
    build_placement_env,
    compute_decimal_bucket_cap_bytes,
    compute_safe_wired_limit_bytes,
    read_darwin_pid_rusage,
    read_pid_footprint_sample,
)
from fast_worker.protocol import ClaimResult
import fast_worker.quiescence as quiescence_mod
from fast_worker.quiescence import (
    QuiescenceReport,
    assess_host_burden,
    classify_contender_process,
    scan_quiescence,
)
import fast_worker.resident as resident_mod
from fast_worker.resident import ResidentPool
from fast_worker.scheduler import BoPFAgedSJFPolicy
import fast_worker.telemetry as telemetry_mod
from fast_worker.telemetry import (
    DarwinTelemetryProbe,
    HostBurdenSample,
    LinuxTelemetryProbe,
    ProcessInfo,
    parse_vm_stat64_paging,
)

# ---------------------------------------------------------------------------
# FW-1: Tree-wide RUSAGE_INFO_V6 lifetime_max HWM keyed by (pid, start_abstime)
# ---------------------------------------------------------------------------


def test_fw1_rusage_start_abstime_and_linux_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_WATCHDOG_INTERVAL_SEC == pytest.approx(0.25)
    mib = 1 << 20

    class _FakeLibprocV6:
        def proc_pid_rusage(self, pid: Any, flavor: int, buf_ptr: Any) -> int:
            if int(flavor) != placement_mod._RUSAGE_INFO_V6:
                return -1
            dst = ctypes.cast(buf_ptr, ctypes.POINTER(placement_mod._RusageInfoV6)).contents
            dst.ri_proc_start_abstime = 987654321
            dst.ri_resident_size = 50 * mib
            dst.ri_phys_footprint = 6846 * mib
            dst.ri_lifetime_max_phys_footprint = 8737 * mib
            dst.ri_neural_footprint = 10 * mib
            dst.ri_lifetime_max_neural_footprint = 20 * mib
            return 0

    ru6 = read_darwin_pid_rusage(4242, libproc=_FakeLibprocV6())
    assert ru6 is not None
    assert ru6["proc_start_abstime"] == 987654321

    monkeypatch.setattr(placement_mod.sys, "platform", "darwin")
    monkeypatch.setattr(placement_mod, "_get_libproc", lambda: _FakeLibprocV6())
    sample = read_pid_footprint_sample(4242)
    assert sample is not None
    start_key, cur_mib, lmax_mib = sample
    assert start_key == 987654321
    # ri_neural_footprint overlaps ri_phys_footprint on XNU and must not be double-counted.
    assert cur_mib == pytest.approx(6846.0)
    assert lmax_mib == pytest.approx(8737.0)

    # Linux /proc fallback uses VmRSS, VmHWM, and stat field 22 (starttime).
    pdir = tmp_path / "proc" / "555"
    pdir.mkdir(parents=True)
    (pdir / "status").write_text("Name:\tworker\nVmHWM:\t   204800 kB\nVmRSS:\t   102400 kB\n", encoding="utf-8")
    stat_fields = ["S", "1", "555", "555"] + ["0"] * 15 + ["424242", "0"]
    (pdir / "stat").write_text(f"555 (my worker) {' '.join(stat_fields)}\n", encoding="utf-8")
    monkeypatch.setattr(placement_mod.sys, "platform", "linux")
    lsample = read_pid_footprint_sample(555, proc_root=tmp_path / "proc")
    assert lsample == (424242, pytest.approx(100.0), pytest.approx(200.0))


def test_fw1_detached_pgid_pid_reuse_and_sequential_no_double_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = object.__new__(RunningProcessHandle)
    handle._pid = 9000
    handle._pgid = 9000
    handle._protected = False
    handle._state_lock = threading.Lock()
    handle._detached_pid_pgid = {}
    handle._detached_pid_start = {}
    handle._detached_pgids = set()
    handle._proc_lifetime_max_mib = {}
    handle._max_proc_lifetime_max_mib = 0.0

    # State machine: (pgid_map, tree_pids, tree_pgids, pid_to_pgid, rusage_map)
    phase = {"i": 0}
    states = [
        # 0: Leader (80) + detached worker 9001 (cur 6846, lifetime_max 8737).
        (
            {9000: [9000], 9001: [9001]},
            [9000, 9001],
            [9000, 9001],
            {9000: 9000, 9001: 9001},
            {9000: (100, 80.0, 80.0), 9001: (200, 6846.0, 8737.0)},
        ),
        # 1: 9001 exited; PID 9002 (start=1000) spawns and peaks at 5000 MiB (sequential, NOT +8737!).
        (
            {9000: [9000], 9002: [9002]},
            [9000, 9002],
            [9000, 9002],
            {9000: 9000, 9002: 9002},
            {9000: (100, 80.0, 80.0), 9002: (1000, 5000.0, 5000.0)},
        ),
        # 2: 9002 exited and PID 9002 is REUSED (start=2000, lmax=100) alongside 9003 (start=2001, lmax=4000).
        #    Must NOT inherit (9002, 1000)'s 5000 MiB peak!
        (
            {9000: [9000], 9002: [9002, 9003]},
            [9000, 9002, 9003],
            [9000, 9002],
            {9000: 9000, 9002: 9002, 9003: 9002},
            {9000: (100, 80.0, 80.0), 9002: (2000, 100.0, 100.0), 9003: (2001, 4000.0, 4000.0)},
        ),
        # 3: 9002 exited (zombie matching start=2000 spiked to 9500 right before exit) while leader exits;
        #    9003 exited and PID 9003 was recycled by unrelated process (start=9999, 50000 MiB) -> ignored!
        (
            {9000: [9000]},
            [9000],
            [9000],
            {9000: 9000},
            {9000: (100, 80.0, 80.0), 9002: (2000, 0.0, 9500.0), 9003: (9999, 50000.0, 50000.0)},
        ),
    ]

    monkeypatch.setattr(executor_mod, "list_pgid_pids", lambda pg: list(states[phase["i"]][0].get(pg, [])))
    monkeypatch.setattr(executor_mod, "list_descendant_tree", lambda _p, _g: (list(states[phase["i"]][1]), list(states[phase["i"]][2])))
    monkeypatch.setattr(executor_mod, "_is_pid_live_in_expected_pgid", lambda p, pg: states[phase["i"]][3].get(p) == pg)
    monkeypatch.setattr(executor_mod.os, "getpgid", lambda p: states[phase["i"]][3][p] if p in states[phase["i"]][3] else (_ for _ in ()).throw(ProcessLookupError()))
    monkeypatch.setattr(executor_mod, "read_pid_footprint_sample", lambda p: states[phase["i"]][4].get(p))

    inst0, lmax0, maxp0 = handle._sample_tree_footprint_mib()
    assert inst0 == pytest.approx(6926.0)
    assert lmax0 == pytest.approx(8817.0)
    assert maxp0 == pytest.approx(8737.0)

    phase["i"] = 1
    inst1, lmax1, maxp1 = handle._sample_tree_footprint_mib()
    assert inst1 == pytest.approx(5080.0)
    assert lmax1 == pytest.approx(5080.0)
    assert maxp1 == pytest.approx(8737.0)

    phase["i"] = 2
    inst2, lmax2, maxp2 = handle._sample_tree_footprint_mib()
    assert inst2 == pytest.approx(4180.0)
    assert lmax2 == pytest.approx(4180.0)  # no PID-reuse aliasing with (9002, 1000)
    assert handle._proc_lifetime_max_mib[(9002, 1000)] == pytest.approx(5000.0)
    assert handle._proc_lifetime_max_mib[(9002, 2000)] == pytest.approx(100.0)
    assert maxp2 == pytest.approx(8737.0)

    phase["i"] = 3
    _inst3, _lmax3, maxp3 = handle._sample_tree_footprint_mib()
    # Zombie 9002 (matching start=2000) captured at 9500; recycled 9003 (start=9999 != 2001) ignored!
    assert maxp3 == pytest.approx(9500.0)
    assert (9003, 9999) not in handle._proc_lifetime_max_mib

    # ExecutionReceipt round-trip and legacy default compatibility.
    rec = ExecutionReceipt(
        job_id="j1",
        state="succeeded",
        exit_code=0,
        peak_pgrp_footprint_mib=8817.0,
        end_pgrp_footprint_mib=80.0,
        peak_inst_pgrp_footprint_mib=6926.0,
        max_proc_lifetime_max_footprint_mib=8737.0,
    )
    assert ExecutionReceipt.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec
    legacy = ExecutionReceipt.from_dict({"job_id": "j0", "state": "succeeded", "peak_pgrp_footprint_mib": 10.0})
    assert legacy.peak_inst_pgrp_footprint_mib is None
    assert legacy.max_proc_lifetime_max_footprint_mib is None


def test_fw1_live_detached_child_lifetime_max_captured(tmp_path: Path) -> None:
    child_code = (
        "import time; "
        "buf = bytearray(b'\\x7f') * (28 * 1024 * 1024); "
        "time.sleep(0.35); "
        "del buf; "
        "time.sleep(0.15)"
    )
    parent_code = (
        f"import subprocess, sys; "
        f"p = subprocess.Popen([sys.executable, '-c', {child_code!r}], start_new_session=True); "
        f"p.wait()"
    )
    receipt = execute_job(
        ExecutionSpec(
            job_id="fw1-detached-live",
            cmd=[sys.executable, "-c", parent_code],
            log_path=str(tmp_path / "fw1.log"),
        )
    )
    assert receipt.state == "succeeded"
    assert receipt.peak_pgrp_footprint_mib >= 24.0
    assert receipt.max_proc_lifetime_max_footprint_mib is not None
    assert receipt.max_proc_lifetime_max_footprint_mib >= 24.0


# ---------------------------------------------------------------------------
# FW-2: Two-Cap decimal-GB wired_limit, mem_limit_gb clamp, admission, eviction
# ---------------------------------------------------------------------------


def test_fw2_two_cap_decimal_bucket_and_mem_limit_clamp() -> None:
    assert DECIMAL_MEMORY_BUCKETS_GB == (8, 16, 24, 36, 48)
    expected_dec = {
        (8, 0.78): 6_240_000_000,
        (8, 0.80): 6_400_000_000,
        (16, 0.78): 12_480_000_000,
        (16, 0.80): 12_800_000_000,
        (24, 0.78): 18_720_000_000,
        (24, 0.80): 19_200_000_000,
        (36, 0.78): 28_080_000_000,
        (36, 0.80): 28_800_000_000,
        (48, 0.78): 37_440_000_000,
        (48, 0.80): 38_400_000_000,
    }
    for (bucket, frac), expected in expected_dec.items():
        assert compute_decimal_bucket_cap_bytes(float(bucket), policy_fraction=frac) == expected
    assert compute_decimal_bucket_cap_bytes(64.0) is None
    assert compute_decimal_bucket_cap_bytes(12.0) is None
    assert compute_decimal_bucket_cap_bytes(None) is None

    # Exact Lean wiredPolicyBytes parity & Two-Cap crossover:
    assert compute_safe_wired_limit_bytes(8.0, max_uma_fraction=0.78) == 6_184_752_906
    assert compute_safe_wired_limit_bytes(16.0, max_uma_fraction=0.78) == 12_369_505_812
    assert compute_safe_wired_limit_bytes(24.0, max_uma_fraction=0.78) == 18_554_258_718
    assert compute_safe_wired_limit_bytes(24.0, max_uma_fraction=0.80) == 18_554_258_718
    assert compute_safe_wired_limit_bytes(36.0, max_uma_fraction=0.78) == 28_080_000_000
    assert compute_safe_wired_limit_bytes(36.0, max_uma_fraction=0.80) == 28_411_208_663
    assert compute_safe_wired_limit_bytes(48.0, max_uma_fraction=0.78) == 37_440_000_000
    assert compute_safe_wired_limit_bytes(48.0, max_uma_fraction=0.80) == 38_400_000_000
    assert compute_safe_wired_limit_bytes(64.0, max_uma_fraction=0.78) == (48 << 30)

    # mem_limit_gb (GiB) clamps downward only and works even if host_ram_gb is None.
    assert compute_safe_wired_limit_bytes(48.0, mem_limit_gb=12.0) == (12 << 30)
    assert compute_safe_wired_limit_bytes(48.0, mem_limit_gb=100.0) == 37_440_000_000
    assert compute_safe_wired_limit_bytes(None, mem_limit_gb=10.0) == (10 << 30)

    penv = build_placement_env(PlacementRequest(mem_limit_gb=8.0), host_ram_gb=48.0)
    assert penv[SAFE_WIRED_LIMIT_BYTES_ENV] == str(8 << 30)
    cenv = build_child_env(PlacementRequest(mem_limit_gb=8.0), base_env={}, host_ram_gb=48.0)
    assert cenv[SAFE_WIRED_LIMIT_BYTES_ENV] == str(8 << 30)


def test_fw2_scheduler_free_uma_and_bench_8gb() -> None:
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)

    node_48 = NodeRecord(
        node_id="m4-48",
        caps=NodeCapabilities(cpu_cores=14, perf_cores=10, gpu_cores=20, mem_gb=48.0),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=10.0),
    )
    big_gpu = JobRecord(
        job_id="big-gpu",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=12.0, min_free_mem_gb=4.0),
    )
    dec_low = policy.can_node_admit(node_48, q_gpu, big_gpu, [])
    assert dec_low.admitted is False
    assert dec_low.reason == "free_uma_below_floor(10.0<12.0)"

    node_48.telemetry.free_uma_gb = 12.0
    assert policy.can_node_admit(node_48, q_gpu, big_gpu, []).admitted is True

    # Idle resident GPU worker memory counts as reclaimable for incoming GPU jobs (not CPU).
    node_48.telemetry.free_uma_gb = 8.0
    node_48.telemetry.resident_mem_gb = 6.0
    assert policy.can_node_admit(node_48, q_gpu, big_gpu, []).admitted is True

    # 0-byte CPU job never deadlocks.
    zero_cpu = JobRecord(
        job_id="zero-cpu",
        spec=JobSpec.from_profile(Profile.CPU, ["true"], mem_gb=0.0, min_free_mem_gb=0.0),
    )
    node_48.telemetry.resident_mem_gb = 0.0
    node_48.telemetry.free_uma_gb = 12.0
    assert policy.can_node_admit(node_48, q_cpu, zero_cpu, []).admitted is True

    # Profile.BENCH default mem_gb (5.5 GiB) fits BOTH 8 GiB * 0.72 wired (6_184_752_906 B)
    # and 8 GB * 0.78 decimal (6_240_000_000 B); explicit 8.0 still rejected on 8 GB.
    assert PROFILE_PRESETS[Profile.BENCH]["mem_gb"] == pytest.approx(5.5)
    assert PROFILE_PRESETS[Profile.BENCH]["min_free_mem_gb"] == pytest.approx(5.5)
    assert int(PROFILE_PRESETS[Profile.BENCH]["mem_gb"] * (1 << 30)) <= 6_184_752_906
    assert int(PROFILE_PRESETS[Profile.BENCH]["mem_gb"] * (1 << 30)) <= 6_240_000_000
    node_8 = NodeRecord(
        node_id="m-8",
        caps=NodeCapabilities(cpu_cores=8, perf_cores=4, gpu_cores=10, mem_gb=8.0),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=5.5, idle_cpu_cores=6.0),
        config=NodeConfig(max_uma_fraction=0.78),
    )
    bench_default = JobRecord(
        job_id="b-def",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"]),
    )
    assert policy.can_node_admit(node_8, q_gpu, bench_default, []).admitted is True

    bench_8g = JobRecord(
        job_id="b-8g",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"], mem_gb=8.0),
    )
    dec_8g = policy.can_node_admit(node_8, q_gpu, bench_8g, [])
    assert dec_8g.admitted is False
    assert dec_8g.reason == "mem_gb(8.0)>node_uma_cap(6.2)"


def _make_mock_lifecycle_server(responses: list[dict[str, Any]]) -> tuple[socketserver.TCPServer, str, list[str]]:
    calls: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            calls.append(self.path)
            idx = min(len(calls) - 1, len(responses) - 1)
            body = json.dumps(responses[idx]).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", calls


def test_fw2_eviction_wait_if_busy_false_and_nonstrict_gpu_agent(tmp_path: Path) -> None:
    # 1. IdleEvictHttpHook with wait_if_busy=False makes 1 attempt on busy server without retrying.
    srv_busy, url_busy, calls_busy = _make_mock_lifecycle_server(
        [{"evicted": False, "lifecycle": {"state": "LOADED", "active_requests": 2}}]
    )
    srv_idle, url_idle, calls_idle = _make_mock_lifecycle_server(
        [{"evicted": True, "lifecycle": {"state": "UNLOADED", "active_requests": 0}}]
    )
    try:
        hook = IdleEvictHttpHook(http_timeout_sec=1.0, poll_interval_sec=0.2)
        t0 = time.monotonic()
        res_busy = hook.evict(url_busy, timeout_sec=5.0, wait_if_busy=False)
        elapsed = time.monotonic() - t0
        assert res_busy.ok is False
        assert res_busy.reason == "server_busy"
        assert res_busy.attempts == 1
        assert len(calls_busy) == 1
        assert elapsed < 1.0

        res_idle = hook.evict(url_idle, timeout_sec=5.0, wait_if_busy=False)
        assert res_idle.ok is True
        assert res_idle.state == "UNLOADED"
        assert res_idle.evicted is True
        assert len(calls_idle) == 1
    finally:
        srv_busy.shutdown()
        srv_busy.server_close()
        srv_idle.shutdown()
        srv_idle.server_close()


class _MiniProbe:
    def __init__(self, sample: HostBurdenSample, *, mem_gb: float = 48.0) -> None:
        self.hw = telemetry_mod.HostHardwareProfile(
            os="darwin",
            arch="arm64",
            hostname="test-node.local",
            node_id="test-node",
            brand="Apple M4 Pro",
            chip_family="M4 Pro",
            hw_model="Mac16,7",
            mem_gb=mem_gb,
            cpu_cores=14,
            perf_cores=10,
            eff_cores=4,
            has_eff_cores=True,
            gpu_cores=20,
            has_nax=False,
            ane_cores=16,
            os_version="15.0",
        )
        self.sample = sample
        self.sample_calls: int = 0
        self.events: list[str] = []

    def probe_hardware(self) -> telemetry_mod.HostHardwareProfile:
        return self.hw

    def sample_burden(self) -> HostBurdenSample:
        self.sample_calls += 1
        self.events.append("sample_burden")
        return dataclasses.replace(self.sample, timestamp=time.time())

    def list_processes(self) -> list[ProcessInfo]:
        return []


class _MiniClient:
    def __init__(self, job: JobRecord | None) -> None:
        self._job = job
        self.releases: list[tuple[str, str, int, str]] = []
        self.completions: list[dict[str, Any]] = []
        self.heartbeats: list[NodeTelemetry] = []
        self.logs: list[bytes] = []
        self.events: list[str] = []

    def register_node(self, node_id: str, caps: Any, *, config: Any = None, telemetry: Any = None) -> NodeRecord:
        return NodeRecord(node_id=node_id, caps=caps, config=config or NodeConfig(), telemetry=telemetry or NodeTelemetry())

    def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
        self.heartbeats.append(telemetry)
        return NodeRecord(node_id=node_id, telemetry=telemetry)

    def claim_job(self, node_id: str, *, lease_ttl_sec: float = 30.0, telemetry: Any = None) -> ClaimResult:
        j = self._job
        self._job = None
        return ClaimResult(job=j, retry_after_sec=0.05)

    def heartbeat_job(self, *_a: Any, **_kw: Any) -> Any:
        from fast_worker.protocol import LeaseHeartbeatResult
        return LeaseHeartbeatResult(ok=True, lease_until=time.time() + 30.0)

    def append_job_logs(self, _jid: str, _nid: str, _ft: int, chunk: bytes) -> None:
        self.logs.append(chunk)
        self.events.append("append_job_logs")

    def release_job(self, job_id: str, node_id: str, fencing_token: int, *, reason: str = "") -> None:
        self.releases.append((job_id, node_id, fencing_token, reason))

    def complete_job(self, job_id: str, node_id: str, fencing_token: int, **kwargs: Any) -> None:
        self.completions.append({"job_id": job_id, **kwargs})


def _wait_until(pred: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError("timed out waiting for condition")


def test_fw2_agent_nonstrict_eviction_low_uma_and_wired_clamp(tmp_path: Path) -> None:
    probe = _MiniProbe(
        HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=6.0,
            total_mem_gb=48.0,
            swap_used_mib=10.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
        )
    )
    evict_calls: list[tuple[str, bool]] = []

    class _MixedEvictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0, wait_if_busy: bool = True) -> EvictionResult:
            evict_calls.append((url, wait_if_busy))
            if "busy" in url:
                return EvictionResult(url=url, ok=False, state="LOADED", evicted=False, active_requests=1, attempts=1, elapsed_ms=1.0, reason="server_busy")
            # Evicting idle server frees 14 GiB -> 20 GiB free.
            probe.sample = dataclasses.replace(probe.sample, free_uma_gb=20.0)
            return EvictionResult(url=url, ok=True, state="UNLOADED", evicted=True, active_requests=0, attempts=1, elapsed_ms=1.0, reason="unloaded")

    launched_specs: list[ExecutionSpec] = []

    class _DoneHandle:
        is_running = False
        is_paused = False
        is_demoted = False
        pid = 1234
        pgid = 1234
        paused_sec = 0.0
        paused_count = 0
        last_output_at = None
        last_log_line = None
        plan = placement_mod.PlacementPlan()

        def __init__(self, spec: ExecutionSpec) -> None:
            self._spec = spec

        def wait(self, timeout: float | None = None) -> ExecutionReceipt:
            if self._spec.on_before_log_flush is not None:
                self._spec.on_before_log_flush()
            return ExecutionReceipt(job_id=self._spec.job_id, state="succeeded", exit_code=0, peak_pgrp_footprint_mib=50.0, peak_inst_pgrp_footprint_mib=40.0, max_proc_lifetime_max_footprint_mib=45.0)

    class _CaptureExec:
        def launch(self, spec: ExecutionSpec, **_kw: Any) -> _DoneHandle:
            launched_specs.append(spec)
            return _DoneHandle(spec)

    job = JobRecord(
        job_id="nonstrict-gpu-1",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "run.py"],
            mem_gb=12.0,
            min_free_mem_gb=4.0,
            mem_limit_gb=14.0,
        ),
        state=JobState.RUNNING,
        fencing_token=7,
    )
    client = _MiniClient(job)
    agent = WorkerAgent(
        client,  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "st",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:8001/busy", "http://127.0.0.1:8002/idle"),
            claim_poll_sec=0.02,
            burden_interval_sec=5.0,
            strict_quiesce_wait_sec=0.5,
            auto_scan_weights=False,
        ),
        probe=probe,  # type: ignore[arg-type]
        executor=_CaptureExec(),  # type: ignore[arg-type]
        evictor=_MixedEvictor(),
    )
    agent.start()
    try:
        _wait_until(lambda: len(client.completions) == 1)
    finally:
        agent.shutdown(grace_sec=0.5)

    # Both URLs tried once with wait_if_busy=False; busy NOT retried; idle evicted and recorded.
    assert evict_calls == [
        ("http://127.0.0.1:8001/busy", False),
        ("http://127.0.0.1:8002/idle", False),
    ]
    assert len(launched_specs) == 1
    assert launched_specs[0].placement.safe_wired_limit_bytes == (14 << 30)
    receipt = JobReceipt.from_dict(client.completions[0]["receipt"])
    assert receipt.evicted_servers == ["http://127.0.0.1:8002/idle"]
    assert receipt.extra["peak_inst_pgrp_footprint_mib"] == pytest.approx(40.0)
    assert receipt.extra["max_proc_lifetime_max_footprint_mib"] == pytest.approx(45.0)

    # Pre-launch check releases when free_uma < job.mem_gb even though >= min_free_mem_gb.
    probe2 = _MiniProbe(
        HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=10.0,
            total_mem_gb=48.0,
            swap_used_mib=0.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
        )
    )
    job2 = JobRecord(
        job_id="nonstrict-gpu-low",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "run.py"], mem_gb=12.0, min_free_mem_gb=4.0),
        state=JobState.RUNNING,
        fencing_token=3,
    )
    client2 = _MiniClient(job2)
    agent2 = WorkerAgent(
        client2,  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "st2",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            burden_interval_sec=5.0,
            strict_quiesce_wait_sec=0.05,
            auto_scan_weights=False,
        ),
        probe=probe2,  # type: ignore[arg-type]
        executor=_CaptureExec(),  # type: ignore[arg-type]
    )
    agent2.start()
    try:
        _wait_until(lambda: len(client2.releases) == 1)
    finally:
        agent2.shutdown(grace_sec=0.5)
    assert client2.releases[0][3] == "low_free_uma"

    # Ample UMA on non-strict SOFT GPU job does NOT evict idle servers unnecessarily.
    probe3 = _MiniProbe(
        HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=38.0,
            total_mem_gb=48.0,
            swap_used_mib=0.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
        )
    )
    ample_calls: list[str] = []

    class _NoEvict:
        def evict(self, url: str, **_kw: Any) -> EvictionResult:
            ample_calls.append(url)
            return EvictionResult(url=url, ok=True, state="UNLOADED", evicted=True, active_requests=0, attempts=1, elapsed_ms=0.1, reason="unloaded")

    job3 = JobRecord(
        job_id="nonstrict-gpu-ample",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "run.py"], mem_gb=4.0, min_free_mem_gb=2.0),
        state=JobState.RUNNING,
        fencing_token=4,
    )
    client3 = _MiniClient(job3)
    agent3 = WorkerAgent(
        client3,  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "st3",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:8009/warm",),
            claim_poll_sec=0.02,
            burden_interval_sec=5.0,
            auto_scan_weights=False,
        ),
        probe=probe3,  # type: ignore[arg-type]
        executor=_CaptureExec(),  # type: ignore[arg-type]
        evictor=_NoEvict(),
    )
    agent3.start()
    try:
        _wait_until(lambda: len(client3.completions) == 1)
    finally:
        agent3.shutdown(grace_sec=0.5)
    assert ample_calls == []


# ---------------------------------------------------------------------------
# FW-3: vm_statistics64 swapouts/pageouts & post_sample before log flush
# ---------------------------------------------------------------------------


def test_fw3_vm_stat64_paging_and_receipt_deltas(tmp_path: Path) -> None:
    assert parse_vm_stat64_paging(b"short") is None
    buf = bytearray(416)
    struct.pack_into("<Q", buf, 40, 12345)   # pageouts
    struct.pack_into("<Q", buf, 120, 67890)  # swapouts
    assert parse_vm_stat64_paging(bytes(buf)) == (12345, 67890)

    # Single host_statistics64 call returns (free_uma_gb, pageouts, swapouts).
    page_size = 16384
    ppg = (1 << 30) // page_size
    struct.pack_into("<I", buf, 0, 2 * ppg)  # 2 GiB free
    raw_bytes = bytes(buf)

    probe = object.__new__(DarwinTelemetryProbe)
    probe._read_vm_stat64_raw = lambda: (raw_bytes, page_size)  # type: ignore[method-assign]
    assert probe._read_vm_stat64_metrics("normal") == (2.0, 12345, 67890)

    s = HostBurdenSample(timestamp=1.0, swap_used_mib=100.31, vm_pageouts=12345, vm_swapouts=67890)
    assert HostBurdenSample.from_dict(s.to_dict()) == s
    assert HostBurdenSample.from_dict({"timestamp": 1.0}).vm_swapouts is None

    # Linux probe leaves vm_pageouts / vm_swapouts as None.
    proc_root = tmp_path / "proc"
    sys_root = tmp_path / "sys"
    proc_root.mkdir()
    sys_root.mkdir()
    (proc_root / "meminfo").write_text("MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n", encoding="utf-8")
    (proc_root / "loadavg").write_text("0.1 0.1 0.1 1/10 1\n", encoding="utf-8")
    (proc_root / "stat").write_text("cpu 10 0 10 80 0 0 0 0\n", encoding="utf-8")
    ls = LinuxTelemetryProbe(proc_root=proc_root, sys_root=sys_root, enable_nvidia_smi=False).sample_burden()
    assert ls.vm_pageouts is None
    assert ls.vm_swapouts is None

    # JobReceipt round-trip preserves vm_swapouts_delta / vm_pageouts_delta AND raw swap_delta_mib.
    rec = JobReceipt(job_id="j", swap_delta_mib=0.31, vm_swapouts_delta=0, vm_pageouts_delta=0)
    assert JobReceipt.from_dict(rec.to_dict()).to_dict() == rec.to_dict()
    assert JobReceipt.from_dict({"job_id": "old"}).vm_swapouts_delta is None

    if sys.platform == "darwin":
        live = DarwinTelemetryProbe(enable_ioreport=False)
        try:
            ls_mac = live.sample_burden()
            assert isinstance(ls_mac.vm_pageouts, int) and ls_mac.vm_pageouts >= 0
            assert isinstance(ls_mac.vm_swapouts, int) and ls_mac.vm_swapouts >= 0
        finally:
            live.close()


def test_fw3_post_sample_captured_before_log_flush(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. JobExecutor invokes on_before_log_flush strictly before CappedLogWriter.join.
    order: list[str] = []
    orig_join = executor_mod.CappedLogWriter.join

    def _wrapped_join(self: Any, timeout: float | None = None) -> None:
        order.append("log_writer_join")
        orig_join(self, timeout=timeout)

    monkeypatch.setattr(executor_mod.CappedLogWriter, "join", _wrapped_join)
    rec = execute_job(
        ExecutionSpec(
            job_id="fw3-order",
            cmd=[sys.executable, "-c", "print('hello')"],
            log_path=str(tmp_path / "order.log"),
            on_before_log_flush=lambda: order.append("on_before_log_flush"),
        )
    )
    assert rec.state == "succeeded"
    assert order == ["on_before_log_flush", "log_writer_join"]

    # 2. WorkerAgent captures post_sample BEFORE log_shipper.stop_and_final_flush (even when flush bumps swap!).
    probe = _MiniProbe(
        HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=32.0,
            total_mem_gb=48.0,
            swap_used_mib=100.0,
            swap_delta_10s_mib=0.0,
            vm_pageouts=500,
            vm_swapouts=10,
            vm_pressure="normal",
            thermal_state="nominal",
        )
    )
    import fast_worker.agent as agent_mod
    orig_flush = agent_mod._LocalLogShipper.stop_and_final_flush
    ship_order: list[str] = []

    def _wrapped_flush(self: Any) -> None:
        ship_order.append("stop_and_final_flush")
        # Simulate swap/pageout bump caused by final log flush — must NOT pollute post_sample!
        probe.sample = dataclasses.replace(probe.sample, swap_used_mib=999.0, vm_pageouts=9999, vm_swapouts=999)
        orig_flush(self)

    monkeypatch.setattr(agent_mod._LocalLogShipper, "stop_and_final_flush", _wrapped_flush)

    class _NoHookExec:
        def launch(self, spec: ExecutionSpec, **_kw: Any) -> Any:
            class _H:
                is_running = False
                is_paused = False
                is_demoted = False
                pid = 42
                pgid = 42
                paused_sec = 0.0
                paused_count = 0
                last_output_at = None
                last_log_line = None
                plan = placement_mod.PlacementPlan()

                def wait(self, timeout: float | None = None) -> ExecutionReceipt:
                    # During the job itself, host swapusage drifts +0.31 MiB with 0 swapouts and 0 pageouts.
                    probe.sample = dataclasses.replace(probe.sample, swap_used_mib=100.31)
                    ship_order.append("wait_done")
                    return ExecutionReceipt(job_id=spec.job_id, state="succeeded", exit_code=0)

            return _H()

    job = JobRecord(
        job_id="fw3-agent-order",
        spec=JobSpec.from_profile(Profile.CPU, ["echo", "ok"]),
        state=JobState.RUNNING,
        fencing_token=1,
    )
    client = _MiniClient(job)
    agent = WorkerAgent(
        client,  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "st_fw3",
            legacy_gpu_lock_path=None,
            claim_poll_sec=0.02,
            burden_interval_sec=5.0,
            auto_scan_weights=False,
        ),
        probe=probe,  # type: ignore[arg-type]
        executor=_NoHookExec(),  # type: ignore[arg-type]
    )
    agent.start()
    try:
        _wait_until(lambda: len(client.completions) == 1)
    finally:
        agent.shutdown(grace_sec=0.5)

    receipt = JobReceipt.from_dict(client.completions[0]["receipt"])
    assert receipt.swap_delta_mib == pytest.approx(0.31)
    assert receipt.vm_swapouts_delta == 0
    assert receipt.vm_pageouts_delta == 0
    assert ship_order == ["wait_done", "stop_and_final_flush"]


# ---------------------------------------------------------------------------
# FW-4: language_server, anecompilerservice, 2-read AGX confirm, PROC_PIDTASKINFO delta
# ---------------------------------------------------------------------------


def test_fw4_language_server_and_anecompilerservice() -> None:
    lsp_45 = ProcessInfo(1, 0, 1, 45.0, 300.0, None, "/opt/lsp/language_server --stdio")
    lsp_60 = ProcessInfo(2, 0, 2, 60.0, 300.0, None, "/usr/bin/python3 -m pyright-language-server")
    lsp_65 = ProcessInfo(3, 0, 3, 65.0, 300.0, None, "/opt/lsp/language_server --stdio")
    lsp_5 = ProcessInfo(4, 0, 4, 5.0, 300.0, None, "/opt/lsp/language_server --stdio")

    assert classify_contender_process(lsp_45) == "ide_helper"
    assert classify_contender_process(lsp_60) == "ide_helper"
    assert classify_contender_process(lsp_65) == "ide_helper"
    assert classify_contender_process(lsp_5) is None

    rep_ok = scan_quiescence(processes=[lsp_45, lsp_60], exclude_self=False, agx_device_util_pct=0.0)
    assert rep_ok.quiescent is True
    assert rep_ok.contender_count == 0
    assert len(rep_ok.advisory_contenders) == 2

    rep_block = scan_quiescence(processes=[lsp_65], exclude_self=False, agx_device_util_pct=0.0)
    assert rep_block.quiescent is False
    assert rep_block.categories == ["ide_helper"]

    for cmd in (
        "ANECompilerService",
        "anecompilerservice",
        "ANECOMPILERSERVICE",
        "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/XPCServices/ANECompilerService.xpc/Contents/MacOS/ANECompilerService",
    ):
        assert classify_contender_process(ProcessInfo(10, 1, 10, 99.0, 100.0, None, cmd)) is None

    # Unrelated python process merely referencing the string in an arg is NOT exempted.
    fake_ane = ProcessInfo(11, 1, 11, 50.0, 100.0, None, "python3 train.py --tag anecompilerservice")
    assert classify_contender_process(fake_ane) == "compute_worker"


def test_fw4_agx_two_read_confirmation() -> None:
    sleeps: list[float] = []

    # 1. Single-frame spike (18% -> 1%) clears contention and passes through assess_host_burden.
    rep_spike = scan_quiescence(
        processes=[],
        exclude_self=False,
        agx_device_util_pct=18.0,
        agx_util_reader=lambda: 1.0,
        agx_confirm_delay_sec=0.12,
        sleep_fn=sleeps.append,
    )
    assert sleeps == [0.12]
    assert rep_spike.quiescent is True
    assert rep_spike.agx_spike_unconfirmed is True
    assert rep_spike.agx_util_pct == pytest.approx(1.0)
    assert QuiescenceReport.from_dict(rep_spike.to_dict()) == rep_spike

    sample_spike = HostBurdenSample(
        timestamp=1.0,
        free_uma_gb=32.0,
        total_mem_gb=48.0,
        swap_delta_10s_mib=0.0,
        vm_pressure="normal",
        thermal_state="nominal",
        agx_device_util_pct=18.0,
    )
    assessment = assess_host_burden(sample_spike, quiescence=rep_spike)
    assert assessment.burden_state == "idle"
    assert assessment.allow_strict_bench is True

    # 2. Sustained load (18% -> 14%) confirms contention.
    rep_busy = scan_quiescence(
        processes=[],
        exclude_self=False,
        agx_device_util_pct=18.0,
        agx_util_reader=lambda: 14.0,
        agx_confirm_delay_sec=0.0,
    )
    assert rep_busy.quiescent is False
    assert rep_busy.agx_spike_unconfirmed is False
    assert rep_busy.agx_util_pct == pytest.approx(14.0)
    assert "external_agx_util:14.0%" in rep_busy.reason

    # 3. Reader error / None on confirmatory read fails closed.
    rep_err = scan_quiescence(
        processes=[],
        exclude_self=False,
        agx_device_util_pct=18.0,
        agx_util_reader=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        agx_confirm_delay_sec=0.0,
    )
    assert rep_err.quiescent is False

    rep_none = scan_quiescence(
        processes=[],
        exclude_self=False,
        agx_device_util_pct=18.0,
        agx_util_reader=lambda: None,
        agx_confirm_delay_sec=0.0,
    )
    assert rep_none.quiescent is False

    # 4. No reader/probe supplied fails closed on the static reading.
    rep_static = scan_quiescence(processes=[], exclude_self=False, agx_device_util_pct=18.0)
    assert rep_static.quiescent is False


def test_fw4_agent_single_frame_agx_spike_suppressed(tmp_path: Path) -> None:
    reads = [18.0, 0.5]
    probe = _MiniProbe(
        HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=32.0,
            total_mem_gb=48.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
        )
    )
    orig_sample = probe.sample_burden

    def _next_sample() -> HostBurdenSample:
        val = reads.pop(0) if reads else 0.5
        return dataclasses.replace(orig_sample(), agx_device_util_pct=val)

    probe.sample_burden = _next_sample  # type: ignore[method-assign]
    agent = WorkerAgent(
        _MiniClient(None),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "st_agx",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=probe,  # type: ignore[arg-type]
    )
    assessment, tel = agent._sample_and_assess_burden(force_quiescence_scan=True)
    assert assessment.burden_state == "idle"
    assert assessment.allow_strict_bench is True
    assert assessment.quiescence.agx_spike_unconfirmed is True
    assert tel.agx_util_pct == pytest.approx(0.5)


def test_fw4_darwin_proc_pidtaskinfo_delta_and_ps_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    ps_out = (
        "  101 1 101 85.0 10240 31 /usr/bin/python3 worker.py\n"
        "  102 1 102 42.0 20480 31 /System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer\n"
    )
    monkeypatch.setattr(telemetry_mod.subprocess, "check_output", lambda *_a, **_kw: ps_out)

    # Apple Silicon timebase 125/3 ns/tick -> 24_000_000 ticks/sec.
    ticks_per_sec = 24_000_000
    now = [100.0]
    monkeypatch.setattr(telemetry_mod.time, "monotonic", lambda: now[0])

    probe = object.__new__(DarwinTelemetryProbe)
    probe._lock = threading.Lock()
    probe._libsystem = None
    probe._libproc = None
    probe._timebase_ns_per_tick = 125.0 / 3.0
    probe.proc_cpu_delta_window_sec = 2.0
    probe._proc_cpu_history = {}

    cpu_ticks: dict[int, int | None] = {101: 100 * ticks_per_sec, 102: None}  # 102 = EPERM root daemon
    probe.read_pid_taskinfo = lambda pid: (  # type: ignore[method-assign]
        None if cpu_ticks.get(pid) is None else {"total_user": cpu_ticks[pid], "total_system": 0}
    )

    # 1. Cold first call seeds history and falls back to ps %cpu.
    p1 = {p.pid: p for p in probe.list_processes()}
    assert p1[101].cpu_pct == pytest.approx(85.0)
    assert p1[102].cpu_pct == pytest.approx(42.0)

    # 2. After 2.0s with 1.0s CPU consumed -> 50.0% (replaces stale 85% ps EWMA); root daemon stays 42.0%.
    now[0] = 102.0
    cpu_ticks[101] = 101 * ticks_per_sec
    p2 = {p.pid: p for p in probe.list_processes()}
    assert p2[101].cpu_pct == pytest.approx(50.0)
    assert p2[102].cpu_pct == pytest.approx(42.0)

    # 3. After another 2.0s with 0 CPU consumed -> 0.0% immediately (no 30-60s EWMA tail).
    now[0] = 104.0
    p3 = {p.pid: p for p in probe.list_processes()}
    assert p3[101].cpu_pct == pytest.approx(0.0)

    # 4. Counter going backwards (PID reuse) or exception falls back to ps %cpu.
    now[0] = 106.0
    cpu_ticks[101] = 5 * ticks_per_sec
    p4 = {p.pid: p for p in probe.list_processes()}
    assert p4[101].cpu_pct == pytest.approx(85.0)

    def _boom(_pid: int) -> dict[str, int] | None:
        raise OSError("libproc error")

    orig_read = probe.read_pid_taskinfo
    probe.read_pid_taskinfo = _boom  # type: ignore[method-assign]
    now[0] = 108.0
    p_err = {p.pid: p for p in probe.list_processes()}
    assert p_err[101].cpu_pct == pytest.approx(85.0)
    probe.read_pid_taskinfo = orig_read  # type: ignore[method-assign]

    # 5. Blocking single-shot 2s delta via scan_quiescence with injected sleep_fn (zero real sleep).
    probe._proc_cpu_history.clear()
    now[0] = 200.0
    cpu_ticks[101] = 10 * ticks_per_sec
    slept: list[float] = []

    def _fake_sleep(sec: float) -> None:
        slept.append(sec)
        now[0] += sec
        cpu_ticks[101] = 10 * ticks_per_sec + int(0.08 * ticks_per_sec * sec)  # 8% CPU (< 10%)

    rep = scan_quiescence(
        probe=probe,  # type: ignore[arg-type]
        exclude_self=False,
        agx_device_util_pct=0.0,
        cpu_sample_interval_sec=2.0,
        sleep_fn=_fake_sleep,
    )
    assert slept == [2.0]
    assert rep.quiescent is True
    assert rep.contender_count == 0


# ---------------------------------------------------------------------------
# Import speed & stdlib purity
# ---------------------------------------------------------------------------


def test_fw_bare_import_no_ctypes_and_fast() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys, time\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "t0 = time.perf_counter()\n"
        "import fast_worker\n"
        "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "bad = [m for m in ('ctypes', 'mlx', 'numpy', 'fast_shared') if m in sys.modules]\n"
        "assert not bad, f'unexpected eager imports: {bad}'\n"
        "print(f'{dt_ms:.3f}')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    timings = [
        float(subprocess.check_output([sys.executable, "-IB", "-c", code], text=True, env=env).strip())
        for _ in range(3)
    ]
    assert min(timings) < 10.0, f"bare import fast_worker too slow: {timings}"


# ---------------------------------------------------------------------------
# Review FIX-FIRST regressions (P1-1..P1-3, P2-1..P2-8, nits)
# ---------------------------------------------------------------------------


def _make_resident_eligible_job(
    tmp_path: Path,
    *,
    job_id: str,
    node_id: str,
    key_hex: str,
    mem_gb: float = 10.0,
    min_free_mem_gb: float = 4.0,
) -> JobRecord:
    inp = str((tmp_path / f"{job_id}.in").resolve())
    out = str((tmp_path / f"{job_id}.out").resolve())
    spec = JobSpec(
        cmd=[
            sys.executable,
            "-m",
            "fast_shared.worker_bridge",
            "--run-batch-group",
            "--input",
            inp,
            "--output",
            out,
            "--verify-batch-model",
            f"--resident-key={key_hex}",
        ],
        queue="gpu",
        workload_class=WorkloadClass.GPU_DECODE,
        quiesce=QuiesceMode.NONE,
        mem_gb=mem_gb,
        min_free_mem_gb=min_free_mem_gb,
        sync_mode="none",
        require={"node_id": node_id},
        retries=0,
        retry_on_lease_loss=False,
        preemptible=False,
    )
    return JobRecord(
        job_id=job_id,
        spec=spec,
        node_id=node_id,
        attempts=1,
        fencing_token=1,
        state=JobState.RUNNING,
    )


def test_p1_1_resident_pool_scheduler_and_agent_credit_and_retire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    lock_file = str(tmp_path / "gpu.lock")
    key_a = "a" * 64
    key_b = "b" * 64
    node_id = "res-node"

    # NodeTelemetry round-trip with resident_footprint_gb & evictable server fields.
    rt = NodeTelemetry(resident_mem_gb=10.0, resident_footprint_gb=6.0, evictable_server_mem_gb=12.5, has_evictable_servers=True)
    assert NodeTelemetry.from_dict(rt.to_dict()).to_dict() == rt.to_dict()
    legacy_tel = NodeTelemetry.from_dict({})
    assert legacy_tel.resident_footprint_gb is None
    assert legacy_tel.evictable_server_mem_gb == 0.0
    assert legacy_tel.has_evictable_servers is False

    class _FakeResidentProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.pgid = pid
            self.is_running = True
            self.plan = placement_mod.PlacementPlan()
            self.cancelled = False

        def cancel(self, _reason: str = "") -> None:
            self.cancelled = True
            self.is_running = False

        def wait(self, timeout: float | None = None) -> ExecutionReceipt:
            return ExecutionReceipt(job_id="res", state="cancelled", exit_code=0)

    class _FakeChan:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    def _run_case(
        *,
        job_key: str,
        free_uma_gb: float,
        declared_mem_gb: float,
        measured_fp_mib: float,
        reuse_until: float,
        freed_on_retire_gb: float = 0.0,
        mem_gb: float = 10.0,
        min_free_mem_gb: float = 4.0,
    ) -> tuple[bool, str, _MiniClient, _FakeResidentProc, list[str], NodeTelemetry]:
        monkeypatch.setattr(resident_mod, "read_pgid_footprint_mib", lambda _pg: measured_fp_mib)
        monkeypatch.setattr(resident_mod.legacy_lock, "has_legacy_queue_tickets", lambda *_a, **_kw: False)

        probe = _MiniProbe(
            HostBurdenSample(
                timestamp=time.time(),
                free_uma_gb=free_uma_gb,
                total_mem_gb=24.0,
                swap_used_mib=0.0,
                swap_delta_10s_mib=0.0,
                vm_pressure="normal",
                thermal_state="nominal",
            ),
            mem_gb=24.0,
        )
        launched_kinds: list[str] = []

        class _DoneRun:
            is_running = False
            is_paused = False
            is_demoted = False
            pid = 7001
            pgid = 7001
            paused_sec = 0.0
            paused_count = 0
            last_output_at = None
            last_log_line = None
            metrics = {"reused": True}
            plan = placement_mod.PlacementPlan()

            def __init__(self, jid: str) -> None:
                self._jid = jid

            def wait(self, timeout: float | None = None) -> ExecutionReceipt:
                return ExecutionReceipt(job_id=self._jid, state="succeeded", exit_code=0)

        class _StubExec:
            def launch(self, spec: ExecutionSpec, **_kw: Any) -> _DoneRun:
                launched_kinds.append("exec")
                return _DoneRun(spec.job_id)

        client = _MiniClient(None)
        agent = WorkerAgent(
            client,  # type: ignore[arg-type]
            AgentConfig(
                node_id=node_id,
                state_dir=tmp_path / f"st_{job_key[:4]}_{free_uma_gb}_{measured_fp_mib}",
                legacy_gpu_lock_path=lock_file,
                strict_quiesce_wait_sec=0.05,
                auto_scan_weights=False,
            ),
            probe=probe,  # type: ignore[arg-type]
            executor=_StubExec(),  # type: ignore[arg-type]
        )
        pool = ResidentPool(agent._executor, idle_sec=30.0)
        proc = _FakeResidentProc(7001)
        orig_cancel = proc.cancel

        def _cancel_and_free(reason: str = "") -> None:
            orig_cancel(reason)
            if freed_on_retire_gb > 0.0 and probe.sample.free_uma_gb is not None:
                probe.sample = dataclasses.replace(
                    probe.sample, free_uma_gb=probe.sample.free_uma_gb + freed_on_retire_gb
                )

        proc.cancel = _cancel_and_free  # type: ignore[method-assign]
        seed_job = _make_resident_eligible_job(
            tmp_path, job_id="seed", node_id=node_id, key_hex=key_a, mem_gb=mem_gb, min_free_mem_gb=min_free_mem_gb
        )
        lp, preq = agent._build_job_placement(seed_job)
        pool.process = proc
        pool.channel = _FakeChan()
        pool.memory = declared_mem_gb
        pool.lock_path = lp
        pool.reuse_until = reuse_until
        pool.key = pool.make_key(
            list(seed_job.cmd), None, preq, lp, seed_job.owner, seed_job.mem_gb, seed_job.mem_limit_gb
        )

        def _fake_pool_launch(spec: ExecutionSpec, _entry: Any) -> _DoneRun:
            launched_kinds.append("resident_reuse" if pool.process is not None else "resident_cold")
            return _DoneRun(spec.job_id)

        pool.launch = _fake_pool_launch  # type: ignore[method-assign]
        agent._resident = pool

        job = _make_resident_eligible_job(
            tmp_path,
            job_id=f"j-{job_key[:4]}-{free_uma_gb}",
            node_id=node_id,
            key_hex=job_key,
            mem_gb=mem_gb,
            min_free_mem_gb=min_free_mem_gb,
        )
        _, tel = agent._sample_and_assess_burden(force_quiescence_scan=True)
        node = NodeRecord(node_id=node_id, caps=agent._caps, config=agent._node_config, telemetry=tel)
        dec = policy.can_node_admit(node, q_gpu, job, [])
        if dec.admitted:
            entry = agent_mod._ActiveJob(job=job, fencing_token=1, lease_until=time.monotonic() + 30.0)
            agent._run_job(entry)
        return dec.admitted, dec.reason, client, proc, launched_kinds, tel

    # 1. Same-key reuse: free=5.0 (>= min_free 4.0), declared=10.0, actual=6.0 -> 5+6=11 >= 10 -> admitted & reused!
    adm, _r, cl, proc, kinds, tel = _run_case(
        job_key=key_a, free_uma_gb=5.0, declared_mem_gb=10.0, measured_fp_mib=6.0 * 1024.0, reuse_until=time.monotonic() + 60.0
    )
    assert tel.resident_mem_gb == pytest.approx(10.0)
    assert tel.resident_footprint_gb == pytest.approx(6.0)
    assert adm is True, f"rejected: {_r!r}, tel={tel!r}"
    assert proc.cancelled is False
    assert kinds == ["resident_reuse"]
    assert len(cl.completions) == 1 and cl.releases == []

    # 2. No over-credit when actual footprint (2.0) < declared (10.0): free=5.0 -> 5+2=7 < 10 -> rejected!
    adm2, reason2, _cl2, _p2, _k2, _t2 = _run_case(
        job_key=key_a, free_uma_gb=5.0, declared_mem_gb=10.0, measured_fp_mib=2.0 * 1024.0, reuse_until=time.monotonic() + 60.0
    )
    assert adm2 is False
    assert reason2 == "free_uma_below_floor(7.0<10.0)"

    # 3. Mismatched key retires resident BEFORE Step 3, freeing 6.0 GiB (5.0 -> 11.0) -> runs cold without ping-pong!
    adm3, _r3, cl3, proc3, kinds3, _t3 = _run_case(
        job_key=key_b,
        free_uma_gb=5.0,
        declared_mem_gb=10.0,
        measured_fp_mib=6.0 * 1024.0,
        reuse_until=time.monotonic() + 60.0,
        freed_on_retire_gb=6.0,
    )
    assert adm3 is True
    assert proc3.cancelled is True
    assert kinds3 == ["resident_cold"]
    assert len(cl3.completions) == 1 and cl3.releases == []

    # 4. Expired reuse_until also retires resident before Step 3.
    adm4, _r4, cl4, proc4, kinds4, _t4 = _run_case(
        job_key=key_a,
        free_uma_gb=5.0,
        declared_mem_gb=10.0,
        measured_fp_mib=6.0 * 1024.0,
        reuse_until=time.monotonic() - 1.0,
        freed_on_retire_gb=6.0,
    )
    assert adm4 is True
    assert proc4.cancelled is True
    assert kinds4 == ["resident_cold"]
    assert len(cl4.completions) == 1 and cl4.releases == []

    # 5. Same key when free_uma (3.0) < min_free_mem_gb (4.0) but free + footprint (3+8=11 >= 10):
    #    retires instead of ping-ponging on min_free_mem_gb.
    adm5, _r5, cl5, proc5, kinds5, _t5 = _run_case(
        job_key=key_a,
        free_uma_gb=3.0,
        declared_mem_gb=10.0,
        measured_fp_mib=8.0 * 1024.0,
        reuse_until=time.monotonic() + 60.0,
        freed_on_retire_gb=8.0,
    )
    assert adm5 is True
    assert proc5.cancelled is True
    assert kinds5 == ["resident_cold"]
    assert len(cl5.completions) == 1 and cl5.releases == []


def test_p1_2_scheduler_evictable_server_admission_and_busy_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    state_dir = tmp_path / "st_evict"
    servers_dir = state_dir / "servers"
    servers_dir.mkdir(parents=True)
    srv_url = "http://127.0.0.1:18080"
    (servers_dir / "s1.json").write_text(
        json.dumps(
            {
                "schema": SERVER_REGISTRY_SCHEMA,
                "lifecycle_evict": True,
                "pid": os.getpid(),
                "url": srv_url,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(agent_mod.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(agent_mod, "list_descendant_tree", lambda pid, _pg, **_kw: ([pid], [pid]))
    monkeypatch.setattr(agent_mod, "read_pid_footprint_mib", lambda _p: 14.0 * 1024.0)

    # 1. Idle registered server holding 14 GiB on 24 GiB host (free_uma=6.0):
    #    both non-strict GPU (mem_gb=12) and strict bench (with & without active job) get past free_uma gate.
    probe = _MiniProbe(
        HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=6.0,
            total_mem_gb=24.0,
            swap_used_mib=0.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
        ),
        mem_gb=24.0,
    )
    evict_mode = {"state": "idle"}

    class _ToggleEvictor:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def evict(self, url: str, **_kw: Any) -> EvictionResult:
            self.calls.append(url)
            if evict_mode["state"] == "idle":
                probe.sample = dataclasses.replace(probe.sample, free_uma_gb=20.0)
                return EvictionResult(url=url, ok=True, state="UNLOADED", evicted=True, active_requests=0, attempts=1, elapsed_ms=1.0, reason="unloaded")
            return EvictionResult(url=url, ok=False, state="LOADED", evicted=False, active_requests=2, attempts=1, elapsed_ms=1.0, reason="server_busy")

    class _OkExec:
        def launch(self, spec: ExecutionSpec, **_kw: Any) -> Any:
            return SimpleNamespace(
                is_running=False, is_paused=False, is_demoted=False,
                pid=99, pgid=99, paused_sec=0.0, paused_count=0,
                last_output_at=None, last_log_line=None, plan=placement_mod.PlacementPlan(),
                wait=lambda timeout=None: ExecutionReceipt(job_id=spec.job_id, state="succeeded", exit_code=0),
            )

    evictor = _ToggleEvictor()
    client = _MiniClient(None)
    agent = WorkerAgent(
        client,  # type: ignore[arg-type]
        AgentConfig(
            node_id="m4-24",
            state_dir=state_dir,
            legacy_gpu_lock_path=None,
            strict_quiesce_wait_sec=0.05,
            auto_scan_weights=False,
        ),
        probe=probe,  # type: ignore[arg-type]
        executor=_OkExec(),  # type: ignore[arg-type]
        evictor=evictor,
    )
    _, tel = agent._sample_and_assess_burden(force_quiescence_scan=True)
    assert tel.has_evictable_servers is True
    assert tel.evictable_server_mem_gb == pytest.approx(14.0)

    node = NodeRecord(node_id="m4-24", caps=agent._caps, config=agent._node_config, telemetry=tel)
    gpu_job = JobRecord(
        job_id="g-12",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=12.0, min_free_mem_gb=4.0),
        state=JobState.RUNNING,
        fencing_token=1,
    )
    assert policy.can_node_admit(node, q_gpu, gpu_job, []).admitted is True

    strict_job = JobRecord(
        job_id="s-12",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"], quiesce="strict", mem_gb=12.0, min_free_mem_gb=4.0),
        state=JobState.RUNNING,
        fencing_token=2,
    )
    active_cpu = JobRecord(job_id="c-1", spec=JobSpec.from_profile(Profile.CPU, ["true"], mem_gb=1.0))
    dec_drain = policy.can_node_admit(node, q_gpu, strict_job, [active_cpu])
    assert dec_drain.needs_strict_drain is True
    assert policy.can_node_admit(node, q_gpu, strict_job, []).admitted is True

    # Run non-strict GPU job -> evicts idle server -> completes.
    agent._run_job(agent_mod._ActiveJob(job=gpu_job, fencing_token=1, lease_until=time.monotonic() + 30.0))
    assert evictor.calls == [srv_url]
    assert len(client.completions) == 1

    # 2. Reset free_uma=4.0 (uma_over_cap = 20/24 = 0.833 > 0.78) and mark server idle -> strict job runs.
    probe.sample = dataclasses.replace(probe.sample, free_uma_gb=4.0)
    _, tel_over = agent._sample_and_assess_burden(force_quiescence_scan=True)
    assert tel_over.burden_state == BurdenState.PRESSURED
    node_over = NodeRecord(node_id="m4-24", caps=agent._caps, config=agent._node_config, telemetry=tel_over)
    assert policy.can_node_admit(node_over, q_gpu, strict_job, []).admitted is True
    agent._run_job(agent_mod._ActiveJob(job=strict_job, fencing_token=2, lease_until=time.monotonic() + 30.0))
    assert len(client.completions) == 2

    # 3. Busy server triggers anti-thrash cooldown -> telemetry drops evictable credit -> scheduler blocks!
    evict_mode["state"] = "busy"
    probe.sample = dataclasses.replace(probe.sample, free_uma_gb=6.0)
    gpu_busy = JobRecord(
        job_id="g-busy",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=12.0, min_free_mem_gb=4.0),
        state=JobState.RUNNING,
        fencing_token=3,
    )
    agent._run_job(agent_mod._ActiveJob(job=gpu_busy, fencing_token=3, lease_until=time.monotonic() + 30.0))
    assert client.releases and client.releases[-1][3] == "low_free_uma"
    assert client.heartbeats[-1].has_evictable_servers is False
    assert client.heartbeats[-1].evictable_server_mem_gb == 0.0
    node_cool = NodeRecord(
        node_id="m4-24",
        caps=agent._caps,
        config=agent._node_config,
        telemetry=dataclasses.replace(client.heartbeats[-1], burden_state=BurdenState.IDLE),
    )
    assert policy.can_node_admit(node_cool, q_gpu, gpu_busy, []).admitted is False

    # After cooldown expires, server is eligible again.
    agent._evict_busy_until = time.monotonic() - 1.0
    _, tel_after = agent._sample_and_assess_burden(force_quiescence_scan=True)
    assert tel_after.has_evictable_servers is True
    assert tel_after.evictable_server_mem_gb == pytest.approx(14.0)


def test_p1_3_read_agx_device_util_respects_min_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(telemetry_mod.time, "monotonic", lambda: now[0])
    probe = object.__new__(DarwinTelemetryProbe)
    probe._lock = threading.Lock()
    probe.agx_perf_min_interval_sec = 0.06
    probe._last_agx_perf_vals = (24.0, None, None, None, None)
    probe._last_agx_perf_mono = 99.99  # 10 ms ago (Thread B just reset IOKit counter)
    raw_calls = [0]

    def _raw_zero() -> tuple[float | None, ...]:
        raw_calls[0] += 1
        return (0.0, None, None, None, None)

    probe._read_agx_perf_stats = _raw_zero  # type: ignore[method-assign]

    # Within min_interval -> returns fresh cached 24.0% without self-zeroing or calling IOKit.
    assert probe.read_agx_device_util_pct() == pytest.approx(24.0)
    assert raw_calls[0] == 0
    assert probe._last_agx_perf_vals[0] == pytest.approx(24.0)

    # Past min_interval -> performs real read.
    now[0] = 100.06
    assert probe.read_agx_device_util_pct() == pytest.approx(0.0)
    assert raw_calls[0] == 1


def test_p2_1_heartbeat_and_post_sample_suppress_unconfirmed_agx_spike(tmp_path: Path) -> None:
    reads = [22.0, 0.5]
    probe = _MiniProbe(
        HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=32.0,
            total_mem_gb=48.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
        )
    )
    orig = probe.sample_burden
    probe.sample_burden = lambda: dataclasses.replace(orig(), agx_device_util_pct=reads.pop(0) if reads else 0.5)  # type: ignore[method-assign]
    client = _MiniClient(None)
    agent = WorkerAgent(
        client,  # type: ignore[arg-type]
        AgentConfig(state_dir=tmp_path / "st_hb", legacy_gpu_lock_path=None, auto_scan_weights=False),
        probe=probe,  # type: ignore[arg-type]
    )
    agent._push_status_heartbeat()
    assert len(client.heartbeats) == 1
    assert client.heartbeats[0].agx_util_pct == pytest.approx(0.5)
    assert client.heartbeats[0].burden_state == BurdenState.IDLE

    # Post-run sample also suppresses unconfirmed spike before recording contender sample.
    s_raw = HostBurdenSample(timestamp=1.0, agx_device_util_pct=27.0)
    q_unconf = QuiescenceReport(
        quiescent=True, contender_count=0, categories=[], contenders=[],
        agx_util_pct=0.25, external_flock_held=False, reason="quiescent", agx_spike_unconfirmed=True,
    )
    assert agent._apply_confirmed_agx_util(s_raw, q_unconf).agx_device_util_pct == pytest.approx(0.25)


def test_p2_2_list_processes_guards_and_timebase_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    ps_out = "  101 1 101 77.0 10240 31 /usr/bin/python3 worker.py\n"
    monkeypatch.setattr(telemetry_mod.subprocess, "check_output", lambda *_a, **_kw: ps_out)
    now = [100.0]
    monkeypatch.setattr(telemetry_mod.time, "monotonic", lambda: now[0])

    # 1. Failed mach_timebase_info returns None WITHOUT caching 1.0, falling back to ps %cpu.
    probe = object.__new__(DarwinTelemetryProbe)
    probe._libproc = None

    class _FailLib:
        def mach_timebase_info(self, _ptr: Any) -> int:
            return -1

    probe._libsystem = _FailLib()
    assert probe._get_timebase_ns_per_tick() is None
    assert getattr(probe, "_timebase_ns_per_tick", None) is None
    probe.read_pid_taskinfo = lambda _pid: {"total_user": 100, "total_system": 0}  # type: ignore[method-assign]
    assert probe.list_processes()[0].cpu_pct == pytest.approx(77.0)

    # 2. Out-of-order monotonic timestamp does not corrupt newer rolling sample.
    probe._timebase_ns_per_tick = 1e9  # 1 tick/sec for easy math
    ticks = {101: 10}
    probe.read_pid_taskinfo = lambda pid: {"total_user": ticks[pid], "total_system": 0}  # type: ignore[method-assign]
    now[0] = 200.0
    probe.list_processes()
    now[0] = 202.0
    ticks[101] = 11
    assert probe.list_processes()[0].cpu_pct == pytest.approx(50.0)
    now[0] = 201.0  # out-of-order older timestamp from concurrent thread
    ticks[101] = 999
    assert probe.list_processes()[0].cpu_pct == pytest.approx(77.0)
    assert probe._proc_cpu_history[101][1][-1] == (202.0, 11)

    # 3. Short-dt in interval > 0 branch falls back to ps %cpu instead of spiking.
    now[0] = 300.0
    ticks[101] = 20

    def _tiny_sleep(_s: float) -> None:
        now[0] += 0.0001  # 100 us << min_dt
        ticks[101] = 21

    assert probe.list_processes(sample_interval_sec=0.5, sleep_fn=_tiny_sleep)[0].cpu_pct == pytest.approx(77.0)

    # 4. interval > 0 detects PID reuse via proc_start_abstime and does not overwrite newer rolling entry.
    probe._libproc = object()
    start_val = [111]
    monkeypatch.setattr(
        telemetry_mod, "read_darwin_pid_rusage", lambda _pid, **_kw: {"proc_start_abstime": start_val[0]}
    )
    now[0] = 400.0
    ticks[101] = 50

    def _reuse_sleep(sec: float) -> None:
        now[0] += sec
        ticks[101] = 60  # higher ticks, same cmd, DIFFERENT start_abstime
        start_val[0] = 222

    assert probe.list_processes(sample_interval_sec=0.1, sleep_fn=_reuse_sleep)[0].cpu_pct == pytest.approx(77.0)

    # Newer rolling entry at t=500.0 preserved when interval > 0 finishes with t1=410.0.
    probe._proc_cpu_history[101] = (("/usr/bin/python3 worker.py", 222), [(500.0, 9999)])
    now[0] = 409.0
    ticks[101] = 60

    def _normal_sleep(_s: float) -> None:
        now[0] = 410.0
        ticks[101] = 61

    probe.list_processes(sample_interval_sec=1.0, sleep_fn=_normal_sleep)
    assert probe._proc_cpu_history[101][1][-1] == (500.0, 9999)


def test_p2_3_quiescence_probe_close_interruptible_sleep_and_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    closed = [0]

    class _OwnedProbe:
        def list_processes(self) -> list[ProcessInfo]:
            return []

        def close(self) -> None:
            closed[0] += 1

    monkeypatch.setattr(quiescence_mod, "create_telemetry_probe", lambda **_kw: _OwnedProbe())
    monkeypatch.setattr(
        quiescence_mod, "check_external_flock", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    with pytest.raises(RuntimeError, match="boom"):
        scan_quiescence(processes=None, probe=None, agx_device_util_pct=20.0, exclude_self=False)
    assert closed[0] == 1
    monkeypatch.undo()

    # Interruptible sleep returning True fails closed without calling reader.
    reader_called = [0]
    rep_int = scan_quiescence(
        processes=[],
        exclude_self=False,
        agx_device_util_pct=18.0,
        agx_confirm_delay_sec=0.5,
        sleep_fn=lambda _s: True,
        agx_util_reader=lambda: reader_called.__setitem__(0, reader_called[0] + 1) or 0.0,
    )
    assert rep_int.quiescent is False
    assert reader_called[0] == 0

    # NaN confirmatory reading fails closed without formatting "nan%".
    rep_nan = scan_quiescence(
        processes=[],
        exclude_self=False,
        agx_device_util_pct=18.0,
        agx_confirm_delay_sec=0.0,
        agx_util_reader=lambda: float("nan"),
    )
    assert rep_nan.quiescent is False
    assert "nan%" not in rep_nan.reason.lower()
    assert math.isfinite(rep_nan.agx_util_pct or 0.0)


def test_p2_4_5_7_executor_linux_snapshot_setsid_reuse_getattr_and_mem_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Linux single _snapshot_procfs_pid_tree() call per tick.
    handle = object.__new__(RunningProcessHandle)
    handle._pid = 100
    handle._pgid = 100
    handle._protected = False
    handle._state_lock = threading.Lock()
    handle._detached_pid_pgid = {}
    handle._detached_pid_start = {}
    handle._detached_pgids = set()
    handle._proc_lifetime_max_mib = {}
    handle._max_proc_lifetime_max_mib = 0.0

    snap_calls = [0]
    snap_data = (
        {100: [101], 101: [102]},
        {100: [100], 101: [101], 102: [102]},
        {100: 100, 101: 101, 102: 102},
    )

    def _fake_snap(*_a: Any, **_kw: Any) -> Any:
        snap_calls[0] += 1
        return snap_data

    monkeypatch.setattr(executor_mod.sys, "platform", "linux")
    monkeypatch.setattr(placement_mod.sys, "platform", "linux")
    monkeypatch.setattr(executor_mod, "_snapshot_procfs_pid_tree", _fake_snap)
    monkeypatch.setattr(
        placement_mod,
        "_snapshot_procfs_pid_tree",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected extra procfs walk")),
    )
    monkeypatch.setattr(executor_mod, "read_pid_footprint_sample", lambda p: (p * 10, 10.0, 20.0))
    inst, lmax, maxp = handle._sample_tree_footprint_mib()
    assert snap_calls[0] == 1
    assert inst == pytest.approx(30.0)
    assert lmax == pytest.approx(60.0)
    assert maxp == pytest.approx(20.0)

    # 2. P2-7: Detached setsid PID reuse prunes _detached_pid_pgid, _detached_pid_start, _detached_pgids.
    monkeypatch.setattr(executor_mod.sys, "platform", "darwin")
    h2 = object.__new__(RunningProcessHandle)
    h2._pid = 9000
    h2._pgid = 9000
    h2._protected = False
    h2._state_lock = threading.Lock()
    h2._detached_pid_pgid = {9001: 9001}
    h2._detached_pid_start = {9001: 200}
    h2._detached_pgids = {9001}
    h2._proc_lifetime_max_mib = {}
    h2._max_proc_lifetime_max_mib = 0.0

    monkeypatch.setattr(executor_mod, "list_pgid_pids", lambda pg: [pg] if pg in (9000, 9001) else [])
    monkeypatch.setattr(executor_mod, "list_descendant_tree", lambda _p, _g: ([9000], [9000]))
    monkeypatch.setattr(executor_mod, "_is_pid_live_in_expected_pgid", lambda p, pg: p == pg and p == 9001)
    monkeypatch.setattr(executor_mod.os, "getpgid", lambda p: p)
    monkeypatch.setattr(
        executor_mod,
        "read_pid_footprint_sample",
        lambda p: (100, 50.0, 50.0) if p == 9000 else (9999, 40000.0, 40000.0),
    )
    inst2, lmax2, _maxp2 = h2._sample_tree_footprint_mib()
    assert inst2 == pytest.approx(50.0)
    assert lmax2 == pytest.approx(50.0)
    assert 9001 not in h2._detached_pid_pgid
    assert 9001 not in h2._detached_pid_start
    assert 9001 not in h2._detached_pgids

    # 3. P2-5: getattr(self._spec, "on_before_log_flush", None) tolerates SimpleNamespace stub.
    stub_h = object.__new__(RunningProcessHandle)
    stub_h._spec = SimpleNamespace(
        job_id="stub", watchdog_interval_sec=0.1, stall_timeout_sec=None,
        kill_grace_sec=0.1, gpu_pausable=False, legacy_lock_path=None,
    )
    stub_h._effective_mem_limit_gb = None
    stub_h._started_mono = time.monotonic()
    stub_h._started_at = time.time()
    stub_h._monotonic_fn = None
    stub_h._monotonic = time.monotonic
    stub_h._now = time.time
    stub_h._state_lock = threading.Lock()
    stub_h._policy_lock = threading.Lock()
    stub_h._wake_pipe_lock = threading.Lock()
    stub_h._wake_r = -1
    stub_h._pid = 1
    stub_h._pgid = 1
    stub_h._protected = False
    stub_h._terminating = False
    stub_h._cancel_event = threading.Event()
    stub_h._watchdog_now_event = threading.Event()
    stub_h._done_event = threading.Event()
    stub_h._timeout_deadline = None
    stub_h._paused = False
    stub_h._paused_sec = 0.0
    stub_h._paused_total_sec = 0.0
    stub_h._paused_at_exit = False
    stub_h._paused_count = 0
    stub_h._demoted = False
    stub_h._demoted_count = 0
    stub_h._watchdog_runs = 0
    stub_h._pause_started_mono = None
    stub_h._plan = placement_mod.PlacementPlan()
    stub_h._placement = SimpleNamespace(release_plan=lambda _p: None)
    stub_h._lock_guard = None
    stub_h._log_writer = SimpleNamespace(
        join=lambda timeout=None: None,
        last_output_mono=0.0,
        last_output_at=None,
        last_log_line=None,
        truncated=False,
        bytes_written=0,
    )
    stub_h._proc = SimpleNamespace(pid=1, poll=lambda: 0)
    stub_h._sample_tree_footprint_mib = lambda **_kw: (0.0, 0.0, 0.0)  # type: ignore[method-assign]
    stub_h._has_live_descendants = lambda: False  # type: ignore[method-assign]
    stub_h._stop_caffeinate = lambda: None  # type: ignore[method-assign]
    stub_h._close_wake_pipe = lambda: None  # type: ignore[method-assign]
    stub_h._close_pause_fifo = lambda: None  # type: ignore[method-assign]
    monkeypatch.setattr(executor_mod, "_peek_child_exited", lambda _p: True)
    stub_h._monitor_and_teardown()
    assert stub_h._receipt is not None and stub_h._receipt.state == "succeeded"


def test_p2_5_mem_limit_kill_uses_instantaneous_not_stale_lifetime_max(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Instantaneous 100 MiB <= 1 GiB limit, stale lifetime_max 5000 MiB > limit -> MUST NOT kill.
    monkeypatch.setattr(
        RunningProcessHandle,
        "_sample_tree_footprint_mib",
        lambda self, **_kw: (100.0, 5000.0, 5000.0),
    )
    rec_ok = execute_job(
        ExecutionSpec(
            job_id="mem-ok",
            cmd=[sys.executable, "-c", "import time; time.sleep(0.12)"],
            log_path=str(tmp_path / "ok.log"),
            mem_limit_gb=1.0,
            watchdog_interval_sec=0.02,
        )
    )
    assert rec_ok.state == "succeeded"
    assert rec_ok.peak_pgrp_footprint_mib == pytest.approx(5000.0)

    # Instantaneous 1500 MiB > 1 GiB limit -> MUST kill with mem_limit_exceeded.
    monkeypatch.setattr(
        RunningProcessHandle,
        "_sample_tree_footprint_mib",
        lambda self, **_kw: (1500.0, 1500.0, 1500.0),
    )
    rec_kill = execute_job(
        ExecutionSpec(
            job_id="mem-kill",
            cmd=[sys.executable, "-c", "import time; time.sleep(5.0)"],
            log_path=str(tmp_path / "kill.log"),
            mem_limit_gb=1.0,
            watchdog_interval_sec=0.02,
        )
    )
    assert rec_kill.state == "mem_limit_exceeded"


def test_p2_6_and_nits_evict_all_partial_evict_exc_and_counter_reset(tmp_path: Path) -> None:
    # 1. evict_all with [busy, idle] and wait_if_busy=False collects idle URL and returns all_ok=False.
    probe = _MiniProbe(
        HostBurdenSample(timestamp=time.time(), free_uma_gb=6.0, total_mem_gb=48.0, vm_pressure="normal", thermal_state="nominal")
    )

    class _BatchOnlyEvictor:
        def evict_all(self, urls: list[str], **_kw: Any) -> list[EvictionResult]:
            probe.sample = dataclasses.replace(probe.sample, free_uma_gb=20.0)
            return [
                EvictionResult(url=urls[0], ok=False, state="LOADED", evicted=False, active_requests=1, attempts=1, elapsed_ms=1.0, reason="server_busy"),
                EvictionResult(url=urls[1], ok=True, state="UNLOADED", evicted=True, active_requests=0, attempts=1, elapsed_ms=1.0, reason="unloaded"),
            ]

    agent = WorkerAgent(
        client_eall := _MiniClient(None),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "st_eall",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:81", "http://127.0.0.1:82"),
            auto_scan_weights=False,
        ),
        probe=probe,  # type: ignore[arg-type]
        executor=SimpleNamespace(
            launch=lambda spec, **_kw: SimpleNamespace(
                is_running=False, is_paused=False, is_demoted=False,
                pid=55, pgid=55, paused_sec=0.0, paused_count=0,
                last_output_at=None, last_log_line=None, plan=placement_mod.PlacementPlan(),
                wait=lambda timeout=None: ExecutionReceipt(job_id=spec.job_id, state="succeeded", exit_code=0),
            )
        ),  # type: ignore[arg-type]
        evictor=_BatchOnlyEvictor(),
    )
    ok, evicted = agent._run_eviction(["http://127.0.0.1:81", "http://127.0.0.1:82"], timeout_sec=1.0, wait_if_busy=False)
    assert ok is False
    assert evicted == ["http://127.0.0.1:82"]
    # End-to-end: evict_all returning [busy, idle] refreshes pre_sample (6 -> 20 GiB) and lets GPU job run.
    probe.sample = dataclasses.replace(probe.sample, free_uma_gb=6.0)
    gpu_j = JobRecord(
        job_id="eall-gpu",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=12.0, min_free_mem_gb=4.0),
        state=JobState.RUNNING,
        fencing_token=1,
    )
    agent._run_job(agent_mod._ActiveJob(job=gpu_j, fencing_token=1, lease_until=time.monotonic() + 30.0))
    assert len(client_eall.completions) == 1
    assert JobReceipt.from_dict(client_eall.completions[0]["receipt"]).evicted_servers == ["http://127.0.0.1:82"]

    # 2. 1-arg evictor.evict(url) fallback raising an exception is caught cleanly.
    class _OneArgBoom:
        def evict(self, _url: str) -> EvictionResult:
            raise RuntimeError("boom")

    agent._evictor = _OneArgBoom()
    ok2, evicted2 = agent._run_eviction(["http://127.0.0.1:81"], timeout_sec=1.0, wait_if_busy=False)
    assert ok2 is False
    assert evicted2 == []

    # 3. vm_swapouts_delta / vm_pageouts_delta is None on counter reset (post < pre).
    job = JobRecord(job_id="rst", spec=JobSpec.from_profile(Profile.CPU, ["true"]))
    entry = agent_mod._ActiveJob(job=job, fencing_token=1, lease_until=time.monotonic() + 30.0)
    rec = agent._assemble_receipt(
        entry=entry,
        exec_receipt=ExecutionReceipt(job_id="rst", state="succeeded", exit_code=0),
        state=str(JobState.SUCCEEDED),
        exit_code=0,
        failure_reason=None,
        pre_sample=HostBurdenSample(timestamp=1.0, vm_swapouts=500, vm_pageouts=900),
        post_sample=HostBurdenSample(timestamp=2.0, vm_swapouts=10, vm_pageouts=20),
        pre_contenders=0,
        artifact_names=[],
        pinned_cores=None,
    )
    assert rec.vm_swapouts_delta is None
    assert rec.vm_pageouts_delta is None


def test_p2_8_explicit_wired_limit_clamp_and_language_server_token_matching() -> None:
    big_wired = 30 << 30
    small_limit = 8 << 30
    assert build_placement_env(
        PlacementRequest(mem_limit_gb=8.0), safe_wired_limit_bytes=big_wired
    )[SAFE_WIRED_LIMIT_BYTES_ENV] == str(small_limit)
    assert build_placement_env(
        PlacementRequest(safe_wired_limit_bytes=big_wired, mem_limit_gb=8.0)
    )[SAFE_WIRED_LIMIT_BYTES_ENV] == str(small_limit)
    assert build_child_env(
        PlacementRequest(mem_limit_gb=8.0), base_env={}, safe_wired_limit_bytes=big_wired
    )[SAFE_WIRED_LIMIT_BYTES_ENV] == str(small_limit)
    assert build_child_env(
        base_env={}, safe_wired_limit_bytes=big_wired, mem_limit_gb=8.0
    )[SAFE_WIRED_LIMIT_BYTES_ENV] == str(small_limit)
    # Larger mem_limit_gb never raises the wired limit.
    assert build_child_env(
        base_env={}, safe_wired_limit_bytes=small_limit, mem_limit_gb=32.0
    )[SAFE_WIRED_LIMIT_BYTES_ENV] == str(small_limit)

    # Language server token matching: arg path must NOT match.
    assert classify_contender_process(
        ProcessInfo(1, 0, 1, 50.0, 100.0, None, "python3 train.py --workdir /repo/language-server")
    ) == "compute_worker"
    assert classify_contender_process(
        ProcessInfo(2, 0, 2, 50.0, 100.0, None, "/usr/local/bin/ffmpeg --workdir /repo/language-server")
    ) == "high_cpu_process"
    assert classify_contender_process(
        ProcessInfo(3, 0, 3, 50.0, 100.0, None, "node /opt/lsp/language-server.js --stdio")
    ) == "ide_helper"
    assert classify_contender_process(
        ProcessInfo(4, 0, 4, 50.0, 100.0, None, "python3 -u -m pyright-language-server --stdio")
    ) == "ide_helper"


# ---------------------------------------------------------------------------
# Re-review fixes (P1-1 detached server tree, P1-2 uma_over_cap recheck, P2-1 strict cooldown, nits)
# ---------------------------------------------------------------------------


def test_rereview_p1_1_evictable_server_detached_tree_dedup_unloaded_exited_and_linux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    state_dir = tmp_path / "st_tree"
    probe = _MiniProbe(
        HostBurdenSample(timestamp=time.time(), free_uma_gb=6.0, total_mem_gb=24.0),
        mem_gb=24.0,
    )
    agent = WorkerAgent(
        _MiniClient(None),  # type: ignore[arg-type]
        AgentConfig(state_dir=state_dir, legacy_gpu_lock_path=None, auto_scan_weights=False),
        probe=probe,  # type: ignore[arg-type]
    )

    # 1. Parent PID 1000 (0.08 GiB) + detached setsid child 2000 (14.0 GiB),
    #    plus second server 1001 (0.05 GiB) sharing 2000 -> ~14.13 GiB (no double-count).
    monkeypatch.setattr(
        agent_mod,
        "discover_registered_evict_servers",
        lambda _sd, **_kw: [("http://127.0.0.1:8100", 1000), ("http://127.0.0.1:8101", 1001)],
    )
    pgids = {1000: 1000, 1001: 1001, 2000: 2000}
    monkeypatch.setattr(agent_mod.os, "getpgid", lambda p: pgids[p])
    trees = {1000: ([1000, 2000], [1000, 2000]), 1001: ([1001, 2000], [1001, 2000])}
    monkeypatch.setattr(agent_mod, "list_descendant_tree", lambda p, _pg, **_kw: trees[p])
    fps = {1000: 0.08 * 1024.0, 1001: 0.05 * 1024.0, 2000: 14.0 * 1024.0}
    monkeypatch.setattr(agent_mod, "read_pid_footprint_mib", lambda p: fps.get(p))
    monkeypatch.setattr(agent_mod.sys, "platform", "darwin")

    has_ev, mem_gb = agent._snapshot_evictable_servers()
    assert has_ev is True
    assert mem_gb == pytest.approx(14.13, abs=0.01)

    node = NodeRecord(
        node_id="m4-24",
        caps=agent._caps,
        config=agent._node_config,
        telemetry=NodeTelemetry(free_uma_gb=6.0, has_evictable_servers=has_ev, evictable_server_mem_gb=mem_gb),
    )
    gpu_job = JobRecord(job_id="g12", spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=12.0))
    assert policy.can_node_admit(node, q_gpu, gpu_job, []).admitted is True

    # 2. Unloaded thin parent only (0.08 GiB) does NOT trigger unknown-size bypass (rejected for mem_gb=12).
    monkeypatch.setattr(
        agent_mod,
        "discover_registered_evict_servers",
        lambda _sd, **_kw: [("http://127.0.0.1:8100", 1000)],
    )
    monkeypatch.setattr(agent_mod, "list_descendant_tree", lambda _p, _pg, **_kw: ([], []))  # parent omitted -> still summed
    has_unloaded, mem_unloaded = agent._snapshot_evictable_servers()
    assert has_unloaded is True
    assert mem_unloaded == pytest.approx(0.08, abs=0.005)
    node_unloaded = NodeRecord(
        node_id="m4-24",
        caps=agent._caps,
        config=agent._node_config,
        telemetry=NodeTelemetry(free_uma_gb=6.0, has_evictable_servers=has_unloaded, evictable_server_mem_gb=mem_unloaded),
    )
    assert policy.can_node_admit(node_unloaded, q_gpu, gpu_job, []).admitted is False

    # 3. All registered servers exited between discovery and probe -> (False, 0.0).
    monkeypatch.setattr(agent_mod, "read_pid_footprint_mib", lambda _p: None)
    assert agent._snapshot_evictable_servers() == (False, 0.0)
    monkeypatch.setattr(agent_mod.os, "getpgid", lambda _p: (_ for _ in ()).throw(ProcessLookupError()))
    assert agent._snapshot_evictable_servers() == (False, 0.0)

    # 4. Linux reuses a single _snapshot_procfs_pid_tree() walk across multiple registered servers.
    snap_calls = [0]
    snap = (
        {1000: [2000], 1001: [2001]},
        {1000: [1000], 1001: [1001], 2000: [2000], 2001: [2001]},
        {1000: 1000, 1001: 1001, 2000: 2000, 2001: 2001},
    )
    monkeypatch.setattr(agent_mod.sys, "platform", "linux")
    monkeypatch.setattr(placement_mod.sys, "platform", "linux")
    monkeypatch.setattr(agent_mod, "list_descendant_tree", placement_mod.list_descendant_tree)
    monkeypatch.setattr(agent_mod, "_ORIG_LIST_DESCENDANT_TREE", placement_mod.list_descendant_tree)
    monkeypatch.setattr(agent_mod, "_snapshot_procfs_pid_tree", lambda: snap_calls.__setitem__(0, snap_calls[0] + 1) or snap)
    monkeypatch.setattr(
        placement_mod,
        "_snapshot_procfs_pid_tree",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected extra procfs walk")),
    )
    monkeypatch.setattr(agent_mod.os, "getpgid", lambda p: p)
    monkeypatch.setattr(
        agent_mod,
        "discover_registered_evict_servers",
        lambda _sd, **_kw: [("http://127.0.0.1:8100", 1000), ("http://127.0.0.1:8101", 1001)],
    )
    monkeypatch.setattr(agent_mod, "read_pid_footprint_mib", lambda p: 1024.0 if p in (2000, 2001) else 64.0)
    assert agent._snapshot_evictable_servers() == (True, pytest.approx(2.125, abs=0.002))
    assert snap_calls[0] == 1


def test_rereview_p1_2_uma_over_cap_step3_releases_with_cooldown(tmp_path: Path) -> None:
    def _run_case(mode: str) -> tuple[list[str], _MiniClient, WorkerAgent]:
        # 48 GiB host, free=6.0 (87.5% > 78%), Profile.BENCH 5.5/5.5 (mem_gb <= free_uma).
        probe = _MiniProbe(
            HostBurdenSample(
                timestamp=time.time(),
                free_uma_gb=6.0,
                total_mem_gb=48.0,
                swap_used_mib=0.0,
                swap_delta_10s_mib=0.0,
                vm_pressure="normal",
                thermal_state="nominal",
                agx_device_util_pct=0.0,
                cpu_util_pct=5.0,
            ),
            mem_gb=48.0,
        )
        launched: list[str] = []

        class _Evictor:
            def evict(self, url: str, **_kw: Any) -> EvictionResult:
                if mode == "busy":
                    return EvictionResult(url=url, ok=False, state="LOADED", evicted=False, active_requests=1, attempts=1, elapsed_ms=1.0, reason="server_busy")
                if mode == "stopped":
                    return EvictionResult(url=url, ok=True, state="UNREACHABLE", evicted=False, active_requests=0, attempts=1, elapsed_ms=1.0, reason="server_not_running")
                if mode == "partial":
                    probe.sample = dataclasses.replace(probe.sample, free_uma_gb=8.0)  # 40/48 = 83.3% > 78%
                    return EvictionResult(url=url, ok=True, state="UNLOADED", evicted=True, active_requests=0, attempts=1, elapsed_ms=1.0, reason="unloaded")
                # "freed": 6 -> 16 GiB (32/48 = 66.7% <= 78%)
                probe.sample = dataclasses.replace(probe.sample, free_uma_gb=16.0)
                return EvictionResult(url=url, ok=True, state="UNLOADED", evicted=True, active_requests=0, attempts=1, elapsed_ms=1.0, reason="unloaded")

        class _Exec:
            def launch(self, spec: ExecutionSpec, **_kw: Any) -> Any:
                launched.append(spec.job_id)
                return SimpleNamespace(
                    is_running=False, is_paused=False, is_demoted=False,
                    pid=77, pgid=77, paused_sec=0.0, paused_count=0,
                    last_output_at=None, last_log_line=None, plan=placement_mod.PlacementPlan(),
                    wait=lambda timeout=None: ExecutionReceipt(job_id=spec.job_id, state="succeeded", exit_code=0),
                )

        client = _MiniClient(None)
        agent = WorkerAgent(
            client,  # type: ignore[arg-type]
            AgentConfig(
                state_dir=tmp_path / f"st_{mode}",
                legacy_gpu_lock_path=None,
                evict_server_urls=("http://127.0.0.1:8200",),
                strict_quiesce_wait_sec=0.05,
                auto_scan_weights=False,
            ),
            probe=probe,  # type: ignore[arg-type]
            executor=_Exec(),  # type: ignore[arg-type]
            evictor=_Evictor(),
        )
        job = JobRecord(
            job_id=f"bench-{mode}",
            spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"]),
            state=JobState.RUNNING,
            fencing_token=1,
        )
        agent._run_job(agent_mod._ActiveJob(job=job, fencing_token=1, lease_until=time.monotonic() + 30.0))
        return launched, client, agent

    for bad_mode in ("busy", "stopped", "partial"):
        launched, cl, ag = _run_case(bad_mode)
        assert launched == [], f"mode={bad_mode} should not launch onto over-cap host"
        assert cl.releases and cl.releases[-1][3] == "uma_over_cap"
        assert ag._evict_busy_until > time.monotonic()
        assert cl.heartbeats[-1].burden_state == BurdenState.PRESSURED
        assert cl.heartbeats[-1].has_evictable_servers is False
        assert cl.heartbeats[-1].evictable_server_mem_gb == 0.0

    launched_ok, cl_ok, _ag_ok = _run_case("freed")
    assert launched_ok == ["bench-freed"]
    assert len(cl_ok.completions) == 1 and cl_ok.releases == []


def test_rereview_p2_1_strict_stopped_static_cooldown_and_nits(tmp_path: Path) -> None:
    def _make_strict_agent(tag: str, job: JobRecord) -> tuple[WorkerAgent, _MiniClient]:
        probe = _MiniProbe(
            HostBurdenSample(
                timestamp=time.time(),
                free_uma_gb=4.0,
                total_mem_gb=24.0,
                swap_used_mib=0.0,
                swap_delta_10s_mib=0.0,
                vm_pressure="normal",
                thermal_state="nominal",
                agx_device_util_pct=0.0,
            ),
            mem_gb=24.0,
        )

        class _StoppedEvictor:
            def evict(self, url: str, **_kw: Any) -> EvictionResult:
                return EvictionResult(url=url, ok=True, state="UNREACHABLE", evicted=False, active_requests=0, attempts=1, elapsed_ms=1.0, reason="server_not_running")

        client = _MiniClient(None)
        client.get_job = lambda _jid: job  # type: ignore[attr-defined]
        agent = WorkerAgent(
            client,  # type: ignore[arg-type]
            AgentConfig(
                node_id="s-node",
                state_dir=tmp_path / f"st_{tag}",
                legacy_gpu_lock_path=None,
                evict_server_urls=("http://127.0.0.1:8300",),
                strict_quiesce_wait_sec=0.05,
                auto_scan_weights=False,
            ),
            probe=probe,  # type: ignore[arg-type]
            evictor=_StoppedEvictor(),
        )
        return agent, client

    strict_job = JobRecord(
        job_id="strict-low",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"], quiesce="strict", mem_gb=12.0, min_free_mem_gb=4.0),
        state=JobState.RUNNING,
        fencing_token=1,
    )
    # 1. Direct strict precheck failure on low UMA after evict_ok=True sets cooldown.
    ag1, cl1 = _make_strict_agent("direct", strict_job)
    ag1._run_job(agent_mod._ActiveJob(job=strict_job, fencing_token=1, lease_until=time.monotonic() + 30.0))
    assert ag1._evict_busy_until > time.monotonic()
    assert cl1.heartbeats and cl1.heartbeats[-1].has_evictable_servers is False

    # 2. Strict reservation failure on low UMA after evict_ok=True sets cooldown.
    ag2, cl2 = _make_strict_agent("reserve", strict_job)
    ag2._execute_strict_reservation(strict_job.job_id)
    assert ag2._evict_busy_until > time.monotonic()
    assert cl2.heartbeats and cl2.heartbeats[-1].has_evictable_servers is False

    # 3. uma_over_cap + low_free_swap stays blocked even with evictable servers.
    policy = BoPFAgedSJFPolicy()
    node = NodeRecord(
        node_id="swap-low",
        caps=NodeCapabilities(cpu_cores=14, perf_cores=10, gpu_cores=20, mem_gb=24.0),
        config=NodeConfig(max_uma_fraction=0.78, min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=4.0,
            swap_total_mib=4096.0,
            swap_free_mib=256.0,
            has_evictable_servers=True,
            evictable_server_mem_gb=16.0,
        ),
    )
    gpu_j = JobRecord(job_id="g", spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=8.0))
    dec = policy.can_node_admit(node, QueueConfig(name="gpu", max_concurrent=1), gpu_j, [])
    assert dec.admitted is False
    assert "low_free_swap" in dec.reason

    # 4. vm_statistics64 short vm_cnt slices raw bytes so trailing bytes are ignored.
    class _ShortVmLib:
        def mach_host_self(self) -> int:
            return 1

        def mach_task_self(self) -> int:
            return 2

        def mach_port_deallocate(self, _t: int, _h: int) -> int:
            return 0

        def host_page_size(self, _h: int, out_ptr: Any) -> int:
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_size_t)).contents.value = 16384
            return 0

        def host_statistics64(self, _h: int, _flav: int, buf: Any, cnt_ptr: Any) -> int:
            raw = (ctypes.c_ubyte * 416).from_buffer(buf)
            # Write non-zero paging bytes at offsets 40 and 120, then report only 10 uint32s (40 bytes).
            struct.pack_into("<Q", raw, 40, 999)
            struct.pack_into("<Q", raw, 120, 888)
            ctypes.cast(cnt_ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value = 10
            return 0

    dp = object.__new__(DarwinTelemetryProbe)
    dp._libsystem = _ShortVmLib()
    assert dp._read_vm_stat64_metrics("normal") == (0.0, None, None)

    # 5. Initial +inf AGX util fails closed; NaN and -inf do not; negative resident_footprint_gb clamps to 0.0.
    assert scan_quiescence(processes=[], exclude_self=False, agx_device_util_pct=float("inf")).quiescent is False
    assert scan_quiescence(processes=[], exclude_self=False, agx_device_util_pct=float("nan")).quiescent is True
    assert scan_quiescence(processes=[], exclude_self=False, agx_device_util_pct=float("-inf")).quiescent is True
    assert NodeTelemetry.from_dict({"resident_footprint_gb": -3.5}).resident_footprint_gb == 0.0


