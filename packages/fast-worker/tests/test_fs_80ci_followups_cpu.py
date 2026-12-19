"""Pure-CPU unit tests for ``fs-80ci`` follow-up fixes (FW-10 & peer-review items).

Covers:
1. FW-10: ``--gpu-pausable`` UMA cap guard on tight 8/16/24 GiB hosts (and conservative
   ``job.mem_gb`` fallback when ``paused_gpu_uma_mib`` is unknown/zero) in
   ``scheduler.py`` and ``agent.py``.
2. ``telemetry.py`` ``parse_vm_stat64_bytes`` conservative ``credit_p`` (zero credit
   when ``compressor_p == 0``, under non-normal pressure, and excluding ``purgeable``
   from ``internal`` to avoid double-counting volatile pages).
3. ``quiescence.py`` ``duetexpertd`` and ``spindump`` classification under
   ``os_indexing_or_backup`` at ``>= 5.0%`` CPU.
4. ``agent.py`` + ``executor.py`` thread-safe detached PID/PGID exclusion in
   ``_snapshot_managed_state`` and ``scan_quiescence``.
5. ``agent.py`` direct strict-job sync-before-quiesce ordering (evict -> materialize ->
   ``_wait_for_strict_quiescence``) with cleanup on quiesce failure and fail-fast on
   sync error.
6. ``cli.py`` ``_check_code_fingerprint_warning`` wording (``different``, not ``older``).
"""

from __future__ import annotations

import os
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fast_worker.agent import AgentConfig, WorkerAgent, _ActiveJob
from fast_worker.cli import _check_code_fingerprint_warning
from fast_worker.eviction import EvictionResult
from fast_worker.executor import ExecutionSpec, JobExecutor, RunningProcessHandle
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
)
from fast_worker.protocol import ClusterStatus
from fast_worker.placement import HostPlacementCaps, NoopPlacement
from fast_worker.quiescence import (
    CONTENDER_CATEGORIES,
    classify_contender_process,
    format_contender_summary,
    scan_quiescence,
)
from fast_worker.scheduler import (
    BoPFAgedSJFPolicy,
    _paused_gpu_residual_gb,
    find_gpu_pause_preemption_candidates,
)
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile, ProcessInfo, parse_vm_stat64_bytes


def _node(
    *,
    node_id: str = "mac-tight",
    mem_gb: float = 16.0,
    max_uma_fraction: float = 0.78,
    free_uma_gb: float | None = 12.0,
    burden_state: BurdenState = BurdenState.IDLE,
) -> NodeRecord:
    return NodeRecord(
        node_id=node_id,
        caps=NodeCapabilities(
            os="darwin",
            arch="arm64",
            chip_family="M4",
            mem_gb=mem_gb,
            cpu_cores=10,
            perf_cores=6,
            eff_cores=4,
            gpu_cores=10,
            ane_cores=16,
        ),
        config=NodeConfig(max_uma_fraction=max_uma_fraction),
        telemetry=NodeTelemetry(
            burden_state=burden_state,
            free_uma_gb=free_uma_gb,
            idle_cpu_cores=8.0,
            sampled_at=100.0,
        ),
    )


def _gpu_job(
    job_id: str,
    *,
    mem_gb: float = 6.0,
    min_free_mem_gb: float = 2.0,
    priority: int = 0,
    gpu_pausable: bool = False,
    state: JobState = JobState.QUEUED,
    node_id: str | None = None,
    paused: bool = False,
    paused_gpu_uma_mib: float = 0.0,
    quiesce: QuiesceMode = QuiesceMode.SOFT,
    profile: Profile = Profile.GPU,
) -> JobRecord:
    return JobRecord(
        job_id=job_id,
        spec=JobSpec.from_profile(
            profile,
            ["python", f"{job_id}.py"],
            mem_gb=mem_gb,
            min_free_mem_gb=min_free_mem_gb,
            priority=priority,
            gpu_pausable=gpu_pausable,
            quiesce=quiesce,
            est_sec=600.0 if state == JobState.RUNNING else 30.0,
        ),
        state=state,
        node_id=node_id,
        started_at=100.0 if state == JobState.RUNNING else None,
        paused=paused,
        paused_gpu_uma_mib=paused_gpu_uma_mib,
    )


def _pack_vm_stat64(
    *,
    page_size: int = 16384,
    free_gib: int = 0,
    purgeable_gib: int = 0,
    speculative_gib: int = 0,
    compressor_gib: int = 0,
    external_gib: int = 0,
    internal_gib: int = 0,
    compressed_gib: int = 0,
) -> bytes:
    ppg = (1 << 30) // page_size
    buf = bytearray(416)
    struct.pack_into("<I", buf, 0, free_gib * ppg)
    struct.pack_into("<I", buf, 88, purgeable_gib * ppg)
    struct.pack_into("<I", buf, 92, speculative_gib * ppg)
    struct.pack_into("<I", buf, 128, compressor_gib * ppg)
    struct.pack_into("<I", buf, 136, external_gib * ppg)
    struct.pack_into("<I", buf, 140, internal_gib * ppg)
    struct.pack_into("<Q", buf, 144, compressed_gib * ppg)
    return bytes(buf)


# ---------------------------------------------------------------------------
# 1. FW-10: --gpu-pausable tight-RAM guard & unknown-residual fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host_gb", "running_gb", "waiter_gb", "expect_pause"),
    [
        # 8 GiB -> cap 6.24 GiB
        (8.0, 4.0, 4.0, False),
        (8.0, 3.0, 3.0, True),
        # 16 GiB -> cap 12.48 GiB
        (16.0, 8.0, 6.0, False),
        (16.0, 6.0, 6.0, True),
        # 24 GiB -> cap 18.72 GiB
        (24.0, 12.0, 8.0, False),
        (24.0, 10.0, 8.0, True),
    ],
)
def test_fw10_find_gpu_pause_candidates_guards_tight_uma_hosts(
    host_gb: float,
    running_gb: float,
    waiter_gb: float,
    expect_pause: bool,
) -> None:
    node = _node(node_id="tight", mem_gb=host_gb, max_uma_fraction=0.78)
    running = _gpu_job(
        "run-p",
        mem_gb=running_gb,
        priority=0,
        gpu_pausable=True,
        state=JobState.RUNNING,
        node_id="tight",
    )
    waiter = _gpu_job("wait-u", mem_gb=waiter_gb, priority=-10)
    cands = find_gpu_pause_preemption_candidates([running], [waiter], node_id="tight", node=node)
    assert ([c.job_id for c in cands] == ["run-p"]) is expect_pause


def test_fw10_paused_gpu_residual_unknown_falls_back_to_mem_gb() -> None:
    policy = BoPFAgedSJFPolicy()
    gpu_q = QueueConfig(name="gpu", max_concurrent=1)
    node = _node(node_id="m4-16", mem_gb=16.0, max_uma_fraction=0.78, free_uma_gb=12.0)  # cap 12.48

    # Unknown residual (paused_gpu_uma_mib=0.0) conservatively falls back to paused.mem_gb (8.0).
    paused_unknown = _gpu_job(
        "p-unk",
        mem_gb=8.0,
        gpu_pausable=True,
        state=JobState.RUNNING,
        node_id="m4-16",
        paused=True,
        paused_gpu_uma_mib=0.0,
    )
    assert _paused_gpu_residual_gb(paused_unknown) == 8.0
    incoming_6g = _gpu_job("inc-6g", mem_gb=6.0, priority=-5)
    dec_reject = policy.can_node_admit(node, gpu_q, incoming_6g, [paused_unknown], now=120.0)
    assert dec_reject.admitted is False
    assert dec_reject.reason.startswith("paused_gpu_uma_risk(paused=8.0+incoming=6.0>")

    # Strict job also fails closed when paused residual is unknown (8.0) and free_uma - 8.0 < 4.0.
    strict_4g = _gpu_job(
        "strict-4g",
        profile=Profile.BENCH,
        mem_gb=4.0,
        min_free_mem_gb=4.0,
        quiesce=QuiesceMode.STRICT,
    )
    tight_free = _node(node_id="m4-16", mem_gb=16.0, free_uma_gb=10.0)
    dec_strict = policy.can_node_admit(tight_free, gpu_q, strict_4g, [paused_unknown], now=120.0)
    assert dec_strict.admitted is False
    assert dec_strict.reason.startswith("paused_gpu_uma_risk(10.0-8.0<4.0)")

    # Measured positive residual (2.0 GiB) is honored: 2.0 + 6.0 = 8.0 <= 12.48 -> admitted.
    paused_measured = _gpu_job(
        "p-meas",
        mem_gb=8.0,
        gpu_pausable=True,
        state=JobState.RUNNING,
        node_id="m4-16",
        paused=True,
        paused_gpu_uma_mib=2048.0,
    )
    dec_ok = policy.can_node_admit(node, gpu_q, incoming_6g, [paused_measured], now=120.0)
    assert dec_ok.admitted is True, f"Expected admission with 2 GiB measured residual, got {dec_ok}"

    # _make_drained_node_snapshot preserves conservative fallback for unknown residual.
    drained, paused_list = policy._make_drained_node_snapshot(node, [paused_unknown])  # noqa: SLF001
    assert len(paused_list) == 1
    assert drained.telemetry.active_mem_gb == pytest.approx(8.0)


def test_fw10_agent_sync_gpu_pause_preemption_respects_uma_cap_and_context(tmp_path: Path) -> None:
    class _StubHandle:
        def __init__(self, job_id: str, pid: int, *, paused: bool = False, uma_mib: float = 0.0) -> None:
            self.job_id = job_id
            self.pid = pid
            self.pgid = pid
            self.is_running = True
            self.is_paused = paused
            self.is_demoted = False
            self.paused_gpu_uma_mib = uma_mib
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

    hw = HostHardwareProfile(
        os="darwin",
        arch="arm64",
        hostname="tight-host.local",
        node_id="tight-16",
        brand="Apple M4",
        chip_family="M4",
        hw_model="TestMac",
        mem_gb=16.0,
        cpu_cores=10,
        perf_cores=6,
        eff_cores=4,
        has_eff_cores=True,
        gpu_cores=10,
        has_nax=False,
        ane_cores=16,
        os_version="15.0",
        has_weights=[],
    )
    probe = SimpleNamespace(
        probe_hardware=lambda: hw,
        sample_burden=lambda: HostBurdenSample(timestamp=time.time(), free_uma_gb=10.0, total_mem_gb=16.0),
        list_processes=lambda: [],
    )
    waiter_big = _gpu_job("q-big", mem_gb=6.0, priority=-10)
    queued: list[JobRecord] = [waiter_big]
    client = SimpleNamespace(
        list_jobs=lambda **_kw: list(queued),
        list_queues=lambda: [QueueConfig(name="gpu", paused=False)],
        heartbeat_job=lambda *_a, **_kw: SimpleNamespace(abort=False, cancel_requested=False),
    )
    agent = WorkerAgent(
        client,  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "agent",
            node_id="tight-16",
            legacy_gpu_lock_path=None,
            enable_kernel_events=False,
        ),
        probe=probe,  # type: ignore[arg-type]
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    # 1. Step A: running 6 GiB + active CPU 2 GiB + waiter 6 GiB = 14.0 > 12.48 -> must NOT pause.
    #    Even though handle reports stale paused_gpu_uma_mib=64.0, unpaused jobs use mem_gb=6.0.
    run_gpu = _gpu_job("g1", mem_gb=6.0, gpu_pausable=True, state=JobState.RUNNING, node_id="tight-16")
    h_gpu = _StubHandle("g1", 61001, paused=False, uma_mib=64.0)
    e_gpu = _ActiveJob(job=run_gpu, fencing_token=1, handle=h_gpu, phase="running")  # type: ignore[arg-type]
    run_cpu = JobRecord(
        job_id="c1",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "c.py"], mem_gb=2.0),
        state=JobState.RUNNING,
        node_id="tight-16",
    )
    h_cpu = _StubHandle("c1", 61002, paused=False)
    e_cpu = _ActiveJob(job=run_cpu, fencing_token=1, handle=h_cpu, phase="running")  # type: ignore[arg-type]
    agent._active_jobs = {"g1": e_gpu, "c1": e_cpu}  # noqa: SLF001

    agent._sync_gpu_pause_preemption()  # noqa: SLF001
    assert h_gpu.pause_calls == 0

    # 2. Removing CPU job leaves 6.0 + 6.0 = 12.0 <= 12.48 -> pauses cleanly.
    del agent._active_jobs["c1"]  # noqa: SLF001
    agent._sync_gpu_pause_preemption()  # noqa: SLF001
    assert h_gpu.pause_calls == 1
    assert h_gpu.is_paused is True

    # 3. Step B: if measured residual after pause is 8 GiB (8 + 6 = 14 > 12.48), auto-resume g1
    #    and apply cooldown so Step A does not immediately re-pause g1 for the same waiter.
    h_gpu.paused_gpu_uma_mib = 8192.0
    agent._sync_gpu_pause_preemption()  # noqa: SLF001
    assert h_gpu.resume_calls == 1
    assert h_gpu.is_paused is False
    assert e_gpu.preempt_backoff_strikes == 1
    agent._sync_gpu_pause_preemption()  # noqa: SLF001
    assert h_gpu.pause_calls == 1

    # 4. _snapshot_managed_state falls back to job.mem_gb when paused_gpu_uma_mib == 0.0.
    h_gpu.is_paused = True
    h_gpu.paused_gpu_uma_mib = 0.0
    snap = agent._snapshot_managed_state()  # noqa: SLF001
    assert snap["active_mem_gb"] == pytest.approx(6.0)

    # 5. Already-paused GPU job (unknown residual 6 GiB) blocks pausing a second 4 GiB job
    #    for a 4 GiB waiter on 16 GiB (6+4+4=14 > 12.48); strict waiter ignores active CPU
    #    (which strict reservation drains).
    n16 = _node(node_id="n16", mem_gb=16.0, max_uma_fraction=0.78)
    paused_other = _gpu_job("p0", mem_gb=6.0, gpu_pausable=True, state=JobState.RUNNING, node_id="n16", paused=True, paused_gpu_uma_mib=0.0)
    run_4g = _gpu_job("r4", mem_gb=4.0, gpu_pausable=True, state=JobState.RUNNING, node_id="n16")
    wait_4g = _gpu_job("w4", mem_gb=4.0, priority=-10)
    assert find_gpu_pause_preemption_candidates([paused_other, run_4g], [wait_4g], node_id="n16", node=n16) == []

    cpu_4g = JobRecord(job_id="cpu4", spec=JobSpec.from_profile(Profile.CPU, ["python", "c.py"], mem_gb=4.0), state=JobState.RUNNING, node_id="n16")
    strict_wait_6g = _gpu_job("ws6", profile=Profile.BENCH, mem_gb=6.0, min_free_mem_gb=6.0, quiesce=QuiesceMode.STRICT, priority=-10)
    run_6g = _gpu_job("r6", mem_gb=6.0, gpu_pausable=True, state=JobState.RUNNING, node_id="n16")
    assert [c.job_id for c in find_gpu_pause_preemption_candidates([run_6g, cpu_4g], [strict_wait_6g], node_id="n16", node=n16)] == ["r6"]


# ---------------------------------------------------------------------------
# 2. telemetry.py: conservative credit_p
# ---------------------------------------------------------------------------


def test_parse_vm_stat64_credit_p_conservative_guards() -> None:
    ps = 16384
    # No compressor occupancy (compressor=0) -> zero compression credit (do not invent 2:1).
    raw_empty_comp = _pack_vm_stat64(
        page_size=ps, free_gib=2, external_gib=1, purgeable_gib=0, internal_gib=8, compressor_gib=0, compressed_gib=0
    )
    assert parse_vm_stat64_bytes(raw_empty_comp, ps, pressure_level="normal") == 3.0

    # Purgeable is a subset of internal in XNU and already counted 100% in reclaimable.
    # If all 4 GiB internal are purgeable, credit_p must be 0 (not 6.0 GiB out of 4.0 GiB!).
    raw_all_purgeable = _pack_vm_stat64(
        page_size=ps, free_gib=0, external_gib=0, purgeable_gib=4, internal_gib=4, compressor_gib=2, compressed_gib=6
    )
    assert parse_vm_stat64_bytes(raw_all_purgeable, ps, pressure_level="normal") == 4.0

    # Non-purgeable internal=4, purgeable=2 (internal=6) -> reclaimable=5, credit=4//2=2 -> 7.0.
    raw_mixed = _pack_vm_stat64(
        page_size=ps, free_gib=3, speculative_gib=1, external_gib=1, purgeable_gib=2, internal_gib=6, compressor_gib=2, compressed_gib=6
    )
    assert parse_vm_stat64_bytes(raw_mixed, ps, pressure_level="normal") == 7.0
    assert parse_vm_stat64_bytes(raw_mixed, ps, pressure_level=" NORMAL ") == 7.0

    # Warning, warn, critical, and unknown pressure all disable compression credit -> 5.0.
    for lvl in ("warning", "warn", "critical", "unknown", ""):
        assert parse_vm_stat64_bytes(raw_mixed, ps, pressure_level=lvl) == 5.0

    # Intermediate ratio (compressed=3, compressor=2 -> 1/3 savings on 6 GiB non-purgeable -> 2 GiB).
    raw_mid = _pack_vm_stat64(
        page_size=ps, free_gib=2, purgeable_gib=0, internal_gib=6, compressor_gib=2, compressed_gib=3
    )
    assert parse_vm_stat64_bytes(raw_mid, ps, pressure_level="normal") == 4.0

    # No savings (compressed <= compressor) -> 0 credit.
    raw_flat = _pack_vm_stat64(
        page_size=ps, free_gib=2, purgeable_gib=0, internal_gib=6, compressor_gib=2, compressed_gib=2
    )
    assert parse_vm_stat64_bytes(raw_flat, ps, pressure_level="normal") == 2.0


# ---------------------------------------------------------------------------
# 3. quiescence.py: duetexpertd & spindump
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cmd", "cpu", "expected"),
    [
        ("/usr/libexec/duetexpertd", 4.9, None),
        ("/usr/libexec/duetexpertd", 5.0, "os_indexing_or_backup"),
        ("/usr/libexec/duetexpertd", 22.0, "os_indexing_or_backup"),
        ("/usr/sbin/spindump", 4.9, None),
        ("/usr/sbin/spindump", 5.0, "os_indexing_or_backup"),
        ("/usr/sbin/spindump -notarget 5", 35.0, "os_indexing_or_backup"),
        # Argument token containing daemon name must not hijack classification.
        ("/usr/bin/python3 bench.py --note duetexpertd", 12.0, "compute_worker"),
    ],
)
def test_quiescence_classifies_duetexpertd_and_spindump(
    cmd: str, cpu: float, expected: str | None
) -> None:
    proc = ProcessInfo(pid=7001, ppid=1, pgid=7001, cpu_pct=cpu, rss_mib=64.0, phys_footprint_mib=None, command=cmd)
    cat = classify_contender_process(proc)
    assert cat == expected
    if cat is not None:
        assert cat in CONTENDER_CATEGORIES

    rep = scan_quiescence(
        processes=[
            ProcessInfo(pid=7002, ppid=1, pgid=7002, cpu_pct=12.0, rss_mib=50.0, phys_footprint_mib=None, command="/usr/libexec/duetexpertd"),
            ProcessInfo(pid=7003, ppid=1, pgid=7003, cpu_pct=18.0, rss_mib=80.0, phys_footprint_mib=None, command="/usr/sbin/spindump"),
        ],
        exclude_self=False,
        agx_device_util_pct=0.0,
        external_flock_held=False,
    )
    assert rep.quiescent is False
    summary = format_contender_summary(rep.contenders) or ""
    assert "os_indexing_or_backup:duetexpertd(pid=7002,12%)" in summary
    assert "os_indexing_or_backup:spindump(pid=7003,18%)" in summary


# ---------------------------------------------------------------------------
# 4. agent.py + executor.py: detached PID/PGID exclusion
# ---------------------------------------------------------------------------


def test_agent_excludes_detached_descendant_pids_and_pgids(tmp_path: Path) -> None:
    self_pgid = os.getpgrp()
    det_pid = self_pgid + 123456
    det_pgid = self_pgid + 123457
    det_sibling_pid = self_pgid + 123458

    class _DetachedHandle:
        job_id = "j-det"
        pid = 51000
        pgid = 51000
        is_running = True
        is_paused = False
        paused_gpu_uma_mib = 0.0

        def snapshot_detached_ids(self) -> tuple[set[int], set[int]]:
            # Include invalid sentinel IDs (0, 1, -1, self_pgid) to confirm filtering.
            return {det_pid, 0, 1, -5}, {det_pgid, 1, self_pgid}

    hw = HostHardwareProfile(
        os="linux",
        arch="x86_64",
        hostname="h.local",
        node_id="n-det",
        brand="CPU",
        chip_family=None,
        hw_model=None,
        mem_gb=16.0,
        cpu_cores=4,
        perf_cores=4,
        eff_cores=0,
        has_eff_cores=False,
        gpu_cores=0,
        has_nax=False,
        ane_cores=0,
        os_version="6.0",
        has_weights=[],
    )
    agent = WorkerAgent(
        SimpleNamespace(),  # type: ignore[arg-type]
        AgentConfig(state_dir=tmp_path / "det", node_id="n-det", legacy_gpu_lock_path=None, enable_kernel_events=False),
        probe=SimpleNamespace(probe_hardware=lambda: hw),  # type: ignore[arg-type]
        executor=JobExecutor(placement_backend=NoopPlacement()),
    )
    job = JobRecord(job_id="j-det", spec=JobSpec.from_profile(Profile.CPU, ["python", "a.py"]), state=JobState.RUNNING)
    agent._active_jobs["j-det"] = _ActiveJob(job=job, fencing_token=1, handle=_DetachedHandle(), phase="running")  # type: ignore[arg-type]

    snap = agent._snapshot_managed_state()  # noqa: SLF001
    assert det_pid in snap["managed_pids"]
    assert det_pgid in snap["managed_pgids"]
    assert 0 not in snap["managed_pids"] and 1 not in snap["managed_pids"] and -5 not in snap["managed_pids"]
    assert 1 not in snap["managed_pgids"] and self_pgid not in snap["managed_pgids"]

    # Reparented detached child (ppid=1) and member of its detached PGID are ignored by scan_quiescence,
    # while an unrelated external worker is still flagged.
    ext_pid = self_pgid + 222222
    rep = scan_quiescence(
        processes=[
            ProcessInfo(pid=det_pid, ppid=1, pgid=det_pgid, cpu_pct=95.0, rss_mib=200.0, phys_footprint_mib=None, command="python3 worker.py"),
            ProcessInfo(pid=det_sibling_pid, ppid=1, pgid=det_pgid, cpu_pct=85.0, rss_mib=200.0, phys_footprint_mib=None, command="python3 sub.py"),
            ProcessInfo(pid=ext_pid, ppid=1, pgid=ext_pid, cpu_pct=90.0, rss_mib=200.0, phys_footprint_mib=None, command="python3 rogue.py"),
        ],
        managed_pids=snap["managed_pids"],
        managed_pgids=snap["managed_pgids"],
        exclude_self=False,
        agx_device_util_pct=0.0,
        external_flock_held=False,
    )
    assert [c.pid for c in rep.contenders] == [ext_pid]

    # Real RunningProcessHandle.snapshot_detached_ids returns a defensive copy and empties on exit.
    executor = JobExecutor(placement_backend=NoopPlacement())
    handle = executor.launch(
        ExecutionSpec(
            job_id="j-real-det",
            cmd=[sys.executable, "-c", "import time; time.sleep(0.3)"],
            log_path=tmp_path / "real_det.log",
            cwd=str(tmp_path),
        )
    )
    assert isinstance(handle, RunningProcessHandle)
    try:
        with handle._state_lock:  # noqa: SLF001
            handle._detached_pid_pgid[987654] = 987654  # noqa: SLF001
            handle._detached_pgids.add(987654)  # noqa: SLF001
        pids_copy, pgids_copy = handle.snapshot_detached_ids()
        assert 987654 in pids_copy and 987654 in pgids_copy
        pids_copy.add(111111)
        assert 111111 not in handle.snapshot_detached_ids()[0]
    finally:
        handle.cancel()
        handle.wait(timeout=5.0)
    assert handle.snapshot_detached_ids() == (set(), set())


# ---------------------------------------------------------------------------
# 5. agent.py: sync-before-quiesce ordering on direct strict claims
# ---------------------------------------------------------------------------


def test_agent_direct_strict_materializes_after_evict_and_before_quiesce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    cleaned: list[Path] = []
    releases: list[tuple[str, str]] = []
    completions: list[dict[str, Any]] = []

    hw = HostHardwareProfile(
        os="linux",
        arch="x86_64",
        hostname="strict.local",
        node_id="n-strict",
        brand="CPU",
        chip_family=None,
        hw_model=None,
        mem_gb=32.0,
        cpu_cores=4,
        perf_cores=4,
        eff_cores=0,
        has_eff_cores=False,
        gpu_cores=10,
        has_nax=False,
        ane_cores=0,
        os_version="6.0",
        has_weights=[],
    )
    probe = SimpleNamespace(
        probe_hardware=lambda: hw,
        sample_burden=lambda: HostBurdenSample(timestamp=time.time(), free_uma_gb=24.0, total_mem_gb=32.0, agx_device_util_pct=0.0),
        list_processes=lambda: [],
    )
    strict_job = _gpu_job(
        "bench-order",
        profile=Profile.BENCH,
        quiesce=QuiesceMode.STRICT,
        mem_gb=4.0,
        min_free_mem_gb=4.0,
    )
    strict_job = JobRecord(
        job_id="bench-order",
        spec=strict_job.spec,
        state=JobState.RUNNING,
        node_id="n-strict",
        fencing_token=1,
    )
    client = SimpleNamespace(
        heartbeat_job=lambda *_a, **_kw: SimpleNamespace(abort=False, cancel_requested=False),
        heartbeat_node=lambda *_a, **_kw: None,
        append_job_logs=lambda *_a, **_kw: None,
        release_job=lambda jid, _n, _ft, reason="": releases.append((jid, reason)),
        complete_job=lambda jid, _n, _ft, state, exit_code, **kw: completions.append(
            {"job_id": jid, "state": str(state), "failure_reason": kw.get("failure_reason")}
        ),
    )

    class _Syncer:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail

        def materialize_for_job(self, job: JobRecord, _c: Any, work_root: Path) -> Path:
            events.append(f"materialize:{job.job_id}")
            if self.fail:
                raise RuntimeError("bad bundle")
            wd = work_root / job.job_id
            wd.mkdir(parents=True, exist_ok=True)
            return wd

        def collect_artifacts(self, *_a: Any, **_kw: Any) -> list[str]:
            return []

        def cleanup_workdir(self, _job: JobRecord, workdir: Path) -> None:
            events.append(f"cleanup:{workdir.name}")
            cleaned.append(workdir)
            if workdir.exists():
                workdir.rmdir()

    class _Evictor:
        def evict(self, url: str, *, timeout_sec: float = 10.0) -> EvictionResult:
            events.append("evict")
            return EvictionResult(url=url, ok=True, state="UNLOADED", evicted=True, active_requests=0, attempts=1, elapsed_ms=1.0, reason="ok")

    noop_caps = HostPlacementCaps(
        system="Linux", cpu_cores=4, perf_cores=4, eff_cores=0,
        has_taskpolicy=False, has_caffeinate=False, has_taskset=False,
        has_ionice=False, has_systemd_run=False, mem_gb=32.0,
    )

    # Case A: quiesce fails -> order is evict -> materialize -> quiesce -> cleanup (no leaked workdir).
    agent = WorkerAgent(
        client,  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "s1",
            node_id="n-strict",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:18881",),
            strict_quiesce_wait_sec=0.2,
            lease_heartbeat_sec=0.5,
            enable_kernel_events=False,
        ),
        probe=probe,  # type: ignore[arg-type]
        executor=JobExecutor(placement_backend=NoopPlacement(noop_caps)),
        syncer=_Syncer(),
        evictor=_Evictor(),
    )
    monkeypatch.setattr(
        agent,
        "_wait_for_strict_quiescence",
        lambda **_kw: (events.append("quiesce"), (False, NodeTelemetry()))[1],
    )
    entry_a = _ActiveJob(job=strict_job, fencing_token=1, lease_until=time.monotonic() + 30.0)
    agent._active_jobs["bench-order"] = entry_a  # noqa: SLF001
    agent._run_job(entry_a, skip_strict_precheck=False)  # noqa: SLF001
    assert events == ["evict", "materialize:bench-order", "quiesce", "cleanup:bench-order"]
    assert releases == [("bench-order", "strict_quiescence_contended")]
    assert len(cleaned) == 1 and not cleaned[0].exists()
    assert agent._reserving_strict_job_id is None  # noqa: SLF001

    # Case B: sync error fails fast BEFORE waiting for quiescence and clears strict reservation.
    events.clear()
    agent_b = WorkerAgent(
        client,  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "s2",
            node_id="n-strict",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:18882",),
            strict_quiesce_wait_sec=10.0,
            lease_heartbeat_sec=0.5,
            enable_kernel_events=False,
        ),
        probe=probe,  # type: ignore[arg-type]
        executor=JobExecutor(placement_backend=NoopPlacement(noop_caps)),
        syncer=_Syncer(fail=True),
        evictor=_Evictor(),
    )
    monkeypatch.setattr(
        agent_b,
        "_wait_for_strict_quiescence",
        lambda **_kw: (events.append("quiesce"), (True, NodeTelemetry()))[1],
    )
    entry_b = _ActiveJob(job=strict_job, fencing_token=1, lease_until=time.monotonic() + 30.0)
    agent_b._active_jobs["bench-order"] = entry_b  # noqa: SLF001
    agent_b._run_job(entry_b, skip_strict_precheck=False)  # noqa: SLF001
    assert events == ["evict", "materialize:bench-order"]
    assert len(completions) == 1 and completions[0]["state"] == "failed"
    assert str(completions[0]["failure_reason"]).startswith("sync_error:RuntimeError:bad bundle")
    assert agent_b._reserving_strict_job_id is None  # noqa: SLF001

    # Case C: quiesce succeeds -> materialized exactly once (before quiesce), then executed & cleaned up.
    events.clear()
    ok_job = JobRecord(
        job_id="bench-ok",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            [sys.executable, "-c", "print('ok')"],
            quiesce=QuiesceMode.STRICT,
            mem_gb=4.0,
            min_free_mem_gb=4.0,
        ),
        state=JobState.RUNNING,
        node_id="n-strict",
        fencing_token=1,
    )
    agent_c = WorkerAgent(
        client,  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "s3",
            node_id="n-strict",
            legacy_gpu_lock_path=None,
            evict_server_urls=("http://127.0.0.1:18883",),
            strict_quiesce_wait_sec=2.0,
            lease_heartbeat_sec=0.5,
            enable_kernel_events=False,
        ),
        probe=probe,  # type: ignore[arg-type]
        executor=JobExecutor(placement_backend=NoopPlacement(noop_caps)),
        syncer=_Syncer(),
        evictor=_Evictor(),
    )
    monkeypatch.setattr(
        agent_c,
        "_wait_for_strict_quiescence",
        lambda **_kw: (events.append("quiesce"), (True, NodeTelemetry(free_uma_gb=24.0)))[1],
    )
    entry_c = _ActiveJob(job=ok_job, fencing_token=1, lease_until=time.monotonic() + 30.0)
    agent_c._active_jobs["bench-ok"] = entry_c  # noqa: SLF001
    agent_c._run_job(entry_c, skip_strict_precheck=False)  # noqa: SLF001
    assert events == ["evict", "materialize:bench-ok", "quiesce", "cleanup:bench-ok"]
    assert completions[-1] == {"job_id": "bench-ok", "state": "succeeded", "failure_reason": None}


# ---------------------------------------------------------------------------
# 6. cli.py: 'different' code fingerprint mismatch warning
# ---------------------------------------------------------------------------


def test_cli_code_fingerprint_warning_says_different_not_older() -> None:
    st_match = ClusterStatus(
        nodes=[NodeRecord(node_id="n1", caps=NodeCapabilities(code_fingerprint="0.1+aaaaaaaa"), status="online")],
        queues=[],
        jobs=[],
        server_time=10.0,
        coordinator_code_fingerprint="0.1+aaaaaaaa",
    )
    assert _check_code_fingerprint_warning(st_match, cli_fp="0.1+aaaaaaaa") is None

    st_diff = ClusterStatus(
        nodes=[NodeRecord(node_id="n1", caps=NodeCapabilities(code_fingerprint="0.1+bbbbbbbb"), status="online")],
        queues=[],
        jobs=[],
        server_time=10.0,
        coordinator_code_fingerprint="0.1+cccccccc",
    )
    warn = _check_code_fingerprint_warning(st_diff, cli_fp="0.1+aaaaaaaa")
    assert warn is not None
    assert "daemon running different fast-worker code" in warn
    assert "older" not in warn
