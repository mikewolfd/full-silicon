"""Pure-CPU tests for fs-0d6k: bounded compositor-AGX fallback for HEADROOM/PAIRED.

Covers:
(a) Fresh HEADROOM/PAIRED jobs still defer on external_agx_busy (>= 5.0%);
(b) After bounded wait expires with external_contenders == 0, BOTH scheduler
    admission AND agent pre-spawn quiescence admit cleanly (zero
    prespawn_external_agx_busy re-queue loop) and record explicit degraded AGX
    telemetry/caveats in the job receipt;
(c) Named external compute contenders (external_contenders > 0) and external
    GPU flocks prevent compositor fallback;
(d) QuiesceMode.STRICT zero-contention guarantees stay completely intact;
(e) status --why surfaces actionable --quiesce soft hints on external_agx_busy
    stalls and CLI `nodes set` supports `--max-headroom-agx-wait-sec`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import json
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from fast_worker import (
    DEFAULT_HEADROOM_AGX_WAIT_SEC,
    resolve_headroom_agx_wait_sec,
)
from fast_worker.agent import AgentConfig, WorkerAgent
from fast_worker.cli import _format_receipt_text, _format_status_text, main as cli_main
from fast_worker.client import HttpCoordinatorClient
from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
from fast_worker.executor import ExecutionReceipt, ExecutionSpec
from fast_worker.models import (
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
    assess_launch_and_timing,
    compute_valid_row61,
)
from fast_worker.placement import PlacementPlan
from fast_worker.protocol import (
    DEFAULT_LEASE_TTL_SEC,
    ClaimResult,
    LeaseHeartbeatResult,
    ValidationError,
)
from fast_worker.quiescence import ContenderProcess, QuiescenceReport
from fast_worker.scheduler import BoPFAgedSJFPolicy
from fast_worker.store import StateStore
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile, ProcessInfo


# ---------------------------------------------------------------------------
# Pure-CPU Test Doubles
# ---------------------------------------------------------------------------


def _m4_pro_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="darwin",
        arch="arm64",
        chip_family="M4 Pro",
        gpu_family="Apple9",
        hw_model="Mac16,7",
        mem_gb=48.0,
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        has_eff_cores=True,
        gpu_cores=20,
        ane_cores=16,
    )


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


class _FakeProbe:
    """Thread-safe configurable TelemetryProbe double."""

    def __init__(
        self,
        *,
        sample: HostBurdenSample | None = None,
        processes: list[ProcessInfo] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.hw = HostHardwareProfile(
            os="darwin",
            arch="arm64",
            hostname="desktop-m4.local",
            node_id="desktop-m4",
            brand="Apple M4 Pro",
            chip_family="M4 Pro",
            hw_model="Mac16,7",
            mem_gb=48.0,
            cpu_cores=14,
            perf_cores=10,
            eff_cores=4,
            has_eff_cores=True,
            gpu_cores=20,
            has_nax=False,
            ane_cores=16,
            os_version="15.0",
            has_weights=[],
        )
        self._sample = sample or HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=29.0,
            total_mem_gb=48.0,
            swap_used_mib=100.0,
            swap_total_mib=4096.0,
            swap_free_mib=3996.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=32.0,
            gpu_cltm_clamped_frac=0.0,
            cpu_util_pct=12.0,
        )
        self._processes: list[ProcessInfo] = list(processes or ())

    def probe_hardware(self) -> HostHardwareProfile:
        return self.hw

    def sample_burden(self) -> HostBurdenSample:
        with self._lock:
            return replace(self._sample, timestamp=time.time())

    def read_agx_device_util_pct(self) -> float | None:
        with self._lock:
            return self._sample.agx_device_util_pct

    def list_processes(self, **_kwargs: Any) -> list[ProcessInfo]:
        with self._lock:
            return list(self._processes)

    def update_sample(self, **kwargs: Any) -> None:
        with self._lock:
            self._sample = replace(self._sample, **kwargs)

    def set_processes(self, processes: list[ProcessInfo]) -> None:
        with self._lock:
            self._processes = list(processes)

    def close(self) -> None:
        return None


class _MockHandle:
    def __init__(self, spec: ExecutionSpec) -> None:
        self.job_id = spec.job_id
        self.pid = 90001
        self.pgid = 90001
        self.plan = PlacementPlan(
            effective_tier=spec.placement.core_tier if spec.placement else "auto",
            preexec_affinity=None,
            warnings=[],
        )
        self.is_running = True
        self.is_paused = False
        self.is_demoted = False
        self.paused_gpu_uma_mib = 0.0
        self._done = threading.Event()
        self._started_at = time.time()
        self._exit_code = 0
        self._state = str(JobState.SUCCEEDED)
        self._failure_reason: str | None = None

    def demote(self) -> bool:
        self.is_demoted = True
        return True

    def promote(self) -> bool:
        self.is_demoted = False
        return True

    def finish(
        self,
        *,
        exit_code: int = 0,
        state: str = str(JobState.SUCCEEDED),
        failure_reason: str | None = None,
    ) -> None:
        self._exit_code = exit_code
        self._state = state
        self._failure_reason = failure_reason
        self.is_running = False
        self._done.set()

    def cancel(self, *, reason: str = "cancelled") -> None:
        self.finish(exit_code=None, state=str(JobState.CANCELLED), failure_reason=reason)

    def wait(self) -> ExecutionReceipt:
        self._done.wait(timeout=10.0)
        finished_at = time.time()
        dur = max(0.01, finished_at - self._started_at)
        return ExecutionReceipt(
            job_id=self.job_id,
            state=self._state,
            exit_code=self._exit_code,
            failure_reason=self._failure_reason,
            started_at=self._started_at,
            finished_at=finished_at,
            duration_s=dur,
            exec_duration_s=dur,
            paused_s=0.0,
            paused_count=0,
            paused_at_exit=False,
            peak_pgrp_footprint_mib=256.0,
            end_pgrp_footprint_mib=128.0,
            log_bytes_written=0,
            log_truncated=False,
            placement_tier="perf",
            placement_warnings=[],
            demoted_count=0,
            legacy_lock_path=None,
        )


class _MockExecutor:
    def __init__(self) -> None:
        self.handles: dict[str, _MockHandle] = {}

    def launch(self, spec: ExecutionSpec) -> _MockHandle:
        h = _MockHandle(spec)
        self.handles[spec.job_id] = h
        return h


# ---------------------------------------------------------------------------
# 1. Scheduler: fresh defer vs bounded compositor fallback + hard guards
# ---------------------------------------------------------------------------


def test_headroom_and_paired_fresh_defer_then_compositor_fallback_fs_0d6k(
    tmp_path: Path,
) -> None:
    """fs-0d6k: fresh HEADROOM/PAIRED defer on external_agx_busy>=5%, then degrade after bounded wait when ext_contenders==0."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)

    def _node(
        *,
        agx_util_pct: float = 28.0,
        external_contenders: int = 0,
        external_contender_summary: str | None = None,
        external_flock_held: bool = False,
        idle_cpu_cores: float = 10.0,
        swap_delta_10s_mib: float = 0.0,
        thermal_state: str = "nominal",
        vm_pressure: str = "normal",
        gpu_cltm_frac: float = 0.0,
        burden_state: BurdenState = BurdenState.CONTENDED_EXTERNAL,
        config: NodeConfig | None = None,
    ) -> NodeRecord:
        return NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            config=config or NodeConfig(),
            telemetry=NodeTelemetry(
                burden_state=burden_state,
                free_uma_gb=29.0,
                agx_util_pct=agx_util_pct,
                external_contenders=external_contenders,
                external_contender_summary=external_contender_summary,
                external_flock_held=external_flock_held,
                active_gpu_slots=0,
                idle_cpu_cores=idle_cpu_cores,
                swap_delta_10s_mib=swap_delta_10s_mib,
                thermal_state=thermal_state,
                vm_pressure=vm_pressure,
                gpu_cltm_frac=gpu_cltm_frac,
                sampled_at=1000.0,
            ),
        )

    t0 = 10000.0
    cases = [
        (
            "gpu-headroom",
            q_gpu,
            JobRecord(
                job_id="gpu-headroom",
                spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], cpu_cores=4),
                enqueued_at=t0,
            ),
        ),
        (
            "cpu-headroom",
            q_cpu,
            JobRecord(
                job_id="cpu-headroom",
                spec=JobSpec.from_profile(
                    Profile.CPU, ["python", "cpu_hr.py"], quiesce="headroom", cpu_cores=4
                ),
                enqueued_at=t0,
            ),
        ),
        (
            "gpu-paired",
            q_gpu,
            JobRecord(
                job_id="gpu-paired",
                spec=JobSpec.from_profile(
                    Profile.BENCH, ["python", "abba.py"], quiesce="paired", cpu_cores=2
                ),
                enqueued_at=t0,
            ),
        ),
        (
            "cpu-paired",
            q_cpu,
            JobRecord(
                job_id="cpu-paired",
                spec=JobSpec.from_profile(
                    Profile.CPU, ["python", "abba_cpu.py"], quiesce="paired", cpu_cores=2
                ),
                enqueued_at=t0,
            ),
        ),
    ]

    assert DEFAULT_HEADROOM_AGX_WAIT_SEC == pytest.approx(900.0)
    node_compositor = _node(agx_util_pct=28.0, external_contenders=0)

    for _label, q_cfg, job in cases:
        # (a) Without `now`, or while waited < 900s (10s and 899s), MUST still defer.
        dec_no_now = policy.can_node_admit(node_compositor, q_cfg, job, [])
        assert dec_no_now.admitted is False
        assert dec_no_now.reason == "external_agx_busy(28.0%>=5.0%)"

        dec_early = policy.can_node_admit(node_compositor, q_cfg, job, [], now=t0 + 10.0)
        assert dec_early.admitted is False
        assert dec_early.reason == "external_agx_busy(28.0%>=5.0%)"

        dec_boundary = policy.can_node_admit(node_compositor, q_cfg, job, [], now=t0 + 899.0)
        assert dec_boundary.admitted is False
        assert dec_boundary.reason == "external_agx_busy(28.0%>=5.0%)"

        # Synthetic JobRecord with default enqueued_at=0.0 must NOT falsely trigger 900s fallback.
        zero_enq = replace(job, enqueued_at=0.0)
        dec_zero = policy.can_node_admit(node_compositor, q_cfg, zero_enq, [], now=t0 + 5000.0)
        assert dec_zero.admitted is False
        assert dec_zero.reason == "external_agx_busy(28.0%>=5.0%)"

        # (b) Once waited >= 900s with ext_contenders == 0 -> admits with degraded reason.
        dec_fallback = policy.can_node_admit(node_compositor, q_cfg, job, [], now=t0 + 905.0)
        assert dec_fallback.admitted is True
        assert dec_fallback.reason == "admitted_quiesce_degraded(external_agx=28.0%,waited=905s>=900s)"

        # Hard/headroom safety invariants STILL block even after fallback wait expires:
        # 1) External GPU flock held (blocks BOTH GPU and CPU HEADROOM/PAIRED fallback!)
        dec_flock = policy.can_node_admit(
            _node(agx_util_pct=28.0, external_flock_held=True), q_cfg, job, [], now=t0 + 5000.0
        )
        assert dec_flock.admitted is False

        # 2) Critical thermal or CLTM pressure
        dec_therm = policy.can_node_admit(
            _node(agx_util_pct=28.0, thermal_state="critical", burden_state=BurdenState.PRESSURED),
            q_cfg,
            job,
            [],
            now=t0 + 5000.0,
        )
        assert dec_therm.admitted is False
        assert "critical_pressure" in dec_therm.reason

        dec_cltm = policy.can_node_admit(
            _node(agx_util_pct=28.0, gpu_cltm_frac=0.40, burden_state=BurdenState.PRESSURED),
            q_cfg,
            job,
            [],
            now=t0 + 5000.0,
        )
        assert dec_cltm.admitted is False
        assert "cltm_clamped" in dec_cltm.reason

        # 3) Insufficient CPU headroom
        dec_cores = policy.can_node_admit(
            _node(agx_util_pct=28.0, idle_cpu_cores=0.5), q_cfg, job, [], now=t0 + 5000.0
        )
        assert dec_cores.admitted is False
        assert dec_cores.reason.startswith("cpu_headroom(")

    # PAIRED still blocks on positive swap_delta and active managed jobs after fallback wait.
    _, q_gpu_p, paired_gpu = cases[2]
    dec_pswap = policy.can_node_admit(
        _node(agx_util_pct=28.0, swap_delta_10s_mib=2.5), q_gpu_p, paired_gpu, [], now=t0 + 5000.0
    )
    assert dec_pswap.admitted is False
    assert dec_pswap.reason == "paired_swap_delta(2.5MiB)"

    running_cpu = JobRecord(
        job_id="cpu-run",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "work.py"], cpu_cores=1),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=t0,
    )
    dec_pactive = policy.can_node_admit(node_compositor, q_gpu_p, paired_gpu, [running_cpu], now=t0 + 5000.0)
    assert dec_pactive.admitted is False
    assert dec_pactive.reason == "paired_active_managed_jobs"

    # HEADROOM GPU bench still enforces symmetric PhaseGate against unpaused CPU jobs.
    _, q_gpu_h, hr_gpu = cases[0]
    dec_hcpu = policy.can_node_admit(node_compositor, q_gpu_h, hr_gpu, [running_cpu], now=t0 + 5000.0)
    assert dec_hcpu.admitted is False
    assert dec_hcpu.reason == "headroom_active_cpu"

    # StateStore claim_next_job verifies persistence & end-to-end claim admission.
    store = StateStore(tmp_path / "fs_0d6k_store.sqlite3")
    try:
        store.register_node("m4-pro", _m4_pro_caps(), telemetry=node_compositor.telemetry, now=t0)
        store.submit_job(hr_gpu.spec, job_id="hr-claim", now=t0)
        assert store.claim_next_job("m4-pro", now=t0 + 100.0).job is None
        claimed = store.claim_next_job("m4-pro", now=t0 + 905.0)
        assert claimed.job is not None and claimed.job.job_id == "hr-claim"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Named External Compute Contenders (ext_contenders > 0) Respect Policy
# ---------------------------------------------------------------------------


def test_named_external_contenders_block_compositor_fallback_fs_0d6k() -> None:
    """fs-0d6k: ext_contenders > 0 with AGX >= 5% MUST NOT trigger compositor fallback."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    t0 = 10000.0

    node_named_contender = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        config=NodeConfig(max_headroom_agx_wait_sec=10.0),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=29.0,
            agx_util_pct=35.0,
            external_contenders=1,
            external_contender_summary="compute_worker:python(pid=4242,85%)",
            active_gpu_slots=0,
            idle_cpu_cores=10.0,
            sampled_at=t0,
        ),
    )

    for q_cfg, spec in (
        (q_gpu, JobSpec.from_profile(Profile.BENCH, ["python", "b.py"], max_strict_wait_sec=5.0)),
        (
            q_cpu,
            JobSpec.from_profile(
                Profile.CPU, ["python", "c.py"], quiesce="headroom", max_strict_wait_sec=5.0
            ),
        ),
        (
            q_gpu,
            JobSpec.from_profile(
                Profile.BENCH, ["python", "p.py"], quiesce="paired", max_strict_wait_sec=5.0
            ),
        ),
    ):
        job = JobRecord(job_id="contended-job", spec=spec, enqueued_at=t0)
        dec = policy.can_node_admit(node_named_contender, q_cfg, job, [], now=t0 + 12000.0)
        assert dec.admitted is False
        assert dec.reason == "external_agx_busy(35.0%>=5.0%,compute_worker:python(pid=4242,85%))"

    # Preserves existing tolerance when AGX < 5.0% with an unrelated background CPU task.
    node_low_agx_ext = replace(
        node_named_contender,
        telemetry=replace(node_named_contender.telemetry, agx_util_pct=4.9),
    )
    hr_cpu = JobRecord(
        job_id="hr-low-agx",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "c.py"], quiesce="headroom", cpu_cores=2),
        enqueued_at=t0,
    )
    assert policy.can_node_admit(node_low_agx_ext, q_cpu, hr_cpu, [], now=t0 + 5.0).admitted is True


# ---------------------------------------------------------------------------
# 3. QuiesceMode.STRICT Integrity + Config Precedence & Serialization
# ---------------------------------------------------------------------------


def test_strict_quiesce_zero_contention_preserved_and_config_precedence_fs_0d6k() -> None:
    """fs-0d6k: STRICT stays fail-closed even when max_headroom_agx_wait_sec is short; config precedence holds."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    t0 = 10000.0

    node_fast_fallback = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        config=NodeConfig(max_headroom_agx_wait_sec=30.0, max_strict_wait_sec=None),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=29.0,
            agx_util_pct=22.0,
            external_contenders=0,
            active_gpu_slots=0,
            idle_cpu_cores=12.0,
            sampled_at=t0,
        ),
    )

    for q_cfg, strict_spec in (
        (q_gpu, JobSpec.from_profile(Profile.BENCH, ["python", "s.py"], quiesce="strict")),
        (q_cpu, JobSpec.from_profile(Profile.CPU, ["python", "sc.py"], quiesce="strict")),
    ):
        strict_job = JobRecord(job_id="strict-bench", spec=strict_spec, enqueued_at=t0)
        dec_strict = policy.can_node_admit(
            node_fast_fallback, q_cfg, strict_job, [], now=t0 + 20000.0
        )
        assert dec_strict.admitted is False
        assert dec_strict.reason == "strict_external_agx_busy(22.0%)"

    # Config precedence & NodeConfig serialization / validation.
    default_cfg = NodeConfig()
    assert default_cfg.max_headroom_agx_wait_sec == pytest.approx(900.0)
    # Missing key in legacy DB dict defaults to 900.0; explicit None disables fallback.
    assert NodeConfig.from_dict({}).max_headroom_agx_wait_sec == pytest.approx(900.0)
    assert NodeConfig.from_dict({"max_headroom_agx_wait_sec": None}).max_headroom_agx_wait_sec is None
    assert NodeConfig.from_dict(NodeConfig(max_headroom_agx_wait_sec=120.0).to_dict()).max_headroom_agx_wait_sec == pytest.approx(120.0)
    with pytest.raises(ValidationError):
        NodeConfig(max_headroom_agx_wait_sec=-1.0).validate()
    with pytest.raises(ValidationError):
        NodeConfig(max_headroom_agx_wait_sec=float("nan")).validate()

    base_job = JobRecord(
        job_id="hr-prec",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"]),
        enqueued_at=t0,
    )
    assert resolve_headroom_agx_wait_sec(base_job, NodeConfig()) == pytest.approx(900.0)
    assert resolve_headroom_agx_wait_sec(
        base_job, NodeConfig(max_headroom_agx_wait_sec=900.0, max_strict_wait_sec=300.0)
    ) == pytest.approx(300.0)
    assert resolve_headroom_agx_wait_sec(
        base_job, NodeConfig(max_headroom_agx_wait_sec=None, max_strict_wait_sec=None)
    ) is None
    tight_job = JobRecord(
        job_id="hr-tight",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"], max_strict_wait_sec=45.0),
        enqueued_at=t0,
    )
    assert resolve_headroom_agx_wait_sec(
        tight_job, NodeConfig(max_headroom_agx_wait_sec=None)
    ) == pytest.approx(45.0)
    # Disabled node default blocks HEADROOM indefinitely unless job sets max_strict_wait_sec.
    node_disabled = replace(
        node_fast_fallback,
        config=NodeConfig(max_headroom_agx_wait_sec=None, max_strict_wait_sec=None),
    )
    assert policy.can_node_admit(node_disabled, q_gpu, base_job, [], now=t0 + 20000.0).admitted is False
    assert policy.can_node_admit(node_disabled, q_gpu, tight_job, [], now=t0 + 46.0).admitted is True


# ---------------------------------------------------------------------------
# 4. End-to-End Agent + Store Parity: Zero Prespawn Loop & Degraded Receipt
# ---------------------------------------------------------------------------


def test_live_agent_store_end_to_end_no_prespawn_loop_and_degraded_receipt_fs_0d6k(
    tmp_path: Path,
) -> None:
    """fs-0d6k: live WorkerAgent + StateStore admit aged HEADROOM/PAIRED under compositor AGX with 0 prespawn releases and explicit degraded receipts."""
    store = StateStore(tmp_path / "fs_0d6k_agent.db")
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

    # Interactive desktop Mac: WindowServer (25% CPU < 80%) + Chrome GPU Helper (4% CPU < 15%)
    # -> contender_count == 0 (advisory only), yet AGX util stays at 32.0%.
    desktop_advisory_procs = [
        ProcessInfo(
            pid=201,
            ppid=1,
            pgid=201,
            cpu_pct=25.0,
            rss_mib=512.0,
            phys_footprint_mib=480.0,
            command="/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer",
        ),
        ProcessInfo(
            pid=305,
            ppid=1,
            pgid=305,
            cpu_pct=4.0,
            rss_mib=300.0,
            phys_footprint_mib=250.0,
            command="/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Helpers/Google Chrome Helper (GPU).app/Contents/MacOS/Google Chrome Helper (GPU) --type=gpu-process",
        ),
    ]
    probe = _FakeProbe(processes=desktop_advisory_procs)
    probe.update_sample(agx_device_util_pct=32.0, cpu_util_pct=12.0)
    mock_exec = _MockExecutor()

    agent = WorkerAgent(
        _StoreClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="desktop-m4",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_quiesce_wait_sec=0.08,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=mock_exec,  # type: ignore[arg-type]
    )

    # Direct pre-spawn guard unit checks (clock-skew resilience, named contenders, scan error, flock).
    now_wall = time.time()
    aged_hr_job = JobRecord(
        job_id="skew-hr",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"]),
        state=JobState.RUNNING,
        enqueued_at=now_wall - 898.0,
        started_at=now_wall + 3.0,  # coordinator clock 3s ahead -> claim_waited = 901s >= 900s
    )
    snap_idle = {"active_gpu": 0, "active_cpu": 0, "active_mem": 0, "active_cpu_cores": 0}
    q_clean_compositor = QuiescenceReport(
        quiescent=False,
        contender_count=0,
        categories=[],
        contenders=[],
        agx_util_pct=32.0,
        external_flock_held=False,
        reason="external_agx_util:32.0%",
    )
    assert (
        agent._assess_prespawn_timed_blocker(
            aged_hr_job, probe.sample_burden(), q_clean_compositor, snap_idle
        )
        is None
    )
    # Named external compute contender -> MUST block even when waited >= 900s!
    q_named = QuiescenceReport(
        quiescent=False,
        contender_count=1,
        categories=["compute_worker"],
        contenders=[
            ContenderProcess(
                pid=9999,
                ppid=1,
                pgid=9999,
                cpu_pct=88.0,
                category="compute_worker",
                command="python mlx_train.py",
                basename="python",
            )
        ],
        agx_util_pct=32.0,
        external_flock_held=False,
        reason="external_agx_util:32.0%; external_contenders:compute_worker",
    )
    assert (
        agent._assess_prespawn_timed_blocker(
            aged_hr_job, probe.sample_burden(), q_named, snap_idle
        )
        == "external_agx_busy(32.0%)"
    )
    # Quiescence scan error or external flock held -> fail closed!
    assert (
        agent._assess_prespawn_timed_blocker(
            aged_hr_job,
            probe.sample_burden(),
            q_clean_compositor,
            snap_idle,
            quiescence_error=True,
        )
        == "external_agx_busy(32.0%)"
    )
    assert (
        agent._assess_prespawn_timed_blocker(
            aged_hr_job,
            probe.sample_burden(),
            q_clean_compositor,
            snap_idle,
            external_flock_held=True,
        )
        == "external_agx_busy(32.0%)"
    )

    agent.start()
    try:
        _wait_until(lambda: store.get_node("desktop-m4") is not None, timeout=3.0)

        # 1. Fresh HEADROOM job stays queued under 32% desktop compositor AGX.
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "fresh_bench.py"], cpu_cores=2),
            job_id="hr-fresh",
            now=time.time(),
        )
        time.sleep(0.15)
        assert "hr-fresh" not in mock_exec.handles
        assert store.get_job("hr-fresh").state == JobState.QUEUED

        # 2. Aged HEADROOM GPU bench (waited > 900s) claims AND spawns with ZERO prespawn releases.
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "aged_bench.py"], cpu_cores=2),
            job_id="hr-aged-gpu",
            now=time.time() - 950.0,
        )
        _wait_until(
            lambda: "hr-aged-gpu" in mock_exec.handles,
            timeout=3.0,
            message="aged HEADROOM GPU bench failed to spawn under compositor AGX fallback",
        )
        assert released_reasons == []
        mock_exec.handles["hr-aged-gpu"].finish()
        _wait_until(
            lambda: store.get_job("hr-aged-gpu").state == JobState.SUCCEEDED,
            timeout=3.0,
        )
        assert released_reasons == []

        gpu_done = store.get_job("hr-aged-gpu")
        assert gpu_done.attempts == 1
        rec_gpu = gpu_done.receipt
        assert rec_gpu is not None
        assert rec_gpu["valid_row61"] is False
        assert rec_gpu["agx_util_start_pct"] == pytest.approx(32.0)
        assert rec_gpu["quiescence_contenders_start"] == 0
        extra_gpu = rec_gpu["extra"]
        assert extra_gpu["quiesce_degraded"] is True
        assert float(extra_gpu["quiesce_degraded_wait_sec"]) >= 900.0
        assert extra_gpu["quiesce_degraded_reason"] == "external_agx_compositor(32.0%>=5.0%)"
        assert extra_gpu["timing_grade"] == "contended"
        la_gpu = extra_gpu["launch_assessment"]
        assert la_gpu["suitable_for"] == {
            "untimed": True,
            "headroom": False,
            "paired": False,
            "strict_row61": False,
        }
        assert "quiesce_degraded" in la_gpu["reasons"]
        assert "external_agx_start(32.0%>=5.0%)" in la_gpu["reasons"]
        assert any(
            s.get("phase") == "admit_degraded"
            and s.get("external_agx") is True
            and s.get("agx_util_pct") == pytest.approx(32.0)
            for s in extra_gpu.get("contender_samples", [])
        )
        rec_txt = _format_receipt_text(rec_gpu)
        assert "quiesce_degraded: True" in rec_txt
        assert "quiesce_degraded_reason: external_agx_compositor(32.0%>=5.0%)" in rec_txt

        # Fresh job is STILL waiting cleanly while aged job finished!
        assert store.get_job("hr-fresh").state == JobState.QUEUED

        # 3. Aged PAIRED CPU bench also runs cleanly with ZERO prespawn releases & explicit degraded receipt.
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "aged_paired_cpu.py"], quiesce="paired", cpu_cores=2
            ),
            job_id="paired-aged-cpu",
            now=time.time() - 960.0,
        )
        _wait_until(
            lambda: "paired-aged-cpu" in mock_exec.handles,
            timeout=3.0,
            message="aged PAIRED CPU bench failed to spawn under compositor AGX fallback",
        )
        time.sleep(0.12)
        mock_exec.handles["paired-aged-cpu"].finish()
        _wait_until(
            lambda: store.get_job("paired-aged-cpu").state == JobState.SUCCEEDED,
            timeout=3.0,
        )
        assert released_reasons == []

        paired_done = store.get_job("paired-aged-cpu")
        assert paired_done.attempts == 1
        assert paired_done.contended_midrun is False
        rec_paired = paired_done.receipt
        assert rec_paired is not None
        assert rec_paired["valid_row61"] is False
        extra_paired = rec_paired["extra"]
        assert extra_paired["quiesce_degraded"] is True
        assert extra_paired["quiesce_degraded_reason"] == "external_agx_compositor(32.0%>=5.0%)"
        assert extra_paired["paired_valid"] is False
        assert extra_paired["timing_grade"] == "contended"
        assert extra_paired["launch_assessment"]["suitable_for"]["paired"] is False
        assert extra_paired["launch_assessment"]["suitable_for"]["headroom"] is False
        assert extra_paired["launch_assessment"]["suitable_for"]["strict_row61"] is False

        # 4. When a named external compute contender IS active alongside 32% AGX, even an
        #    aged HEADROOM job stays blocked (does NOT trigger compositor fallback).
        probe.set_processes(
            [
                *desktop_advisory_procs,
                ProcessInfo(
                    pid=77777,
                    ppid=1,
                    pgid=77777,
                    cpu_pct=85.0,
                    rss_mib=2048.0,
                    phys_footprint_mib=2048.0,
                    command="python mlx_train.py",
                ),
            ]
        )
        _wait_until(
            lambda: (store.get_node("desktop-m4").telemetry.external_contenders or 0) >= 1,
            timeout=3.0,
            message="agent did not report named compute contender",
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "aged_contended.py"], cpu_cores=2),
            job_id="hr-aged-contended",
            now=time.time() - 5000.0,
        )
        time.sleep(0.18)
        assert "hr-aged-contended" not in mock_exec.handles
        assert store.get_job("hr-aged-contended").state == JobState.QUEUED
        assert released_reasons == []
        store.cancel_job("hr-aged-contended")
        store.cancel_job("hr-fresh")

        # Receipt invariant check: even if agx_util_start_pct were None, quiesce_degraded=True
        # alone disqualifies headroom, paired, and strict_row61 suitability.
        synthetic_deg = JobReceipt(
            job_id="syn-deg",
            state="succeeded",
            exit_code=0,
            quiesce_mode="headroom",
            agx_util_start_pct=None,
            extra={"quiesce_degraded": True},
        )
        assert compute_valid_row61(synthetic_deg) is False
        syn_la = assess_launch_and_timing(synthetic_deg)
        assert syn_la["timing_grade"] == "contended"
        assert syn_la["suitable_for"]["headroom"] is False
        assert syn_la["suitable_for"]["paired"] is False
        assert syn_la["suitable_for"]["strict_row61"] is False
    finally:
        for h in list(mock_exec.handles.values()):
            h.finish()
        agent.shutdown(grace_sec=1.0)
        store.close()


# ---------------------------------------------------------------------------
# 5. status --why Actionable --quiesce soft Hints & CLI nodes set Flag
# ---------------------------------------------------------------------------


def test_status_why_actionable_quiesce_soft_hint_and_cli_nodes_set_fs_0d6k(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fs-0d6k: status --why surfaces actionable --quiesce soft hint and CLI nodes set tunes max_headroom_agx_wait_sec."""
    store = StateStore(tmp_path / "fs_0d6k_why.sqlite3")
    try:
        t0 = 50000.0
        tel_compositor = NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=29.0,
            idle_cpu_cores=12.0,
            active_gpu_slots=0,
            agx_util_pct=25.0,
            external_contenders=0,
            external_contender_summary=None,
            sampled_at=t0,
        )
        store.register_node("m4-pro", _m4_pro_caps(), telemetry=tel_compositor, now=t0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], est_sec=120.0),
            job_id="bench-hr-1",
            now=t0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "abba.py"], quiesce="paired", cpu_cores=2, est_sec=60.0
            ),
            job_id="cpu-paired-1",
            now=t0,
        )

        # 1. Compositor AGX stall (ext_contenders == 0): actionable --quiesce soft hint + fallback countdown
        #    (no leading '~' before digits, so redaction.py never rewrites it to '$HOME').
        st_comp = store.build_cluster_status(include_why=True, now=t0 + 100.0)
        rank_by_id = {r["job_id"]: r for r in st_comp.rankings}
        hr_hint = rank_by_id["bench-hr-1"]["agx_blocker_hint"]
        assert hr_hint is not None
        assert "fast-worker tune bench-hr-1 --quiesce soft" in hr_hint
        assert "compositor AGX fallback" in hr_hint
        assert "800s" in hr_hint
        assert "~800s" not in hr_hint
        paired_hint = rank_by_id["cpu-paired-1"]["agx_blocker_hint"]
        assert paired_hint is not None
        assert "fast-worker tune cpu-paired-1 --quiesce soft" in paired_hint

        why_txt = _format_status_text(st_comp, include_why=True)
        assert "note=compositor_agx_blocking_headroom (tune <job_id> --quiesce soft or wait for bounded compositor fallback)" in why_txt
        assert "fast-worker tune bench-hr-1 --quiesce soft" in why_txt
        assert "fast-worker tune cpu-paired-1 --quiesce soft" in why_txt
        assert "800s" in why_txt
        assert "$HOME" not in why_txt
        obs_rankings_json = json.dumps(st_comp.to_observer_dict()["rankings"])
        assert "800s" in obs_rankings_json
        assert "$HOME" not in obs_rankings_json

        # 2. Named external compute contender (ext_contenders == 1): still gives --quiesce soft hint,
        #    surfaces contender summary, and does NOT promise compositor fallback.
        tel_named = replace(
            tel_compositor,
            external_contenders=1,
            external_contender_summary="compute_worker:python(pid=99,80%)",
            sampled_at=t0 + 110.0,
        )
        store.heartbeat_node("m4-pro", tel_named, now=t0 + 110.0)
        st_named = store.build_cluster_status(include_why=True, now=t0 + 110.0)
        rank_named = {r["job_id"]: r for r in st_named.rankings}
        named_hint = rank_named["bench-hr-1"]["agx_blocker_hint"]
        assert named_hint is not None
        assert "fast-worker tune bench-hr-1 --quiesce soft" in named_hint
        assert "compositor AGX fallback" not in named_hint
        why_named = _format_status_text(st_named, include_why=True)
        assert "external_agx_busy(25.0%>=5.0%,compute_worker:python(pid=99,80%))" in why_named
        assert "note=compositor_agx_blocking_headroom" not in why_named

        # 3. Once compositor fallback expires (ext_contenders == 0, waited >= 900s):
        #    job becomes eligible with admitted_quiesce_degraded reason and no blocker hint.
        store.heartbeat_node("m4-pro", replace(tel_compositor, sampled_at=t0 + 910.0), now=t0 + 910.0)
        st_deg = store.build_cluster_status(include_why=True, now=t0 + 910.0)
        rank_deg = {r["job_id"]: r for r in st_deg.rankings}
        assert rank_deg["bench-hr-1"]["agx_blocker_hint"] is None
        assert rank_deg["bench-hr-1"]["eligible_nodes"][0]["reason"].startswith(
            "admitted_quiesce_degraded(external_agx=25.0%,waited="
        )
        why_deg = _format_status_text(st_deg, include_why=True)
        assert "admitted_quiesce_degraded(external_agx=25.0%,waited=910s>=900s)" in why_deg

        # 4. CLI `nodes set --max-headroom-agx-wait-sec` and `--clear-max-headroom-agx-wait-sec`.
        class _FakeNodeClient:
            def update_node(self, node_id: str, updates: dict[str, Any]) -> NodeRecord:
                return store.update_node_config(node_id, updates)

        monkeypatch.setattr("fast_worker.cli._connect_client", lambda *_a, **_kw: _FakeNodeClient())

        rc1 = cli_main(["nodes", "set", "m4-pro", "--max-headroom-agx-wait-sec", "180", "--json"])
        assert rc1 == 0
        out1 = json.loads(capsys.readouterr().out)
        assert out1["config"]["max_headroom_agx_wait_sec"] == pytest.approx(180.0)

        rc2 = cli_main(["nodes", "set", "m4-pro", "--clear-max-headroom-agx-wait-sec", "--json"])
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2["config"]["max_headroom_agx_wait_sec"] is None
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 6. Round-1 Blind-Review Regressions (Findings 1-5)
# ---------------------------------------------------------------------------


def test_status_why_compositor_note_gated_accurately_fs_0d6k_r1(tmp_path: Path) -> None:
    """Finding 1 [P1]: Node Contention compositor note respects fallback-disabled, flock, eligibility, node pins, and exclusive_bench."""
    store = StateStore(tmp_path / "fs_0d6k_r1_f1.sqlite3")
    try:
        t0 = 60000.0
        tel_agx = NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=29.0,
            idle_cpu_cores=12.0,
            active_gpu_slots=0,
            agx_util_pct=25.0,
            external_contenders=0,
            external_contender_summary=None,
            sampled_at=t0,
        )
        store.register_node("m4-pro", _m4_pro_caps(), telemetry=tel_agx, now=t0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], est_sec=120.0),
            job_id="hr-1",
            now=t0,
        )

        # (a) Fallback disabled on node (max_headroom_agx_wait_sec=None):
        #     note MUST NOT promise "or wait for bounded compositor fallback".
        store.update_node_config("m4-pro", {"max_headroom_agx_wait_sec": None})
        st_disabled = store.build_cluster_status(include_why=True, now=t0 + 50.0)
        txt_disabled = _format_status_text(st_disabled, include_why=True)
        assert "note=compositor_agx_blocking_headroom (tune <job_id> --quiesce soft)" in txt_disabled
        assert "wait for bounded compositor fallback" not in txt_disabled

        # (b) external_flock_held=True: compositor note MUST NOT appear at all.
        store.update_node_config("m4-pro", {"max_headroom_agx_wait_sec": 900.0})
        store.heartbeat_node(
            "m4-pro",
            replace(tel_agx, external_flock_held=True, sampled_at=t0 + 60.0),
            now=t0 + 60.0,
        )
        st_flock = store.build_cluster_status(include_why=True, now=t0 + 60.0)
        txt_flock = _format_status_text(st_flock, include_why=True)
        assert "note=compositor_agx_blocking_headroom" not in txt_flock

        # (c) Already-eligible job (admitted_quiesce_degraded after wait expires):
        #     compositor note MUST NOT appear.
        store.heartbeat_node(
            "m4-pro",
            replace(tel_agx, external_flock_held=False, sampled_at=t0 + 910.0),
            now=t0 + 910.0,
        )
        st_elig = store.build_cluster_status(include_why=True, now=t0 + 910.0)
        txt_elig = _format_status_text(st_elig, include_why=True)
        assert "note=compositor_agx_blocking_headroom" not in txt_elig

        # (d) Job pinned elsewhere / eligible on sibling node: no false note on m4-pro.
        store.cancel_job("hr-1", now=t0 + 911.0)
        store.register_node(
            "m5-lab",
            NodeCapabilities(
                os="darwin",
                arch="arm64",
                chip_family="M5",
                gpu_family="Apple10",
                mem_gb=24.0,
                cpu_cores=10,
                gpu_cores=10,
                ane_cores=16,
            ),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=18.0,
                idle_cpu_cores=10.0,
                active_gpu_slots=0,
                agx_util_pct=0.0,
                external_contenders=0,
                sampled_at=t0 + 912.0,
            ),
            now=t0 + 912.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "pinned_m5.py"],
                require={"node_id": "m5-lab"},
            ),
            job_id="hr-m5-only",
            now=t0 + 912.0,
        )
        st_pin = store.build_cluster_status(include_why=True, now=t0 + 915.0)
        txt_pin = _format_status_text(st_pin, include_why=True)
        assert "note=compositor_agx_blocking_headroom" not in txt_pin

        # (e) exclusive_bench / STRICT-only queued job: no compositor note.
        store.cancel_job("hr-m5-only", now=t0 + 916.0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict.py"],
                quiesce="strict",
                require={"node_id": "m4-pro"},
            ),
            job_id="strict-m4",
            now=t0 + 916.0,
        )
        st_strict = store.build_cluster_status(include_why=True, now=t0 + 920.0)
        txt_strict = _format_status_text(st_strict, include_why=True)
        assert "note=compositor_agx_blocking_headroom" not in txt_strict
    finally:
        store.close()


def test_prespawn_q_report_none_and_clock_skew_ahead_fail_closed_fs_0d6k_r1(
    tmp_path: Path,
) -> None:
    """Findings 2 [P1] & 4 [P2]: q_report=None fails closed; agent-clock-ahead skew never prematurely degrades; settle monotonic elapsed works."""
    probe = _FakeProbe()
    probe.update_sample(agx_device_util_pct=32.0, cpu_util_pct=12.0)

    class _NoopClient:
        pass

    agent = WorkerAgent(
        _NoopClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "state",
            node_id="desktop-m4",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
        probe=probe,
        executor=_MockExecutor(),  # type: ignore[arg-type]
    )
    snap_idle = {"active_gpu": 0, "active_cpu": 0, "active_mem": 0, "active_cpu_cores": 0}
    q_clean = QuiescenceReport(
        quiescent=False,
        contender_count=0,
        categories=[],
        contenders=[],
        agx_util_pct=32.0,
        external_flock_held=False,
        reason="external_agx_util:32.0%",
    )

    now_wall = time.time()

    # Finding 2 [P1]: q_report=None MUST fail closed even when waited >= 900s and quiescence_error=False.
    aged_job = JobRecord(
        job_id="aged-no-q",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"]),
        state=JobState.RUNNING,
        enqueued_at=now_wall - 1000.0,
        started_at=now_wall - 10.0,
    )
    ok_none, _, _ = agent._can_admit_headroom_agx_degraded(
        job=aged_job, q_report=None, quiescence_error=False
    )
    assert ok_none is False
    assert (
        agent._assess_prespawn_timed_blocker(aged_job, probe.sample_burden(), None, snap_idle)
        == "external_agx_busy(32.0%)"
    )

    # Finding 4 [P2]: Agent wall clock 1200s AHEAD of coordinator on a fresh job (claim_waited = 1s < 900s)
    # MUST NOT prematurely degrade!
    fresh_agent_ahead = JobRecord(
        job_id="skew-agent-ahead",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"]),
        state=JobState.RUNNING,
        enqueued_at=now_wall - 1200.0,
        started_at=now_wall - 1199.0,  # coordinator timestamps only 1s apart!
    )
    ok_ahead, waited_ahead, _ = agent._can_admit_headroom_agx_degraded(
        job=fresh_agent_ahead, q_report=q_clean
    )
    assert ok_ahead is False
    assert waited_ahead == pytest.approx(1.0)
    assert (
        agent._assess_prespawn_timed_blocker(
            fresh_agent_ahead, probe.sample_burden(), q_clean, snap_idle
        )
        == "external_agx_busy(32.0%)"
    )

    # Finding 4 [P2] & Round-2 [P2]: backward coordinator NTP step (started_at < enqueued_at)
    # with agent clock +1000s ahead clamps coordinator wait to 0.0 + extra_elapsed (never falls
    # back to cross-clock time.time() - enqueued_at).
    ntp_backward = JobRecord(
        job_id="ntp-backward-step",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"]),
        state=JobState.RUNNING,
        enqueued_at=now_wall - 1000.0,
        started_at=now_wall - 1002.0,  # backward NTP step: started_at = enqueued_at - 2.0 > 0
    )
    ok_ntp, waited_ntp, _ = agent._can_admit_headroom_agx_degraded(
        job=ntp_backward, q_report=q_clean
    )
    assert ok_ntp is False
    assert waited_ntp == pytest.approx(0.0)
    assert (
        agent._assess_prespawn_timed_blocker(
            ntp_backward, probe.sample_burden(), q_clean, snap_idle
        )
        == "external_agx_busy(32.0%)"
    )

    # Finding 4 [P2]: Agent wall clock 5s BEHIND coordinator on an aged job (claim_waited = 901s >= 900s)
    # admits cleanly, AND monotonic prespawn_elapsed_sec crosses the boundary cleanly during settle.
    near_boundary = JobRecord(
        job_id="settle-cross",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"]),
        state=JobState.RUNNING,
        enqueued_at=now_wall - 894.5,
        started_at=now_wall + 5.0,  # claim_waited = 899.5s < 900.0s
    )
    assert (
        agent._assess_prespawn_timed_blocker(
            near_boundary, probe.sample_burden(), q_clean, snap_idle, prespawn_elapsed_sec=0.0
        )
        == "external_agx_busy(32.0%)"
    )
    assert (
        agent._assess_prespawn_timed_blocker(
            near_boundary, probe.sample_burden(), q_clean, snap_idle, prespawn_elapsed_sec=0.6
        )
        is None
    )


def test_invalid_wait_bounds_and_zero_enqueued_at_parity_fs_0d6k_r1() -> None:
    """Finding 3 [P2]: negative/NaN/inf/bool wait bounds fail closed cleanly and enqueued_at==0 matches can_node_admit in explain_ranking."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    t0 = 10000.0

    def _node_with_cfg(cfg: NodeConfig) -> NodeRecord:
        return NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            config=cfg,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=29.0,
                agx_util_pct=25.0,
                external_contenders=0,
                active_gpu_slots=0,
                idle_cpu_cores=12.0,
                sampled_at=t0,
            ),
        )

    for bad_val in (-5.0, float("nan"), float("inf"), float("-inf"), True, False):
        # 1. Invalid per-job max_strict_wait_sec fails closed (None), never immediate degrade or crash.
        bad_spec = JobSpec.from_profile(Profile.BENCH, ["python", "b.py"])
        bad_spec.max_strict_wait_sec = bad_val  # type: ignore[assignment]
        bad_job = JobRecord(job_id="bad-job", spec=bad_spec, enqueued_at=t0)
        assert resolve_headroom_agx_wait_sec(bad_job, NodeConfig()) is None
        node_ok = _node_with_cfg(NodeConfig())
        dec = policy.can_node_admit(node_ok, q_gpu, bad_job, [], now=t0 + 5000.0)
        assert dec.admitted is False
        assert dec.reason == "external_agx_busy(25.0%>=5.0%)"
        ranks = policy.explain_ranking([bad_job], {"gpu": q_gpu}, [node_ok], [], now=t0 + 5000.0)
        hint = ranks[0]["agx_blocker_hint"]
        assert hint is not None
        assert "fast-worker tune bad-job --quiesce soft" in hint
        assert "compositor AGX fallback" not in hint

        # 2. Invalid node-level max_headroom_agx_wait_sec also fails closed (no OverflowError / ~0s).
        bad_cfg = NodeConfig()
        bad_cfg.max_headroom_agx_wait_sec = bad_val  # type: ignore[assignment]
        clean_job = JobRecord(
            job_id="clean-job",
            spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"]),
            enqueued_at=t0,
        )
        assert resolve_headroom_agx_wait_sec(clean_job, bad_cfg) is None
        node_bad = _node_with_cfg(bad_cfg)
        dec2 = policy.can_node_admit(node_bad, q_gpu, clean_job, [], now=t0 + 5000.0)
        assert dec2.admitted is False
        ranks2 = policy.explain_ranking([clean_job], {"gpu": q_gpu}, [node_bad], [], now=t0 + 5000.0)
        assert "compositor AGX fallback" not in (ranks2[0]["agx_blocker_hint"] or "")

    # 3. Synthetic enqueued_at == 0.0 with positive fallback limit (900.0s):
    #    can_node_admit blocks AND explain_queue omits the compositor fallback promise.
    zero_job = JobRecord(
        job_id="zero-enq",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"]),
        enqueued_at=0.0,
    )
    node_default = _node_with_cfg(NodeConfig())
    assert policy.can_node_admit(node_default, q_gpu, zero_job, [], now=t0 + 5000.0).admitted is False
    ranks_zero = policy.explain_ranking([zero_job], {"gpu": q_gpu}, [node_default], [], now=t0 + 5000.0)
    assert ranks_zero[0]["agx_blocker_hint"] is not None
    assert "compositor AGX fallback" not in ranks_zero[0]["agx_blocker_hint"]


def test_http_node_config_persists_across_worker_agent_restart_fs_0d6k_r1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 5 [P2]: operator PATCH /v1/nodes/{id} max_headroom_agx_wait_sec (custom & None) survives real HTTP WorkerAgent restarts."""
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)

    srv_cfg = CoordinatorConfig(
        state_dir=tmp_path / "coord",
        bind_host="127.0.0.1",
        port=0,
        write_daemon_json=False,
        reap_interval_sec=5.0,
        gc_interval_sec=60.0,
    )
    with CoordinatorServer(srv_cfg) as srv:
        admin = HttpCoordinatorClient(srv.url, srv.token)
        node_id = "desktop-m4-restart"

        def _spawn_agent(
            suffix: str,
            *,
            legacy_gpu_lock_path: str | None = None,
            tags: tuple[str, ...] = (),
            evict_server_urls: tuple[str, ...] = (),
            max_uma_fraction: float = 0.78,
        ) -> WorkerAgent:
            probe = _FakeProbe()
            probe.update_sample(agx_device_util_pct=0.0, cpu_util_pct=5.0)
            return WorkerAgent(
                HttpCoordinatorClient(srv.url, srv.token),
                AgentConfig(
                    state_dir=tmp_path / f"agent-{suffix}",
                    node_id=node_id,
                    legacy_gpu_lock_path=legacy_gpu_lock_path,
                    tags=tags,
                    evict_server_urls=evict_server_urls,
                    max_uma_fraction=max_uma_fraction,
                    burden_interval_sec=0.1,
                    claim_poll_sec=0.1,
                    auto_scan_weights=False,
                ),
                probe=probe,
                executor=_MockExecutor(),  # type: ignore[arg-type]
            )

        # 1. Initial boot registers explicit agent-boot flags + default 900.0s fallback wait.
        custom_lock = str(tmp_path / "custom.lock")
        agent1 = _spawn_agent(
            "1",
            legacy_gpu_lock_path=custom_lock,
            tags=("bench-box",),
            evict_server_urls=("http://127.0.0.1:18080",),
            max_uma_fraction=0.72,
        )
        agent1.start()
        try:
            _wait_until(
                lambda: any(n.node_id == node_id for n in admin.list_nodes()),
                timeout=3.0,
                message="agent1 failed to register over HTTP",
            )
            n1 = [n for n in admin.list_nodes() if n.node_id == node_id][0]
            assert n1.config.max_headroom_agx_wait_sec == pytest.approx(900.0)
            assert n1.config.legacy_gpu_lock_path == custom_lock
            assert n1.config.tags == ["bench-box"]
            assert n1.config.evict_server_urls == ["http://127.0.0.1:18080"]
            assert n1.config.max_uma_fraction == pytest.approx(0.72)

            # Operator tunes coordinator-only knobs via HTTP PATCH /v1/nodes/{node_id}.
            upd1 = admin.update_node(
                node_id,
                {
                    "max_headroom_agx_wait_sec": 180.0,
                    "max_strict_wait_sec": 300.0,
                    "drain": True,
                },
            )
            assert upd1.config.max_headroom_agx_wait_sec == pytest.approx(180.0)
            assert upd1.config.max_strict_wait_sec == pytest.approx(300.0)
            assert upd1.config.drain is True
        finally:
            agent1.shutdown(grace_sec=1.0)

        # 2. Agent restarts with --no-legacy-lock (None), removed --tag ([]), removed --evict-server ([]),
        #    and default max_uma_fraction (0.78):
        #    - All 5 agent-boot fields reset cleanly (NOT resurrected!).
        #    - Coordinator-tuned max_headroom_agx_wait_sec (180.0), max_strict_wait_sec (300.0),
        #      and drain (True) are ALL preserved!
        agent2 = _spawn_agent(
            "2",
            legacy_gpu_lock_path=None,
            tags=(),
            evict_server_urls=(),
            max_uma_fraction=0.78,
        )
        agent2.start()
        try:
            _wait_until(
                lambda: agent2._node_config.max_headroom_agx_wait_sec == pytest.approx(180.0),
                timeout=3.0,
                message="agent2 did not preserve 180.0s max_headroom_agx_wait_sec on restart",
            )
            n2 = [n for n in admin.list_nodes() if n.node_id == node_id][0]
            assert n2.config.max_headroom_agx_wait_sec == pytest.approx(180.0)
            assert n2.config.max_strict_wait_sec == pytest.approx(300.0)
            assert n2.config.drain is True
            assert n2.config.legacy_gpu_lock_path is None
            assert n2.config.tags == []
            assert n2.config.evict_server_urls == []
            assert n2.config.max_uma_fraction == pytest.approx(0.78)
            assert agent2._node_config.max_strict_wait_sec == pytest.approx(300.0)
            assert agent2._node_config.drain is True

            # Operator clears fallback (--clear-max-headroom-agx-wait-sec -> None) via HTTP PATCH.
            upd2 = admin.update_node(node_id, {"max_headroom_agx_wait_sec": None, "drain": False})
            assert upd2.config.max_headroom_agx_wait_sec is None
        finally:
            agent2.shutdown(grace_sec=1.0)

        # 3. Agent restarts again -> server & agent BOTH preserve None (NOT clobbered back to 900.0)!
        agent3 = _spawn_agent("3")
        agent3.start()
        try:
            _wait_until(
                lambda: agent3._node_config.max_headroom_agx_wait_sec is None,
                timeout=3.0,
                message="agent3 clobbered cleared max_headroom_agx_wait_sec=None back to default",
            )
            n3 = [n for n in admin.list_nodes() if n.node_id == node_id][0]
            assert n3.config.max_headroom_agx_wait_sec is None
            assert n3.config.max_strict_wait_sec == pytest.approx(300.0)
        finally:
            agent3.shutdown(grace_sec=1.0)
