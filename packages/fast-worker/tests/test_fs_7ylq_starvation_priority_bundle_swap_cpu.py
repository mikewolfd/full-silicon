"""Pure-CPU regression tests for fs-7ylq:

1. Cap strict-quiescence reservation starvation with bounded idle-wait yield & backoff.
2. Guard --priority > 0 Unix-nice inversion (stderr warning + --low-priority) & >5x overrun calibration.
3. Fix --sync bundle --include overriding DEFAULT_BUNDLE_EXCLUDES / anchored .gitignore + fail-fast empty includes.
4. Fix swap_delta_mib <= 0 masking vm_swapouts_delta > 0 symmetrically across Row-61, paired, and headroom.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from fast_worker import cli
from fast_worker.agent import AgentConfig, WorkerAgent, _ActiveJob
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
from fast_worker.protocol import ValidationError
from fast_worker.scheduler import BoPFAgedSJFPolicy, find_gpu_pause_preemption_candidates
from fast_worker.store import StateStore
from fast_worker.sync import (
    DEFAULT_BUNDLE_EXCLUDES,
    BundleSecurityError,
    BundleTooLargeError,
    pack_bundle,
    unpack_bundle,
)
from fast_worker.telemetry import HostBurdenSample


def _m4_pro_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="darwin",
        arch="arm64",
        chip_family="m4_pro",
        gpu_family="Apple9",
        mem_gb=48.0,
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        gpu_cores=20,
        ane_cores=16,
    )


# ---------------------------------------------------------------------------
# Item 1: Strict-quiescence reservation starvation cap & yield backoff
# ---------------------------------------------------------------------------


def test_item1_stalled_strict_reservation_yields_to_short_jobs_and_blocks_rereserve(
    tmp_path: Path,
) -> None:
    """Idle strict reservation exceeding strict_reserve_max_idle_sec yields to short jobs
    and enters cooldown so blocked strict work cannot immediately re-reserve and starve them."""
    store = StateStore(tmp_path / "strict_yield.db")
    try:
        cfg = NodeConfig(
            strict_reserve_max_idle_sec=120.0,
            strict_reserve_yield_sec=120.0,
            strict_reserve_yield_max_est_sec=120.0,
        )
        quiet_tel = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
            agx_util_pct=0.5,
            external_contenders=0,
        )
        store.register_node("m4-pro", _m4_pro_caps(), telemetry=quiet_tel, config=cfg, now=0.0)

        # Start a running normal GPU job that runs for 200s (> strict_reserve_max_idle_sec).
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "g0.py"], est_sec=200.0, mem_gb=6.0),
            job_id="g0",
            now=10.0,
        )
        c_g0 = store.claim_next_job("m4-pro", telemetry=quiet_tel, now=10.0)
        assert c_g0.job is not None and c_g0.job.job_id == "g0"

        # Queue a strict bench job -> acquires reservation while g0 is still running.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench.py"],
                quiesce="strict",
                est_sec=180.0,
                mem_gb=6.0,
            ),
            job_id="strict-1",
            now=20.0,
        )
        active_hot_tel = NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=24.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="fair",
            gpu_cltm_frac=0.80,
            agx_util_pct=45.0,
            external_contenders=0,
            active_jobs=1,
            active_gpu_slots=1,
        )
        c_res = store.claim_next_job("m4-pro", telemetry=active_hot_tel, now=25.0)
        assert c_res.job is None
        assert c_res.needs_strict_drain is True
        assert c_res.reserved_job_id == "strict-1"
        assert store.get_node("m4-pro").reserved_strict_job_id == "strict-1"

        # Queue 3 short (<=120s) normal GPU jobs that should NOT starve for hours.
        for idx in (1, 2, 3):
            store.submit_job(
                JobSpec.from_profile(
                    Profile.GPU, ["python", f"s{idx}.py"], est_sec=30.0, mem_gb=4.0
                ),
                job_id=f"short-{idx}",
                now=30.0 + idx,
            )

        # g0 finishes at t=210 (185s after reservation!). Active drain time MUST NOT eat into
        # strict_reserve_max_idle_sec; post-drain CLTM cooldown still holds for up to 120s.
        store.complete_job(
            "g0", "m4-pro", c_g0.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=210.0
        )
        idle_cltm_tel = NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="fair",
            gpu_cltm_frac=0.60,
            agx_util_pct=1.0,
            external_contenders=0,
            active_jobs=0,
            active_gpu_slots=0,
        )
        # First idle poll at t=215 starts idle clock (strict_settling_since=215) -> holds reservation.
        c_hold_1 = store.claim_next_job("m4-pro", telemetry=idle_cltm_tel, now=215.0)
        assert c_hold_1.job is None
        assert c_hold_1.needs_strict_drain is True
        assert c_hold_1.reserved_job_id == "strict-1"
        # At t=300 (85s idle < 120s): still holds reservation.
        c_hold_2 = store.claim_next_job("m4-pro", telemetry=idle_cltm_tel, now=300.0)
        assert c_hold_2.job is None
        assert c_hold_2.needs_strict_drain is True
        assert store.get_node("m4-pro").reserved_strict_job_id == "strict-1"

        # At t=335 (120s idle >= 120s cap) with strict-1 STILL blocked -> YIELDS to short-1!
        c_s1 = store.claim_next_job("m4-pro", telemetry=idle_cltm_tel, now=335.0)
        assert c_s1.job is not None and c_s1.job.job_id == "short-1"
        node_after_yield = store.get_node("m4-pro")
        assert node_after_yield is not None
        assert node_after_yield.reserved_strict_job_id is None
        assert node_after_yield.strict_yield_until == pytest.approx(455.0)
        assert node_after_yield.strict_yield_job_id == "strict-1"

        # While short-1 is running during yield window (t=340), even if desktop/CLTM flickers
        # quiet for a tick, strict-1 MUST NOT immediately re-reserve node_reserved_strict!
        c_mid = store.claim_next_job("m4-pro", telemetry=quiet_tel, now=340.0)
        assert c_mid.job is None
        assert c_mid.needs_strict_drain is False
        assert store.get_node("m4-pro").reserved_strict_job_id is None

        # short-1 finishes; while host is still noisy (external contenders), short-2 and short-3
        # drain smoothly back-to-back without strict-1 re-blocking them!
        store.complete_job(
            "short-1", "m4-pro", c_s1.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=350.0
        )
        noisy_desktop_tel = NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
            agx_util_pct=1.0,
            external_contenders=2,
            external_contender_summary="browser(pid=100,40%), ide_helper(pid=200,80%)",
        )
        c_s2 = store.claim_next_job("m4-pro", telemetry=noisy_desktop_tel, now=351.0)
        assert c_s2.job is not None and c_s2.job.job_id == "short-2"
        store.complete_job(
            "short-2", "m4-pro", c_s2.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=370.0
        )
        c_s3 = store.claim_next_job("m4-pro", telemetry=noisy_desktop_tel, now=371.0)
        assert c_s3.job is not None and c_s3.job.job_id == "short-3"
        store.complete_job(
            "short-3", "m4-pro", c_s3.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=390.0
        )

        # QuiesceMode.STRICT zero-contention guarantee preserved: strict-1 STILL cannot run
        # while desktop contenders are present!
        c_blocked = store.claim_next_job("m4-pro", telemetry=noisy_desktop_tel, now=460.0)
        assert c_blocked.job is None

        # Once the host actually becomes quiet, strict-1 runs immediately with zero contention!
        c_strict = store.claim_next_job("m4-pro", telemetry=quiet_tel, now=465.0)
        assert c_strict.job is not None and c_strict.job.job_id == "strict-1"
        assert store.get_node("m4-pro").strict_yield_until is None
    finally:
        store.close()


def test_item1_strict_settling_cap_quiet_host_priority_and_release_backoff(
    tmp_path: Path,
) -> None:
    """Verify (a) persistent strict_settling yields to short jobs after max_idle_sec while
    not letting long jobs hijack settling, (b) release_job(strict_quiescence_contended)
    sets yield backoff, and (c) quiet hosts still grant strict priority immediately."""
    store = StateStore(tmp_path / "strict_settling_cap.db")
    try:
        cfg = NodeConfig(
            strict_reserve_max_idle_sec=60.0,
            strict_reserve_yield_sec=90.0,
            strict_reserve_yield_max_est_sec=120.0,
        )
        agx_busy_tel = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
            agx_util_pct=12.0,  # >= 5% triggers strict_agx_busy -> strict_settling!
            external_contenders=0,
        )
        store.register_node("m4-pro", _m4_pro_caps(), telemetry=agx_busy_tel, config=cfg, now=0.0)

        # Submit an already-promoted strict bench (enqueued long ago so waited > max_wait_sec).
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict.py"],
                quiesce="strict",
                est_sec=180.0,
                max_wait_sec=100.0,
                mem_gb=6.0,
            ),
            job_id="strict-promoted",
            now=10.0,
        )
        # Submit a LONG normal job (est=1800s > yield cap 120s).
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "long.py"], est_sec=1800.0, mem_gb=4.0
            ),
            job_id="long-gpu",
            now=500.0,
        )

        # At t=500 (strict-promoted waited 490s > 100s -> promoted), first idle settling poll holds.
        c1 = store.claim_next_job("m4-pro", telemetry=agx_busy_tel, now=500.0)
        assert c1.job is None
        assert c1.reason.startswith("strict_settling:strict_agx_busy(")
        assert store.get_node("m4-pro").strict_settling_since == pytest.approx(500.0)

        # At t=565 (65s >= 60s max_idle), ONLY long-gpu (1800s > 120s) is queued -> yields settling
        # without letting the 1800s job hijack the short-job yield window.
        c2 = store.claim_next_job("m4-pro", telemetry=agx_busy_tel, now=565.0)
        assert c2.job is None
        assert c2.reason == "strict_reservation_yielded"
        assert store.get_node("m4-pro").strict_yield_until == pytest.approx(655.0)

        # Now a short (45s <= 120s) normal job arrives during the yield window -> runs immediately!
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "short.py"], est_sec=45.0, mem_gb=4.0
            ),
            job_id="short-gpu",
            now=570.0,
        )
        c3 = store.claim_next_job("m4-pro", telemetry=agx_busy_tel, now=571.0)
        assert c3.job is not None and c3.job.job_id == "short-gpu"
        store.complete_job(
            "short-gpu", "m4-pro", c3.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=600.0
        )

        # Positive control: when the host IS genuinely quiet (zero external AGX/contenders),
        # strict-promoted runs IMMEDIATELY ahead of long-gpu (even before yield window expires!).
        quiet_tel = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
            agx_util_pct=0.2,
            external_contenders=0,
        )
        c4 = store.claim_next_job("m4-pro", telemetry=quiet_tel, now=605.0)
        assert c4.job is not None and c4.job.job_id == "strict-promoted"

        # If pre-launch strict quiescence fails and agent releases with strict_quiescence_contended,
        # StateStore immediately installs strict_yield_until backoff on that node!
        store.release_claim(
            "strict-promoted",
            "m4-pro",
            c4.job.fencing_token,
            reason="strict_quiescence_contended",
            now=610.0,
        )
        n_rel = store.get_node("m4-pro")
        assert n_rel is not None
        assert n_rel.strict_yield_until == pytest.approx(700.0)
        assert n_rel.strict_yield_job_id == "strict-promoted"
    finally:
        store.close()


def test_item1_policy_direct_expired_reservation_and_cli_nodes_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Direct BoPFAgedSJFPolicy yields an expired idle reservation when blocked, runs strict
    immediately if ready, and CLI `nodes set` wires all three strict-reserve yield knobs."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    strict_job = JobRecord(
        job_id="strict-x",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"], quiesce="strict", est_sec=180.0),
        state=JobState.QUEUED,
        enqueued_at=10.0,
    )
    short_job = JobRecord(
        job_id="short-x",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "s.py"], est_sec=30.0),
        state=JobState.QUEUED,
        enqueued_at=20.0,
    )
    # Expired idle reservation (150s >= 120s) + still externally contended -> yields to short_job!
    stalled_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        config=NodeConfig(strict_reserve_max_idle_sec=120.0, strict_reserve_yield_sec=120.0),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=32.0,
            external_contenders=1,
            agx_util_pct=1.0,
        ),
        reserved_strict_job_id="strict-x",
        reserved_strict_since=100.0,
    )
    sel_yield = policy.select_next_job(
        stalled_node, {"gpu": q_gpu}, [strict_job, short_job], [], [], now=250.0
    )
    assert sel_yield.selected_job is not None and sel_yield.selected_job.job_id == "short-x"
    assert sel_yield.yielded_strict_job_id == "strict-x"

    # Same expired timestamp, EXCEPT the host just became quiet -> strict-x runs immediately!
    ready_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        config=NodeConfig(strict_reserve_max_idle_sec=120.0, strict_reserve_yield_sec=120.0),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=32.0,
            external_contenders=0,
            agx_util_pct=0.2,
            swap_delta_10s_mib=0.0,
            gpu_cltm_frac=0.0,
        ),
        reserved_strict_job_id="strict-x",
        reserved_strict_since=100.0,
    )
    sel_ready = policy.select_next_job(
        ready_node, {"gpu": q_gpu}, [strict_job, short_job], [], [], now=250.0
    )
    assert sel_ready.selected_job is not None and sel_ready.selected_job.job_id == "strict-x"
    assert sel_ready.yielded_strict_job_id is None

    # CLI `nodes set` persists all 3 strict-reserve yield knobs through StateStore.
    store = StateStore(tmp_path / "cli_nodes_set.db")
    try:
        store.register_node("m4-pro", _m4_pro_caps(), now=1.0)

        class _ClientShim:
            def update_node(self, node_id: str, updates: dict[str, Any]) -> NodeRecord:
                return store.update_node_config(node_id, updates)

        monkeypatch.setattr(cli, "_require_client", lambda *_a, **_k: _ClientShim())
        rc = cli.main(
            [
                "nodes",
                "set",
                "m4-pro",
                "--strict-reserve-max-idle-sec",
                "45",
                "--strict-reserve-yield-sec",
                "90",
                "--strict-reserve-yield-max-est-sec",
                "60",
                "--json",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["config"]["strict_reserve_max_idle_sec"] == 45.0
        assert payload["config"]["strict_reserve_yield_sec"] == 90.0
        assert payload["config"]["strict_reserve_yield_max_est_sec"] == 60.0
    finally:
        store.close()


def test_item1_agent_idle_cap_aborts_stalled_cltm_reservation(tmp_path: Path) -> None:
    """WorkerAgent._execute_strict_reservation aborts RESERVING_STRICT when idle wait
    exceeds strict_reserve_max_idle_sec even under pure CLTM cooldown, letting short jobs drain."""
    import time

    from fast_worker.protocol import ClaimResult

    heartbeats: list[NodeTelemetry] = []

    class _StubClient:
        def register_node(
            self,
            node_id: str,
            caps: Any,
            *,
            config: Any = None,
            telemetry: NodeTelemetry | None = None,
        ) -> NodeRecord:
            return NodeRecord(
                node_id=node_id,
                caps=caps,
                config=NodeConfig(
                    strict_reserve_max_idle_sec=0.08,
                    strict_reserve_yield_sec=60.0,
                ),
                telemetry=telemetry or NodeTelemetry(),
            )

        def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
            heartbeats.append(telemetry)
            return NodeRecord(
                node_id=node_id,
                caps=_m4_pro_caps(),
                config=NodeConfig(
                    strict_reserve_max_idle_sec=0.08,
                    strict_reserve_yield_sec=60.0,
                ),
                telemetry=telemetry,
                reserved_strict_job_id="strict-cltm",
            )

        def get_job(self, job_id: str) -> JobRecord:
            return JobRecord(
                job_id=job_id,
                spec=JobSpec.from_profile(
                    Profile.BENCH, ["python", "b.py"], quiesce="strict", est_sec=180.0
                ),
                state=JobState.QUEUED,
                enqueued_at=time.time() - 5.0,
            )

        def claim_job(self, *_a: Any, **_k: Any) -> ClaimResult:
            return ClaimResult(job=None, needs_strict_drain=False, reason="no_eligible_jobs")

    from fast_worker.telemetry import HostHardwareProfile

    class _HotCltmProbe:
        def probe_hardware(self) -> HostHardwareProfile:
            return HostHardwareProfile(
                hostname="m4-cltm-cap",
                node_id="m4-cltm-cap",
                os="darwin",
                arch="arm64",
                chip_family="m4_pro",
                brand="Apple M4 Pro",
                hw_model="Mac16,7",
                gpu_family="Apple9",
                mem_gb=48.0,
                cpu_cores=14,
                perf_cores=10,
                eff_cores=4,
                has_eff_cores=True,
                gpu_cores=20,
                ane_cores=16,
                has_nax=False,
                os_version="26.0",
            )

        def sample_burden(self) -> HostBurdenSample:
            return HostBurdenSample(
                timestamp=time.time(),
                free_uma_gb=32.0,
                total_mem_gb=48.0,
                swap_used_mib=0.0,
                swap_total_mib=4096.0,
                swap_free_mib=4096.0,
                swap_delta_10s_mib=0.0,
                vm_pressure="normal",
                thermal_state="fair",
                agx_device_util_pct=0.2,
                gpu_cltm_clamped_frac=0.90,
            )

        def list_processes(self) -> list[Any]:
            return []

        def sample(self) -> HostBurdenSample:
            return self.sample_burden()

    agent = WorkerAgent(
        _StubClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "agent_cltm_cap",
            node_id="m4-cltm-cap",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=5.0,  # Much longer than strict_reserve_max_idle_sec=0.08!
            auto_scan_weights=False,
        ),
        probe=_HotCltmProbe(),  # type: ignore[arg-type]
    )
    agent._node_config.strict_reserve_max_idle_sec = 0.08
    t0 = time.monotonic()
    agent._execute_strict_reservation("strict-cltm")
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"should abort promptly on strict_reserve_max_idle_sec, took {elapsed:.2f}s"
    assert agent._reserving_strict_job_id is None
    assert any(h.burden_state == BurdenState.CONTENDED_EXTERNAL for h in heartbeats)


# ---------------------------------------------------------------------------
# Item 2: --priority > 0 Unix-nice guardrail & >5x runtime overrun calibration
# ---------------------------------------------------------------------------


def test_item2_cli_priority_positive_warning_json_purity_and_low_priority_flag(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Positive --priority remains backward-compatible, warns to stderr only (preserving
    --json stdout purity), and --low-priority confirms or sets low priority cleanly."""
    submitted: list[JobSpec] = []
    tuned: list[tuple[str, dict[str, Any]]] = []

    class _FakeClient:
        def submit_job(self, spec: JobSpec) -> JobRecord:
            submitted.append(spec)
            return JobRecord(
                job_id=f"job-{len(submitted)}",
                spec=spec,
                state=JobState.QUEUED,
                created_at=10.0,
                enqueued_at=10.0,
            )

        def tune_job(self, job_id: str, updates: dict[str, Any]) -> JobRecord:
            tuned.append((job_id, dict(updates)))
            return JobRecord(
                job_id=job_id,
                spec=JobSpec(cmd=["echo", "ok"], priority=int(updates.get("priority", 0))),
                state=JobState.QUEUED,
            )

    fake = _FakeClient()
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: fake)
    monkeypatch.setattr(cli, "_require_client", lambda *_a, **_k: fake)

    # 1. Explicit --priority 10 without --low-priority: succeeds, warns on stderr ONLY, JSON stdout valid!
    rc = cli.main(["submit", "--priority", "10", "--json", "--", "echo", "hi"])
    assert rc == 0
    cap = capsys.readouterr()
    parsed = json.loads(cap.out)
    assert parsed["spec"]["priority"] == 10
    assert "LOWER priority than default 0" in cap.err
    assert "--low-priority" in cap.err
    assert submitted[-1].priority == 10

    # 2. --low-priority alone: defaults priority to 10 with zero warning.
    rc = cli.main(["submit", "--low-priority", "--", "echo", "bg"])
    assert rc == 0
    cap = capsys.readouterr()
    assert cap.err == ""
    assert submitted[-1].priority == 10

    # 3. --low-priority + --priority 20: accepts 20 silently with zero warning.
    rc = cli.main(["submit", "--low-priority", "--priority", "20", "--", "echo", "bg2"])
    assert rc == 0
    cap = capsys.readouterr()
    assert cap.err == ""
    assert submitted[-1].priority == 20

    # 4. Negative priority (-10): urgent, zero warning.
    rc = cli.main(["submit", "--priority", "-10", "--", "echo", "urgent"])
    assert rc == 0
    cap = capsys.readouterr()
    assert cap.err == ""
    assert submitted[-1].priority == -10

    # 5. Contradictory --low-priority with --priority <= 0 fails fast locally (rc=2).
    for bad_prio in ("0", "-5"):
        rc_bad = cli.main(["submit", "--low-priority", "--priority", bad_prio, "--", "echo", "x"])
        assert rc_bad == 2
        assert "--low-priority cannot be combined with --priority <= 0" in capsys.readouterr().err

    # 6. `tune` supports identical warning + --low-priority ergonomics.
    rc_t1 = cli.main(["tune", "job-1", "--priority", "12", "--json"])
    assert rc_t1 == 0
    cap_t1 = capsys.readouterr()
    assert json.loads(cap_t1.out)["spec"]["priority"] == 12
    assert "LOWER priority than default 0" in cap_t1.err
    assert tuned[-1] == ("job-1", {"priority": 12})

    rc_t2 = cli.main(["tune", "job-1", "--low-priority"])
    assert rc_t2 == 0
    assert capsys.readouterr().err == ""
    assert tuned[-1] == ("job-1", {"priority": 10})

    rc_t3 = cli.main(["tune", "job-1", "--low-priority", "--priority", "-3"])
    assert rc_t3 == 2
    assert "--low-priority cannot be combined with --priority <= 0" in capsys.readouterr().err


def test_item2_runtime_overrun_5x_calibration_preemption_and_receipt(
    tmp_path: Path,
) -> None:
    """Historical >5x runtime overrun calibrates explicit --est-sec, updates Aged-SJF ranking,
    flags live gpu_pausable overruns for express preemption, and annotates completion receipts."""
    store = StateStore(tmp_path / "overrun_cal.db")
    try:
        store.register_node("m4-pro", _m4_pro_caps(), now=0.0)

        # Run 1: declares est_sec=120s, actually takes 1920s (32m = 16x > 5x!).
        j_hist = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_heavy.py"],
                label="heavy-eval",
                est_sec=120.0,
                est_sec_auto=False,
            ),
            job_id="hist-1",
            now=100.0,
        )
        c_hist = store.claim_next_job("m4-pro", now=100.0)
        assert c_hist.job is not None and c_hist.job.job_id == j_hist.job_id
        store.complete_job(
            "hist-1",
            "m4-pro",
            c_hist.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=2020.0,  # 1920s active runtime
        )

        # Next submission passes explicit est_sec=120s (est_sec_auto=False) -> calibrated to 1920s!
        j_next = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_heavy.py"],
                label="heavy-eval",
                est_sec=120.0,
                est_sec_auto=False,
            ),
            job_id="heavy-next",
            now=2100.0,
        )
        assert j_next.est_sec == pytest.approx(1920.0)
        assert j_next.est_sec_declared == pytest.approx(120.0)
        assert j_next.est_sec_calibrated_from is not None
        assert "overrun>5x" in j_next.est_sec_calibrated_from
        assert j_next.max_wait_sec == pytest.approx(3.0 * 1920.0)

        # Genuine short job (est=120s) now outranks heavy-next in Aged-SJF!
        j_short = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "quick.py"],
                label="quick-check",
                est_sec=120.0,
                est_sec_auto=False,
            ),
            job_id="short-real",
            now=2105.0,
        )
        c_first = store.claim_next_job("m4-pro", now=2110.0)
        assert c_first.job is not None and c_first.job.job_id == j_short.job_id
        store.complete_job(
            j_short.job_id,
            "m4-pro",
            c_first.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=2115.0,
        )

        # Explicit timeout_sec caps calibrated est_sec (never exceeds timeout_sec).
        j_capped = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_heavy.py"],
                label="heavy-eval",
                est_sec=120.0,
                timeout_sec=300.0,
                est_sec_auto=False,
            ),
            job_id="heavy-capped",
            now=2120.0,
        )
        # 300s is only 2.5x 120s (<= 5x after timeout cap), so explicit 120s is preserved.
        assert j_capped.est_sec == pytest.approx(120.0)
        assert j_capped.est_sec_declared is None
        store.cancel_job("heavy-next", now=2130.0)
        store.cancel_job("heavy-capped", now=2130.0)

        # Mild historical overrun (<= 5x, e.g. est=120s taking 300s = 2.5x) preserves explicit est_sec!
        j_mild_hist = store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["python", "mild.py"],
                label="mild-job",
                est_sec=120.0,
                est_sec_auto=False,
            ),
            job_id="mild-h1",
            now=2200.0,
        )
        c_mh = store.claim_next_job("m4-pro", now=2200.0)
        assert c_mh.job is not None and c_mh.job.job_id == j_mild_hist.job_id
        store.complete_job(
            "mild-h1", "m4-pro", c_mh.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=2500.0
        )
        j_mild_next = store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["python", "mild.py"],
                label="mild-job",
                est_sec=120.0,
                est_sec_auto=False,
            ),
            job_id="mild-next",
            now=2510.0,
        )
        assert j_mild_next.est_sec == pytest.approx(120.0)
        assert j_mild_next.est_sec_declared is None
    finally:
        store.close()

    # Live >5x overrun on a running untimed gpu_pausable job declaring est_sec=30s allows
    # an express probe (timeout=60s, est=20s) to cooperatively pause it!
    running_overrun = JobRecord(
        job_id="gpu-liar",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "liar.py"], est_sec=30.0, gpu_pausable=True, mem_gb=4.0
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=100.0,
    )
    express_waiter = JobRecord(
        job_id="exp-probe",
        spec=JobSpec.from_profile(Profile.EXPRESS, ["python", "probe.py"], mem_gb=2.0),
        state=JobState.QUEUED,
        enqueued_at=400.0,
    )
    node = NodeRecord(node_id="m4-pro", caps=_m4_pro_caps())
    # Before overrun (elapsed=20s): NOT paused.
    assert (
        find_gpu_pause_preemption_candidates(
            [running_overrun], [express_waiter], node_id="m4-pro", node=node, now=120.0
        )
        == []
    )
    # After >5x overrun (elapsed=300s > 5*30=150s): IS selected for cooperative GPU pause!
    victims = find_gpu_pause_preemption_candidates(
        [running_overrun], [express_waiter], node_id="m4-pro", node=node, now=400.0
    )
    assert [v.job_id for v in victims] == ["gpu-liar"]


# ---------------------------------------------------------------------------
# Item 3: --sync bundle --include overriding DEFAULT_BUNDLE_EXCLUDES & fail-fast empty
# ---------------------------------------------------------------------------


def test_item3_bundle_include_overrides_excludes_anchored_gitignore_globs_and_fails_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Explicit --include overrides DEFAULT_BUNDLE_EXCLUDES & anchored .gitignore rules,
    supports safe globs, preserves security/size bounds, and fails fast when matching 0 files."""
    assert "research" in DEFAULT_BUNDLE_EXCLUDES

    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "app.py").write_text("APP = 1\n", encoding="utf-8")
    # Root .gitignore with anchored directory rule covering research/foo/!
    (repo / ".gitignore").write_text("research/foo/\n*.npy\n.env\n", encoding="utf-8")

    (repo / "research" / "foo" / "sub").mkdir(parents=True)
    (repo / "research" / "foo" / "sub" / "proof.lean").write_text("theorem t : True := trivial\n", encoding="utf-8")
    (repo / "research" / "foo" / "witness.npy").write_bytes(b"NPY1")
    (repo / "research" / "foo" / "index.vpack").write_bytes(b"VPACK")
    (repo / "research" / "foo" / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "research" / "empty_dir").mkdir(parents=True)
    (repo / "research" / "only_excluded").mkdir(parents=True)
    (repo / "research" / "only_excluded" / "huge.safetensors").write_bytes(b"WEIGHTS")

    # 1. Default bundle excludes research/ completely.
    raw_def, _ = pack_bundle(repo)
    out_def = tmp_path / "out_def"
    unpack_bundle(raw_def, out_def)
    assert (out_def / "pkg" / "app.py").exists()
    assert not (out_def / "research").exists()

    # 2. Literal dir --include under an anchored .gitignore rule (research/foo/ -> research/foo/sub)
    #    PLUS explicit file glob (--include 'research/foo/*.npy') PLUS literal excluded-ext file!
    raw_inc, _ = pack_bundle(
        repo,
        extra_includes=(
            "research/foo/sub",
            "research/foo/*.npy",
            "research/foo/index.vpack",
        ),
    )
    out_inc = tmp_path / "out_inc"
    unpack_bundle(raw_inc, out_inc)
    assert (out_inc / "research" / "foo" / "sub" / "proof.lean").exists()
    assert (out_inc / "research" / "foo" / "witness.npy").read_bytes() == b"NPY1"
    assert (out_inc / "research" / "foo" / "index.vpack").read_bytes() == b"VPACK"
    assert not (out_inc / "research" / "foo" / ".env").exists()

    # 3. Broad glob --include 'research/foo/**' overrides research/ & anchored .gitignore while
    #    still keeping secrets (.env) excluded!
    raw_glob, _ = pack_bundle(repo, extra_includes=("research/foo/**",))
    out_glob = tmp_path / "out_glob"
    unpack_bundle(raw_glob, out_glob)
    assert (out_glob / "research" / "foo" / "sub" / "proof.lean").exists()
    assert not (out_glob / "research" / "foo" / ".env").exists()

    # 4. Fail-fast (ValidationError / ValueError) whenever any --include matches 0 files!
    for empty_inc, exc_substr in (
        ("research/empty_dir", "matched 0 files"),
        ("research/only_excluded", "matched 0 files"),
        ("research/foo/*.doesnotexist", "matched 0 files"),
        ("research/no_such_dir/*.py", "matched 0 files"),
    ):
        with pytest.raises((ValidationError, ValueError), match=exc_substr):
            pack_bundle(repo, extra_includes=(empty_inc,))

    # Single file dropped by --bundle-exclude also fails fast (0 files matched).
    with pytest.raises(ValidationError, match="matched 0 files"):
        pack_bundle(
            repo,
            exclude_globs=("*.vpack",),
            extra_includes=("research/foo/index.vpack",),
        )

    # 5. Security bounds preserved for globs too (traversal, symlink escape, size cap).
    with pytest.raises(BundleSecurityError):
        pack_bundle(repo, extra_includes=("../outside/*.py",))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "leak.py").write_text("SECRET\n", encoding="utf-8")
    os.symlink(str(outside), repo / "research" / "escape_link")
    with pytest.raises(BundleSecurityError):
        pack_bundle(repo, extra_includes=("research/escape_link/*.py",))
    with pytest.raises(BundleTooLargeError):
        pack_bundle(
            repo,
            extra_includes=("research/foo/sub",),
            max_uncompressed_bytes=4,
        )

    # 6. CLI `submit --sync bundle --include research/empty_dir` exits non-zero (2) cleanly!
    class _StubClient:
        def upload_bundle(self, *_a: Any, **_k: Any) -> dict[str, Any]:
            raise AssertionError("empty --include must fail before uploading bundle")

        def submit_job(self, *_a: Any, **_k: Any) -> Any:
            raise AssertionError("empty --include must fail before submitting job")

    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: _StubClient())
    rc = cli.main(
        [
            "submit",
            "--sync",
            "bundle",
            "--cwd",
            str(repo),
            "--include",
            "research/empty_dir",
            "--",
            "echo",
            "hi",
        ]
    )
    assert rc == 2
    assert "matched 0 files" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Item 4: swap_delta_mib <= 0 masking vm_swapouts_delta > 0
# ---------------------------------------------------------------------------


def test_item4_vm_swapouts_delta_fails_clean_swap_symmetrically(tmp_path: Path) -> None:
    """vm_swapouts_delta > 0 fails valid_row61, paired_valid, and headroom_ok even when
    concurrent swap frees make net swap_delta_mib <= 0 (or negative), while preserving
    backward compatibility for vm_swapouts_delta == 0 or None."""
    # 1. Negative or zero swap_delta_mib with vm_swapouts_delta > 0 fails ALL timed gates!
    for swap_delta in (-24.5, 0.0):
        for qmode in ("strict", "paired", "headroom", "none"):
            rec = JobReceipt(
                job_id=f"j-{qmode}-{swap_delta}",
                state="succeeded",
                exit_code=0,
                quiesce_mode=qmode,
                swap_delta_mib=swap_delta,
                vm_swapouts_delta=3,
                quiescence_contenders_start=0,
                agx_util_start_pct=0.5,
                gpu_cltm_frac=0.0,
            )
            assert compute_valid_row61(rec) is False
            assess = assess_launch_and_timing(rec)
            assert assess["paired_valid"] is False
            assert assess["suitable_for"]["paired"] is False
            assert assess["suitable_for"]["headroom"] is False
            assert assess["suitable_for"]["strict_row61"] is False
            assert assess["suitable_for"]["untimed"] is True
            assert "vm_swapouts(+3)" in assess["reasons"]
            if qmode in ("strict", "paired", "headroom"):
                assert assess["timing_grade"] == "throttled"
            else:
                assert assess["timing_grade"] == "mild_noise"

    # 2. Also works when vm_swapouts_delta is supplied via receipt dict extra.
    dict_rec = {
        "job_id": "j-extra",
        "state": "succeeded",
        "exit_code": 0,
        "quiesce_mode": "strict",
        "swap_delta_mib": -4.0,
        "extra": {"vm_swapouts_delta": 2},
    }
    assert compute_valid_row61(dict_rec) is False
    dict_assess = assess_launch_and_timing(dict_rec)
    assert dict_assess["paired_valid"] is False
    assert dict_assess["suitable_for"]["headroom"] is False
    assert "vm_swapouts(+2)" in dict_assess["reasons"]

    # 3. Positive / legacy backward-compatibility controls: vm_swapouts_delta == 0 or None passes!
    for swapouts in (0, None):
        clean_rec = JobReceipt(
            job_id=f"j-clean-{swapouts}",
            state="succeeded",
            exit_code=0,
            quiesce_mode="strict",
            swap_delta_mib=-8.0,
            vm_swapouts_delta=swapouts,
            quiescence_contenders_start=0,
            agx_util_start_pct=0.5,
            gpu_cltm_frac=0.0,
        )
        assert compute_valid_row61(clean_rec) is True
        clean_assess = assess_launch_and_timing(clean_rec)
        assert clean_assess["timing_grade"] == "clean"
        assert clean_assess["paired_valid"] is True
        assert clean_assess["suitable_for"]["headroom"] is True
        assert clean_assess["suitable_for"]["strict_row61"] is True

    # 4. WorkerAgent._assemble_receipt end-to-end: negative net swap_delta_mib with positive
    #    vm_swapouts_delta fails valid_row61/paired_valid/headroom AND flags >5x est_sec_overrun,
    #    and cli._format_receipt_text displays vm_swapouts_delta + est_sec_overrun_warning.
    class _NoopClient:
        pass

    agent = WorkerAgent(
        _NoopClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "agent_state",
            legacy_gpu_lock_path=None,
            auto_scan_weights=False,
        ),
    )
    from fast_worker.executor import ExecutionReceipt

    job = JobRecord(
        job_id="j-agent-swapouts",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce="paired",
            est_sec=30.0,
        ),
        state=JobState.RUNNING,
        attempts=1,
        fencing_token=1,
    )
    entry = _ActiveJob(job=job, fencing_token=1, lease_until=99999.0)
    exec_rec = ExecutionReceipt(
        job_id=job.job_id,
        state="succeeded",
        exit_code=0,
        started_at=100.0,
        finished_at=400.0,
        duration_s=300.0,  # 10x declared est_sec=30s -> triggers est_sec_overrun!
        exec_duration_s=300.0,
    )
    receipt = agent._assemble_receipt(
        entry=entry,
        exec_receipt=exec_rec,
        state="succeeded",
        exit_code=0,
        failure_reason=None,
        pre_sample=HostBurdenSample(
            timestamp=100.0,
            swap_used_mib=512.0,
            vm_swapouts=40,
            agx_device_util_pct=0.2,
            gpu_cltm_clamped_frac=0.0,
            thermal_state="nominal",
        ),
        post_sample=HostBurdenSample(
            timestamp=400.0,
            swap_used_mib=480.0,  # net -32 MiB!
            vm_swapouts=45,  # +5 active swapouts!
            agx_device_util_pct=0.2,
            gpu_cltm_clamped_frac=0.0,
            thermal_state="nominal",
        ),
        pre_contenders=0,
        artifact_names=[],
        pinned_cores=None,
    )
    assert receipt.swap_delta_mib == pytest.approx(-32.0)
    assert receipt.vm_swapouts_delta == 5
    assert receipt.valid_row61 is False
    assert receipt.extra["paired_valid"] is False
    assert receipt.extra["timing_grade"] == "throttled"
    assert receipt.extra["launch_assessment"]["suitable_for"]["headroom"] is False
    assert "vm_swapouts(+5)" in receipt.extra["launch_assessment"]["reasons"]
    assert receipt.extra["est_sec_overrun"]["ratio"] == pytest.approx(10.0)

    rendered = cli._format_receipt_text(receipt.to_dict())
    assert "vm_swapouts_delta: 5" in rendered
    assert "est_sec_overrun_warning:" in rendered


# ---------------------------------------------------------------------------
# Round-2 Blind-Review Regression Tests (P0-1, P0-2, P1-1..P1-5, P2-1..P2-3, NIT-1)
# ---------------------------------------------------------------------------


def test_p0_1_include_blocks_hard_excluded_dirs_and_secrets_unconditionally(
    tmp_path: Path,
) -> None:
    """P0-1: --include never packs _HARD_EXCLUDED_DIRS (.git/.venv/venv/.lake) or
    _NEVER_UNIGNORE_SECRET_GLOBS (.env, *.key, id_rsa*, credentials.json, .netrc, etc.)
    via literals, globs, directory walks, nested .gitignore !negations, or symlinks."""
    repo = tmp_path / "repo_sec"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "ok.py").write_text("OK = 1\n", encoding="utf-8")

    # Hard-excluded VCS / virtualenv / Lean dirs
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
    (repo / "venv" / "bin").mkdir(parents=True)
    (repo / "venv" / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (repo / "research" / "proj" / ".lake" / "build").mkdir(parents=True)
    (repo / "research" / "proj" / ".lake" / "build" / "a.olean").write_bytes(b"OL")

    # Secrets at root and inside research/, plus hostile .gitignore trying to unignore them
    (repo / ".env").write_text("TOP_SECRET=1\n", encoding="utf-8")
    (repo / "research" / ".gitignore").write_text(
        "!server.key\n!.env\n!credentials.json\n", encoding="utf-8"
    )
    (repo / "research" / "keep.py").write_text("KEEP = 1\n", encoding="utf-8")
    (repo / "research" / ".env").write_text("RES_SECRET=1\n", encoding="utf-8")
    (repo / "research" / "server.key").write_text("PRIVATE KEY\n", encoding="utf-8")
    (repo / "research" / "id_rsa").write_text("SSH KEY\n", encoding="utf-8")
    (repo / "research" / "id_rsa.pub").write_text("SSH PUB\n", encoding="utf-8")
    (repo / "research" / "credentials.json").write_text('{"secret":"x"}\n', encoding="utf-8")
    (repo / "research" / ".netrc").write_text("machine ex login a password b\n", encoding="utf-8")
    (repo / "research" / "tls.pem").write_text("CERT\n", encoding="utf-8")
    os.symlink("../.env", repo / "research" / "link_to_env.py")
    os.symlink("../.git/config", repo / "research" / "link_to_git.py")

    # 1. Direct & glob includes intersecting _HARD_EXCLUDED_DIRS -> BundleSecurityError
    for bad_vcs in (
        ".git",
        ".git/*",
        ".git/**",
        ".git/config",
        ".venv",
        ".venv/pyvenv.cfg",
        "venv/**",
        "research/proj/.lake",
        "research/proj/.lake/**",
    ):
        with pytest.raises(BundleSecurityError):
            pack_bundle(repo, extra_includes=(bad_vcs,))

    # 2. Direct literal secret includes, secret symlinks, and secret-only globs -> BundleSecurityError
    for bad_secret in (
        ".env",
        "research/.env",
        "research/server.key",
        "research/id_rsa",
        "research/id_rsa.pub",
        "research/credentials.json",
        "research/.netrc",
        "research/tls.pem",
        "research/link_to_env.py",
        "research/link_to_git.py",
        "research/*.key",
    ):
        with pytest.raises(BundleSecurityError):
            pack_bundle(repo, extra_includes=(bad_secret,))

    # 3. Literal dir --include research and glob --include 'research/**' pack keep.py ONLY
    #    and NEVER leak any secret, forbidden symlink, or .lake build artifact!
    for inc in ("research", "research/**"):
        raw, _ = pack_bundle(repo, extra_includes=(inc,))
        out = tmp_path / f"out_{inc.replace('/', '_').replace('*', 'star')}"
        unpack_bundle(raw, out)
        assert (out / "research" / "keep.py").exists()
        for forbidden in (
            "research/.env",
            "research/server.key",
            "research/id_rsa",
            "research/id_rsa.pub",
            "research/credentials.json",
            "research/.netrc",
            "research/tls.pem",
            "research/link_to_env.py",
            "research/link_to_git.py",
            "research/proj/.lake/build/a.olean",
        ):
            assert not (out / forbidden).exists(), f"{forbidden} leaked via --include {inc!r}"


def test_p0_2_agent_cltm_multislice_idle_cap_clears_reservation_and_yields_without_livelock(
    tmp_path: Path,
) -> None:
    """P0-2: Real WorkerAgent + StateStore with strict_quiesce_wait_sec < strict_reserve_max_idle_sec
    under persistent GPU CLTM cooldown (assessment='pressured') accumulates idle wait across
    re-entries, overrides PRESSURED->CONTENDED_EXTERNAL on idle-cap yield, clears
    reserved_strict_job_id, installs strict_yield_until, and lets short jobs run without
    CLTM livelock or SIGSTOP/SIGCONT thrash."""
    import threading
    import time
    import types

    from fast_worker.executor import ExecutionReceipt
    from fast_worker.protocol import LeaseHeartbeatResult
    from fast_worker.telemetry import HostHardwareProfile

    store = StateStore(tmp_path / "p0_2_cltm.db")

    class _FakeHandle:
        def __init__(self, job_id: str) -> None:
            self.job_id = job_id
            self.pid = 4242
            self.pgid = 4242
            self.is_running = True
            self.is_paused = False
            self.is_demoted = False
            self.plan = types.SimpleNamespace(
                backend="none",
                core_tier_applied="auto",
                preexec_affinity=None,
            )
            self.pause_count = 0
            self.paused_sec = 0.0
            self.paused_gpu_uma_mib = 0.0
            self.peak_rss_mib = 128.0
            self.peak_phys_footprint_mib = 128.0
            self.done = threading.Event()
            self.started_at = time.time()

        def pause(self) -> bool:
            if not self.is_running or self.is_paused:
                return False
            self.is_paused = True
            self.pause_count += 1
            return True

        def resume(self) -> bool:
            if not self.is_running or not self.is_paused:
                return False
            self.is_paused = False
            return True

        def finish(self) -> None:
            self.is_paused = False
            self.is_running = False
            self.done.set()

        def terminate(self, **_kw: Any) -> None:
            self.finish()

        def kill(self) -> None:
            self.finish()

        def wait(self, timeout: float | None = None) -> ExecutionReceipt:
            self.done.wait(timeout=timeout)
            self.is_running = False
            now_t = time.time()
            return ExecutionReceipt(
                job_id=self.job_id,
                state="succeeded",
                exit_code=0,
                started_at=self.started_at,
                finished_at=now_t,
                duration_s=max(0.01, now_t - self.started_at),
                exec_duration_s=max(0.01, now_t - self.started_at),
            )

    class _FakeExecutor:
        def __init__(self) -> None:
            self.handles: dict[str, _FakeHandle] = {}
            self.lock = threading.Lock()

        def launch(self, job: JobRecord, **_kw: Any) -> _FakeHandle:
            h = _FakeHandle(job.job_id)
            with self.lock:
                self.handles[job.job_id] = h
            return h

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
            lease_ttl_sec: float = 30.0,
            telemetry: NodeTelemetry | None = None,
            **_kw: Any,
        ) -> Any:
            return store.claim_next_job(
                node_id, lease_ttl_sec=lease_ttl_sec, telemetry=telemetry
            )

        def heartbeat_job(
            self,
            job_id: str,
            node_id: str,
            fencing_token: int,
            *,
            lease_ttl_sec: float = 30.0,
            **kw: Any,
        ) -> LeaseHeartbeatResult:
            raw = store.renew_lease(
                job_id, node_id, fencing_token, lease_ttl_sec=lease_ttl_sec, **kw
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
            receipt: Any = None,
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

    class _ControllableProbe:
        def __init__(self) -> None:
            self.gpu_cltm = 0.0
            self.thermal = "nominal"

        def probe_hardware(self) -> HostHardwareProfile:
            return HostHardwareProfile(
                hostname="m4-p0-2",
                node_id="m4-p0-2",
                os="darwin",
                arch="arm64",
                chip_family="m4_pro",
                brand="Apple M4 Pro",
                hw_model="Mac16,7",
                gpu_family="Apple9",
                mem_gb=48.0,
                cpu_cores=14,
                perf_cores=10,
                eff_cores=4,
                has_eff_cores=True,
                gpu_cores=20,
                ane_cores=16,
                has_nax=False,
                os_version="26.0",
            )

        def sample_burden(self) -> HostBurdenSample:
            return HostBurdenSample(
                timestamp=time.time(),
                free_uma_gb=32.0,
                total_mem_gb=48.0,
                swap_used_mib=0.0,
                swap_total_mib=4096.0,
                swap_free_mib=4096.0,
                swap_delta_10s_mib=0.0,
                vm_pressure="normal",
                thermal_state=self.thermal,
                agx_device_util_pct=0.2,
                gpu_cltm_clamped_frac=self.gpu_cltm,
            )

        def list_processes(self) -> list[Any]:
            return []

        def sample(self) -> HostBurdenSample:
            return self.sample_burden()

    probe = _ControllableProbe()
    fake_exec = _FakeExecutor()
    agent = WorkerAgent(
        _StoreClient(),  # type: ignore[arg-type]
        AgentConfig(
            state_dir=tmp_path / "agent_p0_2",
            node_id="m4-p0-2",
            legacy_gpu_lock_path=None,
            burden_interval_sec=0.05,
            claim_poll_sec=0.02,
            strict_drain_timeout_sec=5.0,
            strict_quiesce_wait_sec=0.05,  # Shorter than strict_reserve_max_idle_sec=0.16!
            auto_scan_weights=False,
        ),
        probe=probe,  # type: ignore[arg-type]
        executor=fake_exec,  # type: ignore[arg-type]
    )
    agent.start()
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and store.get_node("m4-p0-2") is None:
            time.sleep(0.01)
        store.update_node_config(
            "m4-p0-2",
            {
                "strict_reserve_max_idle_sec": 0.16,
                "strict_reserve_yield_sec": 60.0,
                "strict_reserve_yield_max_est_sec": 120.0,
            },
        )
        with agent._state_lock:
            agent._node_config.strict_reserve_max_idle_sec = 0.16
            agent._node_config.strict_reserve_yield_sec = 60.0
            agent._node_config.strict_reserve_yield_max_est_sec = 120.0

        # 1. Start a pausable background CPU job.
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "bg.py"], est_sec=60.0, pausable=True, mem_gb=1.0
            ),
            job_id="cpu-bg",
        )
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and "cpu-bg" not in fake_exec.handles:
            time.sleep(0.01)
        assert "cpu-bg" in fake_exec.handles

        # 2. Turn on persistent CLTM cooldown (assessment='pressured') + enqueue strict + short CPU!
        probe.thermal = "fair"
        probe.gpu_cltm = 0.90
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "strict.py"], quiesce="strict", est_sec=180.0, mem_gb=2.0
            ),
            job_id="strict-cltm",
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "short.py"], est_sec=20.0, mem_gb=1.0
            ),
            job_id="short-cpu",
        )

        # 3. Within < 3s, cumulative multi-slice idle wait hits 0.16s, overrides PRESSURED ->
        #    CONTENDED_EXTERNAL, clears reserved_strict_job_id, installs strict_yield_until,
        #    resumes cpu-bg, and admits short-cpu!
        deadline = time.monotonic() + 3.5
        while time.monotonic() < deadline:
            n = store.get_node("m4-p0-2")
            if (
                "short-cpu" in fake_exec.handles
                and n is not None
                and n.reserved_strict_job_id is None
                and n.strict_yield_until is not None
            ):
                break
            time.sleep(0.02)

        assert "short-cpu" in fake_exec.handles, "short-cpu remained starved under CLTM!"
        node_after = store.get_node("m4-p0-2")
        assert node_after is not None
        assert node_after.reserved_strict_job_id is None
        assert node_after.strict_yield_until is not None
        assert node_after.strict_yield_job_id == "strict-cltm"
        assert store.get_job("strict-cltm").state == JobState.QUEUED

        # 4. Verify zero SIGSTOP/SIGCONT thrash during the yield window!
        bg_handle = fake_exec.handles["cpu-bg"]
        assert bg_handle.is_paused is False
        pauses_after_yield = bg_handle.pause_count
        time.sleep(0.18)
        assert bg_handle.pause_count == pauses_after_yield
        assert bg_handle.is_paused is False

        # Clean up handles before stopping agent.
        for h in list(fake_exec.handles.values()):
            h.finish()
    finally:
        agent.stop()
        store.close()

    # 5. Also verify store.heartbeat_node directly clears an idle-expired strict reservation
    #    and installs strict_yield_until when CONTENDED_EXTERNAL arrives after max_idle!
    store2 = StateStore(tmp_path / "p0_2_hb.db")
    try:
        t0 = 3000.0
        cfg2 = NodeConfig(
            strict_reserve_max_idle_sec=60.0,
            strict_reserve_yield_sec=90.0,
        )
        store2.register_node("m4-hb", _m4_pro_caps(), config=cfg2, now=t0)
        store2.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "bg.py"], est_sec=60.0),
            job_id="bg-1",
            now=t0,
        )
        c_bg = store2.claim_next_job("m4-hb", now=t0)
        assert c_bg.job is not None
        store2.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "b.py"], quiesce="strict", est_sec=180.0),
            job_id="strict-hb",
            now=t0 + 1.0,
        )
        d = store2.claim_next_job("m4-hb", now=t0 + 2.0)
        assert d.needs_strict_drain is True and d.reserved_job_id == "strict-hb"
        store2.complete_job(
            "bg-1", "m4-hb", c_bg.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=t0 + 5.0
        )
        # First idle heartbeat starts settling timer (0s elapsed -> keeps reservation).
        idle_hb = NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=32.0,
            active_jobs=0,
            sampled_at=t0 + 10.0,
        )
        n1 = store2.heartbeat_node("m4-hb", idle_hb, now=t0 + 10.0)
        assert n1.reserved_strict_job_id == "strict-hb"
        assert n1.strict_settling_since == pytest.approx(t0 + 10.0)
        # CONTENDED_EXTERNAL heartbeat at +65s (>= 60s max_idle) clears reservation + sets yield!
        cont_hb = NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            active_jobs=0,
            gpu_cltm_frac=0.90,
            sampled_at=t0 + 75.0,
        )
        n2 = store2.heartbeat_node("m4-hb", cont_hb, now=t0 + 75.0)
        assert n2.reserved_strict_job_id is None
        assert n2.strict_yield_until == pytest.approx(t0 + 165.0)
        assert n2.strict_yield_job_id == "strict-hb"
    finally:
        store2.close()


def test_p1_1_active_yield_blocks_long_jobs_even_alongside_running_short_job(
    tmp_path: Path,
) -> None:
    """P1-1: During an active strict-yield window, long jobs (> strict_reserve_yield_max_est_sec)
    are NEVER admitted — even while a short CPU job is already running on the node."""
    store = StateStore(tmp_path / "p1_1.db")
    try:
        t0 = 4000.0
        cfg = NodeConfig(
            strict_reserve_max_idle_sec=30.0,
            strict_reserve_yield_sec=90.0,
            strict_reserve_yield_max_est_sec=120.0,
        )
        cltm_tel = NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=32.0,
            agx_util_pct=0.2,
            gpu_cltm_frac=0.85,
            thermal_state="fair",
            vm_pressure="normal",
            external_contenders=0,
            sampled_at=t0,
        )
        store.register_node("m4-pro", _m4_pro_caps(), config=cfg, telemetry=cltm_tel, now=t0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict.py"],
                quiesce="strict",
                priority=-5,
                est_sec=180.0,
            ),
            job_id="strict-1",
            now=t0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "short_cpu.py"], est_sec=30.0),
            job_id="short-cpu",
            now=t0 + 1.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "long_gpu.py"], est_sec=3600.0, est_sec_auto=False
            ),
            job_id="long-gpu",
            now=t0 + 2.0,
        )

        # Enter strict_settling, then expire at t0+35 -> installs yield & admits short-cpu!
        c1 = store.claim_next_job("m4-pro", now=t0 + 3.0, telemetry=cltm_tel)
        assert c1.job is None and (c1.reason or "").startswith("strict_settling:")
        c2 = store.claim_next_job("m4-pro", now=t0 + 35.0, telemetry=cltm_tel)
        assert c2.job is not None and c2.job.job_id == "short-cpu"
        assert store.get_node("m4-pro").strict_yield_until == pytest.approx(t0 + 125.0)

        # Now short-cpu is running (unpaused_active_on_node non-empty!) and GPU slot is free.
        # Even with a clean non-pressured telemetry, long-gpu (3600s > 120s) MUST NOT slip in!
        busy_tel = NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=30.0,
            agx_util_pct=0.2,
            gpu_cltm_frac=0.0,
            external_contenders=0,
            active_jobs=1,
            sampled_at=t0 + 40.0,
        )
        c3 = store.claim_next_job("m4-pro", now=t0 + 40.0, telemetry=busy_tel)
        assert c3.job is None
        assert c3.needs_strict_drain is False
        assert store.get_job("long-gpu").state == JobState.QUEUED

        # A genuinely short GPU job (30s <= 120s) IS admitted during the yield window!
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "short_gpu.py"], est_sec=30.0, est_sec_auto=False
            ),
            job_id="short-gpu",
            now=t0 + 41.0,
        )
        c4 = store.claim_next_job("m4-pro", now=t0 + 42.0, telemetry=busy_tel)
        assert c4.job is not None and c4.job.job_id == "short-gpu"
        assert store.get_job("long-gpu").state == JobState.QUEUED
    finally:
        store.close()


def test_p1_2_stale_strict_settling_since_cleared_across_jobs_cancel_claim_and_reregister(
    tmp_path: Path,
) -> None:
    """P1-2: strict_settling_job_id scopes strict_settling_since to a single job and clears on
    cancel, sibling claim, job switch, and register_node; stats readonly handles legacy DBs."""
    import sqlite3

    from fast_worker import stats as fw_stats

    store = StateStore(tmp_path / "p1_2.db")
    try:
        t0 = 5000.0
        cfg = NodeConfig(strict_reserve_max_idle_sec=60.0, strict_reserve_yield_sec=90.0)
        agx_tel = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            agx_util_pct=14.0,
            external_contenders=0,
            sampled_at=t0,
        )
        clean_tel = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            agx_util_pct=0.2,
            external_contenders=0,
            sampled_at=t0,
        )
        store.register_node("m4-pro", _m4_pro_caps(), config=cfg, telemetry=agx_tel, now=t0)
        store.register_node("m5-sib", _m4_pro_caps(), config=cfg, telemetry=clean_tel, now=t0)

        # Case 1: cancel strict-A clears strict_settling_since/job_id so strict-B gets a fresh timer.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "a.py"], quiesce="strict", est_sec=120.0
            ),
            job_id="strict-A",
            now=t0,
        )
        c_settle = store.claim_next_job("m4-pro", now=t0 + 10.0, telemetry=agx_tel)
        assert (c_settle.reason or "").startswith("strict_settling:")
        n_a = store.get_node("m4-pro")
        assert n_a.strict_settling_since == pytest.approx(t0 + 10.0)
        assert n_a.strict_settling_job_id == "strict-A"

        store.cancel_job("strict-A", now=t0 + 50.0)
        n_after_cancel = store.get_node("m4-pro")
        assert n_after_cancel.strict_settling_since is None
        assert n_after_cancel.strict_settling_job_id is None

        # Submit brand-new strict-B at t0+100 (+ short job): must start fresh settling (NOT expire!)
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "b.py"],
                quiesce="strict",
                priority=-5,
                est_sec=120.0,
            ),
            job_id="strict-B",
            now=t0 + 100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "s.py"], est_sec=20.0),
            job_id="short-1",
            now=t0 + 100.0,
        )
        c_b = store.claim_next_job("m4-pro", now=t0 + 101.0, telemetry=agx_tel)
        assert c_b.job is None and (c_b.reason or "").startswith("strict_settling:")
        n_b = store.get_node("m4-pro")
        assert n_b.strict_settling_job_id == "strict-B"
        assert n_b.strict_settling_since == pytest.approx(t0 + 101.0)

        # Case 2: sibling node claims strict-B -> clears m4-pro's settling timer!
        c_sib = store.claim_next_job("m5-sib", now=t0 + 105.0, telemetry=clean_tel)
        assert c_sib.job is not None and c_sib.job.job_id == "strict-B"
        n_after_sib = store.get_node("m4-pro")
        assert n_after_sib.strict_settling_since is None
        assert n_after_sib.strict_settling_job_id is None

        # Case 3: register_node clears stale settling timer.
        store.cancel_job("short-1", now=t0 + 109.0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "c.py"], quiesce="strict", est_sec=120.0
            ),
            job_id="strict-C",
            now=t0 + 110.0,
        )
        store.claim_next_job("m4-pro", now=t0 + 111.0, telemetry=agx_tel)
        assert store.get_node("m4-pro").strict_settling_job_id == "strict-C"
        store.register_node("m4-pro", _m4_pro_caps(), config=cfg, telemetry=agx_tel, now=t0 + 120.0)
        n_rereg = store.get_node("m4-pro")
        assert n_rereg.strict_settling_since is None
        assert n_rereg.strict_settling_job_id is None

        # Case 4: higher-priority strict-D supersedes strict-C without inheriting strict-C's age!
        store.claim_next_job("m4-pro", now=t0 + 121.0, telemetry=agx_tel)
        assert store.get_node("m4-pro").strict_settling_job_id == "strict-C"
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "d.py"],
                quiesce="strict",
                priority=-10,
                est_sec=120.0,
            ),
            job_id="strict-D",
            now=t0 + 190.0,
        )
        c_d = store.claim_next_job("m4-pro", now=t0 + 191.0, telemetry=agx_tel)
        assert c_d.job is None and (c_d.reason or "").startswith("strict_settling:")
        n_d = store.get_node("m4-pro")
        assert n_d.strict_settling_job_id == "strict-D"
        assert n_d.strict_settling_since == pytest.approx(t0 + 191.0)
    finally:
        store.close()

    # Case 5: stats._row_to_node_readonly legacy DB fallback without strict_settling_job_id column
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE nodes (
            node_id TEXT, status TEXT, caps_json TEXT, telemetry_json TEXT, config_json TEXT,
            registered_at REAL, last_heartbeat_at REAL, reserved_strict_job_id TEXT,
            reserved_strict_since REAL, strict_yield_until REAL, strict_yield_job_id TEXT,
            strict_settling_since REAL
        )
        """
    )
    conn.execute(
        "INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "legacy-n",
            "online",
            json.dumps(_m4_pro_caps().to_dict()),
            json.dumps(NodeTelemetry().to_dict()),
            json.dumps(NodeConfig().to_dict()),
            1.0,
            2.0,
            None,
            None,
            None,
            None,
            10.0,
        ),
    )
    row = conn.execute("SELECT * FROM nodes").fetchone()
    legacy_node = fw_stats._row_to_node_readonly(row)
    assert legacy_node.strict_settling_since == pytest.approx(10.0)
    assert legacy_node.strict_settling_job_id is None
    conn.close()


def test_p1_3_expired_reservation_with_paused_cpu_and_no_short_job_installs_yield_without_rereserve(
    tmp_path: Path,
) -> None:
    """P1-3: An expired idle reservation with a paused CPU job and no queued short job clears
    reserved_strict_job_id and installs strict_yield_until cleanly in one transaction without
    immediately re-reserving the same strict job."""
    store = StateStore(tmp_path / "p1_3.db")
    try:
        t0 = 6000.0
        cfg = NodeConfig(
            strict_reserve_max_idle_sec=60.0,
            strict_reserve_yield_sec=90.0,
            strict_reserve_yield_max_est_sec=120.0,
        )
        cltm_tel = NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=32.0,
            agx_util_pct=0.2,
            gpu_cltm_frac=0.90,
            thermal_state="fair",
            vm_pressure="normal",
            external_contenders=0,
            sampled_at=t0,
        )
        store.register_node("m4-pro", _m4_pro_caps(), config=cfg, telemetry=cltm_tel, now=t0)

        # Start pausable CPU job, reserve strict-1 while it is active, then pause cpu-paused
        # (matching real agent strict-drain pause sequence) so strict_settling_since starts at t0+3.
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "cpu.py"], est_sec=60.0, pausable=True),
            job_id="cpu-paused",
            now=t0,
        )
        c_cpu = store.claim_next_job("m4-pro", now=t0)
        assert c_cpu.job is not None
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "strict.py"], quiesce="strict", est_sec=180.0
            ),
            job_id="strict-1",
            now=t0 + 1.0,
        )
        d_res = store.claim_next_job("m4-pro", now=t0 + 2.0, telemetry=cltm_tel)
        assert d_res.needs_strict_drain is True and d_res.reserved_job_id == "strict-1"
        store.renew_lease(
            "cpu-paused",
            "m4-pro",
            c_cpu.job.fencing_token,
            paused=True,
            phase="paused",
            now=t0 + 2.5,
        )
        # Next tick while cpu-paused is paused starts the idle strict_settling_since clock.
        d_idle = store.claim_next_job("m4-pro", now=t0 + 3.0, telemetry=cltm_tel)
        assert d_idle.needs_strict_drain is True and d_idle.reserved_job_id == "strict-1"
        n_res = store.get_node("m4-pro")
        assert n_res.strict_settling_since == pytest.approx(t0 + 3.0)
        assert n_res.strict_settling_job_id == "strict-1"

        # Advance past max_idle=60s with NO short job queued and cpu-paused still paused!
        c_exp = store.claim_next_job("m4-pro", now=t0 + 70.0, telemetry=cltm_tel)
        assert c_exp.job is None
        assert c_exp.needs_strict_drain is False
        n_exp = store.get_node("m4-pro")
        assert n_exp.reserved_strict_job_id is None
        assert n_exp.strict_yield_until == pytest.approx(t0 + 160.0)
        assert n_exp.strict_yield_job_id == "strict-1"

        # A short job arriving 5s later is admitted immediately without re-reserving strict-1!
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "short.py"], est_sec=20.0),
            job_id="short-after",
            now=t0 + 75.0,
        )
        c_short = store.claim_next_job("m4-pro", now=t0 + 76.0, telemetry=cltm_tel)
        assert c_short.job is not None and c_short.job.job_id == "short-after"
    finally:
        store.close()


def test_p1_4_glob_include_segment_depth_extra_exclude_dirs_and_nested_gitignore(
    tmp_path: Path,
) -> None:
    """P1-4: Segment-aware globs keep '*' within one segment (only '**' spans depth), prune
    _EXTRA_INCLUDE_EXCLUDE_DIRS unless literally named, and enforce nested .gitignore rules."""
    repo = tmp_path / "repo_glob"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "base.py").write_text("B = 1\n", encoding="utf-8")
    (repo / ".gitignore").write_text("research/\n*.npy\n", encoding="utf-8")

    (repo / "research").mkdir()
    (repo / "research" / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (repo / "research" / "top.py").write_text("TOP = 1\n", encoding="utf-8")
    (repo / "research" / "ignored.py").write_text("IGN = 1\n", encoding="utf-8")
    (repo / "research" / "nested").mkdir()
    (repo / "research" / "nested" / "deep.py").write_text("DEEP = 1\n", encoding="utf-8")
    (repo / "research" / "nested" / "ignored.py").write_text("IGN2 = 1\n", encoding="utf-8")

    for ex_dir in ("build", "node_modules", "__pycache__", "target"):
        (repo / "research" / ex_dir).mkdir()
        (repo / "research" / ex_dir / "gen.py").write_text("GEN = 1\n", encoding="utf-8")

    (repo / "research" / "foo" / "sub").mkdir(parents=True)
    (repo / "research" / "foo" / "top.npy").write_bytes(b"NPY_TOP")
    (repo / "research" / "foo" / "sub" / "deep.npy").write_bytes(b"NPY_DEEP")

    # 1. Single-star 'research/*.py' matches research/top.py ONLY (NOT nested/deep.py, NOT ignored.py, NOT build/)
    raw1, _ = pack_bundle(repo, extra_includes=("research/*.py",))
    out1 = tmp_path / "out_single_star"
    unpack_bundle(raw1, out1)
    assert (out1 / "research" / "top.py").exists()
    assert not (out1 / "research" / "nested" / "deep.py").exists()
    assert not (out1 / "research" / "ignored.py").exists()
    assert not (out1 / "research" / "build" / "gen.py").exists()

    # 2. Double-star 'research/**/*.py' spans depth, STILL prunes _EXTRA_INCLUDE_EXCLUDE_DIRS,
    #    and STILL enforces nested research/.gitignore (ignored.py excluded)!
    raw2, _ = pack_bundle(repo, extra_includes=("research/**/*.py",))
    out2 = tmp_path / "out_double_star"
    unpack_bundle(raw2, out2)
    assert (out2 / "research" / "top.py").exists()
    assert (out2 / "research" / "nested" / "deep.py").exists()
    assert not (out2 / "research" / "ignored.py").exists()
    assert not (out2 / "research" / "nested" / "ignored.py").exists()
    for ex_dir in ("build", "node_modules", "__pycache__", "target"):
        assert not (out2 / "research" / ex_dir / "gen.py").exists(), f"{ex_dir}/ leaked!"

    # 3. Explicitly naming 'build' in static path segments ('research/build/*.py') works!
    raw3, _ = pack_bundle(repo, extra_includes=("research/build/*.py",))
    out3 = tmp_path / "out_explicit_build"
    unpack_bundle(raw3, out3)
    assert (out3 / "research" / "build" / "gen.py").exists()

    # 4. Single-star explicit extension glob 'research/foo/*.npy' includes top.npy ONLY!
    raw4, _ = pack_bundle(repo, extra_includes=("research/foo/*.npy",))
    out4 = tmp_path / "out_npy_depth"
    unpack_bundle(raw4, out4)
    assert (out4 / "research" / "foo" / "top.npy").exists()
    assert not (out4 / "research" / "foo" / "sub" / "deep.npy").exists()


def test_p1_5_observer_redacts_calibrated_from_fields() -> None:
    """P1-5: JobSpec.to_dict(observer=True) scrubs home paths & secrets from
    est_sec_calibrated_from and mem_gb_calibrated_from while preserving raw values for worker."""
    spec = JobSpec.from_profile(
        Profile.GPU,
        ["python", "train.py"],
        est_sec=300.0,
        mem_gb=12.0,
        est_sec_calibrated_from="label:/home/alice/secret_exp token=super_secret_tok_999 (n=3)",
        mem_gb_calibrated_from="label:Bearer topsecret_bearer_xyz /home/alice/run (n=4)",
    )
    raw_d = spec.to_dict(observer=False)
    assert "super_secret_tok_999" in raw_d["est_sec_calibrated_from"]
    assert "topsecret_bearer_xyz" in raw_d["mem_gb_calibrated_from"]

    obs_d = spec.to_dict(observer=True)
    assert "super_secret_tok_999" not in obs_d["est_sec_calibrated_from"]
    assert "/home/alice" not in obs_d["est_sec_calibrated_from"]
    assert "<redacted>" in obs_d["est_sec_calibrated_from"]
    assert "topsecret_bearer_xyz" not in obs_d["mem_gb_calibrated_from"]
    assert "/home/alice" not in obs_d["mem_gb_calibrated_from"]
    assert "<redacted>" in obs_d["mem_gb_calibrated_from"]


def test_p2_1_tune_job_est_sec_clears_stale_calibration_metadata(tmp_path: Path) -> None:
    """P2-1: Updating est_sec via store.tune_job clears est_sec_declared,
    est_sec_calibrated_from, and sets est_sec_auto=False."""
    store = StateStore(tmp_path / "p2_1.db")
    try:
        store.register_node("m4-pro", _m4_pro_caps(), now=100.0)
        # Seed a completed >5x overrun job so the next submission is overrun-calibrated.
        h1 = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval.py"],
                label="eval-cal-tune",
                est_sec=120.0,
                est_sec_auto=False,
            ),
            job_id="j-hist",
            now=100.0,
        )
        c_h1 = store.claim_next_job("m4-pro", now=100.0)
        assert c_h1.job is not None and c_h1.job.job_id == h1.job_id
        store.complete_job(
            "j-hist",
            "m4-pro",
            c_h1.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=1900.0,  # 1800s = 15x declared 120s
        )
        j = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval.py"],
                label="eval-cal-tune",
                est_sec=120.0,
                est_sec_auto=False,
            ),
            job_id="j-cal",
            now=2000.0,
        )
        assert j.est_sec == pytest.approx(1800.0)
        assert j.est_sec_declared == pytest.approx(120.0)
        assert j.est_sec_calibrated_from is not None
        assert "overrun>5x" in j.est_sec_calibrated_from

        tuned = store.tune_job("j-cal", {"est_sec": 90.0}, now=2010.0)
        assert tuned.est_sec == pytest.approx(90.0)
        assert tuned.est_sec_auto is False
        assert tuned.est_sec_declared is None
        assert tuned.est_sec_calibrated_from is None

        # Also verify est_sec_auto=True job flips to est_sec_auto=False and clears metadata.
        j_auto = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval.py"],
                label="eval-cal-tune",
                est_sec_auto=True,
            ),
            job_id="j-auto",
            now=2020.0,
        )
        assert j_auto.est_sec == pytest.approx(1800.0)
        assert j_auto.est_sec_auto is True
        tuned_auto = store.tune_job("j-auto", {"est_sec": 75.0}, now=2025.0)
        assert tuned_auto.est_sec == pytest.approx(75.0)
        assert tuned_auto.est_sec_auto is False
        assert tuned_auto.est_sec_declared is None
        assert tuned_auto.est_sec_calibrated_from is None
    finally:
        store.close()


def test_p2_2_swapouts_symmetry_across_extra_and_stats_nonzero_count(
    tmp_path: Path,
) -> None:
    """P2-2: Positive vm_swapouts_delta in EITHER top-level or extra fails compute_valid_row61,
    paired_valid, and headroom_ok symmetrically (even when top-level is 0 and extra is 42),
    and stats.py counts vm_swapouts_delta > 0 in receipts.swap_nonzero_count."""
    from fast_worker import stats as fw_stats

    asym_rec = {
        "job_id": "j-asym",
        "state": "succeeded",
        "exit_code": 0,
        "quiesce_mode": "strict",
        "swap_delta_mib": -12.0,
        "vm_swapouts_delta": 0,
        "extra": {"vm_swapouts_delta": 42},
    }
    assert compute_valid_row61(asym_rec) is False
    assess = assess_launch_and_timing(asym_rec)
    assert assess["paired_valid"] is False
    assert assess["suitable_for"]["paired"] is False
    assert assess["suitable_for"]["headroom"] is False
    assert assess["suitable_for"]["strict_row61"] is False
    assert "vm_swapouts(+42)" in assess["reasons"]

    # Verify stats.py swap_nonzero_count includes both top-level and extra vm_swapouts_delta > 0!
    db_path = tmp_path / "p2_2_stats.db"
    store = StateStore(db_path)
    try:
        t0 = 7000.0
        store.register_node("m4-pro", _m4_pro_caps(), now=t0)
        cases = [
            ("j-top-so", -5.0, 3, {}),
            ("j-extra-so", -2.0, 0, {"vm_swapouts_delta": 7}),
            ("j-clean", -1.0, 0, {}),
        ]
        for idx, (jid, sd, so, extra) in enumerate(cases):
            store.submit_job(
                JobSpec.from_profile(Profile.CPU, ["python", "x.py"], est_sec=10.0),
                job_id=jid,
                now=t0 + idx * 10.0,
            )
            c = store.claim_next_job("m4-pro", now=t0 + idx * 10.0 + 1.0)
            assert c.job is not None and c.job.job_id == jid
            rec = JobReceipt(
                job_id=jid,
                state="succeeded",
                exit_code=0,
                swap_delta_mib=sd,
                vm_swapouts_delta=so,
                extra=extra,
            )
            store.complete_job(
                jid,
                "m4-pro",
                c.job.fencing_token,
                state=JobState.SUCCEEDED,
                exit_code=0,
                receipt=rec,
                now=t0 + idx * 10.0 + 5.0,
            )
    finally:
        store.close()

    report = fw_stats.read_cluster_stats_from_db(db_path, now=t0 + 100.0)
    assert report["receipts"]["count"] == 3
    assert report["receipts"]["swap_nonzero_count"] == 2


def test_p2_3_fallback_select_after_ext_blocked_clear_respects_yield_max_est_sec(
    tmp_path: Path,
) -> None:
    """P2-3: On the exact tick an externally blocked strict reservation is cleared and
    strict_yield_until is installed, the fallback _run_select still enforces
    strict_reserve_yield_max_est_sec (blocks a 3600s job, admits a 30s job)."""
    store = StateStore(tmp_path / "p2_3.db")
    try:
        t0 = 8000.0
        cfg = NodeConfig(
            strict_reserve_max_idle_sec=60.0,
            strict_reserve_yield_sec=90.0,
            strict_reserve_yield_max_est_sec=120.0,
        )
        store.register_node("m4-pro", _m4_pro_caps(), config=cfg, now=t0)

        # Start cpu-bg, reserve strict-1, complete cpu-bg.
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "bg.py"], est_sec=30.0),
            job_id="bg-1",
            now=t0,
        )
        c_bg = store.claim_next_job("m4-pro", now=t0)
        assert c_bg.job is not None
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "strict.py"], quiesce="strict", est_sec=180.0
            ),
            job_id="strict-1",
            now=t0 + 1.0,
        )
        d = store.claim_next_job("m4-pro", now=t0 + 2.0)
        assert d.needs_strict_drain is True and d.reserved_job_id == "strict-1"
        store.complete_job(
            "bg-1", "m4-pro", c_bg.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=t0 + 3.0
        )

        # Queue a 1-hour GPU job (3600s > 120s).
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "long.py"], est_sec=3600.0, est_sec_auto=False
            ),
            job_id="long-gpu",
            now=t0 + 4.0,
        )

        # External contention arrives -> clears strict-1, installs strict_yield_until,
        # and runs fallback _run_select on the SAME tick: long-gpu MUST NOT be admitted!
        cont_tel = NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            external_contenders=2,
            agx_util_pct=0.5,
            sampled_at=t0 + 10.0,
        )
        c_clear = store.claim_next_job("m4-pro", now=t0 + 10.0, telemetry=cont_tel)
        assert c_clear.job is None
        assert store.get_job("long-gpu").state == JobState.QUEUED
        n_after = store.get_node("m4-pro")
        assert n_after.reserved_strict_job_id is None
        assert n_after.strict_yield_until == pytest.approx(t0 + 100.0)

        # A short GPU job IS admitted during the yield window.
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "short.py"], est_sec=30.0, est_sec_auto=False
            ),
            job_id="short-gpu",
            now=t0 + 11.0,
        )
        c_short = store.claim_next_job("m4-pro", now=t0 + 12.0, telemetry=cont_tel)
        assert c_short.job is not None and c_short.job.job_id == "short-gpu"
    finally:
        store.close()


def test_nit_1_format_receipt_text_validates_malformed_est_sec_overrun() -> None:
    """NIT-1: cli._format_receipt_text validates numeric est_sec_overrun fields cleanly
    (rejecting bool/NaN/inf/strings/non-positive without crashing or printing garbage)."""
    bad_payloads: list[Any] = [
        "not-a-dict",
        {"declared_est_sec": True, "actual_exec_sec": 100.0, "ratio": 5.0},
        {"declared_est_sec": 10.0, "actual_exec_sec": False, "ratio": 5.0},
        {"declared_est_sec": 10.0, "actual_exec_sec": 100.0, "ratio": True},
        {"declared_est_sec": float("nan"), "actual_exec_sec": 100.0, "ratio": 10.0},
        {"declared_est_sec": 10.0, "actual_exec_sec": float("inf"), "ratio": 10.0},
        {"declared_est_sec": 10.0, "actual_exec_sec": 100.0, "ratio": float("-inf")},
        {"declared_est_sec": "bad", "actual_exec_sec": 100.0},
        {"declared_est_sec": 0.0, "actual_exec_sec": 100.0},
        {"declared_est_sec": 10.0, "actual_exec_sec": -5.0},
    ]
    for bad in bad_payloads:
        out = cli._format_receipt_text(
            {"job_id": "j-bad", "state": "succeeded", "extra": {"est_sec_overrun": bad}}
        )
        assert "est_sec_overrun_warning:" not in out, f"should omit malformed {bad!r}: {out}"

    good = cli._format_receipt_text(
        {
            "job_id": "j-good",
            "state": "succeeded",
            "extra": {
                "est_sec_overrun": {
                    "declared_est_sec": 30.0,
                    "actual_exec_sec": 300.0,
                    "ratio": 10.0,
                }
            },
        }
    )
    assert "est_sec_overrun_warning: actual=300s vs declared_est=30s (10.0x)" in good
