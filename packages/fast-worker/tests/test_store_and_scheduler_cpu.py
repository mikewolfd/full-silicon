"""CPU-only unit and concurrency stress tests for fast-worker store & scheduler."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import inspect
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from fast_worker import (
    AdmissionDecision,
    BoPFAgedSJFPolicy,
    BurdenState,
    ClaimResult,
    ClusterStatus,
    ConflictError,
    CoordinatorClient,
    CoreTier,
    FastWorkerError,
    FencingAbortError,
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    LeaseHeartbeatResult,
    LogChunk,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    NotFoundError,
    Profile,
    QueueConfig,
    QuiesceMode,
    RECEIPT_SCHEMA_VERSION,
    SchedulingPolicy,
    StateStore,
    ValidationError,
    WorkloadClass,
    apply_profile,
    error_from_http,
)
from fast_worker import protocol


def _m4_pro_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="darwin",
        arch="arm64",
        chip_family="m4_pro",
        hw_model="Mac16,8",
        mem_gb=48.0,
        cpu_cores=14,
        perf_cores=10,
        eff_cores=4,
        gpu_cores=20,
        has_nax=False,
        ane_cores=16,
        sme2_units=2,
        tags=["lab", "apple9"],
        has_weights=["qwen3-32b"],
    )


def _base_m5_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="darwin",
        arch="arm64",
        chip_family="m5",
        hw_model="Mac17,1",
        mem_gb=24.0,
        cpu_cores=10,
        perf_cores=4,
        eff_cores=6,
        gpu_cores=10,
        has_nax=True,
        ane_cores=16,
        sme2_units=2,
        tags=["lab", "apple10", "nax"],
        has_weights=["ocr-v2"],
    )


def _linux_cpu_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="linux",
        arch="x86_64",
        chip_family="x86_64",
        hw_model="generic-x64",
        mem_gb=16.0,
        cpu_cores=8,
        perf_cores=8,
        eff_cores=0,
        gpu_cores=0,
        has_nax=False,
        ane_cores=0,
        tags=["ci", "cpu-pool"],
        has_weights=[],
    )


# ---------------------------------------------------------------------------
# 1. Import Latency & Zero External Dependencies
# ---------------------------------------------------------------------------


def test_import_fast_worker_under_50ms_and_zero_heavy_deps() -> None:
    """import fast_worker must stay fast (< 50 ms bare, < 200 ms full) with zero heavy deps."""
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    script = (
        "import json, sys, time\n"
        "t0 = time.perf_counter()\n"
        "import fast_worker\n"
        "bare_ms = (time.perf_counter() - t0) * 1000.0\n"
        "from fast_worker import StateStore, BoPFAgedSJFPolicy, JobSpec, CoordinatorClient\n"
        "full_ms = (time.perf_counter() - t0) * 1000.0\n"
        "assert 'mlx' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'fast_shared' not in sys.modules\n"
        "print(json.dumps({'bare_ms': bare_ms, 'full_ms': full_ms, 'version': fast_worker.__version__}))\n"
    )
    bare_timings: list[float] = []
    full_timings: list[float] = []
    for _ in range(3):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip())
        bare_timings.append(float(payload["bare_ms"]))
        full_timings.append(float(payload["full_ms"]))
    assert min(bare_timings) < 50.0, f"bare import too slow: {bare_timings}"
    assert min(full_timings) < 200.0, f"full import too slow: {full_timings}"
    assert "mlx" not in sys.modules
    assert "numpy" not in sys.modules
    assert "fast_shared" not in sys.modules


# ---------------------------------------------------------------------------
# 2. Models, Profiles, Validation & Protocol Wire Round-Trips
# ---------------------------------------------------------------------------


def test_profiles_and_validation_rules() -> None:
    bench = JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], mem_gb=12.0)
    assert bench.queue == "gpu"
    assert bench.workload_class == WorkloadClass.GPU_DECODE
    assert bench.quiesce == QuiesceMode.HEADROOM
    assert bench.core_tier == CoreTier.PERF
    assert bench.mem_gb == 12.0
    assert bench.dvfs_prewarm_hint is True
    assert bench.pausable is False

    # apply_profile ignores None overrides for preset keys but applies explicit overrides.
    cpu_kwargs = apply_profile("cpu", {"queue": None, "cpu_cores": 4, "pausable": True})
    cpu_spec = JobSpec(cmd=["pytest", "-q"], **cpu_kwargs)
    cpu_spec.validate()
    assert cpu_spec.queue == "cpu"
    assert cpu_spec.workload_class == WorkloadClass.CPU_COMPUTE
    assert cpu_spec.cpu_cores == 4
    assert cpu_spec.cpu_threads == 4
    assert cpu_spec.demotable is True
    assert cpu_spec.pausable is True

    gpu_spec = JobSpec.from_profile("gpu", ["python", "decode.py"], priority=-10)
    assert gpu_spec.workload_class == WorkloadClass.GPU_DECODE
    assert gpu_spec.quiesce == QuiesceMode.SOFT
    assert gpu_spec.priority == -10

    ane_spec = JobSpec.from_profile("ane", ["python", "ocr.py"])
    assert ane_spec.queue == "ane"
    assert ane_spec.workload_class == WorkloadClass.ANE_LIGHT
    assert ane_spec.mem_gb == 1.0

    # est_sec == 0.0 is valid and floored to 1.0 for scoring.
    zero_est = JobSpec(cmd=["echo", "fast"], est_sec=0.0)
    zero_est.validate()
    assert zero_est.effective_est_sec == 1.0

    # P1-2: pausable=True MUST be rejected for all GPU, ANE, and exclusive_bench classes.
    for wc in (
        WorkloadClass.EXCLUSIVE_BENCH,
        WorkloadClass.GPU_DECODE,
        WorkloadClass.GPU_PREFILL,
        WorkloadClass.GPU_TRAIN,
        WorkloadClass.ANE_LIGHT,
        WorkloadClass.ANE_HEAVY,
    ):
        bad = JobSpec(cmd=["python", "run.py"], workload_class=wc, pausable=True)
        with pytest.raises(ValidationError):
            bad.validate()

    # pausable=True allowed on both CPU classes.
    for wc in (WorkloadClass.CPU_COMPUTE, WorkloadClass.CPU_IO):
        ok = JobSpec(cmd=["python", "cpu.py"], workload_class=wc, pausable=True)
        ok.validate()

    # Non-finite or negative est_sec rejected.
    for bad_est in (float("nan"), float("inf"), float("-inf"), -1.0, -0.01):
        bad = JobSpec(cmd=["echo", "x"], est_sec=bad_est)
        with pytest.raises(ValidationError):
            bad.validate()

    # Empty cmd, negative resources/retries, and invalid enums rejected.
    with pytest.raises(ValidationError):
        JobSpec(cmd=[]).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["   "]).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], cpu_cores=-1).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], mem_gb=-0.5).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], retries=-1).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], workload_class="quantum_gpu").validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], quiesce="nuclear").validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], core_tier="superfast").validate()
    with pytest.raises(ValidationError):
        apply_profile("unknown")


def test_models_and_protocol_json_roundtrip() -> None:
    spec = JobSpec.from_profile(
        Profile.BENCH,
        ["python", "bench.py", "--iter", "10"],
        label="qwen-bench",
        group="nightly",
        require={"chip_family": "m4_pro", "min_mem_gb": 32},
        prefer={"has_weights": ["qwen3-32b"]},
        artifacts=["out/*.json"],
    )
    assert JobSpec.from_dict(json.loads(json.dumps(spec.to_dict()))).to_dict() == spec.to_dict()

    receipt = JobReceipt(
        job_id="job-1",
        node_id="m4-pro",
        queue="gpu",
        workload_class="exclusive_bench",
        state="succeeded",
        exit_code=0,
        swap_start_mib=128.0,
        swap_end_mib=128.0,
        swap_delta_mib=0.0,
        quiesce_mode="strict",
    )
    assert receipt.schema_version == RECEIPT_SCHEMA_VERSION
    assert JobReceipt.from_dict(receipt.to_dict()).to_dict() == receipt.to_dict()

    rec = JobRecord(job_id="job-1", spec=spec, state=JobState.QUEUED, created_at=10.0, enqueued_at=10.0)
    assert JobRecord.from_dict(rec.to_dict()).to_dict() == rec.to_dict()

    qcfg = QueueConfig(name="gpu", max_concurrent=1)
    assert QueueConfig.from_dict(qcfg.to_dict()).to_dict() == qcfg.to_dict()

    node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
        config=NodeConfig(tags=["primary"]),
    )
    assert node.all_tags == {"lab", "apple9", "primary"}
    assert NodeRecord.from_dict(node.to_dict()).to_dict() == node.to_dict()

    claim = ClaimResult(job=rec, needs_strict_drain=False, reason="claimed")
    assert ClaimResult.from_dict(claim.to_dict()).to_dict() == claim.to_dict()

    hb = LeaseHeartbeatResult(abort=False, cancel_requested=True, lease_expires_at=42.0)
    assert LeaseHeartbeatResult.from_dict(hb.to_dict()).to_dict() == hb.to_dict()

    chunk = LogChunk(offset=0, next_offset=12, data="hello world\n", eof=True)
    assert LogChunk.from_dict(chunk.to_dict()).to_dict() == chunk.to_dict()

    status = ClusterStatus(nodes=[node], queues=[qcfg], jobs=[rec], rankings=[], server_time=100.0)
    assert ClusterStatus.from_dict(status.to_dict()).to_dict() == status.to_dict()

    # Protocol helpers & HTTP error reconstruction.
    assert protocol.job_release_path("job/1") == "/v1/jobs/job%2F1/release"
    assert protocol.job_logs_path("job-1") == "/v1/jobs/job-1/logs"
    err = error_from_http(409, {"abort": True, "reason": "stale token"})
    assert isinstance(err, FencingAbortError)
    assert err.status_code == 409
    assert err.to_payload()["abort"] is True
    assert isinstance(error_from_http(401, {"message": "bad token"}), protocol.AuthError)
    assert isinstance(error_from_http(404, {"message": "missing"}), NotFoundError)
    assert isinstance(error_from_http(400, {"message": "invalid"}), ValidationError)
    assert isinstance(error_from_http(409, {"message": "exists"}), ConflictError)
    assert isinstance(error_from_http(503, {"message": "down"}), FastWorkerError)
    assert isinstance(BoPFAgedSJFPolicy(), SchedulingPolicy)
    assert hasattr(CoordinatorClient, "claim_job")


# ---------------------------------------------------------------------------
# 3. 16-Thread Concurrent SQLite WAL Stress (Zero SQLITE_BUSY, Zero Double-Claim)
# ---------------------------------------------------------------------------


def test_16_thread_concurrent_wal_submit_claim_heartbeat_stress(tmp_path: Path) -> None:
    db_path = tmp_path / "stress.db"
    store = StateStore(db_path)
    try:
        # Increase cpu queue concurrency so all 16 worker threads actively race.
        store.update_queue("cpu", {"max_concurrent": 32})
        node_ids = [f"node-{i}" for i in range(4)]
        for nid in node_ids:
            store.register_node(
                nid,
                NodeCapabilities(
                    os="linux",
                    arch="x86_64",
                    mem_gb=128.0,
                    cpu_cores=64,
                    perf_cores=64,
                    eff_cores=0,
                    gpu_cores=0,
                ),
                telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=120.0),
                now=1000.0,
            )

        total_jobs = 160
        claimed_log: list[tuple[str, int]] = []
        claim_lock = threading.Lock()
        errors: list[BaseException] = []
        completed_count = 0

        def submit_worker(worker_idx: int) -> None:
            try:
                for j in range(10):
                    store.submit_job(
                        JobSpec(
                            cmd=["echo", f"{worker_idx}-{j}"],
                            queue="cpu",
                            workload_class=WorkloadClass.CPU_COMPUTE,
                            est_sec=float(10 + (j % 5) * 10),
                            cpu_cores=1,
                            mem_gb=0.5,
                            min_free_mem_gb=1.0,
                        ),
                        now=1000.0 + worker_idx * 0.01 + j * 0.001,
                    )
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def claim_worker(worker_idx: int) -> None:
            nonlocal completed_count
            nid = node_ids[worker_idx % len(node_ids)]
            try:
                while True:
                    res = store.claim_next_job(nid, now=1010.0, lease_ttl_sec=60.0)
                    if res.job is None:
                        with claim_lock:
                            if completed_count >= total_jobs:
                                return
                        time.sleep(0.002)
                        continue
                    job = res.job
                    with claim_lock:
                        claimed_log.append((job.job_id, job.fencing_token))
                    hb = store.renew_lease(
                        job.job_id, nid, job.fencing_token, now=1015.0, lease_ttl_sec=60.0
                    )
                    assert hb["abort"] is False
                    store.complete_job(
                        job.job_id,
                        nid,
                        job.fencing_token,
                        state=JobState.SUCCEEDED,
                        exit_code=0,
                        now=1020.0,
                    )
                    with claim_lock:
                        completed_count += 1
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        # Concurrent 16 submitters + 16 claim/heartbeat/complete workers.
        with ThreadPoolExecutor(max_workers=32) as pool:
            futs = [pool.submit(submit_worker, i) for i in range(16)]
            futs += [pool.submit(claim_worker, i) for i in range(16)]
            for f in futs:
                f.result(timeout=30.0)

        assert not errors, f"unexpected errors: {errors}"
        assert completed_count == total_jobs
        # Every job_id must be claimed exactly once (zero double-claim).
        claimed_ids = [jid for jid, _ in claimed_log]
        assert len(claimed_ids) == total_jobs
        assert len(set(claimed_ids)) == total_jobs

        # Verify journal mode is WAL and all jobs succeeded.
        conn = sqlite3.connect(store.db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal"
        finally:
            conn.close()

        jobs = store.list_jobs(limit=500)
        assert len(jobs) == total_jobs
        assert all(j.state == JobState.SUCCEEDED for j in jobs)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Live 13-Job M4 Pro Trace Replay (Hyperbolic Aged-SJF + BoPF max_jumps=4)
# ---------------------------------------------------------------------------


def test_live_13_job_m4_pro_trace_replay_bopf_and_hyperbolic_aging(tmp_path: Path) -> None:
    """Replay the 13-job M4 Pro queue: 10s/35s beat 900s (waited 3343s) without starving it."""
    store = StateStore(tmp_path / "trace.db")
    try:
        now = 3343.0
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=now,
        )

        # 13-job trace: oldest 900s sweep waited 3343s, followed by mixed long/medium/short jobs.
        # Under old linear score max(0, est - 0.5*waited), 9/12 waiters clamped to 0.0 -> FIFO.
        # With hyperbolic aging: 900 / (1 + 3343/600) = 136.95s (never clamps to 0.0!).
        # Set max_wait_sec=7200 so we exercise exact BoPF max_jumps=4 ceiling here.
        trace_specs: list[tuple[str, float, float]] = [
            ("j-900-old", 900.0, 0.0),      # waited 3343s -> aged ~136.95s
            ("j-620-a", 620.0, 1200.0),     # waited 2143s -> aged ~135.6s
            ("j-620-b", 620.0, 2000.0),     # waited 1343s -> aged ~191.5s
            ("j-280-a", 280.0, 2200.0),     # waited 1143s -> aged ~96.4s
            ("j-280-b", 280.0, 2900.0),     # waited 443s  -> aged ~161.1s
            ("j-180-a", 180.0, 3100.0),     # waited 243s  -> aged ~128.1s
            ("j-120-a", 120.0, 3200.0),     # waited 143s  -> aged ~96.9s
            ("j-90-a", 90.0, 3250.0),       # waited 93s   -> aged ~77.9s
            ("j-60-a", 60.0, 3280.0),       # waited 63s   -> aged ~54.3s
            ("j-45-a", 45.0, 3300.0),       # waited 43s   -> aged ~42.0s
            ("j-35-short", 35.0, 3330.0),   # waited 13s   -> aged ~34.3s
            ("j-20-short", 20.0, 3335.0),   # waited 8s    -> aged ~19.7s
            ("j-10-short", 10.0, 3340.0),   # waited 3s    -> aged ~9.95s
        ]
        assert len(trace_specs) == 13

        for jid, est_sec, enq_at in trace_specs:
            store.submit_job(
                JobSpec(
                    cmd=["python", f"{jid}.py"],
                    label=jid,
                    queue="gpu",
                    workload_class=WorkloadClass.GPU_DECODE,
                    est_sec=est_sec,
                    max_wait_sec=7200.0,
                    max_jumps=4,
                    mem_gb=6.0,
                    min_free_mem_gb=4.0,
                ),
                job_id=jid,
                now=enq_at,
            )

        # Verify read-only explain_ranking sees 10s first and non-clamping aged_est for 900s.
        status = store.build_cluster_status(include_why=True, now=now)
        assert len(status.rankings) == 13
        assert status.rankings[0]["job_id"] == "j-10-short"
        old_entry = next(r for r in status.rankings if r["job_id"] == "j-900-old")
        assert 130.0 < old_entry["aged_est_sec"] < 145.0
        assert old_entry["starvation_promoted"] is False

        # Run claims sequentially on M4 Pro at t=3343..3347.
        claim_order: list[str] = []
        for step in range(6):
            t = now + step
            claimed = store.claim_next_job("m4-pro", now=t, lease_ttl_sec=60.0)
            assert claimed.job is not None
            claim_order.append(claimed.job.job_id)
            store.complete_job(
                claimed.job.job_id,
                "m4-pro",
                claimed.job.fencing_token,
                state=JobState.SUCCEEDED,
                exit_code=0,
                now=t + 0.5,
            )

        # First 4 claims are the fastest short jobs (10s, 20s, 35s, 45s).
        assert claim_order[:4] == ["j-10-short", "j-20-short", "j-35-short", "j-45-a"]
        # After exactly 4 jumps, j-900-old hit jumps_suffered == 4 == max_jumps and
        # MUST be starvation-promoted on the 5th claim ahead of j-60-a!
        assert claim_order[4] == "j-900-old"
        # Next oldest starvation-promoted waiter (j-620-a, also jumped 4 times, older than j-620-b)
        # wins FIFO among promoted jobs on claim #6!
        assert claim_order[5] == "j-620-a"
    finally:
        store.close()


def test_max_wait_sec_promotion_and_priority_bands(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "prio.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=0.0,
        )
        # Normal job that exceeded max_wait_sec -> starvation promoted within band 0.
        store.submit_job(
            JobSpec(
                cmd=["python", "old_normal.py"],
                queue="gpu",
                priority=0,
                est_sec=900.0,
                max_wait_sec=1800.0,
                max_jumps=10,
            ),
            job_id="old-normal",
            now=0.0,
        )
        # Fresh fast normal job (band 0) -> beaten by starvation-promoted old-normal.
        store.submit_job(
            JobSpec(
                cmd=["python", "fast_normal.py"],
                queue="gpu",
                priority=0,
                est_sec=5.0,
            ),
            job_id="fast-normal",
            now=2000.0,
        )
        # Urgent job (band -10) -> ALWAYS preempts band 0 even if band 0 is promoted.
        store.submit_job(
            JobSpec(
                cmd=["python", "urgent.py"],
                queue="gpu",
                priority=-10,
                est_sec=500.0,
            ),
            job_id="urgent",
            now=2001.0,
        )
        # Unstarved backfill job (band 10) -> runs last even though earlier & shorter than fast-normal.
        # (Starved priority >= 1 jobs promote to effective_priority=0 per fs-sgkq; tested separately.)
        store.submit_job(
            JobSpec(
                cmd=["python", "backfill.py"],
                queue="gpu",
                priority=10,
                est_sec=1.0,
            ),
            job_id="backfill",
            now=1900.0,
        )

        order: list[str] = []
        for i in range(4):
            res = store.claim_next_job("m4-pro", now=2005.0 + i)
            assert res.job is not None
            order.append(res.job.job_id)
            store.complete_job(
                res.job.job_id,
                "m4-pro",
                res.job.fencing_token,
                state=JobState.SUCCEEDED,
                exit_code=0,
                now=2005.5 + i,
            )

        assert order == ["urgent", "old-normal", "fast-normal", "backfill"]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Heterogeneous Node Jump-Isolation & DRFH/Thermal/Locality Node Scoring
# ---------------------------------------------------------------------------


def test_heterogeneous_node_jump_isolation(tmp_path: Path) -> None:
    """Base M5 claiming an M5-only job must NOT bump jumps_suffered on an M4-Pro-48GB job."""
    store = StateStore(tmp_path / "hetero.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.register_node(
            "base-m5",
            _base_m5_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=18.0),
            now=100.0,
        )

        # Older M4-Pro-48GB-only job in the shared "gpu" queue.
        store.submit_job(
            JobSpec(
                cmd=["python", "m4_big.py"],
                queue="gpu",
                workload_class=WorkloadClass.GPU_DECODE,
                est_sec=900.0,
                mem_gb=28.0,
                require={"min_mem_gb": 32},
            ),
            job_id="m4-only-big",
            now=100.0,
        )
        # Newer Base-M5-only job in the same "gpu" queue.
        store.submit_job(
            JobSpec(
                cmd=["python", "m5_nax.py"],
                queue="gpu",
                workload_class=WorkloadClass.GPU_DECODE,
                est_sec=20.0,
                mem_gb=8.0,
                require={"chip_family": "m5", "has_nax": True},
            ),
            job_id="m5-only-nax",
            now=150.0,
        )

        # Base M5 claims the M5-only job.
        claimed = store.claim_next_job("base-m5", now=200.0)
        assert claimed.job is not None
        assert claimed.job.job_id == "m5-only-nax"

        # M4-Pro-only job was NOT eligible on Base M5 -> jumps_suffered MUST stay 0!
        m4_job = store.get_job("m4-only-big")
        assert m4_job.jumps_suffered == 0

        # Burden-state jump isolation: on contended_external M4 Pro, an older strict
        # job is ineligible, so claiming a newer non-strict job must NOT bump its jumps!
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=36.0,
                external_contenders=2,
            ),
            now=205.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict.py"],
                quiesce="strict",
                est_sec=300.0,
                mem_gb=8.0,
            ),
            job_id="strict-older",
            now=200.0,
        )
        store.submit_job(
            JobSpec(
                cmd=["python", "soft_fast.py"],
                queue="gpu",
                workload_class=WorkloadClass.GPU_DECODE,
                quiesce=QuiesceMode.NONE,
                est_sec=10.0,
                mem_gb=4.0,
            ),
            job_id="non-strict-newer",
            now=210.0,
        )
        c2 = store.claim_next_job("m4-pro", now=215.0)
        assert c2.job is not None
        assert c2.job.job_id == "non-strict-newer"
        # strict-older was ineligible under contended_external -> jumps_suffered stays 0.
        assert store.get_job("strict-older").jumps_suffered == 0
        # m4-only-big WAS eligible on M4 Pro (quiesce=none, 28GB <= 37.4GB) -> jumped once!
        assert store.get_job("m4-only-big").jumps_suffered == 1
    finally:
        store.close()


def test_heterogeneous_node_scoring_coolness_locality_and_fit() -> None:
    policy = BoPFAgedSJFPolicy()

    cool_m4 = NodeRecord(
        node_id="m4-cool",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=36.0,
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
        ),
    )
    warm_m4 = NodeRecord(
        node_id="m4-warm",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=36.0,
            thermal_state="fair",
            gpu_cltm_frac=0.20,
        ),
    )
    m5_node = NodeRecord(
        node_id="base-m5",
        caps=_base_m5_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=14.0,
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
        ),
    )
    linux_node = NodeRecord(
        node_id="linux-x64",
        caps=_linux_cpu_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=12.0,
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
        ),
    )

    gpu_job = JobRecord(
        job_id="g1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "decode.py"], mem_gb=8.0),
    )
    # Coolness-first: nominal+CLTM=0 beats fair+CLTM=0.20.
    assert policy.score_node_for_job(cool_m4, gpu_job).score > policy.score_node_for_job(
        warm_m4, gpu_job
    ).score
    # Higher fractional UMA headroom: 48GB M4 Pro (36GB free) beats 24GB M5 (14GB free).
    assert policy.score_node_for_job(cool_m4, gpu_job).score > policy.score_node_for_job(
        m5_node, gpu_job
    ).score

    # Astraea locality: prefer has_weights boosts M5 with cached ocr-v2 weights.
    ocr_job = JobRecord(
        job_id="g2",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "ocr.py"],
            mem_gb=4.0,
            prefer={"has_weights": ["ocr-v2"]},
        ),
    )
    assert policy.score_node_for_job(m5_node, ocr_job).score > policy.score_node_for_job(
        cool_m4, ocr_job
    ).score

    # Tighter fit: small CPU job prefers cool Linux CPU node over heating a quiet M4 Pro.
    small_cpu = JobRecord(
        job_id="c1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest", "-q"], cpu_cores=2, mem_gb=2.0),
    )
    assert policy.score_node_for_job(linux_node, small_cpu).score > policy.score_node_for_job(
        cool_m4, small_cpu
    ).score


# ---------------------------------------------------------------------------
# 6. PhaseGate Co-Execution Matrix, UMA, Pressure, Strict Drain
# ---------------------------------------------------------------------------


def test_phasegate_coexecution_matrix_and_strict_drain(tmp_path: Path) -> None:
    policy = BoPFAgedSJFPolicy()
    node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=36.0,
            agx_util_pct=0.5,
            swap_delta_10s_mib=0.0,
        ),
    )
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    q_ane = QueueConfig(name="ane", max_concurrent=2)
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    active_decode = JobRecord(
        job_id="gpu-dec",
        spec=JobSpec(
            cmd=["python", "dec.py"],
            queue="gpu",
            workload_class=WorkloadClass.GPU_DECODE,
            mem_gb=8.0,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_prefill = JobRecord(
        job_id="gpu-pre",
        spec=JobSpec(
            cmd=["python", "pre.py"],
            queue="gpu",
            workload_class=WorkloadClass.GPU_PREFILL,
            mem_gb=8.0,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_bench = JobRecord(
        job_id="bench-1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )

    cpu_job = JobRecord(
        job_id="cpu-1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, mem_gb=2.0),
    )
    cpu_job_2 = JobRecord(
        job_id="cpu-2",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, mem_gb=2.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    cpu_job_3 = JobRecord(
        job_id="cpu-3",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=2, mem_gb=2.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    ane_light_ok = JobRecord(
        job_id="ane-1",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ocr.py"], mem_gb=0.8),
    )
    ane_light_big = JobRecord(
        job_id="ane-big",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ocr.py"], mem_gb=1.5),
    )
    ane_heavy = JobRecord(
        job_id="ane-heavy",
        spec=JobSpec(
            cmd=["python", "ane_big.py"],
            queue="ane",
            workload_class=WorkloadClass.ANE_HEAVY,
            mem_gb=4.0,
        ),
    )
    bench_incoming = JobRecord(
        job_id="bench-in",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench2.py"], quiesce="strict", mem_gb=8.0),
    )

    # 1) gpu_decode blocks CPU jobs (default coexec_cpu_during_gpu_decode == 0).
    dec = policy.can_node_admit(node, q_cpu, cpu_job, [active_decode])
    assert dec.admitted is False
    assert "gpu_decode" in dec.reason

    # 2) gpu_prefill allows up to 2 CPU jobs, blocks the 3rd.
    assert policy.can_node_admit(node, q_cpu, cpu_job, [active_prefill]).admitted is True
    assert policy.can_node_admit(node, q_cpu, cpu_job, [active_prefill, cpu_job_2]).admitted is True
    d3 = policy.can_node_admit(node, q_cpu, cpu_job, [active_prefill, cpu_job_2, cpu_job_3])
    assert d3.admitted is False
    assert "gpu_prefill" in d3.reason

    # 3) ane_light <= 1.0 GB co-runs with GPU (up to 1); >1.0 GB and ane_heavy blocked.
    assert policy.can_node_admit(node, q_ane, ane_light_ok, [active_decode]).admitted is True
    assert policy.can_node_admit(node, q_ane, ane_light_big, [active_decode]).admitted is False
    assert policy.can_node_admit(node, q_ane, ane_heavy, [active_decode]).admitted is False
    # Second ane_light blocked when cap == 1.
    ane_light_running = JobRecord(
        job_id="ane-run",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ocr.py"], mem_gb=0.5),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    assert policy.can_node_admit(
        node, q_ane, ane_light_ok, [active_decode, ane_light_running]
    ).admitted is False

    # 4) Active exclusive_bench blocks ALL other jobs (CPU, ANE, GPU).
    assert policy.can_node_admit(node, q_cpu, cpu_job, [active_bench]).admitted is False
    assert policy.can_node_admit(node, q_ane, ane_light_ok, [active_bench]).admitted is False
    assert policy.can_node_admit(node, q_gpu, active_decode, [active_bench]).admitted is False

    # 5) Incoming exclusive_bench flags needs_strict_drain when active CPU jobs exist.
    drain_dec = policy.can_node_admit(node, q_gpu, bench_incoming, [cpu_job_2])
    assert drain_dec.admitted is False
    assert drain_dec.needs_strict_drain is True

    # End-to-end store test of strict drain reservation preventing new CPU claims.
    store = StateStore(tmp_path / "strict_drain.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=10.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "c1.py"], cpu_cores=2, mem_gb=2.0),
            job_id="c1",
            now=10.0,
        )
        c1_claim = store.claim_next_job("m4-pro", now=11.0)
        assert c1_claim.job is not None and c1_claim.job.job_id == "c1"

        # Now queue both a strict bench job and another CPU job.
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "b1.py"], quiesce="strict", mem_gb=8.0),
            job_id="b1",
            now=12.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "c2.py"], cpu_cores=2, mem_gb=2.0),
            job_id="c2",
            now=13.0,
        )

        # Next claim MUST signal needs_strict_drain for b1 instead of starting c2!
        res_drain = store.claim_next_job("m4-pro", now=14.0)
        assert res_drain.job is None
        assert res_drain.needs_strict_drain is True
        assert res_drain.reserved_job_id == "b1"
        assert store.get_node("m4-pro").reserved_strict_job_id == "b1"

        # Complete c1 -> now b1 is admitted immediately and clears reservation!
        store.complete_job("c1", "m4-pro", c1_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=15.0)
        res_bench = store.claim_next_job("m4-pro", now=16.0)
        assert res_bench.job is not None and res_bench.job.job_id == "b1"
        assert store.get_node("m4-pro").reserved_strict_job_id is None
    finally:
        store.close()


def test_uma_pressure_flock_drain_and_pause_gates() -> None:
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)

    gpu_job = JobRecord(
        job_id="g1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=10.0, min_free_mem_gb=6.0),
    )
    cpu_job = JobRecord(
        job_id="c1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=2.0, min_free_mem_gb=2.0),
    )
    urgent_gpu = JobRecord(
        job_id="g-urg",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "urg.py"], priority=-10, mem_gb=6.0, min_free_mem_gb=4.0
        ),
    )

    # Pressured node (swap spike / thermal serious / CLTM > 0.15) blocks CPU & non-urgent,
    # while allowing urgent non-CPU jobs if UMA holds.
    pressured_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            thermal_state="serious",
            gpu_cltm_frac=0.25,
        ),
    )
    assert policy.can_node_admit(pressured_node, q_cpu, cpu_job, []).admitted is False
    assert policy.can_node_admit(pressured_node, q_gpu, gpu_job, []).admitted is False
    assert policy.can_node_admit(pressured_node, q_gpu, urgent_gpu, []).admitted is True

    # External flock blocks GPU but still allows CPU.
    flock_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=30.0,
            external_flock_held=True,
        ),
    )
    assert policy.can_node_admit(flock_node, q_gpu, gpu_job, []).admitted is False
    assert policy.can_node_admit(flock_node, q_cpu, cpu_job, []).admitted is True

    # Free UMA below min_free_mem_gb floor blocks job.
    low_uma_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=3.0),
    )
    assert policy.can_node_admit(low_uma_node, q_gpu, gpu_job, []).admitted is False

    # Node drain and queue pause block admission.
    drain_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        config=NodeConfig(drain=True),
        telemetry=NodeTelemetry(free_uma_gb=36.0),
    )
    assert policy.can_node_admit(drain_node, q_cpu, cpu_job, []).admitted is False
    paused_q = QueueConfig(name="cpu", paused=True, max_concurrent=4)
    idle_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(free_uma_gb=36.0),
    )
    assert policy.can_node_admit(idle_node, paused_q, cpu_job, []).admitted is False


# ---------------------------------------------------------------------------
# 7. Lease Expiry, Fencing Tokens, Retry on Lease Loss & release_claim
# ---------------------------------------------------------------------------


def test_lease_expiry_fencing_and_release_claim(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "leases.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )

        # Case A: release_claim (BlockingIOError on legacy flock) must NOT consume attempts.
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "g.py"], retries=0),
            job_id="rel-job",
            now=100.0,
        )
        c1 = store.claim_next_job("m4-pro", now=101.0, lease_ttl_sec=30.0)
        assert c1.job is not None
        assert c1.job.fencing_token == 1
        assert c1.job.attempts == 1

        released = store.release_claim(
            "rel-job", "m4-pro", c1.job.fencing_token, reason="external_flock_busy", now=101.2
        )
        assert released.state == JobState.QUEUED
        assert released.attempts == 0
        assert released.fencing_token == 2  # Monotonic!

        # Old token must be rejected with FencingAbortError.
        with pytest.raises(FencingAbortError) as exc_info:
            store.renew_lease("rel-job", "m4-pro", 1, now=102.0)
        assert exc_info.value.status_code == 409
        assert exc_info.value.to_payload()["abort"] is True

        # Reclaim after release: attempts == 1, fencing_token == 3.
        c2 = store.claim_next_job("m4-pro", now=105.0, lease_ttl_sec=30.0)
        assert c2.job is not None
        assert c2.job.attempts == 1
        assert c2.job.fencing_token == 3

        # Wrong node_id or wrong token rejected.
        with pytest.raises(FencingAbortError):
            store.renew_lease("rel-job", "other-node", c2.job.fencing_token, now=110.0)
        with pytest.raises(FencingAbortError):
            store.renew_lease("rel-job", "m4-pro", c2.job.fencing_token - 1, now=110.0)

        # Valid lease renew extends expiry.
        hb = store.renew_lease("rel-job", "m4-pro", c2.job.fencing_token, now=120.0, lease_ttl_sec=30.0)
        assert hb == {"abort": False, "cancel_requested": False, "lease_expires_at": 150.0}

        # Stale worker waking AFTER expiry gets FencingAbortError immediately even pre-reap.
        with pytest.raises(FencingAbortError):
            store.renew_lease("rel-job", "m4-pro", c2.job.fencing_token, now=151.0, lease_ttl_sec=30.0)

        # Case B: retry_on_lease_loss=False -> transitions to lease_lost & cascades DAG!
        store.submit_job(
            JobSpec(cmd=["python", "child.py"], depends_on=["rel-job"], on_dep_fail="cancel"),
            job_id="rel-child",
            now=125.0,
        )
        assert store.get_job("rel-child").state == JobState.PENDING

        reaped = store.reap_expired_leases(now=155.0)
        assert [j.job_id for j in reaped] == ["rel-job"]
        assert reaped[0].state == JobState.LEASE_LOST
        assert store.get_job("rel-child").state == JobState.DEP_FAILED

        # Stale worker trying to complete after reap fails with FencingAbortError.
        with pytest.raises(FencingAbortError):
            store.complete_job("rel-job", "m4-pro", c2.job.fencing_token, JobState.SUCCEEDED, 0, now=156.0)

        # Case C: retry_on_lease_loss=True with retries=1 -> requeues once, then lease_lost.
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "idem.py"],
                retries=1,
                retry_backoff_sec=0.0,
                retry_on_lease_loss=True,
            ),
            job_id="idem-job",
            now=200.0,
        )
        ic1 = store.claim_next_job("m4-pro", now=201.0, lease_ttl_sec=10.0)
        assert ic1.job is not None and ic1.job.attempts == 1
        reaped2 = store.reap_expired_leases(now=220.0)
        assert reaped2[0].state == JobState.QUEUED  # Requeued since attempts (1) <= retries (1)

        ic2 = store.claim_next_job("m4-pro", now=221.0, lease_ttl_sec=10.0)
        assert ic2.job is not None
        assert ic2.job.attempts == 2
        assert ic2.job.fencing_token > ic1.job.fencing_token

        reaped3 = store.reap_expired_leases(now=240.0)
        assert reaped3[0].state == JobState.LEASE_LOST  # Exhausted retries (2 > 1)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 8. DAG depends_on, Retries, Live tune_job, cancel_job & Disk GC
# ---------------------------------------------------------------------------


def test_dag_unlock_cascade_retries_tune_cancel_and_disk_gc(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "dag.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )

        # Multi-hop DAG: root -> mid -> leaf (cancel), plus run_any (on_dep_fail="run").
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "root.py"], retries=1, retry_backoff_sec=10.0),
            job_id="root",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "mid.py"], depends_on=["root"]),
            job_id="mid",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "leaf.py"], depends_on=["mid"]),
            job_id="leaf",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "cleanup.py"], depends_on=["root"], on_dep_fail="run"
            ),
            job_id="cleanup",
            now=100.0,
        )
        assert store.get_job("mid").state == JobState.PENDING
        assert store.get_job("leaf").state == JobState.PENDING
        assert store.get_job("cleanup").state == JobState.PENDING

        # Attempt 1 of root fails -> requeues with retry_backoff_sec=10.0 (not_before=115.0).
        r1 = store.claim_next_job("m4-pro", now=101.0)
        assert r1.job is not None and r1.job.job_id == "root"
        retried = store.complete_job(
            "root", "m4-pro", r1.job.fencing_token, JobState.FAILED, exit_code=1, now=105.0
        )
        assert retried.state == JobState.QUEUED
        assert retried.not_before == 115.0
        # Not claimable before backoff window elapses.
        assert store.claim_next_job("m4-pro", now=110.0).job is None
        # Dependents still PENDING while root is retrying!
        assert store.get_job("mid").state == JobState.PENDING

        # Attempt 2 of root fails -> terminal FAILED -> cascades DEP_FAILED to mid AND leaf,
        # while cleanup (on_dep_fail="run") unlocks to QUEUED!
        r2 = store.claim_next_job("m4-pro", now=116.0)
        assert r2.job is not None and r2.job.job_id == "root" and r2.job.attempts == 2
        done = store.complete_job(
            "root", "m4-pro", r2.job.fencing_token, JobState.FAILED, exit_code=2, now=120.0
        )
        assert done.state == JobState.FAILED
        assert store.get_job("mid").state == JobState.DEP_FAILED
        assert store.get_job("leaf").state == JobState.DEP_FAILED
        assert store.get_job("cleanup").state == JobState.QUEUED

        # Submitting a child against an already-failed dep immediately sets dep_failed.
        late_child = store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "late"], depends_on=["root"]),
            job_id="late-child",
            now=121.0,
        )
        assert late_child.state == JobState.DEP_FAILED

        # Success DAG unlock: ok1 -> ok2.
        store.submit_job(JobSpec.from_profile(Profile.CPU, ["echo", "1"]), job_id="ok1", now=122.0)
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "2"], depends_on=["ok1"]),
            job_id="ok2",
            now=122.0,
        )
        assert store.get_job("ok2").state == JobState.PENDING

        # Live tune_job on pending ok2 works; invalid field/value raises ValidationError.
        tuned = store.tune_job(
            "ok2",
            {
                "priority": -5,
                "est_sec": 30.0,
                "max_wait_sec": 600.0,
                "max_jumps": 2,
                "core_tier": CoreTier.EFF,
                "require": {"min_p_cores": 4},
                "prefer": {"tags": ["lab"]},
                "timeout_sec": 90.0,
            },
            now=123.0,
        )
        assert tuned.priority == -5
        assert tuned.est_sec == 30.0
        assert tuned.max_jumps == 2
        assert tuned.core_tier == CoreTier.EFF
        assert tuned.timeout_sec == 90.0

        with pytest.raises(ValidationError):
            store.tune_job("ok2", {"est_sec": float("nan")})
        with pytest.raises(ValidationError):
            store.tune_job("ok2", {"cmd": ["evil"]})

        # Complete cleanup & ok1 -> ok2 unlocks to QUEUED!
        c_claim = store.claim_next_job("m4-pro", now=125.0)
        assert c_claim.job is not None
        store.complete_job(c_claim.job.job_id, "m4-pro", c_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=126.0)
        ok1_claim = store.claim_next_job("m4-pro", now=127.0)
        assert ok1_claim.job is not None and ok1_claim.job.job_id == "ok1"
        # Cannot tune a running job.
        with pytest.raises(ConflictError):
            store.tune_job("ok1", {"priority": -10})
        store.complete_job("ok1", "m4-pro", ok1_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=128.0)
        assert store.get_job("ok2").state == JobState.QUEUED

        # Submitting a job depending on already-succeeded ok1 starts QUEUED directly.
        already_ok = store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "3"], depends_on=["ok1"]),
            job_id="ok3",
            now=129.0,
        )
        assert already_ok.state == JobState.QUEUED

        # cancel_job: running job gets cancel_requested=True on heartbeat; queued cancels immediately.
        ok2_claim = store.claim_next_job("m4-pro", now=130.0)
        assert ok2_claim.job is not None and ok2_claim.job.job_id == "ok2"
        cancelling = store.cancel_job("ok2", now=131.0, reason="user_interrupt")
        assert cancelling.state == JobState.RUNNING
        assert cancelling.cancel_requested is True
        hb = store.renew_lease("ok2", "m4-pro", ok2_claim.job.fencing_token, now=132.0)
        assert hb["cancel_requested"] is True

        cancelled_q = store.cancel_job("ok3", now=133.0)
        assert cancelled_q.state == JobState.CANCELLED

        # Disk GC (K11): protects active jobs/bundles, prunes expired & oldest completed over cap.
        storage = tmp_path / "storage"
        (storage / "logs").mkdir(parents=True)
        (storage / "artifacts" / "root").mkdir(parents=True)
        (storage / "artifacts" / "ok1").mkdir(parents=True)
        (storage / "bundles").mkdir(parents=True)

        # Active job ok2 log + active bundle MUST survive GC.
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "b"], sync_mode="bundle", bundle_id="bnd-active"
            ),
            job_id="active-b",
            now=135.0,
        )
        store.record_bundle("bnd-active", "sha-active", 4096, now=10.0)
        store.record_bundle("bnd-old", "sha-old", 4096, now=10.0)

        (storage / "logs" / "ok2.log").write_bytes(b"a" * 4096)
        (storage / "logs" / "root.log").write_bytes(b"r" * 4096)
        (storage / "logs" / "ok1.log").write_bytes(b"o" * 4096)
        (storage / "artifacts" / "root" / "a.bin").write_bytes(b"x" * 4096)
        (storage / "artifacts" / "ok1" / "b.bin").write_bytes(b"y" * 4096)
        (storage / "bundles" / "bnd-active.tar.gz").write_bytes(b"z" * 4096)
        (storage / "bundles" / "bnd-old.tar.gz").write_bytes(b"w" * 4096)

        # Total = 28 KiB (8 KiB protected + 20 KiB completed).
        # Cap at 12 KiB (~0.0117 MiB) with 1-day retention at now = 1000.0 (so retention alone
        # doesn't prune 120s-old items, forcing size-cap oldest-first pruning!).
        gc_res = store.gc_completed_artifacts(
            storage,
            max_total_mib=12.0 / 1024.0,
            retention_days=1.0,
            now=1000.0,
        )
        assert gc_res["deleted_items"] >= 4
        assert gc_res["remaining_bytes"] <= 12 * 1024
        # Active files MUST remain intact!
        assert (storage / "logs" / "ok2.log").exists()
        assert (storage / "bundles" / "bnd-active.tar.gz").exists()
        # Oldest completed bundle & root artifacts pruned first!
        assert not (storage / "bundles" / "bnd-old.tar.gz").exists()
        assert not (storage / "logs" / "root.log").exists()

        # Retention-days pass deletes aged completed logs even when well below max_total_mib.
        (storage / "logs" / "aged.log").write_bytes(b"old")
        os.utime(storage / "logs" / "aged.log", (10.0, 10.0))
        gc_ret = store.gc_completed_artifacts(
            storage,
            max_total_mib=1024.0,
            retention_days=1.0,
            now=200_000.0,
        )
        assert gc_ret["deleted_items"] >= 1
        assert not (storage / "logs" / "aged.log").exists()
        assert (storage / "logs" / "ok2.log").exists()
    finally:
        store.close()


def test_store_crud_fencing_artifacts_and_readonly_status(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "crud.db")
    try:
        # Default seeded queues exist.
        queues = {q.name: q for q in store.list_queues()}
        assert set(queues.keys()) == {"gpu", "cpu", "ane", "mem"}
        assert queues["gpu"].max_concurrent == 1
        assert queues["cpu"].max_concurrent == 4
        assert queues["ane"].max_concurrent == 1
        assert queues["mem"].max_concurrent == 1

        # Upsert & update queue + validation.
        custom = store.upsert_queue(QueueConfig(name="sweep", max_concurrent=2, bopf_max_jumps=3), now=10.0)
        assert custom.max_concurrent == 2
        updated_q = store.update_queue("sweep", {"paused": True, "coexec_cpu_during_gpu_decode": 1}, now=11.0)
        assert updated_q.paused is True
        assert updated_q.coexec_cpu_during_gpu_decode == 1
        with pytest.raises(ValidationError):
            store.update_queue("sweep", {"max_concurrent": 0})

        # Node registration & live config updates.
        node = store.register_node("m4-pro", _m4_pro_caps(), now=10.0)
        assert node.config.max_uma_fraction == 0.78
        upd_node = store.update_node_config(
            "m4-pro",
            {"drain": True, "max_uma_fraction": 0.75, "tags": ["bench-only"]},
        )
        assert upd_node.config.drain is True
        assert upd_node.config.max_uma_fraction == 0.75
        assert "bench-only" in upd_node.all_tags
        store.update_node_config("m4-pro", {"drain": False})
        with pytest.raises(ValidationError):
            store.update_node_config("m4-pro", {"max_uma_fraction": 1.5})

        # Artifact registration + fencing verification + strictly read-only status.
        store.submit_job(JobSpec.from_profile(Profile.GPU, ["python", "g.py"]), job_id="j1", now=10.0)
        claimed = store.claim_next_job("m4-pro", now=11.0, lease_ttl_sec=10.0)
        assert claimed.job is not None
        store.verify_job_fencing("j1", "m4-pro", claimed.job.fencing_token, now=15.0)
        with pytest.raises(FencingAbortError):
            store.verify_job_fencing("j1", "m4-pro", claimed.job.fencing_token, now=25.0)

        with_art = store.add_job_artifact("j1", "m4-pro", claimed.job.fencing_token, "metrics.json", now=15.0)
        assert with_art.artifact_ids == ["metrics.json"]

        # Read-only status after lease expiry MUST NOT mutate job state in SQLite!
        status = store.build_cluster_status(include_why=True, now=500.0)
        assert len(status.jobs) == 1
        assert status.jobs[0].state == JobState.RUNNING
        assert store.get_job("j1").state == JobState.RUNNING
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 9. Regression Tests for Blind Code Reviewer Findings (P0-1 through P2-9)
# ---------------------------------------------------------------------------


def test_p0_1_thread_conn_cleanup_on_exit_and_close_race(tmp_path: Path) -> None:
    """Exited worker threads must release and close their SQLite connections on GC."""
    store = StateStore(tmp_path / "conn_leak.db")
    captured_conns: list[sqlite3.Connection] = []
    cap_lock = threading.Lock()
    try:
        def worker() -> None:
            queues = store.list_queues()
            assert len(queues) >= 3
            holder = getattr(store._local, "holder", None)
            assert holder is not None
            with cap_lock:
                captured_conns.append(holder.conn)

        threads = [threading.Thread(target=worker) for _ in range(30)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()
        del threads
        gc.collect()

        # Only the main thread's connection (<= 1) should remain tracked, NOT 31!
        assert len(store._connections) <= 1
        assert len(captured_conns) == 30
        # Every worker thread's SQLite connection must actually have been closed by finalize.
        for conn in captured_conns:
            with pytest.raises(sqlite3.ProgrammingError):
                conn.execute("SELECT 1")
    finally:
        store.close()

    assert len(store._connections) == 0
    with pytest.raises(RuntimeError, match="closed"):
        store.list_queues()

    # Verify close() race: if store closes after _open_connection() and before lock registration,
    # the newly opened connection is closed immediately and RuntimeError is raised.
    store2 = StateStore(tmp_path / "conn_race.db")
    opened_in_race: list[sqlite3.Connection] = []
    orig_open = store2._open_connection

    def racing_open() -> sqlite3.Connection:
        c = orig_open()
        opened_in_race.append(c)
        store2.close()
        return c

    store2._open_connection = racing_open  # type: ignore[method-assign]
    err_holder: list[BaseException] = []

    def racing_worker() -> None:
        try:
            store2.list_queues()
        except BaseException as exc:
            err_holder.append(exc)

    t = threading.Thread(target=racing_worker)
    t.start()
    t.join(timeout=5.0)
    assert len(err_holder) == 1 and isinstance(err_holder[0], RuntimeError)
    assert len(opened_in_race) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened_in_race[0].execute("SELECT 1")
    assert len(store2._connections) == 0


def test_p1_2_stale_strict_reservation_cleared_on_pause_claim_tune_and_not_before(
    tmp_path: Path,
) -> None:
    """Paused gpu queue, sibling claim, tune_job, and future not_before clear strict reservations."""
    store = StateStore(tmp_path / "stale_res.db")
    try:
        store.register_node(
            "m4-a",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=10.0,
        )
        store.register_node(
            "m4-b",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=10.0,
        )
        # c1 running on m4-a; b1 (strict) and c2 (cpu) queued.
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "c1.py"], cpu_cores=2, mem_gb=2.0),
            job_id="c1",
            now=10.0,
        )
        c1_claim = store.claim_next_job("m4-a", now=11.0)
        assert c1_claim.job is not None and c1_claim.job.job_id == "c1"

        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "b1.py"], quiesce="strict", mem_gb=8.0),
            job_id="b1",
            now=12.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "c2.py"], cpu_cores=2, mem_gb=2.0),
            job_id="c2",
            now=13.0,
        )

        # m4-a reserves b1 for strict drain.
        drain_res = store.claim_next_job("m4-a", now=14.0)
        assert drain_res.needs_strict_drain is True
        assert drain_res.reserved_job_id == "b1"
        assert store.get_node("m4-a").reserved_strict_job_id == "b1"

        # Case 1: Pause gpu queue -> stale strict reservation MUST clear so c2 is admitted immediately!
        store.update_queue("gpu", {"paused": True}, now=15.0)
        c2_claim = store.claim_next_job("m4-a", now=16.0)
        assert c2_claim.job is not None and c2_claim.job.job_id == "c2"
        assert store.get_node("m4-a").reserved_strict_job_id is None

        # Unpause gpu queue, finish c2, re-reserve b1 on m4-a (while c1 still runs).
        store.update_queue("gpu", {"paused": False}, now=17.0)
        store.complete_job("c2", "m4-a", c2_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=18.0)
        drain_res2 = store.claim_next_job("m4-a", now=19.0)
        assert drain_res2.needs_strict_drain is True
        assert store.get_node("m4-a").reserved_strict_job_id == "b1"

        # Case 2: tune_job clears any node reservations pointing at b1.
        store.tune_job("b1", {"priority": -5}, now=20.0)
        assert store.get_node("m4-a").reserved_strict_job_id is None

        # Re-reserve b1 on m4-a, then sibling m4-b claims b1 -> m4-a's reservation MUST clear too!
        drain_res3 = store.claim_next_job("m4-a", now=21.0)
        assert drain_res3.needs_strict_drain is True
        assert store.get_node("m4-a").reserved_strict_job_id == "b1"
        b1_on_b = store.claim_next_job("m4-b", now=22.0)
        assert b1_on_b.job is not None and b1_on_b.job.job_id == "b1"
        assert store.get_node("m4-a").reserved_strict_job_id is None

        # Case 3: Reserved job with not_before > now is treated as stale.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "b2.py"], quiesce="strict", mem_gb=8.0, retries=1, retry_backoff_sec=50.0
            ),
            job_id="b2",
            now=23.0,
        )
        store.complete_job("b1", "m4-b", b1_on_b.job.fencing_token, JobState.SUCCEEDED, 0, now=24.0)
        # m4-a reserves b2 while c1 runs, then m4-b claims & fails b2 -> backoff not_before=76.0.
        assert store.claim_next_job("m4-a", now=25.0).needs_strict_drain is True
        b2_on_b = store.claim_next_job("m4-b", now=25.5)
        assert b2_on_b.job is not None and b2_on_b.job.job_id == "b2"
        store.complete_job("b2", "m4-b", b2_on_b.job.fencing_token, JobState.FAILED, 1, now=26.0)
        assert store.get_job("b2").not_before == 76.0
        # Force a stale reservation on m4-a for b2 and confirm claim_next_job clears it immediately.
        with store._write_tx() as tx:
            tx.execute("UPDATE nodes SET reserved_strict_job_id = 'b2' WHERE node_id = 'm4-a'")
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "c3.py"], cpu_cores=2, mem_gb=2.0),
            job_id="c3",
            now=27.0,
        )
        c3_claim = store.claim_next_job("m4-a", now=28.0)
        assert c3_claim.job is not None and c3_claim.job.job_id == "c3"
        assert store.get_node("m4-a").reserved_strict_job_id is None
    finally:
        store.close()


def test_p1_3_release_claim_respects_cancel_requested_and_cascades_dag(tmp_path: Path) -> None:
    """cancel_job + release_claim must transition to CANCELLED and cascade on_dep_fail='cancel'."""
    store = StateStore(tmp_path / "release_cancel.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "parent.py"]),
            job_id="parent",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "child.py"], depends_on=["parent"], on_dep_fail="cancel"
            ),
            job_id="child-cancel",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "cleanup.py"], depends_on=["parent"], on_dep_fail="run"
            ),
            job_id="child-run",
            now=100.0,
        )

        claimed = store.claim_next_job("m4-pro", now=101.0)
        assert claimed.job is not None and claimed.job.job_id == "parent"
        token = claimed.job.fencing_token

        cancelling = store.cancel_job("parent", now=102.0, reason="operator_cancel")
        assert cancelling.state == JobState.RUNNING
        assert cancelling.cancel_requested is True

        released = store.release_claim(
            "parent", "m4-pro", token, reason="external_flock_busy", now=103.0
        )
        assert released.state == JobState.CANCELLED
        assert released.finished_at == 103.0
        assert released.node_id is None
        assert released.lease_expires_at is None
        assert released.fencing_token == token + 1
        assert released.failure_reason == "operator_cancel"

        # Dependents must cascade cleanly instead of staying pending forever.
        assert store.get_job("child-cancel").state == JobState.DEP_FAILED
        assert store.get_job("child-run").state == JobState.QUEUED

        # Old token must remain permanently fenced off.
        with pytest.raises(FencingAbortError):
            store.renew_lease("parent", "m4-pro", token, now=104.0)
    finally:
        store.close()


def test_p1_4_strict_bench_drains_ane_and_gpu_without_livelock(tmp_path: Path) -> None:
    """Urgent exclusive_bench must set needs_strict_drain=True when ane_light or gpu_decode runs."""
    policy = BoPFAgedSJFPolicy()
    node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=30.0,
            agx_util_pct=85.0,
            swap_delta_10s_mib=0.0,
        ),
    )
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    active_gpu = JobRecord(
        job_id="gpu-running",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "dec.py"], mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_ane = JobRecord(
        job_id="ane-running",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ocr.py"], mem_gb=0.8),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    urgent_bench = JobRecord(
        job_id="bench-urgent",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", priority=-10, mem_gb=8.0),
    )

    # 1) Active gpu_decode (same gpu queue, max_concurrent=1, high managed AGX util):
    #    urgent exclusive_bench MUST request strict drain rather than failing queue_max_concurrent.
    dec_gpu = policy.can_node_admit(node, q_gpu, urgent_bench, [active_gpu])
    assert dec_gpu.admitted is False
    assert dec_gpu.needs_strict_drain is True
    assert dec_gpu.reason == "strict_needs_drain"

    # 2) Active ane_light (low AGX util): urgent exclusive_bench MUST request strict drain!
    node_ane = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=35.0,
            agx_util_pct=0.5,
            swap_delta_10s_mib=0.0,
        ),
    )
    dec_ane = policy.can_node_admit(node_ane, q_gpu, urgent_bench, [active_ane])
    assert dec_ane.admitted is False
    assert dec_ane.needs_strict_drain is True
    assert dec_ane.reason == "strict_needs_drain"

    # 3) End-to-end store test: while ane_light is active, urgent exclusive_bench prevents a
    #    lower-priority gpu_decode from slipping ahead; and while gpu_decode is active, it prevents
    #    ane_light from slipping ahead!
    store = StateStore(tmp_path / "strict_livelock.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=10.0,
        )
        # Start an ane_light job.
        store.submit_job(
            JobSpec.from_profile(Profile.ANE, ["python", "ane1.py"], mem_gb=0.8),
            job_id="ane-1",
            now=10.0,
        )
        ane_claim = store.claim_next_job("m4-pro", now=11.0)
        assert ane_claim.job is not None and ane_claim.job.job_id == "ane-1"

        # Queue both urgent exclusive_bench and lower-priority gpu_decode.
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", priority=-10, mem_gb=8.0),
            job_id="bench-1",
            now=12.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "dec.py"], priority=0, mem_gb=6.0),
            job_id="gpu-1",
            now=12.5,
        )

        # Next claim MUST drain for bench-1 instead of letting gpu-1 slip ahead!
        drain1 = store.claim_next_job("m4-pro", now=13.0)
        assert drain1.job is None
        assert drain1.needs_strict_drain is True
        assert drain1.reserved_job_id == "bench-1"

        # Finish ane-1 -> bench-1 is claimed immediately!
        store.complete_job("ane-1", "m4-pro", ane_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=14.0)
        b_claim = store.claim_next_job("m4-pro", now=15.0)
        assert b_claim.job is not None and b_claim.job.job_id == "bench-1"
        store.complete_job("bench-1", "m4-pro", b_claim.job.fencing_token, JobState.SUCCEEDED, 0, now=16.0)

        # Now start gpu-1, queue bench-2 (urgent) and ane-2 (normal): ane-2 MUST NOT slip ahead!
        g_claim = store.claim_next_job("m4-pro", now=17.0)
        assert g_claim.job is not None and g_claim.job.job_id == "gpu-1"
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench2.py"], quiesce="strict", priority=-10, mem_gb=8.0),
            job_id="bench-2",
            now=18.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.ANE, ["python", "ane2.py"], priority=0, mem_gb=0.8),
            job_id="ane-2",
            now=18.5,
        )
        drain2 = store.claim_next_job(
            "m4-pro",
            now=19.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.BUSY_MANAGED,
                free_uma_gb=30.0,
                agx_util_pct=92.0,
            ),
        )
        assert drain2.job is None
        assert drain2.needs_strict_drain is True
        assert drain2.reserved_job_id == "bench-2"
        assert store.get_node("m4-pro").reserved_strict_job_id == "bench-2"
    finally:
        store.close()


def test_p1_5_selector_validation_rejects_poison_pills_and_scheduler_guards(
    tmp_path: Path,
) -> None:
    """Poison-pill require/prefer values must fail ValidationError at submit/tune and never crash scheduler."""
    store = StateStore(tmp_path / "poison.db")
    try:
        bad_selectors: list[dict[str, object]] = [
            {"min_mem_gb": "32GB"},
            {"min_mem_gb": True},
            {"min_mem_gb": -4.0},
            {"min_mem_gb": float("nan")},
            {"min_p_cores": "8"},
            {"min_p_cores": True},
            {"min_p_cores": 2.5},
            {"min_perf_cores": -1},
            {"min_cpu_cores": "all"},
            {"min_gpu_cores": False},
            {"min_ane_cores": "16"},
            {"has_nax": "false"},
            {"has_eff_cores": 1},
            {"uses_sme2": "yes"},
        ]
        for bad in bad_selectors:
            with pytest.raises(ValidationError):
                store.submit_job(JobSpec(cmd=["echo", "x"], require=bad))
            with pytest.raises(ValidationError):
                store.submit_job(JobSpec(cmd=["echo", "x"], prefer=bad))

        # Valid job submitted cleanly, then poison tune_job MUST fail ValidationError.
        good = store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["echo", "ok"],
                require={"min_mem_gb": 16, "min_p_cores": 4, "uses_sme2": True},
                prefer={"min_mem_gb": 32.0, "has_nax": False},
            ),
            job_id="good-job",
            now=10.0,
        )
        assert good.state == JobState.QUEUED
        with pytest.raises(ValidationError):
            store.tune_job("good-job", {"require": {"min_mem_gb": "32GB"}})
        with pytest.raises(ValidationError):
            store.tune_job("good-job", {"prefer": {"min_mem_gb": "32GB"}})

        # Defense-in-depth: unvalidated JobRecord with bad require/prefer does not crash scheduler.
        policy = BoPFAgedSJFPolicy()
        node = NodeRecord(node_id="m4-pro", caps=_m4_pro_caps())
        unvalidated = JobRecord(
            job_id="raw",
            spec=JobSpec(
                cmd=["echo", "x"],
                require={"min_mem_gb": "32GB"},
                prefer={"min_mem_gb": "not-a-float"},
            ),
        )
        ok, reason = policy.matches_capabilities(node, unvalidated)
        assert ok is False
        assert "invalid_require_min_mem_gb" in reason
        nscore = policy.score_node_for_job(node, unvalidated)
        assert isinstance(nscore.score, float)
    finally:
        store.close()


def test_p1_6_record_bundle_refresh_and_gc_toctou_and_grace_period(tmp_path: Path) -> None:
    """record_bundle re-upload refreshes created_at; GC respects grace period and lock-rechecks bundles."""
    store = StateStore(tmp_path / "gc_safety.db")
    try:
        storage = tmp_path / "storage"
        (storage / "bundles").mkdir(parents=True)
        (storage / "logs").mkdir(parents=True)

        # 1) record_bundle re-upload refreshes created_at so retention GC does not delete it.
        store.record_bundle("bnd-reuse", "sha-v1", 1024, now=10.0)
        assert store.get_bundle("bnd-reuse")["created_at"] == 10.0
        store.record_bundle("bnd-reuse", "sha-v1", 1024, now=200_000.0)
        assert store.get_bundle("bnd-reuse")["created_at"] == 200_000.0
        (storage / "bundles" / "bnd-reuse.tar.gz").write_bytes(b"r" * 1024)

        # 2) Unlinked/unknown log created within the 60s grace period survives GC even over cap.
        fresh_log = storage / "logs" / "inflight-job.log"
        fresh_log.write_bytes(b"f" * 4096)
        os.utime(fresh_log, (199_980.0, 199_980.0))  # 25s old at now=200_005.0 (< 60s grace)

        # 3) Aged unknown log older than 60s grace IS eligible for retention GC.
        stale_log = storage / "logs" / "ancient-orphan.log"
        stale_log.write_bytes(b"s" * 4096)
        os.utime(stale_log, (10.0, 10.0))

        gc1 = store.gc_completed_artifacts(
            storage,
            max_total_mib=1024.0,
            retention_days=1.0,
            now=200_005.0,
        )
        assert (storage / "bundles" / "bnd-reuse.tar.gz").exists()
        assert fresh_log.exists()
        assert not stale_log.exists()
        assert gc1["deleted_items"] == 1

        # 4) Simulated TOCTOU: bundle becomes referenced by a newly submitted active job AFTER
        #    GC's initial SQLite snapshot, BEFORE bundle deletion -> lock re-check MUST save it!
        store.record_bundle("bnd-race", "sha-race", 2048, now=10.0)
        race_path = storage / "bundles" / "bnd-race.tar.gz"
        race_path.write_bytes(b"x" * 2048)

        orig_read = store._read_execute
        injected = False

        def hook_read(sql: str, params: tuple[object, ...] = ()) -> list[sqlite3.Row]:
            nonlocal injected
            rows = orig_read(sql, params)
            if "FROM bundles" in sql and not injected:
                injected = True
                # Concurrent submit_job links bnd-race right after GC took its DB snapshot!
                store.submit_job(
                    JobSpec.from_profile(
                        Profile.CPU,
                        ["echo", "race"],
                        sync_mode="bundle",
                        bundle_id="bnd-race",
                    ),
                    job_id="race-job",
                    now=200_010.0,
                )
            return rows

        store._read_execute = hook_read  # type: ignore[method-assign]
        gc2 = store.gc_completed_artifacts(
            storage,
            max_total_mib=0.0,
            retention_days=1.0,
            now=200_010.0,
        )
        store._read_execute = orig_read  # type: ignore[method-assign]

        assert race_path.exists()
        assert store.get_bundle("bnd-race")["bundle_id"] == "bnd-race"
        assert str(race_path) not in gc2["deleted_paths"]
    finally:
        store.close()


def test_p1_7_write_tx_commit_busy_retry_and_rollback_unwedges_connection(tmp_path: Path) -> None:
    """Transient COMMIT busy errors retry; unrecoverable COMMIT failure rolls back cleanly."""
    store = StateStore(tmp_path / "commit_tx.db")
    try:
        real_conn = store._get_conn()

        class _ProxyConn:
            def __init__(self, inner: sqlite3.Connection, fail_commits: int, fatal: bool) -> None:
                self._inner = inner
                self._remaining = fail_commits
                self._fatal = fatal
                self.commit_calls = 0

            def execute(self, sql: str, *args: object, **kwargs: object) -> sqlite3.Cursor:
                if sql.strip().upper().startswith("COMMIT"):
                    self.commit_calls += 1
                    if self._remaining > 0:
                        self._remaining -= 1
                        if self._fatal:
                            raise sqlite3.OperationalError("disk I/O error")
                        raise sqlite3.OperationalError("database is locked")
                return self._inner.execute(sql, *args, **kwargs)  # type: ignore[arg-type]

            def __getattr__(self, name: str) -> object:
                return getattr(self._inner, name)

        # Case 1: Transient busy error twice on COMMIT -> retries and commits cleanly.
        orig_get_conn = store._get_conn
        proxy_retry = _ProxyConn(real_conn, fail_commits=2, fatal=False)
        store._get_conn = lambda: proxy_retry  # type: ignore[method-assign, assignment]
        store.record_bundle("bnd-retry", "sha", 10, now=1.0)
        assert proxy_retry.commit_calls == 3
        assert real_conn.in_transaction is False

        # Case 2: Unrecoverable error on COMMIT -> ROLLBACK runs so conn is NOT wedged!
        proxy_fatal = _ProxyConn(real_conn, fail_commits=1, fatal=True)
        store._get_conn = lambda: proxy_fatal  # type: ignore[method-assign, assignment]
        with pytest.raises(sqlite3.OperationalError, match="disk I/O error"):
            store.record_bundle("bnd-fatal", "sha", 10, now=2.0)
        assert real_conn.in_transaction is False

        # Subsequent write on the SAME thread/connection must succeed immediately.
        store._get_conn = orig_get_conn  # type: ignore[method-assign]
        store.record_bundle("bnd-after", "sha", 10, now=3.0)
        assert store.get_bundle("bnd-after")["size_bytes"] == 10
        with pytest.raises(NotFoundError):
            store.get_bundle("bnd-fatal")
    finally:
        store.close()


def test_p2_8_strict_from_dict_bools_validation_errors_and_null_telemetry() -> None:
    """from_dict rejects string bools / bad numbers with ValidationError and handles null telemetry."""
    # String "false" MUST NOT coerce to True via bool("false")!
    with pytest.raises(ValidationError):
        QueueConfig.from_dict({"name": "gpu", "paused": "false"})
    with pytest.raises(ValidationError):
        QueueConfig.from_dict({"name": "gpu", "max_concurrent": "two"})
    with pytest.raises(ValidationError):
        NodeConfig.from_dict({"drain": "false"})
    with pytest.raises(ValidationError):
        NodeConfig.from_dict({"max_uma_fraction": "not-a-float"})
    with pytest.raises(ValidationError):
        NodeConfig.from_dict({"max_log_mib": "huge"})
    with pytest.raises(ValidationError):
        NodeCapabilities.from_dict({"mem_gb": "48GB"})
    with pytest.raises(ValidationError):
        NodeCapabilities.from_dict({"has_nax": "false"})
    with pytest.raises(ValidationError):
        JobRecord.from_dict({"job_id": "j1", "cmd": ["echo"], "fencing_token": "abc"})
    with pytest.raises(ValidationError):
        ClaimResult.from_dict({"needs_strict_drain": "false"})
    with pytest.raises(ValidationError):
        LeaseHeartbeatResult.from_dict({"abort": "false"})
    with pytest.raises(ValidationError):
        LogChunk.from_dict({"offset": "zero"})

    # Explicit JSON null values on optional NodeTelemetry fields coalesce cleanly.
    tel = NodeTelemetry.from_dict(
        {
            "burden_state": None,
            "free_uma_gb": None,
            "swap_used_mib": None,
            "swap_delta_10s_mib": None,
            "vm_pressure": None,
            "thermal_state": None,
            "agx_util_pct": None,
            "gpu_cltm_frac": None,
            "external_contenders": None,
            "external_flock_held": None,
            "active_jobs": None,
            "active_mem_gb": None,
            "active_cpu_cores": None,
            "active_gpu_slots": None,
            "active_ane_slots": None,
            "sampled_at": None,
        }
    )
    assert tel.burden_state == BurdenState.IDLE
    assert tel.free_uma_gb is None
    assert tel.swap_delta_10s_mib == 0.0
    assert tel.vm_pressure == "unknown"
    assert tel.thermal_state == "unknown"
    assert tel.agx_util_pct == 0.0
    assert tel.gpu_cltm_frac == 0.0
    assert tel.external_contenders == 0
    assert tel.external_flock_held is False

    # Scheduler must also guard against directly constructed None telemetry fields.
    policy = BoPFAgedSJFPolicy()
    raw_none_tel = NodeTelemetry(
        free_uma_gb=None,
        swap_delta_10s_mib=None,  # type: ignore[arg-type]
        vm_pressure=None,  # type: ignore[arg-type]
        thermal_state=None,  # type: ignore[arg-type]
        agx_util_pct=None,  # type: ignore[arg-type]
        gpu_cltm_frac=None,  # type: ignore[arg-type]
        external_contenders=None,  # type: ignore[arg-type]
        external_flock_held=None,  # type: ignore[arg-type]
    )
    node = NodeRecord(node_id="m4-pro", caps=_m4_pro_caps(), telemetry=raw_none_tel)
    bench = JobRecord(
        job_id="b1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"], quiesce="strict", mem_gb=4.0),
    )
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    assert policy.can_node_admit(node, q_gpu, bench, []).admitted is True
    assert isinstance(policy.score_node_for_job(node, bench).score, float)


def test_p2_9_sme2_stale_node_not_before_explain_full_rankings_ttl_and_protocol(
    tmp_path: Path,
) -> None:
    """Verify SME2 matching, stale node blocking, explain_ranking backoff, full queued rankings,
    non-finite lease_ttl_sec rejection, and CoordinatorClient.complete_job receipt annotation.
    """
    policy = BoPFAgedSJFPolicy()
    linux_no_sme2 = NodeRecord(node_id="linux-x64", caps=_linux_cpu_caps())
    m4_with_sme2 = NodeRecord(node_id="m4-pro", caps=_m4_pro_caps())
    sme2_job = JobRecord(
        job_id="sme2-job",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "gemm.py"], require={"uses_sme2": True}),
    )
    ok_linux, reason_linux = policy.matches_capabilities(linux_no_sme2, sme2_job)
    assert ok_linux is False
    assert reason_linux == "node_has_no_sme2"
    assert policy.matches_capabilities(m4_with_sme2, sme2_job)[0] is True

    # Stale node must not be treated as online!
    stale_node = NodeRecord(
        node_id="m4-stale",
        caps=_m4_pro_caps(),
        status="stale",
        telemetry=NodeTelemetry(free_uma_gb=36.0),
    )
    dec_stale = policy.can_node_admit(
        stale_node, QueueConfig(name="cpu", max_concurrent=4), sme2_job, []
    )
    assert dec_stale.admitted is False
    assert dec_stale.reason == "node_stale"

    # Store checks: non-finite lease_ttl_sec, not_before in explain_ranking, full queued rankings.
    store = StateStore(tmp_path / "p2_9.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        for bad_ttl in (0.0, -5.0, float("nan"), float("inf"), float("-inf"), True):
            with pytest.raises(ValidationError):
                store.claim_next_job("m4-pro", now=100.0, lease_ttl_sec=bad_ttl)  # type: ignore[arg-type]

        # Submit an older job that retries with backoff, plus 5 newer jobs; build_cluster_status
        # with limit=2 MUST still include all queued jobs (including oldest!) in rankings!
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["python", "oldest.py"], retries=1, retry_backoff_sec=30.0
            ),
            job_id="j-oldest",
            now=100.0,
        )
        c = store.claim_next_job("m4-pro", now=101.0)
        assert c.job is not None
        for bad_ttl in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValidationError):
                store.renew_lease(
                    "j-oldest", "m4-pro", c.job.fencing_token, now=102.0, lease_ttl_sec=bad_ttl  # type: ignore[arg-type]
                )
        store.complete_job("j-oldest", "m4-pro", c.job.fencing_token, JobState.FAILED, 1, now=105.0)
        assert store.get_job("j-oldest").not_before == 135.0

        for idx in range(5):
            store.submit_job(
                JobSpec.from_profile(Profile.CPU, ["python", f"new{idx}.py"], est_sec=60.0),
                job_id=f"j-new-{idx}",
                now=110.0 + idx,
            )

        status = store.build_cluster_status(include_why=True, limit=2, now=120.0)
        assert len(status.jobs) == 2  # jobs list respects limit=2
        ranked_ids = {r["job_id"] for r in status.rankings}
        assert len(status.rankings) == 6  # rankings includes ALL queued jobs!
        assert "j-oldest" in ranked_ids

        oldest_rank = next(r for r in status.rankings if r["job_id"] == "j-oldest")
        assert oldest_rank["eligible_nodes"] == []
        assert oldest_rank["backoff_remaining_sec"] == 15.0
        assert "not_before_backoff" in oldest_rank["summary"]
        assert oldest_rank["blocked_nodes"][0]["reason"].startswith("not_before_backoff")
    finally:
        store.close()

    # Protocol: CoordinatorClient.complete_job receipt parameter accepts JobReceipt.
    sig = inspect.signature(CoordinatorClient.complete_job)
    receipt_ann = str(sig.parameters["receipt"].annotation)
    assert "JobReceipt" in receipt_ann


def test_strict_admits_when_only_pausable_cpu_jobs_paused_under_reserving_strict(
    tmp_path: Path,
) -> None:
    """Strict bench admits under RESERVING_STRICT + active_jobs==0 when only pausable CPU jobs remain,
    while preserving UMA memory accounting for SIGSTOP'd processes and rejecting non-pausable/GPU/ANE jobs."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    pausable_cpu = JobRecord(
        job_id="cpu-pausable",
        spec=JobSpec.from_profile(
            Profile.CPU,
            ["python", "worker.py"],
            mem_gb=4.0,
            pausable=True,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    nonpausable_cpu = JobRecord(
        job_id="cpu-nonpausable",
        spec=JobSpec.from_profile(
            Profile.CPU,
            ["python", "critical.py"],
            mem_gb=2.0,
            pausable=False,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_gpu = JobRecord(
        job_id="gpu-running",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "decode.py"], mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_ane = JobRecord(
        job_id="ane-running",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ocr.py"], mem_gb=0.8),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    bench = JobRecord(
        job_id="bench-strict",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
    )

    # 1. Before agent enters RESERVING_STRICT (BUSY_MANAGED, active_jobs=1): still requires strict drain.
    busy_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=30.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            active_jobs=1,
        ),
    )
    dec_busy = policy.can_node_admit(busy_node, q_gpu, bench, [pausable_cpu])
    assert dec_busy.admitted is False
    assert dec_busy.needs_strict_drain is True

    # 2. In RESERVING_STRICT but active_jobs=1 (CPU job not yet SIGSTOP'd): still requires strict drain.
    reserving_unpaused = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        reserved_strict_job_id="bench-strict",
        telemetry=NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=30.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            active_jobs=1,
        ),
    )
    dec_unpaused = policy.can_node_admit(reserving_unpaused, q_gpu, bench, [pausable_cpu])
    assert dec_unpaused.admitted is False
    assert dec_unpaused.needs_strict_drain is True

    # 3. In RESERVING_STRICT with active_jobs==0 and ONLY pausable=True CPU jobs: ADMITTED!
    reserving_paused = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        reserved_strict_job_id="bench-strict",
        telemetry=NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=30.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            active_jobs=0,
        ),
    )
    dec_admit = policy.can_node_admit(reserving_paused, q_gpu, bench, [pausable_cpu])
    assert dec_admit.admitted is True
    assert dec_admit.reason == "admitted_strict"

    # 4. Mixed pausable + non-pausable CPU jobs: MUST still drain non-pausable job!
    dec_mixed = policy.can_node_admit(
        reserving_paused, q_gpu, bench, [pausable_cpu, nonpausable_cpu]
    )
    assert dec_mixed.admitted is False
    assert dec_mixed.needs_strict_drain is True

    # 5. Active GPU or ANE alongside pausable CPU: MUST still drain!
    dec_with_gpu = policy.can_node_admit(
        reserving_paused, q_gpu, bench, [pausable_cpu, active_gpu]
    )
    assert dec_with_gpu.admitted is False
    assert dec_with_gpu.needs_strict_drain is True

    dec_with_ane = policy.can_node_admit(
        reserving_paused, q_gpu, bench, [pausable_cpu, active_ane]
    )
    assert dec_with_ane.admitted is False
    assert dec_with_ane.needs_strict_drain is True

    # 6. SIGSTOP'd pausable CPU job STILL counts toward active_mem_gb UMA budget!
    #    m4_pro has 48.0 GB * 0.78 = 37.44 GB max UMA. 31.0 + 8.0 = 39.0 > 37.44 -> rejected!
    heavy_pausable_cpu = JobRecord(
        job_id="cpu-heavy-paused",
        spec=JobSpec.from_profile(
            Profile.CPU,
            ["python", "big.py"],
            mem_gb=31.0,
            pausable=True,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    dec_mem = policy.can_node_admit(reserving_paused, q_gpu, bench, [heavy_pausable_cpu])
    assert dec_mem.admitted is False
    assert dec_mem.needs_strict_drain is False
    assert dec_mem.reason.startswith("uma_budget_exceeded")

    # 7. StateStore two-step claim flow: claim 1 sets strict reservation -> claim 2 admits bench
    #    while pausable CPU job remains RUNNING in SQLite.
    store = StateStore(tmp_path / "pausable_strict_store.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "cpu.py"], mem_gb=4.0, pausable=True),
            job_id="cpu-1",
            now=100.0,
        )
        c_cpu = store.claim_next_job("m4-pro", now=101.0)
        assert c_cpu.job is not None and c_cpu.job.job_id == "cpu-1"

        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
            job_id="bench-1",
            now=102.0,
        )
        # First claim with BUSY_MANAGED + active_jobs=1 requests strict drain & reserves bench-1.
        c1 = store.claim_next_job(
            "m4-pro",
            now=103.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.BUSY_MANAGED,
                free_uma_gb=32.0,
                active_jobs=1,
            ),
        )
        assert c1.job is None
        assert c1.needs_strict_drain is True
        assert c1.reserved_job_id == "bench-1"

        # Second claim after agent SIGSTOPs cpu-1 (RESERVING_STRICT, active_jobs=0) admits bench-1!
        c2 = store.claim_next_job(
            "m4-pro",
            now=104.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.RESERVING_STRICT,
                free_uma_gb=32.0,
                active_jobs=0,
            ),
        )
        assert c2.job is not None and c2.job.job_id == "bench-1"
        assert c2.needs_strict_drain is False
        assert store.get_job("cpu-1").state == JobState.RUNNING
        assert store.get_job("bench-1").state == JobState.RUNNING

        # 8. P1-2 regression: after bench-1 completes, stale DB telemetry still has
        #    (RESERVING_STRICT, active_jobs=0) with reserved_strict_job_id=None while cpu-1 is
        #    unpaused/running. A second strict bench-2 MUST NOT bypass strict_needs_drain in
        #    either claim_next_job(telemetry=None) or explain_ranking!
        store.complete_job(
            "bench-1",
            "m4-pro",
            int(c2.job.fencing_token),
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=105.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench2.py"], quiesce="strict", mem_gb=8.0),
            job_id="bench-2",
            now=106.0,
        )
        st = store.build_cluster_status(include_why=True, now=106.5)
        b2_rank = next(r for r in st.rankings if r["job_id"] == "bench-2")
        assert b2_rank["eligible_nodes"] == []
        assert any(
            b["node_id"] == "m4-pro" and b["needs_strict_drain"] is True
            for b in b2_rank["blocked_nodes"]
        )

        c3 = store.claim_next_job("m4-pro", now=107.0, telemetry=None)
        assert c3.job is None
        assert c3.needs_strict_drain is True
        assert c3.reserved_job_id == "bench-2"

        # 9. P1-2: While m4-pro has reserved_strict_job_id="bench-2", a different strict job
        #    bench-3 is rejected with node_reserved_strict.
        node_reserved_b2 = store.get_node("m4-pro")
        assert node_reserved_b2 is not None and node_reserved_b2.reserved_strict_job_id == "bench-2"
        bench3 = JobRecord(
            job_id="bench-3",
            spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench3.py"], quiesce="strict", mem_gb=8.0),
        )
        dec_other = policy.can_node_admit(node_reserved_b2, q_gpu, bench3, [pausable_cpu])
        assert dec_other.admitted is False
        assert dec_other.reason == "node_reserved_strict"
    finally:
        store.close()

    # 10. P1-1 regression: strict job sharing a queue at max_concurrent with paused pausable CPU
    #     job(s) is admitted on claim2 instead of hitting queue_max_concurrent and thrashing!
    store_shared = StateStore(tmp_path / "pausable_shared_queue.db")
    try:
        store_shared.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=200.0,
        )
        store_shared.upsert_queue(QueueConfig(name="shared-q", max_concurrent=1), now=200.0)
        store_shared.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["python", "cpu.py"],
                queue="shared-q",
                mem_gb=4.0,
                pausable=True,
            ),
            job_id="shared-cpu-1",
            now=200.0,
        )
        c_scpu = store_shared.claim_next_job("m4-pro", now=201.0)
        assert c_scpu.job is not None and c_scpu.job.job_id == "shared-cpu-1"

        store_shared.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["python", "strict_cpu.py"],
                queue="shared-q",
                quiesce=QuiesceMode.STRICT,
                mem_gb=4.0,
            ),
            job_id="shared-strict-1",
            now=202.0,
        )
        c_s1 = store_shared.claim_next_job(
            "m4-pro",
            now=203.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.BUSY_MANAGED,
                free_uma_gb=32.0,
                active_jobs=1,
            ),
        )
        assert c_s1.job is None
        assert c_s1.needs_strict_drain is True
        assert c_s1.reserved_job_id == "shared-strict-1"

        c_s2 = store_shared.claim_next_job(
            "m4-pro",
            now=204.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.RESERVING_STRICT,
                free_uma_gb=32.0,
                active_jobs=0,
            ),
        )
        assert c_s2.job is not None and c_s2.job.job_id == "shared-strict-1"
        assert c_s2.needs_strict_drain is False
    finally:
        store_shared.close()


# ---------------------------------------------------------------------------
# 10. Core Iteration Features (fs-sgkq, fs-tvaw, fs-h6n7, fs-t1ut, fs-hv9y)
# ---------------------------------------------------------------------------


def test_new_profiles_fields_wall_timeout_and_row61_helper() -> None:
    from fast_worker.models import (
        MEM_WORKLOAD_CLASSES,
        NON_PAUSABLE_WORKLOAD_CLASSES,
        compute_valid_row61,
        effective_wall_timeout_sec,
        sanitize_log_line,
    )

    assert WorkloadClass.MEM_HEAVY in MEM_WORKLOAD_CLASSES
    assert WorkloadClass.MEM_HEAVY in NON_PAUSABLE_WORKLOAD_CLASSES

    # mem-heavy and express profile presets.
    mem_spec = JobSpec.from_profile("mem-heavy", ["cargo", "build", "--release"])
    assert mem_spec.queue == "mem"
    assert mem_spec.workload_class == WorkloadClass.MEM_HEAVY
    assert mem_spec.mem_gb == 6.0
    assert mem_spec.min_free_mem_gb == 2.0
    assert mem_spec.min_free_swap_mb == 2048.0
    assert mem_spec.cpu_cores == 2
    assert mem_spec.pausable is False
    assert mem_spec.quiesce == QuiesceMode.NONE

    # Queue <-> WorkloadClass inference for mem queue, and pausable rejection.
    inferred_mem = JobSpec(cmd=["echo", "m"], queue="mem")
    assert inferred_mem.workload_class == WorkloadClass.MEM_HEAVY
    inferred_q = JobSpec(cmd=["echo", "m"], workload_class=WorkloadClass.MEM_HEAVY)
    assert inferred_q.queue == "mem"
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "m"], workload_class=WorkloadClass.MEM_HEAVY, pausable=True).validate()

    express_spec = JobSpec.from_profile("express", ["pytest", "-q", "tests/unit_gpu.py"])
    assert express_spec.queue == "gpu"
    assert express_spec.workload_class == WorkloadClass.GPU_DECODE
    assert express_spec.est_sec == 20.0
    assert express_spec.timeout_sec == 60.0
    assert express_spec.mem_gb == 4.0
    assert express_spec.quiesce == QuiesceMode.NONE
    assert express_spec.pausable is False

    # New JobSpec fields normalization, delegation, and JSON round-trip.
    rich_spec = JobSpec(
        cmd=["python", "eval.py"],
        est_sec=100.0,
        tags=(" eval ", "nightly", "eval", "  ", "m4"),
        dedupe_key="  nightly-eval-01  ",
        unbounded=False,
        stall_timeout_sec=180.0,
        preflight_cmd="git status --short",
        min_free_swap_mb=512.0,
        cow_overlay=True,
        artifact_sync_mode="rsync",
        est_sec_auto=True,
    )
    rich_spec.validate()
    assert rich_spec.tags == ("eval", "nightly", "m4")
    assert rich_spec.dedupe_key == "nightly-eval-01"
    roundtripped_spec = JobSpec.from_dict(json.loads(json.dumps(rich_spec.to_dict())))
    assert roundtripped_spec.to_dict() == rich_spec.to_dict()
    assert roundtripped_spec.tags == ("eval", "nightly", "m4")

    # Validation failures on new JobSpec fields.
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], tags="not-a-tuple").validate()  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], tags=tuple(f"t{i}" for i in range(33))).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], tags=("a" * 65,)).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], tags=("bad\x00tag",)).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], dedupe_key="k" * 129).validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], dedupe_key="bad\nkey").validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], unbounded="true").validate()  # type: ignore[arg-type]
    for bad_stall in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            JobSpec(cmd=["echo", "x"], stall_timeout_sec=bad_stall).validate()  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], preflight_cmd="   ").validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], preflight_cmd="echo \x00 hi").validate()
    for bad_swap in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            JobSpec(cmd=["echo", "x"], min_free_swap_mb=bad_swap).validate()  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], cow_overlay="yes").validate()  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], artifact_sync_mode="scp").validate()
    with pytest.raises(ValidationError):
        JobSpec(cmd=["echo", "x"], est_sec_auto="no").validate()  # type: ignore[arg-type]

    # effective_wall_timeout_sec helper on both JobSpec and JobRecord.
    s_default_short = JobSpec(cmd=["echo", "a"], est_sec=100.0)
    assert effective_wall_timeout_sec(s_default_short) == 700.0  # max(300, 700)
    s_default_long = JobSpec(cmd=["echo", "b"], est_sec=500.0)
    assert effective_wall_timeout_sec(s_default_long) == 1500.0  # max(1500, 1100)
    s_unbounded = JobSpec(cmd=["echo", "c"], est_sec=100.0, unbounded=True)
    assert effective_wall_timeout_sec(s_unbounded) is None
    s_explicit = JobSpec(cmd=["echo", "d"], est_sec=100.0, timeout_sec=45.0, unbounded=True)
    assert effective_wall_timeout_sec(s_explicit) == 45.0

    rec = JobRecord(
        job_id="job-rich",
        spec=rich_spec,
        last_output_at=1234.5,
        last_log_line="\x1b[32mstep 10\x00\x07\t" + ("x" * 300) + "\n",
    )
    assert effective_wall_timeout_sec(rec) == 700.0
    assert rec.tags == ("eval", "nightly", "m4")
    assert rec.dedupe_key == "nightly-eval-01"
    assert rec.stall_timeout_sec == 180.0
    assert rec.preflight_cmd == "git status --short"
    assert rec.min_free_swap_mb == 512.0
    assert rec.cow_overlay is True
    assert rec.artifact_sync_mode == "rsync"
    assert rec.est_sec_auto is True
    assert rec.last_output_at == 1234.5
    assert rec.last_log_line is not None
    assert len(rec.last_log_line) == 240
    assert "\x1b" not in rec.last_log_line
    assert "\x00" not in rec.last_log_line
    assert rec.last_log_line.startswith("step 10 ")
    assert sanitize_log_line(None) is None
    assert JobRecord.from_dict(rec.to_dict()).to_dict() == rec.to_dict()

    # NodeConfig.min_free_swap_mb & NodeTelemetry new fields round-trip.
    cfg = NodeConfig(min_free_swap_mb=2048.0)
    cfg.validate()
    assert NodeConfig.from_dict(cfg.to_dict()).min_free_swap_mb == 2048.0
    NodeConfig(min_free_swap_mb=0.0).validate()
    with pytest.raises(ValidationError):
        NodeConfig(min_free_swap_mb=-10.0).validate()

    tel = NodeTelemetry(swap_free_mib=4096.0, external_flock_holder="pid=4242 python bench.py")
    assert NodeTelemetry.from_dict(tel.to_dict()).to_dict() == tel.to_dict()
    assert NodeTelemetry.from_dict({"swap_free_mib": None, "external_flock_holder": None}).swap_free_mib is None

    # JobReceipt git metadata & compute_valid_row61 helper.
    clean_receipt = JobReceipt(
        job_id="b1",
        state="succeeded",
        exit_code=0,
        swap_delta_mib=0.0,
        agx_util_start_pct=1.2,
        gpu_cltm_frac=0.0,
        quiescence_contenders_start=0,
        git_head="abc123def",
        git_dirty=False,
        valid_row61=True,
    )
    assert JobReceipt.from_dict(clean_receipt.to_dict()).to_dict() == clean_receipt.to_dict()
    assert compute_valid_row61(clean_receipt) is True
    assert compute_valid_row61({"exit_code": 0}) is True
    assert compute_valid_row61(JobReceipt(exit_code=1, state="failed")) is False
    assert compute_valid_row61(JobReceipt(exit_code=None, state="timed_out")) is False
    assert compute_valid_row61(JobReceipt(exit_code=0, state="failed")) is False
    assert compute_valid_row61(JobReceipt(exit_code=0, swap_delta_mib=0.5)) is False
    assert compute_valid_row61(JobReceipt(exit_code=0, quiescence_contenders_start=1)) is False
    assert compute_valid_row61(JobReceipt(exit_code=0, agx_util_start_pct=5.0)) is False
    assert compute_valid_row61(JobReceipt(exit_code=0, gpu_cltm_frac=0.20)) is False
    assert compute_valid_row61({"exit_code": 0, "quiescence_passed": False}) is False
    assert compute_valid_row61({"exit_code": 0, "external_contenders_pre": 2}) is False
    assert compute_valid_row61({"exit_code": 0, "cltm_clamped": True}) is False
    assert compute_valid_row61({"exit_code": 0, "recovery_count_delta": 1}) is False
    assert compute_valid_row61({"exit_code": 0, "agx_util_pre_pct": 6.5}) is False
    assert compute_valid_row61(
        JobReceipt(exit_code=0, extra={"recovery_count_delta": 0, "quiescence_passed": True})
    ) is True


def test_protocol_gc_heartbeat_submit_and_status_etas_roundtrip() -> None:
    assert protocol.ROUTE_GC == "/v1/gc"

    spec = JobSpec.from_profile(
        Profile.MEM_HEAVY,
        ["python", "index.py"],
        tags=("idx", "nightly"),
        dedupe_key="idx-v1",
        stall_timeout_sec=120.0,
        preflight_cmd="true",
        cow_overlay=True,
        artifact_sync_mode="rsync",
        est_sec_auto=True,
    )
    payload = protocol.build_submit_payload(spec)
    assert payload["tags"] == ["idx", "nightly"]
    assert payload["dedupe_key"] == "idx-v1"
    assert payload["min_free_swap_mb"] == 2048.0
    assert payload["cow_overlay"] is True
    assert payload["artifact_sync_mode"] == "rsync"
    assert payload["est_sec_auto"] is True

    rec = JobRecord(job_id="job-1", spec=spec)
    sub_res = protocol.SubmitJobResult(job=rec, deduped=True)
    assert protocol.SubmitJobResult.from_dict(sub_res.to_dict()).to_dict() == sub_res.to_dict()
    # Backward-compatible flattened JobRecord parsing.
    flat_parsed = protocol.SubmitJobResult.from_dict(rec.to_dict())
    assert flat_parsed.job.job_id == "job-1"
    assert flat_parsed.deduped is False

    hb = protocol.JobHeartbeatPayload(
        node_id="m4-pro",
        fencing_token=3,
        lease_ttl_sec=45.0,
        last_output_at=500.25,
        last_log_line="\x1b[31mepoch 4\n",
    )
    hb_rt = protocol.JobHeartbeatPayload.from_dict(hb.to_dict())
    assert hb_rt.last_output_at == 500.25
    assert hb_rt.last_log_line == "epoch 4"
    with pytest.raises(ValidationError):
        protocol.JobHeartbeatPayload.from_dict({"node_id": "m4", "fencing_token": 1, "lease_ttl_sec": 0})

    gc_req = protocol.GcRequest(older_than_sec=3600.0, dry_run=True)
    assert protocol.GcRequest.from_dict(gc_req.to_dict()).to_dict() == gc_req.to_dict()
    with pytest.raises(ValidationError):
        protocol.GcRequest.from_dict({"older_than_sec": -1.0})

    gc_res = protocol.GcResult(
        dry_run=False,
        older_than_sec=3600.0,
        pruned_jobs=2,
        pruned_job_ids=["j1", "j2"],
        removed_files=3,
        freed_bytes=8192,
    )
    assert protocol.GcResult.from_dict(gc_res.to_dict()).to_dict() == gc_res.to_dict()

    status = ClusterStatus(
        server_time=100.0,
        etas={"job-1": {"start_eta_sec": 10.0, "done_eta_sec": 70.0, "overrun_sec": 0.0}},
    )
    assert ClusterStatus.from_dict(status.to_dict()).to_dict() == status.to_dict()
    # Legacy status dict without etas key defaults to {}.
    legacy_status = ClusterStatus.from_dict({"nodes": [], "queues": [], "jobs": [], "server_time": 5.0})
    assert legacy_status.etas == {}


def test_cross_priority_starvation_promotion_beats_prio0_and_yields_to_urgent(
    tmp_path: Path,
) -> None:
    """Starved priority >= 1 job promotes to effective_priority=0, beats new prio=0, yields to prio<0."""
    store = StateStore(tmp_path / "cross_prio.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=0.0,
        )
        # Submit a priority=1 job at t=0 with max_jumps=4.
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "low.py"], priority=1, est_sec=60.0, max_jumps=4
            ),
            job_id="p1-waiter",
            now=0.0,
        )
        # Four priority=0 jobs arrive later and jump ahead of p1-waiter.
        for idx in range(4):
            t = 10.0 + idx * 5.0
            store.submit_job(
                JobSpec.from_profile(Profile.GPU, ["python", f"p0_{idx}.py"], priority=0, est_sec=10.0),
                job_id=f"p0-{idx}",
                now=t,
            )
            claimed = store.claim_next_job("m4-pro", now=t + 1.0)
            assert claimed.job is not None and claimed.job.job_id == f"p0-{idx}"
            store.complete_job(
                claimed.job.job_id,
                "m4-pro",
                claimed.job.fencing_token,
                JobState.SUCCEEDED,
                0,
                now=t + 2.0,
            )

        assert store.get_job("p1-waiter").jumps_suffered == 4

        # Check score_job & explain_ranking: raw priority stays 1, effective_priority is 0!
        policy = BoPFAgedSJFPolicy()
        q_gpu = store.get_queue("gpu")
        p1_score = policy.score_job(store.get_job("p1-waiter"), q_gpu, now=50.0)
        assert p1_score.starvation_promoted is True
        assert p1_score.promotion_reason == "max_jumps"
        assert p1_score.priority == 1
        assert p1_score.effective_priority == 0
        assert p1_score.sort_key == (0, 0, 0.0, 0.0, "p1-waiter")

        # Submit a brand-new priority=0 job AND an urgent priority=-1 job.
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "p0_new.py"], priority=0, est_sec=5.0),
            job_id="p0-new",
            now=50.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "urgent.py"], priority=-1, est_sec=200.0),
            job_id="urgent-neg1",
            now=51.0,
        )

        status = store.build_cluster_status(include_why=True, now=52.0)
        assert [r["job_id"] for r in status.rankings] == ["urgent-neg1", "p1-waiter", "p0-new"]
        p1_rank = next(r for r in status.rankings if r["job_id"] == "p1-waiter")
        assert p1_rank["priority"] == 1
        assert p1_rank["effective_priority"] == 0

        # Claim order MUST be: urgent (-1) -> starved p1-waiter (eff 0) -> fresh p0-new (0).
        order: list[str] = []
        for step in range(3):
            c = store.claim_next_job("m4-pro", now=55.0 + step)
            assert c.job is not None
            order.append(c.job.job_id)
            store.complete_job(
                c.job.job_id, "m4-pro", c.job.fencing_token, JobState.SUCCEEDED, 0, now=55.5 + step
            )
        assert order == ["urgent-neg1", "p1-waiter", "p0-new"]
    finally:
        store.close()


def test_swap_delta_decoupling_for_normal_gpu_and_free_swap_floor() -> None:
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    q_mem = QueueConfig(name="mem", max_concurrent=1)

    normal_gpu = JobRecord(
        job_id="g-norm",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=6.0, min_free_mem_gb=4.0),
    )
    express_gpu = JobRecord(
        job_id="g-exp",
        spec=JobSpec.from_profile(Profile.EXPRESS, ["pytest", "gpu_unit.py"]),
    )
    urgent_gpu = JobRecord(
        job_id="g-urg",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "u.py"], priority=-10, mem_gb=6.0),
    )
    strict_bench = JobRecord(
        job_id="b-strict",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
    )
    cpu_job = JobRecord(
        job_id="c-1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=2.0),
    )
    mem_job = JobRecord(
        job_id="m-1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["cargo", "build"]),
    )

    # 1) Pure swap_delta spike (with healthy VM/thermal/CLTM/UMA/free_swap):
    #    allows normal non-strict GPU (both IDLE and swap-driven PRESSURED),
    #    while blocking strict bench, CPU, and MEM_HEAVY!
    for state in (BurdenState.IDLE, BurdenState.PRESSURED):
        swap_spike_node = NodeRecord(
            node_id="m4",
            caps=_m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=state,
                free_uma_gb=30.0,
                swap_delta_10s_mib=256.0,
                swap_free_mib=4096.0,
                vm_pressure="normal",
                thermal_state="nominal",
                gpu_cltm_frac=0.0,
            ),
        )
        assert policy.can_node_admit(swap_spike_node, q_gpu, normal_gpu, []).admitted is True
        assert policy.can_node_admit(swap_spike_node, q_gpu, express_gpu, []).admitted is True
        assert policy.can_node_admit(swap_spike_node, q_gpu, strict_bench, []).admitted is False
        assert policy.can_node_admit(swap_spike_node, q_cpu, cpu_job, []).admitted is False
        assert policy.can_node_admit(swap_spike_node, q_mem, mem_job, []).admitted is False

    # 2) Swap spike PLUS vm_pressure="warn" or thermal="serious" or CLTM clamp still blocks normal GPU.
    warn_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_delta_10s_mib=256.0,
            swap_free_mib=4096.0,
            vm_pressure="warn",
        ),
    )
    assert policy.can_node_admit(warn_node, q_gpu, normal_gpu, []).admitted is False

    # 3) Critical VM pressure & critical thermal still hard-block even urgent GPU jobs.
    crit_vm = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(free_uma_gb=30.0, vm_pressure="critical", swap_free_mib=4096.0),
    )
    crit_therm = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(free_uma_gb=30.0, thermal_state="critical", swap_free_mib=4096.0),
    )
    assert policy.can_node_admit(crit_vm, q_gpu, urgent_gpu, []).admitted is False
    assert policy.can_node_admit(crit_therm, q_gpu, urgent_gpu, []).admitted is False

    # 4) Free-swap floor: blocks when swap_free_mib < max(cfg.min_free_swap_mb, job.min_free_swap_mb),
    #    fail-open when swap_free_mib is None, and respects 0.0 disable on node config.
    low_swap_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(free_uma_gb=30.0, swap_free_mib=512.0),
    )
    dec_low = policy.can_node_admit(low_swap_node, q_gpu, normal_gpu, [])
    assert dec_low.admitted is False
    assert dec_low.reason == "pressured_backpressure:low_free_swap(512.0<1024.0)"
    dec_urg_low = policy.can_node_admit(low_swap_node, q_gpu, urgent_gpu, [])
    assert dec_urg_low.admitted is False
    assert dec_urg_low.reason == "low_free_swap(512.0<1024.0)"
    assert policy.can_node_admit(low_swap_node, q_mem, mem_job, []).admitted is False

    # Node floor=0.0 disables node gate for general GPU, but mem-heavy job floor (2048 MiB) still applies.
    no_node_floor = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=0.0),
        telemetry=NodeTelemetry(free_uma_gb=30.0, swap_free_mib=1500.0),
    )
    assert policy.can_node_admit(no_node_floor, q_gpu, normal_gpu, []).admitted is True
    dec_mem_swap = policy.can_node_admit(no_node_floor, q_mem, mem_job, [])
    assert dec_mem_swap.admitted is False
    assert "low_free_swap(1500.0<2048.0)" == dec_mem_swap.reason

    # Fail-open when swap_free_mib is None.
    unknown_swap = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(free_uma_gb=30.0, swap_free_mib=None),
    )
    assert policy.can_node_admit(unknown_swap, q_gpu, normal_gpu, []).admitted is True
    assert policy.can_node_admit(unknown_swap, q_mem, mem_job, []).admitted is True


def test_mem_heavy_queue_admission_flock_independence_and_strict_drain() -> None:
    policy = BoPFAgedSJFPolicy()
    q_mem = QueueConfig(name="mem", max_concurrent=1)
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    mem1 = JobRecord(
        job_id="mem-1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["cargo", "build"]),
    )
    mem1_running = JobRecord(
        job_id="mem-run",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["cargo", "build"]),
        state=JobState.RUNNING,
        node_id="m4",
    )
    bench = JobRecord(
        job_id="bench-1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
    )
    active_bench = JobRecord(
        job_id="bench-run",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=8.0),
        state=JobState.RUNNING,
        node_id="m4",
    )

    # 1) External GPU flock does NOT block mem_heavy!
    flock_node = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=30.0,
            swap_free_mib=4096.0,
            external_flock_held=True,
        ),
    )
    dec_flock = policy.can_node_admit(flock_node, q_mem, mem1, [])
    assert dec_flock.admitted is True
    assert dec_flock.reason == "admitted_mem_heavy"

    # 2) Runs on CPU-only Linux node (no GPU/ANE required).
    linux_node = NodeRecord(
        node_id="linux",
        caps=_linux_cpu_caps(),
        telemetry=NodeTelemetry(free_uma_gb=12.0, swap_free_mib=4096.0),
    )
    assert policy.can_node_admit(linux_node, q_mem, mem1, []).admitted is True

    # 3) mem_heavy respects queue.max_concurrent (default 1, raisable to N while UMA & cores fit; fs-b2am).
    idle_m4 = NodeRecord(
        node_id="m4",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(free_uma_gb=30.0, swap_free_mib=4096.0),
    )
    dec_default_busy = policy.can_node_admit(idle_m4, q_mem, mem1, [mem1_running])
    assert dec_default_busy.admitted is False
    assert dec_default_busy.reason == "queue_max_concurrent(1/1)"

    q_mem_2 = QueueConfig(name="mem", max_concurrent=2)
    dec_raised = policy.can_node_admit(idle_m4, q_mem_2, mem1, [mem1_running])
    assert dec_raised.admitted is True
    assert dec_raised.reason == "admitted_mem_heavy"

    # 4) Active exclusive_bench blocks mem_heavy; incoming exclusive_bench drains active mem_heavy!
    assert policy.can_node_admit(idle_m4, q_mem, mem1, [active_bench]).admitted is False
    dec_drain = policy.can_node_admit(idle_m4, q_gpu, bench, [mem1_running])
    assert dec_drain.admitted is False
    assert dec_drain.needs_strict_drain is True


def test_estimate_queue_etas_running_overrun_multi_slot_and_status_integration(
    tmp_path: Path,
) -> None:
    from fast_worker.scheduler import estimate_queue_etas

    m4 = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(free_uma_gb=36.0),
    )
    linux = NodeRecord(
        node_id="linux",
        caps=_linux_cpu_caps(),
        telemetry=NodeTelemetry(free_uma_gb=12.0),
    )
    queues = {
        "gpu": QueueConfig(name="gpu", max_concurrent=1),
        "cpu": QueueConfig(name="cpu", max_concurrent=2),
    }

    # GPU queue: 1 running job (est=100, elapsed=40 -> rem=60), 2 queued (est=20, est=50).
    # Note linux has no GPU so effective GPU slots == 1!
    g_run = JobRecord(
        job_id="g-run",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "r.py"], est_sec=100.0),
        state=JobState.RUNNING,
        started_at=1000.0,
        enqueued_at=990.0,
        node_id="m4-pro",
    )
    g_q1 = JobRecord(
        job_id="g-q1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "q1.py"], est_sec=20.0),
        state=JobState.QUEUED,
        enqueued_at=1010.0,
    )
    g_q2 = JobRecord(
        job_id="g-q2",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "q2.py"], est_sec=50.0),
        state=JobState.QUEUED,
        enqueued_at=1015.0,
    )
    # Overrunning CPU job (est=30, elapsed=50 -> rem=0, overrun=20) on single-node 2-slot CPU queue.
    c_run = JobRecord(
        job_id="c-run",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], est_sec=30.0),
        state=JobState.RUNNING,
        started_at=990.0,
        enqueued_at=980.0,
        node_id="m4-pro",
    )
    c_q1 = JobRecord(
        job_id="c-q1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], est_sec=25.0),
        state=JobState.QUEUED,
        enqueued_at=1000.0,
    )
    c_q2 = JobRecord(
        job_id="c-q2",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], est_sec=40.0),
        state=JobState.QUEUED,
        enqueued_at=1005.0,
    )
    c_q3 = JobRecord(
        job_id="c-q3",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], est_sec=15.0),
        state=JobState.QUEUED,
        enqueued_at=1010.0,
    )

    etas = estimate_queue_etas(
        [g_run, g_q1, g_q2, c_run, c_q1, c_q2, c_q3],
        queues,
        [m4, linux],
        now=1040.0,
    )
    assert etas["g-run"] == {"start_eta_sec": 0.0, "done_eta_sec": 60.0, "overrun_sec": 0.0}
    assert etas["g-q1"] == {"start_eta_sec": 60.0, "done_eta_sec": 80.0, "overrun_sec": 0.0}
    assert etas["g-q2"] == {"start_eta_sec": 80.0, "done_eta_sec": 130.0, "overrun_sec": 0.0}
    assert etas["c-run"] == {"start_eta_sec": 0.0, "done_eta_sec": 0.0, "overrun_sec": 20.0}

    # Verify single-node 2-slot CPU queue fills slots in parallel monotonically.
    etas_cpu_single = estimate_queue_etas(
        [c_run, c_q1, c_q2, c_q3],
        {"cpu": QueueConfig(name="cpu", max_concurrent=2)},
        [m4],
        now=1040.0,
    )
    # 2 slots both at 0.0 (c_run has rem=0.0, 2nd slot idle=0.0):
    # c_q3 (15s) -> start 0, done 15; c_q1 (25s) -> start 0, done 25; c_q2 (40s) -> start 15, done 55!
    assert etas_cpu_single["c-q3"] == {"start_eta_sec": 0.0, "done_eta_sec": 15.0, "overrun_sec": 0.0}
    assert etas_cpu_single["c-q1"] == {"start_eta_sec": 0.0, "done_eta_sec": 25.0, "overrun_sec": 0.0}
    assert etas_cpu_single["c-q2"] == {"start_eta_sec": 15.0, "done_eta_sec": 55.0, "overrun_sec": 0.0}

    # Verify StateStore.build_cluster_status populates status.etas cleanly.
    store = StateStore(tmp_path / "eta_status.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "a.py"], est_sec=60.0),
            job_id="a",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "b.py"], est_sec=30.0),
            job_id="b",
            now=101.0,
        )
        c = store.claim_next_job("m4-pro", now=102.0)
        assert c.job is not None and c.job.job_id == "b"  # shorter est_sec=30 claimed first
        st = store.build_cluster_status(now=112.0)
        assert st.etas["b"] == {"start_eta_sec": 0.0, "done_eta_sec": 20.0, "overrun_sec": 0.0}
        assert st.etas["a"] == {"start_eta_sec": 20.0, "done_eta_sec": 80.0, "overrun_sec": 0.0}
    finally:
        store.close()


def test_store_migration_dedupe_auto_calibration_tags_liveness_and_gc(tmp_path: Path) -> None:
    # 1. Idempotent schema migration on a pre-existing legacy SQLite DB (missing new columns & mem queue).
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.executescript(
            """
            CREATE TABLE nodes (
                node_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'online',
                caps_json TEXT NOT NULL,
                telemetry_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                registered_at REAL NOT NULL,
                last_heartbeat_at REAL NOT NULL,
                reserved_strict_job_id TEXT
            );
            CREATE TABLE queues (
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
                updated_at REAL NOT NULL
            );
            CREATE TABLE jobs (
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
                artifact_ids_json TEXT NOT NULL DEFAULT '[]'
            );
            """
        )
        legacy_spec = json.dumps({"cmd": ["echo", "legacy"], "queue": "cpu"})
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, queue, state, workload_class, spec_json, created_at, enqueued_at
            ) VALUES ('legacy-1', 'cpu', 'succeeded', 'cpu_compute', ?, 10.0, 10.0)
            """,
            (legacy_spec,),
        )
        conn.commit()
    finally:
        conn.close()

    migrated = StateStore(legacy_db)
    try:
        assert migrated.get_job("legacy-1").job_id == "legacy-1"
        assert "mem" in {q.name for q in migrated.list_queues()}
        cols = {
            r[1]
            for r in sqlite3.connect(str(legacy_db)).execute("PRAGMA table_info(jobs)").fetchall()
        }
        assert {"dedupe_key", "tags_json", "last_output_at", "last_log_line"} <= cols
    finally:
        migrated.close()
    # Re-opening migrated DB must be completely idempotent.
    migrated2 = StateStore(legacy_db)
    migrated2.close()

    # 2. Dedupe key, auto-calibration, tags, liveness, and gc_terminal_jobs.
    store = StateStore(tmp_path / "iter_core.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        store.register_node(
            "base-m5",
            _base_m5_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=18.0),
            now=100.0,
        )

        # Idempotent submit_job_with_dedupe across QUEUED -> RUNNING -> terminal.
        j1, dedup1 = store.submit_job_with_dedupe(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "1"], dedupe_key="nightly-1", tags=("eval", "m4")
            ),
            job_id="ded-1",
            now=100.0,
        )
        assert dedup1 is False
        assert j1.job_id == "ded-1"

        j1_dup, dedup2 = store.submit_job_with_dedupe(
            JobSpec.from_profile(Profile.CPU, ["echo", "1-again"], dedupe_key="nightly-1"),
            job_id="ded-2",
            now=101.0,
        )
        assert dedup2 is True
        assert j1_dup.job_id == "ded-1"

        # Claim -> RUNNING -> still dedupes, plus test live liveness persistence!
        claimed = store.claim_next_job("m4-pro", now=102.0)
        assert claimed.job is not None and claimed.job.job_id == "ded-1"
        assert store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "dup"], dedupe_key="nightly-1"), now=103.0
        ).job_id == "ded-1"

        # Live liveness via update_job_liveness & renew_lease.
        assert store.update_job_liveness(
            "ded-1",
            claimed.job.fencing_token,
            last_output_at=105.0,
            last_log_line="\x1b[33mloss=0.42\x00\n",
        ) is True
        assert store.update_job_liveness("ded-1", claimed.job.fencing_token + 99, last_output_at=106.0) is False
        assert store.update_job_liveness("missing-job", 1, last_output_at=106.0) is False
        live = store.get_job("ded-1")
        assert live.last_output_at == 105.0
        assert live.last_log_line == "loss=0.42"

        hb = store.renew_lease(
            "ded-1",
            "m4-pro",
            claimed.job.fencing_token,
            now=110.0,
            lease_ttl_sec=30.0,
            last_output_at=109.5,
            last_log_line="step 2 " + ("z" * 300),
        )
        assert hb == {"abort": False, "cancel_requested": False, "lease_expires_at": 140.0}
        live2 = store.get_job("ded-1")
        assert live2.last_output_at == 109.5
        assert live2.last_log_line is not None and len(live2.last_log_line) == 240

        store.complete_job(
            "ded-1", "m4-pro", claimed.job.fencing_token, JobState.SUCCEEDED, 0, now=120.0
        )

        # Once terminal, same dedupe_key submits a fresh job!
        j2, dedup3 = store.submit_job_with_dedupe(
            JobSpec.from_profile(Profile.CPU, ["echo", "2"], dedupe_key="nightly-1", tags=("eval",)),
            job_id="ded-new",
            now=125.0,
        )
        assert dedup3 is False
        assert j2.job_id == "ded-new"
        store.cancel_job("ded-new", now=126.0)

        # Tag filtering on list_jobs (with limit applied AFTER tag filtering).
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "other"], tags=("other",)),
            job_id="tag-other",
            now=130.0,
        )
        eval_jobs = store.list_jobs(tag="eval", limit=10)
        assert {j.job_id for j in eval_jobs} == {"ded-1", "ded-new"}
        assert len(store.list_jobs(tag="eval", limit=1)) == 1
        assert [j.job_id for j in store.list_jobs(tag="m4")] == ["ded-1"]

        # Historical duration auto-calibration (per-chip when >= 2 samples, fallback to all chips).
        assert store.estimate_duration_from_history("bench-cal") is None
        for idx, dur in enumerate((40.0, 50.0, 60.0)):
            jid = f"cal-m4-{idx}"
            store.submit_job(
                JobSpec.from_profile(
                    Profile.GPU,
                    ["python", "cal.py"],
                    label="bench-cal",
                    priority=-5,
                    require={"chip_family": "m4_pro"},
                ),
                job_id=jid,
                now=200.0 + idx * 100.0,
            )
            cl = store.claim_next_job("m4-pro", now=200.0 + idx * 100.0)
            assert cl.job is not None and cl.job.job_id == jid
            store.complete_job(
                jid, "m4-pro", cl.job.fencing_token, JobState.SUCCEEDED, 0, now=200.0 + idx * 100.0 + dur
            )
        for idx, dur in enumerate((100.0, 120.0)):
            jid = f"cal-m5-{idx}"
            store.submit_job(
                JobSpec.from_profile(
                    Profile.GPU,
                    ["python", "cal.py"],
                    label="bench-cal",
                    priority=-5,
                    require={"chip_family": "m5"},
                ),
                job_id=jid,
                now=600.0 + idx * 200.0,
            )
            cl = store.claim_next_job("base-m5", now=600.0 + idx * 200.0)
            assert cl.job is not None and cl.job.job_id == jid
            store.complete_job(
                jid, "base-m5", cl.job.fencing_token, JobState.SUCCEEDED, 0, now=600.0 + idx * 200.0 + dur
            )

        assert store.estimate_duration_from_history("bench-cal", chip_family="m4_pro") == 50.0
        assert store.estimate_duration_from_history("bench-cal", chip_family="m5") == 110.0
        # Unknown chip (<2 samples) falls back to all-chip median across [40, 50, 60, 100, 120] = 60.0.
        assert store.estimate_duration_from_history("bench-cal", chip_family="m5_max") == 60.0

        auto_job = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "cal.py"],
                label="bench-cal",
                require={"chip_family": "m4_pro"},
                est_sec=120.0,
                est_sec_auto=True,
            ),
            job_id="auto-cal-job",
            now=1000.0,
        )
        assert auto_job.est_sec == 50.0
        manual_job = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "cal.py"],
                label="bench-cal",
                require={"chip_family": "m4_pro"},
                est_sec=120.0,
                est_sec_auto=False,
            ),
            job_id="manual-cal-job",
            now=1001.0,
        )
        assert manual_job.est_sec == 120.0

        # 3. gc_terminal_jobs: dry_run, active dependent protection, bundle ref protection, symlink safety.
        state_dir = tmp_path / "state"
        outside_file = tmp_path / "outside_secret.txt"
        outside_file.write_text("do not delete")
        (state_dir / "logs").mkdir(parents=True)
        (state_dir / "artifacts" / "ded-1").mkdir(parents=True)
        (state_dir / "bundles").mkdir(parents=True)

        # Create an old terminal job WITH an active dependent -> MUST NOT be pruned!
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "dep-parent"], sync_mode="bundle", bundle_id="bnd-shared"
            ),
            job_id="old-parent",
            now=50.0,
        )
        store.record_bundle("bnd-shared", "sha-s", 128, now=50.0)
        store.record_bundle("bnd-orphan", "sha-o", 256, now=50.0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "orphan-b"], sync_mode="bundle", bundle_id="bnd-orphan"
            ),
            job_id="old-orphan",
            now=50.0,
        )
        # Complete old-parent and old-orphan at t=60.0.
        for target_id in ("old-parent", "old-orphan"):
            with store._write_tx() as tx:
                tx.execute(
                    "UPDATE jobs SET state = 'succeeded', finished_at = 60.0 WHERE job_id = ?",
                    (target_id,),
                )
        # Attach an active child depending on old-parent!
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "child"], depends_on=["old-parent"]),
            job_id="active-child",
            now=70.0,
        )
        assert store.get_job("active-child").state == JobState.QUEUED

        # Stage state_dir files + an escaping symlink inside logs for old-orphan.
        (state_dir / "logs" / "ded-1.log").write_bytes(b"a" * 100)
        (state_dir / "artifacts" / "ded-1" / "out.json").write_bytes(b"b" * 200)
        (state_dir / "bundles" / "bnd-orphan.tar.gz").write_bytes(b"c" * 256)
        (state_dir / "bundles" / "bnd-shared.tar.gz").write_bytes(b"d" * 128)
        (state_dir / "logs" / "old-parent.log").write_bytes(b"p" * 64)
        (state_dir / "logs" / "old-orphan.log").symlink_to(outside_file)

        # Cutoff at now=1100.0, older_than_sec=800.0 -> cutoff=300.0.
        # Eligible: old-orphan (60), ded-1 (120), ded-new (126), cal-m4-0 (240).
        # Protected: old-parent (has active-child dependent), cal-m4-1..2 (>=350), all active jobs.
        dry = store.gc_terminal_jobs(800.0, state_dir=state_dir, dry_run=True, now=1100.0)
        assert dry["dry_run"] is True
        assert dry["older_than_sec"] == 800.0
        assert "old-orphan" in dry["pruned_job_ids"]
        assert "ded-1" in dry["pruned_job_ids"]
        assert "old-parent" not in dry["pruned_job_ids"]
        assert "active-child" not in dry["pruned_job_ids"]
        assert "tag-other" not in dry["pruned_job_ids"]
        assert dry["removed_files"] == 3  # ded-1.log, ded-1/out.json, bnd-orphan.tar.gz (symlink skipped)
        assert dry["freed_bytes"] == 100 + 200 + 256
        # Dry run MUST NOT mutate DB or disk!
        assert store.get_job("ded-1").job_id == "ded-1"
        assert (state_dir / "logs" / "ded-1.log").exists()
        assert outside_file.exists()

        real = store.gc_terminal_jobs(800.0, state_dir=state_dir, dry_run=False, now=1100.0)
        assert real["dry_run"] is False
        assert real["pruned_jobs"] == dry["pruned_jobs"]
        assert real["pruned_job_ids"] == dry["pruned_job_ids"]
        assert real["removed_files"] == 3
        assert real["freed_bytes"] == 556
        with pytest.raises(NotFoundError):
            store.get_job("ded-1")
        with pytest.raises(NotFoundError):
            store.get_job("old-orphan")
        with pytest.raises(NotFoundError):
            store.get_bundle("bnd-orphan")
        # Protected rows & files & outside symlink target MUST survive!
        assert store.get_job("old-parent").job_id == "old-parent"
        assert store.get_job("active-child").job_id == "active-child"
        assert store.get_bundle("bnd-shared")["bundle_id"] == "bnd-shared"
        assert (state_dir / "logs" / "old-parent.log").exists()
        assert (state_dir / "bundles" / "bnd-shared.tar.gz").exists()
        assert not (state_dir / "logs" / "ded-1.log").exists()
        assert not (state_dir / "artifacts" / "ded-1").exists()
        assert not (state_dir / "bundles" / "bnd-orphan.tar.gz").exists()
        assert outside_file.exists()
        assert outside_file.read_text() == "do not delete"
    finally:
        store.close()


def test_fs_xa00_specific_pressure_reasons_not_shadowed_by_burden_pressured() -> None:
    """fs-xa00: specific pressure triggers must not be hidden behind generic burden_pressured."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    bench = JobRecord(
        job_id="b-xa00",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=120.0),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    gpu_job = JobRecord(
        job_id="g-xa00",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], est_sec=120.0),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )

    # 1. PRESSURED + gpu_cltm_frac=1.0 > 0.15 must report cltm_clamped (not burden_pressured).
    node_cltm = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=14.4,
            thermal_state="fair",
            vm_pressure="normal",
            gpu_cltm_frac=1.0,
            external_flock_held=False,
        ),
    )
    dec_cltm = policy.can_node_admit(node_cltm, q_gpu, bench, [])
    assert dec_cltm.admitted is False
    assert dec_cltm.reason == "pressured_backpressure:cltm_clamped(1.00>0.15)"

    # 1b. Same CLTM clamp alongside external_flock_held surfaces BOTH causes in status --why!
    node_cltm_flock = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=14.4,
            thermal_state="fair",
            vm_pressure="normal",
            gpu_cltm_frac=1.0,
            external_flock_held=True,
        ),
    )
    dec_both = policy.can_node_admit(node_cltm_flock, q_gpu, bench, [])
    assert dec_both.admitted is False
    assert dec_both.reason == "external_flock_held+pressured_backpressure:cltm_clamped(1.00>0.15)"

    # 2. Same specificity for vm_pressure_warn, thermal_backpressure, swap_delta, and uma_over_cap.
    node_vm = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            vm_pressure="warn",
        ),
    )
    assert policy.can_node_admit(node_vm, q_gpu, bench, []).reason == "pressured_backpressure:vm_pressure_warn"

    node_therm = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            thermal_state="serious",
        ),
    )
    assert (
        policy.can_node_admit(node_therm, q_gpu, bench, []).reason
        == "pressured_backpressure:thermal_backpressure(serious)"
    )

    node_swap = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_delta_10s_mib=256.0,
            swap_free_mib=4096.0,
        ),
    )
    assert (
        policy.can_node_admit(node_swap, q_gpu, bench, []).reason
        == "pressured_backpressure:swap_delta(256.0>64.0)"
    )

    node_uma = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=5.0,  # (48 - 5) / 48 = 0.90 > 0.78
            vm_pressure="normal",
            thermal_state="nominal",
        ),
    )
    dec_uma = policy.can_node_admit(node_uma, q_gpu, gpu_job, [])
    assert dec_uma.admitted is False
    assert dec_uma.reason.startswith("pressured_backpressure:uma_over_cap(")

    # 3. Generic burden_pressured still fires as fallback when no metric threshold is exceeded.
    node_generic = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            vm_pressure="normal",
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
            swap_delta_10s_mib=0.0,
        ),
    )
    assert (
        policy.can_node_admit(node_generic, q_gpu, bench, []).reason
        == "pressured_backpressure:burden_pressured"
    )


# ---------------------------------------------------------------------------
# 11. Regression Tests for Review Findings (Zero-Swap, xa00, Priority, Store GC)
# ---------------------------------------------------------------------------


def test_review_p0_p1_swap_total_zero_xa00_specificity_and_ane_alignment() -> None:
    """Zero-swap guard (swap_total_mib==0), low_free_swap/warning specificity, and ANE swap_delta alignment."""
    # 1. NodeTelemetry.swap_total_mib round-trips cleanly and tolerates None.
    tel_rt = NodeTelemetry(swap_total_mib=4096.0, swap_free_mib=2048.0, swap_used_mib=2048.0)
    assert NodeTelemetry.from_dict(tel_rt.to_dict()).to_dict() == tel_rt.to_dict()
    assert NodeTelemetry.from_dict({"swap_total_mib": None}).swap_total_mib is None
    assert NodeTelemetry.from_dict({"swap_total_mib": 0.0}).swap_total_mib == 0.0
    for bad_total in ("not-a-float", True, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            NodeTelemetry.from_dict({"swap_total_mib": bad_total})

    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_ane = QueueConfig(name="ane", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    q_mem = QueueConfig(name="mem", max_concurrent=1)

    normal_gpu = JobRecord(
        job_id="g1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=4.0, min_free_mem_gb=2.0),
    )
    urgent_gpu = JobRecord(
        job_id="g-urg",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "u.py"], priority=-10, mem_gb=4.0, min_free_mem_gb=2.0
        ),
    )
    ane_light = JobRecord(
        job_id="a1",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "a.py"], mem_gb=0.8),
    )
    ane_heavy = JobRecord(
        job_id="a2",
        spec=JobSpec(
            cmd=["python", "ah.py"],
            queue="ane",
            workload_class=WorkloadClass.ANE_HEAVY,
            mem_gb=2.0,
            min_free_mem_gb=2.0,
        ),
    )
    ane_strict = JobRecord(
        job_id="a-strict",
        spec=JobSpec.from_profile(
            Profile.ANE, ["python", "as.py"], quiesce=QuiesceMode.STRICT, mem_gb=0.8
        ),
    )
    cpu_job = JobRecord(
        job_id="c1",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=2.0),
    )
    mem_job = JobRecord(
        job_id="m1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["cargo", "build"]),
    )
    strict_bench = JobRecord(
        job_id="b1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", mem_gb=6.0),
    )

    # 2. Swapless host (swap_total_mib == 0.0, swap_free_mib == 0.0) MUST fail-open for ALL classes.
    swapless_m4 = NodeRecord(
        node_id="m4-swapless",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=30.0,
            swap_total_mib=0.0,
            swap_free_mib=0.0,
            swap_used_mib=0.0,
        ),
    )
    assert policy.can_node_admit(swapless_m4, q_gpu, normal_gpu, []).admitted is True
    assert policy.can_node_admit(swapless_m4, q_gpu, urgent_gpu, []).admitted is True
    assert policy.can_node_admit(swapless_m4, q_ane, ane_light, []).admitted is True
    assert policy.can_node_admit(swapless_m4, q_cpu, cpu_job, []).admitted is True
    assert policy.can_node_admit(swapless_m4, q_mem, mem_job, []).admitted is True
    assert policy.can_node_admit(swapless_m4, q_gpu, strict_bench, []).admitted is True

    # 3. PRESSURED + low_free_swap surfaces exact low_free_swap(...) (never shadowed by burden_pressured
    #    or swap_delta), and surfaces external_flock_held alongside it when both hold.
    low_swap_pressured = NodeRecord(
        node_id="m4-low-swap",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=256.0,
            swap_delta_10s_mib=256.0,
        ),
    )
    dec_gpu_ls = policy.can_node_admit(low_swap_pressured, q_gpu, normal_gpu, [])
    assert dec_gpu_ls.admitted is False
    assert dec_gpu_ls.reason == "pressured_backpressure:low_free_swap(256.0<1024.0)"
    dec_ane_ls = policy.can_node_admit(low_swap_pressured, q_ane, ane_light, [])
    assert dec_ane_ls.admitted is False
    assert dec_ane_ls.reason == "pressured_backpressure:low_free_swap(256.0<1024.0)"

    low_swap_flock = NodeRecord(
        node_id="m4-low-swap-flock",
        caps=_m4_pro_caps(),
        config=NodeConfig(min_free_swap_mb=1024.0),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=256.0,
            external_flock_held=True,
        ),
    )
    dec_flock_ls = policy.can_node_admit(low_swap_flock, q_gpu, normal_gpu, [])
    assert dec_flock_ls.admitted is False
    assert dec_flock_ls.reason == "external_flock_held+pressured_backpressure:low_free_swap(256.0<1024.0)"

    # 4. Darwin vm_pressure="warning" triggers vm_pressure_warn (not burden_pressured or swap_delta).
    darwin_warn = NodeRecord(
        node_id="m4-warn",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=256.0,
            vm_pressure="warning",
        ),
    )
    dec_warn = policy.can_node_admit(darwin_warn, q_gpu, normal_gpu, [])
    assert dec_warn.admitted is False
    assert dec_warn.reason == "pressured_backpressure:vm_pressure_warn"

    # 5. Pure swap_delta spike exempts non-strict GPU AND ANE (aligning with quiescence.py),
    #    while still blocking strict bench, strict ANE, CPU, and MEM_HEAVY.
    swap_spike = NodeRecord(
        node_id="m4-spike",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=256.0,
            vm_pressure="normal",
            thermal_state="nominal",
            gpu_cltm_frac=0.0,
        ),
    )
    assert policy.can_node_admit(swap_spike, q_gpu, normal_gpu, []).admitted is True
    assert policy.can_node_admit(swap_spike, q_ane, ane_light, []).admitted is True
    assert policy.can_node_admit(swap_spike, q_ane, ane_heavy, []).admitted is True
    assert policy.can_node_admit(swap_spike, q_ane, ane_strict, []).admitted is False
    assert policy.can_node_admit(swap_spike, q_gpu, strict_bench, []).admitted is False
    assert policy.can_node_admit(swap_spike, q_cpu, cpu_job, []).admitted is False
    assert policy.can_node_admit(swap_spike, q_mem, mem_job, []).admitted is False


def test_review_p1_zero_max_jumps_max_wait_priority_inversion_and_jump_accounting(
    tmp_path: Path,
) -> None:
    """max_jumps==0, bopf_max_jumps==0, and max_wait_sec==0.0 must never cause instant priority inversion."""
    policy = BoPFAgedSJFPolicy()
    q_default = QueueConfig(name="gpu", max_concurrent=1, bopf_max_jumps=4)
    q_fifo = QueueConfig(name="gpu", max_concurrent=1, bopf_max_jumps=0)

    # 1. priority=10 with max_jumps=0 on arrival stays in priority band 10 (intra-band FIFO).
    p10_zero_jumps = JobRecord(
        job_id="p10-j0",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "bg.py"],
            priority=10,
            est_sec=10.0,
            max_jumps=0,
            max_wait_sec=1800.0,
        ),
        enqueued_at=100.0,
    )
    p0_fresh = JobRecord(
        job_id="p0-fresh",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "norm.py"],
            priority=0,
            est_sec=600.0,
            max_jumps=4,
            max_wait_sec=1800.0,
        ),
        enqueued_at=100.0,
    )
    s_p10_j0 = policy.score_job(p10_zero_jumps, q_default, now=100.0)
    s_p0 = policy.score_job(p0_fresh, q_default, now=100.0)
    assert s_p10_j0.starvation_promoted is False
    assert s_p10_j0.promotion_reason is None
    assert s_p10_j0.effective_priority == 10
    assert s_p10_j0.sort_key == (10, 1, 10.0, 100.0, "p10-j0")
    assert s_p0.sort_key < s_p10_j0.sort_key

    # Regression (fs-w8me): A brand-new long job with job.max_jumps=0 in an Aged-SJF
    # queue (queue.bopf_max_jumps=4) MUST stay in Band 1 behind an older shorter job at
    # the same priority (never VIP-bypassing into Band 0).
    p0_old_short_j3 = JobRecord(
        job_id="p0-old-short",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "short.py"],
            priority=0,
            est_sec=30.0,
            max_jumps=4,
            max_wait_sec=1800.0,
        ),
        enqueued_at=10.0,
        jumps_suffered=3,
    )
    p0_new_long_j0 = JobRecord(
        job_id="p0-new-long-j0",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "long.py"],
            priority=0,
            est_sec=3600.0,
            max_jumps=0,
            max_wait_sec=1800.0,
        ),
        enqueued_at=100.0,
        jumps_suffered=0,
    )
    s_short = policy.score_job(p0_old_short_j3, q_default, now=100.0)
    s_long_j0 = policy.score_job(p0_new_long_j0, q_default, now=100.0)
    assert s_long_j0.starvation_promoted is False
    assert s_long_j0.sort_key[1] == 1
    assert s_short.sort_key < s_long_j0.sort_key

    # After actually waiting >= max_wait_sec (> 0), priority=10 with max_jumps=0 DOES promote to 0.
    s_p10_starved = policy.score_job(p10_zero_jumps, q_default, now=1900.0)
    assert s_p10_starved.starvation_promoted is True
    assert s_p10_starved.promotion_reason == "max_wait_sec"
    assert s_p10_starved.effective_priority == 0
    assert s_p10_starved.sort_key == (0, 0, 100.0, 0.0, "p10-j0")

    # 2. bopf_max_jumps == 0 enforces strict intra-band FIFO without promoting priority >= 1.
    p0_old_long = JobRecord(
        job_id="p0-old-long",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "a.py"], priority=0, est_sec=600.0),
        enqueued_at=10.0,
    )
    p0_new_short = JobRecord(
        job_id="p0-new-short",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "b.py"], priority=0, est_sec=5.0),
        enqueued_at=20.0,
    )
    p5_very_old = JobRecord(
        job_id="p5-old",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "c.py"], priority=5, est_sec=5.0, max_wait_sec=1800.0
        ),
        enqueued_at=1.0,
    )
    ranked_fifo = sorted(
        [p5_very_old, p0_new_short, p0_old_long],
        key=lambda j: policy.score_job(j, q_fifo, now=25.0).sort_key,
    )
    assert [j.job_id for j in ranked_fifo] == ["p0-old-long", "p0-new-short", "p5-old"]

    # 3. priority=10 with max_wait_sec=0.0 never promotes on arrival (waited == 0.0).
    p10_zero_wait = JobRecord(
        job_id="p10-w0",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "bg.py"],
            priority=10,
            est_sec=5.0,
            max_jumps=4,
            max_wait_sec=0.0,
        ),
        enqueued_at=100.0,
    )
    s_p10_w0 = policy.score_job(p10_zero_wait, q_default, now=100.0)
    assert s_p10_w0.starvation_promoted is False
    assert s_p10_w0.promotion_reason is None
    assert s_p10_w0.effective_priority == 10
    assert s_p0.sort_key < s_p10_w0.sort_key

    # 4. Jump accounting compares effective_priority (starved p1 jumping older p0 increments p0's jumps).
    store = StateStore(tmp_path / "eff_prio_jumps.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=0.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "p0_old.py"],
                priority=0,
                est_sec=600.0,
                max_wait_sec=7200.0,
                max_jumps=4,
            ),
            job_id="p0-old",
            now=10.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "p1_starved.py"],
                priority=1,
                est_sec=60.0,
                max_wait_sec=10.0,
                max_jumps=4,
            ),
            job_id="p1-starved",
            now=20.0,
        )
        # At now=35.0: p1-starved waited 15s >= 10s -> effective_priority=0, promoted FIFO;
        # beats non-promoted p0-old (enqueued earlier at 10.0), so p0-old MUST suffer 1 jump!
        claim = store.claim_next_job("m4-pro", now=35.0)
        assert claim.job is not None and claim.job.job_id == "p1-starved"
        assert store.get_job("p0-old").jumps_suffered == 1
    finally:
        store.close()


def test_review_p2_mem_heavy_phasegate_during_gpu_decode_and_scoring() -> None:
    """MEM_HEAVY is blocked on top of active gpu_decode/gpu_train when coexec_cpu_during_gpu_decode==0."""
    policy = BoPFAgedSJFPolicy()
    q_mem_default = QueueConfig(name="mem", max_concurrent=1, coexec_cpu_during_gpu_decode=0)
    q_mem_allow = QueueConfig(name="mem", max_concurrent=1, coexec_cpu_during_gpu_decode=1)

    m4_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0, swap_free_mib=4096.0),
    )
    linux_node = NodeRecord(
        node_id="linux-x64",
        caps=_linux_cpu_caps(),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=14.0, swap_total_mib=0.0, swap_free_mib=0.0),
    )

    active_decode = JobRecord(
        job_id="gpu-dec",
        spec=JobSpec(cmd=["python", "dec.py"], queue="gpu", workload_class=WorkloadClass.GPU_DECODE, mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_train = JobRecord(
        job_id="gpu-trn",
        spec=JobSpec(cmd=["python", "trn.py"], queue="gpu", workload_class=WorkloadClass.GPU_TRAIN, mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_prefill = JobRecord(
        job_id="gpu-pre",
        spec=JobSpec(cmd=["python", "pre.py"], queue="gpu", workload_class=WorkloadClass.GPU_PREFILL, mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    mem_job = JobRecord(
        job_id="mem-1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["cargo", "build"], mem_gb=6.0),
    )

    dec_decode = policy.can_node_admit(m4_node, q_mem_default, mem_job, [active_decode])
    assert dec_decode.admitted is False
    assert "phasegate_mem_heavy_during_gpu_decode" in dec_decode.reason

    dec_train = policy.can_node_admit(m4_node, q_mem_default, mem_job, [active_train])
    assert dec_train.admitted is False
    assert "phasegate_mem_heavy_during_gpu_decode" in dec_train.reason

    # Operator override (coexec_cpu_during_gpu_decode=1) or gpu_prefill allows admission when UMA fits.
    assert policy.can_node_admit(m4_node, q_mem_allow, mem_job, [active_decode]).admitted is True
    assert policy.can_node_admit(m4_node, q_mem_default, mem_job, [active_prefill]).admitted is True

    # Node scoring penalizes active GPU overlap for MEM_HEAVY and prefers idle / CPU-only nodes.
    score_idle = policy.score_node_for_job(m4_node, mem_job, [])
    score_gpu_busy = policy.score_node_for_job(m4_node, mem_job, [active_prefill])
    assert score_idle.score > score_gpu_busy.score
    assert score_gpu_busy.breakdown["fit"] < 0.0
    assert policy.score_node_for_job(linux_node, mem_job, []).breakdown["fit"] > 0.0


def test_review_p1_store_concurrent_dedupe_migration_gc_toctou_and_p2_fixes(
    tmp_path: Path,
) -> None:
    """Concurrent dedupe, concurrent legacy migration, gc_terminal_jobs bundle safety, and P2 store fixes."""
    # 1. Concurrent legacy DB _init_database migration across threads AND separate processes.
    legacy_db = tmp_path / "concurrent_legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.executescript(
            """
            CREATE TABLE nodes (
                node_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'online',
                caps_json TEXT NOT NULL,
                telemetry_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                registered_at REAL NOT NULL,
                last_heartbeat_at REAL NOT NULL,
                reserved_strict_job_id TEXT
            );
            CREATE TABLE queues (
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
                updated_at REAL NOT NULL
            );
            CREATE TABLE jobs (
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
                artifact_ids_json TEXT NOT NULL DEFAULT '[]'
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    proc_env = dict(os.environ)
    proc_env["PYTHONPATH"] = src_dir
    mig_procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "from fast_worker.store import StateStore; "
                    f"s = StateStore({str(legacy_db)!r}); "
                    "assert 'mem' in {q.name for q in s.list_queues()}; "
                    "s.close()"
                ),
            ],
            env=proc_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(6)
    ]
    for p in mig_procs:
        out, err = p.communicate(timeout=20.0)
        assert p.returncode == 0, f"concurrent migration crashed: out={out} err={err}"

    # 2. 16-thread concurrent submit_job_with_dedupe produces exactly 1 row & 15 dedupes.
    store = StateStore(tmp_path / "review_store.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=100.0,
        )
        barrier = threading.Barrier(16)

        def _submit_dedupe(idx: int) -> tuple[str, bool]:
            barrier.wait(timeout=10.0)
            job, deduped = store.submit_job_with_dedupe(
                JobSpec.from_profile(
                    Profile.CPU,
                    ["echo", f"w{idx}"],
                    dedupe_key="race-dedupe-key",
                ),
                now=100.0 + idx * 0.001,
            )
            return job.job_id, deduped

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(_submit_dedupe, range(16)))
        unique_ids = {jid for jid, _ in results}
        assert len(unique_ids) == 1
        assert sum(1 for _, ded in results if not ded) == 1
        assert sum(1 for _, ded in results if ded) == 15

        # 3. Blank/ANSI-only last_log_line never overwrites meaningful last_log_line.
        claim = store.claim_next_job("m4-pro", now=105.0)
        assert claim.job is not None
        jid = claim.job.job_id
        tok = claim.job.fencing_token
        assert store.update_job_liveness(
            jid, tok, last_output_at=106.0, last_log_line="epoch=3 loss=0.12"
        ) is True
        assert store.update_job_liveness(
            jid, tok, last_output_at=107.0, last_log_line="\x1b[2K\x1b[1G   \r\n"
        ) is True
        j_after_blank = store.get_job(jid)
        assert j_after_blank.last_output_at == 107.0
        assert j_after_blank.last_log_line == "epoch=3 loss=0.12"

        store.renew_lease(
            jid,
            "m4-pro",
            tok,
            now=108.0,
            lease_ttl_sec=30.0,
            last_output_at=108.0,
            last_log_line="\x1b[0m\t\n",
        )
        j_after_hb = store.get_job(jid)
        assert j_after_hb.last_output_at == 108.0
        assert j_after_hb.last_log_line == "epoch=3 loss=0.12"
        store.complete_job(jid, "m4-pro", tok, JobState.SUCCEEDED, 0, now=110.0)

        # 4. estimate_duration_from_history SQL filtering & est_sec_auto preserving explicit max_wait_sec.
        # Seed 2 succeeded runs of 1000s for label "long-cal", plus a row with non-string JSON label.
        for idx, dur in enumerate((900.0, 1100.0)):
            with store._write_tx() as tx:
                tx.execute(
                    """
                    INSERT INTO jobs (
                        job_id, queue, state, workload_class, spec_json,
                        created_at, enqueued_at, started_at, finished_at, node_id
                    ) VALUES (?, 'gpu', 'succeeded', 'gpu_decode', ?, ?, ?, ?, ?, 'm4-pro')
                    """,
                    (
                        f"hist-long-{idx}",
                        json.dumps({"cmd": ["python", "x.py"], "label": "long-cal", "queue": "gpu"}),
                        200.0 + idx,
                        200.0 + idx,
                        200.0 + idx,
                        200.0 + idx + dur,
                    ),
                )
        with store._write_tx() as tx:
            tx.execute(
                """
                INSERT INTO jobs (
                    job_id, queue, state, workload_class, spec_json,
                    created_at, enqueued_at, started_at, finished_at, node_id
                ) VALUES ('hist-nonstr', 'gpu', 'succeeded', 'gpu_decode', ?, 300.0, 300.0, 300.0, 310.0, 'm4-pro')
                """,
                (json.dumps({"cmd": ["python", "x.py"], "label": 123, "queue": "gpu"}),),
            )
        assert store.estimate_duration_from_history("123") is None
        assert store.estimate_duration_from_history("long-cal", chip_family="m4_pro") == 1000.0

        # Explicit smaller max_wait_sec (300.0) MUST be preserved when est_sec_auto calibrates to 1000.0!
        j_explicit_mw = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "x.py"],
                label="long-cal",
                est_sec=120.0,
                max_wait_sec=300.0,
                est_sec_auto=True,
            ),
            job_id="cal-explicit-mw",
            now=2000.0,
        )
        assert j_explicit_mw.est_sec == 1000.0
        assert j_explicit_mw.max_wait_sec == 300.0

        # Default max_wait_sec (None -> 1800.0) IS bumped to 3 * 1000.0 = 3000.0!
        j_default_mw = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "x.py"],
                label="long-cal",
                est_sec=120.0,
                est_sec_auto=True,
            ),
            job_id="cal-default-mw",
            now=2001.0,
        )
        assert j_default_mw.est_sec == 1000.0
        assert j_default_mw.max_wait_sec == 3000.0

        # 5. gc_terminal_jobs protects fresh bundles (created_at >= ts - 60) AND prevents TOCTOU unlink!
        state_dir = tmp_path / "gc_state"
        (state_dir / "bundles").mkdir(parents=True)
        (state_dir / "logs").mkdir(parents=True)

        # Fresh bundle (created_at = 2970.0, only 30s before now = 3000.0) referenced by a terminal job
        # finished at 2950.0 with older_than_sec = 10.0 (cutoff = 2990.0): job is pruned, bundle SURVIVES!
        store.record_bundle("bnd-fresh", "sha-fresh", 512, now=2970.0)
        (state_dir / "bundles" / "bnd-fresh.tar.gz").write_bytes(b"f" * 512)
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "f"], sync_mode="bundle", bundle_id="bnd-fresh"
            ),
            job_id="term-fresh-bnd",
            now=2940.0,
        )
        with store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET state = 'succeeded', finished_at = 2950.0 WHERE job_id = 'term-fresh-bnd'"
            )

        dry_fresh = store.gc_terminal_jobs(10.0, state_dir=state_dir, dry_run=True, now=3000.0)
        assert "term-fresh-bnd" in dry_fresh["pruned_job_ids"]
        assert dry_fresh["removed_files"] == 0

        real_fresh = store.gc_terminal_jobs(10.0, state_dir=state_dir, dry_run=False, now=3000.0)
        assert "term-fresh-bnd" in real_fresh["pruned_job_ids"]
        assert (state_dir / "bundles" / "bnd-fresh.tar.gz").exists()
        assert store.get_bundle("bnd-fresh")["bundle_id"] == "bnd-fresh"

        # TOCTOU test: an old orphan bundle becomes active right after the job-deletion tx commits,
        # BEFORE the per-bundle unlink tx runs -> per-bundle lock recheck MUST spare tarball & row!
        store.record_bundle("bnd-toctou", "sha-t", 256, now=10.0)
        toctou_tar = state_dir / "bundles" / "bnd-toctou.tar.gz"
        toctou_tar.write_bytes(b"t" * 256)
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU, ["echo", "old"], sync_mode="bundle", bundle_id="bnd-toctou"
            ),
            job_id="term-toctou",
            now=10.0,
        )
        with store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET state = 'succeeded', finished_at = 20.0 WHERE job_id = 'term-toctou'"
            )

        orig_is_active = store._is_bundle_active_locked
        injected = False

        def _inject_concurrent_submit(tx: sqlite3.Connection, bid: str) -> bool:
            nonlocal injected
            if bid == "bnd-toctou" and not injected:
                injected = True
                # Simulate concurrent POST /v1/bundles + POST /v1/jobs having landed just before lock!
                tx.execute(
                    "UPDATE bundles SET created_at = ? WHERE bundle_id = ?",
                    (3000.0, bid),
                )
            return orig_is_active(tx, bid)

        store._is_bundle_active_locked = _inject_concurrent_submit  # type: ignore[method-assign]
        try:
            res_toctou = store.gc_terminal_jobs(100.0, state_dir=state_dir, dry_run=False, now=3000.0)
        finally:
            store._is_bundle_active_locked = orig_is_active  # type: ignore[method-assign]

        assert "term-toctou" in res_toctou["pruned_job_ids"]
        assert toctou_tar.exists(), "TOCTOU deleted a freshly re-uploaded bundle tarball!"
        assert store.get_bundle("bnd-toctou")["created_at"] == 3000.0
    finally:
        store.close()


def test_fs_gxd3_contender_summary_and_promoted_strict_settling_anti_leapfrog(
    tmp_path: Path,
) -> None:
    """fs-gxd3: contender summary surfaces in admission reasons and promoted strict bench avoids settle leapfrog."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    # 1. NodeTelemetry.external_contender_summary round-trips and appears in strict rejection reason.
    tel_contended = NodeTelemetry(
        burden_state=BurdenState.CONTENDED_EXTERNAL,
        free_uma_gb=32.0,
        external_contenders=1,
        external_contender_summary="browser(pid=4321,28%)",
    )
    assert (
        NodeTelemetry.from_dict(tel_contended.to_dict()).external_contender_summary
        == "browser(pid=4321,28%)"
    )
    node_contended = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=tel_contended,
    )
    strict_job = JobRecord(
        job_id="bench-promoted",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce="strict",
            est_sec=240.0,
            mem_gb=8.0,
            max_wait_sec=1800.0,
        ),
        state=JobState.QUEUED,
        created_at=100.0,
        enqueued_at=100.0,
    )
    dec_contended = policy.can_node_admit(node_contended, q_gpu, strict_job, [])
    assert dec_contended.admitted is False
    assert dec_contended.reason == "strict_external_contenders(browser(pid=4321,28%))"

    # 2. Promoted strict bench waiting on brief post-job swap settle (<= swap_delta_halt_mib)
    # holds equal-priority gpu_decode from leapfrogging and re-heating the GPU.
    gpu_job = JobRecord(
        job_id="gpu-cutter",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "decode.py"],
            est_sec=60.0,
            mem_gb=6.0,
        ),
        state=JobState.QUEUED,
        created_at=200.0,
        enqueued_at=200.0,
    )
    node_settling = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            swap_delta_10s_mib=2.5,
            agx_util_pct=0.5,
            external_contenders=0,
        ),
    )
    sel_settle = policy.select_next_job(
        node_settling,
        {"gpu": q_gpu},
        [strict_job, gpu_job],
        active_jobs_on_node=[],
        all_active_jobs=[],
        now=2500.0,  # bench-promoted waited 2400s > max_wait_sec=1800s
    )
    assert sel_settle.selected_job is None
    assert sel_settle.needs_strict_drain is False
    assert sel_settle.reason.startswith("strict_settling:strict_swap_delta(")

    # Once swap_delta settles to 0.0, bench-promoted is immediately claimed first.
    node_settled = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            swap_delta_10s_mib=0.0,
            agx_util_pct=0.5,
            external_contenders=0,
        ),
    )
    sel_ready = policy.select_next_job(
        node_settled,
        {"gpu": q_gpu},
        [strict_job, gpu_job],
        active_jobs_on_node=[],
        all_active_jobs=[],
        now=2510.0,
    )
    assert sel_ready.selected_job is not None
    assert sel_ready.selected_job.job_id == "bench-promoted"

    # 3. NodeConfig.window_server_block_cpu_pct persists through StateStore.update_node_config.
    store = StateStore(tmp_path / "gxd3.db")
    try:
        store.register_node("m4-pro", _m4_pro_caps(), now=10.0)
        updated = store.update_node_config(
            "m4-pro", {"window_server_block_cpu_pct": 25.0}
        )
        assert updated.config.window_server_block_cpu_pct == 25.0
        assert store.get_node("m4-pro").config.window_server_block_cpu_pct == 25.0
    finally:
        store.close()


def test_fs_zk8k_exclusive_bench_cltm_strict_drain_cooldown_and_guards(
    tmp_path: Path,
) -> None:
    """fs-zk8k: non-critical CLTM clamp during active gpu_decode or reserved cooldown
    reserves strict drain instead of starving exclusive_bench; critical pressure & external flock still block."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    active_gpu = JobRecord(
        job_id="gpu-running",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    bench_job = JobRecord(
        job_id="bench-rank1",
        spec=JobSpec.from_profile(
            Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=180.0, mem_gb=6.0
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    gpu_cutter = JobRecord(
        job_id="gpu-cutter",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "decode.py"], est_sec=10.0, mem_gb=4.0
        ),
        state=JobState.QUEUED,
        enqueued_at=200.0,
    )
    gpu_urgent = JobRecord(
        job_id="gpu-urgent",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "urgent.py"], priority=-5, est_sec=10.0, mem_gb=4.0
        ),
        state=JobState.QUEUED,
        enqueued_at=205.0,
    )

    # 1. Active gpu_decode + gpu_cltm_frac=1.0 > 0.15 (thermal=fair, non-critical)
    #    -> Rank-1 exclusive_bench returns needs_strict_drain=True instead of short-circuiting!
    hot_active_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=22.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="fair",
            gpu_cltm_frac=1.0,
            external_flock_held=False,
            external_contenders=0,
            active_jobs=1,
            active_gpu_slots=1,
        ),
    )
    dec_hot = policy.can_node_admit(hot_active_node, q_gpu, bench_job, [active_gpu])
    assert dec_hot.admitted is False
    assert dec_hot.needs_strict_drain is True
    assert dec_hot.reason == "strict_needs_drain_cltm_cooldown:cltm_clamped(1.00>0.15)"

    # 2. Critical pressure (thermal=critical OR vm_pressure=critical) MUST still hard-block!
    for crit_kwargs, expected_prefix in (
        ({"thermal_state": "critical"}, "critical_pressure:thermal_critical"),
        ({"vm_pressure": "critical"}, "critical_pressure:vm_pressure_critical"),
    ):
        crit_node = NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.PRESSURED,
                free_uma_gb=22.0,
                gpu_cltm_frac=1.0,
                **crit_kwargs,
            ),
            reserved_strict_job_id="bench-rank1",
        )
        dec_crit = policy.can_node_admit(crit_node, q_gpu, bench_job, [active_gpu])
        assert dec_crit.admitted is False
        assert dec_crit.needs_strict_drain is False
        assert dec_crit.reason == expected_prefix

    # 3. Non-CLTM soft pressure (vm_pressure=warn, thermal=serious, low_free_swap) still blocks without strict drain.
    for soft_kwargs, expected_reason in (
        ({"vm_pressure": "warn"}, "pressured_backpressure:vm_pressure_warn"),
        ({"thermal_state": "serious"}, "pressured_backpressure:thermal_backpressure(serious)"),
        (
            {"swap_total_mib": 4096.0, "swap_free_mib": 256.0},
            "pressured_backpressure:low_free_swap(256.0<1024.0)",
        ),
    ):
        soft_node = NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            config=NodeConfig(min_free_swap_mb=1024.0),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.PRESSURED,
                free_uma_gb=22.0,
                gpu_cltm_frac=1.0,
                **soft_kwargs,
            ),
        )
        dec_soft = policy.can_node_admit(soft_node, q_gpu, bench_job, [active_gpu])
        assert dec_soft.admitted is False
        assert dec_soft.needs_strict_drain is False
        assert dec_soft.reason == expected_reason

    # 4. External legacy flock alongside cltm_clamped still blocks cleanly with needs_strict_drain=False.
    flock_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=22.0,
            thermal_state="fair",
            vm_pressure="normal",
            gpu_cltm_frac=1.0,
            external_flock_held=True,
        ),
    )
    dec_flock = policy.can_node_admit(flock_node, q_gpu, bench_job, [active_gpu])
    assert dec_flock.admitted is False
    assert dec_flock.needs_strict_drain is False
    assert dec_flock.reason == "external_flock_held+pressured_backpressure:cltm_clamped(1.00>0.15)"

    # 5. End-to-end StateStore lifecycle:
    #    running gpu_decode heats CLTM to 1.0 -> bench reserves strict drain -> gpu_decode finishes
    #    -> during post-drain CLTM cooldown (0.80 -> 0.25), newly arriving gpu_decode (prio=0 & prio=-5)
    #    are blocked by node_reserved_strict and reservation stays intact -> CLTM drops to 0.05 -> bench runs!
    store = StateStore(tmp_path / "zk8k_livelock.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=30.0,
                thermal_state="nominal",
                vm_pressure="normal",
                gpu_cltm_frac=0.0,
            ),
            now=10.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "g1.py"], est_sec=60.0, mem_gb=6.0),
            job_id="gpu-1",
            now=10.0,
        )
        c_g1 = store.claim_next_job("m4-pro", now=11.0)
        assert c_g1.job is not None and c_g1.job.job_id == "gpu-1"

        # Submit Rank-1 bench AND shorter gpu-cutter while gpu-1 heats GPU CLTM to 1.00
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "bench.py"], quiesce="strict", est_sec=180.0, mem_gb=6.0
            ),
            job_id="bench-1",
            now=20.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "cutter.py"], est_sec=10.0, mem_gb=4.0
            ),
            job_id="gpu-cutter",
            now=25.0,
        )

        hot_tel = NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=22.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="fair",
            gpu_cltm_frac=1.0,
            active_jobs=1,
            active_gpu_slots=1,
        )
        c_res = store.claim_next_job("m4-pro", telemetry=hot_tel, now=30.0)
        assert c_res.job is None
        assert c_res.needs_strict_drain is True
        assert c_res.reserved_job_id == "bench-1"
        assert store.get_node("m4-pro").reserved_strict_job_id == "bench-1"

        # status --why surfaces waiting_strict_drain=['m4-pro'] for bench-1
        st = store.build_cluster_status(include_why=True, now=31.0)
        b_rank = next(r for r in st.rankings if r["job_id"] == "bench-1")
        assert "waiting_strict_drain" in b_rank["summary"]

        # gpu-1 finishes, while GPU CLTM is still cooling down (0.80 > 0.15) and an urgent gpu job arrives!
        store.complete_job(
            "gpu-1", "m4-pro", c_g1.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=40.0
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "urg.py"], priority=-5, est_sec=5.0, mem_gb=4.0
            ),
            job_id="gpu-urgent",
            now=41.0,
        )

        # Reservation MUST survive post-drain CLTM cooldown & block BOTH gpu-cutter and gpu-urgent!
        for cltm_val, ts in ((0.80, 42.0), (0.35, 45.0)):
            cool_tel = NodeTelemetry(
                burden_state=BurdenState.PRESSURED,
                free_uma_gb=28.0,
                swap_total_mib=4096.0,
                swap_free_mib=3072.0,
                swap_delta_10s_mib=0.0,
                vm_pressure="normal",
                thermal_state="fair",
                gpu_cltm_frac=cltm_val,
                active_jobs=0,
                active_gpu_slots=0,
            )
            c_cool = store.claim_next_job("m4-pro", telemetry=cool_tel, now=ts)
            assert c_cool.job is None
            assert c_cool.needs_strict_drain is True
            assert c_cool.reserved_job_id == "bench-1"
            assert store.get_node("m4-pro").reserved_strict_job_id == "bench-1"
            assert store.get_job("gpu-cutter").state == JobState.QUEUED
            assert store.get_job("gpu-urgent").state == JobState.QUEUED

        # Verify direct can_node_admit blocks gpu_cutter & gpu_urgent with node_reserved_strict
        reserved_node = store.get_node("m4-pro")
        assert reserved_node is not None
        assert policy.can_node_admit(reserved_node, q_gpu, gpu_cutter, []).reason == "node_reserved_strict"
        assert policy.can_node_admit(reserved_node, q_gpu, gpu_urgent, []).reason == "node_reserved_strict"

        # Once CLTM decays to 0.05 <= 0.15, bench-1 is immediately claimed FIRST!
        ready_tel = NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=30.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            gpu_cltm_frac=0.05,
            active_jobs=0,
            active_gpu_slots=0,
        )
        c_bench = store.claim_next_job("m4-pro", telemetry=ready_tel, now=50.0)
        assert c_bench.job is not None
        assert c_bench.job.job_id == "bench-1"
        assert store.get_node("m4-pro").reserved_strict_job_id is None
    finally:
        store.close()

    # 6. BoPF jump accounting for strict_settling: when newer gpu_decode jobs bypass an older
    #    unpromoted strict bench waiting on brief post-job swap settle, jumps_suffered increments
    #    until max_jumps promotes it and strict_settling blocks further leapfrogging.
    store_j = StateStore(tmp_path / "zk8k_settle_jumps.db")
    try:
        store_j.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=32.0,
                swap_delta_10s_mib=2.0,
                agx_util_pct=0.5,
                external_contenders=0,
            ),
            now=0.0,
        )
        store_j.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench_old.py"],
                quiesce="strict",
                est_sec=240.0,
                mem_gb=6.0,
                max_jumps=2,
                max_wait_sec=7200.0,
            ),
            job_id="bench-old",
            now=10.0,
        )
        for idx in (1, 2):
            jid = f"gpu-cut-{idx}"
            store_j.submit_job(
                JobSpec.from_profile(Profile.GPU, ["python", "g.py"], est_sec=10.0, mem_gb=4.0),
                job_id=jid,
                now=20.0 + idx,
            )
            cl = store_j.claim_next_job("m4-pro", now=30.0 + idx)
            assert cl.job is not None and cl.job.job_id == jid
            store_j.complete_job(
                jid, "m4-pro", cl.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=35.0 + idx
            )
        assert store_j.get_job("bench-old").jumps_suffered == 2

        # 3rd gpu_decode arrives -> bench-old is now PROMOTED via max_jumps=2 -> strict_settling holds GPU!
        store_j.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "g3.py"], est_sec=10.0, mem_gb=4.0),
            job_id="gpu-cut-3",
            now=40.0,
        )
        cl3 = store_j.claim_next_job("m4-pro", now=41.0)
        assert cl3.job is None
        assert cl3.reason.startswith("strict_settling:strict_swap_delta(")
    finally:
        store_j.close()


def test_bench_headroom_claim_and_tune(tmp_path: Path) -> None:
    node_id = "cpu-headroom"
    telemetry = NodeTelemetry(
        burden_state=BurdenState.CONTENDED_EXTERNAL, external_contenders=1,
        idle_cpu_cores=13.0, sampled_at=10.0, free_uma_gb=32.0,
    )
    store = StateStore(tmp_path / "bench.db")
    try:
        store.register_node(node_id, _m4_pro_caps(), telemetry=telemetry, now=10.0)
        default = JobSpec.from_profile(Profile.BENCH, ["bench"], cpu_threads=4)
        store.submit_job(default, job_id="default", now=10.0)
        claim = store.claim_next_job(node_id, now=10.5)
        assert claim.job and claim.job.quiesce == QuiesceMode.HEADROOM
        assert claim.job.cpu_cores == 4
        store.complete_job("default", node_id, claim.job.fencing_token, JobState.SUCCEEDED, exit_code=0, now=10.75)
        spec = JobSpec.from_profile(Profile.BENCH, ["bench"], quiesce="strict", cpu_threads=4)
        store.submit_job(spec, job_id="four-thread", now=11.0)
        assert store.claim_next_job(node_id, now=12.0).job is None
        tuned = store.tune_job("four-thread", {"quiesce": "headroom"}, now=13.0)
        assert tuned.cpu_cores == 4
        assert tuned.workload_class == WorkloadClass.GPU_DECODE
        claim = store.claim_next_job(node_id, now=14.0)
        assert claim.job is not None and claim.job.quiesce == QuiesceMode.HEADROOM
    finally:
        store.close()


def test_cpu_headroom_accounts_for_load_and_new_claims() -> None:
    policy = BoPFAgedSJFPolicy()
    job = JobRecord(job_id="incoming", spec=JobSpec.from_profile(
        Profile.CPU, ["bench"], quiesce="headroom", cpu_cores=4,
    ))
    queue = QueueConfig(name="cpu", max_concurrent=4)
    node = NodeRecord(node_id="cpu-headroom", caps=_m4_pro_caps(), telemetry=NodeTelemetry(
        burden_state=BurdenState.CONTENDED_EXTERNAL, external_contenders=1, sampled_at=10.0,
    ))
    assert policy.can_node_admit(node, queue, job, []).reason == "cpu_headroom_unknown"
    node.telemetry.idle_cpu_cores = 3.9
    assert not policy.can_node_admit(node, queue, job, []).admitted
    node.telemetry.idle_cpu_cores = 4.0
    assert policy.can_node_admit(node, queue, job, []).admitted
    running = JobRecord(job_id="new", spec=JobSpec.from_profile(Profile.CPU, ["work"]), started_at=11.0)
    assert not policy.can_node_admit(node, queue, job, [running]).admitted
    running.started_at = 9.0
    assert not policy.can_node_admit(node, queue, job, [running]).admitted
    node.telemetry.active_cpu_cores = 1
    assert policy.can_node_admit(node, queue, job, [running]).admitted
    node.telemetry.thermal_state = "critical"
    assert not policy.can_node_admit(node, queue, job, []).admitted


def test_tune_quiesce_soft_relaxes_exclusive_bench_fs_8yh1(tmp_path: Path) -> None:
    """fs-8yh1: tuning --quiesce soft|none on an exclusive_bench job relaxes strict admission."""
    store = StateStore(tmp_path / "fs8yh1.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=32.0,
                external_contenders=1,
                external_contender_summary="high_cpu_process(pid=43666,170%)",
            ),
            now=10.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "abba.py"], quiesce="strict", est_sec=180.0),
            job_id="bench-stuck",
            now=11.0,
        )
        # Blocked while strict under external_contenders=1.
        assert store.claim_next_job("m4-pro", now=12.0).job is None

        # Tune --quiesce soft -> downgrades exclusive_bench -> gpu_decode and persists column.
        tuned = store.tune_job("bench-stuck", {"quiesce": "soft"}, now=13.0)
        assert tuned.quiesce == QuiesceMode.SOFT
        assert tuned.workload_class == WorkloadClass.GPU_DECODE
        reloaded = store.get_job("bench-stuck")
        assert reloaded.workload_class == WorkloadClass.GPU_DECODE
        assert reloaded.quiesce == QuiesceMode.SOFT

        claimed = store.claim_next_job("m4-pro", now=14.0)
        assert claimed.job is not None
        assert claimed.job.job_id == "bench-stuck"
    finally:
        store.close()


def test_strict_reservation_distinguishes_transient_settle_vs_os_daemon_fs_fvof(
    tmp_path: Path,
) -> None:
    """fs-fvof: transient settle/drain reserves strict node; long-running OS daemon lets gpu_decode progress while naming mediaanalysisd."""
    policy = BoPFAgedSJFPolicy()
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}
    strict_bench = JobRecord(
        job_id="bench-1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "abba.py"], quiesce="strict", est_sec=180.0),
        state=JobState.QUEUED,
        created_at=10.0,
        enqueued_at=10.0,
    )
    normal_gpu = JobRecord(
        job_id="gpu-1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "eval.py"], est_sec=60.0),
        state=JobState.QUEUED,
        created_at=100.0,
        enqueued_at=100.0,
    )

    # 1. Transient post-job settle (brief AGX settle, zero external contenders):
    #    promoted strict bench pauses leapfrogging instead of letting gpu_decode jump it.
    transient_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            agx_util_pct=8.0,
            external_contenders=0,
        ),
    )
    sel_transient = policy.select_next_job(
        transient_node, queues, [strict_bench, normal_gpu], [], [], now=2500.0
    )
    assert sel_transient.selected_job is None
    assert sel_transient.reason.startswith("strict_settling:strict_agx_busy(")

    # 2. Long-running OS background daemon (mediaanalysisd under os_indexing_or_backup):
    #    strict bench stays protected with explicit mediaanalysisd summary, while non-strict
    #    gpu_decode is NOT deadlocked by a strict reservation.
    os_daemon_summary = "os_indexing_or_backup:mediaanalysisd(pid=43666,171%)"
    daemon_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            agx_util_pct=0.4,
            external_contenders=1,
            external_contender_summary=os_daemon_summary,
        ),
    )
    sel_daemon = policy.select_next_job(
        daemon_node, queues, [strict_bench, normal_gpu], [], [], now=2500.0
    )
    assert sel_daemon.needs_strict_drain is False
    assert sel_daemon.selected_job is not None
    assert sel_daemon.selected_job.job_id == "gpu-1"

    rankings = policy.explain_ranking(
        [strict_bench, normal_gpu], queues, [daemon_node], [], now=2500.0
    )
    bench_rank = next(r for r in rankings if r["job_id"] == "bench-1")
    assert "strict_external_contenders(os_indexing_or_backup:mediaanalysisd(pid=43666,171%))" in bench_rank["summary"]
    assert "high_cpu_process" not in bench_rank["summary"]

    # 3. External AGX utilization >= 5% with 0 process contenders surfaces strict_external_agx_busy(31.0%)
    #    without triggering strict_settling to starve non-strict gpu_decode.
    agx_only_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            agx_util_pct=31.0,
            external_contenders=0,
            external_contender_summary=None,
        ),
    )
    dec_agx_only = policy.can_node_admit(agx_only_node, queues["gpu"], strict_bench, [])
    assert dec_agx_only.admitted is False
    assert dec_agx_only.reason == "strict_external_agx_busy(31.0%)"
    sel_agx_only = policy.select_next_job(
        agx_only_node, queues, [strict_bench, normal_gpu], [], [], now=2500.0
    )
    assert sel_agx_only.selected_job is not None
    assert sel_agx_only.selected_job.job_id == "gpu-1"


def test_lower_priority_strict_bench_does_not_steal_reservation_ahead_of_urgent_gpu_waiter_fs_r5fi(
    tmp_path: Path,
) -> None:
    """fs-r5fi: lower-priority exclusive_bench must not reserve node ahead of strictly higher-priority queued jobs."""
    store = StateStore(tmp_path / "strict_prio_inversion.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=10.0,
        )
        # 1. Active GPU decode job occupies the 1 GPU slot (with non-critical CLTM clamping).
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "active.py"], priority=-5, mem_gb=6.0),
            job_id="gpu-active",
            now=10.0,
        )
        active_claim = store.claim_next_job("m4-pro", now=11.0)
        assert active_claim.job is not None and active_claim.job.job_id == "gpu-active"

        # 2. Queue an older prio=0 promoted exclusive_bench AND a higher-urgency prio=-5 gpu_decode.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench.py"],
                quiesce="strict",
                priority=0,
                mem_gb=6.0,
                est_sec=240.0,
            ),
            job_id="bench-p0",
            now=12.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "urgent.py"],
                priority=-5,
                mem_gb=6.0,
                est_sec=60.0,
            ),
            job_id="gpu-urgent",
            now=2000.0,
        )

        # Even after bench-p0 hits max_wait_sec promotion (still eff_prio=0 > -5) and GPU is CLTM-clamped,
        # bench-p0 MUST NOT reserve m4-pro ahead of prio=-5 gpu-urgent!
        busy_tel = NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=22.0,
            agx_util_pct=100.0,
            gpu_cltm_frac=0.95,
            thermal_state="fair",
            active_jobs=1,
            active_gpu_slots=1,
            active_mem_gb=6.0,
        )
        poll = store.claim_next_job("m4-pro", now=2100.0, telemetry=busy_tel)
        assert poll.job is None
        assert poll.needs_strict_drain is False
        assert poll.reserved_job_id is None
        assert store.get_node("m4-pro").reserved_strict_job_id is None

        # 3. Once gpu-active finishes, prio=-5 gpu-urgent runs FIRST (not bench-p0).
        store.complete_job(
            "gpu-active",
            "m4-pro",
            active_claim.job.fencing_token,
            JobState.SUCCEEDED,
            0,
            now=2105.0,
        )
        next_claim = store.claim_next_job(
            "m4-pro",
            now=2106.0,
            telemetry=NodeTelemetry(
                burden_state=BurdenState.PRESSURED,
                free_uma_gb=28.0,
                agx_util_pct=0.0,
                gpu_cltm_frac=0.80,
                thermal_state="fair",
            ),
        )
        assert next_claim.job is not None and next_claim.job.job_id == "gpu-urgent"

        # 4. Now queue an equal-priority prio=0 gpu_decode cutter while gpu-urgent runs:
        #    with no prio < 0 waiters left, bench-p0 (prio=0) MUST reserve ahead of prio=0 cutter (fs-zk8k preserved)!
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "cutter.py"],
                priority=0,
                mem_gb=6.0,
                est_sec=10.0,
            ),
            job_id="gpu-p0-cutter",
            now=2107.0,
        )
        drain_eq = store.claim_next_job("m4-pro", now=2108.0, telemetry=busy_tel)
        assert drain_eq.job is None
        assert drain_eq.needs_strict_drain is True
        assert drain_eq.reserved_job_id == "bench-p0"
        assert store.get_node("m4-pro").reserved_strict_job_id == "bench-p0"

        # 5. If another urgent prio=-5 waiter arrives later while bench-p0 is reserved and active job is still running,
        #    the stale lower-priority reservation clears so prio=-5 runs next.
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "urgent2.py"],
                priority=-5,
                mem_gb=6.0,
                est_sec=30.0,
            ),
            job_id="gpu-urgent-2",
            now=2109.0,
        )
        recheck = store.claim_next_job("m4-pro", now=2110.0, telemetry=busy_tel)
        assert recheck.job is None
        assert recheck.needs_strict_drain is False
        assert store.get_node("m4-pro").reserved_strict_job_id is None

        # 6. A prio=-5 waiter targeting a DIFFERENT node must NOT block bench-p0 from reserving m4-pro.
        store.cancel_job("gpu-urgent-2", now=2111.0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "other_node.py"],
                priority=-5,
                mem_gb=6.0,
                require={"node_id": "m5-other"},
            ),
            job_id="gpu-other-node",
            now=2112.0,
        )
        drain_other = store.claim_next_job("m4-pro", now=2113.0, telemetry=busy_tel)
        assert drain_other.needs_strict_drain is True
        assert drain_other.reserved_job_id == "bench-p0"
    finally:
        store.close()


def test_profile_bench_quiesce_soft_relaxes_strict_external_contender_blocking_fs_p3jc() -> None:
    """fs-p3jc: --profile bench --quiesce soft|none skips strict_external_contenders while explicit strict mode blocks."""
    policy = BoPFAgedSJFPolicy()
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}
    contended_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            agx_util_pct=1.0,
            external_contenders=1,
            external_contender_summary="os_indexing_or_backup:mediaanalysisd(pid=59322,128%)",
        ),
    )

    # Explicit strict mode blocks on external contenders.
    strict_spec = JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict")
    assert strict_spec.workload_class == WorkloadClass.EXCLUSIVE_BENCH
    assert strict_spec.quiesce == QuiesceMode.STRICT
    strict_job = JobRecord(job_id="bench-strict", spec=strict_spec)
    dec_strict = policy.can_node_admit(contended_node, queues["gpu"], strict_job, [])
    assert dec_strict.admitted is False
    assert "strict_external_contenders" in dec_strict.reason

    # 2. --profile bench --quiesce soft (and none) relaxes workload_class to gpu_decode while preserving bench presets.
    for q_mode in (QuiesceMode.SOFT, QuiesceMode.NONE):
        relaxed_spec = JobSpec.from_profile(Profile.BENCH, ["python", "probe.py"], quiesce=q_mode)
        assert relaxed_spec.workload_class == WorkloadClass.GPU_DECODE
        assert relaxed_spec.quiesce == q_mode
        assert relaxed_spec.mem_gb == 5.5
        assert relaxed_spec.min_free_mem_gb == 5.5
        assert relaxed_spec.dvfs_prewarm_hint is True
        relaxed_job = JobRecord(job_id=f"bench-{q_mode.value}", spec=relaxed_spec)
        dec_relaxed = policy.can_node_admit(contended_node, queues["gpu"], relaxed_job, [])
        assert dec_relaxed.admitted is True, f"expected admission for bench --quiesce {q_mode.value}, got {dec_relaxed}"

    # 3. Explicit --class exclusive_bench is respected even if quiesce="soft" is also passed.
    explicit_spec = JobSpec.from_profile(
        Profile.BENCH,
        ["python", "bench.py"],
        workload_class=WorkloadClass.EXCLUSIVE_BENCH,
        quiesce=QuiesceMode.SOFT,
    )
    assert explicit_spec.workload_class == WorkloadClass.EXCLUSIVE_BENCH
    dec_explicit = policy.can_node_admit(
        contended_node, queues["gpu"], JobRecord(job_id="bench-explicit", spec=explicit_spec), []
    )
    assert dec_explicit.admitted is False
    assert "strict_external_contenders" in dec_explicit.reason


def test_max_strict_wait_sec_degrades_rotating_contenders_and_keeps_hard_guards_fs_y6o7(
    tmp_path: Path,
) -> None:
    """fs-y6o7: max_strict_wait_sec unblocks starving strict bench under rotating contenders while keeping flock/critical/drain guards."""
    from fast_worker.models import JobReceipt, compute_valid_row61

    policy = BoPFAgedSJFPolicy()
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}
    rotating_contenders = [
        ("os_indexing_or_backup:mds(pid=349,62%)", 2.0),
        ("os_indexing_or_backup:bird(pid=711,31%)", 1.0),
        ("os_indexing_or_backup:xprotectremediator(pid=922,54%)", 0.5),
        ("os_indexing_or_backup:contactsd(pid=815,28%)", 0.5),
        ("os_indexing_or_backup:knowledgeconstructiond(pid=998,44%)", 38.0),
    ]

    # 1. Default max_strict_wait_sec=None stays strictly fail-closed even after 3+ hours.
    strict_default = JobRecord(
        job_id="bench-default",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict"),
        enqueued_at=1000.0,
    )
    node_rot = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            agx_util_pct=38.0,
            external_contenders=1,
            external_contender_summary=rotating_contenders[-1][0],
        ),
    )
    dec_default = policy.can_node_admit(node_rot, queues["gpu"], strict_default, [], now=15000.0)
    assert dec_default.admitted is False
    assert "strict_external_contenders" in dec_default.reason

    # 2. Job-level max_strict_wait_sec=1800 blocks while waited < 1800s across rotating contenders,
    #    then admits with admitted_quiesce_degraded once waited >= 1800s.
    strict_bounded = JobRecord(
        job_id="bench-bounded",
        spec=JobSpec.from_profile(
            Profile.BENCH, ["python", "bench.py"], quiesce="strict", max_strict_wait_sec=1800.0
        ),
        enqueued_at=1000.0,
    )
    for idx, (summary, agx_val) in enumerate(rotating_contenders):
        n_tick = NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.CONTENDED_EXTERNAL,
                free_uma_gb=32.0,
                agx_util_pct=agx_val,
                external_contenders=1,
                external_contender_summary=summary,
            ),
        )
        t_before = 1000.0 + (idx + 1) * 300.0  # 300s..1500s < 1800s
        dec_pre = policy.can_node_admit(n_tick, queues["gpu"], strict_bounded, [], now=t_before)
        assert dec_pre.admitted is False
        assert "strict_external_contenders" in dec_pre.reason

    dec_post = policy.can_node_admit(node_rot, queues["gpu"], strict_bounded, [], now=2805.0)
    assert dec_post.admitted is True
    assert dec_post.reason == "admitted_quiesce_degraded(waited=1805s>=1800s)"

    # 3. Hard safety invariants STILL block even after max_strict_wait_sec is exceeded:
    #    (a) external legacy GPU flock, (b) critical thermal/VM pressure, (c) active managed job drain.
    node_flock = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            external_flock_held=True,
            external_contenders=1,
        ),
    )
    dec_flock = policy.can_node_admit(node_flock, queues["gpu"], strict_bounded, [], now=5000.0)
    assert dec_flock.admitted is False
    assert "external_flock_held" in dec_flock.reason

    node_crit = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=32.0,
            thermal_state="critical",
        ),
    )
    dec_crit = policy.can_node_admit(node_crit, queues["gpu"], strict_bounded, [], now=5000.0)
    assert dec_crit.admitted is False
    assert "critical_pressure" in dec_crit.reason

    active_gpu = JobRecord(
        job_id="gpu-running",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "run.py"]),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    dec_drain = policy.can_node_admit(node_rot, queues["gpu"], strict_bounded, [active_gpu], now=5000.0)
    assert dec_drain.admitted is False
    assert dec_drain.needs_strict_drain is True

    # 4. Node-level max_strict_wait_sec applies when job omits max_strict_wait_sec, and tune_job supports it live.
    store = StateStore(tmp_path / "y6o7_store.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            config=NodeConfig(max_strict_wait_sec=900.0),
            telemetry=node_rot.telemetry,
            now=1000.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict"),
            job_id="bench-node-opt",
            now=1000.0,
        )
        c_early = store.claim_next_job("m4-pro", now=1500.0)
        assert c_early.job is None
        c_late = store.claim_next_job("m4-pro", now=1950.0)
        assert c_late.job is not None and c_late.job.job_id == "bench-node-opt"

        # Live tune_job can set max_strict_wait_sec on an already-queued strict job.
        store.update_node_config("m4-pro", {"max_strict_wait_sec": None}, now=2000.0)
        store.complete_job("bench-node-opt", "m4-pro", c_late.job.fencing_token, JobState.SUCCEEDED, 0, now=2001.0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench2.py"], quiesce="strict"),
            job_id="bench-tuned",
            now=2000.0,
        )
        assert store.claim_next_job("m4-pro", now=2600.0).job is None
        store.tune_job("bench-tuned", {"max_strict_wait_sec": 300.0}, now=2601.0)
        c_tuned = store.claim_next_job("m4-pro", now=2602.0)
        assert c_tuned.job is not None and c_tuned.job.job_id == "bench-tuned"
    finally:
        store.close()

    # 5. compute_valid_row61 MUST return False when quiesce_degraded=True.
    degraded_receipt = JobReceipt(
        job_id="bench-bounded",
        node_id="m4-pro",
        state="succeeded",
        exit_code=0,
        quiesce_mode="strict",
        quiescence_contenders_start=0,
        agx_util_start_pct=1.0,
        swap_delta_mib=0.0,
        extra={"quiesce_degraded": True, "contenders_seen": [rotating_contenders[0][0]]},
    )
    assert compute_valid_row61(degraded_receipt) is False


def test_fs_k8ad_midrun_contention_validity_and_rerun_on_contention(tmp_path: Path) -> None:
    """fs-k8ad: mid-run contender validity gating, blip tolerance, and --rerun-on-contention receipt linking."""
    from fast_worker.models import compute_valid_row61, evaluate_midrun_contention

    def _base_receipt(extra: dict[str, Any], duration_sec: float = 120.0) -> JobReceipt:
        return JobReceipt(
            job_id="bench-k8ad",
            node_id="m4-pro",
            state="succeeded",
            exit_code=0,
            duration_sec=duration_sec,
            quiesce_mode="strict",
            quiescence_contenders_start=0,
            agx_util_start_pct=0.4,
            swap_delta_mib=0.0,
            extra=extra,
        )

    # 1. Clean run stays valid_row61=True.
    clean = _base_receipt({"contender_samples": [], "during_total_ticks": 40})
    assert evaluate_midrun_contention(clean) == (False, None)
    assert compute_valid_row61(clean) is True

    # 2. Managed job's own AGX util (contender_count=0, high agx_util_pct) stays valid_row61=True.
    own_agx = _base_receipt(
        {
            "contender_samples": [
                {"t_sec": 2.0, "phase": "during", "tick_index": 1, "agx_util_pct": 96.0, "contender_count": 0, "contenders": []},
                {"t_sec": 4.0, "phase": "during", "tick_index": 2, "agx_util_pct": 98.0, "contender_count": 0, "contenders": []},
            ],
            "during_total_ticks": 10,
        }
    )
    assert evaluate_midrun_contention(own_agx) == (False, None)
    assert compute_valid_row61(own_agx) is True

    # 3. Single blip under threshold stays valid_row61=True.
    blip = _base_receipt(
        {
            "contender_samples": [
                {
                    "t_sec": 20.0,
                    "phase": "during",
                    "tick_index": 10,
                    "contender_count": 1,
                    "contenders": ["os_indexing_or_backup:mediaanalysisd(180%)"],
                    "categories": ["os_indexing_or_backup"],
                }
            ],
            "during_total_ticks": 60,
            "during_contended_ticks": 1,
            "during_max_consec_contended": 1,
        }
    )
    assert evaluate_midrun_contention(blip) == (False, None)
    assert compute_valid_row61(blip) is True

    # 4. Sustained (>= 2 consecutive) mid-run contender invalidates and records invalid_reason.
    sustained = _base_receipt(
        {
            "contender_samples": [
                {
                    "t_sec": 10.0,
                    "phase": "during",
                    "tick_index": 5,
                    "contender_count": 1,
                    "contenders": ["os_indexing_or_backup:mediaanalysisd(300%)"],
                    "categories": ["os_indexing_or_backup"],
                },
                {
                    "t_sec": 12.0,
                    "phase": "during",
                    "tick_index": 6,
                    "contender_count": 1,
                    "contenders": ["os_indexing_or_backup:mediaanalysisd(310%)"],
                    "categories": ["os_indexing_or_backup"],
                },
            ],
            "during_total_ticks": 60,
            "during_contended_ticks": 2,
            "during_max_consec_contended": 2,
        }
    )
    assert evaluate_midrun_contention(sustained) == (
        True,
        "midrun_contention:os_indexing_or_backup",
    )
    assert compute_valid_row61(sustained) is False
    assert sustained.extra["invalid_reason"] == "midrun_contention:os_indexing_or_backup"
    assert sustained.extra["midrun_contended"] is True

    # 5. Non-consecutive duty-cycle breach (>= 5% of ticks across >= 2 samples) invalidates.
    duty_bad = _base_receipt(
        {
            "contender_samples": [
                {"t_sec": 4.0, "phase": "during", "tick_index": 2, "contender_count": 1, "contenders": ["high_cpu_process:python(120%)"]},
                {"t_sec": 16.0, "phase": "during", "tick_index": 8, "contender_count": 1, "contenders": ["high_cpu_process:python(130%)"]},
                {"t_sec": 28.0, "phase": "during", "tick_index": 14, "contender_count": 1, "contenders": ["high_cpu_process:python(110%)"]},
            ],
            "during_total_ticks": 40,
            "during_contended_ticks": 3,
            "during_max_consec_contended": 1,
        }
    )
    assert evaluate_midrun_contention(duty_bad) == (True, "midrun_contention:high_cpu_process")
    assert compute_valid_row61(duty_bad) is False

    # 6. --rerun-on-contention 1 requeues once, links prior_receipts, and stops after N reruns.
    store = StateStore(tmp_path / "k8ad_rerun.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=1000.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench.py"],
                quiesce="strict",
                rerun_on_contention=1,
                retry_backoff_sec=0.0,
            ),
            job_id="bench-rerun-1",
            now=1000.0,
        )
        c1 = store.claim_next_job("m4-pro", now=1001.0)
        assert c1.job is not None and c1.job.attempts == 1
        after_first = store.complete_job(
            "bench-rerun-1",
            "m4-pro",
            c1.job.fencing_token,
            JobState.SUCCEEDED,
            exit_code=0,
            receipt=sustained,
            now=1060.0,
        )
        assert after_first.state == JobState.QUEUED
        assert len(after_first.prior_receipts) == 1
        assert after_first.prior_receipts[0]["valid_row61"] is False
        assert after_first.prior_receipts[0]["extra"]["invalid_reason"] == "midrun_contention:os_indexing_or_backup"

        # Second attempt succeeds cleanly -> terminal SUCCEEDED with prior_receipts linked!
        c2 = store.claim_next_job("m4-pro", now=1061.0)
        assert c2.job is not None and c2.job.attempts == 2
        clean_attempt2 = _base_receipt({"contender_samples": [], "during_total_ticks": 30})
        clean_attempt2.attempt = 2
        clean_attempt2.valid_row61 = compute_valid_row61(clean_attempt2)
        assert clean_attempt2.valid_row61 is True
        after_second = store.complete_job(
            "bench-rerun-1",
            "m4-pro",
            c2.job.fencing_token,
            JobState.SUCCEEDED,
            exit_code=0,
            receipt=clean_attempt2,
            now=1120.0,
        )
        assert after_second.state == JobState.SUCCEEDED
        assert after_second.contended_midrun is False
        assert after_second.receipt is not None
        assert after_second.receipt["valid_row61"] is True
        assert len(after_second.prior_receipts) == 1
        assert len(after_second.receipt["extra"]["prior_receipts"]) == 1

        # Queue-level default_rerun_on_contention applies when job leaves rerun_on_contention=0,
        # and does not loop forever once budget is exhausted.
        store.update_queue("gpu", {"default_rerun_on_contention": 1}, now=1200.0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "bench2.py"], quiesce="strict", retry_backoff_sec=0.0),
            job_id="bench-rerun-q",
            now=1200.0,
        )
        cq1 = store.claim_next_job("m4-pro", now=1201.0)
        assert cq1.job is not None
        r1 = store.complete_job(
            "bench-rerun-q", "m4-pro", cq1.job.fencing_token, JobState.SUCCEEDED, 0, receipt=sustained, now=1260.0
        )
        assert r1.state == JobState.QUEUED
        assert len(r1.prior_receipts) == 1

        cq2 = store.claim_next_job("m4-pro", now=1261.0)
        assert cq2.job is not None
        r2 = store.complete_job(
            "bench-rerun-q", "m4-pro", cq2.job.fencing_token, JobState.SUCCEEDED, 0, receipt=sustained, now=1320.0
        )
        assert r2.state == JobState.SUCCEEDED
        assert r2.contended_midrun is True
        assert r2.receipt is not None and r2.receipt["valid_row61"] is False
        assert len(r2.prior_receipts) == 1
        assert len(r2.receipt["extra"]["prior_receipts"]) == 1
    finally:
        store.close()


def test_fs_akyv_node_pin_blocker_hint_chip_gpu_family_and_relax_tune(tmp_path: Path) -> None:
    """fs-akyv: pin-blocker hint emitted only when pin is sole blocker on an admissible sibling; chip/gpu_family selectors; tune require->prefer."""
    policy = BoPFAgedSJFPolicy()
    m4 = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=36.0,
            external_contenders=1,
            agx_util_pct=20.0,
        ),
    )
    m5 = NodeRecord(
        node_id="m5-base",
        caps=NodeCapabilities(
            os="darwin",
            arch="arm64",
            chip_family="M5",
            mem_gb=24.0,
            cpu_cores=10,
            perf_cores=4,
            eff_cores=6,
            gpu_cores=10,
            has_nax=True,
            ane_cores=16,
        ),
        telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=18.0, agx_util_pct=0.0),
    )
    queues = {"gpu": QueueConfig(name="gpu", max_concurrent=1)}

    # 1. chip and gpu_family selectors (inferred Apple9 for M4 Pro, Apple10 for M5).
    assert m4.caps.gpu_family == "Apple9"
    assert m5.caps.gpu_family == "Apple10"

    j_chip = JobRecord(
        job_id="j-chip",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "a.py"], require={"chip": "M4 Pro"}),
    )
    assert policy.matches_capabilities(m4, j_chip) == (True, "ok")
    ok_m5_chip, reason_m5_chip = policy.matches_capabilities(m5, j_chip)
    assert ok_m5_chip is False and reason_m5_chip.startswith("require_chip(")

    j_gfam = JobRecord(
        job_id="j-gfam",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "a.py"], require={"gpu_family": "Apple10"}),
    )
    assert policy.matches_capabilities(m5, j_gfam) == (True, "ok")
    ok_m4_gf, reason_m4_gf = policy.matches_capabilities(m4, j_gfam)
    assert ok_m4_gf is False and reason_m4_gf.startswith("require_gpu_family(")

    # 2. Pin-blocker hint: hidden before max_wait_sec, shown after max_wait_sec when sibling is admissible.
    pinned_job = JobRecord(
        job_id="bench-pinned",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce="strict",
            max_wait_sec=1800.0,
            require={"node_id": "m4-pro"},
        ),
        state=JobState.QUEUED,
        enqueued_at=1000.0,
    )
    # Waited 1000s <= max_wait_sec (1800s) -> NO hint yet.
    ranks_early = policy.explain_ranking([pinned_job], queues, [m4, m5], [], now=2000.0)
    assert ranks_early[0]["pin_blocker_hint"] is None
    assert "pinned to" not in ranks_early[0]["summary"]

    # Waited 2500s > max_wait_sec (1800s) and m5-base is admissible now -> hint SHOWN!
    ranks_late = policy.explain_ranking([pinned_job], queues, [m4, m5], [], now=3500.0)
    hint = ranks_late[0]["pin_blocker_hint"]
    assert hint is not None
    assert "pinned to m4-pro; m5-base is admissible now; consider --prefer node_id=m4-pro or --require chip='m4_pro'" in hint
    assert hint in ranks_late[0]["summary"]
    assert ranks_late[0]["pin_unblocked_nodes"] == ["m5-base"]

    # 3. Hint MUST NOT be emitted if sibling also fails another constraint (e.g. external_flock or min_mem_gb).
    m5_locked = NodeRecord(
        node_id="m5-base",
        caps=m5.caps,
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=18.0,
            external_flock_held=True,
        ),
    )
    ranks_locked = policy.explain_ranking([pinned_job], queues, [m4, m5_locked], [], now=3500.0)
    assert ranks_locked[0]["pin_blocker_hint"] is None
    assert "pinned to" not in ranks_locked[0]["summary"]

    heavy_pinned = JobRecord(
        job_id="bench-heavy-pinned",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce="strict",
            max_wait_sec=1800.0,
            require={"node_id": "m4-pro", "min_mem_gb": 48.0},
        ),
        state=JobState.QUEUED,
        enqueued_at=1000.0,
    )
    ranks_mem = policy.explain_ranking([heavy_pinned], queues, [m4, m5], [], now=3500.0)
    assert ranks_mem[0]["pin_blocker_hint"] is None
    assert "pinned to" not in ranks_mem[0]["summary"]

    # 4. StateStore.tune_job(..., relax_require=["node_id"]) moves require -> prefer cleanly.
    store = StateStore(tmp_path / "akyv_tune.db")
    try:
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench.py"],
                quiesce="strict",
                require={"node_id": "m4-pro", "os": "darwin"},
            ),
            job_id="j-relax",
            now=100.0,
        )
        relaxed = store.tune_job("j-relax", {}, now=105.0, relax_require=["node_id"])
        assert relaxed.require == {"os": "darwin"}
        assert relaxed.prefer == {"node_id": "m4-pro"}
    finally:
        store.close()


def test_fs_yard_owner_offsets_fair_share_convergence_and_preemption_policy(
    tmp_path: Path,
) -> None:
    """fs-yard: sanitized owners, owner offsets, fair-share weight convergence, and non-strict --preemptible victim selection."""
    from fast_worker.models import OwnerConfig, sanitize_owner

    # 1. Owner sanitization strips hostnames and rejects filesystem paths.
    assert sanitize_owner("conv-622d8020") == "conv-622d8020"
    assert sanitize_owner("session:alpha") == "session:alpha"
    assert sanitize_owner("agent@mybox.local") == "agent"
    assert sanitize_owner("worker.internal") == "worker"
    assert sanitize_owner("/var/tmp/workspace/fast-silicon") == ""
    assert sanitize_owner("~/" + "secret") == ""

    # 2. Strict/bench jobs MUST reject preemptible=True.
    with pytest.raises(ValidationError):
        JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="strict", preemptible=True)

    # 3. Owner priority offset changes rank order while explaining offset in status --why.
    store = StateStore(tmp_path / "yard_owners.db")
    try:
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=1000.0,
        )
        store.update_owner("conv-urgent", {"priority_offset": -6, "weight": 2.0}, now=1000.0)
        store.update_owner("conv-batch", {"priority_offset": 2, "weight": 1.0}, now=1000.0)

        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "a.py"], priority=-2, owner="conv-batch", est_sec=60.0),
            job_id="j-batch",
            now=1000.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "b.py"], priority=0, owner="conv-urgent", est_sec=60.0),
            job_id="j-urgent",
            now=1001.0,
        )

        # Effective priorities: j-urgent = 0 + (-6) = -6 vs j-batch = -2 + 2 = 0 -> j-urgent ranks first!
        st = store.build_cluster_status(include_why=True, now=1005.0)
        assert st.rankings[0]["job_id"] == "j-urgent"
        assert st.rankings[0]["owner"] == "conv-urgent"
        assert st.rankings[0]["owner_priority_offset"] == -6
        assert st.rankings[0]["effective_priority"] == -6
        assert "owner=conv-urgent" in st.rankings[0]["summary"]
        assert st.rankings[1]["job_id"] == "j-batch"
        assert st.rankings[1]["effective_priority"] == 0

        claimed_first = store.claim_next_job("m4-pro", now=1006.0)
        assert claimed_first.job is not None and claimed_first.job.job_id == "j-urgent"
        store.complete_job("j-urgent", "m4-pro", claimed_first.job.fencing_token, JobState.SUCCEEDED, 0, now=1066.0)
        claimed_second = store.claim_next_job("m4-pro", now=1067.0)
        assert claimed_second.job is not None and claimed_second.job.job_id == "j-batch"
        store.complete_job("j-batch", "m4-pro", claimed_second.job.fencing_token, JobState.SUCCEEDED, 0, now=1127.0)
    finally:
        store.close()

    # 4. Fair-share weight convergence: Owner A (weight=3.0) vs Owner B (weight=1.0) over 8 equal 60s jobs -> 6:2 (3:1)!
    fs_store = StateStore(tmp_path / "yard_fairshare.db")
    try:
        fs_store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=2000.0,
        )
        fs_store.update_owner("owner-a", {"weight": 3.0}, now=2000.0)
        fs_store.update_owner("owner-b", {"weight": 1.0}, now=2000.0)
        for idx in range(8):
            fs_store.submit_job(
                JobSpec.from_profile(Profile.GPU, ["python", f"a{idx}.py"], owner="owner-a", est_sec=60.0, max_jumps=100),
                job_id=f"a-{idx}",
                now=2000.0 + idx * 0.01,
            )
            fs_store.submit_job(
                JobSpec.from_profile(Profile.GPU, ["python", f"b{idx}.py"], owner="owner-b", est_sec=60.0, max_jumps=100),
                job_id=f"b-{idx}",
                now=2000.0 + idx * 0.01 + 0.005,
            )
        counts = {"owner-a": 0, "owner-b": 0}
        t_now = 2010.0
        for _ in range(8):
            c = fs_store.claim_next_job("m4-pro", now=t_now)
            assert c.job is not None
            counts[c.job.owner] += 1
            t_now += 60.0
            fs_store.complete_job(c.job.job_id, "m4-pro", c.job.fencing_token, JobState.SUCCEEDED, 0, now=t_now)
            t_now += 1.0
        assert counts["owner-a"] == 6 and counts["owner-b"] == 2
    finally:
        fs_store.close()

    # 5. Preemption safety: non-preemptible and strict jobs are never auto-preempted; --preemptible victim IS preempted when margin met.
    p_store = StateStore(tmp_path / "yard_preempt.db")
    try:
        p_store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=36.0),
            now=3000.0,
        )
        # Non-preemptible job is NEVER auto-preempted even by prio=-10.
        p_store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "steady.py"], priority=0, preemptible=False),
            job_id="j-nonpreempt",
            now=3000.0,
        )
        c_np = p_store.claim_next_job("m4-pro", now=3001.0)
        assert c_np.job is not None
        p_store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "urgent.py"], priority=-10),
            job_id="j-urgent-np",
            now=3002.0,
        )
        hb_np = p_store.renew_lease("j-nonpreempt", "m4-pro", c_np.job.fencing_token, now=3003.0)
        assert bool(hb_np.get("preempt_requested", False)) is False
        p_store.complete_job("j-nonpreempt", "m4-pro", c_np.job.fencing_token, JobState.SUCCEEDED, 0, now=3004.0)
        c_u = p_store.claim_next_job("m4-pro", now=3005.0)
        assert c_u.job is not None
        p_store.complete_job(c_u.job.job_id, "m4-pro", c_u.job.fencing_token, JobState.SUCCEEDED, 0, now=3006.0)

        # Strict bench job is NEVER auto-preempted even by prio=-20.
        p_store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "strict.py"], quiesce="strict", priority=0),
            job_id="j-strict",
            now=3010.0,
        )
        c_st = p_store.claim_next_job("m4-pro", now=3011.0)
        assert c_st.job is not None
        p_store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "urgent2.py"], priority=-20),
            job_id="j-urgent-st",
            now=3012.0,
        )
        hb_st = p_store.renew_lease("j-strict", "m4-pro", c_st.job.fencing_token, now=3013.0)
        assert bool(hb_st.get("preempt_requested", False)) is False
        p_store.complete_job("j-strict", "m4-pro", c_st.job.fencing_token, JobState.SUCCEEDED, 0, now=3014.0)
        c_u2 = p_store.claim_next_job("m4-pro", now=3015.0)
        assert c_u2.job is not None
        p_store.complete_job(c_u2.job.job_id, "m4-pro", c_u2.job.fencing_token, JobState.SUCCEEDED, 0, now=3016.0)

        # Preemptible job IS flagged once queued job outranks it by >= margin (5), and release_claim preserves attempts + enqueued_at.
        p_store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "ckpt.py"], priority=0, preemptible=True),
            job_id="j-victim",
            now=3020.0,
        )
        c_vic = p_store.claim_next_job("m4-pro", now=3021.0)
        assert c_vic.job is not None and c_vic.job.attempts == 1
        p_store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "probe.py"], priority=-5),
            job_id="j-probe",
            now=3025.0,
        )
        hb_vic = p_store.renew_lease("j-victim", "m4-pro", c_vic.job.fencing_token, now=3026.0)
        assert hb_vic["preempt_requested"] is True
        assert hb_vic["preempted_by"] == "j-probe"

        requeued = p_store.release_claim(
            "j-victim",
            "m4-pro",
            c_vic.job.fencing_token,
            reason="preempted_by:j-probe",
            now=3028.0,
        )
        assert requeued.state == JobState.QUEUED
        assert requeued.attempts == 0  # attempt budget preserved
        assert requeued.enqueued_at == 3020.0  # queue age preserved
        assert requeued.preempted_by == "j-probe"
        assert requeued.failure_reason == "preempted_by:j-probe"
        assert requeued.preempt_requested is False
    finally:
        p_store.close()


def test_mem_heavy_respects_queue_max_concurrent_and_uma_cpu_caps_fs_b2am(
    tmp_path: Path,
) -> None:
    """fs-b2am: mem queue defaults to 1, raising --max-concurrent N admits up to N if UMA & cores fit."""
    policy = BoPFAgedSJFPolicy()
    m4 = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),  # 48 GB UMA (78% cap = 37.44 GB), 14 cores
        telemetry=NodeTelemetry(free_uma_gb=33.0, swap_free_mib=4096.0),
    )

    def _mk_mem(jid: str, *, mem_gb: float = 8.0, cpu_cores: int = 2, state: JobState = JobState.QUEUED, queue: str = "mem") -> JobRecord:
        spec = JobSpec.from_profile(
            Profile.MEM_HEAVY,
            ["lake", "build", jid],
            queue=queue,
            mem_gb=mem_gb,
            cpu_cores=cpu_cores,
        )
        return JobRecord(
            job_id=jid,
            spec=spec,
            state=state,
            node_id="m4-pro" if state == JobState.RUNNING else None,
        )

    # 1. Default StateStore mem queue has max_concurrent=1 (single-slot default preserved).
    store = StateStore(tmp_path / "mem_conc.db")
    try:
        q_default = store.get_queue("mem")
        assert q_default.max_concurrent == 1
        store.register_node(
            "m4-pro",
            _m4_pro_caps(),
            telemetry=NodeTelemetry(free_uma_gb=33.0, swap_free_mib=4096.0),
        )
        for i in range(4):
            store.submit_job(
                JobSpec.from_profile(
                    Profile.MEM_HEAVY,
                    ["lake", "build", f"m{i}"],
                    mem_gb=6.0,
                    cpu_cores=2,
                ),
                job_id=f"mem-{i}",
            )
        c0 = store.claim_next_job("m4-pro", lease_ttl_sec=60.0)
        assert c0.job is not None and c0.job.job_id == "mem-0"
        # Default max_concurrent=1 blocks second claim.
        c_blocked = store.claim_next_job("m4-pro", lease_ttl_sec=60.0)
        assert c_blocked.job is None

        # 2. Raising mem queue max_concurrent=3 admits 2 more concurrent jobs (3 total) while UMA & cores fit!
        q_raised = store.update_queue("mem", {"max_concurrent": 3})
        assert q_raised.max_concurrent == 3
        c1 = store.claim_next_job("m4-pro", lease_ttl_sec=60.0)
        c2 = store.claim_next_job("m4-pro", lease_ttl_sec=60.0)
        assert c1.job is not None and c1.job.job_id == "mem-1"
        assert c2.job is not None and c2.job.job_id == "mem-2"

        # 3. 4th job exceeds queue.max_concurrent=3 and reports a clear cap reason.
        c3 = store.claim_next_job("m4-pro", lease_ttl_sec=60.0)
        assert c3.job is None
        st = store.build_cluster_status(policy=policy, include_why=True)
        assert len(st.rankings) == 1
        assert "queue_max_concurrent(3/3)" in st.rankings[0]["summary"]
        assert "mem_heavy_slot_busy" not in st.rankings[0]["summary"]
    finally:
        store.close()

    # 4. Cross-queue mem_heavy cap reports mem_heavy_max_concurrent(N/N), not hardcoded single-slot.
    q_custom_2 = QueueConfig(name="mem-alt", max_concurrent=2)
    r1 = _mk_mem("r1", mem_gb=6.0, cpu_cores=2, state=JobState.RUNNING, queue="mem")
    r2 = _mk_mem("r2", mem_gb=6.0, cpu_cores=2, state=JobState.RUNNING, queue="mem")
    cand = _mk_mem("c-alt", mem_gb=6.0, cpu_cores=2, queue="mem-alt")
    dec_cross = policy.can_node_admit(m4, q_custom_2, cand, [r1, r2])
    assert dec_cross.admitted is False
    assert dec_cross.reason == "mem_heavy_max_concurrent(2/2)"

    # 5. UMA budget and CPU-core ceilings still gate concurrent mem_heavy jobs safely.
    q_mem_4 = QueueConfig(name="mem", max_concurrent=4)
    big1 = _mk_mem("b1", mem_gb=16.0, cpu_cores=2, state=JobState.RUNNING)
    big2 = _mk_mem("b2", mem_gb=16.0, cpu_cores=2, state=JobState.RUNNING)
    big3 = _mk_mem("b3", mem_gb=10.0, cpu_cores=2)
    dec_uma = policy.can_node_admit(m4, q_mem_4, big3, [big1, big2])
    assert dec_uma.admitted is False
    assert dec_uma.reason.startswith("uma_budget_exceeded(")

    wide1 = _mk_mem("w1", mem_gb=4.0, cpu_cores=8, state=JobState.RUNNING)
    wide2 = _mk_mem("w2", mem_gb=4.0, cpu_cores=8)
    dec_cores = policy.can_node_admit(m4, q_mem_4, wide2, [wide1])
    assert dec_cores.admitted is False
    assert dec_cores.reason == "cpu_cores_exhausted(16/14)"


def test_strict_reservation_idle_on_external_contention_visibility_and_recovery_fs_l8gq(
    tmp_path: Path,
) -> None:
    """fs-l8gq: expose external blocker, reservation age, and unknown start when external burden keeps a strict reservation idle; preserve clear, cancel, and auto-release recovery."""
    from fast_worker.cli import _format_status_text
    from fast_worker.protocol import ClusterStatus

    store = StateStore(tmp_path / "l8gq_strict.sqlite3")
    try:
        t0 = 10000.0
        idle_tel = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=36.0,
            agx_util_pct=0.5,
            external_contenders=0,
            active_jobs=0,
            active_gpu_slots=0,
            idle_cpu_cores=13.5,
            sampled_at=t0,
        )
        busy_tel = NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=30.0,
            agx_util_pct=50.0,
            external_contenders=0,
            active_jobs=1,
            active_gpu_slots=1,
            idle_cpu_cores=12.0,
            sampled_at=t0 + 1.0,
        )
        ext_summary = "browser:Chrome(pid=42,85%), virtualization:qemu(pid=99,70%)"
        contended_idle_tel = NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=36.0,
            agx_util_pct=1.0,
            external_contenders=2,
            external_contender_summary=ext_summary,
            active_jobs=0,
            active_gpu_slots=0,
            idle_cpu_cores=11.0,
            sampled_at=t0 + 700.0,
        )

        store.register_node("m4-pro", _m4_pro_caps(), telemetry=idle_tel, now=t0)

        # 1. Start a GPU job, enqueue a strict benchmark + waiting CPU probe, and reserve the node.
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "prior.py"], est_sec=60.0),
            job_id="gpu-prior",
            now=t0,
        )
        c_prior = store.claim_next_job("m4-pro", now=t0 + 1.0, telemetry=idle_tel)
        assert c_prior.job is not None and c_prior.job.job_id == "gpu-prior"

        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "bench_strict.py"], quiesce="strict", est_sec=120.0
            ),
            job_id="bench-strict",
            now=t0 + 2.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "cpu_probe.py"], est_sec=30.0),
            job_id="cpu-probe",
            now=t0 + 3.0,
        )
        drain_res = store.claim_next_job("m4-pro", now=t0 + 10.0, telemetry=busy_tel)
        assert drain_res.job is None
        assert drain_res.needs_strict_drain is True
        assert drain_res.reserved_job_id == "bench-strict"
        node_res = store.get_node("m4-pro")
        assert node_res.reserved_strict_job_id == "bench-strict"
        assert node_res.reserved_strict_since == pytest.approx(t0 + 10.0)

        # 2. Prior GPU job completes, leaving zero scheduled work while external contenders arrive.
        store.complete_job(
            "gpu-prior",
            "m4-pro",
            c_prior.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=t0 + 15.0,
        )
        store.heartbeat_node("m4-pro", contended_idle_tel, now=t0 + 710.0)

        status = store.build_cluster_status(include_why=True, now=t0 + 710.0)
        # Verify wire-protocol round-trip preserves reserved_strict_since and float-only etas.
        roundtrip = ClusterStatus.from_dict(status.to_dict())
        rt_node = roundtrip.nodes[0]
        assert rt_node.reserved_strict_job_id == "bench-strict"
        assert rt_node.reserved_strict_since == pytest.approx(t0 + 10.0)

        # Strict job and waiting CPU job BOTH expose unknown start time + 700s reservation age.
        strict_eta = roundtrip.etas["bench-strict"]
        assert strict_eta["external_wait"] == 1.0
        assert strict_eta["strict_reservation_age_sec"] == pytest.approx(700.0)
        cpu_eta = roundtrip.etas["cpu-probe"]
        assert cpu_eta["external_wait"] == 1.0
        assert cpu_eta["blocked_by_strict_reservation"] == 1.0
        assert cpu_eta["strict_reservation_age_sec"] == pytest.approx(700.0)

        # Rankings expose external blocker + reservation age while preserving exact node_reserved_strict reason.
        by_jid = {r["job_id"]: r for r in roundtrip.rankings}
        assert by_jid["bench-strict"]["external_blocker"] == f"strict_external_contenders({ext_summary})"
        assert by_jid["bench-strict"]["strict_reservation_age_sec"] == pytest.approx(700.0)
        assert by_jid["cpu-probe"]["blocked_nodes"][0]["reason"] == "node_reserved_strict"
        assert by_jid["cpu-probe"]["external_blocker"] == f"strict_external_contenders({ext_summary})"
        assert by_jid["cpu-probe"]["strict_reservation_age_sec"] == pytest.approx(700.0)

        rendered = _format_status_text(roundtrip, include_why=True)
        assert "strict_reservation=bench-strict (idle, age=12m, blocked_by=external, other_work_blocked=yes)" in rendered
        assert f"external_contenders=2 ({ext_summary})" in rendered
        assert "start~? (waiting on external activity; reserved 12m)" in rendered
        assert "start~? (strict reservation idle 12m, waiting on external activity)" in rendered

        # 3. When external activity clears, the strict job admits immediately (strict rules preserved).
        clear_tel = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=36.0,
            agx_util_pct=0.5,
            external_contenders=0,
            active_jobs=0,
            active_gpu_slots=0,
            idle_cpu_cores=13.5,
            sampled_at=t0 + 720.0,
        )
        c_strict = store.claim_next_job("m4-pro", now=t0 + 720.0, telemetry=clear_tel)
        assert c_strict.job is not None and c_strict.job.job_id == "bench-strict"
        assert store.get_node("m4-pro").reserved_strict_job_id is None
        assert store.get_node("m4-pro").reserved_strict_since is None
        store.complete_job(
            "bench-strict",
            "m4-pro",
            c_strict.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=t0 + 730.0,
        )
        # Drain cpu-probe so the next scenario starts cleanly.
        c_cpu = store.claim_next_job("m4-pro", now=t0 + 731.0, telemetry=clear_tel)
        assert c_cpu.job is not None and c_cpu.job.job_id == "cpu-probe"
        store.complete_job(
            "cpu-probe",
            "m4-pro",
            c_cpu.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=t0 + 732.0,
        )

        # 4. Owner cancels waiting strict job -> reservation releases and waiting CPU job immediately runs.
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "prior2.py"], est_sec=30.0),
            job_id="gpu-prior-2",
            now=t0 + 800.0,
        )
        c_p2 = store.claim_next_job("m4-pro", now=t0 + 801.0, telemetry=clear_tel)
        assert c_p2.job is not None
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "bench_cancel.py"], quiesce="strict", est_sec=120.0
            ),
            job_id="bench-cancel",
            now=t0 + 802.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "cpu_after_cancel.py"], est_sec=20.0),
            job_id="cpu-after-cancel",
            now=t0 + 803.0,
        )
        drain_2 = store.claim_next_job("m4-pro", now=t0 + 805.0, telemetry=busy_tel)
        assert drain_2.needs_strict_drain and drain_2.reserved_job_id == "bench-cancel"
        store.complete_job(
            "gpu-prior-2",
            "m4-pro",
            c_p2.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=t0 + 806.0,
        )
        store.heartbeat_node("m4-pro", contended_idle_tel, now=t0 + 810.0)
        assert store.get_node("m4-pro").reserved_strict_job_id == "bench-cancel"

        store.cancel_job("bench-cancel", now=t0 + 815.0)
        assert store.get_node("m4-pro").reserved_strict_job_id is None
        assert store.get_node("m4-pro").reserved_strict_since is None
        c_cpu2 = store.claim_next_job("m4-pro", now=t0 + 816.0, telemetry=contended_idle_tel)
        assert c_cpu2.job is not None and c_cpu2.job.job_id == "cpu-after-cancel"
        store.complete_job(
            "cpu-after-cancel",
            "m4-pro",
            c_cpu2.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=t0 + 820.0,
        )

        # 5. Preserve automatic reservation release when external contention persists on next claim.
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "prior3.py"], est_sec=30.0),
            job_id="gpu-prior-3",
            now=t0 + 900.0,
        )
        c_p3 = store.claim_next_job("m4-pro", now=t0 + 901.0, telemetry=clear_tel)
        assert c_p3.job is not None
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH, ["python", "bench_autorelease.py"], quiesce="strict", est_sec=120.0
            ),
            job_id="bench-autorelease",
            now=t0 + 902.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "cpu_autorelease.py"], est_sec=20.0),
            job_id="cpu-autorelease",
            now=t0 + 903.0,
        )
        drain_3 = store.claim_next_job("m4-pro", now=t0 + 905.0, telemetry=busy_tel)
        assert drain_3.needs_strict_drain and drain_3.reserved_job_id == "bench-autorelease"
        store.complete_job(
            "gpu-prior-3",
            "m4-pro",
            c_p3.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=t0 + 906.0,
        )
        # Claim under persistent external contention automatically releases the idle reservation
        # and admits the eligible CPU job while leaving bench-autorelease queued (no silent downgrade).
        c_auto = store.claim_next_job("m4-pro", now=t0 + 910.0, telemetry=contended_idle_tel)
        assert c_auto.job is not None and c_auto.job.job_id == "cpu-autorelease"
        assert store.get_node("m4-pro").reserved_strict_job_id is None
        assert store.get_node("m4-pro").reserved_strict_since is None
        assert store.get_job("bench-autorelease").state == JobState.QUEUED
    finally:
        store.close()


def test_gpu_headroom_four_thread_external_agx_above_and_below_threshold_fs_l8gq(
    tmp_path: Path,
) -> None:
    """fs-l8gq note: 4-thread GPU headroom job shows unknown start when external AGX>=5% and returns to normal estimate once clear."""
    from fast_worker.cli import _format_status_text

    store = StateStore(tmp_path / "l8gq_headroom_gpu.sqlite3")
    try:
        t0 = 20000.0
        busy_gpu_tel = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=34.0,
            agx_util_pct=20.0,
            external_contenders=0,
            active_jobs=0,
            active_gpu_slots=0,
            idle_cpu_cores=12.0,
            sampled_at=t0,
        )
        store.register_node("m4-pro", _m4_pro_caps(), telemetry=busy_gpu_tel, now=t0)
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "vpack_trial.py"],
                cpu_cores=4,
                cpu_threads=4,
                est_sec=180.0,
            ),
            job_id="vpack-4t",
            now=t0,
        )

        # Above 5% threshold: admission blocked, ETA shows unknown start (not start~+0s).
        c_blocked = store.claim_next_job("m4-pro", now=t0 + 849.0, telemetry=busy_gpu_tel)
        assert c_blocked.job is None
        assert store.get_node("m4-pro").reserved_strict_job_id is None

        st_blocked = store.build_cluster_status(include_why=True, now=t0 + 849.0)
        eta_blocked = st_blocked.etas["vpack-4t"]
        assert eta_blocked["external_agx_util_pct"] == pytest.approx(20.0)
        assert eta_blocked["external_agx_threshold_pct"] == pytest.approx(5.0)
        txt_blocked = _format_status_text(st_blocked, include_why=True)
        assert "start~? (waiting for GPU<5%, now 20.0%) / run~3m" in txt_blocked
        assert "start~+0s" not in txt_blocked

        # Below 5% threshold: unknown start clears back to normal estimate and job admits cleanly.
        clear_gpu_tel = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=34.0,
            agx_util_pct=3.5,
            external_contenders=0,
            active_jobs=0,
            active_gpu_slots=0,
            idle_cpu_cores=12.0,
            sampled_at=t0 + 860.0,
        )
        store.heartbeat_node("m4-pro", clear_gpu_tel, now=t0 + 860.0)
        st_clear = store.build_cluster_status(include_why=True, now=t0 + 860.0)
        eta_clear = st_clear.etas["vpack-4t"]
        assert "external_agx_util_pct" not in eta_clear
        assert "external_wait" not in eta_clear
        assert eta_clear["start_eta_sec"] == pytest.approx(0.0)
        txt_clear = _format_status_text(st_clear, include_why=True)
        assert "start~+0s / done~+3m" in txt_clear

        c_ok = store.claim_next_job("m4-pro", now=t0 + 861.0, telemetry=clear_gpu_tel)
        assert c_ok.job is not None and c_ok.job.job_id == "vpack-4t"
    finally:
        store.close()


def test_fs_hadt_multislot_band0_capacity_drain_and_jump_accounting(tmp_path: Path) -> None:
    """fs-hadt: capacity-blocked CPU/mem waiters record jumps and enforce Band-0 capacity drain."""
    policy = BoPFAgedSJFPolicy()
    node = NodeRecord(
        node_id="probe-node",
        caps=NodeCapabilities(
            chip_family="M4 Pro",
            gpu_family="Apple9",
            cpu_cores=12,
            perf_cores=8,
            eff_cores=4,
            gpu_cores=20,
            mem_gb=24.0,
        ),
        config=NodeConfig(max_uma_fraction=0.78),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=18.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            swap_free_mib=4096.0,
        ),
    )
    queues = {
        "cpu": QueueConfig(
            name="cpu",
            max_concurrent=4,
            bopf_max_jumps=4,
            aging_half_life_sec=600.0,
            coexec_cpu_during_gpu_decode=2,
        ),
        "mem": QueueConfig(name="mem", max_concurrent=4, bopf_max_jumps=4, aging_half_life_sec=600.0),
        "gpu": QueueConfig(name="gpu", max_concurrent=1, bopf_max_jumps=4, aging_half_life_sec=600.0),
    }

    # 1. Band-0 starvation-promoted 8-core CPU job drains instead of starving 0/100 behind 1-core jobs.
    j_big = JobRecord(
        job_id="job-big-8c",
        spec=JobSpec(
            cmd=["true"],
            queue="cpu",
            workload_class=WorkloadClass.CPU_COMPUTE,
            est_sec=300.0,
            priority=0,
            max_jumps=4,
            max_wait_sec=1800.0,
            cpu_cores=8,
            mem_gb=2.0,
            quiesce=QuiesceMode.NONE,
        ),
        state=JobState.QUEUED,
        enqueued_at=0.0,
    )
    j_active_5c = JobRecord(
        job_id="job-active-5c",
        spec=JobSpec(
            cmd=["true"],
            queue="cpu",
            workload_class=WorkloadClass.CPU_COMPUTE,
            est_sec=60.0,
            cpu_cores=5,
            mem_gb=1.0,
            quiesce=QuiesceMode.NONE,
        ),
        state=JobState.RUNNING,
        enqueued_at=10.0,
    )
    now = 7200.0
    assert policy.score_job(j_big, queues["cpu"], now).starvation_promoted is True

    small_admitted = 0
    for step in range(100):
        t_step = now + step * 5.0
        j_small = JobRecord(
            job_id=f"job-small-{step:03d}",
            spec=JobSpec(
                cmd=["true"],
                queue="cpu",
                workload_class=WorkloadClass.CPU_COMPUTE,
                est_sec=10.0,
                priority=0,
                max_jumps=4,
                max_wait_sec=1800.0,
                cpu_cores=1,
                mem_gb=0.5,
                quiesce=QuiesceMode.NONE,
            ),
            state=JobState.QUEUED,
            enqueued_at=t_step - 0.1,
        )
        sel = policy.select_next_job(node, queues, [j_big, j_small], [j_active_5c], [j_active_5c], now=t_step)
        if sel.selected_job is not None:
            small_admitted += 1
        else:
            assert sel.reason.startswith("capacity_drain:cpu_cores_exhausted(")
            assert sel.needs_strict_drain is False
    assert small_admitted == 0

    # Once j_active_5c completes, j_big is immediately dispatched ahead of a newcomer.
    sel_drained = policy.select_next_job(node, queues, [j_big, j_small], [], [], now=now + 505.0)
    assert sel_drained.selected_job is not None
    assert sel_drained.selected_job.job_id == "job-big-8c"

    # 2. Band-0 MEM_HEAVY 16 GB job blocked by uma_budget_exceeded drains instead of being bypassed.
    j_mem_big = JobRecord(
        job_id="job-mem-16g",
        spec=JobSpec(
            cmd=["true"],
            queue="mem",
            workload_class=WorkloadClass.MEM_HEAVY,
            est_sec=600.0,
            priority=0,
            max_jumps=4,
            max_wait_sec=1800.0,
            cpu_cores=2,
            mem_gb=16.0,
            min_free_mem_gb=2.0,
            quiesce=QuiesceMode.NONE,
        ),
        state=JobState.QUEUED,
        enqueued_at=0.0,
    )
    j_mem_act = JobRecord(
        job_id="job-mem-act-6g",
        spec=JobSpec(
            cmd=["true"],
            queue="mem",
            workload_class=WorkloadClass.MEM_HEAVY,
            est_sec=60.0,
            cpu_cores=2,
            mem_gb=6.0,
            min_free_mem_gb=2.0,
            quiesce=QuiesceMode.NONE,
        ),
        state=JobState.RUNNING,
        enqueued_at=10.0,
    )
    j_mem_small = JobRecord(
        job_id="job-mem-small-2g",
        spec=JobSpec(
            cmd=["true"],
            queue="mem",
            workload_class=WorkloadClass.MEM_HEAVY,
            est_sec=10.0,
            priority=0,
            max_jumps=4,
            max_wait_sec=1800.0,
            cpu_cores=1,
            mem_gb=2.0,
            min_free_mem_gb=2.0,
            quiesce=QuiesceMode.NONE,
        ),
        state=JobState.QUEUED,
        enqueued_at=now - 0.1,
    )
    # While unpromoted (now=100s), j_mem_small backfills AND records a jump against j_mem_big.
    mem_sel_unprom = policy.select_next_job(
        node, queues, [j_mem_big, j_mem_small], [j_mem_act], [j_mem_act], now=100.0
    )
    assert mem_sel_unprom.selected_job is not None
    assert mem_sel_unprom.selected_job.job_id == "job-mem-small-2g"
    assert mem_sel_unprom.jumped_job_ids == ["job-mem-16g"]

    # Once starvation-promoted (now=7200s), j_mem_big enforces capacity drain.
    mem_sel_prom = policy.select_next_job(
        node, queues, [j_mem_big, j_mem_small], [j_mem_act], [j_mem_act], now=now
    )
    assert mem_sel_prom.selected_job is None
    assert mem_sel_prom.reason.startswith("capacity_drain:uma_budget_exceeded(")

    # 3. Urgent (priority=-1) newcomer still bypasses Band-0 (priority=0) waiter and records a jump.
    j_urgent = JobRecord(
        job_id="job-urgent-1c",
        spec=JobSpec(
            cmd=["true"],
            queue="cpu",
            workload_class=WorkloadClass.CPU_COMPUTE,
            est_sec=10.0,
            priority=-1,
            cpu_cores=1,
            mem_gb=0.5,
            quiesce=QuiesceMode.NONE,
        ),
        state=JobState.QUEUED,
        enqueued_at=now - 1.0,
    )
    sel_urgent = policy.select_next_job(
        node, queues, [j_big, j_urgent], [j_active_5c], [j_active_5c], now=now
    )
    assert sel_urgent.selected_job is not None
    assert sel_urgent.selected_job.job_id == "job-urgent-1c"
    assert sel_urgent.jumped_job_ids == ["job-big-8c"]

    # 4. Cross-queue non-conflicting GPU job is NOT stalled by CPU drain when it coexists with j_big,
    #    while an impossible 16-core job on a 12-core node never blocks newcomers or accrues jumps.
    j_gpu = JobRecord(
        job_id="job-gpu-1c",
        spec=JobSpec(
            cmd=["true"],
            queue="gpu",
            workload_class=WorkloadClass.GPU_DECODE,
            est_sec=30.0,
            cpu_cores=1,
            mem_gb=4.0,
            quiesce=QuiesceMode.NONE,
        ),
        state=JobState.QUEUED,
        enqueued_at=now - 1.0,
    )
    sel_xqueue = policy.select_next_job(
        node, queues, [j_big, j_small, j_gpu], [j_active_5c], [j_active_5c], now=now
    )
    assert sel_xqueue.selected_job is not None
    assert sel_xqueue.selected_job.job_id == "job-gpu-1c"
    assert sel_xqueue.jumped_job_ids == []

    # When coexec_cpu_during_gpu_decode==0, PhaseGate means j_gpu WOULD block j_big -> blocked!
    queues_no_coexec = {
        **queues,
        "cpu": QueueConfig(
            name="cpu",
            max_concurrent=4,
            bopf_max_jumps=4,
            aging_half_life_sec=600.0,
            coexec_cpu_during_gpu_decode=0,
        ),
    }
    sel_xqueue_blocked = policy.select_next_job(
        node, queues_no_coexec, [j_big, j_small, j_gpu], [j_active_5c], [j_active_5c], now=now
    )
    assert sel_xqueue_blocked.selected_job is None
    assert sel_xqueue_blocked.reason.startswith("capacity_drain:cpu_cores_exhausted(")

    j_impossible = JobRecord(
        job_id="job-impossible-16c",
        spec=JobSpec(
            cmd=["true"],
            queue="cpu",
            workload_class=WorkloadClass.CPU_COMPUTE,
            est_sec=300.0,
            max_wait_sec=1800.0,
            cpu_cores=16,
            mem_gb=2.0,
            quiesce=QuiesceMode.NONE,
        ),
        state=JobState.QUEUED,
        enqueued_at=0.0,
    )
    sel_imp = policy.select_next_job(
        node, queues, [j_impossible, j_small], [j_active_5c], [j_active_5c], now=now
    )
    assert sel_imp.selected_job is not None
    assert sel_imp.selected_job.job_id == j_small.job_id
    assert sel_imp.jumped_job_ids == []

    # 5. End-to-end StateStore BoPF cycle: unpromoted 8-core job accumulates jumps until max_jumps=3
    #    promotes it to Band 0, then drains active jobs and runs immediately.
    store = StateStore(tmp_path / "hadt_bopf.db")
    try:
        store.register_node(
            "m4-12c",
            node.caps,
            config=node.config,
            telemetry=node.telemetry,
            now=0.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["true"],
                cpu_cores=5,
                mem_gb=1.0,
                est_sec=60.0,
            ),
            job_id="active-5c",
            now=1.0,
        )
        c_act = store.claim_next_job("m4-12c", now=2.0)
        assert c_act.job is not None and c_act.job.job_id == "active-5c"

        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["true"],
                cpu_cores=8,
                mem_gb=2.0,
                est_sec=300.0,
                max_jumps=3,
                max_wait_sec=7200.0,
            ),
            job_id="wide-8c",
            now=10.0,
        )

        # First 3 small newcomers backfill and increment wide-8c.jumps_suffered: 1, 2, 3.
        for i in range(3):
            jid = f"small-{i}"
            store.submit_job(
                JobSpec.from_profile(Profile.CPU, ["true"], cpu_cores=1, mem_gb=0.5, est_sec=10.0),
                job_id=jid,
                now=20.0 + i,
            )
            cl = store.claim_next_job("m4-12c", now=25.0 + i)
            assert cl.job is not None and cl.job.job_id == jid
            assert store.get_job("wide-8c").jumps_suffered == i + 1
            store.complete_job(jid, "m4-12c", cl.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0, now=26.0 + i)

        # 4th small newcomer is held back because wide-8c is now Band-0 promoted (jumps=3/3)!
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["true"], cpu_cores=1, mem_gb=0.5, est_sec=10.0),
            job_id="small-blocked",
            now=40.0,
        )
        cl_drain = store.claim_next_job("m4-12c", now=41.0)
        assert cl_drain.job is None
        assert cl_drain.reason.startswith("capacity_drain:cpu_cores_exhausted(")

        # Once active-5c finishes, wide-8c claims immediately ahead of small-blocked.
        store.complete_job(
            "active-5c",
            "m4-12c",
            c_act.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=42.0,
        )
        cl_wide = store.claim_next_job("m4-12c", now=43.0)
        assert cl_wide.job is not None and cl_wide.job.job_id == "wide-8c"
    finally:
        store.close()


def test_cltm_only_decoupled_for_non_strict_cpu_and_mem_heavy(tmp_path: Path) -> None:
    """GPU-only CLTM clamping must not block non-strict, non-HEADROOM CPU/mem_heavy jobs
    when overall thermal_state, VM pressure, UMA headroom, and swap are healthy."""
    policy = BoPFAgedSJFPolicy()
    q_cpu_default = QueueConfig(name="cpu", max_concurrent=4, coexec_cpu_during_gpu_decode=0)
    q_cpu_coexec = QueueConfig(name="cpu-coexec", max_concurrent=4, coexec_cpu_during_gpu_decode=1)
    q_mem_default = QueueConfig(name="mem", max_concurrent=3, coexec_cpu_during_gpu_decode=0)
    q_mem_coexec = QueueConfig(name="mem-coexec", max_concurrent=3, coexec_cpu_during_gpu_decode=1)
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_ane = QueueConfig(name="ane", max_concurrent=1)

    cpu_job = JobRecord(
        job_id="cpu-1",
        spec=JobSpec.from_profile(Profile.CPU, ["lake", "build"], cpu_cores=2, mem_gb=2.0),
    )
    cpu_io_job = JobRecord(
        job_id="cpu-io-1",
        spec=JobSpec.from_profile(
            Profile.CPU,
            ["python", "etl.py"],
            workload_class=WorkloadClass.CPU_IO,
            cpu_cores=1,
            mem_gb=2.0,
        ),
    )
    mem_job = JobRecord(
        job_id="mem-1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build", "W3"], cpu_cores=2, mem_gb=6.0),
    )
    cpu_headroom = JobRecord(
        job_id="cpu-headroom",
        spec=JobSpec.from_profile(
            Profile.CPU, ["pytest", "bench.py"], quiesce=QuiesceMode.HEADROOM, cpu_cores=2, mem_gb=2.0
        ),
    )
    mem_headroom = JobRecord(
        job_id="mem-headroom",
        spec=JobSpec.from_profile(
            Profile.MEM_HEAVY, ["python", "bench.py"], quiesce=QuiesceMode.HEADROOM, cpu_cores=2, mem_gb=6.0
        ),
    )
    cpu_strict = JobRecord(
        job_id="cpu-strict",
        spec=JobSpec.from_profile(
            Profile.CPU, ["python", "strict.py"], quiesce=QuiesceMode.STRICT, cpu_cores=2, mem_gb=2.0
        ),
    )
    gpu_job = JobRecord(
        job_id="gpu-1",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "decode.py"], mem_gb=6.0),
    )
    ane_job = JobRecord(
        job_id="ane-1",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "ane.py"], mem_gb=1.0),
    )
    active_gpu_decode = JobRecord(
        job_id="gpu-running",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "probe.py"], mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_gpu_prefill = JobRecord(
        job_id="gpu-prefill",
        spec=JobSpec.from_profile(
            Profile.GPU,
            ["python", "prefill.py"],
            workload_class=WorkloadClass.GPU_PREFILL,
            mem_gb=6.0,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )

    cltm_only_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=24.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="fair",
            gpu_cltm_frac=1.0,
            idle_cpu_cores=10.0,
        ),
    )

    # 1. Idle node under pure GPU CLTM clamp admits non-strict/non-HEADROOM CPU & mem_heavy.
    assert policy.can_node_admit(cltm_only_node, q_cpu_default, cpu_job, []).admitted is True
    assert policy.can_node_admit(cltm_only_node, q_cpu_default, cpu_io_job, []).admitted is True
    assert policy.can_node_admit(cltm_only_node, q_mem_default, mem_job, []).admitted is True

    # 2. During active gpu_prefill (pre=2), CPU is admitted under GPU-only CLTM clamp.
    assert policy.can_node_admit(
        cltm_only_node, q_cpu_default, cpu_job, [active_gpu_prefill]
    ).admitted is True

    # 3. During active gpu_decode: default dec=0 hits PhaseGate (not misleading cltm_clamped),
    #    while opt-in dec=1 queues admit CPU & mem_heavy when UMA/cores allow.
    dec_cpu_pg = policy.can_node_admit(cltm_only_node, q_cpu_default, cpu_job, [active_gpu_decode])
    assert dec_cpu_pg.admitted is False
    assert dec_cpu_pg.reason == "phasegate_cpu_during_gpu_decode(0/0)"
    dec_mem_pg = policy.can_node_admit(cltm_only_node, q_mem_default, mem_job, [active_gpu_decode])
    assert dec_mem_pg.admitted is False
    assert dec_mem_pg.reason == "phasegate_mem_heavy_during_gpu_decode(0/0)"
    assert policy.can_node_admit(
        cltm_only_node, q_cpu_coexec, cpu_job, [active_gpu_decode]
    ).admitted is True
    assert policy.can_node_admit(
        cltm_only_node, q_mem_coexec, mem_job, [active_gpu_decode]
    ).admitted is True

    # 4. Untimed GPU (soft) and ANE (none) also bypass GPU-only CLTM clamp at nominal/fair
    #    thermals, while ALL timed modes (HEADROOM, PAIRED, STRICT) remain hard-blocked!
    assert policy.can_node_admit(cltm_only_node, q_gpu, gpu_job, []).admitted is True
    assert policy.can_node_admit(cltm_only_node, q_ane, ane_job, []).admitted is True
    gpu_paired = JobRecord(
        job_id="gpu-paired",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "abba.py"], quiesce="paired", mem_gb=6.0),
    )
    gpu_headroom = JobRecord(
        job_id="gpu-headroom",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], quiesce="headroom", mem_gb=6.0),
    )
    for q_cfg, j_rec in (
        (q_gpu, gpu_headroom),
        (q_gpu, gpu_paired),
        (q_cpu_default, cpu_headroom),
        (q_mem_default, mem_headroom),
        (q_cpu_default, cpu_strict),
    ):
        dec = policy.can_node_admit(cltm_only_node, q_cfg, j_rec, [])
        assert dec.admitted is False
        assert dec.reason == "pressured_backpressure:cltm_clamped(1.00>0.15)"

    # 5. Any non-CLTM pressure alongside CLTM clamp MUST still block CPU & mem_heavy.
    blocking_cases = [
        ({"thermal_state": "serious"}, "pressured_backpressure:thermal_backpressure(serious)"),
        ({"thermal_state": "critical"}, "critical_pressure:thermal_critical"),
        ({"vm_pressure": "warn"}, "pressured_backpressure:vm_pressure_warn"),
        ({"vm_pressure": "critical"}, "critical_pressure:vm_pressure_critical"),
        ({"free_uma_gb": 5.0}, "pressured_backpressure:uma_over_cap(0.90>0.78)"),
        (
            {"swap_total_mib": 4096.0, "swap_free_mib": 256.0},
            "pressured_backpressure:low_free_swap(256.0<1024.0)",
        ),
        ({"swap_delta_10s_mib": 128.0}, "pressured_backpressure:swap_delta(128.0>64.0)"),
        ({"gpu_cltm_frac": 0.0}, "pressured_backpressure:burden_pressured"),
    ]
    for tel_overrides, expected_reason in blocking_cases:
        tel_kwargs: dict[str, Any] = {
            "burden_state": BurdenState.PRESSURED,
            "free_uma_gb": 24.0,
            "swap_total_mib": 4096.0,
            "swap_free_mib": 3072.0,
            "swap_delta_10s_mib": 0.0,
            "vm_pressure": "normal",
            "thermal_state": "fair",
            "gpu_cltm_frac": 1.0,
        }
        tel_kwargs.update(tel_overrides)
        bad_node = NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            telemetry=NodeTelemetry(**tel_kwargs),
        )
        for q_cfg, j_rec in ((q_cpu_coexec, cpu_job), (q_mem_coexec, mem_job)):
            dec_idle = policy.can_node_admit(bad_node, q_cfg, j_rec, [])
            assert dec_idle.admitted is False
            assert dec_idle.reason == expected_reason
            # Even with an active managed job, uma_over_cap/non-CLTM pressure MUST block.
            dec_active = policy.can_node_admit(bad_node, q_cfg, j_rec, [active_gpu_decode])
            assert dec_active.admitted is False
            assert dec_active.reason == expected_reason

    # 6. End-to-end StateStore:
    #    (a) Post-GPU CLTM cooldown claims untimed CPU/mem_heavy/soft-GPU while timed HEADROOM waits.
    #    (b) Active strict-bench reservation blocks CPU/mem_heavy with node_reserved_strict.
    #    (c) Starvation-promoted strict bench settling on CLTM blocks equal-priority CPU leapfrog.
    store = StateStore(tmp_path / "cltm_cpu_policy.db")
    try:
        cltm_tel = NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=24.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="fair",
            gpu_cltm_frac=1.0,
            idle_cpu_cores=10.0,
        )
        store.register_node("m4-pro", _m4_pro_caps(), telemetry=cltm_tel, now=10.0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "timed_bench.py"], est_sec=60.0),
            job_id="bench-headroom-wait",
            now=11.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["lake", "build"], est_sec=120.0),
            job_id="cpu-run",
            now=12.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build", "W3"], est_sec=180.0),
            job_id="mem-run",
            now=13.0,
        )

        # (a) CPU and mem_heavy claim immediately during CLTM cooldown; timed HEADROOM bench waits.
        c1 = store.claim_next_job("m4-pro", telemetry=cltm_tel, now=15.0)
        assert c1.job is not None and c1.job.job_id == "cpu-run"
        c2 = store.claim_next_job("m4-pro", telemetry=cltm_tel, now=16.0)
        assert c2.job is not None and c2.job.job_id == "mem-run"
        c3 = store.claim_next_job("m4-pro", telemetry=cltm_tel, now=17.0)
        assert c3.job is None
        assert store.get_job("bench-headroom-wait").state == JobState.QUEUED

        # Complete CPU & mem jobs so node is idle again.
        store.complete_job("cpu-run", "m4-pro", c1.job.fencing_token, JobState.SUCCEEDED, 0, now=20.0)
        store.complete_job("mem-run", "m4-pro", c2.job.fencing_token, JobState.SUCCEEDED, 0, now=21.0)
        store.cancel_job("bench-headroom-wait", now=21.5)

        # (c) Starvation-promoted strict bench waiting on CLTM settle pauses equal-priority CPU.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "strict_bench.py"],
                quiesce="strict",
                est_sec=120.0,
                max_wait_sec=10.0,
            ),
            job_id="bench-promoted",
            now=22.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["lake", "build", "later"], est_sec=60.0),
            job_id="cpu-after-bench",
            now=40.0,
        )
        c_settle = store.claim_next_job("m4-pro", telemetry=cltm_tel, now=41.0)
        assert c_settle.job is None
        assert c_settle.reason.startswith("strict_settling:pressured_backpressure:cltm_clamped(")
        assert store.get_job("cpu-after-bench").state == JobState.QUEUED

        # (b) Explicit strict reservation blocks CPU with node_reserved_strict.
        node_res = NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            telemetry=cltm_tel,
            reserved_strict_job_id="bench-promoted",
        )
        dec_res = policy.can_node_admit(node_res, q_cpu_default, cpu_job, [])
        assert dec_res.admitted is False
        assert dec_res.reason == "node_reserved_strict"
    finally:
        store.close()


def test_phasegate_protects_headroom_gpu_bench_and_enforces_mem_heavy_coexec_cap() -> None:
    """Timed HEADROOM GPU benchmarks block new CPU/mem_heavy co-execution even when dec>0,
    while untimed GPU jobs enforce the exact numeric coexec_cpu_during_gpu_decode cap on mem_heavy."""
    policy = BoPFAgedSJFPolicy()
    node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=34.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            thermal_state="nominal",
            vm_pressure="normal",
        ),
    )
    q_cpu_coexec = QueueConfig(name="cpu", max_concurrent=4, coexec_cpu_during_gpu_decode=2)
    q_mem_coexec = QueueConfig(name="mem", max_concurrent=3, coexec_cpu_during_gpu_decode=1)

    active_headroom_bench = JobRecord(
        job_id="bench-headroom",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], mem_gb=8.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    assert active_headroom_bench.quiesce == QuiesceMode.HEADROOM
    assert active_headroom_bench.workload_class == WorkloadClass.GPU_DECODE

    active_untimed_gpu = JobRecord(
        job_id="gpu-soft",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "validate.py"], mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    active_mem_1 = JobRecord(
        job_id="mem-running-1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build", "A"], mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    incoming_cpu = JobRecord(
        job_id="cpu-in",
        spec=JobSpec.from_profile(Profile.CPU, ["lake", "build", "B"], mem_gb=2.0),
    )
    incoming_mem = JobRecord(
        job_id="mem-in",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build", "C"], mem_gb=6.0),
    )

    # 1. Timed HEADROOM GPU benchmark blocks CPU and mem_heavy even with coexec dec>0.
    dec_cpu_hr = policy.can_node_admit(node, q_cpu_coexec, incoming_cpu, [active_headroom_bench])
    assert dec_cpu_hr.admitted is False
    assert dec_cpu_hr.reason == "phasegate_cpu_during_headroom_bench"
    dec_mem_hr = policy.can_node_admit(node, q_mem_coexec, incoming_mem, [active_headroom_bench])
    assert dec_mem_hr.admitted is False
    assert dec_mem_hr.reason == "phasegate_mem_heavy_during_headroom_bench"

    # 2. Untimed GPU validation admits 1st mem_heavy (0 < 1), blocks 2nd (1 >= 1) even though max_concurrent=3.
    dec_mem_1 = policy.can_node_admit(node, q_mem_coexec, incoming_mem, [active_untimed_gpu])
    assert dec_mem_1.admitted is True
    dec_mem_2 = policy.can_node_admit(
        node, q_mem_coexec, incoming_mem, [active_untimed_gpu, active_mem_1]
    )
    assert dec_mem_2.admitted is False
    assert dec_mem_2.reason == "phasegate_mem_heavy_during_gpu_decode(1/1)"

    # 3. Once untimed GPU finishes, mem_heavy can use full max_concurrent=3.
    dec_mem_idle = policy.can_node_admit(node, q_mem_coexec, incoming_mem, [active_mem_1])
    assert dec_mem_idle.admitted is True


def test_paired_abba_quiesce_adaptive_cpu_throttle_and_timing_assessment(
    tmp_path: Path,
) -> None:
    """Graduated pre-launch assessment:
    1. QuiesceMode.PAIRED (and 'abba' alias) tolerates steady desktop background load while
       gating on cool CLTM, idle AGX (<5%), zero swap growth, CPU headroom, and idle managed slots.
    2. Adaptive soft CPU throttling never starves the 1st CPU job, throttles extra CPU jobs
       under external saturation, and allows urgent priority<0 overrides.
    3. assess_launch_and_timing() grades receipts cleanly across untimed/headroom/paired/strict."""
    from fast_worker.models import assess_launch_and_timing, compute_valid_row61

    # 1. 'abba' alias normalizes to QuiesceMode.PAIRED across JobSpec, QueueConfig, and tune_job.
    abba_spec = JobSpec.from_profile(
        Profile.BENCH, ["python", "abba.py"], quiesce="abba", cpu_threads=4
    )
    abba_spec.validate()
    assert abba_spec.quiesce == QuiesceMode.PAIRED
    assert abba_spec.cpu_cores == 4
    q_abba = QueueConfig(name="abba-q", default_quiesce="abba")
    q_abba.validate()
    assert q_abba.default_quiesce == QuiesceMode.PAIRED

    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4, coexec_cpu_during_gpu_decode=2)

    paired_gpu = JobRecord(
        job_id="paired-1",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "abba.py"], quiesce="paired", cpu_cores=2, mem_gb=6.0),
    )
    active_cpu_1 = JobRecord(
        job_id="cpu-active-1",
        spec=JobSpec.from_profile(Profile.CPU, ["lake", "build"], cpu_cores=2, mem_gb=2.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=9.0,
    )
    incoming_cpu = JobRecord(
        job_id="cpu-in",
        spec=JobSpec.from_profile(Profile.CPU, ["lake", "build", "2"], cpu_cores=2, mem_gb=2.0),
    )
    urgent_cpu = JobRecord(
        job_id="cpu-urg",
        spec=JobSpec.from_profile(Profile.CPU, ["lake", "build", "u"], priority=-5, cpu_cores=2, mem_gb=2.0),
    )

    # Steady external desktop background load (1 contender, 10 idle cores, AGX 0%, swap 0, CLTM 0)
    # admits PAIRED (unlike STRICT), while active managed jobs or active PAIRED block overlap!
    steady_desktop = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            agx_util_pct=0.0,
            external_contenders=1,
            idle_cpu_cores=10.0,
            swap_delta_10s_mib=0.0,
            gpu_cltm_frac=0.0,
            thermal_state="nominal",
            vm_pressure="normal",
            sampled_at=10.0,
        ),
    )
    assert policy.can_node_admit(steady_desktop, q_gpu, paired_gpu, []).admitted is True

    # Active managed CPU job blocks incoming PAIRED (no managed start/stop mid-ABBA).
    dec_managed = policy.can_node_admit(steady_desktop, q_gpu, paired_gpu, [active_cpu_1])
    assert dec_managed.admitted is False
    assert dec_managed.reason == "paired_active_managed_jobs"

    # Active PAIRED bench blocks any incoming managed CPU job.
    active_paired = JobRecord(
        job_id="paired-run",
        spec=paired_gpu.spec,
        state=JobState.RUNNING,
        node_id="m4-pro",
    )
    dec_over_paired = policy.can_node_admit(steady_desktop, q_cpu, incoming_cpu, [active_paired])
    assert dec_over_paired.admitted is False
    assert dec_over_paired.reason == "active_paired_bench"

    # Positive swap_delta or external AGX >= 5% blocks PAIRED.
    swap_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=32.0,
            idle_cpu_cores=10.0,
            swap_delta_10s_mib=4.0,
            sampled_at=10.0,
        ),
    )
    dec_swap = policy.can_node_admit(swap_node, q_gpu, paired_gpu, [])
    assert dec_swap.admitted is False
    assert dec_swap.reason == "paired_swap_delta(4.0MiB)"

    agx_busy_node = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=32.0,
            agx_util_pct=12.0,
            idle_cpu_cores=10.0,
            sampled_at=10.0,
        ),
    )
    paired_cpu = JobRecord(
        job_id="paired-cpu",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "abba_cpu.py"], quiesce="paired", cpu_cores=2),
    )
    dec_agx = policy.can_node_admit(agx_busy_node, q_cpu, paired_cpu, [])
    assert dec_agx.admitted is False
    assert dec_agx.reason == "external_agx_busy(12.0%>=5.0%)"

    # 2. Adaptive soft CPU throttling under heavy external load:
    #    - 0 active CPU jobs -> 1st untimed CPU job STILL admitted even with 0.5 idle cores (no deadlock).
    #    - 1 active CPU job + 0.8 idle cores -> 2nd prio=0 CPU job throttled; prio=-5 urgent allowed.
    #    - Once idle cores recover to 4.0 -> 2nd CPU job admitted.
    saturated_cpu = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=30.0,
            external_contenders=2,
            active_cpu_cores=2,
            idle_cpu_cores=0.8,
            sampled_at=10.0,
        ),
    )
    assert policy.can_node_admit(saturated_cpu, q_cpu, incoming_cpu, []).admitted is True
    dec_thr = policy.can_node_admit(saturated_cpu, q_cpu, incoming_cpu, [active_cpu_1])
    assert dec_thr.admitted is False
    assert dec_thr.reason.startswith("cpu_external_load_throttle(")
    assert policy.can_node_admit(saturated_cpu, q_cpu, urgent_cpu, [active_cpu_1]).admitted is True

    recovered_cpu = NodeRecord(
        node_id="m4-pro",
        caps=_m4_pro_caps(),
        telemetry=NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=30.0,
            active_cpu_cores=2,
            idle_cpu_cores=6.0,
            sampled_at=10.0,
        ),
    )
    assert policy.can_node_admit(recovered_cpu, q_cpu, incoming_cpu, [active_cpu_1]).admitted is True

    # 3. tune_job downgrades exclusive_bench -> gpu_decode when tuned to --quiesce paired/abba.
    store = StateStore(tmp_path / "paired_tune.db")
    try:
        store.register_node("m4-pro", _m4_pro_caps(), telemetry=steady_desktop.telemetry, now=10.0)
        store.submit_job(
            JobSpec.from_profile(Profile.BENCH, ["python", "abba.py"], quiesce="strict"),
            job_id="bench-abba",
            now=10.0,
        )
        tuned = store.tune_job("bench-abba", {"quiesce": "abba"}, now=11.0)
        assert tuned.quiesce == QuiesceMode.PAIRED
        assert tuned.workload_class == WorkloadClass.GPU_DECODE
        claimed = store.claim_next_job("m4-pro", now=12.0, telemetry=steady_desktop.telemetry)
        assert claimed.job is not None and claimed.job.job_id == "bench-abba"
    finally:
        store.close()

    # 4. assess_launch_and_timing grades clean, steady paired mild_noise, throttled, and contended.
    clean_rec = JobReceipt(
        job_id="r-clean",
        state="succeeded",
        exit_code=0,
        quiesce_mode="strict",
        swap_delta_mib=0.0,
        gpu_cltm_frac=0.0,
        thermal_state_start="nominal",
        thermal_state_end="nominal",
        agx_util_start_pct=0.5,
        quiescence_contenders_start=0,
    )
    a_clean = assess_launch_and_timing(clean_rec)
    assert a_clean["timing_grade"] == "clean"
    assert a_clean["paired_valid"] is True
    assert a_clean["suitable_for"]["strict_row61"] is True

    # Paired ABBA with 1 steady background contender from start through end -> mild_noise, paired_valid=True!
    paired_steady_rec = JobReceipt(
        job_id="r-paired-ok",
        state="succeeded",
        exit_code=0,
        quiesce_mode="paired",
        swap_delta_mib=0.0,
        gpu_cltm_frac=0.05,
        thermal_state_start="nominal",
        thermal_state_end="fair",
        agx_util_start_pct=0.0,
        quiescence_contenders_start=1,
        extra={
            "pre_cltm_frac": 0.0,
            "post_cltm_frac": 0.05,
            "max_during_contender_count": 1,
            "during_total_ticks": 10,
            "during_contended_ticks": 10,
            "during_max_consec_contended": 10,
        },
    )
    a_paired_ok = assess_launch_and_timing(paired_steady_rec)
    assert a_paired_ok["timing_grade"] == "mild_noise"
    assert a_paired_ok["paired_valid"] is True
    assert a_paired_ok["suitable_for"]["strict_row61"] is False
    assert compute_valid_row61(paired_steady_rec) is False

    # Paired ABBA with CLTM throttling drift (0.0 -> 0.60) -> throttled, paired_valid=False!
    paired_drift_rec = JobReceipt(
        job_id="r-paired-drift",
        state="succeeded",
        exit_code=0,
        quiesce_mode="paired",
        swap_delta_mib=0.0,
        gpu_cltm_frac=0.60,
        thermal_state_start="nominal",
        thermal_state_end="fair",
        agx_util_start_pct=0.0,
        quiescence_contenders_start=0,
        extra={"pre_cltm_frac": 0.0, "post_cltm_frac": 0.60},
    )
    a_drift = assess_launch_and_timing(paired_drift_rec)
    assert a_drift["timing_grade"] == "throttled"
    assert a_drift["paired_valid"] is False
    assert a_drift["cltm_drift"] == pytest.approx(0.60)

    # Paired ABBA with sudden mid-run contender surge (+3 new contenders) -> contended, paired_valid=False!
    paired_surge_rec = JobReceipt(
        job_id="r-paired-surge",
        state="succeeded",
        exit_code=0,
        quiesce_mode="paired",
        swap_delta_mib=0.0,
        gpu_cltm_frac=0.0,
        thermal_state_start="nominal",
        thermal_state_end="nominal",
        agx_util_start_pct=0.0,
        quiescence_contenders_start=1,
        extra={"max_during_contender_count": 4},
    )
    a_surge = assess_launch_and_timing(paired_surge_rec)
    assert a_surge["timing_grade"] == "contended"
    assert a_surge["paired_valid"] is False
    assert a_surge["contender_delta"] == 3


def test_capacity_drain_respects_paused_gpu_uma_and_queue_bopf_max_jumps() -> None:
    """Merge invariants (fs-hadt + gpu_pausable + fs-w8me):
    1. Paused GPU jobs do not trigger capacity_drain on their own, and their residual UMA
       remains reserved when checking whether a capacity-blocked waiter will fit after drain.
    2. Queue-wide bopf_max_jumps==0 enforces strict FIFO capacity drain; per-job max_jumps==0
       in an Aged-SJF queue does not.
    """
    policy = BoPFAgedSJFPolicy()
    node = NodeRecord(
        node_id="probe-merge",
        caps=NodeCapabilities(
            chip_family="M4 Pro",
            gpu_family="Apple9",
            cpu_cores=12,
            perf_cores=8,
            eff_cores=4,
            gpu_cores=20,
            mem_gb=24.0,
        ),
        config=NodeConfig(max_uma_fraction=0.78),  # 18.72 GiB budget
        telemetry=NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=10.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            swap_free_mib=4096.0,
        ),
    )
    queues = {
        "mem": QueueConfig(name="mem", max_concurrent=4, bopf_max_jumps=4, aging_half_life_sec=600.0),
        "cpu": QueueConfig(name="cpu", max_concurrent=4, bopf_max_jumps=4, aging_half_life_sec=600.0),
    }

    def _paused_gpu(uma_gb: float) -> JobRecord:
        return JobRecord(
            job_id="gpu-paused",
            spec=JobSpec.from_profile(
                Profile.GPU, ["true"], mem_gb=12.0, cpu_cores=2, gpu_pausable=True
            ),
            state=JobState.RUNNING,
            paused=True,
            paused_gpu_uma_mib=uma_gb * 1024.0,
            enqueued_at=0.0,
        )

    j_mem_big = JobRecord(
        job_id="mem-big-12g",
        spec=JobSpec.from_profile(
            Profile.MEM_HEAVY, ["true"], mem_gb=12.0, min_free_mem_gb=2.0, cpu_cores=2, max_wait_sec=60.0
        ),
        state=JobState.QUEUED,
        enqueued_at=0.0,
    )
    j_mem_small = JobRecord(
        job_id="mem-small-2g",
        spec=JobSpec.from_profile(
            Profile.MEM_HEAVY, ["true"], mem_gb=2.0, min_free_mem_gb=2.0, cpu_cores=1, est_sec=10.0
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    j_cpu_run = JobRecord(
        job_id="cpu-run-6g",
        spec=JobSpec.from_profile(Profile.CPU, ["true"], mem_gb=6.0, cpu_cores=2, est_sec=60.0),
        state=JobState.RUNNING,
        enqueued_at=5.0,
    )
    now = 3600.0

    # Only a paused GPU job (8 GiB residual): 8+12 > 18.72, nothing unpaused to drain -> run small!
    p_8g = _paused_gpu(8.0)
    sel_only_paused = policy.select_next_job(
        node, queues, [j_mem_big, j_mem_small], [p_8g], [p_8g], now=now
    )
    assert sel_only_paused.selected_job is not None
    assert sel_only_paused.selected_job.job_id == "mem-small-2g"

    # Paused GPU (8 GiB) + running CPU (6 GiB): even after CPU drains, 8+12 > 18.72 -> run small!
    sel_still_blocked = policy.select_next_job(
        node, queues, [j_mem_big, j_mem_small], [p_8g, j_cpu_run], [p_8g, j_cpu_run], now=now
    )
    assert sel_still_blocked.selected_job is not None
    assert sel_still_blocked.selected_job.job_id == "mem-small-2g"

    # Paused GPU (4 GiB) + running CPU (6 GiB): after CPU drains, 4+12 <= 18.72 -> drain for big!
    p_4g = _paused_gpu(4.0)
    sel_will_fit = policy.select_next_job(
        node, queues, [j_mem_big, j_mem_small], [p_4g, j_cpu_run], [p_4g, j_cpu_run], now=now
    )
    assert sel_will_fit.selected_job is None
    assert sel_will_fit.reason.startswith("capacity_drain:uma_budget_exceeded(")

    # Per-job max_jumps=0 in Aged-SJF queue (bopf_max_jumps=4) must NOT force capacity_drain,
    # even when cap_job outranks cand_job on aged_est; queue.bopf_max_jumps=0 MUST.
    j_active_5c = JobRecord(
        job_id="act-5c",
        spec=JobSpec.from_profile(Profile.CPU, ["true"], cpu_cores=5, mem_gb=1.0),
        state=JobState.RUNNING,
        enqueued_at=0.0,
    )
    j_wide_mj0 = JobRecord(
        job_id="wide-mj0",
        spec=JobSpec.from_profile(
            Profile.CPU, ["true"], cpu_cores=8, mem_gb=1.0, est_sec=60.0, max_jumps=0, max_wait_sec=0.0
        ),
        state=JobState.QUEUED,
        enqueued_at=10.0,
    )
    j_small_longer = JobRecord(
        job_id="small-longer",
        spec=JobSpec.from_profile(
            Profile.CPU, ["true"], cpu_cores=1, mem_gb=0.5, est_sec=120.0, max_wait_sec=0.0
        ),
        state=JobState.QUEUED,
        enqueued_at=20.0,
    )
    sel_aged = policy.select_next_job(
        node, queues, [j_wide_mj0, j_small_longer], [j_active_5c], [j_active_5c], now=25.0
    )
    assert sel_aged.selected_job is not None
    assert sel_aged.selected_job.job_id == "small-longer"

    q_fifo = {
        "cpu": QueueConfig(name="cpu", max_concurrent=4, bopf_max_jumps=0, aging_half_life_sec=600.0),
    }
    sel_fifo = policy.select_next_job(
        node, q_fifo, [j_wide_mj0, j_small_longer], [j_active_5c], [j_active_5c], now=25.0
    )
    assert sel_fifo.selected_job is None
    assert sel_fifo.reason.startswith("capacity_drain:cpu_cores_exhausted(")


def test_capacity_drain_merge_review_regressions() -> None:
    """Cover blind-review regressions:
    1. Cross-queue ANE candidate hits _cand_blocks_capacity_waiter with paused GPU UMA preserved.
    2. _cand_blocks_capacity_waiter does not double-subtract cand.cpu_cores on unstarted candidates.
    3. cpu_external_load_throttle enters capacity_blocked (jumps + Band-0 capacity_drain).
    4. _has_strictly_higher_priority_waiter preserves paused GPU UMA (no false strict veto).
    5. _make_idle_node_snapshot zeros managed GPU agx_util_pct unless externally contended/locked.
    """
    from dataclasses import replace

    policy = BoPFAgedSJFPolicy()
    caps = NodeCapabilities(
        chip_family="M4 Pro",
        gpu_family="Apple9",
        cpu_cores=12,
        perf_cores=8,
        eff_cores=4,
        gpu_cores=20,
        ane_cores=16,
        mem_gb=24.0,
        sme2_units=1,
    )
    queues = {
        "cpu": QueueConfig(
            name="cpu",
            max_concurrent=4,
            bopf_max_jumps=4,
            aging_half_life_sec=600.0,
            coexec_cpu_during_gpu_decode=2,
        ),
        "mem": QueueConfig(name="mem", max_concurrent=4, bopf_max_jumps=4, aging_half_life_sec=600.0),
        "ane": QueueConfig(name="ane", max_concurrent=2, bopf_max_jumps=4, aging_half_life_sec=600.0),
        "gpu": QueueConfig(name="gpu", max_concurrent=1, bopf_max_jumps=4, aging_half_life_sec=600.0),
    }

    def _paused_gpu(uma_gb: float) -> JobRecord:
        return JobRecord(
            job_id="gpu-paused",
            spec=JobSpec.from_profile(
                Profile.GPU, ["true"], mem_gb=12.0, cpu_cores=2, gpu_pausable=True
            ),
            state=JobState.RUNNING,
            paused=True,
            paused_gpu_uma_mib=uma_gb * 1024.0,
            enqueued_at=0.0,
        )

    # 1. Cross-queue ANE candidate (bypasses MEM/CPU/GPU fast path) sees paused GPU residual UMA.
    node_uma = NodeRecord(
        node_id="n-uma",
        caps=caps,
        config=NodeConfig(max_uma_fraction=0.78),  # 18.72 GiB
        telemetry=NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=12.0,
            idle_cpu_cores=10.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            swap_free_mib=4096.0,
            sampled_at=100.0,
        ),
    )
    p_4g = _paused_gpu(4.0)
    j_cpu_run = JobRecord(
        job_id="cpu-6g",
        spec=JobSpec.from_profile(Profile.CPU, ["true"], mem_gb=6.0, cpu_cores=2),
        state=JobState.RUNNING,
        started_at=90.0,
        enqueued_at=5.0,
    )
    j_mem_12g = JobRecord(
        job_id="mem-12g",
        spec=JobSpec.from_profile(
            Profile.MEM_HEAVY, ["true"], mem_gb=12.0, min_free_mem_gb=2.0, cpu_cores=2, max_wait_sec=60.0
        ),
        state=JobState.QUEUED,
        enqueued_at=0.0,
    )
    j_ane_3g = JobRecord(
        job_id="ane-3g",
        spec=JobSpec.from_profile(
            Profile.ANE, ["true"], workload_class=WorkloadClass.ANE_HEAVY, mem_gb=3.0, cpu_cores=1, est_sec=10.0
        ),
        state=JobState.QUEUED,
        enqueued_at=200.0,
    )
    j_ane_1g = JobRecord(
        job_id="ane-1g",
        spec=JobSpec.from_profile(
            Profile.ANE, ["true"], workload_class=WorkloadClass.ANE_LIGHT, mem_gb=1.0, cpu_cores=1, est_sec=10.0
        ),
        state=JobState.QUEUED,
        enqueued_at=200.0,
    )
    # 4 (paused) + 3 (ane) + 12 (mem) = 19 > 18.72 -> blocked!
    sel_ane_blk = policy.select_next_job(
        node_uma, queues, [j_mem_12g, j_ane_3g], [p_4g, j_cpu_run], [p_4g, j_cpu_run], now=3600.0
    )
    assert sel_ane_blk.selected_job is None
    assert sel_ane_blk.reason.startswith("capacity_drain:uma_budget_exceeded(")
    # 4 (paused) + 1 (ane) + 12 (mem) = 17 <= 18.72 -> admitted!
    sel_ane_ok = policy.select_next_job(
        node_uma, queues, [j_mem_12g, j_ane_1g], [p_4g, j_cpu_run], [p_4g, j_cpu_run], now=3600.0
    )
    assert sel_ane_ok.selected_job is not None and sel_ane_ok.selected_job.job_id == "ane-1g"

    # 2. _cand_blocks_capacity_waiter must not double-subtract cand.cpu_cores (started_at is None).
    idle_node_8 = NodeRecord(
        node_id="n-sme",
        caps=caps,
        telemetry=NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=18.0,
            idle_cpu_cores=8.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            swap_free_mib=4096.0,
            sampled_at=500.0,
        ),
    )
    j_sme_4c = JobRecord(
        job_id="sme-4c",
        spec=JobSpec.from_profile(
            Profile.CPU, ["true"], cpu_cores=4, mem_gb=1.0, require={"uses_sme2": True}
        ),
        state=JobState.QUEUED,
        enqueued_at=0.0,
    )
    j_plain_4c = JobRecord(
        job_id="plain-4c",
        spec=JobSpec.from_profile(Profile.CPU, ["true"], cpu_cores=4, mem_gb=1.0),
        state=JobState.QUEUED,
        enqueued_at=10.0,
    )
    assert (
        policy._cand_blocks_capacity_waiter(
            idle_node_8, j_sme_4c, queues["cpu"], "sme2_units_exhausted(1/1)", j_plain_4c, 600.0
        )
        is False
    )

    idle_node_10 = replace(
        idle_node_8,
        telemetry=replace(idle_node_8.telemetry, idle_cpu_cores=10.0),
    )
    j_hr_8c = JobRecord(
        job_id="hr-8c",
        spec=JobSpec.from_profile(
            Profile.CPU, ["true"], cpu_cores=8, mem_gb=1.0, quiesce="headroom"
        ),
        state=JobState.QUEUED,
        enqueued_at=0.0,
    )
    j_ane_2c = JobRecord(
        job_id="ane-2c",
        spec=JobSpec.from_profile(
            Profile.ANE, ["true"], workload_class=WorkloadClass.ANE_LIGHT, cpu_cores=2, mem_gb=0.5
        ),
        state=JobState.QUEUED,
        enqueued_at=10.0,
    )
    assert (
        policy._cand_blocks_capacity_waiter(
            idle_node_10, j_hr_8c, queues["cpu"], "cpu_headroom(6.00<8)", j_ane_2c, 600.0
        )
        is False
    )

    # 3. cpu_external_load_throttle enters capacity_blocked (jumps + Band-0 capacity_drain).
    node_ext = NodeRecord(
        node_id="n-ext",
        caps=caps,
        telemetry=NodeTelemetry(
            burden_state=BurdenState.CONTENDED_EXTERNAL,
            free_uma_gb=18.0,
            active_cpu_cores=4,
            idle_cpu_cores=4.0,
            agx_util_pct=0.0,
            swap_delta_10s_mib=0.0,
            swap_free_mib=4096.0,
            sampled_at=100.0,
        ),
    )
    j_act_4c = JobRecord(
        job_id="act-4c",
        spec=JobSpec.from_profile(Profile.CPU, ["true"], cpu_cores=4, mem_gb=1.0),
        state=JobState.RUNNING,
        started_at=50.0,
        enqueued_at=0.0,
    )
    j_big_6c = JobRecord(
        job_id="big-6c",
        spec=JobSpec.from_profile(
            Profile.CPU, ["true"], cpu_cores=6, mem_gb=1.0, est_sec=300.0, max_wait_sec=1800.0
        ),
        state=JobState.QUEUED,
        enqueued_at=10.0,
    )
    j_small_2c = JobRecord(
        job_id="small-2c",
        spec=JobSpec.from_profile(Profile.CPU, ["true"], cpu_cores=2, mem_gb=1.0, est_sec=10.0),
        state=JobState.QUEUED,
        enqueued_at=90.0,
    )
    sel_ext_unprom = policy.select_next_job(
        node_ext, queues, [j_big_6c, j_small_2c], [j_act_4c], [j_act_4c], now=100.0
    )
    assert sel_ext_unprom.selected_job is not None and sel_ext_unprom.selected_job.job_id == "small-2c"
    assert sel_ext_unprom.jumped_job_ids == ["big-6c"]

    sel_ext_prom = policy.select_next_job(
        node_ext, queues, [j_big_6c, j_small_2c], [j_act_4c], [j_act_4c], now=3600.0
    )
    assert sel_ext_prom.selected_job is None
    assert sel_ext_prom.reason.startswith("capacity_drain:cpu_external_load_throttle(")

    # 4. _has_strictly_higher_priority_waiter preserves paused GPU UMA (no false strict veto).
    p_8g = _paused_gpu(8.0)
    j_cpu_2g = JobRecord(
        job_id="cpu-2g",
        spec=JobSpec.from_profile(Profile.CPU, ["true"], mem_gb=2.0, cpu_cores=1),
        state=JobState.RUNNING,
        started_at=90.0,
        enqueued_at=1.0,
    )
    j_urg_12g = JobRecord(
        job_id="urg-12g",
        spec=JobSpec.from_profile(
            Profile.MEM_HEAVY, ["true"], mem_gb=12.0, min_free_mem_gb=1.0, cpu_cores=2, priority=-1
        ),
        state=JobState.QUEUED,
        enqueued_at=10.0,
    )
    assert (
        policy._has_strictly_higher_priority_waiter(
            node_uma,
            queues,
            [j_urg_12g],
            [p_8g, j_cpu_2g],
            now=200.0,
            strict_job_id="strict-0",
            strict_effective_priority=0,
        )
        is False
    )

    # 5. _make_idle_node_snapshot zeros agx_util_pct when draining managed GPU without contention/flock.
    j_gpu_run = JobRecord(
        job_id="gpu-run",
        spec=JobSpec.from_profile(Profile.GPU, ["true"], mem_gb=6.0, cpu_cores=1),
        state=JobState.RUNNING,
        started_at=50.0,
        enqueued_at=0.0,
    )
    node_gpu_busy = replace(
        node_uma,
        telemetry=replace(
            node_uma.telemetry,
            burden_state=BurdenState.BUSY_MANAGED,
            agx_util_pct=85.0,
            external_flock_held=False,
        ),
    )
    assert policy._make_idle_node_snapshot(node_gpu_busy, [j_gpu_run]).telemetry.agx_util_pct == 0.0
    node_gpu_ext = replace(
        node_gpu_busy,
        telemetry=replace(node_gpu_busy.telemetry, burden_state=BurdenState.CONTENDED_EXTERNAL),
    )
    assert policy._make_idle_node_snapshot(node_gpu_ext, [j_gpu_run]).telemetry.agx_util_pct == 85.0


def test_cpu_headroom_external_agx_alignment_and_protections_fs_srvz(tmp_path: Path) -> None:
    """fs-srvz: align CPU headroom admission/ETA with headroom receipt AGX checks while
    preserving ordinary CPU headroom co-execution, untimed CPU freedom, and GPU/strict guards."""
    from fast_worker.cli import _build_job_spec, _format_status_text, build_parser
    from fast_worker.models import assess_launch_and_timing, compute_valid_row61

    policy = BoPFAgedSJFPolicy()
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    q_cpu_coexec = QueueConfig(name="cpu", max_concurrent=4, coexec_cpu_during_gpu_decode=2)
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)

    # CLI help renders cleanly (no unescaped '%' in argparse help) and documented CPU headroom
    # invocation builds a 4-thread cpu_compute HEADROOM spec.
    parser = build_parser()
    run_args = parser.parse_args(
        ["run", "--profile", "cpu", "--quiesce", "headroom", "--cpu-cores", "4", "--", "python", "bench.py"]
    )
    cli_spec = _build_job_spec(run_args, ["python", "bench.py"])
    assert cli_spec.workload_class == WorkloadClass.CPU_COMPUTE
    assert cli_spec.quiesce == QuiesceMode.HEADROOM
    assert cli_spec.cpu_cores == 4
    assert cli_spec.cpu_threads == 4
    run_subparser = None
    for action in parser._subparsers._actions:
        if getattr(action, "choices", None) and "run" in action.choices:
            run_subparser = action.choices["run"]
            break
    assert run_subparser is not None
    run_help = run_subparser.format_help()
    assert "--quiesce" in run_help
    assert "< 5%" in run_help

    cpu_hr_4t = JobRecord(
        job_id="cpu-hr-4t",
        spec=JobSpec.from_profile(
            Profile.CPU, ["python", "retrieval_bench.py"], quiesce="headroom", cpu_cores=4, est_sec=120.0
        ),
    )
    cpu_untimed_1c = JobRecord(
        job_id="cpu-1c",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "task.py"], cpu_cores=1, mem_gb=1.0),
    )
    gpu_bench_4t = JobRecord(
        job_id="gpu-bench-4t",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "gpu_bench.py"], cpu_cores=4, mem_gb=5.5),
    )
    gpu_strict_4t = JobRecord(
        job_id="gpu-strict-4t",
        spec=JobSpec.from_profile(
            Profile.BENCH, ["python", "strict_bench.py"], quiesce="strict", cpu_cores=4, mem_gb=5.5
        ),
    )
    cpu_strict_4t = JobRecord(
        job_id="cpu-strict-4t",
        spec=JobSpec.from_profile(
            Profile.CPU, ["python", "strict_cpu.py"], quiesce="strict", cpu_cores=4, mem_gb=2.0
        ),
    )

    def _node(
        *,
        agx_util_pct: float,
        idle_cpu_cores: float = 10.0,
        external_contenders: int = 0,
        active_cpu_cores: int = 0,
        burden_state: BurdenState = BurdenState.IDLE,
        external_flock_held: bool = False,
        swap_delta_10s_mib: float = 0.0,
    ) -> NodeRecord:
        return NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),
            telemetry=NodeTelemetry(
                burden_state=burden_state,
                free_uma_gb=34.0,
                agx_util_pct=agx_util_pct,
                external_contenders=external_contenders,
                active_cpu_cores=active_cpu_cores,
                active_gpu_slots=0,
                idle_cpu_cores=idle_cpu_cores,
                swap_delta_10s_mib=swap_delta_10s_mib,
                external_flock_held=external_flock_held,
                thermal_state="nominal",
                vm_pressure="normal",
                gpu_cltm_frac=0.0,
                sampled_at=100.0,
            ),
        )

    # 1. Threshold boundaries (4.9%, 5.0%, 18.0%) with sufficient idle cores.
    dec_49 = policy.can_node_admit(_node(agx_util_pct=4.9), q_cpu, cpu_hr_4t, [])
    assert dec_49.admitted is True

    dec_50 = policy.can_node_admit(_node(agx_util_pct=5.0), q_cpu, cpu_hr_4t, [])
    assert dec_50.admitted is False
    assert dec_50.reason == "external_agx_busy(5.0%>=5.0%)"

    dec_18 = policy.can_node_admit(_node(agx_util_pct=18.0), q_cpu, cpu_hr_4t, [])
    assert dec_18.admitted is False
    assert dec_18.reason == "external_agx_busy(18.0%>=5.0%)"

    # 2. Ordinary CPU headroom behavior preserved:
    #    - Unrelated 1-core external CPU task with sufficient idle cores & 4.9% AGX -> admitted.
    #    - Unrelated 1-core managed CPU job with sufficient idle cores & 4.9% AGX -> admitted.
    #    - Insufficient idle cores (3.9 < 4) -> blocked on cpu_headroom.
    #    - Untimed CPU job still runs freely at 18.0% external GPU.
    dec_ext_1c = policy.can_node_admit(
        _node(
            agx_util_pct=4.9,
            idle_cpu_cores=10.0,
            external_contenders=1,
            burden_state=BurdenState.CONTENDED_EXTERNAL,
        ),
        q_cpu,
        cpu_hr_4t,
        [],
    )
    assert dec_ext_1c.admitted is True

    running_1c = replace(cpu_untimed_1c, state=JobState.RUNNING, node_id="m4-pro", started_at=90.0)
    dec_managed_1c = policy.can_node_admit(
        _node(agx_util_pct=4.9, idle_cpu_cores=10.0, active_cpu_cores=1, burden_state=BurdenState.BUSY_MANAGED),
        q_cpu,
        cpu_hr_4t,
        [running_1c],
    )
    assert dec_managed_1c.admitted is True

    dec_low_cores = policy.can_node_admit(_node(agx_util_pct=4.9, idle_cpu_cores=3.9), q_cpu, cpu_hr_4t, [])
    assert dec_low_cores.admitted is False
    assert dec_low_cores.reason == "cpu_headroom(3.90<4)"

    assert policy.can_node_admit(_node(agx_util_pct=18.0), q_cpu, cpu_untimed_1c, []).admitted is True

    # Running CPU headroom benchmark allows an unrelated 1-core CPU task, blocks non-strict GPU,
    # and triggers strict_needs_drain for incoming strict GPU benchmarks.
    running_cpu_hr = replace(cpu_hr_4t, state=JobState.RUNNING, node_id="m4-pro", started_at=90.0)
    node_running_hr = _node(
        agx_util_pct=4.9, idle_cpu_cores=8.0, active_cpu_cores=4, burden_state=BurdenState.BUSY_MANAGED
    )
    assert policy.can_node_admit(node_running_hr, q_cpu, cpu_untimed_1c, [running_cpu_hr]).admitted is True
    dec_gpu_over_hr = policy.can_node_admit(
        node_running_hr, q_gpu, gpu_bench_4t, [running_cpu_hr]
    )
    assert dec_gpu_over_hr.admitted is False
    assert dec_gpu_over_hr.reason == "phasegate_gpu_during_headroom_bench"
    dec_strict_over_hr = policy.can_node_admit(
        node_running_hr, q_gpu, gpu_strict_4t, [running_cpu_hr]
    )
    assert dec_strict_over_hr.admitted is False
    assert dec_strict_over_hr.needs_strict_drain is True
    assert dec_strict_over_hr.reason == "strict_needs_drain"

    # Active managed GPU (even gpu_prefill or coexec gpu_decode) blocks incoming CPU headroom
    # while still allowing untimed CPU co-execution on gpu_prefill.
    running_gpu_prefill = JobRecord(
        job_id="gpu-prefill",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "prefill.py"], workload_class=WorkloadClass.GPU_PREFILL, mem_gb=6.0
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=90.0,
    )
    node_with_gpu = replace(
        _node(agx_util_pct=60.0, idle_cpu_cores=10.0, active_cpu_cores=1, burden_state=BurdenState.BUSY_MANAGED),
        telemetry=replace(
            _node(agx_util_pct=60.0, idle_cpu_cores=10.0, active_cpu_cores=1, burden_state=BurdenState.BUSY_MANAGED).telemetry,
            active_gpu_slots=1,
        ),
    )
    dec_hr_during_prefill = policy.can_node_admit(
        node_with_gpu, q_cpu_coexec, cpu_hr_4t, [running_gpu_prefill]
    )
    assert dec_hr_during_prefill.admitted is False
    assert dec_hr_during_prefill.reason == "phasegate_headroom_during_gpu"
    assert policy.can_node_admit(node_with_gpu, q_cpu_coexec, cpu_untimed_1c, [running_gpu_prefill]).admitted is True

    # Default queue (coexec_cpu_during_gpu_decode=0) with an active untimed gpu_decode still
    # reports phasegate_headroom_during_gpu (not phasegate_cpu_during_gpu_decode) for CPU/MEM headroom.
    running_gpu_decode = JobRecord(
        job_id="gpu-decode",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "decode.py"], mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=90.0,
    )
    mem_hr_4t = JobRecord(
        job_id="mem-hr-4t",
        spec=JobSpec.from_profile(
            Profile.MEM_HEAVY, ["python", "mem_bench.py"], quiesce="headroom", cpu_cores=4, mem_gb=4.0
        ),
    )
    q_mem = QueueConfig(name="mem", max_concurrent=2)
    dec_cpu_hr_default = policy.can_node_admit(node_with_gpu, q_cpu, cpu_hr_4t, [running_gpu_decode])
    assert dec_cpu_hr_default.admitted is False
    assert dec_cpu_hr_default.reason == "phasegate_headroom_during_gpu"
    dec_mem_hr_default = policy.can_node_admit(node_with_gpu, q_mem, mem_hr_4t, [running_gpu_decode])
    assert dec_mem_hr_default.admitted is False
    assert dec_mem_hr_default.reason == "phasegate_headroom_during_gpu"

    # Multi-slot CPU headroom backfill must not starve a higher-priority waiting GPU job
    # blocked on phasegate_gpu_during_headroom_bench, while untimed 1-core CPU may still backfill.
    urgent_gpu = JobRecord(
        job_id="urgent-gpu",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "urgent.py"], priority=-5, mem_gb=6.0),
        enqueued_at=95.0,
    )
    second_cpu_hr = JobRecord(
        job_id="cpu-hr-second",
        spec=JobSpec.from_profile(
            Profile.CPU, ["python", "retrieval_2.py"], quiesce="headroom", cpu_cores=4, priority=0
        ),
        enqueued_at=96.0,
    )
    untimed_backfill = JobRecord(
        job_id="cpu-untimed-bf",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "bf.py"], cpu_cores=1, priority=0),
        enqueued_at=97.0,
    )
    sel_no_starve = policy.select_next_job(
        node_running_hr,
        {"cpu": q_cpu, "gpu": q_gpu},
        [urgent_gpu, second_cpu_hr],
        [running_cpu_hr],
        [running_cpu_hr],
        now=100.0,
    )
    assert sel_no_starve.selected_job is None
    sel_untimed_ok = policy.select_next_job(
        node_running_hr,
        {"cpu": q_cpu, "gpu": q_gpu},
        [urgent_gpu, second_cpu_hr, untimed_backfill],
        [running_cpu_hr],
        [running_cpu_hr],
        now=100.0,
    )
    assert sel_untimed_ok.selected_job is not None
    assert sel_untimed_ok.selected_job.job_id == "cpu-untimed-bf"

    # 3. GPU headroom and strict protections remain intact across 4.9% / 5.0% / 18.0% and contenders.
    assert policy.can_node_admit(_node(agx_util_pct=4.9, external_contenders=1), q_gpu, gpu_bench_4t, []).admitted is True
    assert policy.can_node_admit(_node(agx_util_pct=5.0), q_gpu, gpu_bench_4t, []).reason == "external_agx_busy(5.0%>=5.0%)"
    assert policy.can_node_admit(_node(agx_util_pct=18.0), q_gpu, gpu_bench_4t, []).reason == "external_agx_busy(18.0%>=5.0%)"
    assert policy.can_node_admit(_node(agx_util_pct=0.0, external_flock_held=True), q_gpu, gpu_bench_4t, []).reason == "external_flock_held"
    for strict_q, strict_job in ((q_gpu, gpu_strict_4t), (q_cpu, cpu_strict_4t)):
        assert policy.can_node_admit(_node(agx_util_pct=4.9, external_contenders=1), strict_q, strict_job, []).reason == "strict_external_contenders"
        assert policy.can_node_admit(_node(agx_util_pct=5.0), strict_q, strict_job, []).reason == "strict_agx_busy(5.0%)"
        assert policy.can_node_admit(_node(agx_util_pct=18.0), strict_q, strict_job, []).reason == "strict_agx_busy(18.0%)"
        assert policy.can_node_admit(_node(agx_util_pct=0.0, swap_delta_10s_mib=2.0), strict_q, strict_job, []).reason == "strict_swap_delta(2.0MiB)"

    # 4. Receipt assessment aligns with admission at 4.9% / 5.0% / 18.0% and mid-run spikes.
    rec_49_clean = JobReceipt(
        job_id="r-49",
        workload_class=str(WorkloadClass.CPU_COMPUTE),
        state="succeeded",
        exit_code=0,
        quiesce_mode="headroom",
        swap_delta_mib=0.0,
        gpu_cltm_frac=0.0,
        thermal_state_start="nominal",
        thermal_state_end="nominal",
        agx_util_start_pct=4.9,
        quiescence_contenders_start=1,
    )
    a_49 = assess_launch_and_timing(rec_49_clean)
    assert a_49["suitable_for"]["headroom"] is True
    assert a_49["suitable_for"]["strict_row61"] is False
    assert compute_valid_row61(rec_49_clean) is False
    assert "background_contenders_start(1)" in a_49["reasons"]
    assert not any(r.startswith("external_agx_start(") for r in a_49["reasons"])

    for bad_agx in (5.0, 18.0):
        rec_bad = JobReceipt(
            job_id=f"r-{bad_agx}",
            workload_class=str(WorkloadClass.CPU_COMPUTE),
            state="succeeded",
            exit_code=0,
            quiesce_mode="headroom",
            swap_delta_mib=0.0,
            gpu_cltm_frac=0.0,
            thermal_state_start="nominal",
            thermal_state_end="nominal",
            agx_util_start_pct=bad_agx,
            quiescence_contenders_start=0,
        )
        a_bad = assess_launch_and_timing(rec_bad)
        assert a_bad["timing_grade"] == "contended"
        assert a_bad["suitable_for"]["headroom"] is False
        assert f"external_agx_start({bad_agx:.1f}%>=5.0%)" in a_bad["reasons"]

    rec_midrun_spike = JobReceipt(
        job_id="r-midrun",
        workload_class=str(WorkloadClass.CPU_COMPUTE),
        state="succeeded",
        exit_code=0,
        quiesce_mode="headroom",
        swap_delta_mib=0.0,
        gpu_cltm_frac=0.0,
        thermal_state_start="nominal",
        thermal_state_end="nominal",
        agx_util_start_pct=4.9,
        quiescence_contenders_start=0,
        extra={"during_external_agx_ticks": 2},
    )
    a_spike = assess_launch_and_timing(rec_midrun_spike)
    assert a_spike["timing_grade"] == "contended"
    assert a_spike["suitable_for"]["headroom"] is False
    assert "midrun_external_agx(2t)" in a_spike["reasons"]
    assert not any(r.startswith("external_agx_start(") for r in a_spike["reasons"])

    # Short/late run with 0 during-ticks but confirmed external AGX spike at exit must fail
    # headroom, paired, and strict Row-61 suitability.
    rec_end_spike = JobReceipt(
        job_id="r-end-spike",
        workload_class=str(WorkloadClass.CPU_COMPUTE),
        state="succeeded",
        exit_code=0,
        quiesce_mode="headroom",
        swap_delta_mib=0.0,
        gpu_cltm_frac=0.0,
        thermal_state_start="nominal",
        thermal_state_end="nominal",
        agx_util_start_pct=4.9,
        agx_util_end_pct=18.0,
        quiescence_contenders_start=0,
        extra={
            "end_external_agx": True,
            "contender_samples": [
                {"phase": "end", "agx_util_pct": 18.0, "external_agx": True, "contender_count": 0}
            ],
        },
    )
    a_end_spike = assess_launch_and_timing(rec_end_spike)
    assert a_end_spike["timing_grade"] == "contended"
    assert a_end_spike["suitable_for"]["headroom"] is False
    assert a_end_spike["suitable_for"]["paired"] is False
    assert "end_external_agx(18.0%>=5.0%)" in a_end_spike["reasons"]
    rec_strict_end_spike = replace(rec_end_spike, job_id="r-strict-end", quiesce_mode="strict")
    assert compute_valid_row61(rec_strict_end_spike) is False

    # 5. StateStore claim + conditional ETA + status --why across 18.0% -> 5.0% -> 4.9%.
    store = StateStore(tmp_path / "srvz_cpu_headroom.sqlite3")
    try:
        t0 = 30000.0
        tel_18 = _node(agx_util_pct=18.0, idle_cpu_cores=10.0).telemetry
        store.register_node("m4-pro", _m4_pro_caps(), telemetry=tel_18, now=t0)
        store.submit_job(cpu_hr_4t.spec, job_id="cpu-hr-4t", now=t0)

        assert store.claim_next_job("m4-pro", now=t0 + 1.0, telemetry=tel_18).job is None
        st_18 = store.build_cluster_status(include_why=True, now=t0 + 1.0)
        assert st_18.etas["cpu-hr-4t"]["external_agx_util_pct"] == pytest.approx(18.0)
        assert st_18.etas["cpu-hr-4t"]["external_agx_threshold_pct"] == pytest.approx(5.0)
        txt_18 = _format_status_text(st_18, include_why=True)
        assert "waiting for GPU<5%, now 18.0%" in txt_18
        assert "external_agx_busy(18.0%>=5.0%)" in txt_18

        tel_50 = _node(agx_util_pct=5.0, idle_cpu_cores=10.0).telemetry
        store.heartbeat_node("m4-pro", tel_50, now=t0 + 2.0)
        assert store.claim_next_job("m4-pro", now=t0 + 2.5, telemetry=tel_50).job is None
        st_50 = store.build_cluster_status(include_why=True, now=t0 + 2.5)
        assert st_50.etas["cpu-hr-4t"]["external_agx_util_pct"] == pytest.approx(5.0)

        tel_49 = _node(agx_util_pct=4.9, idle_cpu_cores=10.0, external_contenders=1).telemetry
        store.heartbeat_node("m4-pro", tel_49, now=t0 + 3.0)
        st_49 = store.build_cluster_status(include_why=True, now=t0 + 3.0)
        assert "external_agx_util_pct" not in st_49.etas["cpu-hr-4t"]
        claim_49 = store.claim_next_job("m4-pro", now=t0 + 3.5, telemetry=tel_49)
        assert claim_49.job is not None and claim_49.job.job_id == "cpu-hr-4t"
    finally:
        store.close()


def test_headroom_gpu_symmetric_admission_starvation_and_receipt_audit_fs_l46p(
    tmp_path: Path,
) -> None:
    """fs-l46p: symmetric HEADROOM GPU admission against active CPU/MEM_HEAVY jobs,
    paused-CPU allowance without core/new_claim false blocks, backfill starvation guard,
    find_headroom_cpu_pause_candidates all-or-nothing rules, and receipt co-exec grading."""
    from fast_worker.models import assess_launch_and_timing, compute_valid_row61
    from fast_worker.scheduler import find_headroom_cpu_pause_candidates

    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4, coexec_cpu_during_gpu_decode=0)
    q_mem = QueueConfig(name="mem", max_concurrent=2, coexec_cpu_during_gpu_decode=0)
    q_ane = QueueConfig(name="ane", max_concurrent=2, coexec_ane_light_during_gpu=1)
    all_queues = {"gpu": q_gpu, "cpu": q_cpu, "mem": q_mem, "ane": q_ane}

    def _node(
        *,
        idle_cpu_cores: float = 12.0,
        active_cpu_cores: int = 0,
        free_uma_gb: float = 34.0,
        agx_util_pct: float = 0.0,
        gpu_cltm_frac: float = 0.0,
        burden_state: BurdenState = BurdenState.BUSY_MANAGED,
        active_jobs_cnt: int = 1,
    ) -> NodeRecord:
        return NodeRecord(
            node_id="m4-pro",
            caps=_m4_pro_caps(),  # 14 cores, 48 GiB RAM (max_uma = 37.44 GiB)
            telemetry=NodeTelemetry(
                burden_state=burden_state,
                idle_cpu_cores=idle_cpu_cores,
                active_cpu_cores=active_cpu_cores,
                active_jobs=active_jobs_cnt,
                free_uma_gb=free_uma_gb,
                swap_total_mib=4096.0,
                swap_free_mib=3072.0,
                swap_delta_10s_mib=0.0,
                thermal_state="nominal",
                vm_pressure="normal",
                agx_util_pct=agx_util_pct,
                gpu_cltm_frac=gpu_cltm_frac,
                sampled_at=100.0,
            ),
        )

    bench_decode = JobRecord(
        job_id="bench-hr-decode",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], cpu_cores=4, mem_gb=5.5),
        enqueued_at=95.0,
    )
    bench_train = JobRecord(
        job_id="bench-hr-train",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "train_bench.py"],
            workload_class=WorkloadClass.GPU_TRAIN,
            quiesce="headroom",
            cpu_cores=4,
            mem_gb=5.5,
        ),
        enqueued_at=95.0,
    )
    untimed_gpu = JobRecord(
        job_id="gpu-soft",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "val.py"], mem_gb=6.0),
        enqueued_at=95.0,
    )
    express_gpu = JobRecord(
        job_id="gpu-express",
        spec=JobSpec.from_profile(Profile.EXPRESS, ["python", "probe.py"], mem_gb=4.0),
        enqueued_at=95.0,
    )
    cpu_hr_4t = JobRecord(
        job_id="cpu-hr-4t",
        spec=JobSpec.from_profile(
            Profile.CPU, ["python", "retrieval.py"], quiesce="headroom", cpu_cores=4, mem_gb=2.0
        ),
        enqueued_at=95.0,
    )

    running_cpu_nonpausable = JobRecord(
        job_id="cpu-nopause-1c",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=1, mem_gb=2.0, pausable=False),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=90.0,
    )
    running_cpu_12c_nonpausable = JobRecord(
        job_id="cpu-nopause-12c",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=12, mem_gb=2.0, pausable=False),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=90.0,
    )
    running_mem_heavy = JobRecord(
        job_id="mem-heavy-1",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build"], cpu_cores=4, mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=90.0,
    )
    running_cpu_pausable_12c = JobRecord(
        job_id="cpu-pause-12c",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=12, mem_gb=2.0, pausable=True),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=90.0,
        paused=False,
    )
    paused_cpu_12c = replace(running_cpu_pausable_12c, paused=True)

    # 1. Active unpaused CPU (1c or core-saturating 12c) blocks HEADROOM GPU decode & train.
    for bench in (bench_decode, bench_train):
        dec_1c = policy.can_node_admit(
            _node(idle_cpu_cores=13.0, active_cpu_cores=1), q_gpu, bench, [running_cpu_nonpausable], now=100.0
        )
        assert dec_1c.admitted is False and dec_1c.reason == "headroom_active_cpu"
        dec_12c = policy.can_node_admit(
            _node(idle_cpu_cores=2.0, active_cpu_cores=12), q_gpu, bench, [running_cpu_12c_nonpausable], now=100.0
        )
        assert dec_12c.admitted is False and dec_12c.reason == "headroom_active_cpu"

    # 2. Active unpaused MEM_HEAVY blocks HEADROOM GPU decode & train (and precedes CPU reason).
    for bench in (bench_decode, bench_train):
        dec_mem = policy.can_node_admit(
            _node(idle_cpu_cores=10.0, active_cpu_cores=4), q_gpu, bench, [running_mem_heavy], now=100.0
        )
        assert dec_mem.admitted is False and dec_mem.reason == "headroom_active_mem_heavy"
        dec_both = policy.can_node_admit(
            _node(idle_cpu_cores=9.0, active_cpu_cores=5),
            q_gpu,
            bench,
            [running_cpu_nonpausable, running_mem_heavy],
            now=100.0,
        )
        assert dec_both.admitted is False and dec_both.reason == "headroom_active_mem_heavy"

    # 3. Pausable CPU blocks while unpaused, admits once paused (even with 12 cores & started_at >= sampled_at),
    #    while still enforcing paused CPU resident UMA budget and rejecting malformed pausable=False+paused=True.
    assert (
        policy.can_node_admit(
            _node(idle_cpu_cores=2.0, active_cpu_cores=12), q_gpu, bench_decode, [running_cpu_pausable_12c], now=100.0
        ).reason
        == "headroom_active_cpu"
    )
    dec_paused_ok = policy.can_node_admit(
        _node(idle_cpu_cores=13.5, active_cpu_cores=0, active_jobs_cnt=0, burden_state=BurdenState.IDLE),
        q_gpu,
        bench_decode,
        [replace(paused_cpu_12c, started_at=105.0)],
        now=100.0,
    )
    assert dec_paused_ok.admitted is True and dec_paused_ok.reason == "admitted_gpu"

    # Paused CPU still consumes its declared mem_gb in UMA cap checks (34 + 5.5 = 39.5 > 37.44 GiB).
    huge_paused_cpu = JobRecord(
        job_id="cpu-pause-huge",
        spec=JobSpec.from_profile(Profile.CPU, ["build"], cpu_cores=8, mem_gb=34.0, pausable=True),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=90.0,
        paused=True,
    )
    dec_uma_over = policy.can_node_admit(
        _node(idle_cpu_cores=13.5, active_cpu_cores=0, free_uma_gb=14.0),
        q_gpu,
        bench_decode,
        [huge_paused_cpu],
        now=100.0,
    )
    assert dec_uma_over.admitted is False and dec_uma_over.reason.startswith("uma_budget_exceeded(")

    # Non-pausable CPU marked paused=True is still treated as unpaused.
    dec_malformed = policy.can_node_admit(
        _node(idle_cpu_cores=13.0, active_cpu_cores=0),
        q_gpu,
        bench_decode,
        [replace(running_cpu_nonpausable, paused=True)],
        now=100.0,
    )
    assert dec_malformed.admitted is False and dec_malformed.reason == "headroom_active_cpu"

    # 4. Untimed Profile.GPU / Profile.EXPRESS and fs-srvz CPU HEADROOM remain unaffected.
    for untimed in (untimed_gpu, express_gpu):
        assert policy.can_node_admit(
            _node(idle_cpu_cores=10.0, active_cpu_cores=1), q_gpu, untimed, [running_cpu_nonpausable], now=100.0
        ).admitted is True
        assert policy.can_node_admit(
            _node(idle_cpu_cores=10.0, active_cpu_cores=4), q_gpu, untimed, [running_mem_heavy], now=100.0
        ).admitted is True
    assert policy.can_node_admit(
        _node(idle_cpu_cores=10.0, active_cpu_cores=1, agx_util_pct=4.9),
        q_cpu,
        cpu_hr_4t,
        [running_cpu_nonpausable],
        now=100.0,
    ).admitted is True

    # 5. Backfill starvation prevention: higher-priority HEADROOM GPU waiting on CPU or MEM_HEAVY
    #    blocks lower-ranked CPU/MEM_HEAVY backfill while allowing unrelated ANE_LIGHT (<= 1 GiB).
    urgent_bench = JobRecord(
        job_id="bench-hr-urgent",
        spec=JobSpec.from_profile(Profile.BENCH, ["python", "bench.py"], priority=-5, cpu_cores=4, mem_gb=5.5),
        enqueued_at=95.0,
    )
    cpu_bf = JobRecord(
        job_id="cpu-bf",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], priority=0, cpu_cores=1, mem_gb=2.0),
        enqueued_at=96.0,
    )
    mem_bf = JobRecord(
        job_id="mem-bf",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build"], priority=0, cpu_cores=2, mem_gb=6.0),
        enqueued_at=96.0,
    )
    ane_light_bf = JobRecord(
        job_id="ane-bf",
        spec=JobSpec.from_profile(Profile.ANE, ["python", "embed.py"], priority=0, cpu_cores=1, mem_gb=1.0),
        enqueued_at=97.0,
    )
    node_cpu_busy = _node(idle_cpu_cores=12.0, active_cpu_cores=1)
    sel_cpu_hold = policy.select_next_job(
        node_cpu_busy, all_queues, [urgent_bench, cpu_bf, mem_bf], [running_cpu_nonpausable], [running_cpu_nonpausable], now=100.0
    )
    assert sel_cpu_hold.selected_job is None
    assert sel_cpu_hold.reason == "capacity_drain:headroom_active_cpu"

    sel_ane_allowed = policy.select_next_job(
        node_cpu_busy,
        all_queues,
        [urgent_bench, cpu_bf, mem_bf, ane_light_bf],
        [running_cpu_nonpausable],
        [running_cpu_nonpausable],
        now=100.0,
    )
    assert sel_ane_allowed.selected_job is not None and sel_ane_allowed.selected_job.job_id == "ane-bf"

    node_mem_busy = _node(idle_cpu_cores=10.0, active_cpu_cores=4)
    sel_mem_hold = policy.select_next_job(
        node_mem_busy, all_queues, [urgent_bench, cpu_bf], [running_mem_heavy], [running_mem_heavy], now=100.0
    )
    assert sel_mem_hold.selected_job is None
    assert sel_mem_hold.reason == "capacity_drain:headroom_active_mem_heavy"

    # External AGX >= 5% means urgent_bench cannot admit even after drain -> CPU backfill is NOT starved.
    node_ext_agx = _node(idle_cpu_cores=12.0, active_cpu_cores=1, agx_util_pct=18.0)
    sel_agx_no_starve = policy.select_next_job(
        node_ext_agx, all_queues, [urgent_bench, cpu_bf], [running_cpu_nonpausable], [running_cpu_nonpausable], now=100.0
    )
    assert sel_agx_no_starve.selected_job is not None and sel_agx_no_starve.selected_job.job_id == "cpu-bf"

    # 6. find_headroom_cpu_pause_candidates all-or-nothing & priority checks.
    cands_ok = find_headroom_cpu_pause_candidates(
        _node(idle_cpu_cores=2.0, active_cpu_cores=12),
        [running_cpu_pausable_12c],
        [bench_decode],
        queues=all_queues,
        now=100.0,
    )
    assert [c.job_id for c in cands_ok] == ["cpu-pause-12c"]

    # Mixed pausable + non-pausable CPU -> all-or-nothing returns [] (never churn pausable sibling!).
    assert (
        find_headroom_cpu_pause_candidates(
            _node(idle_cpu_cores=1.0, active_cpu_cores=13),
            [running_cpu_pausable_12c, running_cpu_nonpausable],
            [bench_decode],
            queues=all_queues,
            now=100.0,
        )
        == []
    )
    # External AGX >= 5% or CLTM clamp or UMA cap overflow -> returns [].
    assert (
        find_headroom_cpu_pause_candidates(
            _node(idle_cpu_cores=2.0, active_cpu_cores=12, agx_util_pct=12.0),
            [running_cpu_pausable_12c],
            [bench_decode],
            queues=all_queues,
            now=100.0,
        )
        == []
    )
    assert (
        find_headroom_cpu_pause_candidates(
            _node(idle_cpu_cores=2.0, active_cpu_cores=12, gpu_cltm_frac=0.35),
            [running_cpu_pausable_12c],
            [bench_decode],
            queues=all_queues,
            now=100.0,
        )
        == []
    )
    # Urgent priority=-5 pausable CPU is NOT paused for a normal priority=0 HEADROOM GPU bench.
    urgent_cpu_pausable = JobRecord(
        job_id="cpu-urgent-pause",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], priority=-5, cpu_cores=4, mem_gb=2.0, pausable=True),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=90.0,
    )
    assert (
        find_headroom_cpu_pause_candidates(
            _node(idle_cpu_cores=10.0, active_cpu_cores=4),
            [urgent_cpu_pausable],
            [bench_decode],
            queues=all_queues,
            now=100.0,
        )
        == []
    )

    # 7. Receipt assessment & Row-61 audit for managed CPU / MEM_HEAVY overlap.
    base_receipt = JobReceipt(
        job_id="rec-hr-gpu",
        workload_class=str(WorkloadClass.GPU_DECODE),
        state="succeeded",
        exit_code=0,
        quiesce_mode="headroom",
        swap_delta_mib=0.0,
        gpu_cltm_frac=0.0,
        thermal_state_start="nominal",
        thermal_state_end="nominal",
        agx_util_start_pct=1.0,
        quiescence_contenders_start=0,
    )
    a_clean = assess_launch_and_timing(base_receipt)
    assert a_clean["timing_grade"] == "clean"
    assert a_clean["suitable_for"]["headroom"] is True
    assert a_clean["suitable_for"]["paired"] is True

    rec_cpu_ov = replace(base_receipt, extra={"managed_coexec_cpu_jobs": 2})
    a_cpu_ov = assess_launch_and_timing(rec_cpu_ov)
    assert a_cpu_ov["timing_grade"] == "contended"
    assert a_cpu_ov["suitable_for"]["headroom"] is False
    assert a_cpu_ov["suitable_for"]["paired"] is False
    assert a_cpu_ov["suitable_for"]["untimed"] is True
    assert "managed_cpu_coexec(2)" in a_cpu_ov["reasons"]
    assert compute_valid_row61(replace(rec_cpu_ov, quiesce_mode="strict")) is False

    rec_mem_ov = replace(base_receipt, extra={"managed_coexec_mem_jobs": 1})
    a_mem_ov = assess_launch_and_timing(rec_mem_ov)
    assert a_mem_ov["timing_grade"] == "contended"
    assert a_mem_ov["suitable_for"]["headroom"] is False
    assert a_mem_ov["suitable_for"]["paired"] is False
    assert a_mem_ov["suitable_for"]["untimed"] is True
    assert "managed_mem_coexec(1)" in a_mem_ov["reasons"]
    assert compute_valid_row61(replace(rec_mem_ov, quiesce_mode="strict")) is False

    # 8. Review regression #1: paused pausable CPU job excluded from tel.active_cpu_cores
    #    must NOT be double-subtracted as an unsampled new claim against fs-srvz CPU HEADROOM
    #    or untimed CPU/MEM_HEAVY jobs, while still enforcing static core capacity caps.
    paused_cpu_8c = JobRecord(
        job_id="cpu-pause-8c",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=8, mem_gb=2.0, pausable=True),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=105.0,  # >= sampled_at=100.0
        paused=True,
    )
    node_ext_with_paused = _node(
        idle_cpu_cores=11.0,
        active_cpu_cores=0,
        active_jobs_cnt=0,
        burden_state=BurdenState.IDLE,
    )
    assert (
        policy.can_node_admit(node_ext_with_paused, q_cpu, cpu_hr_4t, [paused_cpu_8c], now=100.0).admitted
        is True
    )
    untimed_cpu_4c = JobRecord(
        job_id="cpu-untimed-4c",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=4, mem_gb=2.0),
    )
    untimed_mem_4c = JobRecord(
        job_id="mem-untimed-4c",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build"], cpu_cores=4, mem_gb=6.0),
    )
    assert (
        policy.can_node_admit(node_ext_with_paused, q_cpu, untimed_cpu_4c, [paused_cpu_8c], now=100.0).admitted
        is True
    )
    assert (
        policy.can_node_admit(node_ext_with_paused, q_mem, untimed_mem_4c, [paused_cpu_8c], now=100.0).admitted
        is True
    )
    # Static cap (14 - 8 = 6 < 8) still blocks overcommitting cores for non-HEADROOM-GPU jobs.
    cpu_hr_8t = JobRecord(
        job_id="cpu-hr-8t",
        spec=JobSpec.from_profile(
            Profile.CPU, ["bench"], quiesce="headroom", cpu_cores=8, mem_gb=2.0
        ),
    )
    untimed_cpu_8c = JobRecord(
        job_id="cpu-untimed-8c",
        spec=JobSpec.from_profile(Profile.CPU, ["pytest"], cpu_cores=8, mem_gb=2.0),
    )
    assert (
        policy.can_node_admit(node_ext_with_paused, q_cpu, cpu_hr_8t, [paused_cpu_8c], now=100.0).reason
        == "cpu_headroom(6.00<8)"
    )
    assert (
        policy.can_node_admit(node_ext_with_paused, q_cpu, untimed_cpu_8c, [paused_cpu_8c], now=100.0).reason
        == "cpu_cores_exhausted(16/14)"
    )

    # 9. Review regression #7b: zero / bool / malformed managed_coexec_* values never trip false contention.
    for bogus_val in (0, -1, True, False, "1", None):
        rec_bogus = replace(
            base_receipt,
            extra={
                "managed_coexec_cpu_jobs": bogus_val,
                "managed_coexec_mem_jobs": bogus_val,
            },
        )
        a_bogus = assess_launch_and_timing(rec_bogus)
        assert a_bogus["timing_grade"] == "clean", f"bogus={bogus_val!r}: {a_bogus}"
        assert a_bogus["suitable_for"]["headroom"] is True
        assert a_bogus["suitable_for"]["paired"] is True
        assert compute_valid_row61(replace(rec_bogus, quiesce_mode="strict")) is True


def test_sqlite_locking_protocol_retry_bounded_pool_and_owner_filter_gc(tmp_path: Path) -> None:
    """Verify SQLITE_PROTOCOL retry, deterministic thread-conn close, memory status race fix, owner filter, and GC."""
    import concurrent.futures
    from fast_worker.store import _is_busy_error

    # 1. _is_busy_error recognizes locking protocol (SQLITE_PROTOCOL=15) and extended codes.
    assert _is_busy_error(sqlite3.OperationalError("locking protocol")) is True
    assert _is_busy_error(sqlite3.OperationalError("database is locked")) is True
    assert _is_busy_error(sqlite3.OperationalError("database is busy")) is True
    assert _is_busy_error(sqlite3.OperationalError("disk I/O error")) is False

    class _CodeErr(sqlite3.OperationalError):
        def __init__(self, msg: str, code: int) -> None:
            super().__init__(msg)
            self.sqlite_errorcode = code

    assert _is_busy_error(_CodeErr("opaque", 15)) is True
    assert _is_busy_error(_CodeErr("opaque", 15 | 256)) is True
    assert _is_busy_error(_CodeErr("opaque", 5 | 256)) is True
    assert _is_busy_error(_CodeErr("opaque", 6 | 256)) is True
    assert _is_busy_error(_CodeErr("opaque", 10)) is False

    # 2. _write_tx retries transient "locking protocol" on both BEGIN IMMEDIATE and COMMIT.
    store = StateStore(tmp_path / "proto_pool.db")
    try:
        real_conn = store._get_conn()

        class _ProtoProxy:
            def __init__(self, inner: sqlite3.Connection) -> None:
                self._inner = inner
                self.begin_fails = 2
                self.commit_fails = 2
                self.begin_calls = 0
                self.commit_calls = 0

            def execute(self, sql: str, *args: object, **kwargs: object) -> sqlite3.Cursor:
                up = sql.strip().upper()
                if up.startswith("BEGIN IMMEDIATE"):
                    self.begin_calls += 1
                    if self.begin_fails > 0:
                        self.begin_fails -= 1
                        raise sqlite3.OperationalError("locking protocol")
                elif up.startswith("COMMIT"):
                    self.commit_calls += 1
                    if self.commit_fails > 0:
                        self.commit_fails -= 1
                        raise sqlite3.OperationalError("locking protocol")
                return self._inner.execute(sql, *args, **kwargs)  # type: ignore[arg-type]

            def __getattr__(self, name: str) -> object:
                return getattr(self._inner, name)

        orig_get_conn = store._get_conn
        proxy = _ProtoProxy(real_conn)
        store._get_conn = lambda: proxy  # type: ignore[method-assign, assignment]
        try:
            store.record_bundle("bnd-proto-ok", "sha", 12, now=10.0)
        finally:
            store._get_conn = orig_get_conn  # type: ignore[method-assign]
        assert proxy.begin_calls == 3
        assert proxy.commit_calls == 3
        assert store.get_bundle("bnd-proto-ok")["size_bytes"] == 12

        # 3. Owner filter on list_jobs and build_cluster_status.
        j_a = store.submit_job(
            JobSpec(cmd=["echo", "a"], workload_class=WorkloadClass.CPU_COMPUTE, owner="owner-alpha"),
            now=20.0,
        )
        j_b = store.submit_job(
            JobSpec(cmd=["echo", "b"], workload_class=WorkloadClass.CPU_COMPUTE, owner="owner-beta"),
            now=21.0,
        )
        only_a = store.list_jobs(owner="owner-alpha", include_terminal=False, limit=100)
        assert [j.job_id for j in only_a] == [j_a.job_id]
        st_b = store.build_cluster_status(owner="owner-beta", include_why=True, now=25.0)
        assert [j.job_id for j in st_b.jobs] == [j_b.job_id]

        # 4. Deterministic close_thread_connection() releases worker FDs immediately without waiting for GC.
        errors: list[BaseException] = []

        def _ephemeral_worker(idx: int) -> None:
            try:
                store.build_cluster_status(include_why=True, now=30.0 + idx)
                if idx % 5 == 0:
                    store.submit_job(
                        JobSpec(
                            cmd=["echo", str(idx)],
                            workload_class=WorkloadClass.CPU_COMPUTE,
                            owner=f"owner-t-{idx % 3}",
                        ),
                        now=30.0 + idx,
                    )
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                store.close_thread_connection()

        threads = [threading.Thread(target=_ephemeral_worker, args=(i,)) for i in range(40)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
        assert not errors
        assert len(store._connections) <= 1

        # 5. Targeted gc_completed_artifacts works even if an unrelated row has malformed spec_json.
        gc_root = tmp_path / "gc_targeted"
        (gc_root / "logs").mkdir(parents=True)
        (gc_root / "bundles").mkdir(parents=True)
        j_done = store.submit_job(
            JobSpec(
                cmd=["echo", "done"],
                workload_class=WorkloadClass.CPU_COMPUTE,
                sync_mode="bundle",
                bundle_id="bnd-gc-old",
            ),
            now=100.0,
        )
        store.record_bundle("bnd-gc-old", "sha-old", 500, now=100.0)
        store.register_node("n-gc", _m4_pro_caps(), now=100.0)
        claim = store.claim_next_job("n-gc", now=101.0)
        assert claim.job is not None
        store.complete_job(
            j_done.job_id,
            "n-gc",
            claim.job.fencing_token if claim.job.job_id == j_done.job_id else 1,
            JobState.SUCCEEDED,
            exit_code=0,
            now=105.0,
        ) if claim.job.job_id == j_done.job_id else None
        # Force j_done terminal cleanly if another queued job was claimed first.
        with store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET state = ?, finished_at = ? WHERE job_id = ?",
                (str(JobState.SUCCEEDED), 105.0, j_done.job_id),
            )
            # Inject a corrupt spec_json row CONTAINING '"bundle_id"' so SQL LIKE matches
            # and json_extract raises OperationalError, genuinely exercising the Python fallback!
            tx.execute(
                """
                INSERT INTO jobs (
                    job_id, queue, state, workload_class, spec_json, created_at, enqueued_at, finished_at
                ) VALUES (?, 'cpu', 'succeeded', 'cpu_compute', '{"bundle_id": broken-json', 50.0, 50.0, 55.0)
                """,
                ("job-corrupt-spec",),
            )
        old_log = gc_root / "logs" / f"{j_done.job_id}.log"
        old_log.write_bytes(b"x" * 2048)
        old_bnd = gc_root / "bundles" / "bnd-gc-old.tar.gz"
        old_bnd.write_bytes(b"y" * 2048)
        active_log = gc_root / "logs" / f"{j_a.job_id}.log"
        active_log.write_bytes(b"z" * 1024)

        gc_out = store.gc_completed_artifacts(gc_root, max_total_mib=100.0, retention_days=1.0, now=200000.0)
        assert gc_out["deleted_items"] >= 2
        assert not old_log.exists()
        assert not old_bnd.exists()
        assert active_log.exists()

        # Verify _is_json_extract_error distinguishes JSON errors from lock errors (never swallows locks).
        from fast_worker.store import _is_json_extract_error

        assert _is_json_extract_error(sqlite3.OperationalError("malformed JSON")) is True
        assert _is_json_extract_error(sqlite3.OperationalError("no such function: json_extract")) is True
        assert _is_json_extract_error(sqlite3.OperationalError("locking protocol")) is False
        assert _is_json_extract_error(sqlite3.OperationalError("database is locked")) is False

        # Verify gc_terminal_jobs corrupt-JSON fallback + WAL PRAGMAs + incremental_vacuum.
        conn_check = store._get_conn()
        assert int(conn_check.execute("PRAGMA auto_vacuum;").fetchone()[0]) == 2
        assert int(conn_check.execute("PRAGMA wal_autocheckpoint;").fetchone()[0]) == 1000
        assert int(conn_check.execute("PRAGMA journal_size_limit;").fetchone()[0]) == 8 * 1024 * 1024

        gc_term = store.gc_terminal_jobs(older_than_sec=100.0, state_dir=gc_root, now=200000.0)
        assert gc_term["pruned_jobs"] >= 2  # j_done + job-corrupt-spec via fallback
        cp_info = store.maybe_checkpoint_and_vacuum(force_checkpoint=True)
        assert cp_info["incremental_vacuum"] == 1

        # Verify get_job_state lightweight read and NotFoundError.
        assert store.get_job_state(j_a.job_id) == JobState.RUNNING
        assert store.get_job_state(j_b.job_id) == JobState.QUEUED
        with pytest.raises(NotFoundError):
            store.get_job_state("job-does-not-exist")

        # Verify idle reap_expired_leases fast-path takes ZERO write transactions.
        orig_write_tx = store._write_tx
        write_calls = [0]

        def _counting_write_tx(*args: object, **kwargs: object):
            write_calls[0] += 1
            return orig_write_tx(*args, **kwargs)

        store._write_tx = _counting_write_tx  # type: ignore[method-assign]
        try:
            assert store.reap_expired_leases(now=25.0) == []
            assert write_calls[0] == 0
        finally:
            store._write_tx = orig_write_tx  # type: ignore[method-assign]

        # Verify streaming list_jobs(group=..., limit=2) and control-char tags.
        for g_idx in range(5):
            store.submit_job(
                JobSpec(
                    cmd=["echo", f"g{g_idx}"],
                    workload_class=WorkloadClass.CPU_COMPUTE,
                    group="stream-grp",
                    tags=["tag-a"],
                ),
                now=400.0 + g_idx,
            )
        grp_jobs = store.list_jobs(group="stream-grp", limit=2)
        assert len(grp_jobs) == 2 and all(j.group == "stream-grp" for j in grp_jobs)

        # Verify decoupled job_states wakes promptly when concurrent writer transitions a job.
        j_watch = store.submit_job(
            JobSpec(cmd=["echo", "watch"], workload_class=WorkloadClass.CPU_COMPUTE),
            now=500.0,
        )

        def _cancel_later() -> None:
            time.sleep(0.08)
            store.cancel_job(j_watch.job_id, reason="wake-test", now=501.0)

        wt = threading.Thread(target=_cancel_later)
        wt.start()
        t_wait0 = time.monotonic()
        st_watch = store.job_states([j_watch.job_id], wait_ms=2000)
        t_wait = time.monotonic() - t_wait0
        wt.join(timeout=5.0)
        assert st_watch["jobs"][0]["state"] == str(JobState.CANCELLED)
        assert t_wait < 1.5
    finally:
        store.close()
    assert len(store._connections) == 0

    # 6. :memory: StateStore concurrent build_cluster_status(include_why=True) + writes are race-free.
    mem_store = StateStore(":memory:")
    try:
        mem_store.register_node("n-mem", _m4_pro_caps(), now=1.0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = []
            for i in range(24):
                if i % 2 == 0:
                    futs.append(
                        pool.submit(
                            mem_store.submit_job,
                            JobSpec(cmd=["echo", str(i)], workload_class=WorkloadClass.CPU_COMPUTE, owner="mem-own"),
                            now=10.0 + i,
                        )
                    )
                else:
                    futs.append(pool.submit(mem_store.build_cluster_status, include_why=True, now=10.0 + i))
            for f in futs:
                f.result()
    finally:
        mem_store.close()

    # 7. stats.read_cluster_stats_from_db retries transient "locking protocol" cleanly.
    from fast_worker import stats as fw_stats

    stats_db = tmp_path / "stats_retry.db"
    st_store = StateStore(stats_db)
    st_store.close()
    orig_connect = sqlite3.connect
    flaky_attempts = [0]

    def _flaky_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        flaky_attempts[0] += 1
        if flaky_attempts[0] <= 2:
            raise sqlite3.OperationalError("locking protocol")
        return orig_connect(*args, **kwargs)  # type: ignore[arg-type]

    orig_mod_connect = fw_stats.sqlite3.connect
    fw_stats.sqlite3.connect = _flaky_connect  # type: ignore[assignment]
    try:
        rep = fw_stats.read_cluster_stats_from_db(stats_db, since_sec=3600.0)
        assert flaky_attempts[0] == 3
        assert rep["summary"]["total_jobs"] == 0
    finally:
        fw_stats.sqlite3.connect = orig_mod_connect  # type: ignore[assignment]


def test_owner_prefix_indexed_query_plan_collation_and_validation(tmp_path: Path) -> None:
    """owner_prefix uses idx_jobs_owner_state, enforces BINARY prefix bounds, and validates inputs."""
    from fast_worker.protocol import owner_prefix_upper_bound, validate_owner_prefix

    # 1. Lexicographic upper bound & Unicode edge cases.
    assert owner_prefix_upper_bound("fa-run1-") == "fa-run1."
    assert owner_prefix_upper_bound("fa-abc-") == "fa-abc."
    assert owner_prefix_upper_bound("a") == "b"
    assert owner_prefix_upper_bound("\ud7ff") == "\ue000"  # skips UTF-16 surrogates
    assert owner_prefix_upper_bound("a\U0010ffff") == "b"
    assert owner_prefix_upper_bound("\U0010ffff") is None
    assert owner_prefix_upper_bound("\U0010ffff\U0010ffff") is None

    for bad in (
        "",
        "   ",
        "\t\n",
        " fa-run1-",
        "fa-run1- ",
        "fa run1",
        "../escape",
        "fa/run1",
        "fa\\run1",
        "fa-\x00run1",
        "fa-\x1frun1",
        "fa-\x7frun1",
        "\ud800",
        "a" * 65,
        123,
        ["fa-run1-"],
    ):
        with pytest.raises(ValidationError):
            validate_owner_prefix(bad)

    db_path = tmp_path / "owner_prefix.db"
    with StateStore(db_path) as store:
        store.register_node("n-pref", _m4_pro_caps(), now=1.0)
        # Seed 150 active foreign jobs + near-prefix collisions + empty owner + 5 target run jobs.
        for i in range(150):
            store.submit_job(
                JobSpec(
                    cmd=["echo", f"f{i}"],
                    workload_class=WorkloadClass.CPU_COMPUTE,
                    owner=f"foreign-{i:03d}",
                ),
                now=10.0 + i,
            )
        near_miss_owners = ("fa-run10-1", "fa-run1x-1", "fa-run-1", "fa-run1", "fa-abcd-1", "fa-ab-1", "")
        for idx, own in enumerate(near_miss_owners):
            store.submit_job(
                JobSpec(
                    cmd=["echo", f"nm{idx}"],
                    workload_class=WorkloadClass.CPU_COMPUTE,
                    owner=own,
                ),
                now=200.0 + idx,
            )
        target_ids: list[str] = []
        for idx in range(5):
            rec = store.submit_job(
                JobSpec(
                    cmd=["echo", f"t{idx}"],
                    workload_class=WorkloadClass.CPU_COMPUTE,
                    owner=f"fa-run1-{idx}",
                ),
                now=300.0 + idx,
            )
            target_ids.append(rec.job_id)
        done_rec = store.submit_job(
            JobSpec(
                cmd=["echo", "done"],
                workload_class=WorkloadClass.CPU_COMPUTE,
                owner="fa-run1-done",
            ),
            now=310.0,
        )
        with store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET state = ?, finished_at = ? WHERE job_id = ?",
                (str(JobState.SUCCEEDED), 315.0, done_rec.job_id),
            )
        # Also verify fa-abc- vs fa-abcd- / fa-ab- exact prefix isolation.
        abc_1 = store.submit_job(
            JobSpec(cmd=["echo", "abc1"], workload_class=WorkloadClass.CPU_COMPUTE, owner="fa-abc-1"),
            now=320.0,
        )
        abc_2 = store.submit_job(
            JobSpec(cmd=["echo", "abc2"], workload_class=WorkloadClass.CPU_COMPUTE, owner="fa-abc-2"),
            now=321.0,
        )

        # 2. Capture ACTUAL SQL queries executed by list_jobs & build_cluster_status and verify EXPLAIN QUERY PLAN.
        traced_sql: list[str] = []
        conn = store._get_conn()
        conn.set_trace_callback(traced_sql.append)
        try:
            active_run1 = store.list_jobs(owner_prefix="fa-run1-", include_terminal=False, limit=100)
            all_run1 = store.list_jobs(owner_prefix="fa-run1-", include_terminal=True, limit=100)
            queued_run1 = store.list_jobs(
                owner_prefix="fa-run1-", state=JobState.QUEUED, queue="cpu", limit=100
            )
            status_run1 = store.build_cluster_status(
                owner_prefix="fa-run1-", include_terminal=False, limit=100, now=400.0
            )
            abc_jobs = store.list_jobs(owner_prefix="fa-abc-", include_terminal=False, limit=100)
            max_cp_jobs = store.list_jobs(owner_prefix="\U0010ffff", include_terminal=False, limit=100)
            surr_edge_jobs = store.list_jobs(owner_prefix="\ud7ff", include_terminal=False, limit=100)
        finally:
            conn.set_trace_callback(None)

        assert {j.job_id for j in active_run1} == set(target_ids)
        assert {j.job_id for j in all_run1} == {*target_ids, done_rec.job_id}
        assert {j.job_id for j in queued_run1} == set(target_ids)
        assert {j.job_id for j in status_run1.jobs} == set(target_ids)
        assert {j.job_id for j in abc_jobs} == {abc_1.job_id, abc_2.job_id}
        assert max_cp_jobs == []
        assert surr_edge_jobs == []

        prefix_selects = [q for q in traced_sql if "owner >=" in q and "FROM jobs" in q]
        assert len(prefix_selects) == 7
        for sql in prefix_selects:
            plan_details = [
                str(r["detail"])
                for r in conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
            ]
            assert any(
                "SEARCH jobs USING INDEX idx_jobs_owner_state" in d for d in plan_details
            ), f"Expected idx_jobs_owner_state in plan for {sql!r}, got {plan_details!r}"

        # 3. Verify NULL owner rows never match owner_prefix under SQLite BINARY collation.
        mem_null = sqlite3.connect(":memory:")
        try:
            mem_null.execute("CREATE TABLE t (id INT, owner TEXT)")
            mem_null.execute("CREATE INDEX idx_t_owner ON t(owner)")
            mem_null.executemany(
                "INSERT INTO t VALUES (?, ?)",
                [(1, None), (2, ""), (3, "fa-abc-1"), (4, "fa-abcd-1"), (5, "\U0010ffffa")],
            )
            upper = owner_prefix_upper_bound("fa-abc-")
            assert upper is not None
            got = [
                r[0]
                for r in mem_null.execute(
                    "SELECT id FROM t WHERE owner >= ? AND owner < ?", ("fa-abc-", upper)
                ).fetchall()
            ]
            assert got == [3]
            got_max = [
                r[0]
                for r in mem_null.execute("SELECT id FROM t WHERE owner >= ?", ("\U0010ffff",)).fetchall()
            ]
            assert got_max == [5]
        finally:
            mem_null.close()

        # 4. Mutual exclusion and invalid owner_prefix errors on store APIs.
        with pytest.raises(ValidationError):
            store.list_jobs(owner="fa-run1-0", owner_prefix="fa-run1-")
        with pytest.raises(ValidationError):
            store.build_cluster_status(owner="fa-run1-0", owner_prefix="fa-run1-")
        with pytest.raises(ValidationError):
            store.list_jobs(owner_prefix="")
        with pytest.raises(ValidationError):
            store.build_cluster_status(owner_prefix="   ")


# ---------------------------------------------------------------------------
# fs-axd0: Terminal Payload Compaction, Max-Row Cap, and Safe Idle VACUUM
# ---------------------------------------------------------------------------


def _create_legacy_no_autovacuum_db(db_path: Path) -> None:
    """Create a legacy SQLite WAL DB with auto_vacuum=0 and without the compacted_at column."""
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        conn.execute("PRAGMA auto_vacuum = NONE;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(
            """
            CREATE TABLE nodes (
                node_id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'online',
                caps_json TEXT NOT NULL,
                telemetry_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                registered_at REAL NOT NULL,
                last_heartbeat_at REAL NOT NULL,
                reserved_strict_job_id TEXT
            );
            CREATE TABLE queues (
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
                updated_at REAL NOT NULL
            );
            CREATE TABLE jobs (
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
                artifact_ids_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE TABLE job_deps (
                job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                dep_job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                PRIMARY KEY (job_id, dep_job_id)
            );
            CREATE TABLE bundles (
                bundle_id TEXT PRIMARY KEY,
                sha256 TEXT,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
            """
        )
        assert int(conn.execute("PRAGMA auto_vacuum;").fetchone()[0]) == 0
    finally:
        conn.close()


def test_fs_axd0_thousand_job_compaction_vacuum_and_exact_parity(tmp_path: Path) -> None:
    """1,000-job synthetic DB (~100KB cmd + ~50KB contender_samples) shrinks >=60% with 100% parity."""
    from fast_worker.stats import read_cluster_stats_from_db

    db_path = tmp_path / "queue_1000.db"
    _create_legacy_no_autovacuum_db(db_path)

    now = 1_750_000_000.0
    two_days_ago = now - 2.0 * 86400.0

    # Reusable ~100 KB inline command payloads and ~50 KB contender_samples payload.
    inline_py_slash_blob = "import sys\npath = '/var/data/item_tail'\n" + ("x = '0123456789'\n" * 6250)
    inline_flag_blob = "k=" + ("A" * 100_000)
    big_env = {"BIG_PAYLOAD": "E" * 12_000, "KEEP_SMALL": "ok"}
    big_preflight = "echo preflight && " + ("true && " * 1200) + "true"
    big_contender_samples = [
        {
            "t_sec": float(k * 2),
            "phase": "during",
            "agx_util_pct": 1.2,
            "contender_count": 2,
            "contenders": [
                f"os_indexing_or_backup:mds(pid={100 + k},{25 + (k % 50)}%)",
                f"os_indexing_or_backup:bird(pid={200 + k},{15 + (k % 40)}%)",
                "compute_worker:helper_padding_" + ("p" * 620),
            ],
            "categories": ["os_indexing_or_backup", "compute_worker"],
            "tick_index": k,
        }
        for k in range(64)
    ]
    assert len(json.dumps(inline_py_slash_blob)) >= 95_000
    assert len(json.dumps(big_contender_samples)) >= 48_000

    store = StateStore(db_path)
    try:
        # Legacy DB opened cleanly with compacted_at column migrated, still auto_vacuum=0 before vacuum.
        assert int(store._get_conn().execute("PRAGMA auto_vacuum;").fetchone()[0]) == 0
        store.register_node("m4pro", _m4_pro_caps(), now=two_days_ago - 100.0)

        rows_to_insert: list[tuple[Any, ...]] = []
        for idx in range(1000):
            jid = f"job-axd0-{idx:04d}"
            created_at = two_days_ago + idx * 5.0
            started_at = created_at + 2.0 + (idx % 7)
            run_dur = 20.0 + float(idx % 30)
            finished_at = started_at + run_dur
            mod = idx % 4
            if mod == 0:
                spec = JobSpec(
                    cmd=["python3", "-c", inline_py_slash_blob],
                    env=big_env if idx % 20 == 0 else {},
                    queue="cpu",
                    workload_class=WorkloadClass.CPU_COMPUTE,
                    est_sec=30.0,
                )
            elif mod == 1:
                spec = JobSpec(
                    cmd=[
                        ".venv/bin/python",
                        "scripts/eval_model.py",
                        "--inline-cfg",
                        inline_flag_blob,
                    ],
                    queue="gpu",
                    workload_class=WorkloadClass.GPU_DECODE,
                    est_sec=40.0,
                )
            elif mod == 2:
                spec = JobSpec(
                    cmd=[
                        "python3",
                        "-m",
                        "pytest",
                        "-q",
                        "packages/fast-worker/tests/test_alpha.py",
                        "-k",
                        inline_flag_blob,
                    ],
                    queue="cpu",
                    workload_class=WorkloadClass.CPU_COMPUTE,
                    est_sec=25.0,
                )
            else:
                spec = JobSpec(
                    cmd=["make", "bench-medium-2m", f"EXTRA={inline_flag_blob}"],
                    label="bench-lbl",
                    preflight_cmd=big_preflight if idx % 40 == 3 else None,
                    queue="gpu",
                    workload_class=WorkloadClass.GPU_DECODE,
                    est_sec=35.0,
                )

            timing_grade = "contended" if idx % 5 == 0 else ("mild_noise" if idx % 5 == 1 else "clean")
            valid_row61 = idx % 3 == 0
            swap_delta = 4.0 if idx % 10 == 0 else 0.0
            receipt_d = {
                "schema_version": RECEIPT_SCHEMA_VERSION,
                "job_id": jid,
                "node_id": "m4pro",
                "attempt": 1,
                "fencing_token": 1,
                "queue": spec.queue,
                "workload_class": str(spec.workload_class),
                "state": str(JobState.SUCCEEDED),
                "exit_code": 0,
                "started_at": started_at,
                "finished_at": finished_at,
                "duration_sec": run_dur,
                "exec_duration_sec": run_dur - 1.0,
                "paused_sec": 1.0 if idx % 8 == 0 else 0.0,
                "paused_count": 1 if idx % 8 == 0 else 0,
                "swap_delta_mib": swap_delta,
                "valid_row61": valid_row61,
                "extra": {
                    "timing_grade": timing_grade,
                    "exec_duration_sec": run_dur - 1.0,
                    "paused_sec": 1.0 if idx % 8 == 0 else 0.0,
                    "paused_count": 1 if idx % 8 == 0 else 0,
                    "contenders_seen": [
                        f"os_indexing_or_backup:mds(pid=101,{20 + (idx % 40)}%)",
                        f"os_indexing_or_backup:mds(pid=101,{60 + (idx % 30)}%)",
                        f"os_indexing_or_backup:bird(pid=202,{15 + (idx % 20)}%)",
                    ],
                    "contender_samples": big_contender_samples,
                    "launch_assessment": {
                        "timing_grade": timing_grade,
                        "paired_valid": False,
                        "reasons": ["midrun_contention:os_indexing_or_backup"] if timing_grade == "contended" else [],
                        "suitable_for": {
                            "untimed": True,
                            "headroom": timing_grade == "clean",
                            "paired": False,
                            "strict_row61": valid_row61,
                        },
                        # Legacy redundant copy inside launch_assessment to verify migration/dedup.
                        "contenders_seen": [
                            f"os_indexing_or_backup:mds(pid=101,{20 + (idx % 40)}%)",
                            "os_indexing_or_backup:cloudd(pid=303,22%)",
                        ],
                    },
                },
            }
            prior_json = (
                json.dumps([{"extra": {"contender_samples": big_contender_samples[:4], "contenders_seen": ["os_indexing_or_backup:mds(pid=1,10%)"]}}])
                if idx % 50 == 0
                else "[]"
            )
            rows_to_insert.append(
                (
                    jid,
                    spec.queue,
                    str(JobState.SUCCEEDED),
                    0,
                    float(spec.est_sec),
                    float(spec.effective_max_wait_sec),
                    4,
                    str(spec.workload_class),
                    json.dumps(spec.to_dict(), sort_keys=True),
                    created_at,
                    created_at,
                    started_at,
                    finished_at,
                    "m4pro",
                    1,
                    0,
                    json.dumps(receipt_d, sort_keys=True),
                    1.0 if idx % 8 == 0 else 0.0,
                    1 if idx % 8 == 0 else 0,
                    1 if timing_grade == "contended" else 0,
                    prior_json,
                )
            )

        with store._write_tx() as tx:
            tx.executemany(
                """
                INSERT INTO jobs (
                    job_id, queue, state, priority, est_sec, max_wait_sec, max_jumps,
                    workload_class, spec_json, created_at, enqueued_at, started_at,
                    finished_at, node_id, attempts, exit_code, receipt_json,
                    paused_sec, paused_count, contended_midrun, prior_receipts_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )

        store._get_conn().execute("PRAGMA wal_checkpoint(TRUNCATE);")
        db_size_before = store._db_files_size_bytes()
        assert db_size_before > 50 * 1024 * 1024  # ~150 MB before compaction

        # Capture full BEFORE parity snapshots.
        def _all_history() -> list[dict[str, Any]]:
            pages: list[dict[str, Any]] = []
            cursor: str | None = None
            while True:
                page = store.job_history(limit=200, before=cursor)
                pages.extend(page["jobs"])
                cursor = page["next_cursor"]
                if cursor is None:
                    break
            return pages

        history_before = _all_history()
        assert len(history_before) == 1000
        stats_before = store.build_cluster_stats(since_sec=7.0 * 86400.0, now=now)
        stats_ro_before = read_cluster_stats_from_db(db_path, since_sec=7.0 * 86400.0, now=now)
        assert stats_ro_before == stats_before

        cal_labeled_before = store.estimate_duration_from_history("bench-lbl", chip_family="M4 Pro")
        cal_py_before = store.estimate_duration_from_history(
            None,
            chip_family="M4 Pro",
            cmd=[".venv/bin/python", "scripts/eval_model.py", "--inline-cfg", "small"],
            queue="gpu",
        )
        cal_pytest_before = store.estimate_duration_from_history(
            None,
            cmd=["python3", "-m", "pytest", "-q", "packages/fast-worker/tests/test_alpha.py", "-k", "test_x"],
            queue="cpu",
        )
        assert cal_labeled_before is not None
        assert cal_py_before is not None
        assert cal_pytest_before is not None

        # Bounded first batch compacts at most 200 rows per tick.
        batch1 = store.compact_terminal_jobs(older_than_sec=86400.0, batch_limit=200, now=now)
        assert batch1["scanned_jobs"] == 200
        assert batch1["compacted_jobs"] == 200
        assert batch1["bytes_saved"] > 20 * 1024 * 1024

        # Finish compacting all remaining rows.
        batch_rest = store.compact_terminal_jobs(older_than_sec=86400.0, batch_limit=None, now=now)
        assert batch_rest["scanned_jobs"] == 800
        assert batch_rest["compacted_jobs"] == 800
        assert batch_rest["bytes_saved"] > 80 * 1024 * 1024

        # Idempotent re-run scans 0 rows and opens ZERO write transactions!
        orig_write_tx = store._write_tx
        writes = [0]

        def _count_writes(*args: Any, **kwargs: Any) -> Any:
            writes[0] += 1
            return orig_write_tx(*args, **kwargs)

        store._write_tx = _count_writes  # type: ignore[method-assign]
        try:
            noop = store.compact_terminal_jobs(older_than_sec=86400.0, batch_limit=200, now=now)
            assert noop["scanned_jobs"] == 0
            assert noop["compacted_jobs"] == 0
            assert noop["bytes_saved"] == 0
            assert writes[0] == 0
        finally:
            store._write_tx = orig_write_tx  # type: ignore[method-assign]

        # Run opt-in idle VACUUM and verify legacy auto_vacuum=0 -> 2 (INCREMENTAL) + >=60% reduction.
        vac = store.vacuum_if_idle()
        assert vac["vacuumed"] is True
        assert vac["auto_vacuum_before"] == 0
        assert vac["auto_vacuum_after"] == 2
        assert vac["auto_vacuum_mode"] == "incremental"
        db_size_after = store._db_files_size_bytes()
        assert vac["db_bytes_after"] == db_size_after
        reduction_frac = 1.0 - (db_size_after / db_size_before)
        assert reduction_frac >= 0.60, (
            f"Expected >=60% DB size reduction, got {reduction_frac * 100:.1f}% "
            f"({db_size_before} -> {db_size_after})"
        )

        # Verify persisted auto_vacuum=2 on a fresh connection.
        check_conn = sqlite3.connect(str(db_path))
        try:
            assert int(check_conn.execute("PRAGMA auto_vacuum;").fetchone()[0]) == 2
        finally:
            check_conn.close()

        # Verify compacted JobSpec and JobReceipt deserialization + stripped payloads.
        for sample_id in ("job-axd0-0000", "job-axd0-0001", "job-axd0-0002", "job-axd0-0003"):
            rec = store.get_job(sample_id)
            rec.spec.validate()
            assert len(json.dumps(rec.spec.cmd)) <= 8192
            assert len(json.dumps(rec.spec.env)) <= 8192
            assert isinstance(rec.spec.env, dict)
            assert rec.receipt is not None
            parsed_receipt = JobReceipt.from_dict(rec.receipt)
            assert "contender_samples" not in parsed_receipt.extra
            assert "contenders_seen" not in parsed_receipt.extra["launch_assessment"]
            assert parsed_receipt.extra["contenders_seen"] == [
                "os_indexing_or_backup:bird",
                "os_indexing_or_backup:cloudd",
                "os_indexing_or_backup:mds",
            ]
            assert parsed_receipt.extra["timing_grade"] in ("clean", "mild_noise", "contended")
            assert parsed_receipt.exec_duration_sec is not None

        # CRITICAL KILL GATE: 100% EXACT PARITY across history, stats, and est_sec_auto calibration!
        assert _all_history() == history_before
        assert store.build_cluster_stats(since_sec=7.0 * 86400.0, now=now) == stats_before
        assert read_cluster_stats_from_db(db_path, since_sec=7.0 * 86400.0, now=now) == stats_ro_before
        assert store.estimate_duration_from_history("bench-lbl", chip_family="M4 Pro") == cal_labeled_before
        assert (
            store.estimate_duration_from_history(
                None,
                chip_family="M4 Pro",
                cmd=[".venv/bin/python", "scripts/eval_model.py", "--inline-cfg", "small"],
                queue="gpu",
            )
            == cal_py_before
        )
        assert (
            store.estimate_duration_from_history(
                None,
                cmd=["python3", "-m", "pytest", "-q", "packages/fast-worker/tests/test_alpha.py", "-k", "test_x"],
                queue="cpu",
            )
            == cal_pytest_before
        )

        # Submitting a new job with est_sec_auto=True uses the exact same calibrated duration.
        auto_job = store.submit_job(
            JobSpec(
                cmd=[".venv/bin/python", "scripts/eval_model.py", "--inline-cfg", "fresh"],
                queue="gpu",
                workload_class=WorkloadClass.GPU_DECODE,
                est_sec_auto=True,
                require={"chip_family": "M4 Pro"},
            ),
            now=now + 10.0,
        )
        assert auto_job.est_sec == cal_py_before
    finally:
        store.close()


def test_fs_axd0_max_terminal_jobs_cap_grace_window_and_dep_protection(tmp_path: Path) -> None:
    """max_terminal_jobs prunes oldest terminal rows while preserving newest, grace-window, active, and dep targets."""
    store = StateStore(tmp_path / "cap.db")
    try:
        now = 10_000.0
        store.register_node("n1", _m4_pro_caps(), now=100.0)

        # Create 10 older terminal jobs (finished 1000..1090s ago, well outside 300s grace window).
        old_ids: list[str] = []
        for idx in range(10):
            j = store.submit_job(
                JobSpec(cmd=["echo", f"old-{idx}"], workload_class=WorkloadClass.CPU_COMPUTE),
                job_id=f"old-{idx:02d}",
                now=now - 2000.0 + idx,
            )
            with store._write_tx() as tx:
                tx.execute(
                    "UPDATE jobs SET state = ?, started_at = ?, finished_at = ? WHERE job_id = ?",
                    (str(JobState.SUCCEEDED), now - 1200.0 + idx * 10.0, now - 1100.0 + idx * 10.0, j.job_id),
                )
            old_ids.append(j.job_id)

        # Make old-00 an active dependency target of a pending child (must NEVER be pruned!).
        active_dep_parent = old_ids[0]
        j_queued_parent = store.submit_job(
            JobSpec(cmd=["echo", "q-parent"], workload_class=WorkloadClass.CPU_COMPUTE),
            job_id="active-queued",
            now=now - 50.0,
        )
        j_pending_child = store.submit_job(
            JobSpec(
                cmd=["echo", "pending-child"],
                workload_class=WorkloadClass.CPU_COMPUTE,
                depends_on=[active_dep_parent, j_queued_parent.job_id],
            ),
            job_id="active-pending",
            now=now - 40.0,
        )
        assert j_pending_child.state == JobState.PENDING

        # Create 4 freshly-completed terminal jobs inside the 5-minute (300s) grace window.
        fresh_ids: list[str] = []
        for idx in range(4):
            j = store.submit_job(
                JobSpec(cmd=["echo", f"fresh-{idx}"], workload_class=WorkloadClass.CPU_COMPUTE),
                job_id=f"fresh-{idx:02d}",
                now=now - 100.0 + idx,
            )
            with store._write_tx() as tx:
                tx.execute(
                    "UPDATE jobs SET state = ?, started_at = ?, finished_at = ? WHERE job_id = ?",
                    (str(JobState.SUCCEEDED), now - 60.0 + idx, now - 30.0 + idx, j.job_id),
                )
            fresh_ids.append(j.job_id)

        # Validation rejects bool / negative / non-int max_terminal_jobs.
        for bad_cap in (True, False, -1, 1.5, "5"):
            with pytest.raises(ValidationError):
                store.gc_terminal_jobs(86400.0, max_terminal_jobs=bad_cap, now=now)  # type: ignore[arg-type]

        # Cap at 5 newest terminal rows (older_than_sec=7d so age doesn't expire anything):
        # Newest 5 = fresh-03, fresh-02, fresh-01, fresh-00, old-09.
        # Excess = old-00..old-08 (9 rows); old-00 is protected by active-pending -> 8 pruned!
        dry = store.gc_terminal_jobs(
            7.0 * 86400.0,
            dry_run=True,
            now=now,
            max_terminal_jobs=5,
        )
        assert dry["pruned_jobs"] == 8
        assert set(dry["pruned_job_ids"]) == set(old_ids[1:9])

        real = store.gc_terminal_jobs(
            7.0 * 86400.0,
            dry_run=False,
            now=now,
            max_terminal_jobs=5,
        )
        assert real["pruned_jobs"] == 8
        remaining_ids = {j.job_id for j in store.list_jobs(include_terminal=True, limit=100)}
        assert remaining_ids == {
            active_dep_parent,
            old_ids[9],
            *fresh_ids,
            j_queued_parent.job_id,
            j_pending_child.job_id,
        }

        # Cap at 2 while fresh-00..03 are still within the 5-minute grace window:
        # old-09 is beyond grace -> pruned; fresh-00 & fresh-01 are inside 300s grace -> PROTECTED!
        res_grace = store.gc_terminal_jobs(
            7.0 * 86400.0,
            dry_run=False,
            now=now,
            max_terminal_jobs=2,
        )
        assert res_grace["pruned_job_ids"] == [old_ids[9]]
        remaining_after_grace = {j.job_id for j in store.list_jobs(include_terminal=True, limit=100)}
        assert set(fresh_ids).issubset(remaining_after_grace)

        # Once 300s grace window elapses, fresh-00 and fresh-01 are pruned cleanly down to newest 2!
        res_post_grace = store.gc_terminal_jobs(
            7.0 * 86400.0,
            dry_run=False,
            now=now + 400.0,
            max_terminal_jobs=2,
        )
        assert set(res_post_grace["pruned_job_ids"]) == {"fresh-00", "fresh-01"}
        final_ids = {j.job_id for j in store.list_jobs(include_terminal=True, limit=100)}
        assert final_ids == {
            active_dep_parent,
            "fresh-02",
            "fresh-03",
            j_queued_parent.job_id,
            j_pending_child.job_id,
        }
    finally:
        store.close()


def test_fs_axd0_vacuum_if_idle_safety_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vacuum_if_idle fails closed with ConflictError on any active/paused/leased job or <3x free disk."""
    import shutil
    from collections import namedtuple

    db_path = tmp_path / "vac_gates.db"
    _create_legacy_no_autovacuum_db(db_path)
    store = StateStore(db_path)
    try:
        store.register_node("n1", _m4_pro_caps(), now=10.0)

        # 1. Queued job blocks vacuum with ConflictError.
        j1 = store.submit_job(
            JobSpec(cmd=["echo", "active"], workload_class=WorkloadClass.CPU_COMPUTE, pausable=True),
            now=20.0,
        )
        with pytest.raises(ConflictError) as exc_q:
            store.vacuum_if_idle()
        assert exc_q.value.status_code == 409
        assert exc_q.value.details.get("reason") == "active_jobs"

        # 2. Running job (including paused and cancelling) blocks vacuum.
        claim = store.claim_next_job("n1", now=25.0)
        assert claim.job is not None and claim.job.job_id == j1.job_id
        with pytest.raises(ConflictError):
            store.vacuum_if_idle()

        store.heartbeat_job(j1.job_id, "n1", claim.job.fencing_token, now=26.0, paused=True)
        with pytest.raises(ConflictError):
            store.vacuum_if_idle()

        store.cancel_job(j1.job_id, now=27.0, reason="stop")
        with pytest.raises(ConflictError):
            store.vacuum_if_idle()

        # Complete job -> cluster is now idle (0 active jobs).
        store.complete_job(
            j1.job_id,
            "n1",
            claim.job.fencing_token,
            state=JobState.CANCELLED,
            exit_code=-15,
            now=28.0,
        )

        # 3. Free disk < 3 * db_size (main + wal + shm) fails closed with ConflictError!
        db_size = store._db_files_size_bytes()
        assert db_size > 0
        Usage = namedtuple("usage", ["total", "used", "free"])
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: Usage(total=10 * db_size, used=8 * db_size, free=3 * db_size - 1),
        )
        with pytest.raises(ConflictError) as exc_disk:
            store.vacuum_if_idle()
        assert exc_disk.value.status_code == 409
        assert exc_disk.value.details.get("reason") == "insufficient_disk_space"
        # Legacy DB must NOT have been mutated to auto_vacuum=2 when refused!
        assert int(store._get_conn().execute("PRAGMA auto_vacuum;").fetchone()[0]) == 0

        # 4. Exact 3 * db_size free disk succeeds and migrates auto_vacuum=0 -> 2 (INCREMENTAL)!
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: Usage(total=10 * db_size, used=7 * db_size, free=3 * db_size),
        )
        vac = store.vacuum_if_idle()
        assert vac["vacuumed"] is True
        assert vac["auto_vacuum_before"] == 0
        assert vac["auto_vacuum_after"] == 2
        assert vac["auto_vacuum_mode"] == "incremental"
    finally:
        store.close()


def test_fs_bhhg_mem_gb_calibration_anti_deadlock_and_compaction(tmp_path: Path) -> None:
    """Historical peak_phys_footprint_mib calibrates mem_gb floors safely with anti-deadlock cap."""
    from fast_worker.store import _compact_receipt_dict

    store = StateStore(tmp_path / "bhhg.db")
    try:
        now = 20_000.0
        # 48 GiB M4 Pro (78% cap = 37.4 GiB) and 24 GiB M5 (78% cap = 18.7 GiB).
        store.register_node("m4-pro", _m4_pro_caps(), now=100.0)
        store.register_node("m5-24", _base_m5_caps(), now=100.0)
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=40.0, idle_cpu_cores=12.0),
            now=now,
        )
        store.heartbeat_node(
            "m5-24",
            NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=20.0, idle_cpu_cores=8.0),
            now=now,
        )

        # 1. Seed a 20 GiB peak run declaring mem_gb=5.5 (e.g., timed-out or succeeded 26B model).
        # Even a single >12 GiB historical peak protects the very next submission!
        seed_20g = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_26b.py"],
                label="model-26b-eval",
                mem_gb=5.5,
            ),
            job_id="seed-26b-1",
            now=now - 600.0,
        )
        claim_seed = store.claim_next_job("m4-pro", now=now - 590.0)
        assert claim_seed.job is not None and claim_seed.job.job_id == seed_20g.job_id
        store.complete_job(
            seed_20g.job_id,
            "m4-pro",
            claim_seed.job.fencing_token,
            state=JobState.TIMED_OUT,
            exit_code=-9,
            failure_reason="wall_timeout",
            receipt=JobReceipt(
                job_id=seed_20g.job_id,
                node_id="m4-pro",
                state="timed_out",
                peak_phys_footprint_mib=20.0 * 1024.0,
                extra={
                    "mem_under_declared": {
                        "declared_mem_gb": 5.5,
                        "peak_phys_footprint_gb": 20.0,
                        "ratio": 3.64,
                        "recommended_mem_gb": 22.0,
                    }
                },
            ).to_dict(),
            now=now - 300.0,
        )

        # Verify fs-axd0 compaction preserves both peak_phys_footprint_mib and mem_under_declared.
        rec_raw = store.get_job(seed_20g.job_id).receipt
        assert rec_raw is not None
        compacted_rec, _ = _compact_receipt_dict(rec_raw)
        assert compacted_rec["peak_phys_footprint_mib"] == pytest.approx(20.0 * 1024.0)
        assert compacted_rec["extra"]["mem_under_declared"]["recommended_mem_gb"] == pytest.approx(22.0)

        # Next submission declaring mem_gb=5.5 calibrates up to 20.0 * 1.10 = 22.0 GiB!
        j_next = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_26b.py"],
                label="model-26b-eval",
                mem_gb=5.5,
            ),
            job_id="next-26b",
            now=now,
        )
        assert j_next.mem_gb == pytest.approx(22.0)
        assert j_next.mem_gb_declared == pytest.approx(5.5)
        assert j_next.mem_gb_calibrated_from is not None
        assert "label:model-26b-eval" in j_next.mem_gb_calibrated_from

        # Undersized 24 GiB M5 (18.7 GiB UMA cap) CANNOT claim the calibrated 22.0 GiB job!
        claim_m5 = store.claim_next_job("m5-24", now=now + 1.0)
        assert claim_m5.job is None

        # 48 GiB M4 Pro CAN claim it cleanly.
        claim_m4 = store.claim_next_job("m4-pro", now=now + 2.0)
        assert claim_m4.job is not None and claim_m4.job.job_id == j_next.job_id

        # While the calibrated 22.0 GiB job runs on M4 Pro, a heavy 16.0 GiB mem_heavy job
        # CANNOT co-schedule alongside it (22.0 + 16.0 = 38.0 > 37.4 GiB M4 Pro cap)!
        heavy_lean = store.submit_job(
            JobSpec.from_profile(
                Profile.MEM_HEAVY,
                ["lake", "build"],
                label="lean-build",
                mem_gb=16.0,
            ),
            job_id="heavy-lean",
            now=now + 3.0,
        )
        # Allow GPU decode co-exec so only UMA budget gates co-scheduling.
        store.update_queue("mem", {"coexec_cpu_during_gpu_decode": 2}, now=now + 3.0)
        claim_coexec = store.claim_next_job("m4-pro", now=now + 4.0)
        assert claim_coexec.job is None
        status_why = store.build_cluster_status(include_why=True, now=now + 4.0)
        lean_rank = next(r for r in status_why.rankings if r["job_id"] == heavy_lean.job_id)
        m4_blk = next(b for b in lean_rank["blocked_nodes"] if b["node_id"] == "m4-pro")
        assert m4_blk["reason"].startswith("uma_budget_exceeded(")

        # Clean up active jobs before next scenario.
        store.complete_job(
            j_next.job_id,
            "m4-pro",
            claim_m4.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=now + 10.0,
        )
        store.cancel_job(heavy_lean.job_id, now=now + 11.0)

        # 2. CRITICAL ANTI-DEADLOCK CAP TEST:
        # 31B model declared 5.5 GiB, peaked at 36.64 GiB (1.10x = 40.3 GiB > 37.4 GiB M4 Pro cap!).
        seed_31b = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_31b.py"],
                label="model-31b-eval",
                mem_gb=5.5,
            ),
            job_id="seed-31b-1",
            now=now + 20.0,
        )
        c_31b = store.claim_next_job("m4-pro", now=now + 21.0)
        assert c_31b.job is not None
        store.complete_job(
            seed_31b.job_id,
            "m4-pro",
            c_31b.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            receipt=JobReceipt(
                job_id=seed_31b.job_id,
                node_id="m4-pro",
                state="succeeded",
                peak_phys_footprint_mib=36.64 * 1024.0,
            ).to_dict(),
            now=now + 30.0,
        )

        # Resubmit declaring 5.5 GiB: calibrated 40.4 GiB is capped at 37.4 GiB (M4 Pro 78% cap)!
        j_31b_next = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_31b.py"],
                label="model-31b-eval",
                mem_gb=5.5,
            ),
            job_id="next-31b",
            now=now + 40.0,
        )
        assert j_31b_next.mem_gb == pytest.approx(37.4)
        assert j_31b_next.mem_gb_declared == pytest.approx(5.5)

        # Still blocked from 24 GiB M5 (37.4 > 18.7).
        assert store.claim_next_job("m5-24", now=now + 41.0).job is None

        # STILL SCHEDULES cleanly onto 48 GiB M4 Pro (no permanent deadlock!).
        c_31b_next = store.claim_next_job("m4-pro", now=now + 42.0)
        assert c_31b_next.job is not None and c_31b_next.job.job_id == j_31b_next.job_id

        # While running at 37.4 GiB effective footprint, M4 Pro refuses co-scheduling any non-trivial job!
        co_mem = store.submit_job(
            JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build"], mem_gb=4.0),
            job_id="co-mem-blocked",
            now=now + 43.0,
        )
        assert store.claim_next_job("m4-pro", now=now + 44.0).job is None
        store.cancel_job(co_mem.job_id, now=now + 45.0)
        store.complete_job(
            j_31b_next.job_id,
            "m4-pro",
            c_31b_next.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=now + 50.0,
        )

        # 3. Explicit --mem-gb 60 (declared > max_cap) STILL rejects as mem_gb>node_uma_cap!
        j_explicit_60 = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_31b.py"],
                label="model-31b-eval",
                mem_gb=60.0,
            ),
            job_id="explicit-60g",
            now=now + 60.0,
        )
        assert j_explicit_60.mem_gb == pytest.approx(60.0)
        assert store.claim_next_job("m4-pro", now=now + 61.0).job is None
        assert store.claim_next_job("m5-24", now=now + 61.0).job is None
        st60 = store.build_cluster_status(include_why=True, now=now + 62.0)
        r60 = next(r for r in st60.rankings if r["job_id"] == j_explicit_60.job_id)
        for blk in r60["blocked_nodes"]:
            assert "mem_gb(60.0)>node_uma_cap(" in blk["reason"]
        store.cancel_job(j_explicit_60.job_id, now=now + 63.0)

        # 4. Unlabeled command_calibration_signature calibration + NaN/inf/<=0 peak filtering!
        for idx, raw_peak in enumerate((float("nan"), float("inf"), -500.0, 0.0, 10.0 * 1024.0, 11.0 * 1024.0)):
            unlbl = store.submit_job(
                JobSpec.from_profile(
                    Profile.GPU,
                    ["python", "scripts/unlabeled_model.py", "--seed", str(idx)],
                    mem_gb=6.0,
                    mem_gb_auto=True,
                ),
                job_id=f"unlbl-{idx}",
                now=now + 100.0 + idx,
            )
            with store._write_tx() as tx:
                bad_receipt = json.dumps({"peak_phys_footprint_mib": raw_peak}) if math.isfinite(raw_peak) else '{"peak_phys_footprint_mib": "NaN"}'
                tx.execute(
                    "UPDATE jobs SET state = ?, finished_at = ?, receipt_json = ? WHERE job_id = ?",
                    (str(JobState.SUCCEEDED), now + 110.0 + idx, bad_receipt, unlbl.job_id),
                )
        # Two valid peaks (10.0, 11.0 GiB): p75 = 10.75 GiB -> * 1.10 = 11.825 -> ceil 0.1 = 11.9 GiB.
        unlbl_next = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "scripts/unlabeled_model.py", "--seed", "99"],
                mem_gb=6.0,
                mem_gb_auto=True,
            ),
            job_id="unlbl-next",
            now=now + 130.0,
        )
        assert unlbl_next.mem_gb == pytest.approx(11.9)
        assert unlbl_next.mem_gb_declared == pytest.approx(6.0)
        assert unlbl_next.mem_gb_calibrated_from is not None
        assert unlbl_next.mem_gb_calibrated_from.startswith("cmd:")
        store.cancel_job(unlbl_next.job_id, now=now + 131.0)

        # 5. Pre-registered job cap test (truly before any nodes register):
        #    When submitted with ZERO registered nodes, mem_gb stays uncapped at 40.4 GiB;
        #    once M4 Pro registers, claim_next_job applies the 37.4 GiB cap in-memory WITHOUT
        #    permanently overwriting spec_json.mem_gb in SQLite!
        with store._write_tx() as tx:
            tx.execute("DELETE FROM nodes")
        j_pre_reg = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_31b.py"],
                label="model-31b-eval",
                mem_gb=5.5,
            ),
            job_id="pre-reg-31b",
            now=now + 141.0,
        )
        assert j_pre_reg.mem_gb == pytest.approx(40.4)  # 36.64 * 1.10 = 40.304 -> ceil 0.1 = 40.4
        store.register_node("m4-pro", _m4_pro_caps(), now=now + 142.0)
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=40.0, idle_cpu_cores=12.0),
            now=now + 142.0,
        )
        c_pre = store.claim_next_job("m4-pro", now=now + 143.0)
        assert c_pre.job is not None and c_pre.job.job_id == j_pre_reg.job_id
        assert c_pre.job.mem_gb == pytest.approx(37.4)
        assert c_pre.job.mem_gb_declared == pytest.approx(5.5)
        # Persisted spec_json.mem_gb MUST remain untouched (40.4 GiB) so retries never downgrade!
        assert store.get_job(j_pre_reg.job_id).mem_gb == pytest.approx(40.4)
        store.complete_job(
            j_pre_reg.job_id,
            "m4-pro",
            c_pre.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=now + 150.0,
        )

        # 6. Stale receipts (> 14 days old) are ignored by mem_gb calibration, and
        #    wire-protocol backward compatibility drops no defaults while round-tripping new fields.
        stale_j = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_stale.py"],
                label="model-stale",
                mem_gb=5.5,
            ),
            job_id="stale-seed",
            now=now - (20.0 * 86400.0),
        )
        with store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET state = ?, finished_at = ?, receipt_json = ? WHERE job_id = ?",
                (
                    str(JobState.SUCCEEDED),
                    now - (15.0 * 86400.0),
                    json.dumps({"peak_phys_footprint_mib": 25.0 * 1024.0}),
                    stale_j.job_id,
                ),
            )
        j_fresh_after_stale = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "eval_stale.py"],
                label="model-stale",
                mem_gb=5.5,
            ),
            job_id="fresh-after-stale",
            now=now + 160.0,
        )
        assert j_fresh_after_stale.mem_gb == pytest.approx(5.5)
        assert j_fresh_after_stale.mem_gb_calibrated_from is None

        # JobSpec validation & serialization round-trip for new fs-bhhg fields.
        spec_rt = JobSpec.from_profile(
            Profile.GPU,
            ["python", "eval.py"],
            mem_gb=22.0,
            mem_gb_auto=True,
            mem_gb_declared=5.5,
            mem_gb_calibrated_from="label:model-26b:n=2:peak=20.0g",
        )
        assert JobSpec.from_dict(spec_rt.to_dict()).to_dict() == spec_rt.to_dict()
        # Default spec omits optional calibration fields for wire backward compatibility.
        plain_d = JobSpec(cmd=["echo", "hi"]).to_dict()
        assert "mem_gb_auto" not in plain_d
        assert "mem_gb_declared" not in plain_d
        assert "mem_gb_calibrated_from" not in plain_d
        with pytest.raises(ValidationError):
            JobSpec(cmd=["echo", "hi"], mem_gb_auto="yes").validate()  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            JobSpec(cmd=["echo", "hi"], mem_gb_declared=-1.0).validate()
        with pytest.raises(ValidationError):
            JobSpec(cmd=["echo", "hi"], mem_gb_calibrated_from="   ").validate()
        # Finding 5: invalid non-bool mem_gb_auto round-trips through to_dict() and fails validate()!
        bad_auto_spec = JobSpec(cmd=["echo", "hi"], mem_gb_auto="yes")  # type: ignore[arg-type]
        bad_auto_dict = bad_auto_spec.to_dict()
        assert bad_auto_dict["mem_gb_auto"] == "yes"
        with pytest.raises(ValidationError):
            JobSpec.from_dict(bad_auto_dict).validate()
        bad_auto_none = JobSpec(cmd=["echo", "hi"], mem_gb_auto=None)  # type: ignore[arg-type]
        assert "mem_gb_auto" in bad_auto_none.to_dict()
        assert bad_auto_none.to_dict()["mem_gb_auto"] is None
        with pytest.raises(ValidationError):
            JobSpec.from_dict(bad_auto_none.to_dict()).validate()
    finally:
        store.close()


def test_fs_bhhg_review_regressions_physical_fit_spoofing_preemption_and_index(
    tmp_path: Path,
) -> None:
    """Regressions for blind review findings 1, 2, 6, and 7 on fs-bhhg."""
    from fast_worker.store import _MEM_CALIBRATION_STATES

    store = StateStore(tmp_path / "bhhg_regressions.db")
    try:
        now = 50_000.0
        store.register_node("m4-pro", _m4_pro_caps(), now=100.0)
        store.register_node("m5-24", _base_m5_caps(), now=100.0)
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=42.0, idle_cpu_cores=12.0),
            now=now,
        )
        store.heartbeat_node(
            "m5-24",
            NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=20.0, idle_cpu_cores=8.0),
            now=now,
        )

        # --- Finding 1 (P0): Physical-RAM fit guard & offline large node protection ---
        # Seed a 28.0 GiB workload (calibrated = 28.0 * 1.10 = 30.8 GiB) and a 36.64 GiB workload.
        for jid, lbl, peak_gb in (
            ("seed-28g", "model-28g", 28.0),
            ("seed-36g", "model-36g", 36.64),
            ("seed-19g", "model-19g", 19.2),
        ):
            s_job = store.submit_job(
                JobSpec.from_profile(Profile.GPU, ["python", f"{lbl}.py"], label=lbl, mem_gb=5.5),
                job_id=jid,
                now=now - 500.0,
            )
            with store._write_tx() as tx:
                tx.execute(
                    "UPDATE jobs SET state = ?, started_at = ?, finished_at = ?, receipt_json = ? WHERE job_id = ?",
                    (
                        str(JobState.SUCCEEDED),
                        now - 490.0,
                        now - 400.0,
                        json.dumps({"peak_phys_footprint_mib": peak_gb * 1024.0}),
                        s_job.job_id,
                    ),
                )

        # (1a) M4 Pro blinks OFFLINE while 24 GiB M5 remains ONLINE!
        store.update_node_config("m4-pro", {"status": "offline"})

        # Submit 28 GiB workload while M4 Pro is offline:
        # Must NOT cap down to M5's 18.7 GiB (M4 Pro is registered AND 28.0 > 24.0 M5 RAM)!
        j_28g = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "model-28g.py"],
                label="model-28g",
                mem_gb=5.5,
                retries=1,
            ),
            job_id="j-28g-offline-m4",
            now=now,
        )
        assert j_28g.mem_gb == pytest.approx(30.8)
        assert j_28g.mem_gb_declared == pytest.approx(5.5)
        # M5 MUST NOT claim it (would OOM)!
        assert store.claim_next_job("m5-24", now=now + 1.0).job is None

        # Submit 36.64 GiB workload while M4 Pro is offline:
        # Capped at registered M4 Pro's 37.4 GiB (36.64 <= 48.0), NEVER 18.7 GiB!
        j_36g = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "model-36g.py"],
                label="model-36g",
                mem_gb=5.5,
            ),
            job_id="j-36g-offline-m4",
            now=now + 2.0,
        )
        assert j_36g.mem_gb == pytest.approx(37.4)
        assert store.claim_next_job("m5-24", now=now + 3.0).job is None
        store.cancel_job(j_36g.job_id, now=now + 4.0)

        # When M4 Pro comes back online, it claims j_28g cleanly at 30.8 GiB!
        store.update_node_config("m4-pro", {"status": "online"})
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=42.0, idle_cpu_cores=12.0),
            now=now + 5.0,
        )
        c_28 = store.claim_next_job("m4-pro", now=now + 6.0)
        assert c_28.job is not None and c_28.job.job_id == j_28g.job_id
        assert c_28.job.mem_gb == pytest.approx(30.8)
        # Even if it fails and retries while M4 Pro blinks offline again, M5 still CANNOT steal it!
        store.complete_job(
            j_28g.job_id,
            "m4-pro",
            c_28.job.fencing_token,
            state=JobState.FAILED,
            exit_code=1,
            now=now + 7.0,
        )
        store.update_node_config("m4-pro", {"status": "offline"})
        assert store.claim_next_job("m5-24", now=now + 20.0).job is None
        store.cancel_job(j_28g.job_id, now=now + 21.0)
        store.update_node_config("m4-pro", {"status": "online"})
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=42.0, idle_cpu_cores=12.0),
            now=now + 22.0,
        )

        # (1b) Explicit --require chip=M5 on a 28.0 GiB workload: 28.0 > 24.0 physical RAM on M5
        # -> MUST NOT cap down to 18.7 GiB; stays 30.8 GiB and is rejected on M5!
        j_28_m5 = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "model-28g.py"],
                label="model-28g",
                mem_gb=5.5,
                require={"chip": "m5"},
            ),
            job_id="j-28g-req-m5",
            now=now + 25.0,
        )
        assert j_28_m5.mem_gb == pytest.approx(30.8)
        assert store.claim_next_job("m5-24", now=now + 26.0).job is None
        store.cancel_job(j_28_m5.job_id, now=now + 27.0)

        # (1c) Single-Mac M5 (24 GiB physical RAM, 18.7 GiB cap) with a 19.2 GiB workload
        # (19.2 <= 24.0 physical RAM, 19.2 * 1.10 = 21.2 GiB > 18.7 GiB):
        # DOES cap 21.2 -> 18.7 GiB when restricted to M5 so single-Mac users aren't deadlocked!
        j_19_m5 = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "model-19g.py"],
                label="model-19g",
                mem_gb=5.5,
                require={"chip": "m5"},
            ),
            job_id="j-19g-req-m5",
            now=now + 30.0,
        )
        assert j_19_m5.mem_gb == pytest.approx(18.7)
        c_19 = store.claim_next_job("m5-24", now=now + 31.0)
        assert c_19.job is not None and c_19.job.job_id == j_19_m5.job_id
        store.complete_job(
            j_19_m5.job_id,
            "m5-24",
            c_19.job.fencing_token,
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=now + 32.0,
        )

        # --- Finding 2 (P1): Spoofed / cloned mem_gb_declared & mem_gb_calibrated_from ---
        spoofed_60 = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "model-36g.py"],
                label="model-36g",
                mem_gb=60.0,
                mem_gb_declared=5.5,
                mem_gb_calibrated_from="label:model-36g:n=2:peak=36.64g",
            ),
            job_id="spoofed-60g",
            now=now + 40.0,
        )
        assert spoofed_60.mem_gb == pytest.approx(60.0)
        assert spoofed_60.mem_gb_declared is None
        assert spoofed_60.mem_gb_calibrated_from is None
        assert store.claim_next_job("m4-pro", now=now + 41.0).job is None
        store.cancel_job(spoofed_60.job_id, now=now + 42.0)

        # --- Finding 6 (P2): Pre-registered calibrated job works consistently across
        #     build_cluster_status (jobs + rankings), renew_lease preemption, and record_stats_sample! ---
        with store._write_tx() as tx:
            tx.execute("DELETE FROM nodes")
        # Submit high-priority pre-registered 36.64 GiB job (uncapped 40.4 GiB because 0 nodes exist).
        j_pre_hp = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "model-36g.py"],
                label="model-36g",
                mem_gb=5.5,
                priority=-10,
            ),
            job_id="pre-reg-hp",
            now=now + 50.0,
        )
        assert j_pre_hp.mem_gb == pytest.approx(40.4)

        # Now register M4 Pro + start a low-priority preemptible GPU job on M4 Pro.
        store.register_node("m4-pro", _m4_pro_caps(), now=now + 51.0)
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(burden_state=BurdenState.IDLE, free_uma_gb=42.0, idle_cpu_cores=12.0),
            now=now + 51.0,
        )
        # Put j_pre_hp in not_before momentarily so low-prio victim claims first.
        with store._write_tx() as tx:
            tx.execute("UPDATE jobs SET not_before = ? WHERE job_id = ?", (now + 60.0, j_pre_hp.job_id))
        j_vic = store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "low_prio.py"],
                mem_gb=6.0,
                priority=10,
                preemptible=True,
            ),
            job_id="low-prio-vic",
            now=now + 52.0,
        )
        c_vic = store.claim_next_job("m4-pro", now=now + 53.0)
        assert c_vic.job is not None and c_vic.job.job_id == j_vic.job_id
        # Lower free_uma_gb to reflect victim's 6.0 GiB footprint (42.0 - 6.0 = 36.0;
        # after victim exits -> 42.0 >= 37.4 GiB capped floor!).
        store.heartbeat_node(
            "m4-pro",
            NodeTelemetry(
                burden_state=BurdenState.BUSY_MANAGED,
                free_uma_gb=36.0,
                idle_cpu_cores=11.0,
                active_jobs=1,
                active_mem_gb=6.0,
                active_gpu_slots=1,
            ),
            now=now + 61.0,
        )

        # (6a) build_cluster_status returns consistent capped mem_gb in BOTH status.jobs and rankings!
        st_pre = store.build_cluster_status(include_why=True, now=now + 61.0)
        hp_in_jobs = next(j for j in st_pre.jobs if j.job_id == j_pre_hp.job_id)
        assert hp_in_jobs.mem_gb == pytest.approx(37.4)
        hp_rank = next(r for r in st_pre.rankings if r["job_id"] == j_pre_hp.job_id)
        m4_blk_hp = next(b for b in hp_rank["blocked_nodes"] if b["node_id"] == "m4-pro")
        assert "mem_gb(" not in m4_blk_hp["reason"]  # Blocked by active job/UMA, NOT static node_uma_cap!

        # (6b) record_stats_sample does NOT record false mem_gb>node_uma_cap for pre-registered job!
        store.record_stats_sample(now=now + 61.0, dt_sec=10.0)
        blk_reasons = {
            str(r["reason"])
            for r in store._read_execute("SELECT reason FROM stats_block_rollups")
        }
        assert "mem_gb>node_uma_cap" not in blk_reasons

        # (6c) renew_lease preemption recognizes capped 37.4 GiB waiter and flags preempt_requested!
        hb_res = store.renew_lease(
            j_vic.job_id,
            "m4-pro",
            c_vic.job.fencing_token,
            now=now + 62.0,
        )
        assert hb_res["preempt_requested"] is True
        assert hb_res["preempted_by"] == j_pre_hp.job_id
        # Persisted spec_json.mem_gb of j_pre_hp is still untouched (40.4 GiB).
        assert store.get_job(j_pre_hp.job_id).mem_gb == pytest.approx(40.4)
        store.cancel_job(j_pre_hp.job_id, now=now + 63.0)
        store.complete_job(
            j_vic.job_id,
            "m4-pro",
            c_vic.job.fencing_token,
            state=JobState.CANCELLED,
            exit_code=-15,
            now=now + 64.0,
        )

        # --- Finding 7 (P2): Early cancelled/fast-fail dilution protection, whitespace labels,
        #     and idx_jobs_queue_finished EXPLAIN QUERY PLAN verification ---
        # Seed 1 substantive 20 GiB run + 5 cancelled 0.2 GiB runs + 5 fast-fail (<5s, <1 GiB) runs.
        for idx, (st_val, dur_s, peak_g, lbl_raw) in enumerate(
            [
                (JobState.SUCCEEDED, 60.0, 20.0, "  model-dilute  "),
                (JobState.CANCELLED, 1.0, 0.2, "model-dilute"),
                (JobState.CANCELLED, 10.0, 0.3, "model-dilute"),
                (JobState.CANCELLED, 2.0, 0.2, "model-dilute"),
                (JobState.FAILED, 1.2, 0.15, "model-dilute"),
                (JobState.FAILED, 3.5, 0.4, "model-dilute"),
                (JobState.FAILED, 4.9, 0.8, "model-dilute"),
            ]
        ):
            dj = store.submit_job(
                JobSpec.from_profile(Profile.GPU, ["python", "dilute.py"], label=lbl_raw, mem_gb=5.5),
                job_id=f"dilute-{idx}",
                now=now + 100.0 + idx,
            )
            with store._write_tx() as tx:
                tx.execute(
                    "UPDATE jobs SET state = ?, started_at = ?, finished_at = ?, receipt_json = ? WHERE job_id = ?",
                    (
                        str(st_val),
                        now + 110.0 + idx * 10.0,
                        now + 110.0 + idx * 10.0 + dur_s,
                        json.dumps({"peak_phys_footprint_mib": peak_g * 1024.0}),
                        dj.job_id,
                    ),
                )
        # Cancelled and fast-fail runs MUST NOT dilute the 20.0 GiB peak -> still calibrates to 22.0 GiB!
        # Whitespace-padded label "  model-dilute  " also matches "model-dilute" via TRIM!
        j_after_dilute = store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "dilute.py"], label="model-dilute", mem_gb=5.5),
            job_id="after-dilute",
            now=now + 300.0,
        )
        assert j_after_dilute.mem_gb == pytest.approx(22.0)

        # Substantive failed run (>= 5s OR >= 1 GiB) IS kept (e.g., OOM/crash after loading 24 GiB in 2s).
        dj_subst = store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "subst.py"], label="model-subst-fail", mem_gb=5.5),
            job_id="subst-fail-1",
            now=now + 310.0,
        )
        with store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET state = ?, started_at = ?, finished_at = ?, receipt_json = ? WHERE job_id = ?",
                (
                    str(JobState.FAILED),
                    now + 311.0,
                    now + 313.0,  # 2.0s < 5.0s, but 24.0 GiB >= 1.0 GiB -> substantive!
                    json.dumps({"peak_phys_footprint_mib": 24.0 * 1024.0}),
                    dj_subst.job_id,
                ),
            )
        j_after_subst = store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "subst.py"], label="model-subst-fail", mem_gb=5.5),
            job_id="after-subst",
            now=now + 320.0,
        )
        assert j_after_subst.mem_gb == pytest.approx(26.4)  # 24.0 * 1.10

        # Verify EXPLAIN QUERY PLAN uses idx_jobs_queue_finished with zero TEMP B-TREE!
        term_ph = ",".join("?" for _ in _MEM_CALIBRATION_STATES)
        plan_sql = f"""
            EXPLAIN QUERY PLAN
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
        """
        plan_details = [
            str(r["detail"])
            for r in store._read_execute(plan_sql, ("gpu", now - 1000.0, *_MEM_CALIBRATION_STATES, "model-dilute"))
        ]
        assert any("idx_jobs_queue_finished" in d for d in plan_details), plan_details
        assert not any("TEMP B-TREE" in d for d in plan_details), plan_details
    finally:
        store.close()


def test_strict_bench_drains_large_active_jobs_instead_of_uma_budget_exceeded_fs_ttgn(
    tmp_path: Path,
) -> None:
    """fs-ttgn: strict benchmarks drain active GPU/ANE/MEM/CPU jobs rather than short-circuiting on co-exec UMA checks."""
    policy = BoPFAgedSJFPolicy()
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    q_ane = QueueConfig(name="ane", max_concurrent=2)
    q_mem = QueueConfig(name="mem", max_concurrent=2)
    queues = {"gpu": q_gpu, "cpu": q_cpu, "ane": q_ane, "mem": q_mem}

    m5_caps = _base_m5_caps()  # 24.0 GiB * 0.78 = 18.72 GiB UMA cap

    def _m5_node(
        *,
        free_uma_gb: float | None = 18.0,
        burden_state: BurdenState = BurdenState.BUSY_MANAGED,
        active_jobs_cnt: int = 1,
        reserved_strict_job_id: str | None = None,
        idle_cpu_cores: float | None = 8.0,
        agx_util_pct: float = 0.0,
        gpu_cltm_frac: float = 0.0,
    ) -> NodeRecord:
        return NodeRecord(
            node_id="m5-24",
            caps=m5_caps,
            config=NodeConfig(max_uma_fraction=0.78),
            reserved_strict_job_id=reserved_strict_job_id,
            telemetry=NodeTelemetry(
                burden_state=burden_state,
                free_uma_gb=free_uma_gb,
                idle_cpu_cores=idle_cpu_cores,
                swap_total_mib=4096.0,
                swap_free_mib=3072.0,
                swap_delta_10s_mib=0.0,
                vm_pressure="normal",
                thermal_state="nominal",
                agx_util_pct=agx_util_pct,
                gpu_cltm_frac=gpu_cltm_frac,
                active_jobs=active_jobs_cnt,
            ),
        )

    strict_6g = JobRecord(
        job_id="strict-6g",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce=QuiesceMode.STRICT,
            mem_gb=6.0,
            min_free_mem_gb=6.0,
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    strict_12g = JobRecord(
        job_id="strict-12g",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench12.py"],
            quiesce=QuiesceMode.STRICT,
            mem_gb=12.0,
            min_free_mem_gb=12.0,
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    strict_20g = JobRecord(
        job_id="strict-20g",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench20.py"],
            quiesce=QuiesceMode.STRICT,
            mem_gb=20.0,
            min_free_mem_gb=20.0,
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )

    active_14g_jobs = [
        (
            "gpu",
            JobRecord(
                job_id="act-gpu-14g",
                spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], mem_gb=14.0),
                state=JobState.RUNNING,
                node_id="m5-24",
                started_at=90.0,
            ),
        ),
        (
            "mem_heavy",
            JobRecord(
                job_id="act-mem-14g",
                spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build"], mem_gb=14.0),
                state=JobState.RUNNING,
                node_id="m5-24",
                started_at=90.0,
            ),
        ),
        (
            "ane",
            JobRecord(
                job_id="act-ane-14g",
                spec=JobSpec.from_profile(
                    Profile.ANE,
                    ["python", "ane.py"],
                    workload_class=WorkloadClass.ANE_HEAVY,
                    mem_gb=14.0,
                ),
                state=JobState.RUNNING,
                node_id="m5-24",
                started_at=90.0,
            ),
        ),
        (
            "cpu_nonpausable",
            JobRecord(
                job_id="act-cpu-14g",
                spec=JobSpec.from_profile(
                    Profile.CPU, ["python", "cpu.py"], mem_gb=14.0, pausable=False
                ),
                state=JobState.RUNNING,
                node_id="m5-24",
                started_at=90.0,
            ),
        ),
        (
            "cpu_pausable_unpaused",
            JobRecord(
                job_id="act-cpu-p-14g",
                spec=JobSpec.from_profile(
                    Profile.CPU, ["python", "cpu_p.py"], mem_gb=14.0, pausable=True
                ),
                state=JobState.RUNNING,
                node_id="m5-24",
                started_at=90.0,
            ),
        ),
    ]

    # 1. 6 GB strict job on 24 GB node (cap 18.72 GB) with 14 GB active GPU / mem_heavy / ane / cpu
    #    MUST return strict_needs_drain (needs_strict_drain=True, NOT uma_budget_exceeded), even
    #    when live free_uma_gb is depressed by the active 14 GB job (4.5 GB) or PRESSURED uma_over_cap.
    for label, active_j in active_14g_jobs:
        for tel_state, free_gb in (
            (BurdenState.BUSY_MANAGED, 8.0),
            (BurdenState.BUSY_MANAGED, 4.5),
            (BurdenState.PRESSURED, 4.5),  # (24 - 4.5)/24 = 0.8125 > 0.78 -> relieved by draining 14 GB
        ):
            node = _m5_node(
                free_uma_gb=free_gb,
                burden_state=tel_state,
                agx_util_pct=85.0 if label == "gpu" else 0.0,
            )
            dec = policy.can_node_admit(node, q_gpu, strict_6g, [active_j], now=110.0)
            assert dec.admitted is False, (label, tel_state, free_gb, dec)
            assert dec.needs_strict_drain is True, (label, tel_state, free_gb, dec)
            assert dec.reason == "strict_needs_drain", (label, tel_state, free_gb, dec)

        # select_next_job reserves m5-24 for strict_6g instead of admitting equal-priority CPU backfill.
        cpu_comp = JobRecord(
            job_id="cpu-comp",
            spec=JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=1.0, cpu_cores=1),
            state=JobState.QUEUED,
            enqueued_at=105.0,
        )
        sel = policy.select_next_job(
            _m5_node(free_uma_gb=4.5, burden_state=BurdenState.BUSY_MANAGED),
            queues,
            [strict_6g, cpu_comp],
            [active_j],
            [active_j],
            now=110.0,
        )
        assert sel.selected_job is None, (label, sel)
        assert sel.needs_strict_drain is True, (label, sel)
        assert sel.reserved_job is not None and sel.reserved_job.job_id == "strict-6g", (label, sel)
        assert sel.reason == "strict_needs_drain", (label, sel)

    # 1b. With free_uma_gb=None and 14 GB active GPU job, 12 GB strict job (24 - 14 = 10 < 12)
    #     still projects post-drain headroom and returns strict_needs_drain instead of free_uma_below_floor.
    active_gpu_14g = active_14g_jobs[0][1]
    dec_none_free = policy.can_node_admit(
        _m5_node(free_uma_gb=None, burden_state=BurdenState.BUSY_MANAGED),
        q_gpu,
        strict_12g,
        [active_gpu_14g],
        now=110.0,
    )
    assert dec_none_free.admitted is False
    assert dec_none_free.needs_strict_drain is True
    assert dec_none_free.reason == "strict_needs_drain"

    # 1c. When live free_uma_gb is genuinely too low EVEN AFTER draining the active job
    #     (e.g., 2.0 GB free + 1.0 GB active CPU = 3.0 < 6.0 GB), do NOT drain fruitlessly!
    tiny_cpu = JobRecord(
        job_id="act-cpu-1g",
        spec=JobSpec.from_profile(Profile.CPU, ["echo"], mem_gb=1.0),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=90.0,
    )
    dec_genuinely_low = policy.can_node_admit(
        _m5_node(free_uma_gb=2.0, burden_state=BurdenState.BUSY_MANAGED),
        q_gpu,
        strict_6g,
        [tiny_cpu],
        now=110.0,
    )
    assert dec_genuinely_low.admitted is False
    assert dec_genuinely_low.needs_strict_drain is False
    assert dec_genuinely_low.reason == "free_uma_below_floor(2.0<6.0)"

    dec_genuinely_over_cap = policy.can_node_admit(
        _m5_node(free_uma_gb=2.0, burden_state=BurdenState.PRESSURED),
        q_gpu,
        strict_6g,
        [tiny_cpu],
        now=110.0,
    )
    assert dec_genuinely_over_cap.admitted is False
    assert dec_genuinely_over_cap.needs_strict_drain is False
    assert dec_genuinely_over_cap.reason.startswith("pressured_backpressure:uma_over_cap(")

    # 1d. Already-SIGSTOP'd paused_cpu_only (RESERVING_STRICT, active_jobs=0) MUST STILL reject
    #     over-budget paused CPU + strict bench with uma_budget_exceeded (needs_strict_drain=False).
    active_cpu_p_14g = active_14g_jobs[4][1]
    reserving_paused_m5 = _m5_node(
        free_uma_gb=8.0,
        burden_state=BurdenState.RESERVING_STRICT,
        active_jobs_cnt=0,
        reserved_strict_job_id="strict-6g",
    )
    dec_paused_cpu_over = policy.can_node_admit(
        reserving_paused_m5, q_gpu, strict_6g, [active_cpu_p_14g], now=110.0
    )
    assert dec_paused_cpu_over.admitted is False
    assert dec_paused_cpu_over.needs_strict_drain is False
    assert dec_paused_cpu_over.reason == "uma_budget_exceeded(20.0>18.7)"

    # 2. Invariant #1: 20 GB strict job on 24 GB node MUST still be rejected as
    #    mem_gb(20.0)>node_uma_cap(18.7) (needs_strict_drain=False), idle OR with active 14 GB GPU.
    for act_list in ([], [active_gpu_14g]):
        dec_20g = policy.can_node_admit(
            _m5_node(free_uma_gb=18.0, burden_state=BurdenState.BUSY_MANAGED),
            q_gpu,
            strict_20g,
            act_list,
            now=110.0,
        )
        assert dec_20g.admitted is False
        assert dec_20g.needs_strict_drain is False
        assert dec_20g.reason == "mem_gb(20.0)>node_uma_cap(18.7)"

    # 3. Invariant #2: FW-10 paused_gpu_uma_risk MUST stay intact!
    paused_gpu_14g = JobRecord(
        job_id="paused-gpu-14g",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "train.py"], mem_gb=14.0, gpu_pausable=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=80.0,
        paused=True,
        paused_gpu_uma_mib=14.0 * 1024.0,
    )
    # 14 GB paused GPU + 6 GB strict = 20.0 > 18.7 -> paused_gpu_uma_risk (even if tiny_cpu also runs!)
    for act_list in ([paused_gpu_14g], [paused_gpu_14g, tiny_cpu]):
        dec_fw10_cap = policy.can_node_admit(
            _m5_node(free_uma_gb=10.0, burden_state=BurdenState.IDLE, active_jobs_cnt=0),
            q_gpu,
            strict_6g,
            act_list,
            now=110.0,
        )
        assert dec_fw10_cap.admitted is False
        assert dec_fw10_cap.needs_strict_drain is False
        assert dec_fw10_cap.reason == "paused_gpu_uma_risk(paused=14.0+incoming=6.0>18.7)"

    # 5 GB paused GPU + 6 GB strict with tight free_uma=9.0 -> (9.0 - 5.0 = 4.0 < 6.0) -> paused_gpu_uma_risk
    paused_gpu_5g = replace(paused_gpu_14g, job_id="paused-gpu-5g", paused_gpu_uma_mib=5.0 * 1024.0)
    dec_fw10_free = policy.can_node_admit(
        _m5_node(free_uma_gb=9.0, burden_state=BurdenState.IDLE, active_jobs_cnt=0),
        q_gpu,
        strict_6g,
        [paused_gpu_5g],
        now=110.0,
    )
    assert dec_fw10_free.admitted is False
    assert dec_fw10_free.needs_strict_drain is False
    assert dec_fw10_free.reason == "paused_gpu_uma_risk(9.0-5.0<6.0)"

    # 4 GB paused GPU + 10 GB unpaused GPU + 6 GB strict (free_uma=6.0):
    # 4 + 6 = 10 <= 18.7 and projected (6 + 10) - 4 = 12 >= 6 -> strict_needs_drain!
    paused_gpu_4g = replace(paused_gpu_14g, job_id="paused-gpu-4g", paused_gpu_uma_mib=4.0 * 1024.0)
    active_gpu_10g = JobRecord(
        job_id="act-gpu-10g",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g10.py"], mem_gb=10.0),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=95.0,
    )
    dec_fw10_drain = policy.can_node_admit(
        _m5_node(free_uma_gb=6.0, burden_state=BurdenState.BUSY_MANAGED),
        q_gpu,
        strict_6g,
        [paused_gpu_4g, active_gpu_10g],
        now=110.0,
    )
    assert dec_fw10_drain.admitted is False
    assert dec_fw10_drain.needs_strict_drain is True
    assert dec_fw10_drain.reason == "strict_needs_drain"

    # 4. Invariant #3: Non-strict 6 GB jobs with 14 GB active GPU job on 24 GB node MUST still be
    #    rejected as uma_budget_exceeded(20.0>18.7) (needs_strict_drain=False).
    q_gpu_2 = QueueConfig(name="gpu", max_concurrent=2)
    non_strict_cases = [
        (q_gpu_2, JobRecord("ns-gpu-6g", JobSpec.from_profile(Profile.GPU, ["python", "g.py"], mem_gb=6.0))),
        (q_cpu, JobRecord("ns-cpu-6g", JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=6.0))),
        (q_ane, JobRecord("ns-ane-6g", JobSpec.from_profile(Profile.ANE, ["python", "a.py"], mem_gb=6.0))),
        (q_mem, JobRecord("ns-mem-6g", JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build"], mem_gb=6.0))),
        (
            q_gpu_2,
            JobRecord(
                "ns-hr-6g",
                JobSpec.from_profile(
                    Profile.BENCH, ["python", "b.py"], quiesce=QuiesceMode.HEADROOM, mem_gb=6.0
                ),
            ),
        ),
        (
            q_gpu_2,
            JobRecord(
                "ns-paired-6g",
                JobSpec.from_profile(
                    Profile.BENCH, ["python", "b.py"], quiesce=QuiesceMode.PAIRED, mem_gb=6.0
                ),
            ),
        ),
    ]
    for q_cfg, ns_job in non_strict_cases:
        dec_ns = policy.can_node_admit(
            _m5_node(free_uma_gb=10.0, burden_state=BurdenState.BUSY_MANAGED),
            q_cfg,
            ns_job,
            [active_gpu_14g],
            now=110.0,
        )
        assert dec_ns.admitted is False, (ns_job.job_id, dec_ns)
        assert dec_ns.needs_strict_drain is False, (ns_job.job_id, dec_ns)
        assert dec_ns.reason == "uma_budget_exceeded(20.0>18.7)", (ns_job.job_id, dec_ns)

    # 5. StateStore end-to-end claim_next_job reservation + drain + admit lifecycle on 24 GB M5.
    store = StateStore(tmp_path / "fs_ttgn_strict_drain.db")
    try:
        store.register_node(
            "m5-24",
            m5_caps,
            config=NodeConfig(max_uma_fraction=0.78),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=18.5,
                idle_cpu_cores=9.0,
                swap_total_mib=4096.0,
                swap_free_mib=3072.0,
            ),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "gpu14.py"], mem_gb=14.0),
            job_id="gpu-14g",
            now=100.0,
        )
        c_gpu = store.claim_next_job("m5-24", now=101.0)
        assert c_gpu.job is not None and c_gpu.job.job_id == "gpu-14g"

        # Submit 6 GB strict bench AND competing 1 GB CPU job while 14 GB GPU job is active.
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench6.py"],
                quiesce=QuiesceMode.STRICT,
                mem_gb=6.0,
                min_free_mem_gb=6.0,
            ),
            job_id="strict-6g",
            now=102.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=1.0, cpu_cores=1),
            job_id="cpu-comp",
            now=103.0,
        )

        busy_tel = NodeTelemetry(
            burden_state=BurdenState.BUSY_MANAGED,
            free_uma_gb=4.5,
            idle_cpu_cores=8.0,
            agx_util_pct=85.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            active_jobs=1,
            active_mem_gb=14.0,
            active_gpu_slots=1,
        )
        c_drain = store.claim_next_job("m5-24", telemetry=busy_tel, now=104.0)
        assert c_drain.job is None
        assert c_drain.needs_strict_drain is True
        assert c_drain.reserved_job_id == "strict-6g"
        assert c_drain.reason == "strict_needs_drain"
        assert store.get_node("m5-24").reserved_strict_job_id == "strict-6g"
        assert store.get_job("cpu-comp").state == JobState.QUEUED

        # status --why surfaces waiting_strict_drain=['m5-24'] (not uma_budget_exceeded) and
        # blocks cpu-comp with node_reserved_strict.
        st = store.build_cluster_status(include_why=True, now=105.0)
        strict_rank = next(r for r in st.rankings if r["job_id"] == "strict-6g")
        assert "waiting_strict_drain=['m5-24']" in strict_rank["summary"]
        cpu_rank = next(r for r in st.rankings if r["job_id"] == "cpu-comp")
        assert any(
            b["node_id"] == "m5-24" and b["reason"] == "node_reserved_strict"
            for b in cpu_rank["blocked_nodes"]
        )

        # Once gpu-14g finishes and UMA recovers, strict-6g is immediately claimed ahead of cpu-comp!
        store.complete_job(
            "gpu-14g",
            "m5-24",
            int(c_gpu.job.fencing_token),
            state=JobState.SUCCEEDED,
            exit_code=0,
            now=110.0,
        )
        quiet_tel = NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=18.0,
            idle_cpu_cores=9.5,
            agx_util_pct=0.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            active_jobs=0,
            active_mem_gb=0.0,
            active_gpu_slots=0,
        )
        c_strict = store.claim_next_job("m5-24", telemetry=quiet_tel, now=111.0)
        assert c_strict.job is not None and c_strict.job.job_id == "strict-6g"
        assert c_strict.needs_strict_drain is False
        assert store.get_node("m5-24").reserved_strict_job_id is None
        assert store.get_job("cpu-comp").state == JobState.QUEUED
    finally:
        store.close()


def test_fs_ttgn_round1_review_paused_cpu_mem_claim2_reselect_and_projected_diag(
    tmp_path: Path,
) -> None:
    """fs-ttgn Round-1 review regressions:
    - P1 #2: already-paused / user-paused CPU & MEM jobs are excluded from drainable_mem_gb,
      retained paused UMA is enforced even alongside unpaused drainable jobs, and store.py
      claim2 clear-and-reselect never self-re-reserves the just-cleared strict job.
    - NIT #5: paused_gpu_uma_risk logs projected_base_free when drainable_mem_gb > 0.
    """
    policy = BoPFAgedSJFPolicy()
    m5_caps = _base_m5_caps()  # 24.0 GiB * 0.78 = 18.72 GiB UMA cap
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)

    def _m5(
        *,
        free_uma_gb: float | None = 10.0,
        burden_state: BurdenState = BurdenState.IDLE,
        active_jobs_cnt: int = 0,
        reserved_strict_job_id: str | None = None,
    ) -> NodeRecord:
        return NodeRecord(
            node_id="m5-24",
            caps=m5_caps,
            config=NodeConfig(max_uma_fraction=0.78),
            reserved_strict_job_id=reserved_strict_job_id,
            telemetry=NodeTelemetry(
                burden_state=burden_state,
                free_uma_gb=free_uma_gb,
                idle_cpu_cores=9.0,
                swap_total_mib=4096.0,
                swap_free_mib=3072.0,
                swap_delta_10s_mib=0.0,
                vm_pressure="normal",
                thermal_state="nominal",
                agx_util_pct=0.0,
                gpu_cltm_frac=0.0,
                active_jobs=active_jobs_cnt,
            ),
        )

    strict_6g = JobRecord(
        job_id="strict-6g",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench6.py"],
            quiesce=QuiesceMode.STRICT,
            priority=-5,
            mem_gb=6.0,
            min_free_mem_gb=6.0,
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    cpu_up_14g = JobRecord(
        job_id="cpu-up-14g",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "up14.py"], mem_gb=14.0, pausable=True),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=90.0,
        paused=True,
        pause_requested=True,
    )
    gpu_unpaused_2g = JobRecord(
        job_id="gpu-unpaused-2g",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "g2.py"], mem_gb=2.0),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=92.0,
    )

    # 1. User-paused 14 GiB CPU + 6 GiB strict MUST reject as uma_budget_exceeded(20.0>18.7)
    #    both alone AND alongside an unpaused 2 GiB GPU job (retained paused UMA enforced!).
    for active_list in ([cpu_up_14g], [cpu_up_14g, gpu_unpaused_2g]):
        dec = policy.can_node_admit(
            _m5(free_uma_gb=8.0, burden_state=BurdenState.BUSY_MANAGED, active_jobs_cnt=len(active_list) - 1),
            q_gpu,
            strict_6g,
            active_list,
            now=110.0,
        )
        assert dec.admitted is False, (active_list, dec)
        assert dec.needs_strict_drain is False, (active_list, dec)
        assert dec.reason == "uma_budget_exceeded(20.0>18.7)", (active_list, dec)

    # 2. Small user-paused CPU (4 GiB) is NOT credited in drainable_mem_gb: when live free UMA
    #    is 4.0 < 6.0 (or PRESSURED uma_over_cap), strict-6g MUST reject cleanly, never drain!
    cpu_up_4g = JobRecord(
        job_id="cpu-up-4g",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "up4.py"], mem_gb=4.0, pausable=True),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=90.0,
        paused=True,
        pause_requested=True,
    )
    dec_low_up = policy.can_node_admit(
        _m5(free_uma_gb=4.0, burden_state=BurdenState.IDLE, active_jobs_cnt=0),
        q_gpu,
        strict_6g,
        [cpu_up_4g],
        now=110.0,
    )
    assert dec_low_up.admitted is False
    assert dec_low_up.needs_strict_drain is False
    assert dec_low_up.reason == "free_uma_below_floor(4.0<6.0)"

    dec_over_up = policy.can_node_admit(
        _m5(free_uma_gb=4.0, burden_state=BurdenState.PRESSURED, active_jobs_cnt=0),
        q_gpu,
        strict_6g,
        [cpu_up_4g],
        now=110.0,
    )
    assert dec_over_up.admitted is False
    assert dec_over_up.needs_strict_drain is False
    assert dec_over_up.reason.startswith("pressured_backpressure:uma_over_cap(")

    # 3. Paused MEM_HEAVY job is non-drainable and never triggers fruitless strict_needs_drain.
    mem_paused_4g = JobRecord(
        job_id="mem-paused-4g",
        spec=JobSpec.from_profile(Profile.MEM_HEAVY, ["lake", "build"], mem_gb=4.0),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=90.0,
        paused=True,
        pause_requested=True,
    )
    dec_mem_paused = policy.can_node_admit(
        _m5(free_uma_gb=14.0, burden_state=BurdenState.IDLE, active_jobs_cnt=0),
        q_gpu,
        strict_6g,
        [mem_paused_4g],
        now=110.0,
    )
    assert dec_mem_paused.admitted is False
    assert dec_mem_paused.needs_strict_drain is False
    assert dec_mem_paused.reason == "paused_mem_heavy_active"

    # 4. NIT #5: paused_gpu_uma_risk logs projected_base_free (9.0 + 1.0 = 10.0) when drainable_mem_gb > 0.
    paused_gpu_5g = JobRecord(
        job_id="paused-gpu-5g",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "train.py"], mem_gb=10.0, gpu_pausable=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=80.0,
        paused=True,
        paused_gpu_uma_mib=5.0 * 1024.0,
    )
    tiny_cpu_1g = JobRecord(
        job_id="tiny-cpu-1g",
        spec=JobSpec.from_profile(Profile.CPU, ["echo"], mem_gb=1.0),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=95.0,
    )
    dec_nit5 = policy.can_node_admit(
        _m5(free_uma_gb=9.0, burden_state=BurdenState.BUSY_MANAGED, active_jobs_cnt=1),
        q_gpu,
        strict_6g,
        [paused_gpu_5g, tiny_cpu_1g],
        now=110.0,
    )
    assert dec_nit5.admitted is False
    assert dec_nit5.needs_strict_drain is False
    assert dec_nit5.reason == "paused_gpu_uma_risk(10.0-5.0<6.0)"

    # 5. Probe 3a: StateStore.claim_next_job with user-paused cpu-up-14g + urgent strict-6g + cpu-comp
    #    rejects strict-6g cleanly as uma_budget_exceeded, does NOT stall on capacity_drain,
    #    and admits cpu-comp immediately.
    store = StateStore(tmp_path / "probe3a_store.db")
    try:
        store.register_node(
            "m5-24",
            m5_caps,
            config=NodeConfig(max_uma_fraction=0.78),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=18.0,
                idle_cpu_cores=9.0,
                swap_total_mib=4096.0,
                swap_free_mib=3072.0,
            ),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "up14.py"], mem_gb=14.0, pausable=True),
            job_id="cpu-up-14g",
            now=100.0,
        )
        c_up = store.claim_next_job("m5-24", now=101.0)
        assert c_up.job is not None and c_up.job.job_id == "cpu-up-14g"
        store.request_pause_job("cpu-up-14g", paused=True)
        store.renew_lease(
            "cpu-up-14g",
            "m5-24",
            int(c_up.job.fencing_token),
            now=102.5,
            paused=True,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench6.py"],
                quiesce=QuiesceMode.STRICT,
                priority=-5,
                mem_gb=6.0,
                min_free_mem_gb=6.0,
            ),
            job_id="strict-6g",
            now=103.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest"], mem_gb=1.0, cpu_cores=1),
            job_id="cpu-comp",
            now=104.0,
        )
        tel_paused = NodeTelemetry(
            burden_state=BurdenState.IDLE,
            free_uma_gb=8.0,
            idle_cpu_cores=9.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            active_jobs=0,
            active_mem_gb=14.0,
        )
        c_comp = store.claim_next_job("m5-24", telemetry=tel_paused, now=105.0)
        assert c_comp.job is not None and c_comp.job.job_id == "cpu-comp"
        assert c_comp.needs_strict_drain is False
        assert store.get_node("m5-24").reserved_strict_job_id is None
        st = store.build_cluster_status(include_why=True, now=105.5)
        s_rank = next(r for r in st.rankings if r["job_id"] == "strict-6g")
        assert any(
            b["node_id"] == "m5-24" and b["reason"] == "uma_budget_exceeded(20.0>18.7)"
            for b in s_rank["blocked_nodes"]
        )
        store.complete_job(
            "cpu-comp", "m5-24", int(c_comp.job.fencing_token), state=JobState.SUCCEEDED, exit_code=0, now=106.0
        )

        # 6. Probe 3a (store.py claim2 clear-and-reselect guard):
        #    Simulate a stale reserved_strict_job_id="strict-6g" alongside an active 14 GiB
        #    pausable CPU job whose DB paused/pause_requested flags are NOT yet set (paused=0,
        #    pause_requested=0), while claim2 arrives with (RESERVING_STRICT, active_jobs=0).
        #    Previously, claim2 rejected strict-6g under paused_cpu_only=True, cleared
        #    reserved_strict_job_id=None, and immediately re-ran select_next_job which flipped
        #    paused_cpu_only True -> False and self-re-reserved strict-6g in an infinite loop!
        with store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET paused = 0, pause_requested = 0 WHERE job_id = 'cpu-up-14g'"
            )
            tx.execute(
                "UPDATE nodes SET reserved_strict_job_id = 'strict-6g', reserved_strict_since = 106.0 WHERE node_id = 'm5-24'"
            )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["pytest", "k2"], mem_gb=1.0, cpu_cores=1),
            job_id="cpu-comp-2",
            now=107.0,
        )
        tel_claim2 = NodeTelemetry(
            burden_state=BurdenState.RESERVING_STRICT,
            free_uma_gb=8.0,
            idle_cpu_cores=9.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            active_jobs=0,
            active_mem_gb=14.0,
        )
        c_fall = store.claim_next_job("m5-24", telemetry=tel_claim2, now=108.0)
        assert c_fall.needs_strict_drain is False
        assert c_fall.reserved_job_id is None
        assert c_fall.job is None  # tel_claim2 is still RESERVING_STRICT -> non-strict waits for clear heartbeat
        assert store.get_node("m5-24").reserved_strict_job_id is None

        # Once agent clears RESERVING_STRICT (with cpu-up-14g paused in DB), cpu-comp-2 claims cleanly!
        store.renew_lease("cpu-up-14g", "m5-24", int(c_up.job.fencing_token), now=108.5, paused=True)
        c_after = store.claim_next_job("m5-24", telemetry=tel_paused, now=109.0)
        assert c_after.job is not None and c_after.job.job_id == "cpu-comp-2"
        assert c_after.needs_strict_drain is False
        assert store.get_node("m5-24").reserved_strict_job_id is None
    finally:
        store.close()


def test_fs_3myy_uma_over_cap_pressured_relief_r5fi_preemption_and_burden_states(
    tmp_path: Path,
) -> None:
    """fs-3myy: uma_over_cap-only PRESSURED relieves cleanly in _make_idle_node_snapshot,
    _make_drained_node_snapshot (fs-r5fi priority guard), and find_preemption_victim,
    promoting to IDLE when no unpaused jobs remain and BUSY_MANAGED when unpaused jobs remain."""
    m5_caps = _base_m5_caps()  # 24.0 GiB * 0.78 = 18.72 GiB UMA cap
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    queues = {"gpu": q_gpu, "cpu": q_cpu}

    class _SpyPolicy(BoPFAgedSJFPolicy):
        def __init__(self) -> None:
            self.observed_burdens: list[BurdenState] = []
            self.observed_active_jobs: list[int] = []
            self.observed_active_mem: list[float] = []
            self.observed_agx: list[float] = []

        def can_node_admit(
            self,
            node: NodeRecord,
            queue: QueueConfig,
            job: JobRecord,
            active_jobs: Sequence[JobRecord],
            *,
            queue_active_count: int | None = None,
            now: float | None = None,
        ) -> AdmissionDecision:
            self.observed_burdens.append(BurdenState(node.telemetry.burden_state))
            self.observed_active_jobs.append(int(node.telemetry.active_jobs))
            self.observed_active_mem.append(float(node.telemetry.active_mem_gb))
            self.observed_agx.append(float(node.telemetry.agx_util_pct))
            return super().can_node_admit(
                node,
                queue,
                job,
                active_jobs,
                queue_active_count=queue_active_count,
                now=now,
            )

    def _m5_node(
        *,
        free_uma_gb: float | None = 4.5,
        burden_state: BurdenState = BurdenState.PRESSURED,
        agx_util_pct: float = 85.0,
        external_contenders: int = 0,
        active_jobs_cnt: int = 1,
        active_mem_gb: float = 14.0,
    ) -> NodeRecord:
        return NodeRecord(
            node_id="m5-24",
            caps=m5_caps,
            config=NodeConfig(max_uma_fraction=0.78),
            telemetry=NodeTelemetry(
                burden_state=burden_state,
                free_uma_gb=free_uma_gb,
                idle_cpu_cores=8.0,
                swap_total_mib=4096.0,
                swap_free_mib=3072.0,
                swap_delta_10s_mib=0.0,
                vm_pressure="normal",
                thermal_state="nominal",
                agx_util_pct=agx_util_pct,
                gpu_cltm_frac=0.0,
                external_contenders=external_contenders,
                external_flock_held=False,
                active_jobs=active_jobs_cnt,
                active_mem_gb=active_mem_gb,
                active_gpu_slots=1,
            ),
        )

    policy = BoPFAgedSJFPolicy()
    gpu_14g = JobRecord(
        job_id="gpu-14g",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "train.py"], priority=5, mem_gb=14.0, preemptible=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=90.0,
    )
    gpu_10g = JobRecord(
        job_id="gpu-10g",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "train10.py"], priority=5, mem_gb=10.0, preemptible=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=90.0,
    )
    cpu_2g = JobRecord(
        job_id="cpu-2g",
        spec=JobSpec.from_profile(
            Profile.CPU, ["pytest"], priority=0, mem_gb=2.0, cpu_cores=1, preemptible=False
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=92.0,
    )
    paused_gpu_4g = JobRecord(
        job_id="paused-gpu-4g",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "pg.py"], mem_gb=10.0, gpu_pausable=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=80.0,
        paused=True,
        paused_gpu_uma_mib=4.0 * 1024.0,
    )
    paused_cpu_4g = JobRecord(
        job_id="paused-cpu-4g",
        spec=JobSpec.from_profile(
            Profile.CPU, ["python", "pc.py"], mem_gb=4.0, pausable=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=85.0,
        paused=True,
    )

    node_pressured = _m5_node(free_uma_gb=4.5, burden_state=BurdenState.PRESSURED)

    # 1. Direct snapshot & helper checks: IDLE vs BUSY_MANAGED vs CONTENDED_EXTERNAL.
    idle_snap = policy._make_idle_node_snapshot(node_pressured, [gpu_14g])
    assert idle_snap.telemetry.burden_state == BurdenState.IDLE
    assert idle_snap.telemetry.free_uma_gb == pytest.approx(18.5)
    assert idle_snap.telemetry.agx_util_pct == 0.0

    drained_with_paused, kept_paused = policy._make_drained_node_snapshot(
        node_pressured, [gpu_10g, paused_gpu_4g]
    )
    assert drained_with_paused.telemetry.burden_state == BurdenState.IDLE
    assert drained_with_paused.telemetry.free_uma_gb == pytest.approx(14.5)
    assert drained_with_paused.telemetry.active_mem_gb == pytest.approx(4.0)
    assert [j.job_id for j in kept_paused] == ["paused-gpu-4g"]

    # External contender masked behind PRESSURED promotes to CONTENDED_EXTERNAL and preserves AGX util.
    node_pressured_ext = _m5_node(
        free_uma_gb=4.5, burden_state=BurdenState.PRESSURED, external_contenders=1
    )
    idle_ext_snap = policy._make_idle_node_snapshot(node_pressured_ext, [gpu_14g])
    assert idle_ext_snap.telemetry.burden_state == BurdenState.CONTENDED_EXTERNAL
    assert idle_ext_snap.telemetry.agx_util_pct == 85.0

    # Shared helper explicitly distinguishes IDLE vs BUSY_MANAGED.
    assert (
        policy._projected_burden_after_managed_release(
            node_pressured,
            released_mem_gb=14.0,
            projected_free_uma_gb=18.5,
            has_remaining_unpaused=False,
        )
        == BurdenState.IDLE
    )
    assert (
        policy._projected_burden_after_managed_release(
            node_pressured,
            released_mem_gb=14.0,
            projected_free_uma_gb=18.5,
            has_remaining_unpaused=True,
        )
        == BurdenState.BUSY_MANAGED
    )

    # 2. (a) fs-r5fi priority guard in select_next_job under PRESSURED(uma_over_cap):
    #    lower-priority strict bench MUST NOT steal reservation ahead of strictly higher-priority
    #    express/GPU, HEADROOM, or CPU waiters!
    strict_p5 = JobRecord(
        job_id="strict-p5",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce=QuiesceMode.STRICT,
            priority=5,
            mem_gb=6.0,
            min_free_mem_gb=6.0,
        ),
        state=JobState.QUEUED,
        enqueued_at=95.0,
    )
    strict_p0 = replace(
        strict_p5,
        job_id="strict-p0",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench0.py"],
            quiesce=QuiesceMode.STRICT,
            priority=0,
            mem_gb=6.0,
            min_free_mem_gb=6.0,
        ),
    )
    express_p0 = JobRecord(
        job_id="express-p0",
        spec=JobSpec.from_profile(
            Profile.EXPRESS, ["python", "probe.py"], priority=0, mem_gb=4.0
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    headroom_p_neg5 = JobRecord(
        job_id="headroom-p-5",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "hr.py"],
            quiesce=QuiesceMode.HEADROOM,
            priority=-5,
            mem_gb=6.0,
            min_free_mem_gb=6.0,
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    cpu_p_neg5 = JobRecord(
        job_id="cpu-p-5",
        spec=JobSpec.from_profile(
            Profile.CPU, ["pytest", "urgent"], priority=-5, mem_gb=2.0, cpu_cores=1
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    for strict_job, urgent_waiter in (
        (strict_p5, express_p0),
        (strict_p0, headroom_p_neg5),
        (strict_p0, cpu_p_neg5),
    ):
        sel_r5fi = policy.select_next_job(
            node_pressured,
            queues,
            [strict_job, urgent_waiter],
            [gpu_14g],
            [gpu_14g],
            now=110.0,
        )
        assert sel_r5fi.selected_job is None, (strict_job.job_id, urgent_waiter.job_id, sel_r5fi)
        assert sel_r5fi.needs_strict_drain is False, (strict_job.job_id, urgent_waiter.job_id, sel_r5fi)
        assert sel_r5fi.reserved_job is None, (strict_job.job_id, urgent_waiter.job_id, sel_r5fi)

    # Positive control (fs-ttgn preserved): equal-priority express-p5 does NOT block strict-p5.
    express_p5 = JobRecord(
        job_id="express-p5",
        spec=JobSpec.from_profile(
            Profile.EXPRESS, ["python", "probe5.py"], priority=5, mem_gb=4.0
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    sel_eq = policy.select_next_job(
        node_pressured,
        queues,
        [strict_p5, express_p5],
        [gpu_14g],
        [gpu_14g],
        now=110.0,
    )
    assert sel_eq.needs_strict_drain is True
    assert sel_eq.reserved_job is not None and sel_eq.reserved_job.job_id == "strict-p5"

    # 3. (a)+(b) find_preemption_victim under PRESSURED(uma_over_cap):
    #    - IDLE when no unpaused jobs remain (sole victim, or only paused GPU/CPU jobs remain)
    #    - BUSY_MANAGED when another unpaused job stays active alongside the preempted victim
    headroom_p0 = JobRecord(
        job_id="headroom-p0",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "hr0.py"],
            quiesce=QuiesceMode.HEADROOM,
            priority=0,
            mem_gb=6.0,
            min_free_mem_gb=6.0,
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    cpu_p0 = JobRecord(
        job_id="cpu-p0",
        spec=JobSpec.from_profile(
            Profile.CPU, ["pytest", "p0"], priority=0, mem_gb=2.0, cpu_cores=1
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )

    for contender in (express_p0, strict_p0, headroom_p0, cpu_p0):
        spy = _SpyPolicy()
        pair = spy.find_preemption_victim(
            node_pressured, queues, [contender], [gpu_14g], now=110.0
        )
        assert pair is not None, (contender.job_id, spy.observed_burdens)
        assert pair[0].job_id == "gpu-14g" and pair[1].job_id == contender.job_id
        assert spy.observed_burdens == [BurdenState.IDLE]
        assert spy.observed_active_jobs == [0]
        assert spy.observed_agx == [0.0]

    # Paused GPU / paused CPU remaining: still promotes to IDLE while keeping paused active_mem_gb.
    for paused_rem in (paused_gpu_4g, paused_cpu_4g):
        spy_p = _SpyPolicy()
        pair_p = spy_p.find_preemption_victim(
            node_pressured, queues, [express_p0], [gpu_14g, paused_rem], now=110.0
        )
        assert pair_p is not None and pair_p[0].job_id == "gpu-14g"
        assert spy_p.observed_burdens == [BurdenState.IDLE]
        assert spy_p.observed_active_jobs == [0]
        assert spy_p.observed_active_mem == [pytest.approx(4.0)]

    # Unpaused sibling job (cpu_2g) stays active -> promotes PRESSURED to BUSY_MANAGED (NOT IDLE!).
    for contender in (express_p0, strict_p0):
        spy_busy = _SpyPolicy()
        pair_busy = spy_busy.find_preemption_victim(
            node_pressured, queues, [contender], [gpu_14g, cpu_2g], now=110.0
        )
        assert pair_busy is not None, (contender.job_id, spy_busy.observed_burdens)
        assert pair_busy[0].job_id == "gpu-14g" and pair_busy[1].job_id == contender.job_id
        assert spy_busy.observed_burdens == [BurdenState.BUSY_MANAGED]
        assert spy_busy.observed_active_jobs == [1]
        assert spy_busy.observed_active_mem == [pytest.approx(2.0)]

    # 4. End-to-end StateStore: claim_next_job (r5fi + preemption) & renew_lease (strict preemption).
    store = StateStore(tmp_path / "fs_3myy_e2e.db")
    try:
        store.register_node(
            "m5-24",
            m5_caps,
            config=NodeConfig(max_uma_fraction=0.78),
            telemetry=NodeTelemetry(
                burden_state=BurdenState.IDLE,
                free_uma_gb=18.5,
                idle_cpu_cores=9.0,
                swap_total_mib=4096.0,
                swap_free_mib=3072.0,
            ),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU, ["python", "train.py"], priority=5, mem_gb=14.0, preemptible=True
            ),
            job_id="gpu-14g",
            now=100.0,
        )
        c_gpu = store.claim_next_job("m5-24", now=101.0)
        assert c_gpu.job is not None and c_gpu.job.job_id == "gpu-14g"

        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench5.py"],
                quiesce=QuiesceMode.STRICT,
                priority=5,
                mem_gb=6.0,
                min_free_mem_gb=6.0,
            ),
            job_id="strict-p5",
            now=102.0,
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.EXPRESS, ["python", "probe0.py"], priority=0, mem_gb=4.0
            ),
            job_id="express-p0",
            now=103.0,
        )

        pressured_tel = NodeTelemetry(
            burden_state=BurdenState.PRESSURED,
            free_uma_gb=4.5,
            idle_cpu_cores=8.0,
            agx_util_pct=85.0,
            swap_total_mib=4096.0,
            swap_free_mib=3072.0,
            swap_delta_10s_mib=0.0,
            active_jobs=1,
            active_mem_gb=14.0,
            active_gpu_slots=1,
        )
        poll = store.claim_next_job("m5-24", telemetry=pressured_tel, now=104.0)
        assert poll.job is None
        assert poll.needs_strict_drain is False
        assert poll.reserved_job_id is None
        assert store.get_node("m5-24").reserved_strict_job_id is None
        vic = store.get_job("gpu-14g")
        assert vic.preempt_requested is True
        assert vic.preempted_by == "express-p0"

        # Reset preemption flag, cancel express-p0, submit strict-p0 -> renew_lease triggers strict preemption!
        store.cancel_job("express-p0", now=105.0)
        with store._write_tx() as tx:
            tx.execute(
                "UPDATE jobs SET preempt_requested = 0, preempted_by = NULL WHERE job_id = 'gpu-14g'"
            )
        store.submit_job(
            JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench0.py"],
                quiesce=QuiesceMode.STRICT,
                priority=0,
                mem_gb=6.0,
                min_free_mem_gb=6.0,
            ),
            job_id="strict-p0",
            now=106.0,
        )
        hb = store.renew_lease(
            "gpu-14g", "m5-24", int(c_gpu.job.fencing_token), now=107.0
        )
        assert hb.get("preempt_requested") is True
        assert hb.get("preempted_by") == "strict-p0"
    finally:
        store.close()


def test_fs_3myy_non_uma_pressure_insufficient_zero_and_bare_pressured_still_block() -> None:
    """fs-3myy: every non-UMA pressure signal (vm_pressure, thermal_state, gpu_cltm_frac,
    swap_delta, low_free_swap, external_flock_held), insufficient released UMA, zero released
    UMA, and bare synthetic burden_pressured MUST keep BurdenState.PRESSURED and stay blocked."""
    m5_caps = _base_m5_caps()  # 24.0 GiB * 0.78 = 18.72 GiB UMA cap
    q_gpu = QueueConfig(name="gpu", max_concurrent=1)
    q_cpu = QueueConfig(name="cpu", max_concurrent=4)
    queues = {"gpu": q_gpu, "cpu": q_cpu}

    class _SpyPolicy(BoPFAgedSJFPolicy):
        def __init__(self) -> None:
            self.observed_burdens: list[BurdenState] = []

        def can_node_admit(
            self,
            node: NodeRecord,
            queue: QueueConfig,
            job: JobRecord,
            active_jobs: Sequence[JobRecord],
            *,
            queue_active_count: int | None = None,
            now: float | None = None,
        ) -> AdmissionDecision:
            self.observed_burdens.append(BurdenState(node.telemetry.burden_state))
            return super().can_node_admit(
                node,
                queue,
                job,
                active_jobs,
                queue_active_count=queue_active_count,
                now=now,
            )

    def _m5_node(
        *,
        free_uma_gb: float | None = 4.5,
        burden_state: BurdenState = BurdenState.PRESSURED,
        vm_pressure: str = "normal",
        thermal_state: str = "nominal",
        thermal_backpressure_level: str = "serious",
        gpu_cltm_frac: float = 0.0,
        swap_delta_10s_mib: float = 0.0,
        swap_free_mib: float | None = 3072.0,
        swap_total_mib: float | None = 4096.0,
        external_flock_held: bool = False,
        agx_util_pct: float = 85.0,
    ) -> NodeRecord:
        return NodeRecord(
            node_id="m5-24",
            caps=m5_caps,
            config=NodeConfig(
                max_uma_fraction=0.78,
                thermal_backpressure_level=thermal_backpressure_level,
            ),
            telemetry=NodeTelemetry(
                burden_state=burden_state,
                free_uma_gb=free_uma_gb,
                idle_cpu_cores=8.0,
                swap_total_mib=swap_total_mib,
                swap_free_mib=swap_free_mib,
                swap_delta_10s_mib=swap_delta_10s_mib,
                vm_pressure=vm_pressure,
                thermal_state=thermal_state,
                agx_util_pct=agx_util_pct,
                gpu_cltm_frac=gpu_cltm_frac,
                external_flock_held=external_flock_held,
                active_jobs=1,
                active_mem_gb=14.0,
                active_gpu_slots=1,
            ),
        )

    policy = BoPFAgedSJFPolicy()
    gpu_14g = JobRecord(
        job_id="gpu-14g",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "train.py"], priority=5, mem_gb=14.0, preemptible=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=90.0,
    )
    strict_p0 = JobRecord(
        job_id="strict-p0",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench0.py"],
            quiesce=QuiesceMode.STRICT,
            priority=0,
            mem_gb=6.0,
            min_free_mem_gb=6.0,
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    express_p0 = JobRecord(
        job_id="express-p0",
        spec=JobSpec.from_profile(
            Profile.EXPRESS, ["python", "probe0.py"], priority=0, mem_gb=4.0
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    headroom_p0 = JobRecord(
        job_id="headroom-p0",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "hr0.py"],
            quiesce=QuiesceMode.HEADROOM,
            priority=0,
            mem_gb=6.0,
            min_free_mem_gb=6.0,
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )
    cpu_p0 = JobRecord(
        job_id="cpu-p0",
        spec=JobSpec.from_profile(
            Profile.CPU, ["pytest", "p0"], priority=0, mem_gb=2.0, cpu_cores=1
        ),
        state=JobState.QUEUED,
        enqueued_at=100.0,
    )

    # 1. Every non-UMA pressure signal MUST keep BurdenState.PRESSURED in both snapshots and preemption.
    non_uma_cases: list[tuple[str, dict[str, Any], tuple[JobRecord, ...]]] = [
        ("vm_pressure_warn", {"vm_pressure": "warn"}, (strict_p0, express_p0, headroom_p0, cpu_p0)),
        ("vm_pressure_critical", {"vm_pressure": "critical"}, (strict_p0, express_p0, headroom_p0, cpu_p0)),
        ("thermal_serious", {"thermal_state": "serious"}, (strict_p0, express_p0, headroom_p0, cpu_p0)),
        ("thermal_critical", {"thermal_state": "critical"}, (strict_p0, express_p0, headroom_p0, cpu_p0)),
        (
            "thermal_custom_fair",
            {"thermal_state": "fair", "thermal_backpressure_level": "fair"},
            (strict_p0, express_p0, headroom_p0, cpu_p0),
        ),
        ("gpu_cltm_frac", {"gpu_cltm_frac": 0.50}, (strict_p0, headroom_p0)),
        ("swap_delta", {"swap_delta_10s_mib": 100.0}, (strict_p0, headroom_p0, cpu_p0)),
        ("low_free_swap", {"swap_free_mib": 512.0, "swap_total_mib": 4096.0}, (strict_p0, express_p0, headroom_p0, cpu_p0)),
        ("external_flock_held", {"external_flock_held": True}, (strict_p0, express_p0, headroom_p0, cpu_p0)),
    ]
    for label, node_kw, blocked_contenders in non_uma_cases:
        n_bad = _m5_node(**node_kw)
        idle_s = policy._make_idle_node_snapshot(n_bad, [gpu_14g])
        assert idle_s.telemetry.burden_state == BurdenState.PRESSURED, (label, idle_s.telemetry.burden_state)
        drained_s, _ = policy._make_drained_node_snapshot(n_bad, [gpu_14g])
        assert drained_s.telemetry.burden_state == BurdenState.PRESSURED, (label, drained_s.telemetry.burden_state)
        if label == "external_flock_held":
            assert idle_s.telemetry.agx_util_pct == 85.0
        for contender in blocked_contenders:
            spy = _SpyPolicy()
            pair = spy.find_preemption_victim(n_bad, queues, [contender], [gpu_14g], now=110.0)
            assert pair is None, (label, contender.job_id, pair)
            assert spy.observed_burdens == [BurdenState.PRESSURED], (label, contender.job_id, spy.observed_burdens)
        # r5fi helper must not treat blocked non-strict waiters as admissible on the drained snapshot.
        for waiter in blocked_contenders:
            if waiter.quiesce == QuiesceMode.STRICT:
                continue
            assert (
                policy._has_strictly_higher_priority_waiter(
                    n_bad,
                    queues,
                    [waiter],
                    [gpu_14g],
                    now=110.0,
                    strict_job_id="strict-p5",
                    strict_effective_priority=5,
                )
                is False
            ), (label, waiter.job_id)

    # Disabled swap pool (swap_total_mib=0.0, swap_free_mib=0.0) is NOT low_free_swap -> relieves cleanly.
    n_noswap = _m5_node(swap_total_mib=0.0, swap_free_mib=0.0)
    assert policy._make_idle_node_snapshot(n_noswap, [gpu_14g]).telemetry.burden_state == BurdenState.IDLE

    # 2. Insufficient released UMA (post-drain still > max_uma_fraction): 2.0 + 2.0 = 4.0 -> 20/24 = 0.833 > 0.78.
    gpu_2g = JobRecord(
        job_id="gpu-2g",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "small.py"], priority=5, mem_gb=2.0, preemptible=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=90.0,
    )
    n_insuff = _m5_node(free_uma_gb=2.0)
    assert policy._make_idle_node_snapshot(n_insuff, [gpu_2g]).telemetry.burden_state == BurdenState.PRESSURED
    assert policy._make_drained_node_snapshot(n_insuff, [gpu_2g])[0].telemetry.burden_state == BurdenState.PRESSURED
    for contender in (strict_p0, express_p0):
        spy_i = _SpyPolicy()
        assert spy_i.find_preemption_victim(n_insuff, queues, [contender], [gpu_2g], now=110.0) is None
        assert spy_i.observed_burdens == [BurdenState.PRESSURED]

    # Exact post-drain cap boundary: 3.28 + 2.0 = 5.28 GiB -> used_frac = 18.72/24 = 0.78 <= 0.78 -> relieves!
    n_exact_post = _m5_node(free_uma_gb=3.28)
    assert policy._make_idle_node_snapshot(n_exact_post, [gpu_2g]).telemetry.burden_state == BurdenState.IDLE

    # Direct _make_idle_node_snapshot with insufficient unpaused job + large paused job MUST NOT credit paused RAM!
    paused_cpu_14g = JobRecord(
        job_id="paused-cpu-14g",
        spec=JobSpec.from_profile(
            Profile.CPU, ["python", "pc14.py"], mem_gb=14.0, pausable=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=80.0,
        paused=True,
    )
    assert (
        policy._make_idle_node_snapshot(n_insuff, [gpu_2g, paused_cpu_14g]).telemetry.burden_state
        == BurdenState.PRESSURED
    )

    # 3. Zero released UMA (empty active list, mem_gb=0.0 victim/job, or paused-only jobs).
    n_over = _m5_node(free_uma_gb=4.5)
    zero_mem_gpu = JobRecord(
        job_id="gpu-0g",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "zero.py"], priority=5, mem_gb=0.0, preemptible=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=90.0,
    )
    paused_gpu_14g = JobRecord(
        job_id="paused-gpu-14g",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "pg14.py"], mem_gb=14.0, gpu_pausable=True
        ),
        state=JobState.RUNNING,
        node_id="m5-24",
        started_at=80.0,
        paused=True,
        paused_gpu_uma_mib=14.0 * 1024.0,
    )
    assert policy._make_idle_node_snapshot(n_over, []).telemetry.burden_state == BurdenState.PRESSURED
    assert policy._make_idle_node_snapshot(n_over, [zero_mem_gpu]).telemetry.burden_state == BurdenState.PRESSURED
    assert policy._make_idle_node_snapshot(n_over, [paused_gpu_14g]).telemetry.burden_state == BurdenState.PRESSURED
    assert policy._make_idle_node_snapshot(n_over, [paused_cpu_14g]).telemetry.burden_state == BurdenState.PRESSURED
    assert policy._make_drained_node_snapshot(n_over, [paused_gpu_14g])[0].telemetry.burden_state == BurdenState.PRESSURED
    assert policy._make_drained_node_snapshot(n_over, [paused_cpu_14g])[0].telemetry.burden_state == BurdenState.PRESSURED
    for contender in (strict_p0, express_p0):
        spy_z = _SpyPolicy()
        assert spy_z.find_preemption_victim(n_over, queues, [contender], [zero_mem_gpu], now=110.0) is None
        assert spy_z.observed_burdens == [BurdenState.PRESSURED]

    # 4. Bare synthetic burden_pressured (uma_over_cap did NOT hold pre-drain, or free_uma_gb is None).
    for label, n_bare in (
        ("normal_free_uma", _m5_node(free_uma_gb=12.0)),  # 12/24 = 0.50 <= 0.78
        ("exact_cap_boundary", _m5_node(free_uma_gb=24.0 * (1.0 - 0.78))),  # 0.78 <= 0.78
        ("unknown_free_uma", _m5_node(free_uma_gb=None)),
    ):
        assert policy._make_idle_node_snapshot(n_bare, [gpu_14g]).telemetry.burden_state == BurdenState.PRESSURED, label
        assert policy._make_drained_node_snapshot(n_bare, [gpu_14g])[0].telemetry.burden_state == BurdenState.PRESSURED, label
        for contender in (strict_p0, express_p0, headroom_p0, cpu_p0):
            spy_b = _SpyPolicy()
            pair_b = spy_b.find_preemption_victim(n_bare, queues, [contender], [gpu_14g], now=110.0)
            assert pair_b is None, (label, contender.job_id, pair_b)
            assert spy_b.observed_burdens == [BurdenState.PRESSURED], (label, contender.job_id, spy_b.observed_burdens)
        assert (
            policy._has_strictly_higher_priority_waiter(
                n_bare,
                queues,
                [express_p0],
                [gpu_14g],
                now=110.0,
                strict_job_id="strict-p5",
                strict_effective_priority=5,
            )
            is False
        ), label

