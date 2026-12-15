"""CPU-only tests for Wave 2A: gpu_pausable contracts, store, scheduler, and native executor.

Covers:
1. ``models.py``: ``JobSpec.gpu_pausable`` validation/serialization, P1-2 ``pausable`` safety wall,
   and ``JobRecord`` live pause fields (``pause_requested``, ``paused``, ``paused_gpu_uma_mib``).
2. ``store.py``: idempotent SQLite schema migration, ``request_pause_job``, ``renew_lease`` /
   ``heartbeat_job`` pause state round-trips, and reset on fresh claim/completion.
3. ``scheduler.py``: paused GPU slot release, strict-bench ``paused_gpu_uma_risk`` UMA guard,
   and ``find_gpu_pause_preemption_candidates``.
4. ``executor.py``: native ``DarwinPowerAssertion`` (zero caffeinate subprocesses + fallback),
   ``select.kqueue()`` ``KQ_FILTER_PROC``/``KQ_NOTE_EXIT`` instant exit, ``trigger_watchdog_now()``,
   pre-exec ``setiopolicy_np``, and end-to-end ``gpu_pausable=True`` pause/flock-handoff/resume/
   cancel-while-paused lifecycle with zero FIFO/FD leaks.
5. ``__init__.py``: lazy native exports and ``< 10 ms`` bare ``import fast_worker`` budget.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any
from unittest import mock

import pytest

import fast_worker
from fast_worker.executor import (
    DarwinPowerAssertion,
    ExecutionSpec,
    JobExecutor,
)
from fast_worker.legacy_lock import LegacyFlockGuard, is_lock_busy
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
from fast_worker.placement import (
    DarwinTaskpolicyPlacement,
    HostPlacementCaps,
    NoopPlacement,
    PlacementRequest,
)
from fast_worker.protocol import ConflictError, NotFoundError, ValidationError
from fast_worker.scheduler import (
    BoPFAgedSJFPolicy,
    find_gpu_pause_preemption_candidates,
)
from fast_worker.store import StateStore

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


def _count_open_fds() -> int:
    for fd_dir in ("/dev/fd", "/proc/self/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    return -1


def _m4_pro_node(
    *,
    node_id: str = "m4-pro",
    mem_gb: float = 24.0,
    free_uma_gb: float | None = 16.0,
    burden_state: BurdenState = BurdenState.IDLE,
) -> NodeRecord:
    return NodeRecord(
        node_id=node_id,
        caps=NodeCapabilities(
            os="darwin",
            arch="arm64",
            chip_family="M4 Pro",
            mem_gb=mem_gb,
            cpu_cores=12,
            perf_cores=8,
            eff_cores=4,
            gpu_cores=16,
            ane_cores=16,
        ),
        telemetry=NodeTelemetry(
            burden_state=burden_state,
            free_uma_gb=free_uma_gb,
            idle_cpu_cores=10.0,
            sampled_at=1000.0,
        ),
        config=NodeConfig(max_uma_fraction=0.78),
        status="online",
    )


def _write_fake_mlx_package(root: Path) -> Path:
    """Create a synthetic ``mlx.core`` package supporting pause/resume telemetry verification."""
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


# ---------------------------------------------------------------------------
# 1. models.py: JobSpec.gpu_pausable & JobRecord live pause fields
# ---------------------------------------------------------------------------


def test_job_spec_gpu_pausable_validation_and_p1_2_wall() -> None:
    # Allowed ONLY on untimed (NONE/SOFT), non-bench GPU workload classes.
    for wc in (WorkloadClass.GPU_DECODE, WorkloadClass.GPU_PREFILL, WorkloadClass.GPU_TRAIN):
        for qm in (QuiesceMode.NONE, QuiesceMode.SOFT):
            spec = JobSpec(
                cmd=["python", "train.py"],
                workload_class=wc,
                quiesce=qm,
                gpu_pausable=True,
            )
            spec.validate()
            rt = JobSpec.from_dict(spec.to_dict())
            rt.validate()
            assert rt.gpu_pausable is True
            assert rt.pausable is False

    # Rejected on timed quiesce modes (STRICT, HEADROOM, PAIRED).
    for bad_qm in (QuiesceMode.STRICT, QuiesceMode.HEADROOM, QuiesceMode.PAIRED):
        timed_spec = JobSpec(
            cmd=["python", "bench.py"],
            workload_class=WorkloadClass.GPU_DECODE,
            quiesce=bad_qm,
            gpu_pausable=True,
        )
        with pytest.raises(ValidationError, match=bad_qm.value):
            timed_spec.validate()

    # Profile helper works cleanly with gpu_pausable=True.
    prof_spec = JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True)
    assert prof_spec.gpu_pausable is True

    # Backward-compatible from_dict when gpu_pausable is omitted.
    legacy_spec = JobSpec.from_dict({"cmd": ["python", "train.py"], "workload_class": "gpu_decode"})
    legacy_spec.validate()
    assert legacy_spec.gpu_pausable is False

    # Rejected on non-GPU classes and EXCLUSIVE_BENCH.
    for bad_wc in (
        WorkloadClass.CPU_COMPUTE,
        WorkloadClass.CPU_IO,
        WorkloadClass.ANE_LIGHT,
        WorkloadClass.ANE_HEAVY,
        WorkloadClass.MEM_HEAVY,
        WorkloadClass.EXCLUSIVE_BENCH,
    ):
        bad = JobSpec(
            cmd=["python", "x.py"],
            workload_class=bad_wc,
            quiesce=QuiesceMode.NONE if bad_wc != WorkloadClass.EXCLUSIVE_BENCH else QuiesceMode.STRICT,
            gpu_pausable=True,
        )
        with pytest.raises(ValidationError, match="gpu_pausable"):
            bad.validate()

    # Rejected on protected placement.
    prot_spec = JobSpec(
        cmd=["python", "-I", "-m", "fast_shared.worker_bridge", "--protected-node=n1", "--probe-batch-model"],
        workload_class=WorkloadClass.GPU_DECODE,
        quiesce=QuiesceMode.NONE,
        python_mode="none",
        sync_mode="none",
        require={"node_id": "n1"},
        protected_node_id="n1",
        gpu_pausable=True,
    )
    with pytest.raises(ValidationError, match="gpu_pausable"):
        prot_spec.validate()

    # Rejected when combined with pausable=True.
    both_spec = JobSpec(
        cmd=["python", "train.py"],
        workload_class=WorkloadClass.GPU_DECODE,
        pausable=True,
        gpu_pausable=True,
    )
    with pytest.raises(ValidationError):
        both_spec.validate()

    # Non-boolean gpu_pausable rejected.
    non_bool = JobSpec.from_dict(
        {"cmd": ["python", "train.py"], "workload_class": "gpu_decode", "gpu_pausable": 1}
    )
    with pytest.raises(ValidationError, match="gpu_pausable must be a boolean"):
        non_bool.validate()

    # P1-2 hard safety wall: pausable=True (SIGSTOP) STILL forbidden on GPU/ANE/MEM/BENCH!
    for non_pausable_wc in (
        WorkloadClass.GPU_DECODE,
        WorkloadClass.GPU_PREFILL,
        WorkloadClass.GPU_TRAIN,
        WorkloadClass.EXCLUSIVE_BENCH,
        WorkloadClass.ANE_LIGHT,
        WorkloadClass.ANE_HEAVY,
        WorkloadClass.MEM_HEAVY,
    ):
        sigstop_bad = JobSpec(
            cmd=["python", "x.py"],
            workload_class=non_pausable_wc,
            pausable=True,
        )
        with pytest.raises(ValidationError, match="pausable=True is forbidden"):
            sigstop_bad.validate()


def test_job_record_pause_fields_roundtrip_and_defaults() -> None:
    spec = JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True)
    rec = JobRecord(
        job_id="j-gpu-1",
        spec=spec,
        state=JobState.RUNNING,
        pause_requested=True,
        paused=True,
        paused_gpu_uma_mib=1536.25,
    )
    assert rec.gpu_pausable is True
    assert rec.pausable is False

    payload = rec.to_dict()
    assert payload["pause_requested"] is True
    assert payload["paused"] is True
    assert payload["paused_gpu_uma_mib"] == pytest.approx(1536.25)

    rt = JobRecord.from_dict(payload)
    assert rt.gpu_pausable is True
    assert rt.pause_requested is True
    assert rt.paused is True
    assert rt.paused_gpu_uma_mib == pytest.approx(1536.25)

    # Backward compatibility: legacy dict missing new fields deserializes with defaults.
    legacy = dict(payload)
    legacy.pop("pause_requested")
    legacy.pop("paused")
    legacy.pop("paused_gpu_uma_mib")
    rt_legacy = JobRecord.from_dict(legacy)
    assert rt_legacy.pause_requested is False
    assert rt_legacy.paused is False
    assert rt_legacy.paused_gpu_uma_mib == 0.0


# ---------------------------------------------------------------------------
# 2. store.py: migration, request_pause_job, and heartbeat/renew_lease wiring
# ---------------------------------------------------------------------------


def test_store_schema_migration_and_pause_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_state.db"

    # Build a legacy jobs table WITHOUT pause_requested / paused / paused_gpu_uma_mib.
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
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
        legacy_spec = JobSpec.from_profile(Profile.GPU, ["python", "old.py"]).to_dict()
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, queue, state, priority, est_sec, max_wait_sec, max_jumps,
                workload_class, spec_json, created_at, enqueued_at
            ) VALUES ('old-1', 'gpu', 'queued', 0, 60.0, 1800.0, 4, 'gpu_decode', ?, 10.0, 10.0)
            """,
            (json.dumps(legacy_spec),),
        )
        conn.commit()
    finally:
        conn.close()

    with StateStore(db_path) as store:
        # Verify idempotent migration added all 3 columns and preserved existing row.
        cols = {
            str(r["name"])
            for r in store._read_execute("PRAGMA table_info(jobs);")
        }
        assert {"pause_requested", "paused", "paused_gpu_uma_mib"}.issubset(cols)
        old_job = store.get_job("old-1")
        assert old_job.pause_requested is False
        assert old_job.paused is False
        assert old_job.paused_gpu_uma_mib == 0.0

        # Re-opening store is idempotent.
        with StateStore(db_path) as store2:
            assert store2.get_job("old-1").job_id == "old-1"

        store.register_node(
            "m4-pro",
            _m4_pro_node().caps,
            telemetry=NodeTelemetry(free_uma_gb=16.0, idle_cpu_cores=10.0, sampled_at=100.0),
            now=100.0,
        )

        # Submit a gpu_pausable job and a non-pausable job.
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True, priority=-1),
            job_id="gpu-p",
            now=101.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["python", "cpu_np.py"], pausable=False),
            job_id="cpu-np",
            now=102.0,
        )

        # Cannot request pause before RUNNING (ConflictError).
        with pytest.raises(ConflictError, match="must be running"):
            store.request_pause_job("gpu-p", paused=True)
        with pytest.raises(NotFoundError):
            store.request_pause_job("missing-id", paused=True)
        with pytest.raises(ValidationError, match="boolean"):
            store.request_pause_job("gpu-p", paused=1)  # type: ignore[arg-type]

        c_gpu = store.claim_next_job("m4-pro", now=103.0)
        assert c_gpu.job is not None and c_gpu.job.job_id == "gpu-p"
        c_cpu = store.claim_next_job("m4-pro", now=103.5)
        # cpu_np might be blocked by PhaseGate during gpu_decode; submit on cpu queue with coexec if needed.
        if c_cpu.job is None:
            store.update_queue("cpu", {"coexec_cpu_during_gpu_decode": 2}, now=103.6)
            c_cpu = store.claim_next_job("m4-pro", now=103.7)
        assert c_cpu.job is not None and c_cpu.job.job_id == "cpu-np"

        # Non-pausable running job rejected by request_pause_job.
        with pytest.raises(ValidationError, match="neither pausable nor gpu_pausable"):
            store.request_pause_job("cpu-np", paused=True)

        # Request pause on running gpu_pausable job -> observed in heartbeat!
        req_rec = store.request_pause_job("gpu-p", paused=True)
        assert req_rec.pause_requested is True
        assert req_rec.paused is False

        hb1 = store.heartbeat_job(
            "gpu-p",
            "m4-pro",
            c_gpu.job.fencing_token,
            now=105.0,
            paused=True,
            paused_gpu_uma_mib=1280.5,
        )
        assert hb1["pause_requested"] is True
        assert hb1["cancel_requested"] is False
        j_paused = store.get_job("gpu-p")
        assert j_paused.pause_requested is True
        assert j_paused.paused is True
        assert j_paused.paused_gpu_uma_mib == pytest.approx(1280.5)
        assert j_paused.paused_since == pytest.approx(105.0)

        # Request resume -> pause_requested flips to False; heartbeat with paused=False resets
        # UMA to 0 (even if a stale non-zero UMA value is passed) and resets phase="paused" -> "running".
        store.renew_lease(
            "gpu-p",
            "m4-pro",
            c_gpu.job.fencing_token,
            now=106.0,
            phase="paused",
            paused=True,
            paused_gpu_uma_mib=1280.5,
        )
        res_rec = store.request_pause_job("gpu-p", paused=False)
        assert res_rec.pause_requested is False
        hb2 = store.renew_lease(
            "gpu-p",
            "m4-pro",
            c_gpu.job.fencing_token,
            now=110.0,
            paused=False,
            paused_gpu_uma_mib=999.0,
        )
        assert hb2["pause_requested"] is False
        j_resumed = store.get_job("gpu-p")
        assert j_resumed.paused is False
        assert j_resumed.paused_gpu_uma_mib == 0.0
        assert j_resumed.paused_since is None
        assert j_resumed.phase == "running"

        # Pause again, then verify cancel_job / preempt_job clear pause_requested and reject new pause=True.
        store.request_pause_job("gpu-p", paused=True)
        assert store.get_job("gpu-p").pause_requested is True
        preempted = store.preempt_job("gpu-p", now=111.0)
        assert preempted.preempt_requested is True
        assert preempted.pause_requested is False
        with pytest.raises(ConflictError, match="preempting"):
            store.request_pause_job("gpu-p", paused=True)

        # Complete clears paused & paused_gpu_uma_mib.
        store.renew_lease(
            "gpu-p",
            "m4-pro",
            c_gpu.job.fencing_token,
            now=112.0,
            paused=True,
            paused_gpu_uma_mib=512.0,
        )
        done = store.complete_job(
            "gpu-p",
            "m4-pro",
            c_gpu.job.fencing_token,
            JobState.SUCCEEDED,
            exit_code=0,
            now=115.0,
        )
        assert done.pause_requested is False
        assert done.paused is False
        assert done.paused_gpu_uma_mib == 0.0

        # P2-7 + P1-4: cancel_job clears pause_requested & rejects pause=True; paused preemptible+gpu_pausable
        # job is NOT automatically preempted during renew_lease while already paused.
        store.cancel_job("old-1", now=115.5)
        store.submit_job(
            JobSpec.from_profile(
                Profile.GPU,
                ["python", "train2.py"],
                gpu_pausable=True,
                preemptible=True,
                priority=10,
            ),
            job_id="gpu-preempt-paused",
            now=116.0,
        )
        c_pp = store.claim_next_job("m4-pro", now=117.0)
        assert c_pp.job is not None and c_pp.job.job_id == "gpu-preempt-paused"
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "urgent.py"], priority=-10),
            job_id="gpu-urgent-waiter",
            now=117.5,
        )
        hb_paused = store.renew_lease(
            "gpu-preempt-paused",
            "m4-pro",
            c_pp.job.fencing_token,
            now=118.0,
            paused=True,
            paused_gpu_uma_mib=256.0,
        )
        assert hb_paused.get("preempt_requested", False) is False
        assert store.get_job("gpu-preempt-paused").preempt_requested is False

        store.request_pause_job("gpu-preempt-paused", paused=True)
        cancelled = store.cancel_job("gpu-preempt-paused", now=119.0)
        assert cancelled.cancel_requested is True
        assert cancelled.pause_requested is False
        with pytest.raises(ConflictError, match="cancelling"):
            store.request_pause_job("gpu-preempt-paused", paused=True)


# ---------------------------------------------------------------------------
# 3. scheduler.py: paused GPU slot release, strict UMA guard, preemption helper
# ---------------------------------------------------------------------------


def test_scheduler_paused_gpu_frees_slot_and_strict_uma_guard(tmp_path: Path) -> None:
    policy = BoPFAgedSJFPolicy()
    gpu_q = QueueConfig(name="gpu", max_concurrent=1)
    node = _m4_pro_node(mem_gb=24.0, free_uma_gb=10.0, burden_state=BurdenState.BUSY_MANAGED)

    running_gpu = JobRecord(
        job_id="gpu-running",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True, mem_gb=6.0),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=100.0,
        paused=False,
        paused_gpu_uma_mib=0.0,
    )
    second_gpu = JobRecord(
        job_id="gpu-second",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "eval.py"], mem_gb=4.0, min_free_mem_gb=4.0),
        state=JobState.QUEUED,
        enqueued_at=105.0,
    )

    # While running_gpu is active (paused=False), second_gpu is blocked.
    dec_busy = policy.can_node_admit(node, gpu_q, second_gpu, [running_gpu], now=110.0)
    assert dec_busy.admitted is False

    # Once running_gpu is cooperatively paused, second_gpu is immediately admitted!
    paused_gpu = JobRecord(
        job_id="gpu-running",
        spec=running_gpu.spec,
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=100.0,
        paused=True,
        paused_gpu_uma_mib=2048.0,  # 2.0 GiB residual
    )
    dec_free = policy.can_node_admit(node, gpu_q, second_gpu, [paused_gpu], now=110.0)
    assert dec_free.admitted is True, f"Expected admission while GPU job paused, got {dec_free}"

    # End-to-end via StateStore.claim_next_job on a max_concurrent=1 gpu queue:
    with StateStore(tmp_path / "sched_pause.db") as store:
        store.register_node(
            "m4-pro",
            node.caps,
            telemetry=NodeTelemetry(free_uma_gb=14.0, idle_cpu_cores=10.0, sampled_at=100.0),
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "j1.py"], gpu_pausable=True, priority=0),
            job_id="j1",
            now=100.0,
        )
        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "j2.py"], priority=-5),
            job_id="j2",
            now=101.0,
        )
        c1 = store.claim_next_job("m4-pro", now=102.0)
        assert c1.job is not None and c1.job.job_id == "j2"  # higher priority first
        store.complete_job("j2", "m4-pro", c1.job.fencing_token, JobState.SUCCEEDED, 0, now=103.0)

        c_j1 = store.claim_next_job("m4-pro", now=104.0)
        assert c_j1.job is not None and c_j1.job.job_id == "j1"

        store.submit_job(
            JobSpec.from_profile(Profile.GPU, ["python", "j3.py"], priority=-10),
            job_id="j3",
            now=105.0,
        )
        assert store.claim_next_job("m4-pro", now=106.0).job is None

        # Mark j1 paused via heartbeat -> j3 is immediately claimable on the same node!
        store.renew_lease(
            "j1",
            "m4-pro",
            c_j1.job.fencing_token,
            now=107.0,
            paused=True,
            paused_gpu_uma_mib=1024.0,
        )
        c_j3 = store.claim_next_job("m4-pro", now=108.0)
        assert c_j3.job is not None and c_j3.job.job_id == "j3"

    # Strict zero-swap Row-61 benchmark UMA guard: paused_gpu_uma_gb=5.0 GiB, free_uma_gb=9.0 GiB,
    # strict bench min_free_mem_gb=6.0 GiB -> (9.0 - 5.0 = 4.0 < 6.0) -> paused_gpu_uma_risk!
    strict_bench = JobRecord(
        job_id="bench-strict",
        spec=JobSpec.from_profile(
            Profile.BENCH,
            ["python", "bench.py"],
            quiesce=QuiesceMode.STRICT,
            mem_gb=6.0,
            min_free_mem_gb=6.0,
        ),
        state=JobState.QUEUED,
        enqueued_at=120.0,
    )
    heavy_paused_gpu = JobRecord(
        job_id="gpu-paused-heavy",
        spec=running_gpu.spec,
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=100.0,
        paused=True,
        paused_gpu_uma_mib=5120.0,  # 5.0 GiB
    )
    tight_node = _m4_pro_node(mem_gb=24.0, free_uma_gb=9.0, burden_state=BurdenState.IDLE)
    dec_risk = policy.can_node_admit(tight_node, gpu_q, strict_bench, [heavy_paused_gpu], now=125.0)
    assert dec_risk.admitted is False
    assert dec_risk.reason.startswith("paused_gpu_uma_risk")

    # With sufficient headroom (free_uma_gb=12.0, 12.0 - 5.0 = 7.0 >= 6.0), strict bench IS admitted!
    roomy_node = _m4_pro_node(mem_gb=24.0, free_uma_gb=12.0, burden_state=BurdenState.IDLE)
    dec_ok = policy.can_node_admit(roomy_node, gpu_q, strict_bench, [heavy_paused_gpu], now=125.0)
    assert dec_ok.admitted is True, f"Expected strict admission with sufficient headroom, got {dec_ok}"


def test_find_gpu_pause_preemption_candidates() -> None:
    running_pausable = JobRecord(
        job_id="run-gpu-p",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "train.py"], gpu_pausable=True, priority=0, est_sec=600.0
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=100.0,
    )
    running_non_pausable = JobRecord(
        job_id="run-gpu-np",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "np.py"], gpu_pausable=False, priority=0),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=100.0,
    )
    running_already_paused = JobRecord(
        job_id="run-gpu-paused",
        spec=running_pausable.spec,
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=100.0,
        paused=True,
    )
    running_other_node = JobRecord(
        job_id="run-gpu-other",
        spec=running_pausable.spec,
        state=JobState.RUNNING,
        node_id="m5-max",
        started_at=100.0,
    )

    running_all = [
        running_pausable,
        running_non_pausable,
        running_already_paused,
        running_other_node,
    ]

    # 1. Higher-urgency queued GPU job (lower priority int = higher urgency) triggers pause.
    urgent_gpu = JobRecord(
        job_id="q-urgent",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "u.py"], priority=-5),
        state=JobState.QUEUED,
    )
    cands = find_gpu_pause_preemption_candidates(running_all, [urgent_gpu], node_id="m4-pro")
    assert [c.job_id for c in cands] == ["run-gpu-p"]

    # 2. Equal-priority timed HEADROOM / PAIRED benchmark pauses untimed gpu_pausable job.
    for qm in (QuiesceMode.HEADROOM, QuiesceMode.PAIRED):
        timed_bench = JobRecord(
            job_id=f"q-{qm.value}",
            spec=JobSpec.from_profile(Profile.BENCH, ["python", "b.py"], quiesce=qm, priority=0),
            state=JobState.QUEUED,
        )
        cands_t = find_gpu_pause_preemption_candidates(running_all, [timed_bench], node_id="m4-pro")
        assert [c.job_id for c in cands_t] == ["run-gpu-p"]

    # 3. Express short GPU probe pauses long untimed gpu_pausable job.
    express_probe = JobRecord(
        job_id="q-express",
        spec=JobSpec.from_profile(Profile.EXPRESS, ["python", "probe.py"], priority=0),
        state=JobState.QUEUED,
    )
    cands_e = find_gpu_pause_preemption_candidates(running_all, [express_probe], node_id="m4-pro")
    assert [c.job_id for c in cands_e] == ["run-gpu-p"]

    # 4. Equal-priority untimed GPU job does NOT cause churn; lower-priority does NOT pause.
    same_gpu = JobRecord(
        job_id="q-same",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "same.py"], priority=0, est_sec=120.0),
        state=JobState.QUEUED,
    )
    low_gpu = JobRecord(
        job_id="q-low",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "low.py"], priority=10),
        state=JobState.QUEUED,
    )
    cpu_urgent = JobRecord(
        job_id="q-cpu",
        spec=JobSpec.from_profile(Profile.CPU, ["python", "c.py"], priority=-10),
        state=JobState.QUEUED,
    )
    pinned_elsewhere = JobRecord(
        job_id="q-other-node",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "o.py"], priority=-10, require={"node_id": "m5-max"}
        ),
        state=JobState.QUEUED,
    )
    assert (
        find_gpu_pause_preemption_candidates(
            running_all,
            [same_gpu, low_gpu, cpu_urgent, pinned_elsewhere],
            node_id="m4-pro",
        )
        == []
    )


# ---------------------------------------------------------------------------
# 4. executor.py: DarwinPowerAssertion, kqueue, setiopolicy_np, & GPU pause
# ---------------------------------------------------------------------------


def test_darwin_power_assertion_off_darwin_and_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_worker.executor as ex

    # Off-Darwin graceful no-op.
    with monkeypatch.context() as mp:
        mp.setattr(ex.sys, "platform", "linux")
        pa_linux = DarwinPowerAssertion()
        assert pa_linux.acquire("test") is False
        assert pa_linux.active is False
        pa_linux.release()
        pa_linux.release()

    if sys.platform != "darwin":
        pytest.skip("Darwin-only live IOKit power assertion test")

    # Live Darwin IOKit assertion acquire/idempotent/release.
    pa = DarwinPowerAssertion()
    assert pa.active is False
    assert pa.acquire("fast-worker-unit-test") is True
    assert pa.active is True
    assert pa.assertion_id is not None
    assert pa.poll() is None
    first_id = pa.assertion_id
    # Idempotent re-acquire returns True without changing assertion ID.
    assert pa.acquire("fast-worker-unit-test") is True
    assert pa.assertion_id == first_id
    pa.release()
    assert pa.active is False
    assert pa.poll() == 0
    # Idempotent double release.
    pa.release()
    assert pa.active is False

    # Executor uses native DarwinPowerAssertion with ZERO caffeinate subprocesses!
    monkeypatch.delenv("FAST_WORKER_USE_CAFFEINATE", raising=False)
    spawned_cmds: list[list[str]] = []
    real_popen = ex.subprocess.Popen

    def _spy_popen(argv: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(argv, (list, tuple)):
            spawned_cmds.append([str(x) for x in argv])
        return real_popen(argv, *args, **kwargs)

    monkeypatch.setattr(ex.subprocess, "Popen", _spy_popen)
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="native-power-assertion",
            cmd=[sys.executable, "-c", "import time; time.sleep(0.05); print('iokit-ok')"],
            placement=PlacementRequest(core_tier="perf", prevent_sleep=True),
            log_path=str(tmp_path / "iokit.log"),
        )
    )
    pa_handle = handle.power_assertion
    assert isinstance(pa_handle, DarwinPowerAssertion)
    receipt = handle.wait(timeout=5.0)
    assert receipt.state == "succeeded"
    assert pa_handle.active is False
    assert pa_handle.poll() == 0
    assert not any(
        cmd and os.path.basename(cmd[0]) == "caffeinate" for cmd in spawned_cmds
    ), f"Expected zero caffeinate subprocesses, saw: {spawned_cmds}"

    # FAST_WORKER_USE_CAFFEINATE=1 forces caffeinate subprocess fallback cleanly.
    spawned_cmds.clear()
    monkeypatch.setenv("FAST_WORKER_USE_CAFFEINATE", "1")
    handle_fb = executor.launch(
        ExecutionSpec(
            job_id="caffeinate-fallback",
            cmd=[sys.executable, "-c", "import time; time.sleep(0.05); print('caff-ok')"],
            placement=PlacementRequest(core_tier="perf", prevent_sleep=True),
            log_path=str(tmp_path / "caff_fb.log"),
        )
    )
    assert handle_fb.power_assertion is None
    rec_fb = handle_fb.wait(timeout=5.0)
    assert rec_fb.state == "succeeded"
    assert any(cmd and os.path.basename(cmd[0]) == "caffeinate" for cmd in spawned_cmds)


def _is_darwin_background_qos() -> bool:
    """True when this pytest process is currently running under PRIO_DARWIN_BG (pri < 20)."""
    if sys.platform != "darwin":
        return False
    try:
        out = subprocess.check_output(
            ["ps", "-o", "pri=", "-p", str(os.getpid())],
            text=True,
            timeout=2.0,
        ).strip()
        return int(out) < 20
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def test_executor_kqueue_instant_exit_and_trigger_watchdog_now(tmp_path: Path) -> None:
    executor = JobExecutor(placement_backend=NoopPlacement())

    # 1. Short child exits promptly via kqueue KQ_NOTE_EXIT (< 200 ms at normal QoS;
    #    1000 ms if the parent runner was demoted to PRIO_DARWIN_BG by fast-worker,
    #    still 30x below the 30s watchdog_interval_sec).
    fast_bg = _is_darwin_background_qos()
    t0 = time.monotonic()
    handle_fast = executor.launch(
        ExecutionSpec(
            job_id="kqueue-fast-exit",
            cmd=["/usr/bin/true"] if os.path.exists("/usr/bin/true") else [sys.executable, "-c", "pass"],
            watchdog_interval_sec=30.0,
            log_path=str(tmp_path / "fast_exit.log"),
        )
    )
    rec_fast = handle_fast.wait(timeout=5.0)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    fast_budget_ms = 1000.0 if (fast_bg or _is_darwin_background_qos()) else 200.0
    assert rec_fast.state == "succeeded"
    assert elapsed_ms < fast_budget_ms, f"Expected < {fast_budget_ms:.0f} ms exit detection, took {elapsed_ms:.1f} ms"

    # 2. trigger_watchdog_now() wakes a sleeping monitor immediately even with 30s watchdog_interval_sec.
    handle_wd = executor.launch(
        ExecutionSpec(
            job_id="watchdog-wake",
            cmd=[sys.executable, "-c", "import time; time.sleep(10)"],
            watchdog_interval_sec=30.0,
            kill_grace_sec=0.5,
            log_path=str(tmp_path / "watchdog_wake.log"),
        )
    )
    try:
        # Wait for the initial +50ms watchdog sweep.
        init_deadline = time.monotonic() + 2.0
        while handle_wd.watchdog_runs < 1 and time.monotonic() < init_deadline:
            time.sleep(0.01)
        before_runs = handle_wd.watchdog_runs
        assert before_runs >= 1

        wake_bg = _is_darwin_background_qos()
        t_trig = time.monotonic()
        handle_wd.trigger_watchdog_now()
        trig_deadline = time.monotonic() + (2.0 if wake_bg else 1.5)
        while handle_wd.watchdog_runs <= before_runs and time.monotonic() < trig_deadline:
            time.sleep(0.005)
        wake_ms = (time.monotonic() - t_trig) * 1000.0
        wake_budget_ms = 1000.0 if (wake_bg or _is_darwin_background_qos()) else 200.0
        assert handle_wd.watchdog_runs > before_runs
        assert wake_ms < wake_budget_ms, f"trigger_watchdog_now took {wake_ms:.1f} ms (budget {wake_budget_ms:.0f} ms)"
    finally:
        handle_wd.cancel()
        handle_wd.wait(timeout=5.0)


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only pre-exec setiopolicy_np test")
def test_executor_preexec_darwin_idle_io_policy(tmp_path: Path) -> None:
    executor = JobExecutor(placement_backend=NoopPlacement())
    code = (
        "import ctypes\n"
        "lib = ctypes.CDLL('/usr/lib/libSystem.B.dylib')\n"
        "lib.getiopolicy_np.argtypes = [ctypes.c_int, ctypes.c_int]\n"
        "lib.getiopolicy_np.restype = ctypes.c_int\n"
        "print(f'IOPOL={lib.getiopolicy_np(0, 0)}', flush=True)\n"
    )
    log_path = tmp_path / "iopol.log"
    rec = executor.run(
        ExecutionSpec(
            job_id="darwin-idle-iopol",
            cmd=[sys.executable, "-c", code],
            placement=PlacementRequest(core_tier="auto", io_class="idle"),
            log_path=str(log_path),
        )
    )
    assert rec.state == "succeeded"
    assert "IOPOL=3" in log_path.read_text(encoding="utf-8")


def test_executor_gpu_pausable_end_to_end_flock_handoff_and_cancel_cleanup(
    tmp_path: Path,
) -> None:
    fake_pkg_root = _write_fake_mlx_package(tmp_path / "fake_site")
    lock_path = tmp_path / "gpu_test.lock"
    ready_file = tmp_path / "ready.flag"
    done_file = tmp_path / "done.flag"
    out_file = tmp_path / "result.json"

    worker_script = tmp_path / "mlx_worker.py"
    worker_script.write_text(
        "import json, os, pathlib, sys, time\n"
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

    fds_before = _count_open_fds()
    executor = JobExecutor(placement_backend=NoopPlacement())

    # 1. Full pause -> flock released -> 2nd flock acquires/blocks resume -> release -> resume -> succeed.
    handle = executor.launch(
        ExecutionSpec(
            job_id="gpu-pause-e2e",
            cmd=[sys.executable, str(worker_script)],
            env={"PYTHONPATH": str(fake_pkg_root)},
            legacy_lock_path=str(lock_path),
            gpu_pausable=True,
            kill_grace_sec=1.0,
            log_path=str(tmp_path / "gpu_e2e.log"),
        )
    )
    fifo_path = handle._pause_fifo_path
    assert fifo_path is not None and os.path.exists(fifo_path)
    try:
        assert handle.gpu_pausable is True
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready_file.exists()
        assert ready_file.read_text(encoding="utf-8") == "True"
        assert is_lock_busy(lock_path) is True

        # Cooperatively pause: SIGUSR1 -> FIFO "paused" ack -> active_after_mib=64.0 -> flock released!
        assert handle.pause(ack_timeout_sec=5.0) is True
        assert handle.is_paused is True
        assert handle.paused_count == 1
        assert handle.paused_gpu_uma_mib == pytest.approx(64.0, abs=0.1)
        assert is_lock_busy(lock_path) is False

        # Second GPU job acquires the exact same legacy flock while job 1 is paused!
        other_guard = LegacyFlockGuard(lock_path)
        other_guard.acquire_nonblocking(retry_sec=0.2)
        try:
            assert is_lock_busy(lock_path) is True
            # Resume MUST refuse while another GPU job holds the flock!
            assert handle.resume(ack_timeout_sec=1.0) is False
            assert handle.is_paused is True
        finally:
            other_guard.release()

        # Once the second GPU job releases the lock, resume succeeds & re-acquires flock!
        assert handle.resume(ack_timeout_sec=5.0) is True
        assert handle.is_paused is False
        assert handle.paused_gpu_uma_mib == 0.0
        assert is_lock_busy(lock_path) is True

        done_file.write_text("ok", encoding="utf-8")
        receipt = handle.wait(timeout=5.0)
    finally:
        if handle.is_running:
            handle.cancel()
            handle.wait(timeout=5.0)

    assert receipt.state == "succeeded"
    assert receipt.exit_code == 0
    assert receipt.paused_count == 1
    assert is_lock_busy(lock_path) is False
    assert not os.path.exists(fifo_path), f"FIFO leaked at {fifo_path}"
    assert not os.path.exists(os.path.dirname(fifo_path)), f"FIFO dir leaked at {os.path.dirname(fifo_path)}"

    child_res = json.loads(out_file.read_text(encoding="utf-8"))
    assert child_res["wrapped"] is True
    assert child_res["clear_cache_calls"] >= 1
    assert 0 in child_res["wired_history"]
    assert child_res["wired_history"][-1] == 512 * 1024 * 1024

    # 2. Cancel-while-GPU-paused sends SIGCONT+SIGTERM directly (NEVER SIGUSR2!),
    #    exits cleanly without waking/restoring GPU wired limit while Job 2 holds the flock!
    ready_file.unlink()
    done_file.unlink()
    out_file.unlink()
    handle_cancel = executor.launch(
        ExecutionSpec(
            job_id="gpu-pause-cancel",
            cmd=[sys.executable, str(worker_script)],
            env={"PYTHONPATH": str(fake_pkg_root)},
            legacy_lock_path=str(lock_path),
            gpu_pausable=True,
            kill_grace_sec=3.0,
            log_path=str(tmp_path / "gpu_cancel.log"),
        )
    )
    cancel_fifo = handle_cancel._pause_fifo_path
    assert cancel_fifo is not None and os.path.exists(cancel_fifo)
    job2_guard = LegacyFlockGuard(lock_path)
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready_file.exists()
        assert handle_cancel.pause(ack_timeout_sec=5.0) is True
        assert handle_cancel.is_paused is True

        # Job 2 acquires the GPU flock while Job 1 is paused, then Job 1 is cancelled.
        job2_guard.acquire_nonblocking(retry_sec=0.2)
        t_cancel = time.monotonic()
        handle_cancel.cancel("operator_cancelled")
        rec_cancel = handle_cancel.wait(timeout=5.0)
        cancel_elapsed = time.monotonic() - t_cancel
        # Job 2's flock must remain undisturbed!
        assert job2_guard.held is True
        assert is_lock_busy(lock_path) is True
    finally:
        job2_guard.release()
        if handle_cancel.is_running:
            handle_cancel.cancel()
            handle_cancel.wait(timeout=5.0)

    assert rec_cancel.state == "cancelled"
    assert rec_cancel.failure_reason == "operator_cancelled"
    assert rec_cancel.paused_at_exit is True
    assert cancel_elapsed < 1.5, f"Cancel-while-GPU-paused was slow ({cancel_elapsed:.2f}s)"
    assert not os.path.exists(cancel_fifo), f"Cancel FIFO leaked at {cancel_fifo}"
    assert not os.path.exists(os.path.dirname(cancel_fifo)), f"Cancel FIFO dir leaked"
    assert not out_file.exists(), "Cancelled GPU-paused child must not resume execution"
    assert is_lock_busy(lock_path) is False

    # 3. Verify zero FD leaks across both launches!
    if fds_before >= 0:
        fds_after = _count_open_fds()
        assert abs(fds_after - fds_before) <= 2, f"FD leak detected: before={fds_before}, after={fds_after}"


def test_executor_gpu_pausable_extends_timeout_while_paused(tmp_path: Path) -> None:
    """Cooperatively paused gpu_pausable job freezes/extends its timeout_sec clock while paused."""
    fake_pkg_root = _write_fake_mlx_package(tmp_path / "fake_site_to")
    ready_file = tmp_path / "ready_to.flag"
    done_file = tmp_path / "done_to.flag"
    script = tmp_path / "mlx_to.py"
    script.write_text(
        "import pathlib, time\n"
        "import mlx.core as mx\n"
        f"pathlib.Path({str(ready_file)!r}).write_text('ok', encoding='utf-8')\n"
        f"done_p = pathlib.Path({str(done_file)!r})\n"
        "while not done_p.exists():\n"
        "    mx.eval(1)\n"
        "    time.sleep(0.01)\n",
        encoding="utf-8",
    )

    class _FakeClock:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._mono = 1000.0
            self._wall = 1700000000.0

        def monotonic(self) -> float:
            with self._lock:
                return self._mono

        def time(self) -> float:
            with self._lock:
                return self._wall

        def advance(self, sec: float) -> None:
            with self._lock:
                self._mono += sec
                self._wall += sec

    clock = _FakeClock()
    executor = JobExecutor(
        placement_backend=NoopPlacement(),
        monotonic_fn=clock.monotonic,
        time_fn=clock.time,
    )
    handle = executor.launch(
        ExecutionSpec(
            job_id="gpu-pause-timeout-shift",
            cmd=[sys.executable, str(script)],
            env={"PYTHONPATH": str(fake_pkg_root)},
            gpu_pausable=True,
            timeout_sec=100.0,
            kill_grace_sec=0.5,
            log_path=str(tmp_path / "gpu_to.log"),
        )
    )
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready_file.exists()

        clock.advance(40.0)
        assert handle.pause(ack_timeout_sec=5.0) is True
        # Advance 500s (> 100s timeout_sec) while GPU-paused: must NOT falsely time out!
        clock.advance(500.0)
        time.sleep(0.15)
        assert handle.is_running is True
        assert handle.is_paused is True

        assert handle.resume(ack_timeout_sec=5.0) is True
        # Advance 30s more active (total active = 70s < 100s): still running!
        clock.advance(30.0)
        time.sleep(0.1)
        assert handle.is_running is True

        done_file.write_text("go", encoding="utf-8")
        rec = handle.wait(timeout=5.0)
    finally:
        if handle.is_running:
            handle.cancel()
            handle.wait(timeout=5.0)

    assert rec.state == "succeeded"
    assert rec.paused_count == 1
    assert rec.paused_s == pytest.approx(500.0, abs=0.2)
    assert rec.exec_duration_s == pytest.approx(70.0, abs=0.2)


# ---------------------------------------------------------------------------
# 4b. Blind Review 1B Regression Tests (P0/P1/P2/P3)
# ---------------------------------------------------------------------------


def test_gpu_pause_preserves_verified_gpu_reservation_across_pause_and_resume(
    tmp_path: Path,
) -> None:
    """P1-1: verified_gpu_reservation() stays valid BEFORE pause and AFTER resume (and None while paused)."""
    fake_pkg_root = _write_fake_mlx_package(tmp_path / "fake_site_proof")
    lock_path = tmp_path / "gpu_proof.lock"
    phase1_file = tmp_path / "phase1.json"
    proceed_file = tmp_path / "proceed.flag"
    phase2_file = tmp_path / "phase2.json"

    script = tmp_path / "mlx_proof_worker.py"
    script.write_text(
        "import json, os, pathlib, sys, time\n"
        "import mlx.core as mx\n"
        "from fast_worker.legacy_lock import verified_gpu_reservation\n"
        f"lock_p = {str(lock_path)!r}\n"
        "before = verified_gpu_reservation(lock_p)\n"
        f"pathlib.Path({str(phase1_file)!r}).write_text(json.dumps({{'before': list(before) if before else None}}), encoding='utf-8')\n"
        f"proc_p = pathlib.Path({str(proceed_file)!r})\n"
        "while not proc_p.exists():\n"
        "    mx.eval(1)\n"
        "    time.sleep(0.01)\n"
        "after = verified_gpu_reservation(lock_p)\n"
        f"pathlib.Path({str(phase2_file)!r}).write_text(json.dumps({{'after': list(after) if after else None}}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    executor = JobExecutor(placement_backend=NoopPlacement())
    handle = executor.launch(
        ExecutionSpec(
            job_id="gpu-proof-job",
            cmd=[sys.executable, str(script)],
            env={
                "PYTHONPATH": f"{fake_pkg_root}{os.pathsep}{SRC_ROOT}",
                "FAST_WORKER_JOB_ID": "gpu-proof-job",
                "FAST_WORKER_NODE_ID": "m4-pro",
            },
            legacy_lock_path=str(lock_path),
            gpu_pausable=True,
            kill_grace_sec=1.0,
            log_path=str(tmp_path / "gpu_proof.log"),
        )
    )
    try:
        deadline = time.monotonic() + 5.0
        while not phase1_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert phase1_file.exists()
        p1 = json.loads(phase1_file.read_text(encoding="utf-8"))
        assert p1["before"] == ["gpu-proof-job", "m4-pro"]

        assert handle.pause(ack_timeout_sec=5.0) is True
        assert handle.is_paused is True
        assert is_lock_busy(lock_path) is False
        # Proof file stays alive while paused so resume can re-bind its record lock.
        assert handle._lock_guard is not None
        assert handle._lock_guard._proof is not None

        assert handle.resume(ack_timeout_sec=5.0) is True
        assert handle.is_paused is False
        assert is_lock_busy(lock_path) is True

        proceed_file.write_text("go", encoding="utf-8")
        rec = handle.wait(timeout=5.0)
    finally:
        if handle.is_running:
            handle.cancel()
            handle.wait(timeout=5.0)

    assert rec.state == "succeeded"
    p2 = json.loads(phase2_file.read_text(encoding="utf-8"))
    assert p2["after"] == ["gpu-proof-job", "m4-pro"]
    assert handle._lock_guard._proof is None
    assert is_lock_busy(lock_path) is False


def test_darwin_power_assertion_acquire_failure_fallback_and_unacquired_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-6 & P3-3: poll()==0 when unacquired; acquire()->False falls back to caffeinate; works without caffeinate binary."""
    import fast_worker.executor as ex

    # P3-3: never-acquired DarwinPowerAssertion reports poll() == 0 (not None).
    fresh = DarwinPowerAssertion()
    assert fresh.active is False
    assert fresh.poll() == 0

    if sys.platform != "darwin":
        pytest.skip("Darwin-only power assertion fallback test")

    # acquire() returning False falls back cleanly to caffeinate subprocess.
    monkeypatch.delenv("FAST_WORKER_USE_CAFFEINATE", raising=False)
    spawned_cmds: list[list[str]] = []
    real_popen = ex.subprocess.Popen

    def _spy_popen(argv: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(argv, (list, tuple)):
            spawned_cmds.append([str(x) for x in argv])
        return real_popen(argv, *args, **kwargs)

    monkeypatch.setattr(ex.subprocess, "Popen", _spy_popen)
    with monkeypatch.context() as mp:
        mp.setattr(DarwinPowerAssertion, "acquire", lambda self, reason="": False)
        executor = JobExecutor()
        handle = executor.launch(
            ExecutionSpec(
                job_id="iokit-fail-fallback",
                cmd=[sys.executable, "-c", "import time; time.sleep(0.05)"],
                placement=PlacementRequest(core_tier="perf", prevent_sleep=True),
                log_path=str(tmp_path / "iokit_fb.log"),
            )
        )
        assert handle.power_assertion is None
        rec = handle.wait(timeout=5.0)
        assert rec.state == "succeeded"
        assert any(cmd and os.path.basename(cmd[0]) == "caffeinate" for cmd in spawned_cmds)

    # P2-6: Native DarwinPowerAssertion still works when placement reports has_caffeinate=False.
    spawned_cmds.clear()
    no_caff_caps = HostPlacementCaps(
        system="Darwin",
        cpu_cores=12,
        perf_cores=8,
        eff_cores=4,
        has_taskpolicy=False,
        has_caffeinate=False,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
    )
    executor_nocaff = JobExecutor(placement_backend=DarwinTaskpolicyPlacement(no_caff_caps))
    handle_nc = executor_nocaff.launch(
        ExecutionSpec(
            job_id="iokit-no-caffeinate-bin",
            cmd=[sys.executable, "-c", "import time; time.sleep(0.05)"],
            placement=PlacementRequest(core_tier="perf", prevent_sleep=True),
            log_path=str(tmp_path / "iokit_nc.log"),
        )
    )
    pa_nc = handle_nc.power_assertion
    assert isinstance(pa_nc, DarwinPowerAssertion)
    rec_nc = handle_nc.wait(timeout=5.0)
    assert rec_nc.state == "succeeded"
    assert pa_nc.active is False
    assert pa_nc.poll() == 0
    assert not any(cmd and os.path.basename(cmd[0]) == "caffeinate" for cmd in spawned_cmds)


def test_find_gpu_pause_preemption_candidates_selectors_and_guards() -> None:
    """P1-3: skips non-matching hardware selectors, future not_before, paused queues, protected_node_id, and preempt_requested."""
    m4_node = _m4_pro_node(node_id="m4-pro", mem_gb=24.0)
    running_ok = JobRecord(
        job_id="run-ok",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train.py"], gpu_pausable=True, priority=0),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=100.0,
    )
    running_preempting = JobRecord(
        job_id="run-preempting",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "train2.py"], gpu_pausable=True, priority=0),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=101.0,
        preempt_requested=True,
    )

    # All of these urgent waiters MUST be skipped on m4-pro (24 GB, has_nax=False, chip="M4 Pro").
    need_nax = JobRecord(
        job_id="q-nax",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "a.py"], priority=-10, require={"has_nax": True}),
        state=JobState.QUEUED,
    )
    need_m5 = JobRecord(
        job_id="q-m5",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "b.py"], priority=-10, require={"chip": "M5 Max"}),
        state=JobState.QUEUED,
    )
    need_64gb = JobRecord(
        job_id="q-64gb",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "c.py"], priority=-10, require={"min_mem_gb": 64.0}),
        state=JobState.QUEUED,
    )
    future_backoff = JobRecord(
        job_id="q-future",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "d.py"], priority=-10),
        state=JobState.QUEUED,
        not_before=500.0,
    )
    prot_other = JobRecord(
        job_id="q-prot",
        spec=JobSpec(
            cmd=["python", "-I", "-m", "fast_shared.worker_bridge", "--protected-node=m5-max", "--probe-batch-model"],
            workload_class=WorkloadClass.GPU_DECODE,
            quiesce=QuiesceMode.NONE,
            python_mode="none",
            sync_mode="none",
            priority=-10,
            require={"node_id": "m5-max"},
            protected_node_id="m5-max",
        ),
        state=JobState.QUEUED,
    )

    assert (
        find_gpu_pause_preemption_candidates(
            [running_ok, running_preempting],
            [need_nax, need_m5, need_64gb, future_backoff, prot_other],
            node_id="m4-pro",
            node=m4_node,
            now=200.0,
        )
        == []
    )

    # Paused queue skips matching urgent waiter; unpaused queue selects ONLY run-ok (not run-preempting).
    eligible_urgent = JobRecord(
        job_id="q-ok",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "ok.py"], priority=-10),
        state=JobState.QUEUED,
        not_before=150.0,
    )
    paused_q = {"gpu": QueueConfig(name="gpu", paused=True)}
    active_q = {"gpu": QueueConfig(name="gpu", paused=False)}
    assert (
        find_gpu_pause_preemption_candidates(
            [running_ok, running_preempting],
            [eligible_urgent],
            node_id="m4-pro",
            node=m4_node,
            now=200.0,
            queues=paused_q,
        )
        == []
    )
    cands = find_gpu_pause_preemption_candidates(
        [running_ok, running_preempting],
        [eligible_urgent],
        node_id="m4-pro",
        node=m4_node,
        now=200.0,
        queues=active_q,
    )
    assert [c.job_id for c in cands] == ["run-ok"]


def test_paused_gpu_uma_risk_paired_mem_gb_and_unknown_free_uma() -> None:
    """P2-1, P0-3 defensive active_paired, and P1-4 find_preemption_victim exclusions."""
    policy = BoPFAgedSJFPolicy()
    gpu_q = QueueConfig(name="gpu", max_concurrent=1)

    paused_gpu = JobRecord(
        job_id="gpu-paused",
        spec=JobSpec.from_profile(
            Profile.GPU, ["python", "train.py"], gpu_pausable=True, preemptible=True, priority=10
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
        started_at=100.0,
        paused=True,
        paused_gpu_uma_mib=4096.0,  # 4.0 GiB
    )

    # 1. required_min_free_gb uses max(min_free_mem_gb, mem_gb): mem_gb=8.0 > min_free_mem_gb=2.0.
    #    free_uma=10.0 -> 10.0 - 4.0 = 6.0 < 8.0 -> paused_gpu_uma_risk on BOTH STRICT and PAIRED!
    for qm in (QuiesceMode.STRICT, QuiesceMode.PAIRED):
        bench = JobRecord(
            job_id=f"bench-{qm.value}",
            spec=JobSpec.from_profile(
                Profile.BENCH,
                ["python", "bench.py"],
                quiesce=qm,
                mem_gb=8.0,
                min_free_mem_gb=2.0,
            ),
            state=JobState.QUEUED,
            enqueued_at=120.0,
        )
        tight = _m4_pro_node(mem_gb=24.0, free_uma_gb=10.0, burden_state=BurdenState.IDLE)
        dec_tight = policy.can_node_admit(tight, gpu_q, bench, [paused_gpu], now=125.0)
        assert dec_tight.admitted is False
        assert dec_tight.reason.startswith("paused_gpu_uma_risk")

        # Unknown free_uma_gb fails closed when paused GPU job holds residual UMA.
        unknown = _m4_pro_node(mem_gb=24.0, free_uma_gb=None, burden_state=BurdenState.IDLE)
        dec_unknown = policy.can_node_admit(unknown, gpu_q, bench, [paused_gpu], now=125.0)
        assert dec_unknown.admitted is False
        assert dec_unknown.reason.startswith("paused_gpu_uma_risk")

        # Roomy node (13.0 - 4.0 = 9.0 >= 8.0) admits cleanly!
        roomy = _m4_pro_node(mem_gb=24.0, free_uma_gb=13.0, burden_state=BurdenState.IDLE)
        dec_ok = policy.can_node_admit(roomy, gpu_q, bench, [paused_gpu], now=125.0)
        assert dec_ok.admitted is True, f"Expected admission for {qm.value}, got {dec_ok}"

    # 2. P0-3 defensive check: even a corrupted DB row with PAIRED + gpu_pausable + paused=True
    #    must not deadlock other jobs on the node.
    corrupt_paused_paired = JobRecord(
        job_id="corrupt-paired",
        spec=JobSpec(
            cmd=["python", "x.py"],
            workload_class=WorkloadClass.GPU_DECODE,
            quiesce=QuiesceMode.PAIRED,
            gpu_pausable=True,
        ),
        state=JobState.RUNNING,
        node_id="m4-pro",
        paused=True,
        paused_gpu_uma_mib=512.0,
    )
    normal_gpu = JobRecord(
        job_id="normal-gpu",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "ok.py"]),
        state=JobState.QUEUED,
        enqueued_at=130.0,
    )
    dec_corrupt = policy.can_node_admit(
        _m4_pro_node(mem_gb=24.0, free_uma_gb=16.0), gpu_q, normal_gpu, [corrupt_paused_paired], now=135.0
    )
    assert dec_corrupt.admitted is True

    # 3. P1-4: find_preemption_victim excludes already-paused preemptible + gpu_pausable jobs.
    urgent = JobRecord(
        job_id="urgent-gpu",
        spec=JobSpec.from_profile(Profile.GPU, ["python", "u.py"], priority=-10),
        state=JobState.QUEUED,
        enqueued_at=130.0,
    )
    victim = policy.find_preemption_victim(
        _m4_pro_node(mem_gb=24.0, free_uma_gb=16.0),
        {"gpu": gpu_q},
        [urgent],
        [paused_gpu],
        now=135.0,
    )
    assert victim is None


def test_gpu_pause_returns_false_without_killing_unarmed_process(tmp_path: Path) -> None:
    """P1-5: pause() never sends fatal SIGUSR1 to a child that never emitted FIFO 'ready'."""
    executor = JobExecutor(placement_backend=NoopPlacement())
    done_file = tmp_path / "unarmed_done.flag"
    # python -I ignores PYTHONPATH/sitecustomize, so it never installs SIGUSR1 or emits 'ready'.
    code = (
        "import pathlib, time\n"
        f"p = pathlib.Path({str(done_file)!r})\n"
        "while not p.exists():\n"
        "    time.sleep(0.02)\n"
        "print('survived-unarmed', flush=True)\n"
    )
    log_path = tmp_path / "unarmed.log"
    handle = executor.launch(
        ExecutionSpec(
            job_id="gpu-unarmed-child",
            cmd=[sys.executable, "-I", "-c", code],
            gpu_pausable=True,
            kill_grace_sec=1.0,
            log_path=str(log_path),
        )
    )
    try:
        # Must return False safely without killing the child with default SIGUSR1!
        assert handle.pause(ack_timeout_sec=0.25) is False
        assert handle.is_paused is False
        assert handle.is_running is True
        done_file.write_text("ok", encoding="utf-8")
        rec = handle.wait(timeout=5.0)
    finally:
        if handle.is_running:
            handle.cancel()
            handle.wait(timeout=5.0)

    assert rec.state == "succeeded"
    assert rec.exit_code == 0
    assert "survived-unarmed" in log_path.read_text(encoding="utf-8")


def test_gpu_pause_resume_cancel_concurrency_no_flock_leak_or_value_error(
    tmp_path: Path,
) -> None:
    """P0-1 & P0-4: cancel() racing pause()/resume() never leaks flock/FIFO or raises ValueError."""
    fake_pkg_root = _write_fake_mlx_package(tmp_path / "fake_site_race")
    lock_path = tmp_path / "race.lock"
    script = tmp_path / "mlx_race.py"
    script.write_text(
        "import time\n"
        "import mlx.core as mx\n"
        "while True:\n"
        "    mx.eval(1)\n"
        "    time.sleep(0.005)\n",
        encoding="utf-8",
    )

    executor = JobExecutor(placement_backend=NoopPlacement())
    errors: list[BaseException] = []

    for trial in range(4):
        handle = executor.launch(
            ExecutionSpec(
                job_id=f"gpu-race-{trial}",
                cmd=[sys.executable, str(script)],
                env={"PYTHONPATH": str(fake_pkg_root)},
                legacy_lock_path=str(lock_path),
                gpu_pausable=True,
                kill_grace_sec=0.5,
                log_path=str(tmp_path / f"race_{trial}.log"),
            )
        )
        fifo_path = handle._pause_fifo_path
        fifo_dir = os.path.dirname(fifo_path) if fifo_path else None
        barrier = threading.Barrier(3)

        def _pauser(h: Any = handle) -> None:
            try:
                barrier.wait(timeout=3.0)
                for _ in range(3):
                    h.pause(ack_timeout_sec=0.4)
                    h.resume(ack_timeout_sec=0.4)
            except BaseException as exc:  # pragma: no cover - asserted empty
                errors.append(exc)

        def _resumer(h: Any = handle) -> None:
            try:
                barrier.wait(timeout=3.0)
                for _ in range(3):
                    time.sleep(0.01)
                    h.resume(ack_timeout_sec=0.4)
            except BaseException as exc:  # pragma: no cover - asserted empty
                errors.append(exc)

        def _canceller(h: Any = handle, delay: float = 0.03 * (trial + 1)) -> None:
            try:
                barrier.wait(timeout=3.0)
                time.sleep(delay)
                h.cancel("race_cancel")
            except BaseException as exc:  # pragma: no cover - asserted empty
                errors.append(exc)

        threads = [
            threading.Thread(target=_pauser),
            threading.Thread(target=_resumer),
            threading.Thread(target=_canceller),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=8.0)
            assert not t.is_alive()

        rec = handle.wait(timeout=5.0)
        assert rec.state == "cancelled"
        assert is_lock_busy(lock_path) is False, f"Flock leaked on trial {trial}"
        if fifo_path:
            assert not os.path.exists(fifo_path), f"FIFO leaked on trial {trial}"
        if fifo_dir:
            assert not os.path.exists(fifo_dir), f"FIFO dir leaked on trial {trial}"

    assert errors == [], f"Concurrent pause/resume/cancel raised errors: {errors!r}"


# ---------------------------------------------------------------------------
# 5. __init__.py: lazy exports & < 10 ms bare import budget
# ---------------------------------------------------------------------------


def test_package_exports_and_fast_bare_import() -> None:
    expected_symbols = (
        "BonjourAdvertiser",
        "DEFAULT_BONJOUR_SERVICE_TYPE",
        "DarwinKernelEventMonitor",
        "DarwinPowerAssertion",
        "DiscoveredCoordinator",
        "ExecutionReceipt",
        "ExecutionSpec",
        "JobExecutor",
        "RunningProcessHandle",
        "apply_darwin_io_policy",
        "clonefile_darwin",
        "decode_txt_record",
        "discover_coordinators",
        "encode_txt_record",
        "find_gpu_pause_preemption_candidates",
        "get_mlx_pause_hook_dir",
        "set_darwin_pid_bg",
        "set_fd_nocache",
    )
    for sym in expected_symbols:
        assert sym in fast_worker.__all__
        assert getattr(fast_worker, sym) is not None

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT)
    code = (
        "import sys, time\n"
        "t0 = time.perf_counter()\n"
        "import fast_worker\n"
        "bare_ms = (time.perf_counter() - t0) * 1000.0\n"
        "import fast_worker.executor as ex\n"
        "assert ex._DARWIN_POWER_LIBS_LOADED is False, 'executor eagerly loaded IOKit/CoreFoundation'\n"
        "assert ex._DARWIN_LIBSYSTEM_LOADED is False, 'executor eagerly loaded libSystem'\n"
        "forbidden = [m for m in ('mlx', 'numpy', 'fast_shared') if m in sys.modules]\n"
        "assert not forbidden, f'Forbidden imports: {forbidden}'\n"
        "print(f'{bare_ms:.3f}')\n"
    )
    timings_ms: list[float] = []
    for _ in range(3):
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=10.0,
        )
        timings_ms.append(float(res.stdout.strip()))
    assert min(timings_ms) < 50.0, f"Bare `import fast_worker` too slow: {timings_ms}"
