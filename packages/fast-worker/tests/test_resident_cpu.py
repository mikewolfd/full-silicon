"""Exercise local resident claims with a CPU child and a private test lock."""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from fast_worker import (
    BoPFAgedSJFPolicy,
    JobRecord,
    JobSpec,
    NodeCapabilities,
    NodeRecord,
    NodeTelemetry,
    QueueConfig,
    ValidationError,
    legacy_lock,
)
from fast_worker.agent import AgentConfig, WorkerAgent, _ActiveJob
from fast_worker.executor import ExecutionSpec, JobExecutor
from fast_worker.placement import NoopPlacement
from fast_worker.resident import ResidentPool, eligible
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile


# Only replace the model runner. Use the executor's socket, session, reservation
# proof and process-group teardown exactly as a real resident child would.
_CHILD = r"""
import json, os, socket, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from fast_worker.legacy_lock import GPU_LOCK_HELD_PATH_ENV, verified_gpu_reservation

lock = os.environ[GPU_LOCK_HELD_PATH_ENV]
sock = socket.socket(fileno=int(os.environ["FAST_WORKER_RESIDENT_FD"]))
reused = False
messages = sock.makefile("rb")
for line in messages:
    msg = json.loads(line)
    if "env" not in msg:
        continue
    if reused:
        assert verified_gpu_reservation(lock) is None
    os.environ.update(msg["env"])
    job = os.environ["FAST_WORKER_JOB_ID"]
    assert verified_gpu_reservation(lock) == (job, "node")
    assert Path(msg["args"][2]).name == job
    assert msg["until"] > time.monotonic()
    Path(job + ".started").touch()
    if job == "renew":
        renewal = json.loads(next(messages))
        assert set(renewal) == {"until"}
        assert renewal["until"] > msg["until"]
    if job == "hang":
        time.sleep(15)
    if job == "disconnect":
        break
    fence = int(os.environ["FAST_WORKER_FENCING_TOKEN"])
    reply = dict(job_id=job, fence=fence + (job == "bad-fence"), reused=reused,
                 idle_until=time.monotonic() + 10, load_sec=0.0 if reused else 0.01, generation_sec=0.02)
    sock.sendall(json.dumps(reply).encode() + b"\n")
    reused = True
    if job == "first":
        while not Path("probe-idle").exists():
            time.sleep(0.01)
        assert verified_gpu_reservation(lock) is None
        Path("proof-cleared").touch()
"""


class _CpuExecutor(JobExecutor):
    def launch(self, spec, **kwargs):
        src = Path(__file__).resolve().parents[1] / "src"
        cmd = [sys.executable, "-c", _CHILD, str(src)]
        return super().launch(replace(spec, cmd=cmd), **kwargs)


@pytest.fixture
def pool(tmp_path):
    pool = ResidentPool(_CpuExecutor(NoopPlacement()), idle_sec=10, queue_root=tmp_path / "queue")
    try:
        yield pool
    finally:
        if pool.current is not None:
            pool.finish(pool.current, False)
        pool.retire(close=True)


def _claim(root, name, fence=1, **overrides):
    cmd = [
        sys.executable, "-m", "fast_shared.worker_bridge", "--run-batch-chunk",
        "--input", str(root / name), "--output", str(root / (name + ".out")),
        "--verify-batch-model", "--resident-key=" + "a" * 64,
    ]
    spec = JobSpec.from_profile("gpu", cmd, quiesce="none", require={"node_id": "node"},
                                mem_gb=2.0, **overrides)
    job = JobRecord(name, spec, node_id="node", attempts=1, fencing_token=fence)
    entry = _ActiveJob(job=job, fencing_token=fence, lease_until=time.monotonic() + 10)
    execution = ExecutionSpec(
        job_id=name, cmd=cmd, env=entry.child_env("node"), cwd=str(root),
        timeout_sec=5, legacy_lock_path=str(root / "gpu.lock"), log_path=str(root / f"{name}.log"),
    )
    return execution, entry


def _await(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _assert_retired(pool, run):
    assert pool.snapshot() == (None, 0.0)
    assert not legacy_lock.is_lock_busy(run.spec.legacy_lock_path)
    with pytest.raises(ProcessLookupError):
        os.killpg(run.pgid, 0)


def test_resident_disabled_by_default_and_bounded(tmp_path, monkeypatch):
    monkeypatch.delenv("FAST_WORKER_LOCAL_RESIDENT_SEC", raising=False)
    assert AgentConfig(tmp_path).resident_idle_sec == 0
    for allowed in ("30", "300", "600"):
        monkeypatch.setenv("FAST_WORKER_LOCAL_RESIDENT_SEC", allowed)
        assert AgentConfig(tmp_path).resident_idle_sec == float(allowed)
    for value in ("-1", "601", "nan", "inf"):
        monkeypatch.setenv("FAST_WORKER_LOCAL_RESIDENT_SEC", value)
        with pytest.raises(ValidationError):
            AgentConfig(tmp_path)


def test_only_pinned_local_verified_first_attempts_are_eligible(tmp_path):
    _, entry = _claim(tmp_path, "example")
    job = entry.job
    assert eligible(job, "node")
    assert not eligible(job, "other")
    for changes in (dict(attempts=2), dict(fencing_token=0), dict(preempted_by="other"),
                    dict(node_id="other")):
        assert not eligible(replace(job, **changes), "node"), changes
    for changes in (
        dict(require={}), dict(require={"node_id": "other"}), dict(sync_mode="bundle"),
        dict(bundle_id="bundle"), dict(quiesce="strict"), dict(env={"VAR": "1"}),
        dict(preemptible=True), dict(retries=1), dict(retry_on_lease_loss=True),
        dict(artifacts=["output"]), dict(preflight_cmd="true"), dict(stall_timeout_sec=1),
        dict(cmd=job.cmd[:-1]), dict(cmd=job.cmd + ["--extra"]),
        dict(cmd=job.cmd[:-2] + ["--unchecked", job.cmd[-1]]),
        dict(cmd=job.cmd[:5] + ["relative"] + job.cmd[6:]),
        dict(cmd=job.cmd[:-1] + [job.cmd[-1][:-1]]),
    ):
        assert not eligible(replace(job, spec=replace(job.spec, **changes)), "node"), changes


def test_same_process_distinct_claims_and_no_idle_proof(pool, tmp_path):
    first = pool.launch(*_claim(tmp_path, "first"))
    assert pool.snapshot() == (first.pid, 0)
    with pytest.raises(RuntimeError, match="unavailable"):
        pool.launch(*_claim(tmp_path, "concurrent"))
    receipt = first.wait()
    assert (receipt.job_id, receipt.state) == ("first", "succeeded")
    assert not first.metrics["reused"]
    assert pool.snapshot() == (first.pid, first.entry.job.mem_gb)
    assert legacy_lock.is_lock_busy(first.spec.legacy_lock_path)
    (tmp_path / "probe-idle").touch()
    _await((tmp_path / "proof-cleared").exists)
    old_timer = pool.timer
    second = pool.launch(*_claim(tmp_path, "second", fence=7))
    assert second.pid == first.pid
    assert pool.snapshot() == (second.pid, 0)
    first.cancel()
    pool.finish(first, False)
    receipt = second.wait()
    assert (receipt.job_id, receipt.state) == ("second", "succeeded")
    assert second.metrics["reused"] and second.metrics["load_sec"] == 0
    pool.retire(timer=old_timer)
    assert pool.snapshot()[0] == second.pid
    pool.retire(close=True)
    _assert_retired(pool, second)
    with pytest.raises(RuntimeError, match="unavailable"):
        pool.launch(*_claim(tmp_path, "closed"))


@pytest.mark.parametrize("case,reason", [
    ("timeout", "resident_timeout"), ("expired", "resident_lease_expired"),
    ("bad-fence", "resident_failed"), ("disconnect", "resident_failed"),
])
def test_failed_reused_claim_discards_child(pool, tmp_path, case, reason):
    warm = pool.launch(*_claim(tmp_path, "warm"))
    assert warm.wait().state == "succeeded"
    spec, entry = _claim(tmp_path, "hang" if case in ("timeout", "expired") else case, fence=3)
    if case == "timeout":
        spec = replace(spec, timeout_sec=0.25)
    if case == "expired":
        entry.lease_until = time.monotonic() + 0.25
    run = pool.launch(spec, entry)
    assert run.pid == warm.pid
    receipt = run.wait()
    assert (receipt.state, receipt.failure_reason) == ("failed", reason)
    _assert_retired(pool, run)


def test_cancel_running_claim_tears_down_lock_and_process(pool, tmp_path):
    run = pool.launch(*_claim(tmp_path, "hang"))
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(run.wait)
        _await((tmp_path / "hang.started").exists)
        run.entry.cancel_requested = True
        run.cancel()
        run.entry.abort_event.set()
        assert result.result(timeout=5).state == "cancelled"
    _assert_retired(pool, run)


def test_heartbeat_extends_deadline_without_resending_request(pool, tmp_path):
    spec, entry = _claim(tmp_path, "renew")
    entry.lease_until = time.monotonic() + 3
    run = pool.launch(spec, entry)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(run.wait)
        _await((tmp_path / "renew.started").exists)
        entry.lease_until = time.monotonic() + 10
        assert result.result(timeout=6).state == "succeeded"


def test_cleanup_if_agent_fails_before_wait(pool, tmp_path):
    run = pool.launch(*_claim(tmp_path, "aborted"))
    pool.finish(run, False)
    pool.finish(run, False)
    _assert_retired(pool, run)
    assert not (tmp_path / "aborted.started").exists()


def test_idle_expiration_releases_lock(pool, tmp_path):
    pool.idle_sec = 0.1
    run = pool.launch(*_claim(tmp_path, "warm"))
    assert run.wait().state == "succeeded"
    _await(lambda: pool.snapshot()[0] is None)
    _assert_retired(pool, run)


@pytest.mark.parametrize("boundary", ["owner", "placement", "waiter", "expiry"])
def test_idle_child_cannot_cross_boundary(pool, tmp_path, boundary):
    warm = pool.launch(*_claim(tmp_path, "warm"))
    assert warm.wait().state == "succeeded"
    spec, entry = _claim(tmp_path, "next", owner="other" if boundary == "owner" else "")
    if boundary == "expiry":
        pool.reuse_until = time.monotonic()
    if boundary == "placement":
        spec = replace(spec, placement=replace(spec.placement, cpu_cores=2))
    if boundary == "waiter":
        queue = legacy_lock.legacy_queue_dir_for_lock(spec.legacy_lock_path, pool.queue_root)
        queue.mkdir(parents=True)
        (queue / "waiting.json").write_text("{}")
    run = pool.launch(spec, entry)
    assert run.pid != warm.pid
    assert run.wait().state == "succeeded"
    assert not run.metrics["reused"]
    if boundary == "waiter":
        _assert_retired(pool, run)
    else:
        assert pool.snapshot()[0] == run.pid


def test_idle_agent_reports_managed_memory_without_active_gpu_slot(tmp_path):
    probe = Mock()
    probe.probe_hardware.return_value = HostHardwareProfile(
        os="darwin", arch="arm64", hostname="node", node_id="node", brand="Apple",
        chip_family="M4", hw_model="", mem_gb=16, cpu_cores=8, perf_cores=4,
        eff_cores=4, has_eff_cores=True, gpu_cores=8, has_nax=False, ane_cores=16,
        os_version="15.0",
    )
    probe.sample_burden.return_value = HostBurdenSample(time.time(), free_uma_gb=8, total_mem_gb=16)
    probe.list_processes.return_value = []
    config = AgentConfig(
        tmp_path, node_id="node", resident_idle_sec=10,
        legacy_gpu_lock_path=str(tmp_path / "gpu.lock"), legacy_queue_root=tmp_path / "queue",
    )
    agent = WorkerAgent(Mock(), config, probe=probe, executor=_CpuExecutor(NoopPlacement()))
    pool = agent._resident
    try:
        run = pool.launch(*_claim(tmp_path, "warm"))
        assert run.wait().state == "succeeded"
        snap = agent._snapshot_managed_state()
        assert snap["self_holds_lock"] and run.pgid in snap["managed_pgids"]
        _, telemetry = agent._sample_and_assess_burden()
        assert telemetry.resident_mem_gb == run.entry.job.mem_gb
        assert telemetry.active_jobs == telemetry.active_gpu_slots == telemetry.active_mem_gb == 0
        assert not telemetry.external_flock_held
    finally:
        pool.retire(close=True)
    _, telemetry = agent._sample_and_assess_burden()
    assert telemetry.resident_mem_gb == 0
    assert not telemetry.external_flock_held


@pytest.mark.parametrize("newer_gpu", [False, True])
def test_cpu_admission_counts_idle_memory_even_with_newer_gpu_claim(newer_gpu):
    telemetry = NodeTelemetry(free_uma_gb=8, resident_mem_gb=8)
    node = NodeRecord("node", NodeCapabilities(cpu_cores=8, gpu_cores=8, mem_gb=16),
                      telemetry=NodeTelemetry.from_dict(telemetry.to_dict()))
    cpu = JobRecord("cpu", JobSpec.from_profile("cpu", ["echo"], mem_gb=6, quiesce="none"))
    gpu = JobRecord("gpu", JobSpec.from_profile("gpu", ["echo"], mem_gb=2, quiesce="none"))
    active = [gpu] if newer_gpu else []
    queue = QueueConfig(name="cpu", coexec_cpu_during_gpu_decode=2, max_concurrent=4)
    policy = BoPFAgedSJFPolicy()
    decision = policy.can_node_admit(node, queue, cpu, active)
    assert not decision.admitted and decision.reason.startswith("uma_budget_exceeded")
    node.telemetry.resident_mem_gb = 0
    assert policy.can_node_admit(node, queue, cpu, active).admitted
    node.telemetry.active_gpu_slots = 1
    node.telemetry.active_mem_gb = 8
    assert not policy.can_node_admit(node, queue, cpu, []).admitted
