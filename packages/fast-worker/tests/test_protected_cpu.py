"""Protected placement under real SQLite, HTTP, subprocess and lock boundaries."""

import hashlib
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from fast_worker import (
    ConflictError, FencingAbortError, JobRecord, JobSpec, NodeCapabilities, NodeConfig,
    NodeTelemetry, StateStore, ValidationError,
)
from fast_worker.agent import AgentConfig, WorkerAgent, _ActiveJob
from fast_worker.client import HttpCoordinatorClient
from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
from fast_worker.executor import ExecutionSpec, JobExecutor
from fast_worker.legacy_lock import LegacyFlockGuard, LegacyLockBusyError
from fast_worker.placement import NoopPlacement
from fast_worker.protected import launch, verify_lease
from fast_worker.sync import HttpBundleSyncer
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile


def _spec(*, probe=False, **kwargs):
    cmd = ["python", "-I", "-m", "fast_shared.worker_bridge", "--protected-node=node",
           "--probe-batch-model" if probe else "--run-batch-chunk"]
    opts = dict(protected_node_id="node", require={"node_id": "node"}, prefer={"node_id": "node"},
                python_mode="none", quiesce="none", sync_mode="none" if probe else "bundle",
                bundle_id=None if probe else "a" * 64, mem_gb=2,
                artifacts=["batch-proof.json" if probe else "chunk_out.json"])
    opts.update(kwargs)
    return JobSpec.from_profile("gpu", cmd, **opts)


def test_legacy_wire_and_transport():
    assert "protected_node_id" not in JobSpec.from_profile("gpu", ["echo"]).to_dict()
    assert "protected_placement" not in NodeCapabilities().to_dict()
    for url in ("http://127.0.0.1", "http://[::1]:1234", "https://example.org"):
        assert HttpCoordinatorClient(url, "token").protected_transport
    for url in ("http://example.org", "http://localhost"):
        assert not HttpCoordinatorClient(url, "token").protected_transport
    with pytest.raises(RuntimeError):
        verify_lease("node")


@pytest.mark.parametrize("change", [
    {"require": {}}, {"require": {"node_id": "other"}}, {"prefer": {"node_id": "other"}},
    {"retries": 1}, {"retry_on_lease_loss": True}, {"preemptible": True}, {"rerun_on_contention": 1},
    {"preflight_cmd": "echo"}, {"cwd": "."}, {"python_mode": "auto"}, {"sync_mode": "none"},
])
def test_refuse_unsafe_spec(change):
    with pytest.raises(ValidationError):
        _spec(**change)


def _register(store, node_id="node", **overrides):
    caps = NodeCapabilities(gpu_cores=8, code_fingerprint="current", protected_placement=1)
    return store.register_node(node_id, replace(caps, **overrides),
                               config=NodeConfig(legacy_gpu_lock_path="gpu.lock"),
                               telemetry=NodeTelemetry(free_uma_gb=12))


def test_reopen_immutable_placement_and_no_release_replay(tmp_path):
    db = tmp_path / "jobs.db"
    with StateStore(db) as store:
        job = store.submit_job(_spec(dedupe_key="protected"))
    with StateStore(db) as store:
        jid = job.job_id
        assert store.get_job(jid).spec.protected_node_id == "node"
        for key in ("prefer", "require"):
            for change in ({}, {"node_id": "other"}):
                with pytest.raises(ConflictError):
                    store.tune_job(jid, {key: change})
        assert store.tune_job(jid, {"priority": 1}).priority == 1
        for update in ({"timeout_sec": 300}, {"core_tier": "auto"}):
            with pytest.raises(ConflictError):
                store.tune_job(jid, update)
        for relax in (["all"], ["node_id"]):
            with pytest.raises(ConflictError):
                store.tune_job(jid, {}, relax_require=relax)
        with pytest.raises(ConflictError):
            store.submit_job(_spec(prefer={}, dedupe_key="protected"))
        _register(store, "other")
        assert not store.claim_next_job("other", protected_fingerprint="current").job
        _register(store, protected_placement=0)
        assert not store.claim_next_job("node", protected_fingerprint="current").job
        _register(store)
        assert not store.claim_next_job("node").job
        assert not store.claim_next_job("node", protected_fingerprint="old").job
        claim = store.claim_next_job("node", protected_fingerprint="current").job
        assert claim and claim.attempts == claim.fencing_token == 1
        with pytest.raises(ConflictError):
            store.preempt_job(jid)
        with pytest.raises(FencingAbortError):
            store.complete_job(jid, "node", 1, "succeeded", now=claim.lease_expires_at)
        assert store.release_claim(jid, "node", 1, reason="busy").state == "failed"
        assert not store.claim_next_job("node", protected_fingerprint="current").job


# Substitute a CPU-only payload after the agent resolves its installed Python.
_CHILD = """
import os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from fast_worker.protected import verify_lease
assert verify_lease("node") == (os.environ["FAST_WORKER_JOB_ID"], "node", 1)
try:
    verify_lease("wrong")
except RuntimeError:
    pass
else:
    raise AssertionError("wrong node")
assert verify_lease("node")[2] == 1
if Path("chunk_in.json").exists():
    assert Path("chunk_in.json").read_bytes() == b"synthetic"
    Path("chunk_out.json").write_bytes(b"proof")
else:
    Path("batch-proof.json").write_bytes(b"proof")
if len(sys.argv)>2:
    time.sleep(30)
"""
_SRC = str(Path(__file__).resolve().parents[1] / "src")


class _CpuExecutor(JobExecutor):
    def launch(self, spec, **kwargs):
        assert spec.cmd[:4] == [sys.executable, "-I", "-m", "fast_shared.worker_bridge"]
        expected = [] if spec.sync_mode == "none" else ["chunk_in.json"]
        assert [f.name for f in Path(spec.cwd).iterdir()] == expected
        return super().launch(replace(spec, cmd=[sys.executable, "-I", "-c", _CHILD, _SRC]), **kwargs)


def _agent(tmp_path, client):
    probe = Mock()
    probe.probe_hardware.return_value = HostHardwareProfile(
        os="darwin", arch="arm64", hostname="node", node_id="node", brand="Apple",
        chip_family="M4", hw_model="", mem_gb=16, cpu_cores=8, perf_cores=4,
        eff_cores=4, has_eff_cores=True, gpu_cores=8, has_nax=False, ane_cores=16,
        os_version="15.0",
    )
    probe.sample_burden.return_value = HostBurdenSample(time.time(), free_uma_gb=12, total_mem_gb=16)
    probe.list_processes.return_value = []
    config = AgentConfig(tmp_path, node_id="node", legacy_gpu_lock_path=str(tmp_path / "gpu.lock"),
                         legacy_queue_root=tmp_path / "queue", lease_heartbeat_sec=0.1)
    agent = WorkerAgent(client, config, probe=probe, executor=_CpuExecutor(NoopPlacement()))
    agent._work_root.mkdir(parents=True)
    agent._agent_logs_dir.mkdir(parents=True)
    return agent


@pytest.mark.parametrize("probe", [True, False])
def test_authenticated_placement_stages_only_expected_files_and_hashes_result(tmp_path, probe):
    with CoordinatorServer(CoordinatorConfig(state_dir=tmp_path / "server", port=0)) as server:
        client = HttpCoordinatorClient(server.url, server.token)
        health = client.health()
        assert health["authenticated"] and health["protected_placement"] == 1
        agent = _agent(tmp_path / "agent", client)
        agent._register_once(telemetry=NodeTelemetry(free_uma_gb=12))
        if probe:
            spec = _spec(probe=True)
        else:
            src = tmp_path / "input"
            src.mkdir()
            (src / "chunk_in.json").write_bytes(b"synthetic")
            spec = _spec(bundle_id=HttpBundleSyncer().prepare_submit(src, client))
        job = client.submit_job(spec)
        assert not client.claim_job("node").job
        started = time.monotonic()
        claim = client.claim_job("node", protected_fingerprint=health["code_fingerprint"]).job
        assert claim
        entry = agent._spawn_job(claim, claim_started=started)
        entry.thread.join(10)
        assert not entry.thread.is_alive()
        result = client.get_job(job.job_id)
        assert result.state == "succeeded", result.failure_reason
        assert result.receipt["extra"]["artifact_sha256"] == {spec.artifacts[0]: hashlib.sha256(b"proof").hexdigest()}
        assert not list(agent._work_root.iterdir())


@pytest.mark.parametrize("bad", [{"node_id": "other"}, {"attempts": 2}, {"fencing_token": 3}, {}])
def test_invalid_claim_never_downloads(tmp_path, bad):
    client = Mock(protected_transport=True)
    agent = _agent(tmp_path, client)
    job = replace(JobRecord("job", _spec(), node_id="node", attempts=1, fencing_token=1), **bad)
    if not bad:
        job.spec.protected_node_id = None  # simulate a coordinator dropping an unknown field
    agent._run_job(_ActiveJob(job=job, fencing_token=job.fencing_token, lease_until=time.monotonic() + 5))
    client.download_bundle.assert_not_called()
    client.release_job.assert_called_once()


def test_blocked_renewal_cannot_keep_child_or_lock(tmp_path):
    blocked = threading.Event()
    release = threading.Event()
    client = Mock(protected_transport=True)

    def renew(*args, **kwargs):
        blocked.set()
        release.wait(10)
        return Mock(abort=False, cancel_requested=False, preempt_requested=False, lease_expires_at=time.time()+60)

    client.heartbeat_job.side_effect = renew
    agent = _agent(tmp_path, client)
    job = JobRecord("job", _spec(probe=True), node_id="node", attempts=1, fencing_token=1)
    entry = _ActiveJob(job=job, fencing_token=1, lease_until=time.monotonic() + 1.5)
    spec = ExecutionSpec(job_id="job", cmd=[sys.executable, "-I", "-c", _CHILD, _SRC, "hang"],
                         env=entry.child_env("node"), legacy_lock_path=str(tmp_path / "gpu.lock"),
                         log_path=str(tmp_path / "child.log"), cwd=str(tmp_path), kill_grace_sec=0)
    stop = threading.Event()
    worker = threading.Thread(target=agent._job_lease_heartbeat_loop, args=(entry, stop))
    handle = launch(JobExecutor(NoopPlacement()), spec, entry)
    worker.start()
    try:
        assert blocked.wait(1)
        assert handle.wait(timeout=5).state != "succeeded"
        assert (tmp_path / "batch-proof.json").exists(), (tmp_path / "child.log").read_text()
        assert worker.is_alive()
        with pytest.raises(ProcessLookupError):
            os.killpg(handle.pgid, 0)
        guard = LegacyFlockGuard(spec.legacy_lock_path)
        guard.acquire_nonblocking()
        guard.release()
    finally:
        stop.set()
        release.set()
        worker.join(2)
        handle.cancel()
        handle.wait()
    assert entry.lease_until <= time.monotonic()


def test_protected_teardown_retains_lock_and_placement_until_detached_group_gone(tmp_path, monkeypatch):
    """Simulate teardown losing the leader, then timing out on a known detached group."""
    from fast_worker import executor

    # Keep the test process as the detached worker's parent so we can reap it
    # on Linux runners without an init process.
    cmd = [sys.executable, "-c", "import time; time.sleep(15)"]
    detached = subprocess.Popen(cmd, start_new_session=True)
    lock = str(tmp_path / "gpu.lock")
    spec = ExecutionSpec(job_id="teardown", cmd=cmd, legacy_lock_path=lock,
                         log_path=str(tmp_path / "teardown.log"), cwd=str(tmp_path), kill_grace_sec=0)
    placement = NoopPlacement()
    released = Mock()
    monkeypatch.setattr(placement, "release_plan", released)
    timed_out = threading.Event()

    def delayed_teardown(proc, pgid, *, observed_groups, **kwargs):
        if proc.poll() is None:
            observed_groups.add(detached.pid)
            proc.kill()
            proc.wait(timeout=2)
            raise OSError("transient inspection error")
        if detached.pid in observed_groups:
            timed_out.set()
        # A bounded attempt returning does not prove the detached group exited.

    monkeypatch.setattr(executor, "_force_kill_and_reap_pgid", delayed_teardown)
    read_fd, write_fd = os.pipe()
    handle = None
    try:
        handle = JobExecutor(placement).launch(spec, lease_fd=read_fd)
        handle.cancel()
        assert timed_out.wait(3)
        with pytest.raises(TimeoutError):
            handle.wait(timeout=0.1)
        with pytest.raises(LegacyLockBusyError):
            LegacyFlockGuard(lock).acquire_nonblocking(retry_sec=0)
        released.assert_not_called()
    finally:
        os.close(read_fd)
        os.close(write_fd)
        detached.kill()
        detached.wait(timeout=2)
        if handle is not None:
            handle.wait(timeout=3)
    released.assert_called_once()
    with LegacyFlockGuard(lock):
        pass
