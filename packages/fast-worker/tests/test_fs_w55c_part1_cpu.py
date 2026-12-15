"""Pure-CPU regression tests for fs-w55c Part 1 (FW-5, FW-6, FW-8/9, and d105366a residuals)."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from unittest.mock import Mock

import pytest

from fast_worker import (
    ClaimResult,
    CoordinatorConfig,
    CoordinatorServer,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    Profile,
    StateStore,
    ValidationError,
    pull_weight_pack,
    push_weight_pack,
)
import fast_worker.agent as agent_mod
from fast_worker.agent import (
    DEFAULT_RESIDENT_MAX_SWAP_DELTA_MIB,
    MAX_RESIDENT_IDLE_SEC,
    AgentConfig,
    WorkerAgent,
    _ActiveJob,
)
from fast_worker.client import HttpCoordinatorClient
import fast_worker.executor as executor_mod
from fast_worker.executor import ExecutionReceipt, ExecutionSpec, JobExecutor
from fast_worker.placement import (
    MLX_CACHE_LIMIT_BYTES_ENV,
    TIMEOUT_SEC_ENV,
    NoopPlacement,
    PlacementPlan,
    PlacementRequest,
    build_child_env,
    build_placement_env,
    pause_process_group,
    resume_process_group,
)
from fast_worker.quiescence import BurdenThresholds
from fast_worker.resident import ResidentPool, eligible as resident_eligible
import fast_worker.sync as sync_mod
from fast_worker.sync import (
    ArtifactSyncError,
    BundleSecurityError,
    HttpBundleSyncer,
    compute_file_sha256,
    pack_bundle,
)
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile


def _hw(*, has_weights: list[str] | None = None, mem_gb: float = 24.0) -> HostHardwareProfile:
    return HostHardwareProfile(
        os="darwin",
        arch="arm64",
        hostname="test-node",
        node_id="test-node",
        brand="Apple",
        chip_family="M4 Pro",
        hw_model="",
        mem_gb=mem_gb,
        cpu_cores=12,
        perf_cores=8,
        eff_cores=4,
        has_eff_cores=True,
        gpu_cores=16,
        has_nax=False,
        ane_cores=16,
        os_version="15.0",
        has_weights=list(has_weights or []),
    )


def _stub_probe(*, swap_delta: float = 0.0, has_weights: list[str] | None = None) -> Mock:
    probe = Mock()
    probe.probe_hardware.return_value = _hw(has_weights=has_weights)
    probe.sample_burden.return_value = HostBurdenSample(
        timestamp=time.time(),
        free_uma_gb=12.0,
        total_mem_gb=24.0,
        swap_used_mib=64.0,
        swap_delta_10s_mib=swap_delta,
        vm_pressure="normal",
        thermal_state="nominal",
    )
    probe.list_processes.return_value = []
    return probe


class _StubClient:
    def __init__(self, *, protected_transport: bool = False) -> None:
        self.protected_transport = protected_transport
        self.register_calls: list[
            tuple[str, NodeCapabilities, NodeConfig | None, NodeTelemetry | None]
        ] = []
        self.claim_calls: list[dict[str, Any]] = []
        self.register_error: Exception | None = None
        self.claim_handler: Any = None
        self.jobs: dict[str, JobRecord] = {}
        self.completed: list[tuple[str, str]] = []
        self.released: list[tuple[str, str]] = []

    def register_node(
        self,
        node_id: str,
        caps: NodeCapabilities,
        *,
        config: NodeConfig | None = None,
        telemetry: NodeTelemetry | None = None,
    ) -> NodeRecord:
        self.register_calls.append((node_id, caps, config, telemetry))
        if self.register_error is not None:
            raise self.register_error
        return NodeRecord(
            node_id=node_id,
            caps=caps,
            config=config or NodeConfig(),
            telemetry=telemetry or NodeTelemetry(),
            status="online",
        )

    def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
        return NodeRecord(node_id=node_id, caps=NodeCapabilities(), telemetry=telemetry, status="online")

    def claim_job(self, node_id: str, **kwargs: Any) -> ClaimResult:
        self.claim_calls.append({"node_id": node_id, **kwargs})
        if self.claim_handler is not None:
            return self.claim_handler(node_id, **kwargs)
        return ClaimResult(job=None, reason="no_eligible_jobs")

    def get_job(self, job_id: str) -> JobRecord:
        if job_id in self.jobs:
            return self.jobs[job_id]
        raise KeyError(job_id)

    def heartbeat_job(self, *args: Any, **kwargs: Any) -> Any:
        return Mock(abort=False, cancel_requested=False, preempt_requested=False, pause_requested=False, lease_expires_at=time.time() + 60.0)

    def append_job_logs(self, *args: Any, **kwargs: Any) -> None:
        pass

    def complete_job(self, job_id: str, _nid: str, _tok: int, *, state: str, **kwargs: Any) -> None:
        self.completed.append((job_id, str(state)))

    def release_job(self, job_id: str, _nid: str, _tok: int, *, reason: str = "", **kwargs: Any) -> None:
        self.released.append((job_id, reason))

    def health(self) -> dict[str, Any]:
        return {"ok": True, "authenticated": True, "code_fingerprint": "mismatch"}


# ---------------------------------------------------------------------------
# FW-6: ResidentPool relaxed idle cap & swap jitter tolerance
# ---------------------------------------------------------------------------


def test_resident_swap_jitter_tolerance_and_thresholds(tmp_path: Path) -> None:
    assert MAX_RESIDENT_IDLE_SEC == 600.0
    assert DEFAULT_RESIDENT_MAX_SWAP_DELTA_MIB == 4.0

    th = BurdenThresholds()
    assert th.resident_max_swap_delta_mib == 4.0
    th_custom = BurdenThresholds(resident_max_swap_delta_mib=1.5)
    assert BurdenThresholds.from_dict(json.loads(json.dumps(th_custom.to_dict()))) == th_custom
    assert BurdenThresholds.from_dict({}).resident_max_swap_delta_mib == 4.0

    cfg = AgentConfig(tmp_path, resident_idle_sec=120.0, legacy_gpu_lock_path=None, auto_scan_weights=False)
    agent = WorkerAgent(_StubClient(), cfg, probe=_stub_probe())  # type: ignore[arg-type]
    assert agent._build_thresholds().resident_max_swap_delta_mib == 4.0
    assert agent._resident_swap_delta_ok(None) is True
    assert agent._resident_swap_delta_ok(0.0) is True
    assert agent._resident_swap_delta_ok(0.31) is True
    assert agent._resident_swap_delta_ok(4.0) is True
    assert agent._resident_swap_delta_ok(4.01) is False
    assert agent._resident_swap_delta_ok(12.0) is False

    # Configurable strict 0.0 tolerance and validation of negative values.
    strict_cfg = AgentConfig(tmp_path / "s", resident_max_swap_delta_mib=0.0, legacy_gpu_lock_path=None, auto_scan_weights=False)
    strict_agent = WorkerAgent(_StubClient(), strict_cfg, probe=_stub_probe())  # type: ignore[arg-type]
    assert strict_agent._resident_swap_delta_ok(0.0) is True
    assert strict_agent._resident_swap_delta_ok(0.1) is False
    with pytest.raises(ValidationError):
        AgentConfig(tmp_path / "bad", resident_max_swap_delta_mib=-0.5)

    # Verify _claim_loop respects resident_max_swap_delta_mib (keeps warm on +0.31, retires on +6.0).
    probe = _stub_probe(swap_delta=0.31)
    client = _StubClient()
    ev_agent = WorkerAgent(client, cfg, probe=probe)  # type: ignore[arg-type]
    fake_resident = Mock()
    fake_resident.snapshot.return_value = (9999, 2.0)
    fake_resident.snapshot_footprint_gb.return_value = 2.0
    ev_agent._resident = fake_resident
    claimed = threading.Event()

    def _stop_after_claim(_nid: str, **_kw: Any) -> ClaimResult:
        claimed.set()
        ev_agent._stop_event.set()
        return ClaimResult(job=None)

    client.claim_handler = _stop_after_claim
    watchdog = threading.Timer(5.0, ev_agent._stop_event.set)
    watchdog.start()
    try:
        ev_agent._claim_loop()
    finally:
        watchdog.cancel()
    assert claimed.is_set()
    fake_resident.retire.assert_not_called()

    # Now exceed 4.0 MiB -> retires with force=True.
    ev_agent._stop_event.clear()
    claimed.clear()
    probe.sample_burden.return_value = replace(probe.sample_burden.return_value, swap_delta_10s_mib=6.0)
    watchdog2 = threading.Timer(5.0, ev_agent._stop_event.set)
    watchdog2.start()
    try:
        ev_agent._claim_loop()
    finally:
        watchdog2.cancel()
    assert claimed.is_set()
    fake_resident.retire.assert_called_once_with(force=True)

    # Resident eligibility rejects pausable/demotable jobs, and lifetime.env strips per-claim flags.
    res_cmd = [
        sys.executable,
        "-m",
        "fast_shared.worker_bridge",
        "--run-batch-chunk",
        "--input",
        str(tmp_path / "in.json"),
        "--output",
        str(tmp_path / "out.json"),
        "--verify-batch-model",
        f"--resident-key={'a' * 64}",
    ]
    base_spec = JobSpec.from_profile(
        Profile.GPU,
        res_cmd,
        quiesce="none",
        workload_class="gpu_decode",
        require={"node_id": "n1"},
        pausable=False,
        demotable=False,
        preemptible=False,
    )
    base_job = JobRecord("rj", base_spec, node_id="n1", attempts=1, fencing_token=1)
    assert resident_eligible(base_job, "n1") is True
    assert resident_eligible(replace(base_job, spec=replace(base_spec, pausable=True)), "n1") is False
    assert resident_eligible(replace(base_job, spec=replace(base_spec, demotable=True)), "n1") is False

    seen_lifetime: list[ExecutionSpec] = []
    stub_exec = Mock()
    stub_proc = Mock()
    stub_proc.is_running = True
    stub_exec.launch.side_effect = lambda sp, **_kw: (seen_lifetime.append(sp), stub_proc)[-1]
    pool = ResidentPool(stub_exec, idle_sec=60.0)
    try:
        pool.launch(
            ExecutionSpec(
                job_id="rj",
                cmd=res_cmd,
                timeout_sec=45.0,
                env={
                    "KEEP_ME": "1",
                    TIMEOUT_SEC_ENV: "45",
                    "FAST_WORKER_PAUSABLE": "1",
                    "FAST_WORKER_DEMOTABLE": "1",
                },
            ),
            _ActiveJob(job=base_job, fencing_token=1),
        )
        assert len(seen_lifetime) == 1
        assert seen_lifetime[0].env == {"KEEP_ME": "1"}
    finally:
        if pool.channel is not None:
            pool.channel.close()


# ---------------------------------------------------------------------------
# FW-5: Resumable weight-pack rsync (pull/push, .fw-partial, SHA-256, clonefile, injection)
# ---------------------------------------------------------------------------


def test_weight_pack_rsync_preserves_partial_verifies_sha_and_clones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload_a = b"weights-shard-00001-payload"
    payload_b = b"weights-shard-00002-payload"
    sha_a = hashlib.sha256(payload_a).hexdigest()
    sha_b = hashlib.sha256(payload_b).hexdigest()

    # 1. Timeout preserves .fw-partial in deterministic staging dir; retry reuses it and cleans up on success.
    monkeypatch.setattr(sync_mod, "_rsync_supports_no_compress", lambda _b="rsync": True)
    dest = tmp_path / "model_dest"
    seen_stage_dirs: list[Path] = []
    seen_cmds: list[list[str]] = []
    seen_timeouts: list[float | None] = []

    def _flaky_pull(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        seen_timeouts.append(kwargs.get("timeout"))
        stage = Path(cmd[-1])
        seen_stage_dirs.append(stage)
        partial_file = stage / ".fw-partial" / "shard.safetensors"
        if len(seen_cmds) == 1:
            partial_file.parent.mkdir(parents=True, exist_ok=True)
            partial_file.write_bytes(payload_a[:8])
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)
        # Retry sees the preserved partial bytes and completes.
        assert partial_file.read_bytes() == payload_a[:8]
        (stage / "shard.safetensors").write_bytes(payload_a)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(ArtifactSyncError, match="timed out"):
        pull_weight_pack(
            "worker@192.0.2.12",
            "/var/weights/m/shard.safetensors",
            dest,
            expected_sha256={"shard.safetensors": sha_a},
            runner=_flaky_pull,
        )
    assert not dest.exists()
    assert len(seen_stage_dirs) == 1
    assert (seen_stage_dirs[0] / ".fw-partial" / "shard.safetensors").read_bytes() == payload_a[:8]

    res = pull_weight_pack(
        "worker@192.0.2.12",
        "/var/weights/m/shard.safetensors",
        dest,
        expected_sha256={"shard.safetensors": sha_a},
        runner=_flaky_pull,
    )
    assert res["ok"] is True and res["verified"] is True and res["rsync_invoked"] is True
    assert seen_stage_dirs[0] == seen_stage_dirs[1]
    assert not seen_stage_dirs[0].exists()
    assert (dest / "shard.safetensors").read_bytes() == payload_a
    assert seen_timeouts == [None, None]  # stall timeout used by default, not short wall timeout
    cmd0 = seen_cmds[0]
    assert "--no-compress" in cmd0
    assert "-z" not in cmd0 and "--compress" not in cmd0
    assert "--partial" in cmd0
    assert "--partial-dir=.fw-partial" in cmd0
    assert "--timeout=120" in cmd0
    assert "ServerAliveInterval=15" in cmd0[cmd0.index("-e") + 1]

    # When rsync lacks --no-compress (e.g. macOS openrsync), fall back to --compress-level=0.
    monkeypatch.setattr(sync_mod, "_rsync_supports_no_compress", lambda _b="rsync": False)
    seen_cmds.clear()
    dest2 = tmp_path / "model_dest2"
    pull_weight_pack(
        "worker@192.0.2.12",
        "/var/weights/m/shard.safetensors",
        dest2,
        stall_timeout_sec=180,
        timeout_sec=3600.0,
        runner=lambda cmd, **kw: (
            seen_cmds.append(list(cmd)),
            assert_eq(kw.get("timeout"), 3600.0),
            (Path(cmd[-1]) / "shard.safetensors").write_bytes(payload_a),
            subprocess.CompletedProcess(cmd, 0, "", ""),
        )[-1],
    )
    assert "--compress-level=0" in seen_cmds[0]
    assert "--no-compress" not in seen_cmds[0]
    assert "--timeout=180" in seen_cmds[0]

    # 2. Seed dir clonefile(2) reuse skips rsync when all files match; falls back cleanly on clone failure.
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "a.safetensors").write_bytes(payload_a)
    (seed / "b.safetensors").write_bytes(payload_b)
    dest_seeded = tmp_path / "dest_seeded"
    never_rsync = Mock()
    res_seed = pull_weight_pack(
        "worker@192.0.2.12",
        "/var/weights/m/",
        dest_seeded,
        expected_sha256={"a.safetensors": sha_a, "b.safetensors": sha_b},
        seed_dir=seed,
        runner=never_rsync,
    )
    never_rsync.assert_not_called()
    assert res_seed["rsync_invoked"] is False
    assert res_seed["cloned_files"] == ["a.safetensors", "b.safetensors"]
    assert (dest_seeded / "a.safetensors").read_bytes() == payload_a

    # Simulate EXDEV/ENOTSUP (clonefile_darwin returns False) -> still copies cleanly via shutil.copy2.
    monkeypatch.setattr(sync_mod, "clonefile_darwin", lambda _s, _d: False)
    dest_fb = tmp_path / "dest_fb"
    res_fb = pull_weight_pack(
        "worker@192.0.2.12",
        "/var/weights/m/",
        dest_fb,
        expected_sha256={"a.safetensors": sha_a},
        seed_dir=seed,
        runner=never_rsync,
    )
    assert res_fb["cow_cloned_files"] == []
    assert res_fb["cloned_files"] == ["a.safetensors"]
    assert (dest_fb / "a.safetensors").read_bytes() == payload_a

    # 2b. Partial seed emits --exclude=/<escaped> (including glob chars) so rsync skips seeded files.
    monkeypatch.setattr(sync_mod, "_rsync_supports_no_compress", lambda _b="rsync": True)
    wild_seed = tmp_path / "wild_seed"
    wild_seed.mkdir()
    (wild_seed / "shard[1].safetensors").write_bytes(payload_a)
    partial_cmds: list[list[str]] = []
    dest_part = tmp_path / "dest_part"
    res_part = pull_weight_pack(
        "worker@192.0.2.12",
        "/var/weights/m/",
        dest_part,
        expected_sha256={"shard[1].safetensors": sha_a, "shard[2].safetensors": sha_b},
        seed_dir=wild_seed,
        runner=lambda cmd, **_kw: (
            partial_cmds.append(list(cmd)),
            (Path(cmd[-1]) / "shard[2].safetensors").write_bytes(payload_b),
            subprocess.CompletedProcess(cmd, 0, "", ""),
        )[-1],
    )
    assert res_part["rsync_invoked"] is True
    assert res_part["cloned_files"] == ["shard[1].safetensors"]
    assert r"--exclude=/shard\[1\].safetensors" in partial_cmds[0]
    assert (dest_part / "shard[1].safetensors").read_bytes() == payload_a
    assert (dest_part / "shard[2].safetensors").read_bytes() == payload_b

    # 2c. Symlinked intermediate dir inside staging_dir is rejected and staging_dir is cleaned up.
    outside_stage = tmp_path / "outside_stage"
    outside_stage.mkdir()
    dest_sym = tmp_path / "dest_sym"
    sym_key = hashlib.sha256(b"worker@192.0.2.12:/var/weights/m/").hexdigest()[:16]
    pre_stage = dest_sym.parent / f".{dest_sym.name}.fw-weight-stage-{sym_key}"
    pre_stage.mkdir(parents=True)
    (pre_stage / "sub").symlink_to(outside_stage)
    with pytest.raises(BundleSecurityError, match="symlink"):
        pull_weight_pack(
            "worker@192.0.2.12",
            "/var/weights/m/",
            dest_sym,
            expected_sha256={"sub/a.safetensors": sha_a},
            runner=never_rsync,
        )
    assert not pre_stage.exists()
    assert outside_stage.is_dir()

    # 3. SHA-256 mismatch on pull removes staging dir and does not pollute dest.
    dest_bad = tmp_path / "dest_bad"
    bad_stages: list[Path] = []
    with pytest.raises(BundleSecurityError, match="SHA-256 mismatch"):
        pull_weight_pack(
            "worker@192.0.2.12",
            "/var/weights/m/shard.safetensors",
            dest_bad,
            expected_sha256={"shard.safetensors": sha_a},
            runner=lambda cmd, **_kw: (
                bad_stages.append(Path(cmd[-1])),
                (Path(cmd[-1]) / "shard.safetensors").write_bytes(b"corrupt"),
                subprocess.CompletedProcess(cmd, 0, "", ""),
            )[-1],
        )
    assert not dest_bad.exists()
    assert bad_stages and not bad_stages[0].exists()

    # 4. push_weight_pack verifies local SHA-256 before calling rsync and forwards resumable flags.
    push_src = tmp_path / "push_src.safetensors"
    push_src.write_bytes(payload_a)
    with pytest.raises(BundleSecurityError, match="SHA-256 mismatch"):
        push_weight_pack(
            push_src,
            "worker@192.0.2.12",
            "/var/weights/out/",
            expected_sha256={"push_src.safetensors": sha_b},
            runner=never_rsync,
        )
    never_rsync.assert_not_called()

    push_cmds: list[list[str]] = []
    res_push = push_weight_pack(
        push_src,
        "worker@192.0.2.12",
        "/var/weights/out/",
        expected_sha256={"push_src.safetensors": sha_a},
        runner=lambda cmd, **_kw: (push_cmds.append(list(cmd)), subprocess.CompletedProcess(cmd, 0, "", ""))[-1],
    )
    assert res_push["ok"] is True and res_push["verified"] is True
    assert "--partial-dir=.fw-partial" in push_cmds[0]
    assert "--timeout=120" in push_cmds[0]
    assert push_cmds[0][-1] == "worker@192.0.2.12:/var/weights/out/"

    # 5. Injection, traversal, option-flag, and symlink rejection before calling runner.
    for bad_host in ("-oProxyCommand=evil", "user@-Fcfg", "user@host::mod", "a;rm"):
        with pytest.raises(BundleSecurityError):
            pull_weight_pack(bad_host, "/var/w/a.bin", tmp_path / "x", runner=never_rsync)
        with pytest.raises(BundleSecurityError):
            push_weight_pack(push_src, bad_host, "/var/w/a.bin", runner=never_rsync)
    for bad_path in ("--rsh=evil", "-e/bin/sh", "/var/w/../etc/passwd", "/var/w/a;id", "/var/w/$(id)", "/"):
        with pytest.raises(BundleSecurityError):
            pull_weight_pack("worker@192.0.2.12", bad_path, tmp_path / "x", runner=never_rsync)
        with pytest.raises(BundleSecurityError):
            push_weight_pack(push_src, "worker@192.0.2.12", bad_path, runner=never_rsync)
    for bad_partial in ("../evil", "-flag", "a/b", "..", "."):
        with pytest.raises(BundleSecurityError):
            pull_weight_pack("worker@192.0.2.12", "/var/w/a.bin", tmp_path / "x", partial_dir=bad_partial, runner=never_rsync)
    sym_src = tmp_path / "sym_src"
    sym_src.symlink_to(push_src)
    with pytest.raises(BundleSecurityError):
        push_weight_pack(sym_src, "worker@192.0.2.12", "/var/w/", runner=never_rsync)
    with pytest.raises(ValidationError):
        pull_weight_pack("worker@192.0.2.12", "/var/w/a.bin", tmp_path / "x", stall_timeout_sec=0, runner=never_rsync)
    with pytest.raises(ValidationError):
        pull_weight_pack("worker@192.0.2.12", "/var/w/a.bin", tmp_path / "x", timeout_sec=float("inf"), runner=never_rsync)
    never_rsync.assert_not_called()


def assert_eq(a: Any, b: Any) -> None:
    assert a == b


def test_weight_pack_real_local_rsync_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rsync_bin = shutil.which("rsync")
    if rsync_bin is None:
        pytest.skip("rsync not installed")
    ssh_shim = tmp_path / "ssh_shim.sh"
    ssh_shim.write_text("#!/bin/sh\nshift\nexec \"$@\"\n", encoding="utf-8")
    ssh_shim.chmod(0o755)

    def _local_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        patched = list(cmd)
        if patched[0] == "rsync":
            patched[0] = rsync_bin
            if "-e" in patched:
                patched[patched.index("-e") + 1] = str(ssh_shim)
        return subprocess.run(patched, **kwargs)

    src_dir = tmp_path / "remote_models"
    src_dir.mkdir()
    data = b"real-rsync-weight-bytes-987654321"
    (src_dir / "model.safetensors").write_bytes(data)
    digest = compute_file_sha256(src_dir / "model.safetensors")

    pulled = tmp_path / "pulled"
    res_pull = pull_weight_pack(
        "localhost",
        f"{src_dir}/",
        pulled,
        expected_sha256={"model.safetensors": digest},
        runner=_local_runner,
    )
    assert res_pull["ok"] is True
    assert (pulled / "model.safetensors").read_bytes() == data

    pushed = tmp_path / "pushed"
    pushed.mkdir()
    res_push = push_weight_pack(
        f"{pulled}/",
        "localhost",
        f"{pushed}/",
        expected_sha256={"model.safetensors": digest},
        runner=_local_runner,
    )
    assert res_push["ok"] is True
    assert (pushed / "model.safetensors").read_bytes() == data

    # Partial-seed pull against real rsync: seeded shard_a is excluded so corrupt remote copy is skipped.
    src_part = tmp_path / "remote_part"
    src_part.mkdir()
    good_a = b"good-seeded-shard-a"
    good_b = b"fresh-remote-shard-b"
    (src_part / "shard_a.bin").write_bytes(b"corrupt-remote-shard-a-longer")
    (src_part / "shard_b.bin").write_bytes(good_b)
    seed_part = tmp_path / "seed_part"
    seed_part.mkdir()
    (seed_part / "shard_a.bin").write_bytes(good_a)
    pulled_part = tmp_path / "pulled_part"
    res_real_part = pull_weight_pack(
        "localhost",
        f"{src_part}/",
        pulled_part,
        expected_sha256={
            "shard_a.bin": hashlib.sha256(good_a).hexdigest(),
            "shard_b.bin": hashlib.sha256(good_b).hexdigest(),
        },
        seed_dir=seed_part,
        runner=_local_runner,
    )
    assert res_real_part["ok"] is True and res_real_part["rsync_invoked"] is True
    assert (pulled_part / "shard_a.bin").read_bytes() == good_a
    assert (pulled_part / "shard_b.bin").read_bytes() == good_b


# ---------------------------------------------------------------------------
# FW-5: discover_cached_weights periodic / mtime refresh
# ---------------------------------------------------------------------------


def test_agent_refreshes_cached_weights_on_mtime_ttl_and_retries_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wdir = tmp_path / "weights"
    wdir.mkdir()
    # Backdate wdir before creating WorkerAgent so writing tiny.gguf always bumps mtime.
    os.utime(wdir, (1_700_000_000.0, 1_700_000_000.0))
    hf_home = tmp_path / "hf"
    (hf_home / "hub" / "models--org--m1" / "snapshots").mkdir(parents=True)
    scan_calls = 0
    orig_discover = agent_mod.discover_cached_weights

    def _counting_discover(*args: Any, **kwargs: Any) -> Any:
        nonlocal scan_calls
        scan_calls += 1
        return orig_discover(*args, **kwargs)

    monkeypatch.setattr(agent_mod, "discover_cached_weights", _counting_discover)
    client = _StubClient()
    cfg = AgentConfig(
        state_dir=tmp_path / "state",
        legacy_gpu_lock_path=None,
        weights_dirs=(str(wdir),),
        hf_home=str(hf_home),
        auto_scan_weights=True,
        weights_refresh_interval_sec=60.0,
    )
    agent = WorkerAgent(client, cfg, probe=_stub_probe())  # type: ignore[arg-type]
    base_mono = agent._last_weights_refresh_mono
    assert agent._caps.has_weights == []
    initial_scans = scan_calls

    # Unchanged roots within TTL -> no rescan / no register_node.
    assert agent.refresh_cached_weights(now_mono=base_mono + 5.0) is False
    assert client.register_calls == []
    assert scan_calls == initial_scans

    # Adding a top-level .gguf bumps root mtime -> refreshes even before TTL expires.
    (wdir / "tiny.gguf").write_bytes(b"gguf")
    assert agent.refresh_cached_weights(now_mono=base_mono + 6.0) is True
    assert "tiny.gguf" in agent._caps.has_weights
    assert len(client.register_calls) == 1
    assert client.register_calls[0][2] is None and client.register_calls[0][3] is None
    assert scan_calls == initial_scans + 1

    # Nested snapshot added (without changing hf_home/hub mtime) -> picked up once TTL expires.
    snap = hf_home / "hub" / "models--org--m1" / "snapshots" / "rev1"
    snap.mkdir()
    (snap / "model.safetensors").write_bytes(b"st")
    assert agent.refresh_cached_weights(now_mono=base_mono + 20.0) is False
    # Transient register failure marks dirty, respects 2.0s backoff, then retries without re-scanning.
    client.register_error = OSError("offline")
    assert agent.refresh_cached_weights(now_mono=base_mono + 70.0) is True
    assert "org/m1" in agent._caps.has_weights
    assert len(client.register_calls) == 2
    assert client.register_calls[1][2] is None and client.register_calls[1][3] is None
    assert scan_calls == initial_scans + 2
    client.register_error = None
    assert agent.refresh_cached_weights(now_mono=base_mono + 71.0) is False
    assert len(client.register_calls) == 2  # still within 2.0s backoff window
    assert scan_calls == initial_scans + 2
    assert agent.refresh_cached_weights(now_mono=base_mono + 72.0) is False
    assert len(client.register_calls) == 3
    assert client.register_calls[2][2] is None and client.register_calls[2][3] is None
    assert scan_calls == initial_scans + 2  # dirty-only retry skipped disk scan


# ---------------------------------------------------------------------------
# FW-5: state_dir/work/ GC (WorkerAgent + StateStore.gc_terminal_jobs)
# ---------------------------------------------------------------------------


def test_agent_and_store_gc_orphaned_workdirs_safely(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    work = state_dir / "work"
    work.mkdir(parents=True)
    now_ts = 100_000.0
    old_ts = now_ts - 7200.0
    fresh_ts = now_ts - 30.0

    # Stale orphan dir (should be removed).
    stale_dir = work / "dead-job_1"
    stale_dir.mkdir()
    (stale_dir / "file.bin").write_bytes(b"12345")
    os.utime(stale_dir / "file.bin", (old_ts, old_ts))
    os.utime(stale_dir, (old_ts, old_ts))

    # Stale orphan dir containing a symlink to external data -> external data MUST survive!
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("keep-me", encoding="utf-8")
    stale_with_sym = work / "dead-sym_2"
    stale_with_sym.mkdir()
    (stale_with_sym / "link").symlink_to(outside)
    os.utime(stale_with_sym / "link", (old_ts, old_ts), follow_symlinks=False)
    os.utime(stale_with_sym, (old_ts, old_ts))

    # Top-level stale symlink in work/ -> symlink unlinked, target untouched!
    top_link = work / "dead-toplink_3"
    top_link.symlink_to(outside)
    os.utime(top_link, (old_ts, old_ts), follow_symlinks=False)

    # Fresh orphan dir within grace period -> preserved (e.g. retained for rsync).
    fresh_dir = work / "recent-rsync_1"
    fresh_dir.mkdir()
    (fresh_dir / "out.bin").write_bytes(b"abc")
    os.utime(fresh_dir / "out.bin", (fresh_ts, fresh_ts))
    os.utime(fresh_dir, (fresh_ts, fresh_ts))

    # Active job dir (even with old mtime!) and active probe dir -> preserved!
    active_dir = work / "live-job_4"
    active_dir.mkdir()
    os.utime(active_dir, (old_ts, old_ts))
    probe_dir = work / "tmp_probe_xyz"
    probe_dir.mkdir()
    os.utime(probe_dir, (old_ts, old_ts))

    cfg = AgentConfig(state_dir=state_dir, legacy_gpu_lock_path=None, auto_scan_weights=False, work_gc_grace_sec=3600.0)
    agent = WorkerAgent(_StubClient(), cfg, probe=_stub_probe())  # type: ignore[arg-type]
    live_job = JobRecord("live-job", JobSpec.from_profile(Profile.CPU, ["true"]), fencing_token=4)
    probe_job = JobRecord("probe-job", JobSpec.from_profile(Profile.CPU, ["true"]), fencing_token=1)
    agent._active_jobs["live-job"] = _ActiveJob(job=live_job, fencing_token=4)
    agent._active_jobs["probe-job"] = _ActiveJob(job=probe_job, fencing_token=1, workdir_name="tmp_probe_xyz")

    res = agent.gc_orphaned_workdirs(now=now_ts)
    assert set(res["removed"]) == {"dead-job_1", "dead-sym_2", "dead-toplink_3"}
    assert set(res["skipped_active"]) == {"live-job_4", "tmp_probe_xyz"}
    assert res["skipped_fresh"] == ["recent-rsync_1"]
    assert res["freed_bytes"] == 5
    assert not stale_dir.exists()
    assert not stale_with_sym.exists()
    assert not top_link.is_symlink()
    assert secret.read_text(encoding="utf-8") == "keep-me"
    assert fresh_dir.is_dir() and active_dir.is_dir() and probe_dir.is_dir()

    # StateStore.gc_terminal_jobs also prunes work/<pruned_jid>_<token>.
    with StateStore(tmp_path / "gc.db") as store:
        st_dir = tmp_path / "coord_state"
        (st_dir / "work" / "old-term_1").mkdir(parents=True)
        (st_dir / "work" / "old-term_1" / "x.txt").write_bytes(b"xy")
        (st_dir / "work" / "keep-act_1").mkdir(parents=True)
        (st_dir / "work" / "old-term_9").symlink_to(outside)
        store.submit_job(JobSpec.from_profile(Profile.CPU, ["true"]), job_id="old-term", now=10.0)
        store.register_node("n1", NodeCapabilities(cpu_cores=4), now=10.0)
        c = store.claim_next_job("n1", now=11.0)
        assert c.job is not None and c.job.job_id == "old-term"
        store.complete_job("old-term", "n1", c.job.fencing_token, state=JobState.SUCCEEDED, now=20.0)
        store.submit_job(JobSpec.from_profile(Profile.CPU, ["true"]), job_id="keep-act", now=10.0)
        dry = store.gc_terminal_jobs(100.0, state_dir=st_dir, dry_run=True, now=500.0)
        assert dry["removed_files"] == 1 and (st_dir / "work" / "old-term_1").exists()
        real = store.gc_terminal_jobs(100.0, state_dir=st_dir, dry_run=False, now=500.0)
        assert real["removed_files"] == 1
        assert not (st_dir / "work" / "old-term_1").exists()
        assert (st_dir / "work" / "keep-act_1").exists()
        assert secret.read_text(encoding="utf-8") == "keep-me"


# ---------------------------------------------------------------------------
# FW-5: Unpacked bundle cache on HttpBundleSyncer (CoW clone, LRU, symlink, protected)
# ---------------------------------------------------------------------------


def test_http_bundle_syncer_unpacked_cache_hit_lru_and_safety(tmp_path: Path) -> None:
    def _make_bundle(name: str, text: str) -> tuple[bytes, str]:
        d = tmp_path / f"src_{name}"
        d.mkdir()
        (d / "main.py").write_text(text, encoding="utf-8")
        return pack_bundle(d)

    b1, sha1 = _make_bundle("1", "one")
    b2, sha2 = _make_bundle("2", "two")
    b3, sha3 = _make_bundle("3", "three")
    downloads: list[str] = []
    client = Mock()
    bundles = {sha1: b1, sha2: b2, sha3: b3, "b" * 64: b"bad-bytes"}
    client.download_bundle.side_effect = lambda bid: (downloads.append(bid), bundles[bid])[-1]

    cache_dir = tmp_path / "bundle_cache"
    work_root = tmp_path / "work"
    syncer = HttpBundleSyncer(unpacked_cache_dir=cache_dir, max_cached_bundles=2)

    j1 = JobRecord("j1", JobSpec.from_profile(Profile.CPU, ["true"], sync_mode="bundle", bundle_id=sha1), fencing_token=1)
    j1b = JobRecord("j1b", JobSpec.from_profile(Profile.CPU, ["true"], sync_mode="bundle", bundle_id=sha1), fencing_token=1)
    w1 = syncer.materialize_for_job(j1, client, work_root)
    assert downloads == [sha1]
    # Mutating w1 must not corrupt the cached entry or j1b's cloned workdir.
    (w1 / "main.py").write_text("mutated", encoding="utf-8")
    w1b = syncer.materialize_for_job(j1b, client, work_root)
    assert downloads == [sha1]  # cache hit!
    assert (w1b / "main.py").read_text(encoding="utf-8") == "one"
    assert (cache_dir / sha1 / "main.py").read_text(encoding="utf-8") == "one"

    # Bad SHA-256 fails closed without populating cache or workdir.
    jbad = JobRecord("jbad", JobSpec.from_profile(Profile.CPU, ["true"], sync_mode="bundle", bundle_id="b" * 64), fencing_token=1)
    with pytest.raises(BundleSecurityError, match="SHA-256 mismatch"):
        syncer.materialize_for_job(jbad, client, work_root)
    assert not (cache_dir / ("b" * 64)).exists()
    assert not (work_root / "jbad_1").exists()

    # LRU eviction: populate sha2, touch sha1 (making sha2 oldest), add sha3 -> sha2 evicted, sha1 & sha3 kept.
    j2 = JobRecord("j2", JobSpec.from_profile(Profile.CPU, ["true"], sync_mode="bundle", bundle_id=sha2), fencing_token=1)
    syncer.materialize_for_job(j2, client, work_root)
    os.utime(cache_dir / sha2, (100.0, 100.0))
    os.utime(cache_dir / sha1, (200.0, 200.0))
    j3 = JobRecord("j3", JobSpec.from_profile(Profile.CPU, ["true"], sync_mode="bundle", bundle_id=sha3), fencing_token=1)
    syncer.materialize_for_job(j3, client, work_root)
    assert (cache_dir / sha1).is_dir()
    assert not (cache_dir / sha2).exists()
    assert (cache_dir / sha3).is_dir()

    # Protected jobs bypass unpacked bundle cache.
    downloads.clear()
    jprot = JobRecord(
        "jprot",
        JobSpec.from_profile(
            Profile.GPU,
            ["python", "-I", "-m", "fast_shared.worker_bridge", "--protected-node=n", "--run-batch-chunk"],
            sync_mode="bundle",
            bundle_id=sha2,
            python_mode="none",
            quiesce="none",
            require={"node_id": "n"},
            prefer={"node_id": "n"},
            artifacts=["chunk_out.json"],
            protected_node_id="n",
        ),
        fencing_token=1,
    )
    syncer.materialize_for_job(jprot, client, work_root)
    assert downloads == [sha2]
    assert not (cache_dir / sha2).exists()

    # Protected command also bypasses cache even when protected_node_id was omitted (older coordinator).
    downloads.clear()
    jprot_cmd = JobRecord("jprot_cmd", replace(jprot.spec, protected_node_id=None), fencing_token=1)
    assert jprot_cmd.spec.protected_command is True
    syncer.materialize_for_job(jprot_cmd, client, work_root)
    assert downloads == [sha2]
    assert not (cache_dir / sha2).exists()

    # Symlinked cache entry is rejected.
    outside = tmp_path / "outside_cache"
    outside.mkdir()
    (cache_dir / sha2).symlink_to(outside)
    with pytest.raises(BundleSecurityError, match="symlink"):
        syncer.materialize_for_job(j2, client, work_root)


# ---------------------------------------------------------------------------
# FW-8/9: Env propagation & FAST_WORKER_PAUSABLE / FAST_WORKER_DEMOTABLE
# ---------------------------------------------------------------------------


def test_env_propagation_mlx_cache_timeout_and_pausable_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    req = PlacementRequest(mlx_cache_limit_bytes=268_435_456)
    penv = build_placement_env(req)
    assert penv[MLX_CACHE_LIMIT_BYTES_ENV] == "268435456"

    # build_child_env validates & canonicalizes valid values and strips invalid/injected ones.
    cenv = build_child_env(
        req,
        base_env={MLX_CACHE_LIMIT_BYTES_ENV: "536870912", TIMEOUT_SEC_ENV: "900.0"},
        spec_env={MLX_CACHE_LIMIT_BYTES_ENV: " 134217728 "},
        timeout_sec=125.5,
    )
    assert cenv[MLX_CACHE_LIMIT_BYTES_ENV] == "134217728"
    assert cenv[TIMEOUT_SEC_ENV] == "125.5"

    # Explicit mlx_cache_limit_bytes beats base_env; invalid spec_env does not fall back to base_env.
    cenv_exp = build_child_env(
        base_env={MLX_CACHE_LIMIT_BYTES_ENV: "536870912"},
        mlx_cache_limit_bytes=67_108_864,
    )
    assert cenv_exp[MLX_CACHE_LIMIT_BYTES_ENV] == "67108864"
    cenv_base = build_child_env(base_env={MLX_CACHE_LIMIT_BYTES_ENV: "536870912"})
    assert cenv_base[MLX_CACHE_LIMIT_BYTES_ENV] == "536870912"
    cenv_bad_spec = build_child_env(
        base_env={MLX_CACHE_LIMIT_BYTES_ENV: "536870912"},
        spec_env={MLX_CACHE_LIMIT_BYTES_ENV: "not-a-number"},
    )
    assert MLX_CACHE_LIMIT_BYTES_ENV not in cenv_bad_spec

    for bad_int in ("0", "-1", "1.5", "abc", "100\nEVIL=1", "10;rm", "1_000", "9" * 5000):
        stripped = build_child_env(spec_env={MLX_CACHE_LIMIT_BYTES_ENV: bad_int})
        assert MLX_CACHE_LIMIT_BYTES_ENV not in stripped, bad_int
    for bad_float in ("0", "-5", "nan", "inf", "-inf", "abc", "10\nEVIL=1", "10;rm", "1_000"):
        stripped = build_child_env(spec_env={TIMEOUT_SEC_ENV: bad_float})
        assert TIMEOUT_SEC_ENV not in stripped, bad_float

    with pytest.raises(ValueError):
        PlacementRequest(mlx_cache_limit_bytes=0)
    with pytest.raises(ValueError):
        PlacementRequest(mlx_cache_limit_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_child_env(mlx_cache_limit_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_child_env(timeout_sec=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_child_env(timeout_sec=float("nan"))

    # JobExecutor strips stale inherited timeout/pausable/demotable for unbounded non-pausable runs.
    monkeypatch.setenv(TIMEOUT_SEC_ENV, "840")
    monkeypatch.setenv("FAST_WORKER_PAUSABLE", "1")
    monkeypatch.setenv("FAST_WORKER_DEMOTABLE", "1")
    out_json = tmp_path / "child_env.json"
    dump_cmd = [
        sys.executable,
        "-c",
        (
            "import json, os, sys; from pathlib import Path; "
            "keys=('FAST_WORKER_TIMEOUT_SEC','FAST_WORKER_MLX_CACHE_LIMIT_BYTES','FAST_WORKER_PAUSABLE','FAST_WORKER_DEMOTABLE'); "
            "Path(sys.argv[1]).write_text(json.dumps({k: os.environ.get(k) for k in keys}))"
        ),
        str(out_json),
    ]
    executor = JobExecutor(NoopPlacement())
    rec_unb = executor.launch(
        ExecutionSpec(
            job_id="unb",
            cmd=dump_cmd,
            timeout_sec=None,
            pausable=False,
            demotable=False,
            placement=PlacementRequest(mlx_cache_limit_bytes=67_108_864),
            log_path=str(tmp_path / "unb.log"),
        )
    ).wait()
    assert rec_unb.state == "succeeded"
    seen = json.loads(out_json.read_text())
    assert seen == {
        TIMEOUT_SEC_ENV: None,
        MLX_CACHE_LIMIT_BYTES_ENV: "67108864",
        "FAST_WORKER_PAUSABLE": None,
        "FAST_WORKER_DEMOTABLE": None,
    }

    # WorkerAgent exports FAST_WORKER_PAUSABLE=1, FAST_WORKER_DEMOTABLE=1, FAST_WORKER_TIMEOUT_SEC, and MLX cache.
    captured_specs: list[ExecutionSpec] = []

    class _CapExec:
        placement_backend = NoopPlacement()

        def launch(self, spec: ExecutionSpec, **_kw: Any) -> Any:
            captured_specs.append(spec)
            h = Mock()
            h.pid = 1234
            h.pgid = 1234
            h.is_running = False
            h.is_paused = False
            h.is_demoted = False
            h.plan = PlacementPlan()
            h.wait.return_value = ExecutionReceipt(job_id=spec.job_id, state="succeeded", exit_code=0)
            return h

    cfg = AgentConfig(
        state_dir=tmp_path / "st",
        legacy_gpu_lock_path=None,
        auto_scan_weights=False,
        mlx_cache_limit_bytes=128 * 1024 * 1024,
    )
    agent = WorkerAgent(_StubClient(), cfg, probe=_stub_probe(), executor=_CapExec())  # type: ignore[arg-type]
    j_p = JobRecord(
        "jp",
        JobSpec.from_profile(Profile.CPU, ["true"], pausable=True, demotable=True, timeout_sec=90.0),
        fencing_token=1,
    )
    agent._run_job(_ActiveJob(job=j_p, fencing_token=1, lease_until=time.monotonic() + 30.0))
    j_np = JobRecord(
        "jnp",
        JobSpec.from_profile(Profile.CPU, ["true"], pausable=False, demotable=False, unbounded=True),
        fencing_token=1,
    )
    agent._run_job(_ActiveJob(job=j_np, fencing_token=1, lease_until=time.monotonic() + 30.0))
    assert captured_specs[0].env["FAST_WORKER_PAUSABLE"] == "1"
    assert captured_specs[0].env["FAST_WORKER_DEMOTABLE"] == "1"
    assert captured_specs[0].env[TIMEOUT_SEC_ENV] == "90"
    assert captured_specs[0].env[MLX_CACHE_LIMIT_BYTES_ENV] == str(128 * 1024 * 1024)
    assert "FAST_WORKER_PAUSABLE" not in captured_specs[1].env
    assert "FAST_WORKER_DEMOTABLE" not in captured_specs[1].env
    assert TIMEOUT_SEC_ENV not in captured_specs[1].env


# ---------------------------------------------------------------------------
# d105366a residuals: #3 claim2 protected_fingerprint, #4 detached PGID, #5 HEAD 60s GC grace
# ---------------------------------------------------------------------------


def test_claim2_forwards_protected_fingerprint_on_both_sites(tmp_path: Path) -> None:
    lock = str(tmp_path / "gpu.lock")
    client = _StubClient(protected_transport=True)
    cfg = AgentConfig(
        state_dir=tmp_path / "st",
        node_id="n1",
        legacy_gpu_lock_path=lock,
        auto_scan_weights=False,
        strict_drain_timeout_sec=5.0,
        strict_quiesce_wait_sec=0.5,
    )
    agent = WorkerAgent(client, cfg, probe=_stub_probe())  # type: ignore[arg-type]
    assert agent._caps.protected_placement == 1

    # Add one pausable active CPU job so first claim2 returning needs_strict_drain triggers second claim2.
    cpu_job = JobRecord("cpu-1", JobSpec.from_profile(Profile.CPU, ["true"], pausable=True), fencing_token=1)
    cpu_handle = Mock()
    cpu_handle.job_id = "cpu-1"
    cpu_handle.is_running = True
    cpu_handle.is_paused = False

    def _pause_cpu() -> bool:
        cpu_handle.is_paused = True
        return True

    def _resume_cpu() -> bool:
        cpu_handle.is_paused = False
        agent._active_jobs.pop("cpu-1", None)
        return True

    cpu_handle.pause.side_effect = _pause_cpu
    cpu_handle.resume.side_effect = _resume_cpu
    agent._active_jobs["cpu-1"] = _ActiveJob(job=cpu_job, fencing_token=1, handle=cpu_handle)

    def _claim_seq(_nid: str, **_kw: Any) -> ClaimResult:
        if len(client.claim_calls) == 1:
            return ClaimResult(job=None, needs_strict_drain=True, reserved_job_id="strict-1")
        return ClaimResult(job=None, needs_strict_drain=False)

    client.claim_handler = _claim_seq
    agent._wait_for_strict_quiescence = lambda **_kw: (True, NodeTelemetry(free_uma_gb=12.0))  # type: ignore[method-assign]
    agent._execute_strict_reservation("strict-1")
    assert len(client.claim_calls) == 2
    assert client.claim_calls[0].get("protected_fingerprint") == agent._code_fingerprint
    assert client.claim_calls[1].get("protected_fingerprint") == agent._code_fingerprint


def test_detached_pgid_demote_promote_pause_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """d105366a residual #4: demote/promote/pause/resume reach start_new_session grandchildren."""
    gc_pid_file = tmp_path / "gc.pid"
    gc_tick_file = tmp_path / "gc.tick"
    gc_script = (
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(str(os.getpgrp()))\n"
        "i = 0\n"
        "while True:\n"
        "    Path(sys.argv[2]).write_text(str(i))\n"
        "    i += 1\n"
        "    time.sleep(0.02)\n"
    )
    leader_script = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {gc_script!r}, sys.argv[1], sys.argv[2]], start_new_session=True)\n"
        "time.sleep(30)\n"
    )

    events: list[tuple[str, int]] = []

    class _SpyPlacement(NoopPlacement):
        def demote_pgid(self, pgid: int) -> list[int]:
            events.append(("demote", pgid))
            return [pgid]

        def promote_pgid(self, pgid: int) -> list[int]:
            events.append(("promote", pgid))
            return [pgid]

        def pause_pgid(self, pgid: int) -> bool:
            events.append(("pause", pgid))
            return pause_process_group(pgid)

        def resume_pgid(self, pgid: int) -> bool:
            events.append(("resume", pgid))
            return resume_process_group(pgid)

    executor = JobExecutor(_SpyPlacement())
    handle = executor.launch(
        ExecutionSpec(
            job_id="det-pg",
            cmd=[sys.executable, "-c", leader_script, str(gc_pid_file), str(gc_tick_file)],
            pausable=True,
            demotable=True,
            timeout_sec=15.0,
            kill_grace_sec=0.2,
            log_path=str(tmp_path / "det.log"),
        )
    )
    try:
        deadline = time.monotonic() + 5.0
        while (
            not gc_pid_file.exists()
            or not gc_pid_file.read_text().strip()
            or not gc_tick_file.exists()
        ):
            assert time.monotonic() < deadline, (tmp_path / "det.log").read_text(errors="replace")
            time.sleep(0.02)
        gc_pgid = int(gc_pid_file.read_text().strip())
        assert gc_pgid != handle.pgid

        events.clear()
        demoted = handle.demote()
        assert {handle.pgid, gc_pgid}.issubset(set(demoted))
        assert ("demote", handle.pgid) in events and ("demote", gc_pgid) in events

        events.clear()
        promoted = handle.promote()
        assert {handle.pgid, gc_pgid}.issubset(set(promoted))
        assert ("promote", handle.pgid) in events and ("promote", gc_pgid) in events

        events.clear()
        assert handle.pause() is True
        assert ("pause", handle.pgid) in events and ("pause", gc_pgid) in events
        # Detached grandchild must actually stop incrementing its tick counter while paused.
        quiesce_deadline = time.monotonic() + 2.0
        snap = ""
        while True:
            first = gc_tick_file.read_text() if gc_tick_file.exists() else ""
            time.sleep(0.08)
            second = gc_tick_file.read_text() if gc_tick_file.exists() else ""
            if first == second:
                snap = second
                break
            assert time.monotonic() < quiesce_deadline

        events.clear()
        assert handle.resume() is True
        assert ("resume", handle.pgid) in events and ("resume", gc_pgid) in events
        resume_deadline = time.monotonic() + 3.0
        while (gc_tick_file.read_text() if gc_tick_file.exists() else "") == snap:
            assert time.monotonic() < resume_deadline
            time.sleep(0.02)

        # Refresh error drops cached detached PGIDs unless allow_cached_on_error=True (resume path),
        # and recycled start_key evicts the stale PID/PGID instead of returning it.
        with monkeypatch.context() as mp:
            saved_pid_pgid = dict(handle._detached_pid_pgid)
            saved_pgids = set(handle._detached_pgids)
            saved_starts = dict(handle._detached_pid_start)
            try:
                fake_pid = 999_991
                handle._detached_pid_pgid[fake_pid] = fake_pid
                handle._detached_pgids.add(fake_pid)
                handle._detached_pid_start[fake_pid] = 111
                mp.setattr(handle, "_refresh_detached_descendants", Mock(side_effect=OSError("boom")))
                assert handle._collect_live_pgids_for_policy(allow_cached_on_error=False) == [handle.pgid]
                assert fake_pid in handle._collect_live_pgids_for_policy(allow_cached_on_error=True)

                mp.setattr(
                    handle,
                    "_refresh_detached_descendants",
                    lambda: ({fake_pid: fake_pid}, {fake_pid}),
                )
                mp.setattr(executor_mod, "read_pid_footprint_sample", lambda _p: (222, 0.0))
                assert handle._collect_live_pgids_for_policy() == [handle.pgid]
                assert fake_pid not in handle._detached_pgids
                assert fake_pid not in handle._detached_pid_pgid
            finally:
                handle._detached_pid_pgid = saved_pid_pgid
                handle._detached_pgids = saved_pgids
                handle._detached_pid_start = saved_starts
    finally:
        handle.cancel()
        handle.wait(timeout=5.0)


def test_head_bundle_touch_gets_60s_gc_grace_under_disk_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """d105366a residual #5: HEAD-touched / freshly recorded bundles survive GC for 60s even at cap=0."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "app.py").write_text("print('hi')\n", encoding="utf-8")
    payload, sha = pack_bundle(ws)

    with CoordinatorServer(CoordinatorConfig(state_dir=tmp_path / "coord", port=0)) as srv:
        client = HttpCoordinatorClient(srv.url, srv.token)
        client.upload_bundle(payload, sha256=sha)
        bundle_path = srv._bundles_dir / f"{sha}.tar.gz"
        # Age the recorded bundle in SQLite, then issue HEAD /v1/bundles/{sha} to refresh created_at.
        with srv.store._write_tx() as tx:
            tx.execute("UPDATE bundles SET created_at = ? WHERE bundle_id = ?", (10.0, sha))
        assert client.bundle_exists(sha) is True
        touched_ts = float(srv.store.get_bundle(sha)["created_at"])
        assert touched_ts > 1000.0

        # Within 60s grace period, even max_total_mib=0.0 must keep the HEAD-touched bundle!
        gc_within = srv.store.gc_completed_artifacts(
            tmp_path / "coord",
            max_total_mib=0.0,
            retention_days=0.0,
            now=touched_ts + 30.0,
        )
        assert bundle_path.is_file()
        assert gc_within["deleted_items"] == 0

        # Once 60s grace period elapses (still unreferenced), GC deletes it cleanly.
        gc_after = srv.store.gc_completed_artifacts(
            tmp_path / "coord",
            max_total_mib=0.0,
            retention_days=14.0,
            now=touched_ts + 61.0,
        )
        assert not bundle_path.exists()
        assert gc_after["deleted_items"] == 1

        # A bundle already consumed by a completed job (no newer HEAD) is still immediately GC-eligible.
        client.upload_bundle(payload, sha256=sha)
        srv.store.register_node("n1", NodeCapabilities(cpu_cores=2))
        j = client.submit_job(
            JobSpec.from_profile(Profile.CPU, ["true"], sync_mode="bundle", bundle_id=sha)
        )
        c = client.claim_job("n1")
        assert c.job is not None and c.job.job_id == j.job_id
        client.complete_job(j.job_id, "n1", c.job.fencing_token, state=JobState.SUCCEEDED, exit_code=0)
        gc_consumed = srv.store.gc_completed_artifacts(
            tmp_path / "coord",
            max_total_mib=0.0,
            retention_days=14.0,
        )
        assert not bundle_path.exists()
        assert gc_consumed["deleted_items"] >= 1

        # Equal-tick touch_bundle after a completed job still grants 60s grace via _bundle_touch_gen.
        eq_ts = 500.0
        bundle_path.write_bytes(payload)
        srv.store.record_bundle(sha, sha, len(payload), now=eq_ts)
        j_eq = srv.store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["true"], sync_mode="bundle", bundle_id=sha),
            now=eq_ts,
        )
        c_eq = srv.store.claim_next_job("n1", now=eq_ts)
        assert c_eq.job is not None and c_eq.job.job_id == j_eq.job_id
        srv.store.complete_job(j_eq.job_id, "n1", c_eq.job.fencing_token, state=JobState.SUCCEEDED, now=eq_ts)
        assert srv.store.touch_bundle(sha, now=eq_ts) is True
        gc_eq = srv.store.gc_completed_artifacts(
            tmp_path / "coord", max_total_mib=0.0, retention_days=14.0, now=eq_ts + 30.0
        )
        assert bundle_path.is_file()
        assert gc_eq["deleted_items"] == 0

        # If the bundles row vanishes before _delete_candidate (concurrent GC + fresh re-upload),
        # GC must NOT unlink the file on disk.
        orig_active = srv.store._is_bundle_active_locked
        injected = False

        def _vanish_row(tx: Any, bid: str) -> bool:
            nonlocal injected
            if not injected and bid == sha:
                injected = True
                tx.execute("DELETE FROM bundles WHERE bundle_id = ?", (sha,))
                bundle_path.write_bytes(b"fresh-reupload-awaiting-record")
            return orig_active(tx, bid)

        with monkeypatch.context() as mp:
            mp.setattr(srv.store, "_is_bundle_active_locked", _vanish_row)
            gc_race = srv.store.gc_completed_artifacts(
                tmp_path / "coord", max_total_mib=0.0, retention_days=14.0, now=eq_ts + 120.0
            )
        assert injected is True
        assert gc_race["deleted_items"] == 0
        assert bundle_path.read_bytes() == b"fresh-reupload-awaiting-record"
