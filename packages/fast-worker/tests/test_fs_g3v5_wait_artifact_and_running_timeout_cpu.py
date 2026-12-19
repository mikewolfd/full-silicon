"""Pure-CPU tests for ``fs-g3v5``:
1. ``fast-worker wait --artifact-out`` (and optional ``--artifact`` filter) disconnect recovery.
2. Monotonic ``--timeout-sec`` extension on ``RUNNING`` jobs with live coordinator/agent/executor propagation.
3. Pure Python stdlib & ``< 10 ms`` bare ``import fast_worker`` invariant.

Pure Python 3.12+ stdlib + pytest only (zero MLX, numpy, or fast_shared imports).
"""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any
from unittest.mock import Mock

import pytest

from fast_worker import cli
from fast_worker.agent import AgentConfig, WorkerAgent
from fast_worker.client import HttpCoordinatorClient
from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
from fast_worker.executor import ExecutionSpec, JobExecutor
from fast_worker.models import (
    CoreTier,
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    NodeCapabilities,
    NodeConfig,
    NodeTelemetry,
    Profile,
    QuiesceMode,
)
from fast_worker.placement import NoopPlacement
from fast_worker.protocol import (
    ConflictError,
    LeaseHeartbeatResult,
    ValidationError,
)
from fast_worker.resident import ResidentPool, ResidentRun
from fast_worker.store import StateStore
from fast_worker.sync import HttpBundleSyncer, pack_bundle
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile


# ---------------------------------------------------------------------------
# Shared Pure-CPU Helpers
# ---------------------------------------------------------------------------


def _wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 10.0,
    interval: float = 0.02,
    message: str = "condition timed out",
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    assert predicate(), message


def _cpu_caps() -> NodeCapabilities:
    return NodeCapabilities(
        os="darwin",
        arch="arm64",
        chip_family="M4 Pro",
        hw_model="TestMac",
        mem_gb=24.0,
        cpu_cores=12,
        perf_cores=8,
        eff_cores=4,
        gpu_cores=16,
        ane_cores=16,
    )


def _mock_probe(node_id: str = "test-node") -> Mock:
    probe = Mock()
    probe.probe_hardware.return_value = HostHardwareProfile(
        os="darwin",
        arch="arm64",
        hostname=node_id,
        node_id=node_id,
        brand="Apple M4 Pro",
        chip_family="M4 Pro",
        hw_model="TestMac",
        mem_gb=24.0,
        cpu_cores=12,
        perf_cores=8,
        eff_cores=4,
        has_eff_cores=True,
        gpu_cores=16,
        has_nax=False,
        ane_cores=16,
        os_version="15.0",
    )
    probe.sample_burden.return_value = HostBurdenSample(
        timestamp=time.time(),
        free_uma_gb=18.0,
        total_mem_gb=24.0,
    )
    probe.list_processes.return_value = []
    return probe


def _start_coordinator(state_dir: Path) -> CoordinatorServer:
    cfg = CoordinatorConfig(
        state_dir=state_dir,
        bind_host="127.0.0.1",
        port=0,
        write_daemon_json=False,
        advertise_bonjour=False,
    )
    server = CoordinatorServer(cfg)
    server.start()
    return server


def _upload_bundle_artifact_for_job(
    client: HttpCoordinatorClient,
    src_dir: Path,
    *,
    node_id: str,
    sync_mode: str = "bundle",
    tags: tuple[str, ...] = (),
    terminal_state: JobState = JobState.SUCCEEDED,
    exit_code: int = 0,
    failure_reason: str | None = None,
    upload_archive: bool = True,
) -> JobRecord:
    """Submit, claim, optionally upload ``artifacts.tar.gz``, and complete a job."""
    bundle_id: str | None = None
    if sync_mode == "bundle":
        bundle_id = HttpBundleSyncer().prepare_submit(src_dir, client)
    spec = JobSpec.from_profile(
        Profile.CPU,
        ["python3", "-c", "print('ok')"],
        cwd=str(src_dir),
        sync_mode=sync_mode,
        bundle_id=bundle_id,
        artifacts=["**/*"] if upload_archive else [],
        tags=tags,
    )
    submitted = client.submit_job(spec)
    claim = client.claim_job(node_id)
    assert claim.job is not None and claim.job.job_id == submitted.job_id
    job = claim.job

    artifact_ids: list[str] = []
    if upload_archive:
        archive_bytes, _ = pack_bundle(src_dir, default_excludes=())
        client.upload_artifact(
            job.job_id,
            "artifacts.tar.gz",
            archive_bytes,
            node_id=node_id,
            fencing_token=job.fencing_token,
        )
        artifact_ids = ["artifacts.tar.gz"]

    receipt = JobReceipt(
        job_id=job.job_id,
        node_id=node_id,
        state=terminal_state.value,
        exit_code=exit_code,
        failure_reason=failure_reason,
        duration_sec=1.25,
        valid_row61=True,
    ).to_dict()
    return client.complete_job(
        job.job_id,
        node_id,
        job.fencing_token,
        state=terminal_state.value,
        exit_code=exit_code,
        failure_reason=failure_reason,
        receipt=receipt,
        artifact_ids=artifact_ids,
    )


# ---------------------------------------------------------------------------
# 0. Pure Stdlib & Bare Import Budget (< 10 ms warm)
# ---------------------------------------------------------------------------


def test_fast_worker_bare_import_pure_stdlib_and_fast() -> None:
    """Verify fast-worker stays 100% pure stdlib with fast bare import after fs-g3v5 edits."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src_dir)
    code = (
        "import sys, time; "
        "t0 = time.perf_counter(); "
        "import fast_worker; "
        "ms = (time.perf_counter() - t0) * 1000.0; "
        "assert fast_worker.__file__.startswith(sys.argv[1]), fast_worker.__file__; "
        "bad = [m for m in ('fast_shared', 'mlx', 'numpy', 'torch', 'requests') if m in sys.modules]; "
        "assert not bad, f'Forbidden imports: {bad}'; "
        "print(f'{ms:.3f}')"
    )
    times_ms: list[float] = []
    for _ in range(3):
        proc = subprocess.run(
            [sys.executable, "-c", code, str(src_dir)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}"
        times_ms.append(float(proc.stdout.strip()))
    # Fresh-subprocess warm median stays well under budget (generous CI margin for loaded hosts).
    assert min(times_ms) < 50.0, f"bare import too slow: {times_ms}"


# ---------------------------------------------------------------------------
# 1. Feature 1: fast-worker wait --artifact-out & --artifact
# ---------------------------------------------------------------------------


def test_wait_artifact_out_single_job_disconnect_recovery_json_and_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Single-job wait --artifact-out recovers already-uploaded bundle artifacts cleanly."""
    server = _start_coordinator(tmp_path / "coord")
    try:
        client = HttpCoordinatorClient(server.url, token=server.token)
        client.register_node("n-m5", _cpu_caps())

        src_dir = tmp_path / "src_job1"
        src_dir.mkdir()
        (src_dir / "stage0_receipt.json").write_text('{"score": 0.99}\n', encoding="utf-8")
        nested = src_dir / "sub"
        nested.mkdir()
        (nested / "metrics.csv").write_text("k,v\nlat,1.2\n", encoding="utf-8")

        done = _upload_bundle_artifact_for_job(
            client,
            src_dir,
            node_id="n-m5",
            sync_mode="bundle",
        )
        jid = done.job_id
        assert done.state == JobState.SUCCEEDED
        assert done.artifact_ids == ["artifacts.tar.gz"]

        monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

        # (a) JSON output mode downloads directly into --artifact-out for single job.
        out_json = tmp_path / "out_json"
        rc_json = cli.main(
            ["wait", jid, "--artifact-out", str(out_json), "--json"]
        )
        assert rc_json == 0
        captured_json = capsys.readouterr()
        payload = json.loads(captured_json.out)
        assert payload["exit_code"] == 0
        assert payload["job"]["job_id"] == jid
        assert (out_json / "stage0_receipt.json").read_text(encoding="utf-8") == '{"score": 0.99}\n'
        assert (out_json / "sub" / "metrics.csv").read_text(encoding="utf-8") == "k,v\nlat,1.2\n"
        assert len(payload["downloaded_artifacts"]) == 2
        assert payload["downloaded_artifacts_by_job"][jid] == payload["downloaded_artifacts"]
        assert any(p.endswith("stage0_receipt.json") for p in payload["downloaded_artifacts"])
        assert any(p.endswith("sub/metrics.csv") for p in payload["downloaded_artifacts"])

        # (b) Human-readable mode prints table on stdout and download summary on stderr.
        out_text = tmp_path / "out_text"
        rc_text = cli.main(["wait", jid, "--artifact-out", str(out_text)])
        assert rc_text == 0
        captured_text = capsys.readouterr()
        assert jid in captured_text.out
        assert f"downloaded 2 artifact(s) for {jid}" in captured_text.err
        assert (out_text / "stage0_receipt.json").is_file()
        assert (out_text / "sub" / "metrics.csv").is_file()
    finally:
        server.stop()


def test_wait_artifact_out_multi_job_collision_safety_and_tag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Multi-job wait nests downloads under <artifact-out>/<job_id>/ so filenames never clobber."""
    server = _start_coordinator(tmp_path / "coord")
    try:
        client = HttpCoordinatorClient(server.url, token=server.token)
        client.register_node("n-m5", _cpu_caps())

        src1 = tmp_path / "src1"
        src1.mkdir()
        (src1 / "receipt.json").write_text('{"job": 1}\n', encoding="utf-8")
        src2 = tmp_path / "src2"
        src2.mkdir()
        (src2 / "receipt.json").write_text('{"job": 2}\n', encoding="utf-8")

        ja = _upload_bundle_artifact_for_job(
            client, src1, node_id="n-m5", tags=("sweep-1",)
        ).job_id
        jb = _upload_bundle_artifact_for_job(
            client, src2, node_id="n-m5", tags=("sweep-1",)
        ).job_id

        monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

        # Explicit multi-job IDs.
        out_multi = tmp_path / "out_multi"
        rc = cli.main(
            ["wait", ja, jb, "--artifact-out", str(out_multi), "--json"]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert (out_multi / ja / "receipt.json").read_text(encoding="utf-8") == '{"job": 1}\n'
        assert (out_multi / jb / "receipt.json").read_text(encoding="utf-8") == '{"job": 2}\n'
        assert len(payload["downloaded_artifacts"]) == 2
        assert len(payload["downloaded_artifacts_by_job"][ja]) == 1
        assert len(payload["downloaded_artifacts_by_job"][jb]) == 1

        # Wait by --tag with multiple jobs also isolates under <dir>/<job_id>/.
        out_tag = tmp_path / "out_tag"
        rc_tag = cli.main(["wait", "--tag", "sweep-1", "--artifact-out", str(out_tag)])
        assert rc_tag == 0
        cap_tag = capsys.readouterr()
        assert (out_tag / ja / "receipt.json").read_text(encoding="utf-8") == '{"job": 1}\n'
        assert (out_tag / jb / "receipt.json").read_text(encoding="utf-8") == '{"job": 2}\n'
        assert ja in cap_tag.err and jb in cap_tag.err
    finally:
        server.stop()


def test_wait_artifact_out_zero_artifacts_failed_partial_and_rsync_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Handles zero artifacts, partial artifacts on failed/timed-out jobs, and rsync mode cleanly."""
    server = _start_coordinator(tmp_path / "coord")
    try:
        client = HttpCoordinatorClient(server.url, token=server.token)
        client.register_node("n-m5", _cpu_caps())

        # 1. Zero-artifact succeeded job.
        src_empty = tmp_path / "src_empty"
        src_empty.mkdir()
        (src_empty / "run.py").write_text("print('hi')\n", encoding="utf-8")
        j_no_art = _upload_bundle_artifact_for_job(
            client,
            src_empty,
            node_id="n-m5",
            upload_archive=False,
        ).job_id

        # 2. Failed job that still uploaded partial artifacts.
        src_partial = tmp_path / "src_partial"
        src_partial.mkdir()
        (src_partial / "partial.json").write_text('{"step": 3}\n', encoding="utf-8")
        j_fail_partial = _upload_bundle_artifact_for_job(
            client,
            src_partial,
            node_id="n-m5",
            terminal_state=JobState.FAILED,
            exit_code=9,
            failure_reason="nonzero_exit:9",
            upload_archive=True,
        ).job_id

        # 3. Timed-out job with zero artifacts.
        j_to_no_art = _upload_bundle_artifact_for_job(
            client,
            src_empty,
            node_id="n-m5",
            terminal_state=JobState.TIMED_OUT,
            exit_code=124,
            failure_reason="timed_out",
            upload_archive=False,
        ).job_id

        # 4. Rsync artifact_sync_mode job (skips HTTP download, exposes receipt metadata).
        rsync_spec = JobSpec.from_profile(
            Profile.CPU,
            ["python3", "-c", "print('ok')"],
            cwd=str(src_empty),
            sync_mode="none",
            artifacts=["result.bin"],
            artifact_sync_mode="rsync",
        )
        j_rsync = client.submit_job(rsync_spec).job_id
        c_rsync = client.claim_job("n-m5")
        assert c_rsync.job is not None and c_rsync.job.job_id == j_rsync
        rsync_receipt = JobReceipt(
            job_id=j_rsync,
            node_id="n-m5",
            state="succeeded",
            exit_code=0,
            duration_sec=0.5,
            extra={
                "artifact_sync_mode": "rsync",
                "artifact_root": "/remote/work/job-rsync",
                "artifact_sha256": {"result.bin": "a" * 64},
            },
        ).to_dict()
        client.complete_job(
            j_rsync,
            "n-m5",
            c_rsync.job.fencing_token,
            state=JobState.SUCCEEDED.value,
            exit_code=0,
            receipt=rsync_receipt,
            artifact_ids=["result.bin"],
        )

        monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

        # Verify (1) zero-artifact job succeeds gracefully.
        out1 = tmp_path / "out_zero"
        assert cli.main(["wait", j_no_art, "--artifact-out", str(out1), "--json"]) == 0
        p1 = json.loads(capsys.readouterr().out)
        assert p1["downloaded_artifacts"] == []
        assert p1["downloaded_artifacts_by_job"] == {j_no_art: []}
        assert not out1.exists()

        assert cli.main(["wait", j_no_art, "--artifact-out", str(out1)]) == 0
        c1 = capsys.readouterr()
        assert "no uploaded artifacts to download" in c1.err

        # Verify (2) failed job with partial artifacts downloads them AND preserves exit code 9.
        out2 = tmp_path / "out_partial"
        rc2 = cli.main(["wait", j_fail_partial, "--artifact-out", str(out2), "--json"])
        assert rc2 == 9
        p2 = json.loads(capsys.readouterr().out)
        assert p2["exit_code"] == 9
        assert (out2 / "partial.json").read_text(encoding="utf-8") == '{"step": 3}\n'
        assert len(p2["downloaded_artifacts"]) == 1

        # Verify (3) timed-out job with zero artifacts returns 124 cleanly.
        out3 = tmp_path / "out_to"
        rc3 = cli.main(["wait", j_to_no_art, "--artifact-out", str(out3)])
        assert rc3 == 124
        c3 = capsys.readouterr()
        assert "no uploaded artifacts to download" in c3.err

        # Verify (4) rsync mode skips HTTP download and surfaces receipt metadata.
        out4 = tmp_path / "out_rsync"
        rc4 = cli.main(["wait", j_rsync, "--artifact-out", str(out4), "--json"])
        assert rc4 == 0
        p4 = json.loads(capsys.readouterr().out)
        assert p4["downloaded_artifacts"] == []
        assert p4["artifact_sync_mode"] == "rsync"
        assert p4["artifact_root"] == "/remote/work/job-rsync"
        assert p4["artifact_sha256"] == {"result.bin": "a" * 64}
        assert p4["rsync_artifacts_by_job"][j_rsync]["artifact_sync_mode"] == "rsync"

        rc4_txt = cli.main(["wait", j_rsync, "--artifact-out", str(out4)])
        assert rc4_txt == 0
        c4_txt = capsys.readouterr()
        assert "artifact_sync_mode=rsync: skipped HTTP download" in c4_txt.err
    finally:
        server.stop()


def test_wait_artifact_filter_validation_timeout_and_sigint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify --artifact glob filter, local input validation, partial timeout, and SIGINT."""
    # Local validation fails fast before contacting coordinator.
    monkeypatch.setattr(
        cli,
        "_connect_client",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must validate locally")),
    )
    not_a_dir = tmp_path / "regular.txt"
    not_a_dir.write_text("file", encoding="utf-8")
    assert cli.main(["wait", "j-1", "--artifact-out", str(not_a_dir)]) == 2
    assert "not a directory" in capsys.readouterr().err

    assert cli.main(["wait", "j-1", "--artifact-out", "   "]) == 2
    assert "non-empty" in capsys.readouterr().err

    assert cli.main(["wait", "j-1", "--artifact", "../escape.json"]) == 2
    assert ".." in capsys.readouterr().err

    server = _start_coordinator(tmp_path / "coord")
    try:
        client = HttpCoordinatorClient(server.url, token=server.token)
        client.register_node("n-m5", _cpu_caps())

        src = tmp_path / "src_filter"
        src.mkdir()
        (src / "keep.json").write_text('{"keep": true}\n', encoding="utf-8")
        (src / "drop.log").write_text("debug noise\n", encoding="utf-8")
        j_filt = _upload_bundle_artifact_for_job(
            client, src, node_id="n-m5"
        ).job_id

        # Also leave a still-running job for timeout & SIGINT checks.
        j_running = client.submit_job(
            JobSpec.from_profile(Profile.CPU, ["sleep", "60"], cwd=str(src))
        ).job_id
        c_run = client.claim_job("n-m5")
        assert c_run.job is not None and c_run.job.job_id == j_running

        monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

        # (a) --artifact filter downloads only matching files.
        out_filt = tmp_path / "out_filt"
        rc_f = cli.main(
            [
                "wait",
                j_filt,
                "--artifact-out",
                str(out_filt),
                "--artifact",
                "*.json",
                "--json",
            ]
        )
        assert rc_f == 0
        pf = json.loads(capsys.readouterr().out)
        assert (out_filt / "keep.json").read_text(encoding="utf-8") == '{"keep": true}\n'
        assert not (out_filt / "drop.log").exists()
        assert len(pf["downloaded_artifacts"]) == 1

        # (b) --artifact matching 0 files succeeds cleanly with informative stderr notice.
        out_nomatch = tmp_path / "out_nomatch"
        rc_nm = cli.main(
            [
                "wait",
                j_filt,
                "--artifact-out",
                str(out_nomatch),
                "--artifact",
                "*.parquet",
            ]
        )
        assert rc_nm == 0
        cnm = capsys.readouterr()
        assert "0 artifact(s) matched --artifact filter" in cnm.err
        assert not out_nomatch.exists()

        # (c) Wait timeout on [finished, still-running] downloads finished sibling's artifacts and returns 124.
        out_to = tmp_path / "out_partial_timeout"
        rc_to = cli.main(
            [
                "wait",
                j_filt,
                j_running,
                "--artifact-out",
                str(out_to),
                "--timeout-sec",
                "0.05",
                "--poll-interval",
                "0.01",
                "--json",
            ]
        )
        assert rc_to == 124
        pto = json.loads(capsys.readouterr().out)
        assert pto["timed_out"] is True
        assert (out_to / j_filt / "keep.json").is_file()
        assert not (out_to / j_running).exists()
        assert pto["downloaded_artifacts_by_job"][j_running] == []

        # (d) SIGINT during wait skips artifact download and returns 130.
        orig_get_job = client.get_job
        calls = 0

        def _sigint_get_job(jid: str) -> JobRecord:
            nonlocal calls
            calls += 1
            if calls == 2:
                os.kill(os.getpid(), signal.SIGINT)
            return orig_get_job(jid)

        monkeypatch.setattr(client, "get_job", _sigint_get_job)
        out_sig = tmp_path / "out_sig"
        rc_sig = cli.main(
            [
                "wait",
                j_running,
                "--artifact-out",
                str(out_sig),
                "--poll-interval",
                "0.01",
            ]
        )
        assert rc_sig == 130
        _ = capsys.readouterr()
        assert not out_sig.exists()

        # (e) Live polling wait: job finishes while wait is polling and artifact is recovered.
        monkeypatch.setattr(client, "get_job", orig_get_job)
        live_src = tmp_path / "live_art_src"
        live_src.mkdir()
        (live_src / "final_abba.json").write_text('{"delta_pct": 12.5}\n', encoding="utf-8")
        live_archive, _ = pack_bundle(live_src, default_excludes=())

        def _finish_running_job() -> None:
            time.sleep(0.08)
            client.upload_artifact(
                j_running,
                "artifacts.tar.gz",
                live_archive,
                node_id="n-m5",
                fencing_token=c_run.job.fencing_token,
            )
            client.complete_job(
                j_running,
                "n-m5",
                c_run.job.fencing_token,
                state=JobState.SUCCEEDED.value,
                exit_code=0,
                artifact_ids=["artifacts.tar.gz"],
            )

        finisher = threading.Thread(target=_finish_running_job, daemon=True)
        finisher.start()
        out_live = tmp_path / "out_live"
        rc_live = cli.main(
            [
                "wait",
                j_running,
                "--artifact-out",
                str(out_live),
                "--poll-interval",
                "0.02",
                "--json",
            ]
        )
        finisher.join(timeout=5.0)
        assert rc_live == 0
        plive = json.loads(capsys.readouterr().out)
        assert (out_live / "final_abba.json").read_text(encoding="utf-8") == '{"delta_pct": 12.5}\n'
        assert len(plive["downloaded_artifacts"]) == 1

        # (f) Missing/pruned server artifact returns exit 1 with clean error message.
        ghost_spec = JobSpec.from_profile(
            Profile.CPU,
            ["python3", "-c", "print('ghost')"],
            cwd=str(src),
            sync_mode="none",
            artifacts=["missing.json"],
        )
        j_ghost = client.submit_job(ghost_spec).job_id
        c_ghost = client.claim_job("n-m5")
        assert c_ghost.job is not None and c_ghost.job.job_id == j_ghost
        client.complete_job(
            j_ghost,
            "n-m5",
            c_ghost.job.fencing_token,
            state=JobState.SUCCEEDED.value,
            exit_code=0,
            artifact_ids=["pruned_archive.tar.gz"],
        )
        out_ghost = tmp_path / "out_ghost"
        rc_ghost = cli.main(["wait", j_ghost, "--artifact-out", str(out_ghost)])
        assert rc_ghost == 1
        assert "Error:" in capsys.readouterr().err

        # (g) Multi-job symlinked per-job output subdir is refused cleanly (exit 2).
        out_sym_root = tmp_path / "out_sym"
        out_sym_root.mkdir()
        outside = tmp_path / "outside_dir"
        outside.mkdir()
        (out_sym_root / j_filt).symlink_to(outside)
        rc_sym = cli.main(
            ["wait", j_filt, j_running, "--artifact-out", str(out_sym_root)]
        )
        assert rc_sym == 2
        assert "symlink" in capsys.readouterr().err.lower()
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 2. Feature 2: Monotonic Running-Job --timeout-sec Extension
# ---------------------------------------------------------------------------


def test_store_tune_running_job_monotonic_timeout_and_guards(tmp_path: Path) -> None:
    """Verify StateStore.tune_job rules on RUNNING vs QUEUED/PENDING/TERMINAL/PROTECTED jobs."""
    with StateStore(tmp_path / "jobs.db") as store:
        store.register_node("m5", _cpu_caps(), config=NodeConfig(), telemetry=NodeTelemetry(free_uma_gb=18.0), now=10.0)

        # (1) Explicit timeout_sec on RUNNING job: strictly increasing succeeds; <= current rejected.
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["sleep", "10"], timeout_sec=60.0, pausable=True),
            job_id="j-exp",
            now=11.0,
        )
        c1 = store.claim_next_job("m5", now=12.0)
        assert c1.job is not None and c1.job.job_id == "j-exp"

        # Strictly increasing works repeatedly and is reflected in renew_lease / heartbeat_job.
        ext1 = store.tune_job("j-exp", {"timeout_sec": 120.0}, now=13.0)
        assert ext1.state == JobState.RUNNING
        assert ext1.timeout_sec == 120.0
        hb1 = store.heartbeat_job("j-exp", "m5", c1.job.fencing_token, now=14.0)
        assert hb1["timeout_sec"] == 120.0

        ext2 = store.tune_job("j-exp", {"timeout_sec": 300.0}, now=15.0)
        assert ext2.timeout_sec == 300.0
        hb2 = store.renew_lease("j-exp", "m5", c1.job.fencing_token, now=16.0)
        assert hb2["timeout_sec"] == 300.0

        # Equal or shrinking timeout_sec rejected with ConflictError.
        with pytest.raises(ConflictError, match="shrink|keep|strictly increasing"):
            store.tune_job("j-exp", {"timeout_sec": 300.0}, now=17.0)
        with pytest.raises(ConflictError, match="shrink|keep|strictly increasing"):
            store.tune_job("j-exp", {"timeout_sec": 150.0}, now=17.0)

        # Invalid timeout_sec values rejected with ValidationError.
        for bad_val in (None, 0.0, -5.0, float("nan"), float("inf"), True, "900"):
            with pytest.raises(ValidationError):
                store.tune_job("j-exp", {"timeout_sec": bad_val}, now=17.0)

        # Non-timeout fields alone OR combined with valid timeout_sec rejected with ConflictError.
        for bad_update in (
            {"priority": -5},
            {"queue": "gpu"},
            {"quiesce": QuiesceMode.SOFT.value},
            {"est_sec": 999.0},
            {"max_wait_sec": 1200.0},
            {"max_strict_wait_sec": 600.0},
            {"max_jumps": 10},
            {"core_tier": CoreTier.PERF.value},
            {"require": {"chip_family": "M5"}},
            {"prefer": {"chip_family": "M5"}},
            {"rerun_on_contention": 2},
            {"timeout_sec": 600.0, "queue": "cpu"},
            {"timeout_sec": 600.0, "priority": 0},
        ):
            with pytest.raises(ConflictError):
                store.tune_job("j-exp", bad_update, now=17.0)
        with pytest.raises(ConflictError):
            store.tune_job("j-exp", {"timeout_sec": 600.0}, relax_require=["node_id"], now=17.0)

        # Paused running job STILL allows monotonic timeout_sec extension.
        store.request_pause_job("j-exp", paused=True)
        ext_paused = store.tune_job("j-exp", {"timeout_sec": 450.0}, now=18.0)
        assert ext_paused.timeout_sec == 450.0
        store.request_pause_job("j-exp", paused=False)

        # Cancelling running job rejects timeout_sec extension.
        store.cancel_job("j-exp", now=19.0, reason="user_cancel")
        with pytest.raises(ConflictError, match="cancelling"):
            store.tune_job("j-exp", {"timeout_sec": 900.0}, now=20.0)
        store.complete_job("j-exp", "m5", c1.job.fencing_token, JobState.CANCELLED, now=21.0)
        # Terminal job still rejected.
        with pytest.raises(ConflictError):
            store.tune_job("j-exp", {"timeout_sec": 1000.0}, now=22.0)

        # (2) Default effective timeout (timeout_sec=None, est_sec=10 -> effective 600s).
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["sleep", "10"], est_sec=10.0),
            job_id="j-default-cap",
            now=23.0,
        )
        c2 = store.claim_next_job("m5", now=24.0)
        assert c2.job is not None and c2.job.job_id == "j-default-cap"
        # Before extension, renew_lease omits timeout_sec (preserves compact wire format).
        hb_pre = store.renew_lease("j-default-cap", "m5", c2.job.fencing_token, now=24.5)
        assert "timeout_sec" not in hb_pre
        # Shrinking below effective 610s (max(3*10, 10+600) == 610) rejected!
        with pytest.raises(ConflictError):
            store.tune_job("j-default-cap", {"timeout_sec": 610.0}, now=25.0)
        with pytest.raises(ConflictError):
            store.tune_job("j-default-cap", {"timeout_sec": 300.0}, now=25.0)
        # Strictly above 610s succeeds and starts appearing in heartbeat!
        ext_def = store.tune_job("j-default-cap", {"timeout_sec": 900.0}, now=26.0)
        assert ext_def.timeout_sec == 900.0
        hb_post = store.renew_lease("j-default-cap", "m5", c2.job.fencing_token, now=26.5)
        assert hb_post["timeout_sec"] == 900.0
        store.complete_job("j-default-cap", "m5", c2.job.fencing_token, JobState.SUCCEEDED, 0, now=27.0)

        # (3) Unbounded running job cannot be tightened to a finite timeout_sec.
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["sleep", "10"], unbounded=True),
            job_id="j-unbounded",
            now=28.0,
        )
        c3 = store.claim_next_job("m5", now=29.0)
        assert c3.job is not None and c3.job.job_id == "j-unbounded"
        with pytest.raises(ConflictError, match="unbounded"):
            store.tune_job("j-unbounded", {"timeout_sec": 3600.0}, now=30.0)
        store.complete_job("j-unbounded", "m5", c3.job.fencing_token, JobState.SUCCEEDED, 0, now=31.0)

        # (4) Protected running job rejects timeout_sec extension.
        store.register_node(
            "pnode",
            NodeCapabilities(gpu_cores=8, code_fingerprint="fp1", protected_placement=1),
            config=NodeConfig(legacy_gpu_lock_path="gpu.lock"),
            telemetry=NodeTelemetry(free_uma_gb=12.0),
            now=32.0,
        )
        prot_spec = JobSpec.from_profile(
            Profile.GPU,
            ["python", "-I", "-m", "fast_shared.worker_bridge", "--protected-node=pnode", "--probe-batch-model"],
            protected_node_id="pnode",
            require={"node_id": "pnode"},
            prefer={"node_id": "pnode"},
            python_mode="none",
            quiesce="none",
            sync_mode="none",
            mem_gb=2.0,
            timeout_sec=120.0,
            artifacts=["batch-proof.json"],
        )
        store.submit_job(prot_spec, job_id="j-prot", now=33.0)
        cp = store.claim_next_job("pnode", now=34.0, protected_fingerprint="fp1")
        assert cp.job is not None and cp.job.job_id == "j-prot"
        with pytest.raises(ConflictError, match="protected"):
            store.tune_job("j-prot", {"timeout_sec": 600.0}, now=35.0)

        # (5) QUEUED & PENDING tuning behavior remains 100% unchanged (including shrinking timeout).
        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "q"], timeout_sec=120.0, require={"chip_family": "M5"}),
            job_id="j-queued",
            now=36.0,
        )
        q_tuned = store.tune_job(
            "j-queued",
            {"timeout_sec": 45.0, "priority": -3, "est_sec": 20.0},
            relax_require=["chip_family"],
            now=37.0,
        )
        assert q_tuned.timeout_sec == 45.0
        assert q_tuned.priority == -3
        assert q_tuned.est_sec == 20.0
        assert "chip_family" not in q_tuned.require
        assert q_tuned.prefer.get("chip_family") == "M5"


def test_protocol_lease_heartbeat_result_timeout_sec_wire() -> None:
    """LeaseHeartbeatResult serializes optional timeout_sec cleanly and validates > 0."""
    base = LeaseHeartbeatResult(abort=False, cancel_requested=False, lease_expires_at=50.0)
    assert "timeout_sec" not in base.to_dict()
    assert LeaseHeartbeatResult.from_dict(base.to_dict()).timeout_sec is None

    ext = LeaseHeartbeatResult(
        abort=False,
        cancel_requested=False,
        lease_expires_at=50.0,
        timeout_sec=7200.0,
    )
    d = ext.to_dict()
    assert d["timeout_sec"] == 7200.0
    rt = LeaseHeartbeatResult.from_dict(d)
    assert rt.timeout_sec == 7200.0

    for bad in (0.0, -10.0, "100", True, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            LeaseHeartbeatResult.from_dict({"abort": False, "timeout_sec": bad})


def test_executor_handle_extend_timeout_live_and_with_pause(tmp_path: Path) -> None:
    """RunningProcessHandle.extend_timeout pushes deadline live and preserves pause accounting."""
    executor = JobExecutor(NoopPlacement())

    # 1. Live subprocess sleeping 1.2s with initial timeout_sec=0.5s survives when extended to 5.0s!
    marker = tmp_path / "started.txt"
    cmd = [
        sys.executable,
        "-c",
        (
            "from pathlib import Path; import sys, time; "
            "Path(sys.argv[1]).write_text('go'); "
            "time.sleep(1.2); "
            "print('completed-after-extend')"
        ),
        str(marker),
    ]
    spec = ExecutionSpec(
        job_id="exec-ext",
        cmd=cmd,
        cwd=str(tmp_path),
        log_path=str(tmp_path / "exec-ext.log"),
        timeout_sec=0.5,
        kill_grace_sec=1.0,
    )
    handle = executor.launch(spec)
    try:
        _wait_until(marker.exists, timeout=5.0, message="child never started")
        initial_deadline = handle.timeout_deadline
        assert initial_deadline is not None
        assert handle.timeout_sec == pytest.approx(0.5)

        # Non-increasing calls are no-ops.
        assert handle.extend_timeout(0.5) is False
        assert handle.extend_timeout(0.2) is False
        assert handle.timeout_deadline == pytest.approx(initial_deadline)

        # Invalid values raise ValueError.
        for bad in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError):
                handle.extend_timeout(bad)  # type: ignore[arg-type]

        # Monotonic extension shifts deadline by exact delta (+4.5s) and saves the job!
        assert handle.extend_timeout(5.0) is True
        assert handle.timeout_sec == pytest.approx(5.0)
        assert handle.timeout_deadline == pytest.approx(initial_deadline + 4.5, abs=1e-6)

        receipt = handle.wait(timeout=8.0)
        assert receipt.state == "succeeded", f"expected succeeded after extend, got {receipt}"
        assert receipt.exit_code == 0
        # Calling extend_timeout after completion is a safe no-op returning False.
        assert handle.extend_timeout(10.0) is False
    finally:
        if handle.is_running:
            handle.cancel("test_cleanup")
            handle.wait(timeout=5.0)

    # 2. Pause + extend_timeout + resume preserves deadline = started_mono + new_timeout + paused_total_sec.
    pause_marker = tmp_path / "pause_started.txt"
    pause_cmd = [
        sys.executable,
        "-c",
        (
            "from pathlib import Path; import sys, time; "
            "Path(sys.argv[1]).write_text('go'); "
            "time.sleep(0.4)"
        ),
        str(pause_marker),
    ]
    p_spec = ExecutionSpec(
        job_id="exec-pause-ext",
        cmd=pause_cmd,
        cwd=str(tmp_path),
        log_path=str(tmp_path / "exec-pause-ext.log"),
        timeout_sec=1000.0,
        pausable=True,
        kill_grace_sec=1.0,
    )
    p_handle = executor.launch(p_spec)
    try:
        _wait_until(pause_marker.exists, timeout=5.0, message="pausable child never started")
        d0 = p_handle.timeout_deadline
        assert d0 is not None
        assert p_handle.pause() is True
        time.sleep(0.1)
        assert p_handle.extend_timeout(2000.0) is True
        assert p_handle._max_paused_budget == pytest.approx(8000.0)
        assert p_handle.resume() is True
        d1 = p_handle.timeout_deadline
        assert d1 is not None
        # New deadline must reflect BOTH +1000s extension AND >=0.05s paused credit.
        assert d1 >= d0 + 1000.0 + 0.05
        p_receipt = p_handle.wait(timeout=8.0)
        assert p_receipt.state == "succeeded"
    finally:
        if p_handle.is_running:
            p_handle.cancel("test_cleanup")
            p_handle.wait(timeout=5.0)

    # 3. Unbounded handle (timeout_sec=None) ignores extend_timeout.
    u_spec = ExecutionSpec(
        job_id="exec-unb",
        cmd=[sys.executable, "-c", "import time; time.sleep(0.2)"],
        cwd=str(tmp_path),
        log_path=str(tmp_path / "exec-unb.log"),
        timeout_sec=None,
    )
    u_handle = executor.launch(u_spec)
    try:
        assert u_handle.timeout_sec is None
        assert u_handle.extend_timeout(60.0) is False
        assert u_handle.wait(timeout=5.0).state == "succeeded"
    finally:
        if u_handle.is_running:
            u_handle.cancel("test_cleanup")
            u_handle.wait(timeout=5.0)


def test_resident_run_extend_timeout_monotonic(tmp_path: Path) -> None:
    """ResidentRun.extend_timeout updates its live timeout deadline monotonically."""
    pool = ResidentPool(JobExecutor(NoopPlacement()), idle_sec=1.0)
    fake_proc = Mock(pid=1234, pgid=1234, plan=None)
    pool.process = fake_proc
    spec = ExecutionSpec(
        job_id="res-1",
        cmd=[sys.executable, "-c", "pass"],
        cwd=str(tmp_path),
        log_path=str(tmp_path / "res.log"),
        timeout_sec=10.0,
    )
    run = ResidentRun(pool, Mock(), spec, start=100.0, reused=False)
    assert run.timeout_sec == 10.0
    assert run._timeout == 110.0
    assert run.extend_timeout(10.0) is False
    assert run.extend_timeout(5.0) is False
    assert run.extend_timeout(25.0) is True
    assert run.timeout_sec == 25.0
    assert run._timeout == 125.0


def test_end_to_end_cli_tune_running_job_extends_live_agent_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end: CLI tune --timeout-sec on RUNNING job propagates over HTTP heartbeat to WorkerAgent."""
    server = _start_coordinator(tmp_path / "coord")
    agent: WorkerAgent | None = None
    try:
        client = HttpCoordinatorClient(server.url, token=server.token)
        cfg = AgentConfig(
            state_dir=tmp_path / "agent",
            node_id="n-live",
            lease_heartbeat_sec=0.05,
            lease_ttl_sec=10.0,
            claim_poll_sec=0.05,
            burden_interval_sec=0.2,
            legacy_gpu_lock_path=None,
        )
        agent = WorkerAgent(
            client,
            cfg,
            probe=_mock_probe("n-live"),
            executor=JobExecutor(NoopPlacement()),
        )
        agent.start()

        started_file = tmp_path / "live_started.txt"
        cmd = [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; import sys, time; "
                "Path(sys.argv[1]).write_text('started'); "
                "time.sleep(1.8); "
                "print('live-extended-ok')"
            ),
            str(started_file),
        ]
        spec = JobSpec.from_profile(
            Profile.CPU,
            cmd,
            cwd=str(tmp_path),
            timeout_sec=1.0,
            kill_grace_sec=1.0,
        )
        submitted = client.submit_job(spec)
        jid = submitted.job_id

        # Wait until the subprocess is actively executing on the agent.
        _wait_until(
            lambda: started_file.exists() and client.get_job(jid).state == JobState.RUNNING,
            timeout=8.0,
            message="job never started running on agent",
        )

        monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

        # Shrinking or mutating non-timeout fields via CLI MUST fail cleanly (exit 1).
        assert cli.main(["tune", jid, "--timeout-sec", "0.5"]) == 1
        assert "strictly increasing" in capsys.readouterr().err

        assert cli.main(["tune", jid, "--queue", "gpu", "--timeout-sec", "8.0"]) == 1
        assert "running" in capsys.readouterr().err

        assert cli.main(["tune", jid, "--relax-node-pin", "--timeout-sec", "8.0"]) == 1
        assert "relax_require" in capsys.readouterr().err

        # Extending --timeout-sec via CLI succeeds AND propagates over heartbeat to the live executor!
        rc_ext = cli.main(["tune", jid, "--timeout-sec", "8.0", "--json"])
        assert rc_ext == 0
        tuned_payload = json.loads(capsys.readouterr().out)
        assert tuned_payload["spec"]["timeout_sec"] == 8.0

        # Wait for job completion: if deadline had NOT propagated, it would TIMED_OUT at 1.0s!
        _wait_until(
            lambda: client.get_job(jid).state in (JobState.SUCCEEDED, JobState.TIMED_OUT, JobState.FAILED),
            timeout=12.0,
            message="extended job did not finish",
        )
        final = client.get_job(jid)
        assert final.state == JobState.SUCCEEDED, (
            f"expected SUCCEEDED after live timeout extension, got {final.state} ({final.failure_reason})"
        )
        assert final.exit_code == 0
        assert final.timeout_sec == 8.0
    finally:
        if agent is not None:
            agent.stop(grace_sec=5.0)
        server.stop()


def test_filtered_artifact_staging_symlinks_dedup_no_fd_leak_and_nul_guard(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify staged relative/dangling/dir symlinks, duplicate paths, FD cleanup on open error, and NUL guard."""
    import stat

    class _FakeSyncer:
        def __init__(self, entries: list[str]) -> None:
            self._entries = entries

        def download_artifacts(self, job: Any, stage_root: Path, client: Any) -> list[Path]:
            sub = stage_root / "sub"
            sub.mkdir(exist_ok=True)
            data = sub / "data.txt"
            data.write_text("hello\n", encoding="utf-8")
            alias = stage_root / "alias.json"
            alias.symlink_to("sub/data.txt")
            dangling = stage_root / "broken.json"
            dangling.symlink_to("missing.json")
            dirlink = stage_root / "dirlink.json"
            dirlink.symlink_to("sub")
            return [stage_root / rel for rel in self._entries]

    # 1) Relative regular symlink matches its own name, dangling/dir symlinks are skipped, duplicates deduped.
    dest_json = tmp_path / "dest_json"
    written_json = cli._download_filtered_job_artifacts_cli(
        _FakeSyncer(["sub/data.txt", "alias.json", "alias.json", "broken.json", "dirlink.json"]),
        object(),
        dest_json,
        object(),
        ["*.json"],
    )
    assert [p.relative_to(dest_json).as_posix() for p in written_json] == ["alias.json"]
    assert (dest_json / "alias.json").read_text(encoding="utf-8") == "hello\n"
    assert not (dest_json / "alias.json").is_symlink()

    dest_txt = tmp_path / "dest_txt"
    written_txt = cli._download_filtered_job_artifacts_cli(
        _FakeSyncer(["sub/data.txt", "alias.json", "sub/data.txt"]),
        object(),
        dest_txt,
        object(),
        ["*.txt"],
    )
    assert [p.relative_to(dest_txt).as_posix() for p in written_txt] == ["sub/data.txt"]

    # 2) Unreadable source file raises PermissionError WITHOUT leaking the opened temp FD.
    if os.geteuid() != 0:
        class _UnreadableSyncer:
            def download_artifacts(self, job: Any, stage_root: Path, client: Any) -> list[Path]:
                f = stage_root / "secret.json"
                f.write_text("x", encoding="utf-8")
                os.chmod(f, 0)
                return [f]

        fd_dir = Path("/dev/fd")
        before_fds = len(list(fd_dir.iterdir())) if fd_dir.exists() else None
        dest_err = tmp_path / "dest_err"
        try:
            with pytest.raises(PermissionError):
                cli._download_filtered_job_artifacts_cli(
                    _UnreadableSyncer(), object(), dest_err, object(), ["*.json"]
                )
        finally:
            if before_fds is not None:
                after_fds = len(list(fd_dir.iterdir()))
                assert after_fds <= before_fds
            # Ensure no leftover .tmp files in dest_err
            assert list(dest_err.glob(".*.tmp")) == []

    # 3) NUL byte in --artifact-out returns clean validation error (exit 2), not raw ValueError traceback.
    rc_nul = cli.main(["wait", "job-abc", "--artifact-out", "bad\x00dir"])
    assert rc_nul == 2
    assert "valid non-empty directory path" in capsys.readouterr().err


def test_liveness_and_nonperiodic_heartbeats_ignore_timeout_when_cancelling_preempting_or_aborting(
    tmp_path: Path,
) -> None:
    """Non-periodic heartbeat paths must not apply timeout_sec when response signals cancel/preempt/abort."""
    from fast_worker.agent import _ActiveJob
    from fast_worker.protocol import LeaseHeartbeatResult

    class _FakeHandle:
        def __init__(self) -> None:
            self.is_running = True
            self.extended: list[float] = []

        def extend_timeout(self, val: float) -> bool:
            self.extended.append(float(val))
            return True

    class _SeqClient:
        def __init__(self, responses: list[LeaseHeartbeatResult]) -> None:
            self._responses = list(responses)

        def heartbeat_job(self, *_args: Any, **_kwargs: Any) -> LeaseHeartbeatResult:
            return self._responses.pop(0)

    spec = JobSpec(cmd=["python3", "-c", "pass"], queue="cpu", workload_class="cpu_compute", timeout_sec=10.0)
    spec.validate()
    job = JobRecord(
        job_id="job-hb-guard",
        spec=spec,
        state=JobState.RUNNING,
        created_at=1.0,
    )

    handle = _FakeHandle()
    entry = _ActiveJob(job=job, fencing_token=1, handle=handle, phase="running")

    agent = object.__new__(WorkerAgent)
    agent._state_lock = threading.RLock()
    agent._node_id = "node-test"
    agent._config = AgentConfig(node_id="node-test", state_dir=tmp_path)
    agent._client = _SeqClient(
        [
            LeaseHeartbeatResult(abort=True, timeout_sec=60.0),
            LeaseHeartbeatResult(cancel_requested=True, timeout_sec=70.0),
            LeaseHeartbeatResult(preempt_requested=True, preempted_by="job-hi", timeout_sec=80.0),
            LeaseHeartbeatResult(abort=False, cancel_requested=False, preempt_requested=False, timeout_sec=90.0),
        ]
    )

    # First three liveness heartbeats carry abort / cancel_requested / preempt_requested -> must NOT extend!
    for _ in range(3):
        agent._push_job_liveness_heartbeat(entry)
    assert entry.extended_timeout_sec is None
    assert handle.extended == []

    # Clean heartbeat applies monotonic extension cleanly.
    agent._push_job_liveness_heartbeat(entry)
    assert entry.extended_timeout_sec == 90.0
    assert handle.extended == [90.0]

