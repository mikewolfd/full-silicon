"""Preload diagnostics without a checkpoint, an engine or MLX."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.bench_lib import qwen4_admission as admit


ROOT = Path(__file__).resolve().parents[1]


def test_minimal_child_checks_flags_without_checkpoint(tmp_path):
    launcher = ROOT / "scripts/qwen4_diagnose.py"
    records = []
    for suppress in (False, True):
        output = tmp_path / f"{suppress}.json"
        env = os.environ.copy()
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        if suppress:
            env["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run([sys.executable, "-B", launcher, "--probe", "process", "--out", output],
                       check=True, env=env, timeout=40)
        raw = output.read_text()
        assert str(Path.home()) not in raw and str(ROOT) not in raw and os.uname().nodename not in raw
        report = json.loads(raw)
        process = report["process"]
        assert report["parent_dont_write_bytecode"] is True
        assert process["dont_write_bytecode"] is process["env_suppressed"] is suppress
        assert process["pid"] != os.getpid()
        assert process["pyc_after"] >= process["pyc_before"]
        if suppress:
            assert process["pyc_after"] == process["pyc_before"]
        if sys.platform == "darwin":
            assert 0 <= process["io_early"]["written_bytes"] <= process["io_imported"]["written_bytes"]
        records.append(process)
    assert records[0]["source_sha256"] == records[1]["source_sha256"]


def test_launch_requires_frozen_admission_before_importing_runtime(tmp_path):
    result = subprocess.run([sys.executable, ROOT / "scripts/qwen4_diagnose.py", "unused",
                             "--probe", "startup", "--out", tmp_path / "out"],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 2 and "startup requires" in result.stderr


def observation(job, *, suppressed=True, control=True, free=10):
    host = dict(capacity_bytes=1000000, chip="M5", python_ver="3.13", macos_ver="27", mlx_ver="0.32")
    io = dict(read_bytes=4, written_bytes=0)
    writes = dict(io, written_bytes=0 if suppressed else 20)
    process = dict(
        local_sources=True, dont_write_bytecode=suppressed, env_suppressed=suppressed,
        first_attempt=True, fence=1, pid=12, python="3.13", pyc_before=0, pyc_after=0 if suppressed else 2,
        source_sha256="a" * 64, host_sha256="b" * 64, interpreter_sha256="c" * 64,
        worker_job_sha256=admit._hash(job), worker_node_sha256=admit._hash("node"),
        safe_wired_limit_bytes=720000, io_early=io, io_imported=writes,
    )
    counters = dict(used_bytes=0, pageouts=1, swapouts=2)
    phases = ["start", "residency.1"] + (["idle"] * 60 + ["closed"] if control else [])
    events = [dict(phase=phase, counters=counters.copy(), io=writes.copy(),
                   vm={k: free if k == "Pages free" else 2 for k in admit.VM_KEYS}) for phase in phases]
    report = dict(
        probe="control", nocache=False, diagnostic_only=True, deployment_approved=False,
        parent_dont_write_bytecode=True,
        process=process, child_host=host, host=host, reasons=[], events=events,
        watch=dict(status="ok", launched=True, polls=20, scans=22, max_contenders=0),
        lock=dict(finalized=True, swap_delta_mib=0),
        page_bytes=4096, device_guard_lines=[710000, 730000],
        snapshot_fingerprint="d" * 64, checkpoint_config_sha256="e" * 64,
        residency=dict(shards=[dict(file="one.safetensors", size=8192, resident_pages=1)], resident_bytes=4096),
        counters=dict(start=counters, end=counters), wired=dict(samples=45, unavailable=0,
                                                              peak_bytes=20000, limit_bytes=780000),
        peak_bytes=33000, mapped_available=True,
    )
    start = {"A1": 1, "B1": 2, "B2": 3, "A2": 4}.get(job, 5)
    worker = dict(fencing_token=1, job_id=job, node_id="node", state="succeeded", quiesce_mode="strict",
                  started_at=start, finished_at=start+0.9, exit_code=0,
                  workload_class="exclusive_bench", valid_row61=True, evicted_servers=[], attempt=1,
                  quiescence_contenders_start=0, swap_delta_mib=0,
                  extra=dict(quiesce_degraded=False, contenders_seen=[], during_contended_ticks=0,
                             during_total_ticks=10))
    return report, worker


def controls():
    return dict(controls=[observation("B1"), observation("B2", free=12)],
                references=[observation("A1", suppressed=False), observation("A2", suppressed=False, free=12)],
                change=dict(factor="bytecode", before=False, after=True, evidence_sha256="f" * 64,
                            rationale="Reviewed pressure evidence on the same host"))


def prepare(tmp_path, record=None):
    path = tmp_path / "admission.json"
    path.write_text(json.dumps(record if record is not None else admit.freeze_admission(**controls())))
    data, _ = observation("startup", control=False, free=11)
    args = SimpleNamespace(probe="startup", sample_residency=True, nocache=False, admission=path,
                           admission_digest=sha256(path.read_bytes()).hexdigest(),
                           host=data["child_host"], process=data["process"])
    return args, data


def test_matched_child_preserves_admission_receipt(tmp_path):
    args, data = prepare(tmp_path)
    admit.require_admission(args, data)
    assert data["admission_digest"] == args.admission_digest


@pytest.mark.parametrize("issue", [
    "no_material_change", "missing_evidence", "failed_watch", "job", "failed_worker",
    "order", "reused", "wired", "io", "unmatched", "pressure", "sample", "source", "bytecode",
])
def test_control_must_be_matched_complete_and_independent(issue):
    inputs = controls()
    report, worker = inputs["controls"][0]
    if issue == "no_material_change":
        inputs["change"]["before"] = True
    elif issue == "missing_evidence":
        del inputs["change"]["evidence_sha256"]
    elif issue == "failed_watch":
        report["watch"]["status"] = "failed"
    elif issue == "job":
        worker["job_id"] = "unrelated"
    elif issue == "failed_worker":
        worker["extra"]["during_contended_ticks"] += 1
    elif issue == "order":
        worker["started_at"] = 0
    elif issue == "reused":
        inputs["controls"][1] = inputs["controls"][0]
    elif issue == "wired":
        report["wired"]["unavailable"] = 1
    elif issue == "io":
        inputs["references"][0][0]["events"][1]["io"]["written_bytes"] = 0
    elif issue == "unmatched":
        inputs["references"][0] = observation("A1", suppressed=False, free=20)
    elif issue == "pressure":
        report["events"][3]["counters"]["pageouts"] += 1
    elif issue == "sample":
        report["events"].pop()
    elif issue == "source":
        report["process"]["source_sha256"] = "e" * 64
    elif issue == "bytecode":
        report["process"]["pyc_after"] = 1
    with pytest.raises(ValueError):
        admit.freeze_admission(**inputs)


@pytest.mark.parametrize("issue", [
    "digest", "missing", "snapshot", "worker_limit", "host", "residency", "nocache", "source",
    "guard", "sample", "reads", "retry", "unknown_attempt", "unsuppressed", "start", "free", "nonfinite", "writes", "replay",
])
def test_refuse_before_constructor(tmp_path, issue):
    args, data = prepare(tmp_path)
    if issue == "digest":
        args.admission.write_bytes(args.admission.read_bytes() + b" ")
    elif issue == "missing":
        args.admission.unlink()
    elif issue == "snapshot":
        data["snapshot_fingerprint"] = "a" * 64
    elif issue == "worker_limit":
        args.process["safe_wired_limit_bytes"] -= 1
    elif issue == "host":
        args.host["capacity_bytes"] += 1
    elif issue == "residency":
        data["residency"]["shards"][0]["resident_pages"] = 0
        data["residency"]["resident_bytes"] = 0
    elif issue == "nocache":
        args.nocache = True
    elif issue == "source":
        del args.process["source_sha256"]
    elif issue == "guard":
        data["device_guard_lines"][1] += 1
    elif issue == "sample":
        args.sample_residency = False
    elif issue == "reads":
        data["events"][-1]["io"]["read_bytes"] += 1 << 30
    elif issue == "unknown_attempt":
        args.process.update(first_attempt=None, fence=0)
    elif issue == "retry":
        args.process["first_attempt"] = False
    elif issue == "unsuppressed":
        args.process["dont_write_bytecode"] = False
    elif issue == "start":
        data["events"][0]["vm"]["Pages speculative"] = 0
    elif issue == "free":
        data["events"][-1]["vm"]["Pages free"] = 9
    elif issue == "nonfinite":
        data["events"][-1]["vm"]["Pages free"] = float("nan")
    elif issue == "writes":
        data["events"][-1]["io"]["written_bytes"] += 1
    elif issue == "replay":
        args.process["worker_job_sha256"] = admit._hash("B1")
    with pytest.raises(ValueError):
        admit.require_admission(args, data)
    assert "admission_digest" not in data


@pytest.mark.parametrize("issue", ["unbounded", "missing", "unchanged"])
def test_replaying_a_rehashed_record_still_requires_bounds_and_change(tmp_path, issue):
    record = admit.freeze_admission(**controls())
    if issue == "unbounded":
        record["ranges"]["Pages free"] = [0, 10**10]
    elif issue == "missing":
        del record["pairs"]
    elif issue == "unchanged":
        record["change"]["after"] = False
    args, data = prepare(tmp_path, record)
    with pytest.raises(ValueError):
        admit.require_admission(args, data)


def test_matching_early_free_pages_cannot_hide_later_drop():
    inputs = controls()
    inputs["controls"][0][0]["events"][1]["vm"]["Pages free"] = 1
    with pytest.raises(ValueError, match="admission_unmatched_endpoint"):
        admit.freeze_admission(**inputs)


def test_child_entry_cannot_skip_parent_watch(tmp_path):
    result = subprocess.run([sys.executable, ROOT / "scripts/qwen4_diagnose.py", "unused",
                             "--probe", "startup", "--out", tmp_path / "out", "--sample-residency",
                             "--admission", "unused", "--admission-digest", "a" * 64,
                             "--worker-out-file", tmp_path / "child"], capture_output=True, text=True, timeout=10)
    assert result.returncode == 2 and "live parent supervisor" in result.stderr
    assert not (tmp_path / "child").exists()


def test_legacy_control_needs_complete_receipt():
    inputs = controls()
    report, receipt = inputs["references"][0]
    report["process"].update(first_attempt=None, fence=0)
    assert admit.freeze_admission(**inputs)
    receipt["attempt"] = 2
    with pytest.raises(ValueError, match="admission_worker"):
        admit.freeze_admission(**inputs)


def test_unrelated_early_writes_are_not_an_import_benefit():
    inputs = controls()
    inputs["references"][0][0]["process"]["io_early"] = dict(read_bytes=4, written_bytes=20)
    with pytest.raises(ValueError, match="admission_no_write_reduction"):
        admit.freeze_admission(**inputs)


def test_interruption_refused_before_consulting_missing_payload():
    inputs = controls()
    report, _ = inputs["controls"][0]
    for key in ("process", "events", "child_host", "mapped_available"):
        del report[key]
    report.update(reasons=["live_contention", "interrupted"],
                  watch={"status": "refused", "partial": [{"phase": "sampled"}]})
    with pytest.raises(ValueError, match="admission_invalid_control"):
        admit.freeze_admission(**inputs)


@pytest.mark.parametrize("release", [None, "external_flock_busy", "preempted_by:operator"])
def test_process_probe_reads_current_worker_claim_before_startup(tmp_path, release):
    """Exercise the published worker and real diagnostic child without a checkpoint."""
    from fast_worker.agent import _ActiveJob
    from fast_worker.client import HttpCoordinatorClient
    from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
    from fast_worker.models import JobSpec, NodeCapabilities, WorkloadClass
    from fast_worker.placement import build_child_env

    output = tmp_path / "process.json"
    launcher = ROOT / "scripts/qwen4_diagnose.py"
    with CoordinatorServer(CoordinatorConfig(state_dir=tmp_path / "state", port=0)) as server:
        server.set_local_node_id("node")
        client = HttpCoordinatorClient(server.url, server.token)
        client.register_node("node", NodeCapabilities())
        client.submit_job(JobSpec(
            cmd=[sys.executable, "-B", str(launcher), "--probe", "process", "--out", str(output)],
            workload_class=WorkloadClass.CPU_COMPUTE,
        ))
        job = client.claim_job("node").job
        assert job is not None
        retry = release == "preempted_by:operator"
        if release:
            if retry:
                assert client.preempt_job(job.job_id, requeue=True).preempt_requested
            client.release_job(job.job_id, "node", job.fencing_token, reason=release)
            job = client.claim_job("node").job
            assert job is not None and job.fencing_token > 1
        # Both releases restore the count. Only requeue after launch disqualifies the claim.
        assert job.attempts == 1
        active = _ActiveJob(job, job.fencing_token)
        env = build_child_env(
            base_env={k: v for k, v in os.environ.items() if not k.startswith("FAST_WORKER_")},
            spec_env=active.child_env(job.node_id),
        )
        subprocess.run(job.cmd, env=env, check=True, timeout=40)
        process = json.loads(output.read_text())["process"]
        live = client.get_job(job.job_id)
        assert process["worker_job_sha256"] == admit._hash(live.job_id)
        assert process["worker_node_sha256"] == admit._hash(live.node_id)
        assert process["fence"] == live.fencing_token > 0
        assert process["first_attempt"] is (not retry)
        client.complete_job(job.job_id, "node", job.fencing_token, state="succeeded", exit_code=0)

    args, data = prepare(tmp_path)
    for key in ("worker_job_sha256", "worker_node_sha256", "first_attempt", "fence"):
        args.process[key] = process[key]
    if retry:
        with pytest.raises(ValueError, match="admission_attempt"):
            admit.require_admission(args, data)
        assert "admission_digest" not in data
    else:
        admit.require_admission(args, data)
        assert data["admission_digest"] == args.admission_digest
