"""One read-only, run-scoped fast-worker page in the status document."""

from __future__ import annotations

import json
import subprocess

import pytest

from fast_agent import cli, hw
from fast_agent.hw import worker_owner


RUN = "1" * 32
CANARY = "private-worker-data"


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "run"
    (run / "beacons").mkdir(parents=True)
    (run / "beacons/A.beacon").write_text("RUNNING\n")
    (run / "dag_manifest.snapshot.json").write_text(json.dumps({
        "repo_dir": str(tmp_path), "run_id": RUN, "nodes": [{"id": "A"}, {"id": "B"}],
    }))
    return run


def status(run_dir, capsys):
    assert cli.main(["status", str(run_dir), "--fw", "--json"]) == 0
    out, err = capsys.readouterr()
    assert not err and CANARY not in out
    return json.loads(out)


def job(owner, jid, state="running"):
    return {
        "spec": {"owner": owner, "label": "A-exec", "cmd": [CANARY], "env": {"key": CANARY},
                 "cwd": CANARY, "group": CANARY},
        "state": state, "job_id": jid, "enqueued_at": 1.5,
        "started_at": 2 if state == "running" else None,
        "last_log_line": CANARY, "receipt": {"path": CANARY},
    }


def test_one_worker_read_preserves_workflow_and_filters_exact_owners(run_dir, capsys):
    repo = run_dir.parent
    worker = repo / ".venv/bin/fast-worker"
    worker.parent.mkdir(parents=True)
    worker.write_text(
        '#!/bin/sh\necho "$*" >> calls\necho private-worker-data >&2\ncat page.json\n'
    )
    worker.chmod(0o700)
    owner = worker_owner(RUN, "A", "exec")
    foreign = [
        job(worker_owner("2" * 32, "A", "exec"), CANARY), job(owner + "-x", CANARY),
        job("", CANARY), job([owner], CANARY), job(worker_owner(RUN, ".survey", "survey"), CANARY),
    ]
    page = repo / "page.json"
    page.write_text(json.dumps({"running": True, "jobs": foreign}))
    assert cli.main(["status", str(run_dir), "--json"]) == 0
    plain = json.loads(capsys.readouterr().out)
    assert set(plain) == {
        "run_dir",
        "runner_pid",
        "stop_all",
        "paused",
        "stop_status",
        "deliverability",
        "p0_open",
        "p1_open",
        "defense_counts",
        "provenance",
        "nodes",
    }
    assert not (repo / "calls").exists()
    assert status(run_dir, capsys) == {
        **plain, "fast_worker": {"status": "ok", "jobs": [], "truncated": False},
    }

    path = run_dir / "dag_manifest.snapshot.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "survey": True}))
    targets = [("A", "exec"), ("A", "verify"), ("A", "exec"), (".survey", "survey")]
    targets.extend(("B", role) for role in ("fix", "plan", "review", "recheck", "confirm", "steal"))
    matches = [job(worker_owner(RUN, *pair), f"j{i}", "running" if i else "queued")
               for i, pair in enumerate(targets)]
    page.write_text(json.dumps({"running": True, "jobs": [foreign[0]] * (100 - len(matches)) + matches}))
    expected = [
        {"node": node, "role": role, "job_id": f"j{i}", "state": "running" if i else "queued",
         "enqueued_at": 1.5, "started_at": 2 if i else None}
        for i, (node, role) in enumerate(targets)
    ]
    assert status(run_dir, capsys) == {
        **plain, "fast_worker": {"status": "ok", "jobs": expected, "truncated": True},
    }
    assert (repo / "calls").read_text().splitlines() == [
        f"status --json --owner-prefix fa-{RUN}- --limit 100"
    ] * 2


@pytest.mark.parametrize(("reply", "reason"), [
    ({"running": True, "jobs": []}, None),
    ({"running": False, "jobs": []}, "daemon_stopped"),
    ("{} extra", "malformed_reply"),
    ({"running": 1, "jobs": []}, "malformed_reply"),
    ({"running": True, "jobs": {}}, "malformed_reply"),
    ({"running": True, "jobs": [None]}, "malformed_reply"),
    ({"running": True, "jobs": [job(worker_owner(RUN, "A", "exec"), [CANARY])]}, "malformed_reply"),
    ({"running": True, "jobs": [dict(job(worker_owner(RUN, "A", "exec"), "j"), started_at=float("nan"))]},
     "malformed_reply"),
    ("nonzero", "worker_error"),
    ("timeout", "timeout"),
])
def test_unavailable_is_distinct_from_empty(run_dir, capsys, monkeypatch, worker_stub, reply, reason):
    def read(cmd, **kwargs):
        assert cmd == [str(worker_stub), "status", "--json", "--owner-prefix", f"fa-{RUN}-", "--limit", "100"]
        assert kwargs == dict(cwd=run_dir.parent, timeout=5)
        if reply == "timeout":
            raise subprocess.TimeoutExpired(cmd, 5, output=CANARY, stderr=CANARY)
        raw = reply if isinstance(reply, str) else json.dumps(reply)
        return subprocess.CompletedProcess(cmd, int(reply == "nonzero"), raw, CANARY)

    monkeypatch.setattr(hw, "run_capture_in_group", read)
    doc = status(run_dir, capsys)
    assert doc["nodes"][0]["exec"] == "RUNNING"
    assert doc["fast_worker"] == ({"status": "unavailable", "reason": reason} if reason else
                                  {"status": "ok", "jobs": [], "truncated": False})


@pytest.mark.parametrize("case", [
    "missing_snapshot", "missing_id", "bad_uuid", "invalid_nodes", "initializing", "checkout_mismatch", "missing_binary",
])
def test_no_worker_for_unknown_run_or_untrusted_checkout(run_dir, capsys, monkeypatch, case):
    path = run_dir / "dag_manifest.snapshot.json"
    saved = json.loads(path.read_text())
    if case == "missing_snapshot":
        path.unlink()
    elif case == "missing_id":
        del saved["run_id"]
    elif case == "bad_uuid":
        saved["run_id"] = "x" * 32
    elif case == "invalid_nodes":
        saved["nodes"] = [None]
    elif case == "initializing":
        (run_dir / ".initializing").touch()
    elif case == "checkout_mismatch":
        saved["repo_dir"] = str(run_dir)
    else:
        monkeypatch.setenv("PATH", "")
    if path.exists():
        path.write_text(json.dumps(saved))
    monkeypatch.setattr(hw, "run_capture_in_group", lambda *a, **kw: pytest.fail("unexpected worker call"))
    doc = status(run_dir, capsys)
    if case in {"missing_id", "bad_uuid", "initializing"}:
        assert doc["nodes"][0]["exec"] == "RUNNING"
    result = doc["fast_worker"]
    if case in {"checkout_mismatch", "missing_binary"}:
        assert result == {"status": "unavailable", "reason": case}
    else:
        assert result["status"] == "unknown"
    assert "jobs" not in result


def test_replacement_run_never_inherits_in_flight_worker_results(run_dir, capsys, monkeypatch):
    path = run_dir / "dag_manifest.snapshot.json"

    def replace_run(cmd, **kwargs):
        path.write_text(json.dumps({**json.loads(path.read_text()), "run_id": "2" * 32}))
        old = job(worker_owner(RUN, "A", "exec"), CANARY)
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"running": True, "jobs": [old]}))

    monkeypatch.setattr(hw, "run_capture_in_group", replace_run)
    assert status(run_dir, capsys)["fast_worker"] == {"status": "unknown", "reason": "run_changed"}


def test_repo_dir_requires_worker_mode(run_dir, capsys):
    assert cli.main(["status", str(run_dir), "--json", "--repo-dir", "."]) == 1
    out, err = capsys.readouterr()
    assert not out and "--repo-dir requires --fw" in err


def test_status_owner_prefix_returns_all_run_jobs_untruncated_with_150_foreign_jobs(
    run_dir, capsys, tmp_path
):
    """End-to-end pure-CPU CoordinatorServer + CLI: 150 foreign jobs + 5 run jobs -> truncated=False."""
    from pathlib import Path
    import sys
    import fast_worker
    from fast_worker.coordinator import CoordinatorConfig, CoordinatorServer
    from fast_worker.models import JobSpec, NodeCapabilities, WorkloadClass

    repo = run_dir.parent
    st_dir = tmp_path / "fw_state"
    cfg = CoordinatorConfig(
        state_dir=st_dir,
        bind_host="127.0.0.1",
        port=0,
        write_daemon_json=True,
        reap_interval_sec=60.0,
        gc_interval_sec=60.0,
    )
    with CoordinatorServer(cfg) as srv:
        srv.store.register_node("node-1", NodeCapabilities(cpu_cores=8, mem_gb=32.0))
        for i in range(150):
            srv.store.submit_job(
                JobSpec(
                    cmd=["echo", f"foreign-{i}"],
                    workload_class=WorkloadClass.CPU_COMPUTE,
                    owner=f"foreign-{i:03d}",
                ),
                now=100.0 + i,
            )
        # Same-prefix spoofed/unregistered sibling AND near-prefix foreign runs must NEVER leak.
        for idx, extra_owner in enumerate((
            f"fa-{RUN}-spoofed",
            worker_owner("2" * 32, "A", "exec"),
            worker_owner(RUN, ".survey", "survey"),
        )):
            srv.store.submit_job(
                JobSpec(
                    cmd=["echo", f"extra-{idx}"],
                    workload_class=WorkloadClass.CPU_COMPUTE,
                    owner=extra_owner,
                ),
                now=300.0 + idx,
            )
        target_pairs = [
            ("A", "exec"),
            ("A", "review"),
            ("B", "plan"),
            ("B", "exec"),
            ("B", "verify"),
        ]
        expected_ids: set[str] = set()
        for idx, (nid, role) in enumerate(target_pairs):
            rec = srv.store.submit_job(
                JobSpec(
                    cmd=["echo", f"run-{idx}"],
                    workload_class=WorkloadClass.CPU_COMPUTE,
                    owner=worker_owner(RUN, nid, role),
                ),
                now=400.0 + idx,
            )
            expected_ids.add(rec.job_id)

        # Install a repo-local fast-worker wrapper invoking the real fast_worker CLI against this server.
        worker = repo / ".venv/bin/fast-worker"
        worker.parent.mkdir(parents=True, exist_ok=True)
        fw_src = str(Path(fast_worker.__file__).resolve().parent.parent)
        worker.write_text(
            f"#!{sys.executable}\n"
            f"import sys\n"
            f"sys.path.insert(0, {fw_src!r})\n"
            f"from fast_worker.cli import main\n"
            f"argv = sys.argv[1:]\n"
            f"if argv and argv[0] == 'status':\n"
            f"    argv = ['status', '--url', {srv.url!r}, '--token-file', {str(st_dir / 'token')!r}, *argv[1:]]\n"
            f"raise SystemExit(main(argv))\n",
            encoding="utf-8",
        )
        worker.chmod(0o700)

        doc = status(run_dir, capsys)
        fw_sec = doc["fast_worker"]
        assert fw_sec["status"] == "ok"
        assert fw_sec["truncated"] is False
        assert {j["job_id"] for j in fw_sec["jobs"]} == expected_ids
        assert {(j["node"], j["role"]) for j in fw_sec["jobs"]} == set(target_pairs)


def test_run_worker_status_legacy_cli_exit2_fallback_and_non_legacy_exit2(
    run_dir, capsys, monkeypatch, worker_stub
):
    """Legacy CLI rejecting --owner-prefix with rc=2 falls back cleanly; unrelated rc=2 does not."""
    seen_cmds: list[list[str]] = []
    owner_a = worker_owner(RUN, "A", "exec")
    foreign_owner = worker_owner("2" * 32, "A", "exec")

    def legacy_read(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if "--owner-prefix" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                2,
                stdout="",
                stderr="fast-worker status: error: unrecognized arguments: --owner-prefix",
            )
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({
                "running": True,
                "jobs": [
                    job(owner_a, "j-run-1", "running"),
                    job(f"fa-{RUN}-spoofed", CANARY, "running"),
                    job(foreign_owner, CANARY, "running"),
                ],
            }),
            stderr=CANARY,
        )

    monkeypatch.setattr(hw, "run_capture_in_group", legacy_read)
    doc = status(run_dir, capsys)
    assert doc["fast_worker"] == {
        "status": "ok",
        "jobs": [{
            "node": "A",
            "role": "exec",
            "job_id": "j-run-1",
            "state": "running",
            "enqueued_at": 1.5,
            "started_at": 2,
        }],
        "truncated": False,
    }
    assert seen_cmds == [
        [str(worker_stub), "status", "--json", "--owner-prefix", f"fa-{RUN}-", "--limit", "100"],
        [str(worker_stub), "status", "--json", "--limit", "100"],
    ]

    # Non-legacy exit code 2 (stderr does not mention --owner-prefix) does NOT fall back.
    seen_cmds.clear()

    def config_err_read(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="Error: Invalid coordinator URL")

    monkeypatch.setattr(hw, "run_capture_in_group", config_err_read)
    doc_err = status(run_dir, capsys)
    assert doc_err["fast_worker"] == {"status": "unavailable", "reason": "worker_error"}
    assert len(seen_cmds) == 1


def test_reconcile_jobs_owner_prefix_exact_gate_fallback_cross_run_and_truncation(
    tmp_path, monkeypatch
):
    """Multi-owner reconcile uses --owner-prefix when run-scoped, enforces exact owner set, and fails closed on truncation."""
    own_a = worker_owner(RUN, "A", "exec")
    own_b = worker_owner(RUN, "B", "fix")
    own_parked = worker_owner(RUN, "C", "exec")  # same fa-<RUN>- prefix, MUST NOT be cancelled!
    own_spoof = f"fa-{RUN}-other"
    own_other_run = worker_owner("2" * 32, "A", "exec")

    monkeypatch.setattr(hw, "resolve_fast_worker_bin", lambda _repo: tmp_path / "fast-worker")

    # 1. Multi-owner same-run sends --owner-prefix and enforces exact `owner in owners` client-side.
    seen_cmds: list[list[str]] = []
    cancelled: set[str] = set()

    def _modern_cmd(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[1] == "cancel":
            cancelled.add(cmd[2])
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "job-states":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({
                    "jobs": [{"job_id": jid, "state": "cancelled"} for jid in cmd if jid.startswith("j-")],
                    "missing": [],
                }),
                stderr="",
            )
        all_jobs = [
            {"job_id": "j-a", "state": "running", "spec": {"owner": own_a}},
            {"job_id": "j-b", "state": "queued", "spec": {"owner": own_b}},
            {"job_id": "j-done", "state": "succeeded", "spec": {"owner": own_a}},
            {"job_id": "j-parked", "state": "running", "spec": {"owner": own_parked}},
            {"job_id": "j-spoof", "state": "running", "spec": {"owner": own_spoof}},
            {"job_id": "j-foreign", "state": "running", "spec": {"owner": own_other_run}},
            {"job_id": "j-bad-owner", "state": "running", "spec": {"owner": [own_a]}},
        ]
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({
                "running": True,
                "jobs": [j for j in all_jobs if j["job_id"] not in cancelled],
            }),
            stderr="",
        )

    monkeypatch.setattr(hw, "run_capture_in_group", _modern_cmd)
    res = hw.reconcile_jobs(tmp_path, {own_a, own_b}, "multi-run-cancel")
    assert res == ["j-a", "j-b"]
    assert cancelled == {"j-a", "j-b"}
    status_cmds = [c for c in seen_cmds if c[1] == "status"]
    assert status_cmds
    for sc in status_cmds:
        assert "--owner-prefix" in sc and f"fa-{RUN}-" in sc
        assert "--owner" not in sc
        assert "--limit" in sc and "10000" in sc

    # 2. Single-owner STILL uses exact --owner (NOT --owner-prefix).
    seen_cmds.clear()
    cancelled.clear()
    res_single = hw.reconcile_jobs(tmp_path, {own_a}, "single-owner-cancel")
    assert res_single == ["j-a"]
    for sc in [c for c in seen_cmds if c[1] == "status"]:
        assert "--owner" in sc and own_a in sc
        assert "--owner-prefix" not in sc

    # 3. Cross-run multi-owner does NOT pass --owner-prefix or --owner.
    seen_cmds.clear()
    cancelled.clear()
    res_cross = hw.reconcile_jobs(tmp_path, {own_a, own_other_run}, "cross-run-cancel")
    assert res_cross == ["j-a", "j-foreign"]
    for sc in [c for c in seen_cmds if c[1] == "status"]:
        assert "--owner-prefix" not in sc
        assert "--owner" not in sc

    # 4. Legacy CLI rc=2 fallback for multi-owner reconcile_jobs preserves exact owner gate.
    seen_cmds.clear()
    cancelled.clear()

    def _legacy_prefix_cmd(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[1] == "status" and "--owner-prefix" in cmd:
            return subprocess.CompletedProcess(
                cmd, 2, stdout="", stderr="error: unrecognized arguments: --owner-prefix"
            )
        return _modern_cmd(cmd, **kwargs)

    monkeypatch.setattr(hw, "run_capture_in_group", _legacy_prefix_cmd)
    res_legacy = hw.reconcile_jobs(tmp_path, {own_a, own_b}, "legacy-multi-cancel")
    assert res_legacy == ["j-a", "j-b"]
    assert cancelled == {"j-a", "j-b"}
    assert any(c[1] == "status" and "--owner-prefix" in c for c in seen_cmds)
    assert any(c[1] == "status" and "--owner-prefix" not in c for c in seen_cmds)

    # 5. Fail closed on truncation: BOTH limit cap (len(jobs) >= 10000) AND explicit truncated=True.
    def _truncated_len_cmd(cmd, **kwargs):
        filler = [{"job_id": f"x{i}", "state": "running", "spec": {"owner": own_spoof}} for i in range(10000)]
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"running": True, "jobs": filler}), stderr=""
        )

    monkeypatch.setattr(hw, "run_capture_in_group", _truncated_len_cmd)
    with pytest.raises(RuntimeError, match="truncated"):
        hw.reconcile_jobs(tmp_path, {own_a, own_b}, "trunc-cap")

    def _truncated_flag_cmd(cmd, **kwargs):
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"running": True, "jobs": [], "truncated": True}),
            stderr="",
        )

    monkeypatch.setattr(hw, "run_capture_in_group", _truncated_flag_cmd)
    with pytest.raises(RuntimeError, match="truncated"):
        hw.reconcile_jobs(tmp_path, {own_a, own_b}, "trunc-flag")
