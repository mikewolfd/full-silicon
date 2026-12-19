"""Pure-CPU unit, integration, subprocess e2e, and workflow DI tests for WAITING_HW auto-park and fs-k5iy fixes."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from fast_agent import cli, hw, prompts
from fast_agent.beacons import BeaconStore, atomic_write_text
from fast_agent.evidence import input_digest
from fast_agent.models import (
    DagValidationError,
    ExecTag,
    FixTag,
    HwParkConfig,
    PermissionMode,
    ProviderKind,
    ReviewTag,
    RoleConfig,
    StealTag,
    load_dag_spec,
)
from fast_agent.providers import (
    MockProviderBackend,
    ProviderRequest,
    ProviderResult,
    build_codex_command,
    hw_park_environment,
    provider_environment,
)
from fast_agent.runner import DagRunner
from fast_agent.workflow_bridge import run_dag_in_workflow


def _base_manifest(tmp_path: Path, *, nodes: list[dict[str, Any]], lanes: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    run_dir = tmp_path / "run"
    data: dict[str, Any] = {
        "name": "hw-park-test",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {
            "executor": {"provider": "mock", "model": "mock-exec", "warm_resume": True, "max_retries": 0},
            "reviewer": {"provider": "mock", "model": "mock-rev", "warm_resume": True, "max_retries": 0},
        },
        "concurrency": {"max_exec": 2, "max_review": 2, "max_fix": 1, "max_fix_rounds": 1},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "hw_park": {"enabled": True, "poll_s": 0.02, "auto_park_after_s": 0.15, "max_wait_s": 10.0},
        "lanes": lanes,
        "nodes": nodes,
    }
    data.update(extra)
    return data


def _write_verdict(node_dir: Path, nid: str, tag: str = "PROCEED", summary: str = "ok") -> None:
    atomic_write_text(
        node_dir / "verdict.json",
        json.dumps(
            {
                "node_id": nid,
                "tag": tag,
                "summary": summary,
                "hard_invariants_ok": True,
                "negative_controls_passed": True,
                "metrics": {},
            },
            indent=2,
        )
        + "\n",
    )


def _install_stub_fast_worker(repo_dir: Path) -> Path:
    fw_bin = repo_dir / ".venv" / "bin" / "fast-worker"
    fw_bin.parent.mkdir(parents=True, exist_ok=True)
    fw_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "state_path = pathlib.Path(__file__).resolve().parents[2] / 'fw_calls.jsonl'\n"
        "args = sys.argv[1:]\n"
        "sub = args[0] if args else ''\n"
        "rec = {'sub': sub, 'args': args, 'owner_env': os.environ.get('FAST_WORKER_OWNER')}\n"
        "with state_path.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(rec) + '\\n')\n"
        "if sub == 'submit':\n"
        "    n = len(state_path.read_text(encoding='utf-8').splitlines())\n"
        "    out = {'job_id': f'job-stub-{n}', 'state': 'queued', 'deduped': False}\n"
        "    if '--json' in args:\n"
        "        print(json.dumps(out))\n"
        "    else:\n"
        "        print(out['job_id'])\n"
        "    sys.exit(0)\n"
        "if sub == 'run':\n"
        "    print('SYNC_RUN_OK')\n"
        "    sys.exit(0)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fw_bin.chmod(0o755)
    return fw_bin


# ------------------------------------------------------------------ unit tests


def test_hw_park_config_defaults_validation_and_digest_invariance(tmp_path: Path) -> None:
    m1 = _base_manifest(
        tmp_path,
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "do A"}],
    )
    del m1["hw_park"]
    spec_default = load_dag_spec(m1, base_dir=tmp_path)
    assert spec_default.hw_park == HwParkConfig()
    assert spec_default.hw_park.enabled is True

    m2 = dict(m1, hw_park={"enabled": False, "poll_s": 2.0, "sync_threshold_s": 120.0})
    spec_off = load_dag_spec(m2, base_dir=tmp_path)
    assert spec_off.hw_park.enabled is False
    # Operational hw_park toggles never invalidate --resume input_digest!
    assert input_digest(spec_default) == input_digest(spec_off)

    m_bad = dict(m1, hw_park={"poll_s": 0})
    with pytest.raises(DagValidationError, match="hw_park"):
        load_dag_spec(m_bad, base_dir=tmp_path)


def test_should_park_hw_job_thresholds() -> None:
    assert hw.should_park_hw_job(profile="gpu", est_sec=10) is True
    assert hw.should_park_hw_job(profile="bench", est_sec=5) is True
    assert hw.should_park_hw_job(profile="ane", est_sec=None) is True
    assert hw.should_park_hw_job(profile="mem-heavy", est_sec=None) is True
    assert hw.should_park_hw_job(profile="express", est_sec=30) is False
    assert hw.should_park_hw_job(profile="cpu", est_sec=60) is False
    assert hw.should_park_hw_job(profile="cpu", est_sec=61) is True
    assert hw.should_park_hw_job(profile="cpu", est_sec=None) is False


def test_codex_command_preserves_worker_owner_and_hw_park_under_inherit_core(tmp_path: Path) -> None:
    """fs-k5iy Part A: Codex inherit=core strips env vars unless set via -c shell_environment_policy.set.<KEY>."""
    wait_path = tmp_path / "run" / "beacons" / ".hw_wait" / "r1" / "A" / "exec.json"
    cfg = RoleConfig(provider=ProviderKind.CODEX, model="gpt-6.3-astra", mode=PermissionMode.BYPASS)
    for mode_kw in ({}, {"resume_session": "thr-123"}, {"fork_session": "thr-parent"}):
        req = ProviderRequest(
            node_id="A",
            lane_id="L0",
            role="exec",
            role_config=cfg,
            repo_dir=tmp_path,
            run_dir=tmp_path / "run",
            node_dir=tmp_path / "run" / "A",
            prompt_text="run",
            log_file=tmp_path / "run" / "A" / "exec.log",
            timeout_s=60,
            worker_owner="fa-run1-abcdef0123456789",
            hw_wait_file=wait_path,
            hw_park_profiles=("gpu", "bench"),
            hw_sync_threshold_s=60.0,
            hw_detach_on_interrupt=True,
            **mode_kw,
        )
        cmd = build_codex_command(req, binary=Path("/usr/local/bin/codex"), final_out_path=tmp_path / "out.txt")
        c_args = [cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == "-c"]
        assert f'shell_environment_policy.set.FAST_WORKER_OWNER="{req.worker_owner}"' in c_args
        assert 'shell_environment_policy.set.FAST_AGENT_HW_PARK="1"' in c_args
        assert f"shell_environment_policy.set.FAST_AGENT_HW_WAIT_FILE={json.dumps(str(wait_path))}" in c_args
        assert 'shell_environment_policy.set.FAST_WORKER_DETACH_ON_INTERRUPT="1"' in c_args
        assert hw_park_environment(req)["FAST_AGENT_HW_PARK_PROFILES"] == "gpu,bench"


def test_run_capture_in_group_reaps_grandchild_on_timeout(tmp_path: Path) -> None:
    """fs-k5iy Part B: timed-out helper probes must kill the entire session/process group, leaking 0 grandchildren."""
    pid_file = tmp_path / "grandchild.pid"
    wrapper = [
        sys.executable,
        "-c",
        (
            "import pathlib, subprocess, sys, time; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); "
            "time.sleep(30)"
        ),
    ]
    with pytest.raises(subprocess.TimeoutExpired):
        hw.run_capture_in_group(wrapper, cwd=tmp_path, timeout=0.35)
    assert pid_file.is_file()
    gpid = int(pid_file.read_text(encoding="utf-8").strip())
    # Give OS a short moment to complete SIGTERM/SIGKILL reaping.
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(gpid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert alive is False, f"Grandchild pid {gpid} survived run_capture_in_group timeout"


def test_status_with_worker_guards_non_list_snapshot_nodes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """fs-k5iy Part B: corrupt snapshots with non-dict root or non-list nodes classify as invalid_snapshot."""
    run_dir = tmp_path / "run"
    (run_dir / "beacons").mkdir(parents=True)
    for bad in ('{"nodes": "not-a-list"}', "[]", '{"nodes": 123}'):
        (run_dir / "dag_manifest.snapshot.json").write_text(bad, encoding="utf-8")
        assert cli.main(["status", str(run_dir), "--fw", "--json", "--repo-dir", str(tmp_path)]) == 0
        doc = json.loads(capsys.readouterr().out)
        assert doc["fast_worker"] == {"status": "unknown", "reason": "invalid_snapshot"}


def test_hw_submit_auto_park_hw_run_and_hw_wait_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_stub_fast_worker(tmp_path)
    script = tmp_path / "exp.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    wait_file = tmp_path / "wait.json"

    # 1) Explicit hw-submit merges parallel jobs cleanly and forwards --owner.
    rc = cli.main(
        [
            "hw-submit",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E07",
            "--owner",
            "fa-r1-own",
            "--wait-file",
            str(wait_file),
            "--json",
            str(script),
        ]
    )
    assert rc == 0
    sub1 = json.loads(capsys.readouterr().out)
    assert sub1["job_id"] == "job-stub-1" and sub1["parked"] is True

    # 2) hw-run auto-parks when FAST_AGENT_HW_PARK=1 + gpu profile!
    monkeypatch.setenv("FAST_AGENT_HW_PARK", "1")
    monkeypatch.setenv("FAST_AGENT_HW_WAIT_FILE", str(wait_file))
    monkeypatch.setenv("FAST_WORKER_OWNER", "fa-r1-own")
    rc = cli.main(
        [
            "hw-run",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m5",
            "--profile",
            "gpu",
            "--node-id",
            "E07",
            "--json",
            str(script),
        ]
    )
    assert rc == 0
    sub2 = json.loads(capsys.readouterr().out)
    assert sub2["job_id"] == "job-stub-2" and sub2["parked"] is True

    # 3) Short express profile stays synchronous even when FAST_AGENT_HW_PARK=1!
    rc = cli.main(
        [
            "hw-run",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "cpu",
            "--profile",
            "express",
            "--node-id",
            "E07",
            "--est-sec",
            "15",
            str(script),
        ]
    )
    assert rc == 0
    # 4) Explicit --sync overrides auto-park on gpu profile.
    rc = cli.main(
        [
            "hw-run",
            "--repo-dir",
            str(tmp_path),
            "--target",
            "m4",
            "--profile",
            "gpu",
            "--node-id",
            "E07",
            "--sync",
            str(script),
        ]
    )
    assert rc == 0

    # 5) hw-wait registers raw fast-worker job IDs cleanly and rejects traversal IDs.
    rc = cli.main(["hw-wait", "job-raw-99", "--json"])
    assert rc == 0
    wait_doc = json.loads(capsys.readouterr().out)
    assert [j["job_id"] for j in wait_doc["jobs"]] == ["job-stub-1", "job-stub-2", "job-raw-99"]

    assert cli.main(["hw-wait", "../bad"]) == 1
    capsys.readouterr()

    calls = [json.loads(line) for line in (tmp_path / "fw_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [c["sub"] for c in calls] == ["submit", "submit", "run", "run"]
    assert "--owner" in calls[0]["args"] and "fa-r1-own" in calls[0]["args"]


def test_fast_worker_detach_on_interrupt_env_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fast-worker run honors FAST_WORKER_DETACH_ON_INTERRUPT=1 while keeping False default outside fast-agent."""
    from fast_worker import cli as fw_cli

    monkeypatch.delenv("FAST_WORKER_DETACH_ON_INTERRUPT", raising=False)
    ns_default = fw_cli.build_parser().parse_args(["run", "--", "echo", "hi"])
    assert ns_default.detach_on_interrupt is False

    monkeypatch.setenv("FAST_WORKER_DETACH_ON_INTERRUPT", "1")
    ns_env = fw_cli.build_parser().parse_args(["run", "--", "echo", "hi"])
    assert ns_env.detach_on_interrupt is True

    ns_override = fw_cli.build_parser().parse_args(["run", "--no-detach-on-interrupt", "--", "echo", "hi"])
    assert ns_override.detach_on_interrupt is False


# ------------------------------------------------------------------ integration tests


def test_submit_and_park_releases_exec_slot_and_resumes_warm_session(tmp_path: Path) -> None:
    """With max_exec=1, N1 parks in WAITING_HW releasing the slot so N2 MUST run while N1's GPU jobs are still active."""
    m = _base_manifest(
        tmp_path,
        concurrency={"max_exec": 1, "max_review": 2, "max_fix": 1, "max_fix_rounds": 1},
        lanes=[{"id": "L0", "nodes": ["N1"]}, {"id": "L1", "nodes": ["N2"]}],
        nodes=[
            {"id": "N1", "lane": "L0", "wave": 0, "priority": 20, "prompt_text": "run dual chip", "review_enabled": False},
            {"id": "N2", "lane": "L1", "wave": 0, "priority": 10, "prompt_text": "quick cpu task", "review_enabled": False},
        ],
    )
    spec = load_dag_spec(m, base_dir=tmp_path)

    job_states: dict[str, dict[str, Any]] = {
        "job-m4": {"job_id": "job-m4", "state": "queued", "spec": {"label": "N1-m4"}},
        "job-m5": {"job_id": "job-m5", "state": "running", "spec": {"label": "N1-m5"}},
    }
    n2_ran_while_n1_parked = threading.Event()
    n1_turns: list[ProviderRequest] = []
    seen_waiting_hw = threading.Event()
    events: list[dict[str, Any]] = []
    runner: DagRunner | None = None

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.node_id == "N1":
            n1_turns.append(req)
            if len(n1_turns) == 1:
                assert req.hw_wait_file is not None
                hw.record_hw_wait_jobs(
                    req.hw_wait_file,
                    [
                        {"job_id": "job-m4", "label": "N1-m4", "target": "m4", "profile": "gpu"},
                        {"job_id": "job-m5", "label": "N1-m5", "target": "m5", "profile": "gpu"},
                    ],
                    owner=req.worker_owner,
                )
                return ProviderResult(rc=0, elapsed_s=0.2, session_id="sess-n1", final_text="Submitted M4 + M5; yielding.")
            # Turn 2: automatically resumed with receipts & log tails on the EXACT same warm session!
            assert n2_ran_while_n1_parked.is_set(), "N2 did not run during N1's WAITING_HW park!"
            assert req.resume_session == "sess-n1"
            assert "job-m4" in req.prompt_text and "job-m5" in req.prompt_text
            assert "M4_PASS_TOKEN" in req.prompt_text and "M5_PASS_TOKEN" in req.prompt_text
            _write_verdict(req.node_dir, "N1", "PROCEED", "Dual chip succeeded after WAITING_HW")
            return ProviderResult(rc=0, elapsed_s=0.1, resumed=True, session_id="sess-n1", final_text="PROCEED")

        # N2 runs ONLY while N1 is parked in WAITING_HW (proving max_exec=1 semaphore was released!)
        assert seen_waiting_hw.wait(timeout=3.0), "N2 started before N1 entered WAITING_HW"
        assert runner is not None and runner.store.read_exec_tag("N1", allow_override=False) == ExecTag.WAITING_HW
        n2_ran_while_n1_parked.set()
        job_states["job-m4"].update(state="succeeded", exit_code=0, node_id="m4pro", log_tail="M4_PASS_TOKEN")
        job_states["job-m5"].update(state="succeeded", exit_code=0, node_id="m5", log_tail="M5_PASS_TOKEN")
        _write_verdict(req.node_dir, "N2", "PROCEED", "N2 finished while N1 parked")
        return ProviderResult(rc=0, elapsed_s=0.05, session_id="sess-n2", final_text="PROCEED")

    def on_event(rec: dict[str, Any]) -> None:
        events.append(rec)
        if rec.get("kind") == "DAG_INIT" and runner is not None:
            # Deterministically hold L1 until N1 actually parks so N2 cannot grab max_exec=1 before N1 starts.
            runner.store.request_pause(lane_id="L1", reason="wait for N1 WAITING_HW")
        elif rec.get("kind") == "HW_PARKED" and rec.get("node") == "N1" and runner is not None:
            seen_waiting_hw.set()
            runner.store.clear_pause(lane_id="L1")

    def poller(repo: Path, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {jid: dict(job_states[jid]) for jid in job_ids if jid in job_states}

    runner = DagRunner(
        spec,
        backend=MockProviderBackend(handler),
        poll_interval_s=0.02,
        retry_backoff_base_s=0.01,
        event_sink=on_event,
        hw_poller=poller,
    )
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert n2_ran_while_n1_parked.is_set()
    assert len(n1_turns) == 2
    assert runner.store.read_exec_tag("N1") == ExecTag.PROCEED
    assert runner.store.read_exec_tag("N2") == ExecTag.PROCEED
    kinds = [e["kind"] for e in events if e.get("node") == "N1"]
    assert "HW_PARKED" in kinds and "HW_RESUMED" in kinds
    wf = runner._hw_wait_file(spec.node_by_id["N1"], "exec")
    assert not wf.exists() and wf.with_name("exec.last.json").is_file()


def test_implicit_fast_worker_submit_without_wait_file_auto_parks(tmp_path: Path) -> None:
    """Even if an agent ran raw `fast-worker submit` without calling `hw-wait`, active owner jobs trigger WAITING_HW."""
    m = _base_manifest(
        tmp_path,
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "raw submit", "review_enabled": False}],
    )
    spec = load_dag_spec(m, base_dir=tmp_path)
    state = {"status": "running", "turns": 0}

    def handler(req: ProviderRequest) -> ProviderResult:
        state["turns"] += 1
        if state["turns"] == 1:
            # Did NOT write hw_wait_file and did NOT write verdict.json — just exited cleanly!
            return ProviderResult(rc=0, elapsed_s=0.1, session_id="sess-raw", final_text="Submitted raw job-raw-1.")
        assert req.resume_session == "sess-raw"
        assert "job-raw-1" in req.prompt_text
        _write_verdict(req.node_dir, "A", "PROCEED", "done after implicit auto-park")
        return ProviderResult(rc=0, elapsed_s=0.1, resumed=True, session_id="sess-raw", final_text="PROCEED")

    def active_probe(repo: Path, owner: str) -> list[dict[str, Any]]:
        return [{"job_id": "job-raw-1", "label": "A-gpu", "state": "running"}] if state["turns"] == 1 else []

    polls = {"n": 0}

    def poller(repo: Path, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        polls["n"] += 1
        st = "succeeded" if polls["n"] >= 2 else "running"
        return {jid: {"job_id": jid, "state": st, "exit_code": 0, "log_tail": "RAW_DONE"} for jid in job_ids}

    runner = DagRunner(
        spec,
        backend=MockProviderBackend(handler),
        poll_interval_s=0.01,
        hw_poller=poller,
        hw_active_probe=active_probe,
    )
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert state["turns"] == 2
    assert runner.store.read_exec_tag("A") == ExecTag.PROCEED


def test_detach_preserves_waiting_hw_jobs_and_resume_collects_receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`pause --detach` keeps parked fast-worker jobs alive; `--resume` collects receipts without re-running Turn 1."""
    m = _base_manifest(
        tmp_path,
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "long gpu job", "review_enabled": False}],
    )
    spec = load_dag_spec(m, base_dir=tmp_path)
    cancelled: list[str] = []

    def fake_reconcile(repo: Path, owners: set[str], reason: str, pending: Path | None = None) -> list[str]:
        cancelled.extend(sorted(owners))
        return []

    monkeypatch.setattr("fast_agent.runner.reconcile_jobs", fake_reconcile)

    job_state = {"state": "running"}
    calls: list[ProviderRequest] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        calls.append(req)
        if len(calls) == 1:
            assert req.hw_wait_file is not None
            hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-persist", "label": "A-m5"}], owner=req.worker_owner)
            return ProviderResult(rc=0, elapsed_s=0.1, session_id="sess-persist", final_text="parked")
        assert req.resume_session == "sess-persist"
        assert "job-persist" in req.prompt_text and "DETACH_RESUMED_OK" in req.prompt_text
        _write_verdict(req.node_dir, "A", "PROCEED", "resumed after detach")
        return ProviderResult(rc=0, elapsed_s=0.1, resumed=True, session_id="sess-persist", final_text="PROCEED")

    def poller(repo: Path, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {
            jid: {
                "job_id": jid,
                "state": job_state["state"],
                "exit_code": 0 if job_state["state"] == "succeeded" else None,
                "log_tail": "DETACH_RESUMED_OK",
            }
            for jid in job_ids
        }

    runner1: DagRunner | None = None

    def on_event(rec: dict[str, Any]) -> None:
        if rec.get("kind") == "HW_PARKED" and runner1 is not None:
            runner1.store.request_pause(detach=True, reason="operator detach during WAITING_HW")

    runner1 = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.01, event_sink=on_event, hw_poller=poller)
    s1 = runner1.run(install_signals=False)
    assert s1.paused is True
    assert runner1.store.read_exec_tag("A", allow_override=False) == ExecTag.WAITING_HW
    # Crucial: parked owner was NOT reconciled/cancelled on detach!
    assert cancelled == []
    assert len(calls) == 1

    # While detached, the GPU job completes!
    job_state["state"] = "succeeded"
    runner2 = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.01, hw_poller=poller)
    s2 = runner2.run(resume=True, install_signals=False)
    assert s2.ok is True
    assert len(calls) == 2
    assert runner2.store.read_exec_tag("A") == ExecTag.PROCEED


def test_stop_while_waiting_hw_cancels_jobs_and_clears_wait_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unlike detach, `fast-agent stop` while WAITING_HW MUST cancel active fast-worker jobs."""
    m = _base_manifest(
        tmp_path,
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "stop test", "review_enabled": False}],
    )
    spec = load_dag_spec(m, base_dir=tmp_path)
    reconciled_owners: list[str] = []

    def fake_reconcile(repo: Path, owners: set[str], reason: str, pending: Path | None = None) -> list[str]:
        reconciled_owners.extend(sorted(owners))
        return ["job-cancel-me"]

    monkeypatch.setattr("fast_agent.runner.reconcile_jobs", fake_reconcile)

    def handler(req: ProviderRequest) -> ProviderResult:
        assert req.hw_wait_file is not None
        hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-cancel-me", "label": "A-m4"}], owner=req.worker_owner)
        return ProviderResult(rc=0, elapsed_s=0.1, session_id="sess-stop", final_text="parked")

    runner: DagRunner | None = None

    def on_event(rec: dict[str, Any]) -> None:
        if rec.get("kind") == "HW_PARKED" and runner is not None:
            runner.store.request_stop("operator stop")

    runner = DagRunner(
        spec,
        backend=MockProviderBackend(handler),
        poll_interval_s=0.01,
        event_sink=on_event,
        hw_poller=lambda repo, jids: {j: {"job_id": j, "state": "running"} for j in jids},
    )
    summary = runner.run(install_signals=False)
    assert summary.stopped is True
    owner = hw.worker_owner(runner.store.run_id, "A", "exec")
    assert owner in reconciled_owners
    assert not runner._hw_wait_file(spec.node_by_id["A"], "exec").exists()


def test_fix_role_waiting_hw_and_wait_mode_any(tmp_path: Path) -> None:
    """Fix role supports WAITING_HW reruns and wait_mode='any' wakes as soon as one job completes."""
    m = _base_manifest(
        tmp_path,
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "exec then fix", "review_enabled": True, "fix_enabled": True}],
    )
    spec = load_dag_spec(m, base_dir=tmp_path)
    fix_turns = {"n": 0}
    polls = {"n": 0}

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, "A", "PROCEED", "initial")
            return ProviderResult(rc=0, elapsed_s=0.05, session_id="s-exec", final_text="PROCEED")
        if req.role == "review":
            payload = {"node_id": "A", "round": "1", "verdict": "NEEDS_FIX", "summary": "rerun needed", "p0_blockers": ["rerun"], "rerun_required": True}
            return ProviderResult(rc=0, elapsed_s=0.05, session_id="s-rev", final_text=f"```json\n{json.dumps(payload)}\n```")
        if req.role == "fix":
            fix_turns["n"] += 1
            if fix_turns["n"] == 1:
                assert req.hw_wait_file is not None
                hw.record_hw_wait_jobs(
                    req.hw_wait_file,
                    [{"job_id": "job-fast", "label": "fast"}, {"job_id": "job-slow", "label": "slow"}],
                    wait_mode="any",
                    owner=req.worker_owner,
                )
                return ProviderResult(rc=0, elapsed_s=0.05, session_id="s-exec", final_text="submitted fix rerun")
            assert "job-fast" in req.prompt_text
            _write_verdict(req.node_dir, "A", "PROCEED", "fixed after WAITING_HW")
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "A", "status": "FIXED", "summary": "fixed", "rerun_executed": True, "new_verdict_tag": "PROCEED"}),
            )
            return ProviderResult(rc=0, elapsed_s=0.05, resumed=True, session_id="s-exec", final_text="FIXED")
        payload = {"node_id": "A", "round": "2", "verdict": "PASS", "summary": "clean", "inspection_anchors": ["verdict.json"]}
        return ProviderResult(rc=0, elapsed_s=0.05, session_id="s-rev", final_text=f"```json\n{json.dumps(payload)}\n```")

    def poller(repo: Path, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        polls["n"] += 1
        return {
            "job-fast": {"job_id": "job-fast", "state": "succeeded" if polls["n"] >= 2 else "running", "exit_code": 0},
            "job-slow": {"job_id": "job-slow", "state": "running"},
        }

    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.01, hw_poller=poller)
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert fix_turns["n"] == 2
    assert runner.store.read_fix_tag("A") == FixTag.FIXED
    assert runner.store.read_recheck_tag("A") == ReviewTag.PASS


# ------------------------------------------------------------------ real subprocess e2e (Path 2 mid-turn auto-park!)


def test_real_subprocess_cli_auto_parks_blocking_turn_without_cancelling_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path 2 e2e: real fake `codex` CLI emits thread_id then blocks; runner auto-parks & resumes without cancelling."""
    fake_codex = tmp_path / "fake_codex"
    fake_codex.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys, time\n"
        "args = sys.argv[1:]\n"
        "prompt = sys.stdin.read()\n"
        "out_path = pathlib.Path(args[args.index('-o') + 1])\n"
        "is_resume = 'resume' in args\n"
        "assert os.environ.get('FAST_WORKER_DETACH_ON_INTERRUPT') == '1'\n"
        "if not is_resume:\n"
        "    print(json.dumps({'type': 'thread.started', 'thread_id': 'codex-thr-99'}), flush=True)\n"
        "    time.sleep(20)\n"
        "else:\n"
        "    assert 'codex-thr-99' in args\n"
        "    assert 'job-blocking-1' in prompt and 'BLOCKING_JOB_COMPLETE' in prompt\n"
        "    run_dir = pathlib.Path(os.environ['FAST_AGENT_HW_WAIT_FILE']).parents[4]\n"
        "    node_dir = run_dir / 'A'\n"
        "    node_dir.mkdir(parents=True, exist_ok=True)\n"
        "    (node_dir / 'verdict.json').write_text(json.dumps({\n"
        "        'node_id': 'A', 'tag': 'PROCEED', 'summary': 'resumed after blocking auto-park',\n"
        "        'hard_invariants_ok': True, 'negative_controls_passed': True\n"
        "    }))\n"
        "    out_path.write_text('PROCEED')\n"
        "    print(json.dumps({'type': 'thread.started', 'thread_id': 'codex-thr-99'}), flush=True)\n"
        "    print(json.dumps({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': 'PROCEED'}}), flush=True)\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)

    reconcile_calls: list[set[str]] = []
    monkeypatch.setattr(
        "fast_agent.runner.reconcile_jobs",
        lambda repo, owners, reason, pending=None: (reconcile_calls.append(set(owners)) or []),
    )

    m = _base_manifest(
        tmp_path,
        models={
            "executor": {"provider": "codex", "binary": str(fake_codex), "warm_resume": True, "timeout_s": 10, "max_retries": 0},
        },
        hw_park={"enabled": True, "poll_s": 0.05, "auto_park_after_s": 0.25, "max_wait_s": 10.0},
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "blocking gpu run", "review_enabled": False}],
    )
    spec = load_dag_spec(m, base_dir=tmp_path)
    polls = {"n": 0}
    events: list[dict[str, Any]] = []

    def active_probe(repo: Path, owner: str) -> list[dict[str, Any]]:
        return [{"job_id": "job-blocking-1", "label": "A-gpu", "state": "running"}]

    def poller(repo: Path, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        polls["n"] += 1
        st = "succeeded" if polls["n"] >= 2 else "running"
        return {jid: {"job_id": jid, "state": st, "exit_code": 0, "log_tail": "BLOCKING_JOB_COMPLETE"} for jid in job_ids}

    def outcome_fetcher(repo: Path, jid: str, st: dict[str, Any] | None, tail: int) -> dict[str, Any]:
        return {
            "job_id": jid,
            "label": "A-gpu",
            "state": "succeeded",
            "exit_code": 0,
            "node_id": "m5",
            "elapsed_s": 1.2,
            "peak_phys_gb": 15.1,
            "swap_delta_mib": 0.0,
            "error": None,
            "log_tail": "BLOCKING_JOB_COMPLETE",
        }

    runner = DagRunner(
        spec,
        poll_interval_s=0.02,
        event_sink=events.append,
        hw_poller=poller,
        hw_active_probe=active_probe,
        hw_outcome_fetcher=outcome_fetcher,
    )
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert runner.store.read_exec_tag("A") == ExecTag.PROCEED
    parked = [e for e in events if e.get("kind") == "HW_PARKED"]
    assert len(parked) == 1 and parked[0]["interrupted_blocking"] is True
    # Mid-turn auto-park did NOT reconcile/cancel the turn's owner! Only the final run-end sweep ran.
    assert len(reconcile_calls) == 1


# ------------------------------------------------------------------ workflow DI (AsyncAgentBackend) e2e


def test_workflow_di_async_agent_submit_and_park_reuses_exact_warm_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AsyncAgentBackend submits via hw_wait_file, yields cleanly (0 handle eviction), and resumes same handle."""

    class _FakeHostAgent:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.conversation_id = "wf-conv-1"
            self.calls: list[str] = []

        async def __call__(self, prompt: str, schema: Any) -> str:
            self.calls.append(prompt)
            if len(self.calls) == 1:
                assert "FAST_AGENT_HW_WAIT_FILE=" in prompt
                # Extract wait file path directly from injected workflow prompt header!
                marker = "FAST_AGENT_HW_WAIT_FILE="
                tail = prompt.split(marker, 1)[1]
                wait_path = Path(tail.split()[0].strip("`"))
                hw.record_hw_wait_jobs(wait_path, [{"job_id": "job-wf-1", "label": "N1-m4"}], owner="fa-wf")
                return "Submitted job-wf-1 and yielding."
            assert "job-wf-1" in prompt and "WF_GPU_OK" in prompt
            _write_verdict(tmp_path / "run" / "N1", "N1", "PROCEED", "workflow DI resumed cleanly")
            return "PROCEED"

    created: list[_FakeHostAgent] = []

    def _factory(**kwargs: Any) -> _FakeHostAgent:
        a = _FakeHostAgent(**kwargs)
        created.append(a)
        return a

    polls = {"n": 0}
    monkeypatch.setattr(
        "fast_agent.runner.poll_hw_jobs",
        lambda repo, jids: (
            polls.__setitem__("n", polls["n"] + 1)
            or {j: {"job_id": j, "state": "succeeded" if polls["n"] >= 2 else "running", "exit_code": 0} for j in jids}
        ),
    )
    monkeypatch.setattr(
        "fast_agent.runner.fetch_hw_job_outcome",
        lambda repo, jid, status_job=None, log_tail_bytes=4096: {
            "job_id": jid,
            "label": "N1-m4",
            "state": "succeeded",
            "exit_code": 0,
            "node_id": "m4pro",
            "elapsed_s": 2.5,
            "peak_phys_gb": 22.1,
            "swap_delta_mib": 0.0,
            "error": None,
            "log_tail": "WF_GPU_OK",
        },
    )
    monkeypatch.setattr("fast_agent.runner.reconcile_jobs", lambda *a, **kw: [])

    m = _base_manifest(
        tmp_path,
        models={"executor": {"provider": "agy", "model": "inherit", "warm_resume": True, "max_retries": 0}},
        lanes=[{"id": "L0", "nodes": ["N1"]}],
        nodes=[{"id": "N1", "lane": "L0", "prompt_text": "run on M4", "review_enabled": False}],
    )
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(m, indent=2), encoding="utf-8")

    summary = asyncio.run(
        run_dag_in_workflow(
            mpath,
            agent_factory=_factory,
            poll_interval_s=0.01,
            retry_backoff_base_s=0.01,
        )
    )
    assert summary.ok is True
    assert len(created) == 1
    assert len(created[0].calls) == 2
    assert BeaconStore(tmp_path / "run").read_exec_tag("N1") == ExecTag.PROCEED


# ------------------------------------------------------------------ Round-1 blind review regression coverage


def test_prompt_hw_park_scoping_across_roles(tmp_path: Path) -> None:
    """Read-only plan/review prompts never receive Hardware Auto-Park or fix.json guidance; steal references steal.json."""
    m = _base_manifest(
        tmp_path,
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "do A"}],
    )
    spec = load_dag_spec(m, base_dir=tmp_path)
    lane = spec.lane_by_id["L0"]
    node = spec.node_by_id["A"]

    plan_p = prompts.build_planner_prompt(spec, lane, node, upstream_tags={}, is_warm=False)
    rev_p = prompts.build_review_prompt(spec, lane, node, exec_tag="PROCEED", pre_audit={}, round_label="1", is_warm=False)
    confirm_p = prompts.build_fresh_confirm_prompt(spec, lane, node, exec_tag="PROCEED", pre_audit={})
    exec_p = prompts.build_exec_prompt(spec, lane, node, is_warm=False, dep_tags={})
    fix_p = prompts.build_fixer_prompt(spec, lane, node, fix_round=1, is_warm=True, same_agent=True)
    steal_p = prompts.build_steal_prompt(spec, lane, node, exec_tag="PROCEED", review_tag="PASS", fix_tag="", is_warm=False)

    for ro_prompt in (plan_p, rev_p, confirm_p):
        assert "Hardware Auto-Park" not in ro_prompt and "without writing `fix.json`" not in ro_prompt
        assert "Cluster routing & sizing:" not in ro_prompt
        assert "--sync bundle" not in ro_prompt
    assert "Hardware Auto-Park" in exec_p and "verdict.json" in exec_p
    assert "Hardware Auto-Park" in fix_p and "fix.json" in fix_p
    assert "Hardware Auto-Park" in steal_p and "steal.json" in steal_p and "without writing `fix.json`" not in steal_p

    # Exec and fixer prompts carry cluster routing, Lean mem-heavy, --mem-gb, est_sec_auto, and ANE timeout guardrails
    # under both hw_park=True and hw_park=False (fs-daog); steal gets only the scoped pure-CPU spill hint.
    m_no_park = _base_manifest(
        tmp_path,
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "do A"}],
        hw_park=False,
    )
    np_spec = load_dag_spec(m_no_park, base_dir=tmp_path)
    np_lane = np_spec.lane_by_id["L0"]
    np_node = np_spec.node_by_id["A"]
    np_exec_p = prompts.build_exec_prompt(np_spec, np_lane, np_node, is_warm=False, dep_tags={})
    np_fix_p = prompts.build_fixer_prompt(np_spec, np_lane, np_node, fix_round=1, is_warm=False)
    np_steal_p = prompts.build_steal_prompt(
        np_spec, np_lane, np_node, exec_tag="PROCEED", review_tag="PASS", fix_tag="", is_warm=False
    )
    for rendered in (exec_p, fix_p, np_exec_p, np_fix_p):
        assert "--sync bundle" in rendered
        assert "--prefer chip=M5" in rendered
        assert "--sync bundle --require gpu_family=Apple10" in rendered
        assert "--extra-fw-arg" in rendered
        assert "fast-worker run --profile mem-heavy" in rendered
        assert "--mem-gb" in rendered
        assert "est_sec_auto" in rendered
        assert "--timeout-sec >= 180" in rendered
    assert "Hardware Auto-Park" not in np_steal_p and "## Hardware Priority" in np_steal_p
    for s_prompt in (steal_p, np_steal_p):
        assert "--sync bundle" in s_prompt
        assert "Cluster routing & sizing:" not in s_prompt


def test_hw_validation_cli_injection_wait_mode_and_env_stripping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard against CLI flag injection, NaN/inf/bool config, empty park_profiles, wait_mode overwrite, and env leakage."""
    m = _base_manifest(
        tmp_path,
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "do A"}],
    )
    # Reject NaN, inf, bool, non-list park_profiles; allow empty park_profiles=[] (threshold-only mode).
    for bad in (
        {"poll_s": float("nan")},
        {"max_wait_s": float("inf")},
        {"max_park_cycles": True},
        {"park_profiles": "gpu"},
        {"log_tail_bytes": -1},
    ):
        with pytest.raises(DagValidationError):
            load_dag_spec(dict(m, hw_park=bad), base_dir=tmp_path)

    spec_thresh = load_dag_spec(dict(m, hw_park={"park_profiles": [], "sync_threshold_s": 60}), base_dir=tmp_path)
    assert spec_thresh.hw_park.park_profiles == ()
    assert hw.should_park_hw_job(profile="gpu", est_sec=10, park_profiles=(), sync_threshold_s=60) is False
    assert hw.should_park_hw_job(profile="gpu", est_sec=61, park_profiles=(), sync_threshold_s=60) is True

    # CLI option injection / traversal IDs rejected in record_hw_wait_jobs and hw-wait CLI.
    wf = tmp_path / "wait.json"
    for bad_id in ("-x", "--url=http://evil", "../escape", "job\nid", ""):
        with pytest.raises(ValueError, match="Invalid fast-worker job record"):
            hw.record_hw_wait_jobs(wf, [{"job_id": bad_id}])
        assert cli.main(["hw-wait", "--wait-file", str(wf), "--", bad_id]) == 1

    # Preserves existing wait_mode='any' when subsequent sibling submit omits wait_mode (wait_mode=None).
    hw.record_hw_wait_jobs(wf, [{"job_id": "job-1"}], wait_mode="any", owner="fa-o1")
    doc = hw.record_hw_wait_jobs(wf, [{"job_id": "job-2"}], wait_mode=None, owner="fa-o1")
    assert doc["wait_mode"] == "any"
    assert [j["job_id"] for j in doc["jobs"]] == ["job-1", "job-2"]

    # Ambient FAST_AGENT_HW_* env vars are stripped when hw_wait_file is None (e.g. --no-hw-park or read-only review).
    monkeypatch.setenv("FAST_AGENT_HW_PARK", "1")
    monkeypatch.setenv("FAST_AGENT_HW_WAIT_FILE", "/tmp/stale-wait.json")
    monkeypatch.setenv("FAST_AGENT_HW_PARK_PROFILES", "gpu,bench")
    monkeypatch.setenv("FAST_AGENT_HW_SYNC_THRESHOLD_S", "30")
    monkeypatch.setenv("FAST_WORKER_DETACH_ON_INTERRUPT", "1")
    req = ProviderRequest(
        node_id="A",
        lane_id="L0",
        role="review",
        role_config=RoleConfig(provider=ProviderKind.CODEX, model="gpt-6.3-astra", mode=PermissionMode.READ_ONLY),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "A",
        prompt_text="review",
        log_file=tmp_path / "run" / "A" / "review.log",
        timeout_s=60,
        worker_owner="fa-o1",
        hw_wait_file=None,
    )
    env = provider_environment(None, os.environ, req.worker_owner, extra_env=hw_park_environment(req))
    for k in (
        "FAST_AGENT_HW_PARK",
        "FAST_AGENT_HW_WAIT_FILE",
        "FAST_AGENT_HW_PARK_PROFILES",
        "FAST_AGENT_HW_SYNC_THRESHOLD_S",
        "FAST_WORKER_DETACH_ON_INTERRUPT",
    ):
        assert k not in env

    # Non-ASCII path stays valid UTF-8 TOML in build_codex_command (ensure_ascii=False).
    uni_wait = tmp_path / "café" / "wait.json"
    req_uni = ProviderRequest(
        node_id="A",
        lane_id="L0",
        role="exec",
        role_config=RoleConfig(provider=ProviderKind.CODEX, model="gpt-6.3-astra", mode=PermissionMode.BYPASS),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "A",
        prompt_text="exec",
        log_file=tmp_path / "run" / "A" / "exec.log",
        timeout_s=60,
        worker_owner="fa-o1",
        hw_wait_file=uni_wait,
    )
    cmd = build_codex_command(req_uni, binary=Path("/usr/local/bin/codex"), final_out_path=tmp_path / "out.txt")
    c_args = [cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == "-c"]
    assert f'shell_environment_policy.set.FAST_AGENT_HW_WAIT_FILE="{uni_wait}"' in c_args


def test_fetch_hw_job_outcome_real_schema_embedded_receipt_and_bounded_log_tail(tmp_path: Path) -> None:
    """Verify real fast-worker JobRecord/JobReceipt keys, embedded receipt reuse, CLI argv parity, and O(1) log tail."""
    fw_bin = tmp_path / ".venv" / "bin" / "fast-worker"
    fw_bin.parent.mkdir(parents=True, exist_ok=True)
    calls_file = tmp_path / "fw_outcome_calls.jsonl"
    fw_bin.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"logp = pathlib.Path({str(calls_file)!r})\n"
        "args = sys.argv[1:]\n"
        "with logp.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(args) + '\\n')\n"
        "assert '--' not in args, f'fast-worker rejects -- for non-submit/run subcommands: {args!r}'\n"
        "if args[0] == 'receipt':\n"
        "    print(json.dumps({'state': 'failed', 'exit_code': 137, 'node_id': 'm5', 'duration_sec': 42.5, 'peak_phys_footprint_mib': 24576, 'swap_delta_mib': 128.0, 'failure_reason': 'oom_guard'}))\n"
        "    sys.exit(0)\n"
        "if args[0] == 'logs':\n"
        "    for i in range(4000):\n"
        "        print(f'line-{i:04d}-' + ('x' * 40))\n"
        "    print('FINAL_MARKER_OK')\n"
        "    sys.exit(0)\n",
        encoding="utf-8",
    )
    fw_bin.chmod(0o755)

    # 1) Embedded receipt inside status_job avoids redundant `fast-worker receipt` subprocess call.
    out_emb = hw.fetch_hw_job_outcome(
        tmp_path,
        "job-emb-1",
        status_job={
            "job_id": "job-emb-1",
            "state": "succeeded",
            "exit_code": 0,
            "node_id": "m4pro",
            "spec": {"label": "E07-m4"},
            "receipt": {
                "duration_sec": 19.2,
                "peak_phys_footprint_mib": 16384.0,
                "swap_delta_mib": 0.0,
            },
        },
        log_tail_bytes=512,
    )
    assert out_emb["label"] == "E07-m4"
    assert out_emb["node_id"] == "m4pro"
    assert out_emb["elapsed_s"] == 19.2
    assert out_emb["peak_phys_gb"] == 16.0
    assert out_emb["swap_delta_mib"] == 0.0
    assert "FINAL_MARKER_OK" in out_emb["log_tail"]
    assert "truncated" in out_emb["log_tail"]
    assert len(out_emb["log_tail"]) < 700

    calls_1 = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines()]
    assert calls_1 == [["logs", "--limit", "65536", "job-emb-1"]]  # receipt CLI was skipped!

    # 2) Without embedded receipt, fetches `fast-worker receipt --json <job_id>` and maps peak_phys_footprint_mib + failure_reason.
    out_cli = hw.fetch_hw_job_outcome(tmp_path, "job-cli-2", status_job={"state": "failed"}, log_tail_bytes=0)
    assert out_cli["exit_code"] == 137
    assert out_cli["node_id"] == "m5"
    assert out_cli["peak_phys_gb"] == 24.0
    assert out_cli["swap_delta_mib"] == 128.0
    assert out_cli["error"] == "oom_guard"

    # 3) Leading-dash job_id is still rejected by `_valid_job_id` without needing `--`.
    calls_before = len(calls_file.read_text(encoding="utf-8").splitlines())
    out_bad = hw.fetch_hw_job_outcome(tmp_path, "--bad-flag", status_job={"state": "failed"}, log_tail_bytes=256)
    assert out_bad["log_tail"] == ""
    assert len(calls_file.read_text(encoding="utf-8").splitlines()) == calls_before

    # 4) Verify every captured CLI argv parses cleanly through the real `fast-worker` CLI parser (when installed).
    all_calls = [json.loads(line) for line in calls_file.read_text(encoding="utf-8").splitlines()]
    assert all_calls == [
        ["logs", "--limit", "65536", "job-emb-1"],
        ["receipt", "--json", "job-cli-2"],
    ]
    fw_cli = pytest.importorskip("fast_worker.cli")
    parser = fw_cli.build_parser()
    for argv in all_calls:
        cli_argv, passthrough = fw_cli._split_passthrough_argv(argv)
        assert passthrough is None, f"Unexpected '--' passthrough in {argv!r}"
        parsed = parser.parse_args(cli_argv)
        assert parsed.command == argv[0]
        assert parsed.job_id == argv[-1]


def test_hw_wait_timeout_park_limit_and_vanished_job_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover HW_WAIT_TIMEOUT, HW_PARK_LIMIT_REACHED (non-retryable), and vanished/GC'd job state='missing'."""
    cancelled: list[str] = []
    monkeypatch.setattr(
        "fast_agent.runner.reconcile_jobs",
        lambda repo, owners, reason, pending=None: (cancelled.extend(sorted(owners)) or ["job-x"]),
    )

    # 1) HW_WAIT_TIMEOUT cancels parked jobs and fails cleanly.
    t1, t2, t3 = tmp_path / "t1", tmp_path / "t2", tmp_path / "t3"
    for d in (t1, t2, t3):
        d.mkdir(parents=True, exist_ok=True)
    m1 = _base_manifest(
        t1,
        hw_park={"enabled": True, "poll_s": 0.01, "max_wait_s": 0.08, "max_park_cycles": 4},
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "hang", "review_enabled": False}],
    )
    events1: list[dict[str, Any]] = []

    def h_timeout(req: ProviderRequest) -> ProviderResult:
        assert req.hw_wait_file is not None
        hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-stuck"}], owner=req.worker_owner)
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s1", final_text="park")

    r1 = DagRunner(
        load_dag_spec(m1, base_dir=tmp_path / "t1"),
        backend=MockProviderBackend(h_timeout),
        poll_interval_s=0.01,
        event_sink=events1.append,
        hw_poller=lambda repo, jids: {j: {"job_id": j, "state": "running"} for j in jids},
    )
    s1 = r1.run(install_signals=False)
    assert s1.ok is False
    assert any(e.get("kind") == "HW_WAIT_TIMEOUT" for e in events1)
    assert hw.worker_owner(r1.store.run_id, "A", "exec") in cancelled

    # 2) HW_PARK_LIMIT_REACHED cancels extra parked jobs and does NOT loop max_retries!
    cancelled.clear()
    m2 = _base_manifest(
        tmp_path / "t2",
        models={"executor": {"provider": "mock", "model": "mock-exec", "warm_resume": True, "max_retries": 2}},
        hw_park={"enabled": True, "poll_s": 0.01, "max_wait_s": 5.0, "max_park_cycles": 1},
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "loop park", "review_enabled": False}],
    )
    events2: list[dict[str, Any]] = []
    calls2 = {"n": 0}

    def h_limit(req: ProviderRequest) -> ProviderResult:
        calls2["n"] += 1
        if calls2["n"] == 1:
            assert req.hw_wait_file is not None
            hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-cyc-1"}], owner=req.worker_owner)
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s2", final_text="park 1")
        # Once max_park_cycles is reached, FAST_AGENT_HW_PARK is stripped (req.hw_wait_file is None);
        # if the agent still submits raw fast-worker jobs anyway, runner emits HW_PARK_LIMIT_REACHED & cancels!
        assert req.hw_wait_file is None
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s2", final_text="raw submit past limit")

    r2 = DagRunner(
        load_dag_spec(m2, base_dir=t2),
        backend=MockProviderBackend(h_limit),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.01,
        event_sink=events2.append,
        hw_poller=lambda repo, jids: {j: {"job_id": j, "state": "succeeded", "exit_code": 0} for j in jids},
        hw_active_probe=lambda repo, own: [{"job_id": "job-cyc-2", "state": "running"}] if calls2["n"] >= 2 else [],
    )
    s2 = r2.run(install_signals=False)
    assert s2.ok is False
    assert calls2["n"] == 2  # Turn 1 (park cycle 1) + Turn 2 (hits limit -> non-retryable stop!)
    assert any(e.get("kind") == "HW_PARK_LIMIT_REACHED" for e in events2)
    assert hw.worker_owner(r2.store.run_id, "A", "exec") in cancelled

    # 3) Vanished / GC'd job reports state='missing' instead of stale 'running'.
    m3 = _base_manifest(
        tmp_path / "t3",
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "gc job", "review_enabled": False}],
    )
    calls3: list[ProviderRequest] = []

    def h_vanish(req: ProviderRequest) -> ProviderResult:
        calls3.append(req)
        if len(calls3) == 1:
            assert req.hw_wait_file is not None
            hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-gc"}], owner=req.worker_owner)
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s3", final_text="park")
        assert "state=`missing`" in req.prompt_text
        assert "no longer present" in req.prompt_text
        _write_verdict(req.node_dir, "A", "PROCEED", "handled missing job")
        return ProviderResult(rc=0, elapsed_s=0.01, resumed=True, session_id="s3", final_text="PROCEED")

    polls3 = {"n": 0}

    def p_vanish(repo: Path, jids: list[str]) -> dict[str, dict[str, Any]]:
        polls3["n"] += 1
        return {"job-gc": {"job_id": "job-gc", "state": "running"}} if polls3["n"] == 1 else {}

    r3 = DagRunner(
        load_dag_spec(m3, base_dir=tmp_path / "t3"),
        backend=MockProviderBackend(h_vanish),
        poll_interval_s=0.01,
        hw_poller=p_vanish,
    )
    s3 = r3.run(install_signals=False)
    assert s3.ok is True and len(calls3) == 2


def test_turn2_stale_resume_and_transient_retry_preserve_hw_resume_prompt_on_exec_and_fix(tmp_path: Path) -> None:
    """Turn-2 stale_resume/transient retries keep hw_resume_prompt, avoid archiving Turn-1 files, and don't break fix_inputs."""
    m = _base_manifest(
        tmp_path,
        models={
            "executor": {"provider": "mock", "model": "mock-exec", "warm_resume": True, "max_retries": 2},
            "reviewer": {"provider": "mock", "model": "mock-rev", "warm_resume": True, "max_retries": 0},
        },
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "EXEC_BASE_PROMPT", "review_enabled": True, "fix_enabled": True}],
    )
    spec = load_dag_spec(m, base_dir=tmp_path)
    exec_calls: list[ProviderRequest] = []
    fix_calls: list[ProviderRequest] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            exec_calls.append(req)
            if len(exec_calls) == 1:
                (req.node_dir / "turn1_script.py").write_text("print(1)\n", encoding="utf-8")
                assert req.hw_wait_file is not None
                hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-e1"}], owner=req.worker_owner)
                return ProviderResult(rc=0, elapsed_s=0.01, session_id="sess-e1", final_text="parked")
            if len(exec_calls) == 2:
                # Simulate stale_resume failure on Turn 2 (resumed=True, rc=1, no session_id, fast failure)!
                assert req.resume_session == "sess-e1"
                return ProviderResult(rc=1, elapsed_s=0.01, resumed=True, session_id=None, stderr_tail="session expired")
            # Retry Turn 2 cold fallback: MUST have both EXEC_BASE_PROMPT AND job-e1 receipt, and keep turn1_script.py!
            assert req.resume_session is None
            assert "EXEC_BASE_PROMPT" in req.prompt_text
            assert "job-e1" in req.prompt_text and "EXEC_RECEIPT_OK" in req.prompt_text
            assert (req.node_dir / "turn1_script.py").is_file()
            _write_verdict(req.node_dir, "A", "PROCEED", "recovered Turn 2")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="sess-e2", final_text="PROCEED")

        if req.role == "review":
            payload = {"node_id": "A", "round": "1", "verdict": "NEEDS_FIX", "summary": "rerun", "p0_blockers": ["rerun"], "rerun_required": True}
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-rev", final_text=f"```json\n{json.dumps(payload)}\n```")

        if req.role == "fix":
            fix_calls.append(req)
            if len(fix_calls) == 1:
                assert req.hw_wait_file is not None
                hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-f1"}], owner=req.worker_owner)
                return ProviderResult(rc=0, elapsed_s=0.01, session_id="sess-e2", final_text="parked fix")
            if len(fix_calls) == 2:
                # Transient error on fix Turn 2 must NOT crash fix_inputs or drop job-f1 receipt!
                return ProviderResult(rc=1, elapsed_s=0.01, resumed=True, session_id="sess-e2", stderr_tail="HTTP 429 rate limit")
            assert "job-f1" in req.prompt_text and "FIX_RECEIPT_OK" in req.prompt_text
            _write_verdict(req.node_dir, "A", "PROCEED", "fixed after retry")
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "A", "status": "FIXED", "summary": "ok", "rerun_executed": True, "new_verdict_tag": "PROCEED"}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=True, session_id="sess-e2", final_text="FIXED")

        payload = {"node_id": "A", "round": "2", "verdict": "PASS", "summary": "clean", "inspection_anchors": ["verdict.json"]}
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-rev", final_text=f"```json\n{json.dumps(payload)}\n```")

    def poller(repo: Path, jids: list[str]) -> dict[str, dict[str, Any]]:
        return {
            j: {
                "job_id": j,
                "state": "succeeded",
                "exit_code": 0,
                "log_tail": "EXEC_RECEIPT_OK" if j == "job-e1" else "FIX_RECEIPT_OK",
            }
            for j in jids
        }

    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.01, retry_backoff_base_s=0.01, hw_poller=poller)
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert len(exec_calls) == 3 and len(fix_calls) == 3
    assert runner.store.read_recheck_tag("A") == ReviewTag.PASS


def test_steal_waiting_hw_terminal_output_guard_stale_wait_cleanup_and_resume_no_hw_park(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover steal WAITING_HW, terminal-output guard skipping redundant park, stale wait cleanup, and resume --no-hw-park."""
    # 1) Steal role WAITING_HW + Exec terminal-output guard (writes verdict.json AND wait file -> no extra park turn!).
    s1_dir, s2_dir = tmp_path / "s1", tmp_path / "s2"
    s1_dir.mkdir(parents=True, exist_ok=True)
    s2_dir.mkdir(parents=True, exist_ok=True)
    m = _base_manifest(
        s1_dir,
        models={
            "executor": {"provider": "mock", "model": "mock-exec", "warm_resume": True, "max_retries": 0},
            "stealer": {"provider": "mock", "model": "mock-steal", "warm_resume": True, "max_retries": 0},
        },
        steal={"enabled": True, "on": ["PROCEED"], "create_tickets": False, "max_concurrent": 1},
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "do A", "review_enabled": False, "steal_enabled": True}],
    )
    exec_n = {"n": 0}
    steal_n = {"n": 0}

    def h_steal(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            exec_n["n"] += 1
            assert req.hw_wait_file is not None
            hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-already-done"}], owner=req.worker_owner)
            _write_verdict(req.node_dir, "A", "PROCEED", "finished inline despite wait file")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="PROCEED")
        steal_n["n"] += 1
        if steal_n["n"] == 1:
            assert req.hw_wait_file is not None
            hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-steal-1"}], owner=req.worker_owner)
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-steal", final_text="submitted steal probe")
        assert "job-steal-1" in req.prompt_text and "STEAL_OK" in req.prompt_text
        steal_dir = req.node_dir / "steal"
        steal_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "node_id": "A",
            "verdict": "HARVESTED",
            "summary": "found lead",
            "juice": [{"title": "reuse cache", "verdict": "PROMOTE", "evidence": "STEAL_OK"}],
            "proposed_tickets": [],
        }
        atomic_write_text(steal_dir / "steal.json", json.dumps(payload))
        atomic_write_text(steal_dir / "steal.md", "# Steal\n")
        return ProviderResult(rc=0, elapsed_s=0.01, resumed=True, session_id="s-steal", final_text=f"```json\n{json.dumps(payload)}\n```")

    r1 = DagRunner(
        load_dag_spec(m, base_dir=tmp_path / "s1"),
        backend=MockProviderBackend(h_steal),
        poll_interval_s=0.01,
        hw_poller=lambda repo, jids: {j: {"job_id": j, "state": "succeeded", "exit_code": 0, "log_tail": "STEAL_OK"} for j in jids},
    )
    sum1 = r1.run(install_signals=False)
    assert sum1.ok is True
    assert exec_n["n"] == 1  # Terminal verdict.json skipped redundant park!
    assert steal_n["n"] == 2
    assert r1.store.read_steal_tag("A") == StealTag.HARVESTED

    # 2) Failed Turn 1 cleans up stale hw_wait_file so a retry never inherits dead wait state.
    s_fail = tmp_path / "s_fail"
    s_fail.mkdir(parents=True, exist_ok=True)
    m_fail = _base_manifest(
        s_fail,
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "crash after writing wait", "review_enabled": False}],
    )
    spec_fail = load_dag_spec(m_fail, base_dir=s_fail)

    def h_fail(req: ProviderRequest) -> ProviderResult:
        assert req.hw_wait_file is not None
        hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-dead"}], owner=req.worker_owner)
        return ProviderResult(rc=1, elapsed_s=0.01, stderr_tail="crashed after submit")

    r_fail = DagRunner(spec_fail, backend=MockProviderBackend(h_fail), poll_interval_s=0.01)
    assert r_fail.run(install_signals=False).ok is False
    assert not r_fail._hw_wait_file(spec_fail.node_by_id["A"], "exec").exists()

    # 3) resume --no-hw-park cancels abandoned WAITING_HW jobs and clears stale wait files.
    cancelled: list[str] = []
    monkeypatch.setattr(
        "fast_agent.runner.reconcile_jobs",
        lambda repo, owners, reason, pending=None: (cancelled.extend(sorted(owners)) or []),
    )
    m2 = _base_manifest(
        tmp_path / "s2",
        lanes=[{"id": "L0", "nodes": ["A"]}],
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "detach then disable", "review_enabled": False}],
    )
    spec_on = load_dag_spec(m2, base_dir=tmp_path / "s2")
    r_on: DagRunner | None = None

    def h_detach(req: ProviderRequest) -> ProviderResult:
        if req.hw_wait_file is not None:
            hw.record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-abandoned"}], owner=req.worker_owner)
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-on", final_text="parked")
        _write_verdict(req.node_dir, "A", "PROCEED", "re-ran synchronously with --no-hw-park")
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-off", final_text="PROCEED")

    r_on = DagRunner(
        spec_on,
        backend=MockProviderBackend(h_detach),
        poll_interval_s=0.01,
        event_sink=lambda e: r_on.store.request_pause(detach=True, reason="detach") if (e.get("kind") == "HW_PARKED" and r_on) else None,
        hw_poller=lambda repo, jids: {j: {"job_id": j, "state": "running"} for j in jids},
    )
    assert r_on.run(install_signals=False).paused is True
    assert r_on.store.read_exec_tag("A", allow_override=False) == ExecTag.WAITING_HW
    assert cancelled == []

    spec_off = load_dag_spec(dict(m2, hw_park={"enabled": False}), base_dir=tmp_path / "s2")
    r_off = DagRunner(spec_off, backend=MockProviderBackend(h_detach), poll_interval_s=0.01)
    assert r_off.run(resume=True, install_signals=False).ok is True
    assert hw.worker_owner(r_on.store.run_id, "A", "exec") in cancelled
    assert not r_off._hw_wait_file(spec_off.node_by_id["A"], "exec").exists()


def test_workflow_di_handle_isolation_and_process_restart_cold_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify AsyncAgentBackend isolates fix_with='fixer' + forked lanes AND falls back to full prompt on process-restart resume."""

    class _FakeHostAgent:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            # Forked lane L1 intentionally omits conversation_id to test synthetic per-handle CID nonce isolation!
            if not str(kwargs.get("role", "")).startswith("L1 "):
                self.conversation_id = f"wf-conv-{len(all_agents) + 1}"
            self.calls: list[str] = []

        async def __call__(self, prompt: str, schema: Any) -> str:
            self.calls.append(prompt)
            role = self.kwargs.get("role", "")
            if "BASE_TASK_N1" in prompt and "job-wf-persist" not in prompt and "review" not in role and "fix" not in role:
                marker = "FAST_AGENT_HW_WAIT_FILE="
                tail = prompt.split(marker, 1)[1]
                wait_path = Path(tail.split()[0].strip("`'\""))
                hw.record_hw_wait_jobs(wait_path, [{"job_id": "job-wf-persist"}], owner="fa-wf")
                return "Submitted job-wf-persist."
            if "job-wf-persist" in prompt:
                # Fresh backend after process restart MUST receive BOTH BASE_TASK_N1 and job-wf-persist!
                assert "BASE_TASK_N1" in prompt and "WF_RESTART_OK" in prompt
                _write_verdict(tmp_path / "run" / "N1", "N1", "PROCEED", "cold fallback after restart")
                return "PROCEED"
            if "review" in role or "recheck" in role:
                if len(self.calls) == 1:
                    payload = {"node_id": "N1", "round": "1", "verdict": "NEEDS_FIX", "summary": "fix me", "p0_blockers": ["fix"]}
                else:
                    payload = {"node_id": "N1", "round": "2", "verdict": "PASS", "summary": "clean", "inspection_anchors": ["verdict.json"]}
                return f"```json\n{json.dumps(payload)}\n```"
            if "fix" in role:
                _write_verdict(tmp_path / "run" / "N1", "N1", "PROCEED", "fixed by independent fixer")
                atomic_write_text(
                    tmp_path / "run" / "N1" / "fix.json",
                    json.dumps({"node_id": "N1", "status": "FIXED", "summary": "fixed", "rerun_executed": False, "new_verdict_tag": "PROCEED"}),
                )
                return "FIXED"
            if "FORK_TASK_N2" in prompt and "job-wf-fork" not in prompt:
                marker = "FAST_AGENT_HW_WAIT_FILE="
                tail = prompt.split(marker, 1)[1]
                wait_path = Path(tail.split()[0].strip("`'\""))
                hw.record_hw_wait_jobs(wait_path, [{"job_id": "job-wf-fork"}], owner="fa-wf-fork")
                return "Submitted forked job-wf-fork."
            assert "FORK_TASK_N2" in prompt and "job-wf-fork" in prompt
            _write_verdict(tmp_path / "run" / "N2", "N2", "PROCEED", "forked lane resumed without CID collision")
            return "PROCEED"

    all_agents: list[_FakeHostAgent] = []

    def _factory(**kwargs: Any) -> _FakeHostAgent:
        a = _FakeHostAgent(**kwargs)
        all_agents.append(a)
        return a

    job_state = {"state": "running"}
    monkeypatch.setattr(
        "fast_agent.runner.poll_hw_jobs",
        lambda repo, jids: {j: {"job_id": j, "state": job_state["state"], "exit_code": 0} for j in jids},
    )
    monkeypatch.setattr(
        "fast_agent.runner.fetch_hw_job_outcome",
        lambda repo, jid, status_job=None, log_tail_bytes=4096: {
            "job_id": jid,
            "label": "N1-m4",
            "state": "succeeded",
            "exit_code": 0,
            "node_id": "m4pro",
            "elapsed_s": 1.0,
            "peak_phys_gb": 10.0,
            "swap_delta_mib": 0.0,
            "error": None,
            "log_tail": "WF_RESTART_OK",
        },
    )
    monkeypatch.setattr("fast_agent.runner.reconcile_jobs", lambda *a, **kw: [])

    m = _base_manifest(
        tmp_path,
        fix_with="fixer",
        models={
            "executor": {"provider": "agy", "model": "inherit", "warm_resume": True, "max_retries": 0},
            "reviewer": {"provider": "agy", "model": "inherit", "warm_resume": True, "max_retries": 0},
            "fixer": {"provider": "agy", "model": "inherit", "warm_resume": True, "max_retries": 0},
        },
        lanes=[
            {"id": "L0", "nodes": ["N1"]},
            {"id": "L1", "nodes": ["N2"], "fork_from": "11111111-1111-1111-1111-111111111111"},
        ],
        nodes=[
            {"id": "N1", "lane": "L0", "prompt_text": "BASE_TASK_N1", "review_enabled": True, "fix_enabled": True},
            {
                "id": "N2",
                "lane": "L1",
                "prompt_text": "FORK_TASK_N2",
                "hard_deps": ["N1"],
                "wait_review_of": ["N1"],
                "review_enabled": False,
            },
        ],
    )
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(m, indent=2), encoding="utf-8")

    # Run 1: N1 parks in WAITING_HW -> operator detaches on first poll!
    def _poll_and_detach(repo: Path, jids: list[str]) -> dict[str, dict[str, Any]]:
        BeaconStore(tmp_path / "run").request_pause(detach=True, reason="process restart test")
        return {j: {"job_id": j, "state": "running"} for j in jids}

    monkeypatch.setattr("fast_agent.runner.poll_hw_jobs", _poll_and_detach)
    s1 = asyncio.run(run_dag_in_workflow(mpath, agent_factory=_factory, poll_interval_s=0.01, retry_backoff_base_s=0.01))
    assert s1.paused is True
    assert len(all_agents) == 1  # N1 Turn 1 handle

    # Run 2: Process restart recovers N1; then forked N2 (with NO .conversation_id) parks and detaches!
    job_state["state"] = "succeeded"

    def _poll_run2(repo: Path, jids: list[str]) -> dict[str, dict[str, Any]]:
        if "job-wf-fork" in jids:
            BeaconStore(tmp_path / "run").request_pause(detach=True, reason="forked restart test")
            return {j: {"job_id": j, "state": "running"} for j in jids}
        return {j: {"job_id": j, "state": "succeeded", "exit_code": 0} for j in jids}

    monkeypatch.setattr("fast_agent.runner.poll_hw_jobs", _poll_run2)
    run2_start = len(all_agents)
    s2 = asyncio.run(
        run_dag_in_workflow(mpath, agent_factory=_factory, resume=True, poll_interval_s=0.01, retry_backoff_base_s=0.01)
    )
    assert s2.paused is True
    run2_agents = all_agents[run2_start:]
    # Distinct handles for: (1) N1 exec cold-fallback, (2) N1 reviewer (reused for review+recheck!), (3) N1 independent fixer, (4) N2 forked lane Turn 1!
    roles_created = [a.kwargs.get("role", "") for a in run2_agents]
    assert len(run2_agents) == 4, f"Expected 4 isolated handles (exec, review, fixer, forked L1), got {roles_created}"
    assert BeaconStore(tmp_path / "run").read_recheck_tag("N1") == ReviewTag.PASS

    # Run 3: Brand-new AsyncAgentBackend after forked-lane detach MUST mint a fresh synthetic CID (no claim_child collision!).
    monkeypatch.setattr(
        "fast_agent.runner.poll_hw_jobs",
        lambda repo, jids: {j: {"job_id": j, "state": "succeeded", "exit_code": 0} for j in jids},
    )
    s3 = asyncio.run(
        run_dag_in_workflow(mpath, agent_factory=_factory, resume=True, poll_interval_s=0.01, retry_backoff_base_s=0.01)
    )
    assert s3.ok is True
    assert BeaconStore(tmp_path / "run").read_exec_tag("N2") == ExecTag.PROCEED


def test_job_state_batches_require_explicit_absence(tmp_path, monkeypatch):
    from fast_agent.job_watch import WatchedStates

    calls = []
    monkeypatch.setattr(hw, "resolve_fast_worker_bin", lambda root: root / "fast-worker")

    def run(cmd, **kwargs):
        assert cmd[1:4] == ["job-states", "--json", "--wait-ms"]
        assert "--all" not in cmd
        calls.append(cmd[4:])
        jobs = [{"job_id": jid, "state": "queued"} for jid in cmd[5:]]
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"jobs": jobs, "missing": []}))

    monkeypatch.setattr(hw, "run_capture_in_group", run)
    ids = [f"job-{i}" for i in range(257)]
    assert len(hw.poll_hw_jobs(tmp_path, ids + ids)) == 257
    assert calls == [["0", *ids[:256]], ["0", ids[-1]]]
    assert isinstance(hw.poll_hw_jobs(tmp_path, ["a"]), WatchedStates)
    assert calls[-1] == ["2000", "a"]
    assert hw.poll_hw_jobs(tmp_path, ["--bad"]) is None
    for payload, expected in (
        ({"jobs": [], "missing": ["a"]}, {}),
        ({"jobs": [], "missing": []}, None),
        ({"jobs": [{"job_id": "a", "state": "unknown"}], "missing": []}, None),
        ({"jobs": [{"job_id": "a", "state": "queued"}], "missing": ["a"]}, None),
        ({"jobs": [], "missing": ["b"]}, None),
        ({"jobs": [], "missing": ["a", "a"]}, None),
        ({"jobs": []}, None),
    ):
        monkeypatch.setattr(hw, "run_capture_in_group",
                            lambda *a, **kw: subprocess.CompletedProcess([], 0, json.dumps(payload)))
        assert hw.poll_hw_jobs(tmp_path, ["a"]) == expected


def test_shared_watch_late_arrivals_and_separate_replies():
    from concurrent.futures import ThreadPoolExecutor
    from fast_agent.job_watch import JobWatch, WatchedStates

    watch = JobWatch()
    entered, release = threading.Event(), threading.Event()
    calls = []

    def lookup(ids):
        calls.append(set(ids))
        if len(calls) == 1:
            entered.set()
            assert release.wait(2)
        return WatchedStates({jid: {"state": "running"} for jid in ids})

    with ThreadPoolExecutor(3) as pool:
        first = pool.submit(watch.poll, ["x"], lookup)
        assert entered.wait(2)
        second = pool.submit(watch.poll, ["a", "b"], lookup)
        third = pool.submit(watch.poll, ["b", "c"], lookup)
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            with watch._cv:
                if len(watch._pending) == 2:
                    break
            time.sleep(0.005)
        release.set()
        assert set(first.result()) == {"x"}
        left, right = second.result(), third.result()
        assert set(left) == {"a", "b"} and set(right) == {"b", "c"}
        assert isinstance(left, WatchedStates)
        left["b"]["state"] = "mutated"
        assert right["b"]["state"] == "running"
        assert calls == [{"x"}, {"a", "b", "c"}]


def test_shared_watch_caps_jitter_and_resets_after_reconnect(monkeypatch):
    from fast_agent.job_watch import JobWatch

    watch = JobWatch()
    windows = []
    monkeypatch.setattr("fast_agent.job_watch.random.uniform",
                        lambda lo, hi: windows.append((lo, hi)) or hi)
    for cap in (1, 2, 4, 8, 16, 30, 30):
        watch._retry_at = 0
        assert watch.poll(["a"], lambda ids: None) is None
        assert windows[-1] == (cap / 2, cap)
        assert watch.poll(["b"], lambda ids: pytest.fail("cooldown bypassed")) is None
    watch._retry_at = 0
    assert watch.poll(["a"], lambda ids: {}) == {}
    assert watch.retry_delay() == 0
    watch.poll(["a"], lambda ids: None)
    assert windows[-1] == (0.5, 1)


def test_park_terminal_retention_and_external_detach_during_backoff(tmp_path, monkeypatch):
    from fast_agent.runner import DETACH

    manifest = _base_manifest(tmp_path, lanes=[{"id": "L", "nodes": ["A"]}],
                              nodes=[{"id": "A", "lane": "L", "prompt_text": "do A"}])
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    calls = []

    def poll(root, ids):
        calls.append(ids)
        return {jid: {"state": "running" if jid == "b" and len(calls) == 1 else "succeeded"}
                for jid in ids}

    runner = DagRunner(spec, hw_poller=poll,
                       hw_outcome_fetcher=lambda root, jid, job, size: dict(job, label=jid))
    wait_file = tmp_path / "wait.json"
    wait_file.write_text("{}")
    args = dict(node=spec.nodes[0], lane=spec.lanes[0], owner="test", role="exec", wait_file=wait_file,
                wait_state={"jobs": [{"job_id": "a", "label": "first"}, {"job_id": "b"}]})
    summary, _, timed_out = runner._await_hw_jobs(**args)
    assert not timed_out and summary[0]["label"] == "first"
    assert calls == [["a", "b"], ["b"]]

    external = BeaconStore(spec.run_dir, spec=spec)
    runner._hw_poller = None
    runner._hw_watch._retry_at = time.monotonic() + 30

    def request_pause(seconds):
        assert 0 < seconds <= 1
        external.request_pause(immediate=True, detach=True)

    monkeypatch.setattr(runner.store, "wait_for_change", request_pause)
    assert runner._await_hw_jobs(**args) == DETACH
    assert wait_file.exists()
