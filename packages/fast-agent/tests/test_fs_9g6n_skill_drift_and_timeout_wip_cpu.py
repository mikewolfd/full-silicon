"""Pure-CPU regression tests for fs-9g6n:
- Part A: `evidence.input_digest` decoupling from advisory SKILL.md edits on `--resume`
  (including parked WAITING_HW runs + SKILL_DRIFT_DETECTED audit notes + fail-closed task inputs).
- Part B: WIP-aware timeout continuation (runner + AsyncAgentBackend + detach/resume + stale-session
  alignment) and same-worktree review/fix vs downstream exec serialization (including soft_deps
  without wait_review_of, WT_DIR detection, cross-lane explicit worktree, and dirty-worktree notice).
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from fast_agent.beacons import BeaconStore, atomic_write_text, redact_home_paths
from fast_agent.cli import main as cli_main
from fast_agent.evidence import input_digest, skill_file_drift, skill_file_hashes
from fast_agent.hw import record_hw_wait_jobs
from fast_agent.models import (
    DagValidationError,
    EffortLevel,
    ExecTag,
    ProviderKind,
    ReviewTag,
    RoleConfig,
    load_dag_spec,
)
from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult
from fast_agent.runner import DagRunner
from fast_agent.workflow_bridge import AsyncAgentBackend, _read_agy_transcript_tail


def _run_with_timeout(runner: DagRunner, *, resume: bool = False, deadline_s: float = 20.0):
    box: dict[str, Any] = {}
    err: list[BaseException] = []

    def _target() -> None:
        try:
            box["summary"] = runner.run(resume=resume, install_signals=False)
        except BaseException as exc:  # pragma: no cover
            err.append(exc)

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(deadline_s)
    assert not t.is_alive(), "DagRunner.run() deadlocked"
    if err:
        raise err[0]
    return box["summary"]


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    (repo_dir / "module.py").write_text("def score():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "module.py"], cwd=str(repo_dir), check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "init",
        ],
        cwd=str(repo_dir),
        check=True,
    )


def _write_verdict(node_dir: Path, nid: str, tag: str = "PROCEED", summary: str = "ok") -> None:
    node_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        node_dir / "verdict.json",
        json.dumps(
            {
                "node_id": nid,
                "tag": tag,
                "summary": summary,
                "hard_invariants_ok": True,
                "negative_controls_passed": True,
            }
        ),
    )


def _review_json(nid: str, verdict: str = "PASS", summary: str = "reviewed") -> str:
    payload: dict[str, Any] = {
        "node_id": nid,
        "verdict": verdict,
        "summary": summary,
        "critical_errors": ["bug"] if verdict == "NEEDS_FIX" else [],
        "p0_blockers": ["bug"] if verdict == "NEEDS_FIX" else [],
        "inspection_anchors": ["verdict.json"],
    }
    return f"```json\n{json.dumps(payload)}\n```"


# ------------------------------------------------------------------ Part A: Skill-File Decoupling


def test_skill_md_edit_allows_resume_with_parked_waiting_hw_jobs_and_emits_drift_audit(tmp_path: Path) -> None:
    """Editing referenced lane/lens SKILL.md files on disk never blocks --resume of parked WAITING_HW jobs."""
    lane_skill = tmp_path / "skills" / "lane-skill" / "SKILL.md"
    lens_skill = tmp_path / "skills" / "rev-lens" / "SKILL.md"
    lane_skill.parent.mkdir(parents=True, exist_ok=True)
    lens_skill.parent.mkdir(parents=True, exist_ok=True)
    lane_skill.write_text("# Lane Skill v1\nInitial guidance.\n", encoding="utf-8")
    lens_skill.write_text("# Reviewer Lens v1\nInitial lens.\n", encoding="utf-8")

    prompt_file = tmp_path / "prompts" / "A.md"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text("# Task A\nSubmit hardware job and finalize verdict.\n", encoding="utf-8")

    manifest = {
        "name": "skill-drift-hw-park",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "warm_resume": True, "max_retries": 0, "skills": [], "lens_skills": []},
            "reviewer": {
                "provider": "mock",
                "warm_resume": True,
                "max_retries": 0,
                "skills": [],
                "lens_skills": [str(lens_skill)],
            },
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "hw_park": {"enabled": True, "poll_s": 0.01, "max_wait_s": 10.0},
        "lanes": [{"id": "L0", "nodes": ["A"], "skills": [str(lane_skill)]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_file": str(prompt_file), "review_enabled": True}],
    }
    spec1 = load_dag_spec(manifest, base_dir=tmp_path)
    digest_before = input_digest(spec1)
    skills_before = skill_file_hashes(spec1)
    assert str(lane_skill.resolve()) in skills_before
    assert str(lens_skill.resolve()) in skills_before

    # Run 1: Node A submits a fast-worker job, parks in WAITING_HW, and detaches.
    turn_calls: list[str] = []

    def handler_run1(req: ProviderRequest) -> ProviderResult:
        turn_calls.append(f"r1:{req.role}")
        assert req.hw_wait_file is not None
        record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-hw-42", "label": "gpu-bench"}], owner=req.worker_owner)
        return ProviderResult(rc=0, elapsed_s=0.05, session_id="warm-hw-1", final_text="submitted job-hw-42")

    def events_run1(ev: dict[str, Any]) -> None:
        if ev["kind"] == "HW_PARKED" and ev["node"] == "A":
            runner1.store.request_pause(immediate=True, detach=True, reason="detach while parked")

    runner1 = DagRunner(
        spec1,
        backend=MockProviderBackend(handler_run1),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
        event_sink=events_run1,
        hw_poller=lambda _repo, ids: {j: {"job_id": j, "state": "RUNNING"} for j in ids},
        hw_active_probe=lambda _repo, _owner: [{"job_id": "job-hw-42", "state": "RUNNING"}],
    )
    s1 = _run_with_timeout(runner1)
    assert s1.paused is True
    assert runner1.store.read_exec_tag("A") == ExecTag.WAITING_HW

    # Simulate an unrelated sibling `docs(skills):` commit updating BOTH SKILL.md files on disk!
    lane_skill.write_text("# Lane Skill v2\nUpdated by sibling docs(skills) commit.\n", encoding="utf-8")
    lens_skill.write_text("# Reviewer Lens v2\nUpdated lens lesson.\n", encoding="utf-8")

    spec2 = load_dag_spec(manifest, base_dir=tmp_path)
    assert input_digest(spec2) == digest_before
    skills_after = skill_file_hashes(spec2)
    drift = skill_file_drift(skills_before, skills_after)
    assert len(drift) == 2 and all(d["status"] == "modified" for d in drift)

    # Run 2: --resume succeeds cleanly, preserves parked job-hw-42, emits SKILL_DRIFT_DETECTED!
    resume_events: list[dict[str, Any]] = []

    def handler_run2(req: ProviderRequest) -> ProviderResult:
        turn_calls.append(f"r2:{req.role}")
        if req.role == "exec":
            assert req.resume_session == "warm-hw-1"
            assert "job-hw-42" in req.prompt_text
            _write_verdict(req.node_dir, "A", "PROCEED", "collected parked receipt")
            return ProviderResult(rc=0, elapsed_s=0.05, session_id="warm-hw-1", final_text="done")
        return ProviderResult(rc=0, elapsed_s=0.02, session_id="rev-1", final_text=_review_json("A", "PASS"))

    runner2 = DagRunner(
        spec2,
        backend=MockProviderBackend(handler_run2),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
        event_sink=resume_events.append,
        hw_poller=lambda _repo, ids: {j: {"job_id": j, "state": "SUCCEEDED", "exit_code": 0} for j in ids},
        hw_active_probe=lambda _repo, _owner: [],
    )
    s2 = _run_with_timeout(runner2, resume=True)
    assert s2.ok is True
    assert turn_calls == ["r1:exec", "r2:exec", "r2:review"]

    drift_ev = [e for e in resume_events if e["kind"] == "SKILL_DRIFT_DETECTED"]
    assert len(drift_ev) == 1
    assert drift_ev[0]["count"] == 2
    assert len(drift_ev[0]["files"]) == 2
    assert all(f["status"] == "modified" and f["before"] != f["after"] for f in drift_ev[0]["files"])

    # Snapshot preserves launch baseline `skill_files`, updates `current_skill_files`, records `skill_drift` (redacted).
    snap = json.loads((spec2.run_dir / "dag_manifest.snapshot.json").read_text(encoding="utf-8"))
    assert snap["skill_files"] == {redact_home_paths(k): v for k, v in skills_before.items()}
    assert snap["current_skill_files"] == {redact_home_paths(k): v for k, v in skills_after.items()}
    assert len(snap["skill_drift"]) == 2


def test_immutable_task_inputs_still_fail_closed_and_legacy_snapshot_compat(tmp_path: Path) -> None:
    """Actual plan/prompt/template/node edits MUST still fail closed on --resume; pre-patch snapshots stay valid."""
    skill = tmp_path / "sk" / "SKILL.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text("# Skill v1\n", encoding="utf-8")
    plan = tmp_path / "plan.md"
    plan.write_text("# Plan v1\n", encoding="utf-8")
    prompt = tmp_path / "A.md"
    prompt.write_text("# Prompt A v1\n", encoding="utf-8")
    rev_tmpl = tmp_path / "review.tmpl.md"
    rev_tmpl.write_text("Review {{NODE_ID}} v1\n", encoding="utf-8")

    manifest = {
        "name": "fail-closed-inputs",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "plan_path": str(plan),
        "review_template_file": str(rev_tmpl),
        "models": {
            "executor": {"provider": "mock", "skills": [], "lens_skills": []},
            "reviewer": {"provider": "mock", "skills": [], "lens_skills": []},
        },
        "audit": {"forbid_repo_edits": False},
        "lanes": [{"id": "L0", "nodes": ["A"], "skills": [str(skill)]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_file": str(prompt)}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec, resume=False, mode="mock")

    # 1. SKILL.md edit alone -> resume allowed!
    skill.write_text("# Skill v2\n", encoding="utf-8")
    store.validate_resume(load_dag_spec(manifest, base_dir=tmp_path), "mock")

    # 2. Editing prompt_file -> FAIL CLOSED!
    prompt.write_text("# Prompt A v2\n", encoding="utf-8")
    with pytest.raises(DagValidationError, match="Task inputs changed"):
        store.validate_resume(load_dag_spec(manifest, base_dir=tmp_path), "mock")
    prompt.write_text("# Prompt A v1\n", encoding="utf-8")

    # 3. Editing plan_path -> FAIL CLOSED!
    plan.write_text("# Plan v2\n", encoding="utf-8")
    with pytest.raises(DagValidationError, match="Task inputs changed"):
        store.validate_resume(load_dag_spec(manifest, base_dir=tmp_path), "mock")
    plan.write_text("# Plan v1\n", encoding="utf-8")

    # 4. Editing review_template_file -> FAIL CLOSED!
    rev_tmpl.write_text("Review {{NODE_ID}} v2\n", encoding="utf-8")
    with pytest.raises(DagValidationError, match="Task inputs changed"):
        store.validate_resume(load_dag_spec(manifest, base_dir=tmp_path), "mock")
    rev_tmpl.write_text("Review {{NODE_ID}} v1\n", encoding="utf-8")

    # 5. Editing manifest node definition or lane skill list -> FAIL CLOSED!
    m_node = {**manifest, "nodes": [{**manifest["nodes"][0], "title": "Changed Title"}]}
    with pytest.raises(DagValidationError, match="Task inputs changed"):
        store.validate_resume(load_dag_spec(m_node, base_dir=tmp_path), "mock")
    m_sk_removed = {**manifest, "lanes": [{"id": "L0", "nodes": ["A"], "skills": []}]}
    with pytest.raises(DagValidationError, match="Task inputs changed"):
        store.validate_resume(load_dag_spec(m_sk_removed, base_dir=tmp_path), "mock")

    # 6. Pre-patch legacy snapshot (no `skill_files` key, hashed WITH skills) resumes when unmodified,
    #    and still fails closed when prompt_file changes.
    legacy_run = tmp_path / "run_legacy"
    m_legacy = {**manifest, "run_dir": str(legacy_run)}
    spec_leg = load_dag_spec(m_legacy, base_dir=tmp_path)
    store_leg = BeaconStore(spec_leg.run_dir, spec=spec_leg)
    store_leg.initialize(spec_leg, resume=False, mode="mock")
    snap_path = store_leg.manifest_copy_path
    snap_data = json.loads(snap_path.read_text(encoding="utf-8"))
    snap_data.pop("skill_files", None)
    snap_data.pop("current_skill_files", None)
    snap_data.pop("skill_drift", None)
    snap_data["input_digest"] = input_digest(spec_leg, include_skill_files=True)
    snap_path.write_text(json.dumps(snap_data, indent=2), encoding="utf-8")

    store_leg.validate_resume(load_dag_spec(m_legacy, base_dir=tmp_path), "mock")
    # Editing SKILL.md on a pre-patch legacy snapshot (no `skill_files` key) MUST fail closed because
    # legacy input_digest folded skill hashes into the single SHA-256 and cannot distinguish prompt drift.
    skill.write_text("# Skill edited on legacy snapshot\n", encoding="utf-8")
    with pytest.raises(DagValidationError, match="Task inputs changed"):
        store_leg.validate_resume(load_dag_spec(m_legacy, base_dir=tmp_path), "mock")
    skill.write_text("# Skill v2\n", encoding="utf-8")
    store_leg.validate_resume(load_dag_spec(m_legacy, base_dir=tmp_path), "mock")
    prompt.write_text("# Prompt A tampered\n", encoding="utf-8")
    with pytest.raises(DagValidationError, match="Task inputs changed"):
        store_leg.validate_resume(load_dag_spec(m_legacy, base_dir=tmp_path), "mock")


def test_cli_dry_run_and_live_resume_record_skill_drift(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`fast-agent run --dry-run --resume` and live `fast-agent resume` accept SKILL.md edits with audit output."""
    skill = tmp_path / "sk" / "SKILL.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text("# Skill v1\n", encoding="utf-8")
    mpath = tmp_path / "dag.json"
    manifest = {
        "name": "cli-skill-drift",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {"executor": {"provider": "mock", "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False},
        "lanes": [{"id": "L0", "nodes": ["A"], "skills": [str(skill)]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "do A", "review_enabled": False}],
    }
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    assert cli_main(["run", str(mpath), "--dry-run", "--json"]) == 0
    capsys.readouterr()

    # Mutate SKILL.md -> --dry-run --resume --json MUST succeed and report skill_drift.
    skill.write_text("# Skill v2\n", encoding="utf-8")
    assert cli_main(["run", str(mpath), "--dry-run", "--resume", "--json"]) == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True and len(dry_out["skill_drift"]) == 1

    # Live runner unpause via `fast-agent resume --mock --json` logs SKILL_DRIFT_DETECTED.
    spec = load_dag_spec(mpath)
    store = BeaconStore(spec.run_dir, spec=spec)
    lock = store.acquire_runner_lock()
    try:
        skill.write_text("# Skill v1\n", encoding="utf-8")
        store.initialize(spec, resume=False, mode="mock")
        store.request_pause()
        skill.write_text("# Skill v3\n", encoding="utf-8")
        assert cli_main(["resume", str(store.run_dir), "--mock", "--json"]) == 0
        res_out = json.loads(capsys.readouterr().out)
        assert res_out["action"] == "unpaused_live_runner"
        assert len(res_out["skill_drift"]) == 1
        events = [
            json.loads(ln)
            for ln in store.events_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert any(e["kind"] == "SKILL_DRIFT_DETECTED" for e in events)
    finally:
        store.release_runner_lock(lock)


# ------------------------------------------------------------------ Part B1: Timeout WIP Continuation


def test_timeout_retry_injects_worktree_wip_context_and_preserves_artifact_soundness(tmp_path: Path) -> None:
    """On exec timeout retry, inject git status/diff + log tail while still archiving stale node_dir outputs."""
    wt = tmp_path / "wt_code"
    _init_git_repo(wt)

    manifest = {
        "name": "timeout-wip-test",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "warm_resume": False, "max_retries": 1, "skills": [], "lens_skills": []},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json", "receipt.json"]},
        "lanes": [{"id": "L0", "nodes": ["A"], "worktree": str(wt)}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "Finish module.py", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    attempts = 0
    seen_prompts: list[str] = []
    events: list[dict[str, Any]] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        nonlocal attempts
        attempts += 1
        seen_prompts.append(req.prompt_text)
        if attempts == 1:
            # Attempt 1 leaves tracked edit + untracked WIP in worktree + partial receipt in node_dir, then times out!
            (wt / "module.py").write_text("def score():\n    return 42  # wip\n", encoding="utf-8")
            (wt / "new_proof.lean").write_text("-- wip proof\n", encoding="utf-8")
            (req.node_dir / "receipt.json").write_text('{"partial": true}\n', encoding="utf-8")
            return ProviderResult(
                rc=-1,
                elapsed_s=2400.0,
                timed_out=True,
                stderr_tail="Wave1AlgebraProofs.lean:321: simp made no progress",
                stdout_tail="compiled 10/11 theorems before timeout",
            )
        # Attempt 2 MUST NOT inherit partial receipt.json directly (archived to history/),
        # MUST keep worktree WIP intact, and MUST see full WIP context in prompt!
        assert not (req.node_dir / "receipt.json").exists(), "stale Attempt 1 receipt.json must be archived"
        assert (wt / "new_proof.lean").is_file(), "worktree WIP must remain intact"
        assert "return 42  # wip" in (wt / "module.py").read_text(encoding="utf-8")
        (req.node_dir / "receipt.json").write_text('{"verified": true}\n', encoding="utf-8")
        _write_verdict(req.node_dir, "A", "PROCEED", "repaired 2 lines from WIP")
        return ProviderResult(rc=0, elapsed_s=15.0, final_text="PROCEED")

    runner = DagRunner(
        spec,
        backend=MockProviderBackend(handler),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
        event_sink=events.append,
    )
    summary = _run_with_timeout(runner)
    assert summary.ok is True
    assert attempts == 2

    # Verify Attempt 2 prompt is NOT a blind cold retry.
    p2 = seen_prompts[1]
    assert "Timeout WIP Continuation Context" in p2
    assert "Do NOT rewrite working code" in p2
    assert "module.py" in p2
    assert "new_proof.lean" in p2
    assert "return 42  # wip" in p2
    assert "receipt.json" in p2
    assert "Wave1AlgebraProofs.lean:321" in p2

    wip_events = [e for e in events if e["kind"] == "TIMEOUT_WIP_CAPTURED"]
    assert len(wip_events) == 1
    assert wip_events[0]["dirty_files"] == 2
    assert wip_events[0]["node_files"] == 1
    assert wip_events[0]["terminal"] is False
    handoff_md = spec.run_dir / wip_events[0]["handoff_file"]
    assert handoff_md.is_file()
    assert str(Path.home()) not in handoff_md.read_text(encoding="utf-8")


def test_async_agent_backend_timeout_evicts_wedged_handle_and_injects_wip_on_retry(tmp_path: Path) -> None:
    """AsyncAgentBackend evicts cancelled/timed-out handle (fs-xaop safe) while preserving transcript+WIP context."""
    wt = tmp_path / "wt_async"
    _init_git_repo(wt)
    brain_dir = tmp_path / "brain"

    created: list[int] = []
    prompts_received: list[str] = []

    def _factory(**_kw: Any):
        idx = len(created) + 1
        created.append(idx)

        class _Handle:
            def __init__(self) -> None:
                self.conversation_id = f"agy-conv-{idx}"

            async def __call__(self, prompt: str, schema: Any) -> str:
                del schema
                prompts_received.append(prompt)
                if idx == 1:
                    (wt / "module.py").write_text("def score():\n    return 99\n", encoding="utf-8")
                    tpath = brain_dir / self.conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
                    tpath.parent.mkdir(parents=True, exist_ok=True)
                    tpath.write_text(
                        json.dumps({"type": "PLANNER_RESPONSE", "text": "About to fix Challenge.lean line 153"}) + "\n",
                        encoding="utf-8",
                    )
                    await asyncio.sleep(5.0)
                    return "never"
                _write_verdict(tmp_path / "run" / "A", "A", "PROCEED", "recovered on fresh handle with WIP")
                return "PROCEED"

        return _Handle()

    manifest = {
        "name": "async-timeout-wip",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {
                "provider": "agy",
                "model": "inherit",
                "warm_resume": True,
                "max_retries": 1,
                "timeout_s": 1,
                "skills": [],
                "lens_skills": [],
            },
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A"], "worktree": str(wt)}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "Solve A", "timeout_s": 1, "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)

    async def _go():
        loop = asyncio.get_running_loop()
        backend = AsyncAgentBackend(_factory, loop=loop, poll_s=0.02, brain_dir=brain_dir)
        runner = DagRunner(spec, backend=backend, poll_interval_s=0.01, retry_backoff_base_s=0.01)
        try:
            return await asyncio.to_thread(runner.run, install_signals=False)
        finally:
            backend.close()

    summary = asyncio.run(_go())
    assert summary.ok is True
    # Wedged handle #1 was evicted cleanly and handle #2 spawned fresh.
    assert created == [1, 2]
    assert len(prompts_received) == 2
    p2 = prompts_received[1]
    assert "Timeout WIP Continuation Context" in p2
    assert "cold_wip_continuation_after_evict" in p2
    assert "module.py" in p2
    assert "return 99" in p2
    assert "Challenge.lean line 153" in p2
    exec_logs = list((tmp_path / "run" / "transcripts").rglob("exec.log"))
    assert exec_logs and "evicted_cid=agy-conv-1" in exec_logs[0].read_text(encoding="utf-8")


def test_timeout_wip_handoff_survives_detach_during_cooldown_and_stale_resume_fallback(tmp_path: Path) -> None:
    """Persisted timeout WIP survives detach+resume AND warm->stale_resume cold fallback (fs-xaop aligned)."""
    wt = tmp_path / "wt_detach"
    _init_git_repo(wt)

    manifest = {
        "name": "timeout-wip-detach-stale",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "warm_resume": True, "max_retries": 1, "skills": [], "lens_skills": []},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A"], "worktree": str(wt)}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "Solve A", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)

    # Run 1: Attempt 1 times out with a saved CLI-like session ID and dirty worktree, then detaches in cooldown.
    def handler1(req: ProviderRequest) -> ProviderResult:
        (wt / "module.py").write_text("def score():\n    return 77\n", encoding="utf-8")
        return ProviderResult(
            rc=-1,
            elapsed_s=1800.0,
            timed_out=True,
            session_id="cli-sess-1",
            stderr_tail="timed out at final test",
        )

    def detach_on_cooldown(ev: dict[str, Any]) -> None:
        if ev["kind"] == "RETRY_COOLDOWN":
            runner1.store.request_pause(immediate=True, detach=True)

    runner1 = DagRunner(
        spec,
        backend=MockProviderBackend(handler1),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.25,
        event_sink=detach_on_cooldown,
    )
    s1 = _run_with_timeout(runner1)
    assert s1.paused is True

    # Run 2: Resume reloads persisted timeout WIP handoff; first resumed call simulates a poisoned/stale session
    # (fast rc=1, session_id=None) -> triggers RESUME_FALLBACK_COLD -> cold fallback STILL retains WIP context!
    run2_calls: list[tuple[str | None, str]] = []
    run2_events: list[dict[str, Any]] = []

    def handler2(req: ProviderRequest) -> ProviderResult:
        run2_calls.append((req.resume_session, req.prompt_text))
        if len(run2_calls) == 1:
            return ProviderResult(rc=1, elapsed_s=0.4, session_id=None, stderr_tail="unknown session id")
        _write_verdict(req.node_dir, "A", "PROCEED", "finished after stale-session cold fallback")
        return ProviderResult(rc=0, elapsed_s=0.5, session_id="cli-sess-2", final_text="PROCEED")

    runner2 = DagRunner(
        spec,
        backend=MockProviderBackend(handler2),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
        event_sink=run2_events.append,
    )
    s2 = _run_with_timeout(runner2, resume=True)
    assert s2.ok is True
    assert len(run2_calls) == 2
    assert run2_calls[0][0] == "cli-sess-1"
    assert "Timeout WIP Continuation Context" in run2_calls[0][1]
    assert run2_calls[1][0] is None  # evicted poisoned session, fell back cold!
    assert "Timeout WIP Continuation Context" in run2_calls[1][1]
    assert "return 77" in run2_calls[1][1]
    assert any(e["kind"] == "RESUME_FALLBACK_COLD" for e in run2_events)


# ------------------------------------------------------------------ Part B2: Same-Worktree Serialization


def test_same_lane_soft_deps_without_wait_review_of_serializes_review_and_fix_before_exec(tmp_path: Path) -> None:
    """Downstream soft_deps node in same coding lane NEVER overlaps upstream REVIEW/FIX/RECHECK (fs-aa4e->fs-a0y6)."""
    timeline: list[str] = []
    events: list[dict[str, Any]] = []
    review_active = threading.Event()
    overlap_detected = False

    manifest = {
        "name": "same-lane-soft-deps-serialize",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "warm_resume": True, "max_retries": 0, "skills": [], "lens_skills": []},
            "reviewer": {"provider": "mock", "warm_resume": True, "max_retries": 0, "skills": [], "lens_skills": []},
        },
        "concurrency": {"max_exec": 2, "max_review": 2, "max_fix_rounds": 1, "recheck_after_fix": True},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L8", "nodes": ["fs_aa4e", "fs_a0y6"]}],
        "nodes": [
            {"id": "fs_aa4e", "lane": "L8", "prompt_text": "Node 1", "review_enabled": True, "fix_enabled": True},
            {
                "id": "fs_a0y6",
                "lane": "L8",
                "prompt_text": "Node 2",
                "hard_deps": [],
                "soft_deps": ["fs_aa4e"],
                "wait_review_of": [],
                "review_enabled": False,
            },
        ],
    }

    def handler(req: ProviderRequest) -> ProviderResult:
        nonlocal overlap_detected
        if req.node_id == "fs_aa4e" and req.role == "exec":
            timeline.append("A:exec")
            _write_verdict(req.node_dir, "fs_aa4e", "PROCEED", "done")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="PROCEED")
        if req.node_id == "fs_aa4e" and req.role == "review":
            review_active.set()
            timeline.append("A:review:start")
            time.sleep(0.12)
            timeline.append("A:review:end")
            return ProviderResult(rc=0, elapsed_s=0.12, session_id="s-rev", final_text=_review_json("fs_aa4e", "NEEDS_FIX"))
        if req.node_id == "fs_aa4e" and req.role == "fix":
            timeline.append("A:fix:start")
            time.sleep(0.08)
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "fs_aa4e", "status": "FIXED", "new_verdict_tag": "PROCEED"}),
            )
            timeline.append("A:fix:end")
            return ProviderResult(rc=0, elapsed_s=0.08, session_id="s-exec", final_text="FIXED")
        if req.node_id == "fs_aa4e" and req.role == "recheck":
            timeline.append("A:recheck:start")
            time.sleep(0.06)
            timeline.append("A:recheck:end")
            review_active.clear()
            return ProviderResult(rc=0, elapsed_s=0.06, session_id="s-rev", final_text=_review_json("fs_aa4e", "PASS"))
        if req.node_id == "fs_a0y6" and req.role == "exec":
            if review_active.is_set():
                overlap_detected = True
            timeline.append("B:exec")
            _write_verdict(req.node_dir, "fs_a0y6", "PROCEED", "ok")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="PROCEED")
        return MockProviderBackend().invoke(req, None)  # type: ignore[arg-type]

    runner = DagRunner(
        load_dag_spec(manifest, base_dir=tmp_path),
        backend=MockProviderBackend(handler),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
        event_sink=events.append,
    )
    summary = _run_with_timeout(runner)
    assert summary.ok is True
    assert overlap_detected is False
    assert timeline == [
        "A:exec",
        "A:review:start",
        "A:review:end",
        "A:fix:start",
        "A:fix:end",
        "A:recheck:start",
        "A:recheck:end",
        "B:exec",
    ]
    wt_wait = [e for e in events if e["kind"] == "WORKTREE_SERIALIZE_WAIT"]
    assert wt_wait and wt_wait[0]["node"] == "fs_a0y6" and wt_wait[0]["blocking_nodes"] == ["fs_aa4e"]


def test_same_worktree_wt_dir_terminal_timeout_serializes_review_and_warns_downstream(tmp_path: Path) -> None:
    """Prompt WT_DIR detection serializes failed-timeout REVIEW before soft_deps EXEC and injects dirty WIP notice."""
    wt = tmp_path / "wt_L8_lean_specs"
    _init_git_repo(wt)

    timeline: list[str] = []
    b_prompts: list[str] = []
    events: list[dict[str, Any]] = []

    manifest = {
        "name": "wt-dir-dirty-handoff",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []},
            "reviewer": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L8", "nodes": ["A", "B"]}],
        "nodes": [
            {
                "id": "A",
                "lane": "L8",
                "prompt_text": f"Work in `WT_DIR={wt}` only.",
                "review_enabled": True,
                "fix_enabled": True,
            },
            {
                "id": "B",
                "lane": "L8",
                "prompt_text": f"Work in `WT_DIR={wt}` only.",
                "soft_deps": ["A"],
                "wait_review_of": [],
                "review_enabled": False,
            },
        ],
    }

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.node_id == "A" and req.role == "exec":
            timeline.append("A:exec")
            (wt / "uncommitted_proof.lean").write_text("theorem wip : True := trivial\n", encoding="utf-8")
            return ProviderResult(rc=-1, elapsed_s=2400.0, timed_out=True, stderr_tail="turn timed out")
        if req.node_id == "A" and req.role == "review":
            timeline.append("A:review:start")
            time.sleep(0.1)
            # Verify B did NOT touch or wipe wt while A's review was running!
            assert (wt / "uncommitted_proof.lean").is_file()
            timeline.append("A:review:end")
            return ProviderResult(rc=0, elapsed_s=0.1, final_text=_review_json("A", "NEEDS_FIX"))
        if req.node_id == "B" and req.role == "exec":
            timeline.append("B:exec")
            b_prompts.append(req.prompt_text)
            _write_verdict(req.node_dir, "B", "PROCEED", "handled dirty wt cleanly")
            return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")
        return MockProviderBackend().invoke(req, None)  # type: ignore[arg-type]

    runner = DagRunner(
        load_dag_spec(manifest, base_dir=tmp_path),
        backend=MockProviderBackend(handler),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
        event_sink=events.append,
    )
    assert runner._node_worktree(runner.spec.node_by_id["A"]) == wt.resolve()
    assert runner._node_worktree(runner.spec.node_by_id["B"]) == wt.resolve()
    _run_with_timeout(runner)

    assert timeline == ["A:exec", "A:review:start", "A:review:end", "B:exec"]
    assert runner.store.read_exec_tag("A") == ExecTag.ERROR
    assert runner.store.read_exec_tag("B") == ExecTag.PROCEED
    assert len(b_prompts) == 1
    assert "Dirty Worktree Quarantine Notice" in b_prompts[0]
    assert "uncommitted_proof.lean" in b_prompts[0]
    assert any(e["kind"] == "WORKTREE_DIRTY_HANDOFF_NOTICE" and e["node"] == "B" for e in events)
    assert any(e["kind"] == "TIMEOUT_WIP_CAPTURED" and e["node"] == "A" and e["terminal"] is True for e in events)


def test_cross_lane_explicit_worktree_serializes_exec_and_review_without_deadlock(tmp_path: Path) -> None:
    """Two independent lanes sharing an explicit `worktree` strictly serialize EXEC+REVIEW with zero overlap."""
    wt = tmp_path / "wt_shared"
    wt.mkdir(parents=True, exist_ok=True)
    active_lock = threading.Lock()
    active_node: list[str] = []
    overlap_errors: list[str] = []

    manifest = {
        "name": "cross-lane-shared-worktree",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []},
            "reviewer": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []},
        },
        "concurrency": {"max_exec": 2, "max_review": 2},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L0", "nodes": ["A"], "worktree": str(wt)},
            {"id": "L1", "nodes": ["B"], "worktree": str(wt)},
        ],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "A", "review_enabled": True},
            {"id": "B", "lane": "L1", "prompt_text": "B", "review_enabled": True},
        ],
    }

    def handler(req: ProviderRequest) -> ProviderResult:
        with active_lock:
            other = [n for n in active_node if n != req.node_id]
            if other:
                overlap_errors.append(f"{req.node_id}:{req.role} overlapped {other}")
            active_node.append(req.node_id)
        try:
            time.sleep(0.08)
            if req.role == "exec":
                _write_verdict(req.node_dir, req.node_id, "PROCEED", "ok")
                return ProviderResult(rc=0, elapsed_s=0.08, final_text="PROCEED")
            return ProviderResult(rc=0, elapsed_s=0.08, final_text=_review_json(req.node_id, "PASS"))
        finally:
            with active_lock:
                active_node.remove(req.node_id)

    runner = DagRunner(
        load_dag_spec(manifest, base_dir=tmp_path),
        backend=MockProviderBackend(handler),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
    )
    summary = _run_with_timeout(runner)
    assert summary.ok is True
    assert not overlap_errors, f"Shared worktree race detected: {overlap_errors}"
    assert runner.store.read_review_tag("A") == ReviewTag.PASS
    assert runner.store.read_review_tag("B") == ReviewTag.PASS

    # Validation guard: invalid non-string worktree rejected cleanly.
    bad_m = {**manifest, "lanes": [{"id": "L0", "nodes": ["A"], "worktree": 123}, manifest["lanes"][1]]}
    with pytest.raises(DagValidationError, match="worktree"):
        load_dag_spec(bad_m, base_dir=tmp_path)


def test_resume_rollback_same_worktree_later_node_unsettled_review_no_deadlock(tmp_path: Path) -> None:
    """P0 #1: On `--resume`, earlier rolled-back node `A` sharing `wt` with later pre-settled `B`
    (whose review is unsettled) MUST NOT deadlock: `rev-L0` settles `B` immediately, then `A` runs."""
    wt = tmp_path / "wt_resume_order"
    wt.mkdir(parents=True, exist_ok=True)
    timeline: list[str] = []
    active_lock = threading.Lock()
    active_nodes: list[str] = []
    overlaps: list[str] = []

    manifest = {
        "name": "resume-rollback-same-wt-no-deadlock",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []},
            "reviewer": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []},
        },
        "concurrency": {"max_exec": 2, "max_review": 2},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A", "B"], "worktree": str(wt)}],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "Node A", "review_enabled": True},
            {"id": "B", "lane": "L0", "prompt_text": "Node B", "review_enabled": True},
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)

    # Seed pre-resume state: A is READY (rolled back/revived), while later lane node B is already PROCEED
    # with an unsettled review (`review=WAITING_EXEC`, valid audited evidence).
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec, resume=False, mode="mock")
    _write_verdict(spec.run_dir / "B", "B", "PROCEED", "finished before detach")
    from fast_agent.audit import run_deterministic_pre_audit

    b_audit = run_deterministic_pre_audit(
        repo_dir=spec.repo_dir,
        node_dir=spec.run_dir / "B",
        node=spec.node_by_id["B"],
        policy=spec.audit,
    )
    store.write_exec(
        "B",
        ExecTag.PROCEED,
        "finished before detach",
        {
            "lane": "L0",
            "rc": 0,
            "timed_out": False,
            "hard_invariants_ok": True,
            "negative_controls_passed": True,
            "pre_audit_passed": b_audit.passed,
            "audit": b_audit.to_dict(),
        },
    )

    def handler(req: ProviderRequest) -> ProviderResult:
        with active_lock:
            others = [n for n in active_nodes if n != req.node_id]
            if others:
                overlaps.append(f"{req.node_id}:{req.role} overlapped {others}")
            active_nodes.append(req.node_id)
        try:
            timeline.append(f"{req.node_id}:{req.role}:start")
            time.sleep(0.06)
            if req.role == "exec":
                _write_verdict(req.node_dir, req.node_id, "PROCEED", "ok")
                out = ProviderResult(rc=0, elapsed_s=0.06, final_text="PROCEED")
            else:
                out = ProviderResult(rc=0, elapsed_s=0.06, final_text=_review_json(req.node_id, "PASS"))
            timeline.append(f"{req.node_id}:{req.role}:end")
            return out
        finally:
            with active_lock:
                active_nodes.remove(req.node_id)

    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.01, retry_backoff_base_s=0.0)
    summary = _run_with_timeout(runner, resume=True, deadline_s=10.0)
    assert summary.ok is True
    assert not overlaps, f"Worktree overlap during resume: {overlaps}"
    assert timeline.index("B:review:end") < timeline.index("A:exec:start")
    assert runner.store.read_exec_tag("A") == ExecTag.PROCEED
    assert runner.store.read_review_tag("A") == ReviewTag.PASS
    assert runner.store.read_review_tag("B") == ReviewTag.PASS


def test_defense_audit_on_kill_with_review_disabled_serializes_same_worktree_peer(tmp_path: Path) -> None:
    """P1 #2: When `A` has `review_enabled=False, defense_audit_on_kill=True` and ends KILL,
    a same-worktree peer `B` MUST wait until `A`'s queued/active defense audit finishes (zero handoff gap)."""
    wt = tmp_path / "wt_defense"
    wt.mkdir(parents=True, exist_ok=True)
    timeline: list[str] = []
    defense_active = threading.Event()
    overlap_detected = False

    manifest = {
        "name": "defense-audit-same-wt-serialize",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "model": "gpt-5.4", "max_retries": 0, "skills": [], "lens_skills": []},
            "reviewer": {"provider": "mock", "model": "gemini-4-neon-high", "max_retries": 0, "skills": [], "lens_skills": []},
        },
        "concurrency": {"max_exec": 2, "max_review": 2},
        "audit": {
            "forbid_repo_edits": False,
            "required_artifacts": ["verdict.json"],
            "defense_audit_on_kill": True,
            "defense_audit_require_anchors": False,
            "defense_audit_enforce_capability_parity": False,
            "defense_audit_enforce_family_disjoint": False,
        },
        "lanes": [
            {"id": "L0", "nodes": ["A"], "worktree": str(wt)},
            {"id": "L1", "nodes": ["B"], "worktree": str(wt)},
        ],
        "nodes": [
            {
                "id": "A",
                "lane": "L0",
                "prompt_text": "Kill A",
                "review_enabled": False,
                "defense_audit_on_kill": True,
            },
            {
                "id": "B",
                "lane": "L1",
                "prompt_text": "Run B after A",
                "soft_deps": ["A"],
                "wait_review_of": [],
                "review_enabled": False,
            },
        ],
    }

    def handler(req: ProviderRequest) -> ProviderResult:
        nonlocal overlap_detected
        if req.node_id == "A" and req.role == "exec":
            timeline.append("A:exec")
            _write_verdict(req.node_dir, "A", "KILL", "clean kill")
            return ProviderResult(rc=0, elapsed_s=0.01, final_text="KILL")
        if req.node_id == "A" and req.role == "defense_audit":
            defense_active.set()
            timeline.append("A:defense:start")
            time.sleep(0.12)
            timeline.append("A:defense:end")
            defense_active.clear()
            payload = {
                "node_id": "A",
                "verdict": "CONFIRMED_KILL",
                "summary": "kill confirmed",
                "inspection_anchors": ["verdict.json"],
            }
            return ProviderResult(rc=0, elapsed_s=0.12, final_text=f"```json\n{json.dumps(payload)}\n```")
        if req.node_id == "B" and req.role == "exec":
            if defense_active.is_set():
                overlap_detected = True
            timeline.append("B:exec")
            _write_verdict(req.node_dir, "B", "PROCEED", "ran after defense audit")
            return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")
        return MockProviderBackend().invoke(req, None)  # type: ignore[arg-type]

    runner = DagRunner(
        load_dag_spec(manifest, base_dir=tmp_path),
        backend=MockProviderBackend(handler),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
    )
    summary = _run_with_timeout(runner, deadline_s=10.0)
    assert summary.ok is True
    assert overlap_detected is False
    assert timeline == ["A:exec", "A:defense:start", "A:defense:end", "B:exec"]


def test_shares_worktree_symmetry_home_redaction_resume_notice_and_path_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `_shares_worktree` symmetry, non-vacuous `$HOME` redaction, resume dirty-notice disk fallback,
    and symlink / NUL / >64 KiB containment guards."""
    fake_home = tmp_path.resolve()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    wt_a = fake_home / "wt_a"
    wt_other = fake_home / "wt_other"
    _init_git_repo(wt_a)
    _init_git_repo(wt_other)

    skill = fake_home / "skills" / "s1" / "SKILL.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text("# v1\n", encoding="utf-8")

    manifest = {
        "name": "hygiene-checks",
        "repo_dir": str(wt_other),
        "run_dir": str(fake_home / "run"),
        "models": {"executor": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A", "B", "C"], "skills": [str(skill)]}],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "A", "worktree": str(wt_a), "review_enabled": False},
            {"id": "B", "lane": "L0", "prompt_text": "B", "review_enabled": False},
            {
                "id": "C",
                "lane": "L0",
                "prompt_text": "C",
                "worktree": str(wt_a),
                "soft_deps": ["A"],
                "review_enabled": False,
            },
        ],
    }
    spec = load_dag_spec(manifest, base_dir=fake_home)
    runner = DagRunner(spec, backend=MockProviderBackend(), poll_interval_s=0.01, retry_backoff_base_s=0.0)
    node_a, node_b, node_c = spec.node_by_id["A"], spec.node_by_id["B"], spec.node_by_id["C"]

    # 1. `_shares_worktree` is symmetric and does NOT falsely link `wt_a` with implicit `repo_dir` (`wt_other`).
    assert runner._shares_worktree(node_a, node_b) is False
    assert runner._shares_worktree(node_b, node_a) is False
    assert runner._shares_worktree(node_a, node_c) is True
    assert runner._shares_worktree(node_c, node_a) is True

    # 2. Non-vacuous `$HOME` redaction on `skill_files`, `current_skill_files`, `skill_drift`, and timeout handoffs.
    runner.store.initialize(spec, resume=False, mode="mock")
    skill.write_text("# v2\n", encoding="utf-8")
    runner.store.initialize(spec, resume=True, mode="mock")
    snap = json.loads(runner.store.manifest_copy_path.read_text(encoding="utf-8"))
    for key in ("skill_files", "current_skill_files"):
        assert any(k.startswith("$HOME/") for k in snap[key])
        assert all(str(fake_home) not in k for k in snap[key])
    assert snap["skill_drift"] and snap["skill_drift"][0]["path"].startswith("$HOME/")
    assert str(fake_home) not in snap["skill_drift"][0]["path"]

    # Timeout WIP packet persisted on disk has `$HOME` redacted; disk fallback finds it across `--resume`!
    (wt_a / "dirty.txt").write_text("wip\n", encoding="utf-8")
    md_p, json_p, _blk, _meta = runner._write_timeout_wip_handoff(
        node=node_a,
        lane=spec.lanes[0],
        role="exec",
        attempt=1,
        timeout_s=60,
        res=ProviderResult(rc=-1, elapsed_s=60.0, timed_out=True, stderr_tail=f"err in {fake_home}/wt_a"),
        log_file=spec.run_dir / "A" / "exec.log",
        session_mode="terminal_timeout_snapshot",
    )
    assert str(fake_home) not in md_p.read_text(encoding="utf-8")
    assert "$HOME/" in md_p.read_text(encoding="utf-8")
    assert str(fake_home) not in json_p.read_text(encoding="utf-8")

    # Fresh runner (simulating process restart / `--resume` with empty `_last_timeout_wip_packet`) finds `md_p` on disk!
    runner_restarted = DagRunner(spec, backend=MockProviderBackend(), poll_interval_s=0.01, retry_backoff_base_s=0.0)
    runner_restarted.store.write_exec("A", ExecTag.ERROR, "timed out", {"lane": "L0"})
    notice = runner_restarted._build_dirty_worktree_notice_for_node(node_c)
    assert "Dirty Worktree Quarantine Notice" in notice
    assert "handoffs/A_exec_timeout_wip_01.md" in notice
    assert "dirty.txt" in notice

    # 3. Containment, symlink, NUL, and 64 KiB cap guards on `_load_persisted_timeout_wip_prompt`.
    assert runner._load_persisted_timeout_wip_prompt("handoffs/bad\x00.md") is None
    outside = fake_home / "secret.md"
    outside.write_text("TOP SECRET\n", encoding="utf-8")
    sym = spec.run_dir / "handoffs" / "escape.md"
    sym.symlink_to(outside)
    assert runner._load_persisted_timeout_wip_prompt("handoffs/escape.md") is None
    big = spec.run_dir / "handoffs" / "huge.md"
    big.write_text("X" * 80000, encoding="utf-8")
    loaded_big = runner._load_persisted_timeout_wip_prompt("handoffs/huge.md")
    assert loaded_big is not None and "truncated at 64 KiB" in loaded_big and len(loaded_big) < 66000

    # 4. Intermediate symlink & NUL guards on `_read_agy_transcript_tail`.
    brain = fake_home / "brain"
    evil_dir = fake_home / "evil_logs"
    evil_dir.mkdir(parents=True, exist_ok=True)
    (evil_dir / "transcript.jsonl").write_text('{"type":"X","text":"LEAK"}\n', encoding="utf-8")
    (brain / "cid-sym" / ".system_generated").mkdir(parents=True, exist_ok=True)
    (brain / "cid-sym" / ".system_generated" / "logs").symlink_to(evil_dir)
    assert _read_agy_transcript_tail(brain, "cid-sym") == ""
    assert _read_agy_transcript_tail(brain, "cid\x00bad") == ""


def test_bare_import_pure_stdlib_under_10ms_after_fs_9g6n() -> None:
    """Bare `import fast_agent` from this worktree stays < 10 ms and loads zero non-stdlib modules."""
    pkg_src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(pkg_src)}
    samples_ms: list[float] = []
    for _ in range(5):
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import json, pathlib, sys, time; "
                    "t0 = time.perf_counter(); import fast_agent; t1 = time.perf_counter(); "
                    "import fast_agent.evidence, fast_agent.beacons, fast_agent.prompts, "
                    "fast_agent.runner, fast_agent.workflow_bridge, fast_agent.cli; "
                    "banned = [m for m in ('mlx', 'numpy', 'scipy', 'torch', 'fast_shared') if m in sys.modules]; "
                    "print(json.dumps({'bare_ms': (t1 - t0) * 1e3, 'banned': banned, 'file': str(pathlib.Path(fast_agent.__file__).resolve())}))"
                ),
            ],
            text=True,
            env=env,
        )
        row = json.loads(out.strip())
        assert Path(row["file"]).is_relative_to(pkg_src.resolve()), f"Imported wrong fast_agent: {row['file']}"
        assert not row["banned"], f"Forbidden non-stdlib modules imported: {row['banned']}"
        samples_ms.append(float(row["bare_ms"]))
    assert statistics.median(samples_ms) < 10.0, f"Bare import too slow: {samples_ms}"


def test_mixed_explicit_implicit_and_same_lane_coding_worktree_serialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed explicit/implicit repo_dir peers and same-coding-lane peers serialize cleanly without overlap."""
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    run_dir = tmp_path / "run_mixed"

    # 1. Cross-lane mixed explicit (worktree=".") + implicit (worktree=None, forbid_repo_edits=False) share repo_dir!
    active_lock = threading.Lock()
    active_on_repo: set[str] = set()
    overlaps: list[tuple[str, set[str]]] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        tag = f"{req.node_id}:{req.role}"
        if req.role in {"exec", "review", "fix"}:
            with active_lock:
                others = {x for x in active_on_repo if not x.startswith(f"{req.node_id}:")}
                if others:
                    overlaps.append((tag, set(others)))
                active_on_repo.add(tag)
        try:
            if req.role == "exec":
                time.sleep(0.06)
                _write_verdict(req.node_dir, req.node_id, "PROCEED", f"{req.node_id} done")
                return ProviderResult(rc=0, elapsed_s=0.06, final_text="PROCEED")
            if req.role == "review":
                time.sleep(0.06)
                return ProviderResult(rc=0, elapsed_s=0.06, final_text=_review_json(req.node_id, "PASS"))
            return ProviderResult(rc=0, elapsed_s=0.01, final_text="ok")
        finally:
            if req.role in {"exec", "review", "fix"}:
                with active_lock:
                    active_on_repo.discard(tag)

    manifest = {
        "name": "mixed-explicit-implicit-wt",
        "repo_dir": str(repo),
        "run_dir": str(run_dir),
        "concurrency": {"max_exec": 4, "max_review": 4, "review_gating": "none"},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "models": {
            "executor": {"provider": "mock", "model": "mock-exec", "warm_resume": False},
            "reviewer": {"provider": "mock", "model": "mock-rev", "warm_resume": False},
        },
        "lanes": [
            {"id": "L0", "nodes": ["A", "B"]},
            {"id": "L1", "nodes": ["C"]},
        ],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "implicit A", "plan_enabled": False, "review_enabled": True},
            {"id": "B", "lane": "L0", "hard_deps": ["A"], "prompt_text": "implicit B after A", "plan_enabled": False, "review_enabled": True},
            {
                "id": "C",
                "lane": "L1",
                "worktree": str(repo),
                "prompt_text": "explicit C on repo",
                "plan_enabled": False,
                "review_enabled": True,
            },
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.01, retry_backoff_base_s=0.0)
    summary = runner.run(install_signals=False)
    assert summary.ok
    assert not overlaps, f"Overlapping EXEC/REVIEW detected on shared repo_dir: {overlaps}"

    # 2. NUL byte rejection in node/lane/metadata worktree and consistent $VAR expansion in metadata.worktree.
    monkeypatch.setenv("FA_TEST_WT_VAR", str(repo))
    manifest_env = {
        "name": "meta-env-wt",
        "repo_dir": str(repo),
        "run_dir": str(tmp_path / "run_env"),
        "audit": {"forbid_repo_edits": True},
        "models": {"executor": {"provider": "mock", "model": "mock-exec"}},
        "lanes": [{"id": "L0", "nodes": ["N1", "N2"]}],
        "nodes": [
            {"id": "N1", "lane": "L0", "worktree": "$FA_TEST_WT_VAR", "prompt_text": "n1", "plan_enabled": False, "review_enabled": False},
            {"id": "N2", "lane": "L0", "metadata": {"worktree": "$FA_TEST_WT_VAR"}, "prompt_text": "n2", "plan_enabled": False, "review_enabled": False},
        ],
    }
    spec_env = load_dag_spec(manifest_env, base_dir=tmp_path)
    runner_env = DagRunner(spec_env, backend=MockProviderBackend(), poll_interval_s=0.01)
    n1, n2 = runner_env._node_map["N1"], runner_env._node_map["N2"]
    assert runner_env._node_worktree(n1) == repo.resolve()
    assert runner_env._node_worktree(n2) == repo.resolve()
    assert runner_env._shares_worktree(n1, n2)

    for bad_patch in (
        {"nodes": [{"id": "X", "lane": "L0", "worktree": "bad\x00wt", "prompt_text": "x"}]},
        {"nodes": [{"id": "X", "lane": "L0", "metadata": {"worktree": "bad\x00wt"}, "prompt_text": "x"}]},
        {"lanes": [{"id": "L0", "worktree": "bad\x00wt", "nodes": ["X"]}]},
    ):
        bad_m = {
            "name": "bad-nul-wt",
            "repo_dir": str(repo),
            "run_dir": str(tmp_path / "run_bad"),
            "models": {"executor": {"provider": "mock", "model": "mock-exec"}},
            "lanes": [{"id": "L0", "nodes": ["X"]}],
            "nodes": [{"id": "X", "lane": "L0", "prompt_text": "x"}],
        }
        bad_m.update(bad_patch)
        with pytest.raises(DagValidationError, match="NUL"):
            load_dag_spec(bad_m, base_dir=tmp_path)


def test_async_timeout_transcript_with_quota_strings_does_not_trip_failover_or_cooldown(tmp_path: Path) -> None:
    """Timeout AGY transcript mentioning 429/usage-limit stays in exec.log, NOT stdout_tail (no false cooldown)."""
    from fast_agent.failover import FailoverTrigger, classify_failover_error

    wt = tmp_path / "wt_quota_text"
    _init_git_repo(wt)
    brain_dir = tmp_path / "brain"
    created: list[int] = []
    prompts_received: list[str] = []
    events: list[dict[str, Any]] = []

    def _factory(**_kw: Any):
        idx = len(created) + 1
        created.append(idx)

        class _Handle:
            def __init__(self) -> None:
                self.conversation_id = f"agy-quota-conv-{idx}"

            async def __call__(self, prompt: str, schema: Any) -> str:
                del schema
                prompts_received.append(prompt)
                if idx == 1:
                    (wt / "failover_check.py").write_text("# 429 RESOURCE_EXHAUSTED test\n", encoding="utf-8")
                    tpath = brain_dir / self.conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
                    tpath.parent.mkdir(parents=True, exist_ok=True)
                    tpath.write_text(
                        json.dumps({"type": "TOOL", "text": "grep found 429 RESOURCE_EXHAUSTED in failover.py"}) + "\n"
                        + json.dumps({"type": "ASSISTANT", "text": "Checking 5-hour usage limit resets at 4pm UTC logic"}) + "\n",
                        encoding="utf-8",
                    )
                    await asyncio.sleep(5.0)
                    return "never"
                _write_verdict(tmp_path / "run" / "A", "A", "PROCEED", "retried cleanly without false cooldown")
                return "PROCEED"

        return _Handle()

    manifest = {
        "name": "async-timeout-quota-prose",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {
                "provider": "agy",
                "model": "inherit",
                "warm_resume": True,
                "max_retries": 1,
                "timeout_s": 1,
                "skills": [],
                "lens_skills": [],
            },
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A"], "worktree": str(wt)}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "Inspect failover.py", "timeout_s": 1, "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)

    async def _go():
        loop = asyncio.get_running_loop()
        backend = AsyncAgentBackend(_factory, loop=loop, poll_s=0.02, brain_dir=brain_dir)
        direct_log = tmp_path / "direct_timeout.log"
        direct_req = ProviderRequest(
            node_id="DIRECT",
            lane_id="L0",
            role="exec",
            prompt_text="Inspect failover.py",
            repo_dir=wt,
            run_dir=tmp_path / "run",
            node_dir=tmp_path,
            log_file=direct_log,
            role_config=spec.executor,
            timeout_s=1,
        )
        direct_res = await asyncio.to_thread(backend.invoke, direct_req, None)
        assert direct_res.timed_out is True
        assert direct_res.stdout_tail == ""
        assert "RESOURCE_EXHAUSTED" in direct_log.read_text(encoding="utf-8")
        cls = classify_failover_error(direct_res)
        assert cls is not None and cls.trigger == FailoverTrigger.TRANSIENT_EXHAUSTED
        assert cls.provider_wide is False and cls.is_immediate is False
        created.clear()
        prompts_received.clear()
        runner = DagRunner(
            spec,
            backend=backend,
            poll_interval_s=0.01,
            retry_backoff_base_s=0.01,
            event_sink=events.append,
        )
        try:
            return await asyncio.to_thread(runner.run, install_signals=False)
        finally:
            backend.close()

    summary = asyncio.run(_go())
    assert summary.ok is True
    assert created == [1, 2]
    assert len(prompts_received) == 2
    assert "Timeout WIP Continuation Context" in prompts_received[1]
    assert "Checking 5-hour usage limit" in prompts_received[1]
    assert not any(
        e["kind"] in {"FAILOVER_SWITCH", "PROVIDER_COOLDOWN", "QUOTA_FAILOVER"}
        for e in events
    ), f"Unexpected failover/cooldown events: {events}"


def test_resume_preclaims_shared_worktree_across_retry_and_parked_job_detach(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 fix: On `--resume`, peer lane on shared worktree waits for in-flight retry cooldown AND WAITING_HW WIP."""
    # --- Part A: Timeout retry cooldown detach + `--resume` with peer lane on shared worktree ---
    wt_a = tmp_path / "wt_retry_resume"
    _init_git_repo(wt_a)
    manifest_a = {
        "name": "resume-retry-wt-serialize",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_retry"),
        "concurrency": {"max_exec": 2, "max_review": 2},
        "models": {
            "executor": {"provider": "mock", "max_retries": 1, "skills": [], "lens_skills": []},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L1", "nodes": ["N1"], "worktree": str(wt_a)},
            {"id": "L2", "nodes": ["N2"], "worktree": str(wt_a)},
        ],
        "nodes": [
            {"id": "N1", "lane": "L1", "prompt_text": "N1", "review_enabled": False},
            {"id": "N2", "lane": "L2", "prompt_text": "N2", "review_enabled": False},
        ],
    }
    spec_a = load_dag_spec(manifest_a, base_dir=tmp_path)

    # Run 1: Run N1 into real RETRY_COOLDOWN + dirty WIP and detach; if L2 happened to win the Run-1
    # startup race ahead of L1, roll N2 back so Run 2 deterministically starts with N1 in cooldown and N2 ready.
    run1_order: list[str] = []

    def handler_a1(req: ProviderRequest) -> ProviderResult:
        run1_order.append(req.node_id)
        if req.node_id == "N1":
            (wt_a / "n1_wip.txt").write_text("UNCOMMITTED_N1_WIP\n", encoding="utf-8")
            return ProviderResult(rc=-1, elapsed_s=10.0, timed_out=True, stderr_tail="timed out mid-edit")
        _write_verdict(req.node_dir, "N2", "PROCEED", "N2")
        return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")

    def on_ev_a1(ev: dict[str, Any]) -> None:
        if ev["kind"] == "RETRY_COOLDOWN" and ev.get("node") == "N1":
            runner_a1.store.request_pause(immediate=True, detach=True)

    runner_a1 = DagRunner(
        spec_a,
        backend=MockProviderBackend(handler_a1),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.35,
        event_sink=on_ev_a1,
    )
    s_a1 = _run_with_timeout(runner_a1)
    assert s_a1.paused is True
    assert "N1" in run1_order
    if "N2" in run1_order:
        runner_a1.store.rollback_closure(spec_a, "N2", reason="reset N2 to PENDING before resume race test")
    assert (wt_a / "n1_wip.txt").read_text(encoding="utf-8") == "UNCOMMITTED_N1_WIP\n"

    # Run 2 (`--resume`): N1 still has ~0.3s cooldown remaining; N2 MUST wait until N1 completes its WIP retry!
    run2_order: list[str] = []
    n1_saw_wip = ""

    def handler_a2(req: ProviderRequest) -> ProviderResult:
        nonlocal n1_saw_wip
        run2_order.append(req.node_id)
        if req.node_id == "N1":
            n1_saw_wip = (wt_a / "n1_wip.txt").read_text(encoding="utf-8")
            (wt_a / "n1_wip.txt").write_text("FINALIZED_BY_N1\n", encoding="utf-8")
            _write_verdict(req.node_dir, "N1", "PROCEED", "N1 recovered WIP")
            return ProviderResult(rc=0, elapsed_s=0.05, final_text="PROCEED")
        # N2 runs AFTER N1; if N2 had sneaked in during cooldown it would clobber n1_wip.txt before N1 reads it.
        (wt_a / "n1_wip.txt").write_text("CLOBBERED_BY_N2\n", encoding="utf-8")
        _write_verdict(req.node_dir, "N2", "PROCEED", "N2 after N1")
        return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")

    runner_a2 = DagRunner(
        spec_a,
        backend=MockProviderBackend(handler_a2),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.01,
    )
    s_a2 = _run_with_timeout(runner_a2, resume=True)
    assert s_a2.ok is True
    assert run2_order == ["N1", "N2"], f"Peer lane N2 clobbered N1 during retry cooldown resume: {run2_order}"
    assert n1_saw_wip == "UNCOMMITTED_N1_WIP\n"

    # --- Part B: WAITING_HW detach + `--resume` with peer lane on shared worktree ---
    wt_b = tmp_path / "wt_hw_resume"
    _init_git_repo(wt_b)
    (wt_b / "hw_input.txt").write_text("HW_INPUT_V1\n", encoding="utf-8")
    manifest_b = {
        "name": "resume-hw-wt-serialize",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_hw"),
        "concurrency": {"max_exec": 2, "max_review": 2},
        "hw_park": {"enabled": True, "poll_s": 0.02},
        "models": {
            "executor": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L1", "nodes": ["N1"], "worktree": str(wt_b)},
            {"id": "L2", "nodes": ["N2"], "worktree": str(wt_b)},
        ],
        "nodes": [
            {"id": "N1", "lane": "L1", "prompt_text": "N1", "review_enabled": False},
            {"id": "N2", "lane": "L2", "prompt_text": "N2", "review_enabled": False},
        ],
    }
    spec_b = load_dag_spec(manifest_b, base_dir=tmp_path)
    store_b = BeaconStore(spec_b.run_dir, spec=spec_b)
    store_b.initialize(spec_b, resume=False, mode="mock")
    # Seed detached WAITING_HW state for N1 with an active fast-worker job on disk.
    store_b.write_exec(
        "N1",
        ExecTag.WAITING_HW,
        "Waiting on fast-worker: hw-job-1",
        {"lane": "L1", "waiting_hw": True, "hw_jobs": ["hw-job-1"], "park_cycle": 1},
    )
    hw_wait_path = spec_b.run_dir / "beacons" / ".hw_wait" / store_b.run_id / "N1" / "exec.json"
    hw_wait_path.parent.mkdir(parents=True, exist_ok=True)
    hw_wait_path.write_text(
        json.dumps({"jobs": [{"job_id": "hw-job-1", "profile": "gpu", "state": "RUNNING"}]}),
        encoding="utf-8",
    )

    hw_running = True
    poll_calls = 0
    ran_while_hw_running = False
    hw_order: list[str] = []
    n1_hw_saw = ""

    def fake_poll(_repo: Path, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        nonlocal poll_calls, hw_running
        poll_calls += 1
        if poll_calls < 4:
            time.sleep(0.03)
            return {jid: {"job_id": jid, "state": "running"} for jid in job_ids}
        hw_running = False
        return {jid: {"job_id": jid, "state": "succeeded", "exit_code": 0} for jid in job_ids}

    monkeypatch.setattr(DagRunner, "_reconcile", lambda *a, **kw: None)

    def handler_b(req: ProviderRequest) -> ProviderResult:
        nonlocal ran_while_hw_running, n1_hw_saw
        hw_order.append(req.node_id)
        if req.node_id == "N1":
            n1_hw_saw = (wt_b / "hw_input.txt").read_text(encoding="utf-8")
            _write_verdict(req.node_dir, "N1", "PROCEED", "N1 finished after hw job")
            return ProviderResult(rc=0, elapsed_s=0.02, final_text="PROCEED")
        if hw_running:
            ran_while_hw_running = True
        (wt_b / "hw_input.txt").write_text("CLOBBERED_WHILE_HW_RUNNING\n", encoding="utf-8")
        _write_verdict(req.node_dir, "N2", "PROCEED", "N2 after N1")
        return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")

    runner_b = DagRunner(
        spec_b,
        backend=MockProviderBackend(handler_b),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.01,
        hw_poller=fake_poll,
    )
    s_b = _run_with_timeout(runner_b, resume=True)
    assert s_b.ok is True
    assert ran_while_hw_running is False, "Peer lane N2 executed while N1 WAITING_HW job was still running!"
    assert hw_order == ["N1", "N2"], f"Peer lane N2 beat WAITING_HW owner N1 on resume: {hw_order}"
    assert n1_hw_saw == "HW_INPUT_V1\n"


def test_resume_preclaim_no_deadlock_when_plan_after_peer_rolled_back(tmp_path: Path) -> None:
    """P1 fix: Pre-claiming in-flight WIP skips nodes whose blocking `plan_after` peer was rolled back (zero deadlock)."""
    wt = tmp_path / "shared_wt_plan_after"
    _init_git_repo(wt)
    manifest = {
        "name": "resume-plan-after-rollback-no-deadlock",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_pa"),
        "concurrency": {"max_exec": 2, "max_plan": 2, "max_review": 2},
        "models": {
            "executor": {"provider": "mock", "max_retries": 1, "skills": [], "lens_skills": []},
            "planner": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "lane_a", "nodes": ["A"], "worktree": str(wt)},
            {"id": "lane_b", "nodes": ["B"], "worktree": str(wt)},
        ],
        "nodes": [
            {
                "id": "A",
                "lane": "lane_a",
                "prompt_text": "Execute A",
                "plan_enabled": True,
                "wait_plan_before_exec": True,
                "plan_after": ["B"],
                "review_enabled": False,
            },
            {
                "id": "B",
                "lane": "lane_b",
                "prompt_text": "Execute B",
                "plan_enabled": False,
                "review_enabled": False,
            },
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)

    # Run 1: B finishes, A plans READY, A exec times out and detaches in RETRY_COOLDOWN.
    def handler1(req: ProviderRequest) -> ProviderResult:
        if req.node_id == "B" and req.role == "exec":
            _write_verdict(req.node_dir, "B", "PROCEED", "B run1")
            return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")
        if req.node_id == "A" and req.role == "plan":
            (req.node_dir / "mini_plan.md").write_text("# Plan A v1\n", encoding="utf-8")
            return ProviderResult(rc=0, elapsed_s=0.01, final_text="READY")
        if req.node_id == "A" and req.role == "exec":
            (wt / "a_wip.txt").write_text("wip\n", encoding="utf-8")
            return ProviderResult(rc=-1, elapsed_s=10.0, timed_out=True, stderr_tail="timeout")
        return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")

    def on_ev1(ev: dict[str, Any]) -> None:
        if ev["kind"] == "RETRY_COOLDOWN" and ev.get("node") == "A":
            runner1.store.request_pause(immediate=True, detach=True)

    runner1 = DagRunner(
        spec,
        backend=MockProviderBackend(handler1),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.25,
        event_sink=on_ev1,
    )
    s1 = _run_with_timeout(runner1)
    assert s1.paused is True

    # Roll back B (closure is ['B'] only; A retains retry file and stale READY plan referencing B).
    rolled = runner1.store.rollback_closure(spec, "B", reason="test rollback")
    assert rolled["closure"] == ["B"]

    # Run 2 (`--resume`): B MUST run first, then A re-plans and finishes without deadlocking!
    run2_events: list[str] = []

    def handler2(req: ProviderRequest) -> ProviderResult:
        run2_events.append(f"{req.node_id}:{req.role}")
        if req.role == "plan":
            (req.node_dir / "mini_plan.md").write_text("# Plan A v2\n", encoding="utf-8")
            return ProviderResult(rc=0, elapsed_s=0.01, final_text="READY")
        if req.node_id == "B":
            time.sleep(0.08)
        _write_verdict(req.node_dir, req.node_id, "PROCEED", f"{req.node_id} run2")
        return ProviderResult(rc=0, elapsed_s=0.08 if req.node_id == "B" else 0.01, final_text="PROCEED")

    runner2 = DagRunner(
        spec,
        backend=MockProviderBackend(handler2),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.01,
    )
    s2 = _run_with_timeout(runner2, resume=True, deadline_s=10.0)
    assert s2.ok is True
    assert run2_events in (["B:exec", "A:exec"], ["B:exec", "A:plan", "A:exec"])


def test_reevaluate_on_cleared_override_releases_worktree_without_abba_deadlock(tmp_path: Path) -> None:
    """R6 P0 fix: Clearing a dep's manual override while a downstream retry holds shared worktree releases cleanly."""
    wt = tmp_path / "wt_abba"
    _init_git_repo(wt)
    manifest = {
        "name": "reeval-override-clear-no-deadlock",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_abba"),
        "concurrency": {"max_exec": 2, "max_review": 2},
        "models": {"executor": {"provider": "mock", "max_retries": 1, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L1", "nodes": ["A"], "worktree": str(wt)},
            {"id": "L2", "nodes": ["B0", "D"]},
        ],
        "nodes": [
            {"id": "A", "lane": "L1", "hard_deps": ["D"], "prompt_text": "A", "review_enabled": False},
            {"id": "B0", "lane": "L2", "prompt_text": "B0", "review_enabled": False},
            {"id": "D", "lane": "L2", "worktree": str(wt), "prompt_text": "D", "review_enabled": False},
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    a_timed_out = threading.Event()
    override_cleared = threading.Event()
    timeline: list[str] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.node_id == "B0":
            # Wait until A starts under D's override and enters RETRY_COOLDOWN, then clear D's override!
            assert a_timed_out.wait(5.0), "A never reached attempt-1 timeout"
            runner.store.clear_override("D")
            override_cleared.set()
            timeline.append("B0:done")
            _write_verdict(req.node_dir, "B0", "PROCEED", "B0 done")
            return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")
        if req.node_id == "A" and not override_cleared.is_set():
            timeline.append("A:timeout1")
            a_timed_out.set()
            return ProviderResult(rc=-1, elapsed_s=10.0, timed_out=True, stderr_tail="timeout")
        timeline.append(f"{req.node_id}:ok")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", f"{req.node_id} done")
        return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")

    runner = DagRunner(
        spec,
        backend=MockProviderBackend(handler),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.12,
    )
    # Seed override on D right after DAG_INIT so A can start while B0 is running.
    orig_init = runner.store.initialize

    def _init_with_override(s: Any, *, resume: bool = False, mode: str | None = None) -> None:
        orig_init(s, resume=resume, mode=mode)
        runner.store.set_override("D", ExecTag.PROCEED, "temporary override")

    runner.store.initialize = _init_with_override  # type: ignore[method-assign]
    summary = _run_with_timeout(runner, deadline_s=10.0)
    assert summary.ok is True
    assert "D:ok" in timeline and "A:ok" in timeline
    assert timeline.index("D:ok") < timeline.index("A:ok")


def test_resume_preclaims_crash_running_async_pause_and_pending_audit_worktree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R6 P1 fixes: crash-RUNNING, AsyncAgentBackend mid-turn pause, and pending_audit all protect shared worktree."""
    # --- 1. Crash recovery (ExecTag.RUNNING on disk before store.initialize(resume=True)) ---
    wt_crash = tmp_path / "wt_crash"
    _init_git_repo(wt_crash)
    manifest_crash = {
        "name": "resume-crash-running-wt",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_crash"),
        "concurrency": {"max_exec": 2, "max_review": 2},
        "models": {"executor": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L1", "nodes": ["N1"], "worktree": str(wt_crash)},
            {"id": "L2", "nodes": ["N2"], "worktree": str(wt_crash)},
        ],
        "nodes": [
            {"id": "N1", "lane": "L1", "prompt_text": "N1", "review_enabled": False},
            {"id": "N2", "lane": "L2", "prompt_text": "N2", "review_enabled": False},
        ],
    }
    spec_crash = load_dag_spec(manifest_crash, base_dir=tmp_path)
    st_crash = BeaconStore(spec_crash.run_dir, spec=spec_crash)
    st_crash.initialize(spec_crash, resume=False, mode="mock")
    (wt_crash / "crash_wip.txt").write_text("CRASH_WIP\n", encoding="utf-8")
    st_crash.write_exec("N1", ExecTag.RUNNING, "in progress before SIGKILL", {"lane": "L1"})

    crash_order: list[str] = []
    n1_saw_crash_wip = ""

    def handler_crash(req: ProviderRequest) -> ProviderResult:
        nonlocal n1_saw_crash_wip
        crash_order.append(req.node_id)
        if req.node_id == "N1":
            time.sleep(0.06)
            n1_saw_crash_wip = (wt_crash / "crash_wip.txt").read_text(encoding="utf-8")
        else:
            (wt_crash / "crash_wip.txt").write_text("CLOBBERED\n", encoding="utf-8")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", f"{req.node_id} ok")
        return ProviderResult(rc=0, elapsed_s=0.06, final_text="PROCEED")

    r_crash = DagRunner(spec_crash, backend=MockProviderBackend(handler_crash), poll_interval_s=0.01)
    s_crash = _run_with_timeout(r_crash, resume=True)
    assert s_crash.ok is True
    assert crash_order == ["N1", "N2"]
    assert n1_saw_crash_wip == "CRASH_WIP\n"

    # --- 2. AsyncAgentBackend mid-turn detach-pause sets interrupted_wip=True and pre-claims on resume ---
    wt_ap = tmp_path / "wt_async_pause"
    _init_git_repo(wt_ap)
    manifest_ap = {
        "name": "resume-async-pause-wt",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_ap"),
        "concurrency": {"max_exec": 2, "max_review": 2},
        "models": {"executor": {"provider": "agy", "model": "inherit", "warm_resume": True, "max_retries": 0, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L1", "nodes": ["N1"], "worktree": str(wt_ap)},
            {"id": "L2", "nodes": ["N2"], "worktree": str(wt_ap)},
        ],
        "nodes": [
            {"id": "N1", "lane": "L1", "prompt_text": "N1", "review_enabled": False},
            {"id": "N2", "lane": "L2", "prompt_text": "N2", "review_enabled": False},
        ],
    }
    spec_ap = load_dag_spec(manifest_ap, base_dir=tmp_path)
    ap_run1_nodes: list[str] = []

    def _ap_factory1(**_kw: Any):
        class _H:
            conversation_id = "agy-pause-1"

            async def __call__(self, prompt: str, schema: Any) -> str:
                del schema
                if "Execute N1" in prompt or prompt.endswith("N1") or "\nN1\n" in prompt or "N1" in prompt:
                    if "N2" not in prompt:
                        ap_run1_nodes.append("N1")
                        (wt_ap / "ap_wip.txt").write_text("AP_WIP\n", encoding="utf-8")
                        r_ap1.store.request_pause(immediate=True, detach=True)
                        await asyncio.sleep(2.0)
                        return "never"
                ap_run1_nodes.append("N2")
                _write_verdict(spec_ap.run_dir / "N2", "N2", "PROCEED", "N2")
                return "PROCEED"

        return _H()

    async def _run_ap1():
        loop = asyncio.get_running_loop()
        be = AsyncAgentBackend(_ap_factory1, loop=loop, poll_s=0.02)
        nonlocal r_ap1
        r_ap1 = DagRunner(spec_ap, backend=be, poll_interval_s=0.01)
        try:
            return await asyncio.to_thread(r_ap1.run, install_signals=False)
        finally:
            be.close()

    r_ap1: DagRunner
    s_ap1 = asyncio.run(_run_ap1())
    assert s_ap1.paused is True
    assert r_ap1.store.read_exec_tag("N1", allow_override=False) == ExecTag.PAUSED
    assert r_ap1.store.read_json("N1").get("interrupted_wip") is True
    assert not r_ap1.store.read_json("N1").get("paused_mid_turn")
    if "N2" in ap_run1_nodes:
        r_ap1.store.rollback_closure(spec_ap, "N2", reason="reset N2 before resume")

    # Verify N1 is pre-claimed on resume and beats N2!
    ap2_order: list[str] = []
    n1_saw_ap_wip = ""

    def _ap_factory2(**_kw: Any):
        class _H2:
            async def __call__(self, prompt: str, schema: Any) -> str:
                del schema
                nonlocal n1_saw_ap_wip
                if "N2" not in prompt:
                    ap2_order.append("N1")
                    await asyncio.sleep(0.06)
                    n1_saw_ap_wip = (wt_ap / "ap_wip.txt").read_text(encoding="utf-8")
                    _write_verdict(spec_ap.run_dir / "N1", "N1", "PROCEED", "N1 ok")
                    return "PROCEED"
                ap2_order.append("N2")
                (wt_ap / "ap_wip.txt").write_text("CLOBBERED\n", encoding="utf-8")
                _write_verdict(spec_ap.run_dir / "N2", "N2", "PROCEED", "N2 ok")
                return "PROCEED"

        return _H2()

    async def _run_ap2():
        loop = asyncio.get_running_loop()
        be = AsyncAgentBackend(_ap_factory2, loop=loop, poll_s=0.02)
        r_ap2 = DagRunner(spec_ap, backend=be, poll_interval_s=0.01)
        try:
            return await asyncio.to_thread(r_ap2.run, resume=True, install_signals=False)
        finally:
            be.close()

    s_ap2 = asyncio.run(_run_ap2())
    assert s_ap2.ok is True
    assert ap2_order == ["N1", "N2"]
    assert n1_saw_ap_wip == "AP_WIP\n"

    # --- 3. pending_audit resume claims worktree atomically so peer lane cannot overlap verifier ---
    wt_pa = tmp_path / "wt_pending_audit"
    _init_git_repo(wt_pa)
    manifest_pa = {
        "name": "resume-pending-audit-wt",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_pa_claim"),
        "concurrency": {"max_exec": 2, "max_review": 2},
        "models": {"executor": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L1", "nodes": ["N0", "N1"]},
            {"id": "L2", "nodes": ["N2"], "worktree": str(wt_pa)},
        ],
        "nodes": [
            {"id": "N0", "lane": "L1", "prompt_text": "N0", "review_enabled": False},
            {"id": "N1", "lane": "L1", "worktree": str(wt_pa), "prompt_text": "N1", "review_enabled": False},
            {"id": "N2", "lane": "L2", "hard_deps": ["N0"], "prompt_text": "N2", "review_enabled": False},
        ],
    }
    spec_pa = load_dag_spec(manifest_pa, base_dir=tmp_path)
    st_pa = BeaconStore(spec_pa.run_dir, spec=spec_pa)
    st_pa.initialize(spec_pa, resume=False, mode="mock")
    _write_verdict(spec_pa.run_dir / "N1", "N1", "PROCEED", "N1 done before audit interrupt")
    from fast_agent.evidence import digest as _ev_digest, evidence_files as _ev_files

    st_pa.write_exec(
        "N1",
        ExecTag.PAUSED,
        "Verification interrupted",
        {
            "lane": "L1",
            "pending_audit": {"rc": 0, "elapsed_s": 0.1, "session_id": None, "resumed": False, "timed_out": False},
            "pending_digest": _ev_digest(_ev_files(spec_pa.run_dir / "N1")),
        },
    )

    in_n1_audit = threading.Event()
    audit_overlap = False
    n1_audit_held_wt = False
    orig_pre_audit = DagRunner._pre_audit

    def spy_pre_audit(self_r: DagRunner, node: Any):
        nonlocal n1_audit_held_wt
        if node.id == "N1":
            with self_r._worktree_lock:
                n1_audit_held_wt = "N1" in self_r._active_worktree_execs.get(wt_pa.resolve(), set())
            in_n1_audit.set()
            time.sleep(0.08)
            in_n1_audit.clear()
        return orig_pre_audit(self_r, node)

    monkeypatch.setattr(DagRunner, "_pre_audit", spy_pre_audit)

    def handler_pa(req: ProviderRequest) -> ProviderResult:
        nonlocal audit_overlap
        if req.node_id == "N2":
            if in_n1_audit.is_set():
                audit_overlap = True
            _write_verdict(req.node_dir, "N2", "PROCEED", "N2")
            return ProviderResult(rc=0, elapsed_s=0.05, final_text="PROCEED")
        if req.node_id == "N0":
            _write_verdict(req.node_dir, "N0", "PROCEED", "N0")
            return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")
        raise AssertionError(f"pending_audit resume must not re-invoke {req.node_id}")

    r_pa = DagRunner(spec_pa, backend=MockProviderBackend(handler_pa), poll_interval_s=0.01)
    s_pa = _run_with_timeout(r_pa, resume=True)
    assert s_pa.ok is True
    assert n1_audit_held_wt is True, "N1 did not hold worktree claim during pending_audit verification!"
    assert audit_overlap is False, "N2 overlapped N1 pending_audit verification on shared worktree!"


def test_async_mid_turn_stop_preserves_interrupted_wip_and_external_wt_dirty_notice_under_forbid_repo_edits(
    tmp_path: Path,
) -> None:
    """R7 P1-1 & P1-2: Async mid-turn STOP protects WIP on resume (even with L2 before L1), and external worktrees emit dirty notice under default forbid_repo_edits=True."""
    # --- P1-1: AsyncAgentBackend mid-turn STOP -> `--resume` with L2 declared BEFORE L1 on shared worktree ---
    wt_stop = tmp_path / "wt_async_stop"
    _init_git_repo(wt_stop)
    manifest_stop = {
        "name": "resume-async-stop-wt",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_async_stop"),
        "concurrency": {"max_exec": 2, "max_review": 2},
        "models": {"executor": {"provider": "agy", "model": "inherit", "warm_resume": True, "max_retries": 0, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L2", "nodes": ["N2"], "worktree": str(wt_stop)},
            {"id": "L1", "nodes": ["N1"], "worktree": str(wt_stop)},
        ],
        "nodes": [
            {"id": "N2", "lane": "L2", "prompt_text": "Execute N2", "review_enabled": False},
            {"id": "N1", "lane": "L1", "prompt_text": "Execute N1", "review_enabled": False},
        ],
    }
    spec_stop = load_dag_spec(manifest_stop, base_dir=tmp_path)
    run1_nodes: list[str] = []

    def _stop_factory1(**_kw: Any):
        class _H:
            conversation_id = "agy-stop-1"

            async def __call__(self, prompt: str, schema: Any) -> str:
                del schema
                if "Execute N1" in prompt:
                    run1_nodes.append("N1")
                    (wt_stop / "wip.txt").write_text("N1_UNCOMMITTED_WIP\n", encoding="utf-8")
                    r_stop1.store.request_stop()
                    await asyncio.sleep(2.0)
                    return "never"
                run1_nodes.append("N2")
                _write_verdict(spec_stop.run_dir / "N2", "N2", "PROCEED", "N2")
                return "PROCEED"

        return _H()

    async def _run_stop1():
        loop = asyncio.get_running_loop()
        be = AsyncAgentBackend(_stop_factory1, loop=loop, poll_s=0.02)
        nonlocal r_stop1
        r_stop1 = DagRunner(spec_stop, backend=be, poll_interval_s=0.01)
        try:
            return await asyncio.to_thread(r_stop1.run, install_signals=False)
        finally:
            be.close()

    r_stop1: DagRunner
    asyncio.run(_run_stop1())
    assert r_stop1.store.read_exec_tag("N1", allow_override=False) == ExecTag.STOPPED
    assert r_stop1.store.read_json("N1").get("interrupted_wip") is True
    assert r_stop1._has_inflight_worktree_wip(spec_stop.node_by_id["N1"]) is True
    if "N2" in run1_nodes:
        r_stop1.store.rollback_closure(spec_stop, "N2", reason="reset N2 before resume")

    run2_order: list[str] = []
    n1_saw = ""

    def _stop_factory2(**_kw: Any):
        class _H2:
            async def __call__(self, prompt: str, schema: Any) -> str:
                del schema
                nonlocal n1_saw
                if "Execute N1" in prompt:
                    run2_order.append("N1")
                    await asyncio.sleep(0.06)
                    n1_saw = (wt_stop / "wip.txt").read_text(encoding="utf-8")
                    _write_verdict(spec_stop.run_dir / "N1", "N1", "PROCEED", "N1 ok")
                    return "PROCEED"
                run2_order.append("N2")
                (wt_stop / "wip.txt").write_text("CLOBBERED_BY_N2\n", encoding="utf-8")
                _write_verdict(spec_stop.run_dir / "N2", "N2", "PROCEED", "N2 ok")
                return "PROCEED"

        return _H2()

    async def _run_stop2():
        loop = asyncio.get_running_loop()
        be = AsyncAgentBackend(_stop_factory2, loop=loop, poll_s=0.02)
        r_stop2 = DagRunner(spec_stop, backend=be, poll_interval_s=0.01)
        try:
            return await asyncio.to_thread(r_stop2.run, resume=True, install_signals=False)
        finally:
            be.close()

    s_stop2 = asyncio.run(_run_stop2())
    assert s_stop2.ok is True
    assert run2_order == ["N1", "N2"], f"Peer lane L2 clobbered stopped WIP owner N1: {run2_order}"
    assert n1_saw == "N1_UNCOMMITTED_WIP\n"

    # --- P1-2: Default audit.forbid_repo_edits=True + explicit external worktree emits dirty quarantine notice ---
    main_repo = tmp_path / "main_repo_ro"
    ext_wt = tmp_path / "ext_wt_rw"
    _init_git_repo(main_repo)
    _init_git_repo(ext_wt)
    b_prompts: list[str] = []
    events: list[dict[str, Any]] = []
    manifest_ext = {
        "name": "ext-wt-default-forbid-edits",
        "repo_dir": str(main_repo),
        "run_dir": str(tmp_path / "run_ext_dirty"),
        "models": {"executor": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []}},
        # Omit forbid_repo_edits so default True applies!
        "audit": {"required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A", "B"], "worktree": str(ext_wt)}],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "A", "review_enabled": False},
            {"id": "B", "lane": "L0", "soft_deps": ["A"], "prompt_text": "B", "review_enabled": False},
        ],
    }
    spec_ext = load_dag_spec(manifest_ext, base_dir=tmp_path)
    assert spec_ext.audit.forbid_repo_edits is True

    def handler_ext(req: ProviderRequest) -> ProviderResult:
        if req.node_id == "A":
            (ext_wt / "dirty_a.py").write_text("broken = True\n", encoding="utf-8")
            return ProviderResult(rc=-1, elapsed_s=100.0, timed_out=True, stderr_tail="timed out")
        b_prompts.append(req.prompt_text)
        _write_verdict(req.node_dir, "B", "PROCEED", "B handled dirty external wt")
        return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")

    r_ext = DagRunner(spec_ext, backend=MockProviderBackend(handler_ext), poll_interval_s=0.01, event_sink=events.append)
    _run_with_timeout(r_ext)
    assert r_ext.store.read_exec_tag("A") == ExecTag.ERROR
    assert r_ext.store.read_exec_tag("B") == ExecTag.PROCEED
    assert len(b_prompts) == 1 and "Dirty Worktree Quarantine Notice" in b_prompts[0] and "dirty_a.py" in b_prompts[0]
    assert any(e["kind"] == "WORKTREE_DIRTY_HANDOFF_NOTICE" and e["node"] == "B" for e in events)


def test_stop_during_waiting_hw_and_multi_interrupt_resume_preserve_worktree_wip_preclaim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R8 P1-1 & P1-2: STOP during WAITING_HW and multi-interrupt resume-lane detach both keep worktree WIP pre-claim."""
    monkeypatch.setattr(DagRunner, "_reconcile", lambda *a, **kw: None)

    # --- P1-1: STOP during WAITING_HW unlinks .hw_wait but preserves interrupted_wip -> resume pre-claims N1 ---
    wt_hw = tmp_path / "wt_hw_stop"
    _init_git_repo(wt_hw)
    (wt_hw / "wip_hw.txt").write_text("HW_UNCOMMITTED_WIP\n", encoding="utf-8")
    manifest_hw = {
        "name": "stop-during-waiting-hw-wt",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_hw_stop"),
        "concurrency": {"max_exec": 2, "max_review": 2},
        "hw_park": {"enabled": True, "poll_s": 0.02},
        "models": {"executor": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L2", "nodes": ["N2"], "worktree": str(wt_hw)},
            {"id": "L1", "nodes": ["N1"], "worktree": str(wt_hw)},
        ],
        "nodes": [
            {"id": "N2", "lane": "L2", "prompt_text": "N2", "review_enabled": False},
            {"id": "N1", "lane": "L1", "prompt_text": "N1", "review_enabled": False},
        ],
    }
    spec_hw = load_dag_spec(manifest_hw, base_dir=tmp_path)
    st_hw = BeaconStore(spec_hw.run_dir, spec=spec_hw)
    st_hw.initialize(spec_hw, resume=False, mode="mock")
    st_hw.write_exec(
        "N1",
        ExecTag.WAITING_HW,
        "Waiting on fast-worker: hw-stop-1",
        {"lane": "L1", "waiting_hw": True, "hw_jobs": ["hw-stop-1"], "park_cycle": 1},
    )
    hw_wait_p = spec_hw.run_dir / "beacons" / ".hw_wait" / st_hw.run_id / "N1" / "exec.json"
    hw_wait_p.parent.mkdir(parents=True, exist_ok=True)
    hw_wait_p.write_text(json.dumps({"jobs": [{"job_id": "hw-stop-1", "state": "running"}]}), encoding="utf-8")

    def poll_and_stop(_repo: Path, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        r_stop.store.request_stop()
        return {jid: {"job_id": jid, "state": "running"} for jid in job_ids}

    r_stop = DagRunner(spec_hw, backend=MockProviderBackend(), poll_interval_s=0.01, hw_poller=poll_and_stop)
    _run_with_timeout(r_stop, resume=True)
    assert not hw_wait_p.exists()
    assert r_stop.store.read_exec_tag("N1", allow_override=False) == ExecTag.STOPPED
    assert r_stop.store.read_json("N1").get("interrupted_wip") is True
    assert r_stop._has_inflight_worktree_wip(spec_hw.node_by_id["N1"]) is True

    hw_resume_order: list[str] = []
    n1_saw_hw = ""

    def handler_hw2(req: ProviderRequest) -> ProviderResult:
        nonlocal n1_saw_hw
        hw_resume_order.append(req.node_id)
        if req.node_id == "N1":
            time.sleep(0.05)
            n1_saw_hw = (wt_hw / "wip_hw.txt").read_text(encoding="utf-8")
        else:
            (wt_hw / "wip_hw.txt").write_text("CLOBBERED_BY_N2\n", encoding="utf-8")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", f"{req.node_id} ok")
        return ProviderResult(rc=0, elapsed_s=0.05, final_text="PROCEED")

    r_hw2 = DagRunner(spec_hw, backend=MockProviderBackend(handler_hw2), poll_interval_s=0.01)
    s_hw2 = _run_with_timeout(r_hw2, resume=True)
    assert s_hw2.ok is True
    assert hw_resume_order == ["N1", "N2"]
    assert n1_saw_hw == "HW_UNCOMMITTED_WIP\n"

    # --- P1-2: Multi-interrupt resume (crashed RUNNING / interrupted_wip -> Run 2 paused L1 + DETACH -> Run 3 resume) ---
    wt_m = tmp_path / "wt_multi_int"
    _init_git_repo(wt_m)
    (wt_m / "multi_wip.txt").write_text("MULTI_RUN_WIP\n", encoding="utf-8")
    manifest_m = {
        "name": "multi-interrupt-wip-preclaim",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_multi_int"),
        "concurrency": {"max_exec": 2, "max_review": 2},
        "models": {"executor": {"provider": "mock", "max_retries": 0, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L0", "nodes": ["N0"]},
            {"id": "L2", "nodes": ["N2"], "worktree": str(wt_m)},
            {"id": "L1", "nodes": ["N1"], "worktree": str(wt_m)},
        ],
        "nodes": [
            {"id": "N0", "lane": "L0", "prompt_text": "N0", "review_enabled": False},
            {"id": "N2", "lane": "L2", "prompt_text": "N2", "review_enabled": False},
            {"id": "N1", "lane": "L1", "prompt_text": "N1", "review_enabled": False},
        ],
    }
    spec_m = load_dag_spec(manifest_m, base_dir=tmp_path)
    st_m = BeaconStore(spec_m.run_dir, spec=spec_m)
    st_m.initialize(spec_m, resume=False, mode="mock")
    # Run 1 crashed while N1 was RUNNING with dirty WIP; L1 and L2 are paused for Run 2 (only L0 resumed).
    st_m.write_exec("N1", ExecTag.RUNNING, "crashed mid-turn", {"lane": "L1"})
    st_m.request_pause(lane_id="L1")
    st_m.request_pause(lane_id="L2")

    def handler_m2(req: ProviderRequest) -> ProviderResult:
        assert req.node_id == "N0"
        _write_verdict(req.node_dir, "N0", "PROCEED", "N0 done in run2")
        # Wait briefly so L1 reaches on_hold PAUSED, then detach Run 2!
        time.sleep(0.05)
        r_m2.store.request_pause(immediate=True, detach=True)
        return ProviderResult(rc=0, elapsed_s=0.05, final_text="PROCEED")

    r_m2 = DagRunner(spec_m, backend=MockProviderBackend(handler_m2), poll_interval_s=0.01)
    s_m2 = r_m2.run(resume=True, install_signals=False, resume_lane="L0")
    assert s_m2.paused is True
    assert r_m2.store.read_json("N1").get("interrupted_wip") is True
    assert r_m2._has_inflight_worktree_wip(spec_m.node_by_id["N1"]) is True

    # Run 3 (`--resume`, all lanes unpaused): N1 MUST STILL pre-claim wt_m ahead of L2/N2!
    m3_order: list[str] = []
    n1_saw_m3 = ""

    def handler_m3(req: ProviderRequest) -> ProviderResult:
        nonlocal n1_saw_m3
        m3_order.append(req.node_id)
        if req.node_id == "N1":
            time.sleep(0.05)
            n1_saw_m3 = (wt_m / "multi_wip.txt").read_text(encoding="utf-8")
        else:
            (wt_m / "multi_wip.txt").write_text("CLOBBERED_IN_RUN3\n", encoding="utf-8")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", f"{req.node_id} ok")
        return ProviderResult(rc=0, elapsed_s=0.05, final_text="PROCEED")

    r_m3 = DagRunner(spec_m, backend=MockProviderBackend(handler_m3), poll_interval_s=0.01)
    s_m3 = _run_with_timeout(r_m3, resume=True)
    assert s_m3.ok is True
    assert m3_order == ["N1", "N2"], f"Peer lane L2 clobbered multi-interrupt WIP owner N1: {m3_order}"
    assert n1_saw_m3 == "MULTI_RUN_WIP\n"


def test_wip_flag_survives_session_drop_and_multi_implicit_owners_block_explicit_repo_peer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R9 P1-1 & P1-2: In-flight WIP survives rotated-session/no-hw-park detach, and two implicit repo_dir WIP owners both block an explicit repo_dir peer on resume."""
    monkeypatch.setattr(DagRunner, "_reconcile", lambda *a, **kw: None)

    # --- P1-1: PAUSED(paused_mid_turn=True) with cleared lane session -> resume+DETACH -> resume pre-claims A ---
    wt1 = tmp_path / "wt_rot_sess"
    _init_git_repo(wt1)
    (wt1 / "wip.txt").write_text("A_ROTATED_WIP\n", encoding="utf-8")
    m1 = {
        "name": "rotated-session-wip-preserve",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_rot"),
        "concurrency": {"max_exec": 2, "max_review": 2},
        "models": {"executor": {"provider": "mock", "warm_resume": True, "max_retries": 0, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L2", "nodes": ["B"], "worktree": str(wt1)},
            {"id": "L1", "nodes": ["A"], "worktree": str(wt1)},
        ],
        "nodes": [
            {"id": "B", "lane": "L2", "prompt_text": "B", "review_enabled": False},
            {"id": "A", "lane": "L1", "prompt_text": "A", "review_enabled": False},
        ],
    }
    spec1 = load_dag_spec(m1, base_dir=tmp_path)
    st1 = BeaconStore(spec1.run_dir, spec=spec1)
    st1.initialize(spec1, resume=False, mode="mock")
    # Seed mid-turn PAUSED with a session ID no longer matching lane_sessions (simulating rotated/cleared session).
    st1.write_exec("A", ExecTag.PAUSED, "Paused mid-turn", {"lane": "L1", "paused_mid_turn": True, "session_id": "stale-sess-1"})
    st1.request_pause(lane_id="L1")
    st1.request_pause(lane_id="L2")

    # Run 2: A enters on_hold (after continued downgrades to False due to missing session), then detaches!
    def _detach_on_paused(ev: dict[str, Any]) -> None:
        if ev["kind"] == "NODE_PAUSED" and ev.get("node") == "A":
            r1_detach.store.request_pause(immediate=True, detach=True)

    r1_detach = DagRunner(spec1, backend=MockProviderBackend(), poll_interval_s=0.01, event_sink=_detach_on_paused)
    s1_det = r1_detach.run(resume=True, install_signals=False, resume_lane="NONE")
    assert s1_det.paused is True
    assert r1_detach.store.read_json("A").get("interrupted_wip") is True
    assert r1_detach._has_inflight_worktree_wip(spec1.node_by_id["A"]) is True

    # Run 3: full resume -> A MUST pre-claim wt1 ahead of L2/B!
    r1_order: list[str] = []
    a_saw = ""

    def h1(req: ProviderRequest) -> ProviderResult:
        nonlocal a_saw
        r1_order.append(req.node_id)
        if req.node_id == "A":
            time.sleep(0.05)
            a_saw = (wt1 / "wip.txt").read_text(encoding="utf-8")
        else:
            (wt1 / "wip.txt").write_text("CLOBBERED\n", encoding="utf-8")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", f"{req.node_id} ok")
        return ProviderResult(rc=0, elapsed_s=0.05, final_text="PROCEED")

    r1_go = DagRunner(spec1, backend=MockProviderBackend(h1), poll_interval_s=0.01)
    assert _run_with_timeout(r1_go, resume=True).ok is True
    assert r1_order == ["A", "B"], f"B clobbered rotated-session WIP owner A: {r1_order}"
    assert a_saw == "A_ROTATED_WIP\n"

    # --- P1-2: Two co-running implicit repo_dir WIP owners (A, B) BOTH pre-claim and block explicit repo_dir peer C ---
    repo2 = tmp_path / "repo_multi_implicit"
    _init_git_repo(repo2)
    (repo2 / "b_wip.txt").write_text("B_IMPLICIT_WIP\n", encoding="utf-8")
    m2 = {
        "name": "multi-implicit-blocks-explicit-repo",
        "repo_dir": str(repo2),
        "run_dir": str(tmp_path / "run_multi_imp"),
        "concurrency": {"max_exec": 3, "max_review": 3},
        "models": {"executor": {"provider": "mock", "max_retries": 1, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L1", "nodes": ["A"]},
            {"id": "L2", "nodes": ["B"]},
            {"id": "L3", "nodes": ["C"], "worktree": str(repo2)},
        ],
        "nodes": [
            {"id": "A", "lane": "L1", "prompt_text": "A", "review_enabled": False},
            {"id": "B", "lane": "L2", "prompt_text": "B", "review_enabled": False},
            {"id": "C", "lane": "L3", "prompt_text": "C", "review_enabled": False},
        ],
    }
    spec2 = load_dag_spec(m2, base_dir=tmp_path)
    st2 = BeaconStore(spec2.run_dir, spec=spec2)
    st2.initialize(spec2, resume=False, mode="mock")
    # Seed BOTH implicit A and implicit B as crashed RUNNING, with B having an active retry cooldown!
    st2.write_exec("A", ExecTag.RUNNING, "A crashed", {"lane": "L1"})
    st2.write_exec("B", ExecTag.RUNNING, "B crashed in retry", {"lane": "L2"})
    b_retry = spec2.run_dir / "beacons" / ".retries" / st2.run_id / "B" / "exec.json"
    b_retry.parent.mkdir(parents=True, exist_ok=True)
    b_retry.write_text(json.dumps({"attempt": 1, "fallback_used": False, "retry_at": time.time() + 0.15}), encoding="utf-8")

    m2_order: list[str] = []
    b_saw = ""

    def h2(req: ProviderRequest) -> ProviderResult:
        nonlocal b_saw
        m2_order.append(req.node_id)
        if req.node_id == "B":
            b_saw = (repo2 / "b_wip.txt").read_text(encoding="utf-8")
        elif req.node_id == "C":
            (repo2 / "b_wip.txt").write_text("CLOBBERED_BY_C\n", encoding="utf-8")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", f"{req.node_id} ok")
        return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")

    r2 = DagRunner(spec2, backend=MockProviderBackend(h2), poll_interval_s=0.01, retry_backoff_base_s=0.01)
    assert _run_with_timeout(r2, resume=True).ok is True
    # A finishes fast while B is still in 0.15s cooldown; C MUST STILL wait until B completes!
    assert m2_order.index("B") < m2_order.index("C"), f"Explicit peer C clobbered second implicit WIP owner B: {m2_order}"
    assert b_saw == "B_IMPLICIT_WIP\n"


def test_capture_git_wip_handles_non_utf8_diff_and_non_ascii_status_without_crashing(tmp_path: Path) -> None:
    """R10 P1 fix: Non-UTF-8 tracked diffs and non-ASCII filenames never drop timeout WIP or trigger LANE_EXCEPTION."""
    wt = tmp_path / "wt_non_utf8"
    _init_git_repo(wt)
    # Track an ASCII file, then modify it with ISO-8859-1 bytes (invalid UTF-8, no NUL -> text diff from git).
    fixture = wt / "fixture.txt"
    fixture.write_bytes(b"line1\n")
    subprocess.run(["git", "add", "fixture.txt"], cwd=str(wt), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add fixture"], cwd=str(wt), check=True, capture_output=True)
    subprocess.run(["git", "config", "core.quotePath", "false"], cwd=str(wt), check=True, capture_output=True)

    prompts_a: list[str] = []
    prompts_b: list[str] = []
    events: list[dict[str, Any]] = []
    manifest = {
        "name": "non-utf8-wip-capture",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_non_utf8"),
        "models": {"executor": {"provider": "mock", "max_retries": 1, "skills": [], "lens_skills": []}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A", "B", "C"], "worktree": str(wt)}],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "A", "review_enabled": False},
            {"id": "B", "lane": "L0", "soft_deps": ["A"], "prompt_text": "B", "review_enabled": False},
            {"id": "C", "lane": "L0", "prompt_text": "C", "review_enabled": False},
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.node_id == "A":
            prompts_a.append(req.prompt_text)
            fixture.write_bytes(b"line1\ncaf\xe9 = 1\n")  # invalid UTF-8 byte 0xe9
            (wt / "café_untracked.py").write_text("x = 1\n", encoding="utf-8")
            return ProviderResult(rc=-1, elapsed_s=10.0, timed_out=True, stderr_tail="timeout")
        if req.node_id == "B":
            prompts_b.append(req.prompt_text)
        _write_verdict(req.node_dir, req.node_id, "PROCEED", f"{req.node_id} ok")
        return ProviderResult(rc=0, elapsed_s=0.01, final_text="PROCEED")

    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.01, retry_backoff_base_s=0.01, event_sink=events.append)
    _run_with_timeout(runner)
    # A's retry received Timeout WIP Continuation Context (not silently swallowed on UnicodeDecodeError!).
    assert len(prompts_a) == 2
    assert "Timeout WIP Continuation Context" in prompts_a[1]
    assert "fixture.txt" in prompts_a[1]
    assert any(e["kind"] == "TIMEOUT_WIP_CAPTURED" and e["node"] == "A" for e in events)
    # B received Dirty Worktree Quarantine Notice and neither B nor C hit LANE_EXCEPTION!
    assert runner.store.read_exec_tag("B") == ExecTag.PROCEED
    assert runner.store.read_exec_tag("C") == ExecTag.PROCEED
    assert len(prompts_b) == 1 and "Dirty Worktree Quarantine Notice" in prompts_b[0]
    assert not any(e["kind"] == "LANE_EXCEPTION" for e in events)
