"""Regressions for retries, review gates, changed inputs and process ownership."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from fast_agent import hw
from fast_agent.audit import parse_exec_verdict, parse_plan_verdict, parse_review_verdict, run_deterministic_pre_audit
from fast_agent.cli import main
from fast_agent.models import AuditPolicy, DagValidationError, ExecTag, NodeSpec, PlanTag, ReviewTag, load_dag_spec
from fast_agent.providers import MockProviderBackend, ProviderResult
from fast_agent.runner import DagRunner


def manifest():
    return {
        "models": {role: {"provider": "mock", "lens_skills": []} for role in ("executor", "reviewer")},
        "audit": {"forbid_repo_edits": False},
        "nodes": [
            {"id": "A", "lane": "first", "prompt_text": "parent"},
            {"id": "B", "lane": "second", "prompt_text": "B input {{DEP_TAGS_JSON}}",
             "hard_deps": ["A"], "wait_review_of": ["A"], "review_enabled": False},
        ],
    }


def result(nid="A", **data):
    payload = json.dumps({"node_id": nid, **data})
    return ProviderResult(rc=0, elapsed_s=0.01, final_text=f"```json\n{payload}\n```")


def normal(req):
    return MockProviderBackend().invoke(req, None)


def run(root, handler=None, config=None, **kwargs):
    spec = load_dag_spec(config or manifest(), base_dir=root)
    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.005, retry_backoff_base_s=0, **kwargs)
    summary = runner.run(install_signals=False)
    return runner, summary


def assert_blocked(runner, summary):
    assert not summary.ok
    assert runner.store.read_exec_tag("A") == "ERROR"
    assert runner.store.read_exec_tag("B") == "SKIPPED_UPSTREAM_KILL"
    assert not any(c.node_id == "B" and c.role == "exec" for c in runner.backend.calls)


@pytest.mark.parametrize("key,value", [
    ("hard_invariants_ok", "false"), ("negative_controls_passed", "true"), ("hard_invariants_ok", 1),
    ("negative_controls_passed", None), ("node_id", "B"),
])
def test_proceed_requires_matching_id_and_true_booleans(tmp_path, key, value):
    data = dict(node_id="A", tag="PROCEED", hard_invariants_ok=True, negative_controls_passed=True)
    if value is None:
        data.pop(key)
    else:
        data[key] = value
    path = tmp_path / "verdict.json"
    path.write_text(json.dumps(data))
    verdict = parse_exec_verdict(node_id="A", verdict_path=path, fallback_text="", provider_rc=0, policy=AuditPolicy())
    assert verdict.tag == ExecTag.ERROR


@pytest.mark.parametrize("extra", [
    {"nid": "B"}, {"major_gaps": ["missing output"]}, {"critical_errors": ["failure"]},
    {"rerun_required": True}, {"recommended_beacon_tag": "KILL"}, {"rerun_required": "false"},
])
def test_contradictory_approval_does_not_clear_review(extra):
    text = result(verdict="PASS", **extra).final_text
    assert parse_review_verdict("A", None, text, 0, exec_tag=ExecTag.PROCEED).verdict == ReviewTag.ERROR


@pytest.mark.parametrize("tag", ["ABORT", "READY"])
def test_failed_planner_cannot_decide(tag):
    assert parse_plan_verdict("A", None, result(verdict=tag).final_text, 1).verdict == PlanTag.ERROR
    assert parse_plan_verdict("A", None, result("B", verdict=tag).final_text, 0).verdict == PlanTag.ERROR


@pytest.mark.parametrize("role", ["review", "fix", "recheck"])
def test_interim_success_on_failed_turn_is_never_approved(tmp_path, role):
    def handler(req):
        if req.role == "review" and role != "review":
            return result(verdict="NEEDS_FIX")
        res = normal(req)
        return replace(res, rc=1, timed_out=True) if req.role == role else res

    runner, summary = run(tmp_path, handler)
    assert_blocked(runner, summary)
    if role != "fix":
        assert sum(c.role == role for c in runner.backend.calls) == 2


@pytest.mark.parametrize("problem", ["deleted", "wrong_id", "no_rerun", "mismatch", "verify_failed", "bad_rerun_type"])
def test_fix_must_match_new_evidence(tmp_path, problem):
    config = manifest()
    if problem == "verify_failed":
        config["nodes"][0]["verify_cmd"] = [
            sys.executable, "-c", "import sys,pathlib; sys.exit((pathlib.Path(sys.argv[1])/'fix.json').exists())",
            "{{NODE_DIR}}",
        ]

    def handler(req):
        if req.role == "review":
            return result(verdict="NEEDS_FIX", rerun_required=problem == "no_rerun")
        res = normal(req)
        if req.role == "fix":
            if problem == "deleted":
                (req.node_dir / "verdict.json").unlink()
            edits = {"wrong_id": {"node_id": "B"}, "mismatch": {"new_verdict_tag": "KILL"},
                     "bad_rerun_type": {"rerun_executed": "true"}}
            path = req.node_dir / "fix.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), **edits.get(problem, {})}))
        return res

    runner, summary = run(tmp_path, handler, config)
    assert_blocked(runner, summary)
    assert runner.store.read_fix_tag("A") == "FAILED"


def test_second_fix_reads_the_latest_recheck_and_verifies_rerun(tmp_path):
    config = manifest()
    config["concurrency"] = {"max_fix_rounds": 2}
    checks = 0

    def handler(req):
        nonlocal checks
        if req.role == "review":
            return result(verdict="NEEDS_FIX")
        if req.role == "recheck":
            checks += 1
            if checks == 1:
                return result(verdict="NEEDS_FIX", major_gaps=["new finding"], rerun_required=True)
        if checks and req.role == "fix":
            (req.node_dir / "fix.json").write_text(json.dumps(
                {"status": "FIXED", "node_id": "A", "rerun_executed": True, "new_verdict_tag": "PROCEED"}))
            return result()
        return normal(req)

    runner, summary = run(tmp_path, handler, config)
    fixes = [c.prompt_text for c in runner.backend.calls if c.role == "fix"]
    assert len(fixes) == 2 and "/recheck.json" in fixes[1]
    assert checks == 2 and summary.ok


@pytest.mark.parametrize("output", ["verdict.json", "receipt.json"])
def test_transient_retry_cannot_inherit_failed_outputs(tmp_path, output):
    config = manifest()
    config["audit"]["required_artifacts"] = ["verdict.json", "receipt.json"]
    config["models"]["executor"]["max_retries"] = 1
    attempts = 0

    def handler(req):
        nonlocal attempts
        if req.node_id == "A" and req.role == "exec":
            attempts += 1
            if attempts == 1:
                normal(req)
                (req.node_dir / "receipt.json").write_text("first attempt")
                return ProviderResult(rc=1, elapsed_s=0.01, stderr_tail="HTTP 503")
            if output == "verdict.json":
                (req.node_dir / "receipt.json").write_text("second attempt")
                return result()
        return normal(req)

    runner, summary = run(tmp_path, handler, config)
    assert attempts == 2
    assert_blocked(runner, summary)
    assert output in runner.store.read_json("A")["audit"]["missing_artifacts"]


def test_fresh_run_cannot_inherit_receipt_or_override(tmp_path):
    config = manifest()
    config["audit"]["required_artifacts"] = ["verdict.json", "receipt.json"]

    def handler(req):
        if req.role == "exec":
            (req.node_dir / "receipt.json").write_text("prior run")
        return normal(req)

    first, summary = run(tmp_path, handler, config)
    assert summary.ok
    first.store.set_override("A", ExecTag.PROCEED)
    second, summary = run(tmp_path, config=config)
    assert_blocked(second, summary)
    assert not second.store.has_override("A")
    assert not (tmp_path / "run/A/receipt.json").exists()
    assert any((tmp_path / "run/history").rglob("receipt.json"))


def test_lane_reviewer_and_single_audit_per_execution(tmp_path):
    config = manifest()
    reviewer = config["models"].pop("reviewer")
    config["lanes"] = [{"id": "first", "nodes": ["A"], "reviewer": reviewer}, {"id": "second", "nodes": ["B"]}]
    config["nodes"][0]["verify_cmd"] = [
        sys.executable, "-c", "from pathlib import Path; Path('verified').touch(exist_ok=False)",
    ]
    runner, summary = run(tmp_path, config=config)
    assert summary.ok and (tmp_path / "verified").exists()
    assert runner.store.read_review_tag("A") == ReviewTag.PASS
    assert runner.store.read_json("A")["audit"]["verify_cmd_rc"] == 0
    assert all(not c.log_file.is_relative_to(c.node_dir) for c in runner.backend.calls)


def test_modification_during_review_blocks_use(tmp_path):
    def handler(req):
        if req.role == "review":
            (req.node_dir / "verdict.json").write_text("{}")
        return normal(req)

    assert_blocked(*run(tmp_path, handler))


@pytest.mark.parametrize("case", ["abort", "ready", "soft"])
def test_dependency_change_between_plan_and_execution(tmp_path, case):
    config = manifest()
    a, b = config["nodes"]
    planning = case != "soft"
    if planning:
        config["models"]["planner"] = {"provider": "mock", "lens_skills": []}
        config["concurrency"] = {"abort_on_plan_abort": True}
        a["plan_enabled"] = False
        b["plan_after"] = ["A"]
    else:
        b.update(hard_deps=[], soft_deps=["A"], wait_review_of=[])
    ready = threading.Event()
    observed = []

    def events(event):
        if event["kind"] == ("PLAN_DONE" if planning else "NODE_PAUSED") and event["node"] == "B":
            ready.set()
        if event["kind"] == "FIX_DONE" and not planning:
            runner.store.clear_pause(lane_id="second")

    def handler(req):
        if req.role == "exec" and req.node_id == "A":
            if not planning:
                runner.store.request_pause(lane_id="second")
            res = normal(req)
            if case == "abort":
                (req.node_dir / "verdict.json").write_text(json.dumps({"node_id": "A", "tag": "KILL"}))
            (req.node_dir / "input.txt").write_text("v1")
            return res
        if req.role == "plan":
            version = (req.run_dir / "A/input.txt").read_text()
            observed.append(version)
            tag = "ABORT" if runner.store.read_exec_tag("A") == "KILL" else "READY"
            return result("B", verdict=tag, summary=f"USE_INPUT_{version}")
        if req.role == "review":
            if not ready.wait(3):
                runner.store.clear_pause(lane_id="second")
                raise TimeoutError("Child was not planned or paused")
            return result(verdict="NEEDS_FIX")
        if req.role == "fix":
            tag = "PROCEED" if planning else "KILL"
            (req.node_dir / "input.txt").write_text("v2")
            (req.node_dir / "verdict.json").write_text(json.dumps(dict(
                node_id="A", tag=tag, hard_invariants_ok=True, negative_controls_passed=True)))
            (req.node_dir / "fix.json").write_text(json.dumps(dict(
                node_id="A", status="FIXED", new_verdict_tag=tag, rerun_executed=True)))
            return result()
        return normal(req)

    spec = load_dag_spec(config, base_dir=tmp_path)
    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.005, event_sink=events)
    summary = runner.run(install_signals=False)
    assert summary.ok and runner.store.read_exec_tag("B") == "PROCEED"
    prompts = [c.prompt_text for c in runner.backend.calls if c.node_id == "B" and c.role == "exec"]
    assert len(prompts) == 1
    if planning:
        assert observed == ["v1", "v2"]
        assert "USE_INPUT_v2" in prompts[0] and "USE_INPUT_v1" not in prompts[0]
    else:
        assert '"A": "KILL"' in prompts[0]


@pytest.mark.parametrize("bad", ["A.override", "A.ReView", "beacons", "status.md", "A.FIX", "a"])
def test_control_names_and_case_aliases_rejected(tmp_path, bad):
    config = manifest()
    config["nodes"][1]["id"] = bad
    with pytest.raises(DagValidationError):
        load_dag_spec(config, base_dir=tmp_path)


def test_declared_wait_without_reviewer_rejected(tmp_path):
    config = manifest()
    config["nodes"][0]["review_enabled"] = False
    with pytest.raises(DagValidationError, match="reviewer"):
        load_dag_spec(config, base_dir=tmp_path)


@pytest.mark.parametrize("change", ["command", "prompt", "artifact", "backend"])
def test_resume_rejects_mismatched_inputs_before_touching_state(tmp_path, change):
    config = manifest()
    prompt = tmp_path / "task.md"
    prompt.write_text("Original task")
    node = config["nodes"][0]
    del node["prompt_text"]
    node["prompt_file"] = "task.md"
    if change == "command":
        del node["prompt_file"]
        node["command"] = ["echo", "first"]
    runner, summary = run(tmp_path, config=config)
    assert summary.ok
    runner.store.request_stop()
    hold = runner.store.request_pause(detach=True)
    snapshot = runner.store.manifest_copy_path.read_bytes()
    if change == "prompt":
        prompt.write_text("New instructions")
    elif change == "command":
        node["command"][1] = "second"
    elif change == "artifact":
        (tmp_path / "run/A/verdict.json").write_text("{}")
    retry = DagRunner(load_dag_spec(config, base_dir=tmp_path),
                      backend=None if change == "backend" else MockProviderBackend())
    with pytest.raises(DagValidationError):
        retry.run(resume=True, install_signals=False)
    assert hold.is_file() and runner.store.stop_requested()
    assert runner.store.manifest_copy_path.read_bytes() == snapshot


def test_no_steal_overrides_node_and_survives_resume(tmp_path):
    config = manifest()
    config["nodes"][0]["steal_enabled"] = True
    config["steal"] = {"enabled": True}
    path = tmp_path / "dag.json"
    path.write_text(json.dumps(config))
    directory = tmp_path / "run"
    assert main(["run", str(path), "--mock", "--no-steal", "--quiet"]) == 0
    assert main(["resume", str(directory), "--mock", "--quiet"]) == 0
    assert not list(directory.glob("*/steal/steal.json"))
    assert main(["resume", str(directory), "--mock", "--steal", "--quiet"]) == 0
    assert (directory / "A/steal/steal.json").exists()


def test_verifier_timeout_kills_grandchild(tmp_path):
    child = "from pathlib import Path; import time; time.sleep(1.4); Path('late').touch()"
    parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); time.sleep(5)"
    node = NodeSpec(id="A", lane="L", title="parent", verify_cmd=(sys.executable, "-c", parent))
    audit = run_deterministic_pre_audit(
        repo_dir=tmp_path, node_dir=tmp_path, node=node,
        policy=AuditPolicy(verify_timeout_s=1, forbid_repo_edits=False, required_artifacts=()),
    )
    time.sleep(0.8)
    assert audit.verify_cmd_rc == -1 and not (tmp_path / "late").exists()


@pytest.mark.parametrize("role", ["exec", "fix"])
def test_interrupt_during_verify_resumes_only_verifier(tmp_path, role):
    config = manifest()
    script = """import pathlib,subprocess,sys,time
d = pathlib.Path(sys.argv[1])
if (d/'fix.json').exists() == (sys.argv[2] == 'fix') and not pathlib.Path('began').exists():
    subprocess.Popen([sys.executable, '-c', "import pathlib,time; time.sleep(1); pathlib.Path('late').touch()"])
    (d/'logs').mkdir(exist_ok=True)
    (d/'logs/checks.log').write_text('partial')
    pathlib.Path('began').touch()
    time.sleep(8)
if pathlib.Path('began').exists() and (d/'fix.json').exists() == (sys.argv[2] == 'fix'):
    assert not (d/'logs/checks.log').exists()
    (d/'logs/checks.log').write_text('complete')
"""
    config["nodes"][0]["verify_cmd"] = [sys.executable, "-c", script, "{{NODE_DIR}}", role]
    spec = load_dag_spec(config, base_dir=tmp_path)

    def handler(req):
        if role == "fix" and req.role == "review":
            return result(verdict="NEEDS_FIX")
        return normal(req)

    backend = MockProviderBackend(handler)
    runner = DagRunner(spec, backend=backend, poll_interval_s=0.01)

    def interrupt():
        for _ in range(500):
            if (tmp_path / "began").exists():
                runner.store.request_pause(immediate=True, detach=True)
                break
            time.sleep(0.01)

    thread = threading.Thread(target=interrupt)
    thread.start()
    first = runner.run(install_signals=False)
    thread.join()
    assert first.paused
    log = spec.run_dir / "A/logs/checks.log"
    assert not log.exists()
    assert [p.read_text() for p in (spec.run_dir / "history").rglob("checks.log")] == ["partial"]
    resumed = DagRunner(spec, backend=backend, poll_interval_s=0.01).run(resume=True, install_signals=False)
    assert resumed.ok and log.read_text() == "complete"
    assert sum(c.role == role and c.node_id == "A" for c in backend.calls) == 1
    time.sleep(1.1)
    assert not (tmp_path / "late").exists()


def test_reconcile_only_cancels_exact_active_owners(tmp_path, monkeypatch):
    owner = hw.worker_owner("run1", "A", "exec")
    jobs = [
        {"job_id": key, "spec": {"owner": source}, "state": state}
        for key, source, state in [
            ("j1", owner, "queued"), ("j2", owner, "running"), ("j3", owner, "succeeded"),
            ("j4", hw.worker_owner("run1", "A", "fix"), "running"), ("j5", owner + "-other", "running"),
        ]
    ]
    cancelled = []

    def command(cmd, **kwargs):
        if cmd[1] == "cancel":
            cancelled.append(cmd[2])
            return hw.subprocess.CompletedProcess(cmd, 0)
        else:
            return hw.subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({
                "running": True, "jobs": [job for job in jobs if job["job_id"] not in cancelled]}))

    monkeypatch.setattr(hw, "resolve_fast_worker_bin", lambda path: path / "fast-worker")
    monkeypatch.setattr(hw, "run_capture_in_group", command)
    assert hw.reconcile_jobs(tmp_path, {owner}, "test") == ["j1", "j2"]
    assert cancelled == ["j1", "j2"]


def test_real_interim_assistant_pass_then_timeout(tmp_path, monkeypatch):
    # A real CLI process prints a plausible result before it stops responding.
    monkeypatch.setattr(hw, "resolve_fast_worker_bin", lambda path: None)
    reviewer = tmp_path / "reviewer"
    event = {"type": "assistant", "session_id": "fixture",
             "message": {"content": [{"type": "text", "text": result(verdict="PASS").final_text}]}}
    reviewer.write_text(f"#!{sys.executable}\nimport time,sys\nsys.stdin.read()\nprint({json.dumps(event)!r}, flush=True)\ntime.sleep(8)\n")
    reviewer.chmod(0o700)
    config = manifest()
    config["models"] = {
        "executor": {"provider": "command"},
        "reviewer": {"provider": "claude", "binary": str(reviewer), "timeout_s": 1, "max_retries": 1, "lens_skills": []},
    }
    for item in config["nodes"]:
        del item["prompt_text"]
        item["command"] = [
            sys.executable, "-c",
            "import os,pathlib,sys,json; d=pathlib.Path(sys.argv[1]); (d/'owner').write_text(os.environ['FAST_WORKER_OWNER']); "
            "(d/'verdict.json').write_text(json.dumps(dict(node_id=d.name, tag='PROCEED', "
            "hard_invariants_ok=True,negative_controls_passed=True)))", "{{NODE_DIR}}",
        ]
    runner = DagRunner(load_dag_spec(config, base_dir=tmp_path), poll_interval_s=0.01, retry_backoff_base_s=0.01)
    summary = runner.run(install_signals=False)
    assert not summary.ok and runner.store.read_review_tag("A") == "ERROR"
    assert runner.store.read_exec_tag("B") == "SKIPPED_UPSTREAM_KILL"
    assert (tmp_path / "run/A/owner").read_text() == hw.worker_owner(runner.store.run_id, "A", "exec")
    assert not (tmp_path / "run/B/owner").exists()
    assert not list((tmp_path / "run/A").glob("*.log"))
    log = next((tmp_path / "run/transcripts").glob("*/A/review.log")).read_text()
    assert log.count("=== TIMEOUT") == 2
    assert main(["resume", str(tmp_path / "run"), "--manifest", str(_write_manifest(tmp_path, config)), "--mock", "-q"]) != 0


def _write_manifest(root: Path, config):
    path = root / "dag.json"
    path.write_text(json.dumps(config))
    return path


def test_timeout_cannot_be_recertified_by_a_fixer(tmp_path):
    def handler(req):
        if req.role == "review":
            return result(verdict="NEEDS_FIX")
        res = normal(req)
        if req.node_id == "A" and req.role == "exec":
            return replace(res, rc=-1, timed_out=True)
        return res

    runner, summary = run(tmp_path, handler)
    assert_blocked(runner, summary)
    assert runner.store.read_fix_tag("A") == "FAILED"


@pytest.mark.parametrize("lost", ["disabled", "missing", "changed"])
def test_cold_restart_after_pause_never_inherits_output(tmp_path, lost):
    config = manifest()
    config["models"]["executor"]["warm_resume"] = lost != "disabled"
    spec = load_dag_spec(config, base_dir=tmp_path)

    def partial(req):
        res = normal(req)
        first.store.request_pause(immediate=True, detach=True)
        return replace(res, paused=True, rc=-2)

    first = DagRunner(spec, backend=MockProviderBackend(partial), poll_interval_s=0.01)
    assert first.run(install_signals=False).paused
    if lost == "missing":
        first.store.sessions_path.unlink()
    if lost == "changed":
        first.store.set_lane_session("first", "exec", "different")
    second = DagRunner(spec, backend=MockProviderBackend(lambda r: result() if r.role == "exec" else normal(r)), poll_interval_s=0.01)
    assert_blocked(second, second.run(resume=True, install_signals=False))
    assert not (tmp_path / "run/A/verdict.json").exists()


def test_override_is_authoritative_only_until_cleared(tmp_path):
    config = manifest()
    config["nodes"] = config["nodes"][:1]
    spec = load_dag_spec(config, base_dir=tmp_path)
    runner = DagRunner(spec, backend=MockProviderBackend(), poll_interval_s=0.01)
    runner.store.initialize(spec)
    runner.store.set_override("A", ExecTag.PROCEED)
    assert runner.run(resume=True, install_signals=False).ok
    assert not runner.backend.calls
    runner.store.clear_override("A")
    assert runner.store.read_exec_tag("A") != ExecTag.PROCEED
    assert runner.run(resume=True, install_signals=False).ok
    assert [c.role for c in runner.backend.calls] == ["exec", "review"]


def test_missing_canonical_json_is_not_a_resume_checkpoint(tmp_path):
    runner, summary = run(tmp_path)
    assert summary.ok
    (runner.store.beacons_dir / "A.beacon.json").unlink()
    (tmp_path / "run/A/verdict.json").unlink()
    with pytest.raises(DagValidationError, match="Cannot trust"):
        runner.run(resume=True, install_signals=False)


def test_new_manifest_cannot_archive_unrelated_directory(tmp_path):
    runner, summary = run(tmp_path)
    assert summary.ok
    path = runner.spec.run_dir / "docs/notes.md"
    path.parent.mkdir()
    path.write_text("preserve")
    config = manifest()
    config["nodes"][1]["id"] = "docs"
    with pytest.raises(DagValidationError, match="unmanaged"):
        run(tmp_path, config=config)
    assert path.read_text() == "preserve"


def test_evidence_is_checked_again_before_next_consumer(tmp_path):
    config = manifest()
    config["nodes"].insert(1, {"id": "D", "lane": "second", "prompt_text": "intervening work",
                               "hard_deps": ["A"], "wait_review_of": ["A"], "review_enabled": False})

    def handler(req):
        if req.role == "exec" and req.node_id == "D":
            (req.run_dir / "A/verdict.json").write_text("{}")
        return normal(req)

    runner, summary = run(tmp_path, handler, config)
    assert not summary.ok
    assert not any(c.node_id == "B" for c in runner.backend.calls)


def test_forbidden_commit_is_visible_even_if_git_status_clean(tmp_path):
    def commit(value):
        (tmp_path / "tracked").write_text(value)
        subprocess.run(["git", "add", "tracked"], cwd=tmp_path, check=True)
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
                        "commit", "-qm", value], cwd=tmp_path, check=True)

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    commit("initial")
    config = manifest()
    config["audit"]["forbid_repo_edits"] = True

    def handler(req):
        if req.node_id == "A" and req.role == "exec":
            commit("change")
        return normal(req)

    runner, summary = run(tmp_path, handler, config)
    assert_blocked(runner, summary)
    assert "HEAD" in runner.store.read_json("A")["audit"]["unexpected_git_changes"][0]


def test_timeout_has_bounded_cooldown_then_retry(tmp_path):
    config = manifest()
    config["models"]["executor"]["max_retries"] = 3
    delays = []
    attempts = 0

    def handler(req):
        nonlocal attempts
        if req.node_id == "A" and req.role == "exec":
            attempts += 1
            if attempts <= 3:
                return ProviderResult(rc=-1, timed_out=True, elapsed_s=1)
        return normal(req)

    spec = load_dag_spec(config, base_dir=tmp_path)
    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.005, retry_backoff_base_s=0.01,
                       event_sink=lambda e: delays.append(e["backoff_s"]) if e["kind"] == "RETRY_COOLDOWN" else None)
    assert runner.run(install_signals=False).ok
    assert attempts == 4 and delays == [0.01, 0.02, 0.04]


@pytest.mark.parametrize("failure_check", [1, 2])
def test_cleanup_failure_prevents_retry_and_gated_child(tmp_path, monkeypatch, failure_check):
    config = manifest()
    attempts = []
    checks = []

    class Backend:
        def invoke(self, req, tracker, *, should_pause):
            attempts.append((req.node_id, req.role))
            if len(attempts) == 1:
                return ProviderResult(rc=1, elapsed_s=0.01, stderr_tail="HTTP 503")
            return normal(req)

    def reconcile(repo, owners, reason, pending):
        checks.append(owners)
        if len(checks) == failure_check:
            raise RuntimeError("Worker status unavailable")
        return []

    monkeypatch.setattr("fast_agent.runner.reconcile_jobs", reconcile)
    runner = DagRunner(load_dag_spec(config, base_dir=tmp_path), backend=Backend(), poll_interval_s=0.005, retry_backoff_base_s=0.01)
    summary = runner.run(install_signals=False)
    assert not summary.ok
    assert attempts == [("A", "exec")]
    assert checks[0] == {hw.worker_owner(runner.store.run_id, "A", "exec")}


def test_failed_process_group_cannot_overlap_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(hw, "resolve_fast_worker_bin", lambda path: None)
    executor = tmp_path / "provider"
    executor.write_text(f"#!{sys.executable}\n" + """
import pathlib, json, os, subprocess, sys, time
sys.stdin.read()
marker = pathlib.Path("pgid")
if not marker.exists():
    subprocess.Popen([sys.executable, "-c", "import time,pathlib; time.sleep(1); pathlib.Path('late').touch()"])
    marker.write_text(str(os.getpgrp()))
    print('HTTP 503', file=sys.stderr)
    sys.exit(1)
try:
    os.killpg(int(marker.read_text()), 0)
    sys.exit(2)
except ProcessLookupError:
    pass
pathlib.Path("run/A/verdict.json").write_text(json.dumps(dict(
    node_id="A",tag="PROCEED",hard_invariants_ok=True,negative_controls_passed=True)))
""")
    executor.chmod(0o700)
    config = manifest()
    config["nodes"] = config["nodes"][:1]
    config["nodes"][0]["review_enabled"] = False
    config["models"]["executor"] = {"provider": "codex", "binary": str(executor), "max_retries": 1}
    runner = DagRunner(load_dag_spec(config, base_dir=tmp_path), retry_backoff_base_s=0.02)
    assert runner.run(install_signals=False).ok
    time.sleep(1.1)
    assert not (tmp_path / "late").exists()
    assert not list((tmp_path / "run/.processes").glob("*.pgid"))



@pytest.mark.parametrize("immediate", [False, True])
def test_paused_retry_gives_other_lane_its_slot(tmp_path, immediate):
    config = manifest()
    config["concurrency"] = {"max_exec": 1}
    config["nodes"][0]["review_enabled"] = False
    config["nodes"][1].update(hard_deps=[], wait_review_of=[])
    calls = []

    def handler(req):
        calls.append(req.node_id)
        if calls == ["A"]:
            runner.store.request_pause(lane_id="first", immediate=immediate)
            runner.store.clear_pause(lane_id="second")
            return ProviderResult(rc=1, elapsed_s=0.01, stderr_tail="HTTP 503")
        if req.node_id == "B":
            runner.store.clear_pause(lane_id="first")
        return normal(req)

    def pause_second(event):
        if event["kind"] == "DAG_INIT":
            runner.store.request_pause(lane_id="second")

    runner = DagRunner(load_dag_spec(config, base_dir=tmp_path), backend=MockProviderBackend(handler),
                       poll_interval_s=0.005, retry_backoff_base_s=0.01, event_sink=pause_second)
    timer = threading.Timer(4, lambda: runner.store.request_stop("retry held a slot"))
    timer.start()
    try:
        assert runner.run(install_signals=False).ok
    finally:
        timer.cancel()
    assert calls == ["A", "B", "A"]


def test_resume_rejects_output_replaced_during_interrupted_audit(tmp_path, monkeypatch):
    runner = DagRunner(load_dag_spec(manifest(), base_dir=tmp_path),
                       backend=MockProviderBackend(), poll_interval_s=0.005)
    original = runner._pre_audit

    def interrupt(node):
        audit = original(node)
        runner.store.request_pause(immediate=True, detach=True)
        return replace(audit, interrupted=True, passed=False)

    monkeypatch.setattr(runner, "_pre_audit", interrupt)
    assert runner.run(install_signals=False).paused
    path = tmp_path / "run/A/verdict.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "summary": "different result"}))
    resumed = DagRunner(runner.spec, backend=MockProviderBackend(), poll_interval_s=0.01)
    assert_blocked(resumed, resumed.run(resume=True, install_signals=False))


def test_skip_due_to_transient_kill_does_not_waive_blocking_plan(tmp_path):
    config = manifest()
    a, b = config["nodes"]
    config["models"]["planner"] = {"provider": "mock", "lens_skills": []}
    a["plan_enabled"] = False
    b.update(wait_review_of=[], plan_after=["A"])
    config["nodes"].insert(1, {"id": "C", "lane": "second", "prompt_text": "wait",
                               "review_enabled": False, "plan_enabled": False})
    repaired = threading.Event()

    def handle(req):
        if req.node_id == "A" and req.role == "exec":
            (req.node_dir / "verdict.json").write_text(json.dumps(dict(node_id="A", tag="KILL")))
            return result()
        if req.role == "review":
            for _ in range(500):
                if runner.store.read_plan_tag("B") == PlanTag.SKIPPED:
                    return result(verdict="NEEDS_FIX")
                time.sleep(0.005)
            raise AssertionError("Planner did not see initial KILL")
        if req.role == "fix":
            normal(replace(req, role="exec"))
        if req.node_id == "C":
            assert repaired.wait(4)
        return normal(req)

    runner = DagRunner(load_dag_spec(config, base_dir=tmp_path), backend=MockProviderBackend(handle),
                       event_sink=lambda ev: repaired.set() if ev["kind"] == "FIX_DONE" else None, poll_interval_s=0.005)
    assert runner.run(install_signals=False).ok
    assert runner.store.read_plan_tag("B") == PlanTag.READY
    assert [r.role for r in runner.backend.calls if r.node_id == "B"] == ["plan", "exec"]


def test_existing_process_marker_prevents_overlap(tmp_path, monkeypatch):
    from fast_agent.providers import ProcessTracker

    runner, summary = run(tmp_path)
    assert summary.ok
    path = tmp_path / "run/.processes/12345.pgid"
    path.parent.mkdir(exist_ok=True)
    path.touch()
    monkeypatch.setattr(ProcessTracker, "group_alive", staticmethod(lambda pid: pid == 12345))
    with pytest.raises(DagValidationError, match="still active"):
        runner.run(resume=True, install_signals=False)
    assert path.exists()
    monkeypatch.setattr(ProcessTracker, "group_alive", staticmethod(lambda pid: False))
    assert runner.run(resume=True, install_signals=False).ok
    assert not path.exists()



def test_cold_fix_cannot_certify_a_partial_edit(tmp_path):
    spec = load_dag_spec(manifest(), base_dir=tmp_path)

    def handler(req):
        if req.node_id == "A" and req.role == "exec":
            (req.node_dir / "verdict.json").write_text('{"node_id":"A","tag":"KILL"}')
            return result()
        if req.role == "review":
            return result(verdict="NEEDS_FIX")
        if req.role == "fix":
            normal(replace(req, role="exec"))
            first.store.request_pause(immediate=True, detach=True)
            return ProviderResult(rc=-2, paused=True, elapsed_s=0.01, session_id="partial")
        return normal(req)

    first = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.01)
    assert first.run(install_signals=False).paused
    first.store.sessions_path.unlink()
    resumed = DagRunner(spec, backend=MockProviderBackend(), poll_interval_s=0.01)
    resumed.run(resume=True, install_signals=False)
    assert resumed.store.read_fix_tag("A") == "FAILED"
    assert resumed.store.read_exec_tag("A") == "KILL"
    assert resumed.store.read_exec_tag("B") == "SKIPPED_UPSTREAM_KILL"
    assert not resumed.backend.calls


@pytest.mark.parametrize("role", ["review", "recheck"])
@pytest.mark.parametrize("recover", [True, False])
def test_detach_during_cooldown_preserves_single_review_retry(tmp_path, role, recover):
    count = 0

    def handler(req):
        nonlocal count
        if req.role == role:
            count += 1
            if count == 1 or not recover:
                return ProviderResult(rc=1, elapsed_s=0.01)
        if req.role == "review" and role == "recheck":
            return result(verdict="NEEDS_FIX")
        return normal(req)

    def detach(event):
        if event["kind"] == "RETRY_COOLDOWN":
            runner.store.request_pause(immediate=True, detach=True)

    runner = DagRunner(load_dag_spec(manifest(), base_dir=tmp_path), backend=MockProviderBackend(handler),
                       poll_interval_s=0.01, event_sink=detach)
    assert runner.run(install_signals=False).paused and count == 1
    resumed = DagRunner(runner.spec, backend=runner.backend, poll_interval_s=0.01)
    assert resumed.run(resume=True, install_signals=False).ok == recover
    assert count == 2


def test_hard_dependency_flips_during_retry_cooldown(tmp_path):
    config = manifest()
    config["nodes"][1]["wait_review_of"] = []
    cooling = threading.Event()
    flipped = threading.Event()

    def handler(req):
        if req.node_id == "B":
            return ProviderResult(rc=1, stderr_tail="HTTP 503", elapsed_s=0.01)
        if req.role == "review":
            assert cooling.wait(3)
            return result(verdict="NEEDS_FIX")
        if req.role == "fix":
            (req.node_dir / "verdict.json").write_text('{"node_id":"A","tag":"KILL"}')
            (req.node_dir / "fix.json").write_text('{"node_id":"A","status":"FIXED","new_verdict_tag":"KILL"}')
            return result()
        return normal(req)

    def events(ev):
        if ev["kind"] == "RETRY_COOLDOWN" and ev["node"] == "B":
            cooling.set()
            assert flipped.wait(3)
        if ev["kind"] == "FIX_DONE":
            flipped.set()

    runner, summary = run(tmp_path, handler, config, event_sink=events)
    assert runner.store.read_exec_tag("A") == "KILL"
    assert runner.store.read_exec_tag("B") == "SKIPPED_UPSTREAM_KILL"
    assert sum(req.node_id == "B" for req in runner.backend.calls) == 1



@pytest.mark.parametrize("role", ["exec", "plan", "fix"])
def test_detaching_does_not_reset_transport_retry_budget(tmp_path, role):
    config = manifest()
    config["nodes"] = config["nodes"][:1]
    config["models"]["executor"]["max_retries"] = 1
    if role == "plan":
        config["models"]["planner"] = {"provider": "mock", "max_retries": 1}
    attempts = 0

    def handler(req):
        nonlocal attempts
        if req.role == role:
            attempts += 1
            if attempts < 3:
                return ProviderResult(rc=1, stderr_tail="HTTP 503", elapsed_s=0.01)
        if role == "fix" and req.role == "review":
            return result(verdict="NEEDS_FIX")
        return normal(req)

    def detach(ev):
        if ev["kind"] == "RETRY_COOLDOWN":
            runner.store.request_pause(immediate=True, detach=True)

    runner = DagRunner(load_dag_spec(config, base_dir=tmp_path), backend=MockProviderBackend(handler),
                       retry_backoff_base_s=0.3, poll_interval_s=0.005, event_sink=detach)
    assert runner.run(install_signals=False).paused
    retry_at = json.loads(runner._retry_file(runner.spec.nodes[0], role).read_text())["retry_at"]
    resumed = DagRunner(runner.spec, backend=runner.backend, retry_backoff_base_s=0.01, poll_interval_s=0.005)
    summary = resumed.run(resume=True, install_signals=False)
    assert time.time() >= retry_at and attempts == 2
    if role == "plan":
        assert resumed.store.read_plan_tag("A") == "ERROR"
    else:
        assert not summary.ok


def test_unreviewed_dependency_cannot_publish_a_partial_fix(tmp_path):
    config = manifest()
    config["concurrency"] = {"review_gating": "none"}
    config["nodes"].insert(1, {"id": "C", "lane": "second", "prompt_text": "delay", "review_enabled": False})
    writing, consumed = threading.Event(), threading.Event()
    seen = []

    def handler(req):
        path = req.run_dir / "A/data"
        if req.node_id == "C":
            assert writing.wait(3)
        elif req.node_id == "B":
            seen.append(path.read_text())
            consumed.set()
        elif req.role == "exec":
            path.write_text("initial")
        elif req.role == "review":
            return result(verdict="NEEDS_FIX")
        elif req.role == "fix":
            path.write_text("partial edit")
            writing.set()
            consumed.wait(0.3)
            path.write_text("final")
        return normal(req)

    _, summary = run(tmp_path, handler, config)
    assert summary.ok and seen == ["final"]


def test_live_resume_validates_actual_inputs_and_mode(tmp_path):
    config = manifest()
    first = config["nodes"][0]
    first.pop("prompt_text")
    first["prompt_file"] = "first.md"
    prompt = tmp_path / "first.md"
    prompt.write_text("original")
    path = _write_manifest(tmp_path, config)
    spec = load_dag_spec(path)
    store = DagRunner(spec, backend=MockProviderBackend()).store
    lock = store.acquire_runner_lock()
    try:
        store.initialize(spec, mode="mock")
        pause = store.request_pause()
        args = ["resume", str(store.run_dir), "--quiet"]
        assert main(args) == 1 and pause.is_file()
        prompt.write_text("different")
        assert main([*args, "--mock"]) == 1 and pause.is_file()
        prompt.write_text("original")
        assert main([*args, "--mock"]) == 0 and not pause.exists()
    finally:
        store.release_runner_lock(lock)


@pytest.mark.parametrize("correction", ['{"node_id":"A","verdict":"NEEDS_FIX",}\n```', '{"node_id":"A"', '[]\n```'])
def test_invalid_final_correction_supersedes_earlier_approval(correction):
    text = result(verdict="PASS").final_text + "\n```json\n" + correction
    assert parse_review_verdict("A", None, text, 0).verdict == ReviewTag.ERROR


def test_interrupted_verifier_retains_upstream_invalidation(tmp_path, monkeypatch):
    config = manifest()
    config["concurrency"] = {"review_gating": "none"}
    runner = DagRunner(load_dag_spec(config, base_dir=tmp_path), backend=MockProviderBackend(), poll_interval_s=0.005)
    original = runner._pre_audit

    def interrupt(node):
        audit = original(node)
        if node.id == "B":
            runner.store.request_pause(immediate=True, detach=True)
            return replace(audit, interrupted=True, passed=False)
        return audit

    monkeypatch.setattr(runner, "_pre_audit", interrupt)
    assert runner.run(install_signals=False).paused
    checkpoint = runner.store.read_json("B")
    assert checkpoint["pending_audit"] and checkpoint["started_at"]
    assert runner.store.flag_downstream_invalidation("A", ExecTag.PROCEED, ExecTag.PROCEED) == ["B"]
    resumed = DagRunner(runner.spec, backend=runner.backend, poll_interval_s=0.005)
    summary = resumed.run(resume=True, install_signals=False)
    assert not summary.paused
    assert resumed.store.read_json("B")["started_at"] == checkpoint["started_at"]
    assert resumed.store.read_json("B")["upstream_invalidated_by"][0]["upstream"] == "A"
    assert sum(c.node_id == "B" for c in runner.backend.calls) == 1


def test_resume_retires_nonblocking_plan_for_finished_node(tmp_path):
    config = manifest()
    config["models"]["planner"] = {"provider": "mock"}
    config["nodes"][0]["wait_plan_before_exec"] = False
    runner, summary = run(tmp_path, config=config)
    assert summary.ok
    runner.store.write_plan("A", PlanTag.PAUSED, "Interrupted after execution", {"paused_mid_turn": True})
    for _ in range(2):
        resumed = DagRunner(runner.spec, backend=MockProviderBackend(), poll_interval_s=0.005)
        summary = resumed.run(resume=True, install_signals=False)
        assert summary.ok and not summary.paused
        assert resumed.store.read_plan_tag("A") == PlanTag.SKIPPED
        assert not resumed.backend.calls


@pytest.mark.parametrize("field,bad", [
    ("juice", 2), ("rind", "oops"), ("proposed_tickets", False),
    ("created_tickets", {}), ("registry_writebacks", None),
])
def test_bad_advisory_result_cannot_break_run_or_resume(tmp_path, field, bad):
    config = manifest()
    config["nodes"][0]["steal_enabled"] = True

    def handler(req):
        if req.role == "steal":
            data = {"node_id": "A", "verdict": "HARVESTED", "juice": ["unverified suggestion"], field: bad}
            (req.node_dir / "steal/steal.json").write_text(json.dumps(data))
            return result()
        return normal(req)

    runner, summary = run(tmp_path, handler, config)
    assert summary.ok and runner.store.read_steal_tag("A") == "ERROR"
    resumed = DagRunner(runner.spec, backend=MockProviderBackend(), poll_interval_s=0.005)
    assert resumed.run(resume=True, install_signals=False).ok
    index = (tmp_path / "run/steal_index.md").read_text()
    assert "ERROR" in index and "unverified suggestion" not in index


@pytest.mark.parametrize("offline_after_cancel", [True, False])
def test_offline_worker_cannot_confirm_cancellation(tmp_path, monkeypatch, offline_after_cancel):
    calls = []
    cancellations = []

    class Backend:
        def invoke(self, req, tracker, *, should_pause):
            calls.append(req)
            if len(calls) == 1:
                return ProviderResult(rc=1, elapsed_s=0.01, stderr_tail="HTTP 503")
            return normal(req)

    def command(cmd, **kwargs):
        if cmd[1] == "cancel":
            cancellations.append(cmd[2])
            return subprocess.CompletedProcess(cmd, 0)
        job = {"state": "running", "spec": {"owner": calls[0].worker_owner}, "job_id": "j1"}
        status = {"running": True, "jobs": [job]}
        if cancellations:
            status = {"running": not offline_after_cancel, "jobs": []}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(status))

    monkeypatch.setattr(hw, "resolve_fast_worker_bin", lambda path: path / "fast-worker")
    monkeypatch.setattr(hw, "run_capture_in_group", command)
    runner = DagRunner(load_dag_spec(manifest(), base_dir=tmp_path), backend=Backend(),
                       poll_interval_s=0.005, retry_backoff_base_s=0)
    summary = runner.run(install_signals=False)
    assert cancellations == ["j1"]
    assert summary.ok == (not offline_after_cancel)
    assert sum(c.role == "exec" and c.node_id == "A" for c in calls) == (1 if offline_after_cancel else 2)


@pytest.mark.parametrize("template,existing", [
    ("minimal", "dag.json"), ("minimal", "prompts/N2.md"), ("research-dag", "prompts/S2.md"),
])
def test_init_checks_all_outputs_before_writing(tmp_path, template, existing):
    path = tmp_path / existing
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("keep these edits")
    assert main(["init", str(tmp_path), "--template", template]) == 1
    assert path.read_text() == "keep these edits"
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [path]


def test_json_output_without_quiet_is_one_document(tmp_path, capsys):
    path = _write_manifest(tmp_path, manifest())
    directory = str(tmp_path / "run")
    for command, field in [
        (["run", str(path), "--mock", "--dry-run"], "dry_run"),
        (["run", str(path), "--mock"], "ok"),
        (["resume", directory, "--mock"], "ok"),
        (["beacon", "set", directory, "A", "KILL"], "override"),
        (["beacon", "clear", directory, "A"], "removed"),
    ]:
        assert main([*command, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)[field]
    for options in (["--watch"], ["--watch", "--fw"]):
        assert main(["status", directory, "--json", *options]) == 2
        out, err = capsys.readouterr()
        assert not out and "--watch" in err


@pytest.mark.parametrize("field", [
    "enabled", "create_tickets", "steal_enabled", "wait_plan_before_exec",
    "forbid_repo_edits", "recheck_after_fix", "warm_resume", "strict_mcp",
])
def test_permission_and_control_flags_reject_quoted_false(tmp_path, field):
    cfg = manifest()
    if field in {"enabled", "create_tickets"}:
        cfg["steal"] = {field: "false"}
    elif field in {"steal_enabled", "wait_plan_before_exec"}:
        cfg["nodes"][0][field] = "false"
    elif field in {"warm_resume", "strict_mcp"}:
        cfg["models"]["executor"][field] = "false"
    elif field == "forbid_repo_edits":
        cfg["audit"][field] = "false"
    else:
        cfg["concurrency"] = {field: "false"}
    with pytest.raises(DagValidationError, match=field):
        load_dag_spec(cfg, base_dir=tmp_path)


def test_shared_log_distinguishes_reused_directory_from_resume(tmp_path):
    first, summary = run(tmp_path)
    assert summary.ok
    resumed = DagRunner(first.spec, backend=MockProviderBackend(), poll_interval_s=0.005)
    assert resumed.run(install_signals=False, resume=True).ok
    second, summary = run(tmp_path)
    assert summary.ok
    current = json.loads(second.store.manifest_copy_path.read_text())["run_id"]
    assert first.store.run_id != current
    events = [json.loads(line) for line in second.store.events_path.read_text().splitlines()]
    assert [e["run_id"] for e in events if e["kind"] == "DAG_INIT"] == [first.store.run_id, first.store.run_id, current]
    assert {e["run_id"] for e in events} == {current, first.store.run_id}


@pytest.mark.parametrize("name,value", [
    ("allow_git_paths", "docs/**"), ("allow_git_paths", {"*": False}), ("allow_git_paths", [False]),
    ("required_artifacts", "verdict.json"), ("verify_cmd", "true"),
])
def test_audit_never_splits_a_scalar_into_individual_permissions(tmp_path, name, value):
    config = manifest()
    config["audit"] = {name: value}
    with pytest.raises(DagValidationError, match=name):
        load_dag_spec(config, base_dir=tmp_path)


@pytest.mark.parametrize("name", ["command", "verify_cmd", "hard_deps", "soft_deps", "wait_review_of", "plan_after"])
def test_node_lists_reject_single_strings(tmp_path, name):
    config = manifest()
    config["nodes"][1][name] = "A"
    with pytest.raises(DagValidationError, match=name):
        load_dag_spec(config, base_dir=tmp_path)


@pytest.mark.parametrize("source_dir", ["src", "docs"])
def test_repo_audit_checks_both_sides_of_a_move(tmp_path, source_dir):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    (tmp_path / "docs").mkdir()
    (tmp_path / "src").mkdir()
    source = f"{source_dir}/original.py"
    (tmp_path / source).write_text("value = 1")
    git("add", source)
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
        "commit", "-qm", "initial")
    config = manifest()
    config["audit"] = {"forbid_repo_edits": True, "allow_git_paths": ["docs/**"]}

    def handler(req):
        if req.node_id == "A" and req.role == "exec":
            git("mv", source, "docs/new.py")
        return normal(req)

    runner, summary = run(tmp_path, handler, config)
    if source_dir == "src":
        assert_blocked(runner, summary)
        changes = runner.store.read_json("A")["audit"]["unexpected_git_changes"]
        assert len(changes) == 1 and changes[0].endswith(source)
    else:
        assert summary.ok


def test_run_dir_cannot_exempt_entire_repo_from_audit(tmp_path):
    config = manifest()
    config["audit"]["forbid_repo_edits"] = True
    for root in (tmp_path, tmp_path.parent):
        with pytest.raises(DagValidationError, match="dedicated run_dir"):
            load_dag_spec(config, base_dir=tmp_path, run_dir_override=root)


@pytest.mark.parametrize("overrides", [[], ["--est-sec", "15"], ["--timeout-sec", "45"],
                                        ["--est-sec", "21", "--timeout-sec", "58"]])
def test_hw_run_respects_worker_profile_limits(tmp_path, overrides, capsys, monkeypatch):
    import shlex

    script = tmp_path / "script.py"
    script.touch()
    monkeypatch.delenv("EXTRA_FW_ARGS", raising=False)
    monkeypatch.setattr(hw, "resolve_fast_worker_bin", lambda path: path / "fast-worker")
    assert main(["hw-run", "--dry-run", "--target", "m4", "--node-id", "A",
                 "--profile", "express", *overrides, str(script)]) == 0
    argv = shlex.split(capsys.readouterr().out)
    assert argv[argv.index("--profile") + 1] == "express"
    for flag in ("--est-sec", "--timeout-sec"):
        assert argv.count(flag) == overrides.count(flag)
        if flag in overrides:
            assert argv[argv.index(flag) + 1] == overrides[overrides.index(flag) + 1]


@pytest.mark.parametrize("scope", ["node", "audit", "disabled"])
def test_mock_cleans_only_real_verifier_jobs(tmp_path, scope):
    # A fake coordinator exercises owner propagation, cancellation and confirmation.
    fw = tmp_path / ".venv/bin/fast-worker"
    fw.parent.mkdir(parents=True)
    fw.write_text(f"#!{sys.executable}\n" + """
import json, os, sys
from pathlib import Path
active = Path("active")
if sys.argv[1] == "submit":
    owner = os.environ["FAST_WORKER_OWNER"]
    active.write_text(owner)
    Path("owner").write_text(owner)
elif sys.argv[1] == "status":
    Path("observed").touch()
    jobs = [{"job_id":"other", "spec":{"owner":"unrelated"}, "state":"running"}]
    if active.exists():
        jobs.append({"job_id":"owned", "spec":{"owner":active.read_text()}, "state":"running"})
    print(json.dumps({"running": True, "jobs": jobs}))
elif sys.argv[1] == "cancel":
    assert sys.argv[2] == "owned"
    active.unlink()
""")
    fw.chmod(0o755)
    config = manifest()
    config["nodes"] = config["nodes"][:1]
    if scope != "disabled":
        target = config["audit"] if scope == "audit" else config["nodes"][0]
        target["verify_cmd"] = [str(fw), "submit"]
    path = _write_manifest(tmp_path, config)
    assert main(["run", str(path), "--mock", "--quiet"]) == 0
    assert (tmp_path / "observed").exists() == (scope != "disabled")
    assert not (tmp_path / "active").exists()
    if scope != "disabled":
        rid = json.loads((tmp_path / "run/dag_manifest.snapshot.json").read_text())["run_id"]
        assert (tmp_path / "owner").read_text() == hw.worker_owner(rid, "A", "verify")


def test_async_review_override_precedes_validation_and_survives_resume(tmp_path):
    config = manifest()
    del config["models"]["reviewer"]
    path = str(_write_manifest(tmp_path, config))
    directory = tmp_path / "run"
    assert main(["validate", path]) == 1
    assert main(["run", path, "--mock"]) == 1
    assert not directory.exists()
    assert main(["validate", path, "--async-reviews"]) == 0
    assert main(["run", path, "--async-reviews", "--mock", "--quiet"]) == 0
    assert main(["run", path, "--resume", "--mock", "--quiet"]) == 0
    assert main(["resume", str(directory), "--mock", "--quiet"]) == 0
    assert json.loads((directory / "dag_manifest.snapshot.json").read_text())["review_gating"] == "none"
    config["nodes"][1]["wait_review_of"] = ["missing"]
    _write_manifest(tmp_path, config)
    assert main(["validate", path, "--async-reviews"]) == 1


def test_unconfirmed_cleanup_survives_offline_resume_and_manifest_replacement(tmp_path, monkeypatch):
    """Neither dry run nor changing the task set can discard a known worker job."""
    calls = []
    coordinator = {"online": True, "cancel_ok": False, "active": True}
    cancels = []

    class Backend:
        def invoke(self, req, tracker, *, should_pause):
            calls.append(req)
            return normal(req)

    def command(cmd, **kwargs):
        if cmd[1] == "cancel":
            cancels.append(cmd[2])
            if not coordinator["cancel_ok"]:
                raise subprocess.CalledProcessError(1, cmd)
            coordinator["active"] = False
            return subprocess.CompletedProcess(cmd, 0)
        jobs = []
        if coordinator["online"] and coordinator["active"]:
            jobs.append({"job_id": "old", "spec": {"owner": calls[0].worker_owner}, "state": "running"})
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"running": coordinator["online"], "jobs": jobs}))

    monkeypatch.setattr(hw, "resolve_fast_worker_bin", lambda path: path / "fast-worker")
    monkeypatch.setattr(hw, "run_capture_in_group", command)
    config = manifest()
    config["nodes"] = config["nodes"][:1]
    config["nodes"][0]["review_enabled"] = False
    spec = load_dag_spec(config, base_dir=tmp_path)
    first = DagRunner(spec, backend=Backend())
    assert not first.run(install_signals=False).ok
    assert first.store.cleanup_pending.exists()
    saved = first.store.manifest_copy_path.read_bytes()

    other = tmp_path / "other"
    other.mkdir()
    changed = replace(spec, repo_dir=other)
    with pytest.raises(DagValidationError, match="another repository"):
        DagRunner(changed, backend=Backend()).run(install_signals=False)
    assert first.store.cleanup_pending.exists() and cancels == ["old"]

    coordinator["online"] = False
    with pytest.raises(DagValidationError, match="fast-worker"):
        DagRunner(spec, backend=Backend()).run(resume=True, install_signals=False)
    config["nodes"][0]["id"] = "Replacement"
    path = _write_manifest(tmp_path, config)
    assert main(["run", str(path), "--mock", "--dry-run"]) == 1
    replacement = load_dag_spec(path)
    with pytest.raises(DagValidationError, match="fast-worker"):
        DagRunner(replacement, backend=Backend()).run(install_signals=False)
    assert first.store.manifest_copy_path.read_bytes() == saved
    assert len(calls) == 1 and cancels == ["old"]

    coordinator.update(online=True, cancel_ok=True)
    assert DagRunner(replacement, backend=Backend()).run(install_signals=False).ok
    assert len(calls) == 2 and cancels == ["old", "old"]
    assert not first.store.cleanup_pending.exists() and not coordinator["active"]


@pytest.mark.parametrize("stage_another_hunk", [False, True])
def test_git_audit_protects_existing_partially_staged_work(tmp_path, stage_another_hunk):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    source = tmp_path / "two words.py"
    git("init", "-q")
    source.write_text("value = 0")
    git("add", source.name)
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false",
        "commit", "-qm", "initial")
    source.write_text("value = 1")
    git("add", source.name)
    source.write_text("value = 2")
    config = manifest()
    config["audit"]["forbid_repo_edits"] = True

    def handler(req):
        if stage_another_hunk and req.role == "exec" and req.node_id == "A":
            source.write_text("value = 3")
            git("add", source.name)
            source.write_text("value = 2")
        return normal(req)

    runner, summary = run(tmp_path, handler, config)
    if stage_another_hunk:
        assert_blocked(runner, summary)
        changes = runner.store.read_json("A")["audit"]["unexpected_git_changes"]
        assert len(changes) == 1 and source.name in changes[0]
    else:
        assert summary.ok


def test_fresh_run_archives_retired_nodes_and_allows_reintroducing_them(tmp_path):
    first, summary = run(tmp_path)
    assert summary.ok and first.store.read_exec_tag("B") == "PROCEED"
    root = first.spec.run_dir
    config = manifest()
    config["nodes"].pop()
    second, summary = run(tmp_path, config=config)
    assert summary.ok
    assert not (root / "B").exists() and second.store.read_exec_tag("B") is None
    assert not list((root / "beacons").glob("B.*"))
    saved = root / "history" / second.store.run_id
    assert (saved / "nodes/B/verdict.json").is_file()
    assert (saved / "beacons/B.beacon").read_text().startswith("PROCEED")
    third, summary = run(tmp_path)
    assert summary.ok and any(req.node_id == "B" for req in third.backend.calls)


def test_runner_lock_releases_on_pid_error_and_excludes_other_processes(tmp_path, monkeypatch):
    import os
    from fast_agent import beacons

    store = beacons.BeaconStore(tmp_path)
    with monkeypatch.context() as patch:
        def no_write(*args):
            raise OSError("failed writing PID")

        patch.setattr(beacons, "atomic_write_text", no_write)
        with pytest.raises(OSError, match="writing PID"):
            store.acquire_runner_lock()

    probe = [
        sys.executable, "-c",
        "from fast_agent.beacons import BeaconStore; from pathlib import Path; import sys; "
        "print(BeaconStore(Path(sys.argv[1])).live_runner_pid())", str(tmp_path),
    ]
    lock = store.acquire_runner_lock()
    try:
        assert (tmp_path / "runner.lock").is_file()
        assert subprocess.check_output(probe, text=True, timeout=10).strip() == str(os.getpid())
    finally:
        store.release_runner_lock(lock)
    assert subprocess.check_output(probe, text=True, timeout=10).strip() == "None"


def test_paused_child_rechecks_review_when_same_tag_override_clears(tmp_path):
    config = manifest()
    config["nodes"][0]["fix_enabled"] = False
    paused = threading.Event()
    reconsidered = threading.Event()
    observations = []

    def events(event):
        if event["node"] != "B":
            return
        if event["kind"] == "NODE_PAUSED":
            paused.set()
        if event["kind"] in {"EXEC_START", "EXEC_REEVALUATE"}:
            observations.append(event["kind"])
            reconsidered.set()

    def handler(req):
        if req.node_id == "A" and req.role == "exec":
            runner.store.request_pause(lane_id="second")
        if req.role == "review":
            runner.store.set_override("A", ExecTag.PROCEED)
            try:
                assert paused.wait(3)
            finally:
                runner.store.clear_override("A")
                runner.store.clear_pause(lane_id="second")
            assert reconsidered.wait(3)
            return result(verdict="NEEDS_FIX")
        return normal(req)

    spec = load_dag_spec(config, base_dir=tmp_path)
    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.005, event_sink=events)
    summary = runner.run(install_signals=False)
    assert observations == ["EXEC_REEVALUATE"]
    assert_blocked(runner, summary)


def test_cleared_override_requires_skipped_review_before_releasing_children(tmp_path):
    def handler(req):
        if req.node_id == "A" and req.role == "exec":
            runner.store.request_pause(lane_id="second")
            runner.store.set_override("A", ExecTag.PROCEED)
        return normal(req)

    def events(event):
        if event["node"] == "B" and event["kind"] == "NODE_PAUSED":
            end = time.monotonic() + 3
            while runner.store.read_review_tag("A") != "SKIPPED" and time.monotonic() < end:
                time.sleep(0.005)
            runner.store.clear_override("A")
            runner.store.clear_pause(lane_id="second")

    spec = load_dag_spec(manifest(), base_dir=tmp_path)
    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.005, event_sink=events)
    summary = runner.run(install_signals=False)
    assert not summary.ok and runner.store.read_exec_tag("A") == "STOPPED"
    assert runner.store.read_exec_tag("A", allow_override=False) == "PROCEED"
    assert [(c.node_id, c.role) for c in runner.backend.calls] == [("A", "exec")]
    resumed = DagRunner(spec, backend=MockProviderBackend(), poll_interval_s=0.005)
    assert resumed.run(resume=True, install_signals=False).ok
    assert [(c.node_id, c.role) for c in resumed.backend.calls] == [("A", "review"), ("B", "exec")]


@pytest.mark.parametrize("name", [None, "reports/run"])
def test_manifest_relative_output_is_stable_for_sibling_runs(tmp_path, name):
    (tmp_path / "repo").mkdir()
    config = manifest()
    config["repo_dir"] = "../repo"
    if name:
        config["run_dir"] = name
    results = []
    for directory in ("one", "two"):
        parent = tmp_path / directory
        parent.mkdir()
        path = _write_manifest(parent, config)
        dest = parent / (name or "run")
        assert load_dag_spec(path).run_dir == dest
        assert main(["run", str(path), "--mock", "--quiet"]) == 0
        assert load_dag_spec(path).run_dir == dest
        snapshot = dest / "dag_manifest.snapshot.json"
        results.append((snapshot, snapshot.read_bytes()))
    assert all(snapshot.read_bytes() == before for snapshot, before in results)
    assert not (tmp_path / "repo" / (name or "run")).exists()


def test_control_commands_reject_unknown_targets_without_writing(tmp_path):
    empty = tmp_path / "typo"
    assert main(["stop", str(empty)]) == 1
    assert main(["beacon", "set", str(empty), "A", "KILL"]) == 1
    assert not empty.exists()

    runner, summary = run(tmp_path)
    assert summary.ok
    directory = str(runner.spec.run_dir)
    runner.store.request_pause(lane_id="second")
    for args in (
        ["beacon", "get", directory, "typo"],
        ["beacon", "set", directory, "typo", "KILL"],
        ["beacon", "clear", directory, "typo"],
        ["pause", directory, "--lane", "typo", "--immediate", "--detach"],
        ["resume", directory, "--lane", "typo", "--no-relaunch"],
    ):
        assert main(args) == 1
    assert runner.store.paused_lanes() == ["PAUSE_second"]
    assert not runner.store.has_override("typo")


def test_worker_table_checks_checkout_and_reports_worker_errors(tmp_path, monkeypatch, capfd):
    for name in ("owning", "unrelated"):
        worker = tmp_path / name / ".venv/bin/fast-worker"
        worker.parent.mkdir(parents=True)
        worker.write_text(f"#!/bin/sh\necho worker-{name}\npwd\nexit 7\n")
        worker.chmod(0o755)

    repo = tmp_path / "owning"
    runner, summary = run(repo)
    assert summary.ok
    args = ["status", str(runner.spec.run_dir), "--fw"]
    monkeypatch.chdir(tmp_path / "unrelated")
    assert main(args) == 1
    assert "worker-unrelated" not in capfd.readouterr().out
    assert main([*args, "--repo-dir", str(repo)]) == 7
    assert f"worker-owning\n{repo}\n" in capfd.readouterr().out
    monkeypatch.chdir(repo)
    assert main(args) == 7
    assert "worker-owning" in capfd.readouterr().out


def test_evidence_is_stable_while_review_metadata_is_being_published(tmp_path, monkeypatch):
    import os
    from fast_agent.evidence import evidence_files

    observations = {}
    original = os.replace

    def inspect(source, destination):
        target = Path(destination)
        if target.name in {"review.md", "review.json"} and target.parent.name == "A":
            # Read at the instant the temporary file exists, just before publication.
            observations[target.name] = evidence_files(target.parent)
        return original(source, destination)

    monkeypatch.setattr(os, "replace", inspect)
    runner, summary = run(tmp_path)
    assert summary.ok
    expected = evidence_files(runner.spec.run_dir / "A")
    assert observations == {"review.md": expected, "review.json": expected}


@pytest.mark.parametrize("changed_by_fixer", [False, True])
def test_verifier_can_regenerate_only_its_own_unchanged_files_after_fix(tmp_path, changed_by_fixer):
    config = manifest()
    config["nodes"][0]["verify_cmd"] = [
        sys.executable, "-c",
        "from pathlib import Path; import sys; d = Path(sys.argv[1]); "
        "(d/'checks.log').write_text('fixed' if (d/'fix.json').exists() else 'initial')",
        "{{NODE_DIR}}",
    ]

    def handler(req):
        if req.role == "review":
            return result(verdict="NEEDS_FIX")
        if req.role == "fix" and changed_by_fixer:
            (req.node_dir / "checks.log").write_text("fixer input")
        return normal(req)

    runner, summary = run(tmp_path, handler, config)
    if changed_by_fixer:
        assert_blocked(runner, summary)
        assert "input changed" in runner.store.read_json("A")["audit"]["verify_cmd_tail"]
    else:
        assert summary.ok and runner.store.read_fix_tag("A") == "FIXED"
        assert (runner.spec.run_dir / "A/checks.log").read_text() == "fixed"
        assert [p.read_text() for p in (runner.spec.run_dir / "history").rglob("checks.log")] == ["initial"]


@pytest.mark.parametrize("when", ["review", "recheck", "before_child", "steal", "allowed"])
def test_git_guard_extends_through_review_child_launch_and_completion(tmp_path, when):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    source = tmp_path / "source.py"
    source.write_text("value = 1\n")
    subprocess.run(["git", "add", "source.py"], cwd=tmp_path, check=True)
    config = manifest()
    config["audit"]["forbid_repo_edits"] = True
    if when == "allowed":
        config["audit"]["allow_git_paths"] = ["source.py"]
    if when == "steal":
        config["nodes"].pop()
        config["steal"] = {"enabled": True}
    edits = []

    def edit():
        source.write_text("value = 2\n")
        edits.append(source)

    def events(event):
        if when == "before_child" and event["kind"] == "NODE_PAUSED" and event["node"] == "B":
            edit()
            runner.store.clear_pause(lane_id="second")

    def handler(req):
        if when == "before_child" and req.node_id == "A" and req.role == "exec":
            runner.store.request_pause(lane_id="second")
        if req.role == "review" and when == "recheck":
            return result(verdict="NEEDS_FIX")
        if req.role == when or (req.role == "review" and when == "allowed"):
            edit()
        return normal(req)

    runner = DagRunner(load_dag_spec(config, base_dir=tmp_path), backend=MockProviderBackend(handler),
                       poll_interval_s=0.005, event_sink=events)
    summary = runner.run(install_signals=False)
    assert edits == [source]
    assert summary.ok == (when == "allowed")
    if when != "allowed":
        assert not any(c.node_id == "B" and c.role == "exec" for c in runner.backend.calls)
    if when in {"review", "recheck"}:
        assert runner.store.read_exec_tag("A") == "ERROR"


@pytest.mark.parametrize("failure", ["invalid", "exception"])
def test_bad_plan_refresh_cannot_abort_execution_lane(tmp_path, failure):
    config = manifest()
    config["models"]["planner"] = {"provider": "mock"}
    config["concurrency"] = {"abort_on_plan_abort": True}
    config["nodes"] = [
        {"id": name, "lane": "L", "prompt_text": "test", "plan_enabled": name == "B",
         "hard_deps": ["A"] if name == "B" else [], "review_enabled": False}
        for name in "ABC"
    ]
    initial = threading.Event()
    planned = []

    def handle(req):
        if req.role == "plan":
            planned.append(req.node_id)
            if len(planned) == 1:
                return result("B", verdict="ABORT")
            if failure == "exception":
                raise RuntimeError("Planner unavailable")
            return result("B", verdict="READY", negative_controls=None)
        if req.node_id == "A":
            assert initial.wait(4)
        return normal(req)

    def event(rec):
        if rec["kind"] == "PLAN_DONE" and rec["node"] == "B":
            initial.set()

    runner, summary = run(tmp_path, handle, config, event_sink=event)
    assert planned == ["B", "B"] and runner.store.read_plan_tag("B") == "ERROR"
    assert summary.ok
    assert [r.node_id for r in runner.backend.calls if r.role == "exec"] == ["A", "B", "C"]


@pytest.mark.parametrize("change_during_review", [True, False])
def test_fallback_requires_original_kill_evidence(tmp_path, change_during_review):
    config = manifest()
    config["nodes"][1].update(hard_deps=[], soft_deps=["A"])
    config["nodes"][0]["verify_cmd"] = [sys.executable, "-c", "raise SystemExit(1)"]
    receipt = tmp_path / "run/A/receipt.json"
    consumed = []

    def handler(req):
        answer = normal(req)
        if req.role == "exec" and req.node_id == "A":
            receipt.write_text("original")
            (req.node_dir / "verdict.json").write_text('{"node_id":"A","tag":"KILL"}')
        elif req.role == "review" and change_during_review:
            receipt.write_text("changed")
        elif req.role == "exec" and req.node_id == "B":
            consumed.append(receipt.read_text())
        return answer

    runner, summary = run(tmp_path, handler, config)
    assert runner.store.read_exec_tag("A") == ExecTag.KILL
    assert not runner.store.read_json("A")["pre_audit_passed"]
    assert summary.ok is not change_during_review
    assert consumed == ([] if change_during_review else ["original"])
    receipt.write_text("changed again")
    with pytest.raises(DagValidationError, match="Cannot trust saved output for A"):
        runner.run(resume=True, install_signals=False)
