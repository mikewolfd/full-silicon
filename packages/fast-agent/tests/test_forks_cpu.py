"""An executor can branch from a saved briefing without extending sibling histories."""

from dataclasses import replace
import json
import sys
import threading

import pytest

from fast_agent.models import DagValidationError, load_dag_spec
from fast_agent.providers import MockProviderBackend, ProviderResult
from fast_agent.runner import DagRunner

BASE = "12345678-1234-4000-8000-123456789abc"


def manifest():
    return {
        "models": {"executor": {"provider": "mock", "lens_skills": []}},
        "lanes": [{"id": "L", "nodes": ["A", "B"], "fork_from": BASE}],
        "nodes": [{"id": n, "lane": "L", "prompt_text": "Task {{NODE_ID}}"} for n in ("A", "B")],
        "audit": {"forbid_repo_edits": False},
    }


def runner_for(tmp_path, config, handler=None):
    return DagRunner(load_dag_spec(config, base_dir=tmp_path), backend=MockProviderBackend(handler),
                     poll_interval_s=0.005, retry_backoff_base_s=0)


def normal(req):
    return MockProviderBackend().invoke(req, None)


@pytest.mark.parametrize("provider", ["codex", "claude"])
@pytest.mark.parametrize("automatic", [False, True])
def test_native_cli_forks_each_sibling_from_same_briefing(tmp_path, monkeypatch, provider, automatic):
    # Actual subprocess launch with no API calls or access to saved conversations.
    binary = tmp_path / provider
    binary.write_text(f"#!{sys.executable}\n" + r"""
import json, pathlib, sys
args = sys.argv[1:]
prompt = sys.stdin.read()
if "Survey the codebase" in prompt:
    assert "--add-dir" not in args
    base = "12345678-1234-4000-8000-123456789abc"
    if args[0] == "exec":
        assert "read-only" in args and "fork" not in args
        print(json.dumps({"type":"thread.started", "thread_id":base}))
        print(json.dumps({"type":"item.completed","item":{"type":"agent_message","text":"codebase map"}}))
    else:
        assert "--fork-session" not in args and "Read,Glob,Grep" in args
        print(json.dumps({"type":"result","result":"codebase map","session_id":base}))
    sys.exit()
node = "A" if "Task A" in prompt else "B"
assert "forked from a shared briefing" in prompt
sid = "child-" + node
if args[0] == "exec":
    assert "fork" in args and "resume" not in args and args[-1] == "-"
    parent = args[-2]
    print(json.dumps({"type":"thread.started", "thread_id":sid}))
else:
    assert "--fork-session" in args
    parent = args[args.index("--resume") + 1]
    print(json.dumps({"type":"result", "session_id":sid, "result":"done"}))
directory = pathlib.Path("run") / node
(directory / "verdict.json").write_text(json.dumps({
    "node_id":node, "tag":"PROCEED", "hard_invariants_ok":True, "negative_controls_passed":True,
}))
with open("trace", "a") as f:
    print(node, parent, file=f)
""")
    binary.chmod(0o755)
    config = with_survey() if automatic else manifest()
    config["models"]["executor"].update(provider=provider, binary=str(binary), mode="read-only")
    monkeypatch.setattr("fast_agent.runner.reconcile_jobs", lambda *args: [])
    runner = DagRunner(load_dag_spec(config, base_dir=tmp_path), poll_interval_s=0.005)
    assert runner.run(install_signals=False).ok
    assert (tmp_path / "trace").read_text().splitlines() == [f"A {BASE}", f"B {BASE}"]
    assert json.loads(runner.store.sessions_path.read_text())["L"] == {"exec:A": "child-A", "exec:B": "child-B"}


def test_late_self_fix_resumes_its_own_child_and_review_is_blind(tmp_path):
    config = manifest()
    config["models"]["reviewer"] = {"provider": "mock"}
    config["steal"] = {"enabled": True}
    second = threading.Event()

    def handle(req):
        if req.node_id == "B" and req.role == "exec":
            second.set()
        if req.node_id == "A" and req.role == "review":
            assert second.wait(3)
            return ProviderResult(rc=0, elapsed_s=0, final_text='```json\n{"node_id":"A","verdict":"NEEDS_FIX"}\n```')
        return normal(req)

    runner = runner_for(tmp_path, config, handle)
    assert runner.run(install_signals=False).ok
    a, b = [runner.store.read_json(nid)["session_id"] for nid in ("A", "B")]
    assert a != b
    fixes = [c for c in runner.backend.calls if c.role == "fix"]
    assert len(fixes) == 1 and fixes[0].resume_session == a
    for c in runner.backend.calls:
        assert c.fork_session == (BASE if c.role == "exec" else None)
        if c.role != "fix":
            assert c.resume_session not in {BASE, a, b}


def test_resume_continues_child_but_retry_rebranches(tmp_path):
    config = manifest()
    calls = []

    def handle(req):
        calls.append((req.node_id, req.fork_session, req.resume_session))
        if len(calls) == 1:
            runner.store.request_pause(immediate=True, detach=True)
            return ProviderResult(rc=-2, elapsed_s=0, paused=True, session_id="child-A")
        if len(calls) == 2:
            return ProviderResult(rc=-1, elapsed_s=0, timed_out=True, session_id="child-A")
        return normal(req)

    runner = runner_for(tmp_path, config, handle)
    assert runner.run(install_signals=False).paused
    resumed = runner_for(tmp_path, config, handle)
    assert resumed.run(install_signals=False, resume=True).ok
    assert calls == [("A", BASE, None), ("A", None, "child-A"), ("A", BASE, None), ("B", BASE, None)]


@pytest.mark.parametrize("bad", [BASE, BASE.upper(), None, "same-child"])
@pytest.mark.parametrize("warm", [False, True])
def test_no_approval_for_missing_parent_or_reused_child_id(tmp_path, bad, warm):
    def handle(req):
        return replace(normal(req), session_id=bad)

    config = manifest()
    config["models"]["executor"]["warm_resume"] = warm
    runner = runner_for(tmp_path, config, handle)
    summary = runner.run(install_signals=False)
    assert not summary.ok and runner.store.read_exec_tag("B") == "ERROR"
    assert len(runner.backend.calls) == 2
    assert all(req.fork_session == BASE and not req.resume_session for req in runner.backend.calls)


def test_changing_the_briefing_requires_a_new_run(tmp_path):
    config = manifest()
    assert runner_for(tmp_path, config).run(install_signals=False).ok
    config["lanes"][0]["fork_from"] = "abcdefab" + BASE[8:]
    with pytest.raises(DagValidationError, match="inputs changed"):
        runner_for(tmp_path, config).run(install_signals=False, resume=True)


@pytest.mark.parametrize("base", [None, 1, "", "--last", "a mutable name", "x" * 36])
def test_fork_requires_explicit_saved_id(tmp_path, base):
    config = manifest()
    config["lanes"][0]["fork_from"] = base
    with pytest.raises(DagValidationError, match="fork_from"):
        runner_for(tmp_path, config)


def test_forks_are_only_for_agent_lanes(tmp_path):
    config = manifest()
    config["nodes"][1]["command"] = ["true"]
    with pytest.raises(DagValidationError, match="fork_from"):
        runner_for(tmp_path, config)


def test_fork_and_cold_lanes_do_not_claim_warm_session_savings(tmp_path):
    config = manifest()
    assert runner_for(tmp_path, config).spec.cold_start_savings()["exec_cold_starts_saved"] == 0
    del config["lanes"][0]["fork_from"]
    assert runner_for(tmp_path, config).spec.cold_start_savings()["exec_cold_starts_saved"] == 1
    config["models"]["executor"]["warm_resume"] = False
    assert runner_for(tmp_path, config).spec.cold_start_savings()["exec_cold_starts_saved"] == 0


def with_survey():
    config = manifest()
    config["survey"] = True
    del config["lanes"][0]["fork_from"]
    return config


def test_one_survey_only_primary_executor_forks_across_lanes(tmp_path):
    config = with_survey()
    config["models"].update(planner={"provider": "mock"}, reviewer={"provider": "mock"})
    config["models"]["executor"].update(model="primary", extra_args=["unwanted"])
    config["steal"] = {"enabled": True}
    for name, override in (("C", {}), ("D", {"model": "other"}), ("E", {"provider": "claude", "model": "primary"})):
        config["lanes"].append({"id": name, "nodes": [name], "executor": {"provider": "mock", "model": "primary", **override}})
        config["nodes"].append({"id": name, "lane": name, "prompt_text": f"work on {name}"})
    config["nodes"].append({"id": "shell", "lane": "L", "command": ["true"]})
    config["lanes"][0]["nodes"].append("shell")

    runner = runner_for(tmp_path, config)
    summary = runner.run(install_signals=False)
    assert summary.ok
    survey, *agents = runner.backend.calls
    assert survey.role == "survey" and survey.role_config.model == "primary"
    assert survey.role_config.mode == "read-only" and survey.role_config.strict_mcp
    assert not survey.add_dirs and not survey.role_config.extra_args and not survey.resume_session
    assert all(c.role != "survey" for c in agents)
    record = json.loads(runner.store.survey_path.read_text())
    assert record["model"] == "primary"
    assert {c.role for c in agents} >= {"plan", "exec", "review", "steal"}
    assert {c.node_id for c in agents if c.fork_session} == {"A", "B", "C"}
    for call in agents:
        expected = call.role == "exec" and call.node_id in {"A", "B", "C"}
        assert call.fork_session == (record["session_id"] if expected else None)
        assert call.resume_session != record["session_id"]
        assert record["briefing"] not in call.prompt_text
    assert len({runner.store.read_json(n)["session_id"] for n in "ABC"}) == 3


def test_survey_flag_survives_cli_dry_run_and_resume(tmp_path, capsys):
    from fast_agent.cli import main

    config = with_survey()
    del config["survey"]
    path = tmp_path / "dag.json"
    path.write_text(json.dumps(config))
    run_dir = tmp_path / "run"
    survey = run_dir / "beacons/survey.json"
    assert main(["run", str(path), "--mock", "--dry-run", "--survey"]) == 0
    assert not survey.exists()
    capsys.readouterr()
    for _ in range(2):
        assert main(["resume", str(run_dir), "--mock", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"]
    assert survey.is_file()
    events = [json.loads(line)["kind"] for line in (run_dir / "events.jsonl").read_text().splitlines()]
    assert events.count("SURVEY_START") == events.count("SURVEY_DONE") == events.count("SURVEY_REUSED") == 1
    assert events.index("SURVEY_DONE") < events.index("EXEC_START")
    survey.write_text("{}")
    assert main(["resume", str(run_dir), "--mock"]) == 1
    assert "survey" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("failure", ["exit", "missing", "empty", "edited"])
def test_failed_survey_never_launches_a_task(tmp_path, failure):
    import subprocess

    if failure == "edited":
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)

    def handle(req):
        if failure == "edited":
            (tmp_path / "changed").touch()
        return ProviderResult(rc=int(failure == "exit"), elapsed_s=0,
                              session_id=None if failure == "missing" else BASE,
                              final_text="" if failure == "empty" else "Repository map")

    runner = runner_for(tmp_path, with_survey(), handle)
    with pytest.raises(DagValidationError, match="survey"):
        runner.run(install_signals=False)
    assert [c.role for c in runner.backend.calls] == ["survey"]
    assert not runner.store.survey_path.exists()


def test_interrupted_survey_restarts_before_any_execution(tmp_path):
    config = with_survey()

    def handle(req):
        first.store.request_pause(immediate=True, detach=True)
        return ProviderResult(rc=-2, elapsed_s=0, paused=True, session_id=BASE, final_text="partial")

    first = runner_for(tmp_path, config, handle)
    assert first.run(install_signals=False).paused
    assert not first.store.survey_path.exists()
    second = runner_for(tmp_path, config)
    assert second.run(resume=True, install_signals=False).ok
    assert [r.role for r in second.backend.calls] == ["survey", "exec", "exec"]
    assert second.backend.calls[1].fork_session != BASE


def test_survey_rejects_ambiguous_parent_and_missing_primary_executor(tmp_path):
    config = manifest()
    config["survey"] = True
    with pytest.raises(DagValidationError, match="fork_from"):
        runner_for(tmp_path, config)
    config = with_survey()
    config["lanes"][0]["executor"] = {"provider": "mock", "model": "other"}
    with pytest.raises(DagValidationError, match="primary"):
        runner_for(tmp_path, config)


def test_mock_survey_never_contacts_worker_across_replacement_and_resume(tmp_path):
    from fast_agent.cli import main

    worker = tmp_path / ".venv/bin/fast-worker"
    worker.parent.mkdir(parents=True)
    worker.write_text("#!/bin/sh\necho called > contacted\nexit 1\n")
    worker.chmod(0o755)
    path = tmp_path / "dag.json"
    path.write_text(json.dumps(with_survey()))
    for _ in range(2):
        assert main(["run", str(path), "--mock", "--quiet"]) == 0
    assert main(["resume", str(tmp_path / "run"), "--mock", "--quiet"]) == 0
    assert not (tmp_path / "contacted").exists()
    assert not (tmp_path / "run/beacons/.worker-cleanup-pending").exists()
