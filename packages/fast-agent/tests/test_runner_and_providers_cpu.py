"""Pure-CPU integration tests for DagRunner, warm lanes, mini-planners, reviews/fixers, providers, hw-run, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from fast_agent.beacons import BeaconStore, atomic_write_text
from fast_agent.cli import main as cli_main
from fast_agent.hw import build_fast_worker_command
from fast_agent.models import (
    EffortLevel,
    ExecTag,
    FixTag,
    NodeSpec,
    PermissionMode,
    PlanTag,
    ProviderKind,
    ReviewTag,
    RoleConfig,
    load_dag_spec,
)
from fast_agent.providers import (
    MockProviderBackend,
    ProviderRequest,
    ProviderResult,
    build_claude_command,
    build_codex_command,
    detect_loopback_proxy,
    parse_claude_stream_json,
    parse_codex_jsonl,
)
from fast_agent.runner import (
    DagRunner,
    PlanReadyDecision,
    ReadyDecision,
    evaluate_node_readiness,
    evaluate_plan_readiness,
)


def test_pure_readiness_evaluators() -> None:
    n = NodeSpec(
        id="B",
        lane="L0",
        title="B",
        prompt_text="x",
        hard_deps=("A",),
        soft_deps=("S",),
        wait_review_of=("A",),
        plan_enabled=True,
        plan_after=("S",),
        wait_plan_before_exec=True,
    )
    assert (
        evaluate_plan_readiness(n, dep_tags={"A": ExecTag.RUNNING, "S": ExecTag.PROCEED}, review_done={}, stop_requested=False)
        == PlanReadyDecision.RUN
    )
    assert (
        evaluate_plan_readiness(n, dep_tags={"A": ExecTag.KILL, "S": ExecTag.PROCEED}, review_done={"A": True}, stop_requested=False)
        == PlanReadyDecision.SKIP_UPSTREAM_KILL
    )
    # Wait until A review completes even if A is already PROCEED.
    assert (
        evaluate_node_readiness(
            n,
            dep_tags={"A": ExecTag.PROCEED, "S": ExecTag.KILL},
            review_done={"A": False},
            plan_done=True,
            plan_tag=PlanTag.READY,
            abort_on_plan_abort=True,
            manual_override=None,
            stop_requested=False,
        )
        == ReadyDecision.WAIT
    )
    # ABORT_BY_PLAN triggers when abort_on_plan_abort=True.
    assert (
        evaluate_node_readiness(
            n,
            dep_tags={"A": ExecTag.PROCEED, "S": ExecTag.KILL},
            review_done={"A": True},
            plan_done=True,
            plan_tag=PlanTag.ABORT,
            abort_on_plan_abort=True,
            manual_override=None,
            stop_requested=False,
        )
        == ReadyDecision.ABORT_BY_PLAN
    )


def test_full_dag_warm_lanes_mini_planner_review_fix_flip_and_kill_cascade(tmp_path: Path) -> None:
    """Exercises:
    - Lane L0: E0 (PROCEED) -> E1 (initially ERROR -> blind review NEEDS_FIX -> fixer flips to PROCEED -> warm recheck PASS)
    - Lane L1: E2 (waits on E1 + E1's review! Pipelined mini-planner pre-computes mini_plan.md -> runs after E1 flips PROCEED -> returns KILL)
               -> E3 (hard_dep E2 -> skipped as SKIPPED_UPSTREAM_KILL!)
    - Lane L2: E4 (mini-planner returns ABORT with abort_on_plan_abort=True -> short-circuits straight to KILL with 0 exec calls!)
    - Lane L3: E5 (soft_dep E2 -> still runs even though E2 was KILL, via deterministic CommandProvider!)
    """
    sk = tmp_path / "SKILL.md"
    sk.write_text("# Shared Skill\n", encoding="utf-8")
    manifest = {
        "name": "e2e-mock-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "planner": {"provider": "mock", "warm_resume": True},
            "executor": {"provider": "mock", "warm_resume": True, "max_retries": 1},
            "reviewer": {"provider": "mock", "warm_resume": True},
            "fixer": {"provider": "mock", "warm_resume": True},
        },
        "concurrency": {
            "max_plan": 3,
            "max_exec": 4,
            "max_review": 3,
            "max_fix": 2,
            "max_fix_rounds": 1,
            "recheck_after_fix": True,
            "abort_on_plan_abort": True,
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L0", "name": "fix-lane", "nodes": ["E0", "E1"], "skills": [str(sk)]},
            {"id": "L1", "name": "kill-lane", "nodes": ["E2", "E3"], "skills": [str(sk)]},
            {"id": "L2", "name": "abort-lane", "nodes": ["E4"], "skills": []},
            {"id": "L3", "name": "cmd-lane", "nodes": ["E5"], "skills": []},
        ],
        "nodes": [
            {"id": "E0", "lane": "L0", "wave": 0, "prompt_text": "run E0", "plan_enabled": False},
            {"id": "E1", "lane": "L0", "wave": 1, "prompt_text": "run E1", "hard_deps": ["E0"], "plan_enabled": False},
            {"id": "E2", "lane": "L1", "wave": 2, "prompt_text": "run E2", "hard_deps": ["E1"], "wait_review_of": ["E1"], "plan_enabled": True, "plan_after": ["E0"]},
            {"id": "E3", "lane": "L1", "wave": 3, "prompt_text": "run E3", "hard_deps": ["E2"], "plan_enabled": True, "plan_after": ["E2"]},
            {"id": "E4", "lane": "L2", "wave": 1, "prompt_text": "run E4", "hard_deps": ["E0"], "plan_enabled": True, "plan_after": []},
            {
                "id": "E5",
                "lane": "L3",
                "wave": 3,
                "command": [
                    sys.executable,
                    "-c",
                    "import json, pathlib, sys; d=pathlib.Path(sys.argv[1]); (d/'verdict.json').write_text(json.dumps({'node_id':'E5','tag':'PROCEED','summary':'cmd ok','hard_invariants_ok':True,'negative_controls_passed':True}))",
                    "{{NODE_DIR}}",
                ],
                "soft_deps": ["E2"],
                "plan_enabled": False,
                "review_enabled": False,
            },
        ],
    }

    resume_fail_once = {"E1": True}
    seen_e2_mini_plan = {"found": False}

    def handler(req: ProviderRequest) -> ProviderResult:
        # Delegate actual CommandProvider node E5 to real subprocess!
        if req.role_config.provider == ProviderKind.COMMAND:
            from fast_agent.providers import SubprocessProviderBackend

            return SubprocessProviderBackend().invoke(req, tracker=None)  # type: ignore[arg-type]

        sid = req.resume_session or f"sess-{req.lane_id}-{req.role}"
        if req.role == "plan":
            if req.node_id == "E4":
                txt = '```json\n{"node_id":"E4","verdict":"ABORT","summary":"Already refuted","abort_reason":"dead-end #142"}\n```'
            else:
                txt = 'Seam: qsa.py:42\n```json\n{"node_id":"NODE","verdict":"READY","summary":"plan ready","exact_seams":["qsa.py:42"]}\n```'
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text=txt.replace("NODE", req.node_id))

        if req.role == "exec":
            # Force one non-transient resume failure on E1 to verify automatic cold fallback!
            if req.node_id == "E1" and req.resume_session and resume_fail_once["E1"]:
                resume_fail_once["E1"] = False
                # A stale session fails fast and emits no session events.
                return ProviderResult(rc=1, elapsed_s=0.01, resumed=True, session_id=None, stderr_tail="stale thread")
            if req.node_id == "E2":
                seen_e2_mini_plan["found"] = "Seam: qsa.py:42" in req.prompt_text
                tag = "KILL"
            elif req.node_id == "E1":
                tag = "ERROR"  # reviewer will catch & fixer will flip to PROCEED!
            else:
                tag = "PROCEED"
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": req.node_id, "tag": tag, "summary": f"{req.node_id} -> {tag}", "hard_invariants_ok": True, "negative_controls_passed": True}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text=f"BEACON_TAG={tag}")

        if req.role == "review":
            verdict = "NEEDS_FIX" if req.node_id == "E1" else "PASS"
            payload = {"node_id": req.node_id, "verdict": verdict, "critical_errors": ["harness bug"] if verdict == "NEEDS_FIX" else []}
            txt = f'```json\n{json.dumps(payload)}\n```'
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text=txt)

        if req.role == "recheck":
            txt = '```json\n{"node_id":"E1","verdict":"PASS","summary":"recheck clean"}\n```'
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text=txt)

        # Fixer flips E1 from ERROR -> PROCEED
        atomic_write_text(
            req.node_dir / "verdict.json",
            json.dumps({"node_id": req.node_id, "tag": "PROCEED", "summary": "repaired E1", "hard_invariants_ok": True, "negative_controls_passed": True}),
        )
        atomic_write_text(
            req.node_dir / "fix.json",
            json.dumps({"node_id": req.node_id, "status": "FIXED", "summary": "fixed bug", "new_verdict_tag": "PROCEED"}),
        )
        return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text="FIXED")

    # Need a real tracker for E5 command execution
    class HybridBackend(MockProviderBackend):
        def invoke(self, req: ProviderRequest, tracker, *, should_pause=None) -> ProviderResult:
            if req.role_config.provider == ProviderKind.COMMAND:
                from fast_agent.providers import SubprocessProviderBackend

                return SubprocessProviderBackend().invoke(req, tracker, should_pause=should_pause)
            return super().invoke(req, tracker, should_pause=should_pause)

    spec = load_dag_spec(manifest, base_dir=tmp_path)
    backend = HybridBackend(handler)
    runner = DagRunner(spec, backend=backend, retry_backoff_base_s=0.01, poll_interval_s=0.02)
    summary = runner.run(install_signals=False)

    assert summary.ok is True
    store = runner.store
    assert store.read_exec_tag("E0") == ExecTag.PROCEED
    assert store.read_exec_tag("E1") == ExecTag.PROCEED  # flipped by fixer!
    assert store.read_fix_tag("E1") == FixTag.FIXED
    assert store.read_recheck_tag("E1") == ReviewTag.PASS
    assert store.read_plan_tag("E2") == PlanTag.READY
    assert seen_e2_mini_plan["found"] is True
    assert store.read_exec_tag("E2") == ExecTag.KILL
    assert store.read_exec_tag("E3") == ExecTag.SKIPPED_UPSTREAM_KILL
    assert store.read_plan_tag("E3") == PlanTag.SKIPPED
    assert store.read_plan_tag("E4") == PlanTag.ABORT
    assert store.read_exec_tag("E4") == ExecTag.KILL
    assert store.read_exec_tag("E5") == ExecTag.PROCEED  # soft dep still ran!

    # Verify E4 had 0 exec calls (short-circuited by mini-planner ABORT!)
    exec_calls = [c for c in backend.calls if c.role == "exec"]
    assert all(c.node_id != "E4" for c in exec_calls)
    # Verify E1 tried resume then fell back to cold prompt containing SKILL.md!
    e1_execs = [c for c in exec_calls if c.node_id == "E1"]
    assert len(e1_execs) == 2
    assert e1_execs[0].resume_session == "sess-L0-exec"
    assert e1_execs[1].resume_session is None
    assert "Mandatory Skill Preload" in e1_execs[1].prompt_text
    # Verify L0 reviewer resumed warm across E0 -> E1 -> E1 recheck!
    l0_revs = [c for c in backend.calls if c.lane_id == "L0" and c.role in {"review", "recheck"}]
    assert len(l0_revs) == 3
    assert l0_revs[0].resume_session is None
    assert l0_revs[1].resume_session == "sess-L0-review"
    assert l0_revs[2].resume_session == "sess-L0-review"


def test_crash_resume_recovers_interrupted_review_and_remaining_nodes(tmp_path: Path) -> None:
    manifest = {
        "name": "resume-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {"executor": {"provider": "mock"}, "reviewer": {"provider": "mock"}},
        "audit": {"forbid_repo_edits": False},
        "lanes": [{"id": "L0", "nodes": ["A", "B"]}],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "run A"},
            {"id": "B", "lane": "L0", "prompt_text": "run B", "hard_deps": ["A"], "wait_review_of": ["A"]},
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    # Simulate crash right after A finished exec (PROCEED) but BEFORE A's review finished!
    atomic_write_text(spec.run_dir / "A" / "verdict.json", json.dumps({"node_id": "A", "tag": "PROCEED", "hard_invariants_ok": True, "negative_controls_passed": True, "summary": "A done"}))
    from fast_agent.audit import run_deterministic_pre_audit
    audit = run_deterministic_pre_audit(repo_dir=spec.repo_dir, node_dir=spec.run_dir / "A", node=spec.nodes[0], policy=spec.audit)
    store.write_exec("A", ExecTag.PROCEED, "A done", {"lane": "L0", "audit": audit.to_dict()})
    store.set_lane_session("L0", "exec", "prior-exec-sid")

    backend = MockProviderBackend()
    runner = DagRunner(spec, backend=backend, poll_interval_s=0.02)
    summary = runner.run(resume=True, install_signals=False)
    assert summary.ok is True
    # A should NOT have re-executed, SHOULD have been reviewed, and B SHOULD have resumed prior-exec-sid!
    assert [c.node_id for c in backend.calls if c.role == "exec"] == ["B"]
    assert [c.resume_session for c in backend.calls if c.role == "exec"] == ["prior-exec-sid"]
    assert [c.node_id for c in backend.calls if c.role == "review"] == ["A", "B"]


def test_transient_retry_backoff(tmp_path: Path) -> None:
    manifest = {
        "name": "retry-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {"executor": {"provider": "mock", "max_retries": 2}},
        "audit": {"forbid_repo_edits": False},
        "lanes": [{"id": "L0", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "run A", "review_enabled": False}],
    }
    attempts = {"n": 0}

    def flaky(req: ProviderRequest) -> ProviderResult:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return ProviderResult(rc=1, elapsed_s=0.01, stderr_tail="HTTP 429 rate_limit exceeded")
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "PROCEED", "hard_invariants_ok": True, "negative_controls_passed": True, "summary": "recovered"}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s1")

    spec = load_dag_spec(manifest, base_dir=tmp_path)
    runner = DagRunner(spec, backend=MockProviderBackend(flaky), retry_backoff_base_s=0.01, poll_interval_s=0.01)
    res = runner.run(install_signals=False)
    assert res.ok is True
    assert attempts["n"] == 2


def test_provider_builders_parsers_and_hw_run(tmp_path: Path) -> None:
    assert detect_loopback_proxy({"HTTPS_PROXY": "http://127.0.0.1:55555"}) == "http://127.0.0.1:55555"
    assert detect_loopback_proxy({"HTTPS_PROXY": "http://proxy.example.com:8080"}) is None

    codex_req = ProviderRequest(
        node_id="E0",
        lane_id="L0",
        role="exec",
        role_config=RoleConfig(
            provider=ProviderKind.CODEX,
            model="gpt-6.3-astra",
            effort=EffortLevel.XHIGH,
            mode=PermissionMode.BYPASS,
            disable_mcp_servers=("playwright",),
        ),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "E0",
        prompt_text="hi",
        log_file=tmp_path / "run" / "E0" / "exec.log",
        timeout_s=60,
        resume_session="thr-123",
        add_dirs=(tmp_path / "run",),
    )
    ccmd = build_codex_command(codex_req, binary=Path("/usr/bin/codex"), final_out_path=tmp_path / "final.txt")
    assert "resume" in ccmd and "thr-123" in ccmd
    assert "mcp_servers.playwright.enabled=false" in ccmd
    assert ccmd[-1] == "-"

    sid, msg, usage = parse_codex_jsonl(
        '{"type":"thread.started","thread_id":"t-99"}\n'
        '{"type":"item.completed","item":{"type":"agent_message","text":"DONE"}}\n'
        '{"type":"turn.completed","usage":{"input_tokens":100,"output_tokens":5}}\n'
    )
    assert sid == "t-99" and msg == "DONE" and usage["output_tokens"] == 5

    claude_req = ProviderRequest(
        node_id="E0",
        lane_id="L0",
        role="review",
        role_config=RoleConfig(
            provider=ProviderKind.CLAUDE,
            model="fable",
            effort=EffortLevel.MAX,
            mode=PermissionMode.READ_ONLY,
            strict_mcp=True,
        ),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "E0",
        prompt_text="audit",
        log_file=tmp_path / "run" / "E0" / "rev.log",
        timeout_s=60,
        resume_session="cl-456",
        run_name="fa-l0-e0-rev",
    )
    clcmd = build_claude_command(claude_req, binary=Path("/usr/bin/claude"), empty_mcp_path=tmp_path / "empty.json")
    assert "--resume" in clcmd and "cl-456" in clcmd and "--strict-mcp-config" in clcmd
    csid, cres, cusage = parse_claude_stream_json(
        '{"type":"system","session_id":"cs-7"}\n'
        '{"type":"result","session_id":"cs-7","result":"PASS","num_turns":2,"total_cost_usd":0.12}\n'
    )
    assert csid == "cs-7" and cres == "PASS" and cusage["num_turns"] == 2

    # hw-run local vs remote bundle command builder
    script = tmp_path / "exp.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    local_cmd = build_fast_worker_command(
        fw_bin=Path("/bin/fw"),
        repo_dir=tmp_path,
        target="m4",
        profile="gpu",
        node_id="E04",
        est_sec=120,
        timeout_sec=600,
        script=script,
        script_args=["--max-len", "1024"],
        priority=20,
        require=["gpu_family=Apple9"],
    )
    assert "--require" in local_cmd and "gpu_family=Apple9" in local_cmd and "--sync" not in local_cmd

    remote_cmd = build_fast_worker_command(
        fw_bin=Path("/bin/fw"),
        repo_dir=tmp_path,
        target="m5",
        profile="gpu",
        node_id="E04",
        est_sec=120,
        timeout_sec=600,
        script=script,
        script_args=["--flag"],
        require=["chip=M5"],
        sync_bundle=True,
    )
    assert "--sync" in remote_cmd and "bundle" in remote_cmd
    assert "base64.b64decode" in remote_cmd[-1]

    big_script = tmp_path / "huge.py"
    big_script.write_bytes(b"x" * 160_000)
    with pytest.raises(ValueError, match="90 KB"):
        build_fast_worker_command(
            fw_bin=Path("/bin/fw"),
            repo_dir=tmp_path,
            target="m5",
            profile="gpu",
            node_id="E04",
            est_sec=10,
            timeout_sec=20,
            script=big_script,
            script_args=[],
            sync_bundle=True,
        )


def test_cli_end_to_end_init_validate_mock_status_beacon_stop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work = tmp_path / "dag_work"
    assert cli_main(["init", str(work), "--repo-dir", str(tmp_path), "--template", "research-dag"]) == 0
    manifest = work / "dag.json"
    assert cli_main(["validate", str(manifest), "--json"]) == 0
    val_out = json.loads(capsys.readouterr().out.split("\n", 2)[-1])
    assert val_out["valid"] is True

    assert cli_main(["run", str(manifest), "--dry-run"]) == 0
    capsys.readouterr()
    assert cli_main(["run", str(manifest), "--mock", "--quiet", "--json"]) == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["ok"] is True
    assert run_out["exec_counts"].get("PROCEED") == 3

    run_dir = work / "run"
    assert cli_main(["status", str(run_dir), "--json"]) == 0
    st_out = json.loads(capsys.readouterr().out)
    assert len(st_out["nodes"]) == 3

    assert cli_main(["beacon", "set", str(run_dir), "S1", "KILL", "--reason", "manual"]) == 0
    assert cli_main(["beacon", "get", str(run_dir), "S1", "--json"]) == 0
    b_out = json.loads(capsys.readouterr().out.split("\n", 1)[-1])
    assert b_out["effective_tag"] == "KILL" and b_out["override"] is True
    assert cli_main(["beacon", "clear", str(run_dir), "S1"]) == 0
    assert cli_main(["stop", str(run_dir)]) == 0
    assert cli_main(["stop", str(run_dir), "--clear"]) == 0
    assert cli_main(["doctor", "--repo-dir", str(tmp_path), "--json"]) == 0


def _run_with_deadline(runner: DagRunner, *, resume: bool = False, deadline_s: float = 20.0):
    """Run the DAG in a thread so a scheduling deadlock fails the test instead of hanging CI."""
    import threading

    box: dict[str, object] = {}
    t = threading.Thread(target=lambda: box.setdefault("summary", runner.run(resume=resume, install_signals=False)), daemon=True)
    t.start()
    t.join(deadline_s)
    assert not t.is_alive(), "DagRunner.run() deadlocked"
    return box["summary"]


def _fix_dag_manifest(tmp_path: Path) -> dict:
    return {
        "name": "fix-pause-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "warm_resume": True},
            "reviewer": {"provider": "mock", "warm_resume": True},
            "fixer": {"provider": "mock", "warm_resume": True},
        },
        "concurrency": {"max_fix_rounds": 1, "recheck_after_fix": False},
        "audit": {"forbid_repo_edits": False},
        "lanes": [{"id": "L0", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "run A", "plan_enabled": False}],
    }


def _needs_fix_handler(on_first_fix):
    """Mock: exec PROCEED, review NEEDS_FIX, first fix call -> on_first_fix(req), later fix calls -> FIXED."""
    state = {"fix_calls": 0}

    def handler(req: ProviderRequest) -> ProviderResult:
        sid = req.resume_session or f"sess-{req.lane_id}-{req.role}"
        if req.role == "exec":
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": req.node_id, "tag": "PROCEED", "hard_invariants_ok": True, "negative_controls_passed": True, "summary": "ok"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=sid, final_text="ok")
        if req.role == "review":
            payload = {"node_id": req.node_id, "verdict": "NEEDS_FIX", "summary": "gap", "critical_errors": ["x"]}
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=sid, final_text=f"```json\n{json.dumps(payload)}\n```")
        state["fix_calls"] += 1
        if state["fix_calls"] == 1:
            return on_first_fix(req, sid)
        atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": req.node_id, "status": "FIXED", "summary": "fixed"}))
        return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text="FIXED")

    return handler


def test_lane_worker_exception_fails_closed_without_deadlock(tmp_path: Path) -> None:
    manifest = {
        "name": "exc-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {"executor": {"provider": "mock"}, "reviewer": {"provider": "mock"}},
        "audit": {"forbid_repo_edits": False},
        "lanes": [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "run A"},
            {"id": "B", "lane": "L1", "prompt_text": "run B", "hard_deps": ["A"], "wait_review_of": ["A"]},
        ],
    }

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.node_id == "A" and req.role == "exec":
            raise TypeError("backend bug")
        return MockProviderBackend().invoke(req, None)  # type: ignore[arg-type]

    spec = load_dag_spec(manifest, base_dir=tmp_path)
    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.02)
    summary = _run_with_deadline(runner)
    assert summary.ok is False
    assert runner.store.read_exec_tag("A") == ExecTag.ERROR
    assert runner.store.read_exec_tag("B") == ExecTag.SKIPPED_UPSTREAM_KILL


def test_immediate_pause_mid_fix_continues_same_fixer_session(tmp_path: Path) -> None:
    import threading

    holder: dict[str, DagRunner] = {}

    def pause_then_release(req: ProviderRequest, sid: str) -> ProviderResult:
        store = holder["runner"].store
        store.request_pause(lane_id="L0", immediate=True)
        threading.Timer(0.3, lambda: store.clear_pause(lane_id="L0")).start()
        return ProviderResult(rc=-2, elapsed_s=0.01, session_id=sid, paused=True)

    spec = load_dag_spec(_fix_dag_manifest(tmp_path), base_dir=tmp_path)
    backend = MockProviderBackend(_needs_fix_handler(pause_then_release))
    runner = DagRunner(spec, backend=backend, poll_interval_s=0.02)
    holder["runner"] = runner
    summary = _run_with_deadline(runner)

    assert summary.ok is True
    assert runner.store.read_fix_tag("A") == FixTag.FIXED
    fixes = [c for c in backend.calls if c.role == "fix"]
    assert len(fixes) == 2
    assert fixes[1].resume_session == "sess-L0-exec"  # the executor fixes its own work in its session
    assert "Resuming After Operator Pause" in fixes[1].prompt_text


def test_detach_mid_fix_then_resume_reuses_review_and_continues_fixer(tmp_path: Path) -> None:
    holder: dict[str, DagRunner] = {}

    def detach(req: ProviderRequest, sid: str) -> ProviderResult:
        holder["runner"].store.request_pause(immediate=True, detach=True)
        return ProviderResult(rc=-2, elapsed_s=0.01, session_id=sid, paused=True)

    spec = load_dag_spec(_fix_dag_manifest(tmp_path), base_dir=tmp_path)
    handler = _needs_fix_handler(detach)
    first = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.02)
    holder["runner"] = first
    s1 = _run_with_deadline(first)
    assert s1.paused is True
    assert first.store.read_fix_tag("A") == FixTag.PAUSED

    first.store.clear_pause()
    backend2 = MockProviderBackend(handler)
    second = DagRunner(spec, backend=backend2, poll_interval_s=0.02)
    s2 = _run_with_deadline(second, resume=True)

    assert s2.ok is True and s2.paused is False
    assert second.store.read_fix_tag("A") == FixTag.FIXED
    assert [c.role for c in backend2.calls] == ["fix"]  # no re-exec, no re-review
    assert backend2.calls[0].resume_session == "sess-L0-exec"
    assert "Resuming After Operator Pause" in backend2.calls[0].prompt_text


def test_cli_refuses_second_runner_and_lane_resume_clears_detach(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import os

    work = tmp_path / "dag_work"
    assert cli_main(["init", str(work), "--repo-dir", str(tmp_path), "--template", "research-dag"]) == 0
    manifest = work / "dag.json"
    run_dir = work / "run"
    assert cli_main(["run", str(manifest), "--dry-run"]) == 0
    store = BeaconStore(run_dir)

    # A live runner already owns this run_dir -> a second `run` must refuse (no double execution).
    lock = store.acquire_runner_lock()
    try:
        assert store.live_runner_pid() == os.getpid()
        assert cli_main(["run", str(manifest), "--mock", "--quiet", "--resume"]) == 1
        assert cli_main(["run", str(manifest), "--dry-run"]) == 1  # dry-run must not clobber a live run either
    finally:
        store.release_runner_lock(lock)
    assert store.live_runner_pid() is None

    # Lane-scoped detach pause, runner gone: `resume --lane` must relaunch AND not re-detach immediately.
    lane = json.loads(manifest.read_text())["lanes"][0]["id"]
    store.request_pause(lane_id=lane, detach=True)
    capsys.readouterr()
    assert cli_main(["resume", str(run_dir), "--lane", lane, "--mock", "--quiet", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["paused"] is False
    assert out["exec_counts"].get("PROCEED") == 3
    assert store.paused_lanes() == []


def test_version_manager_links_keep_runtime_and_doctor_reports_failures(tmp_path, monkeypatch, capsys):
    import subprocess
    from fast_agent.providers import provider_environment, resolve_binary

    prefix = tmp_path / ".nvm/versions/node/v22.0.0"
    bindir = prefix / "bin"
    bindir.mkdir(parents=True)
    js = prefix / "lib/node_modules/probe/cli.js"
    js.parent.mkdir(parents=True)
    js.write_text("#!/usr/bin/env node\n")
    js.chmod(0o755)
    runtime = bindir / "node"
    runtime.write_text("#!/bin/sh\necho sibling-runtime\n")
    runtime.chmod(0o755)
    for name in ("test-fa-launcher", "codex"):
        (bindir / name).symlink_to(js)
    bad = bindir / "claude"
    bad.write_text("#!/bin/sh\necho broken >&2\nexit 42\n")
    bad.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    launcher = resolve_binary("test-fa-launcher")
    assert launcher == bindir / "test-fa-launcher"
    assert resolve_binary("codex", explicit=str(bindir / "codex")) == bindir / "codex"
    env = provider_environment(launcher, {"PATH": str(tmp_path)})
    assert subprocess.check_output([launcher], env=env, text=True, timeout=5).strip() == "sibling-runtime"

    monkeypatch.setenv("PATH", str(bindir))
    assert cli_main(["doctor", "--json", "--repo-dir", str(tmp_path)]) == 0
    providers = json.loads(capsys.readouterr().out)["providers"]
    assert providers["codex"]["ok"] and providers["codex"]["version"] == "sibling-runtime"
    assert not providers["claude"]["ok"] and "42" in providers["claude"]["error"]


def test_agy_command_builder_and_stream_json_parser(tmp_path: Path) -> None:
    from fast_agent.providers import build_agy_command, parse_agy_stream_json

    req = ProviderRequest(
        node_id="E01",
        lane_id="L0",
        role="review",
        role_config=RoleConfig(
            provider=ProviderKind.AGY,
            model="gemini-4-neon-xhigh",
            effort=EffortLevel.XHIGH,
            mode=PermissionMode.READ_ONLY,
        ),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "E01",
        prompt_text="Review E01 carefully.",
        log_file=tmp_path / "run" / "E01" / "review.log",
        timeout_s=300,
        resume_session="conv-123",
        add_dirs=(tmp_path / "run",),
    )
    cmd = build_agy_command(req, binary=Path("/usr/local/bin/agy"))
    assert "--output-format" in cmd and "stream-json" in cmd
    assert "--disable-slash-commands" in cmd
    assert "--dangerously-skip-permissions" in cmd
    assert "--model" in cmd and "gemini-4-neon-xhigh" in cmd
    assert "--effort" in cmd and "xhigh" in cmd
    assert "--resume" in cmd and "conv-123" in cmd
    assert "--print=Review E01 carefully." in cmd

    stream = "\n".join(
        [
            '{"event":"init","conversation_id":"conv-123","init":{"model":"gemini-4-neon-xhigh"}}',
            '{"event":"result","result":{"conversation_id":"conv-123","status":"SUCCESS","response":"PASS_OK","num_turns":2,"usage":{"input_tokens":100,"cache_read_tokens":80}}}',
        ]
    )
    sid, text, usage = parse_agy_stream_json(stream)
    assert sid == "conv-123"
    assert text == "PASS_OK"
    assert usage["cache_read_tokens"] == 80
    assert not usage.get("is_error")

    err_stream = '{"event":"result","result":{"conversation_id":"conv-123","status":"ERROR","response":"boom"}}'
    _, err_text, err_usage = parse_agy_stream_json(err_stream)
    assert err_text == ""
    assert err_usage.get("is_error") is True
