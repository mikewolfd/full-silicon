"""Pure-CPU tests for BeaconStore atomicity, overrides, invalidation, and host fail-closed audits."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from fast_agent.audit import (
    parse_exec_verdict,
    parse_plan_verdict,
    parse_review_verdict,
    run_deterministic_pre_audit,
)
from fast_agent.beacons import BeaconStore
from fast_agent.models import (
    AuditPolicy,
    ExecTag,
    FixTag,
    NodeSpec,
    PlanTag,
    ReviewTag,
    load_dag_spec,
)


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(repo), check=True)
    (repo / "tracked.txt").write_text("v1\n", encoding="utf-8")
    (repo / "allowed_dir").mkdir()
    (repo / "allowed_dir" / "ok.md").write_text("ok\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)


def test_beacon_store_overrides_stop_and_invalidation(tmp_path: Path) -> None:
    manifest = {
        "name": "bc-test",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {"executor": {"provider": "mock"}, "reviewer": {"provider": "mock"}},
        "lanes": [{"id": "L0", "nodes": ["A", "B"]}],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "run A"},
            {"id": "B", "lane": "L0", "prompt_text": "run B", "soft_deps": ["A"]},
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)

    assert store.read_exec_tag("A") == ExecTag.READY
    assert store.read_exec_tag("B") == ExecTag.WAITING_DEPS
    assert store.status_md_path.is_file()

    # Manual override takes precedence over canonical beacon until cleared.
    store.set_override("A", ExecTag.KILL, reason="operator veto")
    assert store.read_exec_tag("A", allow_override=True) == ExecTag.KILL
    assert store.read_exec_tag("A", allow_override=False) == ExecTag.READY
    assert store.clear_override("A") is True
    assert store.read_exec_tag("A", allow_override=True) == ExecTag.READY

    # Downstream invalidation annotates already-started dependents when upstream flips.
    store.write_exec("A", ExecTag.PROCEED, "ok", {"lane": "L0"})
    store.write_exec("B", ExecTag.PROCEED, "ok", {"lane": "L0"})
    flagged = store.flag_downstream_invalidation("A", ExecTag.PROCEED, ExecTag.KILL)
    assert flagged == ["B"]
    b_json = store.read_json("B")
    assert b_json["upstream_invalidated_by"][0]["upstream"] == "A"
    assert b_json["upstream_invalidated_by"][0]["new_tag"] == "KILL"

    # STOP_ALL sentinel
    assert not store.stop_requested()
    store.request_stop("graceful")
    assert store.stop_requested()
    assert store.clear_stop() is True
    assert not store.stop_requested()


def test_deterministic_pre_audit_and_host_fail_closed(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    node_dir = tmp_path / "run" / "N1"
    node_dir.mkdir(parents=True)
    node = NodeSpec(id="N1", lane="L0", title="N1", prompt_text="x")

    # Allowed edit passes; unexpected edit fails.
    (repo / "allowed_dir" / "ok.md").write_text("updated\n", encoding="utf-8")
    (node_dir / "verdict.json").write_text(
        json.dumps({"node_id": "N1", "tag": "PROCEED", "summary": "all good", "hard_invariants_ok": True, "negative_controls_passed": True}),
        encoding="utf-8",
    )
    (node_dir / "run.py").write_text("x = 1 + 2\n", encoding="utf-8")
    policy = AuditPolicy(
        forbid_repo_edits=True,
        allow_git_paths=("allowed_dir/**",),
        required_artifacts=("verdict.json",),
        check_python_syntax=True,
        fail_closed_on_hard_invariants=True,
    )
    res_ok = run_deterministic_pre_audit(repo_dir=repo, node_dir=node_dir, node=node, policy=policy)
    assert res_ok.passed is True
    assert res_ok.unexpected_git_changes == ()
    v_ok = parse_exec_verdict(
        node_id="N1", verdict_path=node_dir / "verdict.json", fallback_text="", provider_rc=0, pre_audit=res_ok, policy=policy
    )
    assert v_ok.tag == ExecTag.PROCEED

    # Introduce unexpected tracked edit + syntax error -> host MUST downgrade PROCEED -> ERROR!
    (repo / "tracked.txt").write_text("stray edit\n", encoding="utf-8")
    (node_dir / "broken.py").write_text("def oops(:\n", encoding="utf-8")
    res_bad = run_deterministic_pre_audit(repo_dir=repo, node_dir=node_dir, node=node, policy=policy)
    assert res_bad.passed is False
    assert len(res_bad.unexpected_git_changes) == 1
    assert len(res_bad.python_syntax_errors) == 1

    v_downgraded = parse_exec_verdict(
        node_id="N1", verdict_path=node_dir / "verdict.json", fallback_text="", provider_rc=0, pre_audit=res_bad, policy=policy
    )
    assert v_downgraded.tag == ExecTag.ERROR
    assert v_downgraded.hard_invariants_ok is False
    assert "HOST FAIL-CLOSED" in v_downgraded.summary


def test_verify_cmd_and_negative_controls_fail_closed(tmp_path: Path) -> None:
    node_dir = tmp_path / "run" / "N2"
    node_dir.mkdir(parents=True)
    (node_dir / "verdict.json").write_text(
        json.dumps({"node_id": "N2", "tag": "PROCEED", "summary": "claimed ok", "hard_invariants_ok": True, "negative_controls_passed": False}),
        encoding="utf-8",
    )
    node = NodeSpec(id="N2", lane="L0", title="N2", prompt_text="x", verify_cmd=("python3", "-c", "import sys; sys.exit(3)"))
    policy = AuditPolicy(forbid_repo_edits=False, fail_closed_on_hard_invariants=True)
    res = run_deterministic_pre_audit(repo_dir=tmp_path, node_dir=node_dir, node=node, policy=policy)
    assert res.verify_cmd_rc == 3
    assert res.passed is False
    v = parse_exec_verdict(
        node_id="N2", verdict_path=node_dir / "verdict.json", fallback_text="", provider_rc=0, pre_audit=res, policy=policy
    )
    assert v.tag == ExecTag.ERROR
    assert "negative_controls_passed=False" in v.summary
    assert "verify_cmd_rc=3" in v.summary

    # Plan and review JSON parsers handle fenced blocks cleanly.
    pv = parse_plan_verdict("N2", node_dir / "missing.json", 'Brief.\n```json\n{"node_id":"N2","verdict":"ABORT","summary":"dead end","abort_reason":"kill-list #42"}\n```', 0)
    assert pv.verdict == PlanTag.ABORT
    assert pv.abort_reason == "kill-list #42"
    rv = parse_review_verdict("N2", node_dir / "missing_rev.json", 'Audit.\n```json\n{"node_id":"N2","verdict":"NEEDS_FIX","summary":"bug","critical_errors":["bad check"],"rerun_required":true}\n```', 0)
    assert rv.verdict == ReviewTag.NEEDS_FIX
    assert rv.critical_errors == ("bad check",)
    assert FixTag.FIXED.is_terminal
