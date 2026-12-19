"""Pure-CPU tests for BeaconStore.rollback_closure, repair-guidance injection, and `lineage`/`rollback` CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any

import pytest

from fast_agent.beacons import (
    ROLLBACK_GUIDANCE_FILENAME,
    BeaconStore,
    RunnerBusyError,
    atomic_write_text,
    compute_rollback_closure,
)
from fast_agent.cli import main as cli_main
from fast_agent.defense_audit import DefenseAuditVerdict, DefenseTag
from fast_agent.evidence import HOST_OUTPUTS, archive_outputs, digest, evidence_files, input_digest
from fast_agent.models import (
    DagValidationError,
    ExecTag,
    FixTag,
    PlanTag,
    ReviewTag,
    StealTag,
    load_dag_spec,
)
from fast_agent.prompts import build_exec_prompt, build_planner_prompt, load_rollback_guidance
from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult
from fast_agent.run_lock import try_runner_lock
from fast_agent.runner import DagRunner


# ------------------------------------------------------------------ Helpers


def _synthetic_home_mac(user: str, suffix: str) -> str:
    return "".join(("/", "U", "sers", "/")) + f"{user}/{suffix}"


def _tree_snapshot(root: Path) -> dict[str, bytes]:
    """Capture every file under `root` as relative-path -> exact raw bytes."""
    snap: dict[str, bytes] = {}
    if not root.exists():
        return snap
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            snap[f"SYMLINK:{rel}"] = os.readlink(p).encode("utf-8")
        elif p.is_file():
            snap[rel] = p.read_bytes()
    return snap


def _node_and_beacon_snapshot(run_dir: Path, node_ids: list[str]) -> dict[str, bytes]:
    """Capture exact bytes of node dirs, all beacon files for `node_ids`, and `lane_sessions.json`."""
    out: dict[str, bytes] = {}
    beacons_dir = run_dir / "beacons"
    for nid in node_ids:
        ndir = run_dir / nid
        if ndir.is_dir():
            for p in sorted(ndir.rglob("*")):
                if p.is_file():
                    out[f"node:{nid}/{p.relative_to(ndir).as_posix()}"] = p.read_bytes()
        if beacons_dir.is_dir():
            for p in sorted(beacons_dir.glob(f"{nid}.*")):
                if p.is_file():
                    out[f"beacon:{p.name}"] = p.read_bytes()
    sess = run_dir / "lane_sessions.json"
    if sess.is_file():
        out["lane_sessions.json"] = sess.read_bytes()
    return out


def _assert_unaffected_preserved(
    before: dict[str, bytes],
    after: dict[str, bytes],
    unaffected_lanes: tuple[str, ...],
) -> None:
    """Assert unaffected node dirs/beacons are byte-identical and unaffected lane sessions are untouched."""
    before_non_sess = {k: v for k, v in before.items() if k != "lane_sessions.json"}
    after_non_sess = {k: v for k, v in after.items() if k != "lane_sessions.json"}
    assert after_non_sess == before_non_sess
    if "lane_sessions.json" in before:
        before_sess = json.loads(before["lane_sessions.json"].decode("utf-8"))
        after_sess = json.loads(after["lane_sessions.json"].decode("utf-8"))
        for lid in unaffected_lanes:
            assert after_sess.get(lid) == before_sess.get(lid)


def _diamond_manifest(
    tmp_path: Path,
    *,
    with_manifest_file: bool = True,
    required_artifacts: tuple[str, ...] = ("verdict.json", "receipt.json"),
) -> tuple[dict[str, Any], Path | None]:
    """Branching diamond DAG exercising hard_deps, wait_review_of, soft_deps, and unaffected sibling branches.

    Topology:
      R0 (root, L0)
       |-- A (hard_deps=[R0], wait_review_of=[R0], L1)
       |    |-- B (hard_deps=[A], plan_enabled=True, L1)
       |    |-- W (soft_deps=[A], wait_review_of=[A], L2)   # in closure via wait_review_of!
       |    |-- SOFT_ONLY (soft_deps=[A], L4)               # NOT in closure (soft-only)
       |    +-- D (hard_deps=[B, W], L2)                    # transitive diamond join
       +-- S0 (hard_deps=[R0], L3)                          # unaffected sibling
            +-- S1 (hard_deps=[S0], wait_review_of=[S0], L3)
                 +-- J (hard_deps=[B, S1], L1)              # affected via B; S1 stays untouched!
    """
    run_dir = tmp_path / "run"
    manifest: dict[str, Any] = {
        "name": "diamond-rollback-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {
            "planner": {"provider": "mock", "warm_resume": True},
            "executor": {"provider": "mock", "warm_resume": True},
            "reviewer": {"provider": "mock", "warm_resume": True},
            "fixer": {"provider": "mock", "warm_resume": True},
        },
        "concurrency": {
            "max_plan": 2,
            "max_exec": 4,
            "max_review": 2,
            "max_fix": 2,
            "max_fix_rounds": 1,
            "recheck_after_fix": True,
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": list(required_artifacts)},
        "lanes": [
            {"id": "L0", "name": "root", "nodes": ["R0"]},
            {"id": "L1", "name": "primary", "nodes": ["A", "B", "J"]},
            {"id": "L2", "name": "review-gated", "nodes": ["W", "D"]},
            {"id": "L3", "name": "sibling", "nodes": ["S0", "S1"]},
            {"id": "L4", "name": "soft-observer", "nodes": ["SOFT_ONLY"]},
        ],
        "nodes": [
            {"id": "R0", "lane": "L0", "wave": 0, "prompt_text": "Execute R0"},
            {"id": "A", "lane": "L1", "wave": 1, "prompt_text": "Execute A", "hard_deps": ["R0"], "wait_review_of": ["R0"]},
            {"id": "S0", "lane": "L3", "wave": 1, "prompt_text": "Execute S0", "hard_deps": ["R0"]},
            {
                "id": "B",
                "lane": "L1",
                "wave": 2,
                "prompt_text": "Execute B",
                "hard_deps": ["A"],
                "plan_enabled": True,
                "plan_after": ["R0"],
            },
            {"id": "W", "lane": "L2", "wave": 2, "prompt_text": "Execute W", "soft_deps": ["A"], "wait_review_of": ["A"]},
            {"id": "S1", "lane": "L3", "wave": 2, "prompt_text": "Execute S1", "hard_deps": ["S0"], "wait_review_of": ["S0"]},
            {"id": "SOFT_ONLY", "lane": "L4", "wave": 2, "prompt_text": "Execute SOFT_ONLY", "soft_deps": ["A"]},
            {"id": "D", "lane": "L2", "wave": 3, "prompt_text": "Execute D", "hard_deps": ["B", "W"]},
            {"id": "J", "lane": "L1", "wave": 3, "prompt_text": "Execute J", "hard_deps": ["B", "S1"]},
        ],
    }
    if not with_manifest_file:
        return manifest, None
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest, mpath


def _make_mock_handler(
    *,
    attempt_counter: dict[str, int] | None = None,
    recorded_prompts: dict[str, list[str]] | None = None,
    transient_fail_once: set[str] | None = None,
) -> Any:
    counts = attempt_counter if attempt_counter is not None else {}
    prompts = recorded_prompts if recorded_prompts is not None else {}
    transient = transient_fail_once if transient_fail_once is not None else set()

    def _handler(req: ProviderRequest) -> ProviderResult:
        sid = req.resume_session or f"sess-{req.lane_id}-{req.role}"
        if req.role == "plan":
            txt = (
                f"Mini-plan for {req.node_id}\n"
                f'```json\n{{"node_id":"{req.node_id}","verdict":"READY","summary":"plan ok"}}\n```'
            )
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text=txt)

        if req.role == "exec":
            key = f"{req.node_id}:exec"
            counts[key] = counts.get(key, 0) + 1
            prompts.setdefault(req.node_id, []).append(req.prompt_text)
            if req.node_id in transient:
                transient.remove(req.node_id)
                return ProviderResult(rc=1, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, stderr_tail="HTTP 503 rate limit")
            attempt_no = counts[key]
            atomic_write_text(
                req.node_dir / "receipt.json",
                json.dumps({"node_id": req.node_id, "attempt": attempt_no, "ok": True}) + "\n",
            )
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "PROCEED",
                        "summary": f"{req.node_id} attempt {attempt_no} ok",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                    }
                )
                + "\n",
            )
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                resumed=bool(req.resume_session),
                session_id=sid,
                final_text=f"done {req.node_id} #{attempt_no}",
            )

        if req.role in {"review", "recheck", "confirm"}:
            key = f"{req.node_id}:{req.role}"
            counts[key] = counts.get(key, 0) + 1
            txt = (
                f'```json\n{{"node_id":"{req.node_id}","verdict":"PASS","summary":"clean",'
                f'"inspection_anchors":["verdict.json:1"]}}\n```'
            )
            return ProviderResult(rc=0, elapsed_s=0.01, resumed=bool(req.resume_session), session_id=sid, final_text=txt)

        return MockProviderBackend().invoke(req, None)  # type: ignore[arg-type]

    return _handler


# ------------------------------------------------------------------ 1. Rollback closure & sibling preservation


def test_rollback_closure_diamond_hard_and_wait_review_preserves_siblings_byte_for_byte(tmp_path: Path) -> None:
    _, mpath = _diamond_manifest(tmp_path)
    assert mpath is not None
    spec = load_dag_spec(mpath)
    counts: dict[str, int] = {}
    runner = DagRunner(spec, backend=MockProviderBackend(_make_mock_handler(attempt_counter=counts)), poll_interval_s=0.01, retry_backoff_base_s=0.0)
    summary = runner.run(install_signals=False)
    assert summary.ok is True

    store = BeaconStore(spec.run_dir, spec=spec)
    # Attach extra stale follow-up artifacts on affected nodes (override, recheck, confirm, defense, .hw_wait, .retries).
    store.set_override("B", ExecTag.PROCEED, reason="stale override")
    store.write_recheck("A", ReviewTag.PASS, "old recheck", {"lane": "L1", "round": 1}, render=False)
    store.write_confirm("A", ReviewTag.PASS, "old confirm", {"lane": "L1"}, render=False)
    store.write_defense_audit(
        "D",
        "L2",
        DefenseAuditVerdict(
            node_id="D",
            verdict=DefenseTag.UPHOLD_KILL,
            summary="old defense",
            advisory_only=True,
            can_override_to_proceed=False,
        ),
        exec_tag=ExecTag.KILL,
        deterministic_physical_fail=False,
        backend_invoked=False,
        raw_markdown="old defense md",
        render=False,
    )
    run_id = store.prior_run()["run_id"]
    stale_hw = store.beacons_dir / ".hw_wait" / run_id / "B" / "exec.json"
    stale_hw.parent.mkdir(parents=True, exist_ok=True)
    stale_hw.write_text('{"jobs": []}\n', encoding="utf-8")
    stale_retry = store.beacons_dir / ".retries" / run_id / "A" / "exec.json"
    stale_retry.parent.mkdir(parents=True, exist_ok=True)
    stale_retry.write_text('{"attempt": 1}\n', encoding="utf-8")
    # Also verify sibling .hw_wait stays untouched if present.
    sib_hw = store.beacons_dir / ".hw_wait" / run_id / "S0" / "exec.json"
    sib_hw.parent.mkdir(parents=True, exist_ok=True)
    sib_hw.write_text('{"jobs": [{"job_id": "keep"}]}\n', encoding="utf-8")

    # Verify exact transitive closure over hard_deps + wait_review_of in topological order.
    closure = compute_rollback_closure(spec, "A")
    assert closure[0] == "A"
    assert set(closure) == {"A", "B", "W", "D", "J"}
    assert closure.index("A") < closure.index("B") < closure.index("D")
    assert closure.index("A") < closure.index("W") < closure.index("D")
    assert closure.index("B") < closure.index("J")

    unaffected = ["R0", "S0", "S1", "SOFT_ONLY"]
    sibling_before = _node_and_beacon_snapshot(spec.run_dir, unaffected)
    sibling_evidence_before = {nid: digest(evidence_files(spec.run_dir / nid)) for nid in unaffected}
    affected_saved_digests = {nid: store.read_json(nid)["audit"]["evidence_digest"] for nid in closure}
    assert all(affected_saved_digests.values())

    # Execute rollback with repair guidance containing synthetic home path & secret token (must be redacted).
    leaked_home = _synthetic_home_mac("alice", "work/secret_script.py")
    res = store.rollback_closure(
        spec,
        "A",
        reason=f"Fix bug found in {leaked_home}",
        repair_guidance=f"Switch accumulator to fp64; inspect {leaked_home}; API_KEY=sk-testsecret9999",
    )

    assert res["dry_run"] is False
    assert res["target_node"] == "A"
    assert res["closure"] == closure
    assert res["downstream_nodes"] == closure[1:]
    assert set(res["unaffected_nodes"]) == set(unaffected)
    assert res["reset_tags"] == {
        "A": ExecTag.READY.value,
        "B": ExecTag.WAITING_DEPS.value,
        "W": ExecTag.WAITING_DEPS.value,
        "D": ExecTag.WAITING_DEPS.value,
        "J": ExecTag.WAITING_DEPS.value,
    }
    assert res["overrides_cleared"] == ["B"]
    assert set(res["archived_nodes"]) == set(closure)
    assert res["guidance_written"] is True
    assert "alice" not in res["reason"]
    assert "$HOME" in res["reason"]

    # CRITICAL INVARIANT: Unaffected siblings are 100% untouched byte-for-byte, unaffected lanes keep
    # their lane_sessions.json entries untouched, and affected lanes drop stale warm sessions!
    sibling_after = _node_and_beacon_snapshot(spec.run_dir, unaffected)
    _assert_unaffected_preserved(sibling_before, sibling_after, ("L0", "L3", "L4"))
    assert "L1" in res["sessions_cleared"]
    assert "exec" in res["sessions_cleared"]["L1"]
    assert "plan" in res["sessions_cleared"]["L1"]
    assert "review" in res["sessions_cleared"]["L1"]
    assert "L2" in res["sessions_cleared"]
    for nid in unaffected:
        assert digest(evidence_files(spec.run_dir / nid)) == sibling_evidence_before[nid]
    assert sib_hw.read_text(encoding="utf-8") == '{"jobs": [{"job_id": "keep"}]}\n'

    # Affected nodes: stale outputs archived, beacons/followups/overrides/defense/aux cleared.
    for nid in closure:
        assert store.read_exec_tag(nid, allow_override=True) == ExecTag(res["reset_tags"][nid])
        assert not store.has_override(nid)
        assert store.read_review_tag(nid) == ReviewTag.WAITING_EXEC
        assert store.read_fix_tag(nid) == FixTag.WAITING_REVIEW
        assert store.read_recheck_tag(nid) is None
        assert store.read_confirm_tag(nid) is None
        assert store.read_defense_audit_tag(nid) is None
        assert store.read_steal_tag(nid) == StealTag.SKIPPED
        expected_plan = PlanTag.WAITING_DEPS if spec.node_by_id[nid].plan_enabled else PlanTag.SKIPPED
        assert store.read_plan_tag(nid) == expected_plan
        # Stale outputs archived away from node_dir and cannot match prior evidence digest!
        assert not (spec.run_dir / nid / "verdict.json").exists()
        assert not (spec.run_dir / nid / "receipt.json").exists()
        assert evidence_files(spec.run_dir / nid) == {}
        assert digest(evidence_files(spec.run_dir / nid)) != affected_saved_digests[nid]
        assert any((spec.run_dir / "history" / nid).rglob("verdict.json"))

    assert not (spec.run_dir / "B" / "mini_plan.md").exists()
    assert not (spec.run_dir / "defense_audits" / "D").exists()
    assert any((spec.run_dir / "history" / "defense_audits" / "D").rglob("defense_audit.json"))
    assert not stale_hw.exists()
    assert not stale_retry.exists()

    # Rollback guidance file written safely on target ONLY, leak-redacted, excluded from HOST_OUTPUTS hashing.
    gpath = spec.run_dir / "A" / ROLLBACK_GUIDANCE_FILENAME
    assert gpath.is_file() and not gpath.is_symlink()
    assert ROLLBACK_GUIDANCE_FILENAME in HOST_OUTPUTS
    gtext = gpath.read_text(encoding="utf-8")
    assert "Switch accumulator to fp64" in gtext
    assert "alice" not in gtext
    assert "sk-testsecret9999" not in gtext
    assert "$HOME" in gtext
    assert "<REDACTED>" in gtext
    for downstream_nid in closure[1:]:
        assert not (spec.run_dir / downstream_nid / ROLLBACK_GUIDANCE_FILENAME).exists()

    # Events, status.md, and STATE.md updated.
    events = [json.loads(line) for line in (spec.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rb_events = [e for e in events if e["kind"] == "ROLLBACK_CLOSURE"]
    assert len(rb_events) == 1
    assert rb_events[0]["node"] == "A"
    assert rb_events[0]["closure"] == closure
    assert rb_events[0]["run_id"] == run_id
    assert "READY" in (spec.run_dir / "status.md").read_text(encoding="utf-8")
    state_txt = (spec.run_dir / "STATE.md").read_text(encoding="utf-8")
    assert f"run `{run_id}`" in state_txt
    assert "WAITING_DEPS" in state_txt


def test_rollback_target_becomes_waiting_deps_when_upstream_not_proceed_or_review_unsettled(tmp_path: Path) -> None:
    _, mpath = _diamond_manifest(tmp_path)
    assert mpath is not None
    spec = load_dag_spec(mpath)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)

    # Case 1: R0 is KILL -> rolling back A sets A to WAITING_DEPS.
    store.write_exec("R0", ExecTag.KILL, "killed", {"lane": "L0"})
    store.write_exec("A", ExecTag.SKIPPED_UPSTREAM_KILL, "skipped", {"lane": "L1"})
    r1 = store.rollback_closure(spec, "A", reason="upstream killed test")
    assert r1["reset_tags"]["A"] == ExecTag.WAITING_DEPS.value

    # Case 2: R0 is PROCEED, but A has wait_review_of=[R0] and R0 review is NEEDS_FIX -> A is WAITING_DEPS.
    store.write_exec("R0", ExecTag.PROCEED, "ok", {"lane": "L0"})
    store.write_review("R0", ReviewTag.NEEDS_FIX, "needs fix", {"lane": "L0"})
    r2 = store.rollback_closure(spec, "A", reason="upstream review unresolved")
    assert r2["reset_tags"]["A"] == ExecTag.WAITING_DEPS.value

    # Case 3: Once R0 review passes, rolling back A sets A to READY.
    store.write_review("R0", ReviewTag.PASS, "passed", {"lane": "L0"})
    r3 = store.rollback_closure(spec, "A", reason="upstream healthy now")
    assert r3["reset_tags"]["A"] == ExecTag.READY.value

    # Case 4: Rolling back root R0 (no deps) sets R0=READY and every hard/wait_review dependent=WAITING_DEPS.
    r4 = store.rollback_closure(spec, "R0", reason="root reset")
    assert r4["reset_tags"]["R0"] == ExecTag.READY.value
    for nid in ("A", "B", "W", "D", "S0", "S1", "J"):
        assert r4["reset_tags"][nid] == ExecTag.WAITING_DEPS.value
    # SOFT_ONLY depends on A via soft_deps only (no wait_review_of) -> NOT rolled back!
    assert "SOFT_ONLY" in r4["unaffected_nodes"]


# ------------------------------------------------------------------ 2. Dry-run, live-lock, validation & symlink guards


def test_rollback_dry_run_zero_writes_live_lock_rejection_and_input_validation(tmp_path: Path) -> None:
    _, mpath = _diamond_manifest(tmp_path)
    assert mpath is not None
    spec = load_dag_spec(mpath)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.write_exec("R0", ExecTag.PROCEED, "ok", {"lane": "L0"})
    store.write_review("R0", ReviewTag.PASS, "ok", {"lane": "L0"})
    store.write_exec("A", ExecTag.PROCEED, "ok", {"lane": "L1"})
    (spec.run_dir / "A" / "verdict.json").write_text('{"tag":"PROCEED"}\n', encoding="utf-8")

    # Confirm runner.lock does not exist yet before dry_run!
    assert not (spec.run_dir / "runner.lock").exists()
    before_tree = _tree_snapshot(spec.run_dir)

    plan = store.rollback_closure(
        spec,
        "A",
        reason="dry run preview",
        repair_guidance="Try smaller step size",
        dry_run=True,
    )
    after_tree = _tree_snapshot(spec.run_dir)
    assert after_tree == before_tree
    assert not (spec.run_dir / "runner.lock").exists()
    assert plan["dry_run"] is True
    assert plan["target_node"] == "A"
    assert set(plan["closure"]) == {"A", "B", "W", "D", "J"}
    assert set(plan["unaffected_nodes"]) == {"R0", "S0", "S1", "SOFT_ONLY"}
    assert plan["reset_tags"]["A"] == ExecTag.READY.value
    assert plan["reset_tags"]["B"] == ExecTag.WAITING_DEPS.value
    assert plan["archived_nodes"] == ["A"]
    assert plan["guidance_written"] is False
    assert plan["guidance_path"] == str(spec.run_dir / "A" / ROLLBACK_GUIDANCE_FILENAME)

    # Validation errors: invalid/traversal/reserved/unknown node_id & empty reason.
    for bad_node in ("", "../escape", "beacons", "A.review", "UNKNOWN_NODE"):
        with pytest.raises(DagValidationError):
            store.rollback_closure(spec, bad_node, reason="test")
    with pytest.raises(DagValidationError, match="non-empty reason"):
        store.rollback_closure(spec, "A", reason="   ")

    # Live runner lock held -> BOTH live and dry_run rollback MUST fail closed with RunnerBusyError!
    lock_fd = store.acquire_runner_lock()
    try:
        with pytest.raises(RunnerBusyError):
            store.rollback_closure(spec, "A", reason="while live", dry_run=False)
        with pytest.raises(RunnerBusyError):
            store.rollback_closure(spec, "A", reason="while live dry", dry_run=True)
        # Disk state for A remained untouched.
        assert store.read_exec_tag("A") == ExecTag.PROCEED
        assert (spec.run_dir / "A" / "verdict.json").is_file()
    finally:
        store.release_runner_lock(lock_fd)

    # Symlink guard on rollback_guidance.md both on rollback write and on prompt read.
    outside = tmp_path / "outside.txt"
    outside.write_text("sensitive\n", encoding="utf-8")
    glink = spec.run_dir / "A" / ROLLBACK_GUIDANCE_FILENAME
    glink.symlink_to(outside)
    with pytest.raises(DagValidationError, match="symlink"):
        store.rollback_closure(spec, "A", reason="symlink test", repair_guidance="hi")
    with pytest.raises(DagValidationError, match="symlink"):
        load_rollback_guidance(spec.run_dir / "A")
    glink.unlink()

    # Whitespace-only guidance writes no guidance file, and a second rollback without guidance archives old guidance.
    store.rollback_closure(spec, "A", reason="with guidance", repair_guidance="Keep me first")
    assert (spec.run_dir / "A" / ROLLBACK_GUIDANCE_FILENAME).is_file()
    r_blank = store.rollback_closure(spec, "A", reason="clear guidance", repair_guidance="   \n\t  ")
    assert r_blank["guidance_written"] is False
    assert r_blank["guidance_path"] is None
    assert not (spec.run_dir / "A" / ROLLBACK_GUIDANCE_FILENAME).exists()
    assert any((spec.run_dir / "history" / "A").rglob(ROLLBACK_GUIDANCE_FILENAME))


# ------------------------------------------------------------------ 3. Repair guidance injection, cleanup & resume determinism


def test_rollback_guidance_injection_transient_retry_cleanup_and_resume_determinism(tmp_path: Path) -> None:
    _, mpath = _diamond_manifest(tmp_path)
    assert mpath is not None
    spec = load_dag_spec(mpath)
    digest_initial = input_digest(spec)

    # Pass 1: run full DAG cleanly.
    counts: dict[str, int] = {}
    prompts: dict[str, list[str]] = {}
    r1 = DagRunner(
        spec,
        backend=MockProviderBackend(_make_mock_handler(attempt_counter=counts, recorded_prompts=prompts)),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
    )
    s1 = r1.run(install_signals=False)
    assert s1.ok is True
    assert counts["R0:exec"] == 1
    assert counts["A:exec"] == 1
    assert counts["B:exec"] == 1
    assert counts["S0:exec"] == 1
    assert counts["S1:exec"] == 1
    assert "## Rollback Repair Guidance" not in prompts["A"][0]

    unaffected = ["R0", "S0", "S1", "SOFT_ONLY"]
    sibling_before = _node_and_beacon_snapshot(spec.run_dir, unaffected)

    # Roll back A with guidance + inject 1 transient failure on A's rerun to prove guidance survives retries!
    store = BeaconStore(spec.run_dir, spec=spec)
    secret_guidance = (
        f"Fix off-by-one window bug; ignore {_synthetic_home_mac('bob', 'tmp/old.log')}; "
        "BEARER_TOKEN=ghp_supersecret123456"
    )
    rb = store.rollback_closure(spec, "A", reason="window off-by-one", repair_guidance=secret_guidance)
    assert rb["guidance_written"] is True

    # input_digest MUST stay 100% identical so `fast-agent resume` determinism is unaffected!
    spec_reload = load_dag_spec(mpath)
    assert input_digest(spec_reload) == digest_initial
    assert json.loads(store.manifest_copy_path.read_text(encoding="utf-8"))["input_digest"] == digest_initial

    # Direct build_exec_prompt check (both cold and warm inject sanitized section).
    lane_l1 = spec_reload.lane_by_id["L1"]
    node_a = spec_reload.node_by_id["A"]
    for warm in (False, True):
        p_txt = build_exec_prompt(spec_reload, lane_l1, node_a, is_warm=warm, dep_tags={"R0": "PROCEED"})
        assert "## Rollback Repair Guidance" in p_txt
        assert "Fix off-by-one window bug" in p_txt
        assert "bob" not in p_txt
        assert "ghp_supersecret123456" not in p_txt

    # Pass 2: Resume DAG with 1 transient retry on A.
    transient = {"A"}
    r2 = DagRunner(
        spec_reload,
        backend=MockProviderBackend(
            _make_mock_handler(attempt_counter=counts, recorded_prompts=prompts, transient_fail_once=transient)
        ),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
    )
    s2 = r2.run(resume=True, install_signals=False)
    assert s2.ok is True

    # Affected nodes re-ran (A ran twice in pass 2 due to transient retry); unaffected siblings did NOT re-run!
    assert counts["A:exec"] == 3  # 1 (pass 1) + 1 (transient fail) + 1 (retry success)
    assert counts["B:exec"] == 2
    assert counts["W:exec"] == 2
    assert counts["D:exec"] == 2
    assert counts["J:exec"] == 2
    assert counts["R0:exec"] == 1
    assert counts["S0:exec"] == 1
    assert counts["S1:exec"] == 1
    assert counts["SOFT_ONLY:exec"] == 1
    assert counts["S0:review"] == 1
    assert counts["S1:review"] == 1

    # Both the transient attempt AND the winning retry of A saw the sanitized Rollback Repair Guidance!
    assert "## Rollback Repair Guidance" in prompts["A"][1]
    assert "## Rollback Repair Guidance" in prompts["A"][2]
    assert "Fix off-by-one window bug" in prompts["A"][2]
    assert "bob" not in prompts["A"][2]
    assert "ghp_supersecret123456" not in prompts["A"][2]
    # Downstream node B did NOT receive A's guidance section.
    assert "## Rollback Repair Guidance" not in prompts["B"][-1]

    # Stale guidance was archived/cleared once A wrote its fresh terminal exec beacon!
    assert not (spec.run_dir / "A" / ROLLBACK_GUIDANCE_FILENAME).exists()
    assert any((spec.run_dir / "history" / "A").rglob(ROLLBACK_GUIDANCE_FILENAME))

    # Unaffected sibling outputs and beacons stayed byte-for-byte intact even across full resume!
    sibling_after = _node_and_beacon_snapshot(spec.run_dir, unaffected)
    for key, raw in sibling_before.items():
        if key == "lane_sessions.json":
            # Verify unaffected lanes L0, L3, L4 session entries did not change.
            before_sess = json.loads(raw.decode("utf-8"))
            after_sess = json.loads(sibling_after[key].decode("utf-8"))
            for lid in ("L0", "L3", "L4"):
                assert after_sess.get(lid) == before_sess.get(lid)
        else:
            assert sibling_after[key] == raw

    # Second rollback WITHOUT guidance -> rerun prompt must NOT have lingering guidance section.
    rb2 = store.rollback_closure(spec_reload, "A", reason="clean second rerun")
    assert rb2["guidance_written"] is False
    assert rb2["guidance_path"] is None
    r3 = DagRunner(
        spec_reload,
        backend=MockProviderBackend(_make_mock_handler(attempt_counter=counts, recorded_prompts=prompts)),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
    )
    s3 = r3.run(resume=True, install_signals=False)
    assert s3.ok is True
    assert "## Rollback Repair Guidance" not in prompts["A"][-1]


# ------------------------------------------------------------------ 4. CLI: fast-agent lineage


def test_cli_lineage_append_show_and_audit_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = tmp_path / "lin_run"
    run_dir.mkdir()

    # Empty show works cleanly in both markdown and json.
    rc = cli_main(["lineage", "show", str(run_dir), "--json"])
    assert rc == 0
    empty_doc = json.loads(capsys.readouterr().out)
    assert empty_doc["summary"]["total_experiments"] == 0
    assert empty_doc["nodes"] == []

    # Append root with typed metrics (int, float, bool, null, str) and leak redaction in notes.
    leaked_path = _synthetic_home_mac("carol", "secrets/token.txt")
    rc = cli_main(
        [
            "lineage",
            "append",
            str(run_dir),
            "--id",
            "exp-0",
            "--relation",
            "root",
            "--hypothesis",
            "Establish clean baseline",
            "--status",
            "completed",
            "--result",
            "baseline",
            "--metric",
            "acc=0.80",
            "--metric",
            "steps=100",
            "--metric",
            "converged=true",
            "--metric",
            "extra=null",
            "--metric",
            "dtype=fp16",
            "--notes",
            f"Recorded from {leaked_path}",
            "--json",
        ]
    )
    assert rc == 0
    n0 = json.loads(capsys.readouterr().out)
    assert n0["experiment_id"] == "exp-0"
    assert n0["relation"] == "root"
    assert n0["metrics"] == {"acc": 0.8, "steps": 100, "converged": True, "extra": None, "dtype": "fp16"}
    assert "carol" not in n0["notes"]
    assert "$HOME" in n0["notes"]

    # Append child changing 2 variables -> will trigger attribution_risk + unreplicated_improvement + missing_parent_comparison!
    rc = cli_main(
        [
            "lineage",
            "append",
            str(run_dir),
            "--id",
            "exp-1",
            "--parent",
            "exp-0",
            "--relation",
            "child",
            "--hypothesis",
            "Higher LR + cosine schedule improves acc",
            "--changed-var",
            "lr",
            "--changed-var",
            "schedule",
            "--status",
            "planned",
        ]
    )
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "Appended exp-1 [child] parent=exp-0 status=planned" in out_txt

    # Update exp-1 (omitting immutable fields) -> completed + improved.
    rc = cli_main(
        [
            "lineage",
            "append",
            str(run_dir),
            "--id",
            "exp-1",
            "--status",
            "completed",
            "--result",
            "improved",
            "--metric",
            "acc=0.86",
            "--notes",
            "Observed +6% acc",
            "--json",
        ]
    )
    assert rc == 0
    n1 = json.loads(capsys.readouterr().out)
    assert n1["event_count"] == 2
    assert n1["status"] == "completed"
    assert n1["result"] == "improved"
    assert n1["metrics"]["acc"] == 0.86

    # Show markdown & json.
    rc = cli_main(["lineage", "show", str(run_dir), "--markdown"])
    assert rc == 0
    md = capsys.readouterr().out
    assert "# Experiment Lineage" in md
    assert "exp-0 [root]" in md
    assert "exp-1 [child]" in md

    rc = cli_main(["lineage", "show", str(run_dir), "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["summary"]["total_experiments"] == 2
    assert doc["summary"]["clean"] is False

    # Audit without --strict exits 0 and reports warnings; with --strict exits non-zero!
    rc = cli_main(["lineage", "audit", str(run_dir), "--json"])
    assert rc == 0
    aud = json.loads(capsys.readouterr().out)
    codes = {w["code"] for w in aud["warnings"]}
    assert "attribution_risk" in codes
    assert "unreplicated_improvement" in codes
    assert "missing_parent_comparison" in codes
    assert aud["clean"] is False

    rc = cli_main(["lineage", "audit", str(run_dir), "--strict"])
    assert rc == 1
    strict_out = capsys.readouterr().out
    assert "attribution_risk" in strict_out

    rc = cli_main(["lineage", "audit", str(run_dir), "--strict", "--json"])
    assert rc == 1
    strict_json = json.loads(capsys.readouterr().out)
    assert strict_json["strict"] is True
    assert strict_json["blocking_count"] >= 3

    # Invalid metric syntax and invalid non-finite number fail cleanly with exit code 1.
    rc = cli_main(["lineage", "append", str(run_dir), "--id", "exp-1", "--metric", "bad_metric_no_eq"])
    assert rc == 1
    assert "expected KEY=VAL" in capsys.readouterr().err

    rc = cli_main(["lineage", "append", str(run_dir), "--id", "exp-1", "--metric", "x=NaN"])
    assert rc == 1
    assert "non-finite" in capsys.readouterr().err

    # Clean lineage passes `lineage audit --strict` with exit code 0!
    clean_dir = tmp_path / "clean_lin"
    clean_dir.mkdir()
    assert cli_main(["lineage", "append", str(clean_dir), "--id", "r0", "--relation", "root", "--status", "completed", "--result", "baseline", "--hypothesis", "base"]) == 0
    assert cli_main(["lineage", "append", str(clean_dir), "--id", "c1", "--parent", "r0", "--relation", "child", "--changed-var", "lr", "--hypothesis", "lower lr", "--status", "completed", "--result", "improved", "--parent-comparison", "vs r0 +0.03"]) == 0
    assert cli_main(["lineage", "append", str(clean_dir), "--id", "rep1", "--parent", "c1", "--relation", "replication", "--hypothesis", "replicate c1", "--status", "completed", "--result", "replicated", "--parent-comparison", "matches c1 within 0.001"]) == 0
    capsys.readouterr()

    rc = cli_main(["lineage", "audit", str(clean_dir), "--strict", "--json"])
    assert rc == 0
    clean_aud = json.loads(capsys.readouterr().out)
    assert clean_aud["clean"] is True
    assert clean_aud["warning_count"] == 0


# ------------------------------------------------------------------ 5. CLI: fast-agent rollback + resume end-to-end


def test_cli_rollback_dry_run_guidance_file_live_rejection_and_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, mpath = _diamond_manifest(tmp_path, required_artifacts=("verdict.json",))
    assert mpath is not None
    run_dir = tmp_path / "run"

    # 1. Run DAG via CLI --mock.
    rc = cli_main(["run", str(mpath), "--mock", "--json"])
    assert rc == 0
    run1_out = json.loads(capsys.readouterr().out)
    assert run1_out["ok"] is True

    unaffected = ["R0", "S0", "S1", "SOFT_ONLY"]
    sibling_before = _node_and_beacon_snapshot(run_dir, unaffected)
    full_before = _tree_snapshot(run_dir)

    # 2. CLI rollback --dry-run (auto-locating manifest from snapshot) -> ZERO writes!
    rc = cli_main(
        [
            "rollback",
            str(run_dir),
            "A",
            "--reason",
            "preview rollback",
            "--guidance",
            "Inline repair note",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True
    assert set(dry_out["closure"]) == {"A", "B", "W", "D", "J"}
    assert dry_out["guidance_written"] is False
    assert _tree_snapshot(run_dir) == full_before

    # 3. Unknown node & mismatched manifest rejected cleanly.
    rc = cli_main(["rollback", str(run_dir), "NO_SUCH_NODE", "--reason", "bad node"])
    assert rc == 1
    assert "Unknown node" in capsys.readouterr().err

    other_manifest = tmp_path / "other_dag.json"
    other_data = json.loads(mpath.read_text(encoding="utf-8"))
    other_data["name"] = "completely-different-dag"
    other_manifest.write_text(json.dumps(other_data), encoding="utf-8")
    rc = cli_main(["rollback", str(run_dir), "A", "--reason", "wrong manifest", "--manifest", str(other_manifest)])
    assert rc == 1
    assert "inputs changed" in capsys.readouterr().err.lower()

    # 4. Live runner rejection via CLI.
    store = BeaconStore(run_dir)
    lock_fd = store.acquire_runner_lock()
    try:
        rc = cli_main(["rollback", str(run_dir), "A", "--reason", "blocked by live runner"])
        assert rc == 1
        assert "owns" in capsys.readouterr().err
    finally:
        store.release_runner_lock(lock_fd)

    # 5. Symlinked --guidance-file rejected cleanly.
    gfile_real = tmp_path / "repair.md"
    gfile_real.write_text("Fix calibration seed and verify negative control.\n", encoding="utf-8")
    gfile_link = tmp_path / "repair_link.md"
    gfile_link.symlink_to(gfile_real)
    rc = cli_main(["rollback", str(run_dir), "A", "--reason", "symlink guidance", "--guidance-file", str(gfile_link)])
    assert rc == 1
    assert "symlink" in capsys.readouterr().err.lower()

    # 6. Real CLI rollback with --guidance-file and explicit --manifest, human-readable output.
    rc = cli_main(
        [
            "rollback",
            str(run_dir),
            "A",
            "--reason",
            "recalibrate A",
            "--guidance-file",
            str(gfile_real),
            "--manifest",
            str(mpath),
        ]
    )
    assert rc == 0
    rb_text = capsys.readouterr().out
    assert "ROLLED BACK: target=A" in rb_text
    assert "Unaffected siblings preserved (4)" in rb_text
    assert (run_dir / "A" / ROLLBACK_GUIDANCE_FILENAME).is_file()
    _assert_unaffected_preserved(sibling_before, _node_and_beacon_snapshot(run_dir, unaffected), ("L0", "L3", "L4"))

    # 7. CLI `fast-agent resume` executes ONLY the rolled-back closure and preserves unaffected siblings!
    rc = cli_main(["resume", str(run_dir), "--mock", "--json"])
    assert rc == 0
    res_out = json.loads(capsys.readouterr().out)
    assert res_out["ok"] is True
    assert not (run_dir / "A" / ROLLBACK_GUIDANCE_FILENAME).exists()
    # Confirm A's prompt transcript on resume contained the guidance from --guidance-file!
    run_id = store.prior_run()["run_id"]
    cold_prompt = (run_dir / "transcripts" / run_id / "A" / "exec_prompt_cold.md").read_text(encoding="utf-8")
    assert "## Rollback Repair Guidance" in cold_prompt
    assert "Fix calibration seed and verify negative control." in cold_prompt
    # Unaffected siblings remained byte-for-byte unchanged on disk.
    sibling_after = _node_and_beacon_snapshot(run_dir, unaffected)
    for key, raw in sibling_before.items():
        if key != "lane_sessions.json":
            assert sibling_after[key] == raw


# ------------------------------------------------------------------ 6. Stdlib-only & < 10 ms bare import gate


def test_bare_import_fast_agent_stdlib_only_and_under_10ms() -> None:
    import fast_agent

    pkg_src = str(Path(fast_agent.__file__).resolve().parents[1])
    code = (
        "import json, sys, time\n"
        f"sys.path.insert(0, {pkg_src!r})\n"
        "t0 = time.perf_counter()\n"
        "import fast_agent\n"
        "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "stdlib = sys.stdlib_module_names | set(sys.builtin_module_names) | {'__main__', 'builtins', 'fast_agent'}\n"
        "non_stdlib = sorted(m for m in sys.modules if m.split('.')[0] not in stdlib and not m.startswith('_frozen_'))\n"
        "print(json.dumps({'dt_ms': dt_ms, 'non_stdlib': non_stdlib}))\n"
    )
    timings: list[float] = []
    for _ in range(7):
        proc = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, check=True)
        rec = json.loads(proc.stdout.strip())
        assert rec["non_stdlib"] == []
        timings.append(float(rec["dt_ms"]))
    assert statistics.median(timings) < 10.0

    # Also verify importing beacons, prompts, runner, cli, lineage brings in ZERO non-stdlib packages!
    full_code = (
        "import json, sys\n"
        f"sys.path.insert(0, {pkg_src!r})\n"
        "import fast_agent.beacons, fast_agent.cli, fast_agent.evidence, fast_agent.lineage, fast_agent.prompts, fast_agent.runner\n"
        "stdlib = sys.stdlib_module_names | set(sys.builtin_module_names) | {'__main__', 'builtins', 'fast_agent'}\n"
        "non_stdlib = sorted(m for m in sys.modules if m.split('.')[0] not in stdlib and not m.startswith('_frozen_'))\n"
        "print(json.dumps({'non_stdlib': non_stdlib}))\n"
    )
    proc_full = subprocess.run([sys.executable, "-S", "-c", full_code], capture_output=True, text=True, check=True)
    rec_full = json.loads(proc_full.stdout.strip())
    assert rec_full["non_stdlib"] == []


# ------------------------------------------------------------------ 7. Blind-review regression tests (P0-1, P1-1..P1-5, NIT-1..NIT-5)


def test_p0_1_rollback_drops_poisoned_warm_sessions_and_protects_same_lane_siblings(tmp_path: Path) -> None:
    """Verify rolled-back exec/plan/review start cold (`resume_session is None`), settled same-lane siblings
    stay preserved, and active mid-turn PAUSED/WAITING_HW same-lane siblings fail closed."""
    manifest = {
        "name": "same-lane-session-safety",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "planner": {"provider": "mock", "warm_resume": True},
            "executor": {"provider": "mock", "warm_resume": True},
            "reviewer": {"provider": "mock", "warm_resume": True},
            "fixer": {"provider": "mock", "warm_resume": True},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json", "receipt.json"]},
        "lanes": [
            {"id": "L0", "name": "shared-lane", "nodes": ["S_SAME", "A", "B"]},
            {"id": "L1", "name": "other-lane", "nodes": ["S_OTHER"]},
        ],
        "nodes": [
            {"id": "S_SAME", "lane": "L0", "wave": 0, "prompt_text": "Settled same-lane sibling", "plan_enabled": True},
            {"id": "S_OTHER", "lane": "L1", "wave": 0, "prompt_text": "Other-lane sibling"},
            {"id": "A", "lane": "L0", "wave": 1, "prompt_text": "Target A", "plan_enabled": True},
            {"id": "B", "lane": "L0", "wave": 2, "prompt_text": "Child B", "hard_deps": ["A"], "plan_enabled": True},
        ],
    }
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    spec = load_dag_spec(mpath)

    # Pass 1: run full DAG so lane_sessions.json holds exec, plan, review sessions on both L0 and L1.
    seen_pass1: list[tuple[str, str, str | None]] = []
    base_handler = _make_mock_handler()

    def _rec_handler(records: list[tuple[str, str, str | None]], prompts_out: dict[str, list[str]] | None = None) -> Any:
        def _h(req: ProviderRequest) -> ProviderResult:
            records.append((req.node_id, req.role, req.resume_session))
            if prompts_out is not None:
                prompts_out.setdefault(f"{req.node_id}:{req.role}", []).append(req.prompt_text)
            return base_handler(req)

        return _h

    r1 = DagRunner(spec, backend=MockProviderBackend(_rec_handler(seen_pass1)), poll_interval_s=0.01, retry_backoff_base_s=0.0)
    assert r1.run(install_signals=False).ok is True

    store = BeaconStore(spec.run_dir, spec=spec)
    sess_before = json.loads(store.sessions_path.read_text(encoding="utf-8"))
    assert {"exec", "plan", "review"} <= set(sess_before["L0"])
    assert {"exec", "review"} <= set(sess_before["L1"])

    # Snapshot settled same-lane sibling S_SAME and other-lane sibling S_OTHER.
    sib_before = _node_and_beacon_snapshot(spec.run_dir, ["S_SAME", "S_OTHER"])

    # Case A: If unaffected same-lane sibling S_SAME holds an active mid-turn PAUSED/WAITING_HW
    # checkpoint sharing a role session, rollback MUST fail closed (both dry_run=True and dry_run=False)!
    s_same_orig_beacon = (store.beacons_dir / "S_SAME.beacon").read_bytes()
    s_same_orig_json = (store.beacons_dir / "S_SAME.beacon.json").read_bytes()
    store.write_exec(
        "S_SAME",
        ExecTag.PAUSED,
        "Paused mid-turn",
        {"lane": "L0", "paused_mid_turn": True, "session_id": sess_before["L0"]["exec"]},
        render=False,
    )
    with pytest.raises(DagValidationError, match="unaffected same-lane sibling 'S_SAME'"):
        store.rollback_closure(spec, "A", reason="should fail closed", dry_run=True)
    with pytest.raises(DagValidationError, match="unaffected same-lane sibling 'S_SAME'"):
        store.rollback_closure(spec, "A", reason="should fail closed", dry_run=False)

    # Also test WAITING_HW mid-turn checkpoint fail-closed.
    store.write_exec(
        "S_SAME",
        ExecTag.WAITING_HW,
        "Waiting on hw",
        {"lane": "L0", "waiting_hw": True, "session_id": sess_before["L0"]["exec"]},
        render=False,
    )
    with pytest.raises(DagValidationError, match="unaffected same-lane sibling 'S_SAME'"):
        store.rollback_closure(spec, "A", reason="should fail closed on hw", dry_run=False)

    # Restore S_SAME settled PROCEED beacon so S_SAME is settled (no active checkpoint).
    (store.beacons_dir / "S_SAME.beacon").write_bytes(s_same_orig_beacon)
    (store.beacons_dir / "S_SAME.beacon.json").write_bytes(s_same_orig_json)

    # Case B: Roll back A with guidance -> succeeds, clears L0 stale exec/plan/review sessions, preserves L1 & S_SAME!
    rb = store.rollback_closure(spec, "A", reason="poisoned reasoning", repair_guidance="Use exact integer arithmetic")
    assert rb["closure"] == ["A", "B"]
    assert set(rb["sessions_cleared"]["L0"]) >= {"exec", "plan", "review"}
    assert "L1" not in rb["sessions_cleared"]
    sess_after = json.loads(store.sessions_path.read_text(encoding="utf-8"))
    assert sess_after["L1"] == sess_before["L1"]
    assert "exec" not in sess_after["L0"]
    assert "plan" not in sess_after["L0"]
    assert "review" not in sess_after["L0"]
    _assert_unaffected_preserved(sib_before, _node_and_beacon_snapshot(spec.run_dir, ["S_SAME", "S_OTHER"]), ("L1",))

    # Pass 2: Resume -> first rolled-back exec, plan, AND review on L0 MUST have resume_session is None!
    # Also verify NIT-1: build_planner_prompt injects Rollback Repair Guidance into A's regenerated mini-plan!
    seen_pass2: list[tuple[str, str, str | None]] = []
    prompts_pass2: dict[str, list[str]] = {}
    r2 = DagRunner(
        spec,
        backend=MockProviderBackend(_rec_handler(seen_pass2, prompts_pass2)),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.0,
    )
    assert r2.run(resume=True, install_signals=False).ok is True

    # Neither S_SAME nor S_OTHER ran again.
    assert all(nid not in {"S_SAME", "S_OTHER"} for nid, _role, _sid in seen_pass2)
    # First exec, plan, and review on rolled-back target A MUST start cold (resume_session is None)!
    first_a_exec = next(sid for nid, role, sid in seen_pass2 if nid == "A" and role == "exec")
    first_a_plan = next(sid for nid, role, sid in seen_pass2 if nid == "A" and role == "plan")
    first_a_rev = next(sid for nid, role, sid in seen_pass2 if nid == "A" and role == "review")
    assert first_a_exec is None
    assert first_a_plan is None
    assert first_a_rev is None
    # NIT-1: A's regenerated mini-planner prompt received the Rollback Repair Guidance, while blind review did NOT!
    assert "## Rollback Repair Guidance" in prompts_pass2["A:plan"][0]
    assert "Use exact integer arithmetic" in prompts_pass2["A:plan"][0]
    assert "## Rollback Repair Guidance" not in prompts_pass2["A:review"][0]


def test_p1_1_and_nit_4_cli_lineage_symlink_and_nonexistent_path_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real_dir = tmp_path / "real_lin"
    real_dir.mkdir()
    assert cli_main(["lineage", "append", str(real_dir), "--id", "r0", "--relation", "root", "--status", "completed", "--result", "baseline", "--hypothesis", "base"]) == 0
    capsys.readouterr()

    # P1-1: Symlinked run_dir rejected on show, audit, AND append (not bypassed by .resolve()).
    sym_dir = tmp_path / "sym_lin"
    sym_dir.symlink_to(real_dir)
    for argv in (
        ["lineage", "show", str(sym_dir)],
        ["lineage", "audit", str(sym_dir)],
        ["lineage", "append", str(sym_dir), "--id", "c1", "--parent", "r0", "--relation", "retry"],
    ):
        assert cli_main(argv) == 1
        assert "symlink" in capsys.readouterr().err.lower()

    # P1-1: Symlinked .jsonl target rejected on show, audit, AND append.
    sym_jsonl = tmp_path / "sym_experiments.jsonl"
    sym_jsonl.symlink_to(real_dir / "experiments.jsonl")
    for argv in (
        ["lineage", "show", str(sym_jsonl)],
        ["lineage", "audit", str(sym_jsonl)],
        ["lineage", "append", str(sym_jsonl), "--id", "c1", "--parent", "r0", "--relation", "retry"],
    ):
        assert cli_main(argv) == 1
        assert "symlink" in capsys.readouterr().err.lower()

    # NIT-4: Nonexistent directory/file on read-only show/audit returns 1 with ZERO filesystem writes!
    missing_dir = tmp_path / "typo_nonexistent_dir"
    assert not missing_dir.exists()
    assert cli_main(["lineage", "show", str(missing_dir)]) == 1
    assert "does not exist" in capsys.readouterr().err.lower()
    assert not missing_dir.exists()

    assert cli_main(["lineage", "audit", str(missing_dir)]) == 1
    assert "does not exist" in capsys.readouterr().err.lower()
    assert not missing_dir.exists()


def test_p1_2_and_p1_3_lstat_fifo_symlink_archive_and_validate_resume_guards(tmp_path: Path) -> None:
    _, mpath = _diamond_manifest(tmp_path, required_artifacts=("verdict.json",))
    assert mpath is not None
    spec = load_dag_spec(mpath)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.write_exec("R0", ExecTag.PROCEED, "ok", {"lane": "L0"})
    store.write_review("R0", ReviewTag.PASS, "ok", {"lane": "L0"})
    store.write_exec("A", ExecTag.PROCEED, "ok", {"lane": "L1"})
    (spec.run_dir / "A" / "verdict.json").write_text('{"tag":"PROCEED"}\n', encoding="utf-8")

    # P1-3: Mismatched DagSpec rejected directly by store.rollback_closure (both dry_run=True and False).
    other_data = json.loads(mpath.read_text(encoding="utf-8"))
    other_data["name"] = "wrong-spec"
    other_spec = load_dag_spec(other_data, base_dir=tmp_path)
    with pytest.raises(DagValidationError, match="inputs changed"):
        store.rollback_closure(other_spec, "A", reason="mismatch", dry_run=True)
    with pytest.raises(DagValidationError, match="inputs changed"):
        store.rollback_closure(other_spec, "A", reason="mismatch", dry_run=False)

    # P1-2: FIFO events.jsonl rejected cleanly (no hang).
    events_p = spec.run_dir / "events.jsonl"
    os.mkfifo(events_p)
    try:
        with pytest.raises(DagValidationError, match="regular file"):
            store.rollback_closure(spec, "A", reason="fifo events", dry_run=True)
    finally:
        events_p.unlink()

    # P1-2: Symlinked history/ and history/<nid> rejected cleanly.
    ext_dir = tmp_path / "ext_hist"
    ext_dir.mkdir()
    hist_p = spec.run_dir / "history"
    hist_p.symlink_to(ext_dir)
    try:
        with pytest.raises(DagValidationError, match="symlink"):
            store.rollback_closure(spec, "A", reason="symlink history", dry_run=True)
        with pytest.raises(ValueError, match="symlink"):
            archive_outputs(spec.run_dir / "A")
    finally:
        hist_p.unlink()

    # P1-2: Symlinked lane_sessions.json rejected cleanly.
    ext_sess = tmp_path / "ext_sess.json"
    ext_sess.write_text("{}\n", encoding="utf-8")
    store.sessions_path.symlink_to(ext_sess)
    try:
        with pytest.raises(DagValidationError, match="symlink"):
            store.rollback_closure(spec, "A", reason="symlink sessions", dry_run=True)
    finally:
        store.sessions_path.unlink()

    # P1-2: FIFO runner.lock rejected by both rollback_closure and try_runner_lock without hanging.
    rlock = spec.run_dir / "runner.lock"
    os.mkfifo(rlock)
    try:
        with pytest.raises(DagValidationError, match="regular file"):
            store.rollback_closure(spec, "A", reason="fifo lock", dry_run=True)
        with pytest.raises(OSError, match="regular file"):
            try_runner_lock(spec.run_dir)
    finally:
        rlock.unlink()

    # P1-2: archive_outputs rejects absolute paths and '..' traversal in `only`.
    with pytest.raises(ValueError, match="stay inside"):
        archive_outputs(spec.run_dir / "A", only={"../R0/verdict.json"})
    with pytest.raises(ValueError, match="stay inside"):
        archive_outputs(spec.run_dir / "A", only={"/etc/passwd"})

    # NIT-3: _archive_rollback_guidance safely handles directory and FIFO rollback_guidance.md.
    runner = DagRunner(spec, backend=MockProviderBackend(), poll_interval_s=0.01, retry_backoff_base_s=0.0)
    gpath = spec.run_dir / "A" / ROLLBACK_GUIDANCE_FILENAME
    gpath.mkdir()
    (gpath / "nested.txt").write_text("x", encoding="utf-8")
    runner._archive_rollback_guidance(spec.run_dir / "A")
    assert not gpath.exists()

    os.mkfifo(gpath)
    runner._archive_rollback_guidance(spec.run_dir / "A")
    assert not os.path.lexists(gpath)


def test_p1_4_soft_dep_kill_ready_and_active_upstream_fix_waiting_deps(tmp_path: Path) -> None:
    manifest = {
        "name": "soft-and-fix-readiness",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {"executor": {"provider": "mock"}, "reviewer": {"provider": "mock"}, "fixer": {"provider": "mock"}},
        "audit": {"forbid_repo_edits": False},
        "lanes": [
            {"id": "L0", "nodes": ["H0"]},
            {"id": "L1", "nodes": ["S0"]},
            {"id": "L2", "nodes": ["TARGET"]},
        ],
        "nodes": [
            {"id": "H0", "lane": "L0", "prompt_text": "hard dep"},
            {"id": "S0", "lane": "L1", "prompt_text": "soft dep"},
            {"id": "TARGET", "lane": "L2", "prompt_text": "target", "hard_deps": ["H0"], "soft_deps": ["S0"]},
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.write_exec("H0", ExecTag.PROCEED, "ok", {"lane": "L0"})
    store.write_exec("S0", ExecTag.KILL, "honest kill", {"lane": "L1"})
    store.write_exec("TARGET", ExecTag.PROCEED, "ok", {"lane": "L2"})

    # soft_dep=KILL (settled!) + hard_dep=PROCEED -> TARGET MUST be READY!
    r1 = store.rollback_closure(spec, "TARGET", reason="soft kill is settled", dry_run=True)
    assert r1["reset_tags"]["TARGET"] == ExecTag.READY.value

    # soft_dep=STOPPED (unsettled without override) -> TARGET MUST be WAITING_DEPS!
    store.write_exec("S0", ExecTag.STOPPED, "stopped", {"lane": "L1"})
    r2 = store.rollback_closure(spec, "TARGET", reason="soft stopped", dry_run=True)
    assert r2["reset_tags"]["TARGET"] == ExecTag.WAITING_DEPS.value

    # soft_dep=STOPPED WITH manual override -> terminal override -> TARGET is READY!
    store.set_override("S0", ExecTag.KILL, reason="operator override")
    r3 = store.rollback_closure(spec, "TARGET", reason="soft override", dry_run=True)
    assert r3["reset_tags"]["TARGET"] == ExecTag.READY.value
    store.clear_override("S0")

    # Active upstream fix (RUNNING / PAUSED / WAITING_HW) on H0 -> TARGET MUST be WAITING_DEPS!
    store.write_exec("S0", ExecTag.KILL, "settled", {"lane": "L1"})
    for active_fix in (FixTag.RUNNING, FixTag.PAUSED, FixTag.WAITING_HW):
        store.write_fix("H0", active_fix, "fixing", {"lane": "L0"})
        r_fix = store.rollback_closure(spec, "TARGET", reason="upstream fix active", dry_run=True)
        assert r_fix["reset_tags"]["TARGET"] == ExecTag.WAITING_DEPS.value
    store.write_fix("H0", FixTag.FIXED, "done", {"lane": "L0"})
    assert store.rollback_closure(spec, "TARGET", reason="fix done", dry_run=True)["reset_tags"]["TARGET"] == ExecTag.READY.value


def test_p1_5_and_nit_2_non_utf8_oversized_guidance_and_saved_steal_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, mpath = _diamond_manifest(tmp_path, required_artifacts=("verdict.json",))
    assert mpath is not None
    run_dir = tmp_path / "run"

    # Launch with --steal so snapshot saves steal_enabled=True!
    assert cli_main(["run", str(mpath), "--mock", "--steal", "--json"]) == 0
    capsys.readouterr()

    # P1-5: Non-UTF-8 --guidance-file fails cleanly with exit 1 (no UnicodeDecodeError traceback).
    bad_utf8 = tmp_path / "bad_guidance.bin"
    bad_utf8.write_bytes(b"\xff\xfe\x80invalid-utf8")
    rc = cli_main(["rollback", str(run_dir), "A", "--reason", "bad utf8", "--guidance-file", str(bad_utf8)])
    assert rc == 1
    assert "not valid utf-8" in capsys.readouterr().err.lower()

    # P1-5: Oversized --guidance-file (> 256 KiB) fails cleanly with exit 1.
    big_file = tmp_path / "big_guidance.md"
    big_file.write_text("x" * (256 * 1024 + 10), encoding="utf-8")
    rc = cli_main(["rollback", str(run_dir), "A", "--reason", "too big", "--guidance-file", str(big_file)])
    assert rc == 1
    assert "exceeds" in capsys.readouterr().err.lower()

    # NIT-2: Rollback restores saved --steal flag so steal beacons reset to WAITING (not SKIPPED)!
    assert cli_main(["rollback", str(run_dir), "A", "--reason", "check steal restore", "--json"]) == 0
    capsys.readouterr()
    store = BeaconStore(run_dir)
    assert store.read_steal_tag("A") == StealTag.WAITING
    assert store.read_steal_tag("B") == StealTag.WAITING


def test_nit_5_rollback_modes_survey_async_reviews_defense_audit_and_from_tickets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. --survey + --async-reviews + --defense-audit-on-kill rollback & resume!
    manifest = {
        "name": "modes-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_modes"),
        "models": {
            "executor": {"provider": "mock", "model": "gpt-6.3-astra", "warm_resume": True},
            "reviewer": {"provider": "mock", "model": "fable", "warm_resume": True},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L0", "nodes": ["A", "B"]},
            {"id": "L1", "nodes": ["S"]},
        ],
        "nodes": [
            {"id": "A", "lane": "L0", "wave": 0, "prompt_text": "Node A"},
            {"id": "B", "lane": "L0", "wave": 1, "prompt_text": "Node B", "hard_deps": ["A"], "wait_review_of": ["A"]},
            {"id": "S", "lane": "L1", "wave": 0, "prompt_text": "Sibling S"},
        ],
    }
    mpath = tmp_path / "modes.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    run_modes = tmp_path / "run_modes"

    rc = cli_main(["run", str(mpath), "--mock", "--survey", "--async-reviews", "--defense-audit-on-kill", "--json"])
    assert rc == 0
    capsys.readouterr()

    store = BeaconStore(run_modes)
    sess_before = json.loads(store.sessions_path.read_text(encoding="utf-8"))
    assert "exec:A" in sess_before["L0"]
    assert "exec:S" in sess_before["L1"]

    rc = cli_main(["rollback", str(run_modes), "A", "--reason", "survey rollback", "--guidance", "Fix A", "--json"])
    assert rc == 0
    rb = json.loads(capsys.readouterr().out)
    assert rb["closure"] == ["A", "B"]
    assert "exec:A" in rb["sessions_cleared"]["L0"]
    assert "exec:B" in rb["sessions_cleared"]["L0"]
    assert "L1" not in rb["sessions_cleared"]
    sess_after = json.loads(store.sessions_path.read_text(encoding="utf-8"))
    assert sess_after["L1"] == sess_before["L1"]

    rc = cli_main(["resume", str(run_modes), "--mock", "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # 2. tk: / from_tickets.resolved.json auto-resolution on rollback + resume!
    tk_repo = tmp_path / "tk_repo"
    tdir = tk_repo / ".tickets"
    tdir.mkdir(parents=True)
    (tdir / "fs-1001.md").write_text(
        "---\nid: fs-1001\nstatus: open\ndeps: []\npriority: 2\ntype: task\ntags: [demo]\n---\n# Ticket 1\nDo step 1.\n",
        encoding="utf-8",
    )
    (tdir / "fs-1002.md").write_text(
        "---\nid: fs-1002\nstatus: open\ndeps: [fs-1001]\npriority: 2\ntype: task\ntags: [demo]\n---\n# Ticket 2\nDo step 2.\n",
        encoding="utf-8",
    )
    tk_run = tmp_path / "tk_run"
    rc = cli_main(
        [
            "run",
            "tk:fs-1002",
            "--repo-dir",
            str(tk_repo),
            "--run-dir",
            str(tk_run),
            "--no-tk-sync",
            "--mock",
            "--json",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    tk_store = BeaconStore(tk_run)
    saved_m = tk_store.saved_manifest_path()
    assert saved_m is not None and saved_m.is_file()
    # Rollback auto-discovers materialized tk: manifest without --manifest!
    rc = cli_main(["rollback", str(tk_run), "fs-1001", "--reason", "retry ticket 1", "--guidance", "Re-verify", "--json"])
    assert rc == 0
    tk_rb = json.loads(capsys.readouterr().out)
    assert tk_rb["closure"] == ["fs-1001", "fs-1002"]
    assert tk_rb["reset_tags"] == {"fs-1001": "READY", "fs-1002": "WAITING_DEPS"}
    rc = cli_main(["resume", str(tk_run), "--mock", "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # 3. Inline `from_tickets` manifest (`from_tickets.resolved.json`) rollback + resume even after ticket body edits!
    ft_run = tmp_path / "ft_run"
    ft_manifest = tmp_path / "from_tickets_dag.json"
    ft_manifest.write_text(
        json.dumps(
            {
                "name": "inline-from-tickets",
                "repo_dir": str(tk_repo),
                "run_dir": str(ft_run),
                "audit": {"forbid_repo_edits": False},
                "from_tickets": {"ids": ["fs-1002"], "tickets_enabled": False},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    assert cli_main(["run", str(ft_manifest), "--mock", "--json"]) == 0
    capsys.readouterr()
    ft_store = BeaconStore(ft_run)
    ft_saved = ft_store.saved_manifest_path()
    assert ft_saved is not None and ft_saved.name == "from_tickets.resolved.json"
    # Mutate live ticket file on disk to prove rollback & resume stay pinned to frozen `from_tickets.resolved.json`!
    (tdir / "fs-1001.md").write_text(
        "---\nid: fs-1001\nstatus: in_progress\ndeps: []\npriority: 2\ntype: task\ntags: [demo]\n---\n# Ticket 1\nEdited live note.\n",
        encoding="utf-8",
    )
    rc = cli_main(["rollback", str(ft_run), "fs-1001", "--reason", "retry frozen ticket", "--json"])
    assert rc == 0
    ft_rb = json.loads(capsys.readouterr().out)
    assert ft_rb["closure"] == ["fs-1001", "fs-1002"]
    rc = cli_main(["resume", str(ft_run), "--mock", "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # Direct check on build_planner_prompt (NIT-1) when rollback_guidance.md exists vs absent.
    spec_modes = load_dag_spec(mpath, run_dir_override=run_modes, check_files=False, resume=True, survey_for=lambda _: True, async_reviews_for=lambda _: True, defense_audit_on_kill_for=lambda _: True)
    node_a = spec_modes.node_by_id["A"]
    lane_l0 = spec_modes.lane_by_id["L0"]
    assert "## Rollback Repair Guidance" not in build_planner_prompt(spec_modes, lane_l0, node_a, upstream_tags={}, is_warm=False)
    (run_modes / "A" / ROLLBACK_GUIDANCE_FILENAME).write_text("Plan around bug #7\n", encoding="utf-8")
    plan_p = build_planner_prompt(spec_modes, lane_l0, node_a, upstream_tags={}, is_warm=False)
    assert "## Rollback Repair Guidance" in plan_p
    assert "Plan around bug #7" in plan_p


def test_cross_feature_rollback_preserves_defense_calibration_cli_and_persisted_monitor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `fast-agent rollback` works seamlessly on runs launched with `--defense-calibration` + persisted monitor."""
    from fast_agent.cli import main as cli_main
    from fast_agent.defense_audit import (
        evaluate_negative_control_calibration,
        record_persisted_early_kill_observation,
    )

    cal_path = tmp_path / "cal.json"
    cal_path.write_text(json.dumps(evaluate_negative_control_calibration(0, 62).to_dict(), indent=2), encoding="utf-8")

    run_dir = tmp_path / "run_cal_rb"
    mpath = tmp_path / "cal_rb_dag.json"
    mpath.write_text(
        json.dumps(
            {
                "name": "cal-rb-dag",
                "repo_dir": str(tmp_path),
                "run_dir": str(run_dir),
                "audit": {"forbid_repo_edits": False, "defense_monitor_enabled": True},
                "models": {
                    "executor": {"provider": "mock", "model": "gpt-5.4", "skills": [], "lens_skills": []},
                    "reviewer": {
                        "provider": "mock",
                        "model": "gemini-4-neon-high",
                        "mode": "read-only",
                        "skills": [],
                        "lens_skills": [],
                    },
                },
                "lanes": [{"id": "L0", "nodes": ["A", "B"]}],
                "nodes": [
                    {"id": "A", "lane": "L0", "prompt_text": "do A"},
                    {"id": "B", "lane": "L0", "hard_deps": ["A"], "prompt_text": "do B"},
                ],
            }
        ),
        encoding="utf-8",
    )

    assert cli_main(["run", str(mpath), "--mock", "--defense-audit-on-kill", "--defense-calibration", str(cal_path), "--json"]) == 0
    capsys.readouterr()

    # Seed persisted cross-run EarlyKillNegativeControlMonitor under defense_audits/negative_control_monitor.json
    mon_path = run_dir / "defense_audits" / "negative_control_monitor.json"
    record_persisted_early_kill_observation(mon_path, false_exoneration=False)
    assert mon_path.is_file()

    # Rollback A -> closure [A, B] MUST validate --defense-calibration resume identity AND preserve monitor JSON!
    assert cli_main(["rollback", str(run_dir), "A", "--reason", "recheck after calibration", "--guidance", "Fix A", "--json"]) == 0
    rb = json.loads(capsys.readouterr().out)
    assert rb["closure"] == ["A", "B"]
    assert mon_path.is_file()
    assert json.loads(mon_path.read_text(encoding="utf-8"))["total_controls"] == 1

    # Resume succeeds cleanly with saved --defense-calibration & --defense-audit-on-kill preserved
    assert cli_main(["resume", str(run_dir), "--mock", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_blind_review_p1_4_rollback_prunes_failover_state_and_validates_lstat(tmp_path: Path) -> None:
    """P1-4: rollback_closure validates beacons/failover_state.json via lstat, prunes closure node families and
    cleared session metadata under runner.lock, and preserves cooldowns, sticky_lanes, history, and unaffected siblings."""
    import os

    from fast_agent.beacons import BeaconStore
    from fast_agent.cli import main as cli_main
    from fast_agent.models import DagValidationError, load_dag_spec

    run_dir = tmp_path / "run_fo_rb"
    mpath = tmp_path / "fo_rb_dag.json"
    manifest = {
        "name": "fo-rb-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "audit": {"forbid_repo_edits": False},
        "models": {
            "executor": {"provider": "mock", "model": "gpt-5.4", "skills": [], "lens_skills": []},
            "reviewer": {
                "provider": "mock",
                "model": "gemini-4-neon-high",
                "mode": "read-only",
                "skills": [],
                "lens_skills": [],
            },
        },
        "lanes": [
            {"id": "L0", "nodes": ["A", "B"]},
            {"id": "L1", "nodes": ["C"]},
        ],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "do A"},
            {"id": "B", "lane": "L0", "hard_deps": ["A"], "prompt_text": "do B"},
            {"id": "C", "lane": "L1", "prompt_text": "do C"},
        ],
    }
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    assert cli_main(["run", str(mpath), "--mock", "--json"]) == 0

    spec = load_dag_spec(manifest, base_dir=tmp_path)
    store = BeaconStore(run_dir)

    # Seed lane_sessions.json & beacons/failover_state.json with affected + unaffected entries.
    (run_dir / "lane_sessions.json").write_text(
        json.dumps(
            {
                "L0": {"exec": "s-l0-exec", "review": "s-l0-rev", "fix_reset_A_c1": "s-l0-fr"},
                "L1": {"exec": "s-l1-exec"},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    fo_path = run_dir / "beacons" / "failover_state.json"
    initial_fo = {
        "schema_version": 1,
        "updated_at": "2026-12-17T00:00:00Z",
        "cooldowns": {
            "codex::gpt-5.4": {
                "until": 9999999999.0,
                "reason": "429",
                "trigger": "rate_limit",
                "set_at": 1000.0,
                "cooldown_s": 60.0,
            }
        },
        "sticky_lanes": {"L1::exec": {"provider": "agy", "model": "gemini-4-neon-high"}},
        "session_providers": {
            "L0::exec": "codex",
            "L0::review": "agy",
            "L0::fix_reset_A_c1": "codex",
            "L1::exec": "agy",
        },
        "session_started_at": {
            "L0::exec::codex::gpt-5.4": 1000.0,
            "L0::review::agy::gemini-4-neon-high": 1001.0,
            "L0::fix_reset_A_c1::codex::gpt-5.4": 1002.0,
            "L1::exec::agy::gemini-4-neon-high": 1003.0,
        },
        "node_exec_family": {"A": "openai", "B": "openai", "C": "google"},
        "node_author_families": {"A": ["openai", "anthropic"], "B": ["openai"], "C": ["google"]},
        "events": [{"kind": "failover", "node": "A"}],
        "total_failovers": 7,
        "handoff_seq": 3,
    }
    fo_path.write_text(json.dumps(initial_fo, indent=2) + "\n", encoding="utf-8")

    # dry_run MUST NOT mutate failover_state.json!
    plan = store.rollback_closure(spec, "A", reason="dry check", dry_run=True)
    assert plan["closure"] == ["A", "B"]
    assert json.loads(fo_path.read_text(encoding="utf-8")) == initial_fo

    # Real rollback prunes A/B families and L0 cleared sessions while preserving cooldowns, history, and L1/C!
    res = store.rollback_closure(spec, "A", reason="rework A")
    assert res["closure"] == ["A", "B"]
    after_fo = json.loads(fo_path.read_text(encoding="utf-8"))
    assert after_fo["node_exec_family"] == {"C": "google"}
    assert after_fo["node_author_families"] == {"C": ["google"]}
    assert after_fo["session_providers"] == {"L1::exec": "agy"}
    assert after_fo["session_started_at"] == {"L1::exec::agy::gemini-4-neon-high": 1003.0}
    assert after_fo["cooldowns"] == initial_fo["cooldowns"]
    assert after_fo["sticky_lanes"] == initial_fo["sticky_lanes"]
    assert after_fo["events"] == initial_fo["events"]
    assert after_fo["total_failovers"] == 7
    assert after_fo["handoff_seq"] == 3

    # Symlink and FIFO at beacons/failover_state.json MUST fail closed via _assert_lstat_reg before mutating!
    decoy = tmp_path / "decoy_fo.json"
    decoy.write_text("{}\n", encoding="utf-8")
    fo_path.unlink()
    fo_path.symlink_to(decoy)
    with pytest.raises(DagValidationError, match="failover_state.json"):
        store.rollback_closure(spec, "C", reason="should reject symlink")

    fo_path.unlink()
    os.mkfifo(fo_path)
    with pytest.raises(DagValidationError, match="failover_state.json"):
        store.rollback_closure(spec, "C", reason="should reject fifo")
    fo_path.unlink()
