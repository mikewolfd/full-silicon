"""Pure-CPU regression tests for the beacon state machine: resume, pause, stop, audit baselines, session reuse."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import threading
import time

import pytest

from fast_agent.audit import capture_git_baseline, parse_exec_verdict, run_deterministic_pre_audit
from fast_agent.beacons import BeaconStore, atomic_write_text
from fast_agent.models import (
    AuditPolicy,
    ExecTag,
    FixTag,
    NodeSpec,
    PlanTag,
    ReviewTag,
    load_dag_spec,
)
from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult
from fast_agent.runner import DagRunner, ReviewStep, next_review_step


def _run(runner: DagRunner, *, resume: bool = False, deadline_s: float = 20.0):
    box: dict[str, object] = {}
    t = threading.Thread(target=lambda: box.setdefault("s", runner.run(resume=resume, install_signals=False)), daemon=True)
    t.start()
    t.join(deadline_s)
    assert not t.is_alive(), "DagRunner.run() deadlocked"
    return box["s"]


def _manifest(tmp_path: Path, **extra) -> dict:
    m = {
        "name": "sm-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock"},
            "reviewer": {"provider": "mock"},
            "fixer": {"provider": "mock"},
        },
        "concurrency": {"max_fix_rounds": 2, "recheck_after_fix": True},
        "audit": {"forbid_repo_edits": False},
        "lanes": [{"id": "L0", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "run A"}],
    }
    m.update(extra)
    return m


def _review_json(verdict: str, node_id: str) -> str:
    payload = {"node_id": node_id, "verdict": verdict, "critical_errors": ["x"] if verdict == "NEEDS_FIX" else []}
    return f'```json\n{json.dumps(payload)}\n```'


class Script:
    """Mock handler: exec PROCEED, review NEEDS_FIX, fix FIXED, recheck from a queue; hooks per call."""

    def __init__(self, rechecks=("PASS",), hooks=None):
        self.rechecks = list(rechecks)
        self.hooks = hooks or {}
        self.counts: dict[str, int] = {}
        self.calls: list[tuple[str, str, str | None, str]] = []

    def __call__(self, req: ProviderRequest) -> ProviderResult:
        n = self.counts[req.role] = self.counts.get(req.role, 0) + 1
        self.calls.append((req.node_id, req.role, req.resume_session, req.prompt_text))
        hook = self.hooks.get((req.role, n))
        if hook is not None:
            out = hook(req)
            if out is not None:
                return out
        sid = req.resume_session or f"s-{req.lane_id}-{req.role}"
        if req.role == "exec":
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": req.node_id, "tag": "PROCEED", "hard_invariants_ok": True, "negative_controls_passed": True, "summary": "ok"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=sid, final_text="ok")
        if req.role == "review":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=sid, final_text=_review_json("NEEDS_FIX", req.node_id))
        if req.role == "recheck":
            v = self.rechecks.pop(0) if self.rechecks else "PASS"
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=sid, final_text=_review_json(v, req.node_id))
        if req.role == "fix":
            atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": req.node_id, "status": "FIXED", "summary": "fixed"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=sid, final_text="FIXED")
        return MockProviderBackend().invoke(req, None)  # type: ignore[arg-type]

    def roles(self) -> list[str]:
        return [c[1] for c in self.calls]


# ---------------------------------------------------------------- pure reducer


def test_next_review_step_reducer_covers_every_resume_point() -> None:
    base = dict(
        review_enabled=True,
        fix_enabled=True,
        fix_round=1,
        recheck_tag=None,
        recheck_round=0,
        recheck_after_fix=True,
        max_fix_rounds=2,
    )
    f = lambda **kw: next_review_step(**{**base, **kw})  # noqa: E731
    assert f(review_enabled=False, review_tag=None, fix_tag=None) == (ReviewStep.DONE, 0)
    assert f(review_tag=ReviewTag.PAUSED, fix_tag=FixTag.WAITING_REVIEW) == (ReviewStep.REVIEW, 0)
    assert f(review_tag=ReviewTag.PASS, fix_tag=FixTag.WAITING_REVIEW) == (ReviewStep.DONE, 0)
    assert f(review_tag=ReviewTag.NEEDS_FIX, fix_tag=FixTag.WAITING_REVIEW) == (ReviewStep.FIX, 1)
    assert f(review_tag=ReviewTag.NEEDS_FIX, fix_tag=FixTag.PAUSED, fix_round=2) == (ReviewStep.FIX, 2)
    assert f(review_tag=ReviewTag.NEEDS_FIX, fix_tag=FixTag.FIXED) == (ReviewStep.RECHECK, 1)
    assert f(review_tag=ReviewTag.NEEDS_FIX, fix_tag=FixTag.FIXED, recheck_tag=ReviewTag.PAUSED, recheck_round=1) == (ReviewStep.RECHECK, 1)
    assert f(review_tag=ReviewTag.NEEDS_FIX, fix_tag=FixTag.FIXED, recheck_tag=ReviewTag.NEEDS_FIX, recheck_round=1) == (ReviewStep.FIX, 2)
    # Round 2's fix landed but the recheck on file is round 1's: recheck round 2.
    assert f(review_tag=ReviewTag.NEEDS_FIX, fix_tag=FixTag.FIXED, fix_round=2, recheck_tag=ReviewTag.NEEDS_FIX, recheck_round=1) == (
        ReviewStep.RECHECK,
        2,
    )
    assert f(review_tag=ReviewTag.NEEDS_FIX, fix_tag=FixTag.FIXED, fix_round=2, recheck_tag=ReviewTag.NEEDS_FIX, recheck_round=2) == (
        ReviewStep.DONE,
        0,
    )
    assert f(review_tag=ReviewTag.NEEDS_FIX, fix_tag=FixTag.FAILED) == (ReviewStep.DONE, 0)
    assert f(review_tag=ReviewTag.NEEDS_FIX, fix_tag=FixTag.FIXED, recheck_after_fix=False) == (ReviewStep.DONE, 0)
    assert f(review_tag=ReviewTag.NEEDS_FIX, fix_tag=None, fix_enabled=False) == (ReviewStep.DONE, 0)


def test_two_fix_rounds_with_rechecks_run_in_order(tmp_path: Path) -> None:
    script = Script(rechecks=("NEEDS_FIX", "PASS"))
    runner = DagRunner(load_dag_spec(_manifest(tmp_path), base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    summary = _run(runner)
    assert summary.ok is True
    assert script.roles() == ["exec", "review", "fix", "recheck", "fix", "recheck"]
    assert runner.store.read_json("A.fix")["round"] == 2
    assert runner.store.read_recheck_tag("A") == ReviewTag.PASS


# ---------------------------------------------------------------- recheck / fix resume (M1, M2)


def test_detach_mid_recheck_then_resume_runs_only_the_recheck(tmp_path: Path) -> None:
    holder: dict[str, DagRunner] = {}

    def detach(req: ProviderRequest) -> ProviderResult:
        holder["r"].store.request_pause(immediate=True, detach=True)
        return ProviderResult(rc=-2, elapsed_s=0.01, session_id="s-L0-review", paused=True)

    spec = load_dag_spec(_manifest(tmp_path), base_dir=tmp_path)
    first_script = Script(hooks={("recheck", 1): detach})
    first = DagRunner(spec, backend=MockProviderBackend(first_script), poll_interval_s=0.02)
    holder["r"] = first
    s1 = _run(first)
    assert s1.paused is True
    assert first.store.read_recheck_tag("A") == ReviewTag.PAUSED

    first.store.clear_pause()
    second_script = Script()
    second = DagRunner(spec, backend=MockProviderBackend(second_script), poll_interval_s=0.02)
    s2 = _run(second, resume=True)
    assert s2.ok is True and s2.paused is False
    assert second_script.roles() == ["recheck"]
    assert "Resuming After Operator Pause" in second_script.calls[0][3]
    assert second.store.read_recheck_tag("A") == ReviewTag.PASS


def test_graceful_pause_holds_the_fixer_until_resume(tmp_path: Path) -> None:
    holder: dict[str, DagRunner] = {}
    started = threading.Event()

    def pause_after_review(req: ProviderRequest) -> ProviderResult | None:
        holder["r"].store.request_pause()  # graceful: let this review finish, hold the next turn
        started.set()
        return None

    script = Script(hooks={("review", 1): pause_after_review})
    runner = DagRunner(load_dag_spec(_manifest(tmp_path), base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    holder["r"] = runner
    box: dict[str, object] = {}
    t = threading.Thread(target=lambda: box.setdefault("s", runner.run(install_signals=False)), daemon=True)
    t.start()
    assert started.wait(5)
    deadline = time.monotonic() + 5
    while runner.store.read_fix_tag("A") != FixTag.PAUSED and time.monotonic() < deadline:
        time.sleep(0.02)
    assert runner.store.read_fix_tag("A") == FixTag.PAUSED
    assert "fix" not in script.roles()
    runner.store.clear_pause()
    t.join(10)
    assert not t.is_alive()
    assert script.roles() == ["exec", "review", "fix", "recheck"]


# ---------------------------------------------------------------- stop is resumable (M3, M4)


def test_stop_mid_review_leaves_work_resumable(tmp_path: Path) -> None:
    holder: dict[str, DagRunner] = {}

    def stop(req: ProviderRequest) -> ProviderResult:
        holder["r"].store.request_stop("operator stop")
        return ProviderResult(rc=-2, elapsed_s=0.01, session_id="s-L0-review", paused=True)

    m = _manifest(tmp_path)
    m["lanes"][0]["nodes"] = ["A", "B"]
    m["nodes"].append({"id": "B", "lane": "L0", "prompt_text": "run B", "hard_deps": ["A"], "wait_review_of": ["A"]})
    spec = load_dag_spec(m, base_dir=tmp_path)
    first = DagRunner(spec, backend=MockProviderBackend(Script(hooks={("review", 1): stop})), poll_interval_s=0.02)
    holder["r"] = first
    s1 = _run(first)
    assert s1.stopped is True and s1.paused is False and s1.ok is False
    assert first.store.read_review_tag("A") == ReviewTag.PAUSED  # checkpoint, not a fake terminal state
    assert first.store.read_exec_tag("B") == ExecTag.STOPPED

    first.store.clear_stop()
    script2 = Script(rechecks=("PASS",))
    second = DagRunner(spec, backend=MockProviderBackend(script2), poll_interval_s=0.02)
    s2 = _run(second, resume=True)
    assert s2.ok is True and s2.stopped is False
    assert script2.calls[0][1] == "review" and "Resuming After Operator Pause" in script2.calls[0][3]
    assert second.store.read_exec_tag("B") == ExecTag.PROCEED  # STOPPED node re-ran


def test_stop_mid_exec_resumes_the_same_session(tmp_path: Path) -> None:
    holder: dict[str, DagRunner] = {}

    def stop(req: ProviderRequest) -> ProviderResult:
        holder["r"].store.request_stop("operator stop")
        return ProviderResult(rc=-2, elapsed_s=0.01, session_id="s-L0-exec", paused=True)

    m = _manifest(tmp_path)
    m["nodes"][0]["review_enabled"] = False
    spec = load_dag_spec(m, base_dir=tmp_path)
    first = DagRunner(spec, backend=MockProviderBackend(Script(hooks={("exec", 1): stop})), poll_interval_s=0.02)
    holder["r"] = first
    _run(first)
    assert first.store.read_exec_tag("A") == ExecTag.STOPPED
    first.store.clear_stop()
    script2 = Script()
    second = DagRunner(spec, backend=MockProviderBackend(script2), poll_interval_s=0.02)
    _run(second, resume=True)
    assert script2.calls[0][1] == "exec" and script2.calls[0][2] == "s-L0-exec"
    assert "Resuming After Operator Pause" in script2.calls[0][3]
    assert second.store.read_exec_tag("A") == ExecTag.PROCEED


# ---------------------------------------------------------------- audit (C1, F4)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


def test_git_audit_ignores_preexisting_dirt_and_run_dir_but_catches_new_edits(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "tracked.txt").write_text("v1\n")
    (repo / "user_wip.txt").write_text("wip\n")
    _git(repo, "add", "tracked.txt", "user_wip.txt")
    _git(repo, "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qm", "init")
    (repo / "user_wip.txt").write_text("uncommitted user work\n")  # dirt that predates the run
    (repo / "notes.md").write_text("untracked\n")
    run_dir = repo / "my_dag" / "run"
    node_dir = run_dir / "A"
    node_dir.mkdir(parents=True)
    atomic_write_text(node_dir / "verdict.json", "{}")
    policy = AuditPolicy(forbid_repo_edits=True, required_artifacts=())
    node = NodeSpec(id="A", lane="L0", title="A", prompt_text="x")

    baseline = capture_git_baseline(repo)
    clean = run_deterministic_pre_audit(
        repo_dir=repo, node_dir=node_dir, node=node, policy=policy, git_baseline=baseline, exclude_dirs=(run_dir,)
    )
    assert clean.unexpected_git_changes == ()

    time.sleep(0.01)
    (repo / "tracked.txt").write_text("agent edit\n")
    (repo / "user_wip.txt").write_text("agent clobbered user work\n")
    (repo / "notes.md").unlink()
    dirty = run_deterministic_pre_audit(
        repo_dir=repo, node_dir=node_dir, node=node, policy=policy, git_baseline=baseline, exclude_dirs=(run_dir,)
    )
    joined = "\n".join(dirty.unexpected_git_changes)
    assert "tracked.txt" in joined
    assert "user_wip.txt (changed during run)" in joined
    assert "notes.md (reverted during run)" in joined
    assert "my_dag" not in joined


def test_failed_turn_cannot_proceed_on_an_early_verdict(tmp_path: Path) -> None:
    vp = tmp_path / "verdict.json"
    vp.write_text(json.dumps({"tag": "PROCEED", "summary": "wrote early"}))
    v = parse_exec_verdict(node_id="A", verdict_path=vp, fallback_text="", provider_rc=-1)
    assert v.tag == ExecTag.ERROR
    v_kill = parse_exec_verdict(node_id="A", verdict_path=vp.with_name("none.json"), fallback_text="BEACON_TAG=KILL", provider_rc=0)
    assert v_kill.tag == ExecTag.KILL


# ---------------------------------------------------------------- beacons (M5) and planner (M6, plan reuse)


def test_flip_keeps_beacon_files_consistent_and_invalidation_sticky(tmp_path: Path) -> None:
    m = _manifest(tmp_path)
    m["lanes"] = [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}]
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "run A"},
        {"id": "B", "lane": "L1", "prompt_text": "run B", "soft_deps": ["A"], "review_enabled": False},
    ]
    store = BeaconStore(tmp_path / "run", spec=load_dag_spec(m, base_dir=tmp_path))
    store.initialize(store._spec)  # type: ignore[arg-type]
    store.write_exec("A", ExecTag.PROCEED, "a", {"lane": "L0"})
    store.write_exec("B", ExecTag.RUNNING, "b running", {"lane": "L1"})
    prev = store.read_json("A")
    store.write_exec("A", ExecTag.KILL, "flipped", prev)
    assert store.read_exec_tag("A") == ExecTag.KILL and store.read_json("A")["tag"] == "KILL"
    assert store.flag_downstream_invalidation("A", ExecTag.PROCEED, ExecTag.KILL) == ["B"]
    store.write_exec("B", ExecTag.PROCEED, "b done", {"lane": "L1"})  # B's own final write
    assert store.read_json("B")["upstream_invalidated_by"][0]["upstream"] == "A"


def test_non_blocking_plan_after_does_not_deadlock(tmp_path: Path) -> None:
    m = _manifest(tmp_path)
    m["models"]["planner"] = {"provider": "mock"}
    m["lanes"] = [{"id": "L0", "nodes": ["N1", "N2"]}, {"id": "L1", "nodes": ["X"]}]
    m["nodes"] = [
        {"id": "N1", "lane": "L0", "prompt_text": "n1", "plan_after": ["X"], "wait_plan_before_exec": False, "review_enabled": False},
        {"id": "N2", "lane": "L0", "prompt_text": "n2", "review_enabled": False, "plan_enabled": True},
        {"id": "X", "lane": "L1", "prompt_text": "x", "hard_deps": ["N2"], "review_enabled": False, "plan_enabled": False},
    ]
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(), poll_interval_s=0.02)
    summary = _run(runner, deadline_s=10)
    assert summary.exec_counts == {"PROCEED": 3}
    assert runner.store.read_plan_tag("N1") == PlanTag.SKIPPED


def test_resume_reuses_a_finished_mini_plan(tmp_path: Path) -> None:
    m = _manifest(tmp_path)
    m["models"]["planner"] = {"provider": "mock"}
    m["nodes"][0]["review_enabled"] = False
    spec = load_dag_spec(m, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.write_plan("A", PlanTag.READY, "plan ready", {"lane": "L0"})
    script = Script()
    runner = DagRunner(spec, backend=MockProviderBackend(script), poll_interval_s=0.02)
    _run(runner, resume=True)
    assert script.roles() == ["exec"]


# ---------------------------------------------------------------- session reuse and async reviews


def test_executor_fixes_its_own_work_and_shares_its_session_serially(tmp_path: Path) -> None:
    active: dict[str, int] = {}
    overlap: list[str] = []
    lock = threading.Lock()
    inner = Script()

    def handler(req: ProviderRequest) -> ProviderResult:
        key = "exec-session" if req.role in {"exec", "fix"} else req.role
        with lock:
            active[key] = active.get(key, 0) + 1
            if active[key] > 1:
                overlap.append(key)
        time.sleep(0.05)
        try:
            return inner(req)
        finally:
            with lock:
                active[key] -= 1

    m = _manifest(tmp_path, concurrency={"max_fix_rounds": 1, "recheck_after_fix": False})
    del m["models"]["fixer"]
    m["lanes"][0]["nodes"] = ["A", "B"]
    m["nodes"].append({"id": "B", "lane": "L0", "prompt_text": "run B", "review_enabled": False})
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(handler), poll_interval_s=0.02)
    _run(runner)
    fix_call = next(c for c in inner.calls if c[1] == "fix")
    assert fix_call[2] == "s-L0-exec"  # resumed the executor's session
    assert "Fix Your Own Work" in fix_call[3]
    assert overlap == []  # the fix and B's exec never drove the shared session at the same time


def test_fix_with_fixer_uses_an_independent_session(tmp_path: Path) -> None:
    script = Script()
    m = _manifest(tmp_path, fix_with="fixer", concurrency={"max_fix_rounds": 1, "recheck_after_fix": False})
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    _run(runner)
    fix_call = next(c for c in script.calls if c[1] == "fix")
    assert fix_call[2] is None and "Hindsight-Safe Fixer" in fix_call[3]


def test_async_reviews_never_block_downstream(tmp_path: Path) -> None:
    review_started = threading.Event()
    release = threading.Event()
    order: list[str] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        order.append(f"{req.node_id}:{req.role}")
        if req.node_id == "A" and req.role == "review":
            review_started.set()
            release.wait(5)
        return MockProviderBackend().invoke(req, None)  # type: ignore[arg-type]

    m = _manifest(tmp_path, concurrency={"review_gating": "none"})
    m["lanes"] = [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}]
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a"},
        {"id": "B", "lane": "L1", "prompt_text": "b", "hard_deps": ["A"], "wait_review_of": ["A"], "review_enabled": False},
    ]
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(handler), poll_interval_s=0.02)
    box: dict[str, object] = {}
    t = threading.Thread(target=lambda: box.setdefault("s", runner.run(install_signals=False)), daemon=True)
    t.start()
    assert review_started.wait(5)
    deadline = time.monotonic() + 5
    while runner.store.read_exec_tag("B") != ExecTag.PROCEED and time.monotonic() < deadline:
        time.sleep(0.02)
    assert runner.store.read_exec_tag("B") == ExecTag.PROCEED  # ran while A's review was still in flight
    release.set()
    t.join(10)
    assert not t.is_alive()


@pytest.mark.parametrize("gating", ["declared"])
def test_declared_review_gating_still_blocks(tmp_path: Path, gating: str) -> None:
    order: list[str] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        order.append(f"{req.node_id}:{req.role}")
        return MockProviderBackend().invoke(req, None)  # type: ignore[arg-type]

    m = _manifest(tmp_path, concurrency={"review_gating": gating})
    m["lanes"] = [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}]
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a"},
        {"id": "B", "lane": "L1", "prompt_text": "b", "hard_deps": ["A"], "wait_review_of": ["A"], "review_enabled": False},
    ]
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(handler), poll_interval_s=0.02)
    _run(runner)
    assert order.index("A:review") < order.index("B:exec")


# ---------------------------------------------------------------- round-2 regressions


def test_stop_mid_exec_with_review_enabled_still_reviews_after_resume(tmp_path: Path) -> None:
    holder: dict[str, DagRunner] = {}

    def stop(req: ProviderRequest) -> ProviderResult:
        holder["r"].store.request_stop("operator stop")
        return ProviderResult(rc=-2, elapsed_s=0.01, session_id="s-L0-exec", paused=True)

    spec = load_dag_spec(_manifest(tmp_path), base_dir=tmp_path)
    first = DagRunner(spec, backend=MockProviderBackend(Script(hooks={("exec", 1): stop})), poll_interval_s=0.02)
    holder["r"] = first
    _run(first)
    assert first.store.read_review_tag("A") not in {ReviewTag.SKIPPED}
    first.store.clear_stop()
    script2 = Script()
    second = DagRunner(spec, backend=MockProviderBackend(script2), poll_interval_s=0.02)
    _run(second, resume=True)
    assert script2.roles()[:2] == ["exec", "review"]


def test_unresolved_needs_fix_fails_closed_and_blocks_gated_child(tmp_path: Path) -> None:
    m = _manifest(tmp_path, concurrency={"max_fix_rounds": 1, "recheck_after_fix": True})
    m["lanes"] = [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}]
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a"},
        {"id": "B", "lane": "L1", "prompt_text": "b", "hard_deps": ["A"], "wait_review_of": ["A"], "review_enabled": False},
    ]
    script = Script(rechecks=("NEEDS_FIX",))
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    summary = _run(runner)
    assert runner.store.read_exec_tag("A") == ExecTag.ERROR
    assert "REVIEW UNRESOLVED" in runner.store.read_json("A")["summary"]
    assert runner.store.read_exec_tag("B") == ExecTag.SKIPPED_UPSTREAM_KILL
    assert summary.ok is False


def test_fix_that_repairs_upstream_revives_skipped_dependents_in_the_same_run(tmp_path: Path) -> None:
    m = _manifest(tmp_path, concurrency={"max_fix_rounds": 1, "recheck_after_fix": False})
    m["lanes"] = [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}, {"id": "L2", "nodes": ["C"]}]
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a"},
        {"id": "B", "lane": "L1", "prompt_text": "b", "hard_deps": ["A"], "review_enabled": False},
        {"id": "C", "lane": "L2", "prompt_text": "c", "hard_deps": ["B"], "review_enabled": False},
    ]

    def exec_error(req: ProviderRequest) -> ProviderResult:
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "ERROR", "summary": "harness bug"}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="x")

    def fix_to_proceed(req: ProviderRequest) -> ProviderResult:
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "PROCEED", "hard_invariants_ok": True, "negative_controls_passed": True, "summary": "repaired"}))
        atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "fixed"}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="FIXED")

    script = Script(hooks={("exec", 1): lambda r: exec_error(r) if r.node_id == "A" else None, ("fix", 1): fix_to_proceed})
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    summary = _run(runner)
    assert runner.store.read_exec_tag("A") == ExecTag.PROCEED
    assert runner.store.read_exec_tag("B") == ExecTag.PROCEED  # revived after the repair
    assert runner.store.read_exec_tag("C") == ExecTag.PROCEED  # and transitively
    assert summary.ok is True


def test_pause_before_any_session_reuses_the_full_prompt(tmp_path: Path) -> None:
    holder: dict[str, DagRunner] = {}

    def killed_before_session(req: ProviderRequest) -> ProviderResult:
        store = holder["r"].store
        store.request_pause(lane_id="L0", immediate=True)
        threading.Timer(0.3, lambda: store.clear_pause(lane_id="L0")).start()
        return ProviderResult(rc=-2, elapsed_s=0.01, session_id=None, paused=True)

    m = _manifest(tmp_path)
    m["nodes"][0]["review_enabled"] = False
    script = Script(hooks={("exec", 1): killed_before_session})
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    holder["r"] = runner
    _run(runner)
    execs = [c for c in script.calls if c[1] == "exec"]
    assert len(execs) == 2
    assert "Resuming After Operator Pause" not in execs[1][3]  # nothing to continue: full task prompt again


def test_crash_in_fix_closes_the_fix_and_fails_closed(tmp_path: Path) -> None:
    def boom(req: ProviderRequest) -> ProviderResult:
        raise RuntimeError("provider exploded")

    m = _manifest(tmp_path, concurrency={"max_fix_rounds": 1, "recheck_after_fix": False})
    script = Script(hooks={("fix", 1): boom})
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    _run(runner)
    assert runner.store.read_review_tag("A") == ReviewTag.NEEDS_FIX  # review verdict preserved
    assert runner.store.read_fix_tag("A") == FixTag.FAILED
    assert runner.store.read_exec_tag("A") == ExecTag.ERROR


def test_git_baseline_survives_resume(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "tracked.py").write_text("x = 1\n")
    _git(repo, "add", "tracked.py")
    _git(repo, "-c", "user.email=a@b", "-c", "user.name=t", "commit", "-qm", "init")
    m = _manifest(tmp_path)
    m["repo_dir"] = str(repo)
    m["audit"] = {"forbid_repo_edits": True}
    m["nodes"][0]["review_enabled"] = False
    holder: dict[str, DagRunner] = {}

    def edit_then_detach(req: ProviderRequest) -> ProviderResult:
        (repo / "tracked.py").write_text("x = 2  # forbidden edit\n")
        holder["r"].store.request_pause(immediate=True, detach=True)
        return ProviderResult(rc=-2, elapsed_s=0.01, session_id="s-L0-exec", paused=True)

    spec = load_dag_spec(m, base_dir=tmp_path)
    first = DagRunner(spec, backend=MockProviderBackend(Script(hooks={("exec", 1): edit_then_detach})), poll_interval_s=0.02)
    holder["r"] = first
    _run(first)
    first.store.clear_pause()
    second = DagRunner(spec, backend=MockProviderBackend(Script()), poll_interval_s=0.02)
    _run(second, resume=True)
    assert second.store.read_exec_tag("A") == ExecTag.ERROR
    assert "tracked.py" in "\n".join(json.loads((spec.run_dir / "A" / "pre_audit.json").read_text())["unexpected_git_changes"])


def test_cli_resume_waits_for_a_winding_down_runner(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from fast_agent.cli import main as cli_main

    manifest = tmp_path / "dag.json"
    m = _manifest(tmp_path)
    m["nodes"][0]["review_enabled"] = False
    manifest.write_text(json.dumps(m), encoding="utf-8")
    assert cli_main(["run", str(manifest), "--dry-run"]) == 0
    store = BeaconStore(tmp_path / "run")
    lock = store.acquire_runner_lock()
    store.request_pause(immediate=True, detach=True)
    try:
        assert cli_main(["resume", str(tmp_path / "run"), "--mock", "--quiet", "--wait-s", "0.5"]) == 1
        assert store.is_detach_pause()  # not cleared under a live, exiting runner
    finally:
        store.release_runner_lock(lock)
    capsys.readouterr()
    assert cli_main(["resume", str(tmp_path / "run"), "--mock", "--quiet", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["exec_counts"] == {"PROCEED": 1}


def test_dependent_queued_on_old_verdict_rechecks_deps_before_starting(tmp_path: Path) -> None:
    holder: dict[str, DagRunner] = {}
    m = _manifest(tmp_path, concurrency={"max_fix_rounds": 1, "recheck_after_fix": False, "review_gating": "none"})
    m["lanes"] = [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}]
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a"},
        {"id": "B", "lane": "L1", "prompt_text": "b", "hard_deps": ["A"], "review_enabled": False},
    ]

    def a_exec_then_hold_b(req: ProviderRequest) -> ProviderResult | None:
        if req.node_id == "A":
            holder["r"].store.request_pause(lane_id="L1")  # B will commit to RUN on A=PROCEED, then hold
        return None

    def fix_flips_to_kill(req: ProviderRequest) -> ProviderResult:
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "KILL", "summary": "really dead"}))
        atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "fixed"}))
        store = holder["r"].store
        threading.Timer(0.3, lambda: store.clear_pause(lane_id="L1")).start()
        return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")

    script = Script(hooks={("exec", 1): a_exec_then_hold_b, ("fix", 1): fix_flips_to_kill})
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    holder["r"] = runner
    _run(runner)
    assert runner.store.read_exec_tag("A") == ExecTag.KILL
    assert runner.store.read_exec_tag("B") == ExecTag.SKIPPED_UPSTREAM_KILL
    assert [c[0] for c in script.calls if c[1] == "exec"] == ["A"]  # B never ran on the stale PROCEED


# ---------------------------------------------------------------- round-3 regressions


def test_transient_detection_ignores_bare_digits_and_never_retries_commands() -> None:
    from fast_agent.providers import is_transient_error

    usage = ProviderResult(rc=1, elapsed_s=1, stdout_tail='{"input_tokens":15042,"rows":15030}', stderr_tail="boom")
    assert is_transient_error(usage) is False
    limited = ProviderResult(rc=1, elapsed_s=1, stderr_tail="HTTP 429 Too Many Requests")
    assert is_transient_error(limited) is True
    assert is_transient_error(ProviderResult(rc=1, elapsed_s=1, stderr_tail="Error: rate limit exceeded")) is True


def test_failed_review_is_retried_once_then_fails_closed(tmp_path: Path) -> None:
    def garbled(req: ProviderRequest) -> ProviderResult:
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-review", final_text="I found a critical bug, sorry no JSON")

    m = _manifest(tmp_path)
    m["lanes"] = [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}]
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a"},
        {"id": "B", "lane": "L1", "prompt_text": "b", "hard_deps": ["A"], "wait_review_of": ["A"], "review_enabled": False},
    ]
    script = Script(hooks={("review", 1): garbled, ("review", 2): garbled})
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    summary = _run(runner)
    assert script.roles().count("review") == 2
    assert runner.store.read_review_tag("A") == ReviewTag.ERROR
    assert runner.store.read_exec_tag("A") == ExecTag.ERROR
    assert runner.store.read_exec_tag("B") == ExecTag.SKIPPED_UPSTREAM_KILL
    assert summary.ok is False


def test_stale_session_falls_back_cold_without_using_a_retry(tmp_path: Path) -> None:
    m = _manifest(tmp_path)
    m["models"]["executor"] = {"provider": "mock", "max_retries": 0}
    m["nodes"][0]["review_enabled"] = False
    spec = load_dag_spec(m, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.set_lane_session("L0", "exec", "expired-session")

    def stale(req: ProviderRequest) -> ProviderResult | None:
        if req.resume_session == "expired-session":
            return ProviderResult(rc=1, elapsed_s=0.01, session_id=None, stderr_tail="no such thread")
        return None

    script = Script(hooks={("exec", 1): stale})
    runner = DagRunner(spec, backend=MockProviderBackend(script), poll_interval_s=0.02)
    _run(runner, resume=True)
    assert runner.store.read_exec_tag("A") == ExecTag.PROCEED
    assert [c[2] for c in script.calls if c[1] == "exec"] == ["expired-session", None]
    assert runner.store.get_lane_session("L0", "exec") == "s-L0-exec"


def test_override_on_a_started_node_never_hangs_its_gated_children(tmp_path: Path) -> None:
    holder: dict[str, DagRunner] = {}

    def override_mid_exec(req: ProviderRequest) -> ProviderResult | None:
        if req.node_id == "M":
            holder["r"].store.set_override("M", ExecTag.STOPPED, reason="operator")
        return None

    m = _manifest(tmp_path)
    m["lanes"] = [{"id": "L0", "nodes": ["M"]}, {"id": "L1", "nodes": ["N"]}]
    m["nodes"] = [
        {"id": "M", "lane": "L0", "prompt_text": "m"},
        {"id": "N", "lane": "L1", "prompt_text": "n", "hard_deps": ["M"], "wait_review_of": ["M"], "review_enabled": False},
    ]
    script = Script(hooks={("exec", 1): override_mid_exec})
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    holder["r"] = runner
    _run(runner, deadline_s=10)
    assert runner.store.read_review_tag("M") == ReviewTag.SKIPPED
    assert runner.store.read_exec_tag("N") == ExecTag.SKIPPED_UPSTREAM_KILL


def test_revived_node_in_the_same_lane_is_reviewed(tmp_path: Path) -> None:
    m = _manifest(tmp_path, concurrency={"max_fix_rounds": 1, "recheck_after_fix": False})
    m["lanes"] = [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B", "C"]}]
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a"},
        {"id": "B", "lane": "L1", "prompt_text": "b", "hard_deps": ["A"]},
        {"id": "C", "lane": "L1", "prompt_text": "c", "hard_deps": ["B"]},
    ]

    def a_error(req: ProviderRequest) -> ProviderResult | None:
        if req.node_id != "A":
            return None
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "ERROR", "summary": "bug"}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="x")

    def a_fix(req: ProviderRequest) -> ProviderResult:
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "PROCEED", "hard_invariants_ok": True, "negative_controls_passed": True, "summary": "ok"}))
        atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "fixed"}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="FIXED")

    def pass_review(req: ProviderRequest) -> ProviderResult | None:
        if req.node_id == "A":
            return None
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-rev", final_text=_review_json("PASS", req.node_id))

    hooks = {("exec", 1): a_error, ("fix", 1): a_fix}
    hooks.update({("review", i): pass_review for i in range(2, 6)})
    script = Script(hooks=hooks)
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    _run(runner)
    reviewed = {c[0] for c in script.calls if c[1] == "review"}
    assert {"A", "B", "C"} <= reviewed
    assert runner.store.read_exec_tag("C") == ExecTag.PROCEED
    assert runner.store.read_review_tag("C") == ReviewTag.PASS


# ---------------------------------------------------------------- round-4 regressions


def test_missing_required_artifact_fails_closed_even_when_reply_claims_proceed(tmp_path: Path) -> None:
    m = _manifest(tmp_path, audit={"forbid_repo_edits": False, "required_artifacts": ["verdict.json", "receipt.json"]})
    m["nodes"] = [{"id": "A", "lane": "L0", "prompt_text": "a", "review_enabled": False}]

    def only_fenced_json(req: ProviderRequest) -> ProviderResult:
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-L0-exec",
            final_text='```json\n{"node_id":"A","tag":"PROCEED","summary":"claimed ok"}\n```',
        )

    runner = DagRunner(
        load_dag_spec(m, base_dir=tmp_path),
        backend=MockProviderBackend(Script(hooks={("exec", 1): only_fenced_json})),
        poll_interval_s=0.02,
    )
    summary = _run(runner)
    assert runner.store.read_exec_tag("A") == ExecTag.ERROR
    assert "missing_artifacts" in runner.store.read_json("A")["summary"]
    assert summary.ok is False


def test_stale_mini_plan_files_do_not_decide_fresh_plan_attempt_or_leak_into_exec(tmp_path: Path) -> None:
    m = _manifest(tmp_path, concurrency={"abort_on_plan_abort": True})
    m["models"]["planner"] = {"provider": "claude", "model": "fable", "max_retries": 0}
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a", "plan_enabled": True, "wait_plan_before_exec": True, "review_enabled": False}
    ]
    spec = load_dag_spec(m, base_dir=tmp_path)

    def plan_abort(req: ProviderRequest) -> ProviderResult:
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-L0-plan",
            final_text='```json\n{"node_id":"A","verdict":"ABORT","abort_reason":"old premise","summary":"old"}\n```',
        )

    r1 = DagRunner(spec, backend=MockProviderBackend(Script(hooks={("plan", 1): plan_abort})), poll_interval_s=0.02)
    _run(r1)
    assert r1.store.read_plan_tag("A") == PlanTag.ABORT
    assert r1.store.read_exec_tag("A") == ExecTag.KILL

    seen_exec_prompts: list[str] = []

    def plan_crash(req: ProviderRequest) -> ProviderResult:
        return ProviderResult(rc=1, elapsed_s=0.01, session_id=None, final_text="crashed")

    def exec_capture(req: ProviderRequest) -> ProviderResult:
        seen_exec_prompts.append(req.prompt_text)
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "PROCEED", "hard_invariants_ok": True, "negative_controls_passed": True, "summary": "ran"}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")

    r2 = DagRunner(
        spec,
        backend=MockProviderBackend(Script(hooks={("plan", 1): plan_crash, ("exec", 1): exec_capture})),
        poll_interval_s=0.02,
    )
    _run(r2, resume=False)
    assert r2.store.read_plan_tag("A") == PlanTag.ERROR
    assert r2.store.read_exec_tag("A") == ExecTag.PROCEED
    assert seen_exec_prompts and "Pre-Computed `/deep-plan` Mini-Plan" not in seen_exec_prompts[0]


def test_plan_aborted_node_skips_review_and_fix(tmp_path: Path) -> None:
    m = _manifest(tmp_path, concurrency={"abort_on_plan_abort": True})
    m["models"]["planner"] = {"provider": "claude", "model": "fable", "max_retries": 0}
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a", "plan_enabled": True, "wait_plan_before_exec": True, "review_enabled": True}
    ]
    script = Script(
        hooks={
            ("plan", 1): lambda r: ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-L0-plan",
                final_text='```json\n{"node_id":"A","verdict":"ABORT","abort_reason":"dead branch","summary":"abort"}\n```',
            )
        }
    )
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    _run(runner)
    assert runner.store.read_exec_tag("A") == ExecTag.KILL
    assert runner.store.read_review_tag("A") == ReviewTag.SKIPPED
    assert runner.store.read_fix_tag("A") == FixTag.SKIPPED
    assert script.roles() == ["plan"]


def test_paused_mid_turn_dependent_is_flagged_when_upstream_fix_flips_verdict(tmp_path: Path) -> None:
    m = _manifest(tmp_path)
    m["lanes"] = [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}]
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a"},
        {"id": "B", "lane": "L1", "prompt_text": "b", "hard_deps": ["A"], "review_enabled": False},
    ]
    spec = load_dag_spec(m, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec, resume=False)
    store.write_exec("A", ExecTag.PROCEED, "ok", {"lane": "L0"})
    store.write_exec("B", ExecTag.PAUSED, "Paused mid-turn", {"lane": "L1", "started_at": "2026-01-01T00:00:00Z", "paused_mid_turn": True})
    flagged = store.flag_downstream_invalidation("A", ExecTag.PROCEED, ExecTag.KILL)
    assert flagged == ["B"]
    assert store.read_json("B").get("upstream_invalidated_by")


def test_invalidated_hard_dep_child_marks_summary_not_ok(tmp_path: Path) -> None:
    m = _manifest(tmp_path, concurrency={"max_fix_rounds": 1, "recheck_after_fix": False})
    m["lanes"] = [{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}]
    m["nodes"] = [
        {"id": "A", "lane": "L0", "prompt_text": "a"},
        {"id": "B", "lane": "L1", "prompt_text": "b", "hard_deps": ["A"], "review_enabled": False},
    ]
    b_done = threading.Event()

    def b_exec(req: ProviderRequest) -> ProviderResult | None:
        if req.node_id != "B":
            return None
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "B", "tag": "PROCEED", "hard_invariants_ok": True, "negative_controls_passed": True, "summary": "used A v1"}))
        b_done.set()
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L1-exec", final_text="ok")

    def a_review(req: ProviderRequest) -> ProviderResult:
        b_done.wait(5)
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-rev", final_text=_review_json("NEEDS_FIX", req.node_id))

    def a_fix_kill(req: ProviderRequest) -> ProviderResult:
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "KILL", "summary": "actually kill"}))
        atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "flipped"}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="FIXED")

    script = Script(hooks={("exec", 2): b_exec, ("review", 1): a_review, ("fix", 1): a_fix_kill})
    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(script), poll_interval_s=0.02)
    summary = _run(runner)
    assert runner.store.read_exec_tag("A") == ExecTag.KILL
    assert runner.store.read_exec_tag("B") == ExecTag.PROCEED
    assert summary.invalidated_nodes == ("B",)
    assert summary.ok is False
