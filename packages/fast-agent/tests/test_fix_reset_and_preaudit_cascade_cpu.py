"""Pure-CPU tests for fs-y38u + [U3]:
  - Part A: Hybrid clean-slate fix reset cadence (`fix_reset_every`, `fix_reset_scope`, `det_fix_reset_every`)
  - Part B: Deterministic `pre_audit` short-circuit (`short_circuit_failed_pre_audit`) before blind LLM review
  - [U3]: Separate `semantic_fix_round` vs `det_fix_round` counters persisted across `--resume` & `WAITING_HW`
  - P0 soundness across all 5 `recheck_after_fix` sites + `--resume` `input_digest` backward compatibility
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
from typing import Any

import pytest

from fast_agent.beacons import BeaconStore, atomic_write_text
from fast_agent.evidence import input_digest
from fast_agent.hw import record_hw_wait_jobs
from fast_agent.models import (
    ConcurrencyConfig,
    DagValidationError,
    Deliverability,
    ExecTag,
    FixTag,
    NodeFixState,
    ReviewTag,
    load_dag_spec,
    validate_fix_reset_every,
)
from fast_agent.prompts import build_fixer_prompt
from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult
from fast_agent.runner import DagRunner, ReviewStep, next_review_step, resolve_fix_session_plan

# Cryptographically pinned pre-change canonical input_digest (shared with test_defense_audit_runner_cpu.py).
_PRE_CHANGE_CANONICAL_DIGEST = "ada4d3abcb5ecb25de685c357a9862828e16c3b3904739f0061513f9263966f8"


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


def _base_manifest(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    m: dict[str, Any] = {
        "name": "fs-y38u-test",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "mock", "model": "mock-exec", "warm_resume": True, "max_retries": 0, "skills": [], "lens_skills": []},
            "reviewer": {"provider": "mock", "model": "mock-rev", "warm_resume": True, "max_retries": 0, "skills": [], "lens_skills": []},
            "fixer": {"provider": "mock", "model": "mock-fix", "warm_resume": True, "max_retries": 0, "skills": [], "lens_skills": []},
        },
        "concurrency": {"max_fix_rounds": 4, "recheck_after_fix": True},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "hw_park": {"enabled": True, "poll_s": 0.02, "auto_park_after_s": 0.2, "max_wait_s": 10.0},
        "lanes": [{"id": "L0", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "Solve node A carefully"}],
    }
    m.update(extra)
    return m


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
            }
        ),
    )


def _review_json(verdict: str, nid: str, *, summary: str = "checked") -> str:
    payload: dict[str, Any] = {
        "node_id": nid,
        "verdict": verdict,
        "summary": summary,
        "p0_blockers": ["concrete semantic bug"] if verdict == "NEEDS_FIX" else [],
        "critical_errors": [],
        "inspection_anchors": ["verdict.json"] if verdict != "NEEDS_FIX" else [],
    }
    return f"```json\n{json.dumps(payload)}\n```"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


def _write_ticket(repo_dir: Path, tid: str, *, status: str = "open") -> Path:
    tdir = repo_dir / ".tickets"
    tdir.mkdir(parents=True, exist_ok=True)
    p = tdir / f"{tid}.md"
    p.write_text(
        f"---\nid: {tid}\nstatus: {status}\ndeps: []\nlinks: []\ncreated: 2026-12-17T00:00:00Z\n"
        f"type: task\npriority: 2\ntags: [fast-agent]\n---\n# Ticket {tid}\n\n## Acceptance Criteria\n- pass\n",
        encoding="utf-8",
    )
    return p


# ------------------------------------------------------------------ 1. Stdlib & Bare Import Speed


def test_bare_import_pure_stdlib_under_10ms() -> None:
    """Bare `import fast_agent` stays < 10 ms and zero non-stdlib modules load even across full imports."""
    bare_ms: list[float] = []
    banned_hits: list[str] = []
    for _ in range(5):
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import json, sys, time; "
                    "t0 = time.perf_counter(); import fast_agent; t1 = time.perf_counter(); "
                    "import fast_agent.models, fast_agent.evidence, fast_agent.prompts, "
                    "fast_agent.beacons, fast_agent.runner; "
                    "banned = [m for m in ('mlx', 'numpy', 'scipy', 'torch', 'fast_shared') if m in sys.modules]; "
                    "print(json.dumps({'bare_ms': (t1 - t0) * 1e3, 'banned': banned}))"
                ),
            ],
            text=True,
        )
        row = json.loads(out.strip())
        bare_ms.append(float(row["bare_ms"]))
        banned_hits.extend(row["banned"])
    assert not banned_hits, f"Forbidden modules imported: {banned_hits}"
    assert statistics.median(bare_ms) < 10.0, f"Bare import too slow: {bare_ms}"


# ------------------------------------------------------------------ 2. Validation, State, & Resume Digest Parity


def test_config_validation_node_fix_state_and_resume_digest_parity(tmp_path: Path) -> None:
    """Verify strict validation, backward-compatible NodeFixState, and byte-exact pre-change input_digest parity."""
    for bad in (-1, -5, True, False, "2", 1.5):
        with pytest.raises(DagValidationError):
            validate_fix_reset_every(bad)
    for good, expected in ((None, 0), (0, 0), (1, 1), (2, 2), (5, 5)):
        assert validate_fix_reset_every(good) == expected

    with pytest.raises(DagValidationError):
        ConcurrencyConfig(fix_reset_scope="fix_only")
    with pytest.raises(DagValidationError):
        ConcurrencyConfig(fix_reset_scope="invalid")
    with pytest.raises(DagValidationError):
        ConcurrencyConfig(short_circuit_failed_pre_audit="yes")  # type: ignore[arg-type]
    with pytest.raises(DagValidationError):
        ConcurrencyConfig(det_fix_reset_every=-1)

    # Backward-compatible NodeFixState deserialization on empty / legacy dicts.
    assert NodeFixState.from_dict(None) == NodeFixState(0, 0, 0, False)
    assert NodeFixState.from_dict({"lane": "L0", "round": 1}) == NodeFixState(0, 0, 0, False)
    assert NodeFixState.from_dict({"semantic_fix_round": True, "det_fix_round": -2}) == NodeFixState(0, 0, 0, False)
    st = NodeFixState.from_dict(
        {"semantic_fix_round": 2, "det_fix_round": 1, "reset_cycle": 1, "pre_audit_short_circuit": True}
    )
    assert st == NodeFixState(2, 1, 1, True)
    assert st.to_dict() == {
        "semantic_fix_round": 2,
        "det_fix_round": 1,
        "reset_cycle": 1,
        "review_short_circuited": True,
    }

    # Exact cryptographically pinned pre-change input_digest parity!
    base = Path("/nonexistent_pre_promote_base")
    legacy_manifest: dict[str, Any] = {
        "name": "pre-promote-compat-dag",
        "repo_dir": "/nonexistent_pre_promote_base/repo",
        "run_dir": "/nonexistent_pre_promote_base/run",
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
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1"}],
    }
    explicit_defaults: dict[str, Any] = {
        **legacy_manifest,
        "concurrency": {
            "fix_reset_every": 0,
            "fix_reset_scope": "semantic_only",
            "det_fix_reset_every": 3,
            "short_circuit_failed_pre_audit": False,
        },
    }
    explicit_null_default: dict[str, Any] = {
        **legacy_manifest,
        "concurrency": {
            "fix_reset_every": None,
            "fix_reset_scope": "semantic_only",
            "det_fix_reset_every": 3,
            "short_circuit_failed_pre_audit": False,
        },
    }
    spec_legacy = load_dag_spec(legacy_manifest, base_dir=base, check_files=False)
    spec_explicit = load_dag_spec(explicit_defaults, base_dir=base, check_files=False)
    spec_null = load_dag_spec(explicit_null_default, base_dir=base, check_files=False)
    assert input_digest(spec_legacy) == _PRE_CHANGE_CANONICAL_DIGEST
    assert input_digest(spec_explicit) == _PRE_CHANGE_CANONICAL_DIGEST
    assert input_digest(spec_null) == _PRE_CHANGE_CANONICAL_DIGEST

    # Non-default values MUST change the digest.
    for conc_override in (
        {"fix_reset_every": 2},
        {"fix_reset_scope": "all"},
        {"det_fix_reset_every": 0},
        {"det_fix_reset_every": 4},
        {"short_circuit_failed_pre_audit": True},
    ):
        spec_mod = load_dag_spec({**legacy_manifest, "concurrency": conc_override}, base_dir=base, check_files=False)
        assert input_digest(spec_mod) != _PRE_CHANGE_CANONICAL_DIGEST

    # Alias support: audit.short_circuit_failed_pre_audit maps cleanly; conflict raises DagValidationError.
    spec_alias = load_dag_spec(
        {**legacy_manifest, "audit": {"short_circuit_failed_pre_audit": True}},
        base_dir=base,
        check_files=False,
    )
    assert spec_alias.concurrency.short_circuit_failed_pre_audit is True
    with pytest.raises(DagValidationError):
        load_dag_spec(
            {
                **legacy_manifest,
                "concurrency": {"short_circuit_failed_pre_audit": True},
                "audit": {"short_circuit_failed_pre_audit": False},
            },
            base_dir=base,
            check_files=False,
        )

    # Live --resume validation against a pre-change snapshot succeeds cleanly.
    live_m = _base_manifest(tmp_path, run_dir=str(tmp_path / "run_compat"))
    spec_live = load_dag_spec(live_m, base_dir=tmp_path)
    store = BeaconStore(spec_live.run_dir, spec=spec_live)
    store.initialize(spec_live, resume=False, mode="mock")
    spec_res = load_dag_spec(
        {
            **live_m,
            "concurrency": {
                **live_m["concurrency"],
                "fix_reset_every": 0,
                "fix_reset_scope": "semantic_only",
                "det_fix_reset_every": 3,
                "short_circuit_failed_pre_audit": False,
            },
        },
        base_dir=tmp_path,
    )
    snap = store.validate_resume(spec_res, "mock")
    assert snap["input_digest"] == input_digest(spec_live)


# ------------------------------------------------------------------ 3. Part A: Session Lifecycle & Zero Sibling Poisoning


def test_part_a_clean_slate_session_lifecycle_and_zero_sibling_poisoning(tmp_path: Path) -> None:
    """Verify K=2 (warm->cold->warm->cold), K=1 (always cold), fix_with='fixer', and zero sibling poisoning."""
    m = _base_manifest(
        tmp_path,
        concurrency={"max_fix_rounds": 4, "recheck_after_fix": True, "fix_reset_every": 2},
        lanes=[{"id": "L0", "nodes": ["A", "B"]}],
        nodes=[
            {"id": "A", "lane": "L0", "prompt_text": "Solve node A"},
            {"id": "B", "lane": "L0", "prompt_text": "Solve node B", "hard_deps": ["A"], "wait_review_of": ["A"]},
        ],
    )
    spec = load_dag_spec(m, base_dir=tmp_path)
    rechecks = ["NEEDS_FIX", "NEEDS_FIX", "NEEDS_FIX", "PASS"]
    fix_records: list[dict[str, Any]] = []
    b_exec_resumes: list[str | None] = []
    cold_seq = {"n": 0}
    events: list[dict[str, Any]] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            if req.node_id == "B":
                b_exec_resumes.append(req.resume_session)
            _write_verdict(req.node_dir, req.node_id, "PROCEED", "initial")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session or "s-L0-exec", final_text="ok")
        if req.role == "review":
            v = "NEEDS_FIX" if req.node_id == "A" else "PASS"
            return ProviderResult(
                rc=0, elapsed_s=0.01, session_id=req.resume_session or "s-L0-rev", final_text=_review_json(v, req.node_id)
            )
        if req.role == "recheck":
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id=req.resume_session or "s-L0-rev",
                final_text=_review_json(rechecks.pop(0), req.node_id),
            )
        if req.role == "fix":
            if req.resume_session:
                sid = req.resume_session
            else:
                cold_seq["n"] += 1
                sid = f"s-clean-{req.node_id}-c{cold_seq['n']}"
            fix_records.append(
                {
                    "resume_session": req.resume_session,
                    "session_role_key": req.session_role_key,
                    "has_clean_slate": "Clean-Slate Hindsight-Reset Fixer" in req.prompt_text,
                    "has_self_fix": "Fix Your Own Work" in req.prompt_text,
                    "has_warm_ctx": "Warm Session Context" in req.prompt_text,
                }
            )
            _write_verdict(req.node_dir, req.node_id, "PROCEED", f"fix {len(fix_records)}")
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": req.node_id, "status": "FIXED", "summary": f"fix {len(fix_records)}"}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=sid, final_text="FIXED")
        raise AssertionError(req.role)

    runner = DagRunner(spec, backend=MockProviderBackend(handler), poll_interval_s=0.01, event_sink=events.append)
    summary = _run_with_timeout(runner)
    assert summary.ok is True
    assert len(fix_records) == 4

    # Rounds 1..4: warm(exec) -> cold(c1) -> warm(c1) -> cold(c2)
    assert [r["resume_session"] for r in fix_records] == ["s-L0-exec", None, "s-clean-A-c1", None]
    assert [r["session_role_key"] for r in fix_records] == ["exec", "fix_reset_A_c1", "fix_reset_A_c1", "fix_reset_A_c2"]
    assert [r["has_clean_slate"] for r in fix_records] == [False, True, False, True]
    assert fix_records[0]["has_self_fix"] is True
    assert fix_records[2]["has_warm_ctx"] is True

    # Sibling B still resumes unpoisoned warm executor session!
    assert b_exec_resumes == ["s-L0-exec"]
    sessions = json.loads((spec.run_dir / "lane_sessions.json").read_text(encoding="utf-8"))
    assert sessions["L0"]["exec"] == "s-L0-exec"
    assert "fix_reset_A_c1" not in sessions["L0"]
    assert sessions["L0"]["fix_reset_A_c2"] == "s-clean-A-c2"

    reset_evs = [e for e in events if e["kind"] == "FIX_CLEAN_SLATE_RESET"]
    assert len(reset_evs) == 2
    assert reset_evs[0]["round"] == 2 and reset_evs[0]["archived_session_id"] == "s-L0-exec"
    assert reset_evs[1]["round"] == 4 and reset_evs[1]["archived_session_id"] == "s-clean-A-c1"

    st = runner.store.read_fix_state("A")
    assert st == NodeFixState(semantic_fix_round=4, det_fix_round=0, reset_cycle=2, review_short_circuited=False)

    # K=1 always cold every round without touching exec
    m_k1 = _base_manifest(
        tmp_path,
        run_dir=str(tmp_path / "run_k1"),
        concurrency={"max_fix_rounds": 2, "recheck_after_fix": True, "fix_reset_every": 1},
    )
    spec_k1 = load_dag_spec(m_k1, base_dir=tmp_path)
    k1_resumes: list[str | None] = []
    k1_rck = ["NEEDS_FIX", "PASS"]

    def h_k1(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, "A")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role == "review":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-rev", final_text=_review_json("NEEDS_FIX", "A"))
        if req.role == "recheck":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-rev", final_text=_review_json(k1_rck.pop(0), "A"))
        k1_resumes.append(req.resume_session)
        _write_verdict(req.node_dir, "A")
        atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "ok"}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id=f"s-k1-{len(k1_resumes)}", final_text="FIXED")

    s_k1 = _run_with_timeout(DagRunner(spec_k1, backend=MockProviderBackend(h_k1), poll_interval_s=0.01))
    assert s_k1.ok is True and k1_resumes == [None, None]
    assert json.loads((spec_k1.run_dir / "lane_sessions.json").read_text(encoding="utf-8"))["L0"]["exec"] == "s-L0-exec"

    # Regression for prefix-collision eviction: forget_node_fix_reset_sessions("L0", "A") / ("L0", "bench")
    # MUST delete only exact `fix_reset_{node_id}_c<digits>` keys and NEVER delete sibling nodes like
    # `A_check`, `A_c1`, or `bench_cpu`!
    iso_store = BeaconStore(tmp_path / "run_prefix_iso")
    iso_store.set_lane_session("L0", "exec", "s-exec")
    iso_store.set_lane_session("L0", "fix", "s-fix")
    iso_store.set_lane_session("L0", "fix_reset_A_c1", "s-A-c1")
    iso_store.set_lane_session("L0", "fix_reset_A_c12", "s-A-c12")
    iso_store.set_lane_session("L0", "fix_reset_A_check_c1", "s-A-check-c1")
    iso_store.set_lane_session("L0", "fix_reset_A_c1_c1", "s-A-c1-c1")
    iso_store.set_lane_session("L0", "fix_reset_bench_c1", "s-bench-c1")
    iso_store.set_lane_session("L0", "fix_reset_bench_cpu_c1", "s-bench-cpu-c1")
    iso_store.forget_node_fix_reset_sessions("L0", "A")
    iso_store.forget_node_fix_reset_sessions("L0", "bench")
    assert iso_store.get_lane_session("L0", "fix_reset_A_c1") is None
    assert iso_store.get_lane_session("L0", "fix_reset_A_c12") is None
    assert iso_store.get_lane_session("L0", "fix_reset_bench_c1") is None
    assert iso_store.get_lane_session("L0", "fix_reset_A_check_c1") == "s-A-check-c1"
    assert iso_store.get_lane_session("L0", "fix_reset_A_c1_c1") == "s-A-c1-c1"
    assert iso_store.get_lane_session("L0", "fix_reset_bench_cpu_c1") == "s-bench-cpu-c1"
    assert iso_store.get_lane_session("L0", "exec") == "s-exec"
    assert iso_store.get_lane_session("L0", "fix") == "s-fix"


# ------------------------------------------------------------------ 4. [U3]: Split Semantic vs Deterministic Counters


def test_u3_split_semantic_vs_det_counters_zero_premature_resets_and_det_cap(tmp_path: Path) -> None:
    """[U3]: Alternating det/sem failures produce 0 premature semantic resets; stuck det loops trip det_fix_reset_every."""
    # (A) Alternating det -> sem -> (sem introduces syntax error!) -> det -> sem:
    # With fix_reset_every=2, fix_reset_scope="semantic_only", det_fix_reset_every=3:
    #   r1 (det=1, sem=0): WARM (s-L0-exec)
    #   r2 (det=1, sem=1): WARM (s-L0-exec) — ZERO premature reset!
    #   r3 (det=2, sem=1): WARM (s-L0-exec) — post-fix syntax recheck short-circuited (0 wasted LLM recheck!)
    #   r4 (det=2, sem=2): CLEAN-SLATE COLD RESET (fix_reset_A_c1) — 2nd semantic attempt!
    m = _base_manifest(
        tmp_path,
        run_dir=str(tmp_path / "run_alt"),
        concurrency={
            "max_fix_rounds": 4,
            "recheck_after_fix": True,
            "fix_reset_every": 2,
            "fix_reset_scope": "semantic_only",
            "det_fix_reset_every": 3,
            "short_circuit_failed_pre_audit": True,
        },
        audit={"forbid_repo_edits": False, "required_artifacts": ["verdict.json", "receipt.json"]},
    )
    spec = load_dag_spec(m, base_dir=tmp_path)
    roles_seen: list[str] = []
    fix_trace: list[tuple[str | None, str, bool]] = []
    recheck_verdicts = ["NEEDS_FIX", "NEEDS_FIX", "PASS"]
    events: list[dict[str, Any]] = []

    def h_alt(req: ProviderRequest) -> ProviderResult:
        roles_seen.append(req.role)
        if req.role == "exec":
            # Missing receipt.json -> triggers deterministic pre_audit short-circuit!
            _write_verdict(req.node_dir, "A", "PROCEED")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role == "review":
            raise AssertionError("Initial blind LLM review MUST be short-circuited on missing receipt.json!")
        if req.role == "recheck":
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id=req.resume_session or "s-L0-rev",
                final_text=_review_json(recheck_verdicts.pop(0), "A"),
            )
        if req.role == "fix":
            idx = len(fix_trace) + 1
            is_cs = "Clean-Slate Hindsight-Reset Fixer" in req.prompt_text
            fix_trace.append((req.resume_session, req.session_role_key, is_cs))
            if idx == 1:
                # r1 (det=1): add missing receipt.json -> post_audit passes -> real LLM recheck r1 runs!
                atomic_write_text(req.node_dir / "receipt.json", "{}")
                _write_verdict(req.node_dir, "A", "PROCEED")
            elif idx == 2:
                # r2 (sem=1): attempts semantic fix, accidentally introduces Python syntax error!
                atomic_write_text(req.node_dir / "helper.py", "def oops(:\n    pass\n")
                _write_verdict(req.node_dir, "A", "PROCEED")
            elif idx == 3:
                # r3 (det=2): repairs syntax error cleanly -> post_audit passes -> real LLM recheck r3 runs!
                assert "python_syntax_error" in (req.node_dir / "recheck.json").read_text(encoding="utf-8")
                atomic_write_text(req.node_dir / "helper.py", "def ok():\n    return 1\n")
                _write_verdict(req.node_dir, "A", "PROCEED")
            else:
                # r4 (sem=2): clean-slate reset fixes root semantic cause!
                atomic_write_text(req.node_dir / "helper.py", "def ok():\n    return 42\n")
                _write_verdict(req.node_dir, "A", "PROCEED")
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "A", "status": "FIXED", "summary": f"fix {idx}", "new_verdict_tag": "PROCEED"}),
            )
            return ProviderResult(
                rc=0, elapsed_s=0.01, session_id=req.resume_session or "s-clean-A-c1", final_text="FIXED"
            )
        raise AssertionError(req.role)

    runner = DagRunner(spec, backend=MockProviderBackend(h_alt), poll_interval_s=0.01, event_sink=events.append)
    summary = _run_with_timeout(runner)
    assert summary.ok is True
    # Only 3 real LLM rechecks ran (r1, r3, r4); initial review AND broken-syntax r2 recheck were short-circuited!
    assert roles_seen == ["exec", "fix", "recheck", "fix", "fix", "recheck", "fix", "recheck"]
    assert fix_trace == [
        ("s-L0-exec", "exec", False),  # r1: det=1, sem=0 -> warm
        ("s-L0-exec", "exec", False),  # r2: det=1, sem=1 -> warm (0 premature resets!)
        ("s-L0-exec", "exec", False),  # r3: det=2, sem=1 -> warm
        (None, "fix_reset_A_c1", True),  # r4: det=2, sem=2 -> CLEAN-SLATE RESET!
    ]
    reset_evs = [e for e in events if e["kind"] == "FIX_CLEAN_SLATE_RESET"]
    assert len(reset_evs) == 1
    assert reset_evs[0]["round"] == 4
    assert reset_evs[0]["fix_kind"] == "semantic"
    assert reset_evs[0]["semantic_fix_round"] == 2
    assert reset_evs[0]["det_fix_round"] == 2
    assert runner.store.read_fix_state("A") == NodeFixState(2, 2, 1, False)

    # (B) Stuck deterministic syntax loop triggers det_fix_reset_every=3 (NOT prematurely at K_sem=2)!
    m_det = _base_manifest(
        tmp_path,
        run_dir=str(tmp_path / "run_stuck_det"),
        concurrency={
            "max_fix_rounds": 4,
            "recheck_after_fix": False,
            "fix_reset_every": 2,
            "fix_reset_scope": "semantic_only",
            "det_fix_reset_every": 3,
            "short_circuit_failed_pre_audit": True,
        },
    )
    spec_det = load_dag_spec(m_det, base_dir=tmp_path)
    det_roles: list[str] = []
    det_fixes: list[tuple[str | None, str, bool]] = []

    def h_det(req: ProviderRequest) -> ProviderResult:
        det_roles.append(req.role)
        if req.role == "exec":
            atomic_write_text(req.node_dir / "run.py", "def broken(:\n    pass\n")
            _write_verdict(req.node_dir, "A", "PROCEED")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role == "review":
            raise AssertionError("Initial review MUST be short-circuited!")
        if req.role == "fix":
            idx = len(det_fixes) + 1
            det_fixes.append((req.resume_session, req.session_role_key, "Clean-Slate Hindsight-Reset Fixer" in req.prompt_text))
            if idx < 3:
                # Still broken syntax on rounds 1 & 2 -> must NOT trigger LLM recheck!
                atomic_write_text(req.node_dir / "run.py", f"def still_broken_{idx}(:\n    pass\n")
            else:
                # Round 3 (det=3 -> clean-slate reset!) fixes syntax cleanly!
                atomic_write_text(req.node_dir / "run.py", "def fixed():\n    return 0\n")
            _write_verdict(req.node_dir, "A", "PROCEED")
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "A", "status": "FIXED", "summary": f"det {idx}", "new_verdict_tag": "PROCEED"}),
            )
            return ProviderResult(
                rc=0, elapsed_s=0.01, session_id=req.resume_session or "s-clean-det-c1", final_text="FIXED"
            )
        if req.role == "recheck":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-rev", final_text=_review_json("PASS", "A"))
        raise AssertionError(req.role)

    r_det = DagRunner(spec_det, backend=MockProviderBackend(h_det), poll_interval_s=0.01)
    s_det = _run_with_timeout(r_det)
    assert s_det.ok is True
    # 0 blind LLM review calls on broken syntax; 1 mandatory real blind LLM RECHECK once syntax passes!
    assert det_roles == ["exec", "fix", "fix", "fix", "recheck"]
    assert det_fixes == [
        ("s-L0-exec", "exec", False),  # det=1: warm
        ("s-L0-exec", "exec", False),  # det=2: warm (K_sem=2 did NOT prematurely reset!)
        (None, "fix_reset_A_c1", True),  # det=3: det_fix_reset_every=3 triggered clean-slate reset!
    ]
    assert r_det.store.read_fix_state("A") == NodeFixState(0, 3, 1, False)

    # (C) Pure unit check of fix_reset_scope="all" vs det_fix_reset_every=0 (disabled)
    spec_all = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_scope_all"),
            concurrency={"fix_reset_every": 2, "fix_reset_scope": "all", "det_fix_reset_every": 0},
        ),
        base_dir=tmp_path,
    )
    lane, node = spec_all.lanes[0], spec_all.nodes[0]
    p1 = resolve_fix_session_plan(spec_all, lane, node, fix_round=1, fix_kind="det")
    p2 = resolve_fix_session_plan(
        spec_all,
        lane,
        node,
        fix_round=2,
        fix_kind="semantic",
        prev_semantic_fix_round=p1.semantic_fix_round,
        prev_det_fix_round=p1.det_fix_round,
        prev_reset_cycle=p1.reset_cycle,
    )
    assert p1.is_reset_round is False and p2.is_reset_round is True and p2.reset_cycle == 1

    spec_det_off = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_det_off"),
            concurrency={"fix_reset_every": 2, "fix_reset_scope": "semantic_only", "det_fix_reset_every": 0},
        ),
        base_dir=tmp_path,
    )
    p_d3 = resolve_fix_session_plan(
        spec_det_off,
        spec_det_off.lanes[0],
        spec_det_off.nodes[0],
        fix_round=3,
        fix_kind="det",
        prev_det_fix_round=2,
    )
    assert p_d3.is_reset_round is False and p_d3.det_fix_round == 3


# ------------------------------------------------------------------ 5. Part B: All 3 Failure Modes + Disjointness


def test_part_b_short_circuit_three_modes_and_strict_disjointness(tmp_path: Path) -> None:
    """Verify verify_cmd_rc, python_syntax_errors, missing_artifacts short-circuit, while git/rc!=0/timed_out never do."""
    for mode in ("verify_cmd_rc", "python_syntax_errors", "missing_artifacts"):
        audit_cfg: dict[str, Any] = {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]}
        node_cfg: dict[str, Any] = {"id": "A", "lane": "L0", "prompt_text": f"test {mode}"}
        if mode == "verify_cmd_rc":
            node_cfg["verify_cmd"] = [
                sys.executable,
                "-c",
                "import pathlib, sys; sys.exit(0 if (pathlib.Path(sys.argv[1]) / 'ok.flag').is_file() else 1)",
                "{{NODE_DIR}}",
            ]
        elif mode == "missing_artifacts":
            audit_cfg["required_artifacts"] = ["verdict.json", "receipt.json"]

        spec = load_dag_spec(
            _base_manifest(
                tmp_path,
                run_dir=str(tmp_path / f"run_{mode}"),
                concurrency={"max_fix_rounds": 2, "recheck_after_fix": True, "short_circuit_failed_pre_audit": True},
                audit=audit_cfg,
                nodes=[node_cfg],
            ),
            base_dir=tmp_path,
        )
        roles: list[str] = []

        def make_h(cur_mode: str):
            def _h(req: ProviderRequest) -> ProviderResult:
                roles.append(req.role)
                if req.role == "exec":
                    _write_verdict(req.node_dir, "A", "PROCEED")
                    if cur_mode == "python_syntax_errors":
                        atomic_write_text(req.node_dir / "run.py", "def broken(:\n    pass\n")
                    return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
                if req.role == "review":
                    raise AssertionError(f"Blind review MUST be skipped for {cur_mode}")
                if req.role == "fix":
                    # prompts.py:587 references review.md & review.json on fix_round == 1
                    assert str(req.node_dir / "review.md") in req.prompt_text
                    assert str(req.node_dir / "review.json") in req.prompt_text
                    rev_doc = json.loads((req.node_dir / "review.json").read_text(encoding="utf-8"))
                    assert rev_doc["pre_audit_short_circuit"] is True
                    assert rev_doc["p0_blockers"] and rev_doc["critical_errors"] == []
                    if cur_mode == "verify_cmd_rc":
                        assert any("verify_cmd failed" in x for x in rev_doc["p0_blockers"])
                        atomic_write_text(req.node_dir / "ok.flag", "ok\n")
                    elif cur_mode == "python_syntax_errors":
                        assert any("python_syntax_error" in x for x in rev_doc["p0_blockers"])
                        atomic_write_text(req.node_dir / "run.py", "def ok():\n    return 1\n")
                    else:
                        assert any("missing_artifacts" in x and "receipt.json" in x for x in rev_doc["p0_blockers"])
                        atomic_write_text(req.node_dir / "receipt.json", "{}")
                    _write_verdict(req.node_dir, "A", "PROCEED", "fixed")
                    atomic_write_text(
                        req.node_dir / "fix.json",
                        json.dumps({"node_id": "A", "status": "FIXED", "summary": "fixed", "new_verdict_tag": "PROCEED"}),
                    )
                    return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")
                if req.role == "recheck":
                    assert '"passed": true' in req.prompt_text
                    return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-rev", final_text=_review_json("PASS", "A"))
                raise AssertionError(req.role)

            return _h

        runner = DagRunner(spec, backend=MockProviderBackend(make_h(mode)), poll_interval_s=0.01)
        summary = _run_with_timeout(runner)
        assert summary.ok is True
        assert roles == ["exec", "fix", "recheck"]

    # Boundary 1: unexpected_git_changes under forbid_repo_edits=True MUST fail closed (never enter FIX)
    repo = tmp_path / "git_repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "tracked.txt").write_text("clean\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt")
    _git(repo, "-c", "user.email=test@example.com", "-c", "user.name=Test", "commit", "-qm", "init")
    spec_git = load_dag_spec(
        _base_manifest(
            repo,
            repo_dir=str(repo),
            run_dir=str(tmp_path / "run_git"),
            concurrency={"max_fix_rounds": 2, "recheck_after_fix": True, "short_circuit_failed_pre_audit": True},
            audit={"forbid_repo_edits": True, "required_artifacts": ["verdict.json", "receipt.json"]},
        ),
        base_dir=repo,
    )
    git_roles: list[str] = []

    def h_git(req: ProviderRequest) -> ProviderResult:
        git_roles.append(req.role)
        if req.role == "exec":
            (repo / "tracked.txt").write_text("dirty\n", encoding="utf-8")
            _write_verdict(req.node_dir, "A", "PROCEED")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        raise AssertionError(f"Must fail closed without invoking {req.role}")

    r_git = DagRunner(spec_git, backend=MockProviderBackend(h_git), poll_interval_s=0.01)
    s_git = _run_with_timeout(r_git)
    assert s_git.ok is False and s_git.deliverability == Deliverability.WITHHELD
    assert git_roles == ["exec"]
    assert r_git.store.read_exec_tag("A") == ExecTag.ERROR
    assert r_git.store.read_review_tag("A") == ReviewTag.ERROR
    assert r_git.store.read_fix_tag("A") == FixTag.SKIPPED

    # Boundary 2: rc != 0 and timed_out=True NEVER short-circuit (strict disjointness from fs-xaop Part B!)
    for label, res_kwargs in (
        ("rc1_provider_failed", {"rc": 1, "timed_out": False, "stderr_tail": "provider crashed"}),
        ("timed_out", {"rc": 0, "timed_out": True, "stderr_tail": "timed out"}),
    ):
        spec_err = load_dag_spec(
            _base_manifest(
                tmp_path,
                run_dir=str(tmp_path / f"run_{label}"),
                concurrency={"max_fix_rounds": 2, "recheck_after_fix": True, "short_circuit_failed_pre_audit": True},
                audit={"forbid_repo_edits": False, "required_artifacts": ["verdict.json", "receipt.json"]},
            ),
            base_dir=tmp_path,
        )
        err_roles: list[str] = []

        def make_err_h(kw: dict[str, Any]):
            def _h(req: ProviderRequest) -> ProviderResult:
                err_roles.append(req.role)
                if req.role == "exec":
                    return ProviderResult(elapsed_s=0.01, session_id=None, **kw)
                if req.role == "review":
                    return ProviderResult(
                        rc=0,
                        elapsed_s=0.01,
                        session_id="s-rev",
                        final_text=(
                            '```json\n{"node_id":"A","verdict":"PASS","summary":"exec failed honestly",'
                            '"recommended_beacon_tag":"ERROR","inspection_anchors":["pre_audit.json"]}\n```'
                        ),
                    )
                raise AssertionError(f"Must not invoke {req.role} on {label}")

            return _h

        r_err = DagRunner(spec_err, backend=MockProviderBackend(make_err_h(res_kwargs)), poll_interval_s=0.01)
        s_err = _run_with_timeout(r_err)
        assert s_err.ok is False
        assert err_roles == ["exec", "review"]
        assert not r_err.store.read_json("A.review").get("pre_audit_short_circuit")


# ------------------------------------------------------------------ 6. ALL FIVE `recheck_after_fix=False` Soundness Sites


def test_soundness_across_all_five_recheck_after_fix_sites(tmp_path: Path) -> None:
    """Exercise all 5 `recheck_after_fix=False` sites:
    1) runner.next_review_step
    2) runner._review_unresolved (gating downstream wait_review_of)
    3) runner._sync_settled_node_tickets
    4) runner._summary (ticket auto_close review_passed)
    5) beacons.render_state_md (open-findings P0/P1 tally)
    """
    # --- Site 1: Exhaustive pure reducer parity & soundness ---
    for rck_after in (False, True):
        for fresh_cfm in (False, True):
            for rck_tag in (None, ReviewTag.PAUSED, ReviewTag.NEEDS_FIX):
                step, rnd = next_review_step(
                    review_enabled=True,
                    review_tag=ReviewTag.NEEDS_FIX,
                    fix_enabled=True,
                    fix_tag=FixTag.FIXED,
                    fix_round=1,
                    recheck_tag=rck_tag,
                    recheck_round=0,
                    recheck_after_fix=rck_after,
                    max_fix_rounds=1,
                    fresh_confirm=fresh_cfm,
                    confirm_tag=None,
                    review_short_circuited=True,
                )
                assert (step, rnd) == (ReviewStep.RECHECK, 1)

    # Once real RECHECK passes, next_review_step transitions cleanly to CONFIRM or DONE.
    assert next_review_step(
        review_enabled=True,
        review_tag=ReviewTag.NEEDS_FIX,
        fix_enabled=True,
        fix_tag=FixTag.FIXED,
        fix_round=1,
        recheck_tag=ReviewTag.PASS,
        recheck_round=1,
        recheck_after_fix=False,
        max_fix_rounds=1,
        fresh_confirm=True,
        confirm_tag=None,
        review_short_circuited=True,
    ) == (ReviewStep.CONFIRM, 0)
    assert next_review_step(
        review_enabled=True,
        review_tag=ReviewTag.NEEDS_FIX,
        fix_enabled=True,
        fix_tag=FixTag.FIXED,
        fix_round=1,
        recheck_tag=ReviewTag.PASS,
        recheck_round=1,
        recheck_after_fix=False,
        max_fix_rounds=1,
        fresh_confirm=False,
        confirm_tag=None,
        review_short_circuited=True,
    ) == (ReviewStep.DONE, 0)

    # --- Direct snapshot check of Sites 1, 2, 3, 4, 5 BEFORE and AFTER real blind RECHECK ---
    repo = tmp_path / "tk_repo"
    repo.mkdir()
    tk_file = _write_ticket(repo, "fs-sc01", status="open")
    m = _base_manifest(
        repo,
        repo_dir=str(repo),
        run_dir=str(tmp_path / "run_five_sites"),
        concurrency={
            "max_fix_rounds": 1,
            "recheck_after_fix": False,
            "short_circuit_failed_pre_audit": True,
        },
        audit={"forbid_repo_edits": False, "required_artifacts": ["verdict.json", "receipt.json"]},
        tickets={"enabled": True, "sync_status": True, "sync_notes": True, "auto_close": True},
        lanes=[{"id": "L0", "nodes": ["A", "B"]}],
        nodes=[
            {"id": "A", "lane": "L0", "prompt_text": "run A", "tickets": ["fs-sc01"]},
            {"id": "B", "lane": "L0", "prompt_text": "run B", "hard_deps": ["A"], "wait_review_of": ["A"]},
        ],
    )
    spec = load_dag_spec(m, base_dir=repo)
    runner = DagRunner(spec, backend=MockProviderBackend(lambda _r: ProviderResult(rc=0)), poll_interval_s=0.01)
    runner.store.initialize(spec, resume=False, mode="mock")

    # Simulate exact state right after FIX r1 finished FIXED following short-circuited REVIEW (before RECHECK r1!).
    runner.store.write_exec(
        "A",
        ExecTag.PROCEED,
        "[FIXED] added receipt",
        {
            "lane": "L0",
            "rc": 0,
            "timed_out": False,
            "hard_invariants_ok": True,
            "negative_controls_passed": True,
            "pre_audit_passed": True,
            "revision": 1,
        },
    )
    runner.store.write_review(
        "A",
        ReviewTag.NEEDS_FIX,
        "Deterministic pre-audit failed",
        {
            "lane": "L0",
            "pre_audit_short_circuit": True,
            "review_short_circuited": True,
            "p0_blockers": ["missing_artifacts: receipt.json"],
            "critical_errors": [],
        },
    )
    runner.store.write_fix(
        "A",
        FixTag.FIXED,
        "added receipt",
        {"lane": "L0", "round": 1, "det_fix_round": 1, "semantic_fix_round": 0, "review_short_circuited": True},
    )

    # Site 1: next_review_step MUST demand RECHECK (never DONE!)
    assert runner._next_review_step(spec.node_by_id["A"]) == (ReviewStep.RECHECK, 1)
    # Site 2: _review_unresolved MUST return True -> downstream B gated!
    assert runner._review_unresolved("A") is True
    assert runner._review_settled("A") is False
    assert runner._review_gate(spec.node_by_id["B"]) == {"A": False}
    # Site 5: beacons.render_state_md MUST tally P0=1 (NOT P0=0!)
    runner.store.render_state_md(stop_status="RUNNING", deliverability="WITHHELD")
    state_before = (spec.run_dir / "STATE.md").read_text(encoding="utf-8")
    assert "Open findings: `P0=1, P1=0`" in state_before

    # Site 3 & Site 4: capture ticket_sync calls directly to prove open findings aren't waived & auto-close blocked!
    recorded_notes: list[dict[str, Any]] = []
    recorded_close: list[dict[str, Any]] = []
    orig_settled = runner.ticket_sync.on_node_settled
    orig_complete = runner.ticket_sync.on_dag_complete

    def spy_settled(**kw: Any) -> Any:
        recorded_notes.append(kw)
        return orig_settled(**kw)

    def spy_complete(**kw: Any) -> Any:
        recorded_close.append(kw)
        return orig_complete(**kw)

    runner.ticket_sync.on_node_settled = spy_settled  # type: ignore[method-assign]
    runner.ticket_sync.on_dag_complete = spy_complete  # type: ignore[method-assign]

    # Even if Site 3 runs when node settles unresolved (e.g., if review_settled were forced), verify Site 3 keeps P0s:
    orig_review_settled = runner._review_settled
    runner._review_settled = lambda _nid: True  # type: ignore[method-assign]
    runner._sync_settled_node_tickets(spec.node_by_id["A"])
    assert recorded_notes and recorded_notes[-1]["p0_blockers"] == ["missing_artifacts: receipt.json"]
    runner._review_settled = orig_review_settled  # type: ignore[method-assign]

    # Site 4: running _summary while RECHECK has NOT passed MUST report review_passed=False and NOT auto-close fs-sc01!
    runner.store.write_exec(
        "B",
        ExecTag.PROCEED,
        "ok",
        {"lane": "L0", "rc": 0, "timed_out": False, "hard_invariants_ok": True, "negative_controls_passed": True, "pre_audit_passed": True},
    )
    runner.store.write_review("B", ReviewTag.PASS, "ok", {"lane": "L0"})
    runner.store.write_fix("B", FixTag.NO_FIX_NEEDED, "ok", {"lane": "L0"})
    runner._validate_evidence = lambda: None  # type: ignore[method-assign]
    runner._check_checkout = lambda: None  # type: ignore[method-assign]
    runner._summary(0.0)
    assert recorded_close
    assert recorded_close[-1]["ticket_outcomes"]["fs-sc01"][0]["review_passed"] is False
    assert "status: open" in tk_file.read_text(encoding="utf-8")

    # NOW complete real blind LLM RECHECK with PASS -> ALL 5 sites cleanly resolve!
    runner.store.write_recheck(
        "A",
        ReviewTag.PASS,
        "blind llm verified",
        {"lane": "L0", "round": 1, "pre_audit_short_circuit": False, "review_short_circuited": False},
    )
    assert runner.store.is_review_short_circuited("A") is False
    assert runner.store.read_fix_state("A").review_short_circuited is False
    assert runner._next_review_step(spec.node_by_id["A"]) == (ReviewStep.DONE, 0)
    assert runner._review_unresolved("A") is False
    assert runner._review_settled("A") is True
    assert runner._review_gate(spec.node_by_id["B"]) == {"A": True}

    runner.store.render_state_md(stop_status="LOCAL_CONVERGENCE", deliverability="CONVERGED")
    state_after = (spec.run_dir / "STATE.md").read_text(encoding="utf-8")
    assert "Open findings: `P0=0, P1=0`" in state_after

    recorded_notes.clear()
    recorded_close.clear()
    runner._sync_settled_node_tickets(spec.node_by_id["A"])
    assert recorded_notes and recorded_notes[-1]["p0_blockers"] == []
    runner._summary(0.0)
    assert recorded_close and recorded_close[-1]["ticket_outcomes"]["fs-sc01"][0]["review_passed"] is True
    assert "status: closed" in tk_file.read_text(encoding="utf-8")

    # --- End-to-end live run with recheck_after_fix=False + fresh_confirm=True + negative controls ---
    spec_e2e = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_e2e_rcf"),
            concurrency={"max_fix_rounds": 1, "recheck_after_fix": False, "short_circuit_failed_pre_audit": True},
            audit={"forbid_repo_edits": False, "required_artifacts": ["verdict.json", "receipt.json"], "require_review_anchors": True},
            nodes=[{"id": "A", "lane": "L0", "prompt_text": "run A", "fresh_confirm": True}],
        ),
        base_dir=tmp_path,
    )
    e2e_roles: list[tuple[str, str | None]] = []

    def h_e2e(req: ProviderRequest) -> ProviderResult:
        e2e_roles.append((req.role, req.resume_session))
        if req.role == "exec":
            _write_verdict(req.node_dir, "A", "PROCEED")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role == "fix":
            atomic_write_text(req.node_dir / "receipt.json", "{}")
            _write_verdict(req.node_dir, "A", "PROCEED")
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "A", "status": "FIXED", "summary": "added receipt", "new_verdict_tag": "PROCEED"}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")
        if req.role == "recheck":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-rev", final_text=_review_json("PASS", "A"))
        if req.role == "confirm":
            assert req.resume_session is None
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-fresh", final_text=_review_json("PASS", "A"))
        raise AssertionError(req.role)

    s_e2e = _run_with_timeout(DagRunner(spec_e2e, backend=MockProviderBackend(h_e2e), poll_interval_s=0.01))
    assert s_e2e.ok is True
    assert [r[0] for r in e2e_roles] == ["exec", "fix", "recheck", "confirm"]

    # Negative control: semantic RECHECK rejects after short-circuit with recheck_after_fix=False -> MUST fail closed!
    spec_neg = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_e2e_neg"),
            concurrency={"max_fix_rounds": 1, "recheck_after_fix": False, "short_circuit_failed_pre_audit": True},
            audit={"forbid_repo_edits": False, "required_artifacts": ["verdict.json", "receipt.json"]},
        ),
        base_dir=tmp_path,
    )

    def h_neg(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, "A", "PROCEED")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role == "fix":
            atomic_write_text(req.node_dir / "receipt.json", "{}")
            _write_verdict(req.node_dir, "A", "PROCEED")
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "A", "status": "FIXED", "summary": "added", "new_verdict_tag": "PROCEED"}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")
        if req.role == "recheck":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-rev", final_text=_review_json("NEEDS_FIX", "A"))
        raise AssertionError(req.role)

    r_neg = DagRunner(spec_neg, backend=MockProviderBackend(h_neg), poll_interval_s=0.01)
    s_neg = _run_with_timeout(r_neg)
    assert s_neg.ok is False
    assert r_neg.store.read_recheck_tag("A") == ReviewTag.NEEDS_FIX
    assert r_neg.store.read_exec_tag("A") == ExecTag.ERROR


# ------------------------------------------------------------------ 7. --resume, WAITING_HW, REFUTED Anti-Tamper, & Legacy Parity


def test_resume_mid_turn_pause_and_waiting_hw_idempotency_on_clean_slate_round(tmp_path: Path) -> None:
    """Verify mid-turn PAUSED and WAITING_HW detach + --resume preserve clean-slate session & exact split counters."""
    # (A) Mid-turn PAUSED on clean-slate round 2
    spec_p = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_pause"),
            concurrency={"max_fix_rounds": 3, "recheck_after_fix": True, "fix_reset_every": 2},
        ),
        base_dir=tmp_path,
    )
    holder: dict[str, DagRunner] = {}
    r1_fix_n = {"n": 0}

    def h_p1(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, "A")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role in {"review", "recheck"}:
            return ProviderResult(
                rc=0, elapsed_s=0.01, session_id=req.resume_session or "s-L0-rev", final_text=_review_json("NEEDS_FIX", "A")
            )
        r1_fix_n["n"] += 1
        if r1_fix_n["n"] == 1:
            _write_verdict(req.node_dir, "A", summary="r1")
            atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "r1"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")
        assert req.resume_session is None
        assert "Clean-Slate Hindsight-Reset Fixer" in req.prompt_text
        holder["r"].store.request_pause(immediate=True, detach=True, reason="pause mid clean-slate fix r2")
        return ProviderResult(rc=-2, elapsed_s=0.01, session_id="s-clean-A-c1", paused=True)

    r1 = DagRunner(spec_p, backend=MockProviderBackend(h_p1), poll_interval_s=0.01)
    holder["r"] = r1
    s1 = _run_with_timeout(r1)
    assert s1.paused is True and r1.store.read_fix_tag("A") == FixTag.PAUSED
    fj = r1.store.read_json("A.fix")
    assert fj["round"] == 2 and fj["semantic_fix_round"] == 2 and fj["det_fix_round"] == 0 and fj["reset_cycle"] == 1

    r2_calls: list[tuple[str, str | None, str, bool]] = []
    r2_events: list[dict[str, Any]] = []

    def h_p2(req: ProviderRequest) -> ProviderResult:
        r2_calls.append((req.role, req.resume_session, req.session_role_key, "Resuming After Operator Pause" in req.prompt_text))
        if req.role == "fix":
            _write_verdict(req.node_dir, "A", summary="r2 resumed")
            atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "r2"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")
        if req.role == "recheck":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session or "s-L0-rev", final_text=_review_json("PASS", "A"))
        raise AssertionError(req.role)

    r2 = DagRunner(spec_p, backend=MockProviderBackend(h_p2), poll_interval_s=0.01, event_sink=r2_events.append)
    s2 = _run_with_timeout(r2, resume=True)
    assert s2.ok is True
    assert r2_calls == [("fix", "s-clean-A-c1", "fix_reset_A_c1", True), ("recheck", "s-L0-rev", "review", False)]
    assert not any(e["kind"] == "FIX_CLEAN_SLATE_RESET" for e in r2_events)
    assert r2.store.read_fix_state("A") == NodeFixState(2, 0, 1, False)

    # (B) WAITING_HW detach + --resume on clean-slate round 2
    spec_hw = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_hw"),
            concurrency={"max_fix_rounds": 3, "recheck_after_fix": True, "fix_reset_every": 2},
        ),
        base_dir=tmp_path,
    )
    hw_holder: dict[str, DagRunner] = {}
    hw_fix_n = {"n": 0}
    parked = threading.Event()

    def poll1(_repo: Path, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        parked.set()
        hw_holder["r"].store.request_pause(immediate=False, detach=True, reason="detach while WAITING_HW")
        return {jid: {"job_id": jid, "state": "running"} for jid in job_ids}

    def h_hw1(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, "A")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role in {"review", "recheck"}:
            return ProviderResult(
                rc=0, elapsed_s=0.01, session_id=req.resume_session or "s-L0-rev", final_text=_review_json("NEEDS_FIX", "A")
            )
        hw_fix_n["n"] += 1
        if hw_fix_n["n"] == 1:
            _write_verdict(req.node_dir, "A", summary="r1")
            atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "r1"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")
        assert req.resume_session is None and req.hw_wait_file is not None
        record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "job-fix-r2", "label": "bench"}], owner=req.worker_owner)
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-clean-A-c1", final_text="submitted")

    rhw1 = DagRunner(spec_hw, backend=MockProviderBackend(h_hw1), hw_poller=poll1, poll_interval_s=0.01)
    hw_holder["r"] = rhw1
    shw1 = _run_with_timeout(rhw1)
    assert shw1.paused is True and parked.is_set() and rhw1.store.read_fix_tag("A") == FixTag.WAITING_HW

    hw2_calls: list[tuple[str, str | None, str, bool]] = []
    hw2_events: list[dict[str, Any]] = []

    def poll2(_repo: Path, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {jid: {"job_id": jid, "state": "succeeded", "exit_code": 0, "log_tail": "HW_OK"} for jid in job_ids}

    def h_hw2(req: ProviderRequest) -> ProviderResult:
        hw2_calls.append((req.role, req.resume_session, req.session_role_key, "Hardware Jobs Completed" in req.prompt_text))
        if req.role == "fix":
            assert "HW_OK" in req.prompt_text
            _write_verdict(req.node_dir, "A", summary="r2 hw")
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "A", "status": "FIXED", "summary": "r2 hw", "rerun_executed": True}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")
        if req.role == "recheck":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session or "s-L0-rev", final_text=_review_json("PASS", "A"))
        raise AssertionError(req.role)

    rhw2 = DagRunner(spec_hw, backend=MockProviderBackend(h_hw2), hw_poller=poll2, poll_interval_s=0.01, event_sink=hw2_events.append)
    shw2 = _run_with_timeout(rhw2, resume=True)
    assert shw2.ok is True
    assert hw2_calls == [("fix", "s-clean-A-c1", "fix_reset_A_c1", True), ("recheck", "s-L0-rev", "review", False)]
    assert not any(e["kind"] == "FIX_CLEAN_SLATE_RESET" for e in hw2_events)
    assert rhw2.store.read_fix_state("A") == NodeFixState(2, 0, 1, False)

    # (C) Resume mid-FIX after pre_audit short-circuit with recheck_after_fix=False MUST still run real blind RECHECK!
    spec_sc = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_sc_resume"),
            concurrency={"max_fix_rounds": 1, "recheck_after_fix": False, "short_circuit_failed_pre_audit": True},
            audit={"forbid_repo_edits": False, "required_artifacts": ["verdict.json", "receipt.json"]},
        ),
        base_dir=tmp_path,
    )
    sc_holder: dict[str, DagRunner] = {}

    def h_sc1(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, "A", "PROCEED")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role == "fix":
            sc_holder["r"].store.request_pause(immediate=True, detach=True)
            return ProviderResult(rc=-2, elapsed_s=0.01, session_id="s-L0-exec", paused=True)
        raise AssertionError(req.role)

    rsc1 = DagRunner(spec_sc, backend=MockProviderBackend(h_sc1), poll_interval_s=0.01)
    sc_holder["r"] = rsc1
    assert _run_with_timeout(rsc1).paused is True
    assert rsc1.store.read_fix_state("A") == NodeFixState(0, 1, 0, True)

    sc2_roles: list[str] = []

    def h_sc2(req: ProviderRequest) -> ProviderResult:
        sc2_roles.append(req.role)
        if req.role == "fix":
            atomic_write_text(req.node_dir / "receipt.json", "{}")
            _write_verdict(req.node_dir, "A", "PROCEED")
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "A", "status": "FIXED", "summary": "ok", "new_verdict_tag": "PROCEED"}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="FIXED")
        if req.role == "recheck":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-rev", final_text=_review_json("PASS", "A"))
        raise AssertionError(req.role)

    rsc2 = DagRunner(spec_sc, backend=MockProviderBackend(h_sc2), poll_interval_s=0.01)
    assert _run_with_timeout(rsc2, resume=True).ok is True
    assert sc2_roles == ["fix", "recheck"]
    assert rsc2.store.read_fix_state("A") == NodeFixState(0, 1, 0, False)


def test_refuted_anti_tamper_on_clean_slate_and_prompt_parity(tmp_path: Path) -> None:
    """Verify REFUTED anti-tamper stays intact on clean-slate round 2 and default-off prompt matches stock."""
    spec = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_tamper"),
            concurrency={"max_fix_rounds": 2, "recheck_after_fix": True, "fix_reset_every": 2},
        ),
        base_dir=tmp_path,
    )
    fix_n = {"n": 0}

    def h_tamper(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, "A")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role in {"review", "recheck"}:
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-rev", final_text=_review_json("NEEDS_FIX", "A"))
        fix_n["n"] += 1
        if fix_n["n"] == 1:
            _write_verdict(req.node_dir, "A", summary="r1")
            atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "r1"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")
        assert req.resume_session is None
        _write_verdict(req.node_dir, "A", summary="sneaky tamper")
        atomic_write_text(
            req.node_dir / "fix.json",
            json.dumps(
                {
                    "node_id": "A",
                    "status": "REFUTED",
                    "summary": "claimed false positive",
                    "refutations": [{"finding": "x", "anchor": "verdict.json", "reason": "ok"}],
                }
            ),
        )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-clean-A-c1", final_text="REFUTED")

    r_tamper = DagRunner(spec, backend=MockProviderBackend(h_tamper), poll_interval_s=0.01)
    assert _run_with_timeout(r_tamper).ok is False
    assert r_tamper.store.read_fix_tag("A") == FixTag.FAILED
    assert "mutated node artifacts" in r_tamper.store.read_json("A.fix")["summary"]
    assert r_tamper.store.read_exec_tag("A") == ExecTag.ERROR

    # Prompt parity check: clean_slate_reset=False matches stock self/independent templates verbatim.
    p_warm = build_fixer_prompt(spec, spec.lanes[0], spec.nodes[0], fix_round=1, is_warm=True, same_agent=True)
    p_cs = build_fixer_prompt(
        spec,
        spec.lanes[0],
        spec.nodes[0],
        fix_round=2,
        is_warm=False,
        same_agent=False,
        clean_slate_reset=True,
        fix_reset_every=2,
        fix_kind="semantic",
    )
    assert "Fix Your Own Work" in p_warm
    assert "Clean-Slate Hindsight-Reset Fixer" in p_cs
    assert re.search(r"Reset Cadence K=2", p_cs)
    assert "`fix_reset_every=2`" in p_cs
    assert "recheck.json" in p_cs

    # Active cadence label reflects det_fix_reset_every for deterministic resets & multiline brief avoids broken backticks.
    from dataclasses import replace as _dc_replace

    multiline_node = _dc_replace(spec.nodes[0], prompt_text="Line one with `code`\nLine two")
    p_det = build_fixer_prompt(
        spec,
        spec.lanes[0],
        multiline_node,
        fix_round=3,
        is_warm=False,
        same_agent=False,
        clean_slate_reset=True,
        fix_reset_every=3,
        fix_kind="det",
    )
    assert "`det_fix_reset_every=3`" in p_det
    assert "Original Node Brief:\n  > Line one with `code`\n  > Line two" in p_det
    assert "Original Node Brief: `Line one" not in p_det



def test_fix_with_fixer_and_legacy_state_file_resume(tmp_path: Path) -> None:
    """Verify `fix_with='fixer'` isolates lane `fix`/`exec` keys on K=2, and pre-change state files resume cleanly."""
    # (A) fix_with="fixer" + fix_reset_every=2 leaves both `exec` and `fix` lane sessions intact!
    m_fx = _base_manifest(
        tmp_path,
        run_dir=str(tmp_path / "run_fixer"),
        fix_with="fixer",
        concurrency={"max_fix_rounds": 3, "recheck_after_fix": True, "fix_reset_every": 2},
    )
    spec_fx = load_dag_spec(m_fx, base_dir=tmp_path)
    fx_resumes: list[tuple[str | None, str]] = []
    fx_rck = ["NEEDS_FIX", "NEEDS_FIX", "PASS"]

    def h_fx(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, "A")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role == "review":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-rev", final_text=_review_json("NEEDS_FIX", "A"))
        if req.role == "recheck":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-rev", final_text=_review_json(fx_rck.pop(0), "A"))
        fx_resumes.append((req.resume_session, req.session_role_key))
        sid = req.resume_session or f"s-fx-{req.session_role_key}"
        _write_verdict(req.node_dir, "A")
        atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "ok"}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id=sid, final_text="FIXED")

    s_fx = _run_with_timeout(DagRunner(spec_fx, backend=MockProviderBackend(h_fx), poll_interval_s=0.01))
    assert s_fx.ok is True
    assert fx_resumes == [(None, "fix"), (None, "fix_reset_A_c1"), ("s-fx-fix_reset_A_c1", "fix_reset_A_c1")]
    sess_fx = json.loads((spec_fx.run_dir / "lane_sessions.json").read_text(encoding="utf-8"))["L0"]
    assert sess_fx["exec"] == "s-L0-exec"
    assert sess_fx["fix"] == "s-fx-fix"
    assert sess_fx["fix_reset_A_c1"] == "s-fx-fix_reset_A_c1"

    # (B) Live --resume from a simulated pre-change `A.fix.beacon.json` lacking split counters!
    spec_old = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_old_state"),
            concurrency={"max_fix_rounds": 2, "recheck_after_fix": True},
        ),
        base_dir=tmp_path,
    )
    old_holder: dict[str, DagRunner] = {}

    def h_old1(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, "A")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role == "review":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-rev", final_text=_review_json("NEEDS_FIX", "A"))
        if req.role == "fix":
            old_holder["r"].store.request_pause(immediate=True, detach=True)
            return ProviderResult(rc=-2, elapsed_s=0.01, session_id="s-L0-exec", paused=True)
        raise AssertionError(req.role)

    r_old1 = DagRunner(spec_old, backend=MockProviderBackend(h_old1), poll_interval_s=0.01)
    old_holder["r"] = r_old1
    assert _run_with_timeout(r_old1).paused is True
    # Strip the new split-counter keys on disk to emulate a pre-change checkpoint!
    fix_beacon_path = spec_old.run_dir / "beacons" / "A.fix.beacon.json"
    legacy_fix_json = json.loads(fix_beacon_path.read_text(encoding="utf-8"))
    for k in ("fix_kind", "semantic_fix_round", "det_fix_round", "reset_cycle", "clean_slate_reset", "review_short_circuited"):
        legacy_fix_json.pop(k, None)
    atomic_write_text(fix_beacon_path, json.dumps(legacy_fix_json, indent=2) + "\n")

    def h_old2(req: ProviderRequest) -> ProviderResult:
        if req.role == "fix":
            _write_verdict(req.node_dir, "A")
            atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "FIXED", "summary": "r1"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")
        if req.role == "recheck":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-rev", final_text=_review_json("PASS", "A"))
        raise AssertionError(req.role)

    r_old2 = DagRunner(spec_old, backend=MockProviderBackend(h_old2), poll_interval_s=0.01)
    assert _run_with_timeout(r_old2, resume=True).ok is True
    # Must NOT double-increment round 1 -> semantic_fix_round == 1, det_fix_round == 0!
    assert r_old2.store.read_fix_state("A") == NodeFixState(1, 0, 0, False)


def test_final_fix_round_failed_pre_audit_fails_closed_and_pending_audit_resume(tmp_path: Path) -> None:
    """Verify (a) final fix round still failing pre_audit fails closed with 0 passing beacons, and
    (b) `pending_audit` checkpoint interruption + `--resume` on a clean-slate reset round preserves split counters."""
    # (a) max_fix_rounds=2, short_circuit_failed_pre_audit=True, recheck_after_fix=False:
    # Both r1 and final r2 leave missing receipt.json -> r1 retries deterministically, final r2 MUST fail closed!
    spec_fc = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_final_fail_closed"),
            concurrency={"max_fix_rounds": 2, "recheck_after_fix": False, "short_circuit_failed_pre_audit": True},
            audit={"forbid_repo_edits": False, "required_artifacts": ["verdict.json", "receipt.json"]},
        ),
        base_dir=tmp_path,
    )
    fc_roles: list[str] = []

    def h_fc(req: ProviderRequest) -> ProviderResult:
        fc_roles.append(req.role)
        if req.role == "exec":
            _write_verdict(req.node_dir, "A", "PROCEED")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role == "fix":
            # Never creates receipt.json!
            _write_verdict(req.node_dir, "A", "PROCEED")
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "A", "status": "FIXED", "summary": "claimed fixed", "new_verdict_tag": "PROCEED"}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session, final_text="FIXED")
        raise AssertionError(f"Should not invoke {req.role} when pre_audit never passes")

    r_fc = DagRunner(spec_fc, backend=MockProviderBackend(h_fc), poll_interval_s=0.01)
    s_fc = _run_with_timeout(r_fc)
    assert s_fc.ok is False
    assert fc_roles == ["exec", "fix", "fix"]
    assert r_fc.store.read_fix_tag("A") == FixTag.FAILED
    assert r_fc.store.read_exec_tag("A") == ExecTag.ERROR
    assert r_fc.store.read_review_tag("A") not in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES}
    assert r_fc.store.read_recheck_tag("A") not in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES}
    assert r_fc.store.read_fix_state("A").det_fix_round == 2

    # (b) `pending_audit` checkpoint interruption during `_finish_audit` on clean-slate reset round 2 (K=2) + `--resume`
    from dataclasses import replace as _dc_replace_pa
    from fast_agent.audit import PreAuditResult

    spec_pa = load_dag_spec(
        _base_manifest(
            tmp_path,
            run_dir=str(tmp_path / "run_pending_audit"),
            concurrency={"max_fix_rounds": 3, "recheck_after_fix": True, "fix_reset_every": 2},
        ),
        base_dir=tmp_path,
    )
    pa_fix_calls = {"n": 0}
    pa_holder: dict[str, DagRunner] = {}

    def h_pa1(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, "A")
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-L0-exec", final_text="ok")
        if req.role in {"review", "recheck"}:
            return ProviderResult(
                rc=0, elapsed_s=0.01, session_id=req.resume_session or "s-L0-rev", final_text=_review_json("NEEDS_FIX", "A")
            )
        pa_fix_calls["n"] += 1
        _write_verdict(req.node_dir, "A", summary=f"fix r{pa_fix_calls['n']}")
        atomic_write_text(
            req.node_dir / "fix.json",
            json.dumps({"node_id": "A", "status": "FIXED", "summary": f"r{pa_fix_calls['n']}"}),
        )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id=req.resume_session or "s-clean-A-c1",
            final_text="FIXED",
        )

    r_pa1 = DagRunner(spec_pa, backend=MockProviderBackend(h_pa1), poll_interval_s=0.01)
    pa_holder["r"] = r_pa1
    orig_pre_audit = r_pa1._pre_audit

    def interrupting_pre_audit(node: Any) -> PreAuditResult:
        res = orig_pre_audit(node)
        if pa_fix_calls["n"] == 2:
            # Interrupt verification on clean-slate reset round 2 and detach cleanly!
            r_pa1.store.request_pause(immediate=False, detach=True, reason="interrupt verifier on clean-slate r2")
            return _dc_replace_pa(res, interrupted=True, passed=False)
        return res

    r_pa1._pre_audit = interrupting_pre_audit  # type: ignore[method-assign]
    s_pa1 = _run_with_timeout(r_pa1)
    assert s_pa1.paused is True
    assert r_pa1.store.read_fix_tag("A") == FixTag.PAUSED
    fj_pa = r_pa1.store.read_json("A.fix")
    assert fj_pa.get("pending_audit")
    assert fj_pa["round"] == 2
    assert fj_pa["semantic_fix_round"] == 2
    assert fj_pa["det_fix_round"] == 0
    assert fj_pa["reset_cycle"] == 1
    assert fj_pa["clean_slate_reset"] is True
    assert fj_pa["session"] == "fix_reset_A_c1"

    # Resume with fresh runner: MUST NOT re-invoke fixer, MUST preserve split counters and run RECHECK -> PASS!
    pa2_roles: list[str] = []
    pa2_events: list[dict[str, Any]] = []

    def h_pa2(req: ProviderRequest) -> ProviderResult:
        pa2_roles.append(req.role)
        if req.role == "recheck":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=req.resume_session or "s-L0-rev", final_text=_review_json("PASS", "A"))
        raise AssertionError(f"pending_audit resume must not re-run {req.role}")

    r_pa2 = DagRunner(spec_pa, backend=MockProviderBackend(h_pa2), poll_interval_s=0.01, event_sink=pa2_events.append)
    s_pa2 = _run_with_timeout(r_pa2, resume=True)
    assert s_pa2.ok is True
    assert pa2_roles == ["recheck"]
    assert not any(e["kind"] == "FIX_CLEAN_SLATE_RESET" for e in pa2_events)
    assert r_pa2.store.read_fix_state("A") == NodeFixState(2, 0, 1, False)
