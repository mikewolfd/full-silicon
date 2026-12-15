"""Pure-CPU tests for fast-agent models, lane-augmented DAG validation, prompts, and import isolation."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from fast_agent.models import (
    DagValidationError,
    EffortLevel,
    ExecTag,
    FixTag,
    PlanTag,
    ProviderKind,
    ReviewTag,
    load_dag_spec,
    topological_order,
)
from fast_agent.prompts import build_exec_prompt, build_planner_prompt, render_template


def _base_manifest(tmp_path: Path) -> dict:
    p1 = tmp_path / "p1.md"
    p2 = tmp_path / "p2.md"
    sk = tmp_path / "SKILL.md"
    p1.write_text("# Node A\nRun in {{NODE_DIR}} with deps {{DEP_TAGS_JSON}}\n", encoding="utf-8")
    p2.write_text("# Node B\nRun in {{NODE_DIR}} after A\n", encoding="utf-8")
    sk.write_text("# Demo Skill\n", encoding="utf-8")
    return {
        "name": "demo-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "planner": {"provider": "claude", "model": "fable", "effort": "high", "mode": "read-only"},
            "executor": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "mode": "bypass"},
            "reviewer": {"provider": "claude", "model": "fable", "effort": "max", "mode": "read-only"},
            "fixer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "medium", "mode": "bypass"},
        },
        "lanes": [
            {"id": "L0", "name": "lane0", "nodes": ["A", "B"], "skills": [str(sk)]},
        ],
        "nodes": [
            {"id": "A", "lane": "L0", "wave": 0, "title": "First", "prompt_file": str(p1), "plan_enabled": False},
            {"id": "B", "lane": "L0", "wave": 1, "title": "Second", "prompt_file": str(p2), "hard_deps": ["A"], "wait_review_of": ["A"], "plan_enabled": True, "plan_after": []},
        ],
    }


def test_bare_import_isolation_and_latency() -> None:
    code = (
        "import sys, time\n"
        "t0 = time.perf_counter()\n"
        "import fast_agent\n"
        "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "for bad in ('mlx', 'numpy', 'fast_shared', 'fast_worker', 'torch'):\n"
        "    assert bad not in sys.modules, f'forbidden import: {bad}'\n"
        "print(f'{dt_ms:.3f}')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    dt_ms = float(proc.stdout.strip())
    assert dt_ms < 250.0  # generous CI guard; typical is < 5 ms


def test_valid_manifest_topological_order_and_savings(tmp_path: Path) -> None:
    m = _base_manifest(tmp_path)
    spec = load_dag_spec(m, base_dir=tmp_path)
    assert spec.name == "demo-dag"
    assert topological_order(spec) == ["A", "B"]
    savings = spec.cold_start_savings()
    assert savings["nodes"] == 2
    assert savings["lanes"] == 1
    assert savings["exec_cold_starts_saved"] == 1
    assert savings["review_cold_starts_saved"] == 1
    assert spec.executor.provider == ProviderKind.CODEX
    assert spec.executor.effort == EffortLevel.XHIGH
    assert spec.planner is not None and spec.planner.provider == ProviderKind.CLAUDE


def test_rejects_lane_augmented_cross_lane_cycle(tmp_path: Path) -> None:
    # L0: A -> B; L1: C -> D; explicit edges: C depends on B, A depends on D => cycle A->D->C->B->A!
    for name in ("A", "B", "C", "D"):
        (tmp_path / f"{name}.md").write_text(f"# {name}\n", encoding="utf-8")
    m = {
        "name": "cyclic",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {"executor": {"provider": "mock"}},
        "lanes": [
            {"id": "L0", "nodes": ["A", "B"]},
            {"id": "L1", "nodes": ["C", "D"]},
        ],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_file": "A.md", "hard_deps": ["D"]},
            {"id": "B", "lane": "L0", "prompt_file": "B.md"},
            {"id": "C", "lane": "L1", "prompt_file": "C.md", "hard_deps": ["B"]},
            {"id": "D", "lane": "L1", "prompt_file": "D.md"},
        ],
    }
    with pytest.raises(DagValidationError, match="cycle"):
        load_dag_spec(m, base_dir=tmp_path)


def test_rejects_blocking_plan_after_cycle(tmp_path: Path) -> None:
    # A's blocking mini-planner waits on B, while B waits on A => deadlock!
    m = _base_manifest(tmp_path)
    m["nodes"][0]["plan_enabled"] = True
    m["nodes"][0]["plan_after"] = ["B"]
    m["nodes"][0]["wait_plan_before_exec"] = True
    with pytest.raises(DagValidationError, match="cycle"):
        load_dag_spec(m, base_dir=tmp_path)


def test_rejects_path_traversal_ids_and_invalid_refs(tmp_path: Path) -> None:
    m = _base_manifest(tmp_path)
    m["nodes"][0]["id"] = "../evil"
    with pytest.raises(DagValidationError, match="Invalid node id"):
        load_dag_spec(m, base_dir=tmp_path)

    m2 = _base_manifest(tmp_path)
    m2["nodes"][1]["wait_review_of"] = ["NONEXISTENT"]
    with pytest.raises(DagValidationError, match="wait_review_of"):
        load_dag_spec(m2, base_dir=tmp_path)

    m3 = _base_manifest(tmp_path)
    m3["nodes"][1]["soft_deps"] = ["A"]  # already in hard_deps
    with pytest.raises(DagValidationError, match="both hard and soft"):
        load_dag_spec(m3, base_dir=tmp_path)

    m4 = _base_manifest(tmp_path)
    m4["lanes"][0]["skills"] = [str(tmp_path / "missing_skill.md")]
    with pytest.raises(DagValidationError, match="skill file does not exist"):
        load_dag_spec(m4, base_dir=tmp_path)


def test_single_pass_prompt_rendering_and_mini_plan_injection(tmp_path: Path) -> None:
    # Value containing another token must NOT be double-substituted.
    out = render_template("A={{X}} B={{Y}}", {"X": "{{Y}}", "Y": "SAFE"})
    assert out == "A={{Y}} B=SAFE"

    m = _base_manifest(tmp_path)
    spec = load_dag_spec(m, base_dir=tmp_path)
    lane = spec.lanes[0]
    node_b = spec.node_by_id["B"]

    # Cold prompt preloads SKILL.md; warm prompt instructs NOT to re-read.
    cold = build_exec_prompt(spec, lane, node_b, is_warm=False, dep_tags={"A": "PROCEED"})
    warm = build_exec_prompt(spec, lane, node_b, is_warm=True, dep_tags={"A": "PROCEED"})
    assert "Mandatory Skill Preload" in cold
    assert str(tmp_path / "SKILL.md") in cold
    assert "do NOT re-read those SKILL.md files" in warm

    # Writing mini_plan.md auto-injects it into subsequent exec prompt.
    ndir = spec.run_dir / "B"
    ndir.mkdir(parents=True, exist_ok=True)
    (ndir / "mini_plan.md").write_text("Verified seam: foo.py:42\n", encoding="utf-8")
    with_plan = build_exec_prompt(spec, lane, node_b, is_warm=True, dep_tags={"A": "PROCEED"})
    assert "Verified seam: foo.py:42" in with_plan

    p_prompt = build_planner_prompt(spec, lane, node_b, upstream_tags={"A": "RUNNING"}, is_warm=False)
    assert "/deep-plan" in p_prompt
    assert "Mandatory Skill Preload" in p_prompt
    assert all(tag.is_terminal for tag in (ExecTag.PROCEED, ExecTag.KILL, ExecTag.SKIPPED_UPSTREAM_KILL, ExecTag.ERROR, ExecTag.STOPPED))
    assert PlanTag.READY.is_terminal and not PlanTag.RUNNING.is_terminal
    assert ReviewTag.NEEDS_FIX.is_terminal and FixTag.FIXED.is_terminal
