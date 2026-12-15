"""Pure-CPU tests for opt-in /steal follow-ups and role-specific skill preloads."""

from __future__ import annotations

import json
from pathlib import Path
import threading

import pytest

from fast_agent.beacons import BeaconStore, atomic_write_text
from fast_agent.cli import main as cli_main
from fast_agent.models import (
    DagValidationError,
    ExecTag,
    ProviderKind,
    StealTag,
    load_dag_spec,
)
from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult
from fast_agent.runner import DagRunner


def _skill(root: Path, name: str) -> Path:
    p = root / name / "SKILL.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"---\nname: {name}\ndescription: >-\n  Use {name} when\n  it fits.\n---\n# {name}\n", encoding="utf-8")
    return p


@pytest.fixture
def skill_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "skills"
    for name in (
        "steal",
        "apple-silicon-ml-optimizer",
        "frontier-ml-architect",
        "frontier-math-prover",
        "semi-formal-code-review",
        "semi-formal-architecture-review",
        "etl-workflow",
        "greybeard",
        "domain",
    ):
        _skill(root, name)
    monkeypatch.setenv("FAST_AGENT_SKILL_PATH", str(root))
    return root


def _manifest(tmp_path: Path, **extra) -> dict:
    m = {
        "name": "steal-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {"executor": {"provider": "mock"}, "reviewer": {"provider": "mock"}},
        "audit": {"forbid_repo_edits": False},
        "lanes": [{"id": "L0", "nodes": ["A", "B"], "skills": ["domain"]}],
        "nodes": [
            {"id": "A", "lane": "L0", "prompt_text": "run A"},
            {"id": "B", "lane": "L0", "prompt_text": "run B", "hard_deps": ["A"]},
        ],
    }
    m.update(extra)
    return m


def _run(runner: DagRunner, *, resume: bool = False, deadline_s: float = 20.0):
    box: dict[str, object] = {}
    t = threading.Thread(target=lambda: box.setdefault("s", runner.run(resume=resume, install_signals=False)), daemon=True)
    t.start()
    t.join(deadline_s)
    assert not t.is_alive(), "DagRunner.run() deadlocked"
    return box["s"]


def test_default_role_skills_resolve_by_name_and_can_be_disabled(tmp_path: Path, skill_root: Path) -> None:
    spec = load_dag_spec(_manifest(tmp_path), base_dir=tmp_path)
    assert spec.reviewer is not None
    assert spec.reviewer.skill_names == ()  # review skills are offered selectively, not preloaded
    assert spec.reviewer.lens_names == (
        "semi-formal-code-review",
        "semi-formal-architecture-review",
        "etl-workflow",
        "greybeard",
    )
    # No models.stealer: falls back to the executor's provider with the ML + steal skills.
    stealer = spec.effective_stealer(spec.lanes[0])
    assert spec.stealer is None and stealer.provider == ProviderKind.MOCK
    assert stealer.skill_names == ("steal", "apple-silicon-ml-optimizer", "frontier-ml-architect", "frontier-math-prover")
    assert stealer.lens_names == ()
    assert spec.executor.skill_names == ()
    assert spec.lanes[0].skill_names == ("domain",)
    assert spec.steal.enabled is False

    m = _manifest(tmp_path)
    m["models"]["reviewer"]["lens_skills"] = []
    assert load_dag_spec(m, base_dir=tmp_path).reviewer.lens_names == ()

    m = _manifest(tmp_path)
    m["models"]["reviewer"]["skills"] = ["greybeard"]  # promoting a lens to a preload drops it from the lens list
    r = load_dag_spec(m, base_dir=tmp_path).reviewer
    assert r.skill_names == ("greybeard",) and "greybeard" not in r.lens_names

    m = _manifest(tmp_path)
    m["models"]["reviewer"]["lens_skills"] = ["no-such-skill"]
    with pytest.raises(DagValidationError, match="skill file does not exist"):
        load_dag_spec(m, base_dir=tmp_path)

    # Lane-level role override inherits the global role's skills unless it sets its own.
    m = _manifest(tmp_path)
    m["lanes"][0]["reviewer"] = {"provider": "mock", "effort": "high"}
    spec2 = load_dag_spec(m, base_dir=tmp_path)
    assert spec2.effective_reviewer(spec2.lanes[0]).lens_names == spec.reviewer.lens_names


def test_missing_default_skills_are_skipped_not_fatal(tmp_path: Path) -> None:
    m = _manifest(tmp_path)
    m["lanes"][0]["skills"] = []
    spec = load_dag_spec(m, base_dir=tmp_path)  # no FAST_AGENT_SKILL_PATH, hermetic home
    assert spec.reviewer.lens_names == ()
    assert spec.effective_stealer(spec.lanes[0]).skill_names == ()


def test_steal_follow_up_runs_after_review_and_never_touches_exec_beacon(tmp_path: Path, skill_root: Path) -> None:
    m = _manifest(tmp_path, steal={"on": ["KILL"]})

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec" and req.node_id == "A":
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "KILL", "summary": "dead"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="BEACON_TAG=KILL")
        return MockProviderBackend().invoke(req, None)  # type: ignore[arg-type]

    spec = load_dag_spec(m, base_dir=tmp_path)
    backend = MockProviderBackend(handler)
    runner = DagRunner(spec, backend=backend, poll_interval_s=0.02)
    summary = _run(runner)

    store = runner.store
    assert store.read_exec_tag("A") == ExecTag.KILL  # unchanged by the harvest
    assert store.read_exec_tag("B") == ExecTag.SKIPPED_UPSTREAM_KILL
    assert store.read_steal_tag("A") == StealTag.HARVESTED
    assert store.read_steal_tag("B") == StealTag.SKIPPED  # exec tag not in steal.on
    assert summary.steal_counts == {"HARVESTED": 1, "SKIPPED": 1}

    roles_a = [c.role for c in backend.calls if c.node_id == "A"]
    assert roles_a.index("steal") > roles_a.index("review")  # follow-up runs after review settles
    steal_call = next(c for c in backend.calls if c.role == "steal")
    assert "Mandatory Skill Preload" in steal_call.prompt_text
    for name in ("steal", "frontier-ml-architect", "apple-silicon-ml-optimizer", "frontier-math-prover", "domain"):
        assert f"{name}/SKILL.md" in steal_call.prompt_text
    assert "Do NOT run `tk create`" in steal_call.prompt_text
    review_call = next(c for c in backend.calls if c.role == "review")
    preload, _, lenses = review_call.prompt_text.partition("## Optional Skill Lenses (use selectively)")
    assert "domain/SKILL.md" in preload
    for name in ("semi-formal-code-review", "semi-formal-architecture-review", "etl-workflow", "greybeard"):
        assert f"{name}/SKILL.md" not in preload  # not force-loaded
        assert f"{name}/SKILL.md" in lenses
    assert "Use greybeard when it fits." in lenses  # description pulled from SKILL.md front matter
    assert "Optional Skill Lenses" not in steal_call.prompt_text  # stealer preloads its skills instead
    # Role skill dirs are readable by the provider sandbox.
    assert (skill_root / "greybeard") in steal_call.add_dirs or (skill_root / "greybeard") in review_call.add_dirs

    index = (spec.run_dir / "steal_index.md").read_text(encoding="utf-8")
    assert "mock juice A" in index and "mock ticket A" in index


def test_steal_disabled_by_default_makes_no_calls(tmp_path: Path, skill_root: Path) -> None:
    spec = load_dag_spec(_manifest(tmp_path), base_dir=tmp_path)
    backend = MockProviderBackend()
    runner = DagRunner(spec, backend=backend, poll_interval_s=0.02)
    summary = _run(runner)
    assert summary.ok is True
    assert not [c for c in backend.calls if c.role == "steal"]
    assert runner.store.read_steal_tag("A") == StealTag.SKIPPED
    assert not (spec.run_dir / "steal_index.md").exists()


def test_immediate_pause_mid_steal_continues_same_session(tmp_path: Path, skill_root: Path) -> None:
    m = _manifest(tmp_path, steal=True)
    m["lanes"][0]["nodes"] = ["A"]
    m["nodes"] = m["nodes"][:1]
    holder: dict[str, DagRunner] = {}
    state = {"steal_calls": 0}

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "steal":
            state["steal_calls"] += 1
            if state["steal_calls"] == 1:
                store = holder["r"].store
                store.request_pause(lane_id="L0", immediate=True)
                threading.Timer(0.3, lambda: store.clear_pause(lane_id="L0")).start()
                return ProviderResult(rc=-2, elapsed_s=0.01, session_id="s-steal", paused=True)
        return MockProviderBackend().invoke(req, None)  # type: ignore[arg-type]

    spec = load_dag_spec(m, base_dir=tmp_path)
    backend = MockProviderBackend(handler)
    runner = DagRunner(spec, backend=backend, poll_interval_s=0.02)
    holder["r"] = runner
    _run(runner)
    steals = [c for c in backend.calls if c.role == "steal"]
    assert len(steals) == 2
    assert steals[1].resume_session == "s-steal"
    assert "Resuming After Operator Pause" in steals[1].prompt_text
    assert runner.store.read_steal_tag("A") == StealTag.HARVESTED


def test_cli_resume_with_steal_harvests_finished_run_without_rerunning(
    tmp_path: Path, skill_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "dag.json"
    manifest.write_text(json.dumps(_manifest(tmp_path)), encoding="utf-8")
    assert cli_main(["run", str(manifest), "--mock", "--quiet", "--json"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["steal_counts"] == {"SKIPPED": 2}

    run_dir = tmp_path / "run"
    store = BeaconStore(run_dir)
    events_before = store.events_path.read_text(encoding="utf-8").count('"EXEC_START"')
    assert cli_main(["resume", str(run_dir), "--steal", "--mock", "--quiet", "--json"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["steal_counts"] == {"HARVESTED": 2}
    events = store.events_path.read_text(encoding="utf-8")
    assert events.count('"EXEC_START"') == events_before  # no node re-executed
    assert events.count('"REVIEW_START"') == 2  # only the original reviews
    assert store.saved_steal_enabled() is True


def test_steal_config_validation(tmp_path: Path, skill_root: Path) -> None:
    with pytest.raises(DagValidationError, match="not a terminal exec tag"):
        load_dag_spec(_manifest(tmp_path, steal={"on": ["RUNNING"]}), base_dir=tmp_path)
    with pytest.raises(DagValidationError, match="unknown exec tag"):
        load_dag_spec(_manifest(tmp_path, steal={"on": ["NOPE"]}), base_dir=tmp_path)
    with pytest.raises(DagValidationError, match="max_concurrent"):
        load_dag_spec(_manifest(tmp_path, steal={"max_concurrent": 0}), base_dir=tmp_path)
    spec = load_dag_spec(_manifest(tmp_path, steal={"create_tickets": True}), base_dir=tmp_path)
    assert spec.steal.enabled is True and spec.steal.create_tickets is True
    m = _manifest(tmp_path)
    m["nodes"][1]["steal_enabled"] = True
    spec = load_dag_spec(m, base_dir=tmp_path)
    assert [spec.steal_enabled_for(n) for n in spec.nodes] == [False, True]


def test_manifest_skill_dirs_extend_name_search(tmp_path: Path) -> None:
    extra = tmp_path / "my_skills"
    _skill(extra, "greybeard")
    m = _manifest(tmp_path, skill_dirs=[str(extra)])
    m["lanes"][0]["skills"] = []
    spec = load_dag_spec(m, base_dir=tmp_path)
    assert spec.reviewer.lens_names == ("greybeard",)
    assert spec.reviewer.lens_skills == ((extra / "greybeard" / "SKILL.md").resolve(),)
