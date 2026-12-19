"""Pure-CPU tests for CompositeProviderBackend and AsyncAgentBackend workflow DI bridge."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from typing import Any

from fast_agent.beacons import BeaconStore
from fast_agent.models import ExecTag, PermissionMode, ProviderKind, ReviewTag, RoleConfig
from fast_agent.providers import CompositeProviderBackend, MockProviderBackend, ProcessTracker, ProviderRequest
from fast_agent.workflow_bridge import AsyncAgentBackend, run_dag_in_workflow


class _FakeHostAgent:
    """Mimics an async workflow host's persistent `agent(...)` handle."""

    _seq = 0

    def __init__(self, *, role: str, type_name: str, workspace: str, model: str, handler: Any) -> None:
        _FakeHostAgent._seq += 1
        self.role = role
        self.type_name = type_name
        self.workspace = workspace
        self.model = model
        self.handler = handler
        self.conversation_id = f"conv-{_FakeHostAgent._seq}"
        self.calls: list[tuple[str, Any]] = []

    async def __call__(self, prompt: str, schema: Any) -> Any:
        self.calls.append((prompt, schema))
        return await self.handler(self, prompt, schema)


def test_composite_provider_backend_routes_selected_providers(tmp_path: Path) -> None:
    agy_mock = MockProviderBackend()
    default_mock = MockProviderBackend()
    composite = CompositeProviderBackend(overrides={ProviderKind.AGY: agy_mock}, default=default_mock)
    tracker = ProcessTracker()

    req_agy = ProviderRequest(
        node_id="N1",
        lane_id="L0",
        role="review",
        role_config=RoleConfig(provider=ProviderKind.AGY, model="inherit", mode=PermissionMode.READ_ONLY),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "N1",
        prompt_text="review N1",
        log_file=tmp_path / "run" / "N1" / "review.log",
        timeout_s=30,
    )
    req_codex = ProviderRequest(
        node_id="N1",
        lane_id="L0",
        role="exec",
        role_config=RoleConfig(provider=ProviderKind.CODEX, model="gpt-6.3-astra"),
        repo_dir=tmp_path,
        run_dir=tmp_path / "run",
        node_dir=tmp_path / "run" / "N1",
        prompt_text="exec N1",
        log_file=tmp_path / "run" / "N1" / "exec.log",
        timeout_s=30,
    )
    composite.invoke(req_agy, tracker)
    composite.invoke(req_codex, tracker)
    assert len(agy_mock.calls) == 1 and agy_mock.calls[0].role == "review"
    assert len(default_mock.calls) == 1 and default_mock.calls[0].role == "exec"


def test_run_dag_in_workflow_warm_reuse_and_hybrid_subprocess(tmp_path: Path) -> None:
    """Command executors run via SubprocessProviderBackend while AGY reviewers run via injected async agent()."""
    created: list[_FakeHostAgent] = []
    phases: list[str] = []
    logs: list[str] = []

    async def _review_handler(handle: _FakeHostAgent, prompt: str, schema: Any) -> dict[str, Any]:
        nid = f"N{len(handle.calls)}"
        return {"node_id": nid, "verdict": "PASS", "summary": f"reviewed by {handle.conversation_id} turn {len(handle.calls)}"}

    def _factory(**kwargs: Any) -> _FakeHostAgent:
        a = _FakeHostAgent(handler=_review_handler, **kwargs)
        created.append(a)
        return a

    run_dir = tmp_path / "run"
    verdict_cmd = [
        sys.executable,
        "-c",
        (
            "import json, pathlib, sys; "
            "d = pathlib.Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True); "
            "(d / 'verdict.json').write_text(json.dumps({'node_id': sys.argv[2], 'tag': 'PROCEED', 'summary': 'ok', 'hard_invariants_ok': True, 'negative_controls_passed': True}))"
        ),
        "{{NODE_DIR}}",
        "{{NODE_ID}}",
    ]
    manifest = {
        "name": "di-workflow-test",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {
            "executor": {"provider": "command", "max_retries": 0},
            "reviewer": {
                "provider": "agy",
                "model": "gemini-4-neon-xhigh",
                "mode": "read-only",
                "warm_resume": True,
                "max_retries": 0,
            },
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["N1", "N2"]}],
        "nodes": [
            {"id": "N1", "lane": "L0", "wave": 0, "command": verdict_cmd, "review_enabled": True},
            {"id": "N2", "lane": "L0", "wave": 1, "command": verdict_cmd, "hard_deps": ["N1"], "review_enabled": True},
        ],
    }
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = asyncio.run(
        run_dag_in_workflow(
            mpath,
            agent_factory=_factory,
            log_fn=logs.append,
            phase_fn=phases.append,
            workspace_by_role={"review": "inherit"},
            poll_interval_s=0.02,
            retry_backoff_base_s=0.01,
        )
    )
    assert summary.ok is True
    assert summary.exec_counts.get("PROCEED") == 2
    assert summary.review_counts.get("PASS") == 2
    # Warm lane L0 review reused the exact same host agent handle across N1 and N2!
    assert len(created) == 1
    assert len(created[0].calls) == 2
    assert created[0].model == "inherit"
    assert created[0].workspace == "inherit"
    assert any(p.startswith("Wave 0") for p in phases)
    assert any(p.startswith("Wave 1") for p in phases)
    assert any(run_dir.rglob("*review.log"))
    store = BeaconStore(run_dir)
    assert store.read_exec_tag("N2") == ExecTag.PROCEED
    assert store.read_review_tag("N2") == ReviewTag.PASS


def test_async_agent_backend_unanchored_fresh_mode_and_pause(tmp_path: Path) -> None:
    """`warm_resume=False` spawns an unanchored fresh agent per turn; `should_pause` cancels cleanly."""
    created: list[_FakeHostAgent] = []

    async def _slow_handler(handle: _FakeHostAgent, prompt: str, schema: Any) -> str:
        if "PAUSE" in prompt:
            await asyncio.sleep(5.0)
        return "fresh-ok"

    def _factory(**kwargs: Any) -> _FakeHostAgent:
        a = _FakeHostAgent(handler=_slow_handler, **kwargs)
        created.append(a)
        return a

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        backend = AsyncAgentBackend(_factory, loop=loop, workspace_by_role={"review": "branch"}, poll_s=0.02)
        tracker = ProcessTracker()
        cfg = RoleConfig(provider=ProviderKind.AGY, model="flash", warm_resume=False)

        def _req(nid: str, prompt: str) -> ProviderRequest:
            return ProviderRequest(
                node_id=nid,
                lane_id="L0",
                role="review",
                role_config=cfg,
                repo_dir=tmp_path,
                run_dir=tmp_path / "run",
                node_dir=tmp_path / "run" / nid,
                prompt_text=prompt,
                log_file=tmp_path / "run" / nid / "review.log",
                timeout_s=10,
            )

        r1 = await asyncio.to_thread(backend.invoke, _req("A", "check A"), tracker)
        r2 = await asyncio.to_thread(backend.invoke, _req("B", "check B"), tracker)
        assert r1.rc == 0 and r2.rc == 0
        assert len(created) == 2  # fresh unanchored agent per turn
        assert created[0].model == "flash" and created[0].workspace == "branch"

        r3 = await asyncio.to_thread(backend.invoke, _req("C", "PAUSE me"), tracker, should_pause=lambda: True)
        assert r3.paused is True and r3.rc == -2
        backend.close()

    asyncio.run(_run())
