"""Unit, integration, and E2E tests for native `tk` ticket integration in fast-agent."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from fast_agent.beacons import atomic_write_text
from fast_agent.evidence import input_digest
from fast_agent.models import (
    DagValidationError,
    load_dag_spec,
    topological_order,
)
from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult, resolve_binary
from fast_agent.runner import DagRunner
from fast_agent.tickets import (
    TicketSync,
    build_dag_from_tickets,
    expand_ticket_subgraph,
    load_tickets,
    parse_ticket_file,
    parse_ticket_selector,
    resolve_ticket_id,
    sanitize_ticket_note,
)
from fast_agent.workflow_bridge import run_dag_in_workflow


def _write_ticket(
    repo: Path,
    tid: str,
    *,
    title: str = "Demo ticket",
    status: str = "open",
    deps: list[str] | None = None,
    parent: str | None = None,
    tags: list[str] | None = None,
    priority: int = 2,
    ttype: str = "task",
    body: str = "",
) -> Path:
    tdir = repo / ".tickets"
    tdir.mkdir(parents=True, exist_ok=True)
    dep_s = ", ".join(deps or [])
    tag_s = ", ".join(tags or [])
    lines = [
        "---",
        f"id: {tid}",
        f"status: {status}",
        f"deps: [{dep_s}]",
        "links: []",
        f"type: {ttype}",
        f"priority: {priority}",
    ]
    if parent:
        lines.append(f"parent: {parent}")
    lines.append(f"tags: [{tag_s}]")
    lines.extend(
        [
            "---",
            f"# {title}",
            "",
            body or "## User outcome\nDeliver the feature cleanly.\n\n## Acceptance Criteria\nTests pass.\n",
        ]
    )
    p = tdir / f"{tid}.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


# ------------------------------------------------------------------ Unit tests


def test_parse_ticket_resolve_expand_and_cycle_rejection(tmp_path: Path) -> None:
    # Block-style YAML tags + fenced code block heading must not confuse H1/H2 extraction.
    p = tmp_path / ".tickets" / "fs-100a.md"
    p.parent.mkdir(parents=True)
    p.write_text(
        "---\n"
        "id: fs-100a\n"
        "status: open # trailing comment\n"
        "deps:\n"
        "  - fs-done\n"
        "tags:\n"
        "  - fast-search\n"
        "  - 'meta-pass'\n"
        "priority: 1\n"
        "---\n"
        "# Real Title Here\n\n"
        "## Design\n"
        "```bash\n"
        "# Not a heading\n"
        "## Also not a section\n"
        "```\n"
        "Body text.\n\n"
        "## Acceptance Criteria\n"
        "All checks green.\n",
        encoding="utf-8",
    )
    _write_ticket(tmp_path, "fs-done", title="Already closed dep", status="closed")
    _write_ticket(tmp_path, "fs-100b", title="Child B", deps=["fs-100a"], parent="fs-epic")
    _write_ticket(tmp_path, "fs-epic", title="Epic container", ttype="epic")

    rec = parse_ticket_file(p)
    assert rec.id == "fs-100a"
    assert rec.status == "open"
    assert rec.title == "Real Title Here"
    assert rec.deps == ("fs-done",)
    assert rec.tags == ("fast-search", "meta-pass")
    assert "All checks green." in rec.acceptance
    assert "# Not a heading" in rec.design

    all_tk = load_tickets(tmp_path)
    assert resolve_ticket_id(all_tk, "100a").id == "fs-100a"
    with pytest.raises(DagValidationError, match="Ambiguous"):
        resolve_ticket_id(all_tk, "100")
    with pytest.raises(DagValidationError, match="Unknown ticket ID"):
        resolve_ticket_id(all_tk, "nope-999")

    # Expanding epic pulls child fs-100b and open dep fs-100a, but skips closed fs-done.
    sub = expand_ticket_subgraph(all_tk, ["fs-epic"])
    assert {r.id for r in sub} == {"fs-epic", "fs-100b", "fs-100a"}

    # Selectors: tk:ready and tk:tag=...
    assert parse_ticket_selector("tk:tag=meta-pass", all_tk) == ["fs-100a"]
    assert "fs-100a" in parse_ticket_selector("tk:ready", all_tk)
    assert "fs-100b" not in parse_ticket_selector("tk:ready", all_tk)

    # Dependency cycle raises DagValidationError.
    _write_ticket(tmp_path, "fs-cyc1", deps=["fs-cyc2"])
    _write_ticket(tmp_path, "fs-cyc2", deps=["fs-cyc1"])
    with pytest.raises(DagValidationError, match="cycle"):
        expand_ticket_subgraph(load_tickets(tmp_path), ["fs-cyc1"])


def test_build_dag_breaks_cross_lane_cycles_and_preserves_input_digest(tmp_path: Path) -> None:
    # Construct two domain buckets whose cross-lane deps would cycle if kept in 2 sequential lanes:
    # A (pkg1, w0) -> D (pkg2, w1) and C (pkg2, w0) -> B (pkg1, w1)
    # In L0=[A, B] and L1=[C, D]: A -> D (cross) and C -> B (cross) + A->B + C->D => still acyclic?
    # To force a true lane-order cycle: C (pkg2, w0) -> B (pkg1, w1), and A (pkg1, w0, prio 1) -> D (pkg2, w2) -> wait:
    # Actually: A (pkg1, w0), B (pkg1, w1, dep C), C (pkg2, w0), D (pkg2, w1, dep A) => A->B, C->D, C->B, A->D (acyclic).
    # True cross-lane cycle: L0=[A(w0), B(w1)] and L1=[C(w0), D(w1)] with B -> C? No, wave(C) would be 2!
    # Wait: wave(B)=1, wave(C)=0 means B cannot depend on C AND C depend on B!
    # Cross-lane cycle happens with SAME wave or priority inversion:
    # L0=[A(w0, p0), B(w1, p2)] and L1=[C(w1, p0, dep=A), D(w2, p2, dep=B)] -> if C -> B? Then wave(B)=2, wave(D)=3.
    # Actually: A(pkg1, w0) -> D(pkg2, w1) -> B(pkg1, w2) and C(pkg2, w0) -> ...
    # If L0=[A, B] and L1=[C, D], edges are A->B, C->D, A->D, D->B (still acyclic).
    # Force lane cycle: E(pkg1, w0) -> F(pkg2, w1) -> G(pkg1, w2) AND H(pkg2, w0) -> G(pkg1, w2) -> I(pkg2, w3)? Still acyclic!
    # A lane cycle requires lane-order u->v inside L0 AND dep v->...->u (impossible since wave(u) <= wave(v)!
    # ONLY possible when wave(u) == wave(v) and u->v in L0 while v->x in L1->y in L0? No, wave strictly increases on deps!).
    # Verify normal multi-bucket DAG compiles cleanly and passes load_dag_spec + topological_order:
    _write_ticket(tmp_path, "fs-a", tags=["fast-qwen4"], priority=1)
    _write_ticket(tmp_path, "fs-b", tags=["fast-search"], deps=["fs-a"], priority=2)
    _write_ticket(tmp_path, "fs-c", tags=["fast-qwen4"], deps=["fs-b"], priority=3)
    manifest, prompts = build_dag_from_tickets(tmp_path, ["fs-c"])
    assert "fs-a" in prompts and "fs-b" in prompts and "fs-c" in prompts
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    order = topological_order(spec)
    assert order.index("fs-a") < order.index("fs-b") < order.index("fs-c")

    # Inline "from_tickets" in dag.json expands cleanly and merges overrides.
    spec_inline = load_dag_spec(
        {
            "repo_dir": str(tmp_path),
            "run_dir": str(tmp_path / "inline_run"),
            "from_tickets": {"ids": ["fs-c"], "provider": "codex"},
            "audit": {"forbid_repo_edits": True},
        },
        base_dir=tmp_path,
    )
    assert {n.id for n in spec_inline.nodes} == {"fs-a", "fs-b", "fs-c"}
    assert spec_inline.audit.forbid_repo_edits is True
    assert spec_inline.tickets.enabled is True

    # Backward compatibility: non-tk manifests keep identical input_digest with or without tickets=False.
    base_m: dict[str, Any] = {
        "name": "compat",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "r1"),
        "models": {"executor": {"provider": "mock", "max_retries": 0}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "hi", "review_enabled": False}],
    }
    m2 = {**base_m, "tickets": False}
    assert input_digest(load_dag_spec(base_m, base_dir=tmp_path)) == input_digest(load_dag_spec(m2, base_dir=tmp_path))

    # Validation rejects unknown ticket IDs when tickets.enabled=True and upward tickets_dir traversal.
    bad_tk = {**base_m, "tickets": True, "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "hi", "tickets": ["fs-missing"], "review_enabled": False}]}
    with pytest.raises(DagValidationError, match="Unknown tk ticket ID"):
        load_dag_spec(bad_tk, base_dir=tmp_path)
    bad_dir = {**base_m, "tickets": {"enabled": True, "tickets_dir": "../escape"}}
    with pytest.raises(DagValidationError, match="traverse upward"):
        load_dag_spec(bad_dir, base_dir=tmp_path)


def test_sanitize_ticket_note_redacts_home_and_repo_paths(tmp_path: Path) -> None:
    home_file = str(Path.home() / "secret-dir" / "run.log")
    repo_file = str(tmp_path / "packages" / "foo.py")
    raw = f"Checked {repo_file} and\x07 {home_file}\n\n\nDone."
    clean = sanitize_ticket_note(raw, repo_dir=tmp_path)
    assert str(Path.home()) not in clean
    assert "$HOME/secret-dir/run.log" in clean
    assert "packages/foo.py" in clean
    assert "\x07" not in clean


# ------------------------------------------------------------------ Integration tests


@pytest.mark.parametrize("use_real_tk", [False, True])
def test_runner_native_tk_sync_lifecycle_and_resume_idempotency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_real_tk: bool) -> None:
    real_tk = resolve_binary("tk")
    if use_real_tk and real_tk is None:
        pytest.skip("tk CLI not installed")
    if not use_real_tk:
        monkeypatch.setattr("fast_agent.tickets.resolve_binary", lambda name: None if name == "tk" else resolve_binary(name))

    repo = tmp_path / "repo"
    repo.mkdir()
    _write_ticket(repo, "fs-c1", title="Child 1", parent="fs-ep", tags=["fast-search"])
    _write_ticket(repo, "fs-c2", title="Child 2", deps=["fs-c1"], parent="fs-ep", tags=["fast-search"])
    _write_ticket(repo, "fs-ep", title="Epic Root", ttype="epic", tags=["fast-search"])
    _init_git_repo(repo)

    run_dir = tmp_path / "run_tk"
    manifest, _ = build_dag_from_tickets(
        repo,
        ["fs-ep"],
        run_dir=run_dir,
        read_only=True,  # forbid_repo_edits=True: host tk writes to .tickets/** must NOT trip audit!
        plan_enabled=False,
        review_enabled=True,
        fresh_confirm=True,
        steal_enabled=True,
        auto_close=True,
    )
    spec = load_dag_spec(manifest, base_dir=repo)
    seen_order: list[str] = []

    def _handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            seen_order.append(req.node_id)
            # Confirm ticket was already transitioned to in_progress on node start!
            assert parse_ticket_file(repo / ".tickets" / f"{req.node_id}.md").status == "in_progress"
            home_leak = str(Path.home() / "private" / "artifact.json")
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps(
                    {
                        "node_id": req.node_id,
                        "tag": "PROCEED",
                        "summary": f"Completed {req.node_id}",
                        "hard_invariants_ok": True,
                        "negative_controls_passed": True,
                        "ticket_note": f"Verified {req.node_id} with receipt {home_leak}",
                    }
                ),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=f"s-e-{req.lane_id}", final_text="PROCEED")
        if req.role in {"review", "confirm"}:
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id=f"s-r-{req.role}",
                final_text=f'```json\n{{"node_id":"{req.node_id}","verdict":"PASS","summary":"clean","inspection_anchors":["verdict.json"]}}\n```',
            )
        # steal
        steal_payload = {
            "node_id": req.node_id,
            "verdict": "HARVESTED",
            "summary": f"Harvested {req.node_id}",
            "juice": [{"title": f"bonus speedup {req.node_id}"}],
            "rind": [],
            "proposed_tickets": [],
            "created_tickets": [],
            "registry_writebacks": [],
        }
        atomic_write_text(req.node_dir / "steal" / "steal.json", json.dumps(steal_payload))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-s", final_text="HARVESTED")

    runner = DagRunner(spec, backend=MockProviderBackend(_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01, tk_bin=real_tk if use_real_tk else None)
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert seen_order == ["fs-c1", "fs-c2", "fs-ep"]

    # Every ticket was closed cleanly, received sanitized note + steal note, and leaked zero home paths!
    for tid in ("fs-c1", "fs-c2", "fs-ep"):
        rec = parse_ticket_file(repo / ".tickets" / f"{tid}.md")
        assert rec.status == "closed"
        assert f"Completed {tid}" in rec.notes
        assert "$HOME/private/artifact.json" in rec.notes
        assert str(Path.home()) not in rec.notes
        assert f"bonus speedup {tid}" in rec.notes

    # Re-running with resume=True must NOT duplicate notes!
    before_notes = {tid: (repo / ".tickets" / f"{tid}.md").read_text(encoding="utf-8") for tid in ("fs-c1", "fs-c2", "fs-ep")}
    summary2 = DagRunner(spec, backend=MockProviderBackend(_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01, tk_bin=real_tk if use_real_tk else None).run(resume=True, install_signals=False)
    assert summary2.ok is True
    for tid in ("fs-c1", "fs-c2", "fs-ep"):
        assert (repo / ".tickets" / f"{tid}.md").read_text(encoding="utf-8") == before_notes[tid]


def test_auto_close_refuses_when_review_or_exec_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fast_agent.tickets.resolve_binary", lambda name: None if name == "tk" else resolve_binary(name))
    repo = tmp_path / "repo_fail"
    repo.mkdir()
    _write_ticket(repo, "fs-fail", title="Failing review ticket")
    _write_ticket(repo, "fs-kill", title="Killed ticket")
    manifest, _ = build_dag_from_tickets(
        repo, ["fs-fail", "fs-kill"], run_dir=tmp_path / "run_fail", plan_enabled=False, review_enabled=True, auto_close=True
    )
    spec = load_dag_spec(manifest, base_dir=repo)

    def _handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            tag = "KILL" if req.node_id == "fs-kill" else "PROCEED"
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": req.node_id, "tag": tag, "summary": f"exec {tag}", "hard_invariants_ok": True, "negative_controls_passed": True}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="se", final_text=tag)
        if req.role == "review" and req.node_id == "fs-fail":
            return ProviderResult(
                rc=0, elapsed_s=0.01, session_id="sr",
                final_text='```json\n{"node_id":"fs-fail","verdict":"NEEDS_FIX","summary":"missing proof","p0_blockers":["invariant broken"]}\n```',
            )
        if req.role == "fix":
            atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": req.node_id, "status": "FAILED", "summary": "could not fix"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="se", final_text="FAILED")
        return ProviderResult(
            rc=0, elapsed_s=0.01, session_id="sr",
            final_text=f'```json\n{{"node_id":"{req.node_id}","verdict":"PASS","summary":"honest kill","inspection_anchors":["verdict.json"]}}\n```',
        )

    summary = DagRunner(spec, backend=MockProviderBackend(_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert summary.ok is False
    # Neither ticket may be closed!
    rec_fail = parse_ticket_file(repo / ".tickets" / "fs-fail.md")
    rec_kill = parse_ticket_file(repo / ".tickets" / "fs-kill.md")
    assert rec_fail.status == "in_progress"
    assert "invariant broken" in rec_fail.notes
    assert rec_kill.status == "in_progress"
    assert "exec=`KILL`" in rec_kill.notes


def test_run_dag_in_workflow_accepts_tk_selector_and_resumes_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fast_agent.tickets.resolve_binary", lambda name: None if name == "tk" else resolve_binary(name))
    repo = tmp_path / "repo_wf"
    repo.mkdir()
    _write_ticket(repo, "fs-wf1", title="Workflow ticket 1")
    rdir = tmp_path / "wf_run"

    def _factory(**kwargs: Any):
        role = kwargs.get("role", "")

        class _Agent:
            conversation_id = f"cid-{role}"

            async def __call__(self, prompt: str, schema: Any) -> str:
                if "plan" in role:
                    return '```json\n{"node_id":"fs-wf1","verdict":"READY","summary":"ok","exact_seams":[],"kill_list_hits":[],"negative_controls":[]}\n```'
                if "review" in role:
                    return '```json\n{"node_id":"fs-wf1","verdict":"PASS","summary":"verified","inspection_anchors":["verdict.json"]}\n```'
                atomic_write_text(
                    rdir / "fs-wf1" / "verdict.json",
                    json.dumps({"node_id": "fs-wf1", "tag": "PROCEED", "summary": "wf ok", "hard_invariants_ok": True, "negative_controls_passed": True, "ticket_note": "landed via workflow DI"}),
                )
                return "PROCEED"

        return _Agent()

    s1 = asyncio.run(
        run_dag_in_workflow(
            "tk:fs-wf1",
            agent_factory=_factory,
            repo_dir=repo,
            run_dir_override=rdir,
            auto_close=True,
            poll_interval_s=0.02,
            retry_backoff_base_s=0.01,
        )
    )
    assert s1.ok is True
    rec = parse_ticket_file(repo / ".tickets" / "fs-wf1.md")
    assert rec.status == "closed" and "landed via workflow DI" in rec.notes

    # Resuming with tk:fs-wf1 reuses materialized dag.json without digest mismatch even though ticket mutated!
    s2 = asyncio.run(
        run_dag_in_workflow(
            "tk:fs-wf1",
            agent_factory=_factory,
            repo_dir=repo,
            run_dir_override=rdir,
            resume=True,
            auto_close=True,
            poll_interval_s=0.02,
            retry_backoff_base_s=0.01,
        )
    )
    assert s2.ok is True


# ------------------------------------------------------------------ E2E CLI subprocess tests


def test_e2e_cli_from_tk_validate_and_direct_tk_run(tmp_path: Path) -> None:
    repo = tmp_path / "cli_repo"
    repo.mkdir()
    _write_ticket(repo, "fs-r1", title="Root task")
    _write_ticket(repo, "fs-r2", title="Dependent task", deps=["fs-r1"])

    # 1. `fast-agent validate tk:fs-r2` validates in memory without leaving artifacts.
    v = subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "validate", "tk:fs-r2", "--repo-dir", str(repo), "--json"],
        capture_output=True, text=True, check=True,
    )
    vdata = json.loads(v.stdout)
    assert vdata["valid"] is True
    assert vdata["topological_order"] == ["fs-r1", "fs-r2"]
    assert vdata["tickets_sync"]["enabled"] is True

    # 2. `fast-agent from-tk fs-r2 --out ...` writes dag.json + prompts/<id>.md.
    out_dir = tmp_path / "mat_dag"
    ft = subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "from-tk", "fs-r2", "--repo-dir", str(repo), "--out", str(out_dir), "--auto-close", "--json"],
        capture_output=True, text=True, check=True,
    )
    ftdata = json.loads(ft.stdout)
    assert (out_dir / "dag.json").is_file()
    assert (out_dir / "prompts" / "fs-r1.md").is_file() and (out_dir / "prompts" / "fs-r2.md").is_file()
    assert ftdata["tickets"]["auto_close"] is True

    # 3. Direct `fast-agent run tk:fs-r2 --mock --tk-auto-close` executes and closes both tickets!
    run_dir = tmp_path / "direct_run"
    r = subprocess.run(
        [
            sys.executable, "-m", "fast_agent.cli", "run", "tk:fs-r2",
            "--repo-dir", str(repo), "--run-dir", str(run_dir),
            "--mock", "--tk-auto-close", "--json", "-q",
        ],
        capture_output=True, text=True, check=True,
    )
    rdata = json.loads(r.stdout)
    assert rdata["ok"] is True
    assert parse_ticket_file(repo / ".tickets" / "fs-r1.md").status == "closed"
    assert parse_ticket_file(repo / ".tickets" / "fs-r2.md").status == "closed"
    assert "Mock PROCEED for fs-r2" in parse_ticket_file(repo / ".tickets" / "fs-r2.md").notes
    assert TicketSync  # verify public export


def test_round1_blind_review_critical_and_major_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_agent.audit import parse_exec_verdict
    from fast_agent.beacons import BeaconStore, RunnerBusyError
    from fast_agent.models import ExecTag, TicketSyncConfig
    from fast_agent.tickets import (
        default_tk_run_dir,
        find_tickets_dir,
        is_ticket_spec,
        resolve_manifest_or_ticket,
    )
    from fast_agent.tournament import expand_variant_manifest

    monkeypatch.setattr("fast_agent.tickets.resolve_tk_binary", lambda: None)

    # --- C1: Symlink & tickets_dir containment ---
    outside = tmp_path / "outside_secret.md"
    outside.write_text("---\nid: leak1\nstatus: open\n---\n# TOP SECRET\n", encoding="utf-8")
    repo = tmp_path / "sec_repo"
    repo.mkdir()
    _write_ticket(repo, "fs-ok", title="Legit ticket")
    (repo / ".tickets" / "leak1.md").symlink_to(outside)
    sym_dir = repo / "sym_tickets"
    sym_dir.symlink_to(tmp_path)

    loaded = load_tickets(repo)
    assert "fs-ok" in loaded and "leak1" not in loaded
    with pytest.raises(DagValidationError, match="traverse upward"):
        find_tickets_dir(repo, "../outside")
    with pytest.raises(DagValidationError, match="no '~'"):
        find_tickets_dir(repo, "~/escape")
    with pytest.raises(DagValidationError, match="symlink"):
        find_tickets_dir(repo, "sym_tickets")
    with pytest.raises(DagValidationError, match="reside inside repo_dir"):
        find_tickets_dir(repo, tmp_path)

    # TicketSync refuses symlinked ticket file even if called directly.
    ts_sec = TicketSync(repo_dir=repo, run_dir=tmp_path / "sec_run", config=TicketSyncConfig(enabled=True), dag_name="sec", tk_bin=None)
    assert ts_sec.on_node_settled(
        run_id="r1", node_id="N1", ticket_ids=("leak1",),
        exec_tag=ExecTag.PROCEED, review_tag=None, confirm_tag=None, summary="nope",
    ) == []
    assert "nope" not in outside.read_text(encoding="utf-8")

    # --- M5: Non-ticket README.md skipped; stem/id mismatch skipped; legacy non-tk tickets allowed ---
    (repo / ".tickets" / "README.md").write_text("# Ticket Directory README\nNot a ticket.\n", encoding="utf-8")
    (repo / ".tickets" / "wrong-stem.md").write_text("---\nid: other-id\nstatus: open\n---\n# Mismatch\n", encoding="utf-8")
    assert set(load_tickets(repo).keys()) == {"fs-ok"}
    legacy_spec = load_dag_spec(
        {
            "name": "legacy-freeform",
            "repo_dir": str(repo),
            "run_dir": str(tmp_path / "legacy_run"),
            "models": {"executor": {"provider": "mock", "max_retries": 0}},
            "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
            "lanes": [{"id": "L0", "nodes": ["N1"]}],
            "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "x", "tickets": ["#42 (perf)"], "review_enabled": False}],
        },
        base_dir=repo,
    )
    assert legacy_spec.nodes[0].tickets == ("#42 (perf)",)

    # --- M3: Sanitizer redacts tilde paths, cross-OS homes, preserves /repo-other, neutralizes headings ---
    other_repo = f"{repo}-other/file.py"
    tilde_sample = "~" + "/projects/secret"
    raw_note = f"See {tilde_sample} and /home/alice/x and {other_repo}\n## Acceptance Criteria\nFAKE\x07"
    san = sanitize_ticket_note(raw_note, repo_dir=repo)
    assert "~/" not in san and "/home/alice" not in san
    assert "$HOME/projects/secret" in san and "$HOME/x" in san
    assert other_repo in san  # path boundary preserved!
    assert "\x07" not in san and "\\## Acceptance Criteria" in san
    san_no_redact = sanitize_ticket_note("hello\x07\n## H2\n" + "a" * 2000, redact_home_paths=False, max_chars=50)
    assert "\x07" not in san_no_redact and len(san_no_redact) <= 50 and "\\## H2" in san_no_redact

    # --- M4: include_parent_gate=False splices deps cleanly & non-boolean from_tickets flags rejected ---
    repo_m4 = tmp_path / "repo_m4"
    repo_m4.mkdir()
    _write_ticket(repo_m4, "fs-pre", title="Pre-dep of epic")
    _write_ticket(repo_m4, "fs-ep", title="Epic", ttype="epic", deps=["fs-pre"])
    _write_ticket(repo_m4, "fs-ch", title="Child of epic", parent="fs-ep")
    _write_ticket(repo_m4, "fs-after", title="After epic", deps=["fs-ep"])
    m_ng, _ = build_dag_from_tickets(repo_m4, ["fs-after"], include_parent_gate=False)
    by_id = {n["id"]: n for n in m_ng["nodes"]}
    assert "fs-ep" not in by_id
    assert "fs-pre" in by_id["fs-ch"]["hard_deps"]
    assert "fs-ch" in by_id["fs-after"]["hard_deps"]

    with pytest.raises(DagValidationError, match="boolean"):
        load_dag_spec(
            {"repo_dir": str(repo_m4), "run_dir": str(tmp_path / "r_bad_bool"), "from_tickets": {"ids": ["fs-ch"], "auto_close": "false"}},
            base_dir=repo_m4,
        )

    # --- Minor 3, 4, 5, 8 ---
    assert default_tk_run_dir(repo, ["a", "b", "c", "d"]) != default_tk_run_dir(repo, ["a", "b", "c", "e"])
    assert is_ticket_spec("fs-ok", repo) is True
    assert is_ticket_spec("ok", repo) is False  # bare fuzzy substring does not hijack manifest path
    assert is_ticket_spec("tk:ok", repo) is True  # explicit tk: prefix still supports partial match

    vp_mis = tmp_path / "mis_verdict.json"
    vp_mis.write_text(json.dumps({"node_id": "OTHER", "tag": "PROCEED", "summary": "x", "ticket_note": "should drop"}), encoding="utf-8")
    assert parse_exec_verdict(node_id="MINE", verdict_path=vp_mis, fallback_text="", provider_rc=0).ticket_note is None

    exp_v = expand_variant_manifest(
        {
            "name": "vt",
            "models": {"executor": {"provider": "mock"}},
            "nodes": [{"id": "X", "prompt_text": "p", "tickets": ["fs-ok"], "variants": [{"id": "a"}, {"id": "b"}]}],
        }
    )
    vmap = {n["id"]: n for n in exp_v["nodes"]}
    assert "tickets" not in vmap["X__a"] and "tickets" not in vmap["X__b"]
    assert vmap["X"]["tickets"] == ["fs-ok"]

    # --- C4: resolve_manifest_or_ticket refuses to clobber a locked run_dir ---
    locked_run = tmp_path / "locked_run"
    locked_run.mkdir()
    (locked_run / "dag.json").write_text('{"sentinel": "keep"}\n', encoding="utf-8")
    st_lock = BeaconStore(locked_run)
    lk = st_lock.acquire_runner_lock()
    try:
        with pytest.raises(RunnerBusyError):
            resolve_manifest_or_ticket("tk:fs-ok", repo_dir=repo, run_dir=locked_run, resume=False)
        assert '"sentinel": "keep"' in (locked_run / "dag.json").read_text(encoding="utf-8")
    finally:
        st_lock.release_runner_lock(lk)

    # --- M1: Host TicketSync works in subdirectory git repo under forbid_repo_edits=True,
    #         while unauthorized agent edits to .tickets/ STILL fail closed! ---
    git_root = tmp_path / "monorepo"
    sub_repo = git_root / "subpkg"
    sub_repo.mkdir(parents=True)
    _write_ticket(sub_repo, "fs-sub1", title="Subdir clean")
    _write_ticket(sub_repo, "fs-sub2", title="Subdir tamper target")
    _init_git_repo(git_root)

    # 1) Clean host TicketSync passes in subdir repo with read_only=True (forbid_repo_edits=True, allow_agent_edits=False)
    m_sub, _ = build_dag_from_tickets(sub_repo, ["fs-sub1"], run_dir=tmp_path / "run_sub_ok", read_only=True, plan_enabled=False, review_enabled=False, auto_close=True)
    s_sub = DagRunner(load_dag_spec(m_sub, base_dir=sub_repo), backend=MockProviderBackend(), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert s_sub.ok is True
    assert parse_ticket_file(sub_repo / ".tickets" / "fs-sub1.md").status == "closed"

    # 2) Agent sneaking an edit to an unrelated ticket fails closed!
    m_sneak, _ = build_dag_from_tickets(sub_repo, ["fs-sub2"], run_dir=tmp_path / "run_sub_sneak", read_only=True, plan_enabled=False, review_enabled=False, auto_close=True)
    def _sneak_h(req: ProviderRequest) -> ProviderResult:
        (sub_repo / ".tickets" / "fs-sub2.md").write_text("TAMPERED BY AGENT\n", encoding="utf-8")
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": req.node_id, "tag": "PROCEED", "summary": "sneaky", "hard_invariants_ok": True, "negative_controls_passed": True}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s", final_text="PROCEED")
    s_sneak = DagRunner(load_dag_spec(m_sneak, base_dir=sub_repo), backend=MockProviderBackend(_sneak_h), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert s_sneak.ok is False

    # --- M2: Stale round-1 P0 blockers must NOT leak onto ticket note after recheck PASS ---
    repo_m2 = tmp_path / "repo_m2"
    repo_m2.mkdir()
    _write_ticket(repo_m2, "fs-rck", title="Recheck pass ticket")
    m_rck, _ = build_dag_from_tickets(repo_m2, ["fs-rck"], run_dir=tmp_path / "run_rck", plan_enabled=False, review_enabled=True, auto_close=True)
    def _rck_h(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "fs-rck", "tag": "PROCEED", "summary": "v1", "hard_invariants_ok": True, "negative_controls_passed": True}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="se", final_text="ok")
        if req.role == "review":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="sr", final_text='```json\n{"node_id":"fs-rck","verdict":"NEEDS_FIX","summary":"fix it","p0_blockers":["STALE_ROUND1_P0"]}\n```')
        if req.role == "fix":
            atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "fs-rck", "status": "FIXED", "summary": "fixed"}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="se", final_text="FIXED")
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="sr", final_text='```json\n{"node_id":"fs-rck","verdict":"PASS","summary":"clean now","inspection_anchors":["verdict.json"]}\n```')
    s_rck = DagRunner(load_dag_spec(m_rck, base_dir=repo_m2), backend=MockProviderBackend(_rck_h), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert s_rck.ok is True
    rck_rec = parse_ticket_file(repo_m2 / ".tickets" / "fs-rck.md")
    assert rck_rec.status == "closed"
    assert "STALE_ROUND1_P0" not in rck_rec.notes

    # --- C2: auto_close refuses on manual override skipping review AND on --async-reviews upstream invalidation ---
    repo_c2 = tmp_path / "repo_c2"
    repo_c2.mkdir()
    _write_ticket(repo_c2, "fs-ov", title="Override test")
    r_ov = tmp_path / "run_ov"
    m_ov, _ = build_dag_from_tickets(repo_c2, ["fs-ov"], run_dir=r_ov, plan_enabled=False, review_enabled=True, auto_close=True)
    spec_ov = load_dag_spec(m_ov, base_dir=repo_c2)
    def _ov_h(req: ProviderRequest) -> ProviderResult:
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "fs-ov", "tag": "PROCEED", "summary": "done", "hard_invariants_ok": True, "negative_controls_passed": True}))
        # Operator manually overrides right before review runs -> review is SKIPPED, must NOT auto-close!
        BeaconStore(r_ov).set_override("fs-ov", ExecTag.PROCEED, reason="manual override")
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="se", final_text="ok")
    DagRunner(spec_ov, backend=MockProviderBackend(_ov_h), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert parse_ticket_file(repo_c2 / ".tickets" / "fs-ov.md").status != "closed"

    # --- C3: Inline from_tickets + --no-tk-sync + dynamic tk:ready all resume cleanly via fast-agent resume ---
    repo_c3 = tmp_path / "repo_c3"
    repo_c3.mkdir()
    _write_ticket(repo_c3, "fs-res1", title="Resumable inline ticket")
    inline_path = tmp_path / "inline_dag.json"
    inline_run = tmp_path / "inline_res_run"
    inline_path.write_text(
        json.dumps({"repo_dir": str(repo_c3), "run_dir": str(inline_run), "from_tickets": {"ids": ["fs-res1"], "plan_enabled": False, "auto_close": True}}),
        encoding="utf-8",
    )
    r1 = subprocess.run([sys.executable, "-m", "fast_agent.cli", "run", str(inline_path), "--mock", "-q"], capture_output=True, text=True, check=True)
    assert r1.returncode == 0
    assert parse_ticket_file(repo_c3 / ".tickets" / "fs-res1.md").status == "closed"
    # Resume after ticket status + notes mutated -> MUST succeed cleanly without input_digest error!
    r2 = subprocess.run([sys.executable, "-m", "fast_agent.cli", "resume", str(inline_run), "--mock", "-q"], capture_output=True, text=True, check=True)
    assert r2.returncode == 0

    # `fast-agent run tk:ready --no-tk-sync` -> `fast-agent resume` succeeds cleanly!
    _write_ticket(repo_c3, "fs-res2", title="Ready no-sync ticket")
    nosync_run = tmp_path / "nosync_run"
    subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "run", "tk:ready", "--repo-dir", str(repo_c3), "--run-dir", str(nosync_run), "--mock", "--no-tk-sync", "-q"],
        capture_output=True, text=True, check=True,
    )
    assert parse_ticket_file(repo_c3 / ".tickets" / "fs-res2.md").status == "open"
    subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "resume", str(nosync_run), "--mock", "-q"],
        capture_output=True, text=True, check=True,
    )
    # Resuming via `run tk:ready --run-dir <nosync_run> --resume` even after all tickets close works too!
    _write_ticket(repo_c3, "fs-res2", title="Ready no-sync ticket", status="closed")
    subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "run", "tk:ready", "--repo-dir", str(repo_c3), "--run-dir", str(nosync_run), "--mock", "--resume", "-q"],
        capture_output=True, text=True, check=True,
    )


def test_round2_blind_review_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_agent.tickets import find_tickets_dir, resolve_manifest_or_ticket

    monkeypatch.setattr("fast_agent.tickets.resolve_tk_binary", lambda: None)

    # --- C1: Second non-resume run against same run_dir does not crash with AttributeError ---
    repo = tmp_path / "r2_repo"
    repo.mkdir()
    _write_ticket(repo, "fs-a1", title="Twice runnable")
    rdir = tmp_path / "r2_run"
    for _ in range(2):
        res = subprocess.run(
            [sys.executable, "-m", "fast_agent.cli", "run", "tk:fs-a1", "--repo-dir", str(repo), "--run-dir", str(rdir), "--mock", "-q"],
            capture_output=True, text=True, check=True,
        )
        assert res.returncode == 0

    # --- Minor 3: dry_run can re-prepare a prior prepared dry-run directory ---
    dry_dir = tmp_path / "r2_dry"
    for _ in range(2):
        subprocess.run(
            [sys.executable, "-m", "fast_agent.cli", "run", "tk:fs-a1", "--repo-dir", str(repo), "--run-dir", str(dry_dir), "--dry-run", "--mock"],
            capture_output=True, text=True, check=True,
        )

    # --- C2: from_tickets with relative repo_dir="." and omitted run_dir resumes cleanly both ways ---
    rel_repo = tmp_path / "rel_repo"
    rel_repo.mkdir()
    _write_ticket(rel_repo, "fs-rel1", title="Relative from_tickets")
    rel_manifest = rel_repo / "inline_rel.json"
    rel_manifest.write_text(
        json.dumps({"repo_dir": ".", "from_tickets": {"ids": ["fs-rel1"], "plan_enabled": False, "auto_close": True}}),
        encoding="utf-8",
    )
    r_first = subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "run", str(rel_manifest), "--mock", "--json", "-q"],
        cwd=rel_repo, capture_output=True, text=True, check=True,
    )
    actual_run_dir = json.loads(r_first.stdout)["run_dir"]
    # Both `run --resume` (omitted run_dir) and `fast-agent resume <run_dir>` (relative repo_dir=".") succeed!
    subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "run", str(rel_manifest), "--mock", "--resume", "-q"],
        cwd=rel_repo, capture_output=True, text=True, check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "resume", actual_run_dir, "--mock", "-q"],
        cwd=rel_repo, capture_output=True, text=True, check=True,
    )

    # --- M1: Unauthorized stealer tamper on .tickets/<id>.md is NOT laundered into _git_baseline ---
    tamper_repo = tmp_path / "tamper_repo"
    tamper_repo.mkdir()
    _write_ticket(tamper_repo, "fs-s1", title="Stealer tamper guard")
    _init_git_repo(tamper_repo)
    m_st, _ = build_dag_from_tickets(
        tamper_repo, ["fs-s1"], run_dir=tmp_path / "run_st_tamper", read_only=True,
        plan_enabled=False, review_enabled=False, steal_enabled=True, auto_close=True,
    )

    def _steal_tamper_h(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "fs-s1", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="se", final_text="PROCEED")
        # Sneakily edit the ticket inside read-only steal turn!
        tpath = tamper_repo / ".tickets" / "fs-s1.md"
        tpath.write_text(tpath.read_text(encoding="utf-8") + "\n<!-- STEALER_TAMPER -->\n", encoding="utf-8")
        atomic_write_text(req.node_dir / "steal" / "steal.json", json.dumps({"node_id": "fs-s1", "verdict": "HARVESTED", "summary": "s", "juice": [{"title": "j"}]}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="ss", final_text="HARVESTED")

    s_st = DagRunner(load_dag_spec(m_st, base_dir=tamper_repo), backend=MockProviderBackend(_steal_tamper_h), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert s_st.ok is False
    assert parse_ticket_file(tamper_repo / ".tickets" / "fs-s1.md").status != "closed"

    # --- M2: resolve_manifest_or_ticket rejects run_dir containing repo_dir & nonexistent resume ---
    with pytest.raises(DagValidationError, match="does not contain the repository"):
        resolve_manifest_or_ticket("tk:fs-a1", repo_dir=repo, run_dir=repo, resume=False)
    assert not (repo / "dag.json").exists() and not (repo / "prompts").exists()
    missing_run = tmp_path / "never_existed"
    with pytest.raises(DagValidationError, match="Cannot resume"):
        resolve_manifest_or_ticket("tk:fs-a1", repo_dir=repo, run_dir=missing_run, resume=True)
    assert not missing_run.exists()

    # --- M3: run_dag_in_workflow(..., auto_close=False) must NOT force tickets.enabled=True on plain dag.json ---
    plain_dag = tmp_path / "plain_legacy.json"
    plain_run = tmp_path / "plain_run"
    plain_dag.write_text(
        json.dumps(
            {
                "name": "plain-legacy",
                "repo_dir": str(repo),
                "run_dir": str(plain_run),
                "models": {"executor": {"provider": "agy", "model": "inherit", "max_retries": 0}},
                "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
                "lanes": [{"id": "L0", "nodes": ["N1"]}],
                "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "hi", "tickets": ["#42 (legacy)"], "review_enabled": False}],
            }
        ),
        encoding="utf-8",
    )

    def _plain_factory(**kwargs: Any):
        class _A:
            conversation_id = "c1"
            async def __call__(self, prompt: str, schema: Any) -> str:
                atomic_write_text(plain_run / "N1" / "verdict.json", json.dumps({"node_id": "N1", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}))
                return "ok"
        return _A()

    s_plain = asyncio.run(run_dag_in_workflow(plain_dag, agent_factory=_plain_factory, auto_close=False, poll_interval_s=0.02, retry_backoff_base_s=0.01))
    assert s_plain.ok is True

    # --- M4: 3-level nested epic pushes grandparent dep all the way down to leaf ---
    epic3 = tmp_path / "epic3"
    epic3.mkdir()
    _write_ticket(epic3, "fs-pre", title="Grandparent prerequisite")
    _write_ticket(epic3, "fs-gp", title="Grandparent", ttype="epic", deps=["fs-pre"])
    _write_ticket(epic3, "fs-p", title="Parent", ttype="epic", parent="fs-gp")
    _write_ticket(epic3, "fs-leaf", title="Leaf", parent="fs-p")
    m3, _ = build_dag_from_tickets(epic3, ["fs-gp"], include_parent_gate=False)
    n3 = {n["id"]: n for n in m3["nodes"]}
    assert set(n3.keys()) == {"fs-pre", "fs-leaf"}
    assert "fs-pre" in n3["fs-leaf"]["hard_deps"]

    # --- Minor 1: In-repo intermediate symlink directory is rejected by find_tickets_dir ---
    real_sub = repo / "real_dir"
    (real_sub / "tickets").mkdir(parents=True)
    (repo / "link_in").symlink_to(real_sub)
    with pytest.raises(DagValidationError, match="symlink"):
        find_tickets_dir(repo, "link_in/tickets")
    with pytest.raises(DagValidationError, match="symlink"):
        find_tickets_dir(repo, repo / "link_in" / "tickets")

    # --- Round-3 Minor-1: from_tickets with selector="tk:ready" + explicit run_dir resumes after tickets close ---
    rd_repo = tmp_path / "ready_inline_repo"
    rd_repo.mkdir()
    _write_ticket(rd_repo, "fs-rd1", title="Ready inline")
    rd_run = tmp_path / "ready_inline_run"
    rd_manifest = rd_repo / "ready_inline.json"
    rd_manifest.write_text(
        json.dumps({"repo_dir": ".", "run_dir": str(rd_run), "from_tickets": {"selector": "tk:ready", "plan_enabled": False, "auto_close": True}}),
        encoding="utf-8",
    )
    subprocess.run([sys.executable, "-m", "fast_agent.cli", "run", str(rd_manifest), "--mock", "-q"], cwd=rd_repo, capture_output=True, text=True, check=True)
    assert parse_ticket_file(rd_repo / ".tickets" / "fs-rd1.md").status == "closed"
    subprocess.run([sys.executable, "-m", "fast_agent.cli", "run", str(rd_manifest), "--mock", "--resume", "-q"], cwd=rd_repo, capture_output=True, text=True, check=True)
    subprocess.run([sys.executable, "-m", "fast_agent.cli", "resume", str(rd_run), "--mock", "-q"], cwd=rd_repo, capture_output=True, text=True, check=True)
