"""Pure-CPU tests for Wave 1B [J1-1] fast-agent telemetry, ergonomics, privacy redaction, and SKILL.md CLI parity."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from fast_agent import cli
from fast_agent.beacons import (
    BeaconStore,
    format_fix_state_compact,
    redact_home_paths,
)
from fast_agent.defense_audit import DefenseTag, DefenseAuditVerdict
from fast_agent.hw import record_hw_wait_jobs
from fast_agent.models import (
    ExecTag,
    FixTag,
    ReviewTag,
    StealTag,
    load_dag_spec,
)
from fast_agent.tournament import SealedHoldoutVault


def _minimal_manifest(tmp_path: Path, *, run_name: str = "run", nodes: list[dict] | None = None) -> dict:
    node_list = nodes or [
        {"id": "N1", "lane": "L0", "prompt_text": "do N1", "fresh_confirm": True},
        {"id": "N2", "lane": "L0", "prompt_text": "do N2", "hard_deps": ["N1"], "fresh_confirm": True},
        {"id": "N3", "lane": "L1", "prompt_text": "do N3", "fresh_confirm": True},
    ]
    by_lane: dict[str, list[str]] = {}
    for item in node_list:
        by_lane.setdefault(item["lane"], []).append(item["id"])
    return {
        "name": "j1-1-telemetry",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / run_name),
        "models": {
            "executor": {"provider": "codex", "model": "gpt-6.3-astra"},
            "reviewer": {"provider": "claude", "model": "fable", "mode": "read-only"},
        },
        "lanes": [{"id": lid, "name": f"lane-{lid}", "nodes": nids} for lid, nids in by_lane.items()],
        "nodes": node_list,
    }


def test_confirm_column_and_fix_state_in_all_views(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Deliverables 1 & 4: confirm column in both human views + NodeFixState in snapshot_rows, JSON, and human views."""
    spec = load_dag_spec(_minimal_manifest(tmp_path), base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)

    # N1: active deterministic + semantic fix rounds, reset cycle, AND review_short_circuited=True + confirm=PASS
    store.write_exec("N1", ExecTag.PROCEED, "N1 done", {"lane": "L0", "elapsed_s": 12.0, "hard_invariants_ok": True}, render=False)
    store.write_review("N1", ReviewTag.NEEDS_FIX, "pre-audit short-circuit", {"lane": "L0", "pre_audit_short_circuit": True}, render=False)
    store.write_fix(
        "N1",
        FixTag.FIXED,
        "fixed after reset",
        {"lane": "L0", "round": 3, "semantic_fix_round": 1, "det_fix_round": 2, "reset_cycle": 1, "review_short_circuited": True},
        render=False,
    )
    store.write_confirm("N1", ReviewTag.PASS, "confirmed ok", {"lane": "L0"}, render=False)

    # N2: semantic fix only + confirm=NEEDS_FIX
    store.write_exec("N2", ExecTag.PROCEED, "N2 done", {"lane": "L0", "elapsed_s": 5.0, "hard_invariants_ok": True}, render=False)
    store.write_review("N2", ReviewTag.NEEDS_FIX, "gap", {"lane": "L0"}, render=False)
    store.write_fix(
        "N2",
        FixTag.FIXED,
        "sem fix",
        {"lane": "L0", "round": 2, "semantic_fix_round": 2, "det_fix_round": 0, "reset_cycle": 1},
        render=False,
    )
    store.write_recheck("N2", ReviewTag.PASS, "recheck ok", {"lane": "L0", "round": 2}, render=False)
    store.write_confirm(
        "N2",
        ReviewTag.NEEDS_FIX,
        "fresh confirm failed",
        {"lane": "L0", "p0_blockers": ["missing parity check"], "p1_findings": ["nit"]},
        render=False,
    )

    # N3: confirm=RUNNING, default zero NodeFixState (compact notation must stay empty!)
    store.write_exec("N3", ExecTag.PROCEED, "N3 done", {"lane": "L1", "elapsed_s": 3.0, "hard_invariants_ok": True}, render=False)
    store.write_review("N3", ReviewTag.PASS, "pass", {"lane": "L1"}, render=False)
    store.write_fix("N3", FixTag.NO_FIX_NEEDED, "clean", {"lane": "L1"}, render=False)
    store.write_confirm("N3", ReviewTag.RUNNING, "confirm running", {"lane": "L1"}, render=False)
    store.render_status_md()

    # View 1: snapshot_rows()
    rows = {r["id"]: r for r in store.snapshot_rows()}
    assert rows["N1"]["confirm"] == "PASS"
    assert rows["N2"]["confirm"] == "NEEDS_FIX"
    assert rows["N3"]["confirm"] == "RUNNING"
    assert rows["N1"]["fix_state"] == {
        "semantic_fix_round": 1,
        "det_fix_round": 2,
        "reset_cycle": 1,
        "review_short_circuited": True,
    }
    assert rows["N2"]["fix_state"] == {
        "semantic_fix_round": 2,
        "det_fix_round": 0,
        "reset_cycle": 1,
        "review_short_circuited": False,
    }
    assert rows["N3"]["fix_state"] == {
        "semantic_fix_round": 0,
        "det_fix_round": 0,
        "reset_cycle": 0,
        "review_short_circuited": False,
    }
    assert format_fix_state_compact(rows["N1"]["fix_state"]) == "sem=1,det=2,rst=1,sc"
    assert format_fix_state_compact(rows["N2"]["fix_state"]) == "sem=2,rst=1"
    assert format_fix_state_compact(rows["N3"]["fix_state"]) == ""

    # View 2: status --json
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_json = json.loads(capsys.readouterr().out)
    jrows = {r["id"]: r for r in st_json["nodes"]}
    assert jrows["N1"]["confirm"] == "PASS"
    assert jrows["N1"]["fix_state"]["review_short_circuited"] is True
    assert jrows["N2"]["fix_state"]["semantic_fix_round"] == 2
    assert jrows["N3"]["confirm"] == "RUNNING"

    # View 3a: CLI human status table
    assert cli.main(["status", str(spec.run_dir)]) == 0
    tbl = capsys.readouterr().out
    header = tbl.splitlines()[0]
    assert "CONFIRM" in header
    assert "FIXED [sem=1,det=2,rst=1,sc]" in tbl
    assert "FIXED [sem=2,rst=1]" in tbl
    assert "NO_FIX_NEEDED [" not in tbl
    assert "NEEDS_FIX" in tbl
    assert "RUNNING" in tbl

    # View 3b: status.md
    status_md = store.status_md_path.read_text(encoding="utf-8")
    assert "| ID | Lane | W | Plan | Exec | Review | Fix | Recheck | Confirm | Defense | Steal | Elapsed | Hard OK | Summary |" in status_md
    assert "`FIXED` (`sem=1,det=2,rst=1,sc`)" in status_md
    assert "`FIXED` (`sem=2,rst=1`)" in status_md
    assert "`NO_FIX_NEEDED` (`" not in status_md
    assert "| `PASS` |" in status_md
    assert "| `NEEDS_FIX` |" in status_md
    assert "| `RUNNING` |" in status_md


def test_status_json_six_run_health_fields_across_lifecycle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Deliverable 2: p0_open, p1_open, provenance, deliverability, stop_status, and defense_counts in status --json."""
    spec = load_dag_spec(
        _minimal_manifest(
            tmp_path,
            nodes=[
                {"id": "A", "lane": "L0", "prompt_text": "do A", "fresh_confirm": True},
                {"id": "B", "lane": "L1", "prompt_text": "do B"},
            ],
        ),
        base_dir=tmp_path,
    )
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.save_holdout_status({"partition": "holdout", "unexposed": 10, "exposed": 0, "status": "OK"})

    # 1. Active runner + open P0/P1 + defense audit sidecar -> stop_status=RUNNING, deliverability=WITHHELD
    store.write_exec("A", ExecTag.PROCEED, "A ok", {"lane": "L0"}, render=False)
    store.write_review("A", ReviewTag.PASS, "ok", {"lane": "L0"}, render=False)
    store.write_fix("A", FixTag.NO_FIX_NEEDED, "ok", {"lane": "L0"}, render=False)
    store.write_confirm(
        "A",
        ReviewTag.NEEDS_FIX,
        "confirm blocker",
        {"lane": "L0", "p0_blockers": ["p0-1"], "critical_errors": ["c1"], "p1_findings": ["p1-1"]},
        render=False,
    )
    store.write_exec("B", ExecTag.KILL, "B killed", {"lane": "L1"}, render=False)
    store.write_review("B", ReviewTag.NEEDS_FIX, "B review gap", {"lane": "L1", "major_gaps": ["m1", "m2"]}, render=False)
    store.write_fix("B", FixTag.FAILED, "B fix failed", {"lane": "L1"}, render=False)
    store.write_defense_audit(
        "B",
        "L1",
        DefenseAuditVerdict(
            node_id="B",
            verdict=DefenseTag.DEFECTIVE_SPEC,
            summary="spec bug detected",
            advisory_only=True,
            can_override_to_proceed=False,
        ),
        exec_tag=ExecTag.KILL,
        deterministic_physical_fail=False,
        backend_invoked=True,
        render=False,
    )
    lock = store.acquire_runner_lock()
    try:
        assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
        st_live = json.loads(capsys.readouterr().out)
        # Preserve existing top-level keys + all 6 new run-health keys
        for key in (
            "run_dir",
            "runner_pid",
            "stop_all",
            "paused",
            "nodes",
            "holdout_status",
            "p0_open",
            "p1_open",
            "provenance",
            "deliverability",
            "stop_status",
            "defense_counts",
        ):
            assert key in st_live
        assert st_live["runner_pid"] == os.getpid()
        assert st_live["p0_open"] == 2  # p0-1 + c1 from A.confirm
        assert st_live["p1_open"] == 3  # p1-1 from A.confirm + m1, m2 from B.review
        assert st_live["defense_counts"] == {"DEFECTIVE_SPEC": 1, "-": 1}
        assert st_live["provenance"]["critic_family_disjoint"] == "true"
        assert st_live["stop_status"] == "RUNNING"
        assert st_live["deliverability"] == "WITHHELD"
    finally:
        store.release_runner_lock(lock)

    # 2. Pause sentinel -> PAUSED / WITHHELD
    store.request_pause(lane_id="L0", reason="check pause")
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_paused = json.loads(capsys.readouterr().out)
    assert st_paused["stop_status"] == "PAUSED"
    assert st_paused["deliverability"] == "WITHHELD"
    store.clear_pause()

    # 3. STOP_ALL -> STOPPED / WITHHELD
    store.request_stop("check stop")
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_stopped = json.loads(capsys.readouterr().out)
    assert st_stopped["stop_status"] == "STOPPED"
    assert st_stopped["deliverability"] == "WITHHELD"
    store.clear_stop()

    # 4. Partial error with one trustworthy PROCEED -> BOUNDED_STOP / QUALIFIED_PARTIAL
    store.write_confirm("A", ReviewTag.PASS, "confirmed", {"lane": "L0"}, render=False)
    store.write_exec("B", ExecTag.ERROR, "B crashed", {"lane": "L1"}, render=False)
    store.write_review("B", ReviewTag.SKIPPED, "skipped", {"lane": "L1"}, render=False)
    store.write_fix("B", FixTag.SKIPPED, "skipped", {"lane": "L1"}, render=False)
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_partial = json.loads(capsys.readouterr().out)
    assert st_partial["p0_open"] == 0
    assert st_partial["p1_open"] == 0
    assert st_partial["stop_status"] == "BOUNDED_STOP"
    assert st_partial["deliverability"] == "QUALIFIED_PARTIAL"

    # 5. Clean convergence -> LOCAL_CONVERGENCE / CONVERGED
    store.write_exec("B", ExecTag.PROCEED, "B ok", {"lane": "L1"}, render=False)
    store.write_review("B", ReviewTag.PASS, "ok", {"lane": "L1"}, render=False)
    store.write_fix("B", FixTag.NO_FIX_NEEDED, "ok", {"lane": "L1"}, render=False)
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_conv = json.loads(capsys.readouterr().out)
    assert st_conv["stop_status"] == "LOCAL_CONVERGENCE"
    assert st_conv["deliverability"] == "CONVERGED"

    # 6. All-KILL error-free -> LOCAL_CONVERGENCE / INCUMBENT_FALLBACK
    store.write_exec("A", ExecTag.KILL, "A honest kill", {"lane": "L0"}, render=False)
    store.write_exec("B", ExecTag.KILL, "B honest kill", {"lane": "L1"}, render=False)
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_kill = json.loads(capsys.readouterr().out)
    assert st_kill["stop_status"] == "LOCAL_CONVERGENCE"
    assert st_kill["deliverability"] == "INCUMBENT_FALLBACK"


def test_state_md_live_control_diagnostics_and_strict_line_cap(tmp_path: Path) -> None:
    """Deliverable 3: live runner_pid, paused, STOP_ALL, steal_index tally, parked WAITING_HW jobs, strictly < 50 lines."""
    spec = load_dag_spec(
        _minimal_manifest(
            tmp_path,
            run_name="run_small",
            nodes=[
                {"id": "N1", "lane": "L0", "prompt_text": "do N1"},
                {"id": "N2", "lane": "L1", "prompt_text": "do N2"},
            ],
        ),
        base_dir=tmp_path,
    )
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    (spec.run_dir / "steal_index.md").write_text("# steal index\n", encoding="utf-8")
    store.write_exec(
        "N1",
        ExecTag.WAITING_HW,
        "Waiting on GPU",
        {"lane": "L0", "waiting_hw": True, "hw_jobs": ["fw-job-exec-101"]},
        render=False,
    )
    store.write_steal("N1", StealTag.HARVESTED, "found juice", {"lane": "L0"}, render=False)
    store.write_exec("N2", ExecTag.PROCEED, "ok", {"lane": "L1"}, render=False)
    store.write_fix(
        "N2",
        FixTag.WAITING_HW,
        "Fix waiting hw",
        {"lane": "L1", "waiting_hw": True, "hw_jobs": ["fw-job-fix-202"]},
        render=False,
    )
    store.write_steal("N2", StealTag.RIND, "dead end", {"lane": "L1"}, render=False)
    record_hw_wait_jobs(
        store.beacons_dir / ".hw_wait" / store.run_id / "N2" / "steal.json",
        [{"job_id": "fw-job-wait-303", "label": "N2-steal"}],
    )
    store.request_pause(lane_id="L1", reason="operator pause")
    store.request_stop("operator stop")
    lock = store.acquire_runner_lock()
    try:
        store.render_state_md(stop_status="STOPPED", deliverability="WITHHELD")
    finally:
        store.release_runner_lock(lock)

    lines = store.state_md_path.read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    assert len(lines) < 50
    assert lines[0].startswith("STOP — DO NOT READ:")
    assert f"runner_pid={os.getpid()}" in text
    assert "STOP_ALL=true" in text
    assert "paused=PAUSE_L1" in text
    assert "harvested=1, rind=1, error=0, active=0" in text
    assert "`steal_index.md` present" in text
    assert "fw-job-exec-101" in text
    assert "fw-job-fix-202" in text
    assert "fw-job-wait-303" in text

    # Large 30-node and 45-node DAGs with EVERY optional STATE.md section active must remain strictly < 50 lines!
    for n_nodes in (30, 45):
        big_nodes = [{"id": f"N{i:02d}", "lane": "L0", "prompt_text": f"do {i}", "review_enabled": False} for i in range(n_nodes)]
        m_big = _minimal_manifest(tmp_path, run_name=f"run_big_{n_nodes}", nodes=big_nodes)
        m_big["models"]["reviewer"] = {"provider": "agy", "model": "flash", "mode": "read-only"}
        spec_big = load_dag_spec(m_big, base_dir=tmp_path)
        st_big = BeaconStore(spec_big.run_dir, spec=spec_big)
        st_big.initialize(spec_big)
        for i in range(10):
            st_big.write_exec(
                f"N{i:02d}",
                ExecTag.WAITING_HW,
                "parked",
                {"lane": "L0", "waiting_hw": True, "hw_jobs": [f"fw-big-{i:02d}"]},
                render=False,
            )
        st_big.write_defense_audit(
            "N00",
            "L0",
            DefenseAuditVerdict(node_id="N00", verdict=DefenseTag.UPHOLD_KILL, summary="ok", advisory_only=True, can_override_to_proceed=False),
            exec_tag=ExecTag.KILL,
            deterministic_physical_fail=False,
            backend_invoked=True,
            render=False,
        )
        (spec_big.run_dir / "steal_index.md").write_text("# steal\n", encoding="utf-8")
        (st_big.beacons_dir / "failover_state.json").write_text(
            json.dumps({"total_failovers": 2, "cooldowns": {"codex:gpt": {"until": 9e12}}, "sticky_lanes": {}, "events": []}),
            encoding="utf-8",
        )
        st_big.request_pause(reason="pause big")
        st_big.request_stop("stop big")
        st_big.render_state_md(
            stop_status="STOPPED",
            deliverability="WITHHELD",
            holdout_tallies={"unexposed": 100, "exposed": 5, "queries_spent": 2, "max_queries": 10, "remaining_queries": 8, "status": "OK"},
        )
        big_lines = st_big.state_md_path.read_text(encoding="utf-8").splitlines()
        assert len(big_lines) < 50, f"STATE.md hit {len(big_lines)} lines for {n_nodes}-node DAG"
        assert big_lines[0].startswith("STOP — DO NOT READ:")
        assert any("more)" in ln for ln in big_lines), "Truncation footer (+N more) was dropped!"


def test_validate_json_complete_16_dagspec_sections(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Deliverable 5: validate --json covers all 16 DagSpec sections while preserving all existing keys."""
    repo = tmp_path / "repo"
    repo.mkdir()
    tickets_dir = repo / ".tickets"
    tickets_dir.mkdir()
    (tickets_dir / "fs-t1.md").write_text("---\nid: fs-t1\nstatus: open\ntitle: Ticket 1\n---\nBody\n", encoding="utf-8")
    vault_dir = tmp_path / "vault"
    v = SealedHoldoutVault(vault_dir)
    v.seal("h1.bin", b"holdout-data", partition="holdout")
    plan_file = tmp_path / "plan.md"
    plan_file.write_text("# Plan\n", encoding="utf-8")
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()

    fork_uuid = "11111111-2222-3333-4444-555555555555"
    prompt_secret = "PLANTED_PROMPT_TEXT_MUST_NOT_APPEAR_IN_VALIDATE_JSON"
    manifest = {
        "name": "full-16-section-dag",
        "repo_dir": str(repo),
        "run_dir": str(tmp_path / "run"),
        "plan_path": str(plan_file),
        "add_dirs": [str(extra_dir)],
        "fix_with": "fixer",
        "models": {
            "planner": {"provider": "claude", "model": "fable", "mode": "read-only"},
            "executor": {"provider": "codex", "model": "gpt-6.3-astra"},
            "reviewer": {"provider": "claude", "model": "fable", "mode": "read-only"},
            "fixer": {"provider": "codex", "model": "gpt-6.3-astra"},
            "stealer": {"provider": "agy", "model": "gemini-4-neon-xhigh"},
        },
        "concurrency": {
            "max_plan": 2,
            "max_exec": 4,
            "max_review": 2,
            "max_fix": 1,
            "max_fix_rounds": 2,
            "recheck_after_fix": True,
            "abort_on_plan_abort": True,
            "review_gating": "declared",
            "fresh_confirm_gates": True,
            "fix_reset_every": 2,
            "fix_reset_scope": "all",
            "det_fix_reset_every": 4,
            "short_circuit_failed_pre_audit": True,
        },
        "audit": {
            "forbid_repo_edits": True,
            "required_artifacts": ["verdict.json"],
            "require_review_anchors": True,
            "enforce_capability_parity": True,
            "defense_audit_on_kill": True,
            "defense_witness_cmd": ["python3", "-c", "print('ok')"],
            "defense_monitor_enabled": True,
        },
        "steal": {"enabled": True, "create_tickets": True, "max_concurrent": 3},
        "watchdog": {"enabled": True, "soft_stall_s": 120.0, "poll_s": 8.0, "max_nudges": 2, "check_fast_worker": True},
        "hw_park": {"enabled": True, "base_fw_priority": 2, "max_park_cycles": 5},
        "failover": {
            "enabled": True,
            "default_cooldown_s": 900.0,
            "peers": {"frontier": [{"provider": "agy", "model": "gemini-4-neon-xhigh"}]},
        },
        "tickets": {"enabled": True, "tickets_dir": ".tickets", "sync_status": True, "sync_notes": True, "auto_close": False},
        "holdout_vault": {
            "vault_dir": str(vault_dir),
            "key_env": "TEST_HOLDOUT_KEY",
            "partition": "holdout",
            "reuse_budget": {"n_items": 400, "eps": 0.15, "max_promotions": 3, "delta": 0.05},
        },
        "lanes": [
            {
                "id": "L0",
                "name": "primary",
                "nodes": ["A", "B"],
                "fork_from": fork_uuid,
                "reviewer": {"provider": "claude", "model": "fable", "mode": "read-only"},
            }
        ],
        "nodes": [
            {"id": "A", "lane": "L0", "priority": 30, "prompt_text": prompt_secret, "tickets": ["fs-t1"], "fresh_confirm": True},
            {"id": "B", "lane": "L0", "priority": 10, "prompt_text": "do B", "hard_deps": ["A"], "wait_review_of": ["A"]},
        ],
    }
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    assert cli.main(["validate", str(mpath), "--json"]) == 0
    raw_out = capsys.readouterr().out
    assert prompt_secret not in raw_out
    data = json.loads(raw_out)

    # All 16 DagSpec sections + backward-compatible keys
    required_keys = {
        "valid", "name", "repo_dir", "run_dir", "roles", "fix_with", "lanes", "nodes",
        "topological_order", "cold_start_savings", "survey", "role_skills", "concurrency",
        "audit", "steal", "steal_enabled", "watchdog", "hw_park", "board", "templates",
        "defense_audit", "tickets", "tickets_sync", "failover", "holdout_vault", "reuse_budget",
        "provenance",
    }
    assert required_keys.issubset(set(data.keys()))
    assert data["valid"] is True
    assert data["fix_with"] == "fixer"
    assert set(data["roles"].keys()) == {"planner", "executor", "reviewer", "fixer", "stealer"}
    assert data["roles"]["executor"]["provider"] == "codex"
    assert data["lanes"][0]["fork_from"] == fork_uuid
    assert data["lanes"][0]["role_overrides"] == ["reviewer"]
    assert len(data["nodes"]) == 2
    assert data["nodes"][0]["fw_priority"] == 2
    assert data["nodes"][1]["fw_priority"] == 22
    assert data["nodes"][0]["prompt_source"] == "inline"
    assert data["concurrency"]["fix_reset_every"] == 2
    assert data["concurrency"]["fix_reset_scope"] == "all"
    assert data["concurrency"]["det_fix_reset_every"] == 4
    assert data["concurrency"]["short_circuit_failed_pre_audit"] is True
    assert data["audit"]["require_review_anchors"] is True
    assert data["audit"]["defense_witness_cmd_configured"] is True
    assert data["steal"]["create_tickets"] is True and data["steal"]["max_concurrent"] == 3
    assert data["watchdog"]["enabled"] is True and data["watchdog"]["soft_stall_s"] == 120.0
    assert data["hw_park"]["base_fw_priority"] == 2 and data["hw_park"]["max_park_cycles"] == 5
    assert data["failover"]["default_cooldown_s"] == 900.0
    assert data["failover"]["peer_tiers"] == ["frontier"]
    assert data["tickets"]["writes_enabled"] is True and data["tickets"]["tickets_dir"] == ".tickets"
    assert data["holdout_vault"]["key_source"] == "env:TEST_HOLDOUT_KEY"
    assert data["reuse_budget"]["max_promotions"] == 3
    assert data["reuse_budget"]["certified_budget"]["certified_max_queries"] > 0
    assert data["board"]["channels"]["lanes"] == ["#lane:L0"]
    assert data["board"]["isolation"]["confirm_zero_board"] is True
    assert data["templates"]["plan_path"] is not None
    assert len(data["templates"]["add_dirs"]) == 1


def test_planted_privacy_negative_control_no_home_or_secret_leaks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planted negative control: raw $HOME paths, secrets, prompts, and transcripts NEVER leak across all 4 surfaces."""
    home_str = str(Path.home().resolve())
    planted_home_run = f"{home_str}/secret/run"
    planted_home_key = f"{home_str}/secret/vault.key"
    planted_sk = "sk-live-PlantedSecretToken987654"
    planted_ghp = "ghp_PlantedGitHubSecret123456"
    planted_bearer = "PlantedBearerSecretValue777"
    planted_prompt = "PLANTED_PROMPT_SECRET_DO_NOT_LEAK_XYZ"
    planted_transcript = "PLANTED_TRANSCRIPT_SECRET_DO_NOT_LEAK_ABC"

    # Direct unit test of redact_home_paths preserving file: prefix (no false Windows drive corruption!).
    assert redact_home_paths(f"file:{planted_home_key}") == "file:$HOME/secret/vault.key"
    assert home_str not in redact_home_paths(f"path={planted_home_run} Bearer {planted_bearer} {planted_sk}")
    assert planted_sk not in redact_home_paths(f"token={planted_sk}")

    # 1. validate --json with planted home paths, secrets, and prompt_text (--no-file-check avoids touching $HOME)
    val_manifest = {
        "name": f"dag-for-{home_str}/secret/proj",
        "repo_dir": f"{home_str}/secret/repo",
        "run_dir": planted_home_run,
        "plan_path": f"{home_str}/secret/plan.md",
        "add_dirs": [f"{home_str}/secret/extra"],
        "models": {
            "executor": {"provider": "codex", "model": "gpt-6.3-astra", "binary": f"{home_str}/bin/codex"},
            "reviewer": {"provider": "claude", "model": "fable", "mode": "read-only"},
        },
        "audit": {
            "verify_cmd": ["python3", f"{home_str}/secret/check.py", f"--token={planted_sk}"],
            "defense_calibration_path": f"{home_str}/secret/cal.json",
        },
        "holdout_vault": {
            "vault_dir": f"{home_str}/secret/vault",
            "key_file": planted_home_key,
        },
        "lanes": [{"id": "L0", "name": f"lane-{home_str}/secret", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "title": f"title {home_str}/secret", "prompt_text": planted_prompt}],
    }
    mpath = tmp_path / "planted_val.json"
    mpath.write_text(json.dumps(val_manifest), encoding="utf-8")
    assert cli.main(["validate", str(mpath), "--no-file-check", "--json"]) == 0
    val_out = capsys.readouterr().out
    for marker in (home_str, planted_sk, planted_prompt):
        assert marker not in val_out, f"Leaked {marker!r} into validate --json!"
    val_parsed = json.loads(val_out)
    assert val_parsed["run_dir"] == "$HOME/secret/run"
    assert val_parsed["holdout_vault"]["key_source"] == "file:$HOME/secret/vault.key"

    # 2. status --json, status.md, and STATE.md with planted home paths, secrets, and transcript files
    spec = load_dag_spec(
        {
            "name": f"run-{home_str}/secret/dag",
            "repo_dir": str(tmp_path),
            "run_dir": str(tmp_path / "run_priv"),
            "models": {
                "executor": {"provider": "codex", "model": "gpt-6.3-astra"},
                "reviewer": {"provider": "agy", "model": "flash", "mode": "read-only"},
            },
            "lanes": [{"id": "L0", "nodes": ["A"]}],
            "nodes": [{"id": "A", "lane": "L0", "prompt_text": planted_prompt}],
        },
        base_dir=tmp_path,
    )
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    (spec.run_dir / "transcripts").mkdir(exist_ok=True)
    (spec.run_dir / "transcripts" / "A.jsonl").write_text(planted_transcript + "\n", encoding="utf-8")
    store.write_exec(
        "A",
        ExecTag.WAITING_HW,
        f"Failed at {planted_home_run} with {planted_sk} and {planted_ghp} Bearer {planted_bearer}",
        {"lane": "L0", "waiting_hw": True, "hw_jobs": [f"job-{home_str}/secret"]},
        render=False,
    )
    (store.beacons_dir / "failover_state.json").write_text(
        json.dumps(
            {
                "total_failovers": 1,
                "cooldowns": {f"codex:{home_str}/secret": {"until": 9e12, "reason": f"Bearer {planted_bearer}"}},
                "sticky_lanes": {},
                "events": [{"error_excerpt": f"secret {planted_sk} at {planted_home_run}"}],
            }
        ),
        encoding="utf-8",
    )
    store.render_status_md()
    store.render_state_md(stop_status="PAUSED", deliverability="WITHHELD")

    # Also test a synthetic home-prefixed store.run_dir in status --json via monkeypatch
    monkeypatch.setattr(store, "run_dir", Path(planted_home_run))
    cli._print_status_table(store, as_json=True)
    st_json_out = capsys.readouterr().out
    status_md_out = (tmp_path / "run_priv" / "status.md").read_text(encoding="utf-8")
    state_md_out = (tmp_path / "run_priv" / "STATE.md").read_text(encoding="utf-8")

    for surface_name, content in (
        ("status --json", st_json_out),
        ("status.md", status_md_out),
        ("STATE.md", state_md_out),
    ):
        for marker in (home_str, planted_sk, planted_ghp, planted_bearer, planted_prompt, planted_transcript):
            assert marker not in content, f"Leaked {marker!r} into {surface_name}!"
    assert json.loads(st_json_out)["run_dir"] == "$HOME/secret/run"


def test_cli_to_skill_md_parity_regression() -> None:
    """Deliverable 6: programmatic parity guard locking cli.py subcommands & flags against both SKILL.md files."""
    pkg_root = Path(__file__).resolve().parents[1]
    fa_skill = (pkg_root / "skills" / "fast-agent" / "SKILL.md").read_text(encoding="utf-8")
    ko_skill = (pkg_root / "skills" / "fast-agent-kickoff" / "SKILL.md").read_text(encoding="utf-8")

    ap = cli.build_parser()
    root_flags = {opt for a in ap._actions for opt in a.option_strings if opt not in ("-h", "--help")}
    sub_action = next(a for a in ap._actions if isinstance(a, argparse._SubParsersAction))
    top_subs: dict[str, argparse.ArgumentParser] = dict(sub_action.choices)
    assert len(top_subs) >= 16

    leaf_flags: dict[str, set[str]] = {}
    for top_name, sp in sorted(top_subs.items()):
        nested = [a for a in sp._actions if isinstance(a, argparse._SubParsersAction)]
        if nested:
            for sub_name, nsp in sorted(nested[0].choices.items()):
                leaf_flags[f"{top_name} {sub_name}"] = {
                    opt for a in nsp._actions for opt in a.option_strings if opt not in ("-h", "--help")
                }
        else:
            leaf_flags[top_name] = {
                opt for a in sp._actions for opt in a.option_strings if opt not in ("-h", "--help")
            }

    # 1. All root flags and all subcommand flags appear in fast-agent/SKILL.md
    for flag in sorted(root_flags):
        assert flag in fa_skill, f"Root flag {flag!r} missing from fast-agent/SKILL.md"
    for cmd_name, flags in sorted(leaf_flags.items()):
        assert re.search(rf"`{re.escape(cmd_name)}(?:\s|`)", fa_skill), (
            f"Leaf subcommand {cmd_name!r} missing from fast-agent/SKILL.md CLI Reference"
        )
        # Verify per-row flag parity in the CLI Reference table so newly added flags cannot hide behind another command.
        row_matches = [
            ln for ln in fa_skill.splitlines() if ln.startswith(f"| `{cmd_name}")
        ]
        assert row_matches, f"Missing CLI Reference table row for {cmd_name!r} in fast-agent/SKILL.md"
        row_text = row_matches[0]
        missing_row_flags = sorted(f for f in flags if not re.search(rf"`{re.escape(f)}`", row_text))
        assert not missing_row_flags, f"{cmd_name!r} missing flags in SKILL.md row: {missing_row_flags}"

    # 2. All top-level subcommands appear in fast-agent-kickoff/SKILL.md
    missing_ko = [name for name in sorted(top_subs) if not re.search(rf"\b{re.escape(name)}\b", ko_skill)]
    assert not missing_ko, f"Top-level subcommands missing from fast-agent-kickoff/SKILL.md: {missing_ko}"

    # 3. Zero personal home path leaks in either SKILL.md
    home_str = str(Path.home().resolve())
    for label, txt in (("fast-agent/SKILL.md", fa_skill), ("fast-agent-kickoff/SKILL.md", ko_skill)):
        assert home_str not in txt, f"Raw home path leaked in {label}"


def test_bare_import_latency_and_pure_stdlib_invariant() -> None:
    """Hard invariants 1 & 2: bare `python3 -S` import latency < 10 ms and zero non-stdlib runtime imports."""
    pkg_src = str(Path(__file__).resolve().parents[1] / "src")
    probe = (
        "import json, sys, time\n"
        f"sys.path.insert(0, {pkg_src!r})\n"
        "t0 = time.perf_counter()\n"
        "import fast_agent\n"
        "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "import fast_agent.beacons, fast_agent.cli, fast_agent.models, fast_agent.runner\n"
        "stdlib = sys.stdlib_module_names | set(sys.builtin_module_names) | {'fast_agent', '__main__', 'builtins'}\n"
        "non_stdlib = sorted(m for m in sys.modules if m.split('.')[0] not in stdlib and not m.startswith('_frozen_'))\n"
        "print(json.dumps({'dt_ms': round(dt_ms, 3), 'non_stdlib': non_stdlib}))\n"
    )
    proc = subprocess.run([sys.executable, "-S", "-c", probe], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout)
    assert res["non_stdlib"] == [], f"Non-stdlib modules imported: {res['non_stdlib']}"
    assert res["dt_ms"] < 10.0, f"Bare import took {res['dt_ms']} ms (>= 10 ms)"


# ------------------------------------------------------------------ Blind-Review P1 & P2 Regression Guards


def test_p1_1_parked_hw_jobs_skips_consumed_last_and_non_role_files(tmp_path: Path) -> None:
    """P1-1: consumed `.hw_wait/*/*.last.json`, dotfiles, and non-parkable role files never appear as parked jobs."""
    spec = load_dag_spec(
        _minimal_manifest(tmp_path, run_name="run_p1_1", nodes=[{"id": "N1", "lane": "L0", "prompt_text": "do N1"}]),
        base_dir=tmp_path,
    )
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    wait_dir = store.beacons_dir / ".hw_wait" / store.run_id / "N1"
    record_hw_wait_jobs(wait_dir / "exec.json", [{"job_id": "fw-live-exec", "label": "N1-exec"}])
    record_hw_wait_jobs(wait_dir / "exec.last.json", [{"job_id": "fw-consumed-last", "label": "N1-last"}])
    record_hw_wait_jobs(wait_dir / ".tmp.json", [{"job_id": "fw-dot-temp", "label": "N1-tmp"}])
    record_hw_wait_jobs(wait_dir / "review.json", [{"job_id": "fw-non-parkable-role", "label": "N1-rev"}])

    parked = store.parked_hw_jobs()
    assert parked == [{"node": "N1", "role": "exec", "job_id": "fw-live-exec"}]

    store.render_state_md(stop_status="RUNNING", deliverability="WITHHELD")
    state_md = store.state_md_path.read_text(encoding="utf-8")
    assert "fw-live-exec" in state_md
    assert "fw-consumed-last" not in state_md
    assert "fw-dot-temp" not in state_md
    assert "fw-non-parkable-role" not in state_md


def test_p1_2_waiting_hw_reports_running_while_live_and_paused_when_detached(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-2: WAITING_HW reports RUNNING when runner is live or sibling is RUNNING, and PAUSED only when detached."""
    spec = load_dag_spec(
        _minimal_manifest(
            tmp_path,
            run_name="run_p1_2",
            nodes=[
                {"id": "N1", "lane": "L0", "prompt_text": "do N1", "review_enabled": False},
                {"id": "N2", "lane": "L1", "prompt_text": "do N2", "review_enabled": False},
            ],
        ),
        base_dir=tmp_path,
    )
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.write_exec("N1", ExecTag.WAITING_HW, "parked on GPU", {"lane": "L0", "waiting_hw": True, "hw_jobs": ["fw-1"]}, render=False)
    store.write_exec("N2", ExecTag.PROCEED, "done", {"lane": "L1"}, render=False)

    # Live runner + WAITING_HW (no pause sentinel) -> RUNNING / WITHHELD (matches render_status_md / STATE.md)
    lock = store.acquire_runner_lock()
    try:
        assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
        st_live = json.loads(capsys.readouterr().out)
        assert st_live["stop_status"] == "RUNNING"
        assert st_live["deliverability"] == "WITHHELD"
    finally:
        store.release_runner_lock(lock)

    # Detached runner + sibling RUNNING -> still RUNNING
    store.write_exec("N2", ExecTag.RUNNING, "running", {"lane": "L1"}, render=False)
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_sib = json.loads(capsys.readouterr().out)
    assert st_sib["stop_status"] == "RUNNING"
    assert st_sib["deliverability"] == "WITHHELD"

    # Detached runner + no RUNNING nodes + N1 WAITING_HW -> PAUSED / WITHHELD
    store.write_exec("N2", ExecTag.PROCEED, "done", {"lane": "L1"}, render=False)
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_det = json.loads(capsys.readouterr().out)
    assert st_det["stop_status"] == "PAUSED"
    assert st_det["deliverability"] == "WITHHELD"


def test_p1_3_invalidation_matches_run_summary_hard_deps_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-3: soft_dep and PROCEED->PROCEED invalidations do not flip status --json from CONVERGED to BOUNDED_STOP."""
    spec = load_dag_spec(
        _minimal_manifest(
            tmp_path,
            run_name="run_p1_3",
            nodes=[
                {"id": "A", "lane": "L0", "prompt_text": "do A", "review_enabled": False},
                {"id": "B", "lane": "L1", "prompt_text": "do B", "soft_deps": ["A"], "review_enabled": False},
                {"id": "C", "lane": "L0", "prompt_text": "do C", "hard_deps": ["A"], "review_enabled": False},
            ],
        ),
        base_dir=tmp_path,
    )
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)

    # Case 1: soft_dep upstream KILL with upstream_invalidated_by on B, hard_dep C skipped -> CONVERGED
    store.write_exec("A", ExecTag.KILL, "killed", {"lane": "L0"}, render=False)
    store.write_exec("B", ExecTag.PROCEED, "adapted", {"lane": "L1"}, render=False)
    store.write_exec("C", ExecTag.SKIPPED_UPSTREAM_KILL, "skipped", {"lane": "L0"}, render=False)
    store.flag_downstream_invalidation("A", ExecTag.PROCEED, ExecTag.KILL)
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_soft = json.loads(capsys.readouterr().out)
    assert st_soft["stop_status"] == "LOCAL_CONVERGENCE"
    assert st_soft["deliverability"] == "CONVERGED"

    # Case 2: hard_dep A PROCEED -> PROCEED fix invalidation on C -> still CONVERGED (A is PROCEED!)
    store.write_exec("A", ExecTag.PROCEED, "fixed proceed", {"lane": "L0"}, render=False)
    store.write_exec(
        "C",
        ExecTag.PROCEED,
        "ok",
        {"lane": "L0", "upstream_invalidated_by": [{"upstream": "A", "old_tag": "PROCEED", "new_tag": "PROCEED"}]},
        render=False,
    )
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_p2p = json.loads(capsys.readouterr().out)
    assert st_p2p["stop_status"] == "LOCAL_CONVERGENCE"
    assert st_p2p["deliverability"] == "CONVERGED"

    # Case 3: true hard_dep mismatch (A=KILL while C=PROCEED) -> BOUNDED_STOP
    store.write_exec("A", ExecTag.KILL, "killed", {"lane": "L0"}, render=False)
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_hard_bad = json.loads(capsys.readouterr().out)
    assert st_hard_bad["stop_status"] == "BOUNDED_STOP"
    assert st_hard_bad["deliverability"] == "QUALIFIED_PARTIAL"  # B is still a trustworthy soft-dep PROCEED


def test_p1_4_and_p2_3_corrupt_beacon_json_never_crashes_status_or_counts_str_chars(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-4 & P2-3: malformed round/blocker types in beacon JSON fail safely without TypeError/ValueError."""
    spec = load_dag_spec(
        _minimal_manifest(tmp_path, run_name="run_corrupt", nodes=[{"id": "N1", "lane": "L0", "prompt_text": "do N1"}]),
        base_dir=tmp_path,
    )
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.write_exec("N1", ExecTag.PROCEED, "ok", {"lane": "L0"}, render=False)
    store.write_review(
        "N1",
        ReviewTag.NEEDS_FIX,
        "bad types",
        {
            "lane": "L0",
            "pre_audit_short_circuit": True,
            "p0_blockers": "not-a-list-string",
            "critical_errors": 42,
            "p1_findings": True,
            "major_gaps": ["real-p1-gap"],
        },
        render=False,
    )
    for bad_round in ("corrupt-round", True, {"nested": 1}, -5):
        store.write_fix("N1", FixTag.FIXED, "bad round", {"lane": "L0", "round": bad_round}, render=False)
        store.write_recheck("N1", ReviewTag.NEEDS_FIX, "bad rck round", {"lane": "L0", "round": bad_round, "p0_blockers": "str", "major_gaps": ["real-p1-gap"]}, render=False)
        assert store.is_review_short_circuited("N1") is True
        fs = store.read_fix_state("N1")
        assert fs.review_short_circuited is True
        assert len(store.snapshot_rows()) == 1
        store.render_status_md()
        assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
        st = json.loads(capsys.readouterr().out)
        assert st["p0_open"] == 0
        assert st["p1_open"] == 1


def test_p1_5_validate_json_omits_raw_verify_cmd_and_peer_extra_args_two_token_secrets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-5: two-token opaque CLI secrets in audit.verify_cmd and failover.peers.*.extra_args never leak."""
    opaque_verify_secret = "OPAQUE_TWO_TOKEN_SECRET_VERIFY_999123"
    opaque_peer_secret = "OPAQUE_TWO_TOKEN_SECRET_PEER_888456"
    manifest = {
        "name": "p1-5-two-token-secret",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {"executor": {"provider": "codex", "model": "gpt-6.3-astra"}},
        "audit": {
            "verify_cmd": ["python3", "check.py", "--api-key", opaque_verify_secret],
        },
        "failover": {
            "enabled": True,
            "peers": {
                "frontier": [
                    {
                        "provider": "agy",
                        "model": "gemini-4-neon-xhigh",
                        "extra_args": ["--auth-secret", opaque_peer_secret],
                    }
                ]
            },
        },
        "lanes": [{"id": "L0", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "do A", "review_enabled": False}],
    }
    mpath = tmp_path / "dag_p1_5.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    assert cli.main(["validate", str(mpath), "--no-file-check", "--json"]) == 0
    raw = capsys.readouterr().out
    assert opaque_verify_secret not in raw
    assert opaque_peer_secret not in raw
    data = json.loads(raw)
    assert data["audit"]["verify_cmd_configured"] is True
    assert data["audit"]["verify_cmd_argc"] == 4
    assert "verify_cmd" not in data["audit"]
    peer_proj = data["failover"]["peers"]["frontier"][0]
    assert peer_proj["extra_args_count"] == 2
    assert "extra_args" not in peer_proj


def test_p1_6_cli_stop_and_pause_preserve_dag_name_run_id_and_holdout_in_state_md(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-6: CLI stop/pause/clear_pause using BeaconStore(run_dir) preserve DAG name, run_id, and Holdout line."""
    m = _minimal_manifest(tmp_path, run_name="opaque_dir_name")
    m["name"] = "custom-canonical-dag-name"
    spec = load_dag_spec(m, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    expected_run_id = store.run_id
    holdout_payload = {
        "partition": "holdout",
        "unexposed": 250,
        "exposed": 4,
        "queries_spent": 2,
        "max_queries": 20,
        "remaining_queries": 18,
        "promotions_spent": 1,
        "max_promotions": 3,
        "remaining_promotions": 2,
        "status": "OK",
    }
    store.save_holdout_status(holdout_payload)
    store.set_holdout_tallies(holdout_payload)
    store.render_state_md(stop_status="RUNNING", deliverability="WITHHELD")

    for argv in (
        ["pause", str(spec.run_dir), "--lane", "L0"],
        ["stop", str(spec.run_dir)],
        ["stop", str(spec.run_dir), "--clear"],
    ):
        assert cli.main(argv) == 0
        capsys.readouterr()
        state_md = store.state_md_path.read_text(encoding="utf-8")
        status_md = store.status_md_path.read_text(encoding="utf-8")
        assert "`custom-canonical-dag-name`" in state_md
        assert "`custom-canonical-dag-name`" in status_md
        assert f"(run `{expected_run_id}`)" in state_md
        assert "(run `init`)" not in state_md
        assert "- Holdout:" in state_md
        assert "`unexposed=250`" in state_md
        assert "`queries=2/20`" in state_md


def test_p2_1_p2_2_and_p2_4_crashed_verification_defense_counts_parity_and_cooldown_redaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P2-1, P2-2, P2-4: pending review/confirm never falsely converges; defense_counts matches RunSummary; cooldown keys redacted."""
    from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult
    from fast_agent.runner import DagRunner

    # P2-1a: Crashed run with review_enabled=True, exec=PROCEED, review=WAITING_EXEC -> BOUNDED_STOP / WITHHELD
    m_rev = _minimal_manifest(
        tmp_path,
        run_name="run_p2_1a",
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "do A", "review_enabled": True}],
    )
    spec_rev = load_dag_spec(m_rev, base_dir=tmp_path)
    st_rev = BeaconStore(spec_rev.run_dir, spec=spec_rev)
    st_rev.initialize(spec_rev)
    st_rev.write_exec("A", ExecTag.PROCEED, "ok", {"lane": "L0"}, render=False)
    # Review stays WAITING_EXEC (simulating runner crash right after exec finished).
    assert cli.main(["status", str(spec_rev.run_dir), "--json"]) == 0
    doc_rev = json.loads(capsys.readouterr().out)
    assert doc_rev["stop_status"] == "BOUNDED_STOP"
    assert doc_rev["deliverability"] == "WITHHELD"

    # P2-1b: Crashed run with fresh_confirm_gates=True on gate node A (confirm="-") -> BOUNDED_STOP (not CONVERGED)
    m_cfm = _minimal_manifest(
        tmp_path,
        run_name="run_p2_1b",
        nodes=[
            {"id": "A", "lane": "L0", "prompt_text": "do A", "review_enabled": True},
            {"id": "B", "lane": "L0", "prompt_text": "do B", "hard_deps": ["A"], "wait_review_of": ["A"], "review_enabled": True},
        ],
    )
    m_cfm["concurrency"] = {"fresh_confirm_gates": True}
    spec_cfm = load_dag_spec(m_cfm, base_dir=tmp_path)
    st_cfm = BeaconStore(spec_cfm.run_dir, spec=spec_cfm)
    st_cfm.initialize(spec_cfm)
    for nid in ("A", "B"):
        st_cfm.write_exec(nid, ExecTag.PROCEED, "ok", {"lane": "L0"}, render=False)
        st_cfm.write_review(nid, ReviewTag.PASS, "pass", {"lane": "L0"}, render=False)
        st_cfm.write_fix(nid, FixTag.NO_FIX_NEEDED, "ok", {"lane": "L0"}, render=False)
    # A is a wait_review_of gate target under fresh_confirm_gates=True, so missing confirm MUST not converge!
    assert cli.main(["status", str(spec_cfm.run_dir), "--json"]) == 0
    doc_cfm = json.loads(capsys.readouterr().out)
    assert doc_cfm["stop_status"] == "BOUNDED_STOP"
    assert doc_cfm["deliverability"] == "QUALIFIED_PARTIAL"  # B passed; A still lacks gated confirm

    # P2-1c: DagRunner._review_unresolved strictly preserves _needs_fresh_confirm(node) semantics
    m_nc = _minimal_manifest(
        tmp_path,
        run_name="run_p2_1c",
        nodes=[{"id": "A", "lane": "L0", "prompt_text": "do A", "review_enabled": True, "fresh_confirm": False}],
    )
    spec_nc = load_dag_spec(m_nc, base_dir=tmp_path)
    runner_nc = DagRunner(spec_nc, backend=MockProviderBackend())
    runner_nc.store.initialize(spec_nc)
    runner_nc.store.write_review("A", ReviewTag.PASS, "ok", {"lane": "L0"}, render=False)
    runner_nc.store.write_confirm("A", ReviewTag.NEEDS_FIX, "stray confirm", {"lane": "L0"}, render=False)
    assert runner_nc._review_unresolved("A") is False

    # P2-2: defense_counts in status --json matches RunSummary.defense_counts identically while STATE.md hides "-"
    m_def = _minimal_manifest(
        tmp_path,
        run_name="run_p2_2",
        nodes=[
            {"id": "N1", "lane": "L0", "prompt_text": "do N1", "review_enabled": False},
            {"id": "N2", "lane": "L1", "prompt_text": "do N2", "review_enabled": False},
        ],
    )
    m_def["audit"] = {"forbid_repo_edits": False, "defense_audit_on_kill": True}

    def _def_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            tag = "KILL" if req.node_id == "N1" else "PROCEED"
            (req.node_dir / "verdict.json").write_text(
                json.dumps({"node_id": req.node_id, "tag": tag, "summary": tag, "hard_invariants_ok": True, "negative_controls_passed": True}),
                encoding="utf-8",
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id=f"s-{req.node_id}", final_text=tag)
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-def",
            final_text='```json\n{"node_id":"N1","round":"defense_audit","verdict":"DEFECTIVE_SPEC","defect_class":"harness_bug","summary":"bug","inspection_anchors":["verdict.json"]}\n```',
        )

    spec_def = load_dag_spec(m_def, base_dir=tmp_path)
    summary = DagRunner(spec_def, backend=MockProviderBackend(_def_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert cli.main(["status", str(spec_def.run_dir), "--json"]) == 0
    st_def = json.loads(capsys.readouterr().out)
    assert st_def["defense_counts"] == summary.defense_counts == {"DEFECTIVE_SPEC": 1, "-": 1}
    state_def = (spec_def.run_dir / "STATE.md").read_text(encoding="utf-8")
    assert "Defense: `{'DEFECTIVE_SPEC': 1}`" in state_def

    # P2-4: human status table redacts $HOME paths inside failover cooldown keys
    home_str = str(Path.home().resolve())
    (spec_def.run_dir / "beacons" / "failover_state.json").write_text(
        json.dumps(
            {
                "total_failovers": 1,
                "cooldowns": {f"codex:{home_str}/secret/model": {"until": 9e12}},
                "sticky_lanes": {},
                "events": [],
            }
        ),
        encoding="utf-8",
    )
    assert cli.main(["status", str(spec_def.run_dir)]) == 0
    tbl_out = capsys.readouterr().out
    assert home_str not in tbl_out
    assert "$HOME/secret/model" in tbl_out

