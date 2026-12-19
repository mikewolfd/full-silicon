"""Unit, integration, and E2E tests for scoped board (#1), stall watchdog (#2), and variants/holdout (#4)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from fast_agent.beacons import BeaconStore, atomic_write_text
from fast_agent.board import BoardStore, allowed_channels, format_board_delta
from fast_agent.models import ExecTag, load_dag_spec
from fast_agent.providers import MockProviderBackend, ProviderBackend, ProviderRequest, ProviderResult, ProcessTracker
from fast_agent.runner import DagRunner
from fast_agent.tournament import SealedHoldoutVault, anonymize_snapshots, expand_variant_manifest, promote_winner
from fast_agent.watchdog import StallAction, StallWatchdog, WatchdogConfig


# ------------------------------------------------------------------ #1 Board unit + integration + E2E


def test_board_epistemic_channel_isolation_and_cursors(tmp_path: Path) -> None:
    board = BoardStore(tmp_path)
    p1 = board.post(lane="L0", node="E01", role="exec", channel="#shared", text="M5 cache path found", kind="DISCOVERY")
    p2 = board.post(lane="L0", node="E01", role="exec", channel="#lane:L0", text="L0 private note")
    p3 = board.post(lane="L0", node="E01", role="review", channel="#review", text="Reviewer secret note")
    p4 = board.post(lane="L0", node="X__a", role="exec", channel="#variant:a", text="Variant A secret", variant_id="a")
    p5 = board.post(lane="L0", node="S", role="holdout", channel="#holdout", text="Holdout fixture note")
    assert [p.id for p in (p1, p2, p3, p4, p5)] == [1, 2, 3, 4, 5]

    # Write-side ACL: exec may not post into #review or #holdout.
    with pytest.raises(PermissionError):
        board.post(lane="L0", node="E01", role="exec", channel="#review", text="forged review")
    with pytest.raises(PermissionError):
        board.post(lane="L0", node="E01", role="exec", channel="#holdout", text="forged holdout")

    # Blind reviewer NEVER sees #shared, #lane:L0, #variant:a, or #holdout.
    rev_posts = board.read_delta("L0", "review")
    assert [p.id for p in rev_posts] == [3]
    assert board.read_delta("L0", "review") == []  # cursor advanced

    # Executor on L1 sees #shared only (not #lane:L0, not #review, not #holdout).
    l1_posts = board.read_delta("L1", "exec")
    assert [p.id for p in l1_posts] == [1]

    # Variant B sees #shared only, never sibling #variant:a.
    assert "#variant:a" not in allowed_channels("L0", "exec", variant_id="b")
    vb_posts = board.read_delta("L0", "exec", variant_id="b")
    assert [p.id for p in vb_posts] == [1]

    # Invalid channel name rejected.
    with pytest.raises(ValueError):
        board.post(lane="L0", node="E01", role="exec", channel="no-hash", text="bad")


def test_board_urgent_interrupt_mid_turn_auto_resumes_same_session(tmp_path: Path) -> None:
    """An urgent `#shared` post interrupts an in-flight turn and auto-resumes it with the post injected."""
    run_dir = tmp_path / "run"
    manifest = {
        "name": "board-interrupt-test",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {"executor": {"provider": "codex", "model": "gpt-6.3-astra", "warm_resume": True, "max_retries": 0}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "do A", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    seen_prompts: list[str] = []
    seen_resumes: list[str | None] = []

    class InterruptibleBackend(ProviderBackend):
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, req: ProviderRequest, tracker: ProcessTracker, *, should_pause=None) -> ProviderResult:
            self.calls += 1
            seen_prompts.append(req.prompt_text)
            seen_resumes.append(req.resume_session)
            if self.calls == 1:
                # Simulate another lane posting an urgent discovery while A is mid-turn.
                BoardStore(run_dir).post(
                    lane="L1", node="B", role="exec", channel="#shared",
                    text="Use /private/tmp for M5 staging", kind="DISCOVERY", interrupt=True,
                )
                assert should_pause is not None and should_pause() is True
                return ProviderResult(rc=-2, elapsed_s=0.02, paused=True, session_id="sid-A-1")
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "A", "tag": "PROCEED", "summary": "used discovery", "hard_invariants_ok": True, "negative_controls_passed": True}),
            )
            return ProviderResult(rc=0, elapsed_s=0.02, session_id="sid-A-1", final_text="ok")

    runner = DagRunner(spec, backend=InterruptibleBackend(), poll_interval_s=0.02, retry_backoff_base_s=0.01)
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert len(seen_prompts) == 2
    assert seen_resumes == [None, "sid-A-1"]  # resumed exact same session
    assert "Use /private/tmp for M5 staging" in seen_prompts[1]
    assert "[URGENT]" in format_board_delta(BoardStore(run_dir).list_posts())


def test_e2e_cli_board_post_and_tail_subprocess(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    p1 = subprocess.run(
        [
            sys.executable, "-m", "fast_agent.cli", "board", "post", str(run_dir),
            "--channel", "#shared", "--lane", "L0", "--node", "E02", "--kind", "DISCOVERY",
            "--text", "p95=12ms", "--interrupt", "--json",
        ],
        capture_output=True, text=True, check=True, env=env,
    )
    posted = json.loads(p1.stdout)
    assert posted["id"] == 1 and posted["interrupt"] is True and posted["channel"] == "#shared"

    p2 = subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "board", "tail", str(run_dir), "--channel", "#shared", "--json"],
        capture_output=True, text=True, check=True, env=env,
    )
    items = json.loads(p2.stdout)
    assert len(items) == 1 and items[0]["text"] == "p95=12ms"


# ------------------------------------------------------------------ #2 Watchdog unit + integration


def test_watchdog_dual_signal_suppression_nudge_and_abort(tmp_path: Path) -> None:
    now = [0.0]
    hw_alive = [True]
    log_file = tmp_path / "exec.log"
    log_file.write_text("start\n", encoding="utf-8")

    wd = StallWatchdog(
        WatchdogConfig(enabled=True, soft_stall_s=10.0, poll_s=1.0, max_nudges=1, check_fast_worker=True),
        liveness_probe=lambda owner: hw_alive[0],
        clock=lambda: now[0],
    )
    wd.register("A:exec", log_file=log_file, owner="owner-1")

    # Hardware job is alive -> suppresses stall even past soft_stall_s.
    now[0] = 15.0
    assert wd.poll_once() == []
    assert wd.action_for("A:exec")[0] == StallAction.NONE

    # Log growth resets timer even when hardware is idle.
    hw_alive[0] = False
    now[0] = 20.0
    log_file.write_text("start\nmore output\n", encoding="utf-8")
    assert wd.poll_once() == []

    # Silent for >= 10s with no active hardware job -> NUDGE (1/1).
    now[0] = 31.0
    transitions = wd.poll_once()
    assert len(transitions) == 1 and transitions[0][1] == StallAction.NUDGE
    assert wd.nudge_count("A:exec") == 1

    # Re-register after nudge with nudges=1; stalls again -> ABORT.
    wd.register("A:exec", log_file=log_file, owner="owner-1", nudges=1)
    now[0] = 45.0
    transitions2 = wd.poll_once()
    assert len(transitions2) == 1 and transitions2[0][1] == StallAction.ABORT


def test_watchdog_integration_nudges_then_aborts_wedged_turn(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    manifest = {
        "name": "watchdog-abort-test",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {"executor": {"provider": "codex", "model": "gpt-6.3-astra", "warm_resume": True, "max_retries": 0}},
        "watchdog": {"enabled": True, "soft_stall_s": 0.12, "poll_s": 0.03, "max_nudges": 1, "check_fast_worker": False},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "wedged", "review_enabled": False, "timeout_s": 30}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    calls = [0]

    class WedgedBackend(ProviderBackend):
        def invoke(self, req: ProviderRequest, tracker: ProcessTracker, *, should_pause=None) -> ProviderResult:
            calls[0] += 1
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if should_pause is not None and should_pause():
                    return ProviderResult(rc=-2, elapsed_s=0.15, paused=True, session_id="sid-wedged")
                time.sleep(0.02)
            return ProviderResult(rc=0, elapsed_s=5.0, session_id="sid-wedged")

    runner = DagRunner(spec, backend=WedgedBackend(), poll_interval_s=0.02, retry_backoff_base_s=0.01)
    summary = runner.run(install_signals=False)
    assert calls[0] == 2  # Turn 1 nudged -> Turn 2 aborted cleanly well before 30s timeout!
    assert summary.ok is False
    assert BeaconStore(run_dir).read_exec_tag("A") == ExecTag.ERROR


# ------------------------------------------------------------------ #4 Tournament & sealed holdout unit + integration


def test_sealed_holdout_vault_tamper_detection_and_exposure_tracking(tmp_path: Path) -> None:
    vault = SealedHoldoutVault(tmp_path / "vault")
    vault.seal("case1.json", b'{"expected": 42}', partition="holdout")
    vault.seal("reserve1.json", b'{"expected": 99}', partition="reserve")
    assert vault.unseal("case1.json") == b'{"expected": 42}'
    assert vault.unexposed_fixtures(partition="reserve") == ["reserve1.json"]

    # Grade a passing snapshot vs failing snapshot without leaking sealed diagnostics unless requested.
    snap_ok = tmp_path / "snap-ok"
    snap_ok.mkdir()
    (snap_ok / "ans.txt").write_text("42", encoding="utf-8")
    grade_cmd = [
        sys.executable, "-c",
        "import json, pathlib, sys; exp=json.loads(pathlib.Path(sys.argv[1]).read_text())['expected']; "
        "got=int(pathlib.Path(sys.argv[2], 'ans.txt').read_text()); sys.exit(0 if got == exp else 1)",
        "{{FIXTURE_PATH}}", "{{SNAP_DIR}}",
    ]
    score_ok = vault.grade_snapshot(snap_id="snap-ok", snap_dir=snap_ok, fixture_name="case1.json", grade_cmd=grade_cmd)
    assert score_ok.passed is True and score_ok.exposed is False

    snap_bad = tmp_path / "snap-bad"
    snap_bad.mkdir()
    (snap_bad / "ans.txt").write_text("0", encoding="utf-8")
    score_bad = vault.grade_snapshot(
        snap_id="snap-bad", snap_dir=snap_bad, fixture_name="case1.json", grade_cmd=grade_cmd, expose_on_fail=True
    )
    assert score_bad.passed is False and score_bad.exposed is True
    assert vault.unexposed_fixtures(partition="holdout") == []
    assert vault.unexposed_fixtures(partition="reserve") == ["reserve1.json"]  # reserve remains unexposed

    # Flip 1 byte in sealed file -> HMAC tamper check fails closed!
    sealed_file = tmp_path / "vault" / "reserve1.json.sealed"
    raw = bytearray(sealed_file.read_bytes())
    raw[0] ^= 0xFF
    sealed_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="HMAC tamper"):
        vault.unseal("reserve1.json")


def test_variant_expansion_anonymization_and_tournament_dag_e2e(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    vault = SealedHoldoutVault(tmp_path / "sealed_vault")
    vault.seal("check.txt", b"winner_token=BETA_OK", partition="holdout")

    raw_manifest = {
        "name": "tournament-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {"executor": {"provider": "mock", "max_retries": 0}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["X", "D"]}],
        "nodes": [
            {
                "id": "X",
                "lane": "L0",
                "prompt_text": "solve X",
                "review_enabled": False,
                "variants": [
                    {"id": "alpha", "prior": "Minimal clean-room design"},
                    {"id": "beta", "prior": "Generalized design"},
                ],
                "adjudicate_prompt": "grade anonymized snapshots and promote winner",
            },
            {"id": "D", "lane": "L0", "prompt_text": "consume X", "hard_deps": ["X"], "review_enabled": False},
        ],
    }
    expanded = expand_variant_manifest(raw_manifest)
    node_ids = [n["id"] for n in expanded["nodes"]]
    assert {"X__alpha", "X__beta", "X", "D"} == set(node_ids)

    spec = load_dag_spec(raw_manifest, base_dir=tmp_path)

    def _handler(req: ProviderRequest) -> ProviderResult:
        if req.node_id == "X__alpha":
            atomic_write_text(req.node_dir / "out.txt", "winner_token=ALPHA_BAD")
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "X__alpha", "tag": "PROCEED", "summary": "alpha", "hard_invariants_ok": True, "negative_controls_passed": True}))
        elif req.node_id == "X__beta":
            atomic_write_text(req.node_dir / "out.txt", "winner_token=BETA_OK")
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "X__beta", "tag": "PROCEED", "summary": "beta", "hard_invariants_ok": True, "negative_controls_passed": True}))
        elif req.node_id == "X":
            snaps = anonymize_snapshots(run_dir, ["X__alpha", "X__beta"], req.node_dir / "snaps")
            grade_cmd = [
                sys.executable, "-c",
                "import pathlib, sys; sys.exit(0 if pathlib.Path(sys.argv[1]).read_text() == pathlib.Path(sys.argv[2], 'out.txt').read_text() else 1)",
                "{{FIXTURE_PATH}}", "{{SNAP_DIR}}",
            ]
            winner_vid = None
            for snap_id, vid in snaps.items():
                sc = vault.grade_snapshot(snap_id=snap_id, snap_dir=req.node_dir / "snaps" / snap_id, fixture_name="check.txt", grade_cmd=grade_cmd)
                if sc.passed:
                    winner_vid = vid
            assert winner_vid == "X__beta"
            promote_winner(run_dir, "X", winner_vid)
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "X", "tag": "PROCEED", "summary": "promoted X__beta", "hard_invariants_ok": True, "negative_controls_passed": True}))
        else:
            # Downstream D transparently reads promoted canonical X/out.txt!
            assert (run_dir / "X" / "out.txt").read_text(encoding="utf-8") == "winner_token=BETA_OK"
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "D", "tag": "PROCEED", "summary": "consumed X", "hard_invariants_ok": True, "negative_controls_passed": True}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id=f"s-{req.lane_id}", final_text="ok")

    runner = DagRunner(spec, backend=MockProviderBackend(_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01)
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert summary.exec_counts.get("PROCEED") == 4
    winner_meta = json.loads((run_dir / "X" / "tournament_winner.json").read_text(encoding="utf-8"))
    assert winner_meta["winner_variant_id"] == "X__beta"


def test_blind_review_regressions_probe_schema_nonces_and_variant_kill_resilience(tmp_path: Path) -> None:
    from fast_agent.watchdog import default_fast_worker_liveness_probe

    # 1. Real fast-worker JSON schema nests owner under job["spec"]["owner"] and uses --limit 10000.
    fake_fw = tmp_path / "fake-fw"
    fake_fw.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "assert '--limit' in sys.argv and '10000' in sys.argv\n"
        "print(json.dumps({'running': True, 'jobs': [{'state': 'running', 'idle_s': 5.0, 'spec': {'owner': 'fa-own-1'}}]}))\n",
        encoding="utf-8",
    )
    fake_fw.chmod(0o755)
    assert default_fast_worker_liveness_probe("fa-own-1", fw_bin=fake_fw, soft_stall_s=60.0) is True
    assert default_fast_worker_liveness_probe("other-owner", fw_bin=fake_fw, soft_stall_s=60.0) is False
    stopped_fw = tmp_path / "fake-fw-stopped"
    stopped_fw.write_text(
        f"#!{sys.executable}\nimport json\nprint(json.dumps({{'running': False, 'jobs': [{{'state': 'running', 'spec': {{'owner': 'fa-own-1'}}}}]}}))\n",
        encoding="utf-8",
    )
    stopped_fw.chmod(0o755)
    assert default_fast_worker_liveness_probe("fa-own-1", fw_bin=stopped_fw, soft_stall_s=60.0) is False

    # 2. Unique nonces prevent two-time pad reuse across identical plaintexts.
    vault = SealedHoldoutVault(tmp_path / "vault2")
    vault.seal("a.txt", b"identical-secret", partition="holdout")
    vault.seal("b.txt", b"identical-secret", partition="reserve")
    assert (tmp_path / "vault2" / "a.txt.sealed").read_bytes() != (tmp_path / "vault2" / "b.txt.sealed").read_bytes()

    # 3. Variant expansion with prompt_file + omitted lanes + surviving a KILLed sibling variant.
    pfile = tmp_path / "base.md"
    pfile.write_text("Base task body", encoding="utf-8")
    raw = {
        "name": "partial-kill-tournament",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_pk"),
        "models": {"executor": {"provider": "mock", "max_retries": 0}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "nodes": [
            {
                "id": "T",
                "prompt_file": "base.md",
                "review_enabled": False,
                "variants": [{"id": "a", "prior": "Prior A"}, {"id": "b", "prior": "Prior B"}],
            }
        ],
    }
    spec = load_dag_spec(raw, base_dir=tmp_path)
    assert "Prior A" in (spec.node_by_id["T__a"].prompt_text or "")
    assert "Base task body" in (spec.node_by_id["T__a"].prompt_text or "")
    assert "T__a" in spec.node_by_id["T"].soft_deps  # soft_deps so one KILL doesn't abort tournament

    def _handler(req: ProviderRequest) -> ProviderResult:
        if req.node_id == "T__a":
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "T__a", "tag": "KILL", "summary": "alpha dead"}))
        elif req.node_id == "T__b":
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "T__b", "tag": "PROCEED", "summary": "beta alive", "hard_invariants_ok": True, "negative_controls_passed": True}))
        else:
            snaps = anonymize_snapshots(tmp_path / "run_pk", ["T__b"], req.node_dir / "snaps")
            snap_id = next(iter(snaps))
            # Anonymized verdict.json must not leak "T__b".
            v_anon = json.loads((req.node_dir / "snaps" / snap_id / "verdict.json").read_text(encoding="utf-8"))
            assert v_anon["node_id"] == snap_id
            promote_winner(tmp_path / "run_pk", "T", "T__b")
            v_prom = json.loads((tmp_path / "run_pk" / "T" / "verdict.json").read_text(encoding="utf-8"))
            assert v_prom["node_id"] == "T"
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s", final_text="ok")

    summary = DagRunner(spec, backend=MockProviderBackend(_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert summary.ok is True
    assert BeaconStore(tmp_path / "run_pk").read_exec_tag("T") == ExecTag.PROCEED


def test_async_agent_backend_skips_watchdog_nudge_and_watchdog_tracks_dir_and_label(tmp_path: Path) -> None:
    import asyncio
    from fast_agent.models import ProviderKind
    from fast_agent.watchdog import default_fast_worker_liveness_probe
    from fast_agent.workflow_bridge import AsyncAgentBackend, run_dag_in_workflow

    # 1. Watchdog suppresses stall on node_dir activity and unowned node_id label fallback.
    now = [0.0]
    log_file = tmp_path / "exec.log"
    log_file.write_text("start\n", encoding="utf-8")
    act_dir = tmp_path / "node_a"
    act_dir.mkdir()
    wd = StallWatchdog(
        WatchdogConfig(enabled=True, soft_stall_s=10.0, poll_s=1.0, max_nudges=1, check_fast_worker=False),
        clock=lambda: now[0],
    )
    wd.register("E11:exec", log_file=log_file, owner="own-1", activity_dir=act_dir, node_id="E11")
    now[0] = 12.0
    (act_dir / "partial.ndjson").write_text("row1\n", encoding="utf-8")
    assert wd.poll_once() == []  # activity_dir write reset stall timer even though log_file was flat!
    now[0] = 25.0
    assert len(wd.poll_once()) == 1  # now genuinely silent -> NUDGE

    fake_fw = tmp_path / "fake-fw-label"
    fake_fw.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "print(json.dumps({'running': True, 'jobs': ["
        "{'state': 'running', 'spec': {'owner': '', 'label': 'E11-m5'}},"
        "{'state': 'running', 'spec': {'owner': 'other-owner', 'label': 'E12-m4'}}"
        "]}))\n",
        encoding="utf-8",
    )
    fake_fw.chmod(0o755)
    # Unowned label match works for E11, does not prefix-collide with E1, and never steals another owner's job.
    assert default_fast_worker_liveness_probe("own-1", node_id="E11", fw_bin=fake_fw, soft_stall_s=60.0) is True
    assert default_fast_worker_liveness_probe("own-1", node_id="E1", fw_bin=fake_fw, soft_stall_s=60.0) is False
    assert default_fast_worker_liveness_probe("own-1", node_id="E12", fw_bin=fake_fw, soft_stall_s=60.0) is False

    # 2. run_dag_in_workflow with watchdog enabled does NOT false-abort a slow non-streaming AsyncAgentBackend turn
    #    and injects FAST_WORKER_OWNER into the exec prompt.
    rdir = tmp_path / "run_wf_wd"
    mpath = tmp_path / "dag_wf_wd.json"
    mpath.write_text(
        json.dumps(
            {
                "name": "wf-watchdog-test",
                "repo_dir": str(tmp_path),
                "run_dir": str(rdir),
                "models": {"executor": {"provider": "agy", "model": "inherit", "warm_resume": True, "max_retries": 0}},
                "watchdog": {"enabled": True, "soft_stall_s": 0.08, "poll_s": 0.02, "max_nudges": 1, "check_fast_worker": False},
                "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
                "lanes": [{"id": "L0", "nodes": ["A"]}],
                "nodes": [{"id": "A", "lane": "L0", "prompt_text": "slow native turn", "review_enabled": False, "timeout_s": 10}],
            }
        ),
        encoding="utf-8",
    )
    seen_prompts: list[str] = []
    created_handles = [0]

    def _agent_factory(**kwargs):
        created_handles[0] += 1
        hid = created_handles[0]

        class _H:
            conversation_id = f"cid-{hid}"

            async def __call__(self, prompt: str, schema: dict):
                seen_prompts.append(prompt)
                await asyncio.sleep(0.28)  # > 3x soft_stall_s!
                atomic_write_text(
                    rdir / "A" / "verdict.json",
                    json.dumps({"node_id": "A", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}),
                )
                return "done"

        return _H()

    summary = asyncio.run(run_dag_in_workflow(mpath, agent_factory=_agent_factory, poll_interval_s=0.02, retry_backoff_base_s=0.01))
    assert summary.ok is True
    assert len(seen_prompts) == 1
    assert "FAST_WORKER_OWNER=" in seen_prompts[0]
    ev_text = (rdir / "events.jsonl").read_text(encoding="utf-8")
    assert "WATCHDOG_NUDGE" not in ev_text and "WATCHDOG_ABORT" not in ev_text

    # 3. Handle eviction on timeout so subsequent turns never deadlock on a busy cancelled host handle.
    async def _check_eviction() -> None:
        loop = asyncio.get_running_loop()
        ids: list[int] = []

        def _slow_factory(**kwargs):
            idx = len(ids) + 1
            ids.append(idx)

            class _SlowH:
                conversation_id = f"slow-{idx}"

                async def __call__(self, prompt: str, schema: dict):
                    if idx == 1:
                        await asyncio.sleep(5.0)
                    return "recovered"

            return _SlowH()

        be = AsyncAgentBackend(_slow_factory, loop=loop, poll_s=0.02)
        assert be.supports_mid_turn_nudge(ProviderKind.AGY) is False
        spec = load_dag_spec(mpath)
        req1 = ProviderRequest(
            node_id="A", lane_id="L0", role="exec", role_config=spec.executor,
            repo_dir=tmp_path, run_dir=rdir, node_dir=rdir / "A", prompt_text="t1",
            log_file=tmp_path / "ev1.log", timeout_s=1,
        )
        res1 = await asyncio.to_thread(be.invoke, req1, ProcessTracker())
        assert res1.timed_out is True
        req2 = ProviderRequest(
            node_id="A", lane_id="L0", role="exec", role_config=spec.executor,
            repo_dir=tmp_path, run_dir=rdir, node_dir=rdir / "A", prompt_text="t2",
            log_file=tmp_path / "ev2.log", timeout_s=5,
        )
        res2 = await asyncio.to_thread(be.invoke, req2, ProcessTracker())
        assert res2.rc == 0 and res2.final_text == "recovered"
        assert ids == [1, 2]  # Evicted timed-out handle #1 and spawned fresh handle #2!

    asyncio.run(_check_eviction())


def test_watchdog_server_time_idle_batching_and_owner_status_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Watchdog computes idle from server_time/last_output_at, batches polls, and hw falls back cleanly."""
    from fast_agent import hw
    from fast_agent.watchdog import default_fast_worker_liveness_probe

    # 1. Real fast-worker JSON (no idle_s key): computes idle from server_time - last_output_at / started_at.
    fake_fw = tmp_path / "fake-fw-real-schema"
    count_file = tmp_path / "poll_calls.txt"
    fake_fw.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"p = pathlib.Path({str(count_file)!r})\n"
        "p.write_text((p.read_text() if p.exists() else '') + '1\\n')\n"
        "print(json.dumps({\n"
        "  'running': True,\n"
        "  'server_time': 1000.0,\n"
        "  'jobs': [\n"
        "    {'state': 'running', 'last_output_at': 980.0, 'started_at': 500.0, 'paused': False, 'spec': {'owner': 'own-fresh'}},\n"
        "    {'state': 'running', 'last_output_at': 700.0, 'started_at': 500.0, 'paused': False, 'spec': {'owner': 'own-hung'}},\n"
        "    {'state': 'running', 'last_output_at': None, 'started_at': 700.0, 'paused': False, 'spec': {'owner': 'own-silent-start'}},\n"
        "    {'state': 'running', 'last_output_at': 100.0, 'started_at': 50.0, 'paused': True, 'spec': {'owner': 'own-paused'}},\n"
        "    {'state': 'running', 'last_output_at': None, 'started_at': 100.0, 'paused': False, 'phase': 'quiescing', 'spec': {'owner': 'own-quiescing'}},\n"
        "    {'state': 'running', 'last_output_at': 700.0, 'started_at': 500.0, 'paused': False, 'paused_sec': 260.0, 'spec': {'owner': 'own-resumed'}},\n"
        "    {'state': 'queued', 'last_output_at': None, 'started_at': None, 'paused': False, 'spec': {'owner': 'own-queued'}},\n"
        "  ],\n"
        "}))\n",
        encoding="utf-8",
    )
    fake_fw.chmod(0o755)

    assert default_fast_worker_liveness_probe("own-fresh", fw_bin=fake_fw, soft_stall_s=60.0) is True
    assert default_fast_worker_liveness_probe("own-hung", fw_bin=fake_fw, soft_stall_s=60.0) is False
    assert default_fast_worker_liveness_probe("own-silent-start", fw_bin=fake_fw, soft_stall_s=60.0) is False
    assert default_fast_worker_liveness_probe("own-paused", fw_bin=fake_fw, soft_stall_s=60.0) is True
    assert default_fast_worker_liveness_probe("own-quiescing", fw_bin=fake_fw, soft_stall_s=60.0) is True
    assert default_fast_worker_liveness_probe("own-resumed", fw_bin=fake_fw, soft_stall_s=60.0) is True
    assert default_fast_worker_liveness_probe("own-queued", fw_bin=fake_fw, soft_stall_s=60.0) is True

    # 2. StallWatchdog.poll_once() fetches fast-worker status at most ONCE across multiple quiet turns.
    count_file.unlink(missing_ok=True)
    monkeypatch.setattr("fast_agent.watchdog.resolve_fast_worker_bin", lambda _repo: fake_fw)
    now = [0.0]
    wd = StallWatchdog(
        WatchdogConfig(enabled=True, soft_stall_s=60.0, poll_s=1.0, max_nudges=1, check_fast_worker=True),
        repo_dir=tmp_path,
        clock=lambda: now[0],
    )
    for idx, own in enumerate(("own-fresh", "own-queued", "own-paused", "own-quiescing", "own-resumed", "own-hung", "own-missing")):
        lf = tmp_path / f"turn_{idx}.log"
        lf.write_text("init\n", encoding="utf-8")
        wd.register(f"N{idx}:exec", log_file=lf, owner=own, node_id=f"N{idx}")

    now[0] = 65.0
    transitions = wd.poll_once()
    assert len(count_file.read_text(encoding="utf-8").splitlines()) == 1
    nudged_keys = {k for k, action, _ in transitions if action == StallAction.NUDGE}
    assert nudged_keys == {"N5:exec", "N6:exec"}

    # 2b. Monkeypatching public default_fast_worker_liveness_probe is still honored by poll_once().
    patched_calls: list[str] = []
    monkeypatch.setattr(
        "fast_agent.watchdog.default_fast_worker_liveness_probe",
        lambda own, **kw: (patched_calls.append(own) or True),
    )
    wd2 = StallWatchdog(
        WatchdogConfig(enabled=True, soft_stall_s=10.0, poll_s=1.0, max_nudges=1, check_fast_worker=True),
        repo_dir=tmp_path,
        clock=lambda: now[0],
    )
    lf_p = tmp_path / "patched.log"
    lf_p.write_text("init\n", encoding="utf-8")
    wd2.register("P0:exec", log_file=lf_p, owner="own-patched", node_id="P0")
    now[0] = 80.0
    assert wd2.poll_once() == []
    assert patched_calls == ["own-patched"]

    # 3. list_active_owner_jobs and reconcile_jobs pass --owner, preserve --limit 10000, and fall back cleanly.
    seen_cmds: list[list[str]] = []
    cancelled_ids: set[str] = set()

    def _legacy_cmd(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if "--owner" in cmd:
            return hw.subprocess.CompletedProcess(
                cmd, 2, stdout="", stderr="error: unrecognized arguments: --owner"
            )
        if cmd[1] == "cancel":
            cancelled_ids.add(cmd[2])
            return hw.subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "job-states":
            return hw.subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "jobs": [{"job_id": jid, "state": "cancelled"} for jid in cmd if jid.startswith("job-")],
                        "missing": [],
                    }
                ),
                stderr="",
            )
        all_jobs = [
            {"job_id": "job-1", "state": "running", "spec": {"owner": "own-1", "label": "lbl", "profile": "cpu"}},
            {"job_id": "job-2", "state": "running", "spec": {"owner": "own-other", "label": "other", "profile": "cpu"}},
        ]
        return hw.subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                {
                    "running": True,
                    "jobs": [j for j in all_jobs if j["job_id"] not in cancelled_ids],
                }
            ),
            stderr="",
        )

    monkeypatch.setattr(hw, "resolve_fast_worker_bin", lambda _repo: tmp_path / "fast-worker")
    monkeypatch.setattr(hw, "run_capture_in_group", _legacy_cmd)
    active = hw.list_active_owner_jobs(tmp_path, "own-1")
    assert active is not None and [j["job_id"] for j in active] == ["job-1"]
    assert any("--owner" in c and "--limit" in c and "10000" in c for c in seen_cmds)
    assert any("--owner" not in c and c[1] == "status" and "10000" in c for c in seen_cmds)

    # Single-owner reconcile_jobs: tries --owner, falls back on rc=2, cancels job-1, confirms via job-states.
    seen_cmds.clear()
    rec_single = hw.reconcile_jobs(tmp_path, {"own-1"}, "unit-test")
    assert rec_single == ["job-1"]
    assert any(c[1] == "status" and "--owner" in c for c in seen_cmds)
    assert any(c[1] == "job-states" for c in seen_cmds)

    # Multi-owner reconcile_jobs omits --owner, and non-2 errors still raise CalledProcessError.
    seen_cmds.clear()
    cancelled_ids.clear()
    rec_multi = hw.reconcile_jobs(tmp_path, {"own-1", "own-other"}, "unit-test-multi")
    assert rec_multi == ["job-1", "job-2"]
    assert all("--owner" not in c for c in seen_cmds if c[1] == "status")

    monkeypatch.setattr(
        hw,
        "run_capture_in_group",
        lambda cmd, **kw: hw.subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom"),
    )
    with pytest.raises(hw.subprocess.CalledProcessError):
        hw.reconcile_jobs(tmp_path, {"own-1"}, "fail-check")
