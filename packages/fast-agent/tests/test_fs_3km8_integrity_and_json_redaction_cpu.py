"""Pure-CPU regression tests for fs-3km8: summary-to-disk integrity parity & sibling CLI JSON redaction."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import pytest

from fast_agent import cli
from fast_agent.beacons import BeaconStore, redact_home_paths, redact_telemetry_value
from fast_agent.models import (
    DagValidationError,
    Deliverability,
    ExecTag,
    FixTag,
    ReviewTag,
    StopStatus,
    load_dag_spec,
)
from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult
from fast_agent.runner import DagRunner, RunSummary
from fast_agent.tournament import SealedHoldoutVault


def _basic_manifest(
    tmp_path: Path,
    *,
    run_name: str = "run",
    repo_dir: Path | None = None,
    nodes: list[dict[str, Any]] | None = None,
    audit: dict[str, Any] | None = None,
    holdout_vault: dict[str, Any] | None = None,
    steal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    node_list = nodes or [
        {"id": "N1", "lane": "L0", "prompt_text": "Execute N1", "review_enabled": False},
    ]
    by_lane: dict[str, list[str]] = {}
    for item in node_list:
        by_lane.setdefault(str(item["lane"]), []).append(str(item["id"]))
    doc: dict[str, Any] = {
        "name": f"fs-3km8-{run_name}",
        "repo_dir": str(repo_dir or tmp_path),
        "run_dir": str(tmp_path / run_name),
        "models": {
            "executor": {"provider": "codex", "model": "gpt-6.3-astra"},
            "reviewer": {"provider": "claude", "model": "fable", "mode": "read-only"},
        },
        "audit": audit if audit is not None else {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": lid, "name": f"lane-{lid}", "nodes": nids} for lid, nids in by_lane.items()],
        "nodes": node_list,
    }
    if holdout_vault is not None:
        doc["holdout_vault"] = holdout_vault
    if steal is not None:
        doc["steal"] = steal
    return doc


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "README.md").write_text("# test repo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "init",
        ],
        cwd=repo,
        check=True,
    )


def _write_proceed_verdict(node_dir: Path, node_id: str) -> None:
    node_dir.mkdir(parents=True, exist_ok=True)
    (node_dir / "verdict.json").write_text(
        json.dumps(
            {
                "node_id": node_id,
                "tag": "PROCEED",
                "summary": f"{node_id} passed cleanly",
                "hard_invariants_ok": True,
                "negative_controls_passed": True,
            }
        ),
        encoding="utf-8",
    )


# ------------------------------------------------------------------ Repro 1: Summary-time holdout integrity parity


def test_repro1_summary_time_holdout_tamper_persists_for_status_json_parity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Repro 1: summary-time h1.bin.sealed tamper persists integrity_ok=False so RunSummary == compute_run_health == status --json."""
    repo = tmp_path / "repo_repro1"
    repo.mkdir()
    vdir = tmp_path / "vault_repro1"
    vault = SealedHoldoutVault(vdir)
    vault.seal("h1.bin", b"sealed-ground-truth-bytes", partition="holdout")
    sealed_file = vdir / "h1.bin.sealed"
    assert sealed_file.is_file()

    manifest = _basic_manifest(
        tmp_path,
        run_name="run_repro1",
        repo_dir=repo,
        holdout_vault={"vault_dir": str(vdir), "max_queries": 5},
    )

    def _tamper_mid_run(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            # Tamper the sealed fixture mid-run on a non-holdout node so failure is caught at _summary().
            sealed_file.write_bytes(b"TAMPERED_AFTER_PREFLIGHT")
            _write_proceed_verdict(req.node_dir, req.node_id)
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-r1", final_text="PROCEED")

    spec = load_dag_spec(manifest, base_dir=tmp_path)
    summary = DagRunner(
        spec, backend=MockProviderBackend(_tamper_mid_run), poll_interval_s=0.01, retry_backoff_base_s=0.01
    ).run(install_signals=False)

    assert summary.ok is False
    assert summary.stop_status == StopStatus.BOUNDED_STOP
    assert summary.deliverability == Deliverability.WITHHELD
    assert summary.holdout_status is not None
    assert summary.holdout_status["integrity_ok"] is False
    assert summary.holdout_status["status"] == "ERROR"

    # Disk beacons/holdout_status.json MUST be persisted with integrity_ok=False (never stuck at OK).
    hs_path = spec.run_dir / "beacons" / "holdout_status.json"
    assert hs_path.is_file()
    disk_hs = json.loads(hs_path.read_text(encoding="utf-8"))
    assert disk_hs["integrity_ok"] is False
    assert disk_hs["status"] == "ERROR"
    assert disk_hs.get("integrity_error")

    # Offline BeaconStore.compute_run_health() matches RunSummary identically.
    offline_store = BeaconStore(spec.run_dir)
    health = offline_store.compute_run_health()
    assert health["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert health["deliverability"] == Deliverability.WITHHELD.value

    # Offline CLI `fast-agent status --json` matches RunSummary identically.
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert st["deliverability"] == Deliverability.WITHHELD.value
    assert st["holdout_status"]["integrity_ok"] is False
    assert st["holdout_status"]["status"] == "ERROR"

    # STATE.md keeps Line-1 barrier, < 50 lines, and BOUNDED_STOP / WITHHELD.
    state_lines = (spec.run_dir / "STATE.md").read_text(encoding="utf-8").splitlines()
    assert len(state_lines) < 50
    assert state_lines[0].startswith("STOP — DO NOT READ:")
    assert "Stop: `BOUNDED_STOP` | Deliverability: `WITHHELD`" in "\n".join(state_lines)

    # Also verify status="TAMPER_HALT" (even without explicit integrity_ok field) triggers fail-closed parity.
    hs_path.write_text(json.dumps({"partition": "holdout", "status": "TAMPER_HALT"}), encoding="utf-8")
    health_th = BeaconStore(spec.run_dir).compute_run_health()
    assert health_th["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert health_th["deliverability"] == Deliverability.WITHHELD.value


# ------------------------------------------------------------------ Repro 2: Evidence / checkout _cleanup_failed parity


def test_repro2_cleanup_failed_persists_and_clears_on_clean_resummary_and_fresh_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Repro 2: _cleanup_failed=True persists run_integrity.json for status --json parity and clears cleanly."""
    repo = tmp_path / "repo_repro2"
    repo.mkdir()
    _init_git_repo(repo)

    manifest = _basic_manifest(
        tmp_path,
        run_name="run_repro2",
        repo_dir=repo,
        nodes=[{"id": "N1", "lane": "L0", "prompt_text": "do N1", "review_enabled": False}],
        audit={"forbid_repo_edits": True, "required_artifacts": ["verdict.json"]},
        steal={"enabled": True},
    )
    spec = load_dag_spec(manifest, base_dir=tmp_path)

    def _dirty_checkout_during_steal(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_proceed_verdict(req.node_dir, req.node_id)
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="PROCEED")
        # Advisory steal dirties the read-only checkout -> caught by _check_checkout() in _summary()!
        (repo / "README.md").write_text("# unauthorized edit during steal\n", encoding="utf-8")
        steal_dir = req.node_dir / "steal"
        steal_dir.mkdir(parents=True, exist_ok=True)
        (steal_dir / "steal.json").write_text(
            json.dumps({"node_id": req.node_id, "verdict": "RIND", "summary": "nothing to steal"}),
            encoding="utf-8",
        )
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-steal", final_text="RIND")

    runner = DagRunner(
        spec, backend=MockProviderBackend(_dirty_checkout_during_steal), poll_interval_s=0.01, retry_backoff_base_s=0.01
    )
    summary = runner.run(install_signals=False)

    assert summary.ok is False
    assert summary.stop_status == StopStatus.BOUNDED_STOP
    assert summary.deliverability == Deliverability.WITHHELD

    # beacons/run_integrity.json persisted atomically with cleanup_failed=True, run_id, and reason.
    ri_path = spec.run_dir / "beacons" / "run_integrity.json"
    assert ri_path.is_file()
    ri_disk = json.loads(ri_path.read_text(encoding="utf-8"))
    assert ri_disk["cleanup_failed"] is True
    assert ri_disk["run_id"] == runner.store.run_id
    assert "checkout" in ri_disk["reason"].lower()

    # Offline compute_run_health() and CLI `status --json` match RunSummary identically.
    health = BeaconStore(spec.run_dir).compute_run_health()
    assert health["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert health["deliverability"] == Deliverability.WITHHELD.value

    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert st["deliverability"] == Deliverability.WITHHELD.value
    assert st["run_integrity"]["cleanup_failed"] is True

    # STATE.md stays < 50 lines with Line-1 barrier and Integrity alert.
    state_lines = (spec.run_dir / "STATE.md").read_text(encoding="utf-8").splitlines()
    assert len(state_lines) < 50
    assert state_lines[0].startswith("STOP — DO NOT READ:")
    assert any("cleanup_failed=true" in ln for ln in state_lines)

    # Path A: Clean re-summary (after restoring checkout & running resume=True) clears run_integrity.json!
    (repo / "README.md").write_text("# test repo\n", encoding="utf-8")
    runner_resumed = DagRunner(
        spec, backend=MockProviderBackend(), poll_interval_s=0.01, retry_backoff_base_s=0.01
    )
    summary_resumed = runner_resumed.run(resume=True, install_signals=False)
    assert summary_resumed.ok is True
    assert summary_resumed.stop_status == StopStatus.LOCAL_CONVERGENCE
    assert summary_resumed.deliverability == Deliverability.CONVERGED
    assert not ri_path.exists()

    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_clean = json.loads(capsys.readouterr().out)
    assert st_clean["stop_status"] == StopStatus.LOCAL_CONVERGENCE.value
    assert st_clean["deliverability"] == Deliverability.CONVERGED.value
    assert "run_integrity" not in st_clean

    # Path B: Re-trigger _cleanup_failed (tampered evidence) then start a fresh run (resume=False) -> archives & clears!
    (spec.run_dir / "N1" / "verdict.json").write_text('{"tampered": true}\n', encoding="utf-8")
    runner_ev = DagRunner(spec, backend=MockProviderBackend(), poll_interval_s=0.01, retry_backoff_base_s=0.01)
    runner_ev.store._spec = spec
    runner_ev.store.run_id = runner.store.run_id
    ev_summary = runner_ev._summary(time.monotonic())
    assert ev_summary.stop_status == StopStatus.BOUNDED_STOP
    assert ev_summary.deliverability == Deliverability.WITHHELD
    assert ri_path.is_file()
    assert BeaconStore(spec.run_dir).compute_run_health()["stop_status"] == StopStatus.BOUNDED_STOP.value

    fresh_summary = DagRunner(
        spec, backend=MockProviderBackend(), poll_interval_s=0.01, retry_backoff_base_s=0.01
    ).run(resume=False, install_signals=False)
    assert fresh_summary.ok is True
    assert fresh_summary.stop_status == StopStatus.LOCAL_CONVERGENCE
    assert fresh_summary.deliverability == Deliverability.CONVERGED
    assert not ri_path.exists()

    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_fresh = json.loads(capsys.readouterr().out)
    assert st_fresh["stop_status"] == StopStatus.LOCAL_CONVERGENCE.value
    assert st_fresh["deliverability"] == Deliverability.CONVERGED.value
    assert "run_integrity" not in st_fresh


# ------------------------------------------------------------------ Repro 3: .worker-cleanup-pending sentinel


def test_repro3_worker_cleanup_pending_prevents_converged_in_status_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Repro 3: beacons/.worker-cleanup-pending sentinel ensures status --json NEVER reports CONVERGED."""
    manifest = _basic_manifest(
        tmp_path,
        run_name="run_repro3",
        nodes=[{"id": "N1", "lane": "L0", "prompt_text": "do N1", "review_enabled": True}],
    )
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.write_exec("N1", ExecTag.PROCEED, "ok", {"lane": "L0"}, render=False)
    store.write_review("N1", ReviewTag.PASS, "pass", {"lane": "L0"}, render=False)
    store.write_fix("N1", FixTag.NO_FIX_NEEDED, "ok", {"lane": "L0"}, render=False)

    # Sanity baseline: clean converged without sentinel.
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_ok = json.loads(capsys.readouterr().out)
    assert st_ok["stop_status"] == StopStatus.LOCAL_CONVERGENCE.value
    assert st_ok["deliverability"] == Deliverability.CONVERGED.value

    # Touch .worker-cleanup-pending WITHOUT run_integrity.json -> MUST downgrade to BOUNDED_STOP / WITHHELD!
    store.cleanup_pending.touch()
    assert not store.run_integrity_path.exists()

    health = BeaconStore(spec.run_dir).compute_run_health()
    assert health["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert health["deliverability"] == Deliverability.WITHHELD.value

    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_pend = json.loads(capsys.readouterr().out)
    assert st_pend["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert st_pend["deliverability"] == Deliverability.WITHHELD.value
    assert st_pend["deliverability"] != Deliverability.CONVERGED.value
    assert st_pend["run_integrity"]["cleanup_failed"] is True
    assert st_pend["run_integrity"]["worker_cleanup_pending"] is True

    # STATE.md reflects worker_cleanup_pending while staying < 50 lines with Line-1 barrier.
    store.render_state_md()
    state_lines = store.state_md_path.read_text(encoding="utf-8").splitlines()
    assert len(state_lines) < 50
    assert state_lines[0].startswith("STOP — DO NOT READ:")
    assert any("worker_cleanup_pending=true" in ln for ln in state_lines)

    # Removing sentinel restores clean convergence.
    store.cleanup_pending.unlink()
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_restored = json.loads(capsys.readouterr().out)
    assert st_restored["stop_status"] == StopStatus.LOCAL_CONVERGENCE.value
    assert st_restored["deliverability"] == Deliverability.CONVERGED.value


# ------------------------------------------------------------------ Repro 4: Planted privacy negative controls & NaN


def test_repro4_planted_negative_controls_redaction_and_nan_rejection_across_cli_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repro 4: planted $HOME, sk-*, ghp_*, Bearer, token=, two-token secrets, and NaN across sibling --json paths."""
    home_str = str(Path.home().resolve())
    planted_home = f"{home_str}/secret/path"
    planted_sk = "sk-live-secret123"
    planted_ghp = "ghp_secret123"
    planted_bearer_tok = "secret_tok"
    planted_kv_tok = "opaque_token_val_987"
    planted_two_tok_inline = "opaque_two_token_inline_654"
    planted_two_tok_argv = "opaque_two_token_argv_321"
    planted_all = (
        home_str,
        planted_sk,
        planted_ghp,
        planted_bearer_tok,
        planted_kv_tok,
        planted_two_tok_inline,
        planted_two_tok_argv,
    )
    poison_blob = (
        f"path={planted_home} {planted_sk} {planted_ghp} Bearer {planted_bearer_tok} "
        f"token={planted_kv_tok} --api-key {planted_two_tok_inline}"
    )

    # Direct unit check of redact_home_paths & redact_telemetry_value (preserving ML *_token keys & idempotence).
    red_str = redact_home_paths(poison_blob)
    for marker in (home_str, planted_sk, planted_ghp, planted_bearer_tok, planted_kv_tok, planted_two_tok_inline):
        assert marker not in red_str
    assert "$HOME/secret/path" in red_str
    assert redact_home_paths(red_str) == red_str  # idempotent
    assert redact_home_paths("eos_token=2 pad_token=0") == "eos_token=2 pad_token=0"

    red_argv = redact_telemetry_value(["python3", "check.py", "--api-key", planted_two_tok_argv, "--flag", "ok"])
    assert planted_two_tok_argv not in json.dumps(red_argv)
    assert red_argv == ["python3", "check.py", "--api-key", "<REDACTED>", "--flag", "ok"]

    # Build a real initialized DAG + run directory for CLI tests.
    manifest = _basic_manifest(
        tmp_path,
        run_name="run_repro4",
        nodes=[
            {"id": "A", "lane": "L0", "prompt_text": "do A", "review_enabled": False},
            {"id": "B", "lane": "L0", "prompt_text": "do B", "hard_deps": ["A"], "review_enabled": False},
        ],
    )
    mpath = tmp_path / "dag_repro4.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    spec = load_dag_spec(mpath)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.write_exec(
        "A",
        ExecTag.PROCEED,
        poison_blob,
        {
            "lane": "L0",
            "token": planted_kv_tok,
            "cmd": ["python3", "run.py", "--api-key", planted_two_tok_argv],
            "note": poison_blob,
        },
        render=False,
    )
    store.write_exec("B", ExecTag.PROCEED, "clean B", {"lane": "L0"}, render=False)

    # 1) `beacon get --json`: zero leaks + valid JSON structure + fail-closed on NaN.
    assert cli.main(["beacon", "get", str(spec.run_dir), "A", "--json"]) == 0
    bc_raw = capsys.readouterr().out
    for marker in planted_all:
        assert marker not in bc_raw, f"Leaked {marker!r} in beacon get --json"
    bc_doc = json.loads(bc_raw)
    assert bc_doc["node_id"] == "A"
    assert bc_doc["effective_tag"] == "PROCEED"
    assert bc_doc["data"]["token"] == "<REDACTED>"
    assert "$HOME/secret/path" in bc_doc["data"]["summary"]

    # Inject NaN into A.beacon.json -> beacon get --json MUST fail closed with zero stdout!
    a_beacon_json = spec.run_dir / "beacons" / "A.beacon.json"
    orig_a_json = a_beacon_json.read_text(encoding="utf-8")
    a_beacon_json.write_text('{"tag": "PROCEED", "score": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not JSON compliant|nan|NaN"):
        cli.main(["beacon", "get", str(spec.run_dir), "A", "--json"])
    assert capsys.readouterr().out == ""
    a_beacon_json.write_text(orig_a_json, encoding="utf-8")

    # 2) `pause --json`: redacts $HOME in run_dir & sentinel + fail-closed on NaN.
    synth_home_run = Path(f"{home_str}/secret/path/run_pause")
    orig_control_store = cli._control_store

    def _patched_pause_store(run_dir: str, **kwargs: Any) -> BeaconStore:
        st_obj = orig_control_store(run_dir, **kwargs)
        orig_req = st_obj.request_pause

        def _req_with_home(**pkw: Any) -> Path:
            orig_req(**pkw)
            st_obj.run_dir = synth_home_run
            return synth_home_run / "beacons" / "PAUSE_ALL"

        st_obj.request_pause = _req_with_home  # type: ignore[method-assign]
        return st_obj

    monkeypatch.setattr(cli, "_control_store", _patched_pause_store)
    assert cli.main(["pause", str(spec.run_dir), "--reason", poison_blob, "--json"]) == 0
    pause_raw = capsys.readouterr().out
    for marker in planted_all:
        assert marker not in pause_raw, f"Leaked {marker!r} in pause --json"
    pause_doc = json.loads(pause_raw)
    assert pause_doc["run_dir"] == "$HOME/secret/path/run_pause"
    assert pause_doc["sentinel"] == "$HOME/secret/path/run_pause/beacons/PAUSE_ALL"

    # Inject NaN into pause --json payload -> fails closed with zero stdout!
    def _patched_pause_nan(run_dir: str, **kwargs: Any) -> BeaconStore:
        st_obj = orig_control_store(run_dir, **kwargs)
        st_obj.live_runner_pid = lambda: float("nan")  # type: ignore[method-assign,assignment,return-value]
        return st_obj

    monkeypatch.setattr(cli, "_control_store", _patched_pause_nan)
    with pytest.raises(ValueError, match="not JSON compliant|nan|NaN"):
        cli.main(["pause", str(spec.run_dir), "--json"])
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(cli, "_control_store", orig_control_store)
    store.clear_pause()

    # 3) `rollback --json`: redacts $HOME + secrets in run_dir, guidance_path, reason + fail-closed on NaN.
    orig_rb = BeaconStore.rollback_closure

    def _rb_with_planted_home(self: BeaconStore, *a: Any, **kw: Any) -> dict[str, Any]:
        res = orig_rb(self, *a, **kw)
        res["run_dir"] = f"{home_str}/secret/path/run_rb"
        res["guidance_path"] = f"{home_str}/secret/path/run_rb/A/rollback_guidance.md"
        res["reason"] = poison_blob
        res["extra_argv"] = ["--api-key", planted_two_tok_argv]
        return res

    monkeypatch.setattr(BeaconStore, "rollback_closure", _rb_with_planted_home)
    assert (
        cli.main(
            [
                "rollback",
                str(spec.run_dir),
                "A",
                "--reason",
                poison_blob,
                "--guidance",
                poison_blob,
                "--dry-run",
                "--json",
            ]
        )
        == 0
    )
    rb_raw = capsys.readouterr().out
    for marker in planted_all:
        assert marker not in rb_raw, f"Leaked {marker!r} in rollback --json"
    rb_doc = json.loads(rb_raw)
    assert rb_doc["run_dir"] == "$HOME/secret/path/run_rb"
    assert rb_doc["guidance_path"] == "$HOME/secret/path/run_rb/A/rollback_guidance.md"
    assert rb_doc["extra_argv"] == ["--api-key", "<REDACTED>"]

    # Inject NaN into rollback --json payload -> fails closed with zero stdout!
    def _rb_with_nan(self: BeaconStore, *a: Any, **kw: Any) -> dict[str, Any]:
        res = orig_rb(self, *a, **kw)
        res["nan_metric"] = float("nan")
        return res

    monkeypatch.setattr(BeaconStore, "rollback_closure", _rb_with_nan)
    with pytest.raises(ValueError, match="not JSON compliant|nan|NaN"):
        cli.main(["rollback", str(spec.run_dir), "A", "--reason", "check nan", "--dry-run", "--json"])
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(BeaconStore, "rollback_closure", orig_rb)

    # 4) `run --json`: redacts $HOME + secrets in name, run_dir, failover, holdout_status + fail-closed on NaN.
    def _fake_run_with_leaks(self: DagRunner, **kw: Any) -> RunSummary:
        return RunSummary(
            name=f"dag-{poison_blob}",
            run_dir=Path(f"{home_str}/secret/path/run_out"),
            exec_counts={"PROCEED": 2},
            review_counts={"SKIPPED": 2},
            plan_counts={"SKIPPED": 2},
            steal_counts={"SKIPPED": 2},
            elapsed_s=0.12,
            stopped=False,
            paused=False,
            ok=True,
            stop_status=StopStatus.LOCAL_CONVERGENCE,
            deliverability=Deliverability.CONVERGED,
            provenance={"roles": {"executor": f"{home_str}/secret/path/bin"}},
            failover={
                "failover_count": 1,
                "active_cooldowns": {f"codex:{home_str}/secret/path": {"reason": poison_blob}},
                "recent_events": [{"cmd": ["--api-key", planted_two_tok_argv], "error": poison_blob}],
            },
            holdout_status={
                "vault_dir": f"{home_str}/secret/path/vault",
                "status": "OK",
                "integrity_ok": True,
                "message": poison_blob,
            },
        )

    orig_runner_run = DagRunner.run
    monkeypatch.setattr(DagRunner, "run", _fake_run_with_leaks)
    assert cli.main(["run", str(mpath), "--mock", "--json"]) == 0
    run_raw = capsys.readouterr().out
    for marker in planted_all:
        assert marker not in run_raw, f"Leaked {marker!r} in run --json"
    run_doc = json.loads(run_raw)
    assert run_doc["run_dir"] == "$HOME/secret/path/run_out"
    assert run_doc["holdout_status"]["vault_dir"] == "$HOME/secret/path/vault"
    assert run_doc["ok"] is True

    # Inject NaN into RunSummary -> `run --json` MUST fail closed with zero stdout!
    def _fake_run_with_nan(self: DagRunner, **kw: Any) -> RunSummary:
        return replace(_fake_run_with_leaks(self, **kw), elapsed_s=float("nan"))

    monkeypatch.setattr(DagRunner, "run", _fake_run_with_nan)
    with pytest.raises(ValueError, match="not JSON compliant|nan|NaN"):
        cli.main(["run", str(mpath), "--mock", "--json"])
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(DagRunner, "run", orig_runner_run)

    # 5) Sibling JSON commands (`board post/tail --json`, `lineage audit --json`) also redact leaks & enforce RFC-8259.
    assert (
        cli.main(
            [
                "board",
                "post",
                str(spec.run_dir),
                "--channel",
                "#shared",
                "--text",
                poison_blob,
                "--ref",
                planted_home,
                "--json",
            ]
        )
        == 0
    )
    bp_raw = capsys.readouterr().out
    for marker in (home_str, planted_sk, planted_ghp, planted_bearer_tok, planted_kv_tok, planted_two_tok_inline):
        assert marker not in bp_raw, f"Leaked {marker!r} in board post --json"
    assert "$HOME/secret/path" in bp_raw

    assert cli.main(["board", "tail", str(spec.run_dir), "--channel", "#shared", "--json"]) == 0
    bt_raw = capsys.readouterr().out
    for marker in (home_str, planted_sk, planted_ghp, planted_bearer_tok, planted_kv_tok, planted_two_tok_inline):
        assert marker not in bt_raw, f"Leaked {marker!r} in board tail --json"


# ------------------------------------------------------------------ Repro 5: Malformed / symlink / FIFO integrity files


def test_repro5_malformed_symlink_and_fifo_integrity_files_fail_closed_safely(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Repro 5: malformed JSON, NaN JSON, symlink, and FIFO at run_integrity.json / holdout_status.json fail closed without crashing."""
    manifest = _basic_manifest(
        tmp_path,
        run_name="run_repro5",
        nodes=[{"id": "N1", "lane": "L0", "prompt_text": "do N1", "review_enabled": False}],
    )
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.write_exec("N1", ExecTag.PROCEED, "ok", {"lane": "L0"}, render=False)

    ri_path = store.run_integrity_path
    hs_path = store.holdout_status_path
    decoy = tmp_path / "decoy.json"
    decoy.write_text(json.dumps({"cleanup_failed": False, "integrity_ok": True, "status": "OK"}), encoding="utf-8")

    # 1. Malformed JSON, non-dict JSON, non-bool cleanup_failed, and RFC-8259 NaN in beacons/run_integrity.json
    for bad_body in (
        "{not-valid-json",
        "[]",
        '{"cleanup_failed": "false"}',
        '{"cleanup_failed": false, "score": NaN}',
    ):
        ri_path.write_text(bad_body, encoding="utf-8")
        health = BeaconStore(spec.run_dir).compute_run_health()
        assert health["stop_status"] == StopStatus.BOUNDED_STOP.value
        assert health["deliverability"] == Deliverability.WITHHELD.value

        assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
        st = json.loads(capsys.readouterr().out)
        assert st["stop_status"] == StopStatus.BOUNDED_STOP.value
        assert st["deliverability"] == Deliverability.WITHHELD.value
        assert st["run_integrity"]["cleanup_failed"] is True
        assert st["run_integrity"]["corrupt"] is True

        # Human status table and STATE.md also degrade cleanly without crashing.
        assert cli.main(["status", str(spec.run_dir)]) == 0
        assert "Integrity:" in capsys.readouterr().out
        store.render_state_md()
        lines = store.state_md_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) < 50
        assert lines[0].startswith("STOP — DO NOT READ:")

    # 2. Symlink at beacons/run_integrity.json pointing to decoy {"cleanup_failed": false} MUST fail closed!
    ri_path.unlink()
    ri_path.symlink_to(decoy)
    health_sym = BeaconStore(spec.run_dir).compute_run_health()
    assert health_sym["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert health_sym["deliverability"] == Deliverability.WITHHELD.value
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_sym = json.loads(capsys.readouterr().out)
    assert st_sym["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert st_sym["deliverability"] == Deliverability.WITHHELD.value
    assert "symlink" in st_sym["run_integrity"]["reason"].lower()

    # Mutators MUST refuse symlinked run_integrity.json cleanly via DagValidationError!
    with pytest.raises(DagValidationError, match="symlink"):
        store.save_run_integrity(cleanup_failed=True, reason="test")
    with pytest.raises(DagValidationError, match="symlink"):
        store.clear_run_integrity()
    with pytest.raises(DagValidationError, match="symlink"):
        store.rollback_closure(spec, "N1", reason="rb check", dry_run=True)

    # 3. FIFO at beacons/run_integrity.json MUST fail closed immediately without blocking!
    ri_path.unlink()
    os.mkfifo(ri_path)
    try:
        health_fifo = BeaconStore(spec.run_dir).compute_run_health()
        assert health_fifo["stop_status"] == StopStatus.BOUNDED_STOP.value
        assert health_fifo["deliverability"] == Deliverability.WITHHELD.value
        assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
        st_fifo = json.loads(capsys.readouterr().out)
        assert st_fifo["stop_status"] == StopStatus.BOUNDED_STOP.value
        assert st_fifo["deliverability"] == Deliverability.WITHHELD.value
        with pytest.raises(DagValidationError, match="regular file"):
            store.save_run_integrity(cleanup_failed=True, reason="fifo test")
    finally:
        ri_path.unlink(missing_ok=True)

    # 4. Malformed JSON & symlink at beacons/holdout_status.json MUST ALSO fail closed without crashing!
    hs_path.write_text("{broken-holdout-json", encoding="utf-8")
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_hb = json.loads(capsys.readouterr().out)
    assert st_hb["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert st_hb["deliverability"] == Deliverability.WITHHELD.value
    assert st_hb["holdout_status"]["integrity_ok"] is False

    hs_path.unlink()
    hs_path.symlink_to(decoy)
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_hsym = json.loads(capsys.readouterr().out)
    assert st_hsym["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert st_hsym["deliverability"] == Deliverability.WITHHELD.value
    assert st_hsym["holdout_status"]["integrity_ok"] is False
    assert "symlink" in st_hsym["holdout_status"]["integrity_error"].lower()
    with pytest.raises(DagValidationError, match="symlink"):
        store.save_holdout_status({"status": "OK"})
    hs_path.unlink()

    # Once both corrupt files are removed, status returns cleanly to CONVERGED.
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_final = json.loads(capsys.readouterr().out)
    assert st_final["stop_status"] == StopStatus.LOCAL_CONVERGENCE.value
    assert st_final["deliverability"] == Deliverability.CONVERGED.value


# ------------------------------------------------------------------ Blind-Review P1 & P2 Regressions


def test_p1_1_stop_or_detach_summary_never_erases_persisted_run_integrity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """P1-1: stopping or detaching a run skips evidence/checkout checks and MUST NOT erase persisted run_integrity.json."""
    manifest = _basic_manifest(
        tmp_path,
        run_name="run_p1_1",
        nodes=[{"id": "N1", "lane": "L0", "prompt_text": "do N1", "review_enabled": False}],
    )
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    store = BeaconStore(spec.run_dir, spec=spec)
    store.initialize(spec)
    store.write_exec("N1", ExecTag.PROCEED, "ok", {"lane": "L0"}, render=False)
    store.save_run_integrity(cleanup_failed=True, reason="prior checkout tamper", run_id=store.run_id)
    assert store.run_integrity_path.is_file()

    # Case A: STOP_ALL active when _summary() runs -> run_integrity.json MUST remain persisted!
    store.request_stop("operator stop before recheck")
    runner_stop = DagRunner(spec, backend=MockProviderBackend(), poll_interval_s=0.01)
    runner_stop.store._spec = spec
    runner_stop.store.run_id = store.run_id
    stop_summary = runner_stop._summary(0.0)
    assert stop_summary.stop_status == StopStatus.STOPPED
    assert store.run_integrity_path.is_file()

    store.clear_stop()
    health_after_stop = BeaconStore(spec.run_dir).compute_run_health()
    assert health_after_stop["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert health_after_stop["deliverability"] == Deliverability.WITHHELD.value
    assert cli.main(["status", str(spec.run_dir), "--json"]) == 0
    st_stop = json.loads(capsys.readouterr().out)
    assert st_stop["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert st_stop["deliverability"] == Deliverability.WITHHELD.value
    assert st_stop["run_integrity"]["cleanup_failed"] is True

    # Case B: PAUSE_DETACH active when _summary() runs -> run_integrity.json MUST remain persisted!
    store.request_pause(detach=True, reason="operator detach before recheck")
    runner_det = DagRunner(spec, backend=MockProviderBackend(), poll_interval_s=0.01)
    runner_det.store._spec = spec
    runner_det.store.run_id = store.run_id
    det_summary = runner_det._summary(0.0)
    assert det_summary.stop_status == StopStatus.PAUSED
    assert store.run_integrity_path.is_file()

    store.clear_pause()
    health_after_det = BeaconStore(spec.run_dir).compute_run_health()
    assert health_after_det["stop_status"] == StopStatus.BOUNDED_STOP.value
    assert health_after_det["deliverability"] == Deliverability.WITHHELD.value


def test_p1_2_and_p2_3_redacted_prefix_bypass_prefixed_cli_flags_and_scalar_argv_redaction() -> None:
    """P1-2 & P2-3: block <REDACTED prefix spoofing, scrub prefixed CLI secret flags, preserve ML flags, and redact finite numeric argv secrets while propagating NaN/Inf."""
    home_str = str(Path.home().resolve())

    # 1) P1-2a: `<REDACTED...` prefix spoofing MUST NEVER bypass sequence or inline redaction!
    spoof_argv = ["--api-key", f"<REDACTED> sk-live-leaked123 {home_str}/secret"]
    red_spoof_argv = redact_telemetry_value(spoof_argv)
    assert red_spoof_argv == ["--api-key", "<REDACTED>"]
    assert "sk-live-leaked123" not in json.dumps(red_spoof_argv)
    assert home_str not in json.dumps(red_spoof_argv)

    spoof_inline = (
        '--api-key "<REDACTED> opaque_bypass_999" '
        "--token <REDACTED_BYPASS_888> "
        'token="<REDACTED> opaque_kv_777" '
        "token=<REDACTED_KV_666>"
    )
    red_spoof_inline = redact_home_paths(spoof_inline)
    for leaked in ("opaque_bypass_999", "REDACTED_BYPASS_888", "opaque_kv_777", "REDACTED_KV_666"):
        assert leaked not in red_spoof_inline, f"Leaked {leaked!r} in {red_spoof_inline!r}"
    assert redact_home_paths(red_spoof_inline) == red_spoof_inline  # idempotent

    # 2) P1-2b: Prefixed CLI secret flags aligned with lineage.py (both inline and argv-list)
    secret_flags = (
        ("--client-secret", "cs_opaque_01"),
        ("--bearer-token", "bt_opaque_02"),
        ("--github-token", "gt_opaque_03"),
        ("--hf-token", "hf_opaque_04"),
        ("--x-api-key", "xk_opaque_05"),
        ("--private-key", "pk_opaque_06"),
        ("--signing-key", "sk_opaque_07"),
        ("--access-token", "at_opaque_08"),
        ("--auth-token", "au_opaque_09"),
        ("--db-password", "pw_opaque_10"),
        ("--cloudflare-api-token", "cf_opaque_11"),
    )
    inline_secrets = " ".join(f"{flag} {val}" for flag, val in secret_flags)
    red_inline = redact_home_paths(inline_secrets)
    for flag, val in secret_flags:
        assert val not in red_inline, f"Leaked {val!r} for {flag} in inline string: {red_inline!r}"
        assert f"{flag} <REDACTED>" in red_inline
    assert redact_home_paths(red_inline) == red_inline

    argv_secrets: list[Any] = ["tool"]
    for flag, val in secret_flags:
        argv_secrets.extend([flag, val])
    red_argv_secrets = redact_telemetry_value(argv_secrets)
    for _, val in secret_flags:
        assert val not in json.dumps(red_argv_secrets)
    assert red_argv_secrets[0] == "tool"
    for i, (flag, _) in enumerate(secret_flags):
        assert red_argv_secrets[1 + 2 * i] == flag
        assert red_argv_secrets[2 + 2 * i] == "<REDACTED>"

    # Non-secret ML flags MUST be preserved untouched (both inline and argv-list)!
    ml_inline = "--eos-token 2 --pad-token 0 --bos-token 1 --model-eos-token 2 --max-tokens 4096 --eos-token-id 2 --token-file /tmp/tok"
    assert redact_home_paths(ml_inline) == ml_inline
    ml_argv = [
        "--eos-token", "2",
        "--pad-token", "0",
        "--bos-token", "1",
        "--model-eos-token", "2",
        "--max-tokens", "4096",
        "--eos-token-id", "2",
        "--token-file", "/tmp/tok",
    ]
    assert redact_telemetry_value(ml_argv) == ml_argv

    # 3) P2-3: Finite scalar int/float argv values after secret flags are redacted; NaN/Inf propagate for fail-closed JSON!
    assert redact_telemetry_value(["--api-key", 999999, "--client-secret", 3.14159, "--eos-token", 2]) == [
        "--api-key",
        "<REDACTED>",
        "--client-secret",
        "<REDACTED>",
        "--eos-token",
        2,
    ]
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        propagated = redact_telemetry_value(["--api-key", bad_num])
        with pytest.raises(ValueError, match="not JSON compliant|nan|inf|NaN|Infinity"):
            json.dumps(propagated, allow_nan=False)


def test_p2_1_and_p2_2_hw_submit_and_validate_json_redaction_and_nan_fail_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-1 & P2-2: hw-submit/parked hw-run --json and validate --json redact $HOME/secrets and fail closed on NaN."""
    from fast_agent import hw

    home_str = str(Path.home().resolve())
    script = tmp_path / "exp.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    planted_wait = Path(f"{home_str}/secret/hw_wait.json")
    planted_sk = "sk-live-hwsecret123"
    planted_bearer = "hw_bearer_tok_999"

    # Stub fast-worker binary, subprocess capture, and wait_file writer to avoid touching $HOME.
    monkeypatch.setattr(hw, "resolve_fast_worker_bin", lambda _repo: tmp_path / "fast-worker")
    monkeypatch.setattr(
        hw,
        "record_hw_wait_jobs",
        lambda _wf, _jobs, wait_mode=None, owner="": {"wait_mode": wait_mode or "all", "jobs": _jobs},
    )

    def _fake_submit_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({"job_id": "fw-job-p21", "state": f"queued {planted_sk} Bearer {planted_bearer}", "deduped": False}),
            stderr="",
        )

    monkeypatch.setattr(hw, "run_capture_in_group", _fake_submit_run)

    for sub_argv in (
        ["hw-submit"],
        ["hw-run", "--park"],
    ):
        rc = cli.main(
            [
                *sub_argv,
                "--repo-dir",
                str(tmp_path),
                "--target",
                "m5",
                "--profile",
                "gpu",
                "--node-id",
                "E01",
                "--label",
                f"lbl-{home_str}/secret {planted_sk}",
                "--wait-file",
                str(planted_wait),
                "--json",
                str(script),
            ]
        )
        assert rc == 0
        hw_raw = capsys.readouterr().out
        for marker in (home_str, planted_sk, planted_bearer):
            assert marker not in hw_raw, f"Leaked {marker!r} in {' '.join(sub_argv)} --json"
        hw_doc = json.loads(hw_raw)
        assert hw_doc["job_id"] == "fw-job-p21"
        assert hw_doc["wait_file"] == "$HOME/secret/hw_wait.json"

    # Inject NaN into hw-submit --json -> fails closed with zero stdout!
    monkeypatch.setattr("fast_agent.beacons.redact_telemetry_value", lambda _v: {"bad": float("nan")})
    with pytest.raises(ValueError, match="not JSON compliant|nan|NaN"):
        cli.main(
            [
                "hw-submit",
                "--repo-dir",
                str(tmp_path),
                "--target",
                "m5",
                "--profile",
                "gpu",
                "--node-id",
                "E01",
                "--json",
                str(script),
            ]
        )
    assert capsys.readouterr().out == ""

    # P2-2: validate --json uses _emit_json and fails closed on NaN with zero stdout!
    mpath = tmp_path / "dag_val_p22.json"
    mpath.write_text(json.dumps(_basic_manifest(tmp_path, run_name="run_p22")), encoding="utf-8")
    monkeypatch.setattr(cli, "redact_telemetry_value", lambda _v: {"valid": True, "score": float("nan")})
    with pytest.raises(ValueError, match="not JSON compliant|nan|NaN"):
        cli.main(["validate", str(mpath), "--no-file-check", "--json"])
    assert capsys.readouterr().out == ""

