"""Unit, integration, and E2E tests for all 7 epistemic-refinement upgrades in fast-agent."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from fast_agent.audit import parse_fix_verdict, parse_review_verdict
from fast_agent.beacons import BeaconStore, atomic_write_text
from fast_agent.models import (
    DagValidationError,
    Deliverability,
    ExecTag,
    FixTag,
    ReviewTag,
    StopStatus,
    check_capability_parity,
    compute_provenance,
    load_dag_spec,
)
from fast_agent.providers import MockProviderBackend, ProviderRequest, ProviderResult
from fast_agent.runner import DagRunner, ReviewStep, next_review_step
from fast_agent.tournament import SealedHoldoutVault


def _base_manifest(tmp_path: Path, **extra) -> dict:
    m = {
        "name": "epistemic-test",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "models": {
            "executor": {"provider": "codex", "model": "gpt-6.3-astra", "max_retries": 0},
            "reviewer": {"provider": "agy", "model": "gemini-4-neon-xhigh", "mode": "read-only", "max_retries": 0},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "do A"}],
    }
    m.update(extra)
    return m


# ------------------------------------------------------------------ #1 No zero-anchor LGTMs + #5 P0/P1 & REFUTED


def test_zero_anchor_lgtm_rejected_and_p0_never_waivable(tmp_path: Path) -> None:
    lazy_pass = '```json\n{"node_id":"A","verdict":"PASS","summary":"lgtm"}\n```'
    # Backward-compatible when require_anchors=False
    assert parse_review_verdict("A", None, lazy_pass, 0, require_anchors=False).verdict == ReviewTag.PASS
    # Rejected when require_anchors=True
    res = parse_review_verdict("A", None, lazy_pass, 0, require_anchors=True)
    assert res.verdict == ReviewTag.ERROR and "Zero-anchor LGTM" in res.summary

    # Anchored PASS succeeds
    anchored = '```json\n{"node_id":"A","verdict":"PASS","summary":"verified","inspection_anchors":["verdict.json","run.py:12"]}\n```'
    ok = parse_review_verdict("A", None, anchored, 0, require_anchors=True)
    assert ok.verdict == ReviewTag.PASS and ok.inspection_anchors == ("verdict.json", "run.py:12")

    # P0 blockers are never waivable (even with anchors)
    waived_p0 = (
        '```json\n{"node_id":"A","verdict":"PASS_WITH_NOTES","summary":"waived",'
        '"p0_blockers":["contract violated"],"inspection_anchors":["verdict.json"]}\n```'
    )
    assert parse_review_verdict("A", None, waived_p0, 0, require_anchors=True).verdict == ReviewTag.ERROR

    # REFUTED fix requires concrete artifact anchors
    f_bad = tmp_path / "fix_bad.json"
    f_bad.write_text(json.dumps({"node_id": "A", "status": "REFUTED", "summary": "nah", "refutations": []}), encoding="utf-8")
    assert parse_fix_verdict("A", f_bad, "", 0).status == FixTag.FAILED

    f_ok = tmp_path / "fix_ok.json"
    f_ok.write_text(
        json.dumps(
            {
                "node_id": "A",
                "status": "REFUTED",
                "summary": "false positive",
                "refutations": [{"finding": "missing check", "anchor": "run.py:42", "reason": "assert is present"}],
            }
        ),
        encoding="utf-8",
    )
    fv = parse_fix_verdict("A", f_ok, "", 0)
    assert fv.status == FixTag.REFUTED and len(fv.refutations) == 1


# ------------------------------------------------------------------ #2 Capability-parity guard & provenance


def test_capability_parity_guard_and_provenance(tmp_path: Path) -> None:
    # Disjoint families (codex/openai executor vs agy/google reviewer)
    spec_ok = load_dag_spec(_base_manifest(tmp_path), base_dir=tmp_path)
    prov = compute_provenance(spec_ok)
    assert prov["critic_family_disjoint"] == "true"
    assert prov["capability_parity_warnings"] == []

    # Same family (agy executor + agy reviewer) -> disjoint = "false"
    m_same = _base_manifest(tmp_path)
    m_same["models"]["executor"] = {"provider": "agy", "model": "gemini-4-neon-xhigh", "max_retries": 0}
    assert compute_provenance(load_dag_spec(m_same, base_dir=tmp_path))["critic_family_disjoint"] == "false"

    # Light helper tier on reviewer triggers warning (and raises when enforce_capability_parity=True)
    m_light = _base_manifest(tmp_path)
    m_light["models"]["reviewer"] = {"provider": "agy", "model": "flash_lite", "mode": "read-only", "max_retries": 0}
    spec_warn = load_dag_spec(m_light, base_dir=tmp_path)
    assert any("flash_lite" in w for w in check_capability_parity(spec_warn))

    m_light["audit"]["enforce_capability_parity"] = True
    with pytest.raises(DagValidationError, match="Capability parity check failed"):
        load_dag_spec(m_light, base_dir=tmp_path)


# ------------------------------------------------------------------ #3 T5 Fresh Unanchored Confirm + #5 Corroborated Refutation


def test_fresh_confirm_t5_and_corroborated_refutation_integration(tmp_path: Path) -> None:
    # Pure reducer: REFUTED routes to RECHECK even when recheck_after_fix=False; PASS routes to CONFIRM when fresh_confirm=True
    assert next_review_step(
        review_enabled=True, review_tag=ReviewTag.NEEDS_FIX, fix_enabled=True, fix_tag=FixTag.REFUTED,
        fix_round=1, recheck_tag=None, recheck_round=0, recheck_after_fix=False, max_fix_rounds=1,
    ) == (ReviewStep.RECHECK, 1)
    assert next_review_step(
        review_enabled=True, review_tag=ReviewTag.PASS, fix_enabled=True, fix_tag=FixTag.WAITING_REVIEW,
        fix_round=0, recheck_tag=None, recheck_round=0, recheck_after_fix=True, max_fix_rounds=1,
        fresh_confirm=True, confirm_tag=None,
    ) == (ReviewStep.CONFIRM, 0)

    # Full runner integration: Review NEEDS_FIX -> Fix REFUTED (no artifact mutation) -> Recheck corroborates PASS -> T5 Fresh Critic unanchored PASS!
    m = _base_manifest(tmp_path)
    m["audit"]["require_review_anchors"] = True
    m["nodes"] = [{"id": "A", "lane": "L0", "prompt_text": "do A", "fresh_confirm": True}]
    seen_calls: list[tuple[str, str | None, bool]] = []

    def _handler(req: ProviderRequest) -> ProviderResult:
        seen_calls.append((req.role, req.resume_session, "Unanchored Confirmation Pass" in req.prompt_text))
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "A", "tag": "PROCEED", "summary": "done", "hard_invariants_ok": True, "negative_controls_passed": True}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="ok")
        if req.role == "review" and "Unanchored Confirmation Pass" not in req.prompt_text:
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-rev-warm",
                final_text='```json\n{"node_id":"A","verdict":"NEEDS_FIX","summary":"suspected gap","p1_findings":["check edge"]}\n```',
            )
        if req.role == "fix":
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps(
                    {
                        "node_id": "A",
                        "status": "REFUTED",
                        "summary": "edge already handled",
                        "refutations": [{"finding": "check edge", "anchor": "verdict.json", "reason": "verified"}],
                    }
                ),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="REFUTED")
        if req.role == "recheck":
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-rev-warm",
                final_text='```json\n{"node_id":"A","verdict":"PASS","summary":"refutation corroborated","inspection_anchors":["verdict.json","fix.json"]}\n```',
            )
        # T5 Fresh Critic: must NEVER receive warm review session
        assert req.resume_session is None
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-fresh-ephemeral",
            final_text='```json\n{"node_id":"A","verdict":"PASS","summary":"unanchored confirm ok","inspection_anchors":["verdict.json"]}\n```',
        )

    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01)
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert summary.stop_status == StopStatus.LOCAL_CONVERGENCE
    assert summary.deliverability == Deliverability.CONVERGED
    assert summary.provenance["critic_family_disjoint"] == "true"
    # Verify exact sequence: exec -> review -> fix(REFUTED) -> recheck(warm) -> confirm(unanchored, role='confirm', resume_session=None)
    assert [c[0] for c in seen_calls] == ["exec", "review", "fix", "recheck", "confirm"]
    assert seen_calls[3][1] == "s-rev-warm"  # recheck reused warm reviewer
    assert seen_calls[4][1] is None and seen_calls[4][2] is True  # T5 fresh confirm was unanchored!

    # #6 STATE.md written, < 50 lines, Line 1 starts with STOP — DO NOT READ
    state_lines = (tmp_path / "run" / "STATE.md").read_text(encoding="utf-8").splitlines()
    assert len(state_lines) < 50
    assert state_lines[0].startswith("STOP — DO NOT READ:")
    assert "LOCAL_CONVERGENCE" in "\n".join(state_lines)


def test_fresh_confirm_rejection_fails_node_closed_and_reports_bounded_stop(tmp_path: Path) -> None:
    m = _base_manifest(tmp_path)
    m["nodes"] = [{"id": "A", "lane": "L0", "prompt_text": "do A", "fresh_confirm": True}]

    def _handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "A", "tag": "PROCEED", "summary": "done", "hard_invariants_ok": True, "negative_controls_passed": True}),
            )
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-exec", final_text="ok")
        if "Unanchored Confirmation Pass" in req.prompt_text:
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-fresh",
                final_text='```json\n{"node_id":"A","verdict":"NEEDS_FIX","summary":"fresh critic found P0","p0_blockers":["missed invariant"]}\n```',
            )
        return ProviderResult(
            rc=0,
            elapsed_s=0.01,
            session_id="s-rev",
            final_text='```json\n{"node_id":"A","verdict":"PASS","summary":"ok","inspection_anchors":["verdict.json"]}\n```',
        )

    runner = DagRunner(load_dag_spec(m, base_dir=tmp_path), backend=MockProviderBackend(_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01)
    summary = runner.run(install_signals=False)
    assert summary.ok is False
    assert summary.stop_status == StopStatus.BOUNDED_STOP
    assert summary.deliverability == Deliverability.WITHHELD
    assert BeaconStore(tmp_path / "run").read_exec_tag("A") == ExecTag.ERROR


# ------------------------------------------------------------------ #4 body_group sibling exposure propagation


def test_holdout_body_group_propagates_exposure_across_siblings(tmp_path: Path) -> None:
    vault = SealedHoldoutVault(tmp_path / "vault")
    vault.seal("c1.txt", b"s1", partition="holdout", body_group="grp-auth")
    vault.seal("c2.txt", b"s2", partition="reserve", body_group="grp-auth")
    vault.seal("c3.txt", b"s3", partition="reserve", body_group="grp-other")

    exposed_now = vault.mark_exposed("c1.txt")
    assert exposed_now == ["c1.txt", "c2.txt"]  # c2 in reserve propagated automatically!
    assert vault.unexposed_fixtures() == ["c3.txt"]
    tallies = vault.exposure_tallies()
    assert tallies["exposed"] == 2 and tallies["unexposed"] == 1
    assert tallies["by_partition"]["reserve"] == {"unexposed": 1, "exposed": 1}


# ------------------------------------------------------------------ #2 + #7 E2E CLI validate & run provenance/stop/deliverability


def test_e2e_cli_validate_and_run_report_provenance_stop_and_deliverability(tmp_path: Path) -> None:
    m = _base_manifest(tmp_path)
    m["models"]["reviewer"] = {"provider": "agy", "model": "flash", "mode": "read-only", "max_retries": 0}
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(m, indent=2), encoding="utf-8")

    v = subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "validate", str(mpath), "--json"],
        capture_output=True, text=True, check=True,
    )
    vdata = json.loads(v.stdout)
    assert vdata["provenance"]["critic_family_disjoint"] == "true"
    assert any("flash" in w for w in vdata["provenance"]["capability_parity_warnings"])

    r = subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "run", str(mpath), "--mock", "--json", "-q"],
        capture_output=True, text=True, check=True,
    )
    rdata = json.loads(r.stdout)
    assert rdata["stop_status"] == "LOCAL_CONVERGENCE"
    assert rdata["deliverability"] == "CONVERGED"
    assert (tmp_path / "run" / "STATE.md").is_file()


def test_round1_blind_review_regressions(tmp_path: Path) -> None:
    from fast_agent.board import BoardStore, allowed_channels
    from fast_agent.evidence import input_digest

    # 1. Non-string / whitespace anchors rejected in review and fix parsers.
    bad_anchor = '```json\n{"node_id":"A","verdict":"PASS","summary":"ok","inspection_anchors":[null, false, {}]}\n```'
    assert parse_review_verdict("A", None, bad_anchor, 0, require_anchors=True).verdict == ReviewTag.ERROR
    f_ws = tmp_path / "fix_ws.json"
    f_ws.write_text(json.dumps({"node_id": "A", "status": "REFUTED", "summary": "x", "refutations": [{"anchor": "   "}]}), encoding="utf-8")
    assert parse_fix_verdict("A", f_ws, "", 0).status == FixTag.FAILED

    # 2. T5 confirm has zero board access and never steals #review posts.
    assert allowed_channels("L0", "confirm") == frozenset()
    b = BoardStore(tmp_path / "btest")
    b.post(lane="L0", node="A", role="review", channel="#review", text="reviewer note")
    assert b.read_delta("L0", "confirm") == []
    assert len(b.read_delta("L0", "review")) == 1

    # 3. fresh_confirm=True rejected without review_enabled=True.
    m_bad = _base_manifest(tmp_path)
    m_bad["nodes"] = [{"id": "A", "lane": "L0", "prompt_text": "a", "review_enabled": False, "fresh_confirm": True}]
    with pytest.raises(DagValidationError, match="fresh_confirm"):
        load_dag_spec(m_bad, base_dir=tmp_path)

    # 4. input_digest stays backward-compatible across default-False new flags.
    m1 = _base_manifest(tmp_path)
    m2 = _base_manifest(tmp_path)
    m2["audit"]["require_review_anchors"] = False
    m2["audit"]["enforce_capability_parity"] = False
    m2["concurrency"] = {"fresh_confirm_gates": False}
    m2["nodes"][0]["fresh_confirm"] = False
    assert input_digest(load_dag_spec(m1, base_dir=tmp_path)) == input_digest(load_dag_spec(m2, base_dir=tmp_path))

    # 5. Sealing a new sibling into an already-exposed body_group inherits exposed=True.
    vault = SealedHoldoutVault(tmp_path / "v_inherit")
    vault.seal("c1.txt", b"1", partition="holdout", body_group="g1")
    vault.mark_exposed("c1.txt")
    e2 = vault.seal("c2.txt", b"2", partition="reserve", body_group="g1")
    assert e2["exposed"] is True

    # 6. REFUTED that mutates artifacts fails closed; REFUTED with verify_cmd succeeds cleanly.
    m_ref = _base_manifest(tmp_path)
    m_ref["run_dir"] = str(tmp_path / "run_ref_tamper")
    def _tamper_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-e", final_text="ok")
        if req.role == "review":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-r", final_text='```json\n{"node_id":"A","verdict":"NEEDS_FIX","summary":"bug","major_gaps":["g"]}\n```')
        if req.role == "fix":
            # Sneak-mutate an artifact while claiming REFUTED!
            atomic_write_text(req.node_dir / "sneaky.txt", "changed")
            atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "REFUTED", "summary": "nope", "refutations": [{"anchor": "verdict.json"}]}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-e", final_text="REFUTED")
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-r", final_text='```json\n{"node_id":"A","verdict":"PASS","summary":"ok","inspection_anchors":["verdict.json"]}\n```')

    s_tamper = DagRunner(load_dag_spec(m_ref, base_dir=tmp_path), backend=MockProviderBackend(_tamper_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert s_tamper.ok is False
    assert BeaconStore(tmp_path / "run_ref_tamper").read_fix_tag("A") == FixTag.FAILED

    # 7. STATE.md stays strictly < 50 lines on a 40-node DAG and includes (+N more).
    m_big = _base_manifest(tmp_path)
    m_big["run_dir"] = str(tmp_path / "run_big_state")
    m_big["lanes"] = [{"id": "L0", "nodes": [f"N{i:02d}" for i in range(40)]}]
    m_big["nodes"] = [{"id": f"N{i:02d}", "lane": "L0", "prompt_text": "x", "review_enabled": False} for i in range(40)]
    spec_big = load_dag_spec(m_big, base_dir=tmp_path)
    st_big = BeaconStore(tmp_path / "run_big_state", spec=spec_big)
    st_big.initialize(spec_big, resume=False)
    lines = (tmp_path / "run_big_state" / "STATE.md").read_text(encoding="utf-8").splitlines()
    assert len(lines) < 50
    assert any("more)" in ln for ln in lines)

    # 8. All-KILL error-free run yields LOCAL_CONVERGENCE + INCUMBENT_FALLBACK.
    m_kill = _base_manifest(tmp_path)
    m_kill["run_dir"] = str(tmp_path / "run_kill_fb")
    m_kill["nodes"] = [{"id": "A", "lane": "L0", "prompt_text": "a", "review_enabled": False}]
    def _kill_h(req: ProviderRequest) -> ProviderResult:
        atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "KILL", "summary": "honest kill", "hard_invariants_ok": True, "negative_controls_passed": True}))
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s", final_text="KILL")
    s_kill = DagRunner(load_dag_spec(m_kill, base_dir=tmp_path), backend=MockProviderBackend(_kill_h), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert s_kill.ok is True
    assert s_kill.stop_status == StopStatus.LOCAL_CONVERGENCE
    assert s_kill.deliverability == Deliverability.INCUMBENT_FALLBACK


def test_round2_blind_review_regressions(tmp_path: Path) -> None:
    from fast_agent.models import ProviderKind, RoleConfig, _model_family

    # 1. Delimiter-bounded _OPENAI_O_RE avoids false matches on substrings like "pro1" / "neo4".
    assert _model_family(RoleConfig(provider=ProviderKind.AGY, model="pro1")) == "google"
    assert _model_family(RoleConfig(provider=ProviderKind.CLAUDE, model="neo4-custom")) == "anthropic"
    assert _model_family(RoleConfig(provider=ProviderKind.AGY, model="o3-mini")) == "openai"
    assert _model_family(RoleConfig(provider=ProviderKind.AGY, model="openai/o4")) == "openai"

    # 2. confirm.beacon.json persists critical_errors/major_gaps/minor_gaps and STATE.md counts them.
    m_cf = _base_manifest(tmp_path)
    m_cf["run_dir"] = str(tmp_path / "run_cf_gaps")
    m_cf["nodes"] = [{"id": "A", "lane": "L0", "prompt_text": "do A", "fresh_confirm": True}]

    def _cf_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-e", final_text="ok")
        if req.role == "confirm":
            return ProviderResult(
                rc=0,
                elapsed_s=0.01,
                session_id="s-c",
                final_text='```json\n{"node_id":"A","verdict":"NEEDS_FIX","summary":"found legacy gaps","critical_errors":["c1"],"major_gaps":["m1","m2"],"minor_gaps":["n1"]}\n```',
            )
        return ProviderResult(
            rc=0, elapsed_s=0.01, session_id="s-r",
            final_text='```json\n{"node_id":"A","verdict":"PASS","summary":"ok","inspection_anchors":["verdict.json"]}\n```',
        )

    DagRunner(load_dag_spec(m_cf, base_dir=tmp_path), backend=MockProviderBackend(_cf_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    cj = BeaconStore(tmp_path / "run_cf_gaps").read_json("A.confirm")
    assert cj["critical_errors"] == ["c1"] and cj["major_gaps"] == ["m1", "m2"] and cj["minor_gaps"] == ["n1"]
    assert "P0=1, P1=2" in (tmp_path / "run_cf_gaps" / "STATE.md").read_text(encoding="utf-8")

    # 3. REFUTED tamper state survives detach/resume during verify_cmd inside _finish_audit.
    for tamper in (True, False):
        rdir = tmp_path / f"run_ref_pause_{tamper}"
        vscript = tmp_path / f"verify_{tamper}.py"
        flag = tmp_path / f"v_once_{tamper}.flag"
        # First verifier run after fix writes a verifier-side file and requests immediate+detach pause.
        vscript.write_text(
            "import json, pathlib, time\n"
            f"rdir = pathlib.Path({str(rdir)!r})\n"
            f"flag = pathlib.Path({str(flag)!r})\n"
            "node_dir = rdir / 'A'\n"
            "if (node_dir / 'fix.json').is_file() and not flag.exists():\n"
            "    flag.write_text('1')\n"
            "    (node_dir / 'verify_side_effect.txt').write_text('from verify_cmd')\n"
            "    (rdir / 'beacons' / 'PAUSE_ALL').write_text('PAUSED\\n')\n"
            "    (rdir / 'beacons' / 'PAUSE_IMMEDIATE_ALL').write_text('PAUSED\\n')\n"
            "    (rdir / 'beacons' / 'PAUSE_DETACH').write_text('PAUSED\\n')\n"
            "    time.sleep(5)\n"
            "print(json.dumps({'ok': True}))\n",
            encoding="utf-8",
        )
        m_p = _base_manifest(tmp_path)
        m_p["run_dir"] = str(rdir)
        m_p["audit"]["verify_cmd"] = [sys.executable, str(vscript)]

        def _make_handler(do_tamper: bool):
            def _h(req: ProviderRequest) -> ProviderResult:
                if req.role == "exec":
                    atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}))
                    return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-e", final_text="ok")
                if req.role == "review":
                    return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-r", final_text='```json\n{"node_id":"A","verdict":"NEEDS_FIX","summary":"gap","p1_findings":["g"]}\n```')
                if req.role == "fix":
                    if do_tamper:
                        atomic_write_text(req.node_dir / "sneaky.txt", "mutated")
                    atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "REFUTED", "summary": "false positive", "refutations": [{"anchor": "verdict.json"}]}))
                    return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-e", final_text="REFUTED")
                return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-r", final_text='```json\n{"node_id":"A","verdict":"PASS","summary":"corroborated","inspection_anchors":["verdict.json","fix.json"]}\n```')
            return _h

        spec_p = load_dag_spec(m_p, base_dir=tmp_path)
        s1 = DagRunner(spec_p, backend=MockProviderBackend(_make_handler(tamper)), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
        assert s1.paused is True
        saved = BeaconStore(rdir).read_json("A.fix")
        assert saved.get("pending_audit") and saved.get("refuted_tampered") is tamper

        BeaconStore(rdir).clear_pause()
        s2 = DagRunner(spec_p, backend=MockProviderBackend(_make_handler(tamper)), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(resume=True, install_signals=False)
        if tamper:
            assert s2.ok is False
            assert BeaconStore(rdir).read_fix_tag("A") == FixTag.FAILED
        else:
            assert s2.ok is True
            assert BeaconStore(rdir).read_fix_tag("A") == FixTag.REFUTED
            assert BeaconStore(rdir).read_recheck_tag("A") == ReviewTag.PASS

    # 4. REFUTED on a KILL node still fails closed on unexpected_git_changes.
    repo = tmp_path / "git_kill_ref"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "a.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    m_gk = _base_manifest(repo)
    m_gk["run_dir"] = str(tmp_path / "run_git_kill_ref")
    m_gk["audit"]["forbid_repo_edits"] = True

    def _gk_handler(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(req.node_dir / "verdict.json", json.dumps({"node_id": "A", "tag": "KILL", "summary": "killed", "hard_invariants_ok": True, "negative_controls_passed": True}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-e", final_text="KILL")
        if req.role == "review":
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-r", final_text='```json\n{"node_id":"A","verdict":"NEEDS_FIX","summary":"check","p1_findings":["x"]}\n```')
        if req.role == "fix":
            (repo / "a.txt").write_text("dirty edit during REFUTED!\n", encoding="utf-8")
            atomic_write_text(req.node_dir / "fix.json", json.dumps({"node_id": "A", "status": "REFUTED", "summary": "nope", "refutations": [{"anchor": "verdict.json"}]}))
            return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-e", final_text="REFUTED")
        return ProviderResult(rc=0, elapsed_s=0.01, session_id="s-r", final_text='```json\n{"node_id":"A","verdict":"PASS","summary":"ok","inspection_anchors":["verdict.json"]}\n```')

    s_gk = DagRunner(load_dag_spec(m_gk, base_dir=repo), backend=MockProviderBackend(_gk_handler), poll_interval_s=0.02, retry_backoff_base_s=0.01).run(install_signals=False)
    assert s_gk.ok is False
    assert BeaconStore(tmp_path / "run_git_kill_ref").read_fix_tag("A") == FixTag.FAILED
