"""Pure-CPU unit and integration tests for seamless quota & 5-hour-limit model failover."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import pytest

from fast_agent.beacons import BeaconStore
from fast_agent.cli import main as cli_main
from fast_agent.defense_audit import DefenseTag
from fast_agent.evidence import evidence_files, input_digest
from fast_agent.failover import (
    FailoverClassification,
    FailoverRegistry,
    FailoverTrigger,
    classify_failover_error,
    default_peers_for,
    infer_caliber_tier,
    infer_job_profile,
    is_quota_or_limit_error,
    parse_reset_seconds,
    write_failover_handoff,
)
from fast_agent.hw import record_hw_wait_jobs
from fast_agent.models import (
    DagValidationError,
    EffortLevel,
    FallbackTarget,
    ProviderKind,
    ReviewTag,
    RoleConfig,
    check_capability_parity,
    load_dag_spec,
)
from fast_agent.providers import (
    CompositeProviderBackend,
    MockProviderBackend,
    ProviderRequest,
    ProviderResult,
    SubprocessProviderBackend,
    parse_agy_stream_json,
    parse_claude_stream_json,
    parse_codex_jsonl,
)
from fast_agent.runner import DagRunner
from fast_agent.workflow_bridge import AsyncAgentBackend


def _res(rc: int, **kwargs: Any) -> ProviderResult:
    kwargs.setdefault("elapsed_s", 0.05)
    return ProviderResult(rc=rc, **kwargs)


def _write_verdict(node_dir: Path, node_id: str, tag: str = "PROCEED", summary: str = "ok") -> None:
    node_dir.mkdir(parents=True, exist_ok=True)
    (node_dir / "verdict.json").write_text(
        json.dumps(
            {
                "node_id": node_id,
                "tag": tag,
                "summary": summary,
                "hard_invariants_ok": tag == "PROCEED",
                "negative_controls_passed": tag == "PROCEED",
            }
        ),
        encoding="utf-8",
    )


def _pass_review_text(node_id: str, anchor: str = "verdict.json") -> str:
    return (
        "```json\n"
        + json.dumps(
            {
                "node_id": node_id,
                "verdict": "PASS",
                "summary": f"Verified {node_id}",
                "critical_errors": [],
                "major_gaps": [],
                "minor_gaps": [],
                "p0_blockers": [],
                "p1_findings": [],
                "inspection_anchors": [anchor],
                "rerun_required": False,
            }
        )
        + "\n```"
    )


def _defense_uphold_text(node_id: str) -> str:
    return (
        "```json\n"
        + json.dumps(
            {
                "node_id": node_id,
                "verdict": "UPHOLD_KILL",
                "summary": f"Kill verified on {node_id}",
                "inspection_anchors": ["verdict.json"],
                "defects": [],
                "kill_validity_reasoning": "Primary artifact shows failed invariant.",
            }
        )
        + "\n```"
    )


# ---------------------------------------------------------------------------
# 1. Error classification, reset parsing, structured JSON error preservation
# ---------------------------------------------------------------------------


def test_classify_quota_and_window_limits_and_no_false_positives() -> None:
    fixed_now = datetime(2026, 6, 15, 9, 0, 0, tzinfo=timezone.utc)

    # Gemini / Vertex / AGY HTTP 429 RESOURCE_EXHAUSTED
    r_agy = _res(
        rc=1,
        stderr_tail="APIError: HTTP 429 RESOURCE_EXHAUSTED: Resource has been exhausted (e.g. check quota).",
    )
    c_agy = classify_failover_error(r_agy, now=fixed_now)
    assert c_agy.trigger == FailoverTrigger.QUOTA_EXHAUSTED
    assert c_agy.is_immediate is True
    assert c_agy.provider_wide is True

    # Claude 5-hour rolling window with clock reset ("resets 11am")
    r_claude = _res(
        rc=1,
        stderr_tail="",
        usage={"error_text": "You've hit your limit · resets 11am"},
    )
    c_claude = classify_failover_error(r_claude, now=fixed_now)
    assert c_claude.trigger == FailoverTrigger.WINDOW_LIMIT
    assert c_claude.is_immediate is True
    assert c_claude.provider_wide is True
    assert c_claude.reset_s == pytest.approx(7200.0, abs=1.0)
    assert c_claude.cooldown_s == pytest.approx(7200.0, abs=1.0)

    # Codex 5-hour usage limit with duration ("resets in 4h 32m")
    r_codex = _res(
        rc=1,
        stderr_tail="Error: 5-hour usage limit reached. Please try again in 4h 32m.",
    )
    c_codex = classify_failover_error(r_codex, now=fixed_now)
    assert c_codex.trigger == FailoverTrigger.WINDOW_LIMIT
    assert c_codex.cooldown_s == pytest.approx(4 * 3600 + 32 * 60, abs=1.0)

    # 24-hour clock format & Retry-After numeric header
    assert parse_reset_seconds("Limit reached, resets at 14:30", now=fixed_now) == pytest.approx(5.5 * 3600, abs=1.0)
    assert parse_reset_seconds("HTTP 429 Retry-After: 1800", now=fixed_now) == pytest.approx(1800.0, abs=1.0)

    # Model-scoped quota wording allows stepping to another model on the same provider
    r_model = _res(rc=1, stderr_tail="Per-model quota exceeded for this model; check quota.")
    c_model = classify_failover_error(r_model, now=fixed_now)
    assert c_model.trigger == FailoverTrigger.QUOTA_EXHAUSTED
    assert c_model.provider_wide is False

    # Billing / credit exhaustion
    r_bill = _res(rc=1, stderr_tail="Your credit balance is too low to access the API.")
    assert classify_failover_error(r_bill).trigger == FailoverTrigger.QUOTA_EXHAUSTED

    # Structured CLI JSON parsers preserve error_text when stderr is empty
    _, _, u_claude = parse_claude_stream_json(
        json.dumps({"type": "result", "is_error": True, "result": "You've hit your limit · resets 11am"})
    )
    assert "hit your limit" in str(u_claude.get("error_text", ""))
    assert is_quota_or_limit_error(_res(rc=1, stderr_tail="", usage=u_claude))

    _, _, u_codex = parse_codex_jsonl(
        json.dumps({"type": "turn.failed", "error": {"message": "You have hit your 5-hour usage limit"}})
    )
    assert is_quota_or_limit_error(_res(rc=1, stderr_tail="", usage=u_codex))

    _, _, u_agy = parse_agy_stream_json(
        json.dumps({"event": "result", "result": {"status": "ERROR", "error": "HTTP 429 RESOURCE_EXHAUSTED"}})
    )
    assert is_quota_or_limit_error(_res(rc=1, stderr_tail="", usage=u_agy))
    _, _, u_agy_alt = parse_agy_stream_json(
        json.dumps({"type": "result", "status": "ERROR", "error": "HTTP 429 RESOURCE_EXHAUSTED"})
    )
    assert is_quota_or_limit_error(_res(rc=1, stderr_tail="", usage=u_agy_alt))

    # Zero false positives on successful runs or non-quota code errors
    r_ok = _res(rc=0, final_text="We observed HTTP 429 RESOURCE_EXHAUSTED and 5-hour limit in logs.")
    assert classify_failover_error(r_ok).trigger == FailoverTrigger.NONE
    r_bug = _res(rc=1, stderr_tail="Traceback: SyntaxError: invalid syntax")
    assert classify_failover_error(r_bug).trigger == FailoverTrigger.NONE


# ---------------------------------------------------------------------------
# 2. Caliber matching, no Claude Opus in defaults, parity guard on fallbacks
# ---------------------------------------------------------------------------


def test_caliber_matching_and_no_opus_in_defaults(tmp_path: Path) -> None:
    for tier in ("frontier_xhigh", "frontier_high", "light"):
        for profile in ("review", "math_formal", "coding_hw", "plan_steal"):
            peers = default_peers_for(tier, profile)
            assert len(peers) >= 3
            for p in peers:
                assert "opus" not in p.model.lower(), f"Built-in peer must not default to Claude Opus: {p}"

    assert infer_caliber_tier(RoleConfig(ProviderKind.AGY, "gemini-4-neon-xhigh", EffortLevel.XHIGH)) == "frontier_xhigh"
    assert infer_caliber_tier(RoleConfig(ProviderKind.AGY, "gemini-4-neon-high", EffortLevel.HIGH)) == "frontier_high"
    assert infer_caliber_tier(RoleConfig(ProviderKind.AGY, "flash", EffortLevel.MEDIUM)) == "light"
    assert infer_job_profile("review") == "review"

    # Capability parity catches light helper models in RoleConfig.fallbacks AND failover.peers
    bad_manifest = {
        "name": "parity-check",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "enforce_capability_parity": True},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh"},
            "reviewer": {
                "provider": "codex",
                "model": "gpt-6.3-astra",
                "effort": "xhigh",
                "mode": "read-only",
                "fallbacks": [{"provider": "claude", "model": "haiku"}],
            },
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "run N1"}],
    }
    with pytest.raises(DagValidationError, match="Capability parity check failed"):
        load_dag_spec(bad_manifest, base_dir=tmp_path, check_files=False)

    # Also check failover.peers light-model rejection on frontier tiers
    bad_peers = dict(bad_manifest)
    bad_peers["models"] = {
        "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh"},
        "reviewer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "mode": "read-only"},
    }
    bad_peers["failover"] = {
        "peers": {"frontier_xhigh": [{"provider": "agy", "model": "flash"}]}
    }
    with pytest.raises(DagValidationError, match=r"failover\.peers\.frontier_xhigh"):
        load_dag_spec(bad_peers, base_dir=tmp_path, check_files=False)

    # Non-enforced mode returns warning cleanly
    bad_peers["audit"] = {"forbid_repo_edits": False, "enforce_capability_parity": False}
    spec_warn = load_dag_spec(bad_peers, base_dir=tmp_path, check_files=False)
    assert any("failover.peers.frontier_xhigh" in w for w in check_capability_parity(spec_warn))


# ---------------------------------------------------------------------------
# 3. Zero-pause failover chain (agy -> codex -> claude), handoff packets, file preservation
# ---------------------------------------------------------------------------


def test_immediate_quota_failover_preserves_files_and_writes_handoff(tmp_path: Path) -> None:
    calls: list[tuple[str, str, str, str]] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        model = req.role_config.model
        calls.append((req.node_id, req.role, prov, model))
        if req.role == "exec":
            if prov == "agy":
                # Simulate partial work written before hitting HTTP 429 RESOURCE_EXHAUSTED
                req.node_dir.mkdir(parents=True, exist_ok=True)
                (req.node_dir / "partial_probe.json").write_text('{"stage": 1, "ok": true}\n', encoding="utf-8")
                return _res(
                    rc=1,
                    session_id="agy-sess-1",
                    final_text="Completed stage 1 probe; starting stage 2...",
                    stderr_tail="HTTP 429 RESOURCE_EXHAUSTED: Resource has been exhausted (check quota).",
                )
            if prov == "codex":
                # Verify partial work survived AND handoff packet was injected
                assert (req.node_dir / "partial_probe.json").is_file()
                assert "Seamless Model Failover Handoff" in req.prompt_text
                assert "partial_probe.json" in req.prompt_text
                assert req.resume_session is None  # Never reuse agy session ID on codex!
                return _res(
                    rc=1,
                    session_id="codex-sess-1",
                    stderr_tail="5-hour usage limit reached; resets in 4h 15m",
                )
            if prov == "claude":
                assert (req.node_dir / "partial_probe.json").is_file()
                assert "Seamless Model Failover Handoff" in req.prompt_text
                assert "partial_probe.json" in req.prompt_text
                assert req.resume_session is None
                _write_verdict(req.node_dir, req.node_id, "PROCEED", "Finished by claude peer")
                return _res(rc=0, session_id="claude-sess-1", final_text="Done")
        return _res(rc=0, session_id=f"{prov}-rev", final_text=_pass_review_text(req.node_id))

    manifest = {
        "name": "chain-failover-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True},
            "reviewer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "mode": "read-only"},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Execute N1", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    backend = MockProviderBackend(
        handler=handler,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    events: list[dict[str, Any]] = []
    t0 = time.monotonic()
    # Deliberately huge retry_backoff_base_s=60.0 to PROVE quota failover skips backoff (zero pause!)
    runner = DagRunner(
        spec,
        backend=backend,
        retry_backoff_base_s=60.0,
        poll_interval_s=0.02,
        event_sink=events.append,
    )
    summary = runner.run(install_signals=False)
    wall_s = time.monotonic() - t0

    assert summary.ok is True
    assert wall_s < 5.0, f"Quota failover should be immediate (0s backoff), took {wall_s:.2f}s"
    assert [(p, m) for _, _, p, m in calls] == [
        ("agy", "gemini-4-neon-xhigh"),
        ("codex", "gpt-6.3-astra"),
        ("claude", "sonnet"),
    ]
    # Partial file preserved and handoffs kept strictly outside node_dir
    node_dir = spec.run_dir / "N1"
    assert (node_dir / "partial_probe.json").is_file()
    assert not any("handoff" in str(p) for p in evidence_files(node_dir))
    handoff_mds = sorted((spec.run_dir / "handoffs").glob("N1_exec_*.md"))
    handoff_jsons = sorted((spec.run_dir / "handoffs").glob("N1_exec_*.json"))
    assert len(handoff_mds) == 2 and len(handoff_jsons) == 2
    home_str = str(Path.home())
    if home_str and home_str != "/":
        assert home_str not in handoff_jsons[0].read_text(encoding="utf-8")

    # Events, beacons, status.md, STATE.md, and summary all reflect failover
    kinds = [e["kind"] for e in events]
    assert kinds.count("QUOTA_COOLDOWN_SET") == 2
    assert kinds.count("MODEL_FAILOVER") == 2
    assert summary.failover["failover_count"] == 2
    assert len(summary.failover["active_cooldowns"]) == 2
    ej = BeaconStore(spec.run_dir).read_json("N1")
    assert ej["effective_provider"] == "claude"
    assert ej["effective_model"] == "sonnet"
    assert ej["failover_handoff"]
    status_md = (spec.run_dir / "status.md").read_text(encoding="utf-8")
    state_md = (spec.run_dir / "STATE.md").read_text(encoding="utf-8")
    assert "Failover: `2` transition(s)" in status_md
    assert "Failover: `transitions=2`" in state_md
    assert len(state_md.splitlines()) < 50


# ---------------------------------------------------------------------------
# 4. Cross-lane shared cooldown pre-routing, sticky warm lane, and primary return
# ---------------------------------------------------------------------------


def test_cross_lane_cooldown_preroute_sticky_warm_and_primary_return(tmp_path: Path) -> None:
    clock = [10_000.0]
    calls: list[tuple[str, str, str | None]] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        calls.append((req.node_id, prov, req.resume_session))
        if req.node_id == "N1" and prov == "agy":
            return _res(rc=1, session_id="agy-1", stderr_tail="HTTP 429 RESOURCE_EXHAUSTED Retry-After: 600")
        if req.node_id == "N2":
            # Advance past agy's 600s cooldown right after N2 finishes on warm codex
            _write_verdict(req.node_dir, req.node_id, "PROCEED", "N2 warm on codex")
            return _res(rc=0, session_id="codex-l0-warm", final_text="N2 ok")
        if req.node_id == "N3" and prov == "codex":
            # Simulate agy cooldown already expired while codex now hits 5h limit!
            clock[0] += 700.0
            return _res(rc=1, session_id="codex-l0-warm", stderr_tail="You've hit your 5-hour limit")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", f"{req.node_id} on {prov}")
        sid = "codex-l0-warm" if (req.lane_id == "L0" and prov == "codex") else f"{prov}-{req.lane_id}-sess"
        return _res(rc=0, session_id=sid, final_text="ok")

    manifest = {
        "name": "sticky-preroute-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "failover": {
            "enabled": True,
            "auto_peers": False,
            "sticky_lane_switch": True,
            "proactive_rotate_after_s": 0,
            "peers": {
                "frontier_xhigh": [
                    {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh"},
                ]
            },
        },
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True},
        },
        "lanes": [
            {"id": "L0", "nodes": ["N1", "N2", "N3"]},
            {"id": "L1", "nodes": ["M1"]},
        ],
        "nodes": [
            {"id": "N1", "lane": "L0", "wave": 0, "prompt_text": "N1", "review_enabled": False},
            {"id": "M1", "lane": "L1", "wave": 1, "hard_deps": ["N1"], "prompt_text": "M1", "review_enabled": False},
            {"id": "N2", "lane": "L0", "wave": 1, "hard_deps": ["N1"], "prompt_text": "N2", "review_enabled": False},
            {"id": "N3", "lane": "L0", "wave": 2, "hard_deps": ["N2", "M1"], "prompt_text": "N3", "review_enabled": False},
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    backend = MockProviderBackend(
        handler=handler,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX},
    )
    runner = DagRunner(
        spec,
        backend=backend,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
        failover_clock=lambda: clock[0],
    )
    summary = runner.run(install_signals=False)
    assert summary.ok is True

    # 1. N1 hit agy 429 -> failed over to codex
    # 2. M1 on Lane L1 pre-routed STRAIGHT to codex (ZERO wasted agy calls!)
    m1_calls = [c for c in calls if c[0] == "M1"]
    assert len(m1_calls) == 1 and m1_calls[0][1] == "codex"
    # 3. N2 on Lane L0 stayed sticky & WARM on codex (resumed codex-l0-warm!)
    n2_calls = [c for c in calls if c[0] == "N2"]
    assert len(n2_calls) == 1 and n2_calls[0] == ("N2", "codex", "codex-l0-warm")
    # 4. N3 hit codex 5h limit after agy cooldown expired -> returned seamlessly to agy with fresh session!
    n3_calls = [c for c in calls if c[0] == "N3"]
    assert [(p, sid) for _, p, sid in n3_calls] == [("codex", "codex-l0-warm"), ("agy", None)]


# ---------------------------------------------------------------------------
# 5. Proactive rotation before hitting a 5-hour rolling window
# ---------------------------------------------------------------------------


def test_proactive_session_age_rotation_before_5h_wall(tmp_path: Path) -> None:
    clock = [50_000.0]
    calls: list[tuple[str, str]] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        calls.append((req.node_id, prov))
        if req.node_id == "N1":
            # After N1 finishes, advance virtual clock by 4h 35m (past 4.5h proactive threshold)
            clock[0] += 16_500.0
        else:
            assert "proactive rotation" in req.prompt_text.lower()
            assert req.resume_session is None
        _write_verdict(req.node_dir, req.node_id, "PROCEED", "ok")
        return _res(rc=0, session_id=f"{prov}-sess", final_text="ok")

    manifest = {
        "name": "proactive-5h-rotate",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "failover": {"enabled": True, "proactive_rotate_after_s": 16200},
        "models": {
            "executor": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "warm_resume": True},
        },
        "lanes": [{"id": "L0", "nodes": ["N1", "N2"]}],
        "nodes": [
            {"id": "N1", "lane": "L0", "wave": 0, "prompt_text": "N1", "review_enabled": False},
            {"id": "N2", "lane": "L0", "wave": 1, "hard_deps": ["N1"], "prompt_text": "N2", "review_enabled": False},
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    events: list[dict[str, Any]] = []
    backend = MockProviderBackend(
        handler=handler,
        available_providers={ProviderKind.CODEX, ProviderKind.AGY, ProviderKind.CLAUDE},
    )
    runner = DagRunner(
        spec,
        backend=backend,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
        event_sink=events.append,
        failover_clock=lambda: clock[0],
    )
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    # N1 ran on codex, then N2 proactively rotated directly to agy with zero failed turns!
    assert calls == [("N1", "codex"), ("N2", "agy")]
    fo_events = [e for e in events if e["kind"] == "MODEL_FAILOVER"]
    assert len(fo_events) == 1
    assert fo_events[0]["trigger"] == FailoverTrigger.PROACTIVE_SESSION_AGE.value
    assert fo_events[0]["pre_route"] is True


# ---------------------------------------------------------------------------
# 6. Preserving active fast-worker hardware jobs across failover vs cleanup on exhaustion
# ---------------------------------------------------------------------------


def test_quota_failover_preserves_active_hw_jobs_and_cleans_on_exhaustion(tmp_path: Path) -> None:
    reconciled_reasons: list[str] = []

    def handler_ok(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        assert req.hw_wait_file is not None
        wait_file = req.hw_wait_file
        if prov == "agy":
            # Agent registered a live fast-worker GPU job just before hitting HTTP 429
            record_hw_wait_jobs(wait_file, [{"job_id": "fw-gpu-42", "label": "N1-m5"}], owner=req.worker_owner)
            return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
        assert prov == "codex"
        # Active job wait file MUST still exist and be listed in the handoff prompt!
        assert wait_file.is_file()
        assert "fw-gpu-42" in req.prompt_text
        _write_verdict(req.node_dir, req.node_id, "PROCEED", "Picked up preserved GPU job")
        return _res(rc=0, session_id="codex-1", final_text="ok")

    manifest = {
        "name": "hw-preserve-failover",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_ok"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run GPU job", "review_enabled": False}],
    }
    spec_ok = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    runner_ok = DagRunner(
        spec_ok,
        backend=MockProviderBackend(handler=handler_ok, available_providers={ProviderKind.AGY, ProviderKind.CODEX}),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
    )
    runner_ok._reconcile = lambda reason, owner=None, force=False, **kw: reconciled_reasons.append(reason)  # type: ignore[method-assign]
    summary_ok = runner_ok.run(install_signals=False)
    assert summary_ok.ok is True
    # Only end-of-run reconciliation (NOT mid-failover cancellation!)
    assert not any("interrupted or failed" in r for r in reconciled_reasons)

    # Now test exhaustion: only AGY available -> failover exhausted -> hw_wait_file unlinked + reconciled!
    exhausted_reasons: list[str] = []
    manifest_ex = dict(manifest, run_dir=str(tmp_path / "run_exhausted"))
    spec_ex = load_dag_spec(manifest_ex, base_dir=tmp_path, check_files=False)
    wait_path_seen: list[Path] = []

    def handler_ex(req: ProviderRequest) -> ProviderResult:
        assert req.hw_wait_file is not None
        wf = req.hw_wait_file
        wait_path_seen.append(wf)
        record_hw_wait_jobs(wf, [{"job_id": "fw-gpu-99", "label": "N1-m5"}], owner="own")
        return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")

    events_ex: list[dict[str, Any]] = []
    runner_ex = DagRunner(
        spec_ex,
        backend=MockProviderBackend(handler=handler_ex, available_providers={ProviderKind.AGY}),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
        event_sink=events_ex.append,
    )
    runner_ex._reconcile = lambda reason, owner=None, force=False, **kw: exhausted_reasons.append(reason)  # type: ignore[method-assign]
    summary_ex = runner_ex.run(install_signals=False)
    assert summary_ex.ok is False
    assert any(e["kind"] == "MODEL_FAILOVER_EXHAUSTED" for e in events_ex)
    assert wait_path_seen and not wait_path_seen[0].exists()
    assert any("quota failover exhausted" in r for r in exhausted_reasons)


# ---------------------------------------------------------------------------
# 7. Blind-critic isolation & dynamic post-failover defense-audit disjointness
# ---------------------------------------------------------------------------


def test_blind_critic_isolation_and_defense_audit_disjointness(tmp_path: Path) -> None:
    calls: list[tuple[str, str, str]] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        calls.append((req.node_id, req.role, prov))
        if req.role == "exec":
            # Write a secret file in lanes/L0 to verify blind critics NEVER see lane files in handoffs
            lane_dir = req.run_dir / "lanes" / req.lane_id
            lane_dir.mkdir(parents=True, exist_ok=True)
            (lane_dir / "executor_scratch_secret.txt").write_text("do not leak to critic\n", encoding="utf-8")
            if prov == "agy":
                return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
            # Exec fails over to codex (openai family) and returns KILL!
            _write_verdict(req.node_dir, req.node_id, "KILL", "Failed invariant under codex")
            return _res(rc=0, session_id="codex-exec", final_text="killed")
        if req.role == "defense_audit":
            # Must NEVER run on codex (same family as post-failover executor!) -> pre-routed to claude!
            assert prov == "claude"
            assert "executor_scratch_secret.txt" not in req.prompt_text
            return _res(rc=0, session_id="claude-def", final_text=_defense_uphold_text(req.node_id))
        if req.role == "review":
            if prov == "codex":
                return _res(rc=1, stderr_tail="You've hit your 5-hour limit")
            assert "executor_scratch_secret.txt" not in req.prompt_text
            assert "Active / Preserved" not in req.prompt_text
            return _res(rc=0, session_id=f"{prov}-rev", final_text=_pass_review_text(req.node_id))
        return _res(rc=0, final_text="ok")

    manifest = {
        "name": "critic-isolation-disjoint",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {
            "forbid_repo_edits": False,
            "required_artifacts": ["verdict.json"],
            "defense_audit_on_kill": True,
            "defense_audit_enforce_family_disjoint": True,
            "defense_audit_enforce_capability_parity": True,
        },
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True},
            # Initially disjoint from agy (openai vs google), but collides once exec fails over to codex!
            "reviewer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "mode": "read-only"},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1", "review_enabled": True}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    backend = MockProviderBackend(
        handler=handler,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    runner = DagRunner(spec, backend=backend, retry_backoff_base_s=0.01, poll_interval_s=0.02)
    summary = runner.run(install_signals=False)

    assert summary.exec_counts.get("KILL") == 1
    assert summary.defense_counts.get(DefenseTag.UPHOLD_KILL.value) == 1
    assert summary.review_counts.get(ReviewTag.PASS.value) == 1
    # Verify defense_audit ran strictly on claude (never on post-failover executor family codex!)
    def_calls = [prov for _, role, prov in calls if role == "defense_audit"]
    assert def_calls == ["claude"]
    # Verify blind handoff JSON records blind_isolated=True and zero lane_files/hw_jobs
    def_handoffs = sorted((spec.run_dir / "handoffs").glob("N1_defense_audit_*.json"))
    assert def_handoffs
    data = json.loads(def_handoffs[0].read_text(encoding="utf-8"))
    assert data["blind_isolated"] is True
    assert data["lane_files"] == []
    assert data["active_hw_jobs"] == []


def test_critic_family_disjoint_strict_vs_prefer(tmp_path: Path) -> None:
    manifest = {
        "name": "strict-vs-prefer",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False},
        "failover": {"preserve_critic_family_disjoint": "strict"},
        "models": {
            "executor": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh"},
            "reviewer": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "mode": "read-only"},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "N1"}],
    }
    spec_strict = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    reg_strict = FailoverRegistry(spec_strict.run_dir, spec_strict.failover)
    # Only AGY (current, exhausted) and CODEX (same family as executor) are available -> strict returns None
    sel_strict = reg_strict.select_candidate(
        spec=spec_strict,
        base_config=spec_strict.reviewer,  # type: ignore[arg-type]
        current_config=spec_strict.reviewer,  # type: ignore[arg-type]
        role="review",
        lane=spec_strict.lanes[0],
        node=spec_strict.nodes[0],
        tried={("agy", "gemini-4-neon-xhigh")},
        is_available=lambda p: p in {ProviderKind.AGY, ProviderKind.CODEX},
    )
    assert sel_strict is None

    # Under "prefer", allows fallback to same family ONLY when no disjoint peer exists, flagging degraded=True
    manifest["failover"] = {"preserve_critic_family_disjoint": "prefer"}
    spec_prefer = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    reg_prefer = FailoverRegistry(spec_prefer.run_dir, spec_prefer.failover)
    sel_prefer = reg_prefer.select_candidate(
        spec=spec_prefer,
        base_config=spec_prefer.reviewer,  # type: ignore[arg-type]
        current_config=spec_prefer.reviewer,  # type: ignore[arg-type]
        role="review",
        lane=spec_prefer.lanes[0],
        node=spec_prefer.nodes[0],
        tried={("agy", "gemini-4-neon-xhigh")},
        is_available=lambda p: p in {ProviderKind.AGY, ProviderKind.CODEX},
    )
    assert sel_prefer is not None
    cfg_p, _, meta_p = sel_prefer
    assert cfg_p.provider == ProviderKind.CODEX
    assert meta_p["family_disjoint_degraded"] is True


# ---------------------------------------------------------------------------
# 8. Native workflow DI (AsyncAgentBackend + CompositeProviderBackend) failover
# ---------------------------------------------------------------------------


class _FakeWorkflowAgent:
    _seq = 0

    def __init__(self, *, role: str, type_name: str, workspace: str, model: str, handler: Any) -> None:
        _FakeWorkflowAgent._seq += 1
        self.role = role
        self.type_name = type_name
        self.workspace = workspace
        self.model = model
        self.handler = handler
        self.conversation_id = f"wf-conv-{_FakeWorkflowAgent._seq}"

    async def __call__(self, prompt: str, schema: Any) -> Any:
        return await self.handler(self, prompt, schema)


def test_workflow_bridge_native_agy_to_codex_and_codex_to_native_agy(tmp_path: Path) -> None:
    """Tests bidirectional seamless failover between native AsyncAgentBackend (AGY) and Codex peer."""
    created_agents: list[_FakeWorkflowAgent] = []
    fallback_calls: list[str] = []

    async def _run() -> None:
        loop = asyncio.get_running_loop()

        # Case A: Native AGY raises HTTP 429 RESOURCE_EXHAUSTED -> handle evicted & immediate failover to codex
        async def agy_fail_429(handle: _FakeWorkflowAgent, prompt: str, schema: Any) -> str:
            raise RuntimeError("HTTP 429 RESOURCE_EXHAUSTED: Resource has been exhausted")

        def factory_a(**kwargs: Any) -> _FakeWorkflowAgent:
            a = _FakeWorkflowAgent(handler=agy_fail_429, **kwargs)
            created_agents.append(a)
            return a

        def codex_ok(req: ProviderRequest) -> ProviderResult:
            fallback_calls.append(f"A:{req.role_config.provider.value}:{req.role_config.model}")
            _write_verdict(req.node_dir, req.node_id, "PROCEED", "Codex took over from native AGY")
            return _res(rc=0, session_id="codex-ok", final_text="ok")

        async_backend_a = AsyncAgentBackend(factory_a, loop=loop, poll_s=0.02)
        composite_a = CompositeProviderBackend(
            overrides={ProviderKind.AGY: async_backend_a},
            default=MockProviderBackend(handler=codex_ok, available_providers={ProviderKind.CODEX}),
        )
        m_a = {
            "name": "wf-agy-to-codex",
            "repo_dir": str(tmp_path),
            "run_dir": str(tmp_path / "run_a"),
            "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
            "models": {
                "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True},
            },
            "lanes": [{"id": "L0", "nodes": ["N1"]}],
            "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Execute N1", "review_enabled": False}],
        }
        spec_a = load_dag_spec(m_a, base_dir=tmp_path, check_files=False)
        runner_a = DagRunner(spec_a, backend=composite_a, retry_backoff_base_s=30.0, poll_interval_s=0.02)
        summary_a = await asyncio.to_thread(runner_a.run, install_signals=False)
        assert summary_a.ok is True
        assert fallback_calls == ["A:codex:gpt-6.3-astra"]
        # Evicted cached handle on error
        assert len(async_backend_a._handles) == 0
        async_backend_a.close()

        # Case B: Codex hits 5-hour limit -> immediate failover into native AsyncAgentBackend (AGY)
        async def agy_succeed(handle: _FakeWorkflowAgent, prompt: str, schema: Any) -> str:
            assert "Seamless Model Failover Handoff" in prompt
            _write_verdict(tmp_path / "run_b" / "N1", "N1", "PROCEED", "Native AGY took over from Codex")
            return "ok"

        def factory_b(**kwargs: Any) -> _FakeWorkflowAgent:
            a = _FakeWorkflowAgent(handler=agy_succeed, **kwargs)
            created_agents.append(a)
            return a

        def codex_5h(req: ProviderRequest) -> ProviderResult:
            fallback_calls.append(f"B:{req.role_config.provider.value}")
            return _res(rc=1, stderr_tail="5-hour usage limit reached, resets in 4h 50m")

        async_backend_b = AsyncAgentBackend(factory_b, loop=loop, poll_s=0.02)
        composite_b = CompositeProviderBackend(
            overrides={ProviderKind.AGY: async_backend_b},
            default=MockProviderBackend(handler=codex_5h, available_providers={ProviderKind.CODEX}),
        )
        m_b = {
            "name": "wf-codex-to-agy",
            "repo_dir": str(tmp_path),
            "run_dir": str(tmp_path / "run_b"),
            "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
            "models": {
                "executor": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "warm_resume": True},
            },
            "lanes": [{"id": "L0", "nodes": ["N1"]}],
            "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Execute N1", "review_enabled": False}],
        }
        spec_b = load_dag_spec(m_b, base_dir=tmp_path, check_files=False)
        runner_b = DagRunner(spec_b, backend=composite_b, retry_backoff_base_s=30.0, poll_interval_s=0.02)
        summary_b = await asyncio.to_thread(runner_b.run, install_signals=False)
        assert summary_b.ok is True
        assert "B:codex" in fallback_calls
        assert created_agents[-1].model == "inherit"
        async_backend_b.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 9. Unavailable provider skipping, --resume persistence, input_digest invariance, CLI flags
# ---------------------------------------------------------------------------


def test_unavailable_providers_skipped_cleanly(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        calls.append(prov)
        if prov == "agy":
            return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", "Claude peer handled directly")
        return _res(rc=0, session_id="claude-1", final_text="ok")

    manifest = {
        "name": "skip-missing-cli",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh"},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "N1", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    # Codex is NOT available -> must skip straight from agy to claude!
    backend = MockProviderBackend(
        handler=handler,
        available_providers={ProviderKind.AGY, ProviderKind.CLAUDE},
    )
    runner = DagRunner(spec, backend=backend, retry_backoff_base_s=0.01, poll_interval_s=0.02)
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert calls == ["agy", "claude"]


def test_resume_failover_state_persistence_input_digest_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_manifest = {
        "name": "resume-cli-failover",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True},
        },
        "lanes": [{"id": "L0", "nodes": ["N1", "N2"]}],
        "nodes": [
            {"id": "N1", "lane": "L0", "wave": 0, "prompt_text": "N1", "review_enabled": False},
            {"id": "N2", "lane": "L0", "wave": 1, "hard_deps": ["N1"], "prompt_text": "N2", "review_enabled": False},
        ],
    }
    modified_manifest = json.loads(json.dumps(base_manifest))
    modified_manifest["failover"] = {"enabled": True, "default_cooldown_s": 7200}
    modified_manifest["models"]["executor"]["fallbacks"] = [
        {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh"}
    ]
    spec1 = load_dag_spec(base_manifest, base_dir=tmp_path, check_files=False)
    spec2 = load_dag_spec(modified_manifest, base_dir=tmp_path, check_files=False)
    # Operational failover config edits MUST NOT break `--resume` input_digest!
    assert input_digest(spec1) == input_digest(spec2)

    # Persist cooldown + sticky lane on run 1 (stop after N1 via pause), then resume and confirm N2 pre-routes cleanly!
    clock = [20_000.0]
    store_holder: list[BeaconStore] = []
    calls: list[tuple[str, str]] = []

    def handler_r1(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        calls.append((req.node_id, prov))
        if req.node_id == "N1" and prov == "agy":
            return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED Retry-After: 3600")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", "done")
        if req.node_id == "N1" and store_holder:
            store_holder[0].request_pause(detach=True, reason="test detach after failover")
        return _res(rc=0, session_id="codex-persisted", final_text="ok")

    runner1 = DagRunner(
        spec1,
        backend=MockProviderBackend(handler=handler_r1, available_providers={ProviderKind.AGY, ProviderKind.CODEX}),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
        failover_clock=lambda: clock[0],
    )
    store_holder.append(runner1.store)
    sum1 = runner1.run(install_signals=False)
    assert sum1.paused is True
    assert (spec1.run_dir / "beacons" / "failover_state.json").is_file()

    # Clear detach pause and resume with a fresh DagRunner using spec2 (changed failover config!)
    runner1.store.clear_pause()
    clock[0] += 30.0
    runner2 = DagRunner(
        spec2,
        backend=MockProviderBackend(handler=handler_r1, available_providers={ProviderKind.AGY, ProviderKind.CODEX}),
        retry_backoff_base_s=0.01,
        poll_interval_s=0.02,
        failover_clock=lambda: clock[0],
    )
    sum2 = runner2.run(resume=True, install_signals=False)
    assert sum2.ok is True
    # N2 ran directly on codex without ever re-hitting cooled-down agy!
    assert [c for c in calls if c[0] == "N2"] == [("N2", "codex")]

    # CLI validate --json & status --json report failover config and state
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(modified_manifest, indent=2), encoding="utf-8")
    assert cli_main(["validate", str(mpath), "--no-file-check", "--json"]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["failover"]["enabled"] is True
    assert val_out["failover"]["sticky_lane_switch"] is True

    assert cli_main(["status", str(spec1.run_dir), "--json"]) == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["failover"]["failover_count"] >= 1

    # CLI --no-failover disables failover cleanly
    mpath_nf = tmp_path / "dag_nf.json"
    nf_manifest = json.loads(json.dumps(base_manifest))
    nf_manifest["run_dir"] = str(tmp_path / "run_nf")
    nf_manifest["models"]["executor"] = {"provider": "mock"}
    mpath_nf.write_text(json.dumps(nf_manifest, indent=2), encoding="utf-8")
    assert cli_main(["run", str(mpath_nf), "--mock", "--no-failover", "--json"]) == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["failover"]["enabled"] is False


def test_subprocess_e2e_quota_failover_with_custom_fallback_binaries(tmp_path: Path) -> None:
    """Real SubprocessProviderBackend E2E: fake codex hits 5h limit via JSONL -> fake claude finishes with handoff."""
    import sys

    fake_codex = tmp_path / "fake_codex"
    fake_codex.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "prompt = sys.stdin.read()\n"
        "# Find node_dir from prompt and leave a partial artifact behind before hitting 5h limit\n"
        "for tok in prompt.split():\n"
        "    if tok.endswith('/N1') or tok.endswith('/N1`') or tok.endswith('/N1,'):\n"
        "        p = pathlib.Path(tok.strip('`.,:'))\n"
        "        if p.parent.exists():\n"
        "            p.mkdir(parents=True, exist_ok=True)\n"
        "            (p / 'step1.txt').write_text('partial-from-codex\\n', encoding='utf-8')\n"
        "            break\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'codex-t1'}), flush=True)\n"
        "print(json.dumps({'type': 'turn.failed', 'error': {'message': '5-hour usage limit reached; resets in 4h 30m'}}), flush=True)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o700)

    node_dir = tmp_path / "run" / "N1"
    fake_claude = tmp_path / "fake_claude"
    fake_claude.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "prompt = sys.stdin.read()\n"
        "assert 'Seamless Model Failover Handoff' in prompt, 'missing handoff packet'\n"
        f"nd = pathlib.Path({str(node_dir)!r})\n"
        "assert (nd / 'step1.txt').is_file(), 'partial artifact lost across subprocess failover'\n"
        "(nd / 'verdict.json').write_text(json.dumps({'node_id': 'N1', 'tag': 'PROCEED', 'summary': 'subprocess failover ok', 'hard_invariants_ok': True, 'negative_controls_passed': True}), encoding='utf-8')\n"
        "print(json.dumps({'type': 'result', 'session_id': 'claude-s1', 'result': 'BEACON_TAG=PROCEED', 'is_error': False}), flush=True)\n",
        encoding="utf-8",
    )
    fake_claude.chmod(0o700)

    manifest = {
        "name": "subprocess-e2e-failover",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "models": {
            "executor": {
                "provider": "codex",
                "model": "gpt-6.3-astra",
                "effort": "xhigh",
                "warm_resume": True,
                "binary": str(fake_codex),
                "fallbacks": [
                    {
                        "provider": "claude",
                        "model": "sonnet",
                        "effort": "xhigh",
                        "binary": str(fake_claude),
                    }
                ],
            }
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": f"Write results under {node_dir}", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    # Use REAL SubprocessProviderBackend (backend=None) with large retry backoff to verify zero-pause failover!
    t0 = time.monotonic()
    runner = DagRunner(spec, backend=None, retry_backoff_base_s=60.0, poll_interval_s=0.02)
    summary = runner.run(install_signals=False)
    elapsed = time.monotonic() - t0

    assert summary.ok is True
    assert elapsed < 10.0
    assert summary.failover["failover_count"] == 1
    assert (node_dir / "step1.txt").read_text(encoding="utf-8").strip() == "partial-from-codex"
    ej = BeaconStore(spec.run_dir).read_json("N1")
    assert ej["effective_provider"] == "claude"
    assert ej["effective_model"] == "sonnet"


def test_plan_steal_failover_and_transient_exhaustion(tmp_path: Path) -> None:
    """Tests failover across plan & steal roles plus transient-exhaustion failover after max_retries."""
    attempts: list[tuple[str, str]] = []

    def handler(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        attempts.append((req.role, prov))
        if req.role == "plan":
            if prov == "agy":
                return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
            return _res(
                rc=0,
                session_id="codex-plan",
                final_text='```json\n{"node_id": "N1", "verdict": "READY", "summary": "plan ok"}\n```',
            )
        if req.role == "exec":
            # Simulate persistent transient 503 on codex (max_retries=1 -> 2 attempts on codex, then failover to claude!)
            if prov == "codex":
                return _res(rc=1, stderr_tail="HTTP 503 service unavailable upstream overloaded")
            _write_verdict(req.node_dir, req.node_id, "PROCEED", "Recovered after transient exhaustion")
            return _res(rc=0, session_id="claude-exec", final_text="ok")
        if req.role == "steal":
            if prov == "codex":
                return _res(rc=1, stderr_tail="You've hit your 5-hour limit")
            steal_dir = req.node_dir / "steal"
            steal_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "node_id": req.node_id,
                "verdict": "RIND",
                "summary": "steal failover ok",
                "juice": [],
                "rind": ["nothing left"],
                "micro_probes": [],
                "proposed_tickets": [],
                "created_tickets": [],
                "registry_writebacks": [],
            }
            (steal_dir / "steal.json").write_text(json.dumps(payload), encoding="utf-8")
            return _res(rc=0, session_id="claude-steal", final_text=f"```json\n{json.dumps(payload)}\n```")
        return _res(rc=0, final_text=_pass_review_text(req.node_id))

    manifest = {
        "name": "multi-role-and-transient-failover",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "steal": {"enabled": True, "on": ["PROCEED"]},
        "failover": {"enabled": True, "failover_on_transient_exhausted": True},
        "models": {
            "planner": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "mode": "read-only"},
            "executor": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "max_retries": 1},
            "stealer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh"},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [
            {
                "id": "N1",
                "lane": "L0",
                "prompt_text": "Run N1",
                "plan_enabled": True,
                "review_enabled": False,
                "steal_enabled": True,
            }
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    backend = MockProviderBackend(
        handler=handler,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    runner = DagRunner(spec, backend=backend, retry_backoff_base_s=0.01, poll_interval_s=0.02)
    summary = runner.run(install_signals=False)

    assert summary.ok is True
    assert summary.plan_counts.get("READY") == 1
    assert summary.steal_counts.get("RIND") == 1
    # Plan failed over immediately agy -> codex
    assert [p for r, p in attempts if r == "plan"] == ["agy", "codex"]
    # Exec retried transient 503 once on codex (attempt 0 + attempt 1), THEN failed over to claude!
    assert [p for r, p in attempts if r == "exec"] == ["codex", "codex", "claude"]
    # Steal saw codex's cooldown or 5h limit and finished cleanly on claude!
    steal_provs = [p for r, p in attempts if r == "steal"]
    assert steal_provs and steal_provs[-1] == "claude"


def test_subprocess_availability_honors_explicit_binary_with_empty_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #2: SubprocessProviderBackend.is_provider_available must forward FallbackTarget.binary
    so explicit fallback binaries work on clean Linux CI hosts without global CLIs on PATH."""
    import sys

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    fake_codex = tmp_path / "fake_codex"
    fake_codex.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "print(json.dumps({'type': 'turn.failed', 'error': {'message': '5-hour usage limit reached'}}), flush=True)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o700)

    node_dir = tmp_path / "run" / "N1"
    fake_claude = tmp_path / "fake_claude"
    fake_claude.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"nd = pathlib.Path({str(node_dir)!r})\n"
        "nd.mkdir(parents=True, exist_ok=True)\n"
        "(nd / 'verdict.json').write_text(json.dumps({'node_id': 'N1', 'tag': 'PROCEED', 'summary': 'empty-path ok', 'hard_invariants_ok': True, 'negative_controls_passed': True}), encoding='utf-8')\n"
        "print(json.dumps({'type': 'result', 'session_id': 'c1', 'result': 'ok', 'is_error': False}), flush=True)\n",
        encoding="utf-8",
    )
    fake_claude.chmod(0o700)

    empty_env = {"PATH": "", "HOME": str(tmp_path)}
    backend = SubprocessProviderBackend(base_env=empty_env)
    assert backend.is_provider_available(ProviderKind.CLAUDE) is False
    assert backend.is_provider_available(ProviderKind.CLAUDE, binary=str(fake_claude)) is True
    assert backend.is_provider_available(ProviderKind.CLAUDE, binary=str(tmp_path / "missing_bin")) is False

    manifest = {
        "name": "empty-path-subprocess",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "models": {
            "executor": {
                "provider": "codex",
                "model": "gpt-6.3-astra",
                "effort": "xhigh",
                "binary": str(fake_codex),
                "fallbacks": [
                    {"provider": "claude", "model": "sonnet", "effort": "xhigh", "binary": str(fake_claude)}
                ],
            }
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    summary = DagRunner(spec, backend=backend, retry_backoff_base_s=60.0, poll_interval_s=0.02).run(install_signals=False)
    assert summary.ok is True
    assert summary.failover["failover_count"] == 1
    assert BeaconStore(spec.run_dir).read_json("N1")["effective_provider"] == "claude"


def test_classifier_false_positive_hardening_and_reset_time_edge_cases() -> None:
    """P1 #3: Guard against JSONL transcript false positives, bare 'at 0', '500ms', Retry-After units,
    UTC clock offsets, and newly covered limit phrasings."""
    # 1. Non-error JSONL transcript lines mentioning quota/5h limit must NOT trigger cooldown on ordinary rc=1.
    transcript_stdout = "\n".join(
        [
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "Testing HTTP 429 RESOURCE_EXHAUSTED and 5-hour usage limit"}}),
            json.dumps({"type": "tool_result", "content": "You've hit your limit; resets in 4h 30m"}),
        ]
    )
    cls_fp = classify_failover_error(_res(rc=1, stdout_tail=transcript_stdout, stderr_tail="AssertionError: expected 1 == 2"))
    assert cls_fp.trigger == FailoverTrigger.NONE

    # 2. Bare "resets at 0" or "try again at 2" must NOT trip WINDOW_LIMIT.
    assert classify_failover_error(_res(rc=1, stderr_tail="Error: counter resets at 0")).trigger == FailoverTrigger.NONE
    assert classify_failover_error(_res(rc=1, stderr_tail="Error: try again at 2")).trigger == FailoverTrigger.NONE

    # 3. Reset-duration edge cases: "Retry-After: 4 hours" -> 14400s, "500ms" -> None, UTC clock exact.
    assert parse_reset_seconds("Retry-After: 4 hours") == 14400.0
    assert parse_reset_seconds("Retry-After: 30 minutes") == 1800.0
    assert parse_reset_seconds("Please try again in 500ms") is None
    now_est = datetime(2026, 12, 17, 7, 0, tzinfo=timezone.utc).astimezone(
        datetime(2026, 12, 17, 2, 0).astimezone().tzinfo
    )
    # 07:00 UTC -> 14:00 UTC is ALWAYS 7 hours (25200s) regardless of host local timezone!
    assert parse_reset_seconds("Limit resets at 14:00 (UTC)", now=now_est) == 25200.0
    assert parse_reset_seconds("Limit resets 11am UTC", now=now_est) == 14400.0

    # 4. Positive phrasings previously missed: "reached your limit ... 35 minutes" & "usage_limit_reached".
    cls_min = classify_failover_error(_res(rc=1, stderr_tail="You've reached your limit. Resets in 35 minutes"))
    assert cls_min.trigger == FailoverTrigger.WINDOW_LIMIT
    assert cls_min.cooldown_s == 2100.0
    cls_snake = classify_failover_error(_res(rc=1, stderr_tail='{"error": {"code": "usage_limit_reached"}}'))
    assert cls_snake.trigger == FailoverTrigger.WINDOW_LIMIT


def test_fresh_run_archives_failover_state_and_handoffs(tmp_path: Path) -> None:
    """P1 #5: Fresh run (resume=False) in a reused run_dir archives failover_state.json & handoffs/."""
    calls = 0

    def handler(req: ProviderRequest) -> ProviderResult:
        nonlocal calls
        calls += 1
        if calls == 1 and req.role_config.provider == ProviderKind.AGY:
            return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", "ok")
        return _res(rc=0, session_id=f"s-{calls}", final_text="ok")

    manifest = {
        "name": "fresh-archive-failover",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "models": {"executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh"}},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    backend = MockProviderBackend(handler=handler, available_providers={ProviderKind.AGY, ProviderKind.CODEX})

    # Run 1 triggers failover and creates failover_state.json + handoffs/
    s1 = DagRunner(spec, backend=backend, retry_backoff_base_s=0.01, poll_interval_s=0.01).run(install_signals=False)
    assert s1.ok is True and s1.failover["failover_count"] == 1
    assert (spec.run_dir / "beacons" / "failover_state.json").is_file()
    assert list((spec.run_dir / "handoffs").glob("*.md"))

    # Run 2 (fresh, resume=False) succeeds on primary without failover; stale Run 1 state MUST be archived!
    s2 = DagRunner(spec, backend=backend, retry_backoff_base_s=0.01, poll_interval_s=0.01).run(
        resume=False, install_signals=False
    )
    assert s2.ok is True
    assert s2.failover["failover_count"] == 0
    assert BeaconStore(spec.run_dir).read_failover_snapshot()["failover_count"] == 0
    assert not (spec.run_dir / "handoffs").exists()
    archived_handoffs = list((spec.run_dir / "history").rglob("handoffs"))
    assert archived_handoffs, "Run 1 handoffs/ must be archived under history/"

    # Symlink guard on handoffs/
    target_dir = tmp_path / "outside"
    target_dir.mkdir()
    (spec.run_dir / "handoffs").symlink_to(target_dir)
    with pytest.raises(DagValidationError, match="symlink"):
        BeaconStore(spec.run_dir).initialize(spec, resume=False, mode="mock")


def test_pre_route_preserves_fresh_attempt_archival_for_fix(tmp_path: Path) -> None:
    """P1 #1: Pre-routing a Round-2 fix around a cooldown must NOT suppress archival of Round-1 fix.json."""
    fix_rounds_seen: list[tuple[int, bool]] = []
    review_calls = 0

    def handler(req: ProviderRequest) -> ProviderResult:
        nonlocal review_calls
        if req.role == "exec":
            _write_verdict(req.node_dir, req.node_id, "PROCEED", "initial")
            return _res(rc=0, session_id="e1", final_text="ok")
        if req.role == "review":
            review_calls += 1
            return _res(
                rc=0,
                session_id="r1",
                final_text='```json\n{"node_id": "N1", "verdict": "NEEDS_FIX", "summary": "fix it", "p0_blockers": ["b1"]}\n```',
            )
        if req.role == "fix":
            # Round 1 on agy leaves fix.json (and succeeds), then recheck fails with NEEDS_FIX ->
            # Round 2 pre-routes around a cooldown injected after Round 1.
            # When Round 2 starts, stale Round-1 fix.json MUST have been archived!
            fix_json_exists_at_start = (req.node_dir / "fix.json").is_file()
            rnd = 1 if len(fix_rounds_seen) == 0 else 2
            fix_rounds_seen.append((rnd, fix_json_exists_at_start))
            (req.node_dir / "fix.json").write_text(
                json.dumps({"node_id": "N1", "status": "FIXED", "summary": f"fixed r{rnd}", "rerun_executed": True}),
                encoding="utf-8",
            )
            if rnd == 1:
                # Cool down agy right before Round 2 fix so Round 2 pre-routes to codex!
                runner_ref[0].failover.record_cooldown(
                    ProviderKind.AGY,
                    "gemini-4-neon-xhigh",
                    provider_wide=True,
                    cooldown_s=3600.0,
                    reason="test pre-route before r2",
                    trigger=FailoverTrigger.QUOTA_EXHAUSTED,
                )
            return _res(rc=0, session_id=f"f-{rnd}", final_text="fixed")
        if req.role == "recheck":
            if len(fix_rounds_seen) == 1:
                return _res(
                    rc=0,
                    session_id="rc1",
                    final_text='```json\n{"node_id": "N1", "verdict": "NEEDS_FIX", "summary": "need r2", "p0_blockers": ["b2"]}\n```',
                )
            return _res(rc=0, session_id="rc2", final_text=_pass_review_text("N1"))
        return _res(rc=0, final_text=_pass_review_text("N1"))

    manifest = {
        "name": "pre-route-fix-archive",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "concurrency": {"max_fix_rounds": 2},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"], "require_review_anchors": False},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True},
            "reviewer": {"provider": "claude", "model": "sonnet", "effort": "xhigh", "warm_resume": True},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1"}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    backend = MockProviderBackend(
        handler=handler,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    runner = DagRunner(spec, backend=backend, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    runner_ref = [runner]
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert fix_rounds_seen == [(1, False), (2, False)], f"Stale Round-1 fix.json leaked into Round 2: {fix_rounds_seen}"


def test_critic_disjoint_pre_route_fail_closed_and_unanchored_confirm_handoff(tmp_path: Path) -> None:
    """P1 #7, P2 #8, P2 #10: Healthy reviewer pre-routes away from post-failover executor family,
    strict exhaustion fails closed without invoking same-family critic or outer 30s retry,
    and confirm handoffs exclude review.md/recheck.md/fix.json and redact $HOME in .md too."""
    seen_calls: list[tuple[str, str]] = []

    def handler_disjoint_ok(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        seen_calls.append((req.role, prov))
        if req.role == "exec":
            if prov == "agy":
                return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
            _write_verdict(req.node_dir, req.node_id, "PROCEED", "codex fallback")
            return _res(rc=0, session_id="c-exec", final_text="ok")
        return _res(rc=0, session_id="cl-rev", final_text=_pass_review_text("N1"))

    manifest = {
        "name": "critic-disjoint-preroute",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run1"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"], "require_review_anchors": False},
        "failover": {"enabled": True, "preserve_critic_family_disjoint": "strict"},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh"},
            "reviewer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "max_retries": 1},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1", "review_enabled": True}],
    }
    spec1 = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    b1 = MockProviderBackend(
        handler=handler_disjoint_ok,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    s1 = DagRunner(spec1, backend=b1, retry_backoff_base_s=0.01, poll_interval_s=0.01).run(install_signals=False)
    assert s1.ok is True
    # Exec failed over agy -> codex (openai); healthy reviewer primary codex MUST pre-route to claude (anthropic)!
    assert [p for r, p in seen_calls if r == "review"] == ["claude"]

    # Case B: Same setup, but claude unavailable -> strict review MUST fail closed WITHOUT invoking codex or retrying!
    seen_calls_b: list[tuple[str, str]] = []

    def handler_strict_exhaust(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        seen_calls_b.append((req.role, prov))
        if req.role == "exec" and prov == "agy":
            return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", "codex fallback")
        return _res(rc=0, session_id="c-exec", final_text="ok")

    manifest_b = {**manifest, "run_dir": str(tmp_path / "run2")}
    spec2 = load_dag_spec(manifest_b, base_dir=tmp_path, check_files=False)
    b2 = MockProviderBackend(
        handler=handler_strict_exhaust,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX},
    )
    t0 = time.monotonic()
    s2 = DagRunner(spec2, backend=b2, retry_backoff_base_s=60.0, poll_interval_s=0.01).run(install_signals=False)
    assert time.monotonic() - t0 < 5.0  # skipped outer 60s retry!
    assert [p for r, p in seen_calls_b if r == "review"] == []  # never invoked same-family codex!
    assert s2.review_counts.get("ERROR") == 1

    # Case C: Unanchored `confirm` handoff packet excludes review.md/recheck.md/fix.json and redacts $HOME in .md!
    node_dir = tmp_path / "run3" / "N1"
    node_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("verdict.json", "review.md", "recheck.md", "fix.json", "report.md"):
        (node_dir / fname).write_text("dummy\n", encoding="utf-8")
    spec3 = load_dag_spec({**manifest, "run_dir": str(tmp_path / "run3")}, base_dir=tmp_path, check_files=False)
    reg = FailoverRegistry(spec3.run_dir, spec3.failover)
    md_path, json_path, _ = write_failover_handoff(
        registry=reg,
        spec=spec3,
        lane=spec3.lanes[0],
        node=spec3.nodes[0],
        role="confirm",
        from_cfg=spec3.reviewer,
        to_cfg=RoleConfig(ProviderKind.CLAUDE, "sonnet", EffortLevel.XHIGH),
        classification=FailoverClassification(FailoverTrigger.FAMILY_DISJOINT, reason="disjoint"),
        prior_result=_res(rc=1, final_text="```json\n{\"backticks\": true}\n```"),
        active_node_dir=node_dir,
    )
    md_disk = md_path.read_text(encoding="utf-8")
    json_disk = json_path.read_text(encoding="utf-8")
    home_str = str(Path.home())
    if home_str and home_str != "/":
        assert home_str not in md_disk, "handoff .md on disk leaked $HOME"
        assert home_str not in json_disk, "handoff .json on disk leaked $HOME"
    for forbidden in ("review.md", "recheck.md", "fix.json"):
        assert forbidden not in md_disk, f"unanchored confirm handoff leaked {forbidden}"
        assert forbidden not in json_disk, f"unanchored confirm handoff json leaked {forbidden}"
    assert "````text" in md_disk  # dynamic fence protects embedded triple backticks!


def test_handoff_cleared_after_waiting_hw_resume_and_async_handle_evicted(tmp_path: Path) -> None:
    """P1 #6b & P2 #9: WAITING_HW resume does not duplicate handoff prompt on Turn 2, and
    AsyncAgentBackend evicts stale warm handles when forget_session is called on proactive rotation."""
    from fast_agent.workflow_bridge import AsyncAgentBackend

    # Part A: WAITING_HW resume clears active_handoff_prompt after Turn 1 on peer.
    peer_prompts: list[str] = []
    hw_done = {"ready": False}

    def handler_hw(req: ProviderRequest) -> ProviderResult:
        if req.role_config.provider == ProviderKind.AGY:
            return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
        peer_prompts.append(req.prompt_text)
        if len(peer_prompts) == 1:
            assert req.hw_wait_file is not None
            record_hw_wait_jobs(
                req.hw_wait_file,
                [{"job_id": "job-1", "label": "N1-gpu"}],
                owner=req.worker_owner,
            )
            hw_done["ready"] = True
            return _res(rc=0, session_id="codex-hw-1", final_text="submitted job-1")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", "hw done")
        return _res(rc=0, session_id="codex-hw-1", final_text="done")

    manifest = {
        "name": "hw-handoff-clear",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "models": {"executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True}},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run HW", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    backend = MockProviderBackend(handler=handler_hw, available_providers={ProviderKind.AGY, ProviderKind.CODEX})
    runner = DagRunner(
        spec,
        backend=backend,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.01,
        hw_poller=lambda _repo, ids: {j: {"job_id": j, "state": "SUCCEEDED", "rc": 0} for j in ids},
        hw_active_probe=lambda _repo, _owner: [],
    )
    summary = runner.run(install_signals=False)
    assert summary.ok is True
    assert len(peer_prompts) == 2
    assert "Seamless Model Failover Handoff" in peer_prompts[0]
    assert "Seamless Model Failover Handoff" not in peer_prompts[1]

    # Part B: AsyncAgentBackend.forget_session evicts cached warm handle on proactive rotation.
    created_handles: list[int] = []

    def _factory(**_kw: Any):
        idx = len(created_handles) + 1
        created_handles.append(idx)

        async def _call(prompt: str, schema: Any) -> str:
            return f"reply-{idx}"

        _call.conversation_id = f"cid-{idx}"  # type: ignore[attr-defined]
        return _call

    async def _run_async() -> None:
        loop = asyncio.get_running_loop()
        ab = AsyncAgentBackend(agent_factory=_factory, loop=loop, poll_s=0.01)
        req = ProviderRequest(
            node_id="N1",
            lane_id="L0",
            role="exec",
            role_config=RoleConfig(ProviderKind.AGY, "gemini-4-neon-xhigh", EffortLevel.XHIGH, warm_resume=True),
            repo_dir=tmp_path,
            run_dir=tmp_path,
            node_dir=tmp_path,
            prompt_text="hi",
            log_file=tmp_path / "a.log",
            timeout_s=10,
            session_role_key="exec",
        )
        from fast_agent.providers import ProcessTracker

        r1 = await asyncio.to_thread(ab.invoke, req, ProcessTracker())
        assert r1.session_id == "cid-1"
        ab.forget_session(ProviderKind.AGY, "L0", "exec")
        r2 = await asyncio.to_thread(ab.invoke, req, ProcessTracker())
        assert r2.session_id == "cid-2", "forget_session must evict stale warm handle"
        assert created_handles == [1, 2]

    asyncio.run(_run_async())


def test_survey_same_provider_guard_and_tier_alias_and_parser_fixes(tmp_path: Path) -> None:
    """P1 #4, P2 #11, P2 #12: Survey never crosses providers; agy/inherit crosses provider on
    transient exhaustion; codex/gpt-6.3-astra(high) -> frontier_high; light:* peers allowed;
    parse_agy_stream_json accepts type=='result' without 'status'."""
    # 1. Caliber tier: explicit HIGH on codex/gpt-6.3-astra -> frontier_high (not bumped to xhigh).
    assert infer_caliber_tier(RoleConfig(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.HIGH)) == "frontier_high"
    assert infer_caliber_tier(RoleConfig(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.XHIGH)) == "frontier_xhigh"

    # 2. agy/inherit on transient exhaustion selects cross-provider peer instead of self-failing over to agy!
    manifest = {
        "name": "alias-and-light-peers",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "failover": {
            "enabled": True,
            "peers": {"light:coding_hw": [{"provider": "agy", "model": "flash", "effort": "medium"}]},
        },
        "models": {"executor": {"provider": "agy", "model": "inherit", "effort": "xhigh"}},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    assert check_capability_parity(spec) == []  # light:coding_hw must NOT emit parity warning!
    reg = FailoverRegistry(spec.run_dir, spec.failover)
    sel = reg.select_candidate(
        spec=spec,
        base_config=spec.executor,
        current_config=spec.executor,
        role="exec",
        lane=spec.lanes[0],
        node=spec.nodes[0],
        tried={("agy", "inherit")},
        is_available=lambda _p, binary=None: True,
        prefer_cross_provider=True,
    )
    assert sel is not None and sel[0].provider != ProviderKind.AGY

    # 3. Survey allowed_providers blocks cross-provider failover so survey.json never pairs foreign session_id.
    sel_survey = reg.select_candidate(
        spec=spec,
        base_config=RoleConfig(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.XHIGH),
        current_config=RoleConfig(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.XHIGH),
        role="survey",
        lane=spec.lanes[0],
        node=spec.nodes[0],
        tried={("codex", "gpt-6.3-astra")},
        is_available=lambda _p, binary=None: True,
        allowed_providers=frozenset({ProviderKind.CODEX}),
    )
    assert sel_survey is None

    # 4. parse_agy_stream_json must NOT flag type=="result" without status as error, and clears final_text on error.
    sid_ok, txt_ok, usage_ok = parse_agy_stream_json(
        json.dumps({"type": "result", "conversation_id": "agy-1", "is_error": False}) + "\n"
    )
    assert sid_ok == "agy-1" and not usage_ok.get("is_error")
    _, txt_err, usage_err = parse_agy_stream_json(
        json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "partial"}})
        + "\n"
        + json.dumps({"event": "error", "error": {"message": "HTTP 429 RESOURCE_EXHAUSTED"}})
        + "\n"
    )
    assert usage_err.get("is_error") is True
    assert "RESOURCE_EXHAUSTED" in usage_err.get("error_text", "")
    assert txt_err == ""


def test_p0_post_failover_exec_error_and_fix_family_disjoint_enforced(tmp_path: Path) -> None:
    """P0-2: Non-zero post-failover exec ERROR still records node_exec_family so defense_audit and
    strict review never audit their own failed family; fix failover also adds its family to node_author_families."""
    seen: list[tuple[str, str]] = []

    def handler_exec_err(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        seen.append((req.role, prov))
        if req.role == "exec":
            if prov == "agy":
                return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
            # Codex takes over and fails with ordinary non-quota rc=1 -> ExecTag.ERROR!
            return _res(rc=1, stderr_tail="syntax error in user script", session_id="codex-err")
        if req.role == "defense_audit":
            return _res(
                rc=0,
                session_id="cl-def",
                final_text=(
                    '```json\n{"node_id": "N1", "round": "defense_audit", "verdict": "UPHOLD_KILL", '
                    '"summary": "confirmed", "defect_class": null, "rubric_variable_findings": [], '
                    '"spec_vs_trace_discrepancies": [], "inspection_anchors": ["verdict.json:1"]}\n```'
                ),
            )
        return _res(rc=0, session_id="ok", final_text=_pass_review_text("N1"))

    manifest = {
        "name": "p0-2-exec-error-family",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run1"),
        "audit": {
            "forbid_repo_edits": False,
            "required_artifacts": ["verdict.json"],
            "require_review_anchors": False,
            "defense_audit_on_kill": True,
            "defense_audit_enforce_family_disjoint": True,
            "defense_audit_require_anchors": False,
        },
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "max_retries": 0},
            "reviewer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "max_retries": 0},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1", "review_enabled": False}],
    }
    spec1 = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    # Part A: claude is available -> defense_audit MUST pre-route away from codex (openai) onto claude (anthropic)!
    backend1 = MockProviderBackend(
        handler=handler_exec_err,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    runner1 = DagRunner(spec1, backend=backend1, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    runner1.run(install_signals=False)
    assert runner1.failover.get_node_executor_family("N1", spec1.executor) == "openai"
    def_provs = [p for r, p in seen if r == "defense_audit"]
    assert def_provs == ["claude"], f"defense_audit must pre-route away from failed codex executor: {seen}"

    # Part B: without claude, defense_audit MUST fail closed and NEVER invoke codex!
    seen.clear()
    spec2 = load_dag_spec({**manifest, "run_dir": str(tmp_path / "run2")}, base_dir=tmp_path, check_files=False)
    backend2 = MockProviderBackend(
        handler=handler_exec_err,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX},
    )
    runner2 = DagRunner(spec2, backend=backend2, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    runner2.run(install_signals=False)
    assert [p for r, p in seen if r == "defense_audit"] == [], f"defense_audit must NOT invoke same-family codex: {seen}"

    # Part C: fix failover `agy -> codex` adds `openai` to node_author_families so strict confirm avoids BOTH google & openai.
    reg = FailoverRegistry(spec1.run_dir, spec1.failover)
    reg.record_node_executor_family("N2", RoleConfig(ProviderKind.AGY, "gemini-4-neon-xhigh", EffortLevel.XHIGH))
    reg.record_node_author_family("N2", RoleConfig(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.XHIGH))
    assert reg.get_node_author_families("N2", spec1.executor) == frozenset({"google", "openai"})
    spec_strict = load_dag_spec(
        {
            **manifest,
            "run_dir": str(tmp_path / "run3"),
            "failover": {"enabled": True, "preserve_critic_family_disjoint": "strict"},
            "lanes": [{"id": "L0", "nodes": ["N2"]}],
            "nodes": [{"id": "N2", "lane": "L0", "prompt_text": "Run N2"}],
        },
        base_dir=tmp_path,
        check_files=False,
    )
    sel = reg.select_candidate(
        spec=spec_strict,
        base_config=spec_strict.reviewer,
        current_config=spec_strict.reviewer,
        role="confirm",
        lane=spec_strict.lanes[0],
        node=spec_strict.nodes[0],
        tried={("codex", "gpt-6.3-astra")},
        is_available=lambda _p, binary=None: True,
    )
    assert sel is not None and sel[0].provider == ProviderKind.CLAUDE


def test_p0_unanchored_handoff_excludes_prev_steal_logs_and_defense_isolation(tmp_path: Path) -> None:
    """P0-3: Unanchored confirm/defense_audit handoffs exclude *.prev.json, steal/, and *.log;
    blind critic prompt_block never exposes <run_dir>/handoffs; defense_audit post-handoff prompt
    enforces ControlLeakageError."""
    manifest = {
        "name": "p0-3-unanchored-isolation",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {
            "forbid_repo_edits": False,
            "required_artifacts": ["verdict.json"],
            "defense_audit_on_kill": True,
            "defense_audit_enforce_family_disjoint": True,
            "defense_audit_require_anchors": False,
        },
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh"},
            "reviewer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh"},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1"}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    node_dir = spec.run_dir / "N1"
    node_dir.mkdir(parents=True, exist_ok=True)
    (node_dir / "steal").mkdir()
    for rel in (
        "verdict.json",
        "report.md",
        "review.prev.json",
        "fix.prev.json",
        "recheck.prev.json",
        "confirm.prev.json",
        "review.log",
        "exec.log",
        "steal/steal.json",
    ):
        (node_dir / rel).write_text("dummy\n", encoding="utf-8")

    reg = FailoverRegistry(spec.run_dir, spec.failover)
    md_path, json_path, prompt_block = write_failover_handoff(
        registry=reg,
        spec=spec,
        lane=spec.lanes[0],
        node=spec.nodes[0],
        role="defense_audit",
        from_cfg=spec.reviewer,
        to_cfg=RoleConfig(ProviderKind.CLAUDE, "sonnet", EffortLevel.XHIGH),
        classification=FailoverClassification(
            FailoverTrigger.QUOTA_EXHAUSTED,
            reason="quota exhausted",
            error_excerpt="SECRET_CONTROL_TOKEN_LEAK",
        ),
        prior_result=_res(rc=1, final_text="PRIOR_SECRET_DRAFT"),
        active_node_dir=node_dir,
    )
    md_disk = md_path.read_text(encoding="utf-8")
    json_disk = json_path.read_text(encoding="utf-8")
    for forbidden in (
        "review.prev.json",
        "fix.prev.json",
        "recheck.prev.json",
        "confirm.prev.json",
        "review.log",
        "exec.log",
        "steal.json",
    ):
        assert forbidden not in md_disk, f"leaked {forbidden} in handoff .md"
        assert forbidden not in json_disk, f"leaked {forbidden} in handoff .json"
        assert forbidden not in prompt_block, f"leaked {forbidden} in prompt_block"
    assert "handoffs/" not in prompt_block, "blind defense_audit prompt_block must not expose <run_dir>/handoffs"
    assert str(md_path) not in prompt_block and str(json_path) not in prompt_block
    assert "SECRET_CONTROL_TOKEN_LEAK" not in prompt_block
    assert "PRIOR_SECRET_DRAFT" not in prompt_block

    # Verify ControlLeakageError triggers inside _invoke_pausable if a forbidden control token enters handoff.
    spec2 = load_dag_spec(
        {**manifest, "run_dir": str(tmp_path / "run_ctrl")},
        base_dir=tmp_path,
        check_files=False,
    )
    def_calls: list[str] = []

    def handler_ctrl(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, req.node_id, "KILL", "killed")
            return _res(rc=0, session_id="e1", final_text="killed")
        if req.role == "defense_audit":
            def_calls.append(req.role_config.provider.value)
        return _res(rc=0, session_id="d1", final_text=_pass_review_text("N1"))

    backend_ctrl = MockProviderBackend(
        handler=handler_ctrl,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    runner_ctrl = DagRunner(
        spec2,
        backend=backend_ctrl,
        retry_backoff_base_s=0.01,
        poll_interval_s=0.01,
        defense_forbidden_control_tokens=("pre-routed",),  # deliberately matches failover handoff reason!
    )
    # Cool down codex so defense_audit pre-routes with reason "pre-routed around active cooldown..."
    runner_ctrl.failover.record_cooldown(
        ProviderKind.CODEX,
        "gpt-6.3-astra",
        provider_wide=True,
        cooldown_s=3600.0,
        reason="forced cooldown",
        trigger=FailoverTrigger.QUOTA_EXHAUSTED,
    )
    runner_ctrl.run(install_signals=False)
    assert def_calls == [], f"defense_audit must fail closed on ControlLeakageError without invoking backend: {def_calls}"
    dj = BeaconStore(spec2.run_dir).read_json("N1.defense")
    assert dj.get("rejection_reason") == "CONTROL_LEAKAGE_DETECTED"
    assert dj.get("backend_invoked") is False


def test_p0_concurrent_exec_fix_failover_preserves_sibling_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-1: Mid-turn failover on exec acquires _session_lock and never wipes a sibling fix thread's
    newly established live session or sticky target on a different provider."""
    import fast_agent.runner as runner_mod

    manifest = {
        "name": "p0-1-concurrent-session-lock",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"], "require_review_anchors": False},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    orig_write_handoff = runner_mod.write_failover_handoff
    sibling_ran = {"done": False}
    sibling_saw_cooldown = {"yes": False}

    def wrapped_write_handoff(**kwargs: Any):
        res_tuple = orig_write_handoff(**kwargs)
        # Simulate sibling `fix` thread on same `(L0, exec)` acquiring `_session_lock` during handoff I/O!
        if not sibling_ran["done"]:
            sibling_ran["done"] = True
            with runner._session_lock("L0", "exec"):
                sibling_saw_cooldown["yes"] = runner.failover.is_cooled_down(ProviderKind.AGY, "gemini-4-neon-xhigh") is not None
                runner.store.set_lane_session("L0", "exec", "claude-sibling-live-sid")
                runner.failover.set_session_provider("L0", "exec", ProviderKind.CLAUDE)
                runner.failover.set_sticky_target(
                    "L0",
                    "exec",
                    FallbackTarget(ProviderKind.CLAUDE, "sonnet", EffortLevel.XHIGH),
                    reason="sibling fix moved to claude",
                )
        return res_tuple

    monkeypatch.setattr(runner_mod, "write_failover_handoff", wrapped_write_handoff)

    def handler(req: ProviderRequest) -> ProviderResult:
        if req.role_config.provider == ProviderKind.AGY:
            return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
        _write_verdict(req.node_dir, req.node_id, "PROCEED", "done on peer")
        return _res(rc=0, session_id="codex-after-failover", final_text="ok")

    backend = MockProviderBackend(
        handler=handler,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    runner = DagRunner(spec, backend=backend, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    # Seed initial agy session so exec actually fails over from agy
    BeaconStore(spec.run_dir).initialize(spec, resume=False, mode="mock")
    runner.store.set_lane_session("L0", "exec", "agy-initial-sid")
    runner.failover.set_session_provider("L0", "exec", ProviderKind.AGY)

    # Check directly that during handoff I/O:
    # 1. Sibling immediately observed agy's cooldown (recorded before releasing `_session_lock`).
    # 2. Exec's post-handoff update did NOT clobber sibling's healthy claude sticky target!
    summary = runner.run(resume=True, install_signals=False)
    assert summary.ok is True
    assert sibling_ran["done"] is True
    assert sibling_saw_cooldown["yes"] is True, "Cooldown must be visible before _session_lock release"
    sticky_after = runner.failover.get_sticky_target("L0", "exec")
    assert sticky_after is not None and sticky_after.provider == ProviderKind.CLAUDE, (
        f"Exec failover clobbered sibling's healthy claude sticky target: {sticky_after}"
    )


def test_p1_truncated_jsonl_agy_recovery_clock_skew_proactive_disjoint_and_sticky_return(tmp_path: Path) -> None:
    """P1-1..P1-5 regression suite: truncated JSONL fragment, AGY error->SUCCESS recovery,
    near-boundary clock-skew reset parsing, 2-provider proactive critic disjoint preservation,
    and sticky-to-primary cold session reset + fresh-attempt pre-route handoff."""
    # P1-1: Truncated leading JSONL fragment from `out_txt[-2500:]` must NOT trigger quota/window cooldown.
    trunc_stdout = (
        'tool output saw HTTP 429 RESOURCE_EXHAUSTED and 5-hour usage limit in test fixture"}\n'
        + json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "tests failed"}})
        + "\n"
    )
    cls_trunc = classify_failover_error(_res(rc=1, stdout_tail=trunc_stdout, stderr_tail=""))
    assert cls_trunc.trigger == FailoverTrigger.NONE, f"Truncated JSONL fragment triggered false failover: {cls_trunc}"

    # P1-2: AGY mid-stream error followed by status=SUCCESS clears is_error; `"type": "error"` is detected.
    _, txt_rec, usage_rec = parse_agy_stream_json(
        json.dumps({"event": "error", "error": {"message": "transient hiccup"}})
        + "\n"
        + json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "recovered ok"}})
        + "\n"
    )
    assert usage_rec.get("is_error") is False and "error_text" not in usage_rec and txt_rec == "recovered ok"
    _, txt_terr, usage_terr = parse_agy_stream_json(
        json.dumps({"type": "error", "error": {"message": "HTTP 429 RESOURCE_EXHAUSTED"}}) + "\n"
    )
    assert usage_terr.get("is_error") is True and "RESOURCE_EXHAUSTED" in usage_terr.get("error_text", "") and txt_terr == ""

    # P1-3: Clock wraparound near reset boundary (10:59:35 or 11:00:05 for "resets 11am") -> 60s, NOT 86400s!
    now_before = datetime(2026, 12, 17, 10, 59, 35, tzinfo=timezone.utc)
    now_after = datetime(2026, 12, 17, 11, 0, 5, tzinfo=timezone.utc)
    assert parse_reset_seconds("You've hit your limit · resets 11am UTC", now=now_before) == 60.0
    assert parse_reset_seconds("You've hit your limit · resets 11am UTC", now=now_after) == 60.0
    assert parse_reset_seconds("resets 11:00 UTC", now=now_after) == 60.0
    cls_no_at = classify_failover_error(_res(rc=1, stderr_tail="resets 11am UTC"), now=now_before)
    assert cls_no_at.trigger == FailoverTrigger.WINDOW_LIMIT and cls_no_at.cooldown_s == 60.0

    # P1-4: 2-provider proactive 4.5h rotation on blind review under "prefer" keeps disjoint codex (no degradation).
    rev_provs: list[str] = []

    def handler_p14(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, req.node_id, "PROCEED", "ok")
            return _res(rc=0, session_id="e1", final_text="ok")
        rev_provs.append(req.role_config.provider.value)
        return _res(rc=0, session_id="r1", final_text=_pass_review_text("N1"))

    manifest_p14 = {
        "name": "p1-4-proactive-critic-disjoint",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_p14"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"], "require_review_anchors": False},
        "failover": {"enabled": True, "preserve_critic_family_disjoint": "prefer", "proactive_rotate_after_s": 100.0},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True},
            "reviewer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "warm_resume": True},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1"}],
    }
    spec_p14 = load_dag_spec(manifest_p14, base_dir=tmp_path, check_files=False)
    fake_now = [10_000.0]
    backend_p14 = MockProviderBackend(
        handler=handler_p14,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX},
    )
    runner_p14 = DagRunner(spec_p14, backend=backend_p14, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    runner_p14.failover._clock = lambda: fake_now[0]
    # Age codex's review session past proactive_rotate_after_s=100s
    runner_p14.failover.mark_session_used("L0", "review", ProviderKind.CODEX, "gpt-6.3-astra", started_at=9_000.0)
    sum_p14 = runner_p14.run(install_signals=False)
    assert sum_p14.ok is True
    assert rev_provs == ["codex"], f"Proactive rotation must NOT degrade blind review onto agy: {rev_provs}"
    assert runner_p14.failover.is_cooled_down(ProviderKind.CODEX, "gpt-6.3-astra") is None

    # P1-5: Sticky-to-primary return clears stale sticky session & provider so primary starts genuinely cold.
    manifest_p15 = {
        "name": "p1-5-sticky-return-cold",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_p15"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "warm_resume": True},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1", "review_enabled": False}],
    }
    spec_p15 = load_dag_spec(manifest_p15, base_dir=tmp_path, check_files=False)
    seen_resume_sids: list[str | None] = []

    def handler_p15(req: ProviderRequest) -> ProviderResult:
        seen_resume_sids.append(req.resume_session)
        _write_verdict(req.node_dir, req.node_id, "PROCEED", "recovered primary")
        return _res(rc=0, session_id="agy-fresh-sid", final_text="ok")

    backend_p15 = MockProviderBackend(
        handler=handler_p15,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX},
    )
    runner_p15 = DagRunner(spec_p15, backend=backend_p15, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    BeaconStore(spec_p15.run_dir).initialize(spec_p15, resume=False, mode="mock")
    # Simulate sticky on codex with stale codex session, now codex is cooled down and primary agy is healthy!
    runner_p15.failover.set_sticky_target(
        "L0", "exec", FallbackTarget(ProviderKind.CODEX, "gpt-6.3-astra", EffortLevel.XHIGH), reason="prior switch"
    )
    runner_p15.store.set_lane_session("L0", "exec", "codex-stale-sid")
    runner_p15.failover.set_session_provider("L0", "exec", ProviderKind.CODEX)
    runner_p15.failover.record_cooldown(
        ProviderKind.CODEX, "gpt-6.3-astra", provider_wide=True, cooldown_s=3600.0, reason="codex wall", trigger=FailoverTrigger.WINDOW_LIMIT
    )
    sum_p15 = runner_p15.run(resume=True, install_signals=False)
    assert sum_p15.ok is True
    assert seen_resume_sids == [None], f"Primary recovery must start cold, got resume_session={seen_resume_sids}"
    assert runner_p15.store.get_lane_session("L0", "exec") == "agy-fresh-sid"
    assert runner_p15.failover.get_sticky_target("L0", "exec") is None


def test_blind_review_p1_5_unanchored_exclude_files_match_path2_anchoring(tmp_path: Path) -> None:
    """P1-5: failover._UNANCHORED_EXCLUDE_FILES excludes fix.md, *.prev.md, verdict.prev.json, and
    defense_audit.prev.md so unanchored confirm/defense_audit handoffs never leak anchoring files."""
    from fast_agent.failover import (
        _UNANCHORED_EXCLUDE_FILES,
        FailoverClassification,
        FailoverRegistry,
        write_failover_handoff,
    )
    from fast_agent.runner import _ANCHORING_FILE_NAMES

    assert _ANCHORING_FILE_NAMES.issubset(_UNANCHORED_EXCLUDE_FILES)
    for extra in (
        "fix.md",
        "fix.prev.md",
        "review.prev.md",
        "recheck.prev.md",
        "confirm.prev.md",
        "verdict.prev.json",
        "defense_audit.prev.md",
    ):
        assert extra in _UNANCHORED_EXCLUDE_FILES

    run_dir = tmp_path / "run_p15_handoff"
    node_dir = run_dir / "N1"
    node_dir.mkdir(parents=True)
    (node_dir / "metrics.json").write_text('{"acc": 0.91}\n', encoding="utf-8")
    (node_dir / "verdict.json").write_text('{"node_id": "N1", "tag": "KILL"}\n', encoding="utf-8")
    excluded_samples = (
        "fix.md",
        "fix.prev.md",
        "review.prev.md",
        "recheck.prev.md",
        "confirm.prev.md",
        "verdict.prev.json",
        "defense_audit.prev.md",
    )
    for fname in excluded_samples:
        (node_dir / fname).write_text(f"ANCHORING_{fname}\n", encoding="utf-8")

    manifest = {
        "name": "p15-unanchored-handoff",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "audit": {"forbid_repo_edits": False},
        "models": {
            "executor": {"provider": "codex", "model": "gpt-5.4"},
            "reviewer": {"provider": "agy", "model": "gemini-4-neon-high", "mode": "read-only"},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1"}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path, check_files=False)
    reg = FailoverRegistry(run_dir, spec.failover)
    lane = spec.lane_by_id["L0"]
    node = spec.node_by_id["N1"]
    from_cfg = spec.effective_reviewer(lane)
    assert from_cfg is not None
    to_cfg = RoleConfig(provider=ProviderKind.CLAUDE, model="sonnet", mode="read-only")
    cls = FailoverClassification(trigger=FailoverTrigger.WINDOW_LIMIT, reason="429", cooldown_s=60.0)

    for role in ("defense_audit", "confirm"):
        md_path, json_path, _block = write_failover_handoff(
            registry=reg,
            spec=spec,
            lane=lane,
            node=node,
            role=role,
            from_cfg=from_cfg,
            to_cfg=to_cfg,
            classification=cls,
            prior_result=None,
            active_node_dir=node_dir,
        )
        md_txt = md_path.read_text(encoding="utf-8")
        j_data = json.loads(json_path.read_text(encoding="utf-8"))
        listed_paths = {item["path"] for item in j_data.get("node_files", [])}
        assert "metrics.json" in listed_paths
        assert "verdict.json" in listed_paths
        for fname in excluded_samples:
            assert fname not in listed_paths, f"{fname} leaked into {role} handoff JSON"
            assert fname not in md_txt, f"{fname} leaked into {role} handoff MD"


def test_role_provenance_defense_backend_invoked_stall_abort_and_long_trunc_jsonl(tmp_path: Path) -> None:
    """Self-review polish:
    1. plan, steal, and defense_audit beacons persist effective_provider/effective_model/failover_handoff,
       and strict family-disjoint defense_audit pre-route rejection records backend_invoked=False in both
       the defense beacon and DEFENSE_AUDIT_DONE event.
    2. StallAction.ABORT on exec/fix and non-retry terminal fix rc!=0 record node_exec_family /
       node_author_families (and StallAction.ABORT preserves failover_handoff).
    3. Single-line >=2400-char truncated JSONL tail does not trigger false quota cooldown, while
       genuine truncated JSONL error fields and short plain-text errors still classify."""
    # Part 1: Single-line >=2400-char truncated JSONL transcript tails (including Claude `"}]}}`
    # and escaped JSON payloads) vs genuine truncated error JSONL lines (case-insensitive & provider shapes).
    long_trunc_normal = (
        'tool_output_prefix_' + ("x" * 2450) + ' saw HTTP 429 RESOURCE_EXHAUSTED and 5-hour usage limit"}\n'
    )
    assert len(long_trunc_normal) >= 2400
    assert (
        classify_failover_error(_res(rc=1, stdout_tail=long_trunc_normal, stderr_tail="")).trigger
        == FailoverTrigger.NONE
    )
    long_trunc_claude_nested = (
        'claude_tool_result_'
        + ("a" * 2450)
        + ' saw HTTP 429 RESOURCE_EXHAUSTED and 5-hour usage limit"}]}}\n'
    )
    assert (
        classify_failover_error(_res(rc=1, stdout_tail=long_trunc_claude_nested, stderr_tail="")).trigger
        == FailoverTrigger.NONE
    )
    long_trunc_escaped_err = (
        'tool_result_'
        + ("b" * 2450)
        + ' \\"error\\": {\\"code\\": \\"usage_limit_reached\\", \\"message\\": \\"You hit your limit\\"}}"}]}}\n'
    )
    assert (
        classify_failover_error(_res(rc=1, stdout_tail=long_trunc_escaped_err, stderr_tail="")).trigger
        == FailoverTrigger.NONE
    )
    long_trunc_is_err = (
        'result_prefix_' + ("y" * 2450) + '", "is_error": true, "error": "HTTP 429 RESOURCE_EXHAUSTED"}\n'
    )
    assert (
        classify_failover_error(_res(rc=1, stdout_tail=long_trunc_is_err, stderr_tail="")).trigger
        == FailoverTrigger.QUOTA_EXHAUSTED
    )
    long_trunc_turn_failed = (
        'prefix_' + ("z" * 2450) + '", "type": "turn.failed", "message": "HTTP 429 RESOURCE_EXHAUSTED"}\n'
    )
    assert (
        classify_failover_error(_res(rc=1, stdout_tail=long_trunc_turn_failed, stderr_tail="")).trigger
        == FailoverTrigger.QUOTA_EXHAUSTED
    )
    long_trunc_lower_status = (
        'prefix_' + ("w" * 2450) + '", "status": "error", "message": "5-hour usage limit reached; resets in 4h"}\n'
    )
    assert (
        classify_failover_error(_res(rc=1, stdout_tail=long_trunc_lower_status, stderr_tail="")).trigger
        == FailoverTrigger.WINDOW_LIMIT
    )
    long_trunc_nested_err_obj = (
        'prefix_' + ("u" * 2450) + '", "error": {"code": "usage_limit_reached", "message": "You hit your limit"}}\n'
    )
    assert (
        classify_failover_error(_res(rc=1, stdout_tail=long_trunc_nested_err_obj, stderr_tail="")).trigger
        == FailoverTrigger.WINDOW_LIMIT
    )
    long_trunc_google_status = (
        'prefix_' + ("g" * 2450) + '", "status": "RESOURCE_EXHAUSTED", "message": "HTTP 429 RESOURCE_EXHAUSTED"}\n'
    )
    assert (
        classify_failover_error(_res(rc=1, stdout_tail=long_trunc_google_status, stderr_tail="")).trigger
        == FailoverTrigger.QUOTA_EXHAUSTED
    )
    long_trunc_anthropic_rl = (
        'prefix_' + ("r" * 2450) + '", "type": "rate_limit_error", "message": "HTTP 429 quota exceeded"}\n'
    )
    assert (
        classify_failover_error(_res(rc=1, stdout_tail=long_trunc_anthropic_rl, stderr_tail="")).trigger
        == FailoverTrigger.QUOTA_EXHAUSTED
    )

    # Part 2: plan + steal + defense_audit beacon provenance on failover, plus backend_invoked=False
    # when defense_audit fails closed on strict family disjointness.
    def handler_prov(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        if req.role == "plan":
            if prov == "codex":
                return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
            return _res(
                rc=0,
                session_id="cl-plan",
                final_text='```json\n{"node_id": "N1", "verdict": "READY", "summary": "plan ok"}\n```',
            )
        if req.role == "exec":
            _write_verdict(req.node_dir, req.node_id, "KILL", "killed intentionally")
            return _res(rc=0, session_id="agy-exec", final_text="killed")
        if req.role == "defense_audit":
            return _res(
                rc=0,
                session_id="cl-def",
                final_text=(
                    '```json\n{"node_id": "N1", "round": "defense_audit", "verdict": "UPHOLD_KILL", '
                    '"summary": "confirmed", "defect_class": null, "rubric_variable_findings": [], '
                    '"spec_vs_trace_discrepancies": [], "inspection_anchors": ["verdict.json:1"]}\n```'
                ),
            )
        if req.role == "steal":
            steal_dir = req.node_dir / "steal"
            steal_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "node_id": req.node_id,
                "verdict": "RIND",
                "summary": "steal ok",
                "juice": [],
                "rind": ["none"],
                "micro_probes": [],
                "proposed_tickets": [],
                "created_tickets": [],
                "registry_writebacks": [],
            }
            (steal_dir / "steal.json").write_text(json.dumps(payload), encoding="utf-8")
            return _res(rc=0, session_id="cl-steal", final_text=f"```json\n{json.dumps(payload)}\n```")
        return _res(rc=0, session_id="ok", final_text=_pass_review_text("N1"))

    manifest_prov = {
        "name": "provenance-plan-steal-defense",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_prov"),
        "audit": {
            "forbid_repo_edits": False,
            "required_artifacts": ["verdict.json"],
            "require_review_anchors": False,
            "defense_audit_on_kill": True,
            "defense_audit_enforce_family_disjoint": True,
            "defense_audit_require_anchors": False,
        },
        "steal": {"enabled": True, "on": ["KILL"]},
        "models": {
            "planner": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "mode": "read-only"},
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh"},
            "reviewer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh"},
            "stealer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh"},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [
            {
                "id": "N1",
                "lane": "L0",
                "prompt_text": "Run N1",
                "plan_enabled": True,
                "review_enabled": False,
                "steal_enabled": True,
            }
        ],
    }
    spec_prov = load_dag_spec(manifest_prov, base_dir=tmp_path, check_files=False)
    b_prov = MockProviderBackend(
        handler=handler_prov,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    runner_prov = DagRunner(spec_prov, backend=b_prov, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    runner_prov.run(install_signals=False)
    store_prov = BeaconStore(spec_prov.run_dir)
    pj = store_prov.read_json("N1.plan")
    assert pj["effective_provider"] == "agy" and pj["effective_model"] == "gemini-4-neon-xhigh" and pj.get("failover_handoff")
    dj = store_prov.read_json("N1.defense")
    assert dj["effective_provider"] == "claude" and dj["effective_model"] == "sonnet" and dj.get("failover_handoff")
    assert dj["backend_invoked"] is True
    sj = store_prov.read_json("N1.steal")
    assert sj["effective_provider"] == "agy" and sj["effective_model"] == "gemini-4-neon-xhigh" and sj.get("failover_handoff")

    # Part 2b: Strict family-disjoint defense_audit pre-route rejection records backend_invoked=False
    # in BOTH N1.defense.beacon.json and DEFENSE_AUDIT_DONE event!
    def handler_def_reject(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        if req.role == "exec":
            if prov == "agy":
                return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
            _write_verdict(req.node_dir, req.node_id, "KILL", "codex kill")
            return _res(rc=0, session_id="codex-exec", final_text="killed")
        raise AssertionError(f"backend must not be invoked for {req.role} on {prov}")

    manifest_def_reject = {
        "name": "defense-reject-backend-invoked-false",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_def_reject"),
        "audit": {
            "forbid_repo_edits": False,
            "required_artifacts": ["verdict.json"],
            "require_review_anchors": False,
            "defense_audit_on_kill": True,
            "defense_audit_enforce_family_disjoint": True,
            "defense_audit_require_anchors": False,
        },
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "max_retries": 0},
            "reviewer": {"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "max_retries": 0},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1", "review_enabled": False}],
    }
    spec_dr = load_dag_spec(manifest_def_reject, base_dir=tmp_path, check_files=False)
    b_dr = MockProviderBackend(handler=handler_def_reject, available_providers={ProviderKind.AGY, ProviderKind.CODEX})
    DagRunner(spec_dr, backend=b_dr, retry_backoff_base_s=0.01, poll_interval_s=0.01).run(install_signals=False)
    dj_dr = BeaconStore(spec_dr.run_dir).read_json("N1.defense")
    assert dj_dr["backend_invoked"] is False, f"expected backend_invoked=False on fail-closed reject: {dj_dr}"
    assert "effective_provider" not in dj_dr and "effective_model" not in dj_dr
    done_evts = [
        json.loads(ln)
        for ln in (spec_dr.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if '"DEFENSE_AUDIT_DONE"' in ln
    ]
    assert done_evts and done_evts[-1]["backend_invoked"] is False

    # Part 2c: If backend.invoke raises during defense_audit, _record_defense_exception records backend_invoked=True!
    def handler_def_exc(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            _write_verdict(req.node_dir, req.node_id, "KILL", "kill for exc test")
            return _res(rc=0, session_id="agy-e1", final_text="killed")
        raise RuntimeError("simulated backend transport crash after invoke")

    spec_dexc = load_dag_spec(
        {**manifest_def_reject, "run_dir": str(tmp_path / "run_def_exc")},
        base_dir=tmp_path,
        check_files=False,
    )
    b_dexc = MockProviderBackend(
        handler=handler_def_exc,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX},
    )
    DagRunner(spec_dexc, backend=b_dexc, retry_backoff_base_s=0.01, poll_interval_s=0.01).run(install_signals=False)
    dj_exc = BeaconStore(spec_dexc.run_dir).read_json("N1.defense")
    assert dj_exc["backend_invoked"] is True, f"backend exception must record backend_invoked=True: {dj_exc}"

    # Part 3: Non-retry terminal fix rc!=0 and StallAction.ABORT both record node_author_families /
    # node_exec_family and preserve failover_handoff.
    def handler_fix_fail(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        if req.role == "exec":
            _write_verdict(req.node_dir, req.node_id, "PROCEED", "done")
            return _res(rc=0, session_id="agy-e1", final_text="ok")
        if req.role == "review":
            return _res(
                rc=0,
                session_id="cl-r1",
                final_text='```json\n{"node_id": "N1", "verdict": "NEEDS_FIX", "summary": "fix it", "p0_blockers": ["b1"]}\n```',
            )
        if req.role == "fix":
            if prov == "agy":
                return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
            # Codex takes over fix and fails with non-quota rc=1 (max_retries=0 -> terminal ERROR return)
            return _res(rc=1, stderr_tail="user patch failed cleanly", session_id="codex-fix-err")
        return _res(rc=0, session_id="ok", final_text=_pass_review_text("N1"))

    manifest_ff = {
        "name": "fix-terminal-error-author-family",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_ff"),
        "concurrency": {"max_fix_rounds": 1},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"], "require_review_anchors": False},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "max_retries": 0},
            "reviewer": {"provider": "claude", "model": "sonnet", "effort": "xhigh", "max_retries": 0},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1"}],
    }
    spec_ff = load_dag_spec(manifest_ff, base_dir=tmp_path, check_files=False)
    b_ff = MockProviderBackend(
        handler=handler_fix_fail,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    runner_ff = DagRunner(spec_ff, backend=b_ff, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    runner_ff.run(install_signals=False)
    assert runner_ff.failover.get_node_author_families("N1", spec_ff.executor) == frozenset({"google", "openai"})

    # Part 3b: StallAction.ABORT on post-failover exec records node_exec_family and preserves failover_handoff.
    from fast_agent.watchdog import StallAction

    manifest_abort = {
        "name": "stall-abort-author-family",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_abort"),
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "watchdog": {"enabled": True, "poll_s": 0.05},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "max_retries": 0},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1", "review_enabled": False}],
    }
    spec_ab = load_dag_spec(manifest_abort, base_dir=tmp_path, check_files=False)
    abort_armed = {"codex": False}

    def handler_abort(req: ProviderRequest) -> ProviderResult:
        if req.role_config.provider == ProviderKind.AGY:
            return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
        abort_armed["codex"] = True
        return _res(rc=1, paused=True, session_id="codex-aborted")

    b_ab = MockProviderBackend(handler=handler_abort, available_providers={ProviderKind.AGY, ProviderKind.CODEX})
    runner_ab = DagRunner(spec_ab, backend=b_ab, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    assert runner_ab.watchdog is not None
    runner_ab.watchdog.action_for = lambda k: (  # type: ignore[method-assign]
        (StallAction.ABORT, "watchdog stall abort")
        if abort_armed["codex"] and k == "N1:exec"
        else (StallAction.NONE, "")
    )
    runner_ab.run(install_signals=False)
    assert runner_ab.failover.get_node_executor_family("N1", spec_ab.executor) == "openai"
    ej_ab = BeaconStore(spec_ab.run_dir).read_json("N1")
    assert ej_ab.get("failover_handoff"), f"StallAction.ABORT lost failover_handoff on exec beacon: {ej_ab}"

    # Part 3c: Quota exhaustion on post-failover fix (no peers left) still records node_author_families!
    def handler_fix_exhaust(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        if req.role == "exec":
            _write_verdict(req.node_dir, req.node_id, "PROCEED", "ok")
            return _res(rc=0, session_id="agy-e1", final_text="ok")
        if req.role == "review":
            return _res(
                rc=0,
                session_id="cl-r1",
                final_text='```json\n{"node_id": "N1", "verdict": "NEEDS_FIX", "summary": "fix it", "p0_blockers": ["b1"]}\n```',
            )
        if req.role == "fix":
            if prov == "agy":
                return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
            # Codex takes over fix and ALSO hits 5h limit with no peer left -> quota-exhaustion exit!
            return _res(rc=1, stderr_tail="You've hit your 5-hour limit")
        return _res(rc=0, session_id="ok", final_text=_pass_review_text("N1"))

    manifest_fex = {
        "name": "fix-quota-exhaust-author-family",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_fex"),
        "concurrency": {"max_fix_rounds": 1},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"], "require_review_anchors": False},
        "models": {
            "executor": {
                "provider": "agy",
                "model": "gemini-4-neon-xhigh",
                "effort": "xhigh",
                "max_retries": 0,
                "fallbacks": [{"provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh"}],
            },
            "reviewer": {"provider": "claude", "model": "sonnet", "effort": "xhigh", "max_retries": 0},
        },
        "failover": {"enabled": True, "auto_peers": False},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1"}],
    }
    spec_fex = load_dag_spec(manifest_fex, base_dir=tmp_path, check_files=False)
    b_fex = MockProviderBackend(
        handler=handler_fix_exhaust,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    runner_fex = DagRunner(spec_fex, backend=b_fex, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    runner_fex.run(install_signals=False)
    assert runner_fex.failover.get_node_author_families("N1", spec_fex.executor) == frozenset({"google", "openai"})

    # Part 3d: StallAction.ABORT on post-failover fix records node_author_families and preserves failover_handoff.
    manifest_fab = {
        "name": "stall-abort-fix-author-family",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_fab"),
        "concurrency": {"max_fix_rounds": 1},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"], "require_review_anchors": False},
        "watchdog": {"enabled": True, "poll_s": 0.05},
        "models": {
            "executor": {"provider": "agy", "model": "gemini-4-neon-xhigh", "effort": "xhigh", "max_retries": 0},
            "reviewer": {"provider": "claude", "model": "sonnet", "effort": "xhigh", "max_retries": 0},
        },
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "Run N1"}],
    }
    spec_fab = load_dag_spec(manifest_fab, base_dir=tmp_path, check_files=False)
    fix_abort_armed = {"codex": False}

    def handler_fix_abort(req: ProviderRequest) -> ProviderResult:
        prov = req.role_config.provider.value
        if req.role == "exec":
            _write_verdict(req.node_dir, req.node_id, "PROCEED", "ok")
            return _res(rc=0, session_id="agy-e1", final_text="ok")
        if req.role == "review":
            return _res(
                rc=0,
                session_id="cl-r1",
                final_text='```json\n{"node_id": "N1", "verdict": "NEEDS_FIX", "summary": "fix it", "p0_blockers": ["b1"]}\n```',
            )
        if req.role == "fix":
            if prov == "agy":
                return _res(rc=1, stderr_tail="HTTP 429 RESOURCE_EXHAUSTED")
            fix_abort_armed["codex"] = True
            return _res(rc=1, paused=True, session_id="codex-fix-aborted")
        return _res(rc=0, session_id="ok", final_text=_pass_review_text("N1"))

    b_fab = MockProviderBackend(
        handler=handler_fix_abort,
        available_providers={ProviderKind.AGY, ProviderKind.CODEX, ProviderKind.CLAUDE},
    )
    runner_fab = DagRunner(spec_fab, backend=b_fab, retry_backoff_base_s=0.01, poll_interval_s=0.01)
    assert runner_fab.watchdog is not None
    runner_fab.watchdog.action_for = lambda k: (  # type: ignore[method-assign]
        (StallAction.ABORT, "watchdog fix stall abort")
        if fix_abort_armed["codex"] and k == "N1:fix"
        else (StallAction.NONE, "")
    )
    runner_fab.run(install_signals=False)
    assert runner_fab.failover.get_node_author_families("N1", spec_fab.executor) == frozenset({"google", "openai"})
    fj_ab = BeaconStore(spec_fab.run_dir).read_json("N1.fix")
    assert fj_ab.get("failover_handoff"), f"StallAction.ABORT lost failover_handoff on fix beacon: {fj_ab}"





