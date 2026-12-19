"""Pure-CPU tests for normalized agent telemetry, provider parsers, warm-session transcript cursors, SQLite ledger, and CLI."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
import time
from typing import Any

import pytest

from fast_agent import cli
from fast_agent.beacons import atomic_write_text
from fast_agent.hw import record_hw_wait_jobs
from fast_agent.models import PermissionMode, ProviderKind, RoleConfig, load_dag_spec
from fast_agent.providers import (
    MockProviderBackend,
    ProcessTracker,
    ProviderRequest,
    ProviderResult,
    SubprocessProviderBackend,
    parse_agy_stream_json,
    parse_claude_stream_json,
    parse_codex_jsonl,
)
from fast_agent.runner import DagRunner
from fast_agent.telemetry import (
    NormalizedUsage,
    TelemetryLedger,
    TranscriptCursorTracker,
    TurnTelemetryRecord,
    compare_run_summaries,
    dumps_strict_json,
    estimate_cost_usd,
    load_pricing_table,
    normalize_provider_usage,
    parse_duration_sec,
    scan_local_transcripts,
    summarize_run_telemetry,
)
from fast_agent.workflow_bridge import AsyncAgentBackend


# ------------------------------------------------------------------ 1. Provider parsers & normalization


def test_codex_multi_turn_summing_and_inclusive_cache_normalization() -> None:
    """Codex sums ALL `turn.completed` usages and subtracts `cached_input_tokens` from inclusive `input_tokens`."""
    stream = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "th-codex-1", "model": "gpt-5.3-codex"}),
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 1000,
                        "cached_input_tokens": 200,
                        "cache_write_input_tokens": 0,
                        "output_tokens": 150,
                        "reasoning_output_tokens": 50,
                        "total_tokens": 1150,
                    },
                }
            ),
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 2500,
                        "cached_input_tokens": 2000,
                        "cache_write_input_tokens": 100,
                        "output_tokens": 300,
                        "reasoning_output_tokens": 120,
                        "total_tokens": 2800,
                    },
                }
            ),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "DONE"}}),
        ]
    )
    sid, msg, raw = parse_codex_jsonl(stream)
    assert sid == "th-codex-1"
    assert msg == "DONE"
    assert raw["input_tokens"] == 3500
    assert raw["cached_input_tokens"] == 2200
    assert raw["cache_write_input_tokens"] == 100
    assert raw["output_tokens"] == 450
    assert raw["reasoning_output_tokens"] == 170
    assert raw["llm_calls"] == 2
    assert raw["model"] == "gpt-5.3-codex"

    norm = normalize_provider_usage("codex", raw, model="gpt-5.3-codex")
    assert norm.uncached_input_tokens == 1300  # 3500 - 2200
    assert norm.cache_read_tokens == 2200
    assert norm.cache_write_tokens == 100
    assert norm.total_input_tokens == 3600
    assert norm.fresh_input_tokens == 1400
    assert norm.output_tokens == 450
    assert norm.reasoning_tokens == 170
    assert norm.total_tokens == 4050
    assert norm.llm_calls == 2
    assert norm.cache_hit_pct == round(100.0 * 2200 / 3600, 2)
    assert norm.reported_cost_usd is None
    assert norm.estimated_cost_usd is not None and norm.estimated_cost_usd > 0
    assert norm.effective_cost_usd == norm.estimated_cost_usd
    assert norm.cost_source == "estimated"


def test_claude_result_usage_model_usage_and_partial_stream_dedup_fallback() -> None:
    """Claude extracts result.usage + reported cost, modelUsage fallback, and deduplicated assistant fallback on crash."""
    # Case A: Full result event with cache_creation 5m/1h + thinking_tokens + reported total_cost_usd
    full_stream = "\n".join(
        [
            json.dumps({"type": "system", "session_id": "cl-full-1", "model": "claude-sonnet-4-5"}),
            json.dumps(
                {
                    "type": "result",
                    "session_id": "cl-full-1",
                    "result": "PASS",
                    "num_turns": 3,
                    "total_cost_usd": 0.0425,
                    "duration_ms": 4200,
                    "is_error": False,
                    "usage": {
                        "input_tokens": 500,
                        "cache_read_input_tokens": 4000,
                        "cache_creation_input_tokens": 1000,
                        "cache_creation": {
                            "ephemeral_5m_input_tokens": 700,
                            "ephemeral_1h_input_tokens": 300,
                        },
                        "output_tokens": 600,
                        "output_tokens_details": {"thinking_tokens": 250},
                    },
                    "modelUsage": {
                        "claude-sonnet-4-5": {
                            "inputTokens": 500,
                            "cacheReadInputTokens": 4000,
                            "cacheCreationInputTokens": 1000,
                            "outputTokens": 600,
                            "costUSD": 0.0425,
                        }
                    },
                }
            ),
        ]
    )
    sid, txt, raw = parse_claude_stream_json(full_stream)
    assert sid == "cl-full-1" and txt == "PASS"
    assert raw["num_turns"] == 3 and raw["total_cost_usd"] == 0.0425
    assert "modelUsage" in raw
    norm = normalize_provider_usage("claude", raw, model="claude-sonnet-4-5")
    assert norm.uncached_input_tokens == 500
    assert norm.cache_read_tokens == 4000
    assert norm.cache_write_tokens == 1000
    assert norm.cache_write_5m_tokens == 700
    assert norm.cache_write_1h_tokens == 300
    assert norm.total_input_tokens == 5500
    assert norm.output_tokens == 600
    assert norm.reasoning_tokens == 250
    assert norm.llm_calls == 3
    assert norm.reported_cost_usd == 0.0425
    assert norm.estimated_cost_usd is not None and norm.estimated_cost_usd > 0
    assert norm.effective_cost_usd == 0.0425
    assert norm.cost_source == "reported"

    # Case B: Interrupted/crashed stream WITHOUT a `result` event (streaming assistant updates share requestId)
    partial_stream = "\n".join(
        [
            json.dumps({"type": "system", "session_id": "cl-crash-1"}),
            # Same requestId emitted 3 times with increasing output_tokens -> must take max(output_tokens) once!
            json.dumps(
                {
                    "type": "assistant",
                    "session_id": "cl-crash-1",
                    "requestId": "req-1",
                    "message": {
                        "id": "msg-1",
                        "model": "claude-opus-4-6",
                        "usage": {
                            "input_tokens": 100,
                            "cache_read_input_tokens": 2000,
                            "cache_creation_input_tokens": 500,
                            "output_tokens": 12,
                        },
                    },
                }
            ),
            json.dumps(
                {
                    "type": "assistant",
                    "session_id": "cl-crash-1",
                    "requestId": "req-1",
                    "message": {
                        "id": "msg-1",
                        "model": "claude-opus-4-6",
                        "usage": {
                            "input_tokens": 100,
                            "cache_read_input_tokens": 2000,
                            "cache_creation_input_tokens": 500,
                            "output_tokens": 180,
                            "output_tokens_details": {"thinking_tokens": 90},
                        },
                    },
                }
            ),
            # Second distinct request
            json.dumps(
                {
                    "type": "assistant",
                    "session_id": "cl-crash-1",
                    "requestId": "req-2",
                    "message": {
                        "id": "msg-2",
                        "model": "claude-opus-4-6",
                        "usage": {
                            "input_tokens": 50,
                            "cache_read_input_tokens": 2500,
                            "cache_creation_input_tokens": 0,
                            "output_tokens": 220,
                        },
                    },
                }
            ),
        ]
    )
    psid, ptxt, praw = parse_claude_stream_json(partial_stream)
    assert psid == "cl-crash-1" and ptxt == ""
    pnorm = normalize_provider_usage("claude", praw)
    assert pnorm.uncached_input_tokens == 150
    assert pnorm.cache_read_tokens == 4500
    assert pnorm.cache_write_tokens == 500
    assert pnorm.output_tokens == 400  # 180 + 220 (NOT 12 + 180 + 220!)
    assert pnorm.reasoning_tokens == 90
    assert pnorm.llm_calls == 2
    assert pnorm.reported_cost_usd is None
    assert pnorm.estimated_cost_usd is not None and pnorm.estimated_cost_usd > 0


# ------------------------------------------------------------------ 2. TranscriptCursorTracker & WorkflowBridge


def _append_agy_planner_rows(transcript_path: Path, rows: list[dict[str, Any]]) -> None:
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    with transcript_path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_transcript_cursor_tracker_three_warm_turns_zero_double_count_and_rotation(tmp_path: Path) -> None:
    """3-turn warm AGY session deltas sum cleanly to exact full session total; truncation & missing files handled safely."""
    brain_dir = tmp_path / "brain"
    cid = "agy-warm-001"
    tpath = brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
    tracker = TranscriptCursorTracker(brain_dir=brain_dir)

    # Missing file degrades cleanly to {}
    assert tracker.read_delta("agy", "does-not-exist") == {}

    # Turn 1 (cold): 2 PLANNER_RESPONSE calls
    _append_agy_planner_rows(
        tpath,
        [
            {"type": "SYSTEM_MESSAGE", "content": "ignored"},
            {"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 1000, "cache_read_tokens": 0, "output_tokens": 200},
            {"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 200, "cache_read_tokens": 1100, "output_tokens": 150},
        ],
    )
    d1 = tracker.read_delta("agy", cid)
    assert d1["input_tokens"] == 1200
    assert d1["cache_read_tokens"] == 1100
    assert d1["output_tokens"] == 350
    assert d1["llm_calls"] == 2
    assert d1["model"] == "gemini-2.5-pro"
    assert d1["usage_source"] == "transcript_delta"

    # Turn 2 (warm resume): mark_before + append 2 rows
    tracker.mark_before("agy", cid)
    _append_agy_planner_rows(
        tpath,
        [
            {"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 300, "cache_read_tokens": 2500, "output_tokens": 180},
            {"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 100, "cache_read_tokens": 2900, "output_tokens": 120},
        ],
    )
    d2 = tracker.read_delta("agy", cid)
    assert d2["input_tokens"] == 400
    assert d2["cache_read_tokens"] == 5400
    assert d2["output_tokens"] == 300
    assert d2["llm_calls"] == 2

    # Turn 3 (warm resume): mark_before + append 1 row
    tracker.mark_before("agy", cid)
    _append_agy_planner_rows(
        tpath,
        [
            {"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 150, "cache_read_tokens": 3200, "output_tokens": 90},
        ],
    )
    d3 = tracker.read_delta("agy", cid)
    assert d3["input_tokens"] == 150
    assert d3["cache_read_tokens"] == 3200
    assert d3["output_tokens"] == 90
    assert d3["llm_calls"] == 1

    # Sum across all 3 turns matches exact total (zero double-counting!)
    assert d1["input_tokens"] + d2["input_tokens"] + d3["input_tokens"] == 1750
    assert d1["cache_read_tokens"] + d2["cache_read_tokens"] + d3["cache_read_tokens"] == 9700
    assert d1["output_tokens"] + d2["output_tokens"] + d3["output_tokens"] == 740
    assert d1["llm_calls"] + d2["llm_calls"] + d3["llm_calls"] == 5

    # Re-reading with no new lines yields {}
    assert tracker.read_delta("agy", cid) == {}

    # File rotation/truncation (smaller size than cursor) resets cursor cleanly to 0
    tpath.write_text(
        json.dumps({"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 77, "cache_read_tokens": 10, "output_tokens": 22})
        + "\n",
        encoding="utf-8",
    )
    d_rot = tracker.read_delta("agy", cid)
    assert d_rot["input_tokens"] == 77 and d_rot["cache_read_tokens"] == 10 and d_rot["output_tokens"] == 22


def test_transcript_cursor_tracker_codex_and_claude_deltas(tmp_path: Path) -> None:
    """Fallback delta readers compute exact Codex cumulative deltas and Claude deduplicated deltas."""
    codex_dir = tmp_path / "codex" / "2026" / "12" / "18"
    codex_dir.mkdir(parents=True)
    xfile = codex_dir / "rollout-2026-12-18-cx-sid-1.jsonl"
    xfile.write_text(
        "\n".join(
            [
                json.dumps({"type": "turn_context", "payload": {"model": "gpt-5.3-codex"}}),
                json.dumps(
                    {
                        "type": "event_msg",
                        "payload": {
                            "type": "token_count",
                            "info": {
                                "total_token_usage": {
                                    "input_tokens": 1000,
                                    "cached_input_tokens": 400,
                                    "output_tokens": 100,
                                    "reasoning_output_tokens": 30,
                                    "total_tokens": 1100,
                                }
                            },
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tracker = TranscriptCursorTracker(codex_dir=tmp_path / "codex", claude_dir=tmp_path / "claude")
    xd1 = tracker.read_delta("codex", "cx-sid-1")
    assert xd1["input_tokens"] == 1000 and xd1["cached_input_tokens"] == 400 and xd1["output_tokens"] == 100

    tracker.mark_before("codex", "cx-sid-1")
    with xfile.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 2600,
                                "cached_input_tokens": 1800,
                                "output_tokens": 250,
                                "reasoning_output_tokens": 80,
                                "total_tokens": 2850,
                            }
                        },
                    },
                }
            )
            + "\n"
        )
    xd2 = tracker.read_delta("codex", "cx-sid-1")
    assert xd2["input_tokens"] == 1600 and xd2["cached_input_tokens"] == 1400 and xd2["output_tokens"] == 150

    # Claude delta
    cdir = tmp_path / "claude" / "proj-a"
    cdir.mkdir(parents=True)
    cfile = cdir / "cl-sid-1.jsonl"
    cfile.write_text(
        json.dumps(
            {
                "type": "assistant",
                "requestId": "r1",
                "message": {"id": "m1", "model": "claude-sonnet-4", "usage": {"input_tokens": 100, "cache_read_input_tokens": 500, "output_tokens": 40}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cd1 = tracker.read_delta("claude", "cl-sid-1")
    assert cd1["input_tokens"] == 100 and cd1["output_tokens"] == 40
    tracker.mark_before("claude", "cl-sid-1")
    with cfile.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "assistant",
                    "requestId": "r2",
                    "message": {"id": "m2", "model": "claude-sonnet-4", "usage": {"input_tokens": 60, "cache_read_input_tokens": 900, "output_tokens": 80}},
                }
            )
            + "\n"
        )
    cd2 = tracker.read_delta("claude", "cl-sid-1")
    assert cd2["input_tokens"] == 60 and cd2["cache_read_input_tokens"] == 900 and cd2["output_tokens"] == 80


def test_workflow_bridge_populates_usage_and_model_across_warm_turns(tmp_path: Path) -> None:
    """AsyncAgentBackend reads exact per-turn AGY transcript deltas across warm turns without double-counting."""
    brain_dir = tmp_path / "brain"
    cid = "wf-conv-42"
    tpath = brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"

    class _MockHandle:
        def __init__(self) -> None:
            self.conversation_id = cid
            self.turn = 0

        async def __call__(self, prompt: str, schema: Any) -> str:
            self.turn += 1
            if self.turn == 1:
                _append_agy_planner_rows(
                    tpath,
                    [{"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 900, "cache_read_tokens": 100, "output_tokens": 200}],
                )
            else:
                _append_agy_planner_rows(
                    tpath,
                    [{"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 150, "cache_read_tokens": 1200, "output_tokens": 180}],
                )
            return f"turn-{self.turn}-ok"

    handle = _MockHandle()

    async def _run() -> tuple[ProviderResult, ProviderResult]:
        loop = asyncio.get_running_loop()
        backend = AsyncAgentBackend(lambda **_: handle, loop=loop, brain_dir=brain_dir, poll_s=0.02)
        tracker = ProcessTracker()
        cfg = RoleConfig(provider=ProviderKind.AGY, model="inherit", warm_resume=True)

        def _req(nid: str, resume_sid: str | None) -> ProviderRequest:
            return ProviderRequest(
                node_id=nid,
                lane_id="L0",
                role="exec",
                role_config=cfg,
                repo_dir=tmp_path,
                run_dir=tmp_path / "run",
                node_dir=tmp_path / "run" / nid,
                prompt_text=f"run {nid}",
                log_file=tmp_path / "run" / nid / "exec.log",
                timeout_s=15,
                resume_session=resume_sid,
            )

        r1 = await asyncio.to_thread(backend.invoke, _req("N1", None), tracker)
        r2 = await asyncio.to_thread(backend.invoke, _req("N2", cid), tracker)
        backend.close()
        return r1, r2

    r1, r2 = asyncio.run(_run())
    assert r1.rc == 0 and r2.rc == 0
    assert r1.effective_model == "gemini-2.5-pro"
    assert r1.usage["input_tokens"] == 900 and r1.usage["cache_read_tokens"] == 100 and r1.usage["output_tokens"] == 200
    assert r2.usage["input_tokens"] == 150 and r2.usage["cache_read_tokens"] == 1200 and r2.usage["output_tokens"] == 180
    assert r2.usage["usage_source"] == "transcript_delta"


def test_subprocess_agy_backfills_transcript_delta_when_stream_omits_usage(tmp_path: Path) -> None:
    """SubprocessProviderBackend backfills AGY token usage from brain_dir transcript when stream-json lacks tokens."""
    brain_dir = tmp_path / "brain"
    cid = "agy-cli-77"
    fake_agy = tmp_path / "fake_agy.py"
    fake_agy.write_text(
        f"""#!{sys.executable}
import json, pathlib, sys
tpath = pathlib.Path({str(brain_dir)!r}) / {cid!r} / ".system_generated" / "logs" / "transcript.jsonl"
tpath.parent.mkdir(parents=True, exist_ok=True)
is_resume = "--resume" in sys.argv
row = (
    {{"type": "PLANNER_RESPONSE", "model": "gemini-2.5-flash", "input_tokens": 120, "cache_read_tokens": 800, "output_tokens": 90}}
    if is_resume else
    {{"type": "PLANNER_RESPONSE", "model": "gemini-2.5-flash", "input_tokens": 600, "cache_read_tokens": 0, "output_tokens": 140}}
)
with tpath.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(row) + "\\n")
print(json.dumps({{"event": "result", "result": {{"conversation_id": {cid!r}, "status": "SUCCESS", "response": "OK"}}}}))
""",
        encoding="utf-8",
    )
    fake_agy.chmod(0o755)

    backend = SubprocessProviderBackend(brain_dir=brain_dir)
    tracker = ProcessTracker()
    cfg = RoleConfig(provider=ProviderKind.AGY, model="gemini-2.5-flash", binary=str(fake_agy), warm_resume=True)

    r1 = backend.invoke(
        ProviderRequest(
            node_id="N1", lane_id="L0", role="review", role_config=cfg,
            repo_dir=tmp_path, run_dir=tmp_path / "run", node_dir=tmp_path / "run" / "N1",
            prompt_text="p1", log_file=tmp_path / "run" / "N1" / "review.log", timeout_s=15,
        ),
        tracker,
    )
    r2 = backend.invoke(
        ProviderRequest(
            node_id="N2", lane_id="L0", role="review", role_config=cfg,
            repo_dir=tmp_path, run_dir=tmp_path / "run", node_dir=tmp_path / "run" / "N2",
            prompt_text="p2", log_file=tmp_path / "run" / "N2" / "review.log", timeout_s=15,
            resume_session=cid,
        ),
        tracker,
    )
    assert r1.rc == 0 and r1.usage["input_tokens"] == 600 and r1.usage["usage_source"] == "transcript_delta"
    assert r2.rc == 0 and r2.usage["input_tokens"] == 120 and r2.usage["cache_read_tokens"] == 800


# ------------------------------------------------------------------ 3. End-to-end DagRunner + SQLite + Fault Tolerance


def test_e2e_dag_runner_telemetry_jsonl_summary_events_hw_park_retries_and_sqlite(tmp_path: Path) -> None:
    """Full DagRunner test exercising plan/exec/retry/hw_park/review(cold)/fix(warm)/recheck(warm)/confirm(cold)/steal + SQLite."""
    db_path = tmp_path / "state" / "telemetry.db"
    run_dir = tmp_path / "run"
    manifest = {
        "name": "e2e-telemetry-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {
            "planner": {"provider": "claude", "model": "claude-sonnet-4", "mode": "read-only", "warm_resume": True},
            "executor": {"provider": "codex", "model": "gpt-5.3-codex", "warm_resume": True, "max_retries": 2},
            "reviewer": {"provider": "claude", "model": "claude-opus-4-6", "mode": "read-only", "warm_resume": True},
            "stealer": {"provider": "agy", "model": "gemini-2.5-pro", "warm_resume": True},
        },
        "concurrency": {"max_exec": 2, "max_review": 2, "max_fix": 1, "max_fix_rounds": 1, "recheck_after_fix": True},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "steal": {"enabled": True, "on": ["PROCEED"]},
        "hw_park": {"enabled": True, "poll_s": 0.01},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [
            {
                "id": "N1",
                "lane": "L0",
                "wave": 0,
                "prompt_text": "SECRET_PROMPT_DO_NOT_LEAK_XYZ do N1",
                "plan_enabled": True,
                "review_enabled": True,
                "fresh_confirm": True,
            }
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    exec_calls = 0

    def _handler(req: ProviderRequest) -> ProviderResult:
        nonlocal exec_calls
        if req.role == "plan":
            return ProviderResult(
                rc=0,
                elapsed_s=0.25,
                session_id="cl-plan-1",
                final_text='```json\n{"node_id":"N1","verdict":"READY","summary":"plan ok"}\n```',
                usage={
                    "input_tokens": 400,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 600,
                    "output_tokens": 120,
                    "num_turns": 1,
                    "total_cost_usd": 0.015,
                },
            )
        if req.role == "exec":
            exec_calls += 1
            if exec_calls == 1:
                # Transient failure -> retried (waste!)
                return ProviderResult(
                    rc=1,
                    elapsed_s=0.40,
                    session_id=None,
                    stderr_tail="HTTP 429 rate limit exceeded",
                    usage={"input_tokens": 500, "cached_input_tokens": 0, "output_tokens": 20, "llm_calls": 1},
                )
            if exec_calls == 2:
                # Submit hardware job and yield -> WAITING_HW park!
                assert req.hw_wait_file is not None
                record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "fw-101", "label": "N1-gpu"}], owner=req.worker_owner)
                return ProviderResult(
                    rc=0,
                    elapsed_s=0.30,
                    session_id="cx-exec-1",
                    final_text="Submitted fw-101, parking",
                    usage={"input_tokens": 1000, "cached_input_tokens": 200, "output_tokens": 80, "llm_calls": 1},
                )
            # Warm resume after HW_RESUMED -> writes verdict.json
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}),
            )
            return ProviderResult(
                rc=0,
                elapsed_s=0.50,
                resumed=True,
                session_id="cx-exec-1",
                final_text="SECRET_RESPONSE_DO_NOT_LEAK_ABC BEACON_TAG=PROCEED",
                usage={"input_tokens": 1500, "cached_input_tokens": 1200, "output_tokens": 200, "llm_calls": 2},
            )
        if req.role == "review":
            # Cold review -> NEEDS_FIX
            return ProviderResult(
                rc=0,
                elapsed_s=0.35,
                session_id="cl-rev-1",
                final_text='```json\n{"node_id":"N1","round":"1","verdict":"NEEDS_FIX","summary":"fix gap","critical_errors":["gap"],"inspection_anchors":["verdict.json"]}\n```',
                usage={
                    "input_tokens": 800,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 1000,
                    "output_tokens": 150,
                    "num_turns": 1,
                    "total_cost_usd": 0.02,
                },
            )
        if req.role == "fix":
            # Warm fix reusing executor's Codex session!
            atomic_write_text(
                req.node_dir / "fix.json",
                json.dumps({"node_id": "N1", "status": "FIXED", "summary": "fixed", "addressed_errors": ["gap"], "rerun_executed": False}),
            )
            return ProviderResult(
                rc=0,
                elapsed_s=0.45,
                resumed=True,
                session_id="cx-exec-1",
                final_text="FIXED",
                usage={"input_tokens": 1800, "cached_input_tokens": 1500, "output_tokens": 160, "llm_calls": 1},
            )
        if req.role == "recheck":
            # Warm recheck reusing reviewer's Claude session!
            return ProviderResult(
                rc=0,
                elapsed_s=0.20,
                resumed=True,
                session_id="cl-rev-1",
                final_text='```json\n{"node_id":"N1","round":"2","verdict":"PASS","summary":"fixed ok","inspection_anchors":["verdict.json"]}\n```',
                usage={
                    "input_tokens": 200,
                    "cache_read_input_tokens": 1800,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 90,
                    "num_turns": 1,
                    "total_cost_usd": 0.008,
                },
            )
        if req.role == "confirm":
            # Cold fresh confirm
            return ProviderResult(
                rc=0,
                elapsed_s=0.30,
                resumed=False,
                session_id="cl-confirm-1",
                final_text='```json\n{"node_id":"N1","round":"confirm","verdict":"PASS","summary":"fresh ok","inspection_anchors":["verdict.json"]}\n```',
                usage={
                    "input_tokens": 900,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": 110,
                    "num_turns": 1,
                    "total_cost_usd": 0.012,
                },
            )
        # steal (agy)
        atomic_write_text(
            req.node_dir / "steal" / "steal.json",
            json.dumps({"node_id": "N1", "verdict": "HARVESTED", "summary": "juice", "juice": [{"title": "j1"}]}),
        )
        return ProviderResult(
            rc=0,
            elapsed_s=0.25,
            session_id="agy-steal-1",
            final_text='```json\n{"node_id":"N1","verdict":"HARVESTED","summary":"juice","juice":[{"title":"j1"}]}\n```',
            usage={"input_tokens": 600, "cache_read_tokens": 400, "output_tokens": 100, "llm_calls": 2, "usage_source": "transcript_delta"},
        )

    def _hw_poller(_repo: Path, job_ids: list[str]) -> dict[str, dict[str, Any]]:
        return {jid: {"job_id": jid, "state": "SUCCEEDED", "elapsed_sec": 1.2} for jid in job_ids}

    def _hw_outcome(_repo: Path, jid: str, st: dict[str, Any] | None, _tail: int) -> dict[str, Any]:
        return {"job_id": jid, "state": "SUCCEEDED", "exit_code": 0}

    runner = DagRunner(
        spec,
        backend=MockProviderBackend(_handler),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.01,
        hw_poller=_hw_poller,
        hw_outcome_fetcher=_hw_outcome,
        telemetry_db=db_path,
    )
    summary = runner.run(install_signals=False)
    assert summary.ok is True

    # 1. Verify telemetry.jsonl
    tjsonl = run_dir / "telemetry.jsonl"
    assert tjsonl.is_file()
    raw_jsonl_text = tjsonl.read_text(encoding="utf-8")
    assert "SECRET_PROMPT_DO_NOT_LEAK_XYZ" not in raw_jsonl_text
    assert "SECRET_RESPONSE_DO_NOT_LEAK_ABC" not in raw_jsonl_text
    assert str(Path.home().resolve()) not in raw_jsonl_text
    turns = [json.loads(ln) for ln in raw_jsonl_text.splitlines() if ln.strip()]
    # 1 plan + 3 exec (retry, park, proceed) + 1 review + 1 fix + 1 recheck + 1 confirm + 1 steal = 9 turns!
    assert len(turns) == 9
    assert all(t["schema_version"] == 1 for t in turns)
    verdicts_by_role = [(t["role"], t["attempt"], t["warm_resumed"], t["verdict"]) for t in turns]
    assert ("exec", 1, False, "RETRY") in verdicts_by_role
    assert ("exec", 2, False, "PARKED_HW") in verdicts_by_role
    assert ("exec", 2, True, "PROCEED") in verdicts_by_role
    assert ("review", 1, False, "NEEDS_FIX") in verdicts_by_role
    assert ("fix", 1, True, "FIXED") in verdicts_by_role
    assert ("recheck", 1, True, "PASS") in verdicts_by_role
    assert ("confirm", 1, False, "PASS") in verdicts_by_role
    assert ("steal", 1, False, "HARVESTED") in verdicts_by_role
    assert ("plan", 1, False, "READY") in verdicts_by_role

    # 2. Verify telemetry_summary.json & strict allow_nan=False
    tsum_path = run_dir / "telemetry_summary.json"
    assert tsum_path.is_file()
    tsum_text = tsum_path.read_text(encoding="utf-8")
    assert str(Path.home().resolve()) not in tsum_text
    tsum = json.loads(tsum_text)
    json.dumps(tsum, allow_nan=False)  # strict RFC-8259 check
    assert tsum["turns_total"] == 9
    assert tsum["retry_count"] == 1
    assert tsum["retry_waste_s"] == pytest.approx(0.40, abs=1e-3)
    assert tsum["retry_waste_tokens"] == 520
    assert tsum["hw_park_count"] == 1
    assert tsum["hw_park_wait_s"] >= 0.0
    assert tsum["reported_cost_usd"] == pytest.approx(0.015 + 0.02 + 0.008 + 0.012, abs=1e-6)
    assert tsum["estimated_cost_usd"] is not None and tsum["estimated_cost_usd"] > 0
    assert tsum["cost_label"] == "mixed"
    assert set(tsum["by_role"].keys()) == {"plan", "exec", "review", "fix", "recheck", "confirm", "steal"}
    assert tsum["warm_vs_cold"]["cold"]["turns"] == 6
    assert tsum["warm_vs_cold"]["warm"]["turns"] == 3
    # Review warm vs unloaded ("fresh") breakdown
    rwvc = tsum["warm_vs_cold"]["review_warm_vs_cold"]
    assert rwvc["cold"]["turns"] == 2  # cold review + fresh confirm
    assert rwvc["warm"]["turns"] == 1  # warm recheck
    assert rwvc["warm"]["cache_hit_pct"] == 90.0  # 1800 / (200 + 1800)

    # 3. Verify events.jsonl additive usage on *_DONE events
    events = [json.loads(ln) for ln in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    done_events = {ev["kind"]: ev for ev in events if ev["kind"].endswith("_DONE")}
    for kind in ("PLAN_DONE", "EXEC_DONE", "REVIEW_DONE", "FIX_DONE", "RECHECK_DONE", "CONFIRM_DONE", "STEAL_DONE"):
        assert kind in done_events
        assert "usage" in done_events[kind]
        assert done_events[kind]["usage"]["total_tokens"] > 0

    # 4. Verify SQLite TelemetryLedger (0600 perms, WAL mode, indexed tables)
    assert db_path.is_file()
    mode = stat.S_IMODE(db_path.stat().st_mode)
    assert mode == 0o600
    conn = sqlite3.connect(str(db_path))
    try:
        jmode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(jmode).lower() == "wal"
        run_rows = conn.execute("SELECT run_id, turns_total FROM runs").fetchall()
        turn_rows = conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        assert len(run_rows) == 1 and run_rows[0][1] == 9
        assert turn_rows == 9
    finally:
        conn.close()


def test_telemetry_fault_tolerance_and_disable_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unwritable telemetry DB path or FAST_AGENT_TELEMETRY=0 NEVER fails a DAG run."""
    unwritable_db = tmp_path / "db_is_a_directory"
    unwritable_db.mkdir()
    manifest = {
        "name": "fault-tolerant-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_ft"),
        "models": {"executor": {"provider": "mock"}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "ok", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    summary = DagRunner(spec, backend=MockProviderBackend(), telemetry_db=unwritable_db, poll_interval_s=0.01).run(install_signals=False)
    assert summary.ok is True
    assert (spec.run_dir / "telemetry_summary.json").is_file()

    # FAST_AGENT_TELEMETRY=0 prevents DB creation even when explicit path is set
    monkeypatch.setenv("FAST_AGENT_TELEMETRY", "0")
    disabled_db = tmp_path / "should_not_exist.db"
    manifest2 = dict(manifest, run_dir=str(tmp_path / "run_disabled"))
    spec2 = load_dag_spec(manifest2, base_dir=tmp_path)
    summary2 = DagRunner(spec2, backend=MockProviderBackend(), telemetry_db=disabled_db, poll_interval_s=0.01).run(install_signals=False)
    assert summary2.ok is True
    assert not disabled_db.exists()


# ------------------------------------------------------------------ 4. CLI: run (new + legacy), compare, history, scan


def test_cli_telemetry_run_legacy_compare_and_history(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise `fast-agent telemetry run` (new + legacy), `compare`, and `history --group-by`."""
    db_path = tmp_path / "hist.db"

    def _run_dag(run_name: str, lanes: list[dict[str, Any]], nodes: list[dict[str, Any]], in_tok: int, cr_tok: int) -> Path:
        rdir = tmp_path / run_name
        m = {
            "name": run_name,
            "repo_dir": str(tmp_path),
            "run_dir": str(rdir),
            "models": {
                "executor": {"provider": "codex", "model": "gpt-5.3-codex", "warm_resume": True},
                "reviewer": {"provider": "claude", "model": "claude-sonnet-4", "mode": "read-only", "warm_resume": True},
            },
            "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
            "lanes": lanes,
            "nodes": nodes,
        }
        spec = load_dag_spec(m, base_dir=tmp_path)

        def _h(req: ProviderRequest) -> ProviderResult:
            if req.role == "exec":
                atomic_write_text(
                    req.node_dir / "verdict.json",
                    json.dumps({"node_id": req.node_id, "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}),
                )
                return ProviderResult(
                    rc=0,
                    elapsed_s=0.5,
                    resumed=bool(req.resume_session),
                    session_id=req.resume_session or f"cx-{req.lane_id}",
                    final_text="PROCEED",
                    usage={"input_tokens": in_tok, "cached_input_tokens": cr_tok if req.resume_session else 0, "output_tokens": 100, "llm_calls": 1},
                )
            return ProviderResult(
                rc=0,
                elapsed_s=0.2,
                resumed=bool(req.resume_session),
                session_id=req.resume_session or f"cl-{req.lane_id}",
                final_text=f'```json\n{{"node_id":"{req.node_id}","round":"1","verdict":"PASS","summary":"ok","inspection_anchors":["verdict.json"]}}\n```',
                usage={"input_tokens": 200, "cache_read_input_tokens": 400 if req.resume_session else 0, "output_tokens": 60, "num_turns": 1, "total_cost_usd": 0.01},
            )

        res = DagRunner(spec, backend=MockProviderBackend(_h), telemetry_db=db_path, poll_interval_s=0.01).run(install_signals=False)
        assert res.ok is True
        return rdir

    # Run A: 1 lane (2 sequential nodes -> warm second node)
    run_a = _run_dag(
        "dag-1lane",
        lanes=[{"id": "L0", "nodes": ["A", "B"]}],
        nodes=[
            {"id": "A", "lane": "L0", "prompt_text": "do A"},
            {"id": "B", "lane": "L0", "prompt_text": "do B", "hard_deps": ["A"]},
        ],
        in_tok=1000,
        cr_tok=800,
    )
    # Run B: 2 parallel lanes (1 cold node each)
    run_b = _run_dag(
        "dag-2lanes",
        lanes=[{"id": "L0", "nodes": ["A"]}, {"id": "L1", "nodes": ["B"]}],
        nodes=[
            {"id": "A", "lane": "L0", "prompt_text": "do A"},
            {"id": "B", "lane": "L1", "prompt_text": "do B"},
        ],
        in_tok=1400,
        cr_tok=0,
    )

    # 1. `telemetry run` on new run (JSON + human)
    assert cli.main(["telemetry", "run", str(run_a), "--json"]) == 0
    doc_a = json.loads(capsys.readouterr().out)
    assert doc_a["telemetry_source"] == "telemetry_jsonl"
    assert doc_a["turns_total"] == 4
    assert cli.main(["telemetry", "run", str(run_a)]) == 0
    human_a = capsys.readouterr().out
    assert "(mixed)" in human_a or "(reported)" in human_a or "(est)" in human_a

    # 2. `telemetry run` on a LEGACY run_dir with events.jsonl + snapshot ONLY (no telemetry.jsonl!)
    legacy_dir = tmp_path / "legacy_run"
    legacy_dir.mkdir()
    (legacy_dir / "dag_manifest.snapshot.json").write_text(
        json.dumps(
            {
                "run_id": "leg-001",
                "name": "legacy-dag",
                "lanes": [{"id": "L0", "nodes": ["N1"]}],
                "nodes": [{"id": "N1", "lane": "L0", "review_enabled": True}],
                "concurrency": {"max_exec": 2},
            }
        ),
        encoding="utf-8",
    )
    (legacy_dir / "events.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"ts": "2026-12-18T00:00:00Z", "kind": "EXEC_START", "node": "N1", "lane": "L0", "warm": False, "run_id": "leg-001"}),
                json.dumps({"ts": "2026-12-18T00:00:05Z", "kind": "HW_PARKED", "node": "N1", "lane": "L0", "role": "exec", "park_cycle": 1, "run_id": "leg-001"}),
                json.dumps({"ts": "2026-12-18T00:00:25Z", "kind": "HW_RESUMED", "node": "N1", "lane": "L0", "role": "exec", "park_cycle": 1, "wait_s": 20.0, "run_id": "leg-001"}),
                json.dumps({"ts": "2026-12-18T00:00:30Z", "kind": "TRANSIENT_RETRY", "node": "N1", "lane": "L0", "role": "exec", "attempt": 1, "run_id": "leg-001"}),
                json.dumps({"ts": "2026-12-18T00:00:40Z", "kind": "EXEC_DONE", "node": "N1", "lane": "L0", "tag": "PROCEED", "elapsed_s": 12.5, "run_id": "leg-001"}),
                json.dumps({"ts": "2026-12-18T00:00:45Z", "kind": "DAG_COMPLETE", "node": "ALL", "elapsed_s": 45.0, "exec_counts": {"PROCEED": 1}, "run_id": "leg-001"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert cli.main(["telemetry", "run", str(legacy_dir), "--json"]) == 0
    leg_doc = json.loads(capsys.readouterr().out)
    assert leg_doc["telemetry_source"] == "events_legacy"
    assert leg_doc["wall_s"] == 45.0
    assert leg_doc["active_agent_s"] == 12.5
    assert leg_doc["hw_park_wait_s"] == 20.0
    assert leg_doc["hw_park_count"] == 1
    assert leg_doc["retry_count"] == 1
    assert leg_doc["node_verdicts"] == {"PROCEED": 1}

    # 3. `telemetry compare` (1-lane vs 2-lane)
    assert cli.main(["telemetry", "compare", str(run_a), str(run_b), "--json"]) == 0
    cmp_doc = json.loads(capsys.readouterr().out)
    assert cmp_doc["run_count"] == 2
    assert cmp_doc["config_diffs"]["lanes"] == [1, 2]
    assert cmp_doc["runs"][1]["deltas_vs_baseline"]["total_tokens"]["delta"] > 0

    # 4. `telemetry history --group-by config|lanes|warm`
    for gb in ("none", "config", "lanes", "provider", "role", "warm"):
        assert cli.main(["telemetry", "history", "--db", str(db_path), "--since", "7d", "--group-by", gb, "--json"]) == 0
        hdoc = json.loads(capsys.readouterr().out)
        assert hdoc["run_count"] == 2
        assert hdoc["group_by"] == gb
        if gb == "lanes":
            assert "1 lane" in hdoc["groups"] and "2 lanes" in hdoc["groups"]
        if gb == "config":
            assert len(hdoc["groups"]) == 2
        if gb == "warm":
            assert "cold" in hdoc["groups"] and "warm" in hdoc["groups"]

    # 5. Pricing override file changes estimated cost transparently
    pricing_file = tmp_path / "custom_pricing.json"
    pricing_file.write_text(
        json.dumps({"gpt-5.3-codex": {"input_per_1m": 100.0, "cache_read_per_1m": 10.0, "output_per_1m": 200.0}}),
        encoding="utf-8",
    )
    assert cli.main(["telemetry", "run", str(run_a), "--pricing-file", str(pricing_file), "--json"]) == 0
    repriced = json.loads(capsys.readouterr().out)
    assert repriced["estimated_cost_usd"] > doc_a["estimated_cost_usd"]


def test_local_transcript_scanner_dedup_codex_cumulative_agy_trees_and_cwd_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Isolated tmp_path scan verifying Claude dedup, Codex cumulative, AGY step1/step2+, multi-agent trees, and --cwd."""
    now = time.time()
    ts0 = dt.datetime.fromtimestamp(now - 600, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ts1 = dt.datetime.fromtimestamp(now - 540, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ts2 = dt.datetime.fromtimestamp(now - 500, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    proj_a = tmp_path / "repo_alpha"
    proj_b = tmp_path / "repo_beta"
    proj_a.mkdir()
    proj_b.mkdir()

    # 1. Claude fixture (deduplicates req-1 keeping max output_tokens=120, plus req-2)
    claude_dir = tmp_path / "fake_claude"
    (claude_dir / "proj1").mkdir(parents=True)
    (claude_dir / "proj1" / "c1.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "sessionId": "c1", "cwd": str(proj_a), "timestamp": ts0}),
                json.dumps(
                    {
                        "type": "assistant",
                        "sessionId": "c1",
                        "cwd": str(proj_a),
                        "timestamp": ts1,
                        "requestId": "req-1",
                        "message": {"id": "m1", "model": "claude-sonnet-4", "usage": {"input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 15}},
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "sessionId": "c1",
                        "cwd": str(proj_a),
                        "timestamp": ts1,
                        "requestId": "req-1",
                        "message": {"id": "m1", "model": "claude-sonnet-4", "usage": {"input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 120}},
                    }
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "sessionId": "c1",
                        "cwd": str(proj_a),
                        "timestamp": ts2,
                        "requestId": "req-2",
                        "message": {"id": "m2", "model": "claude-sonnet-4", "usage": {"input_tokens": 50, "cache_read_input_tokens": 1500, "output_tokens": 80}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Codex fixture (cumulative total_token_usage snapshots -> must take LAST, never sum snapshots!)
    codex_dir = tmp_path / "fake_codex"
    (codex_dir / "2026" / "12").mkdir(parents=True)
    (codex_dir / "2026" / "12" / "rollout-x1.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "session_meta", "timestamp": ts0, "payload": {"id": "x1", "cwd": str(proj_a)}}),
                json.dumps({"type": "turn_context", "timestamp": ts0, "payload": {"model": "gpt-5.3-codex", "cwd": str(proj_a)}}),
                json.dumps(
                    {
                        "type": "event_msg",
                        "timestamp": ts1,
                        "payload": {
                            "type": "token_count",
                            "info": {"total_token_usage": {"input_tokens": 1000, "cached_input_tokens": 200, "output_tokens": 100, "total_tokens": 1100}},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "event_msg",
                        "timestamp": ts2,
                        "payload": {
                            "type": "token_count",
                            "info": {"total_token_usage": {"input_tokens": 3000, "cached_input_tokens": 2200, "output_tokens": 300, "total_tokens": 3300}},
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Non-matching cwd session for --cwd filter test
    (codex_dir / "2026" / "12" / "rollout-x2.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "session_meta", "timestamp": ts0, "payload": {"id": "x2", "cwd": str(proj_b)}}),
                json.dumps({"type": "turn_context", "timestamp": ts0, "payload": {"model": "gpt-5.3-codex", "cwd": str(proj_b)}}),
                json.dumps(
                    {
                        "type": "event_msg",
                        "timestamp": ts1,
                        "payload": {
                            "type": "token_count",
                            "info": {"total_token_usage": {"input_tokens": 500, "cached_input_tokens": 0, "output_tokens": 50, "total_tokens": 550}},
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 3. AGY fixtures: 1 solo session + 1 multi-agent team (root + 2 subagents = 3 agents -> "small team (2-4 agents)")
    agy_dir = tmp_path / "fake_agy"

    def _write_agy(cid: str, rows: list[dict[str, Any]]) -> None:
        p = agy_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Solo session (2 steps: step 1 cold 0% cache, step 2 warm 90% cache)
    _write_agy(
        "agy-solo-1",
        [
            {"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": f"Active Workspaces:\n- {proj_a}\n"},
            {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-pro", "input_tokens": 1000, "cache_read_tokens": 0, "output_tokens": 100},
            {"type": "PLANNER_RESPONSE", "created_at": ts1, "model": "gemini-2.5-pro", "input_tokens": 100, "cache_read_tokens": 900, "output_tokens": 100},
        ],
    )
    # Multi-agent root invoking 2 subagents concurrently (wall=100s, each subagent 80s -> agent_s=260s -> parallelism=2.6x)
    _write_agy(
        "agy-root-1",
        [
            {"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": f"Active Workspaces:\n- {proj_a}\n"},
            {
                "type": "PLANNER_RESPONSE",
                "created_at": ts0,
                "model": "gemini-2.5-pro",
                "input_tokens": 2000,
                "cache_read_tokens": 0,
                "output_tokens": 200,
                "tool_calls": [{"name": "invoke_subagent", "args": {"Role": "W1"}}],
            },
            {"type": "GENERIC", "created_at": ts0, "content": 'Invoked subagent:\n{"conversationId": "agy-child-1"}'},
            {"type": "GENERIC", "created_at": ts0, "content": 'Invoked subagent:\n{"conversationId": "agy-child-2"}'},
            {"type": "PLANNER_RESPONSE", "created_at": ts2, "model": "gemini-2.5-pro", "input_tokens": 200, "cache_read_tokens": 1800, "output_tokens": 150},
        ],
    )
    for child_cid in ("agy-child-1", "agy-child-2"):
        _write_agy(
            child_cid,
            [
                {"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": f"sender=agy-root-1\nActive Workspaces:\n- {proj_a}\n"},
                {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-flash", "input_tokens": 500, "cache_read_tokens": 0, "output_tokens": 80},
                {"type": "PLANNER_RESPONSE", "created_at": ts1, "model": "gemini-2.5-flash", "input_tokens": 100, "cache_read_tokens": 500, "output_tokens": 70},
            ],
        )

    # Direct scan filtered by proj_a
    rep = scan_local_transcripts(
        since_sec=86400.0,
        provider="all",
        cwd_filter=proj_a,
        claude_dir=claude_dir,
        codex_dir=codex_dir,
        agy_dir=agy_dir,
        now_epoch=now,
    )
    assert rep["sessions_scanned"] == 6  # c1 + x1 + agy-solo-1 + agy-root-1 + agy-child-1 + agy-child-2 (x2 excluded!)
    assert rep["by_provider"]["claude"]["output_tokens"] == 200  # 120 + 80 (deduplicated!)
    assert rep["by_provider"]["claude"]["llm_calls"] == 2
    assert rep["by_provider"]["codex"]["uncached_input_tokens"] == 800  # 3000 - 2200 (last cumulative only!)
    assert rep["by_provider"]["codex"]["cache_read_tokens"] == 2200
    assert rep["agy_step1_vs_step2plus"]["step_1"]["cache_hit_pct"] == 0.0
    assert rep["agy_step1_vs_step2plus"]["step_2plus"]["cache_hit_pct"] > 85.0

    # Solo vs Multi-Agent Tree grouping
    trees = rep["agy_agent_trees"]
    assert trees["total_trees"] == 2
    assert trees["buckets"]["solo (1 agent)"]["trees"] == 1
    team_b = trees["buckets"]["small team (2-4 agents)"]
    assert team_b["trees"] == 1
    assert team_b["total_agents"] == 3
    assert team_b["total_root_wall_s"] == pytest.approx(100.0, abs=1.0)
    assert team_b["total_agent_s"] == pytest.approx(220.0, abs=1.0)  # 100 + 60 + 60
    assert team_b["effective_parallelism"] == pytest.approx(2.2, abs=0.05)

    # CLI `telemetry scan` wired cleanly without reading real home dir
    fake_home = tmp_path / "fake_home"
    (fake_home / ".claude" / "projects").mkdir(parents=True)
    (fake_home / ".codex" / "sessions").mkdir(parents=True)
    (fake_home / ".agy" / "brain").mkdir(parents=True)
    monkeypatch.delenv("AGY_BRAIN_DIR", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    assert cli.main(["telemetry", "scan", "--since", "24h", "--provider", "all", "--json"]) == 0
    cli_scan = json.loads(capsys.readouterr().out)
    assert cli_scan["sessions_scanned"] == 0


# ------------------------------------------------------------------ 5. Numeric edge cases & strict JSON safety


def test_numeric_edge_cases_unknown_pricing_and_zero_leaks(tmp_path: Path) -> None:
    """Reject bool, NaN, ±inf, negative numbers; unknown models return None; zero raw $HOME leaks."""
    # Strict dataclass rejection
    for bad_int in (True, False, -1, 1.5, "10"):
        with pytest.raises(ValueError):
            NormalizedUsage(uncached_input_tokens=bad_int)  # type: ignore[arg-type]
    for bad_float in (True, -0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            NormalizedUsage(reported_cost_usd=bad_float)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TurnTelemetryRecord(
            ts="2026-12-18T00:00:00Z", run_id="r1", dag_name="d", config_id="c", config_summary={},
            node_id="N1", lane_id="L0", role="exec", attempt=1, round=0, warm_resumed=False, forked=False,
            failover_used=False, provider="codex", model="m", effort="high", session_id=None, rc=0,
            timed_out=False, paused=False, verdict="PROCEED", elapsed_s=float("nan"),
        )

    # Untrusted provider dicts with bool / NaN / inf / negatives sanitize cleanly without crashing
    dirty = normalize_provider_usage(
        "codex",
        {
            "input_tokens": True,
            "cached_input_tokens": -50,
            "output_tokens": 120,
            "total_cost_usd": float("nan"),
            "llm_calls": False,
        },
        model="unknown-custom-model-999",
    )
    assert dirty.uncached_input_tokens == 0
    assert dirty.cache_read_tokens == 0
    assert dirty.output_tokens == 120
    assert dirty.reported_cost_usd is None
    assert dirty.estimated_cost_usd is None  # unknown model NEVER fabricated!
    assert estimate_cost_usd(dirty, "completely-unknown-model-xyz") is None
    assert estimate_cost_usd(dirty, "inherit") is None
    assert estimate_cost_usd(dirty, None) is None

    # Pricing file rejects NaN / bool / negative
    bad_pricing = tmp_path / "bad_pricing.json"
    bad_pricing.write_text('{"my-model": {"input_per_1m": -1.0, "output_per_1m": 2.0}}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_pricing_table(pricing_file=bad_pricing, include_user_config=False)

    nan_pricing = tmp_path / "nan_pricing.json"
    nan_pricing.write_text('{"my-model": {"input_per_1m": NaN, "output_per_1m": 2.0}}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_pricing_table(pricing_file=nan_pricing, include_user_config=False)

    # Duration parser validation
    assert parse_duration_sec("24h") == 86400.0
    assert parse_duration_sec("7d") == 604800.0
    assert parse_duration_sec("all") is None
    with pytest.raises(ValueError):
        parse_duration_sec("-5d")

    # Leak redaction + allow_nan=False
    home_str = str(Path.home().resolve())
    serialized = dumps_strict_json({"run_dir": f"{home_str}/secret/proj", "cost": 0.123})
    assert home_str not in serialized
    assert "$HOME/secret/proj" in serialized

    # AGY stream-json model extraction
    sid, txt, usage = parse_agy_stream_json(
        '{"event":"init","conversation_id":"c-m","init":{"model":"gemini-3-pro"}}\n'
        '{"event":"result","result":{"conversation_id":"c-m","status":"SUCCESS","response":"OK","usage":{"input_tokens":10,"output_tokens":5}}}\n'
    )
    assert sid == "c-m" and txt == "OK" and usage["model"] == "gemini-3-pro"


def test_cli_telemetry_error_paths_run_id_lookup_and_large_agent_tree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify run_id lookup in ledger, error exit codes, and large-team (5+ agents) multi-level tree grouping."""
    db_path = tmp_path / "lookup.db"
    ledger = TelemetryLedger(db_path)
    ledger.upsert_run_summary(
        {
            "schema_version": 1,
            "run_id": "run-abc12345",
            "dag_name": "lookup-dag",
            "run_dir": "$HOME/fake/run",
            "config_id": "cfg001",
            "config_summary": {"lanes": 1, "nodes": 1, "max_parallel": 1},
            "started_at": "2026-12-18T00:00:00Z",
            "ended_at": "2026-12-18T00:00:10Z",
            "wall_s": 10.0,
            "active_agent_s": 8.0,
            "hw_park_wait_s": 0.0,
            "effective_parallelism": 0.8,
            "turns_total": 1,
            "llm_calls": 1,
            "total_tokens": 500,
            "cache_hit_pct": 50.0,
            "effective_cost_usd": 0.01,
            "cost_label": "reported",
            "node_verdicts": {"PROCEED": 1},
        }
    )

    # Exact and prefix run_id lookup
    assert cli.main(["telemetry", "run", "run-abc12345", "--db", str(db_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == "run-abc12345"
    assert cli.main(["telemetry", "run", "run-abc", "--db", str(db_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == "run-abc12345"

    # Error exit codes
    assert cli.main(["telemetry", "run", "nonexistent-run", "--db", str(db_path)]) == 1
    assert cli.main(["telemetry", "history", "--since", "bad-dur", "--db", str(db_path)]) == 1
    assert cli.main(["telemetry", "history", "--limit", "0", "--db", str(db_path)]) == 1
    capsys.readouterr()

    # Large team (5+ agents) nested tree in scan_local_transcripts
    now = time.time()
    ts0 = dt.datetime.fromtimestamp(now - 200, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ts1 = dt.datetime.fromtimestamp(now - 100, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    agy_dir = tmp_path / "large_agy"

    def _w(cid: str, rows: list[dict[str, Any]]) -> None:
        p = agy_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    _w(
        "root-big",
        [
            {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-pro", "input_tokens": 500, "cache_read_tokens": 0, "output_tokens": 50, "tool_calls": [{"name": "invoke_subagent"}]},
            {"type": "GENERIC", "created_at": ts0, "content": '{"conversationId": "c1"} {"conversationId": "c2"} {"conversationId": "c3"}'},
            {"type": "PLANNER_RESPONSE", "created_at": ts1, "model": "gemini-2.5-pro", "input_tokens": 100, "cache_read_tokens": 500, "output_tokens": 50},
        ],
    )
    for c in ("c1", "c2"):
        _w(c, [{"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": "sender=root-big"}, {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-flash", "input_tokens": 200, "cache_read_tokens": 100, "output_tokens": 40}])
    _w(
        "c3",
        [
            {"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": "sender=root-big"},
            {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-flash", "input_tokens": 200, "cache_read_tokens": 100, "output_tokens": 40, "tool_calls": [{"name": "invoke_subagent"}]},
            {"type": "GENERIC", "created_at": ts0, "content": '{"conversationId": "gc1"}'},
        ],
    )
    _w("gc1", [{"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": "sender=c3"}, {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-flash", "input_tokens": 150, "cache_read_tokens": 50, "output_tokens": 30}])

    rep = scan_local_transcripts(since_sec=3600.0, provider="agy", agy_dir=agy_dir, now_epoch=now)
    large_b = rep["agy_agent_trees"]["buckets"]["large team (5+ agents)"]
    assert large_b["trees"] == 1
    assert large_b["total_agents"] == 5


# ------------------------------------------------------------------ 6. Blind-review P1, P2, NIT & concurrency regressions


def test_p1_1_shared_subagent_subtree_never_double_counted(tmp_path: Path) -> None:
    """P1 #1: Every scanned AGY session belongs to at most ONE tree; tree token sums never exceed totals."""
    now = time.time()
    ts0 = dt.datetime.fromtimestamp(now - 120, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    agy_dir = tmp_path / "agy_shared"

    def _w(cid: str, rows: list[dict[str, Any]]) -> None:
        p = agy_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Both root-a and root-b mention shared-c as a child; shared-c has grandchild gc-1.
    _w(
        "root-a",
        [
            {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-pro", "input_tokens": 500, "cache_read_tokens": 0, "output_tokens": 50, "tool_calls": [{"name": "invoke_subagent"}]},
            {"type": "GENERIC", "created_at": ts0, "content": '{"conversationId": "shared-c"}'},
        ],
    )
    _w(
        "root-b",
        [
            {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-pro", "input_tokens": 600, "cache_read_tokens": 0, "output_tokens": 60, "tool_calls": [{"name": "invoke_subagent"}]},
            {"type": "GENERIC", "created_at": ts0, "content": '{"conversationId": "shared-c"}'},
        ],
    )
    _w(
        "shared-c",
        [
            {"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": "sender=root-a"},
            {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-flash", "input_tokens": 1000, "cache_read_tokens": 200, "output_tokens": 100, "tool_calls": [{"name": "invoke_subagent"}]},
            {"type": "GENERIC", "created_at": ts0, "content": '{"conversationId": "gc-1"}'},
        ],
    )
    _w(
        "gc-1",
        [
            {"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": "sender=shared-c"},
            {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-flash", "input_tokens": 400, "cache_read_tokens": 100, "output_tokens": 40},
        ],
    )

    rep = scan_local_transcripts(since_sec=3600.0, provider="agy", agy_dir=agy_dir, now_epoch=now)
    trees_info = rep["agy_agent_trees"]
    total_tree_agents = sum(b["total_agents"] for b in trees_info["buckets"].values())
    total_tree_tokens = sum(b["total_tokens"] for b in trees_info["buckets"].values())
    assert rep["sessions_scanned"] == 4
    assert total_tree_agents == 4
    assert total_tree_tokens == rep["totals"]["total_tokens"]
    by_root = {t["root_conversation_id"]: t for t in trees_info["trees"]}
    assert by_root["root-a"]["agents"] == 3
    assert by_root["root-b"]["agents"] == 1


def test_p1_2_zero_retry_hw_park_and_failover_reports_zero_retries(tmp_path: Path) -> None:
    """P1 #2: Healthy zero-retry DAG with HW_PARKED->HW_RESUMED and MODEL_FAILOVER reports retry_count == 0."""
    run_dir = tmp_path / "run_p1_2"
    manifest = {
        "name": "zero-retry-hw-failover",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {
            "executor": {
                "provider": "codex",
                "model": "gpt-5.3-codex",
                "warm_resume": True,
                "max_retries": 0,
                "fallbacks": [{"provider": "claude", "model": "claude-sonnet-4"}],
            },
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "hw_park": {"enabled": True, "poll_s": 0.01},
        "failover": {"enabled": True},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "do N1", "review_enabled": False}],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    calls = 0

    def _h(req: ProviderRequest) -> ProviderResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Quota exhaustion triggers immediate failover (NOT a retry!)
            return ProviderResult(
                rc=1, elapsed_s=0.1, stderr_tail="You have hit your 5-hour usage limit",
                usage={"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 10},
            )
        if calls == 2:
            # Failover peer submits HW job and parks (NOT a retry!)
            assert req.hw_wait_file is not None
            record_hw_wait_jobs(req.hw_wait_file, [{"job_id": "fw-201", "label": "N1"}], owner=req.worker_owner)
            return ProviderResult(
                rc=0, elapsed_s=0.2, session_id="cl-fo-1", final_text="parked",
                usage={"input_tokens": 200, "output_tokens": 20, "num_turns": 1},
            )
        # Warm resume after HW_RESUMED finishes cleanly (NOT a retry!)
        atomic_write_text(
            req.node_dir / "verdict.json",
            json.dumps({"node_id": "N1", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}),
        )
        return ProviderResult(
            rc=0, elapsed_s=0.3, resumed=True, session_id="cl-fo-1", final_text="PROCEED",
            usage={"input_tokens": 100, "cache_read_input_tokens": 300, "output_tokens": 40, "num_turns": 1},
        )

    runner = DagRunner(
        spec,
        backend=MockProviderBackend(_h, available_providers={ProviderKind.CODEX, ProviderKind.CLAUDE}),
        poll_interval_s=0.01,
        retry_backoff_base_s=0.01,
        hw_poller=lambda _r, jids: {j: {"job_id": j, "state": "SUCCEEDED"} for j in jids},
        hw_outcome_fetcher=lambda _r, j, _s, _t: {"job_id": j, "state": "SUCCEEDED", "exit_code": 0},
    )
    assert runner.run(install_signals=False).ok is True
    tsum = summarize_run_telemetry(run_dir)
    assert tsum["retry_count"] == 0
    assert tsum["failover_count"] == 1
    assert tsum["hw_park_count"] == 1
    turns = [json.loads(ln) for ln in (run_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [t["attempt"] for t in turns] == [1, 1, 1]


def test_p1_3_agy_mark_before_preserves_incomplete_trailing_json_line(tmp_path: Path) -> None:
    """P1 #3: mark_before('agy', ...) stops before an incomplete trailing JSON line so read_delta never drops it."""
    brain_dir = tmp_path / "brain"
    cid = "agy-partial-1"
    tpath = brain_dir / cid / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True, exist_ok=True)
    line1 = json.dumps({"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 500, "cache_read_tokens": 0, "output_tokens": 50}) + "\n"
    line2_full = json.dumps({"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 250, "cache_read_tokens": 400, "output_tokens": 75}) + "\n"
    split_at = len(line2_full) // 2
    tpath.write_text(line1 + line2_full[:split_at], encoding="utf-8")

    tracker = TranscriptCursorTracker(brain_dir=brain_dir)
    tracker.mark_before("agy", cid)
    # Now the rest of line2 flushes!
    with tpath.open("a", encoding="utf-8") as fh:
        fh.write(line2_full[split_at:])

    delta = tracker.read_delta("agy", cid)
    assert delta["input_tokens"] == 250
    assert delta["cache_read_tokens"] == 400
    assert delta["output_tokens"] == 75
    assert delta["llm_calls"] == 1


def test_p1_4_normalize_provider_usage_idempotent_roundtrip_and_claude_5m_1h() -> None:
    """P1 #4: normalize_provider_usage is 100% lossless/idempotent on to_dict() across codex, claude (5m/1h), and agy."""
    # Codex raw -> normalized -> re-normalized must NOT double-subtract cache_read_tokens
    x1 = normalize_provider_usage(
        "codex",
        {"input_tokens": 1000, "cached_input_tokens": 400, "cache_write_input_tokens": 50, "output_tokens": 200, "reasoning_output_tokens": 30, "llm_calls": 2},
        model="gpt-5.3-codex",
    )
    x2 = normalize_provider_usage("codex", x1.to_dict(), model="gpt-5.3-codex")
    assert x2 == x1
    # Codex dict with already-uncached `input_tokens` + `cache_read_tokens` (no `cached_input_tokens`) does not subtract
    x3 = normalize_provider_usage("codex", {"input_tokens": 600, "cache_read_tokens": 400, "output_tokens": 100}, model="gpt-5.3-codex")
    assert x3.uncached_input_tokens == 600 and x3.cache_read_tokens == 400

    # Claude with 5m & 1h cache write tiers -> roundtrip preserves exact 5m/1h tiers and estimated_cost_usd
    c1 = normalize_provider_usage(
        "claude",
        {
            "input_tokens": 300,
            "cache_read_input_tokens": 2000,
            "cache_creation_input_tokens": 1000,
            "cache_creation": {"ephemeral_5m_input_tokens": 600, "ephemeral_1h_input_tokens": 400},
            "output_tokens": 250,
            "output_tokens_details": {"thinking_tokens": 80},
            "num_turns": 2,
            "total_cost_usd": 0.031,
        },
        model="claude-sonnet-4",
    )
    c2 = normalize_provider_usage("claude", c1.to_dict(), model="claude-sonnet-4")
    assert c2 == c1
    assert c2.cache_write_5m_tokens == 600 and c2.cache_write_1h_tokens == 400
    assert c2.estimated_cost_usd == c1.estimated_cost_usd

    # AGY roundtrip
    a1 = normalize_provider_usage(
        "agy",
        {"input_tokens": 500, "cache_read_tokens": 1500, "cache_write_tokens": 100, "output_tokens": 180, "reasoning_tokens": 40, "llm_calls": 3},
        model="gemini-2.5-pro",
    )
    a2 = normalize_provider_usage("agy", a1.to_dict(), model="gemini-2.5-pro")
    assert a2 == a1


def test_p1_5_workflow_tier_model_pricing_and_failed_cold_turn_burned_tokens(tmp_path: Path) -> None:
    """P1 #5: pro/flash/flash_lite adopt concrete discovered model for pricing, and failed/timed-out cold turns keep burned tokens."""
    brain_dir = tmp_path / "brain"

    # Case A: Cold workflow turn with model="pro" fails with HTTP 429 AFTER burning tokens into transcript.jsonl
    class _FailingColdHandle:
        def __init__(self) -> None:
            self.conversation_id: str | None = None

        async def __call__(self, prompt: str, schema: Any) -> str:
            self.conversation_id = "cold-fail-429"
            tpath = brain_dir / self.conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
            _append_agy_planner_rows(
                tpath,
                [{"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 2000, "cache_read_tokens": 0, "output_tokens": 300}],
            )
            raise RuntimeError("HTTP 429 RESOURCE_EXHAUSTED")

    # Case B: Cold workflow turn with model="flash" succeeds and discovers concrete "gemini-2.5-flash"
    class _SuccessFlashHandle:
        def __init__(self) -> None:
            self.conversation_id: str | None = None

        async def __call__(self, prompt: str, schema: Any) -> str:
            self.conversation_id = "cold-ok-flash"
            tpath = brain_dir / self.conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
            _append_agy_planner_rows(
                tpath,
                [{"type": "PLANNER_RESPONSE", "model": "gemini-2.5-flash", "input_tokens": 1000, "cache_read_tokens": 500, "output_tokens": 200}],
            )
            return "ok"

    # Case C: Cold workflow turn times out mid-turn AFTER setting conversation_id and writing burned tokens
    class _TimeoutColdHandle:
        def __init__(self) -> None:
            self.conversation_id: str | None = None

        async def __call__(self, prompt: str, schema: Any) -> str:
            self.conversation_id = "cold-timeout-1"
            tpath = brain_dir / self.conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
            _append_agy_planner_rows(
                tpath,
                [{"type": "PLANNER_RESPONSE", "model": "gemini-2.5-pro", "input_tokens": 1500, "cache_read_tokens": 0, "output_tokens": 100}],
            )
            await asyncio.sleep(5.0)
            return "never"

    async def _run() -> tuple[ProviderResult, ProviderResult, ProviderResult]:
        loop = asyncio.get_running_loop()
        tracker = ProcessTracker()

        def _req(nid: str, mdl: str, timeout_s: int = 10) -> ProviderRequest:
            return ProviderRequest(
                node_id=nid, lane_id="L0", role="exec",
                role_config=RoleConfig(provider=ProviderKind.AGY, model=mdl, warm_resume=False),
                repo_dir=tmp_path, run_dir=tmp_path / "run", node_dir=tmp_path / "run" / nid,
                prompt_text="go", log_file=tmp_path / "run" / nid / "exec.log", timeout_s=timeout_s,
            )

        b_fail = AsyncAgentBackend(lambda **_: _FailingColdHandle(), loop=loop, brain_dir=brain_dir, poll_s=0.02)
        b_ok = AsyncAgentBackend(lambda **_: _SuccessFlashHandle(), loop=loop, brain_dir=brain_dir, poll_s=0.02)
        b_to = AsyncAgentBackend(lambda **_: _TimeoutColdHandle(), loop=loop, brain_dir=brain_dir, poll_s=0.02)
        r_fail = await asyncio.to_thread(b_fail.invoke, _req("N1", "pro"), tracker)
        r_ok = await asyncio.to_thread(b_ok.invoke, _req("N2", "flash"), tracker)
        r_to = await asyncio.to_thread(b_to.invoke, _req("N3", "pro", timeout_s=1), tracker)
        b_fail.close()
        b_ok.close()
        b_to.close()
        return r_fail, r_ok, r_to

    r_fail, r_ok, r_to = asyncio.run(_run())
    assert r_fail.rc == 1
    assert r_fail.usage["input_tokens"] == 2000 and r_fail.usage["output_tokens"] == 300
    assert r_fail.effective_model == "gemini-2.5-pro"
    assert r_to.timed_out is True and r_to.usage["input_tokens"] == 1500
    assert r_ok.rc == 0 and r_ok.effective_model == "gemini-2.5-flash"

    # End-to-end DagRunner with role_config.model="flash" adopts concrete "gemini-2.5-flash" for pricing!
    m = {
        "name": "tier-pricing-dag",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_tier"),
        "models": {"executor": {"provider": "agy", "model": "flash", "warm_resume": False}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "nodes": ["A"]}],
        "nodes": [{"id": "A", "lane": "L0", "prompt_text": "do A", "review_enabled": False}],
    }
    spec = load_dag_spec(m, base_dir=tmp_path)

    def _tier_h(req: ProviderRequest) -> ProviderResult:
        atomic_write_text(
            req.node_dir / "verdict.json",
            json.dumps({"node_id": "A", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}),
        )
        return ProviderResult(
            rc=0, elapsed_s=0.1, session_id="s1", final_text="PROCEED",
            effective_model="gemini-2.5-flash",
            usage={"input_tokens": 1000, "cache_read_tokens": 0, "output_tokens": 200, "model": "gemini-2.5-flash"},
        )

    assert DagRunner(spec, backend=MockProviderBackend(_tier_h), poll_interval_s=0.01).run(install_signals=False).ok is True
    tsum = summarize_run_telemetry(spec.run_dir)
    assert "agy/gemini-2.5-flash" in tsum["by_provider_model"]
    assert tsum["estimated_cost_usd"] is not None and tsum["estimated_cost_usd"] > 0


def test_p1_6_verdict_patching_preserves_timeout_and_never_clobbers_prior_retry(tmp_path: Path) -> None:
    """P1 #6: Terminal TIMEOUT is never overwritten by ERROR, and failed pre-route never clobbers Attempt 1's RETRY."""
    db_path = tmp_path / "p1_6.db"
    # 1. Terminal TIMEOUT stays TIMEOUT in both telemetry.jsonl and SQLite turns table
    m_to = {
        "name": "timeout-preserve",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_to"),
        "models": {"executor": {"provider": "codex", "model": "gpt-5.3-codex", "max_retries": 0}},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "failover": {"enabled": False},
        "lanes": [{"id": "L0", "nodes": ["T1"]}],
        "nodes": [{"id": "T1", "lane": "L0", "prompt_text": "slow", "review_enabled": False}],
    }
    spec_to = load_dag_spec(m_to, base_dir=tmp_path)

    def _to_h(req: ProviderRequest) -> ProviderResult:
        return ProviderResult(rc=-1, elapsed_s=2.0, timed_out=True, stderr_tail="TIMEOUT", usage={"input_tokens": 300, "output_tokens": 0})

    DagRunner(spec_to, backend=MockProviderBackend(_to_h), telemetry_db=db_path, poll_interval_s=0.01).run(install_signals=False)
    turns_to = [json.loads(ln) for ln in (spec_to.run_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(turns_to) == 1 and turns_to[0]["verdict"] == "TIMEOUT"
    ledger = TelemetryLedger(db_path)
    db_turns = ledger.get_turns(turns_to[0]["run_id"])
    assert len(db_turns) == 1 and db_turns[0]["verdict"] == "TIMEOUT"

    # 2. Review Attempt 1 -> RETRY; Attempt 2 -> strict family_disjoint early return BEFORE backend invoke -> Attempt 1 stays RETRY!
    m_rev = {
        "name": "disjoint-clobber-guard",
        "repo_dir": str(tmp_path),
        "run_dir": str(tmp_path / "run_rev"),
        "models": {
            "executor": {"provider": "codex", "model": "gpt-5.3-codex", "max_retries": 0},
            "reviewer": {"provider": "claude", "model": "claude-sonnet-4", "mode": "read-only", "max_retries": 1},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "failover": {"enabled": True, "auto_peers": False, "preserve_critic_family_disjoint": "strict"},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "go", "review_enabled": True}],
    }
    spec_rev = load_dag_spec(m_rev, base_dir=tmp_path)
    runner_ref: list[DagRunner] = []

    def _rev_h(req: ProviderRequest) -> ProviderResult:
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}),
            )
            return ProviderResult(rc=0, elapsed_s=0.1, session_id="cx-1", final_text="PROCEED")
        # Review attempt 1 returns garbled output -> triggers REVIEW_RETRY.
        # Before attempt 2 starts, simulate executor family colliding with claude so strict family_disjoint early-returns!
        runner_ref[0].failover.record_node_author_family("N1", RoleConfig(provider=ProviderKind.CLAUDE, model="claude-sonnet-4"))
        return ProviderResult(rc=0, elapsed_s=0.2, session_id="cl-1", final_text="unparseable garbage")

    r_rev = DagRunner(spec_rev, backend=MockProviderBackend(_rev_h), telemetry_db=db_path, poll_interval_s=0.01, retry_backoff_base_s=0.01)
    runner_ref.append(r_rev)
    r_rev.run(install_signals=False)
    rev_turns = [
        json.loads(ln)
        for ln in (spec_rev.run_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln)["role"] == "review"
    ]
    assert len(rev_turns) == 1
    assert rev_turns[0]["verdict"] == "RETRY"


def test_p2_7_ledger_chmod_preservation_symlink_refusal_redaction_and_readonly_reads(tmp_path: Path) -> None:
    """P2 #7: Pre-existing dir perms preserved, symlinked DB refused, turns redacted in SQLite, and read-only DB reads work."""
    existing_dir = tmp_path / "shared_dir"
    existing_dir.mkdir(mode=0o755)
    os.chmod(existing_dir, 0o755)
    db_path = existing_dir / "telemetry.db"
    ledger = TelemetryLedger(db_path)

    home_str = str(Path.home().resolve())
    rec = TurnTelemetryRecord(
        ts="2026-12-18T00:00:00Z",
        run_id="r-p2-7",
        dag_name=f"dag-{home_str}/secret",
        config_id="cfg7",
        config_summary={"lanes": 1},
        node_id="N1",
        lane_id="L0",
        role="exec",
        attempt=1,
        round=0,
        warm_resumed=False,
        forked=False,
        failover_used=False,
        provider="codex",
        model="gpt-5.3-codex",
        effort="high",
        session_id=f"sid-{home_str}/leak",
        rc=0,
        timed_out=False,
        paused=False,
        verdict="PROCEED",
        elapsed_s=1.0,
        usage=NormalizedUsage(uncached_input_tokens=100, output_tokens=50, llm_calls=1, usage_source="stream_json"),
    )
    assert ledger.record_turn(rec) is True
    assert ledger.upsert_run_summary(
        {
            "schema_version": 1,
            "run_id": "r-p2-7",
            "dag_name": f"dag-{home_str}/secret",
            "run_dir": f"{home_str}/run",
            "config_id": "cfg7",
            "config_summary": {"lanes": 1, "nodes": 1},
            "wall_s": 1.0,
            "active_agent_s": 1.0,
            "turns_total": 1,
            "total_tokens": 150,
            "by_provider_model": {"codex/gpt-5.3-codex": {"uncached_input_tokens": 100, "output_tokens": 50, "llm_calls": 1}},
        }
    ) is True

    # 1. Pre-existing parent dir kept 0o755 (NOT mutated to 0o700!)
    assert stat.S_IMODE(existing_dir.stat().st_mode) == 0o755

    # 2. Turn stored in SQLite is redacted (zero raw $HOME)
    stored_turns = ledger.get_turns("r-p2-7")
    assert len(stored_turns) == 1
    assert home_str not in str(stored_turns[0])
    assert "$HOME/secret" in stored_turns[0]["dag_name"]

    # 3. Symlinked DB path is refused cleanly on both read and write
    sym_db = tmp_path / "sym.db"
    sym_db.symlink_to(db_path)
    sym_ledger = TelemetryLedger(sym_db)
    assert sym_ledger.record_turn(rec) is False
    assert sym_ledger.get_run("r-p2-7") is None
    assert sym_ledger.list_runs() == []

    # 4. Read-only DB file (0o444) in read-only dir (0o555) reads cleanly without creating WAL/SHM or mutating perms!
    ro_dir = tmp_path / "ro_dir"
    ro_dir.mkdir()
    ro_db = ro_dir / "ro.db"
    ro_db.write_bytes(db_path.read_bytes())
    os.chmod(ro_db, 0o444)
    os.chmod(ro_dir, 0o555)
    try:
        ro_ledger = TelemetryLedger(ro_db)
        found = ro_ledger.get_run("r-p2-7")
        assert found is not None and found["run_id"] == "r-p2-7"
        assert len(ro_ledger.list_runs()) == 1
        assert len(ro_ledger.get_turns("r-p2-7")) == 1
    finally:
        os.chmod(ro_dir, 0o755)
        os.chmod(ro_db, 0o600)


def test_p2_8_p2_9_p2_10_and_nits_regressions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """P2 #8 (pricing delimiters), P2 #9 (duration overflow + cwd=/), P2 #10 (corrupt JSON, LIKE escape, ledger repricing), and all 4 NITs."""
    # P2 #8: Pricing prefix delimiter boundary
    u = NormalizedUsage(uncached_input_tokens=1000, output_tokens=200, llm_calls=1, usage_source="stream_json")
    assert estimate_cost_usd(u, "gpt-50-unknown") is None
    assert estimate_cost_usd(u, "o300-unknown") is None
    assert estimate_cost_usd(u, "sonneteer") is None
    assert estimate_cost_usd(u, "gpt-5.3-codex-2026-01-01") is not None
    assert estimate_cost_usd(u, "claude-sonnet-4-5-20250929") is not None

    # P2 #9a: Duration multiplication overflow raises ValueError cleanly
    with pytest.raises(ValueError):
        parse_duration_sec("1" + "0" * 308 + "w")

    # P2 #9b + NIT #3 + NIT #4: cwd="/" matches, AGY ignores post-turn unrelated conversationId, Claude sums multi-result cost
    now = time.time()
    ts0 = dt.datetime.fromtimestamp(now - 60, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cdir = tmp_path / "cl" / "p"
    cdir.mkdir(parents=True)
    (cdir / "s1.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "sessionId": "s1", "cwd": str(tmp_path), "timestamp": ts0}),
                json.dumps({"type": "assistant", "requestId": "r1", "timestamp": ts0, "message": {"id": "m1", "model": "claude-sonnet-4", "usage": {"input_tokens": 100, "output_tokens": 50}}}),
                json.dumps({"type": "result", "timestamp": ts0, "total_cost_usd": 0.01}),
                json.dumps({"type": "result", "timestamp": ts0, "total_cost_usd": 0.025}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    adir = tmp_path / "ag"
    for cid, rows in (
        (
            "root-win",
            [
                {"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": f"Active Workspaces:\n- {tmp_path}\n"},
                {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-pro", "input_tokens": 100, "output_tokens": 20, "tool_calls": [{"name": "invoke_subagent"}]},
                {"type": "GENERIC", "created_at": ts0, "content": '{"conversationId": "real-child"}'},
                # Next PLANNER_RESPONSE has NO invoke_subagent -> subsequent GENERIC with unrelated conversationId must NOT link!
                {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-pro", "input_tokens": 100, "output_tokens": 20, "tool_calls": [{"name": "read_file"}]},
                {"type": "GENERIC", "created_at": ts0, "content": 'file text: {"conversationId": "unrelated-conv"}'},
            ],
        ),
        ("real-child", [{"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": f"Active Workspaces:\n- {tmp_path}\n"}, {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-flash", "input_tokens": 50, "output_tokens": 10}]),
        ("unrelated-conv", [{"type": "SYSTEM_MESSAGE", "created_at": ts0, "content": f"Active Workspaces:\n- {tmp_path}\n"}, {"type": "PLANNER_RESPONSE", "created_at": ts0, "model": "gemini-2.5-flash", "input_tokens": 50, "output_tokens": 10}]),
    ):
        p = adir / cid / ".system_generated" / "logs" / "transcript.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rep = scan_local_transcripts(since_sec=3600.0, provider="all", cwd_filter="/", claude_dir=tmp_path / "cl", codex_dir=tmp_path / "none", agy_dir=adir, now_epoch=now)
    assert rep["sessions_scanned"] == 4
    assert rep["by_provider"]["claude"]["reported_cost_usd"] == pytest.approx(0.035, abs=1e-6)
    by_root = {t["root_conversation_id"]: t["agents"] for t in rep["agy_agent_trees"]["trees"]}
    assert by_root == {"root-win": 2, "unrelated-conv": 1}

    # P2 #10a: Corrupt telemetry_summary.json exits 1 cleanly with redacted stderr (no traceback!)
    corrupt_dir = tmp_path / "corrupt_run"
    corrupt_dir.mkdir()
    corrupt_file = corrupt_dir / "telemetry_summary.json"
    corrupt_file.write_text("{not valid json", encoding="utf-8")
    assert cli.main(["telemetry", "run", str(corrupt_file)]) == 1
    assert "failed to load" in capsys.readouterr().err
    assert cli.main(["telemetry", "run", str(corrupt_dir)]) == 1
    assert "failed to load" in capsys.readouterr().err

    # P2 #10b & #10c: SQL LIKE wildcard escape (`get_run("%")` -> None) + `--pricing-file` reprices ledger & standalone summary!
    db_path = tmp_path / "reprice.db"
    ledger = TelemetryLedger(db_path)
    t_rec = TurnTelemetryRecord(
        ts="2026-12-18T00:00:00Z", run_id="run-reprice-1", dag_name="d", config_id="c1", config_summary={"lanes": 1},
        node_id="N1", lane_id="L0", role="exec", attempt=1, round=0, warm_resumed=False, forked=False, failover_used=False,
        provider="codex", model="gpt-5.3-codex", effort="high", session_id="s1", rc=0, timed_out=False, paused=False,
        verdict="PROCEED", elapsed_s=1.0,
        usage=NormalizedUsage(uncached_input_tokens=1_000_000, output_tokens=0, llm_calls=1, estimated_cost_usd=1.75, usage_source="stream_json"),
    )
    ledger.record_turn(t_rec)
    base_summary = {
        "schema_version": 1, "run_id": "run-reprice-1", "dag_name": "d", "run_dir": "$HOME/r",
        "config_id": "c1", "config_summary": {"lanes": 1, "nodes": 1}, "wall_s": 1.0, "active_agent_s": 1.0,
        "turns_total": 1, "total_tokens": 1_000_000, "estimated_cost_usd": 1.75, "effective_cost_usd": 1.75, "cost_label": "est",
        "by_provider_model": {"codex/gpt-5.3-codex": {"uncached_input_tokens": 1_000_000, "output_tokens": 0, "llm_calls": 1, "estimated_cost_usd": 1.75, "effective_cost_usd": 1.75}},
    }
    ledger.upsert_run_summary(base_summary)
    assert ledger.get_run("%") is None
    assert ledger.get_run("_") is None

    custom_p = tmp_path / "p_override.json"
    custom_p.write_text(json.dumps({"gpt-5.3-codex": {"input_per_1m": 50.0, "output_per_1m": 100.0}}), encoding="utf-8")
    assert cli.main(["telemetry", "run", "run-reprice-1", "--db", str(db_path), "--pricing-file", str(custom_p), "--json"]) == 0
    repriced_db = json.loads(capsys.readouterr().out)
    assert repriced_db["estimated_cost_usd"] == pytest.approx(50.0, abs=1e-4)
    assert repriced_db["by_role"]["exec"]["effective_cost_usd"] == pytest.approx(50.0, abs=1e-4)

    standalone_sum = tmp_path / "standalone" / "telemetry_summary.json"
    standalone_sum.parent.mkdir()
    standalone_sum.write_text(json.dumps(base_summary), encoding="utf-8")
    assert cli.main(["telemetry", "run", str(standalone_sum), "--pricing-file", str(custom_p), "--json"]) == 0
    repriced_file = json.loads(capsys.readouterr().out)
    assert repriced_file["estimated_cost_usd"] == pytest.approx(50.0, abs=1e-4)

    # NIT #1: Invalid `--since` redacts raw $HOME path in stderr
    home_str = str(Path.home().resolve())
    assert cli.main(["telemetry", "history", "--since", f"{home_str}/bad", "--db", str(db_path)]) == 1
    err_hist = capsys.readouterr().err
    assert home_str not in err_hist and "$HOME/bad" in err_hist
    assert cli.main(["telemetry", "scan", "--since", f"{home_str}/bad"]) == 1
    err_scan = capsys.readouterr().err
    assert home_str not in err_scan and "$HOME/bad" in err_scan

    # NIT #2: `effective_parallelism=None` formats as `parallelism=-` (not `parallelism=-x`)
    from fast_agent.telemetry import format_run_telemetry

    rendered = format_run_telemetry({**base_summary, "effective_parallelism": None})
    assert "parallelism=-" in rendered
    assert "parallelism=-x" not in rendered


def test_concurrent_multi_lane_recorder_stress(tmp_path: Path) -> None:
    """Concurrent multi-lane RunTelemetryRecorder writes + verdict updates produce zero corrupted JSONL/SQLite rows."""
    import threading
    from fast_agent.telemetry import RunTelemetryRecorder

    run_dir = tmp_path / "stress_run"
    db_path = tmp_path / "stress.db"
    rec = RunTelemetryRecorder(
        run_id="stress-1",
        run_dir=run_dir,
        dag_name="stress-dag",
        config_id="cfg-stress",
        config_summary={"lanes": 4, "nodes": 40, "max_parallel": 4},
        telemetry_db=db_path,
    )
    errors: list[Exception] = []

    def _worker(lane_idx: int) -> None:
        try:
            for k in range(10):
                tid, _ = rec.record_turn(
                    node_id=f"L{lane_idx}_N{k}",
                    lane_id=f"L{lane_idx}",
                    role="exec",
                    attempt=1,
                    round_num=0,
                    warm_resumed=k > 0,
                    forked=False,
                    failover_used=False,
                    provider="codex",
                    model="gpt-5.3-codex",
                    effort="high",
                    session_id=f"s-{lane_idx}",
                    rc=0,
                    timed_out=False,
                    paused=False,
                    verdict=None,
                    elapsed_s=0.1,
                    raw_usage={"input_tokens": 500, "cached_input_tokens": 300 if k > 0 else 0, "output_tokens": 50},
                )
                rec.update_turn_verdict(tid, "PROCEED")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    lines = [ln for ln in (run_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 40
    parsed = [json.loads(ln) for ln in lines]
    assert all(p["verdict"] == "PROCEED" for p in parsed)
    db_turns = TelemetryLedger(db_path).get_turns("stress-1")
    assert len(db_turns) == 40
    assert all(t["verdict"] == "PROCEED" for t in db_turns)


def test_r2_sqlite_null_verdict_update_redaction_and_sidecar_symlinks(tmp_path: Path) -> None:
    """Round-2 P1 + NIT: SQLite NULL verdict patches cleanly to ERROR/FAILED (with $HOME redaction), TIMEOUT stays protected, and -wal/-shm symlinks are refused."""
    from fast_agent.telemetry import RunTelemetryRecorder

    run_dir = tmp_path / "r2_run"
    db_path = tmp_path / "r2.db"
    rec = RunTelemetryRecorder(
        run_id="r2-verdicts",
        run_dir=run_dir,
        dag_name="r2-dag",
        config_id="cfg-r2",
        config_summary={"lanes": 1, "nodes": 3},
        telemetry_db=db_path,
    )
    t_err, _ = rec.record_turn(
        node_id="N1", lane_id="L0", role="exec", attempt=1, round_num=0,
        warm_resumed=False, forked=False, failover_used=False,
        provider="codex", model="gpt-5.3-codex", effort="high", session_id="s1",
        rc=0, timed_out=False, paused=False, verdict=None, elapsed_s=0.1,
        raw_usage={"input_tokens": 100, "output_tokens": 10},
    )
    t_fail, _ = rec.record_turn(
        node_id="N2", lane_id="L0", role="exec", attempt=1, round_num=0,
        warm_resumed=False, forked=False, failover_used=False,
        provider="codex", model="gpt-5.3-codex", effort="high", session_id="s2",
        rc=0, timed_out=False, paused=False, verdict=None, elapsed_s=0.1,
        raw_usage={"input_tokens": 100, "output_tokens": 10},
    )
    t_to, _ = rec.record_turn(
        node_id="N3", lane_id="L0", role="exec", attempt=1, round_num=0,
        warm_resumed=False, forked=False, failover_used=False,
        provider="codex", model="gpt-5.3-codex", effort="high", session_id="s3",
        rc=-1, timed_out=True, paused=False, verdict="TIMEOUT", elapsed_s=1.0,
        raw_usage={"input_tokens": 100, "output_tokens": 0},
    )
    t_home, _ = rec.record_turn(
        node_id="N4", lane_id="L0", role="exec", attempt=1, round_num=0,
        warm_resumed=False, forked=False, failover_used=False,
        provider="codex", model="gpt-5.3-codex", effort="high", session_id="s4",
        rc=0, timed_out=False, paused=False, verdict=None, elapsed_s=0.1,
        raw_usage={"input_tokens": 100, "output_tokens": 10},
    )
    assert t_err and t_fail and t_to and t_home

    home_str = str(Path.home().resolve())
    rec.update_turn_verdict(t_err, "ERROR")
    rec.update_turn_verdict(t_fail, "FAILED")
    rec.update_turn_verdict(t_to, "ERROR")
    rec.update_turn_verdict(t_to, "FAILED")
    rec.update_turn_verdict(t_home, f"ERR:{home_str}/secret")

    jsonl_by_id = {
        json.loads(ln)["turn_id"]: json.loads(ln)["verdict"]
        for ln in (run_dir / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    ledger = TelemetryLedger(db_path)
    db_by_id = {t["turn_id"]: t["verdict"] for t in ledger.get_turns("r2-verdicts")}

    assert jsonl_by_id[t_err] == "ERROR" and db_by_id[t_err] == "ERROR"
    assert jsonl_by_id[t_fail] == "FAILED" and db_by_id[t_fail] == "FAILED"
    assert jsonl_by_id[t_to] == "TIMEOUT" and db_by_id[t_to] == "TIMEOUT"
    assert db_by_id[t_home] == "ERR:$HOME/secret" and home_str not in db_by_id[t_home]

    # Symlinked -wal / -shm sidecars are refused cleanly on both read and write
    decoy = tmp_path / "decoy.bin"
    decoy.write_bytes(b"")
    side_db = tmp_path / "side.db"
    side_db.write_bytes(db_path.read_bytes())
    wal_link = Path(f"{side_db}-wal")
    wal_link.symlink_to(decoy)
    side_ledger = TelemetryLedger(side_db)
    assert side_ledger.get_turns("r2-verdicts") == []
    assert side_ledger.update_turn_verdict(t_err, "PROCEED") is False
    wal_link.unlink()

    shm_link = Path(f"{side_db}-shm")
    shm_link.symlink_to(decoy)
    assert side_ledger.get_turns("r2-verdicts") == []
    assert side_ledger.update_turn_verdict(t_err, "PROCEED") is False


def test_r2_critic_retry_attempts_are_1_and_2_not_1_and_3(tmp_path: Path) -> None:
    """Round-2 P2: Critic retry (review + confirm with 1 retry) records attempts [1, 2] (never skipping 2) and retry_count == 1."""
    # Case A: review retry (attempt 1 unparseable -> attempt 2 PASS)
    run_rev = tmp_path / "run_rev_retry"
    m_rev = {
        "name": "critic-review-retry",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_rev),
        "models": {
            "executor": {"provider": "codex", "model": "gpt-5.3-codex", "max_retries": 0},
            "reviewer": {"provider": "claude", "model": "claude-sonnet-4", "mode": "read-only", "max_retries": 1},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "failover": {"enabled": False},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "go", "review_enabled": True}],
    }
    rev_calls = 0

    def _rev_h(req: ProviderRequest) -> ProviderResult:
        nonlocal rev_calls
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}),
            )
            return ProviderResult(rc=0, elapsed_s=0.1, session_id="cx-1", final_text="PROCEED")
        rev_calls += 1
        if rev_calls == 1:
            return ProviderResult(rc=0, elapsed_s=0.1, session_id="cl-1", final_text="garbled unparseable review")
        return ProviderResult(
            rc=0, elapsed_s=0.1, session_id="cl-2",
            final_text='```json\n{"node_id":"N1","round":"1","verdict":"PASS","summary":"looks good","inspection_anchors":["verdict.json"]}\n```',
        )

    spec_rev = load_dag_spec(m_rev, base_dir=tmp_path)
    assert DagRunner(spec_rev, backend=MockProviderBackend(_rev_h), poll_interval_s=0.01, retry_backoff_base_s=0.01).run(install_signals=False).ok is True
    rev_turns = [
        json.loads(ln)
        for ln in (run_rev / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln)["role"] == "review"
    ]
    assert [t["attempt"] for t in rev_turns] == [1, 2]
    assert [t["verdict"] for t in rev_turns] == ["RETRY", "PASS"]
    tsum_rev = summarize_run_telemetry(run_rev)
    assert tsum_rev["retry_count"] == 1

    # Case B: confirm retry (attempt 1 unparseable -> attempt 2 PASS)
    run_conf = tmp_path / "run_conf_retry"
    m_conf = {
        "name": "critic-confirm-retry",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_conf),
        "models": {
            "executor": {"provider": "codex", "model": "gpt-5.3-codex", "max_retries": 0},
            "reviewer": {"provider": "claude", "model": "claude-sonnet-4", "mode": "read-only", "max_retries": 1},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "failover": {"enabled": False},
        "lanes": [{"id": "L0", "nodes": ["N1"]}],
        "nodes": [{"id": "N1", "lane": "L0", "prompt_text": "go", "review_enabled": True, "fresh_confirm": True}],
    }
    conf_calls = 0

    def _conf_h(req: ProviderRequest) -> ProviderResult:
        nonlocal conf_calls
        if req.role == "exec":
            atomic_write_text(
                req.node_dir / "verdict.json",
                json.dumps({"node_id": "N1", "tag": "PROCEED", "summary": "ok", "hard_invariants_ok": True, "negative_controls_passed": True}),
            )
            return ProviderResult(rc=0, elapsed_s=0.1, session_id="cx-1", final_text="PROCEED")
        if req.role == "review":
            return ProviderResult(
                rc=0, elapsed_s=0.1, session_id="cl-r1",
                final_text='```json\n{"node_id":"N1","round":"1","verdict":"PASS","summary":"ok","inspection_anchors":["verdict.json"]}\n```',
            )
        conf_calls += 1
        if conf_calls == 1:
            return ProviderResult(rc=0, elapsed_s=0.1, session_id="cl-c1", final_text="garbled confirm")
        return ProviderResult(
            rc=0, elapsed_s=0.1, session_id="cl-c2",
            final_text='```json\n{"node_id":"N1","round":"confirm","verdict":"PASS","summary":"confirmed","inspection_anchors":["verdict.json"]}\n```',
        )

    spec_conf = load_dag_spec(m_conf, base_dir=tmp_path)
    assert DagRunner(spec_conf, backend=MockProviderBackend(_conf_h), poll_interval_s=0.01, retry_backoff_base_s=0.01).run(install_signals=False).ok is True
    conf_turns = [
        json.loads(ln)
        for ln in (run_conf / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln)["role"] == "confirm"
    ]
    assert [t["attempt"] for t in conf_turns] == [1, 2]
    assert [t["verdict"] for t in conf_turns] == ["RETRY", "PASS"]
    tsum_conf = summarize_run_telemetry(run_conf)
    assert tsum_conf["retry_count"] == 1



