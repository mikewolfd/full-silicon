"""End-to-end tests for fast-agent:
1. Zero-cost CI-safe subprocess E2E using real executable fake codex/claude shims,
   real CLI invocation, stdin piping, JSONL parsing, warm --resume, mini-plan injection,
   NEEDS_FIX -> fixer -> recheck, timeout os.killpg orphan-free teardown, and SIGINT stop.
2. Live fast-worker hw-run E2E (gated by FAST_AGENT_HW_E2E=1; local CPU + optional M5 bundle).
3. Live real Codex + Claude E2E (gated by FAST_AGENT_LIVE_E2E=1; proves real flags,
   JSONL schemas, strict-mcp, and native session resume end-to-end).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time

import pytest

from fast_agent.beacons import BeaconStore
from fast_agent.hw import resolve_fast_worker_bin
from fast_agent.models import ExecTag, FixTag, PlanTag, ReviewTag, load_dag_spec
from fast_agent.providers import resolve_binary
from fast_agent.runner import DagRunner


FAKE_CODEX_SCRIPT = """#!{python}
import json, pathlib, re, sys

argv = sys.argv[1:]
prompt = sys.stdin.read()
assert argv and argv[0] == "exec", f"unexpected codex argv: {{argv}}"
assert argv[-1] == "-", f"expected trailing '-' stdin marker: {{argv}}"

# Parse -o <final_out>, resume <sid>, and mcp disable flags
final_out = None
for i, tok in enumerate(argv):
    if tok == "-o" and i + 1 < len(argv):
        final_out = pathlib.Path(argv[i + 1])

is_resume = "resume" in argv
resume_sid = argv[argv.index("-") - 1] if is_resume else None
assert any("mcp_servers.playwright.enabled=false" in a for a in argv)

m_ndir = re.search(r"NODE_DIR=([^\\s]+)", prompt)
m_nid = re.search(r"NODE_ID=([A-Za-z0-9._-]+)", prompt)
m_fix = "Hindsight-Safe Fixer" in prompt or "Fix Your Own Work" in prompt
if not m_ndir:
    # Fixer template lists Node directory inside backticks.
    m_ndir = re.search(r"Node directory:\\s*`([^`]+)`", prompt)
if not m_nid:
    m_nid = re.search(r"(?:Fixer|Own Work) — ([A-Za-z0-9._-]+)", prompt)

node_dir = pathlib.Path(m_ndir.group(1))
node_id = m_nid.group(1)
trace_file = node_dir.parent / "shim_trace.jsonl"
sid = resume_sid or f"codex-thr-{{'fix' if m_fix else 'exec'}}-{{node_id}}"

with trace_file.open("a", encoding="utf-8") as tf:
    tf.write(json.dumps({{
        "shim": "codex",
        "role": "fix" if m_fix else "exec",
        "node_id": node_id,
        "is_resume": is_resume,
        "resume_sid": resume_sid,
        "sid": sid,
        "has_mini_plan": "VERIFIED_SEAM_QSA_99" in prompt,
        "has_cold_preload": "Mandatory Skill Preload" in prompt,
    }}) + "\\n")

if m_fix:
    (node_dir / "verdict.json").write_text(json.dumps({{
        "node_id": node_id,
        "tag": "PROCEED",
        "summary": "Fixed by shim codex",
        "hard_invariants_ok": True,
        "negative_controls_passed": True,
    }}), encoding="utf-8")
    (node_dir / "fix.json").write_text(json.dumps({{
        "node_id": node_id,
        "status": "FIXED",
        "summary": "Repaired E1 harness",
        "addressed_errors": ["simulated bug"],
        "rerun_executed": True,
        "new_verdict_tag": "PROCEED",
    }}), encoding="utf-8")
    final_msg = "FIXED"
else:
    if node_id == "E1":
        tag = "ERROR"
    elif node_id == "E2":
        tag = "KILL"
    else:
        tag = "PROCEED"
    (node_dir / "verdict.json").write_text(json.dumps({{
        "node_id": node_id,
        "tag": tag,
        "summary": f"Shim exec {{node_id}} -> {{tag}}",
        "hard_invariants_ok": True,
        "negative_controls_passed": True,
    }}), encoding="utf-8")
    final_msg = f"BEACON_TAG={{tag}}"

if final_out is not None:
    final_out.parent.mkdir(parents=True, exist_ok=True)
    final_out.write_text(final_msg + "\\n", encoding="utf-8")

print(json.dumps({{"type": "thread.started", "thread_id": sid}}))
print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": final_msg}}}}))
print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 42, "output_tokens": 7}}}}))
"""


FAKE_CLAUDE_SCRIPT = """#!{python}
import json, pathlib, re, sys

argv = sys.argv[1:]
prompt = sys.stdin.read()
assert "--strict-mcp-config" in argv, f"missing --strict-mcp-config: {{argv}}"
mcp_idx = argv.index("--mcp-config")
mcp_path = pathlib.Path(argv[mcp_idx + 1])
assert mcp_path.is_file() and json.loads(mcp_path.read_text(encoding="utf-8")) == {{"mcpServers": {{}}}}

is_resume = "--resume" in argv
resume_sid = argv[argv.index("--resume") + 1] if is_resume else None

is_plan = "Mini-Planner (/deep-plan)" in prompt
is_recheck = "recheck after fix" in prompt
if is_plan:
    m_nid = re.search(r"Mini-Planner \\(/deep-plan\\) — ([A-Za-z0-9._-]+)", prompt)
    m_rdir = re.search(r"Run directory / beacons:\\s*`([^`]+)`", prompt)
    run_dir = pathlib.Path(m_rdir.group(1))
    role = "plan"
else:
    m_nid = re.search(r"Blind Pessimistic Audit — ([A-Za-z0-9._-]+)", prompt)
    m_ndir = re.search(r"Node artifact directory:\\s*`([^`]+)`", prompt)
    run_dir = pathlib.Path(m_ndir.group(1)).parent
    role = "recheck" if is_recheck else "review"

node_id = m_nid.group(1)
sid = resume_sid or f"claude-sid-{{role}}-{{node_id}}"
trace_file = run_dir / "shim_trace.jsonl"
with trace_file.open("a", encoding="utf-8") as tf:
    tf.write(json.dumps({{
        "shim": "claude",
        "role": role,
        "node_id": node_id,
        "is_resume": is_resume,
        "resume_sid": resume_sid,
        "sid": sid,
        "has_cold_preload": "Mandatory Skill Preload" in prompt,
    }}) + "\\n")

if is_plan:
    payload = {{
        "node_id": node_id,
        "verdict": "READY",
        "summary": f"Mini-plan ready for {{node_id}}",
        "exact_seams": ["VERIFIED_SEAM_QSA_99"],
        "kill_list_hits": [],
        "negative_controls": ["neg_ctrl_1"],
        "abort_reason": None,
    }}
    result_text = f"VERIFIED_SEAM_QSA_99\\n```json\\n{{json.dumps(payload, indent=2)}}\\n```"
elif role == "review" and node_id == "E1":
    payload = {{
        "node_id": node_id,
        "round": "1",
        "verdict": "NEEDS_FIX",
        "summary": "Simulated harness bug in E1",
        "recommended_beacon_tag": "ERROR",
        "critical_errors": ["simulated bug"],
        "major_gaps": [],
        "minor_gaps": [],
        "rerun_required": True,
    }}
    result_text = f"Audit found simulated bug.\\n```json\\n{{json.dumps(payload, indent=2)}}\\n```"
else:
    payload = {{
        "node_id": node_id,
        "round": "2" if is_recheck else "1",
        "verdict": "PASS",
        "summary": f"Clean {{role}} for {{node_id}}",
        "recommended_beacon_tag": "KILL" if node_id == "E2" else "PROCEED",
        "critical_errors": [],
        "major_gaps": [],
        "minor_gaps": [],
        "rerun_required": False,
    }}
    result_text = f"Looks clean.\\n```json\\n{{json.dumps(payload, indent=2)}}\\n```"

print(json.dumps({{"type": "system", "session_id": sid}}))
print(json.dumps({{"type": "result", "session_id": sid, "result": result_text, "num_turns": 1, "total_cost_usd": 0.0}}))
"""


def _write_executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_e2e_real_cli_fake_codex_and_claude_warm_lane_plan_review_fix(tmp_path: Path, worker_stub: Path) -> None:
    assert resolve_fast_worker_bin(tmp_path) == worker_stub.resolve()
    fake_codex = _write_executable(tmp_path / "fake_codex", FAKE_CODEX_SCRIPT.format(python=sys.executable))
    fake_claude = _write_executable(tmp_path / "fake_claude", FAKE_CLAUDE_SCRIPT.format(python=sys.executable))
    skill = tmp_path / "SKILL.md"
    skill.write_text("# Preloaded Skill\n", encoding="utf-8")

    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for nid in ("E0", "E1", "E2", "E3"):
        (prompts / f"{nid}.md").write_text(
            f"# {nid}\nNODE_ID={{{{NODE_ID}}}}\nNODE_DIR={{{{NODE_DIR}}}}\n",
            encoding="utf-8",
        )

    run_dir = tmp_path / "run"
    manifest = {
        "name": "subprocess-e2e",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {
            "planner": {
                "provider": "claude", "model": "fable", "effort": "high", "mode": "read-only",
                "strict_mcp": True, "warm_resume": True, "binary": str(fake_claude),
            },
            "executor": {
                "provider": "codex", "model": "gpt-6.3-astra", "effort": "xhigh", "mode": "bypass",
                "warm_resume": True, "disable_mcp_servers": ["playwright"], "binary": str(fake_codex),
            },
            "reviewer": {
                "provider": "claude", "model": "fable", "effort": "max", "mode": "read-only",
                "strict_mcp": True, "warm_resume": True, "binary": str(fake_claude),
            },
            "fixer": {
                "provider": "codex", "model": "gpt-6.3-astra", "effort": "medium", "mode": "bypass",
                "warm_resume": True, "disable_mcp_servers": ["playwright"], "binary": str(fake_codex),
            },
        },
        "concurrency": {"max_plan": 2, "max_exec": 2, "max_review": 2, "max_fix": 1, "max_fix_rounds": 1, "recheck_after_fix": True},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L0", "name": "lane0", "nodes": ["E0", "E1"], "skills": [str(skill)]},
            {"id": "L1", "name": "lane1", "nodes": ["E2", "E3"], "skills": [str(skill)]},
        ],
        "nodes": [
            {"id": "E0", "lane": "L0", "wave": 0, "prompt_file": "prompts/E0.md", "plan_enabled": False},
            {"id": "E1", "lane": "L0", "wave": 1, "prompt_file": "prompts/E1.md", "hard_deps": ["E0"], "plan_enabled": False},
            {"id": "E2", "lane": "L1", "wave": 2, "prompt_file": "prompts/E2.md", "hard_deps": ["E1"], "wait_review_of": ["E1"], "plan_enabled": True, "plan_after": ["E0"]},
            {"id": "E3", "lane": "L1", "wave": 3, "prompt_file": "prompts/E3.md", "hard_deps": ["E2"], "plan_enabled": True, "plan_after": ["E2"]},
        ],
    }
    manifest_path = tmp_path / "dag.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Invoke the REAL CLI entrypoint via subprocess (not cli_main in-process).
    proc = subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "run", str(manifest_path), "--json"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"CLI failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    store = BeaconStore(run_dir)
    assert store.read_exec_tag("E0") == ExecTag.PROCEED
    assert store.read_exec_tag("E1") == ExecTag.PROCEED  # fixed & flipped from ERROR!
    assert store.read_fix_tag("E1") == FixTag.FIXED
    assert store.read_recheck_tag("E1") == ReviewTag.PASS
    assert store.read_plan_tag("E2") == PlanTag.READY
    assert store.read_exec_tag("E2") == ExecTag.KILL
    assert store.read_exec_tag("E3") == ExecTag.SKIPPED_UPSTREAM_KILL
    assert store.read_plan_tag("E3") == PlanTag.SKIPPED

    # Inspect real shim invocation trace to verify warm --resume, strict isolation, and mini-plan handoff.
    traces = [json.loads(line) for line in (run_dir / "shim_trace.jsonl").read_text(encoding="utf-8").splitlines()]
    e0_exec = next(t for t in traces if t["shim"] == "codex" and t["role"] == "exec" and t["node_id"] == "E0")
    e1_exec = next(t for t in traces if t["shim"] == "codex" and t["role"] == "exec" and t["node_id"] == "E1")
    e1_fix = next(t for t in traces if t["shim"] == "codex" and t["role"] == "fix" and t["node_id"] == "E1")
    e2_exec = next(t for t in traces if t["shim"] == "codex" and t["role"] == "exec" and t["node_id"] == "E2")

    assert e0_exec["is_resume"] is False and e0_exec["has_cold_preload"] is True
    assert e1_exec["is_resume"] is True and e1_exec["resume_sid"] == e0_exec["sid"] and e1_exec["has_cold_preload"] is False
    # Default fix_with="executor": the agent that wrote E1 fixes it by resuming L0's executor thread.
    assert e1_fix["is_resume"] is True and e1_fix["resume_sid"] == e0_exec["sid"]
    # Mini-planner verified seam must have been injected into E2's stdin prompt!
    assert e2_exec["has_mini_plan"] is True

    # L0 reviewer must have resumed warm across E0 -> E1 -> E1 recheck!
    l0_revs = [t for t in traces if t["shim"] == "claude" and t["node_id"] in {"E0", "E1"}]
    assert len(l0_revs) == 3
    assert l0_revs[0]["is_resume"] is False and l0_revs[0]["has_cold_preload"] is True
    assert l0_revs[1]["is_resume"] is True and l0_revs[1]["resume_sid"] == l0_revs[0]["sid"]
    assert l0_revs[2]["is_resume"] is True and l0_revs[2]["resume_sid"] == l0_revs[0]["sid"]


def test_e2e_timeout_kills_entire_process_group_zero_orphans(tmp_path: Path) -> None:
    gc_pid_file = tmp_path / "grandchild.pid"
    run_dir = tmp_path / "run"
    # Child spawns a grandchild `sleep 60`, records grandchild PID, and hangs until killed.
    cmd = [
        "/bin/sh",
        "-c",
        f"sleep 60 & echo $! > {gc_pid_file}; wait",
    ]
    manifest = {
        "name": "timeout-killpg",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {"executor": {"provider": "command", "max_retries": 0}},
        "audit": {"forbid_repo_edits": False},
        "lanes": [{"id": "L0", "nodes": ["HANG"]}],
        "nodes": [
            {"id": "HANG", "lane": "L0", "command": cmd, "timeout_s": 1, "review_enabled": False},
        ],
    }
    spec = load_dag_spec(manifest, base_dir=tmp_path)
    runner = DagRunner(spec, poll_interval_s=0.05)
    summary = runner.run(install_signals=False)

    assert summary.ok is False
    assert runner.store.read_exec_tag("HANG") == ExecTag.ERROR
    assert runner.store.read_json("HANG").get("timed_out") is True
    assert gc_pid_file.is_file()
    gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
    # Give OS a tiny slice to reap the killed grandchild.
    deadline = time.monotonic() + 3.0
    while _pid_alive(gc_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_alive(gc_pid), f"Grandchild pid {gc_pid} survived timeout killpg!"


def test_e2e_sigint_detach_pauses_and_killpg(tmp_path: Path) -> None:
    gc_pid_file = tmp_path / "sig_gc.pid"
    ready_flag = tmp_path / "sig_ready.flag"
    run_dir = tmp_path / "run"
    manifest = {
        "name": "sigint-e2e",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {"executor": {"provider": "command", "max_retries": 0}},
        "audit": {"forbid_repo_edits": False},
        "lanes": [{"id": "L0", "nodes": ["N1", "N2"]}],
        "nodes": [
            {
                "id": "N1",
                "lane": "L0",
                "command": ["/bin/sh", "-c", f"sleep 60 & echo $! > {gc_pid_file}; touch {ready_flag}; wait"],
                "timeout_s": 30,
                "review_enabled": False,
            },
            {
                "id": "N2",
                "lane": "L0",
                "command": [sys.executable, "-c", "print('should not run')"],
                "hard_deps": ["N1"],
                "review_enabled": False,
            },
        ],
    }
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, "-m", "fast_agent.cli", "run", str(mpath), "-q"],
        cwd=str(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_flag.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready_flag.is_file(), "N1 never became ready before SIGINT"
        proc.send_signal(signal.SIGINT)
        rc = proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

    # First Ctrl-C = immediate detach-pause: resumable, exits with distinct paused code 2 (not 0=complete).
    assert rc == 2
    store = BeaconStore(run_dir)
    assert store.stop_requested() is False
    assert store.is_detach_pause() is True
    assert store.read_exec_tag("N1", allow_override=False) == ExecTag.PAUSED
    # A command node has no agent session to continue: it is held (not "mid-turn") and simply re-runs on resume.
    assert not store.read_json("N1").get("paused_mid_turn")
    assert store.read_exec_tag("N2") == ExecTag.WAITING_DEPS
    assert store.live_runner_pid() is None
    gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 3.0
    while _pid_alive(gc_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_alive(gc_pid), f"Grandchild pid {gc_pid} survived SIGINT killpg!"


PAUSABLE_CODEX_SCRIPT = """#!{python}
import json, pathlib, re, sys, time

argv = sys.argv[1:]
prompt = sys.stdin.read()
final_out = None
for i, tok in enumerate(argv):
    if tok == "-o" and i + 1 < len(argv):
        final_out = pathlib.Path(argv[i + 1])

is_resume = "resume" in argv
resume_sid = argv[argv.index("-") - 1] if is_resume else None
is_continuation = "Resuming After Operator Pause" in prompt

m_ndir = re.search(r"NODE_DIR=([^\\s]+)", prompt)
m_nid = re.search(r"NODE_ID=([A-Za-z0-9._-]+)", prompt)
if is_continuation:
    m_ndir = re.search(r"Inspect `([^`]+)` first", prompt)
    m_nid = re.search(r"Node `([A-Za-z0-9._-]+)`", prompt)

node_dir = pathlib.Path(m_ndir.group(1))
node_id = m_nid.group(1)
run_dir = node_dir.parent
sid = resume_sid or f"codex-live-sid-{{node_id}}"

# Emit thread.started IMMEDIATELY & flush (matches real `codex exec --json` behavior!)
print(json.dumps({{"type": "thread.started", "thread_id": sid}}), flush=True)

with (run_dir / "pause_trace.jsonl").open("a", encoding="utf-8") as tf:
    tf.write(json.dumps({{
        "node_id": node_id,
        "is_resume": is_resume,
        "resume_sid": resume_sid,
        "sid": sid,
        "is_continuation": is_continuation,
    }}) + "\\n")

# On first (non-continuation) attempt of E0, touch started flag and sleep until paused mid-turn!
if node_id == "E0" and not is_continuation:
    (run_dir / "e0_mid_turn.flag").write_text(sid, encoding="utf-8")
    time.sleep(30)

(node_dir / "verdict.json").write_text(json.dumps({{
    "node_id": node_id,
    "tag": "PROCEED",
    "summary": f"Completed {{node_id}} (continuation={{is_continuation}}, resume={{is_resume}})",
    "hard_invariants_ok": True,
    "negative_controls_passed": True,
}}), encoding="utf-8")
if final_out is not None:
    final_out.parent.mkdir(parents=True, exist_ok=True)
    final_out.write_text("BEACON_TAG=PROCEED\\n", encoding="utf-8")
print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": "BEACON_TAG=PROCEED"}}}}), flush=True)
"""


def test_e2e_immediate_mid_turn_pause_and_live_resume_preserves_session(tmp_path: Path) -> None:
    """Pause mid-turn via `fast-agent pause --immediate`, then `fast-agent resume` in-process with ZERO context loss."""
    shim = _write_executable(tmp_path / "pausable_codex", PAUSABLE_CODEX_SCRIPT.format(python=sys.executable))
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for nid in ("E0", "E1"):
        (prompts / f"{nid}.md").write_text(f"# {nid}\nNODE_ID={{{{NODE_ID}}}}\nNODE_DIR={{{{NODE_DIR}}}}\n", encoding="utf-8")

    run_dir = tmp_path / "run_live_pause"
    manifest = {
        "name": "live-pause-e2e",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {
            "executor": {"provider": "codex", "model": "gpt-6.3-astra", "warm_resume": True, "binary": str(shim)},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [{"id": "L0", "name": "lane0", "nodes": ["E0", "E1"]}],
        "nodes": [
            {"id": "E0", "lane": "L0", "wave": 0, "prompt_file": "prompts/E0.md", "review_enabled": False},
            {"id": "E1", "lane": "L0", "wave": 1, "prompt_file": "prompts/E1.md", "hard_deps": ["E0"], "review_enabled": False},
        ],
    }
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, "-m", "fast_agent.cli", "run", str(mpath), "-q"],
        cwd=str(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait until E0 is mid-turn (after emitting thread.started).
        flag = run_dir / "e0_mid_turn.flag"
        deadline = time.monotonic() + 10.0
        while not flag.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert flag.is_file(), "E0 never entered mid-turn state"
        orig_sid = flag.read_text(encoding="utf-8").strip()

        # Issue immediate pause via real CLI!
        p_res = subprocess.run(
            [sys.executable, "-m", "fast_agent.cli", "pause", str(run_dir), "--immediate", "--json"],
            cwd=str(tmp_path), capture_output=True, text=True, check=True,
        )
        assert json.loads(p_res.stdout)["runner_pid"] == proc.pid

        # Wait until E0 transitions to PAUSED beacon with preserved session_id.
        store = BeaconStore(run_dir)
        deadline = time.monotonic() + 10.0
        while store.read_exec_tag("E0", allow_override=False) != ExecTag.PAUSED and time.monotonic() < deadline:
            time.sleep(0.05)
        assert store.read_exec_tag("E0", allow_override=False) == ExecTag.PAUSED
        assert store.read_json("E0").get("paused_mid_turn") is True
        assert store.read_json("E0").get("session_id") == orig_sid

        # Resume live runner via real CLI!
        r_res = subprocess.run(
            [sys.executable, "-m", "fast_agent.cli", "resume", str(run_dir), "--json"],
            cwd=str(tmp_path), capture_output=True, text=True, check=True,
        )
        assert json.loads(r_res.stdout)["action"] == "unpaused_live_runner"
        rc = proc.wait(timeout=15)
        assert rc == 0, f"Runner failed after resume:\n{proc.stderr.read() if proc.stderr else ''}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

    store = BeaconStore(run_dir)
    assert store.read_exec_tag("E0") == ExecTag.PROCEED
    assert store.read_exec_tag("E1") == ExecTag.PROCEED
    traces = [json.loads(line) for line in (run_dir / "pause_trace.jsonl").read_text(encoding="utf-8").splitlines()]
    # Call 0: E0 cold; Call 1: E0 resumed continuation on EXACT SAME session_id; Call 2: E1 warm resume on SAME session_id!
    assert len(traces) == 3
    assert traces[0]["node_id"] == "E0" and traces[0]["is_resume"] is False
    assert traces[1]["node_id"] == "E0" and traces[1]["is_resume"] is True and traces[1]["is_continuation"] is True
    assert traces[1]["resume_sid"] == traces[0]["sid"]
    assert traces[2]["node_id"] == "E1" and traces[2]["is_resume"] is True and traces[2]["resume_sid"] == traces[0]["sid"]


def test_e2e_detach_pause_and_cross_process_resume_preserves_session(tmp_path: Path) -> None:
    """Pause mid-turn with `--immediate --detach` (runner exits cleanly!), then `fast-agent resume <run_dir>` relaunches seamlessly."""
    shim = _write_executable(tmp_path / "pausable_codex_d", PAUSABLE_CODEX_SCRIPT.format(python=sys.executable))
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for nid in ("E0", "E1"):
        (prompts / f"{nid}.md").write_text(f"# {nid}\nNODE_ID={{{{NODE_ID}}}}\nNODE_DIR={{{{NODE_DIR}}}}\n", encoding="utf-8")

    run_dir = tmp_path / "run_detach_pause"
    manifest = {
        "name": "detach-pause-e2e",
        "repo_dir": str(tmp_path),
        "run_dir": str(run_dir),
        "models": {
            "executor": {"provider": "codex", "model": "gpt-6.3-astra", "warm_resume": True, "binary": str(shim)},
        },
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"]},
        "lanes": [
            {"id": "L0", "name": "lane0", "nodes": ["E0"]},
            {"id": "L1", "name": "lane1", "nodes": ["E1"]},
        ],
        "nodes": [
            {"id": "E0", "lane": "L0", "wave": 0, "prompt_file": "prompts/E0.md", "review_enabled": False},
            {"id": "E1", "lane": "L1", "wave": 1, "prompt_file": "prompts/E1.md", "hard_deps": ["E0"], "review_enabled": False},
        ],
    }
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, "-m", "fast_agent.cli", "run", str(mpath), "-q"],
        cwd=str(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        flag = run_dir / "e0_mid_turn.flag"
        deadline = time.monotonic() + 10.0
        while not flag.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert flag.is_file()
        orig_sid = flag.read_text(encoding="utf-8").strip()

        # Pause with --immediate --detach -> runner checkpoints session and exits with paused code 2!
        subprocess.run(
            [sys.executable, "-m", "fast_agent.cli", "pause", str(run_dir), "--immediate", "--detach"],
            cwd=str(tmp_path), check=True, capture_output=True, text=True,
        )
        rc = proc.wait(timeout=15)
        assert rc == 2, f"Detach-pause should exit with paused code 2, got {rc}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

    store = BeaconStore(run_dir)
    assert store.live_runner_pid() is None
    assert store.read_exec_tag("E0", allow_override=False) == ExecTag.PAUSED
    assert store.read_exec_tag("E1", allow_override=False) == ExecTag.WAITING_DEPS

    # One-command `fast-agent resume <run_dir>` auto-discovers manifest and finishes with preserved session!
    res = subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "resume", str(run_dir), "-q", "--json"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Cross-process resume failed:\n{res.stdout}\n{res.stderr}"
    assert store.read_exec_tag("E0") == ExecTag.PROCEED
    assert store.read_exec_tag("E1") == ExecTag.PROCEED
    traces = [json.loads(line) for line in (run_dir / "pause_trace.jsonl").read_text(encoding="utf-8").splitlines()]
    e0_calls = [t for t in traces if t["node_id"] == "E0"]
    assert len(e0_calls) == 2
    assert e0_calls[1]["is_resume"] is True and e0_calls[1]["is_continuation"] is True
    assert e0_calls[1]["resume_sid"] == orig_sid


@pytest.mark.skipif(os.environ.get("FAST_AGENT_HW_E2E") != "1", reason="Set FAST_AGENT_HW_E2E=1 to run live fast-worker hw-run E2E")
@pytest.mark.usefixtures("live_worker")
def test_e2e_hw_run_via_live_fast_worker(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[3]
    script = tmp_path / "probe.py"
    script.write_text("import sys; print('HW_RUN_OK', ' '.join(sys.argv[1:]))\n", encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable, "-m", "fast_agent.cli", "hw-run",
            "--repo-dir", str(repo),
            "--target", "cpu",
            "--profile", "cpu",
            "--pausable",
            "--node-id", "HW_E2E",
            "--est-sec", "15",
            "--timeout-sec", "60",
            str(script), "--", "hello", "world",
        ],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"hw-run failed:\n{proc.stdout}\n{proc.stderr}"
    assert "HW_RUN_OK hello world" in proc.stdout

    if os.environ.get("FAST_AGENT_HW_E2E_M5") == "1":
        proc_m5 = subprocess.run(
            [
                sys.executable, "-m", "fast_agent.cli", "hw-run",
                "--repo-dir", str(repo),
                "--target", "m5",
                "--profile", "express",
                "--require", "chip=M5",
                "--sync-bundle",
                "--node-id", "HW_E2E_M5",
                "--est-sec", "20",
                "--timeout-sec", "60",
                str(script), "--", "remote", "m5",
            ],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc_m5.returncode == 0, f"hw-run M5 failed:\n{proc_m5.stdout}\n{proc_m5.stderr}"
        assert "HW_RUN_OK remote m5" in proc_m5.stdout


@pytest.mark.skipif(os.environ.get("FAST_AGENT_LIVE_E2E") != "1", reason="Set FAST_AGENT_LIVE_E2E=1 to run live Codex + Claude E2E")
@pytest.mark.usefixtures("live_worker")
def test_e2e_live_codex_and_claude_warm_lane(tmp_path: Path) -> None:
    codex_bin = resolve_binary("codex")
    claude_bin = resolve_binary("claude")
    assert codex_bin is not None, "codex binary required for live E2E"
    assert claude_bin is not None, "claude binary required for live E2E"

    repo = Path(__file__).resolve().parents[3]
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "T1.md").write_text(
        "# Live Smoke T1\n"
        "Do NOT modify any file inside the git repo.\n"
        "Write ONLY `{{NODE_DIR}}/verdict.json` containing valid JSON:\n"
        '`{"node_id":"T1","tag":"PROCEED","summary":"Live T1 OK","hard_invariants_ok":true,"negative_controls_passed":true,"metrics":{"step":1}}`\n'
        "Then print `BEACON_TAG=PROCEED`.\n",
        encoding="utf-8",
    )
    (prompts / "T2.md").write_text(
        "# Live Smoke T2 (Warm Resume + Mini-Plan)\n"
        "Do NOT modify any file inside the git repo.\n"
        "Confirm you see `{{RUN_DIR}}/T1/verdict.json` and `{{NODE_DIR}}/mini_plan.md`.\n"
        "Write ONLY `{{NODE_DIR}}/verdict.json` containing valid JSON:\n"
        '`{"node_id":"T2","tag":"PROCEED","summary":"Live T2 warm resume OK","hard_invariants_ok":true,"negative_controls_passed":true,"metrics":{"step":2}}`\n'
        "Then print `BEACON_TAG=PROCEED`.\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    manifest = {
        "name": "live-codex-claude-e2e",
        "repo_dir": str(repo),
        "run_dir": str(run_dir),
        "models": {
            "planner": {
                "provider": "claude", "model": "fable", "effort": "low", "mode": "read-only",
                "strict_mcp": True, "warm_resume": True, "timeout_s": 120,
            },
            "executor": {
                "provider": "codex", "model": "gpt-6.3-astra", "effort": "low", "mode": "bypass",
                "warm_resume": True, "disable_mcp_servers": ["flutter_mcp", "playwright", "openaiDeveloperDocs"], "timeout_s": 180,
            },
            "reviewer": {
                "provider": "claude", "model": "fable", "effort": "low", "mode": "read-only",
                "strict_mcp": True, "warm_resume": True, "timeout_s": 120,
            },
            "fixer": {
                "provider": "codex", "model": "gpt-6.3-astra", "effort": "low", "mode": "bypass",
                "warm_resume": True, "disable_mcp_servers": ["flutter_mcp", "playwright", "openaiDeveloperDocs"], "timeout_s": 180,
            },
        },
        "concurrency": {"max_plan": 1, "max_exec": 1, "max_review": 1, "max_fix": 1, "max_fix_rounds": 1},
        "audit": {"forbid_repo_edits": False, "required_artifacts": ["verdict.json"], "check_python_syntax": False},
        "lanes": [{"id": "L0", "name": "live-smoke", "nodes": ["T1", "T2"], "skills": []}],
        "nodes": [
            {"id": "T1", "lane": "L0", "wave": 0, "prompt_file": "prompts/T1.md", "plan_enabled": False},
            {"id": "T2", "lane": "L0", "wave": 1, "prompt_file": "prompts/T2.md", "hard_deps": ["T1"], "plan_enabled": True, "plan_after": []},
        ],
    }
    mpath = tmp_path / "dag.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "run", str(mpath), "--json"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"Live E2E failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    store = BeaconStore(run_dir)
    assert store.read_exec_tag("T1") == ExecTag.PROCEED
    assert store.read_exec_tag("T2") == ExecTag.PROCEED
    assert store.read_plan_tag("T2") == PlanTag.READY
    assert (run_dir / "T2" / "mini_plan.md").is_file()
    assert store.read_review_tag("T1") in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES}
    assert store.read_review_tag("T2") in {ReviewTag.PASS, ReviewTag.PASS_WITH_NOTES}

    # Verify real session IDs were captured and resumed warm on Turn 2!
    t1_j = store.read_json("T1")
    t2_j = store.read_json("T2")
    assert t1_j.get("session_id"), f"T1 missing codex session_id: {t1_j}"
    assert t2_j.get("resumed") is True and t2_j.get("session_id") == t1_j["session_id"]

    r1_j = store.read_json("T1.review")
    r2_j = store.read_json("T2.review")
    assert r1_j.get("session_id"), f"T1.review missing claude session_id: {r1_j}"
    assert r2_j.get("resumed") is True and r2_j.get("session_id") == r1_j["session_id"]
