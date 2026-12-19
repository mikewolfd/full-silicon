"""CPU-only tests for fs-hgmp: executor ``[fw-tick]``, ``PYTHONUNBUFFERED=1``, and ``[fw-receipt]``.

Verifies:
- A silent child emits periodic ``[fw-tick]`` lines whose ``idle`` grows, while ticks never
  advance ``last_output_at``, never replace ``last_log_line``, and never reset the
  ``stall_timeout_sec`` anchor (a silent child is still stall-killed).
- Ticks land on their own line even when the child left a partial line, and concurrent
  ``CappedLogWriter`` child writes + ``write_marker`` ticks never interleave or corrupt lines.
- ``tick_interval_sec=0`` disables ticks; ``FAST_WORKER_TICK_SEC`` sets the daemon default;
  ``bool`` / ``NaN`` / ``inf`` / negative values are rejected across ``ExecutionSpec``,
  ``JobSpec``, ``from_dict`` round-trips, and ``resolve_tick_interval_sec``.
- Darwin ``fp_mib`` (``ri_phys_footprint``) is emitted alongside ``rss_mib`` with zero
  subprocess spawns during tick sampling.
- ``PYTHONUNBUFFERED=1`` is injected so unflushed Python prints reach the log before exit,
  while a job-set value (including ``"0"`` and empty) is preserved verbatim.
- Terminal ``[fw-receipt]`` lines and ``receipt.extra["termination_trigger"]`` are emitted
  by ``WorkerAgent`` across succeeded, failed, timed_out, stall_timeout, and cancelled runs,
  survive ``StateStore.compact_terminal_jobs()``, and never alter ``last_output_at`` or
  ``last_log_line``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from fast_worker import cli
from fast_worker.agent import AgentConfig, WorkerAgent, _ActiveJob, _LocalLogShipper
from fast_worker.executor import (
    DEFAULT_TICK_INTERVAL_SEC,
    RECEIPT_LINE_PREFIX,
    TICK_INTERVAL_ENV,
    TICK_LINE_PREFIX,
    CappedLogWriter,
    ExecutionReceipt,
    ExecutionSpec,
    JobExecutor,
    _sanitize_receipt_failure,
    classify_termination_trigger,
    execute_job,
    format_terminal_receipt_line,
    resolve_tick_interval_sec,
)
from fast_worker.models import (
    PREEMPT_REQUEUE_EXIT_CODE,
    JobReceipt,
    JobRecord,
    JobSpec,
    JobState,
    NodeConfig,
    NodeRecord,
    NodeTelemetry,
    Profile,
)
import fast_worker.placement as placement_mod
from fast_worker.placement import (
    read_pid_cpu_rss_sample,
    read_pid_tick_sample,
)
from fast_worker.telemetry import HostBurdenSample, HostHardwareProfile
from fast_worker.protocol import ClaimResult, LeaseHeartbeatResult, ValidationError
from fast_worker.store import StateStore

_TICK_RE = re.compile(
    r"^\[fw-tick\] elapsed=(?P<elapsed>[0-9.]+) idle=(?P<idle>[0-9.]+)"
    r"(?: rss_mib=(?P<rss>[0-9]+))?(?: fp_mib=(?P<fp>[0-9]+))?"
    r"(?: cpu_pct=(?P<cpu>[0-9]+))?(?: paused=1)?$"
)

_RECEIPT_RE = re.compile(
    r"^\[fw-receipt\] state=(?P<state>[a-z0-9_.-]+) exit_code=(?P<exit_code>-?[0-9]+|none)"
    r" trigger=(?P<trigger>[a-z0-9_.-]+)"
    r"(?: wall_s=(?P<wall_s>[0-9.]+))?"
    r"(?: peak_mib=(?P<peak_mib>[0-9]+))?"
    r"(?: swap_mib=(?P<swap_mib>[+-][0-9.]+))?"
    r"(?: artifacts=(?P<artifacts>[0-9]+))?"
    r"(?: failure=(?P<failure>\S+))?$"
)


def _tick_lines(log_path: Path) -> list[str]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return [ln for ln in text.splitlines() if TICK_LINE_PREFIX in ln]


def _parse_ticks(lines: list[str]) -> list[re.Match[str]]:
    matches = []
    for ln in lines:
        m = _TICK_RE.match(ln)
        assert m is not None, f"malformed tick line: {ln!r}"
        matches.append(m)
    return matches


# ---------------------------------------------------------------------------
# 1. Executor-emitted [fw-tick] liveness
# ---------------------------------------------------------------------------


def test_silent_child_emits_ticks_with_growing_idle_without_advancing_output(tmp_path: Path) -> None:
    log_path = tmp_path / "silent.log"
    receipt = execute_job(
        ExecutionSpec(
            job_id="hgmp-silent",
            cmd=["sleep", "3"],
            tick_interval_sec=1.0,
            log_path=str(log_path),
        )
    )
    assert receipt.state == "succeeded"
    ticks = _parse_ticks(_tick_lines(log_path))
    assert len(ticks) >= 2
    idles = [float(m["idle"]) for m in ticks]
    elapsed = [float(m["elapsed"]) for m in ticks]
    assert idles == sorted(idles) and idles[-1] > idles[0]
    assert elapsed == sorted(elapsed)
    # A silent child never produced output: idle tracks elapsed (start anchor never moved).
    for e, i in zip(elapsed, idles):
        assert abs(e - i) < 0.5
    # Ticks are executor markers, not child output.
    assert receipt.last_output_at == pytest.approx(receipt.started_at, abs=1e-6)
    assert receipt.last_log_line is None
    # Native tree probe reports resident memory for the live `sleep` child.
    assert any(m["rss"] is not None for m in ticks)


def test_stall_timeout_still_fires_on_silent_child_despite_ticks(tmp_path: Path) -> None:
    log_path = tmp_path / "stall.log"
    t0 = time.monotonic()
    receipt = execute_job(
        ExecutionSpec(
            job_id="hgmp-stall",
            cmd=["sh", "-c", "echo boot; sleep 30"],
            tick_interval_sec=0.2,
            stall_timeout_sec=1.2,
            kill_grace_sec=0.5,
            log_path=str(log_path),
        )
    )
    assert receipt.state == "timed_out"
    assert receipt.failure_reason == "stall_timeout"
    assert time.monotonic() - t0 < 8.0
    assert len(_tick_lines(log_path)) >= 2
    assert receipt.last_log_line == "boot"


def test_ticks_preserve_last_log_line_and_split_partial_lines(tmp_path: Path) -> None:
    log_path = tmp_path / "partial.log"
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="hgmp-partial",
            cmd=["sh", "-c", "echo real-line; printf 'partial'; sleep 1.6; printf ' done\\n'"],
            tick_interval_sec=0.4,
            log_path=str(log_path),
        )
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and len(_tick_lines(log_path)) < 2:
        time.sleep(0.05)
    # While silent, "last=" display still shows real child output, never a tick.
    assert handle.last_log_line == "real-line"
    receipt = handle.wait(timeout=10.0)
    assert receipt.state == "succeeded"
    lines = log_path.read_text(encoding="utf-8").splitlines()
    tick_lines = [ln for ln in lines if TICK_LINE_PREFIX in ln]
    assert len(tick_lines) >= 2
    # Every tick sits on its own line even though the child was mid-line.
    _parse_ticks(tick_lines)
    assert lines[0] == "real-line"
    assert "partial" in lines
    assert receipt.last_log_line == "partial done"


def test_tick_zero_disables_ticks(tmp_path: Path) -> None:
    log_path = tmp_path / "off.log"
    receipt = execute_job(
        ExecutionSpec(
            job_id="hgmp-off",
            cmd=["sleep", "1.5"],
            tick_interval_sec=0.0,
            log_path=str(log_path),
        )
    )
    assert receipt.state == "succeeded"
    assert _tick_lines(log_path) == []


def test_daemon_env_default_tick_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_tick_interval_sec(None, {}) == DEFAULT_TICK_INTERVAL_SEC == 60.0
    assert resolve_tick_interval_sec(None, {TICK_INTERVAL_ENV: "15"}) == 15.0
    assert resolve_tick_interval_sec(None, {TICK_INTERVAL_ENV: "0"}) == 0.0
    for bad in ("", "abc", "-1", "nan", "inf"):
        assert resolve_tick_interval_sec(None, {TICK_INTERVAL_ENV: bad}) == 60.0
    # Explicit per-job value beats the daemon default.
    assert resolve_tick_interval_sec(2.0, {TICK_INTERVAL_ENV: "15"}) == 2.0
    assert resolve_tick_interval_sec(0.0, {TICK_INTERVAL_ENV: "15"}) == 0.0

    monkeypatch.setenv(TICK_INTERVAL_ENV, "0.5")
    log_path = tmp_path / "envdefault.log"
    receipt = execute_job(
        ExecutionSpec(job_id="hgmp-envdefault", cmd=["sleep", "1.6"], log_path=str(log_path))
    )
    assert receipt.state == "succeeded"
    assert len(_tick_lines(log_path)) >= 2


def test_busy_child_tick_reports_cpu_pct(tmp_path: Path) -> None:
    log_path = tmp_path / "busy.log"
    code = "import time\nend = time.monotonic() + 2.4\nwhile time.monotonic() < end:\n    pass\n"
    receipt = execute_job(
        ExecutionSpec(
            job_id="hgmp-busy",
            cmd=[sys.executable, "-c", code],
            tick_interval_sec=0.8,
            log_path=str(log_path),
        )
    )
    assert receipt.state == "succeeded"
    ticks = _parse_ticks(_tick_lines(log_path))
    cpus = [int(m["cpu"]) for m in ticks if m["cpu"] is not None]
    assert cpus, "expected cpu_pct on at least one tick"
    assert max(cpus) >= 10


def test_read_pid_cpu_rss_sample_self_and_missing() -> None:
    sample = read_pid_cpu_rss_sample(os.getpid())
    if sys.platform == "darwin" or sys.platform.startswith("linux"):
        assert sample is not None
        cpu_sec, rss_mib = sample
        assert cpu_sec >= 0.0
        assert rss_mib > 1.0
    assert read_pid_cpu_rss_sample(0) is None
    assert read_pid_cpu_rss_sample(-5) is None


# ---------------------------------------------------------------------------
# 2. PYTHONUNBUFFERED injection
# ---------------------------------------------------------------------------


def test_unflushed_python_print_visible_before_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    log_path = tmp_path / "unbuffered.log"
    code = "import time\nprint('early-line')\ntime.sleep(3)\nprint('late-line')\n"
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="hgmp-unbuffered",
            cmd=[sys.executable, "-c", code],
            tick_interval_sec=0.0,
            log_path=str(log_path),
        )
    )
    seen_while_running = False
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        if "early-line" in log_path.read_text(encoding="utf-8", errors="replace"):
            seen_while_running = handle.is_running
            break
        time.sleep(0.05)
    receipt = handle.wait(timeout=10.0)
    assert receipt.state == "succeeded"
    assert seen_while_running, "unflushed print must reach the log before the child exits"
    assert receipt.last_log_line == "late-line"


@pytest.mark.parametrize(
    ("job_env", "expected"),
    [
        ({}, "1"),
        ({"PYTHONUNBUFFERED": "0"}, "0"),
        ({"PYTHONUNBUFFERED": ""}, ""),
        ({"PYTHONUNBUFFERED": "yes"}, "yes"),
    ],
)
def test_pythonunbuffered_injected_unless_job_sets_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_env: dict[str, str], expected: str
) -> None:
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    out_json = tmp_path / "env.json"
    code = (
        "import json, os, sys\n"
        "json.dump({'v': os.environ.get('PYTHONUNBUFFERED')}, open(sys.argv[1], 'w'))\n"
    )
    receipt = execute_job(
        ExecutionSpec(
            job_id="hgmp-env",
            cmd=[sys.executable, "-c", code, str(out_json)],
            env=dict(job_env),
            tick_interval_sec=0.0,
            log_path=str(tmp_path / "env.log"),
        )
    )
    assert receipt.state == "succeeded"
    assert json.loads(out_json.read_text(encoding="utf-8"))["v"] == expected


# ---------------------------------------------------------------------------
# 3. Spec wiring: ExecutionSpec, JobSpec, CLI
# ---------------------------------------------------------------------------


def test_execution_spec_tick_roundtrip_and_validation() -> None:
    spec = ExecutionSpec(job_id="rt", cmd=["true"], tick_interval_sec=5)
    data = spec.to_dict()
    assert data["tick_interval_sec"] == 5.0
    assert ExecutionSpec.from_dict(json.loads(json.dumps(data))) == spec
    default = ExecutionSpec(job_id="rt2", cmd=["true"])
    assert default.tick_interval_sec is None
    assert ExecutionSpec.from_dict(default.to_dict()).tick_interval_sec is None
    assert ExecutionSpec(job_id="rt3", cmd=["true"], tick_interval_sec=0).tick_interval_sec == 0.0
    for bad in (-1.0, float("nan"), float("inf"), True, "5"):
        with pytest.raises(ValueError):
            ExecutionSpec(job_id="bad", cmd=["true"], tick_interval_sec=bad)  # type: ignore[arg-type]


def test_job_spec_tick_roundtrip_and_validation() -> None:
    spec = JobSpec(cmd=["echo", "x"], tick_interval_sec=30)
    spec.validate()
    data = spec.to_dict()
    assert data["tick_interval_sec"] == 30.0
    assert JobSpec.from_dict(json.loads(json.dumps(data))).tick_interval_sec == 30.0
    # Unset stays absent on the wire so older peers see an unchanged payload.
    unset = JobSpec(cmd=["echo", "x"])
    assert "tick_interval_sec" not in unset.to_dict()
    assert JobSpec.from_dict(unset.to_dict()).tick_interval_sec is None
    JobSpec(cmd=["echo", "x"], tick_interval_sec=0).validate()
    for bad in (-1.0, float("nan"), True, "5"):
        with pytest.raises(ValidationError):
            JobSpec(cmd=["echo", "x"], tick_interval_sec=bad).validate()  # type: ignore[arg-type]


@pytest.mark.parametrize("subcommand", ["submit", "run"])
def test_cli_tick_sec_flag_wires_into_job_spec(subcommand: str) -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        [subcommand, "--profile", "cpu", "--est-sec", "10", "--tick-sec", "5", "--", "true"]
    )
    spec = cli._build_job_spec(args, ["true"])
    assert spec.tick_interval_sec == 5.0
    args_default = parser.parse_args([subcommand, "--profile", "cpu", "--est-sec", "10", "--", "true"])
    assert cli._build_job_spec(args_default, ["true"]).tick_interval_sec is None


# ---------------------------------------------------------------------------
# 4. Hardening: CappedLogWriter concurrency, Darwin fp_mib, zero-subprocess,
#    strict bool/NaN/inf deserialization, and [fw-receipt] + compaction
# ---------------------------------------------------------------------------


def test_capped_log_writer_concurrent_drain_and_markers_no_corruption(tmp_path: Path) -> None:
    log_path = tmp_path / "stress.log"
    r_fd, w_fd = os.pipe()
    r_file = os.fdopen(r_fd, "rb", buffering=0)
    liveness_seen: list[tuple[float, str]] = []
    writer = CappedLogWriter(
        log_path,
        max_log_bytes=1024 * 1024,
        started_at=1000.0,
        started_mono=10.0,
        on_output_liveness=lambda ts, line: liveness_seen.append((ts, line)),
        liveness_throttle_sec=0.0,
    )
    writer.start(r_file)

    stop_markers = threading.Event()
    marker_count = 0

    def _spam_markers() -> None:
        nonlocal marker_count
        idx = 0
        while not stop_markers.is_set() and idx < 250:
            if writer.write_marker(
                f"{TICK_LINE_PREFIX} elapsed={idx * 0.1:.1f} idle=0.0 rss_mib=12 cpu_pct=50"
            ):
                marker_count += 1
            idx += 1
            time.sleep(0.0005)

    def _spam_child() -> None:
        try:
            for idx in range(200):
                # Alternate partial writes and complete lines to hammer _at_line_start.
                os.write(w_fd, f"child-chunk-{idx}-partA".encode("utf-8"))
                if idx % 3 == 0:
                    time.sleep(0.0004)
                os.write(w_fd, f"-partB\n".encode("utf-8"))
            os.write(w_fd, b"final-child-line\n")
        finally:
            os.close(w_fd)

    t_marker = threading.Thread(target=_spam_markers)
    t_child = threading.Thread(target=_spam_child)
    t_marker.start()
    t_child.start()
    t_child.join(timeout=10.0)
    stop_markers.set()
    t_marker.join(timeout=5.0)
    writer.join(timeout=5.0)

    assert marker_count >= 1
    lines = log_path.read_text(encoding="utf-8").splitlines()
    tick_lines = [ln for ln in lines if TICK_LINE_PREFIX in ln]
    assert len(tick_lines) == marker_count
    # Every single tick line must be cleanly isolated on its own intact line.
    _parse_ticks(tick_lines)
    # Ticks never leak into last_log_line or the liveness callback.
    assert writer.last_log_line == "final-child-line"
    assert all(TICK_LINE_PREFIX not in ln for _ts, ln in liveness_seen)


def test_capped_log_writer_markers_after_truncation_and_marker_cap(tmp_path: Path) -> None:
    log_path = tmp_path / "trunc.log"
    r_fd, w_fd = os.pipe()
    r_file = os.fdopen(r_fd, "rb", buffering=0)
    writer = CappedLogWriter(
        log_path,
        max_log_bytes=32,
        max_marker_bytes=160,
        started_at=1000.0,
        started_mono=10.0,
    )
    writer.start(r_file)
    try:
        os.write(w_fd, b"x" * 128 + b"\n")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not writer.truncated:
            time.sleep(0.01)
        assert writer.truncated is True
        # Markers still write cleanly after child log truncation, up to max_marker_bytes.
        tick = f"{TICK_LINE_PREFIX} elapsed=1.0 idle=1.0 rss_mib=10 cpu_pct=0"
        assert writer.write_marker(tick) is True
        assert writer.write_marker(tick) is True
        # Eventually bounded by max_marker_bytes so sub-second tick floods cannot grow unbounded.
        results = [writer.write_marker(tick) for _ in range(10)]
        assert results[-1] is False
    finally:
        os.close(w_fd)
    writer.join(timeout=5.0)
    lines = log_path.read_text(encoding="utf-8").splitlines()
    tick_lines = [ln for ln in lines if TICK_LINE_PREFIX in ln]
    assert len(tick_lines) >= 2
    _parse_ticks(tick_lines)


def test_tick_validation_rejects_bool_nan_inf_negative_across_roundtrips() -> None:
    for bad in (True, False, -0.1, float("nan"), float("inf"), float("-inf"), "5"):
        with pytest.raises(ValueError):
            resolve_tick_interval_sec(bad)  # type: ignore[arg-type]

    for bad in (True, False, -1.0, float("nan"), float("inf"), "5"):
        with pytest.raises(ValueError):
            ExecutionSpec.from_dict({"job_id": "bad-rt", "cmd": ["true"], "tick_interval_sec": bad})
        spec = JobSpec.from_dict({"cmd": ["echo", "x"], "tick_interval_sec": bad})
        with pytest.raises(ValidationError):
            spec.validate()
        # Surviving to_dict -> from_dict must still be rejected by validate().
        round_tripped = JobSpec.from_dict(spec.to_dict())
        with pytest.raises(ValidationError):
            round_tripped.validate()


def test_darwin_fp_mib_and_zero_subprocess_tick_sampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = read_pid_tick_sample(os.getpid())
    if sys.platform == "darwin":
        assert sample is not None
        cpu_sec, rss_mib, fp_mib = sample
        assert cpu_sec >= 0.0
        assert rss_mib > 1.0
        assert fp_mib is not None and fp_mib > 1.0
    elif sys.platform.startswith("linux"):
        assert sample is not None
        cpu_sec, rss_mib, fp_mib = sample
        assert cpu_sec >= 0.0
        assert rss_mib > 1.0
        assert fp_mib is None

    log_path = tmp_path / "nosubproc.log"
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="hgmp-nosubproc",
            cmd=["sleep", "1.5"],
            tick_interval_sec=0.0,
            log_path=str(log_path),
        )
    )
    try:
        spawned: list[str] = []

        def _forbid(*_a: Any, **_kw: Any) -> Any:
            spawned.append("spawned")
            raise AssertionError("tick sampling must not spawn any subprocess")

        monkeypatch.setattr(subprocess, "Popen", _forbid)
        monkeypatch.setattr(subprocess, "run", _forbid)
        monkeypatch.setattr(subprocess, "check_output", _forbid)
        rss_mib, fp_mib, cpu_pct = handle._sample_tick_cpu_rss(time.monotonic())
        assert spawned == []
        if sys.platform == "darwin":
            assert rss_mib is not None and rss_mib > 0.0
            assert fp_mib is not None and fp_mib > 0.0
            assert cpu_pct is not None and cpu_pct >= 0.0
        elif sys.platform.startswith("linux"):
            assert rss_mib is not None and rss_mib > 0.0
            assert fp_mib is None
            assert cpu_pct is not None and cpu_pct >= 0.0
    finally:
        monkeypatch.undo()
        handle.cancel("test_done")
        handle.wait(timeout=5.0)

    if sys.platform == "darwin":
        # End-to-end silent child tick line includes fp_mib on macOS.
        log_fp = tmp_path / "darwin_fp.log"
        rec = execute_job(
            ExecutionSpec(
                job_id="hgmp-fp-e2e",
                cmd=["sleep", "1.3"],
                tick_interval_sec=0.4,
                log_path=str(log_fp),
            )
        )
        assert rec.state == "succeeded"
        ticks = _parse_ticks(_tick_lines(log_fp))
        assert ticks
        assert any(m["fp"] is not None for m in ticks)


def test_format_terminal_receipt_line_and_trigger_classification() -> None:
    assert classify_termination_trigger("succeeded", 0, None) == "normal"
    assert classify_termination_trigger("failed", 2, "exit_code_2") == "nonzero_exit"
    assert classify_termination_trigger("timed_out", -9, "timed_out") == "timeout"
    assert classify_termination_trigger("timed_out", -9, "stall_timeout") == "stall_timeout"
    assert classify_termination_trigger("mem_limit_exceeded", -9, "mem_limit_exceeded") == "mem_limit_exceeded"
    assert classify_termination_trigger("cancelled", None, "cancelled") == "cancelled"
    assert classify_termination_trigger("cancelled", None, "fencing_abort") == "fencing_abort"
    assert classify_termination_trigger("lease_lost", None, "lease_lost") == "lease_lost"
    assert (
        classify_termination_trigger("failed", 1, "preflight_exit_1", extra={"preflight_failed": True})
        == "precheck_failed"
    )
    assert classify_termination_trigger("failed", None, "launch_error:FileNotFoundError:nope") == "launch_failed"

    home = str(Path.home())
    line = format_terminal_receipt_line(
        state="failed",
        exit_code=1,
        termination_trigger="nonzero_exit",
        wall_s=12.34,
        peak_mib=1840.2,
        swap_mib=-0.01,
        artifacts=2,
        failure_reason=f"err at {home}/secret/file.py token=sk-1234567890abcdef host.local",
    )
    assert _RECEIPT_RE.match(line) is not None
    assert home not in line
    assert "sk-1234567890abcdef" not in line
    assert "host.local" not in line
    assert "swap_mib=+0.0" in line
    assert "artifacts=2" in line


class _ReceiptFakeProbe:
    def __init__(self, *, swap_mib: float = 12.0) -> None:
        self._swap_mib = swap_mib
        self._hw = HostHardwareProfile(
            os="darwin" if sys.platform == "darwin" else "linux",
            arch="arm64",
            hostname="test-receipt-node.local",
            node_id="test-receipt-node",
            brand="Apple M4 Pro",
            chip_family="M4 Pro",
            hw_model="Mac16,7",
            mem_gb=48.0,
            cpu_cores=14,
            perf_cores=10,
            eff_cores=4,
            has_eff_cores=True,
            gpu_cores=20,
            has_nax=False,
            ane_cores=16,
            os_version="15.0",
        )

    def probe_hardware(self) -> HostHardwareProfile:
        return self._hw

    def sample_burden(self) -> HostBurdenSample:
        return HostBurdenSample(
            timestamp=time.time(),
            free_uma_gb=32.0,
            total_mem_gb=48.0,
            swap_used_mib=self._swap_mib,
            swap_delta_10s_mib=0.0,
            vm_pressure="normal",
            thermal_state="nominal",
            agx_device_util_pct=0.0,
            cpu_util_pct=5.0,
        )

    def list_processes(self) -> list[Any]:
        return []


class _ReceiptStoreClient:
    """In-process coordinator bridge backed by a real StateStore for end-to-end agent tests."""

    def __init__(self, store: StateStore) -> None:
        self.store = store
        self.lock = threading.Lock()
        self.logs: dict[str, bytearray] = {}
        self.completions: list[dict[str, Any]] = []
        self.heartbeats: list[dict[str, Any]] = []

    def register_node(
        self,
        node_id: str,
        caps: Any,
        *,
        config: NodeConfig | None = None,
        telemetry: NodeTelemetry | None = None,
    ) -> NodeRecord:
        self.store.register_node(node_id, caps, config=config, telemetry=telemetry)
        return self.store.get_node(node_id)

    def heartbeat_node(self, node_id: str, telemetry: NodeTelemetry) -> NodeRecord:
        self.store.heartbeat_node(node_id, telemetry)
        return self.store.get_node(node_id)

    def claim_job(
        self,
        node_id: str,
        *,
        lease_ttl_sec: float = 30.0,
        telemetry: Any = None,
    ) -> ClaimResult:
        return self.store.claim_next_job(
            node_id,
            lease_ttl_sec=lease_ttl_sec,
            telemetry=telemetry,
        )

    def heartbeat_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        lease_ttl_sec: float = 30.0,
        last_output_at: float | None = None,
        last_log_line: str | None = None,
        phase: str | None = None,
        **_kw: Any,
    ) -> LeaseHeartbeatResult:
        with self.lock:
            self.heartbeats.append(
                {
                    "job_id": job_id,
                    "last_output_at": last_output_at,
                    "last_log_line": last_log_line,
                    "phase": phase,
                }
            )
        res = self.store.renew_lease(
            job_id,
            node_id,
            fencing_token,
            lease_ttl_sec=lease_ttl_sec,
            last_output_at=last_output_at,
            last_log_line=last_log_line,
            phase=phase,
        )
        return LeaseHeartbeatResult(
            abort=bool(res["abort"]),
            cancel_requested=bool(res["cancel_requested"]),
            preempt_requested=bool(res.get("preempt_requested", False)),
            preempted_by=res.get("preempted_by"),
            lease_expires_at=res.get("lease_expires_at"),
        )

    def append_job_logs(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        chunk: bytes | str,
    ) -> dict[str, Any]:
        self.store.verify_job_fencing(job_id, node_id, fencing_token)
        raw = chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk)
        with self.lock:
            buf = self.logs.setdefault(job_id, bytearray())
            buf.extend(raw)
        return {"bytes_written": len(raw)}

    def release_job(self, job_id: str, node_id: str, fencing_token: int, *, reason: str = "") -> None:
        self.store.release_job(job_id, node_id, fencing_token, reason=reason)

    def complete_job(
        self,
        job_id: str,
        node_id: str,
        fencing_token: int,
        *,
        state: JobState | str,
        exit_code: int | None = None,
        failure_reason: str | None = None,
        receipt: dict[str, Any] | None = None,
        artifact_ids: list[str] | None = None,
    ) -> JobRecord:
        rec = self.store.complete_job(
            job_id,
            node_id,
            fencing_token,
            state=state,
            exit_code=exit_code,
            failure_reason=failure_reason,
            receipt=receipt,
            artifact_ids=artifact_ids,
        )
        with self.lock:
            self.completions.append(
                {
                    "job_id": job_id,
                    "state": str(state),
                    "exit_code": exit_code,
                    "failure_reason": failure_reason,
                    "receipt": dict(receipt) if receipt is not None else None,
                }
            )
        return rec

    def get_logs_text(self, job_id: str) -> str:
        with self.lock:
            return bytes(self.logs.get(job_id, b"")).decode("utf-8", errors="replace")


def _wait_for(pred: Any, timeout: float = 12.0, label: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {label}")


def test_worker_agent_emits_fw_receipt_and_preserves_trigger_across_compaction(
    tmp_path: Path,
) -> None:
    store = StateStore(tmp_path / "fw_receipt.db")
    try:
        client = _ReceiptStoreClient(store)
        probe = _ReceiptFakeProbe(swap_mib=24.0)
        agent = WorkerAgent(
            client,  # type: ignore[arg-type]
            AgentConfig(
                node_id="test-receipt-node",
                state_dir=tmp_path / "agent-state",
                legacy_gpu_lock_path=None,
                claim_poll_sec=0.02,
                burden_interval_sec=5.0,
                log_flush_interval_sec=0.05,
                auto_scan_weights=False,
            ),
            probe=probe,  # type: ignore[arg-type]
            executor=JobExecutor(),
        )

        # Submit 4 outcomes covering succeeded (with partial trailing line), failed,
        # wall timeout, and stall_timeout.
        cases = [
            (
                "rec-ok",
                JobSpec.from_profile(
                    Profile.CPU,
                    ["sh", "-c", "printf 'hello-partial'"],
                    tick_interval_sec=0.0,
                    est_sec=5.0,
                ),
                "succeeded",
                0,
                "normal",
                "hello-partial",
            ),
            (
                "rec-fail",
                JobSpec.from_profile(
                    Profile.CPU,
                    ["sh", "-c", "echo boom-line; exit 7"],
                    tick_interval_sec=0.0,
                    est_sec=5.0,
                ),
                "failed",
                7,
                "nonzero_exit",
                "boom-line",
            ),
            (
                "rec-timeout",
                JobSpec.from_profile(
                    Profile.CPU,
                    ["sh", "-c", "echo start-timeout; sleep 30"],
                    timeout_sec=0.8,
                    kill_grace_sec=0.3,
                    tick_interval_sec=0.3,
                    est_sec=5.0,
                ),
                "timed_out",
                None,
                "timeout",
                "start-timeout",
            ),
            (
                "rec-stall",
                JobSpec.from_profile(
                    Profile.CPU,
                    ["sh", "-c", "echo start-stall; sleep 30"],
                    stall_timeout_sec=0.9,
                    kill_grace_sec=0.3,
                    tick_interval_sec=0.25,
                    est_sec=5.0,
                ),
                "timed_out",
                None,
                "stall_timeout",
                "start-stall",
            ),
        ]

        for jid, spec, *_rest in cases:
            store.submit_job(spec, job_id=jid)

        agent.start()
        try:
            _wait_for(
                lambda: len(client.completions) == len(cases),
                timeout=20.0,
                label="all 4 jobs to complete",
            )
        finally:
            agent.shutdown(grace_sec=1.0)

        for jid, _spec, exp_state, exp_rc, exp_trigger, exp_last_line in cases:
            rec = store.get_job(jid)
            assert str(rec.state) == exp_state
            if exp_rc is not None:
                assert rec.exit_code == exp_rc
            assert rec.receipt is not None
            parsed_receipt = JobReceipt.from_dict(rec.receipt)
            assert parsed_receipt.extra.get("termination_trigger") == exp_trigger

            # [fw-receipt] appears on its own intact line in the uploaded log.
            log_text = client.get_logs_text(jid)
            log_lines = log_text.splitlines()
            receipt_lines = [ln for ln in log_lines if RECEIPT_LINE_PREFIX in ln]
            assert len(receipt_lines) == 1, f"{jid}: expected 1 [fw-receipt], got {log_lines!r}"
            m = _RECEIPT_RE.match(receipt_lines[0])
            assert m is not None, f"{jid}: malformed receipt line {receipt_lines[0]!r}"
            assert m["state"] == exp_state
            assert m["trigger"] == exp_trigger
            assert m["wall_s"] is not None
            assert m["peak_mib"] is not None
            assert m["swap_mib"] == "+0.0"
            assert m["artifacts"] == "0"
            if exp_state == "succeeded":
                assert m["failure"] is None
                # Leading newline was inserted after the child's partial line.
                assert log_lines[0] == "hello-partial"
                assert log_lines[-1] == receipt_lines[0]
            else:
                assert m["failure"] is not None

            # Neither [fw-tick] nor [fw-receipt] may pollute last_log_line.
            assert rec.last_log_line != receipt_lines[0]
            assert rec.last_log_line is None or (
                RECEIPT_LINE_PREFIX not in rec.last_log_line
                and TICK_LINE_PREFIX not in rec.last_log_line
            )
            if rec.last_log_line is not None:
                assert rec.last_log_line == exp_last_line

            # Add bulky contender_samples to force compaction and verify termination_trigger survives.
            raw_rec = dict(rec.receipt)
            raw_extra = dict(raw_rec.get("extra") or {})
            raw_extra["contender_samples"] = [{"ts": i, "cpu": 1.0} for i in range(50)]
            raw_rec["extra"] = raw_extra
            with store._write_tx() as tx:
                tx.execute(
                    "UPDATE jobs SET receipt_json = ?, finished_at = ?, compacted_at = NULL WHERE job_id = ?",
                    (json.dumps(raw_rec), 100.0, jid),
                )

        summary = store.compact_terminal_jobs(older_than_sec=0.0, now=10_000.0)
        assert summary["compacted_jobs"] == len(cases)
        for jid, _spec, _exp_state, _exp_rc, exp_trigger, _exp_last_line in cases:
            compacted = store.get_job(jid)
            assert compacted.receipt is not None
            assert "contender_samples" not in compacted.receipt.get("extra", {})
            assert compacted.receipt["extra"]["termination_trigger"] == exp_trigger
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Blind-review regression tests (P1/P2 fixes)
# ---------------------------------------------------------------------------


def _make_dummy_shipper(tmp_path: Path) -> _LocalLogShipper:
    job = JobRecord(
        job_id="ship-unit",
        spec=JobSpec.from_profile(Profile.CPU, ["true"]),
        state=JobState.RUNNING,
        fencing_token=1,
    )
    entry = _ActiveJob(job=job, fencing_token=1)
    return _LocalLogShipper(
        log_path=tmp_path / "dummy.log",
        entry=entry,
        node_id="n1",
        client=None,  # type: ignore[arg-type]
        interval_sec=0.1,
        on_fencing_abort=lambda *_a, **_kw: None,
    )


def test_log_shipper_partial_line_followed_by_marker_does_not_advance_liveness(
    tmp_path: Path,
) -> None:
    shipper = _make_dummy_shipper(tmp_path)
    # 1. Partial child line emits once, then synthetic '\n[fw-tick] ...\n' does NOT re-trigger liveness.
    assert shipper._extract_liveness_line(b"loading...") == ("loading...", True)
    assert shipper._extract_liveness_line(
        b"\n[fw-tick] elapsed=60.0 idle=60.0 rss_mib=12 cpu_pct=0\n"
    ) == (None, False)
    assert shipper._extract_liveness_line(
        b"[fw-tick] elapsed=120.0 idle=120.0 rss_mib=12 cpu_pct=0\n"
    ) == (None, False)

    # 2. Partial child line followed by synthetic '\n[fw-receipt] ...\n' does NOT advance liveness.
    shipper2 = _make_dummy_shipper(tmp_path)
    assert shipper2._extract_liveness_line(b"partial-prompt") == ("partial-prompt", True)
    assert shipper2._extract_liveness_line(
        b"\n[fw-receipt] state=succeeded exit_code=0 trigger=normal wall_s=1.0\n"
    ) == (None, False)

    # 3. Partial child line followed by more real child text + marker DOES update to full line.
    shipper3 = _make_dummy_shipper(tmp_path)
    assert shipper3._extract_liveness_line(b"hello") == ("hello", True)
    assert shipper3._extract_liveness_line(
        b" world\n[fw-tick] elapsed=1.0 idle=0.0 rss_mib=12 cpu_pct=0\n"
    ) == ("hello world", True)

    # 4. End-to-end WorkerAgent + StateStore: silent child after partial prompt keeps last_output_at frozen across ticks + receipt.
    store = StateStore(tmp_path / "partial_agent.db")
    try:
        client = _ReceiptStoreClient(store)
        agent = WorkerAgent(
            client,  # type: ignore[arg-type]
            AgentConfig(
                node_id="partial-node",
                state_dir=tmp_path / "partial-state",
                legacy_gpu_lock_path=None,
                claim_poll_sec=0.02,
                burden_interval_sec=5.0,
                log_flush_interval_sec=0.05,
                lease_ttl_sec=6.0,
                lease_heartbeat_sec=0.25,
                auto_scan_weights=False,
            ),
            probe=_ReceiptFakeProbe(),  # type: ignore[arg-type]
            executor=JobExecutor(),
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["sh", "-c", "printf 'partial-prompt'; sleep 1.6"],
                tick_interval_sec=0.3,
                est_sec=5.0,
            ),
            job_id="partial-e2e",
        )
        agent.start()
        try:
            _wait_for(lambda: len(client.completions) == 1, timeout=12.0, label="partial-e2e completion")
        finally:
            agent.shutdown(grace_sec=1.0)

        rec = store.get_job("partial-e2e")
        assert rec.state == JobState.SUCCEEDED
        assert rec.receipt is not None
        started_at = float(rec.receipt["started_at"])
        finished_at = float(rec.receipt["finished_at"])
        log_text = client.get_logs_text("partial-e2e")
        assert len([ln for ln in log_text.splitlines() if TICK_LINE_PREFIX in ln]) >= 2
        assert len([ln for ln in log_text.splitlines() if RECEIPT_LINE_PREFIX in ln]) == 1
        # Heartbeats fired across multiple ticks, yet last_output_at stayed frozen near the initial printf!
        job_hbs = [hb for hb in client.heartbeats if hb["job_id"] == "partial-e2e"]
        assert len(job_hbs) >= 2
        assert rec.last_output_at is not None
        assert rec.last_output_at - started_at < 0.7
        assert finished_at - rec.last_output_at >= 0.7
        assert rec.last_log_line == "partial-prompt"
    finally:
        store.close()


def test_log_shipper_split_markers_across_chunk_boundaries(tmp_path: Path) -> None:
    # Case A: '[fw-tick]' split mid-prefix after real child line.
    s1 = _make_dummy_shipper(tmp_path)
    assert s1._extract_liveness_line(b"real-output\n[fw-ti") == ("real-output", True)
    assert s1._extract_liveness_line(b"ck] elapsed=60.0 idle=60.0 rss_mib=12 cpu_pct=0\n") == (
        None,
        False,
    )

    # Case B: false-positive marker prefix resolves to normal child line '[fw-timer done'.
    s2 = _make_dummy_shipper(tmp_path)
    assert s2._extract_liveness_line(b"real-output\n[fw-ti") == ("real-output", True)
    assert s2._extract_liveness_line(b"mer done\n") == ("[fw-timer done", True)

    # Case C: '[fw-tick] ...' split after the prefix space across two chunks.
    s3 = _make_dummy_shipper(tmp_path)
    assert s3._extract_liveness_line(b"[fw-tick] elapsed=60.0 ") == (None, False)
    assert s3._extract_liveness_line(b"idle=60.0 rss_mib=12 cpu_pct=0\n") == (None, False)

    # Case D: '[fw-receipt]' split mid-prefix across chunks.
    s4 = _make_dummy_shipper(tmp_path)
    assert s4._extract_liveness_line(b"done\n[fw-rec") == ("done", True)
    assert s4._extract_liveness_line(b"eipt] state=succeeded exit_code=0 trigger=normal\n") == (
        None,
        False,
    )

    # Case E: whitespace-only child line still counts as child output without polluting last_log_line.
    s5 = _make_dummy_shipper(tmp_path)
    assert s5._extract_liveness_line(b"   \n") == (None, True)


def test_sanitize_receipt_failure_redacts_auth_schemes_and_comma_paths() -> None:
    for raw, secret in (
        ("HTTP 401 Authorization: Bearer my-super-secret-jwt-token", "my-super-secret-jwt-token"),
        ("HTTP 401 Authorization: Basic dXNlcjpwYXNz", "dXNlcjpwYXNz"),
        ("HTTP 401 Authorization: Token tok_123456789", "tok_123456789"),
        ("Authorization=Bearer another-secret-val", "another-secret-val"),
    ):
        sanitized = _sanitize_receipt_failure(raw)
        assert sanitized is not None
        assert secret not in sanitized
        assert "<redacted>" in sanitized

    sample_abs_path = "/".join(["", "var", "alice", "secret", "file.py"])
    comma_path = _sanitize_receipt_failure(f"err,{sample_abs_path}")
    assert comma_path is not None
    assert sample_abs_path not in comma_path
    assert "alice" not in comma_path
    assert "<path>" in comma_path


def test_paused_job_tick_emits_paused_flag(tmp_path: Path) -> None:
    log_path = tmp_path / "paused.log"
    executor = JobExecutor()
    handle = executor.launch(
        ExecutionSpec(
            job_id="hgmp-paused-tick",
            cmd=["sleep", "10"],
            pausable=True,
            tick_interval_sec=0.25,
            log_path=str(log_path),
        )
    )
    try:
        assert handle.pause() is True
        deadline = time.monotonic() + 3.0
        paused_ticks: list[str] = []
        while time.monotonic() < deadline:
            paused_ticks = [ln for ln in _tick_lines(log_path) if ln.endswith(" paused=1")]
            if paused_ticks:
                break
            time.sleep(0.05)
        assert paused_ticks, f"expected paused=1 tick, got {_tick_lines(log_path)!r}"
        _parse_ticks(paused_ticks)
    finally:
        handle.resume()
        handle.cancel("test_done")
        handle.wait(timeout=5.0)


def test_agent_receipt_paths_preempt_requeue_terminal_variants_and_unwritable_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = StateStore(tmp_path / "variants.db")
    try:
        client = _ReceiptStoreClient(store)

        # 1. Cooperative preemption requeue (exit 75, preemptible=True): must NOT append [fw-receipt].
        agent = WorkerAgent(
            client,  # type: ignore[arg-type]
            AgentConfig(
                node_id="var-node",
                state_dir=tmp_path / "var-state",
                legacy_gpu_lock_path=None,
                claim_poll_sec=0.02,
                burden_interval_sec=5.0,
                log_flush_interval_sec=0.05,
                auto_scan_weights=False,
            ),
            probe=_ReceiptFakeProbe(),  # type: ignore[arg-type]
            executor=JobExecutor(),
        )
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["sh", "-c", f"echo checkpointing; exit {PREEMPT_REQUEUE_EXIT_CODE}"],
                preemptible=True,
                tick_interval_sec=0.0,
                est_sec=5.0,
            ),
            job_id="var-requeue",
        )
        # Keep the node from re-claiming after release by releasing once and observing state=QUEUED.
        orig_release = client.release_job
        released_ids: list[str] = []

        def _capture_release(jid: str, nid: str, tok: int, *, reason: str = "") -> None:
            released_ids.append(jid)
            orig_release(jid, nid, tok, reason=reason)
            # Cancel right after release so it won't loop claiming again.
            store.cancel_job(jid)

        client.release_job = _capture_release  # type: ignore[method-assign]

        # 2. Preflight failure -> trigger=precheck_failed + [fw-receipt] in logs.
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["echo", "never"],
                preflight_cmd="echo pf-bad; exit 3",
                tick_interval_sec=0.0,
                est_sec=5.0,
            ),
            job_id="var-preflight",
        )
        # 3. Launch failure (missing binary) -> trigger=launch_failed + [fw-receipt] in logs.
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["/nonexistent/fw_hgmp_missing_bin_xyz"],
                tick_interval_sec=0.0,
                est_sec=5.0,
            ),
            job_id="var-launch",
        )
        # 4. Live cancellation -> trigger=cancelled + [fw-receipt] in logs.
        store.submit_job(
            JobSpec.from_profile(
                Profile.CPU,
                ["sh", "-c", "echo running-to-cancel; sleep 30"],
                tick_interval_sec=0.0,
                kill_grace_sec=0.3,
                est_sec=5.0,
            ),
            job_id="var-cancel",
        )

        agent.start()
        try:
            _wait_for(
                lambda: store.get_job("var-cancel").state == JobState.RUNNING,
                timeout=10.0,
                label="var-cancel running",
            )
            store.cancel_job("var-cancel")
            _wait_for(
                lambda: (
                    "var-requeue" in released_ids
                    and {c["job_id"] for c in client.completions}
                    >= {"var-preflight", "var-launch", "var-cancel"}
                ),
                timeout=15.0,
                label="variant jobs completion",
            )
        finally:
            agent.shutdown(grace_sec=1.0)

        # Verify cooperative requeue never emitted [fw-receipt].
        requeue_logs = client.get_logs_text("var-requeue")
        assert "checkpointing" in requeue_logs
        assert RECEIPT_LINE_PREFIX not in requeue_logs

        # Verify preflight_failed, launch_failed, cancelled all emitted [fw-receipt] with exact triggers.
        for jid, exp_state, exp_trigger in (
            ("var-preflight", "failed", "precheck_failed"),
            ("var-launch", "failed", "launch_failed"),
            ("var-cancel", "cancelled", "cancelled"),
        ):
            rec = store.get_job(jid)
            assert str(rec.state) == exp_state
            assert rec.receipt is not None
            assert rec.receipt["extra"]["termination_trigger"] == exp_trigger
            r_lines = [ln for ln in client.get_logs_text(jid).splitlines() if RECEIPT_LINE_PREFIX in ln]
            assert len(r_lines) == 1, f"{jid}: {client.get_logs_text(jid)!r}"
            m = _RECEIPT_RE.match(r_lines[0])
            assert m is not None and m["trigger"] == exp_trigger

        # 5. mem_limit_exceeded path via stubbed executor receipt -> trigger=mem_limit_exceeded + [fw-receipt].
        class _MemLimitExec:
            def launch(self, spec: ExecutionSpec, **_kw: Any) -> Any:
                Path(spec.log_path).write_text("allocating...\n", encoding="utf-8")

                class _H:
                    is_running = False
                    is_paused = False
                    is_demoted = False
                    pid = 99999
                    pgid = 99999
                    paused_sec = 0.0
                    paused_count = 0
                    last_output_at = time.time()
                    last_log_line = "allocating..."
                    plan = placement_mod.PlacementPlan()

                    def wait(self, timeout: float | None = None) -> ExecutionReceipt:
                        return ExecutionReceipt(
                            job_id=spec.job_id,
                            state="mem_limit_exceeded",
                            exit_code=-9,
                            failure_reason="mem_limit_exceeded",
                            duration_s=1.2,
                            peak_pgrp_footprint_mib=2048.0,
                        )

                return _H()

        store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["echo", "mem"], tick_interval_sec=0.0, est_sec=5.0),
            job_id="var-memlimit",
        )
        agent_mem = WorkerAgent(
            client,  # type: ignore[arg-type]
            AgentConfig(
                node_id="var-node-mem",
                state_dir=tmp_path / "var-state-mem",
                legacy_gpu_lock_path=None,
                claim_poll_sec=0.02,
                burden_interval_sec=5.0,
                log_flush_interval_sec=0.05,
                auto_scan_weights=False,
            ),
            probe=_ReceiptFakeProbe(),  # type: ignore[arg-type]
            executor=_MemLimitExec(),  # type: ignore[arg-type]
        )
        agent_mem.start()
        try:
            _wait_for(
                lambda: any(c["job_id"] == "var-memlimit" for c in client.completions),
                timeout=10.0,
                label="var-memlimit completion",
            )
        finally:
            agent_mem.shutdown(grace_sec=1.0)

        mem_rec = store.get_job("var-memlimit")
        assert mem_rec.state == JobState.MEM_LIMIT_EXCEEDED
        assert mem_rec.receipt is not None
        assert mem_rec.receipt["extra"]["termination_trigger"] == "mem_limit_exceeded"
        mem_lines = client.get_logs_text("var-memlimit").splitlines()
        assert mem_lines[0] == "allocating..."
        assert mem_lines[-1].startswith(f"{RECEIPT_LINE_PREFIX} state=mem_limit_exceeded ")
        assert "trigger=mem_limit_exceeded" in mem_lines[-1]

        # 6. Unwritable local_log fallback: flushes trailing child bytes BEFORE shipping [fw-receipt].
        unwritable_job = store.submit_job(
            JobSpec.from_profile(Profile.CPU, ["true"]),
            job_id="var-unwritable",
        )
        # Re-heartbeat var-node-mem as IDLE/online after agent_mem.shutdown() drained it.
        store.heartbeat_node(
            "var-node-mem",
            NodeTelemetry(
                free_uma_gb=32.0,
                vm_pressure="normal",
                thermal_state="nominal",
            ),
        )
        claim = store.claim_next_job("var-node-mem")
        assert claim.job is not None and claim.job.job_id == unwritable_job.job_id
        entry = _ActiveJob(job=claim.job, fencing_token=claim.job.fencing_token)
        ro_log = tmp_path / "readonly.log"
        ro_log.write_bytes(b"trailing-child-line")
        shipper = _LocalLogShipper(
            log_path=ro_log,
            entry=entry,
            node_id="var-node-mem",
            client=client,  # type: ignore[arg-type]
            interval_sec=10.0,
            on_fencing_abort=lambda *_a, **_kw: None,
        )
        real_open = open

        def _deny_append(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if Path(file) == ro_log and "a" in mode:
                raise PermissionError("simulated unwritable local_log")
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr("builtins.open", _deny_append)
        receipt = JobReceipt(
            job_id=claim.job.job_id,
            state="succeeded",
            exit_code=0,
            duration_sec=0.5,
            extra={"termination_trigger": "normal"},
        )
        agent_mem._append_terminal_receipt_marker(
            entry,
            receipt,
            local_log=ro_log,
            log_shipper=shipper,
        )
        monkeypatch.undo()
        ro_text = client.get_logs_text("var-unwritable")
        ro_lines = ro_text.splitlines()
        assert ro_lines[0] == "trailing-child-line"
        assert len(ro_lines) == 2
        assert _RECEIPT_RE.match(ro_lines[1]) is not None
    finally:
        store.close()


def test_read_pid_tick_sample_linux_procfs_parsing_with_spaces_and_parens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc_root = tmp_path / "proc"
    pid_dir = proc_root / "4242"
    pid_dir.mkdir(parents=True)
    # Linux /proc/<pid>/stat: comm contains spaces and ')' characters.
    # Fields after ') ': idx 0=state, 1=ppid, 2=pgrp, ..., 11=utime, 12=stime, ..., 21=rss (pages).
    rest = ["0"] * 25
    rest[0] = "S"
    rest[1] = "1"
    rest[2] = "4242"
    rest[11] = "150"  # utime = 1.5s at SC_CLK_TCK=100
    rest[12] = "50"   # stime = 0.5s at SC_CLK_TCK=100
    rest[21] = "1024" # rss = 1024 pages * 4096 = 4 MiB
    (pid_dir / "stat").write_text(
        f"4242 (my (weird) worker ) {' '.join(rest)}\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(placement_mod.sys, "platform", "linux")
    monkeypatch.setattr(
        placement_mod.os,
        "sysconf",
        lambda name: 100 if name == "SC_CLK_TCK" else 4096,
    )
    sample = read_pid_tick_sample(4242, proc_root=proc_root)
    assert sample is not None
    cpu_sec, rss_mib, fp_mib = sample
    assert cpu_sec == pytest.approx(2.0)
    assert rss_mib == pytest.approx(4.0)
    assert fp_mib is None
    assert read_pid_cpu_rss_sample(4242, proc_root=proc_root) == (pytest.approx(2.0), pytest.approx(4.0))
    assert read_pid_tick_sample(999999, proc_root=proc_root) is None
