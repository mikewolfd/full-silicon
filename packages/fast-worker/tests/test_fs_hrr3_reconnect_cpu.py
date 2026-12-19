"""CPU-only unit tests for fs-hrr3: coordinator-restart transient reconnect window.

Verifies:
- ``fast-worker run``, ``fast-worker wait``, and ``fast-worker logs -f`` share
  ``_TransientReconnectTracker`` with a bounded wall-clock reconnect budget
  (default 45.0s, overridable via ``FAST_WORKER_RECONNECT_BUDGET_SEC`` or
  ``_RUN_TRANSIENT_RECONNECT_BUDGET_SEC``) and capped exponential backoff
  (``0.25 -> 0.5 -> 1.0 -> 2.0 s``).
- Simulated 6-10s coordinator restarts (``ConnectionRefusedError``,
  ``CoordinatorUnreachableError``, HTTP 502/503, ``ConnectionResetError``,
  ``TimeoutError``) mid-stream in ``run``, ``logs -f``, and ``wait`` reconnect
  cleanly, preserve exact log byte offsets with zero lost and zero duplicate
  bytes, return true job exit codes, emit a single enter/reconnect stderr notice
  (suppressed under ``--quiet`` / ``--json``), and reset outage state on the
  first successful response.
- Permanent outages exceeding the reconnect budget fail closed with
  ``CoordinatorUnreachableError`` / ``FastWorkerError(status_code=503,
  error_code="coordinator_unreachable")`` and non-zero CLI exit code.
- ``SIGINT`` / ``stop_event`` during reconnect backoff aborts immediately without
  hanging.
- Non-transient 4xx errors (404/401/409/400) and one-shot ``fast-worker logs``
  (without ``-f``) fail fast with zero retries.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from typing import Any

import pytest

from fast_worker import cli
from fast_worker.client import CoordinatorUnreachableError
from fast_worker.models import JobRecord, JobSpec, JobState
from fast_worker.protocol import (
    AuthError,
    ConflictError,
    FastWorkerError,
    LogChunk,
    NotFoundError,
    ValidationError,
)


class _FakeClock:
    """Deterministic monotonic clock + instant ``threading.Event.wait`` driver."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now: float = start
        self.wait_timeouts: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def advance(self, sec: float) -> None:
        self.now += max(0.0, float(sec))

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(time, "monotonic", self.monotonic)
        orig_wait = threading.Event.wait

        def _fake_wait(ev: threading.Event, timeout: float | None = None) -> bool:
            if ev.is_set():
                return True
            if timeout is not None:
                dt = max(0.0, float(timeout))
                self.wait_timeouts.append(dt)
                self.now += dt
            return orig_wait(ev, timeout=0.0)

        monkeypatch.setattr(threading.Event, "wait", _fake_wait)


class _MinimalClient:
    """Minimal pure-stdlib CoordinatorClient stub for reconnect tests."""

    def __init__(self) -> None:
        self.jobs: dict[str, JobRecord] = {}
        self.cancelled: list[tuple[str, str | None]] = []
        self.on_read_job_logs: Any | None = None
        self.on_get_job: Any | None = None
        self.on_list_jobs: Any | None = None

    def submit_job(self, spec: JobSpec) -> JobRecord:
        rec = JobRecord(
            job_id="job-hrr3",
            spec=spec,
            state=JobState.RUNNING,
            exit_code=None,
        )
        self.jobs[rec.job_id] = rec
        return rec

    def get_job(self, job_id: str) -> JobRecord:
        if self.on_get_job is not None:
            return self.on_get_job(job_id)
        if job_id not in self.jobs:
            raise NotFoundError(f"job {job_id} not found")
        return self.jobs[job_id]

    def list_jobs(
        self,
        *,
        tag: str | None = None,
        include_terminal: bool = False,
        limit: int = 100,
    ) -> list[JobRecord]:
        del include_terminal
        if self.on_list_jobs is not None:
            return self.on_list_jobs(tag=tag, limit=limit)
        out = list(self.jobs.values())
        if tag is not None:
            out = [j for j in out if tag in j.tags]
        return out[:limit]

    def read_job_logs(
        self,
        job_id: str,
        *,
        offset: int = 0,
        limit: int = 65536,
        wait_ms: int = 0,
    ) -> LogChunk:
        if self.on_read_job_logs is not None:
            return self.on_read_job_logs(job_id, offset=offset, limit=limit, wait_ms=wait_ms)
        return LogChunk(offset=offset, next_offset=offset, data="", eof=True)

    def cancel_job(self, job_id: str, *, reason: str | None = None) -> JobRecord:
        self.cancelled.append((job_id, reason))
        rec = self.jobs.get(job_id)
        if rec is None:
            raise NotFoundError(f"job {job_id} not found")
        rec.state = JobState.CANCELLED
        return rec


def _slice_log_stream(raw_bytes: bytes, offset: int, max_len: int, *, eof: bool) -> LogChunk:
    chunk_bytes = raw_bytes[offset : offset + max_len]
    next_offset = offset + len(chunk_bytes)
    return LogChunk(
        offset=offset,
        next_offset=next_offset,
        data=chunk_bytes.decode("utf-8"),
        eof=eof and next_offset >= len(raw_bytes),
    )


def test_run_survives_8s_coordinator_outage_preserving_exact_log_bytes_and_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock = _FakeClock()
    clock.install(monkeypatch)
    monkeypatch.delenv("FAST_WORKER_RECONNECT_BUDGET_SEC", raising=False)

    part1 = "phase-1: starting job\n"
    part2 = "phase-2: resumed after restart \u2713\n"
    part3 = "phase-3: done\n"
    full_bytes = (part1 + part2 + part3).encode("utf-8")
    cut1 = len(part1.encode("utf-8"))
    cut2 = len((part1 + part2).encode("utf-8"))

    # 6 consecutive transient errors across 0.25+0.5+1.0+2.0+2.0+2.0 = 7.75s (+ per-call latency > 8s)
    # — far past the old 5-attempt / 3.75s cutoff.
    outage_errors: list[Exception] = [
        ConnectionRefusedError("launchd stopping coordinator"),
        CoordinatorUnreachableError("connection refused"),
        FastWorkerError("service unavailable", status_code=503),
        FastWorkerError("bad gateway", status_code=502),
        ConnectionResetError("peer reset during restart"),
        TimeoutError("socket timed out"),
    ]
    seen_offsets: list[int] = []
    outage_idx = 0

    client = _MinimalClient()

    def _read_logs(job_id: str, *, offset: int = 0, limit: int = 65536, wait_ms: int = 0) -> LogChunk:
        nonlocal outage_idx
        del job_id, limit, wait_ms
        seen_offsets.append(offset)
        if offset == 0:
            return _slice_log_stream(full_bytes[:cut1], offset, cut1, eof=False)
        if offset == cut1 and outage_idx < len(outage_errors):
            err = outage_errors[outage_idx]
            outage_idx += 1
            clock.advance(0.1)
            raise err
        if offset == cut1:
            return _slice_log_stream(full_bytes[:cut2], offset, cut2 - cut1, eof=False)
        return _slice_log_stream(full_bytes, offset, len(full_bytes) - offset, eof=True)

    def _get_job(job_id: str) -> JobRecord:
        rec = client.jobs[job_id]
        rec.state = JobState.FAILED
        rec.exit_code = 42
        return rec

    client.on_read_job_logs = _read_logs
    client.on_get_job = _get_job
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

    rc = cli.main(["run", "--profile", "cpu", "--", "python", "train.py"])
    cap = capsys.readouterr()

    assert rc == 42
    assert cap.out == part1 + part2 + part3
    assert outage_idx == len(outage_errors)
    # Every retry requested exact byte offset cut1 without losing or duplicating bytes.
    assert seen_offsets == [0, *([cut1] * (len(outage_errors) + 1)), cut2]
    assert clock.wait_timeouts == [0.25, 0.5, 1.0, 2.0, 2.0, 2.0]
    # Single notice on enter + single notice on reconnect (zero spam across 6 failures).
    assert cap.err.count("coordinator connection interrupted") == 1
    assert cap.err.count("reconnected to coordinator") == 1


def test_run_quiet_and_json_suppress_reconnect_notices(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for extra_flags in (["--quiet"], ["--json"]):
        clock = _FakeClock()
        clock.install(monkeypatch)
        client = _MinimalClient()
        fails = 0

        def _flaky(job_id: str, *, offset: int = 0, limit: int = 65536, wait_ms: int = 0) -> LogChunk:
            nonlocal fails
            del job_id, limit, wait_ms
            if fails < 6:
                fails += 1
                raise ConnectionRefusedError("restarting")
            return LogChunk(offset=offset, next_offset=offset + 3, data="ok\n", eof=True)

        def _done(job_id: str) -> JobRecord:
            rec = client.jobs[job_id]
            rec.state = JobState.SUCCEEDED
            rec.exit_code = 0
            return rec

        client.on_read_job_logs = _flaky
        client.on_get_job = _done
        monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

        rc = cli.main(["run", *extra_flags, "--profile", "cpu", "--", "echo", "ok"])
        cap = capsys.readouterr()
        assert rc == 0
        assert cap.err == ""
        if "--json" in extra_flags:
            payload = json.loads(cap.out)
            assert payload["exit_code"] == 0
            assert payload["job"]["job_id"] == "job-hrr3"
        else:
            assert cap.out == "ok\n"


def test_run_multiple_separate_outages_reset_timer_and_backoff_on_recovery(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock = _FakeClock()
    clock.install(monkeypatch)
    # Budget is 10s; two separate 7.75s outages + a 3.75s final get_job outage sum to >19s
    # and succeed ONLY because each successful response resets the outage timer & backoff.
    monkeypatch.setattr(cli, "_RUN_TRANSIENT_RECONNECT_BUDGET_SEC", 10.0)

    client = _MinimalClient()
    phase = {"outage1": 0, "outage2": 0, "get_job": 0}
    c1 = "alpha\n"
    c2 = "beta\n"
    c3 = "gamma\n"
    raw = (c1 + c2 + c3).encode("utf-8")
    off1 = len(c1.encode("utf-8"))
    off2 = len((c1 + c2).encode("utf-8"))

    def _read_logs(job_id: str, *, offset: int = 0, limit: int = 65536, wait_ms: int = 0) -> LogChunk:
        del job_id, limit, wait_ms
        if offset == 0:
            if phase["outage1"] < 6:
                phase["outage1"] += 1
                raise ConnectionRefusedError("outage 1")
            return _slice_log_stream(raw[:off1], 0, off1, eof=False)
        if offset == off1:
            if phase["outage2"] < 6:
                phase["outage2"] += 1
                raise CoordinatorUnreachableError("outage 2")
            return _slice_log_stream(raw[:off2], off1, off2 - off1, eof=False)
        return _slice_log_stream(raw, offset, len(raw) - offset, eof=True)

    def _get_job(job_id: str) -> JobRecord:
        if phase["get_job"] < 4:
            phase["get_job"] += 1
            raise FastWorkerError("503 during final get_job", status_code=503)
        rec = client.jobs[job_id]
        rec.state = JobState.SUCCEEDED
        rec.exit_code = 0
        return rec

    client.on_read_job_logs = _read_logs
    client.on_get_job = _get_job
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

    rc = cli.main(["run", "--profile", "cpu", "--", "echo", "multi"])
    cap = capsys.readouterr()
    assert rc == 0
    assert cap.out == c1 + c2 + c3
    assert clock.wait_timeouts == [
        0.25, 0.5, 1.0, 2.0, 2.0, 2.0,
        0.25, 0.5, 1.0, 2.0, 2.0, 2.0,
        0.25, 0.5, 1.0, 2.0,
    ]
    assert cap.err.count("coordinator connection interrupted") == 3
    assert cap.err.count("reconnected to coordinator") == 3


def test_logs_follow_survives_extended_outage_preserving_exact_offset_and_bytes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock = _FakeClock()
    clock.install(monkeypatch)
    monkeypatch.delenv("FAST_WORKER_RECONNECT_BUDGET_SEC", raising=False)

    seg1 = "line-001\nline-002\n"
    seg2 = "line-003 after restart \u03b1\u03b2\u03b3\n"
    seg3 = "line-004 eof\n"
    full_bytes = (seg1 + seg2 + seg3).encode("utf-8")
    cut1 = len(seg1.encode("utf-8"))
    cut2 = len((seg1 + seg2).encode("utf-8"))

    errors: list[Exception] = [
        ConnectionRefusedError("coordinator restarting"),
        CoordinatorUnreachableError("socket refused"),
        FastWorkerError("service unavailable", status_code=503),
        FastWorkerError("gateway timeout", status_code=504),
        ConnectionRefusedError("still booting"),
        CoordinatorUnreachableError("almost back"),
        TimeoutError("slow startup"),
    ]
    err_idx = 0
    seen_offsets: list[int] = []
    client = _MinimalClient()

    def _read_logs(job_id: str, *, offset: int = 0, limit: int = 65536, wait_ms: int = 0) -> LogChunk:
        nonlocal err_idx
        del job_id, limit, wait_ms
        seen_offsets.append(offset)
        if offset == 0:
            return _slice_log_stream(full_bytes[:cut1], offset, cut1, eof=False)
        if offset == cut1 and err_idx < len(errors):
            exc = errors[err_idx]
            err_idx += 1
            raise exc
        if offset == cut1:
            return _slice_log_stream(full_bytes[:cut2], offset, cut2 - cut1, eof=False)
        return _slice_log_stream(full_bytes, offset, len(full_bytes) - offset, eof=True)

    client.on_read_job_logs = _read_logs
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

    rc = cli.main(["logs", "-f", "job-log-1"])
    cap = capsys.readouterr()

    assert rc == 0
    assert cap.out == seg1 + seg2 + seg3
    assert seen_offsets == [0, *([cut1] * (len(errors) + 1)), cut2]
    # 0.25 + 0.5 + 1.0 + 2.0 * 4 = 9.75s simulated coordinator restart.
    assert clock.wait_timeouts == [0.25, 0.5, 1.0, 2.0, 2.0, 2.0, 2.0]
    assert cap.err.count("coordinator connection interrupted") == 1
    assert cap.err.count("reconnected to coordinator") == 1

    # Also verify --json with non-zero starting --offset suppresses stderr notices and preserves bytes.
    clock2 = _FakeClock()
    clock2.install(monkeypatch)
    err_idx = 0
    seen_offsets.clear()
    rc_json = cli.main(["--json", "logs", "-f", "--offset", str(cut1), "job-log-1"])
    cap_json = capsys.readouterr()
    assert rc_json == 0
    assert cap_json.err == ""
    payload = json.loads(cap_json.out)
    assert payload["job_id"] == "job-log-1"
    assert payload["offset"] == cut1
    assert payload["next_offset"] == len(full_bytes)
    assert payload["eof"] is True
    assert payload["data"] == seg2 + seg3
    assert seen_offsets == [*([cut1] * (len(errors) + 1)), cut2]


def test_wait_survives_extended_outage_and_respects_timeout_sec(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Mid-wait 9.75s outage recovers cleanly and propagates real job exit code.
    clock = _FakeClock()
    clock.install(monkeypatch)
    monkeypatch.delenv("FAST_WORKER_RECONNECT_BUDGET_SEC", raising=False)

    client = _MinimalClient()
    client.jobs["j-wait"] = JobRecord(
        job_id="j-wait",
        spec=JobSpec(cmd=["python", "eval.py"]),
        state=JobState.RUNNING,
    )
    poll_n = 0

    def _flaky_get_job(job_id: str) -> JobRecord:
        nonlocal poll_n
        poll_n += 1
        rec = client.jobs[job_id]
        if poll_n == 1:
            return rec
        if 2 <= poll_n <= 8:
            if poll_n % 3 == 0:
                raise CoordinatorUnreachableError("restarting")
            if poll_n % 3 == 1:
                raise FastWorkerError("service unavailable", status_code=503)
            raise ConnectionRefusedError("refused")
        rec.state = JobState.FAILED
        rec.exit_code = 17
        return rec

    client.on_get_job = _flaky_get_job
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

    rc = cli.main(["wait", "j-wait", "--poll-interval", "0.1"])
    cap = capsys.readouterr()
    assert rc == 17
    assert poll_n == 9
    # First wait is poll_interval (0.1), followed by 7 reconnect backoffs (no redundant poll_interval sleeps!).
    assert clock.wait_timeouts == [0.1, 0.25, 0.5, 1.0, 2.0, 2.0, 2.0, 2.0]
    assert cap.err.count("coordinator connection interrupted") == 1
    assert cap.err.count("reconnected to coordinator") == 1

    # 2. Initial get_job outage during wait also recovers cleanly.
    clock2 = _FakeClock()
    clock2.install(monkeypatch)
    init_calls = 0

    def _init_outage_get_job(job_id: str) -> JobRecord:
        nonlocal init_calls
        init_calls += 1
        if init_calls <= 6:
            raise ConnectionRefusedError("restarting during wait startup")
        rec = client.jobs[job_id]
        rec.state = JobState.SUCCEEDED
        rec.exit_code = 0
        return rec

    client.on_get_job = _init_outage_get_job
    rc_init = cli.main(["wait", "j-wait", "--poll-interval", "0.1"])
    cap_init = capsys.readouterr()
    assert rc_init == 0
    assert init_calls == 7
    assert clock2.wait_timeouts == [0.25, 0.5, 1.0, 2.0, 2.0, 2.0]
    assert cap_init.err.count("reconnected to coordinator") == 1

    # 3. --timeout-sec caps wait during an outage (never blocks for full 45s budget), including --timeout-sec 0,
    #    and includes unfetched IDs / tag in the timeout notice (never blank "waiting for: ").
    for timeout_arg, expected_max_elapsed in (("3.0", 3.0), ("0", 0.0)):
        clock3 = _FakeClock()
        clock3.install(monkeypatch)
        t0 = clock3.now
        client.on_get_job = lambda _jid: (_ for _ in ()).throw(
            ConnectionRefusedError("down during timeout test")
        )
        rc_to = cli.main(["wait", "j-wait", "--timeout-sec", timeout_arg, "--poll-interval", "0.1"])
        err_to = capsys.readouterr().err
        assert rc_to == 124
        assert (clock3.now - t0) == pytest.approx(expected_max_elapsed)
        assert "waiting for: j-wait" in err_to

    clock_tag_to = _FakeClock()
    clock_tag_to.install(monkeypatch)
    client.on_list_jobs = lambda **_k: (_ for _ in ()).throw(
        ConnectionRefusedError("down during tag timeout test")
    )
    rc_tag_to = cli.main(["wait", "--tag", "wave-to", "--timeout-sec", "1.0", "--poll-interval", "0.1"])
    err_tag_to = capsys.readouterr().err
    assert rc_tag_to == 124
    assert "waiting for: tag=wave-to" in err_tag_to


def test_wait_multi_job_partial_503_exhausts_budget_without_livelock(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """P1 regression: healthy j1 must not reset tracker while sibling j2 persistently returns 503."""
    clock = _FakeClock()
    clock.install(monkeypatch)
    monkeypatch.setenv("FAST_WORKER_RECONNECT_BUDGET_SEC", "6.0")

    client = _MinimalClient()
    client.jobs["j1"] = JobRecord(
        job_id="j1",
        spec=JobSpec(cmd=["sleep", "60"]),
        state=JobState.RUNNING,
    )
    client.jobs["j2"] = JobRecord(
        job_id="j2",
        spec=JobSpec(cmd=["sleep", "60"]),
        state=JobState.RUNNING,
    )
    j2_calls = 0

    def _partial_503_get_job(job_id: str) -> JobRecord:
        nonlocal j2_calls
        if job_id == "j1":
            return client.jobs["j1"]
        j2_calls += 1
        if j2_calls == 1:
            return client.jobs["j2"]
        raise FastWorkerError("backend shard 503", status_code=503)

    client.on_get_job = _partial_503_get_job
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

    rc = cli.main(["wait", "j1", "j2", "--poll-interval", "0.1"])
    err = capsys.readouterr().err

    assert rc == 1
    assert "while waiting" in err
    # 1 initial poll_interval (0.1s) + exact 6.0s reconnect backoffs -> fails closed, no livelock!
    assert clock.wait_timeouts == [0.1, 0.25, 0.5, 1.0, 2.0, 2.0, 0.25]
    assert err.count("coordinator connection interrupted") == 1
    assert err.count("reconnected to coordinator") == 0


def test_permanent_outage_exceeding_budget_fails_closed_with_503(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Verify CLI exit code 1 + error message + reattach/resume hint for run, wait, and logs -f.
    monkeypatch.setenv("FAST_WORKER_RECONNECT_BUDGET_SEC", "6.0")

    for subcmd, expected_hint in (
        (["run", "--profile", "cpu", "--", "echo", "x"], "fast-worker logs -f job-hrr3"),
        (["wait", "j-dead", "--poll-interval", "0.1"], "while waiting"),
        (["logs", "-f", "j-dead"], "fast-worker logs -f --offset 0 j-dead"),
    ):
        clock = _FakeClock()
        clock.install(monkeypatch)
        client = _MinimalClient()
        client.jobs["j-dead"] = JobRecord(
            job_id="j-dead",
            spec=JobSpec(cmd=["true"]),
            state=JobState.RUNNING,
        )
        attempts = 0

        def _always_down(*_a: Any, **_k: Any) -> Any:
            nonlocal attempts
            attempts += 1
            raise CoordinatorUnreachableError("coordinator permanently down")

        client.on_read_job_logs = _always_down
        client.on_get_job = _always_down
        monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

        rc = cli.main(subcmd)
        err = capsys.readouterr().err
        assert rc == 1
        assert expected_hint in err
        assert sum(clock.wait_timeouts) == pytest.approx(6.0)
        assert attempts == 7  # waits: 0.25, 0.5, 1.0, 2.0, 2.0, 0.25 -> 7th fails closed

    # 2. Verify direct handler raises CoordinatorUnreachableError (FastWorkerError 503 / coordinator_unreachable).
    clock_dir = _FakeClock()
    clock_dir.install(monkeypatch)
    client_dir = _MinimalClient()
    client_dir.on_read_job_logs = lambda *_a, **_k: (_ for _ in ()).throw(
        ConnectionRefusedError("gone")
    )
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client_dir)
    parser = cli.build_parser()
    logs_args = parser.parse_args(["logs", "-f", "j-dead"])
    with pytest.raises(CoordinatorUnreachableError) as exc_info:
        cli._cmd_logs(logs_args)  # noqa: SLF001
    exc = exc_info.value
    assert isinstance(exc, FastWorkerError)
    assert exc.status_code == 503
    assert exc.error_code == "coordinator_unreachable"
    _ = capsys.readouterr()

    # 3. Budget=0 fails immediately on attempt 1 with zero sleeps and zero "retrying" notice.
    monkeypatch.setenv("FAST_WORKER_RECONNECT_BUDGET_SEC", "0")
    clock_zero = _FakeClock()
    clock_zero.install(monkeypatch)
    zero_attempts = 0

    def _down_once(*_a: Any, **_k: Any) -> Any:
        nonlocal zero_attempts
        zero_attempts += 1
        raise ConnectionRefusedError("down")

    client_dir.on_read_job_logs = _down_once
    rc_zero = cli.main(["logs", "-f", "j-zero"])
    err_zero = capsys.readouterr().err
    assert rc_zero == 1
    assert zero_attempts == 1
    assert clock_zero.wait_timeouts == []
    assert "retrying for up to" not in err_zero

    # 4. Invalid FAST_WORKER_RECONNECT_BUDGET_SEC fails with exit code 2 (ValidationError).
    for bad_val in ("not-a-number", "-5", "nan", "inf", "true"):
        monkeypatch.setenv("FAST_WORKER_RECONNECT_BUDGET_SEC", bad_val)
        rc_bad = cli.main(["logs", "-f", "j-bad"])
        err_bad = capsys.readouterr().err
        assert rc_bad == 2
        assert "FAST_WORKER_RECONNECT_BUDGET_SEC" in err_bad


def test_reconnect_tracker_large_attempt_count_never_overflows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard against float OverflowError on 2**(attempt-1) when many small backoffs occur."""
    monkeypatch.delenv("FAST_WORKER_RECONNECT_BUDGET_SEC", raising=False)
    fake_now = 0.0

    class _InstantEvent:
        def is_set(self) -> bool:
            return False

        def wait(self, timeout: float | None = None) -> bool:
            nonlocal fake_now
            fake_now += float(timeout or 0.0)
            return False

    tracker = cli._TransientReconnectTracker(  # noqa: SLF001
        stop_event=_InstantEvent(),
        context="job overflow-test",
        emit_notices=False,
        budget_sec=1.5,
        backoff_base_sec=0.001,
        backoff_max_sec=0.001,
        monotonic=lambda: fake_now,
        format_exhausted=lambda exc, attempts, elapsed: f"exhausted {attempts} {elapsed:.2f} {exc}",
    )
    with pytest.raises(CoordinatorUnreachableError):
        for _ in range(2000):
            tracker.on_transient_error(ConnectionRefusedError("still down"))
    assert tracker.consecutive_errors > 1100


def test_sigint_during_reconnect_backoff_aborts_immediately(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("FAST_WORKER_RECONNECT_BUDGET_SEC", raising=False)
    monkeypatch.setattr(cli, "_RUN_TRANSIENT_BACKOFF_BASE_SEC", 10.0)
    monkeypatch.setattr(cli, "_RUN_TRANSIENT_BACKOFF_MAX_SEC", 10.0)
    monkeypatch.setattr(cli, "_RUN_TRANSIENT_RECONNECT_BUDGET_SEC", 45.0)

    def _schedule_sigint() -> threading.Timer:
        timer = threading.Timer(0.05, lambda: os.kill(os.getpid(), signal.SIGINT))
        timer.daemon = True
        timer.start()
        return timer

    # 1. fast-worker run (--detach-on-interrupt) aborts immediately on SIGINT with rc=130.
    client_run = _MinimalClient()
    fired_run = False

    def _run_fail_and_sigint(*_a: Any, **_k: Any) -> LogChunk:
        nonlocal fired_run
        if not fired_run:
            fired_run = True
            _schedule_sigint()
        raise ConnectionRefusedError("restarting")

    client_run.on_read_job_logs = _run_fail_and_sigint
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client_run)

    t0 = time.monotonic()
    rc_run = cli.main(["run", "--detach-on-interrupt", "--profile", "cpu", "--", "sleep", "60"])
    dt_run = time.monotonic() - t0
    _ = capsys.readouterr()
    assert rc_run == 130
    assert dt_run < 1.5
    assert client_run.cancelled == []

    # 2. fast-worker logs -f aborts immediately on SIGINT without hanging.
    client_logs = _MinimalClient()
    fired_logs = False

    def _logs_fail_and_sigint(*_a: Any, **_k: Any) -> LogChunk:
        nonlocal fired_logs
        if not fired_logs:
            fired_logs = True
            _schedule_sigint()
        raise ConnectionRefusedError("restarting")

    client_logs.on_read_job_logs = _logs_fail_and_sigint
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client_logs)

    t1 = time.monotonic()
    rc_logs = cli.main(["logs", "-f", "job-sig"])
    dt_logs = time.monotonic() - t1
    _ = capsys.readouterr()
    assert rc_logs == 0
    assert dt_logs < 1.5

    # 3. fast-worker wait aborts immediately on SIGINT with rc=130.
    client_wait = _MinimalClient()
    fired_wait = False

    def _wait_fail_and_sigint(_jid: str) -> JobRecord:
        nonlocal fired_wait
        if not fired_wait:
            fired_wait = True
            _schedule_sigint()
        raise ConnectionRefusedError("restarting")

    client_wait.on_get_job = _wait_fail_and_sigint
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client_wait)

    t2 = time.monotonic()
    rc_wait = cli.main(["wait", "job-sig", "--poll-interval", "0.01"])
    dt_wait = time.monotonic() - t2
    _ = capsys.readouterr()
    assert rc_wait == 130
    assert dt_wait < 1.5

    # 4. SIGTERM during reconnect backoff aborts immediately with exit code 143 in both run and wait.
    def _schedule_sigterm() -> threading.Timer:
        timer = threading.Timer(0.05, lambda: os.kill(os.getpid(), signal.SIGTERM))
        timer.daemon = True
        timer.start()
        return timer

    client_term_run = _MinimalClient()
    fired_term_run = False

    def _run_fail_and_sigterm(*_a: Any, **_k: Any) -> LogChunk:
        nonlocal fired_term_run
        if not fired_term_run:
            fired_term_run = True
            _schedule_sigterm()
        raise ConnectionRefusedError("restarting")

    client_term_run.on_read_job_logs = _run_fail_and_sigterm
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client_term_run)

    t3 = time.monotonic()
    rc_term_run = cli.main(["run", "--detach-on-interrupt", "--profile", "cpu", "--", "sleep", "60"])
    dt_term_run = time.monotonic() - t3
    _ = capsys.readouterr()
    assert rc_term_run == 143
    assert dt_term_run < 1.5

    client_term_wait = _MinimalClient()
    fired_term_wait = False

    def _wait_fail_and_sigterm(_jid: str) -> JobRecord:
        nonlocal fired_term_wait
        if not fired_term_wait:
            fired_term_wait = True
            _schedule_sigterm()
        raise ConnectionRefusedError("restarting")

    client_term_wait.on_get_job = _wait_fail_and_sigterm
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client_term_wait)

    t4 = time.monotonic()
    rc_term_wait = cli.main(["wait", "job-term", "--poll-interval", "0.01"])
    dt_term_wait = time.monotonic() - t4
    _ = capsys.readouterr()
    assert rc_term_wait == 143
    assert dt_term_wait < 1.5


def test_non_transient_4xx_and_oneshot_logs_fail_fast_without_retry(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Non-transient 4xx errors fail on attempt 1 with zero backoff sleeps across run, wait, logs -f.
    for exc_factory, expected_rc in (
        (lambda: NotFoundError("job not found"), 1),
        (lambda: AuthError("unauthorized"), 1),
        (lambda: ConflictError("conflict"), 1),
        (lambda: ValidationError("invalid request"), 2),
    ):
        for subcmd in (
            ["run", "--profile", "cpu", "--", "echo", "x"],
            ["wait", "job-4xx"],
            ["logs", "-f", "job-4xx"],
        ):
            clock = _FakeClock()
            clock.install(monkeypatch)
            client = _MinimalClient()
            calls = 0

            def _raise_4xx(*_a: Any, _f: Any = exc_factory, **_k: Any) -> Any:
                nonlocal calls
                calls += 1
                raise _f()

            client.on_read_job_logs = _raise_4xx
            client.on_get_job = _raise_4xx
            monkeypatch.setattr(cli, "_connect_client", lambda *_a, _c=client, **_k: _c)

            rc = cli.main(subcmd)
            _ = capsys.readouterr()
            assert rc == expected_rc
            assert calls == 1
            assert clock.wait_timeouts == []

    # 2. One-shot `fast-worker logs` (WITHOUT -f) fails fast on unreachable / 5xx with zero retries.
    for transient_factory in (
        lambda: ConnectionRefusedError("coordinator down"),
        lambda: CoordinatorUnreachableError("cannot reach coordinator"),
        lambda: FastWorkerError("service unavailable", status_code=503),
    ):
        clock = _FakeClock()
        clock.install(monkeypatch)
        client = _MinimalClient()
        calls = 0

        def _raise_transient(*_a: Any, _f: Any = transient_factory, **_k: Any) -> LogChunk:
            nonlocal calls
            calls += 1
            raise _f()

        client.on_read_job_logs = _raise_transient
        monkeypatch.setattr(cli, "_connect_client", lambda *_a, _c=client, **_k: _c)

        rc = cli.main(["logs", "job-oneshot"])
        _ = capsys.readouterr()
        assert rc == 1
        assert calls == 1
        assert clock.wait_timeouts == []


def test_reconnect_stderr_notice_redacts_url_credentials(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock = _FakeClock()
    clock.install(monkeypatch)
    monkeypatch.setenv("FAST_WORKER_RECONNECT_BUDGET_SEC", "1.0")

    dirty_url = "http://user:supersecret@127.0.0.1:7842/?token=tok999#frag"
    client = _MinimalClient()
    client.on_read_job_logs = lambda *_a, **_k: (_ for _ in ()).throw(
        CoordinatorUnreachableError(f"Cannot reach coordinator at {dirty_url}: refused")
    )
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client)

    rc = cli.main(["--url", dirty_url, "logs", "-f", "job-secret"])
    cap = capsys.readouterr()
    assert rc == 1
    combined = cap.out + cap.err
    for secret in ("user:supersecret", "supersecret", "tok999", "frag"):
        assert secret not in combined, f"leaked {secret!r} in {combined!r}"

    # Direct programmatic caller (_cmd_logs / _raise_exhausted) also receives a sanitized exception message.
    clock_direct = _FakeClock()
    clock_direct.install(monkeypatch)
    parser = cli.build_parser()
    logs_args = parser.parse_args(["--url", dirty_url, "logs", "-f", "job-secret"])
    with pytest.raises(CoordinatorUnreachableError) as exc_info:
        cli._cmd_logs(logs_args)  # noqa: SLF001
    _ = capsys.readouterr()
    exc_text = str(exc_info.value)
    for secret in ("user:supersecret", "supersecret", "tok999", "frag"):
        assert secret not in exc_text, f"leaked {secret!r} in raised exception {exc_text!r}"


def test_run_no_logs_and_wait_by_tag_survive_coordinator_outage(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("FAST_WORKER_RECONNECT_BUDGET_SEC", raising=False)

    # 1. `fast-worker run --no-logs` survives a 7.75s outage and propagates true exit code.
    clock1 = _FakeClock()
    clock1.install(monkeypatch)
    client1 = _MinimalClient()
    polls = 0

    def _no_logs_get_job(job_id: str) -> JobRecord:
        nonlocal polls
        polls += 1
        rec = client1.jobs[job_id]
        if polls <= 6:
            raise ConnectionRefusedError("restarting")
        rec.state = JobState.SUCCEEDED
        rec.exit_code = 0
        return rec

    client1.on_get_job = _no_logs_get_job
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client1)

    rc1 = cli.main(["run", "--no-logs", "--profile", "cpu", "--", "true"])
    cap1 = capsys.readouterr()
    assert rc1 == 0
    assert polls == 7
    assert clock1.wait_timeouts == [0.25, 0.5, 1.0, 2.0, 2.0, 2.0]
    assert cap1.err.count("coordinator connection interrupted") == 1
    assert cap1.err.count("reconnected to coordinator") == 1

    # 2. `fast-worker wait --tag` survives an outage during initial list_jobs and polling.
    clock2 = _FakeClock()
    clock2.install(monkeypatch)
    client2 = _MinimalClient()
    client2.jobs["j-tag-1"] = JobRecord(
        job_id="j-tag-1",
        spec=JobSpec(cmd=["true"], tags=("wave-1",)),
        state=JobState.RUNNING,
    )
    list_calls = 0
    get_calls = 0

    def _flaky_list(*, tag: str | None = None, limit: int = 100) -> list[JobRecord]:
        nonlocal list_calls
        del tag, limit
        list_calls += 1
        if list_calls <= 5:
            raise CoordinatorUnreachableError("list_jobs restarting")
        return [client2.jobs["j-tag-1"]]

    def _flaky_get(job_id: str) -> JobRecord:
        nonlocal get_calls
        get_calls += 1
        if get_calls <= 5:
            raise FastWorkerError("503 during poll", status_code=503)
        rec = client2.jobs[job_id]
        rec.state = JobState.SUCCEEDED
        rec.exit_code = 0
        return rec

    client2.on_list_jobs = _flaky_list
    client2.on_get_job = _flaky_get
    monkeypatch.setattr(cli, "_connect_client", lambda *_a, **_k: client2)

    rc2 = cli.main(["wait", "--tag", "wave-1", "--poll-interval", "0.1"])
    cap2 = capsys.readouterr()
    assert rc2 == 0
    assert list_calls == 6
    assert get_calls == 6
    assert cap2.err.count("coordinator connection interrupted") == 2
    assert cap2.err.count("reconnected to coordinator") == 2
