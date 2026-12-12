"""Interrupt real, stalled workers while the caller still owns the job lock."""

import os
import sys
import time
from types import SimpleNamespace

import pytest

from scripts.bench_lib import qwen4_watch as watch


@pytest.fixture
def signals(monkeypatch):
    start = dict(used_bytes=10, pageouts=5, swapouts=0)
    wired = dict(last_sample_ns=time.monotonic_ns(), samples=1, unavailable=0, peak_bytes=5, limit_bytes=10)
    monkeypatch.setattr(watch.pressure, "sample", lambda: start.copy())
    monkeypatch.setattr(watch, "create_telemetry_probe", lambda **_: SimpleNamespace(list_processes=lambda: []))
    return {"start": start}, wired


def test_missing_scanner_refuses_before_launch(signals):
    worker, report = watch.run_watched(["never-launch"], *signals)
    assert worker is None and not report["launched"]
    assert report["issue"] == "contention_unavailable"


@pytest.mark.parametrize("issue", [
    "host_wired_missing", "host_wired_over_limit", "live_contention", "pressure_invalid",
    "paging_activity", "contention_unavailable", "host_wired_stale",
])
def test_interrupt_reaps_stalled_process_group(tmp_path, monkeypatch, signals, issue):
    counters, wired = signals
    pids, later = tmp_path / "pids", tmp_path / "later"
    code = f"""
from pathlib import Path
import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
Path({str(pids)!r}).write_text(f"{{os.getpid()}} {{child.pid}}")
child.wait()
Path({str(later)!r}).touch()
"""
    def scan(_):
        if pids.exists():
            if issue == "host_wired_missing":
                wired["unavailable"] += 1
            if issue == "host_wired_over_limit":
                wired["peak_bytes"] = 11
            if issue == "live_contention":
                return 1
            if issue == "contention_unavailable":
                return None
            if issue == "pressure_invalid":
                monkeypatch.setattr(watch.pressure, "sample", lambda: None)
            if issue == "paging_activity":
                monkeypatch.setattr(watch.pressure, "sample", lambda: dict(counters["start"], pageouts=6))
        if issue != "host_wired_stale":
            wired["samples"] += 1
            wired["last_sample_ns"] = time.monotonic_ns()
        return 0

    monkeypatch.setattr(watch, "_contenders", scan)
    worker, report = watch.run_watched([sys.executable, "-c", code], *signals, timeout_sec=6)
    assert worker is None and report["issue"] == issue
    assert report["launched"] and report["polls"] and report["status"] == "refused"
    for pid in pids.read_text().split():
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid), 0)
    assert not later.exists()


def test_clean_worker_and_final_scan(monkeypatch, signals):
    monkeypatch.setattr(watch, "_contenders", lambda _: 0)
    code = 'import sys; open(sys.argv[-1], "w").write(\'{"done":true}\')'
    worker, report = watch.run_watched([sys.executable, "-c", code], *signals)
    assert worker["payload"] == {"done": True}
    assert report["status"] == "ok" and report["scans"] == report["polls"] + 2


def test_stale_during_preflight_scan_prevents_launch(monkeypatch, signals):
    def scan(_):
        signals[1]["last_sample_ns"] -= 2_000_000_000
        return 0

    monkeypatch.setattr(watch, "_contenders", scan)
    worker, report = watch.run_watched(["never-launch"], *signals)
    assert worker is None and not report["launched"]
    assert report["issue"] == "host_wired_stale"
