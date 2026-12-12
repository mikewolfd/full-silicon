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
    def scan(_, _watch):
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
    monkeypatch.setattr(watch, "_contenders", lambda *_: 0)
    code = 'import sys; open(sys.argv[-1], "w").write(\'{"done":true}\')'
    worker, report = watch.run_watched([sys.executable, "-c", code], *signals)
    assert worker["payload"] == {"done": True}
    assert report["status"] == "ok" and report["scans"] == report["polls"] + 2


def test_stale_during_preflight_scan_prevents_launch(monkeypatch, signals):
    def scan(_, _watch):
        signals[1]["last_sample_ns"] -= 2_000_000_000
        return 0

    monkeypatch.setattr(watch, "_contenders", scan)
    worker, report = watch.run_watched(["never-launch"], *signals)
    assert worker is None and not report["launched"]
    assert report["issue"] == "host_wired_stale"


def test_parent_saves_interrupted_receipt_after_reaping(tmp_path, monkeypatch):
    import json
    from contextlib import contextmanager, nullcontext
    from pathlib import Path

    from fast_shared import bench
    from scripts import qwen4_diagnose as cli

    monkeypatch.syspath_prepend(str(Path(cli.__file__).parent))
    from bench_lib import pressure, qwen4_startup, qwen4_watch, strict

    pid_file = tmp_path / "worker"
    out = tmp_path / "result.json"
    child = tmp_path / "stall.py"
    child.write_text(f"""
import os, time
from pathlib import Path
assert os.environ["QWEN4_WATCH_PARENT"] == str(os.getppid())
print("unrelated text must stay private")
os.write(2, bytes([255]))
print('Q4_PROGRESS {{"phase":"sampled","suppressed":true,"pyc_files":0,"read_bytes":12,"written_bytes":0}}', flush=True)
Path({str(pid_file)!r}).write_text(str(os.getpid()))
time.sleep(30)
""")
    monkeypatch.setattr(sys, "argv", [str(child), "unused", "--probe", "control", "--out", str(out)])
    monkeypatch.setattr(strict, "host_metadata", lambda: {"capacity_bytes": 24 << 30})
    monkeypatch.setattr(pressure, "sample", lambda: dict(used_bytes=0, pageouts=1, swapouts=0))
    wired = dict(samples=2, unavailable=0, peak_bytes=4, limit_bytes=10, last_sample_ns=time.monotonic_ns())
    monkeypatch.setattr(qwen4_startup, "monitor_wired", lambda _: nullcontext(wired))
    monkeypatch.setattr(qwen4_watch, "_contenders", lambda *_: int(pid_file.exists()))

    @contextmanager
    def lock(**kwargs):
        state = {"swap_delta_mib": 0}
        yield state
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)
        assert not out.exists()
        state["finalized"] = True

    monkeypatch.setattr(bench, "locked_swap_window", lock)
    assert cli.main() == 1
    receipt = json.loads(out.read_bytes())
    assert receipt["lock"]["finalized"] and receipt["watch"]["launched"]
    assert receipt["reasons"] == ["live_contention", "interrupted"]
    assert not receipt["deployment_approved"] and "events" not in receipt
    assert receipt["watch"]["partial"] == [dict(phase="sampled", suppressed=True, pyc_files=0,
                                                  read_bytes=12, written_bytes=0, active_bytes=None)]
    assert "private" not in str(receipt)


def test_contention_receipt_excludes_command_and_pid(monkeypatch, signals):
    probe = SimpleNamespace(list_processes=lambda: [SimpleNamespace(pid=os.getpid())])
    scan = SimpleNamespace(contender_count=2, categories=["os_indexing_or_backup"], contenders=["sensitive"])
    monkeypatch.setattr(watch, "create_telemetry_probe", lambda **_: probe)
    monkeypatch.setattr(watch, "scan_quiescence", lambda **_: scan)
    worker, report = watch.run_watched(["never-launch"], *signals)
    assert worker is None and not report["launched"] and report["max_contenders"] == 2
    assert report["categories"] == ["os_indexing_or_backup"] and "sensitive" not in str(report)


def test_interrupted_progress_filters_untrusted_output(capsys):
    watch.emit_progress("before.partial.layers.17", read_bytes=42, written_bytes=12, suppressed=False)
    row = capsys.readouterr().out
    mixed = ("other output\nQ4_PROGRESS {bad}\n" + row.replace("before.partial.layers.17", "/private/other")
             + row.replace("42", "false") + row.replace("12", "-1") + row + row.rstrip())
    assert watch._partial(mixed) == [dict(phase="before.partial.layers.17", read_bytes=42, written_bytes=12,
                                          suppressed=False, pyc_files=None, active_bytes=None)]


def test_timeout_preserves_last_phase_and_remains_ineligible(monkeypatch, signals):
    def scan(*_):
        signals[1]["last_sample_ns"] = time.monotonic_ns()
        return 0

    monkeypatch.setattr(watch, "_contenders", scan)
    code = """
import time
print('Q4_PROGRESS {"phase":"imports","read_bytes":0,"written_bytes":40,"suppressed":false}', flush=True)
time.sleep(30)
"""
    worker, report = watch.run_watched([sys.executable, "-c", code], *signals, timeout_sec=1)
    assert worker["timed_out"] and not worker["payload"]
    assert report["status"] == "refused" and report["issue"] == "worker_timeout"
    assert report["partial"][-1]["written_bytes"] == 40
