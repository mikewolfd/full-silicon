"""Live parent checks for the diagnostic worker, including stalls between loader hooks."""

import os
import time

from fast_shared.bench import run_isolated_json_worker
from fast_worker.quiescence import scan_quiescence
from fast_worker.telemetry import create_telemetry_probe

from . import pressure
from .qwen4_startup import wired_issue


class _Interrupt(Exception):
    """Propagate through process group teardown before recording a refusal."""


def _contenders(probe, watch):
    processes = probe.list_processes()
    if not any(p.pid == os.getpid() for p in processes):
        return None
    # The worker and all its descendants share this job's reservation.
    scan = scan_quiescence(
        processes=processes, managed_pids=(os.getpid(),), active_gpu_jobs=1,
        legacy_lock_held_by_self=True,
    )
    # Keep only the fixed scheduler categories. Commands and PIDs stay local.
    if scan.contender_count:
        watch["categories"] = scan.categories
    return scan.contender_count


def run_watched(cmd, counters, wired, *, timeout_sec=210):
    """Return the child result and a separate receipt even on live interruption."""
    watch = dict(status="refused", launched=False, polls=0, scans=0, max_contenders=0)
    previous = counters["start"]
    worker = probe = None

    def check_wired():
        if issue := wired_issue(wired):
            raise _Interrupt(issue)
        if time.monotonic_ns() - wired.get("last_sample_ns", 0) >= 1_000_000_000:
            raise _Interrupt("host_wired_stale")

    def check(pid=None):
        nonlocal previous
        if pid is not None:
            watch["launched"] = True
            watch["polls"] += 1
        check_wired()
        point = watch["last_pressure"] = pressure.sample()
        if issue := pressure.assess(dict(start=previous, end=point))[1]:
            raise _Interrupt(issue)
        previous = point
        try:
            count = _contenders(probe, watch)
        except Exception as exc:
            raise _Interrupt("contention_unavailable") from exc
        if count is None:
            raise _Interrupt("contention_unavailable")
        watch["scans"] += 1
        watch["max_contenders"] = max(count, watch["max_contenders"])
        if count:
            raise _Interrupt("live_contention")
        check_wired()

    try:
        try:
            probe = create_telemetry_probe(enable_ioreport=False)
        except Exception as exc:
            raise _Interrupt("contention_unavailable") from exc
        check()
        worker = run_isolated_json_worker(
            cmd, timeout_sec=timeout_sec, poll_worker=check, env={"QWEN4_WATCH_PARENT": str(os.getpid())},
        )
        check()
        watch["status"] = "ok"
    except _Interrupt as exc:
        watch["issue"] = str(exc)
    finally:
        if close := getattr(probe, "close", None):
            close()
    return worker, watch
