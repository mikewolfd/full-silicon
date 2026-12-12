"""Live parent checks for the diagnostic worker, including stalls between loader hooks."""

import json
import os
import re
import time

from fast_shared.bench import WorkerInterrupted, run_isolated_json_worker
from fast_worker.quiescence import scan_quiescence
from fast_worker.telemetry import create_telemetry_probe

from . import pressure
from .qwen4_startup import wired_issue


_MARKER = "Q4_PROGRESS "


def emit_progress(phase, *, read_bytes, written_bytes, suppressed, pyc_files=None, active_bytes=None):
    """Use the existing stdout pipe so recording progress adds no file writes."""
    print(_MARKER + json.dumps(dict(phase=phase, read_bytes=read_bytes, written_bytes=written_bytes,
                                    suppressed=suppressed, pyc_files=pyc_files, active_bytes=active_bytes)),
          flush=True)


def _partial(output):
    """Keep only complete numeric progress messages. Never accept partial results as a payload."""
    rows = []
    if not isinstance(output, str):
        return rows
    for line in output.split("\n")[:-1]:
        if not line.startswith(_MARKER) or len(line) > 512:
            continue
        try:
            row = json.loads(line[len(_MARKER):])
        except ValueError:
            continue
        if not isinstance(row, dict) or not isinstance(row.get("phase"), str):
            continue
        if not re.fullmatch(r"imports|start|residency\.\d+|sampled|loaded|synchronized|closed|"
                            r"(?:before\.)?(?:tokenizer|ple|open_shard|head|"
                            r"(?:partial|materialize)\.(?:layers\.\d+|embed_tokens|lm_head|hyper_connection_mixer))",
                            row["phase"]):
            continue
        keys = ("read_bytes", "written_bytes", "pyc_files", "active_bytes")
        if not isinstance(row.get("suppressed"), bool) or any(
            not isinstance(row.get(k), int) or isinstance(row[k], bool) or row[k] < 0
            for k in keys if k in keys[:2] or row.get(k) is not None
        ):
            continue
        rows.append({k: row.get(k) for k in ("phase", "suppressed", *keys)})
    return rows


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
            raise WorkerInterrupted(issue)
        if time.monotonic_ns() - wired.get("last_sample_ns", 0) >= 1_000_000_000:
            raise WorkerInterrupted("host_wired_stale")

    def check(pid=None):
        nonlocal previous
        if pid is not None:
            watch["launched"] = True
            watch["polls"] += 1
        check_wired()
        point = watch["last_pressure"] = pressure.sample()
        if issue := pressure.assess(dict(start=previous, end=point))[1]:
            raise WorkerInterrupted(issue)
        previous = point
        try:
            count = _contenders(probe, watch)
        except Exception as exc:
            raise WorkerInterrupted("contention_unavailable") from exc
        if count is None:
            raise WorkerInterrupted("contention_unavailable")
        watch["scans"] += 1
        watch["max_contenders"] = max(count, watch["max_contenders"])
        if count:
            raise WorkerInterrupted("live_contention")
        check_wired()

    try:
        try:
            probe = create_telemetry_probe(enable_ioreport=False)
        except Exception as exc:
            raise WorkerInterrupted("contention_unavailable") from exc
        check()
        worker = run_isolated_json_worker(
            cmd, timeout_sec=timeout_sec, poll_worker=check, env={"QWEN4_WATCH_PARENT": str(os.getpid())},
        )
        check()
        if worker["timed_out"]:
            watch["issue"] = "worker_timeout"
        elif worker["status"] != "ok":
            watch["issue"] = "worker_failed"
        else:
            watch["status"] = "ok"
    except WorkerInterrupted as exc:
        watch["issue"] = str(exc)
        if watch["launched"] and worker is None:
            watch["partial"] = _partial(exc.output)
    finally:
        if close := getattr(probe, "close", None):
            close()
    if worker and not worker.get("payload"):
        watch["partial"] = _partial(worker.get("stdout"))
    return worker, watch
