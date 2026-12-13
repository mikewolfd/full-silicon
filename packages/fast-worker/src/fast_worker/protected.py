"""Process-local authorization for a single protected GPU claim."""

from __future__ import annotations

import json
import os
import signal
import socket
import threading
import time
from typing import TYPE_CHECKING

from .legacy_lock import GPU_LOCK_HELD_PATH_ENV, verified_gpu_reservation

if TYPE_CHECKING:
    from .agent import _ActiveJob
    from .executor import ExecutionSpec, JobExecutor, RunningProcessHandle


def launch(executor: JobExecutor, spec: ExecutionSpec, entry: _ActiveJob) -> RunningProcessHandle:
    """Give only this child a channel to the agent's latest acknowledged lease."""
    if not spec.legacy_lock_path or entry.abort_event.is_set() or time.monotonic() >= entry.lease_until:
        raise RuntimeError("missing GPU lock or expired protected lease")
    parent, child = socket.socketpair(type=socket.SOCK_DGRAM)
    try:
        with child:
            handle = executor.launch(spec, lease_fd=child.fileno())
    except BaseException:
        parent.close()
        raise

    def watch() -> None:
        # No coordinator I/O or agent state locks here. Renewal can block forever.
        with parent:
            parent.settimeout(0.05)
            while handle.is_running:
                if entry.abort_event.is_set() or time.monotonic() >= entry.lease_until:
                    handle.cancel(reason="protected_lease_lost")
                    return
                try:
                    if parent.recv(1) == b"?":
                        parent.send(json.dumps([
                            entry.job.job_id, entry.job.node_id, entry.fencing_token, entry.lease_until,
                        ]).encode())
                except TimeoutError:
                    continue
                except OSError:
                    handle.cancel(reason="protected_lease_disconnected")
                    return

    try:
        threading.Thread(target=watch, name="fw-protected", daemon=True).start()
    except BaseException:
        parent.close()
        handle.cancel(reason="protected_watchdog_failed")
        handle.wait()
        raise
    return handle


# The bridge is a one-shot process. Keep its inherited socket private, including
# across subprocess launches, and serialize rechecks with the orphan watchdog.
_channel: socket.socket | None = None
_lock = threading.Lock()


def _deadline(channel: socket.socket, identity: tuple[str, str, int]) -> float:
    channel.send(b"?")
    job, node, fence, until = json.loads(channel.recv(4096))
    if (job, node, fence) != identity or not time.monotonic() < until:
        raise RuntimeError("protected lease expired or changed")
    return until


def _monitor(identity: tuple[str, str, int], until: float) -> None:
    # If the agent itself dies, it can no longer tear down this process group.
    while True:
        try:
            time.sleep(min(0.5, max(0.0, (until - time.monotonic()) / 2)))
            with _lock:
                if _channel is None or time.monotonic() >= until:
                    break
                _channel.settimeout(min(1.0, until - time.monotonic()))
                until = _deadline(_channel, identity)
        except (OSError, ValueError, TypeError, RuntimeError):
            break
    os.killpg(os.getpid(), signal.SIGKILL)


def verify_lease(expected_node: str) -> tuple[str, str, int]:
    """Check the current local lease and live GPU reservation before opening data."""
    global _channel
    env = os.environ
    job = env.get("FAST_WORKER_JOB_ID")
    lock_path = env.get(GPU_LOCK_HELD_PATH_ENV)
    if (not expected_node or not job or not lock_path or env.get("FAST_WORKER_NODE_ID") != expected_node
            or env.get("FAST_WORKER_FIRST_ATTEMPT") != "1" or env.get("FAST_WORKER_FENCING_TOKEN") != "1"
            or os.getpgrp() != os.getpid()):
        raise RuntimeError("invalid protected job identity")
    identity = (job, expected_node, 1)
    with _lock:
        channel = _channel
        try:
            if channel is None:
                fd = int(env.pop("FAST_WORKER_LEASE_FD"))
                os.set_inheritable(fd, False)
                channel = socket.socket(fileno=fd)
            channel.settimeout(1.0)
            until = _deadline(channel, identity)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise RuntimeError("protected lease unavailable") from exc
        if verified_gpu_reservation(lock_path) != (job, expected_node) or time.monotonic() >= until:
            raise RuntimeError("unverified protected GPU reservation")
        if _channel is None:
            _channel = channel
            threading.Thread(target=_monitor, args=(identity, until), daemon=True).start()
    return identity
