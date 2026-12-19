"""Agent-owned local GPU reuse. Each claim still has its own fence and receipt.

The process stays inside JobExecutor for its entire lifetime. The agent holds
the exclusive GPU lock even during the short idle interval. No listening port,
shared mailbox, or detached process is involved.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import os
import re
import select
import socket
import threading
import time

from . import legacy_lock
from .executor import ExecutionReceipt, read_pgid_footprint_mib


def idle_marker(state, node):
    """An empty hint in private local state. Removing it requests idle eviction only."""
    return state / ("resident-idle-" + hashlib.sha256(node.encode()).hexdigest()[:16])


def eligible(job, node):
    """Only the opt-in local, pinned, single-attempt durable runner."""
    cmd = job.cmd
    return (
        len(cmd) == 10 and os.path.isabs(cmd[0])
        and cmd[1:3] == ["-m", "fast_shared.worker_bridge"]
        and cmd[3] in ("--run-batch-group", "--run-batch-chunk")
        and cmd[4] == "--input" and cmd[6] == "--output"
        and all(os.path.isabs(cmd[i]) for i in (5, 7))
        and cmd[8] == "--verify-batch-model"
        and bool(re.fullmatch(r"--resident-key=[0-9a-f]{64}", cmd[9]))
        and job.sync_mode == "none" and not job.spec.bundle_id
        and job.spec.require.get("node_id") == node and job.node_id == node
        and job.workload_class == "gpu_decode" and job.quiesce == "none"
        and job.attempts == 1 and not job.preempted_by and job.fencing_token > 0
        and not job.preemptible and not job.pausable and not job.demotable
        and not job.spec.retries and not job.spec.retry_on_lease_loss
        and job.stall_timeout_sec is None
        and not job.env and not job.artifacts and not job.preflight_cmd
    )


class ResidentPool:
    """One resident process per opted-in local agent. Never replace a live lease."""

    def __init__(self, executor, idle_sec, queue_root=legacy_lock.DEFAULT_LEGACY_QUEUE_ROOT,
                 *, marker=None):
        self.marker = marker
        self.queue_root = queue_root
        self.executor = executor
        self.idle_sec = idle_sec
        self.lock = threading.RLock()
        self.process = self.channel = self.timer = self.current = self.key = None
        self.memory = 0.0
        self.footprint_gb: float | None = None
        self.closed = False
        self.reuse_until = 0.0

    @staticmethod
    def make_key(cmd, cwd, placement, legacy_lock_path, owner, mem_gb, mem_limit_gb):
        return (cmd[0], cmd[-1], cwd, placement, legacy_lock_path, owner, mem_gb, mem_limit_gb)

    def snapshot(self):
        with self.lock:
            if self.process is None:
                return None, 0.0
            return self.process.pid, self.memory if self.current is None else 0.0

    def snapshot_footprint_gb(self):
        """Return measured idle resident footprint capped by declared ``self.memory``, or ``None``."""
        with self.lock:
            if self.process is None or self.current is not None or not self.process.is_running:
                return None
            fp_mib = read_pgid_footprint_mib(self.process.pgid)
            if fp_mib > 0.0:
                capped = round(min(float(self.memory), float(fp_mib) / 1024.0), 4)
                self.footprint_gb = capped
                return capped
            if self.footprint_gb is not None:
                return round(min(float(self.memory), float(self.footprint_gb)), 4)
            return None

    def check_or_retire_for_key(self, key):
        """Return reusable resident credit (GiB) if idle and matching ``key``; else retire and return 0."""
        with self.lock:
            if self.process is None or self.current is not None:
                return 0.0
            if (not self.closed and self.key == key and self.process.is_running
                    and time.monotonic() < self.reuse_until and not self._waiting()):
                fp_mib = read_pgid_footprint_mib(self.process.pgid)
                if fp_mib > 0.0:
                    self.footprint_gb = min(float(self.memory), float(fp_mib) / 1024.0)
                    return self.footprint_gb
                if self.footprint_gb is not None:
                    return min(float(self.memory), float(self.footprint_gb))
                return float(self.memory)
            self._stop()
            return 0.0

    def _remove_marker(self):
        if self.marker:
            try:
                self.marker.unlink(missing_ok=True)
            except OSError:
                pass

    def yield_if_requested(self):
        with self.lock:
            if self.timer and self._waiting():
                self._stop()

    def _stop(self):
        self._remove_marker()
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if self.process is not None:
            self.channel.close()
            self.process.cancel("resident_retired")
            self.process.wait()
            self.process = self.channel = self.key = None
        self.footprint_gb = None

    def retire(self, *, close=False, force=False, timer=None):
        with self.lock:
            if timer is not None and timer is not self.timer:
                return
            self.closed |= close
            if self.current is None:
                self._stop()
            elif force:
                self.current.cancel("resident_pressure")

    def _waiting(self):
        return ((self.marker and not self.marker.exists())
                or legacy_lock.has_legacy_queue_tickets(self.lock_path, queue_root=self.queue_root))

    def launch(self, spec, entry):
        start = time.monotonic()
        key = self.make_key(
            spec.cmd, spec.cwd, spec.placement, spec.legacy_lock_path,
            entry.job.owner, entry.job.mem_gb, spec.mem_limit_gb,
        )
        with self.lock:
            if self.closed or self.current is not None:
                raise RuntimeError("resident unavailable")
            if self.timer:
                self.timer.cancel()
                self.timer = None
            if self.process and (self.key != key or not self.process.is_running
                                 or time.monotonic() >= self.reuse_until or self._waiting()):
                self._stop()
            self._remove_marker()
            self.lock_path = spec.legacy_lock_path
            reused = self.process is not None
            if not reused:
                parent, child = socket.socketpair()
                try:
                    # The executor monitors the physical lifetime. Per-claim
                    # timeouts and fencing are enforced independently below.
                    # A physical stream outlives the first job. Never upload
                    # later model output under that first job's log path.
                    lifetime_env = {
                        k: v
                        for k, v in spec.env.items()
                        if k not in ("FAST_WORKER_TIMEOUT_SEC", "FAST_WORKER_PAUSABLE", "FAST_WORKER_DEMOTABLE")
                    }
                    lifetime = replace(spec, env=lifetime_env, log_path=os.devnull, timeout_sec=None, kill_grace_sec=0.2,
                                       on_output_liveness=None, on_before_log_flush=None,
                                       stall_timeout_sec=None, tick_interval_sec=0.0)
                    self.process = self.executor.launch(lifetime, control_fd=child.fileno())
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.channel, self.key = parent, key
                self.footprint_gb = None
                self.channel.settimeout(0.5)
            self.current = ResidentRun(self, entry, spec, start, reused)
            self.memory = entry.job.mem_gb
            return self.current

    def reload(self, run):
        """Replace stale mappings before the runner has opened this job's input."""
        with self.lock:
            if self.current is not run or run.reason or run.entry.abort_event.is_set():
                raise RuntimeError("aborted")
            self._stop()
            self.current = None
            fresh = self.launch(run.spec, run.entry)
            run.process, run.pid, run.pgid = fresh.process, fresh.pid, fresh.pgid
            run.plan, run.reused = fresh.plan, False
            self.current = run

    def finish(self, run, success, *, footprint_mib=None):
        with self.lock:
            if self.current is not run:
                return
            self.current = None
            if (not success or self.closed or not self.process.is_running
                    or run.entry.abort_event.is_set() or run.reason):
                self._stop()
                return
            if footprint_mib is not None and footprint_mib > 0.0:
                self.footprint_gb = min(float(self.memory), float(footprint_mib) / 1024.0)
            try:
                self.process.unbind_resident_lease()
                if self.marker:
                    self.marker.touch(mode=0o600, exist_ok=False)
                if self._waiting():
                    self._stop()
                    return
                timer = threading.Timer(self.idle_sec, lambda: self.retire(timer=timer))
                timer.daemon = True
                self.timer = timer
                timer.start()
            except Exception:
                self._stop()


class ResidentRun:
    """A single non-pausable job using the protected process."""

    is_paused = False
    is_demoted = False

    def __init__(self, pool, entry, spec, start, reused):
        self.pool, self.entry, self.spec = pool, entry, spec
        self.start, self.reused = start, reused
        self.process = pool.process
        self.pid, self.pgid, self.plan = self.process.pid, self.process.pgid, self.process.plan
        self.job_id = spec.job_id
        self.is_running = True
        self.reason = None
        self.metrics = {}
        self.peak = 0.0
        self._timeout_sec = float(spec.timeout_sec) if spec.timeout_sec is not None else None
        self._timeout = self.start + self._timeout_sec if self._timeout_sec is not None else float("inf")

    @property
    def timeout_sec(self):
        with self.pool.lock:
            return self._timeout_sec

    def extend_timeout(self, new_timeout_sec):
        if (
            isinstance(new_timeout_sec, bool)
            or not isinstance(new_timeout_sec, (int, float))
            or not math.isfinite(float(new_timeout_sec))
            or float(new_timeout_sec) <= 0.0
        ):
            raise ValueError(f"new_timeout_sec must be finite > 0, got {new_timeout_sec!r}")
        target = float(new_timeout_sec)
        with self.pool.lock:
            if not self.is_running or self._timeout_sec is None:
                return False
            if target <= self._timeout_sec:
                return False
            self._timeout_sec = target
            self._timeout = self.start + target
            return True

    def cancel(self, reason="cancelled"):
        with self.pool.lock:
            if self.pool.current is self:
                self.reason = reason
                self.process.cancel(reason)

    def _exchange(self):
        env = self.spec.env
        self.process.bind_resident_lease(env)
        claim_env = {
            k: env[k] for k in ("FAST_WORKER_JOB_ID", "FAST_WORKER_NODE_ID",
                                "FAST_WORKER_FENCING_TOKEN", "FAST_WORKER_FIRST_ATTEMPT")
        }
        if self.spec.timeout_sec is not None:
            t_val = env.get("FAST_WORKER_TIMEOUT_SEC")
            if not t_val:
                tv = float(self.spec.timeout_sec)
                t_val = str(int(tv)) if tv.is_integer() else str(tv)
            claim_env["FAST_WORKER_TIMEOUT_SEC"] = t_val
        request = {"args": self.spec.cmd[3:], "idle_sec": self.pool.idle_sec, "env": claim_env}
        channel = self.pool.channel
        deadline = 0
        buf = bytearray()
        while True:
            now = time.monotonic()
            with self.pool.lock:
                timeout = self._timeout
            if self.reason or self.entry.abort_event.is_set():
                raise RuntimeError("aborted")
            if now >= timeout:
                raise TimeoutError("resident_timeout")
            if now >= self.entry.lease_until or (deadline and now >= deadline):
                raise TimeoutError("resident_lease_expired")
            if min(self.entry.lease_until, timeout) > deadline:
                deadline = min(self.entry.lease_until, timeout)
                channel.sendall(json.dumps({**request, "until": deadline}).encode() + b"\n")
                request = {}
            readable, _, _ = select.select([channel], [], [], 0.1)
            footprint = read_pgid_footprint_mib(self.pgid)
            self.peak = max(self.peak, footprint)
            if not readable:
                continue
            block = channel.recv(4096)
            if not block or len(buf) + len(block) > 4096:
                raise RuntimeError("resident_disconnected")
            buf.extend(block)
            if not buf.endswith(b"\n"):
                continue
            reply = json.loads(buf)
            if (self.reused and reply.get("reload") and reply["job_id"] == self.job_id
                    and reply["fence"] == self.entry.fencing_token and time.monotonic() < deadline):
                self.pool.reload(self)
                return self._exchange()
            if (reply["job_id"] != self.job_id or reply["fence"] != self.entry.fencing_token
                    or reply["reused"] is not self.reused or self.entry.abort_event.is_set()
                    or time.monotonic() >= deadline or self.reason):
                raise RuntimeError("resident_proof_mismatch")
            # Retire before the independent child watchdog. A delayed timer
            # must never extend the window for handing off another claim.
            self.pool.reuse_until = min(float(reply["idle_until"]) - 0.5,
                                        time.monotonic() + self.pool.idle_sec)
            self.metrics = {"pid": self.pid, "reused": self.reused,
                            "load_sec": reply["load_sec"], "generation_sec": reply["generation_sec"]}
            return footprint

    def wait(self):
        success = False
        end = 0.0
        try:
            end = self._exchange()
            success = True
        except Exception as exc:
            self.reason = self.reason or (str(exc) if isinstance(exc, TimeoutError) else "resident_failed")
        finally:
            self.is_running = False
            self.pool.finish(
                self,
                success and 0 < end <= self.entry.job.mem_gb * 1024,
                footprint_mib=end if end > 0 else None,
            )
        before_flush = getattr(self.spec, "on_before_log_flush", None)
        if callable(before_flush):
            try:
                before_flush()
            except Exception:
                pass
        # Give each job its own bounded status line without model output.
        try:
            with open(self.spec.log_path, "x", encoding="utf-8") as log:
                print("resident", self.reason or "succeeded", "reused" if self.reused else "cold", file=log)
        except OSError:
            pass
        duration = time.monotonic() - self.start
        finished = time.time()
        return ExecutionReceipt(
            job_id=self.job_id, state="succeeded" if success else (
                "cancelled" if self.entry.cancel_requested else "failed"),
            failure_reason=self.reason, exit_code=0 if success else 1,
            started_at=finished-duration, finished_at=finished, duration_s=duration,
            peak_pgrp_footprint_mib=self.peak, end_pgrp_footprint_mib=end,
            legacy_lock_path=self.spec.legacy_lock_path,
        )
