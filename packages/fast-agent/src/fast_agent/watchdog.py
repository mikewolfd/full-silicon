"""Dual-signal mid-turn stall watchdog (log progress + external hardware liveness).

Prevents burning full `timeout_s` windows on wedged agents while suppressing false
positives on legitimately long GPU/ANE jobs whose `fast-worker` task is still active.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import stat
import subprocess
import threading
import time
from typing import Any, Callable

from .hw import resolve_fast_worker_bin, run_capture_in_group

__all__ = [
    "StallAction",
    "StallWatchdog",
    "WatchdogConfig",
    "default_fast_worker_liveness_probe",
]


@dataclass(frozen=True)
class WatchdogConfig:
    """Configuration for mid-turn stall detection and nudge/abort escalation."""

    enabled: bool = False
    soft_stall_s: float = 180.0
    poll_s: float = 5.0
    max_nudges: int = 1
    check_fast_worker: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "soft_stall_s": self.soft_stall_s,
            "poll_s": self.poll_s,
            "max_nudges": self.max_nudges,
            "check_fast_worker": self.check_fast_worker,
        }


class StallAction:
    NONE = "NONE"
    NUDGE = "NUDGE"
    ABORT = "ABORT"


@dataclass
class _TrackedTurn:
    key: str
    log_file: Path
    owner: str
    last_size: int
    last_progress_mono: float
    activity_dir: Path | None = None
    last_activity: tuple[int, int, int] = (0, 0, 0)
    node_id: str = ""
    nudges: int = 0
    action: str = StallAction.NONE
    reason: str = ""


def _safe_file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _dir_activity_fingerprint(root: Path | None, *, max_entries: int = 512) -> tuple[int, int, int]:
    """Cheap `(file_count, total_bytes, max_mtime_ns)` fingerprint under `root` to detect quiet file writes."""
    if root is None or not root.is_dir():
        return (0, 0, 0)
    count = 0
    total = 0
    max_mtime = 0
    stack = [root]
    while stack and count < max_entries:
        cur = stack.pop()
        try:
            entries = list(cur.iterdir())
        except OSError:
            continue
        for entry in entries:
            if count >= max_entries:
                break
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(st.st_mode):
                if entry.name != "__pycache__":
                    stack.append(entry)
            else:
                count += 1
                total += st.st_size
                if st.st_mtime_ns > max_mtime:
                    max_mtime = st.st_mtime_ns
    return (count, total, max_mtime)


def _finite_number(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _extract_job_idle_s(job: dict[str, Any], server_time: float | None) -> float | None:
    explicit = _finite_number(job.get("idle_s"))
    if explicit is not None:
        return explicit
    state = str(job.get("state") or "").lower()
    phase = str(job.get("phase") or "").lower()
    if (
        state != "running"
        or job.get("paused") is True
        or job.get("paused_since") is not None
        or phase in {"paused", "quiescing"}
    ):
        return None
    if server_time is None:
        return None
    ref_ts = _finite_number(job.get("last_output_at"))
    if ref_ts is None:
        ref_ts = _finite_number(job.get("started_at"))
    if ref_ts is None:
        return None
    paused_sec = _finite_number(job.get("paused_sec"))
    discount = max(0.0, paused_sec) if paused_sec is not None else 0.0
    return max(0.0, (server_time - ref_ts) - discount)


def _fetch_fast_worker_status_snapshot(
    *,
    repo_dir: Path | None = None,
    fw_bin: str | Path | None = None,
) -> dict[str, Any] | None:
    resolved = Path(fw_bin) if fw_bin is not None else resolve_fast_worker_bin(repo_dir or Path.cwd())
    if resolved is None:
        return None
    try:
        proc = run_capture_in_group(
            [str(resolved), "status", "--json", "--limit", "10000"],
            cwd=repo_dir,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("running") is not True:
        return None
    if not isinstance(data.get("jobs"), list):
        return None
    return data


def _job_matches_active_liveness(
    data: dict[str, Any] | None,
    owner: str,
    *,
    node_id: str = "",
    soft_stall_s: float = 180.0,
) -> bool:
    if not isinstance(data, dict) or (not owner and not node_id):
        return False
    jobs = data.get("jobs")
    if not isinstance(jobs, list):
        return False
    server_time = _finite_number(data.get("server_time"))
    for job in jobs:
        if not isinstance(job, dict):
            continue
        spec = job.get("spec") if isinstance(job.get("spec"), dict) else {}
        job_owner = str(spec.get("owner") or job.get("owner") or "")
        job_label = str(spec.get("label") or job.get("label") or "")
        owner_match = bool(owner and job_owner == owner)
        label_match = bool(
            not job_owner
            and node_id
            and (job_label == node_id or job_label.startswith(f"{node_id}-") or job_label.startswith(f"{node_id}_"))
        )
        if not (owner_match or label_match):
            continue
        state = str(job.get("state") or "").lower()
        if state in {"pending", "queued", "running"}:
            idle_s = _extract_job_idle_s(job, server_time)
            if idle_s is None or idle_s < soft_stall_s:
                return True
    return False


def default_fast_worker_liveness_probe(
    owner: str,
    *,
    node_id: str = "",
    repo_dir: Path | None = None,
    soft_stall_s: float = 180.0,
    fw_bin: str | Path | None = None,
) -> bool:
    """Return True if `fast-worker` reports an active non-stalled job for `owner` (or unowned `node_id` label)."""
    if not owner and not node_id:
        return False
    data = _fetch_fast_worker_status_snapshot(repo_dir=repo_dir, fw_bin=fw_bin)
    return _job_matches_active_liveness(data, owner, node_id=node_id, soft_stall_s=soft_stall_s)


_ORIG_DEFAULT_FW_PROBE = default_fast_worker_liveness_probe


class StallWatchdog:
    """Monitors in-flight turns and escalates quiet turns: NUDGE (mid-turn resume) -> ABORT."""

    def __init__(
        self,
        config: WatchdogConfig,
        *,
        repo_dir: Path | None = None,
        liveness_probe: Callable[[str], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_event: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self._repo_dir = repo_dir
        self._liveness_probe = liveness_probe
        self._clock = clock
        self._on_event = on_event
        self._lock = threading.Lock()
        self._turns: dict[str, _TrackedTurn] = {}
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.config.enabled or self._thread is not None:
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, name="fa-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def register(
        self,
        key: str,
        *,
        log_file: Path,
        owner: str = "",
        nudges: int = 0,
        activity_dir: Path | None = None,
        node_id: str = "",
    ) -> None:
        size = _safe_file_size(log_file)
        act = _dir_activity_fingerprint(activity_dir)
        with self._lock:
            self._turns[key] = _TrackedTurn(
                key=key,
                log_file=log_file,
                owner=owner,
                last_size=size,
                last_progress_mono=self._clock(),
                activity_dir=activity_dir,
                last_activity=act,
                node_id=node_id,
                nudges=nudges,
            )

    def unregister(self, key: str) -> None:
        with self._lock:
            self._turns.pop(key, None)

    def action_for(self, key: str) -> tuple[str, str]:
        with self._lock:
            t = self._turns.get(key)
            return (t.action, t.reason) if t is not None else (StallAction.NONE, "")

    def nudge_count(self, key: str) -> int:
        with self._lock:
            t = self._turns.get(key)
            return t.nudges if t is not None else 0

    def _hw_alive(
        self,
        owner: str,
        node_id: str = "",
        *,
        snapshot_cache: list[dict[str, Any] | None] | None = None,
    ) -> bool:
        if not self.config.check_fast_worker:
            return False
        if self._liveness_probe is not None:
            return bool(owner and self._liveness_probe(owner))
        if not owner and not node_id:
            return False
        if snapshot_cache is not None and default_fast_worker_liveness_probe is _ORIG_DEFAULT_FW_PROBE:
            if not snapshot_cache:
                snapshot_cache.append(_fetch_fast_worker_status_snapshot(repo_dir=self._repo_dir))
            return _job_matches_active_liveness(
                snapshot_cache[0],
                owner,
                node_id=node_id,
                soft_stall_s=self.config.soft_stall_s,
            )
        return default_fast_worker_liveness_probe(
            owner,
            node_id=node_id,
            repo_dir=self._repo_dir,
            soft_stall_s=self.config.soft_stall_s,
        )

    def poll_once(self) -> list[tuple[str, str, str]]:
        """Inspect all tracked turns once; returns list of `(key, action, reason)` transitions."""
        now = self._clock()
        transitions: list[tuple[str, str, str]] = []
        pending_events: list[tuple[str, str, dict[str, Any]]] = []
        fw_snapshot_cache: list[dict[str, Any] | None] = []
        with self._lock:
            snapshot = list(self._turns.values())

        for t in snapshot:
            if t.action != StallAction.NONE:
                continue
            cur_size = _safe_file_size(t.log_file)
            cur_act = _dir_activity_fingerprint(t.activity_dir)
            if cur_size > t.last_size or (t.activity_dir is not None and cur_act != t.last_activity):
                with self._lock:
                    t.last_size = max(t.last_size, cur_size)
                    t.last_activity = cur_act
                    t.last_progress_mono = now
                continue
            silent_s = now - t.last_progress_mono
            if silent_s < self.config.soft_stall_s:
                continue
            if self._hw_alive(t.owner, t.node_id, snapshot_cache=fw_snapshot_cache):
                with self._lock:
                    t.last_progress_mono = now
                continue
            with self._lock:
                if t.action != StallAction.NONE:
                    continue
                if t.nudges < self.config.max_nudges:
                    t.nudges += 1
                    t.action = StallAction.NUDGE
                    t.reason = f"No log progress for {silent_s:.1f}s and no active hardware job (nudge {t.nudges}/{self.config.max_nudges})"
                else:
                    t.action = StallAction.ABORT
                    t.reason = f"Stalled {silent_s:.1f}s after {t.nudges} nudge(s); aborting turn"
                transitions.append((t.key, t.action, t.reason))
                pending_events.append((f"WATCHDOG_{t.action}", t.key, {"reason": t.reason, "nudges": t.nudges}))

        # Emit events outside self._lock to avoid lock-order contention with BeaconStore._lock.
        if self._on_event is not None:
            for ev_kind, ev_key, ev_data in pending_events:
                self._on_event(ev_kind, ev_key, ev_data)
        return transitions

    def _loop(self) -> None:
        while not self._stop_ev.wait(max(0.02, self.config.poll_s)):
            try:
                self.poll_once()
            except Exception:
                continue
