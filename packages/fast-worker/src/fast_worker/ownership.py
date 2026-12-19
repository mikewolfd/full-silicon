"""One local coordinator owns the state directory, regardless of its port."""

from __future__ import annotations

import fcntl
import json
import os
import time
from typing import Any
from pathlib import Path


def try_lock(state_dir: Path, *, create: bool) -> int | None:
    """Keep this inode across restarts. Closing the non-inheritable fd releases it."""
    flags = os.O_NOFOLLOW | (os.O_RDWR | os.O_CREAT if create else os.O_RDONLY)
    fd = os.open(state_dir / "coordinator.lock", flags, 0o600)
    try:
        mode = fcntl.LOCK_EX if create else fcntl.LOCK_SH
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            if not create:
                raise
            # A read-only probe may briefly hold a shared lock during startup.
            time.sleep(0.01)
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return fd


def has_owner(state_dir: Path) -> bool:
    """Read-only discovery must never create state or remove another owner's file."""
    try:
        fd = try_lock(state_dir, create=False)
    except FileNotFoundError:
        return False
    if fd is None:
        return True
    os.close(fd)
    return False


def read_daemon_info(state_dir: Path) -> dict[str, Any] | None:
    """Read and parse ``<state_dir>/daemon.json``; return None if absent or corrupt."""
    canonical_dir = Path(os.path.realpath(str(Path(state_dir).expanduser())))
    daemon_path = canonical_dir / "daemon.json"
    if not daemon_path.is_file():
        return None
    try:
        raw = daemon_path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0 or pid > 2**31 - 1:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def live_daemon(info: dict[str, Any] | None) -> bool:
    """Older coordinators have no lock. Never infer death from a failed health probe."""
    pid = (info or {}).get("pid")
    return type(pid) is int and _pid_is_alive(pid)
