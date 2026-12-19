"""Single-run ownership, independent of the worker's hardware reservation locks."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import stat


def try_runner_lock(run_dir: Path) -> int | None:
    """Keep this non-inheritable descriptor open while running. Closing it releases ownership."""
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / "runner.lock"
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0), 0o644)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"Runner lock must be a regular file: {lock_path}")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return fd
