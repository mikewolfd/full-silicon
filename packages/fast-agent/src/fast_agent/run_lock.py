"""Single-run ownership, independent of the worker's hardware reservation locks."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path


def try_runner_lock(run_dir: Path) -> int | None:
    """Keep this non-inheritable descriptor open while running. Closing it releases ownership."""
    run_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(run_dir / "runner.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return fd
