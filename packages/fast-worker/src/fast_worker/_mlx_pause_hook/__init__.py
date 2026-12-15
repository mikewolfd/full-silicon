"""Cooperative MLX pause/resume sitecustomize hook package for fast-worker.

Prepending ``str(get_mlx_pause_hook_dir())`` to ``PYTHONPATH`` (with
``FAST_WORKER_MLX_PAUSE=1``) enables lock-free ``SIGUSR1``/``SIGUSR2`` cooperative
pause, Metal cache drain, wired-limit release, and delayed ``madvise(MADV_DONTNEED)``
reclamation on ``VM_MEMORY_IOACCELERATOR`` regions without shadowing any downstream
user or virtualenv ``sitecustomize.py``.
"""

from __future__ import annotations

from pathlib import Path


def get_mlx_pause_hook_dir() -> Path:
    """Return the absolute directory containing fast-worker's ``sitecustomize.py``."""
    return Path(__file__).resolve().parent


__all__ = ["get_mlx_pause_hook_dir"]
