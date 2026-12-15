"""Native Darwin/macOS I/O hygiene and event-driven OS memory-pressure watcher.

Pure Python standard library implementation (zero MLX/NumPy/third-party imports) so
parent managers, server processes, and cold-path streaming readers can use it without
bloating idle RSS or pulling in GPU frameworks.

Capabilities:
- ``set_fd_nocache`` / ``open_nocache``: toggle Darwin ``F_NOCACHE`` (``48``) to keep
  streaming model weights, checkpoints, and disk-spilled KV caches from evicting hot
  unified memory via the macOS Unified Buffer Cache (UBC), with ``posix_fadvise``
  (``POSIX_FADV_DONTNEED``) best-effort fallback on Linux.
- ``advise_cold_mmap``: Darwin-only lazy ``ctypes`` ``madvise(..., MADV_DONTNEED=4)``
  which on Darwin preserves 100% of page data while moving cold pages to the Inactive
  reclaimable queue (explicitly disabled on non-Darwin platforms because Linux
  ``MADV_DONTNEED`` destructively zeroes anonymous memory).
- ``DarwinMemoryPressureWatcher``: zero-polling ``select.kqueue()`` watcher on Darwin
  ``EVFILT_MEMORYSTATUS`` (``-14``) for ``WARNING`` (``0x2``) and ``CRITICAL`` (``0x4``)
  kernel pressure notifications, paired with a non-blocking self-pipe for instant,
  zero-FD-leak shutdown.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import select
import sys
import threading
import time
from collections.abc import Callable, Iterator
from typing import IO, Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

_LOGGER = logging.getLogger(__name__)

# Darwin / XNU kernel constants (validated on macOS Apple9 M4 & Apple10 M5).
DARWIN_F_NOCACHE: int = 48
DARWIN_F_RDAHEAD: int = 45
DARWIN_MADV_DONTNEED: int = 4
EVFILT_MEMORYSTATUS: int = -14
NOTE_MEMORYSTATUS_PRESSURE_NORMAL: int = 0x1
NOTE_MEMORYSTATUS_PRESSURE_WARN: int = 0x2
NOTE_MEMORYSTATUS_PRESSURE_CRITICAL: int = 0x4
_PRESSURE_SEVERITY: dict[str, int] = {
    "warning": 1,
    "critical": 2,
}

_LIBC_LOCK = threading.Lock()
_DARWIN_MADVISE_INITIALIZED: bool = False
_DARWIN_MADVISE_FN: Any = None


def set_fd_nocache(fd: int, enabled: bool = True, *, disable_readahead: bool = False) -> bool:
    """Enable or disable page-cache bypass on an open file descriptor.

    - On Darwin: applies ``fcntl(fd, F_NOCACHE, 1 if enabled else 0)`` (``F_NOCACHE=48``),
      and when ``enabled`` and ``disable_readahead`` are both ``True``, best-effort disables
      kernel sequential read-ahead via ``fcntl(fd, F_RDAHEAD, 0)`` (``F_RDAHEAD=45``) for
      API compatibility with ``fast_shared.runtime_lessons.set_fd_nocache`` without circular
      imports or NumPy dependencies.
    - On Linux: when ``enabled`` is ``True`` and ``os.posix_fadvise`` is available,
      calls ``os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)``.
    - Never raises; returns ``False`` on invalid FDs, ``OSError``, or unsupported OSes.
    """
    if isinstance(fd, bool) or not isinstance(fd, int) or fd < 0:
        return False

    platform = sys.platform
    if platform == "darwin":
        if fcntl is None:
            return False
        cmd = int(getattr(fcntl, "F_NOCACHE", DARWIN_F_NOCACHE))
        try:
            fcntl.fcntl(fd, cmd, 1 if enabled else 0)
            if enabled and disable_readahead:
                rdahead_cmd = int(getattr(fcntl, "F_RDAHEAD", DARWIN_F_RDAHEAD))
                try:
                    fcntl.fcntl(fd, rdahead_cmd, 0)
                except (OSError, ValueError, TypeError):
                    pass
            return True
        except (OSError, ValueError, TypeError):
            return False

    if platform.startswith("linux"):
        if not enabled:
            return False
        fadvise = getattr(os, "posix_fadvise", None)
        advice = getattr(os, "POSIX_FADV_DONTNEED", None)
        if not callable(fadvise) or advice is None:
            return False
        try:
            fadvise(fd, 0, 0, int(advice))
            return True
        except (OSError, ValueError, TypeError):
            return False

    return False


@contextlib.contextmanager
def open_nocache(
    path: str | os.PathLike[str],
    mode: str = "rb",
    *,
    buffering: int = -1,
    enabled: bool = True,
    disable_readahead: bool = False,
) -> Iterator[IO[Any]]:
    """Open ``path`` and apply page-cache bypass/eviction when ``enabled``.

    On Darwin, sets sticky ``F_NOCACHE`` before yielding. On Linux, invokes
    ``POSIX_FADV_DONTNEED`` after yielding (flushing buffered writes right before
    ``fh.close()``) because Linux evicts already-cached pages rather than future reads.
    """
    fh = open(path, mode, buffering=buffering)
    try:
        if enabled and not sys.platform.startswith("linux"):
            try:
                set_fd_nocache(fh.fileno(), True, disable_readahead=disable_readahead)
            except Exception:
                pass
        yield fh
    finally:
        try:
            if enabled and sys.platform.startswith("linux") and not fh.closed:
                try:
                    fh.flush()
                except Exception:
                    pass
                try:
                    set_fd_nocache(fh.fileno(), True, disable_readahead=disable_readahead)
                except Exception:
                    pass
        finally:
            fh.close()


def _get_darwin_madvise() -> Any:
    """Lazily resolve ``madvise(void*, size_t, int) -> int`` from Darwin ``libSystem``."""
    global _DARWIN_MADVISE_INITIALIZED, _DARWIN_MADVISE_FN
    if _DARWIN_MADVISE_INITIALIZED:
        return _DARWIN_MADVISE_FN

    with _LIBC_LOCK:
        if _DARWIN_MADVISE_INITIALIZED:
            return _DARWIN_MADVISE_FN
        fn: Any = None
        try:
            import ctypes

            libc = None
            for lib_path in ("/usr/lib/libSystem.B.dylib", None):
                try:
                    libc = ctypes.CDLL(lib_path, use_errno=True)
                    break
                except OSError:
                    continue
            if libc is not None:
                cand = getattr(libc, "madvise", None)
                if cand is not None:
                    cand.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                    cand.restype = ctypes.c_int
                    fn = cand
        except Exception:
            fn = None
        _DARWIN_MADVISE_FN = fn
        _DARWIN_MADVISE_INITIALIZED = True
        return _DARWIN_MADVISE_FN


def advise_cold_mmap(addr: int, length: int) -> bool:
    """Advise Darwin VM that mapped range ``[addr, addr + length)`` is cold/reclaimable.

    On Darwin, ``madvise(addr, length, MADV_DONTNEED=4)`` preserves 100% of page data
    while demoting pages toward the Inactive/reclaimable queue.

    On non-Darwin platforms (including Linux, where ``MADV_DONTNEED`` destructively
    zeroes anonymous mappings), this function intentionally does nothing and returns
    ``False``. Never raises.
    """
    if sys.platform != "darwin":
        return False
    if (
        isinstance(addr, bool)
        or isinstance(length, bool)
        or not isinstance(addr, int)
        or not isinstance(length, int)
        or addr <= 0
        or length <= 0
        or addr >= (1 << 64)
        or length >= (1 << 64)
        or (addr + length) > (1 << 64)
    ):
        return False

    madvise_fn = _get_darwin_madvise()
    if madvise_fn is None:
        return False

    try:
        import ctypes

        rc = int(madvise_fn(ctypes.c_void_p(addr), ctypes.c_size_t(length), DARWIN_MADV_DONTNEED))
        return rc == 0
    except Exception:
        return False


def _close_fd_safe(fd: int | None) -> None:
    if fd is None:
        return
    try:
        os.close(fd)
    except OSError:
        pass


def _close_kqueue_safe(kq: Any) -> None:
    if kq is None:
        return
    try:
        kq.close()
    except OSError:
        pass


class DarwinMemoryPressureWatcher:
    """Event-driven Darwin ``EVFILT_MEMORYSTATUS`` background pressure watcher.

    Uses ``select.kqueue()`` with ``EVFILT_MEMORYSTATUS`` (``-14``) for ``WARNING``
    (``0x2``) and ``CRITICAL`` (``0x4``) notifications plus a non-blocking self-pipe
    registered on ``KQ_FILTER_READ`` so ``stop()`` wakes the background thread
    instantaneously with zero leaked file descriptors.
    """

    def __init__(
        self,
        on_pressure: Callable[[str], None],
        *,
        min_interval_sec: float = 1.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not callable(on_pressure):
            raise TypeError(f"on_pressure must be callable, got {type(on_pressure).__name__}")
        interval = float(min_interval_sec)
        if not math.isfinite(interval) or interval < 0.0:
            raise ValueError(f"min_interval_sec must be finite and >= 0, got {min_interval_sec!r}")

        self._on_pressure: Callable[[str], None] = on_pressure
        self._min_interval_sec: float = interval
        self._clock: Callable[[], float] = clock or time.monotonic

        self._lock = threading.Lock()
        self._kq: Any = None
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._stop_event: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._last_dispatch_mono: float | None = None
        self._last_dispatch_level: str | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return bool(
                self._thread is not None
                and self._thread.is_alive()
                and self._stop_event is not None
                and not self._stop_event.is_set()
            )

    @staticmethod
    def classify_fflags(fflags: int) -> str | None:
        """Map Darwin ``EVFILT_MEMORYSTATUS`` ``fflags`` to ``'critical'``, ``'warning'``, or ``None``."""
        flags = int(fflags)
        if flags & NOTE_MEMORYSTATUS_PRESSURE_CRITICAL:
            return "critical"
        if flags & NOTE_MEMORYSTATUS_PRESSURE_WARN:
            return "warning"
        return None

    def _dispatch_fflags(self, fflags: int) -> bool:
        """Classify and rate-limit a pressure event, invoking ``on_pressure`` without holding ``_lock``."""
        level = self.classify_fflags(fflags)
        if level is None:
            return False

        now = self._clock()
        with self._lock:
            prev_sev = _PRESSURE_SEVERITY.get(self._last_dispatch_level or "", 0)
            curr_sev = _PRESSURE_SEVERITY.get(level, 0)
            is_escalation = curr_sev > prev_sev
            if (
                not is_escalation
                and self._last_dispatch_mono is not None
                and self._min_interval_sec > 0.0
                and (now - self._last_dispatch_mono) < self._min_interval_sec
            ):
                return False
            self._last_dispatch_mono = now
            self._last_dispatch_level = level

        try:
            self._on_pressure(level)
        except Exception:
            _LOGGER.exception("DarwinMemoryPressureWatcher on_pressure(%r) callback failed", level)
        return True

    def start(self) -> bool:
        """Start the kqueue memory-pressure watcher thread.

        Returns ``True`` if running (including when already started), or ``False`` cleanly
        on non-Darwin platforms or when ``EVFILT_MEMORYSTATUS`` is unavailable.
        """
        with self._lock:
            if (
                self._thread is not None
                and self._thread.is_alive()
                and self._stop_event is not None
                and not self._stop_event.is_set()
            ):
                return True

            if sys.platform != "darwin" or not hasattr(select, "kqueue"):
                return False

            kq: Any = None
            wake_r: int | None = None
            wake_w: int | None = None
            try:
                kq = select.kqueue()
                wake_r, wake_w = os.pipe()
                os.set_blocking(wake_r, False)
                os.set_blocking(wake_w, False)

                mem_ev = select.kevent(
                    0,
                    filter=EVFILT_MEMORYSTATUS,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE | select.KQ_EV_CLEAR,
                    fflags=NOTE_MEMORYSTATUS_PRESSURE_WARN | NOTE_MEMORYSTATUS_PRESSURE_CRITICAL,
                )
                wake_ev = select.kevent(
                    wake_r,
                    filter=select.KQ_FILTER_READ,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE,
                )
                kq.control([mem_ev, wake_ev], 0, 0)
            except (OSError, AttributeError, ValueError):
                _close_kqueue_safe(kq)
                _close_fd_safe(wake_r)
                _close_fd_safe(wake_w)
                return False

            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._watch_loop,
                args=(kq, wake_r, wake_w, stop_event),
                name="fast-darwin-memory-pressure",
                daemon=True,
            )
            self._kq = kq
            self._wake_r = wake_r
            self._wake_w = wake_w
            self._stop_event = stop_event
            self._thread = thread
            try:
                thread.start()
            except Exception:
                self._kq = None
                self._wake_r = None
                self._wake_w = None
                self._stop_event = None
                self._thread = None
                _close_kqueue_safe(kq)
                _close_fd_safe(wake_r)
                _close_fd_safe(wake_w)
                return False
            return True

    def _watch_loop(
        self,
        kq: Any,
        wake_r: int,
        wake_w: int,
        stop_event: threading.Event,
    ) -> None:
        try:
            while not stop_event.is_set():
                try:
                    events = kq.control(None, 8)
                except InterruptedError:
                    continue
                except OSError:
                    if not stop_event.is_set():
                        _LOGGER.debug("DarwinMemoryPressureWatcher kqueue wait stopped on OSError", exc_info=True)
                    break

                if stop_event.is_set():
                    break

                should_stop = False
                for ev in events:
                    if ev.flags & select.KQ_EV_ERROR:
                        continue
                    if ev.filter == select.KQ_FILTER_READ and ev.ident == wake_r:
                        try:
                            while os.read(wake_r, 64):
                                pass
                        except OSError:
                            pass
                        if stop_event.is_set():
                            should_stop = True
                            break
                    elif ev.filter == EVFILT_MEMORYSTATUS:
                        self._dispatch_fflags(int(ev.fflags))
                        if stop_event.is_set():
                            should_stop = True
                            break
                if should_stop:
                    break
        finally:
            with self._lock:
                if self._kq is kq:
                    self._kq = None
                if self._wake_r is wake_r:
                    self._wake_r = None
                if self._wake_w is wake_w:
                    self._wake_w = None
                if self._stop_event is stop_event:
                    self._stop_event = None
                if self._thread is threading.current_thread():
                    self._thread = None
                _close_kqueue_safe(kq)
                _close_fd_safe(wake_r)
                _close_fd_safe(wake_w)

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the watcher thread and close kqueue/self-pipe FDs (idempotent)."""
        with self._lock:
            stop_event = self._stop_event
            wake_w = self._wake_w
            thread = self._thread
            if stop_event is not None:
                stop_event.set()
            if wake_w is not None:
                try:
                    os.write(wake_w, b"\x01")
                except OSError:
                    pass

        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def __enter__(self) -> DarwinMemoryPressureWatcher:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


__all__ = [
    "DARWIN_F_NOCACHE",
    "DARWIN_F_RDAHEAD",
    "DARWIN_MADV_DONTNEED",
    "EVFILT_MEMORYSTATUS",
    "NOTE_MEMORYSTATUS_PRESSURE_CRITICAL",
    "NOTE_MEMORYSTATUS_PRESSURE_NORMAL",
    "NOTE_MEMORYSTATUS_PRESSURE_WARN",
    "DarwinMemoryPressureWatcher",
    "advise_cold_mmap",
    "open_nocache",
    "set_fd_nocache",
]
