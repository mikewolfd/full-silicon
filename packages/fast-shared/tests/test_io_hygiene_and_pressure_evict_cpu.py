"""CPU unit and integration tests for `fast_shared.io_hygiene` and Darwin pressure idle eviction.

Covers:
- `set_fd_nocache` and `open_nocache` on real temporary files and invalid/closed FDs.
- `advise_cold_mmap` on Darwin (verifying 100% byte preservation) and safe non-Darwin no-op.
- `DarwinMemoryPressureWatcher` lifecycle, instant self-pipe stop, idempotency, zero-FD-leak,
  synthetic pressure classification, rate-limiting, and callback exception isolation.
- `SubprocessIdleEngineManager` instant memory-pressure eviction when idle (`READY`, `active_requests == 0`),
  non-disruption during in-flight requests (`active_requests > 0`) and mid-startup (`STARTING`),
  telemetry fields (`pressure_evictions`, `last_pressure_level`), and zero-FD/thread leak on `close()`.
"""

from __future__ import annotations

import ctypes
import mmap
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from fast_shared import io_hygiene
from fast_shared.idle_evict import SubprocessIdleEngineManager
from fast_shared.io_hygiene import (
    EVFILT_MEMORYSTATUS,
    NOTE_MEMORYSTATUS_PRESSURE_CRITICAL,
    NOTE_MEMORYSTATUS_PRESSURE_NORMAL,
    NOTE_MEMORYSTATUS_PRESSURE_WARN,
    DarwinMemoryPressureWatcher,
    advise_cold_mmap,
    open_nocache,
    set_fd_nocache,
)

_MOCK_PRESSURE_ENGINE_SOURCE = '''
"""Tiny pure-Python mock engine for pressure-eviction CPU tests."""
from __future__ import annotations

import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Sequence


class TinyPressureMockEngine:
    def __init__(
        self,
        *,
        model_name: str = "tiny-pressure-mock",
        startup_delay_sec: float = 0.0,
        batch_delay_sec: float = 0.0,
        marker_dir: str | None = None,
    ) -> None:
        if startup_delay_sec > 0.0:
            time.sleep(float(startup_delay_sec))
        self.model_name = str(model_name)
        self.ane_available = False
        self.default_mode = "gpu"
        self.batch_delay_sec = float(batch_delay_sec)
        self.marker_dir = Path(marker_dir) if marker_dir else None

    def _touch(self, name: str) -> None:
        if self.marker_dir is not None:
            self.marker_dir.mkdir(parents=True, exist_ok=True)
            (self.marker_dir / name).write_text(str(os.getpid()), encoding="utf-8")

    def generate_batch(self, prompts: Sequence[Any], **kwargs: Any) -> Any:
        delay = float(kwargs.get("batch_delay_sec", self.batch_delay_sec))
        if delay > 0.0:
            self._touch("batch_started")
            time.sleep(delay)
        items = []
        for p in prompts:
            txt = p if isinstance(p, str) else str(p)
            items.append(
                SimpleNamespace(
                    text=f"ECHO:{txt}",
                    parsed=None,
                    token_ids=[1, 2, 3],
                    prompt_tokens=1,
                    completion_tokens=3,
                    valid_json=False,
                    valid_schema=True,
                    finish_reason="stop",
                )
            )
        return SimpleNamespace(
            items=items,
            stats={"worker_pid": os.getpid()},
        )

    def close(self) -> None:
        self._touch(f"closed_{os.getpid()}.txt")


def create_mock_engine(**kwargs: Any) -> TinyPressureMockEngine:
    return TinyPressureMockEngine(**kwargs)
'''


def _open_fd_count() -> int | None:
    if os.path.isdir("/dev/fd"):
        return len(os.listdir("/dev/fd"))
    if os.path.isdir("/proc/self/fd"):
        return len(os.listdir("/proc/self/fd"))
    return None


def _pid_is_alive_or_zombie(pid: int) -> tuple[bool, bool]:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, False
    except PermissionError:
        return True, False
    try:
        out = subprocess.check_output(["ps", "-o", "stat=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
        stat = out.strip()
        if not stat:
            return False, False
        return True, ("Z" in stat)
    except Exception:
        return False, False


def _pressure_watcher_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "fast-darwin-memory-pressure" and t.is_alive()]


@pytest.fixture()
def pressure_mock_factory_env(tmp_path: Path) -> tuple[str, dict[str, str], Path]:
    mod_file = tmp_path / "_mock_pressure_engine.py"
    mod_file.write_text(_MOCK_PRESSURE_ENGINE_SOURCE, encoding="utf-8")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{tmp_path}{os.pathsep}{existing_pp}" if existing_pp else str(tmp_path)
    marker_dir = tmp_path / "markers"
    return "_mock_pressure_engine:create_mock_engine", env, marker_dir


# ---------------------------------------------------------------------------
# 1. set_fd_nocache & open_nocache
# ---------------------------------------------------------------------------


def test_set_fd_nocache_real_file_and_invalid_fds(tmp_path: Path) -> None:
    target = tmp_path / "nocache_probe.bin"
    payload = b"fast-silicon-io-hygiene-payload" * 1024
    target.write_bytes(payload)

    with open(target, "rb") as fh:
        fd = fh.fileno()
        if sys.platform == "darwin":
            assert set_fd_nocache(fd, True) is True
            assert set_fd_nocache(fd, False) is True
            assert set_fd_nocache(fd, True) is True
        elif sys.platform.startswith("linux") and hasattr(os, "posix_fadvise"):
            assert set_fd_nocache(fd, True) is True
            assert set_fd_nocache(fd, False) is False
        assert fh.read() == payload

    # Invalid, closed, negative, and boolean FDs must fail closed without raising.
    assert set_fd_nocache(fd, True) is False
    assert set_fd_nocache(-1, True) is False
    assert set_fd_nocache(999_999, True) is False
    assert set_fd_nocache(True, True) is False  # type: ignore[arg-type]
    assert set_fd_nocache(False, True) is False  # type: ignore[arg-type]


def test_open_nocache_roundtrip_and_cleanup_on_exception(tmp_path: Path) -> None:
    target = tmp_path / "open_nocache.bin"
    payload = os.urandom(65_536)

    with open_nocache(target, "wb", enabled=True) as wf:
        wf.write(payload)
        assert wf.closed is False
    assert wf.closed is True

    with open_nocache(target, "rb", enabled=True) as rf:
        assert rf.read() == payload
    assert rf.closed is True

    with open_nocache(target, "rb", enabled=False) as rf_disabled:
        assert rf_disabled.read() == payload
    assert rf_disabled.closed is True

    leaked_fh: Any = None
    with pytest.raises(RuntimeError, match="boom"):
        with open_nocache(target, "rb", enabled=True) as rf_err:
            leaked_fh = rf_err
            raise RuntimeError("boom")
    assert leaked_fh is not None and leaked_fh.closed is True


def test_set_fd_nocache_linux_and_unsupported_platforms(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int, int, int]] = []

    def _fake_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        calls.append((fd, offset, length, advice))

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "posix_fadvise", _fake_fadvise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)

    assert set_fd_nocache(7, True) is True
    assert calls == [(7, 0, 0, 4)]
    assert set_fd_nocache(7, False) is False

    def _failing_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        raise OSError("EINVAL")

    monkeypatch.setattr(os, "posix_fadvise", _failing_fadvise, raising=False)
    assert set_fd_nocache(7, True) is False

    monkeypatch.setattr(sys, "platform", "win32")
    assert set_fd_nocache(7, True) is False


# ---------------------------------------------------------------------------
# 2. advise_cold_mmap
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin MADV_DONTNEED preservation test")
def test_advise_cold_mmap_darwin_preserves_all_bytes() -> None:
    size = mmap.PAGESIZE * 4
    payload = os.urandom(size)
    buf = mmap.mmap(-1, size)
    try:
        buf.write(payload)
        buf.seek(0)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        assert advise_cold_mmap(addr, size) is True
        assert buf[:] == payload
    finally:
        buf.close()

    # Invalid arguments and unmapped addresses fail closed without raising.
    assert advise_cold_mmap(0, size) is False
    assert advise_cold_mmap(-1, size) is False
    assert advise_cold_mmap(0x1000, 0) is False
    assert advise_cold_mmap(0x1000, -size) is False
    assert advise_cold_mmap(True, size) is False  # type: ignore[arg-type]
    assert advise_cold_mmap(0x1000, size) is False


def test_advise_cold_mmap_non_darwin_is_safe_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")

    def _must_not_be_called() -> Any:
        raise AssertionError("madvise must NEVER be called on non-Darwin platforms")

    monkeypatch.setattr(io_hygiene, "_get_darwin_madvise", _must_not_be_called)
    assert advise_cold_mmap(0x100000, 16384) is False


# ---------------------------------------------------------------------------
# 3. DarwinMemoryPressureWatcher
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin EVFILT_MEMORYSTATUS kqueue test")
def test_darwin_memory_pressure_watcher_lifecycle_idempotency_and_zero_fd_leak() -> None:
    fd_before = _open_fd_count()
    seen: list[str] = []
    watcher = DarwinMemoryPressureWatcher(seen.append, min_interval_sec=0.5)

    for _ in range(10):
        assert watcher.start() is True
        assert watcher.is_running is True
        # Idempotent start while already running.
        assert watcher.start() is True

        t0 = time.perf_counter()
        watcher.stop()
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0, f"self-pipe stop took too long: {elapsed:.3f}s"
        assert watcher.is_running is False
        # Idempotent stop when already stopped.
        watcher.stop()

    # Context manager support.
    with DarwinMemoryPressureWatcher(seen.append) as ctx_watcher:
        assert ctx_watcher.is_running is True
    assert ctx_watcher.is_running is False

    assert _pressure_watcher_threads() == []
    fd_after = _open_fd_count()
    if fd_before is not None and fd_after is not None:
        assert fd_after == fd_before, f"FD leak detected: before={fd_before}, after={fd_after}"


def test_darwin_memory_pressure_watcher_synthetic_dispatch_ratelimit_and_exception_safety() -> None:
    now = [100.0]
    received: list[str] = []

    def _on_pressure(level: str) -> None:
        received.append(level)
        if len(received) == 2:
            raise RuntimeError("simulated callback error")

    watcher = DarwinMemoryPressureWatcher(
        _on_pressure,
        min_interval_sec=1.0,
        clock=lambda: now[0],
    )

    # Normal / empty flags are ignored and do not consume the rate-limit window.
    assert watcher._dispatch_fflags(0) is False
    assert watcher._dispatch_fflags(NOTE_MEMORYSTATUS_PRESSURE_NORMAL) is False
    assert received == []

    # Warning dispatches immediately.
    assert watcher._dispatch_fflags(NOTE_MEMORYSTATUS_PRESSURE_WARN) is True
    assert received == ["warning"]

    # Same-level warning within min_interval_sec is rate-limited.
    now[0] = 100.3
    assert watcher._dispatch_fflags(NOTE_MEMORYSTATUS_PRESSURE_WARN) is False
    assert received == ["warning"]

    # P2 #11: Severity escalation (warning -> critical) bypasses min_interval_sec!
    now[0] = 100.5
    assert watcher._dispatch_fflags(NOTE_MEMORYSTATUS_PRESSURE_CRITICAL) is True
    assert received == ["warning", "critical"]

    # Same-level critical or downgrade (critical -> warning) within min_interval_sec is rate-limited.
    now[0] = 100.7
    assert watcher._dispatch_fflags(NOTE_MEMORYSTATUS_PRESSURE_CRITICAL) is False
    assert watcher._dispatch_fflags(NOTE_MEMORYSTATUS_PRESSURE_WARN) is False
    assert received == ["warning", "critical"]

    # After min_interval_sec: CRITICAL|WARN prioritizes "critical"; callback error is caught.
    now[0] = 101.6
    assert (
        watcher._dispatch_fflags(NOTE_MEMORYSTATUS_PRESSURE_WARN | NOTE_MEMORYSTATUS_PRESSURE_CRITICAL)
        is True
    )
    assert received == ["warning", "critical", "critical"]

    # Subsequent event after exception still dispatches cleanly.
    now[0] = 103.0
    assert watcher._dispatch_fflags(NOTE_MEMORYSTATUS_PRESSURE_CRITICAL) is True
    assert received == ["warning", "critical", "critical", "critical"]


def test_darwin_memory_pressure_watcher_synthetic_kqueue_thread_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the actual background thread loop with a synthetic EVFILT_MEMORYSTATUS event."""
    got_warn = threading.Event()
    got_crit = threading.Event()
    received: list[str] = []

    def _cb(level: str) -> None:
        received.append(level)
        if level == "warning":
            got_warn.set()
            raise RuntimeError("transient callback failure should not kill thread")
        if level == "critical":
            got_crit.set()

    class _FakeKqueue:
        def __init__(self) -> None:
            self.closed = False
            self._step = 0
            self._wake_r: int | None = None
            self._gate = threading.Event()

        def control(self, changelist: Any, max_events: int, timeout: Any = None) -> list[Any]:
            if changelist is not None:
                for ev in changelist:
                    if ev.filter == select.KQ_FILTER_READ:
                        self._wake_r = int(ev.ident)
                return []
            self._step += 1
            if self._step == 1:
                return [
                    SimpleNamespace(
                        filter=EVFILT_MEMORYSTATUS,
                        flags=0,
                        fflags=NOTE_MEMORYSTATUS_PRESSURE_WARN,
                        ident=0,
                    )
                ]
            if self._step == 2:
                return [
                    SimpleNamespace(
                        filter=EVFILT_MEMORYSTATUS,
                        flags=0,
                        fflags=NOTE_MEMORYSTATUS_PRESSURE_CRITICAL,
                        ident=0,
                    )
                ]
            # Wait for self-pipe wakeup from stop().
            assert self._wake_r is not None
            select.select([self._wake_r], [], [], 5.0)
            return [
                SimpleNamespace(
                    filter=select.KQ_FILTER_READ,
                    flags=0,
                    fflags=0,
                    ident=self._wake_r,
                )
            ]

        def close(self) -> None:
            self.closed = True

    fake_kq = _FakeKqueue()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(select, "kqueue", lambda: fake_kq, raising=False)
    monkeypatch.setattr(
        select,
        "kevent",
        lambda ident, filter=0, flags=0, fflags=0: SimpleNamespace(
            ident=ident, filter=filter, flags=flags, fflags=fflags
        ),
        raising=False,
    )
    monkeypatch.setattr(select, "KQ_EV_ADD", 1, raising=False)
    monkeypatch.setattr(select, "KQ_EV_ENABLE", 4, raising=False)
    monkeypatch.setattr(select, "KQ_EV_CLEAR", 32, raising=False)
    monkeypatch.setattr(select, "KQ_EV_ERROR", 0x4000, raising=False)
    monkeypatch.setattr(select, "KQ_FILTER_READ", -1, raising=False)

    fd_before = _open_fd_count()
    watcher = DarwinMemoryPressureWatcher(_cb, min_interval_sec=0.0)
    assert watcher.start() is True
    try:
        assert got_warn.wait(timeout=2.0)
        assert got_crit.wait(timeout=2.0)
        assert received == ["warning", "critical"]
    finally:
        watcher.stop(timeout=2.0)

    assert watcher.is_running is False
    assert fake_kq.closed is True
    fd_after = _open_fd_count()
    if fd_before is not None and fd_after is not None:
        assert fd_after == fd_before


def test_darwin_memory_pressure_watcher_non_darwin_and_unsupported_kqueue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watcher = DarwinMemoryPressureWatcher(lambda _lvl: None)

    monkeypatch.setattr(sys, "platform", "linux")
    assert watcher.start() is False
    assert watcher.is_running is False
    watcher.stop()

    # Simulate Darwin where EVFILT_MEMORYSTATUS registration raises OSError; verify zero FD leak.
    class _FailingKqueue:
        def __init__(self) -> None:
            self.closed = False

        def control(self, *args: Any, **kwargs: Any) -> list[Any]:
            raise OSError("EVFILT_MEMORYSTATUS unsupported")

        def close(self) -> None:
            self.closed = True

    created: list[_FailingKqueue] = []

    def _make_failing() -> _FailingKqueue:
        kq = _FailingKqueue()
        created.append(kq)
        return kq

    fd_before = _open_fd_count()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(select, "kqueue", _make_failing, raising=False)
    monkeypatch.setattr(
        select,
        "kevent",
        lambda ident, filter=0, flags=0, fflags=0: SimpleNamespace(
            ident=ident, filter=filter, flags=flags, fflags=fflags
        ),
        raising=False,
    )
    monkeypatch.setattr(select, "KQ_EV_ADD", 1, raising=False)
    monkeypatch.setattr(select, "KQ_EV_ENABLE", 4, raising=False)
    monkeypatch.setattr(select, "KQ_EV_CLEAR", 32, raising=False)
    monkeypatch.setattr(select, "KQ_FILTER_READ", -1, raising=False)
    assert watcher.start() is False
    assert watcher.is_running is False
    assert len(created) == 1 and created[0].closed is True
    fd_after = _open_fd_count()
    if fd_before is not None and fd_after is not None:
        assert fd_after == fd_before


# ---------------------------------------------------------------------------
# 4. SubprocessIdleEngineManager memory-pressure eviction
# ---------------------------------------------------------------------------


def test_idle_manager_immediate_pressure_eviction_and_clean_reload(
    pressure_mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    factory_spec, env, marker_dir = pressure_mock_factory_env
    fd_before = _open_fd_count()

    mgr = SubprocessIdleEngineManager(
        factory_spec,
        factory_kwargs={"model_name": "pressure-idle-test", "marker_dir": str(marker_dir)},
        idle_unload_sec=600.0,
        env=env,
        startup_timeout_sec=15.0,
        shutdown_timeout_sec=5.0,
        register_atexit=False,
        evict_on_memory_pressure=True,
    )
    try:
        st0 = mgr.status()
        assert st0["evict_on_memory_pressure"] is True
        assert st0["pressure_evictions"] == 0
        assert st0["last_pressure_level"] is None
        if sys.platform == "darwin":
            assert st0["memory_pressure_watcher_active"] is True

        # Pressure while UNLOADED is a safe no-op.
        assert mgr._handle_memory_pressure("warning") is False
        assert mgr.state == "UNLOADED"
        assert mgr.pressure_evictions == 0
        assert mgr.evict_count == 0
        assert mgr.last_pressure_level == "warning"

        # Spawn worker via normal inference.
        res1 = mgr.generate_batch(["alpha"])
        assert res1.items[0].text == "ECHO:alpha"
        pid1 = mgr.worker_pid
        assert pid1 is not None
        assert mgr.state == "READY"
        assert mgr.active_requests == 0

        # Immediate eviction on memory pressure warning while idle.
        assert mgr._handle_memory_pressure("warning") is True
        assert mgr.state == "UNLOADED"
        assert mgr.worker_pid is None
        assert mgr.evict_count == 1
        assert mgr.pressure_evictions == 1
        assert mgr.last_pressure_level == "warning"

        st1 = mgr.status()
        assert st1["pressure_evictions"] == 1
        assert st1["last_pressure_level"] == "warning"

        alive, zombie = _pid_is_alive_or_zombie(pid1)
        assert not alive and not zombie

        # Transparent reload after pressure eviction spawns a fresh worker.
        res2 = mgr.generate_batch(["beta"])
        assert res2.items[0].text == "ECHO:beta"
        pid2 = mgr.worker_pid
        assert pid2 is not None and pid2 != pid1

        # Critical pressure also evicts immediately when idle.
        assert mgr._handle_memory_pressure("critical") is True
        assert mgr.state == "UNLOADED"
        assert mgr.evict_count == 2
        assert mgr.pressure_evictions == 2
        assert mgr.last_pressure_level == "critical"
        alive2, zombie2 = _pid_is_alive_or_zombie(pid2)
        assert not alive2 and not zombie2
    finally:
        mgr.close()

    assert mgr.state == "CLOSED"
    assert mgr.status()["memory_pressure_watcher_active"] is False
    assert _pressure_watcher_threads() == []
    fd_after = _open_fd_count()
    if fd_before is not None and fd_after is not None:
        assert fd_after == fd_before, f"FD leak after manager close: before={fd_before}, after={fd_after}"


def test_idle_manager_pressure_never_disrupts_inflight_request(
    pressure_mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    factory_spec, env, marker_dir = pressure_mock_factory_env

    with SubprocessIdleEngineManager(
        factory_spec,
        factory_kwargs={
            "model_name": "pressure-busy-test",
            "batch_delay_sec": 0.4,
            "marker_dir": str(marker_dir),
        },
        idle_unload_sec=600.0,
        env=env,
        startup_timeout_sec=15.0,
        shutdown_timeout_sec=5.0,
        register_atexit=False,
        evict_on_memory_pressure=True,
    ) as mgr:
        # Warm the worker first with a fast call (delay=0).
        warm = mgr.generate_batch(["warm"], batch_delay_sec=0.0)
        assert warm.items[0].text == "ECHO:warm"
        pid_before = mgr.worker_pid
        assert pid_before is not None

        result_box: list[Any] = []
        error_box: list[BaseException] = []

        def _run_slow() -> None:
            try:
                result_box.append(mgr.generate_batch(["slow-job"]))
            except BaseException as exc:
                error_box.append(exc)

        t = threading.Thread(target=_run_slow, daemon=True)
        t.start()

        # Wait until the worker is actively executing the in-flight request.
        deadline = time.monotonic() + 5.0
        marker = marker_dir / "batch_started"
        while time.monotonic() < deadline and (mgr.active_requests == 0 or not marker.exists()):
            time.sleep(0.01)
        assert mgr.active_requests == 1
        assert mgr.state == "READY"

        # Fire both warning and critical pressure while active_requests > 0: MUST NOT EVICT!
        assert mgr._handle_memory_pressure("warning") is False
        assert mgr._handle_memory_pressure("critical") is False
        assert mgr.state == "READY"
        assert mgr.worker_pid == pid_before
        assert mgr.pressure_evictions == 0
        assert mgr.evict_count == 0
        assert mgr.last_pressure_level == "critical"

        t.join(timeout=10.0)
        assert not t.is_alive()
        assert error_box == []
        assert len(result_box) == 1
        assert result_box[0].items[0].text == "ECHO:slow-job"
        assert result_box[0].stats["worker_pid"] == pid_before
        assert mgr.active_requests == 0

        # Once idle again, pressure eviction proceeds cleanly.
        assert mgr._handle_memory_pressure("warning") is True
        assert mgr.state == "UNLOADED"
        assert mgr.pressure_evictions == 1
        assert mgr.evict_count == 1
        assert mgr.last_pressure_level == "warning"

    assert _pressure_watcher_threads() == []


def test_idle_manager_pressure_never_disrupts_mid_startup_and_opt_out(
    pressure_mock_factory_env: tuple[str, dict[str, str], Path],
) -> None:
    factory_spec, env, marker_dir = pressure_mock_factory_env

    # Opt-out disables the watcher completely.
    with SubprocessIdleEngineManager(
        factory_spec,
        factory_kwargs={"model_name": "pressure-optout", "startup_delay_sec": 0.35, "marker_dir": str(marker_dir)},
        idle_unload_sec=600.0,
        env=env,
        startup_timeout_sec=15.0,
        shutdown_timeout_sec=5.0,
        register_atexit=False,
        evict_on_memory_pressure=False,
    ) as mgr:
        assert mgr.status()["evict_on_memory_pressure"] is False
        assert mgr.status()["memory_pressure_watcher_active"] is False
        assert mgr._pressure_watcher is None

        out: list[Any] = []
        errs: list[BaseException] = []

        def _boot_call() -> None:
            try:
                out.append(mgr.generate_batch(["booting"]))
            except BaseException as exc:
                errs.append(exc)

        t = threading.Thread(target=_boot_call, daemon=True)
        t.start()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and mgr.state != "STARTING":
            time.sleep(0.005)
        assert mgr.state == "STARTING"

        # Pressure during STARTING must NOT disrupt startup.
        assert mgr._handle_memory_pressure("critical") is False
        assert mgr.pressure_evictions == 0

        t.join(timeout=10.0)
        assert not t.is_alive()
        assert errs == []
        assert len(out) == 1 and out[0].items[0].text == "ECHO:booting"
        assert mgr.state == "READY"


# ---------------------------------------------------------------------------
# 5. Blind Review 1A regression tests (P1 #10, P2 #12, #17, #18, P3 #20, #21)
# ---------------------------------------------------------------------------


def test_open_nocache_linux_post_yield_fadvise_and_darwin_disable_readahead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2 #12 + P2 #18: Linux open_nocache runs posix_fadvise after yield before close; Darwin accepts disable_readahead."""
    target = tmp_path / "linux_open_nocache.bin"
    target.write_bytes(b"hello-linux-nocache")

    timeline: list[str] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)

    def _spy_fadvise(fd: int, off: int, length: int, advice: int) -> None:
        assert off == 0 and length == 0 and advice == 4
        # File descriptor MUST still be open when fadvise runs!
        assert os.fstat(fd).st_size == len(b"hello-linux-nocache")
        timeline.append("fadvise")

    monkeypatch.setattr(os, "posix_fadvise", _spy_fadvise, raising=False)

    with open_nocache(target, "rb", enabled=True) as fh:
        assert timeline == []  # NOT called before yield on Linux!
        data = fh.read()
        timeline.append("read")
        assert data == b"hello-linux-nocache"
    assert timeline == ["read", "fadvise"]

    # P2 #18: disable_readahead=True applies F_RDAHEAD=45 on Darwin.
    fcntl_calls: list[tuple[int, int, int]] = []
    fake_fcntl = SimpleNamespace(
        F_NOCACHE=48,
        F_RDAHEAD=45,
        fcntl=lambda fd, cmd, arg: fcntl_calls.append((fd, cmd, arg)),
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(io_hygiene, "fcntl", fake_fcntl)
    assert set_fd_nocache(9, True, disable_readahead=True) is True
    assert fcntl_calls == [(9, 48, 1), (9, 45, 0)]


def test_advise_cold_mmap_rejects_64bit_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """P3 #20: advise_cold_mmap rejects addr/length >= 2^64 or wraparound before calling ctypes."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        io_hygiene,
        "_get_darwin_madvise",
        lambda: (_ for _ in ()).throw(AssertionError("madvise must not be called on overflow")),
    )
    assert advise_cold_mmap(1 << 64, 4096) is False
    assert advise_cold_mmap(4096, 1 << 64) is False
    assert advise_cold_mmap((1 << 64) - 4096, 8192) is False


def test_idle_manager_weakref_gc_stops_watcher_and_guards_levels_and_snapshot_failure(
    pressure_mock_factory_env: tuple[str, dict[str, str], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #10 + P2 #17 + P3 #21: GC stops watcher with 0 FD leaks; _snapshot_mem_mb error doesn't strand EVICTING; invalid levels rejected."""
    import gc
    import fast_shared.idle_evict as ie

    factory_spec, env, marker_dir = pressure_mock_factory_env

    # 1. P1 #10: Forgetting .close() still cleans up watcher thread + FDs on GC!
    if sys.platform == "darwin":
        fd_before = _open_fd_count()
        mgr_gc = SubprocessIdleEngineManager(
            factory_spec,
            factory_kwargs={"model_name": "gc-pressure-test", "marker_dir": str(marker_dir)},
            idle_unload_sec=None,
            env=env,
            register_atexit=False,
            evict_on_memory_pressure=True,
        )
        watcher = mgr_gc._pressure_watcher
        assert watcher is not None and watcher.is_running is True
        del mgr_gc
        for _ in range(3):
            gc.collect()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and watcher.is_running:
            time.sleep(0.02)
        assert watcher.is_running is False
        assert _pressure_watcher_threads() == []
        fd_after = _open_fd_count()
        if fd_before is not None and fd_after is not None:
            assert fd_after == fd_before

    # 2. P3 #21 + P2 #17: Invalid pressure levels return False; _snapshot_mem_mb failure does not strand EVICTING.
    with SubprocessIdleEngineManager(
        factory_spec,
        factory_kwargs={"model_name": "guard-pressure-test", "marker_dir": str(marker_dir)},
        idle_unload_sec=600.0,
        env=env,
        startup_timeout_sec=15.0,
        shutdown_timeout_sec=5.0,
        register_atexit=False,
        evict_on_memory_pressure=False,
    ) as mgr:
        res = mgr.generate_batch(["ping"])
        assert res.items[0].text == "ECHO:ping"
        assert mgr.state == "READY"

        # Invalid/normal levels MUST return False without evicting or updating last_pressure_level.
        for ignored in ("", "   ", "normal", "unknown", "bogus"):
            assert mgr._handle_memory_pressure(ignored) is False
        assert mgr.state == "READY"
        assert mgr.pressure_evictions == 0
        assert mgr.last_pressure_level is None

        # Simulate _snapshot_mem_mb() failing during eviction: state MUST still reach UNLOADED!
        monkeypatch.setattr(ie, "_snapshot_mem_mb", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("rusage boom")))
        assert mgr._handle_memory_pressure("critical") is True
        assert mgr.state == "UNLOADED"
        assert mgr.pressure_evictions == 1
        assert mgr._last_evict_parent_mem is None
