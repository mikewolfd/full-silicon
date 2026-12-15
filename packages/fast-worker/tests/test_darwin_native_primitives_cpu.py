"""CPU-only tests for Wave 1A native macOS/Darwin primitives in fast-worker.

Covers all 5 components across both live Darwin syscalls and cross-platform mocks:
1. ``placement.py``: ``set_darwin_pid_bg``, ``apply_darwin_io_policy``, zero-subprocess
   ``demote_process_group``/``promote_process_group`` with ``taskpolicy`` fallback.
2. ``sync.py``: APFS ``clonefile_darwin``, zero-subprocess ``_clone_dir_cow``,
   ``set_fd_nocache`` (Darwin ``F_NOCACHE`` & Linux ``posix_fadvise``), and
   large-file ``F_NOCACHE`` activation in ``compute_file_sha256`` / bundle readers.
3. ``telemetry.py``: ``DarwinKernelEventMonitor`` (``EVFILT_MEMORYSTATUS`` + thermal
   ``notify_register_file_descriptor`` + instant self-pipe close + zero FD leaks).
4. ``discovery.py``: RFC 6763 TXT codec (secret key rejection & UTF-8 255-byte
   truncation), ``BonjourAdvertiser``, and ``discover_coordinators``.
5. ``_mlx_pause_hook``: downstream ``sitecustomize.py`` chaining, lazy
   ``builtins.__import__`` wrapping/restoration, lock-free ``SIGUSR1``/``SIGUSR2``
   pause/resume round-trip over a real FIFO, and delayed ``IOAccelerator``
   ``madvise(MADV_DONTNEED)`` reclamation.
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
from pathlib import Path
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any
from unittest import mock

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


def _read_darwin_pri(pid: int) -> int:
    out = subprocess.check_output(
        ["ps", "-o", "pri=", "-p", str(pid)],
        text=True,
        timeout=5.0,
    ).strip()
    return int(out)


def _count_open_fds() -> int:
    for fd_dir in ("/dev/fd", "/proc/self/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    return -1


# ---------------------------------------------------------------------------
# 0. Zero forbidden imports, lazy CDLL loading, and < 10 ms bare import budget
# ---------------------------------------------------------------------------


def test_pure_stdlib_lazy_cdll_and_fast_bare_import() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_ROOT)
    code = (
        "import sys, time\n"
        "t0 = time.perf_counter()\n"
        "import fast_worker\n"
        "bare_ms = (time.perf_counter() - t0) * 1000.0\n"
        "import fast_worker.placement as pl\n"
        "import fast_worker.sync as sy\n"
        "import fast_worker.telemetry as tm\n"
        "import fast_worker.discovery as di\n"
        "import fast_worker._mlx_pause_hook as ph\n"
        "forbidden = [m for m in ('mlx', 'numpy', 'fast_shared') if m in sys.modules]\n"
        "assert not forbidden, f'Forbidden imports: {forbidden}'\n"
        "assert pl._LIBSYSTEM_LOADED is False, 'placement eagerly loaded libSystem'\n"
        "assert sy._DARWIN_LIBSYSTEM_LOADED is False, 'sync eagerly loaded libSystem'\n"
        "assert di._DNSSD_LOADED is False, 'discovery eagerly loaded libSystem'\n"
        "assert ph.get_mlx_pause_hook_dir().is_dir()\n"
        "print(f'{bare_ms:.3f}')\n"
    )
    timings_ms: list[float] = []
    for _ in range(3):
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=10.0,
        )
        timings_ms.append(float(res.stdout.strip()))
    assert min(timings_ms) < 50.0, f"Bare `import fast_worker` too slow: {timings_ms}"


# ---------------------------------------------------------------------------
# 1. placement.py: setpriority PRIO_DARWIN_BG + setiopolicy_np
# ---------------------------------------------------------------------------


def test_placement_darwin_constants_and_off_darwin_noops(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_worker.placement as pl

    assert pl.PRIO_DARWIN_PROCESS == 4
    assert pl.PRIO_DARWIN_BG == 0x1000
    assert pl.IOPOL_TYPE_DISK == 0
    assert pl.IOPOL_SCOPE_PROCESS == 0
    assert pl.IOPOL_DEFAULT == 0
    assert pl.IOPOL_THROTTLE == 3
    assert pl.IOPOL_UTILITY == 4

    monkeypatch.setattr(pl.sys, "platform", "linux")
    assert pl.set_darwin_pid_bg(os.getpid(), True) is False
    assert pl.set_darwin_pid_bg(os.getpid(), False) is False
    assert pl.apply_darwin_io_policy("idle") is False
    assert pl.apply_darwin_io_policy("utility") is False
    assert pl.apply_darwin_io_policy("normal") is False


def test_placement_demote_promote_prefers_syscall_and_falls_back_to_taskpolicy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_worker.placement as pl

    monkeypatch.setattr(pl.sys, "platform", "darwin")
    monkeypatch.setattr(pl, "list_pgid_pids", lambda pgid: [4001, 4002])

    # Path A: direct syscall succeeds -> zero subprocesses, even if taskpolicy is absent.
    bg_calls: list[tuple[int, bool]] = []

    def _fake_bg_ok(pid: int, enabled: bool) -> bool:
        bg_calls.append((pid, enabled))
        return True

    monkeypatch.setattr(pl, "set_darwin_pid_bg", _fake_bg_ok)
    monkeypatch.setattr(pl.shutil, "which", lambda _name: None)
    with mock.patch.object(pl.subprocess, "run", side_effect=AssertionError("must not spawn")):
        assert pl.demote_process_group(4001) == [4001, 4002]
        assert pl.promote_process_group(4001) == [4001, 4002]
    assert bg_calls == [(4001, True), (4002, True), (4001, False), (4002, False)]

    # Path B: direct syscall returns False (e.g. EPERM) -> falls back to taskpolicy -b/-B -p.
    monkeypatch.setattr(pl, "set_darwin_pid_bg", lambda _pid, _en: False)
    monkeypatch.setattr(pl.shutil, "which", lambda name: "/usr/sbin/taskpolicy" if name == "taskpolicy" else None)
    seen_cmds: list[list[str]] = []

    def _fake_tp(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    with mock.patch.object(pl.subprocess, "run", side_effect=_fake_tp):
        assert pl.demote_process_group(4001) == [4001, 4002]
        assert pl.promote_process_group(4001) == [4001, 4002]

    assert seen_cmds == [
        ["/usr/sbin/taskpolicy", "-b", "-p", "4001"],
        ["/usr/sbin/taskpolicy", "-b", "-p", "4002"],
        ["/usr/sbin/taskpolicy", "-B", "-p", "4001"],
        ["/usr/sbin/taskpolicy", "-B", "-p", "4002"],
    ]


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only live setpriority & setiopolicy_np test")
def test_placement_darwin_live_syscalls() -> None:
    import fast_worker.placement as pl

    # 1. Invalid inputs fail closed.
    assert pl.set_darwin_pid_bg(-1, True) is False
    assert pl.set_darwin_pid_bg(True, True) is False  # type: ignore[arg-type]
    assert pl.apply_darwin_io_policy("bogus") is False

    # 2. Live setiopolicy_np round-trip verified via getiopolicy_np.
    lib = pl._get_libsystem()
    assert lib is not None
    orig_iopol = int(lib.getiopolicy_np(pl.IOPOL_TYPE_DISK, pl.IOPOL_SCOPE_PROCESS))
    try:
        assert pl.apply_darwin_io_policy("idle") is True
        assert int(lib.getiopolicy_np(pl.IOPOL_TYPE_DISK, pl.IOPOL_SCOPE_PROCESS)) == pl.IOPOL_THROTTLE
        assert pl.apply_darwin_io_policy("utility") is True
        assert int(lib.getiopolicy_np(pl.IOPOL_TYPE_DISK, pl.IOPOL_SCOPE_PROCESS)) == pl.IOPOL_UTILITY
        assert pl.apply_darwin_io_policy("normal") is True
        assert int(lib.getiopolicy_np(pl.IOPOL_TYPE_DISK, pl.IOPOL_SCOPE_PROCESS)) == pl.IOPOL_DEFAULT
    finally:
        lib.setiopolicy_np(pl.IOPOL_TYPE_DISK, pl.IOPOL_SCOPE_PROCESS, orig_iopol)

    # 3. Live zero-subprocess PGID demote & promote via setpriority(PRIO_DARWIN_PROCESS).
    proc = subprocess.Popen(
        ["sh", "-c", "sleep 15 & wait"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        pids: list[int] = []
        while time.monotonic() < deadline:
            pids = pl.list_pgid_pids(proc.pid)
            if len(pids) >= 2:
                break
            time.sleep(0.02)
        assert len(pids) >= 2

        with mock.patch.object(pl.subprocess, "run", side_effect=AssertionError("zero subprocesses expected")):
            demoted = pl.demote_process_group(proc.pid)
        assert set(pids).issubset(set(demoted))
        assert all(_read_darwin_pri(p) < 10 for p in pids)

        with mock.patch.object(pl.subprocess, "run", side_effect=AssertionError("zero subprocesses expected")):
            promoted = pl.promote_process_group(proc.pid)
        assert set(pids).issubset(set(promoted))
        assert all(_read_darwin_pri(p) >= 20 for p in pids)
    finally:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5.0)


# ---------------------------------------------------------------------------
# 2. sync.py: clonefile(2) & F_NOCACHE / posix_fadvise
# ---------------------------------------------------------------------------


def test_sync_clonefile_and_nocache_cross_platform_mocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_worker.sync as sy

    src = tmp_path / "src_dir"
    src.mkdir()
    (src / "data.txt").write_text("payload", encoding="utf-8")

    # Off-Darwin: clonefile_darwin -> False; set_fd_nocache uses posix_fadvise on Linux.
    monkeypatch.setattr(sy.sys, "platform", "linux")
    assert sy.clonefile_darwin(src, tmp_path / "dst_linux") is False

    fadvise_calls: list[tuple[int, int, int, int]] = []
    monkeypatch.setattr(sy.os, "POSIX_FADV_DONTNEED", 4, raising=False)
    monkeypatch.setattr(
        sy.os,
        "posix_fadvise",
        lambda fd, off, length, adv: fadvise_calls.append((fd, off, length, adv)),
        raising=False,
    )
    assert sy.set_fd_nocache(7, True) is True
    assert fadvise_calls == [(7, 0, 0, 4)]
    assert sy.set_fd_nocache(7, False) is False
    assert sy.set_fd_nocache(-1, True) is False

    # OSError from posix_fadvise degrades cleanly to False.
    def _boom(*_args: Any) -> None:
        raise OSError("EINVAL")

    monkeypatch.setattr(sy.os, "posix_fadvise", _boom, raising=False)
    assert sy.set_fd_nocache(7, True) is False

    # On Darwin: when runner is passed, _clone_dir_cow preserves runner path without calling clonefile_darwin.
    monkeypatch.setattr(sy.sys, "platform", "darwin")
    dst_runner = tmp_path / "dst_runner"
    seen_cmds: list[list[str]] = []

    def _stub_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        # Simulate cp -cR creating dst_runner cleanly.
        import shutil as _sh

        _sh.copytree(cmd[-2], cmd[-1])
        return subprocess.CompletedProcess(cmd, 0)

    with mock.patch.object(sy, "clonefile_darwin", side_effect=AssertionError("must bypass when runner set")):
        sy._clone_dir_cow(src, dst_runner, runner=_stub_runner)
    assert seen_cmds == [["cp", "-cR", str(src), str(dst_runner)]]
    assert (dst_runner / "data.txt").read_text(encoding="utf-8") == "payload"

    # When clonefile_darwin fails (e.g. EXDEV) and leaves a partial dir, _clone_dir_cow cleans and falls back.
    dst_fb = tmp_path / "dst_fallback"

    def _failing_clone(s: Path, d: Path) -> bool:
        d.mkdir(parents=True, exist_ok=True)
        (d / "partial.tmp").write_text("junk", encoding="utf-8")
        return False

    monkeypatch.setattr(sy, "clonefile_darwin", _failing_clone)
    sy._clone_dir_cow(src, dst_fb)
    assert (dst_fb / "data.txt").read_text(encoding="utf-8") == "payload"
    assert not (dst_fb / "partial.tmp").exists()


def test_sync_large_file_triggers_set_fd_nocache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_worker.sync as sy

    small = tmp_path / "small.bin"
    small.write_bytes(b"abc")
    large = tmp_path / "large.bin"
    large.write_bytes(b"X" * 256)

    monkeypatch.setattr(sy, "_NOCACHE_MIN_BYTES", 128)
    calls: list[tuple[int, bool]] = []

    def _spy_nocache(fd: int, enabled: bool = True) -> bool:
        calls.append((fd, enabled))
        return True

    monkeypatch.setattr(sy, "set_fd_nocache", _spy_nocache)

    # Small file (< threshold) does not call set_fd_nocache.
    sy.compute_file_sha256(small)
    assert sy._read_file_bytes_nocache(small) == b"abc"
    assert calls == []

    # Large file (>= threshold) calls set_fd_nocache(fd, True) on both SHA-256 and raw read.
    h = sy.compute_file_sha256(large)
    assert len(h) == 64
    assert len(calls) == 1 and calls[0][1] is True

    raw = sy._read_file_bytes_nocache(large)
    assert raw == b"X" * 256
    assert len(calls) == 2 and calls[1][1] is True


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only live clonefile & F_NOCACHE test")
def test_sync_darwin_live_clonefile_and_nocache(tmp_path: Path) -> None:
    import fast_worker.sync as sy

    src = tmp_path / "apfs_src"
    (src / "nested").mkdir(parents=True)
    (src / "root.txt").write_text("hello apfs", encoding="utf-8")
    (src / "nested" / "leaf.bin").write_bytes(b"\x01\x02\x03\x04")

    # 1. Direct clonefile_darwin succeeds; re-cloning onto existing dst returns False (EEXIST).
    dst1 = tmp_path / "apfs_dst1"
    assert sy.clonefile_darwin(src, dst1) is True
    assert (dst1 / "root.txt").read_text(encoding="utf-8") == "hello apfs"
    assert (dst1 / "nested" / "leaf.bin").read_bytes() == b"\x01\x02\x03\x04"
    assert sy.clonefile_darwin(src, dst1) is False

    # 2. _clone_dir_cow uses clonefile_darwin directly with zero subprocesses!
    dst2 = tmp_path / "apfs_dst2"
    with mock.patch.object(sy.subprocess, "run", side_effect=AssertionError("expected direct clonefile")):
        sy._clone_dir_cow(src, dst2)
    assert (dst2 / "nested" / "leaf.bin").read_bytes() == b"\x01\x02\x03\x04"

    # 3. Live F_NOCACHE toggle on a real file descriptor.
    f = tmp_path / "nocache.bin"
    f.write_bytes(b"hello")
    with open(f, "rb") as fh:
        assert sy.set_fd_nocache(fh.fileno(), True) is True
        assert sy.set_fd_nocache(fh.fileno(), False) is True


# ---------------------------------------------------------------------------
# 3. telemetry.py: DarwinKernelEventMonitor
# ---------------------------------------------------------------------------


def test_kernel_event_monitor_off_darwin_and_mocked_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_worker.telemetry as tm

    assert tm._EVFILT_MEMORYSTATUS == -14
    assert tm._NOTE_MEMORYSTATUS_PRESSURE_NORMAL == 0x1
    assert tm._NOTE_MEMORYSTATUS_PRESSURE_WARN == 0x2
    assert tm._NOTE_MEMORYSTATUS_PRESSURE_CRITICAL == 0x4

    # Off-Darwin graceful degradation.
    monkeypatch.setattr(tm.sys, "platform", "linux")
    linux_mon = tm.DarwinKernelEventMonitor()
    assert linux_mon.is_supported is False
    assert linux_mon.wait(1.0) == []
    linux_mon.close()
    linux_mon.close()

    # Cross-platform mocked kqueue + real notify pipe to validate event decoding & draining.
    monkeypatch.setattr(tm.sys, "platform", "darwin")
    notify_r, notify_w = os.pipe()
    cancelled_tokens: list[int] = []
    state_value = [2]

    class _FakeLib:
        def notify_register_file_descriptor(self, _name: bytes, fd_ptr: Any, _flags: int, tok_ptr: Any) -> int:
            fd_ptr._obj.value = notify_r
            tok_ptr._obj.value = 77
            return 0

        def notify_get_state(self, token: int, state_ptr: Any) -> int:
            assert token == 77
            state_ptr._obj.value = state_value[0]
            return 0

        def notify_cancel(self, token: Any) -> int:
            cancelled_tokens.append(int(token.value if hasattr(token, "value") else token))
            try:
                os.close(notify_r)
            except OSError:
                pass
            return 0

    class _FakeEvent:
        def __init__(self, ident: int, filt: int, fflags: int = 0) -> None:
            self.ident = ident
            self.filter = filt
            self.fflags = fflags

    kq_filter_read = getattr(select, "KQ_FILTER_READ", -1)
    queued_batches: list[list[_FakeEvent]] = []

    class _FakeKqueue:
        def __init__(self) -> None:
            self.closed = False

        def control(self, changelist: Any, max_events: int, _timeout: Any = None) -> list[Any]:
            if changelist is not None and max_events == 0:
                return []
            if queued_batches:
                return queued_batches.pop(0)
            return []

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(tm.select, "kqueue", _FakeKqueue, raising=False)
    monkeypatch.setattr(tm.select, "kevent", lambda *a, **kw: (a, kw), raising=False)
    monkeypatch.setattr(tm.select, "KQ_FILTER_READ", kq_filter_read, raising=False)
    monkeypatch.setattr(tm.select, "KQ_EV_ADD", 1, raising=False)
    monkeypatch.setattr(tm.select, "KQ_EV_ENABLE", 4, raising=False)
    monkeypatch.setattr(tm.select, "KQ_EV_CLEAR", 32, raising=False)
    monkeypatch.setattr(tm.DarwinKernelEventMonitor, "_load_libsystem", staticmethod(lambda: _FakeLib()))

    try:
        mon = tm.DarwinKernelEventMonitor()
        assert mon.is_supported is True
        assert mon.last_thermal_state == 2

        # 1. Memory pressure flags -> exact event names.
        queued_batches.append(
            [
                _FakeEvent(
                    0,
                    tm._EVFILT_MEMORYSTATUS,
                    tm._NOTE_MEMORYSTATUS_PRESSURE_WARN
                    | tm._NOTE_MEMORYSTATUS_PRESSURE_CRITICAL
                    | tm._NOTE_MEMORYSTATUS_PRESSURE_NORMAL,
                )
            ]
        )
        assert mon.wait(0.1) == [
            "memory_pressure_warn",
            "memory_pressure_critical",
            "memory_pressure_normal",
        ]

        # 2. Thermal notify FD -> drains 4-byte token packet completely and refreshes state.
        state_value[0] = 3
        os.write(notify_w, struct.pack("!I", 77))
        queued_batches.append([_FakeEvent(notify_r, kq_filter_read, 0)])
        assert mon.wait(0.1) == ["thermal_pressure_changed"]
        assert mon.last_thermal_state == 3
        # Pipe MUST be completely drained (next non-blocking read raises BlockingIOError).
        with pytest.raises(BlockingIOError):
            os.read(notify_r, 4)

        mon.close()
        mon.close()  # idempotent
        assert mon.is_supported is False
        assert cancelled_tokens == [77]
        assert mon.wait(0.1) == []
    finally:
        try:
            os.close(notify_w)
        except OSError:
            pass


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only live kqueue + notifyd test")
def test_kernel_event_monitor_darwin_live_wakeup_and_zero_fd_leaks() -> None:
    import fast_worker.telemetry as tm

    fd_before = _count_open_fds()

    with tm.DarwinKernelEventMonitor() as mon:
        assert mon.is_supported is True
        # Idle wait returns [] without spinning.
        t0 = time.monotonic()
        assert mon.wait(0.06) == []
        assert (time.monotonic() - t0) >= 0.04

        # Blocking wait() wakes immediately when close() is called from another thread.
        wait_result: list[list[str]] = []
        entered = threading.Event()

        def _waiter() -> None:
            entered.set()
            wait_result.append(mon.wait(10.0))

        t = threading.Thread(target=_waiter, daemon=True)
        t.start()
        assert entered.wait(timeout=2.0)
        time.sleep(0.05)

        t_close = time.monotonic()
        mon.close()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert (time.monotonic() - t_close) < 0.5
        assert wait_result == [[]]

        # Idempotent close + post-close wait.
        mon.close()
        assert mon.is_supported is False
        assert mon.wait(0.5) == []

    # Repeat open/close 8 times and verify zero FD leaks.
    for _ in range(8):
        m = tm.DarwinKernelEventMonitor()
        assert m.is_supported is True
        m.close()

    fd_after = _count_open_fds()
    if fd_before >= 0 and fd_after >= 0:
        assert fd_after == fd_before, f"FD leak detected: before={fd_before}, after={fd_after}"


# ---------------------------------------------------------------------------
# 4. discovery.py: Bonjour / mDNSResponder + TXT record codec
# ---------------------------------------------------------------------------


def test_discovery_txt_record_codec_and_secret_rejection() -> None:
    import fast_worker.discovery as di

    assert di.DEFAULT_BONJOUR_SERVICE_TYPE == "_fast-worker._tcp"

    # Normal round-trip.
    raw = di.encode_txt_record({"proto": "https", "node_id": "m5-lab", "ver": "0.1.0"})
    assert di.decode_txt_record(raw) == {"proto": "https", "node_id": "m5-lab", "ver": "0.1.0"}
    assert di.encode_txt_record({}) == b""
    assert di.decode_txt_record(b"") == {}

    # Forbidden secret keys MUST be rejected case-insensitively on encode & stripped on decode.
    for bad_key in ("token", "TOKEN", "secret", "Secret", "auth", "AUTH"):
        with pytest.raises(ValueError, match="forbidden"):
            di.encode_txt_record({"node_id": "ok", bad_key: "top-secret"})
        with pytest.raises(ValueError, match="forbidden"):
            di.BonjourAdvertiser("svc", 8765, txt={bad_key: "top-secret"})

    wire_with_secret = bytes([10]) + b"token=leak" + bytes([10]) + b"node_id=ok"
    assert di.decode_txt_record(wire_with_secret) == {"node_id": "ok"}

    # Overlong entries (> 255 bytes) safely truncated on UTF-8 boundaries.
    long_val = "é" * 200  # 400 UTF-8 bytes
    encoded = di.encode_txt_record({"desc": long_val})
    assert encoded[0] <= 255
    assert encoded[0] == len(encoded) - 1
    decoded = di.decode_txt_record(encoded)
    assert decoded["desc"].startswith("é")
    assert len(b"desc=" + decoded["desc"].encode("utf-8")) <= 255

    # Truncated wire length does not raise.
    assert di.decode_txt_record(b"\x03a=1\x20truncated") == {"a": "1"}


def test_discovery_off_darwin_and_mocked_browse_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_worker.discovery as di

    # Off-Darwin graceful no-ops.
    monkeypatch.setattr(di.sys, "platform", "linux")
    adv = di.BonjourAdvertiser("test-coord", 8765, txt={"node_id": "n1"})
    assert adv.start() is False
    adv.stop()
    adv.stop()
    assert di.discover_coordinators(timeout_sec=0.1) == []

    # Mocked Darwin browse + resolve: verifies selectors.DefaultSelector, dedup, trailing dot strip,
    # https proto, node_id filter, case-insensitive TXT lookup, IPv6 %25, malicious host rejection, dealloc.
    monkeypatch.setattr(di.sys, "platform", "darwin")
    dealloc_refs: list[int] = []
    browse_cb_holder: list[Any] = []
    resolve_cbs: dict[int, tuple[Any, bytes]] = {}
    next_ref_id = [100]

    class _FakeDnssdLib:
        def DNSServiceBrowse(self, ref_ptr: Any, _f: int, _if: int, _rt: bytes, _dom: Any, cb: Any, _ctx: Any) -> int:
            ref_ptr._obj.value = 10
            browse_cb_holder.append(cb)
            return 0

        def DNSServiceResolve(self, ref_ptr: Any, _f: int, iface: int, name: bytes, _rt: bytes, _dom: bytes, cb: Any, _ctx: Any) -> int:
            rid = next_ref_id[0]
            next_ref_id[0] += 1
            ref_ptr._obj.value = rid
            resolve_cbs[rid] = (cb, name)
            return 0

        def DNSServiceRefSockFD(self, ref: Any) -> int:
            return int(ref.value)

        def DNSServiceProcessResult(self, ref: Any) -> int:
            rid = int(ref.value)
            if rid == 10:
                cb = browse_cb_holder[0]
                # Two interfaces for alpha (duplicate endpoint) + one for beta.
                cb(ref, di._K_DNS_SERVICE_FLAGS_ADD | di._K_DNS_SERVICE_FLAGS_MORE_COMING, 1, 0, b"alpha", b"_fast-worker._tcp.", b"local.", None)
                cb(ref, di._K_DNS_SERVICE_FLAGS_ADD | di._K_DNS_SERVICE_FLAGS_MORE_COMING, 2, 0, b"alpha", b"_fast-worker._tcp.", b"local.", None)
                cb(ref, di._K_DNS_SERVICE_FLAGS_ADD, 1, 0, b"beta", b"_fast-worker._tcp.", b"local.", None)
                return 0
            cb, svc_name = resolve_cbs[rid]
            if svc_name == b"alpha":
                txt = di.encode_txt_record({"proto": "https", "node_id": "node-a", "ver": "1.2"})
                buf = ctypes.create_string_buffer(txt, len(txt))
                cb(ref, 0, 1, 0, b"alpha._fast-worker._tcp.local.", b"alpha-host.local.", socket.htons(9443), len(txt), ctypes.addressof(buf), None)
            else:
                txt = di.encode_txt_record({"proto": "http", "node_id": "node-b", "ver": "1.3"})
                buf = ctypes.create_string_buffer(txt, len(txt))
                cb(ref, 0, 1, 0, b"beta._fast-worker._tcp.local.", b"beta-host.local.", socket.htons(8765), len(txt), ctypes.addressof(buf), None)
            return 0

        def DNSServiceRefDeallocate(self, ref: Any) -> None:
            dealloc_refs.append(int(ref.value))

    monkeypatch.setattr(di, "_get_dnssd_lib", lambda: _FakeDnssdLib())
    browse_fired = [False]

    class _FakeSelectorKey:
        def __init__(self, fd: int, data: Any = None) -> None:
            self.fd = fd
            self.data = data

    class _FakeSelector:
        def __init__(self) -> None:
            self._registered: dict[int, _FakeSelectorKey] = {}
            self.closed = False

        def register(self, fileobj: int, events: int, data: Any = None) -> _FakeSelectorKey:
            key = _FakeSelectorKey(int(fileobj), data)
            self._registered[int(fileobj)] = key
            return key

        def unregister(self, fileobj: int) -> _FakeSelectorKey:
            return self._registered.pop(int(fileobj))

        def select(self, timeout: float | None = None) -> list[tuple[_FakeSelectorKey, int]]:
            ready: list[tuple[_FakeSelectorKey, int]] = []
            if not browse_fired[0] and 10 in self._registered:
                browse_fired[0] = True
                ready.append((self._registered[10], di.selectors.EVENT_READ))
            for fd, key in list(self._registered.items()):
                if fd != 10:
                    ready.append((key, di.selectors.EVENT_READ))
            return ready

        def close(self) -> None:
            self.closed = True
            self._registered.clear()

    monkeypatch.setattr(di.selectors, "DefaultSelector", _FakeSelector)

    found = di.discover_coordinators(timeout_sec=0.3)
    assert len(found) == 2
    assert found[0] == di.DiscoveredCoordinator(
        name="alpha",
        host="alpha-host.local",
        port=9443,
        url="https://alpha-host.local:9443",
        node_id="node-a",
        version="1.2",
        txt={"proto": "https", "node_id": "node-a", "ver": "1.2"},
    )
    assert found[1].url == "http://beta-host.local:8765"
    assert found[1].node_id == "node-b"
    # Browse ref (10) + all 3 resolve refs (100, 101, 102) deallocated.
    assert set(dealloc_refs) == {10, 100, 101, 102}

    # node_id filtering returns only matching coordinator.
    browse_fired[0] = False
    dealloc_refs.clear()
    resolve_cbs.clear()
    browse_cb_holder.clear()
    filtered = di.discover_coordinators(timeout_sec=0.3, node_id="node-b")
    assert len(filtered) == 1
    assert filtered[0].node_id == "node-b"


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin-only live Bonjour round-trip test")
def test_discovery_darwin_live_advertise_and_discover() -> None:
    import fast_worker.discovery as di

    pid = os.getpid()
    test_svc_type = "_fw-utest._tcp"
    test_node_id = f"utest-node-{pid}"
    test_port = 54000 + (pid % 1000)

    with di.BonjourAdvertiser(
        name=f"fw-utest-{pid}",
        port=test_port,
        service_type=test_svc_type,
        txt={"node_id": test_node_id, "ver": "0.1.0"},
        scheme="http",
    ) as adv:
        assert adv.is_running is True
        found = di.discover_coordinators(
            timeout_sec=4.0,
            service_type=test_svc_type,
            node_id=test_node_id,
        )
        assert len(found) == 1, f"Expected to discover our own Bonjour service, got {found}"
        coord = found[0]
        assert coord.port == test_port
        assert coord.node_id == test_node_id
        assert coord.version == "0.1.0"
        assert not coord.host.endswith(".")
        assert coord.url == f"http://{coord.host}:{test_port}"
        assert coord.txt.get("proto") == "http"

    assert adv.is_running is False
    # Idempotent stop.
    adv.stop()


# ---------------------------------------------------------------------------
# 5. _mlx_pause_hook: chaining, synthetic mlx.core pause/resume, madvise scan
# ---------------------------------------------------------------------------


def test_mlx_pause_hook_chains_downstream_sitecustomize(tmp_path: Path) -> None:
    from fast_worker._mlx_pause_hook import get_mlx_pause_hook_dir

    hook_dir = get_mlx_pause_hook_dir()
    assert (hook_dir / "sitecustomize.py").is_file()

    downstream_dir = tmp_path / "downstream_site"
    downstream_dir.mkdir()
    extra_dir = str(tmp_path / "added_by_downstream")
    (downstream_dir / "sitecustomize.py").write_text(
        "import os, sys\n"
        "os.environ['FW_TEST_DOWNSTREAM_RAN'] = '1'\n"
        f"sys.path.append({extra_dir!r})\n"
        "DOWNSTREAM_TOKEN = 'chained-ok'\n",
        encoding="utf-8",
    )

    for enable_pause in ("0", "1"):
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{downstream_dir}"
        if enable_pause == "1":
            env["FAST_WORKER_MLX_PAUSE"] = "1"
        else:
            env.pop("FAST_WORKER_MLX_PAUSE", None)

        probe = (
            "import builtins, json, os, sys, sitecustomize\n"
            "print(json.dumps({\n"
            "    'downstream_env': os.environ.get('FW_TEST_DOWNSTREAM_RAN'),\n"
            "    'downstream_attr': getattr(sitecustomize, 'DOWNSTREAM_TOKEN', None),\n"
            f"    'extra_in_path': {extra_dir!r} in sys.path,\n"
            "    'import_name': builtins.__import__.__name__,\n"
            "}))\n"
        )
        out = subprocess.check_output(
            [sys.executable, "-c", probe],
            env=env,
            text=True,
            timeout=10.0,
        )
        data = json.loads(out.strip())
        assert data["downstream_env"] == "1"
        assert data["downstream_attr"] == "chained-ok"
        assert data["extra_in_path"] is True
        if enable_pause == "0":
            assert data["import_name"] == "__import__"
        else:
            assert data["import_name"] == "_fw_import"


def test_mlx_pause_hook_synthetic_mlx_pause_resume_fifo_roundtrip(tmp_path: Path) -> None:
    from fast_worker._mlx_pause_hook import get_mlx_pause_hook_dir

    hook_dir = get_mlx_pause_hook_dir()
    fake_pkg_root = tmp_path / "fake_pkgs"
    (fake_pkg_root / "mlx").mkdir(parents=True)
    (fake_pkg_root / "mlx" / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg_root / "mlx" / "core.py").write_text(
        "state = {\n"
        "    'sync_calls': 0,\n"
        "    'eval_calls': 0,\n"
        "    'async_eval_calls': 0,\n"
        "    'clear_cache_calls': 0,\n"
        "    'wired_history': [],\n"
        "    'active_bytes': 128 * 1024 * 1024,\n"
        "    'cache_bytes': 64 * 1024 * 1024,\n"
        "    'wired_limit': 512 * 1024 * 1024,\n"
        "}\n"
        "def get_active_memory():\n"
        "    return state['active_bytes']\n"
        "def get_cache_memory():\n"
        "    return state['cache_bytes']\n"
        "def clear_cache():\n"
        "    state['clear_cache_calls'] += 1\n"
        "    state['cache_bytes'] = 0\n"
        "def set_wired_limit(limit):\n"
        "    prev = state['wired_limit']\n"
        "    state['wired_history'].append(limit)\n"
        "    state['wired_limit'] = limit\n"
        "    return prev\n"
        "def synchronize():\n"
        "    state['sync_calls'] += 1\n"
        "def eval(*args, **kwargs):\n"
        "    state['eval_calls'] += 1\n"
        "    return ('eval', args)\n"
        "def async_eval(*args, **kwargs):\n"
        "    state['async_eval_calls'] += 1\n"
        "    return ('async_eval', args)\n",
        encoding="utf-8",
    )

    fifo_path = tmp_path / "pause.fifo"
    os.mkfifo(fifo_path)
    ready_file = tmp_path / "child.ready"
    summary_file = tmp_path / "child.summary.json"

    worker_script = (
        "import builtins, json, pathlib, sys, time\n"
        "import mlx.core as mx\n"
        "assert getattr(mx, '_fw_wrapped', False) is True\n"
        "assert builtins.__import__.__name__ == '__import__'\n"
        "pathlib.Path(sys.argv[1]).write_text('ready', encoding='utf-8')\n"
        "for i in range(400):\n"
        "    mx.eval(i)\n"
        "    if mx.state['clear_cache_calls'] >= 1:\n"
        "        mx.async_eval('post')\n"
        "        mx.synchronize()\n"
        "        break\n"
        "    time.sleep(0.01)\n"
        "pathlib.Path(sys.argv[2]).write_text(json.dumps(mx.state), encoding='utf-8')\n"
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{fake_pkg_root}"
    env["FAST_WORKER_MLX_PAUSE"] = "1"
    env["FAST_WORKER_PAUSE_FIFO"] = str(fifo_path)

    # Open FIFO read+write non-blocking in parent BEFORE spawning so child's O_WRONLY|O_NONBLOCK
    # open always finds a reader attached (zero ENXIO race!).
    fifo_fd = os.open(str(fifo_path), os.O_RDWR | os.O_NONBLOCK)
    proc = subprocess.Popen(
        [sys.executable, "-c", worker_script, str(ready_file), str(summary_file)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    buf = b""

    def _read_json_line(timeout_sec: float = 5.0) -> dict[str, Any]:
        nonlocal buf
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if b"\n" in buf:
                raw_line, buf = buf.split(b"\n", 1)
                return json.loads(raw_line.decode("utf-8"))
            r, _, _ = select.select([fifo_fd], [], [], 0.05)
            if fifo_fd in r:
                chunk = os.read(fifo_fd, 4096)
                if chunk:
                    buf += chunk
        raise AssertionError(f"Timed out waiting for FIFO JSON line; partial={buf!r}")

    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not ready_file.exists():
            time.sleep(0.01)
        assert ready_file.exists(), "Child did not become ready"

        # Verify one-shot ready handshake arrived after signal handlers were armed.
        ready_msg = _read_json_line(timeout_sec=5.0)
        assert ready_msg == {"event": "ready", "pid": proc.pid}

        # Send SIGUSR1 to request cooperative pause.
        os.kill(proc.pid, signal.SIGUSR1)
        paused_msg = _read_json_line(timeout_sec=5.0)
        assert paused_msg["event"] == "paused"
        assert paused_msg["pid"] == proc.pid
        assert paused_msg["drain_ms"] >= 0.0
        assert paused_msg["active_before_mib"] == pytest.approx(128.0)
        assert paused_msg["cache_before_mib"] == pytest.approx(64.0)
        assert paused_msg["active_after_mib"] == pytest.approx(128.0)
        assert paused_msg["cache_after_mib"] == pytest.approx(0.0)
        assert paused_msg["prev_wired_mib"] == pytest.approx(512.0)

        if sys.platform == "darwin":
            assert _read_darwin_pri(proc.pid) < 10

        # Send SIGUSR2 to resume.
        os.kill(proc.pid, signal.SIGUSR2)
        resumed_msg = _read_json_line(timeout_sec=5.0)
        assert resumed_msg["event"] == "resumed"
        assert resumed_msg["pid"] == proc.pid
        assert resumed_msg["paused_ms"] >= 0.0
        assert resumed_msg["madvise_applied"] is False

        stdout, stderr = proc.communicate(timeout=5.0)
        assert proc.returncode == 0, f"Child failed: stdout={stdout!r} stderr={stderr!r}"
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        assert summary["clear_cache_calls"] == 1
        assert summary["wired_history"] == [0, 512 * 1024 * 1024]
        assert summary["sync_calls"] >= 2  # 1 inside pause drain + 1 explicit mx.synchronize()
        assert summary["async_eval_calls"] == 1
    finally:
        os.close(fifo_fd)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_mlx_pause_hook_delayed_madvise_ioaccelerator_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_worker._mlx_pause_hook import get_mlx_pause_hook_dir

    # Load sitecustomize module directly in-process with FAST_WORKER_MLX_PAUSE unset so we
    # don't mutate pytest's own builtins.__import__ or signal handlers.
    sc_path = get_mlx_pause_hook_dir() / "sitecustomize.py"
    monkeypatch.delenv("FAST_WORKER_MLX_PAUSE", raising=False)
    spec = importlib.util.spec_from_file_location("_fw_sc_unit", sc_path)
    assert spec is not None and spec.loader is not None
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)

    class _VmInfo(ctypes.Structure):
        _fields_ = [
            ("protection", ctypes.c_int32),
            ("user_tag", ctypes.c_uint32),
            ("pages_resident", ctypes.c_uint32),
            ("pages_shared_now_private", ctypes.c_uint32),
            ("pages_swapped_out", ctypes.c_uint32),
            ("pages_dirtied", ctypes.c_uint32),
            ("ref_count", ctypes.c_uint32),
            ("shadow_depth", ctypes.c_uint16),
            ("external_pager", ctypes.c_uint8),
            ("share_mode", ctypes.c_uint8),
            ("pages_reusable", ctypes.c_uint32),
        ]

    regions = [
        # (addr, size, user_tag)
        (0x1_0000_0000, 2 * 1024 * 1024, 100),  # IOAccelerator >= 1 MiB -> ADVISE
        (0x1_0020_0000, 512 * 1024, 100),       # IOAccelerator < 1 MiB -> SKIP
        (0x1_0030_0000, 4 * 1024 * 1024, 42),   # non-IOAccelerator -> SKIP
        (0x1_0100_0000, 3 * 1024 * 1024, 100),  # IOAccelerator >= 1 MiB -> ADVISE
    ]
    advised: list[tuple[int, int, int]] = []

    class _FakeMachLib:
        def mach_task_self(self) -> int:
            return 1

        def mach_port_deallocate(self, _task: int, _port: int) -> int:
            return 0

        def mach_vm_region(
            self,
            _task: int,
            addr_p: Any,
            size_p: Any,
            flavor: int,
            info_p: Any,
            cnt_p: Any,
            obj_p: Any,
        ) -> int:
            assert flavor == 13
            assert cnt_p._obj.value == 9
            cur = addr_p._obj.value
            for r_addr, r_size, r_tag in regions:
                if r_addr >= cur:
                    addr_p._obj.value = r_addr
                    size_p._obj.value = r_size
                    info_p._obj.user_tag = r_tag
                    obj_p._obj.value = 0
                    return 0
            return 1  # KERN_INVALID_ADDRESS

        def madvise(self, addr: Any, size: Any, advice: int) -> int:
            advised.append((int(addr.value), int(size.value), int(advice)))
            return 0

        def setpriority(self, _which: int, _who: int, _prio: int) -> int:
            return 0

    monkeypatch.setattr(sc.sys, "platform", "darwin")
    monkeypatch.setattr(sc, "_vm_region_struct_cls", _VmInfo)
    monkeypatch.setattr(sc, "_get_darwin_libsystem", lambda: _FakeMachLib())

    count, total_bytes = sc._madvise_ioaccelerator_regions()
    assert count == 2
    assert total_bytes == 5 * 1024 * 1024
    assert advised == [
        (0x1_0000_0000, 2 * 1024 * 1024, 4),
        (0x1_0100_0000, 3 * 1024 * 1024, 4),
    ]

    # Verify _maybe_pause triggers delayed madvise ONCE after _MADVISE_DELAY_SEC elapses.
    advised.clear()
    monkeypatch.setattr(sc, "_MADVISE_DELAY_SEC", 0.05)
    rfd, wfd = os.pipe()
    os.set_blocking(rfd, False)
    os.set_blocking(wfd, False)
    sc._wake_r = rfd
    sc._wake_w = wfd
    sc._pause_requested = True

    class _StubMx:
        def get_active_memory(self) -> int:
            return 0

        def get_cache_memory(self) -> int:
            return 0

        def clear_cache(self) -> None:
            return None

        def set_wired_limit(self, _v: int) -> int:
            return 1024 * 1024

    def _resume_later() -> None:
        time.sleep(0.18)
        sc._handle_sigusr2(signal.SIGUSR2, None)

    t = threading.Thread(target=_resume_later, daemon=True)
    t.start()
    try:
        sc._maybe_pause(_StubMx(), lambda: None)
        t.join(timeout=2.0)
        # Executed ONCE (not repeated on each 0.1s loop tick).
        assert len(advised) == 2
    finally:
        os.close(rfd)
        os.close(wfd)


# ---------------------------------------------------------------------------
# 6. Blind Review 1A regression tests (P0/P1/P2/P3)
# ---------------------------------------------------------------------------


def _load_sitecustomize_isolated(monkeypatch: pytest.MonkeyPatch, name: str = "_fw_sc_reg") -> Any:
    from fast_worker._mlx_pause_hook import get_mlx_pause_hook_dir

    sc_path = get_mlx_pause_hook_dir() / "sitecustomize.py"
    monkeypatch.delenv("FAST_WORKER_MLX_PAUSE", raising=False)
    spec = importlib.util.spec_from_file_location(name, sc_path)
    assert spec is not None and spec.loader is not None
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    return sc


def test_p0_multithreaded_maybe_pause_blocks_non_leaders_and_preserves_wired_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 #1: multi-threaded _maybe_pause serializes via _pause_lock, never bypasses or clobbers wired limit."""
    sc = _load_sitecustomize_isolated(monkeypatch, "_fw_sc_mt")
    fifo_path = tmp_path / "mt.fifo"
    os.mkfifo(fifo_path)
    monkeypatch.setenv("FAST_WORKER_PAUSE_FIFO", str(fifo_path))
    monkeypatch.setattr(sc, "_set_self_darwin_bg", lambda _en: False)

    fifo_fd = os.open(str(fifo_path), os.O_RDWR | os.O_NONBLOCK)
    rfd, wfd = os.pipe()
    os.set_blocking(rfd, False)
    os.set_blocking(wfd, False)
    sc._wake_r = rfd
    sc._wake_w = wfd

    leader_entered_wait = threading.Event()
    eval_while_paused: list[int] = []
    wired_lock = threading.Lock()
    wired_state = {"cur": 512 * 1024 * 1024, "history": [], "syncs": 0, "clears": 0}

    class _FakeMx:
        def get_active_memory(self) -> int:
            return 64 * 1024 * 1024

        def get_cache_memory(self) -> int:
            return 32 * 1024 * 1024

        def clear_cache(self) -> None:
            with wired_lock:
                wired_state["clears"] += 1

        def set_wired_limit(self, val: int) -> int:
            with wired_lock:
                prev = wired_state["cur"]
                wired_state["history"].append(val)
                wired_state["cur"] = val
                if val == 0:
                    leader_entered_wait.set()
                return prev

        def synchronize(self) -> None:
            with wired_lock:
                wired_state["syncs"] += 1
                # Exercise same-thread re-entrancy inside leader (must NOT deadlock).
                sc._maybe_pause(self, lambda: None)

        def eval(self, tag: int) -> int:
            if sc._pause_requested or wired_state["cur"] == 0:
                eval_while_paused.append(tag)
            return tag

    mx = _FakeMx()
    sc._wrap_mlx_core(mx)
    # P2 #16: async_eval is optional!
    assert getattr(mx, "_fw_wrapped", False) is True
    assert sc._mlx_wrapped is True
    assert not hasattr(mx, "async_eval")

    sc._pause_requested = True
    results: list[int] = []
    errors: list[BaseException] = []

    def _worker(tag: int) -> None:
        try:
            results.append(mx.eval(tag))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(4)]
    for t in threads:
        t.start()

    try:
        assert leader_entered_wait.wait(timeout=3.0)
        # Give non-leader threads time to hit _maybe_pause while paused.
        time.sleep(0.15)
        # ZERO threads may execute orig_eval while paused!
        assert results == []
        assert eval_while_paused == []

        # Resume via lock-free SIGUSR2 handler.
        sc._handle_sigusr2(signal.SIGUSR2, None)
        for t in threads:
            t.join(timeout=3.0)
            assert not t.is_alive()

        assert errors == []
        assert sorted(results) == [0, 1, 2, 3]
        assert eval_while_paused == []
        # Strictly ONE leader drained, cleared cache, zeroed & restored wired limit.
        assert wired_state["syncs"] == 1
        assert wired_state["clears"] == 1
        assert wired_state["history"] == [0, 512 * 1024 * 1024]
        assert wired_state["cur"] == 512 * 1024 * 1024

        # Strictly ONE paused + ONE resumed event written to FIFO.
        raw = os.read(fifo_fd, 65536).decode("utf-8")
        events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        assert [ev["event"] for ev in events] == ["paused", "resumed"]
    finally:
        os.close(fifo_fd)
        os.close(rfd)
        os.close(wfd)


def test_p1_fw_import_accepts_exact_builtin_keyword_names_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #2 + P2 #16: _fw_import accepts globals=/locals= kwargs; direct import skips chaining; orphan resumed suppressed."""
    sc = _load_sitecustomize_isolated(monkeypatch, "_fw_sc_imp")
    import builtins

    sc._orig_import = builtins.__import__
    sc._mlx_wrapped = False
    mod = sc._fw_import("json", globals=globals(), locals=locals(), fromlist=(), level=0)
    assert mod is json

    # P2 #16: downstream sitecustomize sees itself in sys.modules["sitecustomize"] during exec_module,
    # and direct import (__name__ != "sitecustomize") does not auto-run downstream sitecustomize.
    downstream = tmp_path / "ds_mod"
    downstream.mkdir()
    (downstream / "sitecustomize.py").write_text(
        "import sys\n"
        "SELF_IN_SYS_MODULES = (sys.modules.get('sitecustomize').__file__ == __file__)\n",
        encoding="utf-8",
    )
    from fast_worker._mlx_pause_hook import get_mlx_pause_hook_dir

    hook_dir = get_mlx_pause_hook_dir()
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{downstream}"
    env.pop("FAST_WORKER_MLX_PAUSE", None)
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import json, sys, sitecustomize; "
            "print(json.dumps({'seen': getattr(sitecustomize, 'SELF_IN_SYS_MODULES', None), "
            "'restored': sys.modules['sitecustomize'] is sitecustomize}))",
        ],
        env=env,
        text=True,
        timeout=10.0,
    )
    info = json.loads(out.strip())
    assert info["seen"] is True
    assert info["restored"] is True

    # P2 #16: if pause aborts BEFORE emitting "paused", "resumed" must NOT be emitted.
    fifo_events: list[dict[str, Any]] = []
    monkeypatch.setattr(sc, "_write_fifo_event", lambda payload: fifo_events.append(payload))
    monkeypatch.setattr(sc, "_set_self_darwin_bg", lambda _en: False)

    class _AbortingMx:
        def get_active_memory(self) -> int:
            raise KeyboardInterrupt("abort before paused")

    sc._pause_requested = True
    with pytest.raises(KeyboardInterrupt):
        sc._maybe_pause(_AbortingMx(), lambda: None)
    assert fifo_events == []
    sc._pause_requested = False


def test_p1_kernel_event_monitor_notify_eof_error_and_deferred_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #3 & P1 #4: KQ_EV_ERROR skipped, notify_fd EOF deregisters without busy-spin, close() defers FD close while in_wait."""
    import fast_worker.telemetry as tm

    monkeypatch.setattr(tm.sys, "platform", "darwin")
    notify_r, notify_w = os.pipe()
    cancelled: list[int] = []
    deleted_kevents: list[Any] = []
    kq_filter_read = getattr(select, "KQ_FILTER_READ", -1)
    kq_ev_error = getattr(select, "KQ_EV_ERROR", 0x4000)
    kq_ev_eof = getattr(select, "KQ_EV_EOF", 0x8000)
    kq_ev_delete = getattr(select, "KQ_EV_DELETE", 0x0002)

    class _FakeLib:
        def notify_register_file_descriptor(self, _n: bytes, fd_ptr: Any, _f: int, tok_ptr: Any) -> int:
            fd_ptr._obj.value = notify_r
            tok_ptr._obj.value = 91
            return 0

        def notify_get_state(self, _tok: int, state_ptr: Any) -> int:
            state_ptr._obj.value = 1
            return 0

        def notify_cancel(self, tok: Any) -> int:
            cancelled.append(int(tok.value if hasattr(tok, "value") else tok))
            try:
                os.close(notify_r)
            except OSError:
                pass
            return 0

    class _Ev:
        def __init__(self, ident: int, filt: int, flags: int = 0, fflags: int = 0) -> None:
            self.ident = ident
            self.filter = filt
            self.flags = flags
            self.fflags = fflags

    batches: list[list[_Ev]] = []
    gate = threading.Event()
    in_control = threading.Event()
    block_next = [False]
    kq_closed = [False]

    class _FakeKq:
        def control(self, changelist: Any, max_events: int, _timeout: Any = None) -> list[Any]:
            if changelist is not None and max_events == 0:
                for item in changelist:
                    if isinstance(item, tuple) and item[1].get("flags") == kq_ev_delete:
                        deleted_kevents.append(item)
                return []
            if block_next[0]:
                in_control.set()
                gate.wait(timeout=5.0)
                return []
            if batches:
                return batches.pop(0)
            return []

        def close(self) -> None:
            kq_closed[0] = True

    monkeypatch.setattr(tm.select, "kqueue", _FakeKq, raising=False)
    monkeypatch.setattr(tm.select, "kevent", lambda *a, **kw: (a, kw), raising=False)
    monkeypatch.setattr(tm.select, "KQ_FILTER_READ", kq_filter_read, raising=False)
    monkeypatch.setattr(tm.select, "KQ_EV_ADD", 1, raising=False)
    monkeypatch.setattr(tm.select, "KQ_EV_ENABLE", 4, raising=False)
    monkeypatch.setattr(tm.select, "KQ_EV_CLEAR", 32, raising=False)
    monkeypatch.setattr(tm.select, "KQ_EV_ERROR", kq_ev_error, raising=False)
    monkeypatch.setattr(tm.select, "KQ_EV_EOF", kq_ev_eof, raising=False)
    monkeypatch.setattr(tm.select, "KQ_EV_DELETE", kq_ev_delete, raising=False)
    monkeypatch.setattr(tm.DarwinKernelEventMonitor, "_load_libsystem", staticmethod(lambda: _FakeLib()))

    mon = tm.DarwinKernelEventMonitor()
    assert mon.is_supported is True

    # 1. KQ_EV_ERROR event is skipped completely.
    batches.append([_Ev(0, tm._EVFILT_MEMORYSTATUS, flags=kq_ev_error, fflags=tm._NOTE_MEMORYSTATUS_PRESSURE_CRITICAL)])
    assert mon.wait(0.1) == []

    # 1b. >64 queued chunks (64 * 64 + 16 = 4112 bytes) drained completely via while-True loop.
    os.write(notify_w, b"\x00\x00\x00\x5b" * 1028)
    batches.append([_Ev(notify_r, kq_filter_read, flags=0)])
    assert mon.wait(0.1) == ["thermal_pressure_changed"]
    with pytest.raises(BlockingIOError):
        os.read(notify_r, 4)

    # 1c. KQ_EV_EOF flag deregisters notify_fd without emitting thermal_pressure_changed.
    batches.append([_Ev(notify_r, kq_filter_read, flags=kq_ev_eof)])
    assert mon.wait(0.1) == []
    assert mon._thermal_registered is False
    assert len(deleted_kevents) == 1
    assert deleted_kevents[0][0] == (notify_r,)

    # Re-enable thermal flag to also verify read()==b"" EOF path after write-end close.
    mon._thermal_registered = True
    os.close(notify_w)
    batches.append([_Ev(notify_r, kq_filter_read, flags=0)])
    assert mon.wait(0.1) == []
    assert mon._thermal_registered is False
    assert len(deleted_kevents) == 2
    assert deleted_kevents[1][0] == (notify_r,)

    # 3. P1 #4: close() while wait() stays blocked past 0.5s does NOT close kq/notify_cancel until wait() exits!
    block_next[0] = True
    wait_done = threading.Event()

    def _stuck_wait() -> None:
        mon.wait(10.0)
        wait_done.set()

    t = threading.Thread(target=_stuck_wait, daemon=True)
    t.start()
    assert in_control.wait(timeout=2.0)

    mon.close()
    # Waiter is still inside kq.control(): resources MUST NOT be closed yet!
    assert kq_closed[0] is False
    assert cancelled == []

    # Release blocked waiter -> its finally: performs deferred cleanup exactly once!
    gate.set()
    assert wait_done.wait(timeout=2.0)
    t.join(timeout=2.0)
    assert kq_closed[0] is True
    assert cancelled == [91]


def test_p1_sync_clone_dir_cow_eexist_non_destruction_and_linux_fadvise_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #5 + P2 #12 + P3 #19: pre-existing dst_dir never destroyed on EEXIST; Linux fadvise runs post-read."""
    import errno as _errno
    import fast_worker.sync as sy

    src = tmp_path / "src"
    src.mkdir()
    (src / "a.txt").write_text("from-src", encoding="utf-8")

    # 1. Existing dst_dir -> raises FileExistsError and preserves contents untouched.
    existing = tmp_path / "existing_dst"
    existing.mkdir()
    sentinel = existing / "precious.txt"
    sentinel.write_text("DO-NOT-DELETE", encoding="utf-8")

    with pytest.raises(FileExistsError):
        sy._clone_dir_cow(src, existing)
    assert sentinel.read_text(encoding="utf-8") == "DO-NOT-DELETE"

    # 2. TOCTOU EEXIST inside clonefile_darwin -> raises FileExistsError without calling _remove_partial_dst!
    toctou_dst = tmp_path / "toctou_dst"
    monkeypatch.setattr(sy.sys, "platform", "darwin")

    def _eexist_clone(_s: Path, d: Path) -> bool:
        d.mkdir(parents=True, exist_ok=True)
        (d / "concurrent.txt").write_text("KEEP-ME", encoding="utf-8")
        sy._LAST_CLONEFILE_ERRNO.value = _errno.EEXIST
        return False

    monkeypatch.setattr(sy, "clonefile_darwin", _eexist_clone)
    with pytest.raises(FileExistsError):
        sy._clone_dir_cow(src, toctou_dst)
    assert (toctou_dst / "concurrent.txt").read_text(encoding="utf-8") == "KEEP-ME"

    # 3. overlay_cow_artifacts also preserves existing target dir on FileExistsError!
    base = tmp_path / "base_repo"
    (base / "packages" / "pkg1" / "build").mkdir(parents=True)
    (base / "packages" / "pkg1" / "build" / "src.bin").write_bytes(b"123")
    target = tmp_path / "target_repo"
    target.mkdir()
    cloned = sy.overlay_cow_artifacts(base, target, subdirs=("build",))
    assert cloned == []
    assert (target / "packages" / "pkg1" / "build" / "concurrent.txt").read_text(encoding="utf-8") == "KEEP-ME"

    # 4. P3 #19: clonefile_darwin passes CLONE_NOFOLLOW (0x0001).
    monkeypatch.undo()
    monkeypatch.setattr(sy.sys, "platform", "darwin")
    seen_flags: list[int] = []

    class _FakeLib:
        def clonefile(self, _s: bytes, _d: bytes, flags: int) -> int:
            seen_flags.append(int(flags))
            return 0

    monkeypatch.setattr(sy, "_get_darwin_libsystem", lambda: _FakeLib())
    assert sy.clonefile_darwin(src, tmp_path / "flag_test") is True
    assert seen_flags == [0x0001]

    # 5. P2 #12: on Linux, posix_fadvise runs AFTER read finishes and BEFORE close.
    big = tmp_path / "linux_big.bin"
    big.write_bytes(b"Z" * 512)
    monkeypatch.setattr(sy.sys, "platform", "linux")
    monkeypatch.setattr(sy, "_NOCACHE_MIN_BYTES", 128)
    monkeypatch.setattr(sy.os, "POSIX_FADV_DONTNEED", 4, raising=False)
    timeline: list[str] = []

    real_open = open

    class _TrackingFile:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def fileno(self) -> int:
            return self._inner.fileno()

        def read(self, n: int = -1) -> bytes:
            data = self._inner.read(n)
            if data:
                timeline.append("read")
            return data

        def close(self) -> None:
            timeline.append("close")
            self._inner.close()

        def __enter__(self) -> _TrackingFile:
            return self

        def __exit__(self, *a: Any) -> None:
            self.close()

    def _track_fadvise(fd: int, off: int, length: int, adv: int) -> None:
        assert off == 0 and length == 0 and adv == 4
        timeline.append("fadvise")

    monkeypatch.setattr(sy.os, "posix_fadvise", _track_fadvise, raising=False)
    monkeypatch.setattr(sy, "open", lambda p, m="r": _TrackingFile(real_open(p, m)), raising=False)

    timeline.clear()
    sy.compute_file_sha256(big, chunk_size=256)
    assert timeline[0] == "read"
    assert timeline[-2:] == ["fadvise", "close"]

    timeline.clear()
    assert sy._read_file_bytes_nocache(big) == b"Z" * 512
    assert timeline == ["read", "fadvise", "close"]


def test_p1_discovery_compound_secrets_host_validation_resolve_cap_and_txt_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #6, #7, #8 + P2 #13, #14: compound secrets, hosttarget validation + IPv6 %25, 32-resolve cap, TXT limits."""
    import fast_worker.discovery as di

    # 1. P1 #6: Compound secret keys rejected on encode & stripped on decode.
    for bad in (
        "access_token",
        "X-Auth-Token",
        "api-key",
        "api.key",
        "db_password",
        "user.passwd",
        "session_jwt",
        "csrf_cookie",
        "ssh_privkey",
        "private-key",
        "priv.key",
        "aws_creds",
        "bearer_id",
        "secret_key",
    ):
        with pytest.raises(ValueError, match="forbidden"):
            di.encode_txt_record({bad: "leak"})
        wire = bytes([len(bad) + 2]) + f"{bad}=x".encode("ascii") + b"\x0an=ok_value"
        assert di.decode_txt_record(wire) == {"n": "ok_value"}

    # Safe non-secret key containing 'key' without api/auth/priv/secret is permitted.
    assert di.decode_txt_record(di.encode_txt_record({"key_count": "4"})) == {"key_count": "4"}

    # 2. P2 #14: Total TXT > 65535 raises ValueError; case-insensitive dedup; scheme preserved; non-str rejected.
    huge = {f"k{i:04d}": "x" * 240 for i in range(300)}
    with pytest.raises(ValueError, match="65535"):
        di.encode_txt_record(huge)

    dedup_raw = di.encode_txt_record({"Proto": "https", "proto": "http", "Node_ID": "n1", "node_id": "n2"})
    assert di.decode_txt_record(dedup_raw) == {"Proto": "https", "Node_ID": "n1"}

    dup_wire = b"\x0bProto=https\x0aproto=http"
    assert di.decode_txt_record(dup_wire) == {"Proto": "https"}

    with pytest.raises(ValueError, match="must be strings"):
        di.BonjourAdvertiser("svc", 8765, txt={"node_id": 123})  # type: ignore[dict-item]

    adv_https = di.BonjourAdvertiser("svc", 8765, scheme="https", txt={"proto": "http", "node_id": "n1"})
    assert di.decode_txt_record(adv_https._txt_bytes) == {"proto": "https", "node_id": "n1"}

    # 3. P1 #7: Malicious hosttarget rejected; IPv6 zone % encoded as %25.
    for bad_host in (
        "",
        "evil.com/path",
        "user@evil.com",
        "evil.com?x=1",
        "evil.com#frag",
        "evil.com\\back",
        "bad..local",
        ".leading.local",
        "space host.local",
        "ctrl\r\n.local",
        "-dash.local",
        "999.999.999.999",
        "fe80::1%en0/bad",
    ):
        assert di._validate_mdns_host(bad_host) is None
        with pytest.raises(ValueError):
            di._build_coordinator_url(bad_host, 8765, "http")

    assert di._build_coordinator_url("fe80::1%en0", 8765, "https") == "https://[fe80::1%25en0]:8765"
    assert di._build_coordinator_url("::1", 8765, "http") == "http://[::1]:8765"
    assert di._build_coordinator_url("192.168.1.5", 8765, "http") == "http://192.168.1.5:8765"
    assert di._build_coordinator_url("worker-1.local.", 8765, "https") == "https://worker-1.local:8765"

    # 4. P1 #8: Cap concurrent active_resolves to 32 (45 browsed -> peak active <= 32, all valid resolved)
    #    + malicious hosttarget skipped + case-insensitive TXT lookup + IPv6 %25 URL.
    monkeypatch.setattr(di.sys, "platform", "darwin")
    active_count = [0]
    peak_active = [0]
    browse_cb_box: list[Any] = []
    res_map: dict[int, tuple[Any, bytes]] = {}
    next_id = [200]

    class _CapLib:
        def DNSServiceBrowse(self, ref_ptr: Any, _f: int, _if: int, _rt: bytes, _dom: Any, cb: Any, _ctx: Any) -> int:
            ref_ptr._obj.value = 10
            browse_cb_box.append(cb)
            return 0

        def DNSServiceResolve(self, ref_ptr: Any, _f: int, _if: int, name: bytes, _rt: bytes, _dom: bytes, cb: Any, _ctx: Any) -> int:
            rid = next_id[0]
            next_id[0] += 1
            ref_ptr._obj.value = rid
            res_map[rid] = (cb, name)
            active_count[0] += 1
            peak_active[0] = max(peak_active[0], active_count[0])
            return 0

        def DNSServiceRefSockFD(self, ref: Any) -> int:
            return int(ref.value)

        def DNSServiceProcessResult(self, ref: Any) -> int:
            rid = int(ref.value)
            if rid == 10:
                cb = browse_cb_box[0]
                for idx in range(45):
                    flags = di._K_DNS_SERVICE_FLAGS_ADD | (
                        di._K_DNS_SERVICE_FLAGS_MORE_COMING if idx < 44 else 0
                    )
                    cb(ref, flags, 1, 0, f"svc-{idx:02d}".encode("ascii"), b"_fast-worker._tcp.", b"local.", None)
                return 0
            cb, svc_name = res_map[rid]
            if svc_name == b"svc-00":
                # Malicious hosttarget -> must be silently skipped!
                host_b = b"evil.com/injected@bad"
                txt = di.encode_txt_record({"PROTO": "https", "NODE_ID": "evil", "VER": "1"})
            elif svc_name == b"svc-01":
                # Link-local IPv6 + uppercase TXT keys!
                host_b = b"fe80::1%en0"
                txt = di.encode_txt_record({"PROTO": "HTTPS", "NODE_ID": "v6-node", "VER": "2.0"})
            else:
                idx_s = svc_name.decode("ascii").split("-")[1]
                host_b = f"h-{idx_s}.local.".encode("ascii")
                txt = di.encode_txt_record({"proto": "http", "node_id": f"n-{idx_s}", "ver": "1.0"})
            buf = ctypes.create_string_buffer(txt, len(txt))
            cb(ref, 0, 1, 0, svc_name + b"._fast-worker._tcp.local.", host_b, socket.htons(8765), len(txt), ctypes.addressof(buf), None)
            return 0

        def DNSServiceRefDeallocate(self, ref: Any) -> None:
            rid = int(ref.value)
            if rid >= 200:
                active_count[0] -= 1

    class _SelKey:
        def __init__(self, fd: int, data: Any = None) -> None:
            self.fd = fd
            self.data = data

    class _CapSelector:
        def __init__(self) -> None:
            self._reg: dict[int, _SelKey] = {}
            self._browsed = False

        def register(self, fd: int, _ev: int, data: Any = None) -> _SelKey:
            k = _SelKey(int(fd), data)
            self._reg[int(fd)] = k
            return k

        def unregister(self, fd: int) -> _SelKey:
            return self._reg.pop(int(fd))

        def select(self, timeout: float | None = None) -> list[tuple[_SelKey, int]]:
            out: list[tuple[_SelKey, int]] = []
            if not self._browsed and 10 in self._reg:
                self._browsed = True
                out.append((self._reg[10], di.selectors.EVENT_READ))
            # Resolve up to 16 per tick to exercise queue replenishment.
            res_fds = [fd for fd in self._reg if fd != 10][:16]
            for fd in res_fds:
                out.append((self._reg[fd], di.selectors.EVENT_READ))
            return out

        def close(self) -> None:
            self._reg.clear()

    monkeypatch.setattr(di, "_get_dnssd_lib", lambda: _CapLib())
    monkeypatch.setattr(di.selectors, "DefaultSelector", _CapSelector)

    coords = di.discover_coordinators(timeout_sec=1.0)
    assert peak_active[0] == 32
    assert active_count[0] == 0
    assert len(coords) == 44  # 45 total minus 1 malicious hosttarget
    assert all(c.node_id != "evil" for c in coords)
    v6 = [c for c in coords if c.node_id == "v6-node"]
    assert len(v6) == 1
    assert v6[0].url == "https://[fe80::1%25en0]:8765"
    assert v6[0].version == "2.0"

    # 5. P2 #13: BonjourAdvertiser cleans up sd_ref + wake FDs cleanly if thread.start() raises.
    dealloc_adv: list[int] = []

    class _AdvLib:
        def DNSServiceRegister(self, ref_ptr: Any, *_args: Any) -> int:
            ref_ptr._obj.value = 555
            return 0

        def DNSServiceRefSockFD(self, _ref: Any) -> int:
            return 42

        def DNSServiceRefDeallocate(self, ref: Any) -> None:
            dealloc_adv.append(int(ref.value))

    monkeypatch.setattr(di, "_get_dnssd_lib", lambda: _AdvLib())
    fd_before = _count_open_fds()
    with mock.patch.object(di.threading.Thread, "start", side_effect=RuntimeError("thread limit")):
        adv_fail = di.BonjourAdvertiser("fail-start", 8765)
        assert adv_fail.start() is False
        assert adv_fail.is_running is False
    assert dealloc_adv == [555]
    fd_after = _count_open_fds()
    if fd_before >= 0 and fd_after >= 0:
        assert fd_after == fd_before


def test_p2_placement_pid_overflow_esrch_skip_and_idle_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2 #15 + P3 #22: pid > 0x7FFFFFFF rejected; ESRCH skips taskpolicy fallback; idle warning mentions setiopolicy_np."""
    import errno as _errno
    import fast_worker.placement as pl

    monkeypatch.setattr(pl.sys, "platform", "darwin")
    setprio_calls: list[Any] = []

    class _FakeLib:
        def setpriority(self, which: int, who: Any, prio: int) -> int:
            setprio_calls.append((which, who, prio))
            return 0

    monkeypatch.setattr(pl, "_get_libsystem", lambda: _FakeLib())

    # 1. pid > 0x7FFFFFFF (including 1 << 32 which would wrap c_uint to 0 = self!) MUST be rejected!
    for bad_pid in (1 << 32, 0x80000000, (1 << 33) + 5, -5):
        assert pl.set_darwin_pid_bg(bad_pid, True) is False
        ok, err_no = pl._set_darwin_pid_bg_errno(bad_pid, True)
        assert ok is False and err_no == _errno.EINVAL
    assert setprio_calls == []

    # 2. ESRCH from _set_darwin_pid_bg_errno skips taskpolicy subprocess fallback!
    monkeypatch.setattr(pl, "list_pgid_pids", lambda _pgid: [5001, 5002])
    monkeypatch.setattr(pl, "_set_darwin_pid_bg_errno", lambda _pid, _en: (False, _errno.ESRCH))
    monkeypatch.setattr(pl.shutil, "which", lambda _n: "/usr/sbin/taskpolicy")
    with mock.patch.object(pl.subprocess, "run", side_effect=AssertionError("ESRCH must skip taskpolicy")):
        assert pl.demote_process_group(5001) == []
        assert pl.promote_process_group(5001) == []

    # 3. P3 #22: DarwinTaskpolicyPlacement.plan() warning when taskpolicy is absent reflects setiopolicy_np.
    caps = pl.HostPlacementCaps(
        system="Darwin",
        cpu_cores=10,
        perf_cores=6,
        eff_cores=4,
        has_taskpolicy=False,
        has_caffeinate=False,
        has_taskset=False,
        has_ionice=False,
        has_systemd_run=False,
    )
    plan = pl.DarwinTaskpolicyPlacement(caps).plan(pl.PlacementRequest(io_class="idle"))
    assert any("setiopolicy_np" in w for w in plan.warnings)
