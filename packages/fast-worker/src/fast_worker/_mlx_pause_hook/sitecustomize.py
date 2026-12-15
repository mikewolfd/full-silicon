"""Zero-dependency cooperative MLX pause/resume hook loaded via ``PYTHONPATH``.

Behavior:
1. Always chains to any OTHER ``sitecustomize.py`` later on ``sys.path`` first
   (temporarily removing this directory from ``sys.path`` while preserving any
   ``sys.path`` edits made by the downstream ``sitecustomize``), so user/venv
   customizations are never shadowed.
2. Only activates when ``FAST_WORKER_MLX_PAUSE == "1"``.
3. Installs lock-free ``SIGUSR1`` (pause) and ``SIGUSR2`` (resume) handlers backed
   by a plain boolean and a non-blocking ``os.pipe()`` self-pipe (ZERO locks in
   signal handlers).
4. Lazily hooks ``builtins.__import__`` until ``"mlx.core"`` is loaded with
   ``eval``, ``async_eval``, and ``synchronize``, wraps those three entry points
   passing the unwrapped ``orig_sync`` into ``_maybe_pause`` (never recursing),
   sets ``mx._fw_wrapped = True``, and immediately restores ``builtins.__import__``.
5. On pause: drains Metal command buffers, clears MLX cache, sets wired limit to 0,
   switches Darwin process QoS to ``PRIO_DARWIN_BG``, emits a ``"paused"`` JSON line
   to ``FAST_WORKER_PAUSE_FIFO`` (non-blocking), waits on the self-pipe, applies
   one-shot ``madvise(MADV_DONTNEED)`` to ``VM_MEMORY_IOACCELERATOR`` regions >= 1 MiB
   once paused >= 1.5s, and on resume restores priority, wired limit, and emits
   ``"resumed"`` JSON to the FIFO.
"""

from __future__ import annotations

import builtins
import importlib.util
import json
import os
import select
import signal
import sys
import threading
import time
from typing import Any

# ---------------------------------------------------------------------------
# 1. Chain to any downstream sitecustomize.py before doing anything else
# ---------------------------------------------------------------------------


def _chain_downstream_sitecustomize() -> None:
    try:
        this_file = os.path.realpath(__file__)
        this_dir = os.path.dirname(this_file)
    except OSError:
        return

    removed: list[tuple[int, str]] = []
    for idx in range(len(sys.path) - 1, -1, -1):
        entry = sys.path[idx]
        try:
            resolved = os.path.realpath(entry if entry else os.getcwd())
        except OSError:
            continue
        if resolved == this_dir:
            removed.append((idx, sys.path.pop(idx)))

    saved_mod = sys.modules.pop("sitecustomize", None)
    try:
        try:
            spec = importlib.util.find_spec("sitecustomize")
        except Exception:
            spec = None

        if (
            spec is not None
            and spec.origin
            and os.path.realpath(spec.origin) != this_file
            and spec.loader is not None
        ):
            try:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["sitecustomize"] = mod
                spec.loader.exec_module(mod)
                g = globals()
                for attr_name, attr_val in vars(mod).items():
                    if not attr_name.startswith("_") and attr_name not in g:
                        g[attr_name] = attr_val
            except Exception:
                pass
    finally:
        if saved_mod is not None:
            sys.modules["sitecustomize"] = saved_mod
        else:
            sys.modules.pop("sitecustomize", None)
        for idx, entry in reversed(removed):
            if entry not in sys.path:
                sys.path.insert(min(idx, len(sys.path)), entry)


if __name__ == "sitecustomize":
    _chain_downstream_sitecustomize()

# ---------------------------------------------------------------------------
# 2. Cooperative MLX pause hook (only active when FAST_WORKER_MLX_PAUSE == "1")
# ---------------------------------------------------------------------------

_PRIO_DARWIN_PROCESS: int = 4
_PRIO_DARWIN_BG: int = 0x1000
_VM_REGION_EXTENDED_INFO: int = 13
_VM_REGION_EXTENDED_INFO_COUNT: int = 9  # 36 bytes / 4
_VM_MEMORY_IOACCELERATOR: int = 100
_MADV_DONTNEED: int = 4
_MADVISE_MIN_REGION_BYTES: int = 1024 * 1024
_MADVISE_DELAY_SEC: float = 1.5
_MIB: float = 1024.0 * 1024.0

_pause_requested: bool = False
_tls = threading.local()
_pause_lock = threading.Lock()
_mlx_wrapped: bool = False
_wake_r: int = -1
_wake_w: int = -1
_orig_import: Any = None
_wrap_lock = threading.Lock()
_darwin_lib_lock = threading.Lock()
_darwin_lib_loaded: bool = False
_darwin_lib: Any = None
_vm_region_struct_cls: Any = None


def _get_darwin_libsystem() -> Any:
    """Lazy-load Darwin ``libSystem.B.dylib`` only when pause actually executes."""
    global _darwin_lib_loaded, _darwin_lib, _vm_region_struct_cls
    if sys.platform != "darwin":
        return None
    if _darwin_lib_loaded:
        return _darwin_lib
    with _darwin_lib_lock:
        if not _darwin_lib_loaded:
            try:
                import ctypes

                class _VmRegionExtendedInfo(ctypes.Structure):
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

                _vm_region_struct_cls = _VmRegionExtendedInfo
                lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
                if hasattr(lib, "setpriority"):
                    lib.setpriority.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.c_int]
                    lib.setpriority.restype = ctypes.c_int
                if hasattr(lib, "mach_task_self"):
                    lib.mach_task_self.argtypes = []
                    lib.mach_task_self.restype = ctypes.c_uint32
                if hasattr(lib, "mach_port_deallocate"):
                    lib.mach_port_deallocate.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
                    lib.mach_port_deallocate.restype = ctypes.c_int32
                if hasattr(lib, "mach_vm_region"):
                    lib.mach_vm_region.argtypes = [
                        ctypes.c_uint32,
                        ctypes.POINTER(ctypes.c_uint64),
                        ctypes.POINTER(ctypes.c_uint64),
                        ctypes.c_int32,
                        ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_uint32),
                        ctypes.POINTER(ctypes.c_uint32),
                    ]
                    lib.mach_vm_region.restype = ctypes.c_int32
                if hasattr(lib, "madvise"):
                    lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                    lib.madvise.restype = ctypes.c_int
                _darwin_lib = lib
            except OSError:
                _darwin_lib = None
            _darwin_lib_loaded = True
    return _darwin_lib


def _set_self_darwin_bg(enabled: bool) -> bool:
    if sys.platform != "darwin":
        return False
    lib = _get_darwin_libsystem()
    if lib is None or not hasattr(lib, "setpriority"):
        return False
    try:
        return int(lib.setpriority(_PRIO_DARWIN_PROCESS, 0, _PRIO_DARWIN_BG if enabled else 0)) == 0
    except Exception:
        return False


def _madvise_ioaccelerator_regions() -> tuple[int, int]:
    """Scan Darwin VM map for ``VM_MEMORY_IOACCELERATOR`` regions >= 1 MiB and advise ``MADV_DONTNEED``."""
    if sys.platform != "darwin":
        return 0, 0
    lib = _get_darwin_libsystem()
    if (
        lib is None
        or _vm_region_struct_cls is None
        or not hasattr(lib, "mach_task_self")
        or not hasattr(lib, "mach_vm_region")
        or not hasattr(lib, "madvise")
    ):
        return 0, 0

    import ctypes

    regions_advised = 0
    bytes_advised = 0
    try:
        task = lib.mach_task_self()
        addr = ctypes.c_uint64(0)
        size = ctypes.c_uint64(0)
        info = _vm_region_struct_cls()
        obj = ctypes.c_uint32(0)
        has_dealloc = hasattr(lib, "mach_port_deallocate")

        while True:
            cnt = ctypes.c_uint32(_VM_REGION_EXTENDED_INFO_COUNT)
            obj.value = 0
            kr = int(
                lib.mach_vm_region(
                    task,
                    ctypes.byref(addr),
                    ctypes.byref(size),
                    _VM_REGION_EXTENDED_INFO,
                    ctypes.byref(info),
                    ctypes.byref(cnt),
                    ctypes.byref(obj),
                )
            )
            if obj.value and has_dealloc:
                try:
                    lib.mach_port_deallocate(task, obj.value)
                except Exception:
                    pass
            if kr != 0 or size.value == 0:
                break
            region_addr = int(addr.value)
            region_size = int(size.value)
            if (
                int(info.user_tag) == _VM_MEMORY_IOACCELERATOR
                and region_size >= _MADVISE_MIN_REGION_BYTES
            ):
                rc = int(
                    lib.madvise(
                        ctypes.c_void_p(region_addr),
                        ctypes.c_size_t(region_size),
                        _MADV_DONTNEED,
                    )
                )
                if rc == 0:
                    regions_advised += 1
                    bytes_advised += region_size
            next_addr = region_addr + region_size
            if next_addr <= region_addr or next_addr >= (1 << 64):
                break
            addr.value = next_addr
    except Exception:
        pass
    return regions_advised, bytes_advised


def _write_fifo_event(payload: dict[str, Any]) -> None:
    """Best-effort non-blocking JSON line write to ``FAST_WORKER_PAUSE_FIFO``."""
    fifo_path = os.environ.get("FAST_WORKER_PAUSE_FIFO")
    if not fifo_path:
        return
    line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_APPEND"):
        flags |= os.O_APPEND
    fd = -1
    try:
        fd = os.open(fifo_path, flags)
        os.write(fd, line)
    except OSError:
        pass
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _read_mlx_mem_bytes(mx: Any, method_name: str) -> int:
    fn = getattr(mx, method_name, None)
    if fn is None:
        metal = getattr(mx, "metal", None)
        if metal is not None:
            fn = getattr(metal, method_name, None)
    if fn is None:
        return 0
    try:
        return int(fn())
    except Exception:
        return 0


def _call_mlx_clear_cache(mx: Any) -> None:
    fn = getattr(mx, "clear_cache", None)
    if fn is None:
        metal = getattr(mx, "metal", None)
        if metal is not None:
            fn = getattr(metal, "clear_cache", None)
    if fn is not None:
        try:
            fn()
        except Exception:
            pass


def _call_mlx_set_wired_limit(mx: Any, limit_bytes: int) -> int | None:
    fn = getattr(mx, "set_wired_limit", None)
    if fn is None:
        metal = getattr(mx, "metal", None)
        if metal is not None:
            fn = getattr(metal, "set_wired_limit", None)
    if fn is None:
        return None
    try:
        prev = fn(int(limit_bytes))
        return None if prev is None else int(prev)
    except Exception:
        return None


def _drain_wake_pipe() -> None:
    rfd = _wake_r
    if rfd < 0:
        return
    for _ in range(32):
        try:
            chunk = os.read(rfd, 64)
            if not chunk:
                break
        except BlockingIOError:
            break
        except OSError:
            break


def _handle_sigusr1(_signum: int, _frame: Any) -> None:
    # Lock-free async-signal-safe pause flag.
    global _pause_requested
    _pause_requested = True


def _handle_sigusr2(_signum: int, _frame: Any) -> None:
    # Lock-free async-signal-safe resume flag + non-blocking self-pipe wakeup.
    global _pause_requested
    _pause_requested = False
    wfd = _wake_w
    if wfd >= 0:
        try:
            os.write(wfd, b"\x01")
        except OSError:
            pass


def _maybe_pause(mx: Any, orig_sync: Any) -> None:
    """Cooperatively drain Metal, release wired memory, and sleep until ``SIGUSR2``."""
    if not _pause_requested or getattr(_tls, "reentrant", False):
        return
    # Acquire _pause_lock in a short-timeout loop so:
    # (a) non-leader threads block while paused and while the leader restores wired_limit/QoS,
    # (b) only a single leader drains/clears/captures/restores wired_limit & emits FIFO events,
    # (c) if the main thread waits on a non-main leader, 50 ms timeouts allow CPython to
    #     deliver SIGUSR2 on the main thread without deadlocking.
    while not _pause_lock.acquire(timeout=0.05):
        pass
    try:
        if not _pause_requested:
            return
        _tls.reentrant = True
        prev_wired: int | None = None
        bg_applied = False
        emitted_paused = False
        pause_started = time.monotonic()
        madvise_done = False
        madvise_regions = 0
        madvise_bytes = 0
        try:
            # 1. Drain all in-flight Metal command buffers via unwrapped orig_sync.
            t_drain = time.monotonic()
            try:
                orig_sync()
            except Exception:
                pass
            drain_ms = round((time.monotonic() - t_drain) * 1000.0, 3)

            # 2. Measure memory before, clear MLX cache, release wired limit.
            active_before = _read_mlx_mem_bytes(mx, "get_active_memory")
            cache_before = _read_mlx_mem_bytes(mx, "get_cache_memory")
            _call_mlx_clear_cache(mx)
            prev_wired = _call_mlx_set_wired_limit(mx, 0)
            active_after = _read_mlx_mem_bytes(mx, "get_active_memory")
            cache_after = _read_mlx_mem_bytes(mx, "get_cache_memory")

            # 3. Demote current process to Darwin BG QoS while paused.
            bg_applied = _set_self_darwin_bg(True)

            # 4. Emit "paused" JSON telemetry line to FIFO.
            prev_wired_mib = round(float(prev_wired) / _MIB, 3) if prev_wired is not None else 0.0
            _write_fifo_event(
                {
                    "event": "paused",
                    "pid": os.getpid(),
                    "drain_ms": drain_ms,
                    "active_before_mib": round(float(active_before) / _MIB, 3),
                    "cache_before_mib": round(float(cache_before) / _MIB, 3),
                    "active_after_mib": round(float(active_after) / _MIB, 3),
                    "cache_after_mib": round(float(cache_after) / _MIB, 3),
                    "prev_wired_mib": prev_wired_mib,
                }
            )
            emitted_paused = True

            # 5. Wait on self-pipe until SIGUSR2 clears _pause_requested; after 1.5s advise
            #    IOAccelerator regions MADV_DONTNEED once so XNU moves them to Inactive.
            pause_started = time.monotonic()
            while _pause_requested:
                if not madvise_done and (time.monotonic() - pause_started) >= _MADVISE_DELAY_SEC:
                    madvise_done = True
                    madvise_regions, madvise_bytes = _madvise_ioaccelerator_regions()
                rfd = _wake_r
                if rfd >= 0:
                    try:
                        readable, _, _ = select.select([rfd], [], [], 0.1)
                        if rfd in readable:
                            _drain_wake_pipe()
                    except InterruptedError:
                        continue
                    except (OSError, ValueError):
                        time.sleep(0.05)
                else:
                    time.sleep(0.05)
            _drain_wake_pipe()
        finally:
            # 6. Restore Darwin priority, MLX wired limit, and emit "resumed" JSON line if paused.
            if bg_applied:
                _set_self_darwin_bg(False)
            if prev_wired is not None:
                _call_mlx_set_wired_limit(mx, prev_wired)
            if emitted_paused:
                paused_ms = round((time.monotonic() - pause_started) * 1000.0, 3)
                prev_wired_mib = (
                    round(float(prev_wired) / _MIB, 3) if prev_wired is not None else 0.0
                )
                _write_fifo_event(
                    {
                        "event": "resumed",
                        "pid": os.getpid(),
                        "paused_ms": paused_ms,
                        "madvise_applied": madvise_done,
                        "madvise_regions": madvise_regions,
                        "madvise_bytes": madvise_bytes,
                        "prev_wired_mib": prev_wired_mib,
                    }
                )
            _tls.reentrant = False
    finally:
        _pause_lock.release()


def _copy_fn_meta(wrapper: Any, orig: Any) -> Any:
    for attr in ("__name__", "__qualname__", "__doc__"):
        try:
            val = getattr(orig, attr, None)
            if val is not None:
                setattr(wrapper, attr, val)
        except Exception:
            pass
    return wrapper


def _wrap_mlx_core(mx: Any) -> None:
    global _orig_import, _mlx_wrapped
    with _wrap_lock:
        if getattr(mx, "_fw_wrapped", False):
            _mlx_wrapped = True
            if _orig_import is not None and builtins.__import__ is _fw_import:
                builtins.__import__ = _orig_import
            return

        orig_eval = mx.eval
        orig_async_eval = getattr(mx, "async_eval", None)
        orig_sync = mx.synchronize

        def _wrapped_eval(*args: Any, **kwargs: Any) -> Any:
            if _pause_requested:
                _maybe_pause(mx, orig_sync)
            res = orig_eval(*args, **kwargs)
            if _pause_requested:
                _maybe_pause(mx, orig_sync)
            return res

        def _wrapped_synchronize(*args: Any, **kwargs: Any) -> Any:
            if _pause_requested:
                _maybe_pause(mx, orig_sync)
            res = orig_sync(*args, **kwargs)
            if _pause_requested:
                _maybe_pause(mx, orig_sync)
            return res

        mx.eval = _copy_fn_meta(_wrapped_eval, orig_eval)
        if callable(orig_async_eval):
            def _wrapped_async_eval(*args: Any, **kwargs: Any) -> Any:
                if _pause_requested:
                    _maybe_pause(mx, orig_sync)
                res = orig_async_eval(*args, **kwargs)
                if _pause_requested:
                    _maybe_pause(mx, orig_sync)
                return res

            mx.async_eval = _copy_fn_meta(_wrapped_async_eval, orig_async_eval)
        mx.synchronize = _copy_fn_meta(_wrapped_synchronize, orig_sync)
        mx._fw_wrapped = True
        _mlx_wrapped = True

        if _orig_import is not None and builtins.__import__ is _fw_import:
            builtins.__import__ = _orig_import


def _fw_import(
    name: str,
    globals: Any = None,
    locals: Any = None,
    fromlist: Any = (),
    level: int = 0,
) -> Any:
    mod = _orig_import(name, globals, locals, fromlist, level)
    if _mlx_wrapped:
        return mod
    mx = sys.modules.get("mlx.core")
    if mx is not None and hasattr(mx, "eval") and hasattr(mx, "synchronize"):
        _wrap_mlx_core(mx)
    return mod


def _activate_mlx_pause_hook() -> None:
    global _wake_r, _wake_w, _orig_import
    if os.environ.get("FAST_WORKER_MLX_PAUSE") != "1":
        return

    try:
        rfd, wfd = os.pipe()
        os.set_blocking(rfd, False)
        os.set_blocking(wfd, False)
        _wake_r = rfd
        _wake_w = wfd
    except OSError:
        _wake_r = -1
        _wake_w = -1

    sigusr1_armed = False
    if hasattr(signal, "SIGUSR1"):
        try:
            signal.signal(signal.SIGUSR1, _handle_sigusr1)
            sigusr1_armed = True
        except (OSError, ValueError):
            pass
    if hasattr(signal, "SIGUSR2"):
        try:
            signal.signal(signal.SIGUSR2, _handle_sigusr2)
        except (OSError, ValueError):
            pass

    mx = sys.modules.get("mlx.core")
    if mx is not None and hasattr(mx, "eval") and hasattr(mx, "synchronize"):
        _wrap_mlx_core(mx)
    else:
        _orig_import = builtins.__import__
        builtins.__import__ = _fw_import

    if sigusr1_armed:
        _write_fifo_event({"event": "ready", "pid": os.getpid()})


_activate_mlx_pause_hook()
