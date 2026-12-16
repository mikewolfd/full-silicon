"""Private, agent-owned resident batch runner for vetted model templates."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import signal
import socket
import stat
import threading
import time

from .batch_templates import (
    DEFAULT_TEMPLATE,
    WorkerTemplate,
    disable_tokenizer_cache,
    native_runtime_paths,
    reset_engine,
    resolve_template,
)

GEMMA = DEFAULT_TEMPLATE.factory
# `fast_shared/__init__` eagerly imports `tokenizers` before `serve()` begins,
# so pin it at resident startup alongside core runtime packages.
_CORE_RUNTIME_MODULES = ("fast_worker", "fast_shared", "mlx", "tokenizers")
_RUNTIME_FILE_SUFFIXES = frozenset({".py", ".so", ".dylib", ".metallib"})
_MAX_RESIDENT_IDLE_SEC = 600.0
_MAX_RUNTIME_ROOT_CACHE_ENTRIES = 256
_RUNTIME_ROOT_CACHE_LOCK = threading.Lock()
# Maps (raw_root, real_root) -> (sorted (dirpath, ino, mtime_ns, ctime_ns, nlink) stamps, sorted file Paths).
# Caches directory enumeration only; each call still stats the discovered runtime files so in-place
# edits (which leave the parent directory's mtime_ns unchanged on POSIX) are always detected.
_RUNTIME_ROOT_CACHE: dict[
    tuple[str, str],
    tuple[tuple[tuple[str, int, int, int, int], ...], tuple[Path, ...]],
] = {}


def reset(engine, template: WorkerTemplate | str | None = None):
    """A failed reset discards the process before any further claim."""
    tmpl = resolve_template(template) or DEFAULT_TEMPLATE
    reset_engine(engine, tmpl)


class Model:
    def __init__(self):
        self.engine = self.stamp = self.template = self.factory_spec = self.kwargs = self.runtime = None
        self.load_sec = self.generation_sec = 0.0

    def pin_runtime(self, template: WorkerTemplate | str | None = None):
        tmpl = resolve_template(template) or DEFAULT_TEMPLATE
        if self.runtime is None:
            self.runtime = _runtime_files(tmpl)
            self.template = tmpl
        elif self.template is not None and tmpl.factory != self.template.factory:
            raise ValueError("Resident model changed")
        return self.runtime

    def acquire(self, factory, kwargs, stamp, *, template: WorkerTemplate | str | None = None):
        from .batch_identity import load_engine
        tmpl = resolve_template(template) or DEFAULT_TEMPLATE
        if not stamp or kwargs.get("prefix_disk_dir") or not tmpl.supports_resident:
            raise ValueError("Missing private model identity")
        if self.template is not None and tmpl.factory != self.template.factory:
            raise ValueError("Resident model changed")
        if self.engine is None:
            start = time.monotonic()
            self.engine = load_engine(factory, kwargs, stamp)
            # Tokenizers' BPE/Unigram memoization can hold prompt fragments.
            disable_tokenizer_cache(self.engine, tmpl)
            self.template = tmpl
            self.factory_spec = tmpl.factory
            self.kwargs = kwargs
            self.stamp = stamp
            self.load_sec = time.monotonic() - start
        elif stamp != self.stamp or tmpl.factory != self.factory_spec:
            raise ValueError("Resident model changed")
        else:
            self.load_sec = 0.0
        return self.engine


def _version(path):
    stat = os.stat(path)
    return stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def _clear_runtime_files_cache() -> None:
    """Clear the cached runtime-file directory enumeration (used by tests)."""
    with _RUNTIME_ROOT_CACHE_LOCK:
        _RUNTIME_ROOT_CACHE.clear()


def _scan_runtime_root(
    root_path: Path,
) -> tuple[tuple[tuple[str, int, int, int, int], ...], tuple[Path, ...]]:
    """Enumerate runtime files under ``root_path`` and collect directory metadata stamps.

    Calls ``os.stat(dirpath)`` strictly before opening ``os.scandir(dirpath)`` so an entry
    added concurrently during enumeration cannot be omitted while caching the newer stamp.
    """
    dirs: list[tuple[str, int, int, int, int]] = []
    paths: list[Path] = []
    stack: list[str] = [os.fspath(root_path)]
    while stack:
        dirpath = stack.pop()
        try:
            dst = os.stat(dirpath)
        except OSError:
            continue
        if not stat.S_ISDIR(dst.st_mode):
            continue
        dir_p = Path(dirpath)
        try:
            with os.scandir(dirpath) as it:
                for entry in it:
                    name = entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            # Skip bytecode cache dirs so lazy .pyc writes do not invalidate the cache.
                            if name != "__pycache__":
                                stack.append(entry.path)
                            continue
                        if entry.is_dir(follow_symlinks=True):
                            continue
                    except OSError:
                        continue
                    if os.path.splitext(name)[1] in _RUNTIME_FILE_SUFFIXES:
                        paths.append(dir_p / name)
        except OSError:
            continue
        dirs.append((dirpath, dst.st_ino, dst.st_mtime_ns, dst.st_ctime_ns, dst.st_nlink))
    dirs.sort()
    paths.sort()
    return tuple(dirs), tuple(paths)


def _cached_runtime_root_versions(root: str | os.PathLike[str]) -> dict[Path, tuple[int, int, int, int]]:
    raw_root = os.fspath(root)
    real_root = os.path.realpath(raw_root)
    cache_key = (raw_root, real_root)
    with _RUNTIME_ROOT_CACHE_LOCK:
        cached = _RUNTIME_ROOT_CACHE.get(cache_key)
    if cached is not None:
        dir_stamps, file_paths = cached
        valid = True
        for dirpath, ino, mtime_ns, ctime_ns, nlink in dir_stamps:
            try:
                dst = os.stat(dirpath)
            except OSError:
                valid = False
                break
            if (dst.st_ino, dst.st_mtime_ns, dst.st_ctime_ns, dst.st_nlink) != (
                ino,
                mtime_ns,
                ctime_ns,
                nlink,
            ):
                valid = False
                break
        if valid:
            versions: dict[Path, tuple[int, int, int, int]] = {}
            try:
                for path in file_paths:
                    versions[path] = _version(path)
                return versions
            except OSError:
                pass

    dir_stamps, file_paths = _scan_runtime_root(Path(raw_root))
    versions = {}
    for path in file_paths:
        try:
            versions[path] = _version(path)
        except OSError:
            continue
    if dir_stamps:
        with _RUNTIME_ROOT_CACHE_LOCK:
            if len(_RUNTIME_ROOT_CACHE) >= _MAX_RUNTIME_ROOT_CACHE_ENTRIES:
                _RUNTIME_ROOT_CACHE.clear()
            _RUNTIME_ROOT_CACHE[cache_key] = (dir_stamps, file_paths)
    return versions


def _runtime_files_for_modules(modules):
    """Pin source and native files, including packages loaded lazily."""
    from importlib.util import find_spec

    files = {}
    for name in modules:
        spec = find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError(f"Missing runtime module for resident execution: {name}")
        for root in spec.submodule_search_locations:
            files.update(_cached_runtime_root_versions(root))
    return files


def _runtime_files(template: WorkerTemplate | str | None = None):
    """Pin source and native files (including native runner dylibs) for one worker template."""
    tmpl = resolve_template(template) or DEFAULT_TEMPLATE
    files = _runtime_files_for_modules(tmpl.resident_runtime_modules)
    for _, path in native_runtime_paths(tmpl):
        files[path] = _version(path)
    return files


def _verify_runtime(runtime, template: WorkerTemplate | str | None = None):
    if _runtime_files(template) != runtime:
        raise RuntimeError("Runtime changed during resident execution")


def serve(fd, key, execute):
    """Read only from the socketpair inherited directly from the agent."""
    from fast_worker.legacy_lock import GPU_LOCK_HELD_PATH_ENV, verified_gpu_reservation

    channel = socket.socket(fileno=fd)
    channel.set_inheritable(False)
    if os.getpid() != os.getpgrp() or os.getsid(0) != os.getpid():
        raise RuntimeError("Resident must own its process group")
    if not verified_gpu_reservation(os.environ[GPU_LOCK_HELD_PATH_ENV]):
        raise RuntimeError("Missing initial GPU reservation")
    parent = os.getppid()
    tasks = queue.Queue(maxsize=1)
    until = time.monotonic() + 10.0
    idle = True
    guard = threading.Lock()

    def abort():
        os.killpg(os.getpgrp(), signal.SIGKILL)

    def receive():
        nonlocal until, idle
        try:
            with channel.makefile("rb") as pipe:
                for line in pipe:
                    msg = json.loads(line)
                    with guard:
                        if time.monotonic() >= until:
                            break
                        if "args" in msg:
                            if not idle:
                                break
                            idle = False
                            until = msg["until"]
                            tasks.put_nowait(msg)
                        elif not idle:
                            until = msg["until"]
        finally:
            abort()  # Agent exited, even if the inference thread is still busy.

    def watch():
        while True:
            with guard:
                expired = time.monotonic() >= until
            if os.getppid() != parent or expired:
                abort()
            time.sleep(0.05)

    threading.Thread(target=receive, daemon=True).start()
    threading.Thread(target=watch, daemon=True).start()
    model = Model()
    core_runtime = _runtime_files_for_modules(_CORE_RUNTIME_MODULES)
    while True:
        task = tasks.get()
        env = task["env"]
        args = task["args"]
        if args[-1] != "--resident-key=" + key or env["FAST_WORKER_FIRST_ATTEMPT"] != "1":
            raise RuntimeError("Wrong resident scope")
        os.environ.pop("FAST_WORKER_TIMEOUT_SEC", None)
        os.environ.update(env)
        job = env["FAST_WORKER_JOB_ID"]
        if verified_gpu_reservation(os.environ[GPU_LOCK_HELD_PATH_ENV]) != (job, env["FAST_WORKER_NODE_ID"]):
            raise RuntimeError("Unverified resident reservation")
        if time.monotonic() >= until:
            raise TimeoutError("Expired worker lease")
        reused = model.engine is not None
        if reused:
            from .batch_identity import model_proof
            if (core_runtime != _runtime_files_for_modules(_CORE_RUNTIME_MODULES)
                    or model.runtime != _runtime_files(model.template)
                    or model_proof(model.factory_spec, model.kwargs, content=False)[1] != model.stamp):
                # No input opened or execution marker created for this claim.
                # Even a byte-identical restore needs fresh memory mappings.
                channel.sendall(json.dumps({"job_id": job, "fence": int(env["FAST_WORKER_FENCING_TOKEN"]),
                                            "reload": True}).encode() + b"\n")
                return 0
        execute(Path(args[2]), Path(args[4]), grouped=args[0] == "--run-batch-group", verified=True,
                resident=model)
        reply = {"job_id": job, "fence": int(env["FAST_WORKER_FENCING_TOKEN"]), "reused": reused,
                 "load_sec": model.load_sec, "generation_sec": model.generation_sec}
        if core_runtime != _runtime_files_for_modules(_CORE_RUNTIME_MODULES):
            raise RuntimeError("Runtime changed during resident execution")
        if model.runtime is None or model.template is None:
            raise RuntimeError("Missing resident runtime baseline")
        _verify_runtime(model.runtime, model.template)
        with guard:
            if time.monotonic() >= until:
                abort()
            idle = True
            # Bound idle time even if the agent stops servicing its timer.
            until = time.monotonic() + min(_MAX_RESIDENT_IDLE_SEC, task["idle_sec"] + 1.0)
            reply["idle_until"] = until
        channel.sendall(json.dumps(reply).encode() + b"\n")
        del task, env, args
