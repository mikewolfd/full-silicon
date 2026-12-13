"""Private, agent-owned resident batch runner for vetted model templates."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import signal
import socket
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


def _runtime_files_for_modules(modules):
    """Pin source and native files, including packages loaded lazily."""
    from importlib.util import find_spec

    files = {}
    for name in modules:
        spec = find_spec(name)
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError(f"Missing runtime module for resident execution: {name}")
        for root in spec.submodule_search_locations:
            for path in Path(root).rglob("*"):
                if path.suffix in (".py", ".so", ".dylib", ".metallib"):
                    files[path] = _version(path)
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
            until = time.monotonic() + min(30.0, task["idle_sec"] + 1.0)
            reply["idle_until"] = until
        channel.sendall(json.dumps(reply).encode() + b"\n")
        del task, env, args
