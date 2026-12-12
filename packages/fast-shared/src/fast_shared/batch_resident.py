"""Private, agent-owned Gemma batch runner. No public socket or prompt cache."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import signal
import socket
import threading
import time

GEMMA = "fast_gemma4.engine:FastGemma4Engine"


def reset(engine):
    """A failed reset discards the process before any further claim."""
    if engine.prefix_disk_store is not None:
        raise ValueError("Resident execution forbids a disk cache")
    engine.clear_prefix_cache()
    engine.clear_session_drafters()
    engine._grammar_cache.clear()
    cache = getattr(getattr(engine.model, "remapper", None), "_fallback_cache", None)
    if cache is not None:
        cache.clear()
    engine._last_prefix_stats = {"hit": False, "reused_tokens": 0, "l_sys": 0}
    stats = engine.prefix_tree_stats()
    if (any(stats[k] for k in ("bytes_held", "snapshot_count", "node_count", "seen_first_chunks",
                                    "header_bytes_held", "header_entries"))
            or engine._session_drafters or engine._ephemeral_suffix_drafter is not None
            or engine._ane_workers or engine._ane_rings or engine._b1_slot_cache_buf is not None):
        raise RuntimeError("Resident engine retained request state")


class Model:
    def __init__(self):
        self.engine = self.stamp = None
        self.load_sec = self.generation_sec = 0.0

    def acquire(self, factory, kwargs, stamp):
        from .batch_identity import load_engine
        if not stamp or kwargs.get("prefix_disk_dir"):
            raise ValueError("Missing private model identity")
        if self.engine is None:
            start = time.monotonic()
            self.engine = load_engine(factory, kwargs, stamp)
            # Tokenizers' BPE memoization also holds prompt fragments.
            tokenizer = self.engine.tokenizer.backend.model
            tokenizer._resize_cache(0)
            tokenizer._clear_cache()
            self.kwargs = kwargs
            self.stamp = stamp
            self.load_sec = time.monotonic() - start
        elif stamp != self.stamp:
            raise ValueError("Resident model changed")
        else:
            self.load_sec = 0.0
        return self.engine


def _version(path):
    stat = os.stat(path)
    return stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def _runtime_files():
    """Pin source and native files, including packages loaded lazily."""
    from importlib.util import find_spec

    files = {}
    for name in ("fast_worker", "fast_shared", "fast_gemma4", "mlx", "tokenizers"):
        spec = find_spec(name)
        for root in spec.submodule_search_locations:
            for path in Path(root).rglob("*"):
                if path.suffix in (".py", ".so", ".dylib", ".metallib"):
                    files[path] = _version(path)
    return files


def _verify_runtime(runtime):
    if _runtime_files() != runtime:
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
    runtime = _runtime_files()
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
            if (runtime != _runtime_files()
                    or model_proof(GEMMA, model.kwargs, content=False)[1] != model.stamp):
                # No input opened or execution marker created for this claim.
                # Even a byte-identical restore needs fresh memory mappings.
                channel.sendall(json.dumps({"job_id": job, "fence": int(env["FAST_WORKER_FENCING_TOKEN"]),
                                            "reload": True}).encode() + b"\n")
                return 0
        execute(Path(args[2]), Path(args[4]), grouped=args[0] == "--run-batch-group", verified=True,
                resident=model)
        reply = {"job_id": job, "fence": int(env["FAST_WORKER_FENCING_TOKEN"]), "reused": reused,
                 "load_sec": model.load_sec, "generation_sec": model.generation_sec}
        _verify_runtime(runtime)
        with guard:
            if time.monotonic() >= until:
                abort()
            idle = True
            # Bound idle time even if the agent stops servicing its timer.
            until = time.monotonic() + min(30.0, task["idle_sec"] + 1.0)
            reply["idle_until"] = until
        channel.sendall(json.dumps(reply).encode() + b"\n")
        del task, env, args
