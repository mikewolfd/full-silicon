"""fs-xwhv: mmap/FD acquisition and teardown that survive ``KeyboardInterrupt`` and ``BufferError``.

Every reader is opened on a real file. Faults are injected the way they happen in production: a
``KeyboardInterrupt`` (via ``sys.setprofile`` with both ``_thread.interrupt_main()`` and direct
injection) landing at acquisition boundaries (``c_call``/``c_return``/``call``/``return``) and
before/after every teardown step, or a real external buffer export pinning a mapping. The
process-wide open-descriptor set must return to its isolated pre-open baseline with zero leaked fds
across consecutive interruptions, retries must never close a freed-and-reused descriptor number,
and garbage collection must reclaim anything abandoned. Pure CPU, numpy only.
"""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import errno
import fcntl
import gc
import json
import mmap
import os
from pathlib import Path
import platform
import struct
import sys
import _thread
from typing import Any

import numpy as np
import pytest

from fast_search import bm25_wire, hybrid
from fast_search.bm25_wire import FSBM2Index, open_regular_file_nofollow, pack_bm25_wire
from fast_search.codecs import adaptive_rescore as ar
from fast_search.hybrid import MmapTextStore
from fast_search.ivf import IVFMaxSimIndex, IVFPQ4DIndex
from fast_search.range_bundle import RangeBundleReader, pack_range_bundle
from fast_search.seekable_text import SeekableTextStore, pack_seekable_text_split, pack_seekable_text_store
from fast_search.sparse import build_sparse_index
from fast_search.sparse_v2 import SparseIndexV2, pack_sparse_v2_from_index
from fast_search.vpack import VPackV3Index, write_vpack_v3

_N = 160
_TEXTS = [f"doc {i} alpha beta gamma-{i % 7} delta epsilon needle_{i % 11}" for i in range(_N)]


def _open_fds() -> set[int]:
    root = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
    fds = set()
    for name in os.listdir(root):
        try:
            os.fstat(int(name))
        except OSError:  # the descriptor listdir used, already closed
            continue
        fds.add(int(name))
    return fds


def _baseline_fds() -> set[int]:
    """Snapshot open descriptors after GC so abandoned handles from prior tests do not skew baselines."""
    gc.collect()
    return _open_fds()


def _leaked(before: set[int]) -> set[int]:
    gc.collect()
    return _open_fds() - before


def _fd_inode(fd: int) -> tuple[int, int]:
    st = os.fstat(fd)
    return (st.st_dev, st.st_ino)


class _InterruptAtStep:
    """``sys.setprofile`` hook raising ``KeyboardInterrupt`` at the ``n``-th teardown step.

    A step is a C-level ``close``/``release``/``__exit__`` call (``os.close``, file, ``mmap``,
    ``memoryview``, ``with`` exits) or a Python-level ``close``/``release_views`` call. ``when="pre"``
    interrupts just before the step runs, ``"post"`` just after it returns, like a Ctrl-C landing
    there. ``n=-1`` only counts steps; ``only`` restricts counting to one step name.
    """

    _C_STEPS = frozenset({"close", "release", "__exit__"})
    _PY_STEPS = frozenset({"close", "release_views"})

    def __init__(self, when: str, n: int = -1, only: str | None = None) -> None:
        self.events = ("c_call", "call") if when == "pre" else ("c_return", "return")
        self.n, self.only, self.seen, self.fired = n, only, 0, False

    def __call__(self, frame: Any, event: str, arg: Any) -> None:
        if self.fired or event not in self.events:
            return
        is_c = event.startswith("c_")
        name = getattr(arg, "__name__", "") if is_c else frame.f_code.co_name
        if name not in (self._C_STEPS if is_c else self._PY_STEPS) or (self.only and name != self.only):
            return
        if self.seen == self.n:
            self.fired = True
            sys.setprofile(None)
            raise KeyboardInterrupt(f"injected at {event} {name}")
        self.seen += 1


def _run_with(hook: _InterruptAtStep, fn: Callable[[], object]) -> None:
    sys.setprofile(hook)
    try:
        fn()
    except KeyboardInterrupt:
        if not hook.fired:
            raise
    finally:
        sys.setprofile(None)


def _record_profile_events(fn: Callable[[], Any], *, events_filter: frozenset[str] | None = None) -> list[tuple[str, str]]:
    """Record non-profiler ``(event, name)`` pairs emitted while executing ``fn``."""
    recorded: list[tuple[str, str]] = []

    def tracer(frame: Any, event: str, arg: Any) -> None:
        name = getattr(arg, "__name__", None) or frame.f_code.co_name
        if name == "setprofile":
            return
        # Skip non-reentrant cache-lock __exit__ so negative-control runs against unpatched trees
        # reach acquisition fault injection instead of self-deadlocking on module-level _LIB_LOCK.
        if event == "c_call" and name == "__exit__" and frame.f_code.co_name == "get_adaptive_rescore_lib":
            return
        if events_filter is not None and event not in events_filter:
            return
        recorded.append((event, str(name)))

    sys.setprofile(tracer)
    res: Any = None
    try:
        res = fn()
    finally:
        sys.setprofile(None)
        if hasattr(res, "close"):
            res.close()
    return recorded


def _run_acquisition_interrupt(
    fn: Callable[[], Any],
    *,
    target_idx: int,
    mode: str,
    events_filter: frozenset[str] | None = None,
) -> bool:
    """Inject a ``KeyboardInterrupt`` at profile event ``target_idx`` during ``fn``.

    Supports ``mode="interrupt_main"`` (deferred SIGINT via ``_thread.interrupt_main()``) and
    ``mode="raise"`` (synchronous ``KeyboardInterrupt`` from the profiler hook). Returns whether
    the hook fired. Any object returned before the interrupt triggers is closed in ``finally``.
    """
    seen = 0
    fired = False

    def hook(frame: Any, event: str, arg: Any) -> None:
        nonlocal seen, fired
        if fired:
            return
        name = getattr(arg, "__name__", None) or frame.f_code.co_name
        if name == "setprofile":
            return
        if event == "c_call" and name == "__exit__" and frame.f_code.co_name == "get_adaptive_rescore_lib":
            return
        if events_filter is not None and event not in events_filter:
            return
        if seen == target_idx:
            fired = True
            sys.setprofile(None)
            if mode == "interrupt_main":
                _thread.interrupt_main()
            else:
                raise KeyboardInterrupt(f"injected at {event} {name} (#{target_idx})")
            return
        seen += 1

    res: Any = None
    try:
        sys.setprofile(hook)
        res = fn()
        # Trigger one eval-breaker check inside the guarded block if interrupt_main landed on the final event.
        for _ in range(1):
            pass
    except KeyboardInterrupt:
        if not fired:
            raise
    finally:
        sys.setprofile(None)
        if hasattr(res, "close"):
            res.close()
    return fired


def _close_again(obj: Any) -> None:
    """A retried ``close()`` must finish teardown; a re-raised Ctrl-C would otherwise abort the session."""
    try:
        obj.close()
    except KeyboardInterrupt:
        pytest.fail("retried close() re-raised KeyboardInterrupt")


def _raise_interrupt(*_a: object, **_k: object) -> Any:
    raise KeyboardInterrupt("injected during open")


def _vecs(n: int = _N, dim: int = 128, seed: int = 5) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# --- fixtures: build the files once, return a zero-argument opener ---


def _mmap_text(tmp: Path) -> Callable[[], MmapTextStore]:
    path = MmapTextStore.write(tmp / "t.bin", _TEXTS)
    return lambda: MmapTextStore.open(path)


def _fp16_rows(tmp: Path) -> Path:
    rows = np.random.default_rng(1).standard_normal((32, 128)).astype(np.float16)
    return ar.AdaptiveDiskRerankStore.write_fp16(tmp / "r.f16", rows)[0]


def _adaptive(mode: str, cpu_backend: str) -> Callable[[Path], Callable[[], Any]]:
    def build(tmp: Path) -> Callable[[], Any]:
        path = _fp16_rows(tmp)
        return lambda: ar.AdaptiveDiskRerankStore(path, dim=128, mode=mode, cpu_backend=cpu_backend)  # type: ignore[arg-type]

    return build


def _sparse_v2(tmp: Path) -> Callable[[], SparseIndexV2]:
    rng = np.random.default_rng(3)
    docs = [
        {int(t): float(w) for t, w in zip(rng.choice(64, 6, replace=False), rng.uniform(0.5, 3.0, 6))}
        for _ in range(120)
    ]
    path = tmp / "idx.fssp"
    pack_sparse_v2_from_index(build_sparse_index(docs, vocab_size=64), path, wire_plane="tiered_range")
    return lambda: SparseIndexV2.open(path, mmap=True)


def _fsbm2(tmp: Path) -> Callable[[], FSBM2Index]:
    path = tmp / "idx.fsbm"
    pack_bm25_wire(_TEXTS, path, wire_plane="tiered_range", doc_order="rgp")
    return lambda: FSBM2Index.open(path, mmap=True)


def _seekable(tmp: Path) -> Callable[[], SeekableTextStore]:
    path = tmp / "docs.fstx"
    pack_seekable_text_store(_TEXTS, path, docs_per_frame=16)
    return lambda: SeekableTextStore.open(path, mmap=True)


def _seekable_split(tmp: Path) -> Callable[[], SeekableTextStore]:
    meta, frames = tmp / "t.meta.fstx", tmp / "t.frames.bin"
    pack_seekable_text_split(_TEXTS, meta, frames, docs_per_frame=16)
    return lambda: SeekableTextStore.open(meta, frames_path=frames, mmap=True)


def _range_bundle(tmp: Path) -> Callable[[], RangeBundleReader]:
    pack_range_bundle(
        _vecs(), _TEXTS, tmp / "bundle", bundle_id="clean", nlist=4, codec="osq_2b", kmeans_iters=4, max_workers=1
    )
    return lambda: RangeBundleReader(tmp / "bundle")


def _vpack(tmp: Path) -> Callable[[], Any]:
    path = tmp / "v.vpack"
    write_vpack_v3(path, _vecs(), codec="pq4d_c16", rerank_sidecar=True, pq_iters=4, use_metal=False)
    return lambda: VPackV3Index.open_mmap(path)


def _ivf_pq4d(tmp: Path) -> Callable[[], IVFPQ4DIndex]:
    IVFPQ4DIndex.build(_vecs(), nlist=4, kmeans_iters=4, pq_iters=4).save_mmap(tmp / "ivf")
    return lambda: IVFPQ4DIndex.load_mmap(tmp / "ivf")


def _ivf_maxsim(tmp: Path) -> Callable[[], IVFMaxSimIndex]:
    offsets = np.arange(0, _N + 1, 4, dtype=np.int32)
    IVFMaxSimIndex.build(_vecs(), offsets, nlist=4, kmeans_iters=4, pq_iters=4).save_mmap(tmp / "ms")
    return lambda: IVFMaxSimIndex.load_mmap(tmp / "ms")


FIXTURES: dict[str, Callable[[Path], Callable[[], Any]]] = {
    "mmap_text": _mmap_text,
    "adaptive_mmap": _adaptive("mmap_madvise", "numpy"),
    "adaptive_nocache": _adaptive("nocache_pread", "numpy"),
    "adaptive_nocache_native": _adaptive("nocache_pread", "auto"),
    "sparse_v2": _sparse_v2,
    "fsbm2": _fsbm2,
    "seekable_text": _seekable,
    "seekable_split": _seekable_split,
    "range_bundle": _range_bundle,
    "vpack": _vpack,
    "ivf_pq4d": _ivf_pq4d,
    "ivf_maxsim": _ivf_maxsim,
}
# readers whose primary mapping a caller can pin with an external export: (mapping attr, file attr)
EXPORTABLE: dict[str, tuple[str, str]] = {
    "sparse_v2": ("_mm", "_file"),
    "fsbm2": ("_mm", "_file"),
    "seekable_text": ("_mm", "_file"),
    "range_bundle": ("_clusters_mm", "_clusters_fp"),
}


# --- P0-A & P0-B: acquisition-boundary KeyboardInterrupt (zero fd delta across 3 consecutive runs) ---


@pytest.mark.parametrize("mode", ["interrupt_main", "raise"])
@pytest.mark.parametrize("when", ["c_call", "c_return", "call", "return"])
def test_mmap_text_store_open_acquisition_interrupt_zero_fd_delta(
    tmp_path: Path, mode: str, when: str
) -> None:
    """P0-A: interrupting every C and Python call/return boundary during ``MmapTextStore.open`` leaks 0 fds."""
    open_store = _mmap_text(tmp_path)
    ev_filter = frozenset({when})
    events = _record_profile_events(open_store, events_filter=ev_filter)
    expected_name = "open"
    matched_indices = [i for i, (_, name) in enumerate(events) if name == expected_name]
    assert matched_indices, f"expected at least one {when} {expected_name!r} event during MmapTextStore.open, saw {events}"

    before = _baseline_fds()
    try:
        for idx, (ev, name) in enumerate(events):
            deltas: list[int] = []
            for _ in range(3):
                fired = _run_acquisition_interrupt(open_store, target_idx=idx, mode=mode, events_filter=ev_filter)
                assert fired, f"hook did not fire for {ev} {name} (#{idx})"
                deltas.append(len(_leaked(before)))
            assert deltas == [0, 0, 0], (
                f"MmapTextStore.open leaked fds on {mode} at {ev} {name} (#{idx}): cumulative deltas={deltas}"
            )
    finally:
        for fd in _leaked(before):
            os.close(fd)


def test_open_regular_file_nofollow_preserves_nofollow_cloexec_and_regular_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-A: verify ``O_NOFOLLOW`` (including raced symlinks), ``FD_CLOEXEC``, and non-regular rejections."""
    reg = tmp_path / "regular.bin"
    reg.write_bytes(b"payload-bytes")
    sym = tmp_path / "sym.bin"
    sym.symlink_to(reg)
    broken = tmp_path / "broken.bin"
    broken.symlink_to(tmp_path / "does_not_exist.bin")
    subdir = tmp_path / "subdir"
    subdir.mkdir()

    before = _baseline_fds()
    fp, size = open_regular_file_nofollow(reg)
    try:
        assert size == len(b"payload-bytes")
        assert fp.read() == b"payload-bytes"
        if hasattr(fcntl, "F_GETFD") and hasattr(fcntl, "FD_CLOEXEC"):
            assert (fcntl.fcntl(fp.fileno(), fcntl.F_GETFD) & fcntl.FD_CLOEXEC) != 0
    finally:
        fp.close()
    assert not _leaked(before)

    with pytest.raises(ValueError, match="symlink"):
        open_regular_file_nofollow(sym)
    with pytest.raises(ValueError, match="symlink"):
        open_regular_file_nofollow(broken)
    with pytest.raises(ValueError, match="non-regular"):
        open_regular_file_nofollow(subdir)
    if Path("/dev/null").exists():
        with pytest.raises(ValueError, match="non-regular"):
            open_regular_file_nofollow(Path("/dev/null"))
    with pytest.raises(FileNotFoundError):
        open_regular_file_nofollow(tmp_path / "missing.bin")
    assert not _leaked(before)

    # Bypass the upfront Path.is_symlink() check to prove kernel O_NOFOLLOW rejects a raced symlink atomically.
    if getattr(os, "O_NOFOLLOW", 0) != 0:
        monkeypatch.setattr(Path, "is_symlink", lambda self: False)
        with pytest.raises(ValueError, match="symlink"):
            open_regular_file_nofollow(sym)
        if bm25_wire._C_OPEN_NOFOLLOW is not None:
            ctypes.set_errno(0)
            with pytest.raises(ValueError):
                open(os.fsencode(sym), "rb", opener=bm25_wire._C_OPEN_NOFOLLOW)
            assert ctypes.get_errno() == errno.ELOOP
        monkeypatch.undo()
        assert not _leaked(before)


@pytest.mark.parametrize("mode", ["interrupt_main", "raise"])
@pytest.mark.parametrize("when", ["c_call", "c_return", "call", "return"])
def test_adaptive_disk_rerank_init_native_acquisition_interrupt_zero_fd_delta(
    tmp_path: Path, mode: str, when: str
) -> None:
    """P0-B: interrupting every C and Python call/return in ``AdaptiveDiskRerankStore.__init__`` (real native) leaks 0 fds."""
    path = _fp16_rows(tmp_path)
    backend_name, lib = ar.get_adaptive_rescore_lib(cpu_backend="portable_cpp")
    assert lib is not None, f"expected real native adaptive_rescore library, got backend={backend_name!r}"

    def open_native() -> ar.AdaptiveDiskRerankStore:
        return ar.AdaptiveDiskRerankStore(path, dim=128, mode="nocache_pread", cpu_backend="portable_cpp")

    # Confirm real native F_NOCACHE is applied on macOS and store is functional.
    with open_native() as store:
        if platform.system() == "Darwin":
            assert store.is_nocache is True
        assert store._fd >= 0

    ev_filter = frozenset({when})
    events = _record_profile_events(open_native, events_filter=ev_filter)
    assert events, f"expected {when} events during AdaptiveDiskRerankStore.__init__"
    if not when.startswith("c_"):
        assert any(name == "__init__" for _, name in events), f"expected '__init__' in {when} events, saw {events}"

    before = _baseline_fds()
    try:
        for idx, (ev, name) in enumerate(events):
            deltas: list[int] = []
            for _ in range(3):
                fired = _run_acquisition_interrupt(open_native, target_idx=idx, mode=mode, events_filter=ev_filter)
                assert fired, f"hook did not fire for {ev} {name} (#{idx})"
                deltas.append(len(_leaked(before)))
            assert deltas == [0, 0, 0], (
                f"AdaptiveDiskRerankStore.__init__ leaked fds on {mode} at {ev} {name} (#{idx}): cumulative deltas={deltas}"
            )
    finally:
        for fd in _leaked(before):
            os.close(fd)


def test_acquisition_interrupt_probes_detect_exact_raw_fd_leak_mechanisms(tmp_path: Path) -> None:
    """P1-A negative control: verify our interrupt probe detects the exact P0-A/P0-B leak mechanisms (+1,+2,+3)."""
    text_path = MmapTextStore.write(tmp_path / "neg_text.bin", _TEXTS)
    rerank_path = _fp16_rows(tmp_path)
    _, lib = ar.get_adaptive_rescore_lib(cpu_backend="portable_cpp")
    assert lib is not None

    # 1. P0-A exact mechanism: Python opener calling os.open leaks +1,+2,+3 when interrupted at os.open c_return.
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    text_ino = (os.stat(text_path).st_dev, os.stat(text_path).st_ino)
    before = _baseline_fds()
    try:
        deltas_a: list[int] = []
        for _ in range(3):
            fired = False

            def hook_a(frame: Any, event: str, arg: Any) -> None:
                nonlocal fired
                if not fired and event == "c_return" and getattr(arg, "__name__", "") == "open":
                    fired = True
                    sys.setprofile(None)
                    _thread.interrupt_main()

            fp_a: Any = None
            try:
                sys.setprofile(hook_a)
                fp_a = open(text_path, "rb", opener=lambda p, fl: os.open(p, fl | nofollow))
                for _ in range(1):
                    pass
            except KeyboardInterrupt:
                assert fired
            finally:
                sys.setprofile(None)
                if fp_a is not None:
                    fp_a.close()
            leaked_a = _leaked(before)
            assert all(_fd_inode(fd) == text_ino for fd in leaked_a)
            deltas_a.append(len(leaked_a))
        assert deltas_a == [1, 2, 3], f"expected exact P0-A leak signature [1, 2, 3], got {deltas_a}"
    finally:
        for fd in _leaked(before):
            os.close(fd)
    assert not _leaked(before)

    # 2. P0-B exact mechanism: native fs_ar_disk_open_nocache -> os.fdopen leaks +1,+2,+3 at os.fdopen call entry.
    rerank_ino = (os.stat(rerank_path).st_dev, os.stat(rerank_path).st_ino)
    before = _baseline_fds()
    try:
        deltas_b: list[int] = []
        for _ in range(3):
            fired = False

            def hook_b(frame: Any, event: str, arg: Any) -> None:
                nonlocal fired
                if not fired and event == "call" and frame.f_code.co_name == "fdopen":
                    fired = True
                    sys.setprofile(None)
                    _thread.interrupt_main()

            fp_b: Any = None
            try:
                sys.setprofile(hook_b)
                raw_fd = int(lib.fs_ar_disk_open_nocache(os.fsencode(rerank_path)))
                assert raw_fd >= 0
                fp_b = os.fdopen(raw_fd, "rb", buffering=0)
                for _ in range(1):
                    pass
            except KeyboardInterrupt:
                assert fired
            finally:
                sys.setprofile(None)
                if fp_b is not None:
                    fp_b.close()
            leaked_b = _leaked(before)
            assert all(_fd_inode(fd) == rerank_ino for fd in leaked_b)
            deltas_b.append(len(leaked_b))
        assert deltas_b == [1, 2, 3], f"expected exact P0-B leak signature [1, 2, 3], got {deltas_b}"
    finally:
        for fd in _leaked(before):
            os.close(fd)
    assert not _leaked(before)


# --- KeyboardInterrupt before / after every teardown step ---


@pytest.mark.parametrize("when", ["pre", "post"])
@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_interrupt_at_every_close_step_is_recoverable(tmp_path: Path, name: str, when: str) -> None:
    open_reader = FIXTURES[name](tmp_path)
    counter = _InterruptAtStep(when)
    reader = open_reader()
    try:
        _run_with(counter, reader.close)
    finally:
        _close_again(reader)
        del reader
    steps = counter.seen
    assert steps >= 2, f"{name}: expected the close() call plus at least one handle close, saw {steps}"

    before = _baseline_fds()
    for n in range(steps):
        reader = open_reader()
        try:
            owned = _open_fds() - before
            assert owned, f"{name}: fixture must hold descriptors"
            hook = _InterruptAtStep(when, n)
            _run_with(hook, reader.close)
            assert hook.fired
            sentinel = os.open(os.devnull, os.O_RDONLY)  # may reuse a number this close already freed
            try:
                _close_again(reader)  # reader still alive: the retry itself must finish teardown
                left = (owned - {sentinel}) & _open_fds()
                assert not left, f"{name}: {when}-interrupt at step {n}/{steps} left {left} open after retry"
                os.fstat(sentinel)  # a retry must never close a freed-and-reused descriptor number
            finally:
                os.close(sentinel)
        finally:
            del reader
        assert not _leaked(before)


@pytest.mark.parametrize("when", ["pre", "post"])
def test_mmap_text_store_open_interrupted_at_its_close_step(tmp_path: Path, when: str) -> None:
    """``open()`` closes its file once the mapping exists; an interrupt there must not strand a descriptor."""
    open_store = _mmap_text(tmp_path)
    opened: list[MmapTextStore] = []
    counter = _InterruptAtStep(when)
    _run_with(counter, lambda: opened.append(open_store()))
    opened.pop().close()
    assert counter.seen >= 1

    before = _baseline_fds()
    for n in range(counter.seen):
        hook = _InterruptAtStep(when, n)
        _run_with(hook, lambda: opened.append(open_store()))
        assert hook.fired and not opened
        sentinel = os.open(os.devnull, os.O_RDONLY)
        try:
            assert not (_leaked(before) - {sentinel}), f"open {when}-interrupt at step {n} leaked"
            os.fstat(sentinel)
        finally:
            os.close(sentinel)


def test_vpack_interrupt_at_release_views_entry_is_recovered_by_retry(tmp_path: Path) -> None:
    open_vpack = _vpack(tmp_path)
    before = _baseline_fds()
    handle = open_vpack()
    try:
        assert handle._mm is not None and handle._rerank_mm is not None  # primary + rerank mappings
        hook = _InterruptAtStep("pre", 0, only="release_views")
        _run_with(hook, handle.close)
        assert hook.fired
        pinned = _open_fds() - before
        assert len(pinned) == 2, f"un-released views must still pin both mappings (fault is real), saw {pinned}"
        _close_again(handle)  # handle kept alive across the retry
        assert not (_open_fds() - before)
    finally:
        del handle
    assert not _leaked(before)


def test_mmap_text_store_owns_only_the_mapping_descriptor(tmp_path: Path) -> None:
    open_store = _mmap_text(tmp_path)
    before = _baseline_fds()
    with open_store() as store:
        assert len(_open_fds() - before) == 1  # the mapping's own fd; no raw fd that GC cannot reclaim
        assert store[3] == _TEXTS[3] and store[-1] == _TEXTS[-1]
    assert not _leaked(before)


def test_mmap_text_store_interrupt_in_open_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    open_store = _mmap_text(tmp_path)
    before = _baseline_fds()
    header = hybrid._MMAP_TEXT_HEADER_STRUCT
    interrupting = type("S", (), {"size": header.size, "unpack_from": staticmethod(_raise_interrupt)})()
    monkeypatch.setattr(hybrid, "_MMAP_TEXT_HEADER_STRUCT", interrupting)
    with pytest.raises(KeyboardInterrupt) as excinfo:
        open_store()  # interrupt after the mapping exists
    assert not (_open_fds() - before), "rollback must not wait for the traceback to be dropped"
    del excinfo
    assert not _leaked(before)


def test_adaptive_disk_store_interrupt_in_init(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _fp16_rows(tmp_path)
    before = _baseline_fds()
    monkeypatch.setattr(ar.np, "frombuffer", _raise_interrupt)  # file and mapping already open
    with pytest.raises(KeyboardInterrupt) as excinfo:
        ar.AdaptiveDiskRerankStore(path, dim=128, mode="mmap_madvise")
    monkeypatch.undo()
    assert not (_open_fds() - before), "half-built store must roll back before the traceback dies"
    del excinfo
    assert not _leaked(before)


@pytest.mark.parametrize("kind", ["ivf_pq4d", "ivf_maxsim"])
def test_ivf_load_mmap_failure_releases_rerank_sidecar_before_traceback_dies(tmp_path: Path, kind: str) -> None:
    """Failed IVF ``load_mmap`` releases primary and FP16 rerank mappings immediately, before traceback drop."""
    save_dir = tmp_path / kind
    if kind == "ivf_pq4d":
        IVFPQ4DIndex.build(_vecs(), nlist=4, kmeans_iters=4, pq_iters=4).save_mmap(save_dir)
        loader: Callable[[Path], Any] = IVFPQ4DIndex.load_mmap
    else:
        offsets = np.arange(0, _N + 1, 4, dtype=np.int32)
        IVFMaxSimIndex.build(_vecs(), offsets, nlist=4, kmeans_iters=4, pq_iters=4).save_mmap(save_dir)
        loader = IVFMaxSimIndex.load_mmap

    manifest_path = save_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "rerankSections" in manifest and (save_dir / "rerank.f16").is_file()
    manifest.pop("dim")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    before = _baseline_fds()
    with pytest.raises(KeyError) as excinfo:
        loader(save_dir)
    assert not (_open_fds() - before), f"{kind}: failed load_mmap retained descriptors while traceback was alive"
    del excinfo
    assert not _leaked(before)


# --- BufferError: a live external export pins a mapping ---


@pytest.mark.parametrize("name", sorted(EXPORTABLE))
def test_live_buffer_export_still_closes_every_file(tmp_path: Path, name: str) -> None:
    mm_attr, file_attr = EXPORTABLE[name]
    open_reader = FIXTURES[name](tmp_path)
    before = _baseline_fds()
    reader = open_reader()
    fp = getattr(reader, file_attr)
    export = memoryview(getattr(reader, mm_attr))  # caller still holds a view of the mapping

    reader.close()  # BufferError from the pinned mapping must not escape or skip the file close
    assert fp.closed
    _close_again(reader)
    assert export[:8].tobytes()  # the pinned mapping stays readable: never unmapped under a view

    export.release()
    assert not _leaked(before), f"{name}: descriptors left open after the export was released"


def test_postings_memoryview_release_buffer_error(tmp_path: Path) -> None:
    """``struct.iter_unpack`` holds an export on the postings memoryview itself, so ``release()`` raises."""
    open_sparse, open_bm25 = _sparse_v2(tmp_path), _fsbm2(tmp_path)
    before = _baseline_fds()
    sp, bm = open_sparse(), open_bm25()
    pins = [struct.iter_unpack("B", sp._postings_doc), struct.iter_unpack("B", bm._postings_tf)]
    with pytest.raises(BufferError):
        sp._postings_doc.release()  # the fault is real on this runtime
    sp.close()
    bm.close()
    assert sp._file is None and bm._file is None
    assert all(next(p) for p in pins)  # the pinned memory stays valid
    del pins
    assert not _leaked(before)


# --- VPackV3MmapHandle and IVF readers: a failing rerank-file close must not skip the primary ---


class _FailingClose:
    """A handle whose first close raises (like ``FileIO`` on a failed ``close(2)``), then stays closed."""

    def __init__(self, exc: BaseException) -> None:
        self.exc: BaseException | None = exc

    def close(self) -> None:
        exc, self.exc = self.exc, None
        if exc is not None:
            raise exc


@pytest.mark.parametrize(
    ("name", "attr", "primary"),
    [
        ("vpack", "_rerank_file", "_file"),
        ("ivf_pq4d", "_rerank_mmap_file", "_mmap_file"),
        ("ivf_maxsim", "_rerank_mmap_file", "_mmap_file"),
    ],
)
def test_rerank_close_error_keeps_primary_teardown(tmp_path: Path, name: str, attr: str, primary: str) -> None:
    open_reader = FIXTURES[name](tmp_path)
    before = _baseline_fds()
    reader = open_reader()
    primary_fp = getattr(reader, primary)
    real = getattr(reader, attr)
    assert real is not None, f"fixture must open a real {attr}"
    real.close()  # close the real handle ourselves; the slot now fails on its first close
    setattr(reader, attr, _FailingClose(OSError("rerank close failed")))
    with pytest.raises(OSError, match="rerank close failed"):
        reader.close()
    assert primary_fp.closed
    _close_again(reader)
    assert not _leaked(before)


# --- the shared helper itself ---


def test_close_handles_order_first_error_and_buffer_policy(tmp_path: Path) -> None:
    calls: list[str] = []

    class _H:
        def __init__(self, name: str, exc: BaseException | None = None) -> None:
            self.name, self.exc = name, exc

        def close(self) -> None:
            calls.append(self.name)
            if self.exc is not None:
                raise self.exc

    with pytest.raises(KeyboardInterrupt):
        ar.close_handles(_H("a", KeyboardInterrupt()), None, b"", _H("b", OSError()), _H("c"))
    assert calls == ["a", "b", "c"]  # every handle closed; the first error (Ctrl-C) wins

    with pytest.raises(BufferError):  # BufferError is only forgiven for buffer objects
        ar.close_handles(_H("d", BufferError()))

    path = tmp_path / "blob"
    path.write_bytes(b"x" * 4096)
    before = _baseline_fds()
    fp = path.open("rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    view = memoryview(mm)
    pin = struct.iter_unpack("B", view)  # export on the memoryview: release() raises BufferError
    ar.close_handles(view, mm, fp)  # both BufferErrors are swallowed, the file still closes
    assert fp.closed and not mm.closed and next(pin) == (ord("x"),)
    del pin, view, mm
    assert not _leaked(before)
