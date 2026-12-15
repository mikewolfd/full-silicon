"""Pure-CPU tests for FastEmbeddingGemma2 thread-local last_stats and unified inspect_ane_plans (`fs-x9ar`)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import threading

import numpy as np
import pytest


def test_emb2_thread_local_last_stats_and_unified_inspect_ane_plans_cpu(tmp_path: Path) -> None:
    from fast_embeddinggemma_2.engine import FastEmbeddingGemma2

    eng = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    assert eng.last_stats is None

    barrier = threading.Barrier(2)
    observed: dict[str, dict[str, int] | None] = {}

    def _worker(tag: str, docs: int) -> None:
        eng.last_stats = {"gpu_docs": docs, "ane_docs": 0, "cpu_docs": 0, "gpu_toks": docs * 8, "ane_toks": 0, "cpu_toks": 0}
        barrier.wait()
        observed[tag] = eng.last_stats

    t1 = threading.Thread(target=_worker, args=("t1", 3))
    t2 = threading.Thread(target=_worker, args=("t2", 11))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert observed["t1"] is not None and observed["t1"]["gpu_docs"] == 3
    assert observed["t2"] is not None and observed["t2"]["gpu_docs"] == 11
    # Mutating returned snapshot must not mutate stored thread-local state
    snap = eng.last_stats
    assert snap is not None
    snap["gpu_docs"] = 999
    assert eng.last_stats is not None and eng.last_stats["gpu_docs"] != 999

    # Unified inspect_ane_plans passes Emb2 compute_mode=0 (kCpuAndNeuralEngine)
    seen_modes: list[int] = []

    class _FakeCoreML:
        def emb2_get_plan_counts(self, _p: bytes, mode: int, a_p: object, g_p: object, c_p: object) -> int:
            seen_modes.append(mode)
            ctypes.cast(a_p, ctypes.POINTER(ctypes.c_int))[0] = 128
            ctypes.cast(g_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            ctypes.cast(c_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            return 0

    eng._coreml = _FakeCoreML()  # type: ignore[assignment]
    eng.ane_available = True
    eng._ane_bundle_paths = {128: tmp_path / "emb2_pk_s128_w8.mlmodelc"}
    eng._ane_bundle_fns = {128: None}
    plans = eng.inspect_ane_plans(warn_on_cpu_fallback=True)
    assert seen_modes == [0]
    assert plans == {128: {"ane_ops": 128, "gpu_ops": 0, "cpu_ops": 0}}
    eng._coreml = None
    eng.ane_available = False
