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


def test_emb2_inspect_ane_plans_mil_staleness_guard_cpu(tmp_path: Path) -> None:
    """fs-2gaz Part A: FastEmbeddingGemma2.inspect_ane_plans flags stale matmul MIL and passes fresh einsum MIL."""
    import warnings
    from fast_embeddinggemma_2.engine import FastEmbeddingGemma2

    class _AllAneCoreML:
        def emb2_get_plan_counts(self, _p: bytes, _m: int, a_p: object, g_p: object, c_p: object) -> int:
            ctypes.cast(a_p, ctypes.POINTER(ctypes.c_int))[0] = 3818
            ctypes.cast(g_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            ctypes.cast(c_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            return 0

        def emb2_get_plan_counts_fn(
            self, _p: bytes, _fn: bytes, _m: int, a_p: object, g_p: object, c_p: object
        ) -> int:
            return self.emb2_get_plan_counts(_p, _m, a_p, g_p, c_p)

    stale_bundle = tmp_path / "emb2_pk_s128_w8.mlmodelc"
    stale_bundle.mkdir()
    (stale_bundle / "model.mil").write_text(
        """program(1.3)
{
    func main<ios18>(tensor<fp16, [1, 512, 1, 128]> h_in) {
        tensor<fp16, [1, 4, 128, 128]> l0_qk = matmul(x = q, y = k)[name = string("l0_qk")];
        tensor<fp16, [1, 4, 128, 128]> l0_sm = softmax(axis = ax, x = l0_qk)[name = string("l0_sm")];
        tensor<fp16, [1, 4, 128, 256]> l0_att = matmul(x = l0_sm, y = v)[name = string("l0_att")];
    } -> (l0_att);
}
""",
        encoding="utf-8",
    )

    fresh_bundle = tmp_path / "emb2_ane_w8.mlmodelc"
    fresh_bundle.mkdir()
    (fresh_bundle / "model.mil").write_text(
        """program(1.3)
{
    func emb2_pk_s128<ios18>(tensor<fp16, [1, 512, 1, 128]> h_in) {
        tensor<fp16, [1, 128, 1, 128]> l0_qk0 = einsum(equation = eq1, values = (k0, q0))[name = string("l0_qk0")];
        tensor<fp16, [1, 128, 1, 128]> l0_sm0 = softmax(axis = ax, x = l0_qk0)[name = string("l0_sm0")];
        tensor<fp16, [1, 256, 1, 128]> l0_att0 = einsum(equation = eq2, values = (v0, l0_sm0))[name = string("l0_att0")];
    } -> (l0_att0);
}
""",
        encoding="utf-8",
    )

    eng = FastEmbeddingGemma2.__new__(FastEmbeddingGemma2)
    eng._coreml = _AllAneCoreML()  # type: ignore[assignment]
    eng.ane_available = True
    eng._ane_bundle_paths = {128: stale_bundle}
    eng._ane_bundle_fns = {128: None}

    with warnings.catch_warnings(record=True) as caught_stale:
        warnings.simplefilter("always")
        plans_stale = eng.inspect_ane_plans(warn_on_cpu_fallback=True)
    assert plans_stale[128] == {
        "ane_ops": 3818,
        "gpu_ops": 0,
        "cpu_ops": 0,
        "mil_einsum_ops": 0,
        "mil_matmul_ops": 2,
    }
    assert any("stale pre-fs-zxw2" in str(w.message) for w in caught_stale if issubclass(w.category, RuntimeWarning))

    eng._ane_bundle_paths = {128: fresh_bundle}
    eng._ane_bundle_fns = {128: "emb2_pk_s128"}
    with warnings.catch_warnings(record=True) as caught_fresh:
        warnings.simplefilter("always")
        plans_fresh = eng.inspect_ane_plans(warn_on_cpu_fallback=True)
    assert plans_fresh[128] == {
        "ane_ops": 3818,
        "gpu_ops": 0,
        "cpu_ops": 0,
        "mil_einsum_ops": 2,
        "mil_matmul_ops": 0,
    }
    assert not [w for w in caught_fresh if issubclass(w.category, RuntimeWarning)]

    # OpenInfinity external prebuilt bundles suppress default stale pre-fs-zxw2 warning while retaining MIL counts
    oi_bundle = tmp_path / "EmbeddingGemma2Text.mlmodelc"
    oi_bundle.mkdir()
    (oi_bundle / "model.mil").write_text(
        """program(1.3)
{
    func embed_32<ios18>(tensor<fp16, [1, 32, 512]> inputs_embeds) {
        tensor<fp16, [1, 4, 32, 32]> qk = matmul(x = q, y = k)[name = string("qk")];
        tensor<fp16, [1, 4, 32, 32]> sm = softmax(axis = ax, x = qk)[name = string("sm")];
        tensor<fp16, [1, 4, 32, 256]> av = matmul(x = sm, y = v)[name = string("av")];
    } -> (av);
    func embed_128<ios18>(tensor<fp16, [1, 128, 512]> inputs_embeds) {
        tensor<fp16, [1, 4, 128, 128]> qk = matmul(x = q, y = k)[name = string("qk")];
        tensor<fp16, [1, 4, 128, 128]> sm = softmax(axis = ax, x = qk)[name = string("sm")];
        tensor<fp16, [1, 4, 128, 256]> av = matmul(x = sm, y = v)[name = string("av")];
    } -> (av);
}
""",
        encoding="utf-8",
    )
    eng._oi_handles = {32: 1, 128: 2}
    eng._openinfinity_dir = tmp_path
    eng._ane_bundle_paths = {32: oi_bundle, 128: oi_bundle}
    eng._ane_bundle_fns = {32: "embed_32", 128: "embed_128"}
    with warnings.catch_warnings(record=True) as caught_oi_default:
        warnings.simplefilter("always")
        plans_oi = eng.inspect_ane_plans(warn_on_cpu_fallback=True)
    assert plans_oi[32] == {
        "ane_ops": 3818,
        "gpu_ops": 0,
        "cpu_ops": 0,
        "mil_einsum_ops": 0,
        "mil_matmul_ops": 2,
    }
    assert plans_oi[128] == plans_oi[32]
    assert not [w for w in caught_oi_default if issubclass(w.category, RuntimeWarning)]

    # Explicit warn_on_stale_matmul=True still surfaces staleness warning even on OpenInfinity
    with warnings.catch_warnings(record=True) as caught_oi_explicit:
        warnings.simplefilter("always")
        _ = eng.inspect_ane_plans(warn_on_cpu_fallback=True, warn_on_stale_matmul=True)
    oi_rt = [str(w.message) for w in caught_oi_explicit if issubclass(w.category, RuntimeWarning)]
    assert len(oi_rt) == 2
    assert any("EmbeddingGemma2Text.mlmodelc [embed_32]" in m for m in oi_rt)
    assert any("EmbeddingGemma2Text.mlmodelc [embed_128]" in m for m in oi_rt)

    eng._coreml = None
    eng.ane_available = False
