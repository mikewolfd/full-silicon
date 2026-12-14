"""Pure-CPU tests for FastBgeSmall truthful ANE fallback, unified inspect_ane_plans, and thread-local last_stats (`fs-x9ar`)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import threading
import warnings

import numpy as np
import pytest


def _build_minimal_bge_home(home: Path, *, with_ane_dir: bool = False, with_dylib: bool = False) -> Path:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from tokenizers.processors import TemplateProcessing

    (home / "artifacts" / "weights").mkdir(parents=True, exist_ok=True)
    (home / "artifacts" / "tokenizer").mkdir(parents=True, exist_ok=True)
    (home / "artifacts" / "weights" / "bge_small_f16.npz").write_bytes(b"stub")
    if with_ane_dir:
        (home / "artifacts" / "ane_models").mkdir(parents=True, exist_ok=True)
    if with_dylib:
        (home / "build").mkdir(parents=True, exist_ok=True)
        (home / "build" / "libbge_ane_runner.dylib").write_bytes(b"stub")

    raw_tok = Tokenizer(
        WordLevel(vocab={"[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102, "hello": 200}, unk_token="[UNK]")
    )
    raw_tok.pre_tokenizer = WhitespaceSplit()
    raw_tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 101), ("[SEP]", 102)],
    )
    raw_tok.save(str(home / "artifacts" / "tokenizer" / "tokenizer.json"))
    return home


def _stub_bge_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_bge_small.engine as bge_eng

    class _StubGPU:
        def __init__(self, weights_path: Path, *, wt0_f16: object = None, pos_f16: object = None) -> None:
            del weights_path, wt0_f16, pos_f16

        def encode_single(self, token_ids: object) -> np.ndarray:
            del token_ids
            v = np.ones((384,), dtype=np.float32)
            v /= np.linalg.norm(v)
            return v

        def encode_corpus(self, token_lists: list, *, max_tokens: int = 8192) -> np.ndarray:
            del max_tokens
            out = np.ones((len(token_lists), 384), dtype=np.float32)
            out /= np.linalg.norm(out, axis=-1, keepdims=True)
            return out

    monkeypatch.setattr(
        bge_eng,
        "load_or_mmap_host_tables",
        lambda *_a, **_kw: (np.zeros((256, 384), dtype=np.float16), np.zeros((512, 384), dtype=np.float16)),
    )
    monkeypatch.setattr(bge_eng, "FastBgeSmallGPU", _StubGPU)
    monkeypatch.setattr(bge_eng, "set_mlx_cache_limit", lambda *_a, **_kw: None)
    monkeypatch.setattr(bge_eng, "_apply_mlx_wired_limit", lambda: None)
    monkeypatch.setattr(bge_eng, "_restore_mlx_wired_limit", lambda *_a, **_kw: None)
    monkeypatch.setattr(bge_eng, "_maybe_clear_mlx_arena", lambda *_a, **_kw: None)


def test_bge_truthful_ane_fallback_and_warnings_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_bge_small.engine import FastBgeSmall

    _stub_bge_gpu(monkeypatch)
    partial_home = _build_minimal_bge_home(tmp_path / "partial_bge", with_ane_dir=False, with_dylib=False)

    # 1. Partial cache in hetero -> RuntimeWarning + gpu_fallback_no_ane
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with FastBgeSmall(home=partial_home, default_mode="hetero", warmup=False) as eng:
            assert eng.ane_available is False
            assert eng.default_mode == "gpu"
            assert eng.effective_encode_mode == "gpu_fallback_no_ane"
            assert eng.ane_fallback_reason is not None
            assert "missing artifacts/ane_models" in eng.ane_fallback_reason
            # Subsequent hetero calls do not spam warnings
            _ = eng.encode_corpus([[101, 200, 102]], mode="hetero")
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(rt_warns) == 1
    assert "gpu_fallback_no_ane" in str(rt_warns[0].message)

    # 2. Explicit enable_ane=False suppresses warning while keeping truthful effective_encode_mode
    with warnings.catch_warnings(record=True) as caught_off:
        warnings.simplefilter("always")
        with FastBgeSmall(home=partial_home, default_mode="hetero", enable_ane=False, warmup=False) as eng_off:
            assert eng_off.default_mode == "gpu"
            assert eng_off.effective_encode_mode == "gpu_fallback_no_ane"
            assert eng_off.ane_fallback_reason == "ANE explicitly disabled (enable_ane=False)"
    assert not [w for w in caught_off if issubclass(w.category, RuntimeWarning)]

    # 3. default_mode="gpu" + enable_ane=True when missing -> warns explicitly
    with warnings.catch_warnings(record=True) as caught_req:
        warnings.simplefilter("always")
        with FastBgeSmall(home=partial_home, default_mode="gpu", enable_ane=True, warmup=False) as eng_req:
            assert eng_req.ane_available is False
            assert eng_req.effective_encode_mode == "gpu"
    assert any(
        issubclass(w.category, RuntimeWarning) and "enable_ane=True" in str(w.message)
        for w in caught_req
    )

    # 4. default_mode="ane" still raises RuntimeError
    with pytest.raises(RuntimeError, match="ANE requested"):
        FastBgeSmall(home=partial_home, default_mode="ane", warmup=False)


def test_bge_thread_local_last_stats_and_unified_inspect_ane_plans_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_bge_small.engine import FastBgeSmall

    _stub_bge_gpu(monkeypatch)
    home = _build_minimal_bge_home(tmp_path / "stats_bge", with_ane_dir=False, with_dylib=False)

    with FastBgeSmall(home=home, default_mode="gpu", warmup=False) as eng:
        assert eng.last_stats is None
        barrier = threading.Barrier(2)
        results: dict[str, dict[str, int] | None] = {}

        def _run(tag: str, n_docs: int) -> None:
            _ = eng.encode_corpus([[101, 200, 102]] * n_docs, mode="gpu")
            barrier.wait()
            results[tag] = eng.last_stats

        t1 = threading.Thread(target=_run, args=("t1", 2))
        t2 = threading.Thread(target=_run, args=("t2", 5))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert results["t1"] is not None and results["t1"]["gpu_docs"] == 2
        assert results["t2"] is not None and results["t2"]["gpu_docs"] == 5

        # Verify inspect_ane_plans passes BGE C ABI compute_mode=1
        seen_modes: list[int] = []

        class _FakeAneLib:
            def bge_ane_get_plan_counts(self, _p: bytes, mode: int, a_p: object, g_p: object, c_p: object) -> int:
                seen_modes.append(mode)
                ctypes.cast(a_p, ctypes.POINTER(ctypes.c_int))[0] = 64
                ctypes.cast(g_p, ctypes.POINTER(ctypes.c_int))[0] = 0
                ctypes.cast(c_p, ctypes.POINTER(ctypes.c_int))[0] = 0
                return 0

        eng.ane = _FakeAneLib()  # type: ignore[assignment]
        eng.ane_available = True
        eng._bucket_paths = {64: tmp_path / "bge_b1_s64.mlmodelc"}
        eng._bucket_fn_names = {64: None}
        plans = eng.inspect_ane_plans(warn_on_cpu_fallback=True)
        assert seen_modes == [1]
        assert plans == {64: {"ane_ops": 64, "gpu_ops": 0, "cpu_ops": 0}}
        eng.ane = None
        eng.ane_available = False
