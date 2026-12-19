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


def test_bge_fp16_multifunction_singleton_routing_and_staleness_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fs-2gaz: verify bge_ane_fp16 multifunction discovery, B=1 singleton routing on S=256, and MIL staleness guard."""
    import fast_bge_small.engine as bge_eng
    from fast_bge_small.engine import FastBgeSmall, _MULTIFUNCTION_CANDIDATES

    assert "bge_ane_fp16.mlmodelc" in _MULTIFUNCTION_CANDIDATES
    _stub_bge_gpu(monkeypatch)

    fresh_mil = """program(1.3)
{
    func bge_b8_s256<ios18>(tensor<fp16, [8, 384, 1, 256]> emb_sum) {
        tensor<fp16, [8, 256, 1, 256]> qk = einsum(equation = eq1, values = (k, q))[name = string("qk")];
        tensor<fp16, [8, 256, 1, 256]> sm = softmax(axis = ax, x = qk)[name = string("sm")];
        tensor<fp16, [8, 32, 1, 256]> av = einsum(equation = eq2, values = (v, sm))[name = string("av")];
    } -> (av);
    func bge_b1_s256<ios18>(tensor<fp16, [1, 384, 1, 256]> emb_sum) {
        tensor<fp16, [1, 256, 1, 256]> qk = einsum(equation = eq1, values = (k, q))[name = string("qk")];
        tensor<fp16, [1, 256, 1, 256]> sm = softmax(axis = ax, x = qk)[name = string("sm")];
        tensor<fp16, [1, 32, 1, 256]> av = einsum(equation = eq2, values = (v, sm))[name = string("av")];
    } -> (av);
    func bge_b1_s512<ios18>(tensor<fp16, [1, 384, 1, 512]> emb_sum) {
        tensor<fp16, [1, 512, 1, 512]> qk = einsum(equation = eq1, values = (k, q))[name = string("qk")];
        tensor<fp16, [1, 512, 1, 512]> sm = softmax(axis = ax, x = qk)[name = string("sm")];
        tensor<fp16, [1, 32, 1, 512]> av = einsum(equation = eq2, values = (v, sm))[name = string("av")];
    } -> (av);
}
"""
    stale_mil = """program(1.3)
{
    func main<ios18>(tensor<fp16, [1, 384, 1, 512]> emb_sum) {
        tensor<fp16, [1, 12, 512, 512]> qk = matmul(x = q, y = k)[name = string("qk")];
        tensor<fp16, [1, 12, 512, 512]> sm = softmax(axis = ax, x = qk)[name = string("sm")];
        tensor<fp16, [1, 12, 512, 32]> av = matmul(x = sm, y = v)[name = string("av")];
    } -> (av);
}
"""

    # Case 1: Fresh FP16 multifunction bundle (bge_ane_fp16.mlmodelc) with b8_s256, b1_s256, b1_s512
    fresh_home = _build_minimal_bge_home(tmp_path / "bge_fresh", with_ane_dir=True, with_dylib=True)
    mf_dir = fresh_home / "artifacts" / "ane_models" / "bge_ane_fp16.mlmodelc"
    mf_dir.mkdir()
    (mf_dir / "model.mil").write_text(fresh_mil, encoding="utf-8")

    encode_calls: list[tuple[int, int]] = []
    loaded_meta: dict[int, tuple[str, int, int, int]] = {}

    class _FakeMfLib:
        def __init__(self, allowed_fns: set[str]) -> None:
            self._allowed = allowed_fns
            self._next_bid = 10

        def bge_ane_init_tables_borrowed(self, *_a: object) -> int:
            return 0

        def bge_ane_clear_borrowed_tables(self, *_a: object) -> None:
            return None

        def bge_ane_free_bucket(self, _bid: int) -> None:
            return None

        def bge_ane_load_bucket_fn(
            self, _path: bytes, fn_b: bytes, bs: int, cap: int, slots: int, _mode: int
        ) -> int:
            fn = fn_b.decode()
            if fn not in self._allowed:
                return -1
            bid = self._next_bid
            self._next_bid += 1
            loaded_meta[bid] = (fn, bs, cap, slots)
            return bid

        def bge_ane_load_bucket(self, _path: bytes, bs: int, cap: int, slots: int, _mode: int) -> int:
            bid = self._next_bid
            self._next_bid += 1
            loaded_meta[bid] = (f"sep_b{bs}_s{cap}", bs, cap, slots)
            return bid

        def bge_ane_get_plan_counts(self, _p: bytes, _m: int, a_p: object, g_p: object, c_p: object) -> int:
            ctypes.cast(a_p, ctypes.POINTER(ctypes.c_int))[0] = 893
            ctypes.cast(g_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            ctypes.cast(c_p, ctypes.POINTER(ctypes.c_int))[0] = 0
            return 0

        def bge_ane_get_plan_counts_fn(
            self, _p: bytes, _fn: bytes, _m: int, a_p: object, g_p: object, c_p: object
        ) -> int:
            return self.bge_ane_get_plan_counts(_p, _m, a_p, g_p, c_p)

        def bge_ane_encode_bucket(
            self, bid: int, n_docs: int, _flat: int, _off: int, _idx: int, _out: int, _pd: int
        ) -> float:
            encode_calls.append((bid, n_docs))
            return 0.001

    monkeypatch.setattr(bge_eng, "_load_ane_lib", lambda _p: _FakeMfLib({"bge_b8_s256", "bge_b1_s256", "bge_b1_s512"}))
    with warnings.catch_warnings(record=True) as caught_fresh:
        warnings.simplefilter("always")
        with FastBgeSmall(home=fresh_home, default_mode="ane", warmup=False, verify_ane_plan=True) as eng:
            assert eng.ane_available is True
            assert 256 in eng.buckets and 256 in eng.query_buckets
            assert eng.buckets[256] != eng.query_buckets[256]
            assert loaded_meta[eng.buckets[256]] == ("bge_b8_s256", 8, 256, 4)
            assert loaded_meta[eng.query_buckets[256]] == ("bge_b1_s256", 1, 256, 1)
            assert loaded_meta[eng.buckets[512]] == ("bge_b1_s512", 1, 512, 4)
            assert eng.ane_plan_stats[512]["mil_einsum_ops"] == 2
            assert eng.ane_plan_stats[512]["mil_matmul_ops"] == 0

            # Singleton corpus call at S=256 routes to B=1 query bucket (avoiding B=8 padding)
            _ = eng.encode_corpus([[101] + [200] * 220 + [102]], mode="ane")
            assert encode_calls[-1] == (eng.query_buckets[256], 1)

            # Batched corpus call at S=256 routes to B=8 bucket
            _ = eng.encode_corpus([[101] + [200] * 220 + [102]] * 2, mode="ane")
            assert encode_calls[-1] == (eng.buckets[256], 2)
    assert not [w for w in caught_fresh if issubclass(w.category, RuntimeWarning)]

    # Case 2: Legacy separate bundle with stale matmul MIL -> warns stale pre-fs-zxw2 + falls back to B=1 on S=256
    loaded_meta.clear()
    legacy_home = _build_minimal_bge_home(tmp_path / "bge_legacy", with_ane_dir=True, with_dylib=True)
    legacy_b1_256 = legacy_home / "artifacts" / "ane_models" / "bge_b1_s256_fp16.mlmodelc"
    legacy_b1_512 = legacy_home / "artifacts" / "ane_models" / "bge_b1_s512_fp16.mlmodelc"
    legacy_b1_256.mkdir()
    legacy_b1_512.mkdir()
    (legacy_b1_256 / "model.mil").write_text(stale_mil, encoding="utf-8")
    (legacy_b1_512 / "model.mil").write_text(stale_mil, encoding="utf-8")

    monkeypatch.setattr(bge_eng, "_load_ane_lib", lambda _p: _FakeMfLib(set()))
    with warnings.catch_warnings(record=True) as caught_stale:
        warnings.simplefilter("always")
        with FastBgeSmall(home=legacy_home, default_mode="ane", warmup=False, verify_ane_plan=True) as eng_old:
            assert eng_old.ane_available is True
            assert eng_old.buckets[256] == eng_old.query_buckets[256]
            assert loaded_meta[eng_old.buckets[256]] == ("sep_b1_s256", 1, 256, 4)
            assert eng_old.ane_plan_stats[512]["mil_einsum_ops"] == 0
            assert eng_old.ane_plan_stats[512]["mil_matmul_ops"] == 2
    stale_warns = [str(w.message) for w in caught_stale if issubclass(w.category, RuntimeWarning)]
    assert len(stale_warns) == 2
    assert any("stale pre-fs-zxw2" in w and "bge_b1_s512_fp16.mlmodelc" in w for w in stale_warns)

    # Defensive check: _run_ane_subdocs works even on __new__-constructed instances lacking query_buckets
    encode_calls.clear()
    bare = FastBgeSmall.__new__(FastBgeSmall)
    bare.ane_available = True
    bare.ane = _FakeMfLib(set())  # type: ignore[assignment]
    bare.buckets = {256: 77}
    bare._wt0_f16 = None
    bare._pos_f16 = None
    out_bare = np.empty((1, 384), dtype=np.float32)
    bare._run_ane_subdocs([[101] + [200] * 220 + [102]], [0], out_bare)
    assert encode_calls == [(77, 1)]
