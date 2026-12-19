"""Pure-CPU regression tests for Lane BV (`fs-kvj9`, `fs-b8pw` B+C, `fs-zl7c` C, `fs-gxzj` C).

Covers:
  1. `fs-kvj9` (`fast_gpt_oss.model._read_mmap_tensor_mx`):
     - Zero-copy `SafeTensorRange.read_all_to_mx` across `BF16`/`F16`/`F32`/`U32`/`I8`/`U8`
       at `0.0 ULP` bitwise parity, `~0 MiB` NumPy staging heap peak (`tracemalloc`), and
       legacy `read_all_into` fallback compatibility.
  2. `fs-b8pw` Part B (`fast_gpt_oss.model`):
     - `_unmap_sparse_trailing_pages` delegates to canonical `fast_shared.sparse_kv.unmap_sparse_trailing_pages`
       (honors `deferred_fence=True` + `_needs_zero_unmap_fence()==True`, omits redundant pre-commit)
       and refreshes `qc._set_packed(qc._sparse.arrays())` after unmap on seal rollback.
     - `FastGptOssModel.forward_b1` captures `swa_backup` unconditionally for `l_seq > eff_chunk`,
       restores FP16 `pos`, wrapped SWA-128 ring (`0.0` diff), and tight-UMA non-defer `qcache`
       on Chunk-1 `BaseException`, and restores partially overwritten `lc["k"]` even when OOM
       occurs before `lc["pos"]`/`lc["idx"]` update (`0.0` diff).
  3. `fs-b8pw` Part C1 (`fast_qwen3.engine._prefill_tail_chunked`):
     - Snapshots & restores `DeltaSlotCache` (`None` zero-copy when `prev_offset == 0`, contiguous
       backup for `fp32` and `int8_ef4` when `prev_offset > 0` and `started_defer`) and non-qcache
       `GrowingKVCache._offset` on forward & seal `BaseException` (`0.0` GDN conv/rec drift).
     - Clears fresh dense `qc._set_packed((None,) * 6)` (`0` leaked packed bytes) and refreshes
       `qc._set_packed(qc._sparse.arrays())` after `_unmap_sparse_trailing_pages`.
  4. `fs-b8pw` Part C2 (`fast_decision_models.kev_mlx`):
     - Verifies `KevMlxBackend._prefill_state_with_prefix_tree` (`compress_gdn_prefix_int8=True`)
       preserves exact `0.0` `rec_state` drift and `0` live `.rec_state` overwrites when
       `tree.insert()` or `tree.attach_snapshot()` fails.
  5. `fs-zl7c` Part C (`fast_gpt_oss.engine` & `fast_gemma4.engine`):
     - `FastGptOssEngine.__init__` `BaseException` cleanup closes `prefix_disk_store`, `model`,
       and `_memory_lifecycle`; LIFO `ExitStack` `close()` runs all teardowns under `KeyboardInterrupt`
       and allows retry when `prefix_disk_store.close()` is interrupted.
     - `FastGemma4Engine.close()` LIFO `ExitStack` closes `prefix_disk_store`, `release_ane_resources`,
       `model.close()`, lazy MLP/PLE refs, and `_memory_lifecycle` even under `KeyboardInterrupt`;
       `self._cache_lock` eliminates live `KeyError` races under concurrent `_on_memory_shed()`.
  6. `fs-gxzj` Part C (`fast_gpt_oss.engine`, `fast_gemma4.engine`, `fast_qwen3.engine`):
     - `FastGptOssEngine` declares & forwards `session_id` (`n_docs == 1`) across non-streaming
       `generate`/`generate_batch`/`_get_or_compute_prefix`/`_match_cached_prefix_for_single`/`_run_b1_single`
       into RAM `PrefixTree` & `PrefixDiskStore`; 40 cold `q4_quarot`/`q8` requests leave
       `circuit_breaker_open == False` and `should_write_snapshots("auto") == True`.
     - `FastGemma4Engine._can_use_prefix_tree` fails closed when `supports_prefix_cache` is `False`
       on engine or model; `_resolve_prefix_kv`/`get_prefix_kv` preserve 1-arg monkeypatch compat
       and forward `session_id` (`n_docs == 1`) from `generate_batch` to tag RAM & disk sessions.
     - `FastQwen3Engine._acquire_growing_sparse_pool` falls back cleanly to dense `(None, None, None)`
       on `SparseKvPagePool` `MemoryError` under `use_placement_sparse="auto"`, while raising on `True`.
"""

from __future__ import annotations

from collections import OrderedDict
import inspect
import json
from pathlib import Path
import struct
import threading
import tracemalloc
from types import SimpleNamespace
from typing import Any, Sequence

import mlx.core as mx
import numpy as np
import pytest

import fast_gpt_oss.engine as gpt_oss_engine_mod
from fast_gpt_oss.engine import FastGptOssEngine
from fast_gpt_oss.model import (
    FastGptOssModel,
    _read_mmap_tensor_mx,
    _unmap_sparse_trailing_pages as gpt_oss_unmap_trailing,
)
import fast_gemma4.engine as gemma4_engine_mod
from fast_gemma4.engine import FastGemma4Engine
import fast_qwen3.engine as qwen3_engine_mod
from fast_qwen3.engine import FastQwen3Engine
from fast_qwen3.model import DeltaSlotCache, GrowingKVCache
from fast_decision_models.kev_mlx import KevMlxBackend
from fast_shared.cold_head import SafeTensorMMap
from fast_shared.kv_quant import QuantizedKVCache
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import ROOT_KEY, PrefixTree, chain_key
import fast_shared.sparse_kv as skv
from fast_shared.sparse_kv import SparseKvPagePool
from test_fs_r585_zjxd_prefix_teardown_cpu import _BhtdSparseMockBackend


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch: pytest.MonkeyPatch) -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    skv.reset_sparse_kv_probe_cache()
    mx.random.seed(20261217)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype_name, shape, raw) in tensors.items():
        end = offset + len(raw)
        header[name] = {"dtype": dtype_name, "shape": list(shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def _pfxd_thread_names() -> list[str]:
    return [
        t.name
        for t in threading.enumerate()
        if t.name.startswith("pfxd_io") or t.name.startswith("pfxd_crc")
    ]


# ---------------------------------------------------------------------------
# 1. `fs-kvj9`: Zero-copy `_read_mmap_tensor_mx` in `fast-gpt-oss/model.py`
# ---------------------------------------------------------------------------


def test_fs_kvj9_read_mmap_tensor_mx_zerocopy_and_parity_cpu(tmp_path: Path) -> None:
    """Verify 0.0 ULP parity across BF16/F16/F32/U32/I8/U8, 0 MiB NumPy staging peak, and fallback."""
    rng = np.random.default_rng(101)
    bf16_u16 = rng.integers(0, 65536, size=(1024, 2048), dtype=np.uint16)  # 4.0 MiB BF16 payload
    f16_arr = rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float16)
    f32_arr = rng.normal(0.0, 1.0, size=(16, 48)).astype(np.float32)
    u32_arr = rng.integers(0, 2**31, size=(64, 16), dtype=np.uint32)
    i8_arr = rng.integers(-128, 128, size=(32, 32), dtype=np.int8)
    u8_arr = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
    vec1d_bf16 = rng.integers(0, 65536, size=(16,), dtype=np.uint16)

    st_path = tmp_path / "weights_kvj9.safetensors"
    _write_safetensors(
        st_path,
        {
            "t_bf16": ("BF16", bf16_u16.shape, bf16_u16.tobytes()),
            "t_f16": ("F16", f16_arr.shape, f16_arr.tobytes()),
            "t_f32": ("F32", f32_arr.shape, f32_arr.tobytes()),
            "t_u32": ("U32", u32_arr.shape, u32_arr.tobytes()),
            "t_i8": ("I8", i8_arr.shape, i8_arr.tobytes()),
            "t_u8": ("U8", u8_arr.shape, u8_arr.tobytes()),
            "t_1d_bf16": ("BF16", vec1d_bf16.shape, vec1d_bf16.tobytes()),
        },
    )

    with SafeTensorMMap(st_path, use_mmap=False, nocache=True) as mm:
        # Verify 0 MiB NumPy staging spike on the 4 MiB BF16 tensor via tracemalloc.
        tracemalloc.start()
        try:
            got_bf16 = _read_mmap_tensor_mx(mm, "t_bf16")
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        mx.eval(got_bf16)
        assert got_bf16.dtype == mx.bfloat16
        assert tuple(got_bf16.shape) == bf16_u16.shape
        assert np.array_equal(np.asarray(got_bf16.view(mx.uint16)), bf16_u16)
        assert peak_bytes < 512 * 1024, (
            f"Expected zero-copy MLX read (< 512 KiB Python/NumPy peak), got {peak_bytes / (1024 * 1024):.2f} MiB"
        )

        got_f16 = _read_mmap_tensor_mx(mm, "t_f16")
        got_f32 = _read_mmap_tensor_mx(mm, "t_f32")
        got_u32 = _read_mmap_tensor_mx(mm, "t_u32")
        got_i8 = _read_mmap_tensor_mx(mm, "t_i8")
        got_u8 = _read_mmap_tensor_mx(mm, "t_u8")
        got_1d = _read_mmap_tensor_mx(mm, "t_1d_bf16")
        mx.eval(got_f16, got_f32, got_u32, got_i8, got_u8, got_1d)

        assert got_f16.dtype == mx.float16
        assert np.array_equal(np.asarray(got_f16).view(np.uint16), f16_arr.view(np.uint16))
        assert got_f32.dtype == mx.float32
        assert np.array_equal(np.asarray(got_f32).view(np.uint32), f32_arr.view(np.uint32))
        assert got_u32.dtype == mx.uint32
        assert np.array_equal(np.asarray(got_u32), u32_arr)
        assert got_i8.dtype == mx.int8
        assert np.array_equal(np.asarray(got_i8), i8_arr)
        assert got_u8.dtype == mx.uint8
        assert np.array_equal(np.asarray(got_u8), u8_arr)
        assert got_1d.dtype == mx.bfloat16 and tuple(got_1d.shape) == (16,)
        assert np.array_equal(np.asarray(got_1d.view(mx.uint16)), vec1d_bf16)

    # Verify fallback path for duck-typed tensors without `read_all_to_mx`.
    raw_u16 = np.array([[0x3F80, 0x4000]], dtype=np.uint16)

    class _LegacyRange:
        kind = "BF16"
        shape = raw_u16.shape

        def read_all_into(self, dst: np.ndarray) -> None:
            dst[...] = raw_u16

    fake_mm = SimpleNamespace(tensor=lambda _k: _LegacyRange())
    fallback_arr = _read_mmap_tensor_mx(fake_mm, "legacy")
    mx.eval(fallback_arr)
    assert fallback_arr.dtype == mx.bfloat16
    assert np.array_equal(np.asarray(fallback_arr.view(mx.uint16)), raw_u16)


# ---------------------------------------------------------------------------
# 2. `fs-b8pw` Part B: `fast-gpt-oss/model.py` sparse unmap + `forward_b1` rollback
# ---------------------------------------------------------------------------


def test_fs_b8pw_b1_unmap_delegates_canonical_and_refreshes_packed_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_unmap_sparse_trailing_pages` uses canonical zero-fence logic and refreshes `_set_packed`."""
    events: list[str] = []

    class _FakePool:
        def __init__(self, *, uncommitted: bool) -> None:
            self.closed = False
            self._lock = threading.RLock()
            self.has_uncommitted_fence = uncommitted
            self._deferred_pages = 0

        def commit_map_fence(self) -> None:
            events.append("commit_map_fence")
            self.has_uncommitted_fence = False

        def begin_unmap_fence(self) -> None:
            events.append("begin_unmap_fence")
            self.has_uncommitted_fence = True

        def unmap_pages(self, buf_id: int, vpages: list[int], *, deferred_fence: bool = False) -> None:
            events.append(f"unmap:{buf_id}:{len(vpages)}:{deferred_fence}")

        def release_pages(self, pages: list[int]) -> int:
            events.append(f"release:{len(pages)}")
            return len(pages)

    class _FakePlane:
        def __init__(self, pool: _FakePool, *, needs_zero: bool) -> None:
            self.pool = pool
            self._closed = False
            self.b_slots = 1
            self.toks_per_page = 16
            self._pages_per_group = 1
            self.pages_per_slot = 2
            self._slot_k_pages: list[list[int | None]] = [[10, 11]]
            self._slot_v_pages: list[list[int | None]] = [[20, 21]]
            self._slot_deferred_pages: list[set[int]] = [set()]
            self._mapped_k_count = 2
            self._mapped_v_count = 2
            self._deferred_page_pairs = 0
            self._k_buf_id = 1
            self._v_buf_id = 2
            self._needs_zero = needs_zero

        def _virt_page(self, sid: int, lp: int) -> int:
            return sid * self.pages_per_slot + lp

        def _invalidate_slot_range(self, sid: int, start_lp: int, end_lp: int) -> None:
            events.append(f"invalidate:{sid}:{start_lp}:{end_lp}")

        def _needs_zero_unmap_fence(self, _vpages: list[int]) -> bool:
            return self._needs_zero

        def _clear_zero_pending_pages(self, _vpages: list[int]) -> None:
            events.append("clear_zero")

    # (a) deferred_fence=True + _needs_zero_unmap_fence()==True MUST emit begin_unmap_fence.
    events.clear()
    p1 = _FakePool(uncommitted=False)
    pl1 = _FakePlane(p1, needs_zero=True)
    freed1 = gpt_oss_unmap_trailing([pl1], keep_tokens=16, deferred_fence=True)
    assert freed1 == 2
    assert "begin_unmap_fence" in events

    # (b) deferred_fence=False + has_uncommitted_fence==True MUST NOT emit redundant commit before begin_unmap_fence.
    events.clear()
    p2 = _FakePool(uncommitted=True)
    pl2 = _FakePlane(p2, needs_zero=False)
    freed2 = gpt_oss_unmap_trailing([pl2], keep_tokens=16, deferred_fence=False)
    assert freed2 == 2
    first_unmap_idx = events.index("begin_unmap_fence")
    assert "commit_map_fence" not in events[:first_unmap_idx], f"Redundant pre-commit before begin_unmap_fence: {events}"

    # (c) Verify `forward_b1` seal-OOM rollback refreshes `qc._set_packed(qc._sparse.arrays())`.
    monkeypatch.setattr("fast_shared.kv_quant.should_defer_seal_bf16_kv", lambda _b: True)
    backend = _BhtdSparseMockBackend(page_size_bytes=4096)
    pool = SparseKvPagePool(max_phys_pages=128, slab_pages=32, page_size_bytes=4096, backend=backend)
    try:
        qc0 = QuantizedKVCache(
            step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True,
            n_sinks=8, n_hot=32, page_size=16,
            sparse_pool=pool, sparse_capacity=256,
        )
        qc1 = QuantizedKVCache(
            step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True,
            n_sinks=8, n_hot=32, page_size=16,
            sparse_pool=pool, sparse_capacity=256,
        )
        # Pre-populate 64 tokens so `_sparse` is already live (`had_sparse=True`, `prev_sealed > 0`).
        k_init = mx.ones((1, 2, 64, 64), dtype=mx.float16)
        v_init = mx.ones((1, 2, 64, 64), dtype=mx.float16)
        qc0.write(k_init, v_init)
        qc1.write(k_init, v_init)
        mx.eval(qc0.k_sink, qc1.k_sink)
        assert qc0._sparse is not None and qc0.n_sealed > 0
        prev_sealed0 = int(qc0.n_sealed)

        set_packed_calls: list[int] = []
        orig_set_packed = qc0._set_packed

        def _spy_set_packed(arrs: tuple[Any, ...]) -> None:
            set_packed_calls.append(len(arrs))
            orig_set_packed(arrs)

        qc0._set_packed = _spy_set_packed  # type: ignore[method-assign]

        def _fail_seal1(*_a: Any, **_kw: Any) -> int:
            raise MemoryError("synthetic layer-1 sparse seal OOM")

        qc1.seal_deferred_prefill = _fail_seal1  # type: ignore[method-assign]

        model = object.__new__(FastGptOssModel)
        model.n_kv = 2
        model.hd = 64
        model._resolve_prefill_chunk = lambda l_seq, prefill_chunk_size=None: 4  # type: ignore[method-assign]

        def _fake_chunk(toks: mx.array, cache: list[dict[str, Any]], *, last_only: bool = True, skip_lm_head: bool = False) -> mx.array | None:
            s = int(toks.shape[1])
            k_c = mx.full((1, 2, s, 64), 2.0, dtype=mx.float16)
            v_c = mx.full((1, 2, s, 64), 3.0, dtype=mx.float16)
            for lc in cache:
                qc = lc["qcache"]
                qc.write(k_c, v_c)
                lc["pos"] = int(qc.offset)
            return None if skip_lm_head else mx.zeros((1, 1 if last_only else s, 8), dtype=mx.float16)

        model._forward_b1_single_chunk = _fake_chunk  # type: ignore[method-assign]
        cache = [
            {"is_full": True, "qcache": qc0, "pos": int(qc0.offset), "k": None, "v": None},
            {"is_full": True, "qcache": qc1, "pos": int(qc1.offset), "k": None, "v": None},
        ]
        set_packed_calls.clear()
        with pytest.raises(MemoryError, match="synthetic layer-1 sparse seal OOM"):
            model.forward_b1(mx.zeros((1, 40), dtype=mx.int32), cache, last_only=True)

        assert qc0.offset == 64 and qc1.offset == 64
        assert qc0.n_sealed == prev_sealed0
        assert len(set_packed_calls) >= 2, (
            "Expected _set_packed to be called during seal AND again after _unmap_sparse_trailing_pages on rollback"
        )
        qc0.close()
        qc1.close()
    finally:
        pool.close()


def test_fs_b8pw_b2_forward_b1_non_defer_fp16_q4_and_partial_swa_rollback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify forward_b1 restores FP16, wrapped SWA-128, tight-UMA Q4 non-defer, and partial SWA writes."""
    import fast_shared.kv_quant as kvq

    def _make_swa_layer(cap: int, pos: int, idx: int, fill_seed: int) -> dict[str, Any]:
        rng = np.random.default_rng(fill_seed)
        k_buf = mx.array(rng.normal(0.0, 1.0, size=(1, 2, cap, 64)).astype(np.float16))
        v_buf = mx.array(rng.normal(0.0, 1.0, size=(1, 2, cap, 64)).astype(np.float16))
        mx.eval(k_buf, v_buf)
        return {"is_full": False, "k": k_buf, "v": v_buf, "pos": pos, "idx": idx, "cap": cap}

    def _chrono_swa(lc: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        cap = int(lc["cap"])
        valid = min(int(lc["pos"]), cap)
        ring_idx = mx.arange(int(lc["idx"]) - valid, int(lc["idx"]), dtype=mx.int32) % cap
        kc = mx.contiguous(mx.take(lc["k"], ring_idx, axis=2))
        vc = mx.contiguous(mx.take(lc["v"], ring_idx, axis=2))
        mx.eval(kc, vc)
        return np.asarray(kc, dtype=np.float32), np.asarray(vc, dtype=np.float32)

    # (a) FP16 + wrapped SWA-128 (`started_defer == []`): Chunk-1 fails after Layer 0 advanced.
    model = object.__new__(FastGptOssModel)
    model.n_kv = 2
    model.hd = 64
    model._resolve_prefill_chunk = lambda l_seq, prefill_chunk_size=None: 4  # type: ignore[method-assign]

    cap = 128
    base_pos = 150
    swa_lc = _make_swa_layer(cap, base_pos, 22, fill_seed=7)
    orig_swa_k, orig_swa_v = _chrono_swa(swa_lc)
    fp16_lc = {
        "is_full": True,
        "k": mx.zeros((1, 2, 200, 64), dtype=mx.float16),
        "v": mx.zeros((1, 2, 200, 64), dtype=mx.float16),
        "pos": base_pos,
    }
    cache_fp16 = [fp16_lc, swa_lc]
    chunk_calls = [0]

    def _chunk_fail_on_second(toks: mx.array, cache: list[dict[str, Any]], *, last_only: bool = True, skip_lm_head: bool = False) -> mx.array | None:
        chunk_calls[0] += 1
        s = int(toks.shape[1])
        # Layer 0 (FP16) always advances before Layer 1 fails on chunk 2.
        off0 = int(cache[0]["pos"])
        cache[0]["k"][:, :, off0 : off0 + s, :] = mx.full((1, 2, s, 64), 9.0, dtype=mx.float16)
        cache[0]["pos"] = off0 + s
        if chunk_calls[0] == 2:
            raise RuntimeError("synthetic FP16 chunk-1 failure")
        # Chunk 1 mutates wrapped SWA ring with poison values (357.0).
        cache[1]["k"][:, :, :cap, :] = mx.full((1, 2, cap, 64), 357.0, dtype=mx.float16)
        cache[1]["v"][:, :, :cap, :] = mx.full((1, 2, cap, 64), -357.0, dtype=mx.float16)
        cache[1]["pos"] = int(cache[1]["pos"]) + s
        cache[1]["idx"] = cap
        return None if skip_lm_head else mx.zeros((1, 1, 8), dtype=mx.float16)

    model._forward_b1_single_chunk = _chunk_fail_on_second  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="synthetic FP16 chunk-1 failure"):
        model.forward_b1(mx.zeros((1, 8), dtype=mx.int32), cache_fp16, last_only=True)

    assert cache_fp16[0]["pos"] == base_pos
    assert cache_fp16[1]["pos"] == base_pos
    got_swa_k, got_swa_v = _chrono_swa(cache_fp16[1])
    assert float(np.max(np.abs(got_swa_k - orig_swa_k))) == 0.0
    assert float(np.max(np.abs(got_swa_v - orig_swa_v))) == 0.0

    # (b) Tight-UMA Q4 non-defer (`should_defer_seal_bf16_kv == False`, `started_defer == []`):
    #     Chunk-1 fails on Layer 2 after Layer 0 & SWA Layer 1 advanced.
    monkeypatch.setattr(kvq, "should_defer_seal_bf16_kv", lambda *_a, **_kw: False)
    qc_a = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    qc_b = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    k6 = mx.ones((1, 2, 6, 64), dtype=mx.float16)
    v6 = mx.ones((1, 2, 6, 64), dtype=mx.float16)
    qc_a.write(k6, v6)
    qc_b.write(k6, v6)
    mx.eval(qc_a.k_sink, qc_b.k_sink)
    swa_q4 = _make_swa_layer(16, 6, 6, fill_seed=19)
    orig_q4_swa_k, orig_q4_swa_v = _chrono_swa(swa_q4)
    cache_q4 = [
        {"is_full": True, "qcache": qc_a, "pos": 6, "k": None, "v": None},
        swa_q4,
        {"is_full": True, "qcache": qc_b, "pos": 6, "k": None, "v": None},
    ]
    q4_calls = [0]

    def _chunk_q4_fail(toks: mx.array, cache: list[dict[str, Any]], *, last_only: bool = True, skip_lm_head: bool = False) -> mx.array | None:
        q4_calls[0] += 1
        s = int(toks.shape[1])
        kw = mx.full((1, 2, s, 64), 4.0, dtype=mx.float16)
        vw = mx.full((1, 2, s, 64), 5.0, dtype=mx.float16)
        cache[0]["qcache"].write(kw, vw)
        cache[0]["pos"] = int(cache[0]["qcache"].offset)
        cache[1]["k"][:, :, :6, :] = mx.full((1, 2, 6, 64), 99.0, dtype=mx.float16)
        cache[1]["pos"] = int(cache[1]["pos"]) + s
        cache[1]["idx"] = int(cache[1]["idx"]) + s
        if q4_calls[0] == 2:
            raise MemoryError("synthetic tight-UMA Q4 chunk-1 OOM")
        cache[2]["qcache"].write(kw, vw)
        cache[2]["pos"] = int(cache[2]["qcache"].offset)
        return None if skip_lm_head else mx.zeros((1, 1, 8), dtype=mx.float16)

    model._forward_b1_single_chunk = _chunk_q4_fail  # type: ignore[method-assign]
    with pytest.raises(MemoryError, match="synthetic tight-UMA Q4 chunk-1 OOM"):
        model.forward_b1(mx.zeros((1, 8), dtype=mx.int32), cache_q4, last_only=True)

    assert cache_q4[0]["pos"] == 6 and qc_a.offset == 6
    assert cache_q4[1]["pos"] == 6
    assert cache_q4[2]["pos"] == 6 and qc_b.offset == 6
    got_q4_swa_k, got_q4_swa_v = _chrono_swa(cache_q4[1])
    assert float(np.max(np.abs(got_q4_swa_k - orig_q4_swa_k))) == 0.0
    assert float(np.max(np.abs(got_q4_swa_v - orig_q4_swa_v))) == 0.0

    # (c) Partial SWA write OOM BETWEEN `lc["k"]` write and `lc["pos"]`/`lc["idx"]` update!
    swa_partial = _make_swa_layer(16, 6, 6, fill_seed=29)
    orig_part_k, orig_part_v = _chrono_swa(swa_partial)
    cache_partial = [swa_partial]

    def _chunk_partial_swa_oom(toks: mx.array, cache: list[dict[str, Any]], *, last_only: bool = True, skip_lm_head: bool = False) -> mx.array | None:
        # Overwrite `lc["k"]` with 610.0 WITHOUT advancing `lc["pos"]` or `lc["idx"]`, then raise OOM!
        cache[0]["k"][:, :, :6, :] = mx.full((1, 2, 6, 64), 610.0, dtype=mx.float16)
        mx.eval(cache[0]["k"])
        raise MemoryError("OOM between lc['k'] write and lc['pos'] update")

    model._forward_b1_single_chunk = _chunk_partial_swa_oom  # type: ignore[method-assign]
    with pytest.raises(MemoryError, match="OOM between"):
        model.forward_b1(mx.zeros((1, 8), dtype=mx.int32), cache_partial, last_only=True)

    assert cache_partial[0]["pos"] == 6 and cache_partial[0]["idx"] == 6
    got_part_k, got_part_v = _chrono_swa(cache_partial[0])
    assert float(np.max(np.abs(got_part_k - orig_part_k))) == 0.0
    assert float(np.max(np.abs(got_part_v - orig_part_v))) == 0.0


# ---------------------------------------------------------------------------
# 3. `fs-b8pw` Part C1: `fast-qwen3/engine.py:_prefill_tail_chunked` rollback
# ---------------------------------------------------------------------------


def test_fs_b8pw_c1_qwen3_prefill_tail_chunked_gdn_and_dense_sparse_rollback_cpu() -> None:
    """Verify Qwen3 `_prefill_tail_chunked` restores GDN (`fp32` + `int8_ef4`), BF16 offset, dense & sparse KV."""
    eng = object.__new__(FastQwen3Engine)
    eng._is_low_ram = False
    eng._is_apple10 = False

    # (a) Fresh cache (`prev_offset == 0`): Layer-1 seal OOM -> GDN reset to None, dense kv0 0 leaked bytes, BF16 _offset=0.
    gdn0 = DeltaSlotCache(state_mode="fp32")
    kv0 = GrowingKVCache(step=32, kv_i8="q4_quarot")
    kv1 = GrowingKVCache(step=32, kv_i8="q4_quarot")
    kv_bf = GrowingKVCache(step=32, kv_i8="bf16")
    assert kv0._qcache is not None and kv1._qcache is not None

    def _fail_seal_kv1(*_a: Any, **_kw: Any) -> int:
        raise MemoryError("synthetic qwen3 layer-1 seal OOM")

    kv1._qcache.seal_deferred_prefill = _fail_seal_kv1  # type: ignore[method-assign]

    def _fake_fwd_fresh(toks: mx.array, cache: list[Any]) -> mx.array:
        s = int(toks.shape[1])
        cache[0].conv_state = mx.full((1, 3, 64), 30.0, dtype=mx.bfloat16)
        cache[0].rec_state = mx.full((1, 2, 16, 32), 300.0, dtype=mx.float32)
        k_in = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
        v_in = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
        cache[1]._qcache.write(k_in, v_in)
        cache[2]._qcache.write(k_in, v_in)
        cache[3]._write_bf16(k_in, v_in)
        return mx.zeros((1, s, 16), dtype=mx.bfloat16)

    eng.model = SimpleNamespace(
        cfg=SimpleNamespace(num_key_value_heads=2, head_dim=64, is_moe=False, hidden_size=16),
        forward_hidden=_fake_fwd_fresh,
    )
    cache_fresh: list[Any] = [gdn0, kv0, kv1, kv_bf]
    with pytest.raises(MemoryError, match="synthetic qwen3 layer-1 seal OOM"):
        eng._prefill_tail_chunked(
            cache_fresh,
            list(range(80)),
            chunk_size=40,
            defer_seal=True,
            uma_headroom_bytes=16 << 30,
        )

    assert gdn0.conv_state is None
    assert gdn0.rec_state is None
    assert kv0._qcache.offset == 0 and kv1._qcache.offset == 0
    assert kv0._qcache.k_w is None and kv0._qcache.k_s is None and kv0._qcache.k_b is None
    assert kv0._qcache.v_w is None and kv0._qcache.v_s is None and kv0._qcache.v_b is None
    assert kv_bf._offset == 0 and kv_bf.keys is None and kv_bf.values is None

    # (b) Warm cache (`prev_offset > 0` with `started_defer`) across BOTH `fp32` and `int8_ef4` GDN:
    #     Chunk-2 forward OOM AND Layer-1 seal OOM must preserve exact 0.0 conv/rec drift!
    rng = np.random.default_rng(303)
    for gdn_mode in ("fp32", "int8_ef4"):
        gdn_w = DeltaSlotCache(state_mode=gdn_mode)
        init_conv = mx.array(rng.normal(0.0, 0.5, size=(1, 3, 64)).astype(np.float32), dtype=mx.bfloat16)
        init_rec = mx.array(rng.normal(0.0, 0.5, size=(1, 2, 16, 32)).astype(np.float32), dtype=mx.float32)
        gdn_w.conv_state = init_conv
        gdn_w.rec_state = init_rec
        mx.eval(*gdn_w.eval_arrays())
        orig_conv_np = np.asarray(gdn_w.conv_state.astype(mx.float32)).copy()
        orig_rec_np = np.asarray(gdn_w.rec_state.astype(mx.float32)).copy()

        kv_w0 = GrowingKVCache(step=32, kv_i8="q4_quarot")
        kv_w1 = GrowingKVCache(step=32, kv_i8="q4_quarot")
        kv_wbf = GrowingKVCache(step=32, kv_i8="bf16")
        assert kv_w0._qcache is not None and kv_w1._qcache is not None
        k_pre = mx.ones((1, 2, 48, 64), dtype=mx.bfloat16)
        v_pre = mx.ones((1, 2, 48, 64), dtype=mx.bfloat16)
        kv_w0._qcache.write(k_pre, v_pre)
        kv_w1._qcache.write(k_pre, v_pre)
        kv_wbf._write_bf16(k_pre, v_pre)
        mx.eval(kv_w0._qcache.k_sink, kv_w1._qcache.k_sink, kv_wbf.keys)

        fwd_calls = [0]

        def _fwd_fail_chunk2(toks: mx.array, cache: list[Any], _calls: list[int] = fwd_calls) -> mx.array:
            _calls[0] += 1
            s = int(toks.shape[1])
            cache[0].conv_state = mx.full((1, 3, 64), 77.0, dtype=mx.bfloat16)
            cache[0].rec_state = mx.full((1, 2, 16, 32), 777.0, dtype=mx.float32)
            k_in = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
            v_in = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
            cache[1]._qcache.write(k_in, v_in)
            cache[2]._qcache.write(k_in, v_in)
            cache[3]._write_bf16(k_in, v_in)
            if _calls[0] == 2:
                raise MemoryError("synthetic chunk-2 forward OOM")
            return mx.zeros((1, s, 16), dtype=mx.bfloat16)

        eng.model = SimpleNamespace(
            cfg=SimpleNamespace(num_key_value_heads=2, head_dim=64, is_moe=False, hidden_size=16),
            forward_hidden=_fwd_fail_chunk2,
        )
        with pytest.raises(MemoryError, match="synthetic chunk-2 forward OOM"):
            eng._prefill_tail_chunked(
                [gdn_w, kv_w0, kv_w1, kv_wbf],
                list(range(64)),
                chunk_size=32,
                defer_seal=True,
                uma_headroom_bytes=16 << 30,
            )

        assert float(np.max(np.abs(np.asarray(gdn_w.conv_state.astype(mx.float32)) - orig_conv_np))) == 0.0
        assert float(np.max(np.abs(np.asarray(gdn_w.rec_state.astype(mx.float32)) - orig_rec_np))) == 0.0
        assert kv_w0._qcache.offset == 48 and kv_w1._qcache.offset == 48
        assert kv_wbf._offset == 48

        # Now also test Layer-1 seal OOM on warm cache (`prev_offset == 48`) for the same GDN mode!
        kv_w1._qcache.seal_deferred_prefill = lambda *_a, **_kw: (_ for _ in ()).throw(  # type: ignore[method-assign]
            MemoryError("synthetic warm layer-1 seal OOM")
        )

        def _fwd_warm_ok(toks: mx.array, cache: list[Any]) -> mx.array:
            s = int(toks.shape[1])
            cache[0].conv_state = mx.full((1, 3, 64), 88.0, dtype=mx.bfloat16)
            cache[0].rec_state = mx.full((1, 2, 16, 32), 888.0, dtype=mx.float32)
            k_in = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
            v_in = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
            cache[1]._qcache.write(k_in, v_in)
            cache[2]._qcache.write(k_in, v_in)
            cache[3]._write_bf16(k_in, v_in)
            return mx.zeros((1, s, 16), dtype=mx.bfloat16)

        eng.model = SimpleNamespace(
            cfg=SimpleNamespace(num_key_value_heads=2, head_dim=64, is_moe=False, hidden_size=16),
            forward_hidden=_fwd_warm_ok,
        )
        with pytest.raises(MemoryError, match="synthetic warm layer-1 seal OOM"):
            eng._prefill_tail_chunked(
                [gdn_w, kv_w0, kv_w1, kv_wbf],
                list(range(64)),
                chunk_size=32,
                defer_seal=True,
                uma_headroom_bytes=16 << 30,
            )

        assert float(np.max(np.abs(np.asarray(gdn_w.conv_state.astype(mx.float32)) - orig_conv_np))) == 0.0
        assert float(np.max(np.abs(np.asarray(gdn_w.rec_state.astype(mx.float32)) - orig_rec_np))) == 0.0
        assert kv_w0._qcache.offset == 48 and kv_w1._qcache.offset == 48
        assert kv_wbf._offset == 48

    # (c) Placement-sparse warm cache Layer-1 seal OOM calls `qc._set_packed(qc._sparse.arrays())` after unmap.
    sp_backend = _BhtdSparseMockBackend(page_size_bytes=4096)
    pool = SparseKvPagePool(max_phys_pages=128, slab_pages=32, page_size_bytes=4096, backend=sp_backend)
    try:
        kv_sp0 = GrowingKVCache(step=32, kv_i8="q4_quarot", sparse_pool=pool, sparse_capacity=256)
        kv_sp1 = GrowingKVCache(step=32, kv_i8="q4_quarot", sparse_pool=pool, sparse_capacity=256)
        assert kv_sp0._qcache is not None and kv_sp1._qcache is not None
        kv_sp0._qcache.page_size = 16
        kv_sp1._qcache.page_size = 16
        k64 = mx.ones((1, 2, 64, 64), dtype=mx.bfloat16)
        v64 = mx.ones((1, 2, 64, 64), dtype=mx.bfloat16)
        kv_sp0._qcache.write(k64, v64)
        kv_sp1._qcache.write(k64, v64)
        mx.eval(kv_sp0._qcache.k_sink, kv_sp1._qcache.k_sink)
        assert kv_sp0._qcache._sparse is not None and kv_sp0._qcache.n_sealed > 0

        packed_calls: list[int] = []
        orig_sp = kv_sp0._qcache._set_packed

        def _spy_sp(arrs: tuple[Any, ...]) -> None:
            packed_calls.append(len(arrs))
            orig_sp(arrs)

        kv_sp0._qcache._set_packed = _spy_sp  # type: ignore[method-assign]
        kv_sp1._qcache.seal_deferred_prefill = lambda *_a, **_kw: (_ for _ in ()).throw(  # type: ignore[method-assign]
            MemoryError("synthetic sparse seal OOM")
        )

        def _fwd_sp(toks: mx.array, cache: list[Any]) -> mx.array:
            s = int(toks.shape[1])
            k_in = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
            v_in = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
            cache[0]._qcache.write(k_in, v_in)
            cache[1]._qcache.write(k_in, v_in)
            return mx.zeros((1, s, 16), dtype=mx.bfloat16)

        eng.model = SimpleNamespace(
            cfg=SimpleNamespace(num_key_value_heads=2, head_dim=64, is_moe=False, hidden_size=16),
            forward_hidden=_fwd_sp,
        )
        packed_calls.clear()
        with pytest.raises(MemoryError, match="synthetic sparse seal OOM"):
            eng._prefill_tail_chunked(
                [kv_sp0, kv_sp1],
                list(range(40)),
                chunk_size=20,
                defer_seal=True,
                uma_headroom_bytes=16 << 30,
            )
        assert kv_sp0._qcache.offset == 64 and kv_sp1._qcache.offset == 64
        assert len(packed_calls) >= 2
        kv_sp0.close()
        kv_sp1.close()
    finally:
        pool.close()


# ---------------------------------------------------------------------------
# 4. `fs-b8pw` Part C2: `KevMlxBackend._prefill_state_with_prefix_tree`
# ---------------------------------------------------------------------------


def test_fs_b8pw_c2_kev_prefill_publish_failure_zero_rec_state_drift_cpu() -> None:
    """Verify KevMlxBackend leaves exact 0.0 rec_state drift on insert/attach_snapshot failure with compress_int8=True."""
    rng = np.random.default_rng(404)

    class _SpyRecCache:
        def __init__(self) -> None:
            self.conv_state: Any = None
            self._rec_state: Any = None
            self.setter_calls_after_fwd = 0
            self.track_writes = False

        @property
        def rec_state(self) -> Any:
            return self._rec_state

        @rec_state.setter
        def rec_state(self, val: Any) -> None:
            if self.track_writes:
                self.setter_calls_after_fwd += 1
            self._rec_state = val

    class _KvSlot:
        def __init__(self) -> None:
            self.keys: Any = None
            self.values: Any = None
            self.offset: int = 0

    for fail_mode in ("insert", "attach"):
        recorded_orig_bits: dict[int, np.ndarray] = {}

        class _FakeBackbone:
            def make_cache(self) -> list[Any]:
                return [_SpyRecCache(), _SpyRecCache(), _KvSlot()]

            def __call__(self, toks: mx.array, cache: list[Any], *, write_state: bool = True) -> mx.array:
                s = int(toks.shape[1])
                for l_idx in (0, 1):
                    cache[l_idx].conv_state = mx.array(rng.normal(0.0, 0.3, size=(1, 3, 64)).astype(np.float32), dtype=mx.bfloat16)
                    rs = mx.array(rng.normal(0.0, 0.7, size=(1, 2, 16, 64)).astype(np.float32), dtype=mx.float32)
                    cache[l_idx].rec_state = rs
                    mx.eval(cache[l_idx].conv_state, cache[l_idx].rec_state)
                    recorded_orig_bits[l_idx] = np.asarray(cache[l_idx].rec_state).view(np.uint32).copy()
                    cache[l_idx].track_writes = True
                cache[2].keys = mx.ones((1, 2, cache[2].offset + s, 64), dtype=mx.bfloat16)
                cache[2].values = mx.ones((1, 2, cache[2].offset + s, 64), dtype=mx.bfloat16)
                cache[2].offset += s
                return mx.zeros((1, s, 16), dtype=mx.bfloat16)

        backend = object.__new__(KevMlxBackend)
        backend._mx = mx
        backend._np = np
        backend.backbone = _FakeBackbone()
        backend._linear_layer_indices = [0, 1]
        backend._full_layer_indices = [2]
        backend.compress_gdn_prefix_int8 = True
        backend.prefix_snapshot_stride = 1
        backend.profile = "auto"

        if fail_mode == "insert":
            # Tiny budget rejects insert().
            backend.prefix_tree = PrefixTree(chunk_tokens=16, byte_budget=64, admission_min_hits=1)
        else:
            pt = PrefixTree(chunk_tokens=16, byte_budget=64 << 20, admission_min_hits=1)
            pt.attach_snapshot = lambda *_a, **_kw: False  # type: ignore[method-assign]
            backend.prefix_tree = pt

        cache_out = backend._prefill_state_with_prefix_tree(list(range(16)))
        assert backend.prefix_tree.node_count == 0
        for l_idx in (0, 1):
            slot = cache_out[l_idx]
            assert slot.setter_calls_after_fwd == 0
            after_bits = np.asarray(slot.rec_state).view(np.uint32)
            assert np.array_equal(after_bits, recorded_orig_bits[l_idx]), f"Drift on fail_mode={fail_mode} L{l_idx}"


# ---------------------------------------------------------------------------
# 5. `fs-zl7c` Part C: `FastGptOssEngine` & `FastGemma4Engine` teardown + lock
# ---------------------------------------------------------------------------


def test_fs_zl7c_c_gpt_oss_init_baseexception_and_exitstack_close_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FastGptOssEngine.__init__ BaseException cleanup and LIFO ExitStack close/retry."""
    # (a) LIFO ExitStack close(): KeyboardInterrupt in model.close() STILL closes prefix_disk_store & lifecycle!
    events: list[str] = []
    eng = object.__new__(FastGptOssEngine)
    eng._lock = threading.RLock()
    eng._wired_limit_restored = False
    eng._prefix_cache = OrderedDict({"a": 1})
    eng._grammar_cache = OrderedDict({"b": 2})

    pds_real = PrefixDiskStore(tmp_path / "gpt_oss_pds_ki", disk_byte_budget=2 << 20)
    orig_pds_close = pds_real.close

    def _spy_pds_close() -> None:
        events.append("pds_close")
        orig_pds_close()

    pds_real.close = _spy_pds_close  # type: ignore[method-assign]
    eng.prefix_disk_store = pds_real
    eng.prefix_tree = PrefixTree(chunk_tokens=16, byte_budget=1 << 20, disk_store=pds_real)
    eng._memory_lifecycle = SimpleNamespace(close=lambda: events.append("lifecycle_close"))
    eng.model = SimpleNamespace(close=lambda: (events.append("model_close"), (_ for _ in ()).throw(KeyboardInterrupt("ki-model"))))

    with pytest.raises(KeyboardInterrupt, match="ki-model"):
        eng.close()

    assert "pds_close" in events
    assert "model_close" in events
    assert "lifecycle_close" in events
    assert events.index("pds_close") < events.index("model_close") < events.index("lifecycle_close")
    assert eng.prefix_disk_store is pds_real
    assert id(pds_real) in getattr(eng, "_closed_disk_store_ids", set())
    assert _pfxd_thread_names() == []

    # (b) Interrupted prefix_disk_store.close() STILL runs model.close() + lifecycle.close() AND allows retry!
    events2: list[str] = []
    eng2 = object.__new__(FastGptOssEngine)
    eng2._lock = threading.RLock()
    eng2._wired_limit_restored = False
    pds_attempts = [0]

    def _flaky_pds_close() -> None:
        pds_attempts[0] += 1
        events2.append(f"pds_close_{pds_attempts[0]}")
        if pds_attempts[0] == 1:
            raise KeyboardInterrupt("ki-pds-first")

    flaky_pds = SimpleNamespace(close=_flaky_pds_close)
    eng2.prefix_disk_store = flaky_pds
    eng2.prefix_tree = None
    eng2.model = SimpleNamespace(close=lambda: events2.append("model_close"))
    eng2._memory_lifecycle = SimpleNamespace(close=lambda: events2.append("lifecycle_close"))

    with pytest.raises(KeyboardInterrupt, match="ki-pds-first"):
        eng2.close()

    assert events2 == ["pds_close_1", "model_close", "lifecycle_close"]
    assert eng2.prefix_disk_store is flaky_pds  # Not marked closed because close() failed!
    assert id(flaky_pds) not in getattr(eng2, "_closed_disk_store_ids", set())

    # Retry succeeds and marks store closed; 3rd call is idempotent while keeping telemetry readable.
    eng2.close()
    assert pds_attempts[0] == 2
    assert eng2.prefix_disk_store is flaky_pds
    assert id(flaky_pds) in getattr(eng2, "_closed_disk_store_ids", set())
    eng2.close()
    assert pds_attempts[0] == 2

    # (c) FastGptOssEngine.__init__ KeyboardInterrupt during warmup closes PrefixDiskStore, model & lifecycle!
    init_events: list[str] = []
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text("{}", encoding="utf-8")

    class _FakePaths:
        vocab_remap_npz = None

        def resolve_model_dir(self, model_dir: Any, **_kw: Any) -> Path:
            return tmp_path

        def resolve_tokenizer_json(self, _d: Path) -> Path:
            return tok_path

    class _FakeLifecycle:
        def __init__(self, **_kw: Any) -> None:
            self.governor = SimpleNamespace(shed_cooldown_sec=5.0, _lock=threading.RLock())
            self.reclaimer = SimpleNamespace(uma_pressure_fraction=0.78)
            self.prev_cache_limit_bytes = 123
            self.prev_wired_limit_bytes = 456

        def enter(self) -> "_FakeLifecycle":
            init_events.append("lc_enter")
            return self

        def register_shed_callback(self, _cb: Any) -> None:
            init_events.append("lc_reg_shed")

        def close(self) -> None:
            init_events.append("lc_close")

    class _FakeTok:
        final_channel_seq = (1, 2)

        def __init__(self, _p: Path) -> None:
            pass

        def encode(self, _s: str) -> list[int]:
            return [3]

    class _FakeModel:
        num_layers = 2
        num_local_experts = 2
        H = 64
        d_ff = 64
        q_dim = 64
        kv_dim = 64
        vocab_n = 16
        lm_quant = False
        lm_bits = 16
        emb_quant = False
        emb_bits = 16
        is_omx_xort = False

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            init_events.append("model_init")

        def close(self) -> None:
            init_events.append("model_close")

    created_pds: list[PrefixDiskStore] = []
    orig_pds_cls = PrefixDiskStore

    class _SpyPDS(orig_pds_cls):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            created_pds.append(self)

        def close(self) -> None:
            init_events.append("pds_close")
            super().close()

    monkeypatch.setattr(gpt_oss_engine_mod, "resolve_paths", lambda _h=None: _FakePaths())
    monkeypatch.setattr(gpt_oss_engine_mod, "EngineMemoryLifecycle", _FakeLifecycle)
    monkeypatch.setattr(gpt_oss_engine_mod, "FastGptOssTokenizer", _FakeTok)
    monkeypatch.setattr(gpt_oss_engine_mod, "FastGptOssModel", _FakeModel)
    import fast_shared.prefix_disk as pd_mod

    monkeypatch.setattr(pd_mod, "PrefixDiskStore", _SpyPDS)
    monkeypatch.setattr(
        FastGptOssEngine,
        "warmup",
        lambda self: (_ for _ in ()).throw(KeyboardInterrupt("ki-during-init-warmup")),
    )

    with pytest.raises(KeyboardInterrupt, match="ki-during-init-warmup"):
        FastGptOssEngine(
            model_dir=tmp_path,
            prefix_cache_mb=1,
            prefix_disk_dir=tmp_path / "init_disk",
            warmup=True,
        )

    assert len(created_pds) == 1
    assert "pds_close" in init_events
    assert "model_close" in init_events
    assert "lc_close" in init_events
    assert _pfxd_thread_names() == []


def test_fs_zl7c_c_gemma4_exitstack_close_and_memory_shed_concurrency_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FastGemma4Engine LIFO ExitStack close under KI and _cache_lock concurrency safety."""
    # (a) KI inside release_ane_resources() STILL closes prefix_disk_store, model.close(), lazy MLP/PLE, lifecycle!
    events: list[str] = []
    eng = object.__new__(FastGemma4Engine)
    eng._cache_lock = threading.RLock()
    eng._session_drafters = OrderedDict()
    eng._grammar_cache = {"k": object()}
    eng._b1_slot_cache_buf = {"layers": [1]}

    pds_real = PrefixDiskStore(tmp_path / "gemma4_pds_ki", disk_byte_budget=2 << 20)
    orig_close = pds_real.close

    def _spy_pds() -> None:
        events.append("pds_close")
        orig_close()

    pds_real.close = _spy_pds  # type: ignore[method-assign]
    eng.prefix_disk_store = pds_real
    eng.prefix_tree = PrefixTree(chunk_tokens=16, byte_budget=1 << 20, disk_store=pds_real)

    fake_model = SimpleNamespace(
        _ple_mmap_i8=object(),
        _ple_mmap_scales=object(),
        release_lazy_bf16_mlp_weights=lambda: events.append("release_lazy_mlp"),
        close=lambda: events.append("model_close"),
    )
    eng.model = fake_model
    eng._memory_lifecycle = SimpleNamespace(
        close=lambda *, clear_cache=True: events.append(f"lifecycle_close:{clear_cache}")
    )
    eng.release_ane_resources = lambda: (  # type: ignore[method-assign]
        events.append("release_ane"),
        (_ for _ in ()).throw(KeyboardInterrupt("ki-ane")),
    )

    with pytest.raises(KeyboardInterrupt, match="ki-ane"):
        eng.close()

    assert "pds_close" in events
    assert "release_ane" in events
    assert "release_lazy_mlp" in events
    assert "model_close" in events
    assert "lifecycle_close:True" in events
    assert fake_model._ple_mmap_i8 is None and fake_model._ple_mmap_scales is None
    assert eng.prefix_disk_store is pds_real
    assert id(pds_real) in getattr(eng, "_closed_disk_store_ids", set())
    assert eng._grammar_cache == {}
    assert eng._b1_slot_cache_buf is None
    assert _pfxd_thread_names() == []

    # (b) KI inside prefix_disk_store.close() preserves retryability while still running remaining callbacks.
    events2: list[str] = []
    eng2 = object.__new__(FastGemma4Engine)
    pds_tries = [0]

    def _flaky_gemma_pds() -> None:
        pds_tries[0] += 1
        events2.append(f"pds_{pds_tries[0]}")
        if pds_tries[0] == 1:
            raise KeyboardInterrupt("ki-gemma-pds")

    flaky = SimpleNamespace(close=_flaky_gemma_pds)
    eng2.prefix_disk_store = flaky
    eng2.prefix_tree = None
    eng2.model = SimpleNamespace(close=lambda: events2.append("model_close"))
    eng2.release_ane_resources = lambda: events2.append("release_ane")  # type: ignore[method-assign]
    eng2._memory_lifecycle = SimpleNamespace(close=lambda **_kw: events2.append("lifecycle_close"))

    with pytest.raises(KeyboardInterrupt, match="ki-gemma-pds"):
        eng2.close()
    assert events2 == ["pds_1", "release_ane", "model_close", "lifecycle_close"]
    assert eng2.prefix_disk_store is flaky
    assert id(flaky) not in getattr(eng2, "_closed_disk_store_ids", set())

    eng2.close()
    assert pds_tries[0] == 2
    assert eng2.prefix_disk_store is flaky
    assert id(flaky) in getattr(eng2, "_closed_disk_store_ids", set())
    eng2.close()
    assert pds_tries[0] == 2

    # (c) Concurrent stress test: _on_memory_shed() vs get_or_create_session_drafter / clear / b1_slot_cache / grammar!
    eng_race = object.__new__(FastGemma4Engine)
    eng_race._session_drafters = OrderedDict()
    eng_race._max_drafter_sessions = 4
    eng_race._session_drafter_max_bytes = 65_536
    eng_race._ephemeral_suffix_drafter = None
    eng_race._grammar_cache = {}
    eng_race._reuse_b1_slot_cache = True
    eng_race._is_low_ram = False
    eng_race._b1_slot_cache_buf = None
    eng_race._b1_slot_cache_hits = 0
    eng_race._b1_slot_cache_misses = 0
    eng_race.canon_bpe_tier_a = True
    eng_race.tokenizer = SimpleNamespace()
    eng_race.model = SimpleNamespace(
        window_size=512,
        new_to_old=None,
        make_slot_cache=lambda pkv, **kw: {
            "batch_size": 1,
            "swa_cap": kw["swa_ring_cap"],
            "kv_i8": kw["kv_i8"],
            "kv_sketch_k": None,
            "full_cap": kw["doc_cap_full"] + kw["drain_slack"],
            "doc_cap_full": kw["doc_cap_full"],
            "l_sys": pkv["l_sys"],
            "k_sys": pkv["k_sys"],
            "v_sys": pkv["v_sys"],
            "layers": [1],
        },
    )
    monkeypatch.setattr(gemma4_engine_mod, "GrammarHelper", lambda *a, **kw: SimpleNamespace(schema=a[1]))

    stop_ev = threading.Event()
    errors: list[BaseException] = []
    barrier = threading.Barrier(6)

    def _drafter_worker(tid: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            for step in range(400):
                sid = f"s-{(tid + step) % 6}"
                d = eng_race.get_or_create_session_drafter(sid)
                assert d is not None
                if step % 17 == 0:
                    eng_race.clear_session_drafters(sid)
                if step % 11 == 0:
                    eng_race._resolve_session_suffix_drafter(session_id=None)
                if step % 13 == 0:
                    gh = eng_race.get_grammar({"type": "object", "title": f"g{(tid + step) % 4}"})
                    assert gh is not None
                pkv = {"l_sys": 0, "k_sys": [], "v_sys": []}
                buf = eng_race._acquire_b1_slot_cache(
                    pkv, doc_cap_full=128, swa_ring_cap=512, kv_i8=False
                )
                eng_race._release_b1_slot_cache(buf)
        except BaseException as exc:
            errors.append(exc)

    def _shed_worker() -> None:
        try:
            barrier.wait(timeout=5.0)
            while not stop_ev.is_set():
                eng_race._on_memory_shed()
        except BaseException as exc:
            errors.append(exc)

    workers = [threading.Thread(target=_drafter_worker, args=(i,)) for i in range(4)]
    shedders = [threading.Thread(target=_shed_worker) for _ in range(2)]
    for t in workers + shedders:
        t.start()
    for t in workers:
        t.join(timeout=15.0)
    stop_ev.set()
    for t in shedders:
        t.join(timeout=15.0)

    assert not errors, f"Concurrency errors under _on_memory_shed: {errors!r}"


# ---------------------------------------------------------------------------
# 6. `fs-gxzj` Part C: GPT-OSS, Gemma4, and Qwen3 fixes
# ---------------------------------------------------------------------------


def test_fs_gxzj_c1_gpt_oss_non_streaming_session_id_and_q4_circuit_breaker_cpu(
    tmp_path: Path,
) -> None:
    """Verify GPT-OSS non-streaming session_id forwarding (n_docs==1 only) & q4/q8 zero circuit-breaker poisoning."""
    # (a) Explicit `session_id` parameter check on all 5 methods (matches `_fn_has_explicit_kwarg`).
    for meth in (
        FastGptOssEngine.generate,
        FastGptOssEngine.generate_batch,
        FastGptOssEngine._get_or_compute_prefix,
        FastGptOssEngine._match_cached_prefix_for_single,
        FastGptOssEngine._run_b1_single,
    ):
        sig = inspect.signature(meth)
        assert "session_id" in sig.parameters, f"{meth.__qualname__} missing explicit session_id"
        assert sig.parameters["session_id"].default is None

    # Build lightweight pure-CPU FastGptOssEngine stub with real PrefixTree + PrefixDiskStore.
    ct = 256
    pds = PrefixDiskStore(
        tmp_path / "gpt_oss_sess_disk",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=True,
    )
    ptree = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1, disk_store=pds)

    class _FakeGptModel:
        swa = 8
        n_kv = 2
        hd = 64
        layer_types = ["full_attention", "sliding_attention"]
        _supports_chunked_prefill = True

        def make_b1_cache(self, max_full_len: int, *, kv_mode: str = "fp16", **_kw: Any) -> list[dict[str, Any]]:
            if kv_mode in ("q4_quarot", "q8"):
                bits = 4 if kv_mode == "q4_quarot" else 8
                qc = QuantizedKVCache(step=32, bits=bits, group_size=64, use_quarot=False)
                return [
                    {"is_full": True, "qcache": qc, "k": None, "v": None, "pos": 0},
                    {
                        "is_full": False,
                        "k": mx.zeros((1, 2, self.swa, self.hd), dtype=mx.float16),
                        "v": mx.zeros((1, 2, self.swa, self.hd), dtype=mx.float16),
                        "pos": 0,
                        "idx": 0,
                        "cap": self.swa,
                    },
                ]
            return [
                {
                    "is_full": True,
                    "k": mx.zeros((1, 2, max_full_len, self.hd), dtype=mx.float16),
                    "v": mx.zeros((1, 2, max_full_len, self.hd), dtype=mx.float16),
                    "pos": 0,
                },
                {
                    "is_full": False,
                    "k": mx.zeros((1, 2, self.swa, self.hd), dtype=mx.float16),
                    "v": mx.zeros((1, 2, self.swa, self.hd), dtype=mx.float16),
                    "pos": 0,
                    "idx": 0,
                    "cap": self.swa,
                },
            ]

        def forward_b1(self, tokens: mx.array, cache: list[dict[str, Any]], *, last_only: bool = True) -> mx.array:
            s = int(tokens.shape[1])
            for lc in cache:
                if lc["is_full"]:
                    off = int(lc["pos"])
                    lc["k"][:, :, off : off + s, :] = mx.ones((1, 2, s, self.hd), dtype=mx.float16)
                    lc["v"][:, :, off : off + s, :] = mx.ones((1, 2, s, self.hd), dtype=mx.float16)
                    lc["pos"] = off + s
                else:
                    lc["pos"] = int(lc["pos"]) + s
                    lc["idx"] = min(int(lc["pos"]), int(lc["cap"]))
            return mx.zeros((1, 1 if last_only else s, 8), dtype=mx.float16)

        def compute_shared_prefix(self, ids: list[int]) -> dict[str, Any]:
            return {"L_sys": len(ids), "layers": []}

    eng = object.__new__(FastGptOssEngine)
    eng._lock = threading.RLock()
    eng.model = _FakeGptModel()
    eng.prefix_tree = ptree
    eng.prefix_disk_store = pds
    eng.kv_mode = "fp16"
    eng.min_prefix_cache_tokens = 4
    eng.default_reasoning_effort = "skip"
    eng.default_mode = "b1"
    eng._host_memory_bytes = 32 << 30
    eng._model_weight_bytes = 4 << 30
    eng._grammar_cache = OrderedDict()
    eng._max_grammar_cache = 8
    eng._batch_pre_chunk_keys = None
    eng._batch_pre_header_keys = None
    assert eng._can_use_prefix_tree() is True

    try:
        # (b) 40 cold q4_quarot + 40 cold q8 requests MUST NOT trip circuit breaker or pollute sightings!
        for kv_m in ("q4_quarot", "q8"):
            for i in range(40):
                p_ids = [100 + i * 32 + j for j in range(ct + 5)]
                c1, start_pos, hit = eng._prepare_b1_cache_with_tree(
                    p_ids, max_full_len=len(p_ids) + 8, sightings=1, kv_mode=kv_m
                )
                assert start_pos == 0 and hit is False
                assert c1[0]["qcache"] is not None
        assert ptree.node_count == 0
        assert ptree.circuit_breaker_open is False
        assert ptree.should_write_snapshots("auto") is True
        assert len(ptree._seen_first_chunks) == 0

        # Subsequent fp16 request via `_get_or_compute_prefix(..., session_id="sess-A")` publishes & tags!
        toks_a = [10 + j for j in range(4 * ct)]
        cur_k = ROOT_KEY
        for ci in range(4):
            cur_k = chain_key(cur_k, toks_a[ci * ct : (ci + 1) * ct])
        k_a = cur_k
        sp, _, hit0 = eng._get_or_compute_prefix(toks_a, sightings=1, session_id="sess-A")
        assert hit0 is False and sp["L_sys"] == 4 * ct
        assert k_a in ptree._nodes
        assert ptree._nodes[k_a].sessions == {"sess-A"}

        # Warm hit via `_match_cached_prefix_for_single(..., session_id="sess-B")` tags RAM & disk!
        ptree.flush_to_disk()
        sp_m, rem = eng._match_cached_prefix_for_single(toks_a + [999], session_id="sess-B")
        assert sp_m is not None and rem == [999]
        assert {"sess-A", "sess-B"}.issubset(ptree._nodes[k_a].sessions or set())
        assert pds.peek(k_a) is not None
        assert ("seg", k_a) in pds._session_entries.get("sess-B", set())
        # Releasing sess-A alone MUST preserve k_a because sess-B still owns it!
        ptree.release_session("sess-A", evict=True)
        assert k_a in ptree._nodes and pds.peek(k_a) is not None

        # Direct `_run_b1_single(..., session_id="sess-C")` forwards `session_id` into `_prepare_b1_cache_with_tree`!
        toks_c = [50 + j for j in range(ct)] + [901]
        k_c = chain_key(ROOT_KEY, toks_c[:ct])
        orig_prefill_suf = eng._prefill_b1_suffix
        eng._prefill_b1_suffix = lambda *_a, **_kw: (_ for _ in ()).throw(StopIteration("stop-after-b1-prep"))  # type: ignore[method-assign]
        eng._can_use_suffix_spec = lambda *_a, **_kw: False  # type: ignore[method-assign]
        eng._trans_ids = []
        with pytest.raises(StopIteration, match="stop-after-b1-prep"):
            eng._run_b1_single(
                toks_c,
                grammar=None,
                shared_prefix=None,
                prefix_len=0,
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                rng=np.random.default_rng(1),
                started_in_final=True,
                analysis_budget=0,
                session_id="sess-C",
            )
        eng._prefill_b1_suffix = orig_prefill_suf  # type: ignore[method-assign]
        assert k_c in ptree._nodes
        assert ptree._nodes[k_c].sessions == {"sess-C"}

        # (c) Verify `generate` / `generate_batch` forwards `session_id` when n_docs==1 and omits for n_docs>=2.
        seen_sids: list[str | None] = []

        def _spy_run_b1(prompt_ids: list[int], **kw: Any) -> dict[str, Any]:
            seen_sids.append(kw.get("session_id"))
            return {
                "out_ids": [1],
                "ana_ids": [],
                "finished": True,
                "ff_skipped": 0,
                "mask_hits": 0,
                "prefill_sec": 0.0,
                "decode_sec": 0.0,
                "steps": 1,
                "prefix_reused_tokens": 0,
            }

        eng._run_b1_single = _spy_run_b1  # type: ignore[method-assign]
        eng.encode_prompts = lambda prompts, **_kw: [[10 + i + j for j in range(ct + 2)] for i, _ in enumerate(prompts)]  # type: ignore[method-assign]
        eng._maybe_reclaim_wave_memory = lambda **_kw: False  # type: ignore[method-assign]
        eng.tokenizer = SimpleNamespace(decode=lambda ids, **_kw: "ok")
        eng._get_grammar = lambda *_a, **_kw: None  # type: ignore[method-assign]
        eng.resolve_serving_reasoning = lambda _opts: ("skip", 0)  # type: ignore[method-assign]

        eng.generate("hello", mode="b1", use_chat_template=False, session_id="sess-single")
        assert seen_sids == ["sess-single"]

        seen_sids.clear()
        eng.generate_batch(["p1", "p2"], mode="b1", use_chat_template=False, session_id="sess-multi")
        assert seen_sids == [None, None]
    finally:
        pds.close()


def test_fs_gxzj_c2_gemma4_supports_prefix_cache_and_non_streaming_session_id_cpu(
    tmp_path: Path,
) -> None:
    """Verify Gemma4 `_can_use_prefix_tree` fail-closed guard, 1-arg compat, and non-streaming `session_id`."""
    ct = 256
    pds = PrefixDiskStore(
        tmp_path / "gemma4_sess_disk",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=True,
    )
    ptree = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1, disk_store=pds)

    class _FakeGemmaModel:
        first_kv_shared = 2
        supports_prefix_cache = True

        def prefill_prefix(self, ids: Any) -> dict[str, Any]:
            n = len(ids)
            return {
                "l_sys": n,
                "k_sys": [mx.ones((n, 2, 8), dtype=mx.float16) for _ in range(self.first_kv_shared)],
                "v_sys": [mx.ones((n, 2, 8), dtype=mx.float16) for _ in range(self.first_kv_shared)],
            }

        def extend_prefix_kv(
            self,
            ids_list: list[int],
            *,
            parent_pkv: dict[str, Any] | None = None,
            chunk_sz: int = 16,
            on_chunk: Any = None,
        ) -> dict[str, Any]:
            n = len(ids_list)
            start = int(parent_pkv["l_sys"]) if parent_pkv is not None else 0
            k_list = [mx.ones((n, 2, 8), dtype=mx.float16) for _ in range(self.first_kv_shared)]
            v_list = [mx.ones((n, 2, 8), dtype=mx.float16) for _ in range(self.first_kv_shared)]
            if callable(on_chunk):
                for s0 in range(start, (n // chunk_sz) * chunk_sz, chunk_sz):
                    on_chunk(s0, s0 + chunk_sz, k_list, v_list)
            return {"l_sys": n, "k_sys": k_list, "v_sys": v_list}

    eng = object.__new__(FastGemma4Engine)
    eng._cache_lock = threading.RLock()
    eng._gpu_lock = threading.Lock()
    eng._b1_slot_cache_buf = None
    eng.prefix_tree = ptree
    eng.prefix_disk_store = pds
    eng.model = _FakeGemmaModel()

    try:
        # (a) `_can_use_prefix_tree()` fails closed when either engine or model has `supports_prefix_cache=False`.
        assert eng._can_use_prefix_tree() is True
        eng.supports_prefix_cache = False
        assert eng._can_use_prefix_tree() is False
        eng.supports_prefix_cache = True
        eng.model.supports_prefix_cache = False
        assert eng._can_use_prefix_tree() is False
        eng.model.supports_prefix_cache = True
        assert eng._can_use_prefix_tree() is True

        # (b) `get_prefix_kv` tags RAM & disk sessions on cold publish and warm hit!
        sys_ids = [20 + j for j in range(4 * ct)]
        cur_gk = ROOT_KEY
        for ci in range(4):
            cur_gk = chain_key(cur_gk, sys_ids[ci * ct : (ci + 1) * ct])
        k0 = cur_gk
        pkv1 = eng._resolve_prefix_kv(sys_ids, sightings=1, profile="auto", session_id="sess-G1")
        assert pkv1["l_sys"] == 4 * ct
        assert k0 in ptree._nodes
        assert ptree._nodes[k0].sessions == {"sess-G1"}

        ptree.flush_to_disk()
        pkv2 = eng._resolve_prefix_kv(sys_ids, sightings=1, profile="auto", session_id="sess-G2")
        assert pkv2["l_sys"] == 4 * ct
        assert {"sess-G1", "sess-G2"}.issubset(ptree._nodes[k0].sessions or set())
        assert pds.peek(k0) is not None
        assert ("seg", k0) in pds._session_entries.get("sess-G2", set())
        # Releasing sess-G1 alone MUST preserve k0 because sess-G2 still owns it!
        ptree.release_session("sess-G1", evict=True)
        assert k0 in ptree._nodes and pds.peek(k0) is not None

        # (c) 1-arg monkeypatch compat on `get_prefix_kv` when `_resolve_prefix_kv` receives `session_id`!
        monkey_calls: list[list[int]] = []
        orig_gpk = eng.get_prefix_kv
        eng.get_prefix_kv = lambda ids: (monkey_calls.append(list(ids)) or {"l_sys": len(ids)})  # type: ignore[method-assign]
        res_compat = eng._resolve_prefix_kv([1, 2, 3], sightings=1, profile="auto", session_id="sess-compat")
        assert res_compat == {"l_sys": 3} and monkey_calls == [[1, 2, 3]]
        eng.get_prefix_kv = orig_gpk  # type: ignore[method-assign]

        # (d) Verify `generate_batch` forwards `session_id` to `_resolve_prefix_kv` strictly when `n_docs == 1`.
        captured_resolve: list[dict[str, Any]] = []

        def _spy_resolve(ids: Any, **kw: Any) -> dict[str, Any]:
            captured_resolve.append({"ids": list(ids), "kw": dict(kw)})
            raise StopIteration("stop-after-prefix-resolve")

        eng._resolve_prefix_kv = _spy_resolve  # type: ignore[method-assign]
        eng.default_mode = "gpu"
        eng.profile = "auto"
        eng.ane_available = False
        eng.speculative_mode = "auto"
        eng.cascade_hysteresis_k0 = 1
        eng.tokenizer = SimpleNamespace(bos_token_id=2, stop_token_ids=frozenset({1}))
        eng.encode_prompts = lambda prompts, **_kw: [[30 + j for j in range(ct + 4)] for _ in prompts]  # type: ignore[method-assign]
        eng.resolve_call_kv_i8 = lambda **_kw: False  # type: ignore[method-assign]
        eng._enter_batch_adapters = lambda **_kw: (None, None)  # type: ignore[method-assign]
        eng._exit_batch_adapters = lambda *_a: None  # type: ignore[method-assign]

        with pytest.raises(StopIteration, match="stop-after-prefix-resolve"):
            eng.generate_batch(["single"], use_chat_template=False, session_id="sess-single-g4")
        assert len(captured_resolve) == 1
        assert captured_resolve[0]["kw"].get("session_id") == "sess-single-g4"

        captured_resolve.clear()
        with pytest.raises(StopIteration, match="stop-after-prefix-resolve"):
            eng.generate_batch(["doc1", "doc2"], use_chat_template=False, session_id="sess-multi-g4")
        assert len(captured_resolve) == 1
        assert "session_id" not in captured_resolve[0]["kw"]
    finally:
        pds.close()


def test_fs_gxzj_c3_qwen3_acquire_growing_sparse_pool_auto_oom_fallback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_acquire_growing_sparse_pool` falls back to dense on SparseKvPagePool OOM in 'auto' mode, raises on True."""
    eng = object.__new__(FastQwen3Engine)
    eng.gdn_state_mode = "auto"
    eng._external_sparse_pool = None
    eng._applied_wired_limit = 16 << 30
    eng._active_sparse_pools = set()
    eng.model = SimpleNamespace(
        layers=[SimpleNamespace(is_linear=False, self_attn=SimpleNamespace(num_kv_heads=4, head_dim=256))],
        cfg=SimpleNamespace(num_key_value_heads=4, head_dim=256),
    )

    monkeypatch.setattr(
        qwen3_engine_mod,
        "probe_sparse_kv_capabilities",
        lambda: SimpleNamespace(available=True, reason="ok"),
    )
    monkeypatch.setattr(
        qwen3_engine_mod,
        "estimate_qwen3_resident_model_and_runtime_bytes",
        lambda *_a, **_kw: 4 << 30,
    )
    monkeypatch.setattr(
        qwen3_engine_mod,
        "recommended_qwen3_quant_sparse_kv_budget_bytes",
        lambda **_kw: 64 << 20,
    )

    def _oom_pool(*_a: Any, **_kw: Any) -> Any:
        raise MemoryError("simulated MTLHeap OOM")

    monkeypatch.setattr(qwen3_engine_mod, "SparseKvPagePool", _oom_pool)

    # (a) `use_placement_sparse="auto"` with auto-computed budget -> clean dense fallback!
    eng.use_placement_sparse = "auto"
    eng.sparse_kv_budget_bytes = None
    assert eng._acquire_growing_sparse_pool(kv_mode="q4_quarot", batch_size=1, capacity=2048) == (None, None, None)
    assert len(eng._active_sparse_pools) == 0

    # (b) `use_placement_sparse="auto"` with explicit budget -> ALSO falls back cleanly on MTLHeap OOM!
    eng.sparse_kv_budget_bytes = 64 << 20
    assert eng._acquire_growing_sparse_pool(kv_mode="q4_quarot", batch_size=1, capacity=2048) == (None, None, None)
    assert len(eng._active_sparse_pools) == 0

    # (c) `use_placement_sparse=True` -> MUST propagate MemoryError!
    eng.use_placement_sparse = True
    with pytest.raises(MemoryError, match="simulated MTLHeap OOM"):
        eng._acquire_growing_sparse_pool(kv_mode="q4_quarot", batch_size=1, capacity=2048)


# ---------------------------------------------------------------------------
# 7. Blind-review follow-up regression tests (Fixes 1-7)
# ---------------------------------------------------------------------------


def test_fs_bv_fix1_qwen3_warm_non_defer_gdn_all_modes_rollback_cpu() -> None:
    """Fix 1 (BLOCKER): warm non-defer BF16 & defer_seal=False Q4 OOM restores all 4 GDN modes with 0.0 drift."""
    eng = object.__new__(FastQwen3Engine)
    eng._is_low_ram = False
    eng._is_apple10 = False
    rng = np.random.default_rng(701)

    for gdn_mode in ("fp32", "bf16", "int8_blk32", "int8_ef4"):
        for scenario in ("bf16_chunk2", "q4_defer_false_chunk2", "bf16_single_chunk"):
            gdn_w = DeltaSlotCache(state_mode=gdn_mode)
            init_conv = mx.array(rng.normal(0.0, 0.5, size=(1, 3, 64)).astype(np.float32), dtype=mx.bfloat16)
            init_rec = mx.array(rng.normal(0.0, 0.5, size=(1, 2, 16, 32)).astype(np.float32), dtype=mx.float32)
            gdn_w.conv_state = init_conv
            gdn_w.rec_state = init_rec
            mx.eval(*gdn_w.eval_arrays())
            orig_conv_np = np.asarray(gdn_w.conv_state.astype(mx.float32)).copy()
            orig_rec_np = np.asarray(gdn_w.rec_state.astype(mx.float32)).copy()

            k_pre = mx.ones((1, 2, 48, 64), dtype=mx.bfloat16)
            v_pre = mx.ones((1, 2, 48, 64), dtype=mx.bfloat16)
            if scenario == "q4_defer_false_chunk2":
                kv_w = GrowingKVCache(step=32, kv_i8="q4_quarot")
                assert kv_w._qcache is not None
                kv_w._qcache.write(k_pre, v_pre)
                mx.eval(kv_w._qcache.k_sink)
            else:
                kv_w = GrowingKVCache(step=32, kv_i8="bf16")
                kv_w._write_bf16(k_pre, v_pre)
                mx.eval(kv_w.keys)

            calls = [0]
            fail_on = 1 if scenario == "bf16_single_chunk" else 2

            def _fwd_non_defer_oom(
                toks: mx.array,
                cache: list[Any],
                _calls: list[int] = calls,
                _fail_on: int = fail_on,
                _scen: str = scenario,
            ) -> mx.array:
                _calls[0] += 1
                s = int(toks.shape[1])
                cache[0].conv_state = mx.full((1, 3, 64), 79.0, dtype=mx.bfloat16)
                cache[0].rec_state = mx.full((1, 2, 16, 32), 779.0, dtype=mx.float32)
                k_in = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
                v_in = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
                if _scen == "q4_defer_false_chunk2":
                    cache[1]._qcache.write(k_in, v_in)
                else:
                    cache[1]._write_bf16(k_in, v_in)
                if _calls[0] == _fail_on:
                    raise MemoryError(f"synthetic non-defer OOM ({_scen})")
                return mx.zeros((1, s, 16), dtype=mx.bfloat16)

            eng.model = SimpleNamespace(
                cfg=SimpleNamespace(num_key_value_heads=2, head_dim=64, is_moe=False, hidden_size=16),
                forward_hidden=_fwd_non_defer_oom,
            )
            ids_in = list(range(16)) if scenario == "bf16_single_chunk" else list(range(64))
            with pytest.raises(MemoryError, match="synthetic non-defer OOM"):
                eng._prefill_tail_chunked(
                    [gdn_w, kv_w],
                    ids_in,
                    chunk_size=32,
                    defer_seal=False,
                    uma_headroom_bytes=16 << 30,
                )

            assert float(np.max(np.abs(np.asarray(gdn_w.conv_state.astype(mx.float32)) - orig_conv_np))) == 0.0, (
                f"conv drift for gdn_mode={gdn_mode} scenario={scenario}"
            )
            assert float(np.max(np.abs(np.asarray(gdn_w.rec_state.astype(mx.float32)) - orig_rec_np))) == 0.0, (
                f"rec drift for gdn_mode={gdn_mode} scenario={scenario}"
            )
            if scenario == "q4_defer_false_chunk2":
                assert kv_w._qcache is not None and kv_w._qcache.offset == 48
            else:
                assert kv_w._offset == 48


def test_fs_bv_fix2_gpt_oss_prepare_b1_3arg_mock_and_internal_typeerror_cpu() -> None:
    """Fix 2: `_run_b1_single` supports 3-arg `_prepare_b1_cache_with_tree` mocks and never retries internal TypeError."""
    eng = object.__new__(FastGptOssEngine)
    eng._lock = threading.RLock()
    eng.kv_mode = "fp16"
    eng._trans_ids = []
    eng._can_use_suffix_spec = lambda *_a, **_kw: False  # type: ignore[method-assign]
    eng._prefill_b1_suffix = lambda *_a, **_kw: (_ for _ in ()).throw(StopIteration("stop-after-prep"))  # type: ignore[method-assign]

    seen3: list[tuple[list[int], int, int]] = []

    def _prep3(prompt_ids: list[int], *, max_full_len: int, sightings: int = 1) -> tuple[list[dict[str, Any]], int, bool]:
        seen3.append((list(prompt_ids), int(max_full_len), int(sightings)))
        return [], 0, False

    eng._prepare_b1_cache_with_tree = _prep3  # type: ignore[method-assign]
    with pytest.raises(StopIteration, match="stop-after-prep"):
        eng._run_b1_single(
            [1, 2, 3, 4],
            grammar=None,
            shared_prefix=None,
            prefix_len=0,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(2),
            started_in_final=True,
            analysis_budget=0,
            session_id="sess-1",
        )
    assert len(seen3) == 1
    assert seen3[0][0] == [1, 2, 3, 4] and seen3[0][2] == 1

    # Internal TypeError inside `_prepare_b1_cache_with_tree` must propagate strictly after 1 call!
    err_calls = [0]

    def _prep_internal_te(
        prompt_ids: list[int],
        *,
        max_full_len: int,
        sightings: int = 1,
        session_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        del prompt_ids, max_full_len, sightings, session_id
        err_calls[0] += 1
        raise TypeError("internal-prep-typeerror")

    eng._prepare_b1_cache_with_tree = _prep_internal_te  # type: ignore[method-assign]
    with pytest.raises(TypeError, match="internal-prep-typeerror"):
        eng._run_b1_single(
            [1, 2, 3, 4],
            grammar=None,
            shared_prefix=None,
            prefix_len=0,
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            rng=np.random.default_rng(3),
            started_in_final=True,
            analysis_budget=0,
            session_id="sess-1",
        )
    assert err_calls[0] == 1


def test_fs_bv_fix3_gemma4_resolve_prefix_signature_dispatch_and_typeerror_cpu() -> None:
    """Fix 3: Gemma4 `_resolve_prefix_kv` & `generate_batch` inspect signatures instead of catching TypeError."""
    eng = object.__new__(FastGemma4Engine)
    eng._cache_lock = threading.RLock()
    eng._gpu_lock = threading.Lock()
    eng._b1_slot_cache_buf = None
    eng.prefix_tree = None
    eng.prefix_disk_store = None
    eng.model = SimpleNamespace(first_kv_shared=2, supports_prefix_cache=True)

    # (a) 1-arg mock
    c1: list[list[int]] = []
    eng.get_prefix_kv = lambda ids: (c1.append(list(ids)) or {"l_sys": len(ids)})  # type: ignore[method-assign]
    assert eng._resolve_prefix_kv([5, 6], sightings=2, profile="rag", session_id="s1") == {"l_sys": 2}
    assert c1 == [[5, 6]]

    # (b) 2-arg mock `(sys_ids, *, sightings=1)` preserves `sightings=2`!
    c2: list[tuple[list[int], int]] = []

    def _gpk2(ids: Sequence[int], *, sightings: int = 1) -> dict[str, Any]:
        c2.append((list(ids), int(sightings)))
        return {"l_sys": len(ids), "sightings": sightings}

    eng.get_prefix_kv = _gpk2  # type: ignore[method-assign]
    out2 = eng._resolve_prefix_kv([7, 8, 9], sightings=2, profile="rag", session_id="s2")
    assert out2 == {"l_sys": 3, "sightings": 2}
    assert c2 == [([7, 8, 9], 2)]

    # (c) Internal TypeError inside `get_prefix_kv` executes strictly ONCE (`calls == 1`)!
    gpk_err_calls = [0]

    def _gpk_boom(
        ids: Sequence[int],
        *,
        sightings: int = 1,
        profile: str = "auto",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        del ids, sightings, profile, session_id
        gpk_err_calls[0] += 1
        raise TypeError("internal-gpk-bug")

    eng.get_prefix_kv = _gpk_boom  # type: ignore[method-assign]
    with pytest.raises(TypeError, match="internal-gpk-bug"):
        eng._resolve_prefix_kv([1, 2], sightings=2, profile="auto", session_id="s3")
    assert gpk_err_calls[0] == 1

    # (d) `generate_batch` calling reduced-arg `_resolve_prefix_kv` mocks & propagating internal TypeError once!
    eng.default_mode = "gpu"
    eng.profile = "auto"
    eng.ane_available = False
    eng.speculative_mode = "auto"
    eng.cascade_hysteresis_k0 = 1
    eng._align_b1_lcp = False
    eng.tokenizer = SimpleNamespace(bos_token_id=2, stop_token_ids=frozenset({1}))
    eng.encode_prompts = lambda prompts, **_kw: [[10 + j for j in range(12)] for _ in prompts]  # type: ignore[method-assign]
    eng.resolve_call_kv_i8 = lambda **_kw: False  # type: ignore[method-assign]
    eng._enter_batch_adapters = lambda **_kw: (None, None)  # type: ignore[method-assign]
    eng._exit_batch_adapters = lambda *_a: None  # type: ignore[method-assign]

    res2_calls: list[tuple[int, int]] = []

    def _res2(sys_ids: Sequence[int], sightings: int = 1) -> dict[str, Any]:
        res2_calls.append((len(sys_ids), int(sightings)))
        raise StopIteration("stop-after-res2")

    eng._resolve_prefix_kv = _res2  # type: ignore[method-assign]
    with pytest.raises(StopIteration, match="stop-after-res2"):
        eng.generate_batch(["p1"], use_chat_template=False, session_id="sess-g4-2arg")
    assert res2_calls == [(11, 1)]

    res2_calls.clear()
    with pytest.raises(StopIteration, match="stop-after-res2"):
        eng.generate_batch(["p1", "p2"], use_chat_template=False, session_id="sess-g4-2arg-batch")
    assert res2_calls == [(11, 2)]

    res_err_calls = [0]

    def _res_boom(
        sys_ids: Sequence[int],
        *,
        sightings: int = 1,
        profile: str = "auto",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        del sys_ids, sightings, profile, session_id
        res_err_calls[0] += 1
        raise TypeError("internal-resolve-bug")

    eng._resolve_prefix_kv = _res_boom  # type: ignore[method-assign]
    with pytest.raises(TypeError, match="internal-resolve-bug"):
        eng.generate_batch(["p1"], use_chat_template=False, session_id="sess-g4-err")
    assert res_err_calls[0] == 1


def test_fs_bv_fix4_gpt_oss_forward_b1_nested_ki_try_finally_symmetry_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 4: Nested KeyboardInterrupt during discard/non-defer restore still runs `_restore_non_qcache_layers`."""
    monkeypatch.setattr("fast_shared.kv_quant.should_defer_seal_bf16_kv", lambda *_a, **_kw: True)
    rng = np.random.default_rng(704)

    def _make_model() -> FastGptOssModel:
        m = object.__new__(FastGptOssModel)
        m.n_kv = 2
        m.hd = 64
        m.swa = 16
        m.prefill_chunk_size = 4
        return m

    def _make_swa(seed: int) -> dict[str, Any]:
        r = np.random.default_rng(seed)
        k_arr = mx.array(r.normal(0.0, 0.5, size=(1, 2, 16, 64)).astype(np.float16))
        v_arr = mx.array(r.normal(0.0, 0.5, size=(1, 2, 16, 64)).astype(np.float16))
        mx.eval(k_arr, v_arr)
        return {"is_full": False, "k": k_arr, "v": v_arr, "pos": 6, "idx": 6, "cap": 16}

    # (a) Forward-failure with nested KeyboardInterrupt inside layer-0 `discard_deferred_prefill()`
    model = _make_model()
    qc_def = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    qc_nondef = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    k6 = mx.array(rng.normal(0.0, 0.5, size=(1, 2, 6, 64)).astype(np.float16))
    v6 = mx.array(rng.normal(0.0, 0.5, size=(1, 2, 6, 64)).astype(np.float16))
    qc_def.write(k6, v6)
    qc_nondef.write(k6, v6)
    # Prevent qc_nondef from entering `started_defer` so it runs via `_restore_non_defer_qcaches()`.
    qc_nondef.begin_deferred_prefill = lambda **_kw: False  # type: ignore[method-assign]
    qc_def.discard_deferred_prefill = lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt("nested-ki-fwd-discard"))  # type: ignore[method-assign]

    swa_a = _make_swa(11)
    orig_swa_k = np.asarray(swa_a["k"][:, :, :6, :].astype(mx.float32)).copy()
    orig_swa_v = np.asarray(swa_a["v"][:, :, :6, :].astype(mx.float32)).copy()
    fp16_a = {
        "is_full": True,
        "k": mx.zeros((1, 2, 32, 64), dtype=mx.float16),
        "v": mx.zeros((1, 2, 32, 64), dtype=mx.float16),
        "pos": 6,
    }
    cache_a = [
        {"is_full": True, "qcache": qc_def, "pos": 6},
        {"is_full": True, "qcache": qc_nondef, "pos": 6},
        swa_a,
        fp16_a,
    ]
    calls_a = [0]

    def _chunk_fwd_fail(toks: mx.array, cache: list[dict[str, Any]], **_kw: Any) -> mx.array:
        calls_a[0] += 1
        s = int(toks.shape[1])
        kw = mx.ones((1, 2, s, 64), dtype=mx.float16)
        cache[0]["qcache"].write(kw, kw)
        cache[0]["pos"] = int(cache[0]["qcache"].offset)
        cache[1]["qcache"].write(kw, kw)
        cache[1]["pos"] = int(cache[1]["qcache"].offset)
        cache[2]["k"][:, :, :6, :] = mx.full((1, 2, 6, 64), 333.0, dtype=mx.float16)
        cache[2]["pos"] += s
        cache[2]["idx"] += s
        cache[3]["pos"] += s
        if calls_a[0] == 2:
            raise MemoryError("fwd-oom")
        return mx.zeros((1, 1, 8), dtype=mx.float16)

    model._forward_b1_single_chunk = _chunk_fwd_fail  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt, match="nested-ki-fwd-discard"):
        model.forward_b1(mx.zeros((1, 8), dtype=mx.int32), cache_a, last_only=True, prefill_chunk_size=4)

    assert calls_a[0] == 2
    assert cache_a[1]["pos"] == 6 and qc_nondef.offset == 6
    assert cache_a[2]["pos"] == 6 and cache_a[2]["idx"] == 6
    assert cache_a[3]["pos"] == 6
    assert float(np.max(np.abs(np.asarray(cache_a[2]["k"][:, :, :6, :].astype(mx.float32)) - orig_swa_k))) == 0.0
    assert float(np.max(np.abs(np.asarray(cache_a[2]["v"][:, :, :6, :].astype(mx.float32)) - orig_swa_v))) == 0.0

    # (b) Seal-failure with nested KeyboardInterrupt inside `_restore_non_defer_qcaches` STILL runs `_restore_non_qcache_layers`!
    qc_def2 = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    qc_nondef2 = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    qc_def2.write(k6, v6)
    qc_nondef2.write(k6, v6)
    qc_nondef2.begin_deferred_prefill = lambda **_kw: False  # type: ignore[method-assign]
    qc_nondef2.rewind_to = lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt("nested-ki-seal-nondef"))  # type: ignore[method-assign]
    qc_def2.seal_deferred_prefill = lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("seal-oom"))  # type: ignore[method-assign]

    swa_b = _make_swa(19)
    orig_swa_kb = np.asarray(swa_b["k"][:, :, :6, :].astype(mx.float32)).copy()
    orig_swa_vb = np.asarray(swa_b["v"][:, :, :6, :].astype(mx.float32)).copy()
    fp16_b = {
        "is_full": True,
        "k": mx.zeros((1, 2, 32, 64), dtype=mx.float16),
        "v": mx.zeros((1, 2, 32, 64), dtype=mx.float16),
        "pos": 6,
    }
    cache_b = [
        {"is_full": True, "qcache": qc_def2, "pos": 6},
        {"is_full": True, "qcache": qc_nondef2, "pos": 6},
        swa_b,
        fp16_b,
    ]

    calls_b = [0]

    def _chunk_fwd_ok(toks: mx.array, cache: list[dict[str, Any]], **_kw: Any) -> mx.array:
        calls_b[0] += 1
        s = int(toks.shape[1])
        kw = mx.ones((1, 2, s, 64), dtype=mx.float16)
        cache[0]["qcache"].write(kw, kw)
        cache[0]["pos"] = int(cache[0]["qcache"].offset)
        cache[1]["qcache"].write(kw, kw)
        cache[1]["pos"] = int(cache[1]["qcache"].offset)
        cache[2]["k"][:, :, :6, :] = mx.full((1, 2, 6, 64), 444.0, dtype=mx.float16)
        cache[2]["pos"] += s
        cache[2]["idx"] += s
        cache[3]["pos"] += s
        return mx.zeros((1, 1, 8), dtype=mx.float16)

    model._forward_b1_single_chunk = _chunk_fwd_ok  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt, match="nested-ki-seal-nondef"):
        model.forward_b1(mx.zeros((1, 8), dtype=mx.int32), cache_b, last_only=True, prefill_chunk_size=4)

    assert calls_b[0] == 2
    assert cache_b[0]["pos"] == 6 and qc_def2.offset == 6
    assert cache_b[2]["pos"] == 6 and cache_b[2]["idx"] == 6
    assert cache_b[3]["pos"] == 6
    assert float(np.max(np.abs(np.asarray(cache_b[2]["k"][:, :, :6, :].astype(mx.float32)) - orig_swa_kb))) == 0.0
    assert float(np.max(np.abs(np.asarray(cache_b[2]["v"][:, :, :6, :].astype(mx.float32)) - orig_swa_vb))) == 0.0


def test_fs_bv_fix5_qwen3_bf16_and_qcache_kv_sketch_rollback_cpu() -> None:
    """Fix 5: Qwen3 `_prefill_tail_chunked` rolls back `GrowingKVCache._sketch` on BF16 and deferred qcache OOM."""
    from fast_shared.kv_sketch import ROPE_QWEN35_D256

    eng = object.__new__(FastQwen3Engine)
    eng._is_low_ram = False
    eng._is_apple10 = False

    # (a) Fresh BF16 `GrowingKVCache` with `kv_sketch_k` (`prev_sketch_off is None`): chunk-2 OOM clears `_sketch` to None!
    kv_bf_fresh = GrowingKVCache(
        step=32,
        kv_i8="bf16",
        kv_sketch_k=160,
        kv_sketch_n_sinks=8,
        kv_sketch_n_local=16,
        kv_sketch_profile=ROPE_QWEN35_D256,
    )
    assert kv_bf_fresh._qcache is None and kv_bf_fresh._sketch is None
    calls_f = [0]

    def _fwd_bf_fresh(toks: mx.array, cache: list[Any]) -> mx.array:
        calls_f[0] += 1
        s = int(toks.shape[1])
        k_in = mx.ones((1, 2, s, 256), dtype=mx.bfloat16)
        v_in = mx.ones((1, 2, s, 256), dtype=mx.bfloat16)
        cache[0]._write_bf16(k_in, v_in, k_sketch=k_in)
        if calls_f[0] == 2:
            raise MemoryError("bf16-sketch-fresh-oom")
        return mx.zeros((1, s, 16), dtype=mx.bfloat16)

    eng.model = SimpleNamespace(
        cfg=SimpleNamespace(num_key_value_heads=2, head_dim=256, is_moe=False, hidden_size=16),
        forward_hidden=_fwd_bf_fresh,
    )
    with pytest.raises(MemoryError, match="bf16-sketch-fresh-oom"):
        eng._prefill_tail_chunked([kv_bf_fresh], list(range(32)), chunk_size=16, defer_seal=False)

    assert kv_bf_fresh._offset == 0
    assert kv_bf_fresh.keys is None and kv_bf_fresh.values is None
    assert kv_bf_fresh._sketch is None

    # (b) Warm BF16 `GrowingKVCache` with `kv_sketch_k` (`prev_sketch_off == 24`): chunk-2 OOM rewinds `_sketch.offset` to 24!
    kv_bf_warm = GrowingKVCache(
        step=32,
        kv_i8="bf16",
        kv_sketch_k=160,
        kv_sketch_n_sinks=8,
        kv_sketch_n_local=16,
        kv_sketch_profile=ROPE_QWEN35_D256,
    )
    k24 = mx.ones((1, 2, 24, 256), dtype=mx.bfloat16)
    v24 = mx.ones((1, 2, 24, 256), dtype=mx.bfloat16)
    kv_bf_warm._write_bf16(k24, v24, k_sketch=k24)
    assert kv_bf_warm._sketch is not None and kv_bf_warm._sketch.offset == 24
    calls_w = [0]

    def _fwd_bf_warm(toks: mx.array, cache: list[Any]) -> mx.array:
        calls_w[0] += 1
        s = int(toks.shape[1])
        k_in = mx.ones((1, 2, s, 256), dtype=mx.bfloat16)
        v_in = mx.ones((1, 2, s, 256), dtype=mx.bfloat16)
        cache[0]._write_bf16(k_in, v_in, k_sketch=k_in)
        if calls_w[0] == 2:
            raise MemoryError("bf16-sketch-warm-oom")
        return mx.zeros((1, s, 16), dtype=mx.bfloat16)

    eng.model = SimpleNamespace(
        cfg=SimpleNamespace(num_key_value_heads=2, head_dim=256, is_moe=False, hidden_size=16),
        forward_hidden=_fwd_bf_warm,
    )
    with pytest.raises(MemoryError, match="bf16-sketch-warm-oom"):
        eng._prefill_tail_chunked([kv_bf_warm], list(range(32)), chunk_size=16, defer_seal=False)

    assert kv_bf_warm._offset == 24
    assert kv_bf_warm._sketch is not None and kv_bf_warm._sketch.offset == 24

    # (c) Deferred `q4_quarot` `GrowingKVCache` with `kv_sketch_k`: chunk-2 OOM rolls back `_sketch` too!
    kv_q4_sk = GrowingKVCache(
        step=32,
        kv_i8="q4_quarot",
        kv_sketch_k=160,
        kv_sketch_n_sinks=8,
        kv_sketch_n_local=16,
        kv_sketch_profile=ROPE_QWEN35_D256,
    )
    assert kv_q4_sk._qcache is not None and kv_q4_sk._sketch is None
    calls_q = [0]

    def _fwd_q4_sk(toks: mx.array, cache: list[Any]) -> mx.array:
        calls_q[0] += 1
        s = int(toks.shape[1])
        k_in = mx.ones((1, 2, s, 256), dtype=mx.bfloat16)
        v_in = mx.ones((1, 2, s, 256), dtype=mx.bfloat16)
        cache[0]._qcache.write(k_in, v_in)
        cache[0]._append_sketch_post_rope(k_in)
        if calls_q[0] == 2:
            raise MemoryError("q4-defer-sketch-oom")
        return mx.zeros((1, s, 16), dtype=mx.bfloat16)

    eng.model = SimpleNamespace(
        cfg=SimpleNamespace(num_key_value_heads=2, head_dim=256, is_moe=False, hidden_size=16),
        forward_hidden=_fwd_q4_sk,
    )
    with pytest.raises(MemoryError, match="q4-defer-sketch-oom"):
        eng._prefill_tail_chunked(
            [kv_q4_sk],
            list(range(64)),
            chunk_size=32,
            defer_seal=True,
            uma_headroom_bytes=16 << 30,
        )
    assert kv_q4_sk._qcache.offset == 0
    assert kv_q4_sk._sketch is None


def test_fs_bv_fix6_shared_prefix_dense_packed_cleanup_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 6: Shared-prefix dense qcaches (and fresh deferred qcaches) with 0 local tokens clear local packed buffers on OOM."""
    # (a) FastGptOssModel.forward_b1 chunk-2 OOM with REAL `attach_shared_prefix(pre_qc)` (`shared_prefix_len == 80`)
    monkeypatch.setattr("fast_shared.kv_quant.should_defer_seal_bf16_kv", lambda *_a, **_kw: False)
    pre_qc = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    k80 = mx.ones((1, 2, 80, 64), dtype=mx.float16)
    v80 = mx.ones((1, 2, 80, 64), dtype=mx.float16)
    pre_qc.write(k80, v80)
    assert pre_qc.k_w is not None
    mx.eval(pre_qc.k_sink, pre_qc.k_w)

    qc0 = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    qc1 = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    qc0.attach_shared_prefix(pre_qc)
    qc1.attach_shared_prefix(pre_qc)
    assert qc0.offset == 80 and qc0.shared_prefix_len == 80
    assert qc0.k_w is None

    model = object.__new__(FastGptOssModel)
    model.n_kv = 2
    model.hd = 64
    model.swa = 16

    g_calls = [0]
    saw_packed_alloc = [False]

    def _fwd_gpt(toks: mx.array, cache: list[dict[str, Any]], **_kw: Any) -> mx.array:
        g_calls[0] += 1
        s = int(toks.shape[1])
        kw = mx.ones((1, 2, s, 64), dtype=mx.float16)
        cache[0]["qcache"].write(kw, kw)
        cache[0]["pos"] = int(cache[0]["qcache"].offset)
        if cache[0]["qcache"].k_w is not None:
            saw_packed_alloc[0] = True
        cache[1]["qcache"].write(kw, kw)
        cache[1]["pos"] = int(cache[1]["qcache"].offset)
        if g_calls[0] == 2:
            raise MemoryError("shared-gpt-nondef-oom")
        return mx.zeros((1, 1, 8), dtype=mx.float16)

    model._forward_b1_single_chunk = _fwd_gpt  # type: ignore[method-assign]
    cache_g = [
        {"is_full": True, "qcache": qc0, "pos": 80},
        {"is_full": True, "qcache": qc1, "pos": 80},
    ]
    with pytest.raises(MemoryError, match="shared-gpt-nondef-oom"):
        model.forward_b1(mx.zeros((1, 144), dtype=mx.int32), cache_g, last_only=True, prefill_chunk_size=72)

    assert saw_packed_alloc[0] is True
    assert qc0.offset == 80 and qc0.shared_prefix_len == 80
    assert pre_qc.offset == 80 and pre_qc.k_w is not None
    assert qc0.k_w is None and qc0.k_s is None and qc0.k_b is None
    assert qc0.v_w is None and qc0.v_s is None and qc0.v_b is None

    # (b) FastQwen3Engine._prefill_tail_chunked chunk-2 OOM with REAL `attach_shared_prefix(pre_qc)` (`shared_prefix_len == 80`)
    eng = object.__new__(FastQwen3Engine)
    eng._is_low_ram = False
    eng._is_apple10 = False
    pre_kv = GrowingKVCache(step=32, kv_i8="q4_quarot")
    assert pre_kv._qcache is not None
    pre_q3 = pre_kv._qcache
    k80_bf = mx.ones((1, 2, 80, 64), dtype=mx.bfloat16)
    v80_bf = mx.ones((1, 2, 80, 64), dtype=mx.bfloat16)
    pre_q3.write(k80_bf, v80_bf)
    assert pre_q3.k_w is not None
    mx.eval(pre_q3.k_sink, pre_q3.k_w)

    kv0 = GrowingKVCache(step=32, kv_i8="q4_quarot")
    kv1 = GrowingKVCache(step=32, kv_i8="q4_quarot")
    assert kv0._qcache is not None and kv1._qcache is not None
    kv0._qcache.attach_shared_prefix(pre_q3)
    kv1._qcache.attach_shared_prefix(pre_q3)

    q_calls = [0]
    q_saw_packed = [False]

    def _fwd_q3(toks: mx.array, cache: list[Any]) -> mx.array:
        q_calls[0] += 1
        s = int(toks.shape[1])
        kw = mx.ones((1, 2, s, 64), dtype=mx.bfloat16)
        cache[0]._qcache.write(kw, kw)
        if cache[0]._qcache.k_w is not None:
            q_saw_packed[0] = True
        cache[1]._qcache.write(kw, kw)
        if q_calls[0] == 2:
            raise MemoryError("shared-q3-nondef-oom")
        return mx.zeros((1, s, 16), dtype=mx.bfloat16)

    eng.model = SimpleNamespace(
        cfg=SimpleNamespace(num_key_value_heads=2, head_dim=64, is_moe=False, hidden_size=16),
        forward_hidden=_fwd_q3,
    )
    with pytest.raises(MemoryError, match="shared-q3-nondef-oom"):
        eng._prefill_tail_chunked(
            [kv0, kv1],
            list(range(144)),
            chunk_size=72,
            defer_seal=False,
            uma_headroom_bytes=16 << 30,
        )

    assert q_saw_packed[0] is True
    assert kv0._qcache.offset == 80 and kv0._qcache.shared_prefix_len == 80
    assert pre_q3.offset == 80 and pre_q3.k_w is not None
    assert kv0._qcache.k_w is None and kv0._qcache.k_s is None and kv0._qcache.k_b is None
    assert kv0._qcache.v_w is None and kv0._qcache.v_s is None and kv0._qcache.v_b is None

    # (c) FastGptOssModel.forward_b1 deferred-seal Layer-1 OOM on fresh dense qcache (`prev_off == shared_prefix_len == 0`)
    monkeypatch.setattr("fast_shared.kv_quant.should_defer_seal_bf16_kv", lambda *_a, **_kw: True)
    qc_d0 = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    qc_d1 = QuantizedKVCache(step=32, bits=4, group_size=64, use_quarot=False, bf16_window=True)
    saw_sealed_d0 = [False]

    def _fail_seal_d1(*_a: Any, **_kw: Any) -> int:
        saw_sealed_d0[0] = qc_d0.k_w is not None
        raise MemoryError("fresh-gpt-seal-oom")

    qc_d1.seal_deferred_prefill = _fail_seal_d1  # type: ignore[method-assign]

    def _fwd_gpt_d(toks: mx.array, cache: list[dict[str, Any]], **_kw: Any) -> mx.array:
        s = int(toks.shape[1])
        kw = mx.ones((1, 2, s, 64), dtype=mx.float16)
        cache[0]["qcache"].write(kw, kw)
        cache[0]["pos"] = int(cache[0]["qcache"].offset)
        cache[1]["qcache"].write(kw, kw)
        cache[1]["pos"] = int(cache[1]["qcache"].offset)
        return mx.zeros((1, 1, 8), dtype=mx.float16)

    model._forward_b1_single_chunk = _fwd_gpt_d  # type: ignore[method-assign]
    cache_d = [
        {"is_full": True, "qcache": qc_d0, "pos": 0},
        {"is_full": True, "qcache": qc_d1, "pos": 0},
    ]
    with pytest.raises(MemoryError, match="fresh-gpt-seal-oom"):
        model.forward_b1(mx.zeros((1, 144), dtype=mx.int32), cache_d, last_only=True, prefill_chunk_size=72)

    assert saw_sealed_d0[0] is True
    assert qc_d0.offset == 0 and cache_d[0]["pos"] == 0
    assert qc_d0.k_w is None and qc_d0.k_s is None and qc_d0.k_b is None
    assert qc_d0.v_w is None and qc_d0.v_s is None and qc_d0.v_b is None


def test_fs_bv_fix7_gpt_oss_cold_qcache_no_disk_pin_leak_cpu(tmp_path: Path) -> None:
    """Fix 7: Cold `q4_quarot`/`q8` miss with `pin_session=True` does NOT leak a disk pre-pin; cold `fp16` still pins."""
    ct = 256
    pds = PrefixDiskStore(
        tmp_path / "gpt_oss_nopin_leak",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
    )
    ptree = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=2, disk_store=pds)

    class _FakeModel:
        layer_types = ["full_attention"]
        swa = 16
        n_kv = 2
        hd = 64

        def make_b1_cache(self, max_full_len: int, *, kv_mode: str = "fp16", **_kw: Any) -> list[dict[str, Any]]:
            if kv_mode in ("q4_quarot", "q8"):
                bits = 8 if kv_mode == "q8" else 4
                return [
                    {
                        "is_full": True,
                        "qcache": QuantizedKVCache(
                            step=32,
                            bits=bits,
                            group_size=64,
                            use_quarot=False,
                            bf16_window=(bits == 4),
                        ),
                        "pos": 0,
                    }
                ]
            return [
                {
                    "is_full": True,
                    "k": mx.zeros((1, 2, max_full_len, 64), dtype=mx.float16),
                    "v": mx.zeros((1, 2, max_full_len, 64), dtype=mx.float16),
                    "pos": 0,
                }
            ]

        def forward_b1(self, tokens: mx.array, cache: list[dict[str, Any]], *, last_only: bool = True) -> mx.array:
            s = int(tokens.shape[1])
            for lc in cache:
                lc["pos"] = int(lc["pos"]) + s
            return mx.zeros((1, 1 if last_only else s, 8), dtype=mx.float16)

    eng = object.__new__(FastGptOssEngine)
    eng._lock = threading.RLock()
    eng.model = _FakeModel()
    eng.prefix_tree = ptree
    eng.prefix_disk_store = pds
    eng.kv_mode = "fp16"
    eng._batch_pre_chunk_keys = None
    eng._batch_pre_header_keys = None
    assert eng._can_use_prefix_tree() is True

    try:
        for idx, kv_m in enumerate(("q4_quarot", "q8")):
            p_ids = [500 + idx * 1000 + j for j in range(ct + 4)]
            fkey = chain_key(ROOT_KEY, p_ids[:ct])
            c1, start_pos, hit = eng._prepare_b1_cache_with_tree(
                p_ids,
                max_full_len=len(p_ids) + 8,
                sightings=1,
                kv_mode=kv_m,
                pin_session=True,
            )
            assert start_pos == 0 and hit is False and c1[0]["qcache"] is not None
            assert pds.is_pinned(fkey) is False, f"Disk pin leaked for cold {kv_m}!"

        # Cold publishable `fp16` with `pin_session=True` MUST still pin and admit on first turn!
        p_fp16 = [9000 + j for j in range(ct + 4)]
        fkey_fp16 = chain_key(ROOT_KEY, p_fp16[:ct])
        c_fp16, start_pos_fp16, hit_fp16 = eng._prepare_b1_cache_with_tree(
            p_fp16,
            max_full_len=len(p_fp16) + 8,
            sightings=1,
            kv_mode="fp16",
            pin_session=True,
        )
        assert hit_fp16 is False and start_pos_fp16 == ct
        assert c_fp16[0].get("qcache") is None
        assert pds.is_pinned(fkey_fp16) is True
        assert fkey_fp16 in ptree._nodes
    finally:
        pds.close()
