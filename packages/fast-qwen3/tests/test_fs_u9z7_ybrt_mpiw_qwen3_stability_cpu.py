"""Pure-CPU regression suite for Lane BA (`fast-qwen3` stability bundle).

Covers:
  1. `P1 fs-u9z7` Part B (`model.py` + `engine.py`):
     - `4/4` closed-pool `GrowingKVCache.ensure_mapped` calls raising `RuntimeError`
     - Plane-2 OOM + `commit_map_fence` fault propagating `MemoryError` with `0` leaks & locked fence
     - Warm `B=4..16` ragged `GrowingKVCache.ensure_mapped` hitting `0`-lock fast path & locked `_snapshot_all_sparse_unmapped`
     - Lane AU blind-review Note 1: `defer_seal_active` rollback restoring `_defer_base_offset` (not pre-seal deferred `offset`)
     - 8-layer deferred-prefill seal OOM leaking `0` pages & restoring exact pre-seal `prev_sealed`/window state (`0` split-brain)
     - `_restore_prefix_into_rolling_slot` mixed `[bf16_2tuple, kv_win_v1/quant7]` chains & `bf16+fp16` non-f32 cast
  2. `P1 fs-ybrt` Part B (`engine.py`):
     - Qwen3 publish rollback preserving pre-existing RAM nodes (`k1..k2`) under `ptree._lock`
     - Continuing `d+1..N` past an already-snapshotted `d=2` node in both tree-advance and rolling publish
     - Rolling publish `BaseException` rollback cleaning up `uncommitted_keys`
     - `estimate_qwen3_resident_model_and_runtime_bytes` counting deduped `_cold_lm_head.wired_bytes`
  3. `P1 fs-mpiw` Part C (`engine.py`):
     - Byte/entry-bounded `tree_cache_by_leaf` LRU (`<= 1` snap on `<= 16 GB`, UMA headroom cap) + `finally:` cleanup
     - Pre-match lookup yielding `1x` SSD read across 4 identical docs without shadowing deeper snapshots
     - `session_id` forwarding through `_restore_from_tree_and_advance_chunks` (and `generate()`)
  4. `P1 fs-zl7c` Part C — Qwen3 (`engine.py`):
     - `FastQwen3Engine.close()` closing `prefix_disk_store` safely (`BaseException`-safe, idempotent, retryable)
     - `FastQwen3Engine.__init__` failure closing an already-opened `prefix_disk_store`
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("FAST_SILICON_CPU_ONLY", "1")

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import PrefixMatch, PrefixTree, ROOT_KEY, chain_key
import fast_shared.sparse_kv as skv
from fast_shared.sparse_kv import SparseKvPagePool

import fast_qwen3.engine as q3_engine_mod
from fast_qwen3.engine import (
    FastQwen3Engine,
    _BoundedTreeLeafCache,
    _recommended_tree_leaf_cache_limits,
    estimate_qwen3_resident_model_and_runtime_bytes,
)
from fast_qwen3.model import (
    FastQwen3Model,
    GrowingKVCache,
    _snapshot_all_sparse_unmapped,
    close_hybrid_cache,
)
from fast_qwen3.rolling import RollingHybridCache

from test_fast_qwen3_cpu import (
    _make_synthetic_qwen3_weights,
    _make_tiny_byte_tokenizer,
    _small_dense_cfg,
)
from test_fs_mykb_qwen3_sparse_qcache_cpu import _CountingLock, _make_pool


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    skv.reset_sparse_kv_probe_cache()
    mx.random.seed(97)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)
        skv.reset_sparse_kv_probe_cache()


def _make_tiny_engine(
    tmp_path: Path,
    *,
    seed: int = 31,
    prefix_cache_mb: int | str = 32,
    prefix_disk_dir: Path | None = None,
    prefix_disk_min_tokens: int = 1024,
    prefix_disk_admission_min_hits: int = 2,
    prefix_disk_pin_sessions: bool = True,
    max_prefix_cache_entries: int = 0,
    kv_i8: bool | str = "bf16",
    n_layers: int = 4,
) -> FastQwen3Engine:
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    if n_layers != cfg.num_hidden_layers:
        cfg = replace(
            cfg,
            num_hidden_layers=n_layers,
            layer_types=tuple("full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(n_layers)),
        )
    w = _make_synthetic_qwen3_weights(cfg, seed=seed, include_mtp=False)
    model = FastQwen3Model(cfg, w, enable_fusion=False)
    return FastQwen3Engine(
        model=model,
        tokenizer=tok,
        warmup=False,
        prefix_cache_mb=prefix_cache_mb,
        prefix_disk_dir=prefix_disk_dir,
        prefix_disk_budget_mb=128,
        prefix_disk_min_tokens=prefix_disk_min_tokens,
        prefix_disk_admission_min_hits=prefix_disk_admission_min_hits,
        prefix_disk_pin_sessions=prefix_disk_pin_sessions,
        max_prefix_cache_entries=max_prefix_cache_entries,
        kv_i8=kv_i8,
        mlx_cache_limit_mb=64,
    )


# ---------------------------------------------------------------------------
# 1. P1 fs-u9z7 Part B (model.py & engine.py)
# ---------------------------------------------------------------------------


def test_fs_u9z7_closed_pool_all_four_ensure_mapped_paths_raise_runtime_error_cpu() -> None:
    """All 4 closed-pool `GrowingKVCache.ensure_mapped` paths raise `RuntimeError` instead of silent `0`."""
    # Dense cache (`sparse_pool=None`) remains a 0-returning no-op.
    dense = GrowingKVCache(step=64, kv_i8="q8")
    assert dense.ensure_mapped(0, 8) == 0
    dense.close()

    # Path 1: pre-init (`qc._sparse is None`) on a closed pool -> raises RuntimeError!
    _, pool_pre = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    cache_pre = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool_pre, sparse_capacity=128)
    pool_pre.close()
    try:
        # Invalid arguments still fail upfront with ValueError before the closed-pool check.
        with pytest.raises(ValueError):
            cache_pre.ensure_mapped(-1, 0)
        with pytest.raises(ValueError):
            cache_pre.ensure_mapped(129, 0)
        with pytest.raises(RuntimeError, match="closed"):
            cache_pre.ensure_mapped(0, 8)
        with pytest.raises(RuntimeError, match="closed"):
            cache_pre.ensure_mapped(0, 0)
    finally:
        cache_pre.close()

    # Paths 2-4 (+ warm positive span + direct `_sparse.close()`): post-init on a closed pool.
    _, pool_post = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    cache_post = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool_post, sparse_capacity=128)
    try:
        k_in = (mx.random.normal((2, 1, 8, 64)) * 0.2).astype(mx.bfloat16)
        v_in = (mx.random.normal((2, 1, 8, 64)) * 0.2).astype(mx.bfloat16)
        cache_post._write_bf16(k_in, v_in)
        assert cache_post._qcache is not None and cache_post._qcache._sparse is not None

        pool_post.close()
        # Path 2: empty `slot_ids=[]`
        with pytest.raises(RuntimeError, match="closed"):
            cache_post.ensure_mapped(0, 8, slot_ids=[])
        # Path 3: scalar zero span `0`
        with pytest.raises(RuntimeError, match="closed"):
            cache_post.ensure_mapped(0, 0)
        # Path 4: all-zero sequence spans `[0, 0]`
        with pytest.raises(RuntimeError, match="closed"):
            cache_post.ensure_mapped([0, 0], [0, 0])
        # Warm positive span on closed pool also raises RuntimeError!
        with pytest.raises(RuntimeError, match="closed"):
            cache_post.ensure_mapped(0, 1)
    finally:
        cache_post.close()

    # Direct `qc._sparse.close()` (while pool is still open) also raises RuntimeError on all paths.
    _, pool_dir = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    cache_dir = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool_dir, sparse_capacity=128)
    try:
        k_in = (mx.random.normal((2, 1, 8, 64)) * 0.2).astype(mx.bfloat16)
        v_in = (mx.random.normal((2, 1, 8, 64)) * 0.2).astype(mx.bfloat16)
        cache_dir._write_bf16(k_in, v_in)
        assert cache_dir._qcache is not None and cache_dir._qcache._sparse is not None
        cache_dir._qcache._sparse.close()
        for call in (
            lambda: cache_dir.ensure_mapped(0, 8, slot_ids=[]),
            lambda: cache_dir.ensure_mapped(0, 0),
            lambda: cache_dir.ensure_mapped([0, 0], [0, 0]),
            lambda: cache_dir.ensure_mapped(0, 8),
        ):
            with pytest.raises(RuntimeError, match="closed"):
                call()
    finally:
        cache_dir.close()
        pool_dir.close()


def test_fs_u9z7_plane2_oom_and_commit_map_fence_fault_zero_leaks_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plane-2 OOM + `commit_map_fence` fault propagates `MemoryError`, locks fence commit, and leaks `0` pages."""
    _, pool = _make_pool(max_phys_pages=128, page_size_bytes=4096)
    counting_lock = _CountingLock(pool._lock)
    pool._lock = counting_lock  # type: ignore[assignment]
    cache = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool, sparse_capacity=4096)
    try:
        # Warm slot 0 & 1 on page 0 (`offset=16`).
        k0 = (mx.random.normal((2, 1, 16, 64)) * 0.2).astype(mx.bfloat16)
        v0 = (mx.random.normal((2, 1, 16, 64)) * 0.2).astype(mx.bfloat16)
        cache._write_bf16(k0, v0)
        assert cache._qcache is not None and cache._qcache._sparse is not None
        planes = cache._qcache._sparse.planes
        assert len(planes) == 3

        # Pick an offset crossing a fresh page on ALL 3 planes (meta_tpp=2048 -> pos=2048 crosses all 3!).
        meta_tpp = planes[1].toks_per_page
        cross_pos = meta_tpp
        assert cross_pos + 16 <= 4096
        pages_before = pool.allocated_phys_pages
        assert pages_before > 0

        # Plane 0 maps 4 pages (2 slots x K/V), Plane 1 maps 4 pages (8 total!), Plane 2 OOMs!
        def _boom_plane2(*_a: Any, **_kw: Any) -> int:
            raise MemoryError("injected plane-2 sparse OOM")

        orig_p2 = planes[2].ensure_mapped_batch_for_write
        monkeypatch.setattr(planes[2], "ensure_mapped_batch_for_write", _boom_plane2)

        # Inject transient fault on the FIRST `commit_map_fence()` call (the one in `ensure_mapped`'s `finally:`)!
        orig_commit = pool.commit_map_fence
        commit_calls = [0]

        def _flaky_commit() -> None:
            commit_calls[0] += 1
            if commit_calls[0] == 1:
                raise RuntimeError("injected commit_map_fence transient fault")
            orig_commit()

        monkeypatch.setattr(pool, "commit_map_fence", _flaky_commit)

        with pytest.raises(MemoryError, match="injected plane-2 sparse OOM"):
            cache.ensure_mapped(cross_pos, 16)

        assert commit_calls[0] >= 2
        assert pool.allocated_phys_pages == pages_before
        assert not pool.has_uncommitted_fence
        for p in planes:
            assert p.slot_mapped_pages(0) == (1, 1)
            assert p.slot_mapped_pages(1) == (1, 1)

        # Even if `commit_map_fence()` fails permanently, `MemoryError` must NEVER be masked!
        def _perm_fail_commit() -> None:
            raise RuntimeError("permanent commit_map_fence fault")

        monkeypatch.setattr(pool, "commit_map_fence", _perm_fail_commit)
        with pytest.raises(MemoryError, match="injected plane-2 sparse OOM"):
            cache.ensure_mapped(cross_pos, 16)

        monkeypatch.setattr(pool, "commit_map_fence", orig_commit)
        monkeypatch.setattr(planes[2], "ensure_mapped_batch_for_write", orig_p2)
    finally:
        cache.close()
        pool.close()
    assert pool.allocated_phys_pages == 0


@pytest.mark.parametrize("batch_size", [4, 8, 16])
def test_fs_u9z7_warm_ragged_b4_to_b16_zero_lock_fast_path_cpu(batch_size: int) -> None:
    """Warm ragged `GrowingKVCache.ensure_mapped` hits `0` `pool._lock` acquires at `B=4, 8, 16`."""
    _, pool = _make_pool(max_phys_pages=512, page_size_bytes=4096)
    counting_lock = _CountingLock(pool._lock)
    pool._lock = counting_lock  # type: ignore[assignment]
    cache = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool, sparse_capacity=256)
    try:
        k0 = (mx.random.normal((batch_size, 1, 16, 64)) * 0.2).astype(mx.bfloat16)
        v0 = (mx.random.normal((batch_size, 1, 16, 64)) * 0.2).astype(mx.bfloat16)
        cache._write_bf16(k0, v0)
        assert cache._qcache is not None and cache._qcache._sparse is not None
        planes = cache._qcache._sparse.planes

        slow_calls = [0]
        orig_fns = [p.ensure_mapped_batch_for_write for p in planes]
        for p, orig in zip(planes, orig_fns):
            def _spy(*a: Any, _orig: Any = orig, **kw: Any) -> int:
                slow_calls[0] += 1
                return int(_orig(*a, **kw))

            p.ensure_mapped_batch_for_write = _spy  # type: ignore[method-assign]

        try:
            ragged_starts = [8 + (i % 7) * 2 for i in range(batch_size)]
            ragged_spans = [1 + (i % 5) for i in range(batch_size)]
            mixed_zero_spans = [0 if (i % 3 == 0) else (1 + (i % 4)) for i in range(batch_size)]

            counting_lock.acquire_count = 0
            for _ in range(10):
                assert cache.ensure_mapped(ragged_starts, ragged_spans) == 0
                assert cache.ensure_mapped(ragged_starts, mixed_zero_spans) == 0
                assert (
                    cache.ensure_mapped(
                        tuple(ragged_starts),
                        tuple(ragged_spans),
                        slot_ids=tuple(range(batch_size)),
                    )
                    == 0
                )
            assert counting_lock.acquire_count == 0
            assert slow_calls[0] == 0
        finally:
            for p, orig in zip(planes, orig_fns):
                p.ensure_mapped_batch_for_write = orig  # type: ignore[method-assign]

        # `_snapshot_all_sparse_unmapped` MUST acquire `pool._lock` and deduplicate duplicate planes.
        counting_lock.acquire_count = 0
        pre_u, _ = _snapshot_all_sparse_unmapped([planes[0], planes[0], planes[1], planes[2]])
        assert counting_lock.acquire_count >= 1
        assert len(pre_u) <= 3
    finally:
        cache.close()
        pool.close()
    assert pool.allocated_phys_pages == 0


def test_fs_u9z7_defer_seal_active_capture_rollback_state_note1_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lane AU Note 1: OOM during `seal_deferred_prefill` restores `_defer_base_offset`, NOT deferred `offset`."""
    for trigger_mode in ("append_chunk_payloads", "attend_ragged"):
        _, pool = _make_pool(max_phys_pages=64, page_size_bytes=4096)
        cache = GrowingKVCache(
            step=64,
            kv_i8="q4_quarot",
            kv_bf16_window=True,
            sparse_pool=pool,
            sparse_capacity=256,
        )
        try:
            assert cache._qcache is not None
            qc = cache._qcache
            # Commit 16 base tokens (`sink_len=8, n_sealed=0, hot_len=8`, 0 sparse pages yet).
            k_base = (mx.random.normal((1, 1, 16, 64)) * 0.2).astype(mx.bfloat16)
            v_base = (mx.random.normal((1, 1, 16, 64)) * 0.2).astype(mx.bfloat16)
            cache._write_bf16(k_base, v_base)
            assert qc.offset == 16 and qc.sink_len == 8 and qc.n_sealed == 0 and qc.hot_len == 8
            assert pool.allocated_phys_pages == 0

            # Begin deferred prefill and stage 64 more tokens (`qc.offset == 80`, `_defer_base_offset == 16`).
            assert qc.begin_deferred_prefill(expected_total_tokens=128) is True
            k_stage = (mx.random.normal((1, 1, 64, 64)) * 0.2).astype(mx.bfloat16)
            v_stage = (mx.random.normal((1, 1, 64, 64)) * 0.2).astype(mx.bfloat16)
            cache._write_bf16(k_stage, v_stage)
            assert qc.defer_seal_active is True
            assert qc._defer_base_offset == 16
            assert qc.offset == 80

            orig_seal = qc.seal_deferred_prefill

            def _oom_seal(*_a: Any, **_kw: Any) -> int:
                # Mirror real `seal_deferred_prefill` failure after clearing deferred state and partially allocating.
                qc.discard_deferred_prefill()
                raise MemoryError("simulated OOM inside seal_deferred_prefill")

            monkeypatch.setattr(qc, "seal_deferred_prefill", _oom_seal)
            try:
                with pytest.raises(MemoryError, match="simulated OOM inside seal_deferred_prefill"):
                    if trigger_mode == "append_chunk_payloads":
                        k_extra = (mx.random.normal((1, 1, 8, 64)) * 0.2).astype(mx.bfloat16)
                        v_extra = (mx.random.normal((1, 1, 8, 64)) * 0.2).astype(mx.bfloat16)
                        cache.append_chunk_payloads([(k_extra, v_extra)])
                    else:
                        q_step = (mx.random.normal((1, 2, 1, 64)) * 0.2).astype(mx.bfloat16)
                        k_step = (mx.random.normal((1, 1, 1, 64)) * 0.2).astype(mx.bfloat16)
                        v_step = (mx.random.normal((1, 1, 1, 64)) * 0.2).astype(mx.bfloat16)
                        cache.attend(q_step, k_step, v_step, scale=1.0 / 8.0, mask="causal", valid_lengths=[1])
            finally:
                monkeypatch.setattr(qc, "seal_deferred_prefill", orig_seal)

            # Critical assertion: `qc.offset` MUST be 16 (`_defer_base_offset`), NOT 80!
            assert qc.defer_seal_active is False
            assert qc.offset == 16
            assert qc.sink_len == 8
            assert qc.n_sealed == 0
            assert qc.hot_len == 8
            assert pool.allocated_phys_pages == 0
        finally:
            cache.close()
            pool.close()


def test_fs_u9z7_8layer_deferred_prefill_seal_oom_zero_leaks_and_zero_split_brain_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8-layer deferred-prefill seal OOM leaks `0` pages and restores exact `prev_sealed`/window state (`0` split-brain)."""
    eng = _make_tiny_engine(tmp_path, prefix_cache_mb=0, kv_i8="q4_quarot")
    try:
        # Case A: Cold 8-layer sparse cache (`prev_sealed == 0`); pool fits 4 layers (24 pages), OOMs on layer 4!
        _, pool_cold = _make_pool(max_phys_pages=24, page_size_bytes=4096)
        layers_cold = [
            GrowingKVCache(
                step=64,
                kv_i8="q4_quarot",
                kv_bf16_window=True,
                sparse_pool=pool_cold,
                sparse_capacity=256,
            )
            for _ in range(8)
        ]

        def _fake_fwd_cold(toks: mx.array, cache: list[Any]) -> mx.array:
            s = int(toks.shape[1])
            for ly in cache:
                if isinstance(ly, GrowingKVCache):
                    k = (mx.random.normal((1, 1, s, 64)) * 0.2).astype(mx.bfloat16)
                    v = (mx.random.normal((1, 1, s, 64)) * 0.2).astype(mx.bfloat16)
                    ly._write_bf16(k, v)
            return mx.zeros((1, s, eng.model.cfg.hidden_size), dtype=mx.bfloat16)

        monkeypatch.setattr(eng.model, "forward_hidden", _fake_fwd_cold)
        try:
            with pytest.raises(MemoryError):
                eng._prefill_tail_chunked(
                    layers_cold,  # type: ignore[arg-type]
                    [10 + (i % 30) for i in range(96)],
                    chunk_size=64,
                    defer_seal=True,
                    uma_headroom_bytes=16 << 30,
                )
            # Zero leaked pages (24/24 reclaimed) and zero split-brain across all 8 layers!
            assert pool_cold.allocated_phys_pages == 0
            for ly in layers_cold:
                assert ly._qcache is not None
                qc = ly._qcache
                assert qc.defer_seal_active is False
                assert qc._defer_k is None and qc._defer_v is None
                assert qc.n_sealed == 0
                assert qc.sink_len == 0
                assert qc.hot_len == 0
                assert qc.offset == 0
                assert qc._sparse is None
        finally:
            close_hybrid_cache(layers_cold)
            pool_cold.close()

        # Case B: Warm 8-layer sparse cache (`prev_sealed == 32, sink == 8, hot == 32, offset == 72`),
        # sealing another 128 tokens allocates a 2nd word page per layer; layer 4 OOMs -> 0 leaks & 0.0 ULP parity!
        _, pool_warm = _make_pool(max_phys_pages=56, page_size_bytes=4096)
        layers_warm = [
            GrowingKVCache(
                step=64,
                kv_i8="q4_quarot",
                kv_bf16_window=True,
                sparse_pool=pool_warm,
                sparse_capacity=512,
            )
            for _ in range(8)
        ]
        try:
            k_pre = (mx.random.normal((1, 1, 72, 64)) * 0.2).astype(mx.bfloat16)
            v_pre = (mx.random.normal((1, 1, 72, 64)) * 0.2).astype(mx.bfloat16)
            pre_refs: list[tuple[np.ndarray, np.ndarray]] = []
            for ly in layers_warm:
                ly._write_bf16(k_pre, v_pre)
                assert ly._qcache is not None
                assert ly._qcache.sink_len == 8 and ly._qcache.n_sealed == 32 and ly._qcache.hot_len == 32
                kb, vb = ly._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
                mx.eval(kb, vb)  # guard: allow-eval
                pre_refs.append((np.asarray(kb.astype(mx.float32)), np.asarray(vb.astype(mx.float32))))

            pages_warm_before = pool_warm.allocated_phys_pages
            assert pages_warm_before == 48  # 8 layers * 6 pages (3 planes * K/V)

            # Adding 128 tokens pushes n_sealed from 32 -> 160 (crossing words_tpp=128 -> +2 pages/layer).
            # Pool has only 8 spare pages (56 - 48) -> layers 0..3 allocate 8 pages, layer 4 OOMs!
            with pytest.raises(MemoryError):
                eng._prefill_tail_chunked(
                    layers_warm,  # type: ignore[arg-type]
                    [20 + (i % 30) for i in range(128)],
                    chunk_size=64,
                    defer_seal=True,
                    uma_headroom_bytes=16 << 30,
                )

            assert pool_warm.allocated_phys_pages == pages_warm_before
            for ly, (k_ref, v_ref) in zip(layers_warm, pre_refs):
                assert ly._qcache is not None
                qc = ly._qcache
                assert qc.defer_seal_active is False
                assert qc._defer_k is None and qc._defer_v is None
                assert qc.sink_len == 8
                assert qc.n_sealed == 32
                assert qc.hot_len == 32
                assert qc.offset == 72
                ka, va = qc.fetch_dequantized(out_dtype=mx.bfloat16)
                mx.eval(ka, va)  # guard: allow-eval
                assert np.array_equal(k_ref, np.asarray(ka.astype(mx.float32)))
                assert np.array_equal(v_ref, np.asarray(va.astype(mx.float32)))
        finally:
            close_hybrid_cache(layers_warm)
            pool_warm.close()
    finally:
        eng.close()


def test_fs_u9z7_rolling_restore_mixed_chains_and_bf16_fp16_no_f32_upcast_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_restore_prefix_into_rolling_slot` restores mixed `[bf16, kv_win_v1/quant7]` chains and never upcasts `bf16+fp16` to `float32`."""
    eng = _make_tiny_engine(tmp_path, prefix_cache_mb=16, kv_i8="bf16")
    try:
        assert eng.prefix_tree is not None
        ct = eng.prefix_tree.chunk_tokens
        rcache = RollingHybridCache(eng.model, b_slots=2, cap=1024, gdn_state_mode="fp32")
        kv_entries = [e for e in rcache.layer_caches if hasattr(e, "k_buf")]
        gdn_entries = [e for e in rcache.layer_caches if not hasattr(e, "k_buf")]
        assert len(kv_entries) == 1 and len(gdn_entries) == 3
        n_kv = kv_entries[0].n_kv
        hd = kv_entries[0].head_dim

        # Build dummy valid GDN snapshot matching `gdn_entries`.
        gdn_snap = tuple(
            (
                mx.zeros((1, g.conv_depth, g.channels), dtype=mx.bfloat16),
                mx.zeros((1, g.hv, g.dv, g.dk), dtype=mx.float32),
            )
            for g in gdn_entries
        )

        # Build chunk 0 (BF16 2-tuple) and chunk 1 payloads (kv_win_v1, q8 quant7, fp16 2-tuple).
        k0 = (mx.random.normal((1, n_kv, ct, hd)) * 0.2).astype(mx.bfloat16)
        v0 = (mx.random.normal((1, n_kv, ct, hd)) * 0.2).astype(mx.bfloat16)
        k1 = (mx.random.normal((1, n_kv, ct, hd)) * 0.2).astype(mx.bfloat16)
        v1 = (mx.random.normal((1, n_kv, ct, hd)) * 0.2).astype(mx.bfloat16)
        mx.eval(k0, v0, k1, v1)  # guard: allow-eval

        # Extract a real `kv_win_v1` payload (chunk 1 of a `q4_quarot` window cache).
        qwin_src = GrowingKVCache(step=ct, kv_i8="q4_quarot", kv_bf16_window=True)
        qwin_src._write_bf16(k1, v1)
        win_chunk = qwin_src.extract_chunk_payload(0, ct)
        assert len(win_chunk) == 3 and win_chunk[0] == b"kv_win_v1"

        # Extract a real `quant7` (`q8`) payload.
        q8_src = GrowingKVCache(step=ct, kv_i8="q8", kv_bf16_window=False)
        q8_src._write_bf16(k1, v1)
        q8_chunk = q8_src.extract_chunk_payload(0, ct)
        assert len(q8_chunk) == 7 and q8_chunk[0] == b"q8"

        prompt_ids = [15 + (i % 50) for i in range(2 * ct + 5)]
        k_root = chain_key(ROOT_KEY, prompt_ids[:ct])
        k_leaf = chain_key(k_root, prompt_ids[ct : 2 * ct])

        # Case A: mixed `[bf16_2tuple, kv_win_v1]` AND `[bf16_2tuple, q8_7tuple]` both restore `2*ct` tokens!
        for second_chunk in (win_chunk, q8_chunk):
            fake_match = PrefixMatch(
                keys=(k_root, k_leaf),
                chunks=(((k0, v0),), (second_chunk,)),
                snapshot=gdn_snap,
                reused_tokens=2 * ct,
            )
            monkeypatch.setattr(eng.prefix_tree, "match", lambda *_a, _m=fake_match, **_kw: _m)
            reused = eng._restore_prefix_into_rolling_slot(rcache, 0, prompt_ids)
            assert reused == 2 * ct

            # Compare restored slot against reference `GrowingKVCache.append_chunk_payloads`!
            ref_kv = GrowingKVCache(step=2 * ct, kv_i8="bf16")
            ref_kv.append_chunk_payloads([(k0, v0), second_chunk])
            assert ref_kv.keys is not None and ref_kv.values is not None
            rk = kv_entries[0].k_buf[0, : 2 * ct].transpose(1, 0, 2)  # [H_kv, T, D]
            rv = kv_entries[0].v_buf[0, : 2 * ct].transpose(1, 0, 2)
            mx.eval(rk, rv, ref_kv.keys, ref_kv.values)  # guard: allow-eval
            assert np.array_equal(
                np.asarray(rk.astype(mx.float32)),
                np.asarray(ref_kv.keys[0, :, : 2 * ct, :].astype(mx.bfloat16).astype(mx.float32)),
            )
            assert np.array_equal(
                np.asarray(rv.astype(mx.float32)),
                np.asarray(ref_kv.values[0, :, : 2 * ct, :].astype(mx.bfloat16).astype(mx.float32)),
            )

        # Case B: mixed-dtype 2-tuple `[bf16, fp16]` MUST cast to `bfloat16` BEFORE `mx.concatenate` (0 float32 upcast!).
        k1_fp16 = k1.astype(mx.float16)
        v1_fp16 = v1.astype(mx.float16)
        mx.eval(k1_fp16, v1_fp16)  # guard: allow-eval
        mixed_dt_match = PrefixMatch(
            keys=(k_root, k_leaf),
            chunks=(((k0, v0),), ((k1_fp16, v1_fp16),)),
            snapshot=gdn_snap,
            reused_tokens=2 * ct,
        )
        monkeypatch.setattr(eng.prefix_tree, "match", lambda *_a, **_kw: mixed_dt_match)

        orig_concat = mx.concatenate
        concat_dtypes: list[tuple[tuple[mx.Dtype, ...], mx.Dtype]] = []

        def _spy_concat(arrs: list[mx.array], *a: Any, **kw: Any) -> mx.array:
            in_dts = tuple(x.dtype for x in arrs)
            out = orig_concat(arrs, *a, **kw)
            concat_dtypes.append((in_dts, out.dtype))
            return out

        monkeypatch.setattr(mx, "concatenate", _spy_concat)
        try:
            reused_dt = eng._restore_prefix_into_rolling_slot(rcache, 1, prompt_ids)
        finally:
            monkeypatch.setattr(mx, "concatenate", orig_concat)

        assert reused_dt == 2 * ct
        assert len(concat_dtypes) == 2
        for in_dts, out_dt in concat_dtypes:
            assert in_dts == (mx.bfloat16, mx.bfloat16)
            assert out_dt == mx.bfloat16
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 2. P1 fs-ybrt Part B (engine.py)
# ---------------------------------------------------------------------------


def test_fs_ybrt_qwen3_publish_rollback_preserves_preexisting_and_continues_past_snapshot_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qwen3 publish preserves pre-existing `k1..k2` on `d=3` rollback, continues past `d=2` snapshot, and rolls back on `BaseException`."""
    eng = _make_tiny_engine(tmp_path, prefix_cache_mb=32, kv_i8="bf16")
    try:
        assert eng.prefix_tree is not None
        ptree = eng.prefix_tree
        ct = ptree.chunk_tokens
        prompt_ids = [12 + (i % 60) for i in range(4 * ct + 5)]
        c_toks = [prompt_ids[d * ct : (d + 1) * ct] for d in range(4)]
        k1 = chain_key(ROOT_KEY, c_toks[0])
        k2 = chain_key(k1, c_toks[1])
        k3 = chain_key(k2, c_toks[2])
        k4 = chain_key(k3, c_toks[3])

        # Helper dummy KV payload matching tiny model (1 full attn layer, n_kv=2, hd=32).
        dummy_kv = ((mx.zeros((1, 2, ct, 32), dtype=mx.bfloat16), mx.zeros((1, 2, ct, 32), dtype=mx.bfloat16)),)
        dummy_gdn = (
            (mx.zeros((1, 3, 192), dtype=mx.bfloat16), mx.zeros((1, 4, 32, 32), dtype=mx.float32)),
            (mx.zeros((1, 3, 192), dtype=mx.bfloat16), mx.zeros((1, 4, 32, 32), dtype=mx.float32)),
            (mx.zeros((1, 3, 192), dtype=mx.bfloat16), mx.zeros((1, 4, 32, 32), dtype=mx.float32)),
        )

        # (A) Pre-existing `k1..k2` (no snapshots yet) MUST survive `d=3` insert failure AND `d=3` attach failure!
        ptree.clear()
        assert ptree.insert(parent=None, tokens=c_toks[0], depth=1, chunk=dummy_kv) == k1
        assert ptree.insert(parent=k1, tokens=c_toks[1], depth=2, chunk=dummy_kv) == k2
        assert k1 in ptree._nodes and k2 in ptree._nodes

        # Force `d=3` insert to return None (budget exceeded) while holding counting lock.
        counting_lock = _CountingLock(ptree._lock)
        ptree._lock = counting_lock  # type: ignore[assignment]
        orig_insert = ptree.insert
        orig_attach = ptree.attach_snapshot

        def _fail_d3_insert(*a: Any, **kw: Any) -> str | None:
            if kw.get("depth") == 3:
                return None
            return orig_insert(*a, **kw)

        monkeypatch.setattr(ptree, "insert", _fail_d3_insert)
        _, _ = eng._restore_from_tree_and_advance_chunks(
            prompt_ids[: 3 * ct],
            kv_alloc=4 * ct,
            use_kvi8="bf16",
            limit=3 * ct,
            sightings=2,
        )
        assert k1 in ptree._nodes and k2 in ptree._nodes
        assert k3 not in ptree._nodes
        assert counting_lock.acquire_count > 0

        # Now let `d=3` insert succeed, but fail `attach_snapshot(k3, ...)`: ONLY `k3` is rolled back (`k1, k2` preserved!).
        monkeypatch.setattr(ptree, "insert", orig_insert)
        ptree.clear()
        assert ptree.insert(parent=None, tokens=c_toks[0], depth=1, chunk=dummy_kv) == k1
        assert ptree.insert(parent=k1, tokens=c_toks[1], depth=2, chunk=dummy_kv) == k2

        def _fail_d3_attach(key: str, snap: Any, **kw: Any) -> bool:
            if key == k3:
                rb = kw.get("rollback_keys_on_fail", ())
                if rb:
                    ptree.rollback_keys(rb)
                return False
            return orig_attach(key, snap, **kw)

        # Force snapshots only at d=3 (skip d=1,2 by letting total_tok > 1024 or patching attach on k3 only).
        monkeypatch.setattr(ptree, "attach_snapshot", _fail_d3_attach)
        # Pre-attach snapshots nowhere; call with 5 chunks (1280 tok > 1024) so ram_snap_depths = {5} -> wait,
        # let's test 3 chunks where d=1,2 already have snapshots? No, for d=1,2 WITHOUT snapshots and d=3 failing attach,
        # 1280 tok (>1024) has ram_snap_depths={5}, and if we fail d=3 insert it rolls back without deleting k1..k2;
        # for 3 chunks (768 <= 1024), ram_snap_depths={1,2,3}: d=1,2 attach succeeds (keeping k1,k2), d=3 fails attach -> k1,k2 kept & k3 rolled back!
        _, _ = eng._restore_from_tree_and_advance_chunks(
            prompt_ids[: 3 * ct],
            kv_alloc=4 * ct,
            use_kvi8="bf16",
            limit=3 * ct,
            sightings=2,
        )
        assert k1 in ptree._nodes and k2 in ptree._nodes
        assert k3 not in ptree._nodes
        monkeypatch.setattr(ptree, "attach_snapshot", orig_attach)

        # (B) `_restore_from_tree_and_advance_chunks`: existing snapshot at `d=2` MUST continue publishing `d=3..4`!
        ptree.clear()
        assert ptree.insert(parent=None, tokens=c_toks[0], depth=1, chunk=dummy_kv) == k1
        assert ptree.insert(parent=k1, tokens=c_toks[1], depth=2, chunk=dummy_kv) == k2
        assert ptree.attach_snapshot(k2, dummy_gdn) is True
        assert ptree.has_snapshot(k2) is True

        # Simulate concurrent race where `match()` saw empty before `k2` got its snapshot.
        orig_match = ptree.match
        monkeypatch.setattr(ptree, "match", lambda *_a, **_kw: PrefixMatch())
        try:
            _, start_pos = eng._restore_from_tree_and_advance_chunks(
                prompt_ids[: 4 * ct],
                kv_alloc=5 * ct,
                use_kvi8="bf16",
                limit=4 * ct,
                sightings=2,
            )
        finally:
            monkeypatch.setattr(ptree, "match", orig_match)
        assert start_pos == 4 * ct
        assert k3 in ptree._nodes and k4 in ptree._nodes
        assert ptree.has_snapshot(k4) is True

        # (C) `_advance_and_publish_prefix_for_rolling_slot`: existing snapshot at `stop_d=2` continues `d=3..4`!
        ptree.clear()
        assert ptree.insert(parent=None, tokens=c_toks[0], depth=1, chunk=dummy_kv) == k1
        assert ptree.insert(parent=k1, tokens=c_toks[1], depth=2, chunk=dummy_kv) == k2
        assert ptree.attach_snapshot(k2, dummy_gdn) is True

        rcache = RollingHybridCache(eng.model, b_slots=1, cap=5 * ct, gdn_state_mode="fp32")
        cur_pos, inserted = eng._advance_and_publish_prefix_for_rolling_slot(
            rcache,
            0,
            prompt_ids,
            start_pos=0,
            sightings=2,
            prefill_chunk_size=2 * ct,
        )
        assert cur_pos == 4 * ct
        assert inserted >= 2
        assert k3 in ptree._nodes and k4 in ptree._nodes
        assert ptree.has_snapshot(k4) is True

        # (D) `_advance_and_publish_prefix_for_rolling_slot`: `BaseException` mid-publish rolls back `uncommitted_keys`!
        ptree.clear()
        orig_insert_d = ptree.insert
        insert_count = [0]

        def _ki_on_second_insert(*a: Any, **kw: Any) -> str | None:
            insert_count[0] += 1
            if insert_count[0] == 2:
                raise KeyboardInterrupt("simulated KI mid rolling publish")
            return orig_insert_d(*a, **kw)

        monkeypatch.setattr(ptree, "insert", _ki_on_second_insert)
        # Use 2-chunk step (`prefill_chunk_size=512`, `int8_ef4` GDN so stop_depths=[2, 4]) -> insert #1 adds k1 to uncommitted_keys, insert #2 raises KI!
        rcache_q = RollingHybridCache(eng.model, b_slots=1, cap=5 * ct, gdn_state_mode="int8_ef4")
        try:
            with pytest.raises(KeyboardInterrupt, match="simulated KI mid rolling publish"):
                eng._advance_and_publish_prefix_for_rolling_slot(
                    rcache_q,
                    0,
                    prompt_ids,
                    start_pos=0,
                    sightings=2,
                    prefill_chunk_size=2 * ct,
                )
        finally:
            monkeypatch.setattr(ptree, "insert", orig_insert_d)
        assert ptree.node_count == 0
        assert ptree.bytes_held == 0
    finally:
        eng.close()


def test_fs_ybrt_cold_lm_head_wired_bytes_accounting_and_dedup_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`estimate_qwen3_resident_model_and_runtime_bytes` counts deduped `_cold_lm_head.wired_bytes` safely."""
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0, raising=False)
    base_w = mx.zeros((1024, 1024), dtype=mx.uint8)  # 1 MiB
    cold_400m = 400 << 20

    # 1) Uncounted `BitWovenQ8ColdLMHead`-shaped `_cold_lm_head` adds +400 MiB weight (+848 MiB total with headroom tier bump!).
    m_base = SimpleNamespace(parameters=lambda: {"w": base_w}, layers=(), _cold_lm_head=None)
    m_cold = SimpleNamespace(
        parameters=lambda: {"w": base_w},
        layers=(),
        _cold_lm_head=SimpleNamespace(wired_bytes=cold_400m),
    )
    est_base = estimate_qwen3_resident_model_and_runtime_bytes(m_base, b_slots=1)
    est_cold = estimate_qwen3_resident_model_and_runtime_bytes(m_cold, b_slots=1)
    assert est_base == (1 << 20) + (64 << 20)
    assert est_cold == (1 << 20) + cold_400m + (512 << 20)
    assert est_cold - est_base == 848 << 20

    # 2) Deduplication: if `_cold_lm_head` holds an `mx.array` already counted in `model.parameters()`, never double-count!
    shared_hi4 = mx.zeros((2 << 20,), dtype=mx.uint8)  # 2 MiB
    m_dedup = SimpleNamespace(
        parameters=lambda: {"w": base_w, "hi4": shared_hi4},
        layers=(),
        _cold_lm_head=SimpleNamespace(wired_bytes=(5 << 20), _w_hi4_mx=shared_hi4),
    )
    est_dedup = estimate_qwen3_resident_model_and_runtime_bytes(m_dedup, b_slots=1)
    # base (1 MiB) + hi4 (2 MiB) + deduped cold remainder (5 - 2 = 3 MiB) + 64 MiB headroom = 70 MiB
    assert est_dedup == (6 << 20) + (64 << 20)

    # 3) Zero-VRAM `ColdLMHead` (`wired_bytes=0`) adds 0 bytes; empty model stays fail-closed (`None`).
    m_empty_zero = SimpleNamespace(
        parameters=lambda: {},
        layers=(),
        _cold_lm_head=SimpleNamespace(wired_bytes=0),
    )
    assert estimate_qwen3_resident_model_and_runtime_bytes(m_empty_zero, b_slots=1) is None

    # 4) Malformed/bool/negative/raising `wired_bytes` are safely ignored.
    class _RaisingCold:
        @property
        def wired_bytes(self) -> int:
            raise RuntimeError("broken wired_bytes")

    for bad_cold in (
        SimpleNamespace(wired_bytes=True),
        SimpleNamespace(wired_bytes=np.bool_(True)),
        SimpleNamespace(wired_bytes="400"),
        SimpleNamespace(wired_bytes=1.5),
        SimpleNamespace(wired_bytes=-100),
        SimpleNamespace(wired_bytes=None),
        _RaisingCold(),
    ):
        m_bad = SimpleNamespace(parameters=lambda: {"w": base_w}, layers=(), _cold_lm_head=bad_cold)
        assert estimate_qwen3_resident_model_and_runtime_bytes(m_bad, b_slots=1) == est_base


# ---------------------------------------------------------------------------
# 3. P1 fs-mpiw Part C (engine.py)
# ---------------------------------------------------------------------------


def test_fs_mpiw_bounded_tree_cache_by_leaf_16gb_cap_uma_budget_and_finally_clear_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`tree_cache_by_leaf` enforces `<= 1` snap on `<= 16 GB`, UMA byte bounds, and `finally:` cleanup on error."""
    # 1) Tier limits across 8/16/24/36/48/64 GB + UMA headroom gating.
    assert _recommended_tree_leaf_cache_limits(8 << 30)[0] == 1
    assert _recommended_tree_leaf_cache_limits(16 << 30) == (1, 256 << 20)
    assert _recommended_tree_leaf_cache_limits(24 << 30) == (2, 512 << 20)
    assert _recommended_tree_leaf_cache_limits(36 << 30) == (4, 1024 << 20)
    m48, b48 = _recommended_tree_leaf_cache_limits(48 << 30)
    assert m48 == 8 and (512 << 20) <= b48 <= (2048 << 20)
    assert _recommended_tree_leaf_cache_limits(48 << 30, uma_headroom_bytes=0) == (0, 0)
    assert _recommended_tree_leaf_cache_limits(48 << 30, uma_headroom_bytes=400 << 20) == (8, 100 << 20)

    # 2) Direct `_BoundedTreeLeafCache` LRU & byte-cap eviction & oversized rejection.
    lru = _BoundedTreeLeafCache(max_entries=2, max_bytes=1000)
    c_a = [GrowingKVCache(step=16, kv_i8="bf16")]
    c_b = [GrowingKVCache(step=16, kv_i8="bf16")]
    c_c = [GrowingKVCache(step=16, kv_i8="bf16")]
    assert lru.put("ka", c_a, (1,), ("ka",), nbytes=400) is True
    assert lru.put("kb", c_b, (2,), ("kb",), nbytes=400) is True
    assert lru.get("ka") is not None  # refresh `ka` so `kb` is LRU
    assert lru.put("kc", c_c, (3,), ("kc",), nbytes=400) is True
    assert "ka" in lru and "kc" in lru and "kb" not in lru
    assert lru.bytes_held == 800 and lru.peak_entries == 2 and lru.evictions == 1
    # Oversized leaf (`1500 > 1000`) is NOT retained and sheds older leaves!
    assert lru.put("kbig", [GrowingKVCache(step=16, kv_i8="bf16")], (4,), ("kbig",), nbytes=1500) is False
    assert len(lru) == 0 and lru.bytes_held == 0

    # 3) End-to-end rolling `generate_batch` on a 16 GB host (`<= 1` snap across 4 distinct leaves + `finally:` clear on crash!).
    eng = _make_tiny_engine(tmp_path, prefix_cache_mb=32, max_prefix_cache_entries=0, kv_i8="bf16")
    try:
        eng._host_ram_bytes = 16 << 30
        monkeypatch.setattr(q3_engine_mod, "estimate_uma_headroom_bytes", lambda: 8 << 30)
        assert eng.prefix_tree is not None

        # Pre-populate 4 distinct 256-tok leaves in PrefixTree.
        prompts_4: list[str] = []
        for idx, tag in enumerate(("LEAF_ALPHA", "LEAF_BETA", "LEAF_GAMMA", "LEAF_DELTA")):
            p = f"{tag}_HDR " + (f"block_{idx}_record_content_entry " * 14) + f"end={idx}"
            prompts_4.append(p)
            _ = eng.generate(p, max_tokens=2, temperature=0.0, speculative=False)
        assert eng.prefix_tree.node_count >= 4

        res = eng.generate_batch(
            prompts_4,
            system_prompt=None,
            max_tokens=4,
            temperature=0.0,
            batch_size=4,
            rolling=True,
        )
        assert res.stats.get("rolling") is True
        assert int(res.stats["tree_leaf_cache_peak_entries"]) <= 1
        assert int(res.stats["tree_leaf_cache_evictions"]) >= 3

        # Inject failure inside `run_qwen3_decode_rolling` AFTER populating `tree_cache_by_leaf` -> `finally:` MUST clear it!
        captured_cache: list[_BoundedTreeLeafCache] = []

        def _boom_rolling(*args: Any, **kw: Any) -> Any:
            encoded_in = args[2]
            restore_fn = kw["prefix_restore_fn"]
            assert restore_fn is not None
            rc = RollingHybridCache(eng.model, b_slots=2, cap=1024, gdn_state_mode="fp32")
            reused = restore_fn(encoded_in[0], rc, 0, doc_idx=0)
            assert reused >= 256
            for cell in restore_fn.__closure__ or ():
                val = cell.cell_contents
                if isinstance(val, _BoundedTreeLeafCache):
                    captured_cache.append(val)
            assert captured_cache and len(captured_cache[0]) == 1
            raise KeyboardInterrupt("simulated mid-rolling interrupt")

        monkeypatch.setattr(q3_engine_mod, "run_qwen3_decode_rolling", _boom_rolling)
        with pytest.raises(KeyboardInterrupt, match="simulated mid-rolling interrupt"):
            eng.generate_batch(
                prompts_4,
                system_prompt=None,
                max_tokens=4,
                temperature=0.0,
                batch_size=4,
                rolling=True,
            )
        assert captured_cache
        assert len(captured_cache[0]) == 0
        assert captured_cache[0].bytes_held == 0
    finally:
        eng.close()


def test_fs_mpiw_pre_match_lookup_single_ssd_read_across_4_identical_docs_and_deeper_no_shadow_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-match `tree_cache_by_leaf` lookup does `1x` SSD read across 4 identical docs and never shadows deeper prefixes."""
    disk_dir = tmp_path / "mpiw_disk"
    eng = _make_tiny_engine(
        tmp_path,
        prefix_cache_mb=32,
        prefix_disk_dir=disk_dir,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
        max_prefix_cache_entries=0,
        kv_i8="bf16",
    )
    try:
        assert eng.prefix_tree is not None and eng.prefix_disk_store is not None
        ds = eng.prefix_disk_store
        eng._host_ram_bytes = 16 << 30
        monkeypatch.setattr(q3_engine_mod, "estimate_uma_headroom_bytes", lambda: 8 << 30)

        # >= 1024-tok shared prefix (4 full 256-tok chunks) so it qualifies for PrefixDiskStore.
        shared_doc = "SHARED_SSD_PREFIX " + ("ledger invoice clause entry row " * 40)
        enc_shared = eng.tokenizer.encode(shared_doc)
        assert len(enc_shared) >= 1024
        base_reused_toks = ((len(enc_shared) - 1) // 256) * 256
        four_same = [f"{shared_doc}q={i}" for i in range(4)]
        short_diff = "DIFFERENT_SHORT_PROMPT"

        # Populate SSD with the shared prefix, then clear RAM so all restores MUST originate from SSD.
        _ = eng.generate(four_same[0], max_tokens=4, temperature=0.0, speculative=False)
        assert eng.prefix_tree.flush_to_disk() >= 1
        eng.prefix_tree.clear()
        assert eng.prefix_tree.node_count == 0

        # Spy on actual SSD disk reads (`ds.get` and `ds.get_snapshot`).
        ssd_reads = [0]
        orig_get = ds.get
        orig_get_snap = ds.get_snapshot

        def _spy_get(*a: Any, **kw: Any) -> Any:
            ssd_reads[0] += 1
            return orig_get(*a, **kw)

        def _spy_get_snap(*a: Any, **kw: Any) -> Any:
            ssd_reads[0] += 1
            return orig_get_snap(*a, **kw)

        monkeypatch.setattr(ds, "get", _spy_get)
        monkeypatch.setattr(ds, "get_snapshot", _spy_get_snap)

        # Include 1 unrelated short doc so global `roll_pfx_len == 0` and all 4 identical-prefix docs
        # route through `_roll_prefix_restore`!
        res = eng.generate_batch(
            four_same + [short_diff],
            system_prompt=None,
            max_tokens=4,
            temperature=0.0,
            batch_size=4,
            rolling=True,
        )
        assert res.stats.get("rolling") is True
        # Exactly 1x SSD read across all 4 identical docs (NOT 4x or 5x)!
        assert ssd_reads[0] == 1
        assert int(res.stats["tree_leaf_cache_hits"]) == 3
        assert int(res.stats["tree_leaf_cache_peak_entries"]) == 1

        # Verify no deeper-prefix shadowing: publish a deeper (+256 tok) extension on top of `shared_doc` on SSD.
        deep_doc = shared_doc + ("second_chunk_appendix_schedule_line " * 14) + "tail=9"
        _ = eng.generate(deep_doc, max_tokens=2, temperature=0.0, speculative=False)
        eng.prefix_tree.flush_to_disk()
        eng.prefix_tree.clear()

        # First doc hits shallower leaf, second doc extends deeper: MUST restore full `deep_reused_toks`!
        reused_lens: list[int] = []
        expected_reused: list[int] = []

        def _check_depth_rolling(*args: Any, **kw: Any) -> Any:
            encoded_in = args[2]
            restore_fn = kw["prefix_restore_fn"]
            d1_exp = ((len(encoded_in[0]) - 1) // 256) * 256
            d2_exp = ((len(encoded_in[1]) - 1) // 256) * 256
            assert d2_exp >= d1_exp + 256
            expected_reused.extend((d1_exp, d2_exp))
            rc = RollingHybridCache(eng.model, b_slots=2, cap=d2_exp + 512, gdn_state_mode="fp32")
            reused_lens.append(restore_fn(encoded_in[0], rc, 0, doc_idx=0))
            reused_lens.append(restore_fn(encoded_in[1], rc, 1, doc_idx=1))
            raise RuntimeError("stop_after_probe")

        monkeypatch.setattr(q3_engine_mod, "run_qwen3_decode_rolling", _check_depth_rolling)
        with pytest.raises(RuntimeError, match="stop_after_probe"):
            eng.generate_batch(
                [four_same[0], deep_doc, short_diff],
                system_prompt=None,
                max_tokens=2,
                temperature=0.0,
                batch_size=2,
                rolling=True,
            )
        assert reused_lens == expected_reused
    finally:
        eng.close()


def test_fs_mpiw_session_id_forwarding_in_restore_from_tree_and_advance_chunks_cpu(
    tmp_path: Path,
) -> None:
    """`session_id` forwards through `_restore_from_tree_and_advance_chunks` and `generate()` into `PrefixTree`."""
    eng = _make_tiny_engine(tmp_path, prefix_cache_mb=32, max_prefix_cache_entries=0, kv_i8="bf16")
    try:
        assert eng.prefix_tree is not None
        ptree = eng.prefix_tree
        ct = ptree.chunk_tokens
        toks = [15 + (i % 50) for i in range(ct + 4)]
        k1 = chain_key(ROOT_KEY, toks[:ct])

        # 1) Direct miss + publish with `session_id="sess-A"`.
        _, start_a = eng._restore_from_tree_and_advance_chunks(
            toks,
            kv_alloc=2 * ct,
            use_kvi8="bf16",
            limit=ct,
            sightings=2,
            session_id="sess-A",
        )
        assert start_a == ct
        assert k1 in ptree._nodes
        assert ptree._nodes[k1].sessions == {"sess-A"}

        # 2) Direct hit with `session_id="sess-B"` tags `"sess-B"` too.
        _, start_b = eng._restore_from_tree_and_advance_chunks(
            toks,
            kv_alloc=2 * ct,
            use_kvi8="bf16",
            limit=ct,
            sightings=1,
            session_id="sess-B",
        )
        assert start_b == ct
        assert ptree._nodes[k1].sessions == {"sess-A", "sess-B"}

        # Releasing `"sess-A"` must NOT evict `"sess-B"`'s node; releasing `"sess-B"` evicts it!
        eng.release_prefix_session("sess-A", evict=True)
        assert k1 in ptree._nodes
        eng.release_prefix_session("sess-B", evict=True)
        assert k1 not in ptree._nodes

        # 3) End-to-end `eng.generate(..., session_id="sess-gen")` tags published nodes with `"sess-gen"`.
        long_prompt = "SESSION_FWD_HDR " + ("session ownership line payload text " * 14) + "end"
        _ = eng.generate(
            long_prompt,
            max_tokens=2,
            temperature=0.0,
            speculative=False,
            session_id="sess-gen",
        )
        assert ptree.node_count >= 1
        assert all(node.sessions == {"sess-gen"} for node in ptree._nodes.values())
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 4. P1 fs-zl7c Part C — Qwen3 (`engine.py`)
# ---------------------------------------------------------------------------


def test_fs_zl7c_qwen3_engine_close_closes_prefix_disk_store_and_base_exception_safe_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`FastQwen3Engine.close()` & `__init__` rollback close `prefix_disk_store` cleanly even under `BaseException`."""
    # (A) Normal close closes real `PrefixDiskStore` staging mmaps + worker pools and is idempotent.
    disk_a = tmp_path / "zl7c_a"
    eng_a = _make_tiny_engine(
        tmp_path,
        prefix_cache_mb=16,
        prefix_disk_dir=disk_a,
        prefix_disk_min_tokens=1024,
        prefix_disk_admission_min_hits=2,
        prefix_disk_pin_sessions=True,
    )
    assert eng_a.prefix_disk_store is not None
    ds_a = eng_a.prefix_disk_store
    prompt_long = "ZL7C_DISK_TEST " + ("staging mmap worker pool close check " * 40)
    _ = eng_a.generate(prompt_long, max_tokens=2, temperature=0.0, speculative=False)
    assert eng_a.prefix_tree is not None
    assert eng_a.prefix_tree.flush_to_disk() >= 1
    assert ds_a._io_pool_state.closed is False

    eng_a.close()
    assert ds_a._io_pool_state.closed is True
    assert len(ds_a._io_pool_state.idle) == 0
    # Idempotent 2nd close succeeds cleanly.
    eng_a.close()

    # (B) `BaseException` (`KeyboardInterrupt`) during `flush_to_disk` STILL closes `prefix_disk_store` & `model`!
    disk_b = tmp_path / "zl7c_b"
    eng_b = _make_tiny_engine(tmp_path, prefix_cache_mb=16, prefix_disk_dir=disk_b)
    assert eng_b.prefix_tree is not None and eng_b.prefix_disk_store is not None
    ds_b = eng_b.prefix_disk_store
    model_closed = [0]
    orig_mclose = getattr(eng_b.model, "close", None)

    def _spy_mclose() -> None:
        model_closed[0] += 1
        if callable(orig_mclose):
            orig_mclose()

    monkeypatch.setattr(eng_b.model, "close", _spy_mclose)
    monkeypatch.setattr(
        eng_b.prefix_tree,
        "flush_to_disk",
        lambda: (_ for _ in ()).throw(KeyboardInterrupt("KI in flush_to_disk")),
    )
    with pytest.raises(KeyboardInterrupt, match="KI in flush_to_disk"):
        eng_b.close()
    assert ds_b._io_pool_state.closed is True
    assert model_closed[0] == 1

    # (C) `BaseException` inside `prefix_disk_store.close()` still runs `model.close()` AND retry succeeds cleanly!
    eng_c = _make_tiny_engine(tmp_path, prefix_cache_mb=16)
    ds_close_calls = [0]
    m_close_c = [0]

    class _FlakyDiskStore:
        def close(self) -> None:
            ds_close_calls[0] += 1
            if ds_close_calls[0] == 1:
                raise KeyboardInterrupt("KI inside ds.close()")

    eng_c.prefix_disk_store = _FlakyDiskStore()
    monkeypatch.setattr(eng_c.model, "close", lambda: m_close_c.__setitem__(0, m_close_c[0] + 1))
    with pytest.raises(KeyboardInterrupt, match="KI inside ds.close"):
        eng_c.close()
    assert ds_close_calls[0] == 1
    assert m_close_c[0] == 1
    # Retry closes the disk store; 3rd call is idempotent (no duplicate close)!
    eng_c.close()
    assert ds_close_calls[0] == 2
    eng_c.close()
    assert ds_close_calls[0] == 2

    # (D) `__init__` failure after `PrefixDiskStore` creation closes `prefix_disk_store` cleanly (0 leaked mmaps/threads)!
    disk_d = tmp_path / "zl7c_init_fail"
    created_stores: list[PrefixDiskStore] = []
    orig_pds_init = PrefixDiskStore.__init__

    def _spy_pds_init(self_pds: PrefixDiskStore, *a: Any, **kw: Any) -> None:
        orig_pds_init(self_pds, *a, **kw)
        created_stores.append(self_pds)

    monkeypatch.setattr(PrefixDiskStore, "__init__", _spy_pds_init)
    tok_d = _make_tiny_byte_tokenizer(tmp_path)
    cfg_d = _small_dense_cfg(vocab_size=tok_d.vocab_size, tie=True)
    model_d = FastQwen3Model(cfg_d, _make_synthetic_qwen3_weights(cfg_d, seed=77, include_mtp=False))
    monkeypatch.setattr(
        FastQwen3Engine,
        "_run_warmup",
        lambda _self: (_ for _ in ()).throw(RuntimeError("simulated warmup failure")),
    )
    with pytest.raises(RuntimeError, match="simulated warmup failure"):
        FastQwen3Engine(
            model=model_d,
            tokenizer=tok_d,
            warmup=True,
            prefix_cache_mb=16,
            prefix_disk_dir=disk_d,
            mlx_cache_limit_mb=64,
        )
    assert len(created_stores) == 1
    assert created_stores[0]._io_pool_state.closed is True
    assert len(created_stores[0]._io_pool_state.idle) == 0



# ---------------------------------------------------------------------------
# 5. Blind-Review Findings 1-6 Regressions
# ---------------------------------------------------------------------------


def test_fs_u9z7_active_defer_error_in_write_and_attend_preserves_offset_and_new_len_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 1: errors during active deferred staging (`_write_bf16` / non-ragged `attend`) preserve `offset == _defer_base_offset + _defer_new_len`."""
    _, pool = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    cache = GrowingKVCache(
        step=64,
        kv_i8="q4_quarot",
        kv_bf16_window=True,
        sparse_pool=pool,
        sparse_capacity=256,
    )
    try:
        assert cache._qcache is not None
        qc = cache._qcache
        k_base = (mx.random.normal((1, 1, 16, 64)) * 0.2).astype(mx.bfloat16)
        v_base = (mx.random.normal((1, 1, 16, 64)) * 0.2).astype(mx.bfloat16)
        cache._write_bf16(k_base, v_base)
        assert qc.offset == 16

        assert qc.begin_deferred_prefill(expected_total_tokens=128) is True
        k_stage = (mx.random.normal((1, 1, 32, 64)) * 0.2).astype(mx.bfloat16)
        v_stage = (mx.random.normal((1, 1, 32, 64)) * 0.2).astype(mx.bfloat16)
        cache._write_bf16(k_stage, v_stage)
        assert qc.defer_seal_active is True
        assert qc._defer_base_offset == 16
        assert qc._defer_new_len == 32
        assert qc.offset == 48

        # (A) Failure in `_append_sketch_post_rope` during `_write_bf16` while still in deferred mode.
        orig_sketch = cache._append_sketch_post_rope
        monkeypatch.setattr(
            cache,
            "_append_sketch_post_rope",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("sketch write fault")),
        )
        k_add = (mx.random.normal((1, 1, 8, 64)) * 0.2).astype(mx.bfloat16)
        v_add = (mx.random.normal((1, 1, 8, 64)) * 0.2).astype(mx.bfloat16)
        try:
            with pytest.raises(RuntimeError, match="sketch write fault"):
                cache._write_bf16(k_add, v_add)
        finally:
            monkeypatch.setattr(cache, "_append_sketch_post_rope", orig_sketch)

        assert qc.defer_seal_active is True
        assert qc._defer_base_offset == 16
        assert qc._defer_new_len == 32
        assert qc.offset == 48

        # (B) Failure during non-ragged `attend()` while still in deferred mode.
        orig_q_attend = qc.attend

        def _boom_attend(*a: Any, **kw: Any) -> mx.array:
            # Advance deferred staging just like `QuantizedKVCache.attend` before failing.
            qc.write(a[1], a[2])
            raise RuntimeError("non-ragged attend fault")

        monkeypatch.setattr(qc, "attend", _boom_attend)
        q_step = (mx.random.normal((1, 2, 4, 64)) * 0.2).astype(mx.bfloat16)
        k_step = (mx.random.normal((1, 1, 4, 64)) * 0.2).astype(mx.bfloat16)
        v_step = (mx.random.normal((1, 1, 4, 64)) * 0.2).astype(mx.bfloat16)
        try:
            with pytest.raises(RuntimeError, match="non-ragged attend fault"):
                cache.attend(q_step, k_step, v_step, scale=1.0 / 8.0, mask="causal")
        finally:
            monkeypatch.setattr(qc, "attend", orig_q_attend)

        assert qc.defer_seal_active is True
        assert qc._defer_base_offset == 16
        assert qc._defer_new_len == 32
        assert qc.offset == 48
    finally:
        cache.close()
        pool.close()
    assert pool.allocated_phys_pages == 0


def test_fs_zl7c_fast_qwen3_model_close_base_exception_and_bitwoven_cold_head_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 2: `FastQwen3Model.close()` & `__del__` close non-`ColdLMHead` (`BitWovenQ8ColdLMHead`-like) heads even under `KeyboardInterrupt`."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=61, include_mtp=False), enable_fusion=False)

    # Non-`ColdLMHead` duck-typed cold head (mirrors `BitWovenQ8ColdLMHead`, which does not subclass `ColdLMHead`).
    closed_count = [0]

    class _BitWovenLikeColdHead:
        wired_bytes = 400 << 20

        def close(self) -> None:
            closed_count[0] += 1

    model._cold_lm_head = _BitWovenLikeColdHead()  # type: ignore[assignment]
    monkeypatch.setattr(
        model,
        "clear_mpp_packed_weights",
        lambda: (_ for _ in ()).throw(KeyboardInterrupt("KI in clear_mpp_packed_weights")),
    )
    with pytest.raises(KeyboardInterrupt, match="KI in clear_mpp_packed_weights"):
        model.close()
    assert closed_count[0] == 1
    assert model._cold_lm_head is None

    # `__del__` also closes duck-typed `BitWovenQ8ColdLMHead`-like handles cleanly.
    del_closed = [0]

    class _DelColdHead:
        def close(self) -> None:
            del_closed[0] += 1

    model._cold_lm_head = _DelColdHead()  # type: ignore[assignment]
    model.__del__()
    assert del_closed[0] == 1

    # Non-closeable `nn.Module` (e.g. `nn.Linear`) on `_cold_lm_head` is safely left alone.
    import mlx.nn as nn

    lin = nn.Linear(8, 8)
    model._cold_lm_head = lin
    monkeypatch.setattr(model, "clear_mpp_packed_weights", lambda: 0)
    model.close()
    assert model._cold_lm_head is lin


def test_fs_u9z7_prefill_tail_chunked_backup_capture_oom_and_partial_sink_restore_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 3: OOM during `pre_seal_states` capture discards deferred buffers on ALL layers, and partial-sink restore clears newly allocated `k_hot`/`v_hot`."""
    eng = _make_tiny_engine(tmp_path, prefix_cache_mb=0, kv_i8="q4_quarot")
    try:
        def _fake_fwd(toks: mx.array, cache: list[Any]) -> mx.array:
            s = int(toks.shape[1])
            for ly in cache:
                if isinstance(ly, GrowingKVCache):
                    k = (mx.random.normal((1, 1, s, 64)) * 0.2).astype(mx.bfloat16)
                    v = (mx.random.normal((1, 1, s, 64)) * 0.2).astype(mx.bfloat16)
                    ly._write_bf16(k, v)
            return mx.zeros((1, s, eng.model.cfg.hidden_size), dtype=mx.bfloat16)

        monkeypatch.setattr(eng.model, "forward_hidden", _fake_fwd)

        # (A) OOM during `pre_seal_states` backup capture (`mx.contiguous`) discards deferred state across all 4 layers.
        layers_a = [GrowingKVCache(step=64, kv_i8="q4_quarot", kv_bf16_window=True) for _ in range(4)]
        k_init = (mx.random.normal((1, 1, 72, 64)) * 0.2).astype(mx.bfloat16)
        v_init = (mx.random.normal((1, 1, 72, 64)) * 0.2).astype(mx.bfloat16)
        for ly in layers_a:
            ly._write_bf16(k_init, v_init)
            assert ly._qcache is not None and ly._qcache.hot_len == 32

        orig_contig = mx.contiguous
        contig_calls = [0]

        def _oom_during_backup_capture(arr: mx.array) -> mx.array:
            # Only fail once we reach `pre_seal_states` capture (when `arr` is the `(1, 1, 32, 64)` hot slice!).
            if tuple(arr.shape) == (1, 1, 32, 64):
                contig_calls[0] += 1
                if contig_calls[0] == 3:
                    raise MemoryError("OOM during pre_seal_states hot_bk capture")
            return orig_contig(arr)

        monkeypatch.setattr(mx, "contiguous", _oom_during_backup_capture)
        try:
            with pytest.raises(MemoryError, match="OOM during pre_seal_states"):
                eng._prefill_tail_chunked(
                    layers_a,  # type: ignore[arg-type]
                    [10 + (i % 20) for i in range(96)],
                    chunk_size=64,
                    defer_seal=True,
                    uma_headroom_bytes=16 << 30,
                )
        finally:
            monkeypatch.setattr(mx, "contiguous", orig_contig)
        assert contig_calls[0] == 3

        for ly in layers_a:
            assert ly._qcache is not None
            assert ly._qcache.defer_seal_active is False
            assert ly._qcache._defer_k is None and ly._qcache._defer_v is None
            assert ly._qcache.offset == 72

        # (B) Partial-sink (`prev_sink=4, prev_sealed=0, prev_hot=0`) mid-layer seal OOM clears newly created `k_hot`/`v_hot` and restores exact 4 sink tokens!
        _, pool_ps = _make_pool(max_phys_pages=12, page_size_bytes=4096)
        layers_ps = [
            GrowingKVCache(
                step=64,
                kv_i8="q4_quarot",
                kv_bf16_window=True,
                sparse_pool=pool_ps,
                sparse_capacity=256,
            )
            for _ in range(4)
        ]
        try:
            k_s4 = (mx.random.normal((1, 1, 4, 64)) * 0.2).astype(mx.bfloat16)
            v_s4 = (mx.random.normal((1, 1, 4, 64)) * 0.2).astype(mx.bfloat16)
            mx.eval(k_s4, v_s4)  # guard: allow-eval
            ref_k = np.asarray(k_s4.astype(mx.float32))
            ref_v = np.asarray(v_s4.astype(mx.float32))
            for ly in layers_ps:
                ly._write_bf16(k_s4, v_s4)
                assert ly._qcache is not None
                assert ly._qcache.sink_len == 4 and ly._qcache.n_sealed == 0 and ly._qcache.hot_len == 0
                assert ly._qcache.k_hot is None and ly._qcache.v_hot is None
            assert pool_ps.allocated_phys_pages == 0

            # Pool fits 2 layers (12 pages), layer 2 OOMs -> layers 0..1 had populated k_hot/v_hot and full sink!
            with pytest.raises(MemoryError):
                eng._prefill_tail_chunked(
                    layers_ps,  # type: ignore[arg-type]
                    [15 + (i % 25) for i in range(96)],
                    chunk_size=64,
                    defer_seal=True,
                    uma_headroom_bytes=16 << 30,
                )

            assert pool_ps.allocated_phys_pages == 0
            for ly in layers_ps:
                assert ly._qcache is not None
                qc = ly._qcache
                assert qc.defer_seal_active is False
                assert qc.sink_len == 4 and qc.n_sealed == 0 and qc.hot_len == 0 and qc.offset == 4
                assert qc._sparse is None
                assert qc.k_hot is None and qc.v_hot is None
                ka, va = qc.fetch_dequantized(out_dtype=mx.bfloat16)
                mx.eval(ka, va)  # guard: allow-eval
                assert np.array_equal(ref_k, np.asarray(ka.astype(mx.float32)))
                assert np.array_equal(ref_v, np.asarray(va.astype(mx.float32)))
        finally:
            close_hybrid_cache(layers_ps)
            pool_ps.close()
    finally:
        eng.close()


def test_fs_u9z7_mpiw_zl7c_review_nits_fence_rollback_stale_pop_and_pre_model_init_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Findings 4, 5, 6: `commit_map_fence` fault rollback when `not failed`, separate `close()` LIFO callbacks, stale pre-match pop, and pre-model `__init__` rollback."""
    # (1) Finding 5: `commit_map_fence()` raises on non-failed `ensure_mapped()` -> sets `failed=True` and rolls back newly mapped pages!
    _, pool_f5 = _make_pool(max_phys_pages=64, page_size_bytes=4096)
    cache_f5 = GrowingKVCache(step=64, kv_i8="q8", sparse_pool=pool_f5, sparse_capacity=256)
    try:
        k0 = (mx.random.normal((1, 1, 16, 64)) * 0.2).astype(mx.bfloat16)
        v0 = (mx.random.normal((1, 1, 16, 64)) * 0.2).astype(mx.bfloat16)
        cache_f5._write_bf16(k0, v0)
        pages_before = pool_f5.allocated_phys_pages
        orig_commit = pool_f5.commit_map_fence
        calls_f5 = [0]

        def _fail_once_commit() -> None:
            calls_f5[0] += 1
            if calls_f5[0] == 1:
                raise RuntimeError("transient fence fault after mapping")
            orig_commit()

        monkeypatch.setattr(pool_f5, "commit_map_fence", _fail_once_commit)
        with pytest.raises(RuntimeError, match="transient fence fault after mapping"):
            cache_f5.ensure_mapped(64, 16)
        assert pool_f5.allocated_phys_pages == pages_before
        monkeypatch.setattr(pool_f5, "commit_map_fence", orig_commit)
    finally:
        cache_f5.close()
        pool_f5.close()
    assert pool_f5.allocated_phys_pages == 0

    # (2) Finding 4: `gc.collect()` raising `KeyboardInterrupt` still runs `restore_wired_limit` & `mx.clear_cache`;
    #     interrupted `sp_pool.close()` stays in `_active_sparse_pools` for retry!
    eng_f4 = _make_tiny_engine(tmp_path, prefix_cache_mb=16)
    wired_restored = [0]
    cache_cleared = [0]
    eng_f4._prev_wired_limit = 123456
    monkeypatch.setattr(
        q3_engine_mod,
        "restore_wired_limit",
        lambda *_a, **_kw: wired_restored.__setitem__(0, wired_restored[0] + 1),
    )
    orig_mx_clear = getattr(mx, "clear_cache", None)
    monkeypatch.setattr(
        mx,
        "clear_cache",
        lambda: (cache_cleared.__setitem__(0, cache_cleared[0] + 1), orig_mx_clear() if callable(orig_mx_clear) else None),
    )
    pool_calls = [0]

    class _KiPool:
        def close(self) -> None:
            pool_calls[0] += 1
            if pool_calls[0] == 1:
                raise KeyboardInterrupt("KI inside sp_pool.close")

    ki_pool = _KiPool()
    eng_f4._active_sparse_pools.add(ki_pool)  # type: ignore[arg-type]
    with pytest.raises(KeyboardInterrupt, match="KI inside sp_pool.close"):
        eng_f4.close()
    assert ki_pool in eng_f4._active_sparse_pools
    assert wired_restored[0] == 1
    assert cache_cleared[0] >= 1
    # Retry closes `ki_pool` cleanly and removes it from `_active_sparse_pools`.
    eng_f4.close()
    assert pool_calls[0] == 2
    assert ki_pool not in eng_f4._active_sparse_pools

    # Also verify `KeyboardInterrupt` inside `gc.collect()` still runs `restore_wired_limit` & `mx.clear_cache`!
    eng_f4._prev_wired_limit = 654321
    wired_before_gc = wired_restored[0]
    clear_before_gc = cache_cleared[0]
    orig_gc_collect = q3_engine_mod.gc.collect
    monkeypatch.setattr(
        q3_engine_mod.gc,
        "collect",
        lambda: (_ for _ in ()).throw(KeyboardInterrupt("KI inside gc.collect")),
    )
    try:
        with pytest.raises(KeyboardInterrupt, match="KI inside gc.collect"):
            eng_f4.close()
    finally:
        monkeypatch.setattr(q3_engine_mod.gc, "collect", orig_gc_collect)
    assert wired_restored[0] == wired_before_gc + 1
    assert cache_cleared[0] >= clear_before_gc + 1

    # (3) Finding 6a: Stale evicted key in `tree_cache_by_leaf` is popped by pre-match lookup without serving stale hit.
    eng_stale = _make_tiny_engine(tmp_path, prefix_cache_mb=16, max_prefix_cache_entries=0, kv_i8="bf16")
    try:
        assert eng_stale.prefix_tree is not None
        p_long = "STALE_POP_HDR " + ("stale cache eviction test line block " * 14) + "end=1"
        p_short = "SHORT_OTHER_PROMPT"
        _ = eng_stale.generate(p_long, max_tokens=2, temperature=0.0, speculative=False)
        assert eng_stale.prefix_tree.node_count >= 1
        reused_pair: list[int] = []
        cache_lens_after_pop: list[int] = []

        def _probe_stale(*args: Any, **kw: Any) -> Any:
            encoded_in = args[2]
            restore_fn = kw["prefix_restore_fn"]
            rc = RollingHybridCache(eng_stale.model, b_slots=2, cap=1024, gdn_state_mode="fp32")
            reused_pair.append(restore_fn(encoded_in[0], rc, 0, doc_idx=0))
            leaf_cache = next(
                cell.cell_contents
                for cell in (restore_fn.__closure__ or ())
                if isinstance(cell.cell_contents, _BoundedTreeLeafCache)
            )
            assert len(leaf_cache) == 1
            # Evict all entries from `prefix_tree` so cached leaf is now stale!
            assert eng_stale.prefix_tree is not None
            eng_stale.prefix_tree.clear()
            reused_pair.append(restore_fn(encoded_in[0], rc, 1, doc_idx=1))
            cache_lens_after_pop.append(len(leaf_cache))
            raise RuntimeError("stop_stale_probe")

        monkeypatch.setattr(q3_engine_mod, "run_qwen3_decode_rolling", _probe_stale)
        with pytest.raises(RuntimeError, match="stop_stale_probe"):
            eng_stale.generate_batch(
                [p_long, p_short],
                system_prompt=None,
                max_tokens=2,
                temperature=0.0,
                batch_size=2,
                rolling=True,
            )
        assert reused_pair[0] >= 256
        assert reused_pair[1] == 0
        assert cache_lens_after_pop == [0]
    finally:
        eng_stale.close()

    # (4) Finding 6b: Pre-model `__init__` failure (`resolve_model_dir` raises before `self.model` is set) closes `PrefixDiskStore`!
    disk_pre = tmp_path / "zl7c_pre_model_fail"
    pre_stores: list[PrefixDiskStore] = []
    orig_pds_init = PrefixDiskStore.__init__

    def _spy_pre_pds(self_pds: PrefixDiskStore, *a: Any, **kw: Any) -> None:
        orig_pds_init(self_pds, *a, **kw)
        pre_stores.append(self_pds)

    monkeypatch.setattr(PrefixDiskStore, "__init__", _spy_pre_pds)
    monkeypatch.setattr(
        q3_engine_mod.Qwen3Paths,
        "resolve_model_dir",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("simulated missing model_dir")),
    )
    with pytest.raises(FileNotFoundError, match="simulated missing model_dir"):
        FastQwen3Engine(
            model_dir=tmp_path / "does_not_exist_model_dir",
            local_files_only=True,
            warmup=False,
            prefix_cache_mb=16,
            prefix_disk_dir=disk_pre,
            mlx_cache_limit_mb=64,
        )
    assert len(pre_stores) == 1
    assert pre_stores[0]._io_pool_state.closed is True
    assert len(pre_stores[0]._io_pool_state.idle) == 0
