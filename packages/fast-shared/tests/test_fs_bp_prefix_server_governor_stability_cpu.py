"""Pure-CPU unit and regression tests for Lane BP (`fs-b8pw` Part A, `fs-gxzj` Part A + `fs-mqw5`/`fs-dbvs` rolling seams, `fs-dbvs` Part A).

Zero GPU locks required (`FAST_SILICON_CPU_ONLY=1`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import gc
import mmap
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_shared.anthropic_api import dispatch_anthropic_messages
import fast_shared.prefix_disk as prefix_disk_mod
from fast_shared.prefix_disk import PrefixDiskStore, _IOStageSlot, _stream_read_section
from fast_shared.prefix_tree import ROOT_KEY, PrefixTree, chain_key
from fast_shared.rolling_server import (
    Qwen3RollingSlotBackend,
    Qwen4RollingSlotBackend,
    RollingOpenAIChatAdapter,
    _sparse_kv_runtime_overhead_bytes,
)
from fast_shared.runtime_lessons import (
    EngineMemoryLifecycle,
    HostMemorySnapshot,
    LiveMemoryGovernor,
    compute_memory_adaptation,
    resolve_two_cap_ceiling_bytes,
    set_active_mlx_cache_limit_mb,
)
from fast_shared.server import OpenAIChatAdapter, attach_prefix_disk_store
import fast_shared.sparse_kv as skv
from fast_shared.sparse_kv import SparseKvCapabilities

_GB = 1_000_000_000
_GIB = 1 << 30


@pytest.fixture(autouse=True)
def _cpu_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    skv.reset_sparse_kv_probe_cache()
    mx.random.seed(2026)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tokens(seed_mul: int, n: int, *, offset: int = 11) -> list[int]:
    return [((i * seed_mul + offset) % 50_000) + 3 for i in range(n)]


def _split_chunks(toks: Sequence[int], ct: int = 256) -> list[tuple[int, ...]]:
    return [tuple(int(t) for t in toks[i : i + ct]) for i in range(0, (len(toks) // ct) * ct, ct)]


def _chain_keys(chunks: Sequence[Sequence[int]]) -> list[str]:
    out: list[str] = []
    cur = ROOT_KEY
    for ch in chunks:
        cur = chain_key(cur, ch)
        out.append(cur)
    return out


def _pfxd_thread_ids() -> set[int]:
    return {
        t.ident
        for t in threading.enumerate()
        if t.ident is not None and (t.name.startswith("pfxd_io") or t.name.startswith("pfxd_crc"))
    }


def _avail_sparse_caps() -> SparseKvCapabilities:
    return SparseKvCapabilities(
        available=True,
        platform="darwin/arm64",
        supports_placement_sparse=True,
        same_as_default_device=True,
        page_size_bytes=skv.SPARSE_PAGE_SIZE_BYTES,
        mlx_version="0.31.1",
        reason="ok",
    )


def _mk_snap(
    *,
    host_bytes: int,
    phys_bytes: int,
    avail_bytes: int | None = None,
    healthy_bytes: int | None = None,
    pressure: str = "normal",
    swap_used_mib: float | None = None,
    swap_delta_mib: float | None = None,
) -> HostMemorySnapshot:
    avail = max(0, int(host_bytes - phys_bytes)) if avail_bytes is None else int(avail_bytes)
    healthy = avail if healthy_bytes is None else int(healthy_bytes)
    uma_frac = (float(phys_bytes) / float(host_bytes)) if host_bytes > 0 else 0.0
    headroom_frac = min(1.0, float(avail) / float(host_bytes)) if host_bytes > 0 else 1.0
    return HostMemorySnapshot(
        platform="darwin",
        page_size_bytes=16384,
        host_mem_bytes=int(host_bytes),
        available_bytes=avail,
        healthy_bytes=healthy,
        phys_footprint_bytes=int(phys_bytes),
        compressed_bytes=0,
        file_backed_bytes=4 << 30,
        inactive_bytes=1 << 30,
        file_cache_minimum_bytes=256 << 20,
        free_pages=1024,
        speculative_pages=0,
        external_pages=1024,
        purgeable_pages=0,
        internal_pages=1024,
        compressor_pages=0,
        compressed_pages=0,
        compression_credit_bytes=0,
        pressure_level=pressure,  # type: ignore[arg-type]
        pressure_code={"normal": 1, "warning": 2, "warn": 2, "critical": 4}.get(pressure, 0),
        uma_fraction=uma_frac,
        host_headroom_fraction=headroom_frac,
        source="synthetic",
        swap_used_mib=swap_used_mib,
        swap_delta_mib=swap_delta_mib,
    )


class _ToyQwen4Tokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 0
        self.endoftext_id = 1
        self.stop_token_ids = (0, 1)
        self.bos_token_id = 2

    def encode(self, text: str) -> list[int]:
        return [(ord(ch) % (self.vocab_size - 4)) + 4 for ch in text] or [4]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (int(t) % 26)) for t in ids)


def _build_toy_qwen4_model(*, vocab_size: int = 128, seed: int = 77) -> Any:
    from fast_qwen4 import Qwen4Config, Qwen4LanguageModel

    mx.random.seed(seed)
    cfg = Qwen4Config(
        hidden_size=64,
        vocab_size=vocab_size,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        eos_token_id=1,
        bos_token_id=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    model = Qwen4LanguageModel(cfg)
    model.apply(lambda w: w.astype(mx.bfloat16))
    mx.eval(model.parameters())
    warm_cache = model.make_rolling_cache(16, 1, gdn_state_mode="fp32", kv_mode="bf16")
    warm_out = model.forward_streams(
        mx.array([[2]], dtype=mx.int32),
        warm_cache,
        host_token_ids=np.array([[2]], dtype=np.int32),
        slot_ids=(0,),
    )
    mx.eval(warm_out)
    return model


# ===========================================================================
# 1. `P1 fs-b8pw` Part A: Orphan `.pfxs`, `[J2]` pre-pin leaks, nested KI
# ===========================================================================


def test_b8pw_natural_lru_pfxd_eviction_no_stale_pfxs_cross_mix_demote_and_j3_cpu(
    tmp_path: Path,
) -> None:
    """Natural LRU `.pfxd` eviction leaving stale `.pfxs` (State A) must never cross-mix into fresh State B."""
    ct = 256
    toks_a = _make_tokens(13, 4 * ct, offset=5)
    chunks_a = _split_chunks(toks_a, ct)
    keys_a = _chain_keys(chunks_a)
    k1, k4 = keys_a[0], keys_a[3]

    toks_other = _make_tokens(31, 4 * ct, offset=9)
    chunks_other = _split_chunks(toks_other, ct)
    keys_other = _chain_keys(chunks_other)
    ko1, ko4 = keys_other[0], keys_other[3]

    # Measure exact file size of one `.pfxd` and one `.pfxs` so budget holds 2 files (evicting older `.pfxd`).
    probe = PrefixDiskStore(tmp_path / "probe", disk_byte_budget=1 << 20, min_disk_tokens=1024, pin_session=True)
    kv_a = [np.full((256,), 10.0 + d, dtype=np.float32) for d in range(1, 5)]
    snap_a = np.full((128,), 111.0, dtype=np.float32)
    assert probe.put(
        chain_key=k4,
        parent_chain_key="root",
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=ct,
        tokens=chunks_a,
        chunks=kv_a,
        snapshot=None,
        payload_bytes=sum(c.nbytes for c in kv_a),
        pin_session=True,
    )
    seg_bytes = probe.peek(k4).file_bytes
    assert probe.put_snapshot(
        chain_key=k4,
        first_chunk_key=k1,
        depth=4,
        chunk_tokens=ct,
        tokens=chunks_a[-1],
        snapshot=snap_a,
        payload_bytes=snap_a.nbytes,
        total_tokens=4 * ct,
        pin_session=True,
    )
    snap_bytes = probe.peek_snapshot(k4).file_bytes
    probe.close()

    # (a) Natural LRU evicts older k4.pfxd (clk=1) while newer k4.pfxs (clk=2) survives;
    # fresh State B `insert` + `demote_snapshot_to_disk(k4, snap_B)` must serve fresh snap_B (0.0 diff).
    ds_a = PrefixDiskStore(
        tmp_path / "case_a",
        disk_byte_budget=seg_bytes + snap_bytes,
        min_disk_tokens=1024,
        pin_session=True,
    )
    pt_a = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1, disk_store=ds_a)
    parent: str | None = None
    for d in range(1, 5):
        parent = pt_a.insert(parent=parent, tokens=chunks_a[d - 1], depth=d, chunk=kv_a[d - 1])
        assert parent is not None
    assert pt_a.flush_to_disk() == 1  # k4.pfxd (clk=1)
    assert pt_a.demote_snapshot_to_disk(k4, snapshot=snap_a, session_tokens=4 * ct, pin_session=True) is True  # k4.pfxs (clk=2)
    pt_a.clear()
    # Evict older k4.pfxd via natural LRU by writing `ko4.pfxd`, leaving newer k4.pfxs orphaned!
    assert ds_a.put(
        chain_key=ko4,
        parent_chain_key="root",
        first_chunk_key=ko1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=ct,
        tokens=chunks_other,
        chunks=kv_a,
        snapshot=None,
        payload_bytes=sum(c.nbytes for c in kv_a),
        pin_session=True,
    )
    assert ds_a.peek(k4) is None and ds_a.peek_snapshot(k4) is not None and not ds_a.is_chain_intact(k4)

    # Re-insert State B from scratch -> insert(k4) MUST prune orphaned stale k4.pfxs!
    kv_b = [np.full((256,), 20.0 + d, dtype=np.float32) for d in range(1, 5)]
    snap_b = np.full((128,), 999.0, dtype=np.float32)
    parent = None
    for d in range(1, 5):
        parent = pt_a.insert(parent=parent, tokens=chunks_a[d - 1], depth=d, chunk=kv_b[d - 1])
        assert parent is not None
    assert ds_a.peek_snapshot(k4) is None
    assert pt_a.demote_snapshot_to_disk(k4, snapshot=snap_b, session_tokens=4 * ct, pin_session=True) is True
    m_a = pt_a.match(toks_a, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m_a.reused_tokens == 4 * ct
    assert float(np.max(np.abs(m_a.snapshot - snap_b))) == 0.0
    ds_a.close()

    # (b) [J3] After natural LRU orphan of k4.pfxs, fresh State B `insert` + `flush_to_disk()` + `attach_snapshot(big_snap_B)`
    # must NOT drop snap_B or cross-mix kv_B with stale snap_A!
    ds_b = PrefixDiskStore(
        tmp_path / "case_b",
        disk_byte_budget=seg_bytes + snap_bytes,
        min_disk_tokens=1024,
        pin_session=True,
    )
    # Tight RAM budget (4096 B holds kv_b[0..3]=4096 B, forcing attach_snapshot(snap_b) to spill to disk via [J3]!).
    pt_b = PrefixTree(chunk_tokens=ct, byte_budget=4096, admission_min_hits=1, disk_store=ds_b)
    parent = None
    for d in range(1, 5):
        parent = pt_b.insert(parent=parent, tokens=chunks_a[d - 1], depth=d, chunk=kv_a[d - 1])
        assert parent is not None
    assert pt_b.flush_to_disk() == 1
    assert pt_b.demote_snapshot_to_disk(k4, snapshot=snap_a, session_tokens=4 * ct, pin_session=True) is True
    pt_b.clear()
    assert ds_b.put(
        chain_key=ko4,
        parent_chain_key="root",
        first_chunk_key=ko1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=ct,
        tokens=chunks_other,
        chunks=kv_a,
        snapshot=None,
        payload_bytes=sum(c.nbytes for c in kv_a),
        pin_session=True,
    )
    assert ds_b.peek(k4) is None and ds_b.peek_snapshot(k4) is not None

    parent = None
    for d in range(1, 5):
        parent = pt_b.insert(parent=parent, tokens=chunks_a[d - 1], depth=d, chunk=kv_b[d - 1])
        assert parent is not None
    assert ds_b.peek_snapshot(k4) is None
    assert pt_b.flush_to_disk() == 1
    assert pt_b.attach_snapshot(k4, snap_b) is True
    m_b = pt_b.match(toks_a, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m_b.reused_tokens == 4 * ct
    for idx in range(4):
        assert float(np.max(np.abs(m_b.chunks[idx] - kv_b[idx]))) == 0.0
    assert float(np.max(np.abs(m_b.snapshot - snap_b))) == 0.0
    ds_b.close()

    # (c) `_prune_orphaned_ram_descendants_unlocked(root_key)` also cleans up orphaned `root_key.pfxs`.
    ds_c = PrefixDiskStore(tmp_path / "case_c", disk_byte_budget=1 << 20, min_disk_tokens=1024, pin_session=True)
    pt_c = PrefixTree(chunk_tokens=ct, byte_budget=4096, admission_min_hits=1, disk_store=ds_c)
    toks_5 = _make_tokens(41, 5 * ct, offset=7)
    chunks_5 = _split_chunks(toks_5, ct)
    keys_5 = _chain_keys(chunks_5)
    c1, c4, c5 = keys_5[0], keys_5[3], keys_5[4]
    parent = None
    for d in range(1, 5):
        parent = pt_c.insert(parent=parent, tokens=chunks_5[d - 1], depth=d, chunk=kv_a[d - 1])
        assert parent is not None
    assert pt_c.demote_snapshot_to_disk(c4, snapshot=snap_a, session_tokens=4 * ct, pin_session=True) is True
    # Inserting c5 spills & evicts c1..c4 to disk while leaving c5 in RAM (`c4` in `_detached_child_counts`).
    assert pt_c.insert(parent=c4, tokens=chunks_5[4], depth=5, chunk=kv_a[0]) == c5
    assert c4 not in pt_c._nodes and c5 in pt_c._nodes and ds_c.peek_snapshot(c4) is not None
    # Remove ONLY `.pfxd` so `c4.pfxs` is stranded alongside orphaned RAM child `c5`.
    with ds_c._lock:
        ds_c._remove_entry_unlocked(c4, unlink_file=True, count_eviction=False)
    assert ds_c.peek(c4) is None and ds_c.peek_snapshot(c4) is not None
    with pt_c._lock:
        pruned = pt_c._prune_orphaned_ram_descendants_unlocked(c4)
    assert pruned == 1
    assert c5 not in pt_c._nodes
    assert ds_c.peek_snapshot(c4) is None
    ds_c.close()


def test_b8pw_startup_orphan_pfxs_pruned_on_restart_zero_poison_cpu(tmp_path: Path) -> None:
    """Startup with orphaned `.pfxs` without `.pfxd` prunes wasted bytes and prevents post-restart poison."""
    ct = 256
    toks = _make_tokens(53, 4 * ct, offset=3)
    chunks = _split_chunks(toks, ct)
    keys = _chain_keys(chunks)
    k1, k4 = keys[0], keys[3]
    snap_a = np.full((128,), 111.0, dtype=np.float32)
    snap_b = np.full((128,), 444.0, dtype=np.float32)
    kv_b = [np.full((256,), 30.0 + d, dtype=np.float32) for d in range(1, 5)]

    # Seed an orphaned `.pfxs` file without `.pfxd` on disk (simulating pre-restart LRU `.pfxd` eviction).
    dir1 = tmp_path / "restart_tree"
    ds1 = PrefixDiskStore(dir1, disk_byte_budget=1 << 20, min_disk_tokens=1024, pin_session=True)
    assert ds1.put_snapshot(
        chain_key=k4,
        first_chunk_key=k1,
        depth=4,
        chunk_tokens=ct,
        tokens=chunks[-1],
        snapshot=snap_a,
        payload_bytes=snap_a.nbytes,
        total_tokens=4 * ct,
        pin_session=True,
    )
    pfxs_path = dir1 / f"{k4}.pfxs"
    assert pfxs_path.exists()
    ds1.close()

    # 1. `PrefixDiskStore(..., prune_orphan_snapshots=True)` prunes orphaned `.pfxs` during `_scan_existing()`.
    dir_opt = tmp_path / "restart_opt"
    dir_opt.mkdir()
    (dir_opt / f"{k4}.pfxs").write_bytes(pfxs_path.read_bytes())
    ds_opt = PrefixDiskStore(
        dir_opt,
        disk_byte_budget=1 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        prune_orphan_snapshots=True,
    )
    assert ds_opt.snapshot_entry_count == 0
    assert ds_opt.disk_bytes_held == 0
    assert not (dir_opt / f"{k4}.pfxs").exists()
    ds_opt.close()

    # 2. Restarting `PrefixTree(..., disk_store=ds2)` prunes orphaned `.pfxs` immediately (0 wasted bytes, 0 poison).
    ds2 = PrefixDiskStore(dir1, disk_byte_budget=1 << 20, min_disk_tokens=1024, pin_session=True)
    pt2 = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1, disk_store=ds2)
    assert ds2.snapshot_entry_count == 0
    assert ds2.disk_bytes_held == 0
    assert not pfxs_path.exists()

    # Post-restart fresh State B `demote_snapshot_to_disk` writes fresh snap_B (0.0 diff).
    parent: str | None = None
    for d in range(1, 5):
        parent = pt2.insert(parent=parent, tokens=chunks[d - 1], depth=d, chunk=kv_b[d - 1])
        assert parent is not None
    assert pt2.demote_snapshot_to_disk(k4, snapshot=snap_b, session_tokens=4 * ct, pin_session=True) is True
    m = pt2.match(toks, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
    assert m.reused_tokens == 4 * ct
    assert float(np.max(np.abs(m.snapshot - snap_b))) == 0.0
    ds2.close()

    # 3. `attach_prefix_disk_store` also prunes orphaned `.pfxs` on startup while preserving intact `.pfxd+.pfxs`.
    dir3 = tmp_path / "restart_attach"
    ds3_seed = PrefixDiskStore(dir3, disk_byte_budget=1 << 20, min_disk_tokens=1024, pin_session=True)
    assert ds3_seed.put_snapshot(
        chain_key=k4,
        first_chunk_key=k1,
        depth=4,
        chunk_tokens=ct,
        tokens=chunks[-1],
        snapshot=snap_a,
        payload_bytes=snap_a.nbytes,
        total_tokens=4 * ct,
        pin_session=True,
    )
    ds3_seed.close()
    pt3 = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1)
    eng3 = SimpleNamespace(prefix_tree=pt3)
    attached = attach_prefix_disk_store(eng3, dir3, prefix_disk_budget_mb=16)
    assert len(attached) == 1
    assert attached[0].snapshot_entry_count == 0
    assert attached[0].disk_bytes_held == 0
    attached[0].close()


def test_b8pw_j2_pin_tokens_below_chunk_and_pin_key_missing_key_unpin_disk_cpu(
    tmp_path: Path,
) -> None:
    """[J2] Rejected `pin_tokens(below_chunk_tokens)` and `pin_key(missing_key)` unpin pre-pinned disk sessions."""
    ct = 256
    ds = PrefixDiskStore(tmp_path / "j2_unpin", disk_byte_budget=2 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, max_pinned_ratio=0.50, disk_store=ds)

    toks_1 = _make_tokens(17, 2 * ct, offset=2)
    fkey_1 = chain_key(ROOT_KEY, toks_1[:ct])
    assert pt.pin_session(toks_1, pinned=True) is True
    assert ds.is_pinned(fkey_1) is True

    out_below = pt.pin_tokens(toks_1, breakpoint_tokens=ct - 1, cache_control={"type": "ephemeral"})
    assert out_below.admitted is False
    assert out_below.reason == "below_chunk_tokens"
    assert ds.is_pinned(fkey_1) is False
    assert len(ds._pinned_sessions) == 0

    toks_2 = _make_tokens(23, ct, offset=5)
    fkey_2 = chain_key(ROOT_KEY, toks_2[:ct])
    assert pt.pin_session(fkey_2, pinned=True) is True
    assert ds.is_pinned(fkey_2) is True

    out_missing = pt.pin_key(fkey_2, cache_control={"type": "ephemeral"})
    assert out_missing.admitted is False
    assert out_missing.reason == "missing_key"
    assert ds.is_pinned(fkey_2) is False
    assert len(ds._pinned_sessions) == 0

    # Active RAM pin sharing `fkey_3` must NOT be unpinned when a sibling call is rejected!
    toks_3 = _make_tokens(29, 2 * ct, offset=7)
    fkey_3 = pt.insert(parent=None, depth=1, tokens=toks_3[:ct], chunk=np.ones((64,), dtype=np.float32))
    assert fkey_3 is not None
    assert pt.pin_key(fkey_3, cache_control={"type": "ephemeral"}).admitted is True
    assert ds.is_pinned(fkey_3) is True
    out_keep = pt.pin_tokens(toks_3, breakpoint_tokens=ct // 2, cache_control={"type": "ephemeral"})
    assert out_keep.admitted is False and out_keep.reason == "below_chunk_tokens"
    assert ds.is_pinned(fkey_3) is True
    ds.close()


def test_b8pw_nested_ki_in_shutdown_pipeline_resources_zero_thread_and_mmap_leak_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nested `KeyboardInterrupt` inside `crc_pool.shutdown(wait=True)` marks pool `_shutdown=True`, leaks 0 threads & mmaps."""
    gc.collect()
    base_threads = _pfxd_thread_ids()
    stage_sz = 32 * 1024
    store = PrefixDiskStore(
        tmp_path / "nested_ki",
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
        bf16_codec="none",
        snapshot_codec="none",
    )
    ct = 256
    toks = _split_chunks(_make_tokens(61, 4 * ct, offset=13), ct)
    keys = _chain_keys(toks)
    k1, k4 = keys[0], keys[-1]
    chunks = [np.full((4096,), float(i + 1), dtype=np.float32) for i in range(4)]
    snap = np.full((12288,), 3.5, dtype=np.float32)
    assert store.put(
        chain_key=k4,
        parent_chain_key="root",
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=ct,
        tokens=toks,
        chunks=chunks,
        snapshot=snap,
        payload_bytes=sum(c.nbytes for c in chunks) + snap.nbytes,
        pin_session=True,
    )

    path = store._entry_path(k4)
    fd = os.open(str(path), os.O_RDONLY)
    g_slot = _IOStageSlot(stage_sz)
    stage2, io_pool, crc_pool = g_slot.ensure_pipeline()
    stage = g_slot.stage
    assert stage is not None and stage2 is not None

    pipe_r, pipe_w = os.pipe()
    os.set_blocking(pipe_w, False)
    try:
        while True:
            os.write(pipe_w, b"x" * 4096)
    except BlockingIOError:
        pass
    os.set_blocking(pipe_w, True)
    pipe_r_closed = [False]

    def _close_pipe_r() -> None:
        if not pipe_r_closed[0]:
            pipe_r_closed[0] = True
            os.close(pipe_r)

    crc_entered = threading.Event()
    orig_crc_submit = crc_pool.submit
    orig_crc_shutdown = crc_pool.shutdown
    injected_shutdown_ki = [False]
    injected_df_ki = [False]

    def _blocking_crc_submit(fn: Any, *args: Any, **kwargs: Any) -> Any:
        def _wrapped(*w_args: Any, **w_kwargs: Any) -> Any:
            # Block inside C `os.write(pipe_w, dmv)` holding a real `Py_buffer` export on `dmv`
            # so `_try_release_mv(dmv)` hits `BufferError` and enters `pipeline_slot` teardown!
            crc_entered.set()
            try:
                os.write(pipe_w, w_args[0])
            except OSError:
                pass
            return fn(*w_args, **w_kwargs)

        fut = orig_crc_submit(_wrapped, *args, **kwargs)
        orig_res = fut.result

        def _ki_result(*r_args: Any, **r_kwargs: Any) -> Any:
            if not injected_df_ki[0]:
                injected_df_ki[0] = True
                raise KeyboardInterrupt("outer-df-ki")
            return orig_res(*r_args, **r_kwargs)

        fut.result = _ki_result  # type: ignore[method-assign]
        return fut

    def _nested_ki_shutdown(wait: bool = True, *, cancel_futures: bool = False) -> None:
        if wait and not injected_shutdown_ki[0]:
            injected_shutdown_ki[0] = True
            raise KeyboardInterrupt("nested-crc-shutdown-ki")
        orig_crc_shutdown(wait=wait, cancel_futures=cancel_futures)

    def _boom_after_crc(*_args: Any, **_kwargs: Any) -> Any:
        # Window 0 already submitted `cfut_0` to `crc_pool` before `_decode_window_blobs` runs;
        # wait until worker enters C `os.write(pipe_w, dmv_0)` and then trigger teardown immediately
        # so `pending_crc` has strictly 1 in-flight future (never deadlocking on a queued 2nd future).
        assert crc_entered.wait(timeout=2.0)
        threading.Event().wait(0.05)
        raise ValueError("trigger-teardown")

    try:
        meta, hdr, (chunks_off, chunks_len, _so, _sl, chunks_crc, _sc) = store._read_header_from_fd(
            fd, path, stage=stage
        )
        assert meta.chain_key == k4
        with monkeypatch.context() as mp:
            mp.setattr(crc_pool, "submit", _blocking_crc_submit)
            mp.setattr(crc_pool, "shutdown", _nested_ki_shutdown)
            mp.setattr(prefix_disk_mod, "_decode_window_blobs", _boom_after_crc)
            with pytest.raises(KeyboardInterrupt):
                _stream_read_section(
                    fd,
                    chunks_off,
                    chunks_len,
                    chunks_crc,
                    hdr["chunks_schema"],
                    stage,
                    stage_sz,
                    [],
                    {},
                    pipeline_slot=g_slot,
                )
        # Fallback shutdown(wait=False, cancel_futures=True) ran AND g_slot retained crc_pool for retry!
        assert injected_shutdown_ki[0] is True
        assert getattr(crc_pool, "_shutdown", False) is True
        assert g_slot.crc_pool is crc_pool
    finally:
        _close_pipe_r()
        g_slot.close()
        os.close(pipe_w)
        os.close(fd)
        store.close()

    assert stage.closed is True
    assert stage2.closed is True
    assert g_slot.stage is None and g_slot.stage2 is None
    assert g_slot.io_pool is None and g_slot.crc_pool is None
    gc.collect()
    assert _pfxd_thread_ids() == base_threads


# ===========================================================================
# 2. `P1 fs-gxzj` Part A + `fs-mqw5` / `fs-dbvs` `rolling_server.py` Seams
# ===========================================================================


def test_gxzj_anthropic_tools_rolling_stream_and_qwen3_nonstream_no_crash_or_drop_cpu() -> None:
    """Anthropic `/v1/messages` `stream=True` + `tools` succeeds 200 on rolling adapters, and Qwen3 `stream=False` injects tools."""
    tools_payload = [
        {
            "name": "lookup_weather",
            "description": "Look up weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }
    ]

    # (a) RollingOpenAIChatAdapter (stream=True + tools): must inject tools into system prompt instead of crashing!
    seen_roll_msgs: list[list[dict[str, Any]]] = []
    seen_roll_kw: list[dict[str, Any]] = []

    class _MockRollingBackend:
        max_slots = 2

        def prepare_request(
            self,
            messages: Any,
            *,
            max_tokens: int,
            temperature: float,
            top_p: float,
            seed: int,
            kwargs: Mapping[str, Any],
        ) -> Any:
            if kwargs.get("tools") is not None:
                raise ValueError("Qwen4RollingSlotBackend does not support tools")
            seen_roll_msgs.append([dict(m) for m in messages])
            seen_roll_kw.append(dict(kwargs))
            from fast_shared.rolling_server import PreparedStreamRequest

            return PreparedStreamRequest(
                prompt_ids=[1, 2, 3, 4],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                prompt_tokens=4,
            )

        def prefill_slots(self, slot_requests: Sequence[tuple[int, Any]]) -> dict[int, Any]:
            from fast_shared.rolling_server import SlotStepOutput

            return {
                sid: SlotStepOutput(
                    delta_text="Sunny",
                    token_ids=(5,),
                    done=True,
                    finish_reason="stop",
                    prompt_tokens=req.prompt_tokens,
                    completion_tokens=1,
                )
                for sid, req in slot_requests
            }

        def decode_step(self, slot_ids: Sequence[int]) -> dict[int, Any]:
            return {}

        def release_slot(self, slot_id: int) -> None:
            return None

    class _DummyEngineWithStreamTools:
        # Underlying engine declares `tools` on `generate_chat_stream`, which previously fooled
        # `anthropic_api.py:2344` before switching `target_fn` to `RollingOpenAIChatAdapter.generate_chat_stream`!
        model_name = "mock-qwen4-rolling"

        def generate_chat_stream(self, messages: Any, *, tools: Any = None, **kwargs: Any) -> Iterator[dict[str, Any]]:
            yield {"delta": {"content": "unused"}, "finish_reason": "stop"}

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
            raise AssertionError("streaming should use rolling dispatcher")

    roll_adapter = RollingOpenAIChatAdapter(
        _DummyEngineWithStreamTools(),
        backend=_MockRollingBackend(),
        model_name="mock-qwen4-rolling",
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
    )
    try:
        res_roll = dispatch_anthropic_messages(
            roll_adapter,
            {
                "model": "mock-qwen4-rolling",
                "max_tokens": 16,
                "stream": True,
                "tools": tools_payload,
                "messages": [{"role": "user", "content": "Weather in NYC?"}],
            },
        )
        assert res_roll.status == 200 and res_roll.is_sse and res_roll.sse_events is not None
        events = list(res_roll.sse_events)
        assert events[0][0] == "message_start" and events[-1][0] == "message_stop"
        assert len(seen_roll_msgs) == 1
        assert seen_roll_msgs[0][0]["role"] == "system"
        assert "<tools>" in seen_roll_msgs[0][0]["content"]
        assert "lookup_weather" in seen_roll_msgs[0][0]["content"]
        assert "tools" not in seen_roll_kw[0]
    finally:
        roll_adapter.close()

    # (b) Non-streaming FastQwen3Engine shape (`**_ignored_kwargs`, NO explicit `tools` param):
    # must inject tools into system prompt rather than silently dropping them into `_ignored_kwargs`!
    q3_calls: list[tuple[list[Any], dict[str, Any]]] = []

    class _MockQwen3NonStreamEngine:
        model_name = "fast-qwen3-mock"

        def generate_batch(
            self,
            prompts: list[Any],
            *,
            max_tokens: int = 32,
            temperature: float = 0.0,
            use_chat_template: bool = True,
            **_ignored_kwargs: Any,
        ) -> Any:
            q3_calls.append((list(prompts), dict(_ignored_kwargs)))
            item = SimpleNamespace(
                text="Checked weather.",
                reasoning=None,
                tool_calls=None,
                finish_reason="stop",
                prompt_tokens=20,
                completion_tokens=3,
                cached_tokens=0,
                cache_creation_input_tokens=0,
                prefill_tok_s=1000.0,
                ttft_ms=2.0,
            )
            return SimpleNamespace(items=[item], stats={"prefill_tok_s": 1000.0})

    q3_adapter = OpenAIChatAdapter(_MockQwen3NonStreamEngine(), model_name="fast-qwen3-mock")
    res_q3 = dispatch_anthropic_messages(
        q3_adapter,
        {
            "model": "fast-qwen3-mock",
            "max_tokens": 16,
            "stream": False,
            "tools": tools_payload,
            "messages": [{"role": "user", "content": "Weather?"}],
        },
    )
    assert res_q3.status == 200
    assert len(q3_calls) == 1
    seen_q3_msgs = q3_calls[0][0][0]
    seen_q3_ignored = q3_calls[0][1]
    assert "tools" not in seen_q3_ignored
    assert seen_q3_msgs[0]["role"] == "system" and "<tools>" in seen_q3_msgs[0]["content"]
    assert "lookup_weather" in seen_q3_msgs[0]["content"]

    # (c) Engine with EXPLICIT `tools` kwarg still receives native `tools` without prompt injection.
    native_calls: list[tuple[list[Any], Any]] = []

    class _MockNativeToolsEngine:
        model_name = "native-tools-mock"

        def generate_batch(
            self,
            prompts: list[Any],
            *,
            max_tokens: int = 32,
            tools: Any = None,
            use_chat_template: bool = True,
            **_rest: Any,
        ) -> Any:
            native_calls.append((list(prompts), tools))
            item = SimpleNamespace(
                text="Native OK",
                reasoning=None,
                tool_calls=None,
                finish_reason="stop",
                prompt_tokens=10,
                completion_tokens=2,
                cached_tokens=0,
                cache_creation_input_tokens=0,
                prefill_tok_s=1000.0,
                ttft_ms=1.0,
            )
            return SimpleNamespace(items=[item], stats={})

    res_nat = dispatch_anthropic_messages(
        _MockNativeToolsEngine(),
        {
            "model": "native-tools-mock",
            "max_tokens": 16,
            "stream": False,
            "tools": tools_payload,
            "messages": [{"role": "user", "content": "Weather?"}],
        },
    )
    assert res_nat.status == 200
    assert native_calls[0][1] is not None and len(native_calls[0][1]) == 1
    assert native_calls[0][0][0][0]["role"] == "user"


def test_gxzj_mqw5_qwen4_wired_limit_two_cap_auto_pool_oom_and_8gb_overhead_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qwen4RollingSlotBackend honors Two-Cap wired limits, falls back on pool OOM in 'auto', and uses 384 MiB on <=10 GiB."""
    from fast_qwen4 import FastQwen4Engine

    avail = _avail_sparse_caps()
    monkeypatch.setattr("fast_shared.rolling_server.probe_sparse_kv_capabilities", lambda: avail)
    monkeypatch.setattr(skv, "probe_sparse_kv_capabilities", lambda: avail)

    assert _sparse_kv_runtime_overhead_bytes(8 << 30) == (384 << 20)
    assert _sparse_kv_runtime_overhead_bytes(10 << 30) == (384 << 20)
    assert _sparse_kv_runtime_overhead_bytes(16 << 30) == (640 << 20)
    assert _sparse_kv_runtime_overhead_bytes(24 << 30) == (1 << 30)
    assert _sparse_kv_runtime_overhead_bytes(None) == skv.sparse_kv_runtime_overhead_bytes(None)

    tok = _ToyQwen4Tokenizer(vocab_size=128)
    model = _build_toy_qwen4_model(vocab_size=128, seed=91)

    with FastQwen4Engine(
        model=model,
        tokenizer=tok,
        prefill_chunk_size=128,
        gdn_state_mode="fp32",
        kv_mode="q4_quarot",
        prefix_cache_mb=0,
    ) as eng:
        # 1. `fs-gxzj` Part A.2: 24 GiB + 12 GiB `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES` + 11.5 GiB weights (12.5 > 12.0 GiB).
        eng._resident_weight_gib = 11.5
        monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(12 << 30))
        be_wired_auto = Qwen4RollingSlotBackend(
            eng,
            max_slots=1,
            doc_cap_full=512,
            gdn_state_mode="fp32",
            kv_mode="q4_quarot",
            host_ram_gib=24.0,
            use_placement_sparse="auto",
            use_prefix_tree=False,
        )
        try:
            cache_w = be_wired_auto._ensure_cache(512)
            assert cache_w is not None and be_wired_auto._active_sparse_pool is None
            assert be_wired_auto.stats()["sparse_kv"]["active"] is False
            assert be_wired_auto.stats()["sparse_kv"]["reason"] == "insufficient_uma_headroom"
        finally:
            be_wired_auto.reset_cache()

        be_wired_true = Qwen4RollingSlotBackend(
            eng,
            max_slots=1,
            doc_cap_full=512,
            gdn_state_mode="fp32",
            kv_mode="q4_quarot",
            host_ram_gib=24.0,
            use_placement_sparse=True,
            use_prefix_tree=False,
        )
        try:
            with pytest.raises(MemoryError, match="Two-Cap"):
                be_wired_true._ensure_cache(512)
        finally:
            be_wired_true.reset_cache()

        # Also honor engine._limits.lifecycle.effective_wired_limit_bytes when env is unset!
        monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
        orig_limits = eng._limits
        eng._limits = SimpleNamespace(lifecycle=SimpleNamespace(effective_wired_limit_bytes=12 << 30))
        try:
            be_lim = Qwen4RollingSlotBackend(
                eng,
                max_slots=1,
                doc_cap_full=512,
                gdn_state_mode="fp32",
                kv_mode="q4_quarot",
                host_ram_gib=24.0,
                use_placement_sparse="auto",
                use_prefix_tree=False,
            )
            try:
                be_lim._ensure_cache(512)
                assert be_lim._active_sparse_pool is None
                assert be_lim.stats()["sparse_kv"]["reason"] == "insufficient_uma_headroom"
            finally:
                be_lim.reset_cache()
        finally:
            eng._limits = orig_limits

        # 2. `fs-gxzj` Part A.2: Simulated MTLHeap `SparseKvPagePool` OOM falls back to dense in `'auto'`, raises in `True`.
        eng._resident_weight_gib = 4.0

        def _oom_pool(*_a: Any, **_kw: Any) -> Any:
            raise MemoryError("simulated MTLHeap allocation OOM")

        with monkeypatch.context() as mp:
            mp.setattr("fast_shared.rolling_server.SparseKvPagePool", _oom_pool)
            be_oom_auto = Qwen4RollingSlotBackend(
                eng,
                max_slots=1,
                doc_cap_full=512,
                gdn_state_mode="fp32",
                kv_mode="q4_quarot",
                host_ram_gib=24.0,
                use_placement_sparse="auto",
                use_prefix_tree=False,
            )
            try:
                cache_oom = be_oom_auto._ensure_cache(512)
                assert cache_oom is not None and be_oom_auto._active_sparse_pool is None
                assert be_oom_auto.stats()["sparse_kv"]["active"] is False
                assert be_oom_auto.stats()["sparse_kv"]["reason"] == "insufficient_uma_headroom"
            finally:
                be_oom_auto.reset_cache()

            be_oom_true = Qwen4RollingSlotBackend(
                eng,
                max_slots=1,
                doc_cap_full=512,
                gdn_state_mode="fp32",
                kv_mode="q4_quarot",
                host_ram_gib=24.0,
                use_placement_sparse=True,
                use_prefix_tree=False,
            )
            try:
                with pytest.raises(MemoryError, match="simulated MTLHeap"):
                    be_oom_true._ensure_cache(512)
            finally:
                be_oom_true.reset_cache()

        # 3. `fs-mqw5`: 8 GiB oMX packs (5.656 GB modeb, 5.660 GB modea_48h, 5.300 GB modea_48h+MTP)
        # enable placement-sparse KV in BOTH `'auto'` and `True` with `384 MiB` runtime overhead!
        import contextlib
        import fast_qwen4.qsa as q4_qsa_mod

        created_budgets: list[int] = []

        class _CpuSpySparsePool:
            def __init__(self, *, budget_bytes: int, **_kw: Any) -> None:
                self.budget_bytes = int(budget_bytes)
                self.closed = False
                created_budgets.append(self.budget_bytes)

            def stats(self) -> dict[str, Any]:
                return {"budget_bytes": self.budget_bytes, "active_pages": 0}

            def close(self) -> None:
                self.closed = True

        with monkeypatch.context() as mp:
            mp.setattr("fast_shared.rolling_server.SparseKvPagePool", _CpuSpySparsePool)
            mp.setattr(q4_qsa_mod, "scoped_qsa_sparse_pool", lambda _p: contextlib.nullcontext())
            fake_sparse_cache = SimpleNamespace(
                _sparse=SimpleNamespace(physical_mapped_bytes=lambda: 0, virtual_reserved_bytes=589824)
            )
            mp.setattr(q4_qsa_mod, "iter_qwen4_sparse_caches", lambda _c: (fake_sparse_cache,))
            for pack_gb in (5.656, 5.660, 5.300):
                eng._resident_weight_gib = pack_gb * _GB / float(_GIB)
                for mode in ("auto", True):
                    be_8g = Qwen4RollingSlotBackend(
                        eng,
                        max_slots=1,
                        doc_cap_full=512,
                        gdn_state_mode="fp32",
                        kv_mode="q4_quarot",
                        host_ram_gib=8.0,
                        use_placement_sparse=mode,
                        use_prefix_tree=False,
                    )
                    try:
                        cache_8g = be_8g._ensure_cache(512)
                        assert cache_8g is not None
                        assert be_8g._active_sparse_pool is not None
                        assert be_8g.stats()["sparse_kv"]["active"] is True
                    finally:
                        be_8g.reset_cache()
        assert len(created_budgets) == 6 and all(b > 0 for b in created_budgets)


def test_dbvs_qwen3_rolling_slot_backend_forwards_wired_limit_bytes_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Qwen3RollingSlotBackend._ensure_cache` forwards resolved `wired_limit_bytes` to `RollingHybridCache` & model hooks."""
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    seen_hook_wired: list[int | None] = []

    class _HookModelWithWired:
        def make_rolling_hybrid_cache(
            self,
            *,
            b_slots: int,
            cap: int,
            state_mode: str,
            use_placement_sparse: Any = False,
            sparse_kv_budget_bytes: int | None = None,
            wired_limit_bytes: int | None = None,
        ) -> Any:
            seen_hook_wired.append(wired_limit_bytes)
            return SimpleNamespace(cap=cap, close=lambda: None)

    eng_lc = SimpleNamespace(
        model=_HookModelWithWired(),
        tokenizer=None,
        _memory_lifecycle=SimpleNamespace(effective_wired_limit_bytes=11 << 30),
    )
    be_lc = Qwen3RollingSlotBackend(eng_lc, max_slots=2, doc_cap_full=512, use_placement_sparse="auto")
    be_lc._ensure_cache(512)
    assert seen_hook_wired == [11 << 30]

    # Env cap tighter than lifecycle wins (`min(11 GiB, 9 GiB) == 9 GiB`).
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(9 << 30))
    be_env = Qwen3RollingSlotBackend(eng_lc, max_slots=2, doc_cap_full=512, use_placement_sparse="auto")
    be_env._ensure_cache(512)
    assert seen_hook_wired[-1] == (9 << 30)

    # Fallback `RollingHybridCache(...)` constructor path also receives `wired_limit_bytes`.
    seen_rhc_wired: list[int | None] = []

    class _SpyRollingHybridCache:
        def __init__(self, _model: Any, *, cap: int, wired_limit_bytes: int | None = None, **_kw: Any) -> None:
            self.cap = cap
            seen_rhc_wired.append(wired_limit_bytes)

        def close(self) -> None:
            return None

    import fast_qwen3.rolling as q3_roll_mod

    monkeypatch.setattr(q3_roll_mod, "RollingHybridCache", _SpyRollingHybridCache)
    eng_no_hook = SimpleNamespace(model=SimpleNamespace(), tokenizer=None)
    be_rhc = Qwen3RollingSlotBackend(eng_no_hook, max_slots=2, doc_cap_full=512, use_placement_sparse="auto")
    be_rhc._ensure_cache(512)
    assert seen_rhc_wired == [9 << 30]

    # Legacy mock hook WITHOUT `wired_limit_bytes` param still works cleanly even with `use_placement_sparse=True`.
    legacy_calls: list[int] = []

    class _LegacyHookModel:
        def make_rolling_hybrid_cache(
            self,
            *,
            b_slots: int,
            cap: int,
            state_mode: str,
            use_placement_sparse: Any = False,
            sparse_kv_budget_bytes: int | None = None,
        ) -> Any:
            legacy_calls.append(cap)
            return SimpleNamespace(cap=cap, close=lambda: None)

    be_legacy = Qwen3RollingSlotBackend(
        SimpleNamespace(model=_LegacyHookModel(), tokenizer=None),
        max_slots=2,
        doc_cap_full=512,
        use_placement_sparse=True,
    )
    be_legacy._ensure_cache(512)
    assert legacy_calls == [512]


def test_gxzj_qwen4_cold_wave_in_flight_publish_preserves_peer_session_and_pin_cpu() -> None:
    """Concurrent cold wave in `Qwen4RollingSlotBackend` tags & pins co-waiting Session B so releasing Session A preserves `k0`."""
    from fast_qwen4 import FastQwen4Engine

    ct = 256
    tok = _ToyQwen4Tokenizer(vocab_size=128)
    model = _build_toy_qwen4_model(vocab_size=128, seed=103)
    with FastQwen4Engine(
        model=model,
        tokenizer=tok,
        prefill_chunk_size=128,
        gdn_state_mode="fp32",
        kv_mode="bf16",
        prefix_cache_mb=32,
    ) as eng:
        ptree = PrefixTree(chunk_tokens=ct, byte_budget=32 << 20, admission_min_hits=2, max_pinned_ratio=0.50)
        eng.prefix_tree = ptree
        be = Qwen4RollingSlotBackend(
            eng,
            max_slots=2,
            doc_cap_full=512,
            gdn_state_mode="fp32",
            kv_mode="bf16",
            use_prefix_tree=True,
        )
        try:
            shared_prefix = [((i * 7 + 5) % 100) + 4 for i in range(ct)]
            k0 = chain_key(ROOT_KEY, shared_prefix)
            req_a = be.prepare_request(
                "placeholder",
                max_tokens=2,
                temperature=0.0,
                top_p=1.0,
                seed=1,
                kwargs={"session_id": "sess-A"},
            )
            req_b = be.prepare_request(
                "placeholder",
                max_tokens=2,
                temperature=0.0,
                top_p=1.0,
                seed=2,
                kwargs={
                    "session_id": "sess-B",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    "pin_session": True,
                },
            )
            req_a.prompt_ids = list(shared_prefix) + [10, 11]
            req_a.prompt_tokens = len(req_a.prompt_ids)
            req_b.prompt_ids = list(shared_prefix) + [20, 21]
            req_b.prompt_tokens = len(req_b.prompt_ids)

            out = be.prefill_slots([(0, req_a), (1, req_b)])
            assert 0 in out and 1 in out
            assert k0 in ptree._nodes
            assert ptree.has_snapshot(k0) is True
            assert ptree._nodes[k0].sessions == {"sess-A", "sess-B"}
            assert k0 in ptree.pinned_keys

            # Releasing sess-A with evict=True MUST preserve active sess-B's shared prefix `k0`!
            ptree.release_session("sess-A", evict=True)
            assert k0 in ptree._nodes
            assert ptree.has_snapshot(k0) is True
            assert ptree._nodes[k0].sessions == {"sess-B"}
            assert k0 in ptree.pinned_keys

            # Also verify untagged co-waiting peer (`session_id=None`) upgrades shared `k0_u` to untagged ownership.
            shared_u = [((i * 11 + 9) % 100) + 4 for i in range(ct)]
            k0_u = chain_key(ROOT_KEY, shared_u)
            req_u0 = be.prepare_request("x", max_tokens=2, temperature=0.0, top_p=1.0, seed=3, kwargs={"session_id": "sess-C"})
            req_u1 = be.prepare_request("x", max_tokens=2, temperature=0.0, top_p=1.0, seed=4, kwargs={})
            req_u0.prompt_ids = list(shared_u) + [30]
            req_u0.prompt_tokens = len(req_u0.prompt_ids)
            req_u1.prompt_ids = list(shared_u) + [31]
            req_u1.prompt_tokens = len(req_u1.prompt_ids)
            be.release_slot(0)
            be.release_slot(1)
            be.prefill_slots([(0, req_u0), (1, req_u1)])
            assert k0_u in ptree._nodes and ptree._nodes[k0_u].sessions is None
            ptree.release_session("sess-C", evict=True)
            assert k0_u in ptree._nodes and ptree.has_snapshot(k0_u) is True
        finally:
            be.reset_cache()


def test_gxzj_http_stream_forwards_cache_control_and_pin_session_openai_and_anthropic_cpu() -> None:
    """OpenAI & Anthropic `stream=True` forward `cache_control` and `pin_session=True` into `_rolling_generate_chat_stream`."""
    captured_stream_kw: list[dict[str, Any]] = []

    class _CapturingRollingBackend:
        max_slots = 2

        def prepare_request(
            self,
            messages: Any,
            *,
            max_tokens: int,
            temperature: float,
            top_p: float,
            seed: int,
            kwargs: Mapping[str, Any],
        ) -> Any:
            from fast_shared.rolling_server import PreparedStreamRequest

            captured_stream_kw.append(dict(kwargs))
            return PreparedStreamRequest(
                prompt_ids=[1, 2, 3, 4],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                prompt_tokens=4,
            )

        def prefill_slots(self, slot_requests: Sequence[tuple[int, Any]]) -> dict[int, Any]:
            from fast_shared.rolling_server import SlotStepOutput

            return {
                sid: SlotStepOutput(
                    delta_text="OK",
                    token_ids=(9,),
                    done=True,
                    finish_reason="stop",
                    prompt_tokens=req.prompt_tokens,
                    completion_tokens=1,
                )
                for sid, req in slot_requests
            }

        def decode_step(self, slot_ids: Sequence[int]) -> dict[int, Any]:
            return {}

        def release_slot(self, slot_id: int) -> None:
            return None

    class _BaseEngine:
        model_name = "rolling-pin-mock"

        def generate_batch(self, prompts: list[Any], **kwargs: Any) -> Any:
            raise AssertionError("expected streaming path")

    adapter = RollingOpenAIChatAdapter(
        _BaseEngine(),
        backend=_CapturingRollingBackend(),
        model_name="rolling-pin-mock",
        max_concurrent_streams=2,
        min_free_mem_gib=0.0,
    )
    try:
        # 1. OpenAI stream=True with `prompt_cache_key` + `prompt_cache_retention="1h"`
        status, sse_it, is_sse = adapter.handle_chat_completion(
            {
                "model": "rolling-pin-mock",
                "stream": True,
                "max_tokens": 8,
                "prompt_cache_key": "sess-oai-1",
                "prompt_cache_retention": "1h",
                "messages": [{"role": "user", "content": "Hello"}],
            }
        )
        assert status == 200 and is_sse
        list(sse_it)  # type: ignore[arg-type]
        assert len(captured_stream_kw) == 1
        assert captured_stream_kw[0]["session_id"] == "sess-oai-1"
        assert captured_stream_kw[0]["pin_session"] is True
        assert captured_stream_kw[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

        # 2. Anthropic stream=True with `cache_control` breakpoint (`1h`)
        res_anth = dispatch_anthropic_messages(
            adapter,
            {
                "model": "rolling-pin-mock",
                "stream": True,
                "max_tokens": 8,
                "metadata": {"user_id": "sess-anth-1"},
                "system": [{"type": "text", "text": "System prompt", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert res_anth.status == 200 and res_anth.is_sse and res_anth.sse_events is not None
        list(res_anth.sse_events)
        assert len(captured_stream_kw) == 2
        assert captured_stream_kw[1]["session_id"] == "sess-anth-1"
        assert captured_stream_kw[1]["pin_session"] is True
        assert captured_stream_kw[1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    finally:
        adapter.close()


def test_gxzj_qwen3_radixflow_writer_guard_cpu() -> None:
    """`Qwen3RollingSlotBackend` requires publish hook for `supports_prefix_tree_write` & gates `radixflow_prefix_key`."""
    pt = PrefixTree(chunk_tokens=4, byte_budget=64 << 20, admission_min_hits=1)
    tok = _ToyQwen4Tokenizer(vocab_size=128)

    # Missing `_advance_and_publish_prefix_for_rolling_slot`: writer must be False and no `radixflow_prefix_key`!
    eng_no_pub = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=tok,
        prefix_tree=pt,
        _restore_prefix_into_rolling_slot=lambda *a, **kw: 0,
    )
    be_no_pub = Qwen3RollingSlotBackend(eng_no_pub, max_slots=2, use_prefix_tree=True)
    assert be_no_pub.supports_prefix_tree_write is False
    req_no_pub = be_no_pub.prepare_request("abcdefghij", max_tokens=4, temperature=0.0, top_p=1.0, seed=1, kwargs={})
    assert "radixflow_prefix_key" not in req_no_pub.extra

    # Both hooks present, but `use_prefix_tree=False`: writer must be False and no `radixflow_prefix_key`!
    eng_full = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=tok,
        prefix_tree=pt,
        _restore_prefix_into_rolling_slot=lambda *a, **kw: 0,
        _advance_and_publish_prefix_for_rolling_slot=lambda *a, **kw: 0,
    )
    be_off = Qwen3RollingSlotBackend(eng_full, max_slots=2, use_prefix_tree=False)
    assert be_off.supports_prefix_tree_write is False
    req_off = be_off.prepare_request("abcdefghij", max_tokens=4, temperature=0.0, top_p=1.0, seed=1, kwargs={})
    assert "radixflow_prefix_key" not in req_off.extra

    # Both hooks present AND `use_prefix_tree=True`: writer is True and `radixflow_prefix_key` is emitted!
    be_on = Qwen3RollingSlotBackend(eng_full, max_slots=2, use_prefix_tree=True)
    assert be_on.supports_prefix_tree_write is True
    req_on = be_on.prepare_request("abcdefghij", max_tokens=4, temperature=0.0, top_p=1.0, seed=1, kwargs={})
    assert isinstance(req_on.extra.get("radixflow_prefix_key"), str) and req_on.extra["radixflow_prefix_key"]


# ===========================================================================
# 3. `P2 fs-dbvs` Part A: `LiveMemoryGovernor` & `EngineMemoryLifecycle`
# ===========================================================================


def test_dbvs_cached_fast_path_preserves_active_hysteresis_hold_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Within `poll_interval_sec` during active `hysteresis_hold`, cached `adapt()` preserves held `B`/cache limits."""
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    gov = LiveMemoryGovernor(
        poll_interval_sec=60.0,
        clean_polls_to_relax=2,
        shed_cooldown_sec=0.0,
    )
    warn_snap = _mk_snap(host_bytes=24 * _GIB, phys_bytes=18_600_000_000, pressure="normal")
    clean_snap = _mk_snap(host_bytes=24 * _GIB, phys_bytes=10_000_000_000, pressure="normal")

    # Poll 1: enter `warn` (B=4 -> 2, cache=256 -> 128).
    ad1 = gov.adapt(4, base_cache_limit_mb=256, snapshot=warn_snap)
    assert ad1.throttle_tier == "warn" and ad1.b_slots == 2 and ad1.cache_limit_mb == 128

    # Poll 2: 1st clean poll enters `hysteresis_hold:...` (clean_streak=1 < 2, holds B=2, cache=128).
    ad2 = gov.adapt(4, base_cache_limit_mb=256, snapshot=clean_snap)
    assert ad2.throttle_tier == "warn"
    assert ad2.reason.startswith("hysteresis_hold:")
    assert ad2.b_slots == 2 and ad2.cache_limit_mb == 128
    polls_after_hold = gov.polls

    # Poll 3 (WITHIN poll_interval_sec -> hits cached fast-path): MUST preserve held B=2, cache=128!
    gov._last_poll_mono = gov._last_poll_mono if gov._last_poll_mono > 0 else __import__("time").monotonic()
    ad3 = gov.adapt(4, base_cache_limit_mb=256)
    assert gov.polls == polls_after_hold  # proved cached fast-path executed!
    assert ad3.throttle_tier == "warn"
    assert ad3.reason.startswith("hysteresis_hold:")
    assert ad3.b_slots == 2
    assert ad3.cache_limit_mb == 128

    # Even smaller base_b_slots/cache request clamps safely without raising above base.
    ad3_small = gov.adapt(1, base_cache_limit_mb=64)
    assert ad3_small.b_slots == 1 and ad3_small.cache_limit_mb == 64

    # Poll 4 (2nd clean poll): relaxes cleanly to `none`, B=4, cache=256.
    ad4 = gov.adapt(4, base_cache_limit_mb=256, snapshot=clean_snap)
    assert ad4.throttle_tier == "none" and ad4.b_slots == 4 and ad4.cache_limit_mb == 256


def test_dbvs_two_cap_live_wired_limit_and_high_uma_ceiling_085_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tighter applied/preserved/env wired limits shed before overshoot; explicit `uma_ceiling=0.85`+wired honors 40.8 GB."""
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)
    prev_global = set_active_mlx_cache_limit_mb(None)
    try:
        # (a) Tighter live `FAST_WORKER_SAFE_WIRED_LIMIT_BYTES` = 11.0 GB sheds at 11.80 GB on 16 GiB!
        w_11g = 11 * _GB
        snap_11_8g = _mk_snap(host_bytes=16 * _GIB, phys_bytes=11_800_000_000, pressure="normal")
        snap_10_5g = _mk_snap(host_bytes=16 * _GIB, phys_bytes=10_500_000_000, pressure="normal")

        assert resolve_two_cap_ceiling_bytes(16 * _GIB, uma_ceiling_fraction=0.80, wired_limit_bytes=w_11g) == w_11g
        ad_tight = compute_memory_adaptation(
            base_b_slots=4,
            base_cache_limit_mb=256,
            static_baseline_bytes=10_500_000_000,
            wired_limit_bytes=w_11g,
            snapshot=snap_11_8g,
        )
        assert ad_tight.throttle_tier == "warn"
        assert ad_tight.b_slots == 2
        assert ad_tight.reason == "two_cap_ceiling_exceeded"

        with monkeypatch.context() as mp:
            mp.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(w_11g))
            gov_env = LiveMemoryGovernor(static_baseline_bytes=10_500_000_000, poll_interval_sec=0.0)
            assert gov_env.wired_limit_bytes == w_11g
            assert gov_env.adapt(4, base_cache_limit_mb=256, snapshot=snap_10_5g).throttle_tier == "none"
            ad_env = gov_env.adapt(4, base_cache_limit_mb=256, snapshot=snap_11_8g)
            assert ad_env.throttle_tier == "warn" and ad_env.b_slots == 2 and ad_env.reason == "two_cap_ceiling_exceeded"

        # (b) EngineMemoryLifecycle records `effective_wired_limit_bytes` on BOTH `apply_safe_wired_limit`
        #     (`never_raise_existing=False`) AND preserved tighter existing cap (`never_raise_existing=True`).
        for never_raise, init_wired, rec_max in (
            (False, 0, w_11g),
            (True, w_11g, 14 * _GB),
        ):
            state = {"wired": init_wired}

            def _set_wired(v: int, _st: dict[str, int] = state) -> int:
                prev, _st["wired"] = _st["wired"], int(v)
                return prev

            fake_mx = SimpleNamespace(
                set_wired_limit=_set_wired,
                device_info=lambda _rm=rec_max: {"memory_size": 16 * _GIB, "max_recommended_working_set_size": _rm},
            )
            lc = EngineMemoryLifecycle(
                apply_wired_limit=True,
                never_raise_existing=never_raise,
                host_bytes=16 * _GIB,
                rec_max_bytes=rec_max,
                respect_env=False,
                mx_mod=fake_mx,
                static_baseline_bytes=10_500_000_000,
                poll_interval_sec=0.0,
            )
            lc.enter()
            try:
                assert lc.effective_wired_limit_bytes == w_11g
                assert lc.governor.wired_limit_bytes == w_11g
                ad_lc = lc.adapt(4, base_cache_limit_mb=256, apply_mlx=False, snapshot=snap_11_8g)
                assert ad_lc.throttle_tier == "warn" and ad_lc.b_slots == 2 and ad_lc.reason == "two_cap_ceiling_exceeded"
            finally:
                lc.close()

        # (c) Explicit `uma_ceiling_fraction=0.85` paired with higher explicit `wired_limit_bytes=42 GiB` on 48 GiB:
        #     honors 40.80 GB decimal ceiling (38.655 GB & 40.0 GB stay healthy `none` B=4/4; 40.85 GB sheds!).
        w_42g = 42 * _GIB
        assert resolve_two_cap_ceiling_bytes(48 * _GIB, uma_ceiling_fraction=0.85, wired_limit_bytes=w_42g) == 40_800_000_000
        # Without higher explicit wired_limit_bytes, default policy wired cap (38.655 GB) still holds.
        assert resolve_two_cap_ceiling_bytes(48 * _GIB, uma_ceiling_fraction=0.85) == 38_654_705_664

        gov_85 = LiveMemoryGovernor(
            uma_ceiling_fraction=0.85,
            wired_limit_bytes=w_42g,
            static_baseline_bytes=37_500_000_000,
            respect_env=False,
            poll_interval_sec=0.0,
        )
        for healthy_b in (38_655_000_000, 40_000_000_000):
            ad_ok = gov_85.adapt(
                4,
                base_cache_limit_mb=256,
                snapshot=_mk_snap(host_bytes=48 * _GIB, phys_bytes=healthy_b, pressure="normal"),
            )
            assert ad_ok.throttle_tier == "none" and ad_ok.b_slots == 4
        ad_over = gov_85.adapt(
            4,
            base_cache_limit_mb=256,
            snapshot=_mk_snap(host_bytes=48 * _GIB, phys_bytes=40_850_000_000, pressure="normal"),
        )
        assert ad_over.throttle_tier == "critical" and ad_over.b_slots == 1
    finally:
        set_active_mlx_cache_limit_mb(prev_global)


def test_dbvs_record_static_baseline_parity_init_validation_and_lazy_load_reset_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`record_static_baseline` matches `adapt()` guards, `__init__` validates `uma_ceiling_fraction`, and lazy loads re-calibrate safely."""
    monkeypatch.delenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", raising=False)

    # 1. `LiveMemoryGovernor.__init__` validates `uma_ceiling_fraction` and clamps to `[0.25, 0.95]`.
    for bad in (True, False, np.bool_(True), float("nan"), float("inf"), -float("inf"), "0.8"):
        with pytest.raises(ValueError, match="uma_ceiling_fraction"):
            LiveMemoryGovernor(uma_ceiling_fraction=bad)  # type: ignore[arg-type]
    assert LiveMemoryGovernor(uma_ceiling_fraction=0.10).uma_ceiling_fraction == 0.25
    assert LiveMemoryGovernor(uma_ceiling_fraction=0.99).uma_ceiling_fraction == 0.95

    # 2. `record_static_baseline()` parity with `adapt()` guards:
    #    (i) 48 GB @ 0.80 rejects > dec_78 (37.80 GB > 37.44 GB)
    gov_48 = LiveMemoryGovernor(uma_ceiling_fraction=0.80, poll_interval_sec=0.0)
    snap_above_78 = _mk_snap(host_bytes=48 * _GIB, phys_bytes=37_800_000_000, pressure="normal")
    assert gov_48.record_static_baseline(snapshot=snap_above_78) is None
    assert gov_48.static_baseline_bytes is None

    #    (ii) `pressure="unknown"` rejected (normal-only!)
    snap_unknown = _mk_snap(host_bytes=16 * _GIB, phys_bytes=10_000_000_000, pressure="unknown")
    assert gov_48.record_static_baseline(snapshot=snap_unknown) is None

    #    (iii) low headroom (`available_bytes < crit_hb` or `healthy_bytes < crit_hb`) rejected!
    snap_low_avail = _mk_snap(
        host_bytes=16 * _GIB,
        phys_bytes=10_000_000_000,
        avail_bytes=256 << 20,
        healthy_bytes=2 * _GB,
        pressure="normal",
    )
    snap_low_healthy = _mk_snap(
        host_bytes=16 * _GIB,
        phys_bytes=10_000_000_000,
        avail_bytes=2 * _GB,
        healthy_bytes=256 << 20,
        pressure="normal",
    )
    assert gov_48.record_static_baseline(snapshot=snap_low_avail) is None
    assert gov_48.record_static_baseline(snapshot=snap_low_healthy) is None

    # 3. Lazy VLM/vision/MTP load (0.35 GB pre-load -> 11.75 GB post-load on 16 GiB):
    #    default `min` pins at 0.35 GB (tripping warn B=4->2); `replace=True` and `reset_static_baseline`
    #    safely re-calibrate to 11.75 GB so active 12.10 GB wave stays healthy B=4/4!
    pre_load_snap = _mk_snap(host_bytes=16 * _GIB, phys_bytes=350_000_000, pressure="normal")
    post_load_snap = _mk_snap(host_bytes=16 * _GIB, phys_bytes=11_750_000_000, pressure="normal")
    active_snap = _mk_snap(host_bytes=16 * _GIB, phys_bytes=12_100_000_000, pressure="normal")
    over_cap_snap = _mk_snap(host_bytes=16 * _GIB, phys_bytes=12_500_000_000, pressure="normal")

    gov_lazy = LiveMemoryGovernor(poll_interval_sec=0.0)
    assert gov_lazy.record_static_baseline(snapshot=pre_load_snap) == 350_000_000
    # Default replace=False preserves downward-only min (protects concurrent engines).
    assert gov_lazy.record_static_baseline(snapshot=post_load_snap) == 350_000_000
    # `replace=True` re-calibrates safely upward after lazy load!
    assert gov_lazy.record_static_baseline(snapshot=post_load_snap, replace=True) == 11_750_000_000
    assert gov_lazy._explicit_static_baseline_bytes is None
    assert gov_lazy.static_baseline_bytes == 11_750_000_000
    ad_ok = gov_lazy.adapt(4, base_cache_limit_mb=256, snapshot=active_snap)
    assert ad_ok.throttle_tier == "none" and ad_ok.b_slots == 4 and ad_ok.cache_limit_mb == 256

    # `replace=True` STILL refuses unsafe over-cap snapshot!
    assert gov_lazy.record_static_baseline(snapshot=over_cap_snap, replace=True) == 11_750_000_000

    # `reset_static_baseline()` via EngineMemoryLifecycle clears prior 0.35 GB and safely re-captures post-load.
    lc = EngineMemoryLifecycle(apply_wired_limit=False, poll_interval_sec=0.0)
    assert lc.record_static_baseline(snapshot=pre_load_snap) == 350_000_000
    assert lc.reset_static_baseline(snapshot=post_load_snap) == 11_750_000_000
    assert lc.adapt(4, base_cache_limit_mb=256, apply_mlx=False, snapshot=active_snap).b_slots == 4
    # Unsafe post-load snapshot fails closed (leaves baseline cleared to None instead of whitewashing over-cap).
    assert lc.reset_static_baseline(snapshot=over_cap_snap) is None
    assert lc.governor.static_baseline_bytes is None
    lc.close()



# ===========================================================================
# 4. Blind-Review Follow-Up Regressions (Blocker 1, Warnings 1-5, Nits 1-2)
# ===========================================================================


def test_review_blocker1_governor_apply_mlx_respect_env_and_custom_env_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker 1: `LiveMemoryGovernor._apply_mlx_limits` honors `respect_env=False` and forwards `env=self._env`."""
    prev_global = set_active_mlx_cache_limit_mb(None)
    calls: list[dict[str, Any]] = []

    def _spy_apply_wired(*, env: Mapping[str, str] | None = None, host_bytes: int | None = None, never_raise_existing: bool = False) -> int | None:
        calls.append({"env": env, "host_bytes": host_bytes, "never_raise_existing": never_raise_existing})
        src = env if env is not None else os.environ
        raw = src.get("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES")
        return int(raw) if raw else None

    monkeypatch.setattr("fast_shared.worker_hooks.apply_worker_wired_limit_from_env", _spy_apply_wired)
    monkeypatch.setattr("fast_shared.embeddings.set_mlx_cache_limit", lambda mb, **_kw: int(mb) << 20)
    monkeypatch.setattr("fast_shared.bench.clear_mlx_arena", lambda _mb=0: None)
    monkeypatch.setenv("FAST_WORKER_SAFE_WIRED_LIMIT_BYTES", str(9 * _GB))

    try:
        snap_10g = _mk_snap(host_bytes=16 * _GIB, phys_bytes=10 * _GB, pressure="normal")

        # 1. `respect_env=False`: never invokes `apply_worker_wired_limit_from_env`, ignores host 9 GB env cap!
        gov_no_env = LiveMemoryGovernor(
            static_baseline_bytes=9_500_000_000,
            respect_env=False,
            poll_interval_sec=0.0,
        )
        ad_no_env = gov_no_env.adapt(4, base_cache_limit_mb=256, apply_mlx=True, snapshot=snap_10g)
        assert calls == []
        assert gov_no_env._applied_worker_wired_limit_bytes is None
        assert gov_no_env.wired_limit_bytes is None
        assert ad_no_env.throttle_tier == "none" and ad_no_env.b_slots == 4

        # 2. `respect_env=True` with custom `env={...}`: forwards `env=self._env` (11 GB, NOT host 9 GB)!
        custom_env = {"FAST_WORKER_SAFE_WIRED_LIMIT_BYTES": str(11 * _GB)}
        gov_custom = LiveMemoryGovernor(
            static_baseline_bytes=9_500_000_000,
            respect_env=True,
            env=custom_env,
            poll_interval_sec=0.0,
        )
        ad_custom_ok = gov_custom.adapt(4, base_cache_limit_mb=256, apply_mlx=True, snapshot=snap_10g)
        assert len(calls) == 1 and calls[0]["env"] is custom_env
        assert gov_custom._applied_worker_wired_limit_bytes == 11 * _GB
        assert gov_custom.wired_limit_bytes == 11 * _GB
        assert ad_custom_ok.throttle_tier == "none" and ad_custom_ok.b_slots == 4

        # Exceeding custom 11 GB cap sheds immediately!
        snap_11_5g = _mk_snap(host_bytes=16 * _GIB, phys_bytes=11_500_000_000, pressure="normal")
        ad_custom_over = gov_custom.adapt(4, base_cache_limit_mb=256, apply_mlx=False, snapshot=snap_11_5g)
        assert ad_custom_over.throttle_tier == "warn" and ad_custom_over.reason == "two_cap_ceiling_exceeded"
    finally:
        set_active_mlx_cache_limit_mb(prev_global)


def test_review_warning1_attach_prefix_disk_store_prunes_stale_pfxs_under_unattached_ram_cpu(
    tmp_path: Path,
) -> None:
    """Warning 1: `attach_prefix_disk_store` prunes stale State A `k8.pfxs` even when unattached RAM holds State B `k1..k8`."""
    ct = 256
    toks = _make_tokens(71, 8 * ct, offset=19)
    chunks = _split_chunks(toks, ct)
    keys = _chain_keys(chunks)
    k1, k8 = keys[0], keys[-1]

    snap_a = np.full((128,), 111.0, dtype=np.float32)
    kv_b = [np.full((128,), 20.0 + d, dtype=np.float32) for d in range(1, 9)]
    snap_b = np.full((128,), 888.0, dtype=np.float32)

    disk_dir = tmp_path / "warn1_attach"
    ds_seed = PrefixDiskStore(disk_dir, disk_byte_budget=8 << 20, min_disk_tokens=1024, pin_session=True)
    assert ds_seed.put_snapshot(
        chain_key=k8,
        first_chunk_key=k1,
        depth=8,
        chunk_tokens=ct,
        tokens=chunks[-1],
        snapshot=snap_a,
        payload_bytes=snap_a.nbytes,
        total_tokens=8 * ct,
        pin_session=True,
    )
    assert (disk_dir / f"{k8}.pfxs").exists()
    ds_seed.close()

    # Unattached State B PrefixTree populates RAM k1..k8 (all `snapshot_on_disk=False`) BEFORE attach!
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1)
    parent: str | None = None
    for d in range(1, 9):
        parent = pt.insert(parent=parent, depth=d, tokens=chunks[d - 1], chunk=kv_b[d - 1])
        assert parent is not None
    assert pt.attach_snapshot(k8, snap_b) is True
    assert all(not n.snapshot_on_disk for n in pt._nodes.values())

    eng = SimpleNamespace(prefix_tree=pt)
    attached = attach_prefix_disk_store(eng, disk_dir, prefix_disk_budget_mb=16)
    assert len(attached) == 1
    ds = attached[0]
    try:
        # Stale State A `k8.pfxs` MUST have been pruned immediately on attach!
        assert ds.peek_snapshot(k8) is None
        assert not (disk_dir / f"{k8}.pfxs").exists()
        ds.observe(k1, count=2)
        assert pt.flush_to_disk() == 1
        pt.clear()
        m = pt.match(toks, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
        assert m.reused_tokens == 8 * ct
        for idx in range(8):
            assert float(np.max(np.abs(m.chunks[idx] - kv_b[idx]))) == 0.0
        assert float(np.max(np.abs(m.snapshot - snap_b))) == 0.0
    finally:
        ds.close()


def test_review_warning2_tag_key_session_none_untags_disk_pfxs_and_segments_cpu(
    tmp_path: Path,
) -> None:
    """Warning 2: `PrefixTree.tag_key_session(key, None)` upgrades both RAM and disk `.pfxs`/`.pfxd` to untagged shared ownership."""
    ct = 256
    toks = _make_tokens(79, 4 * ct, offset=23)
    chunks = _split_chunks(toks, ct)
    keys = _chain_keys(chunks)
    k1, k4 = keys[0], keys[-1]
    kv = [np.full((128,), 5.0 + d, dtype=np.float32) for d in range(1, 5)]
    snap = np.full((128,), 77.0, dtype=np.float32)

    ds = PrefixDiskStore(tmp_path / "warn2_untag", disk_byte_budget=8 << 20, min_disk_tokens=1024, pin_session=True)
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, admission_min_hits=1, disk_store=ds)
    try:
        # (a) RAM node + demoted `.pfxs` owned by `sess-A` -> `tag_key_session(k4, None)` preserves `.pfxs` on release!
        parent: str | None = None
        for d in range(1, 5):
            parent = pt.insert(parent=parent, depth=d, tokens=chunks[d - 1], chunk=kv[d - 1], session_id="sess-A")
            assert parent is not None
        assert pt.demote_snapshot_to_disk(k4, snapshot=snap, session_tokens=4 * ct, pin_session=True) is True
        assert ds.peek_snapshot(k4) is not None
        assert ("snap", k4) in ds._entry_sessions

        assert pt.tag_key_session(k4, None) is True
        assert ("snap", k4) not in ds._entry_sessions
        assert pt._nodes[k4].sessions is None
        pt.release_session("sess-A", evict=True)
        assert k4 in pt._nodes
        assert ds.peek_snapshot(k4) is not None
        got_snap = ds.get_snapshot(k4, expected_depth=4, expected_tokens=chunks[-1])
        assert got_snap is not None and float(np.max(np.abs(got_snap - snap))) == 0.0

        # (b) Spilled & RAM-evicted `.pfxd` + `.pfxs` owned by `sess-B` -> `tag_key_session(k4_b, None)` preserves BOTH!
        toks_b = _make_tokens(83, 4 * ct, offset=29)
        chunks_b = _split_chunks(toks_b, ct)
        keys_b = _chain_keys(chunks_b)
        k4_b = keys_b[-1]
        parent = None
        for d in range(1, 5):
            parent = pt.insert(parent=parent, depth=d, tokens=chunks_b[d - 1], chunk=kv[d - 1], session_id="sess-B")
            assert parent is not None
        assert pt.demote_snapshot_to_disk(k4_b, snapshot=snap, session_tokens=4 * ct, pin_session=True) is True
        assert pt.flush_to_disk() >= 1
        pt.clear()
        assert k4_b not in pt._nodes and ds.contains(k4_b) and ds.peek_snapshot(k4_b) is not None
        assert ("seg", k4_b) in ds._entry_sessions and ("snap", k4_b) in ds._entry_sessions

        assert pt.tag_key_session(k4_b, None) is True
        assert ("seg", k4_b) not in ds._entry_sessions and ("snap", k4_b) not in ds._entry_sessions
        pt.release_session("sess-B", evict=True)
        assert ds.contains(k4_b) and ds.peek_snapshot(k4_b) is not None
    finally:
        ds.close()


def test_review_warning3_cold_wave_peer_no_intermediate_pin_and_max_session_tokens_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warning 3: Co-waiting longer peer with `cache_control` must NOT pin intermediate checkpoint `k2` and forwards max `session_tokens`."""
    from fast_qwen4 import FastQwen4Engine
    import fast_qwen4.rolling as q4_roll_mod

    ct = 256
    tok = _ToyQwen4Tokenizer(vocab_size=128)
    model = _build_toy_qwen4_model(vocab_size=128, seed=109)
    ds = PrefixDiskStore(tmp_path / "warn3_ckpt", disk_byte_budget=32 << 20, min_disk_tokens=1024, pin_session=True)

    seen_pub_calls: list[dict[str, Any]] = []
    orig_pub = q4_roll_mod.publish_qwen4_prefix_snapshot

    def _spy_pub(*args: Any, **kwargs: Any) -> Any:
        seen_pub_calls.append(
            {
                "target_len": kwargs.get("target_len"),
                "deepest": kwargs.get("deepest"),
                "session_tokens": kwargs.get("session_tokens"),
            }
        )
        return orig_pub(*args, **kwargs)

    monkeypatch.setattr(q4_roll_mod, "publish_qwen4_prefix_snapshot", _spy_pub)

    with FastQwen4Engine(
        model=model,
        tokenizer=tok,
        prefill_chunk_size=256,
        gdn_state_mode="fp32",
        kv_mode="bf16",
        prefix_cache_mb=32,
    ) as eng:
        ptree = PrefixTree(
            chunk_tokens=ct,
            byte_budget=64 << 20,
            admission_min_hits=2,
            max_pinned_ratio=0.50,
            disk_store=ds,
        )
        ptree.disk_checkpoint_chunks = 2
        eng.prefix_tree = ptree
        be = Qwen4RollingSlotBackend(
            eng,
            max_slots=2,
            doc_cap_full=1280,
            gdn_state_mode="fp32",
            kv_mode="bf16",
            use_prefix_tree=True,
        )
        try:
            full_1024 = [((i * 13 + 7) % 100) + 4 for i in range(4 * ct)]
            chunks_4 = _split_chunks(full_1024, ct)
            _k1, k2, _k3, k4 = _chain_keys(chunks_4)

            # Req 0: 512 tokens (`k2` is Req 0's deepest tip, NO `cache_control`).
            # Req 1: 1024 tokens (`k2` is Req 1's intermediate disk checkpoint, `k4` is Req 1's deepest tip, WITH `cache_control`).
            req_short = be.prepare_request(
                "x",
                max_tokens=2,
                temperature=0.0,
                top_p=1.0,
                seed=1,
                kwargs={"session_id": "sess-short"},
            )
            req_long = be.prepare_request(
                "x",
                max_tokens=2,
                temperature=0.0,
                top_p=1.0,
                seed=2,
                kwargs={
                    "session_id": "sess-long",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    "pin_session": True,
                },
            )
            req_short.prompt_ids = list(full_1024[: 2 * ct])
            req_short.prompt_tokens = len(req_short.prompt_ids)
            req_long.prompt_ids = list(full_1024)
            req_long.prompt_tokens = len(req_long.prompt_ids)

            be.prefill_slots([(0, req_short), (1, req_long)])

            # ONLY deepest `k4` may be pinned — intermediate checkpoint `k2` must NOT be pinned!
            assert k4 in ptree.pinned_keys
            assert k2 not in ptree.pinned_keys
            assert ptree.pinned_keys == (k4,)
            # Shared `k2` publish must pass `session_tokens == max(512, 1024) == 1024`!
            k2_calls = [c for c in seen_pub_calls if c["target_len"] == 512]
            assert len(k2_calls) == 1 and k2_calls[0]["session_tokens"] == 1024
        finally:
            be.reset_cache()
            ds.close()


def test_review_warning4_lifecycle_wired_limit_bytes_validation_cpu() -> None:
    """Warning 4: `EngineMemoryLifecycle.__init__` strictly validates `wired_limit_bytes` (rejects bools/negatives)."""
    for bad in (True, False, np.bool_(True), np.bool_(False), -1, -1024, 1.5, "1024"):
        with pytest.raises(ValueError, match="wired_limit_bytes"):
            EngineMemoryLifecycle(wired_limit_bytes=bad, apply_wired_limit=False)  # type: ignore[arg-type]
    lc_zero = EngineMemoryLifecycle(wired_limit_bytes=0, apply_wired_limit=False)
    assert lc_zero.wired_limit_bytes is None
    lc_pos = EngineMemoryLifecycle(wired_limit_bytes=12 * _GB, apply_wired_limit=False)
    assert lc_pos.wired_limit_bytes == 12 * _GB


def test_review_warning5_compute_memory_adaptation_fallback_enforces_wired_limit_cpu() -> None:
    """Warning 5: `compute_memory_adaptation` enforces explicit `wired_limit_bytes` even on fallback snapshots."""
    snap_over = _mk_snap(host_bytes=0, phys_bytes=12 * _GB, avail_bytes=0, healthy_bytes=0, pressure="unknown")
    ad_over = compute_memory_adaptation(
        base_b_slots=4,
        base_cache_limit_mb=256,
        wired_limit_bytes=11 * _GB,
        snapshot=snap_over,
    )
    assert ad_over.throttle_tier == "warn"
    assert ad_over.b_slots == 2
    assert ad_over.cache_limit_mb == 128
    assert ad_over.reason == "two_cap_ceiling_exceeded"

    snap_under = _mk_snap(host_bytes=0, phys_bytes=10 * _GB, avail_bytes=0, healthy_bytes=0, pressure="unknown")
    ad_under = compute_memory_adaptation(
        base_b_slots=4,
        base_cache_limit_mb=256,
        wired_limit_bytes=11 * _GB,
        snapshot=snap_under,
    )
    assert ad_under.throttle_tier == "none" and ad_under.b_slots == 4 and ad_under.reason == "healthy"

    # Without explicit `wired_limit_bytes`, fallback snapshot still returns `unavailable_fallback`.
    ad_fb = compute_memory_adaptation(base_b_slots=4, base_cache_limit_mb=256, snapshot=snap_over)
    assert ad_fb.throttle_tier == "none" and ad_fb.reason == "unavailable_fallback"


def test_review_nit1_pin_key_missing_key_falls_back_to_peek_snapshot_unpin_cpu(
    tmp_path: Path,
) -> None:
    """Nit 1: `pin_key(missing_key)` falls back to `ds.peek_snapshot(key)` to unpin `first_chunk_key` on deep `.pfxs`-only keys."""
    ct = 256
    toks = _make_tokens(97, 4 * ct, offset=31)
    chunks = _split_chunks(toks, ct)
    keys = _chain_keys(chunks)
    k1, k4 = keys[0], keys[-1]

    ds = PrefixDiskStore(tmp_path / "nit1_pfxs_unpin", disk_byte_budget=4 << 20, min_disk_tokens=1024, pin_session=False)
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, max_pinned_ratio=0.50, disk_store=ds)
    try:
        assert ds.put_snapshot(
            chain_key=k4,
            first_chunk_key=k1,
            depth=4,
            chunk_tokens=ct,
            tokens=chunks[-1],
            snapshot=np.ones((64,), dtype=np.float32),
            payload_bytes=256,
            total_tokens=4 * ct,
            pin_session=True,
        )
        assert ds.peek(k4) is None and ds.peek_snapshot(k4) is not None
        assert pt.pin_session(k1, pinned=True) is True
        assert ds.is_pinned(k1) is True

        out = pt.pin_key(k4, cache_control={"type": "ephemeral"})
        assert out.admitted is False and out.reason == "missing_key"
        assert ds.is_pinned(k1) is False
        assert len(ds._pinned_sessions) == 0
    finally:
        ds.close()


def test_review_nit2_stream_read_primary_base_exc_preserved_and_dirty_slot_not_pooled_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nit 2: (a) primary `BaseException` preserved over teardown `BaseException`; (b) dirty slot not pooled; (c) `close()` unmaps on mv KI."""
    stage_sz = 32 * 1024

    # (a) Primary `KeyboardInterrupt("primary-ki")` is NOT replaced by secondary `KeyboardInterrupt("teardown-ki")`.
    store = PrefixDiskStore(
        tmp_path / "nit2_primary_ki",
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
        bf16_codec="none",
        snapshot_codec="none",
    )
    ct = 256
    toks = _split_chunks(_make_tokens(101, 4 * ct, offset=37), ct)
    keys = _chain_keys(toks)
    k1, k4 = keys[0], keys[-1]
    chunks = [np.full((4096,), float(i + 1), dtype=np.float32) for i in range(4)]
    assert store.put(
        chain_key=k4,
        parent_chain_key="root",
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=ct,
        tokens=toks,
        chunks=chunks,
        snapshot=None,
        payload_bytes=sum(c.nbytes for c in chunks),
        pin_session=True,
    )
    path = store._entry_path(k4)
    fd = os.open(str(path), os.O_RDONLY)
    g_slot = _IOStageSlot(stage_sz)
    _s2, _io, crc_pool = g_slot.ensure_pipeline()
    stage = g_slot.stage
    assert stage is not None
    orig_submit = crc_pool.submit

    def _teardown_ki_submit(fn: Any, *args: Any, **kwargs: Any) -> Any:
        fut = orig_submit(fn, *args, **kwargs)
        orig_r = fut.result

        def _ki_r(*ra: Any, **rk: Any) -> Any:
            orig_r(*ra, **rk)
            raise KeyboardInterrupt("teardown-ki")

        fut.result = _ki_r  # type: ignore[method-assign]
        return fut

    try:
        meta, hdr, (chunks_off, chunks_len, _so, _sl, chunks_crc, _sc) = store._read_header_from_fd(
            fd, path, stage=stage
        )
        assert meta.chain_key == k4
        with monkeypatch.context() as mp:
            mp.setattr(crc_pool, "submit", _teardown_ki_submit)
            mp.setattr(
                prefix_disk_mod,
                "_decode_window_blobs",
                lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt("primary-ki")),
            )
            with pytest.raises(KeyboardInterrupt, match="primary-ki"):
                _stream_read_section(
                    fd,
                    chunks_off,
                    chunks_len,
                    chunks_crc,
                    hdr["chunks_schema"],
                    stage,
                    stage_sz,
                    [],
                    {},
                    pipeline_slot=g_slot,
                )
    finally:
        g_slot.close()
        os.close(fd)
        store.close()

    # (b) `_IOStagePoolState.release()` refuses to pool a dirty slot carrying `_deferred_mvs` and closes it instead.
    pool_state = prefix_disk_mod._IOStagePoolState(stage_sz, max_idle=2)
    dirty_slot = _IOStageSlot(stage_sz)
    st_ref = dirty_slot.stage
    assert st_ref is not None
    dirty_mv = memoryview(st_ref)[:64]
    dirty_slot._deferred_mvs.append(dirty_mv)
    pool_state.release(dirty_slot, poolable=True)
    assert pool_state.idle == []
    assert st_ref.closed is True
    assert dirty_slot._deferred_mvs == []

    # (c) `_IOStageSlot.close()` wraps deferred view cleanup in `try...finally` so a KI in `_deferred_mvs`
    #     still unmaps unblocked `stage`/`stage2` and keeps the unreleased view queued for retry.
    slot_c = _IOStageSlot(stage_sz)
    st_c = slot_c.stage
    assert st_c is not None

    class _KiMv:
        def release(self) -> None:
            raise KeyboardInterrupt("mv-release-ki")

    ki_mv = _KiMv()
    slot_c._deferred_mvs.append(ki_mv)  # type: ignore[arg-type]
    with pytest.raises(KeyboardInterrupt, match="mv-release-ki"):
        slot_c.close()
    assert st_c.closed is True
    assert slot_c.stage is None
    assert slot_c._deferred_mvs == [ki_mv]
