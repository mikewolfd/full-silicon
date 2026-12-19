"""Pure-CPU regression tests for Lane BG: `fs-r585` (Parts A1+C), `fs-zjxd` ([J1]-[J3]), and `fs-zl7c` residual.

Covers:
  1. `fs-r585` Part A1 (`PrefixTree.insert()`):
     - Post-disk-eviction orphaned RAM subtree pruning prevents stale KV/GDN cross-mix
       (0.0 max abs diff vs fresh state B) and removes stale `.pfxs` sidecars & pins.
     - Diverging branch failing at depth 5 leaks 0/4 empty ancestor nodes and leaves
       orphaned `k5` pruned (`has_snapshot(k5) is False`).
     - Intact disk ancestor re-insert preserves valid RAM child (`k4.children == 1`).
  2. `fs-zjxd` [J1]-[J3]:
     - [J1] `_spill_segment_unlocked(..., evict_from_ram=True)` never evicts SALT-pinned
       RAM prefixes (deterministic repro + tight-budget 5,000-step randomized fuzzer).
     - [J2] `PrefixDiskStore._pinned_sessions` bounded as LRU `OrderedDict` capped at
       `sighting_window` across 2,000 rejected pre-pins, unpinned on rejected post-pin
       when no RAM pin holds `fkey`, and cleared on `clear()`; `get_snapshot` creates
       0 zombie `_snapshot_access` entries.
     - [J3] `attach_snapshot` after `flush_to_disk` persists `override_snapshot` (`big_snap`)
       via `ds.put_snapshot(...)` (returning `False` on failure) and clears
       `node.spilled_descendant = False` so `small_snap` is persisted before RAM eviction.
  3. `fs-zl7c` `prefix_disk.py` residual:
     - `_stream_read_section` `KeyboardInterrupt` inside `fut_io.result()` / `df.result()`
       still releases all memoryviews & shuts down pipeline resources (0 leaked anon mmaps,
       0 `pfxd_*` threads, 0 FDs, 0 `BufferError` past `store.close()`).
     - `put()` & `put_snapshot()` `KeyboardInterrupt` mid-write leaves 0 `.tmp.*` files.
  4. `fs-r585` Part C1 + `fs-zl7c` Part C (`FastGptOssModel`):
     - `forward_b1()` forward `RuntimeError` / `KeyboardInterrupt` discards deferred staging
       (0 partial seals, original exception preserved, 0 stuck `defer_seal_active`, 0 leaked buffers).
     - `forward_b1()` Layer-2 sparse seal `MemoryError` / `KeyboardInterrupt` atomically rolls
       back all layers on fresh & pre-populated sparse caches (0 leaked physical sparse pages,
       0 split-brain `n_sealed`, 0 stuck `defer_seal_active`, 0 leaked staging buffers).
     - `FastGptOssModel.close()` is `BaseException`-safe across MPP, `_cold_lm_head`
       (dict & duck-typed), `_mmap_embed`, and offload handles.
  5. `fs-r585` Part C2 (`GenRM` & `Kev`):
     - `GenRM._prefill_single_with_prefix_tree` holds `prefix_tree._lock`, preserves
       pre-existing unsnapshotted `k1`, and rolls back newly inserted keys on `BaseException`.
     - `Kev08bMlxBackend` tracks `uncommitted_keys` under lock in both single-doc and cold-batch
       publish loops and rolls back on `attach_snapshot` failure or `BaseException`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
import errno
import gc
import mmap
import os
from pathlib import Path
import random
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.prefix_disk as prefix_disk_mod
from fast_shared.kv_quant import QuantizedKVCache
from fast_shared.prefix_disk import PrefixDiskStore, _stream_read_section
from fast_shared.prefix_tree import ROOT_KEY, PrefixTree, chain_key
from fast_shared.sparse_kv import DEFAULT_SLAB_PAGES, SparseKvPagePool
import fast_shared.sparse_kv as skv
from fast_gpt_oss.model import FastGptOssModel, _unmap_sparse_trailing_pages, snapshot_b1_swa_slots
from fast_decision_models.genrm import _prefill_single_with_prefix_tree
from fast_decision_models.kev_mlx import Kev08bMlxBackend


@pytest.fixture(autouse=True)
def _cpu_device(monkeypatch: pytest.MonkeyPatch) -> Any:
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("FAST_SILICON_CPU_ONLY", "1")
    skv.reset_sparse_kv_probe_cache()
    mx.random.seed(131)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tokens(seed_mul: int, n: int, *, offset: int = 7, vocab_span: int = 100_000) -> list[int]:
    return [((i * seed_mul + offset) % vocab_span) + 2 for i in range(n)]


def _split_chunks(toks: Sequence[int], ct: int = 256) -> list[tuple[int, ...]]:
    return [tuple(int(t) for t in toks[i : i + ct]) for i in range(0, (len(toks) // ct) * ct, ct)]


def _chain_keys(chunks: Sequence[Sequence[int]]) -> list[str]:
    out: list[str] = []
    cur = ROOT_KEY
    for ch in chunks:
        cur = chain_key(cur, ch)
        out.append(cur)
    return out


def _arr_f32(n: int, val: float) -> np.ndarray:
    return np.full((n,), val, dtype=np.float32)


def _arr_u8(nbytes: int, fill: int = 1) -> np.ndarray:
    return np.full((nbytes,), fill, dtype=np.uint8)


def _open_fd_count() -> int | None:
    fd_dir = Path("/dev/fd")
    if fd_dir.is_dir():
        return len(os.listdir(fd_dir))
    return None


def _is_fd_open(fd: int) -> bool:
    try:
        os.fstat(fd)
        return True
    except OSError as exc:
        if exc.errno == errno.EBADF:
            return False
        raise


def _pfxd_thread_ids() -> set[int]:
    return {
        t.ident
        for t in threading.enumerate()
        if t.ident is not None and (t.name.startswith("pfxd_io") or t.name.startswith("pfxd_crc"))
    }


def _assert_tree_invariants(pt: PrefixTree) -> None:
    """Assert exact `node.children`, `_detached_child_counts`, pin closure, and byte-budget invariants."""
    actual_children: dict[str, int] = {}
    actual_detached: dict[str, int] = {}
    total_bytes = 0
    for k, node in pt._nodes.items():
        assert node.children >= 0, f"Negative children refcount on {k}: {node.children}"
        assert k not in pt._detached_child_counts, f"Live RAM node {k} leaked in _detached_child_counts"
        total_bytes += node.total_bytes
        if node.parent is not None:
            if node.parent in pt._nodes:
                actual_children[node.parent] = actual_children.get(node.parent, 0) + 1
            else:
                actual_detached[node.parent] = actual_detached.get(node.parent, 0) + 1

    for k, node in pt._nodes.items():
        expected = actual_children.get(k, 0)
        assert node.children == expected, (
            f"children refcount drift on {k}: stored={node.children}, actual={expected}"
        )

    assert pt._detached_child_counts == actual_detached, (
        f"_detached_child_counts drift: stored={pt._detached_child_counts}, actual={actual_detached}"
    )
    assert pt.bytes_held == total_bytes
    assert pt.bytes_held <= pt.byte_budget
    assert pt.pinned_bytes_held <= pt.pin_byte_budget


# ---------------------------------------------------------------------------
# 1. `fs-r585` Part A1: PrefixTree.insert() post-disk-eviction orphan pruning
# ---------------------------------------------------------------------------


def test_fs_r585_a1_post_disk_eviction_orphan_prune_prevents_cross_mix_and_ancestor_leak_cpu(
    tmp_path: Path,
) -> None:
    """Re-inserting disk-evicted `k4` prunes orphaned stale RAM subtree (`k5_A` + `k6_A` + stale `.pfxs`)."""
    ct = 256
    chunk_n = 256  # 1024 B float32
    snap_n = 128  # 512 B float32
    toks_6 = _make_tokens(19, 6 * ct, offset=11)
    chunks_6 = _split_chunks(toks_6, ct)
    k1, k2, k3, k4, k5, k6 = _chain_keys(chunks_6)

    ds = PrefixDiskStore(
        tmp_path / "r585_a1_mix",
        disk_byte_budget=2 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    # 4 * 1024 + 512 = 4608B -> inserting k5 (1024B) spills & evicts k1..k4 to disk, leaving k5 in RAM.
    pt = PrefixTree(chunk_tokens=ct, byte_budget=4608, disk_store=ds)
    ds.observe(k1, count=2)

    # Populate state A: k1..k4 spilled to disk; k5_A + k6_A remain in RAM with stale values (val=10.x).
    parent: str | None = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_6[d - 1], depth=d, chunk=_arr_f32(chunk_n, 10.0 + d))
        assert parent is not None
    assert pt.attach_snapshot(k4, _arr_f32(snap_n, 100.4)) is True

    assert pt.insert(parent=k4, tokens=chunks_6[4], depth=5, chunk=_arr_f32(chunk_n, 15.0)) == k5
    assert pt.attach_snapshot(k5, _arr_f32(snap_n, 100.5)) is True
    # Also attach a deeper child k6_A and demote a `.pfxs` sidecar for k5_A to verify full recursive cleanup.
    assert pt.insert(parent=k5, tokens=chunks_6[5], depth=6, chunk=_arr_f32(chunk_n, 16.0)) == k6
    assert pt.demote_snapshot_to_disk(k5, session_tokens=5 * ct) is True
    assert ds.peek_snapshot(k5) is not None
    assert k4 not in pt._nodes and k5 in pt._nodes and k6 in pt._nodes
    assert pt._detached_child_counts == {k4: 1}
    _assert_tree_invariants(pt)

    # Disk LRU evicts k4 (breaking the disk chain under orphaned RAM subtree k5_A -> k6_A).
    assert ds.delete(k4) >= 1
    assert not ds.is_chain_intact(k4)
    assert pt.has_snapshot(k5) is False
    assert pt.match(toks_6[: 5 * ct], needs_snapshot=True).is_empty

    # Case 1: Re-publish [c1..c5] with fresh state B (val=20.x / 200.5).
    parent = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_6[d - 1], depth=d, chunk=_arr_f32(chunk_n, 20.0 + d))
        assert parent is not None
    # Inserting k4 MUST have pruned orphaned k5_A, k6_A, and stale k5 `.pfxs` so k4.children == 0!
    assert pt._nodes[k4].children == 0
    assert k5 not in pt._nodes and k6 not in pt._nodes
    assert k4 not in pt._detached_child_counts
    assert ds.peek_snapshot(k5) is None
    _assert_tree_invariants(pt)

    # Insert fresh k5_B + gdn5_B (budget=4608B -> k1..k4 spill to disk with fresh B, k5_B stays in RAM).
    ds.observe(k1, count=2)
    assert pt.insert(parent=k4, tokens=chunks_6[4], depth=5, chunk=_arr_f32(chunk_n, 25.0)) == k5
    assert pt.attach_snapshot(k5, _arr_f32(snap_n, 200.5)) is True
    _assert_tree_invariants(pt)

    m_b = pt.match(toks_6[: 5 * ct], needs_snapshot=True)
    assert m_b.reused_tokens == 5 * ct
    for idx, ch_arr in enumerate(m_b.chunks):
        expected = _arr_f32(chunk_n, 20.0 + idx + 1)
        assert float(np.max(np.abs(ch_arr - expected))) == 0.0
    assert float(np.max(np.abs(m_b.snapshot - _arr_f32(snap_n, 200.5)))) == 0.0

    # Case 2: Diverging branch [c1..c4, c5_alt] failing at d=5 leaks 0/4 empty ancestors & never revives k5!
    assert ds.delete(k4) >= 1
    assert not ds.is_chain_intact(k4)
    assert k5 in pt._nodes and pt._detached_child_counts == {k4: 1}
    assert pt.has_snapshot(k5) is False

    inserted: list[str] = []
    parent = None
    for d in range(1, 5):
        k = pt.insert(parent=parent, tokens=chunks_6[d - 1], depth=d, chunk=_arr_f32(chunk_n, 30.0 + d))
        assert k is not None
        inserted.append(k)
        parent = k
    assert pt._nodes[k4].children == 0
    assert k5 not in pt._nodes
    assert pt.has_snapshot(k5) is False

    # Simulate failure at d=5 -> rollback_keys([k1..k4]) removes ALL 4 ancestors (0/4 leaked!).
    removed = pt.rollback_keys(inserted)
    assert removed == 4
    assert pt.node_count == 0
    assert pt.bytes_held == 0
    assert pt.has_snapshot(k5) is False
    _assert_tree_invariants(pt)
    ds.close()


def test_fs_r585_a1_orphan_prune_clears_pins_and_releases_payloads_before_ensure_room_cpu(
    tmp_path: Path,
) -> None:
    """Pinned orphaned RAM subtree must be pruned (releasing payloads & pins) BEFORE `_ensure_room`."""
    ct = 256
    toks_5 = _make_tokens(29, 5 * ct, offset=5)
    chunks_5 = _split_chunks(toks_5, ct)
    k1, k2, k3, k4, k5 = _chain_keys(chunks_5)

    released_chunks: list[str] = []

    class _TrackedChunk:
        def __init__(self, tag: str, nbytes: int) -> None:
            self.tag = tag
            self.nbytes = nbytes

        def release(self) -> None:
            released_chunks.append(self.tag)

    ds = PrefixDiskStore(tmp_path / "r585_pin_orphan", disk_byte_budget=2 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt = PrefixTree(chunk_tokens=ct, byte_budget=4096, max_pinned_ratio=0.50, disk_store=ds)
    ds.observe(k1, count=2)

    parent: str | None = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_5[d - 1], depth=d, chunk=_arr_u8(1024, d))
        assert parent is not None
    # Inserting k5 (1024B) spills k1..k4 to disk and evicts them from RAM.
    assert pt.insert(parent=k4, tokens=chunks_5[4], depth=5, chunk=_TrackedChunk("orphan_k5", 1024)) == k5
    assert k4 not in pt._nodes and k5 in pt._nodes
    # Pin orphaned k5 (1024B <= 2048B pin budget).
    assert pt.pin_key(k5, cache_control={"type": "ephemeral"}).admitted is True
    assert k1 in ds._pinned_sessions

    # Evict k4 from disk -> k5 is now an orphaned corpse holding a pin + 1024B of the 4096B budget!
    assert ds.delete(k4) >= 1
    assert not ds.is_chain_intact(k4)

    # Re-insert k1..k4 (4 * 1024B == 4096B == exact budget!). Without pre-_ensure_room orphan pruning,
    # pinned k5 would block k4 from fitting in the 4096B budget!
    parent = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_5[d - 1], depth=d, chunk=_arr_u8(1024, 50 + d))
        assert parent is not None
    assert "orphan_k5" in released_chunks
    assert k5 not in pt._nodes
    assert k5 not in pt.pinned_keys
    assert k1 not in ds._pinned_sessions
    assert pt._nodes[k4].children == 0
    _assert_tree_invariants(pt)
    ds.close()


# ---------------------------------------------------------------------------
# 2. `fs-zjxd` [J1], [J2], [J3]
# ---------------------------------------------------------------------------


def test_fs_zjxd_j1_pinned_ram_never_spill_evicted_deterministic_and_5000_step_fuzzer_cpu(
    tmp_path: Path,
) -> None:
    """[J1] `_spill_segment_unlocked(..., evict_from_ram=True)` never evicts SALT-pinned RAM prefixes."""
    ct = 256
    toks_5 = _make_tokens(37, 5 * ct, offset=13)
    chunks_5 = _split_chunks(toks_5, ct)
    k1, k2, k3, k4, k5 = _chain_keys(chunks_5)

    ds = PrefixDiskStore(
        tmp_path / "zjxd_j1_det",
        disk_byte_budget=8 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    # Pin budget = 50% of 8192 = 4096B. k1..k4 = 4 * 1024 = 4096B fits pin budget!
    pt = PrefixTree(chunk_tokens=ct, byte_budget=8192, max_pinned_ratio=0.50, disk_store=ds)
    parent: str | None = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_5[d - 1], depth=d, chunk=_arr_u8(1024, d))
        assert parent is not None
    assert pt.pin_key(k4, cache_control={"type": "ephemeral", "ttl": "1h"}).admitted is True
    assert k1 in ds._pinned_sessions

    # Attempt to insert an oversized child k5 (5120B; 4096 + 5120 > 8192) -> MUST NOT spill-evict pinned k1..k4!
    assert pt.insert(parent=k4, tokens=chunks_5[4], depth=5, chunk=_arr_u8(5120, 5)) is None
    for k in (k1, k2, k3, k4):
        assert k in pt._nodes, f"Pinned node {k} was spill-evicted from RAM!"
    assert k4 in pt.pinned_keys
    _assert_tree_invariants(pt)

    # Also test attach_snapshot spill-evict path with pinned parent k4 + unpinned child k5 (1024B) + huge snap (4096B).
    assert pt.insert(parent=k4, tokens=chunks_5[4], depth=5, chunk=_arr_u8(1024, 5)) == k5
    assert pt.attach_snapshot(k5, _arr_u8(4096, 55)) is False
    for k in (k1, k2, k3, k4):
        assert k in pt._nodes, f"Pinned ancestor {k} was spill-evicted during attach_snapshot!"
    _assert_tree_invariants(pt)
    ds.close()

    # Tight-budget 5,000-step randomized fuzzer verifying 0 pinned-RAM evictions and full tree invariants.
    now_box = [100.0]
    ds_fuzz = PrefixDiskStore(
        tmp_path / "zjxd_j1_fuzz",
        disk_byte_budget=256 * 1024,
        min_disk_tokens=1024,
        admission_min_hits=2,
        sighting_window=64,
    )
    pt_fuzz = PrefixTree(
        chunk_tokens=ct,
        byte_budget=12 * 1024,
        max_pinned_ratio=0.50,
        disk_store=ds_fuzz,
        now_fn=lambda: now_box[0],
    )
    rng = random.Random(20261216)
    n_roots = 8
    # Precompute 8 root token trees (depth up to 6) with shared prefixes & branches.
    root_seqs = [_split_chunks(_make_tokens(51 + r * 7, 6 * ct, offset=r * 19 + 3), ct) for r in range(n_roots)]
    alt_tail = [_split_chunks(_make_tokens(97 + r * 5, 2 * ct, offset=r * 23 + 7), ct) for r in range(n_roots)]
    known_keys: list[str] = []

    for step in range(5000):
        # Snapshot active pinned RAM closure BEFORE the step (using `_lock` directly, without pruning).
        with pt_fuzz._lock:
            before_pin_entries = set(pt_fuzz._pinned_entries.keys())
            before_pin_ancestors = {
                pk: set(pt_fuzz._ancestors(pk)) for pk in before_pin_entries if pk in pt_fuzz._nodes
            }

        op = rng.random()
        r = rng.randrange(n_roots)
        seq = root_seqs[r] if rng.random() < 0.75 else (root_seqs[r][:4] + alt_tail[r])
        if op < 0.35:
            # Insert a random prefix chain of length 1..6.
            max_d = rng.randint(1, len(seq))
            parent = None
            sid = f"s{r % 4}" if rng.random() < 0.4 else None
            for d in range(1, max_d + 1):
                sz = rng.choice((512, 1024, 1536, 2048))
                k = pt_fuzz.insert(parent=parent, tokens=seq[d - 1], depth=d, chunk=_arr_u8(sz, d), session_id=sid)
                if k is None:
                    break
                known_keys.append(k)
                parent = k
                if rng.random() < 0.35:
                    pt_fuzz.attach_snapshot(k, _arr_u8(rng.choice((256, 512, 1024, 2560)), 90 + d), session_id=sid)
        elif op < 0.55 and pt_fuzz._nodes:
            k = rng.choice(list(pt_fuzz._nodes.keys()))
            sid = f"s{r % 4}" if rng.random() < 0.5 else None
            pt_fuzz.pin_key(
                k,
                cache_control={"type": "ephemeral", "ttl": rng.choice(("5m", "1h"))},
                session_id=sid,
            )
        elif op < 0.65:
            flat = [t for ch in seq for t in ch]
            pt_fuzz.pin_tokens(flat, cache_control={"type": "ephemeral", "ttl": "5m"})
        elif op < 0.75 and pt_fuzz._pinned_entries:
            k = rng.choice(list(pt_fuzz._pinned_entries.keys()))
            pt_fuzz.unpin_key(k)
        elif op < 0.82:
            pt_fuzz.flush_to_disk()
        elif op < 0.88 and pt_fuzz._nodes:
            k = rng.choice(list(pt_fuzz._nodes.keys()))
            pt_fuzz.demote_snapshot_to_disk(k, session_tokens=4 * ct)
        elif op < 0.93:
            pt_fuzz.release_session(f"s{r % 4}", evict=rng.random() < 0.5)
        elif op < 0.97 and ds_fuzz._index:
            dk = rng.choice(list(ds_fuzz._index.keys()))
            ds_fuzz.delete(dk)
        else:
            now_box[0] += rng.choice((10.0, 305.0))

        # Verify ZERO pinned-RAM evictions (no ghost `_pinned_entries` and no RAM ancestor of any still-pinned
        # entry evicted from `_nodes`!).
        with pt_fuzz._lock:
            for pk in pt_fuzz._pinned_entries:
                assert pk in pt_fuzz._nodes, f"Step {step}: ghost _pinned_entries key {pk} evicted from RAM!"
            for pk, anc_set in before_pin_ancestors.items():
                if pk in pt_fuzz._pinned_entries:
                    for ak in anc_set:
                        assert ak in pt_fuzz._nodes, f"Step {step}: pinned RAM ancestor {ak} of {pk} evicted from RAM!"
        if step % 50 == 0 or step == 4999:
            _assert_tree_invariants(pt_fuzz)
            assert len(ds_fuzz._pinned_sessions) <= ds_fuzz.sighting_window

    _assert_tree_invariants(pt_fuzz)
    ds_fuzz.close()


def test_fs_zjxd_j2_pinned_sessions_bounded_cleared_and_get_snapshot_no_zombie_cpu(
    tmp_path: Path,
) -> None:
    """[J2] 2,000 rejected pre-pins stay bounded & clear on `clear()`; `get_snapshot` creates 0 zombie entries."""
    ct = 256
    window = 32
    ds = PrefixDiskStore(
        tmp_path / "zjxd_j2",
        disk_byte_budget=8 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        sighting_window=window,
    )
    pt = PrefixTree(chunk_tokens=ct, byte_budget=2048, max_pinned_ratio=0.50, disk_store=ds)

    # 1. 2,000 raw pre-pins (simulating crashed pre-generation pre-pins): `_pinned_sessions` MUST stay <= sighting_window.
    fkeys: list[str] = []
    for i in range(2000):
        toks = _make_tokens(101 + (i % 97), ct, offset=i * 31 + 1)
        fk = chain_key(ROOT_KEY, toks)
        fkeys.append(fk)
        pt.pin_session(fk, pinned=True)
        assert len(ds._pinned_sessions) <= window
    assert len(ds._pinned_sessions) == window
    # LRU order: oldest evicted, most recent kept.
    assert fkeys[0] not in ds._pinned_sessions
    assert fkeys[-1] in ds._pinned_sessions

    # 2. Rejected post-pin (`pin_tokens` on uncached prefix & `pin_key` exceeding pin budget) unpins `fkey`
    #    when no RAM pin holds `fkey`, without unpinning a shared `fkey` held by another active RAM pin.
    uncached_toks = _make_tokens(73, 4 * ct, offset=999)
    uncached_fk = chain_key(ROOT_KEY, uncached_toks[:ct])
    pt.pin_session(uncached_fk, pinned=True)
    assert uncached_fk in ds._pinned_sessions
    res_uncached = pt.pin_tokens(uncached_toks, cache_control={"type": "ephemeral"})
    assert res_uncached.admitted is False and res_uncached.reason == "prefix_not_cached"
    assert uncached_fk not in ds._pinned_sessions

    # Oversized chain rejected by `pin_key` unpins `fkey` immediately.
    big_toks = _make_tokens(79, ct, offset=1234)
    k_big = pt.insert(parent=None, tokens=big_toks, depth=1, chunk=_arr_u8(1536, 7))
    assert k_big is not None
    pt.pin_session(k_big, pinned=True)
    assert k_big in ds._pinned_sessions
    res_big = pt.pin_key(k_big, cache_control={"type": "ephemeral"})
    assert res_big.admitted is False and res_big.reason == "exceeds_pin_byte_budget"
    assert k_big not in ds._pinned_sessions

    # Shared fkey: active RAM pin on k_a protects ds._pinned_sessions even if oversized child k_b pin is rejected!
    pt.clear()
    sh_toks = _split_chunks(_make_tokens(83, 2 * ct, offset=77), ct)
    k_a = pt.insert(parent=None, tokens=sh_toks[0], depth=1, chunk=_arr_u8(512, 1))
    k_b = pt.insert(parent=k_a, tokens=sh_toks[1], depth=2, chunk=_arr_u8(1024, 2))
    assert k_a and k_b
    assert pt.pin_key(k_a, cache_control={"type": "ephemeral"}).admitted is True
    assert k_a in ds._pinned_sessions
    assert pt.pin_key(k_b, cache_control={"type": "ephemeral"}).admitted is False
    assert k_a in ds._pinned_sessions  # Still protected by active RAM pin on k_a!

    # 3. `ds.clear()` clears `_pinned_sessions` cleanly so admission_min_hits=2 is enforced again.
    pt.pin_session(fkeys[-1], pinned=True)
    assert len(ds._pinned_sessions) >= 1
    pt.clear()
    ds.clear()
    assert len(ds._pinned_sessions) == 0
    assert ds.is_admitted(first_chunk_key=fkeys[-1], total_tokens=1024, hits=1) is False

    # 4. `get_snapshot` membership guard: missing key & unindexed external `.pfxs` create 0 zombie `_snapshot_access`.
    missing_k = "a" * 64
    assert ds.get_snapshot(missing_k) is None
    assert missing_k not in ds._snapshot_access
    assert len(ds._snapshot_access) == 0

    # Write a real `.pfxs` in a second store sharing the same directory so `ds` has it on disk but NOT in `ds._snapshots`.
    ext_toks = _make_tokens(89, ct, offset=42)
    ext_k = chain_key(ROOT_KEY, ext_toks)
    ds_writer = PrefixDiskStore(tmp_path / "zjxd_j2", disk_byte_budget=8 << 20, min_disk_tokens=1024, pin_session=True)
    assert ds_writer.put_snapshot(
        chain_key=ext_k,
        first_chunk_key=ext_k,
        depth=4,
        chunk_tokens=ct,
        tokens=ext_toks,
        snapshot=_arr_f32(32, 3.25),
        payload_bytes=128,
        pin_session=True,
    ) is True
    ds_writer.close()

    assert ext_k not in ds._snapshots
    reloaded = ds.get_snapshot(ext_k, expected_depth=4, expected_tokens=ext_toks)
    assert reloaded is not None
    assert float(np.max(np.abs(reloaded - _arr_f32(32, 3.25)))) == 0.0
    assert ext_k not in ds._snapshot_access, "get_snapshot created zombie _snapshot_access entry for unindexed key!"
    assert set(ds._snapshot_access.keys()).issubset(set(ds._snapshots.keys()))
    ds.close()


def test_fs_zjxd_j3_attach_snapshot_after_flush_preserves_big_and_small_snapshots_cpu(
    tmp_path: Path,
) -> None:
    """[J3] `attach_snapshot` post-`flush_to_disk` persists `override_snapshot` & clears `spilled_descendant`."""
    ct = 256
    toks_a = _make_tokens(41, 4 * ct, offset=3)
    chunks_a = _split_chunks(toks_a, ct)
    keys_a = _chain_keys(chunks_a)
    k1_a, k4_a = keys_a[0], keys_a[-1]

    # Case 1: `big_snap` (exceeds RAM budget) attached after `flush_to_disk` -> persisted via `ds.put_snapshot(...)`.
    ds1 = PrefixDiskStore(tmp_path / "zjxd_j3_big", disk_byte_budget=8 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt1 = PrefixTree(chunk_tokens=ct, byte_budget=4096, disk_store=ds1)
    ds1.observe(k1_a, count=2)
    parent: str | None = None
    for d in range(1, 5):
        parent = pt1.insert(parent=parent, tokens=chunks_a[d - 1], depth=d, chunk=_arr_f32(256, float(d)))
        assert parent is not None
    assert pt1.flush_to_disk() == 1
    assert ds1.contains(k4_a) and not ds1.has_snapshot(k4_a)

    big_snap = _arr_f32(2048, 7.5)  # 8192B > 4096B RAM budget
    assert pt1.attach_snapshot(k4_a, big_snap) is True
    assert ds1.has_snapshot(k4_a) is True
    m1 = pt1.match(toks_a, needs_snapshot=True)
    assert m1.reused_tokens == 4 * ct
    assert float(np.max(np.abs(m1.snapshot - big_snap))) == 0.0
    _assert_tree_invariants(pt1)
    ds1.close()

    # Case 1b: If `ds.put_snapshot` fails (disk budget too tight for `big_snap`), `attach_snapshot` MUST return False
    #          and MUST NOT silently evict RAM while dropping `big_snap`!
    ds1b = PrefixDiskStore(tmp_path / "zjxd_j3_fail", disk_byte_budget=48 * 1024, min_disk_tokens=1024, admission_min_hits=2)
    pt1b = PrefixTree(chunk_tokens=ct, byte_budget=4096, disk_store=ds1b)
    ds1b.observe(k1_a, count=2)
    parent = None
    for d in range(1, 5):
        parent = pt1b.insert(parent=parent, tokens=chunks_a[d - 1], depth=d, chunk=_arr_f32(256, float(d)))
        assert parent is not None
    assert pt1b.flush_to_disk() == 1
    assert ds1b.contains(k4_a) and not ds1b.has_snapshot(k4_a)

    huge_snap = _arr_f32(32768, 9.25)  # 128 KiB > 48 KiB disk budget -> ds.put_snapshot fails!
    assert pt1b.attach_snapshot(k4_a, huge_snap) is False
    assert k4_a in pt1b._nodes
    assert not ds1b.has_snapshot(k4_a)
    _assert_tree_invariants(pt1b)
    ds1b.close()

    # Case 2: `small_snap` fits in RAM after `flush_to_disk` -> clears `spilled_descendant` so next RAM eviction
    #         persists `small_snap` to disk instead of dropping it!
    ds2 = PrefixDiskStore(tmp_path / "zjxd_j3_small", disk_byte_budget=8 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt2 = PrefixTree(chunk_tokens=ct, byte_budget=4608, disk_store=ds2)
    ds2.observe(k1_a, count=2)
    parent = None
    for d in range(1, 5):
        parent = pt2.insert(parent=parent, tokens=chunks_a[d - 1], depth=d, chunk=_arr_f32(256, float(d)))
        assert parent is not None
    assert pt2.flush_to_disk() == 1
    assert pt2._nodes[k4_a].spilled_descendant is True
    assert ds2.contains(k4_a) and not ds2.has_snapshot(k4_a)

    small_snap = _arr_f32(128, 4.75)  # 512B fits in 4608B budget (4096 + 512 == 4608)
    assert pt2.attach_snapshot(k4_a, small_snap) is True
    assert pt2._nodes[k4_a].spilled_descendant is False

    # Force RAM eviction of k4_a with unrelated roots (5 * 1024B > 4608B) -> MUST spill `small_snap` before pop!
    for i in range(5):
        pt2.insert(parent=None, tokens=_make_tokens(61 + i, ct, offset=300 + i), depth=1, chunk=_arr_u8(1024, i))
    assert k4_a not in pt2._nodes
    assert ds2.has_snapshot(k4_a) is True
    m2 = pt2.match(toks_a, needs_snapshot=True)
    assert m2.reused_tokens == 4 * ct
    assert float(np.max(np.abs(m2.snapshot - small_snap))) == 0.0
    _assert_tree_invariants(pt2)
    ds2.close()


# ---------------------------------------------------------------------------
# 3. `fs-zl7c` `prefix_disk.py` residual: `_stream_read_section`, `put`, `put_snapshot`
# ---------------------------------------------------------------------------


def test_fs_zl7c_stream_read_section_ki_releases_mvs_mmaps_threads_and_fds_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`KeyboardInterrupt` in `fut_io.result()`/`df.result()` leaks 0 anon mmaps, 0 `pfxd_*` threads, 0 FDs."""
    gc.collect()
    base_threads = _pfxd_thread_ids()
    base_fds = _open_fd_count()

    # Build a valid multi-window segment (> io_chunk_bytes = 32 KiB) so `_stream_read_section` enters 3-way pipeline.
    stage_sz = 32 * 1024
    store = PrefixDiskStore(
        tmp_path / "zl7c_stream",
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
        bf16_codec="none",
        snapshot_codec="none",
    )
    ct = 256
    toks = _split_chunks(_make_tokens(43, 4 * ct, offset=9), ct)
    keys = _chain_keys(toks)
    k1, k4 = keys[0], keys[-1]
    big_chunks = [np.full((4096,), float(i + 1), dtype=np.float32) for i in range(4)]  # 4 * 16 KiB = 64 KiB > 32 KiB
    big_snap = np.full((12288,), 2.5, dtype=np.float32)  # 48 KiB > 32 KiB
    assert store.put(
        chain_key=k4,
        parent_chain_key="root",
        first_chunk_key=k1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=ct,
        tokens=toks,
        chunks=big_chunks,
        snapshot=big_snap,
        payload_bytes=sum(c.nbytes for c in big_chunks) + big_snap.nbytes,
        pin_session=True,
    ) is True

    # Part A: `owns_pipeline=True` direct `_stream_read_section` with KeyboardInterrupt injected in `fut_io.result()`
    # inside `finally:` (after window-0 decode raises ValueError while window-1 `fut_io` is in flight!).
    path = store._entry_path(k4)
    fd = os.open(str(path), os.O_RDONLY)
    stage_direct = mmap.mmap(-1, stage_sz)
    created_stage2: list[mmap.mmap] = []
    created_pools: list[ThreadPoolExecutor] = []
    real_mmap = prefix_disk_mod.mmap.mmap
    real_tpe = prefix_disk_mod.ThreadPoolExecutor
    orig_decode = prefix_disk_mod._decode_window_blobs

    class _TrackingTPE(real_tpe):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            created_pools.append(self)

        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            fut = super().submit(fn, *args, **kwargs)
            if self._thread_name_prefix == "pfxd_io" and len(created_pools) >= 1:
                orig_res = fut.result
                call_n = [0]

                def _ki_on_finally_result(*r_args: Any, **r_kwargs: Any) -> Any:
                    call_n[0] += 1
                    res = orig_res(*r_args, **r_kwargs)
                    if getattr(self, "_inject_ki_next", False):
                        self._inject_ki_next = False
                        raise KeyboardInterrupt("synthetic-fut-io-finally-ki")
                    return res

                fut.result = _ki_on_finally_result  # type: ignore[method-assign]
            return fut

    def _tracking_mmap(*args: Any, **kwargs: Any) -> mmap.mmap:
        mm = real_mmap(*args, **kwargs)
        created_stage2.append(mm)
        return mm

    def _boom_decode(*args: Any, **kwargs: Any) -> Any:
        # Arm KeyboardInterrupt on the in-flight window-1 `fut_io.result()` called from `finally:`.
        for p in created_pools:
            if p._thread_name_prefix == "pfxd_io":
                p._inject_ki_next = True  # type: ignore[attr-defined]
        raise ValueError("synthetic-decode-boom")

    held_exc_direct: BaseException | None = None
    try:
        meta, hdr, (chunks_off, chunks_len, _snap_off, _snap_len, chunks_crc, _snap_crc) = (
            store._read_header_from_fd(fd, path, stage=stage_direct)
        )
        assert meta.chain_key == k4
        with monkeypatch.context() as mp:
            mp.setattr(prefix_disk_mod.mmap, "mmap", _tracking_mmap)
            mp.setattr(prefix_disk_mod, "ThreadPoolExecutor", _TrackingTPE)
            mp.setattr(prefix_disk_mod, "_decode_window_blobs", _boom_decode)
            try:
                _stream_read_section(
                    fd,
                    chunks_off,
                    chunks_len,
                    chunks_crc,
                    hdr["chunks_schema"],
                    stage_direct,
                    stage_sz,
                    [],
                    {},
                    pipeline_slot=None,  # owns_pipeline=True
                )
            except KeyboardInterrupt as exc:
                held_exc_direct = exc
        assert held_exc_direct is not None and "synthetic-fut-io-finally-ki" in str(held_exc_direct)
        assert len(created_stage2) == 1 and created_stage2[0].closed, "stage2 anon mmap leaked on KI!"
        assert len(created_pools) == 2
        assert all(getattr(p, "_shutdown", False) for p in created_pools), "Executors leaked on KI!"
        assert _pfxd_thread_ids() == base_threads, "pfxd_* worker threads leaked on KI!"
    finally:
        os.close(fd)
        stage_direct.close()
        held_exc_direct = None

    # Part B: Pooled `store.get()` with KeyboardInterrupt inside `df.result()` in `finally:`, holding
    #         the exception frame across `store.close()` -> BOTH stage & stage2 mmaps MUST be closed (0 BufferError)!
    # Warm the pool slot once via a clean read so we can capture direct refs to `stage` and `stage2`.
    loaded_ok = store.get(k4)
    assert loaded_ok is not None
    assert len(store._io_pool_state.idle) == 1
    slot = store._io_pool_state.idle[0]
    assert slot.stage is not None and slot.stage2 is not None and slot.crc_pool is not None
    stage_ref = slot.stage
    stage2_ref = slot.stage2

    orig_crc_submit = slot.crc_pool.submit

    def _ki_crc_submit(fn: Any, *args: Any, **kwargs: Any) -> Any:
        fut = orig_crc_submit(fn, *args, **kwargs)
        orig_r = fut.result

        def _ki_df_result(*ra: Any, **rk: Any) -> Any:
            orig_r(*ra, **rk)
            raise KeyboardInterrupt("synthetic-df-finally-ki")

        fut.result = _ki_df_result  # type: ignore[method-assign]
        return fut

    held_exc_pooled: BaseException | None = None
    with monkeypatch.context() as mp:
        mp.setattr(slot.crc_pool, "submit", _ki_crc_submit)
        mp.setattr(prefix_disk_mod, "_decode_window_blobs", lambda *_a, **_k: (_ for _ in ()).throw(ValueError("boom")))
        try:
            store.get(k4)
        except KeyboardInterrupt as exc:
            held_exc_pooled = exc

    assert held_exc_pooled is not None and "synthetic-df-finally-ki" in str(held_exc_pooled)
    # Hold `held_exc_pooled` (and its traceback frame!) across `store.close()`.
    store.close()
    assert stage_ref.closed, "Pooled stage mmap stayed open past store.close() (exported mv BufferError)!"
    assert stage2_ref.closed, "Pooled stage2 mmap stayed open past store.close() (exported mv BufferError)!"
    assert _pfxd_thread_ids() == base_threads
    held_exc_pooled = None

    gc.collect()
    if base_fds is not None:
        assert _open_fd_count() == base_fds


def test_fs_zl7c_put_and_put_snapshot_ki_unlinks_tmp_files_and_closes_fds_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`KeyboardInterrupt` mid-write in `put()` & `put_snapshot()` leaves 0 `.tmp.*` files and 0 leaked FDs."""
    gc.collect()
    base_fds = _open_fd_count()

    cache_dir = tmp_path / "zl7c_tmp_cleanup"
    store = PrefixDiskStore(
        cache_dir,
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        bf16_codec="none",
        snapshot_codec="none",
    )
    ct = 256
    toks = _split_chunks(_make_tokens(47, 4 * ct, offset=15), ct)
    keys = _chain_keys(toks)
    k1, k4 = keys[0], keys[-1]
    chunks = [_arr_f32(1024, float(i)) for i in range(4)]
    snap = _arr_f32(512, 8.25)

    def _ki_stream_write(*_args: Any, **_kwargs: Any) -> Any:
        raise KeyboardInterrupt("synthetic-write-ki")

    with monkeypatch.context() as mp:
        mp.setattr(prefix_disk_mod, "_stream_write_section", _ki_stream_write)
        with pytest.raises(KeyboardInterrupt, match="synthetic-write-ki"):
            store.put(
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
        assert [p.name for p in cache_dir.iterdir() if p.name.startswith(".tmp.")] == []

        with pytest.raises(KeyboardInterrupt, match="synthetic-write-ki"):
            store.put_snapshot(
                chain_key=k4,
                first_chunk_key=k1,
                depth=4,
                chunk_tokens=ct,
                tokens=toks[-1],
                snapshot=snap,
                payload_bytes=snap.nbytes,
                pin_session=True,
            )
        assert [p.name for p in cache_dir.iterdir() if p.name.startswith(".tmp.")] == []

    store.close()
    gc.collect()
    if base_fds is not None:
        assert _open_fd_count() == base_fds


# ---------------------------------------------------------------------------
# 4. `fs-r585` Part C1 + `fs-zl7c` Part C: `FastGptOssModel.forward_b1()` & `close()`
# ---------------------------------------------------------------------------

_NP_RAW_DTYPES: dict[str, Any] = {
    "bfloat16": np.uint16,
    "float16": np.uint16,
    "uint32": np.uint32,
    "int8": np.int8,
    "uint8": np.uint8,
}
_MX_DTYPES: dict[str, Any] = {
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
    "uint32": mx.uint32,
    "int8": mx.int8,
    "uint8": mx.uint8,
}


def _arr_to_raw_u8(arr: mx.array, dtype_name: str) -> np.ndarray:
    mx.eval(arr)  # guard: allow-eval
    if dtype_name in ("bfloat16", "float16"):
        return np.ascontiguousarray(np.asarray(arr.view(mx.uint16))).view(np.uint8).reshape(-1)
    return np.ascontiguousarray(np.asarray(arr)).view(np.uint8).reshape(-1)


def _raw_u8_to_arr(raw: np.ndarray, shape: tuple[int, ...], dtype_name: str) -> mx.array:
    arr_np = raw.view(_NP_RAW_DTYPES[dtype_name]).reshape(shape).copy()
    if dtype_name in ("bfloat16", "float16"):
        return mx.array(arr_np, dtype=mx.uint16).view(_MX_DTYPES[dtype_name])
    return mx.array(arr_np, dtype=_MX_DTYPES[dtype_name])


class _BhtdSparseMockBackend:
    """Pure-CPU placement-sparse simulator supporting `QuantizedKVCache` (`b_h_t_d`) & page-accounting checks."""

    def __init__(self, *, page_size_bytes: int = 4096) -> None:
        self._page_size_bytes = int(page_size_bytes)
        self._next_ctx = 1
        self._ctxs: dict[int, dict[str, Any]] = {}
        self._arr_to_buf: dict[int, tuple[int, int]] = {}
        self._keep_arrays: dict[int, mx.array] = {}
        self.fail_on_map_call: int | None = None
        self.fail_exc_cls: type[BaseException] = MemoryError
        self.map_calls: int = 0

    def create_ctx(self, max_phys_pages: int, slab_pages: int = DEFAULT_SLAB_PAGES) -> int:
        cid = self._next_ctx
        self._next_ctx += 1
        sp = max(1, min(int(slab_pages), max(1, int(max_phys_pages))))
        self._ctxs[cid] = {
            "max_phys_pages": int(max_phys_pages),
            "slab_pages": sp,
            "allocated_slabs": set(),
            "phys_mem": np.zeros((max(1, int(max_phys_pages)), self._page_size_bytes), dtype=np.uint8),
            "vbufs": {},
            "next_buf": 0,
            "destroyed": False,
        }
        return cid

    def destroy_ctx(self, ctx_ptr: int) -> None:
        c = self._ctxs[ctx_ptr]
        c["destroyed"] = True
        c["allocated_slabs"].clear()
        for vb in c["vbufs"].values():
            aid = vb.get("arr_id")
            if aid is not None:
                self._arr_to_buf.pop(aid, None)
                self._keep_arrays.pop(aid, None)
        c["vbufs"].clear()

    destroy_ctx_nosync = destroy_ctx

    def supports_placement_sparse(self, _ctx_ptr: int) -> bool:
        return True

    def same_as_default_device(self, _ctx_ptr: int) -> bool:
        return True

    def page_size_bytes(self, _ctx_ptr: int) -> int:
        return self._page_size_bytes

    def allocated_slab_count(self, ctx_ptr: int) -> int:
        return len(self._ctxs[ctx_ptr]["allocated_slabs"])

    def heap_size_bytes(self, ctx_ptr: int) -> int:
        c = self._ctxs[ctx_ptr]
        sp = c["slab_pages"]
        return sum(min(sp, max(0, c["max_phys_pages"] - s * sp)) for s in c["allocated_slabs"]) * self._page_size_bytes

    def release_slab(self, ctx_ptr: int, slab_id: int, _sync: bool) -> None:
        self._ctxs[ctx_ptr]["allocated_slabs"].discard(int(slab_id))

    def sweep_reclaims(self, _ctx_ptr: int, _sync: bool) -> int:
        return 0

    def alloc_virtual_buffer(self, ctx_ptr: int, n_pages: int) -> tuple[int, int, int]:
        c = self._ctxs[ctx_ptr]
        bid = c["next_buf"]
        c["next_buf"] += 1
        c["vbufs"][bid] = {"n_pages": int(n_pages), "v2p": {}, "shape": None, "dtype_name": None, "arr_id": None}
        return bid, 0, 0x500000 + bid * 0x1000

    def release_virtual_buffer(self, ctx_ptr: int, buf_id: int) -> None:
        vb = self._ctxs[ctx_ptr]["vbufs"].pop(int(buf_id), None)
        if vb is not None and vb.get("arr_id") is not None:
            self._arr_to_buf.pop(vb["arr_id"], None)
            self._keep_arrays.pop(vb["arr_id"], None)

    def _materialize_vbuf(self, ctx_ptr: int, buf_id: int) -> mx.array:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        raw = np.zeros((vb["n_pages"], self._page_size_bytes), dtype=np.uint8)
        for vp, pp in vb["v2p"].items():
            raw[vp] = c["phys_mem"][pp]
        shape = vb["shape"]
        dname = vb["dtype_name"]
        n_bytes = int(np.prod(shape)) * np.dtype(_NP_RAW_DTYPES[dname]).itemsize
        arr = _raw_u8_to_arr(raw.reshape(-1)[:n_bytes], shape, dname)
        old_id = vb.get("arr_id")
        if old_id is not None:
            self._arr_to_buf.pop(old_id, None)
            self._keep_arrays.pop(old_id, None)
        nid = id(arr)
        vb["arr_id"] = nid
        self._arr_to_buf[nid] = (ctx_ptr, int(buf_id))
        self._keep_arrays[nid] = arr
        return arr

    def map_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], pp: Sequence[int], _sync_mode: int) -> None:
        self.map_calls += 1
        if self.fail_on_map_call is not None and self.map_calls == self.fail_on_map_call:
            raise self.fail_exc_cls(f"Injected sparse map failure #{self.map_calls}")
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][int(buf_id)]
        sp = c["slab_pages"]
        for v, p in zip(vp, pp):
            vb["v2p"][int(v)] = int(p)
            c["allocated_slabs"].add(int(p) // sp)

    def unmap_pages(self, ctx_ptr: int, buf_id: int, vp: Sequence[int], _sync_mode: int) -> None:
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        for v in vp:
            vb["v2p"].pop(int(v), None)

    def begin_unmap_fence(self, _ctx_ptr: int) -> None:
        pass

    def commit_map_fence(self, _ctx_ptr: int) -> None:
        pass

    def wrap_sparse_buffer(self, ctx_ptr: int, buf_id: int, shape: Sequence[int], dtype_name: str) -> mx.array:
        vb = self._ctxs[ctx_ptr]["vbufs"][int(buf_id)]
        vb["shape"] = tuple(int(x) for x in shape)
        vb["dtype_name"] = str(dtype_name)
        return self._materialize_vbuf(ctx_ptr, int(buf_id))

    def zero_pages(
        self, k_dst: mx.array, v_dst: mx.array | None, vpages: Sequence[int], _ps: int, *, single_buffer: bool = False
    ) -> tuple[mx.array, mx.array | None]:
        for buf in (k_dst,) if (single_buffer or v_dst is None) else (k_dst, v_dst):
            ctx_ptr, bid = self._arr_to_buf[id(buf)]
            c = self._ctxs[ctx_ptr]
            vb = c["vbufs"][bid]
            for vp in vpages:
                c["phys_mem"][vb["v2p"][int(vp)]].fill(0)
        k_ctx, k_bid = self._arr_to_buf[id(k_dst)]
        k_out = self._materialize_vbuf(k_ctx, k_bid)
        if single_buffer or v_dst is None:
            return k_out, None
        v_ctx, v_bid = self._arr_to_buf[id(v_dst)]
        return k_out, self._materialize_vbuf(v_ctx, v_bid)

    def _write_bytes(self, ctx_ptr: int, bid: int, byte_off: int, data: np.ndarray) -> None:
        c = self._ctxs[ctx_ptr]
        vb = c["vbufs"][bid]
        ps = self._page_size_bytes
        pos, rem, cur = 0, data.size, byte_off
        while rem > 0:
            vp, in_p = divmod(cur, ps)
            take = min(rem, ps - in_p)
            c["phys_mem"][vb["v2p"][vp], in_p : in_p + take] = data[pos : pos + take]
            pos += take
            cur += take
            rem -= take

    def _scatter_one(
        self, buf: mx.array, src: mx.array, sids: Sequence[int], p0s: Sequence[int], vlens: Sequence[int] | None, *, dst_is_bhtd: bool
    ) -> mx.array:
        ctx_ptr, bid = self._arr_to_buf[id(buf)]
        vb = self._ctxs[ctx_ptr]["vbufs"][bid]
        dname = vb["dtype_name"]
        elem_sz = np.dtype(_NP_RAW_DTYPES[dname]).itemsize
        src_u8 = _arr_to_raw_u8(src, dname)
        assert dst_is_bhtd
        _, h_kv, cap, d = vb["shape"]
        b_act, sh, s_len, sd = map(int, src.shape)
        assert sh == h_kv and sd == d
        src_4d = src_u8.reshape(b_act, h_kv, s_len, d * elem_sz)
        row_b = d * elem_sz
        head_b = cap * row_b
        slot_b = h_kv * head_b
        for r, (sid, p0) in enumerate(zip(sids, p0s)):
            vl = s_len if vlens is None else min(s_len, max(0, int(vlens[r])))
            if vl <= 0:
                continue
            for h in range(h_kv):
                off = int(sid) * slot_b + h * head_b + int(p0) * row_b
                self._write_bytes(ctx_ptr, bid, off, src_4d[r, h, :vl].reshape(-1))
        return self._materialize_vbuf(ctx_ptr, bid)

    def scatter_prefill(
        self, k_dst: Any, v_dst: Any, k_src: Any, v_src: Any, slot_ids: Any, start_pos: int, valid_lens: Any = None,
        *, src_is_bthd: bool = False, dst_is_bhtd: bool = False, single_buffer: bool = False,
    ) -> tuple[Any, Any]:
        del src_is_bthd
        sids = [int(x) for x in (slot_ids.tolist() if hasattr(slot_ids, "tolist") else list(slot_ids))]
        vlens = None if valid_lens is None else [int(x) for x in (valid_lens.tolist() if hasattr(valid_lens, "tolist") else list(valid_lens))]
        k_out = self._scatter_one(k_dst, k_src, sids, [int(start_pos)] * len(sids), vlens, dst_is_bhtd=dst_is_bhtd)
        if single_buffer or v_dst is None:
            return k_out, None
        v_out = self._scatter_one(v_dst, v_src, sids, [int(start_pos)] * len(sids), vlens, dst_is_bhtd=dst_is_bhtd)
        return k_out, v_out


def _make_stub_gpt_oss_model(
    n_layers: int = 4,
    *,
    n_kv: int = 2,
    hd: int = 64,
    chunk_size: int = 128,
    fail_chunk_idx: int | None = None,
    fail_exc: BaseException | None = None,
) -> FastGptOssModel:
    model = FastGptOssModel.__new__(FastGptOssModel)
    model.n_kv = n_kv
    model.hd = hd
    model._resolve_prefill_chunk = lambda _l, prefill_chunk_size=None: int(prefill_chunk_size or chunk_size)  # type: ignore[method-assign]
    call_idx = [0]

    def _fake_single_chunk(
        tokens: Any, cache: list[dict[str, Any]], *, last_only: bool = True, skip_lm_head: bool = False
    ) -> Any:
        ci = call_idx[0]
        call_idx[0] += 1
        if fail_chunk_idx is not None and ci == fail_chunk_idx:
            raise (fail_exc if fail_exc is not None else RuntimeError("synthetic-chunk-boom"))
        s_len = int(tokens.shape[1])
        for li, lc in enumerate(cache):
            qc = lc["qcache"]
            val = float(ci * 10 + li + 1) * 0.05
            k = mx.full((1, n_kv, s_len, hd), val, dtype=mx.bfloat16)
            v = mx.full((1, n_kv, s_len, hd), val * 0.5, dtype=mx.bfloat16)
            qc.write(k, v)
            lc["pos"] = int(qc.offset)
        if skip_lm_head:
            return None
        return mx.zeros((1, 1 if last_only else s_len, 8), dtype=mx.float16)

    model._forward_b1_single_chunk = _fake_single_chunk  # type: ignore[method-assign]
    return model


def test_fs_r585_c1_gpt_oss_forward_b1_forward_error_discards_without_partial_seal_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-prefill forward `RuntimeError` / `KeyboardInterrupt` discards deferred staging with 0 partial seals."""
    monkeypatch.setattr("fast_shared.kv_quant.should_defer_seal_bf16_kv", lambda _b: True)
    backend = _BhtdSparseMockBackend(page_size_bytes=4096)
    with SparseKvPagePool(max_phys_pages=128, slab_pages=32, page_size_bytes=4096, backend=backend) as pool:
        for exc_to_raise in (RuntimeError("chunk1-forward-boom"), KeyboardInterrupt("chunk1-forward-ki")):
            cache = [
                {
                    "is_full": True,
                    "pos": 0,
                    "qcache": QuantizedKVCache(
                        step=64,
                        bits=4,
                        group_size=64,
                        use_quarot=False,
                        bf16_window=True,
                        n_sinks=8,
                        n_hot=32,
                        page_size=16,
                        sparse_pool=pool,
                        sparse_capacity=512,
                    ),
                }
                for _ in range(4)
            ]
            # Even if Layer-1 seal_deferred_prefill WOULD raise MemoryError, it MUST NEVER be called on forward error!
            orig_seal = cache[1]["qcache"].seal_deferred_prefill

            def _forbidden_seal(*_a: Any, **_k: Any) -> int:
                raise MemoryError("must-not-mask-forward-error")

            cache[1]["qcache"].seal_deferred_prefill = _forbidden_seal  # type: ignore[method-assign]
            model = _make_stub_gpt_oss_model(4, chunk_size=128, fail_chunk_idx=1, fail_exc=exc_to_raise)
            toks = mx.zeros((1, 256), dtype=mx.int32)

            with pytest.raises(type(exc_to_raise), match=str(exc_to_raise)):
                model.forward_b1(toks, cache, last_only=True, prefill_chunk_size=128)

            assert pool.allocated_phys_pages == 0, "Forward failure leaked sparse pages!"
            for lc in cache:
                qc = lc["qcache"]
                assert qc.defer_seal_active is False, "Layer stuck defer_seal_active=True!"
                assert qc._defer_k is None and qc._defer_v is None, "BF16 staging buffer leaked!"
                assert qc.n_sealed == 0 and qc.offset == 0 and lc["pos"] == 0, "Partial seal committed!"
            cache[1]["qcache"].seal_deferred_prefill = orig_seal  # type: ignore[method-assign]


@pytest.mark.parametrize("prepopulate", [False, True])
@pytest.mark.parametrize("exc_cls", [MemoryError, KeyboardInterrupt])
def test_fs_r585_c1_gpt_oss_forward_b1_layer2_seal_oom_atomic_rollback_cpu(
    monkeypatch: pytest.MonkeyPatch,
    prepopulate: bool,
    exc_cls: type[BaseException],
) -> None:
    """Layer-2 seal `MemoryError`/`KeyboardInterrupt` rolls back ALL 4 sparse layers atomically (0 leaks, 0 split-brain)."""
    monkeypatch.setattr("fast_shared.kv_quant.should_defer_seal_bf16_kv", lambda _b: True)
    backend = _BhtdSparseMockBackend(page_size_bytes=4096)
    with SparseKvPagePool(max_phys_pages=256, slab_pages=32, page_size_bytes=4096, backend=backend) as pool:
        cache = [
            {
                "is_full": True,
                "pos": 0,
                "qcache": QuantizedKVCache(
                    step=64,
                    bits=4,
                    group_size=64,
                    use_quarot=False,
                    bf16_window=True,
                    n_sinks=8,
                    n_hot=32,
                    page_size=16,
                    sparse_pool=pool,
                    sparse_capacity=512,
                ),
            }
            for _ in range(4)
        ]

        hot_refs: list[tuple[np.ndarray, np.ndarray] | None] = [None] * 4
        if prepopulate:
            # Pre-populate 104 tokens -> sink=8, n_sealed=64, hot_len=32, offset=104 (with live sparse pages!).
            for li, lc in enumerate(cache):
                qc = lc["qcache"]
                k0 = mx.full((1, 2, 104, 64), float(li + 1) * 0.25, dtype=mx.bfloat16)
                v0 = mx.full((1, 2, 104, 64), float(li + 1) * 0.125, dtype=mx.bfloat16)
                qc.write(k0, v0)
                lc["pos"] = int(qc.offset)
                assert qc.n_sealed == 64 and qc.hot_len == 32 and qc.sink_len == 8
                mx.eval(qc.k_hot, qc.v_hot)  # guard: allow-eval
                hot_refs[li] = (
                    np.array(qc.k_hot[:, :, :32, :].astype(mx.float32)),
                    np.array(qc.v_hot[:, :, :32, :].astype(mx.float32)),
                )

        baseline_pages = pool.allocated_phys_pages
        expected_sealed = [int(lc["qcache"].n_sealed) for lc in cache]
        expected_off = [int(lc["qcache"].offset) for lc in cache]
        expected_hot = [int(lc["qcache"].hot_len) for lc in cache]
        expected_sink = [int(lc["qcache"].sink_len) for lc in cache]

        # Let Layers 0 & 1 seal fully, then fail Layer 2's seal with `exc_cls`!
        orig_l2_seal = cache[2]["qcache"].seal_deferred_prefill

        def _fail_l2_seal(*args: Any, **kwargs: Any) -> int:
            raise exc_cls("layer2-seal-boom")

        cache[2]["qcache"].seal_deferred_prefill = _fail_l2_seal  # type: ignore[method-assign]
        model = _make_stub_gpt_oss_model(4, chunk_size=128)
        toks = mx.zeros((1, 256), dtype=mx.int32)

        with pytest.raises(exc_cls, match="layer2-seal-boom"):
            model.forward_b1(toks, cache, last_only=True, prefill_chunk_size=128)

        cache[2]["qcache"].seal_deferred_prefill = orig_l2_seal  # type: ignore[method-assign]

        # 0 leaked physical sparse pages, 0 split-brain across all 4 layers, 0 stuck defer_seal_active, 0 staging leak!
        assert pool.allocated_phys_pages == baseline_pages, (
            f"Leaked {pool.allocated_phys_pages - baseline_pages} sparse pages on Layer-2 {exc_cls.__name__}!"
        )
        assert [int(lc["qcache"].n_sealed) for lc in cache] == expected_sealed
        assert [int(lc["qcache"].offset) for lc in cache] == expected_off
        assert [int(lc["qcache"].hot_len) for lc in cache] == expected_hot
        assert [int(lc["qcache"].sink_len) for lc in cache] == expected_sink
        assert [int(lc["pos"]) for lc in cache] == expected_off
        for li, lc in enumerate(cache):
            qc = lc["qcache"]
            assert qc.defer_seal_active is False
            assert qc._defer_k is None and qc._defer_v is None
            if not prepopulate:
                assert qc._sparse is None and qc.k_w is None
            else:
                assert qc._sparse is not None
                assert hot_refs[li] is not None
                mx.eval(qc.k_hot, qc.v_hot)  # guard: allow-eval
                assert np.allclose(np.array(qc.k_hot[:, :, :32, :].astype(mx.float32)), hot_refs[li][0], atol=0.0)
                assert np.allclose(np.array(qc.v_hot[:, :, :32, :].astype(mx.float32)), hot_refs[li][1], atol=0.0)
        for lc in cache:
            lc["qcache"].close()
        assert pool.allocated_phys_pages == 0


def test_fs_zl7c_gpt_oss_model_close_base_exception_safe_cpu() -> None:
    """`FastGptOssModel.close()` runs every teardown callback even on `KeyboardInterrupt` (dict & duck-typed cold head)."""
    for dict_cold in (True, False):
        events: list[str] = []

        class _Closable:
            def __init__(self, name: str, *, raise_ki: bool = False) -> None:
                self.name = name
                self.raise_ki = raise_ki
                self.closed = False

            def close(self) -> None:
                events.append(self.name)
                self.closed = True
                if self.raise_ki:
                    raise KeyboardInterrupt(f"ki-in-{self.name}")

        m = FastGptOssModel.__new__(FastGptOssModel)
        cold_obj = _Closable("cold_head", raise_ki=True)
        emb_obj = _Closable("mmap_embed")
        pool_obj = _Closable("offload_pool")
        m._cold_lm_head = {"cold_head": cold_obj} if dict_cold else cold_obj  # type: ignore[assignment]
        m._mmap_embed = emb_obj
        m._expert_offload_pool = pool_obj  # type: ignore[attr-defined]
        m._nax_params_cache = {(1, 2): "cached"}
        m._last_hf_2d = "stale_hf"
        m._mpp_state = SimpleNamespace(clear=lambda: events.append("mpp_clear"))

        with pytest.raises(KeyboardInterrupt, match="ki-in-cold_head"):
            m.close()

        assert cold_obj.closed is True
        assert emb_obj.closed is True
        assert pool_obj.closed is True
        assert "mpp_clear" in events
        assert m._cold_lm_head is None
        assert m._mmap_embed is None
        assert m._expert_offload_pool is None  # type: ignore[attr-defined]
        assert m._nax_params_cache == {}
        assert m._last_hf_2d is None

        # Second close must NOT double-close any resource handle.
        m.close()
        assert events.count("cold_head") == 1
        assert events.count("mmap_embed") == 1
        assert events.count("offload_pool") == 1

    # Also verify KI inside `clear_mpp_packed_weights()` STILL closes `_cold_lm_head` & `_mmap_embed`!
    events2: list[str] = []
    m2 = FastGptOssModel.__new__(FastGptOssModel)

    def _ki_mpp() -> None:
        events2.append("mpp_ki")
        raise KeyboardInterrupt("ki-in-mpp")

    m2.clear_mpp_packed_weights = _ki_mpp  # type: ignore[attr-defined]
    m2._cold_lm_head = SimpleNamespace(close=lambda: events2.append("cold_closed"))  # type: ignore[assignment]
    m2._mmap_embed = SimpleNamespace(close=lambda: events2.append("emb_closed"))
    try:
        with pytest.raises(KeyboardInterrupt, match="ki-in-mpp"):
            m2.close()
        assert events2 == ["mpp_ki", "cold_closed", "emb_closed"]
        assert m2._cold_lm_head is None and m2._mmap_embed is None
    finally:
        delattr(m2, "clear_mpp_packed_weights")


# ---------------------------------------------------------------------------
# 5. `fs-r585` Part C2: `GenRM` & `Kev` PrefixTree publish rollback
# ---------------------------------------------------------------------------


class _NumpyMx:
    int32 = np.int32
    float32 = np.float32
    bfloat16 = np.float32

    @staticmethod
    def array(x: Any, dtype: Any = None) -> np.ndarray:
        return np.array(x, dtype=dtype)

    @staticmethod
    def arange(n: int, dtype: Any = None) -> np.ndarray:
        return np.arange(n, dtype=dtype)

    @staticmethod
    def zeros(shape: tuple[int, ...], dtype: Any = None) -> np.ndarray:
        return np.zeros(shape, dtype=dtype)

    @staticmethod
    def where(cond: Any, a: Any, b: Any) -> np.ndarray:
        return np.where(cond, a, b)

    @staticmethod
    def maximum(a: Any, b: Any) -> np.ndarray:
        return np.maximum(a, b)

    @staticmethod
    def contiguous(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr).copy()

    @staticmethod
    def concatenate(seq: Sequence[np.ndarray], axis: int = 0) -> np.ndarray:
        return np.concatenate(list(seq), axis=axis)

    @staticmethod
    def eval(*_args: Any) -> None:
        return None

    @staticmethod
    def clear_cache() -> None:
        return None

    @staticmethod
    def get_cache_memory() -> int:
        return 0


class _FakeDeltaCache:
    def __init__(self) -> None:
        self.conv_state: np.ndarray | None = None
        self.rec_state: np.ndarray | None = None


class _FakeFullCache:
    def __init__(self) -> None:
        self.keys: np.ndarray | None = None
        self.values: np.ndarray | None = None
        self.offset: int = 0


def test_fs_r585_c2a_genrm_preserves_preexisting_k1_and_rolls_back_on_ki_cpu() -> None:
    """GenRM holds `prefix_tree._lock`, preserves pre-existing unsnapshotted `k1`, and rolls back on `KI`."""
    mx_np = _NumpyMx()
    ct = 4
    seq = [1, 2, 3, 4, 5, 6, 7, 8, 9]  # 2 full chunks + 1 trailing token

    class _FakeGenRMModel:
        def __init__(self) -> None:
            self.forward_lock_depths: list[int] = []
            self.spy_lock_ref: Any = None

        def forward_hidden(self, ids_arr: np.ndarray, cache: Sequence[Any], **_kw: Any) -> np.ndarray:
            if self.spy_lock_ref is not None:
                self.forward_lock_depths.append(int(self.spy_lock_ref.depth))
            bsz, s_len = ids_arr.shape
            k_new = np.ones((bsz, 1, s_len, 4), dtype=np.float32)
            v_new = np.ones((bsz, 1, s_len, 4), dtype=np.float32)
            kv = cache[1]
            kv.keys = k_new if kv.keys is None else np.concatenate([kv.keys, k_new], axis=2)
            kv.values = v_new if kv.values is None else np.concatenate([kv.values, v_new], axis=2)
            kv.offset += s_len
            gdn = cache[0]
            gdn.conv_state = np.ones((bsz, 1, 4), dtype=np.float32)
            gdn.rec_state = np.ones((bsz, 1, 4, 4), dtype=np.float32)
            return np.zeros((bsz, s_len, 4), dtype=np.float32)

    fake_model = _FakeGenRMModel()
    engine = SimpleNamespace(model=fake_model)

    # 1. Pre-existing unsnapshotted `k1` MUST NOT be deleted when `attach_snapshot` returns False!
    #    Chunk payload = 2 * (1*1*4*4*4B) = 128B; snapshot = 16B + 64B = 80B.
    #    Set byte_budget = 160B so k1 (128B) fits, but k1 + snap (208B) fails attach_snapshot!
    pt1 = PrefixTree(chunk_tokens=ct, byte_budget=160)
    pre_chunk = (np.ones((1, 1, 4, 4), dtype=np.float32), np.ones((1, 1, 4, 4), dtype=np.float32))
    k1_pre = pt1.insert(parent=None, tokens=seq[:ct], depth=1, chunk=pre_chunk)
    assert k1_pre is not None and not pt1.has_snapshot(k1_pre)

    # Track lock acquisition during insert/attach_snapshot AND verify lock is NOT held during forward_hidden.
    lock_held_on_attach: list[bool] = []
    orig_attach = pt1.attach_snapshot

    def _spy_attach(*args: Any, **kwargs: Any) -> bool:
        lock_held_on_attach.append(spy_lock.depth > 0)
        return orig_attach(*args, **kwargs)

    class _SpyLock:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.depth = 0

        def __enter__(self) -> bool:
            self._inner.__enter__()
            self.depth += 1
            return True

        def __exit__(self, *args: Any) -> Any:
            self.depth -= 1
            return self._inner.__exit__(*args)

    spy_lock = _SpyLock(pt1._lock)
    fake_model.spy_lock_ref = spy_lock
    pt1._lock = spy_lock  # type: ignore[assignment]
    pt1.attach_snapshot = _spy_attach  # type: ignore[method-assign]

    cache1 = [_FakeDeltaCache(), _FakeFullCache()]
    _prefill_single_with_prefix_tree(
        engine, mx_np, cache1, seq, prefix_tree=pt1, compress_gdn_prefix_int8=False, prefix_profile="interactive"
    )
    assert fake_model.forward_lock_depths and all(d == 0 for d in fake_model.forward_lock_depths), (
        f"GenRM held prefix_tree._lock during forward_hidden: {fake_model.forward_lock_depths}"
    )
    assert lock_held_on_attach and all(lock_held_on_attach), "GenRM did not hold prefix_tree._lock around attach_snapshot!"
    assert k1_pre in pt1._nodes, "GenRM deleted pre-existing unsnapshotted k1 on attach_snapshot failure!"
    assert pt1.node_count == 1
    fake_model.spy_lock_ref = None

    # 2. Newly inserted `k1` + `KeyboardInterrupt` inside `attach_snapshot` -> rolls back `k1` (0 leaked RAM nodes)!
    pt2 = PrefixTree(chunk_tokens=ct, byte_budget=4096)

    def _ki_attach(*_args: Any, **_kwargs: Any) -> bool:
        raise KeyboardInterrupt("genrm-attach-ki")

    pt2.attach_snapshot = _ki_attach  # type: ignore[method-assign]
    cache2 = [_FakeDeltaCache(), _FakeFullCache()]
    with pytest.raises(KeyboardInterrupt, match="genrm-attach-ki"):
        _prefill_single_with_prefix_tree(
            engine, mx_np, cache2, seq, prefix_tree=pt2, compress_gdn_prefix_int8=False, prefix_profile="interactive"
        )
    assert pt2.node_count == 0 and pt2.bytes_held == 0, "GenRM leaked unsnapshotted RAM node on KeyboardInterrupt!"
    _assert_tree_invariants(pt2)


def test_fs_r585_c2b_kev_rolls_back_uncommitted_keys_in_single_and_batch_publish_cpu() -> None:
    """Kev rolls back `uncommitted_keys` on `attach_snapshot` failure or `KI` while preserving pre-existing keys."""
    ct = 4

    class _FakeBackbone:
        def make_cache(self) -> list[Any]:
            return [_FakeDeltaCache(), _FakeFullCache()]

        def __call__(
            self,
            input_ids: np.ndarray,
            cache: list[Any],
            *,
            valid_token_scale: np.ndarray | None = None,
            attn_mask: Any = "causal",
            pos_2d: np.ndarray | None = None,
            owner_idx: np.ndarray | None = None,
            owner_is_identity: bool = False,
            write_state: bool = True,
        ) -> np.ndarray:
            del valid_token_scale, attn_mask, pos_2d, owner_idx, owner_is_identity
            bsz, s_len = input_ids.shape
            if write_state:
                cache[0].conv_state = np.ones((bsz, 1, 8), dtype=np.float32)  # 32B
                cache[0].rec_state = np.ones((bsz, 1, 8, 8), dtype=np.float32)  # 256B
                k_new = np.ones((bsz, 1, s_len, 2), dtype=np.float32)  # 32B for s_len=4
                v_new = np.ones((bsz, 1, s_len, 2), dtype=np.float32)
                if cache[1].keys is None:
                    cache[1].keys, cache[1].values = k_new, v_new
                else:
                    cache[1].keys = np.concatenate([cache[1].keys, k_new], axis=2)
                    cache[1].values = np.concatenate([cache[1].values, v_new], axis=2)
                cache[1].offset += s_len
            return np.zeros((bsz, s_len, 4), dtype=np.float32)

    def _make_kev(tree: PrefixTree, *, stride: int = 2) -> Kev08bMlxBackend:
        kev = Kev08bMlxBackend.__new__(Kev08bMlxBackend)
        kev._mx = _NumpyMx()
        kev._np = np
        kev.backbone = _FakeBackbone()
        kev.batch_docs = 4
        kev.max_branch_batch = 8
        kev.pad_id = 0
        kev.native_temperature = 1.0
        kev.q_w = np.eye(4, dtype=np.float32)
        kev.q_b = np.zeros((4,), dtype=np.float32)
        kev.k_w = np.eye(4, dtype=np.float32)
        kev.k_b = np.zeros((4,), dtype=np.float32)
        kev.ptr_scale = 0.5
        kev._linear_layer_indices = [0]
        kev._full_layer_indices = [1]
        kev.prefix_tree = tree
        kev._owns_prefix_tree = False
        kev.prefix_snapshot_stride = stride
        kev.profile = "interactive"

        def _encode(state: Any, questions: Sequence[Mapping[str, Any]], *, prompt_first: bool = False) -> tuple[list[int], list[dict[str, Any]]]:
            del prompt_first
            return [int(t) for t in state], [{"ids": [90, 91, 92, 93], "decide": 3, "opts": [1, 2], "k": 2} for _ in questions]

        kev.encode_questions = _encode  # type: ignore[method-assign]
        return kev

    # 1. Single-doc `_prefill_state_with_prefix_tree` (stride=2 -> 2 chunks inserted before attach_snapshot):
    #    budget=200B fits 2 chunks (2 * 64B = 128B) but rejects 288B snapshot -> MUST roll back BOTH chunks (0 leaked)!
    state_ids = [10, 11, 12, 13, 20, 21, 22, 23]
    pt_s1 = PrefixTree(chunk_tokens=ct, byte_budget=200)
    kev_s1 = _make_kev(pt_s1, stride=2)
    kev_s1._prefill_state_with_prefix_tree(state_ids)
    assert pt_s1.node_count == 0 and pt_s1.bytes_held == 0, "Kev single-doc leaked empty unsnapshotted RAM nodes!"
    _assert_tree_invariants(pt_s1)

    # 1b. Pre-existing unsnapshotted `k1` is preserved while newly inserted `k2` is rolled back!
    pt_s2 = PrefixTree(chunk_tokens=ct, byte_budget=200)
    k1_pre = pt_s2.insert(
        parent=None,
        tokens=state_ids[:ct],
        depth=1,
        chunk=((np.ones((1, 1, 4, 2), dtype=np.float32),), (np.ones((1, 1, 4, 2), dtype=np.float32),)),
    )
    assert k1_pre is not None
    kev_s2 = _make_kev(pt_s2, stride=2)
    kev_s2._prefill_state_with_prefix_tree(state_ids)
    assert list(pt_s2._nodes.keys()) == [k1_pre]
    assert pt_s2._nodes[k1_pre].children == 0
    _assert_tree_invariants(pt_s2)

    # 1c. KeyboardInterrupt during single-doc `attach_snapshot` rolls back all newly inserted `uncommitted_keys`!
    pt_s3 = PrefixTree(chunk_tokens=ct, byte_budget=4096)
    pt_s3.attach_snapshot = lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt("kev-single-ki"))  # type: ignore[method-assign]
    kev_s3 = _make_kev(pt_s3, stride=2)
    with pytest.raises(KeyboardInterrupt, match="kev-single-ki"):
        kev_s3._prefill_state_with_prefix_tree(state_ids)
    assert pt_s3.node_count == 0 and pt_s3.bytes_held == 0
    _assert_tree_invariants(pt_s3)

    # 2. Cold batched shared-prefix publish (`_run_batched_shared_prefix_groups`, L2270-2320):
    #    Two docs sharing an 8-token (2-chunk) prefix with tight budget (200B) where attach_snapshot fails ->
    #    MUST roll back BOTH chunks leaving 0 leaked unsnapshotted RAM nodes!
    pt_b1 = PrefixTree(chunk_tokens=ct, byte_budget=200)
    kev_b1 = _make_kev(pt_b1, stride=2)
    encoded_b = [
        (state_ids + [31, 32], [{"ids": [90, 91, 92, 93], "decide": 3, "opts": [1, 2], "k": 2}]),
        (state_ids + [41, 42], [{"ids": [90, 91, 92, 93], "decide": 3, "opts": [1, 2], "k": 2}]),
    ]
    out_b1: list[list[tuple[list[float], list[float]]]] = [[], []]
    kev_b1._run_batched_shared_prefix_groups(
        [([0, 1], len(state_ids))], encoded_b, out_b1, eff_b=2, br_chunk_lim=8
    )
    assert len(out_b1[0]) == 1 and len(out_b1[1]) == 1
    assert pt_b1.node_count == 0 and pt_b1.bytes_held == 0, "Kev batch publish leaked 2 empty unsnapshotted RAM nodes!"
    _assert_tree_invariants(pt_b1)

    # 2b. Cold batch publish `KeyboardInterrupt` inside `attach_snapshot` rolls back BOTH chunks cleanly!
    pt_b2 = PrefixTree(chunk_tokens=ct, byte_budget=4096)
    pt_b2.attach_snapshot = lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt("kev-batch-ki"))  # type: ignore[method-assign]
    kev_b2 = _make_kev(pt_b2, stride=2)
    out_b2: list[list[tuple[list[float], list[float]]]] = [[], []]
    with pytest.raises(KeyboardInterrupt, match="kev-batch-ki"):
        kev_b2._run_batched_shared_prefix_groups(
            [([0, 1], len(state_ids))], encoded_b, out_b2, eff_b=2, br_chunk_lim=8
        )
    assert pt_b2.node_count == 0 and pt_b2.bytes_held == 0
    _assert_tree_invariants(pt_b2)

    # 2c. Cold batch publish preserves pre-existing unsnapshotted `k1` while rolling back newly inserted `k2`!
    pt_b3 = PrefixTree(chunk_tokens=ct, byte_budget=200)
    k1_batch_pre = pt_b3.insert(
        parent=None,
        tokens=state_ids[:ct],
        depth=1,
        chunk=((np.ones((1, 1, 4, 2), dtype=np.float32),), (np.ones((1, 1, 4, 2), dtype=np.float32),)),
    )
    assert k1_batch_pre is not None and not pt_b3.has_snapshot(k1_batch_pre)
    kev_b3 = _make_kev(pt_b3, stride=2)
    out_b3: list[list[tuple[list[float], list[float]]]] = [[], []]
    kev_b3._run_batched_shared_prefix_groups(
        [([0, 1], len(state_ids))], encoded_b, out_b3, eff_b=2, br_chunk_lim=8
    )
    assert list(pt_b3._nodes.keys()) == [k1_batch_pre], "Cold-batch publish deleted pre-existing k1 or leaked k2!"
    assert pt_b3._nodes[k1_batch_pre].children == 0
    _assert_tree_invariants(pt_b3)


# ---------------------------------------------------------------------------
# 6. Targeted regressions for blind review Findings 1-5
# ---------------------------------------------------------------------------


def test_review_f1_orphan_prune_preserves_intact_self_contained_pfxd_and_child_cpu(
    tmp_path: Path,
) -> None:
    """Finding 1: pruning orphaned RAM `k5` must NEVER delete intact self-contained `k5.pfxd` or child `k6.pfxd`."""
    ct = 256
    chunk_n = 256  # 1024B float32
    snap_n = 128  # 512B float32
    toks_6 = _make_tokens(59, 6 * ct, offset=17)
    chunks_6 = _split_chunks(toks_6, ct)
    k1, k2, k3, k4, k5, k6 = _chain_keys(chunks_6)

    ds = PrefixDiskStore(
        tmp_path / "f1_intact_pfxd",
        disk_byte_budget=8 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    # Large enough RAM to build k1..k5 and flush k5 self-contained (parent="root") + child k6 (parent=k5).
    pt = PrefixTree(chunk_tokens=ct, byte_budget=6400, disk_store=ds)
    ds.observe(k1, count=2)

    parent: str | None = None
    for d in range(1, 6):
        parent = pt.insert(parent=parent, tokens=chunks_6[d - 1], depth=d, chunk=_arr_f32(chunk_n, 10.0 + d))
        assert parent is not None
    # 1. Flush k1..k5 -> writes self-contained `k5.pfxd` with `parent_chain_key="root"`.
    assert pt.flush_to_disk() == 1
    assert ds.is_chain_intact(k5) and ds.peek(k5) is not None and ds.peek(k5).parent_chain_key == "root"

    # 2. Also persist a child `.pfxd` `k6` whose parent is `k5`!
    assert ds.put(
        chain_key=k6,
        parent_chain_key=k5,
        first_chunk_key=k1,
        start_depth=6,
        end_depth=6,
        chunk_tokens=ct,
        tokens=[chunks_6[5]],
        chunks=[_arr_f32(chunk_n, 16.0)],
        snapshot=_arr_f32(snap_n, 160.0),
        payload_bytes=chunk_n * 4 + snap_n * 4,
    ) is True
    assert ds.is_chain_intact(k6)

    # 3. Demote `k5`'s `.pfxs` sidecar (backing intact `k5.pfxd`), then tighten RAM budget & spill/evict `k1..k4`
    #    into `k4.pfxd` while keeping `k5` detached in RAM (`_detached_child_counts == {k4: 1}`).
    assert pt.demote_snapshot_to_disk(k5, snapshot=_arr_f32(snap_n, 150.0), session_tokens=5 * ct) is True
    assert ds.peek_snapshot(k5) is not None
    # Force spill+RAM-eviction of k1..k4 via `_spill_segment_unlocked(k4, evict_from_ram=True)`.
    with pt._lock:
        pt._nodes[k4].spilled_descendant = False
        assert pt._spill_segment_unlocked(k4, evict_from_ram=True, require_snapshot_if_tree_has_snapshots=False) is True
    assert k4 not in pt._nodes and k5 in pt._nodes
    assert pt._detached_child_counts == {k4: 1}
    assert ds.is_chain_intact(k4) and ds.is_chain_intact(k5) and ds.is_chain_intact(k6)

    # 4. Delete ONLY `k4` on disk: `k4` is broken, while self-contained `k5.pfxd` + `k5.pfxs` + child `k6.pfxd` remain intact!
    assert ds.delete(k4) >= 1
    assert not ds.is_chain_intact(k4)
    assert ds.is_chain_intact(k5) and ds.is_chain_intact(k6) and ds.peek_snapshot(k5) is not None

    # 5. Re-insert `k1..k4` into RAM -> MUST prune orphaned RAM `k5` (`k4.children == 0`) WITHOUT deleting
    #    intact `k5.pfxd`, `k5.pfxs`, or child `k6.pfxd`!
    parent = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_6[d - 1], depth=d, chunk=_arr_f32(chunk_n, 20.0 + d))
        assert parent is not None
    assert pt._nodes[k4].children == 0
    assert k5 not in pt._nodes
    assert ds.is_chain_intact(k5), "Orphan RAM prune destroyed intact self-contained k5.pfxd!"
    assert ds.is_chain_intact(k6), "Orphan RAM prune cascade-destroyed child k6.pfxd!"
    assert ds.peek_snapshot(k5) is not None, "Orphan RAM prune deleted .pfxs backing intact k5.pfxd!"
    _assert_tree_invariants(pt)

    # 6. Verify `PrefixDiskStore.delete_snapshot(k5)` removes ONLY `.pfxs` while leaving `k5.pfxd` & `k6.pfxd` intact!
    assert ds.delete_snapshot(k5) is True
    assert ds.peek_snapshot(k5) is None
    assert ds.is_chain_intact(k5) and ds.is_chain_intact(k6)
    assert ds.delete_snapshot(k5) is False
    ds.close()


@pytest.mark.parametrize("prepopulate", [False, True])
@pytest.mark.parametrize("fail_stage", ["forward", "seal"])
def test_review_f2_f5_gpt_oss_mixed_swa_fp16_qcache_rollback_and_dense_packed_clear_cpu(
    monkeypatch: pytest.MonkeyPatch,
    prepopulate: bool,
    fail_stage: str,
) -> None:
    """Finding 2 & 5: rollback restores SWA-128 rings (even wrapped), FP16 full pos, sparse & dense qcache."""
    monkeypatch.setattr("fast_shared.kv_quant.should_defer_seal_bf16_kv", lambda _b: True)
    backend = _BhtdSparseMockBackend(page_size_bytes=4096)
    n_kv, hd, swa_cap = 2, 64, 128

    def _make_swa_layer(cap: int) -> dict[str, Any]:
        return {
            "is_full": False,
            "pos": 0,
            "idx": 0,
            "cap": cap,
            "k": mx.zeros((1, n_kv, cap, hd), dtype=mx.bfloat16),
            "v": mx.zeros((1, n_kv, cap, hd), dtype=mx.bfloat16),
        }

    def _write_swa(lc: dict[str, Any], k_new: mx.array, v_new: mx.array) -> None:
        s_len = int(k_new.shape[2])
        cap = int(lc["cap"])
        idx = int(lc["idx"])
        slots = mx.arange(idx, idx + s_len, dtype=mx.int32) % cap
        # Write token-by-token into circular ring (exact match with ring layout).
        k_buf = lc["k"]
        v_buf = lc["v"]
        for t in range(s_len):
            sl = int(slots[t].item())
            k_buf[:, :, sl : sl + 1, :] = k_new[:, :, t : t + 1, :]
            v_buf[:, :, sl : sl + 1, :] = v_new[:, :, t : t + 1, :]
        lc["k"] = k_buf
        lc["v"] = v_buf
        lc["pos"] = int(lc["pos"]) + s_len
        lc["idx"] = idx + s_len

    def _read_swa_chrono(lc: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        pos, idx, cap = int(lc["pos"]), int(lc["idx"]), int(lc["cap"])
        valid = min(pos, cap)
        if valid == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        ring_idx = mx.arange(idx - valid, idx, dtype=mx.int32) % cap
        kc = mx.take(lc["k"], ring_idx, axis=2).astype(mx.float32)
        vc = mx.take(lc["v"], ring_idx, axis=2).astype(mx.float32)
        mx.eval(kc, vc)  # guard: allow-eval
        return np.array(kc), np.array(vc)

    with SparseKvPagePool(max_phys_pages=256, slab_pages=32, page_size_bytes=4096, backend=backend) as pool:
        cache: list[dict[str, Any]] = [
            _make_swa_layer(swa_cap),  # L0: SWA-128
            {  # L1: Q4 sparse qcache
                "is_full": True,
                "pos": 0,
                "qcache": QuantizedKVCache(
                    step=64, bits=4, group_size=64, use_quarot=False, bf16_window=True,
                    n_sinks=8, n_hot=32, page_size=16, sparse_pool=pool, sparse_capacity=512,
                ),
            },
            {  # L2: FP16 full-attention (non-qcache)
                "is_full": True,
                "pos": 0,
                "k": mx.zeros((1, n_kv, 512, hd), dtype=mx.bfloat16),
                "v": mx.zeros((1, n_kv, 512, hd), dtype=mx.bfloat16),
            },
            _make_swa_layer(swa_cap),  # L3: SWA-128
            {  # L4: Q4 DENSE qcache (tests Finding 5 `_set_packed((None,)*6)` when prev_off==0!)
                "is_full": True,
                "pos": 0,
                "qcache": QuantizedKVCache(
                    step=64, bits=4, group_size=64, use_quarot=False, bf16_window=True,
                    n_sinks=8, n_hot=32, page_size=16,
                ),
            },
            {  # L5: Q4 sparse qcache (fails seal when fail_stage == "seal")
                "is_full": True,
                "pos": 0,
                "qcache": QuantizedKVCache(
                    step=64, bits=4, group_size=64, use_quarot=False, bf16_window=True,
                    n_sinks=8, n_hot=32, page_size=16, sparse_pool=pool, sparse_capacity=512,
                ),
            },
        ]

        if prepopulate:
            # Pre-populate 160 tokens (> swa_cap=128 so SWA rings wrap!) with unique per-position values.
            pre_len = 160
            pos_ramp = mx.arange(1, pre_len + 1, dtype=mx.float32).reshape(1, 1, pre_len, 1) * 0.01
            for li, lc in enumerate(cache):
                k0 = mx.broadcast_to((pos_ramp + (li + 1) * 1.0).astype(mx.bfloat16), (1, n_kv, pre_len, hd))
                v0 = mx.broadcast_to((pos_ramp + (li + 1) * 2.0).astype(mx.bfloat16), (1, n_kv, pre_len, hd))
                if lc.get("qcache") is not None:
                    lc["qcache"].write(k0, v0)
                    lc["pos"] = int(lc["qcache"].offset)
                elif lc["is_full"]:
                    lc["k"][:, :, :pre_len, :] = k0
                    lc["v"][:, :, :pre_len, :] = v0
                    lc["pos"] = pre_len
                else:
                    _write_swa(lc, k0, v0)

        orig_pos = [int(lc["pos"]) for lc in cache]
        orig_swa = {li: _read_swa_chrono(lc) for li, lc in enumerate(cache) if not lc["is_full"]}
        baseline_pages = pool.allocated_phys_pages
        orig_q_sealed = {li: int(lc["qcache"].n_sealed) for li, lc in enumerate(cache) if lc.get("qcache") is not None}

        model = FastGptOssModel.__new__(FastGptOssModel)
        model.n_kv = n_kv
        model.hd = hd
        model._resolve_prefill_chunk = lambda _l, prefill_chunk_size=None: int(prefill_chunk_size or 128)  # type: ignore[method-assign]
        chunk_i = [0]

        def _mixed_single_chunk(
            tokens: Any, cur_cache: list[dict[str, Any]], *, last_only: bool = True, skip_lm_head: bool = False
        ) -> Any:
            ci = chunk_i[0]
            chunk_i[0] += 1
            if fail_stage == "forward" and ci == 1:
                raise RuntimeError("mixed-forward-boom")
            s_len = int(tokens.shape[1])
            for li, lc in enumerate(cur_cache):
                val = 50.0 + ci * 5.0 + li
                k = mx.full((1, n_kv, s_len, hd), val, dtype=mx.bfloat16)
                v = mx.full((1, n_kv, s_len, hd), val * 0.5, dtype=mx.bfloat16)
                if lc.get("qcache") is not None:
                    lc["qcache"].write(k, v)
                    lc["pos"] = int(lc["qcache"].offset)
                elif lc["is_full"]:
                    p0 = int(lc["pos"])
                    lc["k"][:, :, p0 : p0 + s_len, :] = k
                    lc["v"][:, :, p0 : p0 + s_len, :] = v
                    lc["pos"] = p0 + s_len
                else:
                    _write_swa(lc, k, v)
            return None if skip_lm_head else mx.zeros((1, 1 if last_only else s_len, 8), dtype=mx.float16)

        model._forward_b1_single_chunk = _mixed_single_chunk  # type: ignore[method-assign]
        if fail_stage == "seal":
            # Let L1 (sparse) and L4 (dense) seal first, then fail L5 (sparse) with MemoryError!
            cache[5]["qcache"].seal_deferred_prefill = lambda *_a, **_k: (_ for _ in ()).throw(MemoryError("mixed-seal-oom"))  # type: ignore[method-assign]

        toks = mx.zeros((1, 256), dtype=mx.int32)
        expected_exc = RuntimeError if fail_stage == "forward" else MemoryError
        with pytest.raises(expected_exc):
            model.forward_b1(toks, cache, last_only=True, prefill_chunk_size=128)

        # Verify ALL layers (SWA-128 rings, FP16 full, sparse qcache, dense qcache) rolled back identically!
        assert pool.allocated_phys_pages == baseline_pages
        assert [int(lc["pos"]) for lc in cache] == orig_pos
        for li, (k_ref, v_ref) in orig_swa.items():
            lc = cache[li]
            assert int(lc["idx"]) == min(orig_pos[li], swa_cap)
            k_now, v_now = _read_swa_chrono(lc)
            assert np.array_equal(k_now, k_ref), f"SWA layer {li} K ring corrupted after {fail_stage} rollback!"
            assert np.array_equal(v_now, v_ref), f"SWA layer {li} V ring corrupted after {fail_stage} rollback!"
        for li, exp_s in orig_q_sealed.items():
            qc = cache[li]["qcache"]
            assert qc.n_sealed == exp_s
            assert qc.offset == orig_pos[li]
            assert qc.defer_seal_active is False
            assert qc._defer_k is None and qc._defer_v is None
            if not prepopulate:
                assert qc.k_w is None and qc.v_w is None, f"Layer {li} leaked packed KV buffers on fresh rollback!"

        # Finding 5: verify `_unmap_sparse_trailing_pages` commits any pre-existing uncommitted fence cleanly.
        if prepopulate:
            pool.begin_unmap_fence()
            assert pool.has_uncommitted_fence is True
            _unmap_sparse_trailing_pages(cache[1]["qcache"]._sparse.planes, 0)
            assert pool.has_uncommitted_fence is False

        for lc in cache:
            if lc.get("qcache") is not None:
                lc["qcache"].close()
        assert pool.allocated_phys_pages == 0


@pytest.mark.parametrize("owns_pipeline", [True, False])
def test_review_f3_stream_read_section_ki_with_active_worker_py_buffer_export_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owns_pipeline: bool,
) -> None:
    """Finding 3: worker holding a live C `Py_buffer` export on `dmv` during `KI` hits real `BufferError`,
    then retries after `shutdown(wait=True)` so ALL mmaps close cleanly (0 leaks, 0 threads, 0 FDs)."""
    gc.collect()
    base_threads = _pfxd_thread_ids()
    base_fds = _open_fd_count()

    stage_sz = 32 * 1024
    store = PrefixDiskStore(
        tmp_path / f"f3_buf_export_{int(owns_pipeline)}",
        disk_byte_budget=16 << 20,
        min_disk_tokens=1024,
        pin_session=True,
        io_chunk_bytes=stage_sz,
        bf16_codec="none",
        snapshot_codec="none",
    )
    ct = 256
    toks = _split_chunks(_make_tokens(67, 4 * ct, offset=21), ct)
    keys = _chain_keys(toks)
    k1, k4 = keys[0], keys[-1]
    big_chunks = [np.full((4096,), float(i + 1), dtype=np.float32) for i in range(4)]
    big_snap = np.full((12288,), 2.5, dtype=np.float32)
    assert store.put(
        chain_key=k4, parent_chain_key="root", first_chunk_key=k1, start_depth=1, end_depth=4,
        chunk_tokens=ct, tokens=toks, chunks=big_chunks, snapshot=big_snap,
        payload_bytes=sum(c.nbytes for c in big_chunks) + big_snap.nbytes, pin_session=True,
    ) is True

    worker_entered = threading.Event()
    allow_worker_exit = threading.Event()
    worker_holding_export = [False]
    orig_upd_crc = prefix_disk_mod._upd_crc_mv

    def _blocking_upd_crc_mv(mv: memoryview, state: list[int]) -> None:
        # Hold a REAL C Py_buffer export on `mv` via `np.frombuffer(mv, ...)` so `mv.release()` on the main
        # thread raises a real `BufferError: memoryview has 1 exported buffer` until this worker exits!
        exported_arr = np.frombuffer(mv, dtype=np.uint8)
        worker_holding_export[0] = True
        worker_entered.set()
        allow_worker_exit.wait(timeout=5.0)
        del exported_arr
        orig_upd_crc(mv, state)

    orig_shutdown_helper = prefix_disk_mod._shutdown_pipeline_resources

    def _release_worker_on_shutdown(io_p: Any, crc_p: Any, bufs: Sequence[Any]) -> None:
        if crc_p is not None or io_p is not None:
            allow_worker_exit.set()
        orig_shutdown_helper(io_p, crc_p, bufs)

    # Trigger KI inside `df.result()` right AFTER confirming worker is actively holding the C Py_buffer export!
    real_tpe = prefix_disk_mod.ThreadPoolExecutor
    created_stage2: list[mmap.mmap] = []
    real_mmap = prefix_disk_mod.mmap.mmap

    def _wrap_crc_submit(orig_submit: Any) -> Any:
        def _wrapped(fn: Any, *args: Any, **kwargs: Any) -> Any:
            fut = orig_submit(fn, *args, **kwargs)
            orig_res = fut.result

            def _ki_while_worker_active(*ra: Any, **rk: Any) -> Any:
                assert worker_entered.wait(timeout=5.0)
                raise KeyboardInterrupt("synthetic-active-export-ki")

            fut.result = _ki_while_worker_active  # type: ignore[method-assign]
            return fut

        return _wrapped

    held_exc: BaseException | None = None
    if owns_pipeline:
        class _ActiveExportTPE(real_tpe):  # type: ignore[misc,valid-type]
            def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
                if self._thread_name_prefix == "pfxd_crc":
                    return _wrap_crc_submit(super().submit)(fn, *args, **kwargs)
                return super().submit(fn, *args, **kwargs)

        def _track_mm(*a: Any, **k: Any) -> mmap.mmap:
            mm = real_mmap(*a, **k)
            created_stage2.append(mm)
            return mm

        path = store._entry_path(k4)
        fd = os.open(str(path), os.O_RDONLY)
        stage_direct = mmap.mmap(-1, stage_sz)
        try:
            _, hdr, (chunks_off, chunks_len, _, _, chunks_crc, _) = store._read_header_from_fd(
                fd, path, stage=stage_direct
            )
            with monkeypatch.context() as mp:
                mp.setattr(prefix_disk_mod, "_upd_crc_mv", _blocking_upd_crc_mv)
                mp.setattr(prefix_disk_mod, "_shutdown_pipeline_resources", _release_worker_on_shutdown)
                mp.setattr(prefix_disk_mod, "ThreadPoolExecutor", _ActiveExportTPE)
                mp.setattr(prefix_disk_mod.mmap, "mmap", _track_mm)
                try:
                    _stream_read_section(
                        fd, chunks_off, chunks_len, chunks_crc, hdr["chunks_schema"],
                        stage_direct, stage_sz, [], {}, pipeline_slot=None,
                    )
                except KeyboardInterrupt as exc:
                    held_exc = exc
            assert held_exc is not None and "synthetic-active-export-ki" in str(held_exc)
            assert worker_holding_export[0] is True
            assert len(created_stage2) == 1 and created_stage2[0].closed, "stage2 leaked despite active export retry!"
            assert _pfxd_thread_ids() == base_threads
            # Even while holding `held_exc`, `stage_direct.close()` MUST succeed with 0 BufferError!
            stage_direct.close()
        finally:
            allow_worker_exit.set()
            os.close(fd)
            if not stage_direct.closed:
                stage_direct.close()
            held_exc = None
    else:
        # Warm pooled slot to capture direct refs to stage & stage2.
        assert store.get(k4) is not None
        slot = store._io_pool_state.idle[0]
        assert slot.stage is not None and slot.stage2 is not None and slot.crc_pool is not None
        stage_ref, stage2_ref = slot.stage, slot.stage2
        with monkeypatch.context() as mp:
            mp.setattr(prefix_disk_mod, "_upd_crc_mv", _blocking_upd_crc_mv)
            mp.setattr(prefix_disk_mod, "_shutdown_pipeline_resources", _release_worker_on_shutdown)
            mp.setattr(slot.crc_pool, "submit", _wrap_crc_submit(slot.crc_pool.submit))
            try:
                store.get(k4)
            except KeyboardInterrupt as exc:
                held_exc = exc
            finally:
                allow_worker_exit.set()
        assert held_exc is not None and "synthetic-active-export-ki" in str(held_exc)
        assert worker_holding_export[0] is True
        # Hold `held_exc` across `store.close()` — BOTH stage and stage2 MUST close with 0 BufferError!
        store.close()
        assert stage_ref.closed, "Pooled stage mmap stayed open past store.close() after active export KI!"
        assert stage2_ref.closed, "Pooled stage2 mmap stayed open past store.close() after active export KI!"
        assert _pfxd_thread_ids() == base_threads
        held_exc = None

    store.close()
    gc.collect()
    if base_fds is not None:
        assert _open_fd_count() == base_fds


def test_review_f4_put_snapshot_preserves_disk_ancestors_and_broken_chain_fails_closed_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 4: (a) `put_snapshot` protects multi-segment disk ancestors of `ckey` under tight disk budget;
    (b) `_spill_segment_unlocked` fails closed on broken disk chain (pre-check & post-check) without evicting RAM."""
    ct = 256
    # (a) Multi-segment disk chain: k4 (parent="root") -> k8 (parent=k4), plus older unrelated k_old.
    toks_8 = _split_chunks(_make_tokens(71, 8 * ct, offset=29), ct)
    keys_8 = _chain_keys(toks_8)
    k1, k4, k8 = keys_8[0], keys_8[3], keys_8[7]
    toks_old = _split_chunks(_make_tokens(73, 4 * ct, offset=501), ct)
    keys_old = _chain_keys(toks_old)
    k_old1, k_old4 = keys_old[0], keys_old[3]

    seg_chunks = [_arr_f32(512, float(i)) for i in range(4)]  # 4 * 2 KiB = 8 KiB raw -> ~32 KiB file
    snap_arr = _arr_f32(256, 3.5)

    # First measure exact file sizes using a roomy probe store so we pick exact tight budgets deterministically.
    probe = PrefixDiskStore(tmp_path / "f4_probe", disk_byte_budget=8 << 20, min_disk_tokens=1024, pin_session=True, bf16_codec="none", snapshot_codec="none")
    assert probe.put(chain_key=k4, parent_chain_key="root", first_chunk_key=k1, start_depth=1, end_depth=4, chunk_tokens=ct, tokens=toks_8[:4], chunks=seg_chunks, snapshot=None, payload_bytes=8192, pin_session=True)
    seg_bytes = probe.peek(k4).file_bytes  # type: ignore[union-attr]
    assert probe.put_snapshot(chain_key=k8, first_chunk_key=k1, depth=8, chunk_tokens=ct, tokens=toks_8[7], snapshot=snap_arr, payload_bytes=1024, pin_session=True)
    snap_bytes = probe.peek_snapshot(k8).file_bytes  # type: ignore[union-attr]
    probe.close()

    # Budget holds exactly `k4 + k8 + snap(k8)` (3rd segment `k_old4` MUST be evicted, NEVER ancestor `k4`!).
    ds_tight = PrefixDiskStore(
        tmp_path / "f4_tight",
        disk_byte_budget=2 * seg_bytes + snap_bytes,
        min_disk_tokens=1024,
        pin_session=True,
        bf16_codec="none",
        snapshot_codec="none",
    )
    assert ds_tight.put(chain_key=k_old4, parent_chain_key="root", first_chunk_key=k_old1, start_depth=1, end_depth=4, chunk_tokens=ct, tokens=toks_old, chunks=seg_chunks, snapshot=None, payload_bytes=8192, pin_session=True)
    assert ds_tight.put(chain_key=k4, parent_chain_key="root", first_chunk_key=k1, start_depth=1, end_depth=4, chunk_tokens=ct, tokens=toks_8[:4], chunks=seg_chunks, snapshot=None, payload_bytes=8192, pin_session=True)
    assert ds_tight.put(chain_key=k8, parent_chain_key=k4, first_chunk_key=k1, start_depth=5, end_depth=8, chunk_tokens=ct, tokens=toks_8[4:], chunks=seg_chunks, snapshot=None, payload_bytes=8192, pin_session=True)
    # Wait: 3 * seg_bytes > 2 * seg_bytes + snap_bytes if snap_bytes < seg_bytes -> check k_old4 was evicted or still present.
    # Now shrink to a fresh store whose budget fits `k_old4 + k4 + k8` minus 1 page so `k_old4` coexists until `put_snapshot(k8)`.
    ds_tight.close()

    ds_anc = PrefixDiskStore(
        tmp_path / "f4_anc_prot",
        disk_byte_budget=3 * seg_bytes,  # Fits k_old4 + k4 + k8, NOT + snap_bytes!
        min_disk_tokens=1024,
        pin_session=True,
        bf16_codec="none",
        snapshot_codec="none",
    )
    # Insert k4 FIRST (oldest in LRU!), then k8, then k_old4 (newest!) so naive LRU without ancestor protection
    # would target k4 if non-leaf fallback ran, and verify k_old4 is evicted while k4 & k8 stay 100% intact!
    assert ds_anc.put(chain_key=k4, parent_chain_key="root", first_chunk_key=k1, start_depth=1, end_depth=4, chunk_tokens=ct, tokens=toks_8[:4], chunks=seg_chunks, snapshot=None, payload_bytes=8192, pin_session=True)
    assert ds_anc.put(chain_key=k8, parent_chain_key=k4, first_chunk_key=k1, start_depth=5, end_depth=8, chunk_tokens=ct, tokens=toks_8[4:], chunks=seg_chunks, snapshot=None, payload_bytes=8192, pin_session=True)
    assert ds_anc.put(chain_key=k_old4, parent_chain_key="root", first_chunk_key=k_old1, start_depth=1, end_depth=4, chunk_tokens=ct, tokens=toks_old, chunks=seg_chunks, snapshot=None, payload_bytes=8192, pin_session=True)
    assert ds_anc.is_chain_intact(k8) and ds_anc.contains(k_old4)
    assert ds_anc.put_snapshot(chain_key=k8, first_chunk_key=k1, depth=8, chunk_tokens=ct, tokens=toks_8[7], snapshot=snap_arr, payload_bytes=1024, pin_session=True) is True
    assert not ds_anc.contains(k_old4)
    assert ds_anc.is_chain_intact(k8) and ds_anc.has_snapshot(k8)
    ds_anc.close()

    # Ultra-tight budget (`2 * seg_bytes` exact, no `k_old4`): `put_snapshot(k8)` MUST fail closed rather than evict ancestor `k4`!
    ds_ultra = PrefixDiskStore(
        tmp_path / "f4_ultra",
        disk_byte_budget=2 * seg_bytes,
        min_disk_tokens=1024,
        pin_session=True,
        bf16_codec="none",
        snapshot_codec="none",
    )
    assert ds_ultra.put(chain_key=k4, parent_chain_key="root", first_chunk_key=k1, start_depth=1, end_depth=4, chunk_tokens=ct, tokens=toks_8[:4], chunks=seg_chunks, snapshot=None, payload_bytes=8192, pin_session=True)
    assert ds_ultra.put(chain_key=k8, parent_chain_key=k4, first_chunk_key=k1, start_depth=5, end_depth=8, chunk_tokens=ct, tokens=toks_8[4:], chunks=seg_chunks, snapshot=None, payload_bytes=8192, pin_session=True)
    assert ds_ultra.put_snapshot(chain_key=k8, first_chunk_key=k1, depth=8, chunk_tokens=ct, tokens=toks_8[7], snapshot=snap_arr, payload_bytes=1024, pin_session=True) is False
    assert ds_ultra.is_chain_intact(k8), "put_snapshot evicted its own disk ancestor k4 under tight budget!"
    ds_ultra.close()

    # (b) Broken disk chain fail-closed in `_spill_segment_unlocked` (both pre-check AND post-put_snapshot check).
    ds_b = PrefixDiskStore(tmp_path / "f4_broken", disk_byte_budget=8 << 20, min_disk_tokens=1024, pin_session=True, bf16_codec="none", snapshot_codec="none")
    pt_b = PrefixTree(chunk_tokens=ct, byte_budget=16384, disk_store=ds_b)
    parent: str | None = None
    for d in range(1, 5):
        parent = pt_b.insert(parent=parent, tokens=toks_8[d - 1], depth=d, chunk=_arr_f32(256, float(d)))
        assert parent is not None
    assert pt_b.flush_to_disk() == 1
    assert ds_b.contains(k4) and ds_b.is_chain_intact(k4)

    # b1. Pre-check: `ds.contains(k4)` is True while `ds.is_chain_intact(k4)` is False -> fail closed without evicting RAM
    #     and without calling `put_snapshot`!
    put_snap_calls = [0]
    orig_put_snap = ds_b.put_snapshot

    def _spy_put_snap(*a: Any, **k: Any) -> bool:
        put_snap_calls[0] += 1
        return orig_put_snap(*a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(ds_b, "is_chain_intact", lambda _k: False)
        mp.setattr(ds_b, "put_snapshot", _spy_put_snap)
        with pt_b._lock:
            ok_pre = pt_b._spill_segment_unlocked(
                k4, evict_from_ram=True, override_snapshot=snap_arr, override_snapshot_bytes=snap_arr.nbytes,
                require_snapshot_if_tree_has_snapshots=False,
            )
    assert ok_pre is False
    assert put_snap_calls[0] == 0, "Pre-check failed to block put_snapshot on broken disk chain!"
    assert k4 in pt_b._nodes, "Broken disk chain still evicted RAM!"

    # b2. Post-check: chain breaks DURING `put_snapshot` -> fails closed, unlinks newly written `.pfxs`, keeps RAM!
    def _breaking_put_snap(*a: Any, **k: Any) -> bool:
        ok = orig_put_snap(*a, **k)
        assert ok is True
        # Simulate disk segment loss during `put_snapshot` (removes `.pfxd` without touching `.pfxs`).
        with ds_b._lock:
            ds_b._remove_entry_unlocked(k4, unlink_file=True, count_eviction=False)
        return True

    with monkeypatch.context() as mp:
        mp.setattr(ds_b, "put_snapshot", _breaking_put_snap)
        with pt_b._lock:
            ok_post = pt_b._spill_segment_unlocked(
                k4, evict_from_ram=True, override_snapshot=snap_arr, override_snapshot_bytes=snap_arr.nbytes,
                require_snapshot_if_tree_has_snapshots=False,
            )
    assert ok_post is False
    assert k4 in pt_b._nodes, "Post-check failed to protect RAM when disk chain broke mid-put_snapshot!"
    assert ds_b.peek_snapshot(k4) is None, "Post-check left orphaned .pfxs on disk after broken chain!"
    _assert_tree_invariants(pt_b)
    ds_b.close()
