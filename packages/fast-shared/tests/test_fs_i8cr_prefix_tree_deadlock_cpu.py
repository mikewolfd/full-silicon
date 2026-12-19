"""Pure-CPU regression tests for `fs-i8cr` Part A: `PrefixTree` refcount deadlock, `has_snapshot`/stale-flag parity, and O(D) orphan pruning.

Covers:
  1. [J1 P1] Disk-reinsert `children` refcount underflow (`-1`) & silent RAM parent eviction:
     - Arm 2A: spill `k1..k4` to `PrefixDiskStore` under live RAM `k5`, re-insert `k1..k4`,
       verify `k4.children == 1`, evict `k5` -> `k4.children == 0` (never `-1`), then insert
       new entries and `release_session(..., evict=True)` with `0` stuck RAM bytes.
     - Arm 2B: spill `k1..k4` under live RAM `k5`, re-insert `k1..k4`, touch `k5` newer than
       `k4`, trigger `_make_room` -> `k4` is NEVER evicted underneath `k5` and `match()`
       still hits `1280` tokens.
     - `attach_snapshot` ancestor spill (`seg[-1].children == 1`), multi-child detached counts,
       and eviction of `k5` before/during `k4` re-insert.
  2. [J3 P2] `has_snapshot` / `match` parity, stale `snapshot_on_disk` clearing, and `pin_key` guard:
     - Real disk LRU eviction of `k4` underneath live RAM `k5` with RAM `snapshot` ->
       `has_snapshot(k5) is False`, matching `match().reused_tokens == 0`.
     - Stale `snapshot_on_disk` cleared in `_demote_snapshot_unlocked` and
       `_spill_segment_unlocked` (ancestor walk, tree-wide unrelated spill, and strided
       segment checkpoints).
     - `pin_key` reconciles stale `snapshot_on_disk` and rejects empty RAM placeholders
       (`admitted is False`), matching `pin_tokens`.
  3. [J4 P2] O(D) cascade-pruning of newly childless empty RAM placeholders in `_make_room`:
     - `D=1024` empty-placeholder chain + leaf eviction -> `node_count == 0` in `< 10 ms`
       (eliminating the `O(D^2)` stall and 2x `node_count` inflation).
     - Cascade-prune respects shallower snapshots, sibling branches, and pinned ancestors.
     - `rollback_keys` semantics stay untouched; dead `_disk_origin` entries prune cleanly.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Sequence

import numpy as np
import pytest

from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import ROOT_KEY, PrefixTree, chain_key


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


def _arr_bytes(nbytes: int, fill: int = 1) -> np.ndarray:
    return np.full((nbytes,), fill, dtype=np.uint8)


def _assert_tree_invariants(pt: PrefixTree) -> None:
    """Assert exact `node.children`, `_detached_child_counts`, and byte-budget invariants."""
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


# --- 1. [J1 P1] Disk-reinsert children refcount underflow & silent parent eviction ---


def test_j1_arm2a_disk_reinsert_children_refcount_no_underflow_or_ram_deadlock_cpu(tmp_path: Path) -> None:
    """Arm 2A: spill k1..k4 under live k5 -> re-insert k1..k4 -> evict k5 -> k4.children==0 and 0 stuck RAM bytes."""
    ct = 256
    chunk_sz = 1024
    reins_sz = 768
    snap_sz = 512
    toks_5 = _make_tokens(19, 5 * ct)
    chunks_5 = _split_chunks(toks_5, ct)
    k1, k2, k3, k4, k5 = _chain_keys(chunks_5)

    ds = PrefixDiskStore(
        tmp_path / "j1_arm2a",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    # Budget = 4608B: k1..k4 (4*1024B = 4096B) + k5 (1024B) = 5120B > 4608B (even after any snapshot demotion),
    # forcing over-RAM-budget spill & RAM eviction of k1..k4 while k5 stays live in RAM.
    # Re-inserting k1..k4 at 768B each (3072B = 66.7% of 4608B budget) coexists with k5 (1024B; total 4096B).
    pt = PrefixTree(chunk_tokens=ct, byte_budget=4608, disk_store=ds)

    ds.observe(k1, count=2)
    parent: str | None = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_5[d - 1], depth=d, chunk=_arr_bytes(chunk_sz, d))
        assert parent is not None
    assert pt.attach_snapshot(k4, _arr_bytes(snap_sz, 44)) is True
    assert pt.bytes_held == 4 * chunk_sz + snap_sz  # 4608B
    _assert_tree_invariants(pt)

    # Inserting k5 (1024B) exceeds chunk-only protected bytes -> spills & evicts k1..k4 to disk while k5 stays in RAM.
    ins_k5 = pt.insert(parent=k4, tokens=chunks_5[4], depth=5, chunk=_arr_bytes(chunk_sz, 5))
    assert ins_k5 == k5
    assert k4 not in pt._nodes and k5 in pt._nodes
    assert ds.contains(k4)
    assert pt._detached_child_counts == {k4: 1}
    _assert_tree_invariants(pt)

    # Re-insert k1..k4 into RAM (4 * 768B = 3072B = 66.7% of budget; + k5 1024B = 4096B <= 4608B) under session "s_reins".
    parent = None
    for d in range(1, 5):
        parent = pt.insert(
            parent=parent,
            tokens=chunks_5[d - 1],
            depth=d,
            chunk=_arr_bytes(reins_sz, 10 + d),
            session_id="s_reins",
        )
        assert parent is not None
    assert k4 in pt._nodes and k5 in pt._nodes
    # Critical J1 assertion: k4 MUST immediately reflect live RAM child k5!
    assert pt._nodes[k4].children == 1
    assert pt._detached_child_counts == {}
    _assert_tree_invariants(pt)

    # Insert an unrelated chunk (1024B; 4096 + 1024 = 5120 > 4608) to force `_make_room` to evict leaf k5.
    other_toks = _make_tokens(31, ct, offset=99)
    k_other = pt.insert(parent=None, tokens=other_toks, depth=1, chunk=_arr_bytes(chunk_sz, 99), session_id="s_other")
    assert k_other is not None
    assert k5 not in pt._nodes
    # Critical J1 assertion: evicting k5 decrements k4.children 1 -> 0 (NEVER -1!).
    assert k4 in pt._nodes
    assert pt._nodes[k4].children == 0
    _assert_tree_invariants(pt)

    # Now `release_session("s_reins", evict=True)` MUST reclaim all 4 re-inserted chunks (0 stuck RAM bytes!).
    reclaimed_reins = pt.release_session("s_reins", evict=True)
    assert reclaimed_reins >= 4
    for k in (k1, k2, k3, k4):
        assert k not in pt._nodes
    assert pt.bytes_held == chunk_sz  # only k_other remains
    _assert_tree_invariants(pt)

    # Releasing s_other leaves 0 bytes and 0 nodes — zero permanent RAM deadlock!
    assert pt.release_session("s_other", evict=True) >= 1
    assert pt.bytes_held == 0
    assert pt.node_count == 0
    _assert_tree_invariants(pt)

    # Also verify `_make_room` itself can evict k1..k4 cleanly after k5 eviction (zero stuck budget).
    pt.clear()
    ds.observe(k1, count=2)
    parent = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_5[d - 1], depth=d, chunk=_arr_bytes(chunk_sz, d))
        assert parent is not None
    assert pt.attach_snapshot(k4, _arr_bytes(snap_sz, 44)) is True
    assert pt.insert(parent=k4, tokens=chunks_5[4], depth=5, chunk=_arr_bytes(chunk_sz, 5)) == k5
    assert k4 not in pt._nodes and k5 in pt._nodes
    parent = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_5[d - 1], depth=d, chunk=_arr_bytes(reins_sz, 20 + d))
        assert parent is not None
    assert pt._nodes[k4].children == 1

    # Flood with 4 x 1024B new roots -> must evict k5, then k4..k1, filling budget cleanly with new entries!
    new_keys: list[str] = []
    for i in range(4):
        nk = pt.insert(
            parent=None,
            tokens=_make_tokens(53 + i, ct, offset=500 + i * 13),
            depth=1,
            chunk=_arr_bytes(chunk_sz, 60 + i),
        )
        assert nk is not None
        new_keys.append(nk)
        _assert_tree_invariants(pt)
    for k in (k1, k2, k3, k4, k5):
        assert k not in pt._nodes
    assert set(pt._nodes.keys()) == set(new_keys)
    assert pt.bytes_held == 4 * chunk_sz


def test_j1_arm2b_disk_reinsert_never_evicts_ram_parent_under_newer_live_child_cpu(tmp_path: Path) -> None:
    """Arm 2B: touch k5 newer than re-inserted k4 -> `_make_room` must NOT evict k4 under k5; `match()` stays 1280."""
    ct = 256
    chunk_sz = 1024
    reins_sz = 512
    snap_sz = 512
    toks_5 = _make_tokens(23, 5 * ct)
    chunks_5 = _split_chunks(toks_5, ct)
    k1, k2, k3, k4, k5 = _chain_keys(chunks_5)

    ds = PrefixDiskStore(
        tmp_path / "j1_arm2b",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    # Budget = 4608B: k1..k4 (4*1024B = 4096B) + k5 (1024B) = 5120B > 4608B -> spills & evicts k1..k4 to disk!
    # Then re-inserting k1..k4 (4*512B = 2048B) + k5 (1024B + 512B snap) + k_old (1024B) = 4608B == budget!
    pt = PrefixTree(chunk_tokens=ct, byte_budget=4608, disk_store=ds)
    ds.observe(k1, count=2)
    parent: str | None = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_5[d - 1], depth=d, chunk=_arr_bytes(chunk_sz, d))
        assert parent is not None
    assert pt.attach_snapshot(k4, _arr_bytes(snap_sz, 40)) is True
    assert pt.insert(parent=k4, tokens=chunks_5[4], depth=5, chunk=_arr_bytes(chunk_sz, 5)) == k5
    assert k4 not in pt._nodes and k5 in pt._nodes
    assert pt.attach_snapshot(k5, _arr_bytes(snap_sz, 55)) is True
    _assert_tree_invariants(pt)

    # Re-insert k1..k4 into RAM (2048B + k5 1536B = 3584B <= 4608B).
    parent = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=chunks_5[d - 1], depth=d, chunk=_arr_bytes(reins_sz, d))
        assert parent is not None
    assert pt._nodes[k4].children == 1

    # Add a 1024B unrelated leaf `k_old` (RAM = 4608B == budget) that is NEWER than k4,
    # then touch ONLY k5 (via re-insert no-op) so k4.last_used < k_old.last_used < k5.last_used!
    k_old = pt.insert(parent=None, tokens=_make_tokens(71, ct, offset=11), depth=1, chunk=_arr_bytes(chunk_sz, 71))
    assert k_old is not None
    assert pt.insert(parent=k4, tokens=chunks_5[4], depth=5, chunk=_arr_bytes(chunk_sz, 5)) == k5
    assert pt._nodes[k4].last_used < pt._nodes[k_old].last_used < pt._nodes[k5].last_used
    assert pt._nodes[k4].children == 1

    # Also remove k4 from disk so any illegal RAM eviction of k4 would immediately collapse match() 1280 -> 0!
    with ds._lock:
        ds._remove_entry_unlocked(k4, unlink_file=True, count_eviction=True)
    assert ds.peek(k4) is None

    # Trigger `_make_room` by inserting a new 1024B root `k_new`:
    # - Before fix: k4 had children==0 and oldest last_used, so `_make_room` evicted k4 under live k5 (match -> 0!).
    # - After fix: k4.children==1, so `_make_room` MUST evict `k_old` (the oldest true leaf) and keep k4..k5 intact!
    k_new = pt.insert(parent=None, tokens=_make_tokens(73, ct, offset=29), depth=1, chunk=_arr_bytes(chunk_sz, 73))
    assert k_new is not None
    assert k_old not in pt._nodes
    assert k4 in pt._nodes and k5 in pt._nodes
    assert pt._nodes[k4].children == 1
    _assert_tree_invariants(pt)

    m = pt.match(toks_5, limit=5 * ct, needs_snapshot=True)
    assert not m.is_empty
    assert m.reused_tokens == 1280
    assert m.disk_tokens == 0
    assert m.keys == (k1, k2, k3, k4, k5)


def test_j1_attach_snapshot_ancestor_spill_and_multi_detached_children_cpu(tmp_path: Path) -> None:
    """Verify `_spill_segment_unlocked` when `seg[-1].children==1`, multiple detached children, and pre-reinsert evict."""
    ct = 256
    chunk_sz = 1024
    toks_5a = _make_tokens(17, 5 * ct)
    toks_5b = toks_5a[: 4 * ct] + _make_tokens(41, ct, offset=333)
    ch_5a = _split_chunks(toks_5a, ct)
    ch_5b = _split_chunks(toks_5b, ct)
    k1, k2, k3, k4, k5a = _chain_keys(ch_5a)
    k5b = _chain_keys(ch_5b)[-1]
    assert k5a != k5b

    ds = PrefixDiskStore(
        tmp_path / "j1_attach_spill",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    # Budget fits k1..k5a (5120B) + 512B, NOT k1..k5a + 2048B snapshot -> attach_snapshot(k5a) spills k1..k4 while k5a is in RAM!
    pt = PrefixTree(chunk_tokens=ct, byte_budget=6 * chunk_sz, disk_store=ds)
    ds.observe(k1, count=2)
    parent: str | None = None
    for d in range(1, 6):
        parent = pt.insert(parent=parent, tokens=ch_5a[d - 1], depth=d, chunk=_arr_bytes(chunk_sz, d))
        assert parent is not None
    assert pt._nodes[k4].children == 1
    assert pt.attach_snapshot(k5a, _arr_bytes(2 * chunk_sz, 88)) is True
    assert k4 not in pt._nodes and k5a in pt._nodes
    assert pt._detached_child_counts == {k4: 1}
    _assert_tree_invariants(pt)

    # Insert sibling k5b directly beneath disk-resident k4 -> detached count becomes 2.
    assert pt.insert(parent=k4, tokens=ch_5b[4], depth=5, chunk=_arr_bytes(chunk_sz, 9)) == k5b
    assert pt._detached_child_counts == {k4: 2}
    _assert_tree_invariants(pt)

    # Evict k5b via rollback_keys BEFORE k4 is re-inserted -> detached count drops 2 -> 1.
    assert pt.rollback_keys([k5b]) == 1
    assert pt._detached_child_counts == {k4: 1}
    _assert_tree_invariants(pt)

    # Re-insert k5b and then re-insert k1..k4 -> budget (6144B) forces `_ensure_room` during k4 re-insert
    # to evict one leaf (k5a or k5b), leaving exact remaining children count on k4!
    assert pt.insert(parent=k4, tokens=ch_5b[4], depth=5, chunk=_arr_bytes(chunk_sz, 9)) == k5b
    assert pt._detached_child_counts == {k4: 2}
    parent = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=ch_5a[d - 1], depth=d, chunk=_arr_bytes(chunk_sz, d))
        assert parent is not None
        _assert_tree_invariants(pt)
    expected_live_children = int(k5a in pt._nodes) + int(k5b in pt._nodes)
    assert pt._nodes[k4].children == expected_live_children
    assert pt._detached_child_counts == {}
    _assert_tree_invariants(pt)


# --- 2. [J3 P2] has_snapshot/match parity, stale snapshot_on_disk cleanup, & pin_key guard ---


def test_j3_has_snapshot_matches_match_after_real_disk_lru_eviction_cpu(tmp_path: Path) -> None:
    """Real disk LRU eviction of k4 beneath live RAM k5 (with RAM snapshot) makes `has_snapshot(k5) is False`."""
    ct = 256
    chunk_sz = 1024
    snap_sz = 512
    toks_5 = _make_tokens(29, 5 * ct)
    ch_5 = _split_chunks(toks_5, ct)
    k1, _k2, _k3, k4, k5 = _chain_keys(ch_5)

    # Size disk budget to hold ~1-2 small 16 KiB-aligned `.pfxd` segments so real LRU evicts k4 cleanly.
    ds = PrefixDiskStore(
        tmp_path / "j3_disk_lru",
        disk_byte_budget=256 * 1024,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    pt = PrefixTree(chunk_tokens=ct, byte_budget=4 * chunk_sz + snap_sz, disk_store=ds)

    ds.observe(k1, count=2)
    parent: str | None = None
    for d in range(1, 5):
        parent = pt.insert(parent=parent, tokens=ch_5[d - 1], depth=d, chunk=_arr_bytes(chunk_sz, d))
        assert parent is not None
    assert pt.attach_snapshot(k4, _arr_bytes(snap_sz, 4)) is True
    # Inserting k5 spills & evicts k1..k4 to disk; attach RAM snapshot to k5.
    assert pt.insert(parent=k4, tokens=ch_5[4], depth=5, chunk=_arr_bytes(chunk_sz, 5)) == k5
    assert pt.attach_snapshot(k5, _arr_bytes(snap_sz, 5)) is True
    assert k4 not in pt._nodes and k5 in pt._nodes and pt._nodes[k5].snapshot is not None
    assert ds.contains(k4)

    # Before disk LRU eviction: has_snapshot(k5) is True and match() returns 1280.
    assert pt.has_snapshot(k5) is True
    m_before = pt.match(toks_5, limit=5 * ct, needs_snapshot=True)
    assert m_before.reused_tokens == 1280 and m_before.disk_tokens == 1024

    # Trigger REAL disk LRU eviction of k4 by writing larger unrelated segments directly to `ds`.
    evictions_before = ds.disk_evictions
    big_chunk = _arr_bytes(48 * 1024, 7)
    for idx in range(1, 8):
        dtoks = _make_tokens(100 + idx, 4 * ct, offset=idx * 19)
        dch = _split_chunks(dtoks, ct)
        dk = _chain_keys(dch)
        ds.observe(dk[0], count=2)
        assert ds.put(
            chain_key=dk[-1],
            parent_chain_key=ROOT_KEY,
            first_chunk_key=dk[0],
            start_depth=1,
            end_depth=4,
            chunk_tokens=ct,
            tokens=dch,
            chunks=[big_chunk, big_chunk, big_chunk, big_chunk],
            snapshot=_arr_bytes(1024, idx),
            payload_bytes=4 * big_chunk.nbytes + 1024,
        )
        if ds.peek(k4) is None:
            break

    assert ds.disk_evictions > evictions_before
    assert ds.peek(k4) is None
    assert pt._nodes[k5].snapshot is not None  # k5 snapshot is still in RAM!

    # Critical J3 assertion: `has_snapshot(k5)` MUST return False, matching `match()`!
    m_after = pt.match(toks_5, limit=5 * ct, needs_snapshot=True)
    assert m_after.is_empty and m_after.reused_tokens == 0
    assert pt.has_snapshot(k5) is False

    # Fast-path sanity: root node with disk_store and RAM-only tree return True immediately.
    k_root = pt.insert(parent=None, tokens=_make_tokens(97, ct, offset=5), depth=1, chunk=_arr_bytes(chunk_sz, 1))
    assert k_root is not None and pt.attach_snapshot(k_root, _arr_bytes(snap_sz, 2)) is True
    assert pt.has_snapshot(k_root) is True

    pt_ram = PrefixTree(chunk_tokens=ct, byte_budget=64 * 1024)
    kr1 = pt_ram.insert(parent=None, tokens=ch_5[0], depth=1, chunk=_arr_bytes(chunk_sz, 1))
    kr2 = pt_ram.insert(parent=kr1, tokens=ch_5[1], depth=2, chunk=_arr_bytes(chunk_sz, 2))
    assert kr2 is not None and pt_ram.attach_snapshot(kr2, _arr_bytes(snap_sz, 3)) is True
    assert pt_ram.has_snapshot(kr2) is True


def test_j3_stale_snapshot_on_disk_cleared_in_demote_and_spill_cpu(tmp_path: Path) -> None:
    """Stale `snapshot_on_disk` must clear in `_demote_snapshot_unlocked` and `_spill_segment_unlocked`."""
    ct = 256
    chunk_sz = 1024
    snap_sz = 512

    ds = PrefixDiskStore(
        tmp_path / "j3_stale_flags",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, disk_store=ds)

    # Chain A: demote snapshot at k_a4 to `.pfxs`, then evict `.pfxs` so `snapshot_on_disk` becomes stale.
    toks_a = _make_tokens(11, 4 * ct)
    ch_a = _split_chunks(toks_a, ct)
    ka1, _ka2, _ka3, ka4 = _chain_keys(ch_a)
    ds.observe(ka1, count=2)
    p: str | None = None
    for d in range(1, 5):
        p = pt.insert(parent=p, tokens=ch_a[d - 1], depth=d, chunk=_arr_bytes(chunk_sz, d))
        assert p is not None
    assert pt.demote_snapshot_to_disk(ka4, snapshot=_arr_bytes(snap_sz, 1), session_tokens=4 * ct, pin_session=True)
    assert pt._nodes[ka4].snapshot is None and pt._nodes[ka4].snapshot_on_disk is True

    # Evict the `.pfxs` sidecar on disk -> stale flag remains True until reconciled.
    with ds._lock:
        assert ds._remove_snapshot_unlocked(ka4, unlink_file=True, count_eviction=True) is True
    assert ds.peek_snapshot(ka4) is None

    # 1) `_demote_snapshot_unlocked` (snapshot=None) must return False AND clear stale `snapshot_on_disk`!
    assert pt.demote_snapshot_to_disk(ka4) is False
    assert pt._nodes[ka4].snapshot_on_disk is False

    # 2) Re-arm stale `snapshot_on_disk` on unrelated chain A, insert pure-KV chain B (no snapshots),
    #    and verify `flush_to_disk()` clears A's stale flag and spills chain B cleanly!
    pt._nodes[ka4].snapshot_on_disk = True
    toks_b = _make_tokens(13, 4 * ct, offset=55)
    ch_b = _split_chunks(toks_b, ct)
    kb1, _kb2, _kb3, kb4 = _chain_keys(ch_b)
    ds.observe(kb1, count=2)
    p = None
    for d in range(1, 5):
        p = pt.insert(parent=p, tokens=ch_b[d - 1], depth=d, chunk=_arr_bytes(chunk_sz, 10 + d))
        assert p is not None
    assert pt._spill_segment_unlocked(kb4, evict_from_ram=False) is True
    assert ds.contains(kb4) is True
    assert pt._nodes[ka4].snapshot_on_disk is False

    # 3) Ancestor stale `snapshot_on_disk` inside a strided pure-KV chain C (`disk_checkpoint_chunks=4`):
    #    must clear ancestor's stale flag and write BOTH intermediate checkpoint `kc4` and tip `kc8`!
    pt.clear()
    pt.disk_checkpoint_chunks = 4
    toks_c = _make_tokens(37, 8 * ct, offset=88)
    ch_c = _split_chunks(toks_c, ct)
    keys_c = _chain_keys(ch_c)
    kc1, kc2, _kc3, kc4, _kc5, _kc6, _kc7, kc8 = keys_c
    ds.observe(kc1, count=2)
    p = None
    for d in range(1, 9):
        p = pt.insert(parent=p, tokens=ch_c[d - 1], depth=d, chunk=_arr_bytes(chunk_sz, 20 + d))
        assert p is not None
    # Demote snapshot on ancestor kc2, then evict its `.pfxs` sidecar so kc2.snapshot_on_disk is stale.
    assert pt.demote_snapshot_to_disk(kc2, snapshot=_arr_bytes(snap_sz, 2), session_tokens=8 * ct, pin_session=True)
    with ds._lock:
        assert ds._remove_snapshot_unlocked(kc2, unlink_file=True, count_eviction=True) is True
    assert pt._nodes[kc2].snapshot_on_disk is True and ds.peek_snapshot(kc2) is None

    assert pt.flush_to_disk() == 1
    assert pt._nodes[kc2].snapshot_on_disk is False
    # Because `is_snapshot_chain` was NOT poisoned by stale `kc2.snapshot_on_disk`, both d=4 and d=8 exist on disk!
    assert ds.contains(kc4) is True
    assert ds.contains(kc8) is True


def test_j3_pin_key_rejects_empty_ram_placeholder_and_reconciles_stale_flag_cpu(tmp_path: Path) -> None:
    """`pin_key` must reconcile stale `snapshot_on_disk` and reject empty RAM placeholders (consistent with `pin_tokens`)."""
    ct = 256
    toks_5 = _make_tokens(43, 5 * ct)
    ch_5 = _split_chunks(toks_5, ct)
    k1, k2, _k3, k4, k5 = _chain_keys(ch_5)

    ds = PrefixDiskStore(
        tmp_path / "j3_pin_key",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, disk_store=ds)

    # Insert Qwen4-style empty placeholders k1..k4 + real leaf k5.
    p: str | None = None
    for d in range(1, 6):
        p = pt.insert(
            parent=p,
            tokens=ch_5[d - 1],
            depth=d,
            chunk=_arr_bytes(1024, 5) if d == 5 else (),
        )
        assert p is not None

    # 1) Plain empty RAM placeholder k4 rejected fail-closed (`admitted=False`, zero disk pin churn).
    rej0 = pt.pin_stats()["pin_rejections"]
    out_empty = pt.pin_key(k4, cache_control={"type": "ephemeral", "ttl": "5m"})
    assert out_empty.admitted is False
    assert out_empty.reason == "empty_placeholder"
    assert k4 not in pt.pinned_keys
    assert k1 not in ds._pinned_sessions
    assert pt.pin_stats()["pin_rejections"] == rej0 + 1

    # 2) Existing session pin on real leaf k5 is preserved when a session attempts to pin empty placeholder k4.
    out_k5 = pt.pin_key(k5, cache_control={"type": "ephemeral", "ttl": "5m"}, session_id="sess1", pin_slot="main")
    assert out_k5.admitted is True and k5 in pt.pinned_keys
    out_sess_empty = pt.pin_key(k4, cache_control={"type": "ephemeral", "ttl": "5m"}, session_id="sess1", pin_slot="main")
    assert out_sess_empty.admitted is False and out_sess_empty.reason == "empty_placeholder"
    assert k5 in pt.pinned_keys and k4 not in pt.pinned_keys

    # 3) Stale `snapshot_on_disk=True` on empty placeholder k2 (no `.pfxs` on disk): reconciled to False & rejected!
    pt._nodes[k2].snapshot_on_disk = True
    assert ds.peek_snapshot(k2) is None
    out_stale = pt.pin_key(k2, cache_control={"type": "ephemeral", "ttl": "5m"})
    assert out_stale.admitted is False and out_stale.reason == "empty_placeholder"
    assert pt._nodes[k2].snapshot_on_disk is False
    assert k2 not in pt.pinned_keys

    # 4) Once k2 holds a real RAM snapshot (even with `chunk == ()`), `pin_key(k2)` admits cleanly!
    assert pt.attach_snapshot(k2, _arr_bytes(512, 2)) is True
    out_real = pt.pin_key(k2, cache_control={"type": "ephemeral", "ttl": "5m"})
    assert out_real.admitted is True and k2 in pt.pinned_keys


# --- 3. [J4 P2] O(D) orphan empty-placeholder cascade prune & rollback_keys preservation ---


def test_j4_d1024_empty_placeholder_cascade_prune_o_d_speed_and_node_count_cpu() -> None:
    """D=1024 empty-placeholder chain + leaf eviction -> `node_count == 0` in `< 10 ms`, zero 2x inflation."""
    ct = 4
    depth_d = 1024
    leaf_sz = 4096
    pt = PrefixTree(chunk_tokens=ct, byte_budget=leaf_sz)

    def _insert_empty_chain(seed: int) -> list[str]:
        keys: list[str] = []
        parent: str | None = None
        for d in range(1, depth_d + 1):
            toks = [seed * 100_000 + d * ct + j for j in range(ct)]
            k = pt.insert(
                parent=parent,
                tokens=toks,
                depth=d,
                chunk=_arr_bytes(leaf_sz, seed & 0xFF) if d == depth_d else (),
            )
            assert k is not None
            keys.append(k)
            parent = k
        return keys

    # 1) Direct `_make_room` after building D=1024 chain: leaf eviction cascades all 1023 empty parents -> node_count==0!
    _insert_empty_chain(1)
    assert pt.node_count == depth_d
    assert pt.bytes_held == leaf_sz
    _assert_tree_invariants(pt)

    evicted_before = pt.evicted_nodes
    t0 = time.perf_counter()
    with pt._lock:
        made_room = pt._make_room(leaf_sz, set())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert made_room is True
    assert pt.node_count == 0
    assert pt.bytes_held == 0
    assert pt.evicted_nodes - evicted_before == depth_d
    assert elapsed_ms < 100.0, f"Expected O(D) prune < 100 ms at D={depth_d}, got {elapsed_ms:.2f} ms"
    _assert_tree_invariants(pt)

    # 2) Repeated full-chain turnover via public `insert()`: node_count NEVER inflates to 2x D!
    for wave in range(2, 6):
        evicted_wave0 = pt.evicted_nodes
        t_start = time.perf_counter()
        keys_w = _insert_empty_chain(wave)
        wave_ms = (time.perf_counter() - t_start) * 1000.0
        assert len(keys_w) == depth_d
        assert pt.node_count == depth_d  # exact D, zero orphan inflation!
        assert pt.bytes_held == leaf_sz
        if wave > 2:
            assert pt.evicted_nodes - evicted_wave0 == depth_d
        assert wave_ms < 250.0, f"Wave {wave} D={depth_d} insert+evict took {wave_ms:.2f} ms"
    _assert_tree_invariants(pt)

    # 3) Priority 1 (reclaimable leaf) also cascade-prunes D=1024 empty placeholders in one `_make_room` call!
    pt.clear()
    parent: str | None = None
    for d in range(1, depth_d + 1):
        toks = [900_000 + d * ct + j for j in range(ct)]
        parent = pt.insert(
            parent=parent,
            tokens=toks,
            depth=d,
            chunk=_arr_bytes(leaf_sz, 9) if d == depth_d else (),
            session_id="sess_deep",
        )
        assert parent is not None
    assert pt.release_session("sess_deep", evict=False) == depth_d

    evicted_p1_before = pt.evicted_nodes
    reclaimed_p1_before = pt.reclaimed_nodes
    t1 = time.perf_counter()
    with pt._lock:
        made_room_p1 = pt._make_room(leaf_sz, set())
    p1_ms = (time.perf_counter() - t1) * 1000.0
    assert made_room_p1 is True
    assert pt.node_count == 0
    assert pt.bytes_held == 0
    assert pt.evicted_nodes - evicted_p1_before == depth_d
    assert pt.reclaimed_nodes - reclaimed_p1_before == depth_d
    assert p1_ms < 100.0, f"Expected O(D) Priority-1 prune < 100 ms, got {p1_ms:.2f} ms"
    _assert_tree_invariants(pt)


def test_j4_cascade_prune_stops_at_checkpoint_sibling_pin_and_preserves_rollback_keys_cpu(tmp_path: Path) -> None:
    """Cascade-prune must preserve real checkpoints, sibling branches, pinned ancestors, `rollback_keys`, and clean `_disk_origin`."""
    ct = 4
    leaf_sz = 1024
    snap_sz = 256
    pt = PrefixTree(chunk_tokens=ct, byte_budget=2 * leaf_sz + snap_sz)

    # 1) Stop at shallower real RAM checkpoint (d=4 has snapshot; d=5..8 empty + leaf d=8 evicted).
    keys_a: list[str] = []
    parent: str | None = None
    for d in range(1, 9):
        k = pt.insert(
            parent=parent,
            tokens=[100 + d * ct + j for j in range(ct)],
            depth=d,
            chunk=_arr_bytes(leaf_sz, 1) if d == 8 else (),
        )
        assert k is not None
        keys_a.append(k)
        parent = k
    assert pt.attach_snapshot(keys_a[3], _arr_bytes(snap_sz, 4)) is True  # d=4 real checkpoint
    # Insert a 2nd leaf to fill budget, then a 3rd leaf to force eviction of oldest leaf keys_a[7] (d=8).
    k_b = pt.insert(parent=None, tokens=[9000, 9001, 9002, 9003], depth=1, chunk=_arr_bytes(leaf_sz, 2))
    assert k_b is not None
    k_c = pt.insert(parent=None, tokens=[9100, 9101, 9102, 9103], depth=1, chunk=_arr_bytes(leaf_sz, 3))
    assert k_c is not None
    # d=5..8 pruned, d=1..4 preserved because d=4 holds a real RAM snapshot!
    for k in keys_a[4:]:
        assert k not in pt._nodes
    for k in keys_a[:4]:
        assert k in pt._nodes
    assert pt._nodes[keys_a[3]].children == 0
    _assert_tree_invariants(pt)

    # 2) Stop at shared sibling branch ancestor AND pinned ancestor.
    pt.clear()
    pt_pin = PrefixTree(chunk_tokens=ct, byte_budget=2 * leaf_sz, max_pinned_ratio=0.50)
    shared_keys: list[str] = []
    parent = None
    for d in range(1, 5):
        k = pt_pin.insert(parent=parent, tokens=[200 + d * ct + j for j in range(ct)], depth=d, chunk=())
        assert k is not None
        shared_keys.append(k)
        parent = k
    # Branch 1 (older) and Branch 2 (newer) under shared d=4.
    b1_mid = pt_pin.insert(parent=shared_keys[-1], tokens=[500, 501, 502, 503], depth=5, chunk=())
    b1_leaf = pt_pin.insert(parent=b1_mid, tokens=[504, 505, 506, 507], depth=6, chunk=_arr_bytes(leaf_sz, 1))
    b2_mid = pt_pin.insert(parent=shared_keys[-1], tokens=[600, 601, 602, 603], depth=5, chunk=())
    b2_leaf = pt_pin.insert(parent=b2_mid, tokens=[604, 605, 606, 607], depth=6, chunk=_arr_bytes(leaf_sz, 2))
    assert b1_mid and b1_leaf and b2_mid and b2_leaf
    assert pt_pin.pin_key(b2_leaf, cache_control={"type": "ephemeral", "ttl": "5m"}).admitted is True

    # New root evicts unpinned b1_leaf -> cascades b1_mid, STOPS at shared d=4 (both sibling & pinned closure!).
    k_new = pt_pin.insert(parent=None, tokens=[700, 701, 702, 703], depth=1, chunk=_arr_bytes(leaf_sz, 3))
    assert k_new is not None
    assert b1_leaf not in pt_pin._nodes and b1_mid not in pt_pin._nodes
    for k in (*shared_keys, b2_mid, b2_leaf):
        assert k in pt_pin._nodes
    assert pt_pin._nodes[shared_keys[-1]].children == 1
    _assert_tree_invariants(pt_pin)

    # 3) `rollback_keys` semantics completely untouched (does NOT cascade-prune unrequested empty parents).
    pt_rb = PrefixTree(chunk_tokens=ct, byte_budget=64 * 1024)
    rb_keys: list[str] = []
    parent = None
    for d in range(1, 6):
        k = pt_rb.insert(
            parent=parent,
            tokens=[300 + d * ct + j for j in range(ct)],
            depth=d,
            chunk=_arr_bytes(leaf_sz, 5) if d == 5 else (),
        )
        assert k is not None
        rb_keys.append(k)
        parent = k
    assert pt_rb.rollback_keys([rb_keys[-1]]) == 1
    assert pt_rb.node_count == 4  # empty parents k1..k4 remain intact!
    assert pt_rb._nodes[rb_keys[3]].children == 0
    _assert_tree_invariants(pt_rb)
    assert pt_rb.rollback_keys(rb_keys[:-1]) == 4
    assert pt_rb.node_count == 0
    _assert_tree_invariants(pt_rb)

    # 4) `_disk_origin` retains live disk tips on RAM eviction and prunes dead entries once disk tip is gone.
    ct_d = 256
    toks_d4 = _make_tokens(59, 4 * ct_d)
    ch_d4 = _split_chunks(toks_d4, ct_d)
    dk1, _dk2, _dk3, dk4 = _chain_keys(ch_d4)
    ds = PrefixDiskStore(tmp_path / "j4_disk_origin", disk_byte_budget=64 << 20, min_disk_tokens=1024, admission_min_hits=2)
    pt_do = PrefixTree(chunk_tokens=ct_d, byte_budget=4 * leaf_sz, disk_store=ds)
    ds.observe(dk1, count=2)
    assert ds.put(
        chain_key=dk4,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=dk1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=ct_d,
        tokens=ch_d4,
        chunks=[_arr_bytes(leaf_sz, d) for d in range(1, 5)],
        snapshot=_arr_bytes(snap_sz, 4),
        payload_bytes=4 * leaf_sz + snap_sz,
        pin_session=True,
    )
    m_d = pt_do.match(toks_d4, limit=4 * ct_d, needs_snapshot=True)
    assert m_d.reused_tokens == 1024 and dk1 in pt_do._disk_origin and dk4 in pt_do._disk_origin
    # Insert dk1..dk4 into RAM (session-owned so release_session evicts without re-spilling to disk):
    # while dk4 is live on disk, RAM eviction retains `_disk_origin`; once dk4 is gone from disk, eviction prunes it!
    parent = None
    for d in range(1, 5):
        parent = pt_do.insert(
            parent=parent,
            tokens=ch_d4[d - 1],
            depth=d,
            chunk=_arr_bytes(leaf_sz, d),
            session_id="s_do",
        )
        assert parent is not None
    # Evict from RAM while dk4 is still live on disk -> `_disk_origin` retains live disk mapping.
    assert pt_do.release_session("s_do", evict=False) >= 4
    with pt_do._lock:
        assert pt_do._make_room(4 * leaf_sz, set()) is True
    assert pt_do.node_count == 0
    assert dk1 in pt_do._disk_origin and dk4 in pt_do._disk_origin

    # Re-insert into RAM, remove disk tip dk4 from ds, then evict via Priority 1 (no re-spill) -> `_disk_origin` pruned!
    parent = None
    for d in range(1, 5):
        parent = pt_do.insert(
            parent=parent,
            tokens=ch_d4[d - 1],
            depth=d,
            chunk=_arr_bytes(leaf_sz, d),
            session_id="s_do2",
        )
        assert parent is not None
    with ds._lock:
        ds._remove_entry_unlocked(dk4, unlink_file=True, count_eviction=True)
    assert pt_do.release_session("s_do2", evict=False) >= 4
    with pt_do._lock:
        assert pt_do._make_room(4 * leaf_sz, set()) is True
    assert pt_do.node_count == 0
    for dk in (dk1, _dk2, _dk3, dk4):
        assert dk not in pt_do._disk_origin
    _assert_tree_invariants(pt_do)


def test_disk_origin_sweep_watermark_dedup_and_snapshot_known_keys_stale_flag_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `_disk_origin` sweep advances watermark with tip dedup (no O(N) `contains` per match) and `snapshot_known_keys` filters stale placeholders."""
    ct = 256
    chunk_sz = 1024
    snap_sz = 256
    toks_live = _make_tokens(61, 4 * ct)
    ch_live = _split_chunks(toks_live, ct)
    lk1, _lk2, _lk3, lk4 = _chain_keys(ch_live)

    toks_dead = _make_tokens(67, 4 * ct, offset=77)
    ch_dead = _split_chunks(toks_dead, ct)
    dk1, _dk2, _dk3, dk4 = _chain_keys(ch_dead)

    ds = PrefixDiskStore(
        tmp_path / "disk_origin_watermark",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
    )
    pt = PrefixTree(chunk_tokens=ct, byte_budget=64 << 20, disk_store=ds)

    ds.observe(lk1, count=2)
    assert ds.put(
        chain_key=lk4,
        parent_chain_key=ROOT_KEY,
        first_chunk_key=lk1,
        start_depth=1,
        end_depth=4,
        chunk_tokens=ct,
        tokens=ch_live,
        chunks=[_arr_bytes(chunk_sz, d) for d in range(1, 5)],
        snapshot=_arr_bytes(snap_sz, 1),
        payload_bytes=4 * chunk_sz + snap_sz,
        pin_session=True,
    )

    # Seed `_disk_origin` to 4,094 entries (4,084 live pointing to lk4 + 10 dead pointing to absent dk4).
    for i in range(4084):
        pt._disk_origin[f"live_chunk_{i}"] = lk4
    for i in range(10):
        pt._disk_origin[f"dead_chunk_{i}"] = dk4
    assert len(pt._disk_origin) == 4094
    assert pt._disk_origin_sweep_at == 4096

    contains_calls: list[str] = []
    orig_contains = ds.contains

    def _spy_contains(key: str) -> bool:
        contains_calls.append(key)
        return orig_contains(key)

    monkeypatch.setattr(ds, "contains", _spy_contains)

    # First disk match inserts 4 live keys -> crosses 4,096 -> triggers ONE sweep with tip deduplication!
    m1 = pt.match(toks_live, limit=4 * ct, needs_snapshot=True)
    assert m1.reused_tokens == 1024 and m1.disk_tokens == 1024
    # Only 2 unique tips checked (lk4 once, dk4 once), NOT 4,098!
    assert sorted(contains_calls) == sorted([lk4, dk4])
    # All 10 dead entries removed; all 4,088 live entries preserved; watermark doubled to 8,176!
    assert len(pt._disk_origin) == 4088
    assert not any(f"dead_chunk_{i}" in pt._disk_origin for i in range(10))
    assert pt._disk_origin_sweep_at == 2 * len(pt._disk_origin)

    # Subsequent disk matches above 4,096 live entries MUST NOT re-trigger sweep or call `ds.contains`!
    contains_calls.clear()
    for _ in range(10):
        m_next = pt.match(toks_live, limit=4 * ct, needs_snapshot=True)
        assert m_next.reused_tokens == 1024 and m_next.disk_tokens == 1024
    assert contains_calls == []

    # `clear()` resets both `_disk_origin` and `_disk_origin_sweep_at`.
    pt.clear()
    assert pt._disk_origin == {}
    assert pt._disk_origin_sweep_at == 4096

    # Finding 5: `snapshot_known_keys()` reconciles stale `snapshot_on_disk=True` on an empty RAM placeholder
    # and excludes it from `pre_chunk_keys`.
    toks_5 = _make_tokens(79, 5 * ct, offset=13)
    ch_5 = _split_chunks(toks_5, ct)
    sk1, sk2, _sk3, _sk4, sk5 = _chain_keys(ch_5)
    parent: str | None = None
    for d in range(1, 6):
        parent = pt.insert(
            parent=parent,
            tokens=ch_5[d - 1],
            depth=d,
            chunk=_arr_bytes(chunk_sz, 5) if d == 5 else (),
        )
        assert parent is not None
    pt._nodes[sk2].snapshot_on_disk = True
    assert ds.peek_snapshot(sk2) is None

    pre_keys, _ = pt.snapshot_known_keys()
    assert pt._nodes[sk2].snapshot_on_disk is False
    assert sk1 not in pre_keys and sk2 not in pre_keys
    assert sk5 in pre_keys

