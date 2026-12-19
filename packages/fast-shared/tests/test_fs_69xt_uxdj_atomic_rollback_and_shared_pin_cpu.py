"""Pure-CPU adversarial witness & live-contract tests for fs-69xt & fs-uxdj.

Covers:
1. Phase-transition atomic rollback (``fs-69xt``):
   - Adversarial failure-vs-fix witness modeling ``QSAIndexer32BCache.append_slots_blocks``
     across the ``slot_calibrated`` phase transition, staged block clear, and caller
     ``slot_n_blocks > orig_nb`` rollback guard: injects exceptions immediately BEFORE
     (``calibrate_slot_from_prefill``) AND immediately AFTER (``_encode_and_write_slots``)
     the phase transition, plus nested exceptions in rollback handlers -> proves non-atomic
     mutation permanently corrupts ``slot_calibrated=True`` / ``slot_n_blocks=0`` and
     defeats caller rollback, whereas atomic snapshot/restore preserves exact pre-failure
     invariants with zero orphaned state and bit-exact retry parity.
   - Live production ``QSAIndexer32BCache`` + ``BatchQSAKVCache`` (lazily MLX-guarded for
     Linux x86_64, CPU device only) exercising exception injection before and after
     calibration and verifying exact pre-failure restoration of ``slot_calibrated``,
     ``slot_n_blocks``, ``_slot_n_staged``, ``offsets``, and clean retry parity.
2. Multi-owner shared-store pin teardown (``fs-uxdj``):
   - Live production ``PrefixDiskStore`` + 2 sibling ``PrefixTree`` owners + live
     ``_pre_pin_tree_first_chunk`` / ``_release_unconsumed_disk_pre_pins`` (pure CPU,
     zero MLX): tear down / evict / fail owner A -> asserts owner B's live pins remain
     intact (zero premature unpinning!), and tearing down owner B cleans up remaining
     pins to exact 0.
   - Live production 2 sibling session owners sharing one ``PrefixTree`` + ``PrefixDiskStore``
     across budget-rejection failure, supersession, and teardown -> owner B intact until
     owner B tears down, then exact 0 remaining pins.
   - Adversarial multi-owner ``fs-uxdj`` uncoordinated-unpin vs group-coordinated-unpin +
     refresh-repin witness on real ``PrefixDiskStore`` + 2 real ``PrefixTree`` owners.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

from fast_shared.anthropic_api import (
    _pre_pin_tree_first_chunk,
    _release_unconsumed_disk_pre_pins,
)
from fast_shared.prefix_disk import PrefixDiskStore
from fast_shared.prefix_tree import ROOT_KEY, PrefixTree, chain_key


# ---------------------------------------------------------------------------
# 1. Phase-Transition Atomic Rollback Witness (fs-69xt, zero-MLX pure CPU)
# ---------------------------------------------------------------------------


@dataclass
class _SlotSnapshot:
    calibrated: bool
    n_blocks: int
    n_staged: int
    staging_blocks: list[np.ndarray]
    mu: np.ndarray | None
    encoded: list[np.ndarray]


class _CalibrationPhaseIndexerModel:
    """Pure-CPU model of QSAIndexer32BCache calibration phase transition & rollback."""

    def __init__(self, *, b_slots: int = 2, cal_blocks: int = 8, atomic: bool = True) -> None:
        self.b_slots = int(b_slots)
        self.cal_blocks = int(cal_blocks)
        self.atomic = bool(atomic)
        self.slot_calibrated: list[bool] = [False] * self.b_slots
        self.slot_n_blocks: list[int] = [0] * self.b_slots
        self._slot_n_staged: list[int] = [0] * self.b_slots
        self._slot_staging_k: list[list[np.ndarray]] = [[] for _ in range(self.b_slots)]
        self.mu_slots: list[np.ndarray | None] = [None] * self.b_slots
        self.encoded_keys: list[list[np.ndarray]] = [[] for _ in range(self.b_slots)]
        self.active_pins: set[tuple[int, int]] = set()
        self.fail_on_calibrate_slot: int | None = None
        self.fail_on_encode: type[BaseException] | None = None

    def _snapshot(self) -> tuple[list[_SlotSnapshot], set[tuple[int, int]]]:
        snaps = [
            _SlotSnapshot(
                calibrated=self.slot_calibrated[s],
                n_blocks=self.slot_n_blocks[s],
                n_staged=self._slot_n_staged[s],
                staging_blocks=[arr.copy() for arr in self._slot_staging_k[s]],
                mu=(None if self.mu_slots[s] is None else self.mu_slots[s].copy()),
                encoded=[arr.copy() for arr in self.encoded_keys[s]],
            )
            for s in range(self.b_slots)
        ]
        return snaps, set(self.active_pins)

    def _restore(self, snaps: list[_SlotSnapshot], pins: set[tuple[int, int]]) -> None:
        for s, snap in enumerate(snaps):
            self.slot_calibrated[s] = snap.calibrated
            self.slot_n_blocks[s] = snap.n_blocks
            self._slot_n_staged[s] = snap.n_staged
            self._slot_staging_k[s] = snap.staging_blocks
            self.mu_slots[s] = snap.mu
            self.encoded_keys[s] = snap.encoded
        self.active_pins = pins

    def calibrate_slot_from_prefill(self, slot_id: int, cal_k: np.ndarray) -> None:
        if self.fail_on_calibrate_slot == slot_id:
            raise MemoryError(f"synthetic OOM in calibrate_slot_from_prefill(slot={slot_id})")
        self.mu_slots[slot_id] = np.mean(cal_k, axis=0)
        self.slot_calibrated[slot_id] = True

    def _encode_and_write_slots(self, items: list[tuple[int, int, np.ndarray]]) -> None:
        if self.fail_on_encode is not None:
            raise self.fail_on_encode("synthetic failure in _encode_and_write_slots")
        for s, dst, k_2d in items:
            mu = self.mu_slots[s]
            assert mu is not None
            enc = (k_2d - mu[None, :]).copy()
            del self.encoded_keys[s][dst:]
            self.encoded_keys[s].extend(enc[i] for i in range(enc.shape[0]))
            for blk_i in range(dst, dst + enc.shape[0]):
                self.active_pins.add((s, blk_i))

    def append_slots_blocks(self, slot_blocks: list[tuple[int, np.ndarray]]) -> None:
        saved = self._snapshot() if self.atomic else None
        try:
            newly_ready: list[int] = []
            encode_items: list[tuple[int, int, np.ndarray]] = []
            for s, k_2d in slot_blocks:
                m = int(k_2d.shape[0])
                if m == 0:
                    continue
                if not self.slot_calibrated[s]:
                    self._slot_staging_k[s].append(k_2d.copy())
                    self._slot_n_staged[s] += m
                    self.slot_n_blocks[s] += m
                    if self._slot_n_staged[s] >= self.cal_blocks:
                        newly_ready.append(s)
                else:
                    encode_items.append((s, self.slot_n_blocks[s], k_2d.copy()))

            for s in newly_ready:
                all_k = np.concatenate(self._slot_staging_k[s], axis=0)
                self.calibrate_slot_from_prefill(s, all_k[: self.cal_blocks])
                self._slot_staging_k[s].clear()
                self._slot_n_staged[s] = 0
                self.slot_n_blocks[s] = 0
                encode_items.append((s, 0, all_k))

            if encode_items:
                self._encode_and_write_slots(encode_items)
                for s, dst, k_2d in encode_items:
                    self.slot_n_blocks[s] = dst + int(k_2d.shape[0])
        except BaseException:
            if saved is not None:
                self._restore(*saved)
            raise

    def rewind_slot(self, slot_id: int, new_n_blocks: int) -> None:
        if not self.slot_calibrated[slot_id]:
            if new_n_blocks == 0:
                self._slot_staging_k[slot_id].clear()
            else:
                all_k = np.concatenate(self._slot_staging_k[slot_id], axis=0)
                self._slot_staging_k[slot_id] = [all_k[:new_n_blocks]]
            self._slot_n_staged[slot_id] = new_n_blocks
        else:
            del self.encoded_keys[slot_id][new_n_blocks:]
            self.active_pins = {p for p in self.active_pins if not (p[0] == slot_id and p[1] >= new_n_blocks)}
        self.slot_n_blocks[slot_id] = new_n_blocks


def test_fs_69xt_phase_transition_before_and_after_atomic_rollback_witness_cpu() -> None:
    """Inject faults immediately BEFORE and AFTER slot_calibrated transition: buggy corrupts, atomic restores."""
    rng = np.random.default_rng(6901)
    k_pre = rng.standard_normal((6, 16))
    k_cross = rng.standard_normal((2, 16))
    k_post = rng.standard_normal((3, 16))

    # --- A. Buggy non-atomic ordering (open fs-69xt #1 hazard): ---
    # Mutating slot_calibrated=True and clearing staging BEFORE _encode_and_write_slots raises
    # leaves slot_calibrated=True with slot_n_blocks=0, staged=0, and fools caller's
    # `slot_n_blocks > orig_nb` (`0 > 6` is False) into skipping rollback!
    buggy = _CalibrationPhaseIndexerModel(b_slots=2, cal_blocks=8, atomic=False)
    buggy.append_slots_blocks([(0, k_pre)])
    orig_nb = buggy.slot_n_blocks[0]
    assert orig_nb == 6 and buggy.slot_calibrated == [False, False]

    buggy.fail_on_encode = MemoryError
    with pytest.raises(MemoryError, match="_encode_and_write_slots"):
        buggy.append_slots_blocks([(0, k_cross)])
    buggy.fail_on_encode = None
    assert buggy.slot_calibrated[0] is True  # phase flag leaked!
    assert buggy.slot_n_blocks[0] == 0  # wiped!
    assert buggy._slot_n_staged[0] == 0 and len(buggy._slot_staging_k[0]) == 0
    assert not (buggy.slot_n_blocks[0] > orig_nb)  # caller rollback guard bypassed!

    # --- B. Atomic transactional phase-transition fix: ---
    clean_ref = _CalibrationPhaseIndexerModel(b_slots=2, cal_blocks=8, atomic=True)
    clean_ref.append_slots_blocks([(0, k_pre), (1, k_pre)])
    clean_ref.append_slots_blocks([(0, k_cross), (1, k_cross)])
    clean_ref.append_slots_blocks([(0, k_post)])

    atomic = _CalibrationPhaseIndexerModel(b_slots=2, cal_blocks=8, atomic=True)
    atomic.append_slots_blocks([(0, k_pre), (1, k_pre)])
    assert atomic.slot_calibrated == [False, False]
    assert atomic.slot_n_blocks == [6, 6]
    assert atomic._slot_n_staged == [6, 6]
    assert atomic.active_pins == set()

    # (1) Fault immediately BEFORE slot 1 completes calibrate_slot_from_prefill (after slot 0 calibrated!)
    atomic.fail_on_calibrate_slot = 1
    with pytest.raises(MemoryError, match="calibrate_slot_from_prefill"):
        atomic.append_slots_blocks([(0, k_cross), (1, k_cross)])
    atomic.fail_on_calibrate_slot = None
    assert atomic.slot_calibrated == [False, False]
    assert atomic.slot_n_blocks == [6, 6]
    assert atomic._slot_n_staged == [6, 6]
    assert atomic.mu_slots == [None, None]
    assert atomic.active_pins == set()

    # (2) Fault immediately AFTER calibration & staging clear (MemoryError AND KeyboardInterrupt in encode)
    for exc_cls in (MemoryError, KeyboardInterrupt):
        atomic.fail_on_encode = exc_cls
        with pytest.raises(exc_cls, match="_encode_and_write_slots"):
            atomic.append_slots_blocks([(0, k_cross), (1, k_cross)])
        atomic.fail_on_encode = None
        assert atomic.slot_calibrated == [False, False]
        assert atomic.slot_n_blocks == [6, 6]
        assert atomic._slot_n_staged == [6, 6]
        assert atomic.mu_slots == [None, None]
        assert atomic.active_pins == set()
        np.testing.assert_array_equal(np.concatenate(atomic._slot_staging_k[0], axis=0), k_pre)
        np.testing.assert_array_equal(np.concatenate(atomic._slot_staging_k[1], axis=0), k_pre)

    # Retry crossing calibration succeeds cleanly!
    atomic.append_slots_blocks([(0, k_cross), (1, k_cross)])
    assert atomic.slot_calibrated == [True, True]
    assert atomic.slot_n_blocks == [8, 8]
    assert atomic._slot_n_staged == [0, 0]
    assert len(atomic.active_pins) == 16

    # (3) Fault immediately AFTER calibration on a post-calibration append (and nested rollback fault!)
    pins_before_post = set(atomic.active_pins)
    atomic.fail_on_encode = MemoryError
    with pytest.raises(MemoryError, match="_encode_and_write_slots"):
        atomic.append_slots_blocks([(0, k_post)])
    atomic.fail_on_encode = None
    assert atomic.slot_calibrated == [True, True]
    assert atomic.slot_n_blocks == [8, 8]
    assert atomic.active_pins == pins_before_post

    # (4) Nested KeyboardInterrupt inside a sibling rollback handler must NOT skip indexer/pin rollback
    #     (fs-69xt #4 pattern: wrap sibling rollback steps in nested try/finally).
    rolled_back_pins: list[str] = []
    orig_nb_0 = atomic.slot_n_blocks[0]
    try:
        atomic.append_slots_blocks([(0, k_post)])
        raise RuntimeError("downstream Phase-2 GDN OOM")
    except BaseException:
        try:
            try:
                raise KeyboardInterrupt("nested KI inside GDN rollback")
            finally:
                if atomic.slot_n_blocks[0] > orig_nb_0:
                    atomic.rewind_slot(0, orig_nb_0)
                    rolled_back_pins.append("rewound")
        except KeyboardInterrupt:
            pass
    assert rolled_back_pins == ["rewound"]
    assert atomic.slot_n_blocks == [8, 8]
    assert atomic.active_pins == pins_before_post

    # Final retry matches uninterrupted reference bit-for-bit!
    atomic.append_slots_blocks([(0, k_post)])
    assert atomic.slot_n_blocks == clean_ref.slot_n_blocks == [11, 8]
    assert atomic.active_pins == clean_ref.active_pins
    for s in (0, 1):
        np.testing.assert_array_equal(atomic.mu_slots[s], clean_ref.mu_slots[s])
        for a, b in zip(atomic.encoded_keys[s], clean_ref.encoded_keys[s], strict=True):
            np.testing.assert_array_equal(a, b)


def test_live_qsa_indexer_32b_and_batch_qsa_before_and_after_phase_rollback_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise REAL live QSAIndexer32BCache & BatchQSAKVCache across before/after phase faults."""
    mx = pytest.importorskip("mlx.core")
    import fast_qwen4.qsa as qsa_mod
    from fast_qwen4.qsa import BatchQSAKVCache, Qwen4QSAIndexer

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(qsa_mod, "_has_32b_metal_backend", lambda: True)
    try:
        rng = np.random.default_rng(6902)
        indexer = Qwen4QSAIndexer(hidden_size=128, n_heads=2, head_dim=128, compress_ratio=4, block_topk=4)
        indexer.set_dtype(mx.bfloat16)

        cache = BatchQSAKVCache(
            2,
            128,
            n_kv_heads=2,
            head_dim=64,
            index_head_dim=128,
            compress_ratio=4,
            kv_mode="bf16",
            indexer_mode="rb2_112_32b",
            sparse_pool=None,
        )
        assert cache._indexer_32b is not None
        idx32 = cache._indexer_32b
        idx32.cal_blocks = 8  # 8 blocks = 32 tokens (compress_ratio=4)

        # Prefill 16 tokens (4 blocks < cal_blocks=8) on slot 0 -> still pre-calibration!
        k16 = mx.array(rng.standard_normal((1, 16, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v16 = mx.array(rng.standard_normal((1, 16, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik16 = mx.array(rng.standard_normal((1, 16, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        cache.append(k16, v16, ik16, indexer=indexer, slot_ids=(0,))
        assert cache.offsets == [16, 0]
        assert idx32.slot_calibrated == [False, False]
        assert idx32.slot_n_blocks == [4, 0]
        assert idx32._slot_n_staged == [4, 0]

        # (1) Fault BEFORE calibration phase transition: bad position_ids AND rotate_pooled OOM
        k8 = mx.array(rng.standard_normal((1, 8, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v8 = mx.array(rng.standard_normal((1, 8, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik8 = mx.array(rng.standard_normal((1, 8, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)

        with pytest.raises(ValueError, match="positions must have shape"):
            cache.append(
                k8, v8, ik8, position_ids=mx.zeros((1, 99), dtype=mx.int32), indexer=indexer, slot_ids=(0,)
            )
        assert cache.offsets == [16, 0]
        assert idx32.slot_calibrated == [False, False]
        assert idx32.slot_n_blocks == [4, 0]
        assert idx32._slot_n_staged == [4, 0]

        orig_rot = indexer.rotate_pooled

        def _fail_rot(*_a: Any, **_kw: Any):
            raise MemoryError("synthetic pre-calibration rotate_pooled OOM")

        monkeypatch.setattr(indexer, "rotate_pooled", _fail_rot)
        with pytest.raises(MemoryError, match="pre-calibration rotate_pooled OOM"):
            cache.append(k8, v8, ik8, indexer=indexer, slot_ids=(0,))
        monkeypatch.setattr(indexer, "rotate_pooled", orig_rot)
        assert cache.offsets == [16, 0]
        assert idx32.slot_calibrated == [False, False]
        assert idx32.slot_n_blocks == [4, 0]
        assert idx32._slot_n_staged == [4, 0]

        # Cross calibration cleanly: +16 tokens -> 32 tokens = 8 blocks == cal_blocks
        k16b = mx.array(rng.standard_normal((1, 16, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        v16b = mx.array(rng.standard_normal((1, 16, 2, 64)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ik16b = mx.array(rng.standard_normal((1, 16, 128)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        cache.append(k16b, v16b, ik16b, indexer=indexer, slot_ids=(0,))
        assert cache.offsets == [32, 0]
        assert idx32.slot_calibrated == [True, False]
        assert idx32.slot_n_blocks == [8, 0]
        assert idx32._slot_n_staged == [0, 0]

        # (2) Fault AFTER slot_calibrated=True inside live _encode_and_write_slots:
        orig_enc = idx32._encode_and_write_slots

        def _fail_post_enc(*_a: Any, **_kw: Any):
            raise MemoryError("synthetic post-calibration encode OOM")

        monkeypatch.setattr(idx32, "_encode_and_write_slots", _fail_post_enc)
        with pytest.raises(MemoryError, match="post-calibration encode OOM"):
            cache.append(k8, v8, ik8, indexer=indexer, slot_ids=(0,))
        monkeypatch.setattr(idx32, "_encode_and_write_slots", orig_enc)
        assert cache.offsets == [32, 0]
        assert idx32.slot_calibrated == [True, False]
        assert idx32.slot_n_blocks == [8, 0]
        assert idx32._slot_n_staged == [0, 0]

        # (3) Fault AFTER live append_slots_blocks already wrote post-calibration blocks [8..10):
        #     verifies BatchQSAKVCache's rollback rewinds idx32.slot_n_blocks back from 10 -> 8!
        orig_append_slots = idx32.append_slots_blocks

        def _write_then_fail(*a: Any, **kw: Any):
            orig_append_slots(*a, **kw)
            assert idx32.slot_n_blocks[0] == 10
            raise MemoryError("synthetic post-write downstream OOM")

        monkeypatch.setattr(idx32, "append_slots_blocks", _write_then_fail)
        with pytest.raises(MemoryError, match="post-write downstream OOM"):
            cache.append(k8, v8, ik8, indexer=indexer, slot_ids=(0,))
        monkeypatch.setattr(idx32, "append_slots_blocks", orig_append_slots)
        assert cache.offsets == [32, 0]
        assert idx32.slot_calibrated == [True, False]
        assert idx32.slot_n_blocks == [8, 0]

        # Retry append after all faults succeeds cleanly!
        cache.append(k8, v8, ik8, indexer=indexer, slot_ids=(0,))
        assert cache.offsets == [40, 0]
        assert idx32.slot_calibrated == [True, False]
        assert idx32.slot_n_blocks == [10, 0]
        cache.close()
    finally:
        mx.set_default_device(prev_dev)


# ---------------------------------------------------------------------------
# 2. Multi-Owner Shared-Store Pin Teardown (fs-uxdj, zero-MLX pure CPU)
# ---------------------------------------------------------------------------


def test_live_shared_prefix_disk_store_two_sibling_owners_teardown_cpu(tmp_path: Path) -> None:
    """Two sibling owners sharing one live PrefixDiskStore: teardown A keeps B intact; teardown B -> 0."""
    ds = PrefixDiskStore(
        tmp_path / "shared_disk",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
    )
    try:
        owner_a = PrefixTree(byte_budget=16 << 20, chunk_tokens=4, disk_store=ds, admission_min_hits=1)
        owner_b = PrefixTree(byte_budget=16 << 20, chunk_tokens=4, disk_store=ds, admission_min_hits=1)

        toks = [11, 22, 33, 44]
        fk = chain_key(ROOT_KEY, toks)

        # (a) Both owners pre-pin fk into a shared pre-pin ledger; owner_b inserts & pins fk in RAM
        #     (not yet flushed to disk -> has_intact_chain == False).
        shared_pre_pins: list[tuple[Any, str]] = []
        _pre_pin_tree_first_chunk(owner_a, fk, shared_pre_pins)
        _pre_pin_tree_first_chunk(owner_b, fk, shared_pre_pins)
        assert len(shared_pre_pins) == 2
        assert ds.is_pinned(fk) is True

        ins_k = owner_b.insert(
            parent=None,
            tokens=toks,
            depth=1,
            chunk=np.ones((4, 4), dtype=np.float32),
            session_id="owner-b",
        )
        assert ins_k == fk
        out_b = owner_b.pin_key(fk, cache_control={"type": "ephemeral"}, session_id="owner-b")
        assert out_b.admitted is True
        assert ds.has_intact_chain_for_first_chunk(fk) is False
        assert ds.is_pinned(fk) is True

        # (b) Fail / roll back owner_a (simulating generation exception) AND release combined pre-pins:
        #     owner_b's live pin MUST remain intact (zero premature unpinning!).
        try:
            raise RuntimeError("owner_a synthetic generation failure")
        except RuntimeError:
            _release_unconsumed_disk_pre_pins([(owner_a, fk)], sibling_trees=[owner_a, owner_b])
        assert ds.is_pinned(fk) is True
        assert fk in owner_b.pinned_keys

        # Also releasing combined shared pre-pin list while owner_b holds live RAM pin keeps ds pinned!
        _release_unconsumed_disk_pre_pins(shared_pre_pins)
        assert ds.is_pinned(fk) is True
        assert fk in owner_b.pinned_keys

        # Clearing/evicting owner_a does not disturb owner_b's pin.
        owner_a.clear()
        assert ds.is_pinned(fk) is True
        assert fk in owner_b.pinned_keys
        assert owner_b.pinned_bytes_held > 0

        # (c) Now tear down owner_b -> remaining pins drop cleanly to exact 0!
        assert owner_b.unpin_key(fk, session_id="owner-b") is True
        owner_b.clear()
        _release_unconsumed_disk_pre_pins(shared_pre_pins, sibling_trees=[owner_a, owner_b])
        assert owner_a.pinned_keys == ()
        assert owner_b.pinned_keys == ()
        assert owner_a.pinned_bytes_held == 0
        assert owner_b.pinned_bytes_held == 0
        assert ds.is_pinned(fk) is False
    finally:
        ds.close()


def test_live_prefix_tree_two_session_owners_shared_pin_rollback_and_zero_cleanup_cpu(
    tmp_path: Path,
) -> None:
    """Two sibling session owners sharing one PrefixTree + PrefixDiskStore across failure & teardown."""
    ds = PrefixDiskStore(
        tmp_path / "session_shared_disk",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
    )
    try:
        # Small pin budget so an oversized second chunk triggers exceeds_pin_byte_budget rollback
        tree = PrefixTree(
            byte_budget=1024,
            max_pinned_ratio=0.5,  # pin_byte_budget == 512 B
            chunk_tokens=4,
            disk_store=ds,
            admission_min_hits=1,
        )
        toks_shared = [1, 2, 3, 4]
        fk_shared = tree.insert(
            parent=None,
            tokens=toks_shared,
            depth=1,
            chunk=np.zeros((16,), dtype=np.float32),  # 64 B <= 512 B
            session_id="owner-A",
        )
        toks_other = [5, 6, 7, 8]
        fk_other = tree.insert(
            parent=None,
            tokens=toks_other,
            depth=1,
            chunk=np.zeros((16,), dtype=np.float32),  # 64 B <= 512 B
            session_id="owner-A",
        )
        toks_huge = [9, 10, 11, 12]
        fk_huge = tree.insert(
            parent=None,
            tokens=toks_huge,
            depth=1,
            chunk=np.zeros((200,), dtype=np.float32),  # 800 B > 512 B pin budget!
            session_id="owner-A",
        )

        # Both owner-A and owner-B pin shared prefix fk_shared
        assert tree.pin_key(fk_shared, cache_control={"type": "ephemeral"}, session_id="owner-A").admitted is True
        assert tree.pin_key(fk_shared, cache_control={"type": "ephemeral"}, session_id="owner-B").admitted is True
        assert ds.is_pinned(fk_shared) is True
        assert tree.pin_stats()["session_pin_slots_count"] == 2

        # owner-A fails budget check on fk_huge -> must NOT unpin fk_shared (owner-A & owner-B intact!)
        fail_out = tree.pin_key(fk_huge, cache_control={"type": "ephemeral"}, session_id="owner-A")
        assert fail_out.admitted is False and fail_out.reason == "exceeds_pin_byte_budget"
        assert fk_shared in tree.pinned_keys
        assert ds.is_pinned(fk_shared) is True

        # owner-A supersedes onto fk_other, then unpins fk_other -> owner-B's fk_shared stays pinned!
        assert tree.pin_key(fk_other, cache_control={"type": "ephemeral"}, session_id="owner-A").admitted is True
        assert fk_shared in tree.pinned_keys
        assert ds.is_pinned(fk_shared) is True
        assert tree.unpin_key(fk_other, session_id="owner-A") is True
        assert ds.is_pinned(fk_other) is False
        assert fk_shared in tree.pinned_keys
        assert ds.is_pinned(fk_shared) is True
        assert tree.pin_stats()["session_pin_slots_count"] == 1

        # Now owner-B tears down -> exact 0 pins remain in RAM and on disk!
        assert tree.unpin_key(fk_shared, session_id="owner-B") is True
        assert tree.pinned_keys == ()
        assert tree.pinned_bytes_held == 0
        assert tree.pin_stats()["session_pin_slots_count"] == 0
        assert ds.is_pinned(fk_shared) is False
    finally:
        ds.close()


def test_fs_uxdj_multi_tree_uncoordinated_vs_group_coordinated_pin_witness_cpu(
    tmp_path: Path,
) -> None:
    """Adversarial fs-uxdj witness: uncoordinated sibling unpin clobbers disk pin; group-coordinated preserves."""
    ds = PrefixDiskStore(
        tmp_path / "uxdj_witness_disk",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        pin_session=False,
    )
    try:
        tree_a = PrefixTree(byte_budget=16 << 20, chunk_tokens=4, disk_store=ds, admission_min_hits=1)
        tree_b = PrefixTree(byte_budget=16 << 20, chunk_tokens=4, disk_store=ds, admission_min_hits=1)
        toks = [101, 102, 103, 104]
        fk = chain_key(ROOT_KEY, toks)

        tree_b.insert(
            parent=None,
            tokens=toks,
            depth=1,
            chunk=np.ones((4, 4), dtype=np.float32),
            session_id="sess-b",
        )
        assert tree_b.pin_key(fk, cache_control={"type": "ephemeral"}, session_id="sess-b").admitted is True
        assert ds.is_pinned(fk) is True

        def _group_coordinated_pin_or_unpin(trees: list[PrefixTree], tokens: list[int], first_key: str) -> None:
            """Sibling-aware group protocol (fs-uxdj fix): never unpin shared ds while any sibling holds RAM pin."""
            ds_obj = trees[0].disk_store
            assert ds_obj is not None
            # Note: this single-chunk (depth=1) witness checks `first_key in t.pinned_keys`;
            # multi-chunk production code checks `entry.first_chunk_key == first_key` across all pinned depths.
            any_live_ram_pin = any(first_key in t.pinned_keys for t in trees if t.disk_store is ds_obj)
            has_intact_disk = bool(ds_obj.has_intact_chain_for_first_chunk(first_key))
            if any_live_ram_pin:
                # Re-ensure disk pin on refresh (prevents fs-uxdj refresh amnesia).
                ds_obj.pin_session(first_key, pinned=True)
            elif not has_intact_disk:
                ds_obj.pin_session(first_key, pinned=False)

        # (1) Group-coordinated protocol preserves ds pin even though tree_a has no cached prefix!
        _group_coordinated_pin_or_unpin([tree_a, tree_b], toks, fk)
        assert ds.is_pinned(fk) is True and fk in tree_b.pinned_keys

        # (2) Uncoordinated sibling unpin (fs-uxdj hazard) prematurely wipes ds pin while tree_b still holds RAM pin!
        ds.pin_session(fk, pinned=False)
        assert ds.is_pinned(fk) is False and fk in tree_b.pinned_keys

        # (3) Group-coordinated refresh heals the disk pin back to True while tree_b is alive,
        #     and drops it cleanly to False (exact 0) once tree_b tears down!
        _group_coordinated_pin_or_unpin([tree_a, tree_b], toks, fk)
        assert ds.is_pinned(fk) is True
        tree_b.unpin_key(fk, session_id="sess-b")
        _group_coordinated_pin_or_unpin([tree_a, tree_b], toks, fk)
        assert ds.is_pinned(fk) is False
        assert tree_a.pinned_keys == () and tree_b.pinned_keys == ()
    finally:
        ds.close()

    assert "fast_codecs" not in sys.modules
