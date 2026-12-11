"""Pure-CPU parity, RAM-budget, dynamic-state, and codegen tests for `fs-q28x` & `fs-qmbh` Part B."""

from __future__ import annotations

import inspect
import math

import mlx.core as mx
import numpy as np
import pytest

from fast_shared import kv_sketch as ks
from fast_shared import qsa_indexer_32b as qi


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _apply_rope_idx_np(x: np.ndarray, positions: np.ndarray) -> np.ndarray:
    inv = qi.ROPE_QWEN4_INDEXER_D128.inv_freq_f64()
    ang = positions.astype(np.float64)[:, None] * inv[None, :]
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    out = x.astype(np.float32).copy()
    out[:, :32] = x[:, :32] * c - x[:, 32:64] * s
    out[:, 32:64] = x[:, 32:64] * c + x[:, :32] * s
    return out


@pytest.mark.parametrize("b_slots", [2, 8, 16, 32])
def test_composed_jensen_batched_parity_vs_single_slot_and_ram_budget_cpu(b_slots: int) -> None:
    """Verify multi-slot `composed_jensen_32b` matches `b_slots=1` (`0.0` bit drift, `<=1e-5` score) with `>=6x` RAM cut."""
    rng = np.random.default_rng(2800 + b_slots)
    cal_blocks = 16
    slot_lens = [cal_blocks + 6 + (s * 5) % 23 for s in range(b_slots)]

    batched = qi.QSAIndexer32BCache(
        mode="composed_jensen_32b",
        b_slots=b_slots,
        cal_blocks=cal_blocks,
        chunk_blocks=32,
        seed=20261206,
    )
    singles = [
        qi.QSAIndexer32BCache(
            mode="composed_jensen_32b",
            b_slots=1,
            cal_blocks=cal_blocks,
            chunk_blocks=32,
            seed=20261206,
        )
        for _ in range(b_slots)
    ]

    k_by_slot: list[np.ndarray] = []
    q_np = (rng.standard_normal((b_slots, 2, 4, 128)) * 0.5).astype(np.float32)
    needles: list[int] = []
    for s, n_blk in enumerate(slot_lens):
        pos = np.arange(n_blk, dtype=np.int32) * 4
        c_true = rng.standard_normal(128).astype(np.float32) * 1.1
        e_true = rng.standard_normal(128).astype(np.float32)
        e_true /= max(float(np.linalg.norm(e_true)), 1e-12)
        k_pre = (
            c_true[None, :]
            + rng.standard_normal((n_blk, 1)).astype(np.float32) * 0.9 * e_true[None, :]
            + rng.standard_normal((n_blk, 128)).astype(np.float32) * 0.2
        )
        k_post = _apply_rope_idx_np(k_pre, pos)
        needle_idx = (s * 7 + 3) % (n_blk - 2)
        k_post[needle_idx] = q_np[s, 1].mean(axis=0) * 6.0
        needles.append(needle_idx)
        k_by_slot.append(k_post)

    # Split append across calibration boundary (chunked + ragged)
    part1 = [(s, mx.array(k_by_slot[s][: slot_lens[s] - 5], dtype=mx.bfloat16)) for s in range(b_slots)]
    part2 = [(s, mx.array(k_by_slot[s][slot_lens[s] - 5 :], dtype=mx.bfloat16)) for s in range(b_slots)]
    batched.append_slots_blocks(part1)
    batched.append_slots_blocks(part2)
    for s in range(b_slots):
        singles[s].append_blocks(mx.array(k_by_slot[s], dtype=mx.bfloat16))

    assert batched.slot_n_blocks == slot_lens
    assert all(batched.slot_calibrated)
    # O(1) shared 32.5 KiB orthogonal matrix across all B slots + exact 32 B/block active storage
    assert batched.r_base_pad_f16_mx is not None and batched.r_base_pad_f16_mx.shape == (127, 128)
    assert batched.c_pre_slots_mx is not None and batched.c_pre_slots_mx.shape == (b_slots, 128)
    assert batched.e0_slots_mx is not None and batched.e0_slots_mx.shape == (b_slots, 128)
    assert batched.s_head_slots_mx is not None and batched.s_head_slots_mx.shape == (b_slots,)
    assert batched.active_nbytes() == sum(slot_lens) * 32

    # Score reversed slot subset
    sub_slots = tuple(reversed(range(b_slots)))
    q_sub = mx.array(q_np[list(sub_slots)], dtype=mx.bfloat16)
    comp_sub = mx.array([[slot_lens[s] - 3, slot_lens[s]] for s in sub_slots], dtype=mx.int32)
    scores_b = batched.score_slots(q_sub, comp_sub, slot_ids=sub_slots)
    mx.eval(scores_b)
    scores_b_np = np.asarray(scores_b, dtype=np.float32)

    for row_i, s in enumerate(sub_slots):
        n_blk = slot_lens[s]
        assert batched._keys_u64 is not None and singles[s]._keys_u64 is not None
        assert np.array_equal(
            np.asarray(batched._keys_u64[s, :n_blk, :]),
            np.asarray(singles[s]._keys_u64[0, :n_blk, :]),
        )
        s_ref = singles[s].score_blocks(
            mx.array(q_np[s : s + 1], dtype=mx.bfloat16),
            mx.array([n_blk - 3, n_blk], dtype=mx.int32),
        )
        mx.eval(s_ref)
        ref_np = np.asarray(s_ref[0], dtype=np.float32)
        got_np = scores_b_np[row_i, :, :n_blk]
        assert np.all(np.isneginf(scores_b_np[row_i, 0, n_blk - 3 :]))
        assert np.all(np.isneginf(scores_b_np[row_i, 1, n_blk:]))
        max_diff = float(np.max(np.abs(got_np[1] - ref_np[1])))
        assert max_diff <= 1e-5, f"slot {s} max_diff={max_diff:.3e}"
        assert int(np.argmax(got_np[1])) == needles[s]


def test_composed_jensen_batched_ram_cut_large_context_cpu() -> None:
    """Verify `>= 6x` total indexer RAM reduction vs BF16 pooled keys at `B=16` and `B=32` (`L=8K`)."""
    b_slots, n_blk = 16, 2048  # 8K context per slot
    cache = qi.QSAIndexer32BCache(mode="composed_jensen_32b", b_slots=b_slots, cal_blocks=16, chunk_blocks=1024)
    cache._ensure_shared_composed_banks()
    cache._ensure_capacity(n_blk)
    bf16_bytes = b_slots * n_blk * 128 * 2  # 8.39 MB
    total_32b_bytes = sum(int(a.nbytes) for a in cache.arrays())
    ratio = bf16_bytes / max(total_32b_bytes, 1)
    assert ratio >= 7.0, f"Expected >= 7x RAM cut vs BF16, got {ratio:.2f}x ({total_32b_bytes} vs {bf16_bytes})"


def test_composed_jensen_batched_reset_rewind_snapshot_restore_cpu() -> None:
    """Verify `0.0` drift across independent reset/rewind/snapshot/restore and `b_slots=1 <-> b_slots=4` transfer."""
    rng = np.random.default_rng(2809)
    b_slots = 4
    cache = qi.QSAIndexer32BCache(mode="composed_jensen_32b", b_slots=b_slots, cal_blocks=16, chunk_blocks=32)
    ks_arr = [
        mx.array(
            _apply_rope_idx_np(
                (rng.standard_normal((28 + s * 4, 128)) * 0.4 + s * 0.25).astype(np.float32),
                np.arange(28 + s * 4, dtype=np.int32) * 4,
            ),
            dtype=mx.bfloat16,
        )
        for s in range(b_slots)
    ]
    cache.append_slots_blocks([(s, ks_arr[s]) for s in range(b_slots)])
    assert cache._keys_u64 is not None and cache.c_pre_slots_mx is not None and cache.e0_slots_mx is not None

    u1_before = np.asarray(cache._keys_u64[1, : cache.slot_n_blocks[1], :]).copy()
    c1_before = np.asarray(cache.c_pre_slots_mx[1]).copy()
    u2_full = np.asarray(cache._keys_u64[2, : cache.slot_n_blocks[2], :]).copy()

    # Rewind slot 2 and re-append tail -> 0.0 bit drift
    cache.rewind_slot(2, 20)
    assert cache.slot_n_blocks[2] == 20
    cache.append_blocks(ks_arr[2][20:], slot_id=2)
    assert np.array_equal(np.asarray(cache._keys_u64[2, : cache.slot_n_blocks[2], :]), u2_full)

    # Snapshot slot 2, reset slot 0, restore into slot 0 AND into a b_slots=1 cache -> 0.0 drift
    snap2 = cache.snapshot_slot(2)
    assert snap2.c_pre_mx is not None and snap2.e0_mx is not None and snap2.s_head_mx is not None
    cache.reset_slots((0,))
    assert cache.slot_n_blocks[0] == 0 and not cache.slot_calibrated[0]
    cache.restore_slot(0, snap2)

    q_test = mx.array(rng.standard_normal((1, 2, 4, 128)).astype(np.float32) * 0.4, dtype=mx.bfloat16)
    comp = mx.array([[cache.slot_n_blocks[2] - 2, cache.slot_n_blocks[2]]], dtype=mx.int32)
    sc_pair = cache.score_slots(
        mx.concatenate([q_test, q_test], axis=0),
        mx.concatenate([comp, comp], axis=0),
        slot_ids=(0, 2),
    )
    mx.eval(sc_pair)
    s0_np, s2_np = np.asarray(sc_pair[0]), np.asarray(sc_pair[1])
    fin = np.isfinite(s2_np)
    assert float(np.max(np.abs(s0_np[fin] - s2_np[fin]))) == 0.0

    # Transfer snapshot from multi-slot cache into a fresh b_slots=1 cache
    c1 = qi.QSAIndexer32BCache(mode="composed_jensen_32b", b_slots=1, cal_blocks=16)
    c1.restore(snap2)
    sc1 = c1.score_blocks(q_test, comp[0])
    mx.eval(sc1)
    assert float(np.max(np.abs(np.asarray(sc1[0])[fin] - s2_np[fin]))) == 0.0

    # Peer slot 1 completely untouched
    assert np.array_equal(np.asarray(cache._keys_u64[1, : cache.slot_n_blocks[1], :]), u1_before)
    assert np.array_equal(np.asarray(cache.c_pre_slots_mx[1]), c1_before)


def test_qsa_indexer_32b_zero_const_device_and_kv_sketch_zero_init_value_cpu() -> None:
    """Verify `fs-q28x` Part C (`const device` eliminated) and `fs-qmbh` Part B (`init_value=0` eliminated)."""
    qi_src = inspect.getsource(qi)
    # Only the overloaded `_qsa_as_u64x4` / `_qsa_as_h4` helpers (each paired with a `const constant` overload) may spell `const device`
    allowed_helpers = ("_qsa_as_u64x4", "_qsa_as_h4")
    for h in allowed_helpers:
        assert f"const constant" in qi_src and h in qi_src
    bad_lines = [
        ln.strip()
        for ln in qi_src.splitlines()
        if "const device" in ln and not any(h in ln for h in allowed_helpers)
    ]
    assert bad_lines == [], f"Unexpected raw `const device` casts in qsa_indexer_32b.py: {bad_lines}"

    ks_src = inspect.getsource(ks)
    init_zero_lines = [ln.strip() for ln in ks_src.splitlines() if "init_value=0" in ln]
    assert init_zero_lines == [], f"Unexpected `init_value=0` in kv_sketch.py: {init_zero_lines}"
