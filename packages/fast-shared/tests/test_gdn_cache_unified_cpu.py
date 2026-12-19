"""Pure-CPU tests for unified `fast_shared.gdn_cache` (`fs-mduc` Part A & `fs-p75t` handoff contract)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import fast_shared.gdn_cache as gdn_cache
from fast_shared.gdn_cache import (
    DeltaSlotCache,
    DeltaSlotSnapshot,
    RESTING_GDN_CODEC_RHT128,
    RollingDeltaSlotCache,
    _decode_resting_gdn_snapshot_rec,
    _encode_resting_gdn_slot_fp32,
    _prepare_delta_b1_restore,
    resolve_resting_gdn_codec,
    snapshot_nbytes,
)
import fast_shared.prefix_disk as prefix_disk
from fast_shared.prefix_disk import PrefixDiskStore


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(123)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def test_gdn_cache_exports_and_qwen4_reexport_identity_cpu() -> None:
    """Verify `fast_qwen4.model` re-exports identical objects from `fast_shared.gdn_cache`."""
    import fast_qwen4.model as q4_model

    assert q4_model.DeltaSlotCache is DeltaSlotCache
    assert q4_model.DeltaSlotSnapshot is DeltaSlotSnapshot
    assert q4_model.RollingDeltaSlotCache is RollingDeltaSlotCache
    assert q4_model.snapshot_nbytes is snapshot_nbytes
    assert q4_model._prepare_delta_b1_restore is _prepare_delta_b1_restore
    assert q4_model._encode_resting_gdn_slot_fp32 is _encode_resting_gdn_slot_fp32
    assert q4_model._decode_resting_gdn_snapshot_rec is _decode_resting_gdn_snapshot_rec
    assert q4_model.resolve_resting_gdn_codec is resolve_resting_gdn_codec
    assert q4_model.RESTING_GDN_CODEC_RHT128 == RESTING_GDN_CODEC_RHT128
    assert DeltaSlotSnapshot.__module__ == "fast_shared.gdn_cache"


def test_prefix_disk_breaks_qwen4_inversion_and_pfxs_roundtrip_bit_identical_cpu(
    tmp_path: Path,
) -> None:
    """`prefix_disk` resolves `delta_slot_snap` from `fast_shared.gdn_cache` with bit-identical `.pfxs` roundtrip."""
    assert prefix_disk._BUILTIN_DATACLASS_IMPORT["delta_slot_snap"] == (
        "fast_shared.gdn_cache",
        "DeltaSlotSnapshot",
    )
    assert prefix_disk._DATACLASS_TAG_BY_QUAL[("fast_shared.gdn_cache", "DeltaSlotSnapshot")] == "delta_slot_snap"
    assert prefix_disk._DATACLASS_TAG_BY_QUAL[("fast_qwen4.model", "DeltaSlotSnapshot")] == "delta_slot_snap"

    conv = mx.array(np.arange(1 * 3 * 16, dtype=np.float32).reshape(1, 3, 16)).astype(mx.bfloat16)
    rec = mx.array(np.linspace(-1.0, 1.0, 1 * 2 * 16 * 32, dtype=np.float32).reshape(1, 2, 16, 32))
    mx.eval(conv, rec)
    snap = DeltaSlotSnapshot("gdn_raw", conv, rec)

    store = PrefixDiskStore(
        tmp_path / "pfxs_store",
        disk_byte_budget=64 << 20,
        min_disk_tokens=1024,
        admission_min_hits=2,
        snapshot_codec="none",
    )
    key = "a" * 32
    toks = list(range(256))
    ok = store.put_snapshot(
        chain_key=key,
        first_chunk_key="b" * 32,
        depth=8,
        chunk_tokens=256,
        tokens=toks,
        snapshot={"gdn": {0: snap}},
        total_tokens=2048,
        pin_session=True,
    )
    assert ok is True
    pfxs_files = list((tmp_path / "pfxs_store").glob("*.pfxs"))
    assert len(pfxs_files) == 1
    raw_bytes = pfxs_files[0].read_bytes()
    assert b"delta_slot_snap" in raw_bytes
    assert b"fast_qwen4" not in raw_bytes

    loaded = store.get_snapshot(key, expected_depth=8, expected_tokens=toks)
    assert loaded is not None
    got = loaded["gdn"][0]
    assert type(got) is DeltaSlotSnapshot
    assert got.kind == "gdn_raw"
    mx.eval(got.conv, got.rec)
    assert np.array_equal(
        np.asarray(got.conv.view(mx.uint16)),
        np.asarray(conv.view(mx.uint16)),
    )
    assert np.array_equal(
        np.asarray(got.rec.view(mx.uint32)),
        np.asarray(rec.view(mx.uint32)),
    )


@pytest.mark.parametrize("state_mode", ["fp32", "bf16", "int8_blk32", "int8_ef4"])
def test_extract_b1_cache_zero_ulp_qwen4_and_qwen3_contract_cpu(state_mode: str) -> None:
    """Verify `0.0 ULP` fidelity and isolation of `extract_b1_cache` for both Qwen4 and Qwen3 `DeltaSlotCache`."""
    from fast_qwen3.model import DeltaSlotCache as Qwen3DeltaSlotCache
    from fast_qwen3.rolling import RollingDeltaSlotCache as Qwen3RollingDeltaSlotCache

    b_slots, conv_depth, channels, hv, dv, dk = 4, 3, 24, 4, 16, 128
    rng = np.random.default_rng(707)

    # 1. Base fast_shared RollingDeltaSlotCache -> Qwen4 DeltaSlotCache (cache_cls=None) and Qwen3 DeltaSlotCache
    rc = RollingDeltaSlotCache(
        b_slots,
        conv_depth,
        channels,
        hv,
        dv,
        dk,
        state_mode=state_mode,
        layer_idx=5,
        resting_snapshot_codec="rht128",  # Must NOT compress extract_b1_cache!
    )
    assert rc.d_conv == channels and rc.num_v_heads == hv and rc.head_v_dim == dv and rc.head_k_dim == dk

    conv_data = mx.array(rng.standard_normal((b_slots, conv_depth, channels)).astype(np.float32)).astype(mx.bfloat16)
    rc.conv_state = conv_data
    if state_mode in ("int8_blk32", "int8_ef4"):
        codes = mx.array(rng.integers(-127, 128, size=(b_slots, hv, dv, dk), dtype=np.int8))
        scales = mx.array(np.abs(rng.standard_normal((b_slots, hv, dv, dk // 32))).astype(np.float32) + 0.01).astype(mx.bfloat16)
        ef = (
            mx.array(rng.integers(0, 65535, size=(b_slots, hv, dv, dk // 4), dtype=np.uint16))
            if state_mode == "int8_ef4"
            else None
        )
        rc.write_slots(mx.arange(b_slots, dtype=mx.int32), (codes, scales, ef) if ef is not None else (codes, scales))
    else:
        dt = mx.bfloat16 if state_mode == "bf16" else mx.float32
        rc.rec_state = mx.array(rng.standard_normal((b_slots, hv, dv, dk)).astype(np.float32)).astype(dt)
    mx.eval(rc.conv_state, *(rc._blk32_pools() if state_mode in ("int8_blk32", "int8_ef4") else (rc.rec_state,)))

    slot = 2
    b1_q4 = rc.extract_b1_cache(slot)
    assert type(b1_q4) is DeltaSlotCache
    assert b1_q4.state_mode == state_mode
    assert b1_q4.layer_idx == 5
    assert b1_q4.conv_state is not None and b1_q4.conv_state.shape == (1, conv_depth, channels)
    mx.eval(b1_q4.conv_state)
    assert np.array_equal(
        np.asarray(b1_q4.conv_state.view(mx.uint16)),
        np.asarray(rc.conv_state[slot : slot + 1].view(mx.uint16)),
    )
    if state_mode in ("int8_blk32", "int8_ef4"):
        assert isinstance(b1_q4.rec_state, tuple)
        pools = rc._blk32_pools()
        assert len(b1_q4.rec_state) == len(pools)
        mx.eval(*b1_q4.rec_state)
        for got_p, src_p in zip(b1_q4.rec_state, pools):
            if got_p.dtype == mx.bfloat16:
                assert np.array_equal(
                    np.asarray(got_p.view(mx.uint16)),
                    np.asarray(src_p[slot : slot + 1].view(mx.uint16)),
                )
            else:
                assert np.array_equal(np.asarray(got_p), np.asarray(src_p[slot : slot + 1]))
    else:
        assert isinstance(b1_q4.rec_state, mx.array)
        assert b1_q4.rec_state.shape == (1, hv, dv, dk)
        mx.eval(b1_q4.rec_state)
        view_dt = mx.uint16 if state_mode == "bf16" else mx.uint32
        assert np.array_equal(
            np.asarray(b1_q4.rec_state.view(view_dt)),
            np.asarray(rc.rec_state[slot : slot + 1].view(view_dt)),
        )

    # 2. Explicit cache_cls=Qwen3DeltaSlotCache + Qwen3 verify_strategy / replay_window kwargs
    b1_q3 = rc.extract_b1_cache(
        slot,
        cache_cls=Qwen3DeltaSlotCache,
        verify_strategy="tree_wy_replay",
        replay_window=12,
    )
    assert type(b1_q3) is Qwen3DeltaSlotCache
    assert b1_q3.state_mode == state_mode
    assert b1_q3.verify_strategy == "tree_wy_replay"
    assert b1_q3.replay_window == 12
    assert b1_q3._replay_ring is not None
    assert b1_q3.conv_state is not None and b1_q3.conv_state.shape == (1, conv_depth, channels)
    mx.eval(*b1_q3.eval_arrays())
    assert np.array_equal(
        np.asarray(b1_q3.conv_state.view(mx.uint16)),
        np.asarray(rc.conv_state[slot : slot + 1].view(mx.uint16)),
    )
    if state_mode in ("int8_blk32", "int8_ef4"):
        assert b1_q3.rec_codes is not None and b1_q3.rec_scales is not None
        assert np.array_equal(np.asarray(b1_q3.rec_codes), np.asarray(rc.rec_codes[slot : slot + 1]))
        assert np.array_equal(
            np.asarray(b1_q3.rec_scales.view(mx.uint16)),
            np.asarray(rc.rec_scales[slot : slot + 1].view(mx.uint16)),
        )
        if state_mode == "int8_ef4":
            assert b1_q3.rec_ef is not None
            assert np.array_equal(np.asarray(b1_q3.rec_ef), np.asarray(rc.rec_ef[slot : slot + 1]))
        else:
            assert b1_q3.rec_ef is None
    else:
        assert b1_q3._rec_state is not None
        view_dt = mx.uint16 if state_mode == "bf16" else mx.uint32
        assert np.array_equal(
            np.asarray(b1_q3._rec_state.view(view_dt)),
            np.asarray(rc.rec_state[slot : slot + 1].view(view_dt)),
        )

    # Isolation: mutating rolling slot after extraction does not perturb extracted B=1 caches
    snap_before_conv = np.asarray(b1_q3.conv_state.view(mx.uint16)).copy()
    rc.reset_slots([slot])
    mx.eval(rc.conv_state)
    assert np.array_equal(np.asarray(b1_q3.conv_state.view(mx.uint16)), snap_before_conv)

    # 3. Qwen3 RollingDeltaSlotCache subclass defaults extract_b1_cache & slice_for_slots to Qwen3DeltaSlotCache
    q3_rc = Qwen3RollingDeltaSlotCache(
        b_slots,
        conv_depth + 1,
        channels,
        hv,
        dv,
        dk,
        gdn_state_mode=state_mode,
        layer_idx=3,
    )
    assert isinstance(q3_rc, RollingDeltaSlotCache)
    assert q3_rc.conv_depth == conv_depth
    assert q3_rc.layer_idx == 3
    q3_sub = q3_rc.slice_for_slots([0, 3])
    assert type(q3_sub) is Qwen3DeltaSlotCache
    q3_b1 = q3_rc.extract_b1_cache(1, verify_strategy="tree_wy_replay")
    assert type(q3_b1) is Qwen3DeltaSlotCache
    assert q3_b1.verify_strategy == "tree_wy_replay"


def test_rolling_commit_replay_ragged_flush_and_extract_b1_parity_cpu() -> None:
    """Verify `fs-p75t` Part B prerequisite: `commit_replay_ragged`, `flush_replay_ring`, and `extract_b1_cache`."""
    from fast_qwen3.model import DeltaSlotCache as Qwen3DeltaSlotCache
    from fast_qwen3.rolling import RollingDeltaSlotCache as Qwen3RollingDeltaSlotCache

    b_slots, conv_k, channels, hk, hv, dv, dk = 4, 4, 32, 2, 4, 16, 32
    rng = np.random.default_rng(42)

    q3_rc = Qwen3RollingDeltaSlotCache(
        b_slots, conv_k, channels, hv, dv, dk, gdn_state_mode="fp32", replay_window=8
    )
    q3_ref = Qwen3RollingDeltaSlotCache(
        b_slots, conv_k, channels, hv, dv, dk, gdn_state_mode="fp32", replay_window=8
    )
    init_rec = mx.array(rng.standard_normal((b_slots, hv, dv, dk)).astype(np.float32) * 0.25)
    q3_rc.rec_state = init_rec
    q3_ref.rec_state = mx.array(np.asarray(init_rec).copy())
    mx.eval(q3_rc.rec_state, q3_ref.rec_state)

    # Append ragged subset on slots [1, 3] with valid lengths [2, 1] (slots 0 & 2 must remain strictly untouched!)
    a_len = 2
    k_sub = mx.array(rng.standard_normal((2, a_len, hk, dk)).astype(np.float32) * 0.2)
    vt_sub = mx.array(rng.standard_normal((2, a_len, hv, dv)).astype(np.float32) * 0.2)
    g_sub = mx.array(rng.uniform(0.7, 0.99, size=(2, a_len, hv)).astype(np.float32))
    mx.eval(k_sub, vt_sub, g_sub)

    flushed = q3_rc.commit_replay_ragged(
        k_sub,
        vt_sub,
        valid_lengths=[2, 1],
        slot_ids=[1, 3],
        g_acc=g_sub,
    )
    assert flushed is False
    assert q3_rc.replay_ring is not None and q3_rc.replay_ring.has_pending

    # extract_b1_cache must flush pending ragged replay ring before snapshotting slot 1!
    b1_s1 = q3_rc.extract_b1_cache(1, verify_strategy="exact_replay")
    assert type(b1_s1) is Qwen3DeltaSlotCache
    assert not q3_rc.replay_ring.has_pending

    # Untouched slot 0 must still be bit-exact to initial state; slots 1 and 3 must have advanced!
    b1_s0 = q3_rc.extract_b1_cache(0)
    b1_s3 = q3_rc.extract_b1_cache(3)
    mx.eval(b1_s0.rec_state, b1_s1.rec_state, b1_s3.rec_state, q3_ref.rec_state)
    assert np.array_equal(np.asarray(b1_s0.rec_state), np.asarray(q3_ref.rec_state[0:1]))
    assert float(mx.max(mx.abs(b1_s1.rec_state - q3_ref.rec_state[1:2])).item()) > 1e-4
    assert float(mx.max(mx.abs(b1_s3.rec_state - q3_ref.rec_state[3:4])).item()) > 1e-4

    # reset_slots accepts both mx.array and Sequence[int] even when replay_ring has pending entries
    q3_rc.commit_replay_ragged(k_sub, vt_sub, valid_lengths=[1, 1], slot_ids=[1, 3], g_acc=g_sub)
    assert q3_rc.replay_ring.has_pending
    q3_rc.reset_slots(mx.array([1], dtype=mx.int32))
    q3_rc.flush_replay_ring()
    mx.eval(q3_rc.rec_state)
    assert float(mx.max(mx.abs(q3_rc.rec_state[1])).item()) == 0.0
    assert float(mx.max(mx.abs(q3_rc.rec_state[3])).item()) > 1e-4
