"""Pure-CPU regression tests for `fs-dcp8` Part A (`Kev-4B` `int8_ef4` GDN snapshots + `gather_idx` bounds)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_decision_models.kev_mlx import (
    Kev4bMlxBackend,
    KevMlxBackend,
    _restore_kev_gdn_layers,
    _snapshot_kev_gdn_layers,
    _validate_pointer_gather_indices,
)
from fast_shared.gdn_cache import DeltaSlotCache as SharedDeltaSlotCache
from fast_shared.gdn_kernels import (
    dequantize_gdn_state,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
)
from fast_shared.prefix_tree import (
    PrefixTree,
    dequantize_gdn_state_block32,
    payload_nbytes,
    quantize_gdn_state_block32,
)


@pytest.fixture(autouse=True)
def _force_mlx_cpu() -> Any:
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev_dev)


def _sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref64 = ref.astype(np.float64)
    err64 = approx.astype(np.float64) - ref64
    sig = float(np.mean(ref64 * ref64))
    noise = float(np.mean(err64 * err64))
    return 10.0 * math.log10(sig / max(1e-30, noise))


class _SpyDeltaCache:
    """Plain Kev `_DeltaCache` equivalent tracking every `.rec_state` write."""

    def __init__(self, conv_state: Any = None, rec_state: Any = None) -> None:
        self.conv_state = conv_state
        self._rec_state = rec_state
        self.rec_setter_calls = 0

    @property
    def rec_state(self) -> Any:
        return self._rec_state

    @rec_state.setter
    def rec_state(self, value: Any) -> None:
        self.rec_setter_calls += 1
        self._rec_state = value


class _DummyFullAttnCache:
    def __init__(self, keys: Any = None, values: Any = None, offset: int = 0) -> None:
        self.keys = keys
        self.values = values
        self.offset = offset


def _make_pointer_stub(*, use_mlx_head: bool) -> KevMlxBackend:
    rng = np.random.default_rng(20261217)
    d_in, d_head = 16, 8
    q_w = rng.standard_normal((d_head, d_in)).astype(np.float32)
    q_b = rng.standard_normal((d_head,)).astype(np.float32)
    k_w = rng.standard_normal((d_head, d_in)).astype(np.float32)
    k_b = rng.standard_normal((d_head,)).astype(np.float32)

    stub = KevMlxBackend.__new__(KevMlxBackend)
    stub._mx = mx
    stub._np = np
    stub.native_temperature = 1.75
    stub.type_temperatures = None
    stub.ptr_scale = 1.0 / math.sqrt(float(d_head))
    stub.q_w = q_w
    stub.q_b = q_b
    stub.k_w = k_w
    stub.k_b = k_b
    if use_mlx_head:
        stub.q_w_mx = mx.array(q_w, dtype=mx.float32)
        stub.q_b_mx = mx.array(q_b, dtype=mx.float32)
        stub.k_w_mx = mx.array(k_w, dtype=mx.float32)
        stub.k_b_mx = mx.array(k_b, dtype=mx.float32)
        mx.eval(stub.q_w_mx, stub.q_b_mx, stub.k_w_mx, stub.k_b_mx)
    else:
        stub.q_w_mx = None
        stub.q_b_mx = None
        stub.k_w_mx = None
        stub.k_b_mx = None
    return stub


def test_kev_gdn_int8_ef4_sqnr_l0_fp32_parity_and_no_live_overwrite_cpu() -> None:
    """Prove >= +20 dB SQNR gain over legacy int8_blk32, 0.0 ULP L0 FP32 parity, and zero live overwrite."""
    rng = np.random.default_rng(42)
    # 8-layer Qwen3.5/Kev hybrid pattern: linear at 0,1,2,4,5,6; full attention at 3,7.
    linear_indices = [0, 1, 2, 4, 5, 6]
    shape = (1, 4, 32, 128)
    conv_shape = (1, 3, 256)

    cache: list[Any] = []
    orig_refs: dict[int, np.ndarray] = {}
    orig_bits: dict[int, np.ndarray] = {}
    for l_idx in range(8):
        if l_idx in linear_indices:
            # Realistic heavy-tailed + multi-scale GDN recurrent state tensor.
            base = rng.normal(0.0, 0.65, size=shape).astype(np.float32)
            head_scales = np.array([0.25, 1.0, 2.5, 0.5], dtype=np.float32).reshape(1, 4, 1, 1)
            spikes = (rng.random(shape) < 0.02).astype(np.float32) * rng.normal(0.0, 4.0, size=shape).astype(np.float32)
            rec_np = (base * head_scales + spikes).astype(np.float32)
            conv_np = rng.normal(0.0, 0.2, size=conv_shape).astype(np.float32)
            slot = _SpyDeltaCache(
                conv_state=mx.array(conv_np, dtype=mx.bfloat16),
                rec_state=mx.array(rec_np, dtype=mx.float32),
            )
            mx.eval(slot.conv_state, slot.rec_state)
            slot.rec_setter_calls = 0  # Reset after initial setup.
            cache.append(slot)
            orig_refs[l_idx] = rec_np
            orig_bits[l_idx] = np.asarray(slot.rec_state.astype(mx.float32)).view(np.uint32).copy()
        else:
            cache.append(_DummyFullAttnCache())

    conv_snap, rec_snap, eval_tensors = _snapshot_kev_gdn_layers(
        mx, cache, linear_indices, compress_int8=True
    )
    mx.eval(*eval_tensors)

    # 1. Live cache[l_idx].rec_state MUST NEVER be overwritten during snapshot capture.
    for l_idx in linear_indices:
        slot = cache[l_idx]
        assert slot.rec_setter_calls == 0, f"Layer {l_idx} live rec_state was overwritten during capture!"
        after_bits = np.asarray(slot.rec_state.astype(mx.float32)).view(np.uint32)
        assert np.array_equal(after_bits, orig_bits[l_idx]), f"Layer {l_idx} live rec_state bits mutated!"

    # 2. Layer 0 is stored lossless FP32 (raw mx.array, NOT a quantized tuple); non-L0 uses tagged int8_ef4 4-tuple.
    assert isinstance(rec_snap[0], mx.array)
    assert rec_snap[0].dtype == mx.float32
    for gdn_i, l_idx in enumerate(linear_indices[1:], start=1):
        entry_snap = rec_snap[gdn_i]
        assert isinstance(entry_snap, tuple) and len(entry_snap) == 4, f"Layer {l_idx} expected 4-tuple"
        tag, q_c, s_c, ef_c = entry_snap
        assert tag == b"int8_ef4"
        assert q_c.dtype == mx.int8 and q_c.shape == shape
        assert s_c.dtype == mx.bfloat16 and s_c.shape == (1, 4, 32, 4)
        assert ef_c.dtype == mx.uint16 and ef_c.shape == (1, 4, 32, 32)
        # Verify PrefixTree byte accounting handles the tagged 4-tuple cleanly.
        assert payload_nbytes(entry_snap) == len(b"int8_ef4") + int(q_c.nbytes) + int(s_c.nbytes) + int(ef_c.nbytes)

    # 3. Restore into fresh dense FP32 cache: Layer 0 has 0.0 ULP exact parity; non-L0 beats legacy blk32 by >= +20 dB.
    dst_cache: list[Any] = [
        _SpyDeltaCache() if i in linear_indices else _DummyFullAttnCache() for i in range(8)
    ]
    _restore_kev_gdn_layers(mx, dst_cache, linear_indices, (conv_snap, rec_snap))
    mx.eval(*[dst_cache[l_idx].rec_state for l_idx in linear_indices])

    # Layer 0: strict 0.0 ULP IEEE-754 bit-exact FP32 parity!
    restored_l0_bits = np.asarray(dst_cache[0].rec_state.astype(mx.float32)).view(np.uint32)
    assert np.array_equal(restored_l0_bits, orig_bits[0]), "Layer 0 FP32 parity is not 0.0 ULP!"

    sqnr_gains_db: list[float] = []
    for l_idx in linear_indices[1:]:
        ref_np = orig_refs[l_idx]
        ef4_np = np.asarray(dst_cache[l_idx].rec_state.astype(mx.float32))
        q_blk, s_blk = quantize_gdn_state_block32(mx.array(ref_np, dtype=mx.float32))
        blk_dq = dequantize_gdn_state_block32(q_blk, s_blk, out_dtype=mx.float32)
        mx.eval(blk_dq)
        blk_np = np.asarray(blk_dq)

        ef4_db = _sqnr_db(ref_np, ef4_np)
        blk_db = _sqnr_db(ref_np, blk_np)
        gain_db = ef4_db - blk_db
        sqnr_gains_db.append(gain_db)
        assert ef4_db >= 60.0, f"Layer {l_idx} int8_ef4 SQNR too low: {ef4_db:.2f} dB"
        assert gain_db >= 20.0, (
            f"Layer {l_idx} int8_ef4 SQNR gain over blk32 too low: +{gain_db:.2f} dB "
            f"(ef4={ef4_db:.2f} dB vs blk32={blk_db:.2f} dB)"
        )
    assert min(sqnr_gains_db) >= 20.0


def test_kev_gdn_ef4_zero_copy_deltaslotcache_and_legacy_3tuple_restore_cpu() -> None:
    """Verify zero-copy int8_ef4 capture/restore (0 getter calls) and 100% backward-compat legacy 3-tuple restore."""
    from fast_qwen3.model import DeltaSlotCache as Qwen3DeltaSlotCache

    class _NoGetterDeltaSlotCache(Qwen3DeltaSlotCache):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.rec_state_getter_calls = 0
            super().__init__(*args, **kwargs)

        @property
        def rec_state(self) -> mx.array | None:
            self.rec_state_getter_calls += 1
            return super().rec_state

        @rec_state.setter
        def rec_state(self, value: Any) -> None:
            Qwen3DeltaSlotCache.rec_state.fset(self, value)  # type: ignore[misc]

    rng = np.random.default_rng(777)
    shape = (1, 4, 16, 128)
    ref_l0 = rng.normal(0.0, 0.7, size=shape).astype(np.float32)
    ref_l1 = rng.normal(0.0, 0.7, size=shape).astype(np.float32)
    conv_fp = mx.array(rng.normal(0.0, 0.2, size=(1, 3, 128)).astype(np.float32), dtype=mx.bfloat16)

    # Layer 0 in FP32 + Layer 1 already live in int8_ef4 (canonical gdn_layer_state_mode layout).
    src_l0 = _NoGetterDeltaSlotCache(state_mode="fp32", conv_state=conv_fp)
    src_l0.rec_state = mx.array(ref_l0, dtype=mx.float32)
    src_l1 = _NoGetterDeltaSlotCache(state_mode="int8_ef4", conv_state=conv_fp)
    src_l1.rec_state = mx.array(ref_l1, dtype=mx.float32)
    mx.eval(src_l0.rec_state, src_l1.rec_codes, src_l1.rec_scales, src_l1.rec_ef)

    for compress_flag in (True, False):
        src_l1.rec_state_getter_calls = 0
        conv_snap, rec_snap, eval_t = _snapshot_kev_gdn_layers(
            mx, [src_l0, src_l1], [0, 1], compress_int8=compress_flag
        )
        mx.eval(*eval_t)
        assert src_l1.rec_state_getter_calls == 0, "int8_ef4 capture must NOT call .rec_state FP32 getter!"
        assert isinstance(rec_snap[0], mx.array) and rec_snap[0].dtype == mx.float32
        assert isinstance(rec_snap[1], tuple) and len(rec_snap[1]) == 4 and rec_snap[1][0] == b"int8_ef4"

        # Zero-copy restore into fresh int8_ef4 DeltaSlotCache preserves exact codes/scales/ef (0.0 ULP).
        dst_l0 = _NoGetterDeltaSlotCache(state_mode="fp32")
        dst_l1 = _NoGetterDeltaSlotCache(state_mode="int8_ef4")
        _restore_kev_gdn_layers(mx, [dst_l0, dst_l1], [0, 1], (conv_snap, rec_snap))
        mx.eval(dst_l0.rec_state, dst_l1.rec_codes, dst_l1.rec_scales, dst_l1.rec_ef)

        assert np.array_equal(
            np.asarray(dst_l0.rec_state).view(np.uint32),
            ref_l0.view(np.uint32),
        )
        assert np.array_equal(np.asarray(dst_l1.rec_codes), np.asarray(src_l1.rec_codes))
        assert np.array_equal(
            np.asarray(dst_l1.rec_scales.view(mx.uint16)),
            np.asarray(src_l1.rec_scales.view(mx.uint16)),
        )
        assert np.array_equal(np.asarray(dst_l1.rec_ef), np.asarray(src_l1.rec_ef))

        # Also test SharedDeltaSlotCache (fast_shared.gdn_cache.DeltaSlotCache) zero-copy restore & ef=None fallback.
        shared_dst = SharedDeltaSlotCache(state_mode="int8_ef4")
        _restore_kev_gdn_layers(mx, [shared_dst], [0], ((conv_snap[1],), (rec_snap[1],)))
        assert isinstance(shared_dst.rec_state, tuple) and len(shared_dst.rec_state) == 3
        assert np.array_equal(np.asarray(shared_dst.rec_state[0]), np.asarray(src_l1.rec_codes))
        assert np.array_equal(np.asarray(shared_dst.rec_state[2]), np.asarray(src_l1.rec_ef))

        shared_no_ef = SharedDeltaSlotCache(state_mode="int8_ef4")
        no_ef_snap = ((conv_snap[1],), ((b"int8_ef4", rec_snap[1][1], rec_snap[1][2], None),))
        _restore_kev_gdn_layers(mx, [shared_no_ef], [0], no_ef_snap)
        assert isinstance(shared_no_ef.rec_state, tuple) and len(shared_no_ef.rec_state) == 3
        assert shared_no_ef.rec_state[2].dtype == mx.uint16

    # ReplaySSM pending ring flush before capture with 0 getter calls.
    class _FakePendingRing:
        def __init__(self, payload: Any) -> None:
            self.has_pending = True
            self.flushes = 0
            self._payload = payload

        def flush(self, base: Any, *, state_mode: str, exact_order: bool = False) -> Any:
            _ = base, state_mode, exact_order
            self.flushes += 1
            self.has_pending = False
            return self._payload

        def reset(self) -> None:
            self.has_pending = False

    ring_slot = _NoGetterDeltaSlotCache(state_mode="int8_ef4")
    ring_slot.rec_state = mx.array(ref_l1, dtype=mx.float32)
    updated_ef4 = quantize_gdn_state_ef4(mx.array(ref_l1 * 0.5, dtype=mx.float32))
    mx.eval(*updated_ef4)
    fake_ring = _FakePendingRing(updated_ef4)
    ring_slot._replay_ring = fake_ring  # type: ignore[assignment]
    ring_slot.rec_state_getter_calls = 0
    _, rec_ring, ring_eval = _snapshot_kev_gdn_layers(mx, [ring_slot], [0], compress_int8=True)
    mx.eval(*ring_eval)
    assert fake_ring.flushes == 1
    assert ring_slot.rec_state_getter_calls == 0
    assert isinstance(rec_ring[0], tuple) and rec_ring[0][0] == b"int8_ef4"
    assert np.array_equal(np.asarray(rec_ring[0][1]), np.asarray(updated_ef4[0]))

    # Uninitialized int8_ef4 slot snapshots to None with 0 getter calls.
    empty_slot = _NoGetterDeltaSlotCache(state_mode="int8_ef4")
    _, rec_empty, empty_eval = _snapshot_kev_gdn_layers(mx, [empty_slot], [0], compress_int8=True)
    assert empty_slot.rec_state_getter_calls == 0
    assert rec_empty == (None,) and empty_eval == []

    # Backward-compatible restore of legacy 3-tuple int8_blk32 snapshots across all target cache types.
    q_leg, s_leg = quantize_gdn_state_block32(mx.array(ref_l1, dtype=mx.float32))
    expected_leg_f32 = dequantize_gdn_state_block32(q_leg, s_leg, out_dtype=mx.float32)
    expected_leg_bf16 = dequantize_gdn_state_block32(q_leg, s_leg, out_dtype=mx.bfloat16)
    mx.eval(q_leg, s_leg, expected_leg_f32, expected_leg_bf16)

    # 1) Plain Kev `_DeltaCache` (state_mode=None) via `_restore_single_cache_from_match`.
    stub = KevMlxBackend.__new__(KevMlxBackend)
    stub._mx = mx
    stub._full_layer_indices = []
    stub._linear_layer_indices = [0, 1]
    stub.backbone = SimpleNamespace(make_cache=lambda: [_SpyDeltaCache(), _SpyDeltaCache()])
    legacy_match = SimpleNamespace(
        reused_tokens=64,
        chunks=(),
        snapshot=((conv_fp, conv_fp), ((q_leg, s_leg, mx.float32), (q_leg, s_leg, mx.bfloat16))),
    )
    restored_legacy = stub._restore_single_cache_from_match(legacy_match)
    mx.eval(restored_legacy[0].rec_state, restored_legacy[1].rec_state)
    assert restored_legacy[0].rec_state.dtype == mx.float32
    assert np.array_equal(np.asarray(restored_legacy[0].rec_state), np.asarray(expected_leg_f32))
    assert restored_legacy[1].rec_state.dtype == mx.bfloat16
    assert np.array_equal(
        np.asarray(restored_legacy[1].rec_state.view(mx.uint16)),
        np.asarray(expected_leg_bf16.view(mx.uint16)),
    )

    # 2) Legacy 3-tuple restored into `int8_blk32` & `int8_ef4` DeltaSlotCache (zero-copy).
    blk_dst = SharedDeltaSlotCache(state_mode="int8_blk32")
    ef4_dst = SharedDeltaSlotCache(state_mode="int8_ef4")
    _restore_kev_gdn_layers(
        mx, [blk_dst, ef4_dst], [0, 1], ((conv_fp, conv_fp), ((q_leg, s_leg, mx.float32), (q_leg, s_leg, None)))
    )
    assert isinstance(blk_dst.rec_state, tuple) and len(blk_dst.rec_state) == 2
    assert isinstance(ef4_dst.rec_state, tuple) and len(ef4_dst.rec_state) == 3
    assert ef4_dst.rec_state[2].dtype == mx.uint16
    assert np.all(np.asarray(ef4_dst.rec_state[2]) == 0)

    # 3) Cross-mode restore of int8_ef4 4-tuple into fp32 / bf16 / int8_blk32 caches.
    ef4_snap_tuple = (b"int8_ef4", *updated_ef4)
    ref_ef4_f32 = dequantize_gdn_state(updated_ef4, dtype=mx.float32)
    mx.eval(ref_ef4_f32)
    for mode in ("fp32", "bf16", "int8_blk32"):
        dst_m = Qwen3DeltaSlotCache(state_mode=mode)
        _restore_kev_gdn_layers(mx, [dst_m], [0], ((conv_fp,), (ef4_snap_tuple,)))
        if mode == "int8_blk32":
            assert dst_m.rec_codes is not None and dst_m.rec_ef is None
        else:
            got_m = np.asarray(dst_m.rec_state.astype(mx.float32))
            assert np.allclose(got_m, np.asarray(ref_ef4_f32), atol=2e-2 if mode == "bf16" else 1e-6)

    # 4) Live int8_blk32 SharedDeltaSlotCache snapshots cleanly under both compress_int8=True/False.
    blk_live = SharedDeltaSlotCache(state_mode="int8_blk32", rec_state=quantize_gdn_state_blk32(mx.array(ref_l1)))
    _, rec_blk_c, ev_c = _snapshot_kev_gdn_layers(mx, [blk_live], [0], compress_int8=True)
    _, rec_blk_u, ev_u = _snapshot_kev_gdn_layers(mx, [blk_live], [0], compress_int8=False)
    mx.eval(*ev_c, *ev_u)
    assert isinstance(rec_blk_c[0], tuple) and len(rec_blk_c[0]) == 3
    assert isinstance(rec_blk_u[0], mx.array) and rec_blk_u[0].shape == shape


def test_kev4b_prefix_tree_end_to_end_snapshot_and_ram_budget_cpu() -> None:
    """Verify full `_prefill_state_with_prefix_tree` + `_run_batched_shared_prefix_groups` and RAM <= 1.35x blk32."""
    rng = np.random.default_rng(99)
    # Use the exact Kev-4B (Qwen3.5-4B) 32-layer topology (24 linear + 8 full attention), scaled 1/16 in
    # head count/width so CPU test runs in milliseconds while preserving the exact Kev-4B KV-to-GDN ratio:
    # Full Kev-4B: 8 FullAttn (kv_heads=4, head_dim=256, chunk=256, bf16) = 8.0 MiB KV/chunk,
    #              24 GDN (Hv=32, Dv=128, Dk=128, conv_k-1=3, conv_dim=8192) = 1.125 MiB conv + 48 MiB FP32 rec.
    # Scaled 1/16 (kv_heads=1, head_dim=64; Hv=2, Dv=128, Dk=128, conv_dim=512): exact 1:16 byte ratio!
    num_layers = 32
    full_indices = [i for i in range(num_layers) if (i + 1) % 4 == 0]
    linear_indices = [i for i in range(num_layers) if (i + 1) % 4 != 0]
    assert len(full_indices) == 8 and len(linear_indices) == 24 and linear_indices[0] == 0

    chunk_tokens = 256
    rec_shape = (1, 2, 128, 128)
    conv_shape = (1, 3, 512)

    class _FakeKev4bBackbone:
        _supports_stateless_fused_pass = True

        def __init__(self) -> None:
            self.created_caches: list[list[Any]] = []
            self.backbone_writes: dict[int, int] = {l_idx: 0 for l_idx in linear_indices}
            self.last_written_bits: dict[int, np.ndarray] = {}
            self.layer_base = [
                mx.array(rng.normal(0.0, 0.5, size=rec_shape).astype(np.float32), dtype=mx.float32)
                for _ in range(num_layers)
            ]
            self.conv_base = [
                mx.array(rng.normal(0.0, 0.2, size=conv_shape).astype(np.float32), dtype=mx.bfloat16)
                for _ in range(num_layers)
            ]
            mx.eval(*self.layer_base, *self.conv_base)

        def make_cache(self) -> list[Any]:
            c = [
                _SpyDeltaCache() if i in linear_indices else _DummyFullAttnCache()
                for i in range(num_layers)
            ]
            self.created_caches.append(c)
            return c

        def __call__(
            self,
            input_ids: Any,
            cache: list[Any] | None = None,
            *,
            valid_token_scale: Any | None = None,
            attn_mask: Any = "causal",
            pos_2d: Any | None = None,
            owner_idx: Any | None = None,
            owner_is_identity: bool = False,
            write_state: bool = True,
        ) -> Any:
            _ = valid_token_scale, attn_mask, pos_2d, owner_idx, owner_is_identity
            bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            scale = mx.mean(input_ids.astype(mx.float32), axis=1).reshape(bsz, 1, 1, 1) * 1e-3
            if write_state and cache is not None:
                for l_idx in linear_indices:
                    prev = cache[l_idx].rec_state
                    delta = mx.broadcast_to(self.layer_base[l_idx], (bsz, *rec_shape[1:])) * (1.0 + scale)
                    new_rec = delta if prev is None else (prev * 0.9 + delta)
                    mx.eval(new_rec)
                    cache[l_idx].rec_state = new_rec
                    self.backbone_writes[l_idx] += 1
                    self.last_written_bits[l_idx] = np.asarray(new_rec.astype(mx.float32)).view(np.uint32).copy()
                    cache[l_idx].conv_state = mx.broadcast_to(self.conv_base[l_idx], (bsz, *conv_shape[1:]))
                for l_idx in full_indices:
                    k_new = mx.ones((bsz, 1, seq_len, 64), dtype=mx.bfloat16) * scale.astype(mx.bfloat16)
                    v_new = k_new * mx.array(0.5, dtype=mx.bfloat16)
                    if cache[l_idx].keys is None:
                        cache[l_idx].keys = k_new
                        cache[l_idx].values = v_new
                    else:
                        cache[l_idx].keys = mx.concatenate([cache[l_idx].keys, k_new], axis=2)
                        cache[l_idx].values = mx.concatenate([cache[l_idx].values, v_new], axis=2)
                    cache[l_idx].offset += seq_len
            return mx.zeros((bsz, seq_len, 16), dtype=mx.float32)

    bb = _FakeKev4bBackbone()
    tree = PrefixTree(chunk_tokens=chunk_tokens, byte_budget=64 << 20, admission_min_hits=1)
    kev = Kev4bMlxBackend.__new__(Kev4bMlxBackend)
    kev._mx = mx
    kev._np = np
    kev.backbone = bb
    kev._full_layer_indices = full_indices
    kev._linear_layer_indices = linear_indices
    kev.prefix_tree = tree
    kev._owns_prefix_tree = False
    kev.prefix_snapshot_stride = 1
    kev.profile = "interactive"
    kev.compress_gdn_prefix_int8 = True
    kev.pad_id = 0

    state_ids = [10 + (i % 97) for i in range(chunk_tokens + 12)]
    live_cache = kev._prefill_state_with_prefix_tree(state_ids)
    assert tree.node_count == 1 and tree.snapshot_count == 1

    # Zero snapshot-time overwrites on live cache across chunk [0:256] AND tail [256:268]:
    # exact setter call count must equal backbone writes (2: chunk + tail), with 0 extra writes during capture!
    for l_idx in linear_indices:
        assert bb.backbone_writes[l_idx] == 2
        assert live_cache[l_idx].rec_setter_calls == bb.backbone_writes[l_idx]
        after_bits = np.asarray(live_cache[l_idx].rec_state.astype(mx.float32)).view(np.uint32)
        assert np.array_equal(after_bits, bb.last_written_bits[l_idx])

    # Also test exact-chunk-aligned state (no tail step) so post-snapshot live rec_state is checked directly.
    exact_chunk_ids = [200 + (i % 89) for i in range(chunk_tokens)]
    bb_exact = _FakeKev4bBackbone()
    kev.backbone = bb_exact
    exact_live_cache = kev._prefill_state_with_prefix_tree(exact_chunk_ids)
    for l_idx in linear_indices:
        assert bb_exact.backbone_writes[l_idx] == 1
        assert exact_live_cache[l_idx].rec_setter_calls == 1
        after_bits = np.asarray(exact_live_cache[l_idx].rec_state.astype(mx.float32)).view(np.uint32)
        assert np.array_equal(after_bits, bb_exact.last_written_bits[l_idx])
    kev.backbone = bb

    # Verify stored PrefixTree node structure & exact RAM ratio vs legacy int8_blk32!
    m_hit = tree.match(state_ids, limit=len(state_ids), needs_snapshot=True)
    assert m_hit.reused_tokens == chunk_tokens
    conv_snaps, rec_snaps = m_hit.snapshot
    assert isinstance(rec_snaps[0], mx.array) and rec_snaps[0].dtype == mx.float32
    assert all(
        isinstance(rs, tuple) and len(rs) == 4 and rs[0] == b"int8_ef4"
        for rs in rec_snaps[1:]
    )

    # Compare actual PrefixTree node bytes (KV chunk + conv + rec) against legacy int8_blk32 & raw FP32.
    kv_chunk_bytes = payload_nbytes(m_hit.chunks[0])
    new_snap_bytes = payload_nbytes(m_hit.snapshot)
    new_node_bytes = kv_chunk_bytes + new_snap_bytes
    assert tree.bytes_held == new_node_bytes * 2  # 2 cached nodes (state_ids + exact_chunk_ids)

    # Construct exact legacy int8_blk32 snapshot bytes on the same tensors.
    rec_0_f32_bytes = int(rec_snaps[0].nbytes)
    legacy_blk32_rec_bytes = 0
    for gdn_i in range(len(linear_indices)):
        # Legacy compressed ALL 24 linear layers (including L0) to (int8 codes, bf16 scales, dtype).
        q_b, s_b = quantize_gdn_state_block32(mx.zeros(rec_shape, dtype=mx.float32))
        legacy_blk32_rec_bytes += int(q_b.nbytes) + int(s_b.nbytes)
    conv_total_bytes = payload_nbytes(conv_snaps)
    legacy_node_bytes = kv_chunk_bytes + conv_total_bytes + legacy_blk32_rec_bytes
    fp32_node_bytes = kv_chunk_bytes + conv_total_bytes + len(linear_indices) * rec_0_f32_bytes

    ram_ratio_vs_blk32 = new_node_bytes / legacy_node_bytes
    ram_ratio_vs_fp32 = new_node_bytes / fp32_node_bytes
    assert ram_ratio_vs_blk32 <= 1.35, (
        f"PrefixTree node RAM overhead {ram_ratio_vs_blk32:.4f}x exceeds 1.35x legacy int8_blk32 "
        f"(new={new_node_bytes}, legacy_blk32={legacy_node_bytes})"
    )
    assert ram_ratio_vs_fp32 < 0.55, f"Expected substantial savings vs FP32, got {ram_ratio_vs_fp32:.4f}x"

    # Also verify exact full-scale Kev-4B (Qwen3.5-4B) analytical byte ratio matches 1.330x <= 1.35x:
    full_kv_b = 8 * 2 * 1 * 4 * 256 * 256 * 2  # 8 FullAttn layers, 4 KV heads, D=256, chunk=256, bf16
    full_conv_b = 24 * 1 * 3 * 8192 * 2  # 24 GDN layers, conv_k-1=3, conv_dim=8192, bf16
    full_elems = 1 * 32 * 128 * 128
    full_legacy_b = full_kv_b + full_conv_b + 24 * (full_elems + (full_elems // 32) * 2)
    full_new_b = (
        full_kv_b
        + full_conv_b
        + (full_elems * 4)  # Layer 0 FP32
        + 23 * (full_elems + (full_elems // 32) * 2 + (full_elems // 4) * 2 + len(b"int8_ef4"))
    )
    assert abs((full_new_b / full_legacy_b) - ram_ratio_vs_blk32) < 5e-4
    assert (full_new_b / full_legacy_b) <= 1.35

    # Warm restore works cleanly via `_restore_single_cache_from_match`.
    restored = kev._restore_single_cache_from_match(m_hit)
    mx.eval(restored[0].rec_state, restored[1].rec_state)
    assert restored[0].rec_state.dtype == mx.float32
    assert restored[1].rec_state.dtype == mx.float32
    assert np.array_equal(
        np.asarray(restored[0].rec_state).view(np.uint32),
        np.asarray(rec_snaps[0]).view(np.uint32),
    )

    # Also verify batched publish path (`_run_batched_shared_prefix_groups`) uses int8_ef4 + L0 FP32 cleanly.
    tree_batch = PrefixTree(chunk_tokens=chunk_tokens, byte_budget=64 << 20, admission_min_hits=1)
    kev.prefix_tree = tree_batch
    kev._score_candidates_against_prefix_cache = lambda *a, **kw: None  # type: ignore[method-assign]
    shared_prefix = [50 + (i % 73) for i in range(chunk_tokens)]
    encoded_all = [
        (shared_prefix + [1, 2], [{"ids": [3, 4, 5], "decide": 2, "opts": [0, 1]}]),
        (shared_prefix + [6, 7], [{"ids": [3, 4, 5], "decide": 2, "opts": [0, 1]}]),
    ]
    out_by_orig: list[list[tuple[list[float], list[float]]]] = [[], []]
    kev._run_batched_shared_prefix_groups(
        [([0, 1], chunk_tokens)],
        encoded_all,
        out_by_orig,
        eff_b=4,
        br_chunk_lim=8,
    )
    m_batch = tree_batch.match(shared_prefix, limit=chunk_tokens, needs_snapshot=True)
    assert m_batch.reused_tokens == chunk_tokens
    _, batch_rec_snaps = m_batch.snapshot
    assert isinstance(batch_rec_snaps[0], mx.array) and batch_rec_snaps[0].dtype == mx.float32
    assert all(
        isinstance(rs, tuple) and len(rs) == 4 and rs[0] == b"int8_ef4"
        for rs in batch_rec_snaps[1:]
    )


@pytest.mark.parametrize("use_mlx_head", [True, False])
def test_kev_pointer_gather_idx_fail_closed_and_unsorted_duplicates_cpu(use_mlx_head: bool) -> None:
    """Prove LC2ICore Theorem E2 bounds: reject negative/OOB/bool indices, allow unsorted & duplicate valid indices."""
    stub = _make_pointer_stub(use_mlx_head=use_mlx_head)
    rng = np.random.default_rng(31415)
    B, L, D = 2, 10, 16
    h_np = rng.standard_normal((B, L, D)).astype(np.float32)
    h_mx = mx.array(h_np, dtype=mx.float32)
    mx.eval(h_mx)

    # 1. Valid unsorted, duplicate, boundary (0 and L-1), and numpy integer indices MUST succeed cleanly
    #    and match exact independent elementwise PointerHead scoring.
    valid_decs = [np.int32(9), 0]
    valid_opts = [[7, 2, 7, 0, 9], [9, 9, np.int64(4), 1]]
    got = stub._score_pointer_fp32(h_mx, valid_decs, valid_opts)
    assert len(got) == 2
    for ri in range(B):
        dec_i = int(valid_decs[ri])
        opts_i = [int(x) for x in valid_opts[ri]]
        ref_probs, ref_logits = stub._pointer_logits_and_probs(h_np[ri], dec_i, opts_i)
        got_probs, got_logits = got[ri]
        assert np.allclose(got_logits, ref_logits, atol=1e-5, rtol=1e-5)
        assert np.allclose(got_probs, ref_probs, atol=1e-5, rtol=1e-5)
        # Verify duplicate option positions produce identical logits!
        if ri == 0:
            assert abs(got_logits[0] - got_logits[2]) <= 1e-6
        else:
            assert abs(got_logits[0] - got_logits[1]) <= 1e-6

    # Variable-length rows including empty options & empty batch succeed cleanly.
    got_mixed = stub._score_pointer_fp32(h_mx, [5, 0], [[8, 3, 8], []])
    assert len(got_mixed[0][1]) == 3 and got_mixed[1] == ([], [])
    assert stub._score_pointer_fp32(h_mx, [3, 4], [[], []]) == [([], []), ([], [])]
    assert stub._score_pointer_fp32(h_mx, [], []) == []

    # 2. Fail-closed ValueError on negative, OOB (>= L), bool (True/False, np.bool_), and non-integer indices!
    bad_cases: list[tuple[list[Any], list[list[Any]]]] = [
        # Bool in decide_indices (Python bool is an int subclass!)
        ([True, 2], [[1, 2], [3, 4]]),
        ([False, 2], [[1, 2], [3, 4]]),
        ([np.bool_(True), 2], [[1, 2], [3, 4]]),
        # Bool in opts_list
        ([5, 2], [[1, True], [3, 4]]),
        ([5, 2], [[False, 2], [3, 4]]),
        ([5, 2], [[1, 2], [np.bool_(False)]]),
        # Negative in decide_indices / opts_list
        ([-1, 2], [[1, 2], [3, 4]]),
        ([5, -3], [[1, 2], [3, 4]]),
        ([5, 2], [[1, -1], [3, 4]]),
        ([5, 2], [[1, 2], [-2, 4]]),
        # OOB (>= L) in decide_indices / opts_list
        ([L, 2], [[1, 2], [3, 4]]),
        ([L + 5, 2], [[1, 2], [3, 4]]),
        ([5, 2], [[1, L], [3, 4]]),
        ([5, 2], [[1, 2], [3, L + 2]]),
        # Bad decide_indices must STILL fail closed even when all opts are empty (k_max == 0)!
        ([True, 0], [[], []]),
        ([-1, 0], [[], []]),
        ([L, 0], [[], []]),
        # Non-integral types (float, str, None)
        ([1.5, 2], [[1, 2], [3, 4]]),
        ([5, 2], [[1, "2"], [3, 4]]),
        ([None, 2], [[1, 2], [3, 4]]),
        # Length mismatch & batch OOB
        ([1], [[1, 2], [3, 4]]),
        ([1, 2, 3], [[0], [1], [2]]),
    ]
    for bad_decs, bad_opts in bad_cases:
        with pytest.raises(ValueError):
            stub._score_pointer_fp32(h_mx, bad_decs, bad_opts)

    # 3. Direct `_pointer_logits_and_probs` also fails closed on negative/OOB/bool!
    for bad_dec, bad_opt in [
        (True, [0, 1]),
        (False, [0, 1]),
        (-1, [0, 1]),
        (L, [0, 1]),
        (2, [0, True]),
        (2, [0, False]),
        (2, [0, -1]),
        (2, [0, L]),
    ]:
        with pytest.raises(ValueError):
            stub._pointer_logits_and_probs(h_np[0], bad_dec, bad_opt)

    # 4. Zero-length sequence fails closed for any index, succeeds only for empty batch.
    h_empty = mx.zeros((1, 0, D), dtype=mx.float32)
    mx.eval(h_empty)
    with pytest.raises(ValueError):
        stub._score_pointer_fp32(h_empty, [0], [[]])
    assert stub._score_pointer_fp32(h_empty, [], []) == []


def test_kev_pointer_gather_validation_shapeless_fake_array_and_callers_cpu() -> None:
    """Verify shapeless `_FakeArray` fallback (no `.shape`) and caller paths do not swallow bool/OOB via int()."""
    stub = _make_pointer_stub(use_mlx_head=False)
    rng = np.random.default_rng(7)
    h_np = rng.standard_normal((1, 6, 16)).astype(np.float32)

    class _ShapelessArray:
        def astype(self, _dt: Any) -> np.ndarray:
            return h_np

    # Shapeless array rejects bool, negative, and OOB >= 6.
    for bad_decs, bad_opts in [
        ([True], [[0, 1]]),
        ([-1], [[0, 1]]),
        ([6], [[0, 1]]),
        ([2], [[0, False]]),
        ([2], [[0, 6]]),
    ]:
        with pytest.raises(ValueError):
            stub._score_pointer_fp32(_ShapelessArray(), bad_decs, bad_opts)

    # Valid unsorted/duplicate on shapeless array succeeds.
    probs, logits = stub._score_pointer_fp32(_ShapelessArray(), [5], [[4, 1, 4]])[0]
    assert len(probs) == 3 and abs(logits[0] - logits[2]) <= 1e-6

    # Caller path `_run_one_pass_single_question_waves` must reject bool / negative / OOB branch indices
    # BEFORE adding `q_off` (otherwise `q_off + (-1)` or `q_off + True` would silently alias state tokens!).
    stub.pad_id = 0
    stub.backbone = lambda ids, *_a, **_kw: mx.zeros((*ids.shape, 16), dtype=mx.float32)
    for bad_row in (
        {"ids": [1, 2, 3], "decide": True, "opts": [0, 1]},
        {"ids": [1, 2, 3], "decide": -1, "opts": [0, 1]},
        {"ids": [1, 2, 3], "decide": 3, "opts": [0, 1]},
        {"ids": [1, 2, 3], "decide": 2, "opts": [0, False]},
        {"ids": [1, 2, 3], "decide": 2, "opts": [0, -1]},
        {"ids": [1, 2, 3], "decide": 2, "opts": [0, 3]},
    ):
        with pytest.raises(ValueError):
            stub._run_one_pass_single_question_waves(
                [0],
                [([10, 11, 12, 13], [bad_row])],
                [[]],
                eff_b=1,
            )

    # Also check `_score_single_cache_branches` and `_score_candidates_against_prefix_cache` reject bool/OOB!
    for bad_row in (
        {"ids": [1, 2, 3], "decide": True, "opts": [0, 1]},
        {"ids": [1, 2, 3], "decide": -1, "opts": [0, 1]},
        {"ids": [1, 2, 3], "decide": 3, "opts": [0, 1]},
        {"ids": [1, 2, 3], "decide": 2, "opts": [0, False]},
    ):
        with pytest.raises(ValueError):
            stub._score_single_cache_branches([], [bad_row], br_chunk_lim=4)

    class _FusedStubBackbone:
        _supports_stateless_fused_pass = True

        def __call__(self, ids: Any, *_a: Any, **_kw: Any) -> Any:
            return mx.zeros((*ids.shape, 16), dtype=mx.float32)

    stub.backbone = _FusedStubBackbone()
    for bad_row in (
        {"ids": [1, 2, 3], "decide": False, "opts": [0, 1]},
        {"ids": [1, 2, 3], "decide": -1, "opts": [0, 1]},
        {"ids": [1, 2, 3], "decide": 3, "opts": [0, 1]},
        {"ids": [1, 2, 3], "decide": 2, "opts": [0, True]},
    ):
        with pytest.raises(ValueError):
            stub._score_candidates_against_prefix_cache(
                [],
                [4],
                [0],
                4,
                [[0]],
                [([10, 11, 12, 13, 14, 15], [bad_row])],
                [[]],
                br_chunk_lim=4,
            )

    # Direct helper check matches LC2ICore Theorem E2 unsorted/duplicate acceptance.
    decs_ok, opts_ok = _validate_pointer_gather_indices([9, 5], [[9, 5, 5], [7, 0, 7]], seq_len=10)
    assert decs_ok == [9, 5] and opts_ok == [[9, 5, 5], [7, 0, 7]]


def test_kev_batched_bg2_row_isolation_warm_merge_and_row_slice_cpu() -> None:
    """Verify B_g=2 shared-prefix row isolation, warm merge, and row_slice=slice(1,2) on int8_ef4/ef=None/dense."""
    from fast_qwen3.model import DeltaSlotCache as Qwen3DeltaSlotCache

    rng = np.random.default_rng(2026)

    # 1. Direct row_slice=slice(1, 2) on batched B=2 caches: int8_ef4 (with ef & ef=None) and dense FP32.
    shape_b2 = (2, 4, 16, 128)
    conv_b2 = mx.array(rng.normal(0.0, 0.2, size=(2, 3, 128)).astype(np.float32), dtype=mx.bfloat16)
    rec_l0_np = rng.normal(0.0, 0.6, size=shape_b2).astype(np.float32)
    rec_l0_np[1] += 3.5  # Distinct row 0 vs row 1 distributions
    rec_l1_np = rng.normal(0.0, 0.6, size=shape_b2).astype(np.float32)
    rec_l1_np[1] -= 4.0

    class _NoGetterQwen3Delta(Qwen3DeltaSlotCache):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.getter_calls = 0
            super().__init__(*args, **kwargs)

        @property
        def rec_state(self) -> mx.array | None:
            self.getter_calls += 1
            return super().rec_state

        @rec_state.setter
        def rec_state(self, value: Any) -> None:
            Qwen3DeltaSlotCache.rec_state.fset(self, value)  # type: ignore[misc]

    # 1a) int8_ef4 with non-None ef (Qwen3DeltaSlotCache & SharedDeltaSlotCache)
    ef4_b2 = _NoGetterQwen3Delta(state_mode="int8_ef4", conv_state=conv_b2)
    ef4_b2.rec_state = mx.array(rec_l1_np, dtype=mx.float32)
    mx.eval(ef4_b2.rec_codes, ef4_b2.rec_scales, ef4_b2.rec_ef)
    ef4_b2.getter_calls = 0
    c_sl, r_sl, ev_sl = _snapshot_kev_gdn_layers(
        mx, [ef4_b2], [0], compress_int8=True, row_slice=slice(1, 2)
    )
    mx.eval(*ev_sl)
    assert ef4_b2.getter_calls == 0
    assert c_sl[0].shape == (1, 3, 128)
    assert np.array_equal(np.asarray(c_sl[0].view(mx.uint16)), np.asarray(conv_b2[1:2].view(mx.uint16)))
    assert isinstance(r_sl[0], tuple) and len(r_sl[0]) == 4 and r_sl[0][0] == b"int8_ef4"
    _, q1, s1, ef1 = r_sl[0]
    assert q1.shape == (1, 4, 16, 128) and s1.shape == (1, 4, 16, 4) and ef1.shape == (1, 4, 16, 32)
    assert np.array_equal(np.asarray(q1), np.asarray(ef4_b2.rec_codes[1:2]))
    assert np.array_equal(np.asarray(s1.view(mx.uint16)), np.asarray(ef4_b2.rec_scales[1:2].view(mx.uint16)))
    assert np.array_equal(np.asarray(ef1), np.asarray(ef4_b2.rec_ef[1:2]))
    assert not np.array_equal(np.asarray(q1), np.asarray(ef4_b2.rec_codes[0:1]))

    # 1b) int8_ef4 with ef=None (SharedDeltaSlotCache storing 2-tuple or (q, s, None))
    q_b2, s_b2 = quantize_gdn_state_blk32(mx.array(rec_l1_np, dtype=mx.float32))
    mx.eval(q_b2, s_b2)
    shared_no_ef_b2 = SharedDeltaSlotCache(
        state_mode="int8_ef4", conv_state=conv_b2, rec_state=(q_b2, s_b2, None)  # type: ignore[arg-type]
    )
    _, r_no_ef_sl, ev_no_ef = _snapshot_kev_gdn_layers(
        mx, [shared_no_ef_b2], [0], compress_int8=True, row_slice=slice(1, 2)
    )
    mx.eval(*ev_no_ef)
    assert isinstance(r_no_ef_sl[0], tuple) and len(r_no_ef_sl[0]) == 4
    assert r_no_ef_sl[0][0] == b"int8_ef4" and r_no_ef_sl[0][3] is None
    assert np.array_equal(np.asarray(r_no_ef_sl[0][1]), np.asarray(q_b2[1:2]))
    assert np.array_equal(np.asarray(r_no_ef_sl[0][2].view(mx.uint16)), np.asarray(s_b2[1:2].view(mx.uint16)))

    # 1c) Dense FP32 batched B=2 cache: L0 exact FP32 row 1, L1 int8_ef4 row 1, 0 setter writes!
    dense_l0 = _SpyDeltaCache(conv_state=conv_b2, rec_state=mx.array(rec_l0_np, dtype=mx.float32))
    dense_l1 = _SpyDeltaCache(conv_state=conv_b2, rec_state=mx.array(rec_l1_np, dtype=mx.float32))
    mx.eval(dense_l0.rec_state, dense_l1.rec_state)
    dense_l0.rec_setter_calls = 0
    dense_l1.rec_setter_calls = 0
    _, r_dense_sl, ev_dense = _snapshot_kev_gdn_layers(
        mx, [dense_l0, dense_l1], [0, 1], compress_int8=True, row_slice=slice(1, 2)
    )
    mx.eval(*ev_dense)
    assert dense_l0.rec_setter_calls == 0 and dense_l1.rec_setter_calls == 0
    assert isinstance(r_dense_sl[0], mx.array) and r_dense_sl[0].shape == (1, 4, 16, 128)
    assert np.array_equal(np.asarray(r_dense_sl[0]).view(np.uint32), rec_l0_np[1:2].view(np.uint32))
    assert isinstance(r_dense_sl[1], tuple) and len(r_dense_sl[1]) == 4 and r_dense_sl[1][0] == b"int8_ef4"
    dq_row1 = np.asarray(dequantize_gdn_state(r_dense_sl[1][1:], dtype=mx.float32))
    assert _sqnr_db(rec_l1_np[1:2], dq_row1) >= 60.0

    # 2. End-to-end B_g=2 cold publish + warm merge in `_run_batched_shared_prefix_groups`.
    chunk_tokens = 32
    linear_indices = [0, 1]
    full_indices = [2]
    row_rec_shape = (1, 4, 16, 128)
    row_conv_shape = (1, 3, 128)

    class _Bg2Backbone:
        _supports_stateless_fused_pass = True

        def __init__(self) -> None:
            self.w0 = mx.array(rng.normal(0.0, 0.5, size=row_rec_shape).astype(np.float32))
            self.w1 = mx.array(rng.normal(0.0, 0.5, size=row_rec_shape).astype(np.float32))
            self.cv = mx.array(rng.normal(0.0, 0.2, size=row_conv_shape).astype(np.float32), dtype=mx.bfloat16)
            mx.eval(self.w0, self.w1, self.cv)

        def make_cache(self) -> list[Any]:
            return [_SpyDeltaCache(), _SpyDeltaCache(), _DummyFullAttnCache()]

        def __call__(self, input_ids: Any, cache: list[Any], **_kw: Any) -> Any:
            bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            # Row-specific distinct multiplier + offset based on each row's first token ID.
            tok0 = input_ids[:, 0].astype(mx.float32).reshape(bsz, 1, 1, 1)
            cache[0].rec_state = mx.broadcast_to(self.w0, (bsz, *row_rec_shape[1:])) * (0.01 * tok0) + (0.05 * tok0)
            cache[1].rec_state = mx.broadcast_to(self.w1, (bsz, *row_rec_shape[1:])) * (0.02 * tok0) - (0.03 * tok0)
            cache[0].conv_state = mx.broadcast_to(self.cv, (bsz, *row_conv_shape[1:])) * (0.01 * tok0.reshape(bsz, 1, 1)).astype(mx.bfloat16)
            cache[1].conv_state = mx.broadcast_to(self.cv, (bsz, *row_conv_shape[1:])) * (0.02 * tok0.reshape(bsz, 1, 1)).astype(mx.bfloat16)
            k_new = mx.ones((bsz, 1, seq_len, 16), dtype=mx.bfloat16) * tok0.astype(mx.bfloat16)
            cache[2].keys = k_new
            cache[2].values = k_new * mx.array(0.5, dtype=mx.bfloat16)
            cache[2].offset = seq_len
            return mx.zeros((bsz, seq_len, 8), dtype=mx.float32)

    captured_caches: list[list[Any]] = []
    tree = PrefixTree(chunk_tokens=chunk_tokens, byte_budget=16 << 20, admission_min_hits=1)
    kev = Kev4bMlxBackend.__new__(Kev4bMlxBackend)
    kev._mx = mx
    kev._np = np
    kev.backbone = _Bg2Backbone()
    kev._linear_layer_indices = linear_indices
    kev._full_layer_indices = full_indices
    kev.prefix_tree = tree
    kev._owns_prefix_tree = False
    kev.profile = "interactive"
    kev.compress_gdn_prefix_int8 = True
    kev.pad_id = 0
    kev._score_candidates_against_prefix_cache = (  # type: ignore[method-assign]
        lambda prefix_cache, *_a, **_kw: captured_caches.append(prefix_cache)
    )

    pref_a = [100 + i for i in range(chunk_tokens)]
    pref_b = [300 + i for i in range(chunk_tokens)]
    encoded_all = [
        (pref_a + [1], [{"ids": [5, 6, 7], "decide": 2, "opts": [0, 1]}]),
        (pref_a + [2], [{"ids": [5, 6, 7], "decide": 2, "opts": [0, 1]}]),
        (pref_b + [3], [{"ids": [5, 6, 7], "decide": 2, "opts": [0, 1]}]),
        (pref_b + [4], [{"ids": [5, 6, 7], "decide": 2, "opts": [0, 1]}]),
    ]
    groups = [([0, 1], chunk_tokens), ([2, 3], chunk_tokens)]

    # Cold pass: B_g=2 batched publish populates both distinct prefixes.
    kev._run_batched_shared_prefix_groups(groups, encoded_all, [[] for _ in range(4)], eff_b=4, br_chunk_lim=8)
    assert len(captured_caches) == 1
    cold_cache = captured_caches[0]
    cold_l0 = np.asarray(cold_cache[0].rec_state.astype(mx.float32))
    cold_l1 = np.asarray(cold_cache[1].rec_state.astype(mx.float32))
    assert not np.allclose(cold_l0[0], cold_l0[1])
    assert not np.allclose(cold_l1[0], cold_l1[1])

    # Warm pass: restores both groups individually and merges them into a B_g=2 merged_cache!
    kev._run_batched_shared_prefix_groups(groups, encoded_all, [[] for _ in range(4)], eff_b=4, br_chunk_lim=8)
    assert len(captured_caches) == 2
    warm_cache = captured_caches[1]
    warm_l0 = np.asarray(warm_cache[0].rec_state.astype(mx.float32))
    warm_l1 = np.asarray(warm_cache[1].rec_state.astype(mx.float32))
    assert warm_l0.shape == cold_l0.shape and warm_l1.shape == cold_l1.shape

    # Row 0 and Row 1 L0 are 0.0 ULP exact matches (zero cross-row contamination!).
    assert np.array_equal(warm_l0[0].view(np.uint32), cold_l0[0].view(np.uint32))
    assert np.array_equal(warm_l0[1].view(np.uint32), cold_l0[1].view(np.uint32))
    # Row 0 and Row 1 L1 match their respective EF4 states at >= 60 dB SQNR and stay strictly isolated!
    assert _sqnr_db(cold_l1[0], warm_l1[0]) >= 60.0
    assert _sqnr_db(cold_l1[1], warm_l1[1]) >= 60.0
    assert _sqnr_db(cold_l1[0], warm_l1[1]) < 5.0
    assert _sqnr_db(cold_l1[1], warm_l1[0]) < 5.0


def test_kev_int8_ef4_tight_budget_rollback_and_keyboard_interrupt_parity_cpu() -> None:
    """Verify 74361f29 locked rollback parity under compress_gdn_prefix_int8=True (tight budget + KeyboardInterrupt)."""
    rng = np.random.default_rng(7436)
    chunk_tokens = 32
    linear_indices = [0, 1]
    full_indices = [2]
    rec_shape = (1, 2, 16, 128)
    conv_shape = (1, 3, 128)

    class _RollbackBackbone:
        _supports_stateless_fused_pass = True

        def __init__(self) -> None:
            self.w0 = mx.array(rng.normal(0.0, 0.5, size=rec_shape).astype(np.float32))
            self.w1 = mx.array(rng.normal(0.0, 0.5, size=rec_shape).astype(np.float32))
            self.cv = mx.array(rng.normal(0.0, 0.2, size=conv_shape).astype(np.float32), dtype=mx.bfloat16)
            mx.eval(self.w0, self.w1, self.cv)
            self.writes: dict[int, int] = {0: 0, 1: 0}

        def make_cache(self) -> list[Any]:
            return [_SpyDeltaCache(), _SpyDeltaCache(), _DummyFullAttnCache()]

        def __call__(self, input_ids: Any, cache: list[Any], **_kw: Any) -> Any:
            bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
            for l_idx, w in ((0, self.w0), (1, self.w1)):
                prev = cache[l_idx].rec_state
                d = mx.broadcast_to(w, (bsz, *rec_shape[1:]))
                cache[l_idx].rec_state = d if prev is None else (prev * 0.9 + d)
                self.writes[l_idx] += 1
                cache[l_idx].conv_state = mx.broadcast_to(self.cv, (bsz, *conv_shape[1:]))
            k_new = mx.ones((bsz, 1, seq_len, 16), dtype=mx.bfloat16)
            if cache[2].keys is None:
                cache[2].keys = k_new
                cache[2].values = k_new * mx.array(0.5, dtype=mx.bfloat16)
            else:
                cache[2].keys = mx.concatenate([cache[2].keys, k_new], axis=2)
                cache[2].values = mx.concatenate([cache[2].values, k_new * mx.array(0.5, dtype=mx.bfloat16)], axis=2)
            cache[2].offset += seq_len
            return mx.zeros((bsz, seq_len, 8), dtype=mx.float32)

    def _make_kev(tree: PrefixTree, *, stride: int = 2) -> tuple[Kev4bMlxBackend, _RollbackBackbone]:
        bb = _RollbackBackbone()
        kev = Kev4bMlxBackend.__new__(Kev4bMlxBackend)
        kev._mx = mx
        kev._np = np
        kev.backbone = bb
        kev._linear_layer_indices = linear_indices
        kev._full_layer_indices = full_indices
        kev.prefix_tree = tree
        kev._owns_prefix_tree = False
        kev.prefix_snapshot_stride = stride
        kev.profile = "interactive"
        kev.compress_gdn_prefix_int8 = True
        kev.pad_id = 0
        kev._score_candidates_against_prefix_cache = lambda *_a, **_kw: None  # type: ignore[method-assign]
        return kev, bb

    seq_2chunks = [10 + (i % 50) for i in range(chunk_tokens * 2)]

    # Measure exact KV chunk bytes & int8_ef4 snapshot bytes via a generous probe tree.
    probe_tree = PrefixTree(chunk_tokens=chunk_tokens, byte_budget=16 << 20, admission_min_hits=1)
    probe_kev, _ = _make_kev(probe_tree, stride=2)
    probe_kev._prefill_state_with_prefix_tree(seq_2chunks)
    assert probe_tree.node_count == 2 and probe_tree.snapshot_count == 1
    with probe_tree._lock:
        nodes_by_depth = {n.depth: n for n in probe_tree._nodes.values()}
        kv_chunk_b = int(nodes_by_depth[1].chunk_bytes)
        snap_b = int(nodes_by_depth[2].snapshot_bytes)
    assert kv_chunk_b > 0 and snap_b > 0

    # 1. Tight-budget attach_snapshot failure: fits both KV chunks (2 * kv_chunk_b) but NOT + int8_ef4 snapshot.
    #    Both uncommitted keys must roll back leaving 0 orphans AND live cache must have 0 snapshot-time writes!
    tight_budget = 2 * kv_chunk_b + (snap_b // 2)
    tight_tree = PrefixTree(chunk_tokens=chunk_tokens, byte_budget=tight_budget, admission_min_hits=1)
    tight_kev, tight_bb = _make_kev(tight_tree, stride=2)
    live_cache = tight_kev._prefill_state_with_prefix_tree(seq_2chunks)
    assert tight_tree.node_count == 0
    assert tight_tree.snapshot_count == 0
    assert tight_tree.bytes_held == 0
    for l_idx in linear_indices:
        assert live_cache[l_idx].rec_setter_calls == tight_bb.writes[l_idx]

    # 2. KeyboardInterrupt raised during attach_snapshot in `_prefill_state_with_prefix_tree`: rolls back 0 orphans.
    ki_tree = PrefixTree(chunk_tokens=chunk_tokens, byte_budget=16 << 20, admission_min_hits=1)
    ki_tree.attach_snapshot = lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt("boom"))  # type: ignore[method-assign]
    ki_kev, _ = _make_kev(ki_tree, stride=2)
    with pytest.raises(KeyboardInterrupt, match="boom"):
        ki_kev._prefill_state_with_prefix_tree(seq_2chunks)
    assert ki_tree.node_count == 0 and ki_tree.snapshot_count == 0 and ki_tree.bytes_held == 0

    # 3. KeyboardInterrupt raised during attach_snapshot in `_run_batched_shared_prefix_groups`: rolls back 0 orphans.
    ki_batch_tree = PrefixTree(chunk_tokens=chunk_tokens, byte_budget=16 << 20, admission_min_hits=1)
    ki_batch_tree.attach_snapshot = lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt("batch_boom"))  # type: ignore[method-assign]
    ki_batch_kev, _ = _make_kev(ki_batch_tree, stride=2)
    encoded_all = [
        (seq_2chunks + [1], [{"ids": [5, 6, 7], "decide": 2, "opts": [0, 1]}]),
        (seq_2chunks + [2], [{"ids": [5, 6, 7], "decide": 2, "opts": [0, 1]}]),
    ]
    with pytest.raises(KeyboardInterrupt, match="batch_boom"):
        ki_batch_kev._run_batched_shared_prefix_groups(
            [([0, 1], chunk_tokens * 2)], encoded_all, [[], []], eff_b=2, br_chunk_lim=4
        )
    assert ki_batch_tree.node_count == 0 and ki_batch_tree.snapshot_count == 0 and ki_batch_tree.bytes_held == 0


def test_kev_unequal_length_right_pad_oob_fails_before_backbone_cpu() -> None:
    """Prove Finding 1: shorter row in unequal-length batch rejects OOB index < max_l BEFORE backbone forward."""
    # Row 0 has length 3, row 1 has length 6 (max_l = 6). Index 4 on row 0 is OOB for row 0 (< max_l)!
    row_long_ok = {"ids": [20, 21, 22, 23, 24, 25], "decide": 5, "opts": [1, 3]}
    bad_short_rows = (
        {"ids": [10, 11, 12], "decide": 4, "opts": [0, 1]},  # decide=4 >= 3 (but < max_l=6!)
        {"ids": [10, 11, 12], "decide": 2, "opts": [0, 4]},  # opt=4 >= 3 (but < max_l=6!)
        {"ids": [10, 11, 12], "decide": True, "opts": [0, 1]},
        {"ids": [10, 11, 12], "decide": 2, "opts": [0, False]},
    )

    class _CountingNonFusedBackbone:
        _supports_stateless_fused_pass = False

        def __init__(self) -> None:
            self.calls = 0

        def make_cache(self) -> list[Any]:
            return [_SpyDeltaCache(), _DummyFullAttnCache()]

        def __call__(self, ids: Any, *_a: Any, **_kw: Any) -> Any:
            self.calls += 1
            return mx.zeros((*ids.shape, 16), dtype=mx.float32)

    stub = _make_pointer_stub(use_mlx_head=True)
    stub.pad_id = 0
    stub.batch_docs = 4
    stub.max_branch_batch = 8
    stub.prefix_tree = None
    stub._owns_prefix_tree = False
    stub._batched_lcp_enabled = False
    stub._linear_layer_indices = [0]
    stub._full_layer_indices = [1]

    # 1. `_score_single_cache_branches` must fail closed before calling backbone.
    for bad_short in bad_short_rows:
        bb = _CountingNonFusedBackbone()
        stub.backbone = bb
        with pytest.raises(ValueError):
            stub._score_single_cache_branches([], [bad_short, row_long_ok], br_chunk_lim=4)
        assert bb.calls == 0

    # 2. `_score_candidates_against_prefix_cache` (non-fused path) must fail closed before calling backbone.
    prefix_cache = [
        _SpyDeltaCache(
            conv_state=mx.zeros((1, 3, 16), dtype=mx.bfloat16),
            rec_state=mx.zeros((1, 2, 4, 32), dtype=mx.float32),
        ),
        _DummyFullAttnCache(
            keys=mx.zeros((1, 1, 4, 16), dtype=mx.bfloat16),
            values=mx.zeros((1, 1, 4, 16), dtype=mx.bfloat16),
            offset=4,
        ),
    ]
    for bad_short in bad_short_rows:
        bb = _CountingNonFusedBackbone()
        stub.backbone = bb
        encoded = [
            ([1, 2, 3, 4, 5], [bad_short]),
            ([1, 2, 3, 4, 6], [row_long_ok]),
        ]
        with pytest.raises(ValueError):
            stub._score_candidates_against_prefix_cache(
                prefix_cache,
                [4],
                [0],
                4,
                [[0, 1]],
                encoded,
                [[], []],
                br_chunk_lim=4,
            )
        assert bb.calls == 0

    # 3. `_run_batched_pointer` (multi-doc wave) must fail closed before calling backbone.
    for bad_short in bad_short_rows:
        bb = _CountingNonFusedBackbone()
        stub.backbone = bb
        encoded_map = {
            "doc0": ([1, 2, 3, 4], [bad_short]),
            "doc1": ([5, 6, 7, 8], [row_long_ok]),
        }
        stub.encode_questions = lambda st, _qs, **_kw: encoded_map[st]  # type: ignore[method-assign]
        with pytest.raises(ValueError):
            stub._run_batched_pointer([("doc0", [{}]), ("doc1", [{}])], batch_docs=4)
        assert bb.calls == 0
