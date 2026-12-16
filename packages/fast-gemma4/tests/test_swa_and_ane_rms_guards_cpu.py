"""Pure-CPU unit tests for `BUG-SWA-1` (SWA ring `L_q > T_cap` tail-slicing guards) and
`BUG-RMS-2` (ANE `D > 2048` FP16 RMSNorm sequential-sum freeze guard) in `fast-gemma4`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

import fast_gemma4.kernels as fg4_kernels
from fast_gemma4.kernels import (
    scatter_kv_i8_slot_precomputed,
    scatter_kv_ragged,
    scatter_kv_ragged_i8_slot,
    scatter_kv_ragged_slot,
    scatter_kv_slot_precomputed,
    scatter_v_only_i8_slot_precomputed,
    scatter_v_only_slot_precomputed,
)
from fast_gemma4.model import FastGemma4Model

PKG_ROOT = Path(__file__).resolve().parents[1]


def _cpu_quantize_kv_pair_i8(
    k_in: mx.array, v_in: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Pure-CPU symmetric per-token INT8 quantizer matching `quantize_kv_pair_i8` without Metal dispatch."""
    k_f = k_in.astype(mx.float32)
    v_f = v_in.astype(mx.float32)
    k_s = mx.maximum(mx.max(mx.abs(k_f), axis=-1) / 127.0, 1e-6).astype(mx.float16)
    v_s = mx.maximum(mx.max(mx.abs(v_f), axis=-1) / 127.0, 1e-6).astype(mx.float16)
    k_q = mx.clip(mx.round(k_f / k_s.astype(mx.float32)[..., None]), -127.0, 127.0).astype(mx.int8)
    v_q = mx.clip(mx.round(v_f / v_s.astype(mx.float32)[..., None]), -127.0, 127.0).astype(mx.int8)
    return k_q, k_s, v_q, v_s


@pytest.fixture(autouse=True)
def _pin_mlx_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _sequential_ring_ref(
    k_init: np.ndarray,
    k_new: np.ndarray,
    off_b: np.ndarray,
    l_sys: int,
    t_cap: int,
    ring: bool,
    slot_idx: np.ndarray | None = None,
) -> np.ndarray:
    out = k_init.copy()
    B, L_q = k_new.shape[0], k_new.shape[1]
    rows = np.arange(B, dtype=np.int32) if slot_idx is None else slot_idx
    for b in range(B):
        r = int(rows[b])
        for t in range(L_q):
            priv = int(off_b[b]) + t - l_sys
            dst = (priv % t_cap) if ring else priv
            out[r, dst] = k_new[b, t]
    return out


# =============================================================================
# BUG-SWA-1: kernels.py (`scatter_kv_ragged`, `*_slot`, `*_precomputed`)
# =============================================================================


class TestSwaRingKernelsGuardsCpu:
    @pytest.mark.parametrize("t_cap,l_q", [(8, 1), (8, 5), (8, 8), (6, 4), (6, 6)])
    @pytest.mark.parametrize("is_4d", [True, False])
    def test_scatter_kv_ragged_lq_le_tcap_bit_exact_parity(self, t_cap: int, l_q: int, is_4d: bool) -> None:
        rng = np.random.default_rng(100 + t_cap * 10 + l_q + int(is_4d))
        B, n_kv, D, l_sys = 3, 2, 4, 2
        shape_doc = (B, t_cap, n_kv, D) if is_4d else (B, t_cap, D)
        shape_new = (B, l_q, n_kv, D) if is_4d else (B, l_q, D)
        k_init = rng.standard_normal(shape_doc).astype(np.float32)
        v_init = rng.standard_normal(shape_doc).astype(np.float32)
        k_new = rng.standard_normal(shape_new).astype(np.float32)
        v_new = rng.standard_normal(shape_new).astype(np.float32)
        off_b = np.array([2, 7, 13], dtype=np.int32)

        k_out, v_out = scatter_kv_ragged(
            mx.array(k_init),
            mx.array(v_init),
            mx.array(k_new),
            mx.array(v_new),
            mx.array(off_b),
            l_sys=l_sys,
            doc_ring_cap=t_cap,
        )
        mx.eval(k_out, v_out)
        k_ref = _sequential_ring_ref(k_init, k_new, off_b, l_sys, t_cap, ring=True)
        v_ref = _sequential_ring_ref(v_init, v_new, off_b, l_sys, t_cap, ring=True)
        assert np.array_equal(np.asarray(k_out), k_ref)
        assert np.array_equal(np.asarray(v_out), v_ref)

    @pytest.mark.parametrize("t_cap,l_q", [(8, 12), (8, 25), (6, 15), (1, 4)])
    @pytest.mark.parametrize("is_4d", [True, False])
    def test_scatter_kv_ragged_lq_gt_tcap_tail_slices_cleanly(self, t_cap: int, l_q: int, is_4d: bool) -> None:
        B, n_kv, D, l_sys = 3, 2, 2, 2
        shape_doc = (B, t_cap, n_kv, D) if is_4d else (B, t_cap, D)
        k_init = np.full(shape_doc, -1.0, dtype=np.float32)
        v_init = np.full(shape_doc, -2.0, dtype=np.float32)
        # Tag every (row, token) uniquely so any overwritten/wrong slot is immediately caught.
        t_ids = np.arange(1, l_q + 1, dtype=np.float32)[None, :] + 100.0 * np.arange(B, dtype=np.float32)[:, None]
        if is_4d:
            k_new = np.broadcast_to(t_ids[:, :, None, None], (B, l_q, n_kv, D)).copy()
        else:
            k_new = np.broadcast_to(t_ids[:, :, None], (B, l_q, D)).copy()
        v_new = -k_new
        off_b = np.array([2, 5, 11], dtype=np.int32)

        k_out, v_out = scatter_kv_ragged(
            mx.array(k_init),
            mx.array(v_init),
            mx.array(k_new),
            mx.array(v_new),
            mx.array(off_b),
            l_sys=l_sys,
            doc_ring_cap=t_cap,
        )
        mx.eval(k_out, v_out)
        k_ref = _sequential_ring_ref(k_init, k_new, off_b, l_sys, t_cap, ring=True)
        v_ref = _sequential_ring_ref(v_init, v_new, off_b, l_sys, t_cap, ring=True)
        assert np.array_equal(np.asarray(k_out), k_ref)
        assert np.array_equal(np.asarray(v_out), v_ref)

    def test_scatter_kv_ragged_linear_lq_gt_tcap_raises_and_zero_len_noop(self) -> None:
        k_doc = mx.zeros((2, 8, 1, 4), dtype=mx.float32)
        v_doc = mx.zeros((2, 8, 1, 4), dtype=mx.float32)
        k_new = mx.ones((2, 10, 1, 4), dtype=mx.float32)
        v_new = mx.ones((2, 10, 1, 4), dtype=mx.float32)
        off_b = mx.array([0, 0], dtype=mx.int32)
        with pytest.raises(ValueError, match="exceeds linear cache capacity"):
            scatter_kv_ragged(k_doc, v_doc, k_new, v_new, off_b, l_sys=0, doc_ring_cap=0)

        k_empty = mx.zeros((2, 0, 1, 4), dtype=mx.float32)
        k_out, v_out = scatter_kv_ragged(k_doc, v_doc, k_empty, k_empty, off_b, l_sys=0, doc_ring_cap=8)
        mx.eval(k_out, v_out)
        assert np.array_equal(np.asarray(k_out), np.zeros((2, 8, 1, 4), dtype=np.float32))

    @pytest.mark.parametrize("t_cap,l_q", [(8, 5), (8, 8), (8, 13), (6, 14), (1, 5)])
    def test_scatter_kv_ragged_slot_zero_duplicate_targets_and_parity(self, t_cap: int, l_q: int) -> None:
        B_slots, B, n_kv, D, l_sys = 4, 2, 1, 4, 3
        k_init = np.full((B_slots, t_cap, n_kv, D), -9.0, dtype=np.float32)
        v_init = np.full((B_slots, t_cap, n_kv, D), -8.0, dtype=np.float32)
        t_ids = np.arange(1, l_q + 1, dtype=np.float32)[None, :] + 100.0 * np.arange(B, dtype=np.float32)[:, None]
        k_new = np.broadcast_to(t_ids[:, :, None, None], (B, l_q, n_kv, D)).copy()
        v_new = k_new * 2.0
        off_b = np.array([3, 10], dtype=np.int32)
        slot_idx = np.array([3, 1], dtype=np.int32)

        seen_pos: list[np.ndarray] = []
        seen_l_eff: list[int] = []
        orig_precomp = fg4_kernels.scatter_kv_slot_precomputed

        def _spy_precomp(kd, vd, kn, vn, si, ps):
            mx.eval(ps)
            seen_l_eff.append(int(kn.shape[1]))
            seen_pos.append(np.asarray(ps, dtype=np.int32).copy())
            return orig_precomp(kd, vd, kn, vn, si, ps)

        k_doc_mx = mx.array(k_init)
        v_doc_mx = mx.array(v_init)
        with patch.object(fg4_kernels, "scatter_kv_slot_precomputed", side_effect=_spy_precomp):
            scatter_kv_ragged_slot(
                k_doc_mx,
                v_doc_mx,
                mx.array(k_new),
                mx.array(v_new),
                mx.array(off_b),
                l_sys=l_sys,
                doc_ring_cap=t_cap,
                slot_idx=mx.array(slot_idx),
            )
        mx.eval(k_doc_mx, v_doc_mx)

        expected_l = min(l_q, t_cap)
        assert seen_l_eff == [expected_l]
        pos_arr = seen_pos[0]
        if expected_l == 1:
            assert pos_arr.shape == (B,)
        else:
            assert pos_arr.shape == (B, expected_l)
            for row_i in range(B):
                row_slots = pos_arr[row_i].tolist()
                assert len(set(row_slots)) == len(row_slots), f"Duplicate ring slots in row {row_i}: {row_slots}"

        k_ref = _sequential_ring_ref(k_init, k_new, off_b, l_sys, t_cap, ring=True, slot_idx=slot_idx)
        v_ref = _sequential_ring_ref(v_init, v_new, off_b, l_sys, t_cap, ring=True, slot_idx=slot_idx)
        assert np.array_equal(np.asarray(k_doc_mx), k_ref)
        assert np.array_equal(np.asarray(v_doc_mx), v_ref)

    @pytest.mark.parametrize("t_cap,l_q", [(8, 5), (8, 13), (1, 4)])
    def test_scatter_kv_ragged_i8_slot_zero_duplicate_targets_and_tail_quant_only(
        self, t_cap: int, l_q: int
    ) -> None:
        B_slots, B, n_kv, D, l_sys = 3, 2, 1, 8, 2
        k_q = mx.zeros((B_slots, t_cap, n_kv, D), dtype=mx.int8)
        k_s = mx.zeros((B_slots, t_cap, n_kv), dtype=mx.float16)
        v_q = mx.zeros((B_slots, t_cap, n_kv, D), dtype=mx.int8)
        v_s = mx.zeros((B_slots, t_cap, n_kv), dtype=mx.float16)

        rng = np.random.default_rng(77 + t_cap * 10 + l_q)
        k_new = rng.standard_normal((B, l_q, n_kv, D)).astype(np.float32) * 3.0
        v_new = rng.standard_normal((B, l_q, n_kv, D)).astype(np.float32) * 2.0
        off_b = np.array([2, 9], dtype=np.int32)
        slot_idx = np.array([2, 0], dtype=np.int32)

        seen_pos: list[np.ndarray] = []
        seen_quant_lens: list[int] = []
        orig_i8_precomp = fg4_kernels.scatter_kv_i8_slot_precomputed

        def _spy_i8(kqd, ksd, vqd, vsd, kn, vn, si, ps):
            mx.eval(ps)
            seen_quant_lens.append(int(kn.shape[1]))
            seen_pos.append(np.asarray(ps, dtype=np.int32).copy())
            return orig_i8_precomp(kqd, ksd, vqd, vsd, kn, vn, si, ps)

        with (
            patch.object(fg4_kernels, "quantize_kv_pair_i8", side_effect=_cpu_quantize_kv_pair_i8),
            patch.object(fg4_kernels, "scatter_kv_i8_slot_precomputed", side_effect=_spy_i8),
        ):
            scatter_kv_ragged_i8_slot(
                k_q,
                k_s,
                v_q,
                v_s,
                mx.array(k_new),
                mx.array(v_new),
                mx.array(off_b),
                l_sys=l_sys,
                doc_ring_cap=t_cap,
                slot_idx=mx.array(slot_idx),
            )
        mx.eval(k_q, k_s, v_q, v_s)

        expected_l = min(l_q, t_cap)
        assert seen_quant_lens == [expected_l]
        pos_arr = seen_pos[0]
        if expected_l > 1:
            for row_i in range(B):
                row_slots = pos_arr[row_i].tolist()
                assert len(set(row_slots)) == len(row_slots)

        # Bit-exact parity against quantizing the trailing expected_l tokens directly.
        tail_k = mx.array(k_new[:, -expected_l:])
        tail_v = mx.array(v_new[:, -expected_l:])
        ref_kq, ref_ks, ref_vq, ref_vs = _cpu_quantize_kv_pair_i8(tail_k, tail_v)
        mx.eval(ref_kq, ref_ks, ref_vq, ref_vs)
        trim = l_q - expected_l
        for b in range(B):
            r = int(slot_idx[b])
            for t_i in range(expected_l):
                dst = (int(off_b[b]) + trim + t_i - l_sys) % t_cap
                assert np.array_equal(np.asarray(k_q[r, dst]), np.asarray(ref_kq[b, t_i]))
                assert np.array_equal(np.asarray(k_s[r, dst]), np.asarray(ref_ks[b, t_i]))
                assert np.array_equal(np.asarray(v_q[r, dst]), np.asarray(ref_vq[b, t_i]))
                assert np.array_equal(np.asarray(v_s[r, dst]), np.asarray(ref_vs[b, t_i]))

    def test_precomputed_slot_scatters_reject_lq_gt_tcap(self) -> None:
        k_doc = mx.zeros((2, 8, 1, 4), dtype=mx.float32)
        v_doc = mx.zeros((2, 8, 1, 4), dtype=mx.float32)
        k_new = mx.ones((2, 12, 1, 4), dtype=mx.float32)
        v_new = mx.ones((2, 12, 1, 4), dtype=mx.float32)
        s_idx = mx.array([0, 1], dtype=mx.int32)
        pos = mx.broadcast_to(mx.arange(12, dtype=mx.int32)[None, :] & 7, (2, 12))
        with pytest.raises(ValueError, match="exceeds cache capacity"):
            scatter_kv_slot_precomputed(k_doc, v_doc, k_new, v_new, s_idx, pos)

        k_q = mx.zeros((2, 8, 1, 4), dtype=mx.int8)
        k_s = mx.zeros((2, 8, 1), dtype=mx.float16)
        v_q = mx.zeros((2, 8, 1, 4), dtype=mx.int8)
        v_s = mx.zeros((2, 8, 1), dtype=mx.float16)
        with pytest.raises(ValueError, match="exceeds cache capacity"):
            scatter_kv_i8_slot_precomputed(k_q, k_s, v_q, v_s, k_new, v_new, s_idx, pos)
        with pytest.raises(ValueError, match="exceeds cache capacity"):
            scatter_v_only_slot_precomputed(v_doc, v_new, s_idx, pos)
        with pytest.raises(ValueError, match="exceeds cache capacity"):
            scatter_v_only_i8_slot_precomputed(v_q, v_s, v_new, s_idx, pos)

        # V-only L_q=1 supports both 1D [B] and 2D [B, 1] pos_slot cleanly
        v_one = mx.full((2, 1, 1, 4), 3.0, dtype=mx.float32)
        scatter_v_only_slot_precomputed(v_doc, v_one, s_idx, mx.array([[5], [2]], dtype=mx.int32))
        mx.eval(v_doc)
        assert float(v_doc[0, 5, 0, 0].item()) == 3.0 and float(v_doc[1, 2, 0, 0].item()) == 3.0

        def _cpu_q_v_only(v_in: mx.array):
            _, _, vq, vs = _cpu_quantize_kv_pair_i8(v_in, v_in)
            return vq, vs

        with patch.object(fg4_kernels, "quantize_v_only_i8", side_effect=_cpu_q_v_only):
            scatter_v_only_i8_slot_precomputed(v_q, v_s, v_one, s_idx, mx.array([[4], [1]], dtype=mx.int32))
        mx.eval(v_q, v_s)
        assert int(v_q[0, 4, 0, 0].item()) == 127 and int(v_q[1, 1, 0, 0].item()) == 127


# =============================================================================
# BUG-SWA-1: model.py (`_precompute_scatter_pos`, ring chunk helpers, `ingest_ane_chunk_kv`)
# =============================================================================


class TestSwaRingModelGuardsCpu:
    def test_precompute_scatter_pos_parity_and_tail_slice_guard(self) -> None:
        off_b = mx.array([2, 7, 13], dtype=mx.int32)
        l_sys, swa_cap = 2, 8

        # L_q = 1 fast path
        swa1, full1 = FastGemma4Model._precompute_scatter_pos(off_b, l_sys, swa_cap, 1)
        mx.eval(swa1, full1)
        assert np.asarray(full1).tolist() == [0, 5, 11]
        assert np.asarray(swa1).tolist() == [0, 5, 3]

        # L_q <= swa_cap exact parity
        swa5, full5 = FastGemma4Model._precompute_scatter_pos(off_b, l_sys, swa_cap, 5)
        mx.eval(swa5, full5)
        assert swa5.shape == (3, 5) and full5.shape == (3, 5)
        assert np.asarray(swa5[1]).tolist() == [5, 6, 7, 0, 1]
        assert np.asarray(full5[1]).tolist() == [5, 6, 7, 8, 9]

        # L_q > swa_cap: swa_slot MUST tail-slice to swa_cap unique slots; full_slot keeps all L_q
        swa12, full12 = FastGemma4Model._precompute_scatter_pos(off_b, l_sys, swa_cap, 12)
        mx.eval(swa12, full12)
        assert full12.shape == (3, 12)
        assert swa12.shape == (3, swa_cap)
        for row_i in range(3):
            row_full = np.asarray(full12[row_i]).tolist()
            row_swa = np.asarray(swa12[row_i]).tolist()
            assert len(set(row_swa)) == swa_cap, f"Duplicate SWA slots in row {row_i}: {row_swa}"
            assert row_swa == [p & (swa_cap - 1) for p in row_full[-swa_cap:]]

        # Invalid swa_cap <= 0 fails closed
        with pytest.raises(ValueError, match="swa_cap > 0"):
            FastGemma4Model._precompute_scatter_pos(off_b, l_sys, 0, 4)

    def test_single_pass_slot_and_ragged_methods_reject_lq_gt_swa_cap(self) -> None:
        m = FastGemma4Model.__new__(FastGemma4Model)
        m.kv_i8 = False
        m.first_kv_shared = 2
        slot_cache = {
            "l_sys": 0,
            "swa_cap": 8,
            "drain_slack": 0,  # disable drain_slack so the swa_cap guard itself is tested
            "k_sys": [],
            "v_sys": [],
            "layers": [],
        }
        nonslot_cache = {
            "l_sys": 0,
            "k_sys": [],
            "v_sys": [],
            "layers": [
                {"cap": 8, "ring": True},
                {"cap": 64, "ring": False},
            ],
        }
        assert FastGemma4Model._cache_swa_cap(slot_cache) == 8
        assert FastGemma4Model._cache_swa_cap(nonslot_cache) == 8
        assert FastGemma4Model._cache_swa_cap({"layers": [{"cap": 64, "ring": False}]}) == 0

        toks = mx.zeros((1, 12), dtype=mx.int32)
        embeds = mx.zeros((1, 12, 8), dtype=mx.float32)
        off_b = mx.array([0], dtype=mx.int32)
        slot_idx = mx.array([0], dtype=mx.int32)

        with pytest.raises(ValueError, match="exceeds SWA ring capacity"):
            m.forward_early14_slot(toks, slot_cache, off_b, slot_idx)
        with pytest.raises(ValueError, match="exceeds SWA ring capacity"):
            m.forward_step_slot(toks, slot_cache, off_b, slot_idx)
        with pytest.raises(ValueError, match="exceeds SWA ring capacity"):
            m.forward_ff_jump_slot(toks, slot_cache, off_b, slot_idx)
        with pytest.raises(ValueError, match="exceeds SWA ring capacity"):
            m.forward_verify_mtp_slot(toks, slot_cache, off_b, slot_idx)
        # Non-slot / ragged scatter-before-SDPA methods MUST also fail closed when L_q > swa_cap!
        with pytest.raises(ValueError, match="exceeds SWA ring capacity"):
            m.forward_verify_mtp_slot(toks, nonslot_cache, off_b)
        with pytest.raises(ValueError, match="exceeds SWA ring capacity"):
            m.forward_step_ragged(toks, nonslot_cache, off_b)
        with pytest.raises(ValueError, match="exceeds SWA ring capacity"):
            m.forward_early14_ragged(toks, nonslot_cache, off_b)
        with pytest.raises(ValueError, match="exceeds SWA ring capacity"):
            m._forward_step_embeds_b1(embeds, toks, nonslot_cache, off_b)

    def test_ring_helpers_reject_nonpositive_cap_and_handle_non_pow2_cap(self) -> None:
        k_buf = mx.arange(1, 11, dtype=mx.float32).reshape(1, 10, 1)
        with pytest.raises(ValueError, match="ring_cap > 0"):
            FastGemma4Model._real_token_pairs([10], 0, 10, ring_cap=0)
        with pytest.raises(ValueError, match="cap > 0"):
            FastGemma4Model._prepare_ring_chunk_scatter(0, 10, 0, [10], None, k_buf, k_buf)
        with pytest.raises(ValueError, match="cap > 0"):
            FastGemma4Model._scatter_ring_chunk(
                {"k": np.zeros((1, 0, 1), dtype=np.float32), "cap": 0},
                np.array([0], dtype=np.int32),
                np.arange(4, dtype=np.int32),
                {"k": np.ones((1, 4, 1), dtype=np.float32)},
                None,
            )

        # Non-power-of-2 cap=6 in _prepare_ring_chunk_scatter: exact modulo slots, zero duplicates!
        slots6, k_sc6, _, real6 = FastGemma4Model._prepare_ring_chunk_scatter(0, 10, 6, [10], None, k_buf, k_buf)
        mx.eval(slots6, k_sc6)
        assert real6 is None
        assert np.asarray(slots6).tolist() == [4, 5, 0, 1, 2, 3]
        assert np.asarray(k_sc6)[0, :, 0].tolist() == [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

        # Non-power-of-2 cap=6 in ingest_ane_chunk_kv + cap<=0 rejection
        m = FastGemma4Model.__new__(FastGemma4Model)
        m.act_dtype = mx.float32
        m.swa_layers = [0]
        m.full_layers = []
        cache_np2 = {
            "kv_i8": False,
            "layers": [{"k": mx.full((1, 6, 1, 2), -1.0, dtype=mx.float32), "v": mx.full((1, 6, 1, 2), -1.0, dtype=mx.float32), "cap": 6, "ring": True}],
        }
        tags = np.arange(1, 11, dtype=np.float16)
        k_in = np.broadcast_to(tags[None, None, None, :, None], (1, 1, 1, 10, 2)).copy()
        m.ingest_ane_chunk_kv(cache_np2, [0], 2, k_in, k_in, k_in, k_in, valid_len=10, eval_cache=True)
        got6 = np.asarray(cache_np2["layers"][0]["k"][0, :, 0, 0])
        # Positions 6..11 (tokens 5..10) mod 6 -> slots 0,1,2,3,4,5
        assert got6.tolist() == [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

        cache_zero = {"kv_i8": False, "layers": [{"k": mx.zeros((1, 1, 1, 2)), "v": mx.zeros((1, 1, 1, 2)), "cap": 0, "ring": True}]}
        with pytest.raises(ValueError, match="cap > 0"):
            m.ingest_ane_chunk_kv(cache_zero, [0], 0, k_in, k_in, k_in, k_in, valid_len=2, eval_cache=False)

    def test_prepare_and_scatter_ring_chunk_dense_and_ragged_lq_gt_cap(self) -> None:
        cap, dim = 8, 2
        s0, s1 = 0, 12  # lc = 12 > cap = 8

        # 1. Dense oversized chunk (all docs fill [0, 12)): tail-slices cleanly to trailing 8 slots
        k_dense = mx.arange(1, 25, dtype=mx.float32).reshape(2, 12, 1) * mx.ones((1, 1, dim), dtype=mx.float32)
        v_dense = -k_dense
        slots_d, k_sc, v_sc, real_d = FastGemma4Model._prepare_ring_chunk_scatter(
            s0, s1, cap, [12, 12], None, k_dense, v_dense
        )
        mx.eval(slots_d, k_sc, v_sc)
        assert slots_d.shape == (cap,)
        assert len(set(np.asarray(slots_d).tolist())) == cap
        assert k_sc.shape == (2, cap, dim)
        assert real_d is None

        c_dense = {"k": mx.zeros((2, cap, dim), dtype=mx.float32), "v": mx.zeros((2, cap, dim), dtype=mx.float32), "cap": cap}
        b_idx = mx.array([0, 1], dtype=mx.int32)
        FastGemma4Model._scatter_ring_chunk(c_dense, b_idx, slots_d, {"k": k_sc, "v": v_sc}, real_d, _deduped=True)
        mx.eval(c_dense["k"], c_dense["v"])
        for row_i in range(2):
            for pos in range(4, 12):
                expected = float(row_i * 12 + pos + 1)
                assert float(c_dense["k"][row_i, pos & (cap - 1), 0].item()) == expected

        # 2. Ragged oversized chunk (short doc < cap AND long doc > cap AND finished doc):
        #    short doc MUST keep all 5 tokens [0..4], long doc MUST tail-slice to [4..11] with ZERO duplicate slots!
        tok_lens = [5, 12, 0, 9]
        B = len(tok_lens)
        t_vals = np.zeros((B, 12, dim), dtype=np.float32)
        for r, n in enumerate(tok_lens):
            for col in range(n):
                t_vals[r, col, :] = 100.0 * (r + 1) + col
        k_rag = mx.array(t_vals)
        v_rag = -k_rag
        raw_real_np = FastGemma4Model._real_token_pairs(tok_lens, s0, s1)
        assert raw_real_np is not None
        raw_real_mx = (mx.array(raw_real_np[0]), mx.array(raw_real_np[1]))

        slots_r, k_sc_r, v_sc_r, real_r = FastGemma4Model._prepare_ring_chunk_scatter(
            s0, s1, cap, tok_lens, raw_real_mx, k_rag, v_rag
        )
        assert real_r is not None
        mx.eval(slots_r, real_r[0], real_r[1])
        r_rows = np.asarray(real_r[0]).tolist()
        r_cols = np.asarray(real_r[1]).tolist()
        r_slots = np.asarray(slots_r)[r_cols].tolist()
        pairs = list(zip(r_rows, r_slots))
        assert len(pairs) == len(set(pairs)), f"Duplicate (row, slot) pairs emitted: {pairs}"

        c_rag = {"k": mx.full((B, cap, dim), -1.0, dtype=mx.float32), "v": mx.full((B, cap, dim), -1.0, dtype=mx.float32), "cap": cap}
        b_idx4 = mx.arange(B, dtype=mx.int32)
        FastGemma4Model._scatter_ring_chunk(c_rag, b_idx4, slots_r, {"k": k_sc_r, "v": v_sc_r}, real_r, _deduped=True)
        mx.eval(c_rag["k"])
        k_out = np.asarray(c_rag["k"])
        # Doc 0 (len=5): all 5 tokens [0..4] preserved; slots 5..7 untouched (-1)
        for pos in range(5):
            assert k_out[0, pos, 0] == 100.0 + pos
        assert np.all(k_out[0, 5:, 0] == -1.0)
        # Doc 1 (len=12): exact trailing 8 tokens [4..11]
        for pos in range(4, 12):
            assert k_out[1, pos & (cap - 1), 0] == 200.0 + pos
        # Doc 2 (len=0): completely untouched
        assert np.all(k_out[2, :, 0] == -1.0)
        # Doc 3 (len=9): exact trailing 8 tokens [1..8]
        for pos in range(1, 9):
            assert k_out[3, pos & (cap - 1), 0] == 400.0 + pos

        # 3. Direct `_scatter_ring_chunk` call with un-deduped `real` (NumPy & MLX) also stays duplicate-free!
        c_direct = {"k": np.full((B, cap, dim), -1.0, dtype=np.float32)}
        slots_np = np.arange(s0, s1, dtype=np.int32) & (cap - 1)
        FastGemma4Model._scatter_ring_chunk(
            c_direct, np.arange(B, dtype=np.int32), slots_np, {"k": t_vals}, raw_real_np
        )
        assert np.array_equal(c_direct["k"], k_out)

        # Direct `_scatter_ring_chunk` with `real=None` and `len(slots) > cap`
        c_direct_dense = {"k": np.full((2, cap, dim), -1.0, dtype=np.float32)}
        FastGemma4Model._scatter_ring_chunk(
            c_direct_dense, np.arange(2, dtype=np.int32), slots_np, {"k": np.asarray(k_dense)}, None
        )
        assert np.array_equal(c_direct_dense["k"], np.asarray(c_dense["k"]))

    @pytest.mark.parametrize("use_kv_i8", [False, True])
    def test_ingest_ane_chunk_kv_tail_slices_swa_when_valid_len_gt_cap(self, use_kv_i8: bool) -> None:
        m = FastGemma4Model.__new__(FastGemma4Model)
        m.act_dtype = mx.float32
        m.swa_layers = [0]
        m.full_layers = [1]

        cap_swa, cap_full, priv_off, valid_len = 8, 32, 6, 14  # valid_len=14 > cap_swa=8!
        if use_kv_i8:
            cache: dict[str, Any] = {
                "kv_i8": True,
                "layers": [
                    {
                        "k": mx.zeros((2, cap_swa, 1, 4), dtype=mx.int8),
                        "k_s": mx.zeros((2, cap_swa, 1), dtype=mx.float16),
                        "v": mx.zeros((2, cap_swa, 1, 4), dtype=mx.int8),
                        "v_s": mx.zeros((2, cap_swa, 1), dtype=mx.float16),
                        "cap": cap_swa,
                        "ring": True,
                    },
                    {
                        "k": mx.zeros((2, cap_full, 1, 4), dtype=mx.int8),
                        "k_s": mx.zeros((2, cap_full, 1), dtype=mx.float16),
                        "v": mx.zeros((2, cap_full, 1, 4), dtype=mx.int8),
                        "v_s": mx.zeros((2, cap_full, 1), dtype=mx.float16),
                        "cap": cap_full,
                        "ring": False,
                    },
                ],
            }
        else:
            cache = {
                "kv_i8": False,
                "layers": [
                    {
                        "k": mx.full((2, cap_swa, 1, 4), -1.0, dtype=mx.float32),
                        "v": mx.full((2, cap_swa, 1, 4), -1.0, dtype=mx.float32),
                        "cap": cap_swa,
                        "ring": True,
                    },
                    {
                        "k": mx.full((2, cap_full, 1, 4), -1.0, dtype=mx.float32),
                        "v": mx.full((2, cap_full, 1, 4), -1.0, dtype=mx.float32),
                        "cap": cap_full,
                        "ring": False,
                    },
                ],
            }

        tok_tags = np.arange(1, valid_len + 1, dtype=np.float16)
        # 5D ANE layout: [B=1, n_layers=1, n_kv=1, valid_len=14, D=4]
        k_swa_in = np.broadcast_to(tok_tags[None, None, None, :, None], (1, 1, 1, valid_len, 4)).copy()
        v_swa_in = (k_swa_in * np.float16(2.0)).astype(np.float16)
        k_full_in = (k_swa_in + np.float16(100.0)).astype(np.float16)
        v_full_in = (k_swa_in + np.float16(200.0)).astype(np.float16)

        quant_lens: list[int] = []
        import fast_gemma4.model as fg4_model

        def _spy_q(k_in, v_in):
            quant_lens.append(int(k_in.shape[1]))
            return _cpu_quantize_kv_pair_i8(k_in, v_in)

        with patch.object(fg4_model, "quantize_kv_pair_i8", side_effect=_spy_q):
            m.ingest_ane_chunk_kv(
                cache, [1], priv_off, k_swa_in, v_swa_in, k_full_in, v_full_in, valid_len=valid_len, eval_cache=True
            )

        if use_kv_i8:
            # SWA layer MUST quantize ONLY the trailing 8 tokens (not 14!), while Full layer quantizes all 14!
            assert quant_lens == [cap_swa, valid_len]
            k_swa_deq = np.asarray(cache["layers"][0]["k"][1], dtype=np.float32) * np.asarray(
                cache["layers"][0]["k_s"][1, :, :, None], dtype=np.float32
            )
            k_full_deq = np.asarray(cache["layers"][1]["k"][1], dtype=np.float32) * np.asarray(
                cache["layers"][1]["k_s"][1, :, :, None], dtype=np.float32
            )
            for idx_t in range(valid_len - cap_swa, valid_len):
                slot = (priv_off + idx_t) & (cap_swa - 1)
                assert np.allclose(k_swa_deq[slot, 0], float(idx_t + 1), atol=0.15)
            for idx_t in range(valid_len):
                assert np.allclose(k_full_deq[priv_off + idx_t, 0], float(idx_t + 101), atol=1.0)
        else:
            k_swa_out = np.asarray(cache["layers"][0]["k"][1])
            k_full_out = np.asarray(cache["layers"][1]["k"][1])
            # Trailing 8 tokens (indices 6..13 -> logical positions 12..19 -> slots 4,5,6,7,0,1,2,3)
            for idx_t in range(valid_len - cap_swa, valid_len):
                slot = (priv_off + idx_t) & (cap_swa - 1)
                assert float(k_swa_out[slot, 0, 0]) == float(idx_t + 1)
            # Full linear cache keeps all 14 tokens at positions 6..19
            for idx_t in range(valid_len):
                assert float(k_full_out[priv_off + idx_t, 0, 0]) == float(idx_t + 101)
            # Doc 0 untouched
            assert np.all(np.asarray(cache["layers"][0]["k"][0]) == -1.0)
