"""Live Apple Silicon Metal 4 Placement Sparse (`MTLSparsePageSize16`) hardware tests for `RollingKVCache` & `RollingHybridCache`.

Covers `fs-h681` invariants under both `MTL_DEBUG_LAYER=0` and `MTL_DEBUG_LAYER=1`:
  - `0.0 ULP` bit-exact SDPA & Flash-Decode parity vs contiguous across `B in {1, 2, 4, 8, 16}` up to `L = 16384`,
  - Zero-copy cross-slot & `PrefixTree` (`SparsePrefixPagesChunk`) aliasing with mandatory `MTLSharedEvent` fences,
  - True GPU Copy-on-Write on aliased pages (exact-length `st = len - 1` & mid-page `st = 13` writes),
  - Lazy growable/shrinkable `MTLHeap` slabs (`0 B` at init, shrinks back to `0` on `trim_empty_slabs`),
  - Zero-leak `close()` (`live_sparse_array_count() == 0`),
  - Continuous `mx.async_eval` pipelined decode (`B=8`, 32 steps, zero `.item()` sync) + immediate physical page reuse,
  - Cross-pool `SparsePrefixPagesChunk` rejection & `extract_b1_cache` alias fence parity,
  - Zero-env-var cached `.so` discovery (`FAST_SILICON_NANOBIND_DIR` unset),
  - End-to-end `RollingHybridCache` & `run_qwen3_decode_rolling` parity on a tiny `FastQwen3Model`.
"""

from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3.rolling import (
    RollingHybridCache,
    RollingKVCache,
    forward_hidden_rolling,
    run_qwen3_decode_rolling,
)
from fast_shared.prefix_tree import PrefixTree
from fast_shared.sparse_kv import (
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvPagePool,
    SparsePrefixPagesChunk,
    live_sparse_array_count,
    probe_sparse_kv_capabilities,
)

pytestmark = pytest.mark.gpu_ane


def _require_sparse_kv() -> None:
    caps = probe_sparse_kv_capabilities()
    if not caps.available:
        pytest.skip(f"Metal 4 placement sparse unavailable: {caps.reason}")


@pytest.mark.parametrize(
    "b_slots,cap,lengths",
    [
        (1, 2048, [1024]),
        (2, 2048, [256, 1536]),
        (4, 4096, [256, 1024, 2048, 3500]),
        (8, 8192, [128, 512, 1024, 1536, 2048, 3072, 4096, 6144]),
        (16, 16384, [128 + 128 * i for i in range(15)] + [16384]),
    ],
)
def test_sparse_rolling_kv_zero_ulp_parity_b1_to_b16(
    b_slots: int, cap: int, lengths: list[int]
) -> None:
    _require_sparse_kv()
    n_q, n_kv, hd = 16, 4, 256
    scale = 1.0 / math.sqrt(hd)
    toks_per_page = SPARSE_PAGE_SIZE_BYTES // (n_kv * hd * 2)
    need_pages = sum((ln + 16 + toks_per_page - 1) // toks_per_page for ln in lengths) * 2 + 64

    with SparseKvPagePool(max_phys_pages=need_pages) as pool:
        rk_ref = RollingKVCache(b_slots, cap, n_kv, hd)
        rk_sp = RollingKVCache(b_slots, cap, n_kv, hd, sparse_pool=pool)
        assert rk_sp.is_placement_sparse is True

        mx.random.seed(42 + b_slots)
        for s, ln in enumerate(lengths):
            pf_len = ln - 4 if ln > 8 else ln
            k_pf = mx.random.normal((1, n_kv, pf_len, hd)).astype(mx.bfloat16)
            v_pf = mx.random.normal((1, n_kv, pf_len, hd)).astype(mx.bfloat16)
            rk_ref.scatter_prefill(s, k_pf, v_pf, start_pos=0)
            rk_sp.scatter_prefill(s, k_pf, v_pf, start_pos=0)

        active = list(range(b_slots))
        pos_4 = [ln - 4 if ln > 8 else ln - 1 for ln in lengths]
        if all(ln > 8 for ln in lengths):
            k_d4 = mx.random.normal((b_slots, n_kv, 4, hd)).astype(mx.bfloat16)
            v_d4 = mx.random.normal((b_slots, n_kv, 4, hd)).astype(mx.bfloat16)
            rk_ref.scatter_decode_step(active, pos_4, k_d4, v_d4)
            rk_sp.scatter_decode_step(active, pos_4, k_d4, v_d4)

        # 1. Rolling Flash-Decode attention parity (`s_q=1`, variable `valid_lens`)
        q_dec = mx.random.normal((b_slots, n_q, 1, hd)).astype(mx.bfloat16)
        out_ref = rk_ref.attend_rolling_decode(q_dec, active, lengths, scale=scale, max_valid=max(lengths))
        out_sp = rk_sp.attend_rolling_decode(q_dec, active, lengths, scale=scale, max_valid=max(lengths))
        diff_dec = mx.max(mx.abs(out_ref.astype(mx.float32) - out_sp.astype(mx.float32)))  # guard: allow-fp32
        mx.eval(diff_dec)  # guard: allow-eval
        assert float(diff_dec.item()) == 0.0

        # 2. Single-slot stock MLX SDPA parity (`s_q=32` chunk query on last slot)
        sid_last = b_slots - 1
        q_pf = mx.random.normal((1, n_q, 32, hd)).astype(mx.bfloat16)
        o_s_ref = rk_ref.attend_slot_single(sid_last, q_pf, cur_len=lengths[sid_last], scale=scale)
        o_s_sp = rk_sp.attend_slot_single(sid_last, q_pf, cur_len=lengths[sid_last], scale=scale)
        diff_s = mx.max(mx.abs(o_s_ref.astype(mx.float32) - o_s_sp.astype(mx.float32)))  # guard: allow-fp32
        mx.eval(diff_s)  # guard: allow-eval
        assert float(diff_s.item()) == 0.0

        # 3. extract_b1_cache parity (safe GPU slice copy; never CPU contents pointer!)
        b1_ref = rk_ref.extract_b1_cache(0, lengths[0])
        b1_sp = rk_sp.extract_b1_cache(0, lengths[0])
        assert b1_ref.keys is not None and b1_sp.keys is not None
        diff_ex = mx.max(
            mx.abs(
                b1_ref.keys[:, :, : lengths[0], :].astype(mx.float32)  # guard: allow-fp32
                - b1_sp.keys[:, :, : lengths[0], :].astype(mx.float32)  # guard: allow-fp32
            )
        )
        mx.eval(diff_ex)  # guard: allow-eval
        assert float(diff_ex.item()) == 0.0

        rk_sp.close()
        assert pool.allocated_phys_pages == 0


def test_sparse_rolling_kv_prefix_aliasing_true_cow_and_prefix_tree_lifecycle() -> None:
    """Verify zero-copy aliasing, true GPU CoW at exact-length & mid-page hits, and `extract_b1_cache` alias fence."""
    _require_sparse_kv()
    b_slots, cap, n_q, n_kv, hd = 8, 2048, 16, 4, 256
    scale = 1.0 / math.sqrt(hd)
    pfx_len = 1024  # 4 x 256-token chunks = 128 pages/buf
    suf_len = 64

    with SparseKvPagePool(max_phys_pages=1024) as pool:
        rk_ref = RollingKVCache(b_slots, cap, n_kv, hd)
        rk_sp = RollingKVCache(b_slots, cap, n_kv, hd, sparse_pool=pool)

        mx.random.seed(123)
        k_pfx = mx.random.normal((1, n_kv, pfx_len, hd)).astype(mx.bfloat16)
        v_pfx = mx.random.normal((1, n_kv, pfx_len, hd)).astype(mx.bfloat16)
        rk_ref.scatter_prefill(0, k_pfx, v_pfx, start_pos=0)
        rk_sp.scatter_prefill(0, k_pfx, v_pfx, start_pos=0)
        mx.eval(rk_sp.k_buf, rk_sp.v_buf)  # guard: allow-eval

        # Export 4 x 256-token SparsePrefixPagesChunks into PrefixTree.
        tree = PrefixTree(chunk_tokens=256, byte_budget=16 * 1024 * 1024)
        pfx_tokens = [1000 + i for i in range(pfx_len)]
        parent: str | None = None
        for d in range(4):
            s0, s1 = d * 256, (d + 1) * 256
            kp, vp = rk_sp.export_prefix_pages(0, s0, s1)
            ch = SparsePrefixPagesChunk(pool, n_tokens=256, layer_pages={0: (kp, vp)})
            parent = tree.insert(parent=parent, tokens=pfx_tokens[s0:s1], depth=d + 1, chunk=ch)
            assert parent is not None

        # Reset slot 0; physical prefix pages remain pinned solely by PrefixTree!
        rk_sp.reset_slots([0])
        assert pool.allocated_phys_pages == 256

        # Restore prefix zero-copy onto slots 1..7 from PrefixTree.
        match = tree.match(pfx_tokens, needs_snapshot=False)
        assert match.reused_tokens == pfx_len
        for sid in range(1, b_slots):
            rk_ref.scatter_prefill(sid, k_pfx, v_pfx, start_pos=0)
            cur = 0
            for ch in match.chunks:
                kp, vp = ch.layer_pages[0]
                rk_sp.attach_aliased_prefix_pages(sid, cur, kp, vp, deferred_fence=True)
                cur += ch.n_tokens
        pool.commit_map_fence()

        # Verify `extract_b1_cache` right after deferred alias triggers alias fence and is 0.0 ULP bit-exact (`[MEDIUM] #9`).
        b1_aliased = rk_sp.extract_b1_cache(3, pfx_len)
        assert b1_aliased.keys is not None and b1_aliased.values is not None
        diff_b1 = mx.max(
            mx.abs(b1_aliased.keys[:, :, :pfx_len, :].astype(mx.float32) - k_pfx.astype(mx.float32))  # guard: allow-fp32
        )
        mx.eval(diff_b1)  # guard: allow-eval
        assert float(diff_b1.item()) == 0.0

        # True GPU Copy-on-Write (`[MAJOR] #4`):
        # Slot 1: exact-length prefix hit writes token `pfx_len - 1` (1023) inside shared last page!
        k_tail = mx.random.normal((1, n_kv, 1, hd)).astype(mx.bfloat16)
        v_tail = mx.random.normal((1, n_kv, 1, hd)).astype(mx.bfloat16)
        rk_ref.scatter_prefill(1, k_tail, v_tail, start_pos=pfx_len - 1)
        rk_sp.scatter_prefill(1, k_tail, v_tail, start_pos=pfx_len - 1)

        # Slot 2: non-page-aligned mid-page prefix hit writes 5 tokens starting at `start_pos = 13`!
        k_mid = mx.random.normal((1, n_kv, 5, hd)).astype(mx.bfloat16)
        v_mid = mx.random.normal((1, n_kv, 5, hd)).astype(mx.bfloat16)
        rk_ref.scatter_prefill(2, k_mid, v_mid, start_pos=13)
        rk_sp.scatter_prefill(2, k_mid, v_mid, start_pos=13)

        assert pool.cow_copies_total == 6  # 1 K/V pair on slot 1 + 2 K/V pairs on slot 2

        # Write divergent suffixes at [pfx_len .. pfx_len + suf_len) across slots 1..7.
        for sid in range(1, b_slots):
            k_suf = mx.random.normal((1, n_kv, suf_len, hd)).astype(mx.bfloat16)
            v_suf = mx.random.normal((1, n_kv, suf_len, hd)).astype(mx.bfloat16)
            rk_ref.scatter_prefill(sid, k_suf, v_suf, start_pos=pfx_len)
            rk_sp.scatter_prefill(sid, k_suf, v_suf, start_pos=pfx_len)

        active = list(range(1, b_slots))
        vlens = [pfx_len + suf_len] * len(active)
        q = mx.random.normal((len(active), n_q, 1, hd)).astype(mx.bfloat16)
        o_ref = rk_ref.attend_rolling_decode(q, active, vlens, scale=scale, max_valid=pfx_len + suf_len)
        o_sp = rk_sp.attend_rolling_decode(q, active, vlens, scale=scale, max_valid=pfx_len + suf_len)
        diff = mx.max(mx.abs(o_ref.astype(mx.float32) - o_sp.astype(mx.float32)))  # guard: allow-fp32
        mx.eval(diff)  # guard: allow-eval
        assert float(diff.item()) == 0.0

        # Physical KV bytes deduplicated across 7 aliased slots << virtual reserved bytes!
        assert rk_sp.local_kv_nbytes() < rk_sp.virtual_kv_nbytes() * 0.25

        # Clear PrefixTree & reset slots -> 100% physical page reclamation.
        tree.clear()
        rk_sp.reset_slots(active)
        assert pool.allocated_phys_pages == 0
        assert pool.free_phys_pages == 1024
        rk_sp.close()


def test_sparse_slab_growth_shrinkage_and_zero_leak_close_hw() -> None:
    """Verify lazy `MTLHeap` slab growth (`0 B` at init), shrinkage to `0` slabs, and `live_sparse_array_count() == 0`."""
    _require_sparse_kv()
    gc.collect()
    base_live = live_sparse_array_count()

    # 4 MiB slabs (256 pages/slab), 64 MiB ceiling -> 0 B physical heap at init!
    pool = SparseKvPagePool(budget_bytes=64 * 1024 * 1024, slab_pages=256, keep_warm_slabs=0)
    try:
        assert pool.allocated_slab_count == 0
        assert pool.allocated_heap_bytes == 0

        rk = RollingKVCache(4, 2048, 4, 256, sparse_pool=pool)
        assert live_sparse_array_count() >= base_live + 2
        assert pool.allocated_slab_count == 0

        # Fill 2 slots x 1536 tokens = 384 K pages + 384 V pages = 768 pages = exact 3 slabs (0 B waste)!
        k = mx.random.normal((2, 4, 1536, 256)).astype(mx.bfloat16)
        v = mx.random.normal((2, 4, 1536, 256)).astype(mx.bfloat16)
        rk.scatter_prefill_batch([0, 1], k, v, start_pos=0)
        mx.eval(rk.k_buf, rk.v_buf)  # guard: allow-eval
        assert pool.allocated_phys_pages == 768
        assert pool.allocated_slab_count == 3
        assert pool.allocated_heap_bytes == 3 * 256 * SPARSE_PAGE_SIZE_BYTES

        # Reset & trim -> drops back to 0 slabs / 0 B physical heap!
        rk.reset_slots([0, 1])
        pool.trim_empty_slabs(sync=True)
        assert pool.allocated_phys_pages == 0
        assert pool.allocated_slab_count == 0
        assert pool.allocated_heap_bytes == 0

        # Close releases wrapped MLX array references immediately (`[MAJOR] #6`).
        rk.close()
        assert rk.k_buf is None and rk.v_buf is None
    finally:
        pool.close()
    gc.collect()
    assert live_sparse_array_count() == base_live


def test_sparse_async_eval_pipelined_decode_and_reuse_stress_hw() -> None:
    """Continuous `mx.async_eval` pipelined decode (`B=8`, 32 steps, zero `.item()` sync) + immediate reuse (`[MEDIUM] #11`)."""
    _require_sparse_kv()
    b_slots, cap, n_q, n_kv, hd = 8, 1024, 16, 4, 256
    scale = 1.0 / math.sqrt(hd)
    # Tight pool: EXACTLY enough pages for 8 slots x 64 tokens = 128 physical pages!
    # Every reuse cycle MUST recycle the exact same physical pages without stale bleed or MTL_DEBUG_LAYER faults!
    with SparseKvPagePool(max_phys_pages=128, slab_pages=64) as pool:
        rk_ref = RollingKVCache(b_slots, cap, n_kv, hd)
        rk_sp = RollingKVCache(b_slots, cap, n_kv, hd, sparse_pool=pool)
        slots = list(range(b_slots))

        for cyc in range(6):
            mx.random.seed(700 + cyc)
            k_pf = mx.random.normal((b_slots, n_kv, 32, hd)).astype(mx.bfloat16)
            v_pf = mx.random.normal((b_slots, n_kv, 32, hd)).astype(mx.bfloat16)
            rk_ref.scatter_prefill_batch(slots, k_pf, v_pf, start_pos=0)
            rk_sp.scatter_prefill_batch(slots, k_pf, v_pf, start_pos=0)
            mx.async_eval(rk_ref.k_buf, rk_ref.v_buf, rk_sp.k_buf, rk_sp.v_buf)  # guard: allow-eval

            outs_ref: list[mx.array] = []
            outs_sp: list[mx.array] = []
            # 32 pipelined decode steps with ZERO CPU `.item()` sync inside the loop!
            for step in range(32):
                pos = [32 + step] * b_slots
                vlens = [33 + step] * b_slots
                k_d = mx.random.normal((b_slots, n_kv, 1, hd)).astype(mx.bfloat16)
                v_d = mx.random.normal((b_slots, n_kv, 1, hd)).astype(mx.bfloat16)
                q_d = mx.random.normal((b_slots, n_q, 1, hd)).astype(mx.bfloat16)
                rk_ref.scatter_decode_step(slots, pos, k_d, v_d)
                rk_sp.scatter_decode_step(slots, pos, k_d, v_d)
                o_r = rk_ref.attend_rolling_decode(q_d, slots, vlens, scale=scale, max_valid=33 + step)
                o_s = rk_sp.attend_rolling_decode(q_d, slots, vlens, scale=scale, max_valid=33 + step)
                mx.async_eval(o_r, o_s, rk_sp.k_buf, rk_sp.v_buf)  # guard: allow-eval
                outs_ref.append(o_r)
                outs_sp.append(o_s)

            # Immediately unmap & free ALL physical pages while GPU pipeline is still running!
            rk_sp.reset_slots(slots)
            assert pool.allocated_phys_pages == 0

            # Verify final step parity (and implicitly drain the finished cycle's async outputs).
            diff = mx.max(
                mx.abs(outs_ref[-1].astype(mx.float32) - outs_sp[-1].astype(mx.float32))  # guard: allow-fp32
            )
            mx.eval(diff)  # guard: allow-eval
            assert float(diff.item()) == 0.0, f"pipelined reuse cycle {cyc} mismatch"

        rk_sp.close()


def test_sparse_cached_so_loads_without_nanobind_env_var_hw() -> None:
    """Verify compiled `.so` loads out-of-the-box with `FAST_SILICON_NANOBIND_DIR` unset (`[MAJOR] #2`)."""
    _require_sparse_kv()
    env = dict(os.environ)
    env.pop("FAST_SILICON_NANOBIND_DIR", None)
    env.pop("NANOBIND_INCLUDE_DIR", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from fast_shared.sparse_kv import probe_sparse_kv_capabilities; "
                "c = probe_sparse_kv_capabilities(); "
                "assert c.available, c.reason; "
                "print('OK', c.platform, c.page_size_bytes)"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert proc.stdout.strip().startswith("OK ")


def _make_tiny_qwen3_weights(cfg: Any, *, seed: int = 77) -> dict[str, mx.array]:
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.04).astype(mx.bfloat16)

    def r_n(dim: int) -> mx.array:
        return (mx.ones((dim,), dtype=mx.bfloat16) + (mx.random.normal((dim,)) * 0.02).astype(mx.bfloat16))

    w: dict[str, mx.array] = {
        "model.embed_tokens.weight": r_w(v, h),
        "model.norm.weight": r_n(h),
    }
    for i in range(cfg.num_hidden_layers):
        px = f"model.layers.{i}"
        w[f"{px}.input_layernorm.weight"] = r_n(h)
        w[f"{px}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{px}.linear_attn"
            w[f"{gpx}.in_proj_qkv.weight"] = r_w(conv_dim, h)
            w[f"{gpx}.in_proj_z.weight"] = r_w(v_dim, h)
            w[f"{gpx}.in_proj_b.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.in_proj_a.weight"] = r_w(cfg.linear_num_value_heads, h)
            w[f"{gpx}.out_proj.weight"] = r_w(h, v_dim)
            w[f"{gpx}.conv1d.weight"] = (
                mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.05
            ).astype(mx.bfloat16)
            w[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            w[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            w[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{px}.self_attn"
            w[f"{apx}.q_proj.weight"] = r_w(2 * q_dim, h)
            w[f"{apx}.k_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.v_proj.weight"] = r_w(kv_dim, h)
            w[f"{apx}.o_proj.weight"] = r_w(h, q_dim)
            w[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            w[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)
        mpx = f"{px}.mlp"
        w[f"{mpx}.gate_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.up_proj.weight"] = r_w(inter, h)
        w[f"{mpx}.down_proj.weight"] = r_w(h, inter)
    mx.eval(*w.values())  # guard: allow-eval
    return w


def test_sparse_rolling_hybrid_cache_end_to_end_cow_cross_pool_and_cleanup() -> None:
    _require_sparse_kv()
    from fast_qwen3.model import FastQwen3Model, Qwen3Config

    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
    )
    weights = _make_tiny_qwen3_weights(cfg, seed=77)
    model = FastQwen3Model(cfg, weights)

    gc.collect()
    base_live = live_sparse_array_count()

    b_slots, cap = 4, 1024
    prompts = [
        [10 + (i % 200) for i in range(64)],
        [20 + (i % 200) for i in range(48)],
        [30 + (i % 200) for i in range(80)],
        [40 + (i % 200) for i in range(32)],
    ]
    c_ref = RollingHybridCache(model, b_slots=b_slots, cap=cap, gdn_state_mode="bf16", use_placement_sparse=False)
    c_sp = RollingHybridCache(model, b_slots=b_slots, cap=cap, gdn_state_mode="bf16", use_placement_sparse=True)
    c_other = RollingHybridCache(model, b_slots=2, cap=cap, gdn_state_mode="bf16", use_placement_sparse=True)
    try:
        assert c_sp.is_placement_sparse is True
        h_ref = c_ref.prefill_slots([0, 1, 2, 3], prompts, prefill_chunk_size=32)
        h_sp = c_sp.prefill_slots([0, 1, 2, 3], prompts, prefill_chunk_size=32)
        diff_pf = mx.max(mx.abs(h_ref.astype(mx.float32) - h_sp.astype(mx.float32)))  # guard: allow-fp32
        mx.eval(diff_pf)  # guard: allow-eval
        assert float(diff_pf.item()) == 0.0

        # Step 40 decode tokens (crosses multiple 16 KiB pages!)
        for step in range(40):
            toks = mx.array([[50 + step], [60 + step], [70 + step], [80 + step]], dtype=mx.int32)
            pos = list(c_ref.slot_pos)
            vlens = [p + 1 for p in pos]
            for s in range(b_slots):
                c_ref.slot_pos[s] += 1
                c_ref.slot_valid_len[s] += 1
                c_sp.slot_pos[s] += 1
                c_sp.slot_valid_len[s] += 1
            o_ref = forward_hidden_rolling(model, c_ref, toks, [0, 1, 2, 3], pos, vlens, max_valid=max(vlens))
            o_sp = forward_hidden_rolling(model, c_sp, toks, [0, 1, 2, 3], pos, vlens, max_valid=max(vlens))
            mx.eval(o_ref, o_sp, *c_ref.state_arrays(), *c_sp.state_arrays())  # guard: allow-eval
            diff_d = mx.max(mx.abs(o_ref.astype(mx.float32) - o_sp.astype(mx.float32)))  # guard: allow-fp32
            mx.eval(diff_d)  # guard: allow-eval
            assert float(diff_d.item()) == 0.0, f"step {step} diff={float(diff_d.item())}"

        # Export 64-token prefix chunk from slot 0 (n_kv=2, hd=64 -> 64 toks/page).
        ch = c_sp.export_sparse_prefix_chunk(0, 0, 64)

        # Cross-pool aliasing MUST fail closed (`[MAJOR] #5`).
        with pytest.raises(RuntimeError, match="cross-pool"):
            c_other.alias_sparse_prefix_chunks(0, [ch])

        # Valid same-pool alias updates slot_pos/slot_valid_len AND supports exact-length CoW overwrite!
        c_sp.reset_slots([3])
        assert c_sp.alias_sparse_prefix_chunks(3, [ch]) == 64
        assert c_sp.slot_pos[3] == 64 and c_sp.slot_valid_len[3] == 64
        # Simulate exact-length prefix hit (`start_positions=[63]`) -> triggers CoW cleanly without crash!
        h_cow = c_sp.prefill_slots([3], [prompts[0]], start_positions=[63], prefill_chunk_size=32)
        mx.eval(h_cow)  # guard: allow-eval
        assert c_sp.sparse_pool is not None and c_sp.sparse_pool.cow_copies_total >= 2
        ch.release()

        st = c_sp.sparse_kv_stats()
        assert st["enabled"] is True
        assert st["ram_reduction_pct"] >= 50.0
    finally:
        c_other.close()
        c_sp.close()

    # Verify `run_qwen3_decode_rolling` closes sparse pool even on exception (`[MAJOR] #6`).
    fake_tok = SimpleNamespace(stop_token_ids=(0,), decode=lambda ids, **kw: "")

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("injected sampling failure")

    with pytest.raises(RuntimeError, match="injected sampling failure"):
        run_qwen3_decode_rolling(
            model,
            fake_tok,
            [prompts[0]],
            [None],
            [None],
            lambda **kw: kw,
            _boom,
            B_slots=1,
            Cap=256,
            max_tokens=4,
            use_placement_sparse=True,
        )

    gc.collect()
    assert live_sparse_array_count() == base_live


def test_sparse_async_eval_full_slab_reclaim_deferred_fence_hw() -> None:
    """Empty entire slabs via `RollingHybridCache.reset_slots` (`deferred_fence=True`, `keep_warm_slabs=0`) under `mx.async_eval` (`[MAJOR] #1/#2`, `[MEDIUM] #4/#5`)."""
    _require_sparse_kv()
    import threading
    from fast_qwen3.model import FastQwen3Model, Qwen3Config

    gc.collect()
    base_live = live_sparse_array_count()
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
    )
    weights = _make_tiny_qwen3_weights(cfg, seed=99)
    model = FastQwen3Model(cfg, weights)

    # slab_pages=4 (64 KiB) + keep_warm_slabs=0 forces full slab creation & reclamation every cycle!
    pool = SparseKvPagePool(max_phys_pages=512, slab_pages=4, keep_warm_slabs=0)
    c_sp = RollingHybridCache(model, b_slots=4, cap=512, gdn_state_mode="fp32", sparse_pool=pool)
    try:
        # 64 tokens/page for (n_kv=2, hd=64) -> 4 slots x 128 tokens = 8 K + 8 V = 16 pages = 4 full slabs.
        prompts = [[(10 + s * 3 + i) % 250 for i in range(128)] for s in range(4)]
        for _ in range(4):
            h = c_sp.prefill_slots([0, 1, 2, 3], prompts, prefill_chunk_size=64)
            mx.async_eval(h, *c_sp.state_arrays())  # guard: allow-eval
            assert pool.allocated_slab_count == 4
            # Immediately reset all 4 slots via deferred fence while async_eval GPU work is in flight!
            c_sp.reset_slots([0, 1, 2, 3])
            assert pool.has_uncommitted_fence is False
        pool.trim_empty_slabs(sync=True)
        assert pool.allocated_phys_pages == 0
        assert pool.allocated_slab_count == 0
        assert pool.slabs_reclaimed_total >= 4

        # Verify sync release_slab refuses uncommitted deferred ops (`[MAJOR] #1(b)`).
        rk_full = next(e for e in c_sp.layer_caches if isinstance(e, RollingKVCache))
        assert rk_full._sparse_slot is not None
        rk_full._sparse_slot.ensure_mapped_for_write(0, 0, 256, deferred_fence=False)
        pool.begin_unmap_fence()
        rk_full._sparse_slot.reset_slots([0], deferred_fence=True)
        with pytest.raises(RuntimeError, match="uncommitted"):
            pool._backend.release_slab(pool._ctx, 0, True)
        pool.commit_map_fence()
        pool.trim_empty_slabs(sync=True)
        assert pool.allocated_slab_count == 0

        # Verify negative `pos_ids` & `valid_lens` do not wrap or corrupt slot 0 (`[MEDIUM] #5`).
        mx.random.seed(123)
        k_init = mx.random.normal((1, 2, 4, 64)).astype(mx.bfloat16)
        v_init = mx.random.normal((1, 2, 4, 64)).astype(mx.bfloat16)
        rk_full.scatter_prefill(0, k_init, v_init, start_pos=0)
        mx.eval(rk_full.k_buf, rk_full.v_buf)  # guard: allow-eval
        k_poison = mx.full((1, 2, 4, 64), 99.0, dtype=mx.bfloat16)
        v_poison = mx.full((1, 2, 4, 64), -99.0, dtype=mx.bfloat16)
        slot0 = mx.array([0], dtype=mx.int32)
        neg_pos = mx.array([-1], dtype=mx.int32)
        neg_vl = mx.array([-1], dtype=mx.int32)
        k_after, v_after = pool.scatter_decode(rk_full.k_buf, rk_full.v_buf, k_poison, v_poison, slot0, neg_pos)
        k_after, v_after = pool.scatter_prefill(k_after, v_after, k_poison, v_poison, slot0, 0, valid_lens=neg_vl)
        rk_full.k_buf, rk_full.v_buf = k_after, v_after
        del k_after, v_after
        mx.eval(rk_full.k_buf, rk_full.v_buf)  # guard: allow-eval
        k_snap = mx.contiguous(rk_full.k_buf[0:1, :4, :, :].transpose(0, 2, 1, 3))
        v_snap = mx.contiguous(rk_full.v_buf[0:1, :4, :, :].transpose(0, 2, 1, 3))
        diff = mx.max(mx.abs(k_snap.astype(mx.float32) - k_init.astype(mx.float32))) + mx.max(  # guard: allow-fp32
            mx.abs(v_snap.astype(mx.float32) - v_init.astype(mx.float32))  # guard: allow-fp32
        )
        mx.eval(diff)  # guard: allow-eval
        assert float(diff.item()) == 0.0
    finally:
        c_sp.close()
        pool.close()

    # Verify off-thread close of an owned-pool RollingHybridCache closes cleanly without faults (`[MAJOR] #2`).
    c_owned = RollingHybridCache(model, b_slots=2, cap=256, gdn_state_mode="fp32", use_placement_sparse=True)
    h_own = c_owned.prefill_slots([0], [[1, 2, 3, 4] * 16], prefill_chunk_size=64)
    mx.async_eval(h_own, *c_owned.state_arrays())  # guard: allow-eval
    t_close = threading.Thread(target=c_owned.close)
    t_close.start()
    t_close.join(timeout=5.0)
    mx.eval(h_own)  # guard: allow-eval
    assert c_owned.sparse_pool is not None and c_owned.sparse_pool.closed
    del c_owned, h_own

    # Verify multi-chunk (>64 pages) CoW happy path + upfront OOB rejection (`[MEDIUM] #4`).
    pool_big = SparseKvPagePool(max_phys_pages=512, slab_pages=128, keep_warm_slabs=0)
    try:
        rk_big = RollingKVCache(2, 640, 4, 256, sparse_pool=pool_big)
        assert rk_big._sparse_slot is not None
        k_src = mx.random.normal((1, 4, 560, 256)).astype(mx.bfloat16)
        v_src = mx.random.normal((1, 4, 560, 256)).astype(mx.bfloat16)
        rk_big.scatter_prefill(0, k_src, v_src, start_pos=0)
        mx.eval(rk_big.k_buf, rk_big.v_buf)  # guard: allow-eval
        rk_big._sparse_slot.alias_prefix_from_slot(0, 1, 560, deferred_fence=False)
        rk_big.k_buf, rk_big.v_buf = rk_big._sparse_slot.k_buf, rk_big._sparse_slot.v_buf

        # Upfront OOB at index 69 (second chunk) MUST raise ValueError with zero partial remaps.
        bad_vp = [rk_big._sparse_slot._virt_page(1, i) for i in range(69)] + [99999]
        dummy_dp = list(range(70))
        with pytest.raises((ValueError, RuntimeError), match="out of bounds"):
            pool_big.cow_copy_and_remap(rk_big._sparse_slot._k_buf_id, rk_big.k_buf, bad_vp, dummy_dp)

        # Full 70-page (>64) CoW overwrite on slot 1 preserves slot 0 bit-for-bit!
        k_new = mx.random.normal((1, 4, 560, 256)).astype(mx.bfloat16)
        v_new = mx.random.normal((1, 4, 560, 256)).astype(mx.bfloat16)
        rk_big.scatter_prefill(1, k_new, v_new, start_pos=0)
        mx.eval(rk_big.k_buf, rk_big.v_buf)  # guard: allow-eval
        d0 = mx.max(mx.abs(rk_big.k_buf[0:1, :560, :, :].transpose(0, 2, 1, 3).astype(mx.float32) - k_src.astype(mx.float32)))  # guard: allow-fp32
        d1 = mx.max(mx.abs(rk_big.k_buf[1:2, :560, :, :].transpose(0, 2, 1, 3).astype(mx.float32) - k_new.astype(mx.float32)))  # guard: allow-fp32
        mx.eval(d0, d1)  # guard: allow-eval
        assert float(d0.item()) == 0.0 and float(d1.item()) == 0.0
        rk_big.close()
    finally:
        pool_big.close()

    mx.synchronize()
    gc.collect()
    assert live_sparse_array_count() == base_live
