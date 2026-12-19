"""Pure-CPU & Metal parity tests for Qwen4 zero-pad packed-varlen mid_ff coalescing (`fs-kcef`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen4 import (
    FastQwen4Engine,
    FastQwen4RollingEngine,
    Qwen4Config,
    Qwen4LanguageModel,
    Qwen4Tokenizer,
)
from fast_qwen4._head import HeadRows
from fast_qwen4.ple import DeviceResidentShardedPLE, DiskBackedShardedEmbedding, NGramHasher
from fast_qwen4.rolling import (
    _inspect_offload_expert_capacity,
    _resolve_rolling_ff_coalesce_budget,
    _resolve_rolling_ff_coalesce_max,
    _resolve_rolling_ff_offload_guard,
    compute_offload_safe_varlen_token_budget,
)

from test_fast_qwen4_rolling_cpu import _build_toy_model, _make_q4_ple_table, _toy_cfg
from test_fast_qwen4_tokenizer_cpu import toy_dir  # noqa: F401


def _build_toy_model_hd64(
    tmp_path: Path,
    tok: Qwen4Tokenizer,
    *,
    layer_types: list[str],
    seed: int = 19,
    with_ple: bool = True,
    indexer_budget: int = 8,
) -> Qwen4LanguageModel:
    """Build a toy Qwen4 model with `head_dim=64` so `q8`/`q4_quarot` (`group_size=64`) are valid."""
    mx.random.seed(seed)
    cfg = _toy_cfg(
        tok.mapped_vocab_size,
        layer_types=layer_types,
        ple_layer_ids=[2] if with_ple else [],
        eos_id=tok.eos_token_id,
        indexer_budget=indexer_budget,
    )
    cfg.head_dim = 64
    model = Qwen4LanguageModel(cfg)
    model.apply(lambda w: w.astype(mx.bfloat16))
    for layer in model.layers:
        layer.mlp.switch_mlp.gate_up_proj.weight = (
            mx.random.normal(
                (cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size),
                dtype=mx.bfloat16,
            )
            * 0.15
        )
        layer.mlp.switch_mlp.down_proj.weight = (
            mx.random.normal(
                (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size),
                dtype=mx.bfloat16,
            )
            * 0.15
        )
        if layer.is_linear:
            layer.linear_attn.A_log = mx.array([-0.3, 0.15], dtype=mx.float32)
            layer.linear_attn.dt_bias = mx.array([0.2, -0.1], dtype=mx.float32)
    head_w = mx.random.normal((cfg.vocab_size, cfg.hidden_size), dtype=mx.bfloat16) * 0.5
    model.lm_head = HeadRows(head_w)
    model.active_vocab_size = cfg.vocab_size
    if with_ple:
        model.ple_embeddings[1] = _make_q4_ple_table(tmp_path, cfg, seed=seed + 100)
    return model


@pytest.fixture(autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(29)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(previous)


def _clone_cache_exact(model: Qwen4LanguageModel, src_cache, *, capacity: int, b_slots: int, gdn_mode: str, kv_mode: str):
    """Build an identical rolling cache copy by snapshotting every slot."""
    dst = model.make_rolling_cache(
        capacity, b_slots, gdn_state_mode=gdn_mode, kv_mode=kv_mode
    )
    for s in range(b_slots):
        snap = src_cache.snapshot_slot(s, materialize=True)
        dst.restore_slot(s, snap)
    return dst


def _run_t1_reference(
    model: Qwen4LanguageModel,
    cache,
    slot_ids: list[int],
    per_slot_tokens: list[list[int]],
    *,
    ple_packed_caches=None,
) -> mx.array:
    """Reference T=1 step-by-step `forward_streams` execution across heterogeneous per-slot queues."""
    max_len = max(len(ts) for ts in per_slot_tokens)
    last_out: dict[int, mx.array] = {}
    for step_idx in range(max_len):
        cur_slots = []
        cur_toks = []
        for sid, toks in zip(slot_ids, per_slot_tokens):
            if step_idx < len(toks):
                cur_slots.append(sid)
                cur_toks.append([toks[step_idx]])
        tok_np = np.asarray(cur_toks, dtype=np.int32)
        out = model.forward_streams(
            mx.array(tok_np, dtype=mx.int32),
            cache,
            host_token_ids=tok_np,
            ple_packed_caches=ple_packed_caches,
            slot_ids=tuple(cur_slots),
            exact=True,
        )
        for r, sid in enumerate(cur_slots):
            last_out[sid] = out[r, 0, :]
    return mx.stack([last_out[sid] for sid in slot_ids], axis=0)


# ---------------------------------------------------------------------------
# 1. Direct `forward_streams_varlen` parity: heterogeneous spans (1, 2, 5, 20),
#    mHC + PLE + GDN (fp32/int8_blk32/int8_ef4) + QSA (bf16/q8/q4_quarot)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gdn_mode", ["fp32", "int8_blk32", "int8_ef4"])
@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
def test_forward_streams_varlen_exact_parity_heterogeneous_span_gt_16(
    tmp_path: Path, toy_dir: Path, gdn_mode: str, kv_mode: str  # noqa: F811
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model_hd64(
        tmp_path,
        tok,
        layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention"],
        seed=41,
        with_ple=True,
        indexer_budget=256,
    )
    b_slots = 4
    cap = 128
    cache_ref = model.make_rolling_cache(
        cap, b_slots, gdn_state_mode=gdn_mode, kv_mode=kv_mode
    )
    cache_var = model.make_rolling_cache(
        cap, b_slots, gdn_state_mode=gdn_mode, kv_mode=kv_mode
    )
    # Give slots heterogeneous left padding + prefill lengths so starts/offsets differ.
    cache_ref.layers[2].reset_slots((0,), left_padding=0)
    cache_ref.layers[2].reset_slots((1,), left_padding=3)
    cache_ref.layers[2].reset_slots((2,), left_padding=1)
    cache_ref.layers[2].reset_slots((3,), left_padding=2)
    cache_var.layers[2].reset_slots((0,), left_padding=0)
    cache_var.layers[2].reset_slots((1,), left_padding=3)
    cache_var.layers[2].reset_slots((2,), left_padding=1)
    cache_var.layers[2].reset_slots((3,), left_padding=2)

    rng = np.random.default_rng(77)
    vocab = tok.mapped_vocab_size
    prefill_lens = [4, 7, 5, 9]
    for s, plen in enumerate(prefill_lens):
        p_toks = rng.integers(1, vocab, size=(1, plen), dtype=np.int32)
        model.forward_streams(
            mx.array(p_toks, dtype=mx.int32),
            cache_ref,
            host_token_ids=p_toks,
            slot_ids=(s,),
            exact=True,
        )
        model.forward_streams(
            mx.array(p_toks, dtype=mx.int32),
            cache_var,
            host_token_ids=p_toks,
            slot_ids=(s,),
            exact=True,
        )

    # Heterogeneous spans including 20 > 16 (multi-tile) and non-sorted slot order!
    slot_ids = [2, 0, 3, 1]
    step_lens = [1, 2, 5, 20]
    per_slot = [
        [int(x) for x in rng.integers(1, vocab, size=(lr,), dtype=np.int32)]
        for lr in step_lens
    ]
    flat_toks = [t for seq in per_slot for t in seq]

    out_ref = _run_t1_reference(model, cache_ref, slot_ids, per_slot)
    out_var = model.forward_streams_varlen(
        mx.array(flat_toks, dtype=mx.int32),
        cache_var,
        slot_ids=slot_ids,
        step_lens=step_lens,
        host_token_ids=np.asarray(flat_toks, dtype=np.int32),
        exact=True,
    )
    mx.eval(out_ref, out_var)

    assert out_var.shape == out_ref.shape == (4, model.config.hc_count * model.config.hidden_size)
    diff = float(mx.max(mx.abs(out_var.astype(mx.float32) - out_ref.astype(mx.float32))).item())
    # Dense BF16 KV + FP32 GDN matches within BF16 rounding; quantized KV Hot32 window on intermediate
    # tokens can differ slightly on early tokens while final token stays tight.
    tol = 0.08 if kv_mode == "bf16" else 0.15
    assert diff <= tol, f"gdn={gdn_mode} kv={kv_mode} stream max_diff={diff}"

    # Verify exact cache positions, PLE prev_tokens, and subsequent T=1 step parity!
    assert cache_var.layers[2].offsets == cache_ref.layers[2].offsets
    np.testing.assert_array_equal(
        cache_var.ple_states[1].prev_tokens, cache_ref.ple_states[1].prev_tokens
    )
    next_toks = np.asarray([[3], [4], [5], [6]], dtype=np.int32)
    nxt_ref = model.forward_streams(
        mx.array(next_toks, dtype=mx.int32),
        cache_ref,
        host_token_ids=next_toks,
        slot_ids=(0, 1, 2, 3),
        exact=True,
    )
    nxt_var = model.forward_streams(
        mx.array(next_toks, dtype=mx.int32),
        cache_var,
        host_token_ids=next_toks,
        slot_ids=(0, 1, 2, 3),
        exact=True,
    )
    mx.eval(nxt_ref, nxt_var)
    nxt_diff = float(mx.max(mx.abs(nxt_var.astype(mx.float32) - nxt_ref.astype(mx.float32))).item())
    assert nxt_diff <= tol, f"post-varlen next-step max_diff={nxt_diff}"


def test_forward_streams_varlen_device_resident_ple_parity(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
        seed=53,
        with_ple=True,
        indexer_budget=128,
    )
    disk_ple = model.ple_embeddings[1]
    assert isinstance(disk_ple, DiskBackedShardedEmbedding)
    dev_ple = DeviceResidentShardedPLE(
        disk_ple._source if hasattr(disk_ple, "_source") else tmp_path / "ple_q4_153.safetensors",
        _from_disk=disk_ple,
    )
    model.ple_embeddings[1] = dev_ple
    try:
        cache_ref = model.make_rolling_cache(64, 3, gdn_state_mode="fp32", kv_mode="bf16")
        cache_var = model.make_rolling_cache(64, 3, gdn_state_mode="fp32", kv_mode="bf16")
        rng = np.random.default_rng(101)
        vocab = tok.mapped_vocab_size
        init_toks = rng.integers(1, vocab, size=(3, 4), dtype=np.int32)
        model.forward_streams(mx.array(init_toks, dtype=mx.int32), cache_ref, host_token_ids=init_toks, exact=True)
        model.forward_streams(mx.array(init_toks, dtype=mx.int32), cache_var, host_token_ids=init_toks, exact=True)

        slot_ids = [0, 1, 2]
        step_lens = [1, 4, 9]
        per_slot = [
            [int(x) for x in rng.integers(1, vocab, size=(lr,), dtype=np.int32)]
            for lr in step_lens
        ]
        flat = [t for seq in per_slot for t in seq]

        out_ref = _run_t1_reference(model, cache_ref, slot_ids, per_slot)
        out_var = model.forward_streams_varlen(
            mx.array(flat, dtype=mx.int32),
            cache_var,
            slot_ids=slot_ids,
            step_lens=step_lens,
            host_token_ids=np.asarray(flat, dtype=np.int32),
            exact=True,
        )
        mx.eval(out_ref, out_var)
        diff = float(mx.max(mx.abs(out_var.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert diff <= 0.08, f"DeviceResidentShardedPLE varlen diff={diff}"
        np.testing.assert_array_equal(
            cache_var.ple_states[1].prev_tokens, cache_ref.ple_states[1].prev_tokens
        )
    finally:
        dev_ple.close()
        disk_ple.close()


@pytest.mark.parametrize("kv_mode", ["bf16", "q4_quarot"])
def test_forward_streams_varlen_qsa_sparse_and_boundary_crossing(
    tmp_path: Path, toy_dir: Path, kv_mode: str  # noqa: F811
) -> None:
    """Simultaneously exercise strictly-Dense, Dense->Sparse boundary-crossing, and strictly-Sparse slots."""
    tok = Qwen4Tokenizer(toy_dir)
    # indexer_budget=8, compress_ratio=4 -> block_topk=2 (Dense <= 8 tokens, Sparse > 8 tokens!)
    model = _build_toy_model_hd64(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=61,
        with_ple=False,
        indexer_budget=8,
    )
    b_slots = 4
    cap = 64
    cache_ref = model.make_rolling_cache(cap, b_slots, gdn_state_mode="fp32", kv_mode=kv_mode)
    cache_var = model.make_rolling_cache(cap, b_slots, gdn_state_mode="fp32", kv_mode=kv_mode)

    rng = np.random.default_rng(202)
    vocab = tok.mapped_vocab_size
    # Prefill lengths: slot 0 -> 2 (Dense), slot 1 -> 5 (will cross 8!), slot 2 -> 12 (Sparse), slot 3 -> 16 (Sparse)
    for s, plen in enumerate([2, 5, 12, 16]):
        p_toks = rng.integers(1, vocab, size=(1, plen), dtype=np.int32)
        model.forward_streams(mx.array(p_toks, dtype=mx.int32), cache_ref, host_token_ids=p_toks, slot_ids=(s,), exact=True)
        model.forward_streams(mx.array(p_toks, dtype=mx.int32), cache_var, host_token_ids=p_toks, slot_ids=(s,), exact=True)

    slot_ids = [0, 1, 2, 3]
    # slot 0: [2..5) Dense; slot 1: [5..12) crosses 8!; slot 2: [12..17) Sparse; slot 3: [16..17) Sparse
    step_lens = [3, 7, 5, 1]
    per_slot = [
        [int(x) for x in rng.integers(1, vocab, size=(lr,), dtype=np.int32)]
        for lr in step_lens
    ]
    flat = [t for seq in per_slot for t in seq]

    out_ref = _run_t1_reference(model, cache_ref, slot_ids, per_slot)
    out_var = model.forward_streams_varlen(
        mx.array(flat, dtype=mx.int32),
        cache_var,
        slot_ids=slot_ids,
        step_lens=step_lens,
        host_token_ids=np.asarray(flat, dtype=np.int32),
        exact=True,
    )
    mx.eval(out_ref, out_var)
    diff = float(mx.max(mx.abs(out_var.astype(mx.float32) - out_ref.astype(mx.float32))).item())
    tol = 0.08 if kv_mode == "bf16" else 0.15
    assert diff <= tol, f"QSA sparse+boundary kv={kv_mode} diff={diff}"
    assert cache_var.layers[1].offsets == cache_ref.layers[1].offsets == [5, 12, 17, 17]


def test_forward_streams_varlen_shared_prefix_dense_and_sparse(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=67,
        with_ple=False,
        indexer_budget=16,  # block_topk = 4 (16 tokens)
    )
    rng = np.random.default_rng(303)
    vocab = tok.mapped_vocab_size
    prefix_toks = rng.integers(1, vocab, size=(1, 8), dtype=np.int32)
    src_cache = model.make_rolling_cache(64, 1, gdn_state_mode="fp32", kv_mode="bf16")
    model.forward_streams(mx.array(prefix_toks, dtype=mx.int32), src_cache, host_token_ids=prefix_toks, exact=True)
    snap = src_cache.snapshot_slot(0, materialize=True)
    qsa_snap = snap["qsa"][1]

    b_slots = 3
    cache_ref = model.make_rolling_cache(64, b_slots, gdn_state_mode="fp32", kv_mode="bf16")
    cache_var = model.make_rolling_cache(64, b_slots, gdn_state_mode="fp32", kv_mode="bf16")
    cache_ref.layers[1].attach_shared_prefix(qsa_snap)
    cache_var.layers[1].attach_shared_prefix(qsa_snap)
    # Copy GDN state after prefix into all 3 slots
    for s in range(b_slots):
        cache_ref.layers[0].restore_slot(s, snap["gdn"][0])
        cache_var.layers[0].restore_slot(s, snap["gdn"][0])

    # Local suffix lengths: slot 0 -> 2 (total 10, Dense), slot 1 -> 6 (total 14 -> crosses 16!), slot 2 -> 12 (total 20, Sparse)
    for s, slen in enumerate([2, 6, 12]):
        stoks = rng.integers(1, vocab, size=(1, slen), dtype=np.int32)
        model.forward_streams(mx.array(stoks, dtype=mx.int32), cache_ref, host_token_ids=stoks, slot_ids=(s,), exact=True)
        model.forward_streams(mx.array(stoks, dtype=mx.int32), cache_var, host_token_ids=stoks, slot_ids=(s,), exact=True)

    slot_ids = [0, 1, 2]
    step_lens = [2, 5, 3]
    per_slot = [
        [int(x) for x in rng.integers(1, vocab, size=(lr,), dtype=np.int32)]
        for lr in step_lens
    ]
    flat = [t for seq in per_slot for t in seq]

    out_ref = _run_t1_reference(model, cache_ref, slot_ids, per_slot)
    out_var = model.forward_streams_varlen(
        mx.array(flat, dtype=mx.int32),
        cache_var,
        slot_ids=slot_ids,
        step_lens=step_lens,
        host_token_ids=np.asarray(flat, dtype=np.int32),
        exact=True,
    )
    mx.eval(out_ref, out_var)
    diff = float(mx.max(mx.abs(out_var.astype(mx.float32) - out_ref.astype(mx.float32))).item())
    assert diff <= 0.08, f"shared_prefix varlen diff={diff}"


@pytest.mark.parametrize("gdn_mode", ["fp32", "int8_ef4"])
@pytest.mark.parametrize("kv_mode", ["bf16", "q4_quarot"])
def test_forward_streams_varlen_metal_gpu_multi_tile_parity(
    tmp_path: Path, toy_dir: Path, gdn_mode: str, kv_mode: str  # noqa: F811
) -> None:
    """Exercise Metal varlen GDN (dk=dv=128, T=20 > TILE_ROWS=16) + QSA (16-2-256) on GPU."""
    if (
        os.environ.get("FAST_SILICON_CPU_ONLY", "0") == "1"
        or os.environ.get("FAST_WORKER_PAUSABLE", "0") == "1"
        or not mx.metal.is_available()
    ):
        pytest.skip("Metal GPU unavailable or CPU-only/pausable mode")
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        tok = Qwen4Tokenizer(toy_dir)
        cfg = Qwen4Config(
            hidden_size=128,
            vocab_size=tok.mapped_vocab_size,
            num_hidden_layers=3,
            layer_types=["linear_attention", "linear_attention", "full_attention"],
            hc_lowrank=64,
            ple_layer_ids=[2],
            ple_embed_dim=64,
            ple_conv_kernel_size=4,
            ngram_size=3,
            heads_per_ngram=1,
            ngram_vocab_size_base=31,
            make_ngram_vocab_size_divisible_by=1,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=256,
            indexer_head_dim=64,
            indexer_n_heads=2,
            indexer_budget=32,  # block_topk=8 -> 32 tokens (tests Dense + Sparse!)
            indexer_compress_ratio=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            eos_token_id=tok.eos_token_id,
            bos_token_id=tok.eos_token_id,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        mx.random.seed(89)
        model = Qwen4LanguageModel(cfg)
        model.apply(lambda w: w.astype(mx.bfloat16))
        for ly in model.layers:
            ly.mlp.switch_mlp.gate_up_proj.weight = (
                mx.random.normal((4, 128, 128), dtype=mx.bfloat16) * 0.1
            )
            ly.mlp.switch_mlp.down_proj.weight = (
                mx.random.normal((4, 128, 64), dtype=mx.bfloat16) * 0.1
            )
            if ly.is_linear:
                ly.linear_attn.A_log = mx.array([-0.3, 0.1, -0.2, 0.05], dtype=mx.float32)
                ly.linear_attn.dt_bias = mx.array([0.2, -0.1, 0.15, -0.05], dtype=mx.float32)
        model.ple_embeddings[1] = _make_q4_ple_table(tmp_path, cfg, seed=189)
        model.lm_head = HeadRows(mx.random.normal((cfg.vocab_size, 128), dtype=mx.bfloat16) * 0.3)

        b_slots = 3
        cap = 96
        cache_ref = model.make_rolling_cache(cap, b_slots, gdn_state_mode=gdn_mode, kv_mode=kv_mode)
        cache_var = model.make_rolling_cache(cap, b_slots, gdn_state_mode=gdn_mode, kv_mode=kv_mode)

        rng = np.random.default_rng(404)
        vocab = tok.mapped_vocab_size
        # Slot 0: start 6 (Dense), Slot 1: start 24 (will cross 32!), Slot 2: start 40 (Sparse, T=20 > TILE_ROWS=16!)
        for s, plen in enumerate([6, 24, 40]):
            pt = rng.integers(1, vocab, size=(1, plen), dtype=np.int32)
            model.forward_streams(mx.array(pt, dtype=mx.int32), cache_ref, host_token_ids=pt, slot_ids=(s,), exact=True)
            model.forward_streams(mx.array(pt, dtype=mx.int32), cache_var, host_token_ids=pt, slot_ids=(s,), exact=True)

        slot_ids = [0, 1, 2]
        step_lens = [1, 12, 20]
        per_slot = [
            [int(x) for x in rng.integers(1, vocab, size=(lr,), dtype=np.int32)]
            for lr in step_lens
        ]
        flat = [t for seq in per_slot for t in seq]

        out_ref = _run_t1_reference(model, cache_ref, slot_ids, per_slot)
        out_var = model.forward_streams_varlen(
            mx.array(flat, dtype=mx.int32),
            cache_var,
            slot_ids=slot_ids,
            step_lens=step_lens,
            host_token_ids=np.asarray(flat, dtype=np.int32),
            exact=True,
        )
        mx.eval(out_ref, out_var)
        diff = float(mx.max(mx.abs(out_var.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        tol = 0.12 if kv_mode == "bf16" else 0.25
        assert diff <= tol, f"Metal GPU multi-tile gdn={gdn_mode} kv={kv_mode} diff={diff}"
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


@pytest.mark.parametrize("step_lens", [[1, 3], [3, 7]])
def test_forward_streams_varlen_metal_gpu_fused_hc_2048_parity(
    tmp_path: Path, toy_dir: Path, step_lens: list[int]  # noqa: F811
) -> None:
    """Exercise 3-layer (2048, 4, 8) `use_fused_hc=True` GPU path for both `n_tok=4<8` and `n_tok=10>=8`."""
    if (
        os.environ.get("FAST_SILICON_CPU_ONLY", "0") == "1"
        or os.environ.get("FAST_WORKER_PAUSABLE", "0") == "1"
        or not mx.metal.is_available()
    ):
        pytest.skip("Metal GPU unavailable or CPU-only/pausable mode")
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        tok = Qwen4Tokenizer(toy_dir)
        cfg = Qwen4Config(
            hidden_size=2048,
            vocab_size=tok.mapped_vocab_size,
            num_hidden_layers=3,
            layer_types=["linear_attention", "full_attention", "linear_attention"],
            hc_count=4,
            hc_lowrank=64,
            ple_layer_ids=[2],
            ple_embed_dim=64,
            ple_conv_kernel_size=4,
            ngram_size=3,
            heads_per_ngram=1,
            ngram_vocab_size_base=31,
            make_ngram_vocab_size_divisible_by=1,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=256,
            indexer_head_dim=64,
            indexer_n_heads=2,
            indexer_budget=32,
            indexer_compress_ratio=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            eos_token_id=tok.eos_token_id,
            bos_token_id=tok.eos_token_id,
            num_experts=16,
            num_experts_per_tok=8,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
        mx.random.seed(131)
        model = Qwen4LanguageModel(cfg)
        model.apply(lambda w: w.astype(mx.bfloat16))
        for ly in model.layers:
            ly.mlp.fp32_router = True
            ly.mlp.switch_mlp.gate_up_proj.weight = (
                mx.random.normal((16, 128, 2048), dtype=mx.bfloat16) * 0.05
            )
            ly.mlp.switch_mlp.down_proj.weight = (
                mx.random.normal((16, 2048, 64), dtype=mx.bfloat16) * 0.05
            )
            if ly.is_linear:
                ly.linear_attn.A_log = mx.array([-0.3, 0.1, -0.2, 0.05], dtype=mx.float32)
                ly.linear_attn.dt_bias = mx.array([0.2, -0.1, 0.15, -0.05], dtype=mx.float32)
        model.ple_embeddings[1] = _make_q4_ple_table(tmp_path, cfg, seed=231)
        model.lm_head = HeadRows(mx.random.normal((cfg.vocab_size, 2048), dtype=mx.bfloat16) * 0.1)

        fused_hc_flags: list[tuple[int, bool, bool]] = []
        for idx_l, ly in enumerate(model.layers):
            orig_fv = ly.forward_varlen

            def _make_spy(layer_i: int, fn):
                def _spy(*a, **kw):
                    fused_hc_flags.append(
                        (layer_i, bool(kw.get("use_fused_hc", False)), kw.get("next_norm") is not None)
                    )
                    return fn(*a, **kw)

                return _spy

            ly.forward_varlen = _make_spy(idx_l, orig_fv)  # type: ignore[method-assign]

        b_slots = 2
        cap = 64
        cache_ref = model.make_rolling_cache(cap, b_slots, gdn_state_mode="fp32", kv_mode="q4_quarot")
        cache_var = model.make_rolling_cache(cap, b_slots, gdn_state_mode="fp32", kv_mode="q4_quarot")

        rng = np.random.default_rng(505 + sum(step_lens))
        vocab = tok.mapped_vocab_size
        for s, plen in enumerate([5, 11]):
            pt = rng.integers(1, vocab, size=(1, plen), dtype=np.int32)
            model.forward_streams(mx.array(pt, dtype=mx.int32), cache_ref, host_token_ids=pt, slot_ids=(s,), exact=True)
            model.forward_streams(mx.array(pt, dtype=mx.int32), cache_var, host_token_ids=pt, slot_ids=(s,), exact=True)

        slot_ids = [0, 1]
        per_slot = [
            [int(x) for x in rng.integers(1, vocab, size=(lr,), dtype=np.int32)]
            for lr in step_lens
        ]
        flat = [t for seq in per_slot for t in seq]

        out_ref = _run_t1_reference(model, cache_ref, slot_ids, per_slot)
        out_var = model.forward_streams_varlen(
            mx.array(flat, dtype=mx.int32),
            cache_var,
            slot_ids=slot_ids,
            step_lens=step_lens,
            host_token_ids=np.asarray(flat, dtype=np.int32),
            exact=True,
        )
        mx.eval(out_ref, out_var)

        # Verify all 3 layers ran `use_fused_hc=True`, exercising both `next_norm=None` (L0->PLE, L2)
        # and `next_norm!=None` (L1->L2).
        assert fused_hc_flags == [(0, True, False), (1, True, True), (2, True, False)]
        diff = float(mx.max(mx.abs(out_var.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert diff <= 0.25, f"fused_hc 2048 GPU parity n_tok={sum(step_lens)} diff={diff}"
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def test_qsa_append_varlen_exception_rollback_restores_ring_and_state() -> None:
    """Exception mid-`append_varlen` after hot-ring & index-ring wrap restores exact cache state."""
    from fast_qwen4.qsa import BatchQSAKVCache

    rng = np.random.default_rng(707)
    b_slots, cap, n_kv, hd, idx_hd = 2, 128, 1, 64, 16
    cache = BatchQSAKVCache(
        b_slots,
        cap,
        n_kv_heads=n_kv,
        head_dim=hd,
        index_head_dim=idx_hd,
        compress_ratio=4,
        kv_mode="q4_quarot",
        index_tail_ring=8,
        n_sinks=4,
        n_hot=8,
    )
    clone = BatchQSAKVCache(
        b_slots,
        cap,
        n_kv_heads=n_kv,
        head_dim=hd,
        index_head_dim=idx_hd,
        compress_ratio=4,
        kv_mode="q4_quarot",
        index_tail_ring=8,
        n_sinks=4,
        n_hot=8,
    )

    class _NoopIndexer:
        compress_ratio = 4

        def __init__(self, *, boom: bool = False) -> None:
            self.boom = boom

        def rotate_pooled(self, mean: mx.array, pos: mx.array) -> mx.array:
            del pos
            if self.boom:
                raise RuntimeError("injected rotate_pooled boom")
            return mean

    ok_idx = _NoopIndexer(boom=False)

    # Prefill 12 tokens into both slots so hot ring (cap=8) and index tail ring (cap=8) are full.
    k0 = mx.array(rng.standard_normal((b_slots, 12, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
    v0 = mx.array(rng.standard_normal((b_slots, 12, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
    ik0 = mx.array(rng.standard_normal((b_slots, 12, idx_hd)).astype(np.float32), dtype=mx.bfloat16)
    pos0 = mx.broadcast_to(mx.arange(12, dtype=mx.int32)[None, :], (b_slots, 12))
    cache.append(k0, v0, ik0, slot_ids=(0, 1), position_ids=pos0, indexer=ok_idx)
    clone.append(k0, v0, ik0, slot_ids=(0, 1), position_ids=pos0, indexer=ok_idx)

    def _raw(a: mx.array) -> bytes:
        mx.eval(a)
        if a.dtype == mx.bfloat16:
            return np.asarray(a.view(mx.uint16)).tobytes()
        return np.asarray(a).tobytes()

    pre_hot_k = _raw(cache.k_hot_bf16)
    pre_hot_v = _raw(cache.v_hot_bf16)
    pre_idx_k = _raw(cache.index_keys)
    pre_meta = (
        list(cache.offsets),
        list(cache._hot_valid_start),
        list(cache._hot_valid_end),
        list(cache._hot_sealed_end),
        list(cache._tail_floor),
        list(cache._pos_buf.slot_valid_end),
        int(cache._pos_buf.write_count),
    )

    # Attempt varlen append of [5, 7] tokens -> crosses pooling block boundary AND wraps hot/index rings -> boom!
    step_lens = [5, 7]
    cu = [0, 5, 12]
    n_tok = 12
    flat_slots = mx.array([0] * 5 + [1] * 7, dtype=mx.int32)
    flat_cols = mx.array(list(range(12, 17)) + list(range(12, 19)), dtype=mx.int32)
    kv_fail_k = mx.array(rng.standard_normal((n_tok, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
    kv_fail_v = mx.array(rng.standard_normal((n_tok, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
    kv_fail_ik = mx.array(rng.standard_normal((n_tok, idx_hd)).astype(np.float32), dtype=mx.bfloat16)

    ok_idx.boom = True
    try:
        with pytest.raises(RuntimeError, match="injected rotate_pooled boom"):
            cache.append_varlen(
                kv_fail_k,
                kv_fail_v,
                kv_fail_ik,
                slots=(0, 1),
                step_lens=step_lens,
                cu_seqlens=cu,
                flat_slot_arr=flat_slots,
                flat_col_arr=flat_cols,
                flat_pos_arr=flat_cols,
                indexer=ok_idx,
            )
    finally:
        ok_idx.boom = False

    assert _raw(cache.k_hot_bf16) == pre_hot_k
    assert _raw(cache.v_hot_bf16) == pre_hot_v
    assert _raw(cache.index_keys) == pre_idx_k
    assert (
        list(cache.offsets),
        list(cache._hot_valid_start),
        list(cache._hot_valid_end),
        list(cache._hot_sealed_end),
        list(cache._tail_floor),
        list(cache._pos_buf.slot_valid_end),
        int(cache._pos_buf.write_count),
    ) == pre_meta

    # Subsequent clean `append_varlen` must match the untouched clone bit-for-bit!
    k_ok = mx.array(rng.standard_normal((n_tok, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
    v_ok = mx.array(rng.standard_normal((n_tok, n_kv, hd)).astype(np.float32), dtype=mx.bfloat16)
    ik_ok = mx.array(rng.standard_normal((n_tok, idx_hd)).astype(np.float32), dtype=mx.bfloat16)
    cache.append_varlen(
        k_ok, v_ok, ik_ok,
        slots=(0, 1), step_lens=step_lens, cu_seqlens=cu,
        flat_slot_arr=flat_slots, flat_col_arr=flat_cols, flat_pos_arr=flat_cols,
        indexer=ok_idx,
    )
    clone.append_varlen(
        k_ok, v_ok, ik_ok,
        slots=(0, 1), step_lens=step_lens, cu_seqlens=cu,
        flat_slot_arr=flat_slots, flat_col_arr=flat_cols, flat_pos_arr=flat_cols,
        indexer=ok_idx,
    )
    assert cache.offsets == clone.offsets == [17, 19]
    assert _raw(cache.k_hot_bf16) == _raw(clone.k_hot_bf16)
    assert _raw(cache.v_hot_bf16) == _raw(clone.v_hot_bf16)
    assert _raw(cache.index_keys) == _raw(clone.index_keys)
    assert _raw(cache.pooled_keys[:, :4]) == _raw(clone.pooled_keys[:, :4])


# ---------------------------------------------------------------------------
# 2. Direct-caller precondition guards & empty input handling
# ---------------------------------------------------------------------------


def test_forward_streams_varlen_precondition_guards_and_empty(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=71,
        with_ple=False,
    )
    cache = model.make_rolling_cache(16, 2, gdn_state_mode="fp32", kv_mode="bf16")

    # Empty active list succeeds cleanly.
    out_empty = model.forward_streams_varlen(
        mx.zeros((0,), dtype=mx.int32),
        cache,
        slot_ids=[],
        step_lens=[],
    )
    assert out_empty.shape == (0, model.config.hc_count * model.config.hidden_size)

    with pytest.raises(ValueError, match="live rolling Qwen4Cache"):
        model.forward_streams_varlen([1], None, slot_ids=[0], step_lens=[1])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unique"):
        model.forward_streams_varlen([1, 2], cache, slot_ids=[0, 0], step_lens=[1, 1])

    with pytest.raises(ValueError, match="out of bounds"):
        model.forward_streams_varlen([1], cache, slot_ids=[2], step_lens=[1])

    with pytest.raises(ValueError, match="non-negative"):
        model.forward_streams_varlen([1], cache, slot_ids=[-1], step_lens=[1])

    with pytest.raises(ValueError, match=">= 1"):
        model.forward_streams_varlen([], cache, slot_ids=[0], step_lens=[0])

    with pytest.raises(ValueError, match="integers"):
        model.forward_streams_varlen([1], cache, slot_ids=[True], step_lens=[1])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="integers"):
        model.forward_streams_varlen([1], cache, slot_ids=[0], step_lens=[True])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="flat_token_ids length"):
        model.forward_streams_varlen([1, 2, 3], cache, slot_ids=[0], step_lens=[2])

    with pytest.raises(ValueError, match="exceeds Cap"):
        model.forward_streams_varlen(
            list(range(17)), cache, slot_ids=[0], step_lens=[17]
        )
    # Fail-closed: offsets must remain untouched after precondition failure!
    assert cache.layers[1].offsets == [0, 0]


# ---------------------------------------------------------------------------
# 3. End-to-end `FastQwen4RollingEngine` greedy parity (span > 16, Cap, env,
#    budget < B_slots, placement-sparse zero-leak, and B=1 handoff)
# ---------------------------------------------------------------------------


def _make_long_key_schemas():
    schema_long = {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "very_long_deterministic_forced_property_name_exceeding_16_toks": {
                "type": "integer"
            },
        },
        "required": [
            "a",
            "very_long_deterministic_forced_property_name_exceeding_16_toks",
        ],
        "additionalProperties": False,
    }
    schema_mid = {
        "type": "object",
        "properties": {
            "x": {"type": "integer"},
            "second_key": {"type": "integer"},
        },
        "required": ["x", "second_key"],
        "additionalProperties": False,
    }
    schema_short = {
        "type": "object",
        "properties": {"k": {"type": "integer"}},
        "required": ["k"],
        "additionalProperties": False,
    }
    return schema_long, schema_mid, schema_short


def test_rolling_end_to_end_greedy_parity_span_gt_16_and_env_overrides(
    tmp_path: Path, toy_dir: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
        seed=83,
        with_ple=True,
        indexer_budget=128,
    )
    # Bias lm_head toward valid JSON digits/delimiters so grammar quickly hits long mid_ff keys!
    tok_5 = tok.encode("5")[0]
    tok_comma = tok.encode(",")[0]
    tok_rb = tok.encode("}")[0]
    h_w = np.zeros((model.config.vocab_size, model.config.hidden_size), dtype=np.float32)
    h_b = np.full((model.config.vocab_size,), -8.0, dtype=np.float32)
    h_b[tok_rb] = 5.0
    h_b[tok_comma] = 4.0
    h_b[tok_5] = 3.0
    # Add tiny hidden-dependent perturbation so streams actually drive logits!
    rng = np.random.default_rng(123)
    h_w += rng.standard_normal(h_w.shape).astype(np.float32) * 0.05
    model.lm_head = HeadRows(mx.array(h_w, dtype=mx.bfloat16), bias=mx.array(h_b, dtype=mx.bfloat16))

    s_long, s_mid, s_short = _make_long_key_schemas()
    prompts = ["p_zero", "p_one longer", "p_two", "p_three prompt", "p_four", "p_five"]
    schemas = [s_long, s_mid, s_short, s_long, s_mid, None]

    with FastQwen4Engine(model=model, tokenizer=tok) as eng:
        r_t1 = FastQwen4RollingEngine(
            eng,
            b_slots=4,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=1,
            speculative=False,
        )
        res_t1 = r_t1.generate_batch(prompts, json_schemas=schemas, max_tokens=96, loop_abort=False)

        r_coal = FastQwen4RollingEngine(
            eng,
            b_slots=4,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=32,
            speculative=False,
        )
        res_coal = r_coal.generate_batch(prompts, json_schemas=schemas, max_tokens=96, loop_abort=False)

        assert res_t1.stats["ff_coalesced_steps"] == 0
        assert res_t1.stats["ff_coalesced_tokens"] == 0
        assert res_coal.stats["ff_coalesced_steps"] >= 1
        assert res_coal.stats["ff_coalesced_tokens"] >= 16
        assert res_coal.stats["tail_drains"] == 0
        assert res_coal.stats["decode_waves"] < res_t1.stats["decode_waves"]

        for i, (it_t1, it_c) in enumerate(zip(res_t1.items, res_coal.items)):
            assert it_c.token_ids == it_t1.token_ids, f"doc {i} parity mismatch"
            assert it_c.finish_reason == it_t1.finish_reason
            assert it_c.valid_schema == it_t1.valid_schema

        # Verify budget < B_slots gracefully falls back to T=1 with exact parity!
        r_tiny_budget = FastQwen4RollingEngine(
            eng,
            b_slots=4,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=32,
            ff_coalesce_token_budget=2,
            speculative=False,
        )
        res_tb = r_tiny_budget.generate_batch(
            prompts[:4], json_schemas=schemas[:4], max_tokens=96, loop_abort=False
        )
        for i in range(4):
            assert res_tb.items[i].token_ids == res_t1.items[i].token_ids

        # Verify tight capacity clamping (`rem_cap` & `free_cap` safety) doesn't overrun Cap!
        max_p = max(len(tok.encode(p)) for p in prompts[:2])
        r_tight = FastQwen4RollingEngine(
            eng,
            b_slots=2,
            capacity=max_p + 12,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=32,
            speculative=False,
        )
        res_tight = r_tight.generate_batch(
            prompts[:2], json_schemas=[s_long, s_mid], max_tokens=12, loop_abort=False
        )
        assert all(len(it.token_ids) <= 12 for it in res_tight.items)

        # Verify dynamic env var override on reused FastQwen4RollingEngine!
        r_env = FastQwen4RollingEngine(
            eng,
            b_slots=4,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            speculative=False,
        )
        monkeypatch.setenv("FAST_QWEN4_ROLLING_FF_COALESCE_MAX", "1")
        res_env_off = r_env.generate_batch(
            prompts[:3], json_schemas=schemas[:3], max_tokens=64, loop_abort=False
        )
        assert res_env_off.stats["ff_coalesce_max_tokens"] == 1
        assert res_env_off.stats["ff_coalesced_steps"] == 0

        monkeypatch.setenv("FAST_QWEN4_ROLLING_FF_COALESCE_MAX", "32")
        res_env_on = r_env.generate_batch(
            prompts[:3], json_schemas=schemas[:3], max_tokens=64, loop_abort=False
        )
        assert res_env_on.stats["ff_coalesce_max_tokens"] == 32
        assert res_env_on.stats["ff_coalesced_steps"] >= 1
        for i in range(3):
            assert res_env_on.items[i].token_ids == res_env_off.items[i].token_ids

    # Invalid env values fail fast.
    monkeypatch.setenv("FAST_QWEN4_ROLLING_FF_COALESCE_MAX", "not_an_int")
    with pytest.raises(ValueError, match="FAST_QWEN4_ROLLING_FF_COALESCE_MAX"):
        _resolve_rolling_ff_coalesce_max(None)
    monkeypatch.delenv("FAST_QWEN4_ROLLING_FF_COALESCE_MAX", raising=False)

    monkeypatch.setenv("FAST_QWEN4_ROLLING_FF_COALESCE_BUDGET", "xyz")
    with pytest.raises(ValueError, match="FAST_QWEN4_ROLLING_FF_COALESCE_BUDGET"):
        _resolve_rolling_ff_coalesce_budget(None, eff_b_slots=4)
    monkeypatch.delenv("FAST_QWEN4_ROLLING_FF_COALESCE_BUDGET", raising=False)

    monkeypatch.setenv("FAST_QWEN4_ROLLING_FF_OFFLOAD_GUARD", "maybe")
    with pytest.raises(ValueError, match="FAST_QWEN4_ROLLING_FF_OFFLOAD_GUARD"):
        _resolve_rolling_ff_offload_guard(None)
    monkeypatch.delenv("FAST_QWEN4_ROLLING_FF_OFFLOAD_GUARD", raising=False)


def test_rolling_ff_coalesce_placement_sparse_kv_zero_leak(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Coalesced rolling decode on placement-sparse KV must map pages during decode and leak 0 after."""
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=91,
        with_ple=False,
        indexer_budget=128,
    )
    tok_5 = tok.encode("5")[0]
    tok_comma = tok.encode(",")[0]
    tok_rb = tok.encode("}")[0]
    h_w = np.zeros((model.config.vocab_size, model.config.hidden_size), dtype=np.float32)
    h_b = np.full((model.config.vocab_size,), -8.0, dtype=np.float32)
    h_b[tok_rb] = 5.0
    h_b[tok_comma] = 4.0
    h_b[tok_5] = 3.0
    model.lm_head = HeadRows(mx.array(h_w, dtype=mx.bfloat16), bias=mx.array(h_b, dtype=mx.bfloat16))

    s_long, s_mid, _ = _make_long_key_schemas()
    prompts = ["sparse_doc_a", "sparse_doc_b longer", "sparse_doc_c"]
    schemas = [s_long, s_mid, s_long]

    prev_cpu_only = os.environ.get("FAST_SILICON_CPU_ONLY")
    try:
        from test_fs_kbvx_qsa_sparse_kv_cpu import _make_pool as _make_mock_sparse_pool
    finally:
        if prev_cpu_only is None:
            os.environ.pop("FAST_SILICON_CPU_ONLY", None)
        else:
            os.environ["FAST_SILICON_CPU_ONLY"] = prev_cpu_only
    pool, _backend = _make_mock_sparse_pool(max_phys_pages=512, page_size_bytes=4096)
    peak_pages_seen = [0]

    with FastQwen4Engine(model=model, tokenizer=tok) as eng:
        r_dense_t1 = FastQwen4RollingEngine(
            eng,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=1,
            speculative=False,
        )
        res_ref = r_dense_t1.generate_batch(
            prompts, json_schemas=schemas, max_tokens=80, loop_abort=False
        )

        r_sparse = FastQwen4RollingEngine(
            eng,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=32,
            use_placement_sparse=True,
            sparse_pool=pool,
            speculative=False,
        )

        def _after_wave(_sched):
            if pool.allocated_phys_pages > peak_pages_seen[0]:
                peak_pages_seen[0] = pool.allocated_phys_pages

        r_sparse._after_wave_hook = _after_wave
        res_sp = r_sparse.generate_batch(
            prompts, json_schemas=schemas, max_tokens=80, loop_abort=False
        )

    assert peak_pages_seen[0] > 0, "Expected sparse KV pages to be mapped during coalesced pass"
    assert pool.allocated_phys_pages == 0, f"Leaked {pool.allocated_phys_pages} sparse KV pages"
    assert res_sp.stats["ff_coalesced_steps"] >= 1
    for i in range(len(prompts)):
        assert res_sp.items[i].token_ids == res_ref.items[i].token_ids
        assert res_sp.items[i].finish_reason == res_ref.items[i].finish_reason
    pool.close()


def test_rolling_ff_coalesce_b1_handoff_parity(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Coalescing drains sole-slot `[picked]+mid_ff` cleanly and hands off to B=1 with exact parity."""
    from fast_qwen4.rolling import continue_b1_state

    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
        seed=97,
        with_ple=True,
        indexer_budget=128,
    )
    tok_5 = tok.encode("5")[0]
    tok_comma = tok.encode(",")[0]
    tok_rb = tok.encode("}")[0]
    h_w = np.zeros((model.config.vocab_size, model.config.hidden_size), dtype=np.float32)
    h_b = np.full((model.config.vocab_size,), -8.0, dtype=np.float32)
    h_b[tok_rb] = 5.0
    h_b[tok_comma] = 4.0
    h_b[tok_5] = 3.0
    model.lm_head = HeadRows(mx.array(h_w, dtype=mx.bfloat16), bias=mx.array(h_b, dtype=mx.bfloat16))

    s_long, _, s_short = _make_long_key_schemas()
    prompts = ["short_a", "long_survivor_b"]
    schemas = [s_short, s_long]

    with FastQwen4Engine(model=model, tokenizer=tok) as eng:
        r_ref = FastQwen4RollingEngine(
            eng,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=1,
            speculative=False,
        )
        res_ref = r_ref.generate_batch(
            prompts, json_schemas=schemas, max_tokens=80, loop_abort=False
        )

        r_coal_ho = FastQwen4RollingEngine(
            eng,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=32,
            speculative=False,
        )
        handoff_slots: list[int] = []

        def _custom_handoff(sched: FastQwen4RollingEngine, slot_id: int):
            handoff_slots.append(slot_id)
            state = sched.extract_b1_state(slot_id)
            return continue_b1_state(sched.engine, state)

        r_coal_ho._b1_handoff_fn = _custom_handoff
        res_ho = r_coal_ho.generate_batch(
            prompts, json_schemas=schemas, max_tokens=80, loop_abort=False
        )

    assert res_ho.stats["tail_drains"] == 0
    assert res_ho.stats["b1_handoffs"] >= 1
    assert len(handoff_slots) >= 1
    for i in range(len(prompts)):
        assert res_ho.items[i].token_ids == res_ref.items[i].token_ids
        assert res_ho.items[i].finish_reason == res_ref.items[i].finish_reason


def test_rolling_q4_quarot_b2_ring64_coalescing_and_fallback_tail_drain(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """`q4_quarot` at `b_slots=2` allocates Ring64 (`_hot_ring_cap=64`), coalesces with intact Hot32,
    and gracefully falls back to legacy `tail_ff_drain` if `ring64_ff_cap == 1` (`fs-kcef` P1)."""
    from fast_qwen4.qsa import BatchQSAKVCache

    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model_hd64(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=127,
        with_ple=False,
        indexer_budget=256,
    )
    tok_5 = tok.encode("5")[0]
    tok_comma = tok.encode(",")[0]
    tok_rb = tok.encode("}")[0]
    h_w = np.zeros((model.config.vocab_size, model.config.hidden_size), dtype=np.float32)
    h_b = np.full((model.config.vocab_size,), -8.0, dtype=np.float32)
    h_b[tok_rb] = 5.0
    h_b[tok_comma] = 4.0
    h_b[tok_5] = 3.0
    rng = np.random.default_rng(717)
    h_w += rng.standard_normal(h_w.shape).astype(np.float32) * 0.03
    model.lm_head = HeadRows(mx.array(h_w, dtype=mx.bfloat16), bias=mx.array(h_b, dtype=mx.bfloat16))

    s_long, s_mid, _ = _make_long_key_schemas()
    # Prompts > 20 tokens + long forced key > 16 tokens guarantee positions cross 32 & wrap Hot32!
    prompts = [
        " ".join(f"w{i}" for i in range(28)),
        " ".join(f"q{i}" for i in range(26)),
    ]
    schemas = [s_long, s_mid]

    seen_step_lens: list[int] = []
    seen_ring_caps: list[int] = []
    seen_max_offset = [0]
    seen_intact: list[bool] = []
    orig_fv = model.forward_streams_varlen

    def _spy_fv(flat_toks, cache, **kw):
        qsa_c = cache.layers[1]
        assert isinstance(qsa_c, BatchQSAKVCache)
        seen_ring_caps.append(int(qsa_c._hot_ring_cap))
        seen_step_lens.extend(int(v) for v in kw["step_lens"])
        out = orig_fv(flat_toks, cache, **kw)
        for sid in kw["slot_ids"]:
            seen_max_offset[0] = max(seen_max_offset[0], int(qsa_c.offsets[sid]))
            seen_intact.append(bool(qsa_c.hot_window_intact(sid)))
        return out

    model.forward_streams_varlen = _spy_fv  # type: ignore[method-assign]

    with FastQwen4Engine(model=model, tokenizer=tok, kv_mode="q4_quarot") as eng:
        r_t1 = FastQwen4RollingEngine(
            eng,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=1,
            speculative=False,
        )
        res_t1 = r_t1.generate_batch(prompts, json_schemas=schemas, max_tokens=96, loop_abort=False)

        r_coal = FastQwen4RollingEngine(
            eng,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=32,
            speculative=False,
        )
        res_coal = r_coal.generate_batch(prompts, json_schemas=schemas, max_tokens=96, loop_abort=False)

        assert res_coal.stats["ff_coalesce_max_tokens"] == 32
        assert res_coal.stats["ff_coalesced_steps"] >= 1
        assert res_coal.stats["ff_coalesced_tokens"] >= 16
        assert res_coal.stats["tail_drains"] == 0
        assert seen_ring_caps and all(rc == 64 for rc in seen_ring_caps)
        assert max(seen_step_lens) <= 32 and max(seen_step_lens) >= 16
        assert seen_max_offset[0] > 32, f"Expected Hot32 wrap (>32), got {seen_max_offset[0]}"
        assert seen_intact and all(seen_intact)
        for i in range(2):
            assert res_coal.items[i].token_ids == res_t1.items[i].token_ids
            assert res_coal.items[i].finish_reason == res_t1.items[i].finish_reason

        # Explicit fallback test: if a `q4_quarot` cache has `_hot_ring_cap == n_hot` (`ring64_ff_cap == 1`),
        # `eff_step_ff_cap` clamps to 1 AND legacy Phase-4 `tail_ff_drain` MUST stay enabled!
        orig_make_cache = model.make_rolling_cache

        def _make_non_ring64_cache(cap, b_slots, **kw):
            c = orig_make_cache(cap, b_slots, **kw)
            old_q = c.layers[1]
            c.layers[1] = BatchQSAKVCache(
                b_slots,
                cap,
                n_kv_heads=old_q.n_kv_heads,
                head_dim=old_q.head_dim,
                index_head_dim=old_q.index_head_dim,
                compress_ratio=old_q.compress_ratio,
                dtype=old_q.dtype,
                kv_mode="q4_quarot",
                n_sinks=8,
                n_hot=16,  # != 32 -> _hot_ring_cap == 16 == n_hot -> ring64_ff_cap == 1
                layer_idx=1,
            )
            return c

        model.make_rolling_cache = _make_non_ring64_cache  # type: ignore[method-assign]
        try:
            r_fb = FastQwen4RollingEngine(
                eng,
                b_slots=2,
                gdn_state_mode="fp32",
                prefix_budget_bytes=0,
                ple_cache_bytes=0,
                max_ff_drain=8,
                tail_ff_max_b=2,
                ff_coalesce_max_tokens=32,
                speculative=False,
            )
            res_fb = r_fb.generate_batch(prompts, json_schemas=schemas, max_tokens=96, loop_abort=False)
        finally:
            model.make_rolling_cache = orig_make_cache  # type: ignore[method-assign]

        assert res_fb.stats["ff_coalesce_max_tokens"] == 1
        assert res_fb.stats["ff_coalesced_steps"] == 0
        assert res_fb.stats["tail_drains"] >= 1
        assert res_fb.stats["tail_drained_tokens"] >= 3
        for i in range(2):
            assert res_fb.items[i].token_ids == res_t1.items[i].token_ids
            assert res_fb.items[i].finish_reason == res_t1.items[i].finish_reason


# ---------------------------------------------------------------------------
# 4. Part B: Offloaded MoE (`offload > 0`) Dynamic Working-Set Cliff Guard
# ---------------------------------------------------------------------------


def test_part_b_offload_working_set_cliff_law_and_capacity_inspection() -> None:
    # Exact analytical values for standard `ExpertOffloadPool` (`n_hot=0`, E=256, k=8, safety=0.90):
    assert compute_offload_safe_varlen_token_budget(num_experts=256, top_k=8, c_hot=64) == 8
    assert compute_offload_safe_varlen_token_budget(num_experts=256, top_k=8, c_hot=102) == 13
    assert compute_offload_safe_varlen_token_budget(num_experts=256, top_k=8, c_hot=128) == 18
    assert compute_offload_safe_varlen_token_budget(num_experts=256, top_k=8, c_hot=192) == 35
    assert compute_offload_safe_varlen_token_budget(num_experts=256, top_k=8, c_hot=0) == 1
    assert compute_offload_safe_varlen_token_budget(num_experts=256, top_k=8, c_hot=8) == 1
    # All experts fit resident -> unclamped (`None`, NOT `e`)!
    assert compute_offload_safe_varlen_token_budget(num_experts=256, top_k=8, c_hot=256) is None

    # Exact `OmxXortOffloadPool` cold-slab law (`n_hot > 0` pinned; cold experts `[n_hot, E)` compete for `slab`):
    # (256 - 32) * (1 - (1 - 8/256)^4) = 26.7 <= 0.90 * 32 = 28.8; N=5 -> 33.0 > 28.8 => N_safe = 4!
    assert (
        compute_offload_safe_varlen_token_budget(
            num_experts=256, top_k=8, n_hot=32, slab_capacity=32
        )
        == 4
    )
    # Explicit `slab_capacity == 0` with `n_hot < E` -> fail-closed `1`.
    assert (
        compute_offload_safe_varlen_token_budget(
            num_experts=256, top_k=8, n_hot=32, slab_capacity=0
        )
        == 1
    )
    # `n_hot + slab_capacity >= E` -> all experts fit resident -> unclamped (`None`).
    assert (
        compute_offload_safe_varlen_token_budget(
            num_experts=256, top_k=8, n_hot=64, slab_capacity=192
        )
        is None
    )

    # 1) Resident model -> not offloaded
    m_res = SimpleNamespace(
        config=SimpleNamespace(num_experts=256, num_experts_per_tok=8),
        _cold_expert_offload_ratio=0.0,
        _expert_offload_pool=None,
        layers=[],
    )
    assert _inspect_offload_expert_capacity(m_res) == (False, 256, 8, 0, None)

    # 2) ExpertOffloadPool style (`slab_capacity` only -> takes min across layers)
    m_pool = SimpleNamespace(
        config=SimpleNamespace(num_experts=256, num_experts_per_tok=8),
        _cold_expert_offload_ratio=0.75,
        _expert_offload_pool=SimpleNamespace(
            layers={0: SimpleNamespace(slab_capacity=72), 1: SimpleNamespace(slab_capacity=64)}
        ),
        layers=[],
    )
    assert _inspect_offload_expert_capacity(m_pool) == (True, 256, 8, 0, 64)

    # 3) OmxXortOffloadPool style (`n_hot` pinned + `slab_capacity` cold LRU -> picks tightest cold-slab layer)
    m_omx = SimpleNamespace(
        config=SimpleNamespace(num_experts=256, num_experts_per_tok=8),
        _cold_expert_offload_ratio=0.75,
        _expert_offload_pool=SimpleNamespace(
            layers={
                0: SimpleNamespace(n_hot=32, slab_capacity=32),
                1: SimpleNamespace(n_hot=48, slab_capacity=32),
            }
        ),
        layers=[],
    )
    assert _inspect_offload_expert_capacity(m_omx) == (True, 256, 8, 32, 32)

    # 4) Ratio-only fallback (`_cold_expert_offload_ratio=0.75` without pool)
    m_ratio = SimpleNamespace(
        config=SimpleNamespace(num_experts=256, num_experts_per_tok=8),
        _cold_expert_offload_ratio=0.75,
        _expert_offload_pool=None,
        layers=[],
    )
    assert _inspect_offload_expert_capacity(m_ratio) == (True, 256, 8, 0, 64)


def test_part_b_rolling_offload_cliff_guard_clamps_b8_allows_b4_and_supports_override(
    tmp_path: Path, toy_dir: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=109,
        with_ple=False,
        indexer_budget=128,
    )
    tok_5 = tok.encode("5")[0]
    tok_comma = tok.encode(",")[0]
    tok_rb = tok.encode("}")[0]
    h_w = np.zeros((model.config.vocab_size, model.config.hidden_size), dtype=np.float32)
    h_b = np.full((model.config.vocab_size,), -8.0, dtype=np.float32)
    h_b[tok_rb] = 5.0
    h_b[tok_comma] = 4.0
    h_b[tok_5] = 3.0
    model.lm_head = HeadRows(mx.array(h_w, dtype=mx.bfloat16), bias=mx.array(h_b, dtype=mx.bfloat16))

    # Simulate standard `ExpertOffloadPool` offloaded at ratio=0.75 (E=256, k=8, n_hot=0, slab=64 -> N_safe=8).
    model.config.num_experts = 256
    model.config.num_experts_per_tok = 8
    model._cold_expert_offload_ratio = 0.75
    model._expert_offload_pool = SimpleNamespace(
        layers={0: SimpleNamespace(slab_capacity=64)}
    )

    s_long, s_mid, _ = _make_long_key_schemas()
    prompts_8 = [f"offload_doc_{i}" for i in range(8)]
    schemas_8 = [s_long if i % 2 == 0 else s_mid for i in range(8)]

    max_varlen_tokens_seen: list[int] = []
    orig_varlen = model.forward_streams_varlen

    def _spy_varlen(flat_token_ids, cache, **kwargs):
        max_varlen_tokens_seen.append(int(sum(kwargs["step_lens"])))
        return orig_varlen(flat_token_ids, cache, **kwargs)

    model.forward_streams_varlen = _spy_varlen  # type: ignore[method-assign]

    # Patch host RAM so b_slots=8 is allowed even under simulated offload on any test host.
    monkeypatch.setattr("fast_qwen4.rolling._resolve_max_b_slots", lambda *a, **kw: 16)

    with FastQwen4Engine(model=model, tokenizer=tok) as eng:
        # 1) T=1 baseline
        r_t1 = FastQwen4RollingEngine(
            eng,
            b_slots=8,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=1,
            speculative=False,
        )
        res_t1 = r_t1.generate_batch(prompts_8, json_schemas=schemas_8, max_tokens=72, loop_abort=False)

        # 2) B=8 guarded (default): budget clamped to N_safe=8 -> NO varlen step exceeds 8 tokens!
        max_varlen_tokens_seen.clear()
        r_guarded = FastQwen4RollingEngine(
            eng,
            b_slots=8,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=32,
            speculative=False,
        )
        res_guarded = r_guarded.generate_batch(
            prompts_8, json_schemas=schemas_8, max_tokens=72, loop_abort=False
        )
        assert res_guarded.stats["ff_coalesce_offload_guarded"] is True
        assert res_guarded.stats["ff_coalesce_offload_c_hot"] == 64
        assert res_guarded.stats["ff_coalesce_offload_safe_tokens"] == 8
        assert res_guarded.stats["ff_coalesce_token_budget"] == 8
        assert all(n <= 8 for n in max_varlen_tokens_seen), (
            f"Guarded offload pass exceeded N_safe=8: {max_varlen_tokens_seen}"
        )

        # 3) B=4 guarded: N_safe=8 > 4 -> safely coalesces up to 8 tokens/step inside slab=64!
        max_varlen_tokens_seen.clear()
        r_b4 = FastQwen4RollingEngine(
            eng,
            b_slots=4,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=32,
            speculative=False,
        )
        res_b4 = r_b4.generate_batch(
            prompts_8[:4], json_schemas=schemas_8[:4], max_tokens=72, loop_abort=False
        )
        assert res_b4.stats["ff_coalesce_offload_guarded"] is True
        assert res_b4.stats["ff_coalesce_token_budget"] == 8
        assert res_b4.stats["ff_coalesced_steps"] >= 1
        assert max(max_varlen_tokens_seen) <= 8

        # 4) OmxXortOffloadPool (`n_hot=32` pinned, `slab_capacity=32` cold LRU -> N_safe=4)!
        model._expert_offload_pool = SimpleNamespace(
            layers={0: SimpleNamespace(n_hot=32, slab_capacity=32)}
        )
        max_varlen_tokens_seen.clear()
        r_omx_b2 = FastQwen4RollingEngine(
            eng,
            b_slots=2,
            gdn_state_mode="fp32",
            prefix_budget_bytes=0,
            ple_cache_bytes=0,
            ff_coalesce_max_tokens=32,
            speculative=False,
        )
        res_omx = r_omx_b2.generate_batch(
            prompts_8[:2], json_schemas=schemas_8[:2], max_tokens=72, loop_abort=False
        )
        assert res_omx.stats["ff_coalesce_offload_guarded"] is True
        assert res_omx.stats["ff_coalesce_offload_safe_tokens"] == 4
        assert res_omx.stats["ff_coalesce_token_budget"] == 4
        assert res_omx.stats["ff_coalesced_steps"] >= 1
        assert max(max_varlen_tokens_seen) <= 4

        # 5) All experts resident (`n_hot=64, slab_capacity=192 -> 256 >= E`): budget stays unclamped!
        model._expert_offload_pool = SimpleNamespace(
            layers={0: SimpleNamespace(n_hot=64, slab_capacity=192)}
        )
        res_full = r_omx_b2.generate_batch(
            prompts_8[:2], json_schemas=schemas_8[:2], max_tokens=72, loop_abort=False
        )
        assert res_full.stats["ff_coalesce_offload_guarded"] is False
        assert res_full.stats["ff_coalesce_offload_safe_tokens"] is None
        assert res_full.stats["ff_coalesce_token_budget"] == 128

        # 6) B=8 unguarded override via env (`FAST_QWEN4_ROLLING_FF_OFFLOAD_GUARD=0`): exceeds 8 tokens!
        model._expert_offload_pool = SimpleNamespace(
            layers={0: SimpleNamespace(slab_capacity=64)}
        )
        max_varlen_tokens_seen.clear()
        monkeypatch.setenv("FAST_QWEN4_ROLLING_FF_OFFLOAD_GUARD", "0")
        res_unguarded = r_guarded.generate_batch(
            prompts_8, json_schemas=schemas_8, max_tokens=72, loop_abort=False
        )
        assert res_unguarded.stats["ff_coalesce_offload_guarded"] is False
        assert res_unguarded.stats["ff_coalesce_token_budget"] == 128
        assert res_unguarded.stats["ff_coalesced_steps"] >= 1
        assert max(max_varlen_tokens_seen) > 8

        # Exact greedy token parity across all modes!
        for i in range(8):
            assert res_guarded.items[i].token_ids == res_t1.items[i].token_ids
            assert res_unguarded.items[i].token_ids == res_t1.items[i].token_ids
        for i in range(4):
            assert res_b4.items[i].token_ids == res_t1.items[i].token_ids
        for i in range(2):
            assert res_omx.items[i].token_ids == res_t1.items[i].token_ids
            assert res_full.items[i].token_ids == res_t1.items[i].token_ids


def test_inspect_offload_capacity_accounts_for_pinned_cold_slots() -> None:
    """`OmxXortColdLayerStore` pinned cold slots shrink evictable slab capacity and add to `n_hot`."""
    # Unbound store with `pinned_cold_count=32` inside `slab_capacity=40` -> effective (n_hot=96, slab=8) -> N_safe=1.
    m_unbound = SimpleNamespace(
        config=SimpleNamespace(num_experts=256, num_experts_per_tok=8),
        _cold_expert_offload_ratio=0.6,
        _expert_offload_pool=SimpleNamespace(
            layers={
                0: SimpleNamespace(n_hot=64, slab_capacity=40, pinned_cold_count=32),
            }
        ),
        layers=[],
    )
    assert _inspect_offload_expert_capacity(m_unbound) == (True, 256, 8, 96, 8)
    assert (
        compute_offload_safe_varlen_token_budget(
            num_experts=256, top_k=8, n_hot=96, slab_capacity=8
        )
        == 1
    )

    # Bound store uses actual `len(_pinned_cold_ids)` when bound (e.g. 20 pinned out of 40 slab -> (84, 20)).
    m_bound = SimpleNamespace(
        config=SimpleNamespace(num_experts=256, num_experts_per_tok=8),
        _cold_expert_offload_ratio=0.6,
        _expert_offload_pool=SimpleNamespace(
            layers={
                0: SimpleNamespace(
                    n_hot=64,
                    slab_capacity=40,
                    pinned_cold_count=32,
                    _bound=True,
                    _pinned_cold_ids=frozenset(range(20)),
                ),
            }
        ),
        layers=[],
    )
    assert _inspect_offload_expert_capacity(m_bound) == (True, 256, 8, 84, 20)

    # Fully resident with pinned cold slots (`64 + 192 == 256`) stays unclamped (`N_safe=None`).
    m_full = SimpleNamespace(
        config=SimpleNamespace(num_experts=256, num_experts_per_tok=8),
        _cold_expert_offload_ratio=0.1,
        _expert_offload_pool=SimpleNamespace(
            layers={
                0: SimpleNamespace(n_hot=64, slab_capacity=192, pinned_cold_count=192),
            }
        ),
        layers=[],
    )
    assert _inspect_offload_expert_capacity(m_full) == (True, 256, 8, 256, 0)
    assert (
        compute_offload_safe_varlen_token_budget(
            num_experts=256, top_k=8, n_hot=256, slab_capacity=0
        )
        is None
    )


def test_varlen_step_preserves_slot_queues_on_forward_exception(
    tmp_path: Path, toy_dir: Path  # noqa: F811
) -> None:
    """Exception in `_ensure_sparse_wave` or `forward_streams_varlen` must not pop `pending_input`/`ff_q`."""
    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=151,
        with_ple=False,
        indexer_budget=128,
    )
    tok_5 = tok.encode("5")[0]
    tok_comma = tok.encode(",")[0]
    tok_rb = tok.encode("}")[0]
    h_w = np.zeros((model.config.vocab_size, model.config.hidden_size), dtype=np.float32)
    h_b = np.full((model.config.vocab_size,), -8.0, dtype=np.float32)
    h_b[tok_rb] = 5.0
    h_b[tok_comma] = 4.0
    h_b[tok_5] = 3.0
    model.lm_head = HeadRows(mx.array(h_w, dtype=mx.bfloat16), bias=mx.array(h_b, dtype=mx.bfloat16))

    s_long, s_mid, _ = _make_long_key_schemas()
    prompts = ["err_doc_0", "err_doc_1"]
    schemas = [s_long, s_mid]

    for fail_point in ("ensure_sparse", "forward_varlen"):
        captured_before: list[tuple[int | None, list[int], int]] = []
        slots_ref: list[Any] = []

        with FastQwen4Engine(model=model, tokenizer=tok) as eng:
            runner = FastQwen4RollingEngine(
                eng,
                b_slots=2,
                gdn_state_mode="fp32",
                prefix_budget_bytes=0,
                ple_cache_bytes=0,
                ff_coalesce_max_tokens=32,
                speculative=False,
            )

            def _snapshot_slots() -> None:
                active_pass = runner._active_pass
                assert active_pass is not None
                slots_ref.extend(s for s in active_pass.slots if s is not None)
                captured_before.extend(
                    (s.pending_input, list(s.ff_q), s.next_position) for s in slots_ref
                )

            if fail_point == "ensure_sparse":
                orig_ensure = runner._ensure_sparse_wave

                def _failing_ensure(cache, s_ids, step_lens):
                    active_pass = runner._active_pass
                    if (
                        isinstance(step_lens, (list, tuple))
                        and max(step_lens, default=0) > 1
                        and active_pass is not None
                        and any(s is not None and s.next_position > 0 for s in active_pass.slots)
                    ):
                        _snapshot_slots()
                        raise RuntimeError("injected sparse OOM")
                    return orig_ensure(cache, s_ids, step_lens)

                runner._ensure_sparse_wave = _failing_ensure  # type: ignore[method-assign]
            else:
                orig_varlen = model.forward_streams_varlen

                def _failing_varlen(flat_token_ids, cache, **kwargs):
                    _snapshot_slots()
                    raise RuntimeError("injected varlen OOM")

                model.forward_streams_varlen = _failing_varlen  # type: ignore[method-assign]
            try:
                with pytest.raises(RuntimeError, match="injected .* OOM"):
                    runner.generate_batch(prompts, json_schemas=schemas, max_tokens=64, loop_abort=False)
            finally:
                if fail_point == "forward_varlen":
                    model.forward_streams_varlen = orig_varlen  # type: ignore[method-assign]

            assert captured_before, f"Expected varlen step to be reached ({fail_point})"
            assert any(
                p is not None and len(q) > 0 for p, q, _ in captured_before
            ), f"Expected intact pending_input and ff_q at failure ({fail_point}): {captured_before}"
            captured_after = [
                (s.pending_input, list(s.ff_q), s.next_position) for s in slots_ref
            ]
            assert captured_after == captured_before


def test_forward_streams_varlen_enters_qsa_indexer_deterministic_scope(
    tmp_path: Path, toy_dir: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """`forward_streams_varlen` must enter `qsa_indexer_deterministic_scope(True)` when `_deterministic_dispatch` is set."""
    from contextlib import contextmanager
    from fast_qwen4 import _qsa_indexer_metal

    tok = Qwen4Tokenizer(toy_dir)
    model = _build_toy_model(
        tmp_path,
        tok,
        layer_types=["linear_attention", "full_attention"],
        seed=173,
        with_ple=False,
        indexer_budget=16,
    )
    cache = model.make_rolling_cache(64, b_slots=2, gdn_state_mode="fp32", kv_mode="bf16")
    pt = np.array([[1, 2, 3, 4]], dtype=np.int32)
    model.forward_streams(mx.array(pt, dtype=mx.int32), cache, host_token_ids=pt, slot_ids=(0,), exact=True)
    model.forward_streams(mx.array(pt, dtype=mx.int32), cache, host_token_ids=pt, slot_ids=(1,), exact=True)

    det_active = False
    scope_entries: list[bool] = []
    seen_inside_layer: list[bool] = []

    def _is_det() -> bool:
        return det_active

    @contextmanager
    def _det_scope(enabled: bool = True):
        nonlocal det_active
        prev = det_active
        det_active = bool(enabled)
        scope_entries.append(det_active)
        try:
            yield
        finally:
            det_active = prev

    monkeypatch.setattr(_qsa_indexer_metal, "is_qsa_indexer_deterministic", _is_det, raising=False)
    monkeypatch.setattr(_qsa_indexer_metal, "qsa_indexer_deterministic_scope", _det_scope, raising=False)

    orig_fv = model.layers[1].forward_varlen

    def _spy_fv(*args, **kwargs):
        seen_inside_layer.append(_is_det())
        return orig_fv(*args, **kwargs)

    model.layers[1].forward_varlen = _spy_fv  # type: ignore[method-assign]

    # 1) Non-deterministic default: scope is NOT entered.
    model._deterministic_dispatch = False
    model.forward_streams_varlen(
        mx.array([5, 6, 7], dtype=mx.int32),
        cache,
        slot_ids=[0, 1],
        step_lens=[2, 1],
        host_token_ids=np.array([5, 6, 7], dtype=np.int32),
        exact=True,
    )
    assert scope_entries == []
    assert seen_inside_layer == [False]
    assert det_active is False

    # 2) Deterministic dispatch enabled: enters scope(True) once and restores False on exit.
    model._deterministic_dispatch = True
    seen_inside_layer.clear()
    model.forward_streams_varlen(
        mx.array([8, 9, 10], dtype=mx.int32),
        cache,
        slot_ids=[0, 1],
        step_lens=[1, 2],
        host_token_ids=np.array([8, 9, 10], dtype=np.int32),
        exact=True,
    )
    assert scope_entries == [True]
    assert seen_inside_layer == [True]
    assert det_active is False

    # 3) Already inside deterministic scope: does not re-enter redundantly.
    scope_entries.clear()
    seen_inside_layer.clear()
    with _det_scope(True):
        model.forward_streams_varlen(
            mx.array([11, 12], dtype=mx.int32),
            cache,
            slot_ids=[0, 1],
            step_lens=[1, 1],
            host_token_ids=np.array([11, 12], dtype=np.int32),
            exact=True,
        )
    assert scope_entries == [True]
    assert seen_inside_layer == [True]
    assert det_active is False
