"""Metal GPU parity tests for ticket `fs-76wu`: fused Q6_g64 top-k & Fast-B1 `Qwen4MTPModule`."""

from __future__ import annotations

import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_qwen4 import _decode_kernels as b1
from fast_qwen4._head import HeadRows, _can_use_fused_q6_topk, lm_head_topk_row
from fast_qwen4.model import Qwen4Config, Qwen4MTPModule
from fast_qwen4.qsa import BatchQSAKVCache

_SKIP_GPU = os.environ.get("FAST_SILICON_CPU_ONLY") == "1" or not mx.metal.is_available()
pytestmark = pytest.mark.skipif(_SKIP_GPU, reason="Requires Apple Silicon Metal GPU")


@pytest.fixture(autouse=True)
def _gpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    mx.random.seed(7601)
    try:
        yield
    finally:
        mx.synchronize()
        mx.clear_cache()
        mx.set_default_device(prev)


def _exact_cpu_lexsort_topk(row_1d: mx.array, head: HeadRows, k: int) -> list[int]:
    """Exact FP32 reference: BF16 logits via `head(...)`, NaN -> -inf, exact `np.lexsort` lowest-index tie-break."""
    logits_bf = head(row_1d.reshape(-1))
    mx.eval(logits_bf)
    vals = np.asarray(logits_bf.astype(mx.float32), dtype=np.float32).reshape(-1)
    safe = np.where(np.isnan(vals), -np.inf, vals)
    eff_k = min(int(k), head.size)
    order = np.lexsort((np.arange(head.size, dtype=np.int64), -safe))
    return [int(i) for i in order[:eff_k]]


def _make_q6_head_gpu(
    rows: int,
    in_dims: int = 256,
    *,
    seed: int = 101,
    active_rows: int | None = None,
) -> HeadRows:
    rng = np.random.default_rng(seed)
    w_dense = mx.array(
        rng.normal(0.0, 0.35, size=(rows, in_dims)).astype(np.float32),
        dtype=mx.bfloat16,
    )
    wq, sc, bi = mx.quantize(w_dense, group_size=64, bits=6, mode="affine")
    sc = sc.astype(mx.bfloat16)
    bi = bi.astype(mx.bfloat16)
    mx.eval(wq, sc, bi)
    head = HeadRows(
        weight=wq,
        scales=sc,
        biases=bi,
        spec={"mode": "affine", "bits": 6, "group_size": 64},
    )
    if active_rows is not None:
        head._active_size = int(active_rows)
    return head


# ---------------------------------------------------------------------------
# Part B: Bit-Exact Fused Q6_g64 Tiled Top-k GPU Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("vocab_size", "k_req"),
    [
        (1, 1),
        (1, 16),      # k > V
        (5, 16),      # P2-1: head.size < k_out (k_out=16, eff_k=5)
        (15, 16),     # k > V (single tile)
        (15, 32),     # k > V (single tile)
        (16, 16),
        (63, 16),
        (64, 1),
        (64, 16),
        (64, 32),
        (65, 8),      # P2-1: bucketed k_out=16 -> slice [:8], 1-TG reduce (c=2)
        (65, 16),
        (65, 20),     # P2-1: bucketed k_out=32 -> slice [:20], 1-TG reduce (c=2)
        (65, 32),
        (4097, 1),    # P2-1: K_OUT=1, 65 tiles -> 1-TG reduce (c=2)
        (4097, 8),    # P2-1: bucketed k_out=16 -> 65*16=1040 -> 1-TG reduce (c=8)
        (4097, 16),   # 65*16 = 1040 -> 1-TG reduce (c=8)
        (4097, 20),   # P2-1: bucketed k_out=32 -> 65*32=2080 > 2048 -> multi-pass reduce + slice [:20]!
        (4097, 32),   # 65*32 = 2080 > 2048 -> multi-pass reduce!
        (65600, 1),   # P2-1: K_OUT=1, 1025 tiles -> 1-TG reduce (c=8)
        (65600, 16),  # 1025 tiles -> multi-pass reduce (c=4 -> c=2)
        (65600, 20),  # P2-1: bucketed k_out=32 -> multi-pass reduce + slice [:20]
        (65600, 32),  # 1025 tiles -> multi-pass reduce (c=8 -> c=4)
    ],
)
def test_fused_q6_g64_topk_bit_exact_shapes_gpu(vocab_size: int, k_req: int) -> None:
    """Bit-exact parity vs FP32 `np.lexsort` across single-tile, 1-TG (`c in {2,4,8}`), multi-pass, and `k > V`."""
    in_dims = 256
    # Pad physical rows slightly above `vocab_size` to verify ACTIVE_ROWS masking on odd tails.
    phys_rows = ((vocab_size + 63) // 64) * 64
    head = _make_q6_head_gpu(phys_rows, in_dims=in_dims, seed=vocab_size * 31 + k_req, active_rows=vocab_size)
    rng = np.random.default_rng(vocab_size + 7 * k_req)
    x = mx.array(rng.normal(0.0, 0.75, size=(in_dims,)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x)

    eff_k = min(k_req, vocab_size)
    assert _can_use_fused_q6_topk(x, head, eff_k) is True

    got = lm_head_topk_row(x, head, k=k_req)
    mx.eval(got)
    ref = _exact_cpu_lexsort_topk(x, head, k_req)
    assert got.dtype == mx.int32
    assert got.shape == (eff_k,)
    assert [int(v) for v in got.tolist()] == ref


def test_fused_q6_g64_topk_150_row_tie_and_ieee_edge_values_gpu() -> None:
    """Exact global lowest-index tie-break across 150 tied rows, -0.0/+0.0, ±inf, NaN, and all-NaN."""
    in_dims = 256
    v_size = 4097
    rng = np.random.default_rng(2026)

    # 1. 150-row exact tie scattered across all 65 tiles (would defeat unstable argpartition!).
    w_dense = rng.normal(-2.0, 0.25, size=(v_size, in_dims)).astype(np.float32)
    tie_rows = sorted(rng.choice(v_size, size=150, replace=False).tolist())
    # Give every tied row identical constant value so quantized weight/scales/biases are identical.
    w_dense[tie_rows, :] = 0.0
    wq, sc, bi = mx.quantize(mx.array(w_dense, dtype=mx.bfloat16), group_size=64, bits=6, mode="affine")
    sc_np = np.asarray(sc.astype(mx.float32), dtype=np.float32).copy()
    bi_np = np.asarray(bi.astype(mx.float32), dtype=np.float32).copy()
    # Set exact positive tie score = +16.0 on all 150 tied rows (sum_x = 1.0, bias = 16.0, scale = 0.0).
    sc_np[tie_rows, :] = 0.0
    bi_np[tie_rows, 0] = 16.0
    bi_np[tie_rows, 1:] = 0.0
    head_tie = HeadRows(
        weight=wq,
        scales=mx.array(sc_np, dtype=mx.bfloat16),
        biases=mx.array(bi_np, dtype=mx.bfloat16),
        spec={"mode": "affine", "bits": 6, "group_size": 64},
    )
    x_unit = mx.array(
        np.concatenate([np.array([1.0], dtype=np.float32), np.zeros(in_dims - 1, dtype=np.float32)]),
        dtype=mx.bfloat16,
    )
    mx.eval(head_tie.weight, head_tie.scales, head_tie.biases, x_unit)
    for k in (1, 16, 32):
        assert _can_use_fused_q6_topk(x_unit, head_tie, k) is True
        got = lm_head_topk_row(x_unit, head_tie, k=k)
        mx.eval(got)
        assert [int(v) for v in got.tolist()] == tie_rows[:k]
        assert [int(v) for v in got.tolist()] == _exact_cpu_lexsort_topk(x_unit, head_tie, k)

    # 2. Signed zeros (genuine BF16 -0.0 via underflow vs +0.0), +inf, -inf, and NaN rows across tiles.
    # Keep all 64 lanes of group 0 strictly positive (`2^-20`) so `(±inf) * sum_x` stays ±inf (never `inf * 0 = NaN`).
    x_pos_g0 = mx.array(
        np.concatenate(
            [
                np.full(64, 2.0**-20, dtype=np.float32),
                np.zeros(in_dims - 64, dtype=np.float32),
            ]
        ),
        dtype=mx.bfloat16,
    )
    v_edge = 260
    wq_e = mx.zeros((v_edge, (in_dims * 6) // 32), dtype=mx.uint32)
    sc_e = np.zeros((v_edge, in_dims // 64), dtype=np.float32)
    bi_e = np.full((v_edge, in_dims // 64), -1.0, dtype=np.float32)
    bi_e[:, 1:] = 0.0
    # +inf ties at rows 200, 12, 70 -> expect [12, 70, 200] first
    for r in (200, 12, 70):
        bi_e[r, 0] = np.inf
    # Genuine BF16 -0.0 (`-1e-38 * 64 * 2^-20 -> -6.1e-43 -> bfloat -0.0`) vs +0.0 ties at 5, 65, 130, 195
    bi_e[5, 0] = -1e-38
    bi_e[65, 0] = +0.0
    bi_e[130, 0] = -1e-38
    bi_e[195, 0] = +0.0
    # -inf and NaN rows at 1, 2, 3 -> must sort AFTER all finite values!
    bi_e[1, 0] = np.nan
    bi_e[2, 0] = -np.inf
    bi_e[3, 0] = np.nan
    head_edge = HeadRows(
        weight=wq_e,
        scales=mx.array(sc_e, dtype=mx.bfloat16),
        biases=mx.array(bi_e, dtype=mx.bfloat16),
        spec={"mode": "affine", "bits": 6, "group_size": 64},
    )
    mx.eval(head_edge.weight, head_edge.scales, head_edge.biases, x_pos_g0)
    assert _can_use_fused_q6_topk(x_pos_g0, head_edge, 16) is True
    got_e = lm_head_topk_row(x_pos_g0, head_edge, k=16)
    mx.eval(got_e)
    got_e_list = [int(v) for v in got_e.tolist()]
    assert got_e_list[:7] == [12, 70, 200, 5, 65, 130, 195]
    assert got_e_list == _exact_cpu_lexsort_topk(x_pos_g0, head_edge, 16)

    # 3. All-NaN vocab -> deterministic [0, 1, ..., 15].
    bi_nan = np.full((130, in_dims // 64), np.nan, dtype=np.float32)
    head_nan = HeadRows(
        weight=mx.zeros((130, (in_dims * 6) // 32), dtype=mx.uint32),
        scales=mx.zeros((130, in_dims // 64), dtype=mx.bfloat16),
        biases=mx.array(bi_nan, dtype=mx.bfloat16),
        spec={"mode": "affine", "bits": 6, "group_size": 64},
    )
    mx.eval(head_nan.weight, head_nan.scales, head_nan.biases)
    assert _can_use_fused_q6_topk(x_unit, head_nan, 16) is True
    got_nan = lm_head_topk_row(x_unit, head_nan, k=16)
    mx.eval(got_nan)
    assert [int(v) for v in got_nan.tolist()] == list(range(16))


# ---------------------------------------------------------------------------
# Part A: Qwen4MTPModule Fast-B1 vs Slow `__call__` GPU Parity & Rollback
# ---------------------------------------------------------------------------


def _build_gpu_mtp(
    *,
    fp32_router: bool,
    q8_mixer: bool,
    seed: int,
) -> Qwen4MTPModule:
    from mlx.utils import tree_flatten, tree_unflatten

    cfg = Qwen4Config(
        vocab_size=256,
        hidden_size=2048,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        hc_count=4,
        hc_lowrank=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=16,
        num_experts_per_tok=8,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        layer_types=["qwen_sparse_attention"],
        ple_layer_ids=[],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=64,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        partial_rotary_factor=0.25,
        max_position_embeddings=2048,
        rope_parameters={
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        mtp={"num_nextn_predict_layers": 1, "rope_theta": 10000.0},
    )
    mx.random.seed(seed)
    mtp = Qwen4MTPModule(cfg, fp32_router=fp32_router)
    updates = []
    for k, v in tree_flatten(mtp.parameters()):
        if isinstance(v, mx.array) and mx.issubdtype(v.dtype, mx.floating):
            if v.ndim >= 2:
                arr = (mx.random.normal(v.shape) * 0.04).astype(mx.bfloat16)
            else:
                arr = (mx.random.normal(v.shape) * 0.05).astype(mx.bfloat16)
            updates.append((k, arr))
        else:
            updates.append((k, v))
    mtp.update(tree_unflatten(updates))

    # Quantize attention/MLP HC mixers to Q8_g64; optionally keep final `hyper_connection_mixer` in BF16.
    hcs = [mtp.layers[0].attn_hyper_connection, mtp.layers[0].mlp_hyper_connection]
    if q8_mixer:
        hcs.append(mtp.hyper_connection_mixer)
    for hc in hcs:
        for name in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
            lin = getattr(hc, name, None)
            if isinstance(lin, nn.Linear):
                qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=8, mode="affine")
                qlin.scales = qlin.scales.astype(mx.bfloat16)
                if qlin.get("biases") is not None:
                    qlin.biases = qlin.biases.astype(mx.bfloat16)
                setattr(hc, name, qlin)

    # Pack per-submodule (mirroring `_checkpoint.py` load path, without calling `mtp.pack()`).
    mtp.layers[0].pack(release_sources=True)
    mtp.hyper_connection_mixer.pack(release_sources=True)
    mx.eval(mtp.parameters())
    return mtp


@pytest.mark.parametrize(
    ("fp32_router", "q8_mixer", "kv_mode", "rope_delta"),
    [
        (True, True, "bf16", 0),
        (False, True, "bf16", 0),
        (True, False, "bf16", 0),       # BF16 hc_mixer fallback (`fs-vs8i` Part B)
        (True, True, "q4_quarot", -19),  # Quantized KV + multimodal rope_offset_delta
    ],
)
def test_qwen4_mtp_fast_b1_parity_and_rollback_gpu(
    fp32_router: bool,
    q8_mixer: bool,
    kv_mode: str,
    rope_delta: int,
) -> None:
    """Fast-B1 `Qwen4MTPModule.__call__(..., position_ids=None)` matches explicit-`position_ids` across draft + trim + catch-up + rollback."""
    mtp = _build_gpu_mtp(
        fp32_router=fp32_router,
        q8_mixer=q8_mixer,
        seed=500 + int(fp32_router) * 10 + int(q8_mixer),
    )
    prompt_len = 24
    cap = prompt_len + 32
    c_ref = mtp.make_cache(cap, batch_size=1, dtype=mx.bfloat16, kv_mode=kv_mode, mrope=True)
    c_fast = mtp.make_cache(cap, batch_size=1, dtype=mx.bfloat16, kv_mode=kv_mode, mrope=True)

    rng = np.random.default_rng(777)
    p_emb = mx.array(rng.normal(0.0, 0.5, size=(1, prompt_len, 2048)).astype(np.float32), dtype=mx.bfloat16)
    p_str = mx.array(rng.normal(0.0, 0.5, size=(1, prompt_len, 8192)).astype(np.float32), dtype=mx.bfloat16)
    pos_p = mx.arange(rope_delta, prompt_len + rope_delta, dtype=mx.int32)[None, :]
    _, h_r = mtp(p_emb, p_str, cache=c_ref, position_ids=pos_p)
    _, h_f = mtp(p_emb, p_str, cache=c_fast, position_ids=pos_p)
    mx.eval(h_r, h_f)

    if rope_delta != 0:
        c_ref.rope_offset_delta = rope_delta
        c_fast.rope_offset_delta = rope_delta

    embs = [
        mx.array(rng.normal(0.0, 0.5, size=(1, 1, 2048)).astype(np.float32), dtype=mx.bfloat16)
        for _ in range(10)
    ]
    seeds = [
        mx.array(rng.normal(0.0, 0.5, size=(1, 1, 8192)).astype(np.float32), dtype=mx.bfloat16)
        for _ in range(3)
    ]
    mx.eval(*embs, *seeds)

    assert mtp.can_use_fast_b1(embs[0], seeds[0], c_fast) is True
    assert mtp._fast_b1_hc == (True, True, q8_mixer)

    def _assert_cache_match() -> None:
        assert int(c_ref.offsets[0]) == int(c_fast.offsets[0])
        off = int(c_ref.offsets[0])
        assert int(c_ref._pos_buf.slot_valid_end[0]) == int(c_fast._pos_buf.slot_valid_end[0])
        pr = c_ref._pos_buf.data[0, :off]
        pf = c_fast._pos_buf.data[0, :off]
        mx.eval(pr, pf)
        assert bool(mx.all(pr == pf).item())

    def _run_chain(seed_s: mx.array, e_off: int) -> None:
        cur_r, cur_f = seed_s, seed_s
        for j in range(3):
            rot_pos = int(c_ref.offsets[0]) + rope_delta
            pos_j = mx.array([[rot_pos]], dtype=mx.int32)
            dm_r, cur_r = mtp(embs[e_off + j], cur_r, cache=c_ref, position_ids=pos_j)
            dm_f, cur_f = mtp(embs[e_off + j], cur_f, cache=c_fast, position_ids=None)
            mx.eval(dm_r, cur_r, dm_f, cur_f)
            dm_diff = float(mx.max(mx.abs(dm_r.astype(mx.float32) - dm_f.astype(mx.float32))).item())
            st_diff = float(mx.max(mx.abs(cur_r.astype(mx.float32) - cur_f.astype(mx.float32))).item())
            assert dm_diff <= 1e-2, f"d_mixed drift too large: {dm_diff}"
            assert st_diff <= 1e-2, f"streams drift too large: {st_diff}"

    # Round 1: K=3 draft
    _run_chain(seeds[0], 0)
    _assert_cache_match()

    # Partial accept=1 -> trim 2 + 1-token catch-up
    c_ref.trim(2, slot_ids=(0,))
    c_fast.trim(2, slot_ids=(0,))
    _assert_cache_match()
    rot_w = int(c_ref.offsets[0]) + rope_delta
    _, wr = mtp(embs[3], seeds[1], cache=c_ref, position_ids=mx.array([[rot_w]], dtype=mx.int32))
    _, wf = mtp(embs[3], seeds[1], cache=c_fast, position_ids=None)
    mx.eval(wr, wf)
    assert float(mx.max(mx.abs(wr.astype(mx.float32) - wf.astype(mx.float32))).item()) <= 1e-2
    _assert_cache_match()

    # Round 2: K=3 draft -> full rollback trim(3) -> Round 3 re-draft
    _run_chain(seeds[1], 4)
    c_ref.trim(3, slot_ids=(0,))
    c_fast.trim(3, slot_ids=(0,))
    _assert_cache_match()
    _run_chain(seeds[2], 7)
    _assert_cache_match()
