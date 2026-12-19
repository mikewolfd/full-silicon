"""Parity, edge-case, and contract tests for `fs-fbt4` packed-varlen rolling FF coalescing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3 import FastQwen3Model, Qwen3Config
from fast_qwen3.gdn_kernels import (
    fused_gdn_pre_recurrence,
    fused_gdn_pre_recurrence_varlen,
    gdn_delta_update_slot_indexed,
    gdn_delta_update_slot_indexed_varlen,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
)
from fast_qwen3.rolling import (
    RollingHybridCache,
    forward_hidden_rolling,
    forward_hidden_rolling_varlen,
    run_qwen3_decode_rolling,
)
from fast_shared.grammar import GrammarHelper
from fast_shared.sparse_kv import probe_sparse_kv_capabilities

from test_fast_qwen3_rolling_cpu import (
    _make_synthetic_qwen3_weights,
    _make_tiny_byte_tokenizer,
    _small_dense_cfg,
)


def _pack_varlen_meta(step_lens: list[int]) -> tuple[mx.array, mx.array, mx.array]:
    cu = [0]
    tok_row: list[int] = []
    tok_off: list[int] = []
    for r, lr in enumerate(step_lens):
        for j in range(lr):
            tok_row.append(r)
            tok_off.append(j)
        cu.append(cu[-1] + lr)
    return (
        mx.array(cu, dtype=mx.int32),
        mx.array(tok_row, dtype=mx.int32),
        mx.array(tok_off, dtype=mx.int32),
    )


@pytest.mark.parametrize("use_kernel", [False, True])
@pytest.mark.parametrize("bf16_exact", [False, True])
def test_fused_gdn_pre_recurrence_varlen_matches_t1_sequential(
    use_kernel: bool, bf16_exact: bool
) -> None:
    """Packed-varlen conv1d+SiLU+L2-QKNorm+gates must match sequential T=1 across heterogeneous spans."""
    if use_kernel and not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
        pytest.skip("Metal GPU not available")

    mx.random.seed(101)
    b_slots = 8
    slot_ids = [5, 1, 7, 0, 3, 4]
    step_lens = [1, 3, 0, 5, 2, 7]
    hk, hv, head_dim = 2, 4, 128
    conv_dim = (2 * hk + hv) * head_dim
    inv_scale = head_dim**-0.5
    rms_eps = 1e-6

    conv_pool = (mx.random.normal((b_slots, 3, conv_dim)) * 0.25).astype(mx.bfloat16)
    conv_w_2d = (mx.random.normal((conv_dim, 4)) * 0.1).astype(mx.bfloat16)
    A_log = mx.random.normal((hv,)).astype(mx.float32) * 0.2
    dt_bias = mx.random.normal((hv,)).astype(mx.float32) * 0.2

    n_tok = sum(step_lens)
    qkv_flat = (mx.random.normal((n_tok, conv_dim)) * 0.3).astype(mx.bfloat16)
    a_flat = (mx.random.normal((n_tok, hv)) * 0.3).astype(mx.bfloat16)
    b_flat = (mx.random.normal((n_tok, hv)) * 0.3).astype(mx.bfloat16)

    slot_arr = mx.array(slot_ids, dtype=mx.int32)
    cu_arr, tok_row_arr, tok_off_arr = _pack_varlen_meta(step_lens)

    q_v, k_v, v_v, g_v, beta_v, cs_v = fused_gdn_pre_recurrence_varlen(
        qkv_flat,
        conv_pool,
        slot_arr,
        cu_arr,
        tok_row_arr,
        tok_off_arr,
        conv_w_2d,
        a_flat,
        b_flat,
        A_log,
        dt_bias,
        hk=hk,
        hv=hv,
        head_dim=head_dim,
        inv_scale=inv_scale,
        rms_eps=rms_eps,
        use_kernel=use_kernel,
        bf16_exact=bf16_exact,
        all_nonempty=False,
    )

    ref_q: list[mx.array] = []
    ref_k: list[mx.array] = []
    ref_v: list[mx.array] = []
    ref_g: list[mx.array] = []
    ref_b: list[mx.array] = []
    ref_cs: list[mx.array] = []
    off = 0
    for sid, lr in zip(slot_ids, step_lens):
        pool_sim = mx.array(conv_pool)
        sid_1 = mx.array([sid], dtype=mx.int32)
        if lr == 0:
            ref_cs.append(pool_sim[sid])
            continue
        for j in range(lr):
            q1, k1, v1, g1, b1, cs1 = fused_gdn_pre_recurrence(
                qkv_flat[off + j : off + j + 1][None],
                pool_sim,
                sid_1,
                conv_w_2d,
                a_flat[off + j : off + j + 1][None],
                b_flat[off + j : off + j + 1][None],
                A_log,
                dt_bias,
                hk=hk,
                hv=hv,
                head_dim=head_dim,
                inv_scale=inv_scale,
                rms_eps=rms_eps,
                use_kernel=use_kernel,
                bf16_exact=bf16_exact,
            )
            pool_sim[sid] = cs1[0]
            ref_q.append(q1[0, 0])
            ref_k.append(k1[0, 0])
            ref_v.append(v1[0, 0])
            ref_g.append(g1[0, 0])
            ref_b.append(b1[0, 0])
        ref_cs.append(pool_sim[sid])
        off += lr

    mx.eval(q_v, k_v, v_v, g_v, beta_v, cs_v)
    rq = mx.stack(ref_q, axis=0)
    rk = mx.stack(ref_k, axis=0)
    rv = mx.stack(ref_v, axis=0)
    rg = mx.stack(ref_g, axis=0)
    rb = mx.stack(ref_b, axis=0)
    rcs = mx.stack(ref_cs, axis=0)
    mx.eval(rq, rk, rv, rg, rb, rcs)

    assert float(mx.max(mx.abs(q_v.astype(mx.float32) - rq.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(k_v.astype(mx.float32) - rk.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(v_v.astype(mx.float32) - rv.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(g_v - rg)).item()) == 0.0
    assert float(mx.max(mx.abs(beta_v.astype(mx.float32) - rb.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(cs_v.astype(mx.float32) - rcs.astype(mx.float32))).item()) == 0.0


@pytest.mark.parametrize("state_mode", ["fp32", "bf16", "int8_blk32", "int8_ef4"])
@pytest.mark.parametrize("use_kernel", [False, True])
def test_gdn_delta_update_slot_indexed_varlen_matches_reference(
    state_mode: str, use_kernel: bool
) -> None:
    """Packed-varlen slot-indexed GDN recurrence matches uniform slot-indexed per-slot updates."""
    if use_kernel and not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
        pytest.skip("Metal GPU not available")

    mx.random.seed(202)
    b_slots = 8
    slot_ids = [6, 2, 0, 5, 3]
    # Include T=20 > TILE_ROWS=16 to exercise multi-tile Metal loop & trailing barrier!
    step_lens = [1, 4, 0, 20, 2]
    hk, hv, dk, dv = 2, 4, 128, 128
    n_tok = sum(step_lens)

    q = (mx.random.normal((n_tok, hk, dk)) * 0.1).astype(mx.bfloat16)
    k = (mx.random.normal((n_tok, hk, dk)) * 0.1).astype(mx.bfloat16)
    v = (mx.random.normal((n_tok, hv, dv)) * 0.2).astype(mx.bfloat16)
    g = mx.sigmoid(mx.random.normal((n_tok, hv))).astype(mx.float32) * 0.8 + 0.1
    beta = mx.sigmoid(mx.random.normal((n_tok, hv))).astype(mx.bfloat16) * 0.5

    st_f32 = (mx.random.normal((b_slots, hv, dv, dk)) * 0.05).astype(mx.float32)
    codes_pool = scales_pool = ef_pool = state_pool = None
    if state_mode == "int8_blk32":
        codes_pool, scales_pool = quantize_gdn_state_blk32(st_f32)
    elif state_mode == "int8_ef4":
        codes_pool, scales_pool, ef_pool = quantize_gdn_state_ef4(st_f32)
    elif state_mode == "bf16":
        state_pool = st_f32.astype(mx.bfloat16)
    else:
        state_pool = st_f32

    slot_arr = mx.array(slot_ids, dtype=mx.int32)
    cu_arr, _, _ = _pack_varlen_meta(step_lens)

    y_v, st_v = gdn_delta_update_slot_indexed_varlen(
        q,
        k,
        v,
        g,
        beta,
        slot_arr,
        cu_arr,
        max_seq_len=max(step_lens),
        codes_pool=codes_pool,
        scales_pool=scales_pool,
        ef_pool=ef_pool,
        state_pool=state_pool,
        state_mode=state_mode,
        use_kernel=use_kernel,
        exact_order=(state_mode == "fp32"),
    )

    ref_y_parts: list[mx.array] = []
    ref_st_parts: list[Any] = []
    off = 0
    for sid, lr in zip(slot_ids, step_lens):
        sid_1 = mx.array([sid], dtype=mx.int32)
        if lr == 0:
            if state_mode in ("int8_blk32", "int8_ef4"):
                assert codes_pool is not None and scales_pool is not None
                pools = (codes_pool, scales_pool) if ef_pool is None else (codes_pool, scales_pool, ef_pool)
                ref_st_parts.append(tuple(mx.take(p, sid_1, axis=0) for p in pools))
            else:
                assert state_pool is not None
                ref_st_parts.append(mx.take(state_pool, sid_1, axis=0))
            continue
        y_r, st_r = gdn_delta_update_slot_indexed(
            q[off : off + lr][None],
            k[off : off + lr][None],
            v[off : off + lr][None],
            g[off : off + lr][None],
            beta[off : off + lr][None],
            sid_1,
            codes_pool=codes_pool,
            scales_pool=scales_pool,
            ef_pool=ef_pool,
            state_pool=state_pool,
            state_mode=state_mode,
            use_kernel=use_kernel,
            exact_order=(state_mode == "fp32"),
            chunkwise_wy="off",
            native_any_b=False,
        )
        ref_y_parts.append(y_r[0])
        ref_st_parts.append(st_r)
        off += lr

    ref_y = mx.concatenate(ref_y_parts, axis=0)
    mx.eval(y_v, ref_y)
    max_y_diff = float(mx.max(mx.abs(y_v.astype(mx.float32) - ref_y.astype(mx.float32))).item())
    assert max_y_diff < (1e-5 if state_mode == "fp32" else 2e-2)

    if isinstance(st_v, tuple):
        ref_tuple = tuple(mx.concatenate([p[i] for p in ref_st_parts], axis=0) for i in range(len(st_v)))
        if state_mode == "int8_ef4":
            from fast_shared.gdn_kernels import dequantize_gdn_state_ef4

            for i in range(2):
                mx.eval(st_v[i], ref_tuple[i])
                diff_p = float(mx.max(mx.abs(st_v[i].astype(mx.float32) - ref_tuple[i].astype(mx.float32))).item())
                assert diff_p <= 1.0
            dq_v = dequantize_gdn_state_ef4(*st_v)
            dq_r = dequantize_gdn_state_ef4(*ref_tuple)
            mx.eval(dq_v, dq_r)
            assert float(mx.max(mx.abs(dq_v - dq_r)).item()) < 1e-3
        else:
            for i in range(len(st_v)):
                mx.eval(st_v[i], ref_tuple[i])
                diff_p = float(mx.max(mx.abs(st_v[i].astype(mx.float32) - ref_tuple[i].astype(mx.float32))).item())
                assert diff_p == 0.0 if state_mode == "int8_blk32" and not use_kernel else diff_p <= 1.0
    else:
        ref_st = mx.concatenate(ref_st_parts, axis=0)
        mx.eval(st_v, ref_st)
        tol = 1e-5 if state_mode == "fp32" else 2e-2
        assert float(mx.max(mx.abs(st_v.astype(mx.float32) - ref_st.astype(mx.float32))).item()) < tol


@pytest.mark.parametrize("gdn_mode", ["fp32", "bf16"])
def test_forward_hidden_rolling_varlen_matches_t1_fallback_and_metal(
    gdn_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full 4-layer hybrid model (3 GDN + 1 Full-Attn): varlen matches T=1 on both fallback & Metal paths."""
    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=303)
    model = FastQwen3Model(cfg, weights)

    b_slots = 6
    cap = 64
    active_slots = [4, 1, 5, 2]
    prompts = [
        [10, 20, 30, 40],
        [11, 21, 31, 41, 51, 61],
        [12, 22, 32],
        [13, 23, 33, 43, 53],
    ]

    # 1) Heterogeneous spans with matched non-Metal exact path (0-to-2 BF16 ULP)
    monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", "0")
    c_ref = RollingHybridCache(model, b_slots=b_slots, cap=cap, gdn_state_mode=gdn_mode)
    c_var = RollingHybridCache(model, b_slots=b_slots, cap=cap, gdn_state_mode=gdn_mode)
    c_ref.prefill_slots(active_slots, prompts)
    c_var.prefill_slots(active_slots, prompts)
    mx.eval(*c_ref.state_arrays(), *c_var.state_arrays())

    slot_spans = [[70], [71, 72, 73, 74], [80, 81], [90, 91, 92, 93, 94, 95]]
    step_lens = [len(sp) for sp in slot_spans]
    start_pos = [c_var.slot_pos[s] for s in active_slots]
    flat_toks = [t for sp in slot_spans for t in sp]

    ref_h_last: list[mx.array] = []
    for s, sp in zip(active_slots, slot_spans):
        h_s = None
        for tok in sp:
            p = c_ref.slot_pos[s]
            vl = c_ref.slot_valid_len[s] + 1
            c_ref.slot_pos[s] = p + 1
            c_ref.slot_valid_len[s] = vl
            sh = forward_hidden_rolling(
                model, c_ref, mx.array([[tok]], dtype=mx.int32), [s], [p], [vl], max_valid=vl, exact_order=True
            )
            h_s = sh[0, 0]
        assert h_s is not None
        ref_h_last.append(h_s)
    ref_h = mx.stack(ref_h_last, axis=0)

    for s, lr in zip(active_slots, step_lens):
        c_var.slot_pos[s] += lr
        c_var.slot_valid_len[s] += lr
    var_h = forward_hidden_rolling_varlen(
        model,
        c_var,
        flat_toks,
        active_slots,
        step_lens,
        start_pos,
        max_valid=max(c_var.slot_valid_len[s] for s in active_slots),
        exact_order=True,
    )
    mx.eval(ref_h, var_h, *c_ref.state_arrays(), *c_var.state_arrays())
    assert not bool(mx.any(mx.isnan(var_h)).item())
    diff_h = float(mx.max(mx.abs(var_h.astype(mx.float32) - ref_h.astype(mx.float32))).item())
    assert diff_h <= 2e-2, f"varlen fallback vs T=1 hidden diff too large: {diff_h}"

    # Verify untouched slots (0 and 3) remain zero and active KV/GDN match closely
    for l_idx, (e_ref, e_var) in enumerate(zip(c_ref.layer_caches, c_var.layer_caches)):
        if hasattr(e_ref, "k_buf"):
            for s in active_slots:
                vl = c_var.slot_valid_len[s]
                dk = float(
                    mx.max(mx.abs(e_var.k_buf[s, :vl].astype(mx.float32) - e_ref.k_buf[s, :vl].astype(mx.float32))).item()
                )
                dv = float(
                    mx.max(mx.abs(e_var.v_buf[s, :vl].astype(mx.float32) - e_ref.v_buf[s, :vl].astype(mx.float32))).item()
                )
                assert dk <= 2e-2 and dv <= 2e-2, f"L{l_idx} slot {s} KV mismatch dk={dk}, dv={dv}"
            assert float(mx.max(mx.abs(e_var.k_buf[0])).item()) == 0.0
            assert float(mx.max(mx.abs(e_var.k_buf[3])).item()) == 0.0
        else:
            for s in active_slots:
                dc = float(
                    mx.max(mx.abs(e_var.conv_state[s].astype(mx.float32) - e_ref.conv_state[s].astype(mx.float32))).item()
                )
                assert dc <= 2e-2, f"L{l_idx} slot {s} conv_state mismatch {dc}"

    # 2) Matched Metal GPU B=4 path (both arms take fused slot-indexed Metal GDN!) -> <= 2 BF16 ULP
    if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu:
        monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", "1")
        cm_ref = RollingHybridCache(model, b_slots=b_slots, cap=cap, gdn_state_mode=gdn_mode)
        cm_var = RollingHybridCache(model, b_slots=b_slots, cap=cap, gdn_state_mode=gdn_mode)
        cm_ref.prefill_slots(active_slots, prompts)
        cm_var.prefill_slots(active_slots, prompts)
        mx.eval(*cm_ref.state_arrays(), *cm_var.state_arrays())

        eq_spans = [[70, 71, 72, 73], [74, 75, 76, 77], [80, 81, 82, 83], [90, 91, 92, 93]]
        for j in range(4):
            toks_j = [eq_spans[r][j] for r in range(4)]
            pos_j = [cm_ref.slot_pos[s] for s in active_slots]
            vl_j = [cm_ref.slot_valid_len[s] + 1 for s in active_slots]
            for s, p, v in zip(active_slots, pos_j, vl_j):
                cm_ref.slot_pos[s] = p + 1
                cm_ref.slot_valid_len[s] = v
            sh_m = forward_hidden_rolling(
                model, cm_ref, mx.array(toks_j, dtype=mx.int32)[:, None], active_slots, pos_j, vl_j, max_valid=max(vl_j)
            )
        ref_m = sh_m[:, 0, :]

        pos_v0 = [cm_var.slot_pos[s] for s in active_slots]
        for s in active_slots:
            cm_var.slot_pos[s] += 4
            cm_var.slot_valid_len[s] += 4
        var_m = forward_hidden_rolling_varlen(
            model,
            cm_var,
            [t for sp in eq_spans for t in sp],
            active_slots,
            [4, 4, 4, 4],
            pos_v0,
            max_valid=max(cm_var.slot_valid_len[s] for s in active_slots),
        )
        mx.eval(ref_m, var_m)
        diff_m = float(mx.max(mx.abs(var_m.astype(mx.float32) - ref_m.astype(mx.float32))).item())
        # In fp32 state mode, varlen matches T=1 within 2 BF16 ULP (<= 0.02); in bf16 state mode,
        # varlen accumulates 4 steps in FP32 registers (avoiding 3 intermediate BF16 roundings).
        tol_m = 2e-2 if gdn_mode == "fp32" else 8e-2
        assert diff_m <= tol_m, f"Metal B=4 varlen vs T=1 diff too large ({gdn_mode}): {diff_m}"


def test_forward_hidden_rolling_varlen_shared_prefix_hydragen_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify packed-varlen works cleanly with shared-prefix Hydragen (`_shared_len > 0`)."""
    monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", "0")
    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=314)
    model = FastQwen3Model(cfg, weights)

    shared_prompt = [5, 6, 7, 8, 9, 10]
    shared_cache = model.make_cache(kv_step=32, gdn_state_mode="fp32")
    model.forward_hidden(mx.array([shared_prompt], dtype=mx.int32), shared_cache)
    mx.eval(*[arr for c in shared_cache for arr in (
        ([c.conv_state, c._rec_state] if hasattr(c, "conv_state") else [c.keys, c.values])
    ) if arr is not None])

    c_ref = RollingHybridCache(
        model, b_slots=3, cap=64, gdn_state_mode="fp32", shared_prefix_cache=shared_cache
    )
    c_var = RollingHybridCache(
        model, b_slots=3, cap=64, gdn_state_mode="fp32", shared_prefix_cache=shared_cache
    )
    prompts = [shared_prompt + [20, 21], shared_prompt + [30, 31, 32], shared_prompt + [40]]
    c_ref.prefill_slots([0, 1, 2], prompts, start_positions=[len(shared_prompt)] * 3)
    c_var.prefill_slots([0, 1, 2], prompts, start_positions=[len(shared_prompt)] * 3)
    mx.eval(*c_ref.state_arrays(), *c_var.state_arrays())

    spans = [[60, 61, 62], [70], [80, 81, 82, 83, 84]]
    ref_h_last: list[mx.array] = []
    for s, sp in enumerate(spans):
        h_s = None
        for tok in sp:
            p = c_ref.slot_pos[s]
            vl = c_ref.slot_valid_len[s] + 1
            c_ref.slot_pos[s] = p + 1
            c_ref.slot_valid_len[s] = vl
            sh = forward_hidden_rolling(
                model, c_ref, mx.array([[tok]], dtype=mx.int32), [s], [p], [vl], max_valid=vl, exact_order=True
            )
            h_s = sh[0, 0]
        assert h_s is not None
        ref_h_last.append(h_s)
    ref_h = mx.stack(ref_h_last, axis=0)

    start_pos = [c_var.slot_pos[s] for s in range(3)]
    step_lens = [len(sp) for sp in spans]
    for s, lr in enumerate(step_lens):
        c_var.slot_pos[s] += lr
        c_var.slot_valid_len[s] += lr
    var_h = forward_hidden_rolling_varlen(
        model,
        c_var,
        [t for sp in spans for t in sp],
        [0, 1, 2],
        step_lens,
        start_pos,
        max_valid=max(c_var.slot_valid_len),
        exact_order=True,
    )
    mx.eval(ref_h, var_h)
    assert not bool(mx.any(mx.isnan(var_h)).item())
    diff_h = float(mx.max(mx.abs(var_h.astype(mx.float32) - ref_h.astype(mx.float32))).item())
    assert diff_h <= 2e-2, f"Hydragen shared-prefix varlen diff too large: {diff_h}"


def test_forward_hidden_rolling_varlen_placement_sparse_zero_leak() -> None:
    """When Metal placement-sparse KV is supported, varlen maps exact per-slot spans and leaks 0 pages."""
    caps = probe_sparse_kv_capabilities()
    if not (caps.available and caps.supports_placement_sparse):
        pytest.skip(f"placement-sparse KV unavailable: {caps.reason}")

    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=319)
    model = FastQwen3Model(cfg, weights)
    c_dense = RollingHybridCache(model, b_slots=4, cap=128, gdn_state_mode="fp32", use_placement_sparse=False)
    c_sparse = RollingHybridCache(model, b_slots=4, cap=128, gdn_state_mode="fp32", use_placement_sparse=True)
    try:
        active = [0, 2, 3]
        prompts = [[10, 11, 12], [20, 21, 22, 23, 24], [30, 31]]
        c_dense.prefill_slots(active, prompts)
        c_sparse.prefill_slots(active, prompts)
        mx.eval(*c_dense.state_arrays(), *c_sparse.state_arrays())

        spans = [[50, 51, 52], [60], [70, 71, 72, 73, 74]]
        lens = [len(sp) for sp in spans]
        pos0 = [c_sparse.slot_pos[s] for s in active]
        flat = [t for sp in spans for t in sp]
        for s, lr in zip(active, lens):
            c_dense.slot_pos[s] += lr
            c_dense.slot_valid_len[s] += lr
            c_sparse.slot_pos[s] += lr
            c_sparse.slot_valid_len[s] += lr

        hd = forward_hidden_rolling_varlen(
            model, c_dense, flat, active, lens, pos0, max_valid=max(c_dense.slot_valid_len[s] for s in active)
        )
        hs = forward_hidden_rolling_varlen(
            model, c_sparse, flat, active, lens, pos0, max_valid=max(c_sparse.slot_valid_len[s] for s in active)
        )
        mx.eval(hd, hs)
        assert float(mx.max(mx.abs(hd.astype(mx.float32) - hs.astype(mx.float32))).item()) <= 2e-2
        stats_before = c_sparse.sparse_kv_stats()
        assert stats_before is not None
        assert int(stats_before["pool"]["allocated_phys_pages"]) > 0
        assert int(stats_before["physical_mapped_bytes"]) > 0
        c_sparse.reset_slots(active)
        stats_after = c_sparse.sparse_kv_stats()
        assert stats_after is not None
        assert int(stats_after["pool"]["allocated_phys_pages"]) == 0
        assert int(stats_after["physical_mapped_bytes"]) == 0
    finally:
        c_dense.close()
        c_sparse.close()


class _FakeMatcher:
    """Deterministic matcher injecting heterogeneous mid_ff spans per step to test exact FF coalescing."""

    def __init__(self, ff_schedule: list[list[int]], stop_after_steps: int) -> None:
        self._sched = [list(x) for x in ff_schedule]
        self._stop_after = int(stop_after_steps)
        self._step = 0
        self._consumed: list[int] = []
        self._pending_ff: list[int] = []
        self._stopped = False

    def consume_token(self, tid: int) -> bool:
        self._consumed.append(int(tid))
        if self._step < len(self._sched):
            self._pending_ff = list(self._sched[self._step])
        else:
            self._pending_ff = []
        self._step += 1
        if self._step >= self._stop_after and not self._pending_ff:
            self._stopped = True
        return True

    def consume_tokens(self, tids: list[int]) -> bool:
        self._consumed.extend(int(t) for t in tids)
        self._pending_ff = []
        if self._step >= self._stop_after:
            self._stopped = True
        return True

    def compute_ff_tokens(self) -> list[int]:
        return list(self._pending_ff)

    def is_stopped(self) -> bool:
        return self._stopped

    def is_accepting(self) -> bool:
        return self._stopped


class _FakeGrammar:
    def __init__(self, ff_schedule: list[list[int]], stop_after_steps: int) -> None:
        self._sched = ff_schedule
        self._stop_after = stop_after_steps
        self.upfront_ff: list[int] = []
        self.ltok = None

    def new_matcher(self) -> _FakeMatcher:
        return _FakeMatcher(self._sched, self._stop_after)


def test_run_qwen3_decode_rolling_ff_coalesce_exact_parity_and_step_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end rolling decode: coalesced varlen produces 100% identical outputs with far fewer llm_steps."""
    monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", "0")
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=404)
    model = FastQwen3Model(cfg, weights)

    prompts = [[10 + i, 20 + i, 30 + i, 40 + (i % 3)] for i in range(8)]
    schedules = [
        [[50, 51, 52], [], [53, 54, 55, 56], []],
        [[], [60], [], [61, 62]],
        [[70, 71, 72, 73, 74, 75, 76, 77, 78], [], [79], []],
        [[80, 81], [82, 83, 84], [], []],
        [[], [], [90, 91, 92, 93], [94]],
        [[100, 101, 102, 103, 104], [], [], [105, 106]],
        [[], [110, 111], [112], []],
        [[120], [121, 122, 123], [124, 125], []],
    ]
    grammars = [_FakeGrammar(sc, stop_after_steps=len(sc)) for sc in schedules]

    # Deterministic selector driven by real model.lm_head argmax over non-stop band [15..45]
    # (verifies real hidden-state parity, not a fragile rounding boundary!)
    def select_tokens_fn(
        h_2d: mx.array,
        need_rows: list[int],
        b_act: int,
        **kwargs: Any,
    ) -> tuple[dict[int, int], dict[int, dict[str, float] | None], int]:
        tids: dict[int, int] = {}
        tels: dict[int, dict[str, float] | None] = {}
        if need_rows:
            logits = mx.matmul(h_2d, model.embed_tokens.weight.T)
            l_np = np.asarray(logits.astype(mx.float32))
            for r in need_rows:
                tids[r] = 15 + int(np.argmax(l_np[r, 15:45]))
                tels[r] = None
        return tids, tels, 0

    def finalize_item_fn(**kwargs: Any) -> dict[str, Any]:
        return {
            "answer_ids": list(kwargs["answer_ids"]),
            "hit_max_tokens": bool(kwargs["hit_max_tokens"]),
        }

    base_items, base_stats = run_qwen3_decode_rolling(
        model,
        tok,
        prompts,
        grammars,
        [None] * len(prompts),
        finalize_item_fn,
        select_tokens_fn,
        B_slots=4,
        Cap=64,
        max_tokens=64,
        gdn_state_mode="fp32",
        tail_ff_max_b=0,
        b1_mtp_handoff=False,
        ff_coalesce_max_tokens=1,
    )
    coal_items, coal_stats = run_qwen3_decode_rolling(
        model,
        tok,
        prompts,
        grammars,
        [None] * len(prompts),
        finalize_item_fn,
        select_tokens_fn,
        B_slots=4,
        Cap=64,
        max_tokens=64,
        gdn_state_mode="fp32",
        tail_ff_max_b=0,
        b1_mtp_handoff=False,
        ff_coalesce_max_tokens=16,
    )
    budg_items, budg_stats = run_qwen3_decode_rolling(
        model,
        tok,
        prompts,
        grammars,
        [None] * len(prompts),
        finalize_item_fn,
        select_tokens_fn,
        B_slots=4,
        Cap=64,
        max_tokens=64,
        gdn_state_mode="fp32",
        tail_ff_max_b=0,
        b1_mtp_handoff=False,
        ff_coalesce_max_tokens=16,
        ff_coalesce_token_budget=7,
    )

    assert base_items == coal_items
    assert base_items == budg_items
    assert base_stats["ff_coalesced_steps"] == 0
    assert base_stats["ff_coalesced_tokens"] == 0
    assert coal_stats["ff_coalesced_steps"] > 0
    assert coal_stats["ff_coalesced_tokens"] > 0
    assert coal_stats["llm_steps"] < base_stats["llm_steps"]
    assert budg_stats["llm_steps"] < base_stats["llm_steps"]

    monkeypatch.setenv("FAST_QWEN3_ROLLING_FF_COALESCE_MAX", "1")
    env_items, env_stats = run_qwen3_decode_rolling(
        model,
        tok,
        prompts[:2],
        grammars[:2],
        [None, None],
        finalize_item_fn,
        select_tokens_fn,
        B_slots=2,
        Cap=64,
        max_tokens=64,
        gdn_state_mode="fp32",
        tail_ff_max_b=0,
        b1_mtp_handoff=False,
    )
    assert env_stats["ff_coalesced_steps"] == 0
    assert len(env_items) == 2

    with pytest.raises(ValueError, match="ff_coalesce_max_tokens"):
        run_qwen3_decode_rolling(
            model, tok, prompts[:1], grammars[:1], [None],
            finalize_item_fn, select_tokens_fn, ff_coalesce_max_tokens=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="ff_coalesce_token_budget"):
        run_qwen3_decode_rolling(
            model, tok, prompts[:1], grammars[:1], [None],
            finalize_item_fn, select_tokens_fn, ff_coalesce_token_budget=False,  # type: ignore[arg-type]
        )


def test_run_qwen3_decode_rolling_ff_coalesce_real_llguidance_and_cap_guard(tmp_path: Path) -> None:
    """Real GrammarHelper JSON schema (both separators) + exact eff_cap overflow guard."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=505)
    model = FastQwen3Model(cfg, weights)

    schema = {
        "type": "object",
        "properties": {
            "alpha_field": {"type": "integer", "enum": [1, 2]},
            "beta_field": {"type": "string", "enum": ["ok", "no"]},
            "gamma_field": {"type": "boolean"},
        },
        "required": ["alpha_field", "beta_field", "gamma_field"],
        "additionalProperties": False,
    }
    gh_spaced = GrammarHelper(tok, schema, separators=(", ", ": "), whitespace_flexible=None)

    def select_grammar_token(
        h_2d: mx.array,
        need_rows: list[int],
        b_act: int,
        *,
        matchers: list[Any],
        grammars: list[Any],
        **kwargs: Any,
    ) -> tuple[dict[int, int], dict[int, dict[str, float] | None], int]:
        tids: dict[int, int] = {}
        tels: dict[int, dict[str, float] | None] = {}
        for r in need_rows:
            mask = grammars[r].active_valid_mask(matchers[r])
            allowed = np.flatnonzero(mask)
            assert len(allowed) > 0
            tids[r] = int(allowed[0])
            tels[r] = None
        return tids, tels, 0

    def finalize_item_fn(**kwargs: Any) -> dict[str, Any]:
        return {
            "text": tok.decode(kwargs["answer_ids"], skip_special_tokens=False),
            "answer_ids": list(kwargs["answer_ids"]),
        }

    prompts = [[10, 11, 12], [10, 11, 12, 13], [10, 11], [10, 11, 12, 13, 14]]
    base_items, base_stats = run_qwen3_decode_rolling(
        model,
        tok,
        prompts,
        [gh_spaced] * 4,
        [schema] * 4,
        finalize_item_fn,
        select_grammar_token,
        B_slots=4,
        Cap=128,
        max_tokens=64,
        gdn_state_mode="fp32",
        tail_ff_max_b=0,
        b1_mtp_handoff=False,
        ff_coalesce_max_tokens=1,
    )
    coal_items, coal_stats = run_qwen3_decode_rolling(
        model,
        tok,
        prompts,
        [gh_spaced] * 4,
        [schema] * 4,
        finalize_item_fn,
        select_grammar_token,
        B_slots=4,
        Cap=128,
        max_tokens=64,
        gdn_state_mode="fp32",
        tail_ff_max_b=0,
        b1_mtp_handoff=False,
        ff_coalesce_max_tokens=16,
    )
    assert coal_items == base_items
    assert coal_stats["ff_coalesced_steps"] > 0
    assert coal_stats["llm_steps"] < base_stats["llm_steps"]
    for it in coal_items:
        assert '"alpha_field": ' in it["text"]
        assert ', "beta_field": ' in it["text"]

    # Exact Cap overflow guard: prompt(3) + upfront_ff + mid_ff exceeding tight Cap must raise ValueError cleanly!
    tight_cap = len(prompts[0]) + len(gh_spaced.upfront_ff) + 2
    with pytest.raises(ValueError, match="exceeds Cap="):
        run_qwen3_decode_rolling(
            model,
            tok,
            [prompts[0]],
            [gh_spaced],
            [schema],
            finalize_item_fn,
            select_grammar_token,
            B_slots=1,
            Cap=tight_cap,
            max_tokens=64,
            gdn_state_mode="fp32",
            tail_ff_max_b=0,
            b1_mtp_handoff=False,
            ff_coalesce_max_tokens=16,
        )


@pytest.mark.parametrize("gdn_mode", ["int8_blk32", "int8_ef4"])
def test_forward_hidden_rolling_varlen_int8_gdn_modes_and_budget_below_b(
    gdn_mode: str, tmp_path: Path
) -> None:
    """Verify production int8_blk32 / int8_ef4 GDN modes work end-to-end on varlen & budget < B_slots."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=606)
    model = FastQwen3Model(cfg, weights)

    c_var = RollingHybridCache(model, b_slots=4, cap=64, gdn_state_mode=gdn_mode)
    active = [3, 0, 2]
    prompts = [[10, 11, 12], [20, 21, 22, 23], [30, 31]]
    c_var.prefill_slots(active, prompts)
    pos0 = [c_var.slot_pos[s] for s in active]
    spans = [[40], [50, 51, 52, 53], [60, 61]]
    lens = [len(sp) for sp in spans]
    for s, lr in zip(active, lens):
        c_var.slot_pos[s] += lr
        c_var.slot_valid_len[s] += lr
    h_out = forward_hidden_rolling_varlen(
        model,
        c_var,
        [t for sp in spans for t in sp],
        active,
        lens,
        pos0,
        max_valid=max(c_var.slot_valid_len[s] for s in active),
    )
    mx.eval(h_out, *c_var.state_arrays())
    assert h_out.shape == (3, cfg.hidden_size)
    assert not bool(mx.any(mx.isnan(h_out)).item())

    # End-to-end with budget < B_slots (gracefully falls back to T=1 without infinite loop)
    grammars = [_FakeGrammar([[50, 51, 52], []], stop_after_steps=2) for _ in range(4)]

    def select_const(h_2d: mx.array, need_rows: list[int], b_act: int, **kw: Any):
        return ({r: 20 for r in need_rows}, {r: None for r in need_rows}, 0)

    def fin(**kw: Any):
        return list(kw["answer_ids"])

    items_b2, st_b2 = run_qwen3_decode_rolling(
        model,
        tok,
        [[10, 11, 12]] * 4,
        grammars,
        [None] * 4,
        fin,
        select_const,
        B_slots=4,
        Cap=64,
        max_tokens=32,
        gdn_state_mode=gdn_mode,
        tail_ff_max_b=0,
        b1_mtp_handoff=False,
        ff_coalesce_max_tokens=16,
        ff_coalesce_token_budget=2,
    )
    assert len(items_b2) == 4
    assert st_b2["ff_coalesced_steps"] == 0


def test_varlen_edge_cases_empty_fp16_mixed_dtype_and_preconditions() -> None:
    """Verify b_act==0, n_tok==0 normalization, fp16 qkv vs bf16 conv_pool, and direct-caller guards."""
    hk, hv, dk, dv = 2, 4, 128, 128
    conv_dim = (2 * hk + hv) * dk
    conv_pool_bf16 = mx.zeros((4, 3, conv_dim), dtype=mx.bfloat16)
    cw_fp16 = mx.zeros((conv_dim, 4), dtype=mx.float16)
    A_log = mx.zeros((hv,), dtype=mx.float32)
    dt_bias = mx.zeros((hv,), dtype=mx.float32)

    # 1) b_act == 0 & n_tok == 0 on fused_gdn_pre_recurrence_varlen and gdn_delta_update_slot_indexed_varlen
    empty_pre = fused_gdn_pre_recurrence_varlen(
        mx.zeros((0, conv_dim), dtype=mx.bfloat16),
        conv_pool_bf16,
        mx.zeros((0,), dtype=mx.int32),
        mx.zeros((1,), dtype=mx.int32),
        mx.zeros((0,), dtype=mx.int32),
        mx.zeros((0,), dtype=mx.int32),
        cw_fp16.astype(mx.bfloat16),
        mx.zeros((0, hv), dtype=mx.bfloat16),
        mx.zeros((0, hv), dtype=mx.bfloat16),
        A_log,
        dt_bias,
        hk=hk,
        hv=hv,
        head_dim=dk,
        inv_scale=dk**-0.5,
        rms_eps=1e-6,
    )
    assert empty_pre[0].shape == (0, hk, dk) and empty_pre[5].shape == (0, 3, conv_dim)

    st_f32 = mx.ones((4, hv, dv, dk), dtype=mx.float32)
    y0, st0 = gdn_delta_update_slot_indexed_varlen(
        mx.zeros((0, hk, dk), dtype=mx.bfloat16),
        mx.zeros((0, hk, dk), dtype=mx.bfloat16),
        mx.zeros((0, hv, dv), dtype=mx.bfloat16),
        mx.zeros((0, hv), dtype=mx.float32),
        mx.zeros((0, hv), dtype=mx.bfloat16),
        mx.array([0, 2], dtype=mx.int32),
        mx.array([0, 0, 0], dtype=mx.int32),
        max_seq_len=0,
        state_pool=st_f32,
        state_mode="bf16",
        use_kernel=False,
    )
    assert y0.shape == (0, hv, dv)
    assert isinstance(st0, mx.array) and st0.dtype == mx.bfloat16 and st0.shape == (2, hv, dv, dk)

    # 2) fp16 qkv against bf16 conv_pool on Metal GPU must compile & run cleanly
    if mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu:
        cu_fp16, tr_fp16, to_fp16 = _pack_varlen_meta([1, 2])
        out_fp16 = fused_gdn_pre_recurrence_varlen(
            mx.ones((3, conv_dim), dtype=mx.float16) * 0.1,
            conv_pool_bf16,
            mx.array([0, 1], dtype=mx.int32),
            cu_fp16,
            tr_fp16,
            to_fp16,
            cw_fp16,
            mx.zeros((3, hv), dtype=mx.float16),
            mx.zeros((3, hv), dtype=mx.float16),
            A_log,
            dt_bias,
            hk=hk,
            hv=hv,
            head_dim=dk,
            inv_scale=dk**-0.5,
            rms_eps=1e-6,
            use_kernel=True,
            all_nonempty=True,
        )
        mx.eval(*out_fp16)
        assert out_fp16[0].dtype == mx.float16 and out_fp16[5].dtype == mx.float16

    # 3) Direct-caller precondition guards on forward_hidden_rolling_varlen
    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=707)
    model = FastQwen3Model(cfg, weights)
    shared_cache = model.make_cache(kv_step=32, gdn_state_mode="fp32")
    model.forward_hidden(mx.array([[5, 6, 7, 8]], dtype=mx.int32), shared_cache)
    c_guard = RollingHybridCache(
        model, b_slots=3, cap=16, gdn_state_mode="fp32", shared_prefix_cache=shared_cache
    )
    # b_act == 0 returns empty (0, H)
    assert forward_hidden_rolling_varlen(model, c_guard, [], [], [], []).shape == (0, cfg.hidden_size)
    # Duplicate slot_ids rejected
    with pytest.raises(ValueError, match="unique"):
        forward_hidden_rolling_varlen(model, c_guard, [10, 11], [1, 1], [1, 1], [4, 4])
    # Out-of-bounds slot_id rejected
    with pytest.raises(ValueError, match="out of bounds"):
        forward_hidden_rolling_varlen(model, c_guard, [10], [3], [1], [4])
    # start_positions < shared_prefix_len rejected
    with pytest.raises(ValueError, match="shared_prefix_len"):
        forward_hidden_rolling_varlen(model, c_guard, [10], [0], [1], [2])
    # p0 + lr > cap rejected
    with pytest.raises(ValueError, match="exceeds Cap"):
        forward_hidden_rolling_varlen(model, c_guard, [10, 11, 12], [0], [3], [14])
    # max_valid < max required valid length rejected
    with pytest.raises(ValueError, match="max required valid length"):
        forward_hidden_rolling_varlen(model, c_guard, [10, 11], [0], [2], [4], max_valid=5)


def test_default_ff_coalesce_max_32_span_gt_16_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify default k_max=32 drains a >16-token forced span in one coalesced step with exact T=1 parity."""
    import fast_qwen3.rolling as rq_mod

    monkeypatch.delenv("FAST_QWEN3_ROLLING_FF_COALESCE_MAX", raising=False)
    monkeypatch.delenv("FAST_QWEN3_ROLLING_FF_COALESCE_BUDGET", raising=False)
    assert rq_mod._DEFAULT_ROLLING_FF_COALESCE_MAX == 32
    assert rq_mod._resolve_rolling_ff_coalesce_max(None) == 32

    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=808)
    model = FastQwen3Model(cfg, weights)
    tok = _make_tiny_byte_tokenizer(tmp_path)
    prompts = [[10, 11, 12], [13, 14, 15]]
    long_span = list(range(40, 60))  # 20 forced tokens (> 16, <= 32)

    def make_grams() -> list[_FakeGrammar]:
        return [
            _FakeGrammar([long_span, []], stop_after_steps=2),
            _FakeGrammar([[70, 71], []], stop_after_steps=2),
        ]

    def select_greedy(h_2d: mx.array, need_rows: list[int], b_act: int, **kw: Any):
        logits = mx.matmul(h_2d.astype(mx.float32), model.embed_tokens.weight.astype(mx.float32).T)
        picks = {}
        for r in need_rows:
            row_l = logits[r]
            # Restrict to non-EOS content tokens [20..300)
            tid = 20 + int(mx.argmax(row_l[20:300]).item())
            picks[r] = tid
        return (picks, {r: None for r in need_rows}, 0)

    def fin(**kw: Any):
        return list(kw["answer_ids"])

    items_t1, st_t1 = run_qwen3_decode_rolling(
        model,
        tok,
        prompts,
        make_grams(),
        [None, None],
        fin,
        select_greedy,
        B_slots=2,
        Cap=64,
        max_tokens=48,
        gdn_state_mode="fp32",
        tail_ff_max_b=0,
        b1_mtp_handoff=False,
        ff_coalesce_max_tokens=1,
    )
    items_def, st_def = run_qwen3_decode_rolling(
        model,
        tok,
        prompts,
        make_grams(),
        [None, None],
        fin,
        select_greedy,
        B_slots=2,
        Cap=64,
        max_tokens=48,
        gdn_state_mode="fp32",
        tail_ff_max_b=0,
        b1_mtp_handoff=False,
    )
    assert items_def == items_t1
    assert st_def["ff_coalesced_steps"] == 1
    assert st_def["ff_coalesced_tokens"] == 22  # 20 + 2 drained in one pass (> 16 per slot!)
    assert st_def["llm_steps"] < st_t1["llm_steps"] - 15
