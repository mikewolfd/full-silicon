"""Pure-CPU tests for `fs-mduc` Part B (`fast-qwen3` rolling LCP + PrefixTree + `refill_min`) & `fs-8ik9` Part A (`SparseMoeBlock`)."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

import fast_qwen3.model as q3_model_mod
from fast_qwen3 import FastQwen3Engine, FastQwen3Model, Qwen3Config
from fast_qwen3.model import SparseMoeBlock, exact_gdn_order, exact_verify_context
from fast_qwen3.rolling import RollingHybridCache, run_qwen3_decode_rolling

from test_fast_qwen3_rolling_cpu import (
    _make_synthetic_qwen3_weights,
    _make_tiny_byte_tokenizer,
    _small_dense_cfg,
)


@pytest.fixture(autouse=True)
def _cpu_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.random.seed(19)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _small_moe_cfg(
    *,
    hidden_size: int = 128,
    num_experts: int = 16,
    num_experts_per_tok: int = 4,
    moe_intermediate_size: int = 64,
    shared_expert_intermediate_size: int = 64,
) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=hidden_size,
        intermediate_size=moe_intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        vocab_size=320,
        tie_word_embeddings=True,
        full_attention_interval=2,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        mtp_num_hidden_layers=0,
    )


def _make_moe_weights(
    cfg: Qwen3Config,
    *,
    prefix: str = "model.layers.0.mlp",
    layout: str = "switch_quant",
    bits: int = 4,
    group_size: int = 64,
    scale_dtype: mx.Dtype = mx.bfloat16,
    seed: int = 31,
) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    e = cfg.num_experts
    h = cfg.hidden_size
    inter = cfg.moe_intermediate_size
    sh_inter = cfg.shared_expert_intermediate_size

    def _bf(shape: tuple[int, ...], std: float = 0.05) -> mx.array:
        return mx.array(rng.normal(0.0, std, size=shape).astype(np.float32), dtype=mx.bfloat16)

    w: dict[str, mx.array] = {
        f"{prefix}.gate.weight": _bf((e, h), 0.08),
        f"{prefix}.shared_expert_gate.weight": _bf((1, h), 0.08),
        f"{prefix}.shared_expert.gate_proj.weight": _bf((sh_inter, h), 0.05),
        f"{prefix}.shared_expert.up_proj.weight": _bf((sh_inter, h), 0.05),
        f"{prefix}.shared_expert.down_proj.weight": _bf((h, sh_inter), 0.05),
    }

    gw = _bf((e, inter, h), 0.05)
    uw = _bf((e, inter, h), 0.05)
    dw = _bf((e, h, inter), 0.05)
    sw_pfx = f"{prefix}.switch_mlp"

    if layout == "switch_quant":
        gq, gs, gb = mx.quantize(gw, group_size=group_size, bits=bits)
        uq, us, ub = mx.quantize(uw, group_size=group_size, bits=bits)
        dq, ds, db = mx.quantize(dw, group_size=group_size, bits=bits)
        w[f"{sw_pfx}.gate_proj.weight"] = gq
        w[f"{sw_pfx}.gate_proj.scales"] = gs.astype(scale_dtype)
        w[f"{sw_pfx}.gate_proj.biases"] = gb.astype(scale_dtype)
        w[f"{sw_pfx}.up_proj.weight"] = uq
        w[f"{sw_pfx}.up_proj.scales"] = us.astype(scale_dtype)
        w[f"{sw_pfx}.up_proj.biases"] = ub.astype(scale_dtype)
        w[f"{sw_pfx}.down_proj.weight"] = dq
        w[f"{sw_pfx}.down_proj.scales"] = ds.astype(scale_dtype)
        w[f"{sw_pfx}.down_proj.biases"] = db.astype(scale_dtype)
    elif layout == "switch_stacked_quant":
        gu = mx.concatenate([gw, uw], axis=1)
        guq, gus, gub = mx.quantize(gu, group_size=group_size, bits=bits)
        dq, ds, db = mx.quantize(dw, group_size=group_size, bits=bits)
        w[f"{sw_pfx}.gate_up_proj.weight"] = guq
        w[f"{sw_pfx}.gate_up_proj.scales"] = gus.astype(scale_dtype)
        w[f"{sw_pfx}.gate_up_proj.biases"] = gub.astype(scale_dtype)
        w[f"{sw_pfx}.down_proj.weight"] = dq
        w[f"{sw_pfx}.down_proj.scales"] = ds.astype(scale_dtype)
        w[f"{sw_pfx}.down_proj.biases"] = db.astype(scale_dtype)
    elif layout == "switch_bf16":
        w[f"{sw_pfx}.gate_proj.weight"] = gw
        w[f"{sw_pfx}.up_proj.weight"] = uw
        w[f"{sw_pfx}.down_proj.weight"] = dw
    elif layout == "hf_stacked":
        w[f"{prefix}.experts.gate_up_proj"] = mx.concatenate([gw, uw], axis=1)
        w[f"{prefix}.experts.down_proj"] = dw
    else:
        raise ValueError(f"Unknown layout={layout!r}")

    mx.eval(*w.values())
    return w


def test_qwen3_rolling_shared_lcp_without_system_prompt_and_chat_dicts_cpu(tmp_path: Path) -> None:
    """`fs-mduc` Part B: rolling detects shared LCP even when `system_prompt=None` or chat message dicts are passed."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=17), enable_fusion=True)
    eng = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=16, max_prefix_cache_entries=8)
    try:
        # 1. system_prompt=None with long shared instruction prefix (>= 32 tokens)
        shared_body = (
            "Extract invoice metadata strictly from the following filing record. "
            "Verify account code, entity name, fiscal period, and total amount carefully. "
        )
        prompts_no_sys = [f"{shared_body}Record #{i}: value={100 + i}" for i in range(6)]
        res_static = eng.generate_batch(
            prompts_no_sys,
            system_prompt=None,
            max_tokens=10,
            temperature=0.0,
            batch_size=4,
            rolling=False,
        )
        res_roll = eng.generate_batch(
            prompts_no_sys,
            system_prompt=None,
            max_tokens=10,
            temperature=0.0,
            batch_size=4,
            rolling=True,
        )
        assert res_roll.stats.get("rolling") is True
        assert int(res_roll.stats["lcp_tokens"]) >= 32
        assert [it.token_ids for it in res_roll.items] == [it.token_ids for it in res_static.items]

        # 2. Chat message dicts (previously forced sys_prefix_ids=[] -> lcp_tokens=0)
        chat_prompts = [
            [
                {"role": "system", "content": shared_body},
                {"role": "user", "content": f"Document {i}: amount {50 + i}"},
            ]
            for i in range(6)
        ]
        res_chat_static = eng.generate_batch(
            chat_prompts,
            max_tokens=10,
            temperature=0.0,
            batch_size=4,
            rolling=False,
        )
        res_chat_roll = eng.generate_batch(
            chat_prompts,
            max_tokens=10,
            temperature=0.0,
            batch_size=4,
            rolling=True,
        )
        assert res_chat_roll.stats.get("rolling") is True
        assert int(res_chat_roll.stats["lcp_tokens"]) >= 32
        assert [it.token_ids for it in res_chat_roll.items] == [it.token_ids for it in res_chat_static.items]
    finally:
        eng.close()


def test_qwen3_rolling_multichunk_prefix_tree_restore_and_deeper_tail_cpu(tmp_path: Path) -> None:
    """`fs-mduc` Part B: rolling pre-publishes/restores multi-chunk `PrefixTree` branches (including deeper than shared LCP)."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=29), enable_fusion=True)
    eng = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=32, max_prefix_cache_entries=8)
    try:
        assert eng.prefix_tree is not None
        # Two distinct templates > 256 tokens each (global batch LCP < 32, but each sub-group shares >= 256 tokens!)
        tpl_a = "ALPHA_LEDGER_HEADER " + ("alpha entry block detail line " * 14)
        tpl_b = "BETA_CUSTOMS_HEADER " + ("beta tariff code schedule row " * 14)
        mixed_prompts = [f"{tpl_a}id={i}" for i in range(3)] + [f"{tpl_b}id={i}" for i in range(3)]

        res_roll = eng.generate_batch(
            mixed_prompts,
            system_prompt=None,
            max_tokens=8,
            temperature=0.0,
            batch_size=4,
            rolling=True,
        )
        assert res_roll.stats.get("rolling") is True
        assert int(res_roll.stats["lcp_tokens"]) >= 256
        assert int(res_roll.stats["prefix_tree_reused_tokens"]) >= 256 * 6

        # Deeper PrefixTree branch than global shared_prefix_len (exercises restore_slot_from_hybrid_cache off > sh > 0)
        global_sys = "SHARED_PREFIX_HEADER " + ("common policy instruction clause " * 4)
        deep_tpl = "DEEP_DOC_BRANCH " + ("clause section subitem text " * 14)
        deep_prompts = [f"{deep_tpl}row={i}" for i in range(3)] + [f"SHORT_DIFF_DOC row={i}" for i in range(2)]
        res_deep_roll = eng.generate_batch(
            deep_prompts,
            system_prompt=global_sys,
            max_tokens=8,
            temperature=0.0,
            batch_size=4,
            rolling=True,
        )
        assert res_deep_roll.stats.get("rolling") is True
        assert int(res_deep_roll.stats["lcp_tokens"]) >= 256
        assert len(res_deep_roll.items) == len(deep_prompts)
    finally:
        eng.close()


def test_qwen3_rolling_refill_min_default_reduces_fragmented_refills_cpu(tmp_path: Path) -> None:
    """`fs-mduc` Part B: `refill_min` defaults to `max(1, B_slots // 4)`, cutting refill fragmentation vs `refill_min=1`."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=7), enable_fusion=True)
    eng = FastQwen3Engine(model=model, tokenizer=tok, warmup=False, prefix_cache_mb=0, max_prefix_cache_entries=0)
    try:
        # 16 docs across 8 slots, each admitted doc assigned a strictly staggered decode length
        stop_id = int(next(iter(tok.stop_token_ids)))
        prompts = [[10 + i, 20 + i, 30 + i, 40 + i] for i in range(16)]
        staggered_lens = [1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8]

        def _make_select():
            admitted_idx = 0

            def _sel(_h, need_rows, _row_count, **kw):
                nonlocal admitted_idx
                recents = kw["recent_tokens_by_row"]
                out_t: dict[int, int] = {}
                out_m: dict[int, dict[str, float] | None] = {}
                for r in need_rows:
                    cur = recents[r]
                    if not cur:
                        tgt = staggered_lens[admitted_idx % len(staggered_lens)]
                        admitted_idx += 1
                        out_t[r] = 60 + tgt
                    else:
                        tgt = cur[0] - 60
                        out_t[r] = stop_id if len(cur) >= tgt else 55
                    out_m[r] = None
                return out_t, out_m, 0

            return _sel

        items_default, stats_default = run_qwen3_decode_rolling(
            model,
            eng.tokenizer,
            prompts,
            [None] * 16,
            [None] * 16,
            eng._finalize_item,
            _make_select(),
            B_slots=8,
            Cap=64,
            max_tokens=16,
        )
        items_r1, stats_r1 = run_qwen3_decode_rolling(
            model,
            eng.tokenizer,
            prompts,
            [None] * 16,
            [None] * 16,
            eng._finalize_item,
            _make_select(),
            B_slots=8,
            Cap=64,
            max_tokens=16,
            refill_min=1,
        )
        assert stats_default["refill_min"] == 2  # max(1, 8 // 4)
        assert stats_r1["refill_min"] == 1
        assert stats_default["refills"] < stats_r1["refills"]
        assert len(items_default) == 16 and len(items_r1) == 16
    finally:
        eng.close()


@pytest.mark.parametrize(
    "layout,quant_bits,scale_dtype",
    [
        ("switch_quant", None, mx.bfloat16),
        ("switch_quant", None, mx.float16),
        ("switch_stacked_quant", None, mx.bfloat16),
        ("switch_bf16", None, mx.bfloat16),
        ("hf_stacked", 4, mx.bfloat16),
        ("hf_stacked", None, mx.bfloat16),
    ],
)
def test_sparse_moe_stacked_gate_up_no_old_refs_and_parity_cpu(
    layout: str,
    quant_bits: int | None,
    scale_dtype: mx.Dtype,
) -> None:
    """`fs-8ik9` Part A: `SparseMoeBlock` stacks `gate_up_w`, drops `gate_w`/`up_w`, normalizes FP16 scales, and matches BF16 reference."""
    cfg = _small_moe_cfg(hidden_size=128, num_experts=16, num_experts_per_tok=4, moe_intermediate_size=64)
    w = _make_moe_weights(cfg, layout=layout, scale_dtype=scale_dtype, seed=41)
    moe = SparseMoeBlock(cfg, w, "model.layers.0.mlp", quantize_bf16_bits=quant_bits)

    assert hasattr(moe, "gate_up_w")
    assert not hasattr(moe, "gate_w")
    assert not hasattr(moe, "up_w")
    assert not hasattr(moe, "gate_s")
    assert not hasattr(moe, "up_s")
    assert not hasattr(moe, "gate_b")
    assert not hasattr(moe, "up_b")
    assert moe.gate_up_w.shape[0] == cfg.num_experts
    assert moe.gate_up_w.shape[1] == 2 * cfg.moe_intermediate_size
    if moe.exp_quant:
        assert moe.gate_up_s.dtype == mx.bfloat16
        assert moe.down_s.dtype == mx.bfloat16
        if moe.gate_up_b is not None:
            assert moe.gate_up_b.dtype == mx.bfloat16
        if moe.down_b is not None:
            assert moe.down_b.dtype == mx.bfloat16

    # Compare B=1 (skip-sort m_tasks=4 < 64) and B=20 (sorted m_tasks=80 >= 64) row-by-row
    rng = np.random.default_rng(99)
    x_all = mx.array(rng.normal(0.0, 0.3, size=(20, cfg.hidden_size)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x_all)
    y_b20 = moe(x_all)
    y_b1_rows = mx.concatenate([moe(x_all[i : i + 1]) for i in range(20)], axis=0)
    mx.eval(y_b20, y_b1_rows)
    diff = float(mx.max(mx.abs(y_b20.astype(mx.float32) - y_b1_rows.astype(mx.float32))).item())
    assert diff <= 1e-3, f"layout={layout} B=20 vs B=1 max_abs_diff={diff}"


def test_sparse_moe_skip_sort_exact_and_metal_dispatch_gates_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Row 40 skip-sort (`m_tasks < 64` or `exact`), `num_experts` forwarding to `supports_moe_qmv_metal`, and `B=1` opt-in."""
    cfg = _small_moe_cfg(hidden_size=128, num_experts=32, num_experts_per_tok=8, moe_intermediate_size=64)
    w = _make_moe_weights(cfg, layout="switch_quant", bits=4, group_size=64, seed=55)
    moe = SparseMoeBlock(cfg, w, "model.layers.0.mlp")

    argsort_calls = 0
    orig_argsort = mx.argsort

    def spy_argsort(*args, **kwargs):
        nonlocal argsort_calls
        argsort_calls += 1
        return orig_argsort(*args, **kwargs)

    monkeypatch.setattr(mx, "argsort", spy_argsort)
    rng = np.random.default_rng(77)

    # 1. B=1 (m_tasks=8 < 64) & B=4 (m_tasks=32 < 64): MUST skip mx.argsort completely!
    x4 = mx.array(rng.normal(0.0, 0.25, size=(4, cfg.hidden_size)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x4)
    argsort_calls = 0
    _ = moe(x4[:1])
    _ = moe(x4)
    assert argsort_calls == 0

    # 2. B=12 (m_tasks=96 >= 64) under exact_gdn_order(True) / exact_verify_context(True): MUST skip mx.argsort!
    x12 = mx.array(rng.normal(0.0, 0.25, size=(12, cfg.hidden_size)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x12)
    argsort_calls = 0
    with exact_gdn_order(True):
        y_exact = moe(x12)
    with exact_verify_context(True):
        y_ev = moe(x12)
    mx.eval(y_exact, y_ev)
    assert argsort_calls == 0

    # 3. B=12 normal (CPU -> supports_moe_qmv_metal returns False): takes sorted gather_qmm path
    argsort_calls = 0
    y_sorted = moe(x12)
    mx.eval(y_sorted)
    assert argsort_calls == 2
    assert float(mx.max(mx.abs(y_sorted.astype(mx.float32) - y_exact.astype(mx.float32))).item()) <= 1e-3

    # 4. Spy supports_moe_qmv_metal + moe_qmv_uniform_switch_glu to verify Row 40 min_m=16 & num_experts forwarding
    seen_supports: list[dict[str, object]] = []
    seen_qmv_calls: list[dict[str, object]] = []

    def fake_supports(**kwargs) -> bool:
        seen_supports.append(dict(kwargs))
        return True

    def fake_qmv_uniform(x, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, experts, **kwargs):
        seen_qmv_calls.append(dict(kwargs))
        return mx.zeros((*experts.shape, int(x.shape[-1])), dtype=x.dtype)

    monkeypatch.setattr(q3_model_mod, "supports_moe_qmv_metal", fake_supports)
    monkeypatch.setattr(q3_model_mod, "moe_qmv_uniform_switch_glu", fake_qmv_uniform)
    monkeypatch.delenv("FAST_SILICON_DISABLE_MOE_QMV_METAL", raising=False)
    monkeypatch.delenv("FAST_SILICON_MOE_QMV_B1", raising=False)

    # B=1 (m_tasks=8 < min_m=16): must NOT dispatch Metal QMV by default!
    _ = moe(x4[:1])
    assert len(seen_qmv_calls) == 0

    # B=1 with FAST_SILICON_MOE_QMV_B1=1: DOES dispatch Metal QMV with num_experts=32
    monkeypatch.setenv("FAST_SILICON_MOE_QMV_B1", "1")
    _ = moe(x4[:1])
    assert len(seen_qmv_calls) == 1
    assert seen_qmv_calls[-1]["bits"] == 4 and seen_qmv_calls[-1]["act"] == "silu"
    assert all(call["num_experts"] == 32 for call in seen_supports)

    # B=2 (m_tasks=16 >= min_m=16) without B1 flag: DOES dispatch Metal QMV
    monkeypatch.delenv("FAST_SILICON_MOE_QMV_B1", raising=False)
    seen_supports.clear()
    seen_qmv_calls.clear()
    _ = moe(x4[:2])
    assert len(seen_qmv_calls) == 1
    assert len(seen_supports) == 2
    assert all(call["num_experts"] == 32 for call in seen_supports)

    # exact_gdn_order(True) blocks Metal QMV even at B=2
    seen_qmv_calls.clear()
    with exact_gdn_order(True):
        _ = moe(x4[:2])
    assert len(seen_qmv_calls) == 0

    # FAST_SILICON_DISABLE_MOE_QMV_METAL=1 blocks Metal QMV
    monkeypatch.setenv("FAST_SILICON_DISABLE_MOE_QMV_METAL", "1")
    _ = moe(x4[:2])
    assert len(seen_qmv_calls) == 0


def test_sparse_moe_configure_mixed_bit_q4_q3_cpu() -> None:
    """Verify `SparseMoeBlock.configure_mixed_bit` drops uniform weights and matches FP32 dequantized reference."""
    cfg = _small_moe_cfg(hidden_size=128, num_experts=16, num_experts_per_tok=4, moe_intermediate_size=64)
    w = _make_moe_weights(cfg, layout="hf_stacked", seed=61)
    moe = SparseMoeBlock(cfg, w, "model.layers.0.mlp", quantize_bf16_bits=4)
    assert not moe.is_mixed_bit and moe.n_hot is None

    rng = np.random.default_rng(62)
    n_hot = 6
    n_cold = cfg.num_experts - n_hot
    gu_bf = mx.array(rng.normal(0.0, 0.05, size=(cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size)).astype(np.float32), dtype=mx.bfloat16)
    dn_bf = mx.array(rng.normal(0.0, 0.05, size=(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size)).astype(np.float32), dtype=mx.bfloat16)
    gu_q4 = mx.quantize(gu_bf[:n_hot], group_size=64, bits=4)
    gu_q3 = mx.quantize(gu_bf[n_hot:], group_size=64, bits=3)
    dn_q4 = mx.quantize(dn_bf[:n_hot], group_size=64, bits=4)
    dn_q3 = mx.quantize(dn_bf[n_hot:], group_size=64, bits=3)
    mx.eval(*gu_q4, *gu_q3, *dn_q4, *dn_q3)

    moe.configure_mixed_bit(
        n_hot=n_hot,
        gate_up_q4=gu_q4,
        gate_up_q3=gu_q3,
        down_q4=dn_q4,
        down_q3=dn_q3,
    )
    assert moe.is_mixed_bit is True and moe.n_hot == n_hot
    assert "gate_up_w" not in moe and "down_w" not in moe

    x = mx.array(rng.normal(0.0, 0.25, size=(8, cfg.hidden_size)).astype(np.float32), dtype=mx.bfloat16)
    mx.eval(x)
    y_norm = moe(x)
    with exact_gdn_order(True):
        y_exact = moe(x)
    mx.eval(y_norm, y_exact)
    assert float(mx.max(mx.abs(y_norm.astype(mx.float32) - y_exact.astype(mx.float32))).item()) <= 1e-3

    # Reference via explicit dequantize of Q4/Q3 slices
    gu_deq = mx.concatenate(
        [
            mx.dequantize(*gu_q4, group_size=64, bits=4, dtype=mx.float32),
            mx.dequantize(*gu_q3, group_size=64, bits=3, dtype=mx.float32),
        ],
        axis=0,
    )
    dn_deq = mx.concatenate(
        [
            mx.dequantize(*dn_q4, group_size=64, bits=4, dtype=mx.float32),
            mx.dequantize(*dn_q3, group_size=64, bits=3, dtype=mx.float32),
        ],
        axis=0,
    )
    idx = mx.array(rng.integers(0, cfg.num_experts, size=(8, cfg.num_experts_per_tok), dtype=np.int32), dtype=mx.uint32)
    got_exp = moe._run_experts(x, idx)
    mx.eval(got_exp, gu_deq, dn_deq)
    x_np = np.asarray(x.astype(mx.float32))
    idx_np = np.asarray(idx)
    gu_np = np.asarray(gu_deq)
    dn_np = np.asarray(dn_deq)
    ref_out = np.zeros((8, cfg.num_experts_per_tok, cfg.hidden_size), dtype=np.float32)
    for t in range(8):
        for k_i in range(cfg.num_experts_per_tok):
            eid = int(idx_np[t, k_i])
            gu_v = x_np[t] @ gu_np[eid].T
            g_v, u_v = gu_v[: cfg.moe_intermediate_size], gu_v[cfg.moe_intermediate_size :]
            act_v = (g_v / (1.0 + np.exp(-g_v))) * u_v
            ref_out[t, k_i] = act_v @ dn_np[eid].T
    max_diff = float(np.max(np.abs(np.asarray(got_exp.astype(mx.float32)) - ref_out)))
    assert max_diff <= 1e-3, f"mixed-bit max_diff={max_diff}"

    # Invalid n_hot rejected
    with pytest.raises(ValueError):
        moe.configure_mixed_bit(n_hot=cfg.num_experts + 1, gate_up_q4=gu_q4, down_q4=dn_q4)
    assert n_cold == cfg.num_experts - n_hot
