"""Parity, telemetry, compaction, M-RoPE, and guard tests for `fs-86zr` static-wave varlen FF coalescing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3 import FastQwen3Engine, FastQwen3Model, Qwen3Config, restore_hybrid_cache, snapshot_hybrid_cache
from fast_qwen3.multimodal_batch import batched_multimodal_generate
from fast_qwen3.static_varlen import (
    DEFAULT_STATIC_FF_COALESCE_MAX,
    can_use_static_varlen_for_cache,
    forward_hidden_static_varlen,
    plan_static_varlen_step,
    resolve_static_ff_coalesce_budget,
    resolve_static_ff_coalesce_max,
)
from fast_shared.grammar import GrammarHelper
from fast_shared.qwen35_vision import compute_mrope_positions, precompute_mrope_trig

from test_fast_qwen3_rolling_cpu import (
    _make_synthetic_qwen3_weights,
    _make_tiny_byte_tokenizer,
    _small_dense_cfg,
)


def _small_moe_cfg(vocab_size: int = 320) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        partial_rotary_factor=0.25,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        tie_word_embeddings=True,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )


def _make_synthetic_moe_weights(cfg: Qwen3Config, seed: int = 77) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)

    def randn(shape: tuple[int, ...], scale: float = 0.05) -> mx.array:
        return mx.array(rng.standard_normal(shape).astype(np.float32) * scale, dtype=mx.bfloat16)

    w: dict[str, mx.array] = {}
    h = cfg.hidden_size
    w["model.embed_tokens.weight"] = randn((cfg.vocab_size, h), 0.1)
    w["model.norm.weight"] = mx.ones((h,), dtype=mx.bfloat16)
    for idx, lt in enumerate(cfg.layer_types):
        px = f"model.layers.{idx}"
        w[f"{px}.input_layernorm.weight"] = mx.ones((h,), dtype=mx.bfloat16)
        w[f"{px}.post_attention_layernorm.weight"] = mx.ones((h,), dtype=mx.bfloat16)
        if lt == "linear_attention":
            lp = f"{px}.linear_attn"
            kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            cd = kd * 2 + vd
            w[f"{lp}.in_proj_qkv.weight"] = randn((cd, h))
            w[f"{lp}.in_proj_z.weight"] = randn((vd, h))
            w[f"{lp}.in_proj_b.weight"] = randn((cfg.linear_num_value_heads, h))
            w[f"{lp}.in_proj_a.weight"] = randn((cfg.linear_num_value_heads, h))
            w[f"{lp}.out_proj.weight"] = randn((h, vd))
            w[f"{lp}.conv1d.weight"] = randn((cd, 1, cfg.linear_conv_kernel_dim))
            w[f"{lp}.dt_bias"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.float32)
            w[f"{lp}.A_log"] = mx.full((cfg.linear_num_value_heads,), -1.0, dtype=mx.float32)
            w[f"{lp}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            ap = f"{px}.self_attn"
            qd = cfg.num_attention_heads * cfg.head_dim
            kvd = cfg.num_key_value_heads * cfg.head_dim
            w[f"{ap}.q_proj.weight"] = randn((2 * qd, h))
            w[f"{ap}.k_proj.weight"] = randn((kvd, h))
            w[f"{ap}.v_proj.weight"] = randn((kvd, h))
            w[f"{ap}.o_proj.weight"] = randn((h, qd))
            w[f"{ap}.q_norm.weight"] = mx.ones((cfg.head_dim,), dtype=mx.bfloat16)
            w[f"{ap}.k_norm.weight"] = mx.ones((cfg.head_dim,), dtype=mx.bfloat16)
        mp = f"{px}.mlp"
        w[f"{mp}.gate.weight"] = randn((cfg.num_experts, h), 0.1)
        w[f"{mp}.experts.gate_up_proj"] = randn((cfg.num_experts, 2 * cfg.moe_intermediate_size, h), 0.05)
        w[f"{mp}.experts.down_proj"] = randn((cfg.num_experts, h, cfg.moe_intermediate_size), 0.05)
        w[f"{mp}.shared_expert.gate_proj.weight"] = randn((cfg.shared_expert_intermediate_size, h), 0.05)
        w[f"{mp}.shared_expert.up_proj.weight"] = randn((cfg.shared_expert_intermediate_size, h), 0.05)
        w[f"{mp}.shared_expert.down_proj.weight"] = randn((h, cfg.shared_expert_intermediate_size), 0.05)
        w[f"{mp}.shared_expert_gate.weight"] = randn((1, h), 0.1)
    return w


class _FakeMatcher:
    """Deterministic matcher emitting scripted heterogeneous forced FF token spans."""

    def __init__(self, ff_schedule: list[list[int]], *, stop_after_steps: int) -> None:
        self._sched = [list(s) for s in ff_schedule]
        self._step = 0
        self._stop_after = int(stop_after_steps)
        self._stopped = False

    def is_stopped(self) -> bool:
        return self._stopped

    def is_accepting(self) -> bool:
        return self._stopped

    def consume_token(self, _tid: int) -> bool:
        return True

    def consume_tokens(self, _tids: list[int]) -> bool:
        return True

    def compute_ff_tokens(self) -> list[int]:
        if self._step >= self._stop_after:
            self._stopped = True
            return []
        out = list(self._sched[self._step]) if self._step < len(self._sched) else []
        self._step += 1
        if self._step >= self._stop_after:
            self._stopped = True
        return out


class _FakeGrammar:
    """Minimal GrammarHelper stand-in for controlled heterogeneous FF span parity tests."""

    def __init__(
        self,
        ff_schedule: list[list[int]],
        *,
        stop_after_steps: int,
        upfront_ff: list[int] | None = None,
        allowed_min: int = 20,
        allowed_max: int = 120,
    ) -> None:
        self._sched = [list(s) for s in ff_schedule]
        self._stop_after = int(stop_after_steps)
        self.upfront_ff = list(upfront_ff or [])
        self._allowed_min = int(allowed_min)
        self._allowed_max = int(allowed_max)
        self.ltok = None
        self.schema_obj = None

    def new_matcher(self) -> _FakeMatcher:
        return _FakeMatcher(self._sched, stop_after_steps=self._stop_after)

    def pick_valid_token(
        self,
        _matcher: Any,
        logits_1d: np.ndarray,
        _argmax_idx: int,
        **_kw: Any,
    ) -> tuple[int, bool]:
        lo, hi = self._allowed_min, min(self._allowed_max, len(logits_1d))
        best = lo + int(np.argmax(logits_1d[lo:hi]))
        return best, False


def _run_b1_reference_hidden(
    model: FastQwen3Model,
    prompt_ids: list[int],
    decode_tokens: list[int],
    *,
    kv_i8: str = "bf16",
    gdn_state_mode: str = "fp32",
    rope_delta: int = 0,
    prefix_snap: Any = None,
) -> mx.array:
    """Run exact sequential `B=1`, `step_w=1` reference and return final hidden `(H,)`."""
    if prefix_snap is not None:
        c_ref = restore_hybrid_cache(
            prefix_snap,
            batch_size=1,
            kv_step=64,
            kv_i8=kv_i8,
            gdn_state_mode=gdn_state_mode,
        )
        lcp_len = len(prefix_snap.prefix_tokens)
    else:
        c_ref = model.make_cache(kv_step=64, kv_i8=kv_i8, gdn_state_mode=gdn_state_mode)
        lcp_len = 0

    h_last = model.forward_hidden(
        mx.array([prompt_ids], dtype=mx.int32),
        c_ref,
        attn_mask="causal",
        rope_offset_delta=rope_delta,
    )[:, -1, :]
    cur_rope = lcp_len + len(prompt_ids) + rope_delta
    for tok in decode_tokens:
        r_trig = model.precompute_rope_trig(mx.array([[cur_rope]], dtype=mx.int32))
        h_last = model.forward_hidden(
            mx.array([[tok]], dtype=mx.int32),
            c_ref,
            attn_mask="causal",
            rope_trig=r_trig,
        )[:, -1, :]
        cur_rope += 1
    mx.eval(h_last)
    return h_last[0]


@pytest.mark.parametrize("kv_mode", ["bf16", "q8", "q4_quarot"])
@pytest.mark.parametrize("gdn_mode", ["fp32", "bf16", "int8_blk32", "int8_ef4"])
@pytest.mark.parametrize("use_shared_prefix", [False, True])
def test_forward_hidden_static_varlen_matches_t1_all_modes(
    kv_mode: str,
    gdn_mode: str,
    use_shared_prefix: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Packed-varlen static forward matches B=1 T=1 across bf16/q8/q4_quarot, all 4 GDN modes, and shared prefix."""
    # Keep runtime fast by focusing cross-product on full matrix for bf16 + representative combos for quant.
    if kv_mode != "bf16" and gdn_mode not in ("fp32", "int8_ef4"):
        pytest.skip("Covered by bf16 full GDN matrix + quant fp32/int8_ef4 cross-check")

    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=8601)
    model = FastQwen3Model(cfg, weights)

    prefix_ids = [5, 6, 7, 8, 9, 10, 11, 12] if use_shared_prefix else []
    prefix_snap = None
    if use_shared_prefix:
        pc = model.make_cache(kv_step=32, kv_i8=kv_mode, gdn_state_mode="fp32")
        model.forward_hidden(mx.array([prefix_ids], dtype=mx.int32), pc, attn_mask="causal")
        prefix_snap = snapshot_hybrid_cache(prefix_ids, pc, compress_gdn_int8=False)

    # Ragged suffixes across B=4 rows
    suffixes = [
        [20, 21, 22],
        [30, 31, 32, 33, 34, 35],
        [40, 41, 42, 43],
        [50, 51, 52, 53, 54],
    ]
    suf_lens = [len(s) for s in suffixes]
    max_s = max(suf_lens)
    pad_id = 0
    padded = [s + [pad_id] * (max_s - len(s)) for s in suffixes]

    valid_2d = np.zeros((4, max_s, 1), dtype=np.float32)
    for i, sl in enumerate(suf_lens):
        valid_2d[i, :sl, 0] = 1.0

    # On Metal GPU, fused FP32-register `gdn_fused_pre_varlen` avoids intermediate BF16 roundings
    # between `conv1d -> silu -> L2norm` vs unfused `B=1` `nn.Conv1d`, causing ~3e-3 L0 diff that
    # RMSNorm amplifies to ~0.06-0.08 across 4 small synthetic layers (`cos >= 0.9997`).
    # First check exact non-fused parity (`GDN_METAL=0`) for fp32/bf16+bf16, then check live Metal path!
    is_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    modes_to_run: list[tuple[str | None, float]] = []
    if is_gpu and kv_mode == "bf16" and gdn_mode in ("fp32", "bf16") and not use_shared_prefix:
        # In bf16 GDN state mode, 20-token varlen avoids 19 intermediate BF16 roundings vs T=1 (cf. fs-fbt4: 8e-2).
        modes_to_run.append(("0", 2e-2 if gdn_mode == "fp32" else 8e-2))
    live_tol = 0.12 if is_gpu else (5e-2 if (gdn_mode == "fp32" and kv_mode == "bf16") else 8e-2)
    modes_to_run.append((None, live_tol))

    for gdn_env, tol in modes_to_run:
        if gdn_env is None:
            monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
        else:
            monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", gdn_env)

        if prefix_snap is not None:
            cache = restore_hybrid_cache(
                prefix_snap, batch_size=4, kv_step=64, kv_i8=kv_mode, gdn_state_mode=gdn_mode
            )
        else:
            cache = model.make_cache(kv_step=64, kv_i8=kv_mode, gdn_state_mode=gdn_mode)

        model.forward_hidden(
            mx.array(padded, dtype=mx.int32),
            cache,
            valid_token_scale=mx.array(valid_2d, dtype=mx.bfloat16),
            valid_lengths=mx.array(suf_lens, dtype=mx.int32),
            attn_mask="causal",
        )
        assert can_use_static_varlen_for_cache(cache, model=model, any_ragged=True)

        # Step 1: heterogeneous spans including >16 tokens (1, 2, 5, 20)
        step1_toks = [
            [60],
            [70, 71],
            [80, 81, 82, 83, 84],
            list(range(90, 110)),  # 20 tokens > 16
        ]
        kv_local_ends = list(suf_lens)
        lcp_len = len(prefix_ids)
        rope_pos = [lcp_len + sl for sl in suf_lens]

        h1 = forward_hidden_static_varlen(
            model,
            cache,
            [t for row in step1_toks for t in row],
            active_rows=[0, 1, 2, 3],
            step_lens=[len(row) for row in step1_toks],
            kv_local_ends=kv_local_ends,
            rope_start_positions=rope_pos,
            cur_b=4,
        )
        for r, row in enumerate(step1_toks):
            kv_local_ends[r] += len(row)
            rope_pos[r] += len(row)

        # Step 2: row 1 is inactive (done, not yet compacted!); surviving active rows=[0, 2, 3] take [4, 1, 3]
        step2_active = [0, 2, 3]
        step2_toks = [
            [120, 121, 122, 123],
            [130],
            [140, 141, 142],
        ]
        h2 = forward_hidden_static_varlen(
            model,
            cache,
            [t for row in step2_toks for t in row],
            active_rows=step2_active,
            step_lens=[len(row) for row in step2_toks],
            kv_local_ends=kv_local_ends,
            rope_start_positions=[rope_pos[r] for r in step2_active],
            cur_b=4,
        )
        mx.eval(h1, h2)
        assert not bool(mx.any(mx.isnan(h2)).item())

        for pos, r in enumerate(step2_active):
            ref_h = _run_b1_reference_hidden(
                model,
                suffixes[r],
                step1_toks[r] + step2_toks[pos],
                kv_i8=kv_mode,
                gdn_state_mode=gdn_mode,
                prefix_snap=prefix_snap,
            )
            diff = float(mx.max(mx.abs(h2[pos].astype(mx.float32) - ref_h.astype(mx.float32))).item())
            cos = float(
                (
                    mx.sum(h2[pos].astype(mx.float32) * ref_h.astype(mx.float32))
                    / (
                        mx.sqrt(mx.sum(h2[pos].astype(mx.float32) ** 2))
                        * mx.sqrt(mx.sum(ref_h.astype(mx.float32) ** 2))
                        + 1e-12
                    )
                ).item()
            )
            assert diff <= tol and cos >= 0.9995, (
                f"Parity mismatch (kv={kv_mode}, gdn={gdn_mode}, shared={use_shared_prefix}, "
                f"metal_env={gdn_env}, row={r}): max_diff={diff:.5f} > {tol}, cos={cos:.6f}"
            )


def test_forward_hidden_static_varlen_exact_fp32_parity() -> None:
    """In IEEE-754 float32 (CPU stream, avoiding BF16 & Apple10 NAX TF32 GEMM rounding), varlen matches T=1 <= 1e-4."""
    with mx.stream(mx.cpu):
        cfg = _small_dense_cfg(vocab_size=320, tie=True)
        w = _make_synthetic_qwen3_weights(cfg, seed=8609)
        model = FastQwen3Model(cfg, {k: v.astype(mx.float32) for k, v in w.items()})

        def _cast_f32(tree: Any) -> None:
            if isinstance(tree, dict):
                for k, v in list(tree.items()):
                    if isinstance(v, mx.array) and v.dtype == mx.bfloat16:
                        tree[k] = v.astype(mx.float32)
                    else:
                        _cast_f32(v)
            elif isinstance(tree, list):
                for item in tree:
                    _cast_f32(item)

        params = model.parameters()
        _cast_f32(params)
        model.update(params)

        suffixes = [[20, 21, 22], [30, 31, 32, 33, 34, 35], [40, 41, 42, 43], [50, 51, 52, 53, 54]]
        suf_lens = [len(s) for s in suffixes]
        max_s = max(suf_lens)
        padded = [s + [0] * (max_s - len(s)) for s in suffixes]
        v2d = np.zeros((4, max_s, 1), dtype=np.float32)
        for i, sl in enumerate(suf_lens):
            v2d[i, :sl, 0] = 1.0
        cache = model.make_cache(kv_step=64, kv_i8="bf16", gdn_state_mode="fp32")
        model.forward_hidden(
            mx.array(padded, dtype=mx.int32),
            cache,
            valid_token_scale=mx.array(v2d, dtype=mx.float32),
            valid_lengths=mx.array(suf_lens, dtype=mx.int32),
            attn_mask="causal",
        )
        step1 = [[60], [70, 71], [80, 81, 82, 83, 84], list(range(90, 110))]
        kv_ends = list(suf_lens)
        rp = list(suf_lens)
        forward_hidden_static_varlen(
            model,
            cache,
            [t for row in step1 for t in row],
            active_rows=[0, 1, 2, 3],
            step_lens=[len(row) for row in step1],
            kv_local_ends=kv_ends,
            rope_start_positions=rp,
            cur_b=4,
        )
        for r, row in enumerate(step1):
            kv_ends[r] += len(row)
            rp[r] += len(row)
        act2 = [0, 2, 3]
        step2 = [[120, 121, 122, 123], [130], [140, 141, 142]]
        h2 = forward_hidden_static_varlen(
            model,
            cache,
            [t for row in step2 for t in row],
            active_rows=act2,
            step_lens=[len(row) for row in step2],
            kv_local_ends=kv_ends,
            rope_start_positions=[rp[r] for r in act2],
            cur_b=4,
        )
        mx.eval(h2)
        for pos, r in enumerate(act2):
            c_ref = model.make_cache(kv_step=64, kv_i8="bf16", gdn_state_mode="fp32")
            model.forward_hidden(mx.array([suffixes[r]], dtype=mx.int32), c_ref, attn_mask="causal")
            p = len(suffixes[r])
            h_ref = None
            for tok in step1[r] + step2[pos]:
                rt = model.precompute_rope_trig(mx.array([[p]], dtype=mx.int32))
                rt = (rt[0].astype(mx.float32), rt[1].astype(mx.float32))
                h_ref = model.forward_hidden(
                    mx.array([[tok]], dtype=mx.int32), c_ref, attn_mask="causal", rope_trig=rt
                )[:, -1, :]
                p += 1
            assert h_ref is not None
            mx.eval(h_ref)
            diff = float(mx.max(mx.abs(h2[pos] - h_ref[0])).item())
            assert diff <= 1e-4, f"FP32 exact parity mismatch row {r}: max_diff={diff:.3e}"


def test_forward_hidden_static_varlen_mrope_decoupled_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M-RoPE multimodal decode where rope_start_positions != kv_local_ends matches B=1 T=1."""
    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=8602)
    model = FastQwen3Model(cfg, weights)

    img_tok = 300
    # 3 items with different image grids -> different negative rope_deltas AND different prompt lengths!
    grids = [[(1, 4, 4)], [(1, 6, 4)], [(1, 4, 8)]]
    prompts = [
        [10, 11] + [img_tok] * 4 + [12, 13],  # len=8, grid 2x2=4 vis -> rope_delta != 0
        [10] + [img_tok] * 6 + [14, 15, 16, 17],  # len=11, grid 3x2=6 vis
        [10, 11, 12] + [img_tok] * 8 + [18],  # len=12, grid 2x4=8 vis
    ]
    p_lens = [len(p) for p in prompts]
    max_s = max(p_lens)
    cos_rows, sin_rows, deltas = [], [], []
    for p_ids, g_thw in zip(prompts, grids):
        pos3d, r_delta = compute_mrope_positions(
            p_ids, image_grid_thw=g_thw, image_token_id=img_tok, spatial_merge_size=2
        )
        c_i, s_i = precompute_mrope_trig(
            pos3d, rot_dims=cfg.rot_dims, rope_theta=cfg.rope_theta, dtype=mx.bfloat16
        )
        pad_l = max_s - len(p_ids)
        if pad_l > 0:
            c_i = mx.concatenate([c_i, mx.ones((1, 1, pad_l, cfg.rot_dims // 2), dtype=mx.bfloat16)], axis=2)
            s_i = mx.concatenate([s_i, mx.zeros((1, 1, pad_l, cfg.rot_dims // 2), dtype=mx.bfloat16)], axis=2)
        cos_rows.append(c_i[0])
        sin_rows.append(s_i[0])
        deltas.append(int(r_delta))

    # Sanity check that M-RoPE offsets actually diverge from KV lengths!
    assert any(d != 0 for d in deltas)

    valid_2d = np.zeros((3, max_s, 1), dtype=np.float32)
    for i, sl in enumerate(p_lens):
        valid_2d[i, :sl, 0] = 1.0
    padded = [p + [0] * (max_s - len(p)) for p in prompts]

    q_kpos = mx.arange(max_s, dtype=mx.int32)[None, None, :, None]
    k_pos_c = mx.arange(max_s, dtype=mx.int32)[None, None, None, :]
    suf_end_c = mx.array(p_lens, dtype=mx.int32)[:, None, None, None]
    allow_c = (k_pos_c < suf_end_c) & (k_pos_c <= q_kpos)
    mask_c = mx.where(allow_c, mx.array(0.0, dtype=mx.bfloat16), mx.array(-float("inf"), dtype=mx.bfloat16))
    dec1 = [[40, 41, 42, 43, 44], [50], list(range(60, 78))]
    dec2 = [[80], [81, 82, 83], [84, 85]]

    # Precompute B=1 M-RoPE references once
    refs: list[mx.array] = []
    for i in range(3):
        c_ref = model.make_cache(kv_step=64, kv_i8="bf16", gdn_state_mode="fp32")
        pos3d, r_delta = compute_mrope_positions(
            prompts[i], image_grid_thw=grids[i], image_token_id=img_tok, spatial_merge_size=2
        )
        rc, rs = precompute_mrope_trig(
            pos3d, rot_dims=cfg.rot_dims, rope_theta=cfg.rope_theta, dtype=mx.bfloat16
        )
        model.forward_hidden(
            mx.array([prompts[i]], dtype=mx.int32), c_ref, attn_mask="causal", rope_trig=(rc, rs)
        )
        rp = len(prompts[i]) + int(r_delta)
        h_ref = None
        for tok in dec1[i] + dec2[i]:
            rt = model.precompute_rope_trig(mx.array([[rp]], dtype=mx.int32))
            h_ref = model.forward_hidden(mx.array([[tok]], dtype=mx.int32), c_ref, attn_mask="causal", rope_trig=rt)[:, -1, :]
            rp += 1
        assert h_ref is not None
        mx.eval(h_ref)
        refs.append(h_ref[0])

    is_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    checks: list[tuple[str | None, float]] = [("0", 5e-2), (None, 0.12)] if is_gpu else [(None, 5e-2)]
    for gdn_env, tol in checks:
        if gdn_env is None:
            monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
        else:
            monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", gdn_env)
        cache_bat = model.make_cache(kv_step=64, kv_i8="bf16", gdn_state_mode="fp32")
        model.forward_hidden(
            mx.array(padded, dtype=mx.int32),
            cache_bat,
            valid_token_scale=mx.array(valid_2d, dtype=mx.bfloat16),
            valid_lengths=mx.array(p_lens, dtype=mx.int32),
            attn_mask=mask_c,
            rope_trig=(mx.stack(cos_rows, axis=0), mx.stack(sin_rows, axis=0)),
        )
        kv_local = list(p_lens)
        true_pos = [p_lens[i] + deltas[i] for i in range(3)]
        for dec_step in (dec1, dec2):
            h_out = forward_hidden_static_varlen(
                model,
                cache_bat,
                [t for row in dec_step for t in row],
                active_rows=[0, 1, 2],
                step_lens=[len(row) for row in dec_step],
                kv_local_ends=kv_local,
                rope_start_positions=true_pos,
                cur_b=3,
            )
            for i, row in enumerate(dec_step):
                kv_local[i] += len(row)
                true_pos[i] += len(row)
        mx.eval(h_out)
        for i in range(3):
            a = h_out[i].astype(mx.float32)
            b = refs[i].astype(mx.float32)
            diff = float(mx.max(mx.abs(a - b)).item())
            cos = float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)) + 1e-12)).item())
            assert diff <= tol and cos >= 0.9995, (
                f"M-RoPE decoupled parity mismatch (metal_env={gdn_env}) row {i}: max_diff={diff:.5f}, cos={cos:.6f}"
            )


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
def test_batched_multimodal_generate_kie_json_parity_and_telemetry(
    batch_size: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end batched_multimodal_generate with real JSON GrammarHelper + collect_telemetry=True across B=1..8."""
    monkeypatch.delenv("FAST_QWEN3_STATIC_FF_COALESCE_MAX", raising=False)
    monkeypatch.delenv("FAST_QWEN3_STATIC_FF_COALESCE_BUDGET", raising=False)

    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=8603 + batch_size)
    lm = FastQwen3Model(cfg, weights)

    schema = {
        "type": "object",
        "properties": {
            "advertiser_name": {"type": "string", "enum": ["acme", "beta"]},
            "gross_amount_usd": {"type": "integer", "enum": [10, 25]},
            "flight_verified": {"type": "boolean"},
        },
        "required": ["advertiser_name", "gross_amount_usd", "flight_verified"],
        "additionalProperties": False,
    }
    gh = GrammarHelper(tok, schema, separators=(", ", ": "), whitespace_flexible=None)

    # Distinct prompt lengths so ragged padding + M-RoPE path is exercised.
    base_prompts = [[10 + ((i + k) % 30) for k in range(4 + (i % 5))] for i in range(batch_size)]

    def _pbuilder(idx: int, _vc: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
        return list(base_prompts[idx]), []

    new_to_old = np.arange(tok.vocab_size, dtype=np.int32)
    stop_ids = frozenset({tok.eos_token_id})
    is_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu

    def _run_pair(gdn_env: str | None) -> tuple[list[Any], dict[str, Any], list[Any], dict[str, Any]]:
        if gdn_env is None:
            monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
        else:
            monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", gdn_env)
        rt1, st1 = batched_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=tok,
            images_per_item=[None] * batch_size,
            prompt_builder=_pbuilder,
            image_token_id=tok.vocab_size - 1,
            new_to_old=new_to_old,
            old_to_new=new_to_old,
            grammars=[gh] * batch_size,
            rolling=False,
            max_tokens=96,
            temperature=0.0,
            collect_telemetry=True,
            batch_size=batch_size,
            kv_step=64,
            kv_i8_resolver="bf16",
            gdn_state_mode="fp32",
            stop_ids=stop_ids,
            pad_token_id=tok.eos_token_id,
            prefill_chunk_size=64,
            ff_coalesce_max_tokens=1,
        )
        rcoal, scoal = batched_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=tok,
            images_per_item=[None] * batch_size,
            prompt_builder=_pbuilder,
            image_token_id=tok.vocab_size - 1,
            new_to_old=new_to_old,
            old_to_new=new_to_old,
            grammars=[gh] * batch_size,
            rolling=False,
            max_tokens=96,
            temperature=0.0,
            collect_telemetry=True,
            batch_size=batch_size,
            kv_step=64,
            kv_i8_resolver="bf16",
            gdn_state_mode="fp32",
            stop_ids=stop_ids,
            pad_token_id=tok.eos_token_id,
            prefill_chunk_size=64,
        )
        return rt1, st1, rcoal, scoal

    # 1) Exact matched-GDN parity (0 token flips across all B=1..8 and exact telemetry!)
    res_t1_ex, st_t1_ex, res_coal_ex, st_coal_ex = _run_pair("0" if is_gpu else None)
    assert len(res_coal_ex) == batch_size
    for i in range(batch_size):
        assert res_coal_ex[i].generated_ids == res_t1_ex[i].generated_ids, f"B={batch_size} item {i} exact token mismatch"
        assert res_coal_ex[i].hit_max_tokens == res_t1_ex[i].hit_max_tokens
        # 100% logprob confidence telemetry coverage preserved!
        assert res_coal_ex[i].telemetry is not None and res_t1_ex[i].telemetry is not None
        assert len(res_coal_ex[i].telemetry) == len(res_t1_ex[i].telemetry) > 0
        for tc, tb in zip(res_coal_ex[i].telemetry, res_t1_ex[i].telemetry):
            assert np.isfinite(tc["logprob"]) and np.isfinite(tc["margin"])
            assert abs(tc["logprob"] - tb["logprob"]) <= 2e-2
        txt = tok.decode(res_coal_ex[i].generated_ids, skip_special_tokens=False)
        assert '"advertiser_name": ' in txt and '"gross_amount_usd": ' in txt

    if batch_size == 1:
        assert st_coal_ex["static_varlen_steps"] == 0
    else:
        assert st_coal_ex["static_varlen_steps"] > 0
        assert st_coal_ex["ff_coalesced_tokens"] > 0
        assert st_coal_ex["llm_steps"] <= st_t1_ex["llm_steps"]

    # 2) On Metal GPU, also exercise live fused `gdn_fused_pre_varlen` + `gdn_slot_dense_varlen` kernel path
    # (verifies valid JSON schema, 100% telemetry coverage, step reduction, and close logprobs even on random *0.05 weights).
    if is_gpu and batch_size > 1:
        res_t1_m, st_t1_m, res_coal_m, st_coal_m = _run_pair(None)
        assert st_coal_m["static_varlen_steps"] > 0
        assert st_coal_m["ff_coalesced_tokens"] > 0
        assert st_coal_m["llm_steps"] <= st_t1_m["llm_steps"]
        for i in range(batch_size):
            assert res_coal_m[i].hit_max_tokens == res_t1_m[i].hit_max_tokens
            assert res_coal_m[i].telemetry is not None and res_t1_m[i].telemetry is not None
            assert len(res_coal_m[i].telemetry) == len(res_t1_m[i].telemetry) > 0
            for tc, tb in zip(res_coal_m[i].telemetry, res_t1_m[i].telemetry):
                assert np.isfinite(tc["logprob"]) and np.isfinite(tc["margin"])
                assert abs(tc["logprob"] - tb["logprob"]) <= 0.15
            txt = tok.decode(res_coal_m[i].generated_ids, skip_special_tokens=False)
            assert '"advertiser_name": ' in txt and '"gross_amount_usd": ' in txt and '"flight_verified": ' in txt


def test_batched_multimodal_compaction_mid_wave_heterogeneous_spans_and_max_tokens(
    tmp_path: Path,
) -> None:
    """B=8 with heterogeneous FF queues (1, 2, 5, 20), early finishes triggering compaction, and tight max_tokens."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=8604)
    lm = FastQwen3Model(cfg, weights)

    # 8 items: 5 finish in 1 step (triggering mid-wave compaction!), 3 survive with (5, 20, 0) FF spans
    # where row 7 generates free tokens (len=1 each) causing `step_w=min(...)` to collapse row 6's 20-tok FF!
    schedules = [
        ([[]], 1),
        ([[30]], 1),
        ([[31, 32]], 1),
        ([[]], 1),
        ([[33]], 1),
        ([[40, 41, 42, 43, 44], [80, 81], []], 3),
        ([list(range(50, 70)), [82, 83, 84], []], 3),  # 20-token FF span > 16!
        ([[] for _ in range(18)], 18),  # Free-text peer keeps `min(...) == 1` across 18 steps!
    ]
    prompts = [[10 + i, 11 + i, 12 + i] + ([13 + i] * (i % 3)) for i in range(8)]
    new_to_old = np.arange(tok.vocab_size, dtype=np.int32)
    stop_ids = frozenset({tok.eos_token_id})

    def _run(k_max: int, max_toks: int) -> tuple[list[Any], dict[str, Any]]:
        grams = [_FakeGrammar(sp_list, stop_after_steps=st) for sp_list, st in schedules]
        return batched_multimodal_generate(
            lm=lm,
            vision_model=None,
            tokenizer=tok,
            images_per_item=[None] * 8,
            prompt_builder=lambda i, _v: (list(prompts[i]), []),
            image_token_id=tok.vocab_size - 1,
            new_to_old=new_to_old,
            old_to_new=new_to_old,
            grammars=grams,
            rolling=False,
            max_tokens=max_toks,
            temperature=0.0,
            collect_telemetry=True,
            compact_active=True,
            batch_size=8,
            kv_step=64,
            kv_i8_resolver="bf16",
            gdn_state_mode="fp32",
            stop_ids=stop_ids,
            pad_token_id=tok.eos_token_id,
            prefill_chunk_size=64,
            ff_coalesce_max_tokens=k_max,
        )

    res_t1, st_t1 = _run(k_max=1, max_toks=64)
    res_32, st_32 = _run(k_max=32, max_toks=64)
    assert st_32["compactions"] >= 1
    assert st_32["llm_steps"] < st_t1["llm_steps"]
    assert st_32["ff_coalesced_tokens"] >= 20
    for i in range(8):
        assert res_32[i].generated_ids == res_t1[i].generated_ids
        assert res_32[i].telemetry is not None and len(res_32[i].telemetry) == len(res_t1[i].telemetry)

    # Tight max_tokens cap enforcement (must never exceed cap and must match T=1 exactly!)
    res_cap_t1, _ = _run(k_max=1, max_toks=10)
    res_cap_32, _ = _run(k_max=32, max_toks=10)
    for i in range(8):
        assert len(res_cap_32[i].generated_ids) <= 10
        assert res_cap_32[i].generated_ids == res_cap_t1[i].generated_ids
        assert res_cap_32[i].hit_max_tokens == res_cap_t1[i].hit_max_tokens


def test_engine_decode_wave_batched_static_varlen_prefix_compaction_and_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastQwen3Engine._decode_wave_batched matches T=1 with shared LCP prefix, heterogeneous FF, and compaction."""
    tok = _make_tiny_byte_tokenizer(tmp_path)
    cfg = _small_dense_cfg(vocab_size=tok.vocab_size, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=8605)
    model = FastQwen3Model(cfg, weights)

    eng = FastQwen3Engine.__new__(FastQwen3Engine)
    eng.model = model
    eng.tokenizer = tok  # type: ignore[assignment]
    eng._new_to_old = np.arange(tok.vocab_size, dtype=np.int32)
    eng._old_to_new = np.arange(tok.vocab_size, dtype=np.int32)
    eng.kv_i8_mode = "bf16"
    eng._is_low_ram = False
    eng._is_apple10 = False
    eng.gdn_state_mode = "fp32"
    eng.kv_sketch_k = None
    eng.kv_sketch_min_len = 16384
    eng.kv_sketch_n_sinks = 16
    eng.kv_sketch_n_local = 128
    eng._use_placement_sparse = False
    eng._sparse_pool = None
    eng._resolve_kv_i8 = lambda _b, _c: "bf16"  # type: ignore[method-assign]
    eng._effective_gdn_state_mode = lambda: "fp32"  # type: ignore[method-assign]
    eng._kv_sketch_kwargs = lambda _b: {}  # type: ignore[method-assign]
    eng._acquire_growing_sparse_pool = lambda **_kw: (None, None, None)  # type: ignore[method-assign]
    eng._release_growing_sparse_cache = lambda *_a, **_kw: None  # type: ignore[method-assign]
    eng._make_model_cache = lambda **kw: model.make_cache(**kw)  # type: ignore[method-assign]

    def _select_greedy(
        h_2d: mx.array,
        need_rows: list[int],
        _row_count: int,
        *,
        grammars: Any,
        matchers: Any,
        collect_telemetry: bool,
        **_kw: Any,
    ) -> tuple[dict[int, int], dict[int, dict[str, float] | None], int]:
        if not need_rows:
            mx.eval(h_2d)
            return {}, {}, 0
        logits = model.project_logits(h_2d[:, None, :])[:, 0, :].astype(mx.float32)
        mx.eval(h_2d, logits)
        arr = np.asarray(logits)
        tids: dict[int, int] = {}
        tels: dict[int, dict[str, float] | None] = {}
        for r in need_rows:
            g = grammars[r]
            if g is not None:
                tid, _ = g.pick_valid_token(matchers[r], arr[r], int(np.argmax(arr[r])))
            else:
                tid = 20 + int(np.argmax(arr[r, 20:120]))
            tids[r] = int(tid)
            tels[r] = {"logprob": float(arr[r, tid])} if collect_telemetry else None
        return tids, tels, 0

    eng._select_tokens_from_hidden = _select_greedy  # type: ignore[method-assign]
    eng._finalize_item = lambda **kw: {  # type: ignore[method-assign]
        "answer_ids": list(kw["answer_ids"]),
        "hit_max_tokens": bool(kw["hit_max_tokens"]),
        "telemetry": list(kw["telemetry"]) if kw["telemetry"] is not None else None,
    }

    prefix = [10, 11, 12, 13, 14, 15]
    pc = model.make_cache(kv_step=32, kv_i8="bf16", gdn_state_mode="fp32")
    model.forward_hidden(mx.array([prefix], dtype=mx.int32), pc, attn_mask="causal")
    snap = snapshot_hybrid_cache(prefix, pc, compress_gdn_int8=False)

    sufs = [[20, 21], [22, 23, 24], [25], [26, 27, 28, 29], [30, 31], [32, 33, 34]]
    prompts = [prefix + s for s in sufs]
    scheds = [
        ([[]], 1),
        ([[40]], 1),
        ([[41, 42]], 1),
        ([[43]], 1),
        ([[50, 51, 52, 53, 54], [85, 86], []], 3),
        ([list(range(60, 78)), [87, 88], []], 3),
    ]

    def _run_wave(k_max: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
        grams = [_FakeGrammar(sp_list, stop_after_steps=st) for sp_list, st in scheds]
        ws: dict[str, int] = {}
        items = eng._decode_wave_batched(
            prompts,
            prefix_snap=snap,
            wave_suffix_ids=sufs,
            grammars=grams,  # type: ignore[arg-type]
            schema_objs=[None] * len(prompts),
            max_tokens=64,
            temperature=0.0,
            collect_telemetry=True,
            compact_active=True,
            ff_coalesce_max_tokens=k_max,
            wave_stats=ws,
        )
        return items, ws  # type: ignore[return-value]

    # Env kill-switch check
    monkeypatch.setenv("FAST_QWEN3_STATIC_FF_COALESCE_MAX", "1")
    ws_env: dict[str, int] = {}
    items_env = eng._decode_wave_batched(
        prompts,
        prefix_snap=snap,
        wave_suffix_ids=sufs,
        grammars=[_FakeGrammar(sp_list, stop_after_steps=st) for sp_list, st in scheds],  # type: ignore[arg-type]
        schema_objs=[None] * len(prompts),
        max_tokens=64,
        temperature=0.0,
        collect_telemetry=True,
        compact_active=True,
        wave_stats=ws_env,
    )
    assert ws_env.get("static_varlen_steps", 0) == 0
    monkeypatch.delenv("FAST_QWEN3_STATIC_FF_COALESCE_MAX", raising=False)

    items_t1, ws_t1 = _run_wave(1)
    items_32, ws_32 = _run_wave(32)
    assert items_t1 == items_env
    assert len(items_32) == len(items_t1)
    for it_32, it_t1 in zip(items_32, items_t1):
        assert it_32["answer_ids"] == it_t1["answer_ids"]
        assert it_32["hit_max_tokens"] == it_t1["hit_max_tokens"]
        assert it_32["telemetry"] is not None and it_t1["telemetry"] is not None
        assert len(it_32["telemetry"]) == len(it_t1["telemetry"]) > 0
        for tc, tb in zip(it_32["telemetry"], it_t1["telemetry"]):
            assert abs(float(tc["logprob"]) - float(tb["logprob"])) <= 2e-2
    assert ws_32["static_varlen_steps"] > 0
    assert ws_32["ff_coalesced_tokens"] >= 20
    assert ws_32["llm_steps"] < ws_t1["llm_steps"]


def test_forward_hidden_static_varlen_lora_and_moe_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LoRA adapters and SparseMoeBlock produce exact B=1 T=1 parity under forward_hidden_static_varlen."""
    # 1) Dense model with LoRA attached on both GDN and FullAttention layers
    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    weights = _make_synthetic_qwen3_weights(cfg, seed=8606)
    model = FastQwen3Model(cfg, weights)
    rng = np.random.default_rng(123)
    for layer in model.layers:
        if layer.is_linear:
            la = layer.linear_attn
            la.set_lora(
                qkv=(
                    mx.array(rng.standard_normal((4, cfg.hidden_size)) * 0.05, dtype=mx.bfloat16),
                    mx.array(rng.standard_normal((la.conv_dim, 4)) * 0.05, dtype=mx.bfloat16),
                    0.5,
                ),
                out=(
                    mx.array(rng.standard_normal((4, la.value_dim)) * 0.05, dtype=mx.bfloat16),
                    mx.array(rng.standard_normal((cfg.hidden_size, 4)) * 0.05, dtype=mx.bfloat16),
                    0.5,
                ),
            )
        else:
            sa = layer.self_attn
            sa.set_lora(
                q=(
                    mx.array(rng.standard_normal((4, cfg.hidden_size)) * 0.05, dtype=mx.bfloat16),
                    mx.array(rng.standard_normal((2 * sa.q_dim, 4)) * 0.05, dtype=mx.bfloat16),
                    0.5,
                ),
                o=(
                    mx.array(rng.standard_normal((4, sa.q_dim)) * 0.05, dtype=mx.bfloat16),
                    mx.array(rng.standard_normal((cfg.hidden_size, 4)) * 0.05, dtype=mx.bfloat16),
                    0.5,
                ),
            )

    prompts = [[10, 11, 12], [20, 21, 22, 23]]
    spans = [[30, 31, 32, 33], [40]]
    padded = [prompts[0] + [0], prompts[1]]
    v2d = mx.array([[[1.0], [1.0], [1.0], [0.0]], [[1.0], [1.0], [1.0], [1.0]]], dtype=mx.bfloat16)
    is_gpu = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    checks: list[tuple[str | None, float]] = [("0", 5e-2), (None, 0.12)] if is_gpu else [(None, 5e-2)]
    lora_refs = [_run_b1_reference_hidden(model, prompts[r], spans[r]) for r in range(2)]
    for gdn_env, tol in checks:
        if gdn_env is None:
            monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
        else:
            monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", gdn_env)
        c_bat = model.make_cache(kv_step=32, kv_i8="bf16", gdn_state_mode="fp32")
        model.forward_hidden(mx.array(padded, dtype=mx.int32), c_bat, valid_token_scale=v2d, valid_lengths=mx.array([3, 4], dtype=mx.int32), attn_mask="causal")
        h_lora = forward_hidden_static_varlen(
            model,
            c_bat,
            [t for row in spans for t in row],
            active_rows=[0, 1],
            step_lens=[len(row) for row in spans],
            kv_local_ends=[3, 4],
            rope_start_positions=[3, 4],
            cur_b=2,
        )
        mx.eval(h_lora)
        for r in range(2):
            a = h_lora[r].astype(mx.float32)
            b = lora_refs[r].astype(mx.float32)
            diff = float(mx.max(mx.abs(a - b)).item())
            cos = float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)) + 1e-12)).item())
            assert diff <= tol and cos >= 0.9995, (
                f"LoRA parity mismatch (metal_env={gdn_env}) row {r}: max_diff={diff:.5f}, cos={cos:.6f}"
            )

    # 2) SparseMoeBlock model
    moe_cfg = _small_moe_cfg(vocab_size=320)
    moe_w = _make_synthetic_moe_weights(moe_cfg, seed=8607)
    moe_model = FastQwen3Model(moe_cfg, moe_w)
    moe_refs = [_run_b1_reference_hidden(moe_model, prompts[r], spans[r]) for r in range(2)]
    for gdn_env, tol in checks:
        if gdn_env is None:
            monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
        else:
            monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", gdn_env)
        c_moe = moe_model.make_cache(kv_step=32, kv_i8="bf16", gdn_state_mode="fp32")
        moe_model.forward_hidden(mx.array(padded, dtype=mx.int32), c_moe, valid_token_scale=v2d, valid_lengths=mx.array([3, 4], dtype=mx.int32), attn_mask="causal")
        h_moe = forward_hidden_static_varlen(
            moe_model,
            c_moe,
            [t for row in spans for t in row],
            active_rows=[0, 1],
            step_lens=[len(row) for row in spans],
            kv_local_ends=[3, 4],
            rope_start_positions=[3, 4],
            cur_b=2,
        )
        mx.eval(h_moe)
        for r in range(2):
            a = h_moe[r].astype(mx.float32)
            b = moe_refs[r].astype(mx.float32)
            diff = float(mx.max(mx.abs(a - b)).item())
            cos = float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)) + 1e-12)).item())
            min_cos = 0.9995 if gdn_env == "0" else 0.999
            assert diff <= tol and cos >= min_cos, (
                f"MoE parity mismatch (metal_env={gdn_env}) row {r}: max_diff={diff:.5f}, cos={cos:.6f}"
            )


def test_static_varlen_config_budget_and_precondition_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate defaults, env overrides, budget fair water-filling, and precondition ValueErrors."""
    monkeypatch.delenv("FAST_QWEN3_STATIC_FF_COALESCE_MAX", raising=False)
    monkeypatch.delenv("FAST_QWEN3_STATIC_FF_COALESCE_BUDGET", raising=False)
    assert DEFAULT_STATIC_FF_COALESCE_MAX == 32
    assert resolve_static_ff_coalesce_max(None) == 32
    assert resolve_static_ff_coalesce_budget(None, batch_size=4) == 128
    assert resolve_static_ff_coalesce_budget(None, batch_size=8) == 256
    assert resolve_static_ff_coalesce_budget(None, batch_size=32) == 512

    monkeypatch.setenv("FAST_QWEN3_STATIC_FF_COALESCE_MAX", "1")
    assert resolve_static_ff_coalesce_max(None) == 1
    monkeypatch.setenv("FAST_QWEN3_STATIC_FF_COALESCE_MAX", "not_an_int")
    with pytest.raises(ValueError, match="FAST_QWEN3_STATIC_FF_COALESCE_MAX"):
        resolve_static_ff_coalesce_max(None)
    monkeypatch.delenv("FAST_QWEN3_STATIC_FF_COALESCE_MAX", raising=False)

    with pytest.raises(ValueError):
        resolve_static_ff_coalesce_max(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        resolve_static_ff_coalesce_budget(False, batch_size=4)  # type: ignore[arg-type]

    # Budget water-filling + budget < B_act safe floor (1 token/row, no infinite loop!)
    assert plan_static_varlen_step([1, 20, 5, 10], max_tokens_per_row=32, token_budget=16) == [1, 5, 5, 5]
    assert plan_static_varlen_step([1, 20, 5, 10], max_tokens_per_row=32, token_budget=2) == [1, 1, 1, 1]
    assert plan_static_varlen_step([10, 10], max_tokens_per_row=32, token_budget=64, row_rem_caps=[3, 8]) == [3, 8]
    with pytest.raises(ValueError, match="remaining KV capacity"):
        plan_static_varlen_step([4], max_tokens_per_row=32, token_budget=64, row_rem_caps=[0])

    # Precondition guards on forward_hidden_static_varlen
    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=8608))
    cache = model.make_cache(kv_step=32, kv_i8="bf16", gdn_state_mode="fp32")
    assert not can_use_static_varlen_for_cache(cache, model=SimpleNamespace())
    assert forward_hidden_static_varlen(
        model, cache, [], active_rows=[], step_lens=[], kv_local_ends=[0, 0], cur_b=2
    ).shape == (0, cfg.hidden_size)
    with pytest.raises(ValueError, match="unique"):
        forward_hidden_static_varlen(
            model, cache, [10, 11], active_rows=[0, 0], step_lens=[1, 1], kv_local_ends=[0, 0], cur_b=2
        )
    with pytest.raises(ValueError, match="out of bounds"):
        forward_hidden_static_varlen(
            model, cache, [10], active_rows=[2], step_lens=[1], kv_local_ends=[0, 0], cur_b=2
        )
    with pytest.raises(ValueError, match="must be >= 1"):
        forward_hidden_static_varlen(
            model, cache, [], active_rows=[0], step_lens=[0], kv_local_ends=[0], cur_b=1
        )
    with pytest.raises(ValueError, match="flat_token_ids length"):
        forward_hidden_static_varlen(
            model, cache, [10], active_rows=[0], step_lens=[2], kv_local_ends=[0], cur_b=1
        )


def test_forward_hidden_static_varlen_noncontig_slice_chunked_and_b1_shared_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero-copy contiguous sub-slice, zero-copy full-batch non-contiguous BF16, chunked Hydragen, and B=1 flush."""
    monkeypatch.setenv("FAST_QWEN3_USE_GDN_METAL", "0")
    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=8610))

    suffixes = [[20, 21, 22], [30, 31, 32, 33, 34, 35], [40, 41, 42, 43], [50, 51, 52, 53, 54]]
    suf_lens = [len(s) for s in suffixes]
    max_s = max(suf_lens)
    padded = [s + [0] * (max_s - len(s)) for s in suffixes]
    v2d = np.zeros((4, max_s, 1), dtype=np.float32)
    for i, sl in enumerate(suf_lens):
        v2d[i, :sl, 0] = 1.0

    # Spy on mx.take to verify zero-copy KV (no 4D KV gather!) on contiguous sub-slice [1, 2]
    # and on non-contiguous active subset [0, 2, 3] (b_act=3 > eff_cur_b // 2).
    orig_take = mx.take
    kv_take_calls: list[tuple[tuple[int, ...], int]] = []

    def _spy_take(a: mx.array, indices: Any, axis: int | None = None) -> mx.array:
        if a.ndim == 4 and axis == 0:
            kv_take_calls.append((tuple(int(d) for d in a.shape), int(axis)))
        return orig_take(a, indices, axis=axis)

    monkeypatch.setattr(mx, "take", _spy_take)

    # 1) Non-contiguous [0, 2, 3] (b_act=3 > 4//2 -> zero-copy full-batch BF16 SDPA, 0 4D KV takes!)
    c_nc = model.make_cache(kv_step=64, kv_i8="bf16", gdn_state_mode="fp32")
    model.forward_hidden(
        mx.array(padded, dtype=mx.int32),
        c_nc,
        valid_token_scale=mx.array(v2d, dtype=mx.bfloat16),
        valid_lengths=mx.array(suf_lens, dtype=mx.int32),
        attn_mask="causal",
    )
    kv_take_calls.clear()
    nc_rows = [0, 2, 3]
    nc_toks = [[60, 61, 62], [70], [80, 81, 82, 83, 84]]
    h_nc = forward_hidden_static_varlen(
        model,
        c_nc,
        [t for row in nc_toks for t in row],
        active_rows=nc_rows,
        step_lens=[len(row) for row in nc_toks],
        kv_local_ends=list(suf_lens),
        rope_start_positions=[suf_lens[r] for r in nc_rows],
        cur_b=4,
    )
    mx.eval(h_nc)
    assert kv_take_calls == [], f"Expected zero 4D KV copies on non-contig b_act>B/2, saw {kv_take_calls}"
    for pos, r in enumerate(nc_rows):
        ref = _run_b1_reference_hidden(model, suffixes[r], nc_toks[pos])
        diff = float(mx.max(mx.abs(h_nc[pos].astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff <= 5e-2, f"Non-contig [0,2,3] row {r} diff={diff:.5f}"

    # 2) Contiguous sub-slice [1, 2] (is_contig_slice=True, is_contig_full=False -> 0 4D KV takes!)
    c_cs = model.make_cache(kv_step=64, kv_i8="bf16", gdn_state_mode="fp32")
    model.forward_hidden(
        mx.array(padded, dtype=mx.int32),
        c_cs,
        valid_token_scale=mx.array(v2d, dtype=mx.bfloat16),
        valid_lengths=mx.array(suf_lens, dtype=mx.int32),
        attn_mask="causal",
    )
    kv_take_calls.clear()
    cs_rows = [1, 2]
    cs_toks = [[90, 91, 92, 93], [100, 101]]
    h_cs = forward_hidden_static_varlen(
        model,
        c_cs,
        [t for row in cs_toks for t in row],
        active_rows=cs_rows,
        step_lens=[len(row) for row in cs_toks],
        kv_local_ends=list(suf_lens),
        rope_start_positions=[suf_lens[r] for r in cs_rows],
        cur_b=4,
    )
    mx.eval(h_cs)
    assert kv_take_calls == [], f"Expected zero 4D KV copies on contiguous sub-slice [1,2], saw {kv_take_calls}"
    for pos, r in enumerate(cs_rows):
        ref = _run_b1_reference_hidden(model, suffixes[r], cs_toks[pos])
        diff = float(mx.max(mx.abs(h_cs[pos].astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff <= 5e-2, f"Contiguous sub-slice [1,2] row {r} diff={diff:.5f}"

    # 3) Shared-prefix BF16 with `should_chunk=True` (b_act * needed_tot >= 8192) on non-contiguous [0, 2, 3]
    #    + `b_act == 1` large shared-prefix (>32 MiB concat flush) using a fast 1-layer FullAttention model.
    cfg_1l = Qwen3Config(
        hidden_size=128,
        num_hidden_layers=1,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=320,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        partial_rotary_factor=0.25,
        layer_types=("full_attention",),
        tie_word_embeddings=True,
    )
    m1 = FastQwen3Model(cfg_1l, _make_synthetic_qwen3_weights(cfg_1l, seed=8611))
    pre_len = 2800
    rng = np.random.default_rng(8611)
    kp_sp = mx.array(rng.standard_normal((1, 2, pre_len, 64)).astype(np.float32) * 0.05, dtype=mx.bfloat16)
    vp_sp = mx.array(rng.standard_normal((1, 2, pre_len, 64)).astype(np.float32) * 0.05, dtype=mx.bfloat16)
    mx.eval(kp_sp, vp_sp)

    c_sp = m1.make_cache(kv_step=64, kv_i8="bf16", gdn_state_mode="fp32")
    c_sp[0]._shared_prefix_bf16 = (kp_sp, vp_sp)
    m1.forward_hidden(
        mx.array(padded, dtype=mx.int32),
        c_sp,
        valid_token_scale=mx.array(v2d, dtype=mx.bfloat16),
        valid_lengths=mx.array(suf_lens, dtype=mx.int32),
        attn_mask="causal",
    )
    # max_step=9 > 8 forces shared-prefix concat + should_chunk=True (3 * 2815 = 8445 >= 8192)!
    sp_rows = [0, 2, 3]
    sp_toks = [[110, 111], [120], list(range(130, 139))]
    kv_take_calls.clear()
    h_sp = forward_hidden_static_varlen(
        m1,
        c_sp,
        [t for row in sp_toks for t in row],
        active_rows=sp_rows,
        step_lens=[len(row) for row in sp_toks],
        kv_local_ends=list(suf_lens),
        rope_start_positions=[pre_len + suf_lens[r] for r in sp_rows],
        cur_b=4,
    )
    mx.eval(h_sp)
    # Verify per-chunk deferred gather occurred (never an eager full-batch take before the chunk loop)
    assert len(kv_take_calls) >= 2 and all(shape[0] == 4 for shape, _ in kv_take_calls)

    # Compare each active row against independent B=1 shared-prefix T=1 reference
    for pos, r in enumerate(sp_rows):
        c_r = m1.make_cache(kv_step=64, kv_i8="bf16", gdn_state_mode="fp32")
        c_r[0]._shared_prefix_bf16 = (kp_sp, vp_sp)
        m1.forward_hidden(mx.array([suffixes[r]], dtype=mx.int32), c_r, attn_mask="causal")
        rp = pre_len + suf_lens[r]
        h_r = None
        for tok in sp_toks[pos]:
            rt = m1.precompute_rope_trig(mx.array([[rp]], dtype=mx.int32))
            h_r = m1.forward_hidden(mx.array([[tok]], dtype=mx.int32), c_r, attn_mask="causal", rope_trig=rt)[0, -1]
            rp += 1
        assert h_r is not None
        mx.eval(h_r)
        diff = float(mx.max(mx.abs(h_sp[pos].astype(mx.float32) - h_r.astype(mx.float32))).item())
        assert diff <= 5e-2, f"Chunked shared-prefix row {r} diff={diff:.5f}"

    # 4) b_act == 1 large shared-prefix (>32 MiB concat triggers flush `mx.eval(attn_out)` with 0 4D KV takes!)
    cfg_b1 = Qwen3Config(
        hidden_size=128,
        num_hidden_layers=1,
        intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=320,
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        partial_rotary_factor=0.25,
        layer_types=("full_attention",),
        tie_word_embeddings=True,
    )
    w_b1 = {k: v.astype(mx.float32) for k, v in _make_synthetic_qwen3_weights(cfg_b1, seed=8612).items()}
    m_b1 = FastQwen3Model(cfg_b1, w_b1)
    p_b1 = m_b1.parameters()

    def _to_f32(t: Any) -> None:
        if isinstance(t, dict):
            for k, v in list(t.items()):
                if isinstance(v, mx.array) and v.dtype == mx.bfloat16:
                    t[k] = v.astype(mx.float32)
                else:
                    _to_f32(v)
        elif isinstance(t, list):
            for x in t:
                _to_f32(x)

    _to_f32(p_b1)
    m_b1.update(p_b1)
    # 2 * 1 * 8 * 4205 * 128 * 4 bytes = ~34.4 MiB > 32 MiB -> triggers b_act==1 flush!
    kp_big = mx.zeros((1, 8, 4200, 128), dtype=mx.float32)
    vp_big = mx.zeros((1, 8, 4200, 128), dtype=mx.float32)
    c_big = m_b1.make_cache(kv_step=32, kv_i8="bf16", gdn_state_mode="fp32")
    c_big[0]._shared_prefix_bf16 = (kp_big, vp_big)
    m_b1.forward_hidden(mx.array([[20, 21, 22]], dtype=mx.int32), c_big, attn_mask="causal")
    eval_calls = 0
    orig_eval = mx.eval

    def _spy_eval(*args: Any, **kwargs: Any) -> Any:
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _spy_eval)
    kv_take_calls.clear()
    h_big = forward_hidden_static_varlen(
        m_b1,
        c_big,
        list(range(40, 49)),  # len=9 > 8 -> concat path with mat_nbytes > 32 MiB
        active_rows=[0],
        step_lens=[9],
        kv_local_ends=[3],
        rope_start_positions=[4203],
        cur_b=1,
    )
    assert eval_calls >= 1, "Expected >32 MiB b_act==1 shared-prefix concat to flush attn_out via mx.eval"
    assert kv_take_calls == [], f"Expected zero-copy slice for b_act==1, saw {kv_take_calls}"
    orig_eval(h_big)
    assert not bool(mx.any(mx.isnan(h_big)).item())


def test_forward_hidden_static_varlen_qcache_row_ends_guard_and_q4_sealed_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fail-closed `_qcache.row_ends` guard (zero mutation on error) and `q4_quarot` sealed-page parity."""
    cfg = _small_dense_cfg(vocab_size=320, tie=True)
    model = FastQwen3Model(cfg, _make_synthetic_qwen3_weights(cfg, seed=8613))

    # 1a) Direct caller with uniform `_qcache` (`row_ends=None`) but ragged `kv_local_ends` -> ValueError!
    c_unif = model.make_cache(kv_step=64, kv_i8="q8", gdn_state_mode="fp32")
    model.forward_hidden(mx.array([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=mx.int32), c_unif, attn_mask="causal")
    assert c_unif[3]._qcache is not None and c_unif[3]._qcache.row_ends is None
    conv0_before = mx.array(c_unif[0].conv_state)
    mx.eval(conv0_before)
    with pytest.raises(ValueError, match="row_ends=None"):
        forward_hidden_static_varlen(
            model, c_unif, [30, 31], active_rows=[0, 1], step_lens=[1, 1], kv_local_ends=[3, 4], cur_b=2
        )
    # Fail-closed before mutating layer 0 GDN cache!
    assert float(mx.max(mx.abs(c_unif[0].conv_state - conv0_before)).item()) == 0.0

    # 1b) Direct caller with ragged `_qcache.row_ends` != `kv_local_ends` -> ValueError (zero mutation)!
    c_rag = model.make_cache(kv_step=64, kv_i8="q8", gdn_state_mode="fp32")
    v2 = mx.array([[[1.0], [1.0], [1.0], [0.0]], [[1.0], [1.0], [1.0], [1.0]]], dtype=mx.bfloat16)
    model.forward_hidden(
        mx.array([[10, 11, 12, 0], [20, 21, 22, 23]], dtype=mx.int32),
        c_rag,
        valid_token_scale=v2,
        valid_lengths=mx.array([3, 4], dtype=mx.int32),
        attn_mask="causal",
    )
    assert c_rag[3]._qcache is not None and c_rag[3]._qcache.row_ends == [3, 4]
    conv0_rag_before = mx.array(c_rag[0].conv_state)
    mx.eval(conv0_rag_before)
    with pytest.raises(ValueError, match="row_ends"):
        forward_hidden_static_varlen(
            model, c_rag, [30, 31], active_rows=[0, 1], step_lens=[1, 1], kv_local_ends=[2, 4], cur_b=2
        )
    assert float(mx.max(mx.abs(c_rag[0].conv_state - conv0_rag_before)).item()) == 0.0

    # 2) `q4_quarot` with `n_sealed > 0` (`len >= 80` past Sink8+Hot32) matches B=1 T=1 reference!
    monkeypatch.delenv("FAST_QWEN3_USE_GDN_METAL", raising=False)
    p0 = [10 + (k % 80) for k in range(84)]
    p1 = [20 + (k % 80) for k in range(92)]
    prompts = [p0, p1]
    p_lens = [len(p0), len(p1)]
    max_s = max(p_lens)
    padded = [p + [0] * (max_s - len(p)) for p in prompts]
    v2_q4 = np.zeros((2, max_s, 1), dtype=np.float32)
    for i, sl in enumerate(p_lens):
        v2_q4[i, :sl, 0] = 1.0

    c_q4 = model.make_cache(kv_step=128, kv_i8="q4_quarot", gdn_state_mode="fp32")
    model.forward_hidden(
        mx.array(padded, dtype=mx.int32),
        c_q4,
        valid_token_scale=mx.array(v2_q4, dtype=mx.bfloat16),
        valid_lengths=mx.array(p_lens, dtype=mx.int32),
        attn_mask="causal",
    )
    assert c_q4[3]._qcache is not None and c_q4[3]._qcache.n_sealed > 0
    kv_ends = list(p_lens)
    rp = list(p_lens)
    step1 = [[100], list(range(110, 128))]
    step2 = [[140, 141, 142, 143, 144], [150, 151]]
    for st in (step1, step2):
        h_q4 = forward_hidden_static_varlen(
            model,
            c_q4,
            [t for row in st for t in row],
            active_rows=[0, 1],
            step_lens=[len(row) for row in st],
            kv_local_ends=kv_ends,
            rope_start_positions=rp,
            cur_b=2,
        )
        for r, row in enumerate(st):
            kv_ends[r] += len(row)
            rp[r] += len(row)
    mx.eval(h_q4)
    assert c_q4[3]._qcache.n_sealed > 0
    for r in range(2):
        ref = _run_b1_reference_hidden(
            model, prompts[r], step1[r] + step2[r], kv_i8="q4_quarot", gdn_state_mode="fp32"
        )
        a = h_q4[r].astype(mx.float32)
        b = ref.astype(mx.float32)
        diff = float(mx.max(mx.abs(a - b)).item())
        cos = float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)) + 1e-12)).item())
        assert diff <= 0.12 and cos >= 0.999, f"q4_quarot sealed parity row {r}: diff={diff:.5f}, cos={cos:.6f}"
