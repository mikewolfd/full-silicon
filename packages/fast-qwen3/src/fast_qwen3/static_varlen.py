"""Shared zero-pad packed-varlen static-wave forward pass for heterogeneous grammar FF coalescing (`fs-86zr`).

Reused by both `fast_qwen3.multimodal_batch.batched_multimodal_generate` (3D M-RoPE multimodal KIE)
and `fast_qwen3.engine.FastQwen3Engine._decode_wave_batched_impl` (1D text static waves) so neither
duplicates packed-varlen GDN dispatch, per-row KV scatter/attention, or token-budget planning.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from typing import Any

import mlx.core as mx
import numpy as np

from fast_shared._kv_decode_metal import merge_attention_lse_log2
from fast_shared.gdn_kernels import (
    GDN_BLK32_STATE_MODES,
    fused_gdn_pre_recurrence_varlen,
    gdn_delta_update_slot_indexed_varlen,
)
from fast_shared.kv_quant import (
    _bf16_sdpa_with_lse,
    get_hadamard_bank,
    kv_dequant_eval_disabled,
)

from .model import (
    DeltaSlotCache,
    FastQwen3Model,
    GatedDeltaLayer,
    GrowingKVCache,
    _apply_maybe_exact_group,
    _apply_maybe_exact_linear,
    _use_gdn_metal_override,
    apply_partial_rope_trig,
    fused_sigmoid_attn_gate,
    should_use_apple10_force_fused_sdpa,
)

DEFAULT_STATIC_FF_COALESCE_MAX: int = 32


def resolve_static_ff_coalesce_max(ff_coalesce_max_tokens: int | None = None) -> int:
    """Resolve per-row static-wave FF coalescing cap (`>= 1`; `1` disables coalescing)."""
    if ff_coalesce_max_tokens is not None:
        if isinstance(ff_coalesce_max_tokens, bool) or not isinstance(ff_coalesce_max_tokens, int):
            raise ValueError(
                f"ff_coalesce_max_tokens must be an integer or None, got {ff_coalesce_max_tokens!r}"
            )
        return max(1, int(ff_coalesce_max_tokens))
    raw = os.environ.get("FAST_QWEN3_STATIC_FF_COALESCE_MAX", "").strip()
    if not raw:
        return DEFAULT_STATIC_FF_COALESCE_MAX
    try:
        return max(1, int(raw))
    except ValueError as exc:
        raise ValueError(
            f"FAST_QWEN3_STATIC_FF_COALESCE_MAX must be an integer, got {raw!r}"
        ) from exc


def resolve_static_ff_coalesce_budget(
    ff_coalesce_token_budget: int | None = None,
    *,
    batch_size: int,
) -> int:
    """Resolve total packed-token budget per static-wave step (`>= 1`, bounded at prefill chunk `512`)."""
    default_budget = min(512, max(128, 32 * max(1, int(batch_size))))
    if ff_coalesce_token_budget is not None:
        if isinstance(ff_coalesce_token_budget, bool) or not isinstance(ff_coalesce_token_budget, int):
            raise ValueError(
                f"ff_coalesce_token_budget must be an integer or None, got {ff_coalesce_token_budget!r}"
            )
        return max(1, int(ff_coalesce_token_budget))
    raw = os.environ.get("FAST_QWEN3_STATIC_FF_COALESCE_BUDGET", "").strip()
    if not raw:
        return default_budget
    try:
        return max(1, int(raw))
    except ValueError as exc:
        raise ValueError(
            f"FAST_QWEN3_STATIC_FF_COALESCE_BUDGET must be an integer, got {raw!r}"
        ) from exc


def plan_static_varlen_step(
    queue_lens: Sequence[int],
    *,
    max_tokens_per_row: int,
    token_budget: int,
    row_rem_caps: Sequence[int] | None = None,
) -> list[int]:
    """Compute per-active-row token spans bounded by `max_tokens_per_row`, `row_rem_caps`, and `token_budget`."""
    b_act = len(queue_lens)
    if b_act == 0:
        return []
    cap_per_row = max(1, int(max_tokens_per_row))
    budget = max(1, int(token_budget))
    if row_rem_caps is not None and len(row_rem_caps) != b_act:
        raise ValueError(f"row_rem_caps len {len(row_rem_caps)} != queue_lens len {b_act}")

    step_lens: list[int] = []
    max_step = 1
    for r in range(b_act):
        q_len = int(queue_lens[r])
        if q_len < 1:
            raise ValueError(f"Active row {r} has empty pending queue (len={q_len})")
        take_r = min(q_len, cap_per_row)
        if row_rem_caps is not None:
            rem_cap = int(row_rem_caps[r])
            if rem_cap < 1:
                raise ValueError(f"Active row {r} remaining KV capacity {rem_cap} < 1")
            take_r = min(take_r, rem_cap)
        step_lens.append(take_r)
        if take_r > max_step:
            max_step = take_r

    if max_step > 1:
        tot_tok = sum(step_lens)
        if tot_tok > budget:
            while tot_tok > budget:
                best_r = -1
                best_l = 1
                for r in range(b_act):
                    if step_lens[r] > best_l:
                        best_l = step_lens[r]
                        best_r = r
                if best_r < 0:
                    break
                step_lens[best_r] -= 1
                tot_tok -= 1
    return step_lens


def can_use_static_varlen_for_cache(
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
    *,
    model: Any = None,
    any_ragged: bool = False,
) -> bool:
    """Return True iff `model` (if provided) and every layer in `cache` support packed-varlen static decode."""
    if not cache:
        return False
    if model is not None:
        if not isinstance(model, FastQwen3Model):
            return False
        if len(cache) != len(model.layers):
            return False
    for entry in cache:
        if isinstance(entry, DeltaSlotCache):
            if entry.record_verify_trace or entry._tree_wy_pending is not None:
                return False
        elif isinstance(entry, GrowingKVCache):
            if entry.closed:
                return False
            if entry.kv_sketch_k is not None:
                return False
            if entry._qcache is not None and any_ragged and entry._qcache.row_ends is None:
                # Ragged multimodal quantized prefill writes an explicit right-pad mask without
                # populating `row_ends`; keep that rare >=16K path on rectangular `forward_hidden`.
                return False
        else:
            return False
    return True


def static_cache_sparse_capacity(cache: Sequence[DeltaSlotCache | GrowingKVCache]) -> int | None:
    """Return the tightest placement-sparse local KV capacity across `cache`, or `None`."""
    min_cap: int | None = None
    for entry in cache:
        if isinstance(entry, GrowingKVCache) and entry.sparse_capacity is not None:
            cap_i = int(entry.sparse_capacity)
            min_cap = cap_i if min_cap is None else min(min_cap, cap_i)
    return min_cap


def _ensure_delta_slot_pools(
    entry: DeltaSlotCache,
    cur_b: int,
    la: GatedDeltaLayer,
    conv_dtype: mx.Dtype,
) -> None:
    """Ensure `DeltaSlotCache` holds batch-`cur_b` pools matching `entry.state_mode`."""
    if entry._replay_ring is not None and entry._replay_ring.has_pending:
        entry.flush_replay_ring()
    if entry.conv_state is None:
        entry.conv_state = mx.zeros((cur_b, la.conv_k - 1, la.conv_dim), dtype=conv_dtype)
    elif int(entry.conv_state.shape[0]) != cur_b:
        raise ValueError(
            f"DeltaSlotCache conv_state batch {int(entry.conv_state.shape[0])} != cur_b={cur_b}"
        )

    mode = entry.state_mode
    if mode in GDN_BLK32_STATE_MODES:
        if entry.rec_codes is None or entry.rec_scales is None:
            entry.rec_codes = mx.zeros(
                (cur_b, la.num_v_heads, la.head_v_dim, la.head_k_dim), dtype=mx.int8
            )
            entry.rec_scales = mx.zeros(
                (cur_b, la.num_v_heads, la.head_v_dim, la.head_k_dim // 32), dtype=mx.bfloat16
            )
            if mode == "int8_ef4":
                entry.rec_ef = mx.zeros(
                    (cur_b, la.num_v_heads, la.head_v_dim, la.head_k_dim // 4), dtype=mx.uint16
                )
            else:
                entry.rec_ef = None
        elif mode == "int8_ef4" and entry.rec_ef is None:
            entry.rec_ef = mx.zeros(
                (cur_b, la.num_v_heads, la.head_v_dim, la.head_k_dim // 4), dtype=mx.uint16
            )
        if int(entry.rec_codes.shape[0]) != cur_b:
            raise ValueError(
                f"DeltaSlotCache rec_codes batch {int(entry.rec_codes.shape[0])} != cur_b={cur_b}"
            )
    else:
        rec_dt = mx.bfloat16 if mode == "bf16" else mx.float32
        if entry._rec_state is None:
            entry._rec_state = mx.zeros(
                (cur_b, la.num_v_heads, la.head_v_dim, la.head_k_dim), dtype=rec_dt
            )
        elif int(entry._rec_state.shape[0]) != cur_b:
            raise ValueError(
                f"DeltaSlotCache rec_state batch {int(entry._rec_state.shape[0])} != cur_b={cur_b}"
            )


def _write_delta_slot_rows(
    entry: DeltaSlotCache,
    slot_idx: mx.array,
    cs_new: mx.array,
    rec_new: mx.array | tuple[mx.array, ...],
    *,
    is_contig_full: bool,
) -> None:
    """Write updated per-row GDN `conv_state` and recurrent state back into `entry`."""
    assert entry.conv_state is not None
    cs_cast = cs_new if cs_new.dtype == entry.conv_state.dtype else cs_new.astype(entry.conv_state.dtype)
    if is_contig_full:
        entry.conv_state = cs_cast
        entry._store_rec_output(rec_new)
        return
    entry.conv_state[slot_idx] = cs_cast
    if isinstance(rec_new, tuple):
        assert entry.rec_codes is not None and entry.rec_scales is not None
        entry.rec_codes[slot_idx] = rec_new[0]
        entry.rec_scales[slot_idx] = rec_new[1]
        if len(rec_new) > 2 and entry.rec_ef is not None:
            entry.rec_ef[slot_idx] = rec_new[2]
    else:
        assert entry._rec_state is not None
        entry._rec_state[slot_idx] = (
            rec_new if rec_new.dtype == entry._rec_state.dtype else rec_new.astype(entry._rec_state.dtype)
        )


def _slice_delta_subcache_row(entry: DeltaSlotCache, row_id: int) -> DeltaSlotCache:
    """Create a 1-row `DeltaSlotCache` slice for `row_id` without unnecessary dequantization."""
    sl = slice(row_id, row_id + 1)
    cs_r = entry.conv_state[sl] if entry.conv_state is not None else None
    sub = DeltaSlotCache(conv_state=cs_r, state_mode=entry.state_mode)
    base = entry._raw_rec_base()
    if isinstance(base, tuple):
        sub._store_rec_output(tuple(p[sl] for p in base))
    elif base is not None:
        sub._store_rec_output(base[sl])
    return sub


def _build_bf16_varlen_causal_mask(
    active_list: Sequence[int],
    lens_list: Sequence[int],
    kv_local_ends: Sequence[int],
    *,
    max_step: int,
    max_kv_len: int,
    shared_prefix_len: int,
    dtype: mx.Dtype,
) -> mx.array:
    """Build additive float mask `(b_act, 1, max_step, max_kv_len)` with exact per-row causal limits."""
    b_act = len(active_list)
    q_kv_np = np.zeros((b_act, max_step), dtype=np.int32)
    for r, row_id in enumerate(active_list):
        lr = lens_list[r]
        base_pos = int(shared_prefix_len) + int(kv_local_ends[row_id])
        for j in range(lr):
            q_kv_np[r, j] = base_pos + j
        # Pad query slots (j >= lr) keep q_kv_np[r, j] = 0 -> attend to key 0 (finite softmax, then dropped).
    q_kv_arr = mx.array(q_kv_np, dtype=mx.int32)[:, None, :, None]
    k_pos = mx.arange(max_kv_len, dtype=mx.int32)[None, None, None, :]
    allow = k_pos <= q_kv_arr
    # Keep SDPA mask strictly in Q/KV float dtype (never bool/int) for fast-ir-guard --strict-bool-mask.
    return mx.where(allow, mx.array(0.0, dtype=dtype), mx.array(-float("inf"), dtype=dtype))


def forward_hidden_static_varlen(
    model: FastQwen3Model,
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
    flat_token_ids: mx.array | Sequence[int],
    *,
    active_rows: Sequence[int],
    step_lens: Sequence[int],
    kv_local_ends: Sequence[int],
    rope_start_positions: Sequence[int] | None = None,
    cur_b: int | None = None,
    exact_order: bool | None = None,
) -> mx.array:
    """Run 1 zero-pad packed-varlen static-wave decode step across `active_rows` with per-row `step_lens >= 1`.

    Packs all active rows' queued `[tid] + mid_ff` tokens into `(1, N_tok, H)` so embeddings,
    RMSNorms, QKV/Gate projections, RoPE, GDN Conv1d+SiLU+QKNorm+Recurrence, `o_proj`/`out_proj`,
    and `SwiGLUMLP`/`SparseMoeBlock` execute with zero pad tokens.

    - Supports `DeltaSlotCache` across all 4 state modes (`fp32`, `bf16`, `int8_blk32`, `int8_ef4`).
    - Supports `GrowingKVCache` in `bf16` (with or without zero-copy `_shared_prefix_bf16`) and
      quantized `q8`/`q4_quarot` (with `Sink8+Hot32`, `_shared_prefix`, and placement-sparse pages).
    - Keeps `rope_start_positions` decoupled from `kv_local_ends` so both 1D text waves and
      3D M-RoPE multimodal KIE waves (including `drop_white_patches`) share one implementation.

    Does NOT mutate caller's `kv_local_ends` sequence; callers advance `kv_local_ends[r] += step_lens[pos]`
    after return. Returns post-`model.norm` hidden states `(len(active_rows), H)` at each active row's
    final ingested token.
    """
    eff_cur_b = len(kv_local_ends) if cur_b is None else int(cur_b)
    if eff_cur_b < 0 or len(kv_local_ends) != eff_cur_b:
        raise ValueError(f"kv_local_ends length {len(kv_local_ends)} != cur_b={eff_cur_b}")
    if len(cache) != len(model.layers):
        raise ValueError(f"cache length {len(cache)} != model.layers length {len(model.layers)}")

    active_list = [int(r) for r in active_rows]
    lens_list = [int(l) for l in step_lens]
    kv_ends_list = [int(e) for e in kv_local_ends]
    b_act = len(active_list)
    if len(lens_list) != b_act:
        raise ValueError(f"Mismatched varlen lengths: active_rows={b_act}, step_lens={len(lens_list)}")
    if b_act == 0:
        return mx.zeros((0, int(model.cfg.hidden_size)), dtype=mx.bfloat16)

    for idx_e, end_val in enumerate(kv_ends_list):
        if end_val < 0:
            raise ValueError(f"kv_local_ends[{idx_e}]={end_val} must be >= 0")

    seen_rows: set[int] = set()
    for r in range(b_act):
        row_id = active_list[r]
        if row_id < 0 or row_id >= eff_cur_b:
            raise ValueError(f"active_rows[{r}]={row_id} out of bounds for cur_b={eff_cur_b}")
        if row_id in seen_rows:
            raise ValueError(f"active_rows must be unique, duplicate row {row_id}")
        seen_rows.add(row_id)

    shared_prefix_len = 0
    for entry in cache:
        if isinstance(entry, GrowingKVCache):
            shared_prefix_len = int(entry.shared_prefix_len)
            break

    if rope_start_positions is None:
        rope_starts = [shared_prefix_len + kv_ends_list[row_id] for row_id in active_list]
    else:
        rope_starts = [int(p) for p in rope_start_positions]
        if len(rope_starts) != b_act:
            raise ValueError(
                f"rope_start_positions length {len(rope_starts)} != active_rows length {b_act}"
            )

    cu_seqlens_list: list[int] = [0]
    tok_row_list: list[int] = []
    tok_off_list: list[int] = []
    flat_row_list: list[int] = []
    flat_local_pos_list: list[int] = []
    flat_rope_pos_list: list[int] = []
    last_idx_list: list[int] = []
    max_step = 0
    max_active_local_end = 0

    for r in range(b_act):
        row_id = active_list[r]
        lr = lens_list[r]
        if lr <= 0:
            raise ValueError(f"step_lens[{r}] must be >= 1, got {lr}")
        if lr > max_step:
            max_step = lr
        kv0 = kv_ends_list[row_id]
        rp0 = rope_starts[r]
        if kv0 + lr > max_active_local_end:
            max_active_local_end = kv0 + lr
        for j in range(lr):
            tok_row_list.append(r)
            tok_off_list.append(j)
            flat_row_list.append(row_id)
            flat_local_pos_list.append(kv0 + j)
            flat_rope_pos_list.append(rp0 + j)
        cu_next = cu_seqlens_list[-1] + lr
        cu_seqlens_list.append(cu_next)
        last_idx_list.append(cu_next - 1)

    n_tok = cu_seqlens_list[-1]
    toks_1d = (
        flat_token_ids.astype(mx.int32).reshape(-1)
        if isinstance(flat_token_ids, mx.array)
        else mx.array(flat_token_ids, dtype=mx.int32)
    )
    if int(toks_1d.shape[0]) != n_tok:
        raise ValueError(f"flat_token_ids length {int(toks_1d.shape[0])} != sum(step_lens)={n_tok}")

    # Validate placement-sparse capacity upfront before mutating any layer cache.
    min_sparse_cap = static_cache_sparse_capacity(cache)
    if min_sparse_cap is not None:
        for r in range(b_act):
            row_id = active_list[r]
            end_r = kv_ends_list[row_id] + lens_list[r]
            if end_r > min_sparse_cap:
                raise ValueError(
                    f"Row {row_id} varlen local KV end {end_r} exceeds sparse_capacity={min_sparse_cap}"
                )

    # Fail-closed validation of quantized `_qcache.row_ends` / `suffix_offset` before mutating any layer.
    for l_idx, entry in enumerate(cache):
        if isinstance(entry, GrowingKVCache) and entry._qcache is not None:
            qc = entry._qcache
            if qc.row_ends is not None:
                if len(qc.row_ends) != eff_cur_b or [int(x) for x in qc.row_ends] != kv_ends_list:
                    raise ValueError(
                        f"Layer {l_idx} quantized cache row_ends={qc.row_ends} != kv_local_ends={kv_ends_list}"
                    )
            elif any(e != int(qc.suffix_offset) for e in kv_ends_list):
                raise ValueError(
                    f"Layer {l_idx} quantized cache has uniform suffix_offset={int(qc.suffix_offset)} "
                    f"(row_ends=None), incompatible with ragged kv_local_ends={kv_ends_list}"
                )

    max_all_local_end = max(max(kv_ends_list, default=0), max_active_local_end)
    is_contig_full = b_act == eff_cur_b and active_list == list(range(eff_cur_b))
    is_contig_slice = active_list == list(range(active_list[0], active_list[0] + b_act))
    all_steps_equal = all(lr == max_step for lr in lens_list)
    all_active_ends_equal = all(
        (kv_ends_list[active_list[r]] + lens_list[r]) == max_active_local_end for r in range(b_act)
    )
    need_bf16_mask = not (all_steps_equal and all_active_ends_equal)

    slot_idx = mx.array(active_list, dtype=mx.int32)
    cu_arr = mx.array(cu_seqlens_list, dtype=mx.int32)
    tok_row_arr = mx.array(tok_row_list, dtype=mx.int32)
    tok_off_arr = mx.array(tok_off_list, dtype=mx.int32)
    flat_row_arr = mx.array(flat_row_list, dtype=mx.int32)
    flat_local_pos_arr = mx.array(flat_local_pos_list, dtype=mx.int32)
    flat_rope_pos_arr = mx.array(flat_rope_pos_list, dtype=mx.int32)
    last_idx_arr = mx.array(last_idx_list, dtype=mx.int32)

    pad_src_act_arr: mx.array | None = None
    unpad_act_arr: mx.array | None = None
    if not all_steps_equal:
        pad_src_act: list[int] = []
        unpad_act: list[int] = []
        for r in range(b_act):
            s0 = cu_seqlens_list[r]
            lr = lens_list[r]
            for j in range(max_step):
                pad_src_act.append(s0 + j if j < lr else 0)
            for j in range(lr):
                unpad_act.append(r * max_step + j)
        pad_src_act_arr = mx.array(pad_src_act, dtype=mx.int32)
        unpad_act_arr = mx.array(unpad_act, dtype=mx.int32)

    # Precompute full-batch pack/unpack tables when any layer uses `_qcache` OR when `active_list`
    # is non-contiguous (enabling zero-copy full-batch BF16 KV attention without `mx.take` on KV).
    has_any_qcache = any(
        isinstance(c, GrowingKVCache) and c._qcache is not None for c in cache
    )
    row_step_lens_full: list[int] | None = None
    pad_src_full_arr: mx.array | None = None
    unpad_full_arr: mx.array | None = None
    if has_any_qcache or (not is_contig_slice):
        row_step_lens_full = [0] * eff_cur_b
        row_to_cu_start: dict[int, int] = {}
        for r, row_id in enumerate(active_list):
            row_step_lens_full[row_id] = lens_list[r]
            row_to_cu_start[row_id] = cu_seqlens_list[r]
        if not (is_contig_full and all_steps_equal):
            pad_src_full: list[int] = []
            for row_id in range(eff_cur_b):
                lr = row_step_lens_full[row_id]
                s0 = row_to_cu_start.get(row_id, 0)
                for j in range(max_step):
                    pad_src_full.append(s0 + j if j < lr else 0)
            unpad_full: list[int] = []
            for r, row_id in enumerate(active_list):
                lr = lens_list[r]
                for j in range(lr):
                    unpad_full.append(row_id * max_step + j)
            pad_src_full_arr = mx.array(pad_src_full, dtype=mx.int32)
            unpad_full_arr = mx.array(unpad_full, dtype=mx.int32)

    h = model.embed_tokens(toks_1d[None, :])
    cos_a, sin_a = model.precompute_rope_trig(flat_rope_pos_arr[None, :])

    # Cache BF16 attention masks across all FullAttention layers (computed at most once per step).
    bf16_local_mask_cache: dict[mx.Dtype, mx.array] = {}
    bf16_full_local_mask_cache: dict[mx.Dtype, mx.array] = {}
    bf16_total_mask_cache: dict[tuple[mx.Dtype, int], mx.array] = {}
    kv_head_idx_cache: dict[int, mx.array] = {}

    env_metal = _use_gdn_metal_override()
    use_slot_gdn = bool(
        mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    )

    for layer, entry in zip(model.layers, cache):
        if layer.is_linear:
            assert isinstance(entry, DeltaSlotCache)
            la = layer.linear_attn
            _ensure_delta_slot_pools(entry, eff_cur_b, la, h.dtype)
            assert entry.conv_state is not None
            use_gdn_kernel = (
                entry.state_mode in GDN_BLK32_STATE_MODES
                or (entry.state_mode in ("bf16", "fp32") and env_metal is not False)
                or (env_metal is True)
            )
            b1_route_exact_gdn = bool(
                b_act == 1 and (exact_order is True or entry.state_mode != "int8_blk32")
            )
            can_fused_gdn = bool(
                use_slot_gdn
                and (not b1_route_exact_gdn)
                and use_gdn_kernel
                and int(entry.conv_state.shape[1]) == 3
                and la.conv_k == 4
                and la.head_k_dim == la.head_v_dim
                and la.head_k_dim >= 32
                and (la.head_k_dim % 32) == 0
                and h.dtype in (mx.bfloat16, mx.float16)
            )
            if can_fused_gdn:
                ins = _apply_maybe_exact_group(la.in_group, layer.input_layernorm(h))
                qkv_2d = ins["qkv"][0]
                z = ins["z"].reshape(1, n_tok, la.num_v_heads, la.head_v_dim)
                b_2d = ins["b"][0]
                a_2d = ins["a"][0]
                cw_raw = la.conv1d.weight
                cached_id = getattr(la, "_conv_w_2d_src_id", None)
                cw_2d = getattr(la, "_conv_w_2d_cached", None)
                if cw_2d is None or cached_id != id(cw_raw):
                    cw_2d = mx.contiguous(cw_raw[:, :, 0])
                    la._conv_w_2d_cached = cw_2d
                    la._conv_w_2d_src_id = id(cw_raw)

                q_g, k_g, v_g, g_g, beta_g, cs_new = fused_gdn_pre_recurrence_varlen(
                    qkv_2d,
                    entry.conv_state,
                    slot_idx,
                    cu_arr,
                    tok_row_arr,
                    tok_off_arr,
                    cw_2d,
                    a_2d,
                    b_2d,
                    la.A_log,
                    la.dt_bias,
                    hk=la.num_k_heads,
                    hv=la.num_v_heads,
                    head_dim=la.head_k_dim,
                    inv_scale=la._inv_scale,
                    rms_eps=la._rms_eps,
                    conv_w_contiguous=True,
                    all_nonempty=True,
                )
                y_g, rec_new = gdn_delta_update_slot_indexed_varlen(
                    q_g,
                    k_g,
                    v_g,
                    g_g,
                    beta_g,
                    slot_idx,
                    cu_arr,
                    max_seq_len=max_step,
                    codes_pool=entry.rec_codes,
                    scales_pool=entry.rec_scales,
                    ef_pool=entry.rec_ef,
                    state_pool=entry._rec_state,
                    state_mode=entry.state_mode,
                    exact_order=bool(exact_order is True),
                )
                _write_delta_slot_rows(
                    entry, slot_idx, cs_new, rec_new, is_contig_full=is_contig_full
                )
                normed = la.norm(y_g[None], z).reshape(1, n_tok, la.value_dim)
                delta = _apply_maybe_exact_linear(la.out_proj, normed)
                if la._out_lora is not None:
                    la_t, lb_t, sc = la._out_lora
                    delta = delta + (
                        mx.matmul(mx.matmul(normed.astype(mx.bfloat16), la_t), lb_t) * sc
                    ).astype(delta.dtype)
                h = h + delta
            else:
                x_norm = layer.input_layernorm(h)
                eff_ex = True if (b_act == 1 and exact_order is None) else exact_order
                out_parts: list[mx.array] = []
                for r, row_id in enumerate(active_list):
                    s0, s1 = cu_seqlens_list[r], cu_seqlens_list[r + 1]
                    sub_c = _slice_delta_subcache_row(entry, row_id)
                    out_r = la(x_norm[:, s0:s1, :], sub_c, exact_order=eff_ex)
                    assert sub_c.conv_state is not None
                    sub_rec = sub_c._raw_rec_base()
                    assert sub_rec is not None
                    _write_delta_slot_rows(
                        entry,
                        mx.array([row_id], dtype=mx.int32),
                        sub_c.conv_state,
                        sub_rec,
                        is_contig_full=(eff_cur_b == 1 and row_id == 0),
                    )
                    out_parts.append(out_r)
                h = h + (out_parts[0] if len(out_parts) == 1 else mx.concatenate(out_parts, axis=1))
        else:
            assert isinstance(entry, GrowingKVCache)
            sa = layer.self_attn
            x_in = layer.input_layernorm(h)
            parts = _apply_maybe_exact_group(sa.qkvg_group, x_in)
            q = sa.q_norm(parts["q"].reshape(1, n_tok, sa.num_q_heads, sa.head_dim)).transpose(0, 2, 1, 3)
            k = sa.k_norm(parts["k"].reshape(1, n_tok, sa.num_kv_heads, sa.head_dim)).transpose(0, 2, 1, 3)
            v = parts["v"].reshape(1, n_tok, sa.num_kv_heads, sa.head_dim).transpose(0, 2, 1, 3)
            gate = parts["gate"]
            q = apply_partial_rope_trig(q, cos_a, sin_a, sa.rot_dims)
            k = apply_partial_rope_trig(k, cos_a, sin_a, sa.rot_dims)

            if entry._qcache is not None:
                if entry.use_quarot:
                    bank = get_hadamard_bank(sa.head_dim)
                    qkv = bank.transform(mx.concatenate([q, k, v], axis=1), inverse=False)
                    q, k, v = mx.split(
                        qkv, [sa.num_q_heads, sa.num_q_heads + sa.num_kv_heads], axis=1
                    )
                assert row_step_lens_full is not None
                if is_contig_full and all_steps_equal:
                    q_pad_full = q[0].reshape(sa.num_q_heads, eff_cur_b, max_step, sa.head_dim).transpose(1, 0, 2, 3)
                    k_pad_full = k[0].reshape(sa.num_kv_heads, eff_cur_b, max_step, sa.head_dim).transpose(1, 0, 2, 3)
                    v_pad_full = v[0].reshape(sa.num_kv_heads, eff_cur_b, max_step, sa.head_dim).transpose(1, 0, 2, 3)
                else:
                    assert pad_src_full_arr is not None
                    q_pad_full = (
                        mx.take(q[0], pad_src_full_arr, axis=1)
                        .reshape(sa.num_q_heads, eff_cur_b, max_step, sa.head_dim)
                        .transpose(1, 0, 2, 3)
                    )
                    k_pad_full = (
                        mx.take(k[0], pad_src_full_arr, axis=1)
                        .reshape(sa.num_kv_heads, eff_cur_b, max_step, sa.head_dim)
                        .transpose(1, 0, 2, 3)
                    )
                    v_pad_full = (
                        mx.take(v[0], pad_src_full_arr, axis=1)
                        .reshape(sa.num_kv_heads, eff_cur_b, max_step, sa.head_dim)
                        .transpose(1, 0, 2, 3)
                    )
                attn_out = entry.attend(
                    q_pad_full,
                    k_pad_full,
                    v_pad_full,
                    scale=sa.scale,
                    mask="causal",
                    use_apple10_force_fused=sa._use_apple10_force_fused,
                    allow_kv_sketch=False,
                    valid_lengths=row_step_lens_full,
                )
                if entry.use_quarot:
                    attn_out = get_hadamard_bank(sa.head_dim).transform(attn_out, inverse=True)
                attn_2d = attn_out.transpose(0, 2, 1, 3).reshape(eff_cur_b * max_step, sa.q_dim)
                if is_contig_full and all_steps_equal:
                    attn_flat = attn_2d[None, :, :]
                else:
                    assert unpad_full_arr is not None
                    attn_flat = mx.take(attn_2d, unpad_full_arr, axis=0)[None, :, :]
            else:
                # BF16 GrowingKVCache: zero-transpose scatter into contiguous per-row local KV slots.
                entry._require_open()
                prev_live_max = max(kv_ends_list, default=0)
                if entry._offset > prev_live_max:
                    entry._offset = prev_live_max
                entry._ensure_capacity(eff_cur_b, sa.num_kv_heads, max_all_local_end, sa.head_dim, k.dtype)
                assert entry.keys is not None and entry.values is not None
                h_idx = kv_head_idx_cache.get(sa.num_kv_heads)
                if h_idx is None:
                    h_idx = mx.arange(sa.num_kv_heads, dtype=mx.int32)
                    kv_head_idx_cache[sa.num_kv_heads] = h_idx
                k_src = k[0] if k.dtype == entry.keys.dtype else k[0].astype(entry.keys.dtype)
                v_src = v[0] if v.dtype == entry.values.dtype else v[0].astype(entry.values.dtype)
                entry.keys[flat_row_arr[None, :], h_idx[:, None], flat_local_pos_arr[None, :]] = k_src
                entry.values[flat_row_arr[None, :], h_idx[:, None], flat_local_pos_arr[None, :]] = v_src
                entry._offset = max_all_local_end

                elem_bytes = 4 if q.dtype == mx.float32 else 2
                loc_kv_bytes = 2 * b_act * sa.num_kv_heads * max_active_local_end * sa.head_dim * elem_bytes

                def _slice_local_kv(
                    b0: int,
                    b1: int,
                    _keys: mx.array = entry.keys,
                    _vals: mx.array = entry.values,
                ) -> tuple[mx.array, mx.array]:
                    if is_contig_slice:
                        r0 = active_list[0] + b0
                        r1 = active_list[0] + b1
                        return (
                            _keys[r0:r1, :, :max_active_local_end, :],
                            _vals[r0:r1, :, :max_active_local_end, :],
                        )
                    sub_idx = slot_idx[b0:b1]
                    return (
                        mx.take(_keys[:, :, :max_active_local_end, :], sub_idx, axis=0),
                        mx.take(_vals[:, :, :max_active_local_end, :], sub_idx, axis=0),
                    )

                use_zero_copy_full_bf16 = bool(
                    entry._shared_prefix_bf16 is None
                    and (not is_contig_slice)
                    and (b_act > (eff_cur_b // 2) or loc_kv_bytes > 32 * 1024 * 1024)
                )
                if use_zero_copy_full_bf16:
                    # Non-contiguous active subset with large local KV or >50% active rows:
                    # pad tiny `Q` up to `eff_cur_b` so `K`/`V` stay 100% zero-copy (no `mx.take` on KV).
                    assert pad_src_full_arr is not None and unpad_full_arr is not None and row_step_lens_full is not None
                    q_pad_full = (
                        mx.take(q[0], pad_src_full_arr, axis=1)
                        .reshape(sa.num_q_heads, eff_cur_b, max_step, sa.head_dim)
                        .transpose(1, 0, 2, 3)
                    )
                    k_full = entry.keys[:, :, :max_active_local_end, :]
                    v_full = entry.values[:, :, :max_active_local_end, :]
                    full_loc_mask: mx.array | None = bf16_full_local_mask_cache.get(q_pad_full.dtype)
                    if full_loc_mask is None:
                        full_loc_mask = _build_bf16_varlen_causal_mask(
                            list(range(eff_cur_b)),
                            row_step_lens_full,
                            kv_ends_list,
                            max_step=max_step,
                            max_kv_len=max_active_local_end,
                            shared_prefix_len=0,
                            dtype=q_pad_full.dtype,
                        )
                        bf16_full_local_mask_cache[q_pad_full.dtype] = full_loc_mask
                    if should_use_apple10_force_fused_sdpa(sa._use_apple10_force_fused, q_pad_full, k_full):
                        attn_out = mx.fast.scaled_dot_product_attention(
                            q_pad_full, k_full, v_full, scale=sa.scale, mask=full_loc_mask, force_fused=True
                        )
                    else:
                        attn_out = mx.fast.scaled_dot_product_attention(
                            q_pad_full, k_full, v_full, scale=sa.scale, mask=full_loc_mask
                        )
                    attn_2d = attn_out.transpose(0, 2, 1, 3).reshape(eff_cur_b * max_step, sa.q_dim)
                    attn_flat = mx.take(attn_2d, unpad_full_arr, axis=0)[None, :, :]
                else:
                    if all_steps_equal:
                        q_pad = q[0].reshape(sa.num_q_heads, b_act, max_step, sa.head_dim).transpose(1, 0, 2, 3)
                    else:
                        assert pad_src_act_arr is not None
                        q_pad = (
                            mx.take(q[0], pad_src_act_arr, axis=1)
                            .reshape(sa.num_q_heads, b_act, max_step, sa.head_dim)
                            .transpose(1, 0, 2, 3)
                        )

                    if need_bf16_mask:
                        loc_mask: str | mx.array | None = bf16_local_mask_cache.get(q_pad.dtype)
                        if loc_mask is None:
                            loc_mask = _build_bf16_varlen_causal_mask(
                                active_list,
                                lens_list,
                                kv_ends_list,
                                max_step=max_step,
                                max_kv_len=max_active_local_end,
                                shared_prefix_len=0,
                                dtype=q_pad.dtype,
                            )
                            bf16_local_mask_cache[q_pad.dtype] = loc_mask
                    else:
                        loc_mask = None if max_step == 1 else "causal"

                    if entry._shared_prefix_bf16 is not None:
                        kp, vp = entry._shared_prefix_bf16
                        pre_len = int(kp.shape[2])
                        needed_tot = pre_len + max_active_local_end
                        est_scores = b_act * sa.num_q_heads * max_step * needed_tot
                        mat_nbytes = 2 * b_act * sa.num_kv_heads * needed_tot * sa.head_dim * elem_bytes
                        if (
                            max_step <= 8
                            and est_scores <= 2_097_152
                            and (is_contig_slice or loc_kv_bytes <= 32 * 1024 * 1024)
                        ):
                            k_loc, v_loc = _slice_local_kv(0, b_act)
                            o_pre, lse_pre = _bf16_sdpa_with_lse(q_pad, kp, vp, scale=sa.scale, mask=None)
                            o_loc, lse_loc = _bf16_sdpa_with_lse(
                                q_pad, k_loc, v_loc, scale=sa.scale, mask=loc_mask
                            )
                            del k_loc, v_loc
                            attn_out = merge_attention_lse_log2(
                                o_pre, lse_pre, o_loc, lse_loc, out_dtype=q_pad.dtype
                            )
                        else:
                            if need_bf16_mask:
                                tot_key = (q_pad.dtype, pre_len)
                                tot_mask: str | mx.array | None = bf16_total_mask_cache.get(tot_key)
                                if tot_mask is None:
                                    tot_mask = _build_bf16_varlen_causal_mask(
                                        active_list,
                                        lens_list,
                                        kv_ends_list,
                                        max_step=max_step,
                                        max_kv_len=needed_tot,
                                        shared_prefix_len=pre_len,
                                        dtype=q_pad.dtype,
                                    )
                                    bf16_total_mask_cache[tot_key] = tot_mask
                            else:
                                tot_mask = None if max_step == 1 else "causal"

                            should_chunk = (
                                b_act > 1
                                and (not kv_dequant_eval_disabled())
                                and (b_act * needed_tot >= 8192 or mat_nbytes > 32 * 1024 * 1024)
                            )
                            force_fused_d256 = should_use_apple10_force_fused_sdpa(
                                sa._use_apple10_force_fused, q_pad, entry.keys
                            )
                            if should_chunk:
                                row_bytes = max(1, 2 * sa.num_kv_heads * needed_tot * sa.head_dim * elem_bytes)
                                b_chunk = max(1, (32 * 1024 * 1024) // row_bytes)
                                out_chunks: list[mx.array] = []
                                for b0 in range(0, b_act, b_chunk):
                                    b1 = min(b_act, b0 + b_chunk)
                                    bc = b1 - b0
                                    kp_b = (
                                        mx.broadcast_to(kp, (bc, sa.num_kv_heads, pre_len, sa.head_dim))
                                        if bc > 1
                                        else kp
                                    )
                                    vp_b = (
                                        mx.broadcast_to(vp, (bc, sa.num_kv_heads, pre_len, sa.head_dim))
                                        if bc > 1
                                        else vp
                                    )
                                    # Defer per-chunk local KV gather/slice until inside the bounded 32 MiB loop.
                                    k_loc_ch, v_loc_ch = _slice_local_kv(b0, b1)
                                    k_ch = mx.concatenate([kp_b, k_loc_ch], axis=2)
                                    v_ch = mx.concatenate([vp_b, v_loc_ch], axis=2)
                                    del k_loc_ch, v_loc_ch
                                    m_ch: str | mx.array | None = (
                                        tot_mask[b0:b1]
                                        if (
                                            isinstance(tot_mask, mx.array)
                                            and tot_mask.ndim >= 1
                                            and int(tot_mask.shape[0]) == b_act
                                        )
                                        else tot_mask
                                    )
                                    if force_fused_d256:
                                        out_ch = mx.fast.scaled_dot_product_attention(
                                            q_pad[b0:b1], k_ch, v_ch, scale=sa.scale, mask=m_ch, force_fused=True
                                        )
                                    else:
                                        out_ch = mx.fast.scaled_dot_product_attention(
                                            q_pad[b0:b1], k_ch, v_ch, scale=sa.scale, mask=m_ch
                                        )
                                    del k_ch, v_ch
                                    mx.eval(out_ch)  # guard: allow-eval
                                    out_chunks.append(out_ch)
                                attn_out = mx.concatenate(out_chunks, axis=0)
                            else:
                                kp_b = (
                                    mx.broadcast_to(kp, (b_act, sa.num_kv_heads, pre_len, sa.head_dim))
                                    if b_act > 1
                                    else kp
                                )
                                vp_b = (
                                    mx.broadcast_to(vp, (b_act, sa.num_kv_heads, pre_len, sa.head_dim))
                                    if b_act > 1
                                    else vp
                                )
                                k_loc, v_loc = _slice_local_kv(0, b_act)
                                k_all_sp = mx.concatenate([kp_b, k_loc], axis=2)
                                v_all_sp = mx.concatenate([vp_b, v_loc], axis=2)
                                del k_loc, v_loc
                                if force_fused_d256:
                                    attn_out = mx.fast.scaled_dot_product_attention(
                                        q_pad, k_all_sp, v_all_sp, scale=sa.scale, mask=tot_mask, force_fused=True
                                    )
                                else:
                                    attn_out = mx.fast.scaled_dot_product_attention(
                                        q_pad, k_all_sp, v_all_sp, scale=sa.scale, mask=tot_mask
                                    )
                                del k_all_sp, v_all_sp
                                if mat_nbytes > 32 * 1024 * 1024 and (not kv_dequant_eval_disabled()):
                                    # Flush >32 MiB single-row shared-prefix concat so layers do not stack in one lazy graph.
                                    mx.eval(attn_out)  # guard: allow-eval
                    else:
                        k_loc, v_loc = _slice_local_kv(0, b_act)
                        if should_use_apple10_force_fused_sdpa(sa._use_apple10_force_fused, q_pad, k_loc):
                            attn_out = mx.fast.scaled_dot_product_attention(
                                q_pad, k_loc, v_loc, scale=sa.scale, mask=loc_mask, force_fused=True
                            )
                        else:
                            attn_out = mx.fast.scaled_dot_product_attention(
                                q_pad, k_loc, v_loc, scale=sa.scale, mask=loc_mask
                            )
                        del k_loc, v_loc

                    attn_2d = attn_out.transpose(0, 2, 1, 3).reshape(b_act * max_step, sa.q_dim)
                    if all_steps_equal:
                        attn_flat = attn_2d[None, :, :]
                    else:
                        assert unpad_act_arr is not None
                        attn_flat = mx.take(attn_2d, unpad_act_arr, axis=0)[None, :, :]

            gated = fused_sigmoid_attn_gate(attn_flat, gate)
            res = _apply_maybe_exact_linear(sa.o_proj, gated)
            if sa._o_lora is not None:
                la_t, lb_t, sc = sa._o_lora
                res = res + (
                    mx.matmul(mx.matmul(gated.astype(mx.bfloat16), la_t), lb_t) * sc
                ).astype(res.dtype)
            h = h + res

        h = h + layer.mlp(layer.post_attention_layernorm(h))

    h_last = mx.take(h[0], last_idx_arr, axis=0)
    return model.norm(h_last)


__all__ = [
    "DEFAULT_STATIC_FF_COALESCE_MAX",
    "can_use_static_varlen_for_cache",
    "forward_hidden_static_varlen",
    "plan_static_varlen_step",
    "resolve_static_ff_coalesce_budget",
    "resolve_static_ff_coalesce_max",
    "static_cache_sparse_capacity",
]
