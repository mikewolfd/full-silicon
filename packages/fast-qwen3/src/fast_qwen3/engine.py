"""High-throughput `FastQwen3Engine` for Qwen3.5 & Qwen3.6 (`0.8B`..`35B-A3B`) on Apple Silicon M4 & M5."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence, Set as AbstractSet
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
import gc
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from fast_shared.argmax import gpu_argmax_conf, stats_to_logprob_margin
from fast_shared.bench import apply_safe_wired_limit, restore_wired_limit
from fast_shared.deer_controller import (
    DEFAULT_DEER_EXACT_CHUNK_LIMIT,
    DEERConfig,
    DEERController,
    resolve_calm_blocked_token_ids,
    should_enable_deer_b1,
    strip_inducer_think_prefix,
)
from fast_shared.grammar import (
    DEFAULT_MAX_WHITESPACE_RUN,
    GrammarHelper,
    MatcherRoundTx as _MatcherRoundTx,
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    consume_tokens_non_poisoning,
    detect_catastrophic_token_loop,
    gather_topk_stats_mlx,
    grammar_is_accepting,
    grammar_is_clean_stop,
    _effective_rollback_cap,
    normalize_json_schema,
    resolve_grammar_termination,
    rollback_matcher_exact,
    safe_argmax_1d,
    sample_unconstrained,
    supports_deep_copy,
    supports_zero_clone_rollback,
    try_sample_topk_row,
    validate_json_against_schema,
)
from fast_shared.hw_check import host_phys_memory_bytes
from fast_shared.kv_quant import (
    KVMode,
    QuantizedKVCache,
    estimate_uma_headroom_bytes,
    normalize_kv_mode,
    should_defer_seal_bf16_kv,
)
from fast_shared.pld_drafter import PromptLookupDrafter, filter_drafts_with_grammar
from fast_shared.prefix_tree import (
    DEFAULT_CHUNK_TOKENS,
    DEFAULT_SHORT_PREFIX_MAX_TOKENS,
    ROOT_KEY,
    PrefixMatch,
    PrefixTree,
    allow_dense_short_ram_snapshots,
    chain_key,
    choose_ram_snapshot_depths,
    dequantize_gdn_state_block32,
    near_tail_checkpoint_pos,
    payload_nbytes,
    recommended_prefix_budget_bytes,
    snapshot_boundaries,
)
from fast_shared.runtime_lessons import (
    LiveMemoryGovernor,
    recommended_safe_wired_limit_bytes,
    resolve_prefill_chunk_size,
)
from fast_shared.sparse_kv import (
    DEFAULT_UMA_POLICY_FRACTION,
    SPARSE_KV_DTYPE_BYTES,
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvPagePool,
    _decimal_uma_cap_bytes,
    _host_decimal_bucket_gb,
    _resolve_env_wired_limit_bytes,
    compute_sparse_kv_geometry,
    probe_sparse_kv_capabilities,
    validate_use_placement_sparse,
)
from fast_shared.suffix_drafter import (
    MOE_C_TGT,
    MOE_SUFFIX_MAX_DRAFT_K,
    CascadeRouterState,
    SessionSuffixTree,
)

from .gdn_kernels import (
    GDN_BLK32_STATE_MODES,
    dequantize_gdn_state_ef4,
    gdn_layer_state_mode,
    normalize_gdn_state_mode,
    quantize_gdn_state_ef4,
)
from .model import (
    DeltaSlotCache,
    FastQwen3Model,
    GrowingKVCache,
    HybridPrefixSnapshot,
    PermutedTiedEmbedding,
    _unmap_sparse_trailing_pages,
    close_hybrid_cache,
    compact_hybrid_cache,
    exact_verify_context,
    restore_hybrid_cache,
    snapshot_hybrid_cache,
)
from .multimodal_batch import (
    _make_loop_decode_fn,
    batched_multimodal_generate,
    pack_length_waves,
)
from .static_varlen import (
    can_use_static_varlen_for_cache,
    forward_hidden_static_varlen,
    plan_static_varlen_step,
    resolve_static_ff_coalesce_budget,
    resolve_static_ff_coalesce_max,
    static_cache_sparse_capacity,
)
from .mtp_drafter import (
    CASCADE_SUFFIX_MIN_MATCH_LEN,
    DEFAULT_MAX_PENDING_CATCHUP,
    DENSE_QWEN3_C_TGT,
    DENSE_SUFFIX_MAX_DRAFT_K,
    Qwen3MtpCatchupController,
    Qwen3MtpDrafter,
    _find_whitespace_guards,
    _fn_accepts_kwarg,
    _preserve_whitespace_guard,
    _require_non_bool_int,
    _restore_target_cache,
    _snapshot_target_cache,
    draft_suffix_candidates_qwen3,
    recommended_draft_k,
    resolve_qwen3_mtp_step_cost,
    resolve_qwen3_vision_excluded_ids,
    resolve_session_survival_table_qwen3,
    sanitize_suffix_tokens,
    should_use_speculative_qwen,
    verify_draft_sequence_b1,
)
from .paths import DEFAULT_HF_REPO, Qwen3Paths, resolve_paths
from .rolling import (
    RollingDeltaSlotCache,
    RollingHybridCache,
    RollingKVCache,
    run_qwen3_decode_rolling,
)
from .tokenizer import (
    FastQwen3Tokenizer,
    QwenVocabRemapper,
    inject_reasoning_prefix_property,
    validate_thinking_budget,
)

PromptInput = str | Sequence[Mapping[str, Any]]


@dataclass
class GenerationItem:
    text: str
    parsed: Any | None
    token_ids: list[int]
    prompt_tokens: int
    completion_tokens: int
    valid_json: bool
    valid_schema: bool
    finish_reason: str
    reasoning: str | None = None
    telemetry: list[dict[str, float]] | None = None
    cache_read_input_tokens: int | None = None


@dataclass
class GenerationBatchResult:
    items: list[GenerationItem]
    stats: dict[str, Any] = field(default_factory=dict)


def split_lcp_ids(prompt_ids_list: Sequence[Sequence[int]], *, min_lcp: int = 32) -> tuple[list[int], list[list[int]]]:
    """Extract longest common token prefix (`>= min_lcp`) leaving at least 1 suffix token per prompt."""
    if len(prompt_ids_list) < 2:
        return [], [list(x) for x in prompt_ids_list]
    min_len = min(len(x) for x in prompt_ids_list)
    if min_len <= min_lcp:
        return [], [list(x) for x in prompt_ids_list]

    first = prompt_ids_list[0]
    lcp = min_len - 1
    for other in prompt_ids_list[1:]:
        cur = 0
        lim = min(lcp, len(other) - 1)
        while cur < lim and first[cur] == other[cur]:
            cur += 1
        lcp = cur
        if lcp < min_lcp:
            return [], [list(x) for x in prompt_ids_list]
    return list(first[:lcp]), [list(x[lcp:]) for x in prompt_ids_list]


_REAL_MX_ARRAY = mx.array
_SPARSE_POOL_UNSET: Any = object()


def _gpu_stats_to_step_telemetry(
    top1_val: float,
    top2_val: float,
    lse: float,
    nll_top1: float | None = None,
    *,
    was_masked: bool = False,
) -> dict[str, float]:
    """Convert GPU-native `(top1_val, top2_val, lse[, nll_top1])` scalars into `ExtractConf`-compatible step telemetry."""
    t1 = float(top1_val)
    t2 = float(top2_val)
    lse_f = float(lse)
    if not math.isfinite(t1):
        out_nf: dict[str, float] = {
            "logprob": -60.0,
            "prob": 0.0,
            "p_rest": 0.0,
            "margin": 0.0,
            "top2_margin": 0.0,
            "entropy": 0.0,
            "h_pre": 0.0,
            "mask_fallback": 1.0 if was_masked else 0.0,
        }
        if math.isfinite(lse_f):
            out_nf["lse_all"] = lse_f
        return out_nf
    lp, margin = stats_to_logprob_margin(t1, t2, lse_f, nll_top1)
    margin = max(0.0, float(margin))
    lp_clamped = max(-60.0, min(0.0, lp))
    p1 = math.exp(lp_clamped)
    one_minus_p1 = max(0.0, -math.expm1(lp_clamped))
    if math.isfinite(t2) and t2 > -1e29:
        if nll_top1 is not None and math.isfinite(nll_top1):
            lp2 = min(0.0, (t2 - t1) - max(0.0, float(nll_top1)))
        elif math.isfinite(lse_f):
            lp2 = min(0.0, t2 - lse_f)
        else:
            lp2 = -700.0
        lp2_clamped = max(-700.0, lp2)
        p2 = min(math.exp(lp2_clamped), one_minus_p1)
    else:
        lp2_clamped = -700.0
        p2 = 0.0
    p_rest = max(0.0, one_minus_p1 - p2)
    # Exact 3-bucket Shannon entropy lower bound H(p1, p2, 1-p1-p2) <= H(p)
    h_lb = 0.0
    if p1 > 0.0:
        h_lb += p1 * (-lp_clamped)
    if p2 > 0.0 and math.isfinite(lp2_clamped):
        h_lb += p2 * (-lp2_clamped)
    if p_rest > 0.0:
        h_lb -= p_rest * math.log(p_rest)
    out: dict[str, float] = {
        "logprob": float(lp),
        "prob": float(p1),
        "p_rest": float(p_rest),
        "margin": margin,
        "top2_margin": margin,
        "entropy": max(0.0, h_lb),
        "h_pre": max(0.0, h_lb),
        "mask_fallback": 1.0 if was_masked else 0.0,
    }
    if math.isfinite(lse_f):
        out["lse_all"] = lse_f
    return out


def _compute_step_telemetry(
    logits_1d: np.ndarray,
    chosen_idx: int,
    *,
    was_masked: bool = False,
) -> dict[str, float]:
    """Compute exact pre-mask step telemetry (`ExtractConf` + legacy logprob/prob/entropy keys)."""
    arr = np.asarray(logits_1d, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    if arr.size == 0 or not bool(np.any(finite_mask)):
        return {
            "logprob": -60.0,
            "prob": 0.0,
            "margin": 0.0,
            "top2_margin": 0.0,
            "entropy": 0.0,
            "h_pre": 0.0,
            "mask_fallback": 1.0 if was_masked else 0.0,
        }
    fin_arr = np.where(finite_mask, arr, -np.inf)
    mx_v = float(np.max(fin_arr))
    shifted = np.where(finite_mask, arr - mx_v, -np.inf)
    exp_v = np.where(finite_mask, np.exp(shifted), 0.0)
    z = float(np.sum(exp_v))
    lse_all = float(mx_v + math.log(max(z, 1e-30)))
    probs = exp_v / max(z, 1e-30)
    p_tok = (
        float(probs[chosen_idx])
        if (0 <= chosen_idx < len(probs) and bool(finite_mask[chosen_idx]))
        else 0.0
    )
    nz = probs[probs > 1e-12]
    entropy = max(0.0, float(-np.sum(nz * np.log(nz)))) if nz.size > 0 else 0.0
    if arr.size >= 2:
        top1_idx = int(np.argmax(fin_arr))
        top1_val = float(fin_arr[top1_idx])
        other_max = -np.inf
        if top1_idx > 0:
            other_max = max(other_max, float(np.max(fin_arr[:top1_idx])))
        if top1_idx + 1 < arr.size:
            other_max = max(other_max, float(np.max(fin_arr[top1_idx + 1 :])))
        top2_margin = (
            max(0.0, float(top1_val - other_max)) if math.isfinite(other_max) else 0.0
        )
    else:
        top2_margin = 0.0
    return {
        "logprob": float(math.log(max(p_tok, 1e-30))),
        "prob": p_tok,
        "margin": top2_margin,
        "top2_margin": top2_margin,
        "entropy": entropy,
        "h_pre": entropy,
        "lse_all": lse_all,
        "mask_fallback": 1.0 if was_masked else 0.0,
    }


def _safe_argmax_conf_with_nan_guard(logits_2d: mx.array) -> tuple[mx.array, mx.array]:
    """Compute `(top1_idx[M], stats[M, 4])` on GPU via `gpu_argmax_conf` with spy-array CPU fallback."""
    if isinstance(logits_2d, _REAL_MX_ARRAY):
        return gpu_argmax_conf(logits_2d)
    arr = np.asarray(logits_2d, dtype=np.float64)
    rows, vocab_n = int(arr.shape[0]), int(arr.shape[1])
    idx_np = np.full((rows,), -1, dtype=np.int32)
    stats_np = np.full((rows, 4), np.nan, dtype=np.float32)
    for r in range(rows):
        row = arr[r]
        if vocab_n == 0 or bool(np.any(np.isnan(row))):
            continue
        pos_inf = row == np.inf
        has_pos_inf = bool(np.any(pos_inf))
        top1_i = int(np.argmax(row))
        top1_v = float(row[top1_i])
        if vocab_n == 1:
            top2_v = float("-inf")
        else:
            other = -np.inf
            if top1_i > 0:
                other = max(other, float(np.max(row[:top1_i])))
            if top1_i + 1 < vocab_n:
                other = max(other, float(np.max(row[top1_i + 1 :])))
            top2_v = other
        if has_pos_inf:
            lse_v = float("inf")
            nll_v = float("inf")
        elif not math.isfinite(top1_v):
            lse_v = float("-inf")
            nll_v = float("inf")
        else:
            other_mask = np.isfinite(row)
            other_mask[top1_i] = False
            if bool(np.any(other_mask)):
                ov = row[other_mask] - top1_v
                om = float(np.max(ov))
                s_other = float(np.sum(np.exp(ov - om))) * math.exp(om)
                nll_v = math.log1p(s_other)
            else:
                nll_v = 0.0
            lse_v = top1_v + nll_v
        idx_np[r] = top1_i
        stats_np[r, 0] = top1_v
        stats_np[r, 1] = top2_v
        stats_np[r, 2] = lse_v
        stats_np[r, 3] = nll_v
    return (
        mx.array(idx_np, dtype=mx.int32),
        mx.array(stats_np, dtype=mx.float32),  # guard: allow-fp32
    )


def _safe_argmax_with_nan_guard(logits_2d: mx.array) -> mx.array:
    """Compute `int32` argmax along `axis=-1`, returning `-1` for any row containing `NaN`."""
    am = mx.argmax(logits_2d, axis=-1).astype(mx.int32)
    isnan_fn = getattr(mx, "isnan", None)
    any_fn = getattr(mx, "any", None)
    where_fn = getattr(mx, "where", None)
    full_fn = getattr(mx, "full", None)
    if callable(isnan_fn) and callable(any_fn) and callable(where_fn) and callable(full_fn):
        has_nan = any_fn(isnan_fn(logits_2d), axis=-1)
        neg1 = full_fn(am.shape, -1, dtype=mx.int32)
        am = where_fn(has_nan, neg1, am)
    return am


# `rolling="auto"` engages continuous rolling batching only on hosts where it was measured to win: Apple10
# (Base M5) with <= 28 GB, 16-64 slots (lab 2026-11-28: 1.13-1.46x the static default on extraction,
# skewed and tool-call sets, Cat-4 300 at 1.25x EOT with equal quality; the older 0.81x Base M5 B=16 receipt
# predates micro-cohort admission). Other hosts keep static waves (not re-measured). Set False to restore
# static-only `auto`; `rolling=False` always forces static waves.
_ENABLE_ROLLING_AUTO: bool = True
_ROLLING_AUTO_MIN_B: int = 16
_ROLLING_AUTO_MAX_B: int = 64  # largest slot count measured on the M5; raise it when a larger one is measured
_ROLLING_AUTO_MAX_HOST_GB: int = 28

_AUTO_ANSWER_RESERVE_MIN_MAX_TOKENS: int = 512
_AUTO_ANSWER_RESERVE_MAX_TOKENS: int = 128

# Adaptive B=1 prefill chunking (`fs-3u0l`): decouples internal prefill chunk width from
# 256-tok PrefixTree boundaries (preserved strictly when `should_write=True`), eliminating
# the 7.85x weight-DRAM sweep & O(L^2 / C) quantized-KV dequantization amplification cliff.
_DEFAULT_PREFILL_CHUNK_HIGH_RAM: int = 2048
_DEFAULT_PREFILL_CHUNK_LOW_RAM: int = 1024
_DEFAULT_PREFILL_CHUNK_TIGHT_UMA_BYTES: int = 4 << 30
_DEFER_SEAL_CLEAR_CACHE_MIN_BYTES: int = 256 << 20


def _validate_engine_gdn_state_mode(mode: str | None) -> str:
    """Validate engine-level `gdn_state_mode` (`'auto'` or a canonical `normalize_gdn_state_mode` mode)."""
    if mode is None:
        return "auto"
    if isinstance(mode, (bool, np.bool_)):
        raise ValueError(
            f"Unsupported gdn_state_mode={mode!r}; expected 'auto', 'fp32', 'bf16', 'int8_blk32', or 'int8_ef4'"
        )
    raw = str(mode).strip().lower()
    if raw in ("", "auto"):
        return "auto"
    return normalize_gdn_state_mode(raw)


def _estimate_qwen3_gdn_snapshot_bytes(model: Any, *, exact_fp32: bool = False) -> int | None:
    """Estimate exact byte size of one `PrefixTree` GDN snapshot for `model.cfg`.

    Returns `0` for verified pure `full_attention` models (zero GDN layers), and
    `None` when `cfg` / `layer_types` or hybrid linear-attention geometry is missing
    or unreadable so callers fail-safe to leaf-only snapshots.
    """
    cfg = getattr(model, "cfg", None)
    if cfg is None:
        return None
    layer_types = getattr(cfg, "layer_types", None)
    if not layer_types:
        return None
    linear_indices = [idx for idx, lt in enumerate(layer_types) if lt == "linear_attention"]
    if not linear_indices:
        return 0
    try:
        hv = int(cfg.linear_num_value_heads)
        hk = int(cfg.linear_num_key_heads)
        dk = int(cfg.linear_key_head_dim)
        dv = int(cfg.linear_value_head_dim)
        conv_k = int(cfg.linear_conv_kernel_dim)
    except (AttributeError, TypeError, ValueError):
        return None
    if hv <= 0 or dk <= 0 or dv <= 0:
        return None
    conv_depth = max(0, conv_k - 1)
    conv_channels = max(0, 2 * max(0, hk) * dk + hv * dv)
    conv_bytes = conv_depth * conv_channels * 2
    rec_elems = hv * dv * dk
    ef4_ok = dk >= 32 and (dk % 32) == 0
    rec_f32_bytes = rec_elems * 4
    rec_ef4_bytes = rec_elems + (rec_elems // 32) * 2 + (rec_elems // 4) * 2 if ef4_ok else rec_f32_bytes
    total = 0
    for layer_idx in linear_indices:
        use_f32 = exact_fp32 or layer_idx == 0 or not ef4_ok
        total += conv_bytes + (rec_f32_bytes if use_f32 else rec_ef4_bytes)
    return int(total)


def _estimate_qwen3_rolling_gdn_snapshot_bytes(gdn_entries: Sequence[Any]) -> int | None:
    """Estimate exact byte size of one rolling-slot GDN snapshot from live `RollingDeltaSlotCache` entries.

    Returns `0` for verified pure `full_attention` caches (`gdn_entries` empty), and
    `None` if any GDN entry's dimensions cannot be read. Note: `_capture_rolling_gdn_snapshot`
    upcasts dense `bf16` recurrent state to `float32`, so both `bf16` and `fp32` count as `4 B/elem`.
    """
    if not gdn_entries:
        return 0
    total = 0
    for entry in gdn_entries:
        try:
            conv_bytes = int(entry.conv_depth) * int(entry.channels) * int(entry.conv_dtype.size)
            rec_elems = int(entry.hv) * int(entry.dv) * int(entry.dk)
        except (AttributeError, TypeError, ValueError):
            return None
        if rec_elems <= 0:
            total += max(0, conv_bytes)
            continue
        mode = str(getattr(entry, "state_mode", "fp32"))
        if mode == "int8_ef4":
            rec_bytes = rec_elems + (rec_elems // 32) * 2 + (rec_elems // 4) * 2
        elif mode == "int8_blk32":
            rec_bytes = rec_elems + (rec_elems // 32) * 2
        else:
            rec_bytes = rec_elems * 4
        total += max(0, conv_bytes) + rec_bytes
    return int(total)


def _allow_qwen3_dense_short_ram_snapshots(
    *,
    total_tok: int,
    new_chunks: int,
    byte_budget: int,
    est_gdn_snapshot_bytes: int | None,
) -> bool:
    """Delegate Qwen3 `<= 1024`-tok dense RAM snapshot gating to `fast_shared.prefix_tree`.

    Requires verified non-negative `est_gdn_snapshot_bytes` (`None` fails safe to leaf-only;
    `0` on pure `full_attention` models preserves `<= 1024`-tok partial-prefix hits at 0 B GDN
    cost), a single GDN snapshot `<= 1%` of `byte_budget`, AND all `new_chunks` snapshots
    combined `<= 5%` of `byte_budget`.
    """
    if total_tok > DEFAULT_SHORT_PREFIX_MAX_TOKENS or total_tok < 0 or new_chunks <= 0 or byte_budget <= 0:
        return False
    if est_gdn_snapshot_bytes is not None and est_gdn_snapshot_bytes < 0:
        return False
    return allow_dense_short_ram_snapshots(
        est_state_bytes_per_snapshot=est_gdn_snapshot_bytes,
        prefix_budget_bytes=int(byte_budget),
        total_chunks=int(new_chunks),
        chunk_tokens=1,
        start_chunks=0,
        short_prefix_max_tokens=int(new_chunks),
    )


def _select_qwen3_ram_snap_depths(
    *,
    depth: int,
    n_full_chunks: int,
    chunk_tokens: int,
    snap_stride: int,
    byte_budget: int,
    est_gdn_snapshot_bytes: int | None,
) -> set[int]:
    """Select RAM GDN snapshot chunk depths via `fast_shared.prefix_tree.choose_ram_snapshot_depths` (`fs-hjug`, `fs-j8im`)."""
    if n_full_chunks <= depth or chunk_tokens <= 0:
        return set()
    return choose_ram_snapshot_depths(
        est_state_bytes_per_snapshot=est_gdn_snapshot_bytes,
        prefix_budget_bytes=max(0, int(byte_budget)),
        total_chunks=int(n_full_chunks),
        chunk_tokens=int(chunk_tokens),
        base_stride=max(1, int(snap_stride)),
        start_chunks=max(0, int(depth)),
    )


def _resolve_qwen3_thinking_budget(
    *,
    max_tokens: int,
    enable_thinking: bool,
    thinking_budget_tokens: int | None,
    default_thinking_budget: int = 0,
    allow_short_thinking_budget: bool = False,
    auto_answer_reserve: bool = True,
    allow_unbudgeted_single_pass: bool = False,
) -> tuple[int, bool]:
    """Resolve `(thinking_budget, bound_answer_to_total)` honoring Qwen3's 384-tok valley guard.

    When `enable_thinking=True`, no explicit `thinking_budget_tokens` (or positive engine default)
    is given, `auto_answer_reserve=True`, and `max_tokens >= 512`, reserves
    `min(128, max_tokens // 4)` tail tokens so thinking closes cleanly before `max_tokens`
    exhaustion (`thinking_budget >= 384`).
    When `allow_unbudgeted_single_pass=True` (free-text batched `B>1` with `auto_answer_reserve=False`,
    or explicit free-text `thinking_budget_tokens=0`), resolves `(0, False)` so callers get natural
    single-pass `<think>...</think>` generation without forced two-phase serialization, while
    preserving `ValueError` on `1 <= thinking_budget_tokens < 384` (unless `allow_short_thinking_budget=True`).
    """
    explicit_budget = thinking_budget_tokens is not None or int(default_thinking_budget) > 0
    if (
        auto_answer_reserve
        and enable_thinking
        and not explicit_budget
        and int(max_tokens) >= _AUTO_ANSWER_RESERVE_MIN_MAX_TOKENS
    ):
        eff_max = int(max_tokens)
        reserve = min(_AUTO_ANSWER_RESERVE_MAX_TOKENS, eff_max // 4)
        eff_think_budget = validate_thinking_budget(
            eff_max - reserve,
            enable_thinking=True,
            allow_short_thinking_budget=allow_short_thinking_budget,
        )
        return eff_think_budget, True

    if thinking_budget_tokens is not None:
        raw_explicit = int(thinking_budget_tokens)
        if raw_explicit <= 0:
            if allow_unbudgeted_single_pass:
                return 0, False
            eff_budget = validate_thinking_budget(
                None if enable_thinking else 0,
                enable_thinking=enable_thinking,
                allow_short_thinking_budget=allow_short_thinking_budget,
            )
            return eff_budget, False
        eff_budget = validate_thinking_budget(
            raw_explicit,
            enable_thinking=enable_thinking,
            allow_short_thinking_budget=allow_short_thinking_budget,
        )
        return eff_budget, False

    raw_default = int(default_thinking_budget)
    if raw_default <= 0 and enable_thinking and (not auto_answer_reserve) and allow_unbudgeted_single_pass:
        return 0, False
    eff_budget = validate_thinking_budget(
        raw_default if raw_default > 0 else (None if enable_thinking else 0),
        enable_thinking=enable_thinking,
        allow_short_thinking_budget=allow_short_thinking_budget,
    )
    return eff_budget, False


_DEFAULT_AUTO_SUFFIX_CASCADE: bool = True
_MAX_SESSION_DRAFTER_BYTES: int = 4 * 1024 * 1024


def _normalize_suffix_cascade(suffix_cascade: bool | str | None) -> bool | None:
    if suffix_cascade is None or suffix_cascade == "auto":
        return None
    if isinstance(suffix_cascade, bool):
        return suffix_cascade
    raise ValueError(
        f"suffix_cascade must be None, 'auto', False, or True; got {suffix_cascade!r}"
    )


def should_use_session_suffix_b1_qwen(
    model: Any,
    *,
    batch_size: int,
    temperature: float,
    speculative: bool | None,
    has_native_mtp: bool = False,
    collect_telemetry: bool = False,
    has_session_context: bool = False,
    allow_cascade: bool = False,
) -> bool:
    """Strict `B == 1` gate for promoted `SessionSuffixTree(linear_only=True, adaptive_gate=True)`.

    Hard-excludes `B != 1`, `temperature > 0.0`, `speculative=False`, and `collect_telemetry=True`.
    In standalone mode (`allow_cascade=False`), excludes sparse MoE (`cfg.is_moe`) and yields to
    active native `Qwen3MtpDrafter` (`has_native_mtp=True`), activating automatically on dense `>= 2B`
    Qwen3.5 (`hidden_size >= 2048`, excluding `<= 0.8B` per kill-list) or when `session_id` /
    `session_drafter` is provided.
    In cascade mode (`allow_cascade=True` with `has_native_mtp=True`), enables `SessionSuffixTree`
    in front of native neural MTP on both dense (`k_suffix<=7` / `W=8`) and MoE (`k_suffix<=3` /
    `L_q<=4` Dinkelbach) models.
    """
    if int(batch_size) != 1 or float(temperature) > 0.0 or speculative is False or bool(collect_telemetry):
        return False
    cfg = getattr(model, "cfg", None)
    is_moe = bool(getattr(cfg, "is_moe", False) or int(getattr(cfg, "num_experts", 0) or 0) > 1)
    if bool(has_native_mtp):
        return bool(allow_cascade)
    if is_moe:
        return False
    if speculative is True or bool(has_session_context):
        return True
    hidden_size = getattr(cfg, "hidden_size", None)
    if hidden_size is not None and int(hidden_size) < 2048:
        return False
    return True


def _call_forward_hidden_keep_from_col(
    model: Any,
    step_arr: mx.array,
    cache: Any,
    *,
    rope_offset_delta: int = 0,
    keep_from_col: int = 0,
) -> mx.array:
    if keep_from_col > 0:
        try:
            return model.forward_hidden(
                step_arr,
                cache,
                rope_offset_delta=rope_offset_delta,
                keep_from_col=int(keep_from_col),
            )
        except TypeError:
            pass
    return model.forward_hidden(step_arr, cache, rope_offset_delta=rope_offset_delta)


def _estimate_qwen3_cfg_weight_floor_bytes(
    model: Any, *, offload_ratio: float = 0.0
) -> int:
    """Conservative 4-bit resident-weight floor from `model.cfg` (never fails open under offload)."""
    cfg = getattr(model, "cfg", None)
    if cfg is None:
        return 0
    hidden = int(getattr(cfg, "hidden_size", 0) or 0)
    n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    if hidden <= 0 or n_layers <= 0:
        return 0
    vocab = int(getattr(cfg, "vocab_size", 0) or 0)
    inter = int(getattr(cfg, "intermediate_size", 0) or 0)
    n_experts = int(getattr(cfg, "num_experts", 0) or 0)
    moe_inter = int(getattr(cfg, "moe_intermediate_size", 0) or 0)
    shared_inter = int(getattr(cfg, "shared_expert_intermediate_size", 0) or 0)
    keep_frac = max(0.25, 1.0 - max(0.0, min(0.75, float(offload_ratio))))
    emb_params = vocab * hidden * (1 if bool(getattr(cfg, "tie_word_embeddings", False)) else 2)
    # Approximate resident per-layer attention/GDN + FFN parameter count at ~0.5625 B/param (4-bit + scales).
    attn_params = 4 * hidden * hidden
    if n_experts > 1 and moe_inter > 0:
        ffn_params = int(3 * hidden * moe_inter * n_experts * keep_frac) + (3 * hidden * shared_inter)
    else:
        ffn_params = 3 * hidden * max(inter, hidden)
    total_params = emb_params + n_layers * (attn_params + ffn_params)
    return int(total_params * 9 // 16)


def estimate_qwen3_resident_model_and_runtime_bytes(
    model: Any,
    *,
    b_slots: int = 1,
    gdn_state_mode: str = "auto",
    resident_weight_gib: float | None = None,
) -> int | None:
    """Estimate GPU-resident Qwen3 weights + GDN slot state + runtime headroom fail-closed.

    Returns ``None`` (never coercing ``None -> 0.0``) when resident weights cannot be measured
    from `resident_weight_gib`, `model.parameters()`, live MLX active memory, or `model.cfg`.
    """
    if resident_weight_gib is not None:
        if (
            isinstance(resident_weight_gib, (bool, np.bool_))
            or not isinstance(resident_weight_gib, (int, float, np.number))
            or not math.isfinite(float(resident_weight_gib))
            or float(resident_weight_gib) <= 0.0
        ):
            raise ValueError(
                f"resident_weight_gib must be None or a positive finite float; got {resident_weight_gib!r}"
            )
        weight_bytes = int(float(resident_weight_gib) * (1 << 30))
    else:
        if model is None:
            return None
        seen: set[int] = set()
        seen_c: set[int] = set()
        inspected_bytes = 0
        params_fn = getattr(model, "parameters", None)
        if callable(params_fn):
            stack: list[Any] = [params_fn()]
            while stack:
                obj = stack.pop()
                if obj is None:
                    continue
                if isinstance(obj, mx.array):
                    oid = id(obj)
                    if oid not in seen:
                        seen.add(oid)
                        inspected_bytes += int(obj.nbytes)
                elif isinstance(obj, Mapping):
                    cid = id(obj)
                    if cid not in seen_c:
                        seen_c.add(cid)
                        stack.extend(obj.values())
                elif isinstance(obj, (list, tuple)):
                    cid = id(obj)
                    if cid not in seen_c:
                        seen_c.add(cid)
                        stack.extend(obj)
        cold_head = getattr(model, "_cold_lm_head", None)
        if cold_head is not None and id(cold_head) not in seen:
            try:
                raw_wired = getattr(cold_head, "wired_bytes", 0)
            except Exception:
                raw_wired = 0
            if (
                not isinstance(raw_wired, (bool, np.bool_))
                and isinstance(raw_wired, (int, np.integer))
                and int(raw_wired) > 0
            ):
                already = 0
                seen_already: set[int] = set()
                seen_cold_c: set[int] = set()
                cold_stack: list[Any] = []
                cold_dict = getattr(cold_head, "__dict__", None)
                if isinstance(cold_dict, Mapping):
                    cold_stack.extend(cold_dict.values())
                cold_params_fn = getattr(cold_head, "parameters", None)
                if callable(cold_params_fn):
                    try:
                        cold_stack.append(cold_params_fn())
                    except Exception:
                        pass
                inner_cold = getattr(cold_head, "_cold", None)
                if inner_cold is not None and isinstance(getattr(inner_cold, "__dict__", None), Mapping):
                    cold_stack.extend(inner_cold.__dict__.values())
                while cold_stack:
                    attr_val = cold_stack.pop()
                    if attr_val is None:
                        continue
                    if isinstance(attr_val, mx.array):
                        aid = id(attr_val)
                        if aid in seen and aid not in seen_already:
                            seen_already.add(aid)
                            already += int(attr_val.nbytes)
                    elif isinstance(attr_val, Mapping):
                        cid = id(attr_val)
                        if cid not in seen_cold_c:
                            seen_cold_c.add(cid)
                            cold_stack.extend(attr_val.values())
                    elif isinstance(attr_val, (list, tuple)):
                        cid = id(attr_val)
                        if cid not in seen_cold_c:
                            seen_cold_c.add(cid)
                            cold_stack.extend(attr_val)
                inspected_bytes += max(0, int(raw_wired) - already)
                seen.add(id(cold_head))
            else:
                # Resident nn.Module (`nn.Linear`/`nn.QuantizedLinear`) stored on `_cold_lm_head`
                # is excluded from `model.parameters()` because MLX omits `_`-prefixed attributes.
                cold_params_fn = getattr(cold_head, "parameters", None)
                if callable(cold_params_fn):
                    try:
                        cold_root = cold_params_fn()
                    except Exception:
                        cold_root = None
                    cold_mod_stack: list[Any] = [cold_root]
                    seen_cold_mc: set[int] = set()
                    while cold_mod_stack:
                        attr_val = cold_mod_stack.pop()
                        if attr_val is None:
                            continue
                        if isinstance(attr_val, mx.array):
                            aid = id(attr_val)
                            if aid not in seen:
                                seen.add(aid)
                                inspected_bytes += int(attr_val.nbytes)
                        elif isinstance(attr_val, Mapping):
                            cid = id(attr_val)
                            if cid not in seen_cold_mc:
                                seen_cold_mc.add(cid)
                                cold_mod_stack.extend(attr_val.values())
                        elif isinstance(attr_val, (list, tuple)):
                            cid = id(attr_val)
                            if cid not in seen_cold_mc:
                                seen_cold_mc.add(cid)
                                cold_mod_stack.extend(attr_val)
                seen.add(id(cold_head))
        active_bytes = 0
        get_act = getattr(mx, "get_active_memory", None)
        if callable(get_act):
            try:
                active_bytes = max(0, int(get_act()))
            except Exception:
                active_bytes = 0
        offload_ratio = float(getattr(model, "_cold_expert_offload_ratio", 0.0) or 0.0)
        has_offload = bool(
            offload_ratio > 0.0
            or getattr(model, "_expert_offload_pool", None) is not None
        )
        cfg_floor = _estimate_qwen3_cfg_weight_floor_bytes(model, offload_ratio=offload_ratio)
        if has_offload:
            weight_bytes = max(inspected_bytes, active_bytes, cfg_floor)
        elif inspected_bytes > 0:
            weight_bytes = inspected_bytes
        else:
            weight_bytes = max(active_bytes, cfg_floor)
        if weight_bytes <= 0:
            return None

    gdn_bytes = 0
    for li, layer in enumerate(getattr(model, "layers", ()) or ()):
        if getattr(layer, "is_linear", False):
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                conv_d = max(0, int(getattr(la, "conv_k", 4)) - 1)
                conv_dim = int(getattr(la, "conv_dim", 0))
                nv = int(getattr(la, "num_v_heads", 0))
                hv = int(getattr(la, "head_v_dim", 0))
                hk = int(getattr(la, "head_k_dim", 0))
                lmode = gdn_layer_state_mode(gdn_state_mode, li)
                rec_bpe = 1 if lmode in GDN_BLK32_STATE_MODES else 4
                gdn_bytes += max(1, int(b_slots)) * (conv_d * conv_dim * 2 + nv * hv * hk * rec_bpe)
    runtime_headroom = (512 << 20) if weight_bytes >= (256 << 20) else (64 << 20)
    return weight_bytes + gdn_bytes + runtime_headroom


def _estimate_materialized_cache_bytes(
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
) -> int:
    """Return exact resident bytes held by a materialized `DeltaSlotCache`/`GrowingKVCache` list."""
    total = 0
    for entry in cache:
        if isinstance(entry, DeltaSlotCache):
            if entry.conv_state is not None:
                total += int(entry.conv_state.nbytes)
            raw_rec = entry._raw_rec_snapshot()
            if isinstance(raw_rec, tuple):
                for part in raw_rec:
                    if part is not None:
                        total += int(part.nbytes)
            elif raw_rec is not None:
                total += int(raw_rec.nbytes)
        elif isinstance(entry, GrowingKVCache):
            total += int(entry.allocated_nbytes(include_shared_prefix=True))
            total += int(entry.sketch_nbytes())
    return total


def _recommended_tree_leaf_cache_limits(
    host_ram_bytes: int,
    *,
    uma_headroom_bytes: int | None = None,
) -> tuple[int, int]:
    """Return `(max_entries, max_bytes)` for `tree_cache_by_leaf` bounded by host RAM and UMA headroom.

    Strictly enforces `<= 1` materialized snapshot on `<= 16 GB` hosts and bounds retained
    dequantized bytes across `24/36/48+ GB` hosts under live UMA headroom.
    """
    ram = int(host_ram_bytes)
    bucket_gb = _host_decimal_bucket_gb(ram) if ram > 0 else 16
    if bucket_gb <= 16:
        max_entries = 1
        base_bytes = (128 << 20) if bucket_gb <= 8 else (256 << 20)
    elif bucket_gb <= 24:
        max_entries = 2
        base_bytes = 512 << 20
    elif bucket_gb <= 36:
        max_entries = 4
        base_bytes = 1024 << 20
    else:
        max_entries = 8
        uma_cap = _decimal_uma_cap_bytes(bucket_gb, DEFAULT_UMA_POLICY_FRACTION)
        base_bytes = min(2048 << 20, max(512 << 20, uma_cap // 16))
    if uma_headroom_bytes is not None:
        hr = int(uma_headroom_bytes)
        if hr <= 0:
            return 0, 0
        base_bytes = min(base_bytes, hr // 4)
        if base_bytes <= 0:
            return 0, 0
    return max_entries, base_bytes


class _BoundedTreeLeafCache:
    """Byte- and entry-bounded LRU cache for materialized `PrefixTree` leaf caches within a rolling batch."""

    def __init__(self, *, max_entries: int, max_bytes: int) -> None:
        self.max_entries: int = max(0, int(max_entries))
        self.max_bytes: int = max(0, int(max_bytes))
        self._entries: OrderedDict[
            str,
            tuple[list[DeltaSlotCache | GrowingKVCache], tuple[int, ...], tuple[str, ...], int],
        ] = OrderedDict()
        self.bytes_held: int = 0
        self.peak_entries: int = 0
        self.peak_bytes: int = 0
        self.hits: int = 0
        self.evictions: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def get(
        self, key: str
    ) -> tuple[list[DeltaSlotCache | GrowingKVCache], tuple[int, ...], tuple[str, ...]] | None:
        item = self._entries.get(key)
        if item is None:
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return item[0], item[1], item[2]

    def peek_tokens_and_keys(
        self, key: str
    ) -> tuple[tuple[int, ...], tuple[str, ...]] | None:
        item = self._entries.get(key)
        if item is None:
            return None
        return item[1], item[2]

    def pop(self, key: str) -> None:
        item = self._entries.pop(key, None)
        if item is not None:
            self.bytes_held = max(0, self.bytes_held - item[3])
            close_hybrid_cache(item[0])

    def evict_if_single_slot(self) -> None:
        """Evict any cached leaf before materializing a replacement on `<= 1`-entry hosts."""
        if self.max_entries <= 1 and self._entries:
            while self._entries:
                _, (ev_c, _, _, ev_b) = self._entries.popitem(last=False)
                self.bytes_held = max(0, self.bytes_held - ev_b)
                self.evictions += 1
                close_hybrid_cache(ev_c)

    def put(
        self,
        key: str,
        cache: list[DeltaSlotCache | GrowingKVCache],
        tokens: tuple[int, ...],
        keys: tuple[str, ...],
        *,
        nbytes: int | None = None,
    ) -> bool:
        size = _estimate_materialized_cache_bytes(cache) if nbytes is None else max(0, int(nbytes))
        if key in self._entries:
            old_c, _, _, old_b = self._entries.pop(key)
            self.bytes_held = max(0, self.bytes_held - old_b)
            if old_c is not cache:
                close_hybrid_cache(old_c)
        if self.max_entries <= 0 or self.max_bytes <= 0 or size > self.max_bytes:
            if size > self.max_bytes:
                while self._entries:
                    _, (ev_c, _, _, ev_b) = self._entries.popitem(last=False)
                    self.bytes_held = max(0, self.bytes_held - ev_b)
                    self.evictions += 1
                    close_hybrid_cache(ev_c)
            return False
        while self._entries and (
            len(self._entries) >= self.max_entries
            or (self.bytes_held + size) > self.max_bytes
        ):
            _, (ev_c, _, _, ev_b) = self._entries.popitem(last=False)
            self.bytes_held = max(0, self.bytes_held - ev_b)
            self.evictions += 1
            close_hybrid_cache(ev_c)
        self._entries[key] = (cache, tokens, keys, size)
        self.bytes_held += size
        if len(self._entries) > self.peak_entries:
            self.peak_entries = len(self._entries)
        if self.bytes_held > self.peak_bytes:
            self.peak_bytes = self.bytes_held
        return True

    def clear(self) -> None:
        while self._entries:
            _, (ev_c, _, _, _) = self._entries.popitem(last=False)
            close_hybrid_cache(ev_c)
        self.bytes_held = 0


def recommended_qwen3_quant_sparse_kv_budget_bytes(
    *,
    n_full_layers: int,
    b_slots: int,
    cap: int,
    n_kv: int,
    head_dim: int,
    kv_mode: str = "q4_quarot",
    group_size: int = 64,
    dtype_bytes: int = 2,
    host_ram_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    uma_policy_fraction: float = DEFAULT_UMA_POLICY_FRACTION,
    model_and_runtime_bytes: int | None = None,
    page_size_bytes: int = SPARSE_PAGE_SIZE_BYTES,
) -> int:
    """Compute Two-Cap fail-closed `SparseKvPagePool` ceiling for quantized `GrowingKVCache` (`b_h_t_d`).

    Combines exact decimal bucket cap (`bucket_gb * 10^9 * uma_policy_fraction`) with the
    wired-limit policy cap (`recommended_safe_wired_limit_bytes`), and NEVER coerces
    `model_and_runtime_bytes is None` to `0`.
    """
    if kv_mode not in ("q8", "q4_quarot"):
        raise ValueError(
            f"Quantized GrowingKVCache sparse budget requires kv_mode in ('q8', 'q4_quarot'), got {kv_mode!r}"
        )
    if (
        isinstance(dtype_bytes, (bool, np.bool_))
        or not isinstance(dtype_bytes, (int, np.integer))
        or int(dtype_bytes) != 2
    ):
        raise ValueError(
            f"Quantized GrowingKVCache sparse KV requires 2-byte floating scales, got dtype_bytes={dtype_bytes!r}"
        )
    if model_and_runtime_bytes is None:
        raise MemoryError(
            "Cannot size placement-sparse KV budget without resident model weight estimate (fail-closed)"
        )
    if (
        isinstance(model_and_runtime_bytes, (bool, np.bool_))
        or not isinstance(model_and_runtime_bytes, (int, np.integer))
        or int(model_and_runtime_bytes) < 0
    ):
        raise ValueError(
            f"model_and_runtime_bytes must be a non-negative integer, got {model_and_runtime_bytes!r}"
        )
    n_full = int(n_full_layers)
    b = int(b_slots)
    c = int(cap)
    h_kv = int(n_kv)
    hd = int(head_dim)
    gs = int(group_size)
    pg = int(page_size_bytes)
    if min(n_full, b, c, h_kv, hd, gs, pg) <= 0:
        raise ValueError("Sparse KV budget geometry parameters must all be positive")
    if hd % gs != 0:
        raise ValueError(f"head_dim={hd} must be divisible by group_size={gs}")
    bits = 4 if kv_mode == "q4_quarot" else 8
    words = (hd * bits) // 32
    groups = hd // gs
    if (groups * 2) <= 0 or pg % (groups * 2) != 0:
        raise ValueError(f"groups*2={groups * 2} must divide page_size_bytes={pg}")
    meta_tpp = pg // (groups * 2)
    cap_aligned = ((c + meta_tpp - 1) // meta_tpp) * meta_tpp
    pages_per_slot_all_planes = 0
    for width, dname in ((words, "uint32"), (groups, "bfloat16"), (groups, "bfloat16")):
        _, _, _, groups_per_slot = compute_sparse_kv_geometry(
            cap_aligned,
            1,
            width,
            dtype_bytes=SPARSE_KV_DTYPE_BYTES[dname],
            page_size_bytes=pg,
        )
        pages_per_slot_all_planes += groups_per_slot * h_kv
    full_virtual_bytes = 2 * n_full * b * pages_per_slot_all_planes * pg
    min_pages = max(2 * n_full * 3 * h_kv, 2)
    explicit_host = host_ram_bytes is not None
    if explicit_host:
        if isinstance(host_ram_bytes, (bool, np.bool_)) or not isinstance(
            host_ram_bytes, (int, np.integer)
        ):
            raise ValueError(f"host_ram_bytes must be an integer, got {host_ram_bytes!r}")
        eff_host = int(host_ram_bytes)
    else:
        try:
            eff_host = int(host_phys_memory_bytes(default=0))
        except Exception:
            eff_host = 0

    env_wired = _resolve_env_wired_limit_bytes()
    if wired_limit_bytes is not None:
        if (
            isinstance(wired_limit_bytes, (bool, np.bool_))
            or not isinstance(wired_limit_bytes, (int, np.integer))
            or int(wired_limit_bytes) <= 0
        ):
            raise ValueError(
                f"wired_limit_bytes must be positive, got {wired_limit_bytes!r}"
            )
        eff_wired: int | None = int(wired_limit_bytes)
        if not explicit_host and env_wired is not None:
            eff_wired = min(eff_wired, env_wired)
    elif not explicit_host:
        eff_wired = env_wired
    else:
        eff_wired = None

    if eff_host <= 0:
        if eff_host < 0 or eff_wired is None:
            raise MemoryError(
                "Insufficient Two-Cap UMA headroom: cannot size placement-sparse KV budget "
                "when host_ram_bytes <= 0 and wired_limit_bytes is unset (fail-closed)"
            )
        binding_cap = eff_wired
        cap_desc = f"wired_limit cap ({eff_wired} B)"
    else:
        bucket_gb = _host_decimal_bucket_gb(eff_host)
        decimal_cap = _decimal_uma_cap_bytes(bucket_gb, float(uma_policy_fraction))
        wired_cap = recommended_safe_wired_limit_bytes(eff_host, 0)
        if eff_wired is not None:
            wired_cap = min(wired_cap, eff_wired)
        binding_cap = min(decimal_cap, wired_cap)
        cap_desc = (
            f"{bucket_gb} GB binding cap "
            f"({binding_cap} B; decimal={decimal_cap} B, wired={wired_cap} B)"
        )
    avail_for_kv = binding_cap - int(model_and_runtime_bytes)
    if avail_for_kv < min_pages * pg:
        raise MemoryError(
            f"Insufficient Two-Cap UMA headroom under {cap_desc} "
            f"after model+runtime ({int(model_and_runtime_bytes)} B)"
        )
    cap_budget = min(full_virtual_bytes, avail_for_kv)
    pages = max(min_pages, cap_budget // pg)
    return pages * pg


class FastQwen3Engine:
    """Unified Qwen3.5 / Qwen3.6 inference & structured-extraction engine (`M4` / `M5`)."""

    def __init__(
        self,
        *,
        home: str | Path | None = None,
        model_dir: str | Path | None = None,
        repo_id: str | None = None,
        model: FastQwen3Model | None = None,
        tokenizer: FastQwen3Tokenizer | None = None,
        mtp_drafter: Qwen3MtpDrafter | bool | None = None,
        lora_adapter: str | Path | None = None,
        vocab_out: int | None = None,
        default_mode: str = "auto",
        default_enable_thinking: bool = False,
        default_thinking_budget: int = 0,
        max_prefix_cache_entries: int = 8,
        prefix_cache_mb: int | str | None = "auto",
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_mb: int = 2048,
        prefix_disk_min_tokens: int = 2048,
        prefix_disk_admission_min_hits: int = 2,
        prefix_disk_pin_sessions: bool = False,
        prefix_disk_snapshot_stride: int = 2,
        prefix_disk_snapshot_precision: str = "fp32",
        prefix_disk_snapshot_codec: str = "auto",
        prompt_cache_tail: bool = True,
        suffix_cascade: bool | str | None = "auto",
        session_drafter_max_bytes: int = _MAX_SESSION_DRAFTER_BYTES,
        max_drafter_sessions: int = 8,
        kv_i8: bool | str = "auto",
        gdn_state_mode: str = "auto",
        kv_sketch_k: int | None = None,
        kv_sketch_min_len: int = 16384,
        kv_sketch_n_sinks: int = 16,
        kv_sketch_n_local: int = 128,
        mlx_cache_limit_mb: int = 256,
        max_b_slots: int | None = None,
        local_files_only: bool = True,
        allow_oversubscribe: bool = False,
        l5_dir: str | Path | None = None,
        l5_backend: str = "auto",
        xort_dir: str | Path | None = None,
        proud_basis: str | Path | None = None,
        use_placement_sparse: bool | Literal["auto"] = False,
        sparse_kv_budget_bytes: int | None = None,
        sparse_pool: SparseKvPagePool | None = None,
        prefill_chunk_size: int | str = "auto",
        deterministic: bool = False,
        warmup: bool = True,
    ) -> None:
        if l5_backend not in ("auto", "nax", "simdgroup"):
            raise ValueError(
                f"Unsupported l5_backend={l5_backend!r}; expected 'auto', 'nax', or 'simdgroup'"
            )
        self.deterministic: bool = bool(deterministic)
        if isinstance(prefill_chunk_size, str):
            if prefill_chunk_size.strip().lower() != "auto":
                raise ValueError(
                    "prefill_chunk_size must be 'auto' or a positive integer; "
                    f"got {prefill_chunk_size!r}"
                )
            _explicit_pchunk: int | None = 512 if self.deterministic else None
        elif (
            isinstance(prefill_chunk_size, (bool, np.bool_))
            or not isinstance(prefill_chunk_size, (int, np.integer))
            or int(prefill_chunk_size) < 1
        ):
            raise ValueError(
                "prefill_chunk_size must be 'auto' or a positive integer; "
                f"got {prefill_chunk_size!r}"
            )
        else:
            _explicit_pchunk = int(prefill_chunk_size)
        self._prefill_chunk_size_policy: int | str = prefill_chunk_size
        self._explicit_prefill_chunk_size: int | None = _explicit_pchunk
        self.prefill_chunk_size: int | None = _explicit_pchunk
        eff_placement_sparse = validate_use_placement_sparse(use_placement_sparse)
        if sparse_kv_budget_bytes is not None:
            if (
                isinstance(sparse_kv_budget_bytes, (bool, np.bool_))
                or not isinstance(sparse_kv_budget_bytes, (int, np.integer))
                or int(sparse_kv_budget_bytes) <= 0
            ):
                raise ValueError(
                    "sparse_kv_budget_bytes must be None or a positive integer; "
                    f"got {sparse_kv_budget_bytes!r}"
                )
            eff_sparse_budget_bytes: int | None = int(sparse_kv_budget_bytes)
        else:
            eff_sparse_budget_bytes = None
        if sparse_pool is not None and not isinstance(sparse_pool, SparseKvPagePool):
            raise TypeError(
                f"sparse_pool must be a SparseKvPagePool or None; got {type(sparse_pool).__name__}"
            )
        if eff_placement_sparse is True and sparse_pool is None:
            caps = probe_sparse_kv_capabilities()
            if not caps.available:
                raise RuntimeError(
                    "use_placement_sparse=True requested for FastQwen3Engine GrowingKVCache, "
                    f"but Metal 4 Placement Sparse is unavailable: {caps.reason}"
                )
        norm_suffix_cascade = _normalize_suffix_cascade(suffix_cascade)
        if (
            isinstance(session_drafter_max_bytes, (bool, np.bool_))
            or int(session_drafter_max_bytes) < 65_536
            or int(session_drafter_max_bytes) > _MAX_SESSION_DRAFTER_BYTES
        ):
            raise ValueError(
                "session_drafter_max_bytes must be in [65536, 4194304]; "
                f"got {session_drafter_max_bytes!r}"
            )
        if isinstance(max_drafter_sessions, (bool, np.bool_)) or int(max_drafter_sessions) < 1:
            raise ValueError(
                f"max_drafter_sessions must be >= 1; got {max_drafter_sessions!r}"
            )
        self.paths: Qwen3Paths = resolve_paths(home)
        self.default_mode = str(default_mode)
        self.default_enable_thinking = bool(default_enable_thinking)
        self.default_thinking_budget = int(default_thinking_budget)
        self.max_prefix_cache_entries = max(0, int(max_prefix_cache_entries))
        self.kv_i8_mode = kv_i8
        self.gdn_state_mode: str = _validate_engine_gdn_state_mode(gdn_state_mode)
        self.kv_sketch_k: int | None = None if kv_sketch_k is None else int(kv_sketch_k)
        self.kv_sketch_min_len: int = int(kv_sketch_min_len)
        self.kv_sketch_n_sinks: int = int(kv_sketch_n_sinks)
        self.kv_sketch_n_local: int = int(kv_sketch_n_local)
        if self.kv_sketch_k is not None:
            if self.kv_sketch_k <= self.kv_sketch_n_sinks + self.kv_sketch_n_local:
                raise ValueError("kv_sketch_k must exceed kv_sketch_n_sinks + kv_sketch_n_local")
            if not isinstance(kv_i8, bool) and str(kv_i8).strip().lower() != "auto":
                normalize_kv_mode(kv_i8)
        self._mlx_cache_limit_mb = int(mlx_cache_limit_mb)
        self._lock = threading.RLock()
        self._grammar_cache: OrderedDict[tuple[Any, ...], GrammarHelper] = OrderedDict()
        self._prefix_cache: OrderedDict[tuple[int, ...], HybridPrefixSnapshot] = OrderedDict()
        self._suffix_cascade_policy: bool | None = (
            False if self.deterministic else norm_suffix_cascade
        )
        self._session_drafter_max_bytes: int = int(session_drafter_max_bytes)
        self._max_drafter_sessions: int = int(max_drafter_sessions)
        self._session_drafters: OrderedDict[str, SessionSuffixTree] = OrderedDict()
        self._ephemeral_suffix_drafter: SessionSuffixTree | None = None
        self._active_stream: bool = False
        self.last_spec_stats: dict[str, Any] | None = None
        self.last_deer_stats: dict[str, Any] | None = None
        self._vision_model: Any | None = None
        self._memory_governor = LiveMemoryGovernor(min_b_slots=1)
        self.use_placement_sparse: bool | Literal["auto"] = eff_placement_sparse
        self.sparse_kv_budget_bytes: int | None = eff_sparse_budget_bytes
        self._external_sparse_pool: SparseKvPagePool | None = sparse_pool
        self._active_sparse_pools: set[SparseKvPagePool] = set()
        self._closed_disk_store_ids: set[int] = set()

        host_ram_bytes = host_phys_memory_bytes(default=24 * (1 << 30))
        self._host_ram_bytes: int = int(host_ram_bytes)
        self._is_low_ram: bool = 0 < host_ram_bytes <= (32 * (1 << 30))
        try:
            from fast_shared.hw_check import supports_apple10_nax

            self._is_apple10: bool = bool(supports_apple10_nax())
        except Exception:
            self._is_apple10 = False
        self._rolling_auto_host: bool = self._is_apple10 and 0 < host_ram_bytes <= _ROLLING_AUTO_MAX_HOST_GB * (1 << 30)
        if self.deterministic and l5_backend == "auto":
            l5_backend = "nax" if self._is_apple10 else "simdgroup"
        self.default_max_b_slots: int = (
            max(1, int(max_b_slots)) if max_b_slots is not None else (8 if self._is_low_ram else 64)
        )
        if prefix_cache_mb is None or prefix_cache_mb == 0:
            tree_budget = 0
            tree_admission_min_hits = 2
        elif str(prefix_cache_mb).strip().lower() == "auto":
            tree_budget = recommended_prefix_budget_bytes(host_ram_bytes)
            tree_admission_min_hits = 2
        else:
            tree_budget = max(0, int(prefix_cache_mb)) << 20
            tree_admission_min_hits = 1
        self.prefix_disk_snapshot_stride: int = max(0, int(prefix_disk_snapshot_stride))
        snap_prec_norm = str(prefix_disk_snapshot_precision).strip().lower()
        if snap_prec_norm not in ("fp32", "int8_ef4"):
            raise ValueError(
                f"Unsupported prefix_disk_snapshot_precision={prefix_disk_snapshot_precision!r}; "
                "expected 'fp32' or 'int8_ef4'"
            )
        self.prefix_disk_snapshot_precision: str = snap_prec_norm
        from fast_shared.prefix_disk import resolve_snapshot_codec

        snap_codec_norm = str(prefix_disk_snapshot_codec).strip().lower()
        resolve_snapshot_codec(snap_codec_norm)
        self.prefix_disk_snapshot_codec: str = snap_codec_norm
        self.prompt_cache_tail: bool = bool(prompt_cache_tail)
        self.prefix_disk_store: Any | None = None
        self.prefix_tree: PrefixTree | None = None
        self._prev_cache_limit: int | None = None
        self._prev_wired_limit: int | None = None
        self._governor_shed_cb: Any | None = None
        if prefix_disk_dir is not None and tree_budget > 0:
            from fast_shared.prefix_disk import PrefixDiskStore

            self.prefix_disk_store = PrefixDiskStore(
                prefix_disk_dir,
                disk_byte_budget=max(0, int(prefix_disk_budget_mb)) << 20,
                min_disk_tokens=int(prefix_disk_min_tokens),
                admission_min_hits=int(prefix_disk_admission_min_hits),
                pin_session=bool(prefix_disk_pin_sessions),
                snapshot_codec=self.prefix_disk_snapshot_codec,
            )
        try:
            self.prefix_tree = (
                PrefixTree(
                    chunk_tokens=DEFAULT_CHUNK_TOKENS,
                    byte_budget=tree_budget,
                    admission_min_hits=tree_admission_min_hits,
                    disk_store=self.prefix_disk_store,
                )
                if tree_budget > 0
                else None
            )

            if mlx_cache_limit_mb > 0 and hasattr(mx, "set_cache_limit"):
                try:
                    self._prev_cache_limit = int(mx.set_cache_limit(int(mlx_cache_limit_mb) << 20))
                except Exception:
                    self._prev_cache_limit = None

            self._applied_wired_limit, self._prev_wired_limit = apply_safe_wired_limit(mx_mod=mx)

            self._governor_shed_cb = self._on_memory_shed
            self._memory_governor.register_shed_callback(self._governor_shed_cb)

            xort_loaded_direct = False
            if model is not None and tokenizer is not None:
                self.model_dir: Path | None = model.model_dir
                self.model = model
                self.tokenizer = tokenizer
                self.mtp_drafter = None if isinstance(mtp_drafter, bool) else mtp_drafter
                self.model_name = str(repo_id or (model.model_dir.name if model.model_dir else "fast-qwen3"))
            else:
                resolved_dir = self.paths.resolve_model_dir(
                    model_dir,
                    repo_id=repo_id or DEFAULT_HF_REPO,
                    local_files_only=local_files_only,
                )
                self.model_dir = resolved_dir
                self.model_name = str(repo_id or resolved_dir.name)
                tok_path = self.paths.resolve_tokenizer_json(resolved_dir)
                raw_cfg = json.loads((resolved_dir / "config.json").read_text(encoding="utf-8"))
                tcfg = raw_cfg.get("text_config") or raw_cfg
                full_v = int(tcfg.get("vocab_size", 248320))
                self.tokenizer = tokenizer or FastQwen3Tokenizer(tok_path, full_vocab_size=full_v)

                remap: QwenVocabRemapper | None = None
                if vocab_out is not None and 0 < int(vocab_out) < full_v:
                    remap = QwenVocabRemapper.build_ascii_latin_subset(
                        self.tokenizer.backend_tokenizer,
                        full_vocab_size=full_v,
                        target_size=int(vocab_out),
                    )

                loaded_model, mtp_w = FastQwen3Model.from_pretrained(
                    resolved_dir,
                    vocab_remap=remap,
                    load_mtp_tensors=(mtp_drafter is not False),
                    allow_oversubscribe=allow_oversubscribe,
                    l5_dir=l5_dir,
                    l5_backend=l5_backend,
                    xort_dir=xort_dir,
                )
                xort_loaded_direct = xort_dir is not None
                self.model = loaded_model
                if mtp_drafter is False:
                    self.mtp_drafter = None
                elif mtp_drafter is None or mtp_drafter is True:
                    self.mtp_drafter = Qwen3MtpDrafter.from_mtp_weights(loaded_model, mtp_w)
                else:
                    self.mtp_drafter = mtp_drafter

            if self.deterministic:
                set_det_fn = getattr(self.model, "set_deterministic_dispatch", None)
                if callable(set_det_fn):
                    set_det_fn(True)
                mtp_block = getattr(self.mtp_drafter, "block", None)
                mtp_mlp = getattr(mtp_block, "mlp", None)
                if mtp_mlp is not None:
                    setattr(mtp_mlp, "_deterministic_dispatch", True)
                    if hasattr(mtp_mlp, "fp32_router"):
                        mtp_mlp.fp32_router = True

            self._l5_dir: Path | None = getattr(self.model, "_l5_dir", None)
            self._l5_backend: str | None = getattr(self.model, "_l5_backend", None)
            self._xort_dir: Path | None = getattr(self.model, "_xort_dir", None)
            if xort_dir is not None and not xort_loaded_direct:
                req_xort = Path(xort_dir).expanduser().resolve()
                if not (
                    self._xort_dir is not None
                    and Path(self._xort_dir).expanduser().resolve() == req_xort
                ):
                    from fast_shared.xort_io import install_xort_adapters_from_dir

                    install_xort_adapters_from_dir(self.model, xort_dir)
                    self._xort_dir = req_xort

            if lora_adapter is not None:
                self.model.load_lora_adapter(lora_adapter)
            self.proud_runtime: Any | None = None
            if proud_basis is not None:
                from fast_shared.subspace_adapter import ProudAdapterRuntime, load_proud_adapter_npz

                self.proud_runtime = ProudAdapterRuntime(self.model, load_proud_adapter_npz(proud_basis))

            tok_real_vocab = int(self.tokenizer.backend_tokenizer.get_vocab_size(with_added_tokens=True))
            self._tok_real_vocab: int = tok_real_vocab
            self._new_to_old: np.ndarray = (
                self.model.vocab_remap.new_to_old
                if self.model.vocab_remap is not None
                else np.arange(min(self.model.vocab_n, tok_real_vocab), dtype=np.int32)
            )
            self._new_to_old_mx: mx.array | None = (
                mx.array(self._new_to_old, dtype=mx.int32) if self.model.vocab_remap is not None else None
            )

            if warmup:
                self._run_warmup()
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    def _effective_gdn_state_mode(self) -> str:
        return str(getattr(self, "gdn_state_mode", "auto") or "auto")

    def _acquire_growing_sparse_pool(
        self,
        *,
        kv_mode: KVMode,
        batch_size: int,
        capacity: int,
    ) -> tuple[SparseKvPagePool | None, int | None, SparseKvPagePool | None]:
        """Return `(pool_to_use, sparse_capacity, owned_pool_to_close)` for quantized `GrowingKVCache`.

        Honors default-OFF (`use_placement_sparse=False`), Two-Cap fail-closed resident-weight
        budgeting (never coercing `None -> 0.0`), and caller-owned injected `sparse_pool`.
        """
        eff_sparse = getattr(self, "use_placement_sparse", False)
        if eff_sparse is False or kv_mode == "bf16":
            return None, None, None
        eff_cap = max(1, int(capacity))
        ext_pool = getattr(self, "_external_sparse_pool", None)
        if ext_pool is not None:
            if ext_pool.closed:
                raise RuntimeError("Injected sparse_pool is closed")
            return ext_pool, eff_cap, None
        caps = probe_sparse_kv_capabilities()
        if not caps.available:
            if eff_sparse is True:
                raise RuntimeError(
                    "use_placement_sparse=True requested for FastQwen3Engine GrowingKVCache, "
                    f"but Metal 4 Placement Sparse is unavailable: {caps.reason}"
                )
            return None, None, None
        layers = getattr(self.model, "layers", None) or ()
        full_layers = [ly for ly in layers if not getattr(ly, "is_linear", False)]
        if not full_layers:
            return None, None, None
        explicit_budget = getattr(self, "sparse_kv_budget_bytes", None)
        try:
            if explicit_budget is not None:
                eff_budget = int(explicit_budget)
            else:
                sa0 = getattr(full_layers[0], "self_attn", None)
                cfg = getattr(self.model, "cfg", None)
                n_kv = int(
                    getattr(
                        sa0,
                        "num_kv_heads",
                        getattr(cfg, "num_key_value_heads", 4),
                    )
                )
                hd = int(getattr(sa0, "head_dim", getattr(cfg, "head_dim", 256)))
                model_rt_bytes = estimate_qwen3_resident_model_and_runtime_bytes(
                    self.model,
                    b_slots=max(1, int(batch_size)),
                    gdn_state_mode=self._effective_gdn_state_mode(),
                )
                eff_budget = recommended_qwen3_quant_sparse_kv_budget_bytes(
                    n_full_layers=len(full_layers),
                    b_slots=max(1, int(batch_size)),
                    cap=eff_cap,
                    n_kv=n_kv,
                    head_dim=hd,
                    kv_mode=kv_mode,
                    group_size=64,
                    wired_limit_bytes=getattr(self, "_applied_wired_limit", None),
                    model_and_runtime_bytes=model_rt_bytes,
                )
            owned_pool = SparseKvPagePool(budget_bytes=eff_budget)
        except MemoryError:
            if eff_sparse == "auto":
                return None, None, None
            raise
        pools = getattr(self, "_active_sparse_pools", None)
        if isinstance(pools, set):
            pools.add(owned_pool)
        return owned_pool, eff_cap, owned_pool

    def _release_growing_sparse_cache(
        self,
        cache: Sequence[Any] | None,
        owned_pool: SparseKvPagePool | None = None,
    ) -> None:
        """Close sparse `GrowingKVCache` buffers and any engine-owned `SparseKvPagePool`."""
        try:
            close_hybrid_cache(cache, owned_pool=owned_pool)
        finally:
            if owned_pool is not None:
                pools = getattr(self, "_active_sparse_pools", None)
                if isinstance(pools, set):
                    pools.discard(owned_pool)

    def _make_model_cache(self, **kwargs: Any) -> Any:
        mode = self._effective_gdn_state_mode()
        make_fn = self.model.make_cache
        if mode != "auto" or _fn_accepts_kwarg(make_fn, "gdn_state_mode"):
            kwargs.setdefault("gdn_state_mode", mode)
        if kwargs.get("sparse_pool") is None:
            kwargs.pop("sparse_pool", None)
            kwargs.pop("sparse_capacity", None)
        elif not (
            _fn_accepts_kwarg(make_fn, "sparse_pool")
            and _fn_accepts_kwarg(make_fn, "sparse_capacity")
        ):
            if getattr(self, "use_placement_sparse", False) is True:
                raise RuntimeError(
                    "use_placement_sparse=True requested, but model.make_cache does not accept "
                    "sparse_pool/sparse_capacity"
                )
            kwargs.pop("sparse_pool", None)
            kwargs.pop("sparse_capacity", None)
        return make_fn(**kwargs)

    def _run_warmup(self) -> None:
        cache = self._make_model_cache(kv_step=32)
        dummy = mx.array([[1, 2]], dtype=mx.int32)
        logits = self.model(dummy, cache)
        mx.eval(logits)
        mx.clear_cache()

    def _engine_lock(self) -> Any:
        lock = getattr(self, "_lock", None)
        return lock if lock is not None else nullcontext()

    def _check_no_active_stream(self, op_name: str) -> None:
        """Fail closed if a `generate_stream` generator is currently active on this engine."""
        if getattr(self, "_active_stream", False):
            raise RuntimeError(
                f"Cannot call {op_name} while a generate_stream is active on this engine"
            )

    @contextmanager
    def _no_active_stream_scope(self, op_name: str) -> Iterator[None]:
        self._check_no_active_stream(op_name)
        yield

    @contextmanager
    def _stream_scope(self) -> Iterator[None]:
        """Fail closed on same-thread re-entrant `generate_stream` interleaving."""
        if getattr(self, "_active_stream", False):
            raise RuntimeError(
                "Concurrent or re-entrant generate_stream iteration on the same "
                "FastQwen3Engine is not supported"
            )
        self._active_stream = True
        try:
            yield
        finally:
            self._active_stream = False

    @contextmanager
    def _batch_preexisting_scope(self) -> Iterator[None]:
        ptree_snap = getattr(self, "prefix_tree", None)
        if ptree_snap is not None and callable(getattr(ptree_snap, "snapshot_known_keys", None)):
            self._batch_pre_chunk_keys, _ = ptree_snap.snapshot_known_keys()
        else:
            self._batch_pre_chunk_keys = None
        self._batch_pre_pfx_cache_keys = frozenset(self._prefix_cache.keys())
        self._batch_pfx_cache_reused: dict[tuple[int, ...], int] = {}
        try:
            yield
        finally:
            self._batch_pre_chunk_keys = None
            self._batch_pre_pfx_cache_keys = None
            self._batch_pfx_cache_reused = {}

    def clear_prefix_cache(self, *, clear_disk: bool = False) -> int:
        """Release cached prompt state without unloading model weights."""
        with self._engine_lock():
            self._check_no_active_stream("clear_prefix_cache")
            self._prefix_cache.clear()
            if self.prefix_tree is None:
                return 0
            freed = self.prefix_tree.clear()
            if clear_disk and self.prefix_tree.disk_store is not None:
                self.prefix_tree.disk_store.clear()
            return freed

    def _on_memory_shed(self, *_args: Any) -> None:
        with self._engine_lock():
            self._grammar_cache.clear()
            self._prefix_cache.clear()
            if not getattr(self, "_active_stream", False):
                self.clear_session_drafters()
            if self.prefix_tree is not None:
                self.prefix_tree.clear()
            if hasattr(self, "model") and hasattr(self.model, "clear_mpp_packed_weights"):
                self.model.clear_mpp_packed_weights()

    def close(self) -> None:
        with self._engine_lock():
            self._check_no_active_stream("close")
            with ExitStack() as cleanup:
                if hasattr(mx, "clear_cache"):
                    cleanup.callback(mx.clear_cache)

                def _restore_wired() -> None:
                    prev_wl = getattr(self, "_prev_wired_limit", None)
                    if prev_wl is not None:
                        restore_wired_limit(prev_wl, mx_mod=mx)
                        self._prev_wired_limit = None

                cleanup.callback(_restore_wired)

                def _restore_cache_limit() -> None:
                    prev_cl = getattr(self, "_prev_cache_limit", None)
                    if prev_cl is not None and hasattr(mx, "set_cache_limit"):
                        try:
                            mx.set_cache_limit(prev_cl)
                        except Exception:
                            pass
                        self._prev_cache_limit = None

                cleanup.callback(_restore_cache_limit)
                cleanup.callback(gc.collect)

                model = getattr(self, "model", None)
                if model is not None:
                    if hasattr(model, "close"):
                        cleanup.callback(model.close)
                    elif hasattr(model, "clear_mpp_packed_weights"):
                        cleanup.callback(model.clear_mpp_packed_weights)

                pools_attr = getattr(self, "_active_sparse_pools", None)
                active_pools = list(pools_attr) if pools_attr is not None else []
                for sp_pool in active_pools:
                    def _close_pool(p: Any = sp_pool, pool_set: Any = pools_attr) -> None:
                        try:
                            p.close()
                        except Exception:
                            if isinstance(pool_set, set):
                                pool_set.discard(p)
                            return
                        if isinstance(pool_set, set):
                            pool_set.discard(p)

                    cleanup.callback(_close_pool)

                ds = getattr(self, "prefix_disk_store", None)
                close_ds = getattr(ds, "close", None)
                if callable(close_ds):
                    def _close_disk_store(store: Any = ds, fn: Any = close_ds) -> None:
                        closed_ids = getattr(self, "_closed_disk_store_ids", None)
                        if closed_ids is None:
                            closed_ids = set()
                            self._closed_disk_store_ids = closed_ids
                        if id(store) not in closed_ids:
                            fn()
                            closed_ids.add(id(store))

                    cleanup.callback(_close_disk_store)

                def _clear_local_caches() -> None:
                    self._vision_model = None
                    if hasattr(self, "_grammar_cache"):
                        self._grammar_cache.clear()
                    if hasattr(self, "_prefix_cache"):
                        self._prefix_cache.clear()
                    if hasattr(self, "_session_drafters"):
                        self.clear_session_drafters()

                cleanup.callback(_clear_local_caches)

                ptree = getattr(self, "prefix_tree", None)
                if ptree is not None:
                    cleanup.callback(ptree.clear)
                    if getattr(ptree, "disk_store", None) is not None:
                        def _flush_tree_best_effort(t: Any = ptree) -> None:
                            try:
                                t.flush_to_disk()
                            except Exception:
                                pass

                        cleanup.callback(_flush_tree_best_effort)

                cb = getattr(self, "_governor_shed_cb", None)
                if cb is not None and hasattr(self, "_memory_governor"):
                    def _unreg_shed(c: Any = cb) -> None:
                        self._memory_governor.unregister_shed_callback(c)
                        self._governor_shed_cb = None

                    cleanup.callback(_unreg_shed)

    def __enter__(self) -> FastQwen3Engine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @contextmanager
    def _proud_batch_scope(
        self,
        *,
        enable_thinking: bool = False,
        use_proud_adapter: bool = True,
    ) -> Iterator[int]:
        """Activate reversible batch-scoped PROUD bypass strictly when non-thinking (`fs-bdfx`)."""
        pr_rt = getattr(self, "proud_runtime", None)
        if pr_rt is None or not bool(use_proud_adapter) or bool(enable_thinking):
            yield 0
            return
        with pr_rt.batch_scope(enabled=True) as n_wrapped:
            yield n_wrapped

    def _kv_sketch_kwargs(self, batch_size: int = 1) -> dict[str, Any]:
        if self.kv_sketch_k is None or int(batch_size) != 1:
            return {}
        return {
            "kv_sketch_k": self.kv_sketch_k,
            "kv_sketch_min_len": self.kv_sketch_min_len,
            "kv_sketch_n_sinks": self.kv_sketch_n_sinks,
            "kv_sketch_n_local": self.kv_sketch_n_local,
        }

    def _resolve_kv_i8(self, batch_size: int, kv_alloc: int) -> KVMode:
        """Resolve lossless KV precision (`'bf16'` short, `'q4_quarot'` long/heavy batch `3.56x` KV & `2.13x` faster than `q8`)."""
        if isinstance(self.kv_i8_mode, bool):
            return "q8" if self.kv_i8_mode else "bf16"
        mode_s = str(self.kv_i8_mode).strip().lower()
        if mode_s == "auto":
            q_ctx_cutoff = (
                (16384 if self._is_low_ram else 32768)
                if self._is_apple10
                else (8192 if self._is_low_ram else 16384)
            )
            pressure_cutoff = 262_144 if self._is_low_ram else 524_288
            bs = max(1, int(batch_size))
            ctx = max(1, int(kv_alloc))
            if ctx >= q_ctx_cutoff or (bs * ctx) >= pressure_cutoff:
                return "q4_quarot" if (int(self.model.cfg.head_dim) % 64 == 0) else "q8"
            return "bf16"
        return normalize_kv_mode(mode_s)

    def get_grammar(
        self,
        schema: str | Mapping[str, Any],
        *,
        whitespace_flexible: bool | None = None,
        separators: tuple[str, str] | None = None,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        **_ignored: Any,
    ) -> GrammarHelper:
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        with self._engine_lock():
            self._check_no_active_stream("get_grammar")
            return self._get_grammar_helper(
                schema,
                whitespace_flexible,
                separators=separators,
                unordered_object_keys=unordered_object_keys,
                max_tokens=max_tokens,
                finite_set_trie=finite_set_trie,
            )

    def _get_grammar(
        self,
        schema: str | Mapping[str, Any],
        *,
        whitespace_flexible: bool | None = None,
        separators: tuple[str, str] | None = None,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
        **_ignored: Any,
    ) -> GrammarHelper:
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        return self._get_grammar_helper(
            schema,
            whitespace_flexible,
            separators=separators,
            unordered_object_keys=unordered_object_keys,
            max_tokens=max_tokens,
            finite_set_trie=finite_set_trie,
        )

    def _get_grammar_helper(
        self,
        schema: str | Mapping[str, Any],
        whitespace_flexible: bool | None,
        *,
        separators: tuple[str, str] | None = None,
        unordered_object_keys: bool = False,
        max_tokens: int | None = None,
        finite_set_trie: bool = False,
    ) -> GrammarHelper:
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if separators is not None:
            if (
                not isinstance(separators, tuple)
                or len(separators) != 2
                or not isinstance(separators[0], str)
                or not isinstance(separators[1], str)
            ):
                raise ValueError(f"separators must be a 2-tuple of strings or None, got {separators!r}")
            eff_separators = separators
        else:
            # Keep compact-comma default `(",", ": ")` when whitespace_flexible is None:
            # Base M5 B=16 paired ABBA (fs-d4ju, job-5ff0ac48550a) proved unconditional `(", ", ": ")`
            # regresses rolling decode latency +12.69% (65.47 -> 73.78 s) because +23% forced `mid_ff`
            # `' "'` tokens are stepped 1/step in `rolling.py:4371-4396`, despite +2.67 pp BFCL AST.
            # Explicit opt-in `separators=(", ", ": ")` stays supported above until rolling FF coalescing lands.
            eff_separators = (",", ": ") if whitespace_flexible is None else (",", ":")
        norm_s = normalize_json_schema(dict(schema) if isinstance(schema, Mapping) else schema)
        if isinstance(max_tokens, bool):
            raise ValueError(f"max_tokens must be an integer or None, got {max_tokens!r}")
        eff_max_tokens = None if max_tokens is None else int(max_tokens)
        eff_fst = bool(finite_set_trie)
        eff_unordered = unordered_object_keys
        model_obj = getattr(self, "model", None)
        has_full_vocab_fb = bool(
            getattr(model_obj, "_cold_lm_head", None) is not None
            or getattr(model_obj, "has_full_vocab_fallback", False)
        )
        base_key = (norm_s, whitespace_flexible, eff_separators, eff_unordered)
        key: Any = (
            base_key
            if (eff_max_tokens is None and not eff_fst)
            else (
                (*base_key, eff_max_tokens, eff_fst, True)
                if (has_full_vocab_fb and eff_max_tokens is not None)
                else (*base_key, eff_max_tokens, eff_fst)
            )
        )
        with self._engine_lock():
            if key in self._grammar_cache:
                if hasattr(self._grammar_cache, "move_to_end"):
                    self._grammar_cache.move_to_end(key)
                return self._grammar_cache[key]
            gh = GrammarHelper(
                self.tokenizer,
                norm_s,
                new_to_old=self._new_to_old,
                separators=eff_separators,
                whitespace_flexible=whitespace_flexible,
                max_whitespace_run=(DEFAULT_MAX_WHITESPACE_RUN if whitespace_flexible is True else 0),
                eos_token_id=self.tokenizer.eos_token_id,
                unordered_object_keys=eff_unordered,
                max_tokens=eff_max_tokens,
                finite_set_trie=eff_fst,
                budget_full_vocab=has_full_vocab_fb,
            )
            self._grammar_cache[key] = gh
            if len(self._grammar_cache) > 32:
                if isinstance(self._grammar_cache, OrderedDict):
                    self._grammar_cache.popitem(last=False)
                else:
                    self._grammar_cache.pop(next(iter(self._grammar_cache)))
            return gh

    def pin_prefix_session(self, token_ids: Sequence[int], *, pinned: bool = True) -> bool:
        """Explicitly pin or unpin a prompt token prefix for 1st-turn L2 disk persistence."""
        if self.prefix_tree is None:
            return False
        return bool(self.prefix_tree.pin_session(token_ids, pinned=pinned))

    def release_prefix_session(self, session_id: str, *, evict: bool = False) -> int:
        """Mark completed single-session prefix leaves reclaimable without disturbing shared multi-session prefixes."""
        if self.prefix_tree is None:
            return 0
        return int(self.prefix_tree.release_session(session_id, evict=evict))

    def _ensure_session_drafter_state(self) -> OrderedDict[str, SessionSuffixTree]:
        sessions = getattr(self, "_session_drafters", None)
        if sessions is None:
            sessions = OrderedDict()
            self._session_drafters = sessions
        if not hasattr(self, "_session_drafter_max_bytes"):
            self._session_drafter_max_bytes = _MAX_SESSION_DRAFTER_BYTES
        if not hasattr(self, "_max_drafter_sessions"):
            self._max_drafter_sessions = 8
        if not hasattr(self, "_ephemeral_suffix_drafter"):
            self._ephemeral_suffix_drafter = None
        return sessions

    def _get_or_create_session_drafter_locked(self, session_id: str) -> SessionSuffixTree:
        """Internal helper (caller holds `_engine_lock()`): return or lazily allocate a session drafter."""
        sessions = self._ensure_session_drafter_state()
        sid = str(session_id)
        existing = sessions.get(sid)
        if existing is not None:
            sessions.move_to_end(sid)
            return existing
        max_sess = max(1, int(getattr(self, "_max_drafter_sessions", 8)))
        while len(sessions) >= max_sess:
            sessions.popitem(last=False)
        max_b = max(
            65_536,
            min(
                _MAX_SESSION_DRAFTER_BYTES,
                int(getattr(self, "_session_drafter_max_bytes", _MAX_SESSION_DRAFTER_BYTES)),
            ),
        )
        drafter = SessionSuffixTree(max_bytes=max_b, adaptive_gate=True)
        sessions[sid] = drafter
        return drafter

    def get_or_create_session_drafter(self, session_id: str) -> SessionSuffixTree:
        """Return (or lazily allocate) a bounded-LRU `SessionSuffixTree` (`<=4 MiB`) for `session_id`."""
        with self._engine_lock():
            self._check_no_active_stream("get_or_create_session_drafter")
            return self._get_or_create_session_drafter_locked(session_id)

    def clear_session_drafters(self, session_id: str | None = None) -> int:
        """Clear one `session_id` or all cached `SessionSuffixTree` buffers (and ephemeral buffer)."""
        with self._engine_lock():
            self._check_no_active_stream("clear_session_drafters")
            sessions = getattr(self, "_session_drafters", None)
            if session_id is not None:
                if sessions is None:
                    return 0
                return 1 if sessions.pop(str(session_id), None) is not None else 0
            freed = len(sessions) if sessions is not None else 0
            if sessions is not None:
                sessions.clear()
            self._ephemeral_suffix_drafter = None
            return freed

    def reset_session_drafters(self, session_id: str | None = None) -> int:
        """Alias for `clear_session_drafters` resetting cached per-session suffix drafters."""
        return self.clear_session_drafters(session_id=session_id)

    def _resolve_session_suffix_drafter(
        self,
        *,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
    ) -> tuple[SessionSuffixTree | None, bool]:
        if getattr(self, "deterministic", False):
            return None, False
        with self._engine_lock():
            if session_drafter is not None:
                return session_drafter, True
            if session_id is not None:
                return self._get_or_create_session_drafter_locked(session_id), True
            self._ensure_session_drafter_state()
            if self._ephemeral_suffix_drafter is None:
                max_b = max(
                    65_536,
                    min(
                        _MAX_SESSION_DRAFTER_BYTES,
                        int(getattr(self, "_session_drafter_max_bytes", _MAX_SESSION_DRAFTER_BYTES)),
                    ),
                )
                self._ephemeral_suffix_drafter = SessionSuffixTree(max_bytes=max_b, adaptive_gate=True)
            else:
                self._ephemeral_suffix_drafter.reset_session()
            return self._ephemeral_suffix_drafter, False

    def _resolve_cascade_drafter(
        self,
        *,
        suffix_cascade: bool | str | None = None,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
    ) -> tuple[SessionSuffixTree | None, bool]:
        """Resolve `SessionSuffixTree` for Suffix->MTP cascade honoring engine/request opt-in precedence."""
        if getattr(self, "deterministic", False):
            return None, False
        req_policy = _normalize_suffix_cascade(suffix_cascade)
        if req_policy is False:
            return None, False
        with self._engine_lock():
            if req_policy is True:
                eff_enabled = True
            else:
                eng_policy = getattr(self, "_suffix_cascade_policy", None)
                if eng_policy is False:
                    eff_enabled = False
                elif eng_policy is True or session_drafter is not None or session_id is not None:
                    eff_enabled = True
                else:
                    eff_enabled = bool(_DEFAULT_AUTO_SUFFIX_CASCADE)
            if not eff_enabled:
                return None, False
            return self._resolve_session_suffix_drafter(
                session_drafter=session_drafter,
                session_id=session_id,
            )

    def _select_qwen3_tail_snap_depth(
        self,
        ids_list: Sequence[int],
        *,
        depth: int,
        n_full_chunks: int,
        ct: int,
        prefill_chunk_size: int,
        ram_snap_depths: set[int],
        prev_stop_depth: int | None = None,
    ) -> int | None:
        """Select at most 1 evict-first chunk-aligned near-tail depth (`fs-n20i` Part A, 0.0 drift)."""
        anchor_d = depth if prev_stop_depth is None else max(depth, int(prev_stop_depth))
        if ct <= 0 or n_full_chunks <= anchor_d + 1 or not getattr(self, "prompt_cache_tail", True):
            return None
        base_c = math.lcm(max(1, int(prefill_chunk_size)), ct)
        eff_c = 1024 if (base_c <= 1024 and (1024 % base_c) == 0) else base_c
        total_tok = min(len(ids_list), n_full_chunks * ct)
        tail_pos = near_tail_checkpoint_pos(
            total_tok,
            eff_c,
            ct,
            start_pos=anchor_d * ct,
        )
        if tail_pos > anchor_d * ct:
            tail_d = tail_pos // ct
            if anchor_d < tail_d < n_full_chunks and tail_d not in ram_snap_depths:
                return tail_d
        return None

    def _restore_from_tree_and_advance_chunks(
        self,
        token_ids: Sequence[int],
        *,
        kv_alloc: int,
        use_kvi8: bool | str,
        limit: int,
        sightings: int = 1,
        prefix_profile: str = "auto",
        request_stats: dict[str, Any] | None = None,
        sparse_pool: SparseKvPagePool | None = None,
        sparse_capacity: int | None = None,
        session_id: str | None = None,
    ) -> tuple[list[DeltaSlotCache | GrowingKVCache], int]:
        """Restore longest cached `PrefixTree` branch and atomically publish newly crossed `256`-tok chunks."""
        ptree = self.prefix_tree
        ct = ptree.chunk_tokens if ptree is not None else 0
        sketch_kw = self._kv_sketch_kwargs(1)
        sp_kw: dict[str, Any] = (
            {"sparse_pool": sparse_pool, "sparse_capacity": sparse_capacity}
            if sparse_pool is not None
            else {}
        )
        if ptree is None or ct <= 0 or limit < ct:
            if request_stats is not None:
                request_stats["cache_read_input_tokens"] = 0
            return self._make_model_cache(kv_step=kv_alloc, kv_i8=use_kvi8, **sketch_kw, **sp_kw), 0

        ids_list = [int(t) for t in token_ids]
        ds = ptree.disk_store
        match = (
            ptree.match(ids_list, limit=limit, needs_snapshot=True, restore_deepest_snapshot_from_disk=True)
            if ds is not None
            else ptree.match(ids_list, limit=limit, needs_snapshot=True)
        )
        n_full_chunks = limit // ct
        cache: list[DeltaSlotCache | GrowingKVCache] | None = None
        uncommitted_keys: list[str] = []
        try:
            if not match.is_empty and match.snapshot is not None:
                if session_id is not None:
                    ptree.record(match, restored=True, session_id=session_id)
                else:
                    ptree.record(match, restored=True)
                cache = self._make_model_cache(kv_step=kv_alloc, kv_i8=use_kvi8, **sketch_kw, **sp_kw)
                gdn_idx = 0
                kv_idx = 0
                for entry in cache:
                    if isinstance(entry, DeltaSlotCache):
                        snap_item = match.snapshot[gdn_idx]
                        conv = snap_item[0]
                        entry.conv_state = conv
                        if len(snap_item) == 4:
                            _, codes, scales, ef = snap_item
                            entry.rec_state = (
                                dequantize_gdn_state_ef4(codes, scales, ef, dtype=mx.float32)
                                if codes is not None
                                else None
                            )
                        elif len(snap_item) == 3:
                            _, codes, scales = snap_item
                            entry.rec_state = (
                                dequantize_gdn_state_block32(codes, scales, out_dtype=mx.float32)
                                if codes is not None
                                else None
                            )
                        else:
                            _, rec_raw = snap_item
                            entry.rec_state = (
                                rec_raw if (rec_raw is None or rec_raw.dtype == mx.float32) else rec_raw.astype(mx.float32)
                            )
                        gdn_idx += 1
                    elif isinstance(entry, GrowingKVCache):
                        entry.append_chunk_payloads([ch[kv_idx] for ch in match.chunks])
                        kv_idx += 1
                start_pos = match.reused_tokens
                if request_stats is not None:
                    pre_keys = getattr(self, "_batch_pre_chunk_keys", None)
                    request_stats["cache_read_input_tokens"] = ptree.preexisting_reused_tokens(match, pre_keys)
                parent_key: str | None = match.keys[-1]
                depth = len(match.keys)
                should_write = bool(ptree.should_write_snapshots()) and n_full_chunks > depth
            else:
                cache = self._make_model_cache(kv_step=kv_alloc, kv_i8=use_kvi8, **sketch_kw, **sp_kw)
                start_pos = 0
                if request_stats is not None:
                    request_stats["cache_read_input_tokens"] = 0
                parent_key = None
                depth = 0
                if n_full_chunks > 0:
                    admit_fn = getattr(ptree, "admit_prefix", None)
                    if callable(admit_fn):
                        if ds is not None and ds.is_pinned(chain_key(ROOT_KEY, ids_list[:ct])):
                            should_write = bool(
                                admit_fn(
                                    ids_list,
                                    profile=prefix_profile,
                                    sightings=sightings,
                                    admission_min_hits=1,
                                )
                            )
                        else:
                            should_write = bool(admit_fn(ids_list, profile=prefix_profile, sightings=sightings))
                    else:
                        should_write = bool(ptree.should_write_snapshots())
                else:
                    should_write = False
                ptree.record(
                    match,
                    restored=False,
                    count_for_circuit_breaker=(
                        should_write
                        or ptree.circuit_breaker_open
                        or getattr(ptree, "admission_min_hits", 1) <= 1
                    ),
                )

            # Publish each newly crossed chunk atomically with strided GDN snapshots (roll back if budget exceeded).
            if should_write and n_full_chunks > depth:
                det_mode_pfx = bool(getattr(self, "deterministic", False))
                total_tok = n_full_chunks * ct
                disk_snap_depths: set[int] = set()
                use_fp32_disk = det_mode_pfx or (self.prefix_disk_snapshot_precision == "fp32")
                first_chunk_key = chain_key(ROOT_KEY, ids_list[:ct])
                disk_admitted = bool(
                    ds is not None
                    and ds.is_admitted(
                        first_chunk_key=first_chunk_key,
                        total_tokens=total_tok,
                    )
                )
                leaf_exact_fp32 = bool(det_mode_pfx or (use_fp32_disk and disk_admitted))
                is_quant = bool(use_kvi8) and str(use_kvi8).strip().lower() not in ("false", "bf16", "0", "none")
                snap_stride = 16 if is_quant else 8
                tree_budget_cur = int(getattr(ptree, "byte_budget", 0) or 0)
                est_gdn_snap_bytes = _estimate_qwen3_gdn_snapshot_bytes(
                    self.model, exact_fp32=leaf_exact_fp32
                )
                dense_short = _allow_qwen3_dense_short_ram_snapshots(
                    total_tok=total_tok,
                    new_chunks=n_full_chunks - depth,
                    byte_budget=tree_budget_cur,
                    est_gdn_snapshot_bytes=est_gdn_snap_bytes,
                )
                ram_snap_depths = _select_qwen3_ram_snap_depths(
                    depth=depth,
                    n_full_chunks=n_full_chunks,
                    chunk_tokens=ct,
                    snap_stride=snap_stride,
                    byte_budget=tree_budget_cur,
                    est_gdn_snapshot_bytes=est_gdn_snap_bytes,
                )
                if (
                    not dense_short
                    and ds is not None
                    and self.prefix_disk_snapshot_stride > 0
                    and disk_admitted
                ):
                    # HiState (arXiv:2610.41508): demote fine-grained stride=2 (512-tok) GDN checkpoints
                    # straight to SSD while keeping RAM snapshots sparse (deepest-only) so KV chunks stay hot in RAM.
                    d_pos = snapshot_boundaries(
                        depth * ct,
                        total_tok,
                        chunk_tokens=ct,
                        snapshot_stride=self.prefix_disk_snapshot_stride,
                        include_deepest=True,
                    )
                    ram_snap_depths = {n_full_chunks}
                    disk_snap_depths = {p // ct for p in d_pos} - ram_snap_depths

                det_prefill_chunk = self._resolve_prefill_chunk_size(limit) if det_mode_pfx else ct
                step_chunks = (
                    det_prefill_chunk // ct
                    if (det_mode_pfx and det_prefill_chunk >= ct and (det_prefill_chunk % ct) == 0)
                    else 1
                )
                if step_chunks > 1:
                    aligned_ram: set[int] = {n_full_chunks} if n_full_chunks in ram_snap_depths else set()
                    for sd in ram_snap_depths:
                        if depth < sd < n_full_chunks:
                            al = depth + ((sd - depth) // step_chunks) * step_chunks
                            if depth < al < n_full_chunks:
                                aligned_ram.add(al)
                    aligned_disk: set[int] = set()
                    for sd in disk_snap_depths:
                        if depth < sd < n_full_chunks:
                            al = depth + ((sd - depth) // step_chunks) * step_chunks
                            if depth < al < n_full_chunks and al not in aligned_ram:
                                aligned_disk.add(al)
                    ram_snap_depths = aligned_ram
                    disk_snap_depths = aligned_disk

                prev_stop_d = max(
                    (sd for sd in (ram_snap_depths | disk_snap_depths) if sd < n_full_chunks),
                    default=depth,
                )
                tail_snap_d = self._select_qwen3_tail_snap_depth(
                    ids_list,
                    depth=depth,
                    n_full_chunks=n_full_chunks,
                    ct=ct,
                    prefill_chunk_size=det_prefill_chunk if step_chunks > 1 else ct,
                    ram_snap_depths=ram_snap_depths | disk_snap_depths,
                    prev_stop_depth=prev_stop_d,
                )
                # Never promote an evict-first tail to FP32 over an `int8_ef4` durable leaf (`fs-n20i`).
                tail_exact_fp32 = bool(leaf_exact_fp32)
                est_tail_snap_bytes = (
                    _estimate_qwen3_gdn_snapshot_bytes(self.model, exact_fp32=tail_exact_fp32)
                    if tail_snap_d is not None
                    else 0
                )
                if (
                    tail_snap_d is not None
                    and tree_budget_cur > 0
                    and (
                        est_tail_snap_bytes > tree_budget_cur
                        or (
                            n_full_chunks in ram_snap_depths
                            and est_tail_snap_bytes + est_gdn_snap_bytes > tree_budget_cur
                        )
                    )
                ):
                    tail_snap_d = None

                def _capture_gdn_snapshot(*, exact_fp32: bool) -> tuple[tuple[Any, ...], ...]:
                    gdn_snap: list[tuple[Any, ...]] = []
                    gdn_to_eval: list[mx.array] = []
                    assert cache is not None
                    for layer_idx, entry in enumerate(cache):
                        if isinstance(entry, DeltaSlotCache):
                            cv = mx.contiguous(entry.conv_state) if entry.conv_state is not None else None
                            if cv is not None:
                                gdn_to_eval.append(cv)
                            rec = entry.rec_state
                            if rec is None:
                                gdn_snap.append((cv, None))
                            elif exact_fp32 or layer_idx == 0 or int(rec.shape[-1]) < 32 or (int(rec.shape[-1]) % 32) != 0:
                                # Keep model layer 0 (and non-multiple-of-32 Dk or exact SSD snapshots) FP32 (`fs-qwk2`, `fs-h2bc`).
                                rec_f32 = mx.contiguous(rec if rec.dtype == mx.float32 else rec.astype(mx.float32))
                                gdn_to_eval.append(rec_f32)
                                gdn_snap.append((cv, rec_f32))
                            else:
                                q_c, s_c, ef_c = quantize_gdn_state_ef4(rec)
                                gdn_to_eval.extend((q_c, s_c, ef_c))
                                gdn_snap.append((cv, q_c, s_c, ef_c))
                    if gdn_to_eval:
                        mx.eval(*gdn_to_eval)  # guard: allow-eval
                    return tuple(gdn_snap)

                def _tail_fits_before_capture(need_bytes: int) -> bool:
                    if tree_budget_cur <= 0:
                        return True
                    if need_bytes > tree_budget_cur:
                        return False
                    cur_held = int(getattr(ptree, "bytes_held", 0) or 0)
                    if cur_held + need_bytes <= tree_budget_cur:
                        return True
                    ram_nodes_c = getattr(ptree, "_nodes", None)
                    if not isinstance(ram_nodes_c, dict):
                        return True
                    with lock_ctx:
                        tail_keys_c = getattr(ptree, "_tail_snapshot_keys", ())
                        rec_keys_c = getattr(ptree, "_reclaimable_nodes", ())
                        pinned_c = getattr(ptree, "_pinned_entries", ())
                        reclaimable_b = sum(
                            ram_nodes_c[k].total_bytes
                            for k in rec_keys_c
                            if k in ram_nodes_c and k not in pinned_c
                        )
                        tail_b = sum(
                            ram_nodes_c[k].snapshot_bytes
                            for k in tail_keys_c
                            if (
                                k in ram_nodes_c
                                and k not in pinned_c
                                and k not in rec_keys_c
                                and ram_nodes_c[k].is_tail_checkpoint
                                and ram_nodes_c[k].snapshot is not None
                            )
                        )
                        return (int(ptree.bytes_held) - reclaimable_b - tail_b + need_bytes) <= tree_budget_cur

                ram_lock = getattr(ptree, "_lock", None)
                lock_ctx = ram_lock if ram_lock is not None else nullcontext()
                has_snap_fn = getattr(ptree, "has_snapshot", None)
                all_snap_depths = ram_snap_depths | disk_snap_depths | (
                    {tail_snap_d} if tail_snap_d is not None else set()
                )
                d_cur = depth + 1
                while d_cur <= n_full_chunks:
                    batch_end_d = min(d_cur + step_chunks - 1, n_full_chunks)
                    if step_chunks > 1:
                        for sd in range(d_cur, batch_end_d + 1):
                            if sd in all_snap_depths:
                                batch_end_d = sd
                                break
                    b_start = (d_cur - 1) * ct
                    b_end = batch_end_d * ct
                    _ = self.model.forward_hidden(mx.array([ids_list[b_start:b_end]], dtype=mx.int32), cache)

                    batch_kv_rows: list[tuple[int, list[int], tuple[tuple[Any, ...], ...]]] = []
                    exp_end_key = parent_key if parent_key is not None else ROOT_KEY
                    for d_i in range(d_cur, batch_end_d + 1):
                        c_s = (d_i - 1) * ct
                        c_e = d_i * ct
                        c_t = ids_list[c_s:c_e]
                        exp_end_key = chain_key(exp_end_key, c_t)
                        kv_payload: list[tuple[Any, ...]] = []
                        for entry in cache:
                            if isinstance(entry, GrowingKVCache) and entry.offset >= c_e:
                                kv_payload.append(entry.extract_chunk_payload(c_s, c_e))
                        batch_kv_rows.append((d_i, c_t, tuple(kv_payload)))

                    need_tail_snap = (tail_snap_d is not None) and (batch_end_d == tail_snap_d)
                    need_disk_snap = (not need_tail_snap) and (batch_end_d in disk_snap_depths)
                    need_ram_snap = (
                        (not need_tail_snap) and (not need_disk_snap) and (batch_end_d in ram_snap_depths)
                    )
                    pre_has_snap = bool(callable(has_snap_fn) and has_snap_fn(exp_end_key))
                    gdn_snap_t: tuple[tuple[Any, ...], ...] | None = None
                    if need_tail_snap:
                        if not pre_has_snap and _tail_fits_before_capture(est_tail_snap_bytes):
                            gdn_snap_t = _capture_gdn_snapshot(exact_fp32=tail_exact_fp32)
                    elif need_disk_snap:
                        if not pre_has_snap:
                            gdn_snap_t = _capture_gdn_snapshot(exact_fp32=use_fp32_disk)
                    elif need_ram_snap:
                        if not pre_has_snap:
                            gdn_snap_t = _capture_gdn_snapshot(exact_fp32=leaf_exact_fp32)

                    pub_failed = False
                    with lock_ctx:
                        ram_nodes = getattr(ptree, "_nodes", None)
                        for d_i, c_toks, kv_p in batch_kv_rows:
                            expected_key = chain_key(parent_key if parent_key is not None else ROOT_KEY, c_toks)
                            existed_before = isinstance(ram_nodes, dict) and expected_key in ram_nodes
                            if session_id is not None:
                                new_key = ptree.insert(
                                    parent=parent_key,
                                    tokens=c_toks,
                                    depth=d_i,
                                    chunk=kv_p,
                                    session_id=session_id,
                                )
                            else:
                                new_key = ptree.insert(
                                    parent=parent_key,
                                    tokens=c_toks,
                                    depth=d_i,
                                    chunk=kv_p,
                                )
                            if new_key is None:
                                if uncommitted_keys:
                                    ptree.rollback_keys(uncommitted_keys)
                                    uncommitted_keys.clear()
                                pub_failed = True
                                break
                            if not existed_before:
                                uncommitted_keys.append(new_key)
                            parent_key = new_key

                        if not pub_failed and parent_key is not None:
                            already_has_snap = bool(callable(has_snap_fn) and has_snap_fn(parent_key))
                            if need_tail_snap:
                                if already_has_snap:
                                    uncommitted_keys.clear()
                                elif gdn_snap_t is not None:
                                    att_kw: dict[str, Any] = {"is_tail_checkpoint": True}
                                    if session_id is not None:
                                        att_kw["session_id"] = session_id
                                    attached = ptree.attach_snapshot(
                                        parent_key,
                                        gdn_snap_t,
                                        **att_kw,
                                    )
                                    if attached:
                                        uncommitted_keys.clear()
                            elif need_disk_snap:
                                if already_has_snap:
                                    promote_fn = getattr(ptree, "promote_tail_snapshot", None)
                                    promoted = bool(promote_fn(parent_key)) if callable(promote_fn) else False
                                    if (
                                        promoted
                                        and ds is not None
                                        and ds.peek_snapshot(parent_key) is None
                                        and not ds.contains(parent_key)
                                    ):
                                        ptree.demote_snapshot_to_disk(parent_key, session_tokens=total_tok)
                                    uncommitted_keys.clear()
                                else:
                                    if gdn_snap_t is None:
                                        gdn_snap_t = _capture_gdn_snapshot(exact_fp32=use_fp32_disk)
                                    if ptree.demote_snapshot_to_disk(
                                        parent_key, snapshot=gdn_snap_t, session_tokens=total_tok
                                    ):
                                        uncommitted_keys.clear()
                            elif need_ram_snap:
                                if already_has_snap:
                                    promote_fn = getattr(ptree, "promote_tail_snapshot", None)
                                    if callable(promote_fn):
                                        promote_fn(parent_key)
                                    uncommitted_keys.clear()
                                else:
                                    if gdn_snap_t is None:
                                        gdn_snap_t = _capture_gdn_snapshot(exact_fp32=leaf_exact_fp32)
                                    if session_id is not None:
                                        attached = ptree.attach_snapshot(
                                            parent_key,
                                            gdn_snap_t,
                                            rollback_keys_on_fail=uncommitted_keys,
                                            session_id=session_id,
                                        )
                                    else:
                                        attached = ptree.attach_snapshot(
                                            parent_key,
                                            gdn_snap_t,
                                            rollback_keys_on_fail=uncommitted_keys,
                                        )
                                    if not attached:
                                        uncommitted_keys.clear()
                                        pub_failed = True
                                    else:
                                        uncommitted_keys.clear()
                    start_pos = b_end
                    d_cur = batch_end_d + 1
                    if pub_failed:
                        break
                if uncommitted_keys:
                    ptree.rollback_keys(uncommitted_keys)
                    uncommitted_keys.clear()
        except BaseException:
            if uncommitted_keys:
                try:
                    ptree.rollback_keys(uncommitted_keys)
                except Exception:
                    pass
            if sparse_pool is not None and cache is not None:
                close_hybrid_cache(cache)
            raise

        assert cache is not None
        return cache, start_pos

    def _restore_prefix_into_rolling_slot(
        self,
        cache: Any,
        slot_id: int,
        prompt_ids: Sequence[int],
        *,
        session_id: str | None = None,
        pin_session: bool = False,
        cache_control: Any | None = None,
        record_miss: bool = True,
    ) -> int:
        """Restore longest RAM or L2-disk `PrefixTree` branch atomically into a `RollingHybridCache` slot."""
        if getattr(self, "supports_prefix_cache", True) is False:
            return 0
        ptree = getattr(self, "prefix_tree", None)
        if ptree is None:
            return 0
        ct = int(getattr(ptree, "chunk_tokens", 0) or 0)
        budget = int(getattr(ptree, "byte_budget", 0) or 0)
        if ct <= 0 or budget <= 0:
            return 0

        ids_list = [int(t) for t in prompt_ids]
        if len(ids_list) - 1 < ct:
            return 0
        limit = ((len(ids_list) - 1) // ct) * ct
        if limit < ct:
            return 0

        layer_caches = getattr(cache, "layer_caches", None)
        if not isinstance(layer_caches, Sequence) or not layer_caches:
            return 0
        b_slots = int(getattr(cache, "b_slots", 0) or 0)
        cap = int(getattr(cache, "cap", 0) or 0)
        sid = int(slot_id)
        if not (0 <= sid < b_slots) or cap < ct:
            return 0
        if int(getattr(cache, "shared_prefix_len", 0) or 0) > 0:
            return 0

        gdn_entries = [e for e in layer_caches if isinstance(e, RollingDeltaSlotCache)]
        kv_entries = [e for e in layer_caches if isinstance(e, RollingKVCache)]
        if len(gdn_entries) + len(kv_entries) != len(layer_caches):
            return 0

        ds = getattr(ptree, "disk_store", None)
        if ds is None:
            ds = getattr(self, "prefix_disk_store", None)
        fkey = chain_key(ROOT_KEY, ids_list[:ct])
        if pin_session and ds is not None:
            if getattr(ptree, "disk_store", None) is not None and callable(
                getattr(ptree, "pin_session", None)
            ):
                ptree.pin_session(fkey, pinned=True)
            elif callable(getattr(ds, "pin_session", None)):
                ds.pin_session(fkey, pinned=True)

        match = (
            ptree.match(
                ids_list,
                limit=limit,
                needs_snapshot=True,
                restore_deepest_snapshot_from_disk=True,
            )
            if ds is not None
            else ptree.match(ids_list, limit=limit, needs_snapshot=True)
        )
        if match.is_empty or match.snapshot is None or not match.chunks:
            if record_miss:
                ptree.record(match, restored=False, count_for_circuit_breaker=False)
            return 0

        reused = int(match.reused_tokens)
        if reused < ct or reused > min(limit, cap) or reused != len(match.chunks) * ct:
            if record_miss:
                ptree.record(match, restored=False, count_for_circuit_breaker=False)
            return 0

        # Phase 1: validate EVERY GDN and KV layer format/shape BEFORE mutating cache.
        if not isinstance(match.snapshot, (tuple, list)) or len(match.snapshot) != len(gdn_entries):
            if record_miss:
                ptree.record(match, restored=False, count_for_circuit_breaker=False)
            return 0
        for ch in match.chunks:
            if not isinstance(ch, (tuple, list)) or len(ch) != len(kv_entries):
                if record_miss:
                    ptree.record(match, restored=False, count_for_circuit_breaker=False)
                return 0

        from fast_shared.gdn_kernels import quantize_gdn_state_blk32

        prepared_gdn: list[tuple[RollingDeltaSlotCache, tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]]] = []
        try:
            for g_entry, snap_item in zip(gdn_entries, match.snapshot):
                if not isinstance(snap_item, tuple) or len(snap_item) not in (2, 3, 4):
                    raise ValueError("Invalid GDN snapshot tuple length")
                conv = snap_item[0]
                if conv is not None:
                    if not isinstance(conv, mx.array) or conv.shape != (1, g_entry.conv_depth, g_entry.channels):
                        raise ValueError("GDN snapshot conv shape/type mismatch")
                exp_rec_shape = (1, g_entry.hv, g_entry.dv, g_entry.dk)
                rec_val: mx.array | tuple[mx.array, ...] | None = None
                if len(snap_item) == 2:
                    _, rec_raw = snap_item
                    if rec_raw is not None:
                        if not isinstance(rec_raw, mx.array) or rec_raw.shape != exp_rec_shape:
                            raise ValueError("GDN dense snapshot rec shape/type mismatch")
                        if g_entry.state_mode == "fp32":
                            rec_val = rec_raw if rec_raw.dtype == mx.float32 else rec_raw.astype(mx.float32)
                        elif g_entry.state_mode == "bf16":
                            rec_val = rec_raw if rec_raw.dtype == mx.bfloat16 else rec_raw.astype(mx.bfloat16)
                        elif g_entry.state_mode == "int8_ef4":
                            rec_val = quantize_gdn_state_ef4(rec_raw)
                        else:
                            rec_val = quantize_gdn_state_blk32(rec_raw)
                elif len(snap_item) == 4:
                    _, codes, scales, ef = snap_item
                    if codes is not None:
                        if (
                            not isinstance(codes, mx.array)
                            or not isinstance(scales, mx.array)
                            or not isinstance(ef, mx.array)
                            or codes.shape != exp_rec_shape
                            or scales.shape != (1, g_entry.hv, g_entry.dv, g_entry.dk // 32)
                            or ef.shape != (1, g_entry.hv, g_entry.dv, g_entry.dk // 4)
                        ):
                            raise ValueError("GDN int8_ef4 snapshot shape/type mismatch")
                        if (
                            g_entry.state_mode == "int8_ef4"
                            and codes.dtype == mx.int8
                            and scales.dtype == mx.bfloat16
                            and ef.dtype == mx.uint16
                        ):
                            rec_val = (codes, scales, ef)
                        else:
                            rec_f32 = dequantize_gdn_state_ef4(codes, scales, ef, dtype=mx.float32)
                            if g_entry.state_mode == "fp32":
                                rec_val = rec_f32
                            elif g_entry.state_mode == "bf16":
                                rec_val = rec_f32.astype(mx.bfloat16)
                            elif g_entry.state_mode == "int8_ef4":
                                rec_val = quantize_gdn_state_ef4(rec_f32)
                            else:
                                rec_val = quantize_gdn_state_blk32(rec_f32)
                else:
                    _, codes, scales = snap_item
                    if codes is not None:
                        if (
                            not isinstance(codes, mx.array)
                            or not isinstance(scales, mx.array)
                            or codes.shape != exp_rec_shape
                            or scales.shape != (1, g_entry.hv, g_entry.dv, g_entry.dk // 32)
                        ):
                            raise ValueError("GDN int8_blk32 snapshot shape/type mismatch")
                        if (
                            g_entry.state_mode == "int8_blk32"
                            and codes.dtype == mx.int8
                            and scales.dtype == mx.bfloat16
                        ):
                            rec_val = (codes, scales)
                        else:
                            rec_f32 = dequantize_gdn_state_block32(codes, scales, out_dtype=mx.float32)
                            if g_entry.state_mode == "fp32":
                                rec_val = rec_f32
                            elif g_entry.state_mode == "bf16":
                                rec_val = rec_f32.astype(mx.bfloat16)
                            elif g_entry.state_mode == "int8_ef4":
                                rec_val = quantize_gdn_state_ef4(rec_f32)
                            else:
                                rec_val = quantize_gdn_state_blk32(rec_f32)
                prepared_gdn.append((g_entry, (conv, rec_val)))

            prepared_kv: list[tuple[RollingKVCache, tuple[mx.array, mx.array]]] = []
            for k_i, kv_entry in enumerate(kv_entries):
                layer_chunks = [ch[k_i] for ch in match.chunks]
                if not layer_chunks or not all(isinstance(c, tuple) for c in layer_chunks):
                    raise ValueError("Invalid KV chunk container")
                if all(len(c) == 2 and isinstance(c[0], mx.array) and isinstance(c[1], mx.array) for c in layer_chunks):
                    tot_t = 0
                    for kc, vc in layer_chunks:
                        if (
                            kc.ndim != 4
                            or vc.ndim != 4
                            or int(kc.shape[0]) != 1
                            or int(kc.shape[1]) != kv_entry.n_kv
                            or int(kc.shape[3]) != kv_entry.head_dim
                            or vc.shape != kc.shape
                            or kc.dtype not in (mx.bfloat16, mx.float16, mx.float32)
                            or vc.dtype not in (mx.bfloat16, mx.float16, mx.float32)
                        ):
                            raise ValueError("BF16 KV chunk shape mismatch")
                        tot_t += int(kc.shape[2])
                    if tot_t != reused:
                        raise ValueError("BF16 KV chunk token count mismatch")
                    # Cast non-BF16 chunks BEFORE concatenate to avoid 2x float32 transient upcast on mixed bf16/fp16.
                    ks_bf16 = [
                        c[0] if c[0].dtype == mx.bfloat16 else c[0].astype(mx.bfloat16)
                        for c in layer_chunks
                    ]
                    vs_bf16 = [
                        c[1] if c[1].dtype == mx.bfloat16 else c[1].astype(mx.bfloat16)
                        for c in layer_chunks
                    ]
                    k_cat = ks_bf16[0] if len(ks_bf16) == 1 else mx.concatenate(ks_bf16, axis=2)
                    v_cat = vs_bf16[0] if len(vs_bf16) == 1 else mx.concatenate(vs_bf16, axis=2)
                else:
                    if not all(
                        (
                            (len(c) == 2 and isinstance(c[0], mx.array) and isinstance(c[1], mx.array))
                            or (len(c) == 3 and c[0] == b"kv_win_v1")
                            or (
                                len(c) == 7
                                and isinstance(c[0], (bytes, bytearray, str))
                                and (
                                    (bytes(c[0]).decode("ascii") if isinstance(c[0], (bytes, bytearray)) else str(c[0]))
                                    in ("q8", "q4_quarot")
                                )
                            )
                            or (len(c) == 4 and all(isinstance(p, mx.array) for p in c))
                        )
                        for c in layer_chunks
                    ):
                        raise ValueError("Unsupported or mismatched KV chunk format")
                    tmp_kv = GrowingKVCache(step=max(1, reused), kv_i8="bf16")
                    tmp_kv.append_chunk_payloads(layer_chunks)
                    if (
                        tmp_kv.offset != reused
                        or tmp_kv.keys is None
                        or tmp_kv.values is None
                        or tmp_kv.keys.shape[:2] != (1, kv_entry.n_kv)
                        or int(tmp_kv.keys.shape[3]) != kv_entry.head_dim
                        or tmp_kv.values.shape != tmp_kv.keys.shape
                    ):
                        raise ValueError("Decoded KV chunk shape/length mismatch")
                    k_slice = tmp_kv.keys[:, :, :reused, :]
                    v_slice = tmp_kv.values[:, :, :reused, :]
                    k_cat = k_slice if k_slice.dtype == mx.bfloat16 else k_slice.astype(mx.bfloat16)
                    v_cat = v_slice if v_slice.dtype == mx.bfloat16 else v_slice.astype(mx.bfloat16)
                prepared_kv.append((kv_entry, (k_cat, v_cat)))
        except (ValueError, TypeError, KeyError, IndexError):
            if record_miss:
                ptree.record(match, restored=False, count_for_circuit_breaker=False)
            return 0

        # Phase 2: commit atomically into `slot_id` (rolling back slot completely on any failure).
        try:
            cache.reset_slots([sid])
            has_sparse = getattr(cache, "sparse_pool", None) is not None
            if has_sparse:
                cache.ensure_sparse_pages_for_step([sid], [0], reused)
            idx_mx = mx.array([sid], dtype=mx.int32)
            for kv_entry, (k_cat, v_cat) in prepared_kv:
                kv_entry.scatter_prefill(
                    sid,
                    k_cat,
                    v_cat,
                    start_pos=0,
                    already_mapped=has_sparse,
                )
            for g_entry, (conv_val, rec_val) in prepared_gdn:
                if conv_val is not None:
                    g_entry.conv_state[idx_mx] = (
                        conv_val if conv_val.dtype == g_entry.conv_dtype else conv_val.astype(g_entry.conv_dtype)
                    )
                if rec_val is not None:
                    g_entry.write_slots(idx_mx, rec_val)
            cache.slot_pos[sid] = reused
            cache.slot_valid_len[sid] = reused
            mx.eval(*cache.state_arrays())  # guard: allow-eval
        except BaseException:
            try:
                cache.reset_slots([sid])
            except Exception:
                pass
            raise

        ptree.record(
            match,
            restored=True,
            count_for_circuit_breaker=True,
            session_id=session_id,
        )
        if (
            session_id is not None
            and ds is not None
            and getattr(ptree, "disk_store", None) is None
            and callable(getattr(ds, "tag_session", None))
        ):
            for mk in match.keys:
                ds.tag_session(mk, session_id)
        if (
            cache_control is not None
            and match.keys
            and callable(getattr(ptree, "pin_key", None))
        ):
            try:
                ptree.pin_key(
                    match.keys[-1],
                    cache_control=cache_control,
                    session_id=session_id,
                )
            except ValueError:
                pass
        return reused

    def _advance_and_publish_prefix_for_rolling_slot(
        self,
        cache: Any,
        slot_id: int,
        prompt_ids: Sequence[int],
        *,
        start_pos: int = 0,
        sightings: int = 1,
        session_id: str | None = None,
        pin_session: bool = False,
        cache_control: Any | None = None,
        prefill_chunk_size: int = 512,
    ) -> tuple[int, int]:
        """Advance a rolling slot across chunk-aligned prefix boundaries and atomically publish KV+GDN state."""
        cur_start = int(start_pos)
        if getattr(self, "supports_prefix_cache", True) is False:
            return cur_start, 0
        ptree = getattr(self, "prefix_tree", None)
        if ptree is None:
            return cur_start, 0
        ct = int(getattr(ptree, "chunk_tokens", 0) or 0)
        budget = int(getattr(ptree, "byte_budget", 0) or 0)
        if ct <= 0 or budget <= 0:
            return cur_start, 0

        ids_list = [int(t) for t in prompt_ids]
        limit = ((len(ids_list) - 1) // ct) * ct
        if limit <= cur_start or limit < ct:
            return cur_start, 0
        if (cur_start % ct) != 0:
            return cur_start, 0

        layer_caches = getattr(cache, "layer_caches", None)
        if not isinstance(layer_caches, Sequence) or not layer_caches:
            return cur_start, 0
        if not callable(getattr(cache, "_prefill_single_chunked", None)):
            return cur_start, 0
        sid = int(slot_id)
        if not (0 <= sid < int(getattr(cache, "b_slots", 0) or 0)) or limit > int(getattr(cache, "cap", 0) or 0):
            return cur_start, 0
        if int(getattr(cache, "shared_prefix_len", 0) or 0) > 0:
            return cur_start, 0

        gdn_entries = [e for e in layer_caches if isinstance(e, RollingDeltaSlotCache)]
        kv_entries = [e for e in layer_caches if isinstance(e, RollingKVCache)]
        if len(gdn_entries) + len(kv_entries) != len(layer_caches):
            return cur_start, 0

        ds = getattr(ptree, "disk_store", None)
        if ds is None:
            ds = getattr(self, "prefix_disk_store", None)
        fkey = chain_key(ROOT_KEY, ids_list[:ct])
        if pin_session and ds is not None:
            if getattr(ptree, "disk_store", None) is not None and callable(
                getattr(ptree, "pin_session", None)
            ):
                ptree.pin_session(fkey, pinned=True)
            elif callable(getattr(ds, "pin_session", None)):
                ds.pin_session(fkey, pinned=True)

        if cur_start == 0:
            admit_fn = getattr(ptree, "admit_prefix", None)
            is_pinned_disk = bool(
                ds is not None and callable(getattr(ds, "is_pinned", None)) and ds.is_pinned(fkey)
            )
            if callable(admit_fn):
                if is_pinned_disk:
                    should_write = bool(
                        admit_fn(ids_list, profile="auto", sightings=sightings, admission_min_hits=1)
                    )
                else:
                    should_write = bool(admit_fn(ids_list, profile="auto", sightings=sightings))
            else:
                should_write = bool(ptree.should_write_snapshots("auto"))
            ptree.record(
                PrefixMatch(),
                restored=False,
                count_for_circuit_breaker=(
                    should_write
                    or bool(getattr(ptree, "circuit_breaker_open", False))
                    or int(getattr(ptree, "admission_min_hits", 1) or 1) <= 1
                ),
            )
        else:
            should_write = bool(ptree.should_write_snapshots("auto"))

        if not should_write:
            return cur_start, 0

        depth = cur_start // ct
        n_full_chunks = limit // ct
        total_tok = n_full_chunks * ct
        parent_key: str | None = None
        for d in range(1, depth + 1):
            c_toks = ids_list[(d - 1) * ct : d * ct]
            parent_key = chain_key(parent_key if parent_key is not None else ROOT_KEY, c_toks)

        has_quant_gdn = any(e.state_mode in ("int8_ef4", "int8_blk32") for e in gdn_entries)
        est_rolling_gdn_bytes = _estimate_qwen3_rolling_gdn_snapshot_bytes(gdn_entries)
        disk_snap_depths: set[int] = set()
        if has_quant_gdn:
            # Align GDN snapshot stops with `prefill_chunk_size` so quantized GDN state
            # experiences the exact same chunk boundaries as cold rolling prefill (0.0 ULP),
            # while striding RAM snapshots so short `<= 1024`-tok prefixes stay leaf-only.
            step_chunks = max(1, int(prefill_chunk_size) // ct) if int(prefill_chunk_size) >= ct else 1
            eff_ram_stride = max(step_chunks, ((8 + step_chunks - 1) // step_chunks) * step_chunks)
            snap_pos = snapshot_boundaries(
                depth * ct,
                total_tok,
                chunk_tokens=ct,
                snapshot_stride=eff_ram_stride,
                include_deepest=True,
            )
            ram_snap_depths = {p // ct for p in snap_pos}
            if (
                ds is not None
                and self.prefix_disk_snapshot_stride > 0
                and ds.is_admitted(first_chunk_key=fkey, total_tokens=total_tok)
            ):
                eff_stride = max(step_chunks, int(self.prefix_disk_snapshot_stride))
                d_pos = snapshot_boundaries(
                    depth * ct,
                    total_tok,
                    chunk_tokens=ct,
                    snapshot_stride=eff_stride,
                    include_deepest=True,
                )
                ram_snap_depths = {n_full_chunks}
                disk_snap_depths = {p // ct for p in d_pos} - ram_snap_depths
        else:
            dense_short = _allow_qwen3_dense_short_ram_snapshots(
                total_tok=total_tok,
                new_chunks=n_full_chunks - depth,
                byte_budget=budget,
                est_gdn_snapshot_bytes=est_rolling_gdn_bytes,
            )
            ram_snap_depths = _select_qwen3_ram_snap_depths(
                depth=depth,
                n_full_chunks=n_full_chunks,
                chunk_tokens=ct,
                snap_stride=8,
                byte_budget=budget,
                est_gdn_snapshot_bytes=est_rolling_gdn_bytes,
            )
            if (
                not dense_short
                and ds is not None
                and self.prefix_disk_snapshot_stride > 0
                and ds.is_admitted(first_chunk_key=fkey, total_tokens=total_tok)
            ):
                d_pos = snapshot_boundaries(
                    depth * ct,
                    total_tok,
                    chunk_tokens=ct,
                    snapshot_stride=self.prefix_disk_snapshot_stride,
                    include_deepest=True,
                )
                ram_snap_depths = {n_full_chunks}
                disk_snap_depths = {p // ct for p in d_pos} - ram_snap_depths

        from fast_shared.gdn_cache import _detach_copy

        def _capture_rolling_gdn_snapshot() -> tuple[tuple[Any, ...], ...]:
            gdn_snap: list[tuple[Any, ...]] = []
            to_eval: list[mx.array] = []
            for entry in gdn_entries:
                entry.flush_replay_ring()
                cv = _detach_copy(entry.conv_state[sid : sid + 1])
                to_eval.append(cv)
                if entry.state_mode == "int8_ef4":
                    pools = entry._blk32_pools()
                    parts = tuple(_detach_copy(p[sid : sid + 1]) for p in pools)
                    to_eval.extend(parts)
                    gdn_snap.append((cv, parts[0], parts[1], parts[2]))
                elif entry.state_mode == "int8_blk32":
                    pools = entry._blk32_pools()
                    parts = tuple(_detach_copy(p[sid : sid + 1]) for p in pools)
                    to_eval.extend(parts)
                    gdn_snap.append((cv, parts[0], parts[1]))
                else:
                    assert entry.rec_state is not None
                    rec_c = _detach_copy(entry.rec_state[sid : sid + 1])
                    rec_f32 = rec_c if rec_c.dtype == mx.float32 else rec_c.astype(mx.float32)
                    to_eval.append(rec_f32)
                    gdn_snap.append((cv, rec_f32))
            if to_eval:
                mx.eval(*to_eval)  # guard: allow-eval
            return tuple(gdn_snap)

        def _extract_rolling_kv_chunk(c_start: int, c_end: int) -> tuple[tuple[mx.array, mx.array], ...]:
            idx_mx = mx.array([sid], dtype=mx.int32)
            chunk_layers: list[tuple[mx.array, mx.array]] = []
            to_eval: list[mx.array] = []
            for entry in kv_entries:
                if entry._sparse_slot is not None:
                    entry.apply_alias_fence()
                assert entry.k_buf is not None and entry.v_buf is not None
                kc = mx.contiguous(
                    mx.take(entry.k_buf[:, c_start:c_end], idx_mx, axis=0).transpose(0, 2, 1, 3)
                )
                vc = mx.contiguous(
                    mx.take(entry.v_buf[:, c_start:c_end], idx_mx, axis=0).transpose(0, 2, 1, 3)
                )
                chunk_layers.append((kc, vc))
                to_eval.extend((kc, vc))
            if to_eval:
                mx.eval(*to_eval)  # guard: allow-eval
            return tuple(chunk_layers)

        if cur_start == 0:
            cache.reset_slots([sid])

        # Align all intermediate periodic stops (`< n_full_chunks`) relative to `depth` modulo
        # `step_chunks = prefill_chunk_size // ct` so odd `depth` NEVER splits 512-tok GDN chunks (`fs-n20i`).
        roll_step_chunks = (
            int(prefill_chunk_size) // ct
            if (int(prefill_chunk_size) >= ct and (int(prefill_chunk_size) % ct) == 0)
            else 1
        )
        if roll_step_chunks > 1:
            al_ram_r: set[int] = {n_full_chunks} if n_full_chunks in ram_snap_depths else set()
            for sd in ram_snap_depths:
                if depth < sd < n_full_chunks:
                    al = depth + ((sd - depth) // roll_step_chunks) * roll_step_chunks
                    if depth < al < n_full_chunks:
                        al_ram_r.add(al)
            al_disk_r: set[int] = set()
            for sd in disk_snap_depths:
                if depth < sd < n_full_chunks:
                    al = depth + ((sd - depth) // roll_step_chunks) * roll_step_chunks
                    if depth < al < n_full_chunks and al not in al_ram_r:
                        al_disk_r.add(al)
            ram_snap_depths = al_ram_r
            disk_snap_depths = al_disk_r

        prev_stop_d_roll = max(
            (sd for sd in (ram_snap_depths | disk_snap_depths) if sd < n_full_chunks),
            default=depth,
        )
        tail_snap_d = self._select_qwen3_tail_snap_depth(
            ids_list,
            depth=depth,
            n_full_chunks=n_full_chunks,
            ct=ct,
            prefill_chunk_size=prefill_chunk_size,
            ram_snap_depths=ram_snap_depths | disk_snap_depths,
            prev_stop_depth=prev_stop_d_roll,
        )
        if (
            tail_snap_d is not None
            and budget > 0
            and (
                est_rolling_gdn_bytes > budget
                or (
                    n_full_chunks in ram_snap_depths
                    and 2 * est_rolling_gdn_bytes > budget
                )
            )
        ):
            tail_snap_d = None
        tail_snap_depths: set[int] = {tail_snap_d} if tail_snap_d is not None else set()
        stop_depths = sorted(ram_snap_depths | disk_snap_depths | tail_snap_depths)
        cur_pos = cur_start
        cur_d = depth
        uncommitted_keys: list[str] = []
        inserted_chunks = 0
        last_attached_key: str | None = None
        all_kv_chunks_cache: list[tuple[tuple[mx.array, mx.array], ...]] = []

        has_snap_fn = getattr(ptree, "has_snapshot", None)
        ram_lock = getattr(ptree, "_lock", None)
        lock_ctx = ram_lock if ram_lock is not None else nullcontext()
        try:
            for stop_d in stop_depths:
                stop_tok = stop_d * ct
                cache._prefill_single_chunked(
                    sid,
                    ids_list[:stop_tok],
                    start_pos=cur_pos,
                    prefill_chunk_size=max(1, int(prefill_chunk_size)),
                )
                step_kv_payloads: list[tuple[int, list[int], tuple[tuple[mx.array, mx.array], ...]]] = []
                exp_stop_key = parent_key if parent_key is not None else ROOT_KEY
                for d in range(cur_d + 1, stop_d + 1):
                    c_s = (d - 1) * ct
                    c_e = d * ct
                    c_t = ids_list[c_s:c_e]
                    exp_stop_key = chain_key(exp_stop_key, c_t)
                    kv_p = _extract_rolling_kv_chunk(c_s, c_e)
                    step_kv_payloads.append((d, c_t, kv_p))
                    all_kv_chunks_cache.append(kv_p)

                pre_has_snap = bool(callable(has_snap_fn) and has_snap_fn(exp_stop_key))
                gdn_snap_t: tuple[tuple[Any, ...], ...] | None = None
                if not pre_has_snap:
                    if stop_d in tail_snap_depths:
                        should_cap_tail = True
                        if budget > 0 and (int(getattr(ptree, "bytes_held", 0) or 0) + est_rolling_gdn_bytes > budget):
                            ram_nodes_r = getattr(ptree, "_nodes", None)
                            if isinstance(ram_nodes_r, dict):
                                with lock_ctx:
                                    rec_k = getattr(ptree, "_reclaimable_nodes", ())
                                    tail_k = getattr(ptree, "_tail_snapshot_keys", ())
                                    pin_k = getattr(ptree, "_pinned_entries", ())
                                    rec_b = sum(
                                        ram_nodes_r[k].total_bytes
                                        for k in rec_k
                                        if k in ram_nodes_r and k not in pin_k
                                    )
                                    tl_b = sum(
                                        ram_nodes_r[k].snapshot_bytes
                                        for k in tail_k
                                        if (
                                            k in ram_nodes_r
                                            and k not in pin_k
                                            and k not in rec_k
                                            and ram_nodes_r[k].is_tail_checkpoint
                                            and ram_nodes_r[k].snapshot is not None
                                        )
                                    )
                                    should_cap_tail = (int(ptree.bytes_held) - rec_b - tl_b + est_rolling_gdn_bytes) <= budget
                        if should_cap_tail:
                            gdn_snap_t = _capture_rolling_gdn_snapshot()
                    else:
                        gdn_snap_t = _capture_rolling_gdn_snapshot()

                ram_failed = False
                with lock_ctx:
                    ram_nodes = getattr(ptree, "_nodes", None)
                    existing_in_step: set[str] = set()
                    if isinstance(ram_nodes, dict):
                        wk = parent_key if parent_key is not None else ROOT_KEY
                        for _d_i, c_toks, _kv_p in step_kv_payloads:
                            wk = chain_key(wk, c_toks)
                            if wk in ram_nodes:
                                existing_in_step.add(wk)

                    for d_i, c_toks, kv_p in step_kv_payloads:
                        new_key = ptree.insert(
                            parent=parent_key,
                            tokens=c_toks,
                            depth=d_i,
                            chunk=kv_p,
                            session_id=session_id,
                        )
                        if new_key is None:
                            if uncommitted_keys:
                                ptree.rollback_keys(uncommitted_keys)
                                uncommitted_keys.clear()
                            ram_failed = True
                            break
                        if new_key not in existing_in_step:
                            uncommitted_keys.append(new_key)
                        parent_key = new_key

                    if not ram_failed and parent_key is not None:
                        already_has_snap = bool(callable(has_snap_fn) and has_snap_fn(parent_key))
                        if stop_d in tail_snap_depths:
                            if already_has_snap:
                                inserted_chunks += len(uncommitted_keys)
                                uncommitted_keys.clear()
                                last_attached_key = parent_key
                            elif gdn_snap_t is not None:
                                att_kw: dict[str, Any] = {"is_tail_checkpoint": True}
                                if session_id is not None:
                                    att_kw["session_id"] = session_id
                                attached = ptree.attach_snapshot(
                                    parent_key,
                                    gdn_snap_t,
                                    **att_kw,
                                )
                                if attached:
                                    inserted_chunks += len(uncommitted_keys)
                                    uncommitted_keys.clear()
                                    last_attached_key = parent_key
                        elif stop_d in disk_snap_depths:
                            if already_has_snap:
                                promote_fn = getattr(ptree, "promote_tail_snapshot", None)
                                promoted = bool(promote_fn(parent_key)) if callable(promote_fn) else False
                                if (
                                    promoted
                                    and ds is not None
                                    and ds.peek_snapshot(parent_key) is None
                                    and not ds.contains(parent_key)
                                ):
                                    ptree.demote_snapshot_to_disk(
                                        parent_key,
                                        session_tokens=total_tok,
                                        pin_session=bool(pin_session),
                                    )
                                inserted_chunks += len(uncommitted_keys)
                                uncommitted_keys.clear()
                                last_attached_key = parent_key
                            else:
                                if gdn_snap_t is None:
                                    gdn_snap_t = _capture_rolling_gdn_snapshot()
                                if ptree.demote_snapshot_to_disk(
                                    parent_key,
                                    snapshot=gdn_snap_t,
                                    session_tokens=total_tok,
                                    pin_session=bool(pin_session),
                                ):
                                    inserted_chunks += len(uncommitted_keys)
                                    uncommitted_keys.clear()
                                    last_attached_key = parent_key
                        elif stop_d in ram_snap_depths:
                            if already_has_snap:
                                promote_fn = getattr(ptree, "promote_tail_snapshot", None)
                                if callable(promote_fn):
                                    promote_fn(parent_key)
                                inserted_chunks += len(uncommitted_keys)
                                uncommitted_keys.clear()
                                last_attached_key = parent_key
                            else:
                                if gdn_snap_t is None:
                                    gdn_snap_t = _capture_rolling_gdn_snapshot()
                                if session_id is not None:
                                    attached = ptree.attach_snapshot(
                                        parent_key,
                                        gdn_snap_t,
                                        rollback_keys_on_fail=uncommitted_keys,
                                        session_id=session_id,
                                    )
                                else:
                                    attached = ptree.attach_snapshot(
                                        parent_key,
                                        gdn_snap_t,
                                        rollback_keys_on_fail=uncommitted_keys,
                                    )
                                if not attached:
                                    uncommitted_keys.clear()
                                    ram_failed = True
                                else:
                                    inserted_chunks += len(uncommitted_keys)
                                    uncommitted_keys.clear()
                                    last_attached_key = parent_key

                cur_pos = stop_tok
                cur_d = stop_d
                if ram_failed:
                    # If RAM budget could not fit the chain, finish prefilling to `total_tok`
                    # and spill directly to L2 disk when admitted (`cur_start == 0`).
                    if (
                        cur_start == 0
                        and ds is not None
                        and total_tok >= int(getattr(ds, "min_disk_tokens", 0) or 0)
                        and (bool(pin_session) or ds.is_admitted(first_chunk_key=fkey, total_tokens=total_tok))
                    ):
                        if cur_d < n_full_chunks:
                            cache._prefill_single_chunked(
                                sid,
                                ids_list[:total_tok],
                                start_pos=cur_pos,
                                prefill_chunk_size=max(1, int(prefill_chunk_size)),
                            )
                            gdn_snap_t = _capture_rolling_gdn_snapshot()
                            for d_rem in range(cur_d + 1, n_full_chunks + 1):
                                all_kv_chunks_cache.append(
                                    _extract_rolling_kv_chunk((d_rem - 1) * ct, d_rem * ct)
                                )
                            cur_pos = total_tok
                            cur_d = n_full_chunks
                        if len(all_kv_chunks_cache) == n_full_chunks:
                            tip_k = ROOT_KEY
                            tok_chunks: list[list[int]] = []
                            for d_j in range(n_full_chunks):
                                ct_j = ids_list[d_j * ct : (d_j + 1) * ct]
                                tok_chunks.append(ct_j)
                                tip_k = chain_key(tip_k, ct_j)
                            tot_b = payload_nbytes(all_kv_chunks_cache) + payload_nbytes(gdn_snap_t)
                            if tot_b + total_tok * 4 + 16384 <= int(getattr(ds, "disk_byte_budget", 0) or 0):
                                ok_disk = bool(
                                    ds.put(
                                        chain_key=tip_k,
                                        parent_chain_key=ROOT_KEY,
                                        first_chunk_key=fkey,
                                        start_depth=1,
                                        end_depth=n_full_chunks,
                                        chunk_tokens=ct,
                                        tokens=tok_chunks,
                                        chunks=list(all_kv_chunks_cache),
                                        snapshot=gdn_snap_t,
                                        payload_bytes=tot_b,
                                        pin_session=bool(pin_session),
                                    )
                                )
                                if ok_disk and session_id is not None and callable(getattr(ds, "tag_session", None)):
                                    ds.tag_session(tip_k, session_id)
                    break
        except BaseException:
            if uncommitted_keys:
                try:
                    ptree.rollback_keys(uncommitted_keys)
                except Exception:
                    pass
                uncommitted_keys.clear()
            raise

        if uncommitted_keys:
            ptree.rollback_keys(uncommitted_keys)
            uncommitted_keys.clear()
        if (
            cache_control is not None
            and last_attached_key is not None
            and callable(getattr(ptree, "pin_key", None))
        ):
            try:
                ptree.pin_key(
                    last_attached_key,
                    cache_control=cache_control,
                    session_id=session_id,
                )
            except ValueError:
                pass
        return cur_pos, inserted_chunks

    def _resolve_prefill_chunk_size(
        self,
        total_tokens: int,
        *,
        uma_headroom_bytes: int | None = None,
    ) -> int:
        """Select adaptive `B=1` prefill chunk width via canonical `fast_shared.runtime_lessons.resolve_prefill_chunk_size`."""
        explicit_chunk = getattr(self, "_explicit_prefill_chunk_size", None)
        if explicit_chunk is not None:
            return int(explicit_chunk)
        if getattr(self, "deterministic", False):
            return 512
        cfg = getattr(self.model, "cfg", None)
        return resolve_prefill_chunk_size(
            total_tokens=total_tokens,
            is_apple10=bool(getattr(self, "_is_apple10", False)),
            is_low_ram=bool(getattr(self, "_is_low_ram", False)),
            is_moe=bool(getattr(cfg, "is_moe", False)),
            hidden_size=int(getattr(cfg, "hidden_size", 2560) or 2560),
            uma_headroom_bytes=uma_headroom_bytes,
            env_var="FAST_SILICON_QWEN3_PREFILL_CHUNK",
            low_ram_chunk=_DEFAULT_PREFILL_CHUNK_LOW_RAM,
            high_ram_chunk=_DEFAULT_PREFILL_CHUNK_HIGH_RAM,
            tight_uma_bytes=_DEFAULT_PREFILL_CHUNK_TIGHT_UMA_BYTES,
        )

    def _estimate_deferred_kv_bytes(
        self,
        n_quant_layers: int,
        total_tokens: int,
        *,
        batch_size: int = 1,
    ) -> int:
        if n_quant_layers <= 0 or total_tokens <= 0:
            return 0
        cfg = getattr(self.model, "cfg", None)
        h_kv = int(getattr(cfg, "num_key_value_heads", 4) or 4)
        d_head = int(getattr(cfg, "head_dim", 256) or 256)
        return int(n_quant_layers) * max(1, int(batch_size)) * int(total_tokens) * 2 * h_kv * d_head * 2

    def _prefill_tail_chunked(
        self,
        cache: list[DeltaSlotCache | GrowingKVCache],
        run_ids: Sequence[int],
        *,
        chunk_size: int | None = None,
        keep_tail_hidden: int = 129,
        defer_seal: bool | None = None,
        seal_after: bool = True,
        uma_headroom_bytes: int | None = None,
    ) -> mx.array:
        """Prefill `run_ids` with adaptive `1024/2048` chunking and UMA-gated BF16 defer-seal (`fs-3u0l`).

        Preserves exact 256-tok `PrefixTree` alignment strictly inside `_restore_from_tree_and_advance_chunks`
        when `should_write=True`; all cold and warm-tail prefills routed here use `1024`/`2048` chunks
        and defer `q4_quarot`/`q8` quantization to a single layer-by-layer seal pass at prefill end
        whenever `uma_headroom >= 2.5x bf16_kv_bytes` (skipping caches with `kv_sketch_k` enabled so
        sparse sketch decode never reads unsealed quantized buffers).

        Throwaway-cache contract (`seal_after=False`): intended strictly for single-pass scoring callers
        such as `first_token_logits()` that discard `cache` immediately after reading `out_h`; deferred
        BF16 staging buffers are dropped via `discard_deferred_prefill()` once `out_h` is evaluated,
        leaving deferred layers at their pre-call offset rather than committing quantized KV.
        """
        ids = [int(t) for t in run_ids]
        qcaches: list[QuantizedKVCache] = [
            entry._qcache
            for entry in cache
            if isinstance(entry, GrowingKVCache)
            and entry._qcache is not None
            and not getattr(entry, "kv_sketch_k", None)
            and getattr(entry, "_sketch", None) is None
        ]

        det_mode = bool(getattr(self, "deterministic", False))
        eff_headroom = None if det_mode else uma_headroom_bytes
        if not det_mode and eff_headroom is None and (len(ids) > _DEFAULT_PREFILL_CHUNK_LOW_RAM or bool(qcaches)):
            eff_headroom = estimate_uma_headroom_bytes()

        eff_chunk = (
            max(1, int(chunk_size))
            if chunk_size is not None
            else self._resolve_prefill_chunk_size(len(ids), uma_headroom_bytes=eff_headroom)
        )

        prev_offset = max((int(qc.offset) for qc in qcaches), default=0)
        total_tokens = prev_offset + len(ids)
        bf16_kv_bytes = self._estimate_deferred_kv_bytes(len(qcaches), total_tokens, batch_size=1)
        use_defer_seal = False
        if qcaches and defer_seal is not False:
            max_fused = max(int(qc.max_fused_q_len) for qc in qcaches)
            worthwhile = (prev_offset == 0 and len(ids) > max_fused) or (len(ids) > eff_chunk)
            if worthwhile:
                if defer_seal is True:
                    use_defer_seal = True
                elif det_mode:
                    # Static host-RAM-bucket cap (zero live UMA probe): eliminates the 128K
                    # quadratic KV dequant DRAM cliff on 36/48 GB hosts while protecting <=24 GB
                    # hosts and preserving bit-deterministic on-host replay.
                    host_ram_det = int(getattr(self, "_host_ram_bytes", 0) or 0)
                    static_kv_cap = (
                        (8 << 30)
                        if host_ram_det >= (44 << 30)
                        else ((5 << 30) if host_ram_det >= (32 << 30) else 0)
                    )
                    static_det_headroom = int(math.ceil(2.5 * static_kv_cap)) if static_kv_cap > 0 else 0
                    use_defer_seal = should_defer_seal_bf16_kv(
                        bf16_kv_bytes,
                        uma_headroom_bytes=static_det_headroom,
                    )
                else:
                    use_defer_seal = should_defer_seal_bf16_kv(
                        bf16_kv_bytes,
                        uma_headroom_bytes=eff_headroom,
                    )

        started_defer: list[QuantizedKVCache] = []
        non_qcache_kv_states: list[tuple[GrowingKVCache, int, bool, int | None]] = [
            (
                entry,
                int(entry._offset),
                entry.keys is not None,
                int(entry._sketch.offset) if entry._sketch is not None else None,
            )
            for entry in cache
            if isinstance(entry, GrowingKVCache) and entry._qcache is None
        ]
        all_qcache_entries: list[tuple[GrowingKVCache, QuantizedKVCache, int, bool, int | None]] = [
            (
                entry,
                entry._qcache,
                int(entry._qcache.offset),
                entry._qcache._sparse is not None,
                int(entry._sketch.offset) if entry._sketch is not None else None,
            )
            for entry in cache
            if isinstance(entry, GrowingKVCache) and entry._qcache is not None
        ]
        gdn_backups: list[tuple[DeltaSlotCache, Any, Any]] = []

        def _maybe_clear_defer_cache() -> None:
            if (
                bf16_kv_bytes >= _DEFER_SEAL_CLEAR_CACHE_MIN_BYTES
                and callable(getattr(mx, "clear_cache", None))
            ):
                mx.clear_cache()

        def _restore_non_defer_layers() -> None:
            for gdn_entry, conv_bk, rec_bk in gdn_backups:
                gdn_entry.conv_state = conv_bk
                gdn_entry.rec_state = rec_bk
            for kv_entry, prev_kv_off, had_kv_bufs, prev_sketch_off in non_qcache_kv_states:
                kv_entry._offset = prev_kv_off
                if prev_kv_off == 0 and not had_kv_bufs:
                    kv_entry.keys = None
                    kv_entry.values = None
                    kv_entry.k_scales = None
                    kv_entry.v_scales = None
                if kv_entry._sketch is not None:
                    if prev_sketch_off is None:
                        kv_entry._sketch = None
                    elif kv_entry._sketch.offset > prev_sketch_off:
                        kv_entry._sketch.rewind_to(prev_sketch_off)
            started_ids = {id(qc) for qc in started_defer}
            for kv_entry, qc, prev_qc_off, had_sparse, prev_sketch_off in all_qcache_entries:
                if kv_entry._sketch is not None:
                    if prev_sketch_off is None:
                        kv_entry._sketch = None
                    elif kv_entry._sketch.offset > prev_sketch_off:
                        kv_entry._sketch.rewind_to(prev_sketch_off)
                if id(qc) in started_ids:
                    continue
                if int(qc.offset) > prev_qc_off:
                    qc.rewind_to(prev_qc_off)
                    if qc.is_placement_sparse and qc._sparse is not None:
                        try:
                            keep_toks = (
                                int(qc.n_sealed)
                                if getattr(qc, "has_bf16_window", True)
                                else max(0, int(qc.offset) - int(getattr(qc, "shared_prefix_len", 0)))
                            )
                            if not had_sparse and keep_toks == 0:
                                qc._sparse.close()
                                qc._sparse = None
                                qc._set_packed((None,) * 6)
                            else:
                                _unmap_sparse_trailing_pages(qc._sparse.planes, keep_toks)
                                set_packed = getattr(qc, "_set_packed", None)
                                arrays_fn = getattr(qc._sparse, "arrays", None)
                                if callable(set_packed) and callable(arrays_fn):
                                    set_packed(arrays_fn())
                        except Exception:
                            pass
                    elif (
                        prev_qc_off == int(getattr(qc, "shared_prefix_len", 0))
                        and int(qc.sink_len) == 0
                        and int(qc.n_sealed) == 0
                        and int(qc.hot_len) == 0
                    ):
                        qc.k_sink = qc.v_sink = qc.k_hot = qc.v_hot = None
                        set_packed = getattr(qc, "_set_packed", None)
                        if callable(set_packed):
                            set_packed((None,) * 6)

        try:
            if use_defer_seal:
                for qc in qcaches:
                    if not qc.defer_seal_active and qc.begin_deferred_prefill(expected_total_tokens=total_tokens):
                        started_defer.append(qc)

            gdn_eval: list[mx.array] = []
            for entry in cache:
                if not isinstance(entry, DeltaSlotCache):
                    continue
                conv = entry.conv_state
                raw_snap_fn = getattr(entry, "_raw_rec_snapshot", None)
                raw_rec = raw_snap_fn() if callable(raw_snap_fn) else entry.rec_state
                if conv is None and raw_rec is None:
                    gdn_backups.append((entry, None, None))
                else:
                    conv_bk: Any
                    if isinstance(conv, mx.array):
                        conv_bk = mx.contiguous(conv)
                        gdn_eval.append(conv_bk)
                    else:
                        conv_bk = conv
                    rec_bk: Any
                    if isinstance(raw_rec, tuple):
                        rec_parts: list[Any] = []
                        for part in raw_rec:
                            if isinstance(part, mx.array):
                                c_part = mx.contiguous(part)
                                gdn_eval.append(c_part)
                                rec_parts.append(c_part)
                            else:
                                rec_parts.append(part)
                        rec_bk = tuple(rec_parts)
                    elif isinstance(raw_rec, mx.array):
                        rec_bk = mx.contiguous(raw_rec)
                        gdn_eval.append(rec_bk)
                    else:
                        rec_bk = raw_rec
                    gdn_backups.append((entry, conv_bk, rec_bk))
            if gdn_eval:
                mx.eval(*gdn_eval)  # guard: allow-eval

            if len(ids) <= eff_chunk:
                h = self.model.forward_hidden(mx.array([ids], dtype=mx.int32), cache)
                out_h = h[:, -keep_tail_hidden:, :] if int(h.shape[1]) > keep_tail_hidden else h
                if started_defer:
                    mx.eval(out_h)  # guard: allow-eval
            else:
                eff_keep = max(1, int(keep_tail_hidden))
                keep_start = max(0, len(ids) - eff_keep)
                tail_parts: list[mx.array] = []
                for c0 in range(0, len(ids), eff_chunk):
                    c1 = min(len(ids), c0 + eff_chunk)
                    chunk_ids = ids[c0:c1]
                    ch_h = self.model.forward_hidden(mx.array([chunk_ids], dtype=mx.int32), cache)
                    mx.eval(ch_h)  # guard: allow-eval
                    if c1 > keep_start:
                        local_s = max(0, keep_start - c0)
                        tail_parts.append(mx.contiguous(ch_h[:, local_s:, :]))
                    del ch_h
                if not tail_parts:
                    raise RuntimeError("Empty tail_parts after chunked prefill")
                out_h = tail_parts[0] if len(tail_parts) == 1 else mx.concatenate(tail_parts, axis=1)
                if started_defer or len(tail_parts) > 1:
                    mx.eval(out_h)  # guard: allow-eval
        except BaseException:
            try:
                for qc in started_defer:
                    try:
                        qc.discard_deferred_prefill()
                    except Exception:
                        pass
            finally:
                try:
                    _restore_non_defer_layers()
                finally:
                    if started_defer:
                        _maybe_clear_defer_cache()
            raise

        if started_defer:
            if seal_after:
                pre_seal_states: list[
                    tuple[
                        QuantizedKVCache,
                        int,
                        int,
                        int,
                        int,
                        Any,
                        bool,
                        tuple[mx.array, mx.array] | None,
                        tuple[mx.array, mx.array] | None,
                    ]
                ] = []
                try:
                    for qc in started_defer:
                        prev_off = int(qc._defer_base_offset) if qc.defer_seal_active else int(qc.offset)
                        prev_sink = int(qc.sink_len)
                        prev_sealed = int(qc.n_sealed)
                        prev_hot = int(qc.hot_len)
                        hot_bk: tuple[mx.array, mx.array] | None = None
                        if qc.has_bf16_window and prev_hot > 0 and qc.k_hot is not None and qc.v_hot is not None:
                            hot_bk = (
                                mx.contiguous(qc.k_hot[:, :, :prev_hot, :]),
                                mx.contiguous(qc.v_hot[:, :, :prev_hot, :]),
                            )
                        sink_bk: tuple[mx.array, mx.array] | None = None
                        if (
                            qc.has_bf16_window
                            and 0 < prev_sink < qc._effective_local_n_sinks()
                            and qc.k_sink is not None
                            and qc.v_sink is not None
                        ):
                            sink_bk = (
                                mx.contiguous(qc.k_sink[:, :, :prev_sink, :]),
                                mx.contiguous(qc.v_sink[:, :, :prev_sink, :]),
                            )
                        pre_seal_states.append(
                            (
                                qc,
                                prev_off,
                                prev_sink,
                                prev_sealed,
                                prev_hot,
                                qc._last_seal_backup,
                                qc._sparse is not None,
                                hot_bk,
                                sink_bk,
                            )
                        )
                    for qc in started_defer:
                        qc.seal_deferred_prefill(eval_on_seal=True)
                except BaseException:
                    try:
                        try:
                            for qc in started_defer:
                                try:
                                    qc.discard_deferred_prefill()
                                except Exception:
                                    pass
                        finally:
                            for (
                                qc,
                                prev_off,
                                prev_sink,
                                prev_sealed,
                                prev_hot,
                                prev_backup,
                                had_sparse,
                                hot_bk,
                                sink_bk,
                            ) in pre_seal_states:
                                if qc.is_placement_sparse and qc._sparse is not None:
                                    try:
                                        keep_toks = (
                                            prev_sealed
                                            if getattr(qc, "has_bf16_window", True)
                                            else max(0, prev_off - int(getattr(qc, "shared_prefix_len", 0)))
                                        )
                                        if not had_sparse and keep_toks == 0:
                                            qc._sparse.close()
                                            qc._sparse = None
                                            qc._set_packed((None,) * 6)
                                        else:
                                            _unmap_sparse_trailing_pages(qc._sparse.planes, keep_toks)
                                            set_packed = getattr(qc, "_set_packed", None)
                                            arrays_fn = getattr(qc._sparse, "arrays", None)
                                            if callable(set_packed) and callable(arrays_fn):
                                                set_packed(arrays_fn())
                                    except Exception:
                                        pass
                                qc.sink_len = prev_sink
                                qc.n_sealed = prev_sealed
                                qc.hot_len = prev_hot
                                qc.offset = prev_off
                                qc._last_seal_backup = prev_backup
                                if prev_sink == 0 and prev_sealed == 0 and prev_hot == 0:
                                    qc.k_sink = qc.v_sink = qc.k_hot = qc.v_hot = None
                                    if (
                                        prev_off == int(getattr(qc, "shared_prefix_len", 0))
                                        and not getattr(qc, "is_placement_sparse", False)
                                    ):
                                        set_packed = getattr(qc, "_set_packed", None)
                                        if callable(set_packed):
                                            set_packed((None,) * 6)
                                else:
                                    if prev_hot == 0:
                                        qc.k_hot = qc.v_hot = None
                                    elif hot_bk is not None:
                                        if (
                                            qc.k_hot is not None
                                            and qc.v_hot is not None
                                            and int(qc.k_hot.shape[2]) >= prev_hot
                                        ):
                                            qc.k_hot[:, :, :prev_hot, :] = hot_bk[0]
                                            qc.v_hot[:, :, :prev_hot, :] = hot_bk[1]
                                        else:
                                            qc.k_hot, qc.v_hot = hot_bk
                                    if prev_sink == 0:
                                        qc.k_sink = qc.v_sink = None
                                    elif sink_bk is not None:
                                        if (
                                            qc.k_sink is not None
                                            and qc.v_sink is not None
                                            and int(qc.k_sink.shape[2]) >= prev_sink
                                        ):
                                            qc.k_sink[:, :, :prev_sink, :] = sink_bk[0]
                                            qc.v_sink[:, :, :prev_sink, :] = sink_bk[1]
                                        else:
                                            qc.k_sink, qc.v_sink = sink_bk
                    finally:
                        try:
                            _restore_non_defer_layers()
                        finally:
                            _maybe_clear_defer_cache()
                    raise
            else:
                for qc in started_defer:
                    qc.discard_deferred_prefill()
            _maybe_clear_defer_cache()

        return out_h

    def _lookup_or_build_prefix(
        self,
        prefix_ids: Sequence[int],
        *,
        sightings: int = 1,
        request_stats: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> HybridPrefixSnapshot:
        key = tuple(int(t) for t in prefix_ids)
        if key in self._prefix_cache:
            self._prefix_cache.move_to_end(key)
            if request_stats is not None:
                pre_pfx = getattr(self, "_batch_pre_pfx_cache_keys", None)
                if pre_pfx is None or key in pre_pfx:
                    request_stats["cache_read_input_tokens"] = len(key)
                else:
                    reused_map = getattr(self, "_batch_pfx_cache_reused", None)
                    request_stats["cache_read_input_tokens"] = int(
                        reused_map.get(key, 0) if isinstance(reused_map, dict) else 0
                    )
            return self._prefix_cache[key]
        kv_alloc = max(256, len(key) + 64)
        use_kvi8 = self._resolve_kv_i8(1, kv_alloc)
        local_stats: dict[str, Any] = {} if request_stats is None else request_stats
        sp_pool, sp_cap, owned_sp_pool = self._acquire_growing_sparse_pool(
            kv_mode=use_kvi8,
            batch_size=1,
            capacity=kv_alloc,
        )
        c1: list[DeltaSlotCache | GrowingKVCache] | None = None
        try:
            c1, start_pos = self._restore_from_tree_and_advance_chunks(
                key,
                kv_alloc=kv_alloc,
                use_kvi8=use_kvi8,
                limit=len(key),
                sightings=sightings,
                request_stats=local_stats,
                sparse_pool=sp_pool,
                sparse_capacity=sp_cap,
                session_id=session_id,
            )
            tail = list(key[start_pos:])
            if tail:
                h = self._prefill_tail_chunked(c1, tail, keep_tail_hidden=1)
                mx.eval(h)
            # Never INT8-compress the single O(1) shared-prefix GDN snapshot (`fs-qwk2`):
            # compressing it injects INT8 drift into all B files for negligible RAM savings.
            snap = snapshot_hybrid_cache(key, c1, compress_gdn_int8=False)
        finally:
            if sp_pool is not None or owned_sp_pool is not None:
                self._release_growing_sparse_cache(c1, owned_sp_pool)
        if self.max_prefix_cache_entries > 0:
            self._prefix_cache[key] = snap
            reused_map = getattr(self, "_batch_pfx_cache_reused", None)
            if isinstance(reused_map, dict):
                reused_map[key] = int(local_stats.get("cache_read_input_tokens", 0) or 0)
            while len(self._prefix_cache) > self.max_prefix_cache_entries:
                self._prefix_cache.popitem(last=False)
        return snap

    def _build_deer_controller(self, config: DEERConfig) -> DEERController:
        inducer_ids = self.tokenizer.encode(config.inducer_text, add_special_tokens=False)
        calm_blocked = resolve_calm_blocked_token_ids(
            self.tokenizer.encode,
            think_open_id=self.tokenizer.think_open_id,
            stems=config.calm_block_stems,
        )
        return DEERController(
            config=config,
            inducer_ids=inducer_ids,
            calm_blocked_ids=calm_blocked,
            stop_token_ids=self.tokenizer.stop_token_ids,
            think_close_id=self.tokenizer.think_close_id,
            active=True,
        )

    def _deer_best_token_and_prob(self, h_3d: mx.array) -> tuple[int, float]:
        tok_real_vocab = getattr(self, "_tok_real_vocab", None)
        if tok_real_vocab is None:
            bt = getattr(getattr(self, "tokenizer", None), "backend_tokenizer", None)
            tok_real_vocab = (
                int(bt.get_vocab_size(with_added_tokens=True))
                if bt is not None and callable(getattr(bt, "get_vocab_size", None))
                else int(len(self._new_to_old))
            )
        emb = getattr(self.model, "embed_tokens", None)
        has_cold = getattr(self.model, "_cold_lm_head", None) is not None
        is_permuted_tied = (
            isinstance(emb, PermutedTiedEmbedding)
            and getattr(self.model, "lm_head", None) is None
            and not has_cold
        )
        # Keep in-RAM full-vocab scoring on tied embeddings; avoid disk-streaming `_cold_lm_head`
        # when a pruned active vocab remap is already resident.
        use_full = bool(
            is_permuted_tied
            or self.model.vocab_remap is None
            or (getattr(self.model, "has_full_vocab_fallback", False) and not has_cold)
        )
        z_2d = self.model.project_logits(h_3d[:, -1, :], full_vocab=use_full)
        if z_2d.ndim == 1:
            z_2d = z_2d[None, :]
        if is_permuted_tied:
            assert isinstance(emb, PermutedTiedEmbedding)
            real_limit = min(int(tok_real_vocab), int(len(emb.old_to_perm)))
            old_to_perm_mx = getattr(emb, "old_to_perm_mx", None)
            if old_to_perm_mx is None:
                old_to_perm_mx = mx.array(emb.old_to_perm[:real_limit], dtype=mx.int32)
            else:
                old_to_perm_mx = old_to_perm_mx[:real_limit]
            z_2d = mx.take(z_2d, old_to_perm_mx, axis=-1)
        elif use_full:
            if int(z_2d.shape[-1]) > int(tok_real_vocab):
                z_2d = z_2d[:, : int(tok_real_vocab)]
        elif int(z_2d.shape[-1]) > len(self._new_to_old):
            z_2d = z_2d[:, : len(self._new_to_old)]
        idx_mx, stats_mx = _safe_argmax_conf_with_nan_guard(z_2d)
        mx.eval(idx_mx, stats_mx)  # guard: allow-eval
        k_i = int(idx_mx[0].item())  # guard: allow-sync
        stats_row = stats_mx[0].tolist()  # guard: allow-sync
        top1_v = float(stats_row[0])
        lse_v = float(stats_row[2])
        if k_i < 0 or not math.isfinite(top1_v) or not math.isfinite(lse_v):
            return -1, 0.0
        tok_id = k_i if (use_full or is_permuted_tied) else int(self._new_to_old[k_i])
        prob = math.exp(min(0.0, top1_v - lse_v))
        return tok_id, prob

    def _loop_decode_fn(self) -> Callable[[Sequence[int]], str] | None:
        return _make_loop_decode_fn(getattr(self, "tokenizer", None))

    def _select_next_token_with_meta(
        self,
        logits_1d: np.ndarray,
        *,
        full_hidden_1d: mx.array | None,
        matcher: Any | None,
        gram: GrammarHelper | None,
        recent_tokens: Sequence[int],
        temperature: float,
        top_p: float = 1.0,
        rng: np.random.Generator | None = None,
        repeat_penalty: bool,
        collect_telemetry: bool,
        extra_logit_biases: Mapping[int, float] | None = None,
    ) -> tuple[int, dict[str, float] | None, bool]:
        work = logits_1d[: len(self._new_to_old)] if (self.model.vocab_remap is None and len(logits_1d) > len(self._new_to_old)) else logits_1d
        argmax_idx = safe_argmax_1d(work)
        if repeat_penalty:
            min_hits = 5 if matcher is not None else 4
            pen = compute_loop_breaker_penalties(
                recent_tokens,
                window=96,
                min_prior_hits=min_hits,
                base_penalty=8.0,
                stop_token_ids=self.tokenizer.stop_token_ids,
                decode_fn=self._loop_decode_fn(),
            )
            if pen:
                old_to_new = self.model.vocab_remap.old_to_new if self.model.vocab_remap is not None else None
                work, argmax_idx = apply_loop_breaker_penalties_1d(work, pen, old_to_new)
        if extra_logit_biases:
            work = np.array(work, dtype=np.float32, copy=True)
            old_to_new = self.model.vocab_remap.old_to_new if self.model.vocab_remap is not None else None
            v_len = len(work)
            for raw_tid, raw_bias in extra_logit_biases.items():
                tid_i = int(raw_tid)
                if old_to_new is not None:
                    if not (0 <= tid_i < len(old_to_new)):
                        continue
                    idx_i = int(old_to_new[tid_i])
                else:
                    idx_i = tid_i
                if 0 <= idx_i < v_len:
                    work[idx_i] += float(raw_bias)
            argmax_idx = safe_argmax_1d(work)

        was_masked = False
        if matcher is not None and gram is not None:
            def _lazy_full() -> np.ndarray:
                assert full_hidden_1d is not None
                fl = self.model.project_logits(full_hidden_1d[None, None, :], full_vocab=True)
                mx.eval(fl)
                return np.asarray(fl[0, 0].astype(mx.float32))

            def _lazy_full_candidates(valid_ids: np.ndarray) -> np.ndarray | None:
                assert full_hidden_1d is not None
                cfg_v = getattr(getattr(self.model, "cfg", None), "vocab_size", None)
                if cfg_v is not None:
                    max_v = int(cfg_v)
                elif self.model.vocab_remap is not None:
                    max_v = int(self.model.vocab_remap.full_vocab_size)
                else:
                    max_v = int(len(self._new_to_old))
                if len(valid_ids) == 0 or int(np.max(valid_ids)) >= max_v:
                    return None
                uma_np_fn = getattr(self.model, "_score_candidate_logits_uma_np", None)
                if callable(uma_np_fn):
                    uma_res = uma_np_fn(
                        full_hidden_1d,
                        valid_ids,
                        precision="fp32",
                        full_vocab=True,
                    )
                    if uma_res is not None:
                        return uma_res[0]
                fl = self.model.project_candidate_logits_fp32(
                    full_hidden_1d[None, None, :],
                    mx.array(valid_ids, dtype=mx.int32),
                    full_vocab=True,
                )
                mx.eval(fl)
                return np.asarray(fl[0, 0].astype(mx.float32))

            can_fallback = bool(self.model.has_full_vocab_fallback and full_hidden_1d is not None)
            can_cand_fallback = bool(
                can_fallback and callable(getattr(self.model, "project_candidate_logits_fp32", None))
            )
            tok_id, was_masked = gram.pick_valid_token(
                matcher,
                work,
                argmax_idx,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                fallback_to_full_vocab=can_fallback,
                full_logits_1d=_lazy_full if can_fallback else None,
                full_candidate_logits_fn=_lazy_full_candidates if can_cand_fallback else None,
            )
        else:
            tok_id = sample_unconstrained(
                work,
                self._new_to_old,
                argmax_idx,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
            )

        tel: dict[str, float] | None = None
        if collect_telemetry:
            old_to_new = self.model.vocab_remap.old_to_new if self.model.vocab_remap is not None else None
            c_idx = int(old_to_new[tok_id]) if old_to_new is not None else int(tok_id)
            tel = _compute_step_telemetry(
                work,
                c_idx if 0 <= c_idx < len(work) else -1,
                was_masked=bool(was_masked),
            )
        return int(tok_id), tel, bool(was_masked)

    def _select_next_token(
        self,
        logits_1d: np.ndarray,
        *,
        full_hidden_1d: mx.array | None,
        matcher: Any | None,
        gram: GrammarHelper | None,
        recent_tokens: Sequence[int],
        temperature: float,
        top_p: float = 1.0,
        rng: np.random.Generator | None = None,
        repeat_penalty: bool,
        collect_telemetry: bool,
        extra_logit_biases: Mapping[int, float] | None = None,
    ) -> tuple[int, dict[str, float] | None]:
        tok_id, tel, _ = self._select_next_token_with_meta(
            logits_1d,
            full_hidden_1d=full_hidden_1d,
            matcher=matcher,
            gram=gram,
            recent_tokens=recent_tokens,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
            repeat_penalty=repeat_penalty,
            collect_telemetry=collect_telemetry,
            extra_logit_biases=extra_logit_biases,
        )
        return tok_id, tel

    def _project_logits_for_rows(
        self,
        h_2d: mx.array,
        need_rows: list[int],
        row_count: int,
    ) -> mx.array:
        """Project active rows through `lm_head` and slice to `len(_new_to_old)` lazily on GPU."""
        if len(need_rows) == row_count:
            sl_raw = self.model.project_logits(h_2d[:, None, :])[:, 0, :]
        else:
            idx_mx = mx.array(need_rows, dtype=mx.int32)
            sub_h = mx.take(h_2d, idx_mx, axis=0)[:, None, :]
            sl_raw = self.model.project_logits(sub_h)[:, 0, :]

        v_limit = len(self._new_to_old)
        return (
            sl_raw[:, :v_limit]
            if (self.model.vocab_remap is None and int(sl_raw.shape[-1]) > v_limit)
            else sl_raw
        )

    def _project_needed_rows(
        self,
        h_2d: mx.array,
        need_rows: list[int],
        row_count: int,
        *,
        eager_fp32: bool = False,
    ) -> tuple[mx.array | None, dict[int, int], dict[int, np.ndarray]]:
        """Project active rows; evaluate `[M]` GPU argmax only when `eager_fp32=False`."""
        if not need_rows:
            getattr(mx, "async_eval", mx.eval)(h_2d)
            return None, {}, {}
        sl_eff = self._project_logits_for_rows(h_2d, need_rows, row_count)
        if eager_fp32:
            sl_f32 = sl_eff.astype(mx.float32)
            mx.eval(h_2d, sl_f32)  # guard: allow-eval
            arr = np.asarray(sl_f32)
            return None, {}, {r: arr[pos] for pos, r in enumerate(need_rows)}

        am_mx = _safe_argmax_with_nan_guard(sl_eff)
        mx.eval(h_2d, am_mx)  # guard: allow-eval
        am_list = [int(x) for x in am_mx.tolist()]
        return sl_eff, {r: am_list[pos] for pos, r in enumerate(need_rows)}, {}

    def _project_needed_rows_conf(
        self,
        h_2d: mx.array,
        need_rows: list[int],
        row_count: int,
    ) -> tuple[mx.array | None, dict[int, int], dict[int, tuple[float, float, float, float]]]:
        """Project active rows and evaluate compact `[M]` argmax + `[M, 4]` `(top1, top2, lse, nll_top1)` on GPU."""
        if not need_rows:
            getattr(mx, "async_eval", mx.eval)(h_2d)
            return None, {}, {}
        sl_eff = self._project_logits_for_rows(h_2d, need_rows, row_count)
        am_mx, stats_mx = _safe_argmax_conf_with_nan_guard(sl_eff)
        mx.eval(h_2d, am_mx, stats_mx)  # guard: allow-eval
        am_list = [int(x) for x in am_mx.tolist()]
        st_rows = stats_mx.tolist()
        greedy_map = {r: am_list[pos] for pos, r in enumerate(need_rows)}
        stats_map = {
            r: (
                float(st_rows[pos][0]),
                float(st_rows[pos][1]),
                float(st_rows[pos][2]),
                float(st_rows[pos][3]) if len(st_rows[pos]) > 3 else float("nan"),
            )
            for pos, r in enumerate(need_rows)
        }
        return sl_eff, greedy_map, stats_map

    def _project_needed_rows_topk(
        self,
        h_2d: mx.array,
        need_rows: list[int],
        row_count: int,
        *,
        temperature: float,
        top_k: int = 128,
    ) -> tuple[mx.array | None, dict[int, tuple[np.ndarray, np.ndarray, float]] | None]:
        """Project active rows and gather compact `[M, top_k]` + `logsumexp` stats on GPU."""
        if not need_rows:
            getattr(mx, "async_eval", mx.eval)(h_2d)
            return None, {}
        sl_eff = self._project_logits_for_rows(h_2d, need_rows, row_count)
        gathered = gather_topk_stats_mlx(
            sl_eff,
            temperature=float(temperature),
            top_k=int(top_k),
            sync_arrays=(h_2d,),
        )
        if gathered is None:
            return sl_eff, None
        ti_arr, tv_arr, lse_arr = gathered
        topk_map = {
            r: (ti_arr[pos], tv_arr[pos], float(lse_arr[pos]))
            for pos, r in enumerate(need_rows)
        }
        return sl_eff, topk_map

    @staticmethod
    def _try_sample_topk_row(
        top_idx: np.ndarray,
        top_vals: np.ndarray,
        lse: float,
        new_to_old: np.ndarray,
        *,
        temperature: float,
        top_p: float,
        rng: np.random.Generator | None,
        grammar: Any | None = None,
        matcher: Any | None = None,
        vocab_size: int | None = None,
        return_was_masked: bool = False,
    ) -> int | tuple[int, bool] | None:
        """Delegate exact top-K nucleus/categorical sampling (unconstrained or grammar-masked) to `try_sample_topk_row`."""
        return try_sample_topk_row(
            top_idx,
            top_vals,
            lse,
            new_to_old,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
            grammar=grammar,
            matcher=matcher,
            vocab_size=vocab_size,
            return_was_masked=return_was_masked,
        )

    def _select_tokens_from_hidden(
        self,
        h_2d: mx.array,
        need_rows: list[int],
        row_count: int,
        *,
        matchers: Sequence[Any | None],
        grammars: Sequence[GrammarHelper | None],
        recent_tokens_by_row: Sequence[Sequence[int]],
        rngs: Sequence[np.random.Generator | None],
        temperature: float,
        top_p: float,
        repeat_penalty: bool,
        collect_telemetry: bool,
        extra_logit_biases_by_row: Sequence[Mapping[int, float] | None] | None = None,
    ) -> tuple[dict[int, int], dict[int, dict[str, float] | None], int]:
        """Select next tokens via lazy GPU argmax or exact GPU top-K sampling (unconstrained + grammar-masked)."""
        if not need_rows:
            getattr(mx, "async_eval", mx.eval)(h_2d)
            return {}, {}, 0

        constrained_pos_rows = [(pos, r) for pos, r in enumerate(need_rows) if matchers[r] is not None]
        unconstrained_pos_rows = [(pos, r) for pos, r in enumerate(need_rows) if matchers[r] is None]
        allow_constrained_topk = bool(
            float(temperature) > 0.0
            and not collect_telemetry
            and 0.0 < float(top_p) < 1.0
            and len(constrained_pos_rows) > 0
        )
        use_gpu_topk = bool(
            float(temperature) > 0.0
            and not collect_telemetry
            and (len(unconstrained_pos_rows) > 0 or allow_constrained_topk)
        )
        mixed_grammar_topk = bool(
            use_gpu_topk and len(constrained_pos_rows) > 0 and not allow_constrained_topk
        )
        topk_pos_rows = list(enumerate(need_rows)) if allow_constrained_topk else unconstrained_pos_rows
        use_gpu_conf = bool(float(temperature) == 0.0 and collect_telemetry)
        eager_fp32 = bool(float(temperature) > 0.0 and not use_gpu_topk)
        sl_eff: mx.array | None = None
        greedy_map: dict[int, int] = {}
        stats_map: dict[int, tuple[float, float, float, float]] = {}
        logits_map: dict[int, np.ndarray] = {}
        topk_map: dict[int, tuple[np.ndarray, np.ndarray, float]] | None = None
        if mixed_grammar_topk:
            # Slice grammar FP32 host copies strictly to active constrained rows (`fs-1tuc`),
            # keeping unconstrained rows on compact GPU top-K stats in a single coalesced eval.
            sl_eff = self._project_logits_for_rows(h_2d, need_rows, row_count)
            c_pos_mx = mx.array([pos for pos, _ in constrained_pos_rows], dtype=mx.int32)
            u_pos_mx = mx.array([pos for pos, _ in unconstrained_pos_rows], dtype=mx.int32)
            c_f32 = mx.take(sl_eff, c_pos_mx, axis=0).astype(mx.float32)
            u_sl = mx.take(sl_eff, u_pos_mx, axis=0)
            gathered = gather_topk_stats_mlx(
                u_sl,
                temperature=float(temperature),
                top_k=128,
                sync_arrays=(h_2d, c_f32),
            )
            if gathered is not None:
                c_arr = np.asarray(c_f32)
                for idx_c, (_, r) in enumerate(constrained_pos_rows):
                    logits_map[r] = c_arr[idx_c]
                ti_arr, tv_arr, lse_arr = gathered
                topk_map = {
                    r: (ti_arr[idx_u], tv_arr[idx_u], float(lse_arr[idx_u]))
                    for idx_u, (_, r) in enumerate(unconstrained_pos_rows)
                }
            else:
                u_f32 = u_sl.astype(mx.float32)
                mx.eval(h_2d, c_f32, u_f32)  # guard: allow-eval
                c_arr = np.asarray(c_f32)
                u_arr = np.asarray(u_f32)
                for idx_c, (_, r) in enumerate(constrained_pos_rows):
                    logits_map[r] = c_arr[idx_c]
                for idx_u, (_, r) in enumerate(unconstrained_pos_rows):
                    logits_map[r] = u_arr[idx_u]
                use_gpu_topk = False
                eager_fp32 = True
                del sl_eff
                sl_eff = None
        elif use_gpu_topk:
            sl_eff, topk_map = self._project_needed_rows_topk(
                h_2d,
                need_rows,
                row_count,
                temperature=float(temperature),
            )
            if topk_map is None and sl_eff is not None:
                sl_f32 = sl_eff.astype(mx.float32)
                mx.eval(sl_f32)  # guard: allow-eval
                arr = np.asarray(sl_f32)
                logits_map = {r: arr[pos] for pos, r in enumerate(need_rows)}
                use_gpu_topk = False
                eager_fp32 = True
                del sl_eff
                sl_eff = None
        elif use_gpu_conf:
            sl_eff, greedy_map, stats_map = self._project_needed_rows_conf(
                h_2d,
                need_rows,
                row_count,
            )
        else:
            sl_eff, greedy_map, logits_map = self._project_needed_rows(
                h_2d,
                need_rows,
                row_count,
                eager_fp32=eager_fp32,
            )

        picked_tid: dict[int, int] = {}
        picked_tel: dict[int, dict[str, float] | None] = {}
        mask_fallbacks = 0
        loop_decode_fn = self._loop_decode_fn() if repeat_penalty else None

        if use_gpu_topk:
            assert topk_map is not None
            v_dim_q3 = int(sl_eff.shape[-1]) if sl_eff is not None else len(self._new_to_old)
            fb_rows_k: list[tuple[int, int]] = []
            for pos, r in topk_pos_rows:
                m_r = matchers[r]
                g_r = grammars[r]
                has_pen = False
                if extra_logit_biases_by_row is not None and extra_logit_biases_by_row[r]:
                    has_pen = True
                elif repeat_penalty:
                    min_hits = 5 if m_r is not None else 4
                    pen = compute_loop_breaker_penalties(
                        recent_tokens_by_row[r],
                        window=96,
                        min_prior_hits=min_hits,
                        base_penalty=8.0,
                        stop_token_ids=self.tokenizer.stop_token_ids,
                        decode_fn=loop_decode_fn,
                    )
                    has_pen = bool(pen)
                if not has_pen:
                    ti, tv, lse = topk_map[r]
                    sampled_res = self._try_sample_topk_row(
                        ti,
                        tv,
                        lse,
                        self._new_to_old,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rngs[r],
                        grammar=g_r if m_r is not None else None,
                        matcher=m_r,
                        vocab_size=v_dim_q3,
                        return_was_masked=True,
                    )
                    if sampled_res is not None and sampled_res[0] >= 0:
                        sampled_id, was_masked_k = sampled_res
                        if m_r is not None and was_masked_k:
                            mask_fallbacks += 1
                        picked_tid[r] = int(sampled_id)
                        picked_tel[r] = None
                        continue
                fb_rows_k.append((pos, r))

            if fb_rows_k:
                assert sl_eff is not None
                fb_pos_mx = mx.array([pos for pos, _ in fb_rows_k], dtype=mx.int32)
                fb_f32 = mx.take(sl_eff, fb_pos_mx, axis=0).astype(mx.float32)
                mx.eval(fb_f32)  # guard: allow-eval
                fb_arr = np.asarray(fb_f32)
                for k_idx, (_, r) in enumerate(fb_rows_k):
                    logits_map[r] = fb_arr[k_idx]
            del sl_eff
        elif not eager_fp32:
            n_vocab = len(self._new_to_old)
            fb_rows: list[tuple[int, int]] = []
            for pos, r in enumerate(need_rows):
                argmax_idx = greedy_map[r]
                m = matchers[r]
                if 0 <= argmax_idx < n_vocab:
                    cand_tid = int(self._new_to_old[argmax_idx])
                    is_penalized = False
                    row_biases = (
                        extra_logit_biases_by_row[r]
                        if extra_logit_biases_by_row is not None
                        else None
                    )
                    if row_biases:
                        if (
                            cand_tid in row_biases
                            or use_gpu_conf
                            or any(float(v) > 0.0 for v in row_biases.values())
                        ):
                            is_penalized = True
                    if not is_penalized and repeat_penalty:
                        min_hits = 5 if m is not None else 4
                        pen = compute_loop_breaker_penalties(
                            recent_tokens_by_row[r],
                            window=96,
                            min_prior_hits=min_hits,
                            base_penalty=8.0,
                            stop_token_ids=self.tokenizer.stop_token_ids,
                            decode_fn=loop_decode_fn,
                        )
                        is_penalized = bool(pen and cand_tid in pen)
                    if not is_penalized and (m is None or bool(m.validate_tokens([cand_tid]))):
                        picked_tid[r] = cand_tid
                        if use_gpu_conf:
                            t1, t2, lse_v, nll_v = stats_map[r]
                            picked_tel[r] = _gpu_stats_to_step_telemetry(
                                t1,
                                t2,
                                lse_v,
                                nll_v,
                                was_masked=False,
                            )
                        else:
                            picked_tel[r] = None
                        continue
                fb_rows.append((pos, r))

            if fb_rows:
                assert sl_eff is not None
                fb_pos_mx = mx.array([pos for pos, _ in fb_rows], dtype=mx.int32)
                fb_f32 = mx.take(sl_eff, fb_pos_mx, axis=0).astype(mx.float32)
                mx.eval(fb_f32)  # guard: allow-eval
                fb_arr = np.asarray(fb_f32)
                for k_idx, (_, r) in enumerate(fb_rows):
                    logits_map[r] = fb_arr[k_idx]
            del sl_eff

        for r in need_rows:
            if r in picked_tid:
                continue
            tid, tel, was_masked = self._select_next_token_with_meta(
                logits_map[r],
                full_hidden_1d=h_2d[r],
                matcher=matchers[r],
                gram=grammars[r],
                recent_tokens=recent_tokens_by_row[r],
                temperature=temperature,
                top_p=top_p,
                rng=rngs[r],
                repeat_penalty=repeat_penalty,
                collect_telemetry=collect_telemetry,
                extra_logit_biases=(
                    extra_logit_biases_by_row[r]
                    if extra_logit_biases_by_row is not None
                    else None
                ),
            )
            picked_tid[r] = tid
            picked_tel[r] = tel
            if was_masked:
                mask_fallbacks += 1

        return picked_tid, picked_tel, mask_fallbacks

    def _finalize_item(
        self,
        *,
        prompt_tokens: int,
        answer_ids: list[int],
        reasoning_text: str | None,
        hit_max_tokens: bool,
        schema_obj: dict[str, Any] | None,
        telemetry: list[dict[str, float]] | None,
        ignore_eos: bool = False,
        cache_read_input_tokens: int | None = None,
    ) -> GenerationItem:
        eff_ignore_eos = bool(ignore_eos and schema_obj is None)
        clean_ids = (
            list(answer_ids)
            if eff_ignore_eos
            else [t for t in answer_ids if t not in self.tokenizer.stop_token_ids]
        )
        text = self.tokenizer.decode(clean_ids, skip_special_tokens=True)
        parsed: Any | None = None
        valid_json = False
        valid_schema = False
        if schema_obj is not None:
            try:
                parsed = json.loads(text)
                valid_json = True
                validate_json_against_schema(parsed, schema_obj)
                valid_schema = True
            except Exception:
                pass
        else:
            stripped = text.strip()
            if stripped.startswith(("{", "[")):
                try:
                    parsed = json.loads(stripped)
                    valid_json = True
                    valid_schema = True
                except Exception:
                    pass

        # Preserve `finish_reason="length"` whenever `max_tokens` was exhausted, even under active grammars!
        finish_reason = "length" if hit_max_tokens else "stop"
        return GenerationItem(
            text=text,
            parsed=parsed,
            token_ids=clean_ids,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=len(clean_ids) + (len(self.tokenizer.encode(reasoning_text)) if reasoning_text else 0),
            valid_json=valid_json,
            valid_schema=valid_schema,
            finish_reason=finish_reason,
            reasoning=reasoning_text,
            telemetry=telemetry,
            cache_read_input_tokens=cache_read_input_tokens,
        )

    def _prefill_single_with_caches(
        self,
        prompt_ids: list[int],
        *,
        prefix_snap: HybridPrefixSnapshot | None,
        suffix_ids: list[int],
        max_tokens: int,
        extra_tail_ids: Sequence[int] = (),
        prefix_profile: str = "auto",
        request_stats: dict[str, Any] | None = None,
        sparse_pool: SparseKvPagePool | None = _SPARSE_POOL_UNSET,
        sparse_capacity: int | None = None,
        session_id: str | None = None,
    ) -> tuple[list[DeltaSlotCache | GrowingKVCache], mx.array, list[int]]:
        """Prefill `B=1` using `prefix_snap` (`>=32` LCP), `PrefixTree` (`256`-tok chunks), or cold chunked publish."""
        ext = [int(t) for t in extra_tail_ids]
        kv_alloc = max(256, len(prompt_ids) + len(ext) + max_tokens + 64)
        use_kvi8 = self._resolve_kv_i8(1, kv_alloc)
        eff_sp_pool: SparseKvPagePool | None
        eff_sp_cap: int | None = sparse_capacity
        if sparse_pool is _SPARSE_POOL_UNSET:
            # Direct callers do not receive an owned pool handle; only reuse an injected external pool.
            ext_pool = getattr(self, "_external_sparse_pool", None)
            if (
                ext_pool is not None
                and getattr(self, "use_placement_sparse", False) is not False
                and use_kvi8 != "bf16"
            ):
                if ext_pool.closed:
                    raise RuntimeError("Injected sparse_pool is closed")
                eff_sp_pool = ext_pool
                eff_sp_cap = max(1, int(kv_alloc)) if eff_sp_cap is None else max(1, int(eff_sp_cap))
            else:
                eff_sp_pool = None
                eff_sp_cap = None
        else:
            eff_sp_pool = sparse_pool
            if eff_sp_pool is not None and eff_sp_cap is None:
                eff_sp_cap = max(1, int(kv_alloc))
        sp_kw: dict[str, Any] = (
            {"sparse_pool": eff_sp_pool, "sparse_capacity": eff_sp_cap}
            if eff_sp_pool is not None
            else {}
        )
        cache: list[DeltaSlotCache | GrowingKVCache] | None = None
        try:
            if prefix_snap is not None:
                sketch_kw = self._kv_sketch_kwargs(1)
                if sketch_kw:
                    sketch_kw["kv_sketch_profile"] = self.model._kv_sketch_rope_profile()
                cache = restore_hybrid_cache(
                    prefix_snap,
                    batch_size=1,
                    kv_step=kv_alloc,
                    kv_i8=use_kvi8,
                    gdn_state_mode=self._effective_gdn_state_mode(),
                    **sketch_kw,
                    **sp_kw,
                )
                run_ids = list(suffix_ids) + ext
                hidden = self._prefill_tail_chunked(cache, run_ids)
                return cache, hidden, run_ids

            cache, start_pos = self._restore_from_tree_and_advance_chunks(
                prompt_ids,
                kv_alloc=kv_alloc,
                use_kvi8=use_kvi8,
                limit=max(0, len(prompt_ids) - 1),
                prefix_profile=prefix_profile,
                request_stats=request_stats,
                session_id=session_id,
                **sp_kw,
            )
            tail_ids = list(prompt_ids[start_pos:]) + ext
            hidden = self._prefill_tail_chunked(cache, tail_ids)
            return cache, hidden, tail_ids
        except BaseException:
            if eff_sp_pool is not None:
                self._release_growing_sparse_cache(cache, None)
            raise

    def _iter_decode_single(
        self,
        prompt_ids: list[int],
        *,
        prefix_snap: HybridPrefixSnapshot | None,
        suffix_ids: list[int],
        gram: GrammarHelper | None,
        schema_obj: dict[str, Any] | None,
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        seed: int | None = None,
        thinking_budget: int,
        bound_answer_to_total: bool = False,
        speculative: bool | None,
        collect_telemetry: bool,
        inputs_embeds: mx.array | None = None,
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        fallback_counter: list[int] | None = None,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        allow_session_suffix: bool = True,
        prefix_profile: str = "auto",
        spec_stats: dict[str, Any] | None = None,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
        ignore_eos: bool = False,
        repeat_penalty: bool = True,
        abort_on_catastrophic_loop: bool = True,
        enable_thinking: bool = False,
        deer_early_exit: bool = False,
        deer_config: DEERConfig | None = None,
    ) -> Iterator[tuple[list[int], GenerationItem | None]]:
        """Stream verified token batches and final `GenerationItem` for `B == 1` decode (+ Suffix->MTP cascade)."""
        sparse_holder: list[Any] = [None, None]
        try:
            yield from self._iter_decode_single_impl(
                prompt_ids,
                _sparse_holder=sparse_holder,
                prefix_snap=prefix_snap,
                suffix_ids=suffix_ids,
                gram=gram,
                schema_obj=schema_obj,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                thinking_budget=thinking_budget,
                bound_answer_to_total=bound_answer_to_total,
                speculative=speculative,
                collect_telemetry=collect_telemetry,
                inputs_embeds=inputs_embeds,
                rope_trig=rope_trig,
                rope_offset_delta=rope_offset_delta,
                fallback_counter=fallback_counter,
                session_drafter=session_drafter,
                session_id=session_id,
                allow_ff_jump=allow_ff_jump,
                allow_session_suffix=allow_session_suffix,
                prefix_profile=prefix_profile,
                spec_stats=spec_stats,
                suffix_cascade=suffix_cascade,
                suffix_max_draft_k=suffix_max_draft_k,
                suffix_min_match_len=suffix_min_match_len,
                cascade_hysteresis_k0=cascade_hysteresis_k0,
                max_pending_catchup=max_pending_catchup,
                suffix_excluded_ids=suffix_excluded_ids,
                mtp_exact_catchup=mtp_exact_catchup,
                ignore_eos=ignore_eos,
                repeat_penalty=repeat_penalty,
                abort_on_catastrophic_loop=abort_on_catastrophic_loop,
                enable_thinking=enable_thinking,
                deer_early_exit=deer_early_exit,
                deer_config=deer_config,
            )
        finally:
            if sparse_holder[0] is not None or sparse_holder[1] is not None:
                self._release_growing_sparse_cache(sparse_holder[0], sparse_holder[1])

    def _iter_decode_single_impl(
        self,
        prompt_ids: list[int],
        *,
        _sparse_holder: list[Any],
        prefix_snap: HybridPrefixSnapshot | None,
        suffix_ids: list[int],
        gram: GrammarHelper | None,
        schema_obj: dict[str, Any] | None,
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        seed: int | None = None,
        thinking_budget: int,
        bound_answer_to_total: bool = False,
        speculative: bool | None,
        collect_telemetry: bool,
        inputs_embeds: mx.array | None = None,
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        fallback_counter: list[int] | None = None,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        allow_session_suffix: bool = True,
        prefix_profile: str = "auto",
        spec_stats: dict[str, Any] | None = None,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
        ignore_eos: bool = False,
        repeat_penalty: bool = True,
        abort_on_catastrophic_loop: bool = True,
        enable_thinking: bool = False,
        deer_early_exit: bool = False,
        deer_config: DEERConfig | None = None,
    ) -> Iterator[tuple[list[int], GenerationItem | None]]:
        """Stream verified token batches and final `GenerationItem` for `B == 1` decode (+ Suffix->MTP cascade)."""
        if not isinstance(deer_early_exit, bool):
            raise ValueError(f"deer_early_exit must be a bool, got {deer_early_exit!r}")
        if deer_config is not None and not isinstance(deer_config, DEERConfig):
            raise TypeError(f"deer_config must be a DEERConfig or None; got {type(deer_config).__name__}")
        eff_repeat_penalty = bool(repeat_penalty)
        eff_abort_loop = bool(abort_on_catastrophic_loop)
        eff_max_tokens = _require_non_bool_int(max_tokens, "max_tokens")
        if eff_max_tokens < 0:
            raise ValueError(f"max_tokens must be >= 0, got {max_tokens}")
        req_cascade_policy = _normalize_suffix_cascade(suffix_cascade)
        is_moe = bool(
            getattr(self.model.cfg, "is_moe", False)
            or int(getattr(self.model.cfg, "num_experts", 0) or 0) > 1
        )
        hard_suffix_k = MOE_SUFFIX_MAX_DRAFT_K if is_moe else DENSE_SUFFIX_MAX_DRAFT_K
        if suffix_max_draft_k is not None:
            eff_user_max_k: int | None = _require_non_bool_int(suffix_max_draft_k, "suffix_max_draft_k")
            if not (1 <= eff_user_max_k <= hard_suffix_k):
                raise ValueError(
                    f"suffix_max_draft_k must be in [1, {hard_suffix_k}] for is_moe={is_moe}; "
                    f"got {suffix_max_draft_k}"
                )
        else:
            eff_user_max_k = None
        if suffix_min_match_len is not None:
            eff_user_min_match: int | None = _require_non_bool_int(suffix_min_match_len, "suffix_min_match_len")
            if eff_user_min_match < 2:
                raise ValueError(f"suffix_min_match_len must be >= 2; got {suffix_min_match_len}")
        else:
            eff_user_min_match = None
        eff_hysteresis_k0 = _require_non_bool_int(cascade_hysteresis_k0, "cascade_hysteresis_k0")
        if eff_hysteresis_k0 < 1:
            raise ValueError(f"cascade_hysteresis_k0 must be >= 1; got {cascade_hysteresis_k0}")
        eff_max_pending_catchup = _require_non_bool_int(max_pending_catchup, "max_pending_catchup")
        if eff_max_pending_catchup < 1:
            raise ValueError(f"max_pending_catchup must be >= 1; got {max_pending_catchup}")
        eff_excluded_suffix_ids = resolve_qwen3_vision_excluded_ids(self.tokenizer, suffix_excluded_ids)

        det_mode = bool(getattr(self, "deterministic", False))
        eff_mtp_exact_catchup = True if det_mode else bool(mtp_exact_catchup)
        rng = (
            np.random.default_rng(int(seed))
            if seed is not None
            else (np.random.default_rng(0) if det_mode else None)
        )
        telemetry: list[dict[str, float]] | None = [] if collect_telemetry else None
        single_mask_fallbacks = 0
        self.last_spec_stats = None
        self.last_deer_stats = None
        eff_req_stats: dict[str, Any] = spec_stats if spec_stats is not None else {}

        if eff_max_tokens <= 0:
            if gram is None:
                hm_zero = True
            else:
                up_zero = [
                    int(t)
                    for t in (getattr(gram, "upfront_ff", None) or ())
                    if int(t) not in self.tokenizer.stop_token_ids
                ]
                if up_zero:
                    hm_zero = True
                else:
                    try:
                        m_zero = gram.new_matcher(consume_upfront=False)
                    except TypeError:
                        m_zero = gram.new_matcher()
                    hm_zero = not grammar_is_clean_stop(m_zero)
            yield [], self._finalize_item(
                prompt_tokens=len(prompt_ids),
                answer_ids=[],
                reasoning_text=None,
                hit_max_tokens=hm_zero,
                schema_obj=schema_obj,
                telemetry=telemetry,
            )
            return

        matcher = gram.new_matcher() if gram is not None else None

        folded_ff: list[int] = []
        if thinking_budget <= 0 and matcher is not None and gram is not None and gram.upfront_ff:
            hit_stop_up = False
            for t in gram.upfront_ff:
                ti = int(t)
                if ti in self.tokenizer.stop_token_ids:
                    hit_stop_up = True
                    break
                folded_ff.append(ti)
            if len(folded_ff) >= eff_max_tokens:
                cap_ff = folded_ff[:eff_max_tokens]
                term_up = resolve_grammar_termination(
                    matcher,
                    emitted_len=len(folded_ff),
                    max_tokens=eff_max_tokens,
                    hit_eos=hit_stop_up,
                )
                if cap_ff:
                    yield list(cap_ff), None
                yield [], self._finalize_item(
                    prompt_tokens=len(prompt_ids),
                    answer_ids=cap_ff,
                    reasoning_text=None,
                    hit_max_tokens=(term_up != "stop"),
                    schema_obj=schema_obj,
                    telemetry=telemetry,
                )
                return
            if hit_stop_up or matcher.is_stopped():
                term_up = resolve_grammar_termination(
                    matcher,
                    emitted_len=len(folded_ff),
                    max_tokens=eff_max_tokens,
                    hit_eos=hit_stop_up,
                )
                if folded_ff:
                    yield list(folded_ff), None
                yield [], self._finalize_item(
                    prompt_tokens=len(prompt_ids),
                    answer_ids=folded_ff,
                    reasoning_text=None,
                    hit_max_tokens=(term_up != "stop"),
                    schema_obj=schema_obj,
                    telemetry=telemetry,
                )
                return

        if inputs_embeds is not None:
            est_mm_ctx = len(prompt_ids) + len(folded_ff) + eff_max_tokens + max(0, int(thinking_budget)) + 64
            kv_alloc = max(256, min(512, est_mm_ctx))
            use_kvi8 = self._resolve_kv_i8(1, est_mm_ctx)
            sp_pool_mm, sp_cap_mm, owned_sp_mm = self._acquire_growing_sparse_pool(
                kv_mode=use_kvi8,
                batch_size=1,
                capacity=max(256, est_mm_ctx),
            )
            _sparse_holder[1] = owned_sp_mm
            cache = self._make_model_cache(
                kv_step=kv_alloc,
                kv_i8=use_kvi8,
                sparse_pool=sp_pool_mm,
                sparse_capacity=sp_cap_mm,
                **self._kv_sketch_kwargs(1),
            )
            if sp_pool_mm is not None:
                _sparse_holder[0] = cache
            h_mm = self.model.forward_hidden(
                None,
                cache,
                inputs_embeds=inputs_embeds,
                rope_trig=rope_trig,
                rope_offset_delta=rope_offset_delta,
            )
            hidden = h_mm[:, -129:, :] if int(h_mm.shape[1]) > 129 else h_mm
            mx.eval(hidden)
            prefill_in = list(prompt_ids)
            if folded_ff:
                hidden = (
                    self._prefill_tail_chunked(cache, folded_ff)
                    if rope_offset_delta == 0
                    else self.model.forward_hidden(
                        mx.array([folded_ff], dtype=mx.int32),
                        cache,
                        rope_offset_delta=rope_offset_delta,
                    )
                )
                prefill_in.extend(folded_ff)
        else:
            eff_req_stats = spec_stats if spec_stats is not None else {}
            est_single_alloc = max(256, len(prompt_ids) + len(folded_ff) + eff_max_tokens + 64)
            est_single_cap = max(est_single_alloc, est_single_alloc + max(0, int(thinking_budget)))
            use_kvi8_s = self._resolve_kv_i8(1, est_single_alloc)
            sp_pool_s, sp_cap_s, owned_sp_s = self._acquire_growing_sparse_pool(
                kv_mode=use_kvi8_s,
                batch_size=1,
                capacity=est_single_cap,
            )
            _sparse_holder[1] = owned_sp_s
            cache, hidden, prefill_in = self._prefill_single_with_caches(
                prompt_ids,
                prefix_snap=prefix_snap,
                suffix_ids=suffix_ids,
                max_tokens=eff_max_tokens,
                extra_tail_ids=folded_ff,
                prefix_profile=prefix_profile,
                request_stats=eff_req_stats,
                sparse_pool=sp_pool_s,
                sparse_capacity=sp_cap_s,
                session_id=session_id,
            )
            if sp_pool_s is not None:
                _sparse_holder[0] = cache
        eff_ignore_eos = bool(ignore_eos and gram is None and schema_obj is None)
        eff_stop_ids: frozenset[int] = frozenset() if eff_ignore_eos else self.tokenizer.stop_token_ids
        eff_deer_active = should_enable_deer_b1(
            deer_early_exit=bool(deer_early_exit),
            enable_thinking=bool(enable_thinking or thinking_budget > 0),
            batch_size=1,
            temperature=float(temperature),
            has_grammar=bool(gram is not None or matcher is not None),
            ignore_eos=eff_ignore_eos,
            config=deer_config,
        )
        deer_ctrl: DEERController | None = (
            self._build_deer_controller(deer_config if deer_config is not None else DEERConfig())
            if eff_deer_active
            else None
        )
        if deer_ctrl is not None:
            q_pages = [
                int(getattr(entry._qcache, "page_size", 0) or 0)
                for entry in cache
                if isinstance(entry, GrowingKVCache) and getattr(entry, "_qcache", None) is not None
            ]
            pos_pages = [ps for ps in q_pages if ps > 0]
            if pos_pages:
                deer_ctrl.validate_quant_kv_rollback_span(min(pos_pages))

        def _deer_decode(tids: Sequence[int]) -> str:
            return self.tokenizer.decode(tids, skip_special_tokens=False)

        def _deer_eval_inducer(ind_ids: tuple[int, ...]) -> tuple[int, float]:
            with exact_verify_context(True):
                h_ind: mx.array | None = None
                for pos_d in range(0, len(ind_ids), DEFAULT_DEER_EXACT_CHUNK_LIMIT):
                    chunk_d = ind_ids[pos_d : pos_d + DEFAULT_DEER_EXACT_CHUNK_LIMIT]
                    h_ind = self.model.forward_hidden(
                        mx.array([list(chunk_d)], dtype=mx.int32),
                        cache,
                        rope_offset_delta=rope_offset_delta,
                    )
                assert h_ind is not None
            return self._deer_best_token_and_prob(h_ind)

        def _deer_step_token(tok_id: int) -> tuple[int, float]:
            h_st = self.model.forward_hidden(
                mx.array([[int(tok_id)]], dtype=mx.int32),
                cache,
                rope_offset_delta=rope_offset_delta,
            )
            return self._deer_best_token_and_prob(h_st)

        last_h = hidden[:, -1:, :]
        logits: mx.array | None = None
        reasoning_text: str | None = None
        think_tokens_used = 0
        deer_committed_phase1: list[int] | None = None
        deer_phase1_done = False
        deer_clean_stop = False
        # Optional Phase 1: Two-phase budgeted thinking (`thinking_budget >= 384`)
        if thinking_budget > 0:
            logits = self.model.project_logits(last_h)
            mx.eval(last_h, logits)
            think_ids: list[int] = []
            closed_naturally = False
            cur_logits = np.asarray(logits[0, 0].astype(mx.float32))
            cur_h = last_h[0, 0]
            for _ in range(thinking_budget):
                tid, _ = self._select_next_token(
                    cur_logits,
                    full_hidden_1d=cur_h,
                    matcher=None,
                    gram=None,
                    recent_tokens=think_ids,
                    temperature=temperature,
                    top_p=top_p,
                    rng=rng,
                    repeat_penalty=eff_repeat_penalty,
                    collect_telemetry=False,
                )
                if tid in self.tokenizer.stop_token_ids:
                    closed_naturally = True
                    break
                think_ids.append(tid)
                if self.tokenizer.think_close_id is not None and tid == self.tokenizer.think_close_id:
                    closed_naturally = True
                    if deer_ctrl is not None:
                        deer_ctrl.on_token_emitted(tid)
                    break
                # Check string-level `</think>` for multi-token BPE splits
                if len(think_ids) >= 2 and "</think>" in self.tokenizer.decode(think_ids[-4:], skip_special_tokens=False):
                    closed_naturally = True
                    if deer_ctrl is not None:
                        deer_ctrl.active = False
                    break
                if deer_ctrl is not None and deer_ctrl.should_probe(
                    think_ids, cap=thinking_budget, decode_fn=_deer_decode
                ):
                    accepted_p1, committed_p1, _ = deer_ctrl.run_probe(
                        generated_len=len(think_ids),
                        snapshot_fn=lambda: _snapshot_target_cache(cache),
                        restore_fn=lambda snap: _restore_target_cache(cache, snap),
                        eval_inducer_fn=_deer_eval_inducer,
                        step_token_fn=_deer_step_token,
                        decode_fn=_deer_decode,
                    )
                    if accepted_p1:
                        think_ids.pop()
                        deer_committed_phase1 = committed_p1
                        closed_naturally = True
                        break
                step_in = mx.array([[tid]], dtype=mx.int32)
                sh = self.model.forward_hidden(step_in, cache, rope_offset_delta=rope_offset_delta)
                sl = self.model.project_logits(sh)
                mx.eval(sh, sl)  # guard: allow-eval
                cur_h = sh[0, 0]
                cur_logits = np.asarray(sl[0, 0].astype(mx.float32))

            think_tokens_used = len(think_ids)
            raw_think = self.tokenizer.decode(think_ids, skip_special_tokens=False)
            reasoning_text = raw_think.split("</think>")[0].strip()
            if deer_committed_phase1 is None:
                if deer_ctrl is not None:
                    deer_ctrl.active = False
                close_suffix = (
                    self.tokenizer.encode("\n\n", add_special_tokens=False)
                    if closed_naturally
                    else self.tokenizer.encode_think_close_suffix(trailing_newline_before_close=True)
                )
                suf_arr = mx.array([close_suffix], dtype=mx.int32)
                sh = self.model.forward_hidden(suf_arr, cache, rope_offset_delta=rope_offset_delta)
                last_h = sh[:, -1:, :]
                logits = self.model.project_logits(last_h)
                mx.eval(last_h, logits)

        answer_max_tokens = (
            max(1, eff_max_tokens - think_tokens_used)
            if (thinking_budget > 0 and bound_answer_to_total)
            else eff_max_tokens
        )
        answer_ids: list[int] = list(folded_ff)
        hit_max_tokens = False
        if deer_committed_phase1 is not None:
            p1_prefix = strip_inducer_think_prefix(
                deer_committed_phase1,
                think_close_id=self.tokenizer.think_close_id,
                decode_fn=_deer_decode,
            )
            answer_ids = list(p1_prefix[:answer_max_tokens])
            if (
                len(answer_ids) >= answer_max_tokens
                or deer_committed_phase1[-1] in eff_stop_ids
                or not (deer_ctrl is not None and deer_ctrl.calm_active)
            ):
                deer_phase1_done = True
                p1_truncated = len(p1_prefix) > answer_max_tokens
                if (
                    p1_truncated
                    or (
                        len(answer_ids) >= answer_max_tokens
                        and deer_committed_phase1[-1] not in eff_stop_ids
                        and (deer_ctrl is not None and deer_ctrl.calm_active)
                    )
                ):
                    hit_max_tokens = True
                else:
                    deer_clean_stop = True
            else:
                sh = self.model.forward_hidden(
                    mx.array([[deer_committed_phase1[-1]]], dtype=mx.int32),
                    cache,
                    rope_offset_delta=rope_offset_delta,
                )
                last_h = sh[:, -1:, :]
                logits = None

        # When two-phase thinking ran first, advance over upfront deterministic grammar prefix after `</think>\n\n`
        if thinking_budget > 0 and matcher is not None and gram is not None and gram.upfront_ff:
            ff0: list[int] = []
            hit_stop_t = False
            for t in gram.upfront_ff:
                ti = int(t)
                if ti in self.tokenizer.stop_token_ids:
                    hit_stop_t = True
                    break
                ff0.append(ti)
            ff0_cap = ff0[:answer_max_tokens]
            answer_ids.extend(ff0_cap)
            if len(answer_ids) >= answer_max_tokens:
                hit_max_tokens = (
                    resolve_grammar_termination(
                        matcher,
                        emitted_len=len(ff0),
                        max_tokens=answer_max_tokens,
                        hit_eos=hit_stop_t,
                    )
                    != "stop"
                )
            elif hit_stop_t or matcher.is_stopped():
                term_t = resolve_grammar_termination(
                    matcher,
                    emitted_len=len(answer_ids),
                    max_tokens=answer_max_tokens,
                    hit_eos=hit_stop_t,
                )
                if answer_ids:
                    yield list(answer_ids), None
                yield [], self._finalize_item(
                    prompt_tokens=len(prompt_ids),
                    answer_ids=answer_ids,
                    reasoning_text=reasoning_text,
                    hit_max_tokens=(term_t != "stop"),
                    schema_obj=schema_obj,
                    telemetry=telemetry,
                    cache_read_input_tokens=int(eff_req_stats.get("cache_read_input_tokens", 0) or 0),
                )
                return
            elif ff0_cap:
                ff_arr = mx.array([ff0_cap], dtype=mx.int32)
                sh = self.model.forward_hidden(ff_arr, cache, rope_offset_delta=rope_offset_delta)
                last_h = sh[:, -1:, :]
                logits = self.model.project_logits(last_h)
                mx.eval(last_h, logits)

        if answer_ids:
            yield list(answer_ids), None

        matcher_rollback_ok = bool(
            matcher is None or supports_zero_clone_rollback(matcher) or supports_deep_copy(matcher)
        )
        use_native_mtp = (
            deer_ctrl is None
            and self.mtp_drafter is not None
            and should_use_speculative_qwen(
                1,
                temperature,
                speculative=speculative,
                has_drafter_or_lookup=True,
                has_native_mtp=True,
                hidden_size=self.model.cfg.hidden_size,
                is_moe=is_moe,
            )
            and (matcher is None or (speculative is True and matcher_rollback_ok))
            and not collect_telemetry
        )

        suffix_drafter: SessionSuffixTree | None = None
        keep_session = False
        use_suffix_cascade_init = False
        if use_native_mtp:
            # Remove mutual exclusion (`fs-e6uu` Part A): cascade `SessionSuffixTree` -> lazy-catchup MTP!
            if (
                not det_mode
                and bool(allow_session_suffix)
                and matcher_rollback_ok
                and should_use_session_suffix_b1_qwen(
                    self.model,
                    batch_size=1,
                    temperature=temperature,
                    speculative=speculative,
                    has_native_mtp=True,
                    collect_telemetry=collect_telemetry,
                    has_session_context=(session_drafter is not None or session_id is not None),
                    allow_cascade=True,
                )
            ):
                suffix_drafter, keep_session = self._resolve_cascade_drafter(
                    suffix_cascade=suffix_cascade,
                    session_drafter=session_drafter,
                    session_id=session_id,
                )
                use_suffix_cascade_init = suffix_drafter is not None
        else:
            eng_cascade_off = det_mode or req_cascade_policy is False or (
                req_cascade_policy is None and getattr(self, "_suffix_cascade_policy", None) is False
            )
            use_session_suffix = (
                deer_ctrl is None
                and (not eng_cascade_off)
                and bool(allow_session_suffix)
                and matcher_rollback_ok
                and should_use_session_suffix_b1_qwen(
                    self.model,
                    batch_size=1,
                    temperature=temperature,
                    speculative=speculative,
                    has_native_mtp=False,
                    collect_telemetry=collect_telemetry,
                    has_session_context=(session_drafter is not None or session_id is not None),
                    allow_cascade=False,
                )
            )
            if use_session_suffix:
                suffix_drafter, keep_session = self._resolve_session_suffix_drafter(
                    session_drafter=session_drafter,
                    session_id=session_id,
                )

        use_spec = bool(use_native_mtp or suffix_drafter is not None)
        had_spec_mode = use_spec
        eff_suffix_max_k = eff_user_max_k if eff_user_max_k is not None else hard_suffix_k
        eff_suffix_min_match_len = (
            eff_user_min_match
            if eff_user_min_match is not None
            else (CASCADE_SUFFIX_MIN_MATCH_LEN if use_native_mtp else 2)
        )

        old_to_new = self.model.vocab_remap.old_to_new if self.model.vocab_remap is not None else None
        mtp_cache = self.mtp_drafter.make_cache() if (use_native_mtp and self.mtp_drafter is not None) else None
        mtp_breaker = (
            self.mtp_drafter.make_circuit_breaker(
                has_grammar=(matcher is not None),
                single_submission=True,
                apple10_nax=getattr(self, "_is_apple10", None),
            )
            if (
                not det_mode
                and use_native_mtp
                and speculative is None
                and self.mtp_drafter is not None
                and hasattr(self.mtp_drafter, "make_circuit_breaker")
            )
            else None
        )
        router = CascadeRouterState(
            hysteresis_k0=eff_hysteresis_k0,
            mtp_breaker=mtp_breaker,
        )
        # Keep MoE (`is_moe=True`) on the legacy `w <= 3` suffix path without `OnlineSurvivalTable`
        # until a live Qwen3 MoE checkpoint clears GPU `C_tgt(w)`/`c_mtp_step` calibration & parity.
        survival_table = (
            None
            if (is_moe or det_mode)
            else resolve_session_survival_table_qwen3(
                suffix_drafter,
                preserve_session=keep_session,
            )
        )
        suffix_cost_curve = MOE_C_TGT if is_moe else DENSE_QWEN3_C_TGT
        mtp_step_cost = resolve_qwen3_mtp_step_cost(
            self.model,
            is_moe=is_moe,
            has_grammar=(matcher is not None),
        )
        suffix_yielded_to_mtp = 0
        history_ids = list(prompt_ids) + list(answer_ids)
        _decode_tokens = self._loop_decode_fn() if (eff_repeat_penalty or eff_abort_loop) else None
        suffix_stop_ids: frozenset[int] = eff_stop_ids | eff_excluded_suffix_ids
        suffix_ctx: list[int] = []
        ewma_suffix_p: float = 0.85

        def _commit_suffix_tokens(new_toks: Sequence[int]) -> None:
            if suffix_drafter is None or not new_toks:
                return
            san = sanitize_suffix_tokens(new_toks, eff_excluded_suffix_ids)
            if san:
                suffix_ctx.extend(san)
                suffix_drafter.commit_tokens(san)

        spec_backend: str | None = (
            "suffix_mtp_cascade"
            if (use_native_mtp and suffix_drafter is not None)
            else ("mtp" if use_native_mtp else ("session_suffix_linear" if suffix_drafter is not None else None))
        )
        extra_k0_steps = 0
        spec_verify_calls = 0
        total_draft_proposed = 0
        total_draft_accepted = 0
        ff_jump_steps = 0
        ff_jump_tokens = 0
        max_lq_observed = 1
        max_suffix_lq_observed = 0
        n_vocab_eff = len(self._new_to_old)
        use_exact_b1 = not is_moe
        mtp_catchup: Qwen3MtpCatchupController | None = None
        breaker_handoff = False
        stopped_final = False

        try:
            # Sample first non-FF token from prefill logits (lazy GPU argmax when thinking_budget <= 0)
            step0_emitted: list[int] = []
            if (
                not deer_phase1_done
                and len(answer_ids) < answer_max_tokens
                and (matcher is None or not matcher.is_stopped())
            ):
                calm_active_s0 = bool(deer_ctrl is not None and deer_ctrl.calm_active)
                calm_biases_s0 = deer_ctrl.calm_logit_biases if calm_active_s0 and deer_ctrl is not None else None
                if logits is not None:
                    cur_h_1d = last_h[0, 0]
                    cur_logits_1d = np.asarray(logits[0, 0].astype(mx.float32))
                    first_tok, first_tel, first_masked = self._select_next_token_with_meta(
                        cur_logits_1d,
                        full_hidden_1d=cur_h_1d,
                        matcher=matcher,
                        gram=gram,
                        recent_tokens=answer_ids,
                        temperature=temperature,
                        top_p=top_p,
                        rng=rng,
                        repeat_penalty=eff_repeat_penalty,
                        collect_telemetry=collect_telemetry,
                        extra_logit_biases=calm_biases_s0,
                    )
                    if first_masked:
                        single_mask_fallbacks += 1
                else:
                    h_2d_0 = last_h[:, 0, :]
                    tids0, tels0, fb0 = self._select_tokens_from_hidden(
                        h_2d_0,
                        [0],
                        1,
                        matchers=[matcher],
                        grammars=[gram],
                        recent_tokens_by_row=[answer_ids],
                        rngs=[rng],
                        temperature=temperature,
                        top_p=top_p,
                        repeat_penalty=eff_repeat_penalty,
                        collect_telemetry=collect_telemetry,
                        extra_logit_biases_by_row=([calm_biases_s0] if calm_biases_s0 else None),
                    )
                    single_mask_fallbacks += fb0
                    cur_h_1d = h_2d_0[0]
                    first_tok, first_tel = tids0[0], tels0[0]
                calm_done_s0 = deer_ctrl.consume_calm_step() if (calm_active_s0 and deer_ctrl is not None) else False
                if first_tel is not None and telemetry is not None:
                    telemetry.append(first_tel)
                if first_tok >= 0 and first_tok not in eff_stop_ids:
                    answer_ids.append(first_tok)
                    history_ids.append(first_tok)
                    step0_emitted.append(first_tok)
                    if deer_ctrl is not None:
                        deer_ctrl.on_token_emitted(first_tok)
                    if calm_done_s0:
                        deer_clean_stop = True
                        pending_tokens = []
                        stopped_final = True
                    elif matcher is not None:
                        vsz_s0 = int(getattr(getattr(gram, "ltok", None), "vocab_size", 0) or 0) or None
                        if not consume_tokens_non_poisoning(
                            matcher, [first_tok], allow_guard_fail_open=True, vocab_size=vsz_s0
                        ):
                            hit_max_tokens = True
                            pending_tokens = []
                            stopped_final = True
                        elif not matcher.is_stopped():
                            ff_more = [
                                int(t)
                                for t in matcher.compute_ff_tokens()
                                if int(t) not in self.tokenizer.stop_token_ids
                            ]
                            if ff_more:
                                rem = answer_max_tokens - len(answer_ids)
                                used_ff = ff_more[:rem]
                                ff_s0_ok = True
                                if used_ff and consume_tokens_non_poisoning(
                                    matcher, used_ff, allow_guard_fail_open=True, vocab_size=vsz_s0
                                ):
                                    answer_ids.extend(used_ff)
                                    history_ids.extend(used_ff)
                                    step0_emitted.extend(used_ff)
                                elif used_ff:
                                    ff_s0_ok = False
                                    used_ff = []
                                if matcher.is_stopped() or len(answer_ids) >= answer_max_tokens:
                                    hit_max_tokens = (
                                        resolve_grammar_termination(
                                            matcher,
                                            emitted_len=len(answer_ids),
                                            max_tokens=answer_max_tokens,
                                            hit_eos=False,
                                            consume_ok=ff_s0_ok,
                                        )
                                        != "stop"
                                    )
                                    pending_tokens = []
                                    stopped_final = True
                                else:
                                    pending_tokens = [first_tok] + used_ff
                            elif len(answer_ids) >= answer_max_tokens:
                                pending_tokens = []
                                stopped_final = True
                            else:
                                pending_tokens = [first_tok]
                        else:
                            hit_max_tokens = (
                                resolve_grammar_termination(
                                    matcher,
                                    emitted_len=len(answer_ids),
                                    max_tokens=answer_max_tokens,
                                    hit_eos=False,
                                )
                                != "stop"
                            )
                            pending_tokens = []
                            stopped_final = True
                    elif len(answer_ids) >= answer_max_tokens:
                        pending_tokens = []
                        stopped_final = True
                    else:
                        pending_tokens = [first_tok]
                else:
                    pending_tokens = []
                    stopped_final = True
            else:
                if logits is None:
                    mx.eval(last_h)
                cur_h_1d = last_h[0, 0]
                pending_tokens = []
                stopped_final = True

            if suffix_drafter is not None:
                if not keep_session:
                    suffix_drafter.reset_session()
                suffix_ctx = sanitize_suffix_tokens(history_ids, eff_excluded_suffix_ids)
                suffix_drafter.begin_request(suffix_ctx)

            if step0_emitted:
                yield step0_emitted, None

            mtp_fh = getattr(self.mtp_drafter, "forward_hidden", None) if self.mtp_drafter is not None else None
            mtp_accepts_rope = bool(mtp_fh is not None and _fn_accepts_kwarg(mtp_fh, "rope_offset_delta"))
            mtp_accepts_exact = bool(mtp_fh is not None and _fn_accepts_kwarg(mtp_fh, "exact_verify"))
            if (
                not stopped_final
                and mtp_cache is not None
                and self.mtp_drafter is not None
                and thinking_budget <= 0
                and len(prefill_in) >= 2
                and int(hidden.shape[1]) >= 2
            ):
                # Seed 1-layer MTP cache over prompt tail (capped to 128 tokens and bounded by chunked hidden buffer)
                tail_n = min(len(prefill_in) - 1, int(hidden.shape[1]) - 1, 128)
                seed_next = mx.array([prefill_in[-tail_n:]], dtype=mx.int32)
                seed_prev_h = hidden[:, -(tail_n + 1) : -1, :]
                seed_kw: dict[str, Any] = {}
                if mtp_accepts_rope and rope_offset_delta != 0:
                    seed_kw["rope_offset_delta"] = rope_offset_delta
                if mtp_accepts_exact and eff_mtp_exact_catchup:
                    seed_kw["exact_verify"] = True
                if seed_kw:
                    _ = self.mtp_drafter.forward_hidden(seed_next, seed_prev_h, self.model, mtp_cache, **seed_kw)
                else:
                    _ = self.mtp_drafter.forward_hidden(seed_next, seed_prev_h, self.model, mtp_cache)

            if use_native_mtp and mtp_cache is not None and self.mtp_drafter is not None:
                mtp_catchup = Qwen3MtpCatchupController(
                    self.mtp_drafter,
                    self.model,
                    mtp_cache,
                    max_pending=eff_max_pending_catchup,
                    rope_offset_delta=rope_offset_delta,
                    exact_verify=bool(eff_mtp_exact_catchup),
                )

            draft_k = recommended_draft_k(1, has_grammar=gram is not None) if use_native_mtp else 0
            mtp_pos = len(prefill_in)

            for _step in range(answer_max_tokens):
                if (
                    stopped_final
                    or not pending_tokens
                    or len(answer_ids) >= answer_max_tokens
                    or (matcher is not None and matcher.is_stopped())
                ):
                    stopped_final = True
                    pending_tokens = []
                    break
                if (
                    eff_abort_loop
                    and (not eff_ignore_eos)
                    and len(answer_ids) >= 24
                    and detect_catastrophic_token_loop(answer_ids, decode_fn=_decode_tokens) is not None
                ):
                    hit_max_tokens = True
                    stopped_final = True
                    pending_tokens = []
                    break

                step_router_snap = (
                    router._last_spec_route,
                    router.transitions_suffix_to_mtp,
                    router.transitions_mtp_to_suffix,
                    router.consec_suffix_misses,
                    router.k0_steps,
                    router.hysteresis_suppressed_steps,
                    extra_k0_steps,
                )
                if (
                    use_spec
                    and len(pending_tokens) == 1
                    and (answer_max_tokens - len(answer_ids)) >= 2
                    and (matcher is None or not matcher.is_stopped())
                ):
                    last_tok = pending_tokens[0]
                    rem_draft_room = answer_max_tokens - len(answer_ids) - 1
                    pen_near = (
                        compute_loop_breaker_penalties(
                            answer_ids,
                            window=96,
                            min_prior_hits=3,
                            base_penalty=8.0,
                            stop_token_ids=self.tokenizer.stop_token_ids,
                            decode_fn=_decode_tokens,
                        )
                        if (eff_repeat_penalty and use_native_mtp)
                        else {}
                    )

                    cap_k_mtp = min(draft_k, rem_draft_room) if use_native_mtp else 0
                    suffix_drafts: list[int] = []
                    suffix_match_len = 0
                    suffix_top_share = 0.0
                    yielded_cur = False
                    if suffix_drafter is not None and not pen_near:
                        suffix_cap_k = min(eff_suffix_max_k, rem_draft_room)
                        if suffix_cap_k >= 1:
                            min_rate_mtp: float | None = None
                            if (
                                survival_table is not None
                                and use_native_mtp
                                and mtp_catchup is not None
                                and self.mtp_drafter is not None
                                and cap_k_mtp >= 1
                                and (router.consec_suffix_misses + 1) >= router.hysteresis_k0
                            ):
                                min_rate_mtp = router.live_mtp_rate(
                                    suffix_cost_curve,
                                    draft_step_cost=mtp_step_cost,
                                    k_mtp=cap_k_mtp,
                                    base_rows=1,
                                )
                            suffix_drafts, suffix_match_len, suffix_top_share, yielded_cur = (
                                draft_suffix_candidates_qwen3(
                                    suffix_drafter,
                                    suffix_ctx,
                                    cap_k=suffix_cap_k,
                                    is_moe=is_moe,
                                    min_match_len=eff_suffix_min_match_len,
                                    max_draft_k=eff_suffix_max_k,
                                    ewma_suffix_p=ewma_suffix_p,
                                    base_rows=1,
                                    matcher=matcher,
                                    stop_ids=suffix_stop_ids,
                                    gram=gram,
                                    vocab_size=self.model.vocab_n,
                                    new_to_old=self._new_to_old,
                                    old_to_new=old_to_new,
                                    strict_ff_boundary=True,
                                    survival_table=survival_table,
                                    min_rate=min_rate_mtp,
                                    cost_curve=suffix_cost_curve,
                                    return_meta=True,
                                )
                            )

                    route = router.choose_route(
                        suffix_drafts,
                        has_mtp=bool(use_native_mtp and mtp_catchup is not None and self.mtp_drafter is not None),
                        seed_valid=True,
                        safe_k_mtp=max(0, cap_k_mtp),
                    )

                    if route in ("suffix", "mtp"):
                        is_suffix_route = route == "suffix"
                        target_snap = _snapshot_target_cache(cache)
                        mtp_round_active = False
                        mtp_draft_base_off = 0
                        matcher_tx: _MatcherRoundTx | None = None
                        staged_to_yield: list[int] = []
                        round_stopped = False
                        round_hit_max = False
                        round_next_pending: list[int] = []
                        round_mask_fallbacks = 0
                        fell_through_to_k0 = False
                        drafts: list[int] = []
                        acc_h: mx.array | None = None
                        n_drafts_matched = 0
                        try:
                            if is_suffix_route:
                                drafts = list(suffix_drafts)
                            else:
                                assert self.mtp_drafter is not None and mtp_cache is not None and mtp_catchup is not None
                                mtp_round_active = True
                                mtp_draft_base_off = mtp_catchup.begin_round()
                                mtp_kw: dict[str, Any] = (
                                    {"rope_offset_delta": rope_offset_delta}
                                    if (mtp_accepts_rope and rope_offset_delta != 0)
                                    else {}
                                )
                                if not pen_near:
                                    d_tok_mx = mx.array([[last_tok]], dtype=mx.int32)
                                    d_prev_h = cur_h_1d[None, None, :]
                                    step_arrs: list[tuple[mx.array, mx.array]] = []
                                    for _ in range(cap_k_mtp):
                                        dh = (
                                            self.mtp_drafter.forward_hidden(
                                                d_tok_mx, d_prev_h, self.model, mtp_cache, **mtp_kw
                                            )
                                            if mtp_kw
                                            else self.mtp_drafter.forward_hidden(
                                                d_tok_mx, d_prev_h, self.model, mtp_cache
                                            )
                                        )
                                        dl = self.model.project_logits(dh)
                                        dl_row = dl[0, 0, :n_vocab_eff] if int(dl.shape[-1]) > n_vocab_eff else dl[0, 0]
                                        idx_m = mx.argmax(dl_row, axis=-1)
                                        has_nan_m = mx.any(mx.isnan(dl_row))
                                        nxt_m = (
                                            self._new_to_old_mx[idx_m] if self._new_to_old_mx is not None else idx_m
                                        ).astype(mx.int32)
                                        step_arrs.append((nxt_m, has_nan_m))
                                        d_tok_mx = nxt_m.reshape(1, 1)
                                        d_prev_h = dh
                                    mx.eval(*[arr for pair in step_arrs for arr in pair])  # guard: allow-eval
                                    for nxt_m, has_nan_m in step_arrs:
                                        if bool(np.asarray(has_nan_m).item()):
                                            break
                                        d_next = int(np.asarray(nxt_m).item())
                                        drafts.append(d_next)
                                        if d_next in eff_stop_ids:
                                            break
                                else:
                                    d_tok = last_tok
                                    d_prev_h = cur_h_1d[None, None, :]
                                    for _ in range(cap_k_mtp):
                                        dh = (
                                            self.mtp_drafter.forward_hidden(
                                                mx.array([[d_tok]], dtype=mx.int32),
                                                d_prev_h,
                                                self.model,
                                                mtp_cache,
                                                **mtp_kw,
                                            )
                                            if mtp_kw
                                            else self.mtp_drafter.forward_hidden(
                                                mx.array([[d_tok]], dtype=mx.int32),
                                                d_prev_h,
                                                self.model,
                                                mtp_cache,
                                            )
                                        )
                                        dl = self.model.project_logits(dh)
                                        mx.eval(dh, dl)  # guard: allow-eval
                                        dl_np = np.asarray(dl[0, 0].astype(mx.float32))
                                        if dl_np.shape[-1] > n_vocab_eff:
                                            dl_np = dl_np[:n_vocab_eff]
                                        d_pen = (
                                            compute_loop_breaker_penalties(
                                                answer_ids + drafts,
                                                window=96,
                                                min_prior_hits=4,
                                                base_penalty=8.0,
                                                stop_token_ids=eff_stop_ids,
                                                decode_fn=_decode_tokens,
                                            )
                                            if eff_repeat_penalty
                                            else {}
                                        )
                                        if d_pen:
                                            dl_np, d_idx = apply_loop_breaker_penalties_1d(dl_np, d_pen, old_to_new)
                                        else:
                                            d_idx = safe_argmax_1d(dl_np)
                                        if d_idx < 0 or d_idx >= n_vocab_eff:
                                            break
                                        d_next = int(self._new_to_old[d_idx])
                                        drafts.append(d_next)
                                        if d_next in eff_stop_ids:
                                            break
                                        d_tok = d_next
                                        d_prev_h = dh

                                if matcher is not None and drafts:
                                    with _preserve_whitespace_guard(matcher):
                                        drafts = filter_drafts_with_grammar(
                                            drafts,
                                            matcher,
                                            self.tokenizer.stop_token_ids,
                                            json_gram=gram,
                                            vocab_size=self.model.vocab_n,
                                            new_to_old=self._new_to_old,
                                            old_to_new=old_to_new,
                                        )

                            if (
                                drafts
                                and matcher is not None
                                and not supports_zero_clone_rollback(matcher, len(drafts))
                                and not supports_deep_copy(matcher)
                            ):
                                drafts = drafts[: _effective_rollback_cap(matcher, len(drafts))]

                            if not drafts:
                                if mtp_round_active and mtp_cache is not None and mtp_catchup is not None:
                                    mtp_cache.rewind_to(mtp_draft_base_off)
                                    mtp_catchup.clear_round_checkpoint()
                                    mtp_round_active = False
                                fell_through_to_k0 = True
                            else:
                                use_zc_spec = (
                                    matcher is not None
                                    and supports_zero_clone_rollback(matcher, len(drafts))
                                )
                                spec_matcher = (
                                    matcher
                                    if use_zc_spec
                                    else (matcher.deep_copy() if matcher is not None else None)
                                )
                                spec_consumed = 0

                                def _pick_greedy_gpu(
                                    step_idx: int,
                                    top1_idx: int,
                                    _stats: tuple[float, float, float, float] | tuple[float, float, float] | None,
                                    lazy_logits_fn: Callable[[], np.ndarray],
                                ) -> int:
                                    nonlocal round_mask_fallbacks, spec_consumed
                                    hist_slice = answer_ids + drafts[:step_idx]
                                    cand_ok = False
                                    t_out = -1
                                    if 0 <= top1_idx < n_vocab_eff:
                                        cand_tid = int(self._new_to_old[top1_idx])
                                        is_pen = False
                                        if eff_repeat_penalty and cand_tid not in eff_stop_ids:
                                            min_hits = 5 if spec_matcher is not None else 4
                                            pen = compute_loop_breaker_penalties(
                                                hist_slice,
                                                window=96,
                                                min_prior_hits=min_hits,
                                                base_penalty=8.0,
                                                stop_token_ids=eff_stop_ids,
                                                decode_fn=_decode_tokens,
                                            )
                                            is_pen = bool(pen and cand_tid in pen)
                                        if (not is_pen) and (
                                            spec_matcher is None or bool(spec_matcher.validate_tokens([cand_tid]))
                                        ):
                                            t_out = cand_tid
                                            cand_ok = True
                                    if not cand_ok:
                                        step_logits = lazy_logits_fn()
                                        t_out, _, was_masked = self._select_next_token_with_meta(
                                            step_logits,
                                            full_hidden_1d=getattr(lazy_logits_fn, "hidden_1d", None),
                                            matcher=spec_matcher,
                                            gram=(gram if spec_matcher is not None else None),
                                            recent_tokens=hist_slice,
                                            temperature=0.0,
                                            repeat_penalty=eff_repeat_penalty,
                                            collect_telemetry=False,
                                        )
                                        if was_masked:
                                            round_mask_fallbacks += 1
                                    if (
                                        step_idx < len(drafts)
                                        and t_out >= 0
                                        and t_out == int(drafts[step_idx])
                                        and t_out not in eff_stop_ids
                                        and spec_matcher is not None
                                    ):
                                        vsz_sp = int(getattr(getattr(gram, "ltok", None), "vocab_size", 0) or 0) or None
                                        if not consume_tokens_non_poisoning(
                                            spec_matcher,
                                            [t_out],
                                            allow_guard_fail_open=True,
                                            vocab_size=vsz_sp,
                                        ):
                                            raise RuntimeError(
                                                f"Speculative grammar matcher failed to consume verified token {t_out}"
                                            )
                                        if use_zc_spec:
                                            spec_consumed += 1
                                    return t_out

                                with _preserve_whitespace_guard(matcher, enabled=use_zc_spec):
                                    try:
                                        emitted, acc_h, n_drafts_matched = verify_draft_sequence_b1(
                                            self.model,
                                            cache,
                                            last_tok,
                                            drafts,
                                            pick_token_gpu_fn=_pick_greedy_gpu,
                                            stop_token_ids=eff_stop_ids,
                                            rope_offset_delta=rope_offset_delta,
                                            vocab_limit=(n_vocab_eff if self.model.vocab_remap is None else None),
                                            exact_order=(True if use_exact_b1 else None),
                                            exact_verify=use_exact_b1,
                                        )
                                    finally:
                                        if use_zc_spec and spec_consumed > 0 and matcher is not None:
                                            rollback_matcher_exact(matcher, spec_consumed)

                                matcher_tx = _MatcherRoundTx(matcher)
                                cand_answer_ids = list(answer_ids)
                                last_emitted: int | None = None
                                for idx_e, etok in enumerate(emitted):
                                    last_e = idx_e == (len(emitted) - 1)
                                    if etok < 0 or etok in eff_stop_ids:
                                        round_stopped = True
                                        break
                                    if len(cand_answer_ids) >= answer_max_tokens:
                                        round_hit_max = True
                                        round_stopped = True
                                        break
                                    cand_answer_ids.append(etok)
                                    staged_to_yield.append(etok)
                                    last_emitted = etok
                                    round_next_pending = [etok]
                                    if matcher_tx.work is not None:
                                        matcher_tx.consume_token(etok)
                                        if matcher_tx.work.is_stopped():
                                            round_next_pending = []
                                            round_stopped = True
                                            break
                                        if last_e:
                                            ff_more = [
                                                int(t)
                                                for t in matcher_tx.work.compute_ff_tokens()
                                                if int(t) not in self.tokenizer.stop_token_ids
                                            ]
                                            if ff_more:
                                                rem_toks = max(0, answer_max_tokens - len(cand_answer_ids))
                                                used_ff = ff_more[:rem_toks]
                                                if used_ff:
                                                    matcher_tx.consume_tokens(used_ff)
                                                    cand_answer_ids.extend(used_ff)
                                                    staged_to_yield.extend(used_ff)
                                                    round_next_pending.extend(used_ff)
                                                if matcher_tx.work.is_stopped():
                                                    round_next_pending = []
                                                    round_stopped = True
                                                    break
                                    if len(cand_answer_ids) >= answer_max_tokens:
                                        round_stopped = True
                                        round_next_pending = []
                                        if not grammar_is_clean_stop(matcher_tx.work):
                                            round_hit_max = True
                                        break
                                    if (
                                        eff_abort_loop
                                        and (not eff_ignore_eos)
                                        and len(cand_answer_ids) >= 24
                                        and detect_catastrophic_token_loop(cand_answer_ids, decode_fn=_decode_tokens)
                                        is not None
                                    ):
                                        round_stopped = True
                                        round_hit_max = True
                                        round_next_pending = []
                                        break
                                if not round_stopped and (last_emitted is None or not round_next_pending):
                                    round_stopped = True
                                    round_next_pending = []

                                # Lazy catch-up / commit MTP state as final self-atomic step inside `try`.
                                if is_suffix_route:
                                    if (
                                        use_native_mtp
                                        and mtp_catchup is not None
                                        and not round_stopped
                                        and not (mtp_breaker is not None and mtp_breaker.tripped)
                                    ):
                                        assert acc_h is not None
                                        committed_inputs = [last_tok] + [int(d) for d in drafts[:n_drafts_matched]]
                                        h_pairs = [cur_h_1d[None, None, :]] + [
                                            acc_h[:, i : i + 1, :] for i in range(n_drafts_matched)
                                        ]
                                        mtp_catchup.enqueue_pairs(committed_inputs, h_pairs, start_pos=mtp_pos)
                                else:
                                    assert mtp_catchup is not None and acc_h is not None
                                    accepted_h_list = [acc_h[:, i : i + 1, :] for i in range(n_drafts_matched)]
                                    mtp_catchup.commit_after_mtp_verify(
                                        mtp_draft_base_off,
                                        drafts[:n_drafts_matched],
                                        accepted_h_list,
                                        start_pos=mtp_pos + 1,
                                        stopped=round_stopped,
                                    )
                                    mtp_round_active = False
                        except BaseException:
                            (
                                router._last_spec_route,
                                router.transitions_suffix_to_mtp,
                                router.transitions_mtp_to_suffix,
                                router.consec_suffix_misses,
                                router.k0_steps,
                                router.hysteresis_suppressed_steps,
                                extra_k0_steps,
                            ) = step_router_snap
                            if matcher_tx is not None:
                                matcher_tx.rollback()
                            _restore_target_cache(cache, target_snap)
                            if mtp_round_active and mtp_catchup is not None:
                                mtp_catchup.rollback()
                            raise

                        # Pure host-state commit strictly OUTSIDE `try ... except BaseException:`!
                        if fell_through_to_k0:
                            (
                                router._last_spec_route,
                                router.transitions_suffix_to_mtp,
                                router.transitions_mtp_to_suffix,
                            ) = step_router_snap[:3]
                            extra_k0_steps += 1
                        else:
                            if matcher_tx is not None:
                                matcher = matcher_tx.commit()
                            assert acc_h is not None
                            lq_cur = 1 + len(drafts)
                            max_lq_observed = max(max_lq_observed, lq_cur)
                            if is_suffix_route:
                                max_suffix_lq_observed = max(max_suffix_lq_observed, lq_cur)
                            single_mask_fallbacks += round_mask_fallbacks
                            spec_verify_calls += 1
                            total_draft_proposed += len(drafts)
                            total_draft_accepted += n_drafts_matched
                            cur_h_1d = acc_h[0, -1]
                            mtp_pos += 1 + n_drafts_matched
                            answer_ids.extend(staged_to_yield)
                            history_ids.extend(staged_to_yield)
                            _commit_suffix_tokens(staged_to_yield)
                            if round_hit_max:
                                hit_max_tokens = True

                            if is_suffix_route:
                                ewma_suffix_p = 0.70 * ewma_suffix_p + 0.30 * (
                                    float(n_drafts_matched) / float(max(1, len(drafts)))
                                )
                                if survival_table is not None:
                                    survival_table.update(
                                        suffix_match_len,
                                        suffix_top_share,
                                        len(drafts),
                                        n_drafts_matched,
                                    )
                                router.record_suffix(len(drafts), n_drafts_matched, suffix_drafter)
                            else:
                                if yielded_cur:
                                    suffix_yielded_to_mtp += 1
                                router.record_mtp(
                                    len(drafts),
                                    n_drafts_matched,
                                    observe_breaker=False,
                                    k_cfg=(draft_k if draft_k >= 1 else None),
                                )
                                if mtp_breaker is not None and use_native_mtp:
                                    tripped = mtp_breaker.observe(
                                        len(drafts),
                                        n_drafts_matched,
                                        allow_trip=bool(not round_stopped and len(answer_ids) < answer_max_tokens),
                                    )
                                    if tripped:
                                        use_native_mtp = False
                                        if suffix_drafter is not None and not is_moe:
                                            spec_backend = "session_suffix_linear_fallback"
                                            if eff_user_min_match is None:
                                                eff_suffix_min_match_len = 2
                                        else:
                                            use_spec = False
                                            if not round_stopped:
                                                breaker_handoff = True

                            if staged_to_yield:
                                yield staged_to_yield, None
                            if round_stopped:
                                stopped_final = True
                                pending_tokens = []
                                break
                            pending_tokens = round_next_pending
                            if breaker_handoff:
                                break
                            continue

                # Standard 1-step (or multi-FF-token) `K=0` advance — atomic rollback, commit & yield strictly outside `try`!
                target_snap_k0 = _snapshot_target_cache(cache)
                matcher_tx_k0: _MatcherRoundTx | None = None
                staged_k0: list[int] = []
                k0_stopped = False
                k0_hit_max = False
                k0_next_pending: list[int] = []
                prev_h_before = cur_h_1d
                k0_span = list(pending_tokens)
                k_span = len(k0_span)
                k0_ff_jump_steps = 0
                k0_ff_jump_tokens = 0
                step_fb = 0
                nxt_tel: dict[str, float] | None = None
                h_2d: mx.array | None = None
                try:
                    all_h_k0: mx.array | None = None
                    if k_span == 1:
                        step_arr = mx.array([k0_span], dtype=mx.int32)
                        sh = self.model.forward_hidden(
                            step_arr,
                            cache,
                            rope_offset_delta=rope_offset_delta,
                            exact_order=(True if (had_spec_mode and use_exact_b1) else None),
                        )
                        all_h_k0 = sh
                        last_h = sh[:, -1:, :]
                    elif use_native_mtp and mtp_catchup is not None:
                        # Keep full intermediate hidden states across FF spans so MTP catch-up stays 0-gap aligned.
                        if allow_ff_jump or not use_exact_b1:
                            step_arr = mx.array([k0_span], dtype=mx.int32)
                            all_h_k0 = self.model.forward_hidden(
                                step_arr,
                                cache,
                                rope_offset_delta=rope_offset_delta,
                            )
                            last_h = all_h_k0[:, -1:, :]
                            if allow_ff_jump:
                                k0_ff_jump_steps = 1
                                k0_ff_jump_tokens = k_span
                        else:
                            parts_h: list[mx.array] = []
                            with exact_verify_context(True):
                                for pos_sp in range(0, k_span, 8):
                                    chunk = k0_span[pos_sp : pos_sp + 8]
                                    ch_h = self.model.forward_hidden(
                                        mx.array([chunk], dtype=mx.int32),
                                        cache,
                                        rope_offset_delta=rope_offset_delta,
                                        exact_order=True,
                                    )
                                    parts_h.append(ch_h)
                            all_h_k0 = parts_h[0] if len(parts_h) == 1 else mx.concatenate(parts_h, axis=1)
                            last_h = all_h_k0[:, -1:, :]
                    elif allow_ff_jump:
                        # Opt-in fast FF jump: single native pass across pure `compute_ff_tokens()` span,
                        # slicing `keep_from_col` before final RMSNorm & `lm_head` (`0` wasted logit rows).
                        step_arr = mx.array([k0_span], dtype=mx.int32)
                        sh = _call_forward_hidden_keep_from_col(
                            self.model,
                            step_arr,
                            cache,
                            rope_offset_delta=rope_offset_delta,
                            keep_from_col=k_span - 1,
                        )
                        last_h = sh[:, -1:, :]
                        k0_ff_jump_steps = 1
                        k0_ff_jump_tokens = k_span
                    elif use_exact_b1:
                        # Exact mode (`allow_ff_jump=False`): chunk forced span to `<= 8` inside `exact_verify_context`
                        # so `multi_row_qmv_exact_bf16` + `exact_gdn_order` + singleton SDPA preserve 0.0 ULP parity
                        # while still slicing `keep_from_col` before final RMSNorm & `lm_head`.
                        with exact_verify_context(True):
                            for pos_sp in range(0, k_span, 8):
                                chunk = k0_span[pos_sp : pos_sp + 8]
                                k_c = len(chunk)
                                chunk_arr = mx.array([chunk], dtype=mx.int32)
                                sh = _call_forward_hidden_keep_from_col(
                                    self.model,
                                    chunk_arr,
                                    cache,
                                    rope_offset_delta=rope_offset_delta,
                                    keep_from_col=k_c - 1,
                                )
                                last_h = sh[:, -1:, :]
                    else:
                        step_arr = mx.array([k0_span], dtype=mx.int32)
                        sh = self.model.forward_hidden(step_arr, cache, rope_offset_delta=rope_offset_delta)
                        last_h = sh[:, -1:, :]

                    calm_active_k0 = bool(deer_ctrl is not None and deer_ctrl.calm_active)
                    calm_biases_k0 = (
                        deer_ctrl.calm_logit_biases if calm_active_k0 and deer_ctrl is not None else None
                    )
                    k0_deer_saw_close = False
                    k0_deer_accepted = False
                    k0_deer_clean_stop = False
                    h_2d = last_h[:, 0, :]
                    tids_step, tels_step, step_fb = self._select_tokens_from_hidden(
                        h_2d,
                        [0],
                        1,
                        matchers=[matcher],
                        grammars=[gram],
                        recent_tokens_by_row=[answer_ids],
                        rngs=[rng],
                        temperature=temperature,
                        top_p=top_p,
                        repeat_penalty=eff_repeat_penalty,
                        collect_telemetry=collect_telemetry,
                        extra_logit_biases_by_row=([calm_biases_k0] if calm_biases_k0 else None),
                    )
                    nxt_tok, nxt_tel = tids_step[0], tels_step[0]
                    matcher_tx_k0 = _MatcherRoundTx(matcher)
                    if nxt_tok < 0 or nxt_tok in eff_stop_ids:
                        k0_stopped = True
                    else:
                        cand_ans_k0 = list(answer_ids)
                        cand_ans_k0.append(nxt_tok)
                        staged_k0.append(nxt_tok)
                        if matcher_tx_k0.work is not None:
                            matcher_tx_k0.consume_token(nxt_tok)
                            if matcher_tx_k0.work.is_stopped():
                                k0_stopped = True
                            else:
                                ff_more = [
                                    int(t)
                                    for t in matcher_tx_k0.work.compute_ff_tokens()
                                    if int(t) not in self.tokenizer.stop_token_ids
                                ]
                                if ff_more and len(cand_ans_k0) < answer_max_tokens:
                                    rem = answer_max_tokens - len(cand_ans_k0)
                                    used_ff = ff_more[:rem]
                                    if used_ff:
                                        matcher_tx_k0.consume_tokens(used_ff)
                                        cand_ans_k0.extend(used_ff)
                                        staged_k0.extend(used_ff)
                                    if matcher_tx_k0.work.is_stopped():
                                        k0_stopped = True
                                    else:
                                        k0_next_pending = [nxt_tok] + used_ff
                                else:
                                    k0_next_pending = [nxt_tok]
                        else:
                            k0_next_pending = [nxt_tok]

                        if not k0_stopped and calm_active_k0 and deer_ctrl is not None and deer_ctrl.calm_remaining == 1:
                            k0_stopped = True
                            k0_deer_clean_stop = True
                            k0_next_pending = []
                        elif not k0_stopped and len(cand_ans_k0) >= answer_max_tokens:
                            k0_stopped = True
                            k0_next_pending = []
                            if not grammar_is_clean_stop(matcher_tx_k0.work):
                                k0_hit_max = True
                        elif not k0_stopped and (
                            eff_abort_loop
                            and (not eff_ignore_eos)
                            and len(cand_ans_k0) >= 24
                            and detect_catastrophic_token_loop(cand_ans_k0, decode_fn=_decode_tokens) is not None
                        ):
                            k0_stopped = True
                            k0_hit_max = True
                            k0_next_pending = []
                        elif not k0_stopped and deer_ctrl is not None and deer_ctrl.active:
                            if (
                                (deer_ctrl.think_close_id is not None and nxt_tok == deer_ctrl.think_close_id)
                                or (len(cand_ans_k0) >= 2 and "</think>" in _deer_decode(cand_ans_k0[-4:]))
                            ):
                                k0_deer_saw_close = True
                            elif deer_ctrl.should_probe(
                                cand_ans_k0, cap=answer_max_tokens, decode_fn=_deer_decode
                            ):
                                accepted_d, committed_d, _ = deer_ctrl.run_probe(
                                    generated_len=len(cand_ans_k0),
                                    snapshot_fn=lambda: _snapshot_target_cache(cache),
                                    restore_fn=lambda snap: _restore_target_cache(cache, snap),
                                    eval_inducer_fn=_deer_eval_inducer,
                                    step_token_fn=_deer_step_token,
                                    decode_fn=_deer_decode,
                                )
                                if accepted_d:
                                    k0_deer_accepted = True
                                    staged_k0 = list(committed_d)
                                    cand_ans_k0 = list(answer_ids) + staged_k0
                                    if (
                                        len(cand_ans_k0) >= answer_max_tokens
                                        or staged_k0[-1] in eff_stop_ids
                                        or not deer_ctrl.calm_active
                                    ):
                                        k0_stopped = True
                                        k0_next_pending = []
                                        if (
                                            len(cand_ans_k0) >= answer_max_tokens
                                            and staged_k0[-1] not in eff_stop_ids
                                            and deer_ctrl.calm_active
                                        ):
                                            k0_hit_max = True
                                        else:
                                            k0_deer_clean_stop = True
                                    else:
                                        k0_next_pending = [staged_k0[-1]]

                    if (
                        use_native_mtp
                        and mtp_catchup is not None
                        and not k0_stopped
                        and not (mtp_breaker is not None and mtp_breaker.tripped)
                    ):
                        assert all_h_k0 is not None
                        h_pairs_k0 = [prev_h_before[None, None, :]] + [
                            all_h_k0[:, i : i + 1, :] for i in range(k_span - 1)
                        ]
                        mtp_catchup.enqueue_pairs(k0_span, h_pairs_k0, start_pos=mtp_pos)
                except BaseException:
                    (
                        router._last_spec_route,
                        router.transitions_suffix_to_mtp,
                        router.transitions_mtp_to_suffix,
                        router.consec_suffix_misses,
                        router.k0_steps,
                        router.hysteresis_suppressed_steps,
                        extra_k0_steps,
                    ) = step_router_snap
                    if matcher_tx_k0 is not None:
                        matcher_tx_k0.rollback()
                    _restore_target_cache(cache, target_snap_k0)
                    raise

                # Pure host-state commit strictly OUTSIDE `try ... except BaseException:`!
                if calm_active_k0 and deer_ctrl is not None:
                    deer_ctrl.consume_calm_step()
                if k0_deer_saw_close and deer_ctrl is not None:
                    deer_ctrl.active = False
                if k0_deer_clean_stop:
                    deer_clean_stop = True
                if matcher_tx_k0 is not None:
                    matcher = matcher_tx_k0.commit()
                assert h_2d is not None
                max_lq_observed = max(max_lq_observed, k_span)
                ff_jump_steps += k0_ff_jump_steps
                ff_jump_tokens += k0_ff_jump_tokens
                single_mask_fallbacks += step_fb
                cur_h_1d = h_2d[0]
                mtp_pos += k_span
                if nxt_tel is not None and telemetry is not None and not k0_deer_accepted:
                    telemetry.append(nxt_tel)
                if staged_k0:
                    answer_ids.extend(staged_k0)
                    history_ids.extend(staged_k0)
                    _commit_suffix_tokens(staged_k0)
                if k0_hit_max:
                    hit_max_tokens = True

                if staged_k0:
                    yield staged_k0, None
                if k0_stopped:
                    stopped_final = True
                    pending_tokens = []
                    break
                pending_tokens = k0_next_pending
                if (
                    mtp_breaker is not None
                    and mtp_breaker.tripped
                    and (is_moe or suffix_drafter is None)
                ):
                    breaker_handoff = True
                    break

            # Explicit breaker_handoff guard: NEVER resurrect tokens after EOS / stop / loop / invalid_logits!
            if (
                breaker_handoff
                and not stopped_final
                and pending_tokens
                and len(answer_ids) < answer_max_tokens
                and (matcher is None or not matcher.is_stopped())
            ):
                for _tail_step in range(answer_max_tokens):
                    if (
                        not pending_tokens
                        or len(answer_ids) >= answer_max_tokens
                        or (matcher is not None and matcher.is_stopped())
                    ):
                        break
                    if (
                        eff_abort_loop
                        and (not eff_ignore_eos)
                        and len(answer_ids) >= 24
                        and detect_catastrophic_token_loop(answer_ids, decode_fn=_decode_tokens) is not None
                    ):
                        hit_max_tokens = True
                        pending_tokens = []
                        break
                    target_snap_bh = _snapshot_target_cache(cache)
                    matcher_tx_bh: _MatcherRoundTx | None = None
                    staged_bh: list[int] = []
                    bh_stopped = False
                    bh_hit_max = False
                    bh_next_pending: list[int] = []
                    bh_span = list(pending_tokens)
                    k_span = len(bh_span)
                    bh_ff_jump_steps = 0
                    bh_ff_jump_tokens = 0
                    step_fb = 0
                    nxt_tel = None
                    try:
                        if k_span == 1:
                            sh = self.model.forward_hidden(
                                mx.array([bh_span], dtype=mx.int32),
                                cache,
                                rope_offset_delta=rope_offset_delta,
                                exact_order=(True if (had_spec_mode and use_exact_b1) else None),
                            )
                            last_h = sh[:, -1:, :]
                        elif allow_ff_jump:
                            sh = _call_forward_hidden_keep_from_col(
                                self.model,
                                mx.array([bh_span], dtype=mx.int32),
                                cache,
                                rope_offset_delta=rope_offset_delta,
                                keep_from_col=k_span - 1,
                            )
                            last_h = sh[:, -1:, :]
                            bh_ff_jump_steps = 1
                            bh_ff_jump_tokens = k_span
                        elif use_exact_b1:
                            with exact_verify_context(True):
                                for pos_sp in range(0, k_span, 8):
                                    chunk = bh_span[pos_sp : pos_sp + 8]
                                    k_c = len(chunk)
                                    sh = _call_forward_hidden_keep_from_col(
                                        self.model,
                                        mx.array([chunk], dtype=mx.int32),
                                        cache,
                                        rope_offset_delta=rope_offset_delta,
                                        keep_from_col=k_c - 1,
                                    )
                                    last_h = sh[:, -1:, :]
                        else:
                            sh = self.model.forward_hidden(
                                mx.array([bh_span], dtype=mx.int32),
                                cache,
                                rope_offset_delta=rope_offset_delta,
                            )
                            last_h = sh[:, -1:, :]

                        h_2d = last_h[:, 0, :]
                        tids_step, tels_step, step_fb = self._select_tokens_from_hidden(
                            h_2d,
                            [0],
                            1,
                            matchers=[matcher],
                            grammars=[gram],
                            recent_tokens_by_row=[answer_ids],
                            rngs=[rng],
                            temperature=temperature,
                            top_p=top_p,
                            repeat_penalty=eff_repeat_penalty,
                            collect_telemetry=collect_telemetry,
                        )
                        nxt_tok, nxt_tel = tids_step[0], tels_step[0]
                        matcher_tx_bh = _MatcherRoundTx(matcher)
                        if nxt_tok < 0 or nxt_tok in eff_stop_ids:
                            bh_stopped = True
                        else:
                            cand_ans_bh = list(answer_ids)
                            cand_ans_bh.append(nxt_tok)
                            staged_bh.append(nxt_tok)
                            if matcher_tx_bh.work is not None:
                                matcher_tx_bh.consume_token(nxt_tok)
                                if matcher_tx_bh.work.is_stopped():
                                    bh_stopped = True
                                else:
                                    ff_more = [
                                        int(t)
                                        for t in matcher_tx_bh.work.compute_ff_tokens()
                                        if int(t) not in self.tokenizer.stop_token_ids
                                    ]
                                    if ff_more and len(cand_ans_bh) < answer_max_tokens:
                                        rem = answer_max_tokens - len(cand_ans_bh)
                                        used_ff = ff_more[:rem]
                                        if used_ff:
                                            matcher_tx_bh.consume_tokens(used_ff)
                                            cand_ans_bh.extend(used_ff)
                                            staged_bh.extend(used_ff)
                                        if matcher_tx_bh.work.is_stopped():
                                            bh_stopped = True
                                        else:
                                            bh_next_pending = [nxt_tok] + used_ff
                                    else:
                                        bh_next_pending = [nxt_tok]
                            else:
                                bh_next_pending = [nxt_tok]

                            if not bh_stopped and len(cand_ans_bh) >= answer_max_tokens:
                                bh_stopped = True
                                bh_next_pending = []
                                if not grammar_is_clean_stop(matcher_tx_bh.work):
                                    bh_hit_max = True
                            elif not bh_stopped and (
                                eff_abort_loop
                                and (not eff_ignore_eos)
                                and len(cand_ans_bh) >= 24
                                and detect_catastrophic_token_loop(cand_ans_bh, decode_fn=_decode_tokens) is not None
                            ):
                                bh_stopped = True
                                bh_hit_max = True
                                bh_next_pending = []
                    except BaseException:
                        if matcher_tx_bh is not None:
                            matcher_tx_bh.rollback()
                        _restore_target_cache(cache, target_snap_bh)
                        raise

                    # Pure host-state commit strictly OUTSIDE `try ... except BaseException:`!
                    if matcher_tx_bh is not None:
                        matcher = matcher_tx_bh.commit()
                    max_lq_observed = max(max_lq_observed, k_span)
                    ff_jump_steps += bh_ff_jump_steps
                    ff_jump_tokens += bh_ff_jump_tokens
                    single_mask_fallbacks += step_fb
                    extra_k0_steps += 1
                    if nxt_tel is not None and telemetry is not None:
                        telemetry.append(nxt_tel)
                    if staged_bh:
                        answer_ids.extend(staged_bh)
                        history_ids.extend(staged_bh)
                        if keep_session:
                            _commit_suffix_tokens(staged_bh)
                    if bh_hit_max:
                        hit_max_tokens = True

                    if staged_bh:
                        yield staged_bh, None
                    if bh_stopped:
                        stopped_final = True
                        pending_tokens = []
                        break
                    pending_tokens = bh_next_pending
        finally:
            if suffix_drafter is not None and not keep_session:
                suffix_drafter.reset_session()
            total_k0 = int(router.k0_steps) + int(extra_k0_steps)
            run_stats: dict[str, Any] = {}
            if spec_backend is not None:
                run_stats.update(
                    {
                        "speculative": True,
                        "speculative_backend": spec_backend,
                        "cascade_enabled": bool(use_suffix_cascade_init),
                        "k0_steps": total_k0,
                        "spec_verify_calls": spec_verify_calls,
                        "total_draft_proposed": total_draft_proposed,
                        "total_draft_accepted": total_draft_accepted,
                        "suffix_rounds": int(router.suffix_verify_calls),
                        "suffix_drafted": int(router.suffix_proposed),
                        "suffix_accepted": int(router.suffix_accepted),
                        "mtp_rounds": int(router.mtp_verify_calls),
                        "mtp_drafted": int(router.mtp_proposed),
                        "mtp_accepted": int(router.mtp_accepted),
                        "hysteresis_suppressed_steps": int(router.hysteresis_suppressed_steps),
                        "transitions_suffix_to_mtp": int(router.transitions_suffix_to_mtp),
                        "transitions_mtp_to_suffix": int(router.transitions_mtp_to_suffix),
                        "mtp_catchup_calls": int(mtp_catchup.catchup_calls) if mtp_catchup is not None else 0,
                        "mtp_catchup_tokens": int(mtp_catchup.catchup_tokens) if mtp_catchup is not None else 0,
                        "mtp_auto_flushes": int(mtp_catchup.auto_flushes) if mtp_catchup is not None else 0,
                        "mtp_cache_resets": int(mtp_catchup.cache_resets) if mtp_catchup is not None else 0,
                        "max_lq_observed": int(max_lq_observed),
                        "max_suffix_lq_observed": int(max_suffix_lq_observed),
                        "deterministic": det_mode,
                        "circuit_breaker_enabled": bool(mtp_breaker is not None),
                        "circuit_breaker_tripped": bool(mtp_breaker is not None and mtp_breaker.tripped),
                        "breaker_handoff": bool(breaker_handoff),
                    }
                )
                if suffix_drafter is not None:
                    run_stats["suffix_memory_bytes"] = int(suffix_drafter.memory_bytes())
                    run_stats["suffix_yielded_to_mtp"] = int(suffix_yielded_to_mtp)
                    run_stats["suffix_survival_state_bytes"] = (
                        int(survival_table.state_bytes()) if survival_table is not None else 0
                    )
            if ff_jump_steps > 0:
                run_stats["ff_jump_steps"] = ff_jump_steps
                run_stats["ff_jump_tokens"] = ff_jump_tokens
            self.last_spec_stats = run_stats if run_stats else None
            if spec_stats is not None:
                if spec_backend is not None:
                    spec_stats["speculative"] = True
                    spec_stats["speculative_backend"] = spec_backend
                    spec_stats["cascade_enabled"] = bool(use_suffix_cascade_init)
                    spec_stats["k0_steps"] = int(spec_stats.get("k0_steps", 0)) + total_k0
                    spec_stats["spec_verify_calls"] = int(spec_stats.get("spec_verify_calls", 0)) + spec_verify_calls
                    spec_stats["total_draft_proposed"] = (
                        int(spec_stats.get("total_draft_proposed", 0)) + total_draft_proposed
                    )
                    spec_stats["total_draft_accepted"] = (
                        int(spec_stats.get("total_draft_accepted", 0)) + total_draft_accepted
                    )
                    spec_stats["suffix_rounds"] = int(spec_stats.get("suffix_rounds", 0)) + int(
                        router.suffix_verify_calls
                    )
                    spec_stats["suffix_drafted"] = int(spec_stats.get("suffix_drafted", 0)) + int(
                        router.suffix_proposed
                    )
                    spec_stats["suffix_accepted"] = int(spec_stats.get("suffix_accepted", 0)) + int(
                        router.suffix_accepted
                    )
                    spec_stats["mtp_rounds"] = int(spec_stats.get("mtp_rounds", 0)) + int(router.mtp_verify_calls)
                    spec_stats["mtp_drafted"] = int(spec_stats.get("mtp_drafted", 0)) + int(router.mtp_proposed)
                    spec_stats["mtp_accepted"] = int(spec_stats.get("mtp_accepted", 0)) + int(router.mtp_accepted)
                    spec_stats["hysteresis_suppressed_steps"] = int(
                        spec_stats.get("hysteresis_suppressed_steps", 0)
                    ) + int(router.hysteresis_suppressed_steps)
                    spec_stats["transitions_suffix_to_mtp"] = int(
                        spec_stats.get("transitions_suffix_to_mtp", 0)
                    ) + int(router.transitions_suffix_to_mtp)
                    spec_stats["transitions_mtp_to_suffix"] = int(
                        spec_stats.get("transitions_mtp_to_suffix", 0)
                    ) + int(router.transitions_mtp_to_suffix)
                    spec_stats["mtp_catchup_calls"] = int(spec_stats.get("mtp_catchup_calls", 0)) + (
                        int(mtp_catchup.catchup_calls) if mtp_catchup is not None else 0
                    )
                    spec_stats["mtp_catchup_tokens"] = int(spec_stats.get("mtp_catchup_tokens", 0)) + (
                        int(mtp_catchup.catchup_tokens) if mtp_catchup is not None else 0
                    )
                    spec_stats["mtp_auto_flushes"] = int(spec_stats.get("mtp_auto_flushes", 0)) + (
                        int(mtp_catchup.auto_flushes) if mtp_catchup is not None else 0
                    )
                    spec_stats["mtp_cache_resets"] = int(spec_stats.get("mtp_cache_resets", 0)) + (
                        int(mtp_catchup.cache_resets) if mtp_catchup is not None else 0
                    )
                    spec_stats["max_lq_observed"] = max(int(spec_stats.get("max_lq_observed", 1)), int(max_lq_observed))
                    spec_stats["max_suffix_lq_observed"] = max(
                        int(spec_stats.get("max_suffix_lq_observed", 0)), int(max_suffix_lq_observed)
                    )
                    spec_stats["deterministic"] = det_mode
                    spec_stats["circuit_breaker_enabled"] = bool(mtp_breaker is not None)
                    spec_stats["circuit_breaker_tripped"] = bool(
                        spec_stats.get("circuit_breaker_tripped", False)
                        or (mtp_breaker is not None and mtp_breaker.tripped)
                    )
                    spec_stats["breaker_handoff"] = bool(spec_stats.get("breaker_handoff", False) or breaker_handoff)
                    if suffix_drafter is not None:
                        spec_stats["suffix_memory_bytes"] = int(suffix_drafter.memory_bytes())
                        spec_stats["suffix_yielded_to_mtp"] = (
                            int(spec_stats.get("suffix_yielded_to_mtp", 0)) + int(suffix_yielded_to_mtp)
                        )
                        spec_stats["suffix_survival_state_bytes"] = (
                            int(survival_table.state_bytes()) if survival_table is not None else 0
                        )
                if ff_jump_steps > 0:
                    spec_stats["ff_jump_steps"] = int(spec_stats.get("ff_jump_steps", 0)) + ff_jump_steps
                    spec_stats["ff_jump_tokens"] = int(spec_stats.get("ff_jump_tokens", 0)) + ff_jump_tokens
            if deer_ctrl is not None:
                deer_summary = deer_ctrl.to_stats_dict()
                self.last_deer_stats = deer_summary
                if spec_stats is not None:
                    spec_stats["deer"] = deer_summary

        if not deer_clean_stop and (
            (
                len(answer_ids) >= answer_max_tokens
                and not grammar_is_clean_stop(matcher)
            )
            or (
                matcher is not None
                and not grammar_is_accepting(matcher)
            )
        ):
            hit_max_tokens = True

        if fallback_counter is not None:
            fallback_counter[0] += single_mask_fallbacks

        yield [], self._finalize_item(
            prompt_tokens=len(prompt_ids),
            answer_ids=answer_ids,
            reasoning_text=reasoning_text,
            hit_max_tokens=hit_max_tokens,
            schema_obj=schema_obj,
            telemetry=telemetry,
            ignore_eos=eff_ignore_eos,
            cache_read_input_tokens=int(eff_req_stats.get("cache_read_input_tokens", 0) or 0),
        )

    def _decode_single(
        self,
        prompt_ids: list[int],
        *,
        prefix_snap: HybridPrefixSnapshot | None,
        suffix_ids: list[int],
        gram: GrammarHelper | None,
        schema_obj: dict[str, Any] | None,
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        seed: int | None = None,
        thinking_budget: int,
        bound_answer_to_total: bool = False,
        speculative: bool | None,
        collect_telemetry: bool,
        inputs_embeds: mx.array | None = None,
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        fallback_counter: list[int] | None = None,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        allow_session_suffix: bool = True,
        prefix_profile: str = "auto",
        spec_stats: dict[str, Any] | None = None,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
        ignore_eos: bool = False,
        repeat_penalty: bool = True,
        abort_on_catastrophic_loop: bool = True,
        enable_thinking: bool = False,
        deer_early_exit: bool = False,
        deer_config: DEERConfig | None = None,
    ) -> GenerationItem:
        final_item: GenerationItem | None = None
        for _toks, item in self._iter_decode_single(
            prompt_ids,
            prefix_snap=prefix_snap,
            suffix_ids=suffix_ids,
            gram=gram,
            schema_obj=schema_obj,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            thinking_budget=thinking_budget,
            bound_answer_to_total=bound_answer_to_total,
            speculative=speculative,
            collect_telemetry=collect_telemetry,
            inputs_embeds=inputs_embeds,
            rope_trig=rope_trig,
            rope_offset_delta=rope_offset_delta,
            fallback_counter=fallback_counter,
            session_drafter=session_drafter,
            session_id=session_id,
            allow_ff_jump=allow_ff_jump,
            allow_session_suffix=allow_session_suffix,
            prefix_profile=prefix_profile,
            spec_stats=spec_stats,
            suffix_cascade=suffix_cascade,
            suffix_max_draft_k=suffix_max_draft_k,
            suffix_min_match_len=suffix_min_match_len,
            cascade_hysteresis_k0=cascade_hysteresis_k0,
            max_pending_catchup=max_pending_catchup,
            suffix_excluded_ids=suffix_excluded_ids,
            mtp_exact_catchup=mtp_exact_catchup,
            ignore_eos=ignore_eos,
            repeat_penalty=repeat_penalty,
            abort_on_catastrophic_loop=abort_on_catastrophic_loop,
            enable_thinking=enable_thinking,
            deer_early_exit=deer_early_exit,
            deer_config=deer_config,
        ):
            if item is not None:
                final_item = item
        assert final_item is not None
        return final_item

    def _decode_wave_batched(
        self,
        wave_prompt_ids: list[list[int]],
        *,
        prefix_snap: HybridPrefixSnapshot | None,
        wave_suffix_ids: list[list[int]],
        grammars: list[GrammarHelper | None],
        schema_objs: list[dict[str, Any] | None],
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        slot_seeds: Sequence[int | None] | None = None,
        collect_telemetry: bool,
        compact_active: bool = True,
        fallback_counter: list[int] | None = None,
        ignore_eos: bool = False,
        repeat_penalty: bool = True,
        abort_on_catastrophic_loop: bool = True,
        ff_coalesce_max_tokens: int | None = None,
        ff_coalesce_token_budget: int | None = None,
        wave_stats: dict[str, int] | None = None,
    ) -> list[GenerationItem]:
        """Right-padded batched prefill + multi-token FF + active-row `lm_head` decode wave (`B >= 2`, zero pad leakage)."""
        sparse_holder: list[Any] = [None, None]
        try:
            return self._decode_wave_batched_impl(
                wave_prompt_ids,
                _sparse_holder=sparse_holder,
                prefix_snap=prefix_snap,
                wave_suffix_ids=wave_suffix_ids,
                grammars=grammars,
                schema_objs=schema_objs,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                slot_seeds=slot_seeds,
                collect_telemetry=collect_telemetry,
                compact_active=compact_active,
                fallback_counter=fallback_counter,
                ignore_eos=ignore_eos,
                repeat_penalty=repeat_penalty,
                abort_on_catastrophic_loop=abort_on_catastrophic_loop,
                ff_coalesce_max_tokens=ff_coalesce_max_tokens,
                ff_coalesce_token_budget=ff_coalesce_token_budget,
                wave_stats=wave_stats,
            )
        finally:
            if sparse_holder[0] is not None or sparse_holder[1] is not None:
                self._release_growing_sparse_cache(sparse_holder[0], sparse_holder[1])

    def _decode_wave_batched_impl(
        self,
        wave_prompt_ids: list[list[int]],
        *,
        _sparse_holder: list[Any],
        prefix_snap: HybridPrefixSnapshot | None,
        wave_suffix_ids: list[list[int]],
        grammars: list[GrammarHelper | None],
        schema_objs: list[dict[str, Any] | None],
        max_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        slot_seeds: Sequence[int | None] | None = None,
        collect_telemetry: bool,
        compact_active: bool = True,
        fallback_counter: list[int] | None = None,
        ignore_eos: bool = False,
        repeat_penalty: bool = True,
        abort_on_catastrophic_loop: bool = True,
        ff_coalesce_max_tokens: int | None = None,
        ff_coalesce_token_budget: int | None = None,
        wave_stats: dict[str, int] | None = None,
    ) -> list[GenerationItem]:
        """Right-padded batched prefill + multi-token FF + active-row `lm_head` decode wave (`B >= 2`, zero pad leakage)."""
        eff_ff_coalesce_max = resolve_static_ff_coalesce_max(ff_coalesce_max_tokens)
        eff_ff_coalesce_budget = resolve_static_ff_coalesce_budget(
            ff_coalesce_token_budget, batch_size=max(1, len(wave_prompt_ids))
        )
        eff_repeat_penalty = bool(repeat_penalty)
        eff_abort_loop = bool(abort_on_catastrophic_loop)
        b_sz = len(wave_prompt_ids)
        doc_ignore_eos = [
            bool(ignore_eos and grammars[i] is None and schema_objs[i] is None) for i in range(b_sz)
        ]
        det_wave = bool(getattr(self, "deterministic", False))
        rngs = [
            np.random.default_rng(int(slot_seeds[i]))
            if (slot_seeds is not None and slot_seeds[i] is not None)
            else (np.random.default_rng(i) if det_wave else None)
            for i in range(b_sz)
        ]
        pad_id = self.tokenizer.eos_token_id
        matchers = [g.new_matcher() if g is not None else None for g in grammars]
        ans_ids: list[list[int]] = [[] for _ in range(b_sz)]
        tels: list[list[dict[str, float]] | None] = [
            ([] if collect_telemetry else None) for _ in range(b_sz)
        ]
        done = [False] * b_sz
        hit_max = [False] * b_sz

        # Fold each slot's deterministic `upfront_ff` directly into its prefill suffix (saves 1 forward + 1 lm_head!)
        aug_sufs: list[list[int]] = []
        for i in range(b_sz):
            g = grammars[i]
            m = matchers[i]
            up_clean: list[int] = []
            hit_stop_up = False
            if g is not None and g.upfront_ff:
                for t in g.upfront_ff:
                    ti = int(t)
                    if ti in self.tokenizer.stop_token_ids:
                        hit_stop_up = True
                        break
                    up_clean.append(ti)
            if len(up_clean) >= max_tokens:
                ans_ids[i] = up_clean[:max_tokens]
                done[i] = True
                hit_max[i] = (
                    resolve_grammar_termination(
                        m,
                        emitted_len=len(up_clean),
                        max_tokens=max_tokens,
                        hit_eos=hit_stop_up,
                    )
                    != "stop"
                )
                aug_sufs.append(list(wave_suffix_ids[i]))
            elif hit_stop_up or (m is not None and m.is_stopped()):
                ans_ids[i] = up_clean
                done[i] = True
                hit_max[i] = (
                    resolve_grammar_termination(
                        m,
                        emitted_len=len(up_clean),
                        max_tokens=max_tokens,
                        hit_eos=hit_stop_up,
                    )
                    != "stop"
                )
                aug_sufs.append(list(wave_suffix_ids[i]))
            else:
                ans_ids[i] = list(up_clean)
                aug_sufs.append(list(wave_suffix_ids[i]) + up_clean)

        if all(done):
            return [
                self._finalize_item(
                    prompt_tokens=len(wave_prompt_ids[i]),
                    answer_ids=ans_ids[i],
                    reasoning_text=None,
                    hit_max_tokens=hit_max[i],
                    schema_obj=schema_objs[i],
                    telemetry=tels[i],
                )
                for i in range(b_sz)
            ]

        suf_lens = [len(s) for s in aug_sufs]
        min_suf = min(suf_lens)
        max_suf = max(suf_lens)
        any_ragged = any(sl < max_suf for sl in suf_lens)
        padded_suf = [s + [pad_id] * (max_suf - len(s)) for s in aug_sufs]

        lcp_len = len(prefix_snap.prefix_tokens) if prefix_snap is not None else 0
        est_ctx = lcp_len + max_suf + max_tokens + 64
        local_sparse_cap = max(256, max_suf + max_tokens + 64) if prefix_snap is not None else max(256, est_ctx)
        kv_alloc = max(256, min(512, est_ctx))
        use_kvi8 = self._resolve_kv_i8(b_sz, est_ctx)
        sketch_kw = self._kv_sketch_kwargs(b_sz)
        sp_pool_w, sp_cap_w, owned_sp_w = self._acquire_growing_sparse_pool(
            kv_mode=use_kvi8,
            batch_size=b_sz,
            capacity=local_sparse_cap,
        )
        _sparse_holder[1] = owned_sp_w
        sp_kw_w: dict[str, Any] = (
            {"sparse_pool": sp_pool_w, "sparse_capacity": sp_cap_w}
            if sp_pool_w is not None
            else {}
        )
        if prefix_snap is not None:
            if sketch_kw:
                sketch_kw["kv_sketch_profile"] = self.model._kv_sketch_rope_profile()
            cache = restore_hybrid_cache(
                prefix_snap,
                batch_size=b_sz,
                kv_step=kv_alloc,
                kv_i8=use_kvi8,
                gdn_state_mode=self._effective_gdn_state_mode(),
                **sketch_kw,
                **sp_kw_w,
            )
        else:
            cache = self._make_model_cache(
                kv_step=kv_alloc,
                kv_i8=use_kvi8,
                batch_size=b_sz,
                **sketch_kw,
                **sp_kw_w,
            )
        if sp_pool_w is not None:
            _sparse_holder[0] = cache

        # Right-padded suffixes stay contiguous with `LCP[-3:]` (`0` conv1d boundary corruption, `"causal"` SDPA!)
        if any_ragged:
            valid_2d = np.zeros((b_sz, max_suf, 1), dtype=np.float32)
            for i, sl in enumerate(suf_lens):
                valid_2d[i, :sl, 0] = 1.0
            valid_scale: mx.array | None = mx.array(valid_2d, dtype=mx.bfloat16)
            valid_lens_mx: mx.array | None = mx.array(suf_lens, dtype=mx.int32)
        else:
            valid_scale = None
            valid_lens_mx = None

        if max_suf <= 512:
            inp = mx.array(padded_suf, dtype=mx.int32)
            h = self.model.forward_hidden(
                inp,
                cache,
                valid_token_scale=valid_scale,
                valid_lengths=valid_lens_mx,
                attn_mask="causal",
                rope_trig=None,
            )
            if any_ragged:
                last_idx = mx.array([sl - 1 for sl in suf_lens], dtype=mx.int32)
                cur_h = mx.take_along_axis(h, last_idx[:, None, None], axis=1)[:, 0, :]
            else:
                cur_h = h[:, -1, :]
        else:
            # Chunked 512-token wave prefill bounds `S > 2048` peak intermediate RAM while capturing exact last-token `h[i]`.
            slot_cur_h: list[mx.array | None] = [None] * b_sz
            for c0 in range(0, max_suf, 512):
                c1 = min(max_suf, c0 + 512)
                inp_c = mx.array([row[c0:c1] for row in padded_suf], dtype=mx.int32)
                chunk_has_pad = any_ragged and (c1 > min_suf)
                v_scale_c = valid_scale[:, c0:c1, :] if (chunk_has_pad and valid_scale is not None) else None
                v_lens_c = (
                    mx.array([max(0, min(sl - c0, c1 - c0)) for sl in suf_lens], dtype=mx.int32)
                    if chunk_has_pad
                    else None
                )
                ch_h = self.model.forward_hidden(
                    inp_c,
                    cache,
                    valid_token_scale=v_scale_c,
                    valid_lengths=v_lens_c,
                    attn_mask="causal",
                    rope_trig=None,
                )
                mx.eval(ch_h)  # guard: allow-eval
                for i, sl in enumerate(suf_lens):
                    pos_i = max(0, sl - 1)
                    if c0 <= pos_i < c1:
                        slot_cur_h[i] = ch_h[i, pos_i - c0, :]
            cur_h = mx.stack([slot_cur_h[i] for i in range(b_sz)], axis=0)  # type: ignore[misc]

        true_pos = [lcp_len + sl for sl in suf_lens]
        kv_local_pos = list(suf_lens)
        kv_cursor = lcp_len + max_suf
        live_rows = list(range(b_sz))
        cur_h_rows = list(range(b_sz))
        cur_h_pos: dict[int, int] = {r: r for r in range(b_sz)}
        any_ragged_live = any_ragged
        suf_end_arr = (
            mx.array([lcp_len + suf_lens[w_i] for w_i in live_rows], dtype=mx.int32)[:, None, None, None]
            if any_ragged_live
            else None
        )
        pending_q: list[list[int]] = [[] for _ in range(b_sz)]
        wave_mask_fallbacks = 0
        wave_has_grammar = any(m is not None for m in matchers)
        use_static_varlen = bool(
            eff_ff_coalesce_max > 1
            and b_sz > 1
            and wave_has_grammar
            and can_use_static_varlen_for_cache(cache, model=self.model, any_ragged=any_ragged)
        )
        sparse_cap_w = static_cache_sparse_capacity(cache) if use_static_varlen else None
        if wave_stats is not None:
            wave_stats["static_ff_coalesce_max"] = int(eff_ff_coalesce_max)
        def _decode_tokens(tids: Sequence[int]) -> str:
            return self.tokenizer.decode(tids)

        for _step in range(max_tokens + 1):
            cur_b = len(live_rows)
            need_rows: list[int] = []
            for r in range(cur_b):
                w_i = live_rows[r]
                if done[w_i] or pending_q[w_i]:
                    continue
                m = matchers[w_i]
                if len(ans_ids[w_i]) >= max_tokens:
                    done[w_i] = True
                    hit_max[w_i] = (
                        resolve_grammar_termination(
                            m,
                            emitted_len=len(ans_ids[w_i]),
                            max_tokens=max_tokens,
                            hit_eos=False,
                        )
                        != "stop"
                    )
                    continue
                if m is not None and m.is_stopped():
                    done[w_i] = True
                    hit_max[w_i] = (
                        resolve_grammar_termination(
                            m,
                            emitted_len=len(ans_ids[w_i]),
                            max_tokens=max_tokens,
                            hit_eos=False,
                        )
                        != "stop"
                    )
                    continue
                need_rows.append(r)

            need_pos = [cur_h_pos[r] for r in need_rows]
            picked_tid_pos, picked_tel_pos, step_fb = self._select_tokens_from_hidden(
                cur_h,
                need_pos,
                len(cur_h_rows),
                matchers=[matchers[live_rows[r]] for r in cur_h_rows],
                grammars=[grammars[live_rows[r]] for r in cur_h_rows],
                recent_tokens_by_row=[ans_ids[live_rows[r]] for r in cur_h_rows],
                rngs=[rngs[live_rows[r]] for r in cur_h_rows],
                temperature=temperature,
                top_p=top_p,
                repeat_penalty=eff_repeat_penalty,
                collect_telemetry=collect_telemetry,
            )
            wave_mask_fallbacks += step_fb

            for r, pos_r in zip(need_rows, need_pos):
                w_i = live_rows[r]
                m = matchers[w_i]
                tid = picked_tid_pos[pos_r]
                tel = picked_tel_pos[pos_r]
                if tel is not None and tels[w_i] is not None:
                    tels[w_i].append(tel)  # type: ignore[union-attr]
                if (not doc_ignore_eos[w_i]) and tid in self.tokenizer.stop_token_ids:
                    done[w_i] = True
                    if m is not None:
                        hit_max[w_i] = (
                            resolve_grammar_termination(
                                m,
                                emitted_len=len(ans_ids[w_i]),
                                max_tokens=max_tokens,
                                hit_eos=True,
                            )
                            != "stop"
                        )
                    continue
                ans_ids[w_i].append(tid)

                if m is not None:
                    vsz_w = int(getattr(getattr(grammars[w_i], "ltok", None), "vocab_size", 0) or 0) or None
                    if not consume_tokens_non_poisoning(
                        m, [tid], allow_guard_fail_open=True, vocab_size=vsz_w
                    ):
                        done[w_i] = True
                        hit_max[w_i] = (
                            resolve_grammar_termination(
                                m,
                                emitted_len=len(ans_ids[w_i]),
                                max_tokens=max_tokens,
                                hit_eos=False,
                                consume_ok=False,
                            )
                            != "stop"
                        )
                        continue
                    if m.is_stopped():
                        done[w_i] = True
                        hit_max[w_i] = (
                            resolve_grammar_termination(
                                m,
                                emitted_len=len(ans_ids[w_i]),
                                max_tokens=max_tokens,
                                hit_eos=False,
                            )
                            != "stop"
                        )
                        continue
                    if len(ans_ids[w_i]) >= max_tokens:
                        done[w_i] = True
                        hit_max[w_i] = True
                        continue
                    ff_clean: list[int] = []
                    stopped_by_ff = False
                    for ft in m.compute_ff_tokens():
                        fti = int(ft)
                        if fti in self.tokenizer.stop_token_ids:
                            stopped_by_ff = True
                            break
                        if len(ans_ids[w_i]) + len(ff_clean) >= max_tokens:
                            break
                        ff_clean.append(fti)
                    ff_consume_ok = True
                    if ff_clean:
                        if consume_tokens_non_poisoning(
                            m, ff_clean, allow_guard_fail_open=True, vocab_size=vsz_w
                        ):
                            ans_ids[w_i].extend(ff_clean)
                        else:
                            ff_consume_ok = False
                            ff_clean = []
                    if stopped_by_ff or m.is_stopped():
                        done[w_i] = True
                        hit_max[w_i] = (
                            resolve_grammar_termination(
                                m,
                                emitted_len=len(ans_ids[w_i]),
                                max_tokens=max_tokens,
                                hit_eos=stopped_by_ff,
                                consume_ok=ff_consume_ok,
                            )
                            != "stop"
                        )
                        continue
                    if len(ans_ids[w_i]) >= max_tokens:
                        done[w_i] = True
                        hit_max[w_i] = True
                        continue
                    if (
                        eff_abort_loop
                        and len(ans_ids[w_i]) >= 24
                        and detect_catastrophic_token_loop(ans_ids[w_i], decode_fn=_decode_tokens) is not None
                    ):
                        done[w_i] = True
                        hit_max[w_i] = True
                        continue
                    pending_q[w_i] = [tid] + ff_clean
                else:
                    if len(ans_ids[w_i]) >= max_tokens:
                        done[w_i] = True
                        hit_max[w_i] = True
                        continue
                    if (
                        eff_abort_loop
                        and (not doc_ignore_eos[w_i])
                        and len(ans_ids[w_i]) >= 24
                        and detect_catastrophic_token_loop(ans_ids[w_i], decode_fn=_decode_tokens) is not None
                    ):
                        done[w_i] = True
                        hit_max[w_i] = True
                        continue
                    pending_q[w_i] = [tid]

            alive_r = [r for r, w_i in enumerate(live_rows) if not done[w_i]]
            if not alive_r:
                break

            if compact_active and cur_b >= 4 and len(alive_r) < cur_b:
                if len(alive_r) <= (cur_b * 5) // 8 or (cur_b - len(alive_r)) >= 4:
                    compact_hybrid_cache(cache, alive_r)
                    live_rows = [live_rows[r] for r in alive_r]
                    cur_b = len(live_rows)
                    alive_r = list(range(cur_b))
                    any_ragged_live = any(suf_lens[w_i] < max_suf for w_i in live_rows)
                    suf_end_arr = (
                        mx.array([lcp_len + suf_lens[w_i] for w_i in live_rows], dtype=mx.int32)[:, None, None, None]
                        if any_ragged_live
                        else None
                    )

            if use_static_varlen:
                q_lens_act = [len(pending_q[live_rows[r]]) for r in alive_r]
                row_caps_act = (
                    [sparse_cap_w - kv_local_pos[live_rows[r]] for r in alive_r]
                    if sparse_cap_w is not None
                    else None
                )
                step_lens = plan_static_varlen_step(
                    q_lens_act,
                    max_tokens_per_row=eff_ff_coalesce_max,
                    token_budget=eff_ff_coalesce_budget,
                    row_rem_caps=row_caps_act,
                )
                flat_toks: list[int] = []
                for pos_a, r in enumerate(alive_r):
                    w_i = live_rows[r]
                    lr = step_lens[pos_a]
                    flat_toks.extend(pending_q[w_i][:lr])
                    del pending_q[w_i][:lr]
                kv_ends_live = [kv_local_pos[w_i] for w_i in live_rows]
                rope_starts_act = [true_pos[live_rows[r]] for r in alive_r]
                cur_h = forward_hidden_static_varlen(
                    self.model,
                    cache,
                    flat_toks,
                    active_rows=alive_r,
                    step_lens=step_lens,
                    kv_local_ends=kv_ends_live,
                    rope_start_positions=rope_starts_act,
                    cur_b=cur_b,
                )
                cur_h_rows = list(alive_r)
                cur_h_pos = {r: pos_a for pos_a, r in enumerate(alive_r)}
                if wave_stats is not None:
                    wave_stats["llm_steps"] = wave_stats.get("llm_steps", 0) + 1
                    wave_stats["static_varlen_steps"] = wave_stats.get("static_varlen_steps", 0) + 1
                    wave_stats["ff_coalesced_tokens"] = wave_stats.get("ff_coalesced_tokens", 0) + sum(
                        lr - 1 for lr in step_lens
                    )
                for pos_a, r in enumerate(alive_r):
                    w_i = live_rows[r]
                    lr = step_lens[pos_a]
                    kv_local_pos[w_i] += lr
                    true_pos[w_i] += lr
            else:
                # Advance `step_w >= 1` common queued tokens across all alive slots in a single forward pass!
                step_w = min(len(pending_q[live_rows[r]]) for r in alive_r)
                step_rows: list[list[int]] = []
                for r in range(cur_b):
                    w_i = live_rows[r]
                    if done[w_i]:
                        step_rows.append([pad_id] * step_w)
                    else:
                        step_rows.append(pending_q[w_i][:step_w])
                        del pending_q[w_i][:step_w]

                step_inp = mx.array(step_rows, dtype=mx.int32)
                kv_prev = kv_cursor
                kv_now = kv_prev + step_w
                kv_cursor = kv_now

                has_ragged_qcache = any(
                    isinstance(c, GrowingKVCache) and c._qcache is not None and c._qcache.row_ends is not None
                    for c in cache
                )
                step_valid_lens: mx.array | None = None
                if has_ragged_qcache:
                    p_mat = np.array([true_pos[w_i] for w_i in live_rows], dtype=np.int32)[:, None] + np.arange(step_w, dtype=np.int32)[None, :]
                    r_trig_s: tuple[mx.array, mx.array] | None = self.model.precompute_rope_trig(mx.array(p_mat, dtype=mx.int32))
                    d_mask_s: str | mx.array = "causal"
                    if len(alive_r) < cur_b:
                        step_valid_lens = mx.array(
                            [0 if done[live_rows[r]] else step_w for r in range(cur_b)],
                            dtype=mx.int32,
                        )
                elif any_ragged_live:
                    assert suf_end_arr is not None
                    p_mat = np.array([true_pos[w_i] for w_i in live_rows], dtype=np.int32)[:, None] + np.arange(step_w, dtype=np.int32)[None, :]
                    r_trig_s = self.model.precompute_rope_trig(mx.array(p_mat, dtype=mx.int32))
                    k_pos = mx.arange(kv_now, dtype=mx.int32)[None, None, None, :]
                    in_pad = (k_pos >= suf_end_arr) & (k_pos < (lcp_len + max_suf))
                    if step_w == 1:
                        allow = ~in_pad
                    else:
                        q_kv = mx.arange(step_w, dtype=mx.int32)[None, None, :, None] + kv_prev
                        allow = (~in_pad) & (k_pos <= q_kv)
                    d_mask_s = mx.where(
                        allow, mx.array(0.0, dtype=mx.bfloat16), mx.array(-float("inf"), dtype=mx.bfloat16)
                    )
                else:
                    r_trig_s = None
                    d_mask_s = "causal"

                v_scale_s = (
                    mx.array([[[0.0] if done[live_rows[r]] else [1.0]] * step_w for r in range(cur_b)], dtype=mx.bfloat16)
                    if len(alive_r) < cur_b
                    else None
                )
                sh = self.model.forward_hidden(
                    step_inp,
                    cache,
                    valid_token_scale=v_scale_s,
                    valid_lengths=step_valid_lens,
                    attn_mask=d_mask_s,
                    rope_trig=r_trig_s,
                )
                cur_h = sh[:, -1, :]
                cur_h_rows = list(range(cur_b))
                cur_h_pos = {r: r for r in range(cur_b)}
                if wave_stats is not None:
                    wave_stats["llm_steps"] = wave_stats.get("llm_steps", 0) + 1
                    wave_stats["ff_coalesced_tokens"] = wave_stats.get("ff_coalesced_tokens", 0) + (
                        len(alive_r) * (step_w - 1)
                    )
                for w_i in live_rows:
                    if not done[w_i]:
                        true_pos[w_i] += step_w

        if fallback_counter is not None:
            fallback_counter[0] += wave_mask_fallbacks

        return [
            self._finalize_item(
                prompt_tokens=len(wave_prompt_ids[i]),
                answer_ids=ans_ids[i],
                reasoning_text=None,
                hit_max_tokens=hit_max[i],
                schema_obj=schema_objs[i],
                telemetry=tels[i],
                ignore_eos=doc_ignore_eos[i],
            )
            for i in range(b_sz)
        ]

    def generate_batch(
        self,
        prompts: Sequence[PromptInput],
        *,
        use_chat_template: bool = True,
        fim_suffix: str | None = None,
        images: Sequence[Any] | None = None,
        system_prompt: str | None = None,
        json_schema: str | Mapping[str, Any] | None = None,
        json_schemas: Sequence[str | Mapping[str, Any] | None] | None = None,
        per_doc_grammars: Sequence[str | Mapping[str, Any] | GrammarHelper | None] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        batch_size: int | None = None,
        mode: str | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = None,
        unordered_object_keys: bool = False,
        enable_thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        allow_short_thinking_budget: bool = False,
        auto_answer_reserve: bool = True,
        reasoning_prefix_field: str | None = None,
        collect_telemetry: bool = False,
        compact_active: bool = True,
        max_pad_ratio: float | None = 1.8,
        max_wave_tokens: int | None = None,
        rolling: bool | str = "auto",
        use_proud_adapter: bool = True,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
        ignore_eos: bool = False,
        repeat_penalty: bool = True,
        abort_on_catastrophic_loop: bool = True,
        deer_early_exit: bool = False,
        deer_config: DEERConfig | None = None,
        budget_closure: bool = False,
        **_ignored_kwargs: Any,
    ) -> GenerationBatchResult:
        """Generate structured or free-text completions over a batch of prompts with LCP hybrid caching."""
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if not isinstance(deer_early_exit, bool):
            raise ValueError(f"deer_early_exit must be a bool, got {deer_early_exit!r}")
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        _normalize_suffix_cascade(suffix_cascade)
        eff_max_tokens = _require_non_bool_int(max_tokens, "max_tokens")
        if suffix_max_draft_k is not None:
            _require_non_bool_int(suffix_max_draft_k, "suffix_max_draft_k")
        if suffix_min_match_len is not None:
            _require_non_bool_int(suffix_min_match_len, "suffix_min_match_len")
        _require_non_bool_int(cascade_hysteresis_k0, "cascade_hysteresis_k0")
        _require_non_bool_int(max_pending_catchup, "max_pending_catchup")
        if deer_config is not None and not isinstance(deer_config, DEERConfig):
            raise TypeError(f"deer_config must be a DEERConfig or None; got {type(deer_config).__name__}")
        if fim_suffix is not None:
            if not isinstance(fim_suffix, str):
                raise ValueError("suffix must be a string")
            use_chat_template = False
        if not use_chat_template:
            if images is not None or system_prompt or not all(isinstance(p, str) for p in prompts):
                raise ValueError("Raw completions require plain text prompts")
            enable_thinking = False
            thinking_budget_tokens = 0
        n_docs = len(prompts)
        if per_doc_grammars is not None and len(per_doc_grammars) != n_docs:
            raise ValueError(f"per_doc_grammars len {len(per_doc_grammars)} != prompts len {n_docs}")
        if per_doc_grammars is None and json_schemas is not None and len(json_schemas) != n_docs:
            raise ValueError(f"json_schemas len {len(json_schemas)} != prompts len {n_docs}")
        if images is not None and len(images) != n_docs:
            raise ValueError(f"images len {len(images)} != prompts len {n_docs}")

        if not prompts:
            with self._engine_lock(), self._no_active_stream_scope("generate_batch"):
                return GenerationBatchResult(
                    items=[],
                    stats={
                        "docs": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "prefix_reused_tokens": 0,
                        "prefix_cache_hit": False,
                        "mask_fallbacks": 0,
                        "elapsed_sec": 0.0,
                    },
                )

        t0 = time.perf_counter()
        eff_think = self.default_enable_thinking if enable_thinking is None else bool(enable_thinking)
        has_any_grammar = (
            bool(reasoning_prefix_field)
            or (per_doc_grammars is not None and any(g is not None for g in per_doc_grammars))
            or (json_schemas is not None and any(s is not None for s in json_schemas))
            or (per_doc_grammars is None and json_schemas is None and json_schema is not None)
        )
        is_batched_free_text = (
            not has_any_grammar
            and n_docs > 1
            and (batch_size is None or int(batch_size) > 1)
        )
        explicit_zero_free_text = (
            not has_any_grammar
            and thinking_budget_tokens is not None
            and int(thinking_budget_tokens) == 0
        )
        eff_budget, bound_answer_to_total = _resolve_qwen3_thinking_budget(
            max_tokens=int(max_tokens),
            enable_thinking=eff_think,
            thinking_budget_tokens=thinking_budget_tokens,
            default_thinking_budget=self.default_thinking_budget,
            allow_short_thinking_budget=allow_short_thinking_budget,
            auto_answer_reserve=auto_answer_reserve,
            allow_unbudgeted_single_pass=bool(eff_think and (is_batched_free_text or explicit_zero_free_text)),
        )
        use_two_phase = eff_budget > 0
        prompt_enable_thinking = bool(eff_think or use_two_phase)

        norm_images: list[list[Any]] | None = None
        if images is not None:

            def _norm_item_images(raw: Any) -> list[Any]:
                if raw is None:
                    return []
                if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, np.ndarray)):
                    return list(raw)
                return [raw]

            norm_images = [_norm_item_images(x) for x in images]

        extra_stats: dict[str, Any] = {}
        if bound_answer_to_total:
            extra_stats["auto_answer_reserve"] = True
            extra_stats["thinking_budget"] = eff_budget
        with self._engine_lock(), self._no_active_stream_scope("generate_batch"), self._batch_preexisting_scope(), self._proud_batch_scope(
            enable_thinking=bool(eff_think or use_two_phase),
            use_proud_adapter=bool(use_proud_adapter),
        ):
            budget_max_tokens: int | None = (
                (max(1, eff_max_tokens - eff_budget) if (eff_budget > 0 and bound_answer_to_total) else eff_max_tokens)
                if budget_closure
                else None
            )
            gh_opt_kw: dict[str, Any] = {}
            if unordered_object_keys:
                gh_opt_kw["unordered_object_keys"] = True
            if budget_max_tokens is not None:
                gh_opt_kw["max_tokens"] = budget_max_tokens
            grammars: list[GrammarHelper | None] = []
            schema_objs: list[dict[str, Any] | None] = []
            if per_doc_grammars is not None:
                for g_spec in per_doc_grammars:
                    if g_spec is None:
                        grammars.append(None)
                        schema_objs.append(None)
                    elif isinstance(g_spec, GrammarHelper):
                        grammars.append(g_spec)
                        schema_objs.append(g_spec.schema_obj)
                    else:
                        gh = (
                            self._get_grammar_helper(g_spec, whitespace_flexible, **gh_opt_kw)
                            if gh_opt_kw
                            else self._get_grammar_helper(g_spec, whitespace_flexible)
                        )
                        grammars.append(gh)
                        schema_objs.append(gh.schema_obj)
            else:
                per_item_schemas: list[str | Mapping[str, Any] | None] = (
                    list(json_schemas) if json_schemas is not None else [json_schema] * n_docs
                )
                for sch in per_item_schemas:
                    if sch is None:
                        grammars.append(None)
                        schema_objs.append(None)
                    else:
                        eff_sch = (
                            inject_reasoning_prefix_property(sch, field_name=reasoning_prefix_field)
                            if reasoning_prefix_field
                            else sch
                        )
                        gh = (
                            self._get_grammar_helper(eff_sch, whitespace_flexible, **gh_opt_kw)
                            if gh_opt_kw
                            else self._get_grammar_helper(eff_sch, whitespace_flexible)
                        )
                        grammars.append(gh)
                        schema_objs.append(gh.schema_obj)
            det_batch = bool(getattr(self, "deterministic", False))
            eff_batch_seed: int | None = 0 if (det_batch and seed is None) else seed
            eff_batch_pchunk: int = int(getattr(self, "_explicit_prefill_chunk_size", None) or 512)
            base_wave_bs = int(batch_size) if batch_size is not None else min(n_docs, self.default_max_b_slots)
            eff_wave_bs = (
                max(1, base_wave_bs)
                if det_batch
                else self._memory_governor.adapt(
                    max(1, base_wave_bs),
                    base_cache_limit_mb=self._mlx_cache_limit_mb,
                    apply_mlx=True,
                ).b_slots
            )
            results: list[GenerationItem | None] = [None] * n_docs
            max_lcp_seen = 0
            fb_counter = [0]
            eff_repeat_penalty = bool(repeat_penalty)
            eff_abort_loop = bool(abort_on_catastrophic_loop)
            cascade_kw: dict[str, Any] = {
                "suffix_cascade": suffix_cascade,
                "suffix_max_draft_k": suffix_max_draft_k,
                "suffix_min_match_len": suffix_min_match_len,
                "cascade_hysteresis_k0": cascade_hysteresis_k0,
                "max_pending_catchup": max_pending_catchup,
                "suffix_excluded_ids": suffix_excluded_ids,
                "mtp_exact_catchup": bool(mtp_exact_catchup),
                "ignore_eos": bool(ignore_eos),
                "repeat_penalty": eff_repeat_penalty,
                "abort_on_catastrophic_loop": eff_abort_loop,
                "enable_thinking": bool(prompt_enable_thinking),
                "deer_early_exit": bool(deer_early_exit and (n_docs == 1 or eff_wave_bs <= 1)),
                "deer_config": deer_config,
            }

            if norm_images is not None:
                if n_docs == 1 or eff_wave_bs <= 1 or use_two_phase:
                    for idx in range(n_docs):
                        seed_i = (int(eff_batch_seed) + idx) if eff_batch_seed is not None else None
                        item_req_stats: dict[str, Any] = {}
                        if norm_images[idx]:
                            p_ids, inp_emb, r_trig, r_delta = self._prepare_multimodal_prefill(
                                prompts[idx],
                                norm_images[idx],
                                system_prompt=system_prompt,
                                enable_thinking=prompt_enable_thinking,
                            )
                            item_i = self._decode_single(
                                p_ids,
                                prefix_snap=None,
                                suffix_ids=[],
                                gram=grammars[idx],
                                schema_obj=schema_objs[idx],
                                max_tokens=int(max_tokens),
                                temperature=float(temperature),
                                top_p=float(top_p),
                                seed=seed_i,
                                thinking_budget=eff_budget,
                                bound_answer_to_total=bound_answer_to_total,
                                speculative=speculative,
                                collect_telemetry=collect_telemetry,
                                inputs_embeds=inp_emb,
                                rope_trig=r_trig,
                                rope_offset_delta=r_delta,
                                fallback_counter=fb_counter,
                                session_drafter=(session_drafter if n_docs == 1 else None),
                                session_id=(session_id if n_docs == 1 else None),
                                allow_ff_jump=bool(allow_ff_jump),
                                allow_session_suffix=(n_docs == 1),
                                spec_stats=item_req_stats,
                                **cascade_kw,
                            )
                            item_i.cache_read_input_tokens = int(item_req_stats.get("cache_read_input_tokens", 0) or 0)
                            if n_docs == 1:
                                extra_stats.update(item_req_stats)
                            results[idx] = item_i
                        else:
                            enc_i = self.tokenizer.encode_chat(
                                prompts[idx],
                                system_prompt=system_prompt,
                                enable_thinking=prompt_enable_thinking,
                            )
                            item_i = self._decode_single(
                                enc_i,
                                prefix_snap=None,
                                suffix_ids=enc_i,
                                gram=grammars[idx],
                                schema_obj=schema_objs[idx],
                                max_tokens=int(max_tokens),
                                temperature=float(temperature),
                                top_p=float(top_p),
                                seed=seed_i,
                                thinking_budget=eff_budget,
                                bound_answer_to_total=bound_answer_to_total,
                                speculative=speculative,
                                collect_telemetry=collect_telemetry,
                                fallback_counter=fb_counter,
                                session_drafter=(session_drafter if n_docs == 1 else None),
                                session_id=(session_id if n_docs == 1 else None),
                                allow_ff_jump=bool(allow_ff_jump),
                                allow_session_suffix=(n_docs == 1),
                                spec_stats=item_req_stats,
                                **cascade_kw,
                            )
                            item_i.cache_read_input_tokens = int(item_req_stats.get("cache_read_input_tokens", 0) or 0)
                            if n_docs == 1:
                                extra_stats.update(item_req_stats)
                            results[idx] = item_i
                else:
                    has_any_images = any(bool(xs) for xs in norm_images)
                    vis = self._ensure_vision_model() if has_any_images else None
                    img_pad_id, vis_start_id, vis_end_id, user_hdr_ids, nl_ids = self._mm_special_ids()
                    if img_pad_id is None:
                        raise ValueError("Tokenizer is missing `<|image_pad|>` token required for multimodal prompts")

                    def _mm_prompt_builder(item_idx: int, vis_counts: list[int]) -> tuple[list[int], list[tuple[int, int]]]:
                        return self._expand_multimodal_prompt_ids(
                            prompts[item_idx],
                            vis_counts,
                            system_prompt=system_prompt,
                            enable_thinking=prompt_enable_thinking,
                            img_pad_id=int(img_pad_id),
                            vis_start_id=vis_start_id,
                            vis_end_id=vis_end_id,
                            user_hdr_ids=user_hdr_ids,
                            nl_ids=nl_ids,
                        )

                    old_to_new = self.model.vocab_remap.old_to_new if self.model.vocab_remap is not None else None
                    mm_items, extra_stats = batched_multimodal_generate(
                        lm=self.model,
                        vision_model=vis,
                        tokenizer=self.tokenizer,
                        images_per_item=norm_images,
                        prompt_builder=_mm_prompt_builder,
                        image_token_id=int(img_pad_id),
                        new_to_old=self._new_to_old,
                        old_to_new=old_to_new,
                        grammars=grammars,
                        max_tokens=int(max_tokens),
                        temperature=float(temperature),
                        top_p=float(top_p),
                        slot_seeds=[(int(eff_batch_seed) + i) if eff_batch_seed is not None else None for i in range(n_docs)],
                        repeat_penalty=eff_repeat_penalty,
                        collect_telemetry=collect_telemetry,
                        batch_size=eff_wave_bs,
                        kv_step=512,
                        kv_i8_resolver=self._resolve_kv_i8,
                        gdn_state_mode=self._effective_gdn_state_mode(),
                        compact_active=compact_active,
                        max_pad_ratio=max_pad_ratio,
                        max_wave_tokens=max_wave_tokens,
                        stop_ids=(
                            frozenset()
                            if (ignore_eos and any(g is None and s is None for g, s in zip(grammars, schema_objs)))
                            else self.tokenizer.stop_token_ids
                        ),
                        pad_token_id=self.tokenizer.eos_token_id,
                        prefill_chunk_size=eff_batch_pchunk,
                        deterministic=det_batch,
                    )
                    for idx, mm_res in enumerate(mm_items):
                        results[idx] = self._finalize_item(
                            prompt_tokens=mm_res.prompt_tokens,
                            answer_ids=mm_res.generated_ids,
                            reasoning_text=None,
                            hit_max_tokens=mm_res.hit_max_tokens,
                            schema_obj=schema_objs[idx],
                            telemetry=mm_res.telemetry,
                            ignore_eos=bool(ignore_eos and grammars[idx] is None and schema_objs[idx] is None),
                        )
            else:
                if fim_suffix is not None:
                    encoded = [self.tokenizer.encode_infill(p, fim_suffix) for p in prompts]
                elif not use_chat_template:
                    encoded = [self.tokenizer.encode(p) for p in prompts]
                else:
                    encoded = [
                        self.tokenizer.encode_chat(
                            p, system_prompt=system_prompt, enable_thinking=prompt_enable_thinking
                        )
                        for p in prompts
                    ]

                sys_prefix_ids: list[int] = (
                    self.tokenizer.encode(
                        f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n",
                        add_special_tokens=False,
                    )
                    if system_prompt and all(isinstance(p, str) for p in prompts)
                    else []
                )

                min_roll_docs = 2 if rolling is True else 16
                roll_b = (
                    min(eff_wave_bs, 32)
                    if (not self._is_low_ram and batch_size is None)
                    else eff_wave_bs
                )
                roll_req = rolling is True or (
                    isinstance(rolling, str)
                    and rolling.strip().lower() == "auto"
                    and _ENABLE_ROLLING_AUTO
                    and self._rolling_auto_host
                    and roll_b >= _ROLLING_AUTO_MIN_B
                )
                max_roll_pf = max((len(e) for e in encoded), default=0)
                eff_roll_cap = max(128, max_roll_pf + int(max_tokens) + 16)
                # Rolling slots hold BF16 KV only. When `B_slots x Cap` crosses the KV-pressure cutoff, shrink
                # `B_slots` until BF16 fits instead of silently dropping to static waves (recorded below).
                roll_b_requested = roll_b
                if roll_req and roll_b >= 2 and self._resolve_kv_i8(roll_b, eff_roll_cap) != "bf16":
                    while roll_b > 2 and self._resolve_kv_i8(roll_b, eff_roll_cap) != "bf16":
                        roll_b -= 1
                if roll_req and rolling is not True and (
                    not _ROLLING_AUTO_MIN_B <= roll_b <= _ROLLING_AUTO_MAX_B or n_docs < min_roll_docs
                ):
                    roll_req, roll_b = False, roll_b_requested  # `auto` stays inside the measured region
                can_roll = (
                    roll_req
                    and n_docs >= min_roll_docs
                    and roll_b >= 2
                    and not use_two_phase
                    and eff_repeat_penalty
                    and eff_abort_loop
                    and self._resolve_kv_i8(roll_b, eff_roll_cap) == "bf16"
                )
                if n_docs == 1 or eff_wave_bs <= 1 or use_two_phase:
                    extra_stats["decode_path"] = "sequential"
                elif can_roll:
                    extra_stats["decode_path"] = "rolling" if roll_b == roll_b_requested else "rolling_b_reduced_for_kv"
                    extra_stats["rolling_b_slots"] = roll_b
                elif roll_req:
                    extra_stats["decode_path"] = "static_fallback"
                else:
                    extra_stats["decode_path"] = "static"

                if n_docs == 1 or eff_wave_bs <= 1 or use_two_phase:
                    eff_disk = (
                        getattr(self.prefix_tree, "disk_store", None)
                        if self.prefix_tree is not None
                        else None
                    ) or getattr(self, "prefix_disk_store", None)
                    b1_snap: HybridPrefixSnapshot | None = None
                    b1_snap_reused = 0
                    prefer_tree_over_sys_snap = bool(
                        self.prefix_tree is not None
                        and eff_disk is not None
                        and any(len(enc) - 1 >= self.prefix_tree.chunk_tokens for enc in encoded)
                        and (n_docs == 1 or len(sys_prefix_ids) < self.prefix_tree.chunk_tokens)
                    )
                    if (
                        not prefer_tree_over_sys_snap
                        and (self.max_prefix_cache_entries > 0 or self.prefix_tree is not None)
                        and len(sys_prefix_ids) >= 32
                        and all(len(enc) > len(sys_prefix_ids) and enc[: len(sys_prefix_ids)] == sys_prefix_ids for enc in encoded)
                    ):
                        b1_req_stats: dict[str, Any] = {}
                        b1_snap = self._lookup_or_build_prefix(
                            sys_prefix_ids,
                            sightings=n_docs,
                            request_stats=b1_req_stats,
                            session_id=(session_id if n_docs == 1 else None),
                        )
                        b1_snap_reused = int(b1_req_stats.get("cache_read_input_tokens", 0) or 0)
                        max_lcp_seen = len(sys_prefix_ids)
                    for idx in range(n_docs):
                        suf_i = encoded[idx][len(sys_prefix_ids) :] if b1_snap is not None else encoded[idx]
                        item_req_stats = {}
                        item_i = self._decode_single(
                            encoded[idx],
                            # Cache full chunks on the first keystroke. Keep normal disk admission.
                            prefix_profile="interactive" if not use_chat_template and n_docs == 1 else "auto",
                            prefix_snap=b1_snap,
                            suffix_ids=suf_i,
                            gram=grammars[idx],
                            schema_obj=schema_objs[idx],
                            max_tokens=int(max_tokens),
                            temperature=float(temperature),
                            top_p=float(top_p),
                            seed=(int(seed) + idx if seed is not None else None),
                            thinking_budget=eff_budget,
                            bound_answer_to_total=bound_answer_to_total,
                            speculative=speculative,
                            collect_telemetry=collect_telemetry,
                            fallback_counter=fb_counter,
                            session_drafter=(session_drafter if n_docs == 1 else None),
                            session_id=(session_id if n_docs == 1 else None),
                            allow_ff_jump=bool(allow_ff_jump),
                            allow_session_suffix=(n_docs == 1),
                            spec_stats=item_req_stats,
                            **cascade_kw,
                        )
                        reused_i = (
                            b1_snap_reused
                            if b1_snap is not None
                            else int(item_req_stats.get("cache_read_input_tokens", 0) or 0)
                        )
                        item_i.cache_read_input_tokens = reused_i
                        if n_docs == 1:
                            extra_stats.update(item_req_stats)
                        results[idx] = item_i
                elif can_roll:
                    ptree = self.prefix_tree
                    ct = ptree.chunk_tokens if ptree is not None else 0
                    roll_lcp_ids, _ = split_lcp_ids(encoded, min_lcp=32)
                    roll_pfx_ids = (
                        roll_lcp_ids if len(roll_lcp_ids) >= len(sys_prefix_ids) else sys_prefix_ids
                    )
                    roll_pfx_cache: list[DeltaSlotCache | GrowingKVCache] | None = None
                    roll_pfx_len = 0
                    roll_snap_reused = 0
                    if (
                        (self.max_prefix_cache_entries > 0 or ptree is not None)
                        and len(roll_pfx_ids) >= 32
                        and any(
                            len(enc) > len(roll_pfx_ids) and enc[: len(roll_pfx_ids)] == roll_pfx_ids
                            for enc in encoded
                        )
                    ):
                        roll_snap_stats: dict[str, Any] = {}
                        roll_snap = self._lookup_or_build_prefix(
                            roll_pfx_ids, sightings=n_docs, request_stats=roll_snap_stats
                        )
                        if roll_snap is not None:
                            roll_pfx_len = len(roll_pfx_ids)
                            roll_snap_reused = int(roll_snap_stats.get("cache_read_input_tokens", 0) or 0)
                            max_lcp_seen = max(max_lcp_seen, roll_pfx_len)
                            roll_pfx_cache = restore_hybrid_cache(
                                roll_snap,
                                batch_size=1,
                                kv_step=eff_roll_cap,
                                kv_i8="bf16",
                                gdn_state_mode=self._effective_gdn_state_mode(),
                            )

                    # Pre-publish multi-chunk prefixes shared by sub-groups (>= 2 docs) beyond `roll_pfx_len`
                    # so rolling admission reuses `PrefixTree` branches even when batches mix distinct templates.
                    if ptree is not None and ct > 0:
                        chunk_groups: dict[tuple[int, ...], list[list[int]]] = {}
                        for enc in encoded:
                            if len(enc) > ct:
                                chunk_groups.setdefault(tuple(enc[:ct]), []).append(enc)
                        has_snap_grp = getattr(ptree, "has_snapshot", None)
                        for grp_encs in chunk_groups.values():
                            if len(grp_encs) < 2:
                                continue
                            grp_lcp, _ = split_lcp_ids(grp_encs, min_lcp=ct)
                            grp_full_len = (len(grp_lcp) // ct) * ct
                            if grp_full_len > roll_pfx_len:
                                if callable(has_snap_grp):
                                    grp_tip_key = ROOT_KEY
                                    for d_idx in range(grp_full_len // ct):
                                        grp_tip_key = chain_key(
                                            grp_tip_key, grp_lcp[d_idx * ct : (d_idx + 1) * ct]
                                        )
                                    if has_snap_grp(grp_tip_key):
                                        continue
                                _, _ = self._restore_from_tree_and_advance_chunks(
                                    grp_lcp,
                                    kv_alloc=max(ct, grp_full_len),
                                    use_kvi8="bf16",
                                    limit=grp_full_len,
                                    sightings=len(grp_encs),
                                )

                    eff_host_ram = int(getattr(self, "_host_ram_bytes", 0) or 0) or host_phys_memory_bytes(
                        default=24 * (1 << 30)
                    )
                    eff_leaf_hr = (
                        None
                        if getattr(self, "deterministic", False)
                        else estimate_uma_headroom_bytes()
                    )
                    leaf_max_entries, leaf_max_bytes = _recommended_tree_leaf_cache_limits(
                        eff_host_ram, uma_headroom_bytes=eff_leaf_hr
                    )
                    tree_cache_by_leaf = _BoundedTreeLeafCache(
                        max_entries=leaf_max_entries,
                        max_bytes=leaf_max_bytes,
                    )
                    roll_reused_by_doc: list[int] = [0] * n_docs

                    def _materialize_tree_match(match: Any) -> list[DeltaSlotCache | GrowingKVCache]:
                        tc = self._make_model_cache(
                            kv_step=max(1, int(match.reused_tokens)), kv_i8="bf16"
                        )
                        g_i = 0
                        k_i = 0
                        for entry in tc:
                            if isinstance(entry, DeltaSlotCache):
                                snap_item = match.snapshot[g_i]
                                entry.conv_state = snap_item[0]
                                if len(snap_item) == 4:
                                    _, codes, scales, ef = snap_item
                                    entry.rec_state = (
                                        dequantize_gdn_state_ef4(codes, scales, ef, dtype=mx.float32)
                                        if codes is not None
                                        else None
                                    )
                                elif len(snap_item) == 3:
                                    _, codes, scales = snap_item
                                    entry.rec_state = (
                                        dequantize_gdn_state_block32(codes, scales, out_dtype=mx.float32)
                                        if codes is not None
                                        else None
                                    )
                                else:
                                    _, rec_raw = snap_item
                                    entry.rec_state = (
                                        rec_raw
                                        if (rec_raw is None or rec_raw.dtype == mx.float32)
                                        else rec_raw.astype(mx.float32)
                                    )
                                g_i += 1
                            elif isinstance(entry, GrowingKVCache):
                                entry.append_chunk_payloads([ch[k_i] for ch in match.chunks])
                                k_i += 1
                        return tc

                    def _roll_prefix_restore(
                        full_ids: Sequence[int],
                        rcache: RollingHybridCache,
                        slot_id: int,
                        *,
                        doc_idx: int | None = None,
                    ) -> int:
                        nonlocal max_lcp_seen
                        pre_keys = getattr(self, "_batch_pre_chunk_keys", None)
                        max_prompt_cap = (
                            len(encoded[doc_idx])
                            if doc_idx is not None and 0 <= doc_idx < n_docs
                            else len(full_ids)
                        )
                        if ptree is not None and ct > 0 and len(full_ids) - 1 >= ct:
                            ds = ptree.disk_store
                            limit_i = len(full_ids) - 1
                            has_snap_fn = getattr(ptree, "has_snapshot", None)
                            # Pre-match lookup against in-pass LRU cache BEFORE triggering SSD restores.
                            if len(tree_cache_by_leaf) > 0:
                                max_chunks = limit_i // ct
                                cand_keys: list[str] = []
                                ck = ROOT_KEY
                                for d_idx in range(max_chunks):
                                    ck = chain_key(ck, full_ids[d_idx * ct : (d_idx + 1) * ct])
                                    cand_keys.append(ck)
                                for hit_idx in range(max_chunks - 1, -1, -1):
                                    cached_reused = (hit_idx + 1) * ct
                                    if cached_reused <= roll_pfx_len:
                                        break
                                    cand_key = cand_keys[hit_idx]
                                    if cand_key not in tree_cache_by_leaf:
                                        continue
                                    meta_peek = tree_cache_by_leaf.peek_tokens_and_keys(cand_key)
                                    if meta_peek is None:
                                        continue
                                    cached_toks, cached_keys = meta_peek
                                    if tuple(int(t) for t in full_ids[:cached_reused]) != cached_toks:
                                        continue
                                    # Verify no deeper snapshot exists in `ptree` (metadata-only, 0 SSD reads).
                                    if callable(has_snap_fn):
                                        if not has_snap_fn(cand_key):
                                            tree_cache_by_leaf.pop(cand_key)
                                            continue
                                        if any(
                                            has_snap_fn(cand_keys[d_i])
                                            for d_i in range(max_chunks - 1, hit_idx, -1)
                                        ):
                                            break
                                    elif hit_idx < max_chunks - 1:
                                        break
                                    hit_item = tree_cache_by_leaf.get(cand_key)
                                    if hit_item is not None:
                                        tree_c, _, hit_keys = hit_item
                                        cached_match = PrefixMatch(
                                            keys=hit_keys,
                                            reused_tokens=cached_reused,
                                            disk_tokens=0,
                                        )
                                        ptree.record(cached_match, restored=True)
                                        max_lcp_seen = max(max_lcp_seen, cached_reused)
                                        restored_n = rcache.restore_slot_from_hybrid_cache(slot_id, tree_c)
                                        eff_reused = min(
                                            ptree.preexisting_reused_tokens(cached_match, pre_keys),
                                            max_prompt_cap,
                                        )
                                        if doc_idx is not None and 0 <= doc_idx < n_docs:
                                            roll_reused_by_doc[doc_idx] = eff_reused
                                        return restored_n
                            match = (
                                ptree.match(
                                    full_ids,
                                    limit=limit_i,
                                    needs_snapshot=True,
                                    restore_deepest_snapshot_from_disk=True,
                                )
                                if ds is not None
                                else ptree.match(full_ids, limit=limit_i, needs_snapshot=True)
                            )
                            if (
                                not match.is_empty
                                and match.snapshot is not None
                                and match.reused_tokens > roll_pfx_len
                            ):
                                ptree.record(match, restored=True)
                                leaf_key = match.keys[-1]
                                hit_after = tree_cache_by_leaf.get(leaf_key)
                                cached_ok = True
                                if hit_after is not None:
                                    tree_c = hit_after[0]
                                else:
                                    tree_cache_by_leaf.evict_if_single_slot()
                                    tree_c = _materialize_tree_match(match)
                                    reused_i = int(match.reused_tokens)
                                    cached_ok = tree_cache_by_leaf.put(
                                        leaf_key,
                                        tree_c,
                                        tuple(int(t) for t in full_ids[:reused_i]),
                                        tuple(match.keys),
                                    )
                                max_lcp_seen = max(max_lcp_seen, int(match.reused_tokens))
                                try:
                                    restored_n = rcache.restore_slot_from_hybrid_cache(slot_id, tree_c)
                                finally:
                                    if not cached_ok:
                                        close_hybrid_cache(tree_c)
                                eff_reused = min(
                                    ptree.preexisting_reused_tokens(match, pre_keys),
                                    max_prompt_cap,
                                )
                                if doc_idx is not None and 0 <= doc_idx < n_docs:
                                    roll_reused_by_doc[doc_idx] = eff_reused
                                return restored_n
                        if (
                            roll_pfx_cache is not None
                            and roll_pfx_len > 0
                            and len(full_ids) > roll_pfx_len
                            and list(full_ids[:roll_pfx_len]) == roll_pfx_ids
                        ):
                            if doc_idx is not None and 0 <= doc_idx < n_docs:
                                roll_reused_by_doc[doc_idx] = min(roll_snap_reused, max_prompt_cap)
                            return rcache.restore_slot_from_hybrid_cache(slot_id, roll_pfx_cache)
                        if doc_idx is not None and 0 <= doc_idx < n_docs:
                            roll_reused_by_doc[doc_idx] = 0
                        return 0

                    _roll_prefix_restore._accepts_doc_idx = True  # type: ignore[attr-defined]

                    try:
                        all_share_roll_pfx = (
                            roll_pfx_cache is not None
                            and roll_pfx_len > 0
                            and roll_b > 1
                            and all(
                                len(enc) > roll_pfx_len and list(enc[:roll_pfx_len]) == roll_pfx_ids
                                for enc in encoded
                            )
                        )
                        roll_is_moe = bool(getattr(self.model.cfg, "is_moe", False))
                        roll_b1_enabled = (
                            (not roll_is_moe)
                            and float(temperature) <= 0.0
                            and (not collect_telemetry)
                            and speculative is not False
                        )
                        _eng_mtp_dr = getattr(self, "mtp_drafter", None)
                        roll_mtp_dr = (
                            _eng_mtp_dr
                            if (
                                roll_b1_enabled
                                and _eng_mtp_dr is not None
                                and should_use_speculative_qwen(
                                    1,
                                    float(temperature),
                                    speculative=speculative,
                                    has_drafter_or_lookup=True,
                                    has_native_mtp=True,
                                    hidden_size=self.model.cfg.hidden_size,
                                    is_moe=False,
                                )
                            )
                            else None
                        )
                        roll_suf_dr: SessionSuffixTree | None = None
                        norm_roll_sc = _normalize_suffix_cascade(suffix_cascade)
                        if (
                            roll_b1_enabled
                            and norm_roll_sc is not False
                            and (norm_roll_sc is not None or getattr(self, "_suffix_cascade_policy", None) is not False)
                            and should_use_session_suffix_b1_qwen(
                                self.model,
                                batch_size=1,
                                temperature=float(temperature),
                                speculative=speculative,
                                has_native_mtp=(roll_mtp_dr is not None),
                                collect_telemetry=collect_telemetry,
                                has_session_context=False,
                                allow_cascade=(roll_mtp_dr is not None),
                            )
                        ):
                            roll_suf_dr, _ = self._resolve_session_suffix_drafter()

                        roll_b1_handoff_fn: Callable[..., Any] | None = None
                        if roll_b1_enabled and (roll_mtp_dr is not None or roll_suf_dr is not None):
                            from .rolling import continue_qwen3_b1_from_rolling  # noqa: PLC0415

                            def _roll_b1_handoff(handoff_state: Any) -> tuple[Any, dict[str, Any]]:
                                return continue_qwen3_b1_from_rolling(
                                    self.model,
                                    self.tokenizer,
                                    handoff_state,
                                    self._finalize_item,
                                    self._select_tokens_from_hidden,
                                    select_from_logits_fn=self._select_next_token_with_meta,
                                    new_to_old=self._new_to_old,
                                    new_to_old_mx=self._new_to_old_mx,
                                    mtp_drafter=roll_mtp_dr,
                                    suffix_drafter=roll_suf_dr,
                                    preserve_session=False,
                                    allow_ff_jump=bool(allow_ff_jump),
                                    ignore_eos=bool(
                                        ignore_eos
                                        and handoff_state.grammar is None
                                        and handoff_state.schema_obj is None
                                    ),
                                    deterministic=det_batch,
                                )

                            roll_b1_handoff_fn = _roll_b1_handoff

                        roll_items, roll_stats = run_qwen3_decode_rolling(
                            self.model,
                            self.tokenizer,
                            encoded,
                            grammars,
                            schema_objs,
                            self._finalize_item,
                            self._select_tokens_from_hidden,
                            B_slots=roll_b,
                            Cap=eff_roll_cap,
                            max_tokens=int(max_tokens),
                            temperature=float(temperature),
                            top_p=float(top_p),
                            slot_seeds=[(int(eff_batch_seed) + i) if eff_batch_seed is not None else None for i in range(n_docs)],
                            gdn_state_mode=self._effective_gdn_state_mode(),
                            collect_telemetry=collect_telemetry,
                            prefill_chunk_size=eff_batch_pchunk,
                            prefix_restore_fn=(
                                _roll_prefix_restore
                                if (roll_pfx_cache is not None or (ptree is not None and ct > 0))
                                else None
                            ),
                            shared_prefix_cache=roll_pfx_cache if all_share_roll_pfx else None,
                            b1_handoff_fn=roll_b1_handoff_fn,
                            mtp_drafter=roll_mtp_dr,
                            suffix_drafter=roll_suf_dr,
                            b1_mtp_handoff=roll_b1_enabled,
                            ignore_eos=bool(ignore_eos),
                            wired_limit_bytes=getattr(self, "_applied_wired_limit", None),
                            deterministic=det_batch,
                        )
                    finally:
                        tree_cache_by_leaf.clear()
                        roll_pfx_cache = None
                    extra_stats["tree_leaf_cache_peak_entries"] = tree_cache_by_leaf.peak_entries
                    extra_stats["tree_leaf_cache_peak_bytes"] = tree_cache_by_leaf.peak_bytes
                    extra_stats["tree_leaf_cache_hits"] = tree_cache_by_leaf.hits
                    extra_stats["tree_leaf_cache_evictions"] = tree_cache_by_leaf.evictions
                    for idx, item in enumerate(roll_items):
                        item.cache_read_input_tokens = int(roll_reused_by_doc[idx])
                        results[idx] = item
                    extra_stats["rolling"] = True
                    extra_stats["rolling_stats"] = roll_stats
                    extra_stats["mask_fallbacks"] = int(roll_stats.get("mask_fallbacks", 0) or 0)
                    extra_stats["b1_handoffs"] = int(roll_stats.get("b1_handoffs", 0) or 0)
                    extra_stats["b1_mtp_handoffs"] = int(roll_stats.get("b1_mtp_handoffs", 0) or 0)
                    if hasattr(mx, "clear_cache"):
                        mx.clear_cache()
                else:
                    # Bucket by prompt length (`128`-tok buckets) first to bound ragged pad waste across mixed-schema batches,
                    # then group identical GrammarHelper instances inside each length bucket so FF steps align cleanly.
                    order = sorted(
                        range(n_docs),
                        key=lambda i: (len(encoded[i]) // 128, 0 if grammars[i] is None else id(grammars[i]), len(encoded[i])),
                    )
                    cursor = 0
                    for _wave in range(n_docs):
                        if cursor >= n_docs:
                            break
                        cur_bs = (
                            eff_wave_bs
                            if det_batch
                            else self._memory_governor.adapt(
                                eff_wave_bs,
                                base_cache_limit_mb=self._mlx_cache_limit_mb,
                                apply_mlx=True,
                            ).b_slots
                        )
                        apply_pad_ratio = any(
                            len(encoded[i]) > 512 for i in order[cursor : cursor + max(1, cur_bs)]
                        )
                        packed = pack_length_waves(
                            order[cursor:],
                            lambda idx: len(encoded[idx]),
                            max(1, cur_bs),
                            max_pad_ratio=(max_pad_ratio if apply_pad_ratio else None),
                            max_wave_tokens=max_wave_tokens,
                        )
                        chunk_idx = packed[0] if packed else order[cursor : cursor + 1]
                        cursor += len(chunk_idx)
                        if len(chunk_idx) == 1:
                            i0 = chunk_idx[0]
                            b1_s_reused = 0
                            eff_disk_i0 = (
                                getattr(self.prefix_tree, "disk_store", None)
                                if self.prefix_tree is not None
                                else None
                            ) or getattr(self, "prefix_disk_store", None)
                            prefer_tree_i0 = bool(
                                self.prefix_tree is not None
                                and eff_disk_i0 is not None
                                and len(encoded[i0]) - 1 >= self.prefix_tree.chunk_tokens
                                and len(sys_prefix_ids) < self.prefix_tree.chunk_tokens
                            )
                            b1_s_stats: dict[str, Any] = {}
                            b1_s = (
                                self._lookup_or_build_prefix(sys_prefix_ids, request_stats=b1_s_stats)
                                if (
                                    not prefer_tree_i0
                                    and (self.max_prefix_cache_entries > 0 or self.prefix_tree is not None)
                                    and len(sys_prefix_ids) >= 32
                                    and len(encoded[i0]) > len(sys_prefix_ids)
                                    and encoded[i0][: len(sys_prefix_ids)] == sys_prefix_ids
                                )
                                else None
                            )
                            if b1_s is not None:
                                b1_s_reused = int(b1_s_stats.get("cache_read_input_tokens", 0) or 0)
                                max_lcp_seen = max(max_lcp_seen, len(sys_prefix_ids))
                            item_req_stats = {}
                            item_i0 = self._decode_single(
                                encoded[i0],
                                prefix_snap=b1_s,
                                suffix_ids=encoded[i0][len(sys_prefix_ids) :] if b1_s is not None else encoded[i0],
                                gram=grammars[i0],
                                schema_obj=schema_objs[i0],
                                max_tokens=int(max_tokens),
                                temperature=float(temperature),
                                top_p=float(top_p),
                                seed=(int(eff_batch_seed) + i0 if eff_batch_seed is not None else None),
                                thinking_budget=0,
                                speculative=speculative,
                                collect_telemetry=collect_telemetry,
                                fallback_counter=fb_counter,
                                allow_ff_jump=bool(allow_ff_jump),
                                allow_session_suffix=(n_docs == 1),
                                spec_stats=item_req_stats,
                                **cascade_kw,
                            )
                            item_i0.cache_read_input_tokens = (
                                b1_s_reused
                                if b1_s is not None
                                else int(item_req_stats.get("cache_read_input_tokens", 0) or 0)
                            )
                            results[i0] = item_i0
                        else:
                            wave_encs = [encoded[i] for i in chunk_idx]
                            w_lcp, w_sufs = split_lcp_ids(wave_encs, min_lcp=32)
                            w_req_stats: dict[str, Any] = {}
                            w_snap = (
                                self._lookup_or_build_prefix(
                                    w_lcp, sightings=len(wave_encs), request_stats=w_req_stats
                                )
                                if (w_lcp and (self.max_prefix_cache_entries > 0 or self.prefix_tree is not None))
                                else None
                            )
                            w_reused = int(w_req_stats.get("cache_read_input_tokens", 0) or 0) if w_snap is not None else 0
                            if w_snap is None and w_lcp:
                                w_sufs = wave_encs
                            elif w_snap is not None:
                                max_lcp_seen = max(max_lcp_seen, len(w_lcp))
                            w_stat_acc: dict[str, int] = {}
                            wave_items = self._decode_wave_batched(
                                wave_encs,
                                prefix_snap=w_snap,
                                wave_suffix_ids=w_sufs,
                                grammars=[grammars[i] for i in chunk_idx],
                                schema_objs=[schema_objs[i] for i in chunk_idx],
                                max_tokens=int(max_tokens),
                                temperature=float(temperature),
                                top_p=float(top_p),
                                slot_seeds=[(int(eff_batch_seed) + i) if eff_batch_seed is not None else None for i in chunk_idx],
                                collect_telemetry=collect_telemetry,
                                compact_active=compact_active,
                                fallback_counter=fb_counter,
                                ignore_eos=bool(ignore_eos),
                                repeat_penalty=eff_repeat_penalty,
                                abort_on_catastrophic_loop=eff_abort_loop,
                                wave_stats=w_stat_acc,
                            )
                            if w_stat_acc:
                                extra_stats["llm_steps"] = int(extra_stats.get("llm_steps", 0)) + int(
                                    w_stat_acc.get("llm_steps", 0)
                                )
                                extra_stats["ff_coalesced_tokens"] = int(
                                    extra_stats.get("ff_coalesced_tokens", 0)
                                ) + int(w_stat_acc.get("ff_coalesced_tokens", 0))
                                extra_stats["static_varlen_steps"] = int(
                                    extra_stats.get("static_varlen_steps", 0)
                                ) + int(w_stat_acc.get("static_varlen_steps", 0))
                                if "static_ff_coalesce_max" in w_stat_acc:
                                    extra_stats["static_ff_coalesce_max"] = int(
                                        w_stat_acc["static_ff_coalesce_max"]
                                    )
                            for i, it in zip(chunk_idx, wave_items):
                                it.cache_read_input_tokens = w_reused
                                results[i] = it
                        if cursor < n_docs and hasattr(mx, "clear_cache"):
                            mx.clear_cache()

        elapsed = time.perf_counter() - t0
        final_items = [r for r in results if r is not None]
        total_prompt = sum(it.prompt_tokens for it in final_items)
        total_comp = sum(it.completion_tokens for it in final_items)
        total_reused = sum(int(it.cache_read_input_tokens or 0) for it in final_items)
        total_mask_fallbacks = fb_counter[0] + int(extra_stats.get("mask_fallbacks", 0) or 0)
        stats: dict[str, Any] = {
            "docs": n_docs,
            "lcp_tokens": max_lcp_seen,
            "prefix_cache_hit": total_reused > 0,
            "prefix_reused_tokens": int(total_reused),
            "prefix_tree_reused_tokens": int(self.prefix_tree.reused_tokens) if self.prefix_tree is not None else 0,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_comp,
            "mask_fallbacks": total_mask_fallbacks,
            "elapsed_sec": round(elapsed, 4),
            "docs_per_sec": round(n_docs / max(elapsed, 1e-9), 3),
            "decode_tok_s": round(total_comp / max(elapsed, 1e-9), 2),
            "mode": mode or self.default_mode,
        }
        if extra_stats:
            stats.update(extra_stats)
        if n_docs > 1:
            stats.pop("cache_read_input_tokens", None)
        pds = (
            getattr(self.prefix_tree, "disk_store", None) if self.prefix_tree is not None else None
        ) or getattr(self, "prefix_disk_store", None)
        if pds is not None:
            stats["prefix_disk"] = pds.stats()
        return GenerationBatchResult(items=final_items, stats=stats)

    def _ensure_vision_model(self) -> Any:
        if self._vision_model is None:
            if self.model_dir is None:
                raise ValueError(
                    "Multimodal image inputs require a model checkpoint directory (`model_dir`) with `vision_config`"
                )
            cfg_p = Path(self.model_dir) / "config.json"
            if not cfg_p.is_file():
                raise ValueError(f"Checkpoint config.json missing in {self.model_dir}")
            raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if "vision_config" not in raw_cfg:
                raise ValueError(
                    f"Checkpoint {self.model_dir} is text-only (missing 'vision_config' in config.json)"
                )
            from fast_shared.qwen35_vision import FastQwen35VisionModel

            self._vision_model = FastQwen35VisionModel.from_pretrained(self.model_dir, dtype=mx.bfloat16)
        return self._vision_model

    def _mm_special_ids(self) -> tuple[int | None, int | None, int | None, list[int], list[int]]:
        bt = self.tokenizer.backend_tokenizer
        return (
            bt.token_to_id("<|image_pad|>"),
            bt.token_to_id("<|vision_start|>"),
            bt.token_to_id("<|vision_end|>"),
            self.tokenizer.encode("<|im_start|>user\n", add_special_tokens=False),
            self.tokenizer.encode("\n", add_special_tokens=False),
        )

    def _expand_multimodal_prompt_ids(
        self,
        prompt: PromptInput,
        vis_token_counts: Sequence[int],
        *,
        system_prompt: str | None,
        enable_thinking: bool,
        img_pad_id: int,
        vis_start_id: int | None,
        vis_end_id: int | None,
        user_hdr_ids: list[int],
        nl_ids: list[int],
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """Sanitize ChatML prompt markers and expand image placeholders into token IDs + visual spans."""
        placeholder = "\x00__FAST_QWEN3_IMG_PAD__\x00"
        has_explicit_markers = False
        if isinstance(prompt, str):
            has_explicit_markers = "<|image_pad|>" in prompt
            san_prompt: PromptInput = (
                prompt.replace("<|vision_start|>", "")
                .replace("<|vision_end|>", "")
                .replace("<|image_pad|>", placeholder)
                if has_explicit_markers
                else prompt
            )
        else:
            msgs_out: list[dict[str, Any]] = []
            for m in prompt:
                md = dict(m)
                raw_c = md.get("content", "")
                if isinstance(raw_c, list):
                    norm_parts: list[dict[str, Any]] = []
                    for part in raw_c:
                        if isinstance(part, Mapping) and part.get("type") == "image":
                            has_explicit_markers = True
                            norm_parts.append({"type": "text", "text": placeholder})
                        elif isinstance(part, Mapping):
                            txt = str(part.get("text", ""))
                            if "<|image_pad|>" in txt:
                                has_explicit_markers = True
                                txt = (
                                    txt.replace("<|vision_start|>", "")
                                    .replace("<|vision_end|>", "")
                                    .replace("<|image_pad|>", placeholder)
                                )
                            norm_parts.append({"type": "text", "text": txt})
                    md["content"] = norm_parts
                else:
                    s_c = str(raw_c)
                    if "<|image_pad|>" in s_c:
                        has_explicit_markers = True
                        md["content"] = (
                            s_c.replace("<|vision_start|>", "")
                            .replace("<|vision_end|>", "")
                            .replace("<|image_pad|>", placeholder)
                        )
                msgs_out.append(md)
            san_prompt = msgs_out

        rendered = self.tokenizer.format_chat(
            san_prompt,
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
            sanitize=True,
        )
        expanded_ids: list[int] = []
        vis_spans: list[tuple[int, int]] = []
        img_cursor = 0

        if has_explicit_markers:
            for seg_idx, seg in enumerate(rendered.split(placeholder)):
                if seg_idx > 0 and img_cursor < len(vis_token_counts):
                    if vis_start_id is not None:
                        expanded_ids.append(int(vis_start_id))
                    n_vis_i = int(vis_token_counts[img_cursor])
                    s0 = len(expanded_ids)
                    expanded_ids.extend([int(img_pad_id)] * n_vis_i)
                    vis_spans.append((s0, s0 + n_vis_i))
                    if vis_end_id is not None:
                        expanded_ids.append(int(vis_end_id))
                    img_cursor += 1
                if seg:
                    expanded_ids.extend(self.tokenizer.encode(seg, add_special_tokens=False))
        else:
            base_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            insert_at = 0
            hdr_len = len(user_hdr_ids)
            for idx in range(len(base_ids) - hdr_len, -1, -1):
                if base_ids[idx : idx + hdr_len] == user_hdr_ids:
                    insert_at = idx + hdr_len
                    break
            expanded_ids.extend(base_ids[:insert_at])
            for n_vis_raw in vis_token_counts:
                n_vis_i = int(n_vis_raw)
                if vis_start_id is not None:
                    expanded_ids.append(int(vis_start_id))
                s0 = len(expanded_ids)
                expanded_ids.extend([int(img_pad_id)] * n_vis_i)
                vis_spans.append((s0, s0 + n_vis_i))
                if vis_end_id is not None:
                    expanded_ids.append(int(vis_end_id))
                expanded_ids.extend(nl_ids)
                img_cursor += 1
            expanded_ids.extend(base_ids[insert_at:])

        if img_cursor != len(vis_token_counts):
            raise ValueError(
                f"Expected {len(vis_token_counts)} `<|image_pad|>` marker(s) in prompt, expanded {img_cursor}"
            )
        return expanded_ids, vis_spans

    def _prepare_multimodal_prefill(
        self,
        prompt: PromptInput,
        images: Sequence[Any],
        *,
        system_prompt: str | None,
        enable_thinking: bool,
    ) -> tuple[list[int], mx.array, tuple[mx.array, mx.array], int]:
        from fast_shared.qwen35_vision import build_qwen_vision_inputs, compute_mrope_positions, precompute_mrope_trig

        vis = self._ensure_vision_model()
        img_pad_id, vis_start_id, vis_end_id, user_hdr_ids, nl_ids = self._mm_special_ids()
        if img_pad_id is None:
            raise ValueError("Tokenizer is missing `<|image_pad|>` token required for multimodal prompts")

        vinputs = [
            build_qwen_vision_inputs(
                im,
                patch_size=int(vis.cfg.patch_size),
                temporal_patch_size=int(vis.cfg.temporal_patch_size),
                merge_size=int(vis.cfg.spatial_merge_size),
            )
            for im in images
        ]
        px_cat = mx.array(np.concatenate([vi.pixel_values for vi in vinputs], axis=0))
        grids = [vi.grid_thw for vi in vinputs]
        vis_feats = vis(px_cat, grids)

        expanded_ids, vis_spans = self._expand_multimodal_prompt_ids(
            prompt,
            [vi.num_visual_tokens for vi in vinputs],
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
            img_pad_id=int(img_pad_id),
            vis_start_id=vis_start_id,
            vis_end_id=vis_end_id,
            user_hdr_ids=user_hdr_ids,
            nl_ids=nl_ids,
        )

        base_emb = self.model.embed_tokens(mx.array([expanded_ids], dtype=mx.int32))
        parts: list[mx.array] = []
        vf_cursor = 0
        tok_cursor = 0
        for s0, s1 in vis_spans:
            if s0 > tok_cursor:
                parts.append(base_emb[:, tok_cursor:s0, :])
            slen = s1 - s0
            parts.append(vis_feats[None, vf_cursor : vf_cursor + slen, :].astype(base_emb.dtype))
            vf_cursor += slen
            tok_cursor = s1
        if tok_cursor < len(expanded_ids):
            parts.append(base_emb[:, tok_cursor:, :])
        inputs_embeds = mx.concatenate(parts, axis=1)

        pos_3d, rope_delta = compute_mrope_positions(
            expanded_ids,
            image_grid_thw=grids,
            image_token_id=int(img_pad_id),
            spatial_merge_size=int(vis.cfg.spatial_merge_size),
        )
        rope_cos, rope_sin = precompute_mrope_trig(
            pos_3d,
            rot_dims=int(self.model.cfg.rot_dims),
            rope_theta=float(self.model.cfg.rope_theta),
            mrope_section=getattr(self.model.cfg, "mrope_section", (11, 11, 10)),
            dtype=inputs_embeds.dtype,
        )
        return expanded_ids, inputs_embeds, (rope_cos, rope_sin), rope_delta

    def first_token_logits(
        self,
        prompts: Sequence[str],
        *,
        system_prompt: str | None = None,
        batch_size: int = 1,
    ) -> np.ndarray:
        """Return exact next-token FP32 full-vocab logits of shape `(N, V_full)` aligned to original tokenizer IDs."""
        v_full = int(self.model.cfg.vocab_size)
        prompt_list = list(prompts)
        if not prompt_list:
            with self._engine_lock():
                self._check_no_active_stream("first_token_logits")
            return np.empty((0, v_full), dtype=np.float32)

        eff_bs = max(1, int(batch_size))
        fallback_tok = int(getattr(self.tokenizer, "eos_token_id", None) or 1)
        prompt_ids_list = [
            self.tokenizer.encode_chat(
                p,
                system_prompt=system_prompt,
                enable_thinking=False,
            )
            or [fallback_tok]
            for p in prompt_list
        ]

        out_chunks: list[np.ndarray] = []

        def _run_waves() -> None:
            n_total = len(prompt_ids_list)
            is_permuted_tied = (
                isinstance(self.model.embed_tokens, PermutedTiedEmbedding)
                and getattr(self.model, "lm_head", None) is None
                and getattr(self.model, "_cold_lm_head", None) is None
            )
            needs_pruned_scatter = (
                getattr(self.model, "vocab_remap", None) is not None
                and not getattr(self.model, "has_full_vocab_fallback", False)
            )
            for start in range(0, n_total, eff_bs):
                wave_ids = prompt_ids_list[start : start + eff_bs]
                b_sz = len(wave_ids)
                h_rows: list[mx.array] = []
                wave_sparse_handles: list[tuple[Any, SparseKvPagePool | None]] = []
                try:
                    for ids in wave_ids:
                        kv_alloc = max(256, len(ids) + 16)
                        use_kvi8 = self._resolve_kv_i8(1, kv_alloc)
                        sp_pool_f, sp_cap_f, owned_sp_f = self._acquire_growing_sparse_pool(
                            kv_mode=use_kvi8,
                            batch_size=1,
                            capacity=kv_alloc,
                        )
                        cache = None
                        try:
                            sp_kw_f: dict[str, Any] = (
                                {"sparse_pool": sp_pool_f, "sparse_capacity": sp_cap_f}
                                if sp_pool_f is not None
                                else {}
                            )
                            cache = self._make_model_cache(
                                batch_size=1,
                                kv_step=kv_alloc,
                                kv_i8=use_kvi8,
                                **sp_kw_f,
                            )
                            if sp_pool_f is not None or owned_sp_f is not None:
                                wave_sparse_handles.append((cache, owned_sp_f))
                            h_last = self._prefill_tail_chunked(
                                cache,
                                ids,
                                keep_tail_hidden=1,
                                seal_after=False,
                            )[:, -1:, :]
                            h_rows.append(h_last)
                        except BaseException:
                            if (sp_pool_f is not None or owned_sp_f is not None) and (
                                not wave_sparse_handles or wave_sparse_handles[-1] != (cache, owned_sp_f)
                            ):
                                self._release_growing_sparse_cache(cache, owned_sp_f)
                            raise
                        if sp_pool_f is None and owned_sp_f is None:
                            del cache
                    h_wave = mx.concatenate(h_rows, axis=0) if len(h_rows) > 1 else h_rows[0]
                    lg_proj = self.model.project_logits(h_wave, full_vocab=True)
                    lg_2d = lg_proj[:, 0, :] if getattr(lg_proj, "ndim", len(lg_proj.shape)) == 3 else lg_proj
                    lg_f32 = lg_2d.astype(mx.float32)
                    mx.eval(lg_f32)  # guard: allow-eval
                    raw = np.asarray(lg_f32, dtype=np.float32)  # guard: allow-sync
                finally:
                    for sp_cache, sp_owned in wave_sparse_handles:
                        self._release_growing_sparse_cache(sp_cache, sp_owned)

                if is_permuted_tied:
                    raw = raw[:, self.model.embed_tokens.old_to_perm]
                elif needs_pruned_scatter:
                    full_wave = np.full((b_sz, v_full), -1e9, dtype=np.float32)
                    n2o = np.asarray(self._new_to_old, dtype=np.int64)
                    full_wave[:, n2o] = raw[:, : len(n2o)]
                    raw = full_wave

                if raw.shape[1] > v_full:
                    raw = raw[:, :v_full]
                elif raw.shape[1] < v_full:
                    padded = np.full((b_sz, v_full), -1e9, dtype=np.float32)
                    padded[:, : raw.shape[1]] = raw
                    raw = padded

                out_chunks.append(raw)
                if n_total > eff_bs and callable(getattr(mx, "clear_cache", None)):
                    mx.clear_cache()

        with self._engine_lock():
            self._check_no_active_stream("first_token_logits")
            _run_waves()

        return np.ascontiguousarray(np.concatenate(out_chunks, axis=0), dtype=np.float32)

    def generate_stream(
        self,
        prompt: PromptInput,
        *,
        images: Sequence[Any] | None = None,
        system_prompt: str | None = None,
        json_schema: str | Mapping[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = None,
        unordered_object_keys: bool = False,
        enable_thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        allow_short_thinking_budget: bool = False,
        auto_answer_reserve: bool = True,
        reasoning_prefix_field: str | None = None,
        collect_telemetry: bool = False,
        use_proud_adapter: bool = True,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
        ignore_eos: bool = False,
        repeat_penalty: bool = True,
        abort_on_catastrophic_loop: bool = True,
        deer_early_exit: bool = False,
        deer_config: DEERConfig | None = None,
        budget_closure: bool = False,
    ) -> Iterator[tuple[list[int], GenerationItem | None]]:
        """Stream verified `(token_ids_batch, final_item_or_none)` chunks for `B == 1` generation."""
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if not isinstance(deer_early_exit, bool):
            raise ValueError(f"deer_early_exit must be a bool, got {deer_early_exit!r}")
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        if deer_config is not None and not isinstance(deer_config, DEERConfig):
            raise TypeError(f"deer_config must be a DEERConfig or None; got {type(deer_config).__name__}")
        _normalize_suffix_cascade(suffix_cascade)
        eff_max_tokens = _require_non_bool_int(max_tokens, "max_tokens")
        if suffix_max_draft_k is not None:
            _require_non_bool_int(suffix_max_draft_k, "suffix_max_draft_k")
        if suffix_min_match_len is not None:
            _require_non_bool_int(suffix_min_match_len, "suffix_min_match_len")
        _require_non_bool_int(cascade_hysteresis_k0, "cascade_hysteresis_k0")
        _require_non_bool_int(max_pending_catchup, "max_pending_catchup")
        eff_think = self.default_enable_thinking if enable_thinking is None else bool(enable_thinking)
        has_gram_stream = bool(json_schema is not None or reasoning_prefix_field)
        explicit_zero_stream = (
            not has_gram_stream
            and thinking_budget_tokens is not None
            and int(thinking_budget_tokens) == 0
        )
        eff_budget, bound_answer_to_total = _resolve_qwen3_thinking_budget(
            max_tokens=eff_max_tokens,
            enable_thinking=eff_think,
            thinking_budget_tokens=thinking_budget_tokens,
            default_thinking_budget=self.default_thinking_budget,
            allow_short_thinking_budget=allow_short_thinking_budget,
            auto_answer_reserve=auto_answer_reserve,
            allow_unbudgeted_single_pass=bool(eff_think and explicit_zero_stream),
        )
        prompt_think_stream = bool(eff_think or eff_budget > 0)

        with self._engine_lock(), self._stream_scope(), self._proud_batch_scope(
            enable_thinking=prompt_think_stream,
            use_proud_adapter=bool(use_proud_adapter),
        ):
            gram: GrammarHelper | None = None
            schema_obj: dict[str, Any] | None = None
            if json_schema is not None:
                eff_sch = (
                    inject_reasoning_prefix_property(json_schema, field_name=reasoning_prefix_field)
                    if reasoning_prefix_field
                    else json_schema
                )
                stream_gh_kw: dict[str, Any] = {}
                if unordered_object_keys:
                    stream_gh_kw["unordered_object_keys"] = True
                if budget_closure:
                    stream_gh_kw["max_tokens"] = (
                        max(1, eff_max_tokens - eff_budget)
                        if (eff_budget > 0 and bound_answer_to_total)
                        else eff_max_tokens
                    )
                gram = (
                    self._get_grammar_helper(eff_sch, whitespace_flexible, **stream_gh_kw)
                    if stream_gh_kw
                    else self._get_grammar_helper(eff_sch, whitespace_flexible)
                )
                schema_obj = gram.schema_obj
            if images:
                prompt_ids, inputs_embeds, rope_trig, rope_delta = self._prepare_multimodal_prefill(
                    prompt,
                    list(images),
                    system_prompt=system_prompt,
                    enable_thinking=prompt_think_stream,
                )
                suffix_ids: list[int] = []
            else:
                prompt_ids = self.tokenizer.encode_chat(
                    prompt,
                    system_prompt=system_prompt,
                    enable_thinking=prompt_think_stream,
                )
                inputs_embeds = None
                rope_trig = None
                rope_delta = 0
                suffix_ids = prompt_ids

            yield from self._iter_decode_single(
                prompt_ids,
                prefix_snap=None,
                suffix_ids=suffix_ids,
                gram=gram,
                schema_obj=schema_obj,
                max_tokens=eff_max_tokens,
                temperature=float(temperature),
                top_p=float(top_p),
                seed=seed,
                thinking_budget=eff_budget,
                bound_answer_to_total=bound_answer_to_total,
                speculative=speculative,
                collect_telemetry=collect_telemetry,
                inputs_embeds=inputs_embeds,
                rope_trig=rope_trig,
                rope_offset_delta=rope_delta,
                session_drafter=session_drafter,
                session_id=session_id,
                allow_ff_jump=bool(allow_ff_jump),
                suffix_cascade=suffix_cascade,
                suffix_max_draft_k=suffix_max_draft_k,
                suffix_min_match_len=suffix_min_match_len,
                cascade_hysteresis_k0=cascade_hysteresis_k0,
                max_pending_catchup=max_pending_catchup,
                suffix_excluded_ids=suffix_excluded_ids,
                mtp_exact_catchup=bool(mtp_exact_catchup),
                ignore_eos=bool(ignore_eos),
                repeat_penalty=bool(repeat_penalty),
                abort_on_catastrophic_loop=bool(abort_on_catastrophic_loop),
                enable_thinking=prompt_think_stream,
                deer_early_exit=bool(deer_early_exit),
                deer_config=deer_config,
            )

    def generate(
        self,
        prompt: PromptInput,
        *,
        images: Sequence[Any] | None = None,
        system_prompt: str | None = None,
        json_schema: str | Mapping[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        mode: str | None = None,
        speculative: bool | None = None,
        whitespace_flexible: bool | None = None,
        unordered_object_keys: bool = False,
        enable_thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        allow_short_thinking_budget: bool = False,
        auto_answer_reserve: bool = True,
        reasoning_prefix_field: str | None = None,
        collect_telemetry: bool = False,
        use_proud_adapter: bool = True,
        session_drafter: SessionSuffixTree | None = None,
        session_id: str | None = None,
        allow_ff_jump: bool = False,
        suffix_cascade: bool | str | None = None,
        suffix_max_draft_k: int | None = None,
        suffix_min_match_len: int | None = None,
        cascade_hysteresis_k0: int = 1,
        max_pending_catchup: int = DEFAULT_MAX_PENDING_CATCHUP,
        suffix_excluded_ids: AbstractSet[int] | None = None,
        mtp_exact_catchup: bool = False,
        ignore_eos: bool = False,
        repeat_penalty: bool = True,
        abort_on_catastrophic_loop: bool = True,
        deer_early_exit: bool = False,
        deer_config: DEERConfig | None = None,
        budget_closure: bool = False,
        **extra_kwargs: Any,
    ) -> GenerationItem:
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        if not isinstance(deer_early_exit, bool):
            raise ValueError(f"deer_early_exit must be a bool, got {deer_early_exit!r}")
        if not isinstance(budget_closure, bool):
            raise ValueError(f"budget_closure must be a bool, got {budget_closure!r}")
        _normalize_suffix_cascade(suffix_cascade)
        eff_max_tokens = _require_non_bool_int(max_tokens, "max_tokens")
        if suffix_max_draft_k is not None:
            _require_non_bool_int(suffix_max_draft_k, "suffix_max_draft_k")
        if suffix_min_match_len is not None:
            _require_non_bool_int(suffix_min_match_len, "suffix_min_match_len")
        _require_non_bool_int(cascade_hysteresis_k0, "cascade_hysteresis_k0")
        _require_non_bool_int(max_pending_catchup, "max_pending_catchup")
        if deer_config is not None and not isinstance(deer_config, DEERConfig):
            raise TypeError(f"deer_config must be a DEERConfig or None; got {type(deer_config).__name__}")
        if images:
            eff_think = self.default_enable_thinking if enable_thinking is None else bool(enable_thinking)
            has_gram_img = bool(json_schema is not None or reasoning_prefix_field)
            explicit_zero_img = (
                not has_gram_img
                and thinking_budget_tokens is not None
                and int(thinking_budget_tokens) == 0
            )
            eff_budget, bound_answer_to_total = _resolve_qwen3_thinking_budget(
                max_tokens=eff_max_tokens,
                enable_thinking=eff_think,
                thinking_budget_tokens=thinking_budget_tokens,
                default_thinking_budget=self.default_thinking_budget,
                allow_short_thinking_budget=allow_short_thinking_budget,
                auto_answer_reserve=auto_answer_reserve,
                allow_unbudgeted_single_pass=bool(eff_think and explicit_zero_img),
            )
            prompt_think_img = bool(eff_think or eff_budget > 0)
            with self._engine_lock(), self._no_active_stream_scope("generate"), self._proud_batch_scope(
                enable_thinking=prompt_think_img,
                use_proud_adapter=bool(use_proud_adapter),
            ):
                gram: GrammarHelper | None = None
                schema_obj: dict[str, Any] | None = None
                if json_schema is not None:
                    eff_sch = (
                        inject_reasoning_prefix_property(json_schema, field_name=reasoning_prefix_field)
                        if reasoning_prefix_field
                        else json_schema
                    )
                    img_gh_kw: dict[str, Any] = {}
                    if unordered_object_keys:
                        img_gh_kw["unordered_object_keys"] = True
                    if budget_closure:
                        img_gh_kw["max_tokens"] = (
                            max(1, eff_max_tokens - eff_budget)
                            if (eff_budget > 0 and bound_answer_to_total)
                            else eff_max_tokens
                        )
                    gram = (
                        self._get_grammar_helper(eff_sch, whitespace_flexible, **img_gh_kw)
                        if img_gh_kw
                        else self._get_grammar_helper(eff_sch, whitespace_flexible)
                    )
                    schema_obj = gram.schema_obj
                prompt_ids, inputs_embeds, rope_trig, rope_delta = self._prepare_multimodal_prefill(
                    prompt,
                    list(images),
                    system_prompt=system_prompt,
                    enable_thinking=prompt_think_img,
                )
                return self._decode_single(
                    prompt_ids,
                    prefix_snap=None,
                    suffix_ids=[],
                    gram=gram,
                    schema_obj=schema_obj,
                    max_tokens=eff_max_tokens,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    seed=seed,
                    thinking_budget=eff_budget,
                    bound_answer_to_total=bound_answer_to_total,
                    speculative=speculative,
                    collect_telemetry=collect_telemetry,
                    inputs_embeds=inputs_embeds,
                    rope_trig=rope_trig,
                    rope_offset_delta=rope_delta,
                    session_drafter=session_drafter,
                    session_id=session_id,
                    allow_ff_jump=bool(allow_ff_jump),
                    suffix_cascade=suffix_cascade,
                    suffix_max_draft_k=suffix_max_draft_k,
                    suffix_min_match_len=suffix_min_match_len,
                    cascade_hysteresis_k0=cascade_hysteresis_k0,
                    max_pending_catchup=max_pending_catchup,
                    suffix_excluded_ids=suffix_excluded_ids,
                    mtp_exact_catchup=bool(mtp_exact_catchup),
                    ignore_eos=bool(ignore_eos),
                    repeat_penalty=bool(repeat_penalty),
                    abort_on_catastrophic_loop=bool(abort_on_catastrophic_loop),
                    enable_thinking=prompt_think_img,
                    deer_early_exit=bool(deer_early_exit),
                    deer_config=deer_config,
                )

        batch_res = self.generate_batch(
            [prompt],
            system_prompt=system_prompt,
            json_schema=json_schema,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            batch_size=1,
            mode=mode,
            speculative=speculative,
            whitespace_flexible=whitespace_flexible,
            unordered_object_keys=unordered_object_keys,
            enable_thinking=enable_thinking,
            thinking_budget_tokens=thinking_budget_tokens,
            allow_short_thinking_budget=allow_short_thinking_budget,
            auto_answer_reserve=auto_answer_reserve,
            reasoning_prefix_field=reasoning_prefix_field,
            collect_telemetry=collect_telemetry,
            use_proud_adapter=use_proud_adapter,
            session_drafter=session_drafter,
            session_id=session_id,
            allow_ff_jump=bool(allow_ff_jump),
            suffix_cascade=suffix_cascade,
            suffix_max_draft_k=suffix_max_draft_k,
            suffix_min_match_len=suffix_min_match_len,
            cascade_hysteresis_k0=cascade_hysteresis_k0,
            max_pending_catchup=max_pending_catchup,
            suffix_excluded_ids=suffix_excluded_ids,
            mtp_exact_catchup=bool(mtp_exact_catchup),
            ignore_eos=bool(ignore_eos),
            repeat_penalty=bool(repeat_penalty),
            abort_on_catastrophic_loop=bool(abort_on_catastrophic_loop),
            deer_early_exit=bool(deer_early_exit),
            deer_config=deer_config,
            budget_closure=budget_closure,
            **extra_kwargs,
        )
        return batch_res.items[0]
