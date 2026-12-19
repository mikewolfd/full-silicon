"""Chip-aware Lightning MTP speculative decoding for Qwen4 (`B == 1` only)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
import inspect
import math
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import numpy as np

from fast_shared.cold_head import MMapEmbeddingTable
from fast_shared.grammar import (
    _effective_rollback_cap,
    apply_loop_breaker_penalties_1d,
    compute_loop_breaker_penalties,
    consume_tokens_non_poisoning,
    grammar_is_clean_stop,
    preserve_whitespace_guards,
    resolve_grammar_termination,
    rollback_matcher_exact,
    take_ff_prefix,
    validate_token_non_poisoning,
)
from fast_shared.hw_check import (
    host_phys_memory_bytes,
    probe_host_hardware,
    supports_apple10_nax,
)
from fast_shared.mtp_breaker import (
    DEFAULT_REPROBE_AFTER_TOKENS,
    MtpCircuitBreaker as _MtpCircuitBreaker,
    MtpCircuitBreakerConfig,
    clear_mtp_breaker_hw_cache,
    is_apple9_hw as _is_apple9,
    recommended_mtp_breaker_config as _shared_recommended_mtp_breaker_config,
)
from fast_shared.suffix_drafter import (
    MOE_CPU_SUFFIX_COST,
    MOE_C_TGT,
    MOE_SUFFIX_MAX_DRAFT_K,
    MOE_SUFFIX_MIN_MATCH_LEN,
    CascadeRouterState,
    ConstrainedMtpWalker as _ConstrainedMtpWalker,
    LazyMtpCatchupTracker,
    PendingMtpPair,
    SessionSuffixTree,
    build_prompt_ngrams,
    resolve_mtp_ff_splice as _shared_resolve_mtp_ff_splice,
    select_dinkelbach_draft_len,
    verify_constrained_mtp_round as _verify_constrained_mtp_round,
)

from ._head import lm_head_argmax_rows, lm_head_topk_row
from .engine import GenerationItem, _is_repeat_abort, _try_cold_loop_breaker_argmax_1d
from .model import ColdLMHeadWrapper, Qwen4MTPModule
from .qsa import BatchQSAKVCache

if TYPE_CHECKING:
    from .engine import FastQwen4Engine
    from .model import Qwen4Cache, Qwen4LanguageModel
    from .rolling import Qwen4B1State

MAX_MTP_DRAFT_K = 4
MAX_MTP_VERIFY_ROWS = 5
_TOP_M_CONSTRAINED = 16
DECIMAL_MEMORY_BUCKETS_GB: tuple[int, ...] = (8, 16, 24, 36, 48)
_DECIMAL_GB: int = 1_000_000_000
_DECIMAL_BUCKET_MATCH_TOL_GIB: float = 0.5
_INDEXER_32B_BYTES_PER_BLOCK: int = 32
# Canonical Qwen4 vision control/pad IDs (`QWEN4_VISION_START_ID`, `QWEN4_VISION_END_ID`,
# `QWEN4_IMAGE_TOKEN_ID` from `.vision`, kept inline here to avoid importing PIL on text paths).
_QWEN4_VISION_TOKEN_IDS: frozenset[int] = frozenset((248053, 248054, 248056))


def _resolve_mtp_ff_splice(
    ff_splice: bool | None,
    *,
    temperature: float = 0.0,
    telemetry: Any | None = None,
    default_greedy: bool = True,
) -> bool:
    """Qwen4 MTP FF-splice policy shim preserving explicit `ff_splice=True` override compatibility."""
    return _shared_resolve_mtp_ff_splice(
        ff_splice,
        temperature=temperature,
        telemetry=telemetry,
        default_greedy=default_greedy,
        strict_greedy=False,
    )


def _require_non_bool_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not bool; got {val!r}")
    return int(val)


@dataclass(frozen=True)
class MtpCacheByteEstimate:
    """Exact byte breakdown for a single-layer QSA MTP draft cache (`fs-mwzc`)."""

    kv_bytes: int
    bf16_window_bytes: int
    index_keys_bytes: int
    positions_bytes: int
    pooled_keys_bytes: int
    transient_pooled_bf16_bytes: int
    indexer_32b_bytes: int

    @property
    def steady_bytes(self) -> int:
        return (
            self.kv_bytes
            + self.bf16_window_bytes
            + self.index_keys_bytes
            + self.positions_bytes
            + self.pooled_keys_bytes
            + self.indexer_32b_bytes
        )

    @property
    def peak_bytes(self) -> int:
        return self.steady_bytes + self.transient_pooled_bf16_bytes


@dataclass(frozen=True)
class MtpTwoCapDecision:
    """Two-Cap UMA gate decision for allocating a Qwen4 MTP draft cache (`fs-mwzc`)."""

    allow_mtp: bool
    bucket_gb: int
    policy_fraction: float
    wired_cap_bytes: int
    decimal_cap_bytes: int | None
    binding_cap_bytes: int
    binding_source: str
    target_bytes: int
    mtp_bytes: int
    mtp_steady_bytes: int
    projected_total_bytes: int
    headroom_bytes: int
    target_fits_alone: bool


def wired_policy_bytes(bucket_gb: int) -> int:
    """Exact binary-GiB wired Metal ceiling matching Lean `wiredPolicyBytes` and `fast_worker.placement`."""
    gb = _require_non_bool_int(bucket_gb, "bucket_gb")
    if gb <= 0:
        raise ValueError(f"bucket_gb must be positive, got {bucket_gb!r}")
    gib_bytes = gb << 30
    if gb <= 24:
        return (gib_bytes * 72) // 100
    if gb >= 48:
        return (gib_bytes * 75) // 100
    return (gib_bytes * (552 + gb)) // 800


def match_decimal_memory_bucket_gb(host_bytes: int | None) -> int | None:
    """Match `host_bytes` (binary GiB) to a canonical `8/16/24/36/48 GB` bucket, or `None`."""
    if host_bytes is None:
        return None
    hb = _require_non_bool_int(host_bytes, "host_bytes")
    if hb <= 0:
        return None
    ram_gib = hb / float(1 << 30)
    for bucket in DECIMAL_MEMORY_BUCKETS_GB:
        if abs(ram_gib - float(bucket)) <= _DECIMAL_BUCKET_MATCH_TOL_GIB:
            return bucket
    return None


def _validate_policy_fraction(policy_fraction: float) -> tuple[float, int]:
    if isinstance(policy_fraction, (bool, np.bool_)):
        raise ValueError(f"policy_fraction must be a float, not bool; got {policy_fraction!r}")
    pf = float(policy_fraction)
    if not math.isfinite(pf) or not (0.78 - 1e-12 <= pf <= 0.80 + 1e-12):
        raise ValueError(f"policy_fraction must be in [0.78, 0.80], got {policy_fraction!r}")
    return pf, int(round(pf * 10_000.0))


def two_cap_bucket_bytes(
    bucket_gb: int,
    *,
    policy_fraction: float = 0.78,
    wired_limit_bytes: int | None = None,
) -> tuple[int, str, int, int]:
    """Return `(binding_cap, binding_source, wired_cap, decimal_cap)` for `8/16/24/36/48 GB`.

    Combines Lean `wiredPolicyBytes` (binary GiB piecewise `0.72..0.75`) with the
    exact integer decimal bucket cap `bucket_gb * 1_000_000_000 * bps // 10_000`
    (never binary `0.78 * host_bytes`).
    """
    gb = _require_non_bool_int(bucket_gb, "bucket_gb")
    if gb not in DECIMAL_MEMORY_BUCKETS_GB:
        raise ValueError(
            f"bucket_gb must be one of {DECIMAL_MEMORY_BUCKETS_GB}, got {bucket_gb!r}"
        )
    _, bps = _validate_policy_fraction(policy_fraction)
    decimal_cap = (gb * _DECIMAL_GB * bps) // 10_000
    wired_cap = wired_policy_bytes(gb)
    if wired_limit_bytes is not None:
        wl = _require_non_bool_int(wired_limit_bytes, "wired_limit_bytes")
        if wl < 0:
            raise ValueError(f"wired_limit_bytes must be non-negative, got {wired_limit_bytes!r}")
        if wl > 0:
            wired_cap = min(wired_cap, wl)
    if wired_cap <= decimal_cap:
        return wired_cap, "wired_policy", wired_cap, decimal_cap
    return decimal_cap, "decimal_bucket", wired_cap, decimal_cap


def estimate_mtp_cache_bytes(
    capacity: int,
    *,
    config: Any = None,
    batch_size: int = 1,
    n_kv_heads: int | None = None,
    head_dim: int | None = None,
    index_head_dim: int | None = None,
    compress_ratio: int | None = None,
    group_size: int = 64,
    dtype_bytes: int = 2,
    kv_mode: str = "bf16",
    indexer_mode: str = "bf16",
    indexer_transient_bf16_prefill: bool = False,
    index_tail_ring: int | None = 32,
    bf16_window: bool | None = None,
    n_sinks: int = 8,
    n_hot: int = 32,
    metal_32b_available: bool = True,
) -> MtpCacheByteEstimate:
    """Estimate exact QSA cache byte allocation matching `BatchQSAKVCache` layout (`fs-mwzc`)."""
    cap = _require_non_bool_int(capacity, "capacity")
    b = _require_non_bool_int(batch_size, "batch_size")
    h_kv = (
        int(getattr(config, "num_key_value_heads", 2))
        if n_kv_heads is None
        else _require_non_bool_int(n_kv_heads, "n_kv_heads")
    )
    hd = (
        int(getattr(config, "head_dim", 256))
        if head_dim is None
        else _require_non_bool_int(head_dim, "head_dim")
    )
    d_idx = (
        int(getattr(config, "indexer_head_dim", getattr(config, "index_head_dim", 128)))
        if index_head_dim is None
        else _require_non_bool_int(index_head_dim, "index_head_dim")
    )
    ratio = (
        int(getattr(config, "indexer_compress_ratio", 4))
        if compress_ratio is None
        else _require_non_bool_int(compress_ratio, "compress_ratio")
    )
    gs = _require_non_bool_int(group_size, "group_size")
    elem = _require_non_bool_int(dtype_bytes, "dtype_bytes")
    if min(cap, b, h_kv, hd, d_idx, ratio, elem) <= 0:
        raise ValueError("MTP cache dimensions must be positive")
    if (
        kv_mode not in ("bf16", "q8", "q4_quarot")
        or (kv_mode == "q8" and (gs not in (32, 64, 128) or hd % gs != 0))
        or (kv_mode == "q4_quarot" and (gs != 64 or hd % 64 != 0))
    ):
        raise ValueError(f"invalid QSA KV quantization: kv_mode={kv_mode!r}, group_size={gs}")
    if indexer_mode not in ("bf16", "rb2_112_32b", "composed_jensen_32b"):
        raise ValueError(f"invalid QSA indexer_mode {indexer_mode!r}")
    if indexer_mode != "bf16" and d_idx != 128:
        raise ValueError("32B QSA indexer requires index_head_dim=128")
    if index_tail_ring is not None:
        ring = _require_non_bool_int(index_tail_ring, "index_tail_ring")
        if ring < ratio or ring % ratio != 0:
            raise ValueError("index_tail_ring must be None or a positive multiple of compress_ratio")
    else:
        ring = None
    eff_sinks = _require_non_bool_int(n_sinks, "n_sinks")
    eff_hot = _require_non_bool_int(n_hot, "n_hot")
    if eff_sinks < 0 or eff_hot < 0:
        raise ValueError(f"n_sinks and n_hot must be non-negative; got {(eff_sinks, eff_hot)}")

    if kv_mode == "bf16":
        kv_per_head_tok = hd * elem
    else:
        kv_bits = 4 if kv_mode == "q4_quarot" else 8
        pack_d = (hd * kv_bits) // 32
        kv_per_head_tok = pack_d * 4 + 2 * (hd // gs) * elem
    kv_bytes = 2 * b * cap * h_kv * kv_per_head_tok

    has_window = (kv_mode == "q4_quarot") if bf16_window is None else bool(bf16_window and kv_mode != "bf16")
    eff_hot_cap = 64 if (has_window and b == 1 and eff_hot == 32) else eff_hot
    bf16_window_bytes = 2 * b * (eff_sinks + eff_hot_cap) * h_kv * hd * elem if has_window else 0

    idx_cap = ring if (ring is not None and cap > ring) else cap
    index_keys_bytes = b * idx_cap * d_idx * elem
    positions_bytes = b * cap * 3 * 4

    n_blocks = cap // ratio
    full_pooled_bf16 = b * n_blocks * d_idx * elem
    drop_pooled = bool(indexer_mode != "bf16" and metal_32b_available)
    if drop_pooled:
        pooled_keys_bytes = 0
        transient_pooled_bf16_bytes = (
            full_pooled_bf16 if (indexer_transient_bf16_prefill and b == 1) else 0
        )
    else:
        pooled_keys_bytes = full_pooled_bf16
        transient_pooled_bf16_bytes = 0
    indexer_32b_bytes = (
        b * n_blocks * _INDEXER_32B_BYTES_PER_BLOCK if indexer_mode != "bf16" else 0
    )
    return MtpCacheByteEstimate(
        kv_bytes=kv_bytes,
        bf16_window_bytes=bf16_window_bytes,
        index_keys_bytes=index_keys_bytes,
        positions_bytes=positions_bytes,
        pooled_keys_bytes=pooled_keys_bytes,
        transient_pooled_bf16_bytes=transient_pooled_bf16_bytes,
        indexer_32b_bytes=indexer_32b_bytes,
    )


def evaluate_mtp_two_cap_gate(
    target_bytes: int,
    mtp_estimate: MtpCacheByteEstimate | int,
    *,
    bucket_gb: int,
    policy_fraction: float = 0.78,
    wired_limit_bytes: int | None = None,
    include_transient_prefill: bool = True,
) -> MtpTwoCapDecision:
    """Evaluate whether `target_bytes + mtp_bytes <= binding_cap` for a canonical decimal bucket."""
    tgt = _require_non_bool_int(target_bytes, "target_bytes")
    if tgt < 0:
        raise ValueError(f"target_bytes must be non-negative, got {target_bytes!r}")
    if isinstance(mtp_estimate, MtpCacheByteEstimate):
        mtp_peak = mtp_estimate.peak_bytes if include_transient_prefill else mtp_estimate.steady_bytes
        mtp_steady = mtp_estimate.steady_bytes
    else:
        mtp_val = _require_non_bool_int(mtp_estimate, "mtp_estimate")
        if mtp_val < 0:
            raise ValueError(f"mtp_estimate must be non-negative, got {mtp_estimate!r}")
        mtp_peak = mtp_val
        mtp_steady = mtp_val
    pf, _ = _validate_policy_fraction(policy_fraction)
    binding_cap, binding_source, wired_cap, decimal_cap = two_cap_bucket_bytes(
        bucket_gb,
        policy_fraction=pf,
        wired_limit_bytes=wired_limit_bytes,
    )
    projected = tgt + mtp_peak
    return MtpTwoCapDecision(
        allow_mtp=(projected <= binding_cap),
        bucket_gb=int(bucket_gb),
        policy_fraction=pf,
        wired_cap_bytes=wired_cap,
        decimal_cap_bytes=decimal_cap,
        binding_cap_bytes=binding_cap,
        binding_source=binding_source,
        target_bytes=tgt,
        mtp_bytes=mtp_peak,
        mtp_steady_bytes=mtp_steady,
        projected_total_bytes=projected,
        headroom_bytes=binding_cap - projected,
        target_fits_alone=(tgt <= binding_cap),
    )


def evaluate_mtp_two_cap_buckets(
    target_bytes: int,
    mtp_estimate: MtpCacheByteEstimate | int,
    *,
    buckets_gb: Sequence[int] = DECIMAL_MEMORY_BUCKETS_GB,
    policy_fraction: float = 0.78,
    wired_limit_bytes: int | None = None,
    include_transient_prefill: bool = True,
) -> dict[int, MtpTwoCapDecision]:
    """Evaluate `evaluate_mtp_two_cap_gate` across the `8/16/24/36/48 GB` decimal buckets."""
    return {
        int(gb): evaluate_mtp_two_cap_gate(
            target_bytes,
            mtp_estimate,
            bucket_gb=gb,
            policy_fraction=policy_fraction,
            wired_limit_bytes=wired_limit_bytes,
            include_transient_prefill=include_transient_prefill,
        )
        for gb in buckets_gb
    }


def _current_metal_active_bytes() -> int:
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return 0
    fn = getattr(mx, "get_active_memory", None)
    return int(fn()) if callable(fn) else 0


def check_mtp_two_cap(
    config: Any,
    capacity: int,
    *,
    target_capacity: int | None = None,
    target_bytes: int | None = None,
    kv_mode: str = "bf16",
    indexer_mode: str = "bf16",
    indexer_transient_bf16_prefill: bool = False,
    dtype_bytes: int = 2,
    batch_size: int = 1,
    bucket_gb: int | None = None,
    host_bytes: int | None = None,
    policy_fraction: float = 0.78,
    wired_limit_bytes: int | None = None,
    metal_32b_available: bool | None = None,
    include_transient_prefill: bool = True,
) -> MtpTwoCapDecision | None:
    """Auto-gate MTP draft-cache allocation against the active host/bucket Two-Cap ceiling.

    Returns `None` only when neither `bucket_gb` nor a positive `host_bytes` can
    be determined. Non-canonical RAM sizes (e.g. `64 GiB`) are bounded by
    `wired_policy_bytes` without artificially clamping to the `48 GB` bucket.
    """
    eff_metal = (
        bool(mx.default_device() == mx.gpu and mx.metal.is_available())
        if metal_32b_available is None
        else bool(metal_32b_available)
    )
    mtp_cap = max(_require_non_bool_int(capacity, "capacity"), 16)
    mtp_est = estimate_mtp_cache_bytes(
        mtp_cap,
        config=config,
        batch_size=batch_size,
        dtype_bytes=dtype_bytes,
        kv_mode=kv_mode,
        indexer_mode=indexer_mode,
        indexer_transient_bf16_prefill=indexer_transient_bf16_prefill,
        metal_32b_available=eff_metal,
    )
    if target_bytes is not None:
        eff_target = _require_non_bool_int(target_bytes, "target_bytes")
    else:
        eff_target = _current_metal_active_bytes()
        if target_capacity is not None:
            tgt_cap = max(_require_non_bool_int(target_capacity, "target_capacity"), 1)
            layer_types = getattr(config, "layer_types", None) or ()
            n_qsa = sum(1 for lt in layer_types if lt != "linear_attention")
            if n_qsa > 0:
                per_layer = estimate_mtp_cache_bytes(
                    tgt_cap,
                    config=config,
                    batch_size=batch_size,
                    dtype_bytes=dtype_bytes,
                    kv_mode=kv_mode,
                    indexer_mode=indexer_mode,
                    indexer_transient_bf16_prefill=indexer_transient_bf16_prefill,
                    metal_32b_available=eff_metal,
                )
                eff_target += n_qsa * (
                    per_layer.peak_bytes if include_transient_prefill else per_layer.steady_bytes
                )

    if bucket_gb is not None:
        return evaluate_mtp_two_cap_gate(
            eff_target,
            mtp_est,
            bucket_gb=bucket_gb,
            policy_fraction=policy_fraction,
            wired_limit_bytes=wired_limit_bytes,
            include_transient_prefill=include_transient_prefill,
        )

    eff_host = host_phys_memory_bytes(default=0) if host_bytes is None else _require_non_bool_int(host_bytes, "host_bytes")
    if eff_host <= 0:
        return None
    matched = match_decimal_memory_bucket_gb(eff_host)
    if matched is not None:
        return evaluate_mtp_two_cap_gate(
            eff_target,
            mtp_est,
            bucket_gb=matched,
            policy_fraction=policy_fraction,
            wired_limit_bytes=wired_limit_bytes,
            include_transient_prefill=include_transient_prefill,
        )
    pf, _ = _validate_policy_fraction(policy_fraction)
    rounded_gib = max(1, int(round(eff_host / float(1 << 30))))
    wired_cap = wired_policy_bytes(rounded_gib)
    if wired_limit_bytes is not None:
        wl = _require_non_bool_int(wired_limit_bytes, "wired_limit_bytes")
        if wl < 0:
            raise ValueError(f"wired_limit_bytes must be non-negative, got {wired_limit_bytes!r}")
        if wl > 0:
            wired_cap = min(wired_cap, wl)
    mtp_used = mtp_est.peak_bytes if include_transient_prefill else mtp_est.steady_bytes
    projected = eff_target + mtp_used
    return MtpTwoCapDecision(
        allow_mtp=(projected <= wired_cap),
        bucket_gb=rounded_gib,
        policy_fraction=pf,
        wired_cap_bytes=wired_cap,
        decimal_cap_bytes=None,
        binding_cap_bytes=wired_cap,
        binding_source="wired_policy",
        target_bytes=eff_target,
        mtp_bytes=mtp_used,
        mtp_steady_bytes=mtp_est.steady_bytes,
        projected_total_bytes=projected,
        headroom_bytes=wired_cap - projected,
        target_fits_alone=(eff_target <= wired_cap),
    )


def mtp_cache_kwargs_from_target(
    target_cache: Any,
    *,
    indexer_transient_bf16_prefill: bool | None = None,
) -> dict[str, Any]:
    """Extract resolved QSA KV and indexer kwargs from the first target QSA layer cache."""
    layers = getattr(target_cache, "layers", None)
    if layers is None:
        return {}
    for entry in layers:
        if isinstance(entry, BatchQSAKVCache):
            out: dict[str, Any] = {"kv_mode": str(entry.kv_mode)}
            indexer_mode = str(entry.indexer_mode)
            if indexer_mode != "bf16":
                out["indexer_mode"] = indexer_mode
                out["indexer_jensen_beta"] = entry.indexer_jensen_beta
                out["indexer_seed"] = entry.indexer_seed
                out["indexer_transient_bf16_prefill"] = bool(
                    getattr(entry, "_transient_bf16_prefill_init", False)
                    if indexer_transient_bf16_prefill is None
                    else indexer_transient_bf16_prefill
                )
            return out
    return {}


def _sanitize_suffix_tokens(
    tokens: Sequence[int],
    excluded_ids: AbstractSet[int],
) -> list[int]:
    """Collapse contiguous vision/control spans into a single `-1` sentinel boundary."""
    if not excluded_ids:
        return [int(t) for t in tokens]
    out: list[int] = []
    in_excluded = False
    for raw_t in tokens:
        t = int(raw_t)
        if t in excluded_ids:
            if not in_excluded:
                out.append(-1)
                in_excluded = True
        else:
            out.append(t)
            in_excluded = False
    return out

_CACHED_HOST_HW: dict[str, Any] | None = None


def clear_mtp_probe_cache() -> None:
    """Clear the cached host hardware probe (used by tests)."""
    global _CACHED_HOST_HW
    _CACHED_HOST_HW = None
    clear_mtp_breaker_hw_cache()


def _get_host_hw() -> dict[str, Any]:
    global _CACHED_HOST_HW
    if _CACHED_HOST_HW is None:
        _CACHED_HOST_HW = probe_host_hardware()
    return _CACHED_HOST_HW


def recommended_mtp_draft_k(
    batch_size: int,
    *,
    has_grammar: bool = False,
    apple10_nax: bool | None = None,
    hw: dict[str, Any] | None = None,
) -> int:
    """Select Qwen4 Lightning MTP draft depth `K` strictly at `B == 1` (`0` for `B != 1`).

    Dispatches on active batch size BEFORE probing host hardware, loading MTP weights,
    or allocating draft caches:
    - `B != 1`: returns `0` immediately (auto-bypassed to avoid 256-expert MoE verify fan-out).
    - `B == 1` on Apple10+ NAX (M5): `K = 3` (prose & constrained JSON).
    - `B == 1` on positively identified Apple9 (M4): `K = 3` (prose & constrained JSON;
      calibrated on M4 Pro Qwen4-35B-A3B oQ4e two_sync_staged to avoid `T=5` 256E MoE
      verify fan-out when `k4` acceptance is ~0%, `fs-riwi`).
    - Unknown / unsupported host: `0` (false NAX never implies M4).
    """
    if int(batch_size) != 1:
        return 0
    if apple10_nax is True:
        return 3
    info = hw if hw is not None else _get_host_hw()
    if apple10_nax is None and supports_apple10_nax(info):
        return 3
    if _is_apple9(info):
        return 3
    return 0


def _resolve_model_codec_metadata(model: Any) -> tuple[str | None, str | None]:
    """Extract optional `(codec, hot_format)` metadata from a Qwen4 model when present."""
    cfg = getattr(model, "config", None)
    codec: str | None = None
    hot_format: str | None = None

    def _non_empty_str(val: Any) -> str | None:
        if isinstance(val, str):
            stripped = val.strip()
            if stripped:
                return stripped
        return None

    omx = getattr(cfg, "omx_xort", None)
    if isinstance(omx, Mapping):
        hot_format = _non_empty_str(omx.get("hot_format"))
        codec = (
            _non_empty_str(omx.get("cold_format"))
            or _non_empty_str(omx.get("codec"))
            or _non_empty_str(omx.get("cold_codec"))
        )
        if codec is None:
            omx_fmt = _non_empty_str(omx.get("format"))
            if (omx_fmt is not None and omx_fmt.lower() == "omx_xort_v1") or (
                omx.get("xort_L") is not None
            ):
                codec = "xort_g128"
    if codec is None:
        xort_stats = getattr(model, "_xort_load_stats", None)
        if isinstance(xort_stats, Mapping):
            codec = _non_empty_str(xort_stats.get("codec"))
    if codec is None:
        l5_stats = getattr(model, "_l5_load_stats", None)
        if isinstance(l5_stats, Mapping):
            codec = _non_empty_str(l5_stats.get("codec"))
            if codec is None:
                box_bits = l5_stats.get("box_bits")
                if box_bits is not None:
                    if (
                        isinstance(box_bits, (int, np.integer))
                        and not isinstance(box_bits, (bool, np.bool_))
                        and int(box_bits) > 0
                    ):
                        codec = f"l5_box_{max(1, int(box_bits) - 1)}bpw"
                else:
                    cnt = l5_stats.get("loaded_l5_layer_count")
                    if (
                        isinstance(cnt, (int, np.integer))
                        and not isinstance(cnt, (bool, np.bool_))
                        and int(cnt) > 0
                    ):
                        codec = "l5_box_g64"
    if codec is None:
        quant = getattr(cfg, "quantization", None)
        if isinstance(quant, Mapping):
            mode = _non_empty_str(quant.get("mode"))
            mode_l = mode.lower() if mode is not None else ""
            bits = quant.get("bits")
            if mode_l == "mxfp4":
                codec = "mxfp4"
            elif (
                isinstance(bits, (int, np.integer))
                and not isinstance(bits, (bool, np.bool_))
                and int(bits) > 0
            ):
                codec = f"{mode_l}_q{int(bits)}" if mode_l else f"q{int(bits)}"
    return codec, hot_format


def recommended_mtp_breaker_config(
    *,
    has_grammar: bool = False,
    single_submission: bool = False,
    apple10_nax: bool | None = None,
    hw: Mapping[str, Any] | None = None,
    deferred_replay: bool = False,
    codec: str | None = None,
    hot_format: str | None = None,
    k_cfg: int | None = None,
    dram_bw_gbs: float | None = None,
    is_moe: bool = False,
    reprobe_after_tokens: int | None = DEFAULT_REPROBE_AFTER_TOKENS,
    probe_rounds: int = 2,
    probe_draft_k: int | None = None,
    backoff_multiplier: float = 2.0,
    max_reprobe_after_tokens: int | None = None,
    min_probe_tokens_per_round: float | None = None,
) -> MtpCircuitBreakerConfig:
    """Return chip-, mode-, replay-, codec-, horizon-, BW-, and MoE-aware breaker thresholds for `auto` MTP."""
    return _shared_recommended_mtp_breaker_config(
        has_grammar=has_grammar,
        single_submission=single_submission,
        apple10_nax=apple10_nax,
        hw=hw if (hw is not None or apple10_nax is not None) else _get_host_hw(),
        deferred_replay=deferred_replay,
        codec=codec,
        hot_format=hot_format,
        k_cfg=k_cfg,
        dram_bw_gbs=dram_bw_gbs,
        is_moe=is_moe,
        reprobe_after_tokens=reprobe_after_tokens,
        probe_rounds=probe_rounds,
        probe_draft_k=probe_draft_k,
        backoff_multiplier=backoff_multiplier,
        max_reprobe_after_tokens=max_reprobe_after_tokens,
        min_probe_tokens_per_round=min_probe_tokens_per_round,
    )


def can_use_single_submission_mtp(model: Qwen4LanguageModel) -> bool:
    """True iff token embeddings and every active PLE table support device-side lookup with zero host token read."""
    embed = getattr(model, "embed_tokens", None)
    if isinstance(embed, MMapEmbeddingTable):
        return False
    if embed is not None and hasattr(embed, "is_device_readable"):
        if not bool(getattr(embed, "is_device_readable", False)):
            return False
    ple_layers = [
        i
        for i, layer in enumerate(model.layers)
        if getattr(layer, "ple", None) is not None
    ]
    if not ple_layers:
        return True
    tables = getattr(model, "ple_embeddings", None) or {}
    return all(
        i in tables and bool(getattr(tables[i], "is_device_readable", False))
        for i in ple_layers
    )


def _embed_model_tokens(
    model: Any,
    tokens: mx.array,
    *,
    host_token_ids: np.ndarray | Sequence[int] | None = None,
) -> mx.array:
    """Embed `tokens` via `model._embed_tokens(..., host_token_ids=...)` with safe mock fallback."""
    embed_fn = getattr(model, "_embed_tokens", None)
    if callable(embed_fn):
        return embed_fn(tokens, host_token_ids=host_token_ids)
    if host_token_ids is not None and isinstance(
        getattr(model, "embed_tokens", None), MMapEmbeddingTable
    ):
        return model.embed_tokens(tokens, host_token_ids=host_token_ids)
    return model.embed_tokens(tokens)


def _call_mtp_step(
    model: Any,
    emb: mx.array,
    streams: mx.array,
    cache: Any,
    rot_pos: int,
) -> tuple[mx.array, mx.array]:
    """Invoke `model.mtp` for a `T == 1` step, eliding `position_ids` strictly on verified fast-B1 paths."""
    mtp = model.mtp
    rot_i = int(rot_pos)
    if (
        type(mtp) is Qwen4MTPModule
        and isinstance(cache, BatchQSAKVCache)
        and int(cache.left_padding[0]) == 0
        and rot_i
        == int(cache.offsets[0])
        + int(getattr(cache, "shared_prefix_len", 0))
        + int(getattr(cache, "rope_offset_delta", 0))
        and mtp.can_use_fast_b1(emb, streams, cache)
    ):
        return mtp(emb, streams, cache=cache, position_ids=None)
    return mtp(
        emb,
        streams,
        cache=cache,
        position_ids=mx.array([[rot_i]], dtype=mx.int32),
    )


class _MtpDraftTracker:
    """Manage MTP QSA physical/rotary offsets, warmup pairs, bounded `LazyMtpCatchupTracker`, and atomic rollback."""

    def __init__(
        self,
        model: Qwen4LanguageModel,
        capacity: int,
        *,
        max_pending_catchup: int = 64,
        kv_mode: str = "bf16",
        indexer_mode: str = "bf16",
        indexer_jensen_beta: float | None = None,
        indexer_seed: int | None = None,
        indexer_transient_bf16_prefill: bool = False,
    ) -> None:
        if model.mtp is None:
            raise ValueError("MTP tracker requires model.mtp to be loaded")
        eff_capacity = _require_non_bool_int(capacity, "capacity")
        eff_max_pending = _require_non_bool_int(
            max_pending_catchup, "max_pending_catchup"
        )
        if eff_max_pending <= 0:
            raise ValueError(
                f"max_pending_catchup must be positive, got {max_pending_catchup}"
            )
        self.model = model
        make_cache_fn = model.mtp.make_cache
        cache_kw: dict[str, Any] = {}
        for name, (val, default_val) in (
            ("kv_mode", (kv_mode, "bf16")),
            ("indexer_mode", (indexer_mode, "bf16")),
            ("indexer_jensen_beta", (indexer_jensen_beta, None)),
            ("indexer_seed", (indexer_seed, None)),
            ("indexer_transient_bf16_prefill", (bool(indexer_transient_bf16_prefill), False)),
        ):
            if val != default_val or _accepts_kwarg(make_cache_fn, name):
                cache_kw[name] = val
        self.cache = make_cache_fn(
            max(eff_capacity, 16),
            batch_size=1,
            dtype=model._activation_dtype(),
            **cache_kw,
        )
        self.max_pending_catchup: int = eff_max_pending
        self._catchup = LazyMtpCatchupTracker(max_pending=eff_max_pending)
        self._saved_phys: int | None = None
        self._saved_pending: list[PendingMtpPair] | None = None
        self._saved_catchup_calls: int = 0
        self._saved_catchup_tokens: int = 0

    @property
    def pending_pairs(self) -> list[PendingMtpPair]:
        return self._catchup.pending_pairs

    @pending_pairs.setter
    def pending_pairs(self, items: Sequence[Any]) -> None:
        self._catchup.pending_pairs = [
            p
            if isinstance(p, PendingMtpPair)
            else PendingMtpPair(int(p[0]), p[1], int(p[2]))
            for p in items
        ]

    @property
    def catchup_calls(self) -> int:
        return self._catchup.catchup_calls

    @catchup_calls.setter
    def catchup_calls(self, val: int) -> None:
        self._catchup.catchup_calls = int(val)

    @property
    def catchup_tokens(self) -> int:
        return self._catchup.catchup_tokens

    @catchup_tokens.setter
    def catchup_tokens(self, val: int) -> None:
        self._catchup.catchup_tokens = int(val)

    @property
    def auto_flushes(self) -> int:
        return self._catchup.auto_flushes

    @auto_flushes.setter
    def auto_flushes(self, val: int) -> None:
        self._catchup.auto_flushes = int(val)

    def free_columns(self) -> int:
        return max(0, int(self.cache.cap) - int(self.cache.offsets[0]))

    def release_prefill_pooled_bf16(self) -> int:
        """Free transient BF16 `pooled_keys` on the MTP draft cache after prefill."""
        rel = getattr(self.cache, "release_prefill_pooled_bf16", None)
        return int(rel()) if callable(rel) else 0

    def warm_chunk(
        self,
        token_ids: Sequence[int],
        target_streams: mx.array,
        start_rotary_pos: int,
    ) -> None:
        """Warm MTP cache with shifted `(embed(tok[i]), target_streams[:, i])` at rotary positions."""
        t = len(token_ids)
        if t <= 0:
            return
        tok_np = np.asarray([list(token_ids)], dtype=np.int32)
        tok_mx = mx.array(tok_np, dtype=mx.int32)
        emb = _embed_model_tokens(self.model, tok_mx, host_token_ids=tok_np)
        if t == 1:
            _call_mtp_step(
                self.model, emb, target_streams, self.cache, int(start_rotary_pos)
            )
        else:
            pos_mx = mx.arange(
                int(start_rotary_pos), int(start_rotary_pos) + t, dtype=mx.int32
            )[None, :]
            self.model.mtp(emb, target_streams, cache=self.cache, position_ids=pos_mx)

    def warm_chunk_embeds(
        self,
        embeds: mx.array,
        target_streams: mx.array,
        position_ids: mx.array,
    ) -> None:
        """Warm MTP cache with pre-spliced multimodal embeddings and explicit 1D/3D rotary positions."""
        if int(embeds.shape[1]) <= 0:
            return
        self.model.mtp(embeds, target_streams, cache=self.cache, position_ids=position_ids)

    def _trim_cache_to(self, target_phys: int) -> None:
        cur_phys = int(self.cache.offsets[0])
        drop = cur_phys - int(target_phys)
        if drop > 0:
            applied = self.cache.trim(drop, slot_ids=(0,))
            applied_int = applied[0] if isinstance(applied, tuple) else int(applied)
            if applied_int != drop:
                raise RuntimeError(
                    f"MTP cache rollback trim applied {applied_int}, expected {drop}"
                )

    def _warm_mtp_batch(
        self,
        toks: list[int],
        streams: mx.array,
        positions: list[int],
        _need_reset: bool,
        *,
        async_eval: bool = False,
    ) -> None:
        pre_phys = int(self.cache.offsets[0])
        try:
            tok_np = np.asarray([toks], dtype=np.int32)
            emb = _embed_model_tokens(
                self.model, mx.array(tok_np, dtype=mx.int32), host_token_ids=tok_np
            )
            if len(toks) == 1:
                res = _call_mtp_step(
                    self.model, emb, streams, self.cache, int(positions[0])
                )
            else:
                pos_mx = mx.array([positions], dtype=mx.int32)
                res = self.model.mtp(emb, streams, cache=self.cache, position_ids=pos_mx)
            if async_eval:
                out_h = res[1] if isinstance(res, tuple) and len(res) >= 2 else res
                if isinstance(out_h, mx.array):
                    mx.async_eval(out_h)
        except BaseException:
            self._trim_cache_to(pre_phys)
            raise

    def flush_pending(self, *, async_eval: bool = False) -> int:
        """Flush all queued `(tok, prev_stream, rot_pos)` pairs in ONE batched MTP forward pass."""
        return self._catchup.flush(
            lambda toks, streams, positions, need_reset: self._warm_mtp_batch(
                toks, streams, positions, need_reset, async_eval=async_eval
            )
        )

    def enqueue_committed_pairs(
        self,
        committed_inputs: Sequence[int],
        seed_streams: mx.array,
        target_streams: mx.array,
        round_start_pos: int,
        *,
        max_pending: int | None = None,
    ) -> int:
        """Queue committed `(tok, prev_stream, rot_pos)` pairs with <=64-tok auto-flush-on-full."""
        if max_pending is None:
            limit = self.max_pending_catchup
        else:
            limit = _require_non_bool_int(max_pending, "max_pending")
            if limit <= 0:
                raise ValueError(f"max_pending must be positive, got {max_pending}")
        n_new = len(committed_inputs)
        if n_new <= 0:
            return 0
        pre_phys = int(self.cache.offsets[0])
        pre_pending = list(self._catchup.pending_pairs)
        pre_catchup_calls = self._catchup.catchup_calls
        pre_catchup_tokens = self._catchup.catchup_tokens
        pre_auto_flushes = self._catchup.auto_flushes
        prev_limit = self._catchup.max_pending
        self._catchup.max_pending = limit
        try:
            streams_seq = [
                seed_streams if idx_p == 0 else target_streams[:, idx_p - 1 : idx_p, :]
                for idx_p in range(n_new)
            ]
            self._catchup.enqueue_many(
                committed_inputs,
                streams_seq,
                int(round_start_pos) - 1,
                auto_flush_fn=lambda toks, streams, positions, need_reset: self._warm_mtp_batch(
                    toks, streams, positions, need_reset, async_eval=True
                ),
            )
            return int(self._catchup.catchup_tokens - pre_catchup_tokens)
        except BaseException:
            self._trim_cache_to(pre_phys)
            self._catchup.pending_pairs = pre_pending
            self._catchup.catchup_calls = pre_catchup_calls
            self._catchup.catchup_tokens = pre_catchup_tokens
            self._catchup.auto_flushes = pre_auto_flushes
            raise
        finally:
            self._catchup.max_pending = prev_limit

    def begin_round(self) -> None:
        """Save round-start boundary and lazily flush any pending committed pairs."""
        self._saved_phys = int(self.cache.offsets[0])
        self._saved_pending = list(self._catchup.pending_pairs)
        self._saved_catchup_calls = self._catchup.catchup_calls
        self._saved_catchup_tokens = self._catchup.catchup_tokens
        try:
            self.flush_pending(async_eval=False)
        except BaseException:
            self.rollback()
            raise

    def commit(
        self,
        *,
        fed_inputs: Sequence[int],
        committed_inputs: Sequence[int],
        round_seed_stream: mx.array,
        target_streams: mx.array,
        round_start_pos: int,
    ) -> None:
        """Keep common prefix of `fed_inputs` and `committed_inputs`, trim rest, queue repairs."""
        if self._saved_phys is None or self._saved_pending is None:
            raise RuntimeError("MTP tracker commit called without begin_round")
        n_flushed = len(self._saved_pending)
        draft_base_phys = self._saved_phys + n_flushed
        common = 0
        limit = min(len(fed_inputs), len(committed_inputs))
        while common < limit and int(fed_inputs[common]) == int(
            committed_inputs[common]
        ):
            common += 1
        cur_phys = int(self.cache.offsets[0])
        target_phys = draft_base_phys + common
        drop = cur_phys - target_phys
        if drop < 0:
            raise RuntimeError(
                f"MTP cache physical offset {cur_phys} < target {target_phys}"
            )
        if drop > 0:
            applied = self.cache.trim(drop, slot_ids=(0,))
            applied_int = applied[0] if isinstance(applied, tuple) else int(applied)
            if applied_int != drop:
                raise RuntimeError(
                    f"MTP cache trim applied {applied_int}, expected {drop}"
                )
        new_pending: list[PendingMtpPair] = []
        for idx in range(common, len(committed_inputs)):
            tok = int(committed_inputs[idx])
            if idx == 0:
                stream_i = round_seed_stream
                rot_pos = int(round_start_pos) - 1
            else:
                stream_i = target_streams[:, idx - 1 : idx, :]
                rot_pos = int(round_start_pos) + idx - 1
            new_pending.append(PendingMtpPair(tok, stream_i, rot_pos))
        self._catchup.pending_pairs = new_pending
        self._saved_phys = None
        self._saved_pending = None

    def rollback(self) -> None:
        """Atomically restore MTP QSA physical offset and pending pairs to round start."""
        if self._saved_phys is None:
            return
        self._trim_cache_to(self._saved_phys)
        if self._saved_pending is not None:
            self._catchup.pending_pairs = list(self._saved_pending)
        self._catchup.catchup_calls = self._saved_catchup_calls
        self._catchup.catchup_tokens = self._saved_catchup_tokens
        self._saved_phys = None
        self._saved_pending = None


def _free_target_columns(cache: Qwen4Cache) -> int:
    caps = [
        int(layer_cache.cap) - int(layer_cache.offsets[0])
        for layer_cache in cache.layers
        if isinstance(layer_cache, BatchQSAKVCache)
    ]
    return min(caps) if caps else 1_000_000


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True if `fn` accepts keyword argument `name` or `**kwargs`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _stop_reason(state: Qwen4B1State, picked: int) -> str:
    if (
        state.phase == "think"
        and state.think_close_id is not None
        and picked == state.think_close_id
    ):
        return "think_close"
    return "stop"


def _draft_suffix_candidates(
    suffix_drafter: SessionSuffixTree,
    draft_ctx: Sequence[int],
    *,
    suffix_avail: int,
    m_pend: int,
    eff_suffix_max_k: int,
    eff_suffix_min_match_len: int,
    ewma_suffix_p: float,
    matcher: Any,
    stop_ids: AbstractSet[int],
    helper: Any,
    vocab_size: int,
    new_to_old: np.ndarray | None,
    old_to_new: np.ndarray | None,
) -> list[int]:
    """Build MoE Dinkelbach-optimal linear suffix drafts with zero-clone `WhitespaceGuard` preservation."""
    if suffix_avail < 1 or not draft_ctx or int(draft_ctx[-1]) < 0:
        return []
    with preserve_whitespace_guards(matcher):
        cand = suffix_drafter.draft_tree(
            draft_ctx,
            budget=1 + suffix_avail,
            matcher=matcher,
            stop_token_ids=stop_ids,
            json_gram=helper,
            vocab_size=vocab_size,
            new_to_old=new_to_old,
            old_to_new=old_to_new,
            strict_ff_boundary=False,
            auto_sync=False,
            linear_only=True,
        )

    if cand.num_drafts <= 0 or cand.match_len < eff_suffix_min_match_len:
        return []
    raw_drafts = [int(t) for t in cand.tokens[1:]]
    p_hat = min(0.97, max(0.0, 0.5 * ewma_suffix_p + 0.5 * float(cand.confidence)))
    w_opt = select_dinkelbach_draft_len(
        p_hat,
        min(len(raw_drafts), suffix_avail),
        cost_curve=MOE_C_TGT,
        max_w=eff_suffix_max_k,
        base_rows=m_pend,
        fixed_overhead=MOE_CPU_SUFFIX_COST,
    )
    return raw_drafts[:w_opt] if w_opt > 0 else []


def _iter_decode_mtp(
    engine: FastQwen4Engine,
    state: Qwen4B1State,
    *,
    draft_k: int,
    mtp_tracker: _MtpDraftTracker | None = None,
    require_single_submission: bool = False,
    adaptive_circuit_breaker: bool = False,
    breaker_config: MtpCircuitBreakerConfig | None = None,
    deferred_replay: bool | None = None,
    ff_splice: bool | None = None,
    ple_packed_caches: dict[int, Any] | None = None,
    suffix_drafter: SessionSuffixTree | None = None,
    preserve_session: bool = False,
    suffix_max_draft_k: int = MOE_SUFFIX_MAX_DRAFT_K,
    suffix_min_match_len: int = MOE_SUFFIX_MIN_MATCH_LEN,
    cascade_hysteresis_k0: int = 1,
    max_pending_catchup: int = 64,
    suffix_excluded_ids: AbstractSet[int] | None = None,
) -> Iterator[tuple[list[int], GenerationItem | None]]:
    """Stream verified token batches for exact `B == 1` Lightning MTP (+ optional `SessionSuffixTree` cascade)."""
    if state.temperature > 0.0:
        raise ValueError("Lightning MTP requires greedy decoding (temperature == 0.0)")
    if state.telemetry is not None:
        raise ValueError("Lightning MTP does not run when telemetry collection is enabled")
    if ple_packed_caches is not None and not isinstance(ple_packed_caches, dict):
        raise TypeError(
            "ple_packed_caches must be a dict or None; "
            f"got {type(ple_packed_caches).__name__}"
        )
    k_cfg = _require_non_bool_int(draft_k, "draft_k")
    if not (1 <= k_cfg <= MAX_MTP_DRAFT_K):
        raise ValueError(
            f"draft_k must be in [1, {MAX_MTP_DRAFT_K}]; got {draft_k}"
        )
    eff_suffix_max_k = _require_non_bool_int(suffix_max_draft_k, "suffix_max_draft_k")
    if not (1 <= eff_suffix_max_k <= MOE_SUFFIX_MAX_DRAFT_K):
        raise ValueError(
            f"suffix_max_draft_k must be in [1, {MOE_SUFFIX_MAX_DRAFT_K}]; got {suffix_max_draft_k}"
        )
    eff_suffix_min_match_len = max(
        2, _require_non_bool_int(suffix_min_match_len, "suffix_min_match_len")
    )
    eff_hysteresis_k0 = _require_non_bool_int(
        cascade_hysteresis_k0, "cascade_hysteresis_k0"
    )
    if eff_hysteresis_k0 < 1:
        raise ValueError(
            f"cascade_hysteresis_k0 must be >= 1; got {cascade_hysteresis_k0}"
        )
    eff_max_pending_catchup = _require_non_bool_int(
        max_pending_catchup, "max_pending_catchup"
    )
    if eff_max_pending_catchup < 1:
        raise ValueError(
            f"max_pending_catchup must be >= 1; got {max_pending_catchup}"
        )
    eff_excluded_suffix_ids: frozenset[int] = (
        _QWEN4_VISION_TOKEN_IDS
        if suffix_excluded_ids is None
        else (frozenset(int(t) for t in suffix_excluded_ids) | _QWEN4_VISION_TOKEN_IDS)
    )

    with engine._lock:
        if engine._closed:
            raise RuntimeError("Qwen4 engine is closed")
        model = engine.model
        if model.mtp is None:
            raise RuntimeError("Qwen4 MTP module is not loaded")

        helper = state.grammar
        matcher = state.matcher
        stop_ids = state.stop_ids
        cache = state.cache
        if deferred_replay is None:
            # fs-9sq4: keep B=1 FP32/BF16 on exact_order=True (100% baseline B=1 throughput & 0.0 ULP);
            # auto-enable deferred ReplaySSM on RAM-constrained quantized GDN states (int8_ef4/int8_blk32)
            # to eliminate per-round requantization drift across MTP verify/rollback cycles.
            eff_deferred_replay = any(
                getattr(lc, "state_mode", None) in ("int8_blk32", "int8_ef4")
                for lc in cache.layers
            )
        else:
            eff_deferred_replay = bool(deferred_replay)
        eff_verify_exact = not eff_deferred_replay
        eff_ff_splice = _resolve_mtp_ff_splice(
            ff_splice,
            temperature=state.temperature,
            telemetry=state.telemetry,
        )
        single_sub = can_use_single_submission_mtp(model)
        if helper is None and require_single_submission and not single_sub:
            raise RuntimeError(
                "Single-submission MTP prose path requires a device-readable PLE backend"
            )

        mode = (
            "constrained_walker"
            if helper is not None
            else ("single_submission" if single_sub else "two_sync_staged")
        )
        det_mode = bool(getattr(engine, "deterministic", False))
        if det_mode:
            adaptive_circuit_breaker = False
            breaker_config = None
            suffix_drafter = None
        breaker: _MtpCircuitBreaker | None = None
        if adaptive_circuit_breaker or breaker_config is not None:
            if breaker_config is not None:
                eff_breaker_cfg = breaker_config
            else:
                model_codec, model_hot_format = _resolve_model_codec_metadata(model)
                # Constrained walker still syncs `cands_mx` before verify, so keep
                # `single_submission=False` whenever `helper is not None`.
                eff_breaker_cfg = recommended_mtp_breaker_config(
                    has_grammar=(helper is not None),
                    single_submission=bool(helper is None and single_sub),
                    deferred_replay=eff_deferred_replay,
                    codec=model_codec,
                    hot_format=model_hot_format,
                    k_cfg=k_cfg,
                    is_moe=True,
                )
            breaker = _MtpCircuitBreaker(eff_breaker_cfg)

        router = CascadeRouterState(
            hysteresis_k0=eff_hysteresis_k0,
            mtp_breaker=breaker,
        )
        ewma_suffix_p: float = 0.85
        max_lq_observed: int = 1
        max_suffix_lq_observed: int = 0

        mtp_stats: dict[str, Any] = {
            "mode": mode,
            "deterministic": det_mode,
            "single_submission": bool(helper is None and single_sub),
            "draft_k": k_cfg,
            "rounds": 0,
            "drafted": 0,
            "accepted": 0,
            "ordinary_steps": 0,
            "penalty_fallbacks": 0,
            "ff_bypassed": 0,
            "ff_spliced": 0,
            "ff_prefix_flushes": 0,
            "circuit_breaker_enabled": bool(breaker is not None),
            "circuit_breaker_state": (breaker.state if breaker is not None else None),
            "circuit_breaker_tripped": False,
            "circuit_breaker_trip_round": None,
            "circuit_breaker_reason": None,
            "circuit_breaker_last_reason": None,
            "circuit_breaker_trip_count": 0,
            "circuit_breaker_reprobes": 0,
            "circuit_breaker_recoveries": 0,
            "circuit_breaker_truncated_skipped": 0,
            "circuit_breaker_threshold": (
                breaker.config.min_tokens_per_round if breaker is not None else None
            ),
            "circuit_breaker_trailing_tpr": None,
            "deferred_replay": eff_deferred_replay,
            "cascade_enabled": bool(suffix_drafter is not None),
            "suffix_max_draft_k": eff_suffix_max_k if suffix_drafter is not None else 0,
            "suffix_rounds": 0,
            "suffix_drafted": 0,
            "suffix_accepted": 0,
            "mtp_rounds": 0,
            "mtp_drafted": 0,
            "mtp_accepted": 0,
            "k0_steps": 0,
            "hysteresis_suppressed_steps": 0,
            "transitions_suffix_to_mtp": 0,
            "transitions_mtp_to_suffix": 0,
            "mtp_catchup_calls": 0,
            "mtp_catchup_tokens": 0,
            "mtp_auto_flushes": 0,
            "max_lq_observed": 1,
            "max_suffix_lq_observed": 0,
            "suffix_ring_bytes": (
                int(suffix_drafter.memory_bytes()) if suffix_drafter is not None else 0
            ),
        }
        engine.last_mtp_stats = mtp_stats
        if suffix_drafter is not None and not preserve_session:
            suffix_drafter.reset_session()

        output = list(state.output_ids)
        init_out_len = len(output)
        context = list(state.context_ids)
        remaining = int(state.remaining_tokens)
        p = int(state.next_position)
        seed_streams = state.last_streams.reshape(1, 1, -1)
        reason = "length"

        # Step 0: Check immediate completion or emit the initial unfed anchor `a`.
        anchor: int | None = None
        if remaining > 0 and (matcher is None or not matcher.is_stopped()):
            mixed_0 = model.hyper_connection_mixer(seed_streams, exact=True)[:, 0, :]
            picked_0, _ = engine._choose(
                mixed_0[0],
                output,
                helper,
                matcher,
                temperature=0.0,
                top_p=state.top_p,
                rng=state.rng,
                telemetry=False,
                loop_abort=state.loop_abort,
            )
            vsz_m0 = int(getattr(engine.tokenizer, "vocab_size", 0) or 0) or None
            if picked_0 < 0:
                reason = "invalid_logits"
            elif matcher is not None and not validate_token_non_poisoning(
                matcher, picked_0, vocab_size=vsz_m0
            ):
                reason = "no_valid_token"
            elif picked_0 in stop_ids:
                raw_stop = _stop_reason(state, picked_0)
                reason = (
                    resolve_grammar_termination(
                        matcher,
                        emitted_len=len(output),
                        max_tokens=len(output) + max(0, remaining),
                        hit_eos=True,
                    )
                    if (matcher is not None and raw_stop == "stop")
                    else raw_stop
                )
            elif matcher is not None and not consume_tokens_non_poisoning(
                matcher, [picked_0], allow_guard_fail_open=True, vocab_size=vsz_m0
            ):
                reason = "no_valid_token"
            else:
                output.append(picked_0)
                remaining -= 1
                if state.loop_abort and _is_repeat_abort(
                    output, matcher, engine.tokenizer
                ):
                    reason = "loop"
                elif matcher is not None and matcher.is_stopped():
                    reason = resolve_grammar_termination(
                        matcher,
                        emitted_len=len(output),
                        max_tokens=len(output) + max(0, remaining),
                        hit_eos=False,
                    )
                elif remaining <= 0:
                    reason = "stop" if grammar_is_clean_stop(matcher) else "length"
                else:
                    anchor = int(picked_0)
        elif grammar_is_clean_stop(matcher) and (
            helper is None or len(output) >= len(helper.upfront_ff)
        ):
            reason = "stop"

        if anchor is None:
            if (
                reason == "length"
                and grammar_is_clean_stop(matcher)
                and (helper is None or len(output) >= len(helper.upfront_ff))
            ):
                reason = "stop"
            new_step0 = output[init_out_len:]
            if suffix_drafter is not None:
                if preserve_session:
                    suffix_drafter.begin_request(
                        _sanitize_suffix_tokens(
                            context + new_step0, eff_excluded_suffix_ids
                        )
                    )
                else:
                    suffix_drafter.reset_session()
            if new_step0:
                yield list(new_step0), None
            text = engine.tokenizer.decode(output, skip_special_tokens=True)
            yield [], GenerationItem(text, output, reason, None)
            return

        yield [int(anchor)], None

        tracker = mtp_tracker or _MtpDraftTracker(
            model,
            max(remaining + MAX_MTP_DRAFT_K + 4, 16),
            max_pending_catchup=eff_max_pending_catchup,
            **mtp_cache_kwargs_from_target(
                state.cache, indexer_transient_bf16_prefill=False
            ),
        )
        rel_mtp = getattr(tracker, "release_prefill_pooled_bf16", None)
        if callable(rel_mtp):
            rel_mtp()
        explicit_ple_caches = ple_packed_caches is not None
        if not explicit_ple_caches:
            get_ple_caches = getattr(engine, "_get_ple_packed_caches", None)
            resolved = get_ple_caches() if callable(get_ple_caches) else None
            ple_packed_caches = resolved if isinstance(resolved, dict) else None
        ple_cache_kw: dict[str, Any] = (
            {"ple_packed_caches": ple_packed_caches}
            if ple_packed_caches
            and (
                explicit_ple_caches
                or _accepts_kwarg(
                    getattr(model, "forward_verify_mtp", None), "ple_packed_caches"
                )
            )
            else {}
        )
        ple_hidden_kw: dict[str, Any] = (
            {"ple_packed_caches": ple_packed_caches}
            if ple_packed_caches
            and (
                explicit_ple_caches
                or _accepts_kwarg(
                    getattr(model, "forward_hidden", None), "ple_packed_caches"
                )
            )
            else {}
        )
        remap_mx = (
            mx.array(engine.new_to_old, dtype=mx.int32)
            if model.sample_indices is not None
            else None
        )
        walker: _ConstrainedMtpWalker | None = None
        if helper is not None:
            t3, t2 = build_prompt_ngrams(context)
            walker = _ConstrainedMtpWalker(
                matcher,
                model.config.vocab_size,
                stop_ids,
                t3,
                t2,
                ff_splice=eff_ff_splice,
            )

        has_cold_head = (
            model.sample_indices is not None
            and getattr(model, "_cold_lm_head", None) is not None
        )
        eng_old_to_new = getattr(engine, "old_to_new", None)
        model_vocab_sz = int(model.config.vocab_size)
        suffix_n2o = None if has_cold_head else getattr(engine, "new_to_old", None)
        suffix_o2n = None if has_cold_head else eng_old_to_new

        def _can_bypass_ff_tok(tid: int) -> bool:
            if tid in stop_ids or not (0 <= tid < model_vocab_sz):
                return False
            if eng_old_to_new is None:
                return True
            if 0 <= tid < len(eng_old_to_new) and int(eng_old_to_new[tid]) >= 0:
                return True
            return bool(has_cold_head)

        def _check_repeat_abort(seq: list[int]) -> bool:
            return bool(
                state.loop_abort and _is_repeat_abort(seq, matcher, engine.tokenizer)
            )

        pending_tokens: list[int] = [int(anchor)]
        draft_ctx: list[int] = list(context) + list(pending_tokens)
        suffix_stop_ids: frozenset[int] = stop_ids | eff_excluded_suffix_ids
        suffix_ctx: list[int] = (
            _sanitize_suffix_tokens(draft_ctx, eff_excluded_suffix_ids)
            if suffix_drafter is not None
            else []
        )
        max_verify_rows = MAX_MTP_VERIFY_ROWS if eff_verify_exact else 32
        mtp_exhausted = False
        breaker_handoff = False
        can_reprobe = bool(breaker is not None and breaker.reprobe_enabled)
        supports_return_streams = _accepts_kwarg(
            getattr(model, "forward_hidden", None), "return_streams"
        )
        prefetched_suffix_drafts: list[int] | None = None

        def _should_keep_mtp_warm() -> bool:
            return bool(
                not mtp_exhausted
                and (breaker is None or not breaker.tripped or can_reprobe)
            )

        def _abort_reprobe_if_exhausted() -> bool:
            if mtp_exhausted and breaker is not None and breaker.is_half_open:
                if breaker.abort_reprobe("mtp_exhausted"):
                    _sync_breaker_stats()
                    return True
            return False

        def _enqueue_mtp_if_warm(
            committed_in: Sequence[int],
            seed_s: mx.array,
            target_s: mx.array,
            start_pos: int,
        ) -> None:
            nonlocal mtp_exhausted
            if not committed_in or not _should_keep_mtp_warm():
                return
            if len(committed_in) <= (
                tracker.free_columns() - len(tracker.pending_pairs)
            ):
                tracker.enqueue_committed_pairs(
                    committed_in,
                    seed_s,
                    target_s,
                    start_pos,
                    max_pending=eff_max_pending_catchup,
                )
            else:
                mtp_exhausted = True
                _abort_reprobe_if_exhausted()

        def _should_handoff_breaker() -> bool:
            # Do not hand off solely because `suffix_verify_calls == 0` (no suffix verify has
            # been tried yet). Once `consec_suffix_misses >= 4`, enter fast `T=1` decode while
            # keeping `SessionSuffixTree` in CPU standby whenever `suffix_verify_calls == 0`.
            return bool(
                breaker is not None
                and breaker.tripped
                and (suffix_drafter is None or router.consec_suffix_misses >= 4)
            )

        def _probe_suffix_drafts(m_pend_cur: int, free_tgt_cur: int) -> list[int]:
            if suffix_drafter is None:
                return []
            suffix_max_rows = min(max_verify_rows, 1 + eff_suffix_max_k)
            suffix_avail = min(
                eff_suffix_max_k,
                suffix_max_rows - m_pend_cur,
                remaining - 1,
                free_tgt_cur - m_pend_cur,
            )
            if suffix_avail < 1:
                return []
            return _draft_suffix_candidates(
                suffix_drafter,
                suffix_ctx,
                suffix_avail=suffix_avail,
                m_pend=m_pend_cur,
                eff_suffix_max_k=eff_suffix_max_k,
                eff_suffix_min_match_len=eff_suffix_min_match_len,
                ewma_suffix_p=ewma_suffix_p,
                matcher=matcher,
                stop_ids=suffix_stop_ids,
                helper=helper,
                vocab_size=model_vocab_sz,
                new_to_old=suffix_n2o,
                old_to_new=suffix_o2n,
            )

        def _sync_breaker_stats() -> None:
            if breaker is None:
                return
            mtp_stats["circuit_breaker_state"] = breaker.state
            mtp_stats["circuit_breaker_tripped"] = bool(breaker.tripped)
            mtp_stats["circuit_breaker_trip_round"] = breaker.trip_round
            mtp_stats["circuit_breaker_reason"] = breaker.trip_reason
            mtp_stats["circuit_breaker_last_reason"] = breaker.last_trip_reason
            mtp_stats["circuit_breaker_trip_count"] = breaker.trip_count
            mtp_stats["circuit_breaker_reprobes"] = breaker.reprobe_count
            mtp_stats["circuit_breaker_recoveries"] = breaker.recovery_count
            mtp_stats["circuit_breaker_truncated_skipped"] = (
                breaker.truncated_rounds_skipped
            )
            if breaker.last_trailing_tpr is not None:
                mtp_stats["circuit_breaker_trailing_tpr"] = round(
                    breaker.last_trailing_tpr, 4
                )

        def _advance_breaker_cooldown(n_tokens: int, *, allow_probe: bool) -> bool:
            if breaker is None or not breaker.tripped or not can_reprobe or n_tokens <= 0:
                return False
            free_mtp_now = tracker.free_columns() - len(tracker.pending_pairs)
            has_probe_room = bool(
                not mtp_exhausted
                and free_mtp_now >= len(pending_tokens)
                and _free_target_columns(cache) > len(pending_tokens)
            )
            entered = breaker.record_skipped_tokens(
                n_tokens,
                allow_reprobe=bool(allow_probe and has_probe_room),
            )
            if entered:
                _sync_breaker_stats()
            return entered

        def _commit_suffix_tokens(new_toks: Sequence[int]) -> None:
            if suffix_drafter is None or not new_toks:
                return
            san = _sanitize_suffix_tokens(new_toks, eff_excluded_suffix_ids)
            if san:
                suffix_ctx.extend(san)
                suffix_drafter.commit_tokens(san)

        def _sync_cascade_stats() -> None:
            _sync_breaker_stats()
            mtp_stats["suffix_rounds"] = router.suffix_verify_calls
            mtp_stats["suffix_drafted"] = router.suffix_proposed
            mtp_stats["suffix_accepted"] = router.suffix_accepted
            mtp_stats["mtp_rounds"] = router.mtp_verify_calls
            mtp_stats["mtp_drafted"] = router.mtp_proposed
            mtp_stats["mtp_accepted"] = router.mtp_accepted
            mtp_stats["k0_steps"] = router.k0_steps
            mtp_stats["hysteresis_suppressed_steps"] = router.hysteresis_suppressed_steps
            mtp_stats["transitions_suffix_to_mtp"] = router.transitions_suffix_to_mtp
            mtp_stats["transitions_mtp_to_suffix"] = router.transitions_mtp_to_suffix
            mtp_stats["mtp_catchup_calls"] = tracker.catchup_calls
            mtp_stats["mtp_catchup_tokens"] = tracker.catchup_tokens
            mtp_stats["mtp_auto_flushes"] = tracker.auto_flushes
            mtp_stats["max_lq_observed"] = max_lq_observed
            mtp_stats["max_suffix_lq_observed"] = max_suffix_lq_observed

        try:
            if suffix_drafter is not None:
                if not preserve_session:
                    suffix_drafter.reset_session()
                suffix_drafter.begin_request(suffix_ctx)
            while remaining > 0:
                if matcher is not None and matcher.is_stopped():
                    reason = resolve_grammar_termination(
                        matcher,
                        emitted_len=len(output),
                        max_tokens=len(output) + max(0, remaining),
                        hit_eos=False,
                    )
                    break

                if breaker_handoff:
                    # Circuit breaker suspended MTP drafting: continue cleanly on the fast
                    # ordinary B=1 decode path with 100% bit-exact parity, keeping
                    # `SessionSuffixTree` in CPU standby when `suffix_verify_calls == 0`
                    # and maintaining `seed_streams` / `tracker` when half-open re-probe is on.
                    if can_reprobe and not supports_return_streams:
                        mtp_exhausted = True
                    pos_matches_cache = all(
                        int(lc.offsets[0])
                        + int(getattr(lc, "shared_prefix_len", 0))
                        + int(getattr(lc, "rope_offset_delta", 0))
                        == p
                        and int(lc.left_padding[0]) == 0
                        for lc in cache.layers
                        if isinstance(lc, BatchQSAKVCache)
                    )
                    replay_flushed = False
                    while remaining > 0:
                        if matcher is not None and matcher.is_stopped():
                            reason = resolve_grammar_termination(
                                matcher,
                                emitted_len=len(output),
                                max_tokens=len(output) + max(0, remaining),
                                hit_eos=False,
                            )
                            break
                        suffix_standby = bool(
                            suffix_drafter is not None
                            and router.suffix_verify_calls == 0
                        )
                        if suffix_standby and remaining > 1:
                            cand_suffix = _probe_suffix_drafts(
                                len(pending_tokens), _free_target_columns(cache)
                            )
                            if cand_suffix:
                                prefetched_suffix_drafts = cand_suffix
                                breaker_handoff = False
                                break
                        if (
                            not replay_flushed
                            and eff_deferred_replay
                            and hasattr(cache, "flush_replay_rings")
                        ):
                            cache.flush_replay_rings()
                            replay_flushed = True
                        want_streams = bool(
                            can_reprobe
                            and not mtp_exhausted
                            and supports_return_streams
                        )
                        step_streams: mx.array | None = None
                        step_p = p
                        fed_tok: int | None = None
                        if (
                            len(pending_tokens) == 1
                            and pos_matches_cache
                            and not explicit_ple_caches
                            and not want_streams
                            and (not ple_packed_caches or bool(ple_hidden_kw))
                        ):
                            fed_tok = pending_tokens[0]
                            hidden_step = engine._decode(fed_tok, cache)
                            context.append(fed_tok)
                            p += 1
                        elif len(pending_tokens) == 1:
                            fed_tok = pending_tokens[0]
                            tok_np = np.asarray([pending_tokens], dtype=np.int32)
                            pos_kw = (
                                {}
                                if pos_matches_cache
                                else {"position_ids": mx.array([[p]], dtype=mx.int32)}
                            )
                            ret_kw: dict[str, Any] = (
                                {"return_streams": True} if want_streams else {}
                            )
                            fwd_out = model.forward_hidden(
                                mx.array(tok_np, dtype=mx.int32),
                                cache,
                                host_token_ids=tok_np,
                                **pos_kw,
                                **ple_hidden_kw,
                                **ret_kw,
                            )
                            if (
                                want_streams
                                and isinstance(fwd_out, tuple)
                                and len(fwd_out) == 2
                            ):
                                mixed_out, raw_streams = fwd_out
                                hidden_step = mixed_out[:, -1, :]
                                step_streams = raw_streams[:, -1:, :].reshape(1, 1, -1)
                                mx.async_eval(hidden_step, step_streams)
                            else:
                                if want_streams:
                                    mtp_exhausted = True
                                hidden_step = fwd_out[:, -1, :]
                                mx.async_eval(hidden_step)
                            context.append(fed_tok)
                            p += 1
                        else:
                            # Multi-token pending FF run: advance via exact `forward_verify_mtp` chunks
                            # (`<= MAX_MTP_VERIFY_ROWS`) to preserve 0.0 ULP bit-exactness with `T=1` decode.
                            hidden_step = None
                            for off in range(0, len(pending_tokens), MAX_MTP_VERIFY_ROWS):
                                chunk = pending_tokens[off : off + MAX_MTP_VERIFY_ROWS]
                                c_len = len(chunk)
                                max_lq_observed = max(max_lq_observed, c_len)
                                chunk_np = np.asarray([chunk], dtype=np.int32)
                                chunk_pos = mx.arange(
                                    p, p + c_len, dtype=mx.int32
                                )[None, :]
                                x_tail, _, tx_tail = model.forward_verify_mtp(
                                    mx.array(chunk_np, dtype=mx.int32),
                                    cache,
                                    position_ids=chunk_pos,
                                    host_token_ids=chunk_np,
                                    exact_order=True,
                                    deferred_replay=False,
                                    **ple_cache_kw,
                                )
                                try:
                                    if want_streams:
                                        mx.eval(x_tail[0], x_tail[1])  # guard: allow-eval
                                    else:
                                        mx.eval(x_tail[0])  # guard: allow-eval
                                    tx_tail.commit(c_len, chunk)
                                    if want_streams:
                                        _enqueue_mtp_if_warm(
                                            chunk, seed_streams, x_tail[1], p
                                        )
                                        if mtp_exhausted:
                                            want_streams = False
                                        else:
                                            seed_streams = x_tail[1][:, -1:, :]
                                except BaseException:
                                    tx_tail.rollback()
                                    raise
                                hidden_step = x_tail[0][:, -1, :]
                                context.extend(chunk)
                                p += c_len
                            assert hidden_step is not None
                        mtp_stats["ordinary_steps"] += 1
                        keep_ctx_fresh = bool(
                            (can_reprobe and not mtp_exhausted) or suffix_standby
                        )
                        emitted_n = 0
                        if helper is not None and matcher is not None:
                            v_tail = _verify_constrained_mtp_round(
                                matcher,
                                pending_tokens,
                                (),
                                lambda _row_idx, out_so_far: int(
                                    engine._choose(
                                        hidden_step,
                                        out_so_far,
                                        helper,
                                        matcher,
                                        temperature=0.0,
                                        top_p=state.top_p,
                                        rng=state.rng,
                                        telemetry=False,
                                        loop_abort=state.loop_abort,
                                    )[0]
                                ),
                                output_prefix=output,
                                remaining=remaining,
                                stop_ids=stop_ids,
                                stop_reason_fn=lambda tok: _stop_reason(state, tok),
                                is_repeat_abort_fn=_check_repeat_abort
                                if state.loop_abort
                                else None,
                                can_bypass_ff_fn=_can_bypass_ff_tok,
                                ff_splice=eff_ff_splice,
                                default_reason=reason,
                            )
                            staged_tail = list(v_tail["staged_output"])
                            emitted_n = len(staged_tail)
                            output.extend(staged_tail)
                            remaining -= emitted_n
                            if keep_ctx_fresh and staged_tail:
                                draft_ctx.extend(staged_tail)
                            if (
                                suffix_drafter is not None
                                and (preserve_session or keep_ctx_fresh)
                                and staged_tail
                            ):
                                _commit_suffix_tokens(staged_tail)
                            mtp_stats["ff_bypassed"] += int(v_tail["ff_bypassed"])
                            mtp_stats["ff_spliced"] += int(v_tail["ff_spliced"])
                            if staged_tail:
                                yield staged_tail, None
                            if v_tail["done"]:
                                reason = str(v_tail["reason"])
                                break
                            pending_tokens = list(v_tail["next_pending"])
                            assert pending_tokens
                        else:
                            picked, _ = engine._choose(
                                hidden_step,
                                output,
                                helper,
                                matcher,
                                temperature=0.0,
                                top_p=state.top_p,
                                rng=state.rng,
                                telemetry=False,
                                loop_abort=state.loop_abort,
                            )
                            if picked < 0:
                                reason = "invalid_logits"
                                break
                            if picked in stop_ids:
                                reason = _stop_reason(state, picked)
                                break
                            output.append(picked)
                            remaining -= 1
                            emitted_n = 1
                            if keep_ctx_fresh:
                                draft_ctx.append(picked)
                            if suffix_drafter is not None and (
                                preserve_session or keep_ctx_fresh
                            ):
                                _commit_suffix_tokens([picked])
                            yield [int(picked)], None
                            if state.loop_abort and _is_repeat_abort(
                                output, matcher, engine.tokenizer
                            ):
                                reason = "loop"
                                break
                            if remaining <= 0:
                                reason = "length"
                                break
                            pending_tokens = [int(picked)]
                        if step_streams is not None and fed_tok is not None:
                            _enqueue_mtp_if_warm(
                                [fed_tok], seed_streams, step_streams, step_p
                            )
                            seed_streams = step_streams
                        if _advance_breaker_cooldown(
                            emitted_n,
                            allow_probe=bool(
                                remaining > 1
                                and len(pending_tokens) < max_verify_rows
                            ),
                        ):
                            breaker_handoff = False
                            break
                    if breaker_handoff:
                        break
                    continue

                # When a spliced FF pending run fills/exceeds `max_verify_rows`, flush its prefix
                # in exact-verify chunks (`<= max_verify_rows`) via `forward_verify_mtp` to preserve
                # 0.0 ULP exact parity with `T=1` decode and keep cache commits transactionally atomic.
                if len(pending_tokens) >= max_verify_rows and (
                    remaining > 1 or len(pending_tokens) > max_verify_rows
                ):
                    prefix = pending_tokens[:-1]
                    for off in range(0, len(prefix), max_verify_rows):
                        chunk = prefix[off : off + max_verify_rows]
                        c_len = len(chunk)
                        max_lq_observed = max(max_lq_observed, c_len)
                        chunk_np = np.asarray([chunk], dtype=np.int32)
                        chunk_pos = mx.arange(p, p + c_len, dtype=mx.int32)[None, :]
                        x_pre, _, tx_pre = model.forward_verify_mtp(
                            mx.array(chunk_np, dtype=mx.int32),
                            cache,
                            position_ids=chunk_pos,
                            host_token_ids=chunk_np,
                            exact_order=eff_verify_exact,
                            deferred_replay=eff_deferred_replay,
                            **ple_cache_kw,
                        )
                        try:
                            mx.eval(x_pre[1])  # guard: allow-eval
                            streams_pre = x_pre[1]
                            tx_pre.commit(c_len, chunk)
                            _enqueue_mtp_if_warm(chunk, seed_streams, streams_pre, p)
                        except BaseException:
                            tx_pre.rollback()
                            raise
                        context.extend(chunk)
                        p += c_len
                        seed_streams = streams_pre[:, -1:, :]
                    pending_tokens = [pending_tokens[-1]]
                    mtp_stats["ff_prefix_flushes"] += 1

                m_pend = len(pending_tokens)
                free_target = _free_target_columns(cache)
                free_mtp = (
                    0
                    if mtp_exhausted
                    else (tracker.free_columns() - len(tracker.pending_pairs))
                )
                if not mtp_exhausted and free_mtp <= 0:
                    mtp_exhausted = True
                aborted_mid_probe = _abort_reprobe_if_exhausted()
                k_eff = min(
                    k_cfg,
                    MAX_MTP_DRAFT_K,
                    max_verify_rows - m_pend,
                    remaining - 1,
                    free_target - m_pend,
                    free_mtp - (m_pend - 1),
                )
                if breaker is not None:
                    if breaker.tripped:
                        k_eff = 0
                    elif breaker.active_draft_k_cap is not None:
                        k_eff = min(k_eff, breaker.active_draft_k_cap)

                if prefetched_suffix_drafts is not None:
                    suffix_drafts = prefetched_suffix_drafts
                    prefetched_suffix_drafts = None
                else:
                    suffix_drafts = _probe_suffix_drafts(m_pend, free_target)

                if suffix_drafter is not None:
                    route = router.choose_route(
                        suffix_drafts,
                        has_mtp=(not mtp_exhausted),
                        seed_valid=True,
                        safe_k_mtp=max(0, k_eff),
                    )
                else:
                    route = "mtp" if k_eff >= 1 else "k0"

                if (
                    route == "k0"
                    and (
                        aborted_mid_probe
                        or (
                            mtp_exhausted
                            and breaker is not None
                            and breaker.tripped
                            and breaker.trip_reason == "mtp_exhausted"
                        )
                    )
                    and _should_handoff_breaker()
                ):
                    breaker_handoff = True
                    continue

                if route == "k0":
                    # Ordinary exact step for the final token, tight boundary, hysteresis k0, or multi-pending tail.
                    verify_inputs = list(pending_tokens)
                    max_lq_observed = max(max_lq_observed, m_pend)
                    in_mx = mx.array([verify_inputs], dtype=mx.int32)
                    pos_mx = mx.arange(p, p + m_pend, dtype=mx.int32)[None, :]
                    host_ids = (
                        None
                        if (helper is None and single_sub)
                        else np.asarray([verify_inputs], dtype=np.int32)
                    )
                    x_step, am_mx, tx = model.forward_verify_mtp(
                        in_mx,
                        cache,
                        position_ids=pos_mx,
                        host_token_ids=host_ids,
                        exact_order=eff_verify_exact,
                        deferred_replay=eff_deferred_replay,
                        **ple_cache_kw,
                    )
                    matcher_consumed = 0
                    staged_to_yield: list[int] = []
                    k0_done = False
                    k0_reason = reason
                    try:
                        mx.eval(am_mx, x_step[0], x_step[1])  # guard: allow-eval
                        act_last = int(am_mx[0, m_pend - 1].item())
                        mixed_step, streams_step = x_step
                        if helper is not None and matcher is not None:
                            v_ord = _verify_constrained_mtp_round(
                                matcher,
                                pending_tokens,
                                (),
                                lambda row_idx, out_so_far: _choose_verify_row(
                                    engine,
                                    mixed_step[0, row_idx],
                                    act_last,
                                    out_so_far,
                                    helper,
                                    matcher,
                                    state,
                                    mtp_stats,
                                ),
                                output_prefix=output,
                                remaining=remaining,
                                stop_ids=stop_ids,
                                stop_reason_fn=lambda tok: _stop_reason(state, tok),
                                is_repeat_abort_fn=_check_repeat_abort
                                if state.loop_abort
                                else None,
                                can_bypass_ff_fn=_can_bypass_ff_tok,
                                ff_splice=eff_ff_splice,
                                default_reason=reason,
                            )
                            matcher_consumed = int(v_ord["matcher_consumed"])
                            tx.commit(m_pend, verify_inputs)
                            if not v_ord["done"]:
                                _enqueue_mtp_if_warm(
                                    verify_inputs, seed_streams, streams_step, p
                                )
                            tx = None
                            matcher_consumed = 0
                            staged_ord = list(v_ord["staged_output"])
                            output.extend(staged_ord)
                            remaining -= len(staged_ord)
                            context.extend(verify_inputs)
                            draft_ctx.extend(staged_ord)
                            _commit_suffix_tokens(staged_ord)
                            p += m_pend
                            mtp_stats["ordinary_steps"] += 1
                            mtp_stats["ff_bypassed"] += int(v_ord["ff_bypassed"])
                            mtp_stats["ff_spliced"] += int(v_ord["ff_spliced"])
                            staged_to_yield = staged_ord
                            if v_ord["done"]:
                                k0_done = True
                                k0_reason = str(v_ord["reason"])
                            else:
                                next_pend = list(v_ord["next_pending"])
                                assert next_pend
                                pending_tokens = next_pend
                                seed_streams = streams_step[:, m_pend - 1 : m_pend, :]
                        else:
                            picked = _choose_verify_row(
                                engine,
                                mixed_step[0, m_pend - 1],
                                act_last,
                                output,
                                helper,
                                matcher,
                                state,
                                mtp_stats,
                            )
                            done = False
                            staged_reason = reason
                            staged_tok: int | None = None
                            if picked < 0:
                                staged_reason = "invalid_logits"
                                done = True
                            elif picked in stop_ids:
                                staged_reason = _stop_reason(state, picked)
                                done = True
                            else:
                                staged_tok = picked
                                cand_out = output + [picked]
                                if state.loop_abort and _is_repeat_abort(
                                    cand_out, matcher, engine.tokenizer
                                ):
                                    staged_reason = "loop"
                                    done = True
                                elif remaining - 1 <= 0:
                                    staged_reason = "length"
                                    done = True
                            tx.commit(m_pend, verify_inputs)
                            if not done:
                                _enqueue_mtp_if_warm(
                                    verify_inputs, seed_streams, streams_step, p
                                )
                            tx = None
                            if staged_tok is not None:
                                output.append(staged_tok)
                                remaining -= 1
                                draft_ctx.append(staged_tok)
                                _commit_suffix_tokens([staged_tok])
                                staged_to_yield = [staged_tok]
                            context.extend(verify_inputs)
                            p += m_pend
                            mtp_stats["ordinary_steps"] += 1
                            if done:
                                k0_done = True
                                k0_reason = staged_reason
                            else:
                                assert staged_tok is not None
                                pending_tokens = [staged_tok]
                                seed_streams = streams_step[:, m_pend - 1 : m_pend, :]
                    except BaseException:
                        if matcher_consumed > 0 and matcher is not None:
                            rollback_matcher_exact(matcher, matcher_consumed)
                        if tx is not None:
                            tx.rollback()
                        raise
                    if staged_to_yield:
                        yield staged_to_yield, None
                    if k0_done:
                        reason = k0_reason
                        break
                    _abort_reprobe_if_exhausted()
                    if staged_to_yield:
                        _advance_breaker_cooldown(
                            len(staged_to_yield), allow_probe=bool(remaining > 1)
                        )
                    if _should_handoff_breaker():
                        breaker_handoff = True
                    continue

                is_suffix_route = route == "suffix"

                if helper is None:
                    # --- Unconstrained prose: zero-cost Suffix linear verify OR Lightning MTP ---
                    anchor = pending_tokens[0]
                    tracker_active = False
                    tx = None
                    staged_to_yield = []
                    round_done = False
                    round_reason = reason
                    try:
                        if not is_suffix_route:
                            tracker_active = True
                            tracker.begin_round()
                        drafts_mx: mx.array | None = None
                        if is_suffix_route:
                            draft_ids = list(suffix_drafts)
                            n_draft = len(draft_ids)
                            verify_inputs = [anchor] + draft_ids
                            max_lq_observed = max(max_lq_observed, len(verify_inputs))
                            max_suffix_lq_observed = max(
                                max_suffix_lq_observed, len(verify_inputs)
                            )
                            pos_verify = mx.arange(
                                p, p + n_draft + 1, dtype=mx.int32
                            )[None, :]
                        else:
                            n_draft = k_eff
                            max_lq_observed = max(max_lq_observed, 1 + n_draft)
                            cur_host_ids: np.ndarray | None = np.asarray([[anchor]], dtype=np.int32)
                            cur_tok_mx = mx.array(cur_host_ids, dtype=mx.int32)
                            cur_streams = seed_streams
                            draft_toks_mx: list[mx.array] = []
                            for j in range(n_draft):
                                emb_j = _embed_model_tokens(
                                    model, cur_tok_mx, host_token_ids=cur_host_ids
                                )
                                d_mixed, cur_streams = _call_mtp_step(
                                    model, emb_j, cur_streams, tracker.cache, p - 1 + j
                                )
                                act_idx = (
                                    model.lm_head.argmax_rows(d_mixed)
                                    if isinstance(model.lm_head, ColdLMHeadWrapper)
                                    else lm_head_argmax_rows(d_mixed, model.lm_head)
                                )
                                safe_idx = mx.maximum(
                                    act_idx, mx.array(0, dtype=mx.int32)
                                )
                                orig_tok = (
                                    safe_idx
                                    if remap_mx is None
                                    else remap_mx[safe_idx]
                                )
                                draft_tok_mx = mx.where(
                                    act_idx < 0,
                                    mx.array(-1, dtype=mx.int32),
                                    orig_tok,
                                )
                                draft_toks_mx.append(draft_tok_mx)
                                cur_tok_mx = orig_tok
                                cur_host_ids = None
                            drafts_mx = mx.concatenate(draft_toks_mx, axis=1)  # [1, K]
                            pos_verify = mx.arange(
                                p, p + n_draft + 1, dtype=mx.int32
                            )[None, :]

                        if single_sub:
                            # True single-submission zero-sync graph: ONE mx.eval before any host ID read!
                            if drafts_mx is None:
                                verify_in = mx.array([verify_inputs], dtype=mx.int32)
                            else:
                                safe_drafts = mx.where(
                                    drafts_mx < 0,
                                    mx.array(0, dtype=mx.int32),
                                    drafts_mx,
                                )
                                verify_in = mx.concatenate(
                                    [
                                        mx.array([[anchor]], dtype=mx.int32),
                                        safe_drafts,
                                    ],
                                    axis=1,
                                )
                            x_step, am_mx, tx = model.forward_verify_mtp(
                                verify_in,
                                cache,
                                position_ids=pos_verify,
                                exact_order=eff_verify_exact,
                                deferred_replay=eff_deferred_replay,
                                **ple_cache_kw,
                            )
                            if drafts_mx is None:
                                mx.eval(am_mx, x_step[0], x_step[1])  # guard: allow-eval
                            else:
                                mx.eval(drafts_mx, am_mx, x_step[0], x_step[1])  # guard: allow-eval
                                draft_ids = [int(v) for v in drafts_mx[0].tolist()]
                                verify_inputs = [anchor] + [
                                    max(t, 0) for t in draft_ids
                                ]
                        else:
                            # Host-backed PLE: 1 eval on suffix (CPU drafts already known) or 2 evals on MTP.
                            if drafts_mx is not None:
                                mx.eval(drafts_mx)  # guard: allow-eval
                                draft_ids = [int(v) for v in drafts_mx[0].tolist()]
                                verify_inputs = [anchor] + [
                                    max(t, 0) for t in draft_ids
                                ]
                            verify_np = np.asarray([verify_inputs], dtype=np.int32)
                            x_step, am_mx, tx = model.forward_verify_mtp(
                                mx.array(verify_np, dtype=mx.int32),
                                cache,
                                position_ids=pos_verify,
                                host_token_ids=verify_np,
                                exact_order=eff_verify_exact,
                                deferred_replay=eff_deferred_replay,
                                **ple_cache_kw,
                            )
                            mx.eval(am_mx, x_step[0], x_step[1])  # guard: allow-eval

                        am_host = [int(v) for v in am_mx[0].tolist()]
                        mixed_step, streams_step = x_step

                        staged_output: list[int] = []
                        accepted_drafts = 0
                        done = False
                        staged_reason = reason
                        next_anchor: int | None = None
                        next_seed: mx.array | None = None

                        for j in range(n_draft + 1):
                            picked = _choose_verify_row(
                                engine,
                                mixed_step[0, j],
                                am_host[j],
                                output + staged_output,
                                None,
                                None,
                                state,
                                mtp_stats,
                            )
                            if picked < 0:
                                staged_reason = "invalid_logits"
                                done = True
                                break
                            if picked in stop_ids:
                                staged_reason = _stop_reason(state, picked)
                                done = True
                                break
                            staged_output.append(picked)
                            if state.loop_abort and _is_repeat_abort(
                                output + staged_output, None, engine.tokenizer
                            ):
                                staged_reason = "loop"
                                done = True
                                break
                            if remaining - len(staged_output) <= 0:
                                staged_reason = "length"
                                done = True
                                break
                            if (
                                j < n_draft
                                and draft_ids[j] >= 0
                                and picked == draft_ids[j]
                            ):
                                accepted_drafts += 1
                                continue
                            next_anchor = picked
                            next_seed = streams_step[:, j : j + 1, :]
                            break

                        keep_c = 1 + accepted_drafts
                        committed_inputs = verify_inputs[:keep_c]
                        tx.commit(keep_c, committed_inputs)
                        if is_suffix_route:
                            if not done:
                                _enqueue_mtp_if_warm(
                                    committed_inputs, seed_streams, streams_step, p
                                )
                            tx = None
                            ewma_suffix_p = 0.70 * ewma_suffix_p + 0.30 * (
                                float(accepted_drafts) / float(max(1, n_draft))
                            )
                            router.record_suffix(n_draft, accepted_drafts, suffix_drafter)
                        else:
                            fed_inputs = [anchor] + [
                                max(t, 0) for t in draft_ids[: n_draft - 1]
                            ]
                            tracker.commit(
                                fed_inputs=fed_inputs,
                                committed_inputs=committed_inputs,
                                round_seed_stream=seed_streams,
                                target_streams=streams_step,
                                round_start_pos=p,
                            )
                            tx = None
                            tracker_active = False
                            router.record_mtp(
                                n_draft, accepted_drafts, observe_breaker=False
                            )
                        output.extend(staged_output)
                        remaining -= len(staged_output)
                        context.extend(committed_inputs)
                        draft_ctx.extend(staged_output)
                        _commit_suffix_tokens(staged_output)
                        p += keep_c
                        mtp_stats["rounds"] += 1
                        mtp_stats["drafted"] += n_draft
                        mtp_stats["accepted"] += accepted_drafts
                        if not is_suffix_route and breaker is not None:
                            breaker.observe(
                                n_draft,
                                accepted_drafts,
                                allow_trip=bool(not done and remaining > 0),
                                k_cfg=k_cfg,
                            )
                            _sync_breaker_stats()
                        staged_to_yield = staged_output
                        round_done = done
                        round_reason = staged_reason
                        if not done:
                            assert next_anchor is not None and next_seed is not None
                            pending_tokens = [next_anchor]
                            seed_streams = next_seed
                    except BaseException:
                        if tx is not None:
                            tx.rollback()
                        if tracker_active:
                            tracker.rollback()
                        raise
                    if staged_to_yield:
                        yield staged_to_yield, None
                    if round_done:
                        reason = round_reason
                        break
                    if is_suffix_route and staged_to_yield:
                        _advance_breaker_cooldown(
                            len(staged_to_yield), allow_probe=bool(remaining > 1)
                        )
                    if not is_suffix_route and _should_handoff_breaker():
                        breaker_handoff = True
                else:
                    # --- Constrained JSON path: zero-cost Suffix linear verify OR `_ConstrainedMtpWalker` ---
                    assert walker is not None and matcher is not None
                    tracker_active = False
                    tx = None
                    matcher_consumed = 0
                    staged_to_yield = []
                    round_done = False
                    round_reason = reason
                    try:
                        if not is_suffix_route:
                            tracker_active = True
                            tracker.begin_round()
                        fed_inputs: list[int] = []
                        if is_suffix_route:
                            draft_path = list(suffix_drafts)
                        else:
                            cur_streams = seed_streams
                            # Teacher-force any multi-token pending FF anchor prefix through MTP cache.
                            for p_idx in range(m_pend - 1):
                                pend_np = np.asarray([[pending_tokens[p_idx]]], dtype=np.int32)
                                emb_p = _embed_model_tokens(
                                    model,
                                    mx.array(pend_np, dtype=mx.int32),
                                    host_token_ids=pend_np,
                                )
                                _, cur_streams = _call_mtp_step(
                                    model,
                                    emb_p,
                                    cur_streams,
                                    tracker.cache,
                                    p - 1 + p_idx,
                                )
                            cur_host_ids = np.asarray(
                                [[pending_tokens[-1]]], dtype=np.int32
                            )
                            cur_tok_mx = mx.array(cur_host_ids, dtype=mx.int32)
                            top_m = min(_TOP_M_CONSTRAINED, model.lm_head.size)
                            cands_list: list[mx.array] = []
                            for j in range(k_eff):
                                emb_j = _embed_model_tokens(
                                    model, cur_tok_mx, host_token_ids=cur_host_ids
                                )
                                d_mixed, cur_streams = _call_mtp_step(
                                    model,
                                    emb_j,
                                    cur_streams,
                                    tracker.cache,
                                    p - 1 + (m_pend - 1) + j,
                                )
                                top_act = (
                                    model.lm_head.topk_row(d_mixed[0, 0], k=top_m)
                                    if isinstance(model.lm_head, ColdLMHeadWrapper)
                                    else lm_head_topk_row(
                                        d_mixed[0, 0], model.lm_head, k=top_m
                                    )
                                )
                                top_orig = (
                                    top_act
                                    if remap_mx is None
                                    else remap_mx[top_act]
                                )
                                cands_list.append(top_orig)
                                cur_tok_mx = top_orig[0:1].reshape(1, 1)
                                cur_host_ids = None
                            cands_mx = mx.stack(cands_list, axis=0)[
                                None, :, :
                            ]  # [1, K, top_m]
                            mx.eval(cands_mx)  # guard: allow-eval
                            cands_host = [
                                [int(v) for v in row] for row in cands_mx[0].tolist()
                            ]
                            fed_inputs = list(pending_tokens) + [
                                cands_host[j][0] for j in range(k_eff - 1)
                            ]
                            draft_path = walker.build_draft(
                                cands_host, draft_ctx, k_eff
                            )

                        verify_inputs = list(pending_tokens) + list(draft_path)
                        max_lq_observed = max(max_lq_observed, len(verify_inputs))
                        if is_suffix_route:
                            max_suffix_lq_observed = max(
                                max_suffix_lq_observed, len(verify_inputs)
                            )
                        verify_np = np.asarray([verify_inputs], dtype=np.int32)
                        pos_verify = mx.arange(
                            p, p + len(verify_inputs), dtype=mx.int32
                        )[None, :]
                        x_step, am_mx, tx = model.forward_verify_mtp(
                            mx.array(verify_np, dtype=mx.int32),
                            cache,
                            position_ids=pos_verify,
                            host_token_ids=verify_np,
                            exact_order=eff_verify_exact,
                            deferred_replay=eff_deferred_replay,
                            **ple_cache_kw,
                        )
                        mx.eval(am_mx, x_step[0], x_step[1])  # guard: allow-eval
                        am_host = [int(v) for v in am_mx[0].tolist()]
                        mixed_step, streams_step = x_step

                        v_res = _verify_constrained_mtp_round(
                            matcher,
                            pending_tokens,
                            draft_path,
                            lambda row_idx, out_so_far: _choose_verify_row(
                                engine,
                                mixed_step[0, row_idx],
                                am_host[row_idx],
                                out_so_far,
                                helper,
                                matcher,
                                state,
                                mtp_stats,
                            ),
                            output_prefix=output,
                            remaining=remaining,
                            stop_ids=stop_ids,
                            stop_reason_fn=lambda tok: _stop_reason(state, tok),
                            is_repeat_abort_fn=_check_repeat_abort
                            if state.loop_abort
                            else None,
                            can_bypass_ff_fn=_can_bypass_ff_tok,
                            ff_splice=eff_ff_splice,
                            default_reason=reason,
                        )
                        matcher_consumed = int(v_res["matcher_consumed"])
                        staged_output = list(v_res["staged_output"])
                        accepted_drafts = int(v_res["accepted_drafts"])
                        done = bool(v_res["done"])
                        staged_reason = str(v_res["reason"])
                        keep_c = int(v_res["keep_c"])
                        committed_inputs = verify_inputs[:keep_c]
                        tx.commit(keep_c, committed_inputs)
                        if is_suffix_route:
                            if not done:
                                _enqueue_mtp_if_warm(
                                    committed_inputs, seed_streams, streams_step, p
                                )
                            tx = None
                            matcher_consumed = 0
                            ewma_suffix_p = 0.70 * ewma_suffix_p + 0.30 * (
                                float(accepted_drafts)
                                / float(max(1, len(draft_path)))
                            )
                            router.record_suffix(
                                len(draft_path), accepted_drafts, suffix_drafter
                            )
                        else:
                            tracker.commit(
                                fed_inputs=fed_inputs,
                                committed_inputs=committed_inputs,
                                round_seed_stream=seed_streams,
                                target_streams=streams_step,
                                round_start_pos=p,
                            )
                            tx = None
                            matcher_consumed = 0
                            tracker_active = False
                            router.record_mtp(
                                len(draft_path), accepted_drafts, observe_breaker=False
                            )
                        output.extend(staged_output)
                        remaining -= len(staged_output)
                        context.extend(committed_inputs)
                        draft_ctx.extend(staged_output)
                        _commit_suffix_tokens(staged_output)
                        p += keep_c
                        mtp_stats["rounds"] += 1
                        mtp_stats["drafted"] += len(draft_path)
                        mtp_stats["accepted"] += accepted_drafts
                        mtp_stats["ff_bypassed"] += int(v_res["ff_bypassed"])
                        mtp_stats["ff_spliced"] += int(v_res["ff_spliced"])
                        if not is_suffix_route and breaker is not None:
                            breaker.observe(
                                len(draft_path),
                                accepted_drafts,
                                allow_trip=bool(not done and remaining > 0),
                                k_cfg=k_cfg,
                            )
                            _sync_breaker_stats()
                        staged_to_yield = staged_output
                        round_done = done
                        round_reason = staged_reason
                        if not done:
                            next_pending_list = list(v_res["next_pending"])
                            assert next_pending_list
                            next_seed_row = int(v_res["next_seed_row"])
                            pending_tokens = next_pending_list
                            seed_streams = streams_step[
                                :, next_seed_row : next_seed_row + 1, :
                            ]
                    except BaseException:
                        if matcher_consumed > 0:
                            rollback_matcher_exact(matcher, matcher_consumed)
                        if tx is not None:
                            tx.rollback()
                        if tracker_active:
                            tracker.rollback()
                        raise
                    if staged_to_yield:
                        yield staged_to_yield, None
                    if round_done:
                        reason = round_reason
                        break
                    if is_suffix_route and staged_to_yield:
                        _advance_breaker_cooldown(
                            len(staged_to_yield), allow_probe=bool(remaining > 1)
                        )
                    if not is_suffix_route and _should_handoff_breaker():
                        breaker_handoff = True
        finally:
            _sync_cascade_stats()
            if suffix_drafter is not None and not preserve_session:
                suffix_drafter.reset_session()
            if eff_deferred_replay and hasattr(cache, "flush_replay_rings"):
                cache.flush_replay_rings()

        if (
            reason == "length"
            and grammar_is_clean_stop(matcher)
            and (helper is None or len(output) >= len(helper.upfront_ff))
        ):
            reason = "stop"
        text = engine.tokenizer.decode(output, skip_special_tokens=True)
        yield [], GenerationItem(text, output, reason, None)


def run_decode_mtp(
    engine: FastQwen4Engine,
    state: Qwen4B1State,
    *,
    draft_k: int,
    mtp_tracker: _MtpDraftTracker | None = None,
    require_single_submission: bool = False,
    adaptive_circuit_breaker: bool = False,
    breaker_config: MtpCircuitBreakerConfig | None = None,
    deferred_replay: bool | None = None,
    ff_splice: bool | None = None,
    ple_packed_caches: dict[int, Any] | None = None,
    suffix_drafter: SessionSuffixTree | None = None,
    preserve_session: bool = False,
    suffix_max_draft_k: int = MOE_SUFFIX_MAX_DRAFT_K,
    suffix_min_match_len: int = MOE_SUFFIX_MIN_MATCH_LEN,
    cascade_hysteresis_k0: int = 1,
    max_pending_catchup: int = 64,
    suffix_excluded_ids: AbstractSet[int] | None = None,
) -> GenerationItem:
    """Run exact `B == 1` Lightning MTP (+ optional MoE-calibrated `SessionSuffixTree` cascade) decode."""
    final_item: GenerationItem | None = None
    for _toks, item in _iter_decode_mtp(
        engine,
        state,
        draft_k=draft_k,
        mtp_tracker=mtp_tracker,
        require_single_submission=require_single_submission,
        adaptive_circuit_breaker=adaptive_circuit_breaker,
        breaker_config=breaker_config,
        deferred_replay=deferred_replay,
        ff_splice=ff_splice,
        ple_packed_caches=ple_packed_caches,
        suffix_drafter=suffix_drafter,
        preserve_session=preserve_session,
        suffix_max_draft_k=suffix_max_draft_k,
        suffix_min_match_len=suffix_min_match_len,
        cascade_hysteresis_k0=cascade_hysteresis_k0,
        max_pending_catchup=max_pending_catchup,
        suffix_excluded_ids=suffix_excluded_ids,
    ):
        if item is not None:
            final_item = item
    assert final_item is not None
    return final_item


def _choose_verify_row(
    engine: FastQwen4Engine,
    mixed_row: mx.array,
    argmax_idx: int,
    ids: list[int],
    helper: Any | None,
    matcher: Any | None,
    state: Qwen4B1State,
    mtp_stats: dict[str, Any],
) -> int:
    """Resolve one verified row using exact engine chooser semantics with lazy head fallback."""
    if helper is not None:
        picked, _ = engine._choose(
            mixed_row,
            ids,
            helper,
            matcher,
            temperature=0.0,
            top_p=state.top_p,
            rng=state.rng,
            telemetry=False,
            loop_abort=state.loop_abort,
            scored_argmax=argmax_idx,
        )
        return int(picked)

    # Unconstrained greedy prose: zero extra lm_head calls unless loop-breaker predicate fires!
    orig_id = int(engine.new_to_old[argmax_idx]) if argmax_idx >= 0 else -1
    tok = getattr(engine, "tokenizer", None)
    tok_decode = getattr(tok, "decode", None)
    decode_fn = (lambda seq: tok_decode(list(seq))) if callable(tok_decode) else None
    penalties = (
        compute_loop_breaker_penalties(
            ids,
            window=96,
            min_prior_hits=4,
            stop_token_ids=state.stop_ids,
            decode_fn=decode_fn,
        )
        if state.loop_abort
        else {}
    )
    if penalties and (argmax_idx < 0 or orig_id in penalties):
        mtp_stats["penalty_fallbacks"] += 1
        if argmax_idx >= 0 and getattr(engine.model, "sample_indices", None) is None:
            fast_idx = _try_cold_loop_breaker_argmax_1d(
                getattr(engine.model, "lm_head", None),
                mixed_row.reshape(-1),
                penalties,
                engine.old_to_new,
            )
            if fast_idx is not None:
                return int(engine.new_to_old[fast_idx])
        row_logits = engine.model.lm_head(mixed_row.reshape(-1))
        _, adj_idx = apply_loop_breaker_penalties_1d(
            np.asarray(row_logits.astype(mx.float32)),
            penalties,
            engine.old_to_new,
        )
        return int(engine.new_to_old[adj_idx]) if adj_idx >= 0 else -1
    return orig_id


__all__ = [
    "DECIMAL_MEMORY_BUCKETS_GB",
    "MAX_MTP_DRAFT_K",
    "MAX_MTP_VERIFY_ROWS",
    "MtpCacheByteEstimate",
    "MtpCircuitBreakerConfig",
    "MtpTwoCapDecision",
    "_ConstrainedMtpWalker",
    "_MtpCircuitBreaker",
    "_MtpDraftTracker",
    "_iter_decode_mtp",
    "_resolve_mtp_ff_splice",
    "_verify_constrained_mtp_round",
    "build_prompt_ngrams",
    "can_use_single_submission_mtp",
    "check_mtp_two_cap",
    "clear_mtp_probe_cache",
    "estimate_mtp_cache_bytes",
    "evaluate_mtp_two_cap_buckets",
    "evaluate_mtp_two_cap_gate",
    "match_decimal_memory_bucket_gb",
    "mtp_cache_kwargs_from_target",
    "recommended_mtp_breaker_config",
    "recommended_mtp_draft_k",
    "run_decode_mtp",
    "two_cap_bucket_bytes",
    "wired_policy_bytes",
]
