"""Continuous rolling-batch engine for Qwen4 with hybrid prefix caching and B=1 handoff."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
import contextlib
from dataclasses import dataclass, field, replace
import inspect
import itertools
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from fast_shared._codec_trace import engine_trace
from fast_shared.gdn_kernels import (
    dequantize_gdn_state_ef4,
    normalize_gdn_state_mode,
    quantize_gdn_state_ef4,
)
from fast_shared.grammar import (
    GrammarHelper,
    consume_tokens_non_poisoning,
    gather_topk_stats_mlx,
    grammar_is_clean_stop,
    resolve_grammar_termination,
    rollback_matcher_exact,
    validate_token_non_poisoning,
)
from fast_shared.hw_check import host_phys_memory_bytes, host_phys_memory_gib
from fast_shared.kv_quant import estimate_uma_headroom_bytes
from fast_shared.prefix_tree import (
    ROOT_KEY,
    PrefixMatch,
    PrefixTree,
    chain_key,
    near_tail_checkpoint_pos,
    payload_nbytes,
    recommended_prefix_budget_bytes,
    snapshot_boundaries,
)
from fast_shared.sparse_kv import (
    DEFAULT_UMA_POLICY_FRACTION,
    SPARSE_KV_DTYPE_BYTES,
    SPARSE_PAGE_SIZE_BYTES,
    STANDARD_UMA_BUCKETS_GB,
    SparseKvCapabilities,
    SparseKvPagePool,
    compute_sparse_kv_geometry,
    estimate_sparse_kv_uma_bucket_fit,
    probe_sparse_kv_capabilities,
    sparse_kv_runtime_overhead_bytes,
    validate_use_placement_sparse,
)

from ._head import _logit_tile
from ._slots import DEFAULT_SLOT_MAX_UMA_FRACTION, maximum_slots
from .chat import THINK_C, THINK_O, Qwen4ChatEncoder
from .engine import (
    FastQwen4Engine,
    GenerationItem,
    _is_repeat_abort,
    _normalize_speculative,
    _populate_json_validity,
    _resolve_cold_active_candidate_cap,
    _try_cold_loop_breaker_argmax_1d,
)
from .expert_offload import slab_capacity_for_ratio
from .grammar import PerDocGrammarHelper, Qwen4GrammarHelper, compute_rolling_doc_order
from .model import (
    DEFAULT_GDN_FP32_PROTECTED_LAYERS,
    ColdLMHeadWrapper,
    DeltaSlotSnapshot,
    Qwen4Cache,
    RollingDeltaSlotCache,
    _is_device_ple,
    resolve_qwen4_gdn_layer_state_mode,
    resolve_resting_gdn_codec,
)
from .ple import PLESnapshot, ZipfianPackedPLECache, recommended_ple_cache_bytes
from .qsa import (
    BatchQSAKVCache,
    QSASnapshot,
    _detach_copy,
    _qsa_sparse_plane_specs,
    close_qwen4_sparse_cache,
    collect_qwen4_sparse_kv_stats,
    ensure_qwen4_sparse_pages,
    iter_qwen4_sparse_caches,
    recommended_qwen4_sparse_kv_budget_bytes,
    reset_qwen4_sparse_slots,
    scoped_qsa_sparse_pool,
)

_ORIG_HOST_PHYS_MEMORY_BYTES = host_phys_memory_bytes
_ORIG_HOST_PHYS_MEMORY_GIB = host_phys_memory_gib

_PREFIX_CHUNK = 256
_MAX_RAM_PREFIX_CHUNKS = 128
_HARD_MAX_RAM_PREFIX_CHUNKS = 4096
_SEEN_CHAIN_WINDOW = 4096
_MAX_SEEN_CHAIN_WINDOW = 65536
_LONG_CONTEXT_DISK_STRIDE_THRESHOLD = 32768
_MIN_LONG_CONTEXT_DISK_STRIDE_TOKENS = 65536
_MAX_LONG_CONTEXT_DISK_CHECKPOINTS = 4
_DISK_PAGE_ALIGN = 16384
_LOW_RAM_16GB_BYTES = 16 << 30
_MAX_PASS_DISK_CACHE_ENTRIES = 4
_LOW_RAM_PASS_DISK_CACHE_ENTRIES = 1
_ALLOWED_GDN_MODES = frozenset(("fp32", "int8_blk32", "int8_ef4"))
_COMPACT_24G_MAX_WEIGHT_GIB = 15.0


@dataclass
class GenerationBatchResult:
    items: list[GenerationItem]
    stats: dict[str, Any]


@dataclass(frozen=True)
class Qwen4B1State:
    doc_index: int
    phase: Literal["think", "answer"]
    cache: Qwen4Cache
    next_position: int
    last_streams: mx.array  # [1, 1, hc_count * hidden_size]
    context_ids: tuple[int, ...]  # Exactly what the model has consumed
    output_ids: tuple[int, ...]  # Current phase, excluding stop IDs
    remaining_tokens: int
    grammar: Qwen4GrammarHelper | None
    matcher: Any | None
    rng: np.random.Generator
    temperature: float
    top_p: float
    stop_ids: frozenset[int]
    loop_abort: bool
    telemetry: tuple[dict[str, float] | tuple[float, ...], ...] | None
    think_close_id: int | None = None
    prefix_reused_tokens: int = 0


@dataclass
class _SlotState:
    slot_id: int
    doc_index: int
    phase: Literal["think", "answer"]
    next_position: int
    remaining_tokens: int
    stop_ids: frozenset[int]
    think_close_id: int | None
    helper: Qwen4GrammarHelper | None
    matcher: Any | None
    rng: np.random.Generator
    context_ids: list[int] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)
    ff_q: deque[int] = field(default_factory=deque)
    pending_input: int | None = None
    last_streams: mx.array | None = None
    telemetry: list[dict[str, float]] | list[list[float]] | None = None
    finished: bool = False
    finish_reason: str = "length"
    prefix_reused_tokens: int = 0


@dataclass
class _ActivePass:
    phase: Literal["think", "answer"]
    cache: Qwen4Cache
    capacity: int
    slots: list[_SlotState | None]
    pending: list[int]
    temperature: float
    top_p: float
    loop_abort: bool
    collect_telemetry: bool
    disk_match_cache: OrderedDict[str, PrefixMatch] = field(default_factory=OrderedDict)
    disk_match_bytes: dict[str, int] = field(default_factory=dict)
    shared_disk_recorded: bool = False


def _safe_payload_nbytes(obj: Any, *, _seen: set[int] | None = None) -> int:
    """Recursively measure payload bytes; fail closed (`sys.maxsize`) on unmeasurable objects."""
    if obj is None:
        return 0
    try:
        return max(0, int(payload_nbytes(obj)))
    except TypeError:
        pass
    if isinstance(obj, (int, float, bool, str)):
        return 0
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, memoryview):
        return max(0, int(obj.nbytes))
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, int) and not isinstance(nb, bool):
        return max(0, nb)
    seen = set() if _seen is None else _seen
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    try:
        if isinstance(obj, dict):
            total = 0
            for v in obj.values():
                b = _safe_payload_nbytes(v, _seen=seen)
                if b >= sys.maxsize:
                    return sys.maxsize
                total += b
            return total
        if isinstance(obj, (list, tuple)):
            total = 0
            for item in obj:
                b = _safe_payload_nbytes(item, _seen=seen)
                if b >= sys.maxsize:
                    return sys.maxsize
                total += b
            return total
        arrs_fn = getattr(obj, "arrays", None)
        if callable(arrs_fn):
            total = 0
            for item in arrs_fn():
                b = _safe_payload_nbytes(item, _seen=seen)
                if b >= sys.maxsize:
                    return sys.maxsize
                total += b
            return total
        return sys.maxsize
    finally:
        seen.discard(oid)


def _estimate_prefix_match_bytes(match: PrefixMatch) -> int:
    """Measure RAM bytes retained by a deserialized `PrefixMatch` (avoiding QSA double-counting)."""
    total = 0
    last_chunk = match.chunks[-1] if match.chunks else None
    if match.chunks:
        cb = _safe_payload_nbytes(match.chunks)
        if cb >= sys.maxsize:
            return sys.maxsize
        total += cb
    if match.snapshot is not None:
        snap = match.snapshot
        if (
            isinstance(snap, dict)
            and last_chunk is not None
            and snap.get("qsa") is last_chunk
        ):
            snap = {k: v for k, v in snap.items() if k != "qsa"}
        sb = _safe_payload_nbytes(snap)
        if sb >= sys.maxsize:
            return sys.maxsize
        total += sb
    return max(0, total)


def qwen4_router_profile(model: Any) -> bytes:
    return b"fp32" if getattr(model, "_fp32_router", False) else b"bf16"


_QWEN4_RESTING_GDN_EF4_TAG: bytes = b"int8_ef4"


def _allows_auto_resting_gdn_ef4(layer_cache: Any) -> bool:
    """Return True only when resting codec is automatic (`'auto'` / `None`), never explicit opt-out (`False`/`'none'`/`'raw'`/`'fp32'`) or explicit RHT."""
    raw_rc = getattr(layer_cache, "resting_snapshot_codec", "auto")
    if isinstance(raw_rc, (bool, np.bool_)):
        return False
    if raw_rc is None:
        return resolve_resting_gdn_codec("auto") == "none"
    if not isinstance(raw_rc, str):
        return False
    if raw_rc.strip().lower() != "auto":
        return False
    return resolve_resting_gdn_codec(raw_rc) == "none"


def _qwen4_ram_gdn_ef4_stats(model: Any, cache: Qwen4Cache) -> tuple[int, int, int]:
    """Return `(raw_fp32_rec_bytes, ef4_savings_bytes, ef4_non_rht_savings_bytes)` for one slot."""
    raw_rec = 0
    savings = 0
    non_rht_savings = 0
    layers_m = getattr(model, "layers", None)
    layers_c = getattr(cache, "layers", None)
    if not layers_m or not layers_c:
        return 0, 0, 0
    for i, (layer, layer_cache) in enumerate(zip(layers_m, layers_c)):
        if not (
            getattr(layer, "is_linear", False)
            and isinstance(layer_cache, RollingDeltaSlotCache)
        ):
            continue
        if (
            layer_cache.state_mode != "fp32"
            or layer_cache.rec_state is None
            or layer_cache.rec_state.dtype != mx.float32
        ):
            continue
        hv = int(layer_cache.hv)
        dv = int(layer_cache.dv)
        dk = int(layer_cache.dk)
        elems = hv * dv * dk
        if elems <= 0:
            continue
        layer_raw = elems * 4
        raw_rec += layer_raw
        if (
            i not in DEFAULT_GDN_FP32_PROTECTED_LAYERS
            and dk >= 32
            and (dk % 32) == 0
            and _allows_auto_resting_gdn_ef4(layer_cache)
        ):
            layer_ef4 = elems + (elems // 32) * 2 + (elems // 4) * 2
            layer_sav = max(0, layer_raw - layer_ef4)
            savings += layer_sav
            non_rht_savings += layer_sav
    return raw_rec, savings, non_rht_savings


def _should_compress_qwen4_ram_gdn_ef4(
    model: Any,
    cache: Qwen4Cache,
    prefix_tree: Any,
    *,
    est_total_raw_bytes: int | None = None,
    pinning_requested: bool = False,
) -> bool:
    """Return True when resting RAM `PrefixTree` GDN snapshots should compress non-protected FP32 layers to `int8_ef4` (`fs-hjug`).

    Preserves SALT `HARD_MAX_PINNED_RATIO = 0.50` AND lossless FP32 defaults:
    - Explicit opt-out (`resting_snapshot_codec=False/'none'/'raw'/'fp32'`) is never overridden.
    - Regular unpinned RAM publishes (`pinning_requested=False`) stay exact lossless FP32
      whenever raw state fits inside `byte_budget`, compressing only to prevent a `byte_budget`
      overflow.
    - Explicit pinning requests (`pinning_requested=True`, e.g., `cache_control is not None`)
      compress non-protected `L2+` layers when raw state exceeds `pin_byte_budget` (or
      `raw_rec > pin_byte_budget // 2`), keeping `L0+L1` exact FP32 so `128 MiB` trees admit
      pins cleanly under SALT `0.50`.
    """
    if prefix_tree is None:
        return False
    raw_rec, savings, _ = _qwen4_ram_gdn_ef4_stats(model, cache)
    if savings <= 0:
        return False
    byte_budget = int(getattr(prefix_tree, "byte_budget", 0) or 0)
    if not pinning_requested:
        if byte_budget <= 0:
            return False
        if raw_rec > byte_budget:
            return True
        if est_total_raw_bytes is not None and int(est_total_raw_bytes) > byte_budget:
            return True
        return False
    raw_pin_budget = getattr(prefix_tree, "pin_byte_budget", None)
    if raw_pin_budget is None:
        if byte_budget <= 0:
            return False
        pin_budget = byte_budget // 2
    else:
        pin_budget = int(raw_pin_budget)
        if pin_budget <= 0:
            if byte_budget <= 0:
                return False
            if raw_rec > byte_budget:
                return True
            if est_total_raw_bytes is not None and int(est_total_raw_bytes) > byte_budget:
                return True
            return False
    if raw_rec > (pin_budget // 2):
        return True
    if est_total_raw_bytes is not None and int(est_total_raw_bytes) > pin_budget:
        return True
    return False


def _snapshot_gdn_slot_ef4(
    layer_cache: RollingDeltaSlotCache, slot_id: int
) -> DeltaSlotSnapshot:
    """Capture detached resting `int8_ef4` GDN snapshot from a live `fp32` `RollingDeltaSlotCache` slot."""
    if (
        isinstance(slot_id, (bool, np.bool_))
        or not isinstance(slot_id, (int, np.integer))
        or not (0 <= int(slot_id) < int(layer_cache.b_slots))
    ):
        raise ValueError(
            f"slot_id must be an integer in [0, {layer_cache.b_slots}), got {slot_id!r}"
        )
    s = int(slot_id)
    layer_cache.flush_replay_ring()
    conv = _detach_copy(layer_cache.conv_state[s : s + 1])
    assert layer_cache.rec_state is not None
    codes, scales, ef = quantize_gdn_state_ef4(layer_cache.rec_state[s : s + 1])
    return DeltaSlotSnapshot("gdn_i8ef4", conv, (codes, scales, ef))


def _compress_captured_qwen4_gdn_snapshot_ef4(
    snap_payload: dict[str, Any],
) -> tuple[dict[str, Any], list[mx.array]]:
    """Quantize eligible non-protected FP32 `gdn_raw` entries in `snap_payload` to resting `gdn_i8ef4`."""
    gdn_snaps = snap_payload.get("gdn")
    if not isinstance(gdn_snaps, dict):
        return snap_payload, []
    new_gdn: dict[int, DeltaSlotSnapshot] = {}
    new_arrs: list[mx.array] = []
    changed = False
    for layer_idx, gs in gdn_snaps.items():
        if (
            isinstance(gs, DeltaSlotSnapshot)
            and gs.kind == "gdn_raw"
            and int(layer_idx) not in DEFAULT_GDN_FP32_PROTECTED_LAYERS
            and isinstance(gs.rec, mx.array)
            and gs.rec.dtype == mx.float32
            and gs.rec.ndim == 4
            and int(gs.rec.shape[-1]) >= 32
            and (int(gs.rec.shape[-1]) % 32) == 0
        ):
            codes, scales, ef = quantize_gdn_state_ef4(gs.rec)
            new_arrs.extend((codes, scales, ef))
            new_gdn[layer_idx] = DeltaSlotSnapshot("gdn_i8ef4", gs.conv, (codes, scales, ef))
            changed = True
        else:
            new_gdn[layer_idx] = gs
    if not changed:
        return snap_payload, []
    out = dict(snap_payload)
    out["gdn"] = new_gdn
    out["gdn_resting_codec"] = _QWEN4_RESTING_GDN_EF4_TAG
    return out, new_arrs


def _validate_resting_ef4_snapshot(
    gs: DeltaSlotSnapshot, layer_cache: RollingDeltaSlotCache
) -> bool:
    """Validate that `gs` is a well-formed resting `gdn_i8ef4` snapshot compatible with live `fp32` `layer_cache`."""
    if (
        gs.kind != "gdn_i8ef4"
        or layer_cache.state_mode != "fp32"
        or layer_cache.rec_state is None
        or layer_cache.rec_state.dtype != mx.float32
    ):
        return False
    if (
        not isinstance(gs.conv, mx.array)
        or gs.conv.shape != (1, layer_cache.conv_depth, layer_cache.channels)
        or gs.conv.dtype != layer_cache.conv_dtype
    ):
        return False
    hv = int(layer_cache.hv)
    dv = int(layer_cache.dv)
    dk = int(layer_cache.dk)
    if dk < 32 or (dk % 32) != 0:
        return False
    if not isinstance(gs.rec, tuple) or len(gs.rec) != 3:
        return False
    codes, scales, ef = gs.rec
    if not (
        isinstance(codes, mx.array)
        and isinstance(scales, mx.array)
        and isinstance(ef, mx.array)
    ):
        return False
    return (
        codes.dtype == mx.int8
        and scales.dtype == mx.bfloat16
        and ef.dtype == mx.uint16
        and codes.shape == (1, hv, dv, dk)
        and scales.shape == (1, hv, dv, dk // 32)
        and ef.shape == (1, hv, dv, dk // 4)
    )


def _matches_qwen4_gdn_mode_precheck(
    model: Any,
    snap_payload: Any,
    gdn_state_mode: str,
) -> bool:
    """Pre-allocation GDN format check before selecting a shared QSA prefix (`fs-hjug`)."""
    if not isinstance(snap_payload, dict):
        return False
    gdn_snaps = snap_payload.get("gdn")
    if not isinstance(gdn_snaps, dict):
        return False
    resting_codec = snap_payload.get("gdn_resting_codec")
    if resting_codec is not None and (
        not isinstance(resting_codec, bytes) or resting_codec != _QWEN4_RESTING_GDN_EF4_TAG
    ):
        return False
    is_resting_ef4 = resting_codec == _QWEN4_RESTING_GDN_EF4_TAG
    from fast_shared.gdn_cache import _COMPRESSED_GDN_SNAPSHOT_KINDS, _expected_gdn_snapshot_kind

    norm_mode = normalize_gdn_state_mode(gdn_state_mode)
    for i, layer in enumerate(model.layers):
        if not layer.is_linear:
            continue
        gs = gdn_snaps.get(i)
        if not isinstance(gs, DeltaSlotSnapshot):
            return False
        layer_mode = resolve_qwen4_gdn_layer_state_mode(i, norm_mode)
        if gs.kind in _COMPRESSED_GDN_SNAPSHOT_KINDS:
            if layer_mode != "fp32":
                return False
        elif is_resting_ef4:
            if layer_mode != "fp32" or gs.kind not in ("gdn_i8ef4", "gdn_raw"):
                return False
        elif gs.kind != _expected_gdn_snapshot_kind(layer_mode):
            return False
    return True


def capture_qwen4_prefix_snapshot(
    model: Any,
    cache: Qwen4Cache,
    slot_id: int,
    last_streams_row: mx.array,
    *,
    prefix_len: int = _PREFIX_CHUNK,
    router_profile: bytes | None = None,
    borrow_for_disk: bool = False,
    compress_gdn_ef4: bool = False,
) -> tuple[dict[int, QSASnapshot], dict[str, Any]]:
    """Capture detached QSA + GDN + PLE + `last_streams` snapshot for `slot_id`.

    Placement-sparse `BatchQSAKVCache` layers always apply their alias fence and take
    detached contiguous copies inside `_snapshot_slot` even when `borrow_for_disk=True`,
    so ephemeral `MTLResourceStorageModePrivate` views never leak into `PrefixTree` or disk.
    """
    eff_profile = qwen4_router_profile(model) if router_profile is None else router_profile
    qsa_snaps: dict[int, QSASnapshot] = {}
    gdn_snaps: dict[int, DeltaSlotSnapshot] = {}
    used_ef4_resting = False
    for i, (layer, layer_cache) in enumerate(zip(model.layers, cache.layers)):
        if layer.is_linear:
            assert isinstance(layer_cache, RollingDeltaSlotCache)
            if (
                compress_gdn_ef4
                and i not in DEFAULT_GDN_FP32_PROTECTED_LAYERS
                and layer_cache.state_mode == "fp32"
                and layer_cache.rec_state is not None
                and layer_cache.rec_state.dtype == mx.float32
                and int(layer_cache.dk) >= 32
                and (int(layer_cache.dk) % 32) == 0
                and _allows_auto_resting_gdn_ef4(layer_cache)
            ):
                gdn_snaps[i] = _snapshot_gdn_slot_ef4(layer_cache, slot_id)
                used_ef4_resting = True
            else:
                gdn_snaps[i] = layer_cache.snapshot_slot(slot_id, materialize=False)
        else:
            assert isinstance(layer_cache, BatchQSAKVCache)
            local_prefix_len = max(
                0, int(prefix_len) - int(layer_cache.shared_prefix_len)
            )
            stop = layer_cache.left_padding[slot_id] + local_prefix_len
            if borrow_for_disk and not getattr(layer_cache, "is_placement_sparse", False):
                qsa_snaps[i] = layer_cache._snapshot_slot(
                    slot_id, stop=stop, materialize=False, borrow=True
                )
            else:
                qsa_snaps[i] = layer_cache.snapshot_slot(
                    slot_id, stop=stop, materialize=False
                )
    ple_snaps: dict[int, PLESnapshot] = {
        i: ple_state.snapshot(slot_ids=(slot_id,), materialize=False)
        for i, ple_state in cache.ple_states.items()
    }
    streams_copy = _detach_copy(last_streams_row.reshape(1, -1))
    snap_payload: dict[str, Any] = {
        "router_profile": eff_profile,
        "gdn": gdn_snaps,
        "ple": ple_snaps,
        "last_streams": streams_copy,
    }
    if used_ef4_resting:
        snap_payload["gdn_resting_codec"] = _QWEN4_RESTING_GDN_EF4_TAG
    return qsa_snaps, snap_payload


def matches_qwen4_prefix_snapshot_format(
    model: Any,
    cache: Qwen4Cache,
    qsa_snaps: Any,
    snap_payload: Any,
    *,
    router_profile: bytes | None = None,
    expected_reused_len: int | None = None,
) -> bool:
    """Validate router profile, QSA KV/indexer format, GDN state mode, PLE keys, and `last_streams`."""
    if not isinstance(snap_payload, dict):
        return False
    eff_profile = qwen4_router_profile(model) if router_profile is None else router_profile
    if snap_payload.get("router_profile") != eff_profile:
        return False
    if not FastQwen4RollingEngine._matches_qsa_cache_format(cache, qsa_snaps, snap_payload):
        return False
    eff_qsa = (
        snap_payload["qsa"]
        if (not isinstance(qsa_snaps, dict) and isinstance(snap_payload.get("qsa"), dict))
        else qsa_snaps
    )
    gdn_snaps = snap_payload.get("gdn")
    ple_snaps = snap_payload.get("ple")
    last_streams = snap_payload.get("last_streams")
    if (
        not isinstance(eff_qsa, dict)
        or not isinstance(gdn_snaps, dict)
        or not isinstance(ple_snaps, dict)
        or not isinstance(last_streams, mx.array)
    ):
        return False
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    expected_streams_width = int(cfg.hc_count) * int(cfg.hidden_size)
    if last_streams.shape != (1, expected_streams_width):
        return False
    if len(cache.layers) != len(model.layers):
        return False

    from fast_shared.gdn_cache import _COMPRESSED_GDN_SNAPSHOT_KINDS

    resting_codec = snap_payload.get("gdn_resting_codec")
    if resting_codec is not None and (
        not isinstance(resting_codec, bytes) or resting_codec != _QWEN4_RESTING_GDN_EF4_TAG
    ):
        return False
    is_resting_ef4 = resting_codec == _QWEN4_RESTING_GDN_EF4_TAG

    for i, (layer, layer_cache) in enumerate(zip(model.layers, cache.layers)):
        if layer.is_linear:
            if not isinstance(layer_cache, RollingDeltaSlotCache):
                return False
            gs = gdn_snaps.get(i)
            if not isinstance(gs, DeltaSlotSnapshot):
                return False
            if (
                not isinstance(gs.conv, mx.array)
                or gs.conv.shape != (1, layer_cache.conv_depth, layer_cache.channels)
                or gs.conv.dtype != layer_cache.conv_dtype
            ):
                return False
            if gs.kind in _COMPRESSED_GDN_SNAPSHOT_KINDS:
                if (
                    layer_cache.state_mode != "fp32"
                    or layer_cache.rec_state is None
                    or layer_cache.rec_state.dtype != mx.float32
                ):
                    return False
            elif is_resting_ef4:
                if (
                    layer_cache.state_mode != "fp32"
                    or layer_cache.rec_state is None
                    or layer_cache.rec_state.dtype != mx.float32
                ):
                    return False
                if gs.kind == "gdn_i8ef4":
                    if not _validate_resting_ef4_snapshot(gs, layer_cache):
                        return False
                elif gs.kind != "gdn_raw":
                    return False
            elif gs.kind != layer_cache.snapshot_kind:
                return False
        else:
            if not isinstance(layer_cache, BatchQSAKVCache):
                return False
            qs = eff_qsa.get(i)
            if not isinstance(qs, QSASnapshot):
                return False
            if expected_reused_len is not None and int(qs.positions.shape[1]) != int(expected_reused_len):
                return False
    for i in cache.ple_states:
        ps = ple_snaps.get(i)
        if not isinstance(ps, PLESnapshot):
            return False
    return True


def restore_qwen4_prefix_snapshot(
    model: Any,
    cache: Qwen4Cache,
    slot_id: int,
    qsa_snaps: Any,
    snap_payload: dict[str, Any],
) -> mx.array:
    """Atomically validate and restore QSA + GDN + PLE + `last_streams` into `cache` `slot_id`."""
    if (
        not isinstance(qsa_snaps, dict)
        and isinstance(snap_payload, dict)
        and isinstance(snap_payload.get("qsa"), dict)
    ):
        qsa_snaps = snap_payload["qsa"]
    gdn_snaps = snap_payload.get("gdn") if isinstance(snap_payload, dict) else None
    ple_snaps = snap_payload.get("ple") if isinstance(snap_payload, dict) else None
    last_streams = (
        snap_payload.get("last_streams") if isinstance(snap_payload, dict) else None
    )
    if (
        not isinstance(qsa_snaps, dict)
        or not isinstance(gdn_snaps, dict)
        or not isinstance(ple_snaps, dict)
        or not isinstance(last_streams, mx.array)
    ):
        raise ValueError("Invalid prefix snapshot payload structure")
    expected_streams_width = model.config.hc_count * model.config.hidden_size
    if last_streams.shape != (1, expected_streams_width):
        raise ValueError("Prefix snapshot last_streams shape mismatch")

    for i, layer in enumerate(model.layers):
        if layer.is_linear:
            if i not in gdn_snaps:
                raise ValueError(f"Missing GDN snapshot for layer {i}")
        else:
            if i not in qsa_snaps:
                raise ValueError(f"Missing QSA snapshot for layer {i}")
    for i in cache.ple_states:
        if i not in ple_snaps:
            raise ValueError(f"Missing PLE snapshot for layer {i}")

    resting_codec = (
        snap_payload.get("gdn_resting_codec") if isinstance(snap_payload, dict) else None
    )
    if resting_codec is not None and (
        not isinstance(resting_codec, bytes) or resting_codec != _QWEN4_RESTING_GDN_EF4_TAG
    ):
        raise ValueError(f"Unsupported gdn_resting_codec: {resting_codec!r}")

    eff_gdn_snaps: dict[int, Any] = gdn_snaps
    if resting_codec == _QWEN4_RESTING_GDN_EF4_TAG:
        decoded_gdn: dict[int, Any] = {}
        for i, (layer, layer_cache) in enumerate(zip(model.layers, cache.layers)):
            if not layer.is_linear:
                continue
            gs = gdn_snaps[i]
            if not isinstance(layer_cache, RollingDeltaSlotCache):
                raise ValueError(f"Expected RollingDeltaSlotCache for linear layer {i}")
            if isinstance(gs, DeltaSlotSnapshot) and gs.kind == "gdn_i8ef4":
                if not _validate_resting_ef4_snapshot(gs, layer_cache):
                    raise ValueError(
                        f"Invalid resting int8_ef4 GDN snapshot for layer {i}"
                    )
                codes, scales, ef = gs.rec
                rec_f32 = dequantize_gdn_state_ef4(codes, scales, ef, dtype=mx.float32)
                decoded_gdn[i] = DeltaSlotSnapshot("gdn_raw", gs.conv, rec_f32)
            else:
                decoded_gdn[i] = gs
        eff_gdn_snaps = decoded_gdn

    if callable(getattr(cache, "restore_slot", None)) and not any(
        isinstance(lc, BatchQSAKVCache) and getattr(lc, "_shared_prefix", None) is qsa_snaps.get(i)
        for i, lc in enumerate(cache.layers)
    ):
        cache.restore_slot(
            slot_id,
            {"qsa": qsa_snaps, "gdn": eff_gdn_snaps, "ple": ple_snaps},
            model=model,
        )
    else:
        if isinstance(slot_id, (bool, np.bool_)) or not isinstance(slot_id, (int, np.integer)):
            raise ValueError(f"slot_id must be a non-negative integer, got {slot_id!r}")
        s_idx = int(slot_id)
        prepared_gdn: list[
            tuple[RollingDeltaSlotCache, mx.array, mx.array | tuple[mx.array, ...]]
        ] = []
        qsa_to_restore: list[tuple[BatchQSAKVCache, Any, Any]] = []
        for i, (layer, layer_cache) in enumerate(zip(model.layers, cache.layers)):
            if layer.is_linear:
                assert isinstance(layer_cache, RollingDeltaSlotCache)
                if not (0 <= s_idx < int(layer_cache.b_slots)):
                    raise ValueError(
                        f"slot_id {s_idx} out of range for b_slots={layer_cache.b_slots}"
                    )
                conv_p, rec_p = layer_cache._prepare_restore(eff_gdn_snaps[i])
                prepared_gdn.append((layer_cache, conv_p, rec_p))
            else:
                assert isinstance(layer_cache, BatchQSAKVCache)
                if layer_cache._shared_prefix is not qsa_snaps[i]:
                    qsa_to_restore.append((layer_cache, qsa_snaps[i], layer.self_attn.indexer))
        for i, ple_state in cache.ple_states.items():
            ps = ple_snaps[i]
            if not isinstance(ps, PLESnapshot):
                raise ValueError(f"Invalid PLE snapshot for layer {i}")
            if (
                not isinstance(ps.conv, mx.array)
                or ps.conv.shape != (1, *ple_state.conv.shape[1:])
                or ps.conv.dtype != ple_state.conv.dtype
                or ps.prev_tokens.shape != (1, *ple_state.prev_tokens.shape[1:])
            ):
                raise ValueError(f"PLE snapshot shape/dtype mismatch for layer {i}")
        for layer_cache, conv_p, rec_p in prepared_gdn:
            layer_cache._apply_prepared_restore((s_idx,), conv_p, rec_p)
        for qsa_cache, q_snap, indexer in qsa_to_restore:
            qsa_cache.restore_slot(s_idx, q_snap, indexer=indexer)
        for i, ple_state in cache.ple_states.items():
            ple_state.restore(ple_snaps[i], slot_ids=(s_idx,))
    return _detach_copy(last_streams).reshape(1, -1)


def _static_deterministic_uma_headroom_bytes(host_ram_bytes: int | None = None) -> int:
    """Static host-RAM-bucket headroom cap used under `deterministic=True` (zero live UMA/vm_stat probe)."""
    hb = int(host_ram_bytes) if (host_ram_bytes is not None and int(host_ram_bytes) > 0) else 0
    if hb <= 0:
        hb = int(round(float(host_phys_memory_gib()) * float(1 << 30)))
    return max(0, hb // 4)


def _tag_and_pin_existing_qwen4_tip(
    prefix_tree: PrefixTree,
    tip_key: str,
    *,
    first_key: str | None = None,
    disk_store: Any | None = None,
    session_id: str | None = None,
    cache_control: Any | None = None,
    pin_session: bool = False,
    deepest: bool = True,
    promote_tail: bool = True,
    session_tokens: int | None = None,
) -> bool:
    """Attach/upgrade session ownership, promote tail checkpoints, and persist/pin an already-present `tip_key` (`fs-gxzj`, `fs-n20i`)."""
    promoted_tail = False
    if promote_tail:
        promote_fn = getattr(prefix_tree, "promote_tail_snapshot", None)
        if callable(promote_fn):
            promoted_tail = bool(promote_fn(tip_key))
    tree_ds = getattr(prefix_tree, "disk_store", None)
    tag_fn = getattr(prefix_tree, "tag_key_session", None)
    if callable(tag_fn):
        tag_fn(tip_key, session_id)
    elif session_id is not None and callable(getattr(prefix_tree, "record", None)):
        prefix_tree.record(
            PrefixMatch(keys=(tip_key,), reused_tokens=0),
            restored=False,
            count_for_circuit_breaker=False,
            session_id=session_id,
        )
    if disk_store is not None and (disk_store is not tree_ds or not callable(tag_fn)):
        if session_id is not None:
            if callable(getattr(disk_store, "tag_session", None)):
                disk_store.tag_session(tip_key, session_id)
        else:
            untag_ds = getattr(disk_store, "untag_session", None)
            if callable(untag_ds):
                untag_ds(tip_key)
            elif callable(getattr(disk_store, "tag_session", None)):
                disk_store.tag_session(tip_key, None)
    eff_ds = disk_store if disk_store is not None else tree_ds
    has_disk_tip = False
    if eff_ds is not None:
        has_disk_tip = bool(
            (callable(getattr(eff_ds, "contains", None)) and eff_ds.contains(tip_key))
            or (
                callable(getattr(eff_ds, "peek_snapshot", None))
                and eff_ds.peek_snapshot(tip_key) is not None
            )
        )
    if (
        promote_tail
        and (not deepest)
        and eff_ds is not None
        and (not has_disk_tip)
        and promoted_tail
    ):
        demote_fn = getattr(prefix_tree, "demote_snapshot_to_disk", None)
        if callable(demote_fn):
            demote_kw: dict[str, Any] = {}
            if session_tokens is not None:
                demote_kw["session_tokens"] = int(session_tokens)
            if pin_session:
                demote_kw["pin_session"] = True
            if demote_fn(tip_key, **demote_kw):
                has_disk_tip = True
    if (
        pin_session
        and first_key
        and eff_ds is not None
        and callable(getattr(eff_ds, "pin_session", None))
    ):
        if has_disk_tip:
            eff_ds.pin_session(first_key, pinned=True)
    if (
        deepest
        and cache_control is not None
        and callable(getattr(prefix_tree, "pin_key", None))
    ):
        try:
            prefix_tree.pin_key(
                tip_key,
                cache_control=cache_control,
                session_id=session_id,
            )
        except ValueError:
            pass
    return promoted_tail


def _publish_qwen4_ram_chain_locked(
    prefix_tree: PrefixTree,
    *,
    tip_key: str,
    chunks_toks: Sequence[tuple[int, ...]],
    tokens_seq: Sequence[int],
    target_len: int,
    qsa_snaps: dict[int, QSASnapshot],
    snap_payload: dict[str, Any],
    deepest: bool,
    session_id: str | None = None,
    session_tokens: int | None = None,
    pin_session: bool = False,
    cache_control: Any | None = None,
    is_tail_checkpoint: bool = False,
) -> tuple[bool, str | None, int, bool]:
    """Insert/anchor a Qwen4 prefix chain and attach/demote its leaf snapshot under `prefix_tree._lock`.

    Anchors onto the deepest intact disk-resident ancestor (`tree_ds.peek` + `is_chain_intact`)
    so extending a disk-evicted prefix never inserts empty `chunk=()` RAM placeholders over intact
    `.pfxd` segments, and embeds `"qsa"` into `snap_payload` whenever an existing empty-chunk RAM
    leaf is updated for BOTH `deepest=True` (`attach_snapshot`) and `deepest=False`
    (`demote_snapshot_to_disk`) (`fs-8fpc` Part B).

    Returns `(published, leaf_key, newly_inserted_ram_chunks, already_present)`.
    """
    n_chunks = len(chunks_toks)
    ram_nodes = getattr(prefix_tree, "_nodes", None)
    ram_lock = getattr(prefix_tree, "_lock", None)
    tree_ds = getattr(prefix_tree, "disk_store", None)
    can_peek_disk = (
        tree_ds is not None
        and callable(getattr(tree_ds, "peek", None))
        and callable(getattr(tree_ds, "is_chain_intact", None))
    )
    first_key = chain_key(ROOT_KEY, chunks_toks[0]) if n_chunks > 0 else None
    lock_ctx = ram_lock if ram_lock is not None else contextlib.nullcontext()
    with lock_ctx:
        if prefix_tree.has_snapshot(tip_key):
            _tag_and_pin_existing_qwen4_tip(
                prefix_tree,
                tip_key,
                first_key=first_key,
                session_id=session_id,
                cache_control=cache_control,
                pin_session=bool(pin_session),
                deepest=bool(deepest),
                promote_tail=not is_tail_checkpoint,
                session_tokens=session_tokens,
            )
            return False, tip_key, 0, True

        existing_keys: set[str] = set()
        leaf_exists_without_qsa = False
        anchor_depth = 0
        anchor_parent: str | None = None
        if isinstance(ram_nodes, dict):
            # If `tip_key` is still present in RAM even though `has_snapshot(tip_key)` is False,
            # distinguish an intact empty RAM placeholder (preserve `leaf_exists_without_qsa`
            # embedding) from an orphaned or stale-payload RAM leaf (e.g. after disk LRU evicted
            # anchored ancestor `k4` or evicted a `.pfxs` sidecar). Prune stale/orphaned leaves
            # (and any unreachable orphaned subtree rooted at `tip_key`) before re-inserting so
            # fresh `(qsa_snaps, snap_payload)` never cross-mixes with or zombie-revives stale QSA.
            tip_nd = ram_nodes.get(tip_key)
            if tip_nd is not None and tip_nd.tokens == chunks_toks[-1]:
                def _is_empty_ram_ph(node: Any) -> bool:
                    return (
                        int(getattr(node, "chunk_bytes", 0) or 0) == 0
                        and isinstance(node.chunk, tuple)
                        and len(node.chunk) == 0
                        and node.snapshot is None
                        and not bool(getattr(node, "snapshot_on_disk", False))
                    )

                intact_fn = getattr(prefix_tree, "_ram_or_disk_chain_intact_unlocked", None)

                def _chain_intact(key: str, node: Any) -> bool:
                    return (
                        bool(intact_fn(key))
                        if callable(intact_fn)
                        else (node.parent is None and int(getattr(node, "depth", 0) or 0) == 1)
                    )

                is_empty_ph = _is_empty_ram_ph(tip_nd)
                tip_chain_intact = _chain_intact(tip_key, tip_nd)
                if not (is_empty_ph and tip_chain_intact):
                    tip_children = int(getattr(tip_nd, "children", 0) or 0)
                    anc_k = tip_nd.parent
                    if tip_children == 0:
                        prefix_tree.rollback_keys([tip_key])
                    else:
                        # Any stale or orphaned node (even an empty RAM placeholder) with live
                        # children cannot be safely overwritten without cross-mixing QSA/GDN/PLE
                        # state or zombie-reviving stale descendants; abort cleanly (`fs-gxzj`).
                        return False, None, 0, False

                    if tip_key in ram_nodes:
                        # Could not cleanly prune stale/orphaned leaf; abort rather than falling
                        # through to `existing_keys.add(tip_key)`.
                        return False, None, 0, False

                    seen_anc: set[str] = {tip_key}
                    while anc_k is not None and anc_k not in seen_anc:
                        seen_anc.add(anc_k)
                        anc_nd = ram_nodes.get(anc_k)
                        if (
                            anc_nd is None
                            or int(getattr(anc_nd, "children", 0) or 0) > 0
                            or not _is_empty_ram_ph(anc_nd)
                            or _chain_intact(anc_k, anc_nd)
                        ):
                            break
                        next_anc_k = anc_nd.parent
                        prefix_tree.rollback_keys([anc_k])
                        if anc_k in ram_nodes:
                            break
                        anc_k = next_anc_k

            walk_k = ROOT_KEY
            for d_idx, c_tup in enumerate(chunks_toks, start=1):
                walk_k = chain_key(walk_k, c_tup)
                nd = ram_nodes.get(walk_k)
                if nd is not None and nd.tokens == c_tup:
                    existing_keys.add(walk_k)
                    if d_idx == n_chunks and not isinstance(nd.chunk, dict):
                        leaf_exists_without_qsa = True
                elif d_idx < n_chunks and can_peek_disk:
                    # Anchor onto an intact disk-resident ancestor instead of inserting empty
                    # `chunk=()` RAM placeholder nodes that would shadow disk QSA chunks.
                    pmeta = tree_ds.peek(walk_k)
                    if (
                        pmeta is not None
                        and int(pmeta.end_depth) == d_idx
                        and tree_ds.is_chain_intact(walk_k)
                    ):
                        anchor_depth = d_idx
                        anchor_parent = walk_k
        else:
            pre_exist = prefix_tree.match(tokens_seq, limit=target_len, needs_snapshot=False)
            ct = int(getattr(prefix_tree, "chunk_tokens", _PREFIX_CHUNK) or _PREFIX_CHUNK)
            disk_n = (
                int(getattr(pre_exist, "disk_tokens", 0) or 0) // ct
                if ct > 0
                else 0
            )
            disk_n = max(0, min(disk_n, len(pre_exist.keys)))
            existing_keys = set(pre_exist.keys[disk_n:])
            leaf_exists_without_qsa = (
                len(pre_exist.chunks) == n_chunks
                and len(pre_exist.keys) == n_chunks
                and disk_n < n_chunks
                and not isinstance(pre_exist.chunks[-1], dict)
            )
            if can_peek_disk:
                walk_k = ROOT_KEY
                for d_idx, c_tup in enumerate(chunks_toks[:-1], start=1):
                    walk_k = chain_key(walk_k, c_tup)
                    if walk_k not in existing_keys:
                        pmeta = tree_ds.peek(walk_k)
                        if (
                            pmeta is not None
                            and int(pmeta.end_depth) == d_idx
                            and tree_ds.is_chain_intact(walk_k)
                        ):
                            anchor_depth = d_idx
                            anchor_parent = walk_k

        # Clear any orphaned stale `.pfxs` sidecar at `tip_key` when no intact disk `.pfxd`
        # exists (including after RAM eviction / clear / restart or beneath an intact empty
        # RAM placeholder) so `demote_snapshot_to_disk` writes fresh bytes.
        if (
            tree_ds is not None
            and callable(getattr(tree_ds, "peek_snapshot", None))
            and tree_ds.peek_snapshot(tip_key) is not None
            and callable(getattr(tree_ds, "delete", None))
            and (
                not can_peek_disk
                or tree_ds.peek(tip_key) is None
                or not tree_ds.is_chain_intact(tip_key)
            )
        ):
            tree_ds.delete(tip_key)

        def _rollback_remaining(keys_to_rb: list[str]) -> None:
            if not keys_to_rb:
                return
            if isinstance(ram_nodes, dict):
                rem = [k for k in keys_to_rb if k in ram_nodes]
                if rem:
                    prefix_tree.rollback_keys(rem)
                return
            rem_match = prefix_tree.match(tokens_seq, limit=target_len, needs_snapshot=False)
            ct_rb = int(getattr(prefix_tree, "chunk_tokens", _PREFIX_CHUNK) or _PREFIX_CHUNK)
            disk_rb = (
                int(getattr(rem_match, "disk_tokens", 0) or 0) // ct_rb
                if ct_rb > 0
                else 0
            )
            disk_rb = max(0, min(disk_rb, len(rem_match.keys)))
            present_ram = set(rem_match.keys[disk_rb:])
            rem = [k for k in keys_to_rb if k in present_ram]
            if rem:
                prefix_tree.rollback_keys(rem)

        inserted_keys: list[str] = []
        parent_k: str | None = anchor_parent
        ok_ins = True
        try:
            for d_idx in range(anchor_depth + 1, n_chunks + 1):
                c_tup = chunks_toks[d_idx - 1]
                c_payload: Any = (
                    qsa_snaps
                    if (d_idx == n_chunks and not leaf_exists_without_qsa and not is_tail_checkpoint)
                    else ()
                )
                ins_kw: dict[str, Any] = {
                    "parent": parent_k,
                    "depth": d_idx,
                    "tokens": c_tup,
                    "chunk": c_payload,
                }
                if session_id is not None:
                    ins_kw["session_id"] = session_id
                nk = prefix_tree.insert(**ins_kw)
                if nk is None:
                    ok_ins = False
                    break
                if nk not in existing_keys:
                    inserted_keys.append(nk)
                parent_k = nk

            if not ok_ins or parent_k is None:
                if inserted_keys:
                    prefix_tree.rollback_keys(inserted_keys)
                return False, None, 0, False

            attach_payload = (
                dict(snap_payload, qsa=qsa_snaps)
                if (leaf_exists_without_qsa or is_tail_checkpoint)
                else snap_payload
            )
            if is_tail_checkpoint:
                att_kw: dict[str, Any] = {"is_tail_checkpoint": True}
                if session_id is not None:
                    att_kw["session_id"] = session_id
                ok_att = bool(
                    prefix_tree.attach_snapshot(
                        parent_k,
                        attach_payload,
                        **att_kw,
                    )
                )
                if not ok_att:
                    _rollback_remaining(inserted_keys)
                    return False, None, 0, False
                return True, parent_k, len(inserted_keys), False
            if deepest:
                ok_att = bool(
                    prefix_tree.attach_snapshot(
                        parent_k,
                        attach_payload,
                        rollback_keys_on_fail=inserted_keys,
                    )
                )
                if not ok_att:
                    _rollback_remaining(inserted_keys)
                    return False, None, 0, False

                if cache_control is not None and callable(getattr(prefix_tree, "pin_key", None)):
                    try:
                        prefix_tree.pin_key(
                            parent_k,
                            cache_control=cache_control,
                            session_id=session_id,
                        )
                    except ValueError:
                        pass
                return True, parent_k, len(inserted_keys), False

            eff_session_tokens = len(tokens_seq) if session_tokens is None else int(session_tokens)
            demote_fn = getattr(prefix_tree, "demote_snapshot_to_disk", None)
            if callable(demote_fn):
                demote_kw: dict[str, Any] = {
                    "snapshot": attach_payload,
                    "session_tokens": eff_session_tokens,
                }
                if pin_session:
                    demote_kw["pin_session"] = True
                if demote_fn(parent_k, **demote_kw):
                    return True, parent_k, len(inserted_keys), False
            if inserted_keys:
                prefix_tree.rollback_keys(inserted_keys)
            return False, None, 0, False
        except BaseException:
            _rollback_remaining(inserted_keys)
            raise


def publish_qwen4_prefix_snapshot(
    model: Any,
    cache: Qwen4Cache,
    slot_id: int,
    last_streams_row: mx.array,
    *,
    prefix_tree: PrefixTree,
    tokens: Sequence[int],
    target_len: int,
    disk_store: Any | None = None,
    session_id: str | None = None,
    pin_session: bool = False,
    cache_control: Any | None = None,
    allow_disk_spill: bool = True,
    deepest: bool = True,
    session_tokens: int | None = None,
    deterministic: bool = False,
) -> tuple[bool, str | None, int]:
    """Capture and atomically publish a detached QSA+GDN+PLE snapshot into RAM `PrefixTree` (or L2 disk).

    Returns `(published, tip_key, newly_inserted_ram_chunks)`.
    """
    ct = int(getattr(prefix_tree, "chunk_tokens", _PREFIX_CHUNK) or _PREFIX_CHUNK)
    tgt = int(target_len)
    if ct <= 0 or tgt < ct or (tgt % ct) != 0 or len(tokens) < tgt:
        return False, None, 0
    n_chunks = tgt // ct
    chunks_toks = [
        tuple(int(t) for t in tokens[j : j + ct]) for j in range(0, tgt, ct)
    ]
    cur_k = ROOT_KEY
    first_key = ""
    for idx_c, c_tup in enumerate(chunks_toks):
        cur_k = chain_key(cur_k, c_tup)
        if idx_c == 0:
            first_key = cur_k
    tip_key = cur_k
    tree_ds = getattr(prefix_tree, "disk_store", None)
    ds = disk_store if disk_store is not None else tree_ds
    if prefix_tree.has_snapshot(tip_key):
        _tag_and_pin_existing_qwen4_tip(
            prefix_tree,
            tip_key,
            first_key=first_key,
            disk_store=ds,
            session_id=session_id,
            cache_control=cache_control,
            pin_session=bool(pin_session),
            deepest=bool(deepest),
            promote_tail=True,
            session_tokens=session_tokens,
        )
        return False, tip_key, 0
    pin_req = cache_control is not None
    compress_ef4 = bool(deepest) and _should_compress_qwen4_ram_gdn_ef4(
        model, cache, prefix_tree, pinning_requested=pin_req
    )
    qsa_snaps, snap_payload = capture_qwen4_prefix_snapshot(
        model,
        cache,
        slot_id,
        last_streams_row,
        prefix_len=tgt,
        borrow_for_disk=False,
        compress_gdn_ef4=compress_ef4,
    )
    qsa_bytes = payload_nbytes(qsa_snaps)
    total_bytes = qsa_bytes + payload_nbytes(snap_payload)
    if (
        deepest
        and not compress_ef4
        and _should_compress_qwen4_ram_gdn_ef4(
            model,
            cache,
            prefix_tree,
            est_total_raw_bytes=total_bytes,
            pinning_requested=pin_req,
        )
    ):
        snap_payload, _ = _compress_captured_qwen4_gdn_snapshot_ef4(snap_payload)
        total_bytes = qsa_bytes + payload_nbytes(snap_payload)
    all_arrs: list[mx.array] = []
    for qsnap in qsa_snaps.values():
        all_arrs.extend(qsnap.arrays())
    for gsnap in snap_payload["gdn"].values():
        all_arrs.extend(gsnap.arrays())
    for psnap in snap_payload["ple"].values():
        all_arrs.append(psnap.conv)
    all_arrs.append(snap_payload["last_streams"])
    mx.eval(*all_arrs)  # guard: allow-eval

    if (total_bytes if deepest else qsa_bytes) > int(prefix_tree.byte_budget):
        if (
            allow_disk_spill
            and ds is not None
            and tgt >= int(getattr(ds, "min_disk_tokens", 0) or 0)
        ):
            admitted_disk = bool(pin_session) or bool(
                callable(getattr(ds, "is_admitted", None))
                and ds.is_admitted(first_chunk_key=first_key, total_tokens=tgt)
            )
            disk_budget = int(getattr(ds, "disk_byte_budget", 0) or 0)
            needed_disk = _DISK_PAGE_ALIGN + _align_up_disk(tgt * 4 + total_bytes)
            required_uma = total_bytes + tgt * 4 + int(getattr(ds, "io_chunk_bytes", 0) or 0)
            eff_det_pub = bool(deterministic) or bool(getattr(model, "_deterministic_dispatch", False))
            headroom_bytes = (
                _static_deterministic_uma_headroom_bytes()
                if eff_det_pub
                else estimate_uma_headroom_bytes()
            )
            if (
                admitted_disk
                and disk_budget > 0
                and needed_disk <= disk_budget
                and required_uma <= headroom_bytes
            ):
                ok_disk = bool(
                    ds.put(
                        chain_key=tip_key,
                        parent_chain_key=ROOT_KEY,
                        first_chunk_key=first_key,
                        start_depth=1,
                        end_depth=n_chunks,
                        chunk_tokens=ct,
                        tokens=[list(c) for c in chunks_toks],
                        chunks=[()] * (n_chunks - 1) + [qsa_snaps],
                        snapshot=snap_payload,
                        payload_bytes=total_bytes,
                        pin_session=bool(pin_session),
                    )
                )
                if ok_disk:
                    if session_id is not None and callable(getattr(ds, "tag_session", None)):
                        ds.tag_session(tip_key, session_id)
                    elif session_id is None:
                        untag_ds = getattr(ds, "untag_session", None)
                        if callable(untag_ds):
                            untag_ds(tip_key)
                        elif callable(getattr(ds, "tag_session", None)):
                            ds.tag_session(tip_key, None)
                return ok_disk, (tip_key if ok_disk else None), 0
        return False, None, 0

    published, leaf_key, inserted_n, _already = _publish_qwen4_ram_chain_locked(
        prefix_tree,
        tip_key=tip_key,
        chunks_toks=chunks_toks,
        tokens_seq=tokens,
        target_len=tgt,
        qsa_snaps=qsa_snaps,
        snap_payload=snap_payload,
        deepest=deepest,
        session_id=session_id,
        session_tokens=session_tokens,
        pin_session=bool(pin_session),
        cache_control=cache_control,
    )
    return published, leaf_key, inserted_n


def _slot_loop_abort(slot: _SlotState, base_loop_abort: bool) -> bool:
    """Disable loop-abort per unconstrained `ignore_eos=True` slot (even in mixed-schema batches)."""
    if not base_loop_abort:
        return False
    if slot.helper is not None:
        return True
    if slot.think_close_id is not None:
        return slot.stop_ids != frozenset((slot.think_close_id,))
    return bool(slot.stop_ids)


def _default_b_slots(host_gib: float) -> int:
    if host_gib <= 10.0:
        return 1
    if host_gib <= 24.0:
        return 2
    if host_gib < 48.0:
        return 4
    return 8


def _resolve_slc_b_star(model: Any, *, slc_mib: float | None = None) -> int | None:
    """Resolve chip-aware MoE SLC crossover micro-batch `B*` (`None` if unknown or dense)."""
    from fast_shared.hw_check import resolve_chip_slc_mib
    from fast_shared.roofline import compute_moe_slc_crossover

    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    num_experts = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 1)) or 1)
    top_k = int(getattr(cfg, "num_experts_per_tok", 1) or 1)
    if num_experts <= 1 or top_k <= 0:
        return None
    if slc_mib is not None:
        if (
            isinstance(slc_mib, bool)
            or not isinstance(slc_mib, (int, float, np.number))
            or not np.isfinite(float(slc_mib))
            or float(slc_mib) <= 0.0
        ):
            return None
        eff_slc: float | None = float(slc_mib)
    else:
        detected = resolve_chip_slc_mib()
        eff_slc = None if detected is None else float(detected)
    if eff_slc is None or eff_slc <= 0.0:
        return None

    hidden = int(getattr(cfg, "hidden_size", 0) or 0)
    moe_inter = int(
        getattr(cfg, "moe_intermediate_size", getattr(cfg, "intermediate_size", 0)) or 0
    )
    if hidden > 0 and moe_inter > 0:
        qcfg = getattr(cfg, "quantization", None) or getattr(cfg, "quantization_config", None)
        omx_cfg = getattr(cfg, "omx_xort", None)
        if omx_cfg:
            # Mass-weighted bpw under the same Zipf(1.0) water-filled routing prior used by
            # `compute_moe_slc_crossover` below (hot experts occupy `[0, n_hot[l])`), falling back
            # to cold `xort_g128` (`2.25 bpw`) whenever format or `n_hot_per_layer` is unknown.
            bpw = 2.25
            if isinstance(omx_cfg, Mapping):
                fmt_bpw = {
                    "none": 2.25,
                    "": 2.25,
                    "uniform": 2.25,
                    "uniform_xort": 2.25,
                    "xort": 2.25,
                    "xort_g128": 2.25,
                    "xort2_g128": 2.25,
                    "e8cw_1500_ufp8": 1.5625,
                    "xort1_l8_ufp8": 1.125,
                    "xort3_g128": 3.25,
                    "xort3": 3.25,
                    "xort3_l12": 3.25,
                    "xort3_g128_v1": 3.25,
                    "mxfp4": 4.25,
                    "affine_q4_g128": 4.25,
                    "affine_q4_g64": 4.5,
                    "q4_g64": 4.5,
                    "affine_q4": 4.5,
                    "q4": 4.5,
                    "affine_q6_g64": 6.5,
                    "affine_q8_g128": 8.25,
                    "affine_q8_g64": 8.5,
                    "bf16": 16.0,
                    "fp16": 16.0,
                }
                raw_cold = omx_cfg.get("cold_codec")
                if not (isinstance(raw_cold, str) and raw_cold.strip()):
                    raw_cold = omx_cfg.get("cold_format")
                cold_bpw = (
                    fmt_bpw.get(raw_cold.strip().lower(), 2.25)
                    if isinstance(raw_cold, str)
                    else 2.25
                )
                raw_hot = omx_cfg.get("hot_format", "none")
                if raw_hot is None:
                    hot_bpw: float | None = cold_bpw
                elif isinstance(raw_hot, str):
                    hot_key = raw_hot.strip().lower()
                    hot_bpw = cold_bpw if hot_key in ("none", "", "uniform") else fmt_bpw.get(hot_key)
                else:
                    hot_bpw = None
                raw_nh = omx_cfg.get("n_hot_per_layer")
                if isinstance(raw_nh, np.ndarray) and raw_nh.ndim == 1:
                    raw_nh = raw_nh.tolist()
                if (
                    hot_bpw is not None
                    and hot_bpw != cold_bpw
                    and isinstance(raw_nh, Sequence)
                    and not isinstance(raw_nh, (str, bytes, bytearray))
                    and len(raw_nh) > 0
                    and all(
                        not isinstance(v, (bool, np.bool_))
                        and isinstance(v, (int, np.integer))
                        and 0 <= int(v) <= num_experts
                        for v in raw_nh
                    )
                ):
                    weights = [1.0 / (i + 1.0) for i in range(num_experts)]
                    pi = [0.0] * num_experts
                    free = list(range(num_experts))
                    rem = float(min(top_k, num_experts))
                    while free and rem > 0.0:
                        if rem >= len(free):
                            for idx in free:
                                pi[idx] = 1.0
                            break
                        scale = rem / sum(weights[idx] for idx in free)
                        next_free: list[int] = []
                        clamped = False
                        for idx in free:
                            cand = weights[idx] * scale
                            if cand >= 1.0:
                                pi[idx] = 1.0
                                rem -= 1.0
                                clamped = True
                            else:
                                next_free.append(idx)
                        if not clamped:
                            for idx in free:
                                pi[idx] = min(1.0, max(0.0, weights[idx] * scale))
                            break
                        free = next_free
                    pref = [0.0]
                    for p in pi:
                        pref.append(pref[-1] + p)
                    tot_mass = pref[-1]
                    if tot_mass > 0.0:
                        hot_mass = sum(pref[int(v)] / tot_mass for v in raw_nh) / float(len(raw_nh))
                        bpw = hot_mass * hot_bpw + (1.0 - hot_mass) * cold_bpw
                elif hot_bpw is not None and hot_bpw == cold_bpw:
                    bpw = cold_bpw
        elif (
            isinstance(qcfg, Mapping)
            and not isinstance(qcfg.get("bits"), bool)
            and isinstance(qcfg.get("bits"), (int, float))
        ):
            raw_bits = float(qcfg["bits"])
            raw_gs_obj = qcfg.get("group_size", 64)
            if raw_gs_obj is None:
                raw_gs_obj = 64
            if (
                np.isfinite(raw_bits)
                and raw_bits > 0.0
                and not isinstance(raw_gs_obj, bool)
                and isinstance(raw_gs_obj, (int, float))
                and np.isfinite(float(raw_gs_obj))
                and float(raw_gs_obj) > 0.0
            ):
                bpw = raw_bits + (32.0 / max(1.0, float(raw_gs_obj)))
            else:
                bpw = 2.25
        else:
            # Cold xort_g128 default (2.25 bpw; 3 * 2048 * 512 * 2.25 / 8 == 884_736 B).
            bpw = 2.25
        expert_bytes = float(3 * hidden * moe_inter) * bpw / 8.0
    else:
        expert_bytes = 884_736.0

    crossover = compute_moe_slc_crossover(
        num_experts=num_experts,
        top_k=min(top_k, num_experts),
        expert_bytes=expert_bytes,
        slc_mib=eff_slc,
    )
    b_star = int(crossover["b_star"])
    return b_star if b_star >= 1 else None


class _MeasuredWeightGiB(float):
    """Float resident-weight GiB measurement carrying whether cold-expert offload is active (`fs-4jtw`)."""

    __slots__ = ("offloaded",)

    def __new__(cls, value: float, *, offloaded: bool = False) -> "_MeasuredWeightGiB":
        obj = super().__new__(cls, float(value))
        obj.offloaded = bool(offloaded)
        return obj


def _is_nonneg_int_count(val: Any) -> bool:
    return (
        not isinstance(val, (bool, np.bool_))
        and isinstance(val, (int, np.integer))
        and int(val) >= 0
    )


def _coerce_valid_positive_weight_gib(val: Any) -> float | None:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    if not isinstance(val, (int, float, np.number)):
        return None
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        return None
    return f


def _is_cold_expert_offloaded(model: Any) -> bool:
    """Return True if `model` uses cold-expert offload (ratio > 0, pool, or bound layer store)."""
    if model is None:
        return False
    raw_ratio = getattr(model, "_cold_expert_offload_ratio", 0.0)
    if raw_ratio is not None:
        if isinstance(raw_ratio, (bool, np.bool_)):
            if bool(raw_ratio):
                return True
        elif isinstance(raw_ratio, (int, float, np.number)):
            r = float(raw_ratio)
            if not math.isfinite(r) or r > 0.0:
                return True
        else:
            return True
    if getattr(model, "_expert_offload_pool", None) is not None:
        return True
    layers = getattr(model, "layers", None)
    if isinstance(layers, Sequence) and not isinstance(layers, (str, bytes, bytearray)):
        for ly in layers:
            if getattr(ly, "_offload", None) is not None:
                return True
            mlp = getattr(ly, "mlp", None)
            if mlp is not None:
                if getattr(mlp, "_offload", None) is not None:
                    return True
                for sub_name in ("switch_mlp", "experts"):
                    sub = getattr(mlp, sub_name, None)
                    if sub is not None and getattr(sub, "_offload", None) is not None:
                        return True
    return False


_DEFAULT_ROLLING_FF_COALESCE_MAX = 32
_OFFLOAD_CLIFF_SAFETY_FACTOR = 0.90


def _resolve_rolling_ff_coalesce_max(ff_coalesce_max_tokens: int | None) -> int:
    """Resolve max packed-varlen FF tokens per slot (`FAST_QWEN4_ROLLING_FF_COALESCE_MAX`, default 32)."""
    if ff_coalesce_max_tokens is not None:
        if isinstance(ff_coalesce_max_tokens, (bool, np.bool_)) or not isinstance(
            ff_coalesce_max_tokens, (int, np.integer)
        ):
            raise ValueError(
                f"ff_coalesce_max_tokens must be an integer or None, got {ff_coalesce_max_tokens!r}"
            )
        return max(1, int(ff_coalesce_max_tokens))
    raw = os.environ.get("FAST_QWEN4_ROLLING_FF_COALESCE_MAX", "").strip()
    if not raw:
        return _DEFAULT_ROLLING_FF_COALESCE_MAX
    try:
        return max(1, int(raw))
    except ValueError as exc:
        raise ValueError(
            f"FAST_QWEN4_ROLLING_FF_COALESCE_MAX must be an integer, got {raw!r}"
        ) from exc


def _resolve_rolling_ff_coalesce_budget(
    ff_coalesce_token_budget: int | None,
    *,
    eff_b_slots: int,
) -> int:
    """Resolve packed-varlen token budget (`FAST_QWEN4_ROLLING_FF_COALESCE_BUDGET`, default `max(128, 2 * B)`)."""
    default_budget = max(128, 2 * max(1, int(eff_b_slots)))
    if ff_coalesce_token_budget is not None:
        if isinstance(ff_coalesce_token_budget, (bool, np.bool_)) or not isinstance(
            ff_coalesce_token_budget, (int, np.integer)
        ):
            raise ValueError(
                f"ff_coalesce_token_budget must be an integer or None, got {ff_coalesce_token_budget!r}"
            )
        return max(1, int(ff_coalesce_token_budget))
    raw = os.environ.get("FAST_QWEN4_ROLLING_FF_COALESCE_BUDGET", "").strip()
    if not raw:
        return default_budget
    try:
        return max(1, int(raw))
    except ValueError as exc:
        raise ValueError(
            f"FAST_QWEN4_ROLLING_FF_COALESCE_BUDGET must be an integer, got {raw!r}"
        ) from exc


def _resolve_rolling_ff_offload_guard(ff_coalesce_offload_guard: bool | None) -> bool:
    """Resolve Part B offload working-set cliff guard (`FAST_QWEN4_ROLLING_FF_OFFLOAD_GUARD`, default True)."""
    if ff_coalesce_offload_guard is not None:
        if not isinstance(ff_coalesce_offload_guard, (bool, np.bool_)):
            raise ValueError(
                f"ff_coalesce_offload_guard must be a bool or None, got {ff_coalesce_offload_guard!r}"
            )
        return bool(ff_coalesce_offload_guard)
    raw = os.environ.get("FAST_QWEN4_ROLLING_FF_OFFLOAD_GUARD", "").strip().lower()
    if not raw:
        return True
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"FAST_QWEN4_ROLLING_FF_OFFLOAD_GUARD must be a boolean string, got {raw!r}"
    )


def _inspect_offload_expert_capacity(
    model: Any,
) -> tuple[bool, int, int, int, int | None]:
    """Return `(is_offloaded, num_experts, top_k, bottleneck_n_hot, bottleneck_slab)` across offloaded MoE layers."""
    cfg = getattr(model, "config", None)
    raw_e = getattr(cfg, "num_experts", 256)
    raw_k = getattr(cfg, "num_experts_per_tok", 8)
    num_experts = int(raw_e) if _is_nonneg_int_count(raw_e) and int(raw_e) > 0 else 256
    top_k = int(raw_k) if _is_nonneg_int_count(raw_k) and int(raw_k) > 0 else 8
    if not _is_cold_expert_offloaded(model):
        return False, num_experts, top_k, 0, None

    layer_caps: list[tuple[int, int]] = []

    def _record_store_cap(store: Any, extra_n_hot: int = 0) -> None:
        if store is None:
            return
        slab = getattr(store, "slab_capacity", None)
        if not _is_nonneg_int_count(slab):
            return
        slab_i = max(0, int(slab))
        nh_raw = getattr(store, "n_hot", None)
        nh = max(0, int(nh_raw) if _is_nonneg_int_count(nh_raw) else extra_n_hot)
        pinned_eff = 0
        pinned_ids = getattr(store, "_pinned_cold_ids", None)
        if getattr(store, "_bound", False) and isinstance(
            pinned_ids, (set, frozenset, list, tuple)
        ):
            pinned_eff = min(slab_i, len(pinned_ids))
        else:
            pinned_raw = getattr(store, "pinned_cold_count", 0)
            if _is_nonneg_int_count(pinned_raw):
                pinned_eff = min(slab_i, int(pinned_raw))
        layer_caps.append((nh + pinned_eff, max(0, slab_i - pinned_eff)))

    pool = getattr(model, "_expert_offload_pool", None)
    pool_layers = getattr(pool, "layers", None)
    if isinstance(pool_layers, Mapping):
        for st in pool_layers.values():
            _record_store_cap(st)
    elif isinstance(pool_layers, Sequence) and not isinstance(pool_layers, (str, bytes)):
        for st in pool_layers:
            _record_store_cap(st)

    if not layer_caps:
        layers = getattr(model, "layers", None)
        if isinstance(layers, Sequence) and not isinstance(layers, (str, bytes, bytearray)):
            for ly in layers:
                _record_store_cap(getattr(ly, "_offload", None))
                mlp = getattr(ly, "mlp", None)
                if mlp is not None:
                    _record_store_cap(getattr(mlp, "_offload", None))
                    for sub_name in ("switch_mlp", "experts"):
                        sub = getattr(mlp, sub_name, None)
                        if sub is not None:
                            sub_nh = getattr(sub, "n_hot", 0)
                            extra_nh = int(sub_nh) if _is_nonneg_int_count(sub_nh) else 0
                            _record_store_cap(
                                getattr(sub, "_offload", None), extra_n_hot=extra_nh
                            )

    if layer_caps:
        # Select the tightest bottleneck layer by cold-slab safe token budget (or cold coverage ratio).
        def _cap_rank(pair: tuple[int, int]) -> tuple[float, float, int]:
            nh, slab = pair
            e_cold = max(0, num_experts - nh)
            if e_cold == 0 or slab >= e_cold:
                return (float("inf"), 1.0, nh + slab)
            if slab <= 0:
                return (0.0, 0.0, nh)
            safe_n = compute_offload_safe_varlen_token_budget(
                num_experts=num_experts,
                top_k=top_k,
                n_hot=nh,
                slab_capacity=slab,
            )
            eff_n = float("inf") if safe_n is None else float(safe_n)
            return (eff_n, float(slab) / float(e_cold), nh + slab)

        bn_nh, bn_slab = min(layer_caps, key=_cap_rank)
        return True, num_experts, top_k, bn_nh, bn_slab

    raw_ratio = getattr(model, "_cold_expert_offload_ratio", 0.0)
    if isinstance(raw_ratio, (int, float, np.number)) and not isinstance(
        raw_ratio, (bool, np.bool_)
    ):
        rf = float(raw_ratio)
        if not math.isfinite(rf) or rf >= 1.0:
            return True, num_experts, top_k, 0, 0
        if rf > 0.0:
            return True, num_experts, top_k, 0, slab_capacity_for_ratio(num_experts, rf)
    return True, num_experts, top_k, 0, 0


def compute_offload_safe_varlen_token_budget(
    *,
    num_experts: int,
    top_k: int,
    c_hot: int | None = None,
    n_hot: int = 0,
    slab_capacity: int | None = None,
    safety_factor: float = _OFFLOAD_CLIFF_SAFETY_FACTOR,
) -> int | None:
    """Upper-bound packed varlen tokens `N_safe` so expected cold-expert union fits `safety * slab`.

    For standard `ExpertOffloadPool` (`n_hot == 0`, `slab = c_hot`), all `E` experts compete for the
    LRU slab: `E * (1 - (1 - k/E)^N) <= safety * slab`.
    For `OmxXortOffloadPool` (`n_hot > 0`), pinned hot experts `[0, n_hot)` never absorb cold misses
    from `[n_hot, E)`, so cold misses obey `(E - n_hot) * (1 - (1 - k/E)^N) <= safety * slab`.
    Returns `None` (unclamped) when all experts fit resident (`n_hot + slab >= E`).
    """
    e = int(num_experts)
    k = int(top_k)
    nh = max(0, int(n_hot))
    if slab_capacity is not None:
        slab = int(slab_capacity)
    elif c_hot is not None:
        slab = int(c_hot) - nh if nh > 0 else int(c_hot)
    else:
        return 1
    if e <= 0 or k <= 0:
        return 1
    if nh >= e or nh + max(0, slab) >= e:
        return None
    if slab <= 0:
        return 1
    sf = float(safety_factor)
    if not math.isfinite(sf) or sf <= 0.0:
        return 1
    e_cold = e - nh
    p = min(1.0 - 1e-9, float(k) / float(e))
    target = min(float(e_cold) - 1e-6, sf * float(slab))
    u_one = float(e_cold) * p
    if target <= u_one:
        return 1
    n_safe = int(math.floor(math.log1p(-target / float(e_cold)) / math.log1p(-p)))
    return max(1, n_safe)


def _resolve_resident_weight_gib_for_sparse(
    explicit_weight_gib: Any, model: Any
) -> float | None:
    """Resolve positive finite resident weight GiB for sparse KV sizing (never coerces `None -> 0.0`)."""
    if explicit_weight_gib is not None:
        return _coerce_valid_positive_weight_gib(explicit_weight_gib)
    return _coerce_valid_positive_weight_gib(_estimate_resident_weight_gib(model))


def _resolve_effective_host_ram_bytes(cached_host_bytes: int) -> int:
    """Resolve host physical RAM bytes while honoring test monkeypatches on rolling or hw_check."""
    from fast_shared import hw_check as _hw_check

    if host_phys_memory_bytes is not _ORIG_HOST_PHYS_MEMORY_BYTES:
        return int(host_phys_memory_bytes())
    if _hw_check.host_phys_memory_bytes is not _ORIG_HOST_PHYS_MEMORY_BYTES:
        return int(_hw_check.host_phys_memory_bytes())
    return int(cached_host_bytes or host_phys_memory_bytes())


def _estimate_resident_weight_gib(model: Any) -> float | None:
    """Estimate GPU-resident model weights in GiB without allocating or syncing (`fs-rc5q`, `fs-4jtw`).

    Handles standard resident MLX weights, `OmxXortSwitchGLUAdapter` (`adapter.resident_nbytes`),
    and `ExpertOffloadPool` / `OmxXortOffloadPool` / `ColdExpertLayerStore` resident cold slab
    bytes accurately without double-counting. Returns a `_MeasuredWeightGiB` (`offloaded=True`)
    when cold-expert offload is active and measurable so callers get exact UMA sizing while
    keeping compact `B=6` disabled. Returns ``None`` when weights or offload slabs are genuinely
    unmeasurable (callers must fail closed and NEVER coerce ``None -> 0.0``).
    """
    if model is None:
        return None
    offloaded = _is_cold_expert_offloaded(model)
    seen_leaves: dict[int, Any] = {}
    seen_visit_containers: dict[int, Any] = {}
    seen_buf_containers: dict[int, Any] = {}
    total_bytes = 0
    discovered_omx_adapters: list[Any] = []
    seen_omx_adapter_ids: dict[int, Any] = {}
    discovered_offload_modules: list[tuple[Any, Any]] = []
    seen_offload_module_ids: dict[int, Any] = {}

    def _record_module_offload_hooks(mod: Any) -> None:
        nonlocal offloaded
        if mod is None:
            return
        if bool(getattr(mod, "is_omx_xort", False)) or (
            type(mod).__name__ == "OmxXortSwitchGLUAdapter"
        ):
            mid = id(mod)
            if mid not in seen_omx_adapter_ids:
                seen_omx_adapter_ids[mid] = mod
                discovered_omx_adapters.append(mod)
        store = getattr(mod, "_offload", None)
        if store is not None:
            offloaded = True
            mid = id(mod)
            if mid not in seen_offload_module_ids:
                seen_offload_module_ids[mid] = mod
                discovered_offload_modules.append((mod, store))

    def _visit(root: Any) -> None:
        nonlocal total_bytes
        if root is None:
            return
        stack: list[Any] = [root]
        while stack:
            obj = stack.pop()
            if obj is None:
                continue
            if isinstance(obj, mx.array):
                oid = id(obj)
                if oid not in seen_leaves:
                    seen_leaves[oid] = obj
                    total_bytes += int(obj.nbytes)
                continue
            if isinstance(obj, Mapping):
                cid = id(obj)
                if cid in seen_visit_containers:
                    continue
                seen_visit_containers[cid] = obj
                stack.extend(obj.values())
                continue
            if isinstance(obj, (list, tuple)):
                cid = id(obj)
                if cid in seen_visit_containers:
                    continue
                seen_visit_containers[cid] = obj
                stack.extend(obj)

    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        _visit(params_fn())

    apply_fn = getattr(model, "apply_to_modules", None)
    if callable(apply_fn):
        def _visit_module(_path: Any, child: Any) -> None:
            _record_module_offload_hooks(child)
            groups = getattr(child, "_packed", None)
            if groups is not None:
                for grp in groups:
                    grp_params = getattr(grp, "parameters", None)
                    if callable(grp_params):
                        _visit(grp_params())
            for mapping in (
                child if isinstance(child, Mapping) else None,
                getattr(child, "__dict__", None),
            ):
                if isinstance(mapping, Mapping):
                    for attr_name, attr_val in mapping.items():
                        if isinstance(attr_name, str) and attr_name.startswith("_") and attr_name != "_packed":
                            if isinstance(attr_val, mx.array):
                                _visit(attr_val)
                            elif isinstance(attr_val, (list, tuple, Mapping)):
                                _visit(attr_val)

        apply_fn(_visit_module)

    layers_seq = getattr(model, "layers", None)
    if isinstance(layers_seq, Sequence) and not isinstance(layers_seq, (str, bytes, bytearray)):
        for ly in layers_seq:
            _record_module_offload_hooks(ly)
            mlp = getattr(ly, "mlp", None)
            if mlp is not None:
                _record_module_offload_hooks(mlp)
                for sub_name in ("switch_mlp", "experts"):
                    sub = getattr(mlp, sub_name, None)
                    if sub is not None:
                        _record_module_offload_hooks(sub)

    def _visit_buf(root: Any) -> None:
        nonlocal total_bytes
        if root is None:
            return
        stack: list[Any] = [root]
        while stack:
            buf = stack.pop()
            if buf is None:
                continue
            if isinstance(buf, (bytes, bytearray)):
                oid = id(buf)
                if oid not in seen_leaves:
                    seen_leaves[oid] = buf
                    total_bytes += len(buf)
                continue
            if isinstance(buf, (memoryview, mx.array, np.ndarray)):
                oid = id(buf)
                if oid not in seen_leaves:
                    seen_leaves[oid] = buf
                    total_bytes += int(buf.nbytes)
                continue
            if isinstance(buf, Mapping):
                cid = id(buf)
                if cid in seen_buf_containers:
                    continue
                seen_buf_containers[cid] = buf
                stack.extend(buf.values())
                continue
            if isinstance(buf, (list, tuple)):
                cid = id(buf)
                if cid in seen_buf_containers:
                    continue
                seen_buf_containers[cid] = buf
                stack.extend(buf)

    ple_tables = getattr(model, "ple_embeddings", None)
    if isinstance(ple_tables, Mapping):
        for tbl in ple_tables.values():
            tbl_dict = getattr(tbl, "__dict__", None)
            if isinstance(tbl_dict, dict):
                for attr_val in tbl_dict.values():
                    if isinstance(attr_val, mx.array):
                        _visit(attr_val)
            # Count CPU-resident PLE byte buffers when loaded with ple_mmap=False (`fs-rc5q`).
            _visit_buf(getattr(tbl, "_resident", None))
            _visit_buf(getattr(tbl, "_resident_side", None))

    cold_head = getattr(model, "_cold_lm_head", None)
    if cold_head is not None and id(cold_head) not in seen_leaves:
        raw_wired = getattr(cold_head, "wired_bytes", 0)
        if (
            not isinstance(raw_wired, bool)
            and isinstance(raw_wired, (int, np.integer))
            and int(raw_wired) > 0
        ):
            already = 0
            seen_already: dict[int, Any] = {}
            cold_dict = getattr(cold_head, "__dict__", None)
            if isinstance(cold_dict, Mapping):
                for attr_val in cold_dict.values():
                    if isinstance(attr_val, mx.array):
                        aid = id(attr_val)
                        if aid in seen_leaves and aid not in seen_already:
                            seen_already[aid] = attr_val
                            already += int(attr_val.nbytes)
            total_bytes += max(0, int(raw_wired) - already)
            seen_leaves[id(cold_head)] = cold_head

    def _collect_counted_mx_bytes(roots: Sequence[Any]) -> tuple[int, list[mx.array]]:
        already_b = 0
        seen_local_arr: dict[int, Any] = {}
        seen_local_ctr: dict[int, Any] = {}
        found_arrs: list[mx.array] = []
        stack: list[Any] = list(roots)
        while stack:
            cur = stack.pop()
            if cur is None:
                continue
            if isinstance(cur, mx.array):
                aid = id(cur)
                if aid not in seen_local_arr:
                    seen_local_arr[aid] = cur
                    found_arrs.append(cur)
                    if aid in seen_leaves:
                        already_b += int(cur.nbytes)
                continue
            cid = id(cur)
            if cid in seen_local_ctr:
                continue
            if isinstance(cur, Mapping):
                seen_local_ctr[cid] = cur
                stack.extend(cur.values())
                continue
            if isinstance(cur, (list, tuple)):
                seen_local_ctr[cid] = cur
                stack.extend(cur)
                continue
            p_fn = getattr(cur, "parameters", None)
            if callable(p_fn):
                seen_local_ctr[cid] = cur
                stack.append(p_fn())
        return already_b, found_arrs

    accounted_stores: dict[int, Any] = {}
    measurable_omx_adapters = 0
    measurable_offload_stores = 0
    unmeasurable_offload = False

    # 1. Count `OmxXortSwitchGLUAdapter` via `adapter.resident_nbytes` (deduped against `seen_leaves`).
    for adapter in discovered_omx_adapters:
        raw_res = getattr(adapter, "resident_nbytes", None)
        if not _is_nonneg_int_count(raw_res):
            if offloaded or getattr(adapter, "_offload", None) is not None:
                unmeasurable_offload = True
            continue
        roots: list[Any] = []
        if isinstance(adapter, Mapping):
            roots.append(adapter)
        a_dict = getattr(adapter, "__dict__", None)
        if isinstance(a_dict, Mapping):
            roots.extend(
                v for k, v in a_dict.items() if k not in ("_offload", "_weights_cache")
            )
        p_fn = getattr(adapter, "parameters", None)
        if callable(p_fn):
            roots.append(p_fn())
        already_b, found_arrs = _collect_counted_mx_bytes(roots)
        total_bytes += max(0, int(raw_res) - already_b)
        for arr in found_arrs:
            seen_leaves[id(arr)] = arr
        measurable_omx_adapters += 1

        ad_store = getattr(adapter, "_offload", None)
        if ad_store is not None:
            st_cold_res = getattr(ad_store, "resident_cold_nbytes", None)
            if st_cold_res is not None and not _is_nonneg_int_count(st_cold_res):
                unmeasurable_offload = True
            else:
                ad_cold_res = getattr(adapter, "resident_cold_nbytes", None)
                if (
                    not _is_nonneg_int_count(st_cold_res)
                    or not _is_nonneg_int_count(ad_cold_res)
                    or int(ad_cold_res) >= int(st_cold_res)
                ):
                    accounted_stores[id(ad_store)] = ad_store
                    measurable_offload_stores += 1

    # 2. Count standard `ColdExpertLayerStore` (or other layer `_offload` stores) bound on modules.
    for mod, store in discovered_offload_modules:
        if id(store) in accounted_stores:
            continue
        raw_cold = getattr(store, "resident_cold_nbytes", None)
        if not _is_nonneg_int_count(raw_cold):
            unmeasurable_offload = True
            continue
        mod_roots: list[Any] = []
        for proj_name in ("gate_up_proj", "down_proj"):
            proj = getattr(mod, proj_name, None)
            if proj is not None:
                mod_roots.append(proj)
        for view_attr in ("_view_owners", "_view_aliases"):
            views = getattr(store, view_attr, None)
            if isinstance(views, (list, tuple)):
                mod_roots.append(views)
        already_b, found_arrs = _collect_counted_mx_bytes(mod_roots)
        total_bytes += max(0, int(raw_cold) - already_b)
        for arr in found_arrs:
            seen_leaves[id(arr)] = arr
        accounted_stores[id(store)] = store
        measurable_offload_stores += 1

    # 3. Count any remaining `ColdExpertLayerStore` / `OmxXortColdLayerStore` registered on the offload pool.
    pool = getattr(model, "_expert_offload_pool", None)
    if pool is not None:
        pool_layers = getattr(pool, "layers", None)
        if isinstance(pool_layers, Mapping) and len(pool_layers) > 0:
            for store in pool_layers.values():
                if store is None:
                    unmeasurable_offload = True
                    continue
                if id(store) in accounted_stores:
                    measurable_offload_stores += 1
                    continue
                adapter_ref = getattr(store, "_adapter_ref", None)
                if callable(adapter_ref):
                    linked_adapter = adapter_ref()
                    if linked_adapter is not None and id(linked_adapter) in seen_omx_adapter_ids:
                        st_cold_res = getattr(store, "resident_cold_nbytes", None)
                        if st_cold_res is not None and not _is_nonneg_int_count(st_cold_res):
                            unmeasurable_offload = True
                            continue
                        ad_cold_res = getattr(linked_adapter, "resident_cold_nbytes", None)
                        if (
                            not _is_nonneg_int_count(st_cold_res)
                            or not _is_nonneg_int_count(ad_cold_res)
                            or int(ad_cold_res) >= int(st_cold_res)
                        ):
                            accounted_stores[id(store)] = store
                            measurable_offload_stores += 1
                            continue
                raw_cold = getattr(store, "resident_cold_nbytes", None)
                if not _is_nonneg_int_count(raw_cold):
                    unmeasurable_offload = True
                    continue
                store_roots: list[Any] = []
                for view_attr in ("_view_owners", "_view_aliases"):
                    views = getattr(store, view_attr, None)
                    if isinstance(views, (list, tuple)):
                        store_roots.append(views)
                already_b, found_arrs = _collect_counted_mx_bytes(store_roots)
                total_bytes += max(0, int(raw_cold) - already_b)
                for arr in found_arrs:
                    seen_leaves[id(arr)] = arr
                accounted_stores[id(store)] = store
                measurable_offload_stores += 1
        elif measurable_offload_stores == 0 and measurable_omx_adapters == 0:
            unmeasurable_offload = True

    if offloaded and (
        unmeasurable_offload
        or (measurable_offload_stores == 0 and measurable_omx_adapters == 0)
    ):
        return None
    if total_bytes <= 0:
        return None
    gib = float(total_bytes) / float(1 << 30)
    if offloaded:
        return _MeasuredWeightGiB(gib, offloaded=True)
    return gib


def _extract_positive_int_limit(val: Any) -> int | None:
    if (
        val is not None
        and not isinstance(val, (bool, np.bool_))
        and isinstance(val, (int, np.integer))
        and int(val) > 0
    ):
        return int(val)
    return None


def _resolve_engine_wired_limit_bytes(
    engine: Any,
    model: Any = None,
    *,
    include_env: bool = True,
) -> int | None:
    """Resolve tightest active Metal wired-memory cap across env, engine, `_limits`, lifecycle, and model (`fs-gxzj`)."""
    candidates: list[int] = []
    if include_env:
        try:
            from fast_shared.worker_hooks import safe_wired_limit_bytes_from_env

            env_cap = _extract_positive_int_limit(safe_wired_limit_bytes_from_env())
            if env_cap is not None:
                candidates.append(env_cap)
        except Exception:
            pass

    limits_obj = getattr(engine, "_limits", None)
    if limits_obj is not None and bool(getattr(limits_obj, "_active", False)):
        try:
            from . import engine as _fq4_engine_mod

            active_wl = _extract_positive_int_limit(getattr(_fq4_engine_mod, "_WIRED_LIMIT", None))
            if active_wl is not None:
                candidates.append(active_wl)
        except Exception:
            pass

    sources = (
        engine,
        model,
        getattr(engine, "_memory_lifecycle", None),
        limits_obj,
        getattr(limits_obj, "lifecycle", None) if limits_obj is not None else None,
        getattr(engine, "_memory_governor", None),
    )
    attrs = (
        "effective_wired_limit_bytes",
        "applied_wired_limit_bytes",
        "_applied_worker_wired_limit_bytes",
        "_applied_wired_limit",
        "wired_limit_bytes",
    )
    for obj in sources:
        if obj is None:
            continue
        if isinstance(obj, Mapping):
            for key in attrs:
                v = _extract_positive_int_limit(obj.get(key))
                if v is not None:
                    candidates.append(v)
        else:
            for attr in attrs:
                v = _extract_positive_int_limit(getattr(obj, attr, None))
                if v is not None:
                    candidates.append(v)
    return min(candidates) if candidates else None


def _estimate_per_slot_kv_bytes(
    model: Any,
    *,
    capacity: int | None,
    kv_mode: str = "auto",
    gdn_state_mode: str = "int8_ef4",
    indexer_mode: str = "auto",
    b_slots: int = 1,
    host_bytes: int | None = None,
    group_size: int = 64,
) -> int | None:
    """Estimate exact per-slot QSA + GDN + PLE rolling cache bytes for bounded `capacity` (`fs-cnwh`)."""
    if (
        model is None
        or capacity is None
        or isinstance(capacity, (bool, np.bool_))
        or not isinstance(capacity, (int, np.integer))
        or int(capacity) <= 0
    ):
        return None
    cap = int(capacity)
    slots = max(1, int(b_slots))
    cfg = getattr(model, "config", None)
    layers = getattr(model, "layers", None)
    full_layers: list[tuple[int, Any]] = []
    lin_layers: list[tuple[int, Any]] = []
    ple_layers: list[Any] = []
    if isinstance(layers, Sequence) and not isinstance(layers, (str, bytes, bytearray)):
        for idx, ly in enumerate(layers):
            if getattr(ly, "is_linear", False):
                lin_layers.append((idx, ly))
            else:
                full_layers.append((idx, ly))
            if getattr(ly, "ple", None) is not None:
                ple_layers.append(ly)
        n_full = len(full_layers)
        n_lin = len(lin_layers)
    elif cfg is not None:
        raw_types = getattr(cfg, "layer_types", None)
        if isinstance(raw_types, Sequence) and not isinstance(raw_types, (str, bytes, bytearray)):
            n_lin = sum(1 for t in raw_types if str(t) == "linear_attention")
            n_full = len(raw_types) - n_lin
            lin_layers = [(i, None) for i, t in enumerate(raw_types) if str(t) == "linear_attention"]
        else:
            n_full = int(getattr(cfg, "num_hidden_layers", 0) or 0)
            n_lin = 0
    else:
        return None

    if n_full == 0 and n_lin == 0:
        return None

    total_per_slot = 0
    if n_full > 0:
        from .engine import resolve_qsa_indexer_mode, resolve_qsa_kv_mode

        sa0 = getattr(full_layers[0][1], "self_attn", None) if full_layers else None
        n_kv = int(
            getattr(
                sa0,
                "n_kv_heads",
                getattr(sa0, "num_kv_heads", getattr(cfg, "num_key_value_heads", 2)),
            )
            or 2
        )
        head_dim = int(getattr(sa0, "head_dim", getattr(cfg, "head_dim", 256)) or 256)
        d_idx = int(
            getattr(
                sa0,
                "index_head_dim",
                getattr(cfg, "indexer_head_dim", getattr(cfg, "index_head_dim", 128)),
            )
            or 128
        )
        ratio = max(
            1,
            int(getattr(sa0, "compress_ratio", getattr(cfg, "indexer_compress_ratio", 4)) or 4),
        )
        eff_kv = resolve_qsa_kv_mode(
            kv_mode,
            capacity=cap,
            b_slots=slots,
            head_dim=head_dim,
            host_bytes=host_bytes,
        )
        eff_idx = resolve_qsa_indexer_mode(
            indexer_mode,
            capacity=cap,
            b_slots=slots,
            index_head_dim=d_idx,
        )
        elem = 2
        if eff_kv == "bf16":
            kv_per_head_tok = head_dim * elem
        else:
            kv_bits = 4 if eff_kv == "q4_quarot" else 8
            gs = int(group_size)
            pack_d = (head_dim * kv_bits) // 32
            kv_per_head_tok = pack_d * 4 + 2 * max(1, head_dim // gs) * elem
        kv_bytes = 2 * cap * n_kv * kv_per_head_tok
        eff_hot_cap = 64 if slots == 1 else 32
        bf16_window_bytes = (
            2 * (8 + eff_hot_cap) * n_kv * head_dim * elem
            if eff_kv == "q4_quarot"
            else 0
        )
        idx_cap = min(cap, 32)
        index_keys_bytes = idx_cap * d_idx * elem
        n_blocks = cap // ratio
        pooled_bytes = (n_blocks * 32) if eff_idx != "bf16" else (n_blocks * d_idx * elem)
        positions_bytes = cap * 3 * 4
        total_per_slot += n_full * (kv_bytes + bf16_window_bytes + index_keys_bytes + pooled_bytes) + positions_bytes

    if n_lin > 0:
        norm_gdn = normalize_gdn_state_mode(gdn_state_mode)
        default_hv = int(getattr(cfg, "linear_num_value_heads", 32) or 32)
        default_kh = int(getattr(cfg, "linear_num_key_heads", 16) or 16)
        default_dk = int(getattr(cfg, "linear_key_head_dim", 128) or 128)
        default_dv = int(getattr(cfg, "linear_value_head_dim", 128) or 128)
        default_ck = max(1, int(getattr(cfg, "linear_conv_kernel_dim", 4) or 4) - 1)
        default_ch = 2 * default_kh * default_dk + default_hv * default_dv
        for li, ly in lin_layers:
            la = getattr(ly, "linear_attn", None) if ly is not None else None
            hv = int(getattr(la, "hv", default_hv) or default_hv)
            dk = int(getattr(la, "dk", default_dk) or default_dk)
            dv = int(getattr(la, "dv", default_dv) or default_dv)
            ch = int(getattr(la, "channels", default_ch) or default_ch)
            conv_depth = max(0, int(getattr(la, "kernel_size", default_ck + 1) or (default_ck + 1)) - 1)
            state_mode_fn = getattr(la, "state_mode", None)
            if callable(state_mode_fn):
                eff_gdn = str(state_mode_fn(norm_gdn))
            else:
                eff_gdn = str(resolve_qwen4_gdn_layer_state_mode(li, norm_gdn))
            if eff_gdn in ("int8_ef4", "int8_blk32") and (dk < 32 or dk % 32 != 0):
                eff_gdn = "fp32"
            if eff_gdn == "int8_ef4":
                rec_bytes = hv * dv * (dk + (dk // 32) * 2 + (dk // 4) * 2)
            elif eff_gdn == "int8_blk32":
                rec_bytes = hv * dv * (dk + (dk // 32) * 2)
            elif eff_gdn == "bf16":
                rec_bytes = hv * dv * dk * 2
            else:
                rec_bytes = hv * dv * dk * 4
            conv_bytes = conv_depth * ch * 2
            total_per_slot += rec_bytes + conv_bytes

    if ple_layers and cfg is not None:
        hc_dim = int(getattr(cfg, "hc_count", 4) or 4) * int(getattr(cfg, "hidden_size", 0) or 0)
        if hc_dim > 0:
            for ly in ple_layers:
                ple_mod = getattr(ly, "ple", None)
                slen = max(1, int(getattr(ple_mod, "short_conv_state_len", 3) or 3))
                total_per_slot += hc_dim * slen * 2

    return total_per_slot if total_per_slot > 0 else None


def _max_b_slots(
    host_gib: float,
    *,
    resident_weight_gib: float | None = None,
    offloaded: bool = False,
    per_slot_kv_bytes: int | None = None,
    runtime_margin_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    max_uma_fraction: float = DEFAULT_SLOT_MAX_UMA_FRACTION,
) -> int:
    is_offloaded = bool(offloaded) or bool(getattr(resident_weight_gib, "offloaded", False))
    valid_weight_gib = _coerce_valid_positive_weight_gib(resident_weight_gib)
    compact = (
        not is_offloaded
        and host_gib < 36.0
        and valid_weight_gib is not None
        and valid_weight_gib <= _COMPACT_24G_MAX_WEIGHT_GIB
    )
    weight_bytes = (
        int(round(valid_weight_gib * float(1 << 30)))
        if valid_weight_gib is not None
        else None
    )
    valid_kv = (
        int(per_slot_kv_bytes)
        if (
            per_slot_kv_bytes is not None
            and not isinstance(per_slot_kv_bytes, (bool, np.bool_))
            and isinstance(per_slot_kv_bytes, (int, np.integer))
            and int(per_slot_kv_bytes) > 0
        )
        else None
    )
    return maximum_slots(
        host_gib,
        compact=compact,
        resident_weight_bytes=weight_bytes,
        per_slot_kv_bytes=valid_kv,
        runtime_margin_bytes=runtime_margin_bytes,
        wired_limit_bytes=wired_limit_bytes,
        max_uma_fraction=max_uma_fraction,
    )


_ORIG_MAX_B_SLOTS = _max_b_slots


def _resolve_max_b_slots(
    host_gib: float,
    *,
    resident_weight_gib: float | None = None,
    offloaded: bool = False,
    per_slot_kv_bytes: int | None = None,
    runtime_margin_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    model: Any = None,
    capacity: int | None = None,
    kv_mode: str = "auto",
    gdn_state_mode: str = "int8_ef4",
    indexer_mode: str = "auto",
    host_bytes: int | None = None,
) -> int:
    """Invoke `_max_b_slots` while staying compatible with legacy 1-arg test monkeypatches."""
    eff_offloaded = bool(offloaded) or bool(getattr(resident_weight_gib, "offloaded", False))
    if _max_b_slots is not _ORIG_MAX_B_SLOTS:
        eff_weight = None if eff_offloaded else resident_weight_gib
        if eff_weight is not None and host_gib < 36.0:
            try:
                return int(_max_b_slots(host_gib, resident_weight_gib=eff_weight))
            except TypeError:
                return int(_max_b_slots(host_gib))
        return int(_max_b_slots(host_gib))

    if per_slot_kv_bytes is not None:
        return int(
            _max_b_slots(
                host_gib,
                resident_weight_gib=resident_weight_gib,
                offloaded=eff_offloaded,
                per_slot_kv_bytes=per_slot_kv_bytes,
                runtime_margin_bytes=runtime_margin_bytes,
                wired_limit_bytes=wired_limit_bytes,
            )
        )

    if model is not None and capacity is not None and int(capacity) > 0:
        eff_host_bytes = (
            int(host_bytes)
            if (host_bytes is not None and int(host_bytes) > 0)
            else int(round(float(host_gib) * float(1 << 30)))
        )
        valid_w = _coerce_valid_positive_weight_gib(resident_weight_gib)
        if valid_w is None:
            return int(
                _max_b_slots(
                    host_gib,
                    resident_weight_gib=None,
                    offloaded=eff_offloaded,
                )
            )
        if host_gib <= 10.0:
            upper = 2
        elif host_gib >= 36.0:
            upper = 16
        else:
            upper = 6 if (not eff_offloaded and valid_w <= _COMPACT_24G_MAX_WEIGHT_GIB) else 4
        for cand_b in range(upper, 0, -1):
            ps_b = _estimate_per_slot_kv_bytes(
                model,
                capacity=int(capacity),
                kv_mode=kv_mode,
                gdn_state_mode=gdn_state_mode,
                indexer_mode=indexer_mode,
                b_slots=cand_b,
                host_bytes=eff_host_bytes,
            )
            if ps_b is None:
                break
            fit_b = int(
                _max_b_slots(
                    host_gib,
                    resident_weight_gib=resident_weight_gib,
                    offloaded=eff_offloaded,
                    per_slot_kv_bytes=ps_b,
                    runtime_margin_bytes=runtime_margin_bytes,
                    wired_limit_bytes=wired_limit_bytes,
                )
            )
            if fit_b >= cand_b:
                return cand_b
        else:
            return 1

    return int(
        _max_b_slots(
            host_gib,
            resident_weight_gib=resident_weight_gib,
            offloaded=eff_offloaded,
            runtime_margin_bytes=runtime_margin_bytes,
            wired_limit_bytes=wired_limit_bytes,
        )
    )


def _clamp_b_slots_to_two_cap(
    requested_b_slots: int,
    host_gib: float,
    *,
    resident_weight_gib: float | None = None,
    offloaded: bool = False,
    per_slot_kv_bytes: int | None = None,
    runtime_margin_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    model: Any = None,
    capacity: int | None = None,
    kv_mode: str = "auto",
    gdn_state_mode: str = "int8_ef4",
    indexer_mode: str = "auto",
    host_bytes: int | None = None,
) -> int:
    """Return the largest `b` in `[1, requested_b_slots]` that fits Two-Cap at its own `b_slots=b`.

    Prevents non-monotonic `kv_mode='auto'` / `indexer_mode` precision cliffs where a larger
    `max_slots` promotes to `q4_quarot` while a smaller admitted `eff_b_slots` falls back to
    `bf16` (~3-4x larger KV per slot) and would otherwise breach Two-Cap (`fs-cnwh`).
    """
    req = max(1, int(requested_b_slots))
    eff_offloaded = bool(offloaded) or bool(getattr(resident_weight_gib, "offloaded", False))
    if (
        _max_b_slots is not _ORIG_MAX_B_SLOTS
        or per_slot_kv_bytes is not None
        or model is None
        or capacity is None
        or int(capacity) <= 0
    ):
        cap = _resolve_max_b_slots(
            host_gib,
            resident_weight_gib=resident_weight_gib,
            offloaded=eff_offloaded,
            per_slot_kv_bytes=per_slot_kv_bytes,
            runtime_margin_bytes=runtime_margin_bytes,
            wired_limit_bytes=wired_limit_bytes,
            model=model,
            capacity=capacity,
            kv_mode=kv_mode,
            gdn_state_mode=gdn_state_mode,
            indexer_mode=indexer_mode,
            host_bytes=host_bytes,
        )
        return max(1, min(req, cap))

    valid_w = _coerce_valid_positive_weight_gib(resident_weight_gib)
    if valid_w is None:
        cap = int(
            _max_b_slots(
                host_gib,
                resident_weight_gib=None,
                offloaded=eff_offloaded,
            )
        )
        return max(1, min(req, cap))

    if host_gib <= 10.0:
        upper = 2
    elif host_gib >= 36.0:
        upper = 16
    else:
        upper = 6 if (not eff_offloaded and valid_w <= _COMPACT_24G_MAX_WEIGHT_GIB) else 4

    eff_host_bytes = (
        int(host_bytes)
        if (host_bytes is not None and int(host_bytes) > 0)
        else int(round(float(host_gib) * float(1 << 30)))
    )
    for cand_b in range(min(req, upper), 0, -1):
        ps_b = _estimate_per_slot_kv_bytes(
            model,
            capacity=int(capacity),
            kv_mode=kv_mode,
            gdn_state_mode=gdn_state_mode,
            indexer_mode=indexer_mode,
            b_slots=cand_b,
            host_bytes=eff_host_bytes,
        )
        if ps_b is None:
            cap = int(
                _max_b_slots(
                    host_gib,
                    resident_weight_gib=resident_weight_gib,
                    offloaded=eff_offloaded,
                    runtime_margin_bytes=runtime_margin_bytes,
                    wired_limit_bytes=wired_limit_bytes,
                )
            )
            return max(1, min(req, cap))
        fit_b = int(
            _max_b_slots(
                host_gib,
                resident_weight_gib=resident_weight_gib,
                offloaded=eff_offloaded,
                per_slot_kv_bytes=ps_b,
                runtime_margin_bytes=runtime_margin_bytes,
                wired_limit_bytes=wired_limit_bytes,
            )
        )
        if fit_b >= cand_b:
            return cand_b
    return 1


def _make_doc_rng(seed: int | None, doc_index: int) -> np.random.Generator:
    if seed is None:
        return np.random.default_rng()
    if doc_index == 0:
        return np.random.default_rng(int(seed))
    return np.random.default_rng([int(seed), int(doc_index)])


def _validate_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _validate_pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _shape_tail_elems(shape: Sequence[int], start: int) -> int:
    total = 1
    for dim in shape[start:]:
        total *= int(dim)
    return total


def _align_up_disk(n: int) -> int:
    if n <= 0:
        return 0
    return ((int(n) + _DISK_PAGE_ALIGN - 1) // _DISK_PAGE_ALIGN) * _DISK_PAGE_ALIGN


def _estimate_borrowed_qsa_copy_bytes(
    cache: Qwen4Cache, slot_id: int, prefix_len: int
) -> int:
    """Bytes still copied by `BatchQSAKVCache._snapshot_slot(..., borrow=True)` on dense non-shared layers."""
    copied = 0
    local_n = max(0, int(prefix_len))
    for lc in cache.layers:
        if not isinstance(lc, BatchQSAKVCache):
            continue
        pad = int(lc.left_padding[slot_id])
        end = pad + local_n
        ratio = max(1, int(lc.compress_ratio))
        complete = local_n // ratio
        if lc._use_index_ring and lc.index_tail_ring is not None:
            ring = int(lc.index_tail_ring)
            avail_start = max(pad, int(lc._tail_floor[slot_id]))
            if end >= avail_start:
                keep = min(local_n, ring, end - avail_start)
                if keep > 0:
                    copied += keep * int(lc.index_head_dim) * int(lc.dtype.size)
        idx32 = getattr(lc, "_indexer_32b", None)
        will_idx32 = (
            idx32 is not None
            and bool(lc._indexer_32b_slot_pos_ok[slot_id])
            and (lc.indexer_mode == "rb2_112_32b" or pad == 0)
            and int(idx32.slot_n_blocks[slot_id]) >= complete
            and getattr(lc, "_shared_prefix", None) is None
        )
        if will_idx32 and idx32 is not None:
            if bool(idx32.slot_calibrated[slot_id]) and idx32._keys_u64 is not None:
                copied += (
                    complete
                    * _shape_tail_elems(idx32._keys_u64.shape, 2)
                    * int(idx32._keys_u64.dtype.size)
                )
            elif complete > 0 and idx32._slot_staging_k[slot_id]:
                b0 = idx32._slot_staging_k[slot_id][0]
                copied += complete * _shape_tail_elems(b0.shape, 1) * int(b0.dtype.size)
        elif int(lc.pooled_keys.shape[1]) == 0 and complete > 0:
            copied += (
                int(lc.b_slots)
                * (int(lc.cap) // ratio)
                * int(lc.index_head_dim)
                * int(lc.dtype.size)
            )
        if lc.has_bf16_window and lc.k_hot_bf16 is not None and lc.v_hot_bf16 is not None:
            _, h_starts, h_ends, _ = lc._slot_bf16_window_bounds((slot_id,), end=end)
            n_ht = max(0, h_ends[0] - h_starts[0])
            if n_ht > 0:
                copied += 2 * n_ht * int(lc.n_kv_heads) * int(lc.head_dim) * int(lc.dtype.size)
    return copied


def _select_disk_snapshot_boundaries(
    *,
    reused_len: int,
    full_limit: int,
    snapshot_stride: int,
    stage_b_start: int,
    chunk_size: int,
    min_disk_tokens: int,
    ram_budget: int,
    disk_budget: int,
    estimate_fn: Callable[[int], tuple[int, int, int, int]],
    include_near_tail: bool = False,
    return_ram_tail: bool = False,
    ram_tail_state_savings: int = 0,
) -> tuple[list[int], bool] | tuple[list[int], int | None, bool]:
    """Select bounded, chunk-aligned disk checkpoint positions (`fs-8vbi`) and optional RAM-only near-tail (`fs-n20i`).

    Periodic SSD/durable ladder positions are strictly invariant to `include_near_tail`:
    near-tail checkpoints NEVER displace periodic checkpoints, shrink `spill_keep` slots,
    or spill monolithic snapshots to SSD. When `return_ram_tail=True`, returns
    `(durable_positions, ram_tail_pos, oversize_skipped)`, where `ram_tail_pos` is set ONLY
    when `include_near_tail=True`, `full_limit` fits in RAM (`not full_spills`), and the
    combined RAM footprint of the near-tail snapshot + `full_limit` + RAM-resident periodic
    intermediates fits within `ram_budget`. Default `return_ram_tail=False` preserves the
    2-tuple `(durable_positions, oversize_skipped)` signature for backward compatibility.
    """
    if full_limit <= reused_len or full_limit < _PREFIX_CHUNK:
        return ([], None, False) if return_ram_tail else ([], False)

    q_full, s_full, qd_full, sd_full = estimate_fn(full_limit)
    full_ram = q_full + s_full
    full_spills = full_ram > ram_budget
    full_put_min = (
        _DISK_PAGE_ALIGN
        + _align_up_disk(full_limit * 4 + qd_full)
        + _align_up_disk(sd_full)
    )
    if full_spills and full_put_min > disk_budget:
        return ([], None, True) if return_ram_tail else ([], True)

    align_step = (
        math.lcm(int(chunk_size), _PREFIX_CHUNK)
        if int(chunk_size) > 0
        else _PREFIX_CHUNK
    )
    min_pos = max(int(reused_len), _PREFIX_CHUNK)

    def _select_ram_tail_pos(durable_positions: list[int], durable_inter_ram: int) -> int | None:
        if not include_near_tail:
            return None
        ef4_sav = max(0, int(ram_tail_state_savings))
        eff_full_ram = q_full + max(0, s_full - ef4_sav)
        if eff_full_ram > ram_budget:
            return None
        tail_step = 1024 if (align_step <= 1024 and (1024 % align_step) == 0) else align_step
        cand_tail = near_tail_checkpoint_pos(
            full_limit,
            tail_step,
            _PREFIX_CHUNK,
            start_pos=stage_b_start,
        )
        if not (min_pos < cand_tail < full_limit) or cand_tail in durable_positions:
            return None
        qt, st_b, _qdt, _sdt = estimate_fn(cand_tail)
        eff_ts = max(0, st_b - ef4_sav)
        # Admit RAM-only evict-first tail ONLY when tail + deepest leaf + RAM periodic intermediates
        # coexist inside `ram_budget` (prevents both immediate eviction churn and monolithic SSD write-amp).
        if (qt + eff_ts) + eff_full_ram + durable_inter_ram <= ram_budget:
            return cand_tail
        return None

    if snapshot_stride <= 0:
        if return_ram_tail:
            return [full_limit], _select_ram_tail_pos([full_limit], 0), False
        return [full_limit], False

    def _align_inter(pos: int) -> int | None:
        if pos <= min_pos or pos >= full_limit:
            return None
        if pos < stage_b_start:
            return None
        aligned = stage_b_start + ((pos - stage_b_start) // align_step) * align_step
        if (aligned % _PREFIX_CHUNK) != 0:
            aligned = (aligned // _PREFIX_CHUNK) * _PREFIX_CHUNK
        if aligned <= min_pos or aligned >= full_limit:
            return None
        return aligned

    def _put_min(pos: int, qd: int, sd: int) -> int:
        return _DISK_PAGE_ALIGN + _align_up_disk(pos * 4 + qd) + _align_up_disk(sd)

    def _snap_min(sd: int) -> int:
        return _DISK_PAGE_ALIGN + _align_up_disk(sd)

    # Cap total cumulative bytes across all scheduled checkpoints to <= 2.75x deepest snapshot
    # (prevents both direct `put()` O(L^2) write-amp and `PrefixTree.insert()` overflow spills
    # of stacked monolithic `QSASnapshot` leaves when `sum(qsa_ram) > ram_budget`).
    max_cum_spill = (max(1, full_ram) * 11) // 4

    def _cap_intermediates(
        cands: list[tuple[int, int]],
        max_count: int,
        *,
        base_bytes: int,
        budget_bytes: int | None = None,
    ) -> list[int]:
        if not cands or max_count <= 0:
            return []
        cum = int(base_bytes)
        cap_b = max_cum_spill if budget_bytes is None else int(budget_bytes)
        kept: list[int] = []
        # Prefer the deepest intermediates while keeping total write-amp strictly bounded.
        for pos, tot_ram in reversed(cands):
            if len(kept) >= max_count:
                break
            if cum + tot_ram <= cap_b:
                kept.append(pos)
                cum += tot_ram
        kept.sort()
        return kept

    def _geometric_downsample(cands: list[int], *, base_step: int, max_count: int) -> list[int]:
        if len(cands) <= max_count or max_count <= 0:
            return cands[:max_count] if max_count > 0 else []
        max_sp = (full_limit * 3) // 4
        picked: list[int] = []
        target = max(_PREFIX_CHUNK, int(base_step))
        while target <= max_sp:
            best = max((x for x in cands if x <= target), default=None)
            if best is not None and (not picked or best > picked[-1]):
                picked.append(best)
            target *= 2
        if not picked:
            best = max((x for x in cands if x <= max_sp), default=None)
            if best is not None:
                picked.append(best)
        return picked[-max_count:]

    if full_limit > _LONG_CONTEXT_DISK_STRIDE_THRESHOLD:
        base_stride = max(_MIN_LONG_CONTEXT_DISK_STRIDE_TOKENS, snapshot_stride * _PREFIX_CHUNK)
        max_inter = min(full_limit - base_stride, (full_limit * 3) // 4)
        raw_inter: list[int] = []
        pos = base_stride
        while pos <= max_inter:
            if pos > min_pos:
                raw_inter.append(pos)
            pos *= 2
        raw_inter = raw_inter[-(_MAX_LONG_CONTEXT_DISK_CHECKPOINTS - 1) :]
        seen_a: set[int] = set()
        aligned_inter: list[int] = []
        for p in raw_inter:
            ap = _align_inter(p)
            if ap is not None and ap not in seen_a:
                seen_a.add(ap)
                aligned_inter.append(ap)
        ram_keep: list[int] = []
        ram_keep_qsa: int = 0
        spill_cands: list[tuple[int, int]] = []
        for ap in aligned_inter:
            qp, sp_b, qdp, sdp = estimate_fn(ap)
            if qp > ram_budget:
                if ap >= min_disk_tokens and _put_min(ap, qdp, sdp) <= disk_budget:
                    spill_cands.append((ap, qp + sp_b))
            elif _snap_min(sdp) <= disk_budget:
                ram_keep.append(ap)
                ram_keep_qsa += qp
        max_inter_slots = _MAX_LONG_CONTEXT_DISK_CHECKPOINTS - 1
        spill_keep = _cap_intermediates(
            spill_cands,
            min(
                _MAX_LONG_CONTEXT_DISK_CHECKPOINTS - (1 if full_spills else 0),
                max(0, max_inter_slots - len(ram_keep)),
            ),
            base_bytes=full_ram if full_spills else 0,
        )
        durable_positions = sorted(set(ram_keep) | set(spill_keep)) + [full_limit]
        if return_ram_tail:
            return durable_positions, _select_ram_tail_pos(durable_positions, ram_keep_qsa), False
        return durable_positions, False

    dense = snapshot_boundaries(
        reused_len,
        full_limit,
        chunk_tokens=_PREFIX_CHUNK,
        snapshot_stride=snapshot_stride,
        include_deepest=True,
    )
    seen_s: set[int] = set()
    ram_inter: list[tuple[int, int, int]] = []
    spill_inter: list[tuple[int, int]] = []
    for p in dense:
        if p >= full_limit:
            continue
        ap = _align_inter(p)
        if ap is None or ap in seen_s:
            continue
        seen_s.add(ap)
        qp, sp_b, qdp, sdp = estimate_fn(ap)
        if qp > ram_budget:
            if ap >= min_disk_tokens and _put_min(ap, qdp, sdp) <= disk_budget:
                spill_inter.append((ap, qp + sp_b))
        elif _snap_min(sdp) <= disk_budget:
            ram_inter.append((ap, qp, qp + sp_b))

    # Each intermediate RAM node retains a monolithic `[0..pos)` `QSASnapshot`; when their
    # combined footprint exceeds `ram_budget`, `PrefixTree.insert()` repeatedly spills entire
    # stacked segments to SSD (`O(L^2)` even for `<= 32K`). Downsample jointly whenever the
    # cumulative RAM footprint overflows or `> 4` full-prefix spills would occur.
    cum_ram_bytes = (0 if full_spills else full_ram) + sum(qb for _, qb, _ in ram_inter)
    max_total_inter = _MAX_LONG_CONTEXT_DISK_CHECKPOINTS - 1
    if cum_ram_bytes > ram_budget:
        all_map: dict[int, int] = {p: tot for p, _, tot in ram_inter}
        all_map.update(spill_inter)
        ram_qsa_map: dict[int, int] = {p: qb for p, qb, _ in ram_inter}
        all_pos = sorted(all_map)
        picked_all = _geometric_downsample(
            all_pos,
            base_step=snapshot_stride * _PREFIX_CHUNK,
            max_count=max_total_inter,
        )
        kept_all = _cap_intermediates(
            [(p, all_map[p]) for p in picked_all],
            max_total_inter,
            base_bytes=full_ram,
        )
        durable_positions = kept_all + [full_limit]
        if return_ram_tail:
            inter_ram = sum(ram_qsa_map.get(p, 0) for p in kept_all)
            return durable_positions, _select_ram_tail_pos(durable_positions, inter_ram), False
        return durable_positions, False

    max_spill_inter = _MAX_LONG_CONTEXT_DISK_CHECKPOINTS - (1 if full_spills else 0)
    spill_pos = [p for p, _ in spill_inter]
    spill_map = dict(spill_inter)
    if len(spill_pos) > max_spill_inter:
        spill_pos = _geometric_downsample(
            spill_pos,
            base_step=max(min_disk_tokens, snapshot_stride * _PREFIX_CHUNK),
            max_count=max_spill_inter,
        )
    spill_keep_s = _cap_intermediates(
        [(p, spill_map[p]) for p in spill_pos],
        max_spill_inter,
        base_bytes=full_ram if full_spills else 0,
    )
    ram_keep_set = {p for p, _, _ in ram_inter}
    durable_positions = sorted(ram_keep_set | set(spill_keep_s)) + [full_limit]
    if return_ram_tail:
        inter_ram = sum(qb for _, qb, _ in ram_inter)
        return durable_positions, _select_ram_tail_pos(durable_positions, inter_ram), False
    return durable_positions, False


def _collect_cache_arrays(cache: Qwen4Cache) -> list[mx.array]:
    arrs: list[mx.array] = []
    for layer_cache in cache.layers:
        if isinstance(layer_cache, BatchQSAKVCache):
            if layer_cache.k_buf is not None:
                arrs.extend(
                    layer_cache.k_buf
                    if isinstance(layer_cache.k_buf, tuple)
                    else (layer_cache.k_buf,)
                )
            if layer_cache.v_buf is not None:
                arrs.extend(
                    layer_cache.v_buf
                    if isinstance(layer_cache.v_buf, tuple)
                    else (layer_cache.v_buf,)
                )
            arrs.extend(
                (layer_cache.index_keys, layer_cache.pooled_keys, layer_cache._positions)
            )
            for win_arr in (
                layer_cache.k_sink_bf16,
                layer_cache.v_sink_bf16,
                layer_cache.k_hot_bf16,
                layer_cache.v_hot_bf16,
            ):
                if win_arr is not None:
                    arrs.append(win_arr)
            if layer_cache._indexer_32b is not None:
                arrs.extend(layer_cache._indexer_32b.arrays())
        else:
            conv = getattr(layer_cache, "conv_state", None)
            if conv is not None:
                arrs.append(conv)
            raw_base_fn = getattr(layer_cache, "_raw_rec_base", None)
            rec = (
                raw_base_fn()
                if callable(raw_base_fn)
                else getattr(layer_cache, "rec_state", None)
            )
            if isinstance(rec, tuple):
                arrs.extend(rec)
            elif rec is not None:
                arrs.append(rec)
            ring = getattr(layer_cache, "replay_ring", None)
            if ring is not None and ring.has_pending:
                arrs.extend(ring.arrays())
    for ple in cache.ple_states.values():
        conv = getattr(ple, "conv", None)
        if conv is not None:
            arrs.append(conv)
    return arrs


def continue_b1_state(engine: FastQwen4Engine, state: Qwen4B1State) -> GenerationItem:
    """Resume ordinary B=1 decode from an extracted `Qwen4B1State` without refeeding."""
    with engine._lock:
        if engine._closed:
            raise RuntimeError("Qwen4 engine is closed")
        model = engine.model
        output = list(state.output_ids)
        remaining = int(state.remaining_tokens)
        helper = state.grammar
        matcher = state.matcher
        rng = state.rng
        stop_ids = state.stop_ids
        telemetry = (
            [dict(row) if isinstance(row, Mapping) else list(row) for row in state.telemetry]
            if state.telemetry is not None
            else None
        )
        last_streams = state.last_streams.reshape(1, 1, -1)
        reason = "length"
        while remaining > 0:
            if matcher is not None and matcher.is_stopped():
                reason = resolve_grammar_termination(
                    matcher,
                    emitted_len=len(output),
                    max_tokens=len(output) + remaining,
                    hit_eos=False,
                )
                break
            mixed = model.hyper_connection_mixer(last_streams)[:, 0, :]
            picked, step = engine._choose(
                mixed[0],
                output,
                helper,
                matcher,
                temperature=state.temperature,
                top_p=state.top_p,
                rng=rng,
                telemetry=telemetry is not None,
                loop_abort=state.loop_abort,
            )
            if picked < 0:
                reason = "invalid_logits"
                break
            vsz_b1 = int(getattr(engine.tokenizer, "vocab_size", 0) or 0) or None
            if matcher is not None and not validate_token_non_poisoning(
                matcher, picked, vocab_size=vsz_b1
            ):
                reason = "no_valid_token"
                break
            if picked in stop_ids:
                if (
                    state.phase == "think"
                    and state.think_close_id is not None
                    and picked == state.think_close_id
                ):
                    reason = "think_close"
                else:
                    reason = resolve_grammar_termination(
                        matcher,
                        emitted_len=len(output),
                        max_tokens=len(output) + max(0, remaining),
                        hit_eos=True,
                    )
                break
            if matcher is not None and not consume_tokens_non_poisoning(
                matcher, [picked], allow_guard_fail_open=True, vocab_size=vsz_b1
            ):
                reason = "no_valid_token"
                break
            output.append(picked)
            remaining -= 1
            if telemetry is not None and step is not None:
                telemetry.append(step)
            if state.loop_abort and _is_repeat_abort(output, matcher, engine.tokenizer):
                reason = "loop"
                break
            if matcher is not None and matcher.is_stopped():
                reason = resolve_grammar_termination(
                    matcher,
                    emitted_len=len(output),
                    max_tokens=len(output) + remaining,
                    hit_eos=False,
                )
                break
            if remaining > 0:
                tok_np = np.asarray([[picked]], dtype=np.int32)
                last_streams = model.forward_streams(
                    mx.array(tok_np, dtype=mx.int32),
                    state.cache,
                    host_token_ids=tok_np,
                    exact=True,
                )[:, -1:, :]
        if reason == "length" and remaining <= 0 and grammar_is_clean_stop(matcher):
            reason = "stop"
        text = engine.tokenizer.decode(output, skip_special_tokens=True)
        return GenerationItem(
            text,
            output,
            reason,
            telemetry,
            cache_read_input_tokens=int(getattr(state, "prefix_reused_tokens", 0)),
        )


class FastQwen4RollingEngine:
    """Continuous-batching rolling scheduler borrowing a loaded `FastQwen4Engine`."""

    def __init__(
        self,
        engine: FastQwen4Engine,
        *,
        b_slots: int | None = None,
        capacity: int | None = None,
        gdn_state_mode: Literal["fp32", "int8_blk32", "int8_ef4"] = "int8_ef4",
        prefix_budget_bytes: int | None = None,
        prefix_disk_dir: str | Path | None = None,
        prefix_disk_budget_bytes: int | None = None,
        prefix_disk_min_tokens: int = 2048,
        prefix_disk_admission_min_hits: int = 2,
        prefix_disk_pin_sessions: bool = False,
        prefix_disk_snapshot_stride: int = 2,
        prefix_disk_snapshot_codec: str = "auto",
        prefix_disk_store: Any | None = None,
        prefix_tree: PrefixTree | None = None,
        prompt_cache_tail: bool | None = None,
        ple_cache_bytes: int | None = None,
        refill_min: int | None = None,
        max_ff_drain: int = 8,
        tail_ff_max_b: int = 2,
        ff_coalesce_max_tokens: int | None = None,
        ff_coalesce_token_budget: int | None = None,
        ff_coalesce_offload_guard: bool | None = None,
        speculative: bool | str | None = None,
        resident_weight_gib: float | None = None,
        use_placement_sparse: bool | Literal["auto"] = False,
        sparse_kv_budget_bytes: int | None = None,
        sparse_pool: SparseKvPagePool | None = None,
    ) -> None:
        if engine is None or getattr(engine, "model", None) is None:
            raise ValueError("FastQwen4RollingEngine requires a live FastQwen4Engine")
        speculative = _normalize_speculative(speculative, engine=engine)
        norm_gdn = normalize_gdn_state_mode(gdn_state_mode)
        if norm_gdn not in _ALLOWED_GDN_MODES:
            raise ValueError(
                f"gdn_state_mode must be one of {sorted(_ALLOWED_GDN_MODES)}, got {gdn_state_mode!r}"
            )
        host_bytes = host_phys_memory_bytes()
        host_gib = host_phys_memory_gib()
        eff_cap = None if capacity is None else _validate_pos_int(capacity, "capacity")
        include_env_wl = host_phys_memory_gib is _ORIG_HOST_PHYS_MEMORY_GIB
        eff_host_bytes = (
            int(host_bytes)
            if (include_env_wl and host_bytes > 0)
            else int(round(float(host_gib) * float(1 << 30)))
        )
        if b_slots is None:
            eff_b_slots = _default_b_slots(host_gib)
            if eff_cap is not None and eff_b_slots > 1:
                eff_weight_gib = (
                    _estimate_resident_weight_gib(engine.model)
                    if resident_weight_gib is None
                    else resident_weight_gib
                )
                eff_wired = _resolve_engine_wired_limit_bytes(
                    engine, engine.model, include_env=include_env_wl
                )
                eff_b_slots = _clamp_b_slots_to_two_cap(
                    eff_b_slots,
                    host_gib,
                    resident_weight_gib=eff_weight_gib,
                    offloaded=_is_cold_expert_offloaded(engine.model),
                    wired_limit_bytes=eff_wired,
                    model=engine.model,
                    capacity=eff_cap,
                    kv_mode=str(getattr(engine, "kv_mode", "auto")),
                    gdn_state_mode=norm_gdn,
                    indexer_mode=str(getattr(engine, "indexer_mode", "auto")),
                    host_bytes=eff_host_bytes,
                )
        else:
            eff_b_slots = _validate_pos_int(b_slots, "b_slots")
            eff_weight_gib = (
                _estimate_resident_weight_gib(engine.model)
                if resident_weight_gib is None
                else resident_weight_gib
            )
            eff_wired = _resolve_engine_wired_limit_bytes(
                engine, engine.model, include_env=include_env_wl
            )
            slot_budget_kw = dict(
                resident_weight_gib=eff_weight_gib,
                offloaded=_is_cold_expert_offloaded(engine.model),
                wired_limit_bytes=eff_wired,
                model=engine.model,
                capacity=eff_cap,
                kv_mode=str(getattr(engine, "kv_mode", "auto")),
                gdn_state_mode=norm_gdn,
                indexer_mode=str(getattr(engine, "indexer_mode", "auto")),
                host_bytes=eff_host_bytes,
            )
            max_allowed = _resolve_max_b_slots(host_gib, **slot_budget_kw)
            if eff_b_slots > max_allowed:
                raise ValueError(
                    f"b_slots={eff_b_slots} exceeds host cap {max_allowed} for {host_gib:.1f} GiB RAM"
                )
            if eff_cap is not None and eff_b_slots > 1:
                fit_for_req = _clamp_b_slots_to_two_cap(
                    eff_b_slots, host_gib, **slot_budget_kw
                )
                if eff_b_slots > fit_for_req:
                    raise ValueError(
                        f"b_slots={eff_b_slots} exceeds host cap {fit_for_req} for {host_gib:.1f} GiB RAM"
                    )
        eff_prefix_budget = (
            recommended_prefix_budget_bytes(host_bytes)
            if prefix_budget_bytes is None
            else _validate_nonneg_int(prefix_budget_bytes, "prefix_budget_bytes")
        )
        raw_model_budget = getattr(engine.model, "_ple_cache_bytes", None)
        model_ple_budget: int | None = (
            int(raw_model_budget)
            if isinstance(raw_model_budget, (int, np.integer))
            and not isinstance(raw_model_budget, (bool, np.bool_))
            and int(raw_model_budget) >= 0
            else None
        )
        if ple_cache_bytes is None:
            eff_ple_budget = (
                model_ple_budget
                if model_ple_budget is not None
                else recommended_ple_cache_bytes(host_bytes)
            )
        else:
            eff_ple_budget = _validate_nonneg_int(ple_cache_bytes, "ple_cache_bytes")
        eff_refill_min = (
            max(1, eff_b_slots // 4)
            if refill_min is None
            else _validate_pos_int(refill_min, "refill_min")
        )
        eff_max_ff_drain = _validate_pos_int(max_ff_drain, "max_ff_drain")
        eff_tail_ff_max_b = _validate_nonneg_int(tail_ff_max_b, "tail_ff_max_b")
        # Validate coalescing args & env eagerly while storing raw args so env toggles work across cached passes.
        _resolve_rolling_ff_coalesce_max(ff_coalesce_max_tokens)
        _resolve_rolling_ff_coalesce_budget(
            ff_coalesce_token_budget, eff_b_slots=eff_b_slots
        )
        _resolve_rolling_ff_offload_guard(ff_coalesce_offload_guard)

        self.engine = engine
        self._host_ram_bytes: int = int(host_bytes)
        self._router_profile = b"fp32" if getattr(engine.model, "_fp32_router", False) else b"bf16"
        self.b_slots = eff_b_slots
        self.capacity = eff_cap
        self.gdn_state_mode: Literal["fp32", "int8_blk32", "int8_ef4"] = norm_gdn  # type: ignore[assignment]
        self.prefix_budget_bytes = eff_prefix_budget
        self.ple_cache_bytes = eff_ple_budget
        self.refill_min = eff_refill_min
        self.max_ff_drain = eff_max_ff_drain
        self.tail_ff_max_b = eff_tail_ff_max_b
        self._ff_coalesce_max_tokens_arg: int | None = ff_coalesce_max_tokens
        self._ff_coalesce_token_budget_arg: int | None = ff_coalesce_token_budget
        self._ff_coalesce_offload_guard_arg: bool | None = ff_coalesce_offload_guard
        self.speculative = speculative
        eff_sparse = validate_use_placement_sparse(use_placement_sparse)
        if sparse_pool is not None and not isinstance(sparse_pool, SparseKvPagePool):
            raise TypeError(
                f"sparse_pool must be a SparseKvPagePool or None; got {type(sparse_pool).__name__}"
            )
        if eff_sparse is True and sparse_pool is None:
            caps = probe_sparse_kv_capabilities()
            if not caps.available:
                raise RuntimeError(
                    "use_placement_sparse=True requested for Qwen4 BatchQSAKVCache, "
                    f"but Metal 4 Placement Sparse is unavailable: {caps.reason}"
                )
        self.use_placement_sparse: bool | Literal["auto"] = eff_sparse
        self.sparse_kv_budget_bytes: int | None = (
            _validate_pos_int(sparse_kv_budget_bytes, "sparse_kv_budget_bytes")
            if sparse_kv_budget_bytes is not None
            else None
        )
        self._sparse_pool: SparseKvPagePool | None = sparse_pool
        self._resident_weight_gib: Any = resident_weight_gib

        self.prefix_disk_snapshot_stride: int = _validate_nonneg_int(
            prefix_disk_snapshot_stride, "prefix_disk_snapshot_stride"
        )
        from fast_shared.prefix_disk import resolve_snapshot_codec

        snap_codec_norm = str(prefix_disk_snapshot_codec).strip().lower()
        resolve_snapshot_codec(snap_codec_norm)
        self.prefix_disk_snapshot_codec: str = snap_codec_norm
        self.prompt_cache_tail: bool = (
            bool(getattr(engine, "prompt_cache_tail", True))
            if prompt_cache_tail is None
            else bool(prompt_cache_tail)
        )
        self.prefix_disk_store: Any | None = None
        if eff_prefix_budget > 0:
            if prefix_disk_store is not None:
                self.prefix_disk_store = prefix_disk_store
            elif prefix_disk_dir is not None:
                from fast_shared.prefix_disk import (
                    DEFAULT_DISK_BYTE_BUDGET,
                    PrefixDiskStore,
                )

                eff_disk_budget = (
                    DEFAULT_DISK_BYTE_BUDGET
                    if prefix_disk_budget_bytes is None
                    else _validate_nonneg_int(
                        prefix_disk_budget_bytes, "prefix_disk_budget_bytes"
                    )
                )
                self.prefix_disk_store = PrefixDiskStore(
                    prefix_disk_dir,
                    disk_byte_budget=eff_disk_budget,
                    min_disk_tokens=int(prefix_disk_min_tokens),
                    admission_min_hits=int(prefix_disk_admission_min_hits),
                    pin_session=bool(prefix_disk_pin_sessions),
                    snapshot_codec=self.prefix_disk_snapshot_codec,
                )
            elif getattr(engine, "prefix_disk_store", None) is not None:
                self.prefix_disk_store = engine.prefix_disk_store
        if eff_prefix_budget > 0 and prefix_tree is not None:
            self.prefix_tree = prefix_tree
            if self.prefix_disk_store is None:
                self.prefix_disk_store = getattr(prefix_tree, "disk_store", None)
        else:
            self.prefix_tree = (
                PrefixTree(
                    chunk_tokens=_PREFIX_CHUNK,
                    byte_budget=eff_prefix_budget,
                    admission_min_hits=2,
                    disk_store=self.prefix_disk_store,
                )
                if eff_prefix_budget > 0
                else None
            )
        # Bounded 2-hit sighting LRU for multi-chunk RAM prefix boundaries (depths >= 2, fs-xjs9).
        self._seen_chunk_chains: OrderedDict[str, int] = OrderedDict()
        self.ple_packed_caches: dict[int, ZipfianPackedPLECache] = {}
        self._uses_shared_ple_caches: bool = False
        if eff_ple_budget > 0 and engine.model.ple_embeddings:
            shared_getter = getattr(engine, "_get_ple_packed_caches", None)
            engine_eff_budget = (
                model_ple_budget
                if model_ple_budget is not None
                else recommended_ple_cache_bytes(host_bytes)
            )
            can_share_engine = (ple_cache_bytes is None) or (
                eff_ple_budget == engine_eff_budget
            )
            if not can_share_engine:
                existing_eng_caches = getattr(engine, "_ple_packed_caches", None)
                if isinstance(existing_eng_caches, dict) and existing_eng_caches:
                    ex_total = sum(c.budget_bytes for c in existing_eng_caches.values())
                    can_share_engine = (
                        ex_total <= eff_ple_budget
                        and (eff_ple_budget - ex_total) < len(existing_eng_caches)
                    )
            if can_share_engine and callable(shared_getter):
                shared = shared_getter()
                if isinstance(shared, dict) and shared:
                    shared_total = sum(c.budget_bytes for c in shared.values())
                    if shared_total <= eff_ple_budget and (
                        (eff_ple_budget - shared_total) < len(shared)
                        or (ple_cache_bytes is None and model_ple_budget is not None)
                    ):
                        self.ple_packed_caches = dict(shared)
                        self._uses_shared_ple_caches = True
            if not self.ple_packed_caches:
                eligible = [
                    (layer_idx, tbl)
                    for layer_idx, tbl in engine.model.ple_embeddings.items()
                    if getattr(tbl, "use_mmap", True)
                    and not _is_device_ple(tbl)
                    and getattr(tbl, "_all_q4", False)
                    and int(getattr(tbl, "row_count", 0)) < 0xFFFFFFFF
                ]
                if eligible:
                    per_table = eff_ple_budget // len(eligible)
                    for layer_idx, tbl in eligible:
                        if per_table > 0:
                            built = ZipfianPackedPLECache.for_table(
                                tbl, budget_bytes=per_table
                            )
                            if built is not None:
                                self.ple_packed_caches[layer_idx] = built

        self._fwd_streams_sparse_kw_cache: tuple[Any, bool] | None = None

        self._active_pass: _ActivePass | None = None
        self._batch_pre_chunk_keys: frozenset[str] | None = None
        # Internal hooks for parity controls and B=1 tail handoff (`fs-5bns` / tests).
        self._enable_mid_ff: bool = True
        self._b1_handoff_fn: (
            Callable[[FastQwen4RollingEngine, int], GenerationItem] | None
        ) = None
        self._after_wave_hook: Callable[[FastQwen4RollingEngine], None] | None = None

    @contextmanager
    def _batch_preexisting_scope(self) -> Iterator[None]:
        if self.prefix_tree is not None and callable(getattr(self.prefix_tree, "snapshot_known_keys", None)):
            self._batch_pre_chunk_keys, _ = self.prefix_tree.snapshot_known_keys()
        else:
            self._batch_pre_chunk_keys = None
        try:
            yield
        finally:
            self._batch_pre_chunk_keys = None

    def clear_ple_packed_caches(self, *, force: bool = False) -> None:
        """Clear and release PLE packed caches (invoked on memory shed or engine close)."""
        if not force and getattr(self, "_active_pass", None) is not None:
            return
        for pc in list(self.ple_packed_caches.values()):
            clear_pc = getattr(pc, "clear", None)
            if callable(clear_pc):
                try:
                    clear_pc()
                except Exception:
                    pass
        self.ple_packed_caches.clear()

    def _active_ple_packed_caches(self) -> dict[int, ZipfianPackedPLECache]:
        """Return active PLE packed caches, lazily re-adopting shared caches after memory shed."""
        if (
            not self.ple_packed_caches
            and self._uses_shared_ple_caches
            and self.ple_cache_bytes > 0
            and getattr(self.engine.model, "ple_embeddings", None)
        ):
            shared_getter = getattr(self.engine, "_get_ple_packed_caches", None)
            if callable(shared_getter):
                shared = shared_getter()
                if isinstance(shared, dict) and shared:
                    self.ple_packed_caches = dict(shared)
        return self.ple_packed_caches

    def ple_cache_stats(self) -> dict[int, dict[str, int]]:
        return {
            layer_idx: cache.stats()
            for layer_idx, cache in self.ple_packed_caches.items()
        }

    def sparse_kv_uma_plan(
        self,
        *,
        avg_seq_len: int = 2048,
        shared_prefix_len: int = 0,
        capacity: int | None = None,
        b_slots: int | None = None,
        runtime_overhead_bytes: int | None = None,
        kv_mode: str | None = None,
        group_size: int = 64,
    ) -> dict[str, Any]:
        """Compute placement-sparse KV footprint and 8/16/24/36/48 GB UMA bucket fit for this Qwen4 model."""
        if runtime_overhead_bytes is None:
            eff_host_bytes = _resolve_effective_host_ram_bytes(self._host_ram_bytes)
            eff_runtime_overhead = sparse_kv_runtime_overhead_bytes(
                eff_host_bytes if eff_host_bytes > 0 else None
            )
        else:
            if isinstance(runtime_overhead_bytes, (bool, np.bool_)) or not isinstance(
                runtime_overhead_bytes, (int, np.integer)
            ):
                raise ValueError(
                    f"runtime_overhead_bytes must be a non-negative int or None, got {runtime_overhead_bytes!r}"
                )
            eff_runtime_overhead = int(runtime_overhead_bytes)
            if eff_runtime_overhead < 0:
                raise ValueError(
                    f"runtime_overhead_bytes must be non-negative, got {runtime_overhead_bytes!r}"
                )
        model = self.engine.model
        full_layers = [ly for ly in getattr(model, "layers", ()) if not getattr(ly, "is_linear", True)]
        n_full = len(full_layers)
        sa0 = getattr(full_layers[0], "self_attn", None) if full_layers else None
        cfg = getattr(model, "config", None)
        n_kv = int(
            getattr(
                sa0,
                "n_kv_heads",
                getattr(sa0, "num_kv_heads", getattr(cfg, "num_key_value_heads", 2)),
            )
        )
        head_dim = int(getattr(sa0, "head_dim", getattr(cfg, "head_dim", 256)))
        eff_b = self.b_slots if b_slots is None else int(b_slots)
        eff_cap = (self.capacity or max(4096, int(avg_seq_len))) if capacity is None else int(capacity)
        if kv_mode is not None:
            from .engine import resolve_qsa_kv_mode

            eff_kv_mode = resolve_qsa_kv_mode(
                kv_mode,
                capacity=eff_cap,
                b_slots=eff_b,
                head_dim=head_dim,
            )
        elif callable(getattr(self.engine, "resolve_kv_mode", None)):
            eff_kv_mode = str(self.engine.resolve_kv_mode(eff_cap, b_slots=eff_b))
        elif getattr(self.engine, "kv_mode", None) is not None:
            from .engine import resolve_qsa_kv_mode

            eff_kv_mode = resolve_qsa_kv_mode(
                getattr(self.engine, "kv_mode"),
                capacity=eff_cap,
                b_slots=eff_b,
                head_dim=head_dim,
            )
        else:
            eff_kv_mode = "bf16"
        if eff_kv_mode not in ("bf16", "q8", "q4_quarot"):
            raise ValueError(
                f"Unsupported QSA kv_mode={eff_kv_mode!r}; expected one of 'bf16', 'q8', 'q4_quarot'"
            )
        scope_label = f"{eff_kv_mode}_kv_banks_only"

        est_gib = _resolve_resident_weight_gib_for_sparse(self._resident_weight_gib, model)
        weight_measured = est_gib is not None
        weight_bytes: int | None = int(est_gib * (1 << 30)) if est_gib is not None else None
        caps = probe_sparse_kv_capabilities()
        if n_full == 0:
            fit: dict[str, Any] = {
                "scope": scope_label,
                "kv_mode": eff_kv_mode,
                "weight_measured": weight_measured,
                "resident_weight_bytes": weight_bytes,
                "contiguous_kv_bytes": 0,
                "sparse_kv_bytes": 0,
                "sparse_aliased_kv_bytes": 0,
                "sparse_kv_reduction_pct": 0.0,
                "sparse_aliased_kv_reduction_pct": 0.0,
                "ram_reduction_pct": 0.0,
                "buckets": [],
            }
        elif eff_kv_mode == "bf16":
            fit = estimate_sparse_kv_uma_bucket_fit(
                n_full_layers=n_full,
                b_slots=eff_b,
                cap=eff_cap,
                avg_seq_len=int(avg_seq_len),
                shared_prefix_len=int(shared_prefix_len),
                n_kv=n_kv,
                head_dim=head_dim,
                model_weight_bytes=(weight_bytes if weight_bytes is not None else 0),
                runtime_overhead_bytes=int(eff_runtime_overhead),
            )
            fit["scope"] = scope_label
            fit["kv_mode"] = eff_kv_mode
            fit["weight_measured"] = weight_measured
            fit["resident_weight_bytes"] = weight_bytes
            if not weight_measured:
                fit["contiguous_total_bytes"] = None
                fit["sparse_total_bytes"] = None
                fit["sparse_aliased_total_bytes"] = None
                for row in fit["buckets"]:
                    row["contiguous_fits"] = False
                    row["sparse_fits"] = False
                    row["sparse_aliased_fits"] = False
                    row["contiguous_headroom_mib"] = None
                    row["sparse_headroom_mib"] = None
                    row["sparse_aliased_headroom_mib"] = None
            elif runtime_overhead_bytes is None and weight_bytes is not None:
                c_kv = int(fit["contiguous_kv_bytes"])
                s_kv = int(fit["sparse_kv_bytes"])
                a_kv = int(fit["sparse_aliased_kv_bytes"])
                for row in fit["buckets"]:
                    gb = int(row["bucket_gb"])
                    cap_b = int(row["policy_cap_bytes"])
                    row_base = int(weight_bytes) + sparse_kv_runtime_overhead_bytes(gb << 30)
                    c_tot = row_base + c_kv
                    s_tot = row_base + s_kv
                    a_tot = row_base + a_kv
                    row["contiguous_fits"] = c_tot <= cap_b
                    row["sparse_fits"] = s_tot <= cap_b
                    row["sparse_aliased_fits"] = a_tot <= cap_b
                    row["contiguous_headroom_mib"] = round((cap_b - c_tot) / (1 << 20), 2)
                    row["sparse_headroom_mib"] = round((cap_b - s_tot) / (1 << 20), 2)
                    row["sparse_aliased_headroom_mib"] = round((cap_b - a_tot) / (1 << 20), 2)
        else:
            kv_bits = 4 if eff_kv_mode == "q4_quarot" else 8
            plane_specs = _qsa_sparse_plane_specs(
                head_dim=head_dim,
                dtype=mx.bfloat16,
                kv_mode=eff_kv_mode,
                kv_bits=kv_bits,
                group_size=int(group_size),
            )
            plane_geom: list[tuple[int, int]] = []
            for width, dname in plane_specs:
                tok_b, tpp, _, _ = compute_sparse_kv_geometry(
                    eff_cap,
                    n_kv,
                    width,
                    dtype_bytes=SPARSE_KV_DTYPE_BYTES[dname],
                    page_size_bytes=SPARSE_PAGE_SIZE_BYTES,
                )
                plane_geom.append((tok_b, tpp))
            lcm_tpp = math.lcm(*(tpp for _, tpp in plane_geom))
            cap_aligned = ((int(eff_cap) + lcm_tpp - 1) // lcm_tpp) * lcm_tpp
            eff_avg = max(0, min(int(avg_seq_len), cap_aligned))
            eff_shared = max(0, min(int(shared_prefix_len), eff_avg))
            contig_kv_bytes = 0
            sparse_kv_bytes = 0
            sparse_aliased_kv_bytes = 0
            for tok_b, tpp in plane_geom:
                aligned_shared_pages = eff_shared // tpp
                avg_pages = (eff_avg + tpp - 1) // tpp if eff_avg > 0 else 0
                unique_tail_pages = max(0, avg_pages - aligned_shared_pages)
                contig_kv_bytes += 2 * n_full * eff_b * eff_cap * tok_b
                sparse_kv_bytes += 2 * n_full * eff_b * avg_pages * SPARSE_PAGE_SIZE_BYTES
                if eff_b > 0 and aligned_shared_pages > 0:
                    sparse_aliased_kv_bytes += (
                        2
                        * n_full
                        * (aligned_shared_pages + eff_b * unique_tail_pages)
                        * SPARSE_PAGE_SIZE_BYTES
                    )
                else:
                    sparse_aliased_kv_bytes += (
                        2 * n_full * eff_b * avg_pages * SPARSE_PAGE_SIZE_BYTES
                    )
            policy_frac = float(DEFAULT_UMA_POLICY_FRACTION)
            bps = round(policy_frac * 10_000)
            contig_total: int | None = None
            sparse_total: int | None = None
            aliased_total: int | None = None
            if weight_bytes is not None:
                base_bytes = int(weight_bytes) + int(eff_runtime_overhead)
                contig_total = base_bytes + contig_kv_bytes
                sparse_total = base_bytes + sparse_kv_bytes
                aliased_total = base_bytes + sparse_aliased_kv_bytes
            bucket_rows: list[dict[str, Any]] = []
            for gb in STANDARD_UMA_BUCKETS_GB:
                cap_b = (int(gb) * 1_000_000_000 * bps) // 10_000
                if weight_bytes is not None:
                    row_overhead = (
                        sparse_kv_runtime_overhead_bytes(int(gb) << 30)
                        if runtime_overhead_bytes is None
                        else int(eff_runtime_overhead)
                    )
                    row_base = int(weight_bytes) + row_overhead
                    row_contig = row_base + contig_kv_bytes
                    row_sparse = row_base + sparse_kv_bytes
                    row_aliased = row_base + sparse_aliased_kv_bytes
                    bucket_rows.append(
                        {
                            "bucket_gb": int(gb),
                            "policy_cap_bytes": cap_b,
                            "policy_cap_gib": round(cap_b / float(1 << 30), 3),
                            "contiguous_fits": row_contig <= cap_b,
                            "sparse_fits": row_sparse <= cap_b,
                            "sparse_aliased_fits": row_aliased <= cap_b,
                            "contiguous_headroom_mib": round((cap_b - row_contig) / (1 << 20), 2),
                            "sparse_headroom_mib": round((cap_b - row_sparse) / (1 << 20), 2),
                            "sparse_aliased_headroom_mib": round((cap_b - row_aliased) / (1 << 20), 2),
                        }
                    )
                else:
                    bucket_rows.append(
                        {
                            "bucket_gb": int(gb),
                            "policy_cap_bytes": cap_b,
                            "policy_cap_gib": round(cap_b / float(1 << 30), 3),
                            "contiguous_fits": False,
                            "sparse_fits": False,
                            "sparse_aliased_fits": False,
                            "contiguous_headroom_mib": None,
                            "sparse_headroom_mib": None,
                            "sparse_aliased_headroom_mib": None,
                        }
                    )
            red_sparse = (
                (1.0 - sparse_kv_bytes / contig_kv_bytes) * 100.0 if contig_kv_bytes > 0 else 0.0
            )
            red_aliased = (
                (1.0 - sparse_aliased_kv_bytes / contig_kv_bytes) * 100.0
                if contig_kv_bytes > 0
                else 0.0
            )
            fit = {
                "scope": scope_label,
                "kv_mode": eff_kv_mode,
                "weight_measured": weight_measured,
                "resident_weight_bytes": weight_bytes,
                "page_size_bytes": SPARSE_PAGE_SIZE_BYTES,
                "toks_per_page": min(tpp for _, tpp in plane_geom),
                "cap_requested": int(eff_cap),
                "cap_aligned": cap_aligned,
                "contiguous_kv_bytes": contig_kv_bytes,
                "sparse_kv_bytes": sparse_kv_bytes,
                "sparse_aliased_kv_bytes": sparse_aliased_kv_bytes,
                "sparse_kv_reduction_pct": round(red_sparse, 2),
                "sparse_aliased_kv_reduction_pct": round(red_aliased, 2),
                "contiguous_total_bytes": contig_total,
                "sparse_total_bytes": sparse_total,
                "sparse_aliased_total_bytes": aliased_total,
                "uma_policy_fraction": policy_frac,
                "buckets": bucket_rows,
            }
        has_explicit_sparse_bound = (
            self._sparse_pool is not None or self.sparse_kv_budget_bytes is not None
        )
        hw_or_pool_ready = bool(
            (self._sparse_pool is not None and self.use_placement_sparse is not False)
            or (self.use_placement_sparse is True and caps.available)
            or (self.use_placement_sparse == "auto" and caps.available)
        )
        is_active = bool(
            n_full > 0
            and hw_or_pool_ready
            and (weight_measured or has_explicit_sparse_bound)
        )
        if is_active:
            plan_reason = "ok"
        elif n_full == 0:
            plan_reason = "no_qsa_layers"
        elif self.use_placement_sparse is False:
            plan_reason = "disabled"
        elif hw_or_pool_ready and not weight_measured and not has_explicit_sparse_bound:
            plan_reason = "unmeasurable_resident_weights"
        else:
            plan_reason = caps.reason
        return {
            "active": is_active,
            "scope": "qsa_kv_banks",
            "kv_mode": eff_kv_mode,
            "resident_weight_gib": est_gib,
            "reason": plan_reason,
            "hardware_available": caps.available,
            "hardware_reason": caps.reason,
            "n_full_layers": n_full,
            "n_kv_heads": n_kv,
            "head_dim": head_dim,
            "b_slots": eff_b,
            "capacity": eff_cap,
            "uma_fit": fit,
        }

    def _resolve_sparse_active(self) -> tuple[bool, SparseKvCapabilities | None]:
        if self.use_placement_sparse is False:
            return False, None
        if self._sparse_pool is not None:
            return True, None
        caps = probe_sparse_kv_capabilities()
        if self.use_placement_sparse is True:
            if not caps.available:
                raise RuntimeError(
                    "use_placement_sparse=True requested for Qwen4 BatchQSAKVCache, "
                    f"but Metal 4 Placement Sparse is unavailable: {caps.reason}"
                )
            return True, caps
        return bool(caps.available), caps

    @staticmethod
    def _accepted_kwargs(fn: Any) -> tuple[frozenset[str], bool]:
        try:
            params = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):
            return frozenset(), True
        names = frozenset(
            p.name
            for p in params
            if p.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        return names, has_var_kw

    def _forward_streams_accepts_sparse_already_mapped(self, model: Any) -> bool:
        fwd_fn = getattr(model, "forward_streams", None)
        if fwd_fn is None:
            return False
        key = getattr(fwd_fn, "__func__", fwd_fn)
        cached = getattr(self, "_fwd_streams_sparse_kw_cache", None)
        if cached is not None and cached[0] is key:
            return cached[1]
        accepted, has_var_kw = self._accepted_kwargs(fwd_fn)
        ok = bool(has_var_kw or ("sparse_already_mapped" in accepted))
        self._fwd_streams_sparse_kw_cache = (key, ok)
        return ok

    @staticmethod
    def _ensure_sparse_wave(
        cache: Qwen4Cache,
        slot_ids: Sequence[int],
        widths: int | Sequence[int],
    ) -> bool:
        sparse_caches = iter_qwen4_sparse_caches(cache)
        if not sparse_caches or not slot_ids:
            return False
        q0 = sparse_caches[0]
        starts = [q0.offsets[s] for s in slot_ids]
        ensure_qwen4_sparse_pages(cache, slot_ids, starts, widths)
        return True

    @staticmethod
    def _record_pass_sparse_kv_stats(
        stats: dict[str, Any], pass_stats: dict[str, Any]
    ) -> None:
        prev = stats.get("sparse_kv")
        if not isinstance(prev, dict) or not prev.get("active"):
            merged = dict(pass_stats)
            merged["passes"] = 1
            stats["sparse_kv"] = merged
            return
        merged = dict(pass_stats)
        merged["passes"] = int(prev.get("passes", 1)) + 1
        prev_peak = int(prev.get("peak_physical_mapped_bytes", 0))
        cur_peak = int(pass_stats.get("peak_physical_mapped_bytes", 0))
        peak_b = max(prev_peak, cur_peak)
        merged["peak_physical_mapped_bytes"] = peak_b
        virt_b = max(
            int(prev.get("virtual_reserved_bytes", 0)),
            int(pass_stats.get("virtual_reserved_bytes", 0)),
        )
        merged["virtual_reserved_bytes"] = virt_b
        if virt_b > 0:
            merged["peak_ram_reduction_pct"] = round((1.0 - peak_b / virt_b) * 100.0, 2)
        stats["sparse_kv"] = merged

    def _finalize_sparse_kv_stats(self, stats: dict[str, Any]) -> None:
        if "sparse_kv" in stats:
            return
        if self.use_placement_sparse == "auto":
            caps = probe_sparse_kv_capabilities()
            stats["sparse_kv"] = {
                "enabled": False,
                "active": False,
                "requested": "auto",
                "mode": "auto",
                "hardware_available": caps.available,
                "reason": caps.reason if not caps.available else "no_qsa_layers",
            }
        elif self.use_placement_sparse is True:
            caps = probe_sparse_kv_capabilities() if self._sparse_pool is None else None
            stats["sparse_kv"] = {
                "enabled": False,
                "active": False,
                "requested": True,
                "mode": True,
                "hardware_available": True if caps is None else caps.available,
                "reason": "no_qsa_layers",
            }

    def pin_prefix_session(
        self, token_ids: Sequence[int], *, pinned: bool = True
    ) -> bool:
        """Explicitly pin or unpin a prompt prefix for 1st-turn L2 disk persistence."""
        if self.prefix_tree is None:
            return False
        return bool(self.prefix_tree.pin_session(token_ids, pinned=pinned))

    def release_prefix_session(
        self, session_id: str, *, evict: bool = False
    ) -> int:
        """Mark completed single-session prefix leaves reclaimable without disturbing shared prefixes."""
        if self.prefix_tree is None:
            return 0
        return int(self.prefix_tree.release_session(session_id, evict=evict))

    def _reset_slot_banks(
        self, cache: Qwen4Cache, slot_id: int, *, left_padding: int = 0
    ) -> None:
        reset_qwen4_sparse_slots(cache, (slot_id,))
        for layer_cache in cache.layers:
            if isinstance(layer_cache, RollingDeltaSlotCache):
                layer_cache.reset_slots((slot_id,))
            elif isinstance(layer_cache, BatchQSAKVCache):
                layer_cache.reset_slots(
                    (slot_id,), left_padding=left_padding, _skip_sparse=True
                )
        for ple_state in cache.ple_states.values():
            ple_state.reset_slots((slot_id,))

    def _estimate_min_qsa_bytes_per_chunk(
        self,
        *,
        kv_mode: str | None = None,
        idx_mode: str | None = None,
        bf16_loomkv_floor: bool = False,
    ) -> int:
        """Return a conservative lower bound on QSA snapshot bytes per `_PREFIX_CHUNK` tokens."""
        model = self.engine.model
        layers = getattr(model, "layers", ())
        cfg = getattr(model, "config", None)
        eff_kv = str(getattr(self.engine, "kv_mode", "auto") if kv_mode is None else kv_mode)
        eff_idx = str(getattr(self.engine, "indexer_mode", "bf16") if idx_mode is None else idx_mode)
        default_n_kv = int(getattr(cfg, "num_key_value_heads", 2) or 2)
        default_hd = int(getattr(cfg, "head_dim", 256) or 256)
        default_id = int(
            getattr(cfg, "indexer_head_dim", getattr(cfg, "index_head_dim", 128)) or 128
        )
        default_cr = int(
            getattr(cfg, "indexer_compress_ratio", getattr(cfg, "compress_ratio", 4)) or 4
        )
        bpt = 0
        for layer in layers:
            if getattr(layer, "is_linear", True):
                continue
            sa = getattr(layer, "self_attn", None)
            n_kv = max(
                1,
                int(
                    getattr(sa, "n_kv_heads", getattr(sa, "num_kv_heads", default_n_kv))
                    or default_n_kv
                ),
            )
            hd = max(1, int(getattr(sa, "head_dim", default_hd) or default_hd))
            idx_d = max(1, int(getattr(sa, "index_head_dim", default_id) or default_id))
            cr = max(1, int(getattr(sa, "compress_ratio", default_cr) or default_cr))
            if eff_kv == "bf16":
                kv_bpt = (2 * n_kv * hd) if bf16_loomkv_floor else (2 * n_kv * hd * 2)
            elif eff_kv == "q8":
                pack_b = ((hd * 8) // 32) * 4 if (hd * 8) >= 32 else hd
                sb_b = max(1, hd // 128) * (2 if bf16_loomkv_floor else 4)
                kv_bpt = 2 * n_kv * (pack_b + sb_b)
            else:
                # `q4_quarot` or `auto` (use smallest quantized footprint so `auto` never under-caps).
                pack_b = ((hd * 4) // 32) * 4 if (hd * 4) >= 32 else max(1, hd // 2)
                sb_b = max(1, hd // 64) * (2 if bf16_loomkv_floor else 4)
                kv_bpt = 2 * n_kv * (pack_b + sb_b)
            pos_bpt = 4  # 1D int32 lower bound (covers both 2D text-only and 3D M-RoPE positions).
            if eff_idx != "bf16":
                idx_bpt = 32 // cr
            else:
                idx_bpt = (idx_d // cr) if bf16_loomkv_floor else ((idx_d * 2) // cr)
            bpt += kv_bpt + pos_bpt + idx_bpt
        return max(1, bpt * _PREFIX_CHUNK)

    def _max_ram_prefix_chunks(
        self,
        *,
        kv_mode: str | None = None,
        idx_mode: str | None = None,
        include_disk: bool = False,
    ) -> int:
        """Derive max prefix-tracking depth in 256-tok chunks from configured RAM/disk budget (`fs-8vbi`)."""
        ptree = self.prefix_tree
        if ptree is None:
            return _MAX_RAM_PREFIX_CHUNKS
        ram_budget = max(0, int(ptree.byte_budget))
        ram_chunk_bytes = self._estimate_min_qsa_bytes_per_chunk(
            kv_mode=kv_mode, idx_mode=idx_mode, bf16_loomkv_floor=False
        )
        budget_chunks = (ram_budget // ram_chunk_bytes) if ram_budget > 0 else 0
        if include_disk and self.prefix_disk_store is not None:
            ds = self.prefix_disk_store
            disk_budget = max(0, int(ds.disk_byte_budget))
            if disk_budget > 0:
                ds_bf16_codec = str(getattr(ds, "bf16_codec", "none") or "none").strip().lower()
                bf16_can_compress = False
                if ds_bf16_codec == "loomkv":
                    bf16_can_compress = True
                elif ds_bf16_codec != "none":
                    from fast_shared.prefix_disk import _loomkv_codec_available

                    bf16_can_compress = bool(_loomkv_codec_available())
                disk_chunk_bytes = (
                    self._estimate_min_qsa_bytes_per_chunk(
                        kv_mode=kv_mode, idx_mode=idx_mode, bf16_loomkv_floor=True
                    )
                    if bf16_can_compress
                    else ram_chunk_bytes
                )
                budget_chunks = max(budget_chunks, disk_budget // disk_chunk_bytes)
        return max(_MAX_RAM_PREFIX_CHUNKS, min(_HARD_MAX_RAM_PREFIX_CHUNKS, budget_chunks))

    def _seen_chain_window_size(self, max_ram_chunks: int) -> int:
        """Bound 2-hit sighting LRU so a 512K-1M Turn-1 prompt cannot evict its own chunks before Turn 2."""
        return max(_SEEN_CHAIN_WINDOW, min(_MAX_SEEN_CHAIN_WINDOW, 4 * int(max_ram_chunks)))

    def _estimate_prefix_snapshot_bytes(
        self,
        cache: Qwen4Cache,
        slot_id: int,
        *,
        prefix_len: int,
        last_streams_row: mx.array | None = None,
        disk_store: Any | None = None,
        assume_at_target: bool = False,
    ) -> tuple[int, int, int, int]:
        """Compute conservative zero-copy lower bounds `(qsa_ram, snap_ram, qsa_disk, snap_disk)` (`fs-8vbi`)."""
        ds = disk_store
        ds_bf16_codec = (
            str(getattr(ds, "bf16_codec", "none") or "none").strip().lower()
            if ds is not None
            else "none"
        )
        ds_loomkv_min = (
            int(getattr(ds, "loomkv_min_bytes", 1 << 60) or 0)
            if ds is not None
            else (1 << 60)
        )
        ds_snap_codec = (
            str(getattr(ds, "effective_snapshot_codec", "none") or "none").strip().lower()
            if ds is not None
            else "none"
        )
        bf16_can_compress = False
        if ds is not None and ds_bf16_codec != "none":
            if ds_bf16_codec == "loomkv":
                bf16_can_compress = True
            else:
                from fast_shared.prefix_disk import _loomkv_codec_available

                bf16_can_compress = bool(_loomkv_codec_available())

        def _disk_min(
            nbytes: int,
            dtype: Any,
            *,
            in_snapshot: bool = False,
            fp32_matrix: bool = False,
        ) -> int:
            nb = int(nbytes)
            if nb <= 0:
                return 0
            if (
                in_snapshot
                and fp32_matrix
                and ds_snap_codec in ("statetier_vint8", "rht128_vint8_g32_fp16")
            ):
                return nb // 4
            if bf16_can_compress and dtype == mx.bfloat16 and nb >= ds_loomkv_min:
                return nb // 2
            return nb

        def _bank_for_len(bank: Any, n_tok: int) -> tuple[int, int]:
            if n_tok <= 0:
                return 0, 0
            parts = bank if isinstance(bank, tuple) else (bank,)
            r_tot = 0
            d_tot = 0
            for part in parts:
                nb = n_tok * _shape_tail_elems(part.shape, 2) * int(part.dtype.size)
                r_tot += nb
                d_tot += _disk_min(nb, part.dtype)
            return r_tot, d_tot

        qsa_ram = 0
        qsa_disk = 0
        snap_ram = len(self._router_profile)
        snap_disk = len(self._router_profile)
        model = self.engine.model

        for layer, layer_cache in zip(model.layers, cache.layers):
            if getattr(layer, "is_linear", False) or isinstance(
                layer_cache, RollingDeltaSlotCache
            ):
                if not isinstance(layer_cache, RollingDeltaSlotCache):
                    continue
                conv = layer_cache.conv_state
                if conv is not None:
                    c_nb = _shape_tail_elems(conv.shape, 1) * int(conv.dtype.size)
                    snap_ram += c_nb
                    snap_disk += _disk_min(c_nb, conv.dtype, in_snapshot=True)
                if layer_cache.state_mode in ("int8_blk32", "int8_ef4"):
                    for pool in layer_cache._blk32_pools():
                        p_nb = _shape_tail_elems(pool.shape, 1) * int(pool.dtype.size)
                        snap_ram += p_nb
                        snap_disk += _disk_min(p_nb, pool.dtype, in_snapshot=True)
                elif layer_cache.rec_state is not None:
                    rec = layer_cache.rec_state
                    r_nb = _shape_tail_elems(rec.shape, 1) * int(rec.dtype.size)
                    is_f32_mat = (
                        rec.dtype == mx.float32
                        and len(rec.shape) in (3, 4)
                        and int(rec.shape[-2]) >= 16
                        and int(rec.shape[-1]) >= 16
                    )
                    raw_rc = getattr(layer_cache, "resting_snapshot_codec", "auto")
                    try:
                        resolved_rc = resolve_resting_gdn_codec(
                            "auto" if raw_rc is None else raw_rc
                        )
                    except ValueError:
                        resolved_rc = "none"
                    may_rht_ram = (
                        is_f32_mat
                        and resolved_rc != "none"
                        and int(rec.shape[-1]) >= 128
                        and (int(rec.shape[-1]) % 128) == 0
                    )
                    if may_rht_ram:
                        min_rec = r_nb // 4
                        snap_ram += min_rec
                        snap_disk += min_rec
                    else:
                        snap_ram += r_nb
                        snap_disk += _disk_min(
                            r_nb, rec.dtype, in_snapshot=True, fp32_matrix=is_f32_mat
                        )
                continue

            if not isinstance(layer_cache, BatchQSAKVCache):
                continue
            sp = getattr(layer_cache, "_shared_prefix", None)
            l_sys = int(layer_cache.shared_prefix_len)
            has_sp = sp is not None and l_sys > 0
            local_n = max(0, int(prefix_len) - l_sys)
            pad = int(layer_cache.left_padding[slot_id])
            end = pad + local_n
            ratio = max(1, int(layer_cache.compress_ratio))
            local_complete = local_n // ratio
            dt = layer_cache.dtype
            dt_sz = int(dt.size)
            idx_d = int(layer_cache.index_head_dim)

            if has_sp and sp is not None and local_n == 0:
                sp_arrs: list[Any] = []
                sp_arrs.extend(sp.k if isinstance(sp.k, tuple) else (sp.k,))
                sp_arrs.extend(sp.v if isinstance(sp.v, tuple) else (sp.v,))
                sp_arrs.extend(
                    (
                        sp.index_keys,
                        sp.positions,
                        sp.pooled_keys,
                        sp.k_sink_bf16,
                        sp.v_sink_bf16,
                        sp.k_hot_bf16,
                        sp.v_hot_bf16,
                    )
                )
                for arr in sp_arrs:
                    if arr is not None:
                        nb = int(arr.nbytes)
                        qsa_ram += nb
                        qsa_disk += _disk_min(nb, getattr(arr, "dtype", None))
                continue

            tot_kv_n = (l_sys + local_n) if has_sp else local_n
            kr, kd = _bank_for_len(layer_cache.k_buf, tot_kv_n)
            vr, vd = _bank_for_len(layer_cache.v_buf, tot_kv_n)
            qsa_ram += kr + vr
            qsa_disk += kd + vd

            pos_arr = layer_cache._positions
            pos_nb = tot_kv_n * _shape_tail_elems(pos_arr.shape, 2) * int(pos_arr.dtype.size)
            qsa_ram += pos_nb
            qsa_disk += _disk_min(pos_nb, pos_arr.dtype)

            if layer_cache._use_index_ring and layer_cache.index_tail_ring is not None:
                ring = int(layer_cache.index_tail_ring)
                if assume_at_target:
                    idx_keep = 0
                else:
                    avail_start = max(pad, int(layer_cache._tail_floor[slot_id]))
                    loc_keep = (
                        min(local_n, ring, end - avail_start) if end >= avail_start else 0
                    )
                    idx_keep = (
                        min(ring, int(sp.index_keys.shape[1]) + loc_keep)
                        if (has_sp and sp is not None)
                        else loc_keep
                    )
            else:
                idx_keep = (
                    (int(sp.index_keys.shape[1]) + local_n)
                    if (has_sp and sp is not None)
                    else local_n
                )
            idx_nb = idx_keep * idx_d * dt_sz
            qsa_ram += idx_nb
            qsa_disk += _disk_min(idx_nb, dt)

            pool_materialized = int(layer_cache.pooled_keys.shape[1]) > 0 or (
                assume_at_target
                and bool(getattr(layer_cache, "_transient_bf16_prefill", False))
            )
            idx32 = getattr(layer_cache, "_indexer_32b", None)
            pos_ok = bool(layer_cache._indexer_32b_slot_pos_ok[slot_id])
            mode_ok = layer_cache.indexer_mode == "rb2_112_32b" or pad == 0
            will_idx32 = (
                idx32 is not None
                and pos_ok
                and mode_ok
                and (not has_sp)
                and (assume_at_target or int(idx32.slot_n_blocks[slot_id]) >= local_complete)
            )
            if will_idx32 and idx32 is not None:
                if assume_at_target:
                    # When `pool_materialized` is True, `pool_nb` alone is guaranteed even if
                    # `_indexer_32b_slot_pos_ok` later flips False (e.g. `composed_jensen_32b`
                    # + 3D M-RoPE), so skip `i32_nb` to preserve a strict lower bound. When
                    # `not pool_materialized`, `i32_nb <= pool_nb` stays a strict lower bound.
                    if not pool_materialized:
                        if local_complete >= int(idx32.cal_blocks) or bool(
                            idx32.slot_calibrated[slot_id]
                        ):
                            i32_nb = local_complete * 32
                            qsa_ram += i32_nb
                            qsa_disk += i32_nb
                        else:
                            i32_nb = local_complete * idx_d * dt_sz
                            qsa_ram += i32_nb
                            qsa_disk += _disk_min(i32_nb, dt)
                elif bool(idx32.slot_calibrated[slot_id]) and idx32._keys_u64 is not None:
                    i32_nb = (
                        local_complete
                        * _shape_tail_elems(idx32._keys_u64.shape, 2)
                        * int(idx32._keys_u64.dtype.size)
                    )
                    qsa_ram += i32_nb
                    qsa_disk += i32_nb
                elif local_complete > 0 and idx32._slot_staging_k[slot_id]:
                    b0 = idx32._slot_staging_k[slot_id][0]
                    i32_nb = (
                        local_complete
                        * _shape_tail_elems(b0.shape, 1)
                        * int(b0.dtype.size)
                    )
                    qsa_ram += i32_nb
                    qsa_disk += _disk_min(i32_nb, b0.dtype)

            if has_sp and sp is not None:
                if (l_sys % ratio) == 0 and int(sp.pooled_keys.shape[1]) == (l_sys // ratio):
                    pool_blocks = (l_sys // ratio) + local_complete
                else:
                    pool_blocks = 0
            elif (not pool_materialized) and will_idx32:
                pool_blocks = 0
            else:
                pool_blocks = local_complete
            pool_nb = pool_blocks * idx_d * dt_sz
            qsa_ram += pool_nb
            qsa_disk += _disk_min(pool_nb, dt)

            if not assume_at_target and layer_cache.has_bf16_window:
                s_lens, h_starts, h_ends, _ = layer_cache._slot_bf16_window_bounds(
                    (slot_id,), end=end
                )
                n_sk = s_lens[0]
                n_ht = max(0, h_ends[0] - h_starts[0])
                if has_sp and sp is not None:
                    sp_sk = int(sp.k_sink_bf16.shape[1]) if sp.k_sink_bf16 is not None else 0
                    n_sk = min(int(layer_cache.n_sinks), sp_sk + n_sk)
                    sp_ht = int(sp.k_hot_bf16.shape[1]) if sp.k_hot_bf16 is not None else 0
                    if n_ht > 0:
                        if (
                            n_ht < int(layer_cache.n_hot)
                            and sp_ht > 0
                            and int(sp.hot_start_rel) + sp_ht
                            == l_sys + (h_starts[0] - pad)
                        ):
                            n_ht = min(int(layer_cache.n_hot), n_ht + sp_ht)
                    else:
                        n_ht = sp_ht
                per_tok_w = int(layer_cache.n_kv_heads) * int(layer_cache.head_dim) * dt_sz
                for cnt in (n_sk, n_ht):
                    if cnt > 0:
                        w_nb = cnt * per_tok_w
                        qsa_ram += 2 * w_nb
                        qsa_disk += 2 * _disk_min(w_nb, dt)

        for ple_state in cache.ple_states.values():
            c_nb = _shape_tail_elems(ple_state.conv.shape, 1) * int(ple_state.conv.dtype.size)
            p_itemsize = int(
                getattr(
                    ple_state.prev_tokens.dtype,
                    "itemsize",
                    getattr(ple_state.prev_tokens.dtype, "size", 1),
                )
            )
            p_nb = _shape_tail_elems(ple_state.prev_tokens.shape, 1) * p_itemsize
            snap_ram += c_nb + p_nb
            snap_disk += _disk_min(c_nb, ple_state.conv.dtype, in_snapshot=True) + p_nb

        if last_streams_row is not None:
            ls_nb = int(last_streams_row.nbytes)
            snap_ram += ls_nb
            snap_disk += _disk_min(
                ls_nb, getattr(last_streams_row, "dtype", None), in_snapshot=True
            )
        else:
            cfg = getattr(model, "config", None)
            if cfg is not None:
                hc = int(getattr(cfg, "hc_count", 0) or 0)
                hs = int(getattr(cfg, "hidden_size", 0) or 0)
                if hc > 0 and hs > 0:
                    ls_nb = hc * hs * 2
                    snap_ram += ls_nb
                    snap_disk += _disk_min(ls_nb, mx.bfloat16, in_snapshot=True)

        return qsa_ram, snap_ram, qsa_disk, snap_disk

    def _capture_prefix_snapshot(
        self,
        cache: Qwen4Cache,
        slot_id: int,
        last_streams_row: mx.array,
        *,
        prefix_len: int = _PREFIX_CHUNK,
        borrow_for_disk: bool = False,
        compress_gdn_ef4: bool = False,
    ) -> tuple[dict[int, QSASnapshot], dict[str, Any]]:
        return capture_qwen4_prefix_snapshot(
            self.engine.model,
            cache,
            slot_id,
            last_streams_row,
            prefix_len=prefix_len,
            router_profile=self._router_profile,
            borrow_for_disk=borrow_for_disk,
            compress_gdn_ef4=compress_gdn_ef4,
        )

    def _matches_router_profile(self, snapshot: Any) -> bool:
        # Older snapshots did not identify the router that produced their state.
        return isinstance(snapshot, dict) and snapshot.get("router_profile") == self._router_profile

    @staticmethod
    def _matches_qsa_cache_format(
        cache: Qwen4Cache, qsa_snaps: Any, snap_payload: Any
    ) -> bool:
        """Verify QSA KV/indexer snapshot format matches `cache` so cross-B auto switches miss cleanly."""
        if (
            not isinstance(qsa_snaps, dict)
            and isinstance(snap_payload, dict)
            and isinstance(snap_payload.get("qsa"), dict)
        ):
            qsa_snaps = snap_payload["qsa"]
        if not isinstance(qsa_snaps, dict):
            return False
        for i, layer_cache in enumerate(cache.layers):
            if not isinstance(layer_cache, BatchQSAKVCache):
                continue
            qs = qsa_snaps.get(i)
            if not isinstance(qs, QSASnapshot):
                return False
            if getattr(layer_cache, "_shared_prefix", None) is qs:
                continue
            if (
                qs.kv_mode != layer_cache.kv_mode
                or qs.group_size != layer_cache.group_size
                or qs.compress_ratio != layer_cache.compress_ratio
            ):
                return False
            if layer_cache.kv_mode != "bf16":
                if (
                    not isinstance(qs.k, tuple)
                    or not isinstance(qs.v, tuple)
                    or len(qs.k) != 3
                    or len(qs.v) != 3
                ):
                    return False
            elif isinstance(qs.k, tuple) or isinstance(qs.v, tuple):
                return False
            if not isinstance(qs.positions, mx.array) or qs.positions.ndim not in (2, 3):
                return False
            n = int(qs.positions.shape[1])
            if n < 0 or n > layer_cache.cap:
                return False
            complete = n // layer_cache.compress_ratio
            idx_snap = qs.indexer_32b
            idx_cache = getattr(layer_cache, "_indexer_32b", None)
            if idx_snap is not None and (
                idx_cache is None
                or idx_snap.mode != layer_cache.indexer_mode
                or int(idx_snap.compress_ratio) != int(layer_cache.compress_ratio)
                or (layer_cache.b_slots > 1 and int(idx_snap.seed) != int(idx_cache.seed))
                or isinstance(idx_snap.n_blocks, bool)
                or not isinstance(idx_snap.n_blocks, int)
                or int(idx_snap.n_blocks) != complete
            ):
                return False
            if complete > 0 and int(qs.pooled_keys.shape[1]) != complete:
                if (
                    idx_snap is None
                    or idx_cache is None
                    or int(idx_snap.n_blocks) != complete
                    or idx_snap.mode != layer_cache.indexer_mode
                    or int(idx_snap.compress_ratio) != int(layer_cache.compress_ratio)
                    or (layer_cache.b_slots > 1 and int(idx_snap.seed) != int(idx_cache.seed))
                ):
                    return False
        return True

    def _restore_prefix_snapshot(
        self,
        cache: Qwen4Cache,
        slot_id: int,
        qsa_snaps: Any,
        snap_payload: dict[str, Any],
    ) -> mx.array:
        return restore_qwen4_prefix_snapshot(
            self.engine.model,
            cache,
            slot_id,
            qsa_snaps,
            snap_payload,
        )

    def _pass_disk_cache_limits(self) -> tuple[int, int]:
        """Return `(max_entries, max_bytes)` for pass-scoped deserialized disk snapshots (`fs-wrc4`)."""
        eff_budget = int(self.prefix_budget_bytes)
        if self.prefix_tree is not None:
            tree_budget = int(getattr(self.prefix_tree, "byte_budget", 0) or 0)
            if tree_budget <= 0:
                eff_budget = 0
            elif eff_budget <= 0:
                eff_budget = tree_budget
            else:
                eff_budget = min(eff_budget, tree_budget)
        if eff_budget <= 0:
            return 0, 0
        max_entries = (
            _LOW_RAM_PASS_DISK_CACHE_ENTRIES
            if (0 < int(self._host_ram_bytes) <= _LOW_RAM_16GB_BYTES)
            else _MAX_PASS_DISK_CACHE_ENTRIES
        )
        return max_entries, eff_budget

    def _put_pass_disk_match(
        self,
        pass_disk_cache: OrderedDict[str, PrefixMatch],
        pass_disk_bytes: dict[str, int],
        tip_key: str,
        match: PrefixMatch,
    ) -> bool:
        """Cache a deserialized disk `PrefixMatch` under host entry and cumulative byte caps."""
        max_entries, max_bytes = self._pass_disk_cache_limits()
        if max_entries <= 0 or max_bytes <= 0:
            pass_disk_cache.clear()
            pass_disk_bytes.clear()
            return False
        for stale_k in list(pass_disk_bytes.keys()):
            if stale_k not in pass_disk_cache:
                pass_disk_bytes.pop(stale_k, None)
        for existing_k, existing_m in pass_disk_cache.items():
            if existing_k not in pass_disk_bytes:
                pass_disk_bytes[existing_k] = _estimate_prefix_match_bytes(existing_m)

        entry_bytes = _estimate_prefix_match_bytes(match)
        if entry_bytes > max_bytes:
            if max_entries <= 1:
                pass_disk_cache.clear()
                pass_disk_bytes.clear()
            return False

        pass_disk_cache[tip_key] = match
        pass_disk_bytes[tip_key] = entry_bytes
        pass_disk_cache.move_to_end(tip_key)
        total_bytes = sum(pass_disk_bytes.values())
        while pass_disk_cache and (
            len(pass_disk_cache) > max_entries or total_bytes > max_bytes
        ):
            evicted_k, _ = pass_disk_cache.popitem(last=False)
            total_bytes -= pass_disk_bytes.pop(evicted_k, 0)
        return tip_key in pass_disk_cache

    def extract_b1_state(self, slot_id: int) -> Qwen4B1State:
        """Extract the sole surviving slot into an isolated `B=1` state and release it."""
        run = self._active_pass
        if run is None:
            raise RuntimeError("No active rolling pass to extract B=1 state from")
        if run.pending:
            raise RuntimeError(
                "Cannot extract B=1 state while documents await admission"
            )
        live = [slot for slot in run.slots if slot is not None]
        if len(live) != 1:
            raise RuntimeError(
                f"Cannot extract B=1 state with {len(live)} live slots; expected 1"
            )
        slot = live[0]
        if slot.slot_id != int(slot_id):
            raise ValueError(
                f"Slot {slot_id} is not the sole live slot (live slot is {slot.slot_id})"
            )
        if slot.finished:
            raise RuntimeError("Cannot extract B=1 state from a finished slot")
        if slot.ff_q or slot.pending_input is not None:
            raise RuntimeError(
                "Cannot extract B=1 state while inputs remain queued for forwarding"
            )
        if slot.last_streams is None:
            raise RuntimeError("Cannot extract B=1 state without ready last_streams")

        model = self.engine.model
        b1_cap = max(slot.next_position + max(slot.remaining_tokens, 0), 1)
        b1_layers = []
        for i, (layer, layer_cache) in enumerate(zip(model.layers, run.cache.layers)):
            if layer.is_linear:
                assert isinstance(layer_cache, RollingDeltaSlotCache)
                b1_layers.append(layer_cache.extract_b1_cache(slot.slot_id))
            else:
                assert isinstance(layer_cache, BatchQSAKVCache)
                b1_layers.append(
                    layer_cache.extract_b1_cache(
                        slot.slot_id, b1_cap, indexer=layer.self_attn.indexer
                    )
                )
        b1_ple = {
            i: ple_state.extract_b1_state(slot.slot_id)
            for i, ple_state in run.cache.ple_states.items()
        }
        b1_cache = Qwen4Cache(b1_layers, b1_ple)
        b1_streams = _detach_copy(slot.last_streams.reshape(1, 1, -1))
        detached = _collect_cache_arrays(b1_cache) + [b1_streams]
        mx.eval(*detached)  # guard: allow-eval

        state = Qwen4B1State(
            doc_index=slot.doc_index,
            phase=slot.phase,
            cache=b1_cache,
            next_position=slot.next_position,
            last_streams=b1_streams,
            context_ids=tuple(slot.context_ids),
            output_ids=tuple(slot.output_ids),
            remaining_tokens=slot.remaining_tokens,
            grammar=slot.helper,
            matcher=slot.matcher,
            rng=slot.rng,
            temperature=run.temperature,
            top_p=run.top_p,
            stop_ids=slot.stop_ids,
            loop_abort=_slot_loop_abort(slot, run.loop_abort),
            telemetry=(
                tuple(
                    dict(row) if isinstance(row, Mapping) else tuple(row)
                    for row in slot.telemetry
                )
                if slot.telemetry is not None
                else None
            ),
            think_close_id=slot.think_close_id,
            prefix_reused_tokens=int(slot.prefix_reused_tokens),
        )
        # Release slot from rolling scheduler so source banks cannot alias extracted state.
        run.slots[slot.slot_id] = None
        self._reset_slot_banks(run.cache, slot.slot_id)
        return state

    def _encode_prompts(
        self,
        prompts: Sequence[str | Sequence[int]],
        *,
        use_chat_template: bool,
        think_enabled: Sequence[bool],
        enable_thinking: bool | None,
        reasoning_effort: str | None,
        preserve_thinking: bool | None,
        think_open_ids: list[int],
    ) -> list[list[int]]:
        tok = self.engine.tokenizer
        fallback_tok = tok.bos_token_id or self.engine.model.config.eos_id
        encoded: list[list[int]] = []
        for idx, prompt in enumerate(prompts):
            wants_think = bool(think_enabled[idx])
            if isinstance(prompt, str):
                if use_chat_template:
                    doc_enable = True if wants_think else False
                    doc_effort = reasoning_effort if wants_think else None
                    ids = list(
                        tok.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=True,
                            enable_thinking=doc_enable,
                            reasoning_effort=doc_effort,
                            preserve_thinking=preserve_thinking,
                        )
                    )
                else:
                    ids = list(tok.encode(prompt))
                    if not ids:
                        ids = [fallback_tok]
                    if wants_think and (
                        len(ids) < len(think_open_ids)
                        or ids[-len(think_open_ids) :] != think_open_ids
                    ):
                        ids = ids + list(think_open_ids)
            else:
                ids = [int(t) for t in prompt]
                if not ids:
                    ids = [fallback_tok]
                if wants_think and (
                    len(ids) < len(think_open_ids)
                    or ids[-len(think_open_ids) :] != think_open_ids
                ):
                    ids = ids + list(think_open_ids)
            encoded.append(ids)
        return encoded

    def _finalize_slot(
        self,
        slot: _SlotState,
        results: list[GenerationItem | None],
        run: _ActivePass,
    ) -> None:
        text = self.engine.tokenizer.decode(slot.output_ids, skip_special_tokens=True)
        n_out = len(slot.output_ids)
        results[slot.doc_index] = GenerationItem(
            text=text,
            token_ids=list(slot.output_ids),
            finish_reason=slot.finish_reason,
            telemetry=slot.telemetry,
            completion_tokens=n_out,
            answer_tokens=n_out,
            cache_read_input_tokens=int(slot.prefix_reused_tokens),
        )
        if (trace := engine_trace(self.engine)) is not None:
            trace.finish_case(slot.slot_id)
        reset_qwen4_sparse_slots(run.cache, (slot.slot_id,))
        run.slots[slot.slot_id] = None

    def _observe_ram_prefix_target(
        self,
        orig_ids: Sequence[int],
        *,
        full_limit: int,
        reused_len: int,
        d1_admitted: bool,
        in_flight_keys: set[str],
        kv_mode: str | None = None,
        idx_mode: str | None = None,
    ) -> tuple[str, int] | None:
        """Track chained chunk sightings (2-hit admission) and return deepest new `(key, target_len)` (`fs-xjs9`)."""
        ptree = self.prefix_tree
        if (
            ptree is None
            or full_limit < _PREFIX_CHUNK
            or not ptree.should_write_snapshots()
        ):
            return None
        max_ram_chunks = self._max_ram_prefix_chunks(
            kv_mode=kv_mode, idx_mode=idx_mode, include_disk=False
        )
        max_chunks = min(full_limit // _PREFIX_CHUNK, max_ram_chunks)
        if max_chunks <= 0:
            return None
        seen_window = self._seen_chain_window_size(max_ram_chunks)
        cur_k = chain_key(ROOT_KEY, orig_ids[:_PREFIX_CHUNK])
        best_depth = 1 if d1_admitted else 0
        best_key = cur_k if d1_admitted else ""
        contig_admitted = d1_admitted
        for d_idx in range(2, max_chunks + 1):
            c_toks = orig_ids[(d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK]
            cur_k = chain_key(cur_k, c_toks)
            if d_idx * _PREFIX_CHUNK <= reused_len:
                if contig_admitted:
                    best_depth = d_idx
                    best_key = cur_k
                continue
            cnt = self._seen_chunk_chains.get(cur_k, 0) + 1
            self._seen_chunk_chains[cur_k] = cnt
            self._seen_chunk_chains.move_to_end(cur_k)
            while len(self._seen_chunk_chains) > seen_window:
                self._seen_chunk_chains.popitem(last=False)
            if contig_admitted and cnt >= 2:
                best_depth = d_idx
                best_key = cur_k
            else:
                contig_admitted = False
        best_len = best_depth * _PREFIX_CHUNK
        if (
            best_len > reused_len
            and best_key
            and not ptree.has_snapshot(best_key)
            and best_key not in in_flight_keys
        ):
            return best_key, best_len
        return None

    def _publish_ram_prefix_snapshot(
        self,
        cache: Qwen4Cache,
        slot: _SlotState,
        *,
        key: str,
        toks: list[int],
        target_len: int,
        stats: dict[str, Any],
        session_id: str | None = None,
        is_tail_checkpoint: bool = False,
    ) -> bool:
        """Capture and publish a multi-chunk QSA + exact GDN/PLE leaf snapshot into RAM `PrefixTree`."""
        ptree = self.prefix_tree
        if ptree is None or slot.last_streams is None:
            return False
        if ptree.has_snapshot(key):
            _tag_and_pin_existing_qwen4_tip(
                ptree,
                key,
                disk_store=self.prefix_disk_store,
                session_id=session_id,
                deepest=not is_tail_checkpoint,
                promote_tail=not is_tail_checkpoint,
            )
            return False
        est_qsa, est_snap, _, _ = self._estimate_prefix_snapshot_bytes(
            cache,
            slot.slot_id,
            prefix_len=target_len,
            last_streams_row=slot.last_streams,
            assume_at_target=False,
        )
        raw_rec, _ef4_sav, ef4_non_rht_sav = _qwen4_ram_gdn_ef4_stats(
            self.engine.model, cache
        )
        compress_ef4 = _should_compress_qwen4_ram_gdn_ef4(
            self.engine.model,
            cache,
            ptree,
            est_total_raw_bytes=est_qsa + max(est_snap, raw_rec),
        )
        eff_est_snap = max(0, est_snap - ef4_non_rht_sav) if compress_ef4 else est_snap
        if est_qsa + eff_est_snap > ptree.byte_budget:
            if not is_tail_checkpoint:
                stats["prefix_publish_rejected"] += 1
            return False
        capture_kw: dict[str, Any] = {"compress_gdn_ef4": True} if compress_ef4 else {}
        qsa_snaps, snap_payload = self._capture_prefix_snapshot(
            cache, slot.slot_id, slot.last_streams, prefix_len=target_len, **capture_kw
        )
        total_bytes = payload_nbytes(qsa_snaps) + payload_nbytes(snap_payload)
        if not compress_ef4 and _should_compress_qwen4_ram_gdn_ef4(
            self.engine.model, cache, ptree, est_total_raw_bytes=total_bytes
        ):
            snap_payload, _ = _compress_captured_qwen4_gdn_snapshot_ef4(snap_payload)
            total_bytes = payload_nbytes(qsa_snaps) + payload_nbytes(snap_payload)
        if total_bytes > ptree.byte_budget:
            if not is_tail_checkpoint:
                stats["prefix_publish_rejected"] += 1
            return False

        all_arrs: list[mx.array] = []
        for qsnap in qsa_snaps.values():
            all_arrs.extend(qsnap.arrays())
        for gsnap in snap_payload["gdn"].values():
            all_arrs.extend(gsnap.arrays())
        for psnap in snap_payload["ple"].values():
            all_arrs.append(psnap.conv)
        all_arrs.append(snap_payload["last_streams"])
        mx.eval(*all_arrs)  # guard: allow-eval

        n_chunks = target_len // _PREFIX_CHUNK
        chunks_toks = [
            tuple(int(t) for t in toks[(d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK])
            for d_idx in range(1, n_chunks + 1)
        ]
        # Hold `ptree._lock` (re-entrant `threading.RLock`) continuously across the
        # `has_snapshot` re-check, RAM + disk-ancestor inspection, `insert`, `rollback_keys`,
        # and `attach_snapshot` so concurrent `clear()`/`insert()` cannot interleave and
        # extending disk-resident prefixes anchors on disk without creating empty RAM placeholders
        # (lock order stays strictly `engine._lock -> ptree._lock -> disk_store._lock`).
        published, _, _, already_present = _publish_qwen4_ram_chain_locked(
            ptree,
            tip_key=key,
            chunks_toks=chunks_toks,
            tokens_seq=toks,
            target_len=target_len,
            qsa_snaps=qsa_snaps,
            snap_payload=snap_payload,
            deepest=not is_tail_checkpoint,
            session_id=session_id,
            is_tail_checkpoint=is_tail_checkpoint,
        )
        if already_present:
            if not is_tail_checkpoint:
                promote_fn = getattr(ptree, "promote_tail_snapshot", None)
                if callable(promote_fn):
                    promote_fn(key)
            return False
        if published:
            if is_tail_checkpoint:
                stats["prefix_tail_published"] = stats.get("prefix_tail_published", 0) + 1
            else:
                stats["prefix_published"] += 1
            return True
        if not is_tail_checkpoint:
            stats["prefix_publish_rejected"] += 1
        return False

    def _publish_checkpoint(
        self,
        cache: Qwen4Cache,
        slot: _SlotState,
        key: str,
        tokens: list[int],
        length: int,
        deepest: bool,
        committed_depth: int,
        session_tokens: int,
        stats: dict[str, Any],
        *,
        session_id: str | None = None,
    ) -> bool:
        """Keep each checkpoint's temporary arrays scoped to one synchronous publish."""
        del committed_depth
        tree = self.prefix_tree
        disk = self.prefix_disk_store
        assert tree is not None and slot.last_streams is not None
        if tree.has_snapshot(key):
            _tag_and_pin_existing_qwen4_tip(
                tree,
                key,
                disk_store=disk,
                session_id=session_id,
                deepest=bool(deepest),
                promote_tail=True,
                session_tokens=session_tokens,
            )
            return False
        qsa, state, disk_qsa, disk_state = self._estimate_prefix_snapshot_bytes(
            cache, slot.slot_id, prefix_len=length, last_streams_row=slot.last_streams,
            disk_store=disk, assume_at_target=False,
        )
        raw_rec, _ef4_sav, ef4_non_rht_sav = _qwen4_ram_gdn_ef4_stats(
            self.engine.model, cache
        )
        compress_ef4 = bool(deepest) and _should_compress_qwen4_ram_gdn_ef4(
            self.engine.model,
            cache,
            tree,
            est_total_raw_bytes=qsa + max(state, raw_rec),
        )
        eff_state_est = max(0, state - ef4_non_rht_sav) if compress_ef4 else state
        # Intermediate checkpoints keep only QSA in RAM. The deepest keeps both parts.
        spill = qsa + (eff_state_est if deepest else 0) > tree.byte_budget
        if spill or not deepest:
            if disk is None or (spill and length < disk.min_disk_tokens):
                return False
            minimum = _DISK_PAGE_ALIGN + _align_up_disk(disk_state)
            if spill:
                minimum += _align_up_disk(length * 4 + disk_qsa)
            if minimum > disk.disk_byte_budget:
                stats["disk_oversize_skips"] = stats.get("disk_oversize_skips", 0) + 1
                return False

        # A disk budget is not a RAM reservation. Leave room for encoding, staging and
        # any banks that must still be materialized (e.g. sparse, shared, or custom stores).
        is_native_disk = False
        if spill:
            from fast_shared.prefix_disk import PrefixDiskStore

            is_native_disk = type(disk) is PrefixDiskStore
            io_chunk = int(getattr(disk, "io_chunk_bytes", 0) or 0)
            needs_qsa_copy = (not is_native_disk) or any(
                bool(getattr(lc, "is_placement_sparse", False))
                or getattr(lc, "_sparse", None) is not None
                or int(getattr(lc, "shared_prefix_len", 0)) > 0
                for lc in cache.layers
                if isinstance(lc, BatchQSAKVCache)
            )
            if not is_native_disk:
                required = qsa + state + length * 4 + io_chunk
            else:
                # Native `PrefixDiskStore` spills always stage LoomKV/StateTier encode buffers,
                # tokens, and I/O staging; dense non-shared caches avoid copying `k_buf`/`v_buf`,
                # whereas sparse or shared-prefix caches must materialize full `qsa` too.
                bf16_encode = 2 * max(0, qsa - disk_qsa)
                snap_encode = min(state, 2 * max(0, state - disk_state))
                qsa_copy = (
                    qsa
                    if needs_qsa_copy
                    else _estimate_borrowed_qsa_copy_bytes(cache, slot.slot_id, length)
                )
                required = (
                    state
                    + snap_encode
                    + qsa_copy
                    + bf16_encode
                    + length * 12
                    + 2 * io_chunk
                )
            eff_det_ckpt = bool(getattr(self.engine, "deterministic", False))
            headroom_ckpt = (
                _static_deterministic_uma_headroom_bytes(self._host_ram_bytes)
                if eff_det_ckpt
                else estimate_uma_headroom_bytes()
            )
            if required > headroom_ckpt:
                stats["disk_headroom_skips"] = stats.get("disk_headroom_skips", 0) + 1
                return False

        # Only the in-process synchronous store guarantees it releases all views before
        # returning. Never insert borrowed views into the RAM tree or hand them to a plugin.
        kwargs: dict[str, Any] = {}
        if spill and is_native_disk:
            kwargs["borrow_for_disk"] = True
        elif deepest and not spill and compress_ef4:
            kwargs["compress_gdn_ef4"] = True
        layers, payload = self._capture_prefix_snapshot(
            cache, slot.slot_id, slot.last_streams, prefix_len=length, **kwargs
        )
        qsa_bytes = payload_nbytes(layers)
        total_bytes = qsa_bytes + payload_nbytes(payload)
        if (
            deepest
            and not spill
            and not compress_ef4
            and _should_compress_qwen4_ram_gdn_ef4(
                self.engine.model, cache, tree, est_total_raw_bytes=total_bytes
            )
        ):
            payload, _ = _compress_captured_qwen4_gdn_snapshot_ef4(payload)
            total_bytes = qsa_bytes + payload_nbytes(payload)
        arrays = [arr for snap in layers.values() for arr in snap.arrays()]
        arrays.extend(arr for snap in payload["gdn"].values() for arr in snap.arrays())
        arrays.extend(snap.conv for snap in payload["ple"].values())
        mx.eval(*arrays, payload["last_streams"])  # guard: allow-eval
        n_chunks = length // _PREFIX_CHUNK
        if spill or (total_bytes if deepest else qsa_bytes) > tree.byte_budget:
            if disk is None or length < disk.min_disk_tokens:
                return False
            chunks = [tokens[j:j + _PREFIX_CHUNK] for j in range(0, length, _PREFIX_CHUNK)]
            ok_put = bool(
                disk.put(
                    chain_key=key, parent_chain_key=ROOT_KEY, first_chunk_key=chain_key(ROOT_KEY, chunks[0]),
                    start_depth=1, end_depth=n_chunks, chunk_tokens=_PREFIX_CHUNK,
                    tokens=chunks, chunks=[()] * (n_chunks - 1) + [layers],
                    snapshot=payload, payload_bytes=total_bytes,
                )
            )
            if ok_put:
                if session_id is not None and callable(getattr(disk, "tag_session", None)):
                    disk.tag_session(key, session_id)
                elif session_id is None:
                    untag_ds = getattr(disk, "untag_session", None)
                    if callable(untag_ds):
                        untag_ds(key)
                    elif callable(getattr(disk, "tag_session", None)):
                        disk.tag_session(key, None)
            return ok_put

        chunks_toks = [
            tuple(int(t) for t in tokens[(d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK])
            for d_idx in range(1, n_chunks + 1)
        ]
        published, _, _, _already = _publish_qwen4_ram_chain_locked(
            tree,
            tip_key=key,
            chunks_toks=chunks_toks,
            tokens_seq=tokens,
            target_len=length,
            qsa_snaps=layers,
            snap_payload=payload,
            deepest=deepest,
            session_id=session_id,
            session_tokens=session_tokens,
        )
        return published

    def _prefill_window(
        self,
        window_slots: list[_SlotState],
        orig_prompts: dict[int, list[int]],
        prefix_eligible_lens: dict[int, int],
        upfront_by_slot: dict[int, list[int]],
        schema_group_by_slot: dict[int, int | None],
        cache: Qwen4Cache,
        stats: dict[str, Any],
        *,
        shared_prefix_match: PrefixMatch | None = None,
        session_id: str | None = None,
    ) -> None:
        model = self.engine.model
        chunk_size = self.engine.prefill_chunk_size
        cold_prefix_slots: list[_SlotState] = []
        publish_meta: dict[int, tuple[str, list[int]]] = {}
        # slot_id -> ordered list of (key, target_len, prefix_toks, is_tail, force_split)
        ram_deep_publish_meta: dict[int, list[tuple[str, int, list[int], bool, bool]]] = {}
        # slot_id -> [targets_queue[(key, target_len, is_deepest)], deep_toks, session_total_len, committed_depth]
        deep_publish_meta: dict[int, list[Any]] = {}
        disk_oversize_slots: set[int] = set()
        suffix_queues: dict[int, list[int]] = {}
        in_flight_keys: set[str] = set()
        # Evict-first tail keys are tracked separately from durable `in_flight_keys` so
        # a slot's opportunistic tail never blocks or downgrades a peer slot's durable
        # disk/RAM prefix target in the same prefill window (`fs-n20i`).
        in_flight_tail_keys: dict[str, tuple[int, int]] = {}
        qsa_layers = [lc for lc in cache.layers if isinstance(lc, BatchQSAKVCache)]
        cache_kv_mode = qsa_layers[0].kv_mode if qsa_layers else None
        cache_idx_mode = qsa_layers[0].indexer_mode if qsa_layers else None
        shared_qsa_len = max(
            (int(lc.shared_prefix_len) for lc in qsa_layers if lc.shared_prefix_len > 0),
            default=0,
        )
        has_shared_qsa = shared_qsa_len > 0
        disk_on = (self.prefix_disk_store is not None) and (not has_shared_qsa)

        # Track aggregate window RAM + tail footprint across diverse multi-slot waves (`fs-n20i`).
        window_auto_tail_allowed = bool(self.prompt_cache_tail) and len(window_slots) <= 4
        window_tail_bytes_scheduled = 0
        window_ram_bytes_scheduled = 0
        window_tail_cap = (
            int(self.prefix_tree.byte_budget) // 4
            if (self.prefix_tree is not None and len(window_slots) > 1)
            else (int(self.prefix_tree.byte_budget) if self.prefix_tree is not None else 0)
        )

        def _cancel_in_flight_tail(key: str) -> None:
            nonlocal window_tail_bytes_scheduled, window_ram_bytes_scheduled
            prev = in_flight_tail_keys.pop(key, None)
            if prev is None:
                return
            prev_sid, prev_bytes = prev
            window_tail_bytes_scheduled = max(0, window_tail_bytes_scheduled - prev_bytes)
            window_ram_bytes_scheduled = max(0, window_ram_bytes_scheduled - prev_bytes)
            prev_list = ram_deep_publish_meta.get(prev_sid)
            if prev_list is not None:
                filtered = [entry for entry in prev_list if not (entry[0] == key and entry[3])]
                if filtered:
                    ram_deep_publish_meta[prev_sid] = filtered
                else:
                    ram_deep_publish_meta.pop(prev_sid, None)
        # Clear stale 2-hit chunk sightings only when BOTH RAM and SSD caches are empty
        # and no pass-scoped shared match is active; hoisted outside the slot loop so
        # one slot in a window can never wipe a peer slot's sightings (`fs-8vbi`).
        if (
            self.prefix_tree is not None
            and shared_prefix_match is None
            and self.prefix_tree.node_count == 0
            and int(self.prefix_tree.stats().get("seen_first_chunks", 0)) == 0
            and (
                self.prefix_disk_store is None
                or int(getattr(self.prefix_disk_store, "entry_count", 0)) == 0
            )
            and self._seen_chunk_chains
        ):
            self._seen_chunk_chains.clear()

        pass_disk_cache: OrderedDict[str, PrefixMatch] = (
            self._active_pass.disk_match_cache
            if self._active_pass is not None
            else OrderedDict()
        )
        pass_disk_bytes: dict[str, int] = (
            self._active_pass.disk_match_bytes
            if self._active_pass is not None
            else {}
        )

        for slot in window_slots:
            orig_ids = orig_prompts[slot.slot_id]
            prefix_elig = prefix_eligible_lens[slot.slot_id]
            upfront = upfront_by_slot[slot.slot_id]
            self._reset_slot_banks(cache, slot.slot_id)

            hit = False
            reused_len = 0
            if self.prefix_tree is not None and prefix_elig >= _PREFIX_CHUNK:
                full_limit = (prefix_elig // _PREFIX_CHUNK) * _PREFIX_CHUNK
                match_limit = shared_qsa_len if has_shared_qsa else full_limit
                if (
                    shared_prefix_match is not None
                    and has_shared_qsa
                    and full_limit >= shared_qsa_len
                    and int(shared_prefix_match.reused_tokens) == shared_qsa_len
                ):
                    # Reuse the single pass-scoped match so all slots share exact `QSASnapshot`
                    # identity (even when loaded from `PrefixDiskStore` or evicted mid-pass).
                    if self._active_pass is not None and self._active_pass.shared_disk_recorded:
                        match = replace(shared_prefix_match, disk_tokens=0)
                    else:
                        match = shared_prefix_match
                        if self._active_pass is not None:
                            self._active_pass.shared_disk_recorded = True
                elif disk_on:
                    cached_match: PrefixMatch | None = None
                    if pass_disk_cache and match_limit >= _PREFIX_CHUNK:
                        max_c = match_limit // _PREFIX_CHUNK
                        cand_keys: list[str] = []
                        ck = ROOT_KEY
                        for c_idx in range(max_c):
                            ck = chain_key(
                                ck, orig_ids[c_idx * _PREFIX_CHUNK : (c_idx + 1) * _PREFIX_CHUNK]
                            )
                            cand_keys.append(ck)
                        for idx in range(max_c - 1, -1, -1):
                            k_hit = cand_keys[idx]
                            if k_hit in pass_disk_cache:
                                if not any(
                                    self.prefix_tree.has_snapshot(cand_keys[j])
                                    for j in range(idx + 1, max_c)
                                ):
                                    pass_disk_cache.move_to_end(k_hit)
                                    cached_match = replace(pass_disk_cache[k_hit], disk_tokens=0)
                                break
                    if cached_match is not None:
                        match = cached_match
                    else:
                        match = self.prefix_tree.match(
                            orig_ids,
                            limit=match_limit,
                            needs_snapshot=True,
                            restore_deepest_snapshot_from_disk=True,
                        )
                        if not match.is_empty and match.disk_tokens > 0 and match.keys:
                            tip_k = match.keys[-1]
                            self._put_pass_disk_match(
                                pass_disk_cache, pass_disk_bytes, tip_k, match
                            )
                else:
                    match = self.prefix_tree.match(
                        orig_ids, limit=match_limit, needs_snapshot=True
                    )
                d1_admitted = False
                if (
                    not match.is_empty
                    and match.reused_tokens >= _PREFIX_CHUNK
                    and match.chunks
                    and matches_qwen4_prefix_snapshot_format(
                        model,
                        cache,
                        match.chunks[-1],
                        match.snapshot,
                        router_profile=self._router_profile,
                        expected_reused_len=int(match.reused_tokens),
                    )
                ):
                    reused_len = int(match.reused_tokens)
                    restored_streams = self._restore_prefix_snapshot(
                        cache, slot.slot_id, match.chunks[-1], match.snapshot
                    )
                    slot.next_position = reused_len
                    pre_keys = getattr(self, "_batch_pre_chunk_keys", None)
                    eff_reused = self.prefix_tree.preexisting_reused_tokens(match, pre_keys)
                    slot.prefix_reused_tokens = eff_reused
                    slot.context_ids = list(orig_ids[:reused_len])
                    slot.last_streams = restored_streams
                    rec_hit_kw: dict[str, Any] = {
                        "restored": True,
                        "count_for_circuit_breaker": False,
                    }
                    if session_id is not None:
                        rec_hit_kw["session_id"] = session_id
                    self.prefix_tree.record(match, **rec_hit_kw)
                    stats["prefix_hits"] += 1
                    stats["prefix_reused_tokens"] += eff_reused
                    hit = True
                    d1_admitted = True
                else:
                    slot.prefix_reused_tokens = 0
                    d1_admitted = bool(
                        self.prefix_tree.admit_prefix(orig_ids, admission_min_hits=2)
                    )
                    rec_miss_kw: dict[str, Any] = {
                        "restored": False,
                        "count_for_circuit_breaker": False,
                    }
                    if session_id is not None:
                        rec_miss_kw["session_id"] = session_id
                    self.prefix_tree.record(match, **rec_miss_kw)
                    stats["prefix_misses"] += 1

                if (
                    disk_on
                    and self.prefix_disk_store is not None
                    and full_limit >= self.prefix_disk_store.min_disk_tokens
                    and full_limit > reused_len
                ):
                    fkey = chain_key(ROOT_KEY, orig_ids[:_PREFIX_CHUNK])
                    if self.prefix_disk_store.is_admitted(
                        first_chunk_key=fkey, total_tokens=full_limit
                    ):
                        ds_cur = self.prefix_disk_store
                        slot_id_cur = slot.slot_id
                        raw_rec_d, _ef4_sav_d, ef4_non_rht_d = _qwen4_ram_gdn_ef4_stats(
                            model, cache
                        )
                        q_full_d, s_full_d, _, _ = self._estimate_prefix_snapshot_bytes(
                            cache,
                            slot_id_cur,
                            prefix_len=full_limit,
                            disk_store=ds_cur,
                            assume_at_target=True,
                        )
                        comp_ef4_d = _should_compress_qwen4_ram_gdn_ef4(
                            model,
                            cache,
                            self.prefix_tree,
                            est_total_raw_bytes=q_full_d + max(s_full_d, raw_rec_d),
                        )
                        eff_ef4_sav_d = ef4_non_rht_d if comp_ef4_d else 0
                        b_positions, ram_tail_pos, oversize_skipped = _select_disk_snapshot_boundaries(
                            reused_len=reused_len,
                            full_limit=full_limit,
                            snapshot_stride=self.prefix_disk_snapshot_stride,
                            stage_b_start=reused_len if hit else _PREFIX_CHUNK,
                            chunk_size=chunk_size,
                            min_disk_tokens=int(ds_cur.min_disk_tokens),
                            ram_budget=int(self.prefix_tree.byte_budget),
                            disk_budget=int(ds_cur.disk_byte_budget),
                            estimate_fn=lambda pos, _sid=slot_id_cur, _ds=ds_cur: self._estimate_prefix_snapshot_bytes(
                                cache,
                                _sid,
                                prefix_len=pos,
                                disk_store=_ds,
                                assume_at_target=True,
                            ),
                            include_near_tail=window_auto_tail_allowed,
                            return_ram_tail=True,
                            ram_tail_state_savings=eff_ef4_sav_d,
                        )
                        batch_force_splits: set[int] = set()
                        disk_ckpt_chunks = int(
                            getattr(self.prefix_tree, "disk_checkpoint_chunks", 0) or 0
                        )
                        if not oversize_skipped and disk_ckpt_chunks > 0:
                            ckpt_tok = disk_ckpt_chunks * _PREFIX_CHUNK
                            batch_floor = max(
                                ckpt_tok,
                                int(ds_cur.min_disk_tokens),
                                reused_len + _PREFIX_CHUNK,
                            )
                            if full_limit > batch_floor:
                                raw_ckpts: list[int] = []
                                pos_c = ((batch_floor + ckpt_tok - 1) // ckpt_tok) * ckpt_tok
                                while pos_c < full_limit:
                                    raw_ckpts.append(pos_c)
                                    pos_c += ckpt_tok
                                for b_ckpt in raw_ckpts[-(_MAX_LONG_CONTEXT_DISK_CHECKPOINTS - 1) :]:
                                    _q_b, _s_b, _qd_b, _sd_b = self._estimate_prefix_snapshot_bytes(
                                        cache,
                                        slot_id_cur,
                                        prefix_len=b_ckpt,
                                        disk_store=ds_cur,
                                        assume_at_target=True,
                                    )
                                    _put_b = (
                                        _DISK_PAGE_ALIGN
                                        + _align_up_disk(b_ckpt * 4 + _qd_b)
                                        + _align_up_disk(_sd_b)
                                    )
                                    if _put_b <= int(ds_cur.disk_byte_budget):
                                        if b_ckpt not in b_positions:
                                            b_positions = sorted(set(b_positions) | {b_ckpt})
                                        batch_force_splits.add(b_ckpt)
                        if oversize_skipped:
                            disk_oversize_slots.add(slot.slot_id)
                            stats["disk_oversize_skips"] = (
                                stats.get("disk_oversize_skips", 0) + 1
                            )
                            stats["prefix_publish_rejected"] += 1
                        elif b_positions:
                            keys_by_pos: dict[int, str] = {}
                            cur_k = ROOT_KEY
                            for d_i in range(full_limit // _PREFIX_CHUNK):
                                cur_k = chain_key(
                                    cur_k,
                                    orig_ids[
                                        d_i * _PREFIX_CHUNK : (d_i + 1) * _PREFIX_CHUNK
                                    ],
                                )
                                keys_by_pos[(d_i + 1) * _PREFIX_CHUNK] = cur_k
                            targets: list[tuple[str, int, bool, bool]] = []
                            for pos in b_positions:
                                if pos <= _PREFIX_CHUNK:
                                    continue
                                tk = keys_by_pos[pos]
                                if self.prefix_tree.has_snapshot(tk):
                                    _tag_and_pin_existing_qwen4_tip(
                                        self.prefix_tree,
                                        tk,
                                        disk_store=ds_cur,
                                        session_id=session_id,
                                        deepest=(pos == full_limit),
                                        promote_tail=True,
                                        session_tokens=full_limit,
                                    )
                                elif tk not in in_flight_keys:
                                    _cancel_in_flight_tail(tk)
                                    in_flight_keys.add(tk)
                                    targets.append(
                                        (tk, pos, pos == full_limit, pos in batch_force_splits)
                                    )
                            if targets:
                                deep_publish_meta[slot.slot_id] = [
                                    targets,
                                    list(orig_ids[:full_limit]),
                                    full_limit,
                                    reused_len // _PREFIX_CHUNK,
                                ]
                            eff_full_ram_d = q_full_d + max(0, s_full_d - eff_ef4_sav_d)
                            if eff_full_ram_d <= int(self.prefix_tree.byte_budget):
                                window_ram_bytes_scheduled += eff_full_ram_d
                            if (
                                ram_tail_pos is not None
                                and ram_tail_pos > _PREFIX_CHUNK
                                and ram_tail_pos not in b_positions
                                and window_auto_tail_allowed
                            ):
                                tk_tail_d = keys_by_pos[ram_tail_pos]
                                if (
                                    not self.prefix_tree.has_snapshot(tk_tail_d)
                                    and tk_tail_d not in in_flight_keys
                                    and tk_tail_d not in in_flight_tail_keys
                                ):
                                    est_tq_d, est_ts_d, _, _ = self._estimate_prefix_snapshot_bytes(
                                        cache,
                                        slot_id_cur,
                                        prefix_len=ram_tail_pos,
                                        disk_store=ds_cur,
                                        assume_at_target=True,
                                    )
                                    eff_ts_d = max(0, est_ts_d - eff_ef4_sav_d)
                                    tail_bytes_d = est_tq_d + eff_ts_d
                                    if (
                                        window_tail_bytes_scheduled + tail_bytes_d <= window_tail_cap
                                        and window_ram_bytes_scheduled + tail_bytes_d
                                        <= int(self.prefix_tree.byte_budget)
                                    ):
                                        in_flight_tail_keys[tk_tail_d] = (
                                            slot.slot_id,
                                            tail_bytes_d,
                                        )
                                        window_tail_bytes_scheduled += tail_bytes_d
                                        window_ram_bytes_scheduled += tail_bytes_d
                                        ram_deep_publish_meta[slot.slot_id] = [
                                            (
                                                tk_tail_d,
                                                ram_tail_pos,
                                                list(orig_ids[:ram_tail_pos]),
                                                True,
                                                False,
                                            )
                                        ]

                # RAM multi-chunk 2-hit admission (`fs-xjs9`): schedule exact shared boundary
                # when disk deep-publish is not already handling this slot.
                if (
                    slot.slot_id not in deep_publish_meta
                    and slot.slot_id not in ram_deep_publish_meta
                    and slot.slot_id not in disk_oversize_slots
                ):
                    ram_target = self._observe_ram_prefix_target(
                        orig_ids,
                        full_limit=full_limit,
                        reused_len=reused_len,
                        d1_admitted=d1_admitted,
                        in_flight_keys=in_flight_keys,
                        kv_mode=cache_kv_mode,
                        idx_mode=cache_idx_mode,
                    )
                    if ram_target is not None:
                        tgt_key, tgt_len = ram_target
                        in_flight_keys.add(tgt_key)
                        if tgt_len == _PREFIX_CHUNK:
                            _cancel_in_flight_tail(tgt_key)
                            publish_meta[slot.slot_id] = (
                                tgt_key,
                                list(orig_ids[:_PREFIX_CHUNK]),
                            )
                        else:
                            est_rq, est_rs, _, _ = self._estimate_prefix_snapshot_bytes(
                                cache,
                                slot.slot_id,
                                prefix_len=tgt_len,
                                assume_at_target=True,
                            )
                            raw_rec_w, _ef4_sav_w, ef4_non_rht_w = _qwen4_ram_gdn_ef4_stats(
                                model, cache
                            )
                            comp_ef4_w = _should_compress_qwen4_ram_gdn_ef4(
                                model,
                                cache,
                                self.prefix_tree,
                                est_total_raw_bytes=est_rq + max(est_rs, raw_rec_w),
                            )
                            eff_rs_w = (
                                max(0, est_rs - ef4_non_rht_w) if comp_ef4_w else est_rs
                            )
                            if est_rq + eff_rs_w > self.prefix_tree.byte_budget:
                                stats["prefix_publish_rejected"] += 1
                            else:
                                _cancel_in_flight_tail(tgt_key)
                                leaf_bytes_r = est_rq + eff_rs_w
                                window_ram_bytes_scheduled += leaf_bytes_r
                                slot_ram_targets: list[tuple[str, int, list[int], bool, bool]] = []
                                tail_cand_pos = 0
                                if window_auto_tail_allowed:
                                    stage_b_start_r = reused_len if hit else _PREFIX_CHUNK
                                    align_step_r = (
                                        math.lcm(int(chunk_size), _PREFIX_CHUNK)
                                        if int(chunk_size) > 0
                                        else _PREFIX_CHUNK
                                    )
                                    tail_step_r = (
                                        1024
                                        if (align_step_r <= 1024 and (1024 % align_step_r) == 0)
                                        else align_step_r
                                    )
                                    cand_t = near_tail_checkpoint_pos(
                                        tgt_len,
                                        tail_step_r,
                                        _PREFIX_CHUNK,
                                        start_pos=stage_b_start_r,
                                    )
                                    if reused_len < cand_t < tgt_len:
                                        tail_cand_pos = cand_t
                                if tail_cand_pos > 0:
                                    est_tq, est_ts, _, _ = self._estimate_prefix_snapshot_bytes(
                                        cache,
                                        slot.slot_id,
                                        prefix_len=tail_cand_pos,
                                        assume_at_target=True,
                                    )
                                    eff_ts = (
                                        max(0, est_ts - ef4_non_rht_w)
                                        if comp_ef4_w
                                        else est_ts
                                    )
                                    tail_bytes_r = est_tq + eff_ts
                                    if (
                                        tail_bytes_r + leaf_bytes_r
                                        <= self.prefix_tree.byte_budget
                                        and window_tail_bytes_scheduled + tail_bytes_r <= window_tail_cap
                                        and window_ram_bytes_scheduled + tail_bytes_r
                                        <= self.prefix_tree.byte_budget
                                    ):
                                        tk_tail = ROOT_KEY
                                        for d_t in range(tail_cand_pos // _PREFIX_CHUNK):
                                            tk_tail = chain_key(
                                                tk_tail,
                                                orig_ids[
                                                    d_t * _PREFIX_CHUNK : (d_t + 1) * _PREFIX_CHUNK
                                                ],
                                            )
                                        if (
                                            not self.prefix_tree.has_snapshot(tk_tail)
                                            and tk_tail not in in_flight_keys
                                            and tk_tail not in in_flight_tail_keys
                                        ):
                                            in_flight_tail_keys[tk_tail] = (
                                                slot.slot_id,
                                                tail_bytes_r,
                                            )
                                            window_tail_bytes_scheduled += tail_bytes_r
                                            window_ram_bytes_scheduled += tail_bytes_r
                                            slot_ram_targets.append(
                                                (
                                                    tk_tail,
                                                    tail_cand_pos,
                                                    list(orig_ids[:tail_cand_pos]),
                                                    True,
                                                    False,
                                                )
                                            )
                                slot_ram_targets.append(
                                    (
                                        tgt_key,
                                        tgt_len,
                                        list(orig_ids[:tgt_len]),
                                        False,
                                        False,
                                    )
                                )
                                ram_deep_publish_meta[slot.slot_id] = slot_ram_targets

            if has_shared_qsa and (not hit or reused_len != shared_qsa_len):
                raise RuntimeError(
                    f"Shared-prefix QSA cache attached ({shared_qsa_len} tokens) but slot {slot.slot_id} "
                    f"missed prefix tree (reused={reused_len}, prefix_elig={prefix_elig}, prompt_len={len(orig_ids)})"
                )
            if hit:
                suffix_queues[slot.slot_id] = list(orig_ids[reused_len:]) + upfront
            elif prefix_elig >= _PREFIX_CHUNK:
                cold_prefix_slots.append(slot)
                suffix_queues[slot.slot_id] = list(orig_ids[_PREFIX_CHUNK:]) + upfront
            else:
                suffix_queues[slot.slot_id] = list(orig_ids) + upfront

        # Stage A: uniform 256-token cold prefix prefill (always split at 256 for boundary parity).
        if cold_prefix_slots:
            step = min(chunk_size, _PREFIX_CHUNK)
            for start in range(0, _PREFIX_CHUNK, step):
                stop = min(start + step, _PREFIX_CHUNK)
                width = stop - start
                toks_np = np.asarray(
                    [orig_prompts[s.slot_id][start:stop] for s in cold_prefix_slots],
                    dtype=np.int32,
                )
                s_ids = tuple(s.slot_id for s in cold_prefix_slots)
                wave_mapped = bool(self._ensure_sparse_wave(cache, s_ids, width))
                if wave_mapped and self._forward_streams_accepts_sparse_already_mapped(
                    model
                ):
                    ple_caches = self._active_ple_packed_caches()
                    out = model.forward_streams(
                        mx.array(toks_np, dtype=mx.int32),
                        cache,
                        host_token_ids=toks_np,
                        ple_packed_caches=ple_caches,
                        slot_ids=s_ids,
                        exact=None,
                        sparse_already_mapped=True,
                    )
                else:
                    ple_caches = self._active_ple_packed_caches()
                    out = model.forward_streams(
                        mx.array(toks_np, dtype=mx.int32),
                        cache,
                        host_token_ids=toks_np,
                        ple_packed_caches=ple_caches,
                        slot_ids=s_ids,
                        exact=None,
                    )
                stats["prefill_waves"] += 1
                for r, s in enumerate(cold_prefix_slots):
                    s.context_ids.extend(orig_prompts[s.slot_id][start:stop])
                    s.next_position += width
                    s.last_streams = out[r, width - 1 : width, :]
                wave_arrs = _collect_cache_arrays(cache)
                wave_arrs.extend(
                    s.last_streams
                    for s in cold_prefix_slots
                    if s.last_streams is not None
                )
                del out
                if wave_arrs:
                    mx.eval(*wave_arrs)  # guard: allow-eval

            # Publish admitted prefixes at exact logical position 256 (one candidate at a time).
            if self.prefix_tree is not None and publish_meta:
                for s in cold_prefix_slots:
                    meta = publish_meta.get(s.slot_id)
                    if meta is None or s.last_streams is None:
                        continue
                    key, tok_chunk = meta
                    self._publish_ram_prefix_snapshot(
                        cache,
                        s,
                        key=key,
                        toks=tok_chunk,
                        target_len=_PREFIX_CHUNK,
                        stats=stats,
                        session_id=session_id,
                    )

        # Stage B: prefill remaining suffixes, packed within the admitted window by schema & length.
        remaining_slots = [s for s in window_slots if suffix_queues[s.slot_id]]
        if not remaining_slots:
            if len(window_slots) == 1 and all(
                lc.b_slots == 1 for lc in cache.layers if isinstance(lc, BatchQSAKVCache)
            ):
                cache.release_prefill_pooled_bf16()
            return
        remaining_slots.sort(
            key=lambda s: (
                -1
                if schema_group_by_slot[s.slot_id] is None
                else int(schema_group_by_slot[s.slot_id]),  # type: ignore[arg-type]
                -len(suffix_queues[s.slot_id]),
                s.slot_id,
            )
        )
        cursors = {s.slot_id: 0 for s in remaining_slots}
        while True:
            wave = [
                s
                for s in remaining_slots
                if cursors[s.slot_id] < len(suffix_queues[s.slot_id])
            ]
            if not wave:
                break
            lens = []
            for s in wave:
                rem_w = min(chunk_size, len(suffix_queues[s.slot_id]) - cursors[s.slot_id])
                dmeta = deep_publish_meta.get(s.slot_id)
                if dmeta is not None and dmeta[0]:
                    # Split Stage B for the deepest prompt-prefix boundary and any
                    # opt-in batch disk checkpoint (`disk_checkpoint_chunks > 0`);
                    # never clamp `prefill_chunk_size` down for ordinary stride checkpoints (`fs-8vbi`).
                    for target_entry in dmeta[0]:
                        if (target_entry[2] or target_entry[3]) and s.next_position < target_entry[1]:
                            rem_w = min(rem_w, target_entry[1] - s.next_position)
                            break
                rmeta = ram_deep_publish_meta.get(s.slot_id)
                if rmeta:
                    for r_entry in rmeta:
                        if (not r_entry[3] or r_entry[4]) and s.next_position < r_entry[1]:
                            rem_w = min(rem_w, r_entry[1] - s.next_position)
                            break
                lens.append(rem_w)
            max_w = max(lens)
            toks_np = np.zeros((len(wave), max_w), dtype=np.int32)
            for r, (s, width) in enumerate(zip(wave, lens)):
                pos = cursors[s.slot_id]
                toks_np[r, :width] = suffix_queues[s.slot_id][pos : pos + width]
            s_ids = tuple(s.slot_id for s in wave)
            v_lens = tuple(lens) if any(w != max_w for w in lens) else None
            wave_mapped = bool(self._ensure_sparse_wave(cache, s_ids, lens))
            if wave_mapped and self._forward_streams_accepts_sparse_already_mapped(
                model
            ):
                ple_caches = self._active_ple_packed_caches()
                out = model.forward_streams(
                    mx.array(toks_np, dtype=mx.int32),
                    cache,
                    host_token_ids=toks_np,
                    ple_packed_caches=ple_caches,
                    slot_ids=s_ids,
                    valid_lengths=v_lens,
                    exact=None,
                    sparse_already_mapped=True,
                )
            else:
                ple_caches = self._active_ple_packed_caches()
                out = model.forward_streams(
                    mx.array(toks_np, dtype=mx.int32),
                    cache,
                    host_token_ids=toks_np,
                    ple_packed_caches=ple_caches,
                    slot_ids=s_ids,
                    valid_lengths=v_lens,
                    exact=None,
                )
            stats["prefill_waves"] += 1
            for r, (s, width) in enumerate(zip(wave, lens)):
                pos = cursors[s.slot_id]
                chunk_toks = suffix_queues[s.slot_id][pos : pos + width]
                cursors[s.slot_id] = pos + width
                s.context_ids.extend(chunk_toks)
                s.next_position += width
                s.last_streams = out[r, width - 1 : width, :]
            wave_arrs = _collect_cache_arrays(cache)
            wave_arrs.extend(
                s.last_streams for s in wave if s.last_streams is not None
            )
            del out
            if wave_arrs:
                mx.eval(*wave_arrs)  # guard: allow-eval
            if ram_deep_publish_meta and self.prefix_tree is not None:
                for s in wave:
                    rmeta = ram_deep_publish_meta.get(s.slot_id)
                    if not rmeta or s.last_streams is None:
                        continue
                    while (
                        rmeta
                        and rmeta[0][3]
                        and not rmeta[0][4]
                        and s.next_position > rmeta[0][1]
                    ):
                        rmeta.pop(0)
                    if not rmeta:
                        ram_deep_publish_meta.pop(s.slot_id, None)
                        continue
                    r_key, r_target_len, r_toks, r_is_tail, _r_force = rmeta[0]
                    if s.next_position != r_target_len:
                        continue
                    rmeta.pop(0)
                    if not rmeta:
                        ram_deep_publish_meta.pop(s.slot_id, None)
                    self._publish_ram_prefix_snapshot(
                        cache,
                        s,
                        key=r_key,
                        toks=r_toks,
                        target_len=r_target_len,
                        stats=stats,
                        session_id=session_id,
                        is_tail_checkpoint=r_is_tail,
                    )
            if deep_publish_meta and self.prefix_tree is not None:
                for s in wave:
                    dmeta = deep_publish_meta.get(s.slot_id)
                    if dmeta is None or not dmeta[0] or s.last_streams is None:
                        continue
                    targets_q, deep_toks, session_total_len, committed_depth = dmeta
                    while (
                        targets_q
                        and not targets_q[0][2]
                        and not targets_q[0][3]
                        and s.next_position > targets_q[0][1]
                    ):
                        targets_q.pop(0)
                    if not targets_q:
                        deep_publish_meta.pop(s.slot_id, None)
                        continue
                    if s.next_position != targets_q[0][1]:
                        continue
                    deep_k, target_len, is_deepest, _force_split = targets_q.pop(0)
                    if not targets_q:
                        deep_publish_meta.pop(s.slot_id, None)
                    if self.prefix_tree.has_snapshot(deep_k):
                        _tag_and_pin_existing_qwen4_tip(
                            self.prefix_tree,
                            deep_k,
                            disk_store=self.prefix_disk_store,
                            session_id=session_id,
                            deepest=bool(is_deepest),
                            promote_tail=True,
                            session_tokens=session_total_len,
                        )
                        dmeta[3] = max(committed_depth, target_len // _PREFIX_CHUNK)
                        continue
                    published = self._publish_checkpoint(
                        cache, s, deep_k, deep_toks, target_len, is_deepest,
                        committed_depth, session_total_len, stats,
                        session_id=session_id,
                    )
                    if published:
                        stats["prefix_published"] += 1
                        dmeta[3] = max(committed_depth, target_len // _PREFIX_CHUNK)
                    elif is_deepest:
                        stats["prefix_publish_rejected"] += 1
        if len(window_slots) == 1 and all(
            lc.b_slots == 1 for lc in cache.layers if isinstance(lc, BatchQSAKVCache)
        ):
            cache.release_prefill_pooled_bf16()

    @staticmethod
    def _validate_locality_args(
        sort_by_length: Any,
        locality_order: Any,
    ) -> None:
        if not isinstance(sort_by_length, bool):
            raise ValueError(f"sort_by_length must be a bool, got {sort_by_length!r}")
        if not isinstance(locality_order, str) or locality_order not in (
            "off",
            "token_svd",
            "auto",
        ):
            raise ValueError(
                "locality_order must be one of ('off', 'token_svd', 'auto'), "
                f"got {locality_order!r}"
            )

    @staticmethod
    def _strip_shared_token_prefix(
        seqs: Sequence[Sequence[int]],
    ) -> list[Sequence[int]]:
        if len(seqs) < 2:
            return list(seqs)
        min_len = min(len(s) for s in seqs)
        if min_len == 0:
            return list(seqs)
        first = seqs[0]
        lcp = 0
        while lcp < min_len:
            tok = first[lcp]
            if all(s[lcp] == tok for s in seqs[1:]):
                lcp += 1
            else:
                break
        if lcp > 0 and any(len(s) > lcp for s in seqs):
            return [s[lcp:] for s in seqs]
        return list(seqs)

    def _run_pass(
        self,
        prompt_ids_list: list[list[int]],
        max_tokens_per_doc: list[int],
        *,
        phase: Literal["think", "answer"],
        per_doc_grammar: PerDocGrammarHelper | None,
        stop_ids_per_doc: list[frozenset[int]],
        think_close_id: int | None,
        temperature: float,
        top_p: float,
        seed: int | None,
        collect_telemetry: bool,
        loop_abort: bool,
        pass_capacity: int,
        stats: dict[str, Any],
        prefix_eligible_lens: list[int] | None = None,
        rng_doc_indices: list[int] | None = None,
        domains: Sequence[str | None] | None = None,
        homogeneous_domain_batching: bool | Literal["auto"] = "auto",
        slc_b_star: int | None = None,
        clamp_to_slc_b_star: bool | None = None,
        session_id: str | None = None,
        sort_by_length: bool = True,
        locality_order: Literal["off", "token_svd", "auto"] = "off",
    ) -> list[GenerationItem]:
        self._validate_locality_args(sort_by_length, locality_order)
        n_docs = len(prompt_ids_list)
        if n_docs == 0:
            return []
        eff_session_id = session_id if (session_id is not None and n_docs == 1) else None
        eff_prefix_lens = (
            [len(p) for p in prompt_ids_list]
            if prefix_eligible_lens is None
            else prefix_eligible_lens
        )
        eff_rng_indices = (
            list(range(n_docs)) if rng_doc_indices is None else rng_doc_indices
        )
        model = self.engine.model
        eff_b_slots = min(self.b_slots, n_docs)
        trace = engine_trace(self.engine)
        gov = getattr(self.engine, "_memory_governor", None)
        base_cache_mb = 256
        lc = getattr(self.engine, "_memory_lifecycle", None)
        if lc is not None:
            lc_bytes = getattr(lc, "effective_cache_limit_bytes", None)
            if lc_bytes is None:
                lc_bytes = getattr(lc, "cache_limit_bytes", None)
            if lc_bytes is not None and not isinstance(lc_bytes, (bool, np.bool_)):
                base_cache_mb = max(0, int(lc_bytes) >> 20)
        else:
            eng_cache_mb = getattr(self.engine, "_mlx_cache_limit_mb", None)
            if eng_cache_mb is not None and not isinstance(eng_cache_mb, (bool, np.bool_)):
                base_cache_mb = max(0, int(eng_cache_mb))
        det_mode = bool(getattr(self.engine, "deterministic", False))
        if det_mode:
            pass
        elif trace is not None and gov is None:
            trace.error("governor_unavailable")
        elif trace is not None and eff_b_slots >= 1:
            try:
                # Observe the admission limit without changing process-wide MLX settings.
                decision = gov.adapt(
                    eff_b_slots, base_cache_limit_mb=base_cache_mb, apply_mlx=False
                )
                admitted = decision.b_slots
                if isinstance(admitted, int) and not isinstance(admitted, bool) and 1 <= admitted <= eff_b_slots:
                    eff_b_slots = admitted
                else:
                    trace.error("invalid_governor_slots")
            except Exception as exc:
                trace.error(f"governor_failed:{type(exc).__name__}")
        elif gov is not None and eff_b_slots >= 1:
            try:
                eff_b_slots = max(
                    1,
                    int(
                        gov.adapt(
                            eff_b_slots,
                            base_cache_limit_mb=base_cache_mb,
                            apply_mlx=True,
                        ).b_slots
                    ),
                )
            except Exception:
                pass
        if eff_b_slots > 1 and pass_capacity > 0:
            pass_host_bytes = host_phys_memory_bytes()
            pass_host_gib = host_phys_memory_gib()
            pass_include_env = host_phys_memory_gib is _ORIG_HOST_PHYS_MEMORY_GIB
            eff_pass_host_bytes = (
                int(pass_host_bytes)
                if (pass_include_env and pass_host_bytes > 0)
                else int(round(float(pass_host_gib) * float(1 << 30)))
            )
            _rw_gib = getattr(self, "_resident_weight_gib", None)
            pass_weight_gib = (
                _estimate_resident_weight_gib(model)
                if _rw_gib is None
                else _rw_gib
            )
            pass_wired = _resolve_engine_wired_limit_bytes(
                self.engine, model, include_env=pass_include_env
            )
            eff_b_slots = _clamp_b_slots_to_two_cap(
                eff_b_slots,
                pass_host_gib,
                resident_weight_gib=pass_weight_gib,
                offloaded=_is_cold_expert_offloaded(model),
                wired_limit_bytes=pass_wired,
                model=model,
                capacity=pass_capacity,
                kv_mode=str(getattr(self.engine, "kv_mode", "auto")),
                gdn_state_mode=str(getattr(self, "gdn_state_mode", "int8_ef4")),
                indexer_mode=str(getattr(self.engine, "indexer_mode", "auto")),
                host_bytes=eff_pass_host_bytes,
            )
        resolve_idx = getattr(self.engine, "resolve_indexer_mode", None)
        if callable(resolve_idx):
            eff_idx_mode = resolve_idx(pass_capacity, b_slots=eff_b_slots)
        else:
            from .engine import resolve_qsa_indexer_mode

            cfg = getattr(model, "config", None)
            eff_idx_mode = resolve_qsa_indexer_mode(
                getattr(self.engine, "indexer_mode", "bf16"),
                capacity=pass_capacity,
                b_slots=eff_b_slots,
                index_head_dim=int(getattr(cfg, "indexer_head_dim", getattr(cfg, "index_head_dim", 128))),
            )
        resolve_kv = getattr(self.engine, "resolve_kv_mode", None)
        if callable(resolve_kv):
            eff_kv_mode = resolve_kv(pass_capacity, b_slots=eff_b_slots)
        else:
            from .engine import resolve_qsa_kv_mode

            cfg = getattr(model, "config", None)
            eff_kv_mode = resolve_qsa_kv_mode(
                getattr(self.engine, "kv_mode", "auto"),
                capacity=pass_capacity,
                b_slots=eff_b_slots,
                head_dim=int(getattr(cfg, "head_dim", 256)),
            )
        shared_qsa_snaps: dict[int, QSASnapshot] | None = None
        shared_qsa_len = 0
        shared_prefix_match: PrefixMatch | None = None
        if (
            eff_b_slots >= 8
            and eff_idx_mode == "bf16"
            and self.prefix_tree is not None
            and n_docs >= 2
            and (
                self.prefix_tree.node_count > 0
                or (
                    self.prefix_disk_store is not None
                    and int(getattr(self.prefix_disk_store, "entry_count", 0)) > 0
                )
            )
            and all(len(p) >= _PREFIX_CHUNK for p in prompt_ids_list)
            and all(el >= _PREFIX_CHUNK for el in eff_prefix_lens)
        ):
            max_common_elig = min(
                min(len(p) for p in prompt_ids_list),
                min(eff_prefix_lens),
            )
            max_common_chunks = min(
                max_common_elig // _PREFIX_CHUNK,
                self._max_ram_prefix_chunks(
                    kv_mode=eff_kv_mode,
                    idx_mode=eff_idx_mode,
                    include_disk=self.prefix_disk_store is not None,
                ),
            )
            p0 = prompt_ids_list[0]
            common_chunks = 0
            for c_idx in range(max_common_chunks):
                s0 = c_idx * _PREFIX_CHUNK
                s1 = s0 + _PREFIX_CHUNK
                ref_chunk = p0[s0:s1]
                if all(p[s0:s1] == ref_chunk for p in prompt_ids_list[1:]):
                    common_chunks = c_idx + 1
                else:
                    break
            common_len = common_chunks * _PREFIX_CHUNK
            if common_len >= _PREFIX_CHUNK:
                pre_match: PrefixMatch | None = None
                cand_len_meta = 0
                if self.prefix_disk_store is not None:
                    # Probe metadata only before loading from SSD so mixed-depth batches
                    # skip redundant multi-GB disk reads when `no_deeper` fails (`fs-8vbi`).
                    common_keys: list[str] = []
                    ck = ROOT_KEY
                    for c_idx in range(common_chunks):
                        ck = chain_key(
                            ck, p0[c_idx * _PREFIX_CHUNK : (c_idx + 1) * _PREFIX_CHUNK]
                        )
                        common_keys.append(ck)
                    cand_chunks_meta = 0
                    for c_idx in range(common_chunks - 1, -1, -1):
                        if self.prefix_tree.has_snapshot(common_keys[c_idx]):
                            cand_chunks_meta = c_idx + 1
                            break
                    if cand_chunks_meta >= 1:
                        cand_len_meta = cand_chunks_meta * _PREFIX_CHUNK
                        base_key = common_keys[cand_chunks_meta - 1]
                        no_deeper_meta = True
                        for p, el in zip(prompt_ids_list, eff_prefix_lens):
                            el_chunks = min(len(p), el) // _PREFIX_CHUNK
                            if el_chunks <= cand_chunks_meta:
                                continue
                            dk = base_key
                            for d_i in range(cand_chunks_meta, el_chunks):
                                dk = chain_key(
                                    dk, p[d_i * _PREFIX_CHUNK : (d_i + 1) * _PREFIX_CHUNK]
                                )
                                if self.prefix_tree.has_snapshot(dk):
                                    no_deeper_meta = False
                                    break
                            if not no_deeper_meta:
                                break
                        if no_deeper_meta:
                            pre_match = self.prefix_tree.match(
                                p0,
                                limit=cand_len_meta,
                                needs_snapshot=True,
                                restore_deepest_snapshot_from_disk=True,
                            )
                else:
                    pre_match = self.prefix_tree.match(
                        p0, limit=common_len, needs_snapshot=True
                    )
                if (
                    pre_match is not None
                    and not pre_match.is_empty
                    and pre_match.reused_tokens >= _PREFIX_CHUNK
                    and pre_match.chunks
                    and self._matches_router_profile(pre_match.snapshot)
                    and _matches_qwen4_gdn_mode_precheck(
                        model, pre_match.snapshot, self.gdn_state_mode
                    )
                ):
                    cand_len = int(pre_match.reused_tokens)
                    cand_qsa = (
                        pre_match.chunks[-1]
                        if isinstance(pre_match.chunks[-1], dict)
                        else (
                            pre_match.snapshot.get("qsa")
                            if isinstance(pre_match.snapshot, dict)
                            else None
                        )
                    )
                    # Do not downgrade a batch if any doc has a deeper cached snapshot than cand_len.
                    if self.prefix_disk_store is not None:
                        no_deeper = cand_len == cand_len_meta
                    else:
                        no_deeper = all(
                            (
                                (el // _PREFIX_CHUNK) * _PREFIX_CHUNK <= cand_len
                                or int(
                                    self.prefix_tree.match(
                                        p,
                                        limit=(el // _PREFIX_CHUNK) * _PREFIX_CHUNK,
                                        needs_snapshot=True,
                                    ).reused_tokens
                                )
                                == cand_len
                            )
                            for p, el in zip(prompt_ids_list, eff_prefix_lens)
                        )
                    if isinstance(cand_qsa, dict) and no_deeper:
                        qsa_ok = True
                        for li, layer in enumerate(model.layers):
                            if layer.is_linear:
                                continue
                            qs = cand_qsa.get(li)
                            if (
                                not isinstance(qs, QSASnapshot)
                                or qs.kv_mode != eff_kv_mode
                                or int(qs.positions.shape[1]) != cand_len
                                or (cand_len % int(qs.compress_ratio) != 0)
                                or int(qs.pooled_keys.shape[1])
                                != (cand_len // int(qs.compress_ratio))
                            ):
                                qsa_ok = False
                                break
                        if qsa_ok:
                            shared_qsa_snaps = cand_qsa
                            shared_qsa_len = cand_len
                            shared_prefix_match = pre_match

        alloc_cap = (
            max(1, pass_capacity - shared_qsa_len)
            if shared_qsa_snaps is not None
            else pass_capacity
        )
        sparse_active, _ = self._resolve_sparse_active()
        full_layers = [
            ly for ly in getattr(model, "layers", ()) if not getattr(ly, "is_linear", True)
        ]
        pass_sparse_pool: SparseKvPagePool | None = None
        owned_sparse_pool: SparseKvPagePool | None = None
        if sparse_active and full_layers:
            if self._sparse_pool is not None:
                pass_sparse_pool = self._sparse_pool
            else:
                sa0 = getattr(full_layers[0], "self_attn", None)
                cfg = getattr(model, "config", None)
                n_kv_s = int(
                    getattr(
                        sa0,
                        "n_kv_heads",
                        getattr(sa0, "num_kv_heads", getattr(cfg, "num_key_value_heads", 2)),
                    )
                )
                hd_s = int(getattr(sa0, "head_dim", getattr(cfg, "head_dim", 256)))
                try:
                    if self.sparse_kv_budget_bytes is not None:
                        eff_sparse_budget: int | None = self.sparse_kv_budget_bytes
                    else:
                        est_gib = _resolve_resident_weight_gib_for_sparse(
                            self._resident_weight_gib, model
                        )
                        if est_gib is None:
                            if self.use_placement_sparse is True:
                                raise MemoryError(
                                    "Cannot size placement-sparse KV budget safely: resident model "
                                    "weights are unmeasurable; pass explicit sparse_kv_budget_bytes "
                                    "or resident_weight_gib"
                                )
                            eff_sparse_budget = None
                            self._record_pass_sparse_kv_stats(
                                stats,
                                {
                                    "enabled": False,
                                    "active": False,
                                    "requested": "auto",
                                    "mode": "auto",
                                    "hardware_available": True,
                                    "reason": "unmeasurable_resident_weights",
                                },
                            )
                        else:
                            est_weight_b = int(est_gib * (1 << 30))
                            eff_host_bytes = _resolve_effective_host_ram_bytes(self._host_ram_bytes)
                            eff_wired = _resolve_engine_wired_limit_bytes(self.engine, model)
                            rt_overhead_b = sparse_kv_runtime_overhead_bytes(
                                eff_host_bytes if eff_host_bytes > 0 else None
                            )
                            eff_sparse_budget = recommended_qwen4_sparse_kv_budget_bytes(
                                n_qsa_layers=len(full_layers),
                                b_slots=eff_b_slots,
                                cap=alloc_cap,
                                n_kv=n_kv_s,
                                head_dim=hd_s,
                                kv_mode=eff_kv_mode,
                                group_size=64,
                                host_ram_bytes=(eff_host_bytes if eff_host_bytes > 0 else None),
                                model_and_runtime_bytes=est_weight_b + rt_overhead_b,
                                wired_limit_bytes=eff_wired,
                            )
                    if eff_sparse_budget is not None:
                        owned_sparse_pool = SparseKvPagePool(budget_bytes=eff_sparse_budget)
                        pass_sparse_pool = owned_sparse_pool
                except MemoryError:
                    if self.use_placement_sparse != "auto":
                        raise
                    owned_sparse_pool = None
                    pass_sparse_pool = None
                    self._record_pass_sparse_kv_stats(
                        stats,
                        {
                            "enabled": False,
                            "active": False,
                            "requested": "auto",
                            "mode": "auto",
                            "hardware_available": True,
                            "reason": "insufficient_uma_headroom",
                        },
                    )
        try:
            with scoped_qsa_sparse_pool(pass_sparse_pool):
                if eff_idx_mode == "bf16":
                    cache = model.make_rolling_cache(
                        alloc_cap,
                        eff_b_slots,
                        gdn_state_mode=self.gdn_state_mode,
                        kv_mode=eff_kv_mode,
                    )
                else:
                    cache = model.make_rolling_cache(
                        alloc_cap,
                        eff_b_slots,
                        gdn_state_mode=self.gdn_state_mode,
                        kv_mode=eff_kv_mode,
                        indexer_mode=eff_idx_mode,
                        indexer_jensen_beta=getattr(self.engine, "indexer_jensen_beta", None),
                        indexer_seed=getattr(self.engine, "indexer_seed", None),
                        indexer_transient_bf16_prefill=bool(
                            getattr(self.engine, "indexer_transient_bf16_prefill", True)
                        )
                        and eff_b_slots == 1,
                    )
        except BaseException:
            if owned_sparse_pool is not None:
                owned_sparse_pool.close()
            raise
        if (
            pass_sparse_pool is not None
            and self.use_placement_sparse is True
            and not iter_qwen4_sparse_caches(cache)
        ):
            close_qwen4_sparse_cache(cache, owned_pool=owned_sparse_pool)
            raise RuntimeError(
                "use_placement_sparse=True requested for Qwen4 BatchQSAKVCache, "
                "but model.make_rolling_cache() did not construct placement-sparse QSA layers"
            )
        try:
            if trace is not None:
                trace.admit(
                    cache,
                    requested=trace.requested_slots or self.b_slots,
                    configured=self.b_slots,
                    admitted=eff_b_slots,
                    capacity=pass_capacity,
                    gdn=self.gdn_state_mode,
                    stage=phase,
                )
            if shared_qsa_snaps is not None:
                for li, (layer, layer_cache) in enumerate(zip(model.layers, cache.layers)):
                    if not layer.is_linear:
                        assert isinstance(layer_cache, BatchQSAKVCache)
                        layer_cache.attach_shared_prefix(shared_qsa_snaps[li])
            if domains is not None and (
                isinstance(domains, (str, bytes)) or len(domains) != n_docs
            ):
                raise ValueError(
                    f"domains must be a sequence matching prompt_ids_list ({n_docs})"
                )
            if clamp_to_slc_b_star is not None and not isinstance(clamp_to_slc_b_star, bool):
                raise ValueError(
                    f"clamp_to_slc_b_star must be bool or None, got {clamp_to_slc_b_star!r}"
                )
            use_dom_batch = (
                domains is not None
                and homogeneous_domain_batching is not False
                and eff_b_slots >= 2
            )
            telemetry_slc_b_star: int | None = None
            clamp_slc_b_star: int | None = None
            eff_micro_b = eff_b_slots
            if use_dom_batch:
                from fast_shared.batch_group import group_homogeneous_domain_indices

                if slc_b_star is not None:
                    if isinstance(slc_b_star, bool) or not isinstance(slc_b_star, (int, np.integer)):
                        raise ValueError(
                            f"slc_b_star must be a positive integer or None, got {slc_b_star!r}"
                        )
                    telemetry_slc_b_star = int(slc_b_star) if int(slc_b_star) >= 1 else None
                else:
                    telemetry_slc_b_star = _resolve_slc_b_star(model)
                # Decouple homogeneous domain grouping from SLC concurrency clamping (`fs-ujcn`):
                # retain `slc_b_star` in telemetry, and clamp active wave width ONLY when explicitly
                # requested via `slc_b_star=<int>` (unless overridden with `clamp_to_slc_b_star=False`)
                # or explicit `clamp_to_slc_b_star=True`.
                should_clamp_slc = (
                    (slc_b_star is not None)
                    if clamp_to_slc_b_star is None
                    else bool(clamp_to_slc_b_star)
                )
                if should_clamp_slc and telemetry_slc_b_star is not None and telemetry_slc_b_star >= 1:
                    clamp_slc_b_star = telemetry_slc_b_star
                    eff_micro_b = max(1, min(eff_b_slots, clamp_slc_b_star))
                else:
                    clamp_slc_b_star = None
                    eff_micro_b = eff_b_slots
                base_order = group_homogeneous_domain_indices(
                    domains,
                    max_micro_batch=eff_micro_b,
                    lengths=[len(p) for p in prompt_ids_list],
                    sort_by_length=True,
                )
                stats["homogeneous_domain_batching"] = True
                stats["slc_b_star"] = telemetry_slc_b_star
                stats["slc_micro_batch_cap"] = eff_micro_b
                if clamp_slc_b_star is not None and eff_micro_b < eff_b_slots:
                    stats["slc_clamp_reason"] = (
                        f"slc_b_star={clamp_slc_b_star} < admitted_b_slots={eff_b_slots}"
                    )
                else:
                    stats.setdefault("slc_clamp_reason", None)
            else:
                stats.setdefault("homogeneous_domain_batching", False)
                stats.setdefault("slc_b_star", None)
                stats.setdefault("slc_micro_batch_cap", None)
                stats.setdefault("slc_clamp_reason", None)
                if locality_order in ("token_svd", "auto") and n_docs >= 2:
                    from fast_shared.batch_locality import schedule_token_batch_locality

                    loc_seqs = self._strip_shared_token_prefix(prompt_ids_list)
                    loc_sched = schedule_token_batch_locality(
                        loc_seqs,
                        lengths=[len(p) for p in prompt_ids_list],
                        mode="rolling_envelope_tsp",
                        batch_size=eff_b_slots,
                        seed=int(seed) if (seed is not None and int(seed) >= 0) else 0,
                    )
                    base_order = list(loc_sched.order)
                    stats["locality_order"] = locality_order
                else:
                    base_order = compute_rolling_doc_order(
                        prompt_ids_list,
                        b_slots=eff_b_slots,
                        sort_by_length=sort_by_length,
                    )
            run = _ActivePass(
                phase=phase,
                cache=cache,
                capacity=pass_capacity,
                slots=[None] * eff_b_slots,
                pending=list(base_order),
                temperature=temperature,
                top_p=top_p,
                loop_abort=loop_abort,
                collect_telemetry=collect_telemetry,
            )
            results: list[GenerationItem | None] = [None] * n_docs
            used_slot_counts = [0] * eff_b_slots
            mtp_tail_checked = False
            self._active_pass = run

            can_varlen_forward = callable(getattr(model, "forward_streams_varlen", None))
            eff_ff_coalesce_max = _resolve_rolling_ff_coalesce_max(
                self._ff_coalesce_max_tokens_arg
            )
            raw_ff_budget = _resolve_rolling_ff_coalesce_budget(
                self._ff_coalesce_token_budget_arg, eff_b_slots=eff_b_slots
            )
            eff_offload_guard = _resolve_rolling_ff_offload_guard(
                self._ff_coalesce_offload_guard_arg
            )
            is_offloaded_moe, moe_e, moe_k, offload_n_hot, offload_slab = (
                _inspect_offload_expert_capacity(model)
            )
            offload_c_hot: int | None = (
                None if offload_slab is None else (offload_n_hot + offload_slab)
            )
            offload_safe_tokens: int | None = None
            offload_guarded = False
            eff_ff_coalesce_budget = raw_ff_budget
            if is_offloaded_moe and offload_slab is not None:
                offload_safe_tokens = compute_offload_safe_varlen_token_budget(
                    num_experts=moe_e,
                    top_k=moe_k,
                    n_hot=offload_n_hot,
                    slab_capacity=offload_slab,
                )
                if (
                    eff_offload_guard
                    and offload_safe_tokens is not None
                    and offload_safe_tokens < eff_ff_coalesce_budget
                ):
                    eff_ff_coalesce_budget = offload_safe_tokens
                    offload_guarded = True

            qsa_layer_caches = [
                entry for entry in cache.layers if isinstance(entry, BatchQSAKVCache)
            ]
            ring64_ff_cap: int | None = None
            for qc in qsa_layer_caches:
                if (
                    qc.has_bf16_window
                    and qc.kv_mode != "bf16"
                    and qc._hot_ring_cap > 0
                    and qc.n_hot > 0
                ):
                    safe_span = max(1, int(qc._hot_ring_cap) - int(qc.n_hot))
                    ring64_ff_cap = (
                        safe_span
                        if ring64_ff_cap is None
                        else min(ring64_ff_cap, safe_span)
                    )
            eff_step_ff_cap = eff_ff_coalesce_max
            if ring64_ff_cap is not None:
                eff_step_ff_cap = min(eff_step_ff_cap, ring64_ff_cap)
            if not can_varlen_forward:
                eff_step_ff_cap = 1

            stats["ff_coalesce_max_tokens"] = eff_step_ff_cap
            stats["ff_coalesce_token_budget"] = eff_ff_coalesce_budget
            stats["ff_coalesce_offload_guarded"] = offload_guarded
            stats["ff_coalesce_offload_c_hot"] = offload_c_hot
            stats["ff_coalesce_offload_safe_tokens"] = offload_safe_tokens

            def _harvest_slot_mid_ff(slot: _SlotState) -> bool:
                """Harvest deterministic mid-decode forced tokens into `slot.ff_q`; return True if slot finished."""
                if slot.matcher is None or not self._enable_mid_ff:
                    return False
                raw_ff = list(slot.matcher.compute_ff_tokens())
                if not raw_ff:
                    return False
                queued_before = (
                    (1 if slot.pending_input is not None else 0) + len(slot.ff_q)
                )
                free_cap = max(0, pass_capacity - (slot.next_position + queued_before))
                if qsa_layer_caches:
                    q0 = qsa_layer_caches[0]
                    qsa_free = max(
                        0, q0.cap - (q0.offsets[slot.slot_id] + queued_before)
                    )
                    free_cap = min(free_cap, qsa_free)
                ff_limit = min(slot.remaining_tokens, free_cap)
                stop_pos = None
                for j, tid in enumerate(raw_ff):
                    if int(tid) in slot.stop_ids:
                        stop_pos = j
                        break
                if stop_pos == 0:
                    slot.pending_input = None
                    slot.ff_q.clear()
                    slot.finish_reason = resolve_grammar_termination(
                        slot.matcher,
                        emitted_len=len(slot.output_ids),
                        max_tokens=len(slot.output_ids) + max(0, slot.remaining_tokens),
                        hit_eos=True,
                    )
                    slot.finished = True
                    return True
                cand = raw_ff[:stop_pos] if stop_pos is not None else raw_ff
                cand = [int(t) for t in cand[:ff_limit]]
                if not cand:
                    return False
                vsz_ff = (
                    int(getattr(self.engine.tokenizer, "vocab_size", 0) or 0) or None
                )
                if consume_tokens_non_poisoning(
                    slot.matcher, cand, allow_guard_fail_open=True, vocab_size=vsz_ff
                ):
                    accepted = cand
                else:
                    accepted = []
                    for tok_f in cand:
                        if not consume_tokens_non_poisoning(
                            slot.matcher,
                            [tok_f],
                            allow_guard_fail_open=True,
                            vocab_size=vsz_ff,
                        ):
                            break
                        accepted.append(tok_f)
                n_acc = len(accepted)
                if n_acc <= 0:
                    return False
                loop_cut = None
                if loop_abort:
                    probe_out = list(slot.output_ids)
                    for j, tid in enumerate(accepted):
                        probe_out.append(tid)
                        if _is_repeat_abort(
                            probe_out,
                            slot.matcher,
                            self.engine.tokenizer,
                        ):
                            loop_cut = j + 1
                            break
                if loop_cut is not None:
                    extra = n_acc - loop_cut
                    if extra > 0:
                        rollback_matcher_exact(slot.matcher, extra)
                    accepted = accepted[:loop_cut]
                    slot.output_ids.extend(accepted)
                    slot.remaining_tokens -= len(accepted)
                    stats["ff_tokens"] += len(accepted)
                    slot.pending_input = None
                    slot.ff_q.clear()
                    slot.finish_reason = "loop"
                    slot.finished = True
                    return True
                slot.output_ids.extend(accepted)
                slot.remaining_tokens -= len(accepted)
                stats["ff_tokens"] += len(accepted)
                if slot.matcher.is_stopped():
                    slot.pending_input = None
                    slot.ff_q.clear()
                    slot.finish_reason = resolve_grammar_termination(
                        slot.matcher,
                        emitted_len=len(slot.output_ids),
                        max_tokens=len(slot.output_ids) + max(0, slot.remaining_tokens),
                        hit_eos=False,
                    )
                    slot.finished = True
                    return True
                if slot.remaining_tokens <= 0:
                    slot.pending_input = None
                    slot.ff_q.clear()
                    slot.finish_reason = (
                        "stop" if grammar_is_clean_stop(slot.matcher) else "length"
                    )
                    slot.finished = True
                    return True
                slot.ff_q.extend(accepted)
                return False

            def _maybe_b1_handoff(cur_active: list[_SlotState]) -> bool:
                nonlocal mtp_tail_checked
                if run.pending or len(cur_active) != 1:
                    return False
                sole = cur_active[0]
                if sole.ff_q or sole.pending_input is not None or sole.finished:
                    return False
                if self._b1_handoff_fn is not None:
                    doc_idx = sole.doc_index
                    reused_tok = int(sole.prefix_reused_tokens)
                    handoff_item = self._b1_handoff_fn(self, sole.slot_id)
                    if handoff_item.cache_read_input_tokens is None:
                        handoff_item.cache_read_input_tokens = reused_tok
                    results[doc_idx] = handoff_item
                    stats["b1_handoffs"] += 1
                    return True
                if (
                    mtp_tail_checked
                    or self.speculative is False
                    or run.temperature > 0.0
                    or run.collect_telemetry
                    or sole.remaining_tokens <= 1
                ):
                    return False
                mtp_tail_checked = True
                draft_k = self.engine._resolve_mtp_draft_k(
                    has_grammar=(sole.helper is not None),
                    speculative=self.speculative,
                )
                if draft_k <= 0:
                    return False
                from .mtp import run_decode_mtp

                doc_idx = sole.doc_index
                b1_state = self.extract_b1_state(sole.slot_id)
                resolve_cascade = getattr(self.engine, "_resolve_cascade_drafter", None)
                eff_suffix_drafter, preserve_sess = (
                    resolve_cascade() if callable(resolve_cascade) else (None, False)
                )
                mtp_item = run_decode_mtp(
                    self.engine,
                    b1_state,
                    draft_k=draft_k,
                    adaptive_circuit_breaker=(
                        False
                        if getattr(self.engine, "deterministic", False)
                        else (self.speculative in (None, "auto"))
                    ),
                    ple_packed_caches=self._active_ple_packed_caches(),
                    suffix_drafter=eff_suffix_drafter,
                    preserve_session=preserve_sess,
                )
                if mtp_item.cache_read_input_tokens is None:
                    mtp_item.cache_read_input_tokens = int(b1_state.prefix_reused_tokens)
                results[doc_idx] = mtp_item
                stats["b1_handoffs"] += 1
                stats["b1_mtp_handoffs"] += 1
                return True
        except BaseException:
            if pass_sparse_pool is not None:
                close_qwen4_sparse_cache(cache, owned_pool=owned_sparse_pool)
            raise

        try:
            while True:
                # 1. Admit / refill window when threshold reached.
                free_ids = [i for i, slot in enumerate(run.slots) if slot is None]
                n_active = eff_b_slots - len(free_ids)
                can_admit_slc = (
                    not use_dom_batch
                    or clamp_slc_b_star is None
                    or n_active == 0
                    or n_active < clamp_slc_b_star
                )
                if run.pending and free_ids and can_admit_slc and (
                    n_active == 0
                    or len(free_ids) >= self.refill_min
                    or len(run.pending) <= len(free_ids)
                ):
                    take_n = min(len(free_ids), len(run.pending))
                    if use_dom_batch and domains is not None:
                        if n_active > 0:
                            from fast_shared.batch_group import pick_homogeneous_refill_docs

                            active_doms = [
                                domains[slot.doc_index]
                                for slot in run.slots
                                if slot is not None
                            ]
                            window_docs = pick_homogeneous_refill_docs(
                                run.pending,
                                active_domains=active_doms,
                                doc_domains=domains,
                                take_n=take_n,
                                slc_b_star=clamp_slc_b_star,
                            )
                            if window_docs:
                                picked_set = set(window_docs)
                                run.pending = [d for d in run.pending if d not in picked_set]
                        else:
                            wave_take = min(take_n, eff_micro_b)
                            window_docs = run.pending[:wave_take]
                            del run.pending[:wave_take]
                    else:
                        window_docs = run.pending[:take_n]
                        del run.pending[:take_n]
                    if window_docs:
                        stats["admission_order"].extend(window_docs)
                        stats["refill_windows"] += 1

                    to_prefill: list[_SlotState] = []
                    orig_prompts: dict[int, list[int]] = {}
                    slot_prefix_lens: dict[int, int] = {}
                    upfront_by_slot: dict[int, list[int]] = {}
                    schema_group_by_slot: dict[int, int | None] = {}

                    for slot_id, doc_idx in zip(free_ids[:take_n], window_docs):
                        if used_slot_counts[slot_id] > 0:
                            stats["slot_reuses"] += 1
                        used_slot_counts[slot_id] += 1

                        orig_ids = prompt_ids_list[doc_idx]
                        doc_budget = max_tokens_per_doc[doc_idx]
                        helper = (
                            per_doc_grammar.helper_for_doc(doc_idx)
                            if per_doc_grammar is not None
                            else None
                        )
                        matcher = (
                            per_doc_grammar.new_matcher_for_doc(
                                doc_idx, consume_upfront=False
                            )
                            if per_doc_grammar is not None
                            else None
                        )
                        doc_stops = stop_ids_per_doc[doc_idx]
                        rng_idx = eff_rng_indices[doc_idx]
                        eff_seed = 0 if (seed is None and det_mode) else seed
                        rng_seed = (
                            None
                            if eff_seed is None
                            else (int(eff_seed) if phase == "answer" else int(eff_seed) ^ 0x51A7)
                        )
                        slot = _SlotState(
                            slot_id=slot_id,
                            doc_index=doc_idx,
                            phase=phase,
                            next_position=0,
                            remaining_tokens=doc_budget,
                            stop_ids=doc_stops,
                            think_close_id=think_close_id,
                            helper=helper,
                            matcher=matcher,
                            rng=_make_doc_rng(rng_seed, rng_idx),
                            telemetry=[] if collect_telemetry else None,
                        )
                        run.slots[slot_id] = slot
                        if trace is not None:
                            trace.start_case(slot_id, doc_idx)

                        upfront_accepted: list[int] = []
                        if matcher is not None and per_doc_grammar is not None:
                            raw_up = per_doc_grammar.upfront_ff_for_doc(doc_idx)
                            if raw_up:
                                free_cap = max(0, pass_capacity - len(orig_ids))
                                up_limit = min(doc_budget, free_cap)
                                stop_pos = None
                                for j, tid in enumerate(raw_up):
                                    if int(tid) in doc_stops:
                                        stop_pos = j
                                        break
                                cand = (
                                    raw_up[:stop_pos]
                                    if stop_pos is not None
                                    else raw_up
                                )
                                cand = [int(t) for t in cand[:up_limit]]
                                if cand:
                                    vsz_up = int(getattr(self.engine.tokenizer, "vocab_size", 0) or 0) or None
                                    if consume_tokens_non_poisoning(
                                        matcher, cand, allow_guard_fail_open=True, vocab_size=vsz_up
                                    ):
                                        upfront_accepted = cand
                                    else:
                                        upfront_accepted = []
                                        for tok_u in cand:
                                            if not consume_tokens_non_poisoning(
                                                matcher, [tok_u], allow_guard_fail_open=True, vocab_size=vsz_up
                                            ):
                                                break
                                            upfront_accepted.append(tok_u)
                                    n_acc = len(upfront_accepted)
                                    if n_acc > 0:
                                        slot.output_ids.extend(upfront_accepted)
                                        slot.remaining_tokens -= n_acc
                                        stats["upfront_ff_tokens"] += n_acc
                                        if matcher.is_stopped():
                                            slot.finish_reason = resolve_grammar_termination(
                                                matcher,
                                                emitted_len=len(slot.output_ids),
                                                max_tokens=len(slot.output_ids) + max(0, slot.remaining_tokens),
                                                hit_eos=False,
                                            )
                                            slot.finished = True
                                        elif slot.remaining_tokens <= 0:
                                            slot.finish_reason = (
                                                "stop"
                                                if grammar_is_clean_stop(matcher)
                                                else "length"
                                            )
                                            slot.finished = True
                                elif stop_pos == 0:
                                    slot.finish_reason = resolve_grammar_termination(
                                        matcher,
                                        emitted_len=len(slot.output_ids),
                                        max_tokens=len(slot.output_ids) + max(0, slot.remaining_tokens),
                                        hit_eos=True,
                                    )
                                    slot.finished = True
                        if slot.remaining_tokens <= 0 and not slot.finished:
                            slot.finish_reason = (
                                "stop"
                                if grammar_is_clean_stop(matcher)
                                else "length"
                            )
                            slot.finished = True

                        if slot.finished:
                            self._finalize_slot(slot, results, run)
                            continue

                        to_prefill.append(slot)
                        orig_prompts[slot_id] = orig_ids
                        slot_prefix_lens[slot_id] = eff_prefix_lens[doc_idx]
                        upfront_by_slot[slot_id] = upfront_accepted
                        schema_group_by_slot[slot_id] = (
                            per_doc_grammar.schema_group_for_doc(doc_idx)
                            if per_doc_grammar is not None
                            else None
                        )

                    if to_prefill:
                        if trace is not None:
                            trace.phase = "prefill"
                        self._prefill_window(
                            to_prefill,
                            orig_prompts,
                            slot_prefix_lens,
                            upfront_by_slot,
                            schema_group_by_slot,
                            cache,
                            stats,
                            shared_prefix_match=shared_prefix_match,
                            session_id=eff_session_id,
                        )
                    if window_docs:
                        continue

                active_slots = [slot for slot in run.slots if slot is not None]
                if not active_slots:
                    break

                if trace is not None:
                    trace.phase = "decode"

                # Boundary handoff when finite batch drains to 1 live slot at an ordinary boundary.
                if _maybe_b1_handoff(active_slots):
                    break

                # 2. Decide: harvest mid-decode forced tokens for ready slots.
                any_finished = False
                for slot in active_slots:
                    if (
                        slot.finished
                        or slot.ff_q
                        or slot.pending_input is not None
                    ):
                        continue
                    if slot.matcher is not None and slot.matcher.is_stopped():
                        slot.finish_reason = resolve_grammar_termination(
                            slot.matcher,
                            emitted_len=len(slot.output_ids),
                            max_tokens=len(slot.output_ids) + max(0, slot.remaining_tokens),
                            hit_eos=False,
                        )
                        slot.finished = True
                        any_finished = True
                        continue
                    if slot.remaining_tokens <= 0:
                        slot.finish_reason = (
                            "stop"
                            if grammar_is_clean_stop(slot.matcher)
                            else "length"
                        )
                        slot.finished = True
                        any_finished = True
                        continue
                    if slot.matcher is not None and self._enable_mid_ff:
                        if _harvest_slot_mid_ff(slot):
                            any_finished = True
                            continue

                if any_finished:
                    for slot in active_slots:
                        if slot.finished:
                            self._finalize_slot(slot, results, run)
                    active_slots = [slot for slot in run.slots if slot is not None]
                    if not active_slots:
                        continue
                    if _maybe_b1_handoff(active_slots):
                        break

                # 3. Sample for slots that need a prediction (skip mixer & head if M_samp == 0).
                sample_slots = [
                    slot
                    for slot in active_slots
                    if not slot.finished
                    and not slot.ff_q
                    and slot.pending_input is None
                ]
                m_samp = len(sample_slots)
                if m_samp == 0:
                    stats["head_skips"] += 1
                elif m_samp == 1:
                    slot = sample_slots[0]
                    assert slot.last_streams is not None
                    mixed = model.hyper_connection_mixer(
                        slot.last_streams.reshape(1, 1, -1)
                    )[:, 0, :]
                    slot_la = _slot_loop_abort(slot, loop_abort)
                    picked, step_tel = self.engine._choose(
                        mixed[0],
                        slot.output_ids,
                        slot.helper,
                        slot.matcher,
                        temperature=temperature,
                        top_p=top_p,
                        rng=slot.rng,
                        telemetry=collect_telemetry,
                        loop_abort=slot_la,
                    )
                    stats["head_calls"] += 1
                    stats["sampled_tokens"] += 1
                    self._apply_sampled_token(
                        slot, picked, step_tel, loop_abort=slot_la
                    )
                else:
                    streams = mx.concatenate(
                        [s.last_streams.reshape(1, 1, -1) for s in sample_slots],  # type: ignore[union-attr]
                        axis=0,
                    )
                    mixed = model.hyper_connection_mixer(streams)[:, 0, :]
                    head_obj = model.lm_head
                    argmax_batch_fn = getattr(head_obj, "argmax_batch", None)
                    is_cold_wrapper = isinstance(head_obj, ColdLMHeadWrapper)
                    has_grammar = any(s.helper is not None for s in sample_slots)
                    batch_argmax_host: list[int] | None = None
                    batch_stats_host: list[list[float]] | None = None
                    batch_topk_stats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
                    batch_logits: Any = None
                    slot_argmax_penalized: list[bool] | None = None
                    if (
                        is_cold_wrapper
                        and callable(argmax_batch_fn)
                        and temperature == 0
                        and not collect_telemetry
                    ):
                        from . import engine as _fq4_engine

                        def _decode_penalty_seq(seq: Sequence[int]) -> str:
                            return self.engine.tokenizer.decode(list(seq))

                        slot_penalties: list[dict[int, float]] = []
                        for slot in sample_slots:
                            # Params mirror FastQwen4Engine._choose.
                            if _slot_loop_abort(slot, loop_abort):
                                slot_penalties.append(
                                    _fq4_engine.compute_loop_breaker_penalties(
                                        slot.output_ids,
                                        window=96,
                                        min_prior_hits=5 if slot.helper is not None else 4,
                                        stop_token_ids=self.engine.stop_ids,
                                        decode_fn=_decode_penalty_seq,
                                    )
                                )
                            else:
                                slot_penalties.append({})

                        unpen_rows = [r for r, p in enumerate(slot_penalties) if not p]
                        pen_rows = [r for r, p in enumerate(slot_penalties) if p]
                        batch_argmax_host = [-1] * m_samp
                        slot_argmax_penalized = [False] * m_samp
                        slot_logits_cold: list[mx.array | None] = [None] * m_samp
                        dense_fallback_rows: list[int] = []

                        if unpen_rows:
                            unpen_mixed = (
                                mixed
                                if len(unpen_rows) == m_samp
                                else mixed[mx.array(unpen_rows, dtype=mx.int32)]
                            )
                            unpen_argmax_mx = argmax_batch_fn(unpen_mixed)
                            mx.eval(unpen_argmax_mx)  # guard: allow-eval
                            raw_unpen = unpen_argmax_mx.tolist()
                            if not isinstance(raw_unpen, list) or len(raw_unpen) != len(unpen_rows):
                                raise ValueError(
                                    f"lm_head.argmax_batch returned incompatible result length for "
                                    f"m_samp={len(unpen_rows)}: {raw_unpen!r}"
                                )
                            for r, v in zip(unpen_rows, raw_unpen):
                                batch_argmax_host[r] = int(v)

                        if pen_rows:
                            for r in pen_rows:
                                fast_pen_idx: int | None = None
                                if model.sample_indices is None:
                                    fast_pen_idx = _try_cold_loop_breaker_argmax_1d(
                                        head_obj,
                                        mixed[r],
                                        slot_penalties[r],
                                        self.engine.old_to_new,
                                    )
                                if fast_pen_idx is not None:
                                    batch_argmax_host[r] = fast_pen_idx
                                    slot_argmax_penalized[r] = True
                                else:
                                    dense_fallback_rows.append(r)

                        if has_grammar:
                            eng_n2o = self.engine.new_to_old
                            n_eng_vocab = len(eng_n2o)
                            cold_cand_cap = _resolve_cold_active_candidate_cap(head_obj)
                            dense_set = set(dense_fallback_rows)
                            for r, slot in enumerate(sample_slots):
                                if slot.helper is None or r in dense_set:
                                    continue
                                t_star = batch_argmax_host[r]
                                rejected = False
                                if (
                                    t_star < 0
                                    or t_star >= n_eng_vocab
                                    or slot.matcher is None
                                ):
                                    rejected = True
                                else:
                                    orig_id = int(eng_n2o[t_star])
                                    helper_n2o = getattr(slot.helper, "new_to_old", None)
                                    if helper_n2o is not None and (
                                        t_star >= len(helper_n2o)
                                        or int(helper_n2o[t_star]) != orig_id
                                    ):
                                        rejected = True
                                    else:
                                        ltok_vsz = (
                                            int(
                                                getattr(
                                                    getattr(slot.helper, "ltok", None),
                                                    "vocab_size",
                                                    0,
                                                )
                                                or 0
                                            )
                                            or None
                                        )
                                        if not validate_token_non_poisoning(
                                            slot.matcher, orig_id, vocab_size=ltok_vsz
                                        ):
                                            rejected = True
                                if rejected:
                                    if (
                                        isinstance(slot.helper, GrammarHelper)
                                        and slot.matcher is not None
                                        and cold_cand_cap > 0
                                    ):
                                        # Defer to `_choose` `O(|C|)` `active_candidate_logits_cold`
                                        # instead of scanning the full cold LM head (`fs-vrew`).
                                        batch_argmax_host[r] = -1
                                        slot_logits_cold[r] = None
                                    else:
                                        dense_fallback_rows.append(r)
                                        dense_set.add(r)

                        if dense_fallback_rows:
                            dense_fallback_rows.sort()
                            if len(dense_fallback_rows) == m_samp:
                                batch_logits = head_obj(mixed)
                                batch_argmax_host = None
                                slot_argmax_penalized = None
                            else:
                                pen_row_set = set(pen_rows)
                                n_eng_vocab = len(self.engine.new_to_old)
                                fb_logits = head_obj(
                                    mixed[mx.array(dense_fallback_rows, dtype=mx.int32)]
                                )
                                fb_argmax_mx = mx.where(
                                    mx.any(mx.isnan(fb_logits), axis=-1),
                                    -1,
                                    mx.argmax(fb_logits, axis=-1).astype(mx.int32),
                                )
                                mx.eval(fb_argmax_mx)  # guard: allow-eval
                                for j, (r, v) in enumerate(
                                    zip(dense_fallback_rows, fb_argmax_mx.tolist())
                                ):
                                    vi = int(v)
                                    orig_t_star = batch_argmax_host[r]
                                    if sample_slots[r].helper is not None and r not in pen_row_set:
                                        batch_argmax_host[r] = (
                                            vi
                                            if (0 <= vi < n_eng_vocab and vi != orig_t_star)
                                            else -1
                                        )
                                    else:
                                        batch_argmax_host[r] = (
                                            vi if (0 <= vi < n_eng_vocab) else -1
                                        )
                                    slot_logits_cold[r] = fb_logits[j]
                                    slot_argmax_penalized[r] = False
                                batch_logits = slot_logits_cold
                    else:
                        has_active_penalty = False
                        if (
                            has_grammar
                            and callable(argmax_batch_fn)
                            and temperature == 0
                            and not collect_telemetry
                        ):
                            from . import engine as _fq4_engine

                            def _decode_penalty_seq(seq: Sequence[int]) -> str:
                                return self.engine.tokenizer.decode(list(seq))

                            for slot in sample_slots:
                                # Params mirror FastQwen4Engine._choose (engine.py:1976-1986).
                                if _slot_loop_abort(slot, loop_abort) and _fq4_engine.compute_loop_breaker_penalties(
                                    slot.output_ids,
                                    window=96,
                                    min_prior_hits=5 if slot.helper is not None else 4,
                                    stop_token_ids=self.engine.stop_ids,
                                    decode_fn=_decode_penalty_seq,
                                ):
                                    has_active_penalty = True
                                    break
                        use_cold_batch_argmax = (
                            callable(argmax_batch_fn)
                            and temperature == 0
                            and not collect_telemetry
                            and not has_active_penalty
                        )
                        if use_cold_batch_argmax:
                            batch_argmax_mx = argmax_batch_fn(mixed)
                            mx.eval(batch_argmax_mx)  # guard: allow-eval
                            raw_argmax = batch_argmax_mx.tolist()
                            if not isinstance(raw_argmax, list) or len(raw_argmax) != m_samp:
                                raise ValueError(
                                    f"lm_head.argmax_batch returned incompatible result length for "
                                    f"m_samp={m_samp}: {raw_argmax!r}"
                                )
                            batch_argmax_host = [int(v) for v in raw_argmax]
                            if has_grammar:
                                # Speculative top-1 fast path (matches unconstrained argmax_batch and
                                # dynamic rolling-batch contracts): (1) partial weight/scale NaNs with
                                # finite input sort last in BitWoven argmax_batch instead of forcing
                                # any(isnan) -> -1; (2) partial rejection (0 < R < m_samp) re-scores R
                                # rows, so exact BF16 contraction ties may differ from the m_samp batch.
                                eng_n2o = self.engine.new_to_old
                                n_eng_vocab = len(eng_n2o)
                                rejected_rows: list[int] = []
                                for r, slot in enumerate(sample_slots):
                                    if slot.helper is None:
                                        continue
                                    t_star = batch_argmax_host[r]
                                    if (
                                        t_star < 0
                                        or t_star >= n_eng_vocab
                                        or slot.matcher is None
                                    ):
                                        rejected_rows.append(r)
                                        continue
                                    orig_id = int(eng_n2o[t_star])
                                    helper_n2o = getattr(slot.helper, "new_to_old", None)
                                    if helper_n2o is not None and (
                                        t_star >= len(helper_n2o)
                                        or int(helper_n2o[t_star]) != orig_id
                                    ):
                                        rejected_rows.append(r)
                                        continue
                                    ltok_vsz = (
                                        int(
                                            getattr(
                                                getattr(slot.helper, "ltok", None),
                                                "vocab_size",
                                                0,
                                            )
                                            or 0
                                        )
                                        or None
                                    )
                                    if not validate_token_non_poisoning(
                                        slot.matcher, orig_id, vocab_size=ltok_vsz
                                    ):
                                        rejected_rows.append(r)
                                if rejected_rows:
                                    if len(rejected_rows) == m_samp:
                                        batch_logits = model.lm_head(mixed)
                                    else:
                                        rej_logits = model.lm_head(
                                            mixed[mx.array(rejected_rows, dtype=mx.int32)]
                                        )
                                        rej_argmax_mx = mx.where(
                                            mx.any(mx.isnan(rej_logits), axis=-1),
                                            -1,
                                            mx.argmax(rej_logits, axis=-1).astype(mx.int32),
                                        )
                                        mx.eval(rej_argmax_mx)  # guard: allow-eval
                                        slot_logits: list[mx.array | None] = [None] * m_samp
                                        for j, (r, v) in enumerate(
                                            zip(rejected_rows, rej_argmax_mx.tolist())
                                        ):
                                            vi = int(v)
                                            orig_t_star = batch_argmax_host[r]
                                            # Clear vi == orig_t_star to skip a redundant validate_tokens
                                            # call in pick_valid_token for the already-rejected winner.
                                            batch_argmax_host[r] = (
                                                vi
                                                if (0 <= vi < n_eng_vocab and vi != orig_t_star)
                                                else -1
                                            )
                                            slot_logits[r] = rej_logits[j]
                                        batch_logits = slot_logits
                        else:
                            batch_logits = model.lm_head(mixed)
                    stats["head_calls"] += 1
                    stats["sampled_tokens"] += m_samp
                    if batch_logits is None or isinstance(batch_logits, list):
                        pass
                    elif collect_telemetry:
                        tile_idxs = []
                        tile_stats = []
                        for r, slot in enumerate(sample_slots):
                            allowed = (
                                slot.helper.active_valid_mask(slot.matcher)
                                if slot.helper is not None
                                else None
                            )
                            mask = mx.array(allowed) if allowed is not None else None
                            idx_r, summary_r = _logit_tile(
                                batch_logits[r], 0, True, mask
                            )
                            st_r = mx.stack(
                                (
                                    summary_r[2],
                                    summary_r[3],
                                    summary_r[0] - summary_r[1],
                                    summary_r[4],
                                )
                            )
                            st_r = mx.where(
                                idx_r < 0, mx.full_like(st_r, mx.nan), st_r
                            )
                            tile_idxs.append(idx_r)
                            tile_stats.append(st_r)
                        idx_all = mx.stack(tile_idxs)
                        stats_all = mx.stack(tile_stats)
                        mx.eval(idx_all, stats_all)  # guard: allow-eval
                        batch_argmax_host = [int(v) for v in idx_all.tolist()]
                        batch_stats_host = stats_all.tolist()
                    elif temperature == 0:
                        batch_argmax_mx = mx.where(
                            mx.any(mx.isnan(batch_logits), axis=-1),
                            -1,
                            mx.argmax(batch_logits, axis=-1).astype(mx.int32),
                        )
                        mx.eval(batch_argmax_mx)  # guard: allow-eval
                        batch_argmax_host = [int(v) for v in batch_argmax_mx.tolist()]
                    elif top_p < 1.0:
                        batch_topk_stats = gather_topk_stats_mlx(
                            batch_logits,
                            temperature=temperature,
                            top_k=128,
                        )
                    for r, slot in enumerate(sample_slots):
                        row_topk = (
                            None
                            if batch_topk_stats is None
                            else (
                                batch_topk_stats[0][r],
                                batch_topk_stats[1][r],
                                float(batch_topk_stats[2][r]),
                            )
                        )
                        slot_la = _slot_loop_abort(slot, loop_abort)
                        choose_kw: dict[str, Any] = {
                            "temperature": temperature,
                            "top_p": top_p,
                            "rng": slot.rng,
                            "telemetry": collect_telemetry,
                            "loop_abort": slot_la,
                            "scored_logits": (
                                None if batch_logits is None else batch_logits[r]
                            ),
                            "scored_argmax": (
                                None
                                if batch_argmax_host is None
                                else batch_argmax_host[r]
                            ),
                            "scored_stats": (
                                None
                                if batch_stats_host is None
                                else batch_stats_host[r]
                            ),
                        }
                        if row_topk is not None:
                            choose_kw["scored_topk"] = row_topk
                        if slot_argmax_penalized is not None and slot_argmax_penalized[r]:
                            choose_kw["scored_argmax_penalized"] = True
                        picked, step_tel = self.engine._choose(
                            mixed[r],
                            slot.output_ids,
                            slot.helper,
                            slot.matcher,
                            **choose_kw,
                        )
                        self._apply_sampled_token(
                            slot, picked, step_tel, loop_abort=slot_la
                        )

                # 3.5 Post-sample mid_ff harvest when steady-state coalescing is active so
                # `[picked] + mid_ff` coalesce into one unified varlen weight sweep (fs-kcef).
                if eff_step_ff_cap > 1:
                    for slot in sample_slots:
                        if (
                            not slot.finished
                            and slot.pending_input is not None
                            and not slot.ff_q
                            and slot.matcher is not None
                            and self._enable_mid_ff
                        ):
                            _harvest_slot_mid_ff(slot)

                for slot in sample_slots:
                    if slot.finished:
                        self._finalize_slot(slot, results, run)

                active_slots = [slot for slot in run.slots if slot is not None]
                if not active_slots:
                    continue

                # 4. Legacy tail drain (`exact=False`): active whenever steady-state coalescing
                # cannot coalesce (`eff_step_ff_cap <= 1`, including `ring64_ff_cap == 1` or
                # models without `forward_streams_varlen`).
                if (
                    not run.pending
                    and 0 < len(active_slots) <= self.tail_ff_max_b
                    and self.max_ff_drain > 1
                    and eff_step_ff_cap <= 1
                ):
                    drain_slots = [s for s in active_slots if len(s.ff_q) >= 3]
                    if drain_slots:
                        ks = [
                            min(self.max_ff_drain, len(s.ff_q) - 1)
                            for s in drain_slots
                        ]
                        max_k = max(ks)
                        toks_np = np.zeros((len(drain_slots), max_k), dtype=np.int32)
                        for r, (s, k) in enumerate(zip(drain_slots, ks)):
                            q_list = list(s.ff_q)
                            toks_np[r, :k] = q_list[:k]
                        s_ids = tuple(s.slot_id for s in drain_slots)
                        v_lens = tuple(ks) if any(k != max_k for k in ks) else None
                        if trace is not None:
                            trace.draining = True
                        try:
                            wave_mapped = bool(self._ensure_sparse_wave(cache, s_ids, ks))
                            if wave_mapped and self._forward_streams_accepts_sparse_already_mapped(
                                model
                            ):
                                ple_caches = self._active_ple_packed_caches()
                                out = model.forward_streams(
                                    mx.array(toks_np, dtype=mx.int32),
                                    cache,
                                    host_token_ids=toks_np,
                                    ple_packed_caches=ple_caches,
                                    slot_ids=s_ids,
                                    valid_lengths=v_lens,
                                    exact=False,
                                    sparse_already_mapped=True,
                                )
                            else:
                                ple_caches = self._active_ple_packed_caches()
                                out = model.forward_streams(
                                    mx.array(toks_np, dtype=mx.int32),
                                    cache,
                                    host_token_ids=toks_np,
                                    ple_packed_caches=ple_caches,
                                    slot_ids=s_ids,
                                    valid_lengths=v_lens,
                                    exact=False,
                                )
                        finally:
                            if trace is not None:
                                trace.draining = False
                        stats["tail_drains"] += 1
                        stats["tail_drained_tokens"] += sum(ks)
                        for r, (s, k) in enumerate(zip(drain_slots, ks)):
                            drained = [s.ff_q.popleft() for _ in range(k)]
                            s.context_ids.extend(drained)
                            s.next_position += k
                            s.last_streams = out[r, k - 1 : k, :]

                # 5. Advance active slots: unified zero-pad packed-varlen coalescing when any slot
                # has > 1 queued token (`[pending_input] + ff_q`) and budget allows, else T=1 `forward_streams`.
                adv_slots: list[_SlotState] = [
                    slot
                    for slot in active_slots
                    if slot.pending_input is not None or slot.ff_q
                ]
                if adv_slots:
                    step_ff_cap = eff_step_ff_cap
                    step_lens: list[int] = []
                    max_step_len = 1
                    for slot in adv_slots:
                        q_len = (
                            (1 if slot.pending_input is not None else 0)
                            + len(slot.ff_q)
                        )
                        rem_cap = pass_capacity - slot.next_position
                        if qsa_layer_caches:
                            q0 = qsa_layer_caches[0]
                            rem_cap = min(rem_cap, q0.cap - q0.offsets[slot.slot_id])
                        if rem_cap < 1:
                            raise ValueError(
                                f"Slot {slot.slot_id} decode length exceeds Cap={pass_capacity}"
                            )
                        take_r = min(q_len, step_ff_cap, rem_cap)
                        step_lens.append(take_r)
                        if take_r > max_step_len:
                            max_step_len = take_r

                    if max_step_len > 1:
                        tot_tok = sum(step_lens)
                        if tot_tok > eff_ff_coalesce_budget:
                            b_act_cur = len(step_lens)
                            while tot_tok > eff_ff_coalesce_budget:
                                best_r = -1
                                best_l = 1
                                for r_i in range(b_act_cur):
                                    if step_lens[r_i] > best_l:
                                        best_l = step_lens[r_i]
                                        best_r = r_i
                                if best_r < 0:
                                    break
                                step_lens[best_r] -= 1
                                tot_tok -= 1
                            max_step_len = max(step_lens)

                    s_ids = tuple(s.slot_id for s in adv_slots)
                    if max_step_len == 1:
                        adv_toks: list[int] = []
                        adv_from_ff: list[bool] = []
                        for slot in adv_slots:
                            if slot.pending_input is not None:
                                adv_toks.append(slot.pending_input)
                                adv_from_ff.append(False)
                            else:
                                adv_toks.append(slot.ff_q[0])
                                adv_from_ff.append(True)
                        toks_np = np.asarray([[t] for t in adv_toks], dtype=np.int32)
                        wave_mapped = bool(self._ensure_sparse_wave(cache, s_ids, 1))
                        if wave_mapped and self._forward_streams_accepts_sparse_already_mapped(
                            model
                        ):
                            ple_caches = self._active_ple_packed_caches()
                            out = model.forward_streams(
                                mx.array(toks_np, dtype=mx.int32),
                                cache,
                                host_token_ids=toks_np,
                                ple_packed_caches=ple_caches,
                                slot_ids=s_ids,
                                exact=True,
                                sparse_already_mapped=True,
                            )
                        else:
                            ple_caches = self._active_ple_packed_caches()
                            out = model.forward_streams(
                                mx.array(toks_np, dtype=mx.int32),
                                cache,
                                host_token_ids=toks_np,
                                ple_packed_caches=ple_caches,
                                slot_ids=s_ids,
                                exact=True,
                            )
                        if mx.default_device() == mx.gpu:
                            mx.async_eval(out)
                        stats["decode_waves"] += 1
                        stats["decode_slot_steps"] += len(adv_slots)
                        for r, (s, tok, from_ff) in enumerate(
                            zip(adv_slots, adv_toks, adv_from_ff)
                        ):
                            if from_ff:
                                s.ff_q.popleft()
                            else:
                                s.pending_input = None
                            s.context_ids.append(tok)
                            s.next_position += 1
                            s.last_streams = out[r, 0:1, :]
                    else:
                        flat_toks: list[int] = []
                        per_slot_chunks: list[list[int]] = []
                        per_slot_had_pending: list[bool] = []
                        per_slot_ff_pops: list[int] = []
                        for slot, lr in zip(adv_slots, step_lens):
                            chunk: list[int] = []
                            had_pending = slot.pending_input is not None
                            if had_pending:
                                assert slot.pending_input is not None
                                chunk.append(slot.pending_input)
                            need_ff = lr - len(chunk)
                            if need_ff > 0:
                                chunk.extend(itertools.islice(slot.ff_q, need_ff))
                            per_slot_chunks.append(chunk)
                            per_slot_had_pending.append(had_pending)
                            per_slot_ff_pops.append(need_ff)
                            flat_toks.extend(chunk)
                        flat_np = np.asarray(flat_toks, dtype=np.int32)
                        wave_mapped = bool(
                            self._ensure_sparse_wave(cache, s_ids, step_lens)
                        )
                        ple_caches = self._active_ple_packed_caches()
                        out_varlen = model.forward_streams_varlen(
                            mx.array(flat_np, dtype=mx.int32),
                            cache,
                            slot_ids=s_ids,
                            step_lens=step_lens,
                            host_token_ids=flat_np,
                            ple_packed_caches=ple_caches,
                            exact=True,
                            sparse_already_mapped=wave_mapped,
                        )
                        if mx.default_device() == mx.gpu:
                            mx.async_eval(out_varlen)
                        stats["decode_waves"] += 1
                        stats["decode_slot_steps"] += len(adv_slots)
                        stats["ff_coalesced_steps"] += 1
                        stats["ff_coalesced_tokens"] += len(flat_toks) - len(adv_slots)
                        for r, (s, chunk, lr, had_pending, n_ff_pop) in enumerate(
                            zip(
                                adv_slots,
                                per_slot_chunks,
                                step_lens,
                                per_slot_had_pending,
                                per_slot_ff_pops,
                            )
                        ):
                            if had_pending:
                                s.pending_input = None
                            for _ in range(n_ff_pop):
                                s.ff_q.popleft()
                            s.context_ids.extend(chunk)
                            s.next_position += lr
                            s.last_streams = out_varlen[r : r + 1, :]

                if self._after_wave_hook is not None:
                    self._after_wave_hook(self)
        finally:
            run.disk_match_cache.clear()
            run.disk_match_bytes.clear()
            self._active_pass = None
            if pass_sparse_pool is not None:
                try:
                    if iter_qwen4_sparse_caches(cache):
                        pass_sparse_stats = collect_qwen4_sparse_kv_stats(
                            cache, pass_sparse_pool, mode=self.use_placement_sparse
                        )
                        self._record_pass_sparse_kv_stats(stats, pass_sparse_stats)
                finally:
                    close_qwen4_sparse_cache(cache, owned_pool=owned_sparse_pool)
            reclaimer = getattr(self.engine, "_wave_reclaimer", None)
            if reclaimer is not None:
                reclaimer.reclaim(
                    batch_w=1,
                    n_docs=1,
                    clear_mlx_on_small_batch=False,
                    mx_mod=mx,
                )

        return [item for item in results if item is not None]

    def _apply_sampled_token(
        self,
        slot: _SlotState,
        picked: int,
        step_tel: dict[str, float] | list[float] | None,
        *,
        loop_abort: bool,
    ) -> None:
        if picked < 0:
            slot.finish_reason = "invalid_logits"
            slot.finished = True
            return
        vsz_s = int(getattr(self.engine.tokenizer, "vocab_size", 0) or 0) or None
        if slot.matcher is not None and not validate_token_non_poisoning(
            slot.matcher, picked, vocab_size=vsz_s
        ):
            slot.finish_reason = "no_valid_token"
            slot.finished = True
            return
        if picked in slot.stop_ids:
            if slot.phase == "think" and picked == slot.think_close_id:
                slot.finish_reason = "think_close"
            else:
                slot.finish_reason = resolve_grammar_termination(
                    slot.matcher,
                    emitted_len=len(slot.output_ids),
                    max_tokens=len(slot.output_ids) + max(0, slot.remaining_tokens),
                    hit_eos=True,
                )
            slot.finished = True
            return
        if slot.matcher is not None and not consume_tokens_non_poisoning(
            slot.matcher, [picked], allow_guard_fail_open=True, vocab_size=vsz_s
        ):
            slot.finish_reason = "no_valid_token"
            slot.finished = True
            return
        slot.output_ids.append(picked)
        slot.remaining_tokens -= 1
        if slot.telemetry is not None and step_tel is not None:
            slot.telemetry.append(step_tel)
        if loop_abort and _is_repeat_abort(
            slot.output_ids, slot.matcher, self.engine.tokenizer
        ):
            slot.finish_reason = "loop"
            slot.finished = True
            return
        if slot.matcher is not None and slot.matcher.is_stopped():
            slot.finish_reason = resolve_grammar_termination(
                slot.matcher,
                emitted_len=len(slot.output_ids),
                max_tokens=len(slot.output_ids) + max(0, slot.remaining_tokens),
                hit_eos=False,
            )
            slot.finished = True
            return
        if slot.remaining_tokens <= 0:
            slot.finish_reason = (
                "stop"
                if grammar_is_clean_stop(slot.matcher)
                else "length"
            )
            slot.finished = True
            return
        slot.pending_input = picked

    def generate_batch(
        self,
        prompts: Sequence[str | Sequence[int]],
        *,
        max_tokens: int = 512,
        json_schema: str | dict | None = None,
        json_schemas: Sequence[str | dict | None] | None = None,
        whitespace_flexible: bool | None = None,
        max_whitespace_run: int | None = None,
        unordered_object_keys: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        use_chat_template: bool = False,
        enable_thinking: bool | None = None,
        thinking_budget_tokens: int | None = None,
        answer_max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
        collect_telemetry: bool = False,
        loop_abort: bool = True,
        ignore_eos: bool = False,
        domains: Sequence[str | None] | None = None,
        homogeneous_domain_batching: bool | Literal["auto"] = "auto",
        slc_b_star: int | None = None,
        clamp_to_slc_b_star: bool | None = None,
        session_id: str | None = None,
        sort_by_length: bool = True,
        locality_order: Literal["off", "token_svd", "auto"] = "off",
    ) -> GenerationBatchResult:
        """Generate a finite batch of prompts with continuous slot refill, in input order."""
        if not isinstance(unordered_object_keys, bool):
            raise ValueError(f"unordered_object_keys must be a bool, got {unordered_object_keys!r}")
        self._validate_locality_args(sort_by_length, locality_order)
        max_tok = _validate_nonneg_int(max_tokens, "max_tokens")
        if (
            not np.isfinite(temperature)
            or float(temperature) < 0.0
            or not (0.0 < float(top_p) <= 1.0)
        ):
            raise ValueError("Invalid sampling parameters")
        eff_temp = float(temperature)
        eff_top_p = float(top_p)
        think_budget = (
            None
            if thinking_budget_tokens is None
            else _validate_nonneg_int(thinking_budget_tokens, "thinking_budget_tokens")
        )
        ans_max = (
            None
            if answer_max_tokens is None
            else _validate_nonneg_int(answer_max_tokens, "answer_max_tokens")
        )
        if enable_thinking is not None or reasoning_effort is not None:
            Qwen4ChatEncoder.normalize_thinking_controls(
                enable_thinking=enable_thinking, reasoning_effort=reasoning_effort
            )

        n_docs = len(prompts)
        if homogeneous_domain_batching not in (True, False, "auto") or (
            isinstance(homogeneous_domain_batching, int)
            and not isinstance(homogeneous_domain_batching, bool)
        ):
            raise ValueError(
                f"homogeneous_domain_batching must be bool or 'auto', got {homogeneous_domain_batching!r}"
            )
        if clamp_to_slc_b_star is not None and not isinstance(clamp_to_slc_b_star, bool):
            raise ValueError(
                f"clamp_to_slc_b_star must be bool or None, got {clamp_to_slc_b_star!r}"
            )
        validated_slc_b_star: int | None = None
        if slc_b_star is not None:
            if (
                isinstance(slc_b_star, bool)
                or not isinstance(slc_b_star, (int, np.integer))
                or int(slc_b_star) < 1
            ):
                raise ValueError(
                    f"slc_b_star must be a positive integer or None, got {slc_b_star!r}"
                )
            validated_slc_b_star = int(slc_b_star)
        if domains is not None:
            if isinstance(domains, (str, bytes)):
                raise ValueError(
                    "domains must be a sequence of domain labels, not a bare string/bytes"
                )
            if len(domains) != n_docs:
                raise ValueError(
                    f"domains length ({len(domains)}) must match prompts ({n_docs})"
                )
            resolved_domains: list[str | None] | None = list(domains)
        else:
            resolved_domains = None
        if json_schemas is not None:
            if len(json_schemas) != n_docs:
                raise ValueError(
                    f"json_schemas length ({len(json_schemas)}) must match prompts ({n_docs})"
                )
            resolved_schemas = list(json_schemas)
        else:
            resolved_schemas = [json_schema] * n_docs

        stats: dict[str, Any] = {
            "b_slots": self.b_slots,
            "gdn_state_mode": self.gdn_state_mode,
            "n_docs": n_docs,
            "admission_order": [],
            "refill_windows": 0,
            "slot_reuses": 0,
            "prefill_waves": 0,
            "decode_waves": 0,
            "decode_slot_steps": 0,
            "head_calls": 0,
            "head_skips": 0,
            "sampled_tokens": 0,
            "upfront_ff_tokens": 0,
            "ff_tokens": 0,
            "tail_drains": 0,
            "tail_drained_tokens": 0,
            "ff_coalesced_steps": 0,
            "ff_coalesced_tokens": 0,
            "ff_coalesce_max_tokens": _resolve_rolling_ff_coalesce_max(
                self._ff_coalesce_max_tokens_arg
            ),
            "ff_coalesce_token_budget": _resolve_rolling_ff_coalesce_budget(
                self._ff_coalesce_token_budget_arg, eff_b_slots=self.b_slots
            ),
            "ff_coalesce_offload_guarded": False,
            "ff_coalesce_offload_c_hot": None,
            "ff_coalesce_offload_safe_tokens": None,
            "prefix_hits": 0,
            "prefix_misses": 0,
            "prefix_cache_hit": False,
            "prefix_reused_tokens": 0,
            "prefix_published": 0,
            "prefix_publish_rejected": 0,
            "disk_oversize_skips": 0,
            "disk_headroom_skips": 0,
            "thinking_passes": 0,
            "b1_handoffs": 0,
            "b1_mtp_handoffs": 0,
            "homogeneous_domain_batching": False,
            "slc_b_star": None,
            "slc_micro_batch_cap": None,
            "slc_clamp_reason": None,
        }
        if n_docs == 0:
            stats["ple_cache"] = self.ple_cache_stats()
            return GenerationBatchResult(items=[], stats=stats)

        with self.engine._lock, self._batch_preexisting_scope():
            if self.engine._closed:
                raise RuntimeError("Qwen4 engine is closed")

            tok = self.engine.tokenizer
            model = self.engine.model
            max_pos = int(model.config.max_position_embeddings)
            cap_limit = (
                max_pos if self.capacity is None else min(self.capacity, max_pos)
            )

            explicit_disable = (enable_thinking is False) or (
                reasoning_effort == "off"
            )
            pos_budget = think_budget is not None and think_budget > 0
            think_enabled = [
                (
                    (enable_thinking is True and pos_budget)
                    if schema is not None
                    else (pos_budget and not explicit_disable)
                )
                for schema in resolved_schemas
            ]
            any_thinking = any(think_enabled)

            think_open_ids: list[int] = []
            think_close_ids: list[int] = []
            think_close_id: int | None = None
            if any_thinking:
                think_open_ids = list(tok.encode(THINK_O, allow_special=True))
                think_close_ids = list(tok.encode(THINK_C, allow_special=True))
                if not think_open_ids or len(think_close_ids) != 1:
                    raise ValueError(
                        "Tokenizer must encode <think> and </think> as valid control IDs"
                    )
                think_close_id = int(think_close_ids[0])

            encoded_prompts = self._encode_prompts(
                prompts,
                use_chat_template=use_chat_template,
                think_enabled=think_enabled,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                preserve_thinking=preserve_thinking,
                think_open_ids=think_open_ids,
            )

            # Validate ALL prompt + generation budgets upfront before mutating any slot.
            ans_budget_for_thinking = max_tok if ans_max is None else ans_max
            for idx, (p_ids, does_think) in enumerate(
                zip(encoded_prompts, think_enabled)
            ):
                if does_think:
                    assert think_budget is not None
                    p1_need = len(p_ids) + think_budget + len(think_close_ids)
                    p2_min_need = (
                        len(p_ids) + len(think_close_ids) + ans_budget_for_thinking
                    )
                    if p1_need > cap_limit or p2_min_need > cap_limit:
                        raise ValueError(
                            f"Prompt {idx} thinking/answer budget exceeds capacity ({cap_limit})"
                        )
                else:
                    need = len(p_ids) + max_tok
                    if need > cap_limit:
                        raise ValueError(
                            f"Prompt {idx} length + max_tokens ({need}) exceeds capacity ({cap_limit})"
                        )

            if not any_thinking:
                t_pass0 = time.perf_counter()
                has_any_schema = any(s is not None for s in resolved_schemas)
                grammar_kw: dict[str, Any] = {
                    "whitespace_flexible": whitespace_flexible,
                    "unordered_object_keys": unordered_object_keys,
                }
                if max_whitespace_run is not None:
                    grammar_kw["max_whitespace_run"] = int(max_whitespace_run)
                get_gcache = getattr(self.engine, "_get_grammar_cache", None)
                if callable(get_gcache):
                    grammar_kw["grammar_cache"] = get_gcache()
                per_doc_grammar = (
                    PerDocGrammarHelper.from_schemas(
                        tok,
                        resolved_schemas,
                        self.engine.new_to_old,
                        **grammar_kw,
                    )
                    if has_any_schema
                    else None
                )
                stop_ids_per_doc = [
                    (
                        frozenset((per_doc_grammar.helper_for_doc(i).eos_token_id,))  # type: ignore[union-attr]
                        if (
                            per_doc_grammar is not None
                            and per_doc_grammar.helper_for_doc(i) is not None
                        )
                        else (frozenset() if ignore_eos else self.engine.stop_ids)
                    )
                    for i in range(n_docs)
                ]
                eff_loop_abort = bool(loop_abort and not (ignore_eos and not has_any_schema))
                pass_cap = max(
                    max(len(p) + max_tok for p in encoded_prompts),
                    1,
                )
                items = self._run_pass(
                    encoded_prompts,
                    [max_tok] * n_docs,
                    phase="answer",
                    per_doc_grammar=per_doc_grammar,
                    stop_ids_per_doc=stop_ids_per_doc,
                    think_close_id=None,
                    temperature=eff_temp,
                    top_p=eff_top_p,
                    seed=seed,
                    collect_telemetry=collect_telemetry,
                    loop_abort=eff_loop_abort,
                    pass_capacity=pass_cap,
                    stats=stats,
                    domains=resolved_domains,
                    homogeneous_domain_batching=homogeneous_domain_batching,
                    slc_b_star=validated_slc_b_star,
                    clamp_to_slc_b_star=clamp_to_slc_b_star,
                    session_id=(session_id if n_docs == 1 else None),
                    sort_by_length=sort_by_length,
                    locality_order=locality_order,
                )
                for idx, (it, spec) in enumerate(zip(items, resolved_schemas)):
                    it.prompt_tokens = len(encoded_prompts[idx])
                    it.answer_tokens = len(it.token_ids)
                    it.completion_tokens = len(it.token_ids)
                    it.thinking_tokens = 0
                    it.protocol_tokens = 0
                    doc_helper = (
                        per_doc_grammar.helper_for_doc(idx)
                        if per_doc_grammar is not None
                        else None
                    )
                    _populate_json_validity(
                        it, json_schema=spec, grammar_helper=doc_helper
                    )
                stats["decode_sec"] = round(time.perf_counter() - t_pass0, 6)
                stats["docs"] = n_docs
                stats["prefix_reused_tokens"] = sum(
                    int(it.cache_read_input_tokens or 0) for it in items
                )
                stats["prefix_cache_hit"] = stats["prefix_reused_tokens"] > 0
                stats["prompt_tokens"] = sum(it.prompt_tokens for it in items)
                stats["completion_tokens"] = sum(it.completion_tokens for it in items)
                stats["thinking_tokens"] = 0
                stats["answer_tokens"] = sum(it.answer_tokens for it in items)
                stats["protocol_tokens"] = 0
                stats["valid_json_count"] = sum(1 for it in items if it.valid_json)
                stats["valid_schema_count"] = sum(1 for it in items if it.valid_schema)
                stats["ple_cache"] = self.ple_cache_stats()
                self._finalize_sparse_kv_stats(stats)
                if self.prefix_tree is not None:
                    stats["prefix_tree"] = self.prefix_tree.stats()
                if self.prefix_disk_store is not None:
                    stats["prefix_disk"] = self.prefix_disk_store.stats()
                return GenerationBatchResult(items=items, stats=stats)

            # Two-pass bounded thinking.
            assert think_budget is not None and think_close_id is not None
            t_pass0 = time.perf_counter()
            stats["thinking_passes"] = 1
            think_doc_indices = [i for i, flag in enumerate(think_enabled) if flag]
            p1_prompts = [encoded_prompts[i] for i in think_doc_indices]
            p1_stops = [
                (
                    frozenset((think_close_id,))
                    if (ignore_eos and resolved_schemas[i] is None)
                    else (self.engine.stop_ids | frozenset((think_close_id,)))
                )
                for i in think_doc_indices
            ]
            p1_cap = max(
                max(len(p) + think_budget + len(think_close_ids) for p in p1_prompts),
                1,
            )
            p1_items = self._run_pass(
                p1_prompts,
                [think_budget] * len(think_doc_indices),
                phase="think",
                per_doc_grammar=None,
                stop_ids_per_doc=p1_stops,
                think_close_id=think_close_id,
                temperature=eff_temp,
                top_p=eff_top_p,
                seed=seed,
                collect_telemetry=False,
                loop_abort=loop_abort,
                pass_capacity=p1_cap,
                stats=stats,
                prefix_eligible_lens=[len(p) for p in p1_prompts],
                rng_doc_indices=think_doc_indices,
                domains=(
                    None
                    if resolved_domains is None
                    else [resolved_domains[i] for i in think_doc_indices]
                ),
                homogeneous_domain_batching=homogeneous_domain_batching,
                slc_b_star=validated_slc_b_star,
                clamp_to_slc_b_star=clamp_to_slc_b_star,
                session_id=(session_id if n_docs == 1 else None),
                sort_by_length=sort_by_length,
                locality_order=locality_order,
            )

            # Release Pass 1 resources via WaveMemoryReclaimer before Pass 2.
            reclaimer = getattr(self.engine, "_wave_reclaimer", None)
            if reclaimer is not None:
                reclaimer.reclaim(
                    batch_w=max(1, min(self.b_slots, len(p1_prompts))),
                    n_docs=len(p1_prompts),
                    cap_full=p1_cap,
                    prompt_tokens=sum(len(p) for p in p1_prompts),
                    force_metal_clear=True,
                    mx_mod=mx,
                )
            else:
                mx.clear_cache()

            final_items: list[GenerationItem | None] = [None] * n_docs
            p2_doc_indices: list[int] = []
            p2_prompts: list[list[int]] = []
            p2_prefix_lens: list[int] = []
            p2_schemas: list[str | dict | None] = []
            p2_budgets: list[int] = []
            reasoning_by_doc: dict[int, tuple[list[int], str, int, int]] = {}

            think_result_by_doc = dict(zip(think_doc_indices, p1_items))
            for idx in range(n_docs):
                if not think_enabled[idx]:
                    p2_doc_indices.append(idx)
                    p2_prompts.append(encoded_prompts[idx])
                    p2_prefix_lens.append(len(encoded_prompts[idx]))
                    p2_schemas.append(resolved_schemas[idx])
                    p2_budgets.append(max_tok)
                    continue
                t_item = think_result_by_doc[idx]
                t_ids = list(t_item.token_ids)
                t_text = tok.decode(t_ids, skip_special_tokens=True)
                gen_close = (
                    len(think_close_ids) if t_item.finish_reason == "think_close" else 0
                )
                ins_close = (
                    len(think_close_ids) if t_item.finish_reason == "length" else 0
                )
                if t_item.finish_reason not in ("think_close", "length"):
                    # Ordinary EOS, invalid_logits, or loop before close is terminal.
                    final_items[idx] = GenerationItem(
                        text="",
                        token_ids=[],
                        finish_reason=t_item.finish_reason,
                        telemetry=[] if collect_telemetry else None,
                        message={
                            "reasoning_content": t_text,
                            "content": None,
                            "tool_calls": [],
                        },
                        prompt_tokens=len(encoded_prompts[idx]),
                        completion_tokens=len(t_ids),
                        reasoning=t_text,
                        thinking_tokens=len(t_ids),
                        answer_tokens=0,
                        protocol_tokens=0,
                        cache_read_input_tokens=int(t_item.cache_read_input_tokens or 0),
                    )
                    continue
                if ans_budget_for_thinking == 0:
                    final_items[idx] = GenerationItem(
                        text="",
                        token_ids=[],
                        finish_reason="length",
                        telemetry=[] if collect_telemetry else None,
                        message={
                            "reasoning_content": t_text,
                            "content": None,
                            "tool_calls": [],
                        },
                        prompt_tokens=len(encoded_prompts[idx]),
                        completion_tokens=len(t_ids) + gen_close,
                        reasoning=t_text,
                        thinking_tokens=len(t_ids),
                        answer_tokens=0,
                        protocol_tokens=ins_close,
                        cache_read_input_tokens=int(t_item.cache_read_input_tokens or 0),
                    )
                    continue
                p2_prompt = encoded_prompts[idx] + t_ids + list(think_close_ids)
                if len(p2_prompt) + ans_budget_for_thinking > cap_limit:
                    raise ValueError(
                        f"Prompt {idx} pass-2 length + answer budget exceeds capacity ({cap_limit})"
                    )
                reasoning_by_doc[idx] = (t_ids, t_text, gen_close, ins_close)
                p2_doc_indices.append(idx)
                p2_prompts.append(p2_prompt)
                p2_prefix_lens.append(len(encoded_prompts[idx]))
                p2_schemas.append(resolved_schemas[idx])
                p2_budgets.append(ans_budget_for_thinking)

            if p2_doc_indices:
                has_p2_schema = any(s is not None for s in p2_schemas)
                p2_grammar_kw: dict[str, Any] = {
                    "whitespace_flexible": whitespace_flexible,
                    "unordered_object_keys": unordered_object_keys,
                }
                if max_whitespace_run is not None:
                    p2_grammar_kw["max_whitespace_run"] = int(max_whitespace_run)
                get_p2_gcache = getattr(self.engine, "_get_grammar_cache", None)
                if callable(get_p2_gcache):
                    p2_grammar_kw["grammar_cache"] = get_p2_gcache()
                p2_grammar = (
                    PerDocGrammarHelper.from_schemas(
                        tok,
                        p2_schemas,
                        self.engine.new_to_old,
                        **p2_grammar_kw,
                    )
                    if has_p2_schema
                    else None
                )
                p2_stops = [
                    (
                        frozenset((p2_grammar.helper_for_doc(j).eos_token_id,))  # type: ignore[union-attr]
                        if (
                            p2_grammar is not None
                            and p2_grammar.helper_for_doc(j) is not None
                        )
                        else (frozenset() if ignore_eos else self.engine.stop_ids)
                    )
                    for j in range(len(p2_doc_indices))
                ]
                eff_p2_loop_abort = bool(loop_abort and not (ignore_eos and not has_p2_schema))
                p2_cap = max(
                    max(len(p) + b for p, b in zip(p2_prompts, p2_budgets)),
                    1,
                )
                p2_items = self._run_pass(
                    p2_prompts,
                    p2_budgets,
                    phase="answer",
                    per_doc_grammar=p2_grammar,
                    stop_ids_per_doc=p2_stops,
                    think_close_id=None,
                    temperature=eff_temp,
                    top_p=eff_top_p,
                    seed=seed,
                    collect_telemetry=collect_telemetry,
                    loop_abort=eff_p2_loop_abort,
                    pass_capacity=p2_cap,
                    stats=stats,
                    prefix_eligible_lens=p2_prefix_lens,
                    rng_doc_indices=p2_doc_indices,
                    domains=(
                        None
                        if resolved_domains is None
                        else [resolved_domains[i] for i in p2_doc_indices]
                    ),
                    homogeneous_domain_batching=homogeneous_domain_batching,
                    slc_b_star=validated_slc_b_star,
                    clamp_to_slc_b_star=clamp_to_slc_b_star,
                    session_id=(session_id if n_docs == 1 else None),
                    sort_by_length=sort_by_length,
                    locality_order=locality_order,
                )
                for p2_pos, (orig_idx, ans_item) in enumerate(
                    zip(p2_doc_indices, p2_items)
                ):
                    ans_item.prompt_tokens = len(encoded_prompts[orig_idx])
                    ans_item.answer_tokens = len(ans_item.token_ids)
                    if orig_idx in reasoning_by_doc:
                        r_ids, r_text, gen_close, ins_close = reasoning_by_doc[orig_idx]
                        ans_item.reasoning = r_text
                        ans_item.thinking_tokens = len(r_ids)
                        ans_item.protocol_tokens = ins_close
                        ans_item.completion_tokens = (
                            len(r_ids) + gen_close + len(ans_item.token_ids)
                        )
                        ans_item.cache_read_input_tokens = int(
                            think_result_by_doc[orig_idx].cache_read_input_tokens or 0
                        )
                        ans_item.message = {
                            "reasoning_content": r_text,
                            "content": ans_item.text or None,
                            "tool_calls": [],
                        }
                    else:
                        ans_item.thinking_tokens = 0
                        ans_item.protocol_tokens = 0
                        ans_item.completion_tokens = len(ans_item.token_ids)
                    doc_helper = (
                        p2_grammar.helper_for_doc(p2_pos)
                        if p2_grammar is not None
                        else None
                    )
                    _populate_json_validity(
                        ans_item,
                        json_schema=p2_schemas[p2_pos],
                        grammar_helper=doc_helper,
                    )
                    final_items[orig_idx] = ans_item

            out_items = [item for item in final_items if item is not None]
            stats["decode_sec"] = round(time.perf_counter() - t_pass0, 6)
            stats["docs"] = n_docs
            stats["prefix_reused_tokens"] = sum(
                int(it.cache_read_input_tokens or 0) for it in out_items
            )
            stats["prefix_cache_hit"] = stats["prefix_reused_tokens"] > 0
            stats["prompt_tokens"] = sum(it.prompt_tokens for it in out_items)
            stats["completion_tokens"] = sum(it.completion_tokens for it in out_items)
            stats["thinking_tokens"] = sum(it.thinking_tokens for it in out_items)
            stats["answer_tokens"] = sum(it.answer_tokens for it in out_items)
            stats["protocol_tokens"] = sum(it.protocol_tokens for it in out_items)
            stats["valid_json_count"] = sum(1 for it in out_items if it.valid_json)
            stats["valid_schema_count"] = sum(1 for it in out_items if it.valid_schema)
            stats["ple_cache"] = self.ple_cache_stats()
            self._finalize_sparse_kv_stats(stats)
            if self.prefix_tree is not None:
                stats["prefix_tree"] = self.prefix_tree.stats()
            if self.prefix_disk_store is not None:
                stats["prefix_disk"] = self.prefix_disk_store.stats()
            return GenerationBatchResult(
                items=out_items,
                stats=stats,
            )


__all__ = [
    "FastQwen4RollingEngine",
    "GenerationBatchResult",
    "Qwen4B1State",
    "compute_offload_safe_varlen_token_budget",
    "continue_b1_state",
]
