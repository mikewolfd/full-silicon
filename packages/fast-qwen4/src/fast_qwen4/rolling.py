"""Continuous rolling-batch engine for Qwen4 with hybrid prefix caching and B=1 handoff."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Literal

import mlx.core as mx
import numpy as np

from fast_shared._codec_trace import engine_trace
from fast_shared.gdn_kernels import normalize_gdn_state_mode
from fast_shared.grammar import (
    consume_tokens_non_poisoning,
    gather_topk_stats_mlx,
    rollback_matcher_exact,
    validate_token_non_poisoning,
)
from fast_shared.hw_check import host_phys_memory_bytes, host_phys_memory_gib
from fast_shared.prefix_tree import (
    ROOT_KEY,
    PrefixMatch,
    PrefixTree,
    chain_key,
    payload_nbytes,
    recommended_prefix_budget_bytes,
    snapshot_boundaries,
)
from fast_shared.sparse_kv import (
    estimate_sparse_kv_uma_bucket_fit,
    probe_sparse_kv_capabilities,
    validate_use_placement_sparse,
)

from ._head import _logit_tile
from ._slots import maximum_slots
from .chat import THINK_C, THINK_O, Qwen4ChatEncoder
from .engine import (
    FastQwen4Engine,
    GenerationItem,
    _is_repeat_abort,
    _normalize_speculative,
    _populate_json_validity,
)
from .grammar import PerDocGrammarHelper, Qwen4GrammarHelper, compute_rolling_doc_order
from .model import DeltaSlotSnapshot, Qwen4Cache, RollingDeltaSlotCache
from .ple import PLESnapshot, ZipfianPackedPLECache, recommended_ple_cache_bytes
from .qsa import BatchQSAKVCache, QSASnapshot, _detach_copy

_PREFIX_CHUNK = 256
_MAX_RAM_PREFIX_CHUNKS = 128
_HARD_MAX_RAM_PREFIX_CHUNKS = 4096
_SEEN_CHAIN_WINDOW = 4096
_MAX_SEEN_CHAIN_WINDOW = 65536
_LONG_CONTEXT_DISK_STRIDE_THRESHOLD = 32768
_MIN_LONG_CONTEXT_DISK_STRIDE_TOKENS = 65536
_MAX_LONG_CONTEXT_DISK_CHECKPOINTS = 4
_DISK_PAGE_ALIGN = 16384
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


def _estimate_resident_weight_gib(model: Any) -> float | None:
    """Estimate GPU-resident model weights in GiB without allocating or syncing (`fs-rc5q`).

    Returns ``None`` (fail-closed to the conservative ``B=4`` cap on ``<36 GiB`` Macs)
    when the model uses cold-expert offload or has no inspectable MLX weight arrays.
    """
    if model is None:
        return None
    if (
        float(getattr(model, "_cold_expert_offload_ratio", 0.0) or 0.0) > 0.0
        or getattr(model, "_expert_offload_pool", None) is not None
    ):
        return None
    seen_leaves: set[int] = set()
    seen_visit_containers: set[int] = set()
    seen_buf_containers: set[int] = set()
    total_bytes = 0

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
                    seen_leaves.add(oid)
                    total_bytes += int(obj.nbytes)
                continue
            if isinstance(obj, Mapping):
                cid = id(obj)
                if cid in seen_visit_containers:
                    continue
                seen_visit_containers.add(cid)
                stack.extend(obj.values())
                continue
            if isinstance(obj, (list, tuple)):
                cid = id(obj)
                if cid in seen_visit_containers:
                    continue
                seen_visit_containers.add(cid)
                stack.extend(obj)

    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        _visit(params_fn())

    apply_fn = getattr(model, "apply_to_modules", None)
    if callable(apply_fn):
        def _visit_module(_path: Any, child: Any) -> None:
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
                    seen_leaves.add(oid)
                    total_bytes += len(buf)
                continue
            if isinstance(buf, (memoryview, mx.array, np.ndarray)):
                oid = id(buf)
                if oid not in seen_leaves:
                    seen_leaves.add(oid)
                    total_bytes += int(buf.nbytes)
                continue
            if isinstance(buf, Mapping):
                cid = id(buf)
                if cid in seen_buf_containers:
                    continue
                seen_buf_containers.add(cid)
                stack.extend(buf.values())
                continue
            if isinstance(buf, (list, tuple)):
                cid = id(buf)
                if cid in seen_buf_containers:
                    continue
                seen_buf_containers.add(cid)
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
            seen_already: set[int] = set()
            cold_dict = getattr(cold_head, "__dict__", None)
            if isinstance(cold_dict, Mapping):
                for attr_val in cold_dict.values():
                    if isinstance(attr_val, mx.array):
                        aid = id(attr_val)
                        if aid in seen_leaves and aid not in seen_already:
                            seen_already.add(aid)
                            already += int(attr_val.nbytes)
            total_bytes += max(0, int(raw_wired) - already)
            seen_leaves.add(id(cold_head))

    if total_bytes <= 0:
        return None
    return float(total_bytes) / float(1 << 30)


def _max_b_slots(
    host_gib: float,
    *,
    resident_weight_gib: float | None = None,
) -> int:
    compact = (
        host_gib < 36.0
        and not isinstance(resident_weight_gib, bool)
        and isinstance(resident_weight_gib, (int, float, np.number))
        and 0.0 < float(resident_weight_gib) <= _COMPACT_24G_MAX_WEIGHT_GIB
    )
    return maximum_slots(host_gib, compact=compact)


def _resolve_max_b_slots(
    host_gib: float,
    *,
    resident_weight_gib: float | None = None,
) -> int:
    """Invoke `_max_b_slots` while staying compatible with legacy 1-arg test monkeypatches."""
    if resident_weight_gib is not None and host_gib < 36.0:
        try:
            return int(_max_b_slots(host_gib, resident_weight_gib=resident_weight_gib))
        except TypeError:
            return int(_max_b_slots(host_gib))
    return int(_max_b_slots(host_gib))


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
) -> tuple[list[int], bool]:
    """Select bounded, chunk-aligned disk checkpoint positions (`fs-8vbi`).

    Returns `(positions, oversize_skipped)`. When `full_limit` must spill to disk and its
    conservative lower-bound file size exceeds `disk_budget`, returns `([], True)` so the
    caller skips all intermediate/deepest `_capture_prefix_snapshot` calls with zero copies.
    """
    if full_limit <= reused_len or full_limit < _PREFIX_CHUNK:
        return [], False

    q_full, s_full, qd_full, sd_full = estimate_fn(full_limit)
    full_ram = q_full + s_full
    full_spills = full_ram > ram_budget
    full_put_min = (
        _DISK_PAGE_ALIGN
        + _align_up_disk(full_limit * 4 + qd_full)
        + _align_up_disk(sd_full)
    )
    if full_spills and full_put_min > disk_budget:
        return [], True

    if snapshot_stride <= 0:
        return [full_limit], False

    align_step = (
        math.lcm(int(chunk_size), _PREFIX_CHUNK)
        if int(chunk_size) > 0
        else _PREFIX_CHUNK
    )
    min_pos = max(int(reused_len), _PREFIX_CHUNK)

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
        cands: list[tuple[int, int]], max_count: int, *, base_bytes: int
    ) -> list[int]:
        if not cands or max_count <= 0:
            return []
        cum = int(base_bytes)
        kept: list[int] = []
        # Prefer the deepest intermediates while keeping total write-amp strictly bounded.
        for pos, tot_ram in reversed(cands):
            if len(kept) >= max_count:
                break
            if cum + tot_ram <= max_cum_spill:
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
        spill_cands: list[tuple[int, int]] = []
        for ap in aligned_inter:
            qp, sp_b, qdp, sdp = estimate_fn(ap)
            if qp > ram_budget:
                if ap >= min_disk_tokens and _put_min(ap, qdp, sdp) <= disk_budget:
                    spill_cands.append((ap, qp + sp_b))
            elif _snap_min(sdp) <= disk_budget:
                ram_keep.append(ap)
        spill_keep = _cap_intermediates(
            spill_cands,
            _MAX_LONG_CONTEXT_DISK_CHECKPOINTS - (1 if full_spills else 0),
            base_bytes=full_ram if full_spills else 0,
        )
        return sorted(set(ram_keep) | set(spill_keep)) + [full_limit], False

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
        return kept_all + [full_limit], False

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
    return sorted({p for p, _, _ in ram_inter} | set(spill_keep_s)) + [full_limit], False


def _collect_cache_arrays(cache: Qwen4Cache) -> list[mx.array]:
    arrs: list[mx.array] = []
    for layer_cache in cache.layers:
        if isinstance(layer_cache, BatchQSAKVCache):
            arrs.extend(
                layer_cache.k_buf
                if isinstance(layer_cache.k_buf, tuple)
                else (layer_cache.k_buf,)
            )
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
                reason = "stop"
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
                    reason = "stop"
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
                reason = "stop"
                break
            if remaining > 0:
                tok_np = np.asarray([[picked]], dtype=np.int32)
                last_streams = model.forward_streams(
                    mx.array(tok_np, dtype=mx.int32),
                    state.cache,
                    host_token_ids=tok_np,
                    exact=True,
                )[:, -1:, :]
        if remaining <= 0 and matcher is not None and matcher.is_accepting():
            reason = "stop"
        text = engine.tokenizer.decode(output, skip_special_tokens=True)
        return GenerationItem(text, output, reason, telemetry)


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
        ple_cache_bytes: int | None = None,
        refill_min: int | None = None,
        max_ff_drain: int = 8,
        tail_ff_max_b: int = 2,
        speculative: bool | str | None = None,
        resident_weight_gib: float | None = None,
        use_placement_sparse: bool | Literal["auto"] = False,
        sparse_kv_budget_bytes: int | None = None,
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
        if b_slots is None:
            eff_b_slots = _default_b_slots(host_gib)
        else:
            eff_b_slots = _validate_pos_int(b_slots, "b_slots")
            eff_weight_gib = (
                _estimate_resident_weight_gib(engine.model)
                if resident_weight_gib is None
                else resident_weight_gib
            )
            max_allowed = _resolve_max_b_slots(
                host_gib, resident_weight_gib=eff_weight_gib
            )
            if eff_b_slots > max_allowed:
                raise ValueError(
                    f"b_slots={eff_b_slots} exceeds host cap {max_allowed} for {host_gib:.1f} GiB RAM"
                )
        eff_cap = None if capacity is None else _validate_pos_int(capacity, "capacity")
        eff_prefix_budget = (
            recommended_prefix_budget_bytes(host_bytes)
            if prefix_budget_bytes is None
            else _validate_nonneg_int(prefix_budget_bytes, "prefix_budget_bytes")
        )
        eff_ple_budget = (
            recommended_ple_cache_bytes(host_bytes)
            if ple_cache_bytes is None
            else _validate_nonneg_int(ple_cache_bytes, "ple_cache_bytes")
        )
        eff_refill_min = (
            max(1, eff_b_slots // 4)
            if refill_min is None
            else _validate_pos_int(refill_min, "refill_min")
        )
        eff_max_ff_drain = _validate_pos_int(max_ff_drain, "max_ff_drain")
        eff_tail_ff_max_b = _validate_nonneg_int(tail_ff_max_b, "tail_ff_max_b")

        self.engine = engine
        self._router_profile = b"fp32" if getattr(engine.model, "_fp32_router", False) else b"bf16"
        self.b_slots = eff_b_slots
        self.capacity = eff_cap
        self.gdn_state_mode: Literal["fp32", "int8_blk32", "int8_ef4"] = norm_gdn  # type: ignore[assignment]
        self.prefix_budget_bytes = eff_prefix_budget
        self.ple_cache_bytes = eff_ple_budget
        self.refill_min = eff_refill_min
        self.max_ff_drain = eff_max_ff_drain
        self.tail_ff_max_b = eff_tail_ff_max_b
        self.speculative = speculative
        eff_sparse = validate_use_placement_sparse(use_placement_sparse)
        if eff_sparse is True:
            raise RuntimeError(
                "use_placement_sparse=True is not yet wired for Qwen4 BatchQSAKVCache "
                "(requires QSA scatter-primitive promotion in fast_qwen4.qsa without hidden copy); "
                "use use_placement_sparse='auto' or False, or inspect sparse_kv_uma_plan()."
            )
        self.use_placement_sparse: bool | Literal["auto"] = eff_sparse
        self.sparse_kv_budget_bytes: int | None = (
            _validate_pos_int(sparse_kv_budget_bytes, "sparse_kv_budget_bytes")
            if sparse_kv_budget_bytes is not None
            else None
        )
        self._resident_weight_gib: float | None = (
            float(resident_weight_gib) if resident_weight_gib is not None else None
        )

        self.prefix_disk_snapshot_stride: int = _validate_nonneg_int(
            prefix_disk_snapshot_stride, "prefix_disk_snapshot_stride"
        )
        from fast_shared.prefix_disk import resolve_snapshot_codec

        snap_codec_norm = str(prefix_disk_snapshot_codec).strip().lower()
        resolve_snapshot_codec(snap_codec_norm)
        self.prefix_disk_snapshot_codec: str = snap_codec_norm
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
        self.prefix_tree: PrefixTree | None = (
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
        if eff_ple_budget > 0 and engine.model.ple_embeddings:
            shared_getter = getattr(engine, "_get_ple_packed_caches", None)
            if ple_cache_bytes is None and callable(shared_getter):
                shared = shared_getter()
                if shared and sum(c.budget_bytes for c in shared.values()) == eff_ple_budget:
                    self.ple_packed_caches = dict(shared)
            if not self.ple_packed_caches:
                eligible = [
                    (layer_idx, tbl)
                    for layer_idx, tbl in engine.model.ple_embeddings.items()
                    if getattr(tbl, "_all_q4", False)
                    and int(getattr(tbl, "row_count", 0)) < 0xFFFFFFFF
                ]
                if eligible:
                    per_table = eff_ple_budget // len(eligible)
                    for layer_idx, tbl in eligible:
                        if per_table > 0:
                            self.ple_packed_caches[layer_idx] = (
                                ZipfianPackedPLECache.for_table(
                                    tbl, budget_bytes=per_table
                                )
                            )

        self._active_pass: _ActivePass | None = None
        # Internal hooks for parity controls and B=1 tail handoff (`fs-5bns` / tests).
        self._enable_mid_ff: bool = True
        self._b1_handoff_fn: (
            Callable[[FastQwen4RollingEngine, int], GenerationItem] | None
        ) = None
        self._after_wave_hook: Callable[[FastQwen4RollingEngine], None] | None = None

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
        runtime_overhead_bytes: int = 1 << 30,
    ) -> dict[str, Any]:
        """Compute placement-sparse KV footprint and 8/16/24/36/48 GB UMA bucket fit for this Qwen4 model."""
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
        est_gib = (
            self._resident_weight_gib
            if self._resident_weight_gib is not None
            else _estimate_resident_weight_gib(model)
        )
        weight_bytes = int((float(est_gib) if est_gib is not None else 0.0) * (1 << 30))
        caps = probe_sparse_kv_capabilities()
        if n_full == 0:
            fit: dict[str, Any] = {
                "scope": "bf16_kv_banks_only",
                "contiguous_kv_bytes": 0,
                "sparse_kv_bytes": 0,
                "sparse_aliased_kv_bytes": 0,
                "sparse_kv_reduction_pct": 0.0,
                "sparse_aliased_kv_reduction_pct": 0.0,
                "ram_reduction_pct": 0.0,
                "buckets": [],
            }
        else:
            fit = estimate_sparse_kv_uma_bucket_fit(
                n_full_layers=n_full,
                b_slots=eff_b,
                cap=eff_cap,
                avg_seq_len=int(avg_seq_len),
                shared_prefix_len=int(shared_prefix_len),
                n_kv=n_kv,
                head_dim=head_dim,
                model_weight_bytes=weight_bytes,
                runtime_overhead_bytes=int(runtime_overhead_bytes),
            )
            fit["scope"] = "bf16_kv_banks_only"
        return {
            "active": False,
            "scope": "bf16_kv_banks_only",
            "reason": "qsa_kv_requires_qsa_scatter_promotion",
            "hardware_available": caps.available,
            "hardware_reason": caps.reason,
            "n_full_layers": n_full,
            "n_kv_heads": n_kv,
            "head_dim": head_dim,
            "b_slots": eff_b,
            "capacity": eff_cap,
            "uma_fit": fit,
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
        for layer_cache in cache.layers:
            if isinstance(layer_cache, RollingDeltaSlotCache):
                layer_cache.reset_slots((slot_id,))
            elif isinstance(layer_cache, BatchQSAKVCache):
                layer_cache.reset_slots((slot_id,), left_padding=left_padding)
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
                    rest_codec = (
                        "none"
                        if raw_rc is False
                        else str("auto" if raw_rc is None else raw_rc).strip().lower()
                    )
                    may_rht_ram = (
                        is_f32_mat
                        and rest_codec not in ("none", "false", "0")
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
    ) -> tuple[dict[int, QSASnapshot], dict[str, Any]]:
        model = self.engine.model
        qsa_snaps: dict[int, QSASnapshot] = {}
        gdn_snaps: dict[int, DeltaSlotSnapshot] = {}
        for i, (layer, layer_cache) in enumerate(zip(model.layers, cache.layers)):
            if layer.is_linear:
                assert isinstance(layer_cache, RollingDeltaSlotCache)
                gdn_snaps[i] = layer_cache.snapshot_slot(slot_id, materialize=False)
            else:
                assert isinstance(layer_cache, BatchQSAKVCache)
                local_prefix_len = max(
                    0, int(prefix_len) - int(layer_cache.shared_prefix_len)
                )
                stop = layer_cache.left_padding[slot_id] + local_prefix_len
                qsa_snaps[i] = layer_cache.snapshot_slot(
                    slot_id, stop=stop, materialize=False
                )
        ple_snaps: dict[int, PLESnapshot] = {
            i: ple_state.snapshot(slot_ids=(slot_id,), materialize=False)
            for i, ple_state in cache.ple_states.items()
        }
        streams_copy = _detach_copy(last_streams_row.reshape(1, -1))
        snap_payload = {
            "router_profile": self._router_profile,
            "gdn": gdn_snaps,
            "ple": ple_snaps,
            "last_streams": streams_copy,
        }
        return qsa_snaps, snap_payload

    def _matches_router_profile(self, snapshot: Any) -> bool:
        # Older snapshots did not identify the router that produced their state.
        return isinstance(snapshot, dict) and snapshot.get("router_profile") == self._router_profile

    def _restore_prefix_snapshot(
        self,
        cache: Qwen4Cache,
        slot_id: int,
        qsa_snaps: Any,
        snap_payload: dict[str, Any],
    ) -> mx.array:
        model = self.engine.model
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

        # Validate every layer's snapshot keys before mutating any bank.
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

        for i, (layer, layer_cache) in enumerate(zip(model.layers, cache.layers)):
            if layer.is_linear:
                assert isinstance(layer_cache, RollingDeltaSlotCache)
                layer_cache.restore_slot(slot_id, gdn_snaps[i])
            else:
                assert isinstance(layer_cache, BatchQSAKVCache)
                if layer_cache._shared_prefix is not qsa_snaps[i]:
                    layer_cache.restore_slot(
                        slot_id, qsa_snaps[i], indexer=layer.self_attn.indexer
                    )
        for i, ple_state in cache.ple_states.items():
            ple_state.restore(ple_snaps[i], slot_ids=(slot_id,))
        return _detach_copy(last_streams).reshape(1, -1)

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
        )
        if (trace := engine_trace(self.engine)) is not None:
            trace.finish_case(slot.slot_id)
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
    ) -> bool:
        """Capture and publish a multi-chunk QSA + exact GDN/PLE leaf snapshot into RAM `PrefixTree`."""
        ptree = self.prefix_tree
        if ptree is None or slot.last_streams is None or ptree.has_snapshot(key):
            return False
        est_qsa, est_snap, _, _ = self._estimate_prefix_snapshot_bytes(
            cache,
            slot.slot_id,
            prefix_len=target_len,
            last_streams_row=slot.last_streams,
            assume_at_target=False,
        )
        if est_qsa + est_snap > ptree.byte_budget:
            stats["prefix_publish_rejected"] += 1
            return False
        qsa_snaps, snap_payload = self._capture_prefix_snapshot(
            cache, slot.slot_id, slot.last_streams, prefix_len=target_len
        )
        total_bytes = payload_nbytes(qsa_snaps) + payload_nbytes(snap_payload)
        if total_bytes > ptree.byte_budget:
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
        # Hold `ptree._lock` (re-entrant `threading.RLock`) continuously across the
        # `has_snapshot` re-check, RAM-only chain inspection, `insert`, `rollback_keys`,
        # and `attach_snapshot` so concurrent `clear()`/`insert()` cannot interleave
        # (lock order stays strictly `engine._lock -> ptree._lock -> disk_store._lock`).
        ram_nodes = getattr(ptree, "_nodes", None)
        ram_lock = getattr(ptree, "_lock", None)
        lock_ctx = ram_lock if ram_lock is not None else contextlib.nullcontext()
        with lock_ctx:
            if ptree.has_snapshot(key):
                return False

            existing_keys: set[str] = set()
            leaf_exists_without_qsa = False
            if isinstance(ram_nodes, dict):
                cur_k = ROOT_KEY
                for d_idx in range(1, n_chunks + 1):
                    c_tup = tuple(
                        int(t)
                        for t in toks[(d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK]
                    )
                    cur_k = chain_key(cur_k, c_tup)
                    nd = ram_nodes.get(cur_k)
                    if nd is not None and nd.tokens == c_tup:
                        existing_keys.add(cur_k)
                        if d_idx == n_chunks and not isinstance(nd.chunk, dict):
                            leaf_exists_without_qsa = True
            else:
                pre_exist = ptree.match(toks, limit=target_len, needs_snapshot=False)
                existing_keys = set(pre_exist.keys)
                leaf_exists_without_qsa = (
                    len(pre_exist.chunks) == n_chunks
                    and not isinstance(pre_exist.chunks[-1], dict)
                )

            inserted_keys: list[str] = []
            parent_k: str | None = None
            ok_ins = True
            for d_idx in range(1, n_chunks + 1):
                c_toks = toks[(d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK]
                c_payload: Any = (
                    qsa_snaps
                    if (d_idx == n_chunks and not leaf_exists_without_qsa)
                    else ()
                )
                nk = ptree.insert(
                    parent=parent_k,
                    depth=d_idx,
                    tokens=c_toks,
                    chunk=c_payload,
                )
                if nk is None:
                    ok_ins = False
                    break
                if nk not in existing_keys:
                    inserted_keys.append(nk)
                parent_k = nk

            if not ok_ins or parent_k is None:
                if inserted_keys:
                    ptree.rollback_keys(inserted_keys)
                stats["prefix_publish_rejected"] += 1
                return False

            attach_payload = (
                dict(snap_payload, qsa=qsa_snaps)
                if leaf_exists_without_qsa
                else snap_payload
            )
            ok_att = ptree.attach_snapshot(
                parent_k,
                attach_payload,
                rollback_keys_on_fail=inserted_keys,
            )
            if ok_att:
                stats["prefix_published"] += 1
                return True
            stats["prefix_publish_rejected"] += 1
            return False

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
    ) -> None:
        model = self.engine.model
        chunk_size = self.engine.prefill_chunk_size
        cold_prefix_slots: list[_SlotState] = []
        publish_meta: dict[int, tuple[str, list[int]]] = {}
        # slot_id -> (key, target_len, prefix_toks) for multi-chunk RAM snapshot publish (> 256 tok)
        ram_deep_publish_meta: dict[int, tuple[str, int, list[int]]] = {}
        # slot_id -> [targets_queue[(key, target_len, is_deepest)], deep_toks, session_total_len, committed_depth]
        deep_publish_meta: dict[int, list[Any]] = {}
        disk_oversize_slots: set[int] = set()
        suffix_queues: dict[int, list[int]] = {}
        in_flight_keys: set[str] = set()
        qsa_layers = [lc for lc in cache.layers if isinstance(lc, BatchQSAKVCache)]
        cache_kv_mode = qsa_layers[0].kv_mode if qsa_layers else None
        cache_idx_mode = qsa_layers[0].indexer_mode if qsa_layers else None
        shared_qsa_len = max(
            (int(lc.shared_prefix_len) for lc in qsa_layers if lc.shared_prefix_len > 0),
            default=0,
        )
        has_shared_qsa = shared_qsa_len > 0
        disk_on = (self.prefix_disk_store is not None) and (not has_shared_qsa)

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
                    match = shared_prefix_match
                elif disk_on:
                    match = self.prefix_tree.match(
                        orig_ids,
                        limit=match_limit,
                        needs_snapshot=True,
                        restore_deepest_snapshot_from_disk=True,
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
                    and self._matches_router_profile(match.snapshot)
                ):
                    reused_len = int(match.reused_tokens)
                    restored_streams = self._restore_prefix_snapshot(
                        cache, slot.slot_id, match.chunks[-1], match.snapshot
                    )
                    slot.next_position = reused_len
                    slot.context_ids = list(orig_ids[:reused_len])
                    slot.last_streams = restored_streams
                    self.prefix_tree.record(
                        match, restored=True, count_for_circuit_breaker=False
                    )
                    stats["prefix_hits"] += 1
                    stats["prefix_reused_tokens"] += reused_len
                    hit = True
                    d1_admitted = True
                else:
                    d1_admitted = bool(
                        self.prefix_tree.admit_prefix(orig_ids, admission_min_hits=2)
                    )
                    self.prefix_tree.record(
                        match, restored=False, count_for_circuit_breaker=False
                    )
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
                        b_positions, oversize_skipped = _select_disk_snapshot_boundaries(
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
                        )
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
                            targets: list[tuple[str, int, bool]] = []
                            for pos in b_positions:
                                if pos <= _PREFIX_CHUNK:
                                    continue
                                tk = keys_by_pos[pos]
                                if (
                                    not self.prefix_tree.has_snapshot(tk)
                                    and tk not in in_flight_keys
                                ):
                                    in_flight_keys.add(tk)
                                    targets.append((tk, pos, pos == full_limit))
                            if targets:
                                deep_publish_meta[slot.slot_id] = [
                                    targets,
                                    list(orig_ids[:full_limit]),
                                    full_limit,
                                    reused_len // _PREFIX_CHUNK,
                                ]

                # RAM multi-chunk 2-hit admission (`fs-xjs9`): schedule exact shared boundary
                # when disk deep-publish is not already handling this slot.
                if (
                    slot.slot_id not in deep_publish_meta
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
                            if est_rq + est_rs > self.prefix_tree.byte_budget:
                                stats["prefix_publish_rejected"] += 1
                            else:
                                ram_deep_publish_meta[slot.slot_id] = (
                                    tgt_key,
                                    tgt_len,
                                    list(orig_ids[:tgt_len]),
                                )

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
                out = model.forward_streams(
                    mx.array(toks_np, dtype=mx.int32),
                    cache,
                    host_token_ids=toks_np,
                    ple_packed_caches=self.ple_packed_caches,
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
                    # Only split for the deepest prompt-prefix boundary; never clamp
                    # `prefill_chunk_size` down for intermediate stride checkpoints (`fs-8vbi`).
                    deep_entry = dmeta[0][-1]
                    if deep_entry[2] and s.next_position < deep_entry[1]:
                        rem_w = min(rem_w, deep_entry[1] - s.next_position)
                rmeta = ram_deep_publish_meta.get(s.slot_id)
                if rmeta is not None:
                    r_target = rmeta[1]
                    if s.next_position < r_target:
                        rem_w = min(rem_w, r_target - s.next_position)
                lens.append(rem_w)
            max_w = max(lens)
            toks_np = np.zeros((len(wave), max_w), dtype=np.int32)
            for r, (s, width) in enumerate(zip(wave, lens)):
                pos = cursors[s.slot_id]
                toks_np[r, :width] = suffix_queues[s.slot_id][pos : pos + width]
            s_ids = tuple(s.slot_id for s in wave)
            v_lens = tuple(lens) if any(w != max_w for w in lens) else None
            out = model.forward_streams(
                mx.array(toks_np, dtype=mx.int32),
                cache,
                host_token_ids=toks_np,
                ple_packed_caches=self.ple_packed_caches,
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
                    if rmeta is None or s.last_streams is None:
                        continue
                    r_key, r_target_len, r_toks = rmeta
                    if s.next_position != r_target_len:
                        continue
                    ram_deep_publish_meta.pop(s.slot_id, None)
                    self._publish_ram_prefix_snapshot(
                        cache,
                        s,
                        key=r_key,
                        toks=r_toks,
                        target_len=r_target_len,
                        stats=stats,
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
                        and s.next_position > targets_q[0][1]
                    ):
                        targets_q.pop(0)
                    if not targets_q:
                        deep_publish_meta.pop(s.slot_id, None)
                        continue
                    if s.next_position != targets_q[0][1]:
                        continue
                    deep_k, target_len, is_deepest = targets_q.pop(0)
                    if not targets_q:
                        deep_publish_meta.pop(s.slot_id, None)
                    if self.prefix_tree.has_snapshot(deep_k):
                        dmeta[3] = max(committed_depth, target_len // _PREFIX_CHUNK)
                        continue
                    ds_live = self.prefix_disk_store
                    est_qsa, est_snap, est_qsa_d, est_snap_d = (
                        self._estimate_prefix_snapshot_bytes(
                            cache,
                            s.slot_id,
                            prefix_len=target_len,
                            last_streams_row=s.last_streams,
                            disk_store=ds_live,
                            assume_at_target=False,
                        )
                    )
                    est_total = est_qsa + est_snap
                    est_put_disk = (
                        _DISK_PAGE_ALIGN
                        + _align_up_disk(target_len * 4 + est_qsa_d)
                        + _align_up_disk(est_snap_d)
                    )
                    est_snap_disk = _DISK_PAGE_ALIGN + _align_up_disk(est_snap_d)
                    if not is_deepest:
                        if est_qsa > self.prefix_tree.byte_budget:
                            if ds_live is None or target_len < ds_live.min_disk_tokens:
                                continue
                            if est_put_disk > ds_live.disk_byte_budget:
                                stats["disk_oversize_skips"] = (
                                    stats.get("disk_oversize_skips", 0) + 1
                                )
                                continue
                        elif ds_live is None:
                            continue
                        elif est_snap_disk > ds_live.disk_byte_budget:
                            stats["disk_oversize_skips"] = (
                                stats.get("disk_oversize_skips", 0) + 1
                            )
                            continue
                    elif est_total > self.prefix_tree.byte_budget:
                        if ds_live is None:
                            stats["prefix_publish_rejected"] += 1
                            continue
                        if est_put_disk > ds_live.disk_byte_budget:
                            stats["disk_oversize_skips"] = (
                                stats.get("disk_oversize_skips", 0) + 1
                            )
                            stats["prefix_publish_rejected"] += 1
                            continue
                    qsa_snaps, snap_payload = self._capture_prefix_snapshot(
                        cache, s.slot_id, s.last_streams, prefix_len=target_len
                    )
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
                    qsa_bytes = payload_nbytes(qsa_snaps)
                    snap_bytes = payload_nbytes(snap_payload)
                    total_bytes = qsa_bytes + snap_bytes

                    # Intermediate fine-grained checkpoint (`disk_snapshot_stride=2`): keep lightweight QSA KV
                    # in RAM when it fits and demote recurrent GDN+PLE snapshot straight to SSD (`fs-h2bc`).
                    if not is_deepest:
                        if qsa_bytes > self.prefix_tree.byte_budget:
                            if (
                                self.prefix_disk_store is not None
                                and target_len >= self.prefix_disk_store.min_disk_tokens
                            ):
                                tok_chunks = [
                                    deep_toks[
                                        i * _PREFIX_CHUNK : (i + 1) * _PREFIX_CHUNK
                                    ]
                                    for i in range(n_chunks)
                                ]
                                chunk_list = [() for _ in range(n_chunks - 1)] + [
                                    qsa_snaps
                                ]
                                if self.prefix_disk_store.put(
                                    chain_key=deep_k,
                                    parent_chain_key=ROOT_KEY,
                                    first_chunk_key=chain_key(ROOT_KEY, tok_chunks[0]),
                                    start_depth=1,
                                    end_depth=n_chunks,
                                    chunk_tokens=_PREFIX_CHUNK,
                                    tokens=tok_chunks,
                                    chunks=chunk_list,
                                    snapshot=snap_payload,
                                    payload_bytes=total_bytes,
                                ):
                                    stats["prefix_published"] += 1
                                    dmeta[3] = max(committed_depth, n_chunks)
                            continue
                        new_keys: list[str] = []
                        parent_k: str | None = None
                        ok_ins = True
                        for d_idx in range(1, n_chunks + 1):
                            c_toks = deep_toks[
                                (d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK
                            ]
                            c_payload = qsa_snaps if d_idx == n_chunks else ()
                            nk = self.prefix_tree.insert(
                                parent=parent_k,
                                depth=d_idx,
                                tokens=c_toks,
                                chunk=c_payload,
                            )
                            if nk is None:
                                ok_ins = False
                                break
                            if d_idx > committed_depth:
                                new_keys.append(nk)
                            parent_k = nk
                        if not ok_ins or parent_k is None:
                            if new_keys:
                                self.prefix_tree.rollback_keys(new_keys)
                            continue
                        ok_dem = self.prefix_tree.demote_snapshot_to_disk(
                            parent_k,
                            snapshot=snap_payload,
                            session_tokens=session_total_len,
                        )
                        if ok_dem:
                            stats["prefix_published"] += 1
                            dmeta[3] = max(committed_depth, n_chunks)
                        elif new_keys:
                            self.prefix_tree.rollback_keys(new_keys)
                        continue

                    if (
                        total_bytes > self.prefix_tree.byte_budget
                        and self.prefix_disk_store is not None
                    ):
                        tok_chunks = [
                            deep_toks[
                                i * _PREFIX_CHUNK : (i + 1) * _PREFIX_CHUNK
                            ]
                            for i in range(n_chunks)
                        ]
                        chunk_list = [() for _ in range(n_chunks - 1)] + [
                            qsa_snaps
                        ]
                        ok_disk = self.prefix_disk_store.put(
                            chain_key=deep_k,
                            parent_chain_key=ROOT_KEY,
                            first_chunk_key=chain_key(ROOT_KEY, tok_chunks[0]),
                            start_depth=1,
                            end_depth=n_chunks,
                            chunk_tokens=_PREFIX_CHUNK,
                            tokens=tok_chunks,
                            chunks=chunk_list,
                            snapshot=snap_payload,
                            payload_bytes=total_bytes,
                        )
                        if ok_disk:
                            stats["prefix_published"] += 1
                        else:
                            stats["prefix_publish_rejected"] += 1
                        continue
                    inserted_keys: list[str] = []
                    parent_k = None
                    ok_ins = True
                    for d_idx in range(1, n_chunks + 1):
                        c_toks = deep_toks[(d_idx - 1) * _PREFIX_CHUNK : d_idx * _PREFIX_CHUNK]
                        c_payload = qsa_snaps if d_idx == n_chunks else ()
                        nk = self.prefix_tree.insert(
                            parent=parent_k,
                            depth=d_idx,
                            tokens=c_toks,
                            chunk=c_payload,
                        )
                        if nk is None:
                            ok_ins = False
                            break
                        if d_idx > committed_depth:
                            inserted_keys.append(nk)
                        parent_k = nk
                    if not ok_ins or parent_k is None:
                        if inserted_keys:
                            self.prefix_tree.rollback_keys(inserted_keys)
                        stats["prefix_publish_rejected"] += 1
                        continue
                    ok_att = self.prefix_tree.attach_snapshot(
                        parent_k,
                        snap_payload,
                        rollback_keys_on_fail=inserted_keys,
                    )
                    if ok_att:
                        stats["prefix_published"] += 1
                    else:
                        stats["prefix_publish_rejected"] += 1
        if len(window_slots) == 1 and all(
            lc.b_slots == 1 for lc in cache.layers if isinstance(lc, BatchQSAKVCache)
        ):
            cache.release_prefill_pooled_bf16()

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
    ) -> list[GenerationItem]:
        n_docs = len(prompt_ids_list)
        if n_docs == 0:
            return []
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
        if trace is not None and gov is None:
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
        use_dom_batch = (
            domains is not None
            and homogeneous_domain_batching is not False
            and eff_b_slots >= 2
        )
        eff_slc_b_star: int | None = None
        eff_micro_b = eff_b_slots
        if use_dom_batch:
            from fast_shared.batch_group import group_homogeneous_domain_indices

            if slc_b_star is not None:
                if isinstance(slc_b_star, bool) or not isinstance(slc_b_star, (int, np.integer)):
                    raise ValueError(
                        f"slc_b_star must be a positive integer or None, got {slc_b_star!r}"
                    )
                eff_slc_b_star = int(slc_b_star) if int(slc_b_star) >= 1 else None
            else:
                eff_slc_b_star = _resolve_slc_b_star(model)
            eff_micro_b = (
                max(1, min(eff_b_slots, eff_slc_b_star))
                if eff_slc_b_star is not None and eff_slc_b_star >= 1
                else eff_b_slots
            )
            base_order = group_homogeneous_domain_indices(
                domains,
                max_micro_batch=eff_micro_b,
                lengths=[len(p) for p in prompt_ids_list],
                sort_by_length=True,
            )
            stats["homogeneous_domain_batching"] = True
            stats["slc_b_star"] = eff_slc_b_star
            stats["slc_micro_batch_cap"] = eff_micro_b
            if eff_micro_b < eff_b_slots:
                stats["slc_clamp_reason"] = (
                    f"slc_b_star={eff_slc_b_star} < admitted_b_slots={eff_b_slots}"
                )
            else:
                stats.setdefault("slc_clamp_reason", None)
        else:
            stats.setdefault("homogeneous_domain_batching", False)
            stats.setdefault("slc_b_star", None)
            stats.setdefault("slc_micro_batch_cap", None)
            stats.setdefault("slc_clamp_reason", None)
            base_order = compute_rolling_doc_order(
                prompt_ids_list, b_slots=eff_b_slots, sort_by_length=True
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

        def _maybe_b1_handoff(cur_active: list[_SlotState]) -> bool:
            nonlocal mtp_tail_checked
            if run.pending or len(cur_active) != 1:
                return False
            sole = cur_active[0]
            if sole.ff_q or sole.pending_input is not None or sole.finished:
                return False
            if self._b1_handoff_fn is not None:
                doc_idx = sole.doc_index
                results[doc_idx] = self._b1_handoff_fn(self, sole.slot_id)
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
            results[doc_idx] = run_decode_mtp(
                self.engine,
                b1_state,
                draft_k=draft_k,
                adaptive_circuit_breaker=(self.speculative in (None, "auto")),
                ple_packed_caches=self.ple_packed_caches,
                suffix_drafter=eff_suffix_drafter,
                preserve_session=preserve_sess,
            )
            stats["b1_handoffs"] += 1
            stats["b1_mtp_handoffs"] += 1
            return True

        try:
            while True:
                # 1. Admit / refill window when threshold reached.
                free_ids = [i for i, slot in enumerate(run.slots) if slot is None]
                n_active = eff_b_slots - len(free_ids)
                can_admit_slc = (
                    not use_dom_batch
                    or eff_slc_b_star is None
                    or n_active == 0
                    or n_active < eff_slc_b_star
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
                                slc_b_star=eff_slc_b_star,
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
                        rng_seed = (
                            None
                            if seed is None
                            else (int(seed) if phase == "answer" else int(seed) ^ 0x51A7)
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
                                            slot.finish_reason = "stop"
                                            slot.finished = True
                                        elif slot.remaining_tokens <= 0:
                                            slot.finish_reason = (
                                                "stop"
                                                if matcher.is_accepting()
                                                else "length"
                                            )
                                            slot.finished = True
                                elif stop_pos == 0:
                                    slot.finish_reason = "stop"
                                    slot.finished = True
                        if slot.remaining_tokens <= 0 and not slot.finished:
                            slot.finish_reason = (
                                "stop"
                                if (matcher is not None and matcher.is_accepting())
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
                        slot.finish_reason = "stop"
                        slot.finished = True
                        any_finished = True
                        continue
                    if slot.remaining_tokens <= 0:
                        slot.finish_reason = (
                            "stop"
                            if (
                                slot.matcher is not None
                                and slot.matcher.is_accepting()
                            )
                            else "length"
                        )
                        slot.finished = True
                        any_finished = True
                        continue
                    if slot.matcher is not None and self._enable_mid_ff:
                        raw_ff = list(slot.matcher.compute_ff_tokens())
                        if raw_ff:
                            free_cap = max(0, pass_capacity - slot.next_position)
                            ff_limit = min(slot.remaining_tokens, free_cap)
                            stop_pos = None
                            for j, tid in enumerate(raw_ff):
                                if int(tid) in slot.stop_ids:
                                    stop_pos = j
                                    break
                            if stop_pos == 0:
                                slot.finish_reason = "stop"
                                slot.finished = True
                                any_finished = True
                                continue
                            cand = (
                                raw_ff[:stop_pos]
                                if stop_pos is not None
                                else raw_ff
                            )
                            cand = [int(t) for t in cand[:ff_limit]]
                            if cand:
                                vsz_ff = int(getattr(self.engine.tokenizer, "vocab_size", 0) or 0) or None
                                if consume_tokens_non_poisoning(
                                    slot.matcher, cand, allow_guard_fail_open=True, vocab_size=vsz_ff
                                ):
                                    accepted = cand
                                else:
                                    accepted = []
                                    for tok_f in cand:
                                        if not consume_tokens_non_poisoning(
                                            slot.matcher, [tok_f], allow_guard_fail_open=True, vocab_size=vsz_ff
                                        ):
                                            break
                                        accepted.append(tok_f)
                                n_acc = len(accepted)
                                if n_acc > 0:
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
                                        slot.finish_reason = "loop"
                                        slot.finished = True
                                        any_finished = True
                                        continue
                                    slot.output_ids.extend(accepted)
                                    slot.remaining_tokens -= len(accepted)
                                    stats["ff_tokens"] += len(accepted)
                                    if slot.matcher.is_stopped():
                                        slot.finish_reason = "stop"
                                        slot.finished = True
                                        any_finished = True
                                        continue
                                    if slot.remaining_tokens <= 0:
                                        slot.finish_reason = (
                                            "stop"
                                            if slot.matcher.is_accepting()
                                            else "length"
                                        )
                                        slot.finished = True
                                        any_finished = True
                                        continue
                                    slot.ff_q.extend(accepted)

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
                    argmax_batch_fn = getattr(model.lm_head, "argmax_batch", None)
                    has_grammar = any(s.helper is not None for s in sample_slots)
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
                    batch_argmax_host: list[int] | None = None
                    batch_stats_host: list[list[float]] | None = None
                    batch_topk_stats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
                    batch_logits: Any = None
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

                for slot in sample_slots:
                    if slot.finished:
                        self._finalize_slot(slot, results, run)

                active_slots = [slot for slot in run.slots if slot is not None]
                if not active_slots:
                    continue

                # 4. Tail drain (`exact=False`) when no docs await admission, narrow tail, and >= 3 queued FF.
                if (
                    not run.pending
                    and 0 < len(active_slots) <= self.tail_ff_max_b
                    and self.max_ff_drain > 1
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
                            out = model.forward_streams(
                                mx.array(toks_np, dtype=mx.int32),
                                cache,
                                host_token_ids=toks_np,
                                ple_packed_caches=self.ple_packed_caches,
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

                # 5. Normal stepwise advance (`T = 1`, `exact = True`).
                adv_slots: list[_SlotState] = []
                adv_toks: list[int] = []
                adv_from_ff: list[bool] = []
                for slot in active_slots:
                    if slot.pending_input is not None:
                        adv_slots.append(slot)
                        adv_toks.append(slot.pending_input)
                        adv_from_ff.append(False)
                    elif slot.ff_q:
                        adv_slots.append(slot)
                        adv_toks.append(slot.ff_q[0])
                        adv_from_ff.append(True)

                if adv_slots:
                    toks_np = np.asarray([[t] for t in adv_toks], dtype=np.int32)
                    s_ids = tuple(s.slot_id for s in adv_slots)
                    out = model.forward_streams(
                        mx.array(toks_np, dtype=mx.int32),
                        cache,
                        host_token_ids=toks_np,
                        ple_packed_caches=self.ple_packed_caches,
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

                if self._after_wave_hook is not None:
                    self._after_wave_hook(self)
        finally:
            self._active_pass = None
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
                slot.finish_reason = "stop"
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
            slot.finish_reason = "stop"
            slot.finished = True
            return
        if slot.remaining_tokens <= 0:
            slot.finish_reason = (
                "stop"
                if (slot.matcher is not None and slot.matcher.is_accepting())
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
    ) -> GenerationBatchResult:
        """Generate a finite batch of prompts with continuous slot refill, in input order."""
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
            "prefix_hits": 0,
            "prefix_misses": 0,
            "prefix_reused_tokens": 0,
            "prefix_published": 0,
            "prefix_publish_rejected": 0,
            "disk_oversize_skips": 0,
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

        with self.engine._lock:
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
                stats["prompt_tokens"] = sum(it.prompt_tokens for it in items)
                stats["completion_tokens"] = sum(it.completion_tokens for it in items)
                stats["thinking_tokens"] = 0
                stats["answer_tokens"] = sum(it.answer_tokens for it in items)
                stats["protocol_tokens"] = 0
                stats["valid_json_count"] = sum(1 for it in items if it.valid_json)
                stats["valid_schema_count"] = sum(1 for it in items if it.valid_schema)
                stats["ple_cache"] = self.ple_cache_stats()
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
            stats["prompt_tokens"] = sum(it.prompt_tokens for it in out_items)
            stats["completion_tokens"] = sum(it.completion_tokens for it in out_items)
            stats["thinking_tokens"] = sum(it.thinking_tokens for it in out_items)
            stats["answer_tokens"] = sum(it.answer_tokens for it in out_items)
            stats["protocol_tokens"] = sum(it.protocol_tokens for it in out_items)
            stats["valid_json_count"] = sum(1 for it in out_items if it.valid_json)
            stats["valid_schema_count"] = sum(1 for it in out_items if it.valid_schema)
            stats["ple_cache"] = self.ple_cache_stats()
            if self.use_placement_sparse == "auto":
                caps = probe_sparse_kv_capabilities()
                stats["sparse_kv"] = {
                    "active": False,
                    "requested": "auto",
                    "hardware_available": caps.available,
                    "reason": "qsa_kv_requires_qsa_scatter_promotion",
                }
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
    "continue_b1_state",
]
