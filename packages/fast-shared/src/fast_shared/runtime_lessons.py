"""Cross-silicon Apple M4 (Apple9) & M5+ (Apple10/NAX) runtime lessons & dynamic policy engine.

Codifies empirically validated production invariants shared across Apple Silicon inference,
training, and RLVR workflows (100% pure Python + NumPy, zero GPU/ANE execution on import):

1. **Auto-RAM & Working-Set Sizing (Lesson 1 — ``recommend_silicon_budget``):**
   Enforces the strict ``<= 80%`` unified-memory wired ceiling and adapts MLX memory/cache limits,
   batch size, sequence pack length, and gradient accumulation across ``16 GB``, ``24 GB`` Base M5,
   and ``>= 36 GB`` M4 Pro / Max hosts so training and extraction avoid the macOS UMA swap/OOM cliff.
2. **Deterministic FFD Sequence Packing & Shared-System Deduplication (Lesson 6 — ``pack_sequences_ffd`` & ``pack_encoder_batches``):**
   Packs variable-length causal or bidirectional token sequences into fixed-capacity bins via
   First-Fit-Decreasing (FFD) with per-segment RoPE ``position_ids`` resets, ``segment_ids``,
   NaN-free block-diagonal masks, and optional shared-system-prompt prefix deduplication.
3. **Batch-Regime Speculative Policy Guard (Lesson 7 — ``select_speculative_policy``):**
   Encodes chipset-aware Apple9/Apple10 NAX thresholds: enables MTP at ``B == 1`` (and ``2 <= B <= 4``
   with ``draft_k=2`` on ``Apple9`` only), disables MTP on ``Apple10+ NAX`` for ``B >= 2`` and across
   all silicon for ``B >= 5`` (where ``B=8`` regresses to ``0.56x``), and enables prefix-tree KV +
   tree-mask verification when ``shared_prefix_tokens >= 32`` and ``num_candidates >= 2``.
4. **Disaggregated GPU Actor + ANE Critic Coordinator (``DisaggregatedCriticBudget`` / ``validate_grpo_ane_offload``):**
   Verifies ``0.0 GB`` critic Metal allocation, enforces ``actor_gpu_gb + ane_mapped_gb <= 0.80 * host_mem_gb``,
   computes remaining GPU actor headroom, and builds the pipelined ANE critic microbatch schedule.
5. **Unified Runtime Policy (``DynamicSiliconPolicy`` / ``resolve_dynamic_execution_plan``):**
   Executes all lessons dynamically both per-host on init (via ``probe_host_hardware()`` by default)
   and per-call on ``(batch_size, seq_len, shared_prefix_tokens, num_candidates, temperature, mtp_mode)``,
   combining chipset (``Apple9`` vs ``Apple10+ NAX``), RAM tier (``<= 24 GB`` vs ``>= 36 GB``),
   OS gates (``< 26.2``, ``>= 26.4``, ``>= 27.2.1``), lazy ``mtp_mode="auto"`` drafter gating,
   and promotion-gated ANE backend selection (``"coreml_mil"`` vs ``"coreai"``).
"""

from __future__ import annotations

from contextlib import contextmanager
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import ctypes
from dataclasses import dataclass
import fcntl
import gc
import importlib
import math
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Literal

import numpy as np

from .hw_check import parse_version_tuple, probe_host_hardware, supports_apple10_nax

ProfileMode = Literal["backfill", "interactive"]
ThermalLevel = Literal["nominal", "fair", "serious", "critical"]
MemoryPressureLevel = Literal["normal", "warning", "critical", "unknown"]
ThrottleTier = Literal["none", "mild", "warn", "critical"]

WIRED_MEMORY_CEILING_FRACTION: float = 0.80
_DECIMAL_GB: int = 1_000_000_000
_BINARY_GIB: int = 1 << 30
MIN_SHARED_PREFIX_TOKENS: int = 32
MASK_NEG_VAL_FP16: float = -65504.0
DEFAULT_MLX_CACHE_LIMIT_MB: int = 256
DEFAULT_SHED_COOLDOWN_SEC: float = 5.0
MACOS_F_NOCACHE: int = 48
MACOS_F_RDAHEAD: int = 45
DISPATCH_MEMORYPRESSURE_NORMAL: int = 1
DISPATCH_MEMORYPRESSURE_WARN: int = 2
DISPATCH_MEMORYPRESSURE_CRITICAL: int = 4
VALID_WORKLOADS: tuple[str, ...] = ("extraction", "qlora", "encoder_train", "grpo")
VALID_MTP_MODES: tuple[str, ...] = ("auto", "on", "off")
VALID_PROFILES: tuple[str, ...] = ("backfill", "interactive")
APPLE10_FUSED_SWA_SDPA_SEQ_LENS: tuple[int, ...] = (384, 512)

_TIGHT_CAP_THRESHOLD_GB: float = 15.0
_HIGH_CAP_THRESHOLD_GB: float = 26.0
_GRPO_ANE_RESERVE_GB: float = 1.2
_MTP_DRAFTER_ESTIMATED_MB: float = 150.0


class _ImplicitBackfillProfile(str):
    """Sentinel default `'backfill'` string distinguishing omitted vs explicit `profile` kwargs."""


_DEFAULT_PROFILE: Any = _ImplicitBackfillProfile("backfill")


def _normalize_profile(profile: str | None, *, default: str = "backfill") -> str:
    raw = default if profile is None else str(profile).strip().lower()
    if raw not in VALID_PROFILES:
        raise ValueError(f"Unsupported profile={profile!r}; choose from {VALID_PROFILES}")
    return raw


def _validate_positive_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return val


def _validate_non_negative_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return val


def _floor_4dp(value: float) -> float:
    """Round downward to 4 decimal places so ceilings never exceed exact mathematical bounds."""
    return math.floor((float(value) + 1e-12) * 10000.0) / 10000.0


def _align_up(value: int, multiple: int) -> int:
    if multiple <= 1:
        return int(value)
    return ((int(value) + int(multiple) - 1) // int(multiple)) * int(multiple)


def _version_ge(lhs: tuple[int, ...], rhs: tuple[int, ...]) -> bool:
    if not lhs or not rhs:
        return False
    n = max(len(lhs), len(rhs))
    a = lhs + (0,) * (n - len(lhs))
    b = rhs + (0,) * (n - len(rhs))
    return a >= b


# ---------------------------------------------------------------------------
# 1. Lesson 1: Hardware-Aware Working-Set & Batch Sizing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SiliconBudget:
    """Hardware-aware unified-memory and batching budget for an Apple Silicon workload."""

    workload: str
    host_mem_gb: float
    wired_ceiling_gb: float
    effective_cap_gb: float
    memory_limit_gb: float
    cache_limit_gb: float
    batch_size: int
    seq_pack_len: int
    grad_accum: int
    ckpt_tokens: int
    tier: str
    notes: str

    @property
    def pack_len(self) -> int:
        """Alias for :attr:`seq_pack_len`."""
        return self.seq_pack_len

    def to_dict(self) -> dict[str, Any]:
        """Serialize budget parameters to a JSON-friendly dictionary."""
        return {
            "workload": self.workload,
            "host_mem_gb": self.host_mem_gb,
            "wired_ceiling_gb": self.wired_ceiling_gb,
            "effective_cap_gb": self.effective_cap_gb,
            "memory_limit_gb": self.memory_limit_gb,
            "cache_limit_gb": self.cache_limit_gb,
            "batch_size": self.batch_size,
            "seq_pack_len": self.seq_pack_len,
            "grad_accum": self.grad_accum,
            "ckpt_tokens": self.ckpt_tokens,
            "tier": self.tier,
            "notes": self.notes,
        }


def recommend_silicon_budget(
    host_mem_gb: float,
    metal_working_set_gb: float | None = None,
    workload: str = "extraction",
    *,
    wired_ceiling_fraction: float = WIRED_MEMORY_CEILING_FRACTION,
) -> SiliconBudget:
    """Recommend wired-safe MLX memory/cache limits, batch size, and pack length.

    Strictly enforces the ``<= 80%`` unified-memory wired ceiling:
    ``effective_cap_gb = min(0.80 * host_mem_gb, metal_working_set_gb or 0.80 * host_mem_gb)``.

    Tier targets:
      - ``<= 16 GB`` (``effective_cap_gb < 15.0 GB``, tight): conservative limits (``extraction B=64``,
        ``qlora pack_len=512, grad_accum=4``).
      - ``24 GB`` Base M5 (``effective_cap_gb = 19.2 GB``, standard): ``memory_limit_gb=19.2``,
        ``cache_limit_gb=1.5``, ``extraction B=128``, ``qlora pack_len=1024, grad_accum=2``.
      - ``>= 36 GB`` M4 Pro / Max (``effective_cap_gb >= 26.0 GB``, high): ``memory_limit_gb=24.0``,
        ``cache_limit_gb=2.0``, ``extraction B=256``, ``qlora pack_len=2048, grad_accum=1``.

    Args:
        host_mem_gb: Total unified host RAM in GB (e.g. ``16.0``, ``24.0``, ``36.0``, ``48.0``).
        metal_working_set_gb: Optional Metal ``maxRecommendedWorkingSetSize`` in GB.
            ``None`` or ``0.0`` falls back to ``wired_ceiling_fraction * host_mem_gb``.
        workload: One of ``"extraction"``, ``"qlora"``, ``"encoder_train"``, or ``"grpo"``.
        wired_ceiling_fraction: Maximum fraction of unified RAM allowed to be wired
            (must satisfy ``0 < wired_ceiling_fraction <= 0.80``).

    Returns:
        Frozen :class:`SiliconBudget` with wired-safe limits and workload-tuned dimensions.
    """
    host_gb = _validate_positive_finite("host_mem_gb", host_mem_gb)
    frac = _validate_positive_finite("wired_ceiling_fraction", wired_ceiling_fraction)
    if frac > WIRED_MEMORY_CEILING_FRACTION + 1e-12:
        raise ValueError(
            f"wired_ceiling_fraction must be <= {WIRED_MEMORY_CEILING_FRACTION}, got {wired_ceiling_fraction!r}"
        )

    wl = str(workload).strip().lower()
    if wl not in VALID_WORKLOADS:
        raise ValueError(f"Unsupported workload={workload!r}; choose from {VALID_WORKLOADS}")

    wired_ceiling_gb = _floor_4dp(frac * host_gb)

    if metal_working_set_gb is None:
        effective_cap_gb = wired_ceiling_gb
    else:
        metal_gb = _validate_non_negative_finite("metal_working_set_gb", metal_working_set_gb)
        if metal_gb == 0.0:
            effective_cap_gb = wired_ceiling_gb
        else:
            effective_cap_gb = _floor_4dp(min(wired_ceiling_gb, metal_gb))

    if effective_cap_gb < _TIGHT_CAP_THRESHOLD_GB:
        tier = "tight"
    elif effective_cap_gb < _HIGH_CAP_THRESHOLD_GB:
        tier = "standard"
    else:
        tier = "high"

    if tier == "tight":
        base_mem_limit_gb = effective_cap_gb
        raw_cache_gb = 1.5
        if wl == "extraction":
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 64, 1024, 1, 0
        elif wl == "qlora":
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 1, 512, 4, 256
        elif wl == "encoder_train":
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 8, 512, 2, 512
        else:  # grpo
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 4, 512, 4, 256
    elif tier == "standard":
        base_mem_limit_gb = _floor_4dp(min(22.0 if host_gb > 24.0 else 19.2, effective_cap_gb))
        raw_cache_gb = 1.5
        if wl == "extraction":
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 128, 2048, 1, 0
        elif wl == "qlora":
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 1, 1024, 2, 512
        elif wl == "encoder_train":
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 16, 512, 1, 0
        else:  # grpo
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 8, 1024, 2, 512
    else:  # high (>= 36 GB / effective_cap_gb >= 26.0 GB)
        base_mem_limit_gb = _floor_4dp(min(24.0, effective_cap_gb))
        raw_cache_gb = 2.0
        if wl == "extraction":
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 256, 2048, 1, 0
        elif wl == "qlora":
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 1, 2048, 1, 4096
        elif wl == "encoder_train":
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 32, 512, 1, 0
        else:  # grpo
            batch_size, seq_pack_len, grad_accum, ckpt_tokens = 16, 2048, 1, 2048

    # For disaggregated GRPO (GPU actor + ANE critic), ensure >= 1.2 GB remains below effective_cap_gb.
    if wl == "grpo":
        ane_reserve = min(_GRPO_ANE_RESERVE_GB, _floor_4dp(0.10 * effective_cap_gb))
        memory_limit_gb = _floor_4dp(max(0.25, min(base_mem_limit_gb, effective_cap_gb - ane_reserve)))
    else:
        memory_limit_gb = base_mem_limit_gb

    cache_limit_gb = _floor_4dp(min(raw_cache_gb, max(0.0625, 0.10 * memory_limit_gb)))

    notes = (
        f"tier={tier} workload={wl}: effective_cap={effective_cap_gb:.2f} GB "
        f"(<= {int(round(frac * 100))}% of {host_gb:.1f} GB UMA = {wired_ceiling_gb:.2f} GB), "
        f"mem_limit={memory_limit_gb:.2f} GB, cache={cache_limit_gb:.3f} GB, "
        f"batch={batch_size}, pack_len={seq_pack_len}, grad_accum={grad_accum}."
    )
    return SiliconBudget(
        workload=wl,
        host_mem_gb=host_gb,
        wired_ceiling_gb=wired_ceiling_gb,
        effective_cap_gb=effective_cap_gb,
        memory_limit_gb=memory_limit_gb,
        cache_limit_gb=cache_limit_gb,
        batch_size=batch_size,
        seq_pack_len=seq_pack_len,
        grad_accum=grad_accum,
        ckpt_tokens=ckpt_tokens,
        tier=tier,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 2. Lesson 6: Deterministic FFD Sequence Packing & Shared-System Deduplication
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackedSegmentSpan:
    """Location and original provenance of one packed sequence segment inside a bin."""

    orig_index: int
    start: int
    end: int
    position_offset: int
    length: int


@dataclass(frozen=True)
class PackedSequenceBin:
    """One fixed-capacity FFD packed token bin with segment/position and mask metadata."""

    input_ids: np.ndarray
    position_ids: np.ndarray
    segment_ids: np.ndarray
    item_indices: tuple[int, ...]
    segment_spans: tuple[PackedSegmentSpan, ...]
    real_tokens: int
    bin_len: int
    shared_prefix_len: int = 0
    attention_mask: np.ndarray | None = None

    @property
    def num_examples(self) -> int:
        return len(self.item_indices)

    @property
    def utilization(self) -> float:
        return float(self.real_tokens) / float(max(1, self.bin_len))


@dataclass(frozen=True)
class PackedSequenceResult:
    """Complete deterministic FFD packing plan with optional shared-system prefix deduplication."""

    bins: tuple[PackedSequenceBin, ...]
    max_seq_len: int
    shared_prefix_ids: np.ndarray
    shared_prefix_len: int
    num_sequences: int
    num_bins: int
    logical_tokens: int
    packed_real_tokens: int
    packed_total_tokens: int
    effective_compute_tokens: int
    deduplicated_tokens: int
    packing_efficiency: float
    pad_savings_ratio: float


@dataclass(frozen=True)
class PackedEncoderBatch:
    """Stacked 2D bidirectional FFD packed batch ready for encoder fine-tuning or scoring."""

    input_ids: np.ndarray
    position_ids: np.ndarray
    segment_ids: np.ndarray
    cls_positions: np.ndarray
    item_indices: tuple[int, ...]
    token_spans: tuple[tuple[int, int, int], ...]
    attention_mask: np.ndarray | None
    num_items: int
    num_bins: int
    bin_width: int
    real_tokens: int
    padded_tokens: int
    packing_efficiency: float
    unpacked_padded_tokens: int


def _to_int32_1d_list(sequences: Sequence[Sequence[int] | np.ndarray]) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for idx, seq in enumerate(sequences):
        arr = np.asarray(seq, dtype=np.int32)
        if arr.ndim != 1:
            raise ValueError(f"Sequence at index {idx} must be 1D, got shape {arr.shape}")
        if arr.size == 0:
            raise ValueError(f"Sequence at index {idx} must be non-empty")
        out.append(arr)
    return out


def find_common_prefix_len(
    sequences: Sequence[Sequence[int] | np.ndarray],
    *,
    min_prefix_len: int = MIN_SHARED_PREFIX_TOKENS,
    prompt_lens: Sequence[int] | None = None,
    require_multiple: bool = True,
) -> int:
    """Return longest common leading token prefix length ``>= min_prefix_len``, else ``0``.

    Guarantees at least one suffix token remains in every sequence (and when ``prompt_lens``
    is provided, stops strictly before every example's first answer predictor ``prompt_len - 1``).
    """
    if int(min_prefix_len) <= 0:
        raise ValueError(f"min_prefix_len must be positive, got {min_prefix_len!r}")
    if not sequences:
        return 0
    if require_multiple and len(sequences) < 2:
        return 0

    arrs = _to_int32_1d_list(sequences)
    if prompt_lens is not None:
        if len(prompt_lens) != len(arrs):
            raise ValueError(
                f"prompt_lens length ({len(prompt_lens)}) must match sequences length ({len(arrs)})"
            )
        caps: list[int] = []
        for idx, (arr, plen) in enumerate(zip(arrs, prompt_lens)):
            p = int(plen)
            if p < 1 or p > int(arr.size):
                raise ValueError(
                    f"prompt_lens[{idx}]={p} out of valid range [1, {int(arr.size)}]"
                )
            caps.append(min(p - 1, int(arr.size) - 1))
        max_cap = min(caps)
    else:
        max_cap = min(int(arr.size) - 1 for arr in arrs)

    if max_cap < int(min_prefix_len):
        return 0

    ref = arrs[0][:max_cap]
    common = max_cap
    for arr in arrs[1:]:
        diff_idx = np.flatnonzero(arr[:common] != ref[:common])
        if diff_idx.size > 0:
            common = int(diff_idx[0])
        if common < int(min_prefix_len):
            return 0
    return common if common >= int(min_prefix_len) else 0


def build_block_diagonal_mask(
    segment_ids: np.ndarray | Sequence[int],
    *,
    causal: bool = True,
    shared_prefix_len: int = 0,
    position_ids: np.ndarray | Sequence[int] | None = None,
    window_size: int | None = None,
    additive: bool = False,
    neg_value: float = MASK_NEG_VAL_FP16,
    dtype: Any = np.float16,
) -> np.ndarray:
    """Construct a block-diagonal segment attention mask (boolean or FP16-safe additive).

    Enforces three invariants:
      - Real tokens (``segment_id >= 0``) attend only within their own segment (and causally
        ``k <= q`` when ``causal=True``, optionally clipped to ``window_size``).
      - When ``shared_prefix_len > 0``, real tokens also attend to the leading prefix columns
        ``[0, shared_prefix_len)`` (clipped by ``window_size`` via ``position_ids`` if set).
      - Pad tokens (``segment_id < 0``) never attend to real or prefix tokens and retain strict
        diagonal self-attention so downstream softmax never encounters an all-masked row.
    """
    pfx_len = int(shared_prefix_len)
    if pfx_len < 0:
        raise ValueError(f"shared_prefix_len must be non-negative, got {shared_prefix_len!r}")
    if window_size is not None and int(window_size) <= 0:
        raise ValueError(f"window_size must be positive when set, got {window_size!r}")

    seg_arr = np.asarray(segment_ids, dtype=np.int32)
    if seg_arr.ndim == 1:
        seg_2d = seg_arr[None, :]
        squeeze_batch = True
    elif seg_arr.ndim == 2:
        seg_2d = seg_arr
        squeeze_batch = False
    else:
        raise ValueError(f"segment_ids must be 1D or 2D, got shape {seg_arr.shape}")

    bsz, seq_len = int(seg_2d.shape[0]), int(seg_2d.shape[1])
    q_idx = np.arange(seq_len, dtype=np.int32)[None, :, None]
    k_idx = np.arange(seq_len, dtype=np.int32)[None, None, :]

    is_real_q = seg_2d[:, :, None] >= 0
    same_real_seg = (seg_2d[:, :, None] == seg_2d[:, None, :]) & is_real_q

    if causal:
        body_ok = same_real_seg & (q_idx >= k_idx)
        if window_size is not None:
            body_ok = body_ok & (q_idx < (k_idx + int(window_size)))
    else:
        body_ok = same_real_seg
        if window_size is not None:
            body_ok = body_ok & (np.abs(q_idx - k_idx) < int(window_size))

    # Diagonal self-attention for pad rows prevents NaN under -inf softmax while isolating pad tokens.
    pad_self = (~is_real_q) & (q_idx == k_idx)
    body_ok = body_ok | pad_self

    if pfx_len > 0:
        if window_size is not None:
            if position_ids is not None:
                pos_arr = np.asarray(position_ids, dtype=np.int32)
                pos_2d = pos_arr[None, :] if pos_arr.ndim == 1 else pos_arr
                if pos_2d.shape != (bsz, seq_len):
                    raise ValueError(
                        f"position_ids shape {pos_arr.shape} does not match segment_ids shape {seg_arr.shape}"
                    )
            else:
                pos_2d = np.broadcast_to(
                    np.arange(pfx_len, pfx_len + seq_len, dtype=np.int32)[None, :], (bsz, seq_len)
                )
            k_pfx = np.arange(pfx_len, dtype=np.int32)[None, None, :]
            q_pos = pos_2d[:, :, None]
            w = int(window_size)
            pfx_ok = is_real_q & (q_pos >= k_pfx) & (q_pos < (k_pfx + w))
        else:
            pfx_ok = np.broadcast_to(is_real_q, (bsz, seq_len, pfx_len)).copy()
        allowed = np.concatenate([pfx_ok, body_ok], axis=-1)
    else:
        allowed = body_ok

    if additive:
        out_dt = np.dtype(dtype)
        zero = np.asarray(0.0, dtype=out_dt)
        neg = np.asarray(float(neg_value), dtype=out_dt)
        result = np.where(allowed, zero, neg)
    else:
        result = allowed

    if squeeze_batch:
        return result[0]
    return result[:, None, :, :]


def _ffd_assign_bins(lengths: Sequence[int], max_seq_len: int) -> list[list[int]]:
    """Deterministic First-Fit-Decreasing (FFD) bin assignment over item indices.

    Items are sorted by ``(-length, orig_idx)`` for stability. Oversized items
    (``length > max_seq_len``) are placed intact in singleton bins without truncation.
    """
    order = sorted(range(len(lengths)), key=lambda idx: (-int(lengths[idx]), idx))
    bins: list[list[int]] = []
    used: list[int] = []
    cap = int(max_seq_len)

    for orig_idx in order:
        item_len = int(lengths[orig_idx])
        if item_len > cap:
            bins.append([orig_idx])
            used.append(item_len)
            continue
        placed = False
        for bi in range(len(bins)):
            if used[bi] + item_len <= cap:
                bins[bi].append(orig_idx)
                used[bi] += item_len
                placed = True
                break
        if not placed:
            bins.append([orig_idx])
            used.append(item_len)
    return bins


def pack_sequences_ffd(
    sequences: Sequence[Sequence[int] | np.ndarray],
    max_seq_len: int,
    *,
    pad_token_id: int = 0,
    pad_to_max: bool = True,
    pad_multiple: int = 1,
    dedup_shared_prefix: bool = False,
    min_shared_prefix_len: int = MIN_SHARED_PREFIX_TOKENS,
    prompt_lens: Sequence[int] | None = None,
    causal: bool = True,
    window_size: int | None = None,
    include_mask: bool = True,
) -> PackedSequenceResult:
    """Pack variable-length token sequences into capacity-``max_seq_len`` bins via deterministic FFD.

    Supports per-segment RoPE ``position_ids`` resets, block-diagonal segment causal/bidirectional
    masks, tile-multiple padding, and optional shared-system-prompt prefix deduplication.
    """
    cap = int(max_seq_len)
    if cap <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len!r}")
    pmult = int(pad_multiple)
    if pmult <= 0:
        raise ValueError(f"pad_multiple must be positive, got {pad_multiple!r}")
    if int(min_shared_prefix_len) <= 0:
        raise ValueError(f"min_shared_prefix_len must be positive, got {min_shared_prefix_len!r}")
    if window_size is not None and int(window_size) <= 0:
        raise ValueError(f"window_size must be positive when set, got {window_size!r}")

    if not sequences:
        return PackedSequenceResult(
            bins=(),
            max_seq_len=cap,
            shared_prefix_ids=np.empty((0,), dtype=np.int32),
            shared_prefix_len=0,
            num_sequences=0,
            num_bins=0,
            logical_tokens=0,
            packed_real_tokens=0,
            packed_total_tokens=0,
            effective_compute_tokens=0,
            deduplicated_tokens=0,
            packing_efficiency=0.0,
            pad_savings_ratio=1.0,
        )

    arrs = _to_int32_1d_list(sequences)
    logical_tokens = sum(int(a.size) for a in arrs)
    max_input_len = max(int(a.size) for a in arrs)

    if dedup_shared_prefix:
        shared_prefix_len = find_common_prefix_len(
            arrs,
            min_prefix_len=min_shared_prefix_len,
            prompt_lens=prompt_lens,
            require_multiple=True,
        )
    else:
        if prompt_lens is not None:
            if len(prompt_lens) != len(arrs):
                raise ValueError(
                    f"prompt_lens length ({len(prompt_lens)}) must match sequences length ({len(arrs)})"
                )
            for idx, (arr, plen) in enumerate(zip(arrs, prompt_lens)):
                if int(plen) < 1 or int(plen) > int(arr.size):
                    raise ValueError(
                        f"prompt_lens[{idx}]={plen} out of valid range [1, {int(arr.size)}]"
                    )
        shared_prefix_len = 0

    if shared_prefix_len > 0:
        shared_prefix_ids = arrs[0][:shared_prefix_len].copy()
        pack_bodies = [a[shared_prefix_len:] for a in arrs]
    else:
        shared_prefix_ids = np.empty((0,), dtype=np.int32)
        pack_bodies = arrs

    bin_assignments = _ffd_assign_bins([int(b.size) for b in pack_bodies], cap)
    packed_bins: list[PackedSequenceBin] = []

    for orig_indices in bin_assignments:
        real_toks = sum(int(pack_bodies[i].size) for i in orig_indices)
        raw_bin_len = max(cap, real_toks) if pad_to_max else real_toks
        bin_len = _align_up(raw_bin_len, pmult)

        in_ids = np.full((bin_len,), int(pad_token_id), dtype=np.int32)
        pos_ids = np.full((bin_len,), shared_prefix_len, dtype=np.int32)
        seg_ids = np.full((bin_len,), -1, dtype=np.int32)
        spans: list[PackedSegmentSpan] = []

        cursor = 0
        for orig_idx in orig_indices:
            body = pack_bodies[orig_idx]
            seg_len = int(body.size)
            in_ids[cursor : cursor + seg_len] = body
            pos_ids[cursor : cursor + seg_len] = np.arange(
                shared_prefix_len, shared_prefix_len + seg_len, dtype=np.int32
            )
            seg_ids[cursor : cursor + seg_len] = orig_idx
            spans.append(
                PackedSegmentSpan(
                    orig_index=orig_idx,
                    start=cursor,
                    end=cursor + seg_len,
                    position_offset=shared_prefix_len,
                    length=seg_len,
                )
            )
            cursor += seg_len

        mask = (
            build_block_diagonal_mask(
                seg_ids,
                causal=causal,
                shared_prefix_len=shared_prefix_len,
                position_ids=pos_ids,
                window_size=window_size,
                additive=False,
            )
            if include_mask
            else None
        )
        packed_bins.append(
            PackedSequenceBin(
                input_ids=in_ids,
                position_ids=pos_ids,
                segment_ids=seg_ids,
                item_indices=tuple(orig_indices),
                segment_spans=tuple(spans),
                real_tokens=real_toks,
                bin_len=bin_len,
                shared_prefix_len=shared_prefix_len,
                attention_mask=mask,
            )
        )

    packed_real_tokens = sum(b.real_tokens for b in packed_bins)
    packed_total_tokens = sum(b.bin_len for b in packed_bins)
    effective_compute_tokens = shared_prefix_len + packed_real_tokens
    deduplicated_tokens = max(0, (len(arrs) - 1) * shared_prefix_len)
    packing_efficiency = float(packed_real_tokens) / float(max(1, packed_total_tokens))
    padded_baseline_tokens = len(arrs) * max_input_len
    pad_savings_ratio = float(padded_baseline_tokens) / float(
        max(1, shared_prefix_len + packed_total_tokens)
    )

    return PackedSequenceResult(
        bins=tuple(packed_bins),
        max_seq_len=cap,
        shared_prefix_ids=shared_prefix_ids,
        shared_prefix_len=shared_prefix_len,
        num_sequences=len(arrs),
        num_bins=len(packed_bins),
        logical_tokens=logical_tokens,
        packed_real_tokens=packed_real_tokens,
        packed_total_tokens=packed_total_tokens,
        effective_compute_tokens=effective_compute_tokens,
        deduplicated_tokens=deduplicated_tokens,
        packing_efficiency=packing_efficiency,
        pad_savings_ratio=pad_savings_ratio,
    )


def pack_encoder_batches(
    sequences: Sequence[Sequence[int] | np.ndarray],
    max_seq_len: int = 512,
    *,
    batch_size: int | None = None,
    pad_token_id: int = 0,
    pad_to_max: bool = True,
    pad_multiple: int = 1,
    include_mask: bool = True,
) -> list[PackedEncoderBatch]:
    """Pack variable-length encoder sequences into stacked bidirectional FFD batches.

    Mirrors the proven ``ModernBERT`` / dense-encoder packing algorithm: each step's items are
    FFD-packed into ``(num_bins, bin_width)`` arrays with exact flat ``cls_positions`` restoring
    original batch order and NaN-free block-diagonal bidirectional masks ``(num_bins, 1, S, S)``.
    """
    cap = int(max_seq_len)
    if cap <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len!r}")
    pmult = int(pad_multiple)
    if pmult <= 0:
        raise ValueError(f"pad_multiple must be positive, got {pad_multiple!r}")
    if batch_size is not None and int(batch_size) <= 0:
        raise ValueError(f"batch_size must be positive when set, got {batch_size!r}")

    if not sequences:
        return []

    arrs = _to_int32_1d_list(sequences)
    step = len(arrs) if batch_size is None else int(batch_size)
    batches: list[PackedEncoderBatch] = []

    for start_idx in range(0, len(arrs), step):
        chunk = arrs[start_idx : start_idx + step]
        n_items = len(chunk)
        bin_assignments = _ffd_assign_bins([int(s.size) for s in chunk], cap)
        num_bins = len(bin_assignments)

        max_bin_real = max(sum(int(chunk[i].size) for i in grp) for grp in bin_assignments)
        raw_width = max(cap, max_bin_real) if pad_to_max else max_bin_real
        bin_width = _align_up(raw_width, pmult)

        input_ids = np.full((num_bins, bin_width), int(pad_token_id), dtype=np.int32)
        position_ids = np.zeros((num_bins, bin_width), dtype=np.int32)
        segment_ids = np.full((num_bins, bin_width), -1, dtype=np.int32)
        cls_positions = np.zeros((n_items,), dtype=np.int32)
        token_spans_list: list[tuple[int, int, int]] = [(0, 0, 0)] * n_items

        real_tokens = 0
        for bi, local_indices in enumerate(bin_assignments):
            cursor = 0
            for local_i in local_indices:
                seq = chunk[local_i]
                seg_len = int(seq.size)
                input_ids[bi, cursor : cursor + seg_len] = seq
                position_ids[bi, cursor : cursor + seg_len] = np.arange(seg_len, dtype=np.int32)
                segment_ids[bi, cursor : cursor + seg_len] = local_i
                cls_positions[local_i] = bi * bin_width + cursor
                token_spans_list[local_i] = (bi, cursor, cursor + seg_len)
                cursor += seg_len
                real_tokens += seg_len

        mask = (
            build_block_diagonal_mask(segment_ids, causal=False, additive=False)
            if include_mask
            else None
        )
        padded_tokens = num_bins * bin_width
        unpacked_width = _align_up(max(int(s.size) for s in chunk), 32)
        unpacked_padded_tokens = n_items * unpacked_width

        batches.append(
            PackedEncoderBatch(
                input_ids=input_ids,
                position_ids=position_ids,
                segment_ids=segment_ids,
                cls_positions=cls_positions,
                item_indices=tuple(range(start_idx, start_idx + n_items)),
                token_spans=tuple(token_spans_list),
                attention_mask=mask,
                num_items=n_items,
                num_bins=num_bins,
                bin_width=bin_width,
                real_tokens=real_tokens,
                padded_tokens=padded_tokens,
                packing_efficiency=float(real_tokens) / float(max(1, padded_tokens)),
                unpacked_padded_tokens=unpacked_padded_tokens,
            )
        )

    return batches


# ---------------------------------------------------------------------------
# 3. Lesson 7: Batch-Regime Speculative Policy Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeculativePolicy:
    """Empirical Apple9/Apple10 NAX batch-regime decision for MTP and prefix-tree speculation."""

    mtp_enabled: bool
    prefix_tree_enabled: bool
    mtp_draft_k: int
    decoder_mode: str
    batch_size: int
    shared_prefix_tokens: int
    num_candidates: int
    apple10_nax: bool | None
    regime: str
    reason: str
    mtp_reason: str
    prefix_tree_reason: str

    @property
    def draft_k(self) -> int:
        """Alias for :attr:`mtp_draft_k`."""
        return self.mtp_draft_k

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy decision to a JSON-friendly dictionary."""
        return {
            "mtp_enabled": self.mtp_enabled,
            "prefix_tree_enabled": self.prefix_tree_enabled,
            "mtp_draft_k": self.mtp_draft_k,
            "decoder_mode": self.decoder_mode,
            "batch_size": self.batch_size,
            "shared_prefix_tokens": self.shared_prefix_tokens,
            "num_candidates": self.num_candidates,
            "apple10_nax": self.apple10_nax,
            "regime": self.regime,
            "reason": self.reason,
            "mtp_reason": self.mtp_reason,
            "prefix_tree_reason": self.prefix_tree_reason,
        }


def select_speculative_policy(
    batch_size: int = 1,
    *,
    enable_mtp: bool = True,
    shared_prefix_tokens: int = 0,
    num_candidates: int = 1,
    min_shared_prefix_tokens: int = MIN_SHARED_PREFIX_TOKENS,
    has_grammar: bool = False,
    temperature: float = 0.0,
    use_ane: bool = False,
    apple10_nax: bool | None = None,
    profile: ProfileMode | None = None,
) -> SpeculativePolicy:
    """Select safe MTP speculative drafting and prefix-tree KV verification policy for Apple Silicon.

    Encodes our empirical Apple9/Apple10 NAX thresholds:
      - ``profile == "backfill"`` (when explicitly selected): disables ``B=1`` MTP speculative
        drafting so backfill corpora never pay drafter weight residency or verify overhead.
      - ``B == 1`` (greedy GPU decode in interactive regime): ``mtp_enabled = bool(enable_mtp)``
        with ``draft_k=3`` (with grammar) or ``draft_k=4`` (free-text).
      - ``2 <= B <= 4``: chipset-aware — when ``apple10_nax=False`` (``Apple9`` M4), allows
        ``mtp_enabled=True, draft_k=2`` (keeping ``M = B*(K+1) <= 12 < 16``); when
        ``apple10_nax=True`` (``Apple10+`` M5 NAX) or unspecified (``None``, NAX-safe default),
        switches to ``mtp_enabled=False`` (``decoder_mode="ragged_b_slots"``) because NAX
        TensorOps accelerate ``M >= 8`` directly and saturate during batched verification.
      - ``B >= 5``: always ``mtp_enabled=False`` (``B=8`` regresses to ``0.56x``).
      - ``prefix_tree_enabled = bool(shared_prefix_tokens >= 32 and num_candidates >= 2)``:
        enables shared-prefix KV + tree-mask verification where ``N=4..8`` yields up to ``2.59x``.
    """
    bsz = int(batch_size)
    if bsz < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    pfx_toks = int(shared_prefix_tokens)
    if pfx_toks < 0:
        raise ValueError(f"shared_prefix_tokens must be >= 0, got {shared_prefix_tokens!r}")
    n_cands = int(num_candidates)
    if n_cands < 1:
        raise ValueError(f"num_candidates must be >= 1, got {num_candidates!r}")
    min_pfx = int(min_shared_prefix_tokens)
    if min_pfx < 1:
        raise ValueError(f"min_shared_prefix_tokens must be >= 1, got {min_shared_prefix_tokens!r}")
    temp = _validate_non_negative_finite("temperature", temperature)
    prof_norm = None if profile is None else _normalize_profile(profile)

    if prof_norm == "backfill":
        mtp_enabled = False
        mtp_draft_k = 0
        mtp_reason = "MTP speculative/drafter gated off under profile='backfill'."
    elif not enable_mtp:
        mtp_enabled = False
        mtp_draft_k = 0
        mtp_reason = "MTP disabled by caller (enable_mtp=False)."
    elif use_ane:
        mtp_enabled = False
        mtp_draft_k = 0
        mtp_reason = "MTP disabled on ANE execution path (GPU decode only)."
    elif temp > 0.0:
        mtp_enabled = False
        mtp_draft_k = 0
        mtp_reason = f"MTP greedy verification disabled for stochastic sampling (temperature={temp:g} > 0)."
    elif bsz == 1:
        mtp_enabled = True
        mtp_draft_k = 3 if has_grammar else 4
        mtp_reason = (
            f"MTP enabled at batch_size=1 (draft_k={mtp_draft_k}; memory-bandwidth-bound regime "
            "below NAX verify tile saturation)."
        )
    elif 2 <= bsz <= 4 and apple10_nax is False:
        mtp_enabled = True
        mtp_draft_k = 2
        m_verify = bsz * (mtp_draft_k + 1)
        mtp_reason = (
            f"MTP enabled on Apple9 (has_nax=False) at batch_size={bsz} with draft_k=2 "
            f"(verify M={m_verify} <= 12 < 16 MPP tile threshold)."
        )
    elif 2 <= bsz <= 4 and apple10_nax is True:
        mtp_enabled = False
        mtp_draft_k = 0
        mtp_reason = (
            f"MTP auto-disabled on Apple10+ NAX at batch_size={bsz} (2 <= B <= 4): "
            "NAX TensorOps accelerate M >= 8 directly by 1.5x-1.9x; use ragged_b_slots."
        )
    else:
        mtp_enabled = False
        mtp_draft_k = 0
        mtp_reason = (
            f"MTP auto-disabled at batch_size={bsz}: Apple9/Apple10 NAX matmul tiles saturate "
            "during batched verification (B=8 regresses to 0.56x); use ragged_b_slots."
        )

    decoder_mode = "mtp_speculative" if mtp_enabled else ("ragged_b_slots" if bsz >= 2 else "autoregressive")

    prefix_tree_enabled = bool(pfx_toks >= min_pfx and n_cands >= 2)
    if prefix_tree_enabled:
        prefix_tree_reason = (
            f"Prefix-tree KV + tree-mask verification enabled (shared_prefix_tokens={pfx_toks} >= {min_pfx}, "
            f"num_candidates={n_cands} >= 2; multi-candidate N=4..8 yields up to 2.59x)."
        )
    elif pfx_toks < min_pfx and n_cands < 2:
        prefix_tree_reason = (
            f"Prefix-tree disabled: shared_prefix_tokens={pfx_toks} < {min_pfx} "
            f"and num_candidates={n_cands} < 2."
        )
    elif pfx_toks < min_pfx:
        prefix_tree_reason = (
            f"Prefix-tree disabled: shared_prefix_tokens={pfx_toks} < {min_pfx} minimum threshold."
        )
    else:
        prefix_tree_reason = (
            f"Prefix-tree disabled: num_candidates={n_cands} < 2 (no multi-candidate prefix reuse)."
        )

    if mtp_enabled and prefix_tree_enabled:
        regime = "mtp_and_prefix_tree"
    elif mtp_enabled:
        regime = "mtp_single_stream" if bsz == 1 else "mtp_apple9_microbatch"
    elif prefix_tree_enabled:
        regime = "prefix_tree_multi_candidate"
    elif bsz >= 2:
        regime = "batched_autoregressive"
    else:
        regime = "autoregressive"

    return SpeculativePolicy(
        mtp_enabled=mtp_enabled,
        prefix_tree_enabled=prefix_tree_enabled,
        mtp_draft_k=mtp_draft_k,
        decoder_mode=decoder_mode,
        batch_size=bsz,
        shared_prefix_tokens=pfx_toks,
        num_candidates=n_cands,
        apple10_nax=apple10_nax,
        regime=regime,
        reason=f"{mtp_reason} {prefix_tree_reason}",
        mtp_reason=mtp_reason,
        prefix_tree_reason=prefix_tree_reason,
    )


# ---------------------------------------------------------------------------
# 4. Disaggregated GPU Actor + ANE Critic Coordinator Helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DisaggregatedCriticBudget:
    """Memory headroom and ANE critic microbatch schedule for disaggregated GRPO/Best-of-N."""

    host_mem_gb: float
    wired_ceiling_gb: float
    effective_gpu_cap_gb: float
    actor_gpu_gb: float
    ane_mapped_gb: float
    critic_metal_gb: float
    combined_gb: float
    actor_gpu_headroom_gb: float
    unified_headroom_gb: float
    total_rollouts: int
    group_size: int
    ane_pipe_depth: int
    ane_microbatches: tuple[int, ...]
    overlapped_critic: bool
    valid: bool
    violations: tuple[str, ...]
    reason: str

    @property
    def num_ane_microbatches(self) -> int:
        return len(self.ane_microbatches)

    def to_dict(self) -> dict[str, Any]:
        """Serialize disaggregated budget and schedule to a JSON-friendly dictionary."""
        return {
            "host_mem_gb": self.host_mem_gb,
            "wired_ceiling_gb": self.wired_ceiling_gb,
            "effective_gpu_cap_gb": self.effective_gpu_cap_gb,
            "actor_gpu_gb": self.actor_gpu_gb,
            "ane_mapped_gb": self.ane_mapped_gb,
            "critic_metal_gb": self.critic_metal_gb,
            "combined_gb": self.combined_gb,
            "actor_gpu_headroom_gb": self.actor_gpu_headroom_gb,
            "unified_headroom_gb": self.unified_headroom_gb,
            "total_rollouts": self.total_rollouts,
            "group_size": self.group_size,
            "ane_pipe_depth": self.ane_pipe_depth,
            "ane_microbatches": list(self.ane_microbatches),
            "num_ane_microbatches": self.num_ane_microbatches,
            "overlapped_critic": self.overlapped_critic,
            "valid": self.valid,
            "violations": list(self.violations),
            "reason": self.reason,
        }


def validate_grpo_ane_offload(
    host_mem_gb: float,
    actor_gpu_gb: float,
    ane_mapped_gb: float,
    *,
    critic_metal_gb: float = 0.0,
    metal_working_set_gb: float | None = None,
    num_prompts: int = 4,
    group_size: int = 4,
    ane_pipe_depth: int = 4,
    wired_ceiling_fraction: float = WIRED_MEMORY_CEILING_FRACTION,
    raise_on_error: bool = False,
) -> DisaggregatedCriticBudget:
    """Validate disaggregated ``GPU Actor + ANE Critic`` headroom and build the ANE critic schedule.

    Enforces:
      1. ``critic_metal_gb == 0.0`` (``0.0 GB`` critic Metal allocation — zero GPU contention).
      2. ``actor_gpu_gb + ane_mapped_gb + critic_metal_gb <= 0.80 * host_mem_gb``.
      3. ``actor_gpu_gb + critic_metal_gb <= effective_gpu_cap_gb``.
    """
    host_gb = _validate_positive_finite("host_mem_gb", host_mem_gb)
    actor_gb = _validate_non_negative_finite("actor_gpu_gb", actor_gpu_gb)
    ane_gb = _validate_non_negative_finite("ane_mapped_gb", ane_mapped_gb)
    crit_metal_gb = _validate_non_negative_finite("critic_metal_gb", critic_metal_gb)
    frac = _validate_positive_finite("wired_ceiling_fraction", wired_ceiling_fraction)
    if frac > WIRED_MEMORY_CEILING_FRACTION + 1e-12:
        raise ValueError(
            f"wired_ceiling_fraction must be <= {WIRED_MEMORY_CEILING_FRACTION}, got {wired_ceiling_fraction!r}"
        )

    n_prompts = int(num_prompts)
    g_size = int(group_size)
    pipe_depth = int(ane_pipe_depth)
    if n_prompts < 1:
        raise ValueError(f"num_prompts must be >= 1, got {num_prompts!r}")
    if g_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size!r}")
    if pipe_depth < 1:
        raise ValueError(f"ane_pipe_depth must be >= 1, got {ane_pipe_depth!r}")

    wired_ceiling_gb = _floor_4dp(frac * host_gb)
    if metal_working_set_gb is None:
        effective_gpu_cap_gb = wired_ceiling_gb
    else:
        metal_gb = _validate_non_negative_finite("metal_working_set_gb", metal_working_set_gb)
        effective_gpu_cap_gb = (
            wired_ceiling_gb if metal_gb == 0.0 else _floor_4dp(min(wired_ceiling_gb, metal_gb))
        )

    combined_gb = round(actor_gb + ane_gb + crit_metal_gb, 4)
    gpu_total_gb = round(actor_gb + crit_metal_gb, 4)
    unified_headroom_gb = round(wired_ceiling_gb - combined_gb, 4)
    actor_gpu_headroom_gb = round(min(effective_gpu_cap_gb - gpu_total_gb, unified_headroom_gb), 4)

    violations: list[str] = []
    if crit_metal_gb > 0.0:
        violations.append(
            f"ANE critic must have 0.0 GB Metal allocation, got critic_metal_gb={crit_metal_gb:.4f} GB."
        )
    if combined_gb > wired_ceiling_gb + 1e-9:
        violations.append(
            f"Combined GPU actor + ANE critic footprint ({combined_gb:.3f} GB) exceeds "
            f"{int(round(frac * 100))}% UMA ceiling ({wired_ceiling_gb:.3f} GB)."
        )
    if gpu_total_gb > effective_gpu_cap_gb + 1e-9:
        violations.append(
            f"GPU actor footprint ({gpu_total_gb:.3f} GB) exceeds effective Metal cap "
            f"({effective_gpu_cap_gb:.3f} GB)."
        )

    total_rollouts = n_prompts * g_size
    full_waves, rem = divmod(total_rollouts, pipe_depth)
    microbatches = tuple([pipe_depth] * full_waves + ([rem] if rem > 0 else []))

    valid = len(violations) == 0
    overlapped_critic = valid and crit_metal_gb == 0.0
    if valid:
        reason = (
            f"Disaggregated GPU Actor ({actor_gb:.2f} GB) + ANE Critic ({ane_gb:.2f} GB mapped, "
            f"0.00 GB Metal) fits within {wired_ceiling_gb:.2f} GB UMA ceiling "
            f"(actor headroom={actor_gpu_headroom_gb:.2f} GB, ANE schedule={list(microbatches)})."
        )
    else:
        reason = " ".join(violations)

    budget = DisaggregatedCriticBudget(
        host_mem_gb=host_gb,
        wired_ceiling_gb=wired_ceiling_gb,
        effective_gpu_cap_gb=effective_gpu_cap_gb,
        actor_gpu_gb=actor_gb,
        ane_mapped_gb=ane_gb,
        critic_metal_gb=crit_metal_gb,
        combined_gb=combined_gb,
        actor_gpu_headroom_gb=actor_gpu_headroom_gb,
        unified_headroom_gb=unified_headroom_gb,
        total_rollouts=total_rollouts,
        group_size=g_size,
        ane_pipe_depth=pipe_depth,
        ane_microbatches=microbatches,
        overlapped_critic=overlapped_critic,
        valid=valid,
        violations=tuple(violations),
        reason=reason,
    )
    if raise_on_error and not valid:
        raise ValueError(budget.reason)
    return budget


# ---------------------------------------------------------------------------
# 5. Unified Runtime Policy: Per-Host Init + Per-Call Dynamic Dispatch
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HostSiliconProfile:
    """Resolved host chipset, RAM tier, and OS capability gates cached at policy init."""

    gpu_family: str
    chip_brand: str
    host_mem_gb: float
    metal_working_set_gb: float | None
    macos_version: str | None
    macos_version_tuple: tuple[int, ...]
    apple10_nax: bool
    os_nax_ready: bool
    metal4_int_tensor_ops_ready: bool
    ane_core_fix_ready: bool
    os_coreai_runtime_ready: bool
    fused_swa_sdpa_enabled: bool
    fused_swa_sdpa_seq_lens: tuple[int, ...]
    tf32_nax_gemm_enabled: bool
    gemm_schedule: str
    hetero2_gpu_share: float
    ram_tier: str
    memory_limit_gb: float
    cache_limit_gb: float
    wired_ceiling_gb: float
    effective_cap_gb: float
    extraction_batch_size: int
    ane_ring_variant: str
    qlora_pack_len: int
    qlora_grad_accum: int
    has_calibrated_ane_w8: bool
    mlx_cache_limit_mb: int = DEFAULT_MLX_CACHE_LIMIT_MB

    @property
    def has_nax(self) -> bool:
        """Alias for :attr:`apple10_nax`."""
        return self.apple10_nax

    def to_dict(self) -> dict[str, Any]:
        """Serialize host profile to a JSON-friendly dictionary."""
        return {
            "gpu_family": self.gpu_family,
            "chip_brand": self.chip_brand,
            "host_mem_gb": self.host_mem_gb,
            "metal_working_set_gb": self.metal_working_set_gb,
            "macos_version": self.macos_version,
            "macos_version_tuple": list(self.macos_version_tuple),
            "apple10_nax": self.apple10_nax,
            "os_nax_ready": self.os_nax_ready,
            "metal4_int_tensor_ops_ready": self.metal4_int_tensor_ops_ready,
            "ane_core_fix_ready": self.ane_core_fix_ready,
            "os_coreai_runtime_ready": self.os_coreai_runtime_ready,
            "fused_swa_sdpa_enabled": self.fused_swa_sdpa_enabled,
            "fused_swa_sdpa_seq_lens": list(self.fused_swa_sdpa_seq_lens),
            "tf32_nax_gemm_enabled": self.tf32_nax_gemm_enabled,
            "gemm_schedule": self.gemm_schedule,
            "hetero2_gpu_share": self.hetero2_gpu_share,
            "ram_tier": self.ram_tier,
            "memory_limit_gb": self.memory_limit_gb,
            "cache_limit_gb": self.cache_limit_gb,
            "mlx_cache_limit_mb": self.mlx_cache_limit_mb,
            "wired_ceiling_gb": self.wired_ceiling_gb,
            "effective_cap_gb": self.effective_cap_gb,
            "extraction_batch_size": self.extraction_batch_size,
            "ane_ring_variant": self.ane_ring_variant,
            "qlora_pack_len": self.qlora_pack_len,
            "qlora_grad_accum": self.qlora_grad_accum,
            "has_calibrated_ane_w8": self.has_calibrated_ane_w8,
        }


@dataclass(frozen=True)
class DynamicExecutionPlan:
    """Per-call runtime execution plan synthesized from host silicon + live batch/prefix shape."""

    # Per-call request descriptors
    workload: str
    batch_size: int
    seq_len: int
    shared_prefix_tokens: int
    num_candidates: int
    temperature: float
    has_grammar: bool
    mtp_mode: str
    model_name: str | None

    # Speculative & decoder dispatch
    mtp_enabled: bool
    mtp_draft_k: int
    should_load_mtp_drafter: bool
    estimated_drafter_mem_mb: float
    decoder_mode: str
    prefix_tree_enabled: bool

    # Encoder / hetero scheduler & chipset compute paths
    scheduler: str
    hetero2_gpu_share: float
    apple10_nax: bool
    fused_swa_sdpa_enabled: bool
    use_fused_swa_sdpa: bool
    tf32_nax_gemm_enabled: bool
    gemm_schedule: str

    # Host RAM tier & workload sizing
    ram_tier: str
    memory_limit_gb: float
    cache_limit_gb: float
    wired_ceiling_gb: float
    effective_cap_gb: float
    extraction_batch_size: int
    ane_ring_variant: str
    qlora_pack_len: int
    qlora_grad_accum: int

    # OS gates & ANE backend selection
    macos_version: str | None
    os_nax_ready: bool
    metal4_int_tensor_ops_ready: bool
    ane_core_fix_ready: bool
    os_coreai_runtime_ready: bool
    preferred_ane_backend: str
    coreai_promotion_passed: bool

    # Detailed sub-objects & explanation
    speculative: SpeculativePolicy
    budget: SiliconBudget
    reason: str
    profile: str = "backfill"
    mlx_cache_limit_mb: int = DEFAULT_MLX_CACHE_LIMIT_MB

    @property
    def draft_k(self) -> int:
        """Alias for :attr:`mtp_draft_k`."""
        return self.mtp_draft_k

    @property
    def has_nax(self) -> bool:
        """Alias for :attr:`apple10_nax`."""
        return self.apple10_nax

    def to_dict(self) -> dict[str, Any]:
        """Serialize execution plan to a JSON-friendly dictionary."""
        return {
            "profile": self.profile,
            "workload": self.workload,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "shared_prefix_tokens": self.shared_prefix_tokens,
            "num_candidates": self.num_candidates,
            "temperature": self.temperature,
            "has_grammar": self.has_grammar,
            "mtp_mode": self.mtp_mode,
            "model_name": self.model_name,
            "mtp_enabled": self.mtp_enabled,
            "mtp_draft_k": self.mtp_draft_k,
            "should_load_mtp_drafter": self.should_load_mtp_drafter,
            "estimated_drafter_mem_mb": self.estimated_drafter_mem_mb,
            "decoder_mode": self.decoder_mode,
            "prefix_tree_enabled": self.prefix_tree_enabled,
            "scheduler": self.scheduler,
            "hetero2_gpu_share": self.hetero2_gpu_share,
            "apple10_nax": self.apple10_nax,
            "fused_swa_sdpa_enabled": self.fused_swa_sdpa_enabled,
            "use_fused_swa_sdpa": self.use_fused_swa_sdpa,
            "tf32_nax_gemm_enabled": self.tf32_nax_gemm_enabled,
            "gemm_schedule": self.gemm_schedule,
            "ram_tier": self.ram_tier,
            "memory_limit_gb": self.memory_limit_gb,
            "cache_limit_gb": self.cache_limit_gb,
            "mlx_cache_limit_mb": self.mlx_cache_limit_mb,
            "wired_ceiling_gb": self.wired_ceiling_gb,
            "effective_cap_gb": self.effective_cap_gb,
            "extraction_batch_size": self.extraction_batch_size,
            "ane_ring_variant": self.ane_ring_variant,
            "qlora_pack_len": self.qlora_pack_len,
            "qlora_grad_accum": self.qlora_grad_accum,
            "macos_version": self.macos_version,
            "os_nax_ready": self.os_nax_ready,
            "metal4_int_tensor_ops_ready": self.metal4_int_tensor_ops_ready,
            "ane_core_fix_ready": self.ane_core_fix_ready,
            "os_coreai_runtime_ready": self.os_coreai_runtime_ready,
            "preferred_ane_backend": self.preferred_ane_backend,
            "coreai_promotion_passed": self.coreai_promotion_passed,
            "speculative": self.speculative.to_dict(),
            "budget": self.budget.to_dict(),
            "reason": self.reason,
        }


def _normalize_promotion_targets(
    targets: Iterable[tuple[str, int]] | None,
) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    if targets is None:
        return out
    for model_name, batch_size in targets:
        key = str(model_name).strip().lower()
        bsz = int(batch_size)
        if not key:
            raise ValueError("Promoted CoreAI model_name must be non-empty.")
        if bsz < 1:
            raise ValueError(f"Promoted CoreAI batch_size must be >= 1, got {batch_size!r}")
        out.add((key, bsz))
    return out


def _resolve_host_profile(
    *,
    hw: Mapping[str, Any] | None = None,
    host_mem_gb: float | None = None,
    metal_working_set_gb: float | None = None,
    macos_version: str | None = None,
    apple10_nax: bool | None = None,
    gpu_family: str | None = None,
    chip_brand: str | None = None,
    mlx_enable_tf32: bool | None = None,
    has_calibrated_ane_w8: bool = False,
) -> HostSiliconProfile:
    """Resolve immutable host profile, probing ``probe_host_hardware()`` only when needed."""
    needs_probe = hw is None and (
        host_mem_gb is None or macos_version is None or (apple10_nax is None and gpu_family is None)
    )
    hw_info: dict[str, Any] = dict(probe_host_hardware() if needs_probe else (hw or {}))

    # Resolve macOS version and OS capability gates first (OS < 26.2 overrides NAX assumptions).
    eff_macos = macos_version if macos_version is not None else hw_info.get("macos_version")
    eff_macos_str = str(eff_macos).strip() if eff_macos else None
    os_tuple = parse_version_tuple(eff_macos_str)

    # Known OS version gates:
    #   < 26.2   : disables NAX assumptions
    #   >= 26.4  : unlocks Metal 4 int tensor ops
    #   >= 27.2.1: unlocks ANE core fix & Core AI OS runtime (still promotion-gated per (model, batch))
    os_nax_ready = _version_ge(os_tuple, (26, 2)) if os_tuple else False
    metal4_int_tensor_ops_ready = _version_ge(os_tuple, (26, 4)) if os_tuple else False
    ane_core_fix_ready = _version_ge(os_tuple, (27, 2, 1)) if os_tuple else False
    os_coreai_runtime_ready = ane_core_fix_ready

    # Resolve Apple10 NAX capability while respecting hw_check semantics + < 26.2 gate.
    if apple10_nax is not None:
        raw_nax = bool(apple10_nax)
        if hw_info.get("mlx_metal_no_nax"):
            raw_nax = False
        if eff_macos_str is not None and not os_nax_ready:
            raw_nax = False
        eff_nax = raw_nax
    else:
        probe_dict = dict(hw_info)
        if gpu_family is not None:
            probe_dict["gpu_family"] = gpu_family
            if gpu_family == "Apple10":
                probe_dict.setdefault("supports_apple10", True)
            elif gpu_family == "Apple9":
                probe_dict.setdefault("supports_apple10", False)
        if chip_brand is not None:
            probe_dict["brand"] = chip_brand
        if eff_macos_str is not None:
            probe_dict["macos_version"] = eff_macos_str
        # For synthetic Apple Silicon test dicts that omit system/machine, default to Darwin/arm64.
        if "system" not in probe_dict and (
            probe_dict.get("gpu_family") in ("Apple9", "Apple10")
            or probe_dict.get("supports_apple10") is not None
            or "apple" in str(probe_dict.get("brand") or "").lower()
        ):
            probe_dict["system"] = "Darwin"
            probe_dict.setdefault("machine", "arm64")
        eff_nax = bool(supports_apple10_nax(probe_dict))
        if eff_macos_str is not None and not os_nax_ready:
            eff_nax = False

    if gpu_family is not None:
        eff_gpu_family = str(gpu_family)
    elif hw_info.get("gpu_family"):
        eff_gpu_family = str(hw_info["gpu_family"])
    else:
        eff_gpu_family = "Apple10" if eff_nax else "Apple9"

    if chip_brand is not None:
        eff_brand = str(chip_brand)
    elif hw_info.get("brand"):
        eff_brand = str(hw_info["brand"])
    else:
        eff_brand = "Apple M5" if eff_gpu_family == "Apple10" else "Apple M4 Pro"

    raw_mem = host_mem_gb if host_mem_gb is not None else hw_info.get("mem_gb")
    if raw_mem is None or float(raw_mem) <= 0.0:
        eff_mem_gb = 24.0
    else:
        eff_mem_gb = _validate_positive_finite("host_mem_gb", float(raw_mem))

    eff_metal_ws: float | None
    if metal_working_set_gb is not None:
        mval = _validate_non_negative_finite("metal_working_set_gb", metal_working_set_gb)
        eff_metal_ws = None if mval == 0.0 else mval
    else:
        eff_metal_ws = None

    ext_budget = recommend_silicon_budget(eff_mem_gb, eff_metal_ws, workload="extraction")
    qlora_budget = recommend_silicon_budget(eff_mem_gb, eff_metal_ws, workload="qlora")

    # On <= 24 GB hosts, opt into W8 ANE ring only when an AWQ-MSE/QAT calibrated bundle is present.
    ane_ring_variant = "w8" if (eff_mem_gb <= 24.0 and has_calibrated_ane_w8) else "fp16"

    tf32_flag = bool(hw_info.get("mlx_enable_tf32", True)) if mlx_enable_tf32 is None else bool(mlx_enable_tf32)
    tf32_nax_gemm_enabled = bool(eff_nax and tf32_flag)
    if eff_nax:
        gemm_schedule = "nax_tf32" if tf32_nax_gemm_enabled else "nax_strict_fp"
        hetero2_gpu_share = 0.70
    else:
        gemm_schedule = "apple9_simdgroup"
        hetero2_gpu_share = 0.50

    return HostSiliconProfile(
        gpu_family=eff_gpu_family,
        chip_brand=eff_brand,
        host_mem_gb=eff_mem_gb,
        metal_working_set_gb=eff_metal_ws,
        macos_version=eff_macos_str,
        macos_version_tuple=os_tuple,
        apple10_nax=eff_nax,
        os_nax_ready=os_nax_ready,
        metal4_int_tensor_ops_ready=metal4_int_tensor_ops_ready,
        ane_core_fix_ready=ane_core_fix_ready,
        os_coreai_runtime_ready=os_coreai_runtime_ready,
        fused_swa_sdpa_enabled=eff_nax,
        fused_swa_sdpa_seq_lens=APPLE10_FUSED_SWA_SDPA_SEQ_LENS if eff_nax else (),
        tf32_nax_gemm_enabled=tf32_nax_gemm_enabled,
        gemm_schedule=gemm_schedule,
        hetero2_gpu_share=hetero2_gpu_share,
        ram_tier=ext_budget.tier,
        memory_limit_gb=ext_budget.memory_limit_gb,
        cache_limit_gb=ext_budget.cache_limit_gb,
        wired_ceiling_gb=ext_budget.wired_ceiling_gb,
        effective_cap_gb=ext_budget.effective_cap_gb,
        extraction_batch_size=ext_budget.batch_size,
        ane_ring_variant=ane_ring_variant,
        qlora_pack_len=qlora_budget.seq_pack_len,
        qlora_grad_accum=qlora_budget.grad_accum,
        has_calibrated_ane_w8=bool(has_calibrated_ane_w8),
    )


def shadow_codec_choice(
    verdict: Mapping[str, Any], *, optimization: str, bucket_gb: int, live_limit_bytes: int,
    workload_hash: str, policy_hash: str, host: Mapping[str, str], supported_backends: Iterable[str],
    available_configs: Iterable[str], snapshot_fingerprint: str, manifest_hash: str, profile: str = "offline",
    loaded_config: str | None = None, active_requests: int = 0,
) -> dict[str, Any]:
    """Preview a strictly validated decision without changing any engine or admitting a request.

    The caller supplies the tighter live cap after applying the existing governor.
    History remains unchanged when pressure rises. An alternate pack requires a new engine.
    """
    import hashlib
    import json

    if optimization not in ("speed", "memory") or bucket_gb not in (8, 16, 24, 36, 48):
        raise ValueError("invalid optimization or budget bucket")
    result = {"optimization": optimization, "bucket_gb": bucket_gb, "selected": None,
              "reason": "unqualified", "deployment_approved": False}
    ranking = verdict.get("ranking")
    if (verdict.get("status") != "PASS" or not isinstance(ranking, Mapping)
            or ranking.get("version") != 1 or ranking.get("execution_version") != 5
            or ranking.get("status") != "PASS"
            or not ranking.get("evidence_id") or verdict.get("scope") != "offline_comparison"):
        return result
    digest = hashlib.sha256(json.dumps(ranking, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    if digest != verdict.get("ranking_hash"):
        return {**result, "reason": "invalidate_table"}
    result["evidence_id"] = ranking["evidence_id"]
    if (not manifest_hash or ranking.get("manifest_hash") != manifest_hash
            or ranking.get("workload_hash") != workload_hash or ranking.get("policy_hash") != policy_hash
            or profile != "offline" or ranking.get("profile") != profile
            or not snapshot_fingerprint or snapshot_fingerprint != ranking.get("snapshot_fingerprint")
            or any(not host.get(k) or host[k] != ranking["execution_host"].get(k)
                   for k in ("chip", "macos_ver", "mlx_ver", "machine"))):
        return {**result, "reason": "incompatible_evidence"}
    matching = [row for row in ranking["decisions"]
                if row["bucket_gb"] == bucket_gb and row["optimization"] == optimization]
    if len(matching) != 1 or matching[0]["status"] != "PASS":
        return result
    decision = matching[0]
    arm = decision["winner"]
    if not arm or arm not in decision["eligible"]:
        return result
    fit = ranking["fits"][arm]
    if not set(ranking["backends"][arm]).issubset(supported_backends):
        return {**result, "reason": "unsupported_backend"}
    if fit["config_hash"] not in available_configs:
        return {**result, "reason": "missing_weights"}
    if (not isinstance(live_limit_bytes, int) or isinstance(live_limit_bytes, bool)
            or fit["peak_bytes"] > min(live_limit_bytes, decision["cap_bytes"])):
        return {**result, "reason": "live_limit"}
    if loaded_config is not None and fit["config_hash"] != loaded_config:
        return {**result, "reason": "drain_before_reload" if active_requests else "reload_required"}
    return {**result, "selected": arm, "config_hash": fit["config_hash"], "reason": decision["basis"]}


class DynamicSiliconPolicy:
    """Unified per-host + per-call Apple Silicon runtime execution policy.

    Probes host hardware once at init (via ``probe_host_hardware()`` when host arguments are
    ``None``), caches chipset/RAM/OS gates, and resolves per-call execution plans in ``O(1)``
    pure Python based on ``batch_size``, ``seq_len``, ``shared_prefix_tokens``, ``num_candidates``,
    ``temperature``, ``mtp_mode``, and Core AI promotion gates.
    """

    def __init__(
        self,
        *,
        profile: ProfileMode = _DEFAULT_PROFILE,
        mlx_cache_limit_mb: int = DEFAULT_MLX_CACHE_LIMIT_MB,
        hw: Mapping[str, Any] | None = None,
        host_mem_gb: float | None = None,
        metal_working_set_gb: float | None = None,
        macos_version: str | None = None,
        apple10_nax: bool | None = None,
        gpu_family: str | None = None,
        chip_brand: str | None = None,
        mlx_enable_tf32: bool | None = None,
        has_calibrated_ane_w8: bool = False,
        promoted_coreai_targets: Iterable[tuple[str, int]] | None = None,
    ) -> None:
        self._explicit_profile: bool = not isinstance(profile, _ImplicitBackfillProfile)
        self.profile: str = _normalize_profile(profile)
        if isinstance(mlx_cache_limit_mb, bool) or int(mlx_cache_limit_mb) < 0:
            raise ValueError(f"mlx_cache_limit_mb must be a non-negative integer, got {mlx_cache_limit_mb!r}")
        self.mlx_cache_limit_mb: int = int(mlx_cache_limit_mb)
        self.host: HostSiliconProfile = _resolve_host_profile(
            hw=hw,
            host_mem_gb=host_mem_gb,
            metal_working_set_gb=metal_working_set_gb,
            macos_version=macos_version,
            apple10_nax=apple10_nax,
            gpu_family=gpu_family,
            chip_brand=chip_brand,
            mlx_enable_tf32=mlx_enable_tf32,
            has_calibrated_ane_w8=has_calibrated_ane_w8,
        )
        self._promoted_coreai_targets: set[tuple[str, int]] = _normalize_promotion_targets(
            promoted_coreai_targets
        )
        self._budgets: dict[str, SiliconBudget] = {
            wl: recommend_silicon_budget(
                self.host.host_mem_gb, self.host.metal_working_set_gb, workload=wl
            )
            for wl in VALID_WORKLOADS
        }

    @property
    def b1_speculative_budget_enabled(self) -> bool:
        """Return True when `B=1` speculative/drafter budget is enabled (`profile == 'interactive'`)."""
        return self.profile == "interactive"

    @property
    def drafter_budget_mb(self) -> float:
        """Estimated MTP drafter memory budget (`0.0` in `'backfill'`, `150.0` in `'interactive'`)."""
        return _MTP_DRAFTER_ESTIMATED_MB if self.profile == "interactive" else 0.0

    def apply_mlx_cache_limit(self) -> int | None:
        """Apply `self.mlx_cache_limit_mb` (`256 MiB` default) via `set_mlx_cache_limit`."""
        from .embeddings import set_mlx_cache_limit

        return set_mlx_cache_limit(self.mlx_cache_limit_mb)

    def poll_thermal_state(self) -> "ThermalStateSnapshot":
        """Poll host macOS thermal state for sustained multi-hour backfill pacing."""
        return poll_macos_thermal_state()

    def sample_host_memory(self) -> "HostMemorySnapshot":
        """Sample live Darwin Mach VM headroom, footprint, and memory pressure."""
        return sample_host_memory()

    def adapt_runtime_limits(
        self,
        *,
        base_b_slots: int,
        base_cache_limit_mb: int | None = None,
        min_b_slots: int = 1,
        uma_ceiling_fraction: float = WIRED_MEMORY_CEILING_FRACTION,
        apply_mlx: bool = False,
        force_poll: bool = False,
        snapshot: "HostMemorySnapshot | None" = None,
    ) -> "MemoryAdaptation":
        """Adapt active batch slots and MLX cache ceiling before crossing the macOS swap cliff."""
        gov = getattr(self, "_memory_governor", None)
        if gov is None:
            gov = LiveMemoryGovernor(uma_ceiling_fraction=uma_ceiling_fraction, min_b_slots=min_b_slots)
            self._memory_governor = gov
        eff_cache = self.mlx_cache_limit_mb if base_cache_limit_mb is None else int(base_cache_limit_mb)
        return gov.adapt(
            base_b_slots=base_b_slots,
            base_cache_limit_mb=eff_cache,
            min_b_slots=min_b_slots,
            force_poll=force_poll,
            apply_mlx=apply_mlx,
            snapshot=snapshot,
        )

    @property
    def promoted_coreai_targets(self) -> frozenset[tuple[str, int]]:
        """Return immutable view of ``(model_name, batch_size)`` pairs promoted to Core AI."""
        return frozenset(self._promoted_coreai_targets)

    def register_coreai_promotion(self, model_name: str, batch_size: int) -> None:
        """Mark a ``(model_name, batch_size)`` pair as having passed Core AI promotion gates."""
        key = str(model_name).strip().lower()
        bsz = int(batch_size)
        if not key:
            raise ValueError("model_name must be non-empty.")
        if bsz < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        self._promoted_coreai_targets.add((key, bsz))

    def budget_for(self, workload: str) -> SiliconBudget:
        """Return cached :class:`SiliconBudget` for ``workload``."""
        wl = str(workload).strip().lower()
        if wl in ("embedding", "encoder"):
            return self._budgets["extraction"]
        if wl not in self._budgets:
            raise ValueError(
                f"Unsupported workload={workload!r}; choose from {(*VALID_WORKLOADS, 'embedding')}"
            )
        return self._budgets[wl]

    def resolve(
        self,
        *,
        batch_size: int | None = None,
        seq_len: int = 512,
        workload: str = "extraction",
        shared_prefix_tokens: int = 0,
        num_candidates: int = 1,
        temperature: float = 0.0,
        has_grammar: bool = False,
        mtp_mode: str = "auto",
        enable_mtp: bool | None = None,
        use_ane: bool = False,
        model_name: str | None = None,
        coreai_promotion_passed: bool = False,
        profile: ProfileMode | None = None,
    ) -> DynamicExecutionPlan:
        """Resolve a per-call :class:`DynamicExecutionPlan` for the given batch and sequence shape."""
        eff_profile = self.profile if profile is None else _normalize_profile(profile)
        profile_gated: ProfileMode | None = (
            eff_profile  # type: ignore[assignment]
            if (profile is not None or self._explicit_profile)
            else None
        )
        if batch_size is None:
            bsz = self.host.extraction_batch_size if eff_profile == "backfill" else 1
        else:
            bsz = int(batch_size)
        if bsz < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        slen = int(seq_len)
        if slen < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len!r}")
        mode_norm = str(mtp_mode).strip().lower()
        if mode_norm not in VALID_MTP_MODES:
            raise ValueError(f"Unsupported mtp_mode={mtp_mode!r}; choose from {VALID_MTP_MODES}")

        wl_norm = str(workload).strip().lower()
        budget = self.budget_for(wl_norm)

        req_mtp = (mode_norm != "off") if enable_mtp is None else bool(enable_mtp)
        spec = select_speculative_policy(
            batch_size=bsz,
            enable_mtp=req_mtp,
            shared_prefix_tokens=shared_prefix_tokens,
            num_candidates=num_candidates,
            has_grammar=has_grammar,
            temperature=temperature,
            use_ane=use_ane,
            apple10_nax=self.host.apple10_nax,
            profile=profile_gated,
        )

        # Lazy drafter loading under mtp_mode="auto": backfill & B>=8 batch jobs pay 0 MB drafter RAM.
        if profile_gated == "backfill" or not req_mtp:
            should_load_drafter = False
        elif mode_norm == "on":
            should_load_drafter = True
        else:
            should_load_drafter = spec.mtp_enabled
        est_drafter_mb = _MTP_DRAFTER_ESTIMATED_MB if should_load_drafter else 0.0

        # Encoder / hetero work-stealing dispatch by batch regime & sequence length.
        if bsz == 1:
            scheduler = "direct_gpu"
        elif bsz <= 4:
            scheduler = "gpu_batched"
        else:
            scheduler = "hetero2_ffd"

        # Apple10 NAX shifts hetero2 GPU share higher vs Apple9 (and further for long contexts).
        if slen >= 2048:
            hetero2_gpu_share = 0.85 if self.host.apple10_nax else 0.65
        else:
            hetero2_gpu_share = self.host.hetero2_gpu_share

        use_fused_swa = bool(
            self.host.fused_swa_sdpa_enabled and slen in self.host.fused_swa_sdpa_seq_lens
        )

        # Keep preferred_ane_backend="coreml_mil" (100% pure ANE) unless OS >= 27.2.1 AND
        # the (model, batch) pair explicitly passed promotion gates.
        model_key = str(model_name).strip().lower() if model_name else None
        promoted = bool(
            coreai_promotion_passed
            or (model_key is not None and (model_key, bsz) in self._promoted_coreai_targets)
        )
        preferred_ane_backend = (
            "coreai" if (self.host.os_coreai_runtime_ready and promoted) else "coreml_mil"
        )

        reason = (
            f"profile={eff_profile}; host={self.host.gpu_family} (nax={self.host.apple10_nax}, "
            f"ram={self.host.host_mem_gb:.0f}GB tier={self.host.ram_tier}, os={self.host.macos_version or 'unknown'}); "
            f"B={bsz}, S={slen}, scheduler={scheduler}, decoder={spec.decoder_mode}, "
            f"ane_backend={preferred_ane_backend} (promoted={promoted}); {spec.reason}"
        )

        return DynamicExecutionPlan(
            workload=wl_norm,
            batch_size=bsz,
            seq_len=slen,
            shared_prefix_tokens=int(shared_prefix_tokens),
            num_candidates=int(num_candidates),
            temperature=float(temperature),
            has_grammar=bool(has_grammar),
            mtp_mode=mode_norm,
            model_name=model_name,
            mtp_enabled=spec.mtp_enabled,
            mtp_draft_k=spec.mtp_draft_k,
            should_load_mtp_drafter=should_load_drafter,
            estimated_drafter_mem_mb=est_drafter_mb,
            decoder_mode=spec.decoder_mode,
            prefix_tree_enabled=spec.prefix_tree_enabled,
            scheduler=scheduler,
            hetero2_gpu_share=hetero2_gpu_share,
            apple10_nax=self.host.apple10_nax,
            fused_swa_sdpa_enabled=self.host.fused_swa_sdpa_enabled,
            use_fused_swa_sdpa=use_fused_swa,
            tf32_nax_gemm_enabled=self.host.tf32_nax_gemm_enabled,
            gemm_schedule=self.host.gemm_schedule,
            ram_tier=self.host.ram_tier,
            memory_limit_gb=budget.memory_limit_gb,
            cache_limit_gb=budget.cache_limit_gb,
            wired_ceiling_gb=budget.wired_ceiling_gb,
            effective_cap_gb=budget.effective_cap_gb,
            extraction_batch_size=self.host.extraction_batch_size,
            ane_ring_variant=self.host.ane_ring_variant,
            qlora_pack_len=self.host.qlora_pack_len,
            qlora_grad_accum=self.host.qlora_grad_accum,
            macos_version=self.host.macos_version,
            os_nax_ready=self.host.os_nax_ready,
            metal4_int_tensor_ops_ready=self.host.metal4_int_tensor_ops_ready,
            ane_core_fix_ready=self.host.ane_core_fix_ready,
            os_coreai_runtime_ready=self.host.os_coreai_runtime_ready,
            preferred_ane_backend=preferred_ane_backend,
            coreai_promotion_passed=promoted,
            speculative=spec,
            budget=budget,
            reason=reason,
            profile=eff_profile,
            mlx_cache_limit_mb=self.mlx_cache_limit_mb,
        )

    def __call__(self, **kwargs: Any) -> DynamicExecutionPlan:
        return self.resolve(**kwargs)


def resolve_dynamic_execution_plan(
    *,
    batch_size: int = 1,
    seq_len: int = 512,
    workload: str = "extraction",
    shared_prefix_tokens: int = 0,
    num_candidates: int = 1,
    temperature: float = 0.0,
    has_grammar: bool = False,
    mtp_mode: str = "auto",
    enable_mtp: bool | None = None,
    use_ane: bool = False,
    model_name: str | None = None,
    coreai_promotion_passed: bool = False,
    profile: ProfileMode | None = None,
    mlx_cache_limit_mb: int = DEFAULT_MLX_CACHE_LIMIT_MB,
    hw: Mapping[str, Any] | None = None,
    host_mem_gb: float | None = None,
    metal_working_set_gb: float | None = None,
    macos_version: str | None = None,
    apple10_nax: bool | None = None,
    gpu_family: str | None = None,
    chip_brand: str | None = None,
    mlx_enable_tf32: bool | None = None,
    has_calibrated_ane_w8: bool = False,
    promoted_coreai_targets: Iterable[tuple[str, int]] | None = None,
) -> DynamicExecutionPlan:
    """One-shot dynamic execution planner (probes ``probe_host_hardware()`` when host args are ``None``)."""
    policy_kw: dict[str, Any] = {
        "mlx_cache_limit_mb": mlx_cache_limit_mb,
        "hw": hw,
        "host_mem_gb": host_mem_gb,
        "metal_working_set_gb": metal_working_set_gb,
        "macos_version": macos_version,
        "apple10_nax": apple10_nax,
        "gpu_family": gpu_family,
        "chip_brand": chip_brand,
        "mlx_enable_tf32": mlx_enable_tf32,
        "has_calibrated_ane_w8": has_calibrated_ane_w8,
        "promoted_coreai_targets": promoted_coreai_targets,
    }
    if profile is not None:
        policy_kw["profile"] = profile
    policy = DynamicSiliconPolicy(**policy_kw)
    return policy.resolve(
        batch_size=batch_size,
        seq_len=seq_len,
        workload=workload,
        shared_prefix_tokens=shared_prefix_tokens,
        num_candidates=num_candidates,
        temperature=temperature,
        has_grammar=has_grammar,
        mtp_mode=mtp_mode,
        enable_mtp=enable_mtp,
        use_ane=use_ane,
        model_name=model_name,
        coreai_promotion_passed=coreai_promotion_passed,
        profile=profile,
    )


# ---------------------------------------------------------------------------
# 6. Persistent Cross-Batch Hetero2 (GPU Head + ANE Tail) Work-Stealing Queue
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeteroWorkItem:
    """One length-tagged work item inside a :class:`Hetero2WorkStealingQueue`."""

    seq_id: int
    orig_index: int
    seq_len: int
    payload: Any


class Hetero2WorkStealingQueue:
    """Thread-safe persistent double-ended queue for 2-way `GPU + ANE` (`hetero2`) work-stealing.

    Longest sequences sit at the head (left) so GPU batches maximize tile saturation, while ANE
    workers steal shortest sequences (`<= max_seq_len`) from the tail (right) concurrently.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._deque: deque[HeteroWorkItem] = deque()
        self._next_seq_id: int = 0
        self.gpu_items_completed: int = 0
        self.ane_items_completed: int = 0
        self.gpu_tokens_completed: int = 0
        self.ane_tokens_completed: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._deque)

    @property
    def gpu_share_actual(self) -> float:
        with self._lock:
            tot = self.gpu_tokens_completed + self.ane_tokens_completed
            return float(self.gpu_tokens_completed) / float(tot) if tot > 0 else 0.0

    def enqueue_batch(
        self,
        items: Sequence[Any],
        *,
        lengths: Sequence[int] | None = None,
    ) -> list[int]:
        """Enqueue a batch of items, keeping the persistent deque sorted longest-first (head) to shortest (tail)."""
        if lengths is not None and len(lengths) != len(items):
            raise ValueError(f"lengths ({len(lengths)}) must match items ({len(items)})")
        if not items:
            return []

        with self._lock:
            seq_ids: list[int] = []
            combined: list[HeteroWorkItem] = list(self._deque)
            for idx, payload in enumerate(items):
                if lengths is not None:
                    slen = max(1, int(lengths[idx]))
                elif hasattr(payload, "__len__"):
                    slen = max(1, len(payload))
                else:
                    slen = 1
                sid = self._next_seq_id
                self._next_seq_id += 1
                seq_ids.append(sid)
                combined.append(HeteroWorkItem(seq_id=sid, orig_index=idx, seq_len=slen, payload=payload))
            combined.sort(key=lambda w: (-w.seq_len, w.seq_id))
            self._deque = deque(combined)
            return seq_ids

    def pop_gpu_batch(
        self,
        max_items: int = 32,
        *,
        max_tokens: int | None = None,
    ) -> list[HeteroWorkItem]:
        """Steal up to `max_items` (and optional `max_tokens` budget) longest items from the head."""
        cap = max(1, int(max_items))
        tok_cap = int(max_tokens) if max_tokens is not None and int(max_tokens) > 0 else None
        out: list[HeteroWorkItem] = []
        tok_acc = 0
        with self._lock:
            while self._deque and len(out) < cap:
                nxt = self._deque[0]
                if tok_cap is not None and out and (tok_acc + nxt.seq_len) > tok_cap:
                    break
                item = self._deque.popleft()
                out.append(item)
                tok_acc += item.seq_len
            self.gpu_items_completed += len(out)
            self.gpu_tokens_completed += tok_acc
        return out

    def pop_ane_item(self, *, max_seq_len: int | None = 512) -> HeteroWorkItem | None:
        """Steal one shortest item from the tail if `seq_len <= max_seq_len`, else `None`."""
        with self._lock:
            if not self._deque:
                return None
            tail = self._deque[-1]
            if max_seq_len is not None and tail.seq_len > int(max_seq_len):
                return None
            item = self._deque.pop()
            self.ane_items_completed += 1
            self.ane_tokens_completed += item.seq_len
            return item

    def pop_ane_batch(
        self,
        max_items: int = 1,
        *,
        max_seq_len: int | None = 512,
    ) -> list[HeteroWorkItem]:
        """Steal up to `max_items` shortest items (`<= max_seq_len`) from the tail."""
        cap = max(1, int(max_items))
        out: list[HeteroWorkItem] = []
        for _ in range(cap):
            it = self.pop_ane_item(max_seq_len=max_seq_len)
            if it is None:
                break
            out.append(it)
        return out

    def run_concurrent(
        self,
        items: Sequence[Any],
        *,
        gpu_fn: Callable[[list[HeteroWorkItem]], Sequence[Any]],
        ane_fn: Callable[[list[HeteroWorkItem]], Sequence[Any]] | None = None,
        lengths: Sequence[int] | None = None,
        gpu_batch_size: int = 32,
        gpu_max_tokens: int | None = None,
        ane_batch_size: int = 1,
        ane_max_seq_len: int | None = 512,
        ane_workers: int = 1,
    ) -> list[Any]:
        """Drain `items` concurrently across GPU (head) and ANE (tail), restoring exact input order."""
        n = len(items)
        if n == 0:
            return []
        seq_ids = self.enqueue_batch(items, lengths=lengths)
        slot_by_sid = {sid: idx for idx, sid in enumerate(seq_ids)}
        results: list[Any] = [None] * n
        res_lock = threading.Lock()
        errors: list[BaseException] = []

        def _store(batch: list[HeteroWorkItem], outs: Sequence[Any]) -> None:
            if len(outs) != len(batch):
                raise RuntimeError(f"Hetero worker returned {len(outs)} outputs for batch of {len(batch)}.")
            with res_lock:
                for wi, val in zip(batch, outs):
                    pos = slot_by_sid.get(wi.seq_id)
                    if pos is not None:
                        results[pos] = val

        def _ane_loop() -> None:
            assert ane_fn is not None
            try:
                while not errors:
                    batch = self.pop_ane_batch(ane_batch_size, max_seq_len=ane_max_seq_len)
                    if not batch:
                        return
                    _store(batch, ane_fn(batch))
            except BaseException as exc:
                with res_lock:
                    errors.append(exc)

        threads: list[threading.Thread] = []
        if ane_fn is not None and int(ane_workers) > 0:
            for _ in range(int(ane_workers)):
                t = threading.Thread(target=_ane_loop, daemon=True)
                t.start()
                threads.append(t)

        try:
            while not errors:
                batch = self.pop_gpu_batch(gpu_batch_size, max_tokens=gpu_max_tokens)
                if not batch:
                    break
                _store(batch, gpu_fn(batch))
        except BaseException as exc:
            with res_lock:
                errors.append(exc)
        finally:
            for t in threads:
                t.join(timeout=10.0)

        if errors:
            raise errors[0]
        return results


# ---------------------------------------------------------------------------
# 7. macOS Thermal State Polling Helper (Foundation ctypes + pmset Fallback)
# ---------------------------------------------------------------------------

_THERMAL_LEVEL_BY_RAW: dict[int, ThermalLevel] = {
    0: "nominal",
    1: "fair",
    2: "serious",
    3: "critical",
}
_PMSET_SPEED_LIMIT_RE = re.compile(r"CPU_Speed_Limit\s*=\s*(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class ThermalStateSnapshot:
    """macOS `NSProcessInfo.thermalState` snapshot and backfill pacing recommendation."""

    raw_state: int
    level: ThermalLevel
    source: str
    throttle_recommended: bool
    recommended_batch_scale: float
    cooldown_sleep_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_state": self.raw_state,
            "level": self.level,
            "source": self.source,
            "throttle_recommended": self.throttle_recommended,
            "recommended_batch_scale": self.recommended_batch_scale,
            "cooldown_sleep_sec": self.cooldown_sleep_sec,
        }


def _read_foundation_thermal_state() -> int | None:
    """Query `[[NSProcessInfo processInfo] thermalState]` via arm64-safe `ctypes` prototypes."""
    if platform.system() != "Darwin":
        return None
    try:
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")

        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p

        cls_ptr = objc.objc_getClass(b"NSProcessInfo")
        if not cls_ptr:
            return None
        sel_proc = objc.sel_registerName(b"processInfo")
        sel_therm = objc.sel_registerName(b"thermalState")
        if not sel_proc or not sel_therm:
            return None

        msg_ptr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        if not msg_ptr:
            return None
        send_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(msg_ptr)
        send_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(msg_ptr)

        proc_info = send_id(cls_ptr, sel_proc)
        if not proc_info:
            return None
        raw = int(send_long(proc_info, sel_therm))
        return max(0, min(3, raw))
    except Exception:
        return None


def _read_pmset_thermal_output() -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        proc = subprocess.run(
            ["pmset", "-g", "therm"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except Exception:
        pass
    return None


def _snapshot_from_raw_thermal(raw: int, source: str) -> ThermalStateSnapshot:
    clamped = max(0, min(3, int(raw)))
    level = _THERMAL_LEVEL_BY_RAW[clamped]
    if clamped <= 1:
        return ThermalStateSnapshot(
            raw_state=clamped,
            level=level,
            source=source,
            throttle_recommended=False,
            recommended_batch_scale=1.0,
            cooldown_sleep_sec=0.0,
        )
    if clamped == 2:
        return ThermalStateSnapshot(
            raw_state=2,
            level="serious",
            source=source,
            throttle_recommended=True,
            recommended_batch_scale=0.5,
            cooldown_sleep_sec=0.05,
        )
    return ThermalStateSnapshot(
        raw_state=3,
        level="critical",
        source=source,
        throttle_recommended=True,
        recommended_batch_scale=0.25,
        cooldown_sleep_sec=0.25,
    )


def poll_macos_thermal_state() -> ThermalStateSnapshot:
    """Poll macOS thermal state via `Foundation` (`NSProcessInfo.thermalState`) or `pmset -g therm` fallback."""
    raw = _read_foundation_thermal_state()
    if raw is not None:
        return _snapshot_from_raw_thermal(raw, "foundation")

    pmset_out = _read_pmset_thermal_output()
    if pmset_out:
        m = _PMSET_SPEED_LIMIT_RE.search(pmset_out)
        if m is not None:
            speed = int(m.group(1))
            if speed <= 50:
                return _snapshot_from_raw_thermal(3, "pmset")
            if speed < 85:
                return _snapshot_from_raw_thermal(2, "pmset")
            if speed < 100:
                return _snapshot_from_raw_thermal(1, "pmset")
            return _snapshot_from_raw_thermal(0, "pmset")
        low = pmset_out.lower()
        if "sleeping" in low or "critical" in low:
            return _snapshot_from_raw_thermal(3, "pmset")
        if "thermal warning" in low and "no thermal warning" not in low:
            return _snapshot_from_raw_thermal(2, "pmset")
        return _snapshot_from_raw_thermal(0, "pmset")

    return _snapshot_from_raw_thermal(0, "fallback")


# --- Live Darwin Mach MemoryGovernor & F_NOCACHE Helpers ---

_MACH_HOST_VM_INFO64 = 4
_MACH_HOST_VM_INFO64_COUNT = 104
_MACH_TASK_VM_INFO = 22
_MACH_TASK_VM_INFO_COUNT = 93
_VM_STAT64_BYTES = _MACH_HOST_VM_INFO64_COUNT * 4  # 416 bytes
_TASK_VM_INFO_BYTES = _MACH_TASK_VM_INFO_COUNT * 4  # 372 bytes

_LIBSYSTEM_LOCK = threading.Lock()
_LIBSYSTEM_MOD: Any = None
_LIBSYSTEM_LOADED: bool = False


def _load_libsystem_mach() -> Any | None:
    """Lazily load and configure Darwin `/usr/lib/libSystem.B.dylib` Mach & sysctl symbols."""
    global _LIBSYSTEM_MOD, _LIBSYSTEM_LOADED
    if _LIBSYSTEM_LOADED:
        return _LIBSYSTEM_MOD
    with _LIBSYSTEM_LOCK:
        if _LIBSYSTEM_LOADED:
            return _LIBSYSTEM_MOD
        if sys.platform != "darwin":
            _LIBSYSTEM_LOADED = True
            return None
        try:
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            lib.mach_host_self.argtypes = []
            lib.mach_host_self.restype = ctypes.c_uint32
            lib.mach_task_self.argtypes = []
            lib.mach_task_self.restype = ctypes.c_uint32
            lib.mach_port_deallocate.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
            lib.mach_port_deallocate.restype = ctypes.c_int
            lib.host_page_size.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint)]
            lib.host_page_size.restype = ctypes.c_int
            lib.host_statistics64.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.host_statistics64.restype = ctypes.c_int
            lib.task_info.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.task_info.restype = ctypes.c_int
            lib.sysctlbyname.argtypes = [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.sysctlbyname.restype = ctypes.c_int
            _LIBSYSTEM_MOD = lib
        except Exception:
            _LIBSYSTEM_MOD = None
        _LIBSYSTEM_LOADED = True
        return _LIBSYSTEM_MOD


def _sysctl_int(lib: Any, name: bytes) -> int | None:
    """Read an integer `sysctlbyname` value (`uint32` or `uint64`) cleanly."""
    buf = ctypes.create_string_buffer(8)
    size = ctypes.c_size_t(8)
    if lib.sysctlbyname(name, ctypes.byref(buf), ctypes.byref(size), None, 0) != 0:
        return None
    if size.value == 4:
        return int(struct.unpack_from("<I", buf.raw, 0)[0])
    if size.value == 8:
        return int(struct.unpack_from("<Q", buf.raw, 0)[0])
    return None


_SWAP_GROWTH_EPS_MIB: float = 1e-6
_SWAP_CRITICAL_DELTA_MIB: float = 64.0


def _sysctl_swap_used_mib(lib: Any) -> float | None:
    """Read Darwin `vm.swapusage` (`struct xsw_usage`) `xsu_used` in MiB without spawning a subprocess."""
    buf = ctypes.create_string_buffer(32)
    size = ctypes.c_size_t(32)
    if lib.sysctlbyname(b"vm.swapusage", ctypes.byref(buf), ctypes.byref(size), None, 0) != 0:
        return None
    if size.value < 24:
        return None
    _total, _avail, used = struct.unpack_from("<QQQ", buf.raw, 0)
    return round(float(used) / float(1 << 20), 2)


@dataclass(frozen=True)
class HostMemorySnapshot:
    """Live Darwin Mach VM headroom, compression credit, task footprint, and OS pressure snapshot."""

    platform: str
    page_size_bytes: int
    host_mem_bytes: int
    available_bytes: int
    healthy_bytes: int
    phys_footprint_bytes: int
    compressed_bytes: int
    file_backed_bytes: int
    inactive_bytes: int
    file_cache_minimum_bytes: int
    free_pages: int
    speculative_pages: int
    external_pages: int
    purgeable_pages: int
    internal_pages: int
    compressor_pages: int
    compressed_pages: int
    compression_credit_bytes: int
    pressure_level: MemoryPressureLevel
    pressure_code: int
    uma_fraction: float
    host_headroom_fraction: float
    source: str
    wired_bytes: int | None = None
    swap_used_mib: float | None = None
    swap_delta_mib: float | None = None
    vm_swapouts: int | None = None

    @property
    def compressor_free_reclaimable_bytes(self) -> int:
        """Compressor-free reclaimable RAM safe to count toward `mlock()` headroom.

        Excludes protected `file_cache_minimum_bytes` pages and anonymous compression credit:
        `(max(0, free - speculative) + max(0, external - filecache_min_pages) + max(0, purgeable)) * page_size`.
        """
        ps = int(self.page_size_bytes)
        if ps <= 0:
            return 0
        fmin_pages = max(0, int(self.file_cache_minimum_bytes)) // ps
        free_avail = max(0, int(self.free_pages) - max(0, int(self.speculative_pages)))
        ext_reclaim = max(0, int(self.external_pages) - fmin_pages)
        purg_reclaim = max(0, int(self.purgeable_pages))
        return int((free_avail + ext_reclaim + purg_reclaim) * ps)

    @property
    def host_mem_gb(self) -> float:
        return float(self.host_mem_bytes) / float(1 << 30)

    @property
    def available_gb(self) -> float:
        return float(self.available_bytes) / float(1 << 30)

    @property
    def healthy_gb(self) -> float:
        return float(self.healthy_bytes) / float(1 << 30)

    @property
    def phys_footprint_gb(self) -> float:
        return float(self.phys_footprint_bytes) / float(1 << 30)

    @property
    def file_backed_gb(self) -> float:
        return float(self.file_backed_bytes) / float(1 << 30)


@dataclass(frozen=True)
class MemoryAdaptation:
    """Adaptive runtime slot/cache limits emitted by `LiveMemoryGovernor`."""

    b_slots: int
    cache_limit_mb: int
    should_clear_cache: bool
    throttle_tier: ThrottleTier
    uma_fraction: float
    headroom_fraction: float
    pressure_level: MemoryPressureLevel
    reason: str


def _validate_optional_target_bucket_gb(target_bucket_gb: int | float | None) -> float | None:
    """Validate an optional decimal GB bucket target (e.g. ``8``, ``16``, ``24``, ``36``, ``48``)."""
    if target_bucket_gb is None:
        return None
    if isinstance(target_bucket_gb, (bool, np.bool_)) or not isinstance(
        target_bucket_gb, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"target_bucket_gb must be a finite positive number or None, got {target_bucket_gb!r}")
    val = float(target_bucket_gb)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"target_bucket_gb must be a finite positive number or None, got {target_bucket_gb!r}")
    scaled = val * _DECIMAL_GB
    if not math.isfinite(scaled) or round(scaled) < 1:
        raise ValueError(f"target_bucket_gb must be a finite positive number or None, got {target_bucket_gb!r}")
    return val


def _decimal_bucket_bytes(host_mem_bytes: int) -> int:
    """Map binary-GiB ``hw.memsize`` values (e.g. ``16 << 30``) to conservative decimal GB bytes (``16e9``).

    Already-decimal synthetic byte counts (e.g. ``16_000_000_000``) are preserved verbatim.
    """
    hb = max(0, int(host_mem_bytes))
    if hb <= 0:
        return 0
    nearest_gib = round(hb / float(_BINARY_GIB))
    if nearest_gib >= 1 and abs(hb - nearest_gib * _BINARY_GIB) < (_BINARY_GIB // 100):
        return int(nearest_gib) * _DECIMAL_GB
    return hb


def _resolve_decimal_cap_basis_bytes(host_mem_bytes: int, target_bucket_gb: float | None) -> int:
    """Return the decimal-GB basis in bytes bounded by both host RAM and optional ``target_bucket_gb``."""
    host_dec = _decimal_bucket_bytes(host_mem_bytes)
    if target_bucket_gb is None:
        return host_dec
    target_dec = int(round(float(target_bucket_gb) * _DECIMAL_GB))
    if target_dec <= 0:
        return host_dec
    return min(host_dec, target_dec) if host_dec > 0 else target_dec


def _validate_optional_non_negative_int_bytes(name: str, value: int | None) -> int | None:
    """Validate an optional non-negative byte count (rejecting bools, floats, and negatives)."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer or None, got {value!r}")
    return int(value)


def _validate_optional_finite_float(name: str, value: float | None) -> float | None:
    """Validate an optional finite numeric value (rejecting bools, NaN, and Inf)."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number or None, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number or None, got {value!r}")
    return val


def _wired_policy_bytes_for_bucket_gb(bucket_gb: float) -> int:
    """Compute binary GiB wired ceiling matching Lean ``wiredPolicyBytes`` on exact integer GiB."""
    gb = float(bucket_gb)
    if not math.isfinite(gb) or gb <= 0.0:
        return 0
    rounded = int(round(gb))
    if rounded > 0 and abs(gb - float(rounded)) <= 1e-9:
        gib_bytes = rounded << 30
        if rounded <= 24:
            return (gib_bytes * 72) // 100
        if rounded >= 48:
            return (gib_bytes * 75) // 100
        return (gib_bytes * (552 + rounded)) // 800
    gib_bytes_f = gb * float(_BINARY_GIB)
    if gb <= 24.0:
        frac = _WIRED_SAFE_LOW_FRAC
    elif gb >= 48.0:
        frac = _WIRED_SAFE_HIGH_FRAC
    else:
        frac = _WIRED_SAFE_LOW_FRAC + (_WIRED_SAFE_HIGH_FRAC - _WIRED_SAFE_LOW_FRAC) * ((gb - 24.0) / 24.0)
    return int(gib_bytes_f * frac)


def _validate_uma_ceiling_fraction(uma_ceiling_fraction: float) -> float:
    """Validate finite numeric `uma_ceiling_fraction` (rejecting bools/NaN/Inf) and clamp to `[0.25, 0.95]`."""
    if isinstance(uma_ceiling_fraction, (bool, np.bool_)) or not isinstance(
        uma_ceiling_fraction, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"uma_ceiling_fraction must be a finite number, got {uma_ceiling_fraction!r}"
        )
    val = float(uma_ceiling_fraction)
    if not math.isfinite(val):
        raise ValueError(
            f"uma_ceiling_fraction must be a finite number, got {uma_ceiling_fraction!r}"
        )
    return max(0.25, min(0.95, val))


def resolve_two_cap_ceiling_bytes(
    host_mem_bytes: int,
    *,
    target_bucket_gb: int | float | None = None,
    uma_ceiling_fraction: float = WIRED_MEMORY_CEILING_FRACTION,
    wired_limit_bytes: int | None = None,
) -> int:
    """Return the binding Two-Cap ceiling in bytes: ``min(wired_cap, decimal_cap)``.

    When ``wired_limit_bytes`` is provided and positive:
      - Under default/conservative ceilings (``uma_ceiling_fraction <= 0.80``), enforces
        ``min(wiredPolicyBytes, wired_limit_bytes, decimal_cap)`` so a tighter live/worker
        Metal wired limit always tightens the ceiling without weakening bucket policy.
      - Under an explicit high ceiling (``uma_ceiling_fraction > 0.80`` paired with an explicit
        ``wired_limit_bytes``), enforces ``min(wired_limit_bytes, decimal_cap)`` so explicit
        ``uma_ceiling=0.85`` + raised ``wired_limit_bytes`` honors the higher decimal ceiling.
    """
    eff_target = _validate_optional_target_bucket_gb(target_bucket_gb)
    ceil_frac = _validate_uma_ceiling_fraction(uma_ceiling_fraction)
    eff_wired_opt = _validate_optional_non_negative_int_bytes("wired_limit_bytes", wired_limit_bytes)
    cap_basis = _resolve_decimal_cap_basis_bytes(int(host_mem_bytes), eff_target)
    if cap_basis <= 0:
        return eff_wired_opt if (eff_wired_opt is not None and eff_wired_opt > 0) else 0
    ceil_bps = round(ceil_frac * 10_000)
    decimal_cap = (cap_basis * ceil_bps) // 10_000
    policy_wired_cap = _wired_policy_bytes_for_bucket_gb(float(cap_basis) / float(_DECIMAL_GB))
    if eff_wired_opt is not None and eff_wired_opt > 0:
        if ceil_frac > WIRED_MEMORY_CEILING_FRACTION + 1e-12:
            wired_cap = eff_wired_opt
        else:
            wired_cap = min(policy_wired_cap, eff_wired_opt) if policy_wired_cap > 0 else eff_wired_opt
    else:
        wired_cap = policy_wired_cap
    return min(wired_cap, decimal_cap) if wired_cap > 0 else decimal_cap


def estimate_host_memory_bytes(
    *,
    free_pages: int,
    speculative_pages: int,
    external_pages: int,
    purgeable_pages: int,
    internal_pages: int,
    compressor_pages: int,
    compressed_pages: int,
    page_size_bytes: int,
    incompressible_pages: int = 0,
    enable_compression_credit: bool = True,
) -> tuple[int, int, int]:
    """Compute `(available_bytes, healthy_bytes, compression_credit_bytes)` from Mach VM page counts.

    Never fabricates a 50% compression credit when ``compressor_pages == 0`` (no observed
    compressor savings) and excludes ``incompressible_pages`` (e.g. resident quantized MLX weights)
    from anonymous-page compression credit.
    """
    ps = int(page_size_bytes)
    free_p = max(0, int(free_pages))
    spec_p = max(0, int(speculative_pages))
    if ps <= 0 or spec_p > free_p:
        return 0, 0, 0

    reclaimable_pages = (free_p - spec_p) + max(0, int(external_pages)) + max(0, int(purgeable_pages))
    credit_pages = 0
    if enable_compression_credit:
        anon_p = max(0, int(internal_pages) - max(0, int(incompressible_pages)))
        comp_occ = max(0, int(compressor_pages))
        comp_stored = max(0, int(compressed_pages))
        if anon_p <= 0 or comp_occ == 0 or comp_stored <= comp_occ:
            credit_pages = 0
        elif (comp_stored // 2) >= comp_occ:
            credit_pages = anon_p // 2
        else:
            credit_pages = max(0, anon_p - (anon_p * comp_occ) // comp_stored)

    available_bytes = (reclaimable_pages + credit_pages) * ps
    healthy_bytes = (reclaimable_pages + (credit_pages // 2)) * ps
    return int(available_bytes), int(healthy_bytes), int(credit_pages * ps)


def sample_host_memory() -> HostMemorySnapshot:
    """Query Darwin Mach `host_statistics64(HOST_VM_INFO64)`, `task_info(TASK_VM_INFO)`, and pressure."""
    plat = sys.platform
    if plat != "darwin":
        return HostMemorySnapshot(
            platform=plat,
            page_size_bytes=4096,
            host_mem_bytes=0,
            available_bytes=0,
            healthy_bytes=0,
            phys_footprint_bytes=0,
            compressed_bytes=0,
            file_backed_bytes=0,
            inactive_bytes=0,
            file_cache_minimum_bytes=0,
            free_pages=0,
            speculative_pages=0,
            external_pages=0,
            purgeable_pages=0,
            internal_pages=0,
            compressor_pages=0,
            compressed_pages=0,
            compression_credit_bytes=0,
            pressure_level="unknown",
            pressure_code=0,
            uma_fraction=0.0,
            host_headroom_fraction=1.0,
            source="fallback",
        )

    lib = _load_libsystem_mach()
    if lib is None:
        return HostMemorySnapshot(
            platform=plat,
            page_size_bytes=16384,
            host_mem_bytes=0,
            available_bytes=0,
            healthy_bytes=0,
            phys_footprint_bytes=0,
            compressed_bytes=0,
            file_backed_bytes=0,
            inactive_bytes=0,
            file_cache_minimum_bytes=0,
            free_pages=0,
            speculative_pages=0,
            external_pages=0,
            purgeable_pages=0,
            internal_pages=0,
            compressor_pages=0,
            compressed_pages=0,
            compression_credit_bytes=0,
            pressure_level="unknown",
            pressure_code=0,
            uma_fraction=0.0,
            host_headroom_fraction=1.0,
            source="fallback",
        )

    host = lib.mach_host_self()
    task = lib.mach_task_self()
    try:
        ps_c = ctypes.c_uint(0)
        page_kr = lib.host_page_size(host, ctypes.byref(ps_c))
        vm_buf = (ctypes.c_uint32 * _MACH_HOST_VM_INFO64_COUNT)()
        vm_cnt = ctypes.c_uint32(_MACH_HOST_VM_INFO64_COUNT)
        vm_kr = lib.host_statistics64(host, _MACH_HOST_VM_INFO64, vm_buf, ctypes.byref(vm_cnt))

        task_buf = (ctypes.c_uint32 * _MACH_TASK_VM_INFO_COUNT)()
        task_cnt = ctypes.c_uint32(_MACH_TASK_VM_INFO_COUNT)
        task_kr = lib.task_info(task, _MACH_TASK_VM_INFO, task_buf, ctypes.byref(task_cnt))
    finally:
        lib.mach_port_deallocate(task, host)

    page_size = int(ps_c.value) if page_kr == 0 and int(ps_c.value) > 0 else 16384
    vm_swapouts: int | None = None
    if vm_kr == 0:
        vm_raw = bytes(vm_buf)
        free_p = int(struct.unpack_from("<I", vm_raw, 0)[0])
        inactive_p = int(struct.unpack_from("<I", vm_raw, 8)[0])
        purgeable_p = int(struct.unpack_from("<I", vm_raw, 88)[0])
        speculative_p = int(struct.unpack_from("<I", vm_raw, 92)[0])
        if len(vm_raw) >= 128 and vm_cnt.value >= 32:
            vm_swapouts = int(struct.unpack_from("<Q", vm_raw, 120)[0])
        compressor_p = int(struct.unpack_from("<I", vm_raw, 128)[0])
        external_p = int(struct.unpack_from("<I", vm_raw, 136)[0])
        internal_p = int(struct.unpack_from("<I", vm_raw, 140)[0])
        compressed_p = int(struct.unpack_from("<Q", vm_raw, 144)[0])
    else:
        free_p = inactive_p = purgeable_p = speculative_p = 0
        compressor_p = external_p = internal_p = compressed_p = 0

    if task_kr == 0:
        t_raw = bytes(task_buf)
        compressed_bytes = int(struct.unpack_from("<Q", t_raw, 120)[0])
        phys_footprint_bytes = int(struct.unpack_from("<Q", t_raw, 144)[0])
    else:
        compressed_bytes = 0
        phys_footprint_bytes = 0

    host_mem_bytes = _sysctl_int(lib, b"hw.memsize") or 0
    file_cache_min_pages = _sysctl_int(lib, b"vm.vm_page_filecache_min") or 0
    swap_used_mib = _sysctl_swap_used_mib(lib)
    pressure_raw = _sysctl_int(lib, b"kern.memorystatus_vm_pressure_level")
    if pressure_raw == DISPATCH_MEMORYPRESSURE_NORMAL:
        pressure_level: MemoryPressureLevel = "normal"
    elif pressure_raw == DISPATCH_MEMORYPRESSURE_WARN:
        pressure_level = "warning"
    elif pressure_raw == DISPATCH_MEMORYPRESSURE_CRITICAL:
        pressure_level = "critical"
    else:
        pressure_level = "unknown"

    incompressible_p = (phys_footprint_bytes + page_size - 1) // page_size if phys_footprint_bytes > 0 else 0
    available_bytes, healthy_bytes, credit_bytes = estimate_host_memory_bytes(
        free_pages=free_p,
        speculative_pages=speculative_p,
        external_pages=external_p,
        purgeable_pages=purgeable_p,
        internal_pages=internal_p,
        compressor_pages=compressor_p,
        compressed_pages=compressed_p,
        page_size_bytes=page_size,
        incompressible_pages=incompressible_p,
        enable_compression_credit=(pressure_level != "critical"),
    )
    uma_frac = (
        float(phys_footprint_bytes) / float(host_mem_bytes)
        if host_mem_bytes > 0
        else 0.0
    )
    headroom_frac = (
        min(1.0, float(available_bytes) / float(host_mem_bytes))
        if host_mem_bytes > 0
        else 1.0
    )
    return HostMemorySnapshot(
        platform=plat,
        page_size_bytes=page_size,
        host_mem_bytes=int(host_mem_bytes),
        available_bytes=int(available_bytes),
        healthy_bytes=int(healthy_bytes),
        phys_footprint_bytes=int(phys_footprint_bytes),
        compressed_bytes=int(compressed_bytes),
        file_backed_bytes=int(external_p * page_size),
        inactive_bytes=int((inactive_p + speculative_p) * page_size),
        file_cache_minimum_bytes=int(file_cache_min_pages * page_size),
        free_pages=free_p,
        speculative_pages=speculative_p,
        external_pages=external_p,
        purgeable_pages=purgeable_p,
        internal_pages=internal_p,
        compressor_pages=compressor_p,
        compressed_pages=compressed_p,
        compression_credit_bytes=int(credit_bytes),
        pressure_level=pressure_level,
        pressure_code=int(pressure_raw or 0),
        uma_fraction=uma_frac,
        host_headroom_fraction=headroom_frac,
        source="mach_host_statistics64" if (vm_kr == 0 and task_kr == 0) else "mach_partial",
        # vm_statistics64.wire_count is the fourth natural_t. Preserve failed samples.
        wired_bytes=(struct.unpack_from("<I", vm_raw, 12)[0] * page_size
                     if vm_kr == 0 and page_kr == 0 and vm_cnt.value >= 4 else None),
        swap_used_mib=swap_used_mib,
        vm_swapouts=vm_swapouts,
    )


def compute_memory_adaptation(
    *,
    base_b_slots: int,
    base_cache_limit_mb: int = DEFAULT_MLX_CACHE_LIMIT_MB,
    min_b_slots: int = 1,
    uma_ceiling_fraction: float = WIRED_MEMORY_CEILING_FRACTION,
    target_bucket_gb: int | float | None = None,
    static_baseline_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    swap_delta_mib: float | None = None,
    snapshot: HostMemorySnapshot | None = None,
) -> MemoryAdaptation:
    """Compute stepped slot/cache limits from live or injected host memory pressure.

    Evaluates ``phys_footprint_bytes`` against conservative decimal-GB bucket thresholds
    (``bucket_gb * 1_000_000_000``) rather than binary GiB ``hw.memsize`` so 16/24/36/48 GB
    caps do not overshoot by +7.37%. When ``static_baseline_bytes > 0`` is supplied and macOS
    reports ``pressure_level == "normal"`` with zero swap growth, gates ``mild`` / ``warn``
    shedding on static-adjusted dynamic headroom and the binding Two-Cap ceiling so high-residency
    packs (e.g. 16 GB ``modeb``, 24 GB ``modea_112h``) do not suffer premature ``B`` halving or
    ``128 MiB`` Metal cache churn while genuine OS pressure, swap growth, or Two-Cap breaches
    still shed immediately.
    """
    b0 = max(1, int(base_b_slots))
    min_b = max(1, min(b0, int(min_b_slots)))
    c0 = max(0, int(base_cache_limit_mb))
    ceil_frac = _validate_uma_ceiling_fraction(uma_ceiling_fraction)
    eff_target_gb = _validate_optional_target_bucket_gb(target_bucket_gb)
    eff_static_opt = _validate_optional_non_negative_int_bytes("static_baseline_bytes", static_baseline_bytes)
    eff_wired_opt = _validate_optional_non_negative_int_bytes("wired_limit_bytes", wired_limit_bytes)
    req_swap_delta = _validate_optional_finite_float("swap_delta_mib", swap_delta_mib)
    snap = snapshot if snapshot is not None else sample_host_memory()
    snap_swap_delta = _validate_optional_finite_float(
        "snapshot.swap_delta_mib", getattr(snap, "swap_delta_mib", None)
    )
    eff_swap_delta = (
        req_swap_delta
        if req_swap_delta is not None
        else (snap_swap_delta if snap_swap_delta is not None else 0.0)
    )
    swap_growing = eff_swap_delta > _SWAP_GROWTH_EPS_MIB
    swap_critical = eff_swap_delta >= _SWAP_CRITICAL_DELTA_MIB

    pressure_norm = str(snap.pressure_level).strip().lower()
    is_os_critical = pressure_norm == "critical"
    is_os_warning = pressure_norm in ("warning", "warn")
    is_os_normal = pressure_norm == "normal"

    cap_basis_bytes = _resolve_decimal_cap_basis_bytes(snap.host_mem_bytes, eff_target_gb)

    if (
        cap_basis_bytes <= 0
        and pressure_norm == "unknown"
        and not swap_growing
        and not (eff_wired_opt is not None and eff_wired_opt > 0 and int(snap.phys_footprint_bytes) > 0)
    ):
        return MemoryAdaptation(
            b_slots=b0,
            cache_limit_mb=c0,
            should_clear_cache=False,
            throttle_tier="none",
            uma_fraction=float(snap.uma_fraction),
            headroom_fraction=float(snap.host_headroom_fraction),
            pressure_level=snap.pressure_level,
            reason="unavailable_fallback",
        )

    eff_uma_frac = float(snap.uma_fraction)
    phys_b = max(0, int(snap.phys_footprint_bytes))
    if cap_basis_bytes > 0 and phys_b > 0:
        eff_uma_frac = max(eff_uma_frac, float(phys_b) / float(cap_basis_bytes))

    uma_warn = max(0.60, ceil_frac - 0.08)
    uma_mild = max(0.50, ceil_frac - 0.15)
    ceil_bps = round(ceil_frac * 10_000)
    warn_bps = round(uma_warn * 10_000)
    mild_bps = round(uma_mild * 10_000)
    decimal_ceil_bytes = (cap_basis_bytes * ceil_bps) // 10_000 if cap_basis_bytes > 0 else 0
    two_cap_bytes = (
        resolve_two_cap_ceiling_bytes(
            snap.host_mem_bytes,
            target_bucket_gb=eff_target_gb,
            uma_ceiling_fraction=ceil_frac,
            wired_limit_bytes=eff_wired_opt,
        )
        if (cap_basis_bytes > 0 or (eff_wired_opt is not None and eff_wired_opt > 0))
        else 0
    )
    at_ceil = eff_uma_frac >= ceil_frac or (
        cap_basis_bytes > 0 and phys_b >= decimal_ceil_bytes
    )
    crit_headroom_bytes = (
        max(512 << 20, min(2 * _DECIMAL_GB, int(0.06 * cap_basis_bytes)))
        if cap_basis_bytes > 0
        else (512 << 20)
    )
    legacy_warn_headroom_bytes = (
        max(1536 << 20, min(3 * _DECIMAL_GB, int(0.10 * cap_basis_bytes)))
        if cap_basis_bytes > 0
        else (1536 << 20)
    )

    static_aware_active = bool(
        eff_static_opt is not None
        and eff_static_opt > 0
        and cap_basis_bytes > 0
        and is_os_normal
        and not swap_growing
    )
    at_two_cap_breach = bool(two_cap_bytes > 0 and phys_b > two_cap_bytes)
    if static_aware_active:
        assert eff_static_opt is not None
        cap_for_static = two_cap_bytes if two_cap_bytes > 0 else decimal_ceil_bytes
        eff_static_b = min(eff_static_opt, cap_for_static)
        dynamic_b = max(0, phys_b - eff_static_b)
        non_static_host_b = max(1, cap_basis_bytes - eff_static_b)
        dyn_runway_to_ceil = max(1, decimal_ceil_bytes - eff_static_b)
        pre_ceil_floor = (
            max(0.78, ceil_frac - 0.02)
            if (two_cap_bytes > 0 and two_cap_bytes < decimal_ceil_bytes)
            else (ceil_frac - 0.02)
        )
        pre_ceil_band = eff_uma_frac >= pre_ceil_floor - 1e-12
        at_warn = (
            at_two_cap_breach
            or (dynamic_b * 10_000 >= non_static_host_b * warn_bps)
            or (pre_ceil_band and dynamic_b * 10_000 >= dyn_runway_to_ceil * 9_000)
        )
        at_mild = (
            (dynamic_b * 10_000 >= non_static_host_b * mild_bps)
            or (pre_ceil_band and dynamic_b * 10_000 >= dyn_runway_to_ceil * 8_000)
        )
        warn_headroom_bytes = min(
            legacy_warn_headroom_bytes,
            max(crit_headroom_bytes, int(0.15 * non_static_host_b)),
        )
    else:
        at_warn = (
            at_two_cap_breach
            or eff_uma_frac >= uma_warn
            or (cap_basis_bytes > 0 and phys_b >= (cap_basis_bytes * warn_bps) // 10_000)
        )
        at_mild = eff_uma_frac >= uma_mild or (
            cap_basis_bytes > 0 and phys_b >= (cap_basis_bytes * mild_bps) // 10_000
        )
        warn_headroom_bytes = legacy_warn_headroom_bytes

    if (
        is_os_critical
        or at_ceil
        or swap_critical
        or (snap.host_mem_bytes > 0 and snap.available_bytes < crit_headroom_bytes)
    ):
        crit_reason = (
            "critical_swap_growth"
            if (swap_critical and not is_os_critical and not at_ceil)
            else "critical_pressure_or_uma_ceiling"
        )
        return MemoryAdaptation(
            b_slots=max(min_b, min(b0, max(1, b0 // 4))),
            cache_limit_mb=min(c0, 64),
            should_clear_cache=True,
            throttle_tier="critical",
            uma_fraction=eff_uma_frac,
            headroom_fraction=float(snap.host_headroom_fraction),
            pressure_level=snap.pressure_level,
            reason=crit_reason,
        )

    if (
        at_warn
        or swap_growing
        or (snap.host_mem_bytes > 0 and snap.healthy_bytes < warn_headroom_bytes)
        or (is_os_warning and eff_uma_frac >= 0.25)
    ):
        if swap_growing and not is_os_warning:
            warn_reason = "swap_growth_detected"
        elif at_two_cap_breach and (static_aware_active or (eff_wired_opt is not None and eff_wired_opt > 0)):
            warn_reason = "two_cap_ceiling_exceeded"
        else:
            warn_reason = "warning_pressure_or_low_healthy_headroom"
        return MemoryAdaptation(
            b_slots=max(min_b, min(b0, max(1, b0 // 2))),
            cache_limit_mb=min(c0, 128),
            should_clear_cache=True,
            throttle_tier="warn",
            uma_fraction=eff_uma_frac,
            headroom_fraction=float(snap.host_headroom_fraction),
            pressure_level=snap.pressure_level,
            reason=warn_reason,
        )

    if is_os_warning:
        return MemoryAdaptation(
            b_slots=b0,
            cache_limit_mb=min(c0, 128),
            should_clear_cache=True,
            throttle_tier="mild",
            uma_fraction=eff_uma_frac,
            headroom_fraction=float(snap.host_headroom_fraction),
            pressure_level=snap.pressure_level,
            reason="os_warning_trim_cache_preserve_slots",
        )

    filecache_tight = (
        snap.file_cache_minimum_bytes > 0
        and snap.file_backed_bytes <= int(snap.file_cache_minimum_bytes * 1.10)
        and snap.host_headroom_fraction < 0.25
    )
    if at_mild or filecache_tight:
        return MemoryAdaptation(
            b_slots=max(min_b, min(b0, max(1, (b0 * 3) // 4))),
            cache_limit_mb=min(c0, max(128, c0 // 2)) if c0 > 0 else 0,
            should_clear_cache=False,
            throttle_tier="mild",
            uma_fraction=eff_uma_frac,
            headroom_fraction=float(snap.host_headroom_fraction),
            pressure_level=snap.pressure_level,
            reason="approaching_uma_or_filecache_min",
        )

    return MemoryAdaptation(
        b_slots=b0,
        cache_limit_mb=c0,
        should_clear_cache=False,
        throttle_tier="none",
        uma_fraction=eff_uma_frac,
        headroom_fraction=float(snap.host_headroom_fraction),
        pressure_level=snap.pressure_level,
        reason="healthy",
    )


_TIER_SEVERITY: dict[ThrottleTier, int] = {"none": 0, "mild": 1, "warn": 2, "critical": 3}

_WIRED_SAFE_LOW_HOST_BYTES: int = 24 << 30
_WIRED_SAFE_HIGH_HOST_BYTES: int = 48 << 30
_WIRED_SAFE_LOW_FRAC: float = 0.72
_WIRED_SAFE_HIGH_FRAC: float = 0.75

_ACTIVE_MLX_CACHE_LIMIT_LOCK = threading.Lock()
_ACTIVE_MLX_CACHE_LIMIT_MB: int | None = None


def get_active_mlx_cache_limit_mb() -> int | None:
    """Return the last MLX cache limit (MiB) applied by `LiveMemoryGovernor`, or `None` if unset."""
    return _ACTIVE_MLX_CACHE_LIMIT_MB


def set_active_mlx_cache_limit_mb(limit_mb: int | None) -> int | None:
    """Record the active process-wide MLX cache limit (MiB) and return the previous value."""
    global _ACTIVE_MLX_CACHE_LIMIT_MB
    if limit_mb is not None:
        if isinstance(limit_mb, bool) or not isinstance(limit_mb, (int, np.integer)):
            raise ValueError(f"limit_mb must be an integer or None, got {limit_mb!r}")
        mb = int(limit_mb)
        if mb < 0:
            raise ValueError(f"limit_mb must be >= 0, got {limit_mb!r}")
    else:
        mb = None
    with _ACTIVE_MLX_CACHE_LIMIT_LOCK:
        prev = _ACTIVE_MLX_CACHE_LIMIT_MB
        _ACTIVE_MLX_CACHE_LIMIT_MB = mb
        return prev


def recommended_safe_wired_limit_bytes(host_bytes: int, rec_max_bytes: int) -> int:
    """Compute a unified-memory-safe Metal `wired_limit` ceiling in bytes (`fs-b3hb`).

    Caps Metal wired residency safely below macOS swap/OOM cliffs:
      - ``<= 24 GiB`` host RAM: ``min(rec_max_bytes, int(0.72 * host_bytes))``
      - ``>= 48 GiB`` host RAM: ``min(rec_max_bytes, int(0.75 * host_bytes))``
      - ``(24 GiB, 48 GiB)``: linear interpolation between ``0.72`` and ``0.75``
        (e.g. ``36 GiB`` -> ``0.735 * host_bytes``).
    """
    host = int(host_bytes)
    rec = int(rec_max_bytes)
    if host <= 0:
        return max(0, rec)
    if host <= _WIRED_SAFE_LOW_HOST_BYTES:
        frac = _WIRED_SAFE_LOW_FRAC
    elif host >= _WIRED_SAFE_HIGH_HOST_BYTES:
        frac = _WIRED_SAFE_HIGH_FRAC
    else:
        span = float(_WIRED_SAFE_HIGH_HOST_BYTES - _WIRED_SAFE_LOW_HOST_BYTES)
        t = float(host - _WIRED_SAFE_LOW_HOST_BYTES) / span
        frac = _WIRED_SAFE_LOW_FRAC + (_WIRED_SAFE_HIGH_FRAC - _WIRED_SAFE_LOW_FRAC) * t
    safe_cap = int(frac * host)
    if rec <= 0:
        return safe_cap
    return min(rec, safe_cap)


def resolve_safe_wired_limit_bytes(
    host_bytes: int | None = None,
    rec_max_bytes: int | None = None,
    *,
    env: Mapping[str, str] | None = None,
    respect_env: bool = True,
    explicit_limit_bytes: int | None = None,
    mx_mod: Any | None = None,
) -> int | None:
    """Resolve the single canonical safe Metal ``wired_limit`` ceiling in bytes.

    Policy:
      - When ``explicit_limit_bytes`` is provided: returns ``explicit_limit_bytes`` (if ``> 0``),
        additionally clamped to ``min(explicit_limit_bytes, env_cap)`` when ``respect_env=True``
        and ``FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`` is set.
      - When ``explicit_limit_bytes`` is ``None``: computes
        ``safe = recommended_safe_wired_limit_bytes(host_bytes, rec_max_bytes)`` (probing
        MLX ``device_info()`` and ``host_phys_memory_bytes()`` lazily only when omitted), then
        clamps to ``min(safe, env_cap)`` (strictly ``<= rec_max_bytes`` when known) if
        ``respect_env=True`` and ``FAST_WORKER_SAFE_WIRED_LIMIT_BYTES`` is set.
      - Returns ``None`` if no positive limit can be determined.
    """
    env_cap: int | None = None
    if respect_env:
        try:
            from .worker_hooks import safe_wired_limit_bytes_from_env

            env_cap = safe_wired_limit_bytes_from_env(env)
        except Exception:
            env_cap = None

    if explicit_limit_bytes is not None:
        target = int(explicit_limit_bytes)
        if target <= 0:
            return None
        if env_cap is not None:
            target = min(target, env_cap)
        return target if target > 0 else None

    eff_host = int(host_bytes) if host_bytes is not None else 0
    eff_rec = int(rec_max_bytes) if rec_max_bytes is not None else 0

    if rec_max_bytes is None or host_bytes is None:
        try:
            from .worker_hooks import _probe_mlx_device_memory_info

            probed_rec, probed_mem = _probe_mlx_device_memory_info(mx_mod)
            if rec_max_bytes is None:
                eff_rec = probed_rec
            if host_bytes is None and eff_host <= 0 and probed_mem > 0:
                eff_host = probed_mem
        except Exception:
            if rec_max_bytes is None:
                eff_rec = 0

    if host_bytes is None and eff_host <= 0:
        try:
            from .hw_check import host_phys_memory_bytes

            eff_host = int(host_phys_memory_bytes(default=0))
        except Exception:
            eff_host = 0

    safe = recommended_safe_wired_limit_bytes(eff_host, eff_rec)
    if env_cap is not None:
        target = min(safe, env_cap) if safe > 0 else env_cap
        if eff_rec > 0:
            target = min(target, eff_rec)
    else:
        target = safe
    return target if target > 0 else None


def _scale_held_b_slots(
    b0: int,
    min_b: int,
    active_tier: ThrottleTier,
    held_b_slots: int,
    held_reason: str = "",
) -> int:
    """Scale `b0` by the active held tier divisor, clamped by `min_b` and `held_b_slots`."""
    if active_tier == "critical":
        tier_b = max(1, b0 // 4)
    elif active_tier == "warn":
        tier_b = max(1, b0 // 2)
    elif active_tier == "mild":
        base_reason = held_reason
        while base_reason.startswith("hysteresis_hold:"):
            base_reason = base_reason[len("hysteresis_hold:") :]
        if base_reason == "os_warning_trim_cache_preserve_slots":
            return max(min_b, b0)
        tier_b = max(1, (b0 * 3) // 4)
    else:
        tier_b = b0
    return max(min_b, min(b0, tier_b, held_b_slots))


class LiveMemoryGovernor:
    """Stateful Darwin Mach governor that throttles slots & MLX cache ahead of the swap cliff."""

    def __init__(
        self,
        *,
        uma_ceiling_fraction: float = WIRED_MEMORY_CEILING_FRACTION,
        target_bucket_gb: int | float | None = None,
        static_baseline_bytes: int | None = None,
        static_weight_aware: bool = True,
        wired_limit_bytes: int | None = None,
        respect_env: bool = True,
        env: Mapping[str, str] | None = None,
        min_b_slots: int = 1,
        poll_interval_sec: float = 0.25,
        clean_polls_to_relax: int = 2,
        shed_cooldown_sec: float = DEFAULT_SHED_COOLDOWN_SEC,
        shed_callbacks: Sequence[Any] = (),
    ) -> None:
        self.uma_ceiling_fraction = _validate_uma_ceiling_fraction(uma_ceiling_fraction)
        self.target_bucket_gb: float | None = _validate_optional_target_bucket_gb(target_bucket_gb)
        self._explicit_static_baseline_bytes: int | None = _validate_optional_non_negative_int_bytes(
            "static_baseline_bytes", static_baseline_bytes
        )
        self._auto_static_baseline_bytes: int | None = None
        self.static_weight_aware: bool = bool(static_weight_aware)
        validated_wired = _validate_optional_non_negative_int_bytes("wired_limit_bytes", wired_limit_bytes)
        self._explicit_wired_limit_bytes: int | None = (
            validated_wired if (validated_wired is not None and validated_wired > 0) else None
        )
        self.respect_env: bool = bool(respect_env)
        self._env: Mapping[str, str] | None = env
        self.min_b_slots = max(1, int(min_b_slots))
        self.poll_interval_sec = max(0.0, float(poll_interval_sec))
        self.clean_polls_to_relax = max(1, int(clean_polls_to_relax))
        self.shed_cooldown_sec = max(0.0, float(shed_cooldown_sec))
        self._lock = threading.Lock()
        self._last_poll_mono: float = -1e9
        self._last_snapshot: HostMemorySnapshot | None = None
        self._last_target_bucket_gb: float | None = self.target_bucket_gb
        self._last_static_baseline_bytes: int | None = (
            self._explicit_static_baseline_bytes if self.static_weight_aware else None
        )
        self._last_wired_limit_bytes: int | None = self._explicit_wired_limit_bytes
        self._baseline_swap_used_mib: float | None = None
        self._prev_swap_used_mib: float | None = None
        self._last_swap_delta_mib: float = 0.0
        self._max_swap_delta_mib: float = 0.0
        self._active_tier: ThrottleTier = "none"
        self._last_adaptation: MemoryAdaptation | None = None
        self._clean_streak: int = 0
        self._last_applied_cache_mb: int | None = None
        self._last_cache_preserved_external: bool = False
        self._cache_ceiling_mb: int | None = None
        self._last_applied_tier: ThrottleTier = "none"
        self._last_shed_applied_tier: ThrottleTier = "none"
        self._last_shed_mono: float = -1e9
        self._last_clear_mono: float = -1e9
        self._poll_epoch: int = 0
        self._last_applied_poll_epoch: int = -1
        self._worker_wired_limit_checked: bool = False
        self._applied_worker_wired_limit_bytes: int | None = None
        self._shed_callbacks: list[Any] = [cb for cb in shed_callbacks if callable(cb)]
        self.polls: int = 0
        self.adaptations_triggered: int = 0
        self.cache_clears: int = 0
        self.shed_callbacks_invoked: int = 0
        self.shed_suppressed_by_cooldown: int = 0
        self.pressure_events: int = 0
        self.peak_phys_footprint_bytes: int = 0
        self.min_available_bytes: int | None = None
        self.min_b_slots_observed: int | None = None

    @property
    def static_baseline_bytes(self) -> int | None:
        """Resolved static weight residency baseline in bytes (explicit or auto-latched), or `None`."""
        with self._lock:
            if self._explicit_static_baseline_bytes is not None:
                return self._explicit_static_baseline_bytes
            return self._auto_static_baseline_bytes

    def set_static_baseline_bytes(self, baseline_bytes: int | None) -> int | None:
        """Explicitly set (or clear via `None`) the static model weight baseline in bytes."""
        validated = _validate_optional_non_negative_int_bytes("baseline_bytes", baseline_bytes)
        with self._lock:
            prev = (
                self._explicit_static_baseline_bytes
                if self._explicit_static_baseline_bytes is not None
                else self._auto_static_baseline_bytes
            )
            self._explicit_static_baseline_bytes = validated
            if validated is None:
                self._auto_static_baseline_bytes = None
            return prev

    @property
    def wired_limit_bytes(self) -> int | None:
        """Resolved tightest live wired-memory cap in bytes (explicit, applied/preserved, or env), or `None`."""
        with self._lock:
            return self._resolve_effective_wired_limit_unlocked()

    def set_wired_limit_bytes(self, wired_limit_bytes: int | None) -> int | None:
        """Explicitly set (or clear via `None`) the wired-memory ceiling in bytes."""
        validated = _validate_optional_non_negative_int_bytes("wired_limit_bytes", wired_limit_bytes)
        eff = validated if (validated is not None and validated > 0) else None
        with self._lock:
            prev = self._explicit_wired_limit_bytes
            self._explicit_wired_limit_bytes = eff
            return prev

    def _resolve_effective_wired_limit_unlocked(self, req_wired_bytes: int | None = None) -> int | None:
        if req_wired_bytes is not None:
            return int(req_wired_bytes) if int(req_wired_bytes) > 0 else None
        cands: list[int] = []
        if self._explicit_wired_limit_bytes is not None and self._explicit_wired_limit_bytes > 0:
            cands.append(int(self._explicit_wired_limit_bytes))
        if self._applied_worker_wired_limit_bytes is not None and self._applied_worker_wired_limit_bytes > 0:
            cands.append(int(self._applied_worker_wired_limit_bytes))
        if self.respect_env:
            try:
                from .worker_hooks import safe_wired_limit_bytes_from_env

                env_cap = safe_wired_limit_bytes_from_env(self._env)
                if env_cap is not None and int(env_cap) > 0:
                    cands.append(int(env_cap))
            except Exception:
                pass
        return min(cands) if cands else None

    def _snapshot_eligible_for_static_baseline_unlocked(
        self,
        snap: HostMemorySnapshot,
        *,
        host_bytes: int | None = None,
        target_bucket_gb: float | None = None,
        wired_limit_bytes: int | None = None,
        swap_delta_mib: float = 0.0,
    ) -> tuple[bool, int]:
        """Unified static-baseline eligibility gate shared by `record_static_baseline()` and `adapt()`."""
        phys_b = max(0, int(snap.phys_footprint_bytes))
        pressure_norm = str(snap.pressure_level).strip().lower()
        if phys_b <= 0 or pressure_norm != "normal" or swap_delta_mib > _SWAP_GROWTH_EPS_MIB:
            return False, phys_b
        eff_host_b = int(snap.host_mem_bytes) if int(snap.host_mem_bytes) > 0 else max(0, int(host_bytes or 0))
        cap_basis = _resolve_decimal_cap_basis_bytes(eff_host_b, target_bucket_gb)
        if cap_basis <= 0:
            return False, phys_b
        ceil_frac = _validate_uma_ceiling_fraction(self.uma_ceiling_fraction)
        ceil_bps = round(ceil_frac * 10_000)
        decimal_ceil_bytes = (cap_basis * ceil_bps) // 10_000
        two_cap = resolve_two_cap_ceiling_bytes(
            eff_host_b,
            target_bucket_gb=target_bucket_gb,
            uma_ceiling_fraction=ceil_frac,
            wired_limit_bytes=wired_limit_bytes,
        )
        auto_latch_frac = (
            (ceil_frac - 0.02)
            if (
                ceil_frac > WIRED_MEMORY_CEILING_FRACTION + 1e-12
                and wired_limit_bytes is not None
                and wired_limit_bytes > 0
            )
            else 0.78
        )
        dec_latch = (cap_basis * round(auto_latch_frac * 10_000)) // 10_000
        auto_latch_cap = min(two_cap, dec_latch) if two_cap > 0 else dec_latch
        crit_hb = max(512 << 20, min(2 * _DECIMAL_GB, int(0.06 * cap_basis)))
        ok = bool(
            phys_b <= auto_latch_cap
            and (decimal_ceil_bytes <= 0 or phys_b < decimal_ceil_bytes)
            and (
                snap.host_mem_bytes <= 0
                or (snap.available_bytes >= crit_hb and snap.healthy_bytes >= crit_hb)
            )
        )
        return ok, phys_b

    def record_static_baseline(
        self,
        baseline_bytes: int | None = None,
        *,
        snapshot: HostMemorySnapshot | None = None,
        host_bytes: int | None = None,
        target_bucket_gb: int | float | None = None,
        wired_limit_bytes: int | None = None,
        replace: bool = False,
    ) -> int | None:
        """Capture post-load static weight residency from an explicit count or live memory snapshot.

        Explicit integer overrides update ``_explicit_static_baseline_bytes``. Snapshot-based
        captures are gated on ``self.static_weight_aware`` and share exact normal-pressure,
        ``dec_78``/Two-Cap, and ``crit_hb`` headroom guards with ``adapt()``. Default
        ``replace=False`` uses downward convergence (``min``) so concurrent engines sharing a
        governor cannot poison the baseline upward; pass ``replace=True`` (or call
        ``reset_static_baseline()``) immediately after a lazy VLM/vision/MTP or small->large
        model load so the static baseline re-calibrates safely upward without tripping premature
        ``B`` halving.
        """
        if baseline_bytes is not None:
            validated = _validate_optional_non_negative_int_bytes("baseline_bytes", baseline_bytes)
            with self._lock:
                self._explicit_static_baseline_bytes = validated
            return validated
        if not self.static_weight_aware:
            return None
        eff_bucket = (
            self.target_bucket_gb
            if target_bucket_gb is None
            else _validate_optional_target_bucket_gb(target_bucket_gb)
        )
        req_wired = _validate_optional_non_negative_int_bytes("wired_limit_bytes", wired_limit_bytes)
        snap = snapshot if snapshot is not None else sample_host_memory()
        snap_swap_delta = _validate_optional_finite_float(
            "snapshot.swap_delta_mib", getattr(snap, "swap_delta_mib", None)
        )
        snap_swap_used = _validate_optional_finite_float(
            "snapshot.swap_used_mib", getattr(snap, "swap_used_mib", None)
        )
        eff_swap_delta = snap_swap_delta if snap_swap_delta is not None else 0.0
        with self._lock:
            eff_wired = self._resolve_effective_wired_limit_unlocked(req_wired)
            eligible, phys_b = self._snapshot_eligible_for_static_baseline_unlocked(
                snap,
                host_bytes=host_bytes,
                target_bucket_gb=eff_bucket,
                wired_limit_bytes=eff_wired,
                swap_delta_mib=eff_swap_delta,
            )
            if not eligible:
                if self._explicit_static_baseline_bytes is not None:
                    return self._explicit_static_baseline_bytes
                return self._auto_static_baseline_bytes
            if (
                replace
                or self._auto_static_baseline_bytes is None
                or phys_b < self._auto_static_baseline_bytes
            ):
                self._auto_static_baseline_bytes = phys_b
            if replace:
                self._explicit_static_baseline_bytes = None
            if snap_swap_used is not None and self._baseline_swap_used_mib is None:
                self._baseline_swap_used_mib = snap_swap_used
                self._prev_swap_used_mib = snap_swap_used
            if self._explicit_static_baseline_bytes is not None:
                return self._explicit_static_baseline_bytes
            return self._auto_static_baseline_bytes

    def reset_static_baseline(
        self,
        baseline_bytes: int | None = None,
        *,
        snapshot: HostMemorySnapshot | None = None,
        host_bytes: int | None = None,
        target_bucket_gb: int | float | None = None,
        wired_limit_bytes: int | None = None,
        recapture: bool = True,
    ) -> int | None:
        """Clear any prior static baseline and optionally re-capture safely after a lazy model load.

        Intended for post-load boundaries (lazy VLM/vision/MTP attachment or small->large model
        swap on a shared lifecycle) where an earlier ``0.35-3.0 GB`` auto-latched baseline would
        otherwise stay pinned by downward-only ``min`` and trigger false ``warn`` throttling.
        """
        if baseline_bytes is not None:
            validated = _validate_optional_non_negative_int_bytes("baseline_bytes", baseline_bytes)
            with self._lock:
                self._explicit_static_baseline_bytes = validated
                self._auto_static_baseline_bytes = None
            return validated
        with self._lock:
            self._explicit_static_baseline_bytes = None
            self._auto_static_baseline_bytes = None
            self._last_static_baseline_bytes = None
        if not recapture or not self.static_weight_aware:
            return None
        return self.record_static_baseline(
            snapshot=snapshot,
            host_bytes=host_bytes,
            target_bucket_gb=target_bucket_gb,
            wired_limit_bytes=wired_limit_bytes,
            replace=True,
        )

    @property
    def active_cache_limit_mb(self) -> int | None:
        """Last MLX cache limit (MiB) applied by this governor, or `None` if not yet applied."""
        with self._lock:
            return self._last_applied_cache_mb

    def register_shed_callback(self, cb: Any) -> None:
        """Register a memory-shed callback (e.g. `prefix_tree.shed`, `grammar_cache.clear`) on pressure."""
        if not callable(cb):
            return
        with self._lock:
            if cb not in self._shed_callbacks:
                self._shed_callbacks.append(cb)

    def unregister_shed_callback(self, cb: Any) -> None:
        with self._lock:
            self._shed_callbacks = [c for c in self._shed_callbacks if c is not cb]

    def _apply_mlx_limits(
        self,
        adaptation: MemoryAdaptation,
        *,
        now: float | None = None,
        never_raise_existing: bool | None = None,
        allow_shed_and_clear: bool = True,
    ) -> int | None:
        now_mono = time.monotonic() if now is None else float(now)
        is_hysteresis_hold = adaptation.reason.startswith("hysteresis_hold:")
        do_check_wired = False
        env_for_wired: Mapping[str, str] | None = None
        snap_host_bytes: int | None = None
        with self._lock:
            if self.respect_env and not self._worker_wired_limit_checked:
                self._worker_wired_limit_checked = True
                do_check_wired = True
                env_for_wired = self._env
                if (
                    self._last_snapshot is not None
                    and int(self._last_snapshot.host_mem_bytes) > 0
                    and self._last_snapshot.source in ("mach_host_statistics64", "mach_partial")
                ):
                    snap_host_bytes = int(self._last_snapshot.host_mem_bytes)
            prev_applied_cache = self._last_applied_cache_mb
            changed_cache = prev_applied_cache != adaptation.cache_limit_mb
            prev_sev = _TIER_SEVERITY[self._last_applied_tier]
            prev_shed_sev = _TIER_SEVERITY[self._last_shed_applied_tier]
            cur_sev = _TIER_SEVERITY[adaptation.throttle_tier]
            escalated = cur_sev > prev_shed_sev
            relaxing_cache = (
                cur_sev < prev_sev
                and prev_applied_cache is not None
                and adaptation.cache_limit_mb > prev_applied_cache
                and not self._last_cache_preserved_external
            )
            eff_never_raise = (
                bool(never_raise_existing)
                if never_raise_existing is not None
                else (not relaxing_cache)
            )
            eff_min_existing_bytes: int | None = (
                (max(0, int(prev_applied_cache)) << 20)
                if (never_raise_existing is None and relaxing_cache and prev_applied_cache is not None)
                else None
            )
            in_shed_tier = (adaptation.throttle_tier in ("warn", "critical")) and (not is_hysteresis_hold)
            shed_cooldown_ready = (now_mono - self._last_shed_mono) >= self.shed_cooldown_sec
            clear_cooldown_ready = (now_mono - self._last_clear_mono) >= self.shed_cooldown_sec

            # Trigger `clear_mlx_arena(0)` and `_shed_callbacks` ONLY on tier escalation
            # (e.g. `none->mild`, `normal->warn`, `warn->critical`) OR once `shed_cooldown_sec`
            # elapses, avoiding quarter-second UAT 16 KiB PTE / outer-shareable `tlbi` thrash (`fs-b3hb`).
            do_shed = allow_shed_and_clear and in_shed_tier and (escalated or shed_cooldown_ready)
            do_clear = (
                allow_shed_and_clear
                and bool(adaptation.should_clear_cache)
                and (not is_hysteresis_hold)
                and (escalated or clear_cooldown_ready)
            )
            if (
                allow_shed_and_clear
                and (in_shed_tier or adaptation.should_clear_cache)
                and (not is_hysteresis_hold)
                and (not do_shed)
                and (not do_clear)
            ):
                self.shed_suppressed_by_cooldown += 1

            self._last_applied_tier = adaptation.throttle_tier
            if (not is_hysteresis_hold and allow_shed_and_clear) or cur_sev <= prev_shed_sev:
                self._last_shed_applied_tier = adaptation.throttle_tier
            if do_shed:
                self._last_shed_mono = now_mono
            if do_clear:
                self._last_clear_mono = now_mono
            callbacks = list(self._shed_callbacks) if do_shed else []

        if do_check_wired:
            try:
                from .worker_hooks import apply_worker_wired_limit_from_env

                applied_wired = apply_worker_wired_limit_from_env(
                    env=env_for_wired,
                    host_bytes=snap_host_bytes,
                    never_raise_existing=True,
                )
                if applied_wired is not None:
                    with self._lock:
                        self._applied_worker_wired_limit_bytes = applied_wired
            except Exception:
                pass

        if not (changed_cache or do_shed or do_clear):
            return None
        applied_cache_mb: int | None = None
        if changed_cache:
            try:
                from .embeddings import set_mlx_cache_limit

                if eff_min_existing_bytes is not None:
                    applied_bytes = set_mlx_cache_limit(
                        adaptation.cache_limit_mb,
                        never_raise_existing=eff_never_raise,
                        min_existing_bytes=eff_min_existing_bytes,
                    )
                else:
                    applied_bytes = set_mlx_cache_limit(
                        adaptation.cache_limit_mb,
                        never_raise_existing=eff_never_raise,
                    )
                if (
                    applied_bytes is not None
                    and not isinstance(applied_bytes, (bool, np.bool_))
                    and isinstance(applied_bytes, (int, np.integer))
                ):
                    applied_mb = max(0, int(applied_bytes) >> 20)
                else:
                    applied_mb = int(adaptation.cache_limit_mb)
                applied_cache_mb = applied_mb
                with self._lock:
                    self._last_applied_cache_mb = applied_mb
                    self._last_cache_preserved_external = bool(
                        (eff_never_raise or eff_min_existing_bytes is not None)
                        and applied_mb < int(adaptation.cache_limit_mb)
                    )
                    if (
                        eff_never_raise
                        and prev_applied_cache is None
                        and self._cache_ceiling_mb is None
                        and applied_mb < int(adaptation.cache_limit_mb)
                    ):
                        self._cache_ceiling_mb = applied_mb
                set_active_mlx_cache_limit_mb(applied_mb)
            except Exception:
                pass
        if do_shed:
            for cb in callbacks:
                try:
                    cb()
                    with self._lock:
                        self.shed_callbacks_invoked += 1
                except Exception:
                    pass
        if do_clear:
            try:
                from .bench import clear_mlx_arena

                clear_mlx_arena(0)
                with self._lock:
                    self.cache_clears += 1
            except Exception:
                pass
        return applied_cache_mb

    def adapt(
        self,
        base_b_slots: int,
        base_cache_limit_mb: int = DEFAULT_MLX_CACHE_LIMIT_MB,
        *,
        min_b_slots: int | None = None,
        target_bucket_gb: int | float | None = None,
        static_baseline_bytes: int | None = None,
        wired_limit_bytes: int | None = None,
        swap_delta_mib: float | None = None,
        force_poll: bool = False,
        apply_mlx: bool = False,
        never_raise_existing: bool | None = None,
        snapshot: HostMemorySnapshot | None = None,
    ) -> MemoryAdaptation:
        eff_min_b = self.min_b_slots if min_b_slots is None else max(1, int(min_b_slots))
        eff_bucket = (
            self.target_bucket_gb
            if target_bucket_gb is None
            else _validate_optional_target_bucket_gb(target_bucket_gb)
        )
        req_static_b = _validate_optional_non_negative_int_bytes(
            "static_baseline_bytes", static_baseline_bytes
        )
        req_wired_b = _validate_optional_non_negative_int_bytes(
            "wired_limit_bytes", wired_limit_bytes
        )
        req_swap_delta = _validate_optional_finite_float("swap_delta_mib", swap_delta_mib)
        now = time.monotonic()
        with self._lock:
            eff_base_cache_mb = max(0, int(base_cache_limit_mb))
            if self._cache_ceiling_mb is not None:
                eff_base_cache_mb = min(eff_base_cache_mb, self._cache_ceiling_mb)
            if req_static_b is not None:
                cached_static_b: int | None = req_static_b
            elif self.static_weight_aware:
                cached_static_b = (
                    self._explicit_static_baseline_bytes
                    if self._explicit_static_baseline_bytes is not None
                    else self._auto_static_baseline_bytes
                )
            else:
                cached_static_b = None
            eff_wired_b = self._resolve_effective_wired_limit_unlocked(req_wired_b)
            used_cached_fast_path = False
            epoch_needs_apply = False
            if snapshot is not None:
                snap = snapshot
                did_poll = True
            elif (
                not force_poll
                and req_swap_delta is None
                and self._last_snapshot is not None
                and self._last_target_bucket_gb == eff_bucket
                and self._last_static_baseline_bytes == cached_static_b
                and self._last_wired_limit_bytes == eff_wired_b
                and (now - self._last_poll_mono) < self.poll_interval_sec
            ):
                assert self._last_adaptation is not None
                used_cached_fast_path = True
                did_poll = False
                cached = self._last_adaptation
                b_scaled = compute_memory_adaptation(
                    base_b_slots=base_b_slots,
                    base_cache_limit_mb=eff_base_cache_mb,
                    min_b_slots=eff_min_b,
                    uma_ceiling_fraction=self.uma_ceiling_fraction,
                    target_bucket_gb=eff_bucket,
                    static_baseline_bytes=cached_static_b,
                    wired_limit_bytes=eff_wired_b,
                    swap_delta_mib=self._last_swap_delta_mib,
                    snapshot=self._last_snapshot,
                )
                b0_fast = max(1, int(base_b_slots))
                min_b_fast = max(1, min(b0_fast, eff_min_b))
                if self._active_tier == "none":
                    fast_b = b0_fast
                    fast_cache = eff_base_cache_mb
                elif (
                    self._active_tier != b_scaled.throttle_tier
                    or cached.reason.startswith("hysteresis_hold:")
                ):
                    fast_b = _scale_held_b_slots(
                        b0_fast, min_b_fast, self._active_tier, cached.b_slots, cached.reason
                    )
                    fast_cache = min(eff_base_cache_mb, cached.cache_limit_mb)
                else:
                    fast_b = b_scaled.b_slots
                    fast_cache = b_scaled.cache_limit_mb
                if apply_mlx and self._last_applied_poll_epoch != self._poll_epoch:
                    epoch_needs_apply = True
                    self._last_applied_poll_epoch = self._poll_epoch
                    fast_should_clear = bool(cached.should_clear_cache)
                else:
                    fast_should_clear = False
                eff = MemoryAdaptation(
                    b_slots=fast_b,
                    cache_limit_mb=fast_cache,
                    should_clear_cache=fast_should_clear,
                    throttle_tier=self._active_tier,
                    uma_fraction=cached.uma_fraction,
                    headroom_fraction=cached.headroom_fraction,
                    pressure_level=cached.pressure_level,
                    reason=cached.reason,
                )
            else:
                snap = sample_host_memory()
                self._last_poll_mono = now
                did_poll = True

            if not used_cached_fast_path:
                if did_poll:
                    self._poll_epoch += 1
                    self._last_snapshot = snap
                    self.polls += 1
                    self.peak_phys_footprint_bytes = max(
                        self.peak_phys_footprint_bytes, int(snap.phys_footprint_bytes)
                    )
                    if snap.available_bytes > 0 and (
                        self.min_available_bytes is None or snap.available_bytes < self.min_available_bytes
                    ):
                        self.min_available_bytes = int(snap.available_bytes)

                snap_swap_delta = _validate_optional_finite_float(
                    "snapshot.swap_delta_mib", getattr(snap, "swap_delta_mib", None)
                )
                snap_swap_used = _validate_optional_finite_float(
                    "snapshot.swap_used_mib", getattr(snap, "swap_used_mib", None)
                )
                if req_swap_delta is not None:
                    eff_swap_delta = req_swap_delta
                elif snap_swap_delta is not None:
                    eff_swap_delta = snap_swap_delta
                elif snap_swap_used is not None:
                    if self._prev_swap_used_mib is None:
                        self._baseline_swap_used_mib = snap_swap_used
                        self._prev_swap_used_mib = snap_swap_used
                        eff_swap_delta = 0.0
                    else:
                        step_delta = round(snap_swap_used - self._prev_swap_used_mib, 4)
                        self._prev_swap_used_mib = snap_swap_used
                        if self._baseline_swap_used_mib is None or snap_swap_used < self._baseline_swap_used_mib:
                            self._baseline_swap_used_mib = snap_swap_used
                        if step_delta > _SWAP_GROWTH_EPS_MIB and self._baseline_swap_used_mib is not None:
                            cum_delta = round(snap_swap_used - self._baseline_swap_used_mib, 4)
                            eff_swap_delta = max(step_delta, cum_delta)
                        else:
                            eff_swap_delta = step_delta
                else:
                    eff_swap_delta = 0.0
                self._last_swap_delta_mib = eff_swap_delta
                if eff_swap_delta > self._max_swap_delta_mib:
                    self._max_swap_delta_mib = eff_swap_delta

                if req_static_b is not None:
                    eff_static_b: int | None = req_static_b
                elif self.static_weight_aware:
                    if self._explicit_static_baseline_bytes is not None:
                        eff_static_b = self._explicit_static_baseline_bytes
                    else:
                        eligible, phys_b = self._snapshot_eligible_for_static_baseline_unlocked(
                            snap,
                            target_bucket_gb=eff_bucket,
                            wired_limit_bytes=eff_wired_b,
                            swap_delta_mib=eff_swap_delta,
                        )
                        if eligible and (
                            self._auto_static_baseline_bytes is None
                            or phys_b < self._auto_static_baseline_bytes
                        ):
                            self._auto_static_baseline_bytes = phys_b
                        eff_static_b = self._auto_static_baseline_bytes
                else:
                    eff_static_b = None

                self._last_target_bucket_gb = eff_bucket
                self._last_static_baseline_bytes = eff_static_b
                self._last_wired_limit_bytes = eff_wired_b
                raw = compute_memory_adaptation(
                    base_b_slots=base_b_slots,
                    base_cache_limit_mb=eff_base_cache_mb,
                    min_b_slots=eff_min_b,
                    uma_ceiling_fraction=self.uma_ceiling_fraction,
                    target_bucket_gb=eff_bucket,
                    static_baseline_bytes=eff_static_b,
                    wired_limit_bytes=eff_wired_b,
                    swap_delta_mib=eff_swap_delta,
                    snapshot=snap,
                )

                prev_sev = _TIER_SEVERITY[self._active_tier]
                raw_sev = _TIER_SEVERITY[raw.throttle_tier]
                if raw_sev >= prev_sev:
                    self._active_tier = raw.throttle_tier
                    self._clean_streak = 0
                    eff = raw
                else:
                    self._clean_streak += 1
                    if self._clean_streak >= self.clean_polls_to_relax:
                        self._active_tier = raw.throttle_tier
                        self._clean_streak = 0
                        eff = raw
                        if self._active_tier == "none" and self._prev_swap_used_mib is not None:
                            self._baseline_swap_used_mib = self._prev_swap_used_mib
                    else:
                        # Hold prior tighter limits until hysteresis streak finishes
                        held = self._last_adaptation or raw
                        b0_hold = max(1, int(base_b_slots))
                        min_b_hold = max(1, min(b0_hold, eff_min_b))
                        eff = MemoryAdaptation(
                            b_slots=_scale_held_b_slots(
                                b0_hold, min_b_hold, self._active_tier, held.b_slots, held.reason
                            ),
                            cache_limit_mb=min(eff_base_cache_mb, held.cache_limit_mb),
                            should_clear_cache=False,
                            throttle_tier=self._active_tier,
                            uma_fraction=raw.uma_fraction,
                            headroom_fraction=raw.headroom_fraction,
                            pressure_level=raw.pressure_level,
                            reason=f"hysteresis_hold:{held.reason}",
                        )

                if eff.throttle_tier != "none":
                    self.pressure_events += 1
                if eff.b_slots < max(1, int(base_b_slots)) or eff.should_clear_cache:
                    self.adaptations_triggered += 1
                if self.min_b_slots_observed is None or eff.b_slots < self.min_b_slots_observed:
                    self.min_b_slots_observed = eff.b_slots
                self._last_adaptation = eff
                if apply_mlx:
                    epoch_needs_apply = self._last_applied_poll_epoch != self._poll_epoch
                    self._last_applied_poll_epoch = self._poll_epoch

        if apply_mlx:
            applied_mb = self._apply_mlx_limits(
                eff,
                now=now,
                never_raise_existing=never_raise_existing,
                allow_shed_and_clear=epoch_needs_apply,
            )
            if applied_mb is not None and applied_mb != eff.cache_limit_mb:
                eff = MemoryAdaptation(
                    b_slots=eff.b_slots,
                    cache_limit_mb=applied_mb,
                    should_clear_cache=eff.should_clear_cache,
                    throttle_tier=eff.throttle_tier,
                    uma_fraction=eff.uma_fraction,
                    headroom_fraction=eff.headroom_fraction,
                    pressure_level=eff.pressure_level,
                    reason=eff.reason,
                )
                if not used_cached_fast_path:
                    with self._lock:
                        self._last_adaptation = eff
        return eff

    def stats(self) -> dict[str, Any]:
        with self._lock:
            eff_static_b = (
                self._explicit_static_baseline_bytes
                if self._explicit_static_baseline_bytes is not None
                else self._auto_static_baseline_bytes
            )
            return {
                "polls": self.polls,
                "adaptations_triggered": self.adaptations_triggered,
                "cache_clears": self.cache_clears,
                "shed_callbacks_invoked": self.shed_callbacks_invoked,
                "shed_suppressed_by_cooldown": self.shed_suppressed_by_cooldown,
                "shed_cooldown_sec": self.shed_cooldown_sec,
                "active_cache_limit_mb": self._last_applied_cache_mb,
                "pressure_events": self.pressure_events,
                "active_tier": self._active_tier,
                "target_bucket_gb": self.target_bucket_gb,
                "static_baseline_bytes": eff_static_b,
                "static_weight_aware": self.static_weight_aware,
                "last_swap_delta_mib": round(self._last_swap_delta_mib, 2),
                "max_swap_delta_mib": round(self._max_swap_delta_mib, 2),
                "min_b_slots_observed": self.min_b_slots_observed,
                "peak_phys_footprint_gb": round(self.peak_phys_footprint_bytes / float(_DECIMAL_GB), 4),
                "min_available_gb": (
                    round(self.min_available_bytes / float(_DECIMAL_GB), 4)
                    if self.min_available_bytes is not None
                    else None
                ),
            }


class WaveMemoryReclaimer:
    """Decouple fast `<0.2 ms` ``mx.clear_cache()`` from stop-the-world ``gc.collect()`` on ``B=1`` waves (Row 210).

    Consolidates the empirically validated wave-reclamation policy across ``fast-gemma4``,
    ``fast-gpt-oss``, ``fast-qwen4``, ``fast-ocr``, and ``fast-decision-models``:
      - Steady-state ``B=1`` turns under low cache pressure (``<= 384 MiB`` on ``>=32 GiB`` hosts,
        ``<= 192 MiB`` on low-RAM hosts) skip both ``gc.collect()`` and full-pool Metal flushes.
      - Moderate Metal cache growth above the Metal watermark triggers only fast ``mx.clear_cache()``.
      - Large-sequence waves (``cap_full >= 2048``, ``prompt_tokens >= 4096``,
        ``max_tokens >= 2048``), severe cache/UMA pressure (``> min(10% host RAM, 1/2 GiB)`` or
        ``active + cache > 72% host RAM``), or periodic cadence (default every ``64`` steady-state
        waves, including ``B > 1`` so multi-stream batches skip per-wave stop-the-world GC) run
        ``gc.collect()`` + ``mx.clear_cache()``.
    """

    def __init__(
        self,
        *,
        host_memory_bytes: int = 0,
        is_low_ram: bool | None = None,
        b1_gc_period: int = 64,
        gate_b1_wave_gc: bool = True,
        uma_pressure_fraction: float = 0.72,
    ) -> None:
        self.host_memory_bytes: int = max(0, int(host_memory_bytes or 0))
        self.is_low_ram: bool | None = None if is_low_ram is None else bool(is_low_ram)
        self.b1_gc_period: int = max(0, int(b1_gc_period))
        self.gate_b1_wave_gc: bool = bool(gate_b1_wave_gc)
        self.uma_pressure_fraction: float = max(0.25, min(0.95, float(uma_pressure_fraction)))
        self.skip_count: int = 0
        self.reclaim_calls: int = 0
        self.gc_runs: int = 0
        self.cache_clears: int = 0
        self.arrow_pool_releases: int = 0

    @staticmethod
    def _release_loaded_pyarrow_pool() -> bool:
        """Release unused PyArrow default-pool arenas strictly when ``pyarrow`` is already imported."""
        pa_mod = sys.modules.get("pyarrow")
        if pa_mod is None:
            return False
        pool_fn = getattr(pa_mod, "default_memory_pool", None)
        if not callable(pool_fn):
            return False
        try:
            pool = pool_fn()
            release_fn = getattr(pool, "release_unused", None)
            if callable(release_fn):
                release_fn()
                return True
        except Exception:
            pass
        return False

    @staticmethod
    def compute_gc_watermark_bytes(
        host_memory_bytes: int = 0,
        *,
        is_low_ram: bool | None = None,
    ) -> int:
        """High-pressure Python GC watermark for steady-state ``B=1`` waves: ``min(10% host RAM, 1/2 GiB)``."""
        host_b = max(0, int(host_memory_bytes or 0))
        low_ram = (0 < host_b < (32 << 30)) if is_low_ram is None else bool(is_low_ram)
        if host_b > 0:
            cap = (1 << 30) if low_ram else (2 << 30)
            return max(512 << 20, min(int(host_b * 0.10), cap))
        return (512 << 20) if low_ram else (2 << 30)

    @staticmethod
    def compute_metal_watermark_bytes(
        host_memory_bytes: int = 0,
        *,
        is_low_ram: bool | None = None,
    ) -> int:
        """Metal cache flush watermark strictly above 256 MiB cache limit on ``>=32 GiB`` hosts."""
        host_b = max(0, int(host_memory_bytes or 0))
        low_ram = (0 < host_b < (32 << 30)) if is_low_ram is None else bool(is_low_ram)
        return (192 << 20) if low_ram else (384 << 20)

    def gc_watermark_bytes(
        self,
        *,
        host_memory_bytes: int | None = None,
        is_low_ram: bool | None = None,
    ) -> int:
        eff_host = self.host_memory_bytes if host_memory_bytes is None else max(0, int(host_memory_bytes or 0))
        eff_low = self.is_low_ram if is_low_ram is None else bool(is_low_ram)
        return self.compute_gc_watermark_bytes(eff_host, is_low_ram=eff_low)

    def reclaim(
        self,
        *,
        batch_w: int = 1,
        n_docs: int = 1,
        cap_full: int = 0,
        prompt_tokens: int = 0,
        max_tokens: int = 0,
        clear_mlx_on_small_batch: bool = True,
        host_memory_bytes: int | None = None,
        is_low_ram: bool | None = None,
        gate_enabled: bool | None = None,
        b1_gc_period: int | None = None,
        force_metal_clear: bool = False,
        mx_mod: Any | None = None,
    ) -> bool:
        """Execute decoupled wave reclamation and return ``True`` if GC or Metal cache clear ran."""
        self.reclaim_calls += 1
        mx = mx_mod
        if mx is None:
            mx = sys.modules.get("mlx.core")
            if mx is None:
                try:
                    mx = importlib.import_module("mlx.core")
                except Exception:
                    mx = None

        eff_gate = self.gate_b1_wave_gc if gate_enabled is None else bool(gate_enabled)
        eff_host = self.host_memory_bytes if host_memory_bytes is None else max(0, int(host_memory_bytes or 0))
        if is_low_ram is not None:
            eff_low = bool(is_low_ram)
        elif self.is_low_ram is not None:
            eff_low = bool(self.is_low_ram)
        else:
            eff_low = 0 < eff_host < (32 << 30)

        cache_bytes = 0
        get_cm = getattr(mx, "get_cache_memory", None) if mx is not None else None
        if callable(get_cm):
            try:
                cache_bytes = int(get_cm())
            except Exception:
                cache_bytes = 0

        clear_fn = getattr(mx, "clear_cache", None) if mx is not None else None
        metal_watermark = self.compute_metal_watermark_bytes(eff_host, is_low_ram=eff_low)

        if not eff_gate:
            gc.collect()
            self.gc_runs += 1
            self.skip_count = 0
            if self._release_loaded_pyarrow_pool():
                self.arrow_pool_releases += 1
            if callable(clear_fn):
                clear_fn()
                self.cache_clears += 1
            return True

        # Keep steady-state B > 1 waves off stop-the-world per-wave gc.collect() unless
        # sequence dimensions, cache/UMA pressure, or the periodic GC cadence require it.
        large_wave = (
            int(cap_full) >= 2048
            or int(prompt_tokens) >= 4096
            or int(max_tokens) >= 2048
        )
        gc_watermark = self.compute_gc_watermark_bytes(eff_host, is_low_ram=eff_low)
        active_bytes = 0
        get_am = getattr(mx, "get_active_memory", None) if mx is not None else None
        if callable(get_am):
            try:
                active_bytes = int(get_am())
            except Exception:
                active_bytes = 0
        uma_pressure = eff_host > 0 and (active_bytes + cache_bytes) > int(eff_host * self.uma_pressure_fraction)
        severe_gc_pressure = cache_bytes > gc_watermark or uma_pressure

        period = self.b1_gc_period if b1_gc_period is None else int(b1_gc_period)
        periodic_due = False
        if not large_wave and not severe_gc_pressure and period > 0:
            skip_cnt = self.skip_count + 1
            if skip_cnt >= period:
                periodic_due = True
                self.skip_count = 0
            else:
                self.skip_count = skip_cnt

        did_gc = False
        if large_wave or severe_gc_pressure or periodic_due:
            gc.collect()
            self.gc_runs += 1
            self.skip_count = 0
            did_gc = True
            if self._release_loaded_pyarrow_pool():
                self.arrow_pool_releases += 1
            if not clear_mlx_on_small_batch and callable(get_cm):
                try:
                    cache_bytes = int(get_cm())
                except Exception:
                    pass

        did_clear = False
        should_clear_mlx = (
            bool(force_metal_clear)
            or cache_bytes > metal_watermark
            or uma_pressure
            or int(batch_w) > 1
            or int(n_docs) >= 8
            or int(cap_full) >= 2048
            or int(prompt_tokens) >= 4096
            or int(max_tokens) >= 2048
            or (did_gc and clear_mlx_on_small_batch)
        )
        if should_clear_mlx and callable(clear_fn):
            clear_fn()
            self.cache_clears += 1
            did_clear = True

        return did_gc or did_clear

    def stats(self) -> dict[str, Any]:
        return {
            "reclaim_calls": self.reclaim_calls,
            "gc_runs": self.gc_runs,
            "cache_clears": self.cache_clears,
            "arrow_pool_releases": self.arrow_pool_releases,
            "skip_count": self.skip_count,
            "b1_gc_period": self.b1_gc_period,
            "gate_b1_wave_gc": self.gate_b1_wave_gc,
        }


class EngineMemoryLifecycle:
    """Unified RAII engine memory lifecycle controller (`fs-ae3e`).

    Combines:
      1. Safe Metal ``wired_limit`` (via ``apply_safe_wired_limit`` / ``resolve_safe_wired_limit_bytes``)
         and MLX cache/memory limit application with exact restoration on ``close()``.
      2. ``LiveMemoryGovernor`` with Row 207 ``5.0 s`` debounced ``clear_mlx_arena`` and shed callbacks.
      3. ``WaveMemoryReclaimer`` with Row 210 decoupled ``mx.clear_cache()`` vs ``gc.collect()``.

    Zero MLX import occurs until ``enter()`` or ``reclaim_wave()`` is called (unless ``mx_mod`` is passed).
    """

    def __init__(
        self,
        *,
        cache_limit_bytes: int | None = None,
        memory_limit_bytes: int | None = None,
        apply_wired_limit: bool = True,
        wired_limit_bytes: int | None = None,
        host_bytes: int | None = None,
        rec_max_bytes: int | None = None,
        respect_env: bool = True,
        never_raise_existing: bool = False,
        metal_active_fn: Callable[[], bool] | None = None,
        host_memory_bytes_fn: Callable[..., int] | None = None,
        env: Mapping[str, str] | None = None,
        mx_mod: Any | None = None,
        uma_ceiling_fraction: float = WIRED_MEMORY_CEILING_FRACTION,
        target_bucket_gb: int | float | None = None,
        static_baseline_bytes: int | None = None,
        static_weight_aware: bool = True,
        min_b_slots: int = 1,
        poll_interval_sec: float = 0.25,
        shed_cooldown_sec: float = DEFAULT_SHED_COOLDOWN_SEC,
        shed_callbacks: Sequence[Callable[..., Any]] = (),
        governor: LiveMemoryGovernor | None = None,
        reclaimer: WaveMemoryReclaimer | None = None,
    ) -> None:
        self.cache_limit_bytes: int | None = (
            int(cache_limit_bytes)
            if cache_limit_bytes is not None
            and not isinstance(cache_limit_bytes, (bool, np.bool_))
            and int(cache_limit_bytes) >= 0
            else None
        )
        self.memory_limit_bytes: int | None = (
            int(memory_limit_bytes) if memory_limit_bytes is not None and int(memory_limit_bytes) > 0 else None
        )
        self.apply_wired_limit: bool = bool(apply_wired_limit)
        validated_wl = _validate_optional_non_negative_int_bytes("wired_limit_bytes", wired_limit_bytes)
        self.wired_limit_bytes: int | None = (
            validated_wl if (validated_wl is not None and validated_wl > 0) else None
        )
        self._explicit_host_bytes: int | None = int(host_bytes) if host_bytes is not None and int(host_bytes) > 0 else None
        self._explicit_rec_max_bytes: int | None = (
            int(rec_max_bytes) if rec_max_bytes is not None and int(rec_max_bytes) > 0 else None
        )
        self.respect_env: bool = bool(respect_env)
        self.never_raise_existing: bool = bool(never_raise_existing)
        self._metal_active_fn = metal_active_fn
        self._host_memory_bytes_fn = host_memory_bytes_fn
        self._env = env
        self._mx_mod = mx_mod
        self._lock = threading.RLock()

        self._owns_governor: bool = governor is None
        self.governor: LiveMemoryGovernor = (
            governor
            if governor is not None
            else LiveMemoryGovernor(
                uma_ceiling_fraction=uma_ceiling_fraction,
                target_bucket_gb=target_bucket_gb,
                static_baseline_bytes=static_baseline_bytes,
                static_weight_aware=static_weight_aware,
                wired_limit_bytes=self.wired_limit_bytes,
                respect_env=self.respect_env,
                env=self._env,
                min_b_slots=min_b_slots,
                poll_interval_sec=poll_interval_sec,
                shed_cooldown_sec=shed_cooldown_sec,
                shed_callbacks=(),
            )
        )
        self._owned_callbacks: list[Callable[..., Any]] = []
        for cb in shed_callbacks:
            self.register_shed_callback(cb)

        init_host = self._explicit_host_bytes or 0
        self.reclaimer: WaveMemoryReclaimer = (
            reclaimer if reclaimer is not None else WaveMemoryReclaimer(host_memory_bytes=init_host)
        )

        self.host_memory_bytes: int = init_host
        self.max_rec_ws_bytes: int = self._explicit_rec_max_bytes or 0
        self.applied_wired_limit_bytes: int | None = None
        self.effective_wired_limit_bytes: int | None = None
        self.effective_cache_limit_bytes: int | None = None
        self.prev_wired_limit_bytes: int | None = None
        self.prev_cache_limit_bytes: int | None = None
        self._preserved_cache_limit_bytes: int | None = None
        self.prev_memory_limit_bytes: int | None = None
        self._prev_active_cache_limit_mb: int | None = None
        self._has_prev_active_cache_limit: bool = False
        self._entered: bool = False
        self._closed: bool = False

    @property
    def entered(self) -> bool:
        return self._entered

    @property
    def closed(self) -> bool:
        return self._closed

    def _resolve_mx(self) -> Any | None:
        if self._mx_mod is not None:
            return self._mx_mod
        mx = sys.modules.get("mlx.core")
        if mx is not None:
            self._mx_mod = mx
            return mx
        try:
            mx = importlib.import_module("mlx.core")
            self._mx_mod = mx
            return mx
        except Exception:
            return None

    def _set_limit_guarded(
        self,
        mx: Any,
        setter_name: str,
        limit: int,
        *,
        zero_is_unset: bool = False,
        allow_zero: bool = False,
        never_raise_override: bool | None = None,
    ) -> tuple[int | None, int | None]:
        setter = getattr(mx, setter_name, None)
        limit_val = int(limit)
        if not callable(setter) or (limit_val < 0 if allow_zero else limit_val <= 0):
            return None, None
        try:
            raw_old = setter(limit_val)
        except Exception:
            return None, None
        old: int | None = None
        if raw_old is not None and not isinstance(raw_old, (bool, np.bool_)):
            if not (isinstance(raw_old, (float, np.floating)) and not math.isfinite(float(raw_old))):
                try:
                    old = int(raw_old)
                except (TypeError, ValueError, OverflowError):
                    old = None
        never_raise = self.never_raise_existing if never_raise_override is None else bool(never_raise_override)
        if never_raise and old is not None and old >= 0:
            if (old != 0 or not zero_is_unset) and old <= limit_val:
                try:
                    if old < limit_val:
                        setter(old)
                    if setter_name == "set_wired_limit":
                        self.effective_wired_limit_bytes = old
                    elif setter_name == "set_cache_limit":
                        self.effective_cache_limit_bytes = old
                except Exception:
                    if setter_name == "set_wired_limit":
                        self.effective_wired_limit_bytes = None
                        return None, None
                    if setter_name == "set_cache_limit":
                        # Rollback failed after `setter(limit_val)` succeeded; keep `limit_val`
                        # (matching `set_mlx_cache_limit`) and return `old` so `close()` can retry.
                        self.effective_cache_limit_bytes = limit_val
                        return limit_val, old
                return None, None
        if setter_name == "set_wired_limit":
            self.effective_wired_limit_bytes = limit_val
        elif setter_name == "set_cache_limit":
            self.effective_cache_limit_bytes = limit_val
        return limit_val, old

    def enter(self) -> EngineMemoryLifecycle:
        """Apply configured MLX memory, cache, and safe wired limits (idempotent)."""
        with self._lock:
            if self._entered:
                return self
            self._closed = False
            if self._metal_active_fn is not None:
                try:
                    if not self._metal_active_fn():
                        return self
                except Exception:
                    return self

            mx = self._resolve_mx()
            if mx is None:
                self._entered = True
                return self

            dev_rec = self._explicit_rec_max_bytes or 0
            dev_mem = 0
            dev_info_fn = getattr(mx, "device_info", None)
            if callable(dev_info_fn):
                try:
                    dev = dev_info_fn()
                    if isinstance(dev, Mapping):
                        if dev_rec <= 0:
                            dev_rec = int(dev.get("max_recommended_working_set_size", 0) or 0)
                        dev_mem = int(dev.get("memory_size", 0) or 0)
                except Exception:
                    pass

            eff_host = self._explicit_host_bytes or 0
            if eff_host <= 0 and self._host_memory_bytes_fn is not None:
                try:
                    eff_host = int(self._host_memory_bytes_fn(default=0))
                except TypeError:
                    try:
                        eff_host = int(self._host_memory_bytes_fn())
                    except Exception:
                        eff_host = 0
                except Exception:
                    eff_host = 0
            if eff_host <= 0 and dev_mem > 0:
                eff_host = dev_mem
            if eff_host <= 0 and self._host_memory_bytes_fn is None:
                try:
                    from .hw_check import host_phys_memory_bytes

                    eff_host = int(host_phys_memory_bytes(default=0))
                except Exception:
                    eff_host = 0

            self.host_memory_bytes = eff_host
            self.max_rec_ws_bytes = dev_rec
            if eff_host > 0 and self.reclaimer.host_memory_bytes <= 0:
                self.reclaimer.host_memory_bytes = eff_host

            if self.memory_limit_bytes is not None:
                _applied_mem, prev_mem = self._set_limit_guarded(mx, "set_memory_limit", self.memory_limit_bytes)
                self.prev_memory_limit_bytes = prev_mem

            if self.cache_limit_bytes is not None:
                applied_cache, prev_cache = self._set_limit_guarded(
                    mx, "set_cache_limit", self.cache_limit_bytes, allow_zero=True
                )
                self.prev_cache_limit_bytes = prev_cache
                self._preserved_cache_limit_bytes = (
                    self.effective_cache_limit_bytes
                    if (applied_cache is None and self.effective_cache_limit_bytes is not None)
                    else None
                )
                eff_cache = (
                    applied_cache
                    if applied_cache is not None
                    else self.effective_cache_limit_bytes
                )
                if eff_cache is not None:
                    self._record_governor_cache_mb(max(0, int(eff_cache) >> 20), set_ceiling=self.never_raise_existing)

            if self.apply_wired_limit:
                if self.never_raise_existing:
                    try:
                        target = resolve_safe_wired_limit_bytes(
                            host_bytes=eff_host,
                            rec_max_bytes=dev_rec,
                            env=self._env,
                            respect_env=self.respect_env,
                            explicit_limit_bytes=self.wired_limit_bytes,
                            mx_mod=mx,
                        )
                        if target is not None and target > 0:
                            applied_wl, prev_wl = self._set_limit_guarded(
                                mx, "set_wired_limit", target, zero_is_unset=True
                            )
                            self.applied_wired_limit_bytes = applied_wl
                            self.prev_wired_limit_bytes = prev_wl
                    except Exception:
                        self.applied_wired_limit_bytes = None
                        self.effective_wired_limit_bytes = None
                        self.prev_wired_limit_bytes = None
                else:
                    try:
                        from .bench import apply_safe_wired_limit

                        applied_wl, prev_wl = apply_safe_wired_limit(
                            self.wired_limit_bytes,
                            env=self._env,
                            host_bytes=eff_host or None,
                            rec_max_bytes=dev_rec or None,
                            respect_env=self.respect_env,
                            mx_mod=mx,
                        )
                        self.applied_wired_limit_bytes = applied_wl
                        self.effective_wired_limit_bytes = applied_wl
                        self.prev_wired_limit_bytes = prev_wl
                    except Exception:
                        self.applied_wired_limit_bytes = None
                        self.effective_wired_limit_bytes = None
                        self.prev_wired_limit_bytes = None
                eff_wl = (
                    self.effective_wired_limit_bytes
                    if self.effective_wired_limit_bytes is not None
                    else self.applied_wired_limit_bytes
                )
                if eff_wl is not None and eff_wl > 0:
                    with self.governor._lock:
                        self.governor._worker_wired_limit_checked = True
                        self.governor._applied_worker_wired_limit_bytes = int(eff_wl)

            self._entered = True
            return self

    def register_shed_callback(self, cb: Callable[..., Any]) -> None:
        if not callable(cb):
            return
        with self._lock:
            self.governor.register_shed_callback(cb)
            if cb not in self._owned_callbacks:
                self._owned_callbacks.append(cb)

    def unregister_shed_callback(self, cb: Callable[..., Any]) -> None:
        with self._lock:
            self.governor.unregister_shed_callback(cb)
            self._owned_callbacks = [c for c in self._owned_callbacks if c is not cb]

    def _record_governor_cache_mb(self, cache_mb: int, *, set_ceiling: bool) -> None:
        mb = max(0, int(cache_mb))
        with self.governor._lock:
            self.governor._last_applied_cache_mb = mb
            self.governor._last_cache_preserved_external = False
            if set_ceiling:
                self.governor._cache_ceiling_mb = (
                    mb
                    if self.governor._cache_ceiling_mb is None
                    else min(self.governor._cache_ceiling_mb, mb)
                )
        if not self._has_prev_active_cache_limit:
            self._prev_active_cache_limit_mb = set_active_mlx_cache_limit_mb(mb)
            self._has_prev_active_cache_limit = True
        else:
            set_active_mlx_cache_limit_mb(mb)

    def tighten_cache_limit(self, limit_bytes: int) -> int | None:
        """Lower the lifecycle cache cap without ever raising an existing tighter cap.

        Preserves `prev_cache_limit_bytes` from `enter()` so `close()` restores
        the original pre-lifecycle MLX cache limit.
        """
        if (
            isinstance(limit_bytes, (bool, np.bool_))
            or not isinstance(limit_bytes, (int, np.integer))
            or int(limit_bytes) < 0
        ):
            raise ValueError(f"limit_bytes must be a non-negative integer, got {limit_bytes!r}")
        target = int(limit_bytes)
        with self._lock:
            if self._entered and self.cache_limit_bytes is not None and target >= self.cache_limit_bytes:
                return self.effective_cache_limit_bytes
            self.cache_limit_bytes = (
                target if self.cache_limit_bytes is None else min(self.cache_limit_bytes, target)
            )
            if not self._entered:
                with self.governor._lock:
                    target_mb = max(0, self.cache_limit_bytes >> 20)
                    self.governor._cache_ceiling_mb = (
                        target_mb
                        if self.governor._cache_ceiling_mb is None
                        else min(self.governor._cache_ceiling_mb, target_mb)
                    )
                return self.cache_limit_bytes
            mx = self._resolve_mx()
            if mx is None:
                return self.effective_cache_limit_bytes
            prior_eff_cache = self.effective_cache_limit_bytes
            new_cap = self.cache_limit_bytes
            with self.governor._lock:
                gov_preserved_external = self.governor._last_cache_preserved_external
                gov_throttled = (
                    self.governor._last_applied_tier != "none" and not gov_preserved_external
                )
                gov_last_mb = self.governor._last_applied_cache_mb
            self.effective_cache_limit_bytes = None
            applied_cache, prev_cache = self._set_limit_guarded(
                mx,
                "set_cache_limit",
                new_cap,
                allow_zero=True,
                never_raise_override=True,
            )
            if applied_cache is not None:
                if self.prev_cache_limit_bytes is None:
                    self.prev_cache_limit_bytes = (
                        self._preserved_cache_limit_bytes
                        if self._preserved_cache_limit_bytes is not None
                        else prev_cache
                    )
                self._record_governor_cache_mb(max(0, int(applied_cache) >> 20), set_ceiling=True)
                return applied_cache
            if self.effective_cache_limit_bytes is None:
                self.effective_cache_limit_bytes = prior_eff_cache
                return prior_eff_cache
            observed_old = int(self.effective_cache_limit_bytes)
            if (
                gov_throttled
                and gov_last_mb is not None
                and observed_old < new_cap
                and (observed_old >> 20) == int(gov_last_mb)
            ):
                # Do not permanently latch an active temporary governor throttle into the ceiling.
                clamped = new_cap if prior_eff_cache is None else min(int(prior_eff_cache), new_cap)
                self.effective_cache_limit_bytes = clamped
                clamped_mb = max(0, clamped >> 20)
                with self.governor._lock:
                    self.governor._cache_ceiling_mb = (
                        clamped_mb
                        if self.governor._cache_ceiling_mb is None
                        else min(self.governor._cache_ceiling_mb, clamped_mb)
                    )
                return clamped
            if self.prev_cache_limit_bytes is None and self._preserved_cache_limit_bytes is None:
                self._preserved_cache_limit_bytes = observed_old
            self._record_governor_cache_mb(max(0, observed_old >> 20), set_ceiling=True)
            return observed_old

    def record_static_baseline(
        self,
        baseline_bytes: int | None = None,
        *,
        snapshot: HostMemorySnapshot | None = None,
        host_bytes: int | None = None,
        target_bucket_gb: int | float | None = None,
        wired_limit_bytes: int | None = None,
        replace: bool = False,
    ) -> int | None:
        return self.governor.record_static_baseline(
            baseline_bytes,
            snapshot=snapshot,
            host_bytes=(self.host_memory_bytes if host_bytes is None and self.host_memory_bytes > 0 else host_bytes),
            target_bucket_gb=target_bucket_gb,
            wired_limit_bytes=wired_limit_bytes,
            replace=replace,
        )

    def reset_static_baseline(
        self,
        baseline_bytes: int | None = None,
        *,
        snapshot: HostMemorySnapshot | None = None,
        host_bytes: int | None = None,
        target_bucket_gb: int | float | None = None,
        wired_limit_bytes: int | None = None,
        recapture: bool = True,
    ) -> int | None:
        return self.governor.reset_static_baseline(
            baseline_bytes,
            snapshot=snapshot,
            host_bytes=(self.host_memory_bytes if host_bytes is None and self.host_memory_bytes > 0 else host_bytes),
            target_bucket_gb=target_bucket_gb,
            wired_limit_bytes=wired_limit_bytes,
            recapture=recapture,
        )

    def adapt(
        self,
        base_b_slots: int,
        base_cache_limit_mb: int | None = None,
        *,
        min_b_slots: int | None = None,
        static_baseline_bytes: int | None = None,
        wired_limit_bytes: int | None = None,
        swap_delta_mib: float | None = None,
        force_poll: bool = False,
        apply_mlx: bool = True,
        never_raise_existing: bool | None = None,
        snapshot: HostMemorySnapshot | None = None,
    ) -> MemoryAdaptation:
        eff_cache_mb = (
            int(base_cache_limit_mb)
            if base_cache_limit_mb is not None
            else (
                max(0, self.effective_cache_limit_bytes >> 20)
                if self.effective_cache_limit_bytes is not None
                else (
                    max(0, self.cache_limit_bytes >> 20)
                    if self.cache_limit_bytes is not None
                    else DEFAULT_MLX_CACHE_LIMIT_MB
                )
            )
        )
        return self.governor.adapt(
            base_b_slots=base_b_slots,
            base_cache_limit_mb=eff_cache_mb,
            min_b_slots=min_b_slots,
            static_baseline_bytes=static_baseline_bytes,
            wired_limit_bytes=wired_limit_bytes,
            swap_delta_mib=swap_delta_mib,
            force_poll=force_poll,
            apply_mlx=apply_mlx,
            never_raise_existing=never_raise_existing,
            snapshot=snapshot,
        )

    def reclaim_wave(self, **kwargs: Any) -> bool:
        if "mx_mod" not in kwargs and self._mx_mod is not None:
            kwargs["mx_mod"] = self._mx_mod
        return self.reclaimer.reclaim(**kwargs)

    def close(self, *, clear_cache: bool = False) -> None:
        """Unregister shed callbacks and restore all saved MLX limits cleanly (idempotent)."""
        with self._lock:
            for cb in list(self._owned_callbacks):
                self.governor.unregister_shed_callback(cb)
            self._owned_callbacks.clear()

            if self._closed and not self._entered:
                return
            self._closed = True
            self._entered = False

            prev_wl = self.prev_wired_limit_bytes
            prev_cl = self.prev_cache_limit_bytes
            preserved_cl = self._preserved_cache_limit_bytes
            prev_ml = self.prev_memory_limit_bytes
            self.prev_wired_limit_bytes = None
            self.prev_cache_limit_bytes = None
            self._preserved_cache_limit_bytes = None
            self.prev_memory_limit_bytes = None
            self.applied_wired_limit_bytes = None
            self.effective_wired_limit_bytes = None
            self.effective_cache_limit_bytes = None
            with self.governor._lock:
                last_gov_cache_mb = self.governor._last_applied_cache_mb
                last_gov_preserved_external = self.governor._last_cache_preserved_external
                if self._owns_governor:
                    self.governor._cache_ceiling_mb = None
                    self.governor._last_applied_cache_mb = None
                    self.governor._last_cache_preserved_external = False
                    self.governor._auto_static_baseline_bytes = None
                    self.governor._last_static_baseline_bytes = None
                    self.governor._applied_worker_wired_limit_bytes = None
                    self.governor._worker_wired_limit_checked = False
                    self.governor._last_wired_limit_bytes = None
                    self.governor._baseline_swap_used_mib = None
                    self.governor._prev_swap_used_mib = None
                    self.governor._last_swap_delta_mib = 0.0
                    self.governor._active_tier = "none"
                    self.governor._last_adaptation = None
                    self.governor._clean_streak = 0
                    self.governor._last_applied_tier = "none"
                    self.governor._last_shed_applied_tier = "none"
                    self.governor._last_snapshot = None
                    self.governor._last_poll_mono = -1e9
                    self.governor._last_applied_poll_epoch = -1
                    self.governor._last_shed_mono = -1e9
                    self.governor._last_clear_mono = -1e9
            restore_cl = prev_cl
            if (
                restore_cl is None
                and preserved_cl is not None
                and last_gov_cache_mb is not None
                and not last_gov_preserved_external
                and int(last_gov_cache_mb) < max(0, int(preserved_cl) >> 20)
            ):
                restore_cl = preserved_cl
            if self._has_prev_active_cache_limit:
                prev_active = self._prev_active_cache_limit_mb
                self._prev_active_cache_limit_mb = None
                self._has_prev_active_cache_limit = False
                set_active_mlx_cache_limit_mb(prev_active)

            mx = self._mx_mod
            if mx is None and (prev_wl is not None or restore_cl is not None or prev_ml is not None or clear_cache):
                mx = sys.modules.get("mlx.core")

            if mx is not None:
                if prev_wl is not None:
                    if self.never_raise_existing:
                        set_wl = getattr(mx, "set_wired_limit", None)
                        if callable(set_wl):
                            try:
                                set_wl(int(prev_wl))
                            except Exception:
                                pass
                    else:
                        try:
                            from .bench import restore_wired_limit

                            restore_wired_limit(prev_wl, mx_mod=mx)
                        except Exception:
                            pass
                if restore_cl is not None:
                    set_cl = getattr(mx, "set_cache_limit", None)
                    if callable(set_cl):
                        try:
                            set_cl(int(restore_cl))
                        except Exception:
                            pass
                if prev_ml is not None:
                    set_ml = getattr(mx, "set_memory_limit", None)
                    if callable(set_ml):
                        try:
                            set_ml(int(prev_ml))
                        except Exception:
                            pass
                if clear_cache:
                    clr = getattr(mx, "clear_cache", None)
                    if callable(clr):
                        try:
                            clr()
                        except Exception:
                            pass

    def stats(self) -> dict[str, Any]:
        return {
            "entered": self._entered,
            "closed": self._closed,
            "host_memory_bytes": self.host_memory_bytes,
            "max_rec_ws_bytes": self.max_rec_ws_bytes,
            "cache_limit_bytes": self.cache_limit_bytes,
            "memory_limit_bytes": self.memory_limit_bytes,
            "applied_wired_limit_bytes": self.applied_wired_limit_bytes,
            "governor": self.governor.stats(),
            "reclaimer": self.reclaimer.stats(),
        }

    def __enter__(self) -> EngineMemoryLifecycle:
        return self.enter()

    def __exit__(self, *_exc: object) -> None:
        self.close()


def set_fd_nocache(fd: int, enabled: bool = True, *, disable_readahead: bool = True) -> bool:
    """Toggle Darwin `F_NOCACHE` (and optionally `F_RDAHEAD=0`) on an open file descriptor."""
    if sys.platform != "darwin" or int(fd) < 0:
        return False
    try:
        fcntl.fcntl(int(fd), MACOS_F_NOCACHE, 1 if enabled else 0)
        if enabled and disable_readahead:
            try:
                fcntl.fcntl(int(fd), MACOS_F_RDAHEAD, 0)
            except (OSError, ValueError):
                pass
        return True
    except (OSError, ValueError):
        return False


@contextmanager
def nocache_open(
    path: str | Path,
    mode: str = "rb",
    *,
    buffering: int | None = None,
    disable_readahead: bool = True,
    encoding: str | None = None,
    errors: str | None = None,
    newline: str | None = None,
) -> Iterator[Any]:
    """Open a file with Darwin `F_NOCACHE` enabled so large reads/writes spare unified memory."""
    eff_buf = 0 if (buffering is None and "b" in mode) else (-1 if buffering is None else int(buffering))
    kw: dict[str, Any] = {"buffering": eff_buf}
    if "b" not in mode:
        if encoding is not None:
            kw["encoding"] = encoding
        if errors is not None:
            kw["errors"] = errors
        if newline is not None:
            kw["newline"] = newline
    handle = open(path, mode, **kw)
    try:
        set_fd_nocache(handle.fileno(), True, disable_readahead=disable_readahead)
        yield handle
    finally:
        handle.close()


def read_file_nocache(
    path: str | Path,
    *,
    chunk_size: int = 4 * 1024 * 1024,
) -> bytes:
    """Read an entire file in uncached `4 MiB` staged chunks via Darwin `F_NOCACHE`."""
    c_sz = max(4096, int(chunk_size))
    p = Path(path)
    with nocache_open(p, "rb", buffering=0) as fh:
        fd = fh.fileno()
        try:
            fsize = os.fstat(fd).st_size
        except OSError:
            fsize = 0
        if fsize <= 0:
            chunks: list[bytes] = []
            while True:
                blk = os.read(fd, c_sz)
                if not blk:
                    break
                chunks.append(blk)
            return b"".join(chunks)
        out = bytearray(fsize)
        mv = memoryview(out)
        pos = 0
        while pos < fsize:
            blk = os.read(fd, min(c_sz, fsize - pos))
            if not blk:
                return bytes(out[:pos])
            mv[pos : pos + len(blk)] = blk
            pos += len(blk)
        return bytes(out)


def advise_nocache_paths(paths: Iterable[str | Path], *, enabled: bool = True) -> int:
    """Best-effort apply `F_NOCACHE` on open descriptors for existing files; returns count advised."""
    advised = 0
    for item in paths:
        p = Path(item)
        if not p.is_file():
            continue
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            if set_fd_nocache(fd, enabled, disable_readahead=enabled):
                advised += 1
        finally:
            os.close(fd)
    return advised


def resolve_prefill_chunk_size(
    *,
    total_tokens: int = 0,
    is_apple10: bool = False,
    is_low_ram: bool = False,
    is_moe: bool = False,
    hidden_size: int = 2560,
    uma_headroom_bytes: int | None = None,
    env_var: str | None = None,
    low_ram_chunk: int = 1024,
    high_ram_chunk: int = 2048,
    tight_uma_bytes: int = 6 << 30,
    host_ram_gb: float | None = None,
    host_memory_bytes: int | None = None,
    has_nax: bool | None = None,
    low_bucket_chunk: int = 256,
) -> int:
    """Select adaptive prefill chunk width across Apple Silicon RAM/chipset tiers.

    Tier policy:
      - ``env_var`` (when set to a positive integer) always overrides.
      - ``<= 16 GB`` decimal host bucket (when ``host_ram_gb`` or ``host_memory_bytes`` is
        provided): ``min(low_ram_chunk, low_bucket_chunk)`` (default ``256``, per ``fs-tvon`` /
        Row 295 residency; pass ``low_bucket_chunk=512`` when opting out for ``q4_quarot``
        per Row 215).
      - ``Apple10+`` with NAX (``has_nax`` not ``False``), dense (``is_moe=False``),
        ``hidden_size < 4096``, ``>= 48 GB`` when host RAM is provided (or ``is_low_ram=False``
        for legacy callers), and sufficient UMA headroom: ``high_ram_chunk`` (default ``2048``).
      - Otherwise (Apple9, ``24/36 GB``, ``is_low_ram=True``, ``is_moe=True``,
        ``hidden_size >= 4096``, ``has_nax=False``, or tight UMA): ``low_ram_chunk`` (default ``1024``).
    """
    if env_var is not None and str(env_var).strip():
        env_raw = os.environ.get(str(env_var).strip(), "").strip()
        if env_raw:
            try:
                env_val = int(env_raw)
                if env_val > 0:
                    return env_val
            except ValueError:
                pass
    _ = total_tokens
    if (
        isinstance(low_bucket_chunk, (bool, np.bool_))
        or not isinstance(low_bucket_chunk, (int, np.integer))
        or int(low_bucket_chunk) < 1
    ):
        raise ValueError(f"low_bucket_chunk must be a positive integer, got {low_bucket_chunk!r}")
    low_c = max(1, int(low_ram_chunk))
    high_c = max(1, int(high_ram_chunk))
    low_bucket_c = int(low_bucket_chunk)

    eff_host_gb: float | None = None
    if host_ram_gb is not None:
        if isinstance(host_ram_gb, (bool, np.bool_)) or not isinstance(
            host_ram_gb, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"host_ram_gb must be a finite positive number or None, got {host_ram_gb!r}")
        raw_gb = float(host_ram_gb)
        if not math.isfinite(raw_gb) or raw_gb <= 0.0:
            raise ValueError(f"host_ram_gb must be a finite positive number or None, got {host_ram_gb!r}")
        eff_host_gb = raw_gb
    if eff_host_gb is None and host_memory_bytes is not None:
        if (
            isinstance(host_memory_bytes, (bool, np.bool_))
            or not isinstance(host_memory_bytes, (int, np.integer))
            or int(host_memory_bytes) <= 0
        ):
            raise ValueError(
                f"host_memory_bytes must be a positive integer or None, got {host_memory_bytes!r}"
            )
        eff_host_gb = _decimal_bucket_bytes(int(host_memory_bytes)) / float(_DECIMAL_GB)

    if eff_host_gb is not None and eff_host_gb <= 16.0:
        return min(low_c, low_bucket_c)

    eff_has_nax = True if has_nax is None else bool(has_nax)
    if (
        (not bool(is_apple10))
        or (not eff_has_nax)
        or bool(is_low_ram)
        or bool(is_moe)
        or int(hidden_size) >= 4096
        or (eff_host_gb is not None and eff_host_gb < 48.0)
    ):
        return low_c
    if uma_headroom_bytes is not None and int(uma_headroom_bytes) < int(tight_uma_bytes):
        return low_c
    return high_c


def create_two_class_uma_governor(
    *,
    os_headroom_gb: float | None = None,
    min_step_floor_gb: float = 2.5,
) -> Any:
    """Create a live `TwoClassUmaGovernor` for tiered SSD/UMA offload (bucket-scaled headroom)."""
    from .uma_arena_governor import TwoClassUmaGovernor, read_darwin_uma_profile

    return TwoClassUmaGovernor(
        read_darwin_uma_profile(),
        os_headroom_gb=os_headroom_gb,
        min_step_floor_gb=min_step_floor_gb,
    )


__all__ = [
    "APPLE10_FUSED_SWA_SDPA_SEQ_LENS",
    "DEFAULT_MLX_CACHE_LIMIT_MB",
    "DISPATCH_MEMORYPRESSURE_CRITICAL",
    "DISPATCH_MEMORYPRESSURE_NORMAL",
    "DISPATCH_MEMORYPRESSURE_WARN",
    "DisaggregatedCriticBudget",
    "DynamicExecutionPlan",
    "DynamicSiliconPolicy",
    "EngineMemoryLifecycle",
    "Hetero2WorkStealingQueue",
    "HeteroWorkItem",
    "HostMemorySnapshot",
    "HostSiliconProfile",
    "LiveMemoryGovernor",
    "MACOS_F_NOCACHE",
    "MACOS_F_RDAHEAD",
    "MASK_NEG_VAL_FP16",
    "MIN_SHARED_PREFIX_TOKENS",
    "MemoryAdaptation",
    "MemoryPressureLevel",
    "PackedEncoderBatch",
    "PackedSegmentSpan",
    "PackedSequenceBin",
    "PackedSequenceResult",
    "ProfileMode",
    "SiliconBudget",
    "SpeculativePolicy",
    "ThermalLevel",
    "ThermalStateSnapshot",
    "ThrottleTier",
    "VALID_MTP_MODES",
    "VALID_PROFILES",
    "VALID_WORKLOADS",
    "WIRED_MEMORY_CEILING_FRACTION",
    "WaveMemoryReclaimer",
    "advise_nocache_paths",
    "build_block_diagonal_mask",
    "compute_memory_adaptation",
    "estimate_host_memory_bytes",
    "find_common_prefix_len",
    "nocache_open",
    "pack_encoder_batches",
    "pack_sequences_ffd",
    "poll_macos_thermal_state",
    "read_file_nocache",
    "recommend_silicon_budget",
    "resolve_dynamic_execution_plan",
    "resolve_prefill_chunk_size",
    "resolve_safe_wired_limit_bytes",
    "resolve_two_cap_ceiling_bytes",
    "create_two_class_uma_governor",
    "sample_host_memory",
    "select_speculative_policy",
    "set_fd_nocache",
    "validate_grpo_ane_offload",
]
