"""Qwen Sparse Attention with pooled index keys and fixed-capacity KV slots."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache, partial
import math
import threading
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared._codec_trace import trace_selection
from fast_shared._kv_decode_metal import merge_attention_lse_log2
from fast_shared.hw_check import detect_apple10_d256_force_fused, should_force_fused_d256_sdpa
from fast_shared.kv_quant import (
    _bf16_sdpa_with_lse,
    _scores_softmax_and_lse,
    fused_quantized_sdpa,
    get_hadamard_bank,
)
from fast_shared.kv_sketch import (
    can_use_qsa_zero_copy_block_gather,
    can_use_qsa_zero_copy_block_gather_batched,
    sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal,
    sparse_gather_sdpa_4d_th_qsa_blocks_metal,
)
from fast_shared.qsa_indexer_32b import (
    IndexerMode32B,
    QSAIndexer32BCache,
    QSAIndexer32BSnapshot,
)
from fast_shared.rope_q064 import (
    ROPE_Q064_MSL_HEADER,
    build_standard_rope_q064_table,
    rope_q064_cos_sin,
)
from fast_shared.sparse_kv import (
    DEFAULT_UMA_POLICY_FRACTION,
    SPARSE_KV_DTYPE_BYTES,
    SPARSE_PAGE_SIZE_BYTES,
    SparseKvLayerGroup,
    SparseKvPagePool,
    SparseKvSlotBuffer,
    SparsePrefixPagesChunk,
    _resolve_sparse_kv_budget_bytes,
    collapse_uniform_positive_span as _collapse_uniform_positive_span,
    compute_sparse_kv_geometry,
    defer_pending_zero_flushes as _defer_pending_zero_flushes,
    groups_all_hit_hoisted_window as _groups_all_hit_hoisted_window,
    planes_all_hit_writable_window as _planes_all_hit_writable_window,
    prune_pending_zero_targets as _prune_pending_zero_targets,
    release_sparse_shared_pins as _release_sparse_shared_pins,
    require_strict_int as _require_int_scalar,
    restore_sparse_slot_ranges_locked as _restore_plane_ranges_locked,
    rollback_sparse_targets as _rollback_sparse_targets,
    snapshot_sparse_targets as _snapshot_sparse_targets,
    unmap_sparse_trailing_pages as _unmap_sparse_trailing_pages,
    validate_and_normalize_sparse_args as _validate_and_normalize_sparse_args,
)
from fast_shared.topk_metal import (
    hist11_fp16bin_topk_f32_metal,
    should_use_hist11_topk_metal,
)

from . import _decode_kernels as b1
from ._qsa_indexer_metal import (
    QSA_INDEXER_MAX_SCRATCH_BYTES,
    QSA_INDEXER_MAX_T_CHUNK,
    fused_qsa_indexer_score_and_mask_metal as fused_qsa_indexer_score_and_mask_metal,
    fused_qsa_indexer_select_topk_metal,
    should_use_qsa_indexer_score_metal as should_use_qsa_indexer_score_metal,
)
from . import _qsa_prefill as _qsa_prefill_mod
from ._qsa_prefill import indexed_prefill
from .hc import Qwen4RMSNorm, _exact_linear, _pack_into, _project
from .ple import _slot_ids

_THETA = 10_000_000
_SECTION = (11, 11, 10)
# Up to 8K keys, Steel masked SDPA is the fallback for non-MMA-eligible shapes
# (T=1 without zero-copy gather, padded/ragged, exact, non-GQA-8, or L < 3072).
_MASKED_SDPA_MAX_KEYS = 8192
_MASKED_SDPA_MAX_MASK_ELEMS = 512 * 8192
# `fs-h7eq` / `fs-lwg0`: for narrow B=1 bf16 multi-token appends (`2 <= T <= 16`)
# on `2K < L <= 8K` (`exact=False`, unpadded, GQA-8 D=256 R=4), `fs-appn` Split-K
# / `fs-nje0` MMA `indexed_prefill` beats `_masked_dense` 1.26x-9.28x isolated.
_BF16_SMALL_T_SPARSE_MAX_T: int = 16
# `fs-gty4` (post-`fs-nje0`): for bf16 MMA-eligible sparse prefill/append
# (`sub_b * t >= _GQA8_MMA_MIN_BT`, `exact=False`, causal/unpadded, non-ragged,
# GQA-8 D=256 R=4), routing `L >= 3072` directly to `indexed_prefill` MMA beats
# `_masked_dense` 1.29x-3.22x isolated and cuts up to 1.37 GB peak dense mask RAM
# while preserving `_masked_dense` for `L < 3072`.
_BF16_MMA_SPARSE_MIN_KEYS: int = 3072
_QSA_INDEXER_BASE_SEED: int = 20261206
_QSA_INDEXER_LAYER_SEED_STRIDE: int = 1009
_LAST_B1_POS: tuple[int, mx.array] | None = None
_ZERO_I32: mx.array | None = None
_ZERO_U32: mx.array | None = None


def _has_32b_metal_backend() -> bool:
    return bool(mx.default_device() == mx.gpu and mx.metal.is_available())


def _should_use_bf16_sparse_indexed_prefill(
    *,
    indexed_ok: bool,
    is_quant_bank: bool,
    exact: bool,
    has_cache: bool,
    any_padded: bool,
    sub_ragged: bool,
    q_dtype: Any,
    n_heads: int,
    n_kv_heads: int,
    ratio: int,
    b: int,
    sub_b: int,
    t: int,
    sub_key_len: int,
) -> bool:
    """Return True when bf16 sparse prefill/append should bypass `_masked_dense` for `indexed_prefill`."""
    if not (
        indexed_ok
        and t > 1
        and not is_quant_bank
        and not exact
        and has_cache
        and not any_padded
        and not sub_ragged
        and q_dtype == mx.bfloat16
        and n_kv_heads > 0
        and n_heads % n_kv_heads == 0
        and (n_heads // n_kv_heads) == 8
        and ratio == 4
    ):
        return False
    small_t_bf16_sparse = (
        b == 1
        and 2 <= t <= _BF16_SMALL_T_SPARSE_MAX_T
        and sub_key_len > 2048
    )
    mma_bf16_sparse = (
        sub_b * t >= _qsa_prefill_mod._GQA8_MMA_MIN_BT
        and sub_key_len >= _BF16_MMA_SPARSE_MIN_KEYS
    )
    return small_t_bf16_sparse or mma_bf16_sparse


def _b1_pos_arr(pos: int) -> mx.array:
    global _LAST_B1_POS
    cached = _LAST_B1_POS
    if cached is not None and cached[0] == pos:
        return cached[1]
    arr = mx.array([pos], dtype=mx.int32)
    _LAST_B1_POS = (pos, arr)
    return arr


def _zero_i32() -> mx.array:
    global _ZERO_I32
    if _ZERO_I32 is None:
        _ZERO_I32 = mx.zeros((1,), dtype=mx.int32)
    return _ZERO_I32


def _zero_u32() -> mx.array:
    global _ZERO_U32
    if _ZERO_U32 is None:
        _ZERO_U32 = mx.zeros((1,), dtype=mx.uint32)
    return _ZERO_U32


@lru_cache(maxsize=32)
def _cached_u32_1(val: int) -> mx.array:
    return mx.array([int(val)], dtype=mx.uint32)


_TWO_PI_OVER_2P64: float = b1._TWO_PI_OVER_2P64


def _rope_phase_inc_tables(dims: int, theta: float) -> tuple[mx.array, mx.array, mx.array]:
    """Compute FP32 `inv_freq` and exact Decimal Q0.64 phase increments (`uint64` + packed `uint32` lo/hi)."""
    if not dims:
        return (
            mx.zeros((0,), dtype=mx.float32),
            mx.zeros((0,), dtype=mx.uint64),
            mx.zeros((0,), dtype=mx.uint32),
        )
    inv_f64, _, w_u32 = build_standard_rope_q064_table(dims, float(theta), exact_decimal=True)
    w_u32_arr = mx.array(w_u32, dtype=mx.uint32)
    # Assemble uint64 from packed uint32 lo/hi so values >= 2^63 (e.g. 0 < theta < 1) avoid signed int64 cast.
    w_u64_arr = w_u32_arr[0::2].astype(mx.uint64) | (
        w_u32_arr[1::2].astype(mx.uint64) << mx.array(32, dtype=mx.uint64)
    )
    return mx.array(inv_f64, dtype=mx.float32), w_u64_arr, w_u32_arr


@partial(mx.compile, shapeless=True)
def _modular_phase_rad(positions, phase_inc_u64):
    # Exact two's-complement mod-2^64 phase accumulation (mirrors `qsa_indexer_32b` Q0.64 turns)
    # before scaling the signed fractional turn in [-0.5, 0.5) to FP32 radians in [-pi, pi].
    prod = positions.astype(mx.int64).astype(mx.uint64) * phase_inc_u64
    return prod.astype(mx.int64).astype(mx.float32) * _TWO_PI_OVER_2P64


@mx.compile
def _rotate(x, angles):
    half = angles.shape[-1]
    c, s = mx.cos(angles)[:, None], mx.sin(angles)[:, None]
    a = x[..., :half].astype(mx.float32)
    b = x[..., half : 2 * half].astype(mx.float32)
    y = mx.concatenate([a * c - b * s, b * c + a * s], axis=-1).astype(x.dtype)
    return mx.concatenate([y, x[..., 2 * half :]], axis=-1)


def _rotate_cos_sin(x, cos_a, sin_a):
    half = cos_a.shape[-1]
    c, s = cos_a[:, None], sin_a[:, None]
    a = x[..., :half].astype(mx.float32)  # guard: allow-fp32
    b = x[..., half : 2 * half].astype(mx.float32)  # guard: allow-fp32
    y = mx.concatenate([a * c - b * s, b * c + a * s], axis=-1).astype(x.dtype)
    return mx.concatenate([y, x[..., 2 * half :]], axis=-1)


@lru_cache(maxsize=1)
def _rotary_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_mrope",
        input_names=["x", "positions", "w_u32", "selector"],
        output_names=["y"],
        header=ROPE_Q064_MSL_HEADER,
        source="""
            uint i = thread_position_in_grid.x;
            uint width = x_shape[3];
            uint time = x_shape[2];
            uint heads = x_shape[1];
            uint batches = x_shape[0];
            uint lanes = width - HALF;
            if (i >= batches * heads * time * lanes) return;
            uint f = i % lanes;
            uint row = i / lanes;
            uint base = row * width;
            if (f >= HALF) {
                y[base + f + HALF] = x[base + f + HALF];
                return;
            }
            uint b = row / (heads * time);
            uint axis = MULTI ? uint(selector[f]) : 0;
            uint2 step_lh = rope_q064_load_step2(w_u32, f);
            int pos = int(positions[(axis * batches + b) * time + row % time]);
            float c, s;
            rope_q064_sincos_i32(pos, step_lh, c, s);
            float a = float(x[base + f]);
            float z = float(x[base + f + HALF]);
            y[base + f] = static_cast<ACT>(a * c - z * s);
            y[base + f + HALF] = static_cast<ACT>(z * c + a * s);
        """,
    )


def _position_ids(position_ids, batch, length):
    if position_ids.ndim == 1:
        position_ids = mx.broadcast_to(position_ids[None], (batch, length))
    if position_ids.shape not in ((batch, length), (3, batch, length)):
        raise ValueError("positions must have shape [T], [B,T] or [3,B,T]")
    return position_ids


class Qwen4RotaryEmbedding:
    """Interleave MRoPE axes across frequencies, pairing the two rotary halves."""

    def __init__(self, dims, *, theta=_THETA, section=_SECTION):
        if dims < 0 or dims % 2 or len(section) != 3:
            raise ValueError("rotary dims must be even and MRoPE needs three sections")
        self.dims = dims
        self.theta = float(theta)
        self.inv_freq, self._phase_inc_u64, self._phase_inc_u32 = _rope_phase_inc_tables(
            dims, self.theta
        )
        axes = [0] * (dims // 2)
        for axis in (1, 2):
            for i in range(axis, min(section[axis] * 3, len(axes)), 3):
                axes[i] = axis
        self.selector = mx.array(axes, dtype=mx.int32)

    def __call__(self, x, position_ids):
        if not self.dims:
            return x
        b, h, t, d = x.shape
        if self.dims > d:
            raise ValueError("rotary width exceeds head width")
        positions = _position_ids(position_ids, b, t)
        if b == 0 or h == 0 or t == 0:
            return x
        if mx.default_device() == mx.gpu and mx.metal.is_available():
            work = b * h * t * (d - self.dims // 2)
            return _rotary_kernel()(
                inputs=[x, positions, self._phase_inc_u32, self.selector],
                template=[
                    ("ACT", x.dtype),
                    ("HALF", self.dims // 2),
                    ("MULTI", positions.ndim == 3),
                ],
                grid=(work, 1, 1),
                threadgroup=(min(work, 256), 1, 1),
                output_shapes=[x.shape],
                output_dtypes=[x.dtype],
            )[0]
        if positions.ndim == 3:
            positions = mx.take(positions, self.selector, axis=0).transpose(1, 2, 0)
            c, s = rope_q064_cos_sin(
                positions,
                self._phase_inc_u32,
                out_dtype=mx.float32,  # guard: allow-fp32
                per_freq=True,
            )
        else:
            c, s = rope_q064_cos_sin(
                positions,
                self._phase_inc_u32,
                out_dtype=mx.float32,  # guard: allow-fp32
                per_freq=False,
            )
        return _rotate_cos_sin(x, c, s)


def _steps(length):
    return mx.arange(length, dtype=mx.int32)


def _detach_copy(arr: mx.array) -> mx.array:
    """Create a fresh contiguous allocation that does not pin a larger source bank."""
    if arr.size == 0:
        return mx.zeros(arr.shape, dtype=arr.dtype)
    return mx.contiguous(mx.take(arr, mx.arange(arr.shape[0], dtype=mx.int32), axis=0))


def _bank_nbytes(bank) -> int:
    if isinstance(bank, tuple):
        return sum(int(part.nbytes) for part in bank)
    return int(bank.nbytes)


def _valid_lengths(valid_lengths, batch: int, length: int, active_mask=None) -> list[int]:
    if valid_lengths is not None:
        if isinstance(valid_lengths, mx.array) or len(valid_lengths) != batch:
            raise ValueError("valid_lengths must contain one host integer per row")
        lens = []
        for raw in valid_lengths:
            if isinstance(raw, bool) or not isinstance(raw, int):
                if hasattr(raw, "item") and not isinstance(raw, mx.array):
                    raw = int(raw.item())
                else:
                    raise ValueError("valid_lengths entries must be host integers")
            if not 0 <= raw <= length:
                raise ValueError(f"valid_lengths entry {raw} out of range [0, {length}]")
            lens.append(int(raw))
    else:
        lens = [length] * batch
    if active_mask is not None:
        if isinstance(active_mask, mx.array) or len(active_mask) != batch:
            raise ValueError("active_mask must contain one host boolean per row")
        lens = [val if flag else 0 for val, flag in zip(lens, active_mask)]
    return lens


def _combine_lse_log2(lse1: mx.array, lse2: mx.array) -> mx.array:
    """Combine two FP32 base-2 log-sum-exp tensors safely (handling `-1e38` / `-inf` / `+inf` rows and propagating NaN)."""
    l1 = lse1.astype(mx.float32)  # guard: allow-fp32
    l2 = lse2.astype(mx.float32)  # guard: allow-fp32
    neg_thr = mx.array(-1e37, dtype=mx.float32)  # guard: allow-fp32
    neg_inf = mx.array(-1e38, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    nan_f = mx.array(math.nan, dtype=mx.float32)  # guard: allow-fp32
    any_nan = mx.isnan(l1) | mx.isnan(l2)
    v1 = l1 > neg_thr
    v2 = l2 > neg_thr
    l1_safe = mx.where(v1, l1, neg_inf)
    l2_safe = mx.where(v2, l2, neg_inf)
    m = mx.maximum(l1_safe, l2_safe)
    diff = mx.where(
        l1_safe == l2_safe,
        zero_f,
        mx.minimum(mx.abs(l1_safe - l2_safe), mx.array(80.0, dtype=mx.float32)),  # guard: allow-fp32
    )
    both = m + mx.log2(one_f + mx.exp(-diff * math.log(2.0)))
    combined = mx.where(v1 & v2, both, mx.where(v1, l1, mx.where(v2, l2, neg_inf)))
    return mx.where(any_nan, nan_f, combined)


def _concat_banks(a, b, *, axis: int = 1):
    if isinstance(a, tuple):
        return tuple(mx.concatenate([pa, pb], axis=axis) for pa, pb in zip(a, b))
    return mx.concatenate([a, b], axis=axis)


@dataclass(frozen=True)
class QSASnapshot:
    """Single-slot QSA state (`[1, n, ...]`). Tree entries always own detached data."""

    k: mx.array | tuple[mx.array, mx.array, mx.array]
    v: mx.array | tuple[mx.array, mx.array, mx.array]
    index_keys: mx.array
    positions: mx.array
    pooled_keys: mx.array
    kv_mode: str = "bf16"
    group_size: int = 64
    compress_ratio: int = 4
    indexer_32b: QSAIndexer32BSnapshot | None = None
    k_sink_bf16: mx.array | None = None
    v_sink_bf16: mx.array | None = None
    k_hot_bf16: mx.array | None = None
    v_hot_bf16: mx.array | None = None
    hot_start_rel: int = 0

    @property
    def nbytes(self) -> int:
        win_bytes = sum(
            int(arr.nbytes)
            for arr in (self.k_sink_bf16, self.v_sink_bf16, self.k_hot_bf16, self.v_hot_bf16)
            if arr is not None
        )
        return (
            _bank_nbytes(self.k)
            + _bank_nbytes(self.v)
            + int(self.index_keys.nbytes)
            + int(self.positions.nbytes)
            + int(self.pooled_keys.nbytes)
            + (self.indexer_32b.nbytes if self.indexer_32b is not None else 0)
            + win_bytes
        )

    def arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        out.extend(self.k if isinstance(self.k, tuple) else (self.k,))
        out.extend(self.v if isinstance(self.v, tuple) else (self.v,))
        out.extend((self.index_keys, self.positions, self.pooled_keys))
        if self.indexer_32b is not None:
            out.extend(self.indexer_32b.arrays())
        for arr in (self.k_sink_bf16, self.v_sink_bf16, self.k_hot_bf16, self.v_hot_bf16):
            if arr is not None:
                out.append(arr)
        return out


class SharedPositionsBuffer:
    """Shared `(b_slots, cap)` (1D text) or `(b_slots, cap, 3)` (3D M-RoPE) int32 positions bank (`fs-ww6l`).

    Holds the single strong reference to `data` so MLX's in-place scatter optimization
    remains eligible while multiple `BatchQSAKVCache` QSA layers share one allocation
    (saving `29/30` of `_positions` bytes across 10 text-only QSA layers).

    Lockstep contract: layers sharing one `SharedPositionsBuffer` belong to the same
    `Qwen4Cache` and advance, reset, trim, and restore each slot in lockstep with
    identical per-slot sequence positions. Write/restore deduplication skips redundant
    scatters for non-owner layers only after the owner has committed the matching
    slot span with no intervening `append`, `trim`, or `reset_slots`.
    """

    __slots__ = (
        "b_slots",
        "cap",
        "mrope",
        "data",
        "slot_valid_end",
        "slot_restore_gen",
        "slot_restore_span",
        "_member_count",
        "write_count",
    )

    def __init__(self, b_slots: int, cap: int, *, mrope: bool = False) -> None:
        if (
            isinstance(b_slots, (bool, np.bool_))
            or not isinstance(b_slots, (int, np.integer))
            or isinstance(cap, (bool, np.bool_))
            or not isinstance(cap, (int, np.integer))
            or int(b_slots) <= 0
            or int(cap) <= 0
        ):
            raise ValueError("cache dimensions must be positive")
        if not isinstance(mrope, (bool, np.bool_)):
            raise TypeError(f"mrope must be a bool; got {mrope!r}")
        self.b_slots: int = int(b_slots)
        self.cap: int = int(cap)
        self.mrope: bool = bool(mrope)
        shape = (self.b_slots, self.cap, 3) if self.mrope else (self.b_slots, self.cap)
        self.data: mx.array = mx.zeros(shape, dtype=mx.int32)
        self.slot_valid_end: list[int] = [0] * self.b_slots
        self.slot_restore_gen: list[int] = [0] * self.b_slots
        self.slot_restore_span: list[tuple[int, int] | None] = [None] * self.b_slots
        self._member_count: int = 0
        self.write_count: int = 0

    def register(self) -> int:
        member_id = self._member_count
        self._member_count += 1
        return member_id

    def promote_to_mrope(self) -> mx.array:
        """Promote a 1D `(b_slots, cap)` bank to 3D `(b_slots, cap, 3)` by replicating existing positions."""
        if not self.mrope:
            self.data = mx.contiguous(
                mx.broadcast_to(self.data[..., None], (self.b_slots, self.cap, 3))
            )
            self.mrope = True
        return self.data

    def invalidate_from(self, slot_id: int, col: int) -> None:
        """Lower `slot_valid_end[slot_id]` on `trim`/`reset_slots` so subsequent writes cannot be skipped."""
        if col < self.slot_valid_end[slot_id]:
            self.slot_valid_end[slot_id] = col
        self.slot_restore_span[slot_id] = None

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes)


_SPARSE_POOL_UNSET: Any = object()
_SCOPED_SPARSE_POOL = threading.local()


@contextmanager
def scoped_qsa_sparse_pool(pool: SparseKvPagePool | None) -> Iterator[None]:
    """Bind a thread-local `SparseKvPagePool` for newly created `BatchQSAKVCache` instances.

    Allows `model.make_rolling_cache(...)` to construct placement-sparse QSA KV caches directly
    with zero upfront dense KV allocation. Passing `sparse_pool=None` explicitly to
    `BatchQSAKVCache` always overrides this scope and keeps dense allocation.
    """
    if pool is not None and not isinstance(pool, SparseKvPagePool):
        raise TypeError(f"pool must be a SparseKvPagePool or None; got {type(pool).__name__}")
    prev = getattr(_SCOPED_SPARSE_POOL, "pool", None)
    _SCOPED_SPARSE_POOL.pool = pool
    try:
        yield
    finally:
        _SCOPED_SPARSE_POOL.pool = prev


def _qsa_sparse_plane_specs(
    *,
    head_dim: int,
    dtype: mx.Dtype,
    kv_mode: str,
    kv_bits: int,
    group_size: int,
) -> tuple[tuple[int, str], ...]:
    if dtype == mx.bfloat16:
        dtype_name = "bfloat16"
    elif dtype == mx.float16:
        dtype_name = "float16"
    else:
        raise ValueError(
            f"Placement-sparse BatchQSAKVCache requires bfloat16 or float16 dtype, got {dtype!r}"
        )
    if kv_mode == "bf16":
        return ((int(head_dim), dtype_name),)
    pack_d = (int(head_dim) * int(kv_bits)) // 32
    n_groups = int(head_dim) // int(group_size)
    return (
        (pack_d, "uint32"),
        (n_groups, dtype_name),
        (n_groups, dtype_name),
    )


class _SparseQSAKVStorage:
    """Placement-sparse `[B_slots, cap_aligned, H_kv, D_plane]` K/V backing for `BatchQSAKVCache`.

    Uses 1 `SparseKvSlotBuffer` plane for `bf16` and 3 planes `(w, s, b)` for `q8` / `q4_quarot`.
    All planes share the exact same `cap_aligned` (LCM of per-plane `toks_per_page`) so QSA
    read kernels compute matching slot strides across `w`, `s`, and `b` with zero kernel edits.
    """

    def __init__(
        self,
        pool: SparseKvPagePool,
        *,
        b_slots: int,
        cap: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: mx.Dtype,
        kv_mode: str,
        kv_bits: int,
        group_size: int,
    ) -> None:
        self.pool = pool
        self.b_slots = int(b_slots)
        self.cap_requested = int(cap)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.kv_mode = kv_mode
        self.kv_bits = int(kv_bits)
        self.group_size = int(group_size)
        self._slot_touched: list[bool] = [False] * self.b_slots

        specs = _qsa_sparse_plane_specs(
            head_dim=self.head_dim,
            dtype=dtype,
            kv_mode=kv_mode,
            kv_bits=self.kv_bits,
            group_size=self.group_size,
        )
        tpps: list[int] = []
        for width, dtype_name in specs:
            _, tpp, _, _ = compute_sparse_kv_geometry(
                self.cap_requested,
                self.n_kv_heads,
                width,
                dtype_bytes=SPARSE_KV_DTYPE_BYTES[dtype_name],
                page_size_bytes=pool.page_size_bytes,
            )
            tpps.append(tpp)
        self.plane_toks_per_page: tuple[int, ...] = tuple(tpps)
        self.lcm_toks_per_page: int = math.lcm(*tpps)
        self.cap_aligned: int = (
            (self.cap_requested + self.lcm_toks_per_page - 1) // self.lcm_toks_per_page
        ) * self.lcm_toks_per_page

        self.planes: list[SparseKvSlotBuffer] = []
        try:
            for width, dtype_name in specs:
                self.planes.append(
                    SparseKvSlotBuffer(
                        pool,
                        b_slots=self.b_slots,
                        cap=self.cap_aligned,
                        n_kv=self.n_kv_heads,
                        head_dim=width,
                        dtype_name=dtype_name,
                        layout="b_t_h_d",
                        single_buffer=False,
                    )
                )
        except BaseException:
            self.close()
            raise

    @property
    def closed(self) -> bool:
        return not self.planes or any(p._closed for p in self.planes)

    def slot_is_touched(self, slot_id: int) -> bool:
        return self._slot_touched[int(slot_id)]

    def mark_slots_touched(self, slot_ids: Sequence[int]) -> None:
        for s in slot_ids:
            self._slot_touched[int(s)] = True

    def mark_slots_untouched(self, slot_ids: Sequence[int]) -> None:
        for s in slot_ids:
            self._slot_touched[int(s)] = False

    def k_bank(self) -> Any:
        if not self.planes:
            return None
        if len(self.planes) == 1:
            return self.planes[0].k_buf
        return tuple(p.k_buf for p in self.planes)

    def v_bank(self) -> Any:
        if not self.planes:
            return None
        if len(self.planes) == 1:
            return self.planes[0].v_buf
        return tuple(p.v_buf for p in self.planes)

    @property
    def virtual_reserved_bytes(self) -> int:
        return sum(p.virtual_reserved_bytes for p in self.planes)

    def physical_mapped_bytes(self, *, deduplicate_aliases: bool = True) -> int:
        return sum(
            p.physical_mapped_bytes(deduplicate_aliases=deduplicate_aliases)
            for p in self.planes
        )

    def slot_mapped_pages(self, slot_id: int) -> tuple[int, int]:
        nk = 0
        nv = 0
        for p in self.planes:
            pk, pv = p.slot_mapped_pages(slot_id)
            nk += pk
            nv += pv
        return nk, nv

    def slot_active_pages(self, slot_id: int) -> tuple[int, int]:
        nk = 0
        nv = 0
        for p in self.planes:
            pk, pv = p.slot_active_pages(slot_id)
            nk += pk
            nv += pv
        return nk, nv

    def slot_deferred_pages(self, slot_id: int) -> tuple[int, int]:
        nk = 0
        nv = 0
        for p in self.planes:
            pk, pv = p.slot_deferred_pages(slot_id)
            nk += pk
            nv += pv
        return nk, nv

    def needs_unmap_on_reset(self, slot_ids: Sequence[int]) -> bool:
        return any(p.needs_unmap_on_reset(slot_ids) for p in self.planes)

    def apply_alias_fence_if_needed(self) -> bool:
        fenced = False
        for p in self.planes:
            if p.apply_alias_fence_if_needed():
                fenced = True
        return fenced

    def _unmap_slot_trailing_pages_locked(
        self,
        sid: int,
        n_tokens: int,
        *,
        deferred_fence: bool,
    ) -> int:
        """Unmap and release pages at `lp >= n_pages(n_tokens)` on `sid` across all planes (caller holds pool._lock)."""
        return _unmap_sparse_trailing_pages(
            self.planes,
            n_tokens,
            deferred_fence=deferred_fence,
            slot_ids=(sid,),
        )

    def unmap_trailing_pages(
        self,
        slot_id: int,
        n_tokens: int,
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Unmap and release any physical pages on `slot_id` at token offsets `>= n_tokens`."""
        if self.closed:
            raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
        n_tok = int(n_tokens)
        if n_tok < 0 or (n_tok % self.lcm_toks_per_page) != 0:
            raise ValueError(
                f"n_tokens={n_tok} must be a non-negative multiple of "
                f"sparse_page_token_granularity={self.lcm_toks_per_page}"
            )
        sid = int(slot_id)
        with self.pool._lock:
            if self.closed:
                raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
            self.pool._require_open()
            for plane in self.planes:
                plane._check_slot(sid)
            return self._unmap_slot_trailing_pages_locked(
                sid, n_tok, deferred_fence=deferred_fence
            )

    def ensure_mapped(
        self,
        slots: Sequence[int],
        starts: Sequence[int],
        spans: int | Sequence[int],
        *,
        deferred_fence: bool = False,
        rollback_untouched: Sequence[int] = (),
        _out_rollback: list[Any] | None = None,
    ) -> int:
        if self.closed:
            raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
        n_slots = len(slots)
        if n_slots == 0:
            _validate_and_normalize_sparse_args(slots, starts, spans)
            self.pool._require_open()
            return 0
        del rollback_untouched  # Superseded by page-precise rollback across all planes.
        eff_spans = _collapse_uniform_positive_span(spans, n_slots)
        if _planes_all_hit_writable_window(self.planes, slots, starts, eff_spans):
            touched = self._slot_touched
            if type(eff_spans) is int:
                for s in slots:
                    touched[s] = True
            else:
                for s, sl in zip(slots, eff_spans):
                    if sl > 0:
                        touched[s] = True
            return 0
        norm_slots, norm_starts, norm_spans = _validate_and_normalize_sparse_args(
            slots, starts, eff_spans
        )
        self.pool._require_open()
        pre_unmapped, pre_deferred, pre_shared = _snapshot_sparse_targets(
            self.planes, norm_slots, norm_starts, norm_spans, pin_shared=True
        )
        total_new = 0
        failed = False
        transferred = False
        try:
            with _defer_pending_zero_flushes((self.pool,)):
                for plane in self.planes:
                    total_new += plane.ensure_mapped_batch_for_write(
                        norm_slots, norm_starts, norm_spans, deferred_fence=True
                    )
        except BaseException:
            failed = True
            raise
        finally:
            try:
                if failed:
                    _prune_pending_zero_targets(pre_unmapped)
                if failed or not deferred_fence:
                    try:
                        with self.pool._lock:
                            if not self.pool.closed and (
                                total_new > 0 or self.pool.has_uncommitted_fence
                            ):
                                self.pool.commit_map_fence()
                    except Exception:
                        if not failed:
                            failed = True
                            raise
                    except BaseException:
                        failed = True
                        raise
            finally:
                try:
                    if failed and not self.pool.closed:
                        try:
                            _rollback_sparse_targets(
                                pre_unmapped, pre_deferred, pre_shared=pre_shared
                            )
                        except Exception:
                            pass
                    elif (
                        not failed
                        and _out_rollback is not None
                        and (pre_unmapped or pre_deferred or pre_shared)
                    ):
                        _out_rollback.append((pre_unmapped, pre_deferred, pre_shared))
                        transferred = True
                finally:
                    if not transferred:
                        _release_sparse_shared_pins(pre_shared)
        touched_slots = _touched_slots_for_spans(norm_slots, norm_spans)
        if touched_slots:
            self.mark_slots_touched(touched_slots)
        return total_new

    def write_pair_decode(
        self,
        slots: Sequence[int],
        starts: Sequence[int],
        k_parts: tuple[mx.array, ...],
        v_parts: tuple[mx.array, ...],
        *,
        slot_ids_arr: mx.array | None = None,
        pos_ids_arr: mx.array | None = None,
        already_mapped: bool = True,
    ) -> None:
        if self.closed:
            raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
        sids = mx.array(slots, dtype=mx.int32) if slot_ids_arr is None else slot_ids_arr
        pids = mx.array(starts, dtype=mx.int32) if pos_ids_arr is None else pos_ids_arr
        if not already_mapped:
            s_len = int(k_parts[0].shape[1])
            self.ensure_mapped(slots, starts, s_len)
        for plane, kp, vp in zip(self.planes, k_parts, v_parts, strict=True):
            plane.scatter_decode(
                slots,
                starts,
                kp,
                vp,
                slot_ids_arr=sids,
                pos_ids_arr=pids,
                already_mapped=True,
                src_is_bthd=True,
            )

    def write_pair_prefill(
        self,
        slots: Sequence[int],
        start_pos: int,
        k_parts: tuple[mx.array, ...],
        v_parts: tuple[mx.array, ...],
        *,
        slot_ids_arr: mx.array | None = None,
        valid_lens_host: Sequence[int] | None = None,
        valid_lens_arr: mx.array | None = None,
        already_mapped: bool = True,
    ) -> None:
        if self.closed:
            raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
        s_len = int(k_parts[0].shape[1])
        if s_len == 0 or not slots:
            return
        if valid_lens_host is not None:
            max_vl = max(valid_lens_host, default=0)
            if max_vl == 0:
                return
            if max_vl < s_len:
                k_parts = tuple(kp[:, :max_vl] for kp in k_parts)
                v_parts = tuple(vp[:, :max_vl] for vp in v_parts)
                s_len = max_vl
        sids = mx.array(slots, dtype=mx.int32) if slot_ids_arr is None else slot_ids_arr
        if valid_lens_host is not None and valid_lens_arr is None:
            valid_lens_arr = mx.array(valid_lens_host, dtype=mx.int32)
        if not already_mapped:
            spans: int | Sequence[int] = (
                valid_lens_host if valid_lens_host is not None else s_len
            )
            self.ensure_mapped(
                slots,
                [int(start_pos)] * len(slots),
                spans,
            )
        for plane, kp, vp in zip(self.planes, k_parts, v_parts, strict=True):
            plane.scatter_prefill(
                slots,
                kp,
                vp,
                start_pos=int(start_pos),
                slot_ids_arr=sids,
                valid_lens_host=valid_lens_host,
                valid_lens_arr=valid_lens_arr,
                already_mapped=True,
                src_is_bthd=True,
            )

    def write_pair_prefill_private_only(
        self,
        slot_id: int,
        start_pos: int,
        k_parts: tuple[mx.array, ...],
        v_parts: tuple[mx.array, ...],
    ) -> None:
        """Restore K/V into private (`refcount == 1`) sparse pages without triggering CoW on shared pages.

        Used during atomic rollback after `_rollback_sparse_targets(...)` has restored shared
        (`refcount > 1`) physical page mappings whose bytes were CoW-protected during the aborted
        write. Shared pages are skipped (zero CoW, zero allocation, zero shared-page mutation);
        exclusively private pages are overwritten in-place with zero new allocations.
        """
        if self.closed:
            raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
        s_len = int(k_parts[0].shape[1])
        if s_len == 0:
            return
        sid = int(slot_id)
        s0 = int(start_pos)
        s1 = s0 + s_len
        for plane, kp, vp in zip(self.planes, k_parts, v_parts, strict=True):
            if plane._closed:
                continue
            plane._check_slot(sid)
            tpp = plane.toks_per_page
            ppg = plane._pages_per_group
            g0 = s0 // tpp
            g1 = (s1 - 1) // tpp + 1
            runs: list[tuple[int, int, str]] = []
            with plane.pool._lock:
                if plane.pool.closed or plane._closed:
                    continue
                refcounts = plane.pool._refcounts
                k_row = plane._slot_k_pages[sid]
                v_row = plane._slot_v_pages[sid]
                dset = plane._slot_deferred_pages[sid]
                for g in range(g0, g1):
                    t_lo = max(s0, g * tpp)
                    t_hi = min(s1, (g + 1) * tpp)
                    lp_lo = g * ppg
                    lp_hi = (g + 1) * ppg
                    k_pages = k_row[lp_lo:lp_hi]
                    k_unmapped = any(p is None for p in k_pages)
                    k_shared = any(p is not None and refcounts[p] > 1 for p in k_pages)
                    k_priv = (not k_unmapped) and (not k_shared)
                    has_deferred = bool(dset) and any(lp in dset for lp in range(lp_lo, lp_hi))
                    if plane.single_buffer:
                        if k_unmapped or (k_priv and has_deferred):
                            mode = "unmapped"
                        else:
                            mode = "both" if k_priv else "skip"
                    else:
                        v_pages = v_row[lp_lo:lp_hi]
                        v_unmapped = any(p is None for p in v_pages)
                        v_shared = any(p is not None and refcounts[p] > 1 for p in v_pages)
                        v_priv = (not v_unmapped) and (not v_shared)
                        if k_unmapped or v_unmapped:
                            mode = "unmapped"
                        elif k_priv and v_priv:
                            mode = "unmapped" if has_deferred else "both"
                        elif k_priv:
                            mode = "k_only"
                        elif v_priv:
                            mode = "v_only"
                        else:
                            mode = "skip"
                    if mode == "skip":
                        continue
                    if runs and runs[-1][2] == mode and runs[-1][1] == t_lo:
                        runs[-1] = (runs[-1][0], t_hi, mode)
                    else:
                        runs.append((t_lo, t_hi, mode))
            plane.apply_alias_fence_if_needed()
            if not runs:
                continue
            sids = mx.array((sid,), dtype=mx.int32)
            for t_lo, t_hi, mode in runs:
                rel_lo = t_lo - s0
                rel_hi = t_hi - s0
                k_sub = kp[:, rel_lo:rel_hi]
                v_sub = vp[:, rel_lo:rel_hi]
                if mode == "unmapped":
                    plane.scatter_prefill(
                        (sid,),
                        k_sub,
                        v_sub,
                        start_pos=t_lo,
                        slot_ids_arr=sids,
                        already_mapped=False,
                        src_is_bthd=True,
                    )
                elif mode == "both":
                    plane.scatter_prefill(
                        (sid,),
                        k_sub,
                        v_sub,
                        start_pos=t_lo,
                        slot_ids_arr=sids,
                        already_mapped=True,
                        src_is_bthd=True,
                    )
                elif mode == "k_only":
                    pids = mx.array((t_lo,), dtype=mx.int32)
                    out_k, _ = plane.pool.scatter_decode(
                        plane.k_buf,
                        None,
                        k_sub,
                        None,
                        sids,
                        pids,
                        src_is_bthd=True,
                        dst_is_bhtd=False,
                        single_buffer=True,
                    )
                    plane.k_buf = out_k
                elif mode == "v_only":
                    pids = mx.array((t_lo,), dtype=mx.int32)
                    out_v, _ = plane.pool.scatter_decode(
                        plane.v_buf,
                        None,
                        v_sub,
                        None,
                        sids,
                        pids,
                        src_is_bthd=True,
                        dst_is_bhtd=False,
                        single_buffer=True,
                    )
                    plane.v_buf = out_v
            plane.apply_alias_fence_if_needed()

    def write_single_side(
        self,
        *,
        is_value: bool,
        slots: Sequence[int],
        starts: Sequence[int],
        parts: tuple[mx.array, ...],
        already_mapped: bool = False,
    ) -> None:
        if self.closed:
            raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
        s_len = int(parts[0].shape[1])
        if s_len == 0 or not slots:
            return
        if not already_mapped:
            self.ensure_mapped(slots, starts, s_len)
        sids = mx.array(slots, dtype=mx.int32)
        pids = mx.array(starts, dtype=mx.int32)
        for plane, part in zip(self.planes, parts, strict=True):
            dst = plane.v_buf if is_value else plane.k_buf
            out_dst, _ = self.pool.scatter_decode(
                dst,
                None,
                part,
                None,
                sids,
                pids,
                src_is_bthd=True,
                dst_is_bhtd=False,
                single_buffer=True,
            )
            if is_value:
                plane.v_buf = out_dst
            else:
                plane.k_buf = out_dst

    def reset_slots(
        self,
        slot_ids: Sequence[int],
        *,
        deferred_fence: bool = False,
        force_unmap: bool = False,
    ) -> int:
        if not slot_ids or self.closed:
            return 0
        sids = list(dict.fromkeys(int(s) for s in slot_ids))
        freed = 0
        if not self.pool.closed:
            with self.pool._lock:
                if force_unmap:
                    need_fence = any(
                        (not plane._closed)
                        and any(sum(plane.slot_mapped_pages(s)) > 0 for s in sids)
                        for plane in self.planes
                    )
                else:
                    need_fence = any(
                        plane.needs_unmap_on_reset(sids) for plane in self.planes
                    )
                had_fence = self.pool.has_uncommitted_fence
                if need_fence and not deferred_fence:
                    self.pool.begin_unmap_fence()
                reset_failed = False
                try:
                    for plane in self.planes:
                        freed += plane.reset_slots(
                            sids, deferred_fence=True, force_unmap=force_unmap
                        )
                except BaseException:
                    reset_failed = True
                    raise
                finally:
                    if (
                        not deferred_fence
                        and not self.pool.closed
                        and (need_fence or (not had_fence and self.pool.has_uncommitted_fence))
                    ):
                        try:
                            self.pool.commit_map_fence()
                        except Exception:
                            if not reset_failed:
                                raise
        else:
            for plane in self.planes:
                freed += plane.reset_slots(
                    sids, deferred_fence=deferred_fence, force_unmap=force_unmap
                )
        self.mark_slots_untouched(sids)
        return freed

    def alias_prefix_from_slot(
        self,
        src_slot: int,
        dst_slot: int,
        n_tokens: int,
        *,
        deferred_fence: bool = False,
    ) -> int:
        if self.closed:
            raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
        n_tok = int(n_tokens)
        if n_tok <= 0:
            return 0
        if (n_tok % self.lcm_toks_per_page) != 0:
            raise ValueError(
                f"n_tokens={n_tok} must be a multiple of sparse_page_token_granularity="
                f"{self.lcm_toks_per_page} for zero-copy aliasing"
            )
        if n_tok > self.cap_aligned:
            raise ValueError(f"n_tokens={n_tok} exceeds cap_aligned={self.cap_aligned}")
        s_src = int(src_slot)
        s_dst = int(dst_slot)
        with self.pool._lock:
            if self.closed:
                raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
            self.pool._require_open()
            # Validate all planes up front before mutating any page table.
            for plane in self.planes:
                plane._check_slot(s_src)
                plane._check_slot(s_dst)
                n_pages = (n_tok // plane.toks_per_page) * plane._pages_per_group
                k_src = plane._slot_k_pages[s_src][:n_pages]
                v_src = [] if plane.single_buffer else plane._slot_v_pages[s_src][:n_pages]
                dset = plane._slot_deferred_pages[s_src]
                if (
                    any(p is None for p in k_src)
                    or any(p is None for p in v_src)
                    or (dset and any(lp in dset for lp in range(n_pages)))
                ):
                    raise ValueError(
                        f"src_slot={s_src} does not have all {n_pages} prefix pages mapped"
                    )

            # Snapshot prior destination mappings across the full slot range [0, pages_per_slot)
            # and pin all old pages across all planes so rollback atomically restores both prefix
            # and trailing pages on any BaseException (0 cross-plane split-brain, 0 leaked pages).
            prior_state: list[
                tuple[SparseKvSlotBuffer, int, int, list[int | None], list[int | None], set[int]]
            ] = []
            old_hold: list[int] = []
            for plane in self.planes:
                p_end = plane.pages_per_slot
                old_k = list(plane._slot_k_pages[s_dst][:p_end])
                old_v = list(plane._slot_v_pages[s_dst][:p_end])
                old_def = set(plane._slot_deferred_pages[s_dst])
                for p in old_k:
                    if p is not None:
                        old_hold.append(p)
                for p in old_v:
                    if p is not None:
                        old_hold.append(p)
                prior_state.append((plane, 0, p_end, old_k, old_v, old_def))
            if old_hold:
                self.pool._retain_pages_locked(old_hold, bump_epoch=False)

            dst_has_old = bool(old_hold)
            has_unscheduled_zero = any(plane._needs_zero_unmap_fence() for plane in self.planes)
            mutated = False
            try:
                if dst_has_old and (not deferred_fence or has_unscheduled_zero):
                    self.pool.begin_unmap_fence()
                for plane in self.planes:
                    mutated = True
                    plane.alias_prefix_from_slot(
                        s_src, s_dst, n_tok, deferred_fence=True
                    )
                self._unmap_slot_trailing_pages_locked(
                    s_dst, n_tok, deferred_fence=True
                )
                if not deferred_fence and not self.pool.closed and self.pool.has_uncommitted_fence:
                    self.pool.commit_map_fence()
            except BaseException:
                try:
                    if not self.pool.closed and self.pool.has_uncommitted_fence:
                        try:
                            self.pool.commit_map_fence()
                        except Exception:
                            pass
                finally:
                    if mutated and not self.pool.closed:
                        try:
                            _restore_plane_ranges_locked(
                                self.pool, s_dst, prior_state
                            )
                        except Exception:
                            pass
                raise
            finally:
                if old_hold and not self.pool.closed:
                    self.pool._release_pages_locked(old_hold, flush_slabs=True)
            if not deferred_fence:
                self.apply_alias_fence_if_needed()
        self.mark_slots_touched((s_dst,))
        return n_tok

    def export_prefix_pages(
        self, slot_id: int, start_tok: int, end_tok: int
    ) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
        if self.closed:
            raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
        s0 = int(start_tok)
        s1 = int(end_tok)
        if (s0 % self.lcm_toks_per_page) != 0 or (s1 % self.lcm_toks_per_page) != 0:
            raise ValueError(
                f"Prefix export range [{s0}, {s1}) must align to "
                f"sparse_page_token_granularity={self.lcm_toks_per_page}"
            )
        exported: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        try:
            for plane in self.planes:
                exported.append(plane.export_prefix_pages(slot_id, s0, s1))
        except BaseException:
            for kp, vp in exported:
                self.pool.release_pages(list(kp) + list(vp))
            raise
        return tuple(exported)

    def map_aliased_pages(
        self,
        slot_id: int,
        start_tok: int,
        plane_pages: Sequence[tuple[Sequence[int], Sequence[int]]],
        *,
        deferred_fence: bool = False,
    ) -> int:
        if self.closed:
            raise RuntimeError("BatchQSAKVCache placement-sparse storage is closed")
        if len(plane_pages) != len(self.planes):
            raise ValueError(
                f"Expected {len(self.planes)} sparse plane page pairs, got {len(plane_pages)}"
            )
        s0 = int(start_tok)
        if s0 < 0 or (s0 % self.lcm_toks_per_page) != 0:
            raise ValueError(
                f"Aliased prefix start_tok={s0} must be a non-negative multiple of "
                f"sparse_page_token_granularity={self.lcm_toks_per_page}"
            )
        sid = int(slot_id)
        mapped_tokens = 0
        with self.pool._lock:
            self.pool._require_open()
            # Upfront atomic validation across ALL planes BEFORE mutating any page table.
            validated: list[tuple[SparseKvSlotBuffer, int, int, list[int], list[int]]] = []
            for idx_p, (plane, pair) in enumerate(zip(self.planes, plane_pages, strict=True)):
                if plane._closed:
                    raise RuntimeError("SparseKvSlotBuffer is closed")
                plane._check_slot(sid)
                if (s0 % plane.toks_per_page) != 0:
                    raise ValueError(
                        f"Aliased prefix start_tok={s0} must align to toks_per_page={plane.toks_per_page}"
                    )
                kp_raw, vp_raw = pair
                k_list = [int(p) for p in kp_raw]
                v_list = [int(p) for p in vp_raw]
                n_pages = len(k_list)
                if len(v_list) != (0 if plane.single_buffer else n_pages):
                    raise ValueError(
                        f"Aliased plane {idx_p} k_phys_pages ({n_pages}) and "
                        f"v_phys_pages ({len(v_list)}) length mismatch"
                    )
                if n_pages % plane._pages_per_group:
                    raise ValueError(
                        f"Aliased plane {idx_p} requires complete groups of head pages"
                    )
                p0 = (s0 // plane.toks_per_page) * plane._pages_per_group
                p1 = p0 + n_pages
                if p1 > plane.pages_per_slot:
                    raise ValueError(
                        f"Aliased plane {idx_p} page range [{p0}, {p1}) exceeds "
                        f"pages_per_slot={plane.pages_per_slot}"
                    )
                n_t = (n_pages // plane._pages_per_group) * plane.toks_per_page
                if idx_p == 0:
                    mapped_tokens = n_t
                elif n_t != mapped_tokens:
                    raise ValueError(
                        f"Aliased plane {idx_p} token span {n_t} != plane 0 span {mapped_tokens}"
                    )
                for p in k_list:
                    if p < 0 or p >= self.pool.max_phys_pages or self.pool._refcounts[p] <= 0:
                        raise ValueError(f"Cannot retain unallocated physical page {p}")
                for p in v_list:
                    if p < 0 or p >= self.pool.max_phys_pages or self.pool._refcounts[p] <= 0:
                        raise ValueError(f"Cannot retain unallocated physical page {p}")
                validated.append((plane, p0, p1, k_list, v_list))
            if mapped_tokens == 0:
                return 0

            # Snapshot prior mappings and pin old physical pages so rollback can restore atomically.
            prior_state: list[
                tuple[SparseKvSlotBuffer, int, int, list[int | None], list[int | None], set[int]]
            ] = []
            old_hold: list[int] = []
            for plane, p0, p1, _, _ in validated:
                old_k = list(plane._slot_k_pages[sid][p0:p1])
                old_v = list(plane._slot_v_pages[sid][p0:p1])
                old_def = {lp for lp in range(p0, p1) if lp in plane._slot_deferred_pages[sid]}
                for p in old_k:
                    if p is not None:
                        old_hold.append(p)
                for p in old_v:
                    if p is not None:
                        old_hold.append(p)
                prior_state.append((plane, p0, p1, old_k, old_v, old_def))
            if old_hold:
                self.pool._retain_pages_locked(old_hold, bump_epoch=False)

            dst_has_old = any(
                sum(plane.slot_mapped_pages(sid)) > 0 for plane in self.planes
            )
            has_unscheduled_zero = any(plane._needs_zero_unmap_fence() for plane in self.planes)
            mutated_count = 0
            try:
                if dst_has_old and (not deferred_fence or has_unscheduled_zero):
                    self.pool.begin_unmap_fence()
                for plane, _, _, k_list, v_list in validated:
                    mutated_count += 1
                    plane.map_aliased_pages(
                        sid, s0, k_list, v_list, deferred_fence=True
                    )
                if not deferred_fence and not self.pool.closed and self.pool.has_uncommitted_fence:
                    self.pool.commit_map_fence()
            except BaseException:
                try:
                    if not self.pool.closed and self.pool.has_uncommitted_fence:
                        try:
                            self.pool.commit_map_fence()
                        except Exception:
                            pass
                finally:
                    if mutated_count > 0 and not self.pool.closed:
                        try:
                            _restore_plane_ranges_locked(
                                self.pool, sid, prior_state[:mutated_count]
                            )
                        except Exception:
                            pass
                raise
            finally:
                if old_hold and not self.pool.closed:
                    self.pool._release_pages_locked(old_hold, flush_slabs=True)
            if not deferred_fence:
                self.apply_alias_fence_if_needed()
        if mapped_tokens > 0:
            self.mark_slots_touched((sid,))
        return mapped_tokens

    def close(self) -> None:
        first_err: BaseException | None = None
        planes = list(self.planes)
        try:
            for plane in planes:
                try:
                    plane.close()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
        finally:
            self.planes.clear()
            self._slot_touched = [False] * self.b_slots
        if first_err is not None:
            raise first_err


class BatchQSAKVCache:
    """Fixed-capacity [slot,time,head,dim] banks, appended via indexed scatter.

    Offsets and padding count physical columns (including supplied leading
    padding). The scheduler passes host slot IDs and active flags, so no
    device-to-host read is needed. Trim lowers the visible lengths of both
    banks. A re-completed block overwrites the invalid pooled entry.
    """

    def __init__(
        self,
        b_slots,
        cap,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        *,
        compress_ratio=4,
        left_padding=None,
        dtype=mx.bfloat16,
        kv_mode="bf16",
        group_size=64,
        indexer_mode: IndexerMode32B = "bf16",
        indexer_jensen_beta: float | None = None,
        index_tail_ring: int | None = 32,
        bf16_window: bool | None = None,
        n_sinks: int = 8,
        n_hot: int = 32,
        layer_idx: int = 0,
        indexer_seed: int | None = None,
        transient_bf16_prefill: bool = False,
        mrope: bool = False,
        shared_positions: SharedPositionsBuffer | None = None,
        sparse_pool: Any = _SPARSE_POOL_UNSET,
    ):
        if min(b_slots, cap, n_kv_heads, head_dim, index_head_dim, compress_ratio) <= 0:
            raise ValueError("cache dimensions must be positive")
        if kv_mode not in ("bf16", "q8", "q4_quarot") or (
            kv_mode == "q8"
            and (group_size not in (32, 64, 128) or head_dim % group_size)
        ) or (
            kv_mode == "q4_quarot"
            and (group_size != 64 or head_dim % 64 != 0)
        ):
            raise ValueError("invalid QSA KV quantization")
        if indexer_mode not in ("bf16", "rb2_112_32b", "composed_jensen_32b"):
            raise ValueError(f"invalid QSA indexer_mode {indexer_mode!r}")
        if indexer_mode != "bf16" and index_head_dim != 128:
            raise ValueError("32B QSA indexer requires index_head_dim=128")
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or layer_idx < 0:
            raise ValueError(f"layer_idx must be a non-negative integer; got {layer_idx!r}")
        if indexer_seed is not None and (
            isinstance(indexer_seed, bool)
            or not isinstance(indexer_seed, int)
            or indexer_seed < 0
        ):
            raise ValueError(
                f"indexer_seed must be None or a non-negative integer; got {indexer_seed!r}"
            )
        if index_tail_ring is not None:
            if (
                isinstance(index_tail_ring, bool)
                or not isinstance(index_tail_ring, int)
                or index_tail_ring < compress_ratio
                or index_tail_ring % compress_ratio != 0
            ):
                raise ValueError(
                    "index_tail_ring must be None or a positive multiple of compress_ratio"
                )
        if not isinstance(mrope, (bool, np.bool_)):
            raise TypeError(f"mrope must be a bool; got {mrope!r}")
        if shared_positions is not None:
            if not isinstance(shared_positions, SharedPositionsBuffer):
                raise TypeError(
                    f"shared_positions must be a SharedPositionsBuffer; got {type(shared_positions).__name__}"
                )
            if shared_positions.b_slots != b_slots or shared_positions.cap != cap:
                raise ValueError(
                    f"shared_positions shape {(shared_positions.b_slots, shared_positions.cap)} "
                    f"does not match cache {(b_slots, cap)}"
                )
        self.b_slots, self.cap = b_slots, cap
        self.n_kv_heads, self.head_dim, self.index_head_dim = (
            n_kv_heads,
            head_dim,
            index_head_dim,
        )
        self.compress_ratio, self.dtype, self.kv_mode, self.group_size = (
            compress_ratio,
            dtype,
            kv_mode,
            group_size,
        )
        self.kv_bits: int = 16 if kv_mode == "bf16" else (4 if kv_mode == "q4_quarot" else 8)
        self.use_quarot: bool = kv_mode == "q4_quarot"
        self.has_bf16_window: bool = (
            (kv_mode == "q4_quarot") if bf16_window is None else bool(bf16_window and kv_mode != "bf16")
        )
        self.n_sinks: int = int(n_sinks) if self.has_bf16_window else 0
        self.n_hot: int = int(n_hot) if self.has_bf16_window else 0
        if self.n_sinks < 0 or self.n_hot < 0:
            raise ValueError(f"Invalid QSA bf16_window config: n_sinks={self.n_sinks}, n_hot={self.n_hot}")
        # `fs-92i2` Part A + `fs-kcef`: decouple physical hot ring capacity (64) from logical Hot32
        # width (32) across all `b_slots >= 1` so upfront T-token verify appends, MTP trim(d<=32),
        # and packed-varlen rolling FF coalescing (`step_len <= 32`) never overwrite live
        # `[start-32, start)` BF16 hot entries (+64 KiB/layer/slot; +5 MiB at B=8, 10L; 0 B snapshot growth).
        self._hot_ring_cap: int = (
            64 if (self.has_bf16_window and self.n_hot == 32) else self.n_hot
        )
        self._shared_prefix: QSASnapshot | None = None
        self.indexer_mode: IndexerMode32B = indexer_mode
        self.indexer_jensen_beta: float | None = indexer_jensen_beta
        self.layer_idx: int = int(layer_idx)
        self.indexer_seed: int | None = None if indexer_seed is None else int(indexer_seed)
        self.index_tail_ring: int | None = index_tail_ring
        self._use_index_ring: bool = index_tail_ring is not None and cap > index_tail_ring
        self.offsets = [0] * b_slots
        self.rope_offset_delta: int = 0
        self.left_padding = (
            [0] * b_slots if left_padding is None else list(left_padding)
        )
        if len(self.left_padding) != b_slots or any(
            not isinstance(p, int) or not 0 <= p < cap for p in self.left_padding
        ):
            raise ValueError("invalid cache left padding")
        self._tail_floor: list[int] = list(self.left_padding)
        resolved_sparse_pool = (
            getattr(_SCOPED_SPARSE_POOL, "pool", None)
            if sparse_pool is _SPARSE_POOL_UNSET
            else sparse_pool
        )
        if resolved_sparse_pool is not None and not isinstance(
            resolved_sparse_pool, SparseKvPagePool
        ):
            raise TypeError(
                f"sparse_pool must be a SparseKvPagePool or None; got {type(resolved_sparse_pool).__name__}"
            )
        self._sparse_pool: SparseKvPagePool | None = resolved_sparse_pool
        self._sparse: _SparseQSAKVStorage | None = None
        self._closed: bool = False
        shape = (b_slots, cap, n_kv_heads)
        if resolved_sparse_pool is not None:
            self._sparse = _SparseQSAKVStorage(
                resolved_sparse_pool,
                b_slots=b_slots,
                cap=cap,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                dtype=dtype,
                kv_mode=kv_mode,
                kv_bits=self.kv_bits,
                group_size=group_size,
            )
            self.k_buf = self._sparse.k_bank()
            self.v_buf = self._sparse.v_bank()
        else:
            self.k_buf = self._kv_bank(shape)
            self.v_buf = self._kv_bank(shape)
        self.k_sink_bf16: mx.array | None = (
            mx.zeros((b_slots, self.n_sinks, n_kv_heads, head_dim), dtype=dtype)
            if (self.has_bf16_window and self.n_sinks > 0)
            else None
        )
        self.v_sink_bf16: mx.array | None = (
            mx.zeros((b_slots, self.n_sinks, n_kv_heads, head_dim), dtype=dtype)
            if (self.has_bf16_window and self.n_sinks > 0)
            else None
        )
        self.k_hot_bf16: mx.array | None = (
            mx.zeros((b_slots, self._hot_ring_cap, n_kv_heads, head_dim), dtype=dtype)
            if (self.has_bf16_window and self._hot_ring_cap > 0)
            else None
        )
        self.v_hot_bf16: mx.array | None = (
            mx.zeros((b_slots, self._hot_ring_cap, n_kv_heads, head_dim), dtype=dtype)
            if (self.has_bf16_window and self._hot_ring_cap > 0)
            else None
        )
        self._sink_valid_len: list[int] = [0] * b_slots
        self._hot_valid_start: list[int] = list(self.left_padding)
        self._hot_valid_end: list[int] = list(self.left_padding)
        self._hot_sealed_end: list[int] = list(self.left_padding)
        idx_cap = int(index_tail_ring) if self._use_index_ring and index_tail_ring is not None else cap
        self.index_keys = mx.zeros((b_slots, idx_cap, index_head_dim), dtype=dtype)
        _can_32b_drop = (
            indexer_mode == "rb2_112_32b"
            or (
                indexer_mode == "composed_jensen_32b"
                and all(p == 0 for p in self.left_padding)
            )
        )
        self._drop_pooled_bf16: bool = bool(
            indexer_mode != "bf16"
            and _can_32b_drop
            and _has_32b_metal_backend()
        )
        self._transient_bf16_prefill_init: bool = bool(
            transient_bf16_prefill and self._drop_pooled_bf16 and b_slots == 1
        )
        self._transient_bf16_prefill: bool = self._transient_bf16_prefill_init
        alloc_pooled_bf16 = (not self._drop_pooled_bf16) or self._transient_bf16_prefill
        self.pooled_keys = mx.zeros(
            (b_slots, (cap // compress_ratio) if alloc_pooled_bf16 else 0, index_head_dim),
            dtype=dtype,
        )
        if shared_positions is not None:
            if mrope and not shared_positions.mrope:
                shared_positions.promote_to_mrope()
            self._pos_buf: SharedPositionsBuffer = shared_positions
        else:
            self._pos_buf = SharedPositionsBuffer(b_slots, cap, mrope=bool(mrope))
        self._owns_positions: bool = self._pos_buf.register() == 0
        self._pos_restore_gen: list[int] = list(self._pos_buf.slot_restore_gen)
        self._indexer = None
        self._indexer_32b_slot_pos_ok: list[bool] = [
            True if indexer_mode == "rb2_112_32b" else (p == 0)
            for p in self.left_padding
        ]
        resolved_indexer_seed = (
            _QSA_INDEXER_BASE_SEED + self.layer_idx * _QSA_INDEXER_LAYER_SEED_STRIDE
            if self.indexer_seed is None
            else self.indexer_seed
        )
        self._indexer_32b: QSAIndexer32BCache | None = (
            QSAIndexer32BCache(
                mode=indexer_mode,
                compress_ratio=compress_ratio,
                jensen_beta=indexer_jensen_beta,
                jensen_mode="linear",
                seed=resolved_indexer_seed,
                b_slots=b_slots,
            )
            if indexer_mode != "bf16"
            else None
        )

    @property
    def mrope(self) -> bool:
        """True when `_positions` stores 3D `(t, h, w)` M-RoPE coordinates instead of 1D text positions."""
        return bool(self._pos_buf.mrope)

    @property
    def _positions(self) -> mx.array:
        return self._pos_buf.data

    @_positions.setter
    def _positions(self, value: mx.array) -> None:
        self._pos_buf.data = value
        self._pos_buf.mrope = int(value.ndim) == 3

    def allocated_positions_nbytes(self, *, owned_only: bool = True) -> int:
        """Allocated `_positions` bytes (`0` for non-owner layers sharing a buffer when `owned_only=True`)."""
        if owned_only and not self._owns_positions:
            return 0
        return self._pos_buf.nbytes

    def _read_rotary_positions(self, slot_idx, col_idx) -> mx.array:
        """Return `(N, 1)` (1D) or `(3, N, 1)` (3D M-RoPE) positions for `Qwen4RotaryEmbedding`."""
        raw = self._pos_buf.data[slot_idx, col_idx]
        if int(raw.ndim) == 2:
            return raw.transpose(1, 0)[..., None]
        return raw[..., None]

    def _write_restored_positions(
        self, s: int, start: int, end: int, snap_pos: mx.array
    ) -> bool:
        """Stage restored `(n,)` or `(n, 3)` positions into `buf.data`, returning True if written.

        Follows `SharedPositionsBuffer`'s lockstep restore contract: during a multi-layer
        `restore_slot` on the same slot, the owner layer writes `buf.data` once and
        non-owner layers with matching `(start, end)` skip redundant scatters (while
        standalone non-owner restores still write when `slot_restore_span[s]` does not
        match or after the non-owner has already observed the current `slot_restore_gen[s]`).
        Metadata (`slot_valid_end`, `slot_restore_gen`, `slot_restore_span`, `write_count`)
        is committed via `_commit_restored_positions` only after `restore_slot` succeeds.
        """
        buf = self._pos_buf
        snap_is_3d = int(snap_pos.ndim) == 2
        need_promote = snap_is_3d and not buf.mrope
        wrote = bool(
            self._owns_positions
            or need_promote
            or buf.slot_restore_span[s] != (start, end)
            or self._pos_restore_gen[s] == buf.slot_restore_gen[s]
        )
        if wrote:
            if need_promote:
                buf.promote_to_mrope()
            src = (
                mx.broadcast_to(snap_pos[:, None], (int(snap_pos.shape[0]), 3))
                if (buf.mrope and not snap_is_3d)
                else snap_pos
            )
            buf.data[s, slice(start, end)] = src
        return wrote

    def _commit_restored_positions(
        self, s: int, start: int, end: int, *, wrote: bool
    ) -> None:
        """Commit shared-buffer restore metadata after `restore_slot` completes without error."""
        buf = self._pos_buf
        if wrote:
            buf.slot_valid_end[s] = end
            buf.slot_restore_gen[s] += 1
            buf.slot_restore_span[s] = (start, end)
            buf.write_count += 1
        self._pos_restore_gen[s] = buf.slot_restore_gen[s]

    def _ensure_transient_pooled_bf16_allocated(self) -> None:
        """Lazily allocate transient BF16 `pooled_keys` on first block write/restore after reset."""
        if self._transient_bf16_prefill and self.pooled_keys.shape[1] == 0:
            want_blocks = self.cap // self.compress_ratio
            if want_blocks > 0:
                self.pooled_keys = mx.zeros(
                    (self.b_slots, want_blocks, self.index_head_dim), dtype=self.dtype
                )

    def _can_release_shared_prefix_pooled_bf16(self) -> bool:
        """Return True iff local BF16 `pooled_keys` can be dropped losslessly with `_shared_prefix` attached.

        `_run_sparse` (`pre_len > 0`) and `snapshot_slot` currently score/export
        local suffix blocks via BF16 `_ensure_pooled_bf16()` (mixed `sp.pooled_keys`
        + `32 B/block` local scoring is a follow-up outside `release_prefill_pooled_bf16`).
        Releasing local `pooled_keys` without mutating `_shared_prefix` or risking
        `mu_s` mean-vector fallback drift in `_ensure_pooled_bf16()` is therefore
        permitted iff:
          1. `pre_len == 0`, or `indexer_mode == "rb2_112_32b"` (`composed_jensen_32b`
             disables 32B indexing whenever `shared_prefix_len != 0`);
          2. `sp.pooled_keys` still holds all `pre_len // compress_ratio` prefix blocks;
          3. `_indexer_32b` covers every slot's completed local blocks and is populated
             (at least one local block recorded or `sp.indexer_32b` matches); and
          4. completed local blocks cannot be evicted past lossless reconstruction
             (`not _use_index_ring`, or all slots stay uncalibrated with staged blocks
             covering `comp_s` and `cap // compress_ratio < cal_blocks` so future
             appends cannot cross calibration and discard staging buffers).
        """
        sp = self._shared_prefix
        if sp is None:
            return True
        pre_len = int(sp.positions.shape[1])
        if pre_len == 0:
            return True
        if self.indexer_mode != "rb2_112_32b":
            return False
        idx32 = self._indexer_32b
        if idx32 is None:
            return False
        pre_comp = pre_len // self.compress_ratio
        if pre_comp > 0 and int(sp.pooled_keys.shape[1]) != pre_comp:
            return False
        comp_counts = self.complete_counts
        for s, comp_s in enumerate(comp_counts):
            if int(idx32.slot_n_blocks[s]) < comp_s:
                return False
        sp_idx32 = sp.indexer_32b
        sp_has_32b = (
            sp_idx32 is not None
            and sp_idx32.mode == self.indexer_mode
            and int(sp_idx32.compress_ratio) == self.compress_ratio
            and int(sp_idx32.n_blocks) == pre_comp
        )
        if not sp_has_32b and not any(int(n) > 0 for n in idx32.slot_n_blocks):
            return False
        if not self._use_index_ring:
            return all(
                int(self._tail_floor[s]) <= int(self.left_padding[s])
                for s in range(self.b_slots)
            )
        if (self.cap // self.compress_ratio) >= int(idx32.cal_blocks):
            return False
        if any(idx32.slot_calibrated):
            return False
        for s, comp_s in enumerate(comp_counts):
            if comp_s > 0 and int(idx32._slot_n_staged[s]) < comp_s:
                return False
        return True

    def release_prefill_pooled_bf16(self) -> int:
        """Free transient BF16 `pooled_keys` post-prefill so decode holds only `32 B/block` keys."""
        if (
            not self._drop_pooled_bf16
            or not all(self._indexer_32b_slot_pos_ok)
            or not self._can_release_shared_prefix_pooled_bf16()
        ):
            return 0
        self._transient_bf16_prefill = False
        if self.pooled_keys.shape[1] == 0:
            return 0
        freed = int(self.pooled_keys.nbytes)
        self.pooled_keys = mx.zeros(
            (self.b_slots, 0, self.index_head_dim), dtype=self.dtype
        )
        return freed

    @property
    def _indexer_32b_pos_ok(self) -> bool:
        return bool(self._indexer_32b_slot_pos_ok[0])

    @_indexer_32b_pos_ok.setter
    def _indexer_32b_pos_ok(self, value: bool) -> None:
        self._indexer_32b_slot_pos_ok[0] = bool(value)

    def active_indexer_nbytes(self) -> int:
        """Active memory footprint of pooled QSA indexer keys (`32 B/blk` when 32B active, else `256 B/blk`)."""
        if self._indexer_32b is not None and self.pooled_keys.shape[1] == 0:
            return self._indexer_32b.active_nbytes()
        comp = sum(self.complete_counts)
        return int(comp * self.index_head_dim * self.dtype.size) + (
            self._indexer_32b.active_nbytes() if self._indexer_32b is not None else 0
        )

    def live_index_tail(self, slot_id: int) -> mx.array:
        """Return chronological `[rem, index_head_dim]` incomplete mod-`compress_ratio` tail tokens."""
        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        off = self.offsets[s]
        p = self.left_padding[s]
        rem = max(off - p, 0) % self.compress_ratio
        if rem == 0:
            return mx.zeros((0, self.index_head_dim), dtype=self.dtype)
        start = off - rem
        if self._use_index_ring and self.index_tail_ring is not None:
            cols = mx.remainder(mx.arange(start, off, dtype=mx.int32), self.index_tail_ring)
            return self.index_keys[s, cols]
        return self.index_keys[s, start:off]

    def _ensure_pooled_bf16(self, indexer=None) -> mx.array:
        """Lazily reconstruct BF16 `pooled_keys` from `index_keys` on rare fallback paths."""
        want_blocks = self.cap // self.compress_ratio
        if self.pooled_keys.shape[1] >= want_blocks:
            return self.pooled_keys
        eff_indexer = self._indexer if indexer is None else indexer
        bank = mx.zeros((self.b_slots, want_blocks, self.index_head_dim), dtype=self.dtype)
        ratio = self.compress_ratio
        exact_blocks = []
        evicted_blocks = []
        for s in range(self.b_slots):
            p = self.left_padding[s]
            comp = max(self.offsets[s] - p, 0) // ratio
            floor_s = self._tail_floor[s] if self._use_index_ring else p
            for i in range(comp):
                first = p + ratio * i
                if first >= floor_s:
                    exact_blocks.append((s, i, first))
                else:
                    evicted_blocks.append((s, i, first))
        if evicted_blocks:
            if self._indexer_32b is None:
                raise ValueError(
                    "Cannot reconstruct evicted BF16 pooled_keys when index_tail_ring is active without 32B indexer"
                )
            ev_by_slot: dict[int, list[int]] = {}
            for s, i, _ in evicted_blocks:
                ev_by_slot.setdefault(s, []).append(i)
            for s, blk_ids in ev_by_slot.items():
                idx_mx = mx.array(blk_ids, dtype=mx.int32)
                if self._indexer_32b.slot_calibrated[s]:
                    mu_s = self._indexer_32b.slot_mu(s)
                    assert mu_s is not None
                    bank[s, idx_mx] = mu_s.astype(self.dtype)
                else:
                    staged = self._indexer_32b.slot_staged_blocks(s)
                    if staged is None or int(staged.shape[0]) <= max(blk_ids):
                        raise ValueError(
                            f"Cannot reconstruct evicted BF16 pooled_keys for slot {s} when index_tail_ring is active without calibrated/staged 32B indexer"
                        )
                    bank[s, idx_mx] = staged[idx_mx].astype(self.dtype)
        if exact_blocks:
            b, i, first = (mx.array(col, dtype=mx.int32) for col in zip(*exact_blocks))
            cols = first[:, None] + _steps(ratio)
            if self._use_index_ring and self.index_tail_ring is not None:
                cols = mx.remainder(cols, self.index_tail_ring)
            raw = self.index_keys[b[:, None], cols]
            mean = mx.mean(raw.astype(mx.float32), axis=1).astype(self.dtype)
            if eff_indexer is not None:
                pos = self._read_rotary_positions(b, first)
                mean = eff_indexer.rotate_pooled(mean[:, None], pos)[:, 0]
            bank[b, i] = mean
        self.pooled_keys = bank
        return self.pooled_keys

    def _kv_bank(self, shape):
        if self.kv_mode == "bf16":
            return mx.zeros((*shape, self.head_dim), dtype=self.dtype)
        groups = (*shape, self.head_dim // self.group_size)
        pack_d = (self.head_dim * self.kv_bits) // 32
        return (
            mx.zeros((*shape, pack_d), dtype=mx.uint32),
            mx.zeros(groups, dtype=self.dtype),
            mx.zeros(groups, dtype=self.dtype),
        )

    @property
    def offset(self):
        return tuple(self.offsets)

    @property
    def complete_counts(self):
        return tuple(
            max(o - p, 0) // self.compress_ratio
            for o, p in zip(self.offsets, self.left_padding)
        )

    def _effective_local_n_sinks(self) -> int:
        if not self.has_bf16_window or self.n_sinks <= 0:
            return 0
        return max(0, self.n_sinks - self.shared_prefix_len)

    def _slot_bf16_window_bounds(
        self,
        slots: Sequence[int],
        *,
        end: int | None = None,
    ) -> tuple[list[int], list[int], list[int], bool]:
        """Return per-row `(sink_lens, hot_starts, hot_ends, any_active)` for `slots` clamped at `end`."""
        sink_lens: list[int] = []
        hot_starts: list[int] = []
        hot_ends: list[int] = []
        any_active = False
        if not self.has_bf16_window:
            zeros = [0] * len(slots)
            return zeros, zeros, zeros, False
        has_sk = self.k_sink_bf16 is not None and self.v_sink_bf16 is not None and self.n_sinks > 0
        has_ht = self.k_hot_bf16 is not None and self.v_hot_bf16 is not None and self.n_hot > 0
        for s in slots:
            pad = self.left_padding[s]
            lim = self.offsets[s] if end is None else min(self.offsets[s], int(end))
            n_sk = min(self._sink_valid_len[s], max(lim - pad, 0)) if has_sk else 0
            if has_ht:
                h_lo = max(pad + n_sk, self._hot_valid_start[s], lim - self.n_hot)
                h_hi = min(lim, self._hot_valid_end[s])
                if h_hi <= h_lo:
                    h_lo = lim
                    h_hi = lim
            else:
                h_lo = lim
                h_hi = lim
            sink_lens.append(n_sk)
            hot_starts.append(h_lo)
            hot_ends.append(h_hi)
            if n_sk > 0 or h_hi > h_lo:
                any_active = True
        return sink_lens, hot_starts, hot_ends, any_active

    def hot_window_intact(self, slot_id: int = 0, *, end: int | None = None) -> bool:
        """Return True iff the full logical BF16 hot window at `end` (or `offsets[slot_id]`) is retained."""
        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        if (
            not self.has_bf16_window
            or self.n_hot <= 0
            or self.k_hot_bf16 is None
            or self.v_hot_bf16 is None
        ):
            return True
        pad = self.left_padding[s]
        lim = self.offsets[s] if end is None else min(self.offsets[s], int(end))
        eff_sk = (
            min(self._sink_valid_len[s], max(lim - pad, 0))
            if (self.k_sink_bf16 is not None and self.v_sink_bf16 is not None and self.n_sinks > 0)
            else 0
        )
        want_lo = max(pad + eff_sk, lim - self.n_hot)
        if lim <= want_lo:
            return True
        return self._hot_valid_start[s] <= want_lo and self._hot_valid_end[s] >= lim

    @property
    def is_placement_sparse(self) -> bool:
        return self._sparse is not None

    @property
    def sparse_pool(self) -> SparseKvPagePool | None:
        return self._sparse_pool

    @property
    def sparse_planes(self) -> tuple[SparseKvSlotBuffer, ...]:
        return () if self._sparse is None else tuple(self._sparse.planes)

    @property
    def sparse_page_token_granularity(self) -> int:
        """Minimum token-count multiple aligned to all sparse planes (`0` when dense)."""
        return 0 if self._sparse is None else self._sparse.lcm_toks_per_page

    @property
    def virtual_kv_nbytes(self) -> int:
        """Virtual K/V reservation bytes (equals dense bank bytes when dense)."""
        if self._sparse is not None:
            return self._sparse.virtual_reserved_bytes
        if self.k_buf is None or self.v_buf is None:
            return 0
        return _bank_nbytes(self.k_buf) + _bank_nbytes(self.v_buf)

    def _sync_sparse_banks(self) -> None:
        if self._sparse is not None:
            self.k_buf = self._sparse.k_bank()
            self.v_buf = self._sparse.v_bank()

    def _ensure_sparse_mapped_and_sync(
        self,
        slots: Sequence[int],
        starts: Sequence[int],
        spans: int | Sequence[int],
        *,
        deferred_fence: bool = False,
        _out_rollback: list[Any] | None = None,
    ) -> int:
        sp = self._sparse
        if sp is None:
            return 0
        pool = sp.pool
        cow_before = pool.cow_copies_total
        alias_before = pool.alias_fences_total
        failed = False
        added = 0
        try:
            if _out_rollback is None:
                added = sp.ensure_mapped(slots, starts, spans, deferred_fence=deferred_fence)
            else:
                added = sp.ensure_mapped(
                    slots,
                    starts,
                    spans,
                    deferred_fence=deferred_fence,
                    _out_rollback=_out_rollback,
                )
        except BaseException:
            failed = True
            raise
        finally:
            if (
                added > 0
                or pool.cow_copies_total != cow_before
                or pool.alias_fences_total != alias_before
                or failed
            ):
                self._sync_sparse_banks()
        return added

    def apply_alias_fence(self) -> bool:
        """Apply pending lazy `MTLSharedEvent` alias fence across all sparse planes."""
        if self._sparse is None or self._closed:
            return False
        fenced = self._sparse.apply_alias_fence_if_needed()
        if fenced:
            self._sync_sparse_banks()
        return fenced

    def needs_unmap_on_reset(self, slot_ids: Sequence[int]) -> bool:
        """Return True iff resetting `slot_ids` will unmap at least one physical sparse page."""
        if self._sparse is None or self._closed:
            return False
        return self._sparse.needs_unmap_on_reset(slot_ids)

    def _pack_kv_single(
        self, value: mx.array, *, already_rotated: bool = False
    ) -> tuple[mx.array, ...]:
        val = value if value.dtype == self.dtype else value.astype(self.dtype)
        if self.kv_mode == "bf16":
            return (val,)
        if self.use_quarot and not already_rotated:
            val = get_hadamard_bank(self.head_dim).transform(val, inverse=False)
        w, s, b = mx.quantize(val, group_size=self.group_size, bits=self.kv_bits)
        return (w, s, b)

    def _pack_kv_pair(
        self,
        keys: mx.array,
        values: mx.array,
        *,
        already_rotated: bool = False,
    ) -> tuple[tuple[mx.array, ...], tuple[mx.array, ...]]:
        if self.use_quarot and not already_rotated:
            k_val, v_val = self._rotate_kv_pair(keys, values)
        else:
            k_val = keys if keys.dtype == self.dtype else keys.astype(self.dtype)
            v_val = values if values.dtype == self.dtype else values.astype(self.dtype)
        if self.kv_mode == "bf16":
            return (k_val,), (v_val,)
        kw, ks, kb = mx.quantize(k_val, group_size=self.group_size, bits=self.kv_bits)
        vw, vs, vb = mx.quantize(v_val, group_size=self.group_size, bits=self.kv_bits)
        return (kw, ks, kb), (vw, vs, vb)

    def _write_kv(self, bank, idx, value, *, already_rotated: bool = False, already_mapped: bool = False):
        if self._sparse is not None:
            if self._closed:
                raise RuntimeError("BatchQSAKVCache is closed")
            if self.kv_mode == "bf16":
                is_k = bank is self.k_buf
                is_v = bank is self.v_buf
            else:
                is_k = bank is self.k_buf or (
                    isinstance(bank, tuple)
                    and isinstance(self.k_buf, tuple)
                    and len(bank) == len(self.k_buf)
                    and all(a is b for a, b in zip(bank, self.k_buf))
                )
                is_v = bank is self.v_buf or (
                    isinstance(bank, tuple)
                    and isinstance(self.v_buf, tuple)
                    and len(bank) == len(self.v_buf)
                    and all(a is b for a, b in zip(bank, self.v_buf))
                )
            if not is_k and not is_v:
                raise ValueError("bank must be this cache's k_buf or v_buf")
            row_sel, col_sel = idx
            if isinstance(row_sel, (int, np.integer)) and isinstance(col_sel, slice):
                slots = [int(row_sel)]
                starts = [0 if col_sel.start is None else int(col_sel.start)]
                val_4d = value[None] if value.ndim == 3 else value
            elif isinstance(row_sel, mx.array) and isinstance(col_sel, mx.array):
                slots = [int(x) for x in np.array(row_sel).reshape(-1).tolist()]
                if col_sel.ndim == 1:
                    starts = [int(x) for x in np.array(col_sel).reshape(-1).tolist()]
                    val_4d = value[:, None] if value.ndim == 3 else value
                else:
                    starts = [int(x) for x in np.array(col_sel[:, 0]).tolist()]
                    val_4d = value
            else:
                raise TypeError(f"Unsupported sparse _write_kv index: {idx!r}")
            parts = self._pack_kv_single(val_4d, already_rotated=already_rotated)
            self._sparse.write_single_side(
                is_value=is_v,
                slots=slots,
                starts=starts,
                parts=parts,
                already_mapped=already_mapped,
            )
            self._sync_sparse_banks()
            return
        value = value.astype(self.dtype)
        if self.kv_mode != "bf16":
            if self.use_quarot and not already_rotated:
                value = get_hadamard_bank(self.head_dim).transform(value, inverse=False)
            packed = mx.quantize(value, group_size=self.group_size, bits=self.kv_bits)
            for target, part in zip(bank, packed):
                target[idx] = part
        else:
            bank[idx] = value

    def _rotate_kv_pair(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """Single-launch fused FWHT-64 rotation of `(keys, values)` along head axis (`axis=-2`)."""
        k_bf = keys.astype(self.dtype)
        v_bf = values.astype(self.dtype)
        if not self.use_quarot:
            return k_bf, v_bf
        bank = get_hadamard_bank(self.head_dim)
        kv_rot = bank.transform(mx.concatenate([k_bf, v_bf], axis=-2), inverse=False)
        return mx.split(kv_rot, [self.n_kv_heads], axis=-2)

    def _write_bf16_window(
        self,
        slots: Sequence[int],
        starts: Sequence[int],
        eff_lengths: Sequence[int],
        keys: mx.array,
        values: mx.array,
        *,
        already_rotated: bool = False,
    ) -> None:
        """Keep exact BF16 attention sinks `[0..eff_sinks)` and rolling hot ring `[end-n_hot..end)` in the matching basis (`fs-8pru`)."""
        if not self.has_bf16_window:
            return
        if self.use_quarot and not already_rotated:
            k_bf, v_bf = self._rotate_kv_pair(keys, values)
        else:
            k_bf = keys if keys.dtype == self.dtype else keys.astype(self.dtype)
            v_bf = values if values.dtype == self.dtype else values.astype(self.dtype)
        eff_sinks = self._effective_local_n_sinks()
        for r, (s, start, val) in enumerate(zip(slots, starts, eff_lengths)):
            if val <= 0:
                continue
            pad = self.left_padding[s]
            pos_end = start + val
            if self.k_sink_bf16 is not None and self.v_sink_bf16 is not None and eff_sinks > 0:
                sink_hi = pad + eff_sinks
                if start < sink_hi:
                    end_sink = min(pos_end, sink_hi)
                    n_copy = end_sink - start
                    dst_a = max(0, start - pad)
                    src_a = max(0, pad - start)
                    if dst_a < eff_sinks and src_a < val:
                        take = min(n_copy, eff_sinks - dst_a, val - src_a)
                        if take > 0:
                            self.k_sink_bf16[s, dst_a : dst_a + take] = k_bf[r, src_a : src_a + take]
                            self.v_sink_bf16[s, dst_a : dst_a + take] = v_bf[r, src_a : src_a + take]
                            if dst_a <= self._sink_valid_len[s]:
                                self._sink_valid_len[s] = max(self._sink_valid_len[s], dst_a + take)
            if self.k_hot_bf16 is not None and self.v_hot_bf16 is not None and self._hot_ring_cap > 0:
                hot_cap = self._hot_ring_cap
                if val == 1:
                    h_col = start % hot_cap
                    self.k_hot_bf16[s, h_col : h_col + 1] = k_bf[r, 0:1]
                    self.v_hot_bf16[s, h_col : h_col + 1] = v_bf[r, 0:1]
                    keep = 1
                else:
                    keep = min(val, hot_cap)
                    src_a = val - keep
                    dst_cols = mx.remainder(mx.arange(pos_end - keep, pos_end, dtype=mx.int32), hot_cap)
                    self.k_hot_bf16[s, dst_cols] = k_bf[r, src_a:val]
                    self.v_hot_bf16[s, dst_cols] = v_bf[r, src_a:val]
                if self._hot_valid_end[s] == start and self._hot_valid_end[s] > self._hot_valid_start[s]:
                    self._hot_valid_start[s] = max(pad, self._hot_valid_start[s], pos_end - hot_cap)
                    self._hot_valid_end[s] = pos_end
                else:
                    self._hot_valid_start[s] = max(pad, pos_end - keep)
                    self._hot_valid_end[s] = pos_end

    def _flush_hot_to_quant(self, s: int, *, already_mapped: bool = False) -> None:
        """Seal deferred `append_b1` BF16 hot-ring tokens `[self._hot_sealed_end[s], self.offsets[s])` into `k_buf`/`v_buf`."""
        seal_hi = self.offsets[s]
        seal_lo = self._hot_sealed_end[s]
        hot_cap = self._hot_ring_cap
        if (
            seal_hi <= seal_lo
            or not self.has_bf16_window
            or self.kv_mode == "bf16"
            or self.k_hot_bf16 is None
            or self.v_hot_bf16 is None
            or hot_cap <= 0
        ):
            self._hot_sealed_end[s] = seal_hi
            return
        seal_lo = max(seal_lo, self._hot_valid_start[s])
        if seal_hi <= seal_lo:
            self._hot_sealed_end[s] = seal_hi
            return
        n_seal = seal_hi - seal_lo
        if self._sparse is not None and not already_mapped:
            self._ensure_sparse_mapped_and_sync((int(s),), (int(seal_lo),), int(n_seal))
        r_lo = seal_lo % hot_cap
        r_hi = seal_hi % hot_cap
        if n_seal == hot_cap and r_lo == 0:
            k_seg = self.k_hot_bf16[s]
            v_seg = self.v_hot_bf16[s]
        elif r_lo < r_hi and n_seal < hot_cap:
            k_seg = self.k_hot_bf16[s, r_lo:r_hi]
            v_seg = self.v_hot_bf16[s, r_lo:r_hi]
        elif r_hi == 0 and n_seal == hot_cap - r_lo:
            k_seg = self.k_hot_bf16[s, r_lo:hot_cap]
            v_seg = self.v_hot_bf16[s, r_lo:hot_cap]
        else:
            cols = mx.remainder(mx.arange(seal_lo, seal_hi, dtype=mx.int32), hot_cap)
            k_seg = self.k_hot_bf16[s, cols]
            v_seg = self.v_hot_bf16[s, cols]
        if self._sparse is not None:
            k_parts, v_parts = self._pack_kv_pair(
                k_seg[None], v_seg[None], already_rotated=True
            )
            self._sparse.write_pair_prefill(
                (s,), seal_lo, k_parts, v_parts, already_mapped=True
            )
            self._sync_sparse_banks()
        else:
            sl = slice(seal_lo, seal_hi)
            self._write_kv(self.k_buf, (s, sl), k_seg, already_rotated=True)
            self._write_kv(self.v_buf, (s, sl), v_seg, already_rotated=True)
        self._hot_sealed_end[s] = seal_hi

    def apply_bf16_window_override(
        self,
        kv_bf16: mx.array,
        slots: Sequence[int],
        *,
        is_value: bool = False,
        end: int | None = None,
        rotated: bool = False,
    ) -> mx.array:
        """Overlay BF16 sinks and hot tail onto `[B, T, H_kv, D]` KV tensors (basis-consistent with `use_quarot`)."""
        if not self.has_bf16_window:
            return kv_bf16
        sink_bank = self.v_sink_bf16 if is_value else self.k_sink_bf16
        hot_bank = self.v_hot_bf16 if is_value else self.k_hot_bf16
        out = kv_bf16
        t_len = int(out.shape[1]) if end is None else min(int(out.shape[1]), int(end))
        sink_lens, hot_starts, hot_ends, any_win = self._slot_bf16_window_bounds(slots, end=t_len)
        if not any_win:
            return out
        need_inv = bool(self.use_quarot and not rotated)
        h_bank = get_hadamard_bank(self.head_dim) if need_inv else None
        for r, (s, n_sk, h_lo, h_hi) in enumerate(zip(slots, sink_lens, hot_starts, hot_ends)):
            pad = self.left_padding[s]
            if sink_bank is not None and n_sk > 0:
                sk_val = sink_bank[s, :n_sk]
                if h_bank is not None:
                    sk_val = h_bank.transform(sk_val, inverse=True).astype(out.dtype)
                out[r, pad : pad + n_sk] = sk_val
            if hot_bank is not None and h_hi > h_lo:
                src_cols = mx.remainder(mx.arange(h_lo, h_hi, dtype=mx.int32), self._hot_ring_cap)
                ht_val = hot_bank[s, src_cols]
                if h_bank is not None:
                    ht_val = h_bank.transform(ht_val, inverse=True).astype(out.dtype)
                out[r, h_lo:h_hi] = ht_val
        return out

    @property
    def shared_prefix_len(self) -> int:
        """Token count of attached zero-copy `[1, L_sys, ...]` shared prefix (`0` if detached)."""
        sp = getattr(self, "_shared_prefix", None)
        return 0 if sp is None else int(sp.positions.shape[1])

    def attach_shared_prefix(self, snapshot: QSASnapshot) -> int:
        """Attach a read-only `[1, L_sys, ...]` QSASnapshot shared zero-copy across all `b_slots` (`fs-gadf`, `fs-8pru`)."""
        if not isinstance(snapshot, QSASnapshot):
            raise TypeError("snapshot must be a QSASnapshot")
        if (
            snapshot.kv_mode != self.kv_mode
            or snapshot.group_size != self.group_size
            or snapshot.compress_ratio != self.compress_ratio
        ):
            raise ValueError("Shared prefix snapshot format does not match target BatchQSAKVCache")
        if any(o > p for o, p in zip(self.offsets, self.left_padding)):
            raise ValueError("Cannot attach shared prefix after local suffix tokens were appended")
        if (
            self._drop_pooled_bf16
            and int(self.pooled_keys.shape[1]) == 0
            and not self._transient_bf16_prefill
        ):
            raise ValueError(
                "Cannot attach shared prefix onto a 32B QSA cache without materialized BF16 pooled_keys"
            )
        l_sys = int(snapshot.positions.shape[1])
        pre_comp = l_sys // self.compress_ratio
        if pre_comp > 0 and int(snapshot.pooled_keys.shape[1]) != pre_comp:
            raise ValueError(
                f"Shared prefix snapshot requires materialized BF16 pooled_keys of length {pre_comp}, "
                f"got {int(snapshot.pooled_keys.shape[1])}"
            )
        self._shared_prefix = snapshot
        return int(self.shared_prefix_len)

    def detach_shared_prefix(self) -> None:
        """Detach any attached zero-copy shared prefix."""
        self._shared_prefix = None

    def shared_prefix_kv_nbytes(self) -> int:
        """Byte footprint of attached read-only `[1, L_sys, ...]` shared-prefix K/V + BF16 window."""
        sp = self._shared_prefix
        if sp is None:
            return 0
        total = _bank_nbytes(sp.k) + _bank_nbytes(sp.v)
        for arr in (sp.k_sink_bf16, sp.v_sink_bf16, sp.k_hot_bf16, sp.v_hot_bf16):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def active_kv_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        """Active K/V bytes across local slots (`1x` shared prefix when `include_shared_prefix=True`)."""
        total = self.shared_prefix_kv_nbytes() if include_shared_prefix else 0
        if self._closed or self.k_buf is None or self.v_buf is None:
            return total
        for s in range(self.b_slots):
            n_s = max(self.offsets[s] - self.left_padding[s], 0)
            if n_s <= 0:
                continue
            sl = slice(self.left_padding[s], self.offsets[s])
            total += _bank_nbytes(_map_bank(self.k_buf, lambda b: b[s : s + 1, sl]))
            total += _bank_nbytes(_map_bank(self.v_buf, lambda b: b[s : s + 1, sl]))
            if self.has_bf16_window:
                n_sk = self._sink_valid_len[s]
                n_ht = max(0, self._hot_valid_end[s] - self._hot_valid_start[s])
                if n_sk > 0 and self.k_sink_bf16 is not None and self.v_sink_bf16 is not None:
                    total += int(self.k_sink_bf16[s : s + 1, :n_sk].nbytes + self.v_sink_bf16[s : s + 1, :n_sk].nbytes)
                if n_ht > 0 and self.k_hot_bf16 is not None and self.v_hot_bf16 is not None:
                    total += int(self.k_hot_bf16[s : s + 1, :n_ht].nbytes + self.v_hot_bf16[s : s + 1, :n_ht].nbytes)
        return total

    def allocated_kv_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        """Allocated K/V bytes for local capacity banks (+ `1x` shared prefix if requested)."""
        total = self.shared_prefix_kv_nbytes() if include_shared_prefix else 0
        if self._sparse is not None:
            total += self._sparse.physical_mapped_bytes()
        elif self.k_buf is not None and self.v_buf is not None:
            total += _bank_nbytes(self.k_buf) + _bank_nbytes(self.v_buf)
        for arr in (self.k_sink_bf16, self.v_sink_bf16, self.k_hot_bf16, self.v_hot_bf16):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def shared_prefix_kv_broadcast(
        self,
        slots: Sequence[int],
        *,
        is_value: bool = False,
    ) -> Any:
        """Return zero-copy `[len(slots), L_sys, ...]` broadcast view of the shared prefix K or V bank."""
        sp = self._shared_prefix
        if sp is None:
            return None
        b_out = len(slots)
        src = sp.v if is_value else sp.k
        return _map_bank(src, lambda arr: mx.broadcast_to(arr, (b_out, *arr.shape[1:])))

    def shared_prefix_pooled_broadcast(self, slots: Sequence[int]) -> mx.array | None:
        """Return zero-copy `[len(slots), comp_sys, index_head_dim]` broadcast view of shared prefix pooled keys."""
        sp = self._shared_prefix
        if sp is None or int(sp.pooled_keys.shape[1]) == 0:
            return None
        return mx.broadcast_to(sp.pooled_keys, (len(slots), *sp.pooled_keys.shape[1:]))

    def dequantize_slot_kv(
        self,
        slots: Sequence[int],
        end: int,
        *,
        include_shared_prefix: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Dequantize `[len(slots), L, H_kv, D]` K/V overlaying rotated Sink/Hot BEFORE inverse FWHT-64."""
        if self._closed:
            raise RuntimeError("BatchQSAKVCache is closed")
        slots_t = tuple(slots)
        h_bank = get_hadamard_bank(self.head_dim) if self.use_quarot else None

        def _deq_raw(bank: Any) -> mx.array:
            if not isinstance(bank, tuple):
                return bank
            w, s, b = bank
            return mx.dequantize(w, s, b, group_size=self.group_size, bits=self.kv_bits).astype(self.dtype)

        for s in slots_t:
            if self._hot_sealed_end[s] < self.offsets[s]:
                self._flush_hot_to_quant(s)
        if self._sparse is not None:
            self.apply_alias_fence()
        k_sel = _map_bank(self.k_buf, lambda bank: self._select_rows(bank, slots_t, end))
        v_sel = _map_bank(self.v_buf, lambda bank: self._select_rows(bank, slots_t, end))
        k_suf = _deq_raw(k_sel)
        v_suf = _deq_raw(v_sel)
        if self.has_bf16_window:
            k_suf = self.apply_bf16_window_override(k_suf, slots_t, is_value=False, end=end, rotated=True)
            v_suf = self.apply_bf16_window_override(v_suf, slots_t, is_value=True, end=end, rotated=True)
        if h_bank is not None and int(k_suf.shape[1]) > 0:
            k_suf = h_bank.transform(k_suf, inverse=True).astype(self.dtype)
            v_suf = h_bank.transform(v_suf, inverse=True).astype(self.dtype)

        if include_shared_prefix and self._shared_prefix is not None and self.shared_prefix_len > 0:
            sp = self._shared_prefix
            k_pre = _deq_raw(sp.k)
            v_pre = _deq_raw(sp.v)
            if sp.k_sink_bf16 is not None and sp.v_sink_bf16 is not None and int(sp.k_sink_bf16.shape[1]) > 0:
                n_sk = int(sp.k_sink_bf16.shape[1])
                k_pre[0, :n_sk] = sp.k_sink_bf16[0]
                v_pre[0, :n_sk] = sp.v_sink_bf16[0]
            if sp.k_hot_bf16 is not None and sp.v_hot_bf16 is not None and int(sp.k_hot_bf16.shape[1]) > 0:
                n_ht = int(sp.k_hot_bf16.shape[1])
                h0 = int(sp.hot_start_rel)
                k_pre[0, h0 : h0 + n_ht] = sp.k_hot_bf16[0]
                v_pre[0, h0 : h0 + n_ht] = sp.v_hot_bf16[0]
            if h_bank is not None and int(k_pre.shape[1]) > 0:
                k_pre = h_bank.transform(k_pre, inverse=True).astype(self.dtype)
                v_pre = h_bank.transform(v_pre, inverse=True).astype(self.dtype)
            if len(slots_t) > 1:
                k_pre = mx.broadcast_to(k_pre, (len(slots_t), *k_pre.shape[1:]))
                v_pre = mx.broadcast_to(v_pre, (len(slots_t), *v_pre.shape[1:]))
            k_suf = mx.concatenate([k_pre, k_suf], axis=1)
            v_suf = mx.concatenate([v_pre, v_suf], axis=1)
        return k_suf, v_suf

    def append(
        self,
        keys,
        values,
        index_keys,
        *,
        position_ids=None,
        indexer=None,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
        already_mapped: bool = False,
    ):
        """Append B,T,H,D keys/values and B,T,I raw index keys."""
        if self._closed:
            raise RuntimeError("BatchQSAKVCache is closed")
        batch, length = keys.shape[:2]
        slots = _slot_ids(slot_ids, batch, self.b_slots)
        if (
            keys.shape != (batch, length, self.n_kv_heads, self.head_dim)
            or values.shape != keys.shape
            or index_keys.shape != (batch, length, self.index_head_dim)
        ):
            raise ValueError("KV or index dimensions do not match cache")
        eff_lengths = _valid_lengths(valid_lengths, batch, length, active_mask)
        active = [i for i, val in enumerate(eff_lengths) if val > 0]
        if not active or not length:
            return
        if len(active) != batch:
            rows = mx.array(active, dtype=mx.int32)
            slots = tuple(slots[i] for i in active)
            eff_lengths = [eff_lengths[i] for i in active]
            keys, values, index_keys = keys[rows], values[rows], index_keys[rows]
            if position_ids is not None and position_ids.ndim > 1:
                position_ids = position_ids[..., rows, :]
        if self._indexer is not indexer and any(
            o > p for o, p in zip(self.offsets, self.left_padding)
        ):
            raise ValueError("the same indexer must be used for a live cache")
        starts = [self.offsets[s] for s in slots]
        ends = [start + val for start, val in zip(starts, eff_lengths)]
        if max(ends) > self.cap:
            raise ValueError("QSA KV capacity exceeded")
        first_len = eff_lengths[0]
        uniform_len = first_len if all(val == first_len for val in eff_lengths) else None
        # Validate `position_ids` upfront (`fs-v4ip` Part A) BEFORE mutating sparse planes,
        # `_slot_touched`, `_hot_sealed_end`, or `_indexer`.
        raw_pos_in = position_ids
        if position_ids is not None:
            position_ids = _position_ids(position_ids, len(slots), length)

        orig_indexer = self._indexer
        orig_offsets = {s: self.offsets[s] for s in slots}
        orig_hot_sealed_end = {s: self._hot_sealed_end[s] for s in slots}
        orig_sink_valid_len = {s: self._sink_valid_len[s] for s in slots}
        orig_hot_valid_start = {s: self._hot_valid_start[s] for s in slots}
        orig_hot_valid_end = {s: self._hot_valid_end[s] for s in slots}
        orig_tail_floor = {s: self._tail_floor[s] for s in slots}
        orig_idx32_pos_ok = {s: self._indexer_32b_slot_pos_ok[s] for s in slots}
        orig_idx32_blocks = (
            {s: self._indexer_32b.slot_n_blocks[s] for s in slots}
            if self._indexer_32b is not None
            else {}
        )
        orig_slot_touched = (
            {s: bool(self._sparse._slot_touched[s]) for s in slots}
            if self._sparse is not None
            else {}
        )
        pos_buf = self._pos_buf
        pos_is_3d = position_ids is not None and int(position_ids.ndim) == 3
        need_pos_promote = pos_is_3d and not pos_buf.mrope
        orig_pos_mrope = bool(pos_buf.mrope)
        orig_pos_data = pos_buf.data if need_pos_promote else None
        orig_pos_valid_end = {s: pos_buf.slot_valid_end[s] for s in slots}
        orig_pos_restore_span = {s: pos_buf.slot_restore_span[s] for s in slots}
        orig_pos_write_count = int(pos_buf.write_count)

        map_targets: tuple[Sequence[int], Sequence[int], int | Sequence[int]] | None = None
        if self._sparse is not None:
            # Pre-map all pending hot-seal + append spans across all planes in one fence
            # BEFORE mutating `_hot_sealed_end`, `offsets`, `index_keys`, or `_pos_buf`.
            can_hot_flush = (
                self.has_bf16_window
                and self.kv_mode != "bf16"
                and self.k_hot_bf16 is not None
                and self.v_hot_bf16 is not None
                and self._hot_ring_cap > 0
            )
            has_pending_hot = can_hot_flush and any(
                self._hot_sealed_end[s] < start for s, start in zip(slots, starts)
            )
            if already_mapped:
                if has_pending_hot:
                    # Wave-level pre-map covered `[starts[i], ends[i])`, not any
                    # deferred `append_b1` hot-ring tail `[seal_lo, starts[i])`.
                    hot_slots: list[int] = []
                    hot_starts: list[int] = []
                    hot_spans: list[int] = []
                    for s, start in zip(slots, starts):
                        if self._hot_sealed_end[s] < start:
                            seal_lo = max(self._hot_sealed_end[s], self._hot_valid_start[s])
                            if seal_lo < start:
                                hot_slots.append(s)
                                hot_starts.append(seal_lo)
                                hot_spans.append(start - seal_lo)
                    if hot_slots:
                        h_first = hot_spans[0]
                        h_span: int | Sequence[int] = (
                            h_first if all(sp == h_first for sp in hot_spans) else hot_spans
                        )
                        map_targets = (hot_slots, hot_starts, h_span)
            elif not has_pending_hot:
                map_targets = (
                    slots,
                    starts,
                    uniform_len if uniform_len is not None else eff_lengths,
                )
            else:
                map_starts: list[int] = []
                map_spans: list[int] = []
                for s, start, end in zip(slots, starts, ends):
                    lo = start
                    if self._hot_sealed_end[s] < start:
                        seal_lo = max(self._hot_sealed_end[s], self._hot_valid_start[s])
                        if seal_lo < start:
                            lo = seal_lo
                    map_starts.append(lo)
                    map_spans.append(end - lo)
                m_first = map_spans[0]
                m_span: int | Sequence[int] = (
                    m_first if all(sp == m_first for sp in map_spans) else map_spans
                )
                map_targets = (slots, map_starts, m_span)

        sparse_rb: list[tuple[list[Any], list[Any], list[Any]]] = []
        prev_hot_snaps: list[tuple[int, mx.array, mx.array, mx.array]] = []
        prev_idx_snaps: list[tuple[int, mx.array, mx.array]] = []
        try:
            if self._sparse is not None and map_targets is not None:
                self._ensure_sparse_mapped_and_sync(
                    map_targets[0],
                    map_targets[1],
                    map_targets[2],
                    deferred_fence=False,
                    _out_rollback=sparse_rb,
                )
            # Lazy pre-write ring-wrap snapshots (0 eval/sync/copy on happy path or non-wrapping appends).
            if (
                self.has_bf16_window
                and self._hot_ring_cap > 0
                and self.k_hot_bf16 is not None
                and self.v_hot_bf16 is not None
            ):
                hot_cap = self._hot_ring_cap
                for s, end, val in zip(slots, ends, eff_lengths):
                    h_lo = orig_hot_valid_start[s]
                    h_hi = orig_hot_valid_end[s]
                    if h_hi > h_lo and end - h_lo > hot_cap:
                        w_lo = end - min(val, hot_cap)
                        if val >= hot_cap or w_lo - h_hi >= hot_cap:
                            ov_lo, ov_hi = h_lo, h_hi
                        else:
                            ov_lo = max(h_lo, w_lo - hot_cap)
                            ov_hi = min(h_hi, end - hot_cap)
                        if ov_hi > ov_lo:
                            h_cols = mx.remainder(
                                mx.arange(ov_lo, ov_hi, dtype=mx.int32), hot_cap
                            )
                            prev_hot_snaps.append(
                                (s, h_cols, self.k_hot_bf16[s, h_cols], self.v_hot_bf16[s, h_cols])
                            )
            if self._use_index_ring and self.index_tail_ring is not None and self.index_keys is not None:
                ring_cap = self.index_tail_ring
                for s, start, end, val in zip(slots, starts, ends, eff_lengths):
                    t_lo = max(self.left_padding[s], orig_tail_floor[s])
                    t_hi = start
                    if t_hi > t_lo and end - t_lo > ring_cap:
                        w_lo = end - min(val, ring_cap)
                        if val >= ring_cap or w_lo - t_hi >= ring_cap:
                            ov_lo, ov_hi = t_lo, t_hi
                        else:
                            ov_lo = max(t_lo, w_lo - ring_cap)
                            ov_hi = min(t_hi, end - ring_cap)
                        if ov_hi > ov_lo:
                            i_cols = mx.remainder(
                                mx.arange(ov_lo, ov_hi, dtype=mx.int32), ring_cap
                            )
                            prev_idx_snaps.append((s, i_cols, self.index_keys[s, i_cols]))

            for s in slots:
                if self._hot_sealed_end[s] < self.offsets[s]:
                    self._flush_hot_to_quant(s, already_mapped=(self._sparse is not None))
            self._indexer = indexer
            positions = mx.array(starts, dtype=mx.int32)[:, None] + _steps(length)
            if self._indexer_32b is not None and self.indexer_mode == "composed_jensen_32b":
                if (
                    (raw_pos_in is not None and raw_pos_in.ndim == 3)
                    or int(self.rope_offset_delta) != 0
                    or self.shared_prefix_len != 0
                ):
                    for s in slots:
                        self._indexer_32b_slot_pos_ok[s] = False
            need_pos_write = need_pos_promote or any(
                end > pos_buf.slot_valid_end[s] for s, end in zip(slots, ends)
            )
            pos_to_write: mx.array | None = None
            if need_pos_write:
                if need_pos_promote:
                    pos_buf.promote_to_mrope()
                if position_ids is None:
                    padding = mx.array([self.left_padding[s] for s in slots], dtype=mx.int32)
                    delta = (int(self.rope_offset_delta) if slots == (0,) else 0) + self.shared_prefix_len
                    position_ids = mx.maximum(positions - padding[:, None] + delta, 0)
                pos_i32 = position_ids if position_ids.dtype == mx.int32 else position_ids.astype(mx.int32)
                if pos_buf.mrope:
                    pos_to_write = (
                        pos_i32.transpose(1, 2, 0)
                        if pos_is_3d
                        else mx.broadcast_to(pos_i32[..., None], (*pos_i32.shape, 3))
                    )
                else:
                    pos_to_write = pos_i32

            if self.use_quarot:
                k_in, v_in = self._rotate_kv_pair(keys, values)
                already_rot = True
            else:
                k_in, v_in = keys, values
                already_rot = False

            if uniform_len is not None:
                slot_idx = mx.array(slots, dtype=mx.int32)
                if uniform_len == 1:
                    idx = (slot_idx, positions[:, 0])
                    if self._sparse is not None:
                        k_parts, v_parts = self._pack_kv_pair(
                            k_in[:, :1], v_in[:, :1], already_rotated=already_rot
                        )
                        self._sparse.write_pair_decode(
                            slots,
                            starts,
                            k_parts,
                            v_parts,
                            slot_ids_arr=slot_idx,
                            pos_ids_arr=positions[:, 0],
                            already_mapped=True,
                        )
                        self._sync_sparse_banks()
                    else:
                        self._write_kv(self.k_buf, idx, k_in[:, 0], already_rotated=already_rot)
                        self._write_kv(self.v_buf, idx, v_in[:, 0], already_rotated=already_rot)
                    if not self._use_index_ring:
                        self.index_keys[idx] = index_keys[:, 0].astype(self.dtype)
                    if pos_to_write is not None:
                        pos_buf.data[idx] = pos_to_write[:, 0]
                else:
                    idx = (slot_idx[:, None], positions[:, :uniform_len])
                    if self._sparse is not None:
                        k_parts, v_parts = self._pack_kv_pair(
                            k_in[:, :uniform_len],
                            v_in[:, :uniform_len],
                            already_rotated=already_rot,
                        )
                        if len(set(starts)) == 1:
                            self._sparse.write_pair_prefill(
                                slots,
                                starts[0],
                                k_parts,
                                v_parts,
                                slot_ids_arr=slot_idx,
                                already_mapped=True,
                            )
                        else:
                            self._sparse.write_pair_decode(
                                slots,
                                starts,
                                k_parts,
                                v_parts,
                                slot_ids_arr=slot_idx,
                                pos_ids_arr=positions[:, 0],
                                already_mapped=True,
                            )
                        self._sync_sparse_banks()
                    else:
                        self._write_kv(self.k_buf, idx, k_in[:, :uniform_len], already_rotated=already_rot)
                        self._write_kv(self.v_buf, idx, v_in[:, :uniform_len], already_rotated=already_rot)
                    if not self._use_index_ring:
                        self.index_keys[idx] = index_keys[:, :uniform_len].astype(self.dtype)
                    if pos_to_write is not None:
                        pos_buf.data[idx] = pos_to_write[:, :uniform_len]
            else:
                if self._sparse is not None:
                    if len(set(starts)) == 1:
                        max_val = max(eff_lengths)
                        k_parts, v_parts = self._pack_kv_pair(
                            k_in[:, :max_val],
                            v_in[:, :max_val],
                            already_rotated=already_rot,
                        )
                        self._sparse.write_pair_prefill(
                            slots,
                            starts[0],
                            k_parts,
                            v_parts,
                            slot_ids_arr=mx.array(slots, dtype=mx.int32),
                            valid_lens_host=eff_lengths,
                            valid_lens_arr=mx.array(eff_lengths, dtype=mx.int32),
                            already_mapped=True,
                        )
                    else:
                        for r, (s, start, val) in enumerate(zip(slots, starts, eff_lengths)):
                            k_parts, v_parts = self._pack_kv_pair(
                                k_in[r : r + 1, :val],
                                v_in[r : r + 1, :val],
                                already_rotated=already_rot,
                            )
                            self._sparse.write_pair_prefill(
                                (s,), start, k_parts, v_parts, already_mapped=True
                            )
                    self._sync_sparse_banks()
                    for r, (s, start, end, val) in enumerate(
                        zip(slots, starts, ends, eff_lengths)
                    ):
                        sl = slice(start, end)
                        if not self._use_index_ring:
                            self.index_keys[s, sl] = index_keys[r, :val].astype(self.dtype)
                        if pos_to_write is not None and (need_pos_promote or end > pos_buf.slot_valid_end[s]):
                            pos_buf.data[s, sl] = pos_to_write[r, :val]
                else:
                    for r, (s, start, end, val) in enumerate(
                        zip(slots, starts, ends, eff_lengths)
                    ):
                        sl = slice(start, end)
                        self._write_kv(self.k_buf, (s, sl), k_in[r, :val], already_rotated=already_rot)
                        self._write_kv(self.v_buf, (s, sl), v_in[r, :val], already_rotated=already_rot)
                        if not self._use_index_ring:
                            self.index_keys[s, sl] = index_keys[r, :val].astype(self.dtype)
                        if pos_to_write is not None and (need_pos_promote or end > pos_buf.slot_valid_end[s]):
                            pos_buf.data[s, sl] = pos_to_write[r, :val]
            wrote_pos = pos_to_write is not None
            if self.has_bf16_window:
                self._write_bf16_window(slots, starts, eff_lengths, k_in, v_in, already_rotated=already_rot)

            ratio = self.compress_ratio
            if self._use_index_ring and self.index_tail_ring is not None:
                ring = self.index_tail_ring
                ik_cast = index_keys.astype(self.dtype)
                batch_32b: list[tuple[int, mx.array]] = []
                for r, (s, a, z, val) in enumerate(zip(slots, starts, ends, eff_lengths)):
                    p = self.left_padding[s]
                    c_old = max(a - p, 0) // ratio
                    c_new = max(z - p, 0) // ratio
                    if c_new > c_old:
                        n_blk = c_new - c_old
                        tail_start = p + c_old * ratio
                        prev_tail = max(a - tail_start, 0)
                        parts = []
                        if prev_tail > 0:
                            cols = mx.remainder(
                                mx.arange(tail_start, a, dtype=mx.int32), ring
                            )
                            parts.append(self.index_keys[s, cols])
                        in_skip = max(tail_start - a, 0)
                        need_from_in = n_blk * ratio - prev_tail
                        parts.append(ik_cast[r, in_skip : in_skip + need_from_in])
                        joined = (
                            parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
                        )
                        mean = mx.mean(
                            joined.astype(mx.float32).reshape(
                                n_blk, ratio, self.index_head_dim
                            ),
                            axis=1,
                        ).astype(self.dtype)
                        if indexer is not None:
                            first_cols = mx.array(
                                [p + (c_old + j) * ratio for j in range(n_blk)],
                                dtype=mx.int32,
                            )
                            pos = self._read_rotary_positions(s, first_cols)
                            mean = indexer.rotate_pooled(mean[:, None], pos)[:, 0]
                        self._ensure_transient_pooled_bf16_allocated()
                        if self.pooled_keys.shape[1] > 0:
                            self.pooled_keys[s, c_old:c_new] = mean
                        if self._indexer_32b is not None and (
                            self.indexer_mode == "rb2_112_32b"
                            or self.left_padding[s] == 0
                        ):
                            if c_old < self._indexer_32b.slot_n_blocks[s]:
                                self._indexer_32b.rewind_slot(s, c_old)
                            if c_old == self._indexer_32b.slot_n_blocks[s]:
                                batch_32b.append((s, mean))
                            else:
                                self._indexer_32b_slot_pos_ok[s] = False
                    keep = min(val, ring)
                    src_start = val - keep
                    dst_cols = mx.remainder(mx.arange(z - keep, z, dtype=mx.int32), ring)
                    self.index_keys[s, dst_cols] = ik_cast[r, src_start:val]
                    if val >= ring:
                        self._tail_floor[s] = max(p, z - ring)
                    else:
                        self._tail_floor[s] = max(self._tail_floor[s], p, z - ring)
                if batch_32b and self._indexer_32b is not None:
                    self._indexer_32b.append_slots_blocks(batch_32b)
            else:
                blocks = []
                slot_ranges: list[tuple[int, int, int, int]] = []
                for s, a, z in zip(slots, starts, ends):
                    p = self.left_padding[s]
                    c_old = max(a - p, 0) // ratio
                    c_new = max(z - p, 0) // ratio
                    if c_new > c_old:
                        start_off = len(blocks)
                        blocks.extend(
                            (s, i, p + ratio * i)
                            for i in range(c_old, c_new)
                        )
                        slot_ranges.append((s, c_old, start_off, len(blocks)))
                if blocks:
                    b, i, first = (mx.array(col, dtype=mx.int32) for col in zip(*blocks))
                    raw = self.index_keys[b[:, None], first[:, None] + _steps(ratio)]
                    mean = mx.mean(raw.astype(mx.float32), axis=1).astype(self.dtype)
                    if indexer is not None:
                        pos = self._read_rotary_positions(b, first)
                        mean = indexer.rotate_pooled(mean[:, None], pos)[:, 0]
                    self._ensure_transient_pooled_bf16_allocated()
                    if self.pooled_keys.shape[1] > 0:
                        self.pooled_keys[b, i] = mean
                    if self._indexer_32b is not None:
                        batch_32b_nr: list[tuple[int, mx.array]] = []
                        for s, c_old, off_a, off_z in slot_ranges:
                            if self.indexer_mode != "rb2_112_32b" and self.left_padding[s] != 0:
                                continue
                            if c_old < self._indexer_32b.slot_n_blocks[s]:
                                self._indexer_32b.rewind_slot(s, c_old)
                            if c_old == self._indexer_32b.slot_n_blocks[s]:
                                batch_32b_nr.append((s, mean[off_a:off_z]))
                            else:
                                self._indexer_32b_slot_pos_ok[s] = False
                        if batch_32b_nr:
                            self._indexer_32b.append_slots_blocks(batch_32b_nr)
            for s, end in zip(slots, ends):
                self.offsets[s] = end
                self._hot_sealed_end[s] = end
            if wrote_pos:
                for s, end in zip(slots, ends):
                    if end > pos_buf.slot_valid_end[s]:
                        pos_buf.slot_valid_end[s] = end
                    pos_buf.slot_restore_span[s] = None
                pos_buf.write_count += 1
        except BaseException:
            try:
                if (
                    prev_hot_snaps
                    and self.k_hot_bf16 is not None
                    and self.v_hot_bf16 is not None
                ):
                    for s_h, h_cols, pk, pv in prev_hot_snaps:
                        self.k_hot_bf16[s_h, h_cols] = pk
                        self.v_hot_bf16[s_h, h_cols] = pv
                if prev_idx_snaps and self.index_keys is not None:
                    for s_i, i_cols, pik in prev_idx_snaps:
                        self.index_keys[s_i, i_cols] = pik
            finally:
                self._indexer = orig_indexer
                for s_m in slots:
                    self.offsets[s_m] = orig_offsets[s_m]
                    self._hot_sealed_end[s_m] = orig_hot_sealed_end[s_m]
                    self._sink_valid_len[s_m] = orig_sink_valid_len[s_m]
                    self._hot_valid_start[s_m] = orig_hot_valid_start[s_m]
                    self._hot_valid_end[s_m] = orig_hot_valid_end[s_m]
                    self._tail_floor[s_m] = orig_tail_floor[s_m]
                    self._indexer_32b_slot_pos_ok[s_m] = orig_idx32_pos_ok[s_m]
                    pos_buf.slot_valid_end[s_m] = orig_pos_valid_end[s_m]
                    pos_buf.slot_restore_span[s_m] = orig_pos_restore_span[s_m]
                pos_buf.write_count = orig_pos_write_count
                if need_pos_promote and orig_pos_data is not None and pos_buf.mrope != orig_pos_mrope:
                    pos_buf.mrope = orig_pos_mrope
                    pos_buf.data = orig_pos_data
                if self._indexer_32b is not None:
                    for s_i, orig_nb in orig_idx32_blocks.items():
                        if self._indexer_32b.slot_n_blocks[s_i] > orig_nb:
                            try:
                                self._indexer_32b.rewind_slot(s_i, orig_nb)
                            except Exception:
                                pass
                if self._sparse is not None:
                    for pre_u, pre_d, pre_s in reversed(sparse_rb):
                        if pre_u or pre_d or pre_s:
                            try:
                                _rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
                                self._sync_sparse_banks()
                            except Exception:
                                pass
                    for s_m in slots:
                        try:
                            self._sparse._slot_touched[s_m] = orig_slot_touched[s_m]
                        except Exception:
                            pass
            raise
        finally:
            for _pre_u, _pre_d, pre_s in sparse_rb:
                if pre_s:
                    _release_sparse_shared_pins(pre_s)

    def _write_bf16_window_varlen(
        self,
        slots: Sequence[int],
        starts: Sequence[int],
        step_lens: Sequence[int],
        cu_seqlens: Sequence[int],
        keys_flat: mx.array,
        values_flat: mx.array,
        *,
        already_rotated: bool = False,
    ) -> None:
        """Update exact BF16 Sink + Ring64 hot windows from packed `(n_tok, H_kv, D)` KV arrays."""
        if not self.has_bf16_window:
            return
        if self.use_quarot and not already_rotated:
            k_4d, v_4d = self._rotate_kv_pair(keys_flat[None], values_flat[None])
            k_bf, v_bf = k_4d[0], v_4d[0]
        else:
            k_bf = keys_flat if keys_flat.dtype == self.dtype else keys_flat.astype(self.dtype)
            v_bf = values_flat if values_flat.dtype == self.dtype else values_flat.astype(self.dtype)
        eff_sinks = self._effective_local_n_sinks()
        for r, (s, start, val) in enumerate(zip(slots, starts, step_lens)):
            if val <= 0:
                continue
            s0, s1 = int(cu_seqlens[r]), int(cu_seqlens[r + 1])
            k_r = k_bf[s0:s1]
            v_r = v_bf[s0:s1]
            pad = self.left_padding[s]
            pos_end = start + val
            if self.k_sink_bf16 is not None and self.v_sink_bf16 is not None and eff_sinks > 0:
                sink_hi = pad + eff_sinks
                if start < sink_hi:
                    end_sink = min(pos_end, sink_hi)
                    n_copy = end_sink - start
                    dst_a = max(0, start - pad)
                    src_a = max(0, pad - start)
                    if dst_a < eff_sinks and src_a < val:
                        take = min(n_copy, eff_sinks - dst_a, val - src_a)
                        if take > 0:
                            self.k_sink_bf16[s, dst_a : dst_a + take] = k_r[src_a : src_a + take]
                            self.v_sink_bf16[s, dst_a : dst_a + take] = v_r[src_a : src_a + take]
                            if dst_a <= self._sink_valid_len[s]:
                                self._sink_valid_len[s] = max(self._sink_valid_len[s], dst_a + take)
            if self.k_hot_bf16 is not None and self.v_hot_bf16 is not None and self._hot_ring_cap > 0:
                hot_cap = self._hot_ring_cap
                if val == 1:
                    h_col = start % hot_cap
                    self.k_hot_bf16[s, h_col : h_col + 1] = k_r[0:1]
                    self.v_hot_bf16[s, h_col : h_col + 1] = v_r[0:1]
                    keep = 1
                else:
                    keep = min(val, hot_cap)
                    src_a = val - keep
                    dst_cols = mx.remainder(mx.arange(pos_end - keep, pos_end, dtype=mx.int32), hot_cap)
                    self.k_hot_bf16[s, dst_cols] = k_r[src_a:val]
                    self.v_hot_bf16[s, dst_cols] = v_r[src_a:val]
                if self._hot_valid_end[s] == start and self._hot_valid_end[s] > self._hot_valid_start[s]:
                    self._hot_valid_start[s] = max(pad, self._hot_valid_start[s], pos_end - hot_cap)
                    self._hot_valid_end[s] = pos_end
                else:
                    self._hot_valid_start[s] = max(pad, pos_end - keep)
                    self._hot_valid_end[s] = pos_end

    def append_varlen(
        self,
        keys_flat: mx.array,
        values_flat: mx.array,
        index_keys_flat: mx.array,
        *,
        slots: Sequence[int],
        step_lens: Sequence[int],
        cu_seqlens: Sequence[int],
        flat_slot_arr: mx.array,
        flat_col_arr: mx.array,
        flat_pos_arr: mx.array,
        indexer=None,
        already_mapped: bool = False,
    ) -> None:
        """Append packed zero-pad varlen `(n_tok, H_kv, D)` KV and `(n_tok, I)` index keys."""
        if self._closed:
            raise RuntimeError("BatchQSAKVCache is closed")
        b_act = len(slots)
        if b_act == 0:
            return
        n_tok = int(cu_seqlens[-1])
        if n_tok == 0:
            return
        eff_slots = _slot_ids(slots, b_act, self.b_slots)
        eff_lengths = [int(v) for v in step_lens]
        if (
            keys_flat.shape != (n_tok, self.n_kv_heads, self.head_dim)
            or values_flat.shape != keys_flat.shape
            or index_keys_flat.shape != (n_tok, self.index_head_dim)
        ):
            raise ValueError("Packed varlen KV or index dimensions do not match cache")
        if self._indexer is not indexer and any(
            o > p for o, p in zip(self.offsets, self.left_padding)
        ):
            raise ValueError("the same indexer must be used for a live cache")
        starts = [self.offsets[s] for s in eff_slots]
        ends = [start + val for start, val in zip(starts, eff_lengths)]
        if max(ends) > self.cap:
            raise ValueError("QSA KV capacity exceeded")

        orig_indexer = self._indexer
        orig_offsets = {s: self.offsets[s] for s in eff_slots}
        orig_hot_sealed_end = {s: self._hot_sealed_end[s] for s in eff_slots}
        orig_sink_valid_len = {s: self._sink_valid_len[s] for s in eff_slots}
        orig_hot_valid_start = {s: self._hot_valid_start[s] for s in eff_slots}
        orig_hot_valid_end = {s: self._hot_valid_end[s] for s in eff_slots}
        orig_tail_floor = {s: self._tail_floor[s] for s in eff_slots}
        orig_idx32_pos_ok = {s: self._indexer_32b_slot_pos_ok[s] for s in eff_slots}
        orig_idx32_blocks = (
            {s: self._indexer_32b.slot_n_blocks[s] for s in eff_slots}
            if self._indexer_32b is not None
            else {}
        )
        orig_slot_touched = (
            {s: bool(self._sparse._slot_touched[s]) for s in eff_slots}
            if self._sparse is not None
            else {}
        )
        pos_buf = self._pos_buf
        orig_pos_valid_end = {s: pos_buf.slot_valid_end[s] for s in eff_slots}
        orig_pos_restore_span = {s: pos_buf.slot_restore_span[s] for s in eff_slots}
        orig_pos_write_count = int(pos_buf.write_count)

        map_targets: tuple[Sequence[int], Sequence[int], int | Sequence[int]] | None = None
        if self._sparse is not None:
            can_hot_flush = (
                self.has_bf16_window
                and self.kv_mode != "bf16"
                and self.k_hot_bf16 is not None
                and self.v_hot_bf16 is not None
                and self._hot_ring_cap > 0
            )
            has_pending_hot = can_hot_flush and any(
                self._hot_sealed_end[s] < start for s, start in zip(eff_slots, starts)
            )
            if already_mapped:
                if has_pending_hot:
                    hot_slots: list[int] = []
                    hot_starts: list[int] = []
                    hot_spans: list[int] = []
                    for s, start in zip(eff_slots, starts):
                        if self._hot_sealed_end[s] < start:
                            seal_lo = max(self._hot_sealed_end[s], self._hot_valid_start[s])
                            if seal_lo < start:
                                hot_slots.append(s)
                                hot_starts.append(seal_lo)
                                hot_spans.append(start - seal_lo)
                    if hot_slots:
                        h_first = hot_spans[0]
                        h_span: int | Sequence[int] = (
                            h_first if all(sp == h_first for sp in hot_spans) else hot_spans
                        )
                        map_targets = (hot_slots, hot_starts, h_span)
            elif not has_pending_hot:
                first_l = eff_lengths[0]
                span_arg: int | Sequence[int] = (
                    first_l if all(v == first_l for v in eff_lengths) else eff_lengths
                )
                map_targets = (eff_slots, starts, span_arg)
            else:
                map_starts: list[int] = []
                map_spans: list[int] = []
                for s, start, end in zip(eff_slots, starts, ends):
                    lo = start
                    if self._hot_sealed_end[s] < start:
                        seal_lo = max(self._hot_sealed_end[s], self._hot_valid_start[s])
                        if seal_lo < start:
                            lo = seal_lo
                    map_starts.append(lo)
                    map_spans.append(end - lo)
                m_first = map_spans[0]
                m_span: int | Sequence[int] = (
                    m_first if all(sp == m_first for sp in map_spans) else map_spans
                )
                map_targets = (eff_slots, map_starts, m_span)

        sparse_rb: list[tuple[list[Any], list[Any], list[Any]]] = []
        prev_hot_snaps: list[tuple[int, mx.array, mx.array, mx.array]] = []
        prev_idx_snaps: list[tuple[int, mx.array, mx.array]] = []
        try:
            if self._sparse is not None and map_targets is not None:
                self._ensure_sparse_mapped_and_sync(
                    map_targets[0],
                    map_targets[1],
                    map_targets[2],
                    deferred_fence=False,
                    _out_rollback=sparse_rb,
                )
            if (
                self.has_bf16_window
                and self._hot_ring_cap > 0
                and self.k_hot_bf16 is not None
                and self.v_hot_bf16 is not None
            ):
                hot_cap = self._hot_ring_cap
                for s, end, val in zip(eff_slots, ends, eff_lengths):
                    h_lo = orig_hot_valid_start[s]
                    h_hi = orig_hot_valid_end[s]
                    if h_hi > h_lo and end - h_lo > hot_cap:
                        w_lo = end - min(val, hot_cap)
                        if val >= hot_cap or w_lo - h_hi >= hot_cap:
                            ov_lo, ov_hi = h_lo, h_hi
                        else:
                            ov_lo = max(h_lo, w_lo - hot_cap)
                            ov_hi = min(h_hi, end - hot_cap)
                        if ov_hi > ov_lo:
                            h_cols = mx.remainder(
                                mx.arange(ov_lo, ov_hi, dtype=mx.int32), hot_cap
                            )
                            prev_hot_snaps.append(
                                (s, h_cols, self.k_hot_bf16[s, h_cols], self.v_hot_bf16[s, h_cols])
                            )
            if self._use_index_ring and self.index_tail_ring is not None and self.index_keys is not None:
                ring_cap = self.index_tail_ring
                for s, start, end, val in zip(eff_slots, starts, ends, eff_lengths):
                    t_lo = max(self.left_padding[s], orig_tail_floor[s])
                    t_hi = start
                    if t_hi > t_lo and end - t_lo > ring_cap:
                        w_lo = end - min(val, ring_cap)
                        if val >= ring_cap or w_lo - t_hi >= ring_cap:
                            ov_lo, ov_hi = t_lo, t_hi
                        else:
                            ov_lo = max(t_lo, w_lo - ring_cap)
                            ov_hi = min(t_hi, end - ring_cap)
                        if ov_hi > ov_lo:
                            i_cols = mx.remainder(
                                mx.arange(ov_lo, ov_hi, dtype=mx.int32), ring_cap
                            )
                            prev_idx_snaps.append((s, i_cols, self.index_keys[s, i_cols]))

            for s in eff_slots:
                if self._hot_sealed_end[s] < self.offsets[s]:
                    self._flush_hot_to_quant(s, already_mapped=(self._sparse is not None))
            self._indexer = indexer
            if self._indexer_32b is not None and self.indexer_mode == "composed_jensen_32b":
                if int(self.rope_offset_delta) != 0 or self.shared_prefix_len != 0:
                    for s in eff_slots:
                        self._indexer_32b_slot_pos_ok[s] = False

            need_pos_write = any(
                end > pos_buf.slot_valid_end[s] for s, end in zip(eff_slots, ends)
            )
            if need_pos_write:
                pos_i32 = (
                    flat_pos_arr
                    if flat_pos_arr.dtype == mx.int32
                    else flat_pos_arr.astype(mx.int32)
                )
                pos_to_write = (
                    mx.broadcast_to(pos_i32[:, None], (n_tok, 3))
                    if pos_buf.mrope
                    else pos_i32
                )
                pos_buf.data[(flat_slot_arr, flat_col_arr)] = pos_to_write

            if self.use_quarot:
                k_4d, v_4d = self._rotate_kv_pair(keys_flat[None], values_flat[None])
                k_in, v_in = k_4d[0], v_4d[0]
                already_rot = True
            else:
                k_in, v_in = keys_flat, values_flat
                already_rot = False

            if self._sparse is not None:
                for r, (s, start) in enumerate(zip(eff_slots, starts)):
                    s0, s1 = int(cu_seqlens[r]), int(cu_seqlens[r + 1])
                    k_parts, v_parts = self._pack_kv_pair(
                        k_in[s0:s1][None],
                        v_in[s0:s1][None],
                        already_rotated=already_rot,
                    )
                    self._sparse.write_pair_prefill(
                        (s,), start, k_parts, v_parts, already_mapped=True
                    )
                self._sync_sparse_banks()
            else:
                self._write_kv(
                    self.k_buf,
                    (flat_slot_arr, flat_col_arr),
                    k_in,
                    already_rotated=already_rot,
                )
                self._write_kv(
                    self.v_buf,
                    (flat_slot_arr, flat_col_arr),
                    v_in,
                    already_rotated=already_rot,
                )

            if self.has_bf16_window:
                self._write_bf16_window_varlen(
                    eff_slots,
                    starts,
                    eff_lengths,
                    cu_seqlens,
                    k_in,
                    v_in,
                    already_rotated=already_rot,
                )

            ratio = self.compress_ratio
            ik_cast = index_keys_flat.astype(self.dtype)
            if self._use_index_ring and self.index_tail_ring is not None:
                ring = self.index_tail_ring
                batch_32b: list[tuple[int, mx.array]] = []
                for r, (s, a, z, val) in enumerate(zip(eff_slots, starts, ends, eff_lengths)):
                    s0, s1 = int(cu_seqlens[r]), int(cu_seqlens[r + 1])
                    ik_r = ik_cast[s0:s1]
                    p = self.left_padding[s]
                    c_old = max(a - p, 0) // ratio
                    c_new = max(z - p, 0) // ratio
                    if c_new > c_old:
                        n_blk = c_new - c_old
                        tail_start = p + c_old * ratio
                        prev_tail = max(a - tail_start, 0)
                        parts = []
                        if prev_tail > 0:
                            cols = mx.remainder(
                                mx.arange(tail_start, a, dtype=mx.int32), ring
                            )
                            parts.append(self.index_keys[s, cols])
                        in_skip = max(tail_start - a, 0)
                        need_from_in = n_blk * ratio - prev_tail
                        parts.append(ik_r[in_skip : in_skip + need_from_in])
                        joined = (
                            parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
                        )
                        mean = mx.mean(
                            joined.astype(mx.float32).reshape(  # guard: allow-fp32
                                n_blk, ratio, self.index_head_dim
                            ),
                            axis=1,
                        ).astype(self.dtype)
                        if indexer is not None:
                            first_cols = mx.array(
                                [p + (c_old + j) * ratio for j in range(n_blk)],
                                dtype=mx.int32,
                            )
                            pos = self._read_rotary_positions(s, first_cols)
                            mean = indexer.rotate_pooled(mean[:, None], pos)[:, 0]
                        self._ensure_transient_pooled_bf16_allocated()
                        if self.pooled_keys.shape[1] > 0:
                            self.pooled_keys[s, c_old:c_new] = mean
                        if self._indexer_32b is not None and (
                            self.indexer_mode == "rb2_112_32b"
                            or self.left_padding[s] == 0
                        ):
                            if c_old < self._indexer_32b.slot_n_blocks[s]:
                                self._indexer_32b.rewind_slot(s, c_old)
                            if c_old == self._indexer_32b.slot_n_blocks[s]:
                                batch_32b.append((s, mean))
                            else:
                                self._indexer_32b_slot_pos_ok[s] = False
                    keep = min(val, ring)
                    src_start = val - keep
                    dst_cols = mx.remainder(mx.arange(z - keep, z, dtype=mx.int32), ring)
                    self.index_keys[s, dst_cols] = ik_r[src_start:val]
                    if val >= ring:
                        self._tail_floor[s] = max(p, z - ring)
                    else:
                        self._tail_floor[s] = max(self._tail_floor[s], p, z - ring)
                if batch_32b and self._indexer_32b is not None:
                    self._indexer_32b.append_slots_blocks(batch_32b)
            else:
                self.index_keys[(flat_slot_arr, flat_col_arr)] = ik_cast
                blocks = []
                slot_ranges: list[tuple[int, int, int, int]] = []
                for s, a, z in zip(eff_slots, starts, ends):
                    p = self.left_padding[s]
                    c_old = max(a - p, 0) // ratio
                    c_new = max(z - p, 0) // ratio
                    if c_new > c_old:
                        start_off = len(blocks)
                        blocks.extend(
                            (s, i, p + ratio * i) for i in range(c_old, c_new)
                        )
                        slot_ranges.append((s, c_old, start_off, len(blocks)))
                if blocks:
                    b_blk, i_blk, first_blk = (
                        mx.array(col, dtype=mx.int32) for col in zip(*blocks)
                    )
                    raw = self.index_keys[
                        b_blk[:, None], first_blk[:, None] + _steps(ratio)
                    ]
                    mean = mx.mean(
                        raw.astype(mx.float32), axis=1  # guard: allow-fp32
                    ).astype(self.dtype)
                    if indexer is not None:
                        pos = self._read_rotary_positions(b_blk, first_blk)
                        mean = indexer.rotate_pooled(mean[:, None], pos)[:, 0]
                    self._ensure_transient_pooled_bf16_allocated()
                    if self.pooled_keys.shape[1] > 0:
                        self.pooled_keys[b_blk, i_blk] = mean
                    if self._indexer_32b is not None:
                        batch_32b_nr: list[tuple[int, mx.array]] = []
                        for s, c_old, off_a, off_z in slot_ranges:
                            if self.indexer_mode != "rb2_112_32b" and self.left_padding[s] != 0:
                                continue
                            if c_old < self._indexer_32b.slot_n_blocks[s]:
                                self._indexer_32b.rewind_slot(s, c_old)
                            if c_old == self._indexer_32b.slot_n_blocks[s]:
                                batch_32b_nr.append((s, mean[off_a:off_z]))
                            else:
                                self._indexer_32b_slot_pos_ok[s] = False
                        if batch_32b_nr:
                            self._indexer_32b.append_slots_blocks(batch_32b_nr)

            for s, end in zip(eff_slots, ends):
                self.offsets[s] = end
                self._hot_sealed_end[s] = end
            if need_pos_write:
                for s, end in zip(eff_slots, ends):
                    if end > pos_buf.slot_valid_end[s]:
                        pos_buf.slot_valid_end[s] = end
                    pos_buf.slot_restore_span[s] = None
                pos_buf.write_count += 1
        except BaseException:
            try:
                if (
                    prev_hot_snaps
                    and self.k_hot_bf16 is not None
                    and self.v_hot_bf16 is not None
                ):
                    for s_h, h_cols, pk, pv in prev_hot_snaps:
                        self.k_hot_bf16[s_h, h_cols] = pk
                        self.v_hot_bf16[s_h, h_cols] = pv
                if prev_idx_snaps and self.index_keys is not None:
                    for s_i, i_cols, pik in prev_idx_snaps:
                        self.index_keys[s_i, i_cols] = pik
            finally:
                self._indexer = orig_indexer
                for s_m in eff_slots:
                    self.offsets[s_m] = orig_offsets[s_m]
                    self._hot_sealed_end[s_m] = orig_hot_sealed_end[s_m]
                    self._sink_valid_len[s_m] = orig_sink_valid_len[s_m]
                    self._hot_valid_start[s_m] = orig_hot_valid_start[s_m]
                    self._hot_valid_end[s_m] = orig_hot_valid_end[s_m]
                    self._tail_floor[s_m] = orig_tail_floor[s_m]
                    self._indexer_32b_slot_pos_ok[s_m] = orig_idx32_pos_ok[s_m]
                    pos_buf.slot_valid_end[s_m] = orig_pos_valid_end[s_m]
                    pos_buf.slot_restore_span[s_m] = orig_pos_restore_span[s_m]
                pos_buf.write_count = orig_pos_write_count
                if self._indexer_32b is not None:
                    for s_i, orig_nb in orig_idx32_blocks.items():
                        if self._indexer_32b.slot_n_blocks[s_i] > orig_nb:
                            try:
                                self._indexer_32b.rewind_slot(s_i, orig_nb)
                            except Exception:
                                pass
                if self._sparse is not None:
                    for pre_u, pre_d, pre_s in reversed(sparse_rb):
                        if pre_u or pre_d or pre_s:
                            try:
                                _rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
                                self._sync_sparse_banks()
                            except Exception:
                                pass
                    for s_m in eff_slots:
                        try:
                            self._sparse._slot_touched[s_m] = orig_slot_touched[s_m]
                        except Exception:
                            pass
            raise
        finally:
            for _pre_u, _pre_d, pre_s in sparse_rb:
                if pre_s:
                    _release_sparse_shared_pins(pre_s)

    def reset(
        self,
        *,
        left_padding=None,
        deferred_fence: bool = False,
        force_unmap: bool = False,
    ) -> None:
        """Reset all slots and re-arm transient BF16 prefill state for the next request."""
        self.reset_slots(
            tuple(range(self.b_slots)),
            left_padding=left_padding,
            deferred_fence=deferred_fence,
            force_unmap=force_unmap,
        )

    def reset_slots(
        self,
        slot_ids,
        *,
        left_padding=None,
        deferred_fence: bool = False,
        force_unmap: bool = False,
        _skip_sparse: bool = False,
    ):
        """Reset slot offsets and left padding in place (releasing sparse physical pages when active)."""
        slots = tuple(slot_ids)
        if not slots:
            return
        slots = _slot_ids(slots, len(slots), self.b_slots)
        if left_padding is None:
            pads = [0] * len(slots)
        elif isinstance(left_padding, int) and not isinstance(left_padding, bool):
            pads = [int(left_padding)] * len(slots)
        else:
            pads = list(left_padding)
            if len(pads) != len(slots):
                raise ValueError("left_padding must match slot_ids length")
        for p in pads:
            if isinstance(p, bool) or not isinstance(p, int) or not 0 <= p < self.cap:
                raise ValueError("invalid cache left padding")
        if self._sparse is not None and not _skip_sparse and not self._closed:
            self._sparse.reset_slots(
                slots, deferred_fence=deferred_fence, force_unmap=force_unmap
            )
        for s, p in zip(slots, pads):
            self.left_padding[s] = p
            self.offsets[s] = p
            self._tail_floor[s] = p
            self._sink_valid_len[s] = 0
            self._hot_valid_start[s] = p
            self._hot_valid_end[s] = p
            self._hot_sealed_end[s] = p
            self._pos_buf.invalidate_from(s, p)
        if 0 in slots:
            self.rope_offset_delta = 0
        if self._indexer_32b is not None:
            for s in slots:
                self._indexer_32b_slot_pos_ok[s] = (
                    True if self.indexer_mode == "rb2_112_32b" else (self.left_padding[s] == 0)
                )
            self._indexer_32b.reset_slots(slots)
        if self._transient_bf16_prefill_init and all(
            o <= p for o, p in zip(self.offsets, self.left_padding)
        ):
            self._transient_bf16_prefill = True

    def close(self) -> None:
        """Release owned placement-sparse virtual buffers and physical pages (idempotent)."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._sparse is not None:
                self._sparse.close()
        finally:
            if self._sparse is not None:
                self.k_buf = None
                self.v_buf = None
            for s in range(self.b_slots):
                p = self.left_padding[s]
                self.offsets[s] = p
                self._tail_floor[s] = p
                self._sink_valid_len[s] = 0
                self._hot_valid_start[s] = p
                self._hot_valid_end[s] = p
                self._hot_sealed_end[s] = p

    def __del__(self) -> None:
        try:
            if getattr(self, "_sparse", None) is not None and not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass

    def alias_prefix_from_slot(
        self,
        src_slot: int,
        dst_slot: int,
        n_tokens: int,
        *,
        deferred_fence: bool = False,
    ) -> int:
        """Zero-copy alias `src_slot`'s first `n_tokens` physical K/V pages onto `dst_slot` (CoW-safe)."""
        if self._sparse is None:
            raise RuntimeError("alias_prefix_from_slot requires a placement-sparse BatchQSAKVCache")
        if self._closed:
            raise RuntimeError("BatchQSAKVCache is closed")
        s_src = _slot_ids((src_slot,), 1, self.b_slots)[0]
        s_dst = _slot_ids((dst_slot,), 1, self.b_slots)[0]
        n_tok = int(n_tokens)
        if n_tok <= 0:
            return 0
        if self.left_padding[s_src] != 0 or self.left_padding[s_dst] != 0:
            raise ValueError("alias_prefix_from_slot requires unpadded source and destination slots")
        if n_tok > self.offsets[s_src]:
            raise ValueError(
                f"n_tokens={n_tok} exceeds live src_slot={s_src} offset={self.offsets[s_src]}"
            )
        if n_tok > self.cap:
            raise ValueError(f"n_tokens={n_tok} exceeds cache capacity {self.cap}")
        if (n_tok % self.compress_ratio) != 0:
            raise ValueError(
                f"n_tokens={n_tok} must be a multiple of compress_ratio={self.compress_ratio}"
            )
        if (n_tok % self._sparse.lcm_toks_per_page) != 0:
            raise ValueError(
                f"n_tokens={n_tok} must be a multiple of sparse_page_token_granularity="
                f"{self._sparse.lcm_toks_per_page} for zero-copy aliasing"
            )
        if self._hot_sealed_end[s_src] < self.offsets[s_src]:
            self._flush_hot_to_quant(s_src)
        if s_src == s_dst:
            if n_tok < self.offsets[s_src]:
                self.trim(self.offsets[s_src] - n_tok, slot_ids=(s_src,))
            self._sparse.unmap_trailing_pages(s_dst, n_tok, deferred_fence=deferred_fence)
            self._sync_sparse_banks()
            return n_tok
        aliased = self._sparse.alias_prefix_from_slot(
            s_src, s_dst, n_tok, deferred_fence=deferred_fence
        )
        self._sync_sparse_banks()
        if s_src != s_dst:
            complete = n_tok // self.compress_ratio
            if self._use_index_ring and self.index_tail_ring is not None:
                ring = self.index_tail_ring
                avail_start = max(0, self._tail_floor[s_src])
                if n_tok >= avail_start:
                    keep = min(n_tok, ring, n_tok - avail_start)
                    if keep > 0:
                        cols = mx.remainder(mx.arange(n_tok - keep, n_tok, dtype=mx.int32), ring)
                        self.index_keys[s_dst, cols] = self.index_keys[s_src, cols]
                    self._tail_floor[s_dst] = n_tok - keep
                else:
                    self._tail_floor[s_dst] = n_tok
            else:
                self.index_keys[s_dst, :n_tok] = self.index_keys[s_src, :n_tok]
                self._tail_floor[s_dst] = 0
            self._pos_buf.invalidate_from(s_dst, 0)
            self._pos_buf.data[s_dst, :n_tok] = self._pos_buf.data[s_src, :n_tok]
            self._pos_buf.slot_valid_end[s_dst] = n_tok
            self._pos_buf.slot_restore_span[s_dst] = None
            self._pos_buf.write_count += 1
            if complete > 0 and self.pooled_keys.shape[1] >= complete:
                self.pooled_keys[s_dst, :complete] = self.pooled_keys[s_src, :complete]
            if self._indexer_32b is not None:
                self._indexer_32b_slot_pos_ok[s_dst] = self._indexer_32b_slot_pos_ok[s_src]
                if self._indexer_32b.slot_n_blocks[s_src] >= complete:
                    idx32_snap = self._indexer_32b.snapshot_slot(s_src, complete)
                    self._indexer_32b.restore_slot(s_dst, idx32_snap)
                else:
                    self._indexer_32b.reset_slots((s_dst,))
            self._sink_valid_len[s_dst] = 0
            self._hot_valid_start[s_dst] = n_tok
            self._hot_valid_end[s_dst] = n_tok
            if self.has_bf16_window:
                n_sk = min(self._sink_valid_len[s_src], n_tok)
                if n_sk > 0 and self.k_sink_bf16 is not None and self.v_sink_bf16 is not None:
                    self.k_sink_bf16[s_dst, :n_sk] = self.k_sink_bf16[s_src, :n_sk]
                    self.v_sink_bf16[s_dst, :n_sk] = self.v_sink_bf16[s_src, :n_sk]
                    self._sink_valid_len[s_dst] = n_sk
                if self.k_hot_bf16 is not None and self.v_hot_bf16 is not None and self._hot_ring_cap > 0:
                    h_lo = max(n_sk, self._hot_valid_start[s_src])
                    h_hi = min(n_tok, self._hot_valid_end[s_src])
                    if h_hi > h_lo:
                        h_cols = mx.remainder(mx.arange(h_lo, h_hi, dtype=mx.int32), self._hot_ring_cap)
                        self.k_hot_bf16[s_dst, h_cols] = self.k_hot_bf16[s_src, h_cols]
                        self.v_hot_bf16[s_dst, h_cols] = self.v_hot_bf16[s_src, h_cols]
                        self._hot_valid_start[s_dst] = h_lo
                        self._hot_valid_end[s_dst] = h_hi
        self.offsets[s_dst] = n_tok
        self._hot_sealed_end[s_dst] = n_tok
        return aliased

    def export_prefix_pages(
        self, slot_id: int, start_tok: int, end_tok: int
    ) -> SparsePrefixPagesChunk:
        """Retain and export page-aligned `[start_tok, end_tok)` sparse K/V pages as an ephemeral chunk."""
        if self._sparse is None or self._sparse_pool is None:
            raise RuntimeError("export_prefix_pages requires a placement-sparse BatchQSAKVCache")
        if self._closed:
            raise RuntimeError("BatchQSAKVCache is closed")
        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        s0 = int(start_tok)
        s1 = int(end_tok)
        pad = self.left_padding[s]
        off = self.offsets[s]
        if s0 < pad or s1 <= s0 or s1 > off:
            raise ValueError(
                f"Prefix export range [{s0}, {s1}) outside live slot {s} range [{pad}, {off}]"
            )
        if self._hot_sealed_end[s] < self.offsets[s]:
            self._flush_hot_to_quant(s)
        plane_pages = self._sparse.export_prefix_pages(s, s0, s1)
        return SparsePrefixPagesChunk(
            self._sparse_pool,
            n_tokens=s1 - s0,
            layer_pages={i: pair for i, pair in enumerate(plane_pages)},
        )

    def attach_aliased_prefix_pages(
        self,
        slot_id: int,
        chunk: SparsePrefixPagesChunk,
        *,
        start_tok: int = 0,
        deferred_fence: bool = False,
    ) -> int:
        """Zero-copy map retained pages from a `SparsePrefixPagesChunk` into `slot_id` at `start_tok`."""
        if self._sparse is None or self._sparse_pool is None:
            raise RuntimeError(
                "attach_aliased_prefix_pages requires a placement-sparse BatchQSAKVCache"
            )
        if self._closed:
            raise RuntimeError("BatchQSAKVCache is closed")
        if not isinstance(chunk, SparsePrefixPagesChunk):
            raise TypeError(f"chunk must be a SparsePrefixPagesChunk; got {type(chunk).__name__}")
        if chunk.released:
            raise RuntimeError("Cannot attach a released SparsePrefixPagesChunk")
        if chunk.pool is not self._sparse_pool:
            raise ValueError("SparsePrefixPagesChunk belongs to a different SparseKvPagePool")
        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        s0 = int(start_tok)
        if s0 < 0 or s0 + int(chunk.n_tokens) > self.cap:
            raise ValueError(
                f"Aliased prefix range [{s0}, {s0 + int(chunk.n_tokens)}) "
                f"exceeds cache capacity {self.cap}"
            )
        n_planes = len(self._sparse.planes)
        if len(chunk.layer_pages) != n_planes or any(
            i not in chunk.layer_pages for i in range(n_planes)
        ):
            raise ValueError(
                f"SparsePrefixPagesChunk plane keys {sorted(chunk.layer_pages)} do not match "
                f"expected {list(range(n_planes))}"
            )
        ordered = [chunk.layer_pages[i] for i in range(n_planes)]
        mapped = self._sparse.map_aliased_pages(
            s, s0, ordered, deferred_fence=deferred_fence
        )
        self._sync_sparse_banks()
        return mapped

    def snapshot_slot(
        self,
        slot_id,
        *,
        stop=None,
        materialize=True,
        include_shared_prefix: bool = True,
    ) -> QSASnapshot:
        """Return a detached snapshot that may outlive the live cache."""
        return self._snapshot_slot(
            slot_id,
            stop=stop,
            materialize=materialize,
            borrow=False,
            include_shared_prefix=include_shared_prefix,
        )

    def _snapshot_slot(
        self,
        slot_id,
        *,
        stop,
        materialize: bool,
        borrow: bool,
        include_shared_prefix: bool = True,
    ) -> QSASnapshot:
        """Only a synchronous disk write may borrow views until the next cache mutation."""
        if self._closed:
            raise RuntimeError("BatchQSAKVCache is closed")
        def capture(arr: mx.array) -> mx.array:
            return arr if borrow else _detach_copy(arr)

        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        pad = self.left_padding[s]
        cur_end = self.offsets[s]
        end = cur_end if stop is None else int(stop)
        if end < pad or end > cur_end:
            raise ValueError(
                f"QSA snapshot stop={end} outside live slot range [{pad}, {cur_end}]"
            )
        n = end - pad
        complete = n // self.compress_ratio
        if self._hot_sealed_end[s] < cur_end:
            self._flush_hot_to_quant(s)
        if self._sparse is not None:
            self.apply_alias_fence()
            # Never borrow ephemeral MTLResourceStorageModePrivate sparse GPU views
            # (e.g. for PrefixDiskStore serialization or cross-slot reuse).
            k_snap = _map_bank(self.k_buf, lambda bank: _detach_copy(bank[s : s + 1, pad:end]))
            v_snap = _map_bank(self.v_buf, lambda bank: _detach_copy(bank[s : s + 1, pad:end]))
        else:
            k_snap = _map_bank(self.k_buf, lambda bank: capture(bank[s : s + 1, pad:end]))
            v_snap = _map_bank(self.v_buf, lambda bank: capture(bank[s : s + 1, pad:end]))
        if self._use_index_ring and self.index_tail_ring is not None:
            ring = self.index_tail_ring
            rem = n % self.compress_ratio
            avail_start = max(pad, self._tail_floor[s])
            if end >= avail_start:
                keep = min(n, ring, end - avail_start)
                if keep > 0:
                    cols = mx.remainder(mx.arange(end - keep, end, dtype=mx.int32), ring)
                    idx_snap = mx.contiguous(self.index_keys[s : s + 1, cols])
                else:
                    idx_snap = mx.zeros((1, 0, self.index_head_dim), dtype=self.dtype)
            elif rem == 0:
                idx_snap = mx.zeros((1, 0, self.index_head_dim), dtype=self.dtype)
            else:
                raise ValueError(
                    f"QSA snapshot stop={end} falls below retained index_tail_ring floor {avail_start} with unaligned tail"
                )
        else:
            idx_snap = capture(self.index_keys[s : s + 1, pad:end])
        pos_snap = capture(self._positions[s : s + 1, pad:end])
        idx32_snap: QSAIndexer32BSnapshot | None = None
        if (
            self._indexer_32b is not None
            and self._indexer_32b_slot_pos_ok[s]
            and (self.indexer_mode == "rb2_112_32b" or self.left_padding[s] == 0)
            and self._indexer_32b.slot_n_blocks[s] >= complete
            and self._shared_prefix is None
        ):
            idx32_snap = self._indexer_32b.snapshot_slot(s, complete)
        if self.pooled_keys.shape[1] == 0 and idx32_snap is not None:
            pool_snap = mx.zeros((1, 0, self.index_head_dim), dtype=self.dtype)
        else:
            pool_bank = self._ensure_pooled_bf16() if self.pooled_keys.shape[1] == 0 else self.pooled_keys
            pool_snap = capture(pool_bank[s : s + 1, :complete])

        k_sink_snap: mx.array | None = None
        v_sink_snap: mx.array | None = None
        k_hot_snap: mx.array | None = None
        v_hot_snap: mx.array | None = None
        hot_start_rel: int = 0
        if self.has_bf16_window:
            s_lens, h_starts, h_ends, _ = self._slot_bf16_window_bounds((s,), end=end)
            n_sk = s_lens[0]
            h_lo = h_starts[0]
            h_hi = h_ends[0]
            if n_sk > 0 and self.k_sink_bf16 is not None and self.v_sink_bf16 is not None:
                k_sink_snap = capture(self.k_sink_bf16[s : s + 1, :n_sk])
                v_sink_snap = capture(self.v_sink_bf16[s : s + 1, :n_sk])
            if h_hi > h_lo and self.k_hot_bf16 is not None and self.v_hot_bf16 is not None:
                h_cols = mx.remainder(mx.arange(h_lo, h_hi, dtype=mx.int32), self._hot_ring_cap)
                k_hot_snap = mx.contiguous(self.k_hot_bf16[s : s + 1, h_cols])
                v_hot_snap = mx.contiguous(self.v_hot_bf16[s : s + 1, h_cols])
                hot_start_rel = h_lo - pad

        sp = self._shared_prefix if include_shared_prefix else None
        if sp is not None and self.shared_prefix_len > 0:
            l_sys = self.shared_prefix_len
            if n == 0:
                k_snap = _map_bank(sp.k, _detach_copy)
                v_snap = _map_bank(sp.v, _detach_copy)
                idx_snap = _detach_copy(sp.index_keys)
                pos_snap = _detach_copy(sp.positions)
                pool_snap = _detach_copy(sp.pooled_keys)
                k_sink_snap = _detach_copy(sp.k_sink_bf16) if sp.k_sink_bf16 is not None else None
                v_sink_snap = _detach_copy(sp.v_sink_bf16) if sp.v_sink_bf16 is not None else None
                k_hot_snap = _detach_copy(sp.k_hot_bf16) if sp.k_hot_bf16 is not None else None
                v_hot_snap = _detach_copy(sp.v_hot_bf16) if sp.v_hot_bf16 is not None else None
                hot_start_rel = int(sp.hot_start_rel)
            else:
                k_snap = _concat_banks(sp.k, k_snap, axis=1)
                v_snap = _concat_banks(sp.v, v_snap, axis=1)
                sp_pos = sp.positions
                if sp_pos.ndim != pos_snap.ndim:
                    if sp_pos.ndim == 2:
                        sp_pos = mx.broadcast_to(sp_pos[..., None], (*sp_pos.shape, 3))
                    else:
                        pos_snap = mx.broadcast_to(pos_snap[..., None], (*pos_snap.shape, 3))
                pos_snap = mx.concatenate([sp_pos, pos_snap], axis=1)
                idx_snap = mx.concatenate([sp.index_keys, idx_snap], axis=1)
                if self._use_index_ring and self.index_tail_ring is not None and int(idx_snap.shape[1]) > self.index_tail_ring:
                    idx_snap = mx.contiguous(idx_snap[:, -self.index_tail_ring :])
                if int(sp.pooled_keys.shape[1]) == l_sys // self.compress_ratio and l_sys % self.compress_ratio == 0:
                    pool_snap = mx.concatenate([sp.pooled_keys, pool_snap], axis=1)
                else:
                    pool_snap = mx.zeros((1, 0, self.index_head_dim), dtype=self.dtype)
                # Merge sink window: shared prefix sinks + optional local sinks if l_sys < n_sinks
                sk_k_parts = [a for a in (sp.k_sink_bf16, k_sink_snap) if a is not None and int(a.shape[1]) > 0]
                sk_v_parts = [a for a in (sp.v_sink_bf16, v_sink_snap) if a is not None and int(a.shape[1]) > 0]
                if sk_k_parts:
                    k_sink_snap = mx.contiguous(
                        (sk_k_parts[0] if len(sk_k_parts) == 1 else mx.concatenate(sk_k_parts, axis=1))[:, : self.n_sinks]
                    )
                    v_sink_snap = mx.contiguous(
                        (sk_v_parts[0] if len(sk_v_parts) == 1 else mx.concatenate(sk_v_parts, axis=1))[:, : self.n_sinks]
                    )
                # Merge hot window: prefer local hot tail, prepend contiguous prefix hot if total < n_hot
                if k_hot_snap is not None and v_hot_snap is not None and int(k_hot_snap.shape[1]) > 0:
                    n_loc_h = int(k_hot_snap.shape[1])
                    abs_loc_lo = l_sys + hot_start_rel
                    if (
                        n_loc_h < self.n_hot
                        and sp.k_hot_bf16 is not None
                        and sp.v_hot_bf16 is not None
                        and int(sp.k_hot_bf16.shape[1]) > 0
                        and int(sp.hot_start_rel) + int(sp.k_hot_bf16.shape[1]) == abs_loc_lo
                    ):
                        take_pre = min(int(sp.k_hot_bf16.shape[1]), self.n_hot - n_loc_h)
                        k_hot_snap = mx.concatenate([sp.k_hot_bf16[:, -take_pre:], k_hot_snap], axis=1)
                        v_hot_snap = mx.concatenate([sp.v_hot_bf16[:, -take_pre:], v_hot_snap], axis=1)
                        hot_start_rel = abs_loc_lo - take_pre
                    else:
                        hot_start_rel = abs_loc_lo
                elif sp.k_hot_bf16 is not None and sp.v_hot_bf16 is not None and int(sp.k_hot_bf16.shape[1]) > 0:
                    k_hot_snap = _detach_copy(sp.k_hot_bf16)
                    v_hot_snap = _detach_copy(sp.v_hot_bf16)
                    hot_start_rel = int(sp.hot_start_rel)

        snap = QSASnapshot(
            k=k_snap,
            v=v_snap,
            index_keys=idx_snap,
            positions=pos_snap,
            pooled_keys=pool_snap,
            kv_mode=self.kv_mode,
            group_size=self.group_size,
            compress_ratio=self.compress_ratio,
            indexer_32b=idx32_snap,
            k_sink_bf16=k_sink_snap,
            v_sink_bf16=v_sink_snap,
            k_hot_bf16=k_hot_snap,
            v_hot_bf16=v_hot_snap,
            hot_start_rel=hot_start_rel,
        )
        if materialize:
            mx.eval(*snap.arrays())  # guard: allow-eval
        return snap

    def restore_slot(
        self,
        slot_id,
        snapshot: QSASnapshot,
        *,
        indexer=None,
        already_mapped: bool = False,
        _preserve_shared_sparse: bool = False,
        _quant_end: int | None = None,
        _atomic_rollback: bool = True,
        _defer_trailing_unmap: bool = False,
    ) -> None:
        """Validate and restore a detached `QSASnapshot` into `slot_id` without touching peers."""
        if self._closed:
            raise RuntimeError("BatchQSAKVCache is closed")
        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        if not isinstance(snapshot, QSASnapshot):
            raise TypeError("snapshot must be a QSASnapshot")
        if (
            snapshot.kv_mode != self.kv_mode
            or snapshot.group_size != self.group_size
            or snapshot.compress_ratio != self.compress_ratio
        ):
            raise ValueError("QSA snapshot format does not match target cache")
        if not isinstance(snapshot.positions, mx.array) or snapshot.positions.ndim not in (2, 3):
            raise ValueError("QSA snapshot index/position/pool layout mismatch")
        n = int(snapshot.positions.shape[1])
        pad = self.left_padding[s]
        if pad + n > self.cap:
            raise ValueError("QSA snapshot exceeds slot capacity")
        complete = n // self.compress_ratio
        rem = n % self.compress_ratio
        k_tail = int(snapshot.index_keys.shape[1]) if snapshot.index_keys.ndim == 3 else -1
        compact_32b_snap = (
            snapshot.indexer_32b is not None
            and snapshot.indexer_32b.n_blocks == complete
            and snapshot.pooled_keys.shape == (1, 0, self.index_head_dim)
            and snapshot.pooled_keys.dtype == self.dtype
        )
        if (
            snapshot.index_keys.ndim != 3
            or snapshot.index_keys.shape[0] != 1
            or snapshot.index_keys.shape[2] != self.index_head_dim
            or k_tail < rem
            or k_tail > n
            or snapshot.index_keys.dtype != self.dtype
            or snapshot.positions.shape not in ((1, n), (1, n, 3))
            or snapshot.positions.dtype != mx.int32
            or (
                not compact_32b_snap
                and (
                    snapshot.pooled_keys.shape != (1, complete, self.index_head_dim)
                    or snapshot.pooled_keys.dtype != self.dtype
                )
            )
        ):
            raise ValueError("QSA snapshot index/position/pool layout mismatch")
        if self.kv_mode != "bf16":
            if (
                not isinstance(snapshot.k, tuple)
                or not isinstance(snapshot.v, tuple)
                or len(snapshot.k) != 3
                or len(snapshot.v) != 3
            ):
                raise ValueError(f"{self.kv_mode} QSA snapshot must contain packed 3-tuples")
            for target_bank, src_bank in ((self.k_buf, snapshot.k), (self.v_buf, snapshot.v)):
                for target, part in zip(target_bank, src_bank):
                    if part.shape != (1, n, *target.shape[2:]) or part.dtype != target.dtype:
                        raise ValueError(f"{self.kv_mode} QSA snapshot tensor shape/dtype mismatch")
        else:
            if isinstance(snapshot.k, tuple) or isinstance(snapshot.v, tuple):
                raise ValueError("BF16 QSA cache cannot restore packed quantized snapshot")
            want_kv = (1, n, self.n_kv_heads, self.head_dim)
            if (
                snapshot.k.shape != want_kv
                or snapshot.v.shape != want_kv
                or snapshot.k.dtype != self.dtype
                or snapshot.v.dtype != self.dtype
            ):
                raise ValueError("BF16 QSA snapshot K/V shape/dtype mismatch")
        if indexer is not None:
            if self._indexer is not None and self._indexer is not indexer and any(
                o > p for i, (o, p) in enumerate(zip(self.offsets, self.left_padding)) if i != s
            ):
                raise ValueError("the same indexer must be used for a live cache")
        if not (_atomic_rollback and not _preserve_shared_sparse):
            self._restore_slot_body(
                s,
                pad,
                n,
                complete,
                compact_32b_snap,
                k_tail,
                snapshot,
                indexer=indexer,
                already_mapped=already_mapped,
                _preserve_shared_sparse=_preserve_shared_sparse,
                _quant_end=_quant_end,
                _defer_trailing_unmap=_defer_trailing_unmap,
                _prev_offset=int(self.offsets[s]),
            )
            return

        # Standalone atomic `BaseException` rollback (`fs-v4ip` Part A): preserve slot state
        # and roll back newly mapped sparse pages if `_indexer_32b` or any later step OOMs,
        # while keeping the O(1) warm pre-mapped restore path at 0 `pool._lock` calls.
        prev_off = int(self.offsets[s])
        prev_hse = int(self._hot_sealed_end[s])
        prev_hvs = int(self._hot_valid_start[s])
        prev_indexer = self._indexer
        prev_rope = int(self.rope_offset_delta)
        prev_touched = bool(self._sparse._slot_touched[s]) if self._sparse is not None else None
        prev_idx32_pos_ok = bool(self._indexer_32b_slot_pos_ok[s])
        prev_transient = bool(self._transient_bf16_prefill)
        sparse_rb: list[tuple[list[Any], list[Any], list[Any]]] = []
        rb_pins_released = False
        prev_snap: QSASnapshot | None = None
        body_started = False
        try:
            if self._sparse is not None:
                if n == 0:
                    min_tok = pad
                    max_tok = prev_off
                    for plane in self._sparse.planes:
                        with plane.pool._lock:
                            if plane._closed or plane.pool.closed:
                                continue
                            k_row = plane._slot_k_pages[s]
                            v_row = plane._slot_v_pages[s]
                            tpp = plane.toks_per_page
                            ppg = plane._pages_per_group
                            for lp in range(plane.pages_per_slot):
                                if k_row[lp] is not None or (
                                    not plane.single_buffer and v_row[lp] is not None
                                ):
                                    tok_lo = (lp // ppg) * tpp
                                    tok_hi = min(self.cap, tok_lo + tpp)
                                    if tok_lo < min_tok:
                                        min_tok = tok_lo
                                    if tok_hi > max_tok:
                                        max_tok = tok_hi
                    snap_span = max(0, max_tok - min_tok)
                    if snap_span > 0:
                        sparse_rb.append(
                            _snapshot_sparse_targets(
                                self._sparse.planes,
                                (s,),
                                (min_tok,),
                                snap_span,
                                pin_shared=True,
                            )
                        )
                elif prev_off > pad and prev_hse < prev_off:
                    # `snapshot_slot` below flushes deferred hot-ring tokens `[prev_hse, prev_off)`;
                    # snapshot those targets so OOM rolls back any pages mapped during that flush.
                    flush_lo = max(prev_hse, prev_hvs)
                    if prev_off > flush_lo:
                        sparse_rb.append(
                            _snapshot_sparse_targets(
                                self._sparse.planes,
                                (s,),
                                (flush_lo,),
                                prev_off - flush_lo,
                                pin_shared=True,
                            )
                        )
            prev_snap = (
                self.snapshot_slot(s, materialize=True, include_shared_prefix=False)
                if prev_off > pad
                else None
            )
            body_started = True
            self._restore_slot_body(
                s,
                pad,
                n,
                complete,
                compact_32b_snap,
                k_tail,
                snapshot,
                indexer=indexer,
                already_mapped=already_mapped,
                _preserve_shared_sparse=False,
                _quant_end=_quant_end,
                _defer_trailing_unmap=_defer_trailing_unmap,
                _out_rollback=sparse_rb,
                _prev_offset=prev_off,
            )
        except BaseException:
            for pre_u, pre_d, pre_s in reversed(sparse_rb):
                if pre_u or pre_d or pre_s:
                    try:
                        _rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
                    except Exception:
                        pass
            if sparse_rb and not rb_pins_released:
                rb_pins_released = True
                for _pu, _pd, pre_s in sparse_rb:
                    if pre_s:
                        _release_sparse_shared_pins(pre_s)
            if self._sparse is not None:
                try:
                    self._sparse.apply_alias_fence_if_needed()
                    self._sync_sparse_banks()
                except Exception:
                    pass
            try:
                self._hot_sealed_end[s] = prev_hse
            except Exception:
                pass
            if self._sparse is not None and prev_touched is not None:
                try:
                    self._sparse._slot_touched[s] = prev_touched
                except Exception:
                    pass
            if body_started:
                try:
                    if prev_snap is None:
                        self.reset_slots(
                            (s,),
                            left_padding=(pad,),
                            _skip_sparse=(self._sparse is not None),
                        )
                    else:
                        prev_n = int(prev_snap.positions.shape[1])
                        prev_comp = prev_n // self.compress_ratio
                        prev_k_tail = (
                            int(prev_snap.index_keys.shape[1])
                            if prev_snap.index_keys.ndim == 3
                            else 0
                        )
                        prev_compact_32b = (
                            prev_snap.indexer_32b is not None
                            and prev_snap.indexer_32b.n_blocks == prev_comp
                            and prev_snap.pooled_keys.shape == (1, 0, self.index_head_dim)
                            and prev_snap.pooled_keys.dtype == self.dtype
                        )
                        q_end = (
                            prev_hse
                            if (
                                self._sparse is not None
                                and self.has_bf16_window
                                and self.kv_mode != "bf16"
                                and prev_hvs <= prev_hse < prev_off
                            )
                            else None
                        )
                        self._restore_slot_body(
                            s,
                            pad,
                            prev_n,
                            prev_comp,
                            prev_compact_32b,
                            prev_k_tail,
                            prev_snap,
                            indexer=prev_indexer,
                            already_mapped=True,
                            _preserve_shared_sparse=True,
                            _quant_end=q_end,
                            _defer_trailing_unmap=True,
                            _prev_offset=prev_off,
                        )
                    self._indexer = prev_indexer
                    self.rope_offset_delta = prev_rope
                    self._indexer_32b_slot_pos_ok[s] = prev_idx32_pos_ok
                    self._transient_bf16_prefill = prev_transient
                    if self._sparse is not None and prev_touched is not None:
                        self._sparse._slot_touched[s] = prev_touched
                    self._pos_restore_gen[s] = self._pos_buf.slot_restore_gen[s]
                except Exception:
                    pass
            raise
        finally:
            if sparse_rb and not rb_pins_released:
                rb_pins_released = True
                for _pu, _pd, pre_s in sparse_rb:
                    if pre_s:
                        _release_sparse_shared_pins(pre_s)

    def _restore_slot_body(
        self,
        s: int,
        pad: int,
        n: int,
        complete: int,
        compact_32b_snap: bool,
        k_tail: int,
        snapshot: QSASnapshot,
        *,
        indexer=None,
        already_mapped: bool = False,
        _preserve_shared_sparse: bool = False,
        _quant_end: int | None = None,
        _defer_trailing_unmap: bool = False,
        _out_rollback: list[Any] | None = None,
        _prev_offset: int = 0,
    ) -> None:
        if self._sparse is not None:
            if self._closed:
                raise RuntimeError("BatchQSAKVCache is closed")
            if n > 0:
                if not already_mapped and not _preserve_shared_sparse:
                    self._ensure_sparse_mapped_and_sync(
                        (int(s),),
                        (int(pad),),
                        int(n),
                        _out_rollback=_out_rollback,
                    )
            elif not _preserve_shared_sparse:
                self._sparse.reset_slots((s,))
        if indexer is not None:
            self._indexer = indexer
        q_write_n = n
        if (
            _preserve_shared_sparse
            and _quant_end is not None
            and self.has_bf16_window
            and self.kv_mode != "bf16"
        ):
            q_write_n = max(0, min(n, int(_quant_end) - pad))
        wrote_restored_pos = False
        if n > 0:
            if self._sparse is not None:
                k_parts = snapshot.k if self.kv_mode != "bf16" else (snapshot.k,)
                v_parts = snapshot.v if self.kv_mode != "bf16" else (snapshot.v,)
                if _preserve_shared_sparse:
                    if q_write_n > 0:
                        if q_write_n < n:
                            k_parts = tuple(part[:, :q_write_n] for part in k_parts)
                            v_parts = tuple(part[:, :q_write_n] for part in v_parts)
                        self._sparse.write_pair_prefill_private_only(s, pad, k_parts, v_parts)
                else:
                    self._sparse.write_pair_prefill(
                        (s,), pad, k_parts, v_parts, already_mapped=True
                    )
                self._sync_sparse_banks()
            else:
                sl = slice(pad, pad + n)
                if self.kv_mode != "bf16":
                    for target, part in zip(self.k_buf, snapshot.k):
                        target[s, sl] = part[0]
                    for target, part in zip(self.v_buf, snapshot.v):
                        target[s, sl] = part[0]
                else:
                    self.k_buf[s, sl] = snapshot.k[0]
                    self.v_buf[s, sl] = snapshot.v[0]
            if self._use_index_ring and self.index_tail_ring is not None:
                ring = self.index_tail_ring
                keep = min(k_tail, ring)
                if keep > 0:
                    dst_cols = mx.remainder(
                        mx.arange(pad + n - keep, pad + n, dtype=mx.int32), ring
                    )
                    self.index_keys[s, dst_cols] = snapshot.index_keys[0, k_tail - keep : k_tail]
                self._tail_floor[s] = pad + n - keep
            else:
                if k_tail > 0:
                    self.index_keys[s, pad + n - k_tail : pad + n] = snapshot.index_keys[0]
                self._tail_floor[s] = pad + n - k_tail
            wrote_restored_pos = self._write_restored_positions(s, pad, pad + n, snapshot.positions[0])
            if complete > 0 and (self.pooled_keys.shape[1] > 0 or self._transient_bf16_prefill):
                if snapshot.pooled_keys.shape[1] == complete:
                    self._ensure_transient_pooled_bf16_allocated()
                    if self.pooled_keys.shape[1] > 0:
                        self.pooled_keys[s, :complete] = snapshot.pooled_keys[0]
                elif (
                    compact_32b_snap
                    and self._drop_pooled_bf16
                    and self._shared_prefix is None
                    and self._indexer_32b is not None
                    and snapshot.indexer_32b is not None
                    and snapshot.indexer_32b.mode == self.indexer_mode
                    and snapshot.indexer_32b.compress_ratio == self.compress_ratio
                    and (self.indexer_mode == "rb2_112_32b" or pad == 0)
                    and (self.b_slots == 1 or int(snapshot.indexer_32b.seed) == self._indexer_32b.seed)
                ):
                    if (
                        self._transient_bf16_prefill_init
                        and not snapshot.indexer_32b.calibrated
                        and snapshot.indexer_32b.staged_k is not None
                        and int(snapshot.indexer_32b.staged_k.shape[0]) == complete
                    ):
                        self._transient_bf16_prefill = True
                        self._ensure_transient_pooled_bf16_allocated()
                        if self.pooled_keys.shape[1] > 0:
                            self.pooled_keys[s, :complete] = snapshot.indexer_32b.staged_k.astype(
                                self.dtype
                            )
                    else:
                        self._indexer_32b_slot_pos_ok[s] = True
                        self.release_prefill_pooled_bf16()
                else:
                    self.offsets[s] = pad + n
                    self.pooled_keys = mx.zeros((self.b_slots, 0, self.index_head_dim), dtype=self.dtype)
                    self._ensure_pooled_bf16(self._indexer)
        # Restore BF16 Sink8+Hot32 window state cleanly (or invalidate if legacy snapshot lacked window)
        if n == 0:
            self._pos_buf.invalidate_from(s, pad)
        self._sink_valid_len[s] = 0
        self._hot_valid_start[s] = pad + n
        self._hot_valid_end[s] = pad + n
        if self.has_bf16_window and n > 0:
            if (
                self.k_sink_bf16 is not None
                and self.v_sink_bf16 is not None
                and snapshot.k_sink_bf16 is not None
                and snapshot.v_sink_bf16 is not None
            ):
                n_sk = min(int(snapshot.k_sink_bf16.shape[1]), self._effective_local_n_sinks(), n)
                if n_sk > 0:
                    self.k_sink_bf16[s, :n_sk] = snapshot.k_sink_bf16[0, :n_sk].astype(self.dtype)
                    self.v_sink_bf16[s, :n_sk] = snapshot.v_sink_bf16[0, :n_sk].astype(self.dtype)
                    self._sink_valid_len[s] = n_sk
            if (
                self.k_hot_bf16 is not None
                and self.v_hot_bf16 is not None
                and self.n_hot > 0
                and self._hot_ring_cap > 0
                and snapshot.k_hot_bf16 is not None
                and snapshot.v_hot_bf16 is not None
            ):
                h_src = int(snapshot.k_hot_bf16.shape[1])
                keep = min(h_src, self.n_hot)
                if keep > 0:
                    src_off = h_src - keep
                    rel_lo = max(0, int(snapshot.hot_start_rel) + src_off)
                    rel_hi = min(n, rel_lo + keep)
                    eff_keep = rel_hi - rel_lo
                    if eff_keep > 0:
                        dst_lo = pad + rel_lo
                        dst_hi = pad + rel_hi
                        dst_cols = mx.remainder(
                            mx.arange(dst_lo, dst_hi, dtype=mx.int32), self._hot_ring_cap
                        )
                        self.k_hot_bf16[s, dst_cols] = snapshot.k_hot_bf16[0, src_off : src_off + eff_keep].astype(self.dtype)
                        self.v_hot_bf16[s, dst_cols] = snapshot.v_hot_bf16[0, src_off : src_off + eff_keep].astype(self.dtype)
                        self._hot_valid_start[s] = dst_lo
                        self._hot_valid_end[s] = dst_hi
        self.offsets[s] = pad + n
        self._hot_sealed_end[s] = pad + q_write_n
        if self._indexer_32b is not None:
            slot_pad_ok = True if self.indexer_mode == "rb2_112_32b" else (pad == 0)
            self._indexer_32b_slot_pos_ok[s] = slot_pad_ok
            try:
                if (
                    snapshot.indexer_32b is not None
                    and snapshot.indexer_32b.mode == self.indexer_mode
                    and snapshot.indexer_32b.compress_ratio == self.compress_ratio
                    and slot_pad_ok
                    and (self.b_slots == 1 or int(snapshot.indexer_32b.seed) == self._indexer_32b.seed)
                ):
                    self._indexer_32b.restore_slot(s, snapshot.indexer_32b)
                else:
                    self._indexer_32b.reset_slots((s,))
                    if complete > 0 and slot_pad_ok:
                        pool_src = (
                            snapshot.pooled_keys[0]
                            if snapshot.pooled_keys.shape[1] == complete
                            else self._ensure_pooled_bf16(self._indexer)[s, :complete]
                        )
                        self._indexer_32b.append_slots_blocks(((s, pool_src),))
            except Exception:
                if not _preserve_shared_sparse:
                    raise
        if n > 0:
            self._commit_restored_positions(s, pad, pad + n, wrote=wrote_restored_pos)
        if (
            self._sparse is not None
            and not _preserve_shared_sparse
            and not _defer_trailing_unmap
            and n > 0
            and _prev_offset > pad + n
        ):
            freed = _unmap_sparse_trailing_pages(
                self._sparse.planes, pad + n, slot_ids=(s,)
            )
            if freed > 0:
                self._sync_sparse_banks()

    def extract_b1_cache(self, slot_id, capacity, *, indexer=None) -> "QSAKVCache":
        """Copy one slot's valid QSA history (+ shared prefix if attached) into an unpadded `B=1` `QSAKVCache`."""
        s = _slot_ids((slot_id,), 1, self.b_slots)[0]
        pad = self.left_padding[s]
        cur_end = self.offsets[s]
        n = max(cur_end - pad, 0)
        tot_n = self.shared_prefix_len + n
        eff_cap = max(int(capacity), tot_n, 1)
        preserve_32b = self.indexer_mode != "bf16"
        out = QSAKVCache(
            eff_cap,
            self.n_kv_heads,
            self.head_dim,
            self.index_head_dim,
            compress_ratio=self.compress_ratio,
            dtype=self.dtype,
            kv_mode=self.kv_mode,
            group_size=self.group_size,
            indexer_mode=self.indexer_mode if preserve_32b else "bf16",
            indexer_jensen_beta=self.indexer_jensen_beta if preserve_32b else None,
            bf16_window=self.has_bf16_window,
            n_sinks=self.n_sinks,
            n_hot=self.n_hot,
            layer_idx=self.layer_idx,
            indexer_seed=self.indexer_seed if preserve_32b else None,
            transient_bf16_prefill=bool(self._transient_bf16_prefill) if preserve_32b else False,
            mrope=self.mrope,
            sparse_pool=None,
        )
        eff_indexer = self._indexer if indexer is None else indexer
        if tot_n > 0:
            snap = self.snapshot_slot(s, stop=cur_end, materialize=False)
            out.restore_slot(0, snap, indexer=eff_indexer)
        else:
            out._indexer = eff_indexer
        return out

    def append_b1(self, keys, values, index_keys, indexer, *, already_mapped: bool = False):
        """Single unpadded slot (`bf16`, `q8`, or `q4_quarot`) with sequential (or M-RoPE shifted) positions."""
        if self._closed:
            raise RuntimeError("BatchQSAKVCache is closed")
        pos = self.offsets[0]
        if pos >= self.cap:
            raise ValueError("QSA KV capacity exceeded")
        if self._indexer is not indexer and pos:
            raise ValueError("the same indexer must be used for a live cache")
        defer_quant = (
            self.has_bf16_window
            and self.kv_mode != "bf16"
            and self.n_hot > 0
            and pos >= self.left_padding[0] + self._effective_local_n_sinks()
        )
        orig_indexer = self._indexer
        orig_hot_sealed_end = self._hot_sealed_end[0]
        orig_sink_valid_len = self._sink_valid_len[0]
        orig_hot_valid_start = self._hot_valid_start[0]
        orig_hot_valid_end = self._hot_valid_end[0]
        orig_tail_floor = self._tail_floor[0]
        orig_indexer_32b_pos_ok = self._indexer_32b_pos_ok
        orig_slot_touched = bool(self._sparse._slot_touched[0]) if self._sparse is not None else False
        pre_u: list[Any] = []
        pre_d: list[Any] = []
        pre_s: list[Any] = []
        map_span: tuple[int, int] | None = None
        if self._sparse is not None:
            if defer_quant:
                if pos - orig_hot_sealed_end >= self.n_hot:
                    seal_lo = max(orig_hot_sealed_end, orig_hot_valid_start)
                    if pos > seal_lo:
                        map_span = (int(seal_lo), int(pos - seal_lo))
            elif not already_mapped:
                map_span = (int(pos), 1)
            if map_span is not None and not _planes_all_hit_writable_window(
                self._sparse.planes, (0,), (map_span[0],), map_span[1]
            ):
                pre_u, pre_d, pre_s = _snapshot_sparse_targets(
                    self._sparse.planes, (0,), (map_span[0],), map_span[1], pin_shared=True
                )
        prev_hot_col: int | None = None
        prev_hot_k: mx.array | None = None
        prev_hot_v: mx.array | None = None
        prev_idx_col: int | None = None
        prev_idx_k: mx.array | None = None
        try:
            if self._sparse is not None and map_span is not None:
                # Pre-map required sparse pages BEFORE mutating indexer, hot ring, or offsets.
                self._ensure_sparse_mapped_and_sync((0,), (map_span[0],), map_span[1])
            self._indexer = indexer
            rot_pos = pos + self.shared_prefix_len + int(self.rope_offset_delta)
            if self.use_quarot:
                k_in, v_in = self._rotate_kv_pair(keys, values)
                already_rot = True
            else:
                k_in, v_in = keys, values
                already_rot = False
            if (
                self.has_bf16_window
                and self._hot_ring_cap > 0
                and self.k_hot_bf16 is not None
                and self.v_hot_bf16 is not None
                and orig_hot_valid_end > orig_hot_valid_start
                and pos - orig_hot_valid_start >= self._hot_ring_cap
            ):
                # Lazy pre-write snapshot before ring wrap overwrites a live hot-window slot (0 eval/sync on happy path).
                prev_hot_col = pos % self._hot_ring_cap
                prev_hot_k = self.k_hot_bf16[0, prev_hot_col : prev_hot_col + 1]
                prev_hot_v = self.v_hot_bf16[0, prev_hot_col : prev_hot_col + 1]
            if defer_quant:
                if pos - self._hot_sealed_end[0] >= self.n_hot:
                    self._flush_hot_to_quant(0, already_mapped=(self._sparse is not None))
                self._write_bf16_window((0,), (pos,), (1,), k_in, v_in, already_rotated=already_rot)
            else:
                if self._sparse is not None:
                    k_parts, v_parts = self._pack_kv_pair(
                        k_in, v_in, already_rotated=already_rot
                    )
                    self._sparse.write_pair_decode(
                        (0,), (pos,), k_parts, v_parts, already_mapped=True
                    )
                    self._sync_sparse_banks()
                else:
                    self._write_kv(self.k_buf, (0, slice(pos, pos + 1)), k_in[0], already_rotated=already_rot)
                    self._write_kv(self.v_buf, (0, slice(pos, pos + 1)), v_in[0], already_rotated=already_rot)
                if self.has_bf16_window:
                    self._write_bf16_window((0,), (pos,), (1,), k_in, v_in, already_rotated=already_rot)
            if self._use_index_ring and self.index_tail_ring is not None:
                ring = self.index_tail_ring
                rpos = pos % ring
                if self.index_keys is not None and pos - ring >= orig_tail_floor:
                    prev_idx_col = rpos
                    prev_idx_k = self.index_keys[0, rpos : rpos + 1]
                self.index_keys[0, rpos : rpos + 1] = index_keys[0].astype(self.dtype)
            else:
                self.index_keys[0, pos : pos + 1] = index_keys[0].astype(self.dtype)
            end = pos + 1
            pos_buf = self._pos_buf
            wrote_pos = end > pos_buf.slot_valid_end[0]
            if wrote_pos:
                pos_buf.data[0, pos:end] = rot_pos
            ratio = self.compress_ratio
            if end % ratio == 0:
                start = end - ratio
                blk_idx = start // ratio
                if self._use_index_ring and self.index_tail_ring is not None:
                    # Since ring % ratio == 0 and start % ratio == 0, [rstart : rstart + ratio] never wraps!
                    rstart = start % self.index_tail_ring
                    raw = self.index_keys[:, rstart : rstart + ratio]
                else:
                    raw = self.index_keys[:, start:end]
                if self.rope_offset_delta == 0 and self.shared_prefix_len == 0:
                    pos_blk = mx.array([[start]], dtype=mx.int32)
                else:
                    pos_blk = self._read_rotary_positions(slice(0, 1), start)
                    if self.indexer_mode == "composed_jensen_32b":
                        self._indexer_32b_pos_ok = False
                pooled_blk = indexer.pool(raw, pos_blk)
                self._ensure_transient_pooled_bf16_allocated()
                if self.pooled_keys.shape[1] > 0:
                    self.pooled_keys[:, blk_idx : blk_idx + 1] = pooled_blk
                if self._indexer_32b is not None:
                    if blk_idx < self._indexer_32b.n_blocks:
                        self._indexer_32b.rewind_to(blk_idx)
                    if blk_idx == self._indexer_32b.n_blocks:
                        self._indexer_32b.append_blocks(pooled_blk[0])
                    else:
                        self._indexer_32b_pos_ok = False
            if self._use_index_ring and self.index_tail_ring is not None:
                self._tail_floor[0] = max(
                    self._tail_floor[0], self.left_padding[0], end - self.index_tail_ring
                )
            if not defer_quant:
                self._hot_sealed_end[0] = end
            self.offsets[0] = end
            if wrote_pos:
                if end > pos_buf.slot_valid_end[0]:
                    pos_buf.slot_valid_end[0] = end
                pos_buf.slot_restore_span[0] = None
                pos_buf.write_count += 1
        except BaseException:
            try:
                if (
                    prev_hot_col is not None
                    and prev_hot_k is not None
                    and prev_hot_v is not None
                    and self.k_hot_bf16 is not None
                    and self.v_hot_bf16 is not None
                ):
                    self.k_hot_bf16[0, prev_hot_col : prev_hot_col + 1] = prev_hot_k
                    self.v_hot_bf16[0, prev_hot_col : prev_hot_col + 1] = prev_hot_v
                if (
                    prev_idx_col is not None
                    and prev_idx_k is not None
                    and self.index_keys is not None
                ):
                    self.index_keys[0, prev_idx_col : prev_idx_col + 1] = prev_idx_k
            finally:
                self._indexer = orig_indexer
                self._hot_sealed_end[0] = orig_hot_sealed_end
                self._sink_valid_len[0] = orig_sink_valid_len
                self._hot_valid_start[0] = orig_hot_valid_start
                self._hot_valid_end[0] = orig_hot_valid_end
                self._tail_floor[0] = orig_tail_floor
                self._indexer_32b_pos_ok = orig_indexer_32b_pos_ok
                if self._sparse is not None:
                    if pre_u or pre_d or pre_s:
                        try:
                            _rollback_sparse_targets(pre_u, pre_d, pre_shared=pre_s)
                            self._sync_sparse_banks()
                        except Exception:
                            pass
                    try:
                        self._sparse._slot_touched[0] = orig_slot_touched
                    except Exception:
                        pass
            raise
        finally:
            if pre_s:
                _release_sparse_shared_pins(pre_s)

    def trim(self, n, *, slot_ids=None, strict_hot_window: bool = False):
        """Roll back up to n physical columns per chosen slot, without copying banks."""
        if not isinstance(n, int) or n < 0:
            raise ValueError("trim needs a nonnegative integer")
        slots = tuple(range(self.b_slots)) if slot_ids is None else tuple(slot_ids)
        _slot_ids(slots, len(slots), self.b_slots)
        if self._use_index_ring:
            for s in slots:
                new_off = self.offsets[s] - min(n, self.offsets[s])
                p = self.left_padding[s]
                rem = max(new_off - p, 0) % self.compress_ratio
                if rem != 0 and (new_off - rem) < self._tail_floor[s]:
                    raise ValueError(
                        f"trim({n}) on slot {s} rolls below retained index_tail_ring floor "
                        f"{self._tail_floor[s]} (target={new_off})"
                    )
        if (
            strict_hot_window
            and self.has_bf16_window
            and self.n_hot > 0
            and self.k_hot_bf16 is not None
            and self.v_hot_bf16 is not None
        ):
            has_sk = self.k_sink_bf16 is not None and self.v_sink_bf16 is not None and self.n_sinks > 0
            for s in slots:
                new_off = self.offsets[s] - min(n, self.offsets[s])
                p = self.left_padding[s]
                eff_sk = min(self._sink_valid_len[s], max(new_off - p, 0)) if has_sk else 0
                want_lo = max(p + eff_sk, new_off - self.n_hot)
                if new_off > want_lo and want_lo < self._hot_valid_start[s]:
                    raise ValueError(
                        f"trim({n}) on slot {s} rolls below retained BF16 hot ring floor "
                        f"{self._hot_valid_start[s]} (need {want_lo}, target={new_off})"
                    )
        taken = []
        for s in slots:
            k = min(n, self.offsets[s])
            self.offsets[s] -= k
            new_off = self.offsets[s]
            p = self.left_padding[s]
            if new_off <= p:
                self._tail_floor[s] = p
            self._sink_valid_len[s] = min(self._sink_valid_len[s], max(new_off - p, 0))
            self._hot_valid_end[s] = min(self._hot_valid_end[s], new_off)
            self._hot_sealed_end[s] = min(self._hot_sealed_end[s], new_off)
            if self._hot_valid_end[s] <= self._hot_valid_start[s]:
                clamped = max(new_off, p)
                self._hot_valid_start[s] = clamped
                self._hot_valid_end[s] = clamped
            taken.append(k)
            self._pos_buf.invalidate_from(s, new_off)
        if self._indexer_32b is not None:
            for s in slots:
                comp_s = max(self.offsets[s] - self.left_padding[s], 0) // self.compress_ratio
                if comp_s < self._indexer_32b.slot_n_blocks[s]:
                    self._indexer_32b.rewind_slot(s, comp_s)
        if self._sparse is not None and not self._closed:
            emptied = [s for s in slots if self.offsets[s] <= self.left_padding[s]]
            if emptied:
                self._sparse.reset_slots(emptied)
        return tuple(taken)

    def _select_rows(self, bank, slots, end):
        if slots == tuple(range(self.b_slots)):
            return bank[:, :end]
        if len(slots) == 1:
            return bank[slots[0] : slots[0] + 1, :end]
        return bank[mx.array(slots, dtype=mx.int32), :end]

    def _select_rows_slice(self, bank, slots, start: int, end: int):
        if slots == tuple(range(self.b_slots)):
            return bank[:, start:end]
        if len(slots) == 1:
            return bank[slots[0] : slots[0] + 1, start:end]
        return bank[mx.array(slots, dtype=mx.int32), start:end]

    def _select_hot_bf16(
        self,
        bank: mx.array,
        slots: Sequence[int],
        h_lo: int,
        h_hi: int,
        *,
        chronological: bool,
    ) -> mx.array:
        """Select `[len(slots), H_kv, h_hi - h_lo, D]` from ring buffer `bank` (`0`-copy when full & unordered)."""
        hot_cap = self._hot_ring_cap
        n_ht = h_hi - h_lo
        if not chronological and n_ht == hot_cap:
            sel = self._select_rows(bank, slots, hot_cap)
        else:
            r_lo = h_lo % hot_cap
            r_hi = h_hi % hot_cap
            if r_lo < r_hi:
                sel = self._select_rows_slice(bank, slots, r_lo, r_hi)
            elif r_hi == 0 and n_ht == hot_cap - r_lo:
                sel = self._select_rows_slice(bank, slots, r_lo, hot_cap)
            else:
                cols = mx.remainder(mx.arange(h_lo, h_hi, dtype=mx.int32), hot_cap)
                if len(slots) == 1:
                    sel = bank[slots[0] : slots[0] + 1, cols]
                elif slots == tuple(range(self.b_slots)):
                    sel = bank[:, cols]
                else:
                    sel = bank[mx.array(slots, dtype=mx.int32)[:, None], cols[None, :]]
        return sel.transpose(0, 2, 1, 3)


class QSAKVCache(BatchQSAKVCache):
    """One-slot QSA cache with scalar offset and rollback count."""

    def __init__(
        self,
        cap=4096,
        n_kv_heads=2,
        head_dim=256,
        index_head_dim=128,
        *,
        left_padding=0,
        **kwargs,
    ):
        super().__init__(
            1,
            cap,
            n_kv_heads,
            head_dim,
            index_head_dim,
            left_padding=[left_padding],
            **kwargs,
        )

    @property
    def offset(self):
        return self.offsets[0]

    def trim(self, n, *, slot_ids=None, strict_hot_window: bool = False):
        return super().trim(n, slot_ids=slot_ids, strict_hot_window=strict_hot_window)[0]


def iter_qwen4_sparse_caches(cache: Any) -> list[BatchQSAKVCache]:
    """Return all open placement-sparse `BatchQSAKVCache` layers from a `Qwen4Cache` or layer sequence."""
    if cache is None:
        return []
    layers = getattr(cache, "layers", cache)
    if isinstance(layers, BatchQSAKVCache):
        return [layers] if (layers._sparse is not None and not layers._closed) else []
    if not isinstance(layers, (list, tuple)):
        return []
    return [
        entry
        for entry in layers
        if isinstance(entry, BatchQSAKVCache)
        and entry._sparse is not None
        and not entry._closed
    ]


def _get_qwen4_sparse_plane_groups(
    cache: Any, sparse_caches: Sequence[BatchQSAKVCache]
) -> tuple[SparseKvLayerGroup, ...]:
    plane_ids = tuple(
        id(p)
        for c in sparse_caches
        if c._sparse is not None
        for p in c._sparse.planes
    )
    cached = getattr(cache, "_qwen4_sparse_plane_groups", None)
    if (
        cached is not None
        and cached[0] == plane_ids
        and not any(layer._closed for g in cached[1] for layer in g.layers)
    ):
        return cached[1]
    max_planes = max((len(c._sparse.planes) for c in sparse_caches if c._sparse is not None), default=0)
    groups: list[SparseKvLayerGroup] = []
    for p_idx in range(max_planes):
        plane_bufs = [
            c._sparse.planes[p_idx]
            for c in sparse_caches
            if c._sparse is not None and p_idx < len(c._sparse.planes)
        ]
        if plane_bufs:
            groups.append(SparseKvLayerGroup(plane_bufs))
    groups_t = tuple(groups)
    try:
        setattr(cache, "_qwen4_sparse_plane_groups", (plane_ids, groups_t))
    except Exception:
        pass
    return groups_t


def recommended_qwen4_sparse_kv_budget_bytes(
    *,
    n_qsa_layers: int,
    b_slots: int,
    cap: int,
    n_kv: int,
    head_dim: int,
    kv_mode: str = "bf16",
    group_size: int = 64,
    dtype_bytes: int = 2,
    host_ram_bytes: int | None = None,
    uma_policy_fraction: float = DEFAULT_UMA_POLICY_FRACTION,
    model_and_runtime_bytes: int | None = None,
    wired_limit_bytes: int | None = None,
    page_size_bytes: int = SPARSE_PAGE_SIZE_BYTES,
) -> int:
    """Compute a safe `SparseKvPagePool` budget ceiling for Qwen4 QSA layers (`bf16`/`q8`/`q4_quarot`)."""
    if kv_mode not in ("bf16", "q8", "q4_quarot"):
        raise ValueError(
            f"Unsupported QSA kv_mode={kv_mode!r}; expected one of 'bf16', 'q8', 'q4_quarot'"
        )
    if (
        isinstance(dtype_bytes, (bool, np.bool_))
        or not isinstance(dtype_bytes, (int, np.integer))
        or int(dtype_bytes) != 2
    ):
        raise ValueError(
            f"QSA sparse KV requires 2-byte floating dtype (bf16/fp16), got dtype_bytes={dtype_bytes!r}"
        )
    kv_bits = 16 if kv_mode == "bf16" else (4 if kv_mode == "q4_quarot" else 8)
    dtype = mx.bfloat16
    specs = _qsa_sparse_plane_specs(
        head_dim=head_dim,
        dtype=dtype,
        kv_mode=kv_mode,
        kv_bits=kv_bits,
        group_size=group_size,
    )
    tpps: list[int] = []
    for width, dname in specs:
        _, tpp, _, _ = compute_sparse_kv_geometry(
            cap,
            n_kv,
            width,
            dtype_bytes=SPARSE_KV_DTYPE_BYTES[dname],
            page_size_bytes=page_size_bytes,
        )
        tpps.append(tpp)
    lcm_tpp = math.lcm(*tpps)
    cap_aligned = ((int(cap) + lcm_tpp - 1) // lcm_tpp) * lcm_tpp
    pages_per_slot_all_planes = sum(cap_aligned // tpp for tpp in tpps)
    n_planes = len(specs)
    full_virtual_bytes = (
        2
        * int(n_qsa_layers)
        * int(b_slots)
        * pages_per_slot_all_planes
        * int(page_size_bytes)
    )
    min_pages = max(2 * int(n_qsa_layers) * n_planes, 2)
    return _resolve_sparse_kv_budget_bytes(
        full_virtual_bytes=full_virtual_bytes,
        min_pages=min_pages,
        page_size_bytes=page_size_bytes,
        host_ram_bytes=host_ram_bytes,
        uma_policy_fraction=uma_policy_fraction,
        model_and_runtime_bytes=model_and_runtime_bytes,
        wired_limit_bytes=wired_limit_bytes,
    )


def _touched_slots_for_spans(
    slots: Sequence[int], spans: int | Sequence[int]
) -> Sequence[int]:
    if not slots:
        return ()
    if type(spans) is int:
        return slots if spans > 0 else ()
    return [s for s, sl in zip(slots, spans) if sl > 0]


def ensure_qwen4_sparse_pages(
    cache: Any,
    slot_ids: Sequence[int],
    start_positions: Sequence[int],
    s_len: int | Sequence[int],
) -> int:
    """Batch-map missing sparse QSA KV pages across all QSA layers in a single map fence."""
    if cache is None:
        return 0
    layers = getattr(cache, "layers", cache)
    if isinstance(layers, BatchQSAKVCache):
        if layers._sparse is None:
            return 0
        if layers._closed or layers._sparse.closed:
            raise RuntimeError("BatchQSAKVCache is closed")
        sparse_caches = [layers]
    elif isinstance(layers, (list, tuple)):
        sparse_caches = []
        for entry in layers:
            if isinstance(entry, BatchQSAKVCache) and entry._sparse is not None:
                if entry._closed or entry._sparse.closed:
                    raise RuntimeError("BatchQSAKVCache is closed")
                sparse_caches.append(entry)
        if not sparse_caches:
            return 0
    else:
        return 0

    n_slots = len(slot_ids)
    groups = _get_qwen4_sparse_plane_groups(cache, sparse_caches)
    if not groups:
        return 0
    eff_s_len = _collapse_uniform_positive_span(s_len, n_slots)
    if n_slots > 0 and _groups_all_hit_hoisted_window(groups, slot_ids, start_positions, eff_s_len):
        if type(eff_s_len) is int:
            for c in sparse_caches:
                sp = c._sparse
                if sp is not None:
                    touched = sp._slot_touched
                    for s in slot_ids:
                        touched[s] = True
        else:
            pos_slots = [s for s, sl in zip(slot_ids, eff_s_len) if sl > 0]
            if pos_slots:
                for c in sparse_caches:
                    sp = c._sparse
                    if sp is not None:
                        touched = sp._slot_touched
                        for s in pos_slots:
                            touched[s] = True
        return 0
    norm_slots, norm_starts, norm_s_len = _validate_and_normalize_sparse_args(
        slot_ids, start_positions, eff_s_len
    )
    if len(groups) == 1:
        g0 = groups[0]
        g0_pool = g0.pool
        cow_before_0 = g0_pool.cow_copies_total if g0_pool is not None else 0
        alias_before_0 = g0_pool.alias_fences_total if g0_pool is not None else 0
        failed_0 = False
        total_new = 0
        try:
            total_new = g0.ensure_mapped_batch_for_write(
                norm_slots, norm_starts, norm_s_len, deferred_fence=False
            )
        except BaseException:
            failed_0 = True
            raise
        finally:
            if (
                total_new > 0
                or failed_0
                or (
                    g0_pool is not None
                    and (
                        g0_pool.cow_copies_total != cow_before_0
                        or g0_pool.alias_fences_total != alias_before_0
                    )
                )
            ):
                for c in sparse_caches:
                    c._sync_sparse_banks()
        touched_slots = _touched_slots_for_spans(norm_slots, norm_s_len)
        if touched_slots:
            for c in sparse_caches:
                if c._sparse is not None:
                    c._sparse.mark_slots_touched(touched_slots)
        return total_new

    pools: list[SparseKvPagePool] = []
    seen_pools: set[int] = set()
    all_planes: list[SparseKvSlotBuffer] = []
    for c in sparse_caches:
        if c._sparse_pool is not None and id(c._sparse_pool) not in seen_pools:
            seen_pools.add(id(c._sparse_pool))
            pools.append(c._sparse_pool)
        if c._sparse is not None:
            all_planes.extend(c._sparse.planes)
    cow_before_map: dict[int, int] = {id(p): p.cow_copies_total for p in pools}
    alias_before_map: dict[int, int] = {id(p): p.alias_fences_total for p in pools}
    pre_unmapped, pre_deferred, pre_shared = _snapshot_sparse_targets(
        all_planes, norm_slots, norm_starts, norm_s_len, pin_shared=True
    )
    pool_new: dict[int, int] = {id(p): 0 for p in pools}
    total_new = 0
    failed = False
    try:
        with _defer_pending_zero_flushes(pools):
            for group in groups:
                added = group.ensure_mapped_batch_for_write(
                    norm_slots, norm_starts, norm_s_len, deferred_fence=True
                )
                total_new += added
                if added > 0 and group.pool is not None and id(group.pool) in pool_new:
                    pool_new[id(group.pool)] += added
    except BaseException:
        failed = True
        raise
    finally:
        try:
            if failed:
                _prune_pending_zero_targets(pre_unmapped)
            for pool in pools:
                try:
                    with pool._lock:
                        if not pool.closed and (
                            pool_new[id(pool)] > 0 or pool.has_uncommitted_fence
                        ):
                            pool.commit_map_fence()
                except Exception:
                    if not failed:
                        failed = True
                        raise
                except BaseException:
                    failed = True
                    raise
        finally:
            try:
                if failed:
                    try:
                        _rollback_sparse_targets(
                            pre_unmapped, pre_deferred, pre_shared=pre_shared
                        )
                    except Exception:
                        pass
                    for group in groups:
                        try:
                            group._invalidate_cache()
                        except Exception:
                            pass
            finally:
                _release_sparse_shared_pins(pre_shared)
            cow_or_alias_changed = any(
                p.cow_copies_total != cow_before_map[id(p)]
                or p.alias_fences_total != alias_before_map[id(p)]
                for p in pools
            )
            if total_new > 0 or cow_or_alias_changed or failed:
                for c in sparse_caches:
                    c._sync_sparse_banks()
    touched_slots = _touched_slots_for_spans(norm_slots, norm_s_len)
    if touched_slots:
        for c in sparse_caches:
            if c._sparse is not None:
                c._sparse.mark_slots_touched(touched_slots)
    return total_new


def reset_qwen4_sparse_slots(
    cache: Any,
    slot_ids: Sequence[int],
    *,
    force_unmap: bool = False,
) -> int:
    """Batch-reset sparse QSA physical pages for `slot_ids` across all QSA layers in one unmap fence."""
    if not slot_ids:
        return 0
    sparse_caches = iter_qwen4_sparse_caches(cache)
    if not sparse_caches:
        return 0
    all_planes = [
        plane
        for c in sparse_caches
        if c._sparse is not None
        for plane in c._sparse.planes
    ]
    if not all_planes:
        return 0
    freed = SparseKvLayerGroup(all_planes).reset_slots(
        slot_ids, deferred_fence=False, force_unmap=force_unmap
    )
    for c in sparse_caches:
        if c._sparse is not None:
            c._sparse.mark_slots_untouched(slot_ids)
    return freed


def close_qwen4_sparse_cache(
    cache: Any,
    *,
    owned_pool: SparseKvPagePool | None = None,
) -> None:
    """Release all placement-sparse QSA layer buffers and any caller-owned `SparseKvPagePool`."""
    same_thread = (
        owned_pool is None
        or owned_pool.gpu_thread_id is None
        or threading.get_ident() == owned_pool.gpu_thread_id
    )
    first_err: BaseException | None = None
    try:
        if owned_pool is not None and not same_thread:
            try:
                owned_pool.close()
            except BaseException as exc:
                first_err = exc
        for c in iter_qwen4_sparse_caches(cache):
            try:
                c.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
    finally:
        if cache is not None and hasattr(cache, "_qwen4_sparse_plane_groups"):
            try:
                delattr(cache, "_qwen4_sparse_plane_groups")
            except Exception:
                pass
        if owned_pool is not None:
            try:
                owned_pool.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
    if first_err is not None:
        raise first_err


def collect_qwen4_sparse_kv_stats(
    cache: Any,
    pool: SparseKvPagePool | None,
    *,
    mode: bool | str | None = None,
) -> dict[str, Any]:
    """Return placement-sparse vs virtual QSA KV footprint and pool telemetry."""
    sparse_caches = iter_qwen4_sparse_caches(cache)
    phys_bytes = sum(
        c._sparse.physical_mapped_bytes() for c in sparse_caches if c._sparse is not None
    )
    virt_bytes = sum(
        c._sparse.virtual_reserved_bytes for c in sparse_caches if c._sparse is not None
    )
    red_pct = (1.0 - phys_bytes / virt_bytes) * 100.0 if virt_bytes > 0 else 0.0
    active = bool(sparse_caches and pool is not None)
    out: dict[str, Any] = {
        "enabled": active,
        "active": active,
        "qsa_layers": len(sparse_caches),
        "full_attn_layers": len(sparse_caches),
        "physical_mapped_bytes": phys_bytes,
        "virtual_reserved_bytes": virt_bytes,
        "ram_reduction_pct": round(red_pct, 2),
    }
    if mode is not None:
        out["mode"] = mode
    if pool is not None and not pool.closed:
        pstats = pool.stats()
        peak_b = int(pstats.get("peak_physical_mapped_bytes", 0))
        peak_red = (1.0 - peak_b / virt_bytes) * 100.0 if virt_bytes > 0 else 0.0
        out["pool"] = pstats
        out["peak_physical_mapped_bytes"] = peak_b
        out["peak_ram_reduction_pct"] = round(peak_red, 2)
    return out


@dataclass(frozen=True)
class QSASelection:
    blocks: mx.array
    complete: mx.array
    ends: mx.array
    padding: mx.array
    ratio: int
    key_len: int

    def indices(self):
        """Gather indices and a strict boolean mask for winners plus causal tail."""
        starts = self.padding[:, None] + self.complete * self.ratio
        blocks = mx.sort(self.blocks, axis=-1)
        block_tokens = (
            self.padding[:, None, None, None]
            + blocks[..., None] * self.ratio
            + _steps(self.ratio)
        )
        selected = block_tokens.reshape(*blocks.shape[:2], -1)
        valid_selected = mx.broadcast_to(
            (blocks >= 0)[..., None], block_tokens.shape
        ).reshape(selected.shape)
        tail = starts[..., None] + _steps(self.ratio - 1)
        indices = mx.concatenate([selected, tail], axis=-1)
        valid = mx.concatenate([valid_selected, tail < self.ends[..., None]], axis=-1)
        return mx.where(valid, indices, 0), valid

    def build_mask(self):
        if (
            mx.default_device() == mx.gpu
            and mx.metal.is_available()
            and self.key_len <= 8192
            and self.ratio <= 256
        ):
            return b1.qsa_build_mask(
                self.blocks,
                self.complete,
                self.ends,
                self.padding,
                self.key_len,
                self.ratio,
            )
        indices, valid = self.indices()
        safe = mx.where(valid, indices, self.key_len)
        dense = mx.zeros((*indices.shape[:2], self.key_len + 1), dtype=mx.bool_)
        return mx.put_along_axis(dense, safe, valid, axis=-1)[..., : self.key_len][
            :, None
        ]


def _host_complete_matrix(
    starts: Sequence[int],
    padding: Sequence[int],
    t: int,
    ratio: int,
    *,
    row_ends: Sequence[int] | None = None,
    pre_len: int = 0,
) -> int | np.ndarray:
    """Compute exact host `[B, T]` complete block counts without device sync (`fs-2bq2`)."""
    if len(starts) == 1 and t == 1:
        end0 = (starts[0] + 1) if row_ends is None else min(starts[0] + 1, row_ends[0])
        return max(int(end0) + int(pre_len) - int(padding[0]), 0) // ratio
    s_arr = np.array(starts, dtype=np.int64)[:, None]
    p_arr = np.array(padding, dtype=np.int64)[:, None]
    ends = s_arr + np.arange(1, t + 1, dtype=np.int64)[None, :]
    if row_ends is not None:
        ends = np.minimum(ends, np.array(row_ends, dtype=np.int64)[:, None])
    return np.maximum(ends + int(pre_len) - p_arr, 0) // ratio


class Qwen4QSAIndexer(nn.Module):
    def __init__(
        self,
        hidden_size=2048,
        *,
        n_heads=4,
        head_dim=128,
        compress_ratio=4,
        block_topk=512,
        eps=1e-6,
        partial_rotary_factor=0.25,
        rope_theta=_THETA,
        mrope_section=_SECTION,
        rotary_dims=None,
        rotary_emb=None,
    ):
        super().__init__()
        if min(n_heads, head_dim, compress_ratio, block_topk) < 1:
            raise ValueError("invalid QSA index layout")
        self.n_heads, self.head_dim = n_heads, head_dim
        self.compress_ratio, self.block_topk = compress_ratio, block_topk
        self.token_budget = compress_ratio * block_topk
        object.__setattr__(self, "sparse_select_calls", 0)
        self.index_qk_proj = nn.Linear(
            hidden_size, (n_heads + 1) * head_dim, bias=False
        )
        self.q_layernorm = Qwen4RMSNorm(head_dim, eps=eps)
        self.k_layernorm = Qwen4RMSNorm(head_dim, eps=eps)
        if rotary_emb is not None and rotary_dims is None:
            if rotary_emb.dims > head_dim:
                raise ValueError("shared rotary width exceeds indexer head width")
            self.rotary_emb = rotary_emb
        else:
            dims = (
                int(head_dim * partial_rotary_factor)
                if rotary_dims is None
                else rotary_dims
            )
            self.rotary_emb = Qwen4RotaryEmbedding(
                dims, theta=rope_theta, section=mrope_section
            )

    def unpack(self, qk):
        qk = qk.reshape(*qk.shape[:-1], self.n_heads + 1, self.head_dim)
        return qk[..., : self.n_heads, :], qk[..., -1, :]

    def rotate_pooled(self, mean, position_ids):
        return self.rotary_emb(self.k_layernorm(mean)[:, None], position_ids)[:, 0]

    def pool(self, raw_keys, position_ids):
        ratio = self.compress_ratio
        b, length, d = raw_keys.shape
        complete = length // ratio
        mean = mx.mean(
            raw_keys[:, : complete * ratio]
            .astype(mx.float32)
            .reshape(b, complete, ratio, d),
            axis=2,
        ).astype(raw_keys.dtype)
        return self.rotate_pooled(mean, position_ids[..., : complete * ratio : ratio])

    def select(
        self,
        queries,
        pooled,
        position_ids,
        ends,
        padding,
        key_len,
        *,
        complete_host=None,
        max_complete=None,
    ):
        object.__setattr__(self, "sparse_select_calls", int(self.sparse_select_calls) + 1)
        query = self.rotary_emb(
            self.q_layernorm(queries).transpose(0, 2, 1, 3), position_ids
        )
        complete = mx.maximum(ends - padding[:, None], 0) // self.compress_ratio
        select_kw: dict[str, Any] = {}
        if complete_host is not None:
            select_kw["complete_host"] = complete_host
        if max_complete is not None:
            select_kw["max_complete"] = max_complete
        blocks = fused_qsa_indexer_select_topk_metal(
            query,
            pooled,
            complete,
            k=self.block_topk,
            **select_kw,
        )
        return QSASelection(
            blocks, complete, ends, padding, self.compress_ratio, key_len
        )

    def can_use_32b(
        self,
        indexer_32b: QSAIndexer32BCache | None,
        complete_needed: int | Sequence[int],
        *,
        pos_ok: bool | Sequence[bool] = True,
        slot_ids: Sequence[int] | None = None,
    ) -> bool:
        if (
            indexer_32b is None
            or self.n_heads != 4
            or self.head_dim != 128
            or not _has_32b_metal_backend()
        ):
            return False
        if slot_ids is None:
            need_0 = int(complete_needed[0]) if isinstance(complete_needed, Sequence) else int(complete_needed)
            ok_0 = bool(pos_ok[0]) if isinstance(pos_ok, Sequence) else bool(pos_ok)
            return (
                (indexer_32b.slot_calibrated[0] or indexer_32b.slot_n_blocks[0] > 0)
                and indexer_32b.slot_n_blocks[0] >= need_0
                and (
                    indexer_32b.mode == "rb2_112_32b"
                    or (self.rotary_emb.dims == 64 and ok_0)
                )
            )
        slots = tuple(slot_ids)
        if not slots:
            return False
        for idx_i, s in enumerate(slots):
            if not 0 <= s < indexer_32b.b_slots:
                return False
            need_i = (
                int(complete_needed[idx_i])
                if isinstance(complete_needed, Sequence)
                else int(complete_needed)
            )
            ok_i = bool(pos_ok[idx_i]) if isinstance(pos_ok, Sequence) else bool(pos_ok)
            if not (indexer_32b.slot_calibrated[s] or indexer_32b.slot_n_blocks[s] > 0):
                return False
            if indexer_32b.slot_n_blocks[s] < need_i:
                return False
            if indexer_32b.mode == "rb2_112_32b":
                if not ok_i:
                    return False
            elif not (self.rotary_emb.dims == 64 and ok_i):
                return False
        return True

    def select_32b(
        self,
        queries,
        indexer_32b: QSAIndexer32BCache,
        position_ids,
        ends,
        padding,
        key_len,
        *,
        slot_ids: Sequence[int] | None = None,
        max_complete: int | None = None,
    ):
        """Single-launch `32 B/block` (`8x`) Metal QSA block selection (`fs-f7zm`, `fs-8uny`)."""
        object.__setattr__(
            self, "sparse_select_calls", int(self.sparse_select_calls) + 1
        )
        query = self.rotary_emb(
            self.q_layernorm(queries).transpose(0, 2, 1, 3), position_ids
        )
        complete = mx.maximum(ends - padding[:, None], 0) // self.compress_ratio
        iq_4d = mx.contiguous(query.transpose(0, 2, 1, 3))
        b_sz, t_sz = int(iq_4d.shape[0]), int(iq_4d.shape[1])
        eff_slots = tuple(slot_ids) if slot_ids is not None else tuple(range(b_sz))
        est_cols = (
            int(max_complete)
            if max_complete is not None
            else max((indexer_32b.slot_n_blocks[s] for s in eff_slots), default=0)
        )
        if b_sz * t_sz * max(est_cols, 1) * 4 > QSA_INDEXER_MAX_SCRATCH_BYTES and t_sz > 1:
            t_cap = max(
                1,
                min(
                    QSA_INDEXER_MAX_T_CHUNK,
                    QSA_INDEXER_MAX_SCRATCH_BYTES // max(1, b_sz * max(est_cols, 1) * 4),
                ),
            )
            if t_cap >= 4:
                t_cap = (t_cap // 4) * 4
            comp_rows = complete.astype(mx.int32).tolist()
            chunks: list[mx.array] = []
            for t0 in range(0, t_sz, t_cap):
                t1 = min(t_sz, t0 + t_cap)
                c_chunk = complete[:, t0:t1]
                chunk_max_c = min(est_cols, max(max(row[t0:t1]) for row in comp_rows))
                if chunk_max_c <= 0:
                    blk_c = mx.full((b_sz, t1 - t0, self.block_topk), -1, dtype=mx.int32)
                elif chunk_max_c <= self.block_topk:
                    idx_row = mx.arange(self.block_topk, dtype=mx.int32)[None, None, :]
                    blk_c = mx.where(idx_row < c_chunk[..., None], idx_row, mx.array(-1, dtype=mx.int32))
                else:
                    sc_c = indexer_32b.score_slots(
                        iq_4d[:, t0:t1],
                        c_chunk,
                        slot_ids=eff_slots,
                        out_len=chunk_max_c,
                    )
                    n_r = int(sc_c.shape[0]) * int(sc_c.shape[1])
                    n_c = int(sc_c.shape[2])
                    if should_use_hist11_topk_metal(n_r, n_c, self.block_topk):
                        blk_c = hist11_fp16bin_topk_f32_metal(
                            sc_c, c_chunk, k=self.block_topk, stable_ties=True
                        )
                    else:
                        if n_c < self.block_topk:
                            sc_c = mx.pad(
                                sc_c,
                                [(0, 0), (0, 0), (0, self.block_topk - n_c)],
                                constant_values=-mx.inf,
                            )
                        blk_c = mx.argpartition(sc_c, kth=-self.block_topk, axis=-1)[
                            ..., -self.block_topk :
                        ]
                        blk_c = mx.where(blk_c < c_chunk[..., None], blk_c.astype(mx.int32), -1)
                    mx.eval(blk_c)  # guard: allow-eval
                chunks.append(blk_c)
            blocks = chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=1)
            return QSASelection(
                blocks, complete, ends, padding, self.compress_ratio, key_len
            )
        if slot_ids is None and indexer_32b.b_slots == 1:
            scores = indexer_32b.score_blocks(iq_4d, complete[0])
        else:
            scores = indexer_32b.score_slots(
                iq_4d,
                complete,
                slot_ids=slot_ids,
                out_len=max_complete,
            )
        n_rows = int(scores.shape[0]) * int(scores.shape[1])
        n_cols = int(scores.shape[2])
        if should_use_hist11_topk_metal(n_rows, n_cols, self.block_topk):
            blocks = hist11_fp16bin_topk_f32_metal(
                scores, complete, k=self.block_topk, stable_ties=True
            )
        else:
            if n_cols < self.block_topk:
                scores = mx.pad(
                    scores,
                    [(0, 0), (0, 0), (0, self.block_topk - n_cols)],
                    constant_values=-mx.inf,
                )
            blocks = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
                ..., -self.block_topk :
            ]
            blocks = mx.where(blocks < complete[..., None], blocks.astype(mx.int32), -1)
        return QSASelection(
            blocks, complete, ends, padding, self.compress_ratio, key_len
        )

    def __call__(self, x, position_ids=None):
        """Select causal blocks of an uncached sequence, or None below budget."""
        b, t, _ = x.shape
        if t // self.compress_ratio <= self.block_topk:
            return None
        positions = (
            mx.broadcast_to(_steps(t)[None], (b, t))
            if position_ids is None
            else _position_ids(position_ids, b, t)
        )
        queries, keys = self.unpack(self.index_qk_proj(x))
        return self.select(
            queries,
            self.pool(keys, positions),
            positions,
            mx.broadcast_to(_steps(t)[None] + 1, (b, t)),
            mx.zeros((b,), dtype=mx.int32),
            t,
            complete_host=_host_complete_matrix((0,) * b, (0,) * b, t, self.compress_ratio),
        )


def _map_bank(bank, fn):
    return tuple(fn(part) for part in bank) if isinstance(bank, tuple) else fn(bank)


def _boolean_and_external(valid, mask):
    if mask is None:
        return valid
    if mask.dtype == mx.bool_:
        return valid & mask
    return mx.where(valid, mask, -mx.inf)


class Qwen4SparseAttention(nn.Module):
    def __init__(
        self,
        hidden_size=2048,
        *,
        n_heads=16,
        n_kv_heads=2,
        head_dim=256,
        index_heads=4,
        index_head_dim=128,
        compress_ratio=4,
        block_topk=512,
        eps=1e-6,
        attention_bias=False,
        partial_rotary_factor=0.25,
        rope_theta=_THETA,
        mrope_section=_SECTION,
        index_rotary_dims=None,
        gather_chunk_size=16,
        reference_bf16=False,
    ):
        super().__init__()
        if (
            min(n_heads, n_kv_heads, head_dim, gather_chunk_size) < 1
            or n_heads % n_kv_heads
        ):
            raise ValueError("invalid grouped-query attention layout")
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.scale = head_dim**-0.5
        self.gather_chunk_size = gather_chunk_size
        self.reference_bf16 = reference_bf16
        self.q_proj = nn.Linear(
            hidden_size, n_heads * head_dim * 2, bias=attention_bias
        )
        self.k_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=attention_bias)
        self.v_proj = nn.Linear(hidden_size, n_kv_heads * head_dim, bias=attention_bias)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden_size, bias=attention_bias)
        self.q_norm = Qwen4RMSNorm(head_dim, eps=eps)
        self.k_norm = Qwen4RMSNorm(head_dim, eps=eps)
        self.rotary_emb = Qwen4RotaryEmbedding(
            int(head_dim * partial_rotary_factor),
            theta=rope_theta,
            section=mrope_section,
        )
        shared_rotary = (
            self.rotary_emb
            if index_rotary_dims is None and self.rotary_emb.dims <= index_head_dim
            else None
        )
        self.indexer = Qwen4QSAIndexer(
            hidden_size,
            n_heads=index_heads,
            head_dim=index_head_dim,
            eps=eps,
            compress_ratio=compress_ratio,
            block_topk=block_topk,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            mrope_section=mrope_section,
            rotary_dims=index_rotary_dims,
            rotary_emb=shared_rotary,
        )
        self._force_fused = head_dim == 256 and detect_apple10_d256_force_fused()
        self._packed = None

    def _projections(self):
        return [
            ("q", self.q_proj),
            ("k", self.k_proj),
            ("v", self.v_proj),
            ("index", self.indexer.index_qk_proj),
        ]

    def pack(self, *, release_sources=False):
        _pack_into(
            self,
            self._projections(),
            release_sources=release_sources,
            sources=[(self, name) for name in ("q_proj", "k_proj", "v_proj")]
            + [(self.indexer, "index_qk_proj")],
        )
        return self

    fuse = pack

    def _sdpa(self, q, k, v, mask, cache=None, *, return_lse: bool = False, q_already_rotated: bool = False):
        if isinstance(k, tuple):
            kv_bits = getattr(cache, "kv_bits", 8)
            use_quarot = bool(getattr(cache, "use_quarot", False))
            unrotate = use_quarot and not q_already_rotated
            q_in = (
                get_hadamard_bank(self.head_dim).transform(q, inverse=False)
                if unrotate
                else q
            )
            res = fused_quantized_sdpa(
                q_in,
                k,
                v,
                scale=self.scale,
                mask=mask,
                k_group_size=cache.group_size,
                v_group_size=cache.group_size,
                k_bits=kv_bits,
                v_bits=kv_bits,
                return_lse=return_lse,
            )
            if return_lse:
                assert isinstance(res, tuple)
                out, lse = res
                if unrotate:
                    out = get_hadamard_bank(self.head_dim).transform(out, inverse=True)
                return out, lse
            out = res
            if unrotate:
                out = get_hadamard_bank(self.head_dim).transform(out, inverse=True)
            return out
        if return_lse:
            return _bf16_sdpa_with_lse(q, k, v, scale=self.scale, mask=mask)
        if self._force_fused:
            dev = mx.default_device()
            h_q = int(q.shape[1])
            h_kv = max(1, int(k.shape[1]))
            if should_force_fused_d256_sdpa(
                int(q.shape[2]),
                max(1, h_q // h_kv),
                int(q.shape[-1]),
                device_gen=True,
                dtype=q.dtype,
                is_gpu=(getattr(dev, "type", dev) == mx.DeviceType.gpu),
            ):
                return mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=self.scale, mask=mask, force_fused=True
                )
        return mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=mask
        )

    def _attend_shared_prefix_dense(
        self,
        q_in: mx.array,
        cache: BatchQSAKVCache,
        mask_pre: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Zero-copy `B_kv == 1` dense attention over `cache._shared_prefix`, returning `(out, lse_log2)` in `q_in`'s basis."""
        sp = cache._shared_prefix
        assert sp is not None
        l_sys = int(sp.positions.shape[1])
        if l_sys <= 0:
            b_sz, h_q, t_q, _ = map(int, q_in.shape)
            return (
                mx.zeros_like(q_in),
                mx.full((b_sz, h_q, t_q, 1), -1e38, dtype=mx.float32),  # guard: allow-fp32
            )
        if not isinstance(sp.k, tuple):
            return _bf16_sdpa_with_lse(
                q_in,
                sp.k.transpose(0, 2, 1, 3),
                sp.v.transpose(0, 2, 1, 3),
                scale=self.scale,
                mask=mask_pre,
            )
        n_sk = int(sp.k_sink_bf16.shape[1]) if (sp.k_sink_bf16 is not None and sp.v_sink_bf16 is not None) else 0
        n_ht = int(sp.k_hot_bf16.shape[1]) if (sp.k_hot_bf16 is not None and sp.v_hot_bf16 is not None) else 0
        h_lo = max(n_sk, int(sp.hot_start_rel)) if n_ht > 0 else l_sys
        h_hi = (int(sp.hot_start_rel) + n_ht) if n_ht > 0 else l_sys
        eff_ht = max(0, h_hi - h_lo)
        if h_hi != l_sys:
            eff_ht = 0
            h_lo = l_sys
        n_mid = max(0, h_lo - n_sk)

        if n_mid == 0 and (n_sk > 0 or eff_ht > 0):
            k_parts = []
            v_parts = []
            if n_sk > 0:
                assert sp.k_sink_bf16 is not None and sp.v_sink_bf16 is not None
                k_parts.append(sp.k_sink_bf16[:, :n_sk])
                v_parts.append(sp.v_sink_bf16[:, :n_sk])
            if eff_ht > 0:
                assert sp.k_hot_bf16 is not None and sp.v_hot_bf16 is not None
                h_trim = n_ht - eff_ht
                k_parts.append(sp.k_hot_bf16[:, h_trim:])
                v_parts.append(sp.v_hot_bf16[:, h_trim:])
            k_bf = (k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=1)).transpose(0, 2, 1, 3)
            v_bf = (v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=1)).transpose(0, 2, 1, 3)
            return _bf16_sdpa_with_lse(q_in, k_bf, v_bf, scale=self.scale, mask=mask_pre)

        k_mid = _map_bank(sp.k, lambda bank: bank[:, n_sk:h_lo].transpose(0, 2, 1, 3))
        v_mid = _map_bank(sp.v, lambda bank: bank[:, n_sk:h_lo].transpose(0, 2, 1, 3))
        k_sk = sp.k_sink_bf16[:, :n_sk].transpose(0, 2, 1, 3) if n_sk > 0 else None  # type: ignore[index]
        v_sk = sp.v_sink_bf16[:, :n_sk].transpose(0, 2, 1, 3) if n_sk > 0 else None  # type: ignore[index]
        if eff_ht > 0:
            assert sp.k_hot_bf16 is not None and sp.v_hot_bf16 is not None
            h_trim = n_ht - eff_ht
            k_ht = sp.k_hot_bf16[:, h_trim:].transpose(0, 2, 1, 3)
            v_ht = sp.v_hot_bf16[:, h_trim:].transpose(0, 2, 1, 3)
        else:
            k_ht, v_ht = None, None
        res = fused_quantized_sdpa(
            q_in,
            k_mid,
            v_mid,
            scale=self.scale,
            mask=mask_pre,
            k_group_size=cache.group_size,
            v_group_size=cache.group_size,
            k_bits=cache.kv_bits,
            v_bits=cache.kv_bits,
            k_sink_bf16=k_sk,
            v_sink_bf16=v_sk,
            k_hot_bf16=k_ht,
            v_hot_bf16=v_ht,
            return_lse=True,
        )
        assert isinstance(res, tuple)
        return res

    def _dense_quant_sdpa(
        self,
        q: mx.array,
        cache: BatchQSAKVCache,
        slots: Sequence[int],
        key_len: int,
        causal_mask: str | mx.array | None,
        *,
        starts: Sequence[int],
        paddings: Sequence[int],
        is_ragged: bool,
        return_lse: bool = False,
        q_already_rotated: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Zero-full-dequant dense quantized SDPA with active rotated Sink8+Hot32 BF16 window (`fs-8pru`)."""
        b_sz, h_q, t_q, d = map(int, q.shape)
        use_quarot = bool(cache.use_quarot)
        unrotate = use_quarot and not q_already_rotated
        q_in = (
            get_hadamard_bank(self.head_dim).transform(q, inverse=False)
            if unrotate
            else q
        )
        if key_len <= 0:
            z_out = mx.zeros_like(q_in)
            if return_lse:
                return z_out, mx.full((b_sz, h_q, t_q, 1), -1e38, dtype=mx.float32)  # guard: allow-fp32
            return z_out

        sink_lens, hot_starts, hot_ends, any_win = cache._slot_bf16_window_bounds(slots, end=key_len)
        if not any_win:
            k_dense = _map_bank(cache.k_buf, lambda bank: cache._select_rows(bank, slots, key_len).transpose(0, 2, 1, 3))
            v_dense = _map_bank(cache.v_buf, lambda bank: cache._select_rows(bank, slots, key_len).transpose(0, 2, 1, 3))
            res = fused_quantized_sdpa(
                q_in,
                k_dense,
                v_dense,
                scale=self.scale,
                mask=causal_mask,
                k_group_size=cache.group_size,
                v_group_size=cache.group_size,
                k_bits=cache.kv_bits,
                v_bits=cache.kv_bits,
                return_lse=return_lse,
            )
            if return_lse:
                assert isinstance(res, tuple)
                out_q, lse_q = res
                if unrotate:
                    out_q = get_hadamard_bank(self.head_dim).transform(out_q, inverse=True)
                return out_q, lse_q
            assert isinstance(res, mx.array)
            return (
                get_hadamard_bank(self.head_dim).transform(res, inverse=True)
                if unrotate
                else res
            )

        uniform_fast = (
            not isinstance(causal_mask, mx.array)
            and not any(paddings)
            and not is_ragged
            and min(starts) == max(starts)
            and len(set(sink_lens)) == 1
            and len(set(hot_starts)) == 1
            and len(set(hot_ends)) == 1
            and (hot_ends[0] == key_len or hot_ends[0] == hot_starts[0])
        )
        if uniform_fast:
            n_sk = sink_lens[0]
            h_lo = hot_starts[0] if hot_ends[0] == key_len else key_len
            h_hi = key_len
            n_ht = h_hi - h_lo
            n_mid = h_lo - n_sk

            k_sk = (
                cache._select_rows(cache.k_sink_bf16, slots, n_sk).transpose(0, 2, 1, 3)
                if (n_sk > 0 and cache.k_sink_bf16 is not None)
                else None
            )
            v_sk = (
                cache._select_rows(cache.v_sink_bf16, slots, n_sk).transpose(0, 2, 1, 3)
                if (n_sk > 0 and cache.v_sink_bf16 is not None)
                else None
            )
            k_ht = (
                cache._select_hot_bf16(cache.k_hot_bf16, slots, h_lo, h_hi, chronological=(t_q > 1))
                if (n_ht > 0 and cache.k_hot_bf16 is not None)
                else None
            )
            v_ht = (
                cache._select_hot_bf16(cache.v_hot_bf16, slots, h_lo, h_hi, chronological=(t_q > 1))
                if (n_ht > 0 and cache.v_hot_bf16 is not None)
                else None
            )
            if n_mid == 0:
                k_parts = [p for p in (k_sk, k_ht) if p is not None]
                v_parts = [p for p in (v_sk, v_ht) if p is not None]
                k_bf = k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=2)
                v_bf = v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=2)
                if return_lse:
                    out_bf, lse_bf = _bf16_sdpa_with_lse(
                        q_in, k_bf, v_bf, scale=self.scale, mask=causal_mask
                    )
                    if unrotate:
                        out_bf = get_hadamard_bank(self.head_dim).transform(out_bf, inverse=True)
                    return out_bf, lse_bf
                out_bf = self._sdpa(q_in, k_bf, v_bf, causal_mask, None)
                return (
                    get_hadamard_bank(self.head_dim).transform(out_bf, inverse=True)
                    if unrotate
                    else out_bf
                )

            k_mid = _map_bank(
                cache.k_buf,
                lambda bank: cache._select_rows_slice(bank, slots, n_sk, h_lo).transpose(0, 2, 1, 3),
            )
            v_mid = _map_bank(
                cache.v_buf,
                lambda bank: cache._select_rows_slice(bank, slots, n_sk, h_lo).transpose(0, 2, 1, 3),
            )
            res = fused_quantized_sdpa(
                q_in,
                k_mid,
                v_mid,
                scale=self.scale,
                mask=causal_mask,
                k_group_size=cache.group_size,
                v_group_size=cache.group_size,
                k_bits=cache.kv_bits,
                v_bits=cache.kv_bits,
                k_sink_bf16=k_sk,
                v_sink_bf16=v_sk,
                k_hot_bf16=k_ht,
                v_hot_bf16=v_ht,
                return_lse=return_lse,
            )
            if return_lse:
                assert isinstance(res, tuple)
                out_u, lse_u = res
                if unrotate:
                    out_u = get_hadamard_bank(self.head_dim).transform(out_u, inverse=True)
                return out_u, lse_u
            assert isinstance(res, mx.array)
            return (
                get_hadamard_bank(self.head_dim).transform(res, inverse=True)
                if unrotate
                else res
            )

        # General dense quantized path (padded, ragged, uneven, or explicit mask):
        # 2-pass exact LSE merge between non-window packed Q4 bank and <=40-token BF16 Sink+Hot window (0 full dequant!).
        keys_ax = _steps(key_len)[None, :]  # [1, key_len]
        pad_arr = mx.array(paddings, dtype=mx.int32)[:, None]
        sk_end_arr = pad_arr + mx.array(sink_lens, dtype=mx.int32)[:, None]
        ht_lo_arr = mx.array(hot_starts, dtype=mx.int32)[:, None]
        ht_hi_arr = mx.array(hot_ends, dtype=mx.int32)[:, None]
        in_bf16 = ((keys_ax >= pad_arr) & (keys_ax < sk_end_arr)) | ((keys_ax >= ht_lo_arr) & (keys_ax < ht_hi_arr))

        if isinstance(causal_mask, mx.array):
            if causal_mask.dtype == mx.bool_:
                q4_mask: str | mx.array | None = causal_mask & (~in_bf16[:, None, None, :])
            else:
                q4_mask = mx.where(~in_bf16[:, None, None, :], causal_mask, -mx.inf)
        elif causal_mask == "causal" and t_q > 1:
            q_idx = mx.arange(key_len - t_q, key_len, dtype=mx.int32)[:, None]
            cb = _steps(key_len)[None, :] <= q_idx
            q4_mask = cb[None, None, :, :] & (~in_bf16[:, None, None, :])
        else:
            q4_mask = ~in_bf16[:, None, None, :]

        k_q4 = _map_bank(cache.k_buf, lambda bank: cache._select_rows(bank, slots, key_len).transpose(0, 2, 1, 3))
        v_q4 = _map_bank(cache.v_buf, lambda bank: cache._select_rows(bank, slots, key_len).transpose(0, 2, 1, 3))
        o_q, lse_q = fused_quantized_sdpa(
            q_in,
            k_q4,
            v_q4,
            scale=self.scale,
            mask=q4_mask,
            k_group_size=cache.group_size,
            v_group_size=cache.group_size,
            k_bits=cache.kv_bits,
            v_bits=cache.kv_bits,
            return_lse=True,
        )

        # Build compact per-row BF16 window bank (<= n_sinks + n_hot <= 40 tokens/row)
        win_counts = [sk + (he - hs) for sk, hs, he in zip(sink_lens, hot_starts, hot_ends)]
        max_win = max(win_counts)
        pos_rows: list[list[int]] = []
        val_rows: list[list[bool]] = []
        k_win_rows: list[mx.array] = []
        v_win_rows: list[mx.array] = []
        for s, p_s, n_sk, h_lo, h_hi in zip(slots, paddings, sink_lens, hot_starts, hot_ends):
            p_list: list[int] = []
            k_r_parts: list[mx.array] = []
            v_r_parts: list[mx.array] = []
            if n_sk > 0 and cache.k_sink_bf16 is not None and cache.v_sink_bf16 is not None:
                p_list.extend(range(p_s, p_s + n_sk))
                k_r_parts.append(cache.k_sink_bf16[s, :n_sk])
                v_r_parts.append(cache.v_sink_bf16[s, :n_sk])
            if h_hi > h_lo and cache.k_hot_bf16 is not None and cache.v_hot_bf16 is not None:
                p_list.extend(range(h_lo, h_hi))
                h_cols = mx.remainder(mx.arange(h_lo, h_hi, dtype=mx.int32), cache._hot_ring_cap)
                k_r_parts.append(cache.k_hot_bf16[s, h_cols])
                v_r_parts.append(cache.v_hot_bf16[s, h_cols])
            cur_w = len(p_list)
            pad_w = max_win - cur_w
            v_list = [True] * cur_w + [False] * pad_w
            if pad_w > 0:
                p_list.extend([0] * pad_w)
                k_r_parts.append(mx.zeros((pad_w, self.n_kv_heads, self.head_dim), dtype=q_in.dtype))
                v_r_parts.append(mx.zeros((pad_w, self.n_kv_heads, self.head_dim), dtype=q_in.dtype))
            pos_rows.append(p_list)
            val_rows.append(v_list)
            k_win_rows.append(k_r_parts[0] if len(k_r_parts) == 1 else mx.concatenate(k_r_parts, axis=0))
            v_win_rows.append(v_r_parts[0] if len(v_r_parts) == 1 else mx.concatenate(v_r_parts, axis=0))

        k_win = mx.stack(k_win_rows, axis=0).transpose(0, 2, 1, 3)
        v_win = mx.stack(v_win_rows, axis=0).transpose(0, 2, 1, 3)
        pos_mx = mx.array(pos_rows, dtype=mx.int32)  # [B, max_win]
        win_valid = mx.array(val_rows, dtype=mx.bool_)[:, None, None, :]  # [B, 1, 1, max_win]

        if isinstance(causal_mask, mx.array):
            cm = causal_mask
            if int(cm.shape[0]) == 1 and b_sz > 1:
                cm = mx.broadcast_to(cm, (b_sz, *cm.shape[1:]))
            gathered_m = (
                cm
                if int(cm.shape[-1]) == 1
                else mx.take_along_axis(cm, pos_mx[:, None, None, :], axis=-1)
            )
            win_mask: mx.array = _boolean_and_external(win_valid, gathered_m)
        elif causal_mask == "causal" and t_q > 1:
            q_idx = mx.arange(key_len - t_q, key_len, dtype=mx.int32)[None, None, :, None]
            win_mask = win_valid & (pos_mx[:, None, None, :] <= q_idx)
        else:
            win_mask = win_valid

        o_bf, lse_bf = _bf16_sdpa_with_lse(q_in, k_win, v_win, scale=self.scale, mask=win_mask)
        out = merge_attention_lse_log2(o_q, lse_q, o_bf, lse_bf, out_dtype=q_in.dtype)
        if unrotate:
            out = get_hadamard_bank(self.head_dim).transform(out, inverse=True)
        if return_lse:
            return out, _combine_lse_log2(lse_q, lse_bf)
        return out

    def _masked_dense(self, q, k, v, selection, mask, cache, slots, *, padded=False):
        b, _, t, _ = q.shape
        qsa_mask = _boolean_and_external(selection.build_mask(), mask)

        if cache is not None and getattr(cache, "has_bf16_window", False) and isinstance(k, tuple):
            output = self._dense_quant_sdpa(
                q,
                cache,
                slots,
                selection.key_len,
                qsa_mask,
                starts=[0] * b,
                paddings=[cache.left_padding[s] for s in slots],
                is_ragged=False,
            )
            assert isinstance(output, mx.array)
        else:
            def dense(bank):
                selected = (
                    bank
                    if cache is None
                    else cache._select_rows(bank, slots, selection.key_len)
                )
                return selected.transpose(0, 2, 1, 3)

            output = self._sdpa(
                q, _map_bank(k, dense), _map_bank(v, dense), qsa_mask, cache
            )
        if mask is not None or padded:
            valid = qsa_mask if qsa_mask.dtype == mx.bool_ else qsa_mask != -mx.inf
            output = mx.where(mx.any(valid, axis=-1, keepdims=True), output, 0)
        return output.transpose(0, 2, 1, 3).reshape(b, t, -1)

    def _sparse(
        self,
        q,
        k,
        v,
        selection,
        mask,
        cache,
        slots,
        *,
        return_lse: bool = False,
        q_already_rotated: bool = False,
        sp_override: QSASnapshot | None = None,
    ):
        # Flatten the query positions into the batch so SDPA sees only their
        # own gathered keys. Chunking bounds the size of each gather.
        b, h, t, d = q.shape
        indices, valid = selection.indices()
        if sp_override is not None:
            rows = mx.zeros((b,), dtype=mx.int32)
        else:
            rows = mx.array(slots if cache is not None else tuple(range(b)), dtype=mx.int32)
        length = indices.shape[-1]

        is_quant = isinstance(k, tuple)
        use_quarot = bool(is_quant and cache is not None and cache.use_quarot)
        q_work = (
            get_hadamard_bank(self.head_dim).transform(q, inverse=False)
            if (use_quarot and not q_already_rotated)
            else q
        )

        # Prepare rotated BF16 Sink+Hot window (<= 40 tokens/row) without full-bank dequantization!
        use_win = False
        n_sinks_cap = 0
        n_hot_cap = 0
        hot_is_ring = True
        k_win: mx.array | None = None
        v_win: mx.array | None = None
        pad_3d: mx.array | None = None
        sk_end_3d: mx.array | None = None
        ht_lo_3d: mx.array | None = None
        ht_hi_3d: mx.array | None = None

        if is_quant and cache is not None:
            if sp_override is not None:
                n_sk_sp = (
                    int(sp_override.k_sink_bf16.shape[1])
                    if (sp_override.k_sink_bf16 is not None and sp_override.v_sink_bf16 is not None)
                    else 0
                )
                n_ht_sp = (
                    int(sp_override.k_hot_bf16.shape[1])
                    if (sp_override.k_hot_bf16 is not None and sp_override.v_hot_bf16 is not None)
                    else 0
                )
                if n_sk_sp > 0 or n_ht_sp > 0:
                    use_win = True
                    hot_is_ring = False
                    n_sinks_cap = n_sk_sp
                    n_hot_cap = n_ht_sp
                    kp = []
                    vp = []
                    if n_sk_sp > 0:
                        assert sp_override.k_sink_bf16 is not None and sp_override.v_sink_bf16 is not None
                        kp.append(sp_override.k_sink_bf16)
                        vp.append(sp_override.v_sink_bf16)
                    if n_ht_sp > 0:
                        assert sp_override.k_hot_bf16 is not None and sp_override.v_hot_bf16 is not None
                        kp.append(sp_override.k_hot_bf16)
                        vp.append(sp_override.v_hot_bf16)
                    k_win = (kp[0] if len(kp) == 1 else mx.concatenate(kp, axis=1)).transpose(0, 2, 1, 3)
                    v_win = (vp[0] if len(vp) == 1 else mx.concatenate(vp, axis=1)).transpose(0, 2, 1, 3)
                    if b > 1:
                        k_win = mx.broadcast_to(k_win, (b, *k_win.shape[1:]))
                        v_win = mx.broadcast_to(v_win, (b, *v_win.shape[1:]))
                    pad_3d = mx.zeros((b, 1, 1), dtype=mx.int32)
                    sk_end_3d = mx.full((b, 1, 1), n_sk_sp, dtype=mx.int32)
                    ht_lo_3d = mx.full((b, 1, 1), int(sp_override.hot_start_rel), dtype=mx.int32)
                    ht_hi_3d = mx.full((b, 1, 1), int(sp_override.hot_start_rel) + n_ht_sp, dtype=mx.int32)
            elif cache.has_bf16_window:
                s_lens, h_starts, h_ends, any_win = cache._slot_bf16_window_bounds(slots, end=selection.key_len)
                if any_win:
                    use_win = True
                    hot_is_ring = True
                    n_sinks_cap = cache.n_sinks if (cache.k_sink_bf16 is not None and cache.n_sinks > 0) else 0
                    n_hot_cap = (
                        cache._hot_ring_cap
                        if (cache.k_hot_bf16 is not None and cache._hot_ring_cap > 0)
                        else 0
                    )
                    kp = []
                    vp = []
                    if n_sinks_cap > 0 and cache.k_sink_bf16 is not None and cache.v_sink_bf16 is not None:
                        kp.append(cache._select_rows(cache.k_sink_bf16, slots, n_sinks_cap))
                        vp.append(cache._select_rows(cache.v_sink_bf16, slots, n_sinks_cap))
                    if n_hot_cap > 0 and cache.k_hot_bf16 is not None and cache.v_hot_bf16 is not None:
                        kp.append(cache._select_rows(cache.k_hot_bf16, slots, n_hot_cap))
                        vp.append(cache._select_rows(cache.v_hot_bf16, slots, n_hot_cap))
                    k_win = (kp[0] if len(kp) == 1 else mx.concatenate(kp, axis=1)).transpose(0, 2, 1, 3)
                    v_win = (vp[0] if len(vp) == 1 else mx.concatenate(vp, axis=1)).transpose(0, 2, 1, 3)
                    p_list = [cache.left_padding[s] for s in slots]
                    pad_3d = mx.array(p_list, dtype=mx.int32)[:, None, None]
                    sk_end_3d = mx.array([p + sk for p, sk in zip(p_list, s_lens)], dtype=mx.int32)[:, None, None]
                    ht_lo_3d = mx.array(h_starts, dtype=mx.int32)[:, None, None]
                    ht_hi_3d = mx.array(h_ends, dtype=mx.int32)[:, None, None]

        n_win = n_sinks_cap + n_hot_cap
        n_rep = h // self.n_kv_heads
        outputs = []
        lses = []
        for start in range(0, t, self.gather_chunk_size):
            stop = min(t, start + self.gather_chunk_size)
            width = stop - start
            idx = indices[:, start:stop]
            allowed = valid[:, None, start:stop]
            if mask is not None:
                current_mask = mask if mask.shape[-2] == 1 else mask[..., start:stop, :]
                if int(current_mask.shape[-1]) != 1:
                    current_mask = mx.take_along_axis(current_mask, idx[:, None], axis=-1)
                allowed = _boolean_and_external(allowed, current_mask)
            allowed = mx.broadcast_to(allowed, (b, allowed.shape[1], width, length))
            allowed = allowed.transpose(0, 2, 1, 3).reshape(b * width, -1, 1, length)

            def gather(bank):
                gathered = bank[rows[:, None, None], idx]
                return gathered.reshape(
                    b * width, length, self.n_kv_heads, -1
                ).transpose(0, 2, 1, 3)

            query = (
                q_work[:, :, start:stop].transpose(0, 2, 1, 3).reshape(b * width, h, 1, d)
            )
            if use_win and k_win is not None and v_win is not None:
                assert cache is not None and pad_3d is not None and sk_end_3d is not None
                assert ht_lo_3d is not None and ht_hi_3d is not None
                is_sink = (idx >= pad_3d) & (idx < sk_end_3d) if n_sinks_cap > 0 else mx.zeros(idx.shape, dtype=mx.bool_)
                is_hot = (
                    (~is_sink) & (idx >= ht_lo_3d) & (idx < ht_hi_3d)
                    if n_hot_cap > 0
                    else mx.zeros(idx.shape, dtype=mx.bool_)
                )
                is_bf16 = is_sink | is_hot
                if hot_is_ring:
                    hot_col = n_sinks_cap + mx.remainder(mx.maximum(idx, 0), max(n_hot_cap, 1))
                else:
                    hot_col = n_sinks_cap + mx.clip(idx - ht_lo_3d, 0, max(n_hot_cap - 1, 0))
                sink_col = mx.clip(idx - pad_3d, 0, max(n_sinks_cap - 1, 0))
                win_col = mx.where(
                    is_sink,
                    sink_col,
                    mx.where(is_hot, hot_col, mx.array(0, dtype=mx.int32)),
                )

                bw = b * width
                is_bf16_flat = is_bf16.reshape(bw, 1, 1, length)
                win_col_flat = win_col.reshape(bw, 1, 1, length)

                kq = _map_bank(k, gather)
                vq = _map_bank(v, gather)
                q_scaled = query * mx.array(self.scale, dtype=query.dtype)
                if n_rep > 1:
                    q_gqa = q_scaled.reshape(bw, self.n_kv_heads, n_rep, 1, d)
                    kq_e = tuple(mx.expand_dims(part, axis=2) for part in kq)
                    vq_e = tuple(mx.expand_dims(part, axis=2) for part in vq)
                else:
                    q_gqa = q_scaled
                    kq_e, vq_e = kq, vq
                scores_q = mx.quantized_matmul(
                    q_gqa,
                    kq_e[0],
                    kq_e[1],
                    kq_e[2],
                    transpose=True,
                    group_size=cache.group_size,
                    bits=cache.kv_bits,
                ).reshape(bw, h, 1, length)

                # <= 40-token BF16 score projection
                q_ch_s = q_work[:, :, start:stop] * mx.array(self.scale, dtype=q_work.dtype)
                if n_rep > 1:
                    s_win = mx.matmul(
                        q_ch_s.reshape(b, self.n_kv_heads, n_rep, width, d),
                        k_win[:, :, None, :, :].swapaxes(-1, -2),
                    ).reshape(b, h, width, n_win)
                else:
                    s_win = mx.matmul(q_ch_s, k_win.swapaxes(-1, -2))
                s_win_flat = s_win.transpose(0, 2, 1, 3).reshape(bw, h, 1, n_win)
                scores_bf = mx.take_along_axis(s_win_flat, win_col_flat, axis=-1)
                scores = mx.where(is_bf16_flat, scores_bf, scores_q)

                if allowed.dtype == mx.bool_:
                    valid_bool = allowed
                else:
                    allowed_cast = allowed.astype(scores.dtype)
                    neg_inf_s = mx.array(-math.inf, dtype=scores.dtype)
                    valid_bool = allowed_cast != neg_inf_s
                    safe_allowed = mx.where(valid_bool, allowed_cast, mx.array(0.0, dtype=scores.dtype))
                    scores = mx.where(valid_bool, scores + safe_allowed, neg_inf_s)

                eff_valid = valid_bool & (scores != mx.array(-math.inf, dtype=scores.dtype))
                probs, lse_ch = _scores_softmax_and_lse(scores, valid_bool=eff_valid, out_dtype=query.dtype)
                allow_q = eff_valid & (~is_bf16_flat)
                probs_q = mx.where(allow_q, probs, mx.array(0.0, dtype=probs.dtype))
                probs_q_gqa = probs_q.reshape(bw, self.n_kv_heads, n_rep, 1, length) if n_rep > 1 else probs_q
                if n_rep > 1:
                    if int(allow_q.shape[1]) == h:
                        allow_q_col = mx.any(
                            allow_q.reshape(bw, self.n_kv_heads, n_rep, 1, length),
                            axis=2,
                            keepdims=True,
                        ).swapaxes(-1, -2)
                    else:
                        allow_q_col = mx.expand_dims(allow_q, axis=2).swapaxes(-1, -2)
                else:
                    allow_q_col = allow_q.swapaxes(-1, -2)
                safe_vq1 = mx.where(allow_q_col, vq_e[1], mx.array(0.0, dtype=vq_e[1].dtype))
                safe_vq2 = mx.where(allow_q_col, vq_e[2], mx.array(0.0, dtype=vq_e[2].dtype))
                out_q = mx.quantized_matmul(
                    probs_q_gqa,
                    vq_e[0],
                    safe_vq1,
                    safe_vq2,
                    transpose=False,
                    group_size=cache.group_size,
                    bits=cache.kv_bits,
                ).reshape(bw, h, 1, d)

                valid_bf = is_bf16_flat & eff_valid
                safe_col = mx.where(valid_bf, win_col_flat, mx.array(n_win, dtype=mx.int32))
                probs_bf = mx.where(valid_bf, probs, mx.array(0.0, dtype=probs.dtype))
                probs_win = mx.zeros((bw, h, 1, n_win + 1), dtype=probs.dtype)
                probs_win = mx.put_along_axis(
                    probs_win,
                    mx.broadcast_to(safe_col, probs.shape),
                    probs_bf,
                    axis=-1,
                )[..., :n_win]
                allow_win = mx.zeros((bw, int(valid_bf.shape[1]), 1, n_win + 1), dtype=mx.bool_)
                allow_win = mx.put_along_axis(
                    allow_win,
                    safe_col,
                    valid_bf,
                    axis=-1,
                )[..., :n_win]
                if n_rep > 1 and int(allow_win.shape[1]) == h:
                    allow_win_col = mx.any(
                        allow_win.reshape(bw, self.n_kv_heads, n_rep, 1, n_win),
                        axis=2,
                    ).swapaxes(-1, -2)
                else:
                    allow_win_col = allow_win.swapaxes(-1, -2)
                v_win_bw = mx.broadcast_to(
                    v_win[:, None, :, :, :], (b, width, self.n_kv_heads, n_win, d)
                ).reshape(bw, self.n_kv_heads, n_win, d)
                v_win_bw = mx.where(allow_win_col, v_win_bw, mx.array(0.0, dtype=v_win_bw.dtype))
                if n_rep > 1:
                    out_bf = mx.matmul(
                        probs_win.reshape(bw, self.n_kv_heads, n_rep, 1, n_win),
                        v_win_bw[:, :, None, :, :],
                    ).reshape(bw, h, 1, d)
                else:
                    out_bf = mx.matmul(probs_win, v_win_bw)
                output = out_q + out_bf
                output = mx.where(
                    (lse_ch > mx.array(-1e37, dtype=mx.float32)) | mx.isnan(lse_ch),  # guard: allow-fp32
                    output,
                    mx.array(0.0, dtype=output.dtype),
                )
                if return_lse:
                    lses.append(lse_ch.reshape(b, width, h, 1).transpose(0, 2, 1, 3))
            else:
                res_ch = self._sdpa(
                    query,
                    _map_bank(k, gather),
                    _map_bank(v, gather),
                    allowed,
                    cache,
                    return_lse=return_lse,
                    q_already_rotated=True,
                )
                if return_lse:
                    assert isinstance(res_ch, tuple)
                    output, lse_ch = res_ch
                    lses.append(lse_ch.reshape(b, width, h, 1).transpose(0, 2, 1, 3))
                else:
                    assert isinstance(res_ch, mx.array)
                    output = res_ch
            any_allowed = mx.any(
                allowed if allowed.dtype == mx.bool_ else allowed != -mx.inf,
                axis=-1,
                keepdims=True,
            )
            output = mx.where(any_allowed, output, 0)
            outputs.append(output.reshape(b, width, h, d))
        out_cat = mx.concatenate(outputs, axis=1)
        if use_quarot and not q_already_rotated:
            out_cat = get_hadamard_bank(self.head_dim).transform(out_cat, inverse=True)
        if return_lse:
            out_4d = out_cat.transpose(0, 2, 1, 3)
            lse_4d = mx.concatenate(lses, axis=2)
            return out_4d, lse_4d
        return out_cat.reshape(b, t, h * d)

    def _can_fast_b1(
        self, x, mask, cache, position_ids, slot_ids, active_mask, valid_lengths=None
    ):
        return (
            x.shape == (1, 1, x.shape[-1])
            and x.dtype == mx.bfloat16
            and mask is None
            and position_ids is None
            and slot_ids is None
            and active_mask is None
            and valid_lengths is None
            and cache is not None
            and cache.b_slots == 1
            and cache.shared_prefix_len == 0
            and cache.kv_mode in ("bf16", "q8", "q4_quarot")
            and cache.dtype == mx.bfloat16
            and not cache.left_padding[0]
            and (self.n_heads, self.n_kv_heads, self.head_dim) == (16, 2, 256)
            and self.rotary_emb.dims == 64
            and self.q_norm.group_size is None
            and self.k_norm.group_size is None
            and self.q_norm.eps == self.k_norm.eps
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        )

    def _call_fast_b1(self, x, cache, *, already_mapped: bool = False):
        ratio = self.indexer.compress_ratio
        if cache.compress_ratio != ratio:
            raise ValueError("QSA cache compression ratio differs from the indexer")
        pos = cache.offsets[0]
        rope_delta = int(getattr(cache, "rope_offset_delta", 0))
        rot_pos = pos + rope_delta
        key_len = pos + 1
        complete = key_len // ratio
        projected = _project(x, self._projections(), self._packed)
        pos_arr = _b1_pos_arr(rot_pos)
        if (
            "q" in projected
            and projected["q"].dtype == mx.bfloat16
            and projected["k"].dtype == mx.bfloat16
        ):
            q, gate, k = b1.qsa_prep_b1(
                projected["q"],
                projected["k"],
                self.q_norm.scale,
                self.k_norm.scale,
                self.rotary_emb._phase_inc_u32,
                pos_arr,
                self.q_norm.eps,
            )
        else:
            positions = pos_arr[None]
            if "query" in projected:
                q = projected["query"].reshape(1, 1, 16, 256)
                gate = projected["gate"]
            else:
                q, gate = mx.split(projected["q"].reshape(1, 1, 16, 512), 2, axis=-1)
                gate = gate.reshape(1, 1, 4096)
            q = self.rotary_emb(self.q_norm(q).transpose(0, 2, 1, 3), positions)
            k = self.k_norm(projected["k"].reshape(1, 1, 2, 256))
            k = self.rotary_emb(k.transpose(0, 2, 1, 3), positions).transpose(
                0, 2, 1, 3
            )
        v = projected["v"].reshape(1, 1, 2, 256)
        iq, ik = self.indexer.unpack(projected["index"])
        cache.append_b1(k, v, ik, self.indexer, already_mapped=already_mapped)
        if cache._sparse is not None:
            cache.apply_alias_fence()
        is_quant = isinstance(cache.k_buf, (tuple, list))
        if complete > self.indexer.block_topk:
            positions = pos_arr[None]
            ends_arr = (
                positions + 1
                if rope_delta == 0
                else mx.array([[key_len]], dtype=mx.int32)
            )
            use_transient_bf16 = bool(
                cache._transient_bf16_prefill and cache.pooled_keys.shape[1] > 0
            )
            if (
                not use_transient_bf16
                and self.indexer.can_use_32b(
                    cache._indexer_32b,
                    complete,
                    pos_ok=(cache._indexer_32b_pos_ok and rope_delta == 0),
                )
            ):
                assert cache._indexer_32b is not None
                trace_selection(self.indexer, cache, packed=True)
                selection = self.indexer.select_32b(
                    iq,
                    cache._indexer_32b,
                    positions,
                    ends_arr,
                    _zero_i32(),
                    key_len,
                )
            else:
                pooled_bank = (
                    cache.pooled_keys
                    if cache.pooled_keys.shape[1] >= complete
                    else cache._ensure_pooled_bf16(self.indexer)
                )
                trace_selection(self.indexer, cache, packed=False)
                selection = self.indexer.select(
                    iq,
                    pooled_bank[:, :complete],
                    positions,
                    ends_arr,
                    _zero_i32(),
                    key_len,
                    complete_host=complete,
                )
            # In reference BF16 mode use the same masked SDPA reduction for
            # prefill and decode wherever the bounded dense mask fits.
            if (
                not is_quant
                and not (self.reference_bf16 and key_len <= _MASKED_SDPA_MAX_KEYS)
                and can_use_qsa_zero_copy_block_gather(
                    q, cache.k_buf, cache.v_buf, selection.blocks, ratio=ratio
                )
            ):
                # `fs-lwg0` Part B + `fs-92i2` Part B: direct 4D zero-copy QSA block gather
                # with canonical ascending block order matching batched Split-K=8 verify.
                sorted_blocks = mx.sort(selection.blocks, axis=-1)
                output = sparse_gather_sdpa_4d_th_qsa_blocks_metal(
                    q.reshape(self.n_heads, self.head_dim),
                    cache.k_buf,
                    cache.v_buf,
                    sorted_blocks.reshape(-1),
                    tail_start=complete * ratio,
                    key_len=key_len,
                    ratio=ratio,
                    slot_id=0,
                    pad_offset=0,
                    num_splits=8,
                ).reshape(1, 1, self.n_heads * self.head_dim)
            elif (not is_quant) and key_len <= _MASKED_SDPA_MAX_KEYS:
                output = self._masked_dense(
                    q, cache.k_buf, cache.v_buf, selection, None, cache, (0,)
                )
            elif can_use_qsa_zero_copy_block_gather_batched(
                q,
                cache.k_buf,
                cache.v_buf,
                selection.blocks,
                ratio=ratio,
                group_size=cache.group_size,
            ):
                z0 = _zero_u32()
                sorted_blocks = mx.sort(selection.blocks, axis=-1)
                win_kw: dict[str, Any] = {}
                if is_quant and cache.has_bf16_window:
                    s_lens, h_starts, h_ends, any_win = cache._slot_bf16_window_bounds((0,), end=key_len)
                    if any_win:
                        win_kw = {
                            "k_sink_bf16": cache.k_sink_bf16,
                            "v_sink_bf16": cache.v_sink_bf16,
                            "k_hot_bf16": cache.k_hot_bf16,
                            "v_hot_bf16": cache.v_hot_bf16,
                            "sink_lens": _cached_u32_1(s_lens[0]),
                            "hot_starts": mx.array(h_starts, dtype=mx.uint32),
                            "hot_ends": mx.array(h_ends, dtype=mx.uint32),
                        }
                output = sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
                    mx.contiguous(q).reshape(1, self.n_heads, self.head_dim),
                    cache.k_buf,
                    cache.v_buf,
                    mx.contiguous(sorted_blocks).reshape(1, -1),
                    z0,
                    z0,
                    mx.array([complete * ratio], dtype=mx.uint32),
                    mx.array([key_len], dtype=mx.uint32),
                    bits=cache.kv_bits,
                    ratio=ratio,
                    num_splits=8,
                    use_quarot=cache.use_quarot,
                    **win_kw,
                ).reshape(1, 1, self.n_heads * self.head_dim)
            else:
                output = self._sparse(
                    q, cache.k_buf, cache.v_buf, selection, None, cache, (0,)
                )
        elif is_quant and cache.has_bf16_window:
            output = self._dense_quant_sdpa(
                q,
                cache,
                (0,),
                key_len,
                None,
                starts=(pos,),
                paddings=(0,),
                is_ragged=False,
            )
            assert isinstance(output, mx.array)
            output = output.reshape(1, 1, 4096)
        else:
            k_dense = _map_bank(
                cache.k_buf, lambda bank: bank[:, :key_len].transpose(0, 2, 1, 3)
            )
            v_dense = _map_bank(
                cache.v_buf, lambda bank: bank[:, :key_len].transpose(0, 2, 1, 3)
            )
            output = self._sdpa(
                q,
                k_dense,
                v_dense,
                None,
                cache,
            ).reshape(1, 1, 4096)
        if output.dtype == mx.bfloat16 and gate.dtype == mx.bfloat16:
            return self.o_proj(b1.qsa_gate_b1(output, gate))
        return self.o_proj(output.astype(gate.dtype) * mx.sigmoid(gate))

    def __call__(
        self,
        x,
        mask=None,
        cache=None,
        position_ids=None,
        *,
        slot_ids=None,
        active_mask=None,
        valid_lengths=None,
        fast_b1=False,
        exact=False,
        already_mapped: bool = False,
    ):
        """Run causal attention. Boolean or additive masks can further restrict it."""
        b, t, _ = x.shape
        if t == 0:
            return x
        if fast_b1 and not exact and self._can_fast_b1(
            x, mask, cache, position_ids, slot_ids, active_mask, valid_lengths
        ):
            return self._call_fast_b1(x, cache, already_mapped=already_mapped)
        slots = _slot_ids(slot_ids, b, cache.b_slots if cache is not None else b)
        if isinstance(mask, str):
            if mask not in ("causal", "left_padded_decode"):
                raise ValueError("unsupported QSA mask mode")
            mask = None
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[None, None]
            elif mask.ndim == 3:
                mask = mask[:, None]
            elif mask.ndim != 4:
                raise ValueError("attention mask must broadcast to [B,H,T,K]")
            if mask.dtype != mx.bool_ and not mx.issubdtype(mask.dtype, mx.floating):
                raise ValueError("attention mask must be boolean or floating")

        eff_lengths = _valid_lengths(valid_lengths, b, t, active_mask)
        active = [i for i, val in enumerate(eff_lengths) if val > 0]
        if len(active) != b:
            out = mx.zeros(x.shape, dtype=x.dtype)
            if active:
                rows = mx.array(active, dtype=mx.int32)
                submask = (
                    mask[rows]
                    if isinstance(mask, mx.array)
                    and mask.ndim == 4
                    and mask.shape[0] != 1
                    else mask
                )
                subpos = (
                    position_ids[..., rows, :]
                    if position_ids is not None and position_ids.ndim > 1
                    else position_ids
                )
                sub_lens = tuple(eff_lengths[i] for i in active)
                out[rows] = self(
                    x[rows],
                    submask,
                    cache,
                    subpos,
                    slot_ids=tuple(slots[i] for i in active)
                    if cache is not None
                    else None,
                    valid_lengths=sub_lens if any(val != t for val in sub_lens) else None,
                    already_mapped=already_mapped,
                )
            return out

        is_ragged = any(val != t for val in eff_lengths)
        starts = [0] * b if cache is None else [cache.offsets[s] for s in slots]
        padding = [0] * b if cache is None else [cache.left_padding[s] for s in slots]
        pre_len = 0 if cache is None else cache.shared_prefix_len
        row_ends = [start + val for start, val in zip(starts, eff_lengths)]
        key_len = max(row_ends)
        pad = mx.array(padding, dtype=mx.int32)
        columns = mx.array(starts, dtype=mx.int32)[:, None] + _steps(t)
        rope_delta = (
            int(getattr(cache, "rope_offset_delta", 0))
            if (cache is not None and slots == (0,))
            else 0
        )
        positions = (
            mx.maximum(columns - pad[:, None] + pre_len + rope_delta, 0)
            if position_ids is None
            else _position_ids(position_ids, b, t)
        )
        if mask is not None:
            mask = mask[..., : pre_len + key_len]

        projected = _project(x, self._projections(), self._packed, exact=exact)
        if (
            b == 1
            and positions.ndim == 2
            and "q" in projected
            and projected["q"].dtype == mx.bfloat16
            and projected["k"].dtype == mx.bfloat16
            and (self.n_heads, self.n_kv_heads, self.head_dim) == (16, 2, 256)
            and self.rotary_emb.dims == 64
            and self.q_norm.group_size is None
            and self.k_norm.group_size is None
            and self.q_norm.eps == self.k_norm.eps
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            q, gate, k = b1.qsa_prep_b1(
                projected["q"],
                projected["k"],
                self.q_norm.scale,
                self.k_norm.scale,
                self.rotary_emb._phase_inc_u32,
                positions[0],
                self.q_norm.eps,
            )
        else:
            if "query" in projected:
                q = projected["query"].reshape(b, t, self.n_heads, self.head_dim)
                gate = projected["gate"]
            else:
                q, gate = mx.split(
                    projected["q"].reshape(b, t, self.n_heads, -1), 2, axis=-1
                )
                gate = gate.reshape(b, t, -1)
            if exact and t > 1 and mx.default_device() != mx.gpu:
                # MLX CPU `mx.fast.rms_norm` can vary by 1 FP32 ULP across row counts
                # (flipping values on exact BF16 half-ULP ties); GPU path is unaffected.
                q_n = mx.concatenate(
                    [self.q_norm(q[:, j : j + 1]) for j in range(t)], axis=1
                )
                k_raw = projected["k"].reshape(b, t, self.n_kv_heads, self.head_dim)
                k = mx.concatenate(
                    [self.k_norm(k_raw[:, j : j + 1]) for j in range(t)], axis=1
                )
            else:
                q_n = self.q_norm(q)
                k = self.k_norm(
                    projected["k"].reshape(b, t, self.n_kv_heads, self.head_dim)
                )
            q = self.rotary_emb(q_n.transpose(0, 2, 1, 3), positions)
            k = self.rotary_emb(k.transpose(0, 2, 1, 3), positions).transpose(
                0, 2, 1, 3
            )
        v = projected["v"].reshape(k.shape)
        iq, ik = self.indexer.unpack(projected["index"])
        ratio = self.indexer.compress_ratio
        pre_comp = pre_len // ratio
        row_local_complete = [
            max(end - p, 0) // ratio for end, p in zip(row_ends, padding)
        ]
        row_complete = [pre_comp + c for c in row_local_complete]
        if exact and b == 1 and t > 1 and cache is not None and not is_ragged and pre_len == 0:
            if cache.compress_ratio != ratio:
                raise ValueError("QSA cache compression ratio differs from the indexer")
            # Append all T keys/values and newly completed pooled blocks once (0.0 ULP
            # identical to per-token appends; `fs-92i2` Part A Ring64 preserves live
            # `[start_0 - 32, start_0)` Hot32 entries across `T <= 33`). When all T verify
            # rows are strictly in the sparse QSA regime (`comp_0 > block_topk`, unmasked,
            # unpadded, and batched Split-K=8 zero-copy gather is active on Metal GPU),
            # collapse T serial select+gather launches into ONE batched `select`/`select_32b`
            # + ONE dual-sorted Split-K=8 `sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal`
            # (`fs-92i2` Part B) covering `bf16`/`q8`/`q4_quarot` with Hot32 ON/OFF and
            # per-row `[T]` window/tail bounds. Dense (`comp_0 <= block_topk`),
            # boundary-crossing, masked, padded, `reference_bf16 <= 8K`, CPU, and non-D256
            # shapes stay on the ordered singleton loop to preserve 0.0 ULP identity.
            slot_tuple = (slots[0],)
            slot_pad = padding[0]
            slot_pad_arr = mx.array([slot_pad], dtype=mx.int32)
            start_0 = starts[0]
            cache.append(
                k,
                v,
                ik,
                position_ids=positions,
                indexer=self.indexer,
                slot_ids=slot_tuple,
                already_mapped=already_mapped,
            )
            if cache._sparse is not None:
                cache.apply_alias_fence()
            q_cast = q.astype(cache.dtype)
            end_last = start_0 + t
            comp_0 = max(start_0 + 1 - slot_pad, 0) // ratio
            comp_end = max(end_last - slot_pad, 0) // ratio
            is_quant_bank = isinstance(cache.k_buf, tuple)
            if (
                comp_0 > self.indexer.block_topk
                and mask is None
                and slot_pad == 0
                and not (
                    not is_quant_bank
                    and self.reference_bf16
                    and (start_0 + 1) <= _MASKED_SDPA_MAX_KEYS
                )
                and can_use_qsa_zero_copy_block_gather_batched(
                    q_cast,
                    cache.k_buf,
                    cache.v_buf,
                    _zero_i32(),
                    ratio=ratio,
                    group_size=cache.group_size,
                )
            ):
                ends_all = columns + 1
                s0 = slot_tuple[0]
                if (
                    not (cache._transient_bf16_prefill and cache.pooled_keys.shape[1] > 0)
                    and (
                        cache.indexer_mode == "rb2_112_32b"
                        or slot_pad == 0
                    )
                    and self.indexer.can_use_32b(
                        cache._indexer_32b,
                        (comp_end,),
                        pos_ok=(cache._indexer_32b_slot_pos_ok[s0],),
                        slot_ids=slot_tuple,
                    )
                ):
                    assert cache._indexer_32b is not None
                    trace_selection(self.indexer, cache, packed=True)
                    selection = self.indexer.select_32b(
                        iq,
                        cache._indexer_32b,
                        positions,
                        ends_all,
                        slot_pad_arr,
                        end_last,
                        slot_ids=slot_tuple,
                        max_complete=comp_end,
                    )
                else:
                    pooled_bank = (
                        cache.pooled_keys
                        if cache.pooled_keys.shape[1] >= comp_end
                        else cache._ensure_pooled_bf16(self.indexer)
                    )
                    pooled_all = cache._select_rows(pooled_bank, slot_tuple, comp_end)
                    trace_selection(self.indexer, cache, packed=False)
                    selection = self.indexer.select(
                        iq,
                        pooled_all,
                        positions,
                        ends_all,
                        slot_pad_arr,
                        end_last,
                        complete_host=_host_complete_matrix(
                            (start_0,), (slot_pad,), t, ratio
                        ),
                    )
                sorted_blocks = mx.sort(selection.blocks, axis=-1)
                q_batched = mx.contiguous(q_cast[0].transpose(1, 0, 2))
                end_list = [start_0 + j + 1 for j in range(t)]
                tail_start_list = [
                    slot_pad + (max(end_j - slot_pad, 0) // ratio) * ratio
                    for end_j in end_list
                ]
                win_kw_b: dict[str, Any] = {}
                if is_quant_bank and cache.has_bf16_window:
                    sink_list: list[int] = []
                    h_start_list: list[int] = []
                    h_end_list: list[int] = []
                    any_win_b = False
                    for end_j in end_list:
                        s_l, h_s, h_e, any_w = cache._slot_bf16_window_bounds(
                            slot_tuple, end=end_j
                        )
                        sink_list.append(s_l[0])
                        h_start_list.append(h_s[0])
                        h_end_list.append(h_e[0])
                        if any_w:
                            any_win_b = True
                    if any_win_b:
                        win_kw_b = {
                            "k_sink_bf16": cache.k_sink_bf16,
                            "v_sink_bf16": cache.v_sink_bf16,
                            "k_hot_bf16": cache.k_hot_bf16,
                            "v_hot_bf16": cache.v_hot_bf16,
                            "sink_lens": mx.array(sink_list, dtype=mx.uint32),
                            "hot_starts": mx.array(h_start_list, dtype=mx.uint32),
                            "hot_ends": mx.array(h_end_list, dtype=mx.uint32),
                        }
                output = sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
                    q_batched,
                    cache.k_buf,
                    cache.v_buf,
                    mx.contiguous(sorted_blocks).reshape(t, -1),
                    mx.full((t,), s0, dtype=mx.uint32),
                    mx.full((t,), slot_pad, dtype=mx.uint32),
                    mx.array(tail_start_list, dtype=mx.uint32),
                    mx.array(end_list, dtype=mx.uint32),
                    bits=cache.kv_bits,
                    ratio=ratio,
                    num_splits=8,
                    use_quarot=cache.use_quarot,
                    **win_kw_b,
                ).reshape(1, t, self.n_heads * self.head_dim)
            else:
                step_outs = []
                for j in range(t):
                    pos_j = (
                        positions[..., j : j + 1]
                        if positions.ndim == 3
                        else positions[:, j : j + 1]
                    )
                    col_j = columns[:, j : j + 1]
                    q_j = q_cast[:, :, j : j + 1, :]
                    iq_j = iq[:, j : j + 1]
                    end_j = start_0 + j + 1
                    comp_j = max(end_j - slot_pad, 0) // ratio
                    if mask is None:
                        mask_j = None
                    else:
                        m_q = mask if int(mask.shape[-2]) == 1 else mask[:, :, j : j + 1, :]
                        mask_j = m_q if int(m_q.shape[-1]) == 1 else m_q[..., :end_j]
                    if comp_j <= self.indexer.block_topk:
                        if mask_j is None and slot_pad == 0:
                            causal_j = None
                        else:
                            keys_ax = _steps(end_j)
                            valid_j = (keys_ax >= slot_pad_arr[:, None, None]) & (
                                keys_ax <= col_j[..., None]
                            )
                            causal_j = _boolean_and_external(valid_j[:, None], mask_j)
                        if is_quant_bank and cache.has_bf16_window:
                            out_j = self._dense_quant_sdpa(
                                q_j,
                                cache,
                                slot_tuple,
                                end_j,
                                causal_j,
                                starts=(start_0 + j,),
                                paddings=(slot_pad,),
                                is_ragged=False,
                            )
                            assert isinstance(out_j, mx.array)
                        else:
                            k_dense = _map_bank(
                                cache.k_buf,
                                lambda bank: cache._select_rows(bank, slot_tuple, end_j).transpose(0, 2, 1, 3),
                            )
                            v_dense = _map_bank(
                                cache.v_buf,
                                lambda bank: cache._select_rows(bank, slot_tuple, end_j).transpose(0, 2, 1, 3),
                            )
                            out_j = self._sdpa(q_j, k_dense, v_dense, causal_j, cache)
                        if isinstance(causal_j, mx.array):
                            valid_m = (
                                causal_j if causal_j.dtype == mx.bool_ else causal_j != -mx.inf
                            )
                            out_j = mx.where(mx.any(valid_m, axis=-1, keepdims=True), out_j, 0)
                        step_outs.append(out_j.transpose(0, 2, 1, 3).reshape(1, 1, -1))
                    else:
                        ends_j = col_j + 1
                        s0 = slot_tuple[0]
                        if (
                            not (cache._transient_bf16_prefill and cache.pooled_keys.shape[1] > 0)
                            and (cache.indexer_mode == "rb2_112_32b" or slot_pad == 0)
                            and self.indexer.can_use_32b(
                                cache._indexer_32b,
                                (comp_j,),
                                pos_ok=(cache._indexer_32b_slot_pos_ok[s0],),
                                slot_ids=slot_tuple,
                            )
                        ):
                            assert cache._indexer_32b is not None
                            trace_selection(self.indexer, cache, packed=True)
                            sel_j = self.indexer.select_32b(
                                iq_j,
                                cache._indexer_32b,
                                pos_j,
                                ends_j,
                                slot_pad_arr,
                                end_j,
                                slot_ids=slot_tuple,
                                max_complete=comp_j,
                            )
                        else:
                            pooled_bank = (
                                cache.pooled_keys
                                if cache.pooled_keys.shape[1] >= comp_j
                                else cache._ensure_pooled_bf16(self.indexer)
                            )
                            pooled_j = cache._select_rows(pooled_bank, slot_tuple, comp_j)
                            trace_selection(self.indexer, cache, packed=False)
                            sel_j = self.indexer.select(
                                iq_j,
                                pooled_j,
                                pos_j,
                                ends_j,
                                slot_pad_arr,
                                end_j,
                                complete_host=comp_j,
                            )
                        if (
                            mask_j is None
                            and not is_quant_bank
                            and slot_pad == 0
                            and not (self.reference_bf16 and end_j <= _MASKED_SDPA_MAX_KEYS)
                            and can_use_qsa_zero_copy_block_gather(
                                q_j, cache.k_buf, cache.v_buf, sel_j.blocks, ratio=ratio
                            )
                        ):
                            sorted_blks_j = mx.sort(sel_j.blocks, axis=-1)
                            out_j = sparse_gather_sdpa_4d_th_qsa_blocks_metal(
                                q_j.reshape(self.n_heads, self.head_dim),
                                cache.k_buf,
                                cache.v_buf,
                                sorted_blks_j.reshape(-1),
                                tail_start=slot_pad + comp_j * ratio,
                                key_len=end_j,
                                ratio=ratio,
                                slot_id=slot_tuple[0],
                                pad_offset=slot_pad,
                                num_splits=8,
                            ).reshape(1, 1, self.n_heads * self.head_dim)
                        elif (
                            not is_quant_bank
                            and end_j <= _MASKED_SDPA_MAX_KEYS
                        ):
                            out_j = self._masked_dense(
                                q_j,
                                cache.k_buf,
                                cache.v_buf,
                                sel_j,
                                mask_j,
                                cache,
                                slot_tuple,
                                padded=bool(slot_pad),
                            )
                        elif (
                            mask_j is None
                            and not is_quant_bank
                            and can_use_qsa_zero_copy_block_gather(
                                q_j, cache.k_buf, cache.v_buf, sel_j.blocks, ratio=ratio
                            )
                        ):
                            sorted_blks_j = mx.sort(sel_j.blocks, axis=-1)
                            out_j = sparse_gather_sdpa_4d_th_qsa_blocks_metal(
                                q_j.reshape(self.n_heads, self.head_dim),
                                cache.k_buf,
                                cache.v_buf,
                                sorted_blks_j.reshape(-1),
                                tail_start=slot_pad + comp_j * ratio,
                                key_len=end_j,
                                ratio=ratio,
                                slot_id=slot_tuple[0],
                                pad_offset=slot_pad,
                                num_splits=8,
                            ).reshape(1, 1, self.n_heads * self.head_dim)
                        elif (
                            mask_j is None
                            and is_quant_bank
                            and can_use_qsa_zero_copy_block_gather_batched(
                                q_j,
                                cache.k_buf,
                                cache.v_buf,
                                sel_j.blocks,
                                ratio=ratio,
                                group_size=cache.group_size,
                            )
                        ):
                            sorted_blks_j = mx.sort(sel_j.blocks, axis=-1)
                            win_kw_j: dict[str, Any] = {}
                            if cache.has_bf16_window:
                                s_l, h_s, h_e, any_w = cache._slot_bf16_window_bounds(slot_tuple, end=end_j)
                                if any_w:
                                    win_kw_j = {
                                        "k_sink_bf16": cache.k_sink_bf16,
                                        "v_sink_bf16": cache.v_sink_bf16,
                                        "k_hot_bf16": cache.k_hot_bf16,
                                        "v_hot_bf16": cache.v_hot_bf16,
                                        "sink_lens": mx.array(s_l, dtype=mx.uint32),
                                        "hot_starts": mx.array(h_s, dtype=mx.uint32),
                                        "hot_ends": mx.array(h_e, dtype=mx.uint32),
                                    }
                            out_j = sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
                                mx.contiguous(q_j).reshape(1, self.n_heads, self.head_dim),
                                cache.k_buf,
                                cache.v_buf,
                                mx.contiguous(sorted_blks_j).reshape(1, -1),
                                mx.array([slot_tuple[0]], dtype=mx.uint32),
                                mx.array([slot_pad], dtype=mx.uint32),
                                mx.array([slot_pad + comp_j * ratio], dtype=mx.uint32),
                                mx.array([end_j], dtype=mx.uint32),
                                bits=cache.kv_bits,
                                ratio=ratio,
                                num_splits=8,
                                use_quarot=cache.use_quarot,
                                **win_kw_j,
                            ).reshape(1, 1, self.n_heads * self.head_dim)
                        else:
                            out_j = self._sparse(
                                q_j,
                                cache.k_buf,
                                cache.v_buf,
                                sel_j,
                                mask_j,
                                cache,
                                slot_tuple,
                            )
                        step_outs.append(out_j)
                output = mx.concatenate(step_outs, axis=1)
            gated_out = (
                b1.qsa_gate_b1(output, gate)
                if (
                    output.dtype == mx.bfloat16
                    and gate.dtype == mx.bfloat16
                    and output.size % 4 == 0
                    and mx.default_device() == mx.gpu
                    and mx.metal.is_available()
                )
                else output.astype(gate.dtype) * mx.sigmoid(gate)
            )
            return _exact_linear(self.o_proj, gated_out)

        if cache is not None:
            if cache.compress_ratio != ratio:
                raise ValueError("QSA cache compression ratio differs from the indexer")
            if fast_b1 and not is_ragged and not padding[0] and pre_len == 0:
                cache.append_b1(k, v, ik, self.indexer, already_mapped=already_mapped)
            else:
                cache.append(
                    k,
                    v,
                    ik,
                    position_ids=positions,
                    indexer=self.indexer,
                    slot_ids=slots,
                    valid_lengths=eff_lengths if is_ragged else None,
                    already_mapped=already_mapped,
                )
            if cache._sparse is not None:
                cache.apply_alias_fence()
            k, v = cache.k_buf, cache.v_buf
            q = q.astype(cache.dtype)

        sparse_idx = [
            i for i, comp in enumerate(row_complete) if comp > self.indexer.block_topk
        ]
        dense_idx = [
            i for i, comp in enumerate(row_complete) if comp <= self.indexer.block_topk
        ]

        def _slice_mask(sub_idx, sub_key_len):
            if mask is None:
                return None, None
            m_sub = (
                mask[mx.array(sub_idx, dtype=mx.int32)]
                if len(sub_idx) != b and mask.shape[0] != 1
                else mask
            )
            if int(m_sub.shape[-1]) == 1:
                return (m_sub if pre_len > 0 else None), m_sub
            if pre_len > 0:
                return m_sub[..., :pre_len], m_sub[..., pre_len : pre_len + sub_key_len]
            return None, m_sub[..., :sub_key_len]

        def _run_dense(sub_idx):
            all_rows = len(sub_idx) == b
            rows_mx = None if all_rows else mx.array(sub_idx, dtype=mx.int32)
            sub_b = len(sub_idx)
            sub_slots = slots if all_rows else tuple(slots[i] for i in sub_idx)
            sub_starts = [starts[i] for i in sub_idx]
            sub_pad_list = [padding[i] for i in sub_idx]
            sub_lens = [eff_lengths[i] for i in sub_idx]
            sub_key_len = max(row_ends[i] for i in sub_idx)
            sub_q = q if all_rows else q[rows_mx]
            sub_cols = columns if all_rows else columns[rows_mx]
            sub_pad = pad if all_rows else pad[rows_mx]
            sub_mask_pre, sub_mask = _slice_mask(sub_idx, sub_key_len)
            sub_ragged = any(val != t for val in sub_lens)
            is_quant_d = isinstance(k, tuple)

            def dense(bank):
                if cache is None:
                    selected = bank if all_rows else bank[rows_mx]
                    selected = selected[:, :sub_key_len]
                else:
                    selected = cache._select_rows(bank, sub_slots, sub_key_len)
                return selected.transpose(0, 2, 1, 3)

            if (
                sub_mask is None
                and not any(sub_pad_list)
                and not sub_ragged
                and min(sub_starts) == max(sub_starts)
            ):
                causal = "causal" if t > 1 else None
            else:
                keys_ax = _steps(sub_key_len)
                valid = (keys_ax >= sub_pad[:, None, None]) & (
                    keys_ax <= sub_cols[..., None]
                )
                if sub_ragged:
                    q_valid = _steps(t)[None, :] < mx.array(sub_lens, dtype=mx.int32)[:, None]
                    valid = valid & q_valid[..., None]
                causal = _boolean_and_external(valid[:, None], sub_mask)

            if cache is not None and pre_len > 0:
                use_qr = bool(is_quant_d and cache.use_quarot)
                q_work = get_hadamard_bank(self.head_dim).transform(sub_q, inverse=False) if use_qr else sub_q
                o_pre, lse_pre = self._attend_shared_prefix_dense(q_work, cache, mask_pre=sub_mask_pre)
                if is_quant_d:
                    loc_res = self._dense_quant_sdpa(
                        q_work,
                        cache,
                        sub_slots,
                        sub_key_len,
                        causal,
                        starts=sub_starts,
                        paddings=sub_pad_list,
                        is_ragged=sub_ragged,
                        return_lse=True,
                        q_already_rotated=True,
                    )
                    assert isinstance(loc_res, tuple)
                    o_loc, lse_loc = loc_res
                else:
                    o_loc, lse_loc = _bf16_sdpa_with_lse(
                        q_work, _map_bank(k, dense), _map_bank(v, dense), scale=self.scale, mask=causal
                    )
                out_sub = merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=sub_q.dtype)
                if use_qr:
                    out_sub = get_hadamard_bank(self.head_dim).transform(out_sub, inverse=True)
                if sub_ragged:
                    q_v = (_steps(t)[None, :] < mx.array(sub_lens, dtype=mx.int32)[:, None])[:, None, :, None]
                    out_sub = mx.where(q_v, out_sub, 0)
                return out_sub.transpose(0, 2, 1, 3).reshape(sub_b, t, -1)

            if cache is not None and is_quant_d and cache.has_bf16_window:
                out_sub = self._dense_quant_sdpa(
                    sub_q,
                    cache,
                    sub_slots,
                    sub_key_len,
                    causal,
                    starts=sub_starts,
                    paddings=sub_pad_list,
                    is_ragged=sub_ragged,
                )
                assert isinstance(out_sub, mx.array)
            else:
                out_sub = self._sdpa(
                    sub_q, _map_bank(k, dense), _map_bank(v, dense), causal, cache
                )
            if isinstance(causal, mx.array):
                valid = causal if causal.dtype == mx.bool_ else causal != -mx.inf
                out_sub = mx.where(mx.any(valid, axis=-1, keepdims=True), out_sub, 0)
            return out_sub.transpose(0, 2, 1, 3).reshape(sub_b, t, -1)

        def _run_sparse(sub_idx):
            all_rows = len(sub_idx) == b
            rows_mx = None if all_rows else mx.array(sub_idx, dtype=mx.int32)
            sub_b = len(sub_idx)
            sub_slots = slots if all_rows else tuple(slots[i] for i in sub_idx)
            sub_starts = [starts[i] for i in sub_idx]
            sub_pad_list = [padding[i] for i in sub_idx]
            sub_lens = [eff_lengths[i] for i in sub_idx]
            sub_ends_list = [row_ends[i] for i in sub_idx]
            sub_local_complete = max(row_local_complete[i] for i in sub_idx)
            sub_complete = max(row_complete[i] for i in sub_idx)
            sub_key_len = max(sub_ends_list)
            sub_q = q if all_rows else q[rows_mx]
            sub_iq = iq if all_rows else iq[rows_mx]
            sub_ik = ik if all_rows else ik[rows_mx]
            sub_pos = positions if all_rows else positions[..., rows_mx, :]
            sub_cols = columns if all_rows else columns[rows_mx]
            sub_pad = pad if all_rows else pad[rows_mx]
            sub_mask_pre, sub_mask = _slice_mask(sub_idx, sub_key_len)
            sub_ragged = any(val != t for val in sub_lens)
            sub_ends = sub_cols + 1
            if sub_ragged:
                sub_ends = mx.minimum(
                    sub_ends, mx.array(sub_ends_list, dtype=mx.int32)[:, None]
                )
            is_quant_bank = isinstance(k, tuple)

            if cache is not None and pre_len > 0:
                sp = cache._shared_prefix
                assert sp is not None
                if pre_len % ratio != 0:
                    raise ValueError(
                        f"Sparse QSA with attached shared prefix requires shared_prefix_len ({pre_len}) divisible by compress_ratio ({ratio})"
                    )
                pool_pre = mx.broadcast_to(sp.pooled_keys, (sub_b, pre_comp, cache.index_head_dim))
                if sub_local_complete > 0:
                    pool_loc = cache._select_rows(
                        cache._ensure_pooled_bf16(self.indexer), sub_slots, sub_local_complete
                    )
                    pool_all = mx.concatenate([pool_pre, pool_loc], axis=1)
                else:
                    pool_all = pool_pre
                tot_ends = sub_ends + pre_len
                trace_selection(self.indexer, cache, packed=False)
                sel_all = self.indexer.select(
                    sub_iq,
                    pool_all,
                    sub_pos,
                    tot_ends,
                    sub_pad,
                    pre_len + sub_key_len,
                    complete_host=_host_complete_matrix(
                        sub_starts,
                        sub_pad_list,
                        t,
                        ratio,
                        row_ends=sub_ends_list if sub_ragged else None,
                        pre_len=pre_len,
                    ),
                )
                pre_blks = mx.where(
                    (sel_all.blocks >= 0) & (sel_all.blocks < pre_comp),
                    sel_all.blocks,
                    mx.array(-1, dtype=mx.int32),
                )
                loc_blks = mx.where(
                    sel_all.blocks >= pre_comp,
                    sel_all.blocks - pre_comp,
                    mx.array(-1, dtype=mx.int32),
                )
                zeros_b = mx.zeros((sub_b,), dtype=mx.int32)
                pre_sel = QSASelection(
                    pre_blks,
                    mx.full((sub_b, t), pre_comp, dtype=mx.int32),
                    mx.full((sub_b, t), pre_len, dtype=mx.int32),
                    zeros_b,
                    ratio,
                    pre_len,
                )
                loc_comp_arr = mx.maximum(sub_ends - sub_pad[:, None], 0) // ratio
                loc_sel = QSASelection(
                    loc_blks,
                    loc_comp_arr,
                    sub_ends,
                    sub_pad,
                    ratio,
                    sub_key_len,
                )
                use_qr = bool(is_quant_bank and cache.use_quarot)
                q_work = get_hadamard_bank(self.head_dim).transform(sub_q, inverse=False) if use_qr else sub_q
                o_pre, lse_pre = self._sparse(
                    q_work,
                    sp.k,
                    sp.v,
                    pre_sel,
                    sub_mask_pre,
                    cache,
                    (0,) * sub_b,
                    return_lse=True,
                    q_already_rotated=True,
                    sp_override=sp,
                )
                o_loc, lse_loc = self._sparse(
                    q_work,
                    k,
                    v,
                    loc_sel,
                    sub_mask,
                    cache,
                    sub_slots,
                    return_lse=True,
                    q_already_rotated=True,
                )
                out_4d = merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=sub_q.dtype)
                if use_qr:
                    out_4d = get_hadamard_bank(self.head_dim).transform(out_4d, inverse=True)
                out_sub = out_4d.transpose(0, 2, 1, 3).reshape(sub_b, t, -1)
                if sub_ragged:
                    q_valid = _steps(t)[None, :] < mx.array(sub_lens, dtype=mx.int32)[:, None]
                    out_sub = mx.where(q_valid[..., None], out_sub, 0)
                return out_sub

            sub_row_complete = [row_complete[i] for i in sub_idx]
            use_transient_bf16 = bool(
                cache is not None
                and cache._transient_bf16_prefill
                and cache.pooled_keys.shape[1] > 0
            )
            if (
                not use_transient_bf16
                and cache is not None
                and (
                    cache.indexer_mode == "rb2_112_32b"
                    or all(p == 0 for p in sub_pad_list)
                )
                and self.indexer.can_use_32b(
                    cache._indexer_32b,
                    sub_row_complete,
                    pos_ok=[cache._indexer_32b_slot_pos_ok[s] for s in sub_slots],
                    slot_ids=sub_slots,
                )
            ):
                assert cache._indexer_32b is not None
                trace_selection(self.indexer, cache, packed=True)
                selection = self.indexer.select_32b(
                    sub_iq,
                    cache._indexer_32b,
                    sub_pos,
                    sub_ends,
                    sub_pad,
                    sub_key_len,
                    slot_ids=sub_slots,
                    max_complete=sub_complete,
                )
            else:
                pooled = (
                    self.indexer.pool(sub_ik, sub_pos)
                    if cache is None
                    else cache._select_rows(
                        cache.pooled_keys
                        if cache.pooled_keys.shape[1] >= sub_complete
                        else cache._ensure_pooled_bf16(self.indexer),
                        sub_slots,
                        sub_complete,
                    )
                )
                trace_selection(self.indexer, cache, packed=False)
                selection = self.indexer.select(
                    sub_iq,
                    pooled,
                    sub_pos,
                    sub_ends,
                    sub_pad,
                    sub_key_len,
                    complete_host=_host_complete_matrix(
                        sub_starts,
                        sub_pad_list,
                        t,
                        ratio,
                        row_ends=sub_ends_list if sub_ragged else None,
                    ),
                )
            kv_dtype = k[1].dtype if is_quant_bank else k.dtype
            v_dtype = v[1].dtype if isinstance(v, tuple) else v.dtype
            indexed_quant_ok = (not is_quant_bank) or (
                cache is not None
                and isinstance(v, tuple)
                and cache.group_size == 64
                and cache.kv_bits in (4, 8)
            )
            indexed_ok = (
                t > 1
                and sub_mask is None
                and self.head_dim == 256
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
                and indexed_quant_ok
                and sub_q.dtype == kv_dtype == v_dtype
                and sub_q.dtype in (mx.bfloat16, mx.float16)
            )
            bf16_sparse_ip = not (self.reference_bf16 and b == 1) and _should_use_bf16_sparse_indexed_prefill(
                indexed_ok=indexed_ok,
                is_quant_bank=is_quant_bank,
                exact=exact,
                has_cache=cache is not None,
                any_padded=any(sub_pad_list),
                sub_ragged=sub_ragged,
                q_dtype=sub_q.dtype,
                n_heads=self.n_heads,
                n_kv_heads=self.n_kv_heads,
                ratio=ratio,
                b=b,
                sub_b=sub_b,
                t=t,
                sub_key_len=sub_key_len,
            )
            # `fs-92i2` Part B: align unpadded `bf16` `exact=True, t == 1` (e.g. M-RoPE /
            # single-token exact verify) at `2K < L <= 8K` with `decode_b1` and batched
            # `exact=True` verify (`sparse_gather_sdpa_4d_th_qsa_blocks*_metal`, Split-K=8),
            # keeping `exact=False, fast_b1=False, t == 1` (`fs-h7eq`) and `reference_bf16`
            # on `_masked_dense`.
            bf16_exact_t1_gather = (
                exact
                and t == 1
                and not is_quant_bank
                and sub_mask is None
                and cache is not None
                and not any(sub_pad_list)
                and not (self.reference_bf16 and sub_key_len <= _MASKED_SDPA_MAX_KEYS)
                and (
                    (
                        len(sub_idx) == 1
                        and can_use_qsa_zero_copy_block_gather(
                            sub_q, k, v, selection.blocks, ratio=ratio
                        )
                    )
                    or can_use_qsa_zero_copy_block_gather_batched(
                        sub_q,
                        k,
                        v,
                        selection.blocks,
                        ratio=ratio,
                        group_size=cache.group_size,
                    )
                )
            )
            if (
                not is_quant_bank
                and not bf16_sparse_ip
                and not bf16_exact_t1_gather
                and sub_key_len <= _MASKED_SDPA_MAX_KEYS
                and t * sub_key_len <= _MASKED_SDPA_MAX_MASK_ELEMS
            ):
                k_src = k if (cache is not None or all_rows) else k[rows_mx, :sub_key_len]
                v_src = v if (cache is not None or all_rows) else v[rows_mx, :sub_key_len]
                out_sub = self._masked_dense(
                    sub_q,
                    k_src,
                    v_src,
                    selection,
                    sub_mask,
                    cache,
                    sub_slots,
                    padded=any(sub_pad_list),
                )
            elif indexed_ok:
                k_src = (
                    k
                    if (cache is not None or all_rows)
                    else _map_bank(k, lambda bank: bank[rows_mx, :sub_key_len])
                )
                v_src = (
                    v
                    if (cache is not None or all_rows)
                    else _map_bank(v, lambda bank: bank[rows_mx, :sub_key_len])
                )
                ip_win_kw: dict[str, Any] = {}
                if is_quant_bank and cache is not None and cache.has_bf16_window:
                    s_l, h_s, h_e, any_w = cache._slot_bf16_window_bounds(sub_slots, end=sub_key_len)
                    if any_w:
                        ip_win_kw = {
                            "k_sink_bf16": cache.k_sink_bf16,
                            "v_sink_bf16": cache.v_sink_bf16,
                            "k_hot_bf16": cache.k_hot_bf16,
                            "v_hot_bf16": cache.v_hot_bf16,
                            "sink_lens": mx.array(s_l, dtype=mx.int32),
                            "hot_starts": mx.array(h_s, dtype=mx.int32),
                            "hot_ends": mx.array(h_e, dtype=mx.int32),
                        }
                out_sub = indexed_prefill(
                    sub_q,
                    k_src,
                    v_src,
                    sub_slots if cache is not None else tuple(range(len(sub_idx))),
                    sub_ends,
                    sub_pad,
                    self.scale,
                    selection,
                    bits=cache.kv_bits if (is_quant_bank and cache is not None) else None,
                    use_quarot=bool(cache.use_quarot) if (is_quant_bank and cache is not None) else False,
                    **ip_win_kw,
                )
            elif (
                t == 1
                and len(sub_idx) == 1
                and sub_mask is None
                and cache is not None
                and not isinstance(k, tuple)
                and can_use_qsa_zero_copy_block_gather(
                    sub_q, k, v, selection.blocks, ratio=ratio
                )
            ):
                slot_0 = sub_slots[0]
                pad_0 = sub_pad_list[0]
                end_0 = sub_ends_list[0]
                sorted_blks = mx.sort(selection.blocks, axis=-1)
                out_sub = sparse_gather_sdpa_4d_th_qsa_blocks_metal(
                    mx.contiguous(sub_q).reshape(self.n_heads, self.head_dim),
                    k,
                    v,
                    mx.contiguous(sorted_blks).reshape(-1),
                    tail_start=pad_0 + sub_complete * ratio,
                    key_len=end_0,
                    ratio=ratio,
                    slot_id=slot_0,
                    pad_offset=pad_0,
                    num_splits=8,
                ).reshape(1, 1, self.n_heads * self.head_dim)
            elif (
                t == 1
                and sub_mask is None
                and cache is not None
                and can_use_qsa_zero_copy_block_gather_batched(
                    sub_q,
                    k,
                    v,
                    selection.blocks,
                    ratio=ratio,
                    group_size=cache.group_size,
                )
            ):
                sorted_blks = mx.sort(selection.blocks, axis=-1)
                tail_starts = [
                    sub_pad_list[i] + ((sub_ends_list[i] - sub_pad_list[i]) // ratio) * ratio
                    for i in range(sub_b)
                ]
                sp_win_kw: dict[str, Any] = {}
                if is_quant_bank and cache.has_bf16_window:
                    s_l, h_s, h_e, any_w = cache._slot_bf16_window_bounds(sub_slots, end=sub_key_len)
                    if any_w:
                        sp_win_kw = {
                            "k_sink_bf16": cache.k_sink_bf16,
                            "v_sink_bf16": cache.v_sink_bf16,
                            "k_hot_bf16": cache.k_hot_bf16,
                            "v_hot_bf16": cache.v_hot_bf16,
                            "sink_lens": mx.array(s_l, dtype=mx.uint32),
                            "hot_starts": mx.array(h_s, dtype=mx.uint32),
                            "hot_ends": mx.array(h_e, dtype=mx.uint32),
                        }
                out_sub = sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
                    mx.contiguous(sub_q).reshape(sub_b, self.n_heads, self.head_dim),
                    k,
                    v,
                    mx.contiguous(sorted_blks).reshape(sub_b, -1),
                    mx.array(sub_slots, dtype=mx.uint32),
                    mx.array(sub_pad_list, dtype=mx.uint32),
                    mx.array(tail_starts, dtype=mx.uint32),
                    mx.array(sub_ends_list, dtype=mx.uint32),
                    bits=cache.kv_bits,
                    ratio=ratio,
                    num_splits=8,
                    use_quarot=cache.use_quarot,
                    **sp_win_kw,
                ).reshape(sub_b, 1, self.n_heads * self.head_dim)
            else:
                k_src = k if (cache is not None or all_rows) else _map_bank(k, lambda bank: bank[rows_mx, :sub_key_len])
                v_src = v if (cache is not None or all_rows) else _map_bank(v, lambda bank: bank[rows_mx, :sub_key_len])
                out_sub = self._sparse(
                    sub_q, k_src, v_src, selection, sub_mask, cache, sub_slots
                )
            if sub_ragged:
                q_valid = _steps(t)[None, :] < mx.array(sub_lens, dtype=mx.int32)[:, None]
                out_sub = mx.where(q_valid[..., None], out_sub, 0)
            return out_sub

        if not sparse_idx:
            output = _run_dense(dense_idx)
        elif not dense_idx:
            output = _run_sparse(sparse_idx)
        else:
            dense_out = _run_dense(dense_idx)
            sparse_out = _run_sparse(sparse_idx)
            output = mx.zeros(
                (b, t, self.n_heads * self.head_dim), dtype=dense_out.dtype
            )
            output[mx.array(dense_idx, dtype=mx.int32)] = dense_out
            output[mx.array(sparse_idx, dtype=mx.int32)] = sparse_out.astype(
                output.dtype
            )

        gated_out = (
            b1.qsa_gate_b1(output, gate)
            if (
                output.dtype == mx.bfloat16
                and gate.dtype == mx.bfloat16
                and output.size % 4 == 0
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            )
            else output.astype(gate.dtype) * mx.sigmoid(gate)
        )
        projected_out = (
            _exact_linear(self.o_proj, gated_out) if exact else self.o_proj(gated_out)
        )
        if is_ragged:
            q_valid = _steps(t)[None, :] < mx.array(eff_lengths, dtype=mx.int32)[:, None]
            projected_out = mx.where(q_valid[..., None], projected_out, 0)
        return projected_out

    def forward_varlen(
        self,
        x: mx.array,
        cache: BatchQSAKVCache,
        *,
        slot_ids: Sequence[int],
        step_lens: Sequence[int],
        cu_seqlens: Sequence[int],
        flat_slot_arr: mx.array,
        flat_col_arr: mx.array,
        already_mapped: bool = False,
    ) -> mx.array:
        """Zero-pad packed-varlen QSA forward on `(1, n_tok, hidden_size)` across active slots."""
        _, n_tok, _ = x.shape
        b_act = len(slot_ids)
        if n_tok == 0 or b_act == 0:
            return x
        slots = _slot_ids(slot_ids, b_act, cache.b_slots)
        ratio = self.indexer.compress_ratio
        if cache.compress_ratio != ratio:
            raise ValueError("QSA cache compression ratio differs from the indexer")
        starts = [cache.offsets[s] for s in slots]
        padding = [cache.left_padding[s] for s in slots]
        pre_len = int(cache.shared_prefix_len)
        pre_comp = pre_len // ratio
        rope_delta = (
            int(getattr(cache, "rope_offset_delta", 0))
            if (b_act == 1 and slots == (0,))
            else 0
        )
        flat_rope_pos_list: list[int] = []
        for r in range(b_act):
            st_r = starts[r]
            pad_r = padding[r]
            lr = int(step_lens[r])
            base_pos = st_r - pad_r + pre_len + rope_delta
            for j in range(lr):
                p_j = base_pos + j
                flat_rope_pos_list.append(p_j if p_j > 0 else 0)
        positions = mx.array(flat_rope_pos_list, dtype=mx.int32)[None, :]

        projected = _project(x, self._projections(), self._packed, exact=False)
        if (
            "q" in projected
            and projected["q"].dtype == mx.bfloat16
            and projected["k"].dtype == mx.bfloat16
            and (self.n_heads, self.n_kv_heads, self.head_dim) == (16, 2, 256)
            and self.rotary_emb.dims == 64
            and self.q_norm.group_size is None
            and self.k_norm.group_size is None
            and self.q_norm.eps == self.k_norm.eps
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            q, gate, k = b1.qsa_prep_b1(
                projected["q"],
                projected["k"],
                self.q_norm.scale,
                self.k_norm.scale,
                self.rotary_emb._phase_inc_u32,
                positions[0],
                self.q_norm.eps,
            )
        else:
            if "query" in projected:
                q_raw = projected["query"].reshape(1, n_tok, self.n_heads, self.head_dim)
                gate = projected["gate"]
            else:
                q_raw, gate = mx.split(
                    projected["q"].reshape(1, n_tok, self.n_heads, -1), 2, axis=-1
                )
                gate = gate.reshape(1, n_tok, -1)
            q_n = self.q_norm(q_raw)
            k_n = self.k_norm(
                projected["k"].reshape(1, n_tok, self.n_kv_heads, self.head_dim)
            )
            q = self.rotary_emb(q_n.transpose(0, 2, 1, 3), positions)
            k = self.rotary_emb(k_n.transpose(0, 2, 1, 3), positions).transpose(0, 2, 1, 3)
        v = projected["v"].reshape(k.shape)
        iq, ik = self.indexer.unpack(projected["index"])

        cache.append_varlen(
            k[0],
            v[0],
            ik[0],
            slots=slots,
            step_lens=step_lens,
            cu_seqlens=cu_seqlens,
            flat_slot_arr=flat_slot_arr,
            flat_col_arr=flat_col_arr,
            flat_pos_arr=positions[0],
            indexer=self.indexer,
            already_mapped=already_mapped,
        )
        if cache._sparse is not None:
            cache.apply_alias_fence()
        k_bank, v_bank = cache.k_buf, cache.v_buf
        q = q.astype(cache.dtype)
        is_quant_bank = isinstance(k_bank, tuple)
        block_topk = self.indexer.block_topk

        # Partition into contiguous Dense and Sparse spans (splitting any boundary-crossing slot cleanly).
        # Each span tuple: (tok_start, tok_end, sid, start_col, pad_col, is_prefix_split)
        dense_spans: list[tuple[int, int, int, int, int, bool]] = []
        sparse_spans: list[tuple[int, int, int, int, int, bool]] = []
        for r in range(b_act):
            s0, s1 = int(cu_seqlens[r]), int(cu_seqlens[r + 1])
            lr = s1 - s0
            sid = slots[r]
            st = starts[r]
            pad_r = padding[r]
            comp_first = pre_comp + max(st + 1 - pad_r, 0) // ratio
            comp_last = pre_comp + max(st + lr - pad_r, 0) // ratio
            if comp_last <= block_topk:
                dense_spans.append((s0, s1, sid, st, pad_r, False))
            elif comp_first > block_topk:
                sparse_spans.append((s0, s1, sid, st, pad_r, False))
            else:
                split_j = 0
                for j in range(lr):
                    if pre_comp + max(st + j + 1 - pad_r, 0) // ratio <= block_topk:
                        split_j = j + 1
                    else:
                        break
                if split_j > 0:
                    dense_spans.append((s0, s0 + split_j, sid, st, pad_r, True))
                if split_j < lr:
                    sparse_spans.append((s0 + split_j, s1, sid, st + split_j, pad_r, False))

        span_outputs: list[tuple[int, mx.array]] = []

        def _gather_q_spans(
            group: list[tuple[int, int, int, int, int, bool]], span_len: int
        ) -> mx.array:
            if len(group) == 1:
                a0, a1 = group[0][0], group[0][1]
                return q[:, :, a0:a1, :]
            idx_list: list[int] = []
            for a0, a1, _, _, _, _ in group:
                idx_list.extend(range(a0, a1))
            idx_mx = mx.array(idx_list, dtype=mx.int32)
            return (
                mx.take(q[0], idx_mx, axis=1)
                .reshape(self.n_heads, len(group), span_len, self.head_dim)
                .transpose(1, 0, 2, 3)
            )

        def _gather_1d_spans(
            arr_1_ntok: mx.array,
            group: list[tuple[int, int, int, int, int, bool]],
            span_len: int,
        ) -> mx.array:
            if len(group) == 1:
                a0, a1 = group[0][0], group[0][1]
                return arr_1_ntok[:, a0:a1]
            idx_list: list[int] = []
            for a0, a1, _, _, _, _ in group:
                idx_list.extend(range(a0, a1))
            idx_mx = mx.array(idx_list, dtype=mx.int32)
            tail_shape = arr_1_ntok.shape[2:]
            return mx.take(arr_1_ntok[0], idx_mx, axis=0).reshape(
                len(group), span_len, *tail_shape
            )

        def _run_dense_group(
            group: list[tuple[int, int, int, int, int, bool]], span_len: int
        ) -> mx.array:
            sub_b = len(group)
            sub_slots = tuple(sp[2] for sp in group)
            sub_starts = [sp[3] for sp in group]
            sub_pads = [sp[4] for sp in group]
            sub_ends = [st + span_len for st in sub_starts]
            sub_key_len = max(sub_ends)
            sub_q = _gather_q_spans(group, span_len)

            def dense(bank):
                return cache._select_rows(bank, sub_slots, sub_key_len).transpose(0, 2, 1, 3)

            if not any(sub_pads) and min(sub_starts) == max(sub_starts):
                causal: str | mx.array | None = "causal" if span_len > 1 else None
            else:
                sub_cols = mx.array(sub_starts, dtype=mx.int32)[:, None] + _steps(span_len)
                sub_pad_arr = mx.array(sub_pads, dtype=mx.int32)
                keys_ax = _steps(sub_key_len)
                valid = (keys_ax >= sub_pad_arr[:, None, None]) & (
                    keys_ax <= sub_cols[..., None]
                )
                causal = _boolean_and_external(valid[:, None], None)

            if pre_len > 0:
                use_qr = bool(is_quant_bank and cache.use_quarot)
                q_work = (
                    get_hadamard_bank(self.head_dim).transform(sub_q, inverse=False)
                    if use_qr
                    else sub_q
                )
                o_pre, lse_pre = self._attend_shared_prefix_dense(q_work, cache, mask_pre=None)
                if is_quant_bank:
                    loc_res = self._dense_quant_sdpa(
                        q_work,
                        cache,
                        sub_slots,
                        sub_key_len,
                        causal,
                        starts=sub_starts,
                        paddings=sub_pads,
                        is_ragged=False,
                        return_lse=True,
                        q_already_rotated=True,
                    )
                    assert isinstance(loc_res, tuple)
                    o_loc, lse_loc = loc_res
                else:
                    o_loc, lse_loc = _bf16_sdpa_with_lse(
                        q_work,
                        _map_bank(k_bank, dense),
                        _map_bank(v_bank, dense),
                        scale=self.scale,
                        mask=causal,
                    )
                out_sub = merge_attention_lse_log2(
                    o_pre, lse_pre, o_loc, lse_loc, out_dtype=sub_q.dtype
                )
                if use_qr:
                    out_sub = get_hadamard_bank(self.head_dim).transform(out_sub, inverse=True)
                return out_sub.transpose(0, 2, 1, 3).reshape(sub_b, span_len, -1)

            if is_quant_bank and cache.has_bf16_window:
                out_sub = self._dense_quant_sdpa(
                    sub_q,
                    cache,
                    sub_slots,
                    sub_key_len,
                    causal,
                    starts=sub_starts,
                    paddings=sub_pads,
                    is_ragged=False,
                )
                assert isinstance(out_sub, mx.array)
            else:
                out_sub = self._sdpa(
                    sub_q,
                    _map_bank(k_bank, dense),
                    _map_bank(v_bank, dense),
                    causal,
                    cache,
                )
            if isinstance(causal, mx.array):
                valid_m = causal if causal.dtype == mx.bool_ else causal != -mx.inf
                out_sub = mx.where(mx.any(valid_m, axis=-1, keepdims=True), out_sub, 0)
            return out_sub.transpose(0, 2, 1, 3).reshape(sub_b, span_len, -1)

        if dense_spans:
            # Keep boundary-crossing prefix splits isolated so `_slot_bf16_window_bounds(..., end=sub_key_len)`
            # clamps strictly to the split's exact end position when Hot32 is active.
            dense_groups: dict[tuple[int, int], list[tuple[int, int, int, int, int, bool]]] = {}
            split_uid = 0
            for sp in dense_spans:
                span_len = sp[1] - sp[0]
                if sp[5]:
                    split_uid += 1
                    key = (span_len, split_uid)
                else:
                    key = (span_len, 0)
                dense_groups.setdefault(key, []).append(sp)
            for (span_len, _), group in dense_groups.items():
                out_g = _run_dense_group(group, span_len)
                for j, sp in enumerate(group):
                    span_outputs.append((sp[0], out_g[j]))

        if sparse_spans:
            sparse_by_len: dict[int, list[tuple[int, int, int, int, int, bool]]] = {}
            for sp in sparse_spans:
                sparse_by_len.setdefault(sp[1] - sp[0], []).append(sp)
            max_sp_end = max(sp[3] + (sp[1] - sp[0]) for sp in sparse_spans)
            can_batched_gather = bool(
                pre_len == 0
                and not (
                    not is_quant_bank
                    and self.reference_bf16
                    and b_act == 1
                    and max_sp_end <= _MASKED_SDPA_MAX_KEYS
                )
                and can_use_qsa_zero_copy_block_gather_batched(
                    q,
                    k_bank,
                    v_bank,
                    _zero_i32(),
                    ratio=ratio,
                    group_size=cache.group_size,
                )
            )
            if can_batched_gather:
                q_tok_parts: list[mx.array] = []
                blk_parts: list[mx.array] = []
                tok_slots_u32: list[int] = []
                tok_pads_u32: list[int] = []
                tok_tails_u32: list[int] = []
                tok_ends_u32: list[int] = []
                tok_sinks_u32: list[int] = []
                tok_hstarts_u32: list[int] = []
                tok_hends_u32: list[int] = []
                any_win_sp = False
                ordered_sp_meta: list[tuple[int, int]] = []
                use_transient_bf16 = bool(
                    cache._transient_bf16_prefill and cache.pooled_keys.shape[1] > 0
                )
                for span_len, group in sparse_by_len.items():
                    sub_slots = tuple(sp[2] for sp in group)
                    sub_starts = [sp[3] for sp in group]
                    sub_pads = [sp[4] for sp in group]
                    sub_ends_list = [st + span_len for st in sub_starts]
                    sub_row_complete = [
                        max(end_i - pad_i, 0) // ratio
                        for end_i, pad_i in zip(sub_ends_list, sub_pads)
                    ]
                    sub_complete = max(sub_row_complete)
                    sub_key_len = max(sub_ends_list)
                    sub_iq = _gather_1d_spans(iq, group, span_len)
                    sub_pos = _gather_1d_spans(positions, group, span_len)
                    sub_cols = mx.array(sub_starts, dtype=mx.int32)[:, None] + _steps(span_len)
                    sub_ends_mx = sub_cols + 1
                    sub_pad_mx = mx.array(sub_pads, dtype=mx.int32)
                    if (
                        not use_transient_bf16
                        and (
                            cache.indexer_mode == "rb2_112_32b"
                            or all(p == 0 for p in sub_pads)
                        )
                        and self.indexer.can_use_32b(
                            cache._indexer_32b,
                            sub_row_complete,
                            pos_ok=[cache._indexer_32b_slot_pos_ok[s] for s in sub_slots],
                            slot_ids=sub_slots,
                        )
                    ):
                        assert cache._indexer_32b is not None
                        trace_selection(self.indexer, cache, packed=True)
                        sel_g = self.indexer.select_32b(
                            sub_iq,
                            cache._indexer_32b,
                            sub_pos,
                            sub_ends_mx,
                            sub_pad_mx,
                            sub_key_len,
                            slot_ids=sub_slots,
                            max_complete=sub_complete,
                        )
                    else:
                        pooled_bank = (
                            cache.pooled_keys
                            if cache.pooled_keys.shape[1] >= sub_complete
                            else cache._ensure_pooled_bf16(self.indexer)
                        )
                        pooled_g = cache._select_rows(pooled_bank, sub_slots, sub_complete)
                        trace_selection(self.indexer, cache, packed=False)
                        sel_g = self.indexer.select(
                            sub_iq,
                            pooled_g,
                            sub_pos,
                            sub_ends_mx,
                            sub_pad_mx,
                            sub_key_len,
                            complete_host=_host_complete_matrix(
                                sub_starts, sub_pads, span_len, ratio
                            ),
                        )
                    sorted_blks_g = mx.sort(sel_g.blocks, axis=-1).reshape(
                        len(group) * span_len, -1
                    )
                    blk_parts.append(sorted_blks_g)
                    sub_q = _gather_q_spans(group, span_len)
                    q_tok_parts.append(
                        sub_q.transpose(0, 2, 1, 3).reshape(
                            len(group) * span_len, self.n_heads, self.head_dim
                        )
                    )
                    for sp in group:
                        a0, a1, sid, st, pad_r, _ = sp
                        ordered_sp_meta.append((a0, a1 - a0))
                        for j in range(a1 - a0):
                            end_j = st + j + 1
                            tok_slots_u32.append(sid)
                            tok_pads_u32.append(pad_r)
                            tok_tails_u32.append(
                                pad_r + (max(end_j - pad_r, 0) // ratio) * ratio
                            )
                            tok_ends_u32.append(end_j)
                            if is_quant_bank and cache.has_bf16_window:
                                s_l, h_s, h_e, any_w = cache._slot_bf16_window_bounds(
                                    (sid,), end=end_j
                                )
                                tok_sinks_u32.append(s_l[0])
                                tok_hstarts_u32.append(h_s[0])
                                tok_hends_u32.append(h_e[0])
                                if any_w:
                                    any_win_sp = True
                q_all_sp = (
                    q_tok_parts[0]
                    if len(q_tok_parts) == 1
                    else mx.concatenate(q_tok_parts, axis=0)
                )
                blks_all_sp = (
                    blk_parts[0]
                    if len(blk_parts) == 1
                    else mx.concatenate(blk_parts, axis=0)
                )
                win_kw_sp: dict[str, Any] = {}
                if is_quant_bank and cache.has_bf16_window and any_win_sp:
                    win_kw_sp = {
                        "k_sink_bf16": cache.k_sink_bf16,
                        "v_sink_bf16": cache.v_sink_bf16,
                        "k_hot_bf16": cache.k_hot_bf16,
                        "v_hot_bf16": cache.v_hot_bf16,
                        "sink_lens": mx.array(tok_sinks_u32, dtype=mx.uint32),
                        "hot_starts": mx.array(tok_hstarts_u32, dtype=mx.uint32),
                        "hot_ends": mx.array(tok_hends_u32, dtype=mx.uint32),
                    }
                out_sp_flat = sparse_gather_sdpa_4d_th_qsa_blocks_batched_metal(
                    mx.contiguous(q_all_sp),
                    k_bank,
                    v_bank,
                    mx.contiguous(blks_all_sp),
                    mx.array(tok_slots_u32, dtype=mx.uint32),
                    mx.array(tok_pads_u32, dtype=mx.uint32),
                    mx.array(tok_tails_u32, dtype=mx.uint32),
                    mx.array(tok_ends_u32, dtype=mx.uint32),
                    bits=cache.kv_bits,
                    ratio=ratio,
                    num_splits=8,
                    use_quarot=cache.use_quarot,
                    **win_kw_sp,
                ).reshape(len(tok_ends_u32), self.n_heads * self.head_dim)
                cursor = 0
                for a0, slen in ordered_sp_meta:
                    span_outputs.append((a0, out_sp_flat[cursor : cursor + slen]))
                    cursor += slen
            else:
                use_transient_bf16 = bool(
                    cache._transient_bf16_prefill and cache.pooled_keys.shape[1] > 0
                )
                for span_len, group in sparse_by_len.items():
                    sub_b = len(group)
                    sub_slots = tuple(sp[2] for sp in group)
                    sub_starts = [sp[3] for sp in group]
                    sub_pads = [sp[4] for sp in group]
                    sub_ends_list = [st + span_len for st in sub_starts]
                    sub_local_complete_list = [
                        max(end_i - pad_i, 0) // ratio
                        for end_i, pad_i in zip(sub_ends_list, sub_pads)
                    ]
                    sub_local_complete = max(sub_local_complete_list)
                    sub_row_complete = [pre_comp + c for c in sub_local_complete_list]
                    sub_complete = max(sub_row_complete)
                    sub_key_len = max(sub_ends_list)
                    sub_q = _gather_q_spans(group, span_len)
                    sub_iq = _gather_1d_spans(iq, group, span_len)
                    sub_pos = _gather_1d_spans(positions, group, span_len)
                    sub_cols = mx.array(sub_starts, dtype=mx.int32)[:, None] + _steps(span_len)
                    sub_ends_mx = sub_cols + 1
                    sub_pad_mx = mx.array(sub_pads, dtype=mx.int32)

                    if pre_len > 0:
                        sp_pref = cache._shared_prefix
                        assert sp_pref is not None
                        if pre_len % ratio != 0:
                            raise ValueError(
                                f"Sparse QSA with attached shared prefix requires shared_prefix_len ({pre_len}) divisible by compress_ratio ({ratio})"
                            )
                        pool_pre = mx.broadcast_to(
                            sp_pref.pooled_keys, (sub_b, pre_comp, cache.index_head_dim)
                        )
                        if sub_local_complete > 0:
                            pool_loc = cache._select_rows(
                                cache._ensure_pooled_bf16(self.indexer),
                                sub_slots,
                                sub_local_complete,
                            )
                            pool_all = mx.concatenate([pool_pre, pool_loc], axis=1)
                        else:
                            pool_all = pool_pre
                        tot_ends = sub_ends_mx + pre_len
                        trace_selection(self.indexer, cache, packed=False)
                        sel_all = self.indexer.select(
                            sub_iq,
                            pool_all,
                            sub_pos,
                            tot_ends,
                            sub_pad_mx,
                            pre_len + sub_key_len,
                            complete_host=_host_complete_matrix(
                                sub_starts, sub_pads, span_len, ratio, pre_len=pre_len
                            ),
                        )
                        pre_blks = mx.where(
                            (sel_all.blocks >= 0) & (sel_all.blocks < pre_comp),
                            sel_all.blocks,
                            mx.array(-1, dtype=mx.int32),
                        )
                        loc_blks = mx.where(
                            sel_all.blocks >= pre_comp,
                            sel_all.blocks - pre_comp,
                            mx.array(-1, dtype=mx.int32),
                        )
                        zeros_b = mx.zeros((sub_b,), dtype=mx.int32)
                        pre_sel = QSASelection(
                            pre_blks,
                            mx.full((sub_b, span_len), pre_comp, dtype=mx.int32),
                            mx.full((sub_b, span_len), pre_len, dtype=mx.int32),
                            zeros_b,
                            ratio,
                            pre_len,
                        )
                        loc_comp_arr = mx.maximum(sub_ends_mx - sub_pad_mx[:, None], 0) // ratio
                        loc_sel = QSASelection(
                            loc_blks,
                            loc_comp_arr,
                            sub_ends_mx,
                            sub_pad_mx,
                            ratio,
                            sub_key_len,
                        )
                        use_qr = bool(is_quant_bank and cache.use_quarot)
                        q_work = (
                            get_hadamard_bank(self.head_dim).transform(sub_q, inverse=False)
                            if use_qr
                            else sub_q
                        )
                        o_pre, lse_pre = self._sparse(
                            q_work,
                            sp_pref.k,
                            sp_pref.v,
                            pre_sel,
                            None,
                            cache,
                            (0,) * sub_b,
                            return_lse=True,
                            q_already_rotated=True,
                            sp_override=sp_pref,
                        )
                        o_loc, lse_loc = self._sparse(
                            q_work,
                            k_bank,
                            v_bank,
                            loc_sel,
                            None,
                            cache,
                            sub_slots,
                            return_lse=True,
                            q_already_rotated=True,
                        )
                        out_4d = merge_attention_lse_log2(
                            o_pre, lse_pre, o_loc, lse_loc, out_dtype=sub_q.dtype
                        )
                        if use_qr:
                            out_4d = get_hadamard_bank(self.head_dim).transform(
                                out_4d, inverse=True
                            )
                        out_g = out_4d.transpose(0, 2, 1, 3).reshape(sub_b, span_len, -1)
                    else:
                        if (
                            not use_transient_bf16
                            and (
                                cache.indexer_mode == "rb2_112_32b"
                                or all(p == 0 for p in sub_pads)
                            )
                            and self.indexer.can_use_32b(
                                cache._indexer_32b,
                                sub_row_complete,
                                pos_ok=[cache._indexer_32b_slot_pos_ok[s] for s in sub_slots],
                                slot_ids=sub_slots,
                            )
                        ):
                            assert cache._indexer_32b is not None
                            trace_selection(self.indexer, cache, packed=True)
                            selection = self.indexer.select_32b(
                                sub_iq,
                                cache._indexer_32b,
                                sub_pos,
                                sub_ends_mx,
                                sub_pad_mx,
                                sub_key_len,
                                slot_ids=sub_slots,
                                max_complete=sub_complete,
                            )
                        else:
                            pooled_bank = (
                                cache.pooled_keys
                                if cache.pooled_keys.shape[1] >= sub_complete
                                else cache._ensure_pooled_bf16(self.indexer)
                            )
                            pooled = cache._select_rows(pooled_bank, sub_slots, sub_complete)
                            trace_selection(self.indexer, cache, packed=False)
                            selection = self.indexer.select(
                                sub_iq,
                                pooled,
                                sub_pos,
                                sub_ends_mx,
                                sub_pad_mx,
                                sub_key_len,
                                complete_host=_host_complete_matrix(
                                    sub_starts, sub_pads, span_len, ratio
                                ),
                            )
                        if (
                            not is_quant_bank
                            and sub_key_len <= _MASKED_SDPA_MAX_KEYS
                            and span_len * sub_key_len <= _MASKED_SDPA_MAX_MASK_ELEMS
                        ):
                            out_g = self._masked_dense(
                                sub_q,
                                k_bank,
                                v_bank,
                                selection,
                                None,
                                cache,
                                sub_slots,
                                padded=any(sub_pads),
                            )
                        else:
                            out_g = self._sparse(
                                sub_q,
                                k_bank,
                                v_bank,
                                selection,
                                None,
                                cache,
                                sub_slots,
                            )
                    for j, sp in enumerate(group):
                        span_outputs.append((sp[0], out_g[j]))

        span_outputs.sort(key=lambda item: item[0])
        ordered_parts = [part for _, part in span_outputs]
        output = (
            ordered_parts[0][None, :, :]
            if len(ordered_parts) == 1
            else mx.concatenate(ordered_parts, axis=0)[None, :, :]
        )
        gated_out = (
            b1.qsa_gate_b1(output, gate)
            if (
                output.dtype == mx.bfloat16
                and gate.dtype == mx.bfloat16
                and output.size % 4 == 0
                and mx.default_device() == mx.gpu
                and mx.metal.is_available()
            )
            else output.astype(gate.dtype) * mx.sigmoid(gate)
        )
        return self.o_proj(gated_out)
