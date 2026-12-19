"""Unified-memory in-place full-LRU MoE slab for 24 GB Apple Silicon hosts.

Offloads all `E` routed MoE experts behind a fixed-capacity `[S, ...]` Metal
slab per layer (`S < E`). When the router picks an expert that is not yet in
the slab, the missed expert is copied straight from `SafeTensorMMap` into the
LRU victim slot via MLX's writable unified-memory buffer protocol (~0.05 ms,
zero extra allocation, zero `mx.concatenate`), so every decode step (`B=1..32`)
still executes a single `mx.gather_qmm` per layer with 0.0 ULP bit-exact parity
against fully resident `_SwitchGLU`.
"""

from abc import ABC
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait as wait_futures
from contextlib import ExitStack, nullcontext
import ctypes
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import mlx.core as mx
import numpy as np

from fast_shared.gdn_kernels import fused_swiglu
from fast_shared.hw_check import host_phys_memory_gib

from ._head import restore_fp8
from .ple import SafeTensorMMap, _DTYPES

DEFAULT_24GB_OFFLOAD_RATIO = 0.20
MAX_OFFLOAD_RATIO = 0.75
DEFAULT_IO_WORKERS = 4
# Half-life ~22.8 steps vs legacy 0.995 (~138.6 steps) stale-frequency inertia under multi-domain shifts.
DEFAULT_LFU_DECAY: float = 0.970
_SMALL_READ_BUNDLE_BYTES = 65536
_MAX_PENDING_OUTS = 8
_DEFAULT_STAGING_CAP_BYTES = 64 << 20


def _call_omx_staging_hook(pool: Any, hook_name: str, fallback_method: str) -> None:
    """Invoke `fast_shared.xort_io` pool staging lifecycle hook lazily without eager import."""
    mod = sys.modules.get("fast_shared.xort_io")
    if mod is not None:
        hook = getattr(mod, hook_name, None)
        if callable(hook):
            hook(pool)
            return
    state = getattr(pool, "_omx_staging_state", None)
    if state is not None:
        fn = getattr(state, fallback_method, None)
        if callable(fn):
            fn()


def _io_worker_qos() -> None:
    if sys.platform == "darwin":
        try:
            # QOS_CLASS_USER_INITIATED (0x19) favors P-cores for cold-miss NVMe fills.
            fn = ctypes.CDLL(None).pthread_set_qos_class_self_np
            fn.argtypes = [ctypes.c_uint, ctypes.c_int]
            fn.restype = ctypes.c_int
            fn(0x19, 0)
        except (OSError, AttributeError):
            pass

_KIND_TO_MX = {
    "U8": mx.uint8,
    "U16": mx.uint16,
    "U32": mx.uint32,
    "I32": mx.int32,
    "BF16": mx.bfloat16,
    "F16": mx.float16,
    "F32": mx.float32,
    "F8_E4M3": mx.uint8,
}


def resolve_cold_expert_offload_ratio(
    ratio: str | float | bool | None = "auto",
    *,
    host_ram_gib: float | None = None,
    num_experts: int | None = None,
    model_weight_gb: float | None = None,
) -> float:
    """Resolve `cold_expert_offload_ratio` to a float in `[0.0, 0.75]`.

    Validates `model_weight_gb` (and `host_ram_gib`) unconditionally when provided (must be
    finite `> 0`; rejects `bool`, `NaN`, `Inf`, and `<= 0`). Honors host-bucket-aware
    ASMO Row 42 (`fs-dti9`/`fs-0rb0`): when `ratio == 'auto'` and `model_weight_gb` is
    provided, compares against `resolve_resident_fit_threshold_gb(host_ram_bytes)` (`~5.48 GiB`
    on 8 GB, `~11.24 GiB` on 16 GB, `~17.00 GiB` on 24 GB, `~25.87 GiB` on 36 GB, `~34.59 GiB`
    on 48 GB) so resident-fitting checkpoints never incur offload overhead while oversized
    checkpoints offload cleanly on every RAM tier.
    """
    mw_f: float | None = None
    if model_weight_gb is not None:
        if isinstance(model_weight_gb, (bool, np.bool_)):
            raise ValueError(f"model_weight_gb must be finite > 0, got {model_weight_gb!r}")
        try:
            mw_f = float(model_weight_gb)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"model_weight_gb must be finite > 0, got {model_weight_gb!r}") from exc
        if not math.isfinite(mw_f) or mw_f <= 0.0:
            raise ValueError(f"model_weight_gb must be finite > 0, got {model_weight_gb!r}")
    ram_f: float | None = None
    if host_ram_gib is not None:
        if isinstance(host_ram_gib, (bool, np.bool_)):
            raise ValueError(f"host_ram_gib must be finite > 0, got {host_ram_gib!r}")
        try:
            ram_f = float(host_ram_gib)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"host_ram_gib must be finite > 0, got {host_ram_gib!r}") from exc
        if not math.isfinite(ram_f) or ram_f <= 0.0:
            raise ValueError(f"host_ram_gib must be finite > 0, got {host_ram_gib!r}")
    if ratio is None or ratio is False or ratio == "off":
        return 0.0
    if isinstance(ratio, bool):
        raise ValueError(
            "cold_expert_offload_ratio must be 'auto', 'off', False, None, or a float in [0.0, 0.75]"
        )
    if isinstance(ratio, str):
        norm = ratio.strip().lower()
        if norm in ("off", "none", "false", "0", "0.0"):
            return 0.0
        if norm == "auto":
            ram = host_phys_memory_gib(default=48.0) if ram_f is None else ram_f
            if num_experts is not None and num_experts < 16:
                return 0.0
            if mw_f is not None:
                from fast_shared.uma_arena_governor import (
                    BYTES_PER_GIB,
                    resolve_resident_fit_threshold_gb,
                )

                cutoff_gb = resolve_resident_fit_threshold_gb(
                    int(round(ram * BYTES_PER_GIB)),
                    cap_at_row42=False,
                )
                if mw_f <= cutoff_gb:
                    return 0.0
                needed = (mw_f - cutoff_gb) / mw_f
                return float(min(MAX_OFFLOAD_RATIO, max(DEFAULT_24GB_OFFLOAD_RATIO, needed)))
            if ram <= 24.5:
                return DEFAULT_24GB_OFFLOAD_RATIO
            return 0.0
        try:
            val = float(norm)
        except ValueError as exc:
            raise ValueError(
                f"cold_expert_offload_ratio must be 'auto', 'off', or a float in [0.0, 0.75], got {ratio!r}"
            ) from exc
    else:
        val = float(ratio)
    if not math.isfinite(val) or val < 0.0 or val > MAX_OFFLOAD_RATIO:
        raise ValueError(
            f"cold_expert_offload_ratio must be in [0.0, {MAX_OFFLOAD_RATIO}], got {ratio!r}"
        )
    return val


def slab_capacity_for_ratio(num_experts: int, ratio: float) -> int:
    """Compute resident LRU slab capacity `S` for `num_experts` and offload `ratio`."""
    if num_experts < 1:
        raise ValueError("num_experts must be positive")
    if ratio <= 0.0 or num_experts < 2:
        return int(num_experts)
    cold_count = max(1, min(num_experts - 1, int(round(num_experts * ratio))))
    return int(num_experts - cold_count)


def select_hot_expert_ids(
    num_experts: int,
    ratio: float,
    *,
    hot_expert_ids: Sequence[int] | None = None,
) -> np.ndarray:
    """Return strictly sorted `int32` expert IDs (used for optional slab prewarming)."""
    if num_experts < 1:
        raise ValueError("num_experts must be positive")
    if hot_expert_ids is not None:
        ids = np.asarray(list(hot_expert_ids), dtype=np.int64)
        if (
            ids.ndim != 1
            or ids.size == 0
            or ids.size > num_experts
            or np.any((ids < 0) | (ids >= num_experts))
            or len(np.unique(ids)) != ids.size
        ):
            raise ValueError(
                f"hot_expert_ids must contain 1..{num_experts} unique IDs in [0, {num_experts})"
            )
        return np.sort(ids).astype(np.int32, copy=False)
    cap = slab_capacity_for_ratio(num_experts, ratio)
    return np.arange(cap, dtype=np.int32)


def _array_from_numpy(buf: np.ndarray, kind: str) -> mx.array:
    arr = mx.array(buf)
    return arr.view(mx.bfloat16) if kind == "BF16" else arr


def _writable_view(arr: mx.array) -> tuple[np.ndarray, mx.array]:
    """Return a writable NumPy view into `arr`'s unified memory plus its owning alias."""
    if arr.dtype == mx.bfloat16:
        alias = arr.view(mx.uint16)
        view = np.frombuffer(alias, dtype=np.uint16).reshape(arr.shape)
        return view, alias
    dt_map = {
        mx.uint32: np.uint32,
        mx.uint16: np.uint16,
        mx.uint8: np.uint8,
        mx.int32: np.int32,
        mx.float16: np.float16,
        mx.float32: np.float32,
    }
    dt = dt_map.get(arr.dtype)
    if dt is None:
        raise TypeError(f"Unsupported slab array dtype for unified-memory write: {arr.dtype}")
    view = np.frombuffer(arr, dtype=dt).reshape(arr.shape)
    return view, arr


class _ColdExpertProjection:
    """Overflow projection used only when one prefill chunk needs > S unique experts."""

    __slots__ = ("weight", "scales", "biases", "spec")

    def __init__(
        self,
        weight: mx.array,
        *,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        spec: Mapping[str, Any] | None = None,
    ):
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.spec = dict(spec) if spec is not None else None

    def __call__(self, x, lhs, rhs, *, sorted_indices=True):
        if self.spec is not None:
            return mx.gather_qmm(
                x,
                self.weight,
                self.scales,
                self.biases,
                lhs_indices=lhs,
                rhs_indices=rhs,
                sorted_indices=sorted_indices,
                **self.spec,
            )
        weight = self.weight.swapaxes(-1, -2)
        out_dtype = mx.result_type(x.dtype, weight.dtype)
        if mx.default_device() == mx.cpu:
            x, weight = x.astype(mx.float32), weight.astype(mx.float32)
        return mx.gather_mm(
            x,
            weight,
            lhs_indices=lhs,
            rhs_indices=rhs,
            sorted_indices=sorted_indices,
        ).astype(out_dtype)


class ColdExpertLayerStore:
    """Fixed-capacity `[S, ...]` unified-memory LRU slab for one decoder layer."""

    def __init__(
        self,
        pool: "ExpertOffloadPool",
        layer_idx: int,
        *,
        num_experts: int,
        slab_capacity: int,
        gate_up_mode: str,
        gate_up_ranges: Mapping[str, Any],
        down_mode: str,
        down_ranges: Mapping[str, Any],
        gate_up_spec: Mapping[str, Any] | None = None,
        down_spec: Mapping[str, Any] | None = None,
        fp8_block_size: tuple[int, int] | None = None,
    ):
        self.pool = pool
        self.layer_idx = int(layer_idx)
        self.num_experts = int(num_experts)
        self.slab_capacity = int(slab_capacity)
        self.hot_count = self.slab_capacity
        self.cold_count = self.num_experts - self.slab_capacity
        self._gate_up_mode = gate_up_mode
        self._gate_up_ranges = gate_up_ranges
        self._down_mode = down_mode
        self._down_ranges = down_ranges
        self.gate_up_spec = dict(gate_up_spec) if gate_up_spec is not None else None
        self.down_spec = dict(down_spec) if down_spec is not None else None
        self.fp8_block_size = fp8_block_size

        self.slot_of = np.full(self.num_experts, -1, dtype=np.int32)
        self._lru: OrderedDict[int, int] = OrderedDict()
        self._eviction_policy: str = pool.eviction_policy
        self._lfu_decay: float = pool.lfu_decay
        self._lfu_decay_interval: int = pool.lfu_decay_interval
        self._freq = np.zeros(self.num_experts, dtype=np.float32)
        self._access_steps: int = 0
        self._next_free_slot = 0
        self._free_slots: list[int] = []
        self._pending_outs: list[mx.array] = []
        self._closed: bool = False
        self.bytes_read: int = 0

        self._gu_views: dict[str, np.ndarray] = {}
        self._dn_views: dict[str, np.ndarray] = {}
        self._view_aliases: list[mx.array] = []
        self._split_gate_rows: dict[str, int] = {}
        self._gu_has_fp8 = False
        self._dn_has_fp8 = False

        gu_specs, self._gu_has_fp8, self._split_gate_rows = self._slab_field_specs(
            self._gate_up_mode, self._gate_up_ranges
        )
        dn_specs, self._dn_has_fp8, _ = self._slab_field_specs(
            self._down_mode, self._down_ranges
        )
        self.bytes_per_expert = int(
            sum(
                math.prod(row_shape) * int(dtype.size)
                for row_shape, dtype in (*gu_specs.values(), *dn_specs.values())
            )
        )
        self.resident_cold_nbytes = int(self.slab_capacity * self.bytes_per_expert)
        self.full_cold_nbytes = int(self.num_experts * self.bytes_per_expert)
        self.offloaded_cold_nbytes = int(self.cold_count * self.bytes_per_expert)

    def _pool_lock_ctx(self):
        lock = getattr(self.pool, "_lock", None)
        return lock if lock is not None else nullcontext()

    def _flush_pending_outs(self) -> None:
        """Evaluate and clear all pending lazy outputs that reference this layer's slab."""
        if self._pending_outs:
            mx.eval(*self._pending_outs)  # guard: allow-eval
            self._pending_outs.clear()

    def _drain_current_thread_pending_outs(self, *, best_effort: bool = False) -> None:
        """Per-element drain after batch flush hits cross-thread stream mismatch."""
        if len(self._pending_outs) <= 1:
            return
        deferred: list[mx.array] = []
        for arr in self._pending_outs:
            try:
                mx.eval(arr)  # guard: allow-eval
            except RuntimeError as item_exc:
                if "in current thread" in str(item_exc):
                    deferred.append(arr)
                elif not best_effort:
                    raise
            except Exception:
                if not best_effort:
                    raise
        self._pending_outs = deferred

    def _record_pending_out(self, out: mx.array) -> None:
        """Track a lazy output reading this layer's slab; flush when reaching bounded cap."""
        self._pending_outs.append(out)
        if len(self._pending_outs) >= _MAX_PENDING_OUTS:
            self._flush_pending_outs()

    def _slab_field_specs(self, mode: str, ranges: Mapping[str, Any]):
        """Return `(field -> (row_shape, mx_dtype), has_fp8, split_rows)`."""
        if mode == "split_stacked":
            g_map = ranges["gate_proj"]
            u_map = ranges["up_proj"]
            has_fp8 = "weight_scale_inv" in g_map or "weight_scale_inv" in u_map
            specs = {}
            split_rows = {}
            for field, g_tr in g_map.items():
                if field == "weight_scale_inv":
                    continue
                u_tr = u_map[field]
                g_rows = g_tr.shape[1]
                u_rows = u_tr.shape[1]
                row_shape = (g_rows + u_rows, *g_tr.shape[2:])
                dtype = mx.bfloat16 if (has_fp8 and field == "weight") else _KIND_TO_MX[g_tr.kind]
                specs[field] = (row_shape, dtype)
                split_rows[field] = g_rows
            return specs, has_fp8, split_rows
        if mode == "fused_stacked" or mode == "stacked":
            has_fp8 = "weight_scale_inv" in ranges
            specs = {}
            for field, tr in ranges.items():
                if field == "weight_scale_inv":
                    continue
                dtype = mx.bfloat16 if (has_fp8 and field == "weight") else _KIND_TO_MX[tr.kind]
                specs[field] = (tr.shape[1:], dtype)
            return specs, has_fp8, {}
        if mode == "per_expert":
            if "gate_proj" in ranges and "up_proj" in ranges:
                g0 = next(iter(ranges["gate_proj"].values()))
                u0 = next(iter(ranges["up_proj"].values()))
                has_fp8 = "weight_scale_inv" in g0 or "weight_scale_inv" in u0
                specs = {}
                split_rows = {}
                for field, g_tr in g0.items():
                    if field == "weight_scale_inv":
                        continue
                    u_tr = u0[field]
                    g_rows = g_tr.shape[0]
                    u_rows = u_tr.shape[0]
                    row_shape = (g_rows + u_rows, *g_tr.shape[1:])
                    dtype = mx.bfloat16 if (has_fp8 and field == "weight") else _KIND_TO_MX[g_tr.kind]
                    specs[field] = (row_shape, dtype)
                    split_rows[field] = g_rows
                return specs, has_fp8, split_rows
            d0 = next(iter(ranges.values()))
            has_fp8 = "weight_scale_inv" in d0
            specs = {}
            for field, tr in d0.items():
                if field == "weight_scale_inv":
                    continue
                dtype = mx.bfloat16 if (has_fp8 and field == "weight") else _KIND_TO_MX[tr.kind]
                specs[field] = (tr.shape, dtype)
            return specs, has_fp8, {}
        raise ValueError(f"Unsupported offload layout mode: {mode!r}")

    def allocate_and_bind_slab(
        self, switch_glu, *, prewarm_ids: Sequence[int] | None = None
    ) -> None:
        """Allocate standalone `[S, ...]` Metal buffers and bind writable unified-memory views."""
        with self._pool_lock_ctx():
            if self._closed:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: Cannot bind a closed ColdExpertLayerStore"
                )
            if getattr(self.pool, "_closed", False):
                raise RuntimeError(
                    f"Layer {self.layer_idx}: Cannot bind ColdExpertLayerStore to a closed offload pool"
                )
            self._flush_pending_outs()
            self.slot_of.fill(-1)
            self._lru.clear()
            self._free_slots.clear()
            self._next_free_slot = 0
            self._freq.fill(0.0)
            self._access_steps = 0
            gu_specs, self._gu_has_fp8, self._split_gate_rows = self._slab_field_specs(
                self._gate_up_mode, self._gate_up_ranges
            )
            dn_specs, self._dn_has_fp8, _ = self._slab_field_specs(
                self._down_mode, self._down_ranges
            )

            to_eval: list[mx.array] = []
            switch_glu.gate_up_proj.spec = self.gate_up_spec
            for field, (row_shape, dtype) in gu_specs.items():
                buf = mx.zeros((self.slab_capacity, *row_shape), dtype=dtype)
                switch_glu.gate_up_proj[field] = buf
                to_eval.append(buf)

            switch_glu.down_proj.spec = self.down_spec
            for field, (row_shape, dtype) in dn_specs.items():
                buf = mx.zeros((self.slab_capacity, *row_shape), dtype=dtype)
                switch_glu.down_proj[field] = buf
                to_eval.append(buf)

            mx.eval(*to_eval)  # guard: allow-eval

            self._gu_views.clear()
            self._dn_views.clear()
            self._view_aliases.clear()
            for field in gu_specs:
                view, alias = _writable_view(switch_glu.gate_up_proj[field])
                self._gu_views[field] = view
                self._view_aliases.append(alias)
            for field in dn_specs:
                view, alias = _writable_view(switch_glu.down_proj[field])
                self._dn_views[field] = view
                self._view_aliases.append(alias)

            if not self.pool.use_mmap and self.pool.io_workers > 1:
                # Pre-create the worker pool outside the first cold-miss latency path.
                self.pool._io_pool_for_process()

            if prewarm_ids is not None:
                prewarm_pairs: list[tuple[int, int]] = []
                seen_pw: set[int] = set()
                next_slot = self._next_free_slot
                reused_free: list[int] = []
                for eid in prewarm_ids:
                    ei = int(eid)
                    if self.slot_of[ei] >= 0 or ei in seen_pw:
                        continue
                    if len(reused_free) < len(self._free_slots):
                        slot = self._free_slots[len(self._free_slots) - 1 - len(reused_free)]
                        reused_free.append(slot)
                    elif next_slot < self.slab_capacity:
                        slot = next_slot
                        next_slot += 1
                    else:
                        break
                    seen_pw.add(ei)
                    prewarm_pairs.append((ei, slot))
                if prewarm_pairs:
                    self._load_experts_into_slots(prewarm_pairs)
                    if reused_free:
                        del self._free_slots[len(self._free_slots) - len(reused_free) :]
                    self._next_free_slot = next_slot
                    for ei, slot in prewarm_pairs:
                        self.slot_of[ei] = slot
                        self._lru[ei] = slot
                        self._freq[ei] = 1.0

    def _collect_slot_read_ops(
        self, ei: int, slot: int
    ) -> list[tuple[int, Any, int | None, np.ndarray]]:
        """Collect disjoint `(nbytes, SafeTensorRange, row_or_none, dst)` reads for one expert."""
        ops: list[tuple[int, Any, int | None, np.ndarray]] = []
        if not self._gu_has_fp8:
            if self._gate_up_mode == "split_stacked":
                g_map = self._gate_up_ranges["gate_proj"]
                u_map = self._gate_up_ranges["up_proj"]
                for field, dst in self._gu_views.items():
                    g_rows = self._split_gate_rows[field]
                    g_tr = g_map[field]
                    u_tr = u_map[field]
                    ops.append((g_tr.row_bytes, g_tr, ei, dst[slot, :g_rows]))
                    ops.append((u_tr.row_bytes, u_tr, ei, dst[slot, g_rows:]))
            elif self._gate_up_mode == "fused_stacked":
                for field, dst in self._gu_views.items():
                    tr = self._gate_up_ranges[field]
                    ops.append((tr.row_bytes, tr, ei, dst[slot]))
            elif self._gate_up_mode == "per_expert":
                g_e = self._gate_up_ranges["gate_proj"][ei]
                u_e = self._gate_up_ranges["up_proj"][ei]
                for field, dst in self._gu_views.items():
                    g_rows = self._split_gate_rows[field]
                    g_tr = g_e[field]
                    u_tr = u_e[field]
                    ops.append((dst[slot, :g_rows].nbytes, g_tr, None, dst[slot, :g_rows]))
                    ops.append((dst[slot, g_rows:].nbytes, u_tr, None, dst[slot, g_rows:]))
            else:
                raise ValueError(f"Unknown gate_up offload mode: {self._gate_up_mode!r}")

        if not self._dn_has_fp8:
            if self._down_mode == "stacked":
                for field, dst in self._dn_views.items():
                    tr = self._down_ranges[field]
                    ops.append((tr.row_bytes, tr, ei, dst[slot]))
            elif self._down_mode == "per_expert":
                d_e = self._down_ranges[ei]
                for field, dst in self._dn_views.items():
                    tr = d_e[field]
                    ops.append((dst[slot].nbytes, tr, None, dst[slot]))
            else:
                raise ValueError(f"Unknown down offload mode: {self._down_mode!r}")
        return ops

    @staticmethod
    def _run_read_batch(ops: Sequence[tuple[int, Any, int | None, np.ndarray]]) -> None:
        for _, tr, row, dst in ops:
            if row is None:
                tr.read_all_into(dst)
            else:
                tr.read_row_into(row, dst)

    def _execute_read_ops(
        self, ops: list[tuple[int, Any, int | None, np.ndarray]]
    ) -> None:
        if not ops:
            return
        total_b = sum(int(op[0]) for op in ops)
        pool = self.pool
        if pool.use_mmap or pool.io_workers <= 1 or len(ops) <= 1:
            self._run_read_batch(ops)
            self.bytes_read += total_b
            return
        # Partition into large individual weight reads + bundled small scale/bias tasks
        # so 4T F_NOCACHE os.pread saturates NVMe queue depth even for M=1 split-9 misses.
        large_tasks: list[list[tuple[int, Any, int | None, np.ndarray]]] = []
        small_ops: list[tuple[int, Any, int | None, np.ndarray]] = []
        for op in ops:
            if op[0] >= _SMALL_READ_BUNDLE_BYTES:
                large_tasks.append([op])
            else:
                small_ops.append(op)
        large_tasks.sort(key=lambda t: t[0][0], reverse=True)
        tasks = large_tasks
        if small_ops:
            # Keep small-op buckets <= 6 ops so multi-expert misses never form a serial tail straggler
            # while M=1 split-9 (3 big weights + 6 small scales/biases) maps cleanly to 4 balanced tasks.
            max_ops_per_bucket = 6
            n_small_buckets = max(
                (len(small_ops) + max_ops_per_bucket - 1) // max_ops_per_bucket,
                1 if len(large_tasks) >= pool.io_workers - 1 else min(
                    len(small_ops), max(1, pool.io_workers - len(large_tasks))
                ),
            )
            step = (len(small_ops) + n_small_buckets - 1) // n_small_buckets
            for i in range(0, len(small_ops), step):
                tasks.append(small_ops[i : i + step])
        if len(tasks) <= 1:
            self._run_read_batch(ops)
            self.bytes_read += total_b
            return
        executor = pool._io_pool_for_process()
        futs = [executor.submit(self._run_read_batch, batch) for batch in tasks]
        wait_futures(futs)
        for fut in futs:
            fut.result()
        self.bytes_read += total_b

    def _load_fp8_for_pairs(self, pairs: Sequence[tuple[int, int]]) -> None:
        if not (self._gu_has_fp8 or self._dn_has_fp8) or not pairs:
            return
        for ei, slot in pairs:
            if self._gu_has_fp8:
                gu_fields, _ = self._read_projection_fields(
                    np.asarray([ei], dtype=np.int32), read_down=False
                )
                w_u16 = np.asarray(gu_fields["weight"].view(mx.uint16))
                np.copyto(self._gu_views["weight"][slot], w_u16[0])
            if self._dn_has_fp8:
                _, dn_fields = self._read_projection_fields(
                    np.asarray([ei], dtype=np.int32), read_gate_up=False
                )
                w_u16 = np.asarray(dn_fields["weight"].view(mx.uint16))
                np.copyto(self._dn_views["weight"][slot], w_u16[0])

    def _collect_sidecar_targets(self, slot: int) -> dict[str, np.ndarray]:
        """Map canonical `.experts` sidecar subtensor names to writable slab views for `slot`."""
        targets: dict[str, np.ndarray] = {}
        if self._gate_up_mode in ("split_stacked", "per_expert"):
            for field, dst in self._gu_views.items():
                g_rows = self._split_gate_rows[field]
                targets[f"gate_proj.{field}"] = dst[slot, :g_rows]
                targets[f"up_proj.{field}"] = dst[slot, g_rows:]
        elif self._gate_up_mode == "fused_stacked":
            for field, dst in self._gu_views.items():
                targets[f"gate_up_proj.{field}"] = dst[slot]
        else:
            raise ValueError(f"Unknown gate_up offload mode: {self._gate_up_mode!r}")

        if self._down_mode in ("stacked", "per_expert"):
            for field, dst in self._dn_views.items():
                targets[f"down_proj.{field}"] = dst[slot]
        else:
            raise ValueError(f"Unknown down offload mode: {self._down_mode!r}")
        return targets

    def _load_experts_into_slots(self, pairs: Sequence[tuple[int, int]]) -> None:
        reader = getattr(self.pool, "sidecar_reader", None)
        sidecar_pairs: list[tuple[int, int]] = []
        fallback_pairs: list[tuple[int, int]] = []
        if reader is not None and not (self._gu_has_fp8 or self._dn_has_fp8):
            for ei, slot in pairs:
                if reader.has_expert(self.layer_idx, ei):
                    sidecar_pairs.append((ei, slot))
                else:
                    fallback_pairs.append((ei, slot))
        else:
            fallback_pairs = list(pairs)

        if sidecar_pairs:
            def _load_one(ei_slot: tuple[int, int]) -> int:
                ei_i, slot_i = ei_slot
                targets = self._collect_sidecar_targets(slot_i)
                return int(reader.read_expert_into_views(self.layer_idx, ei_i, targets))

            pool = self.pool
            if pool.use_mmap or pool.io_workers <= 1 or len(sidecar_pairs) <= 1:
                total_sc_bytes = sum(_load_one(p) for p in sidecar_pairs)
            else:
                executor = pool._io_pool_for_process()
                futs = [executor.submit(_load_one, p) for p in sidecar_pairs]
                wait_futures(futs)
                total_sc_bytes = sum(fut.result() for fut in futs)
            self.bytes_read += total_sc_bytes

        if fallback_pairs:
            ops: list[tuple[int, Any, int | None, np.ndarray]] = []
            for ei, slot in fallback_pairs:
                ops.extend(self._collect_slot_read_ops(ei, slot))
            self._execute_read_ops(ops)
            self._load_fp8_for_pairs(fallback_pairs)

    def load_expert_into_slot(self, eid: int, slot: int) -> None:
        """Copy expert `eid` straight from `SafeTensorMMap` into unified-memory slab `slot`."""
        with self._pool_lock_ctx():
            if self._closed or getattr(self.pool, "_closed", False):
                raise RuntimeError(
                    f"Layer {self.layer_idx}: ColdExpertLayerStore is closed"
                )
            if not self._gu_views or not self._dn_views:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: ColdExpertLayerStore slab is not bound"
                )
            self._flush_pending_outs()
            self._load_experts_into_slots([(int(eid), int(slot))])

    def _select_victim(self, pin_set: set[int]) -> int:
        """Select an unpinned resident victim via DecayingLFU (with LRU tie-break) or LRU."""
        if self._eviction_policy == "lru":
            for cand in self._lru:
                if cand not in pin_set:
                    return cand
            raise RuntimeError("LRU slab invariant violated: no evictable slot")
        victim = -1
        victim_score = math.inf
        freq = self._freq
        for cand in self._lru:
            if cand not in pin_set:
                sc = float(freq[cand])
                if sc < victim_score:
                    victim = cand
                    victim_score = sc
                    if sc == 0.0:
                        break
        if victim < 0:
            raise RuntimeError("DecayingLFU slab invariant violated: no evictable slot")
        return victim

    def ensure_experts(
        self, experts_np: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Ensure requested experts are resident in the slab; return `(slots_np, overflow_ids)`."""
        with self._pool_lock_ctx():
            if self._closed or getattr(self.pool, "_closed", False):
                raise RuntimeError(
                    f"Layer {self.layer_idx}: ColdExpertLayerStore is closed"
                )
            if not self._gu_views or not self._dn_views:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: ColdExpertLayerStore slab is not bound"
                )
            pool = self.pool
            uniq = np.unique(experts_np)
            if self._eviction_policy == "decaying_lfu":
                self._access_steps += 1
                if self._access_steps >= self._lfu_decay_interval:
                    self._freq *= self._lfu_decay
                    self._access_steps = 0
                if uniq.size:
                    self._freq[uniq] += 1.0
            slots_u = self.slot_of[uniq]
            miss_mask = slots_u < 0
            if not np.any(miss_mask):
                pool.all_hit_calls += 1
                for e in uniq:
                    self._lru.move_to_end(int(e))
                return self.slot_of[experts_np], None

            pool.miss_calls += 1
            # Coherency barrier: guarantee EVERY prior lazy Metal/CPU read from this layer's slab
            # has finished before CPU overwrites any victim slot in unified memory.
            self._flush_pending_outs()

            hits = uniq[~miss_mask]
            misses = uniq[miss_mask]
            pin_set: set[int] = set()
            for e in hits:
                ei = int(e)
                self._lru.move_to_end(ei)
                pin_set.add(ei)

            max_load = self.slab_capacity - len(pin_set)
            if misses.size <= max_load:
                to_load = misses
                overflow = None
            else:
                pool.overflow_calls += 1
                to_load = misses[:max_load]
                overflow = misses[max_load:]

            if to_load.size:
                t0 = time.perf_counter()
                load_pairs: list[tuple[int, int]] = []
                for e in to_load:
                    ei = int(e)
                    if self._free_slots:
                        slot = self._free_slots.pop()
                    elif self._next_free_slot < self.slab_capacity:
                        slot = self._next_free_slot
                        self._next_free_slot += 1
                    else:
                        victim = self._select_victim(pin_set)
                        slot = self._lru.pop(victim)
                        self.slot_of[victim] = -1
                        pool.evictions += 1
                    load_pairs.append((ei, slot))
                    pin_set.add(ei)
                try:
                    self._load_experts_into_slots(load_pairs)
                except BaseException:
                    # Victim slots may be partially overwritten; return all target slots to free list
                    # without marking failed loads resident so no slab slot is leaked or corrupted.
                    for _, slot in load_pairs:
                        self._free_slots.append(slot)
                    raise
                for ei, slot in load_pairs:
                    self.slot_of[ei] = slot
                    self._lru[ei] = slot
                pool.experts_loaded += int(to_load.size)
                pool.load_seconds += time.perf_counter() - t0

            return self.slot_of[experts_np], overflow

    def _read_stacked_fields(
        self, ranges: Mapping[str, Any], cold_ids: np.ndarray
    ) -> dict[str, mx.array]:
        count = int(cold_ids.size)
        out: dict[str, mx.array] = {}
        read_bytes = 0
        for field, tr in ranges.items():
            dt = np.dtype(_DTYPES[tr.kind])
            buf = np.empty((count, *tr.shape[1:]), dtype=dt)
            for k, eid in enumerate(cold_ids):
                tr.read_row_into(int(eid), buf[k])
            read_bytes += int(buf.nbytes)
            out[field] = _array_from_numpy(buf, tr.kind)
        self.bytes_read += read_bytes
        return self._decode_fp8_batch(out)

    def _read_split_stacked_fields(
        self,
        gate_ranges: Mapping[str, Any],
        up_ranges: Mapping[str, Any],
        cold_ids: np.ndarray,
    ) -> dict[str, mx.array]:
        count = int(cold_ids.size)
        if "weight_scale_inv" in gate_ranges or "weight_scale_inv" in up_ranges:
            gate = self._read_stacked_fields(gate_ranges, cold_ids)
            up = self._read_stacked_fields(up_ranges, cold_ids)
            return {
                field: mx.concatenate((gate[field], up[field]), axis=-2)
                for field in gate
            }
        out: dict[str, mx.array] = {}
        read_bytes = 0
        for field, g_tr in gate_ranges.items():
            u_tr = up_ranges[field]
            dt = np.dtype(_DTYPES[g_tr.kind])
            g_rows = g_tr.shape[1]
            u_rows = u_tr.shape[1]
            tail_shape = g_tr.shape[2:]
            buf = np.empty((count, g_rows + u_rows, *tail_shape), dtype=dt)
            for k, eid in enumerate(cold_ids):
                ei = int(eid)
                g_tr.read_row_into(ei, buf[k, :g_rows])
                u_tr.read_row_into(ei, buf[k, g_rows:])
            read_bytes += int(buf.nbytes)
            out[field] = _array_from_numpy(buf, g_tr.kind)
        self.bytes_read += read_bytes
        return out

    def _read_per_expert_fields(
        self,
        by_expert: Mapping[int, Mapping[str, Any]],
        cold_ids: np.ndarray,
    ) -> dict[str, mx.array]:
        count = int(cold_ids.size)
        first = by_expert[int(cold_ids[0])]
        out: dict[str, mx.array] = {}
        read_bytes = 0
        for field, sample_tr in first.items():
            dt = np.dtype(_DTYPES[sample_tr.kind])
            buf = np.empty((count, *sample_tr.shape), dtype=dt)
            for k, eid in enumerate(cold_ids):
                by_expert[int(eid)][field].read_all_into(buf[k])
            read_bytes += int(buf.nbytes)
            out[field] = _array_from_numpy(buf, sample_tr.kind)
        self.bytes_read += read_bytes
        return self._decode_fp8_batch(out)

    def _decode_fp8_batch(self, fields: dict[str, mx.array]) -> dict[str, mx.array]:
        if "weight_scale_inv" not in fields:
            return fields
        if self.fp8_block_size is None:
            raise ValueError("FP8 expert tensor missing fp8_block_size metadata")
        scale = fields.pop("weight_scale_inv")
        fields["weight"] = restore_fp8(fields["weight"], scale, self.fp8_block_size)
        return fields

    def _read_projection_fields(
        self,
        cold_ids: np.ndarray,
        *,
        read_gate_up: bool = True,
        read_down: bool = True,
    ) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
        reader = getattr(self.pool, "sidecar_reader", None)
        if (
            read_gate_up
            and read_down
            and reader is not None
            and not (self._gu_has_fp8 or self._dn_has_fp8)
            and cold_ids.size > 0
            and self._gu_views
            and self._dn_views
            and all(reader.has_expert(self.layer_idx, int(e)) for e in cold_ids)
        ):
            count = int(cold_ids.size)
            gu_mx: dict[str, mx.array] = {}
            gu_views: dict[str, np.ndarray] = {}
            dn_mx: dict[str, mx.array] = {}
            dn_views: dict[str, np.ndarray] = {}
            aliases: list[mx.array] = []
            for field, slab_view in self._gu_views.items():
                gu_kind = (
                    self._gate_up_ranges[field].kind
                    if self._gate_up_mode == "fused_stacked"
                    else (
                        self._gate_up_ranges["gate_proj"][field].kind
                        if self._gate_up_mode == "split_stacked"
                        else next(iter(self._gate_up_ranges["gate_proj"].values()))[field].kind
                    )
                )
                gu_mx[field] = mx.zeros(
                    (count, *slab_view.shape[1:]), dtype=_KIND_TO_MX[gu_kind], stream=mx.cpu
                )
            for field, slab_view in self._dn_views.items():
                dn_kind = (
                    self._down_ranges[field].kind
                    if self._down_mode == "stacked"
                    else next(iter(self._down_ranges.values()))[field].kind
                )
                dn_mx[field] = mx.zeros(
                    (count, *slab_view.shape[1:]), dtype=_KIND_TO_MX[dn_kind], stream=mx.cpu
                )
            mx.eval(*gu_mx.values(), *dn_mx.values())  # guard: allow-eval
            for field, arr in gu_mx.items():
                view, alias = _writable_view(arr)
                gu_views[field] = view
                aliases.append(alias)
            for field, arr in dn_mx.items():
                view, alias = _writable_view(arr)
                dn_views[field] = view
                aliases.append(alias)

            def _load_overflow_one(k_eid: tuple[int, int]) -> int:
                k_i, ei_i = k_eid
                targets: dict[str, np.ndarray] = {}
                if self._gate_up_mode in ("split_stacked", "per_expert"):
                    for field, dst in gu_views.items():
                        g_rows = self._split_gate_rows[field]
                        targets[f"gate_proj.{field}"] = dst[k_i, :g_rows]
                        targets[f"up_proj.{field}"] = dst[k_i, g_rows:]
                else:
                    for field, dst in gu_views.items():
                        targets[f"gate_up_proj.{field}"] = dst[k_i]
                for field, dst in dn_views.items():
                    targets[f"down_proj.{field}"] = dst[k_i]
                return int(reader.read_expert_into_views(self.layer_idx, ei_i, targets))

            items = [(k, int(eid)) for k, eid in enumerate(cold_ids)]
            pool = self.pool
            if pool.use_mmap or pool.io_workers <= 1 or len(items) <= 1:
                total_sc_bytes = sum(_load_overflow_one(it) for it in items)
            else:
                executor = pool._io_pool_for_process()
                futs = [executor.submit(_load_overflow_one, it) for it in items]
                wait_futures(futs)
                total_sc_bytes = sum(fut.result() for fut in futs)
            del aliases
            self.bytes_read += total_sc_bytes
            return gu_mx, dn_mx

        gu_fields: dict[str, mx.array] = {}
        dn_fields: dict[str, mx.array] = {}
        if read_gate_up:
            if self._gate_up_mode == "split_stacked":
                gu_fields = self._read_split_stacked_fields(
                    self._gate_up_ranges["gate_proj"],
                    self._gate_up_ranges["up_proj"],
                    cold_ids,
                )
            elif self._gate_up_mode == "fused_stacked":
                gu_fields = self._read_stacked_fields(self._gate_up_ranges, cold_ids)
            elif self._gate_up_mode == "per_expert":
                gate = self._read_per_expert_fields(
                    self._gate_up_ranges["gate_proj"], cold_ids
                )
                up = self._read_per_expert_fields(
                    self._gate_up_ranges["up_proj"], cold_ids
                )
                gu_fields = {
                    field: mx.concatenate((gate[field], up[field]), axis=-2)
                    for field in gate
                }
            else:
                raise ValueError(f"Unknown gate_up offload mode: {self._gate_up_mode!r}")
        if read_down:
            if self._down_mode == "stacked":
                dn_fields = self._read_stacked_fields(self._down_ranges, cold_ids)
            elif self._down_mode == "per_expert":
                dn_fields = self._read_per_expert_fields(self._down_ranges, cold_ids)
            else:
                raise ValueError(f"Unknown down offload mode: {self._down_mode!r}")
        return gu_fields, dn_fields

    def fetch_overflow_projections(
        self, overflow_ids: np.ndarray
    ) -> tuple[_ColdExpertProjection, _ColdExpertProjection]:
        with self._pool_lock_ctx():
            if self._closed or getattr(self.pool, "_closed", False):
                raise RuntimeError(
                    f"Layer {self.layer_idx}: ColdExpertLayerStore is closed"
                )
            t0 = time.perf_counter()
            gu_fields, dn_fields = self._read_projection_fields(overflow_ids)
            self.pool.experts_loaded += int(overflow_ids.size)
            self.pool.load_seconds += time.perf_counter() - t0
            return (
                _ColdExpertProjection(
                    gu_fields["weight"],
                    scales=gu_fields.get("scales"),
                    biases=gu_fields.get("biases"),
                    spec=self.gate_up_spec,
                ),
                _ColdExpertProjection(
                    dn_fields["weight"],
                    scales=dn_fields.get("scales"),
                    biases=dn_fields.get("biases"),
                    spec=self.down_spec,
                ),
            )

    def evict_all(self) -> None:
        """Flush pending slab outputs and evict all cached experts while keeping shard handles open."""
        with self._pool_lock_ctx():
            if self._closed or getattr(self.pool, "_closed", False):
                return
            if self._pending_outs:
                try:
                    self._flush_pending_outs()
                except RuntimeError as exc:
                    if "in current thread" not in str(exc):
                        raise
                    # Drain any current-thread outputs per-element while retaining genuinely
                    # foreign-thread outputs so alternating two-thread evict_all() drains
                    # cleanly (`2 -> 1 -> 0`) and ensure_experts() still fails closed.
                    self._drain_current_thread_pending_outs()
            if not self._lru:
                return
            evicted = len(self._lru)
            self._lru.clear()
            self.slot_of.fill(-1)
            self._free_slots.clear()
            self._next_free_slot = 0
            self.pool.evictions += evicted

    def release_views(self) -> None:
        """Flush pending lazy outputs, release slab views, and mark this store closed."""
        with self._pool_lock_ctx():
            try:
                if self._pending_outs:
                    try:
                        self._flush_pending_outs()
                    except RuntimeError as exc:
                        if "in current thread" in str(exc):
                            self._drain_current_thread_pending_outs(best_effort=True)
                    except Exception:
                        pass
            finally:
                self._pending_outs.clear()
                self._gu_views.clear()
                self._dn_views.clear()
                self._view_aliases.clear()
                self._lru.clear()
                self.slot_of.fill(-1)
                self._free_slots.clear()
                self._next_free_slot = 0
                self._freq.fill(0.0)
                self._access_steps = 0
                self._closed = True

    def stats(self) -> dict[str, Any]:
        with self._pool_lock_ctx():
            return {
                "layer_idx": self.layer_idx,
                "num_experts": self.num_experts,
                "slab_capacity": self.slab_capacity,
                "offloaded_count": self.cold_count,
                "filled_slots": len(self._lru),
                "bytes_per_expert": self.bytes_per_expert,
                "resident_cold_nbytes": self.resident_cold_nbytes,
                "full_cold_nbytes": self.full_cold_nbytes,
                "offloaded_cold_nbytes": self.offloaded_cold_nbytes,
                "bytes_read": self.bytes_read,
                "closed": bool(self._closed or getattr(self.pool, "_closed", False)),
            }


class ExpertOffloadPool(ABC):
    """Shared safetensors handle pool and telemetry for unified-memory DecayingLFU/LRU slabs."""

    @classmethod
    def __subclasshook__(cls, subclass: type) -> Any:
        if cls is ExpertOffloadPool:
            mod = sys.modules.get("fast_shared.xort_io")
            omx_cls = getattr(mod, "OmxXortOffloadPool", None)
            if isinstance(omx_cls, type) and issubclass(subclass, omx_cls):
                return True
        return NotImplemented

    def __init__(
        self,
        *,
        use_mmap: bool | None = None,
        nocache: bool | None = None,
        io_workers: int = DEFAULT_IO_WORKERS,
        eviction_policy: str = "decaying_lfu",
        lfu_decay: float = DEFAULT_LFU_DECAY,
        lfu_decay_interval: int = 1,
        staging_cap_bytes: int = _DEFAULT_STAGING_CAP_BYTES,
        sidecar_path: str | Path | None = None,
    ):
        workers = int(io_workers)
        if workers < 1:
            raise ValueError(f"io_workers must be >= 1, got {io_workers!r}")
        if eviction_policy not in ("decaying_lfu", "lru"):
            raise ValueError(
                f"eviction_policy must be 'decaying_lfu' or 'lru', got {eviction_policy!r}"
            )
        if isinstance(lfu_decay, (bool, np.bool_)):
            raise ValueError(f"lfu_decay must be in (0.0, 1.0], got {lfu_decay!r}")
        try:
            decay_f = float(lfu_decay)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"lfu_decay must be in (0.0, 1.0], got {lfu_decay!r}"
            ) from exc
        if not math.isfinite(decay_f) or not (0.0 < decay_f <= 1.0):
            raise ValueError(f"lfu_decay must be in (0.0, 1.0], got {lfu_decay!r}")
        interval_i = int(lfu_decay_interval)
        if interval_i < 1:
            raise ValueError(
                f"lfu_decay_interval must be >= 1, got {lfu_decay_interval!r}"
            )
        if isinstance(staging_cap_bytes, (bool, np.bool_)) or not isinstance(
            staging_cap_bytes, (int, np.integer)
        ):
            raise ValueError(
                f"staging_cap_bytes must be an int >= 0, got {staging_cap_bytes!r}"
            )
        cap_b = int(staging_cap_bytes)
        if cap_b < 0:
            raise ValueError(
                f"staging_cap_bytes must be >= 0, got {staging_cap_bytes!r}"
            )
        # Resolve (use_mmap, nocache) explicitly without silent overrides:
        # - Both None -> F_NOCACHE positional pread (`use_mmap=False, nocache=True`)
        # - Explicit `use_mmap=True` + `nocache=None` -> honor `use_mmap=True, nocache=False`
        # - Explicit `use_mmap=True` + `nocache=True` -> raise ValueError
        if use_mmap is True and nocache is True:
            raise ValueError(
                "Cannot combine use_mmap=True with nocache=True: Darwin F_NOCACHE does not "
                "apply to mmap demand faults; pass use_mmap=False or nocache=False."
            )
        if use_mmap is None and nocache is None:
            self.use_mmap = False
            self.nocache = True
        elif use_mmap is None:
            self.nocache = bool(nocache)
            self.use_mmap = not self.nocache
        elif nocache is None:
            self.use_mmap = bool(use_mmap)
            self.nocache = not self.use_mmap
        else:
            self.use_mmap = bool(use_mmap)
            self.nocache = bool(nocache)
        self.io_workers = workers
        self.eviction_policy = str(eviction_policy)
        self.lfu_decay = decay_f
        self.lfu_decay_interval = interval_i
        self.staging_cap_bytes = cap_b
        self._lock = threading.RLock()
        self._closed = False
        self._in_pool_evict = False
        self._io_pool: ThreadPoolExecutor | None = None
        self._io_pool_pid: int | None = None
        self._stack = ExitStack()
        self._files: dict[Path, SafeTensorMMap] = {}
        self._sidecar_reader: Any = None
        self._sidecar_pread_base: int = 0
        self._sidecar_bytes_base: int = 0
        self._tracked_prefetchers: list[tuple[Any, Any]] = []
        self._layer_sources: dict[int, dict[str, Any]] = {}
        self.layers: dict[int, Any] = {}
        self.total_calls = 0
        self.all_hit_calls = 0
        self.miss_calls = 0
        self.overflow_calls = 0
        self.experts_loaded = 0
        self.evictions = 0
        self.load_seconds = 0.0
        if sidecar_path is not None:
            self.attach_sidecar(sidecar_path)

    @property
    def sidecar_reader(self) -> Any:
        return self._sidecar_reader

    @staticmethod
    def _is_prefetcher_fully_closed(pf: Any) -> bool:
        val = getattr(pf, "is_fully_closed", None)
        if isinstance(val, bool):
            return val
        worker = getattr(pf, "_worker", None)
        ring = getattr(pf, "ring", None)
        return bool(
            getattr(pf, "_closed", False)
            and not (worker is not None and worker.is_alive())
            and (not getattr(pf, "owns_ring", False) or getattr(ring, "is_closed", True))
        )

    def attach_sidecar(self, sidecar_path: str | Path) -> Any:
        """Attach an opt-in `16 KiB`-aligned `.experts` sidecar reader (`fs-0rb0` Part A)."""
        from fast_shared.experts_sidecar import ExpertsSidecarReader

        to_drain: list[tuple[Any, Any]] = []
        prev: Any = None
        with self._lock:
            if self._closed:
                raise RuntimeError("ExpertOffloadPool is closed")
            reader = ExpertsSidecarReader(
                sidecar_path,
                use_mmap=self.use_mmap,
                nocache=self.nocache,
            )
            prev = self._sidecar_reader
            self._sidecar_reader = reader
            self._sidecar_pread_base = int(reader.pread_calls)
            self._sidecar_bytes_base = int(reader.bytes_read)
            remaining: list[tuple[Any, Any]] = []
            for r_ref, pf in self._tracked_prefetchers:
                if r_ref is not reader:
                    to_drain.append((r_ref, pf))
                elif not self._is_prefetcher_fully_closed(pf):
                    remaining.append((r_ref, pf))
            self._tracked_prefetchers = remaining
        first_exc: BaseException | None = None
        failed_pfs: list[tuple[Any, Any]] = []
        failed_reader_ids: set[int] = set()
        readers_to_close: list[Any] = []
        seen_readers: set[int] = set()
        if prev is not None and prev is not reader:
            seen_readers.add(id(prev))
            readers_to_close.append(prev)
        for r_ref, pf in to_drain:
            if r_ref is not None and r_ref is not reader and id(r_ref) not in seen_readers:
                seen_readers.add(id(r_ref))
                readers_to_close.append(r_ref)
            try:
                pf.close()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
                failed_pfs.append((r_ref, pf))
                if r_ref is not None:
                    failed_reader_ids.add(id(r_ref))
        if failed_pfs:
            with self._lock:
                self._tracked_prefetchers.extend(failed_pfs)
        for old_r in readers_to_close:
            if id(old_r) not in failed_reader_ids:
                try:
                    old_r.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
        if first_exc is not None:
            raise first_exc
        return reader

    def create_wired_prefetcher(
        self,
        *,
        total_slots: int,
        k_top: int,
        num_layers: int,
        working_set_gb: float,
        os_headroom_gb: float | None = None,
        min_step_floor_gb: float | None = None,
        base_anon_bytes: int | None = None,
        app_footprint_gb: float = 0.0,
        use_mlx: bool = True,
        require_mlock: bool = True,
        verify_crc: bool = False,
        enforce_resident_threshold: bool = True,
        max_unique_experts_per_layer: int | None = None,
    ) -> tuple[Any, Any, Any]:
        """Create and track a policy-checked `(governor, wired_ring, prefetcher)` for the attached sidecar."""
        from fast_shared.stream_prefetch import create_tiered_offload_stack

        with self._lock:
            if self._closed:
                raise RuntimeError("ExpertOffloadPool is closed")
            reader = self._sidecar_reader
            if reader is None:
                raise RuntimeError(
                    "attach_sidecar(path) must be called before create_wired_prefetcher()"
                )
        gov, ring, pf = create_tiered_offload_stack(
            reader,
            total_slots=total_slots,
            k_top=k_top,
            num_layers=num_layers,
            working_set_gb=working_set_gb,
            os_headroom_gb=os_headroom_gb,
            min_step_floor_gb=min_step_floor_gb,
            base_anon_bytes=base_anon_bytes,
            app_footprint_gb=app_footprint_gb,
            use_mlx=use_mlx,
            require_mlock=require_mlock,
            verify_crc=verify_crc,
            enforce_resident_threshold=enforce_resident_threshold,
            max_unique_experts_per_layer=max_unique_experts_per_layer,
        )
        with self._lock:
            if self._closed or self._sidecar_reader is not reader:
                need_close = True
            else:
                need_close = False
                self._tracked_prefetchers = [
                    (r_ref, existing)
                    for r_ref, existing in self._tracked_prefetchers
                    if not (r_ref is reader and self._is_prefetcher_fully_closed(existing))
                ]
                self._tracked_prefetchers.append((reader, pf))
        if need_close:
            pf.close()
            raise RuntimeError("ExpertOffloadPool was closed or sidecar changed concurrently")
        return gov, ring, pf

    def _io_pool_for_process(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._closed:
                raise RuntimeError("ExpertOffloadPool is closed")
            pid = os.getpid()
            if self._io_pool is None or self._io_pool_pid != pid:
                self._io_pool = ThreadPoolExecutor(
                    max_workers=self.io_workers,
                    initializer=_io_worker_qos,
                )
                self._io_pool_pid = pid
            return self._io_pool

    def tensor_range(self, path: Path, key: str):
        with self._lock:
            if self._closed:
                raise RuntimeError("ExpertOffloadPool is closed")
            p = Path(path)
            sf = self._files.get(p)
            if sf is None:
                sf = self._stack.enter_context(
                    SafeTensorMMap(p, use_mmap=self.use_mmap, nocache=self.nocache)
                )
                self._files[p] = sf
            return sf.tensor(key)

    def _map_fields(self, sources: Mapping[str, tuple[Path, str]]) -> dict[str, Any]:
        return {
            field: self.tensor_range(path, key)
            for field, (path, key) in sources.items()
        }

    def register_layer(
        self,
        layer_idx: int,
        *,
        num_experts: int,
        slab_capacity: int,
        gate_up_mode: str,
        gate_up_sources: Mapping[str, Any],
        down_mode: str,
        down_sources: Mapping[str, Any],
        gate_up_spec: Mapping[str, Any] | None = None,
        down_spec: Mapping[str, Any] | None = None,
        fp8_block_size: tuple[int, int] | None = None,
    ) -> ColdExpertLayerStore:
        with self._lock:
            if self._closed:
                raise RuntimeError("ExpertOffloadPool is closed")
            if gate_up_mode == "split_stacked":
                gu_ranges = {
                    "gate_proj": self._map_fields(gate_up_sources["gate_proj"]),
                    "up_proj": self._map_fields(gate_up_sources["up_proj"]),
                }
            elif gate_up_mode == "fused_stacked":
                gu_ranges = self._map_fields(gate_up_sources)
            elif gate_up_mode == "per_expert":
                gu_ranges = {
                    "gate_proj": {
                        int(eid): self._map_fields(fmap)
                        for eid, fmap in gate_up_sources["gate_proj"].items()
                    },
                    "up_proj": {
                        int(eid): self._map_fields(fmap)
                        for eid, fmap in gate_up_sources["up_proj"].items()
                    },
                }
            else:
                raise ValueError(f"Unsupported gate_up_mode: {gate_up_mode!r}")

            if down_mode == "stacked":
                dn_ranges = self._map_fields(down_sources)
            elif down_mode == "per_expert":
                dn_ranges = {
                    int(eid): self._map_fields(fmap)
                    for eid, fmap in down_sources.items()
                }
            else:
                raise ValueError(f"Unsupported down_mode: {down_mode!r}")

            store = ColdExpertLayerStore(
                self,
                layer_idx,
                num_experts=num_experts,
                slab_capacity=slab_capacity,
                gate_up_mode=gate_up_mode,
                gate_up_ranges=gu_ranges,
                down_mode=down_mode,
                down_ranges=dn_ranges,
                gate_up_spec=gate_up_spec,
                down_spec=down_spec,
                fp8_block_size=fp8_block_size,
            )
            if gate_up_mode == "split_stacked":
                norm_gu_sources: Any = {
                    "gate_proj": {
                        str(f): (Path(p), str(k)) for f, (p, k) in gate_up_sources["gate_proj"].items()
                    },
                    "up_proj": {
                        str(f): (Path(p), str(k)) for f, (p, k) in gate_up_sources["up_proj"].items()
                    },
                }
            elif gate_up_mode == "fused_stacked":
                norm_gu_sources = {
                    str(f): (Path(p), str(k)) for f, (p, k) in gate_up_sources.items()
                }
            else:
                norm_gu_sources = {
                    "gate_proj": {
                        int(eid): {str(f): (Path(p), str(k)) for f, (p, k) in fmap.items()}
                        for eid, fmap in gate_up_sources["gate_proj"].items()
                    },
                    "up_proj": {
                        int(eid): {str(f): (Path(p), str(k)) for f, (p, k) in fmap.items()}
                        for eid, fmap in gate_up_sources["up_proj"].items()
                    },
                }
            if down_mode == "stacked":
                norm_dn_sources: Any = {
                    str(f): (Path(p), str(k)) for f, (p, k) in down_sources.items()
                }
            else:
                norm_dn_sources = {
                    int(eid): {str(f): (Path(p), str(k)) for f, (p, k) in fmap.items()}
                    for eid, fmap in down_sources.items()
                }

            self.layers[int(layer_idx)] = store
            self._layer_sources[int(layer_idx)] = {
                "num_experts": int(num_experts),
                "gate_up_mode": gate_up_mode,
                "gate_up_sources": norm_gu_sources,
                "down_mode": down_mode,
                "down_sources": norm_dn_sources,
            }
            return store

    @property
    def staging_nbytes(self) -> int:
        with self._lock:
            state = getattr(self, "_omx_staging_state", None)
            return int(state.nbytes) if state is not None else 0

    def reset_stats(self) -> None:
        with self._lock:
            self.total_calls = 0
            self.all_hit_calls = 0
            self.miss_calls = 0
            self.overflow_calls = 0
            self.experts_loaded = 0
            self.evictions = 0
            self.load_seconds = 0.0
            if self._sidecar_reader is not None:
                self._sidecar_pread_base = int(self._sidecar_reader.pread_calls)
                self._sidecar_bytes_base = int(self._sidecar_reader.bytes_read)
            for store in self.layers.values():
                if hasattr(store, "bytes_read"):
                    store.bytes_read = 0
                if hasattr(store, "belady_evictions"):
                    store.belady_evictions = 0

    def evict_all(self) -> None:
        """Flush pending slab/staging outputs and evict cached experts across all layers."""
        with self._lock:
            if self._closed:
                return
            _call_omx_staging_hook(self, "_evict_pool_staging_state", "evict_all")
            self._in_pool_evict = True
            try:
                for store in list(self.layers.values()):
                    store.evict_all()
            finally:
                self._in_pool_evict = False

    def stats(self) -> dict[str, Any]:
        with self._lock:
            layers = list(self.layers.values())
            slab_slots = layers[0].slab_capacity if layers else 0
            cold_count = layers[0].cold_count if layers else 0
            filled = (
                round(sum(len(s._lru) for s in layers) / len(layers), 1)
                if layers
                else 0.0
            )
            state = getattr(self, "_omx_staging_state", None)
            staging_nbytes = int(state.nbytes) if state is not None else 0
            staging_cap_bytes = (
                int(state.cap_bytes)
                if state is not None
                else int(getattr(self, "staging_cap_bytes", _DEFAULT_STAGING_CAP_BYTES))
            )
            return {
                "mode": "unified_memory_lru_slab",
                "use_mmap": self.use_mmap,
                "nocache": self.nocache,
                "io_workers": self.io_workers,
                "eviction_policy": self.eviction_policy,
                "mapped_shards": len(self._files),
                "offloaded_layers": len(self.layers),
                "slab_slots_per_layer": slab_slots,
                "total_slab_slots": sum(s.slab_capacity for s in layers),
                "min_slab_slots_per_layer": min(
                    (s.slab_capacity for s in layers), default=0
                ),
                "max_slab_slots_per_layer": max(
                    (s.slab_capacity for s in layers), default=0
                ),
                "avg_filled_slots": filled,
                "offloaded_capacity_delta": cold_count,
                "total_offloaded_experts": sum(s.cold_count for s in layers),
                "resident_cold_nbytes": sum(
                    int(getattr(s, "resident_cold_nbytes", 0)) for s in layers
                ),
                "full_cold_nbytes": sum(
                    int(getattr(s, "full_cold_nbytes", 0)) for s in layers
                ),
                "bytes_read": sum(int(getattr(s, "bytes_read", 0)) for s in layers),
                "total_calls": self.total_calls,
                "all_hit_calls": self.all_hit_calls,
                "miss_calls": self.miss_calls,
                "overflow_calls": self.overflow_calls,
                "experts_loaded": self.experts_loaded,
                "evictions": self.evictions,
                "belady_evictions": sum(
                    int(getattr(s, "belady_evictions", 0)) for s in layers
                ),
                "load_seconds": round(self.load_seconds, 4),
                "staging_nbytes": staging_nbytes,
                "staging_cap_bytes": staging_cap_bytes,
                "sidecar_enabled": self._sidecar_reader is not None,
                "sidecar_mode": (
                    "active" if self._sidecar_reader is not None else "disabled"
                ),
                "sidecar_pread_calls": (
                    max(0, int(self._sidecar_reader.pread_calls) - self._sidecar_pread_base)
                    if self._sidecar_reader is not None
                    else 0
                ),
                "sidecar_bytes_read": (
                    max(0, int(self._sidecar_reader.bytes_read) - self._sidecar_bytes_base)
                    if self._sidecar_reader is not None
                    else 0
                ),
            }

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        ctx = lock if lock is not None else nullcontext()
        with ctx:
            self._closed = True
            io_pool = getattr(self, "_io_pool", None)
            self._io_pool = None
            self._io_pool_pid = None
            layers = getattr(self, "layers", None)
            layers_to_release = list(layers.values()) if layers is not None else []
            if layers is not None:
                layers.clear()
            files = getattr(self, "_files", None)
            if files is not None:
                files.clear()
            tracked_pfs = getattr(self, "_tracked_prefetchers", None)
            pfs_to_close = list(tracked_pfs) if tracked_pfs else []
            if tracked_pfs is not None:
                tracked_pfs.clear()
            sidecar = getattr(self, "_sidecar_reader", None)
            self._sidecar_reader = None
            layer_sources = getattr(self, "_layer_sources", None)
            if layer_sources is not None:
                layer_sources.clear()
            stack = getattr(self, "_stack", None)
            self._stack = None

        # Perform all blocking teardown (worker joins, ring.close(), sidecar.close(), stack.close())
        # OUTSIDE `self._lock` so owner threads holding `SLOT_IN_USE` never AB-BA deadlock on `pool._lock`.
        first_exc: BaseException | None = None
        try:
            if io_pool is not None:
                try:
                    io_pool.shutdown(wait=True)
                except BaseException as exc:
                    first_exc = exc
            for store in layers_to_release:
                try:
                    store.release_views()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
        finally:
            try:
                with ctx:
                    _call_omx_staging_hook(self, "_close_pool_staging_state", "close")
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
            failed_pfs: list[tuple[Any, Any]] = []
            failed_reader_ids: set[int] = set()
            extra_readers_to_close: list[Any] = []
            seen_extra: set[int] = set()
            for r_ref, pf in pfs_to_close:
                try:
                    pf.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
                    failed_pfs.append((r_ref, pf))
                    if r_ref is not None:
                        failed_reader_ids.add(id(r_ref))
                else:
                    if (
                        r_ref is not None
                        and r_ref is not sidecar
                        and id(r_ref) not in seen_extra
                    ):
                        seen_extra.add(id(r_ref))
                        extra_readers_to_close.append(r_ref)
            if failed_pfs:
                with ctx:
                    tp = getattr(self, "_tracked_prefetchers", None)
                    if tp is not None:
                        tp.extend(failed_pfs)
                    if (
                        sidecar is not None
                        and id(sidecar) in failed_reader_ids
                        and getattr(self, "_sidecar_reader", None) is None
                    ):
                        self._sidecar_reader = sidecar
                        sidecar = None
            for extra_r in extra_readers_to_close:
                if id(extra_r) not in failed_reader_ids:
                    try:
                        extra_r.close()
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc
            if sidecar is not None:
                try:
                    sidecar.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
            if stack is not None:
                try:
                    stack.close()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
        if first_exc is not None:
            raise first_exc

    def __enter__(self) -> "ExpertOffloadPool":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def offload_switch_glu_forward_sorted(switch_glu, x: mx.array, experts: mx.array):
    """Exact sorted SwitchGLU forward backed by the unified-memory LRU slab."""
    store: ColdExpertLayerStore = switch_glu._offload
    with store._pool_lock_ctx():
        if store._closed or getattr(store.pool, "_closed", False):
            raise RuntimeError(
                f"Layer {store.layer_idx}: ColdExpertLayerStore is closed"
            )
        store.pool.total_calls += 1

        total = int(experts.size)
        if total == 0:
            return (
                mx.zeros((0, 1, x.shape[-1]), dtype=x.dtype),
                mx.zeros((0,), dtype=mx.uint32),
            )

        mx.eval(experts)  # guard: allow-eval
        experts_np = np.asarray(experts, dtype=np.int32)
        top_k = int(experts_np.shape[-1])
        slots_np, overflow = store.ensure_experts(experts_np)
        flat_slots = slots_np.reshape(-1)

        if overflow is None:
            order = np.argsort(flat_slots, kind="stable")
            rhs = mx.array(flat_slots[order], dtype=mx.uint32)
            lhs = mx.array(order // top_k, dtype=mx.uint32)
            x_sorted = x[lhs][:, None, :]
            gate, up = mx.split(
                switch_glu.gate_up_proj(x_sorted, None, rhs, sorted_indices=True),
                2,
                axis=-1,
            )
            down = switch_glu.down_proj(
                fused_swiglu(gate, up), None, rhs, sorted_indices=True
            )
            inv_order = np.empty(total, dtype=np.uint32)
            inv_order[order] = np.arange(total, dtype=np.uint32)
            store._record_pending_out(down)
            return down, mx.array(inv_order)

        # Rare overflow path: one chunk needed > S unique experts
        flat_exp = experts_np.reshape(-1)
        in_pos = np.flatnonzero(flat_slots >= 0)
        ov_pos = np.flatnonzero(flat_slots < 0)

        in_order = in_pos[np.argsort(flat_slots[in_pos], kind="stable")]
        in_rhs = mx.array(flat_slots[in_order], dtype=mx.uint32)
        in_lhs = mx.array(in_order // top_k, dtype=mx.uint32)
        x_in = x[in_lhs][:, None, :]
        gate_i, up_i = mx.split(
            switch_glu.gate_up_proj(x_in, None, in_rhs, sorted_indices=True), 2, axis=-1
        )
        down_in = switch_glu.down_proj(
            fused_swiglu(gate_i, up_i), None, in_rhs, sorted_indices=True
        )

        ov_order = ov_pos[np.argsort(flat_exp[ov_pos], kind="stable")]
        ov_exp_sorted = flat_exp[ov_order]
        uniq_ov, ov_local = np.unique(ov_exp_sorted, return_inverse=True)
        cap_b = int(getattr(store.pool, "staging_cap_bytes", _DEFAULT_STAGING_CAP_BYTES))
        bpe = max(1, int(getattr(store, "bytes_per_expert", 1)))
        max_ov_chunk = max(1, cap_b // bpe) if cap_b > 0 else len(uniq_ov)
        if len(uniq_ov) <= max_ov_chunk:
            ov_gu, ov_dn = store.fetch_overflow_projections(uniq_ov)
            ov_rhs = mx.array(ov_local, dtype=mx.uint32)
            ov_lhs = mx.array(ov_order // top_k, dtype=mx.uint32)
            x_ov = x[ov_lhs][:, None, :]
            gate_o, up_o = mx.split(
                ov_gu(x_ov, None, ov_rhs, sorted_indices=True), 2, axis=-1
            )
            down_ov = ov_dn(fused_swiglu(gate_o, up_o), None, ov_rhs, sorted_indices=True)
        else:
            down_ov_chunks: list[mx.array] = []
            for start in range(0, len(uniq_ov), max_ov_chunk):
                end = min(len(uniq_ov), start + max_ov_chunk)
                p0 = int(np.searchsorted(ov_local, start, side="left"))
                p1 = int(np.searchsorted(ov_local, end, side="left"))
                if p1 <= p0:
                    continue
                ov_gu, ov_dn = store.fetch_overflow_projections(uniq_ov[start:end])
                chunk_rhs = mx.array(ov_local[p0:p1] - start, dtype=mx.uint32)
                chunk_lhs = mx.array(ov_order[p0:p1] // top_k, dtype=mx.uint32)
                x_ov = x[chunk_lhs][:, None, :]
                gate_o, up_o = mx.split(
                    ov_gu(x_ov, None, chunk_rhs, sorted_indices=True), 2, axis=-1
                )
                down_c = ov_dn(
                    fused_swiglu(gate_o, up_o), None, chunk_rhs, sorted_indices=True
                )
                mx.eval(down_c)  # guard: allow-eval
                del ov_gu, ov_dn
                down_ov_chunks.append(down_c)
            down_ov = (
                down_ov_chunks[0]
                if len(down_ov_chunks) == 1
                else mx.concatenate(down_ov_chunks, axis=0)
            )

        down = mx.concatenate((down_in, down_ov), axis=0)
        combined_order = np.concatenate((in_order, ov_order))
        inv_order = np.empty(total, dtype=np.uint32)
        inv_order[combined_order] = np.arange(total, dtype=np.uint32)
        store._record_pending_out(down)
        return down, mx.array(inv_order)


def offload_switch_glu_call(
    switch_glu, x: mx.array, experts: mx.array, *, exact: bool = False
) -> mx.array:
    """Exact SwitchGLU call backed by the unified-memory LRU slab."""
    store: ColdExpertLayerStore = switch_glu._offload
    with store._pool_lock_ctx():
        if store._closed or getattr(store.pool, "_closed", False):
            raise RuntimeError(
                f"Layer {store.layer_idx}: ColdExpertLayerStore is closed"
            )
        if not exact and experts.size >= 64:
            down, inv_mx = offload_switch_glu_forward_sorted(switch_glu, x, experts)
            return down[inv_mx].reshape(*experts.shape, x.shape[-1])

        store.pool.total_calls += 1

        total = int(experts.size)
        if total == 0:
            return mx.zeros((*experts.shape, x.shape[-1]), dtype=x.dtype)

        mx.eval(experts)  # guard: allow-eval
        experts_np = np.asarray(experts, dtype=np.int32)
        slots_np, overflow = store.ensure_experts(experts_np)

        if overflow is None:
            rhs = mx.array(slots_np, dtype=experts.dtype)
            gate, up = mx.split(
                switch_glu.gate_up_proj(
                    x[:, None, None, :], None, rhs, sorted_indices=False
                ),
                2,
                axis=-1,
            )
            down = switch_glu.down_proj(
                fused_swiglu(gate, up), None, rhs, sorted_indices=False
            )
            out = down.squeeze(-2)
            store._record_pending_out(out)
            return out

        # Rare overflow path when exact=True with > S unique experts
        n_rows, top_k = int(experts_np.shape[0]), int(experts_np.shape[-1])
        flat_exp = experts_np.reshape(-1)
        flat_slots = slots_np.reshape(-1)
        flat_tok = np.repeat(np.arange(n_rows, dtype=np.int32), top_k)
        in_pos = np.flatnonzero(flat_slots >= 0)
        ov_pos = np.flatnonzero(flat_slots < 0)

        in_tok = mx.array(flat_tok[in_pos], dtype=mx.uint32)
        in_rhs = mx.array(flat_slots[in_pos], dtype=mx.uint32)
        x_in = x[in_tok][:, None, :]
        gate_i, up_i = mx.split(
            switch_glu.gate_up_proj(x_in, None, in_rhs, sorted_indices=False), 2, axis=-1
        )
        down_in = switch_glu.down_proj(
            fused_swiglu(gate_i, up_i), None, in_rhs, sorted_indices=False
        ).squeeze(-2)

        ov_exp = flat_exp[ov_pos]
        uniq_ov, ov_local = np.unique(ov_exp, return_inverse=True)
        cap_b = int(getattr(store.pool, "staging_cap_bytes", _DEFAULT_STAGING_CAP_BYTES))
        bpe = max(1, int(getattr(store, "bytes_per_expert", 1)))
        max_ov_chunk = max(1, cap_b // bpe) if cap_b > 0 else len(uniq_ov)
        if len(uniq_ov) <= max_ov_chunk:
            ov_gu, ov_dn = store.fetch_overflow_projections(uniq_ov)
            ov_tok = mx.array(flat_tok[ov_pos], dtype=mx.uint32)
            ov_rhs = mx.array(ov_local, dtype=mx.uint32)
            x_ov = x[ov_tok][:, None, :]
            gate_o, up_o = mx.split(
                ov_gu(x_ov, None, ov_rhs, sorted_indices=False), 2, axis=-1
            )
            down_ov = ov_dn(
                fused_swiglu(gate_o, up_o), None, ov_rhs, sorted_indices=False
            ).squeeze(-2)
            ov_pos_out = ov_pos
        else:
            down_ov_chunks = []
            ov_pos_chunks: list[np.ndarray] = []
            for start in range(0, len(uniq_ov), max_ov_chunk):
                end = min(len(uniq_ov), start + max_ov_chunk)
                chunk_idx = np.flatnonzero((ov_local >= start) & (ov_local < end))
                if chunk_idx.size == 0:
                    continue
                chunk_pos = ov_pos[chunk_idx]
                ov_gu, ov_dn = store.fetch_overflow_projections(uniq_ov[start:end])
                chunk_tok = mx.array(flat_tok[chunk_pos], dtype=mx.uint32)
                chunk_rhs = mx.array(ov_local[chunk_idx] - start, dtype=mx.uint32)
                x_ov = x[chunk_tok][:, None, :]
                gate_o, up_o = mx.split(
                    ov_gu(x_ov, None, chunk_rhs, sorted_indices=False), 2, axis=-1
                )
                down_c = ov_dn(
                    fused_swiglu(gate_o, up_o), None, chunk_rhs, sorted_indices=False
                ).squeeze(-2)
                mx.eval(down_c)  # guard: allow-eval
                del ov_gu, ov_dn
                down_ov_chunks.append(down_c)
                ov_pos_chunks.append(chunk_pos)
            down_ov = (
                down_ov_chunks[0]
                if len(down_ov_chunks) == 1
                else mx.concatenate(down_ov_chunks, axis=0)
            )
            ov_pos_out = np.concatenate(ov_pos_chunks)

        order_back = np.empty(total, dtype=np.uint32)
        order_back[in_pos] = np.arange(in_pos.size, dtype=np.uint32)
        order_back[ov_pos_out] = in_pos.size + np.arange(ov_pos_out.size, dtype=np.uint32)
        out = mx.concatenate((down_in, down_ov), axis=0)[mx.array(order_back)].reshape(
            *experts.shape, x.shape[-1]
        )
        store._record_pending_out(out)
        return out


def pack_offload_pool_sidecar(
    pool: ExpertOffloadPool,
    out_path: str | Path,
    *,
    layer_indices: Sequence[int] | None = None,
    verify: bool = True,
    page_size: int = 16384,
    subtensor_align: int = 64,
    nocache_write: bool = True,
    preallocate: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[Any, Any]:
    """Pack registered `ColdExpertLayerStore` or `OmxXortColdLayerStore` layers into a `.experts` sidecar.

    Builds exact `ExpertPackSpec` records matching canonical subtensor names for both
    `ExpertOffloadPool` (`gate_proj.<field>`, `up_proj.<field>`, `gate_up_proj.<field>`,
    `down_proj.<field>`) and `OmxXortOffloadPool` (`gate_up_proj.xort_packed`,
    `gate_up_proj.xort_meta`, `down_proj.xort_packed`, `down_proj.xort_meta`), fails closed
    (`ValueError`) on FP8 `weight_scale_inv` layers or empty pools, and runs mandatory
    non-tautological bit-exact source verification when `verify=True`.
    """
    from fast_shared.experts_sidecar import (
        ExpertPackSpec,
        SubtensorSourceSpec,
        pack_experts_sidecar,
        verify_experts_sidecar,
    )

    if not isinstance(pool, ExpertOffloadPool):
        raise TypeError(
            "pack_offload_pool_sidecar requires an ExpertOffloadPool or OmxXortOffloadPool "
            f"with registered offloaded layers, got {type(pool).__name__}"
        )

    with pool._lock:
        if pool._closed:
            raise RuntimeError(f"{type(pool).__name__} is closed")
        layer_sources = getattr(pool, "_layer_sources", None)
        available_layers = sorted(pool.layers)
        target_layers = (
            available_layers
            if layer_indices is None
            else [int(i) for i in layer_indices]
        )
        if not target_layers:
            raise ValueError(
                f"No offloaded expert layers registered in {type(pool).__name__} to pack"
            )
        specs: list[ExpertPackSpec] = []
        for l_idx in target_layers:
            if l_idx not in pool.layers:
                raise KeyError(f"layer {l_idx} is not registered in {type(pool).__name__}")
            store = pool.layers[l_idx]
            if layer_sources is not None and l_idx in layer_sources:
                if getattr(store, "_gu_has_fp8", False) or getattr(store, "_dn_has_fp8", False):
                    raise ValueError(
                        f"Layer {l_idx}: FP8 weight_scale_inv sidecar packing is not supported"
                    )
                src = layer_sources[l_idx]
                n_exp = int(src["num_experts"])
                gu_mode = str(src["gate_up_mode"])
                gu_src = src["gate_up_sources"]
                dn_mode = str(src["down_mode"])
                dn_src = src["down_sources"]
                for ei in range(n_exp):
                    subs: list[SubtensorSourceSpec] = []
                    if gu_mode == "split_stacked":
                        for proj_name in ("gate_proj", "up_proj"):
                            for field in sorted(gu_src[proj_name]):
                                if field == "weight_scale_inv":
                                    continue
                                p_path, key = gu_src[proj_name][field]
                                subs.append(
                                    SubtensorSourceSpec(
                                        name=f"{proj_name}.{field}",
                                        source_path=str(p_path),
                                        source_tensor=str(key),
                                        source_row=ei,
                                    )
                                )
                    elif gu_mode == "fused_stacked":
                        for field in sorted(gu_src):
                            if field == "weight_scale_inv":
                                continue
                            p_path, key = gu_src[field]
                            subs.append(
                                SubtensorSourceSpec(
                                    name=f"gate_up_proj.{field}",
                                    source_path=str(p_path),
                                    source_tensor=str(key),
                                    source_row=ei,
                                )
                            )
                    elif gu_mode == "per_expert":
                        for proj_name in ("gate_proj", "up_proj"):
                            fmap = gu_src[proj_name][ei]
                            for field in sorted(fmap):
                                if field == "weight_scale_inv":
                                    continue
                                p_path, key = fmap[field]
                                subs.append(
                                    SubtensorSourceSpec(
                                        name=f"{proj_name}.{field}",
                                        source_path=str(p_path),
                                        source_tensor=str(key),
                                        source_row=None,
                                    )
                                )
                    else:
                        raise ValueError(f"Unsupported gate_up_mode: {gu_mode!r}")

                    if dn_mode == "stacked":
                        for field in sorted(dn_src):
                            if field == "weight_scale_inv":
                                continue
                            p_path, key = dn_src[field]
                            subs.append(
                                SubtensorSourceSpec(
                                    name=f"down_proj.{field}",
                                    source_path=str(p_path),
                                    source_tensor=str(key),
                                    source_row=ei,
                                )
                            )
                    elif dn_mode == "per_expert":
                        fmap = dn_src[ei]
                        for field in sorted(fmap):
                            if field == "weight_scale_inv":
                                continue
                            p_path, key = fmap[field]
                            subs.append(
                                SubtensorSourceSpec(
                                    name=f"down_proj.{field}",
                                    source_path=str(p_path),
                                    source_tensor=str(key),
                                    source_row=None,
                                )
                            )
                    else:
                        raise ValueError(f"Unsupported down_mode: {dn_mode!r}")

                    specs.append(
                        ExpertPackSpec(layer_idx=l_idx, expert_idx=ei, subtensors=tuple(subs))
                    )
            else:
                omx_src = getattr(store, "_sidecar_sources", None)
                e_cold = getattr(store, "e_cold", None)
                if not omx_src or e_cold is None:
                    raise ValueError(
                        f"Layer {l_idx}: store {type(store).__name__} lacks safetensors source metadata "
                        "for sidecar packing"
                    )
                for ce in range(int(e_cold)):
                    subs = [
                        SubtensorSourceSpec(
                            name=str(name),
                            source_path=str(p_path),
                            source_tensor=str(key),
                            source_row=ce,
                        )
                        for name, (p_path, key) in sorted(omx_src.items())
                    ]
                    specs.append(
                        ExpertPackSpec(layer_idx=l_idx, expert_idx=ce, subtensors=tuple(subs))
                    )

    pack_rc = pack_experts_sidecar(
        out_path,
        specs,
        page_size=page_size,
        subtensor_align=subtensor_align,
        nocache_write=nocache_write,
        preallocate=preallocate,
        metadata=metadata,
    )
    ver_rc = verify_experts_sidecar(out_path, specs) if verify else None
    return pack_rc, ver_rc


__all__ = [
    "ColdExpertLayerStore",
    "DEFAULT_24GB_OFFLOAD_RATIO",
    "DEFAULT_LFU_DECAY",
    "ExpertOffloadPool",
    "MAX_OFFLOAD_RATIO",
    "offload_switch_glu_call",
    "offload_switch_glu_forward_sorted",
    "pack_offload_pool_sidecar",
    "resolve_cold_expert_offload_ratio",
    "select_hot_expert_ids",
    "slab_capacity_for_ratio",
]
