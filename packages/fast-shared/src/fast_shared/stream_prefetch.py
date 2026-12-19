"""Part C (`fs-0rb0`): Cross-layer `F_NOCACHE` read-ahead & zero-copy MLX Metal wired UMA ring.

Formal & hardware invariants:
1. Backed by `lean4_tiered_serving_quant` Thm 2 (`fast_codecs.tiered_ssd_moe_overlap_phase`):
   - Overlaps layer `l+1` `F_NOCACHE` expert `pread`s on a dedicated `QOS_CLASS_USER_INITIATED`
     I/O worker thread while the main thread runs layer `l` GPU compute.
   - Lands `ExpertsSidecarReader.read_expert_into_addr` directly into `16 KiB`-aligned,
     `mlock`-wired zero-copy `MTLBuffer` (`mx.zeros(..., dtype=mx.uint8, stream=mx.cpu)`) slots,
     eliminating the `2 * b_miss / bw` copy-staged UMA swap tax.
2. Strict MLX thread-safety fence (`xort_io.py:3084`, `expert_offload.py:309`):
   - Background I/O worker NEVER calls any `mx.*` API (zero thread-local Metal encoder deadlocks).
   - Main thread exclusively allocates, views, evaluates (`mx.eval`), and releases MLX ring slots.
3. Borrow-pinned DMA & strict overwrite fence:
   - Every slot follows an explicit state machine (`FREE -> DMA_WRITING -> READY -> IN_USE -> FREE`).
   - Attempting to overwrite or recycle a non-`FREE` slot fails closed (`SlotInUseError`).
   - Active DMA holds `_active_borrows`, blocking concurrent `close()`/`munlock()` until completion.
4. Zero-deadlock cancellation (`cancel_inflight()` / `close()`):
   - Generation-scoped cancellation drains queued work, releases unclaimed `READY` slots, wakes
     all blocked waiters on both prefetcher and ring condition variables, joins the worker thread,
     and guarantees idempotent `munlock()` + cleanup (`wired_bytes == 0`).
5. Kill-list guards:
   - ASMO Row 42 (`enforce_resident_threshold=True`, `working_set_gb > 17.0` default) and
     FMA `#20` (`total_slots >= k_top * num_layers`) enforced via `validate_ssd_offload_policy`
     and `TwoClassUmaGovernor` (default `unfilled_chunk_gb = 0.0`).
   - MXFP4 `uint32` weight view fence: `view_expert_mx(..., mxfp4_weight_names=...)` exposes
     packed MXFP4 weights zero-copy via `.view(mx.uint32)` while keeping E8M0 scales `mx.uint8`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
import ctypes
from dataclasses import asdict, dataclass
from fractions import Fraction
import math
import mmap
import os
import sys
import threading
import time
from typing import Any, Iterator

try:
    import numpy as np
except ImportError:  # pragma: no cover - bare stdlib / -S fallback
    np = None  # type: ignore[assignment]

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover - pure-CPU Linux CI fallback
    mx = None  # type: ignore[assignment]

from .experts_sidecar import (
    DEFAULT_PAGE_SIZE,
    ExpertRecord,
    ExpertsSidecarReader,
    _eval_tiered_ssd_moe_overlap_phase,
    align_up,
)
from .uma_arena_governor import (
    BYTES_PER_GIB,
    DEFAULT_MIN_STEP_FLOOR_GB,
    ArenaBudgetError,
    TwoClassUmaGovernor,
    _LIBC,
    _is_int_like,
    check_uma_wired_growth_guards,
    default_min_step_floor_gb,
    read_darwin_uma_profile,
    validate_ssd_offload_policy,
)

SLOT_FREE = "FREE"
SLOT_DMA_WRITING = "DMA_WRITING"
SLOT_READY = "READY"
SLOT_IN_USE = "IN_USE"

_SAFETENSORS_TO_MX_DTYPE: dict[str, Any] = (
    {
        "U32": mx.uint32,
        "I32": mx.int32,
        "U16": mx.uint16,
        "BF16": mx.bfloat16,
        "F16": mx.float16,
        "F32": mx.float32,
        "I8": mx.int8,
        "U8": mx.uint8,
        "F8_E4M3": mx.uint8,
    }
    if mx is not None
    else {}
)


class SlotInUseError(RuntimeError):
    """Raised when a caller attempts to overwrite, recycle, or double-claim a non-free ring slot."""


class PrefetchCancelledError(RuntimeError):
    """Raised when an awaited prefetch batch was cancelled or the prefetcher was closed."""


def _set_io_worker_qos() -> None:
    if sys.platform == "darwin":
        try:
            fn = ctypes.CDLL(None).pthread_set_qos_class_self_np
            fn.argtypes = [ctypes.c_uint, ctypes.c_int]
            fn.restype = ctypes.c_int
            fn(0x19, 0)  # QOS_CLASS_USER_INITIATED
        except (OSError, AttributeError):
            pass


def validate_mxfp4_weight_mx(w: Any) -> None:
    """Fail closed if an MXFP4 weight tensor is raw `uint8` instead of `uint32`."""
    if mx is None:
        return
    if not isinstance(w, mx.array):
        raise TypeError(f"Expected mx.array for MXFP4 weight, got {type(w).__name__}")
    if w.dtype != mx.uint32:
        raise ValueError(
            f"MXFP4 weight must have dtype mx.uint32 (use .view(mx.uint32)), got {w.dtype}"
        )


def _mmap_base_addr(mm: mmap.mmap) -> int:
    """Return base virtual address of an `mmap` without retaining a buffer export."""
    anchor = ctypes.c_char.from_buffer(mm)
    addr = int(ctypes.addressof(anchor))
    del anchor
    return addr


@dataclass
class _RingSlot:
    slot_idx: int
    raw_mx_buf: Any  # Owning mx.array (or None when use_mlx=False)
    mx_buf: Any  # Exact page_size-aligned uint8 slice view of raw_mx_buf (or None)
    np_view: Any  # Zero-copy np.array(mx_buf, copy=False) (or None)
    mm: mmap.mmap | None  # Anonymous mmap backing when use_mlx=False
    addr: int
    nbytes: int
    locked: bool
    mm_offset: int = 0
    state: str = SLOT_FREE
    owner_key: tuple[int, int] | None = None
    record: ExpertRecord | None = None
    generation: int = 0
    reuse_count: int = 0
    active_dma_borrows: int = 0
    viewed_mx: bool = False
    in_use_tid: int | None = None


class ZeroCopyMetalWiredRing:
    """`16 KiB`-aligned, `mlock`-wired zero-copy MLX Metal (or mmap) ring with strict overwrite fences.

    Every slot is allocated once on the main thread, verified `16 KiB`-aligned, wired with
    Darwin `mlock()`, and reused in place across tokens/layers with constant virtual address.
    Background I/O workers interact strictly with raw `(addr, nbytes)` inside `borrow_slot_dma()`
    and NEVER touch MLX objects.
    """

    def __init__(
        self,
        *,
        slot_bytes: int,
        total_slots: int,
        k_top: int,
        num_layers: int,
        working_set_gb: int | float | Fraction,
        governor: TwoClassUmaGovernor | None = None,
        os_headroom_gb: int | float | Fraction | None = None,
        app_footprint_gb: int | float | Fraction = 0,
        min_step_floor_gb: int | float | Fraction = DEFAULT_MIN_STEP_FLOOR_GB,
        base_anon_bytes: int = 0,
        use_mlx: bool = True,
        require_mlock: bool = True,
        enforce_resident_threshold: bool = True,
        page_size: int | None = None,
        avail_gb_override: int | float | Fraction | None = None,
        max_unique_experts_per_layer: int | None = None,
    ) -> None:
        if not _is_int_like(slot_bytes) or int(slot_bytes) <= 0:
            raise ValueError(f"slot_bytes must be a positive int, got {slot_bytes!r}")
        if not _is_int_like(base_anon_bytes) or int(base_anon_bytes) < 0:
            raise ValueError(f"base_anon_bytes must be a non-negative int, got {base_anon_bytes!r}")

        self.governor: TwoClassUmaGovernor = (
            governor if governor is not None else TwoClassUmaGovernor()
        )
        # Hard host-bucket-aware ASMO Row 42 and FMA #20 (`total_slots >= max(k*L, U(B))`) boundary.
        self.policy_receipt = validate_ssd_offload_policy(
            working_set_gb=working_set_gb,
            k_top=k_top,
            num_layers=num_layers,
            arena_slots=total_slots,
            enforce_resident_threshold=enforce_resident_threshold,
            host_ram_bytes=self.governor.profile.phys_bytes,
            max_unique_experts_per_layer=max_unique_experts_per_layer,
        )
        self.page_size: int = int(
            page_size
            if page_size is not None
            else max(DEFAULT_PAGE_SIZE, int(self.governor.profile.page_size_bytes))
        )
        if self.page_size < 4096 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(f"invalid page_size={self.page_size}")

        self.aligned_slot_bytes: int = align_up(int(slot_bytes), self.page_size)
        self.total_slots: int = int(total_slots)
        self.k_top: int = int(k_top)
        self.num_layers: int = int(num_layers)
        self.working_set_gb = working_set_gb
        self.os_headroom_gb = os_headroom_gb
        self.app_footprint_gb = app_footprint_gb
        self.min_step_floor_gb = min_step_floor_gb
        self.base_anon_bytes: int = int(base_anon_bytes)
        self.use_mlx: bool = bool(use_mlx and mx is not None)
        self.require_mlock: bool = bool(require_mlock)
        self._owner_tid: int = threading.get_ident()
        self._baseline_vm_swapouts: int | None = self.governor.profile.vm_swapouts

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._slots: list[_RingSlot] = []
        self._allocated_bytes: int = 0
        self._wired_bytes: int = 0
        self._closing: bool = False
        self._closed: bool = False
        self._active_borrows: int = 0
        self._borrow_owners: dict[int, int] = {}
        self._initial_addrs: dict[int, int] = {}
        self._min_generation: int = 0

        # Budget-check total ring allocation upfront (default unfilled_chunk_gb = 0.0, no phantom headroom).
        total_alloc_bytes = self.total_slots * self.aligned_slot_bytes
        eff_next_anon_gb = Fraction(self.base_anon_bytes + total_alloc_bytes, BYTES_PER_GIB)
        eff_step_gb = Fraction(total_alloc_bytes, BYTES_PER_GIB)
        eff_avail_gb, refreshed_fmin_gb, _active_prof = check_uma_wired_growth_guards(
            self.governor,
            alloc_bytes=total_alloc_bytes,
            already_allocated_bytes=0,
            baseline_vm_swapouts=self._baseline_vm_swapouts,
            require_mlock=self.require_mlock,
            avail_gb_override=avail_gb_override,
        )

        self.budget_decision = self.governor.evaluate(
            working_set_gb=self.working_set_gb,
            anon_footprint_gb=eff_next_anon_gb,
            app_footprint_gb=self.app_footprint_gb,
            os_headroom_gb=self.os_headroom_gb,
            filecache_min_gb_override=refreshed_fmin_gb,
            avail_gb=eff_avail_gb,
            unfilled_chunk_gb=Fraction(0),
            step_gb=eff_step_gb,
            min_step_floor_gb=self.min_step_floor_gb,
        )
        if (
            not self.budget_decision.in_regime
            or self.budget_decision.status == "RED"
            or not self.budget_decision.compressor_safe
            or self.budget_decision.stepped_fill_clears_floor is False
        ):
            raise ArenaBudgetError(
                f"Two-class UMA governor refused wired ring (+{total_alloc_bytes} B): "
                f"{self.budget_decision.reason}"
            )

        try:
            for idx in range(self.total_slots):
                slot = self._alloc_one_slot(idx)
                self._slots.append(slot)
                self._initial_addrs[idx] = slot.addr
                self._allocated_bytes += slot.nbytes
                if slot.locked:
                    self._wired_bytes += slot.nbytes
        except BaseException:
            self.close()
            raise

    def _alloc_one_slot(self, idx: int) -> _RingSlot:
        nbytes = self.aligned_slot_bytes
        raw_mx_buf = None
        mx_buf = None
        np_view = None
        mm: mmap.mmap | None = None
        mm_offset = 0
        locked = False
        addr = 0

        try:
            if self.use_mlx:
                assert mx is not None
                if np is None:
                    raise RuntimeError("use_mlx=True requires numpy for zero-copy buffer address extraction")
                raw_mx_buf = mx.zeros((nbytes,), dtype=mx.uint8, stream=mx.cpu)
                mx.eval(raw_mx_buf)
                np_view = np.array(raw_mx_buf, copy=False)
                addr = int(np_view.ctypes.data)
                if addr % self.page_size != 0:
                    # Fallback with page-alignment padding if allocator sub-pooled a tiny slot.
                    raw_mx_buf = mx.zeros((nbytes + self.page_size,), dtype=mx.uint8, stream=mx.cpu)
                    mx.eval(raw_mx_buf)
                    raw_np = np.array(raw_mx_buf, copy=False)
                    base_addr = int(raw_np.ctypes.data)
                    pad = (self.page_size - (base_addr % self.page_size)) % self.page_size
                    mx_buf = raw_mx_buf[pad : pad + nbytes]
                    mx.eval(mx_buf)
                    np_view = np.array(mx_buf, copy=False)
                    addr = int(np_view.ctypes.data)
                    if addr != base_addr + pad or np_view.flags.owndata:
                        raise RuntimeError(
                            f"MLX padded slice copied buffer (got 0x{addr:x}, expected 0x{base_addr + pad:x}, "
                            f"owndata={np_view.flags.owndata})"
                        )
                    del raw_np
                else:
                    mx_buf = raw_mx_buf
                if np_view.flags.owndata:
                    raise RuntimeError("MLX ring slot np_view unexpectedly copied data (owndata=True)")
            else:
                os_page = max(4096, int(getattr(mmap, "PAGESIZE", 4096)))
                alloc_len = (nbytes + self.page_size) if self.page_size > os_page else nbytes
                mm = mmap.mmap(-1, alloc_len, access=mmap.ACCESS_WRITE)
                base_addr = _mmap_base_addr(mm)
                mm_offset = (self.page_size - (base_addr % self.page_size)) % self.page_size
                addr = base_addr + mm_offset
                touch_step = min(self.page_size, os_page)
                mv = memoryview(mm)
                try:
                    for off in range(mm_offset, mm_offset + nbytes, touch_step):
                        mv[off] = 0
                finally:
                    mv.release()

            if addr <= 0 or addr % self.page_size != 0:
                raise RuntimeError(
                    f"ring slot {idx} base 0x{addr:x} is not {self.page_size}-byte aligned"
                )

            if self.require_mlock:
                if _LIBC is None:
                    raise RuntimeError("libc mlock is unavailable on this host")
                rc = int(_LIBC.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes)))
                if rc != 0:
                    err = ctypes.get_errno()
                    raise OSError(
                        err,
                        f"mlock(slot={idx}, addr=0x{addr:x}, len={nbytes}) failed: {os.strerror(err)}",
                    )
                locked = True
        except BaseException:
            if locked and _LIBC is not None:
                _LIBC.munlock(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes))
            np_view = None
            mx_buf = None
            raw_mx_buf = None
            if mm is not None:
                mm.close()
            raise

        return _RingSlot(
            slot_idx=idx,
            raw_mx_buf=raw_mx_buf,
            mx_buf=mx_buf,
            np_view=np_view,
            mm=mm,
            addr=addr,
            nbytes=nbytes,
            locked=locked,
            mm_offset=mm_offset,
        )

    @property
    def allocated_bytes(self) -> int:
        return self._allocated_bytes

    @property
    def wired_bytes(self) -> int:
        return self._wired_bytes

    @property
    def locked_slots(self) -> int:
        return sum(1 for s in self._slots if s.locked)

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def min_generation(self) -> int:
        with self._lock:
            return self._min_generation

    @property
    def slot_addresses_immutable(self) -> bool:
        with self._lock:
            return all(self._initial_addrs.get(s.slot_idx) == s.addr for s in self._slots)

    def __enter__(self) -> "ZeroCopyMetalWiredRing":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _slot(self, slot_idx: int) -> _RingSlot:
        if self._closed:
            raise RuntimeError("ZeroCopyMetalWiredRing is closed")
        if isinstance(slot_idx, bool) or not isinstance(slot_idx, int):
            raise ValueError(f"slot_idx must be an int, got {slot_idx!r}")
        if slot_idx < 0 or slot_idx >= len(self._slots):
            raise IndexError(f"slot_idx={slot_idx} out of range (total_slots={len(self._slots)})")
        return self._slots[slot_idx]

    def slot_state(self, slot_idx: int) -> str:
        with self._lock:
            return self._slot(slot_idx).state

    def slots_in_use_by_thread(self, tid: int) -> int:
        """Count `IN_USE` slots currently held by thread `tid`."""
        with self._lock:
            if self._closed:
                return 0
            return sum(
                1 for s in self._slots if s.state == SLOT_IN_USE and s.in_use_tid == tid
            )

    def _run_gpu_barrier(
        self,
        *,
        pending_outs: Sequence[Any] | None = None,
    ) -> None:
        """Complete in-flight MLX/Metal GPU work outside `self._lock` (MAIN THREAD ONLY)."""
        if not self.use_mlx or mx is None:
            return
        if threading.get_ident() != self._owner_tid:
            raise RuntimeError(
                "MLX thread-safety fence: GPU completion barrier must run on the ring owner thread"
            )
        if pending_outs:
            mx.eval(*pending_outs)
        else:
            mx.synchronize()

    def acquire_free_slot(
        self,
        *,
        slot_idx: int | None = None,
        timeout_sec: float | None = None,
        cancel_check: Any = None,
    ) -> int:
        """Acquire a `FREE` slot and transition it to `DMA_WRITING`.

        - If `slot_idx` is explicitly specified and is NOT `FREE`, raises `SlotInUseError`
          immediately (strict overwrite fence).
        - If `slot_idx` is `None`, waits until any slot becomes `FREE`, `cancel_check()` becomes
          True, the ring starts closing, or `timeout_sec` expires.
        """
        deadline = None if timeout_sec is None else (time.monotonic() + max(0.0, float(timeout_sec)))
        with self._cond:
            if self._closed or self._closing:
                raise RuntimeError("ZeroCopyMetalWiredRing is closed")
            if slot_idx is not None:
                s = self._slot(slot_idx)
                if s.state != SLOT_FREE:
                    raise SlotInUseError(
                        f"Refused to overwrite slot {slot_idx} in state {s.state!r} "
                        f"(owner={s.owner_key}); call release_slot({slot_idx}) first."
                    )
                s.state = SLOT_DMA_WRITING
                s.reuse_count += 1
                return s.slot_idx

            while True:
                if self._closed or self._closing:
                    raise RuntimeError("ZeroCopyMetalWiredRing is closed")
                if cancel_check is not None and cancel_check():
                    raise PrefetchCancelledError("slot acquire cancelled")
                for s in self._slots:
                    if s.state == SLOT_FREE:
                        s.state = SLOT_DMA_WRITING
                        s.reuse_count += 1
                        return s.slot_idx
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise SlotInUseError("Timed out waiting for a FREE ring slot")
                    self._cond.wait(timeout=min(rem, 0.05))
                else:
                    self._cond.wait(timeout=0.05)

    @contextmanager
    def borrow_slot_dma(self, slot_idx: int) -> Iterator[tuple[int, int]]:
        """Pin a `DMA_WRITING` slot against concurrent `close()`/`munlock()`/`release_slot()`."""
        tid = threading.get_ident()
        with self._cond:
            if self._closed or self._closing:
                raise RuntimeError("ZeroCopyMetalWiredRing is closed")
            s = self._slot(slot_idx)
            if s.state != SLOT_DMA_WRITING:
                raise SlotInUseError(
                    f"slot {slot_idx} must be in {SLOT_DMA_WRITING!r} for DMA, got {s.state!r}"
                )
            addr = s.addr
            nbytes = s.nbytes
            s.active_dma_borrows += 1
            self._active_borrows += 1
            self._borrow_owners[tid] = self._borrow_owners.get(tid, 0) + 1
        try:
            yield addr, nbytes
        finally:
            with self._cond:
                s.active_dma_borrows -= 1
                self._active_borrows -= 1
                rem = self._borrow_owners.get(tid, 1) - 1
                if rem <= 0:
                    self._borrow_owners.pop(tid, None)
                else:
                    self._borrow_owners[tid] = rem
                if self._active_borrows == 0 and self._closing:
                    self._cond.notify_all()

    def mark_dma_ready(
        self,
        slot_idx: int,
        *,
        owner_key: tuple[int, int],
        record: ExpertRecord,
        generation: int | None = None,
    ) -> bool:
        """Atomically transition `DMA_WRITING -> READY` iff `generation >= _min_generation`.

        If a concurrent `cancel_inflight()` already advanced `_min_generation > generation`
        (or the ring is closing), atomically resets the slot to `SLOT_FREE`, notifies waiters,
        and returns `False` so cancelled slots can NEVER be stranded in `SLOT_READY`.
        Direct synchronous callers omitting `generation` (`None`) use `_min_generation`.
        """
        with self._cond:
            if self._closed:
                return False
            gen_i = self._min_generation if generation is None else int(generation)
            s = self._slot(slot_idx)
            if s.state != SLOT_DMA_WRITING:
                raise SlotInUseError(
                    f"Cannot mark slot {slot_idx} READY from state {s.state!r}"
                )
            if s.active_dma_borrows > 0:
                raise SlotInUseError(
                    f"Cannot mark slot {slot_idx} READY while DMA borrow is still active"
                )
            if self._closing or gen_i < self._min_generation:
                s.state = SLOT_FREE
                s.owner_key = None
                s.record = None
                s.generation = 0
                self._cond.notify_all()
                return False
            s.owner_key = owner_key
            s.record = record
            s.generation = gen_i
            s.state = SLOT_READY
            self._cond.notify_all()
            return True

    def claim_ready_slot(
        self,
        slot_idx: int,
        *,
        expected_generation: int | None = None,
        expected_owner: tuple[int, int] | None = None,
    ) -> _RingSlot:
        """Atomically transition `READY -> IN_USE` on main thread, verifying generation/owner."""
        with self._cond:
            if self._closed or self._closing:
                raise RuntimeError("ZeroCopyMetalWiredRing is closed")
            s = self._slot(slot_idx)
            if expected_generation is not None:
                exp_g = int(expected_generation)
                if exp_g < self._min_generation or s.generation != exp_g:
                    raise PrefetchCancelledError(
                        f"slot {slot_idx} generation={s.generation} != expected={exp_g} "
                        f"(min_generation={self._min_generation})"
                    )
            if s.state != SLOT_READY:
                raise SlotInUseError(
                    f"Cannot claim slot {slot_idx} in state {s.state!r} (expected READY)"
                )
            if expected_owner is not None and s.owner_key != expected_owner:
                raise PrefetchCancelledError(
                    f"slot {slot_idx} owner={s.owner_key} != expected={expected_owner}"
                )
            s.state = SLOT_IN_USE
            s.in_use_tid = threading.get_ident()
            s.viewed_mx = False
            return s

    def release_slot(
        self,
        slot_idx: int,
        *,
        pending_outs: Sequence[Any] | None = None,
        sync_gpu: bool | None = None,
    ) -> None:
        """Release an `IN_USE`, `READY`, or idle `DMA_WRITING` slot back to `FREE`.

        When `use_mlx=True` and the slot was viewed via `view_expert_mx()` (or `pending_outs` /
        `sync_gpu=True` is supplied), executes `mx.eval(*pending_outs)` or `mx.synchronize()`
        outside the ring lock BEFORE making the slot eligible for background DMA overwrite.
        """
        need_sync = False
        with self._cond:
            if self._closed:
                return
            s = self._slot(slot_idx)
            if s.active_dma_borrows > 0:
                raise SlotInUseError(
                    f"Cannot release slot {slot_idx} while {s.active_dma_borrows} DMA borrow(s) active"
                )
            if self.use_mlx and mx is not None and sync_gpu is not False:
                need_sync = bool(sync_gpu is True or pending_outs or s.viewed_mx)
        if need_sync:
            self._run_gpu_barrier(pending_outs=pending_outs)
        with self._cond:
            if self._closed:
                return
            s = self._slot(slot_idx)
            if s.active_dma_borrows > 0:
                raise SlotInUseError(
                    f"Cannot release slot {slot_idx} while {s.active_dma_borrows} DMA borrow(s) active"
                )
            s.state = SLOT_FREE
            s.owner_key = None
            s.record = None
            s.generation = 0
            s.viewed_mx = False
            s.in_use_tid = None
            self._cond.notify_all()

    def release_slot_if(
        self,
        slot_idx: int,
        *,
        expected_state: str | None = None,
        expected_generation: int | None = None,
        expected_owner: tuple[int, int] | None = None,
        pending_outs: Sequence[Any] | None = None,
        sync_gpu: bool | None = None,
    ) -> bool:
        """Atomically release `slot_idx` ONLY IF state/generation/owner all match (prevents cross-gen theft)."""
        need_sync = False
        with self._cond:
            if self._closed:
                return False
            s = self._slot(slot_idx)
            if s.active_dma_borrows > 0:
                return False
            if expected_state is not None and s.state != expected_state:
                return False
            if expected_generation is not None and s.generation != int(expected_generation):
                return False
            if expected_owner is not None and s.owner_key != expected_owner:
                return False
            if self.use_mlx and mx is not None and sync_gpu is not False:
                need_sync = bool(sync_gpu is True or pending_outs or s.viewed_mx)
        if need_sync:
            self._run_gpu_barrier(pending_outs=pending_outs)
        with self._cond:
            if self._closed:
                return False
            s = self._slot(slot_idx)
            if s.active_dma_borrows > 0:
                return False
            if expected_state is not None and s.state != expected_state:
                return False
            if expected_generation is not None and s.generation != int(expected_generation):
                return False
            if expected_owner is not None and s.owner_key != expected_owner:
                return False
            s.state = SLOT_FREE
            s.owner_key = None
            s.record = None
            s.generation = 0
            s.viewed_mx = False
            s.in_use_tid = None
            self._cond.notify_all()
            return True

    def any_matching_slot_viewed_mx(
        self,
        checks: Sequence[tuple[int, str, int, tuple[int, int]]],
    ) -> bool:
        """Check whether any matching `(slot_idx, state, generation, owner)` has `viewed_mx=True`."""
        with self._lock:
            if self._closed:
                return False
            for slot_idx, exp_state, exp_gen, exp_owner in checks:
                if 0 <= slot_idx < len(self._slots):
                    s = self._slots[slot_idx]
                    if (
                        s.state == exp_state
                        and s.generation == exp_gen
                        and s.owner_key == exp_owner
                        and s.viewed_mx
                    ):
                        return True
            return False

    def release_ready_stale(self, current_generation: int) -> int:
        """Atomically advance `_min_generation` and release all unclaimed stale `READY` slots."""
        gen_i = int(current_generation)
        released = 0
        with self._cond:
            if self._closed:
                return 0
            if gen_i > self._min_generation:
                self._min_generation = gen_i
            for s in self._slots:
                if s.state == SLOT_READY and s.generation < self._min_generation:
                    s.state = SLOT_FREE
                    s.owner_key = None
                    s.record = None
                    s.generation = 0
                    released += 1
            self._cond.notify_all()
        return released

    def notify_all(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def view_expert_mx(
        self,
        slot_idx: int,
        rec: ExpertRecord,
        *,
        mxfp4_weight_names: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Return zero-copy MLX array views over an `IN_USE` wired slot (MAIN THREAD ONLY).

        Subtensors listed in `mxfp4_weight_names` (stored as `U8` in `.experts`/safetensors)
        are reinterpreted zero-copy via `.view(mx.uint32)` with last dim divided by 4 so
        `mx.quantized_matmul(..., mode="mxfp4")` accepts them directly without copying.
        """
        if not self.use_mlx or mx is None:
            raise RuntimeError("view_expert_mx requires MLX-backed ZeroCopyMetalWiredRing")
        if threading.get_ident() != self._owner_tid:
            raise RuntimeError("MLX thread-safety fence: view_expert_mx must run on main thread")
        with self._lock:
            if self._closed or self._closing:
                raise RuntimeError("ZeroCopyMetalWiredRing is closed")
            s = self._slot(slot_idx)
            if s.state != SLOT_IN_USE:
                raise SlotInUseError(
                    f"slot {slot_idx} must be IN_USE to view on GPU, got {s.state!r}"
                )
            buf = s.mx_buf
            s_nbytes = s.nbytes
        assert buf is not None
        mxfp4_set = set(mxfp4_weight_names)
        views: dict[str, Any] = {}
        for se in rec.subtensors:
            if se.blob_offset < 0 or se.nbytes < 0 or se.blob_offset + se.nbytes > s_nbytes:
                raise ValueError(
                    f"Subtensor {se.name!r} range [{se.blob_offset}, {se.blob_offset + se.nbytes}) "
                    f"exceeds slot size {s_nbytes}"
                )
            raw_slice = buf[se.blob_offset : se.blob_offset + se.nbytes]
            if se.name in mxfp4_set:
                if se.dtype == "U8":
                    if len(se.shape) < 1:
                        raise ValueError(
                            f"MXFP4 weight {se.name!r} must have rank >= 1 for uint32 view, got shape={se.shape}"
                        )
                    if se.blob_offset % 4 != 0 or se.nbytes % 4 != 0 or se.shape[-1] % 4 != 0:
                        raise ValueError(
                            f"MXFP4 weight {se.name!r} requires 4-byte aligned offset/size for uint32 view "
                            f"(off={se.blob_offset}, nbytes={se.nbytes}, shape={se.shape})"
                        )
                    u32_shape = (*se.shape[:-1], se.shape[-1] // 4)
                    views[se.name] = raw_slice.view(mx.uint32).reshape(u32_shape)
                elif se.dtype == "U32":
                    if se.blob_offset % 4 != 0 or se.nbytes % 4 != 0:
                        raise ValueError(
                            f"MXFP4 weight {se.name!r} requires 4-byte aligned offset/size for uint32 view "
                            f"(off={se.blob_offset}, nbytes={se.nbytes}, shape={se.shape})"
                        )
                    views[se.name] = raw_slice.view(mx.uint32).reshape(se.shape)
                else:
                    raise ValueError(
                        f"Unsupported MXFP4 weight dtype {se.dtype!r} for {se.name!r}"
                    )
            else:
                if se.dtype not in _SAFETENSORS_TO_MX_DTYPE:
                    raise ValueError(
                        f"Unsupported safetensors dtype {se.dtype!r} for {se.name!r}"
                    )
                mx_dt = _SAFETENSORS_TO_MX_DTYPE[se.dtype]
                dt_size = int(mx_dt.size)
                req_align = max(4, dt_size)
                if se.blob_offset % req_align != 0 or se.nbytes % dt_size != 0:
                    raise ValueError(
                        f"Subtensor {se.name!r} ({se.dtype}) requires {req_align}-byte aligned offset "
                        f"and {dt_size}-byte aligned size (off={se.blob_offset}, nbytes={se.nbytes})"
                    )
                views[se.name] = raw_slice.view(mx_dt).reshape(se.shape)
        with self._lock:
            if not self._closed and 0 <= slot_idx < len(self._slots):
                self._slots[slot_idx].viewed_mx = True
        return views

    @contextmanager
    def borrow_slot_numpy(self, slot_idx: int) -> Iterator[memoryview]:
        """Borrow a writable byte `memoryview` over a slot (safe for pure-CPU view tests)."""
        tid = threading.get_ident()
        with self._cond:
            if self._closed or self._closing:
                raise RuntimeError("ZeroCopyMetalWiredRing is closed")
            s = self._slot(slot_idx)
            self._active_borrows += 1
            self._borrow_owners[tid] = self._borrow_owners.get(tid, 0) + 1
            np_v = s.np_view
            mm = s.mm
            mm_offset = s.mm_offset
            nbytes = s.nbytes
        raw_mv: memoryview | None = None
        sliced_mv: memoryview | None = None
        mv: memoryview | None = None
        try:
            if np_v is not None:
                raw_mv = memoryview(np_v)
                mv = raw_mv.cast("B")
            else:
                assert mm is not None
                raw_mv = memoryview(mm)
                if mm_offset == 0 and len(raw_mv) == nbytes:
                    mv = raw_mv.cast("B")
                else:
                    sliced_mv = raw_mv[mm_offset : mm_offset + nbytes]
                    mv = sliced_mv.cast("B")
            yield mv
        finally:
            if mv is not None:
                mv.release()
            if sliced_mv is not None and sliced_mv is not mv:
                sliced_mv.release()
            if raw_mv is not None and raw_mv is not mv:
                raw_mv.release()
            with self._cond:
                self._active_borrows -= 1
                rem = self._borrow_owners.get(tid, 1) - 1
                if rem <= 0:
                    self._borrow_owners.pop(tid, None)
                else:
                    self._borrow_owners[tid] = rem
                if self._active_borrows == 0 and self._closing:
                    self._cond.notify_all()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            state_counts: dict[str, int] = {
                SLOT_FREE: 0,
                SLOT_DMA_WRITING: 0,
                SLOT_READY: 0,
                SLOT_IN_USE: 0,
            }
            total_reuses = 0
            for s in self._slots:
                state_counts[s.state] = state_counts.get(s.state, 0) + 1
                total_reuses += s.reuse_count
            return {
                "page_size": self.page_size,
                "aligned_slot_bytes": self.aligned_slot_bytes,
                "total_slots": self.total_slots,
                "k_top": self.k_top,
                "num_layers": self.num_layers,
                "use_mlx": self.use_mlx,
                "require_mlock": self.require_mlock,
                "allocated_bytes": self._allocated_bytes,
                "wired_bytes": self._wired_bytes,
                "locked_slots": self.locked_slots,
                "slot_addresses_immutable": self.slot_addresses_immutable,
                "total_slot_reuses": total_reuses,
                "state_counts": state_counts,
                "is_closed": self._closed,
                "policy_receipt": dict(self.policy_receipt),
            }

    def close(self) -> None:
        """Idempotently drain active DMA borrows, `SLOT_IN_USE` slots & GPU work, `munlock()`, and release memory."""
        tid = threading.get_ident()
        need_gpu_sync = False
        with self._cond:
            if self._closed:
                return
            if self._borrow_owners.get(tid, 0) > 0:
                raise RuntimeError(
                    "Cannot close ZeroCopyMetalWiredRing while current thread holds an active borrow"
                )
            self._closing = True
            self._cond.notify_all()
            while self._active_borrows > 0 or any(
                s.state == SLOT_IN_USE and s.in_use_tid is not None and s.in_use_tid != tid
                for s in self._slots
            ):
                self._cond.wait()
            need_gpu_sync = bool(
                self.use_mlx and mx is not None and tid == self._owner_tid
            )
        if need_gpu_sync and mx is not None:
            mx.synchronize()
        with self._cond:
            if self._closed:
                return
            while self._active_borrows > 0 or any(
                s.state == SLOT_IN_USE and s.in_use_tid is not None and s.in_use_tid != tid
                for s in self._slots
            ):
                self._cond.wait()
            self._closed = True
            slots = self._slots
            self._slots = []

            first_exc: BaseException | None = None
            for s in slots:
                if s.locked and _LIBC is not None:
                    rc = int(_LIBC.munlock(ctypes.c_void_p(s.addr), ctypes.c_size_t(s.nbytes)))
                    if rc != 0 and first_exc is None:
                        err = ctypes.get_errno()
                        first_exc = OSError(
                            err,
                            f"munlock(slot={s.slot_idx}, addr=0x{s.addr:x}, len={s.nbytes}) failed: "
                            f"{os.strerror(err)}",
                        )
                    s.locked = False
                    self._wired_bytes = max(0, self._wired_bytes - s.nbytes)
                s.viewed_mx = False
                s.in_use_tid = None
                s.np_view = None
                s.mx_buf = None
                s.raw_mx_buf = None
                if s.mm is not None:
                    try:
                        s.mm.close()
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc
                    s.mm = None
            self._wired_bytes = 0
            self._allocated_bytes = 0
            self._cond.notify_all()
            if first_exc is not None:
                raise first_exc

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


@dataclass(frozen=True)
class LoadedExpertSlot:
    """One claimed `IN_USE` ring slot carrying an expert loaded by `CrossLayerReadAheadPrefetcher`."""

    layer_idx: int
    expert_idx: int
    slot_idx: int
    record: ExpertRecord
    dma_ms: float
    await_stall_ms: float
    generation: int = 0


class _PrefetchItem:
    __slots__ = (
        "generation",
        "layer_idx",
        "expert_idx",
        "verify_crc",
        "done_event",
        "slot_idx",
        "record",
        "dma_ms",
        "cancelled",
        "error",
    )

    def __init__(self, generation: int, layer_idx: int, expert_idx: int, verify_crc: bool) -> None:
        self.generation = generation
        self.layer_idx = layer_idx
        self.expert_idx = expert_idx
        self.verify_crc = verify_crc
        self.done_event = threading.Event()
        self.slot_idx: int | None = None
        self.record: ExpertRecord | None = None
        self.dma_ms: float = 0.0
        self.cancelled: bool = False
        self.error: BaseException | None = None


@dataclass(frozen=True)
class PrefetchBatch:
    """Handle returned by `prefetch_layer()` for non-blocking cross-layer overlap."""

    generation: int
    layer_idx: int
    expert_ids: tuple[int, ...]
    _items: tuple[_PrefetchItem, ...]


class CrossLayerReadAheadPrefetcher:
    """Dedicated `F_NOCACHE` I/O worker overlapping layer `l+1` `pread` behind layer `l` GPU compute.

    Zero-deadlock invariants:
    - Single dedicated worker thread (`QOS_CLASS_USER_INITIATED`) NEVER invokes `mx.*`.
    - Bounded queue + generation counter: `cancel_inflight()` increments generation, drains pending
      items, wakes all waiters on both prefetcher and ring, and returns stale `READY` slots to `FREE`.
    - `close()` is idempotent, cancels in-flight work, and joins the worker thread cleanly.
    """

    def __init__(
        self,
        reader: ExpertsSidecarReader,
        ring: ZeroCopyMetalWiredRing,
        *,
        max_queue_items: int = 256,
        verify_crc: bool = False,
        owns_ring: bool = False,
        per_item_delay_sec: float = 0.0,  # deterministic test hook for cancellation races
    ) -> None:
        if max_queue_items < 1:
            raise ValueError(f"max_queue_items must be >= 1, got {max_queue_items!r}")
        if ring.page_size < reader.page_size:
            raise ValueError(
                f"ring.page_size={ring.page_size} < reader.page_size={reader.page_size}; "
                "ring page_size must be at least reader.page_size for aligned DMA"
            )
        if ring.aligned_slot_bytes < reader.max_aligned_record_bytes:
            raise ValueError(
                f"ring.aligned_slot_bytes={ring.aligned_slot_bytes} < "
                f"reader.max_aligned_record_bytes={reader.max_aligned_record_bytes}"
            )
        self.reader = reader
        self.ring = ring
        self.max_queue_items = int(max_queue_items)
        self.verify_crc = bool(verify_crc)
        self.owns_ring = bool(owns_ring)
        self._per_item_delay_sec = max(0.0, float(per_item_delay_sec))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: deque[_PrefetchItem] = deque()
        # Monotonic across multiple prefetchers reusing one ring!
        self._generation: int = max(1, int(ring.min_generation))
        self._closed: bool = False

        self.submitted_experts: int = 0
        self.completed_experts: int = 0
        self.cancelled_experts: int = 0
        self.io_errors: int = 0
        self.total_dma_ms: float = 0.0
        self.total_await_stall_ms: float = 0.0

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="fs0rb0-io-prefetch",
            daemon=True,
        )
        self._worker.start()

    def __enter__(self) -> "CrossLayerReadAheadPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _is_stale_or_closed(self, generation: int) -> bool:
        with self._lock:
            return self._closed or generation != self._generation

    def _worker_loop(self) -> None:
        _set_io_worker_qos()
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if self._closed and not self._queue:
                    return
                item = self._queue.popleft()
                self._cond.notify_all()
                stale = self._closed or (item.generation != self._generation)

            if stale:
                item.cancelled = True
                item.done_event.set()
                with self._lock:
                    self.cancelled_experts += 1
                continue

            slot_idx: int | None = None
            try:
                slot_idx = self.ring.acquire_free_slot(
                    cancel_check=lambda g=item.generation: self._is_stale_or_closed(g)
                )
                if self._per_item_delay_sec > 0.0:
                    time.sleep(self._per_item_delay_sec)
                if self._is_stale_or_closed(item.generation):
                    self.ring.release_slot(slot_idx)
                    item.cancelled = True
                    with self._lock:
                        self.cancelled_experts += 1
                    item.done_event.set()
                    continue

                t0 = time.perf_counter()
                with self.ring.borrow_slot_dma(slot_idx) as (addr, nbytes):
                    rec = self.reader.read_expert_into_addr(
                        item.layer_idx,
                        item.expert_idx,
                        addr,
                        nbytes,
                        verify_crc=item.verify_crc,
                    )
                dma_ms = (time.perf_counter() - t0) * 1000.0

                # Atomic commit: `mark_dma_ready` checks `item.generation >= ring._min_generation`
                # under `ring._cond`, closing the cancel_inflight() TOCTOU window completely.
                pub_slot = slot_idx
                committed = self.ring.mark_dma_ready(
                    pub_slot,
                    owner_key=(item.layer_idx, item.expert_idx),
                    record=rec,
                    generation=item.generation,
                )
                # Ownership of `slot_idx` has transitioned out of `DMA_WRITING` (either `READY`
                # or `FREE` if stale); clear `slot_idx` so `except:` never unconditionally releases
                # a published/reused slot.
                slot_idx = None
                if not committed or self._is_stale_or_closed(item.generation):
                    if committed:
                        self.ring.release_slot_if(
                            pub_slot,
                            expected_state=SLOT_READY,
                            expected_generation=item.generation,
                            expected_owner=(item.layer_idx, item.expert_idx),
                        )
                    item.cancelled = True
                    with self._lock:
                        self.cancelled_experts += 1
                else:
                    item.slot_idx = pub_slot
                    item.record = rec
                    item.dma_ms = dma_ms
                    with self._lock:
                        self.completed_experts += 1
                        self.total_dma_ms += dma_ms
            except PrefetchCancelledError:
                if slot_idx is not None:
                    self.ring.release_slot(slot_idx)
                item.cancelled = True
                with self._lock:
                    self.cancelled_experts += 1
            except BaseException as exc:
                if slot_idx is not None:
                    self.ring.release_slot(slot_idx)
                item.error = exc
                with self._lock:
                    self.io_errors += 1
            finally:
                item.done_event.set()

    def prefetch_layer(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        *,
        verify_crc: bool | None = None,
    ) -> PrefetchBatch:
        """Non-blockingly enqueue layer experts for background `F_NOCACHE` zero-copy read-ahead.

        Fails closed (never blocks the owner thread) if `len(expert_ids) > ring.total_slots`
        (use `prefetch_layer_waves()` for `B > 1` unions exceeding ring capacity) or if the
        bounded queue cannot accept the full batch atomically (`SlotInUseError`).
        """
        eff_verify = self.verify_crc if verify_crc is None else bool(verify_crc)
        eids = tuple(int(e) for e in expert_ids)
        if len(eids) > self.ring.total_slots:
            raise ValueError(
                f"prefetch_layer requested {len(eids)} experts for layer {layer_idx}, exceeding "
                f"ring.total_slots={self.ring.total_slots}; use prefetch_layer_waves() or size ring >= U(B)"
            )
        items: list[_PrefetchItem] = []
        with self._cond:
            if self._closed:
                raise RuntimeError("CrossLayerReadAheadPrefetcher is closed")
            if len(self._queue) + len(eids) > self.max_queue_items:
                raise SlotInUseError(
                    f"Prefetch queue capacity exceeded ({len(self._queue)} + {len(eids)} > "
                    f"max_queue_items={self.max_queue_items}); await/release pending batches or "
                    f"cancel_inflight() before enqueuing more."
                )
            gen = self._generation
            for eid in eids:
                it = _PrefetchItem(gen, int(layer_idx), eid, eff_verify)
                self._queue.append(it)
                items.append(it)
                self.submitted_experts += 1
            self._cond.notify_all()
        return PrefetchBatch(
            generation=gen,
            layer_idx=int(layer_idx),
            expert_ids=eids,
            _items=tuple(items),
        )

    def prefetch_layer_waves(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        *,
        wave_size: int | None = None,
        verify_crc: bool | None = None,
        timeout_sec: float | None = None,
    ) -> Iterator[list[LoadedExpertSlot]]:
        """Stream an arbitrarily wide `B > 1` expert union `U(B)` in bounded deadlock-free waves.

        Uses double-buffered lookahead whenever `wave_size <= total_slots // 2` (overlapping wave
        `i+1` DMA behind wave `i` compute) and single-buffered streaming otherwise. Each yielded
        wave is released (with GPU barrier if viewed) automatically after the caller's loop body;
        calling `release_batch(loaded, pending_outs=...)` early inside the loop body is idempotent.
        """
        eids = tuple(int(e) for e in expert_ids)
        if not eids:
            return
        max_wave = max(1, self.ring.total_slots)
        eff_wave = (
            max(1, min(max_wave // 2, self.max_queue_items))
            if wave_size is None
            else int(wave_size)
        )
        if eff_wave < 1 or eff_wave > max_wave:
            raise ValueError(f"wave_size must be in [1, {max_wave}], got {wave_size!r}")
        chunks = [eids[i : i + eff_wave] for i in range(0, len(eids), eff_wave)]
        double_buffer = eff_wave <= (self.ring.total_slots // 2)

        next_batch: PrefetchBatch | None = self.prefetch_layer(
            layer_idx, chunks[0], verify_crc=verify_crc
        )
        try:
            for idx in range(len(chunks)):
                assert next_batch is not None
                cur_batch = next_batch
                next_batch = None
                loaded = self.await_batch(cur_batch, timeout_sec=timeout_sec)
                try:
                    if double_buffer and idx + 1 < len(chunks):
                        next_batch = self.prefetch_layer(
                            layer_idx, chunks[idx + 1], verify_crc=verify_crc
                        )
                    yield loaded
                finally:
                    self.release_batch(loaded)
                if not double_buffer and idx + 1 < len(chunks):
                    next_batch = self.prefetch_layer(
                        layer_idx, chunks[idx + 1], verify_crc=verify_crc
                    )
        finally:
            if next_batch is not None:
                self._cancel_generation_if_current(next_batch.generation)

    def _cancel_generation_if_current(self, generation: int) -> int:
        """Advance generation & reclaim slots if `generation` is still current (used on timeout)."""
        cancelled_now = 0
        new_gen: int | None = None
        with self._cond:
            if self._generation == generation:
                self._generation += 1
                new_gen = self._generation
                while self._queue:
                    it = self._queue.popleft()
                    it.cancelled = True
                    it.done_event.set()
                    self.cancelled_experts += 1
                    cancelled_now += 1
                self._cond.notify_all()
        if new_gen is not None:
            self.ring.release_ready_stale(new_gen)
            self.ring.notify_all()
        return cancelled_now

    def await_batch(
        self,
        batch: PrefetchBatch,
        *,
        timeout_sec: float | None = None,
    ) -> list[LoadedExpertSlot]:
        """Wait for prefetched layer experts and atomically claim their ring slots (`READY -> IN_USE`).

        Guarantees:
        - Rejects stale/cancelled generations with `PrefetchCancelledError` (never claims a cancelled
          or newer-generation reused slot).
        - On `TimeoutError`, cancels the timed-out generation and reclaims all queued, in-flight,
          and already-`READY` slots so the ring can never deadlock from exhaustion.
        - Error cleanup uses generation/owner-checked `release_slot_if` (never steals newer-gen slots).
        """
        loaded: list[LoadedExpertSlot] = []
        deadline = None if timeout_sec is None else (time.monotonic() + max(0.0, float(timeout_sec)))
        try:
            if self._is_stale_or_closed(batch.generation):
                raise PrefetchCancelledError(
                    f"Batch generation {batch.generation} was cancelled or prefetcher closed"
                )
            held_by_me = self.ring.slots_in_use_by_thread(threading.get_ident())
            if held_by_me + len(batch._items) > self.ring.total_slots:
                self._cancel_generation_if_current(batch.generation)
                raise SlotInUseError(
                    f"Cannot await {len(batch._items)} slots while current thread already holds "
                    f"{held_by_me} IN_USE slots (total_slots={self.ring.total_slots}); "
                    f"release previous batches first or use prefetch_layer_waves()."
                )
            for it in batch._items:
                t0 = time.perf_counter()
                if deadline is None:
                    it.done_event.wait()
                else:
                    rem = max(0.0, deadline - time.monotonic())
                    if not it.done_event.wait(timeout=rem):
                        self._cancel_generation_if_current(batch.generation)
                        raise TimeoutError(
                            f"Timed out awaiting expert ({it.layer_idx}, {it.expert_idx})"
                        )
                stall_ms = (time.perf_counter() - t0) * 1000.0
                if self._is_stale_or_closed(it.generation):
                    raise PrefetchCancelledError(
                        f"Prefetch generation {it.generation} cancelled for expert ({it.layer_idx}, {it.expert_idx})"
                    )
                if it.error is not None:
                    self._cancel_generation_if_current(batch.generation)
                    raise it.error
                if it.cancelled or it.slot_idx is None or it.record is None:
                    raise PrefetchCancelledError(
                        f"Prefetch cancelled for expert ({it.layer_idx}, {it.expert_idx})"
                    )
                owner = (it.layer_idx, it.expert_idx)
                self.ring.claim_ready_slot(
                    it.slot_idx,
                    expected_generation=it.generation,
                    expected_owner=owner,
                )
                if self._is_stale_or_closed(it.generation):
                    self.ring.release_slot_if(
                        it.slot_idx,
                        expected_state=SLOT_IN_USE,
                        expected_generation=it.generation,
                        expected_owner=owner,
                        sync_gpu=False,
                    )
                    raise PrefetchCancelledError(
                        f"Prefetch generation {it.generation} cancelled concurrently with claim"
                    )
                with self._lock:
                    self.total_await_stall_ms += stall_ms
                loaded.append(
                    LoadedExpertSlot(
                        layer_idx=it.layer_idx,
                        expert_idx=it.expert_idx,
                        slot_idx=it.slot_idx,
                        record=it.record,
                        dma_ms=it.dma_ms,
                        await_stall_ms=stall_ms,
                        generation=it.generation,
                    )
                )
            return loaded
        except BaseException:
            # Cancel batch generation first so any still-queued or DMA_WRITING sibling items
            # self-reclaim instead of landing in SLOT_READY and starving the ring.
            self._cancel_generation_if_current(batch.generation)
            # Release ONLY slots proven to belong to this exact `(generation, owner)` — zero theft!
            claimed_ids: set[int] = set()
            for item in loaded:
                claimed_ids.add(item.slot_idx)
                self.ring.release_slot_if(
                    item.slot_idx,
                    expected_state=SLOT_IN_USE,
                    expected_generation=item.generation,
                    expected_owner=(item.layer_idx, item.expert_idx),
                    sync_gpu=False,
                )
            for it in batch._items:
                if it.slot_idx is not None and it.slot_idx not in claimed_ids:
                    self.ring.release_slot_if(
                        it.slot_idx,
                        expected_state=SLOT_READY,
                        expected_generation=it.generation,
                        expected_owner=(it.layer_idx, it.expert_idx),
                        sync_gpu=False,
                    )
            raise

    def release_batch(
        self,
        loaded: Sequence[LoadedExpertSlot],
        *,
        pending_outs: Sequence[Any] | None = None,
        sync_gpu: bool | None = None,
    ) -> int:
        """Release matching `(generation, owner)` `IN_USE` slots back to `FREE` after GPU completion.

        Executes a single batched GPU barrier (`mx.eval(*pending_outs)` if provided, else
        `mx.synchronize()` when any matching slot was viewed via `view_expert_mx()`) BEFORE
        transitioning slots back to `FREE`, and uses `release_slot_if` so duplicate/stale calls
        can NEVER steal recycled slots. Returns the count of slots released.
        """
        if not loaded:
            return 0
        checks = [
            (item.slot_idx, SLOT_IN_USE, item.generation, (item.layer_idx, item.expert_idx))
            for item in loaded
        ]
        if (
            self.ring.use_mlx
            and mx is not None
            and sync_gpu is not False
            and (
                sync_gpu is True
                or bool(pending_outs)
                or self.ring.any_matching_slot_viewed_mx(checks)
            )
        ):
            self.ring._run_gpu_barrier(pending_outs=pending_outs)
        released = 0
        for item in loaded:
            if self.ring.release_slot_if(
                item.slot_idx,
                expected_state=SLOT_IN_USE,
                expected_generation=item.generation,
                expected_owner=(item.layer_idx, item.expert_idx),
                sync_gpu=False,
            ):
                released += 1
        return released

    def cancel_inflight(self) -> int:
        """Zero-deadlock generation-scoped cancellation of queued & unclaimed prefetches."""
        cancelled_now = 0
        with self._cond:
            self._generation += 1
            new_gen = self._generation
            while self._queue:
                it = self._queue.popleft()
                it.cancelled = True
                it.done_event.set()
                self.cancelled_experts += 1
                cancelled_now += 1
            self._cond.notify_all()
        self.ring.release_ready_stale(new_gen)
        self.ring.notify_all()
        return cancelled_now

    @property
    def is_fully_closed(self) -> bool:
        """Return True iff closed, worker thread has exited, and any owned ring is closed."""
        with self._lock:
            closed = self._closed
        return bool(
            closed
            and not self._worker.is_alive()
            and (not self.owns_ring or self.ring.is_closed)
        )

    def close(self) -> None:
        """Idempotently cancel in-flight work, join the I/O worker cleanly, and close owned ring."""
        with self._cond:
            already_closed = self._closed
            if not already_closed:
                self._closed = True
                self._generation += 1
                while self._queue:
                    it = self._queue.popleft()
                    it.cancelled = True
                    it.done_event.set()
                    self.cancelled_experts += 1
                self._cond.notify_all()
            close_gen = self._generation
        if already_closed and self.is_fully_closed:
            return
        self.ring.release_ready_stale(close_gen)
        self.ring.notify_all()
        if self._worker.is_alive() and threading.current_thread() is not self._worker:
            self._worker.join(timeout=10.0)
            if self._worker.is_alive():
                raise RuntimeError("CrossLayerReadAheadPrefetcher worker thread failed to exit")
        self.ring.release_ready_stale(close_gen)
        if self.owns_ring:
            self.ring.close()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            dma_ms = self.total_dma_ms
            stall_ms = self.total_await_stall_ms
            submitted = self.submitted_experts
            completed = self.completed_experts
            cancelled = self.cancelled_experts
            io_errors = self.io_errors
            closed = self._closed
            queue_depth = len(self._queue)
        # Snapshot prefetcher scalars first, release `self._lock`, then query reader/ring
        # to preserve strict lock ordering (`ring._lock` -> `prefetcher._lock`) and prevent AB-BA deadlock.
        hidden_frac = max(0.0, min(1.0, 1.0 - (stall_ms / dma_ms))) if dma_ms > 0.0 else 0.0
        return {
            "submitted_experts": submitted,
            "completed_experts": completed,
            "cancelled_experts": cancelled,
            "io_errors": io_errors,
            "queue_depth": queue_depth,
            "total_dma_ms": round(dma_ms, 4),
            "total_await_stall_ms": round(stall_ms, 4),
            "observed_hidden_io_fraction": round(hidden_frac, 4),
            "worker_alive": self._worker.is_alive(),
            "closed": closed,
            "reader_stats": self.reader.stats(),
            "ring_stats": self.ring.stats(),
        }


def classify_stream_operating_point(
    *,
    t_comp_ms: float,
    t_miss_raw_ms: float,
    overlap_eta: float,
    hit_rate: float,
    tensor_bytes: Sequence[int] | None = None,
    page_bytes: int = DEFAULT_PAGE_SIZE,
    uma_active_bytes: float | None = None,
    uma_miss_bytes: float | None = None,
    uma_bw_bytes_per_sec: float | None = None,
) -> dict[str, Any]:
    """Classify observed streaming operating point via lazy `fast_codecs.theorems` or stdlib fallback."""
    return _eval_tiered_ssd_moe_overlap_phase(
        t_comp_ms,
        t_miss_raw_ms,
        overlap_eta,
        hit_rate,
        tensor_bytes=tensor_bytes,
        page_bytes=page_bytes,
        uma_active_bytes=uma_active_bytes,
        uma_miss_bytes=uma_miss_bytes,
        uma_bw_bytes_per_sec=uma_bw_bytes_per_sec,
    )


def create_tiered_offload_stack(
    reader: ExpertsSidecarReader,
    *,
    total_slots: int,
    k_top: int,
    num_layers: int,
    working_set_gb: float,
    os_headroom_gb: int | float | Fraction | None = None,
    min_step_floor_gb: int | float | Fraction | None = None,
    base_anon_bytes: int | None = None,
    app_footprint_gb: int | float | Fraction = 0,
    use_mlx: bool = True,
    require_mlock: bool = True,
    verify_crc: bool = False,
    enforce_resident_threshold: bool = True,
    max_unique_experts_per_layer: int | None = None,
) -> tuple[TwoClassUmaGovernor, ZeroCopyMetalWiredRing, CrossLayerReadAheadPrefetcher]:
    """Build a policy-checked `(governor, wired_ring, prefetcher)` stack for tiered MoE offload.

    Enforces host-bucket-aware ASMO Row 42, FMA `#20` (`total_slots >= max(k_top * num_layers, U(B))`),
    and live Darwin `filecache_min` two-class UMA caps.
    When `base_anon_bytes` is omitted, accounts for the live process `phys_footprint_bytes` so
    `anonFootprintCap` and `CompressorSafe` budget existing resident weights honestly.
    When `min_step_floor_gb` is omitted, uses bucket-scaled post-`filecache_min` headroom
    (`default_min_step_floor_gb(profile.phys_gib)`).
    The returned `CrossLayerReadAheadPrefetcher` owns the ring (`owns_ring=True`), so closing
    the prefetcher releases all wired memory deterministically.
    """
    if getattr(reader, "_closing", False):
        raise RuntimeError("ExpertsSidecarReader is closed")
    profile = read_darwin_uma_profile()
    if base_anon_bytes is not None and not _is_int_like(base_anon_bytes):
        raise ValueError(f"base_anon_bytes must be a non-negative int, got {base_anon_bytes!r}")
    eff_base_anon = (
        int(profile.phys_footprint_bytes)
        if base_anon_bytes is None
        else int(base_anon_bytes)
    )
    eff_step_floor = (
        default_min_step_floor_gb(profile.phys_gib)
        if min_step_floor_gb is None
        else min_step_floor_gb
    )
    governor = TwoClassUmaGovernor(
        profile,
        os_headroom_gb=os_headroom_gb,
        min_step_floor_gb=eff_step_floor,
    )
    ring_page_size = max(int(reader.page_size), int(profile.page_size_bytes))
    ring = ZeroCopyMetalWiredRing(
        slot_bytes=max(reader.max_aligned_record_bytes, ring_page_size),
        total_slots=total_slots,
        k_top=k_top,
        num_layers=num_layers,
        working_set_gb=working_set_gb,
        governor=governor,
        min_step_floor_gb=eff_step_floor,
        base_anon_bytes=eff_base_anon,
        app_footprint_gb=app_footprint_gb,
        use_mlx=use_mlx,
        require_mlock=require_mlock,
        enforce_resident_threshold=enforce_resident_threshold,
        page_size=ring_page_size,
        max_unique_experts_per_layer=max_unique_experts_per_layer,
    )
    try:
        prefetcher = CrossLayerReadAheadPrefetcher(
            reader,
            ring,
            verify_crc=verify_crc,
            owns_ring=True,
        )
    except BaseException:
        ring.close()
        raise
    return governor, ring, prefetcher
