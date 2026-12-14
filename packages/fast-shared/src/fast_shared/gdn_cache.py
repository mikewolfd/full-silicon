"""Unified Gated Delta Network (`GDN`) slot caches, resting `RHT-128` snapshots, and ragged replay banks.

Canonical shared implementation unifying `fast-qwen4` and `fast-qwen3` rolling/single-slot GDN state
management (`fs-mduc`, unblocking `fs-p75t` B=1 straggler handoff & B<=4 ragged tail speculation):

- `DeltaSlotCache`: single/batched GDN conv + recurrent state container with deferred `ReplaySsmRingBuffer`.
- `DeltaSlotSnapshot`: detached, `PrefixTree`/`PrefixDiskStore`-accountable single-slot GDN snapshot
  (`gdn_raw`, `gdn_i8`, `gdn_i8ef4`, and opt-in resting `gdn_rht128` / `gdn_fp16`).
- `RollingDeltaSlotCache`: fixed `[B_slots, ...]` GDN conv & recurrent slot banks with raw-bit slot
  isolation, `extract_b1_cache` (0.0 ULP active handoff supporting both Qwen4 and Qwen3 `DeltaSlotCache`),
  `slice_for_slots`/`scatter_from_subcache`, `commit_replay_ragged`/`flush_replay_ring`, and atomic
  two-phase `_prepare_restore`/`_apply_prepared_restore`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import inspect
import math
import threading
from typing import Any

import mlx.core as mx
import numpy as np

from .gdn_kernels import (
    GDN_BLK32_STATE_MODES,
    ReplaySsmRingBuffer,
    dequantize_gdn_state,
    normalize_gdn_state_mode,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
    resolve_replay_ssm_policy,
)

RESTING_GDN_CODEC_RHT128: str = "rht128_vint8_g32_fp16"
_VALID_RESTING_GDN_CODECS: frozenset[str] = frozenset(
    {"auto", "none", "raw", "fp32", "rht128", RESTING_GDN_CODEC_RHT128}
)
_COMPRESSED_GDN_SNAPSHOT_KINDS: frozenset[str] = frozenset({"gdn_rht128", "gdn_fp16"})
_UNCOMPRESSED_GDN_SNAPSHOT_KINDS: frozenset[str] = frozenset({"gdn_raw", "gdn_i8", "gdn_i8ef4"})
# Remains opt-in (`"none"`) by default after live M4 Pro verification (`fs-u342`):
# RHT-128 meets all SNR (>=45.04 dB Qwen4-35B 30L, >=45.33 dB Qwen3.5-4B 24L) and shrink
# (3.45x RAM/disk, 61.41 -> 17.81 MiB) gates, but ~45.6 dB int8 resting quantization still causes
# autoregressive greedy flips (80/128 Qwen3.5-4B, 128/128 Qwen4-35B; gsm_widgets 35 -> 3) and
# +4.39 ms restore overhead on 30 layers (>2.5 ms gate). Opt in via `compress_gdn_state=True` or
# `resting_snapshot_codec="rht128_vint8_g32_fp16"` for high-concurrency memory-constrained serving.
_AUTO_RESTING_GDN_CODEC: str = "none"
_AUTO_CODEC_HOOKS: list[Callable[[], str | None]] = []
_RHT128_MIN_KEY_DIM: int = 128
_RHT128_GROUP_SIZE: int = 32
_MAX_THREAD_SCRATCH_ELEMS: int = 2 * 1024 * 1024  # 8 MiB float32 thread-local decode scratch cap
_DECODE_SCRATCH_LOCAL = threading.local()


def _register_auto_resting_gdn_codec_hook(hook: Callable[[], str | None]) -> None:
    """Register a zero-coupling fallback provider for compatibility re-export modules."""
    if hook not in _AUTO_CODEC_HOOKS:
        _AUTO_CODEC_HOOKS.append(hook)


def _detach_copy(arr: mx.array) -> mx.array:
    """Create a fresh contiguous allocation that does not pin a larger source bank."""
    if arr.size == 0:
        return mx.zeros(arr.shape, dtype=arr.dtype)
    return mx.contiguous(mx.take(arr, mx.arange(arr.shape[0], dtype=mx.int32), axis=0))


def _slot_ids(slot_ids: Any, batch: int, slots: int) -> tuple[int, ...]:
    ids = tuple(range(batch)) if slot_ids is None else tuple(slot_ids)
    if (
        len(ids) != batch
        or len(set(ids)) != batch
        or any(
            isinstance(i, (bool, np.bool_))
            or not isinstance(i, (int, np.integer))
            or not 0 <= int(i) < slots
            for i in ids
        )
    ):
        raise ValueError("provide one unique valid host slot ID per row")
    return tuple(int(i) for i in ids)


def resolve_resting_gdn_codec(compress_gdn_state: bool | str = "auto") -> str:
    """Validate and resolve the resting GDN snapshot codec (`'rht128_vint8_g32_fp16'` or `'none'`)."""
    if isinstance(compress_gdn_state, bool):
        return RESTING_GDN_CODEC_RHT128 if compress_gdn_state else "none"
    if isinstance(compress_gdn_state, str):
        norm = compress_gdn_state.strip().lower()
        if norm == "auto":
            if _AUTO_RESTING_GDN_CODEC != "none":
                return _AUTO_RESTING_GDN_CODEC
            for hook in _AUTO_CODEC_HOOKS:
                val = hook()
                if isinstance(val, str) and val != "none":
                    return val
            return _AUTO_RESTING_GDN_CODEC
        if norm in ("none", "raw", "fp32"):
            return "none"
        if norm in ("rht128", RESTING_GDN_CODEC_RHT128):
            return RESTING_GDN_CODEC_RHT128
    raise ValueError(
        f"compress_gdn_state must be bool or one of {sorted(_VALID_RESTING_GDN_CODECS)}, "
        f"got {compress_gdn_state!r}"
    )


def _validate_layer_idx(layer_idx: int) -> int:
    if isinstance(layer_idx, (bool, np.bool_)) or not isinstance(layer_idx, (int, np.integer)):
        raise ValueError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
    val = int(layer_idx)
    if val < 0:
        raise ValueError(f"layer_idx must be >= 0, got {layer_idx!r}")
    return val


def _validate_slot_id(slot_id: int, b_slots: int) -> int:
    if isinstance(slot_id, (bool, np.bool_)) or not isinstance(slot_id, (int, np.integer)):
        raise ValueError(f"slot_id must be an integer in [0, {b_slots}), got {slot_id!r}")
    return _slot_ids((int(slot_id),), 1, b_slots)[0]


def _validate_min_snr_db(min_snr_db: float | None) -> float | None:
    if min_snr_db is None:
        return None
    if isinstance(min_snr_db, (bool, np.bool_)) or not isinstance(
        min_snr_db, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"min_snr_db must be a finite float, got {min_snr_db!r}")
    val = float(min_snr_db)
    if not math.isfinite(val):
        raise ValueError(f"min_snr_db must be finite, got {min_snr_db!r}")
    return val


def _expected_gdn_snapshot_kind(state_mode: str) -> str:
    norm = normalize_gdn_state_mode(state_mode)
    if norm == "int8_ef4":
        return "gdn_i8ef4"
    if norm == "int8_blk32":
        return "gdn_i8"
    return "gdn_raw"


def _detach_or_repeat_mx(arr: mx.array, repeat_b: int) -> mx.array:
    return mx.repeat(arr, repeat_b, axis=0) if repeat_b > 1 else _detach_copy(arr)


def _validate_b1_mx_tensor(
    arr: Any,
    *,
    name: str,
    expected_dtype: mx.Dtype | None = None,
) -> None:
    if not isinstance(arr, mx.array):
        raise TypeError(f"{name} must be mx.array, got {type(arr).__name__}")
    if arr.ndim < 1 or int(arr.shape[0]) != 1:
        raise ValueError(f"{name} must have ndim >= 1 and batch dim 1, got shape {arr.shape}")
    if expected_dtype is not None and arr.dtype != expected_dtype:
        raise ValueError(f"{name} dtype {arr.dtype!r} does not match expected {expected_dtype!r}")


def _delta_b1_existing_batch_size(entry: DeltaSlotCache) -> int | None:
    """Return the existing batch dimension of `entry` (inspecting conv, raw rec, and pending replay ring)."""
    dims: list[int] = []
    if entry.conv_state is not None and entry.conv_state.ndim >= 1:
        dims.append(int(entry.conv_state.shape[0]))
    raw_b = entry._raw_rec_base()
    if isinstance(raw_b, tuple):
        for p in raw_b:
            if isinstance(p, mx.array) and p.ndim >= 1:
                dims.append(int(p.shape[0]))
    elif isinstance(raw_b, mx.array) and raw_b.ndim >= 1:
        dims.append(int(raw_b.shape[0]))
    if entry.replay_ring is not None and entry.replay_ring.has_pending:
        packed = entry.replay_ring.packed_arrays()
        if packed is not None and len(packed) > 0 and isinstance(packed[0], mx.array) and packed[0].ndim >= 1:
            dims.append(int(packed[0].shape[0]))
    if not dims:
        return None
    first = dims[0]
    if any(d != first for d in dims[1:]):
        raise ValueError(f"Inconsistent DeltaSlotCache batch dimensions: {dims}")
    return first


def _prepare_delta_b1_restore(
    entry: DeltaSlotCache,
    gs: Any,
    *,
    repeat_b: int = 1,
) -> tuple[mx.array | None, mx.array | tuple[mx.array, ...] | None]:
    """Validate and prepare a `DeltaSlotCache` restore payload without mutating `entry`."""
    norm_live = normalize_gdn_state_mode(entry.state_mode)
    if isinstance(gs, tuple) and len(gs) == 4 and gs[0] == "delta_b1":
        _, snap_mode, conv, rec = gs
        if not isinstance(snap_mode, str):
            raise ValueError(f"Legacy delta_b1 state_mode must be str, got {snap_mode!r}")
        norm_snap = normalize_gdn_state_mode(snap_mode)
        if norm_snap != norm_live:
            raise ValueError(
                f"Legacy delta_b1 mode {snap_mode!r} does not match DeltaSlotCache mode {entry.state_mode!r}"
            )
        if conv is not None:
            _validate_b1_mx_tensor(conv, name="Legacy delta_b1 conv")
        if norm_live in GDN_BLK32_STATE_MODES:
            exp_len = 3 if norm_live == "int8_ef4" else 2
            if rec is None:
                new_rec: mx.array | tuple[mx.array, ...] | None = None
            elif isinstance(rec, tuple):
                if len(rec) != exp_len:
                    raise ValueError(
                        f"Legacy delta_b1 {norm_live!r} rec requires a {exp_len}-tuple, got len={len(rec)}"
                    )
                for idx_p, p in enumerate(rec):
                    _validate_b1_mx_tensor(p, name=f"Legacy delta_b1 {norm_live} rec[{idx_p}]")
                new_rec = tuple(_detach_or_repeat_mx(p, repeat_b) for p in rec)
            else:
                raise ValueError(
                    f"Legacy delta_b1 {norm_live!r} rec must be a {exp_len}-tuple of mx.array or None, "
                    f"got {type(rec).__name__}"
                )
        else:
            exp_dt = mx.bfloat16 if norm_live == "bf16" else mx.float32
            if rec is None:
                new_rec = None
            elif isinstance(rec, tuple):
                raise ValueError(
                    f"Legacy delta_b1 {norm_live!r} rec must be mx.array or None, not tuple"
                )
            else:
                _validate_b1_mx_tensor(rec, name="Legacy delta_b1 rec", expected_dtype=exp_dt)
                new_rec = _detach_or_repeat_mx(rec, repeat_b)
        new_conv = _detach_or_repeat_mx(conv, repeat_b) if conv is not None else None
        return new_conv, new_rec

    if isinstance(gs, DeltaSlotSnapshot):
        if gs.conv is not None:
            _validate_b1_mx_tensor(gs.conv, name="GDN snapshot conv")
        if gs.kind in _COMPRESSED_GDN_SNAPSHOT_KINDS:
            if norm_live != "fp32":
                raise ValueError(
                    f"Compressed GDN snapshot kind {gs.kind!r} requires live fp32 "
                    f"DeltaSlotCache, got mode={entry.state_mode!r}"
                )
            rec_f32 = _decode_resting_gdn_snapshot_rec(gs)
            new_conv = _detach_or_repeat_mx(gs.conv, repeat_b) if gs.conv is not None else None
            new_rec = mx.repeat(rec_f32, repeat_b, axis=0) if repeat_b > 1 else rec_f32
            return new_conv, new_rec
        if gs.kind in _UNCOMPRESSED_GDN_SNAPSHOT_KINDS:
            expected_kind = _expected_gdn_snapshot_kind(norm_live)
            if gs.kind != expected_kind:
                raise ValueError(
                    f"GDN snapshot kind {gs.kind!r} does not match DeltaSlotCache mode {entry.state_mode!r} "
                    f"(expected {expected_kind!r})"
                )
            if gs.kind in ("gdn_i8", "gdn_i8ef4"):
                exp_len = 3 if gs.kind == "gdn_i8ef4" else 2
                if not isinstance(gs.rec, tuple) or len(gs.rec) != exp_len:
                    raise ValueError(f"GDN packed snapshot {gs.kind!r} requires a {exp_len}-tuple of mx.array")
                for idx_p, p in enumerate(gs.rec):
                    _validate_b1_mx_tensor(p, name=f"GDN packed snapshot {gs.kind} rec[{idx_p}]")
                new_rec = tuple(_detach_or_repeat_mx(p, repeat_b) for p in gs.rec)
            else:
                exp_dt = mx.bfloat16 if norm_live == "bf16" else mx.float32
                if gs.rec is None:
                    new_rec = None
                else:
                    _validate_b1_mx_tensor(gs.rec, name="GDN raw snapshot rec", expected_dtype=exp_dt)
                    new_rec = _detach_or_repeat_mx(gs.rec, repeat_b)
            new_conv = _detach_or_repeat_mx(gs.conv, repeat_b) if gs.conv is not None else None
            return new_conv, new_rec
        raise ValueError(f"Unsupported GDN snapshot kind: {gs.kind!r}")

    raise TypeError(f"Unsupported GDN snapshot payload type for DeltaSlotCache: {type(gs).__name__}")


def _import_resting_state_codec():
    """Lazily import `fast_shared._state_codec_neon` so module import stays zero-overhead."""
    from . import _state_codec_neon as sc

    return sc


def _get_decode_scratch_f32(
    target_shape: tuple[int, ...],
    *avoid_arrays: np.ndarray,
) -> np.ndarray:
    """Return a thread-local writeable C-contiguous float32 scratch buffer avoiding macOS mmap churn."""
    n_elems = int(math.prod(target_shape))
    if n_elems <= 0 or n_elems > _MAX_THREAD_SCRATCH_ELEMS:
        return np.empty(target_shape, dtype=np.float32)
    buf = getattr(_DECODE_SCRATCH_LOCAL, "buf_f32", None)
    if buf is None or int(buf.size) < n_elems or not buf.flags.c_contiguous or not buf.flags.writeable:
        buf = np.empty((n_elems,), dtype=np.float32)
        _DECODE_SCRATCH_LOCAL.buf_f32 = buf
    view = buf[:n_elems].reshape(target_shape)
    for arr in avoid_arrays:
        if np.shares_memory(view, arr):
            return np.empty(target_shape, dtype=np.float32)
    return view


def _is_rht128_fp32_eligible(rec_src: Any) -> bool:
    if not isinstance(rec_src, mx.array):
        return False
    if rec_src.dtype != mx.float32 or rec_src.ndim != 4 or rec_src.size <= 0:
        return False
    _, hv, dv, dk = (int(d) for d in rec_src.shape)
    return hv > 0 and dv > 0 and dk >= _RHT128_MIN_KEY_DIM and (dk % _RHT128_MIN_KEY_DIM) == 0


def _encode_resting_gdn_slot_fp32(
    rec_src: mx.array,
    *,
    slot_id: int | None,
    layer_idx: int,
    min_snr_db: float | None = None,
) -> tuple[str, Any, tuple[int, int] | None] | None:
    """Compress one resting `[1, Hv, Dv, Dk]` FP32 GDN slot via RHT-128 + Layer-0/adaptive FP16 guard.

    Returns ``(kind, rec_payload, codec_meta)`` for compressed snapshots (``'gdn_rht128'`` or
    ``'gdn_fp16'``), or ``None`` when the tensor is ineligible or falls back to lossless raw FP32.
    """
    if not _is_rht128_fp32_eligible(rec_src):
        return None
    shape = tuple(int(d) for d in rec_src.shape)
    if slot_id is not None:
        s = _validate_slot_id(slot_id, shape[0])
    else:
        if shape[0] != 1:
            return None
        s = None

    sc = _import_resting_state_codec()
    valid_min_snr = _validate_min_snr_db(min_snr_db)
    eff_min_snr = sc.RHT128_DEFAULT_MIN_SNR_DB if valid_min_snr is None else valid_min_snr

    mv: memoryview | None = None
    full_np: np.ndarray | None = None
    cand_np: np.ndarray | None = None
    slot_np: np.ndarray | None = None
    try:
        try:
            mv = memoryview(rec_src)
        except (BufferError, TypeError, ValueError):
            mv = None
        if mv is not None and mv.c_contiguous and mv.nbytes == int(rec_src.nbytes):
            full_np = np.frombuffer(mv, dtype=np.float32).reshape(shape)
            cand_np = full_np if s is None else full_np[s : s + 1]
            if cand_np.flags.c_contiguous:
                slot_np = cand_np
        if slot_np is None:
            cand_np = None
            full_np = None
            if mv is not None:
                mv.release()
                mv = None
            sliced = rec_src if s is None else rec_src[s : s + 1]
            contig = mx.contiguous(sliced)
            mx.eval(contig)  # guard: allow-eval
            slot_np = np.ascontiguousarray(np.asarray(contig, dtype=np.float32), dtype=np.float32)

        pkt = sc.encode_resting_state(
            slot_np,
            layer_idx=int(layer_idx),
            min_snr_db=eff_min_snr,
            layer0_passthrough="fp16",
        )
    finally:
        slot_np = None
        cand_np = None
        full_np = None
        if mv is not None:
            mv.release()

    if pkt.mode == sc.RHT128_CODEC_NAME and pkt.codes_i8 is not None and pkt.scales_u16 is not None:
        codes = np.ascontiguousarray(pkt.codes_i8, dtype=np.int8)
        scales = np.ascontiguousarray(pkt.scales_u16, dtype=np.uint16)
        codes.setflags(write=False)
        scales.setflags(write=False)
        return ("gdn_rht128", (codes, scales), (int(pkt.seed), int(pkt.rows_per_head)))
    if pkt.mode == "fp16" and pkt.raw_payload is not None:
        f16_u16 = np.ascontiguousarray(pkt.raw_payload, dtype=np.uint16)
        f16_u16.setflags(write=False)
        return ("gdn_fp16", f16_u16, None)
    return None


def _decode_resting_gdn_snapshot_rec(
    snapshot: DeltaSlotSnapshot,
    *,
    expected_shape: tuple[int, int, int, int] | None = None,
) -> mx.array:
    """Decode a compressed ``gdn_rht128`` or ``gdn_fp16`` :class:`DeltaSlotSnapshot` back to FP32."""
    sc = _import_resting_state_codec()
    if snapshot.kind == "gdn_rht128":
        if not isinstance(snapshot.rec, tuple) or len(snapshot.rec) != 2:
            raise ValueError("GDN RHT-128 snapshot rec must be a (codes_i8, scales_u16) 2-tuple")
        codes_raw, scales_raw = snapshot.rec
        if isinstance(codes_raw, mx.array):
            if codes_raw.dtype != mx.int8:
                raise ValueError(f"GDN RHT-128 codes must be int8, got {codes_raw.dtype!r}")
            codes_np = np.ascontiguousarray(np.asarray(codes_raw), dtype=np.int8)
        elif isinstance(codes_raw, np.ndarray):
            if codes_raw.dtype != np.int8:
                raise ValueError(f"GDN RHT-128 codes must be int8, got {codes_raw.dtype!r}")
            codes_np = codes_raw if codes_raw.flags.c_contiguous else np.ascontiguousarray(codes_raw, dtype=np.int8)
        else:
            raise ValueError("GDN RHT-128 codes must be an int8 array")

        if isinstance(scales_raw, mx.array):
            if scales_raw.dtype == mx.uint16:
                scales_np = np.ascontiguousarray(np.asarray(scales_raw), dtype=np.uint16)
            elif scales_raw.dtype == mx.float16:
                scales_np = np.ascontiguousarray(np.asarray(scales_raw), dtype=np.float16).view(np.uint16)
            else:
                raise ValueError(f"GDN RHT-128 scales must be uint16/float16, got {scales_raw.dtype!r}")
        elif isinstance(scales_raw, np.ndarray):
            if scales_raw.dtype == np.uint16:
                scales_np = (
                    scales_raw
                    if scales_raw.flags.c_contiguous
                    else np.ascontiguousarray(scales_raw, dtype=np.uint16)
                )
            elif scales_raw.dtype == np.float16:
                scales_np = np.ascontiguousarray(scales_raw, dtype=np.float16).view(np.uint16)
            else:
                raise ValueError(f"GDN RHT-128 scales must be uint16/float16, got {scales_raw.dtype!r}")
        else:
            raise ValueError("GDN RHT-128 scales must be a uint16/float16 array")

        if codes_np.ndim != 4 or int(codes_np.shape[0]) != 1:
            raise ValueError(f"GDN RHT-128 snapshot codes shape mismatch: {codes_np.shape}")
        target_shape = tuple(int(d) for d in codes_np.shape)
        if target_shape[-1] < _RHT128_MIN_KEY_DIM or (target_shape[-1] % _RHT128_MIN_KEY_DIM) != 0:
            raise ValueError(f"GDN RHT-128 snapshot key dim must be a multiple of 128, got {target_shape}")
        if expected_shape is not None and target_shape != expected_shape:
            raise ValueError(
                f"GDN RHT-128 snapshot shape {target_shape} does not match expected {expected_shape}"
            )
        exp_scales_shape = (*target_shape[:-1], target_shape[-1] // _RHT128_GROUP_SIZE)
        if tuple(int(d) for d in scales_np.shape) != exp_scales_shape:
            raise ValueError(
                f"GDN RHT-128 scales shape {scales_np.shape} does not match expected {exp_scales_shape}"
            )
        meta = snapshot.codec_meta
        if not isinstance(meta, tuple) or len(meta) != 2:
            raise ValueError("GDN RHT-128 snapshot requires codec_meta=(seed, rows_per_head)")
        seed_raw, rph_raw = meta
        if (
            isinstance(seed_raw, (bool, np.bool_))
            or not isinstance(seed_raw, (int, np.integer))
            or isinstance(rph_raw, (bool, np.bool_))
            or not isinstance(rph_raw, (int, np.integer))
        ):
            raise ValueError(f"Invalid GDN RHT-128 codec_meta: {meta!r}")
        seed_int = int(seed_raw)
        rph_int = int(rph_raw)
        if not (0 <= seed_int <= 0xFFFFFFFFFFFFFFFF) or not (0 <= rph_int <= 0x7FFFFFFFFFFFFFFF):
            raise ValueError(f"GDN RHT-128 codec_meta out of range: {meta!r}")

        scratch = _get_decode_scratch_f32(target_shape, codes_np, scales_np)
        sc.rht128_decode(
            codes_np,
            scales_np,
            shape=target_shape,
            seed=seed_int,
            rows_per_head=rph_int,
            out=scratch,
        )
        return mx.array(scratch)

    if snapshot.kind == "gdn_fp16":
        rec_raw = snapshot.rec
        if rec_raw is None or isinstance(rec_raw, tuple):
            raise ValueError("GDN FP16 snapshot rec must be a single uint16/float16 array")
        if isinstance(rec_raw, mx.array):
            if rec_raw.dtype not in (mx.uint16, mx.float16):
                raise ValueError(f"GDN FP16 snapshot rec must be uint16/float16, got {rec_raw.dtype!r}")
            target_shape = tuple(int(d) for d in rec_raw.shape)
            if len(target_shape) != 4 or target_shape[0] != 1:
                raise ValueError(f"GDN FP16 snapshot shape mismatch: {target_shape}")
            if expected_shape is not None and target_shape != expected_shape:
                raise ValueError(
                    f"GDN FP16 snapshot shape {target_shape} does not match expected {expected_shape}"
                )
            f16_mx = rec_raw.view(mx.float16) if rec_raw.dtype == mx.uint16 else rec_raw
            return _detach_copy(f16_mx.astype(mx.float32))  # guard: allow-fp32
        if not isinstance(rec_raw, np.ndarray) or rec_raw.dtype not in (np.uint16, np.float16):
            raise ValueError("GDN FP16 snapshot rec must be a uint16/float16 array")
        target_shape = tuple(int(d) for d in rec_raw.shape)
        if len(target_shape) != 4 or target_shape[0] != 1:
            raise ValueError(f"GDN FP16 snapshot shape mismatch: {target_shape}")
        if expected_shape is not None and target_shape != expected_shape:
            raise ValueError(
                f"GDN FP16 snapshot shape {target_shape} does not match expected {expected_shape}"
            )
        u16_np = (
            rec_raw
            if (rec_raw.dtype == np.uint16 and rec_raw.flags.c_contiguous)
            else (
                np.ascontiguousarray(rec_raw, dtype=np.float16).view(np.uint16)
                if rec_raw.dtype == np.float16
                else np.ascontiguousarray(rec_raw, dtype=np.uint16)
            )
        )
        scratch = _get_decode_scratch_f32(target_shape, u16_np)
        pkt = sc.RestingStatePacket(
            mode="fp16",
            fp16_passthrough=True,
            shape=target_shape,
            seed=0,
            rows_per_head=0,
            codes_i8=None,
            scales_u16=None,
            raw_payload=u16_np,
            snr_db=float("nan"),
            raw_nbytes=int(u16_np.size) * 4,
            compressed_nbytes=int(u16_np.nbytes),
            fallback_reason="",
            isa="",
        )
        sc.decode_resting_state(pkt, out=scratch)
        return mx.array(scratch)

    raise ValueError(f"Unsupported compressed GDN snapshot kind: {snapshot.kind!r}")


def snapshot_nbytes(obj: Any) -> int:
    """Recursively measure exact byte footprint of a hybrid prefix snapshot payload."""
    if obj is None or isinstance(obj, (int, float, bool, str, np.generic)):
        return 0
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, memoryview):
        return int(obj.nbytes)
    cls = type(obj)
    if cls.__name__.lower().endswith("dtype") and str(getattr(cls, "__module__", "")).startswith(
        ("mlx", "numpy")
    ):
        return 0
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, int) and not isinstance(nb, bool):
        return nb
    if isinstance(obj, (tuple, list)):
        return sum(snapshot_nbytes(item) for item in obj)
    if isinstance(obj, dict):
        return sum(snapshot_nbytes(val) for val in obj.values())
    raise TypeError(
        f"Cannot determine exact byte size for snapshot payload of type {type(obj).__name__}"
    )


class DeltaSlotCache:
    """Keep the convolution window and recurrence state between calls."""

    def __init__(
        self,
        state_mode: str = "fp32",
        conv_state: mx.array | None = None,
        rec_state: mx.array | tuple[mx.array, ...] | None = None,
        *,
        replay_ring: ReplaySsmRingBuffer | None = None,
        replay_window: int = 16,
        eff_state_mode: str | None = None,
        layer_idx: int = 1,
    ) -> None:
        if int(replay_window) < 1:
            raise ValueError(f"replay_window must be >= 1, got {replay_window}")
        self.state_mode: str = str(state_mode)
        self.conv_state: mx.array | None = conv_state
        self._rec_state: mx.array | tuple[mx.array, ...] | None = rec_state
        self.replay_ring: ReplaySsmRingBuffer | None = replay_ring
        self.replay_window: int = int(replay_window)
        self._eff_state_mode: str | None = eff_state_mode
        self.layer_idx: int = _validate_layer_idx(layer_idx)

    def _raw_rec_base(self) -> mx.array | tuple[mx.array, ...] | None:
        return self._rec_state

    def _set_raw_rec_base(self, value: mx.array | tuple[mx.array, ...] | None) -> None:
        self._rec_state = value

    def flush_replay_ring(self, *, eff_mode: str | None = None) -> None:
        """Flush any deferred ReplaySSM ring entries into `_rec_state` in FP32."""
        if self.replay_ring is not None and self.replay_ring.has_pending:
            mode = (
                eff_mode
                if eff_mode is not None
                else (self._eff_state_mode if self._eff_state_mode is not None else self.state_mode)
            )
            self._rec_state = self.replay_ring.flush(
                self._rec_state,
                state_mode=mode,
                exact_order=False,
            )

    def _raw_rec_snapshot(self) -> mx.array | tuple[mx.array, ...] | None:
        self.flush_replay_ring()
        return self._rec_state

    @property
    def rec_state(self) -> mx.array | tuple[mx.array, ...] | None:
        self.flush_replay_ring()
        return self._rec_state

    @rec_state.setter
    def rec_state(self, value: mx.array | tuple[mx.array, ...] | None) -> None:
        if self.replay_ring is not None:
            self.replay_ring.reset()
        self._rec_state = value


@dataclass(frozen=True)
class DeltaSlotSnapshot:
    """Detached single-slot GDN state (`gdn_raw` / `gdn_i8` / `gdn_i8ef4` / `gdn_rht128` / `gdn_fp16`) accountable by `PrefixTree`."""

    kind: str
    conv: mx.array | None
    rec: mx.array | np.ndarray | tuple[mx.array, ...] | tuple[np.ndarray, ...] | None
    codec_meta: tuple[int, int] | None = None

    @property
    def is_compressed(self) -> bool:
        return self.kind in _COMPRESSED_GDN_SNAPSHOT_KINDS

    @property
    def nbytes(self) -> int:
        conv_bytes = int(self.conv.nbytes) if self.conv is not None else 0
        if self.rec is None:
            rec_bytes = 0
        elif isinstance(self.rec, tuple):
            rec_bytes = sum(int(part.nbytes) for part in self.rec if part is not None)
        else:
            rec_bytes = int(self.rec.nbytes)
        return conv_bytes + rec_bytes

    def arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        if isinstance(self.conv, mx.array):
            out.append(self.conv)
        if isinstance(self.rec, tuple):
            for part in self.rec:
                if isinstance(part, mx.array):
                    out.append(part)
        elif isinstance(self.rec, mx.array):
            out.append(self.rec)
        return out


@lru_cache(maxsize=64)
def _cls_init_param_flags(cls: type) -> tuple[bool, bool]:
    """Return `(accepts_rec_codes, accepts_layer_idx)` for `cls.__init__`."""
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return (False, False)
    return ("rec_codes" in params, "layer_idx" in params)


class RollingDeltaSlotCache:
    """Fixed `[B_slots, ...]` GDN conv and recurrence banks with raw-bit slot isolation."""

    def __init__(
        self,
        b_slots: int,
        conv_depth: int,
        channels: int,
        hv: int,
        dv: int,
        dk: int,
        *,
        state_mode: str = "fp32",
        conv_dtype: mx.Dtype = mx.bfloat16,
        replay_window: int | None = None,
        layer_idx: int = 1,
        resting_snapshot_codec: bool | str = "auto",
        cache_cls: type | None = None,
    ) -> None:
        if min(b_slots, channels, hv, dv, dk) <= 0 or conv_depth < 0:
            raise ValueError("invalid RollingDeltaSlotCache dimensions")
        self.layer_idx = _validate_layer_idx(layer_idx)
        resolve_resting_gdn_codec(resting_snapshot_codec)
        self.resting_snapshot_codec: bool | str = (
            resting_snapshot_codec
            if isinstance(resting_snapshot_codec, bool)
            else str(resting_snapshot_codec).strip().lower()
        )
        self.b_slots = int(b_slots)
        self.conv_depth = int(conv_depth)
        self.channels = int(channels)
        self.hv = int(hv)
        self.dv = int(dv)
        self.dk = int(dk)
        self._cache_cls: type | None = cache_cls
        self.state_mode = normalize_gdn_state_mode(state_mode)
        if self.state_mode in GDN_BLK32_STATE_MODES and (self.dk < 32 or self.dk % 32 != 0):
            self.state_mode = "fp32"
        self.conv_dtype = conv_dtype
        _, eff_replay_w = resolve_replay_ssm_policy(
            b_slots=self.b_slots,
            has_rollback=True,
            window_size=replay_window,
        )
        self.replay_window: int = int(eff_replay_w)
        self.replay_ring: ReplaySsmRingBuffer | None = None
        self._eff_state_mode: str = self.state_mode
        self.conv_state = mx.zeros(
            (self.b_slots, self.conv_depth, self.channels), dtype=conv_dtype
        )
        self.rec_codes: mx.array | None = None
        self.rec_scales: mx.array | None = None
        self.rec_ef: mx.array | None = None
        self.rec_state: mx.array | None = None
        if self.state_mode in GDN_BLK32_STATE_MODES:
            self.rec_codes, self.rec_scales, self.rec_ef = self._zero_blk32(self.b_slots)
        else:
            st_dt = mx.bfloat16 if self.state_mode == "bf16" else mx.float32
            self.rec_state = mx.zeros(
                (self.b_slots, self.hv, self.dv, self.dk), dtype=st_dt
            )

    @property
    def d_conv(self) -> int:
        return self.channels

    @property
    def num_v_heads(self) -> int:
        return self.hv

    @property
    def head_v_dim(self) -> int:
        return self.dv

    @property
    def head_k_dim(self) -> int:
        return self.dk

    @property
    def snapshot_kind(self) -> str:
        if self.state_mode == "int8_ef4":
            return "gdn_i8ef4"
        if self.state_mode == "int8_blk32":
            return "gdn_i8"
        return "gdn_raw"

    def _zero_blk32(self, n: int) -> tuple[mx.array, mx.array, mx.array | None]:
        shape = (n, self.hv, self.dv)
        return (
            mx.zeros((*shape, self.dk), dtype=mx.int8),
            mx.zeros((*shape, self.dk // 32), dtype=mx.bfloat16),
            mx.zeros((*shape, self.dk // 4), dtype=mx.uint16)
            if self.state_mode == "int8_ef4"
            else None,
        )

    def _blk32_pools(self) -> tuple[mx.array, ...]:
        assert self.rec_codes is not None and self.rec_scales is not None
        if self.rec_ef is None:
            return (self.rec_codes, self.rec_scales)
        return (self.rec_codes, self.rec_scales, self.rec_ef)

    def _build_subcache(
        self,
        conv: mx.array | None,
        rec: mx.array | tuple[mx.array, ...] | None,
        *,
        cache_cls: type | None = None,
        **cache_kwargs: Any,
    ) -> Any:
        target_cls = cache_cls if cache_cls is not None else (self._cache_cls or DeltaSlotCache)
        has_rec_codes, has_layer_idx = _cls_init_param_flags(target_cls)
        kw = dict(cache_kwargs)
        eff_mode = kw.pop("state_mode", self.state_mode)
        if has_layer_idx and "layer_idx" not in kw:
            kw["layer_idx"] = self.layer_idx
        if has_rec_codes and isinstance(rec, tuple):
            codes = rec[0]
            scales = rec[1]
            ef = rec[2] if len(rec) > 2 else None
            return target_cls(
                conv_state=conv,
                state_mode=eff_mode,
                rec_codes=codes,
                rec_scales=scales,
                rec_ef=ef,
                **kw,
            )
        return target_cls(
            state_mode=eff_mode,
            conv_state=conv,
            rec_state=rec,
            **kw,
        )

    def write_slots(
        self,
        slot_idx: mx.array | Sequence[int],
        rec: mx.array | tuple[mx.array, ...],
    ) -> None:
        """Write per-slot recurrent state (`rec` in this cache's own layout) into `slot_idx` in-place."""
        idx = slot_idx if isinstance(slot_idx, mx.array) else mx.array(slot_idx, dtype=mx.int32)
        if isinstance(rec, tuple):
            pools = self._blk32_pools()
            if len(rec) != len(pools):
                raise ValueError("GDN packed state tuple does not match pool layout")
            for pool, part in zip(pools, rec):
                pool[idx] = part
        else:
            assert self.rec_state is not None
            self.rec_state[idx] = (
                rec if rec.dtype == self.rec_state.dtype else rec.astype(self.rec_state.dtype)
            )

    def _raw_rec_base(self, slot_ids: Any = None) -> mx.array | tuple[mx.array, ...]:
        if slot_ids is None:
            if self.state_mode in GDN_BLK32_STATE_MODES:
                return self._blk32_pools()
            assert self.rec_state is not None
            return self.rec_state
        idx = mx.array(slot_ids, dtype=mx.int32) if not isinstance(slot_ids, mx.array) else slot_ids
        if self.state_mode in GDN_BLK32_STATE_MODES:
            return tuple(mx.take(p, idx, axis=0) for p in self._blk32_pools())
        assert self.rec_state is not None
        return mx.take(self.rec_state, idx, axis=0)

    def flush_replay_ring(self, *, eff_mode: str | None = None) -> None:
        """Flush any pending per-slot ragged ReplaySSM ring entries into the rolling bank (`fs-9sq4`)."""
        if self.replay_ring is not None and self.replay_ring.has_pending:
            mode = eff_mode or self._eff_state_mode or self.state_mode
            base = self._raw_rec_base()
            flushed = self.replay_ring.flush(
                base,
                state_mode=mode,
                exact_order=False,
            )
            if flushed is not None:
                self.write_slots(mx.arange(self.b_slots, dtype=mx.int32), flushed)

    def commit_replay_ragged(
        self,
        k_acc: mx.array,
        vt_acc: mx.array,
        *,
        valid_lengths: Sequence[int] | mx.array,
        slot_ids: Sequence[int] | None = None,
        g_acc: mx.array | None = None,
        log_g_acc: mx.array | None = None,
        eff_mode: str | None = None,
    ) -> bool:
        """Append per-slot ragged accepted deltas into the rolling ReplaySSM ring (`W=8` cap at `B>=16`)."""
        mode = eff_mode or self._eff_state_mode or self.state_mode
        if self.replay_ring is None:
            self.replay_ring = ReplaySsmRingBuffer(window_size=self.replay_window)
        if slot_ids is not None:
            slots = _slot_ids(slot_ids, len(slot_ids), self.b_slots)
            if len(slots) != self.b_slots or slots != tuple(range(self.b_slots)):
                _, a_len, hk, dk = (int(d) for d in k_acc.shape)
                hv, dv = int(vt_acc.shape[2]), int(vt_acc.shape[3])
                full_k = mx.zeros((self.b_slots, a_len, hk, dk), dtype=k_acc.dtype)
                full_vt = mx.zeros((self.b_slots, a_len, hv, dv), dtype=vt_acc.dtype)
                idx = mx.array(slots, dtype=mx.int32)
                full_k[idx] = k_acc
                full_vt[idx] = vt_acc
                if isinstance(valid_lengths, mx.array):
                    mx.eval(valid_lengths)  # guard: allow-eval
                    v_sub = [int(x) for x in valid_lengths.tolist()]  # guard: allow-sync
                else:
                    v_sub = [int(x) for x in valid_lengths]
                full_vl = [0] * self.b_slots
                for s_i, na in zip(slots, v_sub):
                    full_vl[s_i] = na
                if log_g_acc is not None:
                    full_lg = mx.zeros((self.b_slots, a_len, hv), dtype=mx.float32)  # guard: allow-fp32
                    full_lg[idx] = log_g_acc.astype(mx.float32)  # guard: allow-fp32
                    k_acc, vt_acc, log_g_acc, g_acc, valid_lengths = full_k, full_vt, full_lg, None, full_vl
                else:
                    assert g_acc is not None
                    full_g = mx.ones((self.b_slots, a_len, hv), dtype=mx.float32)  # guard: allow-fp32
                    full_g[idx] = g_acc.astype(mx.float32)  # guard: allow-fp32
                    k_acc, vt_acc, g_acc, log_g_acc, valid_lengths = full_k, full_vt, full_g, None, full_vl
        base = self._raw_rec_base()
        new_base, flushed = self.replay_ring.append_and_maybe_flush_ragged(
            base,
            k_acc,
            vt_acc,
            valid_lengths=valid_lengths,
            g=g_acc,
            log_g=log_g_acc,
            state_mode=mode,
            exact_order=False,
        )
        if flushed and new_base is not None:
            self.write_slots(mx.arange(self.b_slots, dtype=mx.int32), new_base)
        return flushed

    def slice_for_slots(
        self,
        slot_ids: mx.array | Sequence[int],
        *,
        cache_cls: type | None = None,
        **cache_kwargs: Any,
    ) -> Any:
        """Materialize a sub-cache view for `slot_ids` (`DeltaSlotCache` or `cache_cls`)."""
        self.flush_replay_ring()
        idx = slot_ids if isinstance(slot_ids, mx.array) else mx.array(slot_ids, dtype=mx.int32)
        conv = mx.take(self.conv_state, idx, axis=0)
        if self.state_mode in GDN_BLK32_STATE_MODES:
            rec: mx.array | tuple[mx.array, ...] = tuple(
                mx.take(p, idx, axis=0) for p in self._blk32_pools()
            )
        else:
            assert self.rec_state is not None
            rec = mx.take(self.rec_state, idx, axis=0)
        return self._build_subcache(conv, rec, cache_cls=cache_cls, **cache_kwargs)

    def scatter_from_subcache(
        self,
        slot_ids: mx.array | Sequence[int],
        sub_cache: Any,
    ) -> None:
        """Scatter updated `sub_cache` state back into persistent `slot_ids` in-place."""
        idx = slot_ids if isinstance(slot_ids, mx.array) else mx.array(slot_ids, dtype=mx.int32)
        if self.replay_ring is not None and self.replay_ring.has_pending:
            s_host = (
                tuple(int(x) for x in idx.tolist())  # guard: allow-sync
                if isinstance(slot_ids, mx.array)
                else tuple(int(x) for x in slot_ids)
            )
            self.replay_ring.reset_slots(s_host)
        if sub_cache.conv_state is not None:
            self.conv_state[idx] = (
                sub_cache.conv_state
                if sub_cache.conv_state.dtype == self.conv_state.dtype
                else sub_cache.conv_state.astype(self.conv_state.dtype)
            )

        if self.state_mode in GDN_BLK32_STATE_MODES:
            raw_fn = getattr(sub_cache, "_raw_rec_snapshot", None)
            rec = raw_fn() if callable(raw_fn) else sub_cache.rec_state
            if rec is None:
                return
            if not isinstance(rec, tuple):
                rec = (
                    quantize_gdn_state_ef4(rec)
                    if self.rec_ef is not None
                    else quantize_gdn_state_blk32(rec)
                )
            elif self.rec_ef is not None and len(rec) < 3:
                ef_z = self._zero_blk32(int(rec[0].shape[0]))[2]
                assert ef_z is not None
                rec = (rec[0], rec[1], ef_z)
            self.write_slots(idx, rec[: len(self._blk32_pools())])
            return

        dense = sub_cache.rec_state
        if isinstance(dense, tuple):
            target_dt = mx.bfloat16 if self.state_mode == "bf16" else mx.float32
            dense = dequantize_gdn_state(dense, dtype=target_dt)
        if dense is not None:
            self.write_slots(idx, dense)

    def reset_slots(self, slot_ids: mx.array | Sequence[int]) -> None:
        """Zero `conv_state` and recurrent state for freed/newly admitted `slot_ids`."""
        if isinstance(slot_ids, mx.array):
            idx = slot_ids.astype(mx.int32) if slot_ids.dtype != mx.int32 else slot_ids
            n = int(idx.size)
            if n == 0:
                return
            if self.replay_ring is not None and self.replay_ring.has_pending:
                slots_host = _slot_ids([int(x) for x in idx.tolist()], n, self.b_slots)  # guard: allow-sync
                self.replay_ring.reset_slots(slots_host)
        else:
            slots = tuple(slot_ids)
            if not slots:
                return
            slots = _slot_ids(slots, len(slots), self.b_slots)
            if self.replay_ring is not None and self.replay_ring.has_pending:
                self.replay_ring.reset_slots(slots)
            idx = mx.array(slots, dtype=mx.int32)
            n = len(slots)
        self.conv_state[idx] = mx.zeros(
            (n, self.conv_depth, self.channels), dtype=self.conv_dtype
        )
        if self.state_mode in GDN_BLK32_STATE_MODES:
            codes, scales, ef = self._zero_blk32(n)
            assert self.rec_codes is not None and self.rec_scales is not None
            self.rec_codes[idx] = codes
            self.rec_scales[idx] = scales
            if self.rec_ef is not None and ef is not None:
                self.rec_ef[idx] = ef
        else:
            assert self.rec_state is not None
            self.rec_state[idx] = mx.zeros(
                (n, self.hv, self.dv, self.dk), dtype=self.rec_state.dtype
            )

    def snapshot_slot(
        self,
        slot_id: int,
        *,
        materialize: bool = True,
        compress_gdn_state: bool | str | None = None,
        min_snr_db: float | None = None,
        layer_idx: int | None = None,
    ) -> DeltaSlotSnapshot:
        """Capture detached single-slot GDN state; compresses resting FP32 Dk=128 via RHT-128 when enabled."""
        s = _validate_slot_id(slot_id, self.b_slots)
        eff_layer_idx = self.layer_idx if layer_idx is None else _validate_layer_idx(layer_idx)
        eff_codec = resolve_resting_gdn_codec(
            self.resting_snapshot_codec if compress_gdn_state is None else compress_gdn_state
        )
        eff_min_snr = _validate_min_snr_db(min_snr_db)
        self.flush_replay_ring()
        conv = _detach_copy(self.conv_state[s : s + 1])
        if self.state_mode in GDN_BLK32_STATE_MODES:
            rec: Any = tuple(
                _detach_copy(pool[s : s + 1]) for pool in self._blk32_pools()
            )
            snap = DeltaSlotSnapshot(self.snapshot_kind, conv, rec)
        else:
            assert self.rec_state is not None
            encoded = (
                _encode_resting_gdn_slot_fp32(
                    self.rec_state,
                    slot_id=s,
                    layer_idx=eff_layer_idx,
                    min_snr_db=eff_min_snr,
                )
                if (
                    eff_codec == RESTING_GDN_CODEC_RHT128
                    and self.state_mode == "fp32"
                    and self.rec_state.dtype == mx.float32
                )
                else None
            )
            if encoded is not None:
                snap_kind, snap_rec, codec_meta = encoded
                snap = DeltaSlotSnapshot(snap_kind, conv, snap_rec, codec_meta=codec_meta)
            else:
                rec = _detach_copy(self.rec_state[s : s + 1])
                snap = DeltaSlotSnapshot(self.snapshot_kind, conv, rec)
        if materialize:
            arrs = snap.arrays()
            if arrs:
                mx.eval(*arrs)  # guard: allow-eval
        return snap

    def _prepare_restore(
        self, snapshot: DeltaSlotSnapshot
    ) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
        """Validate and decode `snapshot` without mutating this cache's banks or replay ring."""
        if not isinstance(snapshot, DeltaSlotSnapshot):
            raise TypeError("snapshot must be a DeltaSlotSnapshot")
        if (
            not isinstance(snapshot.conv, mx.array)
            or snapshot.conv.shape != (1, self.conv_depth, self.channels)
            or snapshot.conv.dtype != self.conv_dtype
        ):
            raise ValueError("GDN snapshot conv shape/dtype mismatch")
        if snapshot.kind in _COMPRESSED_GDN_SNAPSHOT_KINDS:
            if self.state_mode != "fp32" or self.rec_state is None or self.rec_state.dtype != mx.float32:
                raise ValueError(
                    f"Compressed GDN snapshot kind {snapshot.kind!r} requires live fp32 state, "
                    f"got mode={self.state_mode!r}"
                )
            rec_f32 = _decode_resting_gdn_snapshot_rec(
                snapshot, expected_shape=(1, self.hv, self.dv, self.dk)
            )
            return snapshot.conv, rec_f32
        if snapshot.kind != self.snapshot_kind:
            raise ValueError(
                f"GDN snapshot kind {snapshot.kind!r} does not match live mode {self.snapshot_kind!r}"
            )
        if self.state_mode in GDN_BLK32_STATE_MODES:
            pools = self._blk32_pools()
            if not isinstance(snapshot.rec, tuple) or len(snapshot.rec) != len(pools):
                raise ValueError("GDN packed snapshot tuple mismatch")
            for pool, part in zip(pools, snapshot.rec):
                if (
                    not isinstance(part, mx.array)
                    or part.shape != (1, *pool.shape[1:])
                    or part.dtype != pool.dtype
                ):
                    raise ValueError("GDN packed snapshot part shape/dtype mismatch")
            return snapshot.conv, snapshot.rec
        assert self.rec_state is not None
        if (
            not isinstance(snapshot.rec, mx.array)
            or snapshot.rec.shape != (1, self.hv, self.dv, self.dk)
            or snapshot.rec.dtype != self.rec_state.dtype
        ):
            raise ValueError("GDN dense snapshot shape/dtype mismatch")
        return snapshot.conv, snapshot.rec

    def _apply_prepared_restore(
        self,
        slots: Sequence[int],
        conv: mx.array,
        rec: mx.array | tuple[mx.array, ...],
    ) -> None:
        if not slots:
            return
        if self.replay_ring is not None and self.replay_ring.has_pending:
            self.replay_ring.reset_slots(tuple(slots))
        if self.state_mode in GDN_BLK32_STATE_MODES:
            pools = self._blk32_pools()
            assert isinstance(rec, tuple)
            for s in slots:
                self.conv_state[s] = conv[0]
                for pool, part in zip(pools, rec):
                    pool[s] = part[0]
        else:
            assert self.rec_state is not None and isinstance(rec, mx.array)
            for s in slots:
                self.conv_state[s] = conv[0]
                self.rec_state[s] = rec[0]

    def restore_slot(self, slot_id: int, snapshot: DeltaSlotSnapshot) -> None:
        """Restore raw or RHT-128/FP16 resting snapshot into `slot_id` (active state stays exact FP32)."""
        s = _validate_slot_id(slot_id, self.b_slots)
        conv, rec = self._prepare_restore(snapshot)
        self._apply_prepared_restore((s,), conv, rec)

    def extract_b1_cache(
        self,
        slot_id: int,
        *,
        cache_cls: type | None = None,
        **cache_kwargs: Any,
    ) -> Any:
        """Copy one slot's active uncompressed GDN state (`0.0 ULP`) into a `B=1` cache (`DeltaSlotCache` or `cache_cls`)."""
        snap = self.snapshot_slot(slot_id, materialize=False, compress_gdn_state=False)
        return self._build_subcache(
            snap.conv,
            snap.rec,
            cache_cls=cache_cls,
            **cache_kwargs,
        )


__all__ = [
    "DeltaSlotCache",
    "DeltaSlotSnapshot",
    "RESTING_GDN_CODEC_RHT128",
    "RollingDeltaSlotCache",
    "_decode_resting_gdn_snapshot_rec",
    "_encode_resting_gdn_slot_fp32",
    "_prepare_delta_b1_restore",
    "resolve_resting_gdn_codec",
    "snapshot_nbytes",
]
