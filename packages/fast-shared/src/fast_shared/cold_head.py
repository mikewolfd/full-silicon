"""Shared zero-VRAM mmap safetensors reader, aligned `HeadRows`, and disk-backed `ColdLMHead` (`fs-ag7o`)."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .exact_linear_kernels import (
    multi_row_gemv_exact_bf16,
    multi_row_qmv_exact_bf16,
)

SAFETENSORS_DTYPES: dict[str, str] = {
    "U32": "<u4",
    "BF16": "<u2",
    "F16": "<f2",
    "F32": "<f4",
    "I8": "i1",
    "U8": "u1",
    "F8_E4M3": "u1",
}
_TILE_ROWS = 4096
UMA_CANDIDATE_MAX_K = 64

_U8_F32 = np.arange(256, dtype=np.float32)
_U8_LO_F32 = (np.arange(256, dtype=np.uint8) & np.uint8(0x0F)).astype(np.float32)
_U8_HI_F32 = (np.arange(256, dtype=np.uint8) >> np.uint8(4)).astype(np.float32)
_U8_LOW6_F32 = (np.arange(256, dtype=np.uint8) & np.uint8(0x3F)).astype(np.float32)
_U8_HI6_F32 = (np.arange(256, dtype=np.uint8) >> np.uint8(2)).astype(np.float32)


def _decode_mx_to_f32(arr_mx: object) -> np.ndarray:
    """Zero-copy read of an MLX tensor (`bf16`/`fp16`/`fp32`) or NumPy array into `float32`."""
    if isinstance(arr_mx, np.ndarray):
        return np.asarray(arr_mx, dtype=np.float32)
    x_c = mx.contiguous(arr_mx)
    mx.eval(x_c)  # guard: allow-eval (rare cold-vocab candidate fallback)
    dt = x_c.dtype
    mv = memoryview(x_c)
    if dt == mx.bfloat16:
        view = np.frombuffer(mv, dtype=np.uint16).reshape(x_c.shape)
        return (view.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if dt == mx.float16:
        view = np.frombuffer(mv, dtype=np.float16).reshape(x_c.shape)
        return view.astype(np.float32)
    if dt == mx.float32:
        return np.frombuffer(mv, dtype=np.float32).reshape(x_c.shape).copy()
    raise TypeError(f"Unsupported UMA candidate dtype: {dt}")


def _round_f32_to_bf16_f32(a: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u | np.uint32(0x00400000), u + rounding)
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def _effective_softcap(softcap: float | None) -> float | None:
    """Return positive finite softcap value, or `None` when disabled / non-finite / bool."""
    if softcap is None or isinstance(softcap, bool):
        return None
    sc = float(softcap)
    if not math.isfinite(sc) or sc <= 0.0:
        return None
    return sc


def _zero_copy_np_view(arr: object, np_dt: object, shape: tuple[int, ...]) -> np.ndarray | None:
    """Return a zero-copy C-contiguous NumPy view over an MLX array, or `None` if strided/incompatible."""
    mv = memoryview(arr)  # type: ignore[arg-type]
    if not mv.c_contiguous:
        return None
    view = np.frombuffer(mv, dtype=np_dt)
    if view.size != math.prod(shape):
        return None
    return view.reshape(shape)


def _is_exact_mpp_linear(obj: object) -> bool:
    t = type(obj)
    return t.__name__ == "MppQuantizedLinear" and t.__module__ in (
        "fast_shared.mpp_linear",
        "fast_qwen3._mpp_linear",
    )


def _is_permuted_tied_embedding(obj: object) -> bool:
    return (
        type(obj).__name__ == "PermutedTiedEmbedding"
        and hasattr(obj, "old_to_perm")
        and hasattr(obj, "full_vocab")
        and hasattr(obj, "is_quantized")
    )


def _resolve_uma_target(mod: object) -> object | None:
    """Return the exact-type head target safe for direct UMA weight reading, else `None`."""
    if isinstance(mod, ColdLMHead):
        return None
    if isinstance(mod, HeadRows):
        return mod if type(mod) is HeadRows else None
    if _is_exact_mpp_linear(mod):
        inner = getattr(mod, "linear", None)
        return inner if type(inner) is nn.QuantizedLinear else None
    if isinstance(mod, nn.Module):
        if type(mod) in (nn.Embedding, nn.Linear, nn.QuantizedEmbedding, nn.QuantizedLinear):
            return mod
        if _is_permuted_tied_embedding(mod):
            return mod
        return None
    # Allow plain non-callable attribute structs (e.g. SimpleNamespace in unit tests)
    return None if callable(mod) else mod


class UmaCandidateHeadView:
    """Zero-byte-copy UMA pointer view for `O(K)` small-`K` (`<= 64`) candidate logit scoring (`fs-9pxn`, `fs-6n66`).

    Eliminates Metal command-buffer round-trip overhead (`~0.20–0.35 ms`) on active-vocab and
    pruned-vocab grammar fallbacks over contiguous unified-memory affine (`4`/`6`/`8`-bit) or
    dense (`bf16`/`fp16`/`fp32`) unbiased heads (`HeadRows`, `nn.Embedding`, `nn.Linear`,
    `nn.QuantizedEmbedding`, `nn.QuantizedLinear`, `PermutedTiedEmbedding`, `MppQuantizedLinear`).
    Honors `HeadRows.size` (ignoring `pad_for_qmv(8)` padding rows) and rejects custom `nn.Module`
    subclasses cleanly so callers fall back to exact GPU MLX.
    """

    def __init__(self, mod: object) -> None:
        self.mod = mod
        self.supported = False
        self.is_quant = False
        self.bits = 0
        self.group_size = 0
        self.vocab_size = 0
        self.in_dim = 0
        self.w_view: np.ndarray | None = None
        self.w_dtype: object | None = None
        self.s_view: np.ndarray | None = None
        self.b_view: np.ndarray | None = None
        self.s_is_bf16 = False
        self.s_is_f16 = False
        self.b_is_bf16 = False
        self.b_is_f16 = False
        self.old_to_perm: np.ndarray | None = None

        target = _resolve_uma_target(mod)
        if target is None or getattr(target, "bias", None) is not None:
            return
        try:
            is_head_rows = type(target) is HeadRows
            if is_head_rows:
                spec = target.spec
                if spec is not None:
                    if not isinstance(spec, Mapping):
                        return
                    is_q = True
                    bits = int(spec.get("bits", 0))
                    gs = int(spec.get("group_size", 0))
                    mode = str(spec.get("mode", ""))
                else:
                    is_q = False
                    bits = 0
                    gs = 0
                    mode = ""
                active_vocab = int(target.size)
            else:
                is_q = type(target) in (nn.QuantizedEmbedding, nn.QuantizedLinear) or bool(
                    getattr(target, "is_quantized", False)
                )
                bits = int(getattr(target, "bits", 0)) if is_q else 0
                gs = int(getattr(target, "group_size", 0)) if is_q else 0
                mode = str(getattr(target, "mode", "")) if is_q else ""
                w_probe = getattr(target, "weight")
                if getattr(w_probe, "ndim", 0) != 2:
                    return
                active_vocab = int(getattr(target, "full_vocab", w_probe.shape[0]))

            if active_vocab < 0:
                return

            raw_perm = getattr(target, "old_to_perm", None)
            perm_np: np.ndarray | None = None
            if raw_perm is not None:
                perm_np = np.asarray(raw_perm, dtype=np.int64)
                if perm_np.ndim != 1 or perm_np.size < active_vocab:
                    return

            if is_q:
                if bits not in (4, 6, 8) or mode != "affine" or gs <= 0:
                    return
                if (bits == 4 and gs % 2 != 0) or (bits == 6 and gs % 4 != 0):
                    return
                w_arr = getattr(target, "weight")
                s_arr = getattr(target, "scales")
                b_raw = getattr(target, "biases", None)
                if w_arr is None or s_arr is None:
                    return
                if w_arr.dtype != mx.uint32 or w_arr.ndim != 2 or s_arr.ndim != 2:
                    return
                if s_arr.dtype not in (mx.bfloat16, mx.float16, mx.float32):
                    return
                if b_raw is not None and (
                    b_raw.ndim != 2
                    or b_raw.shape != s_arr.shape
                    or b_raw.dtype not in (mx.bfloat16, mx.float16, mx.float32)
                ):
                    return
                phys_rows = int(w_arr.shape[0])
                if active_vocab > phys_rows or int(s_arr.shape[0]) < active_vocab:
                    return
                if perm_np is not None and active_vocab > 0:
                    p_slice = perm_np[:active_vocab]
                    if int(p_slice.min()) < 0 or int(p_slice.max()) >= phys_rows:
                        return
                    if int(p_slice.max()) >= int(s_arr.shape[0]):
                        return
                in_dim = int(s_arr.shape[1]) * gs
                if in_dim <= 0 or (in_dim * bits) % 32 != 0 or int(w_arr.shape[1]) != (in_dim * bits) // 32:
                    return

                w_view = _zero_copy_np_view(w_arr, np.uint32, tuple(int(d) for d in w_arr.shape))
                self.s_is_bf16 = s_arr.dtype == mx.bfloat16
                self.s_is_f16 = s_arr.dtype == mx.float16
                s_np_dt = np.uint16 if self.s_is_bf16 else (np.float16 if self.s_is_f16 else np.float32)
                s_view = _zero_copy_np_view(s_arr, s_np_dt, tuple(int(d) for d in s_arr.shape))
                b_view: np.ndarray | None = None
                if b_raw is not None:
                    self.b_is_bf16 = b_raw.dtype == mx.bfloat16
                    self.b_is_f16 = b_raw.dtype == mx.float16
                    b_np_dt = np.uint16 if self.b_is_bf16 else (np.float16 if self.b_is_f16 else np.float32)
                    b_view = _zero_copy_np_view(b_raw, b_np_dt, tuple(int(d) for d in b_raw.shape))
                    if b_view is None:
                        return
                if w_view is None or s_view is None:
                    return
                self.w_view = w_view
                self.s_view = s_view
                self.b_view = b_view
                self.old_to_perm = perm_np
                self.is_quant = True
                self.bits = bits
                self.group_size = gs
                self.vocab_size = active_vocab
                self.in_dim = in_dim
                self.supported = True
            elif hasattr(target, "weight") and getattr(target, "weight").dtype in (
                mx.bfloat16,
                mx.float16,
                mx.float32,
            ):
                w_arr = getattr(target, "weight")
                if w_arr.ndim != 2:
                    return
                phys_rows = int(w_arr.shape[0])
                if active_vocab > phys_rows:
                    return
                if perm_np is not None and active_vocab > 0:
                    p_slice = perm_np[:active_vocab]
                    if int(p_slice.min()) < 0 or int(p_slice.max()) >= phys_rows:
                        return
                self.w_dtype = w_arr.dtype
                w_np_dt = (
                    np.uint16
                    if self.w_dtype == mx.bfloat16
                    else (np.float16 if self.w_dtype == mx.float16 else np.float32)
                )
                w_view = _zero_copy_np_view(w_arr, w_np_dt, tuple(int(d) for d in w_arr.shape))
                if w_view is None:
                    return
                self.w_view = w_view
                self.old_to_perm = perm_np
                self.vocab_size = active_vocab
                self.in_dim = int(w_arr.shape[1])
                self.supported = True
        except (AttributeError, BufferError, IndexError, ValueError, TypeError):
            self.supported = False

    def score_1d(
        self,
        x_row: object,
        valid_ids: np.ndarray,
        *,
        softcap: float | None = None,
        round_to_bf16: bool = False,
        max_k: int = UMA_CANDIDATE_MAX_K,
    ) -> np.ndarray | None:
        """Score `valid_ids` rows directly in UMA CPU memory; return `None` to defer to GPU MLX."""
        if not self.supported or self.w_view is None:
            return None
        cids = np.asarray(valid_ids, dtype=np.int64).reshape(-1)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)
        in_bounds = (cids >= 0) & (cids < self.vocab_size)
        if not bool(np.any(in_bounds)):
            return np.full(cids.size, -np.inf, dtype=np.float32)

        ids_in = cids if bool(np.all(in_bounds)) else cids[in_bounds]
        uniq_ids, inv = np.unique(ids_in, return_inverse=True)
        if uniq_ids.size > int(max_k):
            return None
        has_dups = uniq_ids.size != ids_in.size
        score_ids = uniq_ids if has_dups else ids_in
        row_idx = self.old_to_perm[score_ids] if self.old_to_perm is not None else score_ids

        try:
            x_f32 = _decode_mx_to_f32(x_row).reshape(-1)
        except (BufferError, ValueError, TypeError):
            return None
        if x_f32.size != self.in_dim:
            return None

        if self.is_quant:
            assert self.s_view is not None
            w_sub = self.w_view[row_idx]
            s_raw = self.s_view[row_idx]
            s_sub = (
                (s_raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
                if self.s_is_bf16
                else s_raw.astype(np.float32)
            )
            b_sub: np.ndarray | None = None
            if self.b_view is not None:
                b_raw = self.b_view[row_idx]
                b_sub = (
                    (b_raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    if self.b_is_bf16
                    else b_raw.astype(np.float32)
                )

            k_rows, n_groups = s_sub.shape
            gs = self.group_size
            xg = x_f32.reshape(n_groups, gs)
            if self.bits == 4:
                bu = w_sub.view(np.uint8).reshape(k_rows, n_groups, gs // 2)
                bu_t = bu.transpose(1, 0, 2)
                xe = xg[:, 0::2, None]
                xo = xg[:, 1::2, None]
                qx = (_U8_LO_F32[bu_t] @ xe + _U8_HI_F32[bu_t] @ xo)[..., 0].T
            elif self.bits == 6:
                # MLX 6-bit affine packs 4 six-bit codes per 3 little-endian bytes (16 codes / 3 uint32).
                bu = w_sub.view(np.uint8).reshape(k_rows, n_groups, gs // 4, 3)
                bt = bu.transpose(1, 0, 2, 3)
                b0 = bt[..., 0]
                b1 = bt[..., 1]
                b2 = bt[..., 2]
                c0 = _U8_LOW6_F32[b0]
                c1 = _U8_F32[(b0 >> np.uint8(6)) | ((b1 & np.uint8(0x0F)) << np.uint8(2))]
                c2 = _U8_F32[(b1 >> np.uint8(4)) | ((b2 & np.uint8(0x03)) << np.uint8(4))]
                c3 = _U8_HI6_F32[b2]
                qx = (
                    c0 @ xg[:, 0::4, None]
                    + c1 @ xg[:, 1::4, None]
                    + c2 @ xg[:, 2::4, None]
                    + c3 @ xg[:, 3::4, None]
                )[..., 0].T
            else:
                bu = w_sub.view(np.uint8).reshape(k_rows, n_groups, gs)
                qx = (_U8_F32[bu.transpose(1, 0, 2)] @ xg[:, :, None])[..., 0].T
            group_term = qx * s_sub
            if b_sub is not None:
                group_term = group_term + b_sub * xg.sum(axis=1)[None, :]
            lg = np.sum(group_term, axis=1, dtype=np.float32)
        else:
            w_raw = self.w_view[row_idx]
            w_f32 = (
                (w_raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
                if self.w_dtype == mx.bfloat16
                else w_raw.astype(np.float32)
            )
            lg = w_f32 @ x_f32

        if round_to_bf16:
            lg = _round_f32_to_bf16_f32(lg)
        eff_sc = _effective_softcap(softcap)
        if eff_sc is not None:
            lg = (np.tanh(lg.astype(np.float32) * (1.0 / eff_sc)) * eff_sc).astype(np.float32)
        else:
            lg = lg.astype(np.float32, copy=False)

        if has_dups:
            lg = lg[inv]
        if bool(np.all(in_bounds)):
            return lg
        out = np.full(cids.size, -np.inf, dtype=np.float32)
        out[in_bounds] = lg
        return out


def _score_sliced_head_rows_1d(
    sub: "HeadRows",
    x_1d: mx.array,
    *,
    round_to_bf16: bool,
    eff_sc: float | None,
) -> np.ndarray:
    """Score a pre-sliced `HeadRows` subset in BF16 or FP32 with zero-bias synthesis for unbiased affine."""
    is_affine = sub.spec is not None and str(sub.spec.get("mode", "")) == "affine"
    if round_to_bf16:
        eval_sub = (
            HeadRows(
                sub.weight,
                sub.scales,
                mx.zeros_like(sub.scales),
                spec=sub.spec,
                bias=sub.bias,
            )
            if (is_affine and sub.biases is None and sub.scales is not None)
            else sub
        )
        y_mx = eval_sub.exact_row(x_1d)
        if y_mx.dtype != mx.bfloat16:
            y_mx = y_mx.astype(mx.bfloat16)
    else:
        x_f32_mx = x_1d.astype(mx.float32)  # guard: allow-fp32
        if sub.spec is not None:
            s_arg = (
                sub.scales.astype(mx.float32)  # guard: allow-fp32
                if (is_affine and sub.scales is not None)
                else sub.scales
            )
            if is_affine and sub.biases is None and s_arg is not None:
                b_arg = mx.zeros_like(s_arg)
            elif is_affine and sub.biases is not None:
                b_arg = sub.biases.astype(mx.float32)  # guard: allow-fp32
            else:
                b_arg = sub.biases
            w_f32 = mx.dequantize(
                sub.weight,
                s_arg,
                b_arg,
                **sub.spec,
                dtype=mx.float32,  # guard: allow-fp32
            )
        else:
            w_f32 = sub.weight.astype(mx.float32)  # guard: allow-fp32
        y_mx = w_f32 @ x_f32_mx
        if sub.bias is not None:
            y_mx = y_mx + sub.bias.astype(mx.float32)  # guard: allow-fp32
    lg = _decode_mx_to_f32(y_mx).reshape(-1)
    if eff_sc is not None:
        lg = (np.tanh(lg * (1.0 / eff_sc)) * eff_sc).astype(np.float32)
    return lg


def score_candidate_rows_1d(
    head: object,
    x_row: object,
    valid_ids: object,
    *,
    uma_view: UmaCandidateHeadView | None = None,
    softcap: float | None = None,
    round_to_bf16: bool = False,
    max_uma_k: int = UMA_CANDIDATE_MAX_K,
) -> np.ndarray | None:
    """Score `O(K)` candidate logits using zero-copy UMA (`K <= max_uma_k`) with exact MLX row-slice fallback (`fs-6n66`).

    Returns `float32 [K]` (with `-inf` for out-of-bounds token IDs), or `None` when `head` is a
    custom/unrecognized subclass or `x_row` is dimension-incompatible so callers fall back to full `head(x)`.
    """
    cids = np.asarray(valid_ids, dtype=np.int64).reshape(-1)
    if cids.size == 0:
        return np.empty(0, dtype=np.float32)

    eff_sc = _effective_softcap(softcap)
    view = uma_view if uma_view is not None else UmaCandidateHeadView(head)
    if view.supported:
        uma_out = view.score_1d(
            x_row,
            cids,
            softcap=eff_sc,
            round_to_bf16=round_to_bf16,
            max_k=max_uma_k,
        )
        if uma_out is not None:
            return uma_out

    if type(head) is HeadRows:
        v_size = int(head.size)
        in_bounds = (cids >= 0) & (cids < v_size)
        if not bool(np.any(in_bounds)):
            return np.full(cids.size, -np.inf, dtype=np.float32)
        ids_in = cids if bool(np.all(in_bounds)) else cids[in_bounds]
        uniq_ids, inv = np.unique(ids_in, return_inverse=True)
        has_dups = uniq_ids.size != ids_in.size
        score_ids = uniq_ids if has_dups else ids_in
        x_mx = (
            x_row
            if isinstance(x_row, mx.array)
            else mx.array(np.asarray(x_row, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
        )
        x_1d = x_mx.reshape(-1)
        expected_in = (
            int(head.scales.shape[1]) * int(head.spec["group_size"])
            if head.spec is not None and head.scales is not None
            else int(head.weight.shape[1])
        )
        if int(x_1d.size) != expected_in:
            return None
        sub = head.select(score_ids.astype(np.int32))
        lg = _score_sliced_head_rows_1d(
            sub, x_1d, round_to_bf16=round_to_bf16, eff_sc=eff_sc
        )
        if has_dups:
            lg = lg[inv]
        if bool(np.all(in_bounds)):
            return lg
        out = np.full(cids.size, -np.inf, dtype=np.float32)
        out[in_bounds] = lg
        return out

    # Fallback to exact O(K) MLX slicing for standard sliceable heads (nn.Linear/Embedding/Quantized/Permuted/Cold/MPP)
    from .chunked_head import _resolve_head, project_candidate_head_rows

    spec_h = _resolve_head(head, allow_callable=False)
    if spec_h is None:
        return None
    vocab_size: int | None = (
        int(view.vocab_size)
        if view.supported
        else (int(spec_h.vocab_size) if spec_h.vocab_size is not None else None)
    )

    x_mx = (
        x_row
        if isinstance(x_row, mx.array)
        else mx.array(np.asarray(x_row, dtype=np.float32), dtype=mx.float32)  # guard: allow-fp32
    )
    x_1d = x_mx.reshape(-1)

    # Handle unbiased affine (`biases=None`) non-HeadRows quantized heads cleanly at K > max_uma_k
    if (
        spec_h.kind == "quantized"
        and spec_h.mode == "affine"
        and spec_h.biases is None
        and spec_h.weight is not None
        and spec_h.scales is not None
    ):
        v_sz = int(vocab_size) if vocab_size is not None else int(spec_h.weight.shape[0])
        in_bounds = (cids >= 0) & (cids < v_sz)
        if not bool(np.any(in_bounds)):
            return np.full(cids.size, -np.inf, dtype=np.float32)
        expected_in = int(spec_h.scales.shape[1]) * int(spec_h.group_size)
        if int(x_1d.size) != expected_in:
            return None
        ids_in = cids if bool(np.all(in_bounds)) else cids[in_bounds]
        uniq_ids, inv = np.unique(ids_in, return_inverse=True)
        has_dups = uniq_ids.size != ids_in.size
        score_ids = uniq_ids if has_dups else ids_in
        score_ids_mx = mx.array(score_ids.astype(np.int32), dtype=mx.int32)
        row_ids_mx = (
            mx.take(spec_h.old_to_perm_mx, score_ids_mx, axis=0)
            if spec_h.old_to_perm_mx is not None
            else score_ids_mx
        )
        sub_bias = mx.take(spec_h.bias, score_ids_mx, axis=0) if spec_h.bias is not None else None
        sub = HeadRows(
            mx.take(spec_h.weight, row_ids_mx, axis=0),
            mx.take(spec_h.scales, row_ids_mx, axis=0),
            None,
            spec={"group_size": int(spec_h.group_size), "bits": int(spec_h.bits), "mode": "affine"},
            bias=sub_bias,
        )
        lg = _score_sliced_head_rows_1d(
            sub, x_1d, round_to_bf16=round_to_bf16, eff_sc=eff_sc
        )
        if has_dups:
            lg = lg[inv]
        if bool(np.all(in_bounds)):
            return lg
        out = np.full(cids.size, -np.inf, dtype=np.float32)
        out[in_bounds] = lg
        return out

    try:
        sliced = project_candidate_head_rows(
            head,
            x_1d.reshape(1, -1),
            cids,
            precision=("native" if round_to_bf16 else "fp32"),
            softcap=(None if (round_to_bf16 and eff_sc is not None) else eff_sc),
        )
    except ValueError:
        return None
    if sliced is None:
        return None
    if round_to_bf16 and eff_sc is not None:
        lg = _decode_mx_to_f32(sliced).reshape(-1)
        lg = _round_f32_to_bf16_f32(lg)
        lg = (np.tanh(lg * (1.0 / eff_sc)) * eff_sc).astype(np.float32)
        if vocab_size is not None:
            oob_mask = (cids < 0) | (cids >= vocab_size)
            if bool(np.any(oob_mask)):
                lg = np.where(oob_mask, np.float32(-np.inf), lg)
        return lg
    if round_to_bf16 and sliced.dtype != mx.bfloat16:
        sliced = sliced.astype(mx.bfloat16)
    return _decode_mx_to_f32(sliced).reshape(-1)


@dataclass(frozen=True)
class SafeTensorRange:
    """Typed row-addressable slice view into a `SafeTensorMMap` file."""

    file: "SafeTensorMMap"
    offset: int
    shape: tuple[int, ...]
    kind: str

    @property
    def row_bytes(self) -> int:
        return math.prod(self.shape[1:]) * np.dtype(SAFETENSORS_DTYPES[self.kind]).itemsize

    def read(self, row: int = 0, count: int = 1) -> bytes:
        if row < 0 or count < 0 or row + count > (self.shape[0] if self.shape else 1):
            raise ValueError("row range outside safetensors tensor")
        return self.file.read(self.offset + row * self.row_bytes, count * self.row_bytes)

    def read_row_into(self, row: int, dst: np.ndarray) -> None:
        if row < 0 or row >= (self.shape[0] if self.shape else 1):
            raise ValueError("row index outside safetensors tensor")
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        row_shape = self.shape[1:]
        if dst.dtype != dt or dst.shape != row_shape:
            raise ValueError(
                f"destination shape/dtype {dst.shape}/{dst.dtype} != {row_shape}/{dt}"
            )
        byte_off = self.offset + row * self.row_bytes
        mm = self.file._map
        if mm is not None:
            view = np.frombuffer(
                mm, dtype=dt, count=math.prod(row_shape), offset=byte_off
            ).reshape(row_shape)
            np.copyto(dst, view)
            del view
            return
        raw = self.file.read(byte_off, self.row_bytes)
        np.copyto(dst, np.frombuffer(raw, dtype=dt).reshape(row_shape))

    def read_all_into(self, dst: np.ndarray) -> None:
        dt = np.dtype(SAFETENSORS_DTYPES[self.kind])
        if dst.dtype != dt or dst.shape != self.shape:
            raise ValueError(
                f"destination shape/dtype {dst.shape}/{dst.dtype} != {self.shape}/{dt}"
            )
        n_elem = math.prod(self.shape)
        mm = self.file._map
        if mm is not None:
            view = np.frombuffer(
                mm, dtype=dt, count=n_elem, offset=self.offset
            ).reshape(self.shape)
            np.copyto(dst, view)
            del view
            return
        raw = self.file.read(self.offset, n_elem * dt.itemsize)
        np.copyto(dst, np.frombuffer(raw, dtype=dt).reshape(self.shape))


class SafeTensorMMap:
    """Read only the safetensors header and requested byte ranges. Positional reads share no cursor."""

    def __init__(
        self,
        path: str | Path,
        *,
        use_mmap: bool = True,
        nocache: bool = False,
    ) -> None:
        self.path = Path(path)
        self._fd: int | None = os.open(self.path, os.O_RDONLY)
        self.rdahead_disabled: bool = False
        self.nocache: bool = False
        if sys.platform == "darwin":
            try:
                fcntl.fcntl(self._fd, 45, 0)  # F_RDAHEAD = 0 for random row reads
                self.rdahead_disabled = True
            except OSError:
                pass
            if nocache:
                self.set_nocache(True)
        self._map: mmap.mmap | None = None
        try:
            st = os.fstat(self._fd)
            self.size = st.st_size
            self.identity = self._identity(st)
            (header_size,) = struct.unpack("<Q", self.read(0, 8))
            if not 0 < header_size <= min(self.size - 8, 100_000_000):
                raise ValueError("invalid safetensors header size")
            header = self.read(8, header_size)
            self.header_digest = hashlib.sha256(header).hexdigest()
            self.tensors = json.loads(header)
            if not isinstance(self.tensors, dict):
                raise ValueError("invalid safetensors header")
            self.data_offset = 8 + header_size
            if use_mmap:
                self.map()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _identity(st: os.stat_result) -> tuple[int, int, int, int, int]:
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def unchanged(self) -> bool:
        assert self._fd is not None
        return self.identity == self._identity(os.fstat(self._fd))

    def read(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > self.size:
            raise ValueError("safetensors byte range outside file")
        if self._map is not None:
            return self._map[offset : offset + size]
        assert self._fd is not None
        data = os.pread(self._fd, size, offset)
        if len(data) != size:
            raise OSError("short safetensors read")
        return data

    def set_nocache(self, enabled: bool) -> bool:
        """Toggle Darwin `F_NOCACHE` on the open descriptor to spare UBC/UMA."""
        if sys.platform != "darwin" or self._fd is None:
            self.nocache = False
            return False
        try:
            fcntl.fcntl(self._fd, 48, 1 if enabled else 0)  # F_NOCACHE
            self.nocache = bool(enabled)
            return self.nocache
        except OSError:
            return False

    def map(self) -> "SafeTensorMMap":
        """Use read-only mmap instead of pread for this file."""
        if self._map is None:
            assert self._fd is not None
            self._map = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        return self

    def tensor(self, name: str) -> SafeTensorRange:
        info = self.tensors[name]
        kind = info["dtype"]
        shape = tuple(info["shape"])
        lo, hi = info["data_offsets"]
        if (
            kind not in SAFETENSORS_DTYPES
            or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in shape)
            or lo < 0
            or hi - lo != math.prod(shape) * np.dtype(SAFETENSORS_DTYPES[kind]).itemsize
            or self.data_offset + hi > self.size
        ):
            raise ValueError(f"unsupported or invalid safetensors range for {name}")
        return SafeTensorRange(self, self.data_offset + lo, shape, kind)

    def close(self) -> None:
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "SafeTensorMMap":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class HeadRows(nn.Module):
    """Subset-selectable, QMV-8-aligned LM head supporting affine quantized & BF16 exact_row."""

    def __init__(self, weight, scales=None, biases=None, *, spec=None, bias=None):
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.spec = spec
        self.bias = bias
        self._active_size = weight.shape[0]

    @property
    def size(self) -> int:
        return self._active_size

    def pad_for_qmv(self, multiple: int = 8) -> "HeadRows":
        """Align affine weights to the fast QMV kernel without adding logical token IDs."""
        if multiple < 1:
            raise ValueError("row alignment must be positive")
        count = (-self.size) % multiple
        if self.spec is None or self.spec["mode"] != "affine" or not count:
            return self
        if self.weight.shape[0] == self.size + count:
            return self

        def pad(x):
            if x is None:
                return None
            return mx.pad(x[: self.size], [(0, count), *[(0, 0)] * (x.ndim - 1)])

        head = HeadRows(
            pad(self.weight),
            pad(self.scales),
            pad(self.biases),
            spec=self.spec,
            bias=pad(self.bias),
        )
        head._active_size = self.size
        return head

    def select(self, indices) -> "HeadRows":
        if not isinstance(indices, (slice, mx.array)):
            indices = mx.array(np.asarray(indices, dtype=np.int32))

        def rows(x):
            return None if x is None else x[: self.size][indices]

        return HeadRows(
            rows(self.weight),
            rows(self.scales),
            rows(self.biases),
            spec=self.spec,
            bias=rows(self.bias),
        )

    def __call__(self, x):
        if self.spec is not None:
            y = mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                **self.spec,
            )
        else:
            y = x @ self.weight.T
        y = y if self.bias is None else y + self.bias
        return y[..., : self.size]

    def exact_row(self, x):
        """Use shared decode kernels on the native formats they support."""
        row = x.reshape(1, 1, -1)
        result = None
        if self.spec is None:
            result = multi_row_gemv_exact_bf16(row, self.weight)
        elif self.spec["mode"] == "affine" and self.biases is not None:
            result = multi_row_qmv_exact_bf16(
                row,
                self.weight,
                self.scales,
                self.biases,
                group_size=self.spec["group_size"],
                bits=self.spec["bits"],
            )
        if result is None:
            return self(x)
        result = result.reshape(-1)
        if self.bias is not None:
            result = result + self.bias
        return result[: self.size]


def _mlx_tensor(payload: bytes, kind: str, shape: tuple[int, ...]) -> mx.array:
    values = mx.array(np.frombuffer(payload, dtype=SAFETENSORS_DTYPES[kind]).reshape(shape))
    return values.view(mx.bfloat16) if kind == "BF16" else values


def restore_fp8(weight, scale, block_size, row_ids=None):
    br, bc = block_size
    r = (
        mx.arange(weight.shape[-2])
        if row_ids is None
        else mx.array(np.asarray(row_ids, dtype=np.int32))
    )
    c = mx.arange(weight.shape[-1])
    return (
        mx.from_fp8(weight, dtype=mx.bfloat16)
        * scale[..., (r // br)[:, None], (c // bc)[None, :]]
    ).astype(mx.bfloat16)


class ColdLMHead:
    """Zero-wired-RAM mmap LM head holding only file mappings until fallback needs output rows."""

    wired_bytes = 0

    def __init__(
        self,
        sources,
        active_vocab_size: int,
        *,
        spec=None,
        fp8_block_size=None,
        nocache: bool = False,
    ):
        self.size = active_vocab_size
        self.spec = spec
        self.fp8_block_size = fp8_block_size
        self.nocache = bool(nocache)
        self._files = ExitStack()
        files: dict[Path, SafeTensorMMap] = {}
        self._tensors: dict[str, SafeTensorRange] = {}
        try:
            for field, (path, key) in sources.items():
                p = Path(path)
                if p not in files:
                    files[p] = self._files.enter_context(SafeTensorMMap(p, nocache=self.nocache))
                self._tensors[field] = files[p].tensor(key)
        except BaseException:
            self.close()
            raise

    def _read_fields(self, runs):
        fields = {}
        count = sum(len(run) for run in runs)
        for name, t in self._tensors.items():
            if name != "weight_scale_inv":
                data = b"".join(
                    t.read(int(run[0]), len(run)) for run in runs if len(run)
                )
                fields[name] = _mlx_tensor(data, t.kind, (count, *t.shape[1:]))
        return fields

    def _restore(self, fields, ordered):
        if self.fp8_block_size is not None:
            scale = self._tensors["weight_scale_inv"]
            values = _mlx_tensor(
                scale.read(count=scale.shape[0]), scale.kind, scale.shape
            )
            fields["weight"] = restore_fp8(
                fields["weight"], values, self.fp8_block_size, ordered
            )
        return HeadRows(**fields, spec=self.spec)

    def rows(self, indices) -> HeadRows:
        if isinstance(indices, slice):
            start, stop, step = indices.indices(self.size)
            if step == 1:
                run = range(start, stop)
                return self._restore(self._read_fields([run]), run)
            indices = range(start, stop, step)
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or np.any((idx < 0) | (idx >= self.size)):
            raise IndexError("LM head row outside the active vocabulary")
        if idx.size == 0:
            return self.rows(slice(0, 0))
        ordered, inverse = np.unique(idx, return_inverse=True)
        runs = np.split(ordered, np.flatnonzero(np.diff(ordered) != 1) + 1)
        head = self._restore(self._read_fields(runs), ordered)
        return head if np.array_equal(ordered, idx) else head.select(inverse)

    def compute_full_logits_1d(self, hidden) -> mx.array:
        x = hidden.reshape(-1)
        tiles = []
        for start in range(0, self.size, _TILE_ROWS):
            y = self.rows(slice(start, start + _TILE_ROWS)).exact_row(x)
            mx.eval(y)  # guard: allow-eval
            tiles.append(y)
        return mx.concatenate(tiles)

    def close(self) -> None:
        self._files.close()

    def __enter__(self) -> "ColdLMHead":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _read_runs_into_np(t: SafeTensorRange, runs: Sequence[np.ndarray]) -> np.ndarray:
    """Gather sorted contiguous row runs from a `SafeTensorRange` without holding persistent mmap views."""
    dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
    total = sum(int(len(r)) for r in runs)
    out = np.empty((total, *t.shape[1:]), dtype=dt)
    if total == 0:
        return out
    mm = t.file._map
    row_elems = int(math.prod(t.shape[1:]))
    row_bytes = t.row_bytes
    cursor = 0
    if mm is not None:
        for run in runs:
            cnt = int(len(run))
            if cnt == 0:
                continue
            r0 = int(run[0])
            view = np.frombuffer(
                mm,
                dtype=dt,
                count=cnt * row_elems,
                offset=t.offset + r0 * row_bytes,
            ).reshape((cnt, *t.shape[1:]))
            out[cursor : cursor + cnt] = view
            del view
            cursor += cnt
        return out
    for run in runs:
        cnt = int(len(run))
        if cnt == 0:
            continue
        raw = t.read(int(run[0]), cnt)
        out[cursor : cursor + cnt] = np.frombuffer(raw, dtype=dt).reshape((cnt, *t.shape[1:]))
        cursor += cnt
    return out


class MMapEmbeddingTable:
    """Zero-wired-VRAM disk-backed embedding table with bounded decoded-row LRU and contiguous-run gather.

    Supports both dense (`BF16`/`F16`/`F32`) and MLX affine quantized (`q4`/`q8` `g64` with `scales`/`biases`)
    safetensors embedding tables, keeping `wired_bytes = 0` and Darwin `F_NOCACHE` enabled by default so
    120B-scale vocabularies (`201088 x 2880`) never inflate Metal wired memory or page-cache UMA.
    """

    wired_bytes = 0

    def __init__(
        self,
        path: str | Path,
        *,
        weight_key: str = "model.embed_tokens.weight",
        scales_key: str | None = None,
        biases_key: str | None = None,
        scales_path: str | Path | None = None,
        biases_path: str | Path | None = None,
        group_size: int | None = None,
        bits: int | None = None,
        hidden_size: int | None = None,
        nocache: bool = True,
        use_mmap: bool = True,
        cache_max_bytes: int = 8 * 1024 * 1024,
        out_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        if out_dtype not in (mx.bfloat16, mx.float16, mx.float32):
            raise ValueError(f"Unsupported MMapEmbeddingTable out_dtype={out_dtype!r}")
        if int(cache_max_bytes) < 0:
            raise ValueError(f"cache_max_bytes must be >= 0, got {cache_max_bytes!r}")

        self.path = Path(path)
        self.weight_key = str(weight_key)
        self.nocache = bool(nocache)
        self.use_mmap = bool(use_mmap)
        self.out_dtype = out_dtype
        self._out_np_dtype = (
            np.dtype("<u2")
            if out_dtype == mx.bfloat16
            else (np.dtype("<f2") if out_dtype == mx.float16 else np.dtype("<f4"))
        )
        self._files = ExitStack()
        self._closed = False
        self._lru: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

        files: dict[Path, SafeTensorMMap] = {}
        try:
            p_w = self.path.resolve()
            wf = self._files.enter_context(SafeTensorMMap(p_w, use_mmap=self.use_mmap, nocache=self.nocache))
            files[p_w] = wf
            self._weight_range = wf.tensor(self.weight_key)
            if len(self._weight_range.shape) != 2:
                raise ValueError(
                    f"Embedding weight {self.weight_key!r} must be 2D, got shape {self._weight_range.shape}"
                )

            stem = self.weight_key[:-7] if self.weight_key.endswith(".weight") else self.weight_key
            eff_s_key = scales_key if scales_key is not None else f"{stem}.scales"
            eff_b_key = biases_key if biases_key is not None else f"{stem}.biases"

            self._scales_range: SafeTensorRange | None = None
            self._biases_range: SafeTensorRange | None = None

            s_file_p = Path(scales_path).resolve() if scales_path is not None else p_w
            if s_file_p not in files:
                files[s_file_p] = self._files.enter_context(
                    SafeTensorMMap(s_file_p, use_mmap=self.use_mmap, nocache=self.nocache)
                )
            if eff_s_key in files[s_file_p].tensors:
                self._scales_range = files[s_file_p].tensor(eff_s_key)

            b_file_p = Path(biases_path).resolve() if biases_path is not None else s_file_p
            if b_file_p not in files:
                files[b_file_p] = self._files.enter_context(
                    SafeTensorMMap(b_file_p, use_mmap=self.use_mmap, nocache=self.nocache)
                )
            if eff_b_key in files[b_file_p].tensors:
                self._biases_range = files[b_file_p].tensor(eff_b_key)

            self.vocab_size = int(self._weight_range.shape[0])
            if self._scales_range is not None:
                if self._weight_range.kind != "U32":
                    raise ValueError(
                        f"Quantized embedding weight must have dtype U32, got {self._weight_range.kind}"
                    )
                if self._biases_range is None:
                    raise ValueError(
                        f"Quantized affine embedding {self.weight_key!r} is missing biases tensor {eff_b_key!r}"
                    )
                if (
                    len(self._scales_range.shape) != 2
                    or self._scales_range.shape != self._biases_range.shape
                    or int(self._scales_range.shape[0]) != self.vocab_size
                ):
                    raise ValueError(
                        f"Incompatible quantized embedding shapes: weight={self._weight_range.shape}, "
                        f"scales={self._scales_range.shape}, biases={self._biases_range.shape}"
                    )
                w_cols = int(self._weight_range.shape[1])
                s_cols = int(self._scales_range.shape[1])
                if hidden_size is not None:
                    hidden = int(hidden_size)
                    if hidden <= 0:
                        raise ValueError(f"hidden_size must be positive, got {hidden}")
                    if hidden % s_cols != 0:
                        raise ValueError(
                            f"hidden_size={hidden} not divisible by scales_cols={s_cols}"
                        )
                    if (w_cols * 32) % hidden != 0:
                        raise ValueError(
                            f"weight_cols={w_cols} incompatible with hidden_size={hidden}"
                        )
                    gs_i = hidden // s_cols
                    b_i = (w_cols * 32) // hidden
                    if b_i not in (4, 8):
                        raise ValueError(
                            f"Unsupported affine bits={b_i} for hidden_size={hidden}, weight={self._weight_range.shape}"
                        )
                    if bits is not None and int(bits) != b_i:
                        raise ValueError(
                            f"Conflicting bits={bits} vs inferred bits={b_i} for hidden_size={hidden}"
                        )
                    if group_size is not None and int(group_size) != gs_i:
                        raise ValueError(
                            f"Conflicting group_size={group_size} vs inferred group_size={gs_i} for hidden_size={hidden}"
                        )
                elif group_size is not None and bits is not None:
                    gs_i = int(group_size)
                    b_i = int(bits)
                    hidden = s_cols * gs_i
                    if b_i not in (4, 8) or gs_i <= 0 or (hidden * b_i) != (w_cols * 32):
                        raise ValueError(
                            f"Incompatible explicit bits={b_i}, group_size={gs_i} for "
                            f"weight={self._weight_range.shape}, scales={self._scales_range.shape}"
                        )
                elif bits is not None:
                    b_i = int(bits)
                    if b_i not in (4, 8) or (w_cols * 32) % b_i != 0:
                        raise ValueError(f"Unsupported quantized embedding bits={b_i}")
                    hidden = (w_cols * 32) // b_i
                    if hidden % s_cols != 0:
                        raise ValueError(f"hidden={hidden} not divisible by scales_cols={s_cols}")
                    gs_i = hidden // s_cols
                elif group_size is not None:
                    gs_i = int(group_size)
                    if gs_i <= 0:
                        raise ValueError(f"group_size must be positive, got {gs_i}")
                    hidden = s_cols * gs_i
                    if (w_cols * 32) % hidden != 0:
                        raise ValueError(f"Cannot infer bits for hidden={hidden}, weight_cols={w_cols}")
                    b_i = (w_cols * 32) // hidden
                    if b_i not in (4, 8):
                        raise ValueError(f"Unsupported inferred affine bits={b_i}; expected 4 or 8")
                else:
                    matches: list[tuple[int, int, int]] = []
                    for cand_gs in (32, 64, 128):
                        cand_h = s_cols * cand_gs
                        if (w_cols * 32) % cand_h == 0:
                            cand_b = (w_cols * 32) // cand_h
                            if cand_b in (4, 8):
                                matches.append((cand_b, cand_gs, cand_h))
                    if not matches:
                        raise ValueError(
                            f"Cannot infer affine (bits, group_size) for weight={self._weight_range.shape}, "
                            f"scales={self._scales_range.shape}"
                        )
                    if len(matches) > 1:
                        raise ValueError(
                            f"Ambiguous quantized embedding spec for weight={self._weight_range.shape}, "
                            f"scales={self._scales_range.shape}: candidates={matches}; "
                            "pass explicit bits=, group_size=, or hidden_size=."
                        )
                    b_i, gs_i, hidden = matches[0]

                self.is_quantized = True
                self.bits = b_i
                self.group_size = gs_i
                self.hidden_size = hidden
            else:
                if self._weight_range.kind not in ("BF16", "F16", "F32"):
                    raise ValueError(
                        f"Unsupported dense embedding dtype {self._weight_range.kind}; expected BF16, F16, or F32"
                    )
                self.is_quantized = False
                self.bits = 16 if self._weight_range.kind in ("BF16", "F16") else 32
                self.group_size = 0
                self.hidden_size = int(self._weight_range.shape[1])

            self.cache_max_bytes = int(cache_max_bytes)
            self._row_cache_bytes = self.hidden_size * self._out_np_dtype.itemsize
            self._max_cache_rows = (
                self.cache_max_bytes // self._row_cache_bytes
                if self._row_cache_bytes > 0 and self.cache_max_bytes > 0
                else 0
            )
            self._mx_files = files
        except BaseException:
            self.close()
            raise

    @property
    def cache_bytes(self) -> int:
        return len(self._lru) * self._row_cache_bytes

    @property
    def cache_rows(self) -> int:
        return len(self._lru)

    def _np_to_mx_out(self, arr_np: np.ndarray, shape: tuple[int, ...]) -> mx.array:
        res = mx.array(arr_np)
        if self.out_dtype == mx.bfloat16:
            res = res.view(mx.bfloat16)
        return res.reshape(shape)

    def _mx_out_to_np(self, arr_mx: mx.array) -> np.ndarray:
        xc = mx.contiguous(arr_mx if arr_mx.dtype == self.out_dtype else arr_mx.astype(self.out_dtype))
        mx.eval(xc)  # guard: allow-eval
        return np.frombuffer(memoryview(xc), dtype=self._out_np_dtype).reshape(xc.shape).copy()

    def _decode_runs_to_out_np(self, runs: Sequence[np.ndarray]) -> np.ndarray:
        w_np = _read_runs_into_np(self._weight_range, runs)
        if not self.is_quantized:
            kind = self._weight_range.kind
            if kind == "BF16" and self.out_dtype == mx.bfloat16:
                return w_np
            if kind == "F16" and self.out_dtype == mx.float16:
                return w_np
            if kind == "F32" and self.out_dtype == mx.float32:
                return w_np
            w_mx = mx.array(w_np).view(mx.bfloat16) if kind == "BF16" else mx.array(w_np)
            return self._mx_out_to_np(w_mx.astype(self.out_dtype))

        assert self._scales_range is not None and self._biases_range is not None
        s_np = _read_runs_into_np(self._scales_range, runs)
        b_np = _read_runs_into_np(self._biases_range, runs)
        w_mx = mx.array(w_np)
        s_mx = mx.array(s_np).view(mx.bfloat16) if self._scales_range.kind == "BF16" else mx.array(s_np)
        b_mx = mx.array(b_np).view(mx.bfloat16) if self._biases_range.kind == "BF16" else mx.array(b_np)
        dq = mx.dequantize(
            w_mx,
            s_mx,
            b_mx,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
            dtype=self.out_dtype,
        )
        return self._mx_out_to_np(dq)

    def _lru_put(self, tid: int, row_np: np.ndarray) -> None:
        if self._max_cache_rows <= 0:
            return
        if tid in self._lru:
            self._lru.move_to_end(tid)
            return
        if len(self._lru) >= self._max_cache_rows:
            self._lru.popitem(last=False)
        self._lru[tid] = row_np

    def lookup(self, tokens: mx.array | np.ndarray | Sequence[int] | int) -> mx.array:
        """Gather embeddings for arbitrary leading shape `(...) -> (*shape, hidden_size)`."""
        if self._closed:
            raise ValueError("MMapEmbeddingTable is closed")
        if isinstance(tokens, (int, np.integer)):
            lead_shape: tuple[int, ...] = ()
            ids_flat = np.array([int(tokens)], dtype=np.int64)
        elif isinstance(tokens, mx.array):
            lead_shape = tuple(int(d) for d in tokens.shape)
            ids_flat = np.asarray(tokens, dtype=np.int64).reshape(-1)
        else:
            arr = np.asarray(tokens, dtype=np.int64)
            lead_shape = tuple(int(d) for d in arr.shape)
            ids_flat = arr.reshape(-1)

        out_shape = (*lead_shape, self.hidden_size)
        n_tok = int(ids_flat.size)
        if n_tok == 0:
            return mx.zeros(out_shape, dtype=self.out_dtype)

        # Ultra-fast B=1 single-token decode hot path (< 0.1 ms on LRU hit)
        if n_tok == 1:
            tid = int(ids_flat[0])
            if tid < 0 or tid >= self.vocab_size:
                raise IndexError(f"Token ID {tid} outside embedding vocab [0, {self.vocab_size})")
            cached = self._lru.get(tid)
            if cached is not None:
                self._lru.move_to_end(tid)
                self.cache_hits += 1
                return self._np_to_mx_out(cached, out_shape)
            self.cache_misses += 1
            decoded = self._decode_runs_to_out_np([np.array([tid], dtype=np.int64)])[0]
            self._lru_put(tid, decoded)
            return self._np_to_mx_out(decoded, out_shape)

        uniq_ids, inverse = np.unique(ids_flat, return_inverse=True)
        if int(uniq_ids[0]) < 0 or int(uniq_ids[-1]) >= self.vocab_size:
            raise IndexError(
                f"Token ID outside embedding vocab [0, {self.vocab_size}): "
                f"min={int(uniq_ids[0])}, max={int(uniq_ids[-1])}"
            )

        n_uniq = int(uniq_ids.size)
        out_uniq = np.empty((n_uniq, self.hidden_size), dtype=self._out_np_dtype)

        if not self._lru:
            miss_pos = np.arange(n_uniq, dtype=np.int64)
            miss_ids = uniq_ids
            self.cache_misses += n_uniq
        else:
            lru = self._lru
            miss_pos_list: list[int] = []
            for idx_u, raw_tid in enumerate(uniq_ids.tolist()):
                row = lru.get(raw_tid)
                if row is not None:
                    out_uniq[idx_u] = row
                    lru.move_to_end(raw_tid)
                    self.cache_hits += 1
                else:
                    miss_pos_list.append(idx_u)
            self.cache_misses += len(miss_pos_list)
            miss_pos = np.asarray(miss_pos_list, dtype=np.int64)
            miss_ids = uniq_ids[miss_pos] if miss_pos.size > 0 else np.empty(0, dtype=np.int64)

        if miss_ids.size > 0:
            splits = np.flatnonzero(np.diff(miss_ids) != 1) + 1
            runs = np.split(miss_ids, splits)
            decoded_miss = self._decode_runs_to_out_np(runs)
            out_uniq[miss_pos] = decoded_miss
            if self._max_cache_rows > 0:
                n_miss = int(miss_ids.size)
                if n_miss >= self._max_cache_rows:
                    self._lru.clear()
                    tail_start = n_miss - self._max_cache_rows
                    for tid_i, row_v in zip(miss_ids[tail_start:].tolist(), decoded_miss[tail_start:]):
                        self._lru[int(tid_i)] = row_v.copy()
                else:
                    for tid_i, row_v in zip(miss_ids.tolist(), decoded_miss):
                        self._lru_put(int(tid_i), row_v.copy())

        gathered = out_uniq if np.array_equal(uniq_ids, ids_flat) else out_uniq[inverse]
        return self._np_to_mx_out(gathered, out_shape)

    def __call__(self, tokens: mx.array | np.ndarray | Sequence[int] | int) -> mx.array:
        return self.lookup(tokens)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._lru.clear()
            self._files.close()

    def __enter__(self) -> "MMapEmbeddingTable":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def logit_tile_stats(y: mx.array, start: int, telemetry: bool, valid_mask: mx.array | None):
    """Compute exact per-tile argmax/max and optional `(best, second, lse, entropy, valid_lse)` summary."""
    best_idx = mx.argmax(y)
    best = mx.max(y)
    win = mx.where(mx.any(mx.isnan(y)), -1, best_idx.astype(mx.int32) + start)
    if not telemetry:
        return win, best.reshape(1)
    f = y.astype(mx.float32)  # guard: allow-fp32
    second = mx.max(mx.where(mx.arange(y.size) == best_idx, -mx.inf, f))
    lse = mx.logsumexp(f)
    center = mx.where(mx.isfinite(best), best, 0)
    shift = f - center
    p = mx.exp(f - lse)
    entropy = lse - center - mx.sum(p * mx.where(mx.isfinite(shift), shift, 0))
    valid = (
        lse if valid_mask is None else mx.logsumexp(mx.where(valid_mask, f, -mx.inf))
    )
    return win, mx.stack((best.astype(mx.float32), second, lse, entropy, valid))  # guard: allow-fp32


__all__ = [
    "ColdLMHead",
    "HeadRows",
    "MMapEmbeddingTable",
    "SAFETENSORS_DTYPES",
    "SafeTensorMMap",
    "SafeTensorRange",
    "UMA_CANDIDATE_MAX_K",
    "UmaCandidateHeadView",
    "logit_tile_stats",
    "restore_fp8",
    "score_candidate_rows_1d",
]
