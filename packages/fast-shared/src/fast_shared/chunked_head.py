"""Reusable zero-materialization `lm_head` ops: `O(K)` candidate slicing & single-pass `@mx.custom_function` losses.

Provides two composable families for large-vocabulary (`150K–262K`) Apple Silicon MLX models:

1. **Native-Dtype & FP32 `O(K)` Candidate Row Slicing (`project_candidate_head_rows`):**
   Slices only the requested `K` vocabulary rows from dense `nn.Linear`, tied `nn.Embedding`,
   quantized `nn.QuantizedLinear` / `nn.QuantizedEmbedding` (Q4/Q8/affine/mxfp4), `MppQuantizedLinear`,
   `HeadRows`, `ColdLMHead`, or `PermutedTiedEmbedding` without running a full `[..., V]` projection.
   Matches full `lm_head(h) -> mx.take(ids)` bit-for-bit (`0.0 ULP`) in native BF16/FP16/Q4/Q8 precision,
   while returning `None` for unrecognized custom/wrapped heads so callers fall back safely.

2. **Single-Pass `@mx.custom_function` Chunked `lm_head` Reductions (`O(chunk_size * V)` RAM):**
   Computes scalar loss and analytical hidden-state gradient `dL/dh` in a single chunked pass over
   frozen `lm_head` weights using sequential `mx.depends` chunk chaining so peak transient logit RAM
   stays `O(1)` in sequence length (`>= 10x–32x` cut vs unchunked / plain-loop autograd):
     - `chunked_ce_loss`: FP32 cross-entropy with optional `softcap`, `bias`, `ignore_index`,
       `valid_mask`, and `token_weights`.
     - `chunked_forward_kl_loss`: Exact FP32 full-vocab `logsumexp` Forward KL against cached
       top-K teacher probabilities, full teacher logits, or streaming `teacher_h` (never materializes
       full `[B*T, V]` teacher logits).
     - `chunked_dynamic_kl_loss`: `OnQ` (arXiv:2610.29378 Eq. 3) Candidate-Wise Dynamic KL over
       `topK(p_T) U topK(q_S) U {bot}` with teacher smoothing `eps_t=1e-8`, unsmoothed log-space
       student tail `{bot}` gradient, and stop-gradient `alpha_v = sg(p_bar / (p_bar + q))`.
     - `chunked_token_entropies` & `chunked_hutchinson_head_grad`: Streaming per-token entropies
       and unbiased Rademacher Hutchinson head gradients for `mixed_bit_calibrator` without holding
       `[B*T, V]` reference logit tensors in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable, Literal, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .cold_head import BitWovenQ8ColdLMHead, ColdLMHead, HeadRows
from .mpp_linear import MppQuantizedLinear
from .topk_metal import hist11_fp16bin_topk_f32_metal, should_use_hist11_topk_metal

DEFAULT_CHUNK_SIZE: int = 64
VALID_HEAD_PRECISIONS: tuple[str, ...] = ("native", "fp32")
VALID_DYNAMIC_KL_MODES: tuple[str, ...] = ("dynamic", "forward", "reverse")


def _cpu_only_env() -> bool:
    val = os.environ.get("FAST_SILICON_CPU_ONLY")
    return bool(val and val.strip().lower() in ("1", "true", "yes", "on"))


def _use_barron_metal_kernels() -> bool:
    """Return True when fused streaming Metal Barron CE/FKL kernels should run on GPU."""
    if _cpu_only_env():
        return False
    env = os.environ.get("FAST_SILICON_BARRON_METAL")
    if env is not None and env.strip().lower() in ("0", "false", "no", "off"):
        return False
    return mx.default_device() == mx.gpu


@dataclass(frozen=True)
class _ResolvedHead:
    """Normalized descriptor for a recognized dense, quantized, or cold `lm_head`."""

    kind: Literal["dense", "quantized", "cold", "callable"]
    weight: mx.array | None = None
    scales: mx.array | None = None
    biases: mx.array | None = None
    bias: mx.array | None = None
    group_size: int = 64
    bits: int = 4
    mode: str = "affine"
    vocab_size: int | None = None
    hidden_size: int | None = None
    old_to_perm_mx: mx.array | None = None
    cold: Any | None = None
    cold_uses_select: bool = False
    fn: Callable[[mx.array], mx.array] | None = None


def _is_permuted_tied_embedding(obj: Any) -> bool:
    return (
        type(obj).__name__ == "PermutedTiedEmbedding"
        and hasattr(obj, "old_to_perm_mx")
        and hasattr(obj, "weight")
        and hasattr(obj, "is_quantized")
    )


def _unwrap_bound_as_linear(head: Any) -> Any:
    """Unwrap bound `nn.Embedding.as_linear` / `nn.QuantizedEmbedding.as_linear` methods."""
    if callable(head) and getattr(head, "__name__", None) == "as_linear":
        owner = getattr(head, "__self__", None)
        if type(owner) in (nn.Embedding, nn.QuantizedEmbedding) or _is_permuted_tied_embedding(owner):
            return owner
    return head


def _is_lora_wrapped_head(head: Any) -> bool:
    """Return True if `head` (or a bound method's `__self__`) carries LoRA adapter attributes."""
    owner = getattr(head, "__self__", None) if callable(head) else None
    for obj in (head, owner):
        if obj is None:
            continue
        if (
            hasattr(obj, "lora_a")
            or hasattr(obj, "lora_b")
            or hasattr(obj, "lora_A")
            or hasattr(obj, "lora_B")
        ):
            return True
    return False


def _is_exact_mpp_linear(obj: Any) -> bool:
    t = type(obj)
    if t is MppQuantizedLinear:
        return True
    return (
        isinstance(obj, MppQuantizedLinear)
        and t.__name__ == "MppQuantizedLinear"
        and t.__module__ == "fast_qwen3._mpp_linear"
    )


def _is_cold_lm_head_wrapper(obj: Any) -> bool:
    t = type(obj)
    if t.__name__ != "ColdLMHeadWrapper" or t.__module__ != "fast_qwen4.model":
        return False
    inner = getattr(obj, "cold_head", None)
    return (
        type(inner) in (ColdLMHead, BitWovenQ8ColdLMHead)
        and callable(getattr(obj, "select", None))
        and hasattr(obj, "size")
    )


def _resolve_head(
    head: Any,
    *,
    bias: mx.array | None = None,
    allow_callable: bool,
) -> _ResolvedHead | None:
    """Resolve `head` into a structured descriptor.

    Strict exact-type checks guarantee that custom/wrapped `nn.Module` subclasses overriding
    `__call__` are NEVER bypassed during candidate slicing (`allow_callable=False`).
    """
    obj = _unwrap_bound_as_linear(head)

    if _is_exact_mpp_linear(obj):
        inner = getattr(obj, "linear", None)
        if type(inner) is not nn.QuantizedLinear:
            return None if not allow_callable else _ResolvedHead(kind="callable", fn=head, bias=bias)
        obj = inner

    if isinstance(obj, mx.array):
        if obj.ndim != 2:
            raise ValueError(f"Expected 2D [V, D] weight matrix, got shape {obj.shape}")
        return _ResolvedHead(
            kind="dense",
            weight=obj,
            bias=bias,
            vocab_size=int(obj.shape[0]),
            hidden_size=int(obj.shape[1]),
        )

    if type(obj) in (ColdLMHead, BitWovenQ8ColdLMHead):
        h_dim = getattr(obj, "hidden_size", None)
        return _ResolvedHead(
            kind="cold",
            cold=obj,
            bias=bias,
            vocab_size=int(obj.size),
            hidden_size=(int(h_dim) if h_dim is not None else None),
        )

    if _is_cold_lm_head_wrapper(obj):
        inner = getattr(obj, "cold_head", None)
        h_dim = getattr(inner, "hidden_size", None)
        return _ResolvedHead(
            kind="cold",
            cold=obj,
            bias=bias,
            vocab_size=int(obj.size),
            hidden_size=(int(h_dim) if h_dim is not None else None),
            cold_uses_select=True,
        )

    if type(obj) is HeadRows:
        eff_bias = bias if bias is not None else obj.bias
        active_sz = int(obj.size)
        w = obj.weight[:active_sz]
        if obj.spec is not None:
            s = obj.scales[:active_sz] if obj.scales is not None else None
            b = obj.biases[:active_sz] if obj.biases is not None else None
            if s is None:
                return None if not allow_callable else _ResolvedHead(kind="callable", fn=head, bias=bias)
            gs = int(obj.spec["group_size"])
            return _ResolvedHead(
                kind="quantized",
                weight=w,
                scales=s,
                biases=b,
                bias=(eff_bias[:active_sz] if eff_bias is not None else None),
                group_size=gs,
                bits=int(obj.spec["bits"]),
                mode=str(obj.spec.get("mode", "affine")),
                vocab_size=active_sz,
                hidden_size=int(s.shape[1]) * gs,
            )
        return _ResolvedHead(
            kind="dense",
            weight=w,
            bias=(eff_bias[:active_sz] if eff_bias is not None else None),
            vocab_size=active_sz,
            hidden_size=int(w.shape[1]),
        )

    if _is_permuted_tied_embedding(obj):
        perm_mx = obj.old_to_perm_mx
        if bool(obj.is_quantized):
            gs = int(obj.group_size)
            return _ResolvedHead(
                kind="quantized",
                weight=obj.weight,
                scales=obj.scales,
                biases=getattr(obj, "biases", None),
                bias=bias,
                group_size=gs,
                bits=int(obj.bits),
                mode=str(obj.mode),
                vocab_size=int(obj.full_vocab),
                hidden_size=int(obj.scales.shape[1]) * gs,
                old_to_perm_mx=perm_mx,
            )
        return _ResolvedHead(
            kind="dense",
            weight=obj.weight,
            bias=bias,
            vocab_size=int(obj.full_vocab),
            hidden_size=int(obj.weight.shape[1]),
            old_to_perm_mx=perm_mx,
        )

    obj_type = type(obj)
    if obj_type in (nn.QuantizedLinear, nn.QuantizedEmbedding):
        b_attr = obj["bias"] if "bias" in obj else getattr(obj, "bias", None)
        eff_bias = bias if bias is not None else b_attr
        gs = int(obj.group_size)
        return _ResolvedHead(
            kind="quantized",
            weight=obj.weight,
            scales=obj.scales,
            biases=getattr(obj, "biases", None),
            bias=eff_bias,
            group_size=gs,
            bits=int(obj.bits),
            mode=str(obj.mode),
            vocab_size=int(obj.weight.shape[0]),
            hidden_size=int(obj.scales.shape[1]) * gs,
        )

    if obj_type in (nn.Linear, nn.Embedding):
        b_attr = obj["bias"] if "bias" in obj else getattr(obj, "bias", None)
        eff_bias = bias if bias is not None else b_attr
        return _ResolvedHead(
            kind="dense",
            weight=obj.weight,
            bias=eff_bias,
            vocab_size=int(obj.weight.shape[0]),
            hidden_size=int(obj.weight.shape[1]),
        )

    if not allow_callable:
        return None

    if callable(head):
        if isinstance(head, (nn.Embedding, nn.QuantizedEmbedding)):
            return _ResolvedHead(kind="callable", fn=head.as_linear, bias=bias)
        return _ResolvedHead(kind="callable", fn=head, bias=bias)
    raise TypeError(f"Unsupported lm_head type: {type(head).__name__}")


def is_sliceable_lm_head(head: Any) -> bool:
    """Return True if `head` is a recognized standard head supporting exact `O(K)` row slicing."""
    return _resolve_head(head, allow_callable=False) is not None


def _apply_softcap_f32(x: mx.array, softcap: float | None) -> mx.array:
    x_f32 = x.astype(mx.float32)  # guard: allow-fp32
    if softcap is None or float(softcap) <= 0.0:
        return x_f32
    cap = float(softcap)
    inv_cap = 1.0 / cap
    return mx.tanh(x_f32 * inv_cap) * cap


# ---------------------------------------------------------------------------
# 1. Exact O(K) Native-Dtype & FP32 Candidate Row Slicing
# ---------------------------------------------------------------------------


def project_candidate_head_rows(
    head: Any,
    h: mx.array,
    candidate_ids: mx.array | Sequence[int] | np.ndarray,
    *,
    precision: Literal["native", "fp32"] = "native",
    softcap: float | None = None,
    bias: mx.array | None = None,
) -> mx.array | None:
    """Project only the `K` rows in `candidate_ids` from `head`, returning `None` for unrecognized heads.

    - `precision="native"` preserves exact `0.0 ULP` parity with full `head(h) -> mx.take(ids)` across
      dense BF16/FP16 (`nn.Linear` with `mx.addmm` when biased, `nn.Embedding.as_linear`), affine Q4/Q8
      (`nn.QuantizedLinear` / `nn.QuantizedEmbedding` via `mx.quantized_matmul`), `MppQuantizedLinear`,
      `PermutedTiedEmbedding`, `HeadRows`, and `ColdLMHead`.
    - `precision="fp32"` dequantizes/upcasts only the `K` target rows to FP32 before computing the dot
      product in FP32, avoiding full-vocab BF16 ULP binning.
    - Optional `softcap` applies `tanh(x_f32 * (1/cap)) * cap` matching Gemma-4 `logit_softcap`.
    """
    if precision not in VALID_HEAD_PRECISIONS:
        raise ValueError(f"Unsupported precision={precision!r}; expected one of {VALID_HEAD_PRECISIONS}")

    spec = _resolve_head(head, bias=bias, allow_callable=False)
    if spec is None:
        return None

    use_softcap = softcap is not None and float(softcap) > 0.0
    out_empty_dt = mx.float32 if (precision == "fp32" or use_softcap) else h.dtype

    oob_mask_mx: mx.array | None = None
    if isinstance(candidate_ids, mx.array):
        tids = candidate_ids.astype(mx.int32).reshape(-1)
        k_len = int(tids.size)
        if k_len == 0:
            return mx.zeros((*h.shape[:-1], 0), dtype=out_empty_dt)
        if spec.vocab_size is not None:
            if int(spec.vocab_size) <= 0:
                return mx.full((*h.shape[:-1], k_len), -mx.inf, dtype=out_empty_dt)
            in_bounds_mx = (tids >= 0) & (tids < int(spec.vocab_size))
            oob_mask_mx = in_bounds_mx
            tids = mx.where(in_bounds_mx, tids, mx.zeros_like(tids))
        tids_np: np.ndarray | None = None
    else:
        cids_np = np.asarray(candidate_ids, dtype=np.int64).reshape(-1)
        k_len = int(cids_np.size)
        if k_len == 0:
            return mx.zeros((*h.shape[:-1], 0), dtype=out_empty_dt)
        if spec.vocab_size is not None:
            in_bounds = (cids_np >= 0) & (cids_np < int(spec.vocab_size))
            if not bool(np.all(in_bounds)):
                if not bool(np.any(in_bounds)):
                    return mx.full((*h.shape[:-1], k_len), -mx.inf, dtype=out_empty_dt)
                oob_mask_mx = mx.array(in_bounds, dtype=mx.bool_)
                cids_np = np.where(in_bounds, cids_np, 0)
        tids_np = cids_np
        tids = mx.array(np.ascontiguousarray(cids_np, dtype=np.int32), dtype=mx.int32)

    if spec.kind == "cold":
        assert spec.cold is not None
        if spec.hidden_size is not None and int(h.shape[-1]) != int(spec.hidden_size):
            raise ValueError(
                f"Expected hidden[..., {spec.hidden_size}] for cold head, got shape {tuple(int(d) for d in h.shape)}"
            )
        if tids_np is None:
            tids_np = np.asarray(tids, dtype=np.int64).reshape(-1)
        sub = spec.cold.select(tids_np) if spec.cold_uses_select else spec.cold.rows(tids_np)
        eff_cold_bias = mx.take(spec.bias, tids, axis=0) if spec.bias is not None else sub.bias
        if precision == "fp32":
            if sub.spec is not None:
                s_sub = sub.scales
                b_sub = sub.biases
                if s_sub is not None and s_sub.dtype not in (mx.float32, mx.float16, mx.bfloat16):
                    s_sub = s_sub.astype(mx.bfloat16)
                if b_sub is not None and b_sub.dtype not in (mx.float32, mx.float16, mx.bfloat16):
                    b_sub = b_sub.astype(mx.bfloat16)
                w_f32 = mx.dequantize(
                    sub.weight,
                    s_sub,
                    b_sub,
                    group_size=int(sub.spec["group_size"]),
                    bits=int(sub.spec["bits"]),
                    mode=str(sub.spec.get("mode", "affine")),
                    dtype=mx.float32,  # guard: allow-fp32
                )
            else:
                w_f32 = sub.weight.astype(mx.float32)  # guard: allow-fp32
            out = mx.matmul(h.astype(mx.float32), w_f32.T)  # guard: allow-fp32
            if eff_cold_bias is not None:
                out = out + eff_cold_bias.astype(mx.float32)  # guard: allow-fp32
        else:
            if sub.spec is not None:
                ref_dt = sub.scales.dtype if sub.scales is not None else mx.bfloat16
                if ref_dt not in (mx.bfloat16, mx.float16, mx.float32):
                    ref_dt = mx.bfloat16
                    if sub.scales is not None:
                        sub.scales = sub.scales.astype(ref_dt)
                if sub.biases is not None and sub.biases.dtype != ref_dt:
                    sub.biases = sub.biases.astype(ref_dt)
            else:
                ref_dt = (
                    sub.weight.dtype
                    if sub.weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
                    else mx.bfloat16
                )
                if sub.weight.dtype != ref_dt:
                    sub.weight = sub.weight.astype(ref_dt)
            h_cast = h.astype(ref_dt) if h.dtype != ref_dt else h
            if eff_cold_bias is not None:
                sub.bias = eff_cold_bias.astype(ref_dt) if eff_cold_bias.dtype != ref_dt else eff_cold_bias
            out = sub(h_cast)
    else:
        row_ids = mx.take(spec.old_to_perm_mx, tids, axis=0) if spec.old_to_perm_mx is not None else tids
        # Always index caller/module bias by original token IDs `tids` (never permuted `row_ids`).
        bias_sub = mx.take(spec.bias, tids, axis=0) if spec.bias is not None else None
        if spec.kind == "quantized":
            assert spec.weight is not None and spec.scales is not None
            w_sub = mx.take(spec.weight, row_ids, axis=0)
            s_sub = mx.take(spec.scales, row_ids, axis=0)
            b_sub = mx.take(spec.biases, row_ids, axis=0) if spec.biases is not None else None
            if precision == "fp32":
                w_f32 = mx.dequantize(
                    w_sub,
                    s_sub,
                    b_sub,
                    group_size=spec.group_size,
                    bits=spec.bits,
                    mode=spec.mode,
                    dtype=mx.float32,  # guard: allow-fp32
                )
                out = mx.matmul(h.astype(mx.float32), w_f32.T)  # guard: allow-fp32
                if bias_sub is not None:
                    out = out + bias_sub.astype(mx.float32)  # guard: allow-fp32
            else:
                out = mx.quantized_matmul(
                    h,
                    w_sub,
                    scales=s_sub,
                    biases=b_sub,
                    transpose=True,
                    group_size=spec.group_size,
                    bits=spec.bits,
                    mode=spec.mode,
                )
                if bias_sub is not None:
                    out = out + bias_sub
        else:
            assert spec.weight is not None
            w_sub = mx.take(spec.weight, row_ids, axis=0)
            if precision == "fp32":
                out = mx.matmul(h.astype(mx.float32), w_sub.astype(mx.float32).T)  # guard: allow-fp32
                if bias_sub is not None:
                    out = out + bias_sub.astype(mx.float32)  # guard: allow-fp32
            else:
                if bias_sub is not None:
                    out = mx.addmm(bias_sub, h, w_sub.T)
                else:
                    out = mx.matmul(h, w_sub.T)

    if use_softcap:
        out = _apply_softcap_f32(out, softcap)
    if oob_mask_mx is not None:
        neg_inf = mx.array(-mx.inf, dtype=out.dtype)
        out = mx.where(oob_mask_mx, out, neg_inf)
    return out


# ---------------------------------------------------------------------------
# Internal Helpers for Single-Pass Chunked Linear Forward / Backward
# ---------------------------------------------------------------------------


def _chain_chunk_input(hc: mx.array, prev_deps: list[mx.array] | None) -> mx.array:
    """Enforce sequential chunk evaluation in MLX's graph scheduler (`O(1)` transient logit RAM)."""
    if prev_deps is None or not hasattr(mx, "depends"):
        return hc
    return mx.depends([hc], prev_deps)[0]


def _make_head_ops(
    head: Any,
    *,
    bias: mx.array | None = None,
    reject_lora_head: bool = False,
) -> tuple[
    _ResolvedHead,
    Callable[[mx.array], mx.array],
    Callable[[mx.array, mx.array, mx.Dtype], mx.array],
    Callable[[mx.array], mx.array] | None,
    mx.array | None,
]:
    """Build frozen `(spec, fwd_fn, bwd_dx_fn, gather_w_f32_fn, bias_f32)` primitives for chunked ops."""
    if reject_lora_head and _is_lora_wrapped_head(head):
        raise ValueError(
            "chunked_head custom-VJP losses treat `head` as frozen and differentiate only w.r.t. `h`; "
            "LoRA-wrapped trainable `lm_head` modules are not supported here (use standard autograd instead)."
        )
    spec = _resolve_head(head, bias=bias, allow_callable=True)
    assert spec is not None
    if spec.kind == "cold":
        raise TypeError("ColdLMHead is disk-backed and not supported for differentiable chunked head training")

    b_fixed = None if spec.bias is None else mx.stop_gradient(spec.bias)
    b_f32 = None if b_fixed is None else b_fixed.astype(mx.float32)  # guard: allow-fp32

    if spec.kind == "dense":
        assert spec.weight is not None
        w_fixed = mx.stop_gradient(spec.weight)
        w_dt = w_fixed.dtype
        perm_mx = None if spec.old_to_perm_mx is None else mx.stop_gradient(spec.old_to_perm_mx)

        def _fwd_dense(hc: mx.array) -> mx.array:
            if b_fixed is not None:
                return mx.addmm(b_fixed, hc, w_fixed.T)
            return mx.matmul(hc, w_fixed.T)

        def _bwd_dense(hc: mx.array, dz_f32: mx.array, z_dt: mx.Dtype) -> mx.array:
            _ = hc
            if z_dt == mx.float32 and w_dt != mx.float32:
                return mx.matmul(dz_f32, w_fixed.astype(mx.float32))  # guard: allow-fp32
            return mx.matmul(dz_f32.astype(w_dt), w_fixed).astype(mx.float32)  # guard: allow-fp32

        def _gather_dense(row_ids_flat: mx.array) -> mx.array:
            idx = mx.take(perm_mx, row_ids_flat, axis=0) if perm_mx is not None else row_ids_flat
            return mx.take(w_fixed, idx, axis=0).astype(mx.float32)  # guard: allow-fp32

        return spec, _fwd_dense, _bwd_dense, _gather_dense, b_f32

    if spec.kind == "quantized":
        assert spec.weight is not None and spec.scales is not None
        w_fixed = mx.stop_gradient(spec.weight)
        s_fixed = mx.stop_gradient(spec.scales)
        q_biases_fixed = None if spec.biases is None else mx.stop_gradient(spec.biases)
        gs, bits, mode = spec.group_size, spec.bits, spec.mode
        perm_mx = None if spec.old_to_perm_mx is None else mx.stop_gradient(spec.old_to_perm_mx)

        def _fwd_quant(hc: mx.array) -> mx.array:
            out = mx.quantized_matmul(
                hc,
                w_fixed,
                scales=s_fixed,
                biases=q_biases_fixed,
                transpose=True,
                group_size=gs,
                bits=bits,
                mode=mode,
            )
            if b_fixed is not None:
                out = out + b_fixed.astype(out.dtype)
            return out

        def _bwd_quant(hc: mx.array, dz_f32: mx.array, z_dt: mx.Dtype) -> mx.array:
            _ = hc
            return mx.quantized_matmul(
                dz_f32.astype(z_dt),
                w_fixed,
                scales=s_fixed,
                biases=q_biases_fixed,
                transpose=False,
                group_size=gs,
                bits=bits,
                mode=mode,
            ).astype(mx.float32)  # guard: allow-fp32

        def _gather_quant(row_ids_flat: mx.array) -> mx.array:
            idx = mx.take(perm_mx, row_ids_flat, axis=0) if perm_mx is not None else row_ids_flat
            w_sub = mx.take(w_fixed, idx, axis=0)
            s_sub = mx.take(s_fixed, idx, axis=0)
            b_sub = mx.take(q_biases_fixed, idx, axis=0) if q_biases_fixed is not None else None
            return mx.dequantize(
                w_sub,
                s_sub,
                b_sub,
                group_size=gs,
                bits=bits,
                mode=mode,
                dtype=mx.float32,  # guard: allow-fp32
            )

        return spec, _fwd_quant, _bwd_quant, _gather_quant, b_f32

    assert spec.fn is not None
    raw_fn = spec.fn

    def _fwd_call(hc: mx.array) -> mx.array:
        out = raw_fn(hc)
        if b_fixed is not None:
            out = out + b_fixed.astype(out.dtype)
        return out

    def _bwd_call(hc: mx.array, dz_f32: mx.array, z_dt: mx.Dtype) -> mx.array:
        _, (dh_c,) = mx.vjp(raw_fn, [hc], [dz_f32.astype(z_dt)])
        return dh_c.astype(mx.float32)  # guard: allow-fp32

    return spec, _fwd_call, _bwd_call, None, b_f32


def _resolve_weights_and_scale(
    m_tot: int,
    *,
    valid_mask: mx.array | None,
    token_weights: mx.array | None,
    extra_valid: mx.array | None,
    reduction: Literal["mean", "sum"],
) -> tuple[mx.array, mx.array]:
    """Compute frozen per-token `float32 [M]` multiplier `sc = eff_w * inv_denom`."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction={reduction!r}; expected 'mean' or 'sum'")

    w: mx.array | None = None
    if extra_valid is not None:
        w = mx.stop_gradient(extra_valid.reshape(m_tot).astype(mx.float32))  # guard: allow-fp32
    if valid_mask is not None:
        vm = mx.stop_gradient(valid_mask.reshape(m_tot).astype(mx.float32))  # guard: allow-fp32
        w = vm if w is None else (w * vm)
    if token_weights is not None:
        tw = mx.stop_gradient(token_weights.reshape(m_tot).astype(mx.float32))  # guard: allow-fp32
        w = tw if w is None else (w * tw)

    if w is None:
        w = mx.ones((m_tot,), dtype=mx.float32)  # guard: allow-fp32
        denom = (
            mx.array(float(m_tot), dtype=mx.float32)  # guard: allow-fp32
            if reduction == "mean"
            else mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
        )
    elif reduction == "sum":
        denom = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    else:
        floor_v = 1e-12 if token_weights is not None else 1.0
        denom = mx.maximum(mx.sum(w), mx.array(floor_v, dtype=mx.float32))  # guard: allow-fp32

    inv_denom = mx.array(1.0, dtype=mx.float32) / denom  # guard: allow-fp32
    return w, w * inv_denom


# ---------------------------------------------------------------------------
# 1b. Barron Softmax / Bregman KL Primitives & Fused Streaming Metal Kernels
#     (arXiv:2610.31642 Eq. 5/6/9, Maaz arXiv:2610.36427, BLAS max-scaled nrm2)
# ---------------------------------------------------------------------------


def _one_hot_mask_shapeless(z: mx.array, idx: mx.array) -> mx.array:
    """Shape-constant-free boolean one-hot mask safe under `@mx.compile(shapeless=True)`."""
    idx_e = idx[..., None]
    return mx.put_along_axis(
        mx.zeros_like(z, dtype=mx.bool_),
        idx_e,
        mx.ones_like(idx_e, dtype=mx.bool_),
        axis=-1,
    )


def _one_hot_mask_arange(z: mx.array, idx: mx.array) -> mx.array:
    """Fast non-compiled 2D boolean one-hot mask (`mx.arange(V)` — never use in `shapeless=True`)."""
    v_dim = int(z.shape[-1])
    return mx.arange(v_dim, dtype=mx.int32)[None, :] == idx[:, None]


def _scaled_head_bwd(
    head_bwd: Callable[[mx.array, mx.array, mx.Dtype], mx.array],
    hc: mx.array,
    dz_f32: mx.array,
    z_dt: mx.Dtype,
) -> mx.array:
    """Per-row BLAS max-scaled `nrm2` L2-rescaling strictly when `z_dt == mx.float16`.

    Scales by `g_max = max_j |g_j|` before squaring (`r = g_max * sqrt(sum((g / g_max)^2))`,
    `g_unit = (g / g_max) / sqrt(sum((g / g_max)^2))`) so:
      1. High-margin gradients (`m >= 52`, where naive `g^2` underflows FP32 to `0.0`) remain exact.
      2. Large vocabularies (`V = 262,144`) stay strictly within FP16 range (`|g_unit . w| <= ||w||_2`).
      3. Exact-zero rows return `0.0` cleanly and non-finite rows pass through without masking `NaN`.
    """
    if z_dt != mx.float16:
        return head_bwd(hc, dz_f32, z_dt)
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    g_max = mx.max(mx.abs(dz_f32), axis=-1, keepdims=True)
    is_pos_fin = mx.isfinite(g_max) & (g_max > zero_f)
    safe_max = mx.where(is_pos_fin, g_max, one_f)
    g_normed = mx.where(is_pos_fin, dz_f32 / safe_max, zero_f)
    sqrt_s = mx.sqrt(mx.sum(g_normed * g_normed, axis=-1, keepdims=True))
    safe_sqrt_s = mx.where(is_pos_fin, sqrt_s, one_f)
    g_unit = mx.where(is_pos_fin, g_normed / safe_sqrt_s, dz_f32)
    r = mx.where(is_pos_fin, g_max * sqrt_s, one_f)
    return head_bwd(hc, g_unit, z_dt) * r


def _softcap_sech2_f32(x_f32: mx.array, t_c: mx.array) -> mx.array:
    """Cancellation-free `sech^2(x)` for softcap backward (`|x| > 1` avoids `1 - tanh(x)^2 == 0`)."""
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    ax = mx.abs(x_f32)
    e = mx.exp(mx.array(-2.0, dtype=mx.float32) * ax)  # guard: allow-fp32
    d = one_f + e
    s2_large = (mx.array(4.0, dtype=mx.float32) * e) / (d * d)  # guard: allow-fp32
    return mx.where(ax > one_f, s2_large, one_f - t_c * t_c)


def _barron_log_softmax_f32(
    z_f32: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Barron Eq. (5) argmax-excluded `log1p` log-softmax (collapse-free, Maaz `-inf` safe)."""
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    neg_inf = mx.array(-mx.inf, dtype=mx.float32)  # guard: allow-fp32
    nan_f = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
    i_max = mx.argmax(z_f32, axis=-1).astype(mx.int32)
    z_max = mx.take_along_axis(z_f32, i_max[:, None], axis=-1)
    bad_row = (z_max == neg_inf) | mx.any(mx.isnan(z_f32), axis=-1, keepdims=True)
    z_max_safe = mx.where(bad_row, zero_f, z_max)
    is_max = _one_hot_mask_arange(z_f32, i_max)
    shifted = mx.where(is_max | bad_row, zero_f, z_f32 - z_max_safe)
    exp_other = mx.where(is_max | bad_row, zero_f, mx.exp(shifted))
    s_other = mx.where(bad_row, nan_f, mx.sum(exp_other, axis=-1, keepdims=True))
    lse_shift = mx.where(bad_row, nan_f, mx.log1p(s_other))
    log_q = mx.where(bad_row, nan_f, shifted - lse_shift)
    return i_max, z_max, is_max, exp_other, s_other, lse_shift, log_q


def barron_cross_entropy_f32(
    logits_f32: mx.array,
    targets: mx.array,
    *,
    reduction: Literal["none", "sum"] = "none",
) -> mx.array:
    """Shapeless-compile-safe Barron Eq. (6) target-excluded cross-entropy (Maaz `-inf` safe).

    Uses `mx.put_along_axis` (never `mx.arange(V)`) so `@partial(mx.compile, shapeless=True)`
    traces cleanly across arbitrary changing `(..., V)` shapes without baking `V` as a constant.
    Never calls `softplus(log s)` (avoids `s == 0` `NaN` on single-valid `-inf` masked rows).
    """
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    neg_inf = mx.array(-mx.inf, dtype=mx.float32)  # guard: allow-fp32
    nan_f = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
    y = targets.astype(mx.int32)
    is_t = _one_hot_mask_shapeless(logits_f32, y)
    z_t = mx.take_along_axis(logits_f32, y[..., None], axis=-1)
    shifted = mx.where(is_t, zero_f, logits_f32 - z_t)
    b = mx.stop_gradient(mx.max(shifted, axis=-1, keepdims=True))
    exp_other = mx.where(is_t, zero_f, mx.exp(shifted - b))
    s = mx.sum(exp_other, axis=-1)
    b0 = b[..., 0]
    z_t0 = z_t[..., 0]
    bad_row = mx.isnan(z_t0) | mx.all(logits_f32 == neg_inf, axis=-1)
    nll = mx.where(bad_row, nan_f, b0 + mx.log1p(s + mx.expm1(-b0)))
    return mx.sum(nll) if reduction == "sum" else nll


def _barron_dense_fkl_chunk_f32(
    z_s: mx.array,
    zt_s: mx.array,
    active: mx.array,
    *,
    include_teacher_entropy: bool,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX Barron Eq. (5)+(9) + non-negative Bregman KL loss & zero-sum logit gradient."""
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    neg_inf = mx.array(-mx.inf, dtype=mx.float32)  # guard: allow-fp32
    nan_f = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
    _, z_max_s, _, _, _, _, log_q = _barron_log_softmax_f32(z_s)
    _, z_max_t, _, _, _, _, log_p = _barron_log_softmax_f32(zt_s)
    q = mx.where(mx.isfinite(z_s), mx.exp(log_q), zero_f)
    p = mx.where(mx.isfinite(zt_s), mx.exp(log_p), zero_f)

    t_fin = mx.isfinite(zt_s)
    s_fin = mx.isfinite(z_s)
    ms_fin = mx.isfinite(z_max_s)
    mt_fin = mx.isfinite(z_max_t)
    both_fin = t_fin & s_fin & ms_fin & mt_fin
    p_pos = (p > zero_f) & t_fin
    zs_sh = mx.where(s_fin & ms_fin, z_s - z_max_s, zero_f)
    zt_sh = mx.where(t_fin & mt_fin, zt_s - z_max_t, zero_f)
    c_off = mx.where(ms_fin & mt_fin, z_max_s - z_max_t, zero_f)
    use_sh_delta = mx.abs(c_off) > one_f
    delta_raw = mx.where(use_sh_delta, zs_sh - zt_sh, (z_s - zt_s) - c_off)
    delta = mx.where(both_fin, delta_raw, zero_f)
    mean_delta = mx.sum(mx.where(p_pos, p * delta, zero_f), axis=-1, keepdims=True)
    d = mx.where(both_fin, delta - mean_delta, zero_f)

    # Non-negative Bregman identity: sum(p * expm1(d)) == sum(p * (expm1(d) - d)) >= 0
    # since sum(p * d) == 0. Degree-6 Horner for |d| < 0.25 avoids linear cancellation down to d ~ 1e-18.
    d_clamped = mx.minimum(d, mx.array(20.0, dtype=mx.float32))  # guard: allow-fp32
    breg_small = (d_clamped * d_clamped) * (
        mx.array(0.5, dtype=mx.float32)  # guard: allow-fp32
        + d_clamped
        * (
            mx.array(1.0 / 6.0, dtype=mx.float32)  # guard: allow-fp32
            + d_clamped
            * (
                mx.array(1.0 / 24.0, dtype=mx.float32)  # guard: allow-fp32
                + d_clamped
                * (
                    mx.array(1.0 / 120.0, dtype=mx.float32)  # guard: allow-fp32
                    + d_clamped
                    * (
                        mx.array(1.0 / 720.0, dtype=mx.float32)  # guard: allow-fp32
                        + d_clamped * mx.array(1.0 / 5040.0, dtype=mx.float32)  # guard: allow-fp32
                    )
                )
            )
        )
    )
    breg_mid = mx.maximum(mx.expm1(d_clamped) - d_clamped, zero_f)
    breg = mx.where(mx.abs(d_clamped) < mx.array(0.25, dtype=mx.float32), breg_small, breg_mid)  # guard: allow-fp32
    t_term = mx.where(
        both_fin,
        mx.where(
            d > mx.array(20.0, dtype=mx.float32),  # guard: allow-fp32
            mx.exp(mx.minimum(log_p + d, mx.array(65.0, dtype=mx.float32))) - p - p * d,  # guard: allow-fp32
            p * breg,
        ),
        zero_f,
    )
    sum_t = mx.sum(t_term, axis=-1, keepdims=True)
    use_fb = (
        (mx.max(mx.where(both_fin, log_p + d, neg_inf), axis=-1) > mx.array(65.0, dtype=mx.float32))  # guard: allow-fp32
        | mx.isinf(sum_t[:, 0])
        | mx.any((~t_fin) & s_fin, axis=-1)
        | mx.any(p_pos & (~s_fin), axis=-1)
    )

    if include_teacher_entropy:
        kl_barron = mx.log1p(mx.maximum(sum_t[:, 0], zero_f))
        kl_fb = mx.sum(mx.where(p_pos, p * (log_p - log_q), zero_f), axis=-1)
        loss_tok = mx.where(active, mx.where(use_fb, kl_fb, kl_barron), zero_f)
    else:
        ce_tok = -mx.sum(mx.where(p_pos, p * log_q, zero_f), axis=-1)
        loss_tok = mx.where(active, ce_tok, zero_f)

    s_val = d - mx.log1p(mx.maximum(sum_t, zero_f))
    u_barron = mx.where(both_fin & (mx.abs(s_val) < one_f), p * mx.expm1(s_val), q - p)
    u = mx.where(use_fb[:, None], q - p, u_barron)
    dz_z = mx.where(active[:, None], u - q * mx.sum(u, axis=-1, keepdims=True), zero_f)
    bad_row = (~ms_fin[:, 0]) | mx.any(mx.isnan(z_s) | mx.isnan(zt_s), axis=-1)
    loss_tok = mx.where(active & bad_row, nan_f, loss_tok)
    dz_z = mx.where((active & bad_row)[:, None], nan_f, dz_z)
    return loss_tok, dz_z


def _barron_topk_fkl_chunk_f32(
    z_s: mx.array,
    ic: mx.array,
    pc_in: mx.array,
    active: mx.array,
    *,
    include_teacher_entropy: bool,
    renormalize_topk: bool,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Duplicate-ID safe Barron Eq. (5) argmax-split top-K Forward KL chunk reduction."""
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    tiny_p = mx.array(1e-12, dtype=mx.float32)  # guard: allow-fp32
    nan_f = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
    i_max, _, _, exp_other, s_other, _, log_q = _barron_log_softmax_f32(z_s)
    bad_s = mx.isnan(s_other[:, 0])
    pc = pc_in
    if renormalize_topk:
        pc = pc / mx.maximum(mx.sum(pc, axis=-1, keepdims=True), tiny_p)
    p_sum = mx.sum(pc, axis=-1)
    log_q_topk = mx.take_along_axis(log_q, ic, axis=-1)
    ce_tok = -mx.sum(mx.where(pc != zero_f, pc * log_q_topk, zero_f), axis=-1)
    if include_teacher_entropy:
        ent_p = -mx.sum(
            mx.where(pc != zero_f, pc * mx.log(mx.maximum(pc, tiny_p)), zero_f),
            axis=-1,
        )
        loss_tok = mx.where(active, ce_tok - ent_p, zero_f)
    else:
        loss_tok = mx.where(active, ce_tok, zero_f)

    denom_s = one_f + s_other
    q_no_max = mx.where(active[:, None], exp_other / denom_s, zero_f)
    s_q_no_max = mx.where(active, s_other[:, 0] / denom_s[:, 0], zero_f)
    is_ic_max = ic == i_max[:, None]
    pc_nonmax = mx.where(active[:, None] & (~is_ic_max), pc, zero_f)
    p_nonmax = mx.sum(pc_nonmax, axis=-1)
    max_coeff = mx.where(active, p_nonmax - p_sum * s_q_no_max, zero_f)
    loss_tok = mx.where(active & bad_s, nan_f, loss_tok)
    q_no_max = mx.where((active & bad_s)[:, None], nan_f, q_no_max)
    max_coeff = mx.where(active & bad_s, nan_f, max_coeff)
    return loss_tok, i_max, p_sum, q_no_max, pc_nonmax, max_coeff


def _barron_onq_coeff_cand_f32(
    cand_ids: mx.array,
    i_max: mx.array,
    m_cand: mx.array,
    c_cand: mx.array,
    q_cand: mx.array,
    s_other: mx.array,
    c_bot: mx.array,
    g_bar: mx.array,
) -> mx.array:
    """OnQ `m_cand`-masked cancellation-free candidate gradient coefficient (no duplicate-`i_max` doubling)."""
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    is_cand_max = cand_ids == i_max[:, None]
    one_minus_q_max = s_other / (one_f + s_other)
    g_bar_no_max = mx.sum(mx.where(is_cand_max, zero_f, c_cand), axis=-1) + c_bot
    return m_cand * mx.where(
        is_cand_max,
        one_minus_q_max * c_cand - q_cand * g_bar_no_max[:, None],
        c_cand - q_cand * g_bar[:, None],
    )


_BARRON_METAL_HEADER = """
#pragma clang fp contract(off) reassociate(off)

// Fast-math-immune accurate log1p(x) for x > -1.0f (zero NaN at x == 0, Maaz -inf safe).
// Degree-11 atanh series for |x| < 0.35f avoids LLVM fast-math reassoc collapse;
// Kahan-compensated metal::precise::log handles |x| >= 0.35f to <= 1 ULP.
inline float _bh_log1p(float x) {
    if (x == 0.0f) return x;
    float ax = metal::abs(x);
    if (ax < 1e-4f) {
        return x * (1.0f - x * (0.5f - x * (1.0f / 3.0f)));
    }
    if (ax < 0.35f) {
        float t = x / (2.0f + x);
        float t2 = t * t;
        return 2.0f * t * (1.0f + t2 * (
            0.333333343f + t2 * (
                0.2f + t2 * (
                    0.142857149f + t2 * (
                        0.111111112f + t2 * 0.090909094f
                    )
                )
            )
        ));
    }
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    if (u == x) return metal::precise::log(u);
    return metal::precise::log(u) * (x / (u - 1.0f));
}

// Fast-math-immune accurate expm1(x) (degree-6 Horner for |x| < 0.125f, < 1e-10 err).
inline float _bh_expm1(float x) {
    if (metal::abs(x) < 0.125f) {
        return x * (1.0f + x * (
            0.5f + x * (
                0.166666672f + x * (
                    0.041666668f + x * (
                        0.008333334f + x * 0.001388889f
                    )
                )
            )
        ));
    }
    return metal::precise::exp(x) - 1.0f;
}

// Non-negative exponential Bregman generator exp(d) - 1 - d >= 0 for d <= 20.0f.
inline float _bh_bregman_phi(float d) {
    if (metal::abs(d) < 0.25f) {
        return (d * d) * (
            0.5f + d * (
                0.166666672f + d * (
                    0.041666668f + d * (
                        0.008333334f + d * (
                            0.001388889f + d * 0.0001984127f
                        )
                    )
                )
            )
        );
    }
    float v = (metal::precise::exp(d) - 1.0f) - d;
    if (metal::isnan(v)) return v;
    return metal::precise::fmax(v, 0.0f);
}

// Cancellation-free sech^2(x) for softcap backward (|x| > 1 avoids 1 - tanh^2(x) == 0).
inline float _bh_sech2(float x, float t) {
    float ax = metal::abs(x);
    if (ax > 1.0f) {
        float e = metal::precise::exp(-2.0f * ax);
        float d = 1.0f + e;
        return (4.0f * e) / (d * d);
    }
    return 1.0f - t * t;
}
"""

_BARRON_CE_METAL_SRC = """
constexpr uint TG = 256;
constexpr uint NSG = 8;
int row = (int)threadgroup_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
uint lane = tid & 31u;
uint sg = tid >> 5;
int V = (int)z_in_shape[1];
int y = targets[row];
float sc = sc_in[row];
float cap = cfg[0];
float inv_cap = cfg[1];
bool include_target = (cfg[2] > 0.5f);

auto z_row = z_in + (size_t)row * (size_t)V;
auto dz_row = dz_pos + (size_t)row * (size_t)V;

threadgroup float tg_m[NSG];
threadgroup float tg_s[NSG];

if (sc == 0.0f) {
    for (int j = (int)tid; j < V; j += (int)TG) {
        dz_row[j] = (T)0.0f;
    }
    if (tid == 0u) {
        loss_out[row] = 0.0f;
        neg_out[row] = 0.0f;
        row_scale_out[row] = 1.0f;
    }
    return;
}

float z_raw_y = (float)z_row[y];
float z_t = z_raw_y;
float s2_y = 1.0f;
if (USE_CAP != 0) {
    float xy = z_raw_y * inv_cap;
    float ty = metal::precise::tanh(xy);
    z_t = ty * cap;
    s2_y = _bh_sech2(xy, ty);
}

// Pass 1: online target-excluded max shift b >= 0 and scaled sum s = sum_{j != y} exp((z_j - z_t) - b)
float m_loc = 0.0f;
float s_loc = 0.0f;
for (int j = (int)tid; j < V; j += (int)TG) {
    if (j == y) continue;
    float zr = (float)z_row[j];
    float zc = (USE_CAP != 0) ? (metal::precise::tanh(zr * inv_cap) * cap) : zr;
    float sh = zc - z_t;
    if (sh > m_loc) {
        s_loc = s_loc * metal::precise::exp(m_loc - sh) + 1.0f;
        m_loc = sh;
    } else {
        s_loc += metal::precise::exp(sh - m_loc);
    }
}
float m_sg = simd_max(m_loc);
float s_sg = simd_sum(s_loc * metal::precise::exp(m_loc - m_sg));
if (lane == 0u) {
    tg_m[sg] = m_sg;
    tg_s[sg] = s_sg;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0u) {
    float vm = (lane < NSG) ? tg_m[lane] : 0.0f;
    float vs = (lane < NSG) ? tg_s[lane] : 0.0f;
    float b_all = simd_max(vm);
    float s_all = simd_sum((lane < NSG) ? (vs * metal::precise::exp(vm - b_all)) : 0.0f);
    if (lane == 0u) {
        tg_m[0] = b_all;
        tg_s[0] = s_all;
    }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

float b = tg_m[0];
float s = tg_s[0];
if (metal::isnan(z_t) || metal::isnan(s) || (V == 1 && (z_t == -INFINITY || metal::isnan(z_t)))) {
    for (int j = (int)tid; j < V; j += (int)TG) {
        dz_row[j] = (T)(NAN);
    }
    if (tid == 0u) {
        loss_out[row] = NAN;
        neg_out[row] = NAN;
        row_scale_out[row] = 1.0f;
    }
    return;
}
float eb = metal::precise::exp(-b);
float denom = eb + s;
float inv_denom = 1.0f / denom;
float neg_val = (s * inv_denom) * s2_y;

// Strictly for FP16 output: 1-pass BLAS Hammarling max-scaled nrm2 (immune to m >= 52 underflow & V=262K overflow)
float g_max = 1.0f;
float inv_sqrt_ssq = 1.0f;
float r_scale = 1.0f;
bool do_l2_scale = false;
if (IS_FP16 != 0) {
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float scale_loc = 0.0f;
    float ssq_loc = 0.0f;
    for (int j = (int)tid; j < V; j += (int)TG) {
        float qj = 0.0f;
        if (j != y) {
            float zr = (float)z_row[j];
            float zc = zr;
            float s2 = 1.0f;
            if (USE_CAP != 0) {
                float xj = zr * inv_cap;
                float t = metal::precise::tanh(xj);
                zc = t * cap;
                s2 = _bh_sech2(xj, t);
            }
            qj = metal::precise::exp((zc - z_t) - b) * inv_denom * s2;
        } else if (include_target) {
            qj = -neg_val;
        }
        float ax = metal::abs(qj);
        if (ax > 0.0f) {
            if (ax > scale_loc) {
                float ratio = scale_loc / ax;
                ssq_loc = ssq_loc * (ratio * ratio) + 1.0f;
                scale_loc = ax;
            } else {
                float ratio = ax / scale_loc;
                ssq_loc += ratio * ratio;
            }
        }
    }
    float scale_sg = simd_max(scale_loc);
    float r_lane = (scale_sg > 0.0f) ? (scale_loc / scale_sg) : 0.0f;
    float ssq_sg = simd_sum(ssq_loc * (r_lane * r_lane));
    if (lane == 0u) {
        tg_m[sg] = scale_sg;
        tg_s[sg] = ssq_sg;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v_sc = (lane < NSG) ? tg_m[lane] : 0.0f;
        float v_sq = (lane < NSG) ? tg_s[lane] : 0.0f;
        float sc_all = simd_max(v_sc);
        float r_sg = (sc_all > 0.0f) ? (v_sc / sc_all) : 0.0f;
        float sq_all = simd_sum((lane < NSG) ? (v_sq * (r_sg * r_sg)) : 0.0f);
        if (lane == 0u) {
            tg_m[0] = sc_all;
            tg_s[0] = sq_all;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float sc_all = tg_m[0];
    float sq_all = tg_s[0];
    if (metal::isfinite(sc_all) && sc_all > 0.0f && metal::isfinite(sq_all) && sq_all > 0.0f) {
        float sqrt_sq = metal::precise::sqrt(sq_all);
        g_max = sc_all;
        inv_sqrt_ssq = 1.0f / sqrt_sq;
        r_scale = sc_all * sqrt_sq;
        do_l2_scale = true;
    } else if (sc_all == 0.0f) {
        r_scale = 0.0f;
    }
}

// Pass 2: stream dz_pos directly into output dtype T (zero [c, V] FP32 temporaries)
for (int j = (int)tid; j < V; j += (int)TG) {
    float val = 0.0f;
    if (j != y) {
        float zr = (float)z_row[j];
        float zc = zr;
        float s2 = 1.0f;
        if (USE_CAP != 0) {
            float xj = zr * inv_cap;
            float t = metal::precise::tanh(xj);
            zc = t * cap;
            s2 = _bh_sech2(xj, t);
        }
        val = metal::precise::exp((zc - z_t) - b) * inv_denom * s2;
    } else if (include_target) {
        val = -neg_val;
    }
    if (IS_FP16 != 0 && do_l2_scale) {
        val = (val / g_max) * inv_sqrt_ssq;
    }
    dz_row[j] = (T)(val);
}

if (tid == 0u) {
    float loss_tok = (b == 0.0f) ? _bh_log1p(s) : (b + metal::precise::log(s + eb));
    loss_out[row] = loss_tok;
    neg_out[row] = neg_val;
    row_scale_out[row] = r_scale;
}
"""

_BARRON_FKL_DENSE_METAL_SRC = """
constexpr uint TG = 256;
constexpr uint NSG = 8;
int row = (int)threadgroup_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
uint lane = tid & 31u;
uint sg = tid >> 5;
int V = (int)zs_in_shape[1];
float sc = sc_in[row];
float cap = cfg[0];
float inv_cap = cfg[1];
float inv_t = cfg[2];
bool include_ent = (cfg[3] > 0.5f);

auto zs_row = zs_in + (size_t)row * (size_t)V;
auto zt_row = zt_in + (size_t)row * (size_t)V;
auto dz_row = dz_out + (size_t)row * (size_t)V;

threadgroup float tg_a[NSG];
threadgroup float tg_b[NSG];
threadgroup float tg_c[NSG];
threadgroup float tg_d[NSG];
threadgroup int tg_i[NSG];
threadgroup int tg_j[NSG];

if (sc == 0.0f) {
    for (int j = (int)tid; j < V; j += (int)TG) {
        dz_row[j] = (T_X)0.0f;
    }
    if (tid == 0u) {
        loss_out[row] = 0.0f;
        row_scale_out[row] = 1.0f;
    }
    return;
}

// Pass 1: exact argmax (ms, i_s) and (mt, i_t) with lowest-index tie breaking
float ms_loc = -INFINITY;
int is_loc = V;
float mt_loc = -INFINITY;
int it_loc = V;
for (int j = (int)tid; j < V; j += (int)TG) {
    float zsr = (float)zs_row[j];
    float ztr = (float)zt_row[j];
    float zs = (USE_CAP != 0) ? (metal::precise::tanh(zsr * inv_cap) * cap * inv_t) : (zsr * inv_t);
    float zt = (USE_CAP != 0) ? (metal::precise::tanh(ztr * inv_cap) * cap * inv_t) : (ztr * inv_t);
    if (zs > ms_loc) {
        ms_loc = zs;
        is_loc = j;
    }
    if (zt > mt_loc) {
        mt_loc = zt;
        it_loc = j;
    }
}
float ms_sg = simd_max(ms_loc);
int is_sg = simd_min((ms_loc == ms_sg) ? is_loc : V);
float mt_sg = simd_max(mt_loc);
int it_sg = simd_min((mt_loc == mt_sg) ? it_loc : V);
if (lane == 0u) {
    tg_a[sg] = ms_sg;
    tg_i[sg] = is_sg;
    tg_b[sg] = mt_sg;
    tg_j[sg] = it_sg;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0u) {
    float vms = (lane < NSG) ? tg_a[lane] : -INFINITY;
    float ms_all = simd_max(vms);
    int is_all = simd_min(((lane < NSG) && (vms == ms_all)) ? tg_i[lane] : V);
    float vmt = (lane < NSG) ? tg_b[lane] : -INFINITY;
    float mt_all = simd_max(vmt);
    int it_all = simd_min(((lane < NSG) && (vmt == mt_all)) ? tg_j[lane] : V);
    if (lane == 0u) {
        tg_a[0] = ms_all;
        tg_i[0] = (is_all < V) ? is_all : 0;
        tg_b[0] = mt_all;
        tg_j[0] = (it_all < V) ? it_all : 0;
    }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float ms = tg_a[0];
int i_s = tg_i[0];
float mt = tg_b[0];
int i_t = tg_j[0];
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

// Pass 2: Barron Eq. (5) excluded sums ss, st + sum(p_unnorm * delta) + support mismatch flag
float ss_loc = 0.0f;
float st_loc = 0.0f;
float pd_loc = 0.0f;
float fb_loc = 0.0f;
bool ms_fin = metal::isfinite(ms);
bool mt_fin = metal::isfinite(mt);
float c_off = (ms_fin && mt_fin) ? (ms - mt) : 0.0f;
bool use_sh_delta = (metal::abs(c_off) > 1.0f);
for (int j = (int)tid; j < V; j += (int)TG) {
    float zsr = (float)zs_row[j];
    float ztr = (float)zt_row[j];
    float zs = (USE_CAP != 0) ? (metal::precise::tanh(zsr * inv_cap) * cap * inv_t) : (zsr * inv_t);
    float zt = (USE_CAP != 0) ? (metal::precise::tanh(ztr * inv_cap) * cap * inv_t) : (ztr * inv_t);
    if (metal::isnan(zs)) {
        ss_loc = zs;
    } else if (j != i_s && ms_fin) {
        ss_loc += metal::precise::exp(zs - ms);
    }
    if (metal::isnan(zt)) {
        st_loc = zt;
    } else if (j != i_t && mt_fin) {
        st_loc += metal::precise::exp(zt - mt);
    }
    bool t_fin = metal::isfinite(zt);
    bool s_fin = metal::isfinite(zs);
    if (!t_fin && s_fin) {
        fb_loc = 1.0f;
    }
    if (t_fin && mt_fin) {
        float pu = (j == i_t) ? 1.0f : metal::precise::exp(zt - mt);
        if (pu > 0.0f) {
            if (!s_fin || !ms_fin) {
                fb_loc = 1.0f;
            } else {
                float delta_j = use_sh_delta
                    ? (((j == i_s) ? 0.0f : (zs - ms)) - ((j == i_t) ? 0.0f : (zt - mt)))
                    : ((zs - zt) - c_off);
                pd_loc += pu * delta_j;
            }
        }
    }
}
float ss_sg = simd_sum(ss_loc);
float st_sg = simd_sum(st_loc);
float pd_sg = simd_sum(pd_loc);
float fb_sg = simd_max(fb_loc);
if (lane == 0u) {
    tg_a[sg] = ss_sg;
    tg_b[sg] = st_sg;
    tg_c[sg] = pd_sg;
    tg_d[sg] = fb_sg;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0u) {
    float ss_all = simd_sum((lane < NSG) ? tg_a[lane] : 0.0f);
    float st_all = simd_sum((lane < NSG) ? tg_b[lane] : 0.0f);
    float pd_all = simd_sum((lane < NSG) ? tg_c[lane] : 0.0f);
    float fb_all = simd_max((lane < NSG) ? tg_d[lane] : 0.0f);
    if (lane == 0u) {
        tg_a[0] = ss_all;
        tg_b[0] = st_all;
        tg_c[0] = pd_all;
        tg_d[0] = fb_all;
    }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float ss = tg_a[0];
float st = tg_b[0];
if (!ms_fin || metal::isnan(ss) || metal::isnan(st)) {
    for (int j = (int)tid; j < V; j += (int)TG) {
        dz_row[j] = (T_X)(NAN);
    }
    if (tid == 0u) {
        loss_out[row] = NAN;
        row_scale_out[row] = 1.0f;
    }
    return;
}
float lse_s_sh = _bh_log1p(ss);
float lse_t_sh = _bh_log1p(st);
float inv_zp = 1.0f / (1.0f + st);
float inv_zq = 1.0f / (1.0f + ss);
float mean_delta = tg_c[0] * inv_zp;
bool use_fb = (tg_d[0] > 0.5f);
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

// Pass 3: Non-negative Bregman sum_t = sum(p * (expm1(d) - d)) + overflow check + kl_fb/ce
float sum_t_loc = 0.0f;
float max_lpd_loc = -INFINITY;
float kl_fb_loc = 0.0f;
for (int j = (int)tid; j < V; j += (int)TG) {
    float zsr = (float)zs_row[j];
    float ztr = (float)zt_row[j];
    float zs = (USE_CAP != 0) ? (metal::precise::tanh(zsr * inv_cap) * cap * inv_t) : (zsr * inv_t);
    float zt = (USE_CAP != 0) ? (metal::precise::tanh(ztr * inv_cap) * cap * inv_t) : (ztr * inv_t);
    if (metal::isfinite(zt) && mt_fin) {
        float log_p = ((j == i_t) ? 0.0f : (zt - mt)) - lse_t_sh;
        float p = ((j == i_t) ? 1.0f : metal::precise::exp(zt - mt)) * inv_zp;
        if (p > 0.0f) {
            float log_q = ((j == i_s) ? 0.0f : (zs - ms)) - lse_s_sh;
            kl_fb_loc += include_ent ? (p * (log_p - log_q)) : (-p * log_q);
        }
        if (metal::isfinite(zs)) {
            float delta_j = use_sh_delta
                ? (((j == i_s) ? 0.0f : (zs - ms)) - ((j == i_t) ? 0.0f : (zt - mt)))
                : ((zs - zt) - c_off);
            float d = delta_j - mean_delta;
            max_lpd_loc = metal::precise::fmax(max_lpd_loc, log_p + d);
            if (d > 20.0f) {
                sum_t_loc += metal::precise::exp(metal::precise::fmin(log_p + d, 65.0f)) - p - p * d;
            } else {
                sum_t_loc += p * _bh_bregman_phi(d);
            }
        }
    }
}
float st_b_sg = simd_sum(sum_t_loc);
float mlp_sg = simd_max(max_lpd_loc);
float kfb_sg = simd_sum(kl_fb_loc);
if (lane == 0u) {
    tg_a[sg] = st_b_sg;
    tg_b[sg] = mlp_sg;
    tg_c[sg] = kfb_sg;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0u) {
    float st_b_all = simd_sum((lane < NSG) ? tg_a[lane] : 0.0f);
    float mlp_all = simd_max((lane < NSG) ? tg_b[lane] : -INFINITY);
    float kfb_all = simd_sum((lane < NSG) ? tg_c[lane] : 0.0f);
    if (lane == 0u) {
        tg_a[0] = st_b_all;
        tg_b[0] = mlp_all;
        tg_c[0] = kfb_all;
    }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float sum_t = tg_a[0];
if (tg_b[0] > 65.0f || metal::isinf(sum_t)) {
    use_fb = true;
}
float kl_fb_val = tg_c[0];
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float sum_t_nn = metal::isnan(sum_t) ? sum_t : metal::precise::fmax(sum_t, 0.0f);
float log1p_st = _bh_log1p(sum_t_nn);

// Pass 4a: sum(u) for exact zero-sum tangent projection
float su_loc = 0.0f;
for (int j = (int)tid; j < V; j += (int)TG) {
    float zsr = (float)zs_row[j];
    float ztr = (float)zt_row[j];
    float zs = (USE_CAP != 0) ? (metal::precise::tanh(zsr * inv_cap) * cap * inv_t) : (zsr * inv_t);
    float zt = (USE_CAP != 0) ? (metal::precise::tanh(ztr * inv_cap) * cap * inv_t) : (ztr * inv_t);
    bool s_fin = metal::isfinite(zs);
    bool t_fin = metal::isfinite(zt);
    float q = (s_fin && ms_fin) ? (((j == i_s) ? 1.0f : metal::precise::exp(zs - ms)) * inv_zq) : 0.0f;
    float p = (t_fin && mt_fin) ? (((j == i_t) ? 1.0f : metal::precise::exp(zt - mt)) * inv_zp) : 0.0f;
    float u;
    if (use_fb || !t_fin || !s_fin) {
        u = q - p;
    } else {
        float delta_j = use_sh_delta
            ? (((j == i_s) ? 0.0f : (zs - ms)) - ((j == i_t) ? 0.0f : (zt - mt)))
            : ((zs - zt) - c_off);
        float d = delta_j - mean_delta;
        float sv = d - log1p_st;
        u = (metal::abs(sv) < 1.0f) ? (p * _bh_expm1(sv)) : (q - p);
    }
    su_loc += u;
}
float su_sg = simd_sum(su_loc);
if (lane == 0u) {
    tg_d[sg] = su_sg;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0u) {
    float su_all = simd_sum((lane < NSG) ? tg_d[lane] : 0.0f);
    if (lane == 0u) {
        tg_d[0] = su_all;
    }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
float sum_u = tg_d[0];

// Strictly for FP16 output: 1-pass BLAS Hammarling max-scaled nrm2
float g_max = 1.0f;
float inv_sqrt_ssq = 1.0f;
float r_scale = 1.0f;
bool do_l2_scale = false;
if (IS_FP16 != 0) {
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float scale_loc = 0.0f;
    float ssq_loc = 0.0f;
    for (int j = (int)tid; j < V; j += (int)TG) {
        float zsr = (float)zs_row[j];
        float ztr = (float)zt_row[j];
        float zs = zsr * inv_t;
        float s2 = 1.0f;
        if (USE_CAP != 0) {
            float x_s = zsr * inv_cap;
            float ts = metal::precise::tanh(x_s);
            zs = ts * cap * inv_t;
            s2 = _bh_sech2(x_s, ts);
        }
        float zt = (USE_CAP != 0) ? (metal::precise::tanh(ztr * inv_cap) * cap * inv_t) : (ztr * inv_t);
        bool s_fin = metal::isfinite(zs);
        bool t_fin = metal::isfinite(zt);
        float q = (s_fin && ms_fin) ? (((j == i_s) ? 1.0f : metal::precise::exp(zs - ms)) * inv_zq) : 0.0f;
        float p = (t_fin && mt_fin) ? (((j == i_t) ? 1.0f : metal::precise::exp(zt - mt)) * inv_zp) : 0.0f;
        float u;
        if (use_fb || !t_fin || !s_fin) {
            u = q - p;
        } else {
            float delta_j = use_sh_delta
                ? (((j == i_s) ? 0.0f : (zs - ms)) - ((j == i_t) ? 0.0f : (zt - mt)))
                : ((zs - zt) - c_off);
            float d = delta_j - mean_delta;
            float sv = d - log1p_st;
            u = (metal::abs(sv) < 1.0f) ? (p * _bh_expm1(sv)) : (q - p);
        }
        float val = (u - q * sum_u) * s2;
        float ax = metal::abs(val);
        if (ax > 0.0f) {
            if (ax > scale_loc) {
                float ratio = scale_loc / ax;
                ssq_loc = ssq_loc * (ratio * ratio) + 1.0f;
                scale_loc = ax;
            } else {
                float ratio = ax / scale_loc;
                ssq_loc += ratio * ratio;
            }
        }
    }
    float scale_sg = simd_max(scale_loc);
    float r_lane = (scale_sg > 0.0f) ? (scale_loc / scale_sg) : 0.0f;
    float ssq_sg = simd_sum(ssq_loc * (r_lane * r_lane));
    if (lane == 0u) {
        tg_a[sg] = scale_sg;
        tg_b[sg] = ssq_sg;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v_sc = (lane < NSG) ? tg_a[lane] : 0.0f;
        float v_sq = (lane < NSG) ? tg_b[lane] : 0.0f;
        float sc_all = simd_max(v_sc);
        float r_sg = (sc_all > 0.0f) ? (v_sc / sc_all) : 0.0f;
        float sq_all = simd_sum((lane < NSG) ? (v_sq * (r_sg * r_sg)) : 0.0f);
        if (lane == 0u) {
            tg_a[0] = sc_all;
            tg_b[0] = sq_all;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float sc_all = tg_a[0];
    float sq_all = tg_b[0];
    if (metal::isfinite(sc_all) && sc_all > 0.0f && metal::isfinite(sq_all) && sq_all > 0.0f) {
        float sqrt_sq = metal::precise::sqrt(sq_all);
        g_max = sc_all;
        inv_sqrt_ssq = 1.0f / sqrt_sq;
        r_scale = sc_all * sqrt_sq;
        do_l2_scale = true;
    } else if (sc_all == 0.0f) {
        r_scale = 0.0f;
    }
}

// Pass 4b: write dz_out directly in T_X (with sech2 and optional FP16 L2 scaling)
for (int j = (int)tid; j < V; j += (int)TG) {
    float zsr = (float)zs_row[j];
    float ztr = (float)zt_row[j];
    float zs = zsr * inv_t;
    float s2 = 1.0f;
    if (USE_CAP != 0) {
        float x_s = zsr * inv_cap;
        float ts = metal::precise::tanh(x_s);
        zs = ts * cap * inv_t;
        s2 = _bh_sech2(x_s, ts);
    }
    float zt = (USE_CAP != 0) ? (metal::precise::tanh(ztr * inv_cap) * cap * inv_t) : (ztr * inv_t);
    bool s_fin = metal::isfinite(zs);
    bool t_fin = metal::isfinite(zt);
    float q = (s_fin && ms_fin) ? (((j == i_s) ? 1.0f : metal::precise::exp(zs - ms)) * inv_zq) : 0.0f;
    float p = (t_fin && mt_fin) ? (((j == i_t) ? 1.0f : metal::precise::exp(zt - mt)) * inv_zp) : 0.0f;
    float u;
    if (use_fb || !t_fin || !s_fin) {
        u = q - p;
    } else {
        float delta_j = use_sh_delta
            ? (((j == i_s) ? 0.0f : (zs - ms)) - ((j == i_t) ? 0.0f : (zt - mt)))
            : ((zs - zt) - c_off);
        float d = delta_j - mean_delta;
        float sv = d - log1p_st;
        u = (metal::abs(sv) < 1.0f) ? (p * _bh_expm1(sv)) : (q - p);
    }
    float val = (u - q * sum_u) * s2;
    if (IS_FP16 != 0 && do_l2_scale) {
        val = (val / g_max) * inv_sqrt_ssq;
    }
    dz_row[j] = (T_X)(val);
}

if (tid == 0u) {
    loss_out[row] = include_ent ? (use_fb ? kl_fb_val : log1p_st) : kl_fb_val;
    row_scale_out[row] = r_scale;
}
"""

_BARRON_CE_METAL_KERNEL: Any | None = None
_BARRON_FKL_DENSE_METAL_KERNEL: Any | None = None


def _get_barron_ce_metal_kernel() -> Any:
    global _BARRON_CE_METAL_KERNEL
    if _BARRON_CE_METAL_KERNEL is None:
        _BARRON_CE_METAL_KERNEL = mx.fast.metal_kernel(
            name="barron_ce_streaming",
            input_names=["z_in", "targets", "sc_in", "cfg"],
            output_names=["dz_pos", "loss_out", "neg_out", "row_scale_out"],
            header=_BARRON_METAL_HEADER,
            source=_BARRON_CE_METAL_SRC,
            compile_options={"math_mode": "safe"},
        )
    return _BARRON_CE_METAL_KERNEL


def _get_barron_fkl_dense_metal_kernel() -> Any:
    global _BARRON_FKL_DENSE_METAL_KERNEL
    if _BARRON_FKL_DENSE_METAL_KERNEL is None:
        _BARRON_FKL_DENSE_METAL_KERNEL = mx.fast.metal_kernel(
            name="barron_fkl_dense_streaming",
            input_names=["zs_in", "zt_in", "sc_in", "cfg"],
            output_names=["dz_out", "loss_out", "row_scale_out"],
            header=_BARRON_METAL_HEADER,
            source=_BARRON_FKL_DENSE_METAL_SRC,
            compile_options={"math_mode": "safe"},
        )
    return _BARRON_FKL_DENSE_METAL_KERNEL


# ---------------------------------------------------------------------------
# 2. Single-Pass `@mx.custom_function` Chunked Cross-Entropy Loss
# ---------------------------------------------------------------------------


def chunked_ce_loss(
    head: Any,
    h: mx.array,
    targets: mx.array,
    *,
    bias: mx.array | None = None,
    softcap: float | None = None,
    ignore_index: int | None = None,
    valid_mask: mx.array | None = None,
    token_weights: mx.array | None = None,
    reduction: Literal["mean", "sum"] = "mean",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> mx.array:
    """Single-pass `@mx.custom_function` chunked cross-entropy with zero `[M, V]` autograd retention.

    Requires a **frozen `head`** (differentiates strictly w.r.t. hidden states `h`; raises
    `ValueError` if `head` is a LoRA-wrapped adapter module so trainable head adapters can never
    silently receive zero gradients). Supports dense, quantized, tied embedding, `MppQuantizedLinear`,
    `HeadRows`, or generic frozen callables, plus optional Gemma-4 tanh `softcap`, `ignore_index`
    (including negative values such as `-100`), `valid_mask`, and per-token `token_weights`.
    """
    cs = max(1, int(chunk_size))
    orig_shape = h.shape
    d_model = int(orig_shape[-1])
    h_flat_n = int(h.size) // d_model if d_model > 0 else 0
    if h_flat_n == 0:
        return mx.sum(h.astype(mx.float32)) * mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32

    spec, head_fwd, head_bwd, head_gather, _ = _make_head_ops(head, bias=bias, reject_lora_head=True)
    if spec.old_to_perm_mx is not None:
        raise ValueError("PermutedTiedEmbedding is not supported in chunked_ce_loss")

    y_1d = mx.stop_gradient(targets.reshape(h_flat_n).astype(mx.int32))
    if ignore_index is not None:
        valid_ign = y_1d != int(ignore_index)
        y_safe = mx.where(valid_ign, y_1d, mx.zeros_like(y_1d))
        extra_valid = valid_ign.astype(mx.float32)  # guard: allow-fp32
    else:
        y_safe = y_1d
        extra_valid = None

    _, sc_1d = _resolve_weights_and_scale(
        h_flat_n,
        valid_mask=valid_mask,
        token_weights=token_weights,
        extra_valid=extra_valid,
        reduction=reduction,
    )
    use_cap = softcap is not None and float(softcap) > 0.0
    cap_f = float(softcap) if use_cap else 0.0
    inv_cap_f = (1.0 / cap_f) if use_cap else 1.0
    # Clamp target IDs cleanly on masked-out tokens (e.g. if valid_mask zeroes out a sentinel target)
    if valid_mask is not None or token_weights is not None:
        y_safe = mx.maximum(y_safe, mx.zeros_like(y_safe))

    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    want_metal = _use_barron_metal_kernels()
    include_target_f = 0.0 if head_gather is not None else 1.0
    cfg_ce_mx = (
        mx.array([cap_f, inv_cap_f, include_target_f], dtype=mx.float32)  # guard: allow-fp32
        if want_metal
        else None
    )

    def _loss_and_dh(h_in: mx.array) -> tuple[mx.array, mx.array]:
        h_2d = h_in.reshape(h_flat_n, d_model)
        loss_sum = zero_f
        dh_parts: list[mx.array] = []
        prev_deps: list[mx.array] | None = None

        for s0 in range(0, h_flat_n, cs):
            s1 = min(h_flat_n, s0 + cs)
            c = s1 - s0
            hc = _chain_chunk_input(h_2d[s0:s1], prev_deps)
            sc_c = sc_1d[s0:s1]
            active = sc_c != zero_f
            yc = mx.where(active, y_safe[s0:s1], mx.zeros((c,), dtype=mx.int32))

            z_raw = head_fwd(hc)
            z_dt = z_raw.dtype
            can_metal = (
                want_metal
                and cfg_ce_mx is not None
                and z_raw.ndim == 2
                and int(z_raw.shape[0]) == c
                and int(z_raw.shape[1]) > 0
                and z_dt in (mx.float32, mx.bfloat16, mx.float16)
            )
            if can_metal:
                v_dim = int(z_raw.shape[1])
                kern = _get_barron_ce_metal_kernel()
                dz_mat, loss_tok, neg_coeff, r_scale = kern(  # guard: allow-fp32
                    inputs=[z_raw, yc, sc_c, cfg_ce_mx],
                    template=[("T", z_dt), ("USE_CAP", int(use_cap)), ("IS_FP16", int(z_dt == mx.float16))],
                    output_shapes=[(c, v_dim), (c,), (c,), (c,)],
                    output_dtypes=[z_dt, mx.float32, mx.float32, mx.float32],  # guard: allow-fp32
                    grid=(256, c, 1),
                    threadgroup=(256, 1, 1),
                )
                loss_sum = loss_sum + mx.sum(loss_tok * sc_c)
                gh = head_bwd(hc, dz_mat, z_dt)
                if z_dt == mx.float16:
                    gh = gh * r_scale[:, None]
                if head_gather is not None:
                    w_y = head_gather(yc)
                    dh_c = (gh - neg_coeff[:, None] * w_y) * sc_c[:, None]
                else:
                    dh_c = gh * sc_c[:, None]
            else:
                z_f32 = mx.where(active[:, None], z_raw.astype(mx.float32), zero_f)  # guard: allow-fp32
                if use_cap:
                    x_cap = z_f32 * inv_cap_f
                    t_c = mx.tanh(x_cap)
                    z_c = t_c * cap_f
                    sech2 = _softcap_sech2_f32(x_cap, t_c)
                else:
                    t_c = None
                    z_c = z_f32
                    sech2 = None

                neg_inf = mx.array(-mx.inf, dtype=mx.float32)  # guard: allow-fp32
                nan_f = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
                is_t = _one_hot_mask_arange(z_c, yc)
                z_t = mx.take_along_axis(z_c, yc[:, None], axis=-1)
                bad_ce = mx.isnan(z_t[:, 0]) | mx.any(mx.isnan(z_c), axis=-1) | mx.all(z_c == neg_inf, axis=-1)
                shifted = mx.where(is_t, zero_f, z_c - z_t)
                b = mx.stop_gradient(mx.max(shifted, axis=-1, keepdims=True))
                exp_other = mx.where(is_t, zero_f, mx.exp(shifted - b))
                s = mx.sum(exp_other, axis=-1)
                b0 = b[:, 0]
                loss_raw = mx.where(bad_ce, nan_f, b0 + mx.log1p(s + mx.expm1(-b0)))
                loss_tok = mx.where(active, loss_raw, zero_f)
                loss_sum = loss_sum + mx.sum(loss_tok * sc_c)

                denom = mx.exp(-b0) + s
                q_other = mx.where(
                    active[:, None],
                    mx.where(bad_ce[:, None], nan_f, exp_other / denom[:, None]),
                    zero_f,
                )
                neg_mass = mx.where(active, mx.where(bad_ce, nan_f, s / denom), zero_f)

                if head_gather is not None:
                    if sech2 is not None:
                        dz_pos = mx.where(active[:, None], q_other * sech2, zero_f)
                        sech2_y = mx.take_along_axis(sech2, yc[:, None], axis=-1)[:, 0]
                        neg_coeff = mx.where(active, neg_mass * sech2_y, zero_f)
                    else:
                        dz_pos = q_other
                        neg_coeff = neg_mass
                    gh_pos = _scaled_head_bwd(head_bwd, hc, dz_pos, z_dt)
                    w_y = head_gather(yc)
                    dh_c = (gh_pos - neg_coeff[:, None] * w_y) * sc_c[:, None]
                else:
                    dz_z = mx.put_along_axis(q_other, yc[:, None], -neg_mass[:, None], axis=-1)
                    dz_raw = mx.where(active[:, None], dz_z * sech2, zero_f) if sech2 is not None else dz_z
                    dh_c = _scaled_head_bwd(head_bwd, hc, dz_raw, z_dt) * sc_c[:, None]

            dh_parts.append(dh_c)
            prev_deps = [loss_sum, dh_c]

        dh_full = mx.concatenate(dh_parts, axis=0).reshape(orig_shape)
        return loss_sum, dh_full

    @mx.custom_function
    def _ce_pair(h_in: mx.array) -> tuple[mx.array, mx.array]:
        return _loss_and_dh(h_in)

    @_ce_pair.vjp
    def _ce_pair_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[mx.array]:
        h_in = primals[0] if isinstance(primals, (tuple, list)) else primals
        ct_loss = cotangents[0]
        _, dh_f32 = outputs
        return ((dh_f32 * ct_loss.astype(mx.float32)).astype(h_in.dtype),)  # guard: allow-fp32

    loss, _ = _ce_pair(h)
    return loss


# ---------------------------------------------------------------------------
# 3. Single-Pass `@mx.custom_function` Chunked Exact Forward KL Loss
# ---------------------------------------------------------------------------


def chunked_forward_kl_loss(
    head: Any,
    h: mx.array,
    *,
    topk_ids: mx.array | None = None,
    topk_probs: mx.array | None = None,
    teacher_logits: mx.array | None = None,
    teacher_h: mx.array | None = None,
    teacher_head: Any | None = None,
    bias: mx.array | None = None,
    teacher_bias: mx.array | None = None,
    softcap: float | None = None,
    temperature: float = 1.0,
    valid_mask: mx.array | None = None,
    token_weights: mx.array | None = None,
    reduction: Literal["mean", "sum"] = "mean",
    include_teacher_entropy: bool = True,
    renormalize_topk: bool = True,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> mx.array:
    """Single-pass `@mx.custom_function` exact FP32 full-vocab `logsumexp` Forward KL loss.

    Requires a **frozen `head`** (differentiates strictly w.r.t. hidden states `h`; raises
    `ValueError` if `head` is a LoRA-wrapped adapter module).

    Supports three teacher specifications (provide exactly one):
      1. **Top-K teacher (`topk_ids`, `topk_probs`)**: `KL(p_topK || q_full)` over exact full-vocab
         student `logsumexp` in `chunk_size` slices.
      2. **Streaming teacher hidden states (`teacher_h`, optional `teacher_head`)**: projects teacher
         logits per chunk (never materializing full `[M, V]` teacher logits!).
      3. **Precomputed teacher logits (`teacher_logits`)**: raw pre-softcap logits (same space as
         `head(h)`); sliced `[s0:s1, V]` per chunk and softcapped consistently when `softcap > 0`.

    Set `include_teacher_entropy=False` to return teacher cross-entropy `H(p, q)` (identical gradient
    w.r.t. `h`, matching `playbook_compiler` distillation loss).
    """
    has_topk = topk_ids is not None or topk_probs is not None
    has_t_logits = teacher_logits is not None
    has_t_h = teacher_h is not None
    n_modes = int(has_topk) + int(has_t_logits) + int(has_t_h)
    if n_modes != 1:
        raise ValueError(
            "Provide exactly one teacher source: (topk_ids + topk_probs), teacher_logits, or teacher_h"
        )
    if has_topk and (topk_ids is None or topk_probs is None):
        raise ValueError("Both topk_ids and topk_probs must be provided together")
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")

    cs = max(1, int(chunk_size))
    orig_shape = h.shape
    d_model = int(orig_shape[-1])
    h_flat_n = int(h.size) // d_model if d_model > 0 else 0
    if h_flat_n == 0:
        return mx.sum(h.astype(mx.float32)) * mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32

    spec, head_fwd, head_bwd, head_gather, _ = _make_head_ops(head, bias=bias, reject_lora_head=True)
    if spec.old_to_perm_mx is not None:
        raise ValueError("PermutedTiedEmbedding is not supported in chunked_forward_kl_loss")

    t_fwd: Callable[[mx.array], mx.array] | None = None
    t_h_2d: mx.array | None = None
    t_logits_2d: mx.array | None = None
    ids_2d: mx.array | None = None
    probs_2d: mx.array | None = None
    k_top = 0

    if has_topk:
        assert topk_ids is not None and topk_probs is not None
        k_top = int(topk_ids.shape[-1])
        ids_2d = mx.stop_gradient(topk_ids.reshape(h_flat_n, k_top).astype(mx.int32))
        probs_2d = mx.stop_gradient(topk_probs.reshape(h_flat_n, k_top).astype(mx.float32))  # guard: allow-fp32
    elif has_t_h:
        assert teacher_h is not None
        t_d = int(teacher_h.shape[-1])
        t_h_2d = mx.stop_gradient(teacher_h.reshape(h_flat_n, t_d))
        if teacher_head is None and teacher_bias is None:
            t_fwd = head_fwd
        else:
            t_src = head if teacher_head is None else teacher_head
            _, t_fwd, _, _, _ = _make_head_ops(t_src, bias=teacher_bias)
    else:
        assert teacher_logits is not None
        v_dim = int(teacher_logits.shape[-1])
        t_logits_2d = mx.stop_gradient(teacher_logits.reshape(h_flat_n, v_dim))

    _, sc_1d = _resolve_weights_and_scale(
        h_flat_n,
        valid_mask=valid_mask,
        token_weights=token_weights,
        extra_valid=None,
        reduction=reduction,
    )
    use_cap = softcap is not None and float(softcap) > 0.0
    cap_f = float(softcap) if use_cap else 0.0
    inv_cap_f = (1.0 / cap_f) if use_cap else 1.0
    inv_t = 1.0 / temp

    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    want_metal = (not has_topk) and _use_barron_metal_kernels()
    cfg_fkl_mx = (
        mx.array(
            [cap_f, inv_cap_f, inv_t, 1.0 if include_teacher_entropy else 0.0],
            dtype=mx.float32,  # guard: allow-fp32
        )
        if want_metal
        else None
    )

    def _loss_and_dh(h_in: mx.array) -> tuple[mx.array, mx.array]:
        h_2d = h_in.reshape(h_flat_n, d_model)
        loss_sum = zero_f
        dh_parts: list[mx.array] = []
        prev_deps: list[mx.array] | None = None

        for s0 in range(0, h_flat_n, cs):
            s1 = min(h_flat_n, s0 + cs)
            c = s1 - s0
            hc = _chain_chunk_input(h_2d[s0:s1], prev_deps)
            sc_c = sc_1d[s0:s1]
            active = sc_c != zero_f
            sc_t = sc_c * inv_t

            z_raw = head_fwd(hc)
            z_dt = z_raw.dtype

            if has_topk:
                assert ids_2d is not None and probs_2d is not None
                z_f32 = mx.where(active[:, None], z_raw.astype(mx.float32), zero_f)  # guard: allow-fp32
                if use_cap:
                    x_cap = z_f32 * inv_cap_f
                    t_c = mx.tanh(x_cap)
                    z_cap = t_c * cap_f
                    sech2 = _softcap_sech2_f32(x_cap, t_c)
                else:
                    t_c = None
                    z_cap = z_f32
                    sech2 = None
                z_s = z_cap * inv_t if inv_t != 1.0 else z_cap

                ic = mx.where(active[:, None], ids_2d[s0:s1], mx.zeros((c, k_top), dtype=mx.int32))
                pc = mx.where(active[:, None], probs_2d[s0:s1], zero_f)
                loss_tok, i_max, p_sum, q_no_max, pc_nonmax, max_coeff = _barron_topk_fkl_chunk_f32(
                    z_s,
                    ic,
                    pc,
                    active,
                    include_teacher_entropy=include_teacher_entropy,
                    renormalize_topk=renormalize_topk,
                )
                loss_sum = loss_sum + mx.sum(loss_tok * sc_c)

                if head_gather is not None:
                    if sech2 is not None:
                        dz_pos = mx.where(active[:, None], q_no_max * sech2, zero_f)
                        sech2_max = mx.take_along_axis(sech2, i_max[:, None], axis=-1)[:, 0]
                        sech2_topk = mx.take_along_axis(sech2, ic, axis=-1)
                        coeff_p = mx.where(active[:, None], pc_nonmax * sech2_topk, zero_f)
                        max_coeff_eff = mx.where(active, max_coeff * sech2_max, zero_f)
                    else:
                        dz_pos = q_no_max
                        coeff_p = pc_nonmax
                        max_coeff_eff = max_coeff
                    gh_q = p_sum[:, None] * _scaled_head_bwd(head_bwd, hc, dz_pos, z_dt)
                    w_max = head_gather(i_max)
                    w_topk = head_gather(ic.reshape(-1)).reshape(c, k_top, d_model)
                    gh_p = mx.sum(coeff_p[:, :, None] * w_topk, axis=1)
                    dh_c = (gh_q + max_coeff_eff[:, None] * w_max - gh_p) * sc_t[:, None]
                else:
                    # Generic callable path: scatter-add handles duplicate token IDs cleanly
                    dz_z = p_sum[:, None] * q_no_max
                    dz_z = mx.put_along_axis(dz_z, i_max[:, None], max_coeff[:, None], axis=-1)
                    row_idx = mx.arange(c, dtype=mx.int32)[:, None]
                    dz_z = dz_z.at[row_idx, ic].add(-pc_nonmax)
                    dz_raw = mx.where(active[:, None], dz_z * sech2, zero_f) if sech2 is not None else dz_z
                    dh_c = _scaled_head_bwd(head_bwd, hc, dz_raw, z_dt) * sc_t[:, None]
            else:
                if has_t_h:
                    assert t_h_2d is not None and t_fwd is not None
                    htc = _chain_chunk_input(t_h_2d[s0:s1], prev_deps)
                    zt_raw = t_fwd(htc)
                else:
                    assert t_logits_2d is not None
                    zt_raw = _chain_chunk_input(t_logits_2d[s0:s1], prev_deps)
                if zt_raw.shape != z_raw.shape:
                    raise ValueError(
                        f"teacher logits shape {zt_raw.shape} does not match student logits shape {z_raw.shape}"
                    )
                zt_dt = zt_raw.dtype
                can_metal = (
                    want_metal
                    and cfg_fkl_mx is not None
                    and z_raw.ndim == 2
                    and zt_raw.ndim == 2
                    and int(z_raw.shape[0]) == c
                    and int(z_raw.shape[1]) > 0
                    and z_dt in (mx.float32, mx.bfloat16, mx.float16)
                    and zt_dt in (mx.float32, mx.bfloat16, mx.float16)
                )
                if can_metal:
                    v_dim = int(z_raw.shape[1])
                    kern = _get_barron_fkl_dense_metal_kernel()
                    dz_raw, loss_tok, r_scale = kern(  # guard: allow-fp32
                        inputs=[z_raw, zt_raw, sc_c, cfg_fkl_mx],
                        template=[
                            ("T_X", z_dt),
                            ("T_Y", zt_dt),
                            ("USE_CAP", int(use_cap)),
                            ("IS_FP16", int(z_dt == mx.float16)),
                        ],
                        output_shapes=[(c, v_dim), (c,), (c,)],
                        output_dtypes=[z_dt, mx.float32, mx.float32],  # guard: allow-fp32
                        grid=(256, c, 1),
                        threadgroup=(256, 1, 1),
                    )
                    loss_sum = loss_sum + mx.sum(loss_tok * sc_c)
                    gh_c = head_bwd(hc, dz_raw, z_dt)
                    if z_dt == mx.float16:
                        gh_c = gh_c * r_scale[:, None]
                    dh_c = gh_c * sc_t[:, None]
                else:
                    z_f32 = mx.where(active[:, None], z_raw.astype(mx.float32), zero_f)  # guard: allow-fp32
                    if use_cap:
                        x_cap = z_f32 * inv_cap_f
                        t_c = mx.tanh(x_cap)
                        z_cap = t_c * cap_f
                        sech2 = _softcap_sech2_f32(x_cap, t_c)
                    else:
                        t_c = None
                        z_cap = z_f32
                        sech2 = None
                    z_s = z_cap * inv_t if inv_t != 1.0 else z_cap
                    zt_f32 = mx.where(active[:, None], zt_raw.astype(mx.float32), zero_f)  # guard: allow-fp32
                    zt_cap = _apply_softcap_f32(zt_f32, softcap) if use_cap else zt_f32
                    zt_s = zt_cap * inv_t if inv_t != 1.0 else zt_cap

                    loss_tok, dz_z = _barron_dense_fkl_chunk_f32(
                        z_s, zt_s, active, include_teacher_entropy=include_teacher_entropy
                    )
                    loss_sum = loss_sum + mx.sum(loss_tok * sc_c)
                    dz_raw = mx.where(active[:, None], dz_z * sech2, zero_f) if sech2 is not None else dz_z
                    dh_c = _scaled_head_bwd(head_bwd, hc, dz_raw, z_dt) * sc_t[:, None]

            dh_parts.append(dh_c)
            prev_deps = [loss_sum, dh_c]

        dh_full = mx.concatenate(dh_parts, axis=0).reshape(orig_shape)
        return loss_sum, dh_full

    @mx.custom_function
    def _kl_pair(h_in: mx.array) -> tuple[mx.array, mx.array]:
        return _loss_and_dh(h_in)

    @_kl_pair.vjp
    def _kl_pair_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[mx.array]:
        h_in = primals[0] if isinstance(primals, (tuple, list)) else primals
        ct_loss = cotangents[0]
        _, dh_f32 = outputs
        return ((dh_f32 * ct_loss.astype(mx.float32)).astype(h_in.dtype),)  # guard: allow-fp32

    loss, _ = _kl_pair(h)
    return loss


# ---------------------------------------------------------------------------
# 4. Single-Pass `@mx.custom_function` OnQ Dynamic KL Loss (arXiv:2610.29378)
# ---------------------------------------------------------------------------


def chunked_dynamic_kl_loss(
    head: Any,
    h: mx.array,
    h_teacher: mx.array,
    t_lse: mx.array,
    t_top_ids: mx.array,
    t_top_probs: mx.array,
    *,
    teacher_head: Any | None = None,
    bias: mx.array | None = None,
    teacher_bias: mx.array | None = None,
    softcap: float | None = None,
    valid_mask: mx.array | None = None,
    token_weights: mx.array | None = None,
    k_cand: int = 20,
    eps_t: float = 1e-8,
    mode: Literal["dynamic", "forward", "reverse"] = "dynamic",
    reduction: Literal["mean", "sum"] = "mean",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> mx.array:
    """Single-pass `@mx.custom_function` `OnQ` Candidate-Wise Dynamic KL (arXiv:2610.29378 Eq. 3).

    Requires a **frozen `head`** (differentiates strictly w.r.t. hidden states `h`; raises
    `ValueError` if `head` is a LoRA-wrapped adapter module).

    For each token in `chunk_size` slices:
      - Forms exact deduplicated candidate union `S_cand = topK_T U topK_S` (no host sync) and
        tail bucket `{bot} = V \\ S_cand` (safely omitted when `|S_cand| == V` or `V == 1`).
      - Computes exact teacher probabilities on student top-K via tiny `[c, k_s, D]` row dot
        product (`exp(z_t_on_s - t_lse)`, zero second full-vocab matmul!).
      - Applies teacher smoothing `p_bar_v = (p_v + eps_t) / (1 + |S| * eps_t)` (`eps_t=1e-8`)
        while keeping student `q_v` and `q_bot` unsmoothed in exact log-space.
      - Uses stop-gradient candidate-wise weight `alpha_v = sg(p_bar_v / (p_bar_v + q_v))`
        (or fixed `1.0`/`0.0` for `mode="forward"`/`"reverse"` ablations) with singularity-free
        analytical `q_bot` gradient chained via `mx.depends` (`O(1)` transient logit RAM in `M`).
    """
    if mode not in VALID_DYNAMIC_KL_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {VALID_DYNAMIC_KL_MODES}")

    cs = max(1, int(chunk_size))
    orig_shape = h.shape
    d_model = int(orig_shape[-1])
    h_flat_n = int(h.size) // d_model if d_model > 0 else 0
    if h_flat_n == 0:
        return mx.sum(h.astype(mx.float32)) * mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32

    spec, head_fwd, head_bwd, head_gather, b_f32 = _make_head_ops(head, bias=bias, reject_lora_head=True)
    if spec.old_to_perm_mx is not None:
        raise ValueError("PermutedTiedEmbedding is not supported in chunked_dynamic_kl_loss")

    if teacher_head is None and teacher_bias is None:
        t_fwd, t_gather, t_bias_f32 = head_fwd, head_gather, b_f32
    else:
        t_src = head if teacher_head is None else teacher_head
        t_spec, t_fwd, _, t_gather, t_bias_f32 = _make_head_ops(t_src, bias=teacher_bias)
        if t_spec.old_to_perm_mx is not None:
            raise ValueError("PermutedTiedEmbedding is not supported as teacher_head")

    ht_d = int(h_teacher.shape[-1])
    ht_2d = mx.stop_gradient(h_teacher.reshape(h_flat_n, ht_d))
    lse_t_1d = mx.stop_gradient(t_lse.reshape(h_flat_n).astype(mx.float32))  # guard: allow-fp32
    k_t = int(t_top_ids.shape[-1])
    t_ids_2d = mx.stop_gradient(t_top_ids.reshape(h_flat_n, k_t).astype(mx.int32))
    t_probs_2d = mx.stop_gradient(t_top_probs.reshape(h_flat_n, k_t).astype(mx.float32))  # guard: allow-fp32

    _, sc_1d = _resolve_weights_and_scale(
        h_flat_n,
        valid_mask=valid_mask,
        token_weights=token_weights,
        extra_valid=None,
        reduction=reduction,
    )
    use_cap = softcap is not None and float(softcap) > 0.0
    cap_f = float(softcap) if use_cap else 0.0
    inv_cap_f = (1.0 / cap_f) if use_cap else 1.0
    eps_f = float(eps_t)
    k_cand_req = max(1, int(k_cand))

    def _loss_and_dh(h_in: mx.array) -> tuple[mx.array, mx.array]:
        h_2d = h_in.reshape(h_flat_n, d_model)
        loss_sum = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
        dh_parts: list[mx.array] = []
        prev_deps: list[mx.array] | None = None

        for s0 in range(0, h_flat_n, cs):
            s1 = min(h_flat_n, s0 + cs)
            c = s1 - s0
            hc = _chain_chunk_input(h_2d[s0:s1], prev_deps)
            htc = _chain_chunk_input(ht_2d[s0:s1], prev_deps)
            sc_c = sc_1d[s0:s1]
            one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
            zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
            eps_mx = mx.array(eps_f, dtype=mx.float32)  # guard: allow-fp32
            tiny_f = mx.array(1e-30, dtype=mx.float32)  # guard: allow-fp32
            nan_f = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32
            active = sc_c != zero_f
            lse_tc = mx.where(active, lse_t_1d[s0:s1], zero_f)
            tid_c = mx.where(active[:, None], t_ids_2d[s0:s1], mx.zeros((c, k_t), dtype=mx.int32))
            tp_c = mx.where(active[:, None], t_probs_2d[s0:s1], zero_f)

            # 1. Student full-vocab logits & Barron Eq. (5) collapse-free log-softmax
            z_raw = head_fwd(hc)
            z_dt = z_raw.dtype
            v_dim = int(z_raw.shape[-1])
            if v_dim < 1:
                raise ValueError(f"chunked_dynamic_kl_loss requires vocab_size >= 1, got {v_dim}")
            z_f32 = mx.where(active[:, None], z_raw.astype(mx.float32), zero_f)  # guard: allow-fp32
            if use_cap:
                x_cap = z_f32 * inv_cap_f
                t_c = mx.tanh(x_cap)
                z_s = t_c * cap_f
                sech2 = _softcap_sech2_f32(x_cap, t_c)
            else:
                t_c = None
                z_s = z_f32
                sech2 = None
            i_max, z_max, _, _, s_other, lse_shift, log_q = _barron_log_softmax_f32(z_s)
            bad_s = mx.isnan(s_other[:, 0])

            # 2. Student top-k_s candidate IDs (handles v_dim == 1 safely without out-of-bounds argpartition)
            if v_dim == 1:
                k_s = 1
                s_ids = mx.zeros((c, 1), dtype=mx.int32)
            else:
                k_s = min(k_cand_req, v_dim - 1)
                if c > 1 and not _cpu_only_env() and should_use_hist11_topk_metal(c, v_dim, k_s):
                    s_ids = hist11_fp16bin_topk_f32_metal(z_s, k=k_s, stable_ties=True)
                else:
                    s_ids = mx.argpartition(z_s, kth=-k_s, axis=-1)[:, -k_s:].astype(mx.int32)

            # 3. Exact teacher probs on s_ids via tiny [c, k_s, D] dot product
            if t_gather is not None:
                wt_s = t_gather(s_ids.reshape(-1)).reshape(c, k_s, ht_d)
                z_t_on_s = mx.sum(wt_s * htc.astype(mx.float32)[:, None, :], axis=-1)  # guard: allow-fp32
                if t_bias_f32 is not None:
                    z_t_on_s = z_t_on_s + mx.take(t_bias_f32, s_ids, axis=0)
                if use_cap:
                    z_t_on_s = mx.tanh(z_t_on_s * inv_cap_f) * cap_f
            else:
                zt_full = _apply_softcap_f32(t_fwd(htc), softcap)
                z_t_on_s = mx.take_along_axis(zt_full, s_ids, axis=-1)
                wt_s = None
            p_on_s = mx.exp(mx.minimum(z_t_on_s - lse_tc[:, None], zero_f))

            # 4. Exact deduplicated union S_cand = t_top U s_top
            is_new_s = mx.all(s_ids[:, :, None] != tid_c[:, None, :], axis=-1).astype(mx.float32)  # guard: allow-fp32
            m_cand = mx.concatenate([mx.ones((c, k_t), dtype=mx.float32), is_new_s], axis=-1)  # guard: allow-fp32
            cand_ids = mx.concatenate([tid_c, s_ids], axis=-1)
            p_cand_raw = mx.concatenate([tp_c, p_on_s], axis=-1) * m_cand

            # 5. Exact unsmoothed Barron student log-probs on S_cand and exact log-space tail bucket {bot}
            log_q_cand = mx.take_along_axis(log_q, cand_ids, axis=-1)
            q_cand = mx.exp(log_q_cand) * m_cand

            card_cand = mx.sum(m_cand, axis=-1)
            has_tail = card_cand < float(v_dim)

            neg_big = mx.full(cand_ids.shape, -mx.inf, dtype=mx.float32)  # guard: allow-fp32
            z_tail = mx.put_along_axis(z_s, cand_ids, neg_big, axis=-1)
            lse_tail_raw = mx.logsumexp(z_tail, axis=-1)
            has_tail_fin = has_tail & mx.isfinite(lse_tail_raw) & (~bad_s)
            has_tail_f = has_tail_fin.astype(mx.float32)  # guard: allow-fp32
            lse_tail_safe = mx.where(has_tail_fin, lse_tail_raw, zero_f)
            log_q_bot = mx.where(has_tail_fin, (lse_tail_safe - z_max[:, 0]) - lse_shift[:, 0], zero_f)
            q_bot = mx.where(has_tail_fin, mx.exp(log_q_bot), zero_f)
            r_tail = mx.where(has_tail_fin[:, None], mx.exp(z_tail - lse_tail_safe[:, None]), zero_f)

            # 6. Teacher smoothing eps_t on S = S_cand U ({bot} if has_tail_fin else empty)
            p_bot_raw = mx.where(has_tail_fin, mx.maximum(zero_f, one_f - mx.sum(p_cand_raw, axis=-1)), zero_f)
            card_s = card_cand + has_tail_f
            norm_t = one_f + card_s * eps_mx

            p_bar_cand = ((p_cand_raw + eps_mx) / norm_t[:, None]) * m_cand
            p_bar_bot = mx.where(has_tail_fin, (p_bot_raw + eps_mx) / norm_t, zero_f)

            log_p_bar_cand = mx.log(mx.maximum(p_bar_cand, tiny_f)) * m_cand
            log_p_bar_bot = mx.where(has_tail_fin, mx.log(mx.maximum(p_bar_bot, tiny_f)), zero_f)

            # 7. Stop-gradient candidate-wise weight alpha_v = sg(p_bar / (p_bar + q))
            if mode == "dynamic":
                alpha_cand = mx.stop_gradient(
                    p_bar_cand / mx.maximum(p_bar_cand + q_cand, tiny_f)
                ) * m_cand
                alpha_bot = mx.stop_gradient(
                    mx.where(has_tail_fin, p_bar_bot / mx.maximum(p_bar_bot + q_bot, tiny_f), zero_f)
                )
            elif mode == "forward":
                alpha_cand = m_cand
                alpha_bot = has_tail_f
            else:
                alpha_cand = mx.zeros_like(m_cand)
                alpha_bot = mx.zeros((c,), dtype=mx.float32)  # guard: allow-fp32

            # 8. OnQ Eq. 3 Loss per token (zero {bot} terms cleanly and avoid 0 * inf = NaN on -inf student candidates)
            diff_cand = log_p_bar_cand - log_q_cand
            active_cand = m_cand > zero_f
            fwd_loss_cand = mx.where(active_cand & (alpha_cand > zero_f), alpha_cand * p_bar_cand * diff_cand, zero_f)
            rev_loss_cand = mx.where(
                active_cand & (q_cand > zero_f),
                (one_f - alpha_cand) * q_cand * diff_cand,
                zero_f,
            )
            loss_cand = mx.sum(fwd_loss_cand - rev_loss_cand, axis=-1)
            diff_bot = mx.where(has_tail_fin, log_p_bar_bot - log_q_bot, zero_f)
            fwd_loss_bot = mx.where(has_tail_fin & (alpha_bot > zero_f), alpha_bot * p_bar_bot * diff_bot, zero_f)
            rev_loss_bot = mx.where(
                has_tail_fin & (q_bot > zero_f),
                (one_f - alpha_bot) * q_bot * diff_bot,
                zero_f,
            )
            loss_bot = fwd_loss_bot - rev_loss_bot
            loss_tok = mx.where(active, mx.where(bad_s, nan_f, loss_cand + loss_bot), zero_f)
            loss_sum = loss_sum + mx.sum(loss_tok * sc_c)

            # 9. Exact singularity-free Barron analytical gradient d(loss_tok)/dz_s:
            #    c_v = q_v * dL/dq_v = -alpha_v * p_bar_v + (1 - alpha_v) * q_v * (log_q_v - log_p_bar_v + 1)
            #    g_bar = sum_{v in S} c_v
            rev_c_cand = mx.where(
                active_cand & (q_cand > zero_f),
                (one_f - alpha_cand) * q_cand * (-diff_cand + one_f),
                zero_f,
            )
            c_cand = m_cand * (-alpha_cand * p_bar_cand + rev_c_cand)
            rev_c_bot = mx.where(
                has_tail_fin & (q_bot > zero_f),
                (one_f - alpha_bot) * q_bot * (-diff_bot + one_f),
                zero_f,
            )
            c_bot = mx.where(has_tail_fin, -alpha_bot * p_bar_bot + rev_c_bot, zero_f)
            g_bar = mx.sum(c_cand, axis=-1) + c_bot

            coeff_cand = mx.where(
                active[:, None],
                _barron_onq_coeff_cand_f32(cand_ids, i_max, m_cand, c_cand, q_cand, s_other, c_bot, g_bar),
                zero_f,
            )
            coeff_bot = mx.where(active & has_tail_fin, c_bot - q_bot * g_bar, zero_f)

            if head_gather is not None:
                if sech2 is not None:
                    sech2_cand = mx.take_along_axis(sech2, cand_ids, axis=-1)
                    coeff_cand = mx.where(active[:, None], coeff_cand * sech2_cand, zero_f)
                    r_tail_unit = mx.where(active[:, None], r_tail * sech2, zero_f)
                else:
                    r_tail_unit = mx.where(active[:, None], r_tail, zero_f)

                w_t = head_gather(tid_c.reshape(-1)).reshape(c, k_t, d_model)
                if teacher_head is None and wt_s is not None:
                    w_s = wt_s
                else:
                    w_s = head_gather(s_ids.reshape(-1)).reshape(c, k_s, d_model)
                w_cand = mx.concatenate([w_t, w_s], axis=1)
                gh_cand = mx.sum(coeff_cand[:, :, None] * w_cand, axis=1)
                r_w = _scaled_head_bwd(head_bwd, hc, r_tail_unit, z_dt)
                gh_bot = coeff_bot[:, None] * r_w
                dh_c = (gh_cand + gh_bot) * sc_c[:, None]
            else:
                dz_z = mx.where(active[:, None], coeff_bot[:, None] * r_tail, zero_f)
                row_idx = mx.arange(c, dtype=mx.int32)[:, None]
                dz_z = dz_z.at[row_idx, cand_ids].add(coeff_cand)
                dz_raw = mx.where(active[:, None], dz_z * sech2, zero_f) if sech2 is not None else dz_z
                dh_c = _scaled_head_bwd(head_bwd, hc, dz_raw, z_dt) * sc_c[:, None]
            dh_c = mx.where((active & bad_s)[:, None], nan_f, dh_c)

            dh_parts.append(dh_c)
            prev_deps = [loss_sum, dh_c]

        dh_full = mx.concatenate(dh_parts, axis=0).reshape(orig_shape)
        return loss_sum, dh_full

    @mx.custom_function
    def _dynkl_pair(h_in: mx.array) -> tuple[mx.array, mx.array]:
        return _loss_and_dh(h_in)

    @_dynkl_pair.vjp
    def _dynkl_pair_vjp(primals: Any, cotangents: Any, outputs: Any) -> tuple[mx.array]:
        h_in = primals[0] if isinstance(primals, (tuple, list)) else primals
        ct_loss = cotangents[0]
        _, dh_f32 = outputs
        return ((dh_f32 * ct_loss.astype(mx.float32)).astype(h_in.dtype),)  # guard: allow-fp32

    loss, _ = _dynkl_pair(h)
    return loss


# ---------------------------------------------------------------------------
# 5. Streaming Calibration Helpers (Zero Full `[B*T, V]` Materialization)
# ---------------------------------------------------------------------------


def _barron_logits_entropies_f32(z_c: mx.array) -> mx.array:
    """Collapse-free argmax-excluded Shannon entropies `H(p_t)` for 2D FP32 logits `[C, V]`."""
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    neg_inf = mx.array(-mx.inf, dtype=mx.float32)  # guard: allow-fp32
    pos_inf = mx.array(mx.inf, dtype=mx.float32)  # guard: allow-fp32
    nan_f = mx.array(float("nan"), dtype=mx.float32)  # guard: allow-fp32

    v_dim = int(z_c.shape[-1])
    if v_dim == 0:
        return mx.full((int(z_c.shape[0]),), float("nan"), dtype=mx.float32)  # guard: allow-fp32
    has_nan = mx.any(mx.isnan(z_c), axis=-1)
    has_pos_inf = mx.any(z_c == pos_inf, axis=-1)
    i_max = mx.argmax(z_c, axis=-1).astype(mx.int32)
    z_max = mx.take_along_axis(z_c, i_max[:, None], axis=-1)
    z_max_fin = mx.isfinite(z_max)

    is_max = mx.arange(v_dim, dtype=mx.int32)[None, :] == i_max[:, None]
    other_fin = (~is_max) & mx.isfinite(z_c)
    has_other = mx.any(other_fin, axis=-1, keepdims=True)
    other_vals = mx.where(other_fin, z_c, neg_inf)
    om = mx.where(has_other, mx.max(other_vals, axis=-1, keepdims=True), zero_f)
    exp_rel = mx.where(
        other_fin,
        mx.exp(mx.where(other_fin, z_c - om, zero_f)),
        zero_f,
    )
    os_sum = mx.sum(exp_rel, axis=-1, keepdims=True)
    use_other = z_max_fin & has_other
    exp_om = mx.where(use_other, mx.exp(mx.where(use_other, om - z_max, zero_f)), zero_f)
    s_other = os_sum * exp_om
    nll_top1 = mx.log1p(s_other)
    shift_other = mx.where(other_fin & z_max_fin, z_c - z_max, zero_f)
    active_shift = (exp_rel > zero_f) & (exp_om > zero_f) & mx.isfinite(shift_other)
    weighted_shift = mx.where(active_shift, exp_rel * shift_other, zero_f)
    inv_z = one_f / (one_f + s_other)
    ent_fin = nll_top1[:, 0] - (exp_om[:, 0] * inv_z[:, 0]) * mx.sum(weighted_shift, axis=-1)
    return mx.where(
        has_nan | has_pos_inf,
        nan_f,
        mx.where(z_max_fin[:, 0], ent_fin, zero_f),
    )


def chunked_token_entropies(
    head: Any,
    h: mx.array,
    *,
    bias: mx.array | None = None,
    softcap: float | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> mx.array:
    """Compute exact per-token FP32 Shannon entropies `H(p_t)` in `chunk_size` slices (zero `[M, V]` retention)."""
    cs = max(1, int(chunk_size))
    lead_shape = h.shape[:-1]
    d_model = int(h.shape[-1])
    m_tot = int(h.size) // d_model if d_model > 0 else 0
    if m_tot == 0:
        return mx.zeros(lead_shape, dtype=mx.float32)  # guard: allow-fp32

    _, head_fwd, _, _, _ = _make_head_ops(head, bias=bias)
    h_2d = h.reshape(m_tot, d_model)
    ent_parts: list[mx.array] = []
    prev_deps: list[mx.array] | None = None

    for s0 in range(0, m_tot, cs):
        s1 = min(m_tot, s0 + cs)
        hc = _chain_chunk_input(h_2d[s0:s1], prev_deps)
        z_c = _apply_softcap_f32(head_fwd(hc), softcap)
        ent_c = _barron_logits_entropies_f32(z_c)
        ent_parts.append(ent_c)
        prev_deps = [ent_c]

    return mx.concatenate(ent_parts, axis=0).reshape(lead_shape)


def _barron_hutchinson_score_v_f32(z_c: mx.array, eps_c: mx.array) -> mx.array:
    """Zero-argmax, single-exp Max-Set Barron Fisher score `v = sqrt(p)*eps - p*sum(sqrt(p)*eps)`.

    Expects Rademacher probes `eps_c in {-1.0, +1.0}`. Avoids MLX CPU's slow `mx.argmax` and
    eliminates FP32 high-margin cancellation across arbitrary tied-argmax multiplicities `K >= 1`.
    """
    zero_f = mx.array(0.0, dtype=mx.float32)  # guard: allow-fp32
    one_f = mx.array(1.0, dtype=mx.float32)  # guard: allow-fp32
    z_max = mx.max(z_c, axis=-1, keepdims=True)
    z_max_fin = mx.isfinite(z_max)
    z_max_safe = mx.where(z_max_fin, z_max, zero_f)
    eq_max = (z_c == z_max) & z_max_fin

    exp_r = mx.where(eq_max, zero_f, mx.exp(z_c - z_max_safe))
    s_r = mx.sum(exp_r, axis=-1, keepdims=True)
    eq_f = eq_max.astype(mx.float32)  # guard: allow-fp32
    k_m = mx.sum(eq_f, axis=-1, keepdims=True)
    inv_d = mx.where(z_max_fin, one_f / mx.maximum(k_m + s_r, one_f), zero_f)

    p_r = exp_r * inv_d
    sp_r = mx.sqrt(p_r) * eps_c
    s_r_eps = mx.sum(sp_r, axis=-1, keepdims=True)
    e_m = mx.sum(eq_f * eps_c, axis=-1, keepdims=True)
    sqrt_pm = mx.sqrt(inv_d)

    v_r = sp_r - p_r * (sqrt_pm * e_m + s_r_eps)
    vm_pos = sqrt_pm * (((k_m - e_m) + s_r) * inv_d) - inv_d * s_r_eps
    vm_neg = sqrt_pm * (((-k_m - e_m) - s_r) * inv_d) - inv_d * s_r_eps
    v_m = mx.where(eps_c > zero_f, vm_pos, vm_neg)
    return mx.where(eq_max, v_m, v_r)


def chunked_hutchinson_head_grad(
    head: Any,
    h_2d: mx.array,
    *,
    inv_scale: float = 1.0,
    bias: mx.array | None = None,
    softcap: float | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> mx.array:
    """Compute unbiased FP32 Rademacher Hutchinson head gradients `g_h` in `chunk_size` slices.

    Eliminates `[M, V]` materialization of logits `z`, probabilities `p`, Rademacher probes `eps`,
    and Fisher score vectors `v = (sqrt(p)*eps - p*sum(sqrt(p)*eps)) * inv_scale` in
    `mixed_bit_calibrator.calibrate_qwen3_hutchinson_kkt`.
    """
    cs = max(1, int(chunk_size))
    m_tot, d_model = int(h_2d.shape[0]), int(h_2d.shape[1])
    if m_tot == 0:
        return mx.zeros((0, d_model), dtype=mx.float32)  # guard: allow-fp32

    _, head_fwd, head_bwd, _, _ = _make_head_ops(head, bias=bias)
    use_cap = softcap is not None and float(softcap) > 0.0
    cap_f = float(softcap) if use_cap else 0.0
    inv_cap_f = (1.0 / cap_f) if use_cap else 1.0
    scale_f = float(inv_scale)

    g_parts: list[mx.array] = []
    prev_deps: list[mx.array] | None = None
    for s0 in range(0, m_tot, cs):
        s1 = min(m_tot, s0 + cs)
        hc = _chain_chunk_input(h_2d[s0:s1], prev_deps)
        z_raw = head_fwd(hc)
        z_dt = z_raw.dtype
        z_f32 = z_raw.astype(mx.float32)  # guard: allow-fp32
        if use_cap:
            t_c = mx.tanh(z_f32 * inv_cap_f)
            z_c = t_c * cap_f
        else:
            t_c = None
            z_c = z_f32

        eps_c = (mx.random.randint(0, 2, shape=z_c.shape) * 2 - 1).astype(mx.float32)  # guard: allow-fp32
        v_c = _barron_hutchinson_score_v_f32(z_c, eps_c)
        if t_c is not None:
            v_c = v_c * (mx.array(1.0, dtype=mx.float32) - t_c * t_c)  # guard: allow-fp32
        g_c = (head_bwd(hc, v_c, z_dt) * scale_f).astype(mx.float32)  # guard: allow-fp32
        g_parts.append(g_c)
        prev_deps = [g_c]

    return mx.concatenate(g_parts, axis=0)


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "VALID_DYNAMIC_KL_MODES",
    "VALID_HEAD_PRECISIONS",
    "barron_cross_entropy_f32",
    "chunked_ce_loss",
    "chunked_dynamic_kl_loss",
    "chunked_forward_kl_loss",
    "chunked_hutchinson_head_grad",
    "chunked_token_entropies",
    "is_sliceable_lm_head",
    "project_candidate_head_rows",
]
