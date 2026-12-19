"""Bare-Metal Metal 4 + `MXFP4` + Hydragen v2 + SWA-128 `FastGptOssModel`.

Provides:
  - `GptOssConfig`: parsed model geometry cleanly supporting both full `openai/gpt-oss-20b`
    (`H=2880, D_ff=2880, n_q=64, n_kv=8, hd=64, swa=128, E=32`) and compact synthetic
    test shapes.
  - Pure CPU/NumPy helpers (`make_yarn_rope_np`, `infer_affine_quant_spec`,
    `pack_gpt_oss_layer_tensors`, `prune_lm_head_tensors`) testable without GPU contention.
  - `FastGptOssModel`: streamed per-shard safetensors loading (`mx.clear_cache()` per shard),
    retained cold `lm_head` fallback (`_cold_lm_head` + `compute_full_logits_1d`),
    Apple10 (`M5 NAX`) `n_tok >= 2` `mx.gather_qmm(..., lhs_indices=..., sorted_indices=True)`
    and `mx.fast.scaled_dot_product_attention(..., sinks=...)` routing, Apple9 Metal 4
    `Hot-MPP / Cold-QMV` + `swa128_prefill_mma` fast paths, and `append_batch_suffixes`
    for zero-recompute two-phase batched budgeted reasoning.
"""

from __future__ import annotations

import contextlib
import gc
import glob
import json
import math
import os
import platform
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import warnings

import numpy as np

from .kernels import (
    MOE_NAX_BM64_MIN_TOKENS,
    MOE_NAX_MIN_TOKENS,
    KernelSpec,
    build_kernels,
    hydragen_num_splits,
    max_cold_tiles,
    max_hot_tiles,
    max_nax_tiles,
    max_total_moe_tiles,
)
from .tokenizer import FULL_VOCAB_SIZE, O200kVocabRemapper


_DEFER_SEAL_CLEAR_CACHE_MIN_BYTES: int = 64 * 1024 * 1024


def _unmap_sparse_trailing_pages(
    planes: Sequence[Any],
    keep_tokens: int,
    *,
    deferred_fence: bool = False,
) -> int:
    """Unmap and release any sparse pages at token offsets strictly beyond `keep_tokens` across all slots."""
    from fast_shared.sparse_kv import unmap_sparse_trailing_pages

    return unmap_sparse_trailing_pages(planes, keep_tokens, deferred_fence=deferred_fence)


def _parse_ver_tuple(ver_str: str) -> tuple[int, ...]:
    out: list[int] = []
    for tok in str(ver_str).split("."):
        m = re.match(r"(\d+)", tok)
        if not m:
            break
        out.append(int(m.group(1)))
    return tuple(out)


def _detect_m5_nax_moe(mx: Any) -> bool:
    """Return True on Apple10 (M5+) + macOS >= 26.2 + MLX >= 0.31.2 with NAX MoE/segmented_mm support."""
    if os.environ.get("MLX_METAL_NO_NAX") == "1":
        return False
    if not hasattr(mx, "segmented_mm"):
        return False
    try:
        dev = mx.device_info()
    except Exception:
        return False
    dev_name = str(dev.get("device_name", "")).lower()
    arch = str(dev.get("architecture", "")).lower()
    is_m5 = ("m5" in dev_name) or ("apple10" in arch) or ("g17" in arch)
    if not is_m5:
        return False
    mac_ver = _parse_ver_tuple(platform.mac_ver()[0])
    if mac_ver and mac_ver < (26, 2):
        return False
    mlx_ver = _parse_ver_tuple(getattr(mx, "__version__", "0.0.0"))
    return mlx_ver >= (0, 31, 2)


def _f32_to_u32(val: float) -> int:
    return int(np.array([val], dtype=np.float32).view(np.uint32)[0])


def _scan_shard_headers(
    shards: Sequence[str],
) -> tuple[dict[str, str], dict[str, tuple[str, tuple[int, ...]]]]:
    """Read ONLY binary safetensors JSON headers (0 tensor bytes read).

    Returns ``(key_to_shard, key_meta)`` where ``key_meta[k] = (dtype_str, shape_tuple)``.
    """
    key_to_shard: dict[str, str] = {}
    key_meta: dict[str, tuple[str, tuple[int, ...]]] = {}
    for sp in shards:
        with open(sp, "rb") as fp:
            hdr_raw = fp.read(8)
            if len(hdr_raw) != 8:
                raise ValueError(f"Truncated safetensors header in {sp}")
            hdr_len = struct.unpack("<Q", hdr_raw)[0]
            if hdr_len <= 0 or hdr_len > (64 << 20):
                raise ValueError(f"Invalid safetensors header length {hdr_len} in {sp}")
            hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
            if not isinstance(hdr, dict):
                raise ValueError(f"Invalid safetensors JSON header in {sp}")
            for k, entry in hdr.items():
                if k == "__metadata__" or not isinstance(entry, dict):
                    continue
                ks = str(k)
                key_to_shard[ks] = sp
                dtype_s = str(entry.get("dtype", ""))
                shape_t = tuple(int(d) for d in (entry.get("shape") or ()))
                key_meta[ks] = (dtype_s, shape_t)
    return key_to_shard, key_meta


def validate_omx_xort_metadata(
    raw_config: dict[str, Any],
    *,
    num_layers: int,
    num_experts: int,
) -> dict[str, Any] | None:
    """Fail-closed validation for ``config.json['omx_xort']`` (``omx_xort_v1`` ABI)."""
    from fast_shared.moe_xort_mixed_metal import (
        validate_omx_xort_metadata as _shared_validate_omx_xort_metadata,
    )

    return _shared_validate_omx_xort_metadata(
        raw_config,
        num_layers=num_layers,
        num_experts=num_experts,
        default_act="clamped_swiglu",
    )


def _peek_all_checkpoint_keys(model_dir: Path, shards: Sequence[str]) -> set[str] | None:
    """Inspect expected tensor keys from `model.safetensors.index.json` or binary headers (0 tensor bytes read)."""
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        try:
            data = json.loads(idx_file.read_text(encoding="utf-8"))
            wm = data.get("weight_map")
            if isinstance(wm, dict) and wm:
                return set(str(k) for k in wm.keys())
        except Exception:
            pass

    keys: set[str] = set()
    try:
        for sp in shards:
            with open(sp, "rb") as fp:
                hdr_raw = fp.read(8)
                if len(hdr_raw) != 8:
                    return None
                hdr_len = struct.unpack("<Q", hdr_raw)[0]
                if hdr_len <= 0 or hdr_len > (64 << 20):
                    return None
                hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
                if not isinstance(hdr, dict):
                    return None
                for k in hdr.keys():
                    if k != "__metadata__":
                        keys.add(str(k))
        return keys if keys else None
    except Exception:
        return None


def make_yarn_rope_np(
    dims: int = 64,
    base: float = 150000.0,
    factor: float = 32.0,
    orig_ctx: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Compute YaRN inverse frequencies (`float32[dims//2]`) and attention mscale on CPU."""
    from fast_shared.rope_q064 import build_yarn_freqs_f64

    freqs_f64, _, mscale = build_yarn_freqs_f64(
        dims=dims,
        base=base,
        factor=factor,
        orig_ctx=orig_ctx,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
    )
    return freqs_f64.astype(np.float32), float(mscale)


def make_yarn_rope_q064_np(
    dims: int = 64,
    base: float = 150000.0,
    factor: float = 32.0,
    orig_ctx: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute YaRN `(freqs_f32[dims//2], w_u32[dims], mscale)` with exact Decimal Q0.64 steps."""
    from fast_shared.rope_q064 import build_yarn_rope_q064_table

    freqs_f64, _, w_u32, mscale = build_yarn_rope_q064_table(
        dims=dims,
        base=base,
        factor=factor,
        orig_ctx=orig_ctx,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
        exact_decimal=True,
    )
    return freqs_f64.astype(np.float32), w_u32, float(mscale)


def make_yarn_rope(
    dims: int = 64,
    base: float = 150000.0,
    factor: float = 32.0,
    orig_ctx: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[Any, float]:
    """Return `(mx.array[dims//2] float32, mscale)` YaRN RoPE schedule."""
    import mlx.core as mx

    freqs_np, mscale = make_yarn_rope_np(
        dims=dims,
        base=base,
        factor=factor,
        orig_ctx=orig_ctx,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
    )
    return mx.array(freqs_np, dtype=mx.float32), mscale


def make_yarn_rope_q064(
    dims: int = 64,
    base: float = 150000.0,
    factor: float = 32.0,
    orig_ctx: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[Any, Any, float]:
    """Return `(freqs_f32_mx, w_u32_mx, mscale)` YaRN RoPE schedule with Q0.64 phase steps."""
    import mlx.core as mx

    freqs_np, w_u32_np, mscale = make_yarn_rope_q064_np(
        dims=dims,
        base=base,
        factor=factor,
        orig_ctx=orig_ctx,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
    )
    return mx.array(freqs_np, dtype=mx.float32), mx.array(w_u32_np, dtype=mx.uint32), mscale


@dataclass(frozen=True)
class GptOssConfig:
    """Parsed `openai/gpt-oss-20b` configuration with derived projection sizes."""

    hidden_size: int = 2880
    intermediate_size: int = 2880
    num_hidden_layers: int = 24
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 64
    sliding_window: int = 128
    rms_norm_eps: float = 1e-5
    vocab_size: int = FULL_VOCAB_SIZE
    num_local_experts: int = 32
    num_experts_per_tok: int = 4
    swiglu_limit: float = 7.0
    swiglu_alpha: float = 1.702
    rope_theta: float = 150000.0
    rope_factor: float = 32.0
    rope_orig_ctx: int = 4096
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    layer_types: tuple[str, ...] = ()

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def qkv_dim(self) -> int:
        return self.q_dim + 2 * self.kv_dim

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GptOssConfig":
        n_layers = int(raw.get("num_hidden_layers", 24))
        default_types = tuple(
            "sliding_attention" if (i % 2 == 0) else "full_attention"
            for i in range(n_layers)
        )
        rs = raw.get("rope_scaling") or {}
        return cls(
            hidden_size=int(raw.get("hidden_size", 2880)),
            intermediate_size=int(raw.get("intermediate_size", raw.get("hidden_size", 2880))),
            num_hidden_layers=n_layers,
            num_attention_heads=int(raw.get("num_attention_heads", 64)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim", 64)),
            sliding_window=int(raw.get("sliding_window", 128)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            vocab_size=int(raw.get("vocab_size", FULL_VOCAB_SIZE)),
            num_local_experts=int(raw.get("num_local_experts", 32)),
            num_experts_per_tok=int(raw.get("num_experts_per_tok", 4)),
            swiglu_limit=float(raw.get("swiglu_limit", 7.0)),
            swiglu_alpha=float(raw.get("swiglu_alpha", 1.702)),
            rope_theta=float(raw.get("rope_theta", 150000.0)),
            rope_factor=float(rs.get("factor", 32.0)),
            rope_orig_ctx=int(rs.get("original_max_position_embeddings", 4096)),
            rope_beta_fast=float(rs.get("beta_fast", 32.0)),
            rope_beta_slow=float(rs.get("beta_slow", 1.0)),
            layer_types=tuple(raw.get("layer_types") or default_types),
        )

    def to_kernel_spec(
        self,
        *,
        moe_hot_threshold: int = 4,
        uniform_xort_l12: bool = False,
        uniform_xort3_l12: bool = False,
        mixed_xort32_l12: bool = False,
    ) -> KernelSpec:
        return KernelSpec(
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            num_local_experts=self.num_local_experts,
            sliding_window=self.sliding_window,
            swiglu_limit=self.swiglu_limit,
            swiglu_alpha=self.swiglu_alpha,
            moe_hot_threshold=int(moe_hot_threshold),
            uniform_xort_l12=uniform_xort_l12,
            uniform_xort3_l12=uniform_xort3_l12,
            mixed_xort32_l12=mixed_xort32_l12,
        )


def infer_affine_quant_spec(
    weight_shape: tuple[int, ...],
    scales_shape: tuple[int, ...] | None,
    in_features: int,
) -> tuple[bool, int, int]:
    """Infer `(is_quantized, bits, group_size)` purely from tensor shapes."""
    if scales_shape is None:
        return False, 16, 0
    w_cols = int(weight_shape[-1])
    s_cols = int(scales_shape[-1])
    if w_cols <= 0 or s_cols <= 0:
        raise ValueError(f"Invalid quantized tensor shapes: weight={weight_shape}, scales={scales_shape}")
    if in_features % w_cols != 0:
        raise ValueError(f"in_features={in_features} not divisible by weight_cols={w_cols}")
    elems_per_u32 = in_features // w_cols
    if 32 % elems_per_u32 != 0:
        raise ValueError(f"Invalid packed elements per uint32: {elems_per_u32}")
    bits = 32 // elems_per_u32
    if in_features % s_cols != 0:
        raise ValueError(f"in_features={in_features} not divisible by scales_cols={s_cols}")
    group_size = in_features // s_cols
    return True, bits, group_size


def _concat_arrays(arrays: list[Any], axis: int, dtype: Any | None = None) -> Any:
    if isinstance(arrays[0], np.ndarray):
        out = np.concatenate(arrays, axis=axis)
        return out.astype(dtype) if dtype is not None else out
    import mlx.core as mx

    out = mx.concatenate(arrays, axis=axis)
    return out.astype(dtype) if dtype is not None else out


def _as_dtype(arr: Any, dtype: Any) -> Any:
    if isinstance(arr, np.ndarray):
        return arr.astype(dtype)
    return arr.astype(dtype)


def _gather_rows(arr: Any, idx: np.ndarray) -> Any:
    if isinstance(arr, np.ndarray):
        return arr[idx]
    import mlx.core as mx

    return arr[mx.array(idx, dtype=mx.int32)]


def _check_quantized_router_guard(
    router_name: str,
    *,
    bits: int,
    allow_quantized_router: bool = True,
    stacklevel: int = 3,
) -> None:
    """Emit explicit warning or fail fast when quantized `mlp.router` weights are loaded (`dead-ends-registry.md:L39`)."""
    env_allow = os.environ.get("FAST_SILICON_ALLOW_QUANTIZED_ROUTER", "0") == "1"
    env_strict = os.environ.get("FAST_SILICON_STRICT_ROUTER_DTYPE", "0") == "1"
    msg = (
        f"Quantized MoE router detected at '{router_name}' ({bits}-bit); "
        "quantized routers degrade KL up to 1.31x via the 3 dB/bit router tie-cliff "
        "(dead-ends-registry.md:L39). Keep mlp.router weights in >= BF16/FP16/FP32, "
        "or pass allow_quantized_router=True / set FAST_SILICON_ALLOW_QUANTIZED_ROUTER=1."
    )
    if not allow_quantized_router:
        raise ValueError(msg)
    if env_strict and not env_allow:
        raise ValueError(msg)
    if not env_allow:
        warnings.warn(msg, UserWarning, stacklevel=stacklevel)


def pack_gpt_oss_layer_tensors(
    weights: dict[str, Any],
    layer_idx: int,
    layer_type: str,
    hidden_size: int,
    q_dim: int,
    *,
    f16_dtype: Any = np.float16,
    f32_dtype: Any = np.float32,
    bf16_dtype: Any | None = None,
    allow_quantized_router: bool = True,
    omx_xort_meta: dict[str, Any] | None = None,
    num_local_experts: int | None = None,
    intermediate_size: int | None = None,
    swiglu_limit: float = 7.0,
    swiglu_alpha: float = 1.702,
) -> dict[str, Any]:
    """Pack QKV projections and Expert Gate+Up projections for a single layer.

    Supports both legacy MXFP4 checkpoints and unified ``omx_xort_v1`` (``uniform-xort`` /
    ``omx-xort``) checkpoints produced by ``fast_gpt_oss.packager``.
    Works identically on both NumPy arrays (for zero-GPU CPU tests) and MLX arrays.
    """
    p = f"model.layers.{layer_idx}."
    q_w = weights[p + "self_attn.q_proj.weight"]
    k_w = weights[p + "self_attn.k_proj.weight"]
    v_w = weights[p + "self_attn.v_proj.weight"]
    q_s = weights.get(p + "self_attn.q_proj.scales")
    qkv_quant, qkv_bits, qkv_gs = infer_affine_quant_spec(
        tuple(q_w.shape),
        tuple(q_s.shape) if q_s is not None else None,
        hidden_size,
    )
    qkv_w = _concat_arrays([q_w, k_w, v_w], axis=0)
    if qkv_quant:
        qkv_s = _concat_arrays(
            [
                weights[p + "self_attn.q_proj.scales"],
                weights[p + "self_attn.k_proj.scales"],
                weights[p + "self_attn.v_proj.scales"],
            ],
            axis=0,
            dtype=f16_dtype,
        )
        qkv_b = _concat_arrays(
            [
                weights[p + "self_attn.q_proj.biases"],
                weights[p + "self_attn.k_proj.biases"],
                weights[p + "self_attn.v_proj.biases"],
            ],
            axis=0,
            dtype=f16_dtype,
        )
    else:
        qkv_w = _as_dtype(qkv_w, f16_dtype)
        qkv_s = None
        qkv_b = None
    qkv_bias = _concat_arrays(
        [
            weights[p + "self_attn.q_proj.bias"],
            weights[p + "self_attn.k_proj.bias"],
            weights[p + "self_attn.v_proj.bias"],
        ],
        axis=0,
        dtype=f16_dtype,
    )

    o_w = weights[p + "self_attn.o_proj.weight"]
    o_s_raw = weights.get(p + "self_attn.o_proj.scales")
    o_quant, o_bits, o_gs = infer_affine_quant_spec(
        tuple(o_w.shape),
        tuple(o_s_raw.shape) if o_s_raw is not None else None,
        q_dim,
    )

    r_w = weights[p + "mlp.router.weight"]
    r_s_raw = weights.get(p + "mlp.router.scales")
    r_quant, r_bits, r_gs = infer_affine_quant_spec(
        tuple(r_w.shape),
        tuple(r_s_raw.shape) if r_s_raw is not None else None,
        hidden_size,
    )
    if r_quant:
        _check_quantized_router_guard(
            f"{p}mlp.router",
            bits=r_bits,
            allow_quantized_router=allow_quantized_router,
            stacklevel=3,
        )

    exp = p + "mlp.experts."
    has_omx_keys = any(
        k in weights
        for k in (
            exp + "gate_up_proj.xort_packed",
            exp + "gate_up_proj.hot_weight",
            exp + "down_proj.xort_packed",
            exp + "down_proj.hot_weight",
        )
    )
    is_omx_layer = (omx_xort_meta is not None) or has_omx_keys

    omx_moe: Any | None = None
    gu_w: Any | None = None
    gu_s: Any | None = None
    gu_bias: Any | None = None
    dn_w: Any | None = None
    dn_s: Any | None = None
    dn_bias: Any | None = None

    if is_omx_layer:
        if omx_xort_meta is None:
            raise ValueError(
                f"Layer {layer_idx} contains oMX-XORT expert tensors without config.json['omx_xort'] metadata"
            )
        from fast_shared.moe_xort_mixed_metal import OmxXortMoEWeights

        n_hot = int(omx_xort_meta["n_hot_per_layer"][layer_idx])
        hot_format = str(omx_xort_meta["hot_format"])
        cold_codec = str(omx_xort_meta.get("cold_codec", "xort_g128"))
        use_fwht = bool(omx_xort_meta.get("use_fwht", cold_codec != "xort_g128"))
        xort_l = int(omx_xort_meta["xort_L"])
        gu_layout = str(omx_xort_meta["gu_layout"])
        act = str(omx_xort_meta["act"])

        gu_w_hot = weights.get(exp + "gate_up_proj.hot_weight")
        gu_s_hot = weights.get(exp + "gate_up_proj.hot_scales")
        gu_b_hot = weights.get(exp + "gate_up_proj.hot_biases")
        dn_w_hot = weights.get(exp + "down_proj.hot_weight")
        dn_s_hot = weights.get(exp + "down_proj.hot_scales")
        dn_b_hot = weights.get(exp + "down_proj.hot_biases")

        gu_xp = weights.get(exp + "gate_up_proj.xort_packed")
        gu_xm = weights.get(exp + "gate_up_proj.xort_meta")
        dn_xp = weights.get(exp + "down_proj.xort_packed")
        dn_xm = weights.get(exp + "down_proj.xort_meta")

        eff_n_experts = (
            int(num_local_experts)
            if num_local_experts is not None
            else int(r_w.shape[0])
        )
        e_cold = eff_n_experts - n_hot
        if n_hot > 0:
            if gu_w_hot is None or gu_s_hot is None or dn_w_hot is None or dn_s_hot is None:
                raise ValueError(
                    f"Layer {layer_idx} expects n_hot={n_hot} ({hot_format}) hot expert tensors"
                )
            if hot_format == "affine_q4_g64" and (gu_b_hot is None or dn_b_hot is None):
                raise ValueError(
                    f"Layer {layer_idx} hot_format='affine_q4_g64' requires hot_biases tensors"
                )
            if int(gu_w_hot.shape[0]) != n_hot or int(dn_w_hot.shape[0]) != n_hot:
                raise ValueError(
                    f"Layer {layer_idx} hot expert count mismatch: expected n_hot={n_hot}, "
                    f"got gu={gu_w_hot.shape[0]}, dn={dn_w_hot.shape[0]}"
                )
        if e_cold > 0:
            if gu_xp is None or gu_xm is None or dn_xp is None or dn_xm is None:
                raise ValueError(
                    f"Layer {layer_idx} expects e_cold={e_cold} xort_packed/xort_meta tensors"
                )
            if int(gu_xp.shape[0]) != e_cold or int(dn_xp.shape[0]) != e_cold:
                raise ValueError(
                    f"Layer {layer_idx} cold XORT expert count mismatch: expected e_cold={e_cold}, "
                    f"got gu={gu_xp.shape[0]}, dn={dn_xp.shape[0]}"
                )

        if gu_xp is not None:
            gu_n_dim = int(gu_xp.shape[1])
        elif gu_w_hot is not None:
            gu_n_dim = int(gu_w_hot.shape[1])
        else:
            raise ValueError(f"Layer {layer_idx} has neither hot nor cold gate_up expert weights")
        if gu_n_dim <= 0 or gu_n_dim % 2 != 0:
            raise ValueError(f"Layer {layer_idx} invalid gate_up out_dim={gu_n_dim}")
        eff_interm = gu_n_dim // 2
        if intermediate_size is not None and int(intermediate_size) != eff_interm:
            raise ValueError(
                f"Layer {layer_idx} intermediate_size mismatch: config={intermediate_size}, tensor={eff_interm}"
            )

        gu_bias_raw = weights.get(exp + "gate_up_proj.bias")
        dn_bias_raw = weights.get(exp + "down_proj.bias")
        bias_dt = bf16_dtype if bf16_dtype is not None else f16_dtype
        gu_bias = _as_dtype(gu_bias_raw, bias_dt) if gu_bias_raw is not None else None
        dn_bias = _as_dtype(dn_bias_raw, bias_dt) if dn_bias_raw is not None else None

        omx_moe = OmxXortMoEWeights(
            k_dim=int(hidden_size),
            interm_dim=int(eff_interm),
            num_experts=int(eff_n_experts),
            n_hot=int(n_hot),
            hot_format=hot_format,
            L=int(xort_l),
            act=act,
            gu_layout=gu_layout,
            swiglu_limit=float(swiglu_limit),
            swiglu_alpha=float(swiglu_alpha),
            gu_w_hot=gu_w_hot,
            gu_s_hot=gu_s_hot,
            gu_b_hot=gu_b_hot,
            gu_xort_packed=gu_xp,
            gu_xort_meta=gu_xm,
            dn_w_hot=dn_w_hot,
            dn_s_hot=dn_s_hot,
            dn_b_hot=dn_b_hot,
            dn_xort_packed=dn_xp,
            dn_xort_meta=dn_xm,
            gu_bias=gu_bias,
            dn_bias=dn_bias,
            cold_codec=cold_codec,
            use_fwht=use_fwht,
        )
    else:
        gu_w = _concat_arrays(
            [
                weights[exp + "gate_proj.weight"],
                weights[exp + "up_proj.weight"],
            ],
            axis=1,
        )
        gu_s = _concat_arrays(
            [
                weights[exp + "gate_proj.scales"],
                weights[exp + "up_proj.scales"],
            ],
            axis=1,
        )
        gu_bias = _concat_arrays(
            [
                weights[exp + "gate_proj.bias"],
                weights[exp + "up_proj.bias"],
            ],
            axis=1,
            dtype=f16_dtype,
        )
        dn_w = weights[exp + "down_proj.weight"]
        dn_s = weights[exp + "down_proj.scales"]
        dn_bias = _as_dtype(weights[exp + "down_proj.bias"], f16_dtype)

    in_ln_w = weights[p + "input_layernorm.weight"]
    pa_ln_w = weights[p + "post_attention_layernorm.weight"]
    if bf16_dtype is not None:
        in_ln_w = _as_dtype(in_ln_w, bf16_dtype)
        pa_ln_w = _as_dtype(pa_ln_w, bf16_dtype)

    r_w_packed = r_w
    if not r_quant:
        if bf16_dtype is not None and r_w.dtype == bf16_dtype:
            r_w_packed = r_w
        elif r_w.dtype in (f16_dtype, f32_dtype):
            r_w_packed = r_w
        else:
            r_w_packed = _as_dtype(r_w, bf16_dtype if bf16_dtype is not None else f16_dtype)

    return {
        "is_full": (layer_type == "full_attention"),
        "in_ln": in_ln_w,
        "pa_ln": pa_ln_w,
        "sinks_f32": _as_dtype(weights[p + "self_attn.sinks"], f32_dtype),
        "sinks_f16": _as_dtype(weights[p + "self_attn.sinks"], f16_dtype),
        "qkv_w": qkv_w,
        "qkv_s": qkv_s,
        "qkv_b": qkv_b,
        "qkv_bias": qkv_bias,
        "qkv_quant": qkv_quant,
        "qkv_bits": qkv_bits,
        "qkv_gs": qkv_gs,
        "o_w": o_w if o_quant else _as_dtype(o_w, f16_dtype),
        "o_s": _as_dtype(o_s_raw, f16_dtype) if o_quant else None,
        "o_b": _as_dtype(weights[p + "self_attn.o_proj.biases"], f16_dtype) if o_quant else None,
        "o_bias": _as_dtype(weights[p + "self_attn.o_proj.bias"], f16_dtype),
        "o_quant": o_quant,
        "o_bits": o_bits,
        "o_gs": o_gs,
        "r_w": r_w_packed,
        "r_s": _as_dtype(r_s_raw, f16_dtype) if r_quant else None,
        "r_b": _as_dtype(weights[p + "mlp.router.biases"], f16_dtype) if r_quant else None,
        "r_bias": _as_dtype(weights[p + "mlp.router.bias"], f16_dtype),
        "r_bias_f32": _as_dtype(weights[p + "mlp.router.bias"], f32_dtype),
        "r_quant": r_quant,
        "r_bits": r_bits,
        "r_gs": r_gs,
        "_r_quant_checked": bool(r_quant),
        "omx_moe": omx_moe,
        "gu_w": gu_w,
        "gu_s": gu_s,
        "gu_bias": gu_bias,
        "dn_w": dn_w,
        "dn_s": dn_s,
        "dn_bias": dn_bias,
    }


def prune_lm_head_tensors(
    lm_w: Any,
    lm_s: Any | None,
    lm_b: Any | None,
    kept_ids: np.ndarray | None,
) -> tuple[Any, Any | None, Any | None, np.ndarray, np.ndarray]:
    """Slice `lm_head` weights/scales/biases to `kept_ids` (no-op if `kept_ids is None`)."""
    full_v = int(lm_w.shape[0])
    if kept_ids is None or len(kept_ids) >= full_v:
        full_map = np.arange(full_v, dtype=np.int32)
        return lm_w, lm_s, lm_b, full_map, full_map

    kept = np.asarray(kept_ids, dtype=np.int32)
    pw = _gather_rows(lm_w, kept)
    ps = _gather_rows(lm_s, kept) if lm_s is not None else None
    pb = _gather_rows(lm_b, kept) if lm_b is not None else None
    o2n = np.full(full_v, -1, dtype=np.int32)
    o2n[kept] = np.arange(len(kept), dtype=np.int32)
    return pw, ps, pb, kept, o2n


_COMPILED_SWIGLU_CACHE: dict[tuple[float, float], Any] = {}
_COMPILED_ROUTE_CACHE: dict[int, Any] = {}
_COMPILED_ADD_RESID_BF16: Any = None
_COMPILED_B1_MOE_COMBINE: Any = None
_COMPILED_NAX_MOE_COMBINE: Any = None


def _get_compiled_swiglu(limit: float = 7.0, alpha: float = 1.702):
    key = (float(limit), float(alpha))
    fn = _COMPILED_SWIGLU_CACHE.get(key)
    if fn is None:
        import mlx.core as mx

        def _fn(gu: Any, bias: Any) -> Any:
            gu = gu + bias
            g, u = mx.split(gu, 2, axis=-1)
            g = mx.minimum(g, key[0])
            u = mx.clip(u, -key[0], key[0])
            return (u + 1.0) * (g * mx.sigmoid(g * key[1]))

        fn = mx.compile(_fn)
        _COMPILED_SWIGLU_CACHE[key] = fn
    return fn


def _get_compiled_route(k: int = 4):
    ik = int(k)
    fn = _COMPILED_ROUTE_CACHE.get(ik)
    if fn is None:
        import mlx.core as mx

        def _fn(logits: Any) -> tuple[Any, Any]:
            lg_f32 = logits.astype(mx.float32)
            idx = mx.argpartition(lg_f32, kth=-ik, axis=-1)[..., -ik:]
            vals = mx.take_along_axis(lg_f32, idx, axis=-1)
            scores = mx.softmax(vals, axis=-1, precise=True)
            return idx, scores

        fn = mx.compile(_fn)
        _COMPILED_ROUTE_CACHE[ik] = fn
    return fn


def _get_compiled_add_resid_bf16():
    global _COMPILED_ADD_RESID_BF16
    if _COMPILED_ADD_RESID_BF16 is None:
        import mlx.core as mx

        def _fn(h: Any, delta: Any) -> Any:
            return h + delta.astype(mx.bfloat16)

        _COMPILED_ADD_RESID_BF16 = mx.compile(_fn)
    return _COMPILED_ADD_RESID_BF16


def _get_compiled_b1_moe_combine():
    global _COMPILED_B1_MOE_COMBINE
    if _COMPILED_B1_MOE_COMBINE is None:
        import mlx.core as mx

        def _fn(h: Any, dn: Any, dn_bias_e: Any, scores: Any) -> Any:
            summed = dn[:, 0, :].astype(mx.float32) + dn_bias_e.astype(mx.float32)
            weighted = summed * scores[0, :, None].astype(mx.float32)
            return h + weighted.sum(axis=0).reshape(1, 1, -1).astype(mx.bfloat16)

        _COMPILED_B1_MOE_COMBINE = mx.compile(_fn)
    return _COMPILED_B1_MOE_COMBINE


def _get_compiled_nax_moe_combine():
    global _COMPILED_NAX_MOE_COMBINE
    if _COMPILED_NAX_MOE_COMBINE is None:
        import mlx.core as mx

        def _fn(h_2d: Any, y_2d: Any, dn_bias_e: Any, inv_i: Any, scores_2d: Any) -> Any:
            yw = (y_2d + dn_bias_e)[inv_i].reshape(h_2d.shape[0], 4, h_2d.shape[1])
            acc = mx.sum(yw.astype(mx.float32) * scores_2d[..., None].astype(mx.float32), axis=-2)
            return h_2d + acc.astype(mx.bfloat16)

        _COMPILED_NAX_MOE_COMBINE = mx.compile(_fn)
    return _COMPILED_NAX_MOE_COMBINE


def snapshot_b1_swa_slots(
    cache: Sequence[dict[str, Any]],
    k_spec: int = 0,
) -> dict[int, dict[str, Any]]:
    """Capture chronological SWA-128 ring snapshots before speculative verification (`<= 128 KiB`/layer).

    Preserves exact ``0.0`` ULP ring contents even after ``pos >= cap`` wraps and overwrites
    oldest slots during draft verification.
    """
    import mlx.core as mx

    if int(k_spec) < 0:
        raise ValueError(f"k_spec must be >= 0, got {k_spec}")
    backup: dict[int, dict[str, Any]] = {}
    to_eval: list[Any] = []
    for li, lc in enumerate(cache):
        if lc.get("is_full", False):
            continue
        pos = int(lc["pos"])
        idx = int(lc["idx"])
        cap = int(lc["cap"])
        valid = min(pos, cap)
        if valid > 0:
            ring_idx = mx.arange(idx - valid, idx, dtype=mx.int32) % cap
            k_chrono = mx.contiguous(mx.take(lc["k"], ring_idx, axis=2))
            v_chrono = mx.contiguous(mx.take(lc["v"], ring_idx, axis=2))
            to_eval.extend((k_chrono, v_chrono))
        else:
            k_chrono = None
            v_chrono = None
        backup[li] = {
            "pos": pos,
            "idx": idx,
            "cap": cap,
            "valid": valid,
            "k_chrono": k_chrono,
            "v_chrono": v_chrono,
            "k_spec": int(k_spec),
        }
    if to_eval:
        mx.eval(*to_eval)  # guard: allow-eval
    return backup


def rewind_b1_cache(
    cache: Sequence[dict[str, Any]],
    new_pos: int,
    swa_backup: dict[int, dict[str, Any]] | None = None,
) -> None:
    """Rewind a `B=1` cache (FP16 full, Q4 `QuantizedKVCache` full, and circular SWA-128) to `new_pos`.

    Supports both full speculative rejection (`new_pos == base_pos`) and partial acceptance
    (`base_pos < new_pos < cur_pos`) at `0.0` ULP exactness even when `pos >= 128` wrapped the ring.
    Fails closed with `ValueError` if a wrapped SWA ring is rewound without a valid `swa_backup`.
    """
    import mlx.core as mx

    tgt = int(new_pos)
    if tgt < 0:
        raise ValueError(f"new_pos must be >= 0, got {tgt}")

    to_eval: list[Any] = []
    for li, lc in enumerate(cache):
        cur_pos = int(lc["pos"])
        if tgt > cur_pos:
            raise ValueError(f"Cannot rewind layer {li} forward from pos={cur_pos} to new_pos={tgt}")
        if tgt == cur_pos:
            continue

        if lc.get("is_full", False):
            qc = lc.get("qcache")
            if qc is not None:
                qc.rewind_to(tgt)
                lc["pos"] = int(qc.offset)
            else:
                lc["pos"] = tgt
            continue

        cap = int(lc["cap"])
        cur_idx = int(lc["idx"])
        bk = swa_backup.get(li) if swa_backup is not None else None

        if bk is not None:
            base_pos = int(bk["pos"])
            if tgt < base_pos:
                if cur_pos > cap:
                    raise ValueError(
                        f"Cannot rewind wrapped SWA layer {li} to new_pos={tgt} < snapshot base_pos={base_pos}"
                    )
                bk = None
            elif tgt == base_pos:
                v_len = int(bk["valid"])
                if v_len > 0:
                    lc["k"][:, :, :v_len, :] = bk["k_chrono"]
                    lc["v"][:, :, :v_len, :] = bk["v_chrono"]
                    to_eval.extend((lc["k"], lc["v"]))
                lc["pos"] = base_pos
                lc["idx"] = v_len
                continue
            else:
                # Partial speculative accept: base_pos < tgt < cur_pos
                n_acc = tgt - base_pos
                n_step = cur_pos - base_pos
                if n_step > cap:
                    raise ValueError(
                        f"Cannot partially rewind SWA layer {li}: speculative step {n_step} > cap={cap}"
                    )
                cur_valid = min(cur_pos, cap)
                cur_ring = mx.arange(cur_idx - cur_valid, cur_idx, dtype=mx.int32) % cap
                acc_start = cur_valid - n_step
                acc_idx = cur_ring[acc_start : acc_start + n_acc]
                k_acc = mx.take(lc["k"], acc_idx, axis=2)
                v_acc = mx.take(lc["v"], acc_idx, axis=2)
                if int(bk["valid"]) > 0 and bk["k_chrono"] is not None:
                    k_comb = mx.concatenate([bk["k_chrono"], k_acc], axis=2)
                    v_comb = mx.concatenate([bk["v_chrono"], v_acc], axis=2)
                else:
                    k_comb, v_comb = k_acc, v_acc
                new_valid = min(tgt, cap)
                lc["k"][:, :, :new_valid, :] = k_comb[:, :, -new_valid:, :]
                lc["v"][:, :, :new_valid, :] = v_comb[:, :, -new_valid:, :]
                lc["pos"] = tgt
                lc["idx"] = new_valid
                to_eval.extend((lc["k"], lc["v"]))
                continue

        # Unwrapped rewind without backup
        if cur_pos <= cap:
            if tgt > 0:
                keep_idx = mx.arange(cur_idx - cur_pos, cur_idx - cur_pos + tgt, dtype=mx.int32) % cap
                k_keep = mx.contiguous(mx.take(lc["k"], keep_idx, axis=2))
                v_keep = mx.contiguous(mx.take(lc["v"], keep_idx, axis=2))
                lc["k"][:, :, :tgt, :] = k_keep
                lc["v"][:, :, :tgt, :] = v_keep
                to_eval.extend((lc["k"], lc["v"]))
            lc["pos"] = tgt
            lc["idx"] = tgt
        else:
            raise ValueError(
                f"Cannot rewind wrapped SWA layer {li} (pos={cur_pos} > cap={cap}) without swa_backup"
            )

    if to_eval:
        mx.eval(*to_eval)  # guard: allow-eval


def _read_mmap_tensor_mx(mm: Any, key: str) -> Any:
    """Read a single tensor from `SafeTensorMMap` directly into an MLX array (0 `mx.load`/NumPy spike)."""
    t = mm.tensor(key)
    read_to_mx = getattr(t, "read_all_to_mx", None)
    if callable(read_to_mx):
        return read_to_mx()
    import mlx.core as mx
    from fast_shared.cold_head import SAFETENSORS_DTYPES

    dt = np.dtype(SAFETENSORS_DTYPES[t.kind])
    dst = np.empty(t.shape, dtype=dt)
    t.read_all_into(dst)
    arr = mx.array(dst)
    del dst
    return arr.view(mx.bfloat16) if t.kind == "BF16" else arr


class FastGptOssModel:
    """Bare-metal MLX + Metal 4 MPP / Apple10 NAX / oMX-XORT model implementation for `gpt-oss` (`20B` & `120B`)."""

    _supports_chunked_prefill: bool = True

    def __init__(
        self,
        model_dir: str | Path,
        *,
        vocab_out: int | None = None,
        vocab_remap_npz: str | Path | None = None,
        tokenizer_json_path: str | Path | None = None,
        compile_kernels: bool = True,
        use_cold_lm_head: bool = True,
        cold_head_hi4_path: str | Path | None = None,
        cold_head_lo4_path: str | Path | None = None,
        cold_head_hi4_resident: bool | None = None,
        allow_quantized_router: bool | None = None,
        mmap_embed_tokens: bool | str = "auto",
    ) -> None:
        import mlx.core as mx

        self.model_dir = str(Path(model_dir).expanduser().resolve())
        with open(Path(self.model_dir) / "config.json", encoding="utf-8") as f:
            self.raw_config = json.load(f)
        self.config = GptOssConfig.from_dict(self.raw_config)

        self.num_layers = self.config.num_hidden_layers
        self.H = self.config.hidden_size
        self.d_ff = self.config.intermediate_size
        self.n_q = self.config.num_attention_heads
        self.n_kv = self.config.num_key_value_heads
        self.hd = self.config.head_dim
        self.q_dim = self.config.q_dim
        self.kv_dim = self.config.kv_dim
        self.qkv_dim = self.config.qkv_dim
        self.qkv_split_idx = [self.q_dim, self.q_dim + self.kv_dim]
        self.swa = self.config.sliding_window
        self.eps = self.config.rms_norm_eps
        self.num_local_experts = self.config.num_local_experts
        self.num_experts_per_tok = self.config.num_experts_per_tok
        self.layer_types = list(self.config.layer_types)
        self.scale = float(self.hd**-0.5)
        self.scale_u32 = _f32_to_u32(self.scale)
        self.eps_arr = mx.array([self.eps], dtype=mx.float32)

        self.omx_xort_meta = validate_omx_xort_metadata(
            self.raw_config,
            num_layers=self.num_layers,
            num_experts=self.num_local_experts,
        )
        self.is_omx_xort = self.omx_xort_meta is not None

        if isinstance(mmap_embed_tokens, bool):
            self._use_mmap_embed = mmap_embed_tokens
        elif str(mmap_embed_tokens).strip().lower() == "auto":
            self._use_mmap_embed = bool(self.is_omx_xort or self.num_layers >= 32)
        else:
            raise ValueError(
                f"Unsupported mmap_embed_tokens={mmap_embed_tokens!r}; expected bool or 'auto'"
            )

        self.rope_freqs, self.rope_w_u32, self.rope_mscale = make_yarn_rope_q064(
            dims=self.hd,
            base=self.config.rope_theta,
            factor=self.config.rope_factor,
            orig_ctx=self.config.rope_orig_ctx,
            beta_fast=self.config.rope_beta_fast,
            beta_slow=self.config.rope_beta_slow,
        )
        self.mscale_arr = mx.array([self.rope_mscale], dtype=mx.float32)

        if (cold_head_hi4_path is None) != (cold_head_lo4_path is None):
            raise ValueError(
                "cold_head_hi4_path and cold_head_lo4_path must be supplied together"
            )
        if cold_head_hi4_resident is not None and not isinstance(cold_head_hi4_resident, bool):
            raise ValueError(
                "cold_head_hi4_resident must be bool or None, "
                f"got {type(cold_head_hi4_resident).__name__}"
            )
        if cold_head_hi4_path is None and cold_head_hi4_resident is not None:
            raise ValueError(
                "cold_head_hi4_resident requires cold_head_hi4_path and cold_head_lo4_path"
            )
        if cold_head_hi4_path is not None:
            if not use_cold_lm_head:
                raise ValueError(
                    "cold_head_hi4_path and cold_head_lo4_path require use_cold_lm_head=True"
                )
            if bool(self.raw_config.get("tie_word_embeddings", False)) and cold_head_hi4_resident is True:
                raise ValueError(
                    "Resident Q8 bit-weaving is prohibited on tied-embedding models (Wave-3 guardrail); "
                    "use cold_head_hi4_resident=False (Pure-SSD) or an untied lm_head."
                )

        self._cold_lm_head: dict[str, Any] | None = None
        self._mmap_embed: Any | None = None
        self._last_hf_2d: Any | None = None
        # Fail-closed router precision guard on packed oMX-XORT checkpoints by default.
        self.allow_quantized_router = (
            (not self.is_omx_xort)
            if allow_quantized_router is None
            else bool(allow_quantized_router)
        )
        try:
            self._load(
                vocab_out=vocab_out,
                vocab_remap_npz=vocab_remap_npz,
                tokenizer_json_path=tokenizer_json_path,
                use_cold_lm_head=bool(use_cold_lm_head),
                cold_head_hi4_path=cold_head_hi4_path,
                cold_head_lo4_path=cold_head_lo4_path,
                cold_head_hi4_resident=cold_head_hi4_resident,
                allow_quantized_router=self.allow_quantized_router,
            )

            # Infer actual MoE intermediate_size from packed down_proj / oMX-XORT if config omitted it.
            dn_s0 = self.layers[0].get("dn_s")
            omx0 = self.layers[0].get("omx_moe")
            if dn_s0 is not None and int(dn_s0.shape[-1]) * 32 != self.d_ff:
                self.d_ff = int(dn_s0.shape[-1]) * 32
                self.config = GptOssConfig.from_dict({**self.raw_config, "intermediate_size": self.d_ff})
            elif omx0 is not None and int(omx0.interm_dim) != self.d_ff:
                self.d_ff = int(omx0.interm_dim)
                self.config = GptOssConfig.from_dict({**self.raw_config, "intermediate_size": self.d_ff})

            self._lidx4 = mx.arange(4, dtype=mx.uint32)
            self._empty_o_sys = mx.zeros((1, self.n_q, self.hd), dtype=mx.float16)
            self._empty_lse_sys = mx.zeros((1, self.n_q), dtype=mx.float32)
            mx.eval(self._lidx4, self._empty_o_sys, self._empty_lse_sys)

            self._swiglu_c = _get_compiled_swiglu(self.config.swiglu_limit, self.config.swiglu_alpha)
            self._route_c = _get_compiled_route(self.num_experts_per_tok)
            self._add_resid_bf16_c = _get_compiled_add_resid_bf16()
            self._b1_moe_combine_c = _get_compiled_b1_moe_combine()
            self._nax_moe_combine_c = _get_compiled_nax_moe_combine()
            self._is_m5_nax_moe = _detect_m5_nax_moe(mx)
            # Select Apple10 NAXTile for verified E in {32, 128} uniform or mixed oMX-XORT32 layouts.
            # Keep Apple9 windowed prefill gated strictly to E == 32 uniform xort_l12.
            layout = self._uniform_xort_layout()
            self._use_xort_nax = self._is_m5_nax_moe and layout == "xort_l12"
            self._use_xort3_nax = self._is_m5_nax_moe and layout == "xort3_l12"
            self._use_mixed_xort32_nax = self._is_m5_nax_moe and layout == "mixed_xort32_l12"
            self._use_xort_windowed_prefill = False
            if (
                layout == "xort_l12"
                and self.num_local_experts == 32
                and self.H == self.d_ff == 2880
                and not self._use_xort_nax
            ):
                from fast_shared.moe_xort_mixed_metal import supports_windowed_xort_prefill

                self._use_xort_windowed_prefill = supports_windowed_xort_prefill(mx)
            self._moe_hot_threshold = 4
            self._moe_tile_chunk_tokens = 2048
            self._moe_nax_min_tokens = self._default_moe_nax_min_tokens()
            self._moe_nax_bm64_min_tokens = max(MOE_NAX_BM64_MIN_TOKENS, 6 * int(self.num_local_experts))
            self._nax_params_cache: dict[tuple[int, int], Any] = {}
            self._nax_nhot_cache: dict[int, Any] = {}
            self._nax_dummy_u32_arr: Any | None = None
            self._fast_all_quant = bool(
                (not self.is_omx_xort)
                and (self._mmap_embed is None)
                and self.emb_quant
                and self.lm_quant
                and all(
                    (ld.get("omx_moe") is None)
                    and ld["qkv_quant"]
                    and ld["o_quant"]
                    and ld["r_quant"]
                    for ld in self.layers
                )
            )

            self._kernels: dict[str, Any] | None = None
            self._kernels_are_metal: bool = False
            if compile_kernels:
                self._ensure_kernels()
        except BaseException:
            self.close()
            raise

    def _read_tokenizer_vocab_size(
        self,
        tokenizer_json_path: str | Path | None,
    ) -> int | None:
        tok_json = (
            Path(tokenizer_json_path)
            if tokenizer_json_path
            else Path(self.model_dir) / "tokenizer.json"
        )
        if not tok_json.is_file():
            return None
        try:
            tj = json.loads(tok_json.read_text(encoding="utf-8"))
        except Exception:
            return None
        max_id = -1
        model_vocab = tj.get("model", {}).get("vocab", {})
        if isinstance(model_vocab, dict) and model_vocab:
            max_id = max(max_id, max(int(v) for v in model_vocab.values()))
        for at in tj.get("added_tokens", ()) or ():
            if isinstance(at, dict) and "id" in at:
                max_id = max(max_id, int(at["id"]))
        return (max_id + 1) if max_id >= 0 else None

    def _resolve_kept_vocab_ids(
        self,
        *,
        vocab_out: int | None,
        vocab_remap_npz: str | Path | None,
        tokenizer_json_path: str | Path | None,
        tokenizer_vocab_size: int | None = None,
    ) -> np.ndarray | None:
        tok_v = (
            tokenizer_vocab_size
            if tokenizer_vocab_size is not None
            else self._read_tokenizer_vocab_size(tokenizer_json_path)
        )
        effective_full = (
            min(self.full_vocab_size, tok_v)
            if (tok_v is not None and 0 < tok_v < self.full_vocab_size)
            else self.full_vocab_size
        )
        if vocab_out is None or int(vocab_out) >= effective_full:
            if effective_full < self.full_vocab_size:
                return np.arange(effective_full, dtype=np.int32)
            return None
        if int(vocab_out) <= 0:
            if effective_full < self.full_vocab_size:
                return np.arange(effective_full, dtype=np.int32)
            return None
        target_v = int(vocab_out)
        kept_ids: np.ndarray | None = None
        npz_p = Path(vocab_remap_npz) if vocab_remap_npz is not None else None
        tok_json = Path(tokenizer_json_path) if tokenizer_json_path else Path(self.model_dir) / "tokenizer.json"
        if npz_p is not None and npz_p.is_file():
            cached_kept = np.asarray(np.load(npz_p)["kept_old_ids"], dtype=np.int32)
            if len(cached_kept) == target_v:
                kept_ids = cached_kept
        if kept_ids is None and tok_json.exists():
            remap = O200kVocabRemapper.load_or_build(
                tok_json,
                cache_npz_path=vocab_remap_npz,
                target_size=target_v,
                full_vocab_size=self.full_vocab_size,
            )
            kept_ids = remap.kept_old_ids
        elif kept_ids is None:
            warnings.warn(
                f"Skipping lm_head vocab pruning to {target_v} (missing tokenizer.json={tok_json} "
                f"and matching vocab_remap_npz={vocab_remap_npz}); retaining full vocab={self.full_vocab_size}.",
                UserWarning,
                stacklevel=3,
            )
        if kept_ids is not None:
            valid_mask = (kept_ids >= 0) & (kept_ids < effective_full)
            if not bool(np.all(valid_mask)):
                kept_ids = kept_ids[valid_mask]
            if len(kept_ids) == 0:
                kept_ids = None
        return kept_ids

    def _open_bitwoven_cold_head(
        self,
        hi4_path: str | Path,
        lo4_path: str | Path,
        hi4_resident: bool | None,
    ) -> Any:
        from fast_shared.cold_head import BitWovenQ8ColdLMHead

        tied = bool(self.raw_config.get("tie_word_embeddings", False))
        eff_hi4_res = (not tied) if hi4_resident is None else hi4_resident
        bw_head = BitWovenQ8ColdLMHead(
            hi4_path,
            lo4_path,
            self.full_vocab_size,
            hi4_resident=eff_hi4_res,
            lo4_resident=False,
            tied_embeddings=tied,
            nocache=True,
        )
        if bw_head.full_vocab_size != int(self.full_vocab_size):
            got_v = bw_head.full_vocab_size
            bw_head.close()
            raise ValueError(
                f"Bit-woven cold head full_vocab_size={got_v} != model full_vocab_size={self.full_vocab_size}"
            )
        if bw_head.hidden_size != int(self.H):
            got_h = bw_head.hidden_size
            bw_head.close()
            raise ValueError(
                f"Bit-woven cold head hidden_size={got_h} != model hidden_size={self.H}"
            )
        return bw_head

    def _load(
        self,
        *,
        vocab_out: int | None,
        vocab_remap_npz: str | Path | None,
        tokenizer_json_path: str | Path | None,
        use_cold_lm_head: bool = True,
        cold_head_hi4_path: str | Path | None = None,
        cold_head_lo4_path: str | Path | None = None,
        cold_head_hi4_resident: bool | None = None,
        allow_quantized_router: bool = True,
    ) -> None:
        """Stream safetensors shards one file at a time, releasing raw tensors + `mx.clear_cache()` per shard.

        When ``_use_mmap_embed`` is enabled (auto on ``omx_xort`` or ``num_layers >= 32``),
        inspects shard headers first and skips ``mx.load()`` on the shard owning
        ``model.embed_tokens.weight``: attaches disk-backed ``MMapEmbeddingTable(nocache=True)``,
        reads ``model.norm.weight`` via ``SafeTensorMMap(nocache=True)``, and loads only
        ``kept_ids`` rows of ``lm_head`` via ``ColdLMHead(nocache=True).rows(kept_ids)``.
        """
        import mlx.core as mx

        mdir = Path(self.model_dir)
        has_bitwoven_sidecars = cold_head_hi4_path is not None and cold_head_lo4_path is not None
        shards = sorted(glob.glob(str(mdir / "*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")

        key_to_shard: dict[str, str] = {}
        key_meta: dict[str, tuple[str, tuple[int, ...]]] = {}
        try:
            key_to_shard, key_meta = _scan_shard_headers(shards)
        except Exception:
            key_to_shard, key_meta = {}, {}

        all_keys = set(key_to_shard.keys()) if key_to_shard else _peek_all_checkpoint_keys(mdir, shards)
        embed_keys = {k for k in all_keys if k.startswith("model.embed_tokens.")} if all_keys else set()
        lm_keys = {k for k in all_keys if k.startswith("lm_head.")} if all_keys else set()
        layer_keys = [
            ({k for k in all_keys if k.startswith(f"model.layers.{i}.")} if all_keys else set())
            for i in range(self.num_layers)
        ]

        pending: dict[str, Any] = {}
        lm_head_sources: dict[str, tuple[str, str]] = {}
        emb_loaded = False
        norm_loaded = False
        lm_loaded = False
        layers_by_idx: dict[int, dict[str, Any]] = {}
        skip_mx_load_shards: set[str] = set()

        # Zero-spike non-layer mmap path: never call mx.load() on the embed_tokens shard!
        if self._use_mmap_embed and "model.embed_tokens.weight" in key_to_shard:
            from fast_shared.cold_head import ColdLMHead, MMapEmbeddingTable, SafeTensorMMap

            embed_shard = key_to_shard["model.embed_tokens.weight"]
            skip_mx_load_shards.add(embed_shard)

            emb_w_shape = key_meta["model.embed_tokens.weight"][1]
            emb_s_shape = key_meta["model.embed_tokens.scales"][1] if "model.embed_tokens.scales" in key_meta else None
            self.emb_quant, self.emb_bits, self.emb_gs = infer_affine_quant_spec(
                emb_w_shape, emb_s_shape, self.H
            )
            self._mmap_embed = MMapEmbeddingTable(
                embed_shard,
                weight_key="model.embed_tokens.weight",
                scales_key=("model.embed_tokens.scales" if self.emb_quant else None),
                biases_key=("model.embed_tokens.biases" if self.emb_quant else None),
                scales_path=key_to_shard.get("model.embed_tokens.scales"),
                biases_path=key_to_shard.get("model.embed_tokens.biases"),
                group_size=(int(self.emb_gs) if self.emb_quant else None),
                bits=(int(self.emb_bits) if self.emb_quant else None),
                hidden_size=self.H,
                out_dtype=mx.bfloat16,
                nocache=True,
            )
            self.emb_w = None
            self.emb_s = None
            self.emb_b = None
            emb_loaded = True

            if "model.norm.weight" in key_to_shard:
                norm_shard = key_to_shard["model.norm.weight"]
                with SafeTensorMMap(norm_shard, nocache=True) as mm_norm:
                    self.final_norm = _read_mmap_tensor_mx(mm_norm, "model.norm.weight").astype(mx.bfloat16)
                mx.eval(self.final_norm)  # guard: allow-eval
                norm_loaded = True

            if "lm_head.weight" in key_to_shard:
                lm_sources_mm: dict[str, tuple[str, str]] = {
                    "weight": (key_to_shard["lm_head.weight"], "lm_head.weight"),
                }
                for raw_k, fld in (("lm_head.scales", "scales"), ("lm_head.biases", "biases")):
                    if raw_k in key_to_shard:
                        lm_sources_mm[fld] = (key_to_shard[raw_k], raw_k)
                lm_w_shape = key_meta["lm_head.weight"][1]
                lm_s_shape = key_meta["lm_head.scales"][1] if "lm_head.scales" in key_meta else None
                self.lm_quant, self.lm_bits, self.lm_gs = infer_affine_quant_spec(
                    lm_w_shape, lm_s_shape, self.H
                )
                self.full_vocab_size = int(lm_w_shape[0])
                tok_vocab_sz = self._read_tokenizer_vocab_size(tokenizer_json_path)
                effective_full = (
                    min(self.full_vocab_size, tok_vocab_sz)
                    if (tok_vocab_sz is not None and 0 < tok_vocab_sz < self.full_vocab_size)
                    else self.full_vocab_size
                )
                self._tokenizer_vocab_size = tok_vocab_sz
                kept_ids = self._resolve_kept_vocab_ids(
                    vocab_out=vocab_out,
                    vocab_remap_npz=vocab_remap_npz,
                    tokenizer_json_path=tokenizer_json_path,
                    tokenizer_vocab_size=tok_vocab_sz,
                )
                cold_spec = (
                    {"group_size": int(self.lm_gs), "bits": int(self.lm_bits), "mode": "affine"}
                    if self.lm_quant
                    else None
                )
                loader_head = ColdLMHead(
                    lm_sources_mm,
                    self.full_vocab_size,
                    spec=cold_spec,
                    nocache=True,
                )
                try:
                    if kept_ids is None or len(kept_ids) >= self.full_vocab_size:
                        row_ids = np.arange(self.full_vocab_size, dtype=np.int32)
                        self.new_to_old = row_ids
                        self.old_to_new = row_ids
                        sub = loader_head.rows(slice(0, self.full_vocab_size))
                    else:
                        row_ids = np.asarray(kept_ids, dtype=np.int32)
                        self.new_to_old = row_ids
                        self.old_to_new = np.full(self.full_vocab_size, -1, dtype=np.int32)
                        self.old_to_new[row_ids] = np.arange(len(row_ids), dtype=np.int32)
                        sub = loader_head.rows(row_ids)

                    self.lm_w = sub.weight if self.lm_quant else sub.weight.astype(mx.float16)
                    self.lm_s = (
                        sub.scales.astype(mx.float16)
                        if (self.lm_quant and sub.scales is not None)
                        else None
                    )
                    self.lm_b = (
                        sub.biases.astype(mx.float16)
                        if (self.lm_quant and sub.biases is not None)
                        else None
                    )
                    self.vocab_n = int(self.lm_w.shape[0])

                    lm_eval: list[Any] = [self.lm_w]
                    if self.lm_s is not None:
                        lm_eval.append(self.lm_s)
                    if self.lm_b is not None:
                        lm_eval.append(self.lm_b)

                    if self.vocab_n < effective_full:
                        cold_ids = np.flatnonzero(
                            (self.old_to_new[:effective_full] < 0)
                        ).astype(np.int32)
                        if use_cold_lm_head:
                            if has_bitwoven_sidecars:
                                assert cold_head_hi4_path is not None and cold_head_lo4_path is not None
                                bw_head = self._open_bitwoven_cold_head(
                                    cold_head_hi4_path,
                                    cold_head_lo4_path,
                                    cold_head_hi4_resident,
                                )
                                self._cold_lm_head = {
                                    "cold_head": bw_head,
                                    "ids": cold_ids,
                                    "wired_bytes": bw_head.wired_bytes,
                                }
                            else:
                                self._cold_lm_head = {
                                    "cold_head": loader_head,
                                    "ids": cold_ids,
                                    "wired_bytes": loader_head.wired_bytes,
                                }
                                loader_head = None  # ownership transferred
                        else:
                            c_sub = loader_head.rows(cold_ids)
                            cw = c_sub.weight if self.lm_quant else c_sub.weight.astype(mx.float16)
                            cs = (
                                c_sub.scales.astype(mx.float16)
                                if (self.lm_quant and c_sub.scales is not None)
                                else None
                            )
                            cb = (
                                c_sub.biases.astype(mx.float16)
                                if (self.lm_quant and c_sub.biases is not None)
                                else None
                            )
                            self._cold_lm_head = {"w": cw, "s": cs, "b": cb, "ids": cold_ids}
                            lm_eval.append(cw)
                            if cs is not None:
                                lm_eval.append(cs)
                            if cb is not None:
                                lm_eval.append(cb)
                    else:
                        if has_bitwoven_sidecars:
                            warnings.warn(
                                "cold_head_hi4_path/cold_head_lo4_path ignored because the full "
                                f"vocabulary ({self.vocab_n}/{effective_full}) is already resident.",
                                UserWarning,
                                stacklevel=2,
                            )
                        self._cold_lm_head = None

                    mx.eval(*lm_eval)  # guard: allow-eval
                    del lm_eval
                    lm_loaded = True
                finally:
                    if loader_head is not None:
                        loader_head.close()

            # Skip mx.load() on any shard whose keys were already handled via zero-spike mmap
            # (covers both a combined model-nonlayer shard and a dedicated lm_head-only shard!).
            handled_nonlayer_keys: set[str] = set()
            for k in key_to_shard:
                if (
                    (emb_loaded and k.startswith("model.embed_tokens."))
                    or (norm_loaded and k == "model.norm.weight")
                    or (lm_loaded and k.startswith("lm_head."))
                ):
                    handled_nonlayer_keys.add(k)
            shard_keys_map: dict[str, list[str]] = {}
            for k, sp in key_to_shard.items():
                shard_keys_map.setdefault(sp, []).append(k)
            for sp, sks in shard_keys_map.items():
                if sks and all(k in handled_nonlayer_keys for k in sks):
                    skip_mx_load_shards.add(sp)

            # If embed_shard also contains layer tensors (e.g. single-shard checkpoint), read ONLY
            # those residual keys via SafeTensorMMap(nocache=True) without ever calling mx.load().
            residual_keys = [
                k for k in shard_keys_map.get(embed_shard, ()) if k not in handled_nonlayer_keys
            ]
            if residual_keys:
                with SafeTensorMMap(embed_shard, nocache=True) as mm_res:
                    for rk in residual_keys:
                        pending[rk] = _read_mmap_tensor_mx(mm_res, rk)
            gc.collect()
            mx.clear_cache()

        for s_idx, shard_path in enumerate(shards):
            is_last = s_idx == (len(shards) - 1)
            if shard_path not in skip_mx_load_shards:
                shard_tensors = mx.load(shard_path)
                for raw_k, field_name in (
                    ("lm_head.weight", "weight"),
                    ("lm_head.scales", "scales"),
                    ("lm_head.biases", "biases"),
                ):
                    if raw_k in shard_tensors:
                        lm_head_sources[field_name] = (shard_path, raw_k)
                if emb_loaded:
                    for k_drop in [k for k in shard_tensors.keys() if k.startswith("model.embed_tokens.")]:
                        del shard_tensors[k_drop]
                if norm_loaded:
                    shard_tensors.pop("model.norm.weight", None)
                if lm_loaded:
                    for k_drop in [k for k in shard_tensors.keys() if k.startswith("lm_head.")]:
                        del shard_tensors[k_drop]
                pending.update(shard_tensors)
                del shard_tensors
            shard_eval: list[Any] = []

            if not emb_loaded and "model.embed_tokens.weight" in pending:
                if (embed_keys and embed_keys.issubset(pending)) or is_last:
                    self.emb_w = pending.pop("model.embed_tokens.weight")
                    emb_s_raw = pending.pop("model.embed_tokens.scales", None)
                    emb_b_raw = pending.pop("model.embed_tokens.biases", None)
                    self.emb_quant, self.emb_bits, self.emb_gs = infer_affine_quant_spec(
                        tuple(self.emb_w.shape),
                        tuple(emb_s_raw.shape) if emb_s_raw is not None else None,
                        self.H,
                    )
                    self.emb_s = emb_s_raw.astype(mx.float16) if self.emb_quant and emb_s_raw is not None else None
                    self.emb_b = emb_b_raw.astype(mx.float16) if self.emb_quant and emb_b_raw is not None else None
                    shard_eval.append(self.emb_w)
                    if self.emb_s is not None:
                        shard_eval.append(self.emb_s)
                    if self.emb_b is not None:
                        shard_eval.append(self.emb_b)
                    emb_loaded = True

            if not norm_loaded and "model.norm.weight" in pending:
                self.final_norm = pending.pop("model.norm.weight").astype(mx.bfloat16)
                shard_eval.append(self.final_norm)
                norm_loaded = True

            if not lm_loaded and "lm_head.weight" in pending:
                if (lm_keys and lm_keys.issubset(pending)) or is_last:
                    lm_w = pending.pop("lm_head.weight")
                    lm_s_raw = pending.pop("lm_head.scales", None)
                    lm_b_raw = pending.pop("lm_head.biases", None)
                    self.lm_quant, self.lm_bits, self.lm_gs = infer_affine_quant_spec(
                        tuple(lm_w.shape),
                        tuple(lm_s_raw.shape) if lm_s_raw is not None else None,
                        self.H,
                    )
                    lm_s = lm_s_raw.astype(mx.float16) if self.lm_quant and lm_s_raw is not None else None
                    lm_b = lm_b_raw.astype(mx.float16) if self.lm_quant and lm_b_raw is not None else None
                    del lm_s_raw, lm_b_raw

                    self.full_vocab_size = int(lm_w.shape[0])
                    tok_vocab_sz = self._read_tokenizer_vocab_size(tokenizer_json_path)
                    effective_full = (
                        min(self.full_vocab_size, tok_vocab_sz)
                        if (tok_vocab_sz is not None and 0 < tok_vocab_sz < self.full_vocab_size)
                        else self.full_vocab_size
                    )
                    self._tokenizer_vocab_size = tok_vocab_sz
                    kept_ids = self._resolve_kept_vocab_ids(
                        vocab_out=vocab_out,
                        vocab_remap_npz=vocab_remap_npz,
                        tokenizer_json_path=tokenizer_json_path,
                        tokenizer_vocab_size=tok_vocab_sz,
                    )
                    self.lm_w, self.lm_s, self.lm_b, self.new_to_old, self.old_to_new = prune_lm_head_tensors(
                        lm_w,
                        lm_s,
                        lm_b,
                        kept_ids,
                    )
                    if not self.lm_quant:
                        self.lm_w = self.lm_w.astype(mx.float16)
                    self.vocab_n = int(self.lm_w.shape[0])

                    if self.vocab_n < effective_full:
                        cold_ids = np.flatnonzero(
                            (self.old_to_new[:effective_full] < 0)
                        ).astype(np.int32)
                        if use_cold_lm_head and (has_bitwoven_sidecars or "weight" in lm_head_sources):
                            if has_bitwoven_sidecars:
                                assert cold_head_hi4_path is not None and cold_head_lo4_path is not None
                                cold_head = self._open_bitwoven_cold_head(
                                    cold_head_hi4_path,
                                    cold_head_lo4_path,
                                    cold_head_hi4_resident,
                                )
                            else:
                                from fast_shared.cold_head import ColdLMHead

                                cold_spec = (
                                    {
                                        "group_size": int(self.lm_gs),
                                        "bits": int(self.lm_bits),
                                        "mode": "affine",
                                    }
                                    if self.lm_quant
                                    else None
                                )
                                cold_head = ColdLMHead(
                                    lm_head_sources,
                                    self.full_vocab_size,
                                    spec=cold_spec,
                                    nocache=True,
                                )
                            self._cold_lm_head = {
                                "cold_head": cold_head,
                                "ids": cold_ids,
                                "wired_bytes": cold_head.wired_bytes,
                            }
                        else:
                            cw = _gather_rows(lm_w, cold_ids)
                            if not self.lm_quant:
                                cw = cw.astype(mx.float16)
                            cs = _gather_rows(lm_s, cold_ids) if lm_s is not None else None
                            cb = _gather_rows(lm_b, cold_ids) if lm_b is not None else None
                            self._cold_lm_head = {"w": cw, "s": cs, "b": cb, "ids": cold_ids}
                            shard_eval.append(cw)
                            if cs is not None:
                                shard_eval.append(cs)
                            if cb is not None:
                                shard_eval.append(cb)
                    else:
                        if has_bitwoven_sidecars:
                            warnings.warn(
                                "cold_head_hi4_path/cold_head_lo4_path ignored because the full "
                                f"vocabulary ({self.vocab_n}/{effective_full}) is already resident.",
                                UserWarning,
                                stacklevel=2,
                            )
                        self._cold_lm_head = None

                    del lm_w, lm_s, lm_b
                    shard_eval.append(self.lm_w)
                    if self.lm_s is not None:
                        shard_eval.append(self.lm_s)
                    if self.lm_b is not None:
                        shard_eval.append(self.lm_b)
                    lm_loaded = True

            for li in range(self.num_layers):
                if li in layers_by_idx:
                    continue
                pref = f"model.layers.{li}."
                if layer_keys[li]:
                    ready = layer_keys[li].issubset(pending)
                else:
                    ready = is_last and (pref + "self_attn.q_proj.weight") in pending
                if not ready:
                    continue
                ld = pack_gpt_oss_layer_tensors(
                    pending,
                    li,
                    self.layer_types[li],
                    self.H,
                    self.q_dim,
                    f16_dtype=mx.float16,
                    f32_dtype=mx.float32,
                    bf16_dtype=mx.bfloat16,
                    allow_quantized_router=allow_quantized_router,
                    omx_xort_meta=self.omx_xort_meta,
                    num_local_experts=self.num_local_experts,
                    intermediate_size=self.raw_config.get("intermediate_size"),
                    swiglu_limit=self.config.swiglu_limit,
                    swiglu_alpha=self.config.swiglu_alpha,
                )
                for k_drop in [k for k in pending.keys() if k.startswith(pref)]:
                    del pending[k_drop]
                layers_by_idx[li] = ld
                shard_eval.extend(v for v in ld.values() if isinstance(v, mx.array))
                omx_moe = ld.get("omx_moe")
                if omx_moe is not None:
                    for attr in (
                        "gu_w_hot",
                        "gu_s_hot",
                        "gu_b_hot",
                        "gu_xort_packed",
                        "gu_xort_meta",
                        "dn_w_hot",
                        "dn_s_hot",
                        "dn_b_hot",
                        "dn_xort_packed",
                        "dn_xort_meta",
                        "gu_bias",
                        "dn_bias",
                    ):
                        val = getattr(omx_moe, attr, None)
                        if isinstance(val, mx.array):
                            shard_eval.append(val)

            if shard_eval:
                mx.eval(*shard_eval)  # guard: allow-eval
            del shard_eval
            gc.collect()
            mx.clear_cache()

        pending.clear()
        self.layers = [layers_by_idx[i] for i in range(self.num_layers)]
        mx.eval(self.rope_freqs, self.rope_w_u32, self.eps_arr, self.mscale_arr)

    def _uniform_xort_layout(self) -> str | None:
        """Select a packed XORT NAX layout (`xort_l12`, `xort3_l12`, or `mixed_xort32_l12`) when every layer qualifies."""
        num_e = int(self.num_local_experts)
        if (
            num_e not in (32, 128)
            or int(self.num_experts_per_tok) != 4
            or self.H % 64
            or self.d_ff % 64
            or not self.layers
        ):
            return None
        cfg = getattr(self, "config", None)
        expected_limit = float(cfg.swiglu_limit) if cfg is not None else 7.0
        expected_alpha = float(cfg.swiglu_alpha) if cfg is not None else 1.702
        experts = [layer.get("omx_moe") for layer in self.layers]
        if not all(
            moe is not None
            and int(moe.num_experts) == num_e
            and int(moe.k_dim) == self.H
            and int(moe.interm_dim) == self.d_ff
            and moe.L == 12
            and moe.gu_layout == "split"
            and moe.act == "clamped_swiglu"
            and moe.gu_bias is not None
            and moe.dn_bias is not None
            and getattr(moe.gu_bias, "shape", None) == (num_e, 2 * self.d_ff)
            and getattr(moe.dn_bias, "shape", None) == (num_e, self.H)
            and math.isfinite(float(moe.swiglu_limit))
            and math.isfinite(float(moe.swiglu_alpha))
            and math.isclose(float(moe.swiglu_limit), expected_limit, rel_tol=0.0, abs_tol=1e-6)
            and math.isclose(float(moe.swiglu_alpha), expected_alpha, rel_tol=0.0, abs_tol=1e-6)
            and moe.gu_b_hot is None
            and moe.dn_b_hot is None
            for moe in experts
        ):
            return None

        # The fused NAX path bypasses the general dispatcher's tensor validation.
        from fast_shared.xor_trellis_metal import validate_xort_g128_tensors
        from fast_shared.xort3_metal import validate_xort3_g128_tensors

        all_cold = True
        all_hot = True
        for moe in experts:
            if isinstance(moe.n_hot, bool):
                return None
            n_hot = int(moe.n_hot)
            if not (0 <= n_hot <= num_e):
                return None
            e_cold = num_e - n_hot
            if n_hot > 0:
                all_cold = False
                if moe.hot_format != "xort3_g128":
                    return None
                try:
                    gu_e, gu_n, _, gu_2d = validate_xort3_g128_tensors(moe.gu_w_hot, moe.gu_s_hot, K=self.H)
                    dn_e, dn_n, _, dn_2d = validate_xort3_g128_tensors(moe.dn_w_hot, moe.dn_s_hot, K=self.d_ff)
                except (TypeError, ValueError):
                    return None
                if gu_2d or dn_2d or (gu_e, gu_n) != (n_hot, 2 * self.d_ff) or (dn_e, dn_n) != (n_hot, self.H):
                    return None
            else:
                if str(moe.hot_format).strip().lower() not in ("none", "", "xort3_g128"):
                    return None
                if any(t is not None for t in (moe.gu_w_hot, moe.gu_s_hot, moe.dn_w_hot, moe.dn_s_hot)):
                    return None

            if e_cold > 0:
                all_hot = False
                if getattr(moe, "cold_codec", "xort_g128") != "xort_g128":
                    return None
                try:
                    gu_e, gu_n, _, gu_2d = validate_xort_g128_tensors(
                        moe.gu_xort_packed, moe.gu_xort_meta, K=self.H, L=12
                    )
                    dn_e, dn_n, _, dn_2d = validate_xort_g128_tensors(
                        moe.dn_xort_packed, moe.dn_xort_meta, K=self.d_ff, L=12
                    )
                except (TypeError, ValueError):
                    return None
                if gu_2d or dn_2d or (gu_e, gu_n) != (e_cold, 2 * self.d_ff) or (dn_e, dn_n) != (e_cold, self.H):
                    return None
            else:
                if any(
                    t is not None
                    for t in (moe.gu_xort_packed, moe.gu_xort_meta, moe.dn_xort_packed, moe.dn_xort_meta)
                ):
                    return None

        if all_cold:
            return "xort_l12"
        if all_hot:
            return "xort3_l12"
        return "mixed_xort32_l12"

    def _ensure_kernels(self) -> dict[str, Any]:
        if self._kernels is None:
            self._kernels = build_kernels(
                self.config.to_kernel_spec(
                    moe_hot_threshold=self._moe_hot_threshold,
                    uniform_xort_l12=getattr(self, "_use_xort_nax", False),
                    uniform_xort3_l12=getattr(self, "_use_xort3_nax", False),
                    mixed_xort32_l12=getattr(self, "_use_mixed_xort32_nax", False),
                ),
                include_apple10_nax=bool(self._is_m5_nax_moe),
            )
            self._kernels_are_metal = True
        return self._kernels

    @property
    def kernels(self) -> dict[str, Any]:
        return self._ensure_kernels()

    def _linear(
        self,
        x: Any,
        w: Any,
        s: Any | None,
        b: Any | None,
        *,
        is_quant: bool,
        bits: int,
        group_size: int,
        bias: Any | None = None,
    ) -> Any:
        import mlx.core as mx

        if is_quant:
            out = mx.quantized_matmul(
                x, w, s, b, transpose=True, group_size=group_size, bits=bits, mode="affine"
            )
        else:
            out = x @ w.T
        if bias is not None:
            out = out + bias
        return out

    def close(self) -> None:
        """Release disk-backed mmap, cold LM head, offload, and MPP handles (BaseException-safe)."""
        cold = getattr(self, "_cold_lm_head", None)
        self._cold_lm_head = None
        mmap_emb = getattr(self, "_mmap_embed", None)
        self._mmap_embed = None
        pool = getattr(self, "_expert_offload_pool", None)
        self._expert_offload_pool = None
        self._last_hf_2d = None

        with contextlib.ExitStack() as stack:
            nax_cache = getattr(self, "_nax_params_cache", None)
            if isinstance(nax_cache, dict):
                stack.callback(nax_cache.clear)
            pool_close = getattr(pool, "close", None)
            if callable(pool_close):
                stack.callback(pool_close)
            emb_close = getattr(mmap_emb, "close", None)
            if callable(emb_close):
                stack.callback(emb_close)
            if isinstance(cold, dict):
                cold_head = cold.get("cold_head")
                close_fn = getattr(cold_head, "close", None)
                if callable(close_fn):
                    stack.callback(close_fn)
            elif cold is not None:
                close_fn = getattr(cold, "close", None)
                if callable(close_fn):
                    stack.callback(close_fn)
            clear_mpp = getattr(self, "clear_mpp_packed_weights", None)
            if callable(clear_mpp):
                stack.callback(clear_mpp)
            else:
                mpp_state = getattr(self, "_mpp_state", None)
                clear_state = getattr(mpp_state, "clear", None)
                if callable(clear_state):
                    stack.callback(clear_state)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _project_cold_rows(self, hf_row: Any, cold_head: Any, row_ids: np.ndarray) -> Any:
        import mlx.core as mx

        sub = cold_head.rows(row_ids)
        sub_spec = getattr(sub, "spec", None)
        is_quant = self.lm_quant if sub_spec is None else True
        bits = self.lm_bits if sub_spec is None else int(sub_spec["bits"])
        group_size = self.lm_gs if sub_spec is None else int(sub_spec["group_size"])
        w = sub.weight if is_quant else sub.weight.astype(mx.float16)
        s = sub.scales.astype(mx.float16) if (is_quant and sub.scales is not None) else None
        b = sub.biases.astype(mx.float16) if (is_quant and sub.biases is not None) else None
        return self._linear(
            hf_row,
            w,
            s,
            b,
            is_quant=is_quant,
            bits=bits,
            group_size=group_size,
        )

    def compute_candidate_logits_1d(
        self,
        candidate_ids: np.ndarray,
        pruned_logits_1d: np.ndarray | None = None,
        *,
        row_idx: int = 0,
        hf_2d: Any | None = None,
    ) -> np.ndarray | None:
        """Score only the requested full-vocab candidate IDs in `O(K)` using hot logits + zero-VRAM cold rows."""
        import mlx.core as mx

        cids = np.asarray(candidate_ids, dtype=np.int64).reshape(-1)
        if cids.size == 0:
            return np.empty(0, dtype=np.float32)
        if int(np.min(cids)) < 0 or int(np.max(cids)) >= self.full_vocab_size:
            return None
        if pruned_logits_1d is not None and len(pruned_logits_1d) >= self.full_vocab_size:
            return np.asarray(pruned_logits_1d, dtype=np.float32)[cids]

        out = np.full(cids.size, -1e9, dtype=np.float32)
        o2n = self.old_to_new
        mapped = o2n[cids]
        hot_mask = mapped >= 0
        if pruned_logits_1d is not None and bool(np.any(hot_mask)):
            out[hot_mask] = np.asarray(pruned_logits_1d, dtype=np.float32)[mapped[hot_mask]]
            need_cold_mask = ~hot_mask
        else:
            need_cold_mask = np.ones(cids.size, dtype=bool)

        if not bool(np.any(need_cold_mask)):
            return out

        cold = self._cold_lm_head
        if cold is None:
            return None
        src_hf = hf_2d if hf_2d is not None else self._last_hf_2d
        if src_hf is None:
            return None
        hf_row = src_hf.reshape(-1, self.H)[row_idx : row_idx + 1]
        cold_cids = cids[need_cold_mask]
        cold_head = cold.get("cold_head")
        if cold_head is not None:
            cold_lg = self._project_cold_rows(hf_row, cold_head, cold_cids)
            mx.eval(cold_lg)  # guard: allow-eval
            out[need_cold_mask] = np.asarray(cold_lg.reshape(-1).astype(mx.float32))
            return out

        # Legacy wired cold head (`use_cold_lm_head=False`)
        if pruned_logits_1d is None:
            return None
        cold_ids = cold["ids"]
        pos = np.searchsorted(cold_ids, cold_cids)
        valid = (pos < len(cold_ids)) & (cold_ids[np.minimum(pos, max(len(cold_ids) - 1, 0))] == cold_cids)
        if not bool(np.all(valid)):
            return None
        idx_mx = mx.array(pos.astype(np.int32), dtype=mx.int32)
        cw_sub = mx.take(cold["w"], idx_mx, axis=0)
        cs_sub = mx.take(cold["s"], idx_mx, axis=0) if cold["s"] is not None else None
        cb_sub = mx.take(cold["b"], idx_mx, axis=0) if cold["b"] is not None else None
        cold_lg = self._linear(
            hf_row,
            cw_sub,
            cs_sub,
            cb_sub,
            is_quant=self.lm_quant,
            bits=self.lm_bits,
            group_size=self.lm_gs,
        )
        mx.eval(cold_lg)  # guard: allow-eval
        out[need_cold_mask] = np.asarray(cold_lg.reshape(-1).astype(mx.float32))
        return out

    def compute_full_logits_1d(
        self,
        pruned_logits_1d: np.ndarray,
        *,
        row_idx: int = 0,
        hf_2d: Any | None = None,
    ) -> np.ndarray | None:
        """Reconstruct full `[full_vocab_size]` logits lazily using `_cold_lm_head` on cold grammar misses."""
        import mlx.core as mx

        if len(pruned_logits_1d) >= self.full_vocab_size:
            return np.asarray(pruned_logits_1d, dtype=np.float32)
        cold = self._cold_lm_head
        if cold is None:
            return None
        src_hf = hf_2d if hf_2d is not None else self._last_hf_2d
        if src_hf is None:
            return None
        hf_row = src_hf.reshape(-1, self.H)[row_idx : row_idx + 1]
        full = np.full(self.full_vocab_size, -1e9, dtype=np.float32)
        full[self.new_to_old] = np.asarray(pruned_logits_1d, dtype=np.float32)
        cold_head = cold.get("cold_head")
        if cold_head is not None:
            cold_ids = cold["ids"]
            inv_perm = getattr(cold_head, "inv_perm", None)
            if inv_perm is not None and len(cold_ids) > 4096:
                # Stream chunks in stored-row order so a permuted table does 1 sequential
                # scan instead of re-reading the entire payload once per 4096-row slice.
                fwd = np.empty_like(inv_perm)
                fwd[inv_perm] = np.arange(inv_perm.size, dtype=inv_perm.dtype)
                cold_ids = np.asarray(cold_ids)[np.argsort(fwd[cold_ids], kind="mergesort")]
            for s_idx in range(0, len(cold_ids), 4096):
                chunk_ids = cold_ids[s_idx : s_idx + 4096]
                chunk_lg = self._project_cold_rows(hf_row, cold_head, chunk_ids)
                mx.eval(chunk_lg)  # guard: allow-eval
                full[chunk_ids] = np.asarray(chunk_lg.reshape(-1).astype(mx.float32))
            return full
        cold_lg = self._linear(
            hf_row,
            cold["w"],
            cold["s"],
            cold["b"],
            is_quant=self.lm_quant,
            bits=self.lm_bits,
            group_size=self.lm_gs,
        )
        mx.eval(cold_lg)  # guard: allow-eval
        full[cold["ids"]] = np.asarray(cold_lg.reshape(-1).astype(mx.float32))
        return full

    def embed(self, tokens: Any) -> Any:
        import mlx.core as mx

        if self._mmap_embed is not None:
            return self._mmap_embed(tokens)
        if self.emb_quant:
            return mx.dequantize(
                self.emb_w[tokens],
                self.emb_s[tokens],
                self.emb_b[tokens],
                group_size=self.emb_gs,
                bits=self.emb_bits,
                mode="affine",
                dtype=mx.bfloat16,
            )
        return self.emb_w[tokens].astype(mx.bfloat16)

    def _can_use_metal_kernels(self, mx: Any) -> bool:
        if self._kernels is None:
            return False
        if not bool(getattr(self, "_kernels_are_metal", False)):
            return True
        return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)

    def rms_f16(self, h: Any, w: Any) -> Any:
        import mlx.core as mx

        if not self._can_use_metal_kernels(mx) or "rmsnorm_bf16_to_f16" not in self._kernels:
            return mx.fast.rms_norm(h, w, self.eps).astype(mx.float16)
        shape = h.shape
        n_tok = int(math.prod(shape[:-1]))
        out = self._kernels["rmsnorm_bf16_to_f16"](
            inputs=[h.reshape(n_tok, self.H), w, self.eps_arr],
            grid=(n_tok * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tok, self.H)],
            output_dtypes=[mx.float16],
        )[0]
        return out.reshape(shape)

    def rms_f16_and_f32(self, h: Any, w: Any) -> tuple[Any, Any]:
        """Compute `fp16` expert input alongside `fp32` router input from one `bfloat16` RMSNorm pass."""
        import mlx.core as mx

        if (
            not self._can_use_metal_kernels(mx)
            or "rmsnorm_bf16_to_f16_f32" not in self._kernels
            or h.dtype != mx.bfloat16
            or w.dtype != mx.bfloat16
        ):
            out_f32 = mx.fast.rms_norm(h.astype(mx.float32), w.astype(mx.float32), self.eps)
            return out_f32.astype(mx.float16), out_f32
        shape = h.shape
        n_tok = int(math.prod(shape[:-1]))
        out16, out32 = self._kernels["rmsnorm_bf16_to_f16_f32"](  # guard: allow-fp32
            inputs=[h.reshape(n_tok, self.H), w, self.eps_arr],
            grid=(n_tok * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tok, self.H), (n_tok, self.H)],
            output_dtypes=[mx.float16, mx.float32],
        )
        return out16.reshape(shape), out32.reshape(shape)

    def rms_bf16_and_f32(self, h: Any, w: Any) -> tuple[Any, Any]:
        """Compute exact `bfloat16` NAXTile expert input alongside `fp32` router input from one `bfloat16` RMSNorm pass."""
        import mlx.core as mx

        if (
            not self._can_use_metal_kernels(mx)
            or "rmsnorm_bf16_to_bf16_f32" not in self._kernels
            or h.dtype != mx.bfloat16
            or w.dtype != mx.bfloat16
        ):
            out_f32 = mx.fast.rms_norm(h.astype(mx.float32), w.astype(mx.float32), self.eps)
            return out_f32.astype(mx.bfloat16), out_f32
        shape = h.shape
        n_tok = int(math.prod(shape[:-1]))
        out_bf16, out_f32 = self._kernels["rmsnorm_bf16_to_bf16_f32"](  # guard: allow-fp32
            inputs=[mx.contiguous(h.reshape(n_tok, self.H)), mx.contiguous(w), self.eps_arr],
            grid=(n_tok * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tok, self.H), (n_tok, self.H)],
            output_dtypes=[mx.bfloat16, mx.float32],
        )
        return out_bf16.reshape(shape), out_f32.reshape(shape)

    def _route_f32(self, h: Any, ld: dict[str, Any]) -> tuple[Any, Any, Any]:
        """Compute `(pn, topk_inds, topk_scores_f32)` with exact `float32` router projection + softmax."""
        import mlx.core as mx
        from fast_shared.moe_router_metal import moe_gate_logits_fp32

        n_tok = int(math.prod(h.shape[:-1]))
        if n_tok > 1 and self._can_use_nax_moe(n_tok):
            pn, pn_f32 = self.rms_bf16_and_f32(h, ld["pa_ln"])
        else:
            pn, pn_f32 = self.rms_f16_and_f32(h, ld["pa_ln"])
        bias_f32 = ld["r_bias_f32"] if ld.get("r_bias_f32") is not None else ld["r_bias"].astype(mx.float32)
        if ld["r_quant"]:
            if not ld.get("_r_quant_checked", False):
                _check_quantized_router_guard(
                    "mlp.router",
                    bits=int(ld.get("r_bits", 0)),
                    allow_quantized_router=bool(getattr(self, "allow_quantized_router", True)),
                    stacklevel=2,
                )
                ld["_r_quant_checked"] = True
            rl = (
                mx.quantized_matmul(
                    pn_f32,
                    ld["r_w"],
                    ld["r_s"],
                    ld["r_b"],
                    transpose=True,
                    group_size=ld["r_gs"],
                    bits=ld["r_bits"],
                    mode="affine",
                )
                + bias_f32
            )
        else:
            rl = moe_gate_logits_fp32(pn_f32, ld["r_w"], bias=bias_f32)
        inds, scores = self._route_c(rl.reshape(-1, self.num_local_experts))
        return pn, inds, scores

    def _make_swa_additive_mask(self, l_q: int, kv_len: int, dtype: Any) -> Any:
        """Build `Apple10` SWA-128 additive mask in `dtype` (or `'causal'` when `kv_len <= swa`)."""
        import mlx.core as mx

        if kv_len <= self.swa:
            return "causal"
        swa_offset = kv_len - l_q
        q_pos = mx.arange(swa_offset, swa_offset + l_q, dtype=mx.int32)[:, None]
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, :]
        diff = q_pos - k_pos
        valid = (diff >= 0) & (diff < self.swa)
        return mx.where(valid, mx.array(0.0, dtype=dtype), mx.array(-float("inf"), dtype=dtype))

    def _resolve_prefill_chunk(
        self,
        total_tokens: int,
        *,
        prefill_chunk_size: int | None = None,
    ) -> int:
        """Resolve bounded prefill chunk size (<= 1024 default -> <= 4.5 MiB SWA-128 mask)."""
        if prefill_chunk_size is not None:
            return max(1, int(prefill_chunk_size))
        from fast_shared.runtime_lessons import resolve_prefill_chunk_size

        is_low_ram = False
        try:
            phys_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
            is_low_ram = 0 < phys_bytes <= (32 << 30)
        except Exception:
            is_low_ram = False
        return resolve_prefill_chunk_size(
            total_tokens=int(total_tokens),
            is_apple10=bool(getattr(self, "_is_m5_nax_moe", False)),
            is_low_ram=is_low_ram,
            is_moe=True,
            hidden_size=int(self.H),
            env_var="FAST_GPT_OSS_PREFILL_CHUNK",
            low_ram_chunk=1024,
            high_ram_chunk=1024,
        )

    def _swa_prefill_attn(self, q: Any, k_att: Any, v_att: Any, ld: dict[str, Any]) -> Any:
        """Route `Apple10` (`NAX`) SWA prefill to `mx.fast.scaled_dot_product_attention(..., sinks=...)`
        (tiled <= 1024 Q tokens so `swa_mask` stays <= [1024, 1152] <= 4.5 MiB) while keeping
        `Apple9` M4 `swa128_prefill_mma` intact."""
        import mlx.core as mx

        l_q = int(q.shape[2])
        kv_len = int(k_att.shape[2])
        if self._is_m5_nax_moe or self._kernels is None:
            max_tile = 1024
            if l_q > max_tile:
                swa_offset = kv_len - l_q
                parts: list[Any] = []
                for q0 in range(0, l_q, max_tile):
                    q1 = min(l_q, q0 + max_tile)
                    k_start = max(0, swa_offset + q0 - (self.swa - 1))
                    k_end = swa_offset + q1
                    q_sub = q[:, :, q0:q1, :]
                    k_sub = k_att[:, :, k_start:k_end, :]
                    v_sub = v_att[:, :, k_start:k_end, :]
                    m_sub = self._make_swa_additive_mask(q1 - q0, k_end - k_start, q.dtype)
                    parts.append(
                        mx.fast.scaled_dot_product_attention(
                            q_sub, k_sub, v_sub, scale=self.scale, mask=m_sub, sinks=ld["sinks_f16"]
                        )
                    )
                return mx.concatenate(parts, axis=2)
            swa_mask = self._make_swa_additive_mask(l_q, kv_len, q.dtype)
            return mx.fast.scaled_dot_product_attention(
                q, k_att, v_att, scale=self.scale, mask=swa_mask, sinks=ld["sinks_f16"]
            )
        swa_offset = kv_len - l_q
        p_arr = mx.array([l_q, kv_len, swa_offset, self.swa, self.scale_u32], dtype=mx.uint32)
        q_c = mx.contiguous(q)
        k_c = mx.contiguous(k_att)
        v_c = mx.contiguous(v_att)
        return self.kernels["swa128_prefill_mma"](
            inputs=[q_c, k_c, v_c, ld["sinks_f32"], p_arr],
            grid=(((l_q + 7) // 8) * 256, self.n_kv, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, self.n_q, l_q, self.hd)],
            output_dtypes=[mx.float16],
        )[0]

    def _moe_tile_mpp_chunk(
        self,
        pn_2d: Any,
        h_2d: Any,
        inds_2d: Any,
        scores_2d: Any,
        ld: dict[str, Any],
    ) -> Any:
        """Single-launch Hybrid Hot-MPP + Cold-QMV MoE residual update with tight cold grid (`Apple9` fast path)."""
        import mlx.core as mx

        n_tok = int(pn_2d.shape[0])
        n_assign = n_tok * 4
        hot_thresh = int(self._moe_hot_threshold)
        max_hot = max_hot_tiles(n_assign, self.num_local_experts, hot_thresh)
        max_cold = max_cold_tiles(n_assign, self.num_local_experts)
        grid_y = max_total_moe_tiles(n_assign, self.num_local_experts, 32)
        hot_meta_len = max(1, max_hot) * 3
        cold_meta_len = max(1, max_cold) * 3
        ntok_arr = mx.array([n_tok], dtype=mx.uint32)
        bt_tg = 32 if (n_tok <= 8 and self.num_local_experts <= 32) else 256

        tok_idx, slot_idx, rweights, hot_meta, cold_meta, meta_counts = self.kernels["moe_build_tiles"](  # guard: allow-fp32
            inputs=[inds_2d.astype(mx.uint32), scores_2d.astype(mx.float32), ntok_arr],
            grid=(bt_tg, 1, 1),
            threadgroup=(bt_tg, 1, 1),
            output_shapes=[(n_assign,), (n_assign,), (n_assign,), (hot_meta_len,), (cold_meta_len,), (2,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.float32, mx.uint32, mx.uint32, mx.uint32],
        )
        mid = self.kernels["moe_batch_gu_unified"](
            inputs=[pn_2d, tok_idx, ld["gu_w"], ld["gu_s"], ld["gu_bias"], hot_meta, cold_meta, meta_counts],
            grid=((self.d_ff // 8) * 128, grid_y, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_assign, self.d_ff)],
            output_dtypes=[mx.float16],
        )[0]
        y_slots = self.kernels["moe_batch_dn_unified"](  # guard: allow-fp32
            inputs=[mid, slot_idx, rweights, ld["dn_w"], ld["dn_s"], ld["dn_bias"], hot_meta, cold_meta, meta_counts],
            grid=((self.H // 16) * 128, grid_y, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tok, 4, self.H)],
            output_dtypes=[mx.float32],
        )[0]
        red_gx = (((self.H // 4) + 31) // 32) * 32
        return self.kernels["moe_reduce4_resid_bf16"](
            inputs=[y_slots, h_2d],
            grid=(red_gx, n_tok, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(n_tok, self.H)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def _moe_gather_qmm_nax(
        self,
        pn_2d: Any,
        h_2d: Any,
        inds_2d: Any,
        scores_2d: Any,
        ld: dict[str, Any],
    ) -> Any:
        """Apple10 (`M5 NAX`) sorted `gather_qmm` MoE path (`n_tok >= 2`, `lhs_indices = ord_i // 4`, `-75%` gather writes)."""
        import mlx.core as mx

        n_tok = int(pn_2d.shape[0])
        fl = inds_2d.reshape(-1)
        ord_i = mx.argsort(fl)
        inv_i = mx.argsort(ord_i)
        sorted_exp = fl[ord_i].astype(mx.uint32)
        lhs_idx = (ord_i // 4).astype(mx.uint32)
        gu = mx.gather_qmm(
            pn_2d.reshape(n_tok, 1, self.H),
            ld["gu_w"],
            ld["gu_s"],
            lhs_indices=lhs_idx,
            rhs_indices=sorted_exp,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
            sorted_indices=True,
        )
        gu_bias = ld["gu_bias"][sorted_exp]
        if gu_bias.dtype != gu.dtype:
            gu_bias = gu_bias.astype(gu.dtype)
        act = self._swiglu_c(gu.reshape(-1, 2 * self.d_ff), gu_bias).reshape(
            4 * n_tok, 1, self.d_ff
        )
        y = mx.gather_qmm(  # guard: allow-lhs-indices
            act,
            ld["dn_w"],
            ld["dn_s"],
            rhs_indices=sorted_exp,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
            sorted_indices=True,
        )
        dn_bias = ld["dn_bias"][sorted_exp]
        if dn_bias.dtype != y.dtype:
            dn_bias = dn_bias.astype(y.dtype)
        return self._nax_moe_combine_c(h_2d, y.reshape(-1, self.H), dn_bias, inv_i, scores_2d)

    def _nax_params_u32(self, n_tok: int, bm: int) -> Any:
        import mlx.core as mx

        cache = getattr(self, "_nax_params_cache", None)
        if cache is None:
            cache = {}
            self._nax_params_cache = cache
        key = (int(n_tok), int(bm))
        arr = cache.get(key)
        if arr is None:
            if len(cache) >= 128:
                cache.clear()
            arr = mx.array([int(n_tok), int(bm)], dtype=mx.uint32)
            cache[key] = arr
        return arr

    def _can_use_nax_moe(self, n_tok: int) -> bool:
        """Return True when Apple10 exact-`bfloat` `BK=64` `NAXTile` MoE kernels are compiled and profitable."""
        if getattr(self, "is_omx_xort", False):
            return False
        if not getattr(self, "_is_m5_nax_moe", False):
            return False
        kernels = self._kernels
        if kernels is None:
            return False
        min_tok = int(getattr(self, "_moe_nax_min_tokens", MOE_NAX_MIN_TOKENS))
        if int(n_tok) < min_tok:
            return False
        if (
            self.H % 64 != 0
            or self.d_ff % 64 != 0
            or not (1 <= self.num_local_experts <= 256)
            or int(getattr(self, "num_experts_per_tok", 4)) != 4
        ):
            return False
        default_bm64_min = max(MOE_NAX_BM64_MIN_TOKENS, 6 * int(getattr(self, "num_local_experts", 32)))
        bm64_min = int(getattr(self, "_moe_nax_bm64_min_tokens", default_bm64_min))
        gu_key = "moe_gu_swiglu_nax_bm64_bn32" if int(n_tok) >= bm64_min else "moe_gu_swiglu_nax_bm32_bn16"
        dn_key = "moe_dn_nax_bm64" if int(n_tok) >= bm64_min else "moe_dn_nax_bm32"
        return (
            "moe_build_nax_tiles" in kernels
            and gu_key in kernels
            and dn_key in kernels
            and "moe_reduce4_resid_bf16" in kernels
        )

    def _default_moe_nax_min_tokens(self) -> int:
        # Base M5 paired ABBA crossover: E=32 wins at B>=24 (1.15x-1.21x), while E=128 stays faster on
        # grouped QMV through B=32 (0.78x-0.97x) and crosses over cleanly to NAXTile at B>=48 (0.97x-1.18x).
        is_xort = (
            getattr(self, "_use_xort_nax", False)
            or getattr(self, "_use_xort3_nax", False)
            or getattr(self, "_use_mixed_xort32_nax", False)
        )
        if is_xort and int(getattr(self, "num_local_experts", 32)) >= 128:
            return max(MOE_NAX_MIN_TOKENS, 48)
        return MOE_NAX_MIN_TOKENS

    def _nax_nhot_u32(self, n_hot: int) -> Any:
        import mlx.core as mx

        cache = getattr(self, "_nax_nhot_cache", None)
        if cache is None:
            cache = {}
            self._nax_nhot_cache = cache
        key = int(n_hot)
        arr = cache.get(key)
        if arr is None:
            if len(cache) >= 256:
                cache.clear()
            arr = mx.array([key], dtype=mx.uint32)
            cache[key] = arr
        return arr

    def _nax_dummy_u32(self) -> Any:
        import mlx.core as mx

        arr = getattr(self, "_nax_dummy_u32_arr", None)
        if arr is None:
            arr = mx.zeros((1,), dtype=mx.uint32)
            self._nax_dummy_u32_arr = arr
        return arr

    def _moe_nax_tile(
        self,
        pn_2d: Any,
        h_2d: Any,
        inds_2d: Any,
        scores_2d: Any,
        ld: dict[str, Any],
    ) -> Any:
        """Apply four routed experts using Apple10 matrix tiles for MXFP4, uniform L12, or mixed oMX-XORT32 weights."""
        import mlx.core as mx

        n_tok = int(pn_2d.shape[0])
        n_assign = n_tok * 4
        default_bm64_min = max(MOE_NAX_BM64_MIN_TOKENS, 6 * int(getattr(self, "num_local_experts", 32)))
        bm64_min = int(getattr(self, "_moe_nax_bm64_min_tokens", default_bm64_min))
        use_bm64 = n_tok >= bm64_min
        bm = 64 if use_bm64 else 32
        gu_key = "moe_gu_swiglu_nax_bm64_bn32" if use_bm64 else "moe_gu_swiglu_nax_bm32_bn16"
        dn_key = "moe_dn_nax_bm64" if use_bm64 else "moe_dn_nax_bm32"
        moe = ld.get("omx_moe")
        is_mixed = False
        palette = ()
        if moe is None:
            gu_w, gu_s = ld["gu_w"], ld["gu_s"]
            dn_w, dn_s = ld["dn_w"], ld["dn_s"]
            gu_bias, dn_bias = ld["gu_bias"], ld["dn_bias"]
            dtype = mx.bfloat16
        else:
            if moe.gu_bias is None or moe.dn_bias is None:
                raise ValueError("XORT NAXTile requires non-None moe.gu_bias and moe.dn_bias")
            cfg = getattr(self, "config", None)
            expected_limit = float(cfg.swiglu_limit) if cfg is not None else 7.0
            expected_alpha = float(cfg.swiglu_alpha) if cfg is not None else 1.702
            if not (
                math.isfinite(float(moe.swiglu_limit))
                and math.isfinite(float(moe.swiglu_alpha))
                and math.isclose(float(moe.swiglu_limit), expected_limit, rel_tol=0.0, abs_tol=1e-6)
                and math.isclose(float(moe.swiglu_alpha), expected_alpha, rel_tol=0.0, abs_tol=1e-6)
            ):
                raise ValueError(
                    f"XORT NAXTile swiglu_limit/alpha mismatch: "
                    f"moe=({moe.swiglu_limit}, {moe.swiglu_alpha}) vs expected=({expected_limit}, {expected_alpha})"
                )
            gu_bias, dn_bias = moe.gu_bias, moe.dn_bias
            if getattr(self, "_use_mixed_xort32_nax", False):
                from fast_shared.xor_trellis_metal import _get_pal256_f16_dev
                from fast_shared.xort3_metal import _get_pal1024_f16_dev

                if isinstance(moe.n_hot, bool) or not (0 <= int(moe.n_hot) <= int(self.num_local_experts)):
                    raise ValueError(f"Mixed XORT32 NAXTile invalid n_hot={moe.n_hot!r} for E={self.num_local_experts}")
                n_hot = int(moe.n_hot)
                e_cold = int(self.num_local_experts) - n_hot
                if n_hot > 0 and any(t is None for t in (moe.gu_w_hot, moe.gu_s_hot, moe.dn_w_hot, moe.dn_s_hot)):
                    raise ValueError(f"Mixed XORT32 NAXTile missing hot tensors for n_hot={n_hot}")
                if e_cold > 0 and any(
                    t is None for t in (moe.gu_xort_packed, moe.gu_xort_meta, moe.dn_xort_packed, moe.dn_xort_meta)
                ):
                    raise ValueError(f"Mixed XORT32 NAXTile missing cold tensors for e_cold={e_cold}")
                is_mixed = True
                gu_key += "_mixed_xort32_l12"
                dn_key += "_mixed_xort32_l12"
                dummy = self._nax_dummy_u32()
                nh_arr = self._nax_nhot_u32(n_hot)
                pal3 = _get_pal1024_f16_dev(mx)
                pal2 = _get_pal256_f16_dev(mx)
                wh_gu = moe.gu_w_hot if moe.gu_w_hot is not None else dummy
                sh_gu = moe.gu_s_hot if moe.gu_s_hot is not None else dummy
                wc_gu = moe.gu_xort_packed if moe.gu_xort_packed is not None else dummy
                sc_gu = moe.gu_xort_meta if moe.gu_xort_meta is not None else dummy
                wh_dn = moe.dn_w_hot if moe.dn_w_hot is not None else dummy
                sh_dn = moe.dn_s_hot if moe.dn_s_hot is not None else dummy
                wc_dn = moe.dn_xort_packed if moe.dn_xort_packed is not None else dummy
                sc_dn = moe.dn_xort_meta if moe.dn_xort_meta is not None else dummy
                dtype = mx.float16
            elif getattr(self, "_use_xort3_nax", False):
                from fast_shared.xort3_metal import _get_pal1024_f16_dev

                gu_key += "_xort3_l12"
                dn_key += "_xort3_l12"
                gu_w, gu_s = moe.gu_w_hot, moe.gu_s_hot
                dn_w, dn_s = moe.dn_w_hot, moe.dn_s_hot
                palette = (_get_pal1024_f16_dev(mx),)
                dtype = mx.float16
            else:
                gu_key += "_xort_l12"
                dn_key += "_xort_l12"
                gu_w, gu_s = moe.gu_xort_packed, moe.gu_xort_meta
                dn_w, dn_s = moe.dn_xort_packed, moe.dn_xort_meta
                dtype = mx.float16
        gu_bn_eff = 32 if use_bm64 else 16
        gu_threads = 128 if use_bm64 else 64
        max_t = max_nax_tiles(n_assign, self.num_local_experts, bm)
        params = self._nax_params_u32(n_tok, bm)

        x = pn_2d.astype(dtype)
        h_bf16 = h_2d if h_2d.dtype == mx.bfloat16 else h_2d.astype(mx.bfloat16)
        inds_u32 = inds_2d if inds_2d.dtype == mx.uint32 else inds_2d.astype(mx.uint32)
        scores_f32 = scores_2d if scores_2d.dtype == mx.float32 else scores_2d.astype(mx.float32)

        kernels = self.kernels
        tok_idx, slot_idx, rweights, tile_meta, tile_cnt = kernels["moe_build_nax_tiles"](  # guard: allow-fp32
            inputs=[inds_u32, scores_f32, params],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n_assign,), (n_assign,), (n_assign,), (max_t * 3,), (1,)],
            output_dtypes=[mx.uint32, mx.uint32, mx.float32, mx.uint32, mx.uint32],
        )
        if is_mixed:
            gu_in = [x, tok_idx, wh_gu, sh_gu, wc_gu, sc_gu, gu_bias, tile_meta, tile_cnt, nh_arr, pal3, pal2]
        else:
            gu_in = [x, tok_idx, gu_w, gu_s, gu_bias, tile_meta, tile_cnt, *palette]
        mid = kernels[gu_key](
            inputs=gu_in,
            grid=(((self.d_ff + gu_bn_eff - 1) // gu_bn_eff) * gu_threads, max_t, 1),
            threadgroup=(gu_threads, 1, 1),
            output_shapes=[(n_assign, self.d_ff)],
            output_dtypes=[dtype],
        )[0]
        if is_mixed:
            dn_in = [mid, slot_idx, rweights, wh_dn, sh_dn, wc_dn, sc_dn, dn_bias, tile_meta, tile_cnt, nh_arr, pal3, pal2]
        else:
            dn_in = [mid, slot_idx, rweights, dn_w, dn_s, dn_bias, tile_meta, tile_cnt, *palette]
        y_slots = kernels[dn_key](  # guard: allow-fp32
            inputs=dn_in,
            grid=(((self.H + 63) // 64) * 128, max_t, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tok, 4, self.H)],
            output_dtypes=[mx.float32],
        )[0]
        red_gx = (((self.H // 4) + 31) // 32) * 32
        return kernels["moe_reduce4_resid_bf16"](
            inputs=[y_slots, h_bf16],
            grid=(red_gx, n_tok, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(n_tok, self.H)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def _moe_forward(
        self,
        pn_2d: Any,
        h_2d: Any,
        inds_2d: Any,
        scores_2d: Any,
        ld: dict[str, Any],
    ) -> Any:
        """Apply the packed expert, Apple10 matrix tile, or Apple9 hot/cold expert path."""
        import mlx.core as mx

        n_tok = int(pn_2d.shape[0])
        omx_moe = ld.get("omx_moe")
        if omx_moe is not None:
            use_nax = (
                getattr(self, "_use_xort_nax", False)
                or getattr(self, "_use_xort3_nax", False)
                or getattr(self, "_use_mixed_xort32_nax", False)
            )
            min_nax_tok = int(getattr(self, "_moe_nax_min_tokens", self._default_moe_nax_min_tokens()))
            if use_nax and self._kernels is not None and n_tok >= min_nax_tok:
                # Limit routed intermediates on very long prompts.
                outputs = [
                    self._moe_nax_tile(pn_2d[i:i + 1024], h_2d[i:i + 1024],
                                       inds_2d[i:i + 1024], scores_2d[i:i + 1024], ld)
                    for i in range(0, n_tok, 1024)
                ]
                return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=0)
            window_chunk = 128
            if n_tok > window_chunk and getattr(self, "_use_xort_windowed_prefill", False):
                from fast_shared.moe_xort_mixed_metal import resolve_prefill_dequant_min_m

                # Very short trailing windows use the decode kernels in the reference.
                eff_min_m = resolve_prefill_dequant_min_m(
                    None,
                    e_cold=self.num_local_experts,
                    top_k=self.num_experts_per_tok,
                    n_hot=0,
                )
                tail = n_tok % window_chunk
                wide_end = n_tok - tail if 0 < tail < eff_min_m else n_tok
                outputs = []
                for start in range(0, wide_end, 1024):
                    span = slice(start, min(start + 1024, wide_end))
                    outputs.append(omx_moe(pn_2d[span], inds_2d[span], scores_2d[span],
                                           residual=h_2d[span], prefill_routing_window=window_chunk,
                                           prefill_dequant_min_m=eff_min_m))
                if wide_end < n_tok:
                    outputs.append(omx_moe(pn_2d[wide_end:], inds_2d[wide_end:],
                                           scores_2d[wide_end:], residual=h_2d[wide_end:],
                                           prefill_dequant_min_m=eff_min_m))
                return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=0)
            omx_chunk = 1024
            if n_tok <= omx_chunk:
                top_k = int(getattr(self, "num_experts_per_tok", 4))
                if 2 <= n_tok and n_tok * top_k <= 256:
                    return omx_moe(pn_2d, inds_2d, scores_2d, residual=h_2d, group_decode_tasks=True)
                return omx_moe(pn_2d, inds_2d, scores_2d, residual=h_2d)
            outs_omx: list[Any] = []
            for s0 in range(0, n_tok, omx_chunk):
                s1 = min(n_tok, s0 + omx_chunk)
                outs_omx.append(
                    omx_moe(
                        pn_2d[s0:s1],
                        inds_2d[s0:s1],
                        scores_2d[s0:s1],
                        residual=h_2d[s0:s1],
                    )
                )
            return mx.concatenate(outs_omx, axis=0)

        if self._kernels is None:
            return self._moe_gather_qmm_nax(pn_2d, h_2d, inds_2d, scores_2d, ld)

        if self._can_use_nax_moe(n_tok):
            return self._moe_nax_tile(pn_2d, h_2d, inds_2d, scores_2d, ld)

        chunk = int(self._moe_tile_chunk_tokens)
        if n_tok <= chunk:
            return self._moe_tile_mpp_chunk(pn_2d, h_2d, inds_2d, scores_2d, ld)

        outs = []
        for s0 in range(0, n_tok, chunk):
            s1 = min(n_tok, s0 + chunk)
            outs.append(
                self._moe_tile_mpp_chunk(
                    pn_2d[s0:s1],
                    h_2d[s0:s1],
                    inds_2d[s0:s1],
                    scores_2d[s0:s1],
                    ld,
                )
            )
        return mx.concatenate(outs, axis=0)

    def _get_rope_w_u32(self) -> Any:
        w = getattr(self, "rope_w_u32", None)
        if w is None:
            cfg = getattr(self, "config", None)
            if cfg is not None and all(
                hasattr(cfg, attr)
                for attr in (
                    "head_dim",
                    "rope_theta",
                    "rope_factor",
                    "rope_orig_ctx",
                    "rope_beta_fast",
                    "rope_beta_slow",
                )
            ):
                _, w, _ = make_yarn_rope_q064(
                    dims=int(getattr(self, "hd", cfg.head_dim)),
                    base=float(cfg.rope_theta),
                    factor=float(cfg.rope_factor),
                    orig_ctx=int(cfg.rope_orig_ctx),
                    beta_fast=float(cfg.rope_beta_fast),
                    beta_slow=float(cfg.rope_beta_slow),
                )
            else:
                import mlx.core as mx
                from fast_shared.rope_q064 import build_rope_q064_table

                freqs_f64 = np.asarray(self.rope_freqs, dtype=np.float64)
                inv_f64 = np.where(freqs_f64 != 0.0, 1.0 / freqs_f64, 0.0)
                _, w_u32_np = build_rope_q064_table(inv_f64, exact_decimal=True)
                w = mx.array(w_u32_np, dtype=mx.uint32)
            self.rope_w_u32 = w
        return w

    def _apply_rope(self, q: Any, k: Any, offset: int) -> tuple[Any, Any]:
        import mlx.core as mx

        if self.rope_mscale != 1.0:
            q = q * mx.array(self.rope_mscale, dtype=q.dtype)
            k = k * mx.array(self.rope_mscale, dtype=k.dtype)
        q = mx.fast.rope(
            q, self.hd, traditional=False, base=None, scale=1.0, offset=offset, freqs=self.rope_freqs
        )
        k = mx.fast.rope(
            k, self.hd, traditional=False, base=None, scale=1.0, offset=offset, freqs=self.rope_freqs
        )
        return q, k

    def _resolve_b1_kv_mode(self, max_full_len: int, kv_mode: str = "auto") -> str:
        mode = str(kv_mode).strip().lower()
        if mode == "auto":
            return "q4_quarot" if (self.is_omx_xort and int(max_full_len) >= 32768) else "fp16"
        if mode in ("fp16", "bf16", "none", "off", "false", "0"):
            return "fp16"
        if mode in ("q4_quarot", "q4", "quarot", "kv_q4", "kv_q4_quarot"):
            return "q4_quarot"
        if mode in ("q8", "i8", "int8", "kv_q8", "kv_i8"):
            return "q8"
        raise ValueError(
            f"Unsupported kv_mode={kv_mode!r}; expected 'auto', 'fp16', 'q4_quarot', or 'q8'"
        )

    def make_b1_cache(
        self,
        max_full_len: int,
        *,
        kv_mode: str = "auto",
    ) -> list[dict[str, Any]]:
        """Allocate `B=1` KV cache (FP16 SWA-128 always; FP16 or `q4_quarot`+Sink8+Hot32 on Full-Attn)."""
        import mlx.core as mx

        eff_kv_mode = self._resolve_b1_kv_mode(max_full_len, kv_mode)
        if eff_kv_mode == "q4_quarot" and (self.hd % 64 != 0):
            raise ValueError(f"q4_quarot requires head_dim % 64 == 0, got head_dim={self.hd}")

        c: list[dict[str, Any]] = []
        eff_full = max(1, int(max_full_len))
        to_eval: list[Any] = []
        if eff_kv_mode in ("q4_quarot", "q8"):
            from fast_shared.kv_quant import QuantizedKVCache, get_hadamard_bank

            use_qr = eff_kv_mode == "q4_quarot"
            bank = get_hadamard_bank(self.hd) if use_qr else None
        else:
            QuantizedKVCache = None
            use_qr = False
            bank = None

        for lt in self.layer_types:
            is_full = lt == "full_attention"
            if is_full and QuantizedKVCache is not None:
                qc = QuantizedKVCache(
                    bits=4 if use_qr else 8,
                    group_size=64,
                    use_quarot=use_qr,
                    bf16_window=use_qr,
                    n_sinks=8 if use_qr else 0,
                    n_hot=32 if use_qr else 0,
                )
                c.append(
                    {
                        "k": None,
                        "v": None,
                        "qcache": qc,
                        "quarot_bank": bank,
                        "kv_mode": eff_kv_mode,
                        "pos": 0,
                        "idx": 0,
                        "cap": eff_full,
                        "is_full": True,
                    }
                )
            else:
                cap = eff_full if is_full else self.swa
                k = mx.zeros((1, self.n_kv, cap, self.hd), dtype=mx.float16)
                v = mx.zeros((1, self.n_kv, cap, self.hd), dtype=mx.float16)
                to_eval.extend((k, v))
                c.append(
                    {
                        "k": k,
                        "v": v,
                        "pos": 0,
                        "idx": 0,
                        "cap": cap,
                        "is_full": is_full,
                        "kv_mode": "fp16",
                    }
                )
        if to_eval:
            mx.eval(*to_eval)  # guard: allow-eval
        return c

    def snapshot_b1_swa_slots(
        self,
        cache: Sequence[dict[str, Any]],
        k_spec: int = 0,
    ) -> dict[int, dict[str, Any]]:
        """Method wrapper around :func:`snapshot_b1_swa_slots`."""
        return snapshot_b1_swa_slots(cache, k_spec=k_spec)

    def rewind_b1_cache(
        self,
        cache: Sequence[dict[str, Any]],
        new_pos: int,
        swa_backup: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        """Method wrapper around :func:`rewind_b1_cache`."""
        rewind_b1_cache(cache, new_pos, swa_backup=swa_backup)

    def _full_attn_qcache_step(
        self,
        q: Any,
        k: Any,
        v: Any,
        lc: dict[str, Any],
        ld: dict[str, Any],
        *,
        mask: str | None,
    ) -> Any:
        import mlx.core as mx

        qc = lc["qcache"]
        bank = lc.get("quarot_bank")
        if bank is not None:
            q_in = bank.transform(q)
            k_in = bank.transform(k)
            v_in = bank.transform(v)
        else:
            q_in, k_in, v_in = q, k, v
        att = qc.attend(
            q_in,
            k_in,
            v_in,
            scale=self.scale,
            mask=mask,
            use_apple10_force_fused=bool(self._is_m5_nax_moe),
            sinks=ld["sinks_f32"],
        )
        if bank is not None:
            att = bank.transform(att, inverse=True)
        lc["pos"] = int(qc.offset)
        return att if att.dtype == mx.float16 else att.astype(mx.float16)

    def _forward_b1_single_chunk(
        self,
        tokens: Any,
        cache: list[dict[str, Any]],
        *,
        last_only: bool = True,
        skip_lm_head: bool = False,
    ) -> Any:
        import mlx.core as mx

        _, l_seq = tokens.shape
        h = self.embed(tokens)

        for li, ld in enumerate(self.layers):
            xn = self.rms_f16(h, ld["in_ln"])
            qkv = self._linear(
                xn,
                ld["qkv_w"],
                ld["qkv_s"],
                ld["qkv_b"],
                is_quant=ld["qkv_quant"],
                bits=ld["qkv_bits"],
                group_size=ld["qkv_gs"],
                bias=ld["qkv_bias"],
            )
            q, k, v = mx.split(qkv, self.qkv_split_idx, axis=-1)
            q = q.reshape(1, l_seq, self.n_q, self.hd).transpose(0, 2, 1, 3)
            k = k.reshape(1, l_seq, self.n_kv, self.hd).transpose(0, 2, 1, 3)
            v = v.reshape(1, l_seq, self.n_kv, self.hd).transpose(0, 2, 1, 3)

            lc = cache[li]
            offset = int(lc["pos"])
            q, k = self._apply_rope(q, k, offset=offset)

            if lc["is_full"]:
                if lc.get("qcache") is not None:
                    att = self._full_attn_qcache_step(q, k, v, lc, ld, mask="causal")
                else:
                    lc["k"][:, :, offset : offset + l_seq, :] = k
                    lc["v"][:, :, offset : offset + l_seq, :] = v
                    lc["pos"] = offset + l_seq
                    k_att = lc["k"][:, :, : offset + l_seq, :]
                    v_att = lc["v"][:, :, : offset + l_seq, :]
                    att = mx.fast.scaled_dot_product_attention(
                        q, k_att, v_att, scale=self.scale, mask="causal", sinks=ld["sinks_f16"]
                    )
            else:
                cap = int(lc["cap"])
                end_pos = offset + l_seq
                if offset == 0:
                    k_att, v_att = k, v
                else:
                    valid = min(offset, cap)
                    ring_idx = mx.arange(lc["idx"] - valid, lc["idx"], dtype=mx.int32) % cap
                    k_att = mx.concatenate([lc["k"][:, :, ring_idx, :], k], axis=2)
                    v_att = mx.concatenate([lc["v"][:, :, ring_idx, :], v], axis=2)

                n_tail = min(int(k_att.shape[2]), cap)
                lc["k"][:, :, :n_tail, :] = k_att[:, :, -n_tail:, :]
                lc["v"][:, :, :n_tail, :] = v_att[:, :, -n_tail:, :]
                lc["pos"] = end_pos
                lc["idx"] = n_tail
                att = self._swa_prefill_attn(q, k_att, v_att, ld)

            att_flat = att.transpose(0, 2, 1, 3).reshape(1, l_seq, self.q_dim)
            o_out = self._linear(
                att_flat,
                ld["o_w"],
                ld["o_s"],
                ld["o_b"],
                is_quant=ld["o_quant"],
                bits=ld["o_bits"],
                group_size=ld["o_gs"],
                bias=ld["o_bias"],
            )
            h = self._add_resid_bf16_c(h, o_out)

            pn, inds, scores = self._route_f32(h, ld)
            h = self._moe_forward(
                pn.reshape(l_seq, self.H),
                h.reshape(l_seq, self.H),
                inds.reshape(l_seq, self.num_experts_per_tok),
                scores.reshape(l_seq, self.num_experts_per_tok),
                ld,
            ).reshape(1, l_seq, self.H)

        if skip_lm_head:
            return None
        hf = self.rms_f16(h[:, -1:, :] if last_only else h, self.final_norm)
        self._last_hf_2d = hf.reshape(-1, self.H)[-1:]
        return self._linear(
            hf,
            self.lm_w,
            self.lm_s,
            self.lm_b,
            is_quant=self.lm_quant,
            bits=self.lm_bits,
            group_size=self.lm_gs,
        )

    def forward_b1(
        self,
        tokens: Any,
        cache: list[dict[str, Any]],
        last_only: bool = True,
        *,
        prefill_chunk_size: int | None = None,
    ) -> Any:
        """Exact `B=1` forward for both chunked prefill (`L>1`) and single-token decode (`L=1`)."""
        import mlx.core as mx

        b_sz, l_seq = tokens.shape
        if b_sz != 1:
            raise ValueError(f"forward_b1 requires B=1, got {b_sz}")

        if l_seq == 1:
            h = self.embed(tokens)
            has_qcache = any(lc.get("qcache") is not None for lc in cache)
            if self._fast_all_quant and not has_qcache:
                qmm = mx.quantized_matmul
                gmm = mx.gather_qmm
                sdpa = mx.fast.scaled_dot_product_attention
                mscale_f = self.rope_mscale
                mscale_arr = mx.array(mscale_f, dtype=mx.float16) if mscale_f != 1.0 else None
                for li, ld in enumerate(self.layers):
                    xn = self.rms_f16(h, ld["in_ln"])
                    qkv = qmm(xn, ld["qkv_w"], ld["qkv_s"], ld["qkv_b"], transpose=True, group_size=ld["qkv_gs"], bits=ld["qkv_bits"], mode="affine") + ld["qkv_bias"]
                    q, k, v = mx.split(qkv, self.qkv_split_idx, axis=-1)
                    q = q.reshape(1, 1, self.n_q, self.hd).transpose(0, 2, 1, 3)
                    k = k.reshape(1, 1, self.n_kv, self.hd).transpose(0, 2, 1, 3)
                    v = v.reshape(1, 1, self.n_kv, self.hd).transpose(0, 2, 1, 3)

                    lc = cache[li]
                    offset = lc["pos"]
                    if mscale_arr is not None:
                        q = q * mscale_arr
                        k = k * mscale_arr
                    q = mx.fast.rope(q, self.hd, traditional=False, base=None, scale=1.0, offset=offset, freqs=self.rope_freqs)
                    k = mx.fast.rope(k, self.hd, traditional=False, base=None, scale=1.0, offset=offset, freqs=self.rope_freqs)

                    if lc["is_full"]:
                        lc["k"][:, :, offset : offset + 1, :] = k
                        lc["v"][:, :, offset : offset + 1, :] = v
                        lc["pos"] = offset + 1
                        k_att = lc["k"][:, :, : offset + 1, :]
                        v_att = lc["v"][:, :, : offset + 1, :]
                    else:
                        cap = lc["cap"]
                        slot = lc["idx"] % cap
                        lc["k"][:, :, slot : slot + 1, :] = k
                        lc["v"][:, :, slot : slot + 1, :] = v
                        lc["pos"] = offset + 1
                        lc["idx"] += 1
                        valid = min(lc["pos"], cap)
                        k_att = lc["k"][:, :, :valid, :]
                        v_att = lc["v"][:, :, :valid, :]

                    att = sdpa(q, k_att, v_att, scale=self.scale, mask=None, sinks=ld["sinks_f16"])
                    att_1d = att.transpose(0, 2, 1, 3).reshape(1, 1, self.q_dim)
                    o_out = qmm(att_1d, ld["o_w"], ld["o_s"], ld["o_b"], transpose=True, group_size=ld["o_gs"], bits=ld["o_bits"], mode="affine") + ld["o_bias"]
                    h = self._add_resid_bf16_c(h, o_out)

                    pn, inds, scores = self._route_f32(h, ld)
                    omx_moe = ld.get("omx_moe")
                    if omx_moe is not None:
                        h = omx_moe(
                            pn.reshape(1, self.H),
                            inds.reshape(1, self.num_experts_per_tok),
                            scores.reshape(1, self.num_experts_per_tok),
                            residual=h.reshape(1, self.H),
                        ).reshape(1, 1, self.H)
                    else:
                        exp_ids = inds[0].astype(mx.uint32)
                        gu = gmm(pn.reshape(1, 1, 1, self.H), ld["gu_w"], ld["gu_s"], None, rhs_indices=exp_ids, transpose=True, group_size=32, bits=4, mode="mxfp4")
                        act = self._swiglu_c(gu.reshape(4, 2 * self.d_ff), ld["gu_bias"][exp_ids]).reshape(4, 1, 1, self.d_ff)
                        dn = gmm(act, ld["dn_w"], ld["dn_s"], None, lhs_indices=self._lidx4, rhs_indices=exp_ids, transpose=True, group_size=32, bits=4, mode="mxfp4")
                        h = self._b1_moe_combine_c(h, dn, ld["dn_bias"][exp_ids], scores)

                hf = self.rms_f16(h, self.final_norm)
                self._last_hf_2d = hf.reshape(-1, self.H)
                return qmm(hf, self.lm_w, self.lm_s, self.lm_b, transpose=True, group_size=self.lm_gs, bits=self.lm_bits, mode="affine")

            for li, ld in enumerate(self.layers):
                xn = self.rms_f16(h, ld["in_ln"])
                qkv = self._linear(
                    xn,
                    ld["qkv_w"],
                    ld["qkv_s"],
                    ld["qkv_b"],
                    is_quant=ld["qkv_quant"],
                    bits=ld["qkv_bits"],
                    group_size=ld["qkv_gs"],
                    bias=ld["qkv_bias"],
                )
                q, k, v = mx.split(qkv, self.qkv_split_idx, axis=-1)
                q = q.reshape(1, 1, self.n_q, self.hd).transpose(0, 2, 1, 3)
                k = k.reshape(1, 1, self.n_kv, self.hd).transpose(0, 2, 1, 3)
                v = v.reshape(1, 1, self.n_kv, self.hd).transpose(0, 2, 1, 3)

                lc = cache[li]
                offset = int(lc["pos"])
                q, k = self._apply_rope(q, k, offset=offset)

                if lc["is_full"]:
                    if lc.get("qcache") is not None:
                        att = self._full_attn_qcache_step(q, k, v, lc, ld, mask=None)
                    else:
                        lc["k"][:, :, offset : offset + 1, :] = k
                        lc["v"][:, :, offset : offset + 1, :] = v
                        lc["pos"] = offset + 1
                        k_att = lc["k"][:, :, : offset + 1, :]
                        v_att = lc["v"][:, :, : offset + 1, :]
                        att = mx.fast.scaled_dot_product_attention(
                            q, k_att, v_att, scale=self.scale, mask=None, sinks=ld["sinks_f16"]
                        )
                else:
                    cap = int(lc["cap"])
                    slot = int(lc["idx"]) % cap
                    lc["k"][:, :, slot : slot + 1, :] = k
                    lc["v"][:, :, slot : slot + 1, :] = v
                    lc["pos"] = offset + 1
                    lc["idx"] = int(lc["idx"]) + 1
                    valid = min(int(lc["pos"]), cap)
                    k_att = lc["k"][:, :, :valid, :]
                    v_att = lc["v"][:, :, :valid, :]
                    att = mx.fast.scaled_dot_product_attention(
                        q, k_att, v_att, scale=self.scale, mask=None, sinks=ld["sinks_f16"]
                    )

                att_1d = att.transpose(0, 2, 1, 3).reshape(1, 1, self.q_dim)
                o_out = self._linear(
                    att_1d,
                    ld["o_w"],
                    ld["o_s"],
                    ld["o_b"],
                    is_quant=ld["o_quant"],
                    bits=ld["o_bits"],
                    group_size=ld["o_gs"],
                    bias=ld["o_bias"],
                )
                h = self._add_resid_bf16_c(h, o_out)

                pn, inds, scores = self._route_f32(h, ld)
                omx_moe = ld.get("omx_moe")
                if omx_moe is not None:
                    h = omx_moe(
                        pn.reshape(1, self.H),
                        inds.reshape(1, self.num_experts_per_tok),
                        scores.reshape(1, self.num_experts_per_tok),
                        residual=h.reshape(1, self.H),
                    ).reshape(1, 1, self.H)
                else:
                    exp_ids = inds[0].astype(mx.uint32)
                    gu = mx.gather_qmm(  # guard: allow-lhs-indices guard: allow-unsorted-qmm
                        pn.reshape(1, 1, 1, self.H),
                        ld["gu_w"],
                        ld["gu_s"],
                        None,
                        rhs_indices=exp_ids,
                        transpose=True,
                        group_size=32,
                        bits=4,
                        mode="mxfp4",
                    )
                    act = self._swiglu_c(gu.reshape(4, 2 * self.d_ff), ld["gu_bias"][exp_ids]).reshape(
                        4, 1, 1, self.d_ff
                    )
                    dn = mx.gather_qmm(  # guard: allow-unsorted-qmm
                        act,
                        ld["dn_w"],
                        ld["dn_s"],
                        None,
                        lhs_indices=self._lidx4,
                        rhs_indices=exp_ids,
                        transpose=True,
                        group_size=32,
                        bits=4,
                        mode="mxfp4",
                    )
                    h = self._b1_moe_combine_c(h, dn, ld["dn_bias"][exp_ids], scores)

            hf = self.rms_f16(h, self.final_norm)
            self._last_hf_2d = hf.reshape(-1, self.H)
            return self._linear(
                hf,
                self.lm_w,
                self.lm_s,
                self.lm_b,
                is_quant=self.lm_quant,
                bits=self.lm_bits,
                group_size=self.lm_gs,
            )

        eff_chunk = self._resolve_prefill_chunk(l_seq, prefill_chunk_size=prefill_chunk_size)
        if l_seq <= eff_chunk:
            return self._forward_b1_single_chunk(
                tokens,
                cache,
                last_only=last_only,
                skip_lm_head=False,
            )

        # Multi-chunk prefill (`l_seq > eff_chunk`): keeps SWA-128 mask <= [1024, 1152] (<= 4.5 MiB)
        # and UMA-gates deferred BF16 sealing on Q4 QuantizedKVCache full-attention layers.
        qcache_entries = [(lc, lc["qcache"]) for lc in cache if lc.get("qcache") is not None]
        started_defer: list[tuple[dict[str, Any], Any]] = []
        bf16_kv_bytes = 0
        base_pos_by_layer = [int(lc["pos"]) for lc in cache]
        base_q_off_by_id = {id(qc): int(qc.offset) for _, qc in qcache_entries}
        had_sparse_by_id = {id(qc): (getattr(qc, "_sparse", None) is not None) for _, qc in qcache_entries}
        swa_backup: dict[int, dict[str, Any]] | None = None

        def _maybe_clear_defer_cache() -> None:
            if (
                bf16_kv_bytes >= _DEFER_SEAL_CLEAR_CACHE_MIN_BYTES
                and callable(getattr(mx, "clear_cache", None))
            ):
                mx.clear_cache()

        def _restore_non_defer_qcaches() -> None:
            started_ids = {id(qc) for _, qc in started_defer}
            for lc, qc in qcache_entries:
                if id(qc) in started_ids:
                    continue
                base_off = base_q_off_by_id[id(qc)]
                try:
                    if int(qc.offset) > base_off:
                        qc.rewind_to(base_off)
                        if getattr(qc, "is_placement_sparse", False) and getattr(qc, "_sparse", None) is not None:
                            try:
                                keep_toks = (
                                    int(qc.n_sealed)
                                    if getattr(qc, "has_bf16_window", True)
                                    else max(0, int(qc.offset) - int(getattr(qc, "shared_prefix_len", 0)))
                                )
                                if not had_sparse_by_id.get(id(qc), False) and keep_toks == 0:
                                    qc._sparse.close()
                                    qc._sparse = None
                                    set_packed = getattr(qc, "_set_packed", None)
                                    if callable(set_packed):
                                        set_packed((None,) * 6)
                                else:
                                    _unmap_sparse_trailing_pages(qc._sparse.planes, keep_toks)
                                    set_packed = getattr(qc, "_set_packed", None)
                                    arrays_fn = getattr(qc._sparse, "arrays", None)
                                    if callable(set_packed) and callable(arrays_fn):
                                        set_packed(arrays_fn())
                            except Exception:
                                pass
                        elif (
                            base_off == int(getattr(qc, "shared_prefix_len", 0))
                            and int(getattr(qc, "sink_len", 0)) == 0
                            and int(getattr(qc, "n_sealed", 0)) == 0
                            and int(getattr(qc, "hot_len", 0)) == 0
                        ):
                            if hasattr(qc, "k_sink"):
                                qc.k_sink = qc.v_sink = qc.k_hot = qc.v_hot = None
                            set_packed = getattr(qc, "_set_packed", None)
                            if callable(set_packed):
                                set_packed((None,) * 6)
                finally:
                    lc["pos"] = int(qc.offset)

        def _restore_non_qcache_layers() -> None:
            swa_eval: list[Any] = []
            for li, lc in enumerate(cache):
                if lc.get("qcache") is not None:
                    continue
                if lc.get("is_full", False):
                    lc["pos"] = base_pos_by_layer[li]
                    continue
                if swa_backup is None:
                    continue
                bk = swa_backup.get(li)
                if bk is None:
                    continue
                bk_pos = int(bk["pos"])
                v_len = int(bk["valid"])
                if v_len > 0 and bk["k_chrono"] is not None and bk["v_chrono"] is not None:
                    lc["k"][:, :, :v_len, :] = bk["k_chrono"]
                    lc["v"][:, :, :v_len, :] = bk["v_chrono"]
                    swa_eval.extend((lc["k"], lc["v"]))
                lc["pos"] = bk_pos
                lc["idx"] = v_len
            if swa_eval:
                mx.eval(*swa_eval)  # guard: allow-eval

        all_logits: list[Any] = []
        final_logits: Any = None
        out_logits: Any = None
        try:
            if qcache_entries:
                from fast_shared.kv_quant import should_defer_seal_bf16_kv

                cur_pos = int(cache[0]["pos"]) if cache else 0
                exp_total = cur_pos + l_seq
                bf16_kv_bytes = len(qcache_entries) * 2 * self.n_kv * exp_total * self.hd * 2
                if should_defer_seal_bf16_kv(bf16_kv_bytes):
                    for lc, qc in qcache_entries:
                        if not qc.defer_seal_active and qc.begin_deferred_prefill(expected_total_tokens=exp_total):
                            started_defer.append((lc, qc))
            swa_backup = snapshot_b1_swa_slots(cache)

            for s0 in range(0, l_seq, eff_chunk):
                s1 = min(l_seq, s0 + eff_chunk)
                is_last_chunk = s1 == l_seq
                lg = self._forward_b1_single_chunk(
                    tokens[:, s0:s1],
                    cache,
                    last_only=last_only,
                    skip_lm_head=(last_only and not is_last_chunk),
                )
                if not is_last_chunk:
                    eval_arrs: list[Any] = []
                    for lc in cache:
                        if lc.get("k") is not None:
                            eval_arrs.append(lc["k"])
                        if lc.get("v") is not None:
                            eval_arrs.append(lc["v"])
                        qc = lc.get("qcache")
                        if qc is not None:
                            for attr in (
                                "_defer_k",
                                "_defer_v",
                                "k_sink",
                                "v_sink",
                                "k_w",
                                "k_s",
                                "k_b",
                                "v_w",
                                "v_s",
                                "v_b",
                                "k_hot",
                                "v_hot",
                            ):
                                arr = getattr(qc, attr, None)
                                if arr is not None:
                                    eval_arrs.append(arr)
                    if lg is not None:
                        eval_arrs.append(lg)
                    if eval_arrs:
                        mx.eval(*eval_arrs)  # guard: allow-eval
                if not last_only and lg is not None:
                    all_logits.append(lg)
                elif is_last_chunk:
                    final_logits = lg

            out_logits = mx.concatenate(all_logits, axis=1) if not last_only else final_logits
            if started_defer and out_logits is not None and isinstance(out_logits, mx.array):
                mx.eval(out_logits)  # guard: allow-eval
        except BaseException:
            try:
                for lc, qc in started_defer:
                    try:
                        qc.discard_deferred_prefill()
                    except Exception:
                        pass
                    finally:
                        lc["pos"] = int(qc.offset)
            finally:
                try:
                    try:
                        _restore_non_defer_qcaches()
                    finally:
                        _restore_non_qcache_layers()
                finally:
                    if started_defer:
                        _maybe_clear_defer_cache()
            raise

        if started_defer:
            pre_seal_states: list[
                tuple[
                    dict[str, Any],
                    Any,
                    int,
                    int,
                    int,
                    int,
                    Any,
                    bool,
                    tuple[Any, Any] | None,
                    tuple[Any, Any] | None,
                ]
            ] = []
            try:
                for lc, qc in started_defer:
                    prev_off = int(qc._defer_base_offset) if qc.defer_seal_active else int(qc.offset)
                    prev_sink = int(qc.sink_len)
                    prev_sealed = int(qc.n_sealed)
                    prev_hot = int(qc.hot_len)
                    hot_bk: tuple[Any, Any] | None = None
                    if qc.has_bf16_window and prev_hot > 0 and qc.k_hot is not None and qc.v_hot is not None:
                        hot_bk = (
                            mx.contiguous(qc.k_hot[:, :, :prev_hot, :]),
                            mx.contiguous(qc.v_hot[:, :, :prev_hot, :]),
                        )
                    sink_bk: tuple[Any, Any] | None = None
                    if (
                        qc.has_bf16_window
                        and 0 < prev_sink < qc._effective_local_n_sinks()
                        and qc.k_sink is not None
                        and qc.v_sink is not None
                    ):
                        sink_bk = (
                            mx.contiguous(qc.k_sink[:, :, :prev_sink, :]),
                            mx.contiguous(qc.v_sink[:, :, :prev_sink, :]),
                        )
                    pre_seal_states.append(
                        (
                            lc,
                            qc,
                            prev_off,
                            prev_sink,
                            prev_sealed,
                            prev_hot,
                            qc._last_seal_backup,
                            qc._sparse is not None,
                            hot_bk,
                            sink_bk,
                        )
                    )
                for _, qc in started_defer:
                    qc.seal_deferred_prefill()
            except BaseException:
                try:
                    try:
                        for lc, qc in started_defer:
                            try:
                                qc.discard_deferred_prefill()
                            except Exception:
                                pass
                            finally:
                                lc["pos"] = int(qc.offset)
                    finally:
                        for (
                            lc,
                            qc,
                            prev_off,
                            prev_sink,
                            prev_sealed,
                            prev_hot,
                            prev_backup,
                            had_sparse,
                            hot_bk,
                            sink_bk,
                        ) in pre_seal_states:
                            if getattr(qc, "is_placement_sparse", False) and getattr(qc, "_sparse", None) is not None:
                                try:
                                    keep_toks = (
                                        prev_sealed
                                        if getattr(qc, "has_bf16_window", True)
                                        else max(0, prev_off - int(getattr(qc, "shared_prefix_len", 0)))
                                    )
                                    if not had_sparse and keep_toks == 0:
                                        qc._sparse.close()
                                        qc._sparse = None
                                        qc._set_packed((None,) * 6)
                                    else:
                                        _unmap_sparse_trailing_pages(qc._sparse.planes, keep_toks)
                                        set_packed = getattr(qc, "_set_packed", None)
                                        arrays_fn = getattr(qc._sparse, "arrays", None)
                                        if callable(set_packed) and callable(arrays_fn):
                                            set_packed(arrays_fn())
                                except Exception:
                                    pass
                            qc.sink_len = prev_sink
                            qc.n_sealed = prev_sealed
                            qc.hot_len = prev_hot
                            qc.offset = prev_off
                            qc._last_seal_backup = prev_backup
                            lc["pos"] = prev_off
                            if prev_sink == 0 and prev_sealed == 0 and prev_hot == 0:
                                qc.k_sink = qc.v_sink = qc.k_hot = qc.v_hot = None
                                if (
                                    prev_off == int(getattr(qc, "shared_prefix_len", 0))
                                    and not getattr(qc, "is_placement_sparse", False)
                                ):
                                    set_packed = getattr(qc, "_set_packed", None)
                                    if callable(set_packed):
                                        set_packed((None,) * 6)
                            else:
                                if prev_hot == 0:
                                    qc.k_hot = qc.v_hot = None
                                elif hot_bk is not None:
                                    if (
                                        qc.k_hot is not None
                                        and qc.v_hot is not None
                                        and int(qc.k_hot.shape[2]) >= prev_hot
                                    ):
                                        qc.k_hot[:, :, :prev_hot, :] = hot_bk[0]
                                        qc.v_hot[:, :, :prev_hot, :] = hot_bk[1]
                                    else:
                                        qc.k_hot, qc.v_hot = hot_bk
                                if prev_sink == 0:
                                    qc.k_sink = qc.v_sink = None
                                elif sink_bk is not None:
                                    if (
                                        qc.k_sink is not None
                                        and qc.v_sink is not None
                                        and int(qc.k_sink.shape[2]) >= prev_sink
                                    ):
                                        qc.k_sink[:, :, :prev_sink, :] = sink_bk[0]
                                        qc.v_sink[:, :, :prev_sink, :] = sink_bk[1]
                                    else:
                                        qc.k_sink, qc.v_sink = sink_bk
                finally:
                    try:
                        try:
                            _restore_non_defer_qcaches()
                        finally:
                            _restore_non_qcache_layers()
                    finally:
                        _maybe_clear_defer_cache()
                raise
            _maybe_clear_defer_cache()

        return out_logits

    # ------------------------------------------------------------------
    # Shared Prefix + Hydragen v2 + Zero-Sync Hybrid Metal 4 MoE Batch
    # ------------------------------------------------------------------
    def compute_shared_prefix(self, prefix_ids: list[int] | np.ndarray) -> dict[str, Any]:
        """Precompute prefix KV once (safe for `L_sys == 0`, `< swa`, or `>= swa`)."""
        import mlx.core as mx

        ids = [int(t) for t in prefix_ids]
        l_sys = len(ids)
        if l_sys == 0:
            layers = [
                {"is_full": (lt == "full_attention"), "k": None, "v": None, "swa_len": 0}
                for lt in self.layer_types
            ]
            return {"L_sys": 0, "layers": layers}

        c = self.make_b1_cache(l_sys, kv_mode="fp16")
        mx.eval(self.forward_b1(mx.array(ids, dtype=mx.int32)[None, :], c, last_only=True))
        sys_kv: list[dict[str, Any]] = []
        to_eval = []
        for lc in c:
            if lc["is_full"]:
                k_out = lc["k"][0, :, :l_sys, :]
                v_out = lc["v"][0, :, :l_sys, :]
                sys_kv.append({"is_full": True, "k": k_out, "v": v_out, "swa_len": 0})
                to_eval.extend((k_out, v_out))
            else:
                valid = min(int(lc["pos"]), self.swa)
                ring_idx = mx.arange(lc["idx"] - valid, lc["idx"], dtype=mx.int32) % lc["cap"]
                tail_k = mx.take(lc["k"][0], ring_idx, axis=1)
                tail_v = mx.take(lc["v"][0], ring_idx, axis=1)
                if valid == self.swa:
                    k_buf, v_buf = tail_k, tail_v
                else:
                    # Right-align partial SWA window at [swa - valid : swa] so ring write col=0 wraps cleanly.
                    k_buf = mx.zeros((self.n_kv, self.swa, self.hd), dtype=mx.float16)
                    v_buf = mx.zeros((self.n_kv, self.swa, self.hd), dtype=mx.float16)
                    k_buf[:, self.swa - valid : self.swa, :] = tail_k
                    v_buf[:, self.swa - valid : self.swa, :] = tail_v
                sys_kv.append({"is_full": False, "k": k_buf, "v": v_buf, "swa_len": valid})
                to_eval.extend((k_buf, v_buf))
        mx.eval(*to_eval)
        return {"L_sys": l_sys, "layers": sys_kv}

    def clone_b1_cache_from_prefix(
        self,
        sp: dict[str, Any],
        max_full_len: int,
        *,
        kv_mode: str = "fp16",
    ) -> list[dict[str, Any]]:
        """Create a mutable `B=1` KV cache initialized from `compute_shared_prefix`."""
        import mlx.core as mx

        l_sys = int(sp["L_sys"])
        c1 = self.make_b1_cache(max(1, max_full_len), kv_mode=kv_mode)
        if l_sys == 0:
            return c1

        to_eval = []
        for li in range(self.num_layers):
            spl = sp["layers"][li]
            lc = c1[li]
            if lc["is_full"]:
                qc = lc.get("qcache")
                if qc is not None:
                    k_in = spl["k"][None, ...]
                    v_in = spl["v"][None, ...]
                    bank = lc.get("quarot_bank")
                    if bank is not None:
                        k_in = bank.transform(k_in)
                        v_in = bank.transform(v_in)
                    qc.write(k_in, v_in)
                    lc["pos"] = int(qc.offset)
                else:
                    lc["k"][0, :, :l_sys, :] = spl["k"]
                    lc["v"][0, :, :l_sys, :] = spl["v"]
                    lc["pos"] = l_sys
                    to_eval.extend((lc["k"], lc["v"]))
            else:
                valid = int(spl["swa_len"])
                lc["k"][0, :, :valid, :] = spl["k"][:, self.swa - valid : self.swa, :]
                lc["v"][0, :, :valid, :] = spl["v"][:, self.swa - valid : self.swa, :]
                lc["pos"] = l_sys
                lc["idx"] = valid
                to_eval.extend((lc["k"], lc["v"]))
        if to_eval:
            mx.eval(*to_eval)  # guard: allow-eval
        return c1

    def alloc_batch_cache(
        self,
        shared_prefix: dict[str, Any],
        B: int,
        suf_max: int,
        max_dec: int,
    ) -> dict[str, Any]:
        """Allocate zero-prefix-clone batch KV cache for Hydragen v2 + SWA-128 decode."""
        import mlx.core as mx

        cap_full = max(1, int(suf_max) + int(max_dec))
        l_sys = int(shared_prefix["L_sys"])
        layers: list[dict[str, Any]] = []
        to_eval = []
        for sp in shared_prefix["layers"]:
            if sp["is_full"]:
                ks = mx.zeros((B, self.n_kv, cap_full, self.hd), dtype=mx.float16)
                vs = mx.zeros((B, self.n_kv, cap_full, self.hd), dtype=mx.float16)
                layers.append(
                    {
                        "is_full": True,
                        "k_sys": sp["k"],
                        "v_sys": sp["v"],
                        "k_suf": ks,
                        "v_suf": vs,
                    }
                )
                to_eval.extend((ks, vs))
            else:
                if l_sys > 0 and sp["k"] is not None:
                    ks = mx.repeat(sp["k"][None, ...], B, axis=0)
                    vs = mx.repeat(sp["v"][None, ...], B, axis=0)
                else:
                    ks = mx.zeros((B, self.n_kv, self.swa, self.hd), dtype=mx.float16)
                    vs = mx.zeros((B, self.n_kv, self.swa, self.hd), dtype=mx.float16)
                layers.append({"is_full": False, "k_swa": ks, "v_swa": vs, "swa_sys_len": int(sp["swa_len"])})
                to_eval.extend((ks, vs))
        mx.eval(*to_eval)
        return {
            "B": B,
            "L_sys": l_sys,
            "suf_max": suf_max,
            "cap_full": cap_full,
            "dec_cnt": 0,
            "swa_write": 0,
            "layers": layers,
        }

    def _prefill_single_batch_slot_chunked(
        self,
        b_glob: int,
        tok_ids: Sequence[int],
        *,
        base_suf_len: int,
        swa_init_by_layer: dict[int, tuple[Any | None, Any | None]],
        batch_cache: dict[str, Any],
        eff_chunk: int,
    ) -> tuple[Any, Any]:
        """Chunked single-slot prefill into `batch_cache` keeping SWA-128 mask <= [1024, 1152]."""
        import mlx.core as mx

        l_sys = int(batch_cache["L_sys"])
        total_ln = len(tok_ids)
        swa_state: dict[int, tuple[Any | None, Any | None]] = dict(swa_init_by_layer)
        lg_last: Any = None
        hf_last: Any = None

        for s0 in range(0, total_ln, eff_chunk):
            s1 = min(total_ln, s0 + eff_chunk)
            ln = s1 - s0
            is_last = s1 == total_ln
            h_c = self.embed(mx.array(list(tok_ids[s0:s1]), dtype=mx.int32))
            cur_base = base_suf_len + s0

            for li, ld in enumerate(self.layers):
                bc_l = batch_cache["layers"][li]
                xn = self.rms_f16(h_c, ld["in_ln"])
                qkv = self._linear(
                    xn,
                    ld["qkv_w"],
                    ld["qkv_s"],
                    ld["qkv_b"],
                    is_quant=ld["qkv_quant"],
                    bits=ld["qkv_bits"],
                    group_size=ld["qkv_gs"],
                    bias=ld["qkv_bias"],
                )
                q, k, v = mx.split(qkv, self.qkv_split_idx, axis=-1)
                q = q.reshape(1, ln, self.n_q, self.hd).transpose(0, 2, 1, 3)
                k = k.reshape(1, ln, self.n_kv, self.hd).transpose(0, 2, 1, 3)
                v = v.reshape(1, ln, self.n_kv, self.hd).transpose(0, 2, 1, 3)
                q, k = self._apply_rope(q, k, offset=l_sys + cur_base)

                if bc_l["is_full"]:
                    end_ln = cur_base + ln
                    bc_l["k_suf"][b_glob : b_glob + 1, :, cur_base:end_ln, :] = k
                    bc_l["v_suf"][b_glob : b_glob + 1, :, cur_base:end_ln, :] = v
                    k_suf_b = bc_l["k_suf"][b_glob : b_glob + 1, :, :end_ln, :]
                    v_suf_b = bc_l["v_suf"][b_glob : b_glob + 1, :, :end_ln, :]
                    if l_sys > 0 and bc_l["k_sys"] is not None:
                        k_att = mx.concatenate([bc_l["k_sys"][None, ...], k_suf_b], axis=2)
                        v_att = mx.concatenate([bc_l["v_sys"][None, ...], v_suf_b], axis=2)
                    else:
                        k_att, v_att = k_suf_b, v_suf_b
                    att_b = mx.fast.scaled_dot_product_attention(
                        q, k_att, v_att, scale=self.scale, mask="causal", sinks=ld["sinks_f16"]
                    )
                else:
                    k_pre, v_pre = swa_state.get(li, (None, None))
                    if k_pre is not None and v_pre is not None:
                        k_att = mx.concatenate([k_pre, k], axis=2)
                        v_att = mx.concatenate([v_pre, v], axis=2)
                    else:
                        k_att, v_att = k, v
                    n_tail = min(int(k_att.shape[2]), self.swa)
                    k_tail = k_att[:, :, -n_tail:, :]
                    v_tail = v_att[:, :, -n_tail:, :]
                    swa_state[li] = (k_tail, v_tail)
                    if is_last:
                        bc_l["k_swa"][b_glob : b_glob + 1, :, self.swa - n_tail : self.swa, :] = k_tail
                        bc_l["v_swa"][b_glob : b_glob + 1, :, self.swa - n_tail : self.swa, :] = v_tail
                    att_b = self._swa_prefill_attn(q, k_att, v_att, ld)

                att_flat = att_b.transpose(0, 2, 1, 3).reshape(ln, self.q_dim)
                o_out = self._linear(
                    att_flat,
                    ld["o_w"],
                    ld["o_s"],
                    ld["o_b"],
                    is_quant=ld["o_quant"],
                    bits=ld["o_bits"],
                    group_size=ld["o_gs"],
                    bias=ld["o_bias"],
                )
                h_c = self._add_resid_bf16_c(h_c, o_out)
                pn, inds, scores = self._route_f32(h_c, ld)
                h_c = self._moe_forward(pn, h_c, inds, scores, ld)

            eval_bufs: list[Any] = []
            for li_e, layer_c in enumerate(batch_cache["layers"]):
                if layer_c["is_full"]:
                    eval_bufs.extend((layer_c["k_suf"], layer_c["v_suf"]))
                elif is_last:
                    eval_bufs.extend((layer_c["k_swa"], layer_c["v_swa"]))
                else:
                    st_k, st_v = swa_state.get(li_e, (None, None))
                    if st_k is not None and st_v is not None:
                        eval_bufs.extend((st_k, st_v))
            if is_last:
                hf_last = self.rms_f16(h_c[-1:], self.final_norm)
                lg_last = self._linear(
                    hf_last,
                    self.lm_w,
                    self.lm_s,
                    self.lm_b,
                    is_quant=self.lm_quant,
                    bits=self.lm_bits,
                    group_size=self.lm_gs,
                )
                eval_bufs.extend((lg_last, hf_last))
            mx.eval(*eval_bufs)  # guard: allow-eval

        return lg_last, hf_last

    def prefill_batch_suffixes(
        self,
        suffix_lists: list[list[int]],
        batch_cache: dict[str, Any],
        chunk_docs: int = 8,
    ) -> Any:
        """Packed varlen QKV+O+MoE suffix prefill across `B` requests (no prefix recompute)."""
        import mlx.core as mx

        b_tot = len(suffix_lists)
        l_sys = int(batch_cache["L_sys"])
        suf_lens = [len(s) for s in suffix_lists]
        batch_cache["suf_max"] = max(suf_lens) if suf_lens else 0
        eff_prefill_chunk = self._resolve_prefill_chunk(batch_cache["suf_max"])
        if batch_cache["suf_max"] > eff_prefill_chunk:
            last_logits_c: list[Any] = []
            last_hfs_c: list[Any] = []
            for b_glob, toks_b in enumerate(suffix_lists):
                swa_init_b: dict[int, tuple[Any | None, Any | None]] = {}
                for li, bc_l in enumerate(batch_cache["layers"]):
                    if not bc_l["is_full"]:
                        swa_sys_len = int(bc_l["swa_sys_len"])
                        if swa_sys_len > 0:
                            swa_init_b[li] = (
                                bc_l["k_swa"][b_glob : b_glob + 1, :, self.swa - swa_sys_len : self.swa, :],
                                bc_l["v_swa"][b_glob : b_glob + 1, :, self.swa - swa_sys_len : self.swa, :],
                            )
                        else:
                            swa_init_b[li] = (None, None)
                lg_b, hf_b = self._prefill_single_batch_slot_chunked(
                    b_glob,
                    toks_b,
                    base_suf_len=0,
                    swa_init_by_layer=swa_init_b,
                    batch_cache=batch_cache,
                    eff_chunk=eff_prefill_chunk,
                )
                last_logits_c.append(lg_b)
                last_hfs_c.append(hf_b)
            self._last_hf_2d = mx.concatenate(last_hfs_c, axis=0)
            batch_cache["suf_lens_arr"] = mx.array(suf_lens, dtype=mx.uint32)
            batch_cache["swa_init_lens_arr"] = mx.array(
                [min(self.swa, l_sys + ln) for ln in suf_lens], dtype=mx.uint32
            )
            batch_cache["rope_pos_arr"] = mx.array([l_sys + ln for ln in suf_lens], dtype=mx.int32)
            mx.eval(
                batch_cache["suf_lens_arr"],
                batch_cache["swa_init_lens_arr"],
                batch_cache["rope_pos_arr"],
            )  # guard: allow-eval
            return mx.concatenate(last_logits_c, axis=0)

        eff_cd = int(chunk_docs)
        if b_tot > 1 and sum(suf_lens) > 1536 and suf_lens:
            eff_cd = max(1, min(eff_cd, 1536 // max(1, batch_cache["suf_max"])))
        last_logits = []
        last_hfs = []

        for b0 in range(0, b_tot, eff_cd):
            b1 = min(b_tot, b0 + eff_cd)
            sub = suffix_lists[b0:b1]
            sub_lens = [len(x) for x in sub]
            flat_ids: list[int] = []
            for x in sub:
                flat_ids.extend(x)
            h_all = self.embed(mx.array(flat_ids, dtype=mx.int32))

            offs = [0]
            for ln in sub_lens:
                offs.append(offs[-1] + ln)

            for li, ld in enumerate(self.layers):
                bc_l = batch_cache["layers"][li]
                xn = self.rms_f16(h_all, ld["in_ln"])
                qkv = self._linear(
                    xn,
                    ld["qkv_w"],
                    ld["qkv_s"],
                    ld["qkv_b"],
                    is_quant=ld["qkv_quant"],
                    bits=ld["qkv_bits"],
                    group_size=ld["qkv_gs"],
                    bias=ld["qkv_bias"],
                )

                att_chunks = []
                for idx_b, ln in enumerate(sub_lens):
                    b_glob = b0 + idx_b
                    s_tok, e_tok = offs[idx_b], offs[idx_b + 1]
                    qkv_b = qkv[s_tok:e_tok]
                    q, k, v = mx.split(qkv_b, self.qkv_split_idx, axis=-1)
                    q = q.reshape(1, ln, self.n_q, self.hd).transpose(0, 2, 1, 3)
                    k = k.reshape(1, ln, self.n_kv, self.hd).transpose(0, 2, 1, 3)
                    v = v.reshape(1, ln, self.n_kv, self.hd).transpose(0, 2, 1, 3)
                    q, k = self._apply_rope(q, k, offset=l_sys)

                    if bc_l["is_full"]:
                        bc_l["k_suf"][b_glob : b_glob + 1, :, :ln, :] = k
                        bc_l["v_suf"][b_glob : b_glob + 1, :, :ln, :] = v
                        if l_sys > 0:
                            k_att = mx.concatenate([bc_l["k_sys"][None, ...], k], axis=2)
                            v_att = mx.concatenate([bc_l["v_sys"][None, ...], v], axis=2)
                        else:
                            k_att, v_att = k, v
                        att_b = mx.fast.scaled_dot_product_attention(
                            q, k_att, v_att, scale=self.scale, mask="causal", sinks=ld["sinks_f16"]
                        )
                    else:
                        swa_sys_len = int(bc_l["swa_sys_len"])
                        if swa_sys_len > 0:
                            k_pre = bc_l["k_swa"][b_glob : b_glob + 1, :, self.swa - swa_sys_len : self.swa, :]
                            v_pre = bc_l["v_swa"][b_glob : b_glob + 1, :, self.swa - swa_sys_len : self.swa, :]
                            k_att = mx.concatenate([k_pre, k], axis=2)
                            v_att = mx.concatenate([v_pre, v], axis=2)
                        else:
                            k_att, v_att = k, v
                        n_tail = min(int(k_att.shape[2]), self.swa)
                        bc_l["k_swa"][b_glob : b_glob + 1, :, self.swa - n_tail : self.swa, :] = k_att[
                            :, :, -n_tail:, :
                        ]
                        bc_l["v_swa"][b_glob : b_glob + 1, :, self.swa - n_tail : self.swa, :] = v_att[
                            :, :, -n_tail:, :
                        ]
                        att_b = self._swa_prefill_attn(q, k_att, v_att, ld)
                    att_chunks.append(att_b.transpose(0, 2, 1, 3).reshape(ln, self.q_dim))

                att_all = mx.concatenate(att_chunks, axis=0)
                o_out = self._linear(
                    att_all,
                    ld["o_w"],
                    ld["o_s"],
                    ld["o_b"],
                    is_quant=ld["o_quant"],
                    bits=ld["o_bits"],
                    group_size=ld["o_gs"],
                    bias=ld["o_bias"],
                )
                h_all = self._add_resid_bf16_c(h_all, o_out)

                pn, inds, scores = self._route_f32(h_all, ld)
                h_all = self._moe_forward(pn, h_all, inds, scores, ld)

            end_indices = mx.array([offs[i + 1] - 1 for i in range(len(sub_lens))], dtype=mx.int32)
            hf = self.rms_f16(h_all[end_indices], self.final_norm)
            lg = self._linear(
                hf,
                self.lm_w,
                self.lm_s,
                self.lm_b,
                is_quant=self.lm_quant,
                bits=self.lm_bits,
                group_size=self.lm_gs,
            )
            eval_bufs = [lg, hf]
            for layer_c in batch_cache["layers"]:
                eval_bufs.append(layer_c.get("k_suf", layer_c.get("k_swa")))
                eval_bufs.append(layer_c.get("v_suf", layer_c.get("v_swa")))
            mx.eval(*eval_bufs)  # guard: allow-eval
            last_logits.append(lg)
            last_hfs.append(hf)

        self._last_hf_2d = mx.concatenate(last_hfs, axis=0)
        batch_cache["suf_lens_arr"] = mx.array(suf_lens, dtype=mx.uint32)
        batch_cache["swa_init_lens_arr"] = mx.array(
            [min(self.swa, l_sys + ln) for ln in suf_lens], dtype=mx.uint32
        )
        batch_cache["rope_pos_arr"] = mx.array([l_sys + ln for ln in suf_lens], dtype=mx.int32)
        mx.eval(
            batch_cache["suf_lens_arr"],
            batch_cache["swa_init_lens_arr"],
            batch_cache["rope_pos_arr"],
        )
        return mx.concatenate(last_logits, axis=0)

    def append_batch_suffixes(
        self,
        extra_lists: list[list[int]],
        batch_cache: dict[str, Any],
        *,
        p1_done_steps: Sequence[int] | None = None,
        saved_swa: Sequence[list[tuple[Any, Any]] | None] | None = None,
        chunk_docs: int = 8,
    ) -> Any:
        """Append Phase-1->Phase-2 transition + upfront-FF tokens onto `batch_cache` without prefix/suffix recompute."""
        import mlx.core as mx

        b_tot = len(extra_lists)
        l_sys = int(batch_cache["L_sys"])
        suf_max_prev = int(batch_cache["suf_max"])
        dec_cnt_prev = int(batch_cache["dec_cnt"])
        prev_suf_lens = [int(x) for x in batch_cache["suf_lens_arr"].tolist()]
        prev_swa_init = [int(x) for x in batch_cache["swa_init_lens_arr"].tolist()]
        done_steps = [
            int(p1_done_steps[b]) if p1_done_steps is not None else dec_cnt_prev
            for b in range(b_tot)
        ]
        base_suf_lens = [prev_suf_lens[b] + done_steps[b] for b in range(b_tot)]

        # Order each slot's chronological SWA window & compact full-layer Phase-1 decode KV onto suffix tail.
        swa_ordered: dict[tuple[int, int], tuple[Any | None, Any | None]] = {}
        swa_ord = 0
        compact_eval: list[Any] = []
        for li, bc_l in enumerate(batch_cache["layers"]):
            if bc_l["is_full"]:
                for b in range(b_tot):
                    d_b = done_steps[b]
                    s_b = prev_suf_lens[b]
                    if d_b > 0 and s_b != suf_max_prev:
                        k_seg = mx.array(bc_l["k_suf"][b : b + 1, :, suf_max_prev : suf_max_prev + d_b, :])
                        v_seg = mx.array(bc_l["v_suf"][b : b + 1, :, suf_max_prev : suf_max_prev + d_b, :])
                        mx.eval(k_seg, v_seg)  # guard: allow-eval
                        bc_l["k_suf"][b : b + 1, :, s_b : s_b + d_b, :] = k_seg
                        bc_l["v_suf"][b : b + 1, :, s_b : s_b + d_b, :] = v_seg
                compact_eval.extend((bc_l["k_suf"], bc_l["v_suf"]))
            else:
                for b in range(b_tot):
                    if saved_swa is not None and saved_swa[b] is not None:
                        swa_ordered[(li, b)] = saved_swa[b][swa_ord]  # type: ignore[index]
                    else:
                        d_b = done_steps[b]
                        valid_b = min(self.swa, prev_swa_init[b] + d_b)
                        if valid_b > 0:
                            ring_idx = mx.arange(d_b - valid_b, d_b, dtype=mx.int32) % self.swa
                            kp = mx.take(bc_l["k_swa"][b : b + 1], ring_idx, axis=2)
                            vp = mx.take(bc_l["v_swa"][b : b + 1], ring_idx, axis=2)
                            swa_ordered[(li, b)] = (kp, vp)
                            compact_eval.extend((kp, vp))
                        else:
                            swa_ordered[(li, b)] = (None, None)
                swa_ord += 1
        if compact_eval:
            mx.eval(*compact_eval)

        max_extra = max((len(x) for x in extra_lists), default=0)
        eff_prefill_chunk = self._resolve_prefill_chunk(max_extra)
        if max_extra > eff_prefill_chunk:
            last_logits_a: list[Any] = []
            last_hfs_a: list[Any] = []
            for b_glob, extra_b in enumerate(extra_lists):
                swa_init_b = {
                    li: swa_ordered[(li, b_glob)]
                    for li, bc_l in enumerate(batch_cache["layers"])
                    if not bc_l["is_full"]
                }
                lg_b, hf_b = self._prefill_single_batch_slot_chunked(
                    b_glob,
                    extra_b,
                    base_suf_len=base_suf_lens[b_glob],
                    swa_init_by_layer=swa_init_b,
                    batch_cache=batch_cache,
                    eff_chunk=eff_prefill_chunk,
                )
                last_logits_a.append(lg_b)
                last_hfs_a.append(hf_b)
            self._last_hf_2d = mx.concatenate(last_hfs_a, axis=0)
            new_suf_lens = [base_suf_lens[b] + len(extra_lists[b]) for b in range(b_tot)]
            batch_cache["suf_max"] = max(new_suf_lens) if new_suf_lens else 0
            batch_cache["dec_cnt"] = 0
            batch_cache["swa_write"] = 0
            batch_cache["suf_lens_arr"] = mx.array(new_suf_lens, dtype=mx.uint32)
            batch_cache["swa_init_lens_arr"] = mx.array(
                [min(self.swa, l_sys + ln) for ln in new_suf_lens], dtype=mx.uint32
            )
            batch_cache["rope_pos_arr"] = mx.array([l_sys + ln for ln in new_suf_lens], dtype=mx.int32)
            mx.eval(
                batch_cache["suf_lens_arr"],
                batch_cache["swa_init_lens_arr"],
                batch_cache["rope_pos_arr"],
            )  # guard: allow-eval
            return mx.concatenate(last_logits_a, axis=0)

        last_logits = []
        last_hfs = []
        for b0 in range(0, b_tot, chunk_docs):
            b1 = min(b_tot, b0 + chunk_docs)
            sub = extra_lists[b0:b1]
            sub_lens = [len(x) for x in sub]
            flat_ids: list[int] = []
            for x in sub:
                flat_ids.extend(x)
            h_all = self.embed(mx.array(flat_ids, dtype=mx.int32))

            offs = [0]
            for ln in sub_lens:
                offs.append(offs[-1] + ln)

            for li, ld in enumerate(self.layers):
                bc_l = batch_cache["layers"][li]
                xn = self.rms_f16(h_all, ld["in_ln"])
                qkv = self._linear(
                    xn,
                    ld["qkv_w"],
                    ld["qkv_s"],
                    ld["qkv_b"],
                    is_quant=ld["qkv_quant"],
                    bits=ld["qkv_bits"],
                    group_size=ld["qkv_gs"],
                    bias=ld["qkv_bias"],
                )

                att_chunks = []
                for idx_b, ln in enumerate(sub_lens):
                    b_glob = b0 + idx_b
                    base_ln = base_suf_lens[b_glob]
                    s_tok, e_tok = offs[idx_b], offs[idx_b + 1]
                    qkv_b = qkv[s_tok:e_tok]
                    q, k, v = mx.split(qkv_b, self.qkv_split_idx, axis=-1)
                    q = q.reshape(1, ln, self.n_q, self.hd).transpose(0, 2, 1, 3)
                    k = k.reshape(1, ln, self.n_kv, self.hd).transpose(0, 2, 1, 3)
                    v = v.reshape(1, ln, self.n_kv, self.hd).transpose(0, 2, 1, 3)
                    q, k = self._apply_rope(q, k, offset=l_sys + base_ln)

                    if bc_l["is_full"]:
                        end_ln = base_ln + ln
                        bc_l["k_suf"][b_glob : b_glob + 1, :, base_ln:end_ln, :] = k
                        bc_l["v_suf"][b_glob : b_glob + 1, :, base_ln:end_ln, :] = v
                        k_suf_b = bc_l["k_suf"][b_glob : b_glob + 1, :, :end_ln, :]
                        v_suf_b = bc_l["v_suf"][b_glob : b_glob + 1, :, :end_ln, :]
                        if l_sys > 0 and bc_l["k_sys"] is not None:
                            k_att = mx.concatenate([bc_l["k_sys"][None, ...], k_suf_b], axis=2)
                            v_att = mx.concatenate([bc_l["v_sys"][None, ...], v_suf_b], axis=2)
                        else:
                            k_att, v_att = k_suf_b, v_suf_b
                        att_b = mx.fast.scaled_dot_product_attention(
                            q, k_att, v_att, scale=self.scale, mask="causal", sinks=ld["sinks_f16"]
                        )
                    else:
                        k_pre, v_pre = swa_ordered[(li, b_glob)]
                        if k_pre is not None and v_pre is not None:
                            k_att = mx.concatenate([k_pre, k], axis=2)
                            v_att = mx.concatenate([v_pre, v], axis=2)
                        else:
                            k_att, v_att = k, v
                        n_tail = min(int(k_att.shape[2]), self.swa)
                        bc_l["k_swa"][b_glob : b_glob + 1, :, self.swa - n_tail : self.swa, :] = k_att[
                            :, :, -n_tail:, :
                        ]
                        bc_l["v_swa"][b_glob : b_glob + 1, :, self.swa - n_tail : self.swa, :] = v_att[
                            :, :, -n_tail:, :
                        ]
                        att_b = self._swa_prefill_attn(q, k_att, v_att, ld)
                    att_chunks.append(att_b.transpose(0, 2, 1, 3).reshape(ln, self.q_dim))

                att_all = mx.concatenate(att_chunks, axis=0)
                o_out = self._linear(
                    att_all,
                    ld["o_w"],
                    ld["o_s"],
                    ld["o_b"],
                    is_quant=ld["o_quant"],
                    bits=ld["o_bits"],
                    group_size=ld["o_gs"],
                    bias=ld["o_bias"],
                )
                h_all = self._add_resid_bf16_c(h_all, o_out)

                pn, inds, scores = self._route_f32(h_all, ld)
                h_all = self._moe_forward(pn, h_all, inds, scores, ld)

            end_indices = mx.array([offs[i + 1] - 1 for i in range(len(sub_lens))], dtype=mx.int32)
            hf = self.rms_f16(h_all[end_indices], self.final_norm)
            lg = self._linear(
                hf,
                self.lm_w,
                self.lm_s,
                self.lm_b,
                is_quant=self.lm_quant,
                bits=self.lm_bits,
                group_size=self.lm_gs,
            )
            eval_bufs = [lg, hf]
            for layer_c in batch_cache["layers"]:
                eval_bufs.append(layer_c.get("k_suf", layer_c.get("k_swa")))
                eval_bufs.append(layer_c.get("v_suf", layer_c.get("v_swa")))
            mx.eval(*eval_bufs)  # guard: allow-eval
            last_logits.append(lg)
            last_hfs.append(hf)

        self._last_hf_2d = mx.concatenate(last_hfs, axis=0)
        new_suf_lens = [base_suf_lens[b] + len(extra_lists[b]) for b in range(b_tot)]
        batch_cache["suf_max"] = max(new_suf_lens) if new_suf_lens else 0
        batch_cache["dec_cnt"] = 0
        batch_cache["swa_write"] = 0
        batch_cache["suf_lens_arr"] = mx.array(new_suf_lens, dtype=mx.uint32)
        batch_cache["swa_init_lens_arr"] = mx.array(
            [min(self.swa, l_sys + ln) for ln in new_suf_lens], dtype=mx.uint32
        )
        batch_cache["rope_pos_arr"] = mx.array([l_sys + ln for ln in new_suf_lens], dtype=mx.int32)
        mx.eval(
            batch_cache["suf_lens_arr"],
            batch_cache["swa_init_lens_arr"],
            batch_cache["rope_pos_arr"],
        )
        return mx.concatenate(last_logits, axis=0)

    def decode_step_batch(
        self,
        tokens_1d: Any,
        batch_cache: dict[str, Any],
        samp_indices: Any | None = None,
        skip_lm_head: bool = False,
    ) -> Any:
        """True batched `B=1..256+` decode step using Hydragen v2 + SWA-128 + Hybrid Metal 4 / NAX MoE."""
        import mlx.core as mx

        b_sz = int(batch_cache["B"])
        l_sys = int(batch_cache["L_sys"])
        suf_max = int(batch_cache["suf_max"])
        cap_full = int(batch_cache["cap_full"])
        dec_cnt = int(batch_cache["dec_cnt"])
        col_full = suf_max + dec_cnt
        swa_write = int(batch_cache["swa_write"])
        col_swa = swa_write % self.swa
        end_mod = (swa_write + 1) % self.swa
        has_sys = 1 if l_sys > 0 else 0

        suf_lens_arr = batch_cache["suf_lens_arr"]
        swa_init_lens_arr = batch_cache["swa_init_lens_arr"]
        rope_pos_arr = batch_cache["rope_pos_arr"]
        use_metal_decode = self._can_use_metal_kernels(mx)
        if not use_metal_decode:
            # Pure-MLX CPU / no-Metal fallback matching Hydragen v2 + SWA-128 batch semantics.
            rope_pos_list = [int(x) for x in rope_pos_arr.tolist()]
            suf_lens_list = [int(x) for x in suf_lens_arr.tolist()]
            swa_init_list = [int(x) for x in swa_init_lens_arr.tolist()]
            h = self.embed(tokens_1d)
            last_layer_idx = self.num_layers - 1
            for li, ld in enumerate(self.layers):
                bc_l = batch_cache["layers"][li]
                xn = self.rms_f16(h, ld["in_ln"])
                qkv = self._linear(
                    xn,
                    ld["qkv_w"],
                    ld["qkv_s"],
                    ld["qkv_b"],
                    is_quant=ld["qkv_quant"],
                    bits=ld["qkv_bits"],
                    group_size=ld["qkv_gs"],
                    bias=ld["qkv_bias"],
                )
                q_all, k_all, v_all = mx.split(qkv, self.qkv_split_idx, axis=-1)
                q_all = q_all.reshape(b_sz, 1, self.n_q, self.hd).transpose(0, 2, 1, 3)
                k_all = k_all.reshape(b_sz, 1, self.n_kv, self.hd).transpose(0, 2, 1, 3)
                v_all = v_all.reshape(b_sz, 1, self.n_kv, self.hd).transpose(0, 2, 1, 3)
                q_rot_list: list[Any] = []
                k_rot_list: list[Any] = []
                for bi in range(b_sz):
                    qb, kb = self._apply_rope(
                        q_all[bi : bi + 1], k_all[bi : bi + 1], offset=rope_pos_list[bi]
                    )
                    q_rot_list.append(qb)
                    k_rot_list.append(kb)
                q_b = mx.concatenate(q_rot_list, axis=0)
                k_b = mx.concatenate(k_rot_list, axis=0)

                if bc_l["is_full"]:
                    bc_l["k_suf"][:, :, col_full : col_full + 1, :] = k_b
                    bc_l["v_suf"][:, :, col_full : col_full + 1, :] = v_all
                    if skip_lm_head and li == last_layer_idx:
                        break
                    att_rows: list[Any] = []
                    for bi in range(b_sz):
                        parts_k: list[Any] = []
                        parts_v: list[Any] = []
                        if has_sys and bc_l["k_sys"] is not None:
                            parts_k.append(bc_l["k_sys"][None, ...])
                            parts_v.append(bc_l["v_sys"][None, ...])
                        sl_b = suf_lens_list[bi]
                        if sl_b > 0:
                            parts_k.append(bc_l["k_suf"][bi : bi + 1, :, :sl_b, :])
                            parts_v.append(bc_l["v_suf"][bi : bi + 1, :, :sl_b, :])
                        parts_k.append(bc_l["k_suf"][bi : bi + 1, :, suf_max : col_full + 1, :])
                        parts_v.append(bc_l["v_suf"][bi : bi + 1, :, suf_max : col_full + 1, :])
                        k_att_b = mx.concatenate(parts_k, axis=2) if len(parts_k) > 1 else parts_k[0]
                        v_att_b = mx.concatenate(parts_v, axis=2) if len(parts_v) > 1 else parts_v[0]
                        att_b = mx.fast.scaled_dot_product_attention(
                            q_b[bi : bi + 1],
                            k_att_b,
                            v_att_b,
                            scale=self.scale,
                            mask=None,
                            sinks=ld["sinks_f16"],
                        )
                        att_rows.append(att_b.transpose(0, 2, 1, 3).reshape(1, self.q_dim))
                    att_flat = mx.concatenate(att_rows, axis=0)
                else:
                    bc_l["k_swa"][:, :, col_swa : col_swa + 1, :] = k_b
                    bc_l["v_swa"][:, :, col_swa : col_swa + 1, :] = v_all
                    if skip_lm_head and li == last_layer_idx:
                        break
                    att_rows = []
                    for bi in range(b_sz):
                        v_len_b = min(self.swa, swa_init_list[bi] + dec_cnt + 1)
                        ring_idx = mx.arange(swa_write + 1 - v_len_b, swa_write + 1, dtype=mx.int32) % self.swa
                        k_att_b = mx.take(bc_l["k_swa"][bi : bi + 1], ring_idx, axis=2)
                        v_att_b = mx.take(bc_l["v_swa"][bi : bi + 1], ring_idx, axis=2)
                        att_b = mx.fast.scaled_dot_product_attention(
                            q_b[bi : bi + 1],
                            k_att_b,
                            v_att_b,
                            scale=self.scale,
                            mask=None,
                            sinks=ld["sinks_f16"],
                        )
                        att_rows.append(att_b.transpose(0, 2, 1, 3).reshape(1, self.q_dim))
                    att_flat = mx.concatenate(att_rows, axis=0)

                o_out = self._linear(
                    att_flat,
                    ld["o_w"],
                    ld["o_s"],
                    ld["o_b"],
                    is_quant=ld["o_quant"],
                    bits=ld["o_bits"],
                    group_size=ld["o_gs"],
                    bias=ld["o_bias"],
                )
                h = self._add_resid_bf16_c(h, o_out)
                pn, inds, scores = self._route_f32(h, ld)
                h = self._moe_forward(pn, h, inds, scores, ld)

            batch_cache["dec_cnt"] = dec_cnt + 1
            batch_cache["swa_write"] = swa_write + 1
            batch_cache["rope_pos_arr"] = rope_pos_arr + 1
            if skip_lm_head:
                self._last_hf_2d = None
                return None
            h_head = h[samp_indices] if samp_indices is not None else h
            hf = self.rms_f16(h_head, self.final_norm)
            self._last_hf_2d = hf
            return self._linear(
                hf,
                self.lm_w,
                self.lm_s,
                self.lm_b,
                is_quant=self.lm_quant,
                bits=self.lm_bits,
                group_size=self.lm_gs,
            )

        use_nax_p1 = bool(self._is_m5_nax_moe and "hydragen_p1_nax" in self.kernels)
        num_sys_splits = hydragen_num_splits(b_sz, l_sys, is_nax=use_nax_p1) if has_sys else 0
        p_hyd_p1 = mx.array([b_sz, l_sys, self.scale_u32], dtype=mx.uint32)
        p_hyd_p2 = mx.array([cap_full, suf_max, dec_cnt + 1, self.scale_u32, num_sys_splits], dtype=mx.uint32)
        p_swa = mx.array([self.swa, end_mod, dec_cnt, self.scale_u32], dtype=mx.uint32)

        h = self.embed(tokens_1d)
        n_heads_tot = self.n_q + self.n_kv
        last_layer_idx = self.num_layers - 1

        use_xort_nax = (
            getattr(self, "_use_xort_nax", False)
            or getattr(self, "_use_xort3_nax", False)
            or getattr(self, "_use_mixed_xort32_nax", False)
        )
        min_nax_tok = int(getattr(self, "_moe_nax_min_tokens", self._default_moe_nax_min_tokens()))
        nax_active_batch = bool(use_xort_nax and self._kernels is not None and b_sz >= min_nax_tok)
        m_tasks = b_sz * int(getattr(self, "num_experts_per_tok", 4))
        group_decode_tasks = (
            bool(getattr(self, "is_omx_xort", False))
            and bool(self.layers)
            and (not nax_active_batch)
            and 2 <= b_sz
            and m_tasks <= 256
            and all(
                (moe := layer.get("omx_moe")) is not None
                and moe.L == 12
                and getattr(moe, "cold_codec", "xort_g128") == "xort_g128"
                and moe.gu_layout == "split"
                for layer in self.layers
            )
        )
        for li, ld in enumerate(self.layers):
            bc_l = batch_cache["layers"][li]
            xn = self.rms_f16(h, ld["in_ln"])
            qkv = self._linear(
                xn,
                ld["qkv_w"],
                ld["qkv_s"],
                ld["qkv_b"],
                is_quant=ld["qkv_quant"],
                bits=ld["qkv_bits"],
                group_size=ld["qkv_gs"],
                bias=ld["qkv_bias"],
            )

            q, k, v = self.kernels["yarn_rope_split_b"](
                inputs=[qkv, rope_pos_arr, self._get_rope_w_u32(), self.mscale_arr],
                grid=(n_heads_tot * 32, b_sz, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(b_sz, self.n_q, self.hd), (b_sz, self.n_kv, 1, self.hd), (b_sz, self.n_kv, 1, self.hd)],
                output_dtypes=[mx.float16, mx.float16, mx.float16],
            )

            if bc_l["is_full"]:
                bc_l["k_suf"][:, :, col_full : col_full + 1, :] = k
                bc_l["v_suf"][:, :, col_full : col_full + 1, :] = v
                if skip_lm_head and li == last_layer_idx:
                    break
                if has_sys:
                    o_sys_shape = (b_sz, self.n_q, self.hd) if num_sys_splits == 1 else (b_sz, num_sys_splits, self.n_q, self.hd)
                    lse_sys_shape = (b_sz, self.n_q) if num_sys_splits == 1 else (b_sz, num_sys_splits, self.n_q)
                    if use_nax_p1:
                        o_sys, lse_sys = self.kernels["hydragen_p1_nax"](  # guard: allow-fp32
                            inputs=[q, bc_l["k_sys"], bc_l["v_sys"], p_hyd_p1],
                            grid=(((b_sz + 7) // 8) * 128, self.n_kv, num_sys_splits),
                            threadgroup=(128, 1, 1),
                            output_shapes=[o_sys_shape, lse_sys_shape],
                            output_dtypes=[mx.float16, mx.float32],
                        )
                    else:
                        o_sys, lse_sys = self.kernels["hydragen_p1_mma"](  # guard: allow-fp32
                            inputs=[q, bc_l["k_sys"], bc_l["v_sys"], p_hyd_p1],
                            grid=(((b_sz + 3) // 4) * 128, self.n_kv, num_sys_splits),
                            threadgroup=(128, 1, 1),
                            output_shapes=[o_sys_shape, lse_sys_shape],
                            output_dtypes=[mx.float16, mx.float32],
                        )
                else:
                    o_sys, lse_sys = self._empty_o_sys, self._empty_lse_sys
                att = self.kernels["hydragen_p2_varlen"](
                    inputs=[q, bc_l["k_suf"], bc_l["v_suf"], o_sys, lse_sys, ld["sinks_f32"], suf_lens_arr, p_hyd_p2],
                    grid=(b_sz * 128, self.n_kv, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(b_sz, self.n_q, self.hd)],
                    output_dtypes=[mx.float16],
                )[0]
            else:
                bc_l["k_swa"][:, :, col_swa : col_swa + 1, :] = k
                bc_l["v_swa"][:, :, col_swa : col_swa + 1, :] = v
                if skip_lm_head and li == last_layer_idx:
                    break
                att = self.kernels["swa128_decode"](
                    inputs=[q, bc_l["k_swa"], bc_l["v_swa"], ld["sinks_f32"], swa_init_lens_arr, p_swa],
                    grid=(b_sz * 128, self.n_kv, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(b_sz, self.n_q, self.hd)],
                    output_dtypes=[mx.float16],
                )[0]

            att_flat = att.reshape(b_sz, self.q_dim)
            o_out = self._linear(
                att_flat,
                ld["o_w"],
                ld["o_s"],
                ld["o_b"],
                is_quant=ld["o_quant"],
                bits=ld["o_bits"],
                group_size=ld["o_gs"],
                bias=ld["o_bias"],
            )
            h = self._add_resid_bf16_c(h, o_out)

            pn, inds, scores = self._route_f32(h, ld)
            if group_decode_tasks:
                h = ld["omx_moe"](
                    pn,
                    inds,
                    scores,
                    residual=h,
                    group_decode_tasks=True,
                    fused_gu_max_m=max(64, m_tasks),
                )
            else:
                h = self._moe_forward(pn, h, inds, scores, ld)

        batch_cache["dec_cnt"] = dec_cnt + 1
        batch_cache["swa_write"] = swa_write + 1
        batch_cache["rope_pos_arr"] = rope_pos_arr + 1

        if skip_lm_head:
            self._last_hf_2d = None
            return None

        h_head = h[samp_indices] if samp_indices is not None else h
        hf = self.rms_f16(h_head, self.final_norm)
        self._last_hf_2d = hf
        return self._linear(
            hf,
            self.lm_w,
            self.lm_s,
            self.lm_b,
            is_quant=self.lm_quant,
            bits=self.lm_bits,
            group_size=self.lm_gs,
        )

    def compact_batch_cache(self, batch_cache: dict[str, Any], keep_local: list[int]) -> None:
        """Compact active slots down to `keep_local` mid-wave to drop finished requests."""
        import mlx.core as mx

        idx_mx = mx.array(keep_local, dtype=mx.int32)
        batch_cache["B"] = len(keep_local)
        batch_cache["suf_lens_arr"] = batch_cache["suf_lens_arr"][idx_mx]
        batch_cache["swa_init_lens_arr"] = batch_cache["swa_init_lens_arr"][idx_mx]
        batch_cache["rope_pos_arr"] = batch_cache["rope_pos_arr"][idx_mx]
        eval_list = [
            batch_cache["suf_lens_arr"],
            batch_cache["swa_init_lens_arr"],
            batch_cache["rope_pos_arr"],
        ]
        for layer_c in batch_cache["layers"]:
            if layer_c["is_full"]:
                layer_c["k_suf"] = layer_c["k_suf"][idx_mx]
                layer_c["v_suf"] = layer_c["v_suf"][idx_mx]
                eval_list.extend((layer_c["k_suf"], layer_c["v_suf"]))
            else:
                layer_c["k_swa"] = layer_c["k_swa"][idx_mx]
                layer_c["v_swa"] = layer_c["v_swa"][idx_mx]
                eval_list.extend((layer_c["k_swa"], layer_c["v_swa"]))
        mx.eval(*eval_list)

    def extract_b1_cache(
        self,
        batch_cache: dict[str, Any],
        local_idx: int,
        max_rem: int,
    ) -> list[dict[str, Any]]:
        """Hand off the final remaining batched slot cleanly to `forward_b1`."""
        import mlx.core as mx

        l_sys = int(batch_cache["L_sys"])
        suf_len = int(batch_cache["suf_lens_arr"][local_idx].item())
        suf_max = int(batch_cache["suf_max"])
        dec_cnt = int(batch_cache["dec_cnt"])
        cur_len = l_sys + suf_len + dec_cnt
        cap_alloc = cur_len + max_rem + 16
        swa_write = int(batch_cache["swa_write"])

        c1: list[dict[str, Any]] = []
        to_eval = []
        for layer_c in batch_cache["layers"]:
            if layer_c["is_full"]:
                parts_k = []
                parts_v = []
                if l_sys > 0 and layer_c["k_sys"] is not None:
                    parts_k.append(layer_c["k_sys"][None, ...])
                    parts_v.append(layer_c["v_sys"][None, ...])
                if suf_len > 0:
                    parts_k.append(layer_c["k_suf"][local_idx : local_idx + 1, :, :suf_len, :])
                    parts_v.append(layer_c["v_suf"][local_idx : local_idx + 1, :, :suf_len, :])
                if dec_cnt > 0:
                    parts_k.append(layer_c["k_suf"][local_idx : local_idx + 1, :, suf_max : suf_max + dec_cnt, :])
                    parts_v.append(layer_c["v_suf"][local_idx : local_idx + 1, :, suf_max : suf_max + dec_cnt, :])
                k_full = mx.zeros((1, self.n_kv, cap_alloc, self.hd), dtype=mx.float16)
                v_full = mx.zeros((1, self.n_kv, cap_alloc, self.hd), dtype=mx.float16)
                if parts_k:
                    k_full[:, :, :cur_len, :] = mx.concatenate(parts_k, axis=2)
                    v_full[:, :, :cur_len, :] = mx.concatenate(parts_v, axis=2)
                c1.append({"is_full": True, "k": k_full, "v": v_full, "pos": cur_len, "idx": 0, "cap": cap_alloc})
                to_eval.extend((k_full, v_full))
            else:
                if cur_len >= self.swa:
                    k_swa = mx.array(layer_c["k_swa"][local_idx : local_idx + 1])
                    v_swa = mx.array(layer_c["v_swa"][local_idx : local_idx + 1])
                    swa_idx = swa_write
                else:
                    ring_idx = mx.arange(swa_write - cur_len, swa_write, dtype=mx.int32) % self.swa
                    k_swa = mx.zeros((1, self.n_kv, self.swa, self.hd), dtype=mx.float16)
                    v_swa = mx.zeros((1, self.n_kv, self.swa, self.hd), dtype=mx.float16)
                    if cur_len > 0:
                        k_swa[:, :, :cur_len, :] = mx.take(layer_c["k_swa"][local_idx : local_idx + 1], ring_idx, axis=2)
                        v_swa[:, :, :cur_len, :] = mx.take(layer_c["v_swa"][local_idx : local_idx + 1], ring_idx, axis=2)
                    swa_idx = cur_len
                c1.append({"is_full": False, "k": k_swa, "v": v_swa, "pos": cur_len, "idx": swa_idx, "cap": self.swa})
                to_eval.extend((k_swa, v_swa))
        mx.eval(*to_eval)
        return c1


__all__ = [
    "FastGptOssModel",
    "GptOssConfig",
    "infer_affine_quant_spec",
    "make_yarn_rope",
    "make_yarn_rope_np",
    "make_yarn_rope_q064",
    "make_yarn_rope_q064_np",
    "pack_gpt_oss_layer_tensors",
    "prune_lm_head_tensors",
    "rewind_b1_cache",
    "snapshot_b1_swa_slots",
    "validate_omx_xort_metadata",
]
