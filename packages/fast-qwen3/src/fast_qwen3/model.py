"""Hybrid `GatedDeltaNet` + Full-Attention + `SparseMoeBlock` `FastQwen3Model` for Qwen3.5 & Qwen3.6."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import gc
import glob
import inspect
import json
import math
import os
from pathlib import Path
import struct
import threading
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.chunked_head import project_candidate_head_rows
from fast_shared.cold_head import (
    UMA_CANDIDATE_MAX_K,
    ColdLMHead,
    UmaCandidateHeadView,
    _TILE_ROWS as _COLD_LM_HEAD_TILE_ROWS,
    score_candidate_rows_1d,
)
from fast_shared.exact_linear_kernels import multi_row_gemv_exact_bf16, multi_row_qmv_exact_bf16
from fast_shared.hw_check import should_force_fused_d256_sdpa
from fast_shared.kv_quant import (
    KVMode,
    QuantizedKVCache,
    _bf16_sdpa_with_lse,
    get_hadamard_bank,
    kv_dequant_eval_disabled,
    normalize_kv_mode,
)
from fast_shared._kv_decode_metal import merge_attention_lse_log2
from fast_shared.kv_sketch import (
    ROPE_QWEN35_D256,
    RoPEProfile,
    SketchKVCache,
    can_use_sparse_gather_4d,
    can_use_sparse_gather_4d_quant_ht,
    sparse_gather_sdpa_4d_metal,
    sparse_gather_sdpa_4d_quant_ht_metal,
    zero_copy_gather_disabled,
)
from fast_shared.moe_qmv_metal import (
    compute_mixed_prefill_split,
    gather_qmm_mixed_prefill,
    moe_qmv_mixed_switch_glu,
    moe_qmv_uniform_switch_glu,
    supports_moe_qmv_metal,
)
from fast_shared.moe_router_metal import moe_gate_logits_fp32
from fast_shared.sparse_kv import (
    SparseKvPagePool,
    SparseKvSlotBuffer,
    collapse_uniform_positive_span,
    defer_pending_zero_flushes,
    planes_all_hit_writable_window,
    prune_pending_zero_targets,
    release_sparse_shared_pins,
    rollback_sparse_targets,
    snapshot_sparse_targets,
    unmap_sparse_trailing_pages,
)

from ._mpp_linear import install_qwen_mpp_linears
from .gdn_kernels import (
    GDN_BLK32_STATE_MODES,
    ReplaySsmRingBuffer,
    dequantize_gdn_state,
    gdn_chunkwise_wy_prefill,
    gdn_delta_update,
    gdn_layer_state_mode,
    gdn_replay_ssm_flush,
    gdn_tree_wy_verify,
    normalize_gdn_chunkwise_wy_mode,
    normalize_gdn_state_mode,
    quantize_gdn_state_blk32,
    quantize_gdn_state_ef4,
    resolve_gdn_chunkwise_wy,
    resolve_gdn_state_mode,
    resolve_replay_ssm_policy,
)
from .kernels import (
    RMSNormGated,
    SpecBucketedLinearGroup,
    apply_partial_rope_trig,
    build_additive_causal_mask,
    compute_gdn_gates,
    detect_apple10_d256_force_fused,
    detect_rmsnorm_add_one,
    fused_sigmoid_attn_gate,
    fused_swiglu,
    normalize_gdn_qk,
    permute_q_proj_rows_to_q_gate,
    quantize_gdn_state_int8,
    safe_training_sdpa,
    split_linear_q_proj_to_q_gate,
)
from .tokenizer import DEFAULT_QWEN_VOCAB_SIZE, QwenVocabRemapper


def inspect_safetensor_header_keys(shard_path: str | Path) -> set[str]:
    """Read only the 8-byte + JSON safetensors header (`0` tensor bytes read from disk)."""
    with open(shard_path, "rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) != 8:
            return set()
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len <= 0 or hdr_len > (64 << 20):
            return set()
        hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
    if not isinstance(hdr, dict):
        return set()
    return {str(k) for k in hdr.keys() if k != "__metadata__"}


def normalize_qwen3_weight_key(raw_key: str) -> str | None:
    """Map VLM-wrapped or standalone HF/MLX Qwen3.5/3.6 keys into canonical namespace, dropping vision keys."""
    if raw_key.startswith(("vision_tower.", "model.visual.", "visual.")):
        return None
    if raw_key.startswith("language_model.model."):
        return "model." + raw_key[len("language_model.model.") :]
    if raw_key.startswith("model.language_model."):
        return "model." + raw_key[len("model.language_model.") :]
    if raw_key.startswith("language_model.lm_head."):
        return "lm_head." + raw_key[len("language_model.lm_head.") :]
    if raw_key.startswith("language_model.mtp."):
        return "mtp." + raw_key[len("language_model.mtp.") :]
    if raw_key.startswith("model.mtp."):
        return "mtp." + raw_key[len("model.mtp.") :]
    if raw_key.startswith(("model.", "lm_head.", "mtp.")):
        return raw_key
    if raw_key.startswith(("layers.", "embed_tokens.", "norm.")):
        return "model." + raw_key
    return None


def normalize_lora_stem(raw_key: str) -> tuple[str, str] | None:
    """Normalize PEFT `base_model.model...lora_A.weight` keys into `(canonical_stem, 'lora_A'|'lora_B')`."""
    k = raw_key
    for pfx in ("base_model.model.", "base_model."):
        if k.startswith(pfx):
            k = k[len(pfx) :]
    norm = normalize_qwen3_weight_key(k)
    if norm is None:
        return None
    for tag in ("lora_A", "lora_B", "lora_a", "lora_b"):
        suf_w = f".{tag}.weight"
        suf_d = f".{tag}.default.weight"
        suf_bare = f".{tag}"
        canon_tag = "lora_A" if tag.lower() == "lora_a" else "lora_B"
        if norm.endswith(suf_w):
            return norm[: -len(suf_w)], canon_tag
        if norm.endswith(suf_d):
            return norm[: -len(suf_d)], canon_tag
        if norm.endswith(suf_bare):
            return norm[: -len(suf_bare)], canon_tag
    return None


@dataclass(frozen=True)
class Qwen3Config:
    """Parsed `Qwen3.5` / `Qwen3.6` configuration supporting dense and sparse MoE hybrids."""

    model_type: str = "qwen3_5_text"
    hidden_size: int = 2560
    intermediate_size: int = 9216
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    vocab_size: int = DEFAULT_QWEN_VOCAB_SIZE
    tie_word_embeddings: bool = True
    full_attention_interval: int = 4
    layer_types: tuple[str, ...] = ()
    linear_num_value_heads: int = 32
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    attention_bias: bool = False
    # Sparse MoE (`Qwen3.5/3.6-35B-A3B`)
    num_experts: int = 0
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    # Native 1-layer Multi-Token Prediction (`MTP`)
    mtp_num_hidden_layers: int = 0
    mtp_file: str | None = None

    def __post_init__(self) -> None:
        if not self.layer_types:
            types: list[str] = []
            interval = max(1, int(self.full_attention_interval))
            for i in range(int(self.num_hidden_layers)):
                is_full = ((i + 1) % interval == 0)
                types.append("full_attention" if is_full else "linear_attention")
            object.__setattr__(self, "layer_types", tuple(types))

    @property
    def is_moe(self) -> bool:
        return int(self.num_experts) > 0

    @property
    def rot_dims(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Qwen3Config:
        tcfg = dict(raw.get("text_config") or raw)
        rope_p = dict(tcfg.get("rope_parameters") or tcfg.get("rope_scaling") or {})
        num_layers = int(tcfg.get("num_hidden_layers", 32))
        num_q = int(tcfg.get("num_attention_heads", 16))
        hidden = int(tcfg.get("hidden_size", 2560))
        head_dim = int(tcfg.get("head_dim") or (hidden // max(1, num_q)))
        tie_val = tcfg.get("tie_word_embeddings", raw.get("tie_word_embeddings", True))
        raw_ltypes = tcfg.get("layer_types")
        ltypes = tuple(str(x) for x in raw_ltypes[:num_layers]) if isinstance(raw_ltypes, Sequence) and not isinstance(raw_ltypes, str) else ()
        extra_t = raw.get("mlx_lm_extra_tensors")
        mtp_file = raw.get("mtp_file") or (extra_t.get("mtp_file") if isinstance(extra_t, Mapping) else None)
        mtp_layers = int(tcfg.get("mtp_num_hidden_layers", raw.get("mtp_num_hidden_layers", 0)) or 0)
        return cls(
            model_type=str(tcfg.get("model_type", raw.get("model_type", "qwen3_5_text"))),
            hidden_size=hidden,
            intermediate_size=int(tcfg.get("intermediate_size", hidden * 3)),
            num_hidden_layers=num_layers,
            num_attention_heads=num_q,
            num_key_value_heads=int(tcfg.get("num_key_value_heads", num_q)),
            head_dim=head_dim,
            rms_norm_eps=float(tcfg.get("rms_norm_eps", 1e-6)),
            vocab_size=int(tcfg.get("vocab_size", DEFAULT_QWEN_VOCAB_SIZE)),
            tie_word_embeddings=bool(tie_val),
            full_attention_interval=int(tcfg.get("full_attention_interval", 4)),
            layer_types=ltypes,
            linear_num_value_heads=int(tcfg.get("linear_num_value_heads", num_q * 2)),
            linear_num_key_heads=int(tcfg.get("linear_num_key_heads", num_q)),
            linear_key_head_dim=int(tcfg.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tcfg.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tcfg.get("linear_conv_kernel_dim", 4)),
            rope_theta=float(rope_p.get("rope_theta", tcfg.get("rope_theta", 10000000.0))),
            partial_rotary_factor=float(rope_p.get("partial_rotary_factor", tcfg.get("partial_rotary_factor", 0.25))),
            attention_bias=bool(tcfg.get("attention_bias", False)),
            num_experts=int(tcfg.get("num_experts", tcfg.get("num_local_experts", 0)) or 0),
            num_experts_per_tok=int(tcfg.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tcfg.get("moe_intermediate_size", 0) or 0),
            shared_expert_intermediate_size=int(tcfg.get("shared_expert_intermediate_size", 0) or 0),
            mtp_num_hidden_layers=mtp_layers,
            mtp_file=str(mtp_file) if mtp_file else None,
        )


def _use_gdn_metal_override() -> bool | None:
    raw = os.environ.get("FAST_QWEN3_USE_GDN_METAL", "").strip().lower()
    if not raw:
        return None
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


_GDN_EXACT_ORDER: ContextVar[bool | None] = ContextVar("fast_qwen3_gdn_exact_order", default=None)
_GDN_FORCE_NATIVE: ContextVar[bool] = ContextVar("fast_qwen3_gdn_force_native", default=False)
_GDN_CHUNKWISE_WY: ContextVar[bool | str | None] = ContextVar("fast_qwen3_gdn_chunkwise_wy", default=None)
_EXACT_VERIFY_MODE: ContextVar[bool] = ContextVar("fast_qwen3_exact_verify_mode", default=False)
_GDN_EXACT_AUTO_MAX_T: int = 16


@lru_cache(maxsize=1)
def _auto_exact_gdn_min_t() -> int:
    """Minimum `s_len` for default auto `exact_order=True` FP32 Metal GDN (`fs-viwu`).

    - Apple10 (M5) or MLX >= 0.32.5: `min_t = 1` (+2.0% Qwen3.5-4B / +2.5% OvisOCR2 on Base M5
      and eliminates MLX 0.32.5 `mx.fast.gated_delta_update` drift).
    - Earlier Apple Silicon on MLX < 0.32.5 (e.g., M4 Pro / MLX 0.32.4): `min_t = 2` so `T=1`
      retains native `mx.fast.gated_delta_update` throughput (`1.00x`) while `T=2..16` verify
      gets single-pass `exact_order=True` (`0.0 ULP`). Explicit `exact_gdn_order(True)` forces
      `T>=1` everywhere.
    """
    ver_raw = str(getattr(mx, "__version__", "") or "")
    ver_parts: list[int] = []
    for tok in ver_raw.split(".")[:3]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        if not digits:
            break
        ver_parts.append(int(digits))
    while len(ver_parts) < 3:
        ver_parts.append(0)
    if tuple(ver_parts[:3]) >= (0, 32, 5):
        return 1
    try:
        dev_info = mx.device_info() if hasattr(mx, "device_info") else {}
        arch = str(dev_info.get("architecture", "") or "").lower()
        if "applegpu_g17" in arch or "apple10" in arch or "m5" in arch:
            return 1
    except Exception:
        pass
    return 2


@contextmanager
def exact_gdn_order(enabled: bool = True) -> Iterator[None]:
    """Force bit-exact multi-token GDN recurrence (`True`) or native fallback (`False`) within a block."""
    token = _GDN_EXACT_ORDER.set(bool(enabled))
    try:
        yield
    finally:
        _GDN_EXACT_ORDER.reset(token)


@contextmanager
def chunkwise_wy_gdn(mode: bool | str = "on") -> Iterator[None]:
    """Set Chunkwise WY GDN prefill mode (`'auto'`, `'on'`, `'off'`, or bool) within a block."""
    norm_mode = normalize_gdn_chunkwise_wy_mode(mode)
    token = _GDN_CHUNKWISE_WY.set(norm_mode)
    try:
        yield
    finally:
        _GDN_CHUNKWISE_WY.reset(token)


@contextmanager
def exact_verify_context(enabled: bool = True) -> Iterator[None]:
    """Enable 0.0-ULP `B=1` multi-token verify (`multi_row_qmv_exact_bf16` + `exact_gdn_order(True)` + singleton SDPA)."""
    tok_v = _EXACT_VERIFY_MODE.set(bool(enabled))
    tok_g = _GDN_EXACT_ORDER.set(True) if enabled else None
    try:
        yield
    finally:
        if tok_g is not None:
            _GDN_EXACT_ORDER.reset(tok_g)
        _EXACT_VERIFY_MODE.reset(tok_v)


def should_use_apple10_force_fused_sdpa(
    use_apple10_force_fused: bool,
    q: mx.array,
    k: mx.array,
) -> bool:
    """Gate Apple10 D=256 `force_fused=True` SDPA via the unified two-regime predicate (`fs-jkxx`)."""
    if not use_apple10_force_fused:
        return False
    dev = mx.default_device()
    h_q = int(q.shape[1])
    h_kv = max(1, int(k.shape[1]))
    gqa = max(1, h_q // h_kv)
    return should_force_fused_d256_sdpa(
        int(q.shape[2]),
        gqa,
        int(q.shape[-1]),
        device_gen=True,
        dtype=q.dtype,
        is_gpu=(getattr(dev, "type", dev) == mx.DeviceType.gpu),
    )


def _exact_verify_linear(mod: Any, x: mx.array) -> mx.array:
    """Project `x` with single-row MLX rounding (`multi_row_qmv_exact_bf16` / `multi_row_gemv_exact_bf16`)."""
    raw_mod = (
        mod.linear
        if (hasattr(mod, "linear") and isinstance(mod.linear, (nn.QuantizedLinear, nn.Linear)))
        else mod
    )
    orig_shape = x.shape
    in_d = int(orig_shape[-1])
    n_rows = int(x.size // in_d) if in_d > 0 else 0
    if n_rows <= 1:
        return mod(x)
    x_3d = x if x.ndim == 3 else x.reshape(1, n_rows, in_d)
    result: mx.array | None = None
    if isinstance(raw_mod, nn.QuantizedLinear):
        biases = getattr(raw_mod, "biases", None)
        if raw_mod.mode == "affine" and biases is not None and 2 <= n_rows <= 16:
            result = multi_row_qmv_exact_bf16(
                x_3d,
                raw_mod.weight,
                raw_mod.scales,
                biases,
                group_size=int(raw_mod.group_size),
                bits=int(raw_mod.bits),
            )
    elif isinstance(raw_mod, nn.Linear):
        if 2 <= n_rows <= 16:
            result = multi_row_gemv_exact_bf16(x_3d, raw_mod.weight)
    if result is not None:
        bias = getattr(raw_mod, "bias", None)
        if bias is not None:
            result = result + bias
        return result.reshape(*orig_shape[:-1], int(result.shape[-1]))
    flat = x.reshape(n_rows, 1, in_d)
    pieces = [raw_mod(flat[j : j + 1]) for j in range(n_rows)]
    return mx.concatenate(pieces, axis=0).reshape(*orig_shape[:-1], int(pieces[0].shape[-1]))


def _apply_maybe_exact_linear(mod: Any, x: mx.array) -> mx.array:
    if _EXACT_VERIFY_MODE.get() and x.ndim == 3 and int(x.shape[0]) == 1 and 2 <= int(x.shape[1]) <= 16:
        return _exact_verify_linear(mod, x)
    return mod(x)


def _apply_maybe_exact_group(group: Any, x: mx.array) -> dict[str, mx.array]:
    if _EXACT_VERIFY_MODE.get() and x.ndim == 3 and int(x.shape[0]) == 1 and 2 <= int(x.shape[1]) <= 16:
        inner = (
            group.group
            if (hasattr(group, "group") and isinstance(group.group, SpecBucketedLinearGroup))
            else group
        )
        if isinstance(inner, SpecBucketedLinearGroup):
            return inner(x, project_fn=_exact_verify_linear)
    return group(x)


def _exact_verify_embedding_as_linear(
    emb: Any,
    h: mx.array,
    *,
    full_vocab: bool = False,
) -> mx.array:
    """Project `h` `[1, 2..16, D]` through tied `Embedding`/`QuantizedEmbedding`/`PermutedTiedEmbedding` at 0.0 ULP."""
    n_rows = int(h.shape[1])
    result: mx.array | None = None
    if isinstance(emb, PermutedTiedEmbedding):
        use_slice = emb.use_leading_slice and not full_vocab
        if use_slice and emb.has_lead_override:
            if emb.lead_mode == "affine" and emb.lb is not None:
                result = multi_row_qmv_exact_bf16(
                    h,
                    emb.lw,
                    emb.ls,
                    emb.lb,
                    group_size=int(emb.lead_group_size),
                    bits=int(emb.lead_bits),
                )
        elif emb.is_quantized:
            b_src = emb.b_lead if use_slice else emb.biases
            if emb.mode == "affine" and b_src is not None:
                result = multi_row_qmv_exact_bf16(
                    h,
                    emb.w_lead if use_slice else emb.weight,
                    emb.s_lead if use_slice else emb.scales,
                    b_src,
                    group_size=int(emb.group_size),
                    bits=int(emb.bits),
                )
        else:
            w_src = emb.w_lead if use_slice else emb.weight
            result = multi_row_gemv_exact_bf16(h, w_src)
        if result is not None:
            return result
        return mx.concatenate([emb.as_linear(h[:, j : j + 1, :], full_vocab=full_vocab) for j in range(n_rows)], axis=1)

    if isinstance(emb, nn.QuantizedEmbedding):
        biases = getattr(emb, "biases", None)
        if emb.mode == "affine" and biases is not None:
            result = multi_row_qmv_exact_bf16(
                h,
                emb.weight,
                emb.scales,
                biases,
                group_size=int(emb.group_size),
                bits=int(emb.bits),
            )
            if result is not None:
                return result
        return mx.concatenate([emb.as_linear(h[:, j : j + 1, :]) for j in range(n_rows)], axis=1)

    result = multi_row_gemv_exact_bf16(h, emb.weight)
    if result is not None:
        return result
    w_t = emb.weight.T
    return mx.concatenate([mx.matmul(h[:, j : j + 1, :], w_t) for j in range(n_rows)], axis=1)


def _resolve_gdn_exact_order(exact_order: bool | None) -> bool | None:
    """Return explicit `True`/`False` when set by argument or `exact_gdn_order(...)`, else `None` (auto)."""
    if exact_order is not None:
        return bool(exact_order)
    return _GDN_EXACT_ORDER.get()


def _run_gdn_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    prev_rec: mx.array | tuple[mx.array, ...] | None,
    *,
    state_mode: str,
    exact_order: bool | None = None,
    chunkwise_wy: bool | str | None = None,
    layer_idx: int | None = None,
    native_any_b: bool | None = None,
) -> tuple[mx.array, mx.array | tuple[mx.array, ...]]:
    eff_exact = _resolve_gdn_exact_order(exact_order)
    if chunkwise_wy is None:
        ctx_wy = _GDN_CHUNKWISE_WY.get()
        raw_wy: bool | str = "auto" if ctx_wy is None else ctx_wy
    else:
        raw_wy = chunkwise_wy
    eff_wy = normalize_gdn_chunkwise_wy_mode(raw_wy)
    force_native = _GDN_FORCE_NATIVE.get()
    env_metal = False if force_native else _use_gdn_metal_override()
    use_gdn_kernel = (
        state_mode in GDN_BLK32_STATE_MODES
        or (state_mode == "bf16" and env_metal is not False)
        or (env_metal is True)
    )
    b_sz = int(q.shape[0]) if q.ndim >= 1 else 0
    s_len = int(q.shape[1]) if q.ndim >= 2 else 0
    hk = int(q.shape[2]) if q.ndim >= 3 else 0
    dk = int(q.shape[-1]) if q.ndim >= 1 else 0
    hv = int(v.shape[2]) if v.ndim >= 3 else 0
    dv = int(v.shape[3]) if v.ndim >= 4 else 0

    prev_is_fp32_compat = (
        prev_rec is None
        or isinstance(prev_rec, tuple)
        or prev_rec.dtype == mx.float32
    )
    g_is_3d_compat = g.ndim == 3 or (g.ndim == 4 and int(g.shape[-1]) == 1)
    metal_gpu_ok = mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu
    fp32_exact_metal_ok = (
        state_mode == "fp32"
        and dk == 128
        and prev_is_fp32_compat
        and g_is_3d_compat
        and metal_gpu_ok
    )

    if eff_exact is True and s_len >= 1:
        if fp32_exact_metal_ok:
            # Single-launch exact-order FP32 Metal kernel (`_gdn_exact_decode_kernel`, 1*(R+W) state DRAM)
            # preserves full FP32 `g` precision and routes both `T=1` and `T>1` through the identical
            # reduction tree (`0.0 ULP` across `T=1..16` on MLX 0.32.4/Apple9 and MLX 0.32.5/Apple10).
            return gdn_delta_update(
                q,
                k,
                v,
                g,
                beta,
                prev_rec,
                state_mode="fp32",
                exact_order=True,
                layer_idx=layer_idx,
            )
        if s_len > 1:
            # Fallback for non-128 `dk`, quantized/BF16 states (which requantize per step), or CPU:
            # replay sequential `T=1` steps so outputs and state match `T=1` decode to `0.0 ULP`.
            rec = prev_rec
            ys: list[mx.array] = []
            for j in range(s_len):
                yj, rec = _run_gdn_recurrence(
                    q[:, j : j + 1],
                    k[:, j : j + 1],
                    v[:, j : j + 1],
                    g[:, j : j + 1],
                    beta[:, j : j + 1],
                    rec,
                    state_mode=state_mode,
                    exact_order=False,
                    layer_idx=layer_idx,
                )
                ys.append(yj)
            return mx.concatenate(ys, axis=1), rec

    # fs-viwu: default FP32 dk==128 T<=16 decode/verify on Metal GPU to exact_order=True Metal kernel
    # (min_t=1 on Apple10/MLX>=0.32.5 for +2.0-2.5% M5 decode + cross-MLX parity; min_t=2 on Apple9/MLX<0.32.5
    # to preserve 1.00x M4 Pro T=1 decode; s_len>16/CPU/quant/False always fall back cleanly).
    if (
        eff_exact is None
        and env_metal is not False
        and _auto_exact_gdn_min_t() <= s_len <= _GDN_EXACT_AUTO_MAX_T
        and fp32_exact_metal_ok
    ):
        return gdn_delta_update(
            q,
            k,
            v,
            g,
            beta,
            prev_rec,
            state_mode="fp32",
            exact_order=True,
            layer_idx=layer_idx,
        )

    # Unconditionally block Chunkwise WY under `_GDN_FORCE_NATIVE` or `FAST_QWEN3_USE_GDN_METAL=0`
    # (`env_metal is False`) so autograd/VJP callers never dispatch into non-differentiable Metal kernels.
    wy_blocked_by_env = force_native or (env_metal is False)
    if (
        not wy_blocked_by_env
        and eff_exact is not True
        and metal_gpu_ok
        and g_is_3d_compat
        and hk > 0
        and hv > 0
        and (hv % hk == 0)
        and resolve_gdn_chunkwise_wy(
            eff_wy,
            t_len=s_len,
            exact_order=False,
            has_mask=False,
            dk=dk,
            dv=dv,
            batch_size=b_sz,
            state_mode=state_mode,
        )
    ):
        return gdn_chunkwise_wy_prefill(
            q,
            k,
            v,
            g,
            beta,
            prev_rec,
            state_mode=state_mode,
            use_kernel=True,
        )

    if use_gdn_kernel:
        return gdn_delta_update(
            q,
            k,
            v,
            g,
            beta,
            prev_rec,
            state_mode=state_mode,
            chunkwise_wy="off",
            layer_idx=layer_idx,
            native_any_b=native_any_b,
        )
    if isinstance(prev_rec, tuple):
        prev_dense: mx.array | None = dequantize_gdn_state(prev_rec, dtype=mx.float32)
    else:
        prev_dense = prev_rec
    y, new_rec = mx.fast.gated_delta_update(q, k, v, g, beta, prev_dense)
    if state_mode == "bf16" and new_rec.dtype != mx.bfloat16:
        new_rec = new_rec.astype(mx.bfloat16)
    return y, new_rec


_ORIG_RUN_GDN_RECURRENCE = _run_gdn_recurrence


_VALID_GDN_VERIFY_STRATEGIES: frozenset[str] = frozenset({"exact_replay", "trace", "tree_wy_replay"})


def _apply_tree_depthwise_conv1d(
    conv_in: mx.array,
    conv_weight: mx.array,
    parent_ids: mx.array | Sequence[int] | np.ndarray,
    conv_k: int,
) -> mx.array:
    """Apply depthwise causal `conv1d` along tree parent links `[B, N]` without host sync."""
    b_sz = int(conv_in.shape[0])
    hist_len = int(conv_k) - 1
    n_len = int(conv_in.shape[1]) - hist_len
    if isinstance(parent_ids, mx.array):
        p = parent_ids if parent_ids.dtype == mx.int32 else parent_ids.astype(mx.int32)
        p_2d = mx.broadcast_to(p[None, :], (b_sz, n_len)) if p.ndim == 1 else mx.broadcast_to(p, (b_sz, n_len))
    else:
        p_np = np.asarray(parent_ids, dtype=np.int32)
        if p_np.ndim == 1:
            p_np = np.broadcast_to(p_np[None, :], (b_sz, n_len))
        p_2d = mx.array(np.ascontiguousarray(p_np, dtype=np.int32), dtype=mx.int32)

    w_2d = conv_weight[..., 0].astype(mx.float32)  # [C, K]  # guard: allow-fp32
    cur = mx.broadcast_to(mx.arange(n_len, dtype=mx.int32)[None, :], (b_sz, n_len))
    past = mx.zeros((b_sz, n_len), dtype=mx.int32)
    idx_last = hist_len + cur
    acc = mx.take_along_axis(conv_in, idx_last[:, :, None], axis=1).astype(mx.float32) * w_2d[:, conv_k - 1][None, None, :]  # guard: allow-fp32
    neg_one = mx.array(-1, dtype=mx.int32)
    zero_i = mx.array(0, dtype=mx.int32)
    for step in range(1, conv_k):
        in_tree = cur >= 0
        safe_cur = mx.maximum(cur, zero_i)
        next_p = mx.take_along_axis(p_2d, safe_cur, axis=1)
        cur = mx.where(in_tree, next_p, neg_one)
        past = mx.where(cur < 0, past + 1, zero_i)
        tap_idx = mx.where(cur >= 0, hist_len + cur, mx.maximum(hist_len - past, zero_i))
        tap_val = mx.take_along_axis(conv_in, tap_idx[:, :, None], axis=1).astype(mx.float32)  # guard: allow-fp32
        acc = acc + tap_val * w_2d[:, conv_k - 1 - step][None, None, :]
    return acc.astype(conv_in.dtype)


class DeltaSlotCache:
    """Fixed-size `O(1)` depthwise-conv + recurrent state for a `GatedDeltaNet` layer, with zero-GEMM rollback."""

    def __init__(
        self,
        conv_state: mx.array | None = None,
        rec_state: mx.array | None = None,
        *,
        state_mode: str = "fp32",
        rec_codes: mx.array | None = None,
        rec_scales: mx.array | None = None,
        rec_ef: mx.array | None = None,
        verify_strategy: str = "exact_replay",
        replay_window: int = 16,
    ) -> None:
        if verify_strategy not in _VALID_GDN_VERIFY_STRATEGIES:
            raise ValueError(
                f"Unsupported verify_strategy={verify_strategy!r}; expected one of {sorted(_VALID_GDN_VERIFY_STRATEGIES)}"
            )
        if int(replay_window) < 1:
            raise ValueError(f"replay_window must be >= 1, got {replay_window}")
        self.conv_state = conv_state
        self.state_mode: str = normalize_gdn_state_mode(state_mode)
        self.verify_strategy: str = str(verify_strategy)
        self.replay_window: int = int(replay_window)
        self._rec_state: mx.array | None = None
        self.rec_codes: mx.array | None = None
        self.rec_scales: mx.array | None = None
        self.rec_ef: mx.array | None = None
        self._replay_ring: ReplaySsmRingBuffer | None = (
            ReplaySsmRingBuffer(window_size=self.replay_window)
            if self.verify_strategy == "tree_wy_replay"
            else None
        )
        self.record_verify_trace: bool = False
        self._verify_trace: (
            tuple[
                mx.array,
                mx.array,
                mx.array,
                mx.array,
                mx.array,
                mx.array,
                mx.array | tuple[mx.array, ...] | None,
            ]
            | None
        ) = None
        self._tree_wy_pending: (
            tuple[
                mx.array,
                mx.array | None,
                mx.array,
                mx.array,
                mx.array,
                mx.array | Sequence[int] | np.ndarray | None,
            ]
            | None
        ) = None
        self._verify_trace_exact_order: bool = False
        if rec_codes is not None and rec_scales is not None:
            self.rec_state = (rec_codes, rec_scales, rec_ef)
        elif rec_state is not None:
            self.rec_state = rec_state

    @property
    def rec_state(self) -> mx.array | None:
        packed = self._raw_rec_snapshot()
        if isinstance(packed, tuple):
            return dequantize_gdn_state(packed, dtype=mx.float32)
        return packed

    @rec_state.setter
    def rec_state(self, value: mx.array | tuple[mx.array | None, ...] | None) -> None:
        if self._replay_ring is not None:
            self._replay_ring.reset()
        self._tree_wy_pending = None
        mode = self.state_mode
        if value is None:
            self._store_rec_output(None)
            return
        if isinstance(value, tuple):
            if mode == "int8_blk32":
                self._store_rec_output((value[0], value[1]))
            elif mode == "int8_ef4":
                ef = value[2] if len(value) > 2 else None
                if ef is None:
                    ef = mx.zeros((*value[0].shape[:3], int(value[0].shape[3]) // 4), dtype=mx.uint16)
                self._store_rec_output((value[0], value[1], ef))
            else:
                target_dt = mx.bfloat16 if mode == "bf16" else mx.float32
                self._store_rec_output(dequantize_gdn_state(value, dtype=target_dt))
            return
        if (
            mode in GDN_BLK32_STATE_MODES
            and value.ndim == 4
            and int(value.shape[-1]) >= 32
            and int(value.shape[-1]) % 32 == 0
        ):
            self._store_rec_output(
                quantize_gdn_state_ef4(value) if mode == "int8_ef4" else quantize_gdn_state_blk32(value)
            )
        elif mode == "bf16" and value.dtype != mx.bfloat16:
            self._store_rec_output(value.astype(mx.bfloat16))
        elif mode == "fp32" and value.dtype != mx.float32:
            self._store_rec_output(value.astype(mx.float32))
        else:
            self._store_rec_output(value)

    def _raw_rec_base(self) -> mx.array | tuple[mx.array, ...] | None:
        if self.state_mode in GDN_BLK32_STATE_MODES and self.rec_codes is not None and self.rec_scales is not None:
            if self.rec_ef is not None:
                return (self.rec_codes, self.rec_scales, self.rec_ef)
            return (self.rec_codes, self.rec_scales)
        return self._rec_state

    def flush_replay_ring(self) -> None:
        """Flush any deferred ReplaySSM ring entries into base `rec_state` in FP32."""
        if self._replay_ring is not None and self._replay_ring.has_pending:
            flushed = self._replay_ring.flush(
                self._raw_rec_base(),
                state_mode=self.state_mode,
                exact_order=False,
            )
            self._store_rec_output(flushed)

    def _raw_rec_snapshot(self) -> mx.array | tuple[mx.array, ...] | None:
        self.flush_replay_ring()
        return self._raw_rec_base()

    def _store_rec_output(self, new_rec: mx.array | tuple[mx.array, ...] | None) -> None:
        if isinstance(new_rec, tuple):
            self.rec_codes, self.rec_scales = new_rec[0], new_rec[1]
            self.rec_ef = new_rec[2] if len(new_rec) > 2 else None
            self._rec_state = None
        else:
            self._rec_state = new_rec
            self.rec_codes = None
            self.rec_scales = None
            self.rec_ef = None

    def eval_arrays(self) -> list[mx.array]:
        """Return live MLX arrays (`conv_state`, base `rec_state`, and pending ring buffers) without flushing."""
        arrs: list[mx.array] = []
        if self.conv_state is not None:
            arrs.append(self.conv_state)
        base = self._raw_rec_base()
        if isinstance(base, tuple):
            arrs.extend(base)
        elif base is not None:
            arrs.append(base)
        if self._replay_ring is not None and self._replay_ring.has_pending:
            arrs.extend(self._replay_ring.arrays())
        return arrs

    def clear_verify_trace(self, *, discard_pending: bool = False) -> None:
        if self._tree_wy_pending is not None and not discard_pending:
            raise RuntimeError(
                "DeltaSlotCache has uncommitted Tree-WY verify trace; "
                "call commit_full_accepted() / rollback_to_accepted() or clear_verify_trace(discard_pending=True)"
            )
        self._verify_trace = None
        self._tree_wy_pending = None
        self.record_verify_trace = False
        self._verify_trace_exact_order = False

    def commit_full_accepted(self, conv_k: int) -> None:
        """Commit all tokens from a full-accept verify pass (`tree_wy_replay`) or clear legacy trace."""
        if self._tree_wy_pending is not None:
            n_full = int(self._tree_wy_pending[2].shape[1])
            self.rollback_to_accepted(n_full, conv_k, exact_order=False)
            return
        self.clear_verify_trace()

    def rollback_to_accepted(
        self,
        accepted_tokens: int,
        conv_k: int,
        *,
        exact_order: bool | None = None,
        accepted_indices: Sequence[int] | None = None,
    ) -> None:
        """Advance pre-verify state across `accepted_tokens` using already-computed `(q, k, v, g, beta)` (`0` GEMMs)."""
        if self._tree_wy_pending is not None:
            eff_exact_tw = (
                bool(exact_order)
                if exact_order is not None
                else bool(self._verify_trace_exact_order or (_GDN_EXACT_ORDER.get() is True))
            )
            if eff_exact_tw:
                raise ValueError(
                    "DeltaSlotCache tree_wy_replay commit/rollback requires exact_order=False"
                )
            conv_in, orig_conv, k_all, vt_all, g_all, _ = self._tree_wy_pending
            b_sz_tw = int(k_all.shape[0])
            if self._replay_ring is None:
                eff_w = min(self.replay_window, 8) if b_sz_tw >= 16 else self.replay_window
                self._replay_ring = ReplaySsmRingBuffer(window_size=eff_w)
            if accepted_indices is not None:
                idx_list = [int(i) for i in accepted_indices]
                if len(idx_list) != int(accepted_tokens):
                    raise ValueError(
                        f"len(accepted_indices)={len(idx_list)} must equal accepted_tokens={accepted_tokens}"
                    )
                n_acc = len(idx_list)
            else:
                idx_list = None
                n_acc = int(accepted_tokens)
            k_hist = int(conv_k) - 1
            if n_acc <= 0:
                self.conv_state = (
                    orig_conv
                    if orig_conv is not None
                    else mx.contiguous(conv_in[:, :k_hist, :])
                )
                self._replay_ring.record_rollback()
            else:
                if idx_list is None:
                    self.conv_state = mx.contiguous(conv_in[:, n_acc : n_acc + k_hist, :])
                    k_acc = k_all[:, :n_acc]
                    vt_acc = vt_all[:, :n_acc]
                    g_acc = g_all[:, :n_acc]
                else:
                    idx_mx = mx.array(idx_list, dtype=mx.int32)
                    qkv_acc = mx.take(conv_in[:, k_hist:, :], idx_mx, axis=1)
                    hist_qkv = mx.concatenate([conv_in[:, :k_hist, :], qkv_acc], axis=1)
                    self.conv_state = mx.contiguous(hist_qkv[:, -k_hist:, :])
                    k_acc = mx.take(k_all, idx_mx, axis=1)
                    vt_acc = mx.take(vt_all, idx_mx, axis=1)
                    g_acc = mx.take(g_all, idx_mx, axis=1)
                new_base, flushed = self._replay_ring.append_and_maybe_flush(
                    self._raw_rec_base(),
                    k_acc,
                    vt_acc,
                    g=g_acc,
                    state_mode=self.state_mode,
                    exact_order=False,
                )
                if flushed:
                    self._store_rec_output(new_base)
            self.clear_verify_trace(discard_pending=True)
            return

        if self._verify_trace is None:
            raise RuntimeError("No verify trace recorded on DeltaSlotCache")
        conv_in, q, k, v, g, beta, prev_rec = self._verify_trace
        eff_exact: bool | None
        if exact_order is not None:
            eff_exact = bool(exact_order)
        elif self._verify_trace_exact_order:
            eff_exact = True
        else:
            eff_exact = _GDN_EXACT_ORDER.get()
        n_acc = int(accepted_tokens)
        if n_acc <= 0:
            self.conv_state = mx.contiguous(conv_in[:, : conv_k - 1, :])
            self._store_rec_output(prev_rec)
        else:
            self.conv_state = mx.contiguous(conv_in[:, n_acc : n_acc + conv_k - 1, :])
            _, new_rec = _run_gdn_recurrence(
                q[:, :n_acc],
                k[:, :n_acc],
                v[:, :n_acc],
                g[:, :n_acc],
                beta[:, :n_acc],
                prev_rec,
                state_mode=self.state_mode,
                exact_order=eff_exact,
            )
            self._store_rec_output(new_rec)
        self.clear_verify_trace()

    def commit_tree_path(self, accepted_indices: Sequence[int], conv_k: int) -> None:
        """Commit a root-anchored accepted tree path into the ReplaySSM ring (deferred FP32 flush)."""
        self.rollback_to_accepted(
            len(accepted_indices),
            conv_k,
            exact_order=False,
            accepted_indices=accepted_indices,
        )


def _detach_copy(arr: mx.array) -> mx.array:
    """Create a fresh contiguous allocation that never aliases a sparse or larger source bank."""
    if arr.size == 0:
        return mx.zeros(arr.shape, dtype=arr.dtype)
    return mx.contiguous(mx.take(arr, mx.arange(arr.shape[0], dtype=mx.int32), axis=0))


def _detach_quant_tuple(
    parts: tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array],
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Detach-copy and materialize packed `(kw, ks, kb, vw, vs, vb)` tensors off any sparse bank."""
    kw = _detach_copy(parts[0])
    ks = _detach_copy(parts[1])
    kb = _detach_copy(parts[2])
    vw = _detach_copy(parts[3])
    vs = _detach_copy(parts[4])
    vb = _detach_copy(parts[5])
    mx.eval(kw, ks, kb, vw, vs, vb)  # guard: allow-eval
    return (kw, ks, kb, vw, vs, vb)


_VALID_QUANT_CHUNK_MODES: frozenset[str] = frozenset({"q8", "q4_quarot"})
_VALID_KV_FLOAT_DTYPES: frozenset[mx.Dtype] = frozenset({mx.bfloat16, mx.float16, mx.float32})
_VALID_I8_CODE_DTYPES: frozenset[mx.Dtype] = frozenset({mx.int8})


def _parse_and_validate_window_sig(sig: Any) -> tuple[str, int, int, int, int, int, bool]:
    """Strictly parse and validate a `kv_win_v1` signature byte string."""
    if not isinstance(sig, (bytes, bytearray)):
        raise ValueError(f"kv_win_v1 signature must be bytes, got {type(sig).__name__}")
    try:
        parts = bytes(sig).decode("ascii").split(":")
    except UnicodeDecodeError as exc:
        raise ValueError("kv_win_v1 signature must be valid ASCII") from exc
    if len(parts) != 7:
        raise ValueError(f"kv_win_v1 signature must have 7 fields, got {len(parts)}")
    sig_mode = parts[0]
    if sig_mode not in _VALID_QUANT_CHUNK_MODES:
        raise ValueError(f"Unsupported kv_win_v1 mode {sig_mode!r}")
    try:
        bits = int(parts[1])
        gs = int(parts[2])
        n_sinks = int(parts[3])
        n_hot = int(parts[4])
        page_size = int(parts[5])
    except ValueError as exc:
        raise ValueError(f"Malformed numeric field in kv_win_v1 signature {sig!r}") from exc
    quarot_raw = parts[6]
    if quarot_raw not in ("0", "1"):
        raise ValueError(f"Invalid kv_win_v1 quarot flag {quarot_raw!r}")
    src_quarot = quarot_raw == "1"
    if bits not in (4, 8):
        raise ValueError(f"Unsupported kv_win_v1 bits {bits}")
    if gs not in (32, 64, 128):
        raise ValueError(f"Unsupported kv_win_v1 group_size {gs}")
    if n_sinks < 0 or n_hot < 0 or page_size < 1:
        raise ValueError(
            f"Invalid kv_win_v1 window params: n_sinks={n_sinks}, n_hot={n_hot}, page_size={page_size}"
        )
    if (sig_mode == "q4_quarot") != (bits == 4 and src_quarot):
        raise ValueError(
            f"Inconsistent kv_win_v1 signature mode={sig_mode!r} bits={bits} quarot={int(src_quarot)}"
        )
    return (sig_mode, bits, gs, n_sinks, n_hot, page_size, src_quarot)


def _validate_quant_sixpack(
    parts: Sequence[Any],
    *,
    bits: int,
    group_size: int,
    label: str,
) -> tuple[int, int, int]:
    """Validate a packed `(kw, ks, kb, vw, vs, vb)` 6-tuple and return `(b, h_kv, head_dim)`."""
    if len(parts) != 6 or not all(isinstance(p, mx.array) for p in parts):
        raise ValueError(f"{label} must contain 6 mx.array tensors")
    kw, ks, kb, vw, vs, vb = parts
    if kw.ndim != 4 or ks.ndim != 4 or kb.ndim != 4 or vw.ndim != 4 or vs.ndim != 4 or vb.ndim != 4:
        raise ValueError(f"{label} tensors must be 4D")
    if kw.dtype != mx.uint32 or vw.dtype != mx.uint32:
        raise ValueError(f"{label} packed weights must be uint32, got {kw.dtype}/{vw.dtype}")
    if ks.dtype not in _VALID_KV_FLOAT_DTYPES or not (ks.dtype == kb.dtype == vs.dtype == vb.dtype):
        raise ValueError(
            f"{label} scales/biases must share a floating dtype, got {ks.dtype}/{kb.dtype}/{vs.dtype}/{vb.dtype}"
        )
    if kw.shape != vw.shape or not (ks.shape == kb.shape == vs.shape == vb.shape):
        raise ValueError(f"{label} K/V tensor shapes must match")
    if kw.shape[:3] != ks.shape[:3]:
        raise ValueError(f"{label} packed weight and scale leading shapes must match")
    pack_d = int(kw.shape[3])
    if pack_d <= 0 or (pack_d * 32) % bits != 0:
        raise ValueError(f"{label} invalid packed head dimension {pack_d} for bits={bits}")
    d = (pack_d * 32) // bits
    if d % group_size != 0 or int(ks.shape[3]) != d // group_size:
        raise ValueError(
            f"{label} scale group count {int(ks.shape[3])} does not match head_dim={d} / group_size={group_size}"
        )
    b, h_kv = int(kw.shape[0]), int(kw.shape[1])
    if b <= 0 or h_kv <= 0:
        raise ValueError(f"Invalid {label} dims {(b, h_kv, d)}")
    return (b, h_kv, d)


def _classify_kv_chunk_payload(chunk: Any) -> tuple[tuple[str, ...], tuple[int, int, int] | None]:
    """Validate one KV chunk payload and return `(contiguous_run_key, (b, h_kv, head_dim) | None)`."""
    if not isinstance(chunk, tuple):
        raise ValueError(f"KV chunk payload must be a tuple, got {type(chunk).__name__}")
    n = len(chunk)
    if n == 3 and isinstance(chunk[0], (bytes, bytearray)) and bytes(chunk[0]) == b"kv_win_v1":
        _, src_bits, src_gs, _, _, _, src_quarot = _parse_and_validate_window_sig(chunk[1])
        segs = chunk[2]
        if not isinstance(segs, (tuple, list)):
            raise ValueError(f"kv_win_v1 segments must be a tuple or list, got {type(segs).__name__}")
        dims: tuple[int, int, int] | None = None
        for seg in segs:
            if not isinstance(seg, (tuple, list)) or not seg or not isinstance(seg[0], (bytes, bytearray)):
                raise ValueError("Malformed kv_win_v1 segment")
            seg_kind = bytes(seg[0])
            if seg_kind == b"bf16":
                if len(seg) != 3 or not isinstance(seg[1], mx.array) or not isinstance(seg[2], mx.array):
                    raise ValueError("kv_win_v1 b'bf16' segment must be (b'bf16', k, v) with mx.array tensors")
                ks_arr, vs_arr = seg[1], seg[2]
                if ks_arr.ndim != 4 or ks_arr.shape != vs_arr.shape:
                    raise ValueError("kv_win_v1 b'bf16' segment K/V must be 4D with matching shapes")
                if ks_arr.dtype != vs_arr.dtype or ks_arr.dtype not in _VALID_KV_FLOAT_DTYPES:
                    raise ValueError(
                        f"kv_win_v1 b'bf16' segment K/V must share a floating dtype, got {ks_arr.dtype}/{vs_arr.dtype}"
                    )
                seg_dims = (int(ks_arr.shape[0]), int(ks_arr.shape[1]), int(ks_arr.shape[3]))
                if seg_dims[0] <= 0 or seg_dims[1] <= 0 or seg_dims[2] <= 0:
                    raise ValueError(f"Invalid kv_win_v1 b'bf16' segment dims {seg_dims}")
            elif seg_kind == b"quant":
                if len(seg) != 7:
                    raise ValueError("kv_win_v1 b'quant' segment must have length 7")
                seg_dims = _validate_quant_sixpack(
                    seg[1:], bits=src_bits, group_size=src_gs, label="kv_win_v1 b'quant' segment"
                )
            else:
                raise ValueError(f"Unknown windowed KV segment kind {seg[0]!r}")
            if src_quarot and (seg_dims[2] % 64 != 0):
                raise ValueError(f"QuaRot kv_win_v1 head_dim {seg_dims[2]} must be divisible by 64")
            if dims is None:
                dims = seg_dims
            elif seg_dims != dims:
                raise ValueError(f"Mismatched kv_win_v1 segment dims {seg_dims} != {dims}")
        return (("kv_win_v1",), dims)

    if n == 7 and isinstance(chunk[0], (bytes, bytearray, str)):
        raw_tag = chunk[0]
        if isinstance(raw_tag, (bytes, bytearray)):
            try:
                src_mode = bytes(raw_tag).decode("ascii")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid quantized KV chunk mode tag {raw_tag!r}") from exc
        else:
            src_mode = raw_tag
        if src_mode not in _VALID_QUANT_CHUNK_MODES:
            raise ValueError(f"Unsupported quantized KV chunk mode {src_mode!r}")
        src_bits = 4 if src_mode == "q4_quarot" else 8
        dims = _validate_quant_sixpack(
            chunk[1:], bits=src_bits, group_size=64, label=f"Quantized {src_mode!r} KV chunk"
        )
        return (("quant7", src_mode, str(chunk[2].dtype)), dims)

    if n == 4:
        if not all(isinstance(p, mx.array) for p in chunk):
            raise ValueError("Legacy INT8 KV chunk must contain 4 mx.array tensors")
        kq, ks, vq, vs = chunk
        if kq.ndim != 4 or ks.ndim != 4 or vq.ndim != 4 or vs.ndim != 4:
            raise ValueError("Legacy INT8 KV chunk tensors must be 4D")
        if kq.dtype != vq.dtype or kq.dtype not in _VALID_I8_CODE_DTYPES:
            raise ValueError(
                f"Legacy INT8 KV codes must share an int8 dtype, got {kq.dtype}/{vq.dtype}"
            )
        if ks.dtype != vs.dtype or ks.dtype not in _VALID_KV_FLOAT_DTYPES:
            raise ValueError(
                f"Legacy INT8 KV scales must share a floating dtype, got {ks.dtype}/{vs.dtype}"
            )
        if kq.shape != vq.shape or ks.shape != vs.shape or kq.shape[:3] != ks.shape[:3]:
            raise ValueError("Legacy INT8 KV chunk tensor shapes must match")
        dims = (int(kq.shape[0]), int(kq.shape[1]), int(kq.shape[3]))
        if dims[0] <= 0 or dims[1] <= 0 or dims[2] <= 0:
            raise ValueError(f"Invalid legacy INT8 KV chunk dims {dims}")
        scale_dim = int(ks.shape[3])
        if scale_dim not in (1, dims[2]):
            raise ValueError(
                f"Legacy INT8 KV scale dim {scale_dim} incompatible with head_dim {dims[2]}"
            )
        return (("i8", str(scale_dim), str(ks.dtype)), dims)

    if n == 2:
        if not (isinstance(chunk[0], mx.array) and isinstance(chunk[1], mx.array)):
            raise ValueError("BF16 KV chunk must contain 2 mx.array tensors")
        k_arr, v_arr = chunk
        if k_arr.ndim != 4 or v_arr.ndim != 4 or k_arr.shape != v_arr.shape:
            raise ValueError("BF16 KV chunk tensors must be 4D with matching shapes")
        if k_arr.dtype != v_arr.dtype or k_arr.dtype not in _VALID_KV_FLOAT_DTYPES:
            raise ValueError(
                f"BF16 KV chunk tensors must share a floating dtype, got {k_arr.dtype}/{v_arr.dtype}"
            )
        dims = (int(k_arr.shape[0]), int(k_arr.shape[1]), int(k_arr.shape[3]))
        if dims[0] <= 0 or dims[1] <= 0 or dims[2] <= 0:
            raise ValueError(f"Invalid BF16 KV chunk dims {dims}")
        return (("bf16", str(k_arr.dtype)), dims)

    raise ValueError(f"Unsupported KV chunk payload format (len={n})")


def _detach_window_payload(payload: tuple[Any, ...]) -> tuple[Any, ...]:
    """Detach-copy and materialize all tensors in a `kv_win_v1` payload off any sparse/live bank."""
    if not (isinstance(payload, tuple) and len(payload) == 3 and payload[0] == b"kv_win_v1"):
        return payload
    detached_segs: list[tuple[Any, ...]] = []
    to_eval: list[mx.array] = []
    for seg in payload[2]:
        kind = seg[0]
        if kind == b"bf16":
            k_c = _detach_copy(seg[1])
            v_c = _detach_copy(seg[2])
            detached_segs.append((b"bf16", k_c, v_c))
            to_eval.extend((k_c, v_c))
        elif kind == b"quant":
            q_parts = tuple(_detach_copy(arr) for arr in seg[1:])
            detached_segs.append((b"quant", *q_parts))
            to_eval.extend(q_parts)
        else:
            detached_segs.append(seg)
    if to_eval:
        mx.eval(*to_eval)  # guard: allow-eval
    return (payload[0], payload[1], tuple(detached_segs))


def _snapshot_all_sparse_unmapped(
    planes: Sequence[SparseKvSlotBuffer],
) -> tuple[
    list[tuple[SparseKvSlotBuffer, list[tuple[int, int]]]],
    list[tuple[SparseKvSlotBuffer, list[tuple[int, int]]]],
]:
    """Snapshot all unmapped/deferred `(sid, lp)` entries across `planes` under `pool._lock`."""
    pre_unmapped: list[tuple[SparseKvSlotBuffer, list[tuple[int, int]]]] = []
    pre_deferred: list[tuple[SparseKvSlotBuffer, list[tuple[int, int]]]] = []
    by_pool: dict[int, tuple[SparseKvPagePool, list[SparseKvSlotBuffer]]] = {}
    seen_planes: set[int] = set()
    for plane in planes:
        pl_id = id(plane)
        if pl_id in seen_planes:
            continue
        seen_planes.add(pl_id)
        pid = id(plane.pool)
        entry = by_pool.get(pid)
        if entry is None:
            by_pool[pid] = (plane.pool, [plane])
        else:
            entry[1].append(plane)
    for pool, pool_planes in by_pool.values():
        if pool.closed:
            continue
        with pool._lock:
            if pool.closed:
                continue
            for plane in pool_planes:
                if plane._closed:
                    continue
                u_list: list[tuple[int, int]] = []
                d_list: list[tuple[int, int]] = []
                for sid in range(plane.b_slots):
                    k_row = plane._slot_k_pages[sid]
                    v_row = plane._slot_v_pages[sid]
                    dset = plane._slot_deferred_pages[sid]
                    for lp in range(plane.pages_per_slot):
                        if k_row[lp] is None and (plane.single_buffer or v_row[lp] is None):
                            u_list.append((sid, lp))
                        elif lp in dset:
                            d_list.append((sid, lp))
                if u_list:
                    pre_unmapped.append((plane, u_list))
                if d_list:
                    pre_deferred.append((plane, d_list))
    return pre_unmapped, pre_deferred


def _unmap_sparse_trailing_pages(
    planes: Sequence[SparseKvSlotBuffer],
    keep_tokens: int,
    *,
    deferred_fence: bool = False,
) -> int:
    """Unmap and release any sparse pages at token offsets strictly beyond `keep_tokens` across all slots."""
    return unmap_sparse_trailing_pages(planes, keep_tokens, deferred_fence=deferred_fence)


class GrowingKVCache:
    """Chunk-allocated `O(1)` decode KV cache supporting `bf16`, fused-`qmm` `q8`, `q4_quarot`, opt-in placement-sparse `_qcache`, and 32B `Hist11Exact` sketch shortlisting."""

    def __init__(
        self,
        step: int = 256,
        *,
        kv_i8: bool | str = False,
        kv_sketch_k: int | None = None,
        kv_sketch_min_len: int = 16384,
        kv_sketch_n_sinks: int = 16,
        kv_sketch_n_local: int = 128,
        kv_sketch_profile: RoPEProfile = ROPE_QWEN35_D256,
        kv_bf16_window: bool | None = None,
        sparse_pool: SparseKvPagePool | None = None,
        sparse_capacity: int | None = None,
    ) -> None:
        if (sparse_pool is None) != (sparse_capacity is None):
            raise ValueError("Pass sparse_pool and sparse_capacity together")
        eff_sparse_cap: int | None = None
        if sparse_pool is not None:
            if not isinstance(sparse_pool, SparseKvPagePool):
                raise TypeError(
                    f"sparse_pool must be a SparseKvPagePool or None; got {type(sparse_pool).__name__}"
                )
            if (
                isinstance(sparse_capacity, (bool, np.bool_))
                or not isinstance(sparse_capacity, (int, np.integer))
                or int(sparse_capacity) <= 0
            ):
                raise ValueError(f"sparse_capacity must be a positive integer, got {sparse_capacity!r}")
            eff_sparse_cap = int(sparse_capacity)
        self.step: int = int(step)
        self.kv_mode: KVMode = normalize_kv_mode(kv_i8)
        self.kv_i8: bool = self.kv_mode != "bf16"
        self.use_quarot: bool = self.kv_mode == "q4_quarot"
        if sparse_pool is not None and self.kv_mode == "bf16":
            raise ValueError(
                "GrowingKVCache placement-sparse backing requires quantized kv_i8 ('q8' or 'q4_quarot')"
            )
        self._sparse_pool: SparseKvPagePool | None = sparse_pool
        self._sparse_capacity: int | None = eff_sparse_cap
        self._closed: bool = False
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.k_scales: mx.array | None = None
        self.v_scales: mx.array | None = None
        self._offset: int = 0
        self._shared_prefix_bf16: tuple[mx.array, mx.array] | None = None
        self.kv_sketch_k: int | None = None if kv_sketch_k is None else int(kv_sketch_k)
        self.kv_sketch_min_len: int = int(kv_sketch_min_len)
        self.kv_sketch_n_sinks: int = int(kv_sketch_n_sinks)
        self.kv_sketch_n_local: int = int(kv_sketch_n_local)
        self.kv_sketch_profile: RoPEProfile = kv_sketch_profile
        self._sketch: SketchKVCache | None = None
        if self.kv_sketch_k is not None:
            if self.kv_sketch_k <= self.kv_sketch_n_sinks + self.kv_sketch_n_local:
                raise ValueError("kv_sketch_k must exceed kv_sketch_n_sinks + kv_sketch_n_local")
        # Default Sink8+Hot32 BF16 window ON for q4_quarot when kv_sketch_k is inactive (`fs-gadf`, `fs-hnqq`)
        eff_bf16_win = self.use_quarot if kv_bf16_window is None else bool(kv_bf16_window)
        use_window = eff_bf16_win and self.kv_sketch_k is None
        self._qcache: QuantizedKVCache | None = (
            QuantizedKVCache(
                step=self.step,
                bits=4 if self.use_quarot else 8,
                group_size=64,
                use_quarot=self.use_quarot,
                bf16_window=use_window,
                sparse_pool=self._sparse_pool,
                sparse_capacity=self._sparse_capacity,
            )
            if self.kv_mode != "bf16"
            else None
        )

    @property
    def is_placement_sparse(self) -> bool:
        return bool(self._qcache is not None and self._qcache.is_placement_sparse)

    @property
    def sparse_pool(self) -> SparseKvPagePool | None:
        return self._sparse_pool

    @property
    def sparse_capacity(self) -> int | None:
        return self._sparse_capacity

    @property
    def closed(self) -> bool:
        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("GrowingKVCache is closed")

    def __enter__(self) -> GrowingKVCache:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if getattr(self, "_sparse_pool", None) is not None and not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass

    def ensure_mapped(
        self,
        start_positions: int | Sequence[int],
        spans: int | Sequence[int],
        *,
        slot_ids: Sequence[int] | None = None,
        deferred_fence: bool = False,
    ) -> int:
        """Map sparse `_qcache` pages across all 3 planes in one fence with scalar-`int` O(1) fast path & atomic OOM rollback."""
        self._require_open()
        parsed_slots: list[int] | None
        if slot_ids is None:
            parsed_slots = None
        else:
            if (
                isinstance(slot_ids, (str, bytes, bool, np.bool_, int, float, np.number))
                or not hasattr(slot_ids, "__iter__")
                or (isinstance(slot_ids, np.ndarray) and slot_ids.ndim != 1)
            ):
                raise ValueError(f"slot_ids must be a sequence of integers, got {slot_ids!r}")
            parsed_slots = []
            for raw_s in slot_ids:
                if isinstance(raw_s, (bool, np.bool_)) or not isinstance(raw_s, (int, np.integer)):
                    raise ValueError(f"slot_ids must contain integers, got {raw_s!r}")
                sid = int(raw_s)
                if sid < 0:
                    raise ValueError(f"slot_id {sid} must be non-negative")
                parsed_slots.append(sid)

        if isinstance(start_positions, (bool, np.bool_)):
            raise ValueError(f"start_positions must be an int or sequence of ints, got {start_positions!r}")
        if isinstance(start_positions, (int, np.integer)):
            pos_scalar: int | None = int(start_positions)
            if pos_scalar < 0:
                raise ValueError(f"start_positions must be non-negative, got {pos_scalar}")
            pos_list: list[int] | None = None
        else:
            if (
                isinstance(start_positions, (str, bytes, float, np.floating, complex, np.complexfloating))
                or not hasattr(start_positions, "__iter__")
                or (isinstance(start_positions, np.ndarray) and start_positions.ndim != 1)
            ):
                raise ValueError(f"start_positions must be an int or sequence of ints, got {start_positions!r}")
            pos_scalar = None
            pos_list = []
            for raw_p in start_positions:
                if isinstance(raw_p, (bool, np.bool_)) or not isinstance(raw_p, (int, np.integer)):
                    raise ValueError(f"start_positions must contain integers, got {raw_p!r}")
                p_val = int(raw_p)
                if p_val < 0:
                    raise ValueError(f"start_positions must be non-negative, got {p_val}")
                pos_list.append(p_val)

        if isinstance(spans, (bool, np.bool_)):
            raise ValueError(f"spans must be an int or sequence of ints, got {spans!r}")
        if isinstance(spans, (int, np.integer)):
            span_scalar: int | None = int(spans)
            if span_scalar < 0:
                raise ValueError(f"Packed KV write span must be non-negative, got {span_scalar}")
            span_list: list[int] | None = None
        else:
            if (
                isinstance(spans, (str, bytes, float, np.floating, complex, np.complexfloating))
                or not hasattr(spans, "__iter__")
                or (isinstance(spans, np.ndarray) and spans.ndim != 1)
            ):
                raise ValueError(f"spans must be an int or sequence of ints, got {spans!r}")
            span_scalar = None
            span_list = []
            for raw_sp in spans:
                if isinstance(raw_sp, (bool, np.bool_)) or not isinstance(raw_sp, (int, np.integer)):
                    raise ValueError(f"spans must contain integers, got {raw_sp!r}")
                sp_val = int(raw_sp)
                if sp_val < 0:
                    raise ValueError(f"Packed KV write span must be non-negative, got {sp_val}")
                span_list.append(sp_val)

        if parsed_slots is not None:
            if pos_list is not None and len(pos_list) != len(parsed_slots):
                raise ValueError("slot_ids and start_positions length mismatch")
            if span_list is not None and len(span_list) != len(parsed_slots):
                raise ValueError("slot_ids and spans length mismatch")
        elif pos_list is not None and span_list is not None and len(pos_list) != len(span_list):
            raise ValueError("start_positions and spans length mismatch")

        qc = self._qcache
        if qc is None or qc._sparse is None:
            if self._sparse_capacity is not None:
                cap = int(self._sparse_capacity)
                if pos_scalar is not None:
                    if pos_scalar > cap or (span_scalar is not None and pos_scalar + span_scalar > cap):
                        raise ValueError("Packed KV write exceeds sparse capacity")
                    if span_list is not None:
                        for sp_val in span_list:
                            if pos_scalar + sp_val > cap:
                                raise ValueError("Packed KV write exceeds sparse capacity")
                elif pos_list is not None:
                    if span_scalar is not None:
                        for p_val in pos_list:
                            if p_val > cap or p_val + span_scalar > cap:
                                raise ValueError("Packed KV write exceeds sparse capacity")
                    elif span_list is not None:
                        for p_val, sp_val in zip(pos_list, span_list):
                            if p_val > cap or p_val + sp_val > cap:
                                raise ValueError("Packed KV write exceeds sparse capacity")
            if self._sparse_pool is not None and self._sparse_pool.closed:
                self._sparse_pool._require_open()
            return 0
        sparse = qc._sparse
        planes = sparse.planes
        pool = sparse.pool

        def _require_sparse_open() -> None:
            if not planes or any(plane._closed for plane in planes):
                raise RuntimeError("Sparse quantized KV storage is closed")
            if pool.closed:
                pool._require_open()

        if parsed_slots is None:
            norm_slots: list[int] = sparse.slots
        else:
            for sid in parsed_slots:
                if sid < 0 or sid >= sparse.batch:
                    raise ValueError(f"slot_id {sid} out of range for batch {sparse.batch}")
            norm_slots = parsed_slots
        if not norm_slots:
            if pos_scalar is not None and pos_scalar > sparse.capacity:
                raise ValueError("Packed KV write exceeds sparse capacity")
            if pos_scalar is not None and span_scalar is not None and pos_scalar + span_scalar > sparse.capacity:
                raise ValueError("Packed KV write exceeds sparse capacity")
            _require_sparse_open()
            return 0
        n_slots = len(norm_slots)
        if pos_scalar is not None:
            if pos_scalar > sparse.capacity:
                raise ValueError("Packed KV write exceeds sparse capacity")
            norm_pos: list[int] = [pos_scalar] * n_slots
        else:
            assert pos_list is not None
            if len(pos_list) != n_slots:
                raise ValueError("slot_ids and start_positions length mismatch")
            for pos in pos_list:
                if pos > sparse.capacity:
                    raise ValueError("Packed KV write exceeds sparse capacity")
            norm_pos = pos_list
        if span_scalar is not None:
            if pos_scalar is not None:
                if pos_scalar + span_scalar > sparse.capacity:
                    raise ValueError("Packed KV write exceeds sparse capacity")
            else:
                for pos in norm_pos:
                    if pos + span_scalar > sparse.capacity:
                        raise ValueError("Packed KV write exceeds sparse capacity")
            if span_scalar == 0:
                _require_sparse_open()
                return 0
            eff_spans: int | Sequence[int] = span_scalar
        else:
            assert span_list is not None
            if len(span_list) != n_slots:
                raise ValueError("slot_ids and spans length mismatch")
            for pos, sp in zip(norm_pos, span_list):
                if pos + sp > sparse.capacity:
                    raise ValueError("Packed KV write exceeds sparse capacity")
            if all(sp == 0 for sp in span_list):
                _require_sparse_open()
                return 0
            eff_spans = collapse_uniform_positive_span(span_list, n_slots)

        if planes_all_hit_writable_window(planes, norm_slots, norm_pos, eff_spans):
            return 0

        _require_sparse_open()
        pre_unmapped, pre_deferred, pre_shared = snapshot_sparse_targets(
            planes, norm_slots, norm_pos, eff_spans, pin_shared=True
        )
        total_new = 0
        failed = False
        try:
            with defer_pending_zero_flushes((pool,)):
                for plane in planes:
                    total_new += plane.ensure_mapped_batch_for_write(
                        norm_slots, norm_pos, eff_spans, deferred_fence=True
                    )
        except BaseException:
            failed = True
            raise
        finally:
            try:
                if failed:
                    prune_pending_zero_targets(pre_unmapped)
                if failed or not deferred_fence:
                    try:
                        with pool._lock:
                            if not pool.closed and (total_new > 0 or pool.has_uncommitted_fence):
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
                            rollback_sparse_targets(
                                pre_unmapped, pre_deferred, pre_shared=pre_shared
                            )
                        except Exception:
                            pass
                finally:
                    release_sparse_shared_pins(pre_shared)
        return total_new

    def _unmap_trailing_sparse_pages(self, *, deferred_fence: bool = False) -> int:
        qc = self._qcache
        if qc is None or qc._sparse is None or self._closed:
            return 0
        return _unmap_sparse_trailing_pages(
            qc._sparse.planes, qc.n_sealed, deferred_fence=deferred_fence
        )

    def _capture_qcache_rollback_state(
        self,
        *,
        snapshot_all_pages: bool = False,
    ) -> tuple[Any, ...]:
        qc = self._qcache
        assert qc is not None
        pre_u: list[tuple[SparseKvSlotBuffer, list[tuple[int, int]]]] = []
        pre_d: list[tuple[SparseKvSlotBuffer, list[tuple[int, int]]]] = []
        snapshotted_pages = bool(snapshot_all_pages and qc._sparse is not None)
        if snapshotted_pages:
            assert qc._sparse is not None
            pre_u, pre_d = _snapshot_all_sparse_unmapped(qc._sparse.planes)
        defer_active = bool(qc.defer_seal_active)
        return (
            int(qc.offset),
            int(qc._defer_base_offset) if defer_active else int(qc.offset),
            int(qc._defer_new_len) if defer_active else 0,
            int(qc.sink_len),
            int(qc.n_sealed),
            int(qc.hot_len),
            list(qc.row_ends) if qc.row_ends is not None else None,
            list(qc.row_hot_lens) if qc.row_hot_lens is not None else None,
            qc._last_seal_backup,
            qc._sparse is not None,
            int(self._sketch.offset) if self._sketch is not None else None,
            snapshotted_pages,
            pre_u,
            pre_d,
        )

    def _restore_qcache_on_error(self, state: tuple[Any, ...]) -> None:
        qc = self._qcache
        if qc is None:
            return
        (
            prev_offset,
            prev_base_offset,
            prev_defer_new_len,
            prev_sink,
            prev_sealed,
            prev_hot,
            prev_row_ends,
            prev_row_hot,
            prev_backup,
            had_sparse,
            prev_sketch_off,
            snapshotted_pages,
            pre_u,
            pre_d,
        ) = state
        if not had_sparse and qc._sparse is not None and prev_sealed == 0:
            try:
                qc._sparse.close()
            except Exception:
                pass
            qc._sparse = None
            qc._set_packed((None,) * 6)
        elif snapshotted_pages:
            if pre_u or pre_d:
                try:
                    rollback_sparse_targets(pre_u, pre_d)
                except Exception:
                    pass
        elif qc._sparse is not None:
            try:
                _unmap_sparse_trailing_pages(qc._sparse.planes, prev_sealed)
            except Exception:
                pass
        qc.sink_len = prev_sink
        qc.n_sealed = prev_sealed
        qc.hot_len = prev_hot
        if qc.defer_seal_active:
            qc._defer_new_len = prev_defer_new_len
            qc.offset = prev_offset
        else:
            qc.offset = prev_base_offset
        qc.row_ends = prev_row_ends
        qc.row_hot_lens = prev_row_hot
        qc._last_seal_backup = prev_backup
        if prev_sink == 0 and prev_sealed == 0 and prev_hot == 0:
            qc.k_sink = qc.v_sink = qc.k_hot = qc.v_hot = None
        if self._sketch is not None:
            if prev_sketch_off is None:
                self._sketch = None
            elif self._sketch.offset > prev_sketch_off:
                self._sketch.rewind_to(prev_sketch_off)

    def _pre_ensure_sparse_for_write(
        self,
        b: int,
        s: int,
        *,
        valid_lengths: Sequence[int] | None = None,
    ) -> None:
        """Pre-map sparse pages atomically with scalar-`int` spans when `_sparse` is already initialized."""
        qc = self._qcache
        if qc is None or qc._sparse is None or qc.defer_seal_active or s <= 0:
            return
        if valid_lengths is None and qc.row_ends is None:
            if not qc.has_bf16_window:
                self.ensure_mapped(int(qc.suffix_offset), int(s))
                return
            eff_sinks = qc._effective_local_n_sinks()
            take_sink = min(s, max(0, eff_sinks - qc.sink_len))
            rem_s = s - take_sink
            tot_u = qc.hot_len + rem_s
            avail = tot_u - qc.n_hot
            n_to_seal = (avail // qc.page_size) * qc.page_size if avail >= qc.page_size else 0
            if n_to_seal > 0:
                self.ensure_mapped(int(qc.n_sealed), int(n_to_seal))
            return
        v_lens = [int(x) for x in valid_lengths] if valid_lengths is not None else [int(s)] * int(b)
        if len(v_lens) != int(b):
            return
        row_ends = qc.row_ends if qc.row_ends is not None else [int(qc.suffix_offset)] * int(b)
        if not qc.has_bf16_window:
            active_rows = [(i, int(row_ends[i]), vi) for i, vi in enumerate(v_lens) if vi > 0]
            if active_rows:
                self.ensure_mapped(
                    [p0 for _, p0, _ in active_rows],
                    [vi for _, _, vi in active_rows],
                    slot_ids=[i for i, _, _ in active_rows],
                )
            return
        eff_sinks = qc._effective_local_n_sinks()
        row_hots = qc.row_hot_lens if qc.row_hot_lens is not None else [int(qc.hot_len)] * int(b)
        seal_rows: list[tuple[int, int, int]] = []
        for i, (ln_i, h_i, vi) in enumerate(zip(row_ends, row_hots, v_lens)):
            if vi <= 0:
                continue
            s_take = min(vi, max(0, eff_sinks - ln_i))
            rem_s = vi - s_take
            tot_u = h_i + rem_s
            avail = tot_u - qc.n_hot
            if avail >= qc.page_size:
                n_seal_i = (avail // qc.page_size) * qc.page_size
                ln_after_sink = ln_i + s_take
                q_i = ln_after_sink - min(eff_sinks, ln_after_sink) - h_i
                seal_rows.append((i, int(q_i), int(n_seal_i)))
        if seal_rows:
            self.ensure_mapped(
                [q_i for _, q_i, _ in seal_rows],
                [n_seal_i for _, _, n_seal_i in seal_rows],
                slot_ids=[i for i, _, _ in seal_rows],
            )

    def _prepare_sparse_ragged_meta_zeroing(
        self,
        k: mx.array,
        valid_lengths: Sequence[int] | None,
    ) -> None:
        """Zero unwritten mapped scale/bias pad tails on reused unzeroed `MTLHeap` sparse pages.

        On placement-sparse ragged batches, shorter rows leave `[q_i : min(max_q, mapped_end_i))`
        unwritten on the SAME mapped physical page of the `s`/`b` floating metadata planes.
        Reused `MTLHeap` pages are unzeroed and can decode as `bfloat16 NaN`, poisoning
        `fetch_dequantized()` and `quantized_matmul` (`0.0 * NaN == NaN`). Zeroing strictly
        within each row's already-needed mapped page range allocates 0 extra physical pages.
        """
        qc = self._qcache
        if qc is None or not qc.is_placement_sparse or qc.defer_seal_active:
            return
        b, h_kv, s_len, d = map(int, k.shape)
        if s_len <= 0 or (b <= 1 and qc.row_ends is None):
            return
        is_ragged_call = qc.row_ends is not None or (
            valid_lengths is not None and any(int(vi) != s_len for vi in valid_lengths)
        )
        if not is_ragged_call:
            return
        v_lens = [int(x) for x in valid_lengths] if valid_lengths is not None else [s_len] * b
        if len(v_lens) != b:
            return
        if not qc.has_bf16_window:
            if qc.row_ends is None and qc.suffix_offset == 0:
                prev_q_lens = [0] * b
                post_q_lens = list(v_lens)
            else:
                row_ends = qc.row_ends if qc.row_ends is not None else [int(qc.suffix_offset)] * b
                prev_q_lens = [int(r) for r in row_ends]
                post_q_lens = [int(r) + int(vi) for r, vi in zip(row_ends, v_lens)]
        else:
            eff_sinks = qc._effective_local_n_sinks()
            if qc.row_ends is None and qc.suffix_offset == 0:
                prev_q_lens = [0] * b
                post_q_lens = []
                for ln in v_lens:
                    s_i = min(eff_sinks, ln)
                    rem = max(0, ln - s_i)
                    avail = rem - qc.n_hot
                    q_i = (avail // qc.page_size) * qc.page_size if avail >= qc.page_size else 0
                    post_q_lens.append(q_i)
            else:
                row_ends = qc.row_ends if qc.row_ends is not None else [int(qc.suffix_offset)] * b
                row_hots = qc.row_hot_lens if qc.row_hot_lens is not None else [int(qc.hot_len)] * b
                prev_q_lens = []
                post_q_lens = []
                for ln_i, h_i, vi in zip(row_ends, row_hots, v_lens):
                    pq_i = max(0, int(ln_i) - min(eff_sinks, int(ln_i)) - int(h_i))
                    prev_q_lens.append(pq_i)
                    if vi <= 0:
                        post_q_lens.append(pq_i)
                    else:
                        s_take = min(vi, max(0, eff_sinks - int(ln_i)))
                        tot_u = int(h_i) + (vi - s_take)
                        avail = tot_u - qc.n_hot
                        n_seal_i = (avail // qc.page_size) * qc.page_size if avail >= qc.page_size else 0
                        post_q_lens.append(pq_i + n_seal_i)
        eff_max_q = max(max(post_q_lens, default=0), int(qc.n_sealed))
        if eff_max_q <= 0 or not any(0 < q_i < eff_max_q for q_i in post_q_lens):
            return
        if qc._sparse is None:
            qc._ensure_capacity(b, h_kv, eff_max_q, d, k.dtype)
        assert qc._sparse is not None
        # Atomically map all 3 planes for active rows first so no partial pages leak on OOM.
        delta_rows = [
            (i, prev_q_lens[i], post_q_lens[i] - prev_q_lens[i])
            for i in range(b)
            if post_q_lens[i] > prev_q_lens[i]
        ]
        if delta_rows:
            self.ensure_mapped(
                [p0 for _, p0, _ in delta_rows],
                [sp for _, _, sp in delta_rows],
                slot_ids=[i for i, _, _ in delta_rows],
            )
        prev_eff_max_q = max(max(prev_q_lens, default=0), int(qc.n_sealed))
        meta_tpp = qc._sparse.planes[1].toks_per_page
        touched_meta = False
        for i, (prev_q_i, post_q_i) in enumerate(zip(prev_q_lens, post_q_lens)):
            if not (0 < post_q_i < eff_max_q):
                continue
            mapped_end_i = ((post_q_i - 1) // meta_tpp + 1) * meta_tpp
            prev_mapped_end_i = 0 if prev_q_i <= 0 else (((prev_q_i - 1) // meta_tpp + 1) * meta_tpp)
            already_zeroed_end_i = min(prev_eff_max_q, prev_mapped_end_i) if prev_q_i > 0 else 0
            zero_start = max(post_q_i, already_zeroed_end_i)
            zero_end = min(eff_max_q, mapped_end_i)
            if zero_end > zero_start:
                z_meta = mx.zeros((1, h_kv, zero_end - zero_start, qc._sparse.groups), dtype=qc._sparse.dtype)
                sid_arr = qc._sparse.ids[i : i + 1]
                for plane in (qc._sparse.planes[1], qc._sparse.planes[2]):
                    plane.scatter_prefill(
                        [i],
                        z_meta,
                        z_meta,
                        start_pos=zero_start,
                        slot_ids_arr=sid_arr,
                        already_mapped=True,
                    )
                touched_meta = True
        if touched_meta:
            qc._set_packed(qc._sparse.arrays())

    @property
    def shared_prefix_len(self) -> int:
        if self._qcache is not None:
            return self._qcache.shared_prefix_len
        if self._shared_prefix_bf16 is not None:
            return int(self._shared_prefix_bf16[0].shape[2])
        return 0

    @property
    def offset(self) -> int:
        if self._qcache is not None:
            return self._qcache.offset
        return self.shared_prefix_len + self._offset

    @offset.setter
    def offset(self, value: int) -> None:
        self._require_open()
        val = int(value)
        if self._qcache is not None:
            if val <= self._qcache.offset:
                self.rewind_to(val)
                return
            self._qcache.offset = val
        else:
            pre = self.shared_prefix_len
            self._offset = max(0, val - pre)
        if self._sketch is not None and val < self._sketch.offset:
            self._sketch.rewind_to(val)

    def attach_shared_prefix(self, prefix_cache: GrowingKVCache) -> None:
        """Attach a `B=1` shared-prefix `GrowingKVCache` zero-copy (`1x` KV RAM across all `B` batch slots)."""
        self._require_open()
        prefix_cache._require_open()
        if self._qcache is not None:
            if prefix_cache._qcache is None:
                raise TypeError("Quantized GrowingKVCache requires a quantized prefix_cache")
            self._qcache.attach_shared_prefix(prefix_cache._qcache)
            return
        if prefix_cache._qcache is not None:
            raise TypeError("BF16 GrowingKVCache requires a BF16 prefix_cache")
        if self._offset != 0:
            raise ValueError(f"attach_shared_prefix requires an empty local cache (local offset={self._offset})")
        pre_off = prefix_cache.offset
        if pre_off <= 0:
            self._shared_prefix_bf16 = None
            return
        if prefix_cache._shared_prefix_bf16 is not None:
            kp, vp = prefix_cache._shared_prefix_bf16
            if prefix_cache._offset > 0:
                assert prefix_cache.keys is not None and prefix_cache.values is not None
                kp = mx.concatenate([kp, prefix_cache.keys[:, :, : prefix_cache._offset, :]], axis=2)
                vp = mx.concatenate([vp, prefix_cache.values[:, :, : prefix_cache._offset, :]], axis=2)
        else:
            assert prefix_cache.keys is not None and prefix_cache.values is not None
            kp = prefix_cache.keys[:, :, :pre_off, :]
            vp = prefix_cache.values[:, :, :pre_off, :]
        if int(kp.shape[0]) != 1:
            raise ValueError(f"Shared prefix must have batch size 1, got {kp.shape[0]}")
        self._shared_prefix_bf16 = (kp, vp)

    def detach_shared_prefix(self) -> None:
        """Detach any attached zero-copy shared prefix."""
        if self._qcache is not None:
            self._qcache.detach_shared_prefix()
        else:
            self._shared_prefix_bf16 = None

    def shared_prefix_nbytes(self) -> int:
        if self._qcache is not None:
            return (
                self._qcache._shared_prefix.active_nbytes()
                if self._qcache._shared_prefix is not None
                else 0
            )
        if self._shared_prefix_bf16 is not None:
            return int(self._shared_prefix_bf16[0].nbytes + self._shared_prefix_bf16[1].nbytes)
        return 0

    def _ensure_capacity(self, b: int, h_kv: int, needed: int, d: int, dtype: mx.Dtype) -> int:
        prev = self._offset
        if self.keys is None or needed > int(self.keys.shape[2]) or int(self.keys.shape[0]) != b:
            alloc = ((needed + self.step - 1) // self.step) * self.step
            new_k = mx.zeros((b, h_kv, alloc, d), dtype=dtype)
            new_v = mx.zeros((b, h_kv, alloc, d), dtype=dtype)
            if self.keys is not None and prev > 0 and int(self.keys.shape[0]) == b:
                new_k[:, :, :prev, :] = self.keys[:, :, :prev, :]
                new_v[:, :, :prev, :] = self.values[:, :, :prev, :]  # type: ignore[index]
            self.keys = new_k
            self.values = new_v
        return prev

    def _append_sketch_post_rope(
        self,
        k_post_rope: mx.array,
        *,
        q_prefill: mx.array | None = None,
    ) -> None:
        if self.kv_sketch_k is None:
            return
        b, h_kv, _s, d = k_post_rope.shape
        if b == 1 and d == 256:
            if self._sketch is None:
                self._sketch = SketchKVCache(
                    n_kv_heads=h_kv,
                    head_dim=d,
                    profile=self.kv_sketch_profile,
                    n_sinks=self.kv_sketch_n_sinks,
                    n_local=self.kv_sketch_n_local,
                    k_total=self.kv_sketch_k,
                    cal_tokens=2048,
                )
            self._sketch.append_mx(
                k_post_rope[0],
                q_prefill_mx=q_prefill[0] if q_prefill is not None else None,
            )
        else:
            self._sketch = None

    def _write_bf16(
        self,
        k: mx.array,
        v: mx.array,
        *,
        q_prefill: mx.array | None = None,
        k_sketch: mx.array | None = None,
    ) -> int:
        self._require_open()
        if self._qcache is not None:
            if self._qcache.is_placement_sparse:
                b_in, _, s_in, _ = map(int, k.shape)
                self._pre_ensure_sparse_for_write(b_in, s_in)
                state = self._capture_qcache_rollback_state(snapshot_all_pages=False)
                try:
                    needed = self._qcache.write(k, v)
                    self._append_sketch_post_rope(k if k_sketch is None else k_sketch, q_prefill=q_prefill)
                    return needed
                except BaseException:
                    self._restore_qcache_on_error(state)
                    raise
            needed = self._qcache.write(k, v)
            self._append_sketch_post_rope(k if k_sketch is None else k_sketch, q_prefill=q_prefill)
            return needed
        b, h_kv, s, d = k.shape
        needed = self._offset + s
        prev = self._ensure_capacity(b, h_kv, needed, d, k.dtype)
        assert self.keys is not None and self.values is not None
        self.keys[:, :, prev:needed, :] = k
        self.values[:, :, prev:needed, :] = v
        self._offset = needed
        self._append_sketch_post_rope(k if k_sketch is None else k_sketch, q_prefill=q_prefill)
        return needed

    def append_cached_bf16(self, k: mx.array, v: mx.array, *, src_quarot: bool = False) -> None:
        """Append prefilled `BF16` KV slices during prefix restore, adjusting `QuaRot` basis if needed."""
        self._require_open()
        if int(k.shape[2]) == 0:
            return
        k_post_rope = (
            get_hadamard_bank(int(k.shape[-1])).transform(k, inverse=True)
            if (src_quarot and self.kv_sketch_k is not None)
            else k
        )
        if src_quarot != self.use_quarot:
            bank = get_hadamard_bank(int(k.shape[-1]))
            k = bank.transform(k, inverse=src_quarot)
            v = bank.transform(v, inverse=src_quarot)
        self._write_bf16(k, v, k_sketch=k_post_rope)

    def append_cached_i8(self, kq: mx.array, ks: mx.array, vq: mx.array, vs: mx.array) -> None:
        """Legacy helper converting symmetric `INT8` + `BF16` scale slices into the active cache."""
        k_bf = kq.astype(mx.bfloat16) * ks.astype(mx.bfloat16)
        v_bf = vq.astype(mx.bfloat16) * vs.astype(mx.bfloat16)
        active_dt = self._active_float_dtype()
        if active_dt is not None and active_dt != k_bf.dtype:
            k_bf = k_bf.astype(active_dt)
            v_bf = v_bf.astype(active_dt)
        self.append_cached_bf16(k_bf, v_bf, src_quarot=False)

    def extract_chunk_payload(
        self,
        start: int,
        end: int,
        *,
        borrow_for_disk: bool = False,
    ) -> tuple[Any, ...]:
        """Extract detached `[start:end]` KV chunk payload for `PrefixTree` / `PrefixDiskStore` (`0` dequantization).

        Always detach-copies tensors (ignoring `borrow_for_disk=True`) so `MTLResourceStorageModePrivate`
        placement-sparse views and live cache banks can never leak into `PrefixTree` or `PrefixDiskStore`.
        """
        self._require_open()
        del borrow_for_disk
        if self._qcache is not None:
            if self._qcache.has_bf16_window or self._qcache.defer_seal_active:
                return _detach_window_payload(self._qcache.extract_window_payload(start, end))
            kw, ks, kb, vw, vs, vb = _detach_quant_tuple(self._qcache.slice_quantized(start, end))
            return (self.kv_mode.encode("ascii"), kw, ks, kb, vw, vs, vb)
        assert self.keys is not None and self.values is not None
        kc = _detach_copy(self.keys[:, :, start:end, :])
        vc = _detach_copy(self.values[:, :, start:end, :])
        mx.eval(kc, vc)  # guard: allow-eval
        return (kc, vc)

    def _active_float_dtype(self) -> mx.Dtype | None:
        """Return the active floating storage dtype of this cache (`bfloat16`/`float16`), or `None` if empty."""
        qc = self._qcache
        if qc is not None:
            if qc._sparse is not None:
                return qc._sparse.dtype
            if qc.suffix_offset > 0:
                for arr in (qc.k_sink, qc.k_hot, qc.k_s, qc._defer_k):
                    if arr is not None:
                        return arr.dtype
            sp = qc._shared_prefix
            if sp is not None and sp.offset > 0:
                for arr in (sp.k_sink, sp.k_hot, sp.k_s, sp._defer_k):
                    if arr is not None:
                        return arr.dtype
            return None
        if self._offset > 0 and self.keys is not None:
            return self.keys.dtype
        if self._shared_prefix_bf16 is not None:
            return self._shared_prefix_bf16[0].dtype
        return None

    def _active_chunk_dims(self) -> tuple[int | None, int, int] | None:
        """Return `(expected_b_or_None, h_kv, head_dim)` for an already-populated cache, or `None` if empty."""
        qc = self._qcache
        if qc is not None:
            if qc.suffix_offset > 0:
                if qc._sparse is not None:
                    return (qc._sparse.batch, qc._sparse.heads, int(qc.head_dim))
                for arr in (qc.k_sink, qc.k_hot, qc._defer_k):
                    if arr is not None:
                        return (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[3]))
                if qc.k_w is not None:
                    d_q = (int(qc.k_w.shape[3]) * 32) // qc.bits
                    return (int(qc.k_w.shape[0]), int(qc.k_w.shape[1]), d_q)
            sp = qc._shared_prefix
            if sp is not None and sp.offset > 0:
                for arr in (sp.k_sink, sp.k_hot, sp._defer_k):
                    if arr is not None:
                        return (None, int(arr.shape[1]), int(arr.shape[3]))
                if sp.k_w is not None:
                    d_sp = (int(sp.k_w.shape[3]) * 32) // sp.bits
                    return (None, int(sp.k_w.shape[1]), d_sp)
            return None
        if self._offset > 0 and self.keys is not None:
            return (int(self.keys.shape[0]), int(self.keys.shape[1]), int(self.keys.shape[3]))
        if self._shared_prefix_bf16 is not None:
            kp = self._shared_prefix_bf16[0]
            return (None, int(kp.shape[1]), int(kp.shape[3]))
        return None

    def _group_chunk_payload_runs(
        self, chunks: Sequence[tuple[Any, ...]]
    ) -> list[tuple[tuple[str, ...], Sequence[tuple[Any, ...]]]]:
        """Validate all chunks upfront and group consecutive same-format/mode chunks into contiguous runs."""
        active = self._active_chunk_dims()
        exp_b: int | None = None if active is None else active[0]
        exp_hd: tuple[int, int] | None = None if active is None else (active[1], active[2])
        runs: list[tuple[tuple[str, ...], list[tuple[Any, ...]]]] = []
        for ch in chunks:
            run_key, ch_dims = _classify_kv_chunk_payload(ch)
            if ch_dims is not None:
                ch_b, ch_h, ch_d = ch_dims
                if exp_b is None:
                    exp_b = ch_b
                elif ch_b != exp_b:
                    raise ValueError(f"KV chunk batch size {ch_b} does not match expected {exp_b}")
                if exp_hd is None:
                    exp_hd = (ch_h, ch_d)
                elif (ch_h, ch_d) != exp_hd:
                    raise ValueError(
                        f"KV chunk (heads, head_dim)={(ch_h, ch_d)} does not match expected {exp_hd}"
                    )
            if runs and runs[-1][0] == run_key:
                runs[-1][1].append(ch)
            else:
                runs.append((run_key, [ch]))
        if exp_hd is not None:
            if self._qcache is not None and (exp_hd[1] % self._qcache.group_size != 0):
                raise ValueError(
                    f"KV chunk head_dim={exp_hd[1]} is not divisible by group_size={self._qcache.group_size}"
                )
            if self.use_quarot and (exp_hd[1] % 64 != 0):
                raise ValueError(f"QuaRot KV cache requires head_dim divisible by 64, got {exp_hd[1]}")
        if len(runs) == 1 and isinstance(chunks, (list, tuple)):
            return [(runs[0][0], chunks)]
        return runs

    def append_chunk_payloads(self, chunks: Sequence[tuple[Any, ...]]) -> None:
        """Restore concatenated `PrefixTree` KV chunks (`0` double-quantization when modes match).

        Supports homogeneous and mixed-precision chains across `bf16` 2-tuples, `kv_win_v1`
        3-tuples, legacy `i8` 4-tuples, and `q8`/`q4_quarot` 7-tuples by grouping contiguous
        same-format/mode runs (keeping the zero-extra-copy fast path on uniform chains).
        """
        self._require_open()
        if isinstance(chunks, (str, bytes, bytearray)) or not hasattr(chunks, "__iter__"):
            raise ValueError(f"chunks must be a sequence of chunk tuples, got {type(chunks).__name__}")
        if isinstance(chunks, (list, tuple)) and not chunks:
            return
        runs = self._group_chunk_payload_runs(chunks)
        if not runs:
            return
        if self._qcache is not None and self._qcache.defer_seal_active:
            seal_state = (
                self._capture_qcache_rollback_state(snapshot_all_pages=True)
                if self._qcache.is_placement_sparse
                else None
            )
            try:
                self._qcache.seal_deferred_prefill()
            except BaseException:
                if seal_state is not None:
                    self._restore_qcache_on_error(seal_state)
                raise
        sparse_state: tuple[Any, ...] | None = None
        hot_backup: tuple[mx.array, mx.array] | None = None
        sink_backup: tuple[mx.array, mx.array] | None = None
        if self._qcache is not None and self._qcache.is_placement_sparse:
            sparse_state = self._capture_qcache_rollback_state(snapshot_all_pages=True)
            qc = self._qcache
            if qc.hot_len > 0 and qc.k_hot is not None and qc.v_hot is not None:
                hot_backup = (
                    mx.contiguous(qc.k_hot[:, :, : qc.hot_len, :]),
                    mx.contiguous(qc.v_hot[:, :, : qc.hot_len, :]),
                )
            if (
                0 < qc.sink_len < qc._effective_local_n_sinks()
                and qc.k_sink is not None
                and qc.v_sink is not None
            ):
                sink_backup = (
                    mx.contiguous(qc.k_sink[:, :, : qc.sink_len, :]),
                    mx.contiguous(qc.v_sink[:, :, : qc.sink_len, :]),
                )
        try:
            self._append_chunk_payload_runs(runs)
        except BaseException:
            if sparse_state is not None:
                self._restore_qcache_on_error(sparse_state)
                qc = self._qcache
                if qc is not None:
                    if hot_backup is not None and qc.hot_len > 0:
                        if qc.k_hot is not None and qc.v_hot is not None and int(qc.k_hot.shape[2]) >= qc.hot_len:
                            qc.k_hot[:, :, : qc.hot_len, :] = hot_backup[0]
                            qc.v_hot[:, :, : qc.hot_len, :] = hot_backup[1]
                        else:
                            qc.k_hot, qc.v_hot = hot_backup
                    if sink_backup is not None and qc.sink_len > 0:
                        if qc.k_sink is not None and qc.v_sink is not None and int(qc.k_sink.shape[2]) >= qc.sink_len:
                            qc.k_sink[:, :, : qc.sink_len, :] = sink_backup[0]
                            qc.v_sink[:, :, : qc.sink_len, :] = sink_backup[1]
                        else:
                            qc.k_sink, qc.v_sink = sink_backup
            raise

    def _append_chunk_payload_runs(
        self, runs: Sequence[tuple[tuple[str, ...], Sequence[tuple[Any, ...]]]]
    ) -> None:
        for run_key, run in runs:
            kind = run_key[0]
            if kind == "kv_win_v1":
                if self._qcache is not None:
                    active_dt = self._active_float_dtype()
                    if active_dt is None:
                        for ch in run:
                            for seg in ch[2]:
                                if int(seg[1].shape[2]) > 0:
                                    active_dt = seg[1].dtype if bytes(seg[0]) == b"bf16" else seg[2].dtype
                                    break
                            if active_dt is not None:
                                break
                    needs_norm = any(
                        any(
                            int(seg[1].shape[2]) == 0
                            or (
                                active_dt is not None
                                and (
                                    (bytes(seg[0]) == b"bf16" and seg[1].dtype != active_dt)
                                    or (bytes(seg[0]) == b"quant" and seg[2].dtype != active_dt)
                                )
                            )
                            for seg in ch[2]
                        )
                        for ch in run
                    )
                    eff_run: Sequence[tuple[Any, ...]] = run
                    if needs_norm:
                        norm_run: list[tuple[Any, ...]] = []
                        for ch in run:
                            norm_segs: list[tuple[Any, ...]] = []
                            for seg in ch[2]:
                                if int(seg[1].shape[2]) == 0:
                                    continue
                                if active_dt is not None:
                                    seg_kind = bytes(seg[0])
                                    if seg_kind == b"bf16" and seg[1].dtype != active_dt:
                                        norm_segs.append(
                                            (seg[0], seg[1].astype(active_dt), seg[2].astype(active_dt))
                                        )
                                        continue
                                    if seg_kind == b"quant" and seg[2].dtype != active_dt:
                                        norm_segs.append(
                                            (
                                                seg[0],
                                                seg[1],
                                                seg[2].astype(active_dt),
                                                seg[3].astype(active_dt),
                                                seg[4],
                                                seg[5].astype(active_dt),
                                                seg[6].astype(active_dt),
                                            )
                                        )
                                        continue
                                norm_segs.append(seg)
                            norm_run.append((ch[0], ch[1], tuple(norm_segs)))
                        eff_run = norm_run
                    prev_off = int(self._qcache.offset)
                    self._qcache.append_window_payloads(eff_run)
                    new_off = int(self._qcache.offset)
                    if self.kv_sketch_k is not None and new_off > prev_off:
                        active_dims = self._active_chunk_dims()
                        can_sketch = (
                            active_dims is not None
                            and active_dims[0] == 1
                            and int(self._qcache.head_dim) == 256
                        )
                        if can_sketch:
                            k_dq, _ = self._qcache.fetch_dequantized(out_dtype=mx.bfloat16)
                            k_new = k_dq[:, :, prev_off:new_off, :]
                            k_sk = (
                                get_hadamard_bank(int(k_new.shape[-1])).transform(k_new, inverse=True)
                                if self.use_quarot
                                else k_new
                            )
                            self._append_sketch_post_rope(k_sk)
                        else:
                            self._sketch = None
                else:
                    for ch in run:
                        _, src_bits, src_gs, _, _, _, src_quarot = _parse_and_validate_window_sig(ch[1])
                        for seg in ch[2]:
                            seg_kind = bytes(seg[0])
                            if seg_kind == b"bf16":
                                if int(seg[1].shape[2]) == 0:
                                    continue
                                ks_seg, vs_seg = seg[1], seg[2]
                                active_dt = self._active_float_dtype()
                                if active_dt is not None and ks_seg.dtype != active_dt:
                                    ks_seg = ks_seg.astype(active_dt)
                                    vs_seg = vs_seg.astype(active_dt)
                                self.append_cached_bf16(ks_seg, vs_seg, src_quarot=src_quarot)
                            elif seg_kind == b"quant":
                                _, kw, ks, kb, vw, vs, vb = seg
                                if int(kw.shape[2]) == 0:
                                    continue
                                active_dt = self._active_float_dtype()
                                out_dt = (
                                    active_dt
                                    if active_dt is not None
                                    else (ks.dtype if ks.dtype in (mx.bfloat16, mx.float16) else mx.bfloat16)
                                )
                                k_dq = mx.dequantize(kw, ks, kb, group_size=src_gs, bits=src_bits, dtype=out_dt)
                                v_dq = mx.dequantize(vw, vs, vb, group_size=src_gs, bits=src_bits, dtype=out_dt)
                                self.append_cached_bf16(k_dq, v_dq, src_quarot=src_quarot)
                            else:
                                raise ValueError(f"Unknown windowed KV segment kind {seg[0]!r}")
            elif kind == "quant7":
                src_mode = run_key[1]
                if len(run) == 1:
                    _, kw_cat, ks_cat, kb_cat, vw_cat, vs_cat, vb_cat = run[0]
                else:
                    kw_cat = mx.concatenate([ch[1] for ch in run], axis=2)
                    ks_cat = mx.concatenate([ch[2] for ch in run], axis=2)
                    kb_cat = mx.concatenate([ch[3] for ch in run], axis=2)
                    vw_cat = mx.concatenate([ch[4] for ch in run], axis=2)
                    vs_cat = mx.concatenate([ch[5] for ch in run], axis=2)
                    vb_cat = mx.concatenate([ch[6] for ch in run], axis=2)
                if int(kw_cat.shape[2]) == 0:
                    continue
                src_bits = 4 if src_mode == "q4_quarot" else 8
                if self._qcache is not None and src_mode == self.kv_mode:
                    active_dt = self._active_float_dtype()
                    if active_dt is not None and ks_cat.dtype != active_dt:
                        ks_cat = ks_cat.astype(active_dt)
                        kb_cat = kb_cat.astype(active_dt)
                        vs_cat = vs_cat.astype(active_dt)
                        vb_cat = vb_cat.astype(active_dt)
                    self._qcache.append_cached_quantized(kw_cat, ks_cat, kb_cat, vw_cat, vs_cat, vb_cat)
                    if self.kv_sketch_k is not None:
                        if int(kw_cat.shape[0]) == 1 and int(self._qcache.head_dim) == 256:
                            k_sk = mx.dequantize(
                                kw_cat, ks_cat, kb_cat, group_size=64, bits=src_bits, dtype=mx.bfloat16
                            )
                            if src_mode == "q4_quarot":
                                k_sk = get_hadamard_bank(int(k_sk.shape[-1])).transform(k_sk, inverse=True)
                            self._append_sketch_post_rope(k_sk)
                        else:
                            self._sketch = None
                else:
                    active_dt = self._active_float_dtype()
                    out_dt = (
                        active_dt
                        if active_dt is not None
                        else (ks_cat.dtype if ks_cat.dtype in (mx.bfloat16, mx.float16) else mx.bfloat16)
                    )
                    k_dq = mx.dequantize(kw_cat, ks_cat, kb_cat, group_size=64, bits=src_bits, dtype=out_dt)
                    v_dq = mx.dequantize(vw_cat, vs_cat, vb_cat, group_size=64, bits=src_bits, dtype=out_dt)
                    self.append_cached_bf16(k_dq, v_dq, src_quarot=(src_mode == "q4_quarot"))
            elif kind == "i8":
                if len(run) == 1:
                    kq_cat, ks_cat, vq_cat, vs_cat = run[0]
                else:
                    kq_cat = mx.concatenate([ch[0] for ch in run], axis=2)
                    ks_cat = mx.concatenate([ch[1] for ch in run], axis=2)
                    vq_cat = mx.concatenate([ch[2] for ch in run], axis=2)
                    vs_cat = mx.concatenate([ch[3] for ch in run], axis=2)
                if int(kq_cat.shape[2]) == 0:
                    continue
                self.append_cached_i8(kq_cat, ks_cat, vq_cat, vs_cat)
            else:
                if len(run) == 1:
                    k_cat, v_cat = run[0]
                else:
                    k_cat = mx.concatenate([ch[0] for ch in run], axis=2)
                    v_cat = mx.concatenate([ch[1] for ch in run], axis=2)
                if int(k_cat.shape[2]) == 0:
                    continue
                active_dt = self._active_float_dtype()
                if active_dt is not None and k_cat.dtype != active_dt:
                    k_cat = k_cat.astype(active_dt)
                    v_cat = v_cat.astype(active_dt)
                self.append_cached_bf16(k_cat, v_cat, src_quarot=False)

    def update_and_fetch(
        self,
        k: mx.array,
        v: mx.array,
        *,
        q_prefill: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        needed = self._write_bf16(k, v, q_prefill=q_prefill)
        if self._qcache is not None:
            return self._qcache.fetch_dequantized(out_dtype=k.dtype)
        assert self.keys is not None and self.values is not None
        k_loc = self.keys[:, :, :needed, :]
        v_loc = self.values[:, :, :needed, :]
        if self._shared_prefix_bf16 is not None:
            kp, vp = self._shared_prefix_bf16
            b = int(k_loc.shape[0])
            if b > 1:
                kp = mx.broadcast_to(kp, (b, int(kp.shape[1]), int(kp.shape[2]), int(kp.shape[3])))
                vp = mx.broadcast_to(vp, (b, int(vp.shape[1]), int(vp.shape[2]), int(vp.shape[3])))
            return mx.concatenate([kp, k_loc], axis=2), mx.concatenate([vp, v_loc], axis=2)
        return k_loc, v_loc

    def attend(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        *,
        scale: float,
        mask: str | mx.array | None = "causal",
        use_apple10_force_fused: bool = False,
        allow_kv_sketch: bool = True,
        q_sketch: mx.array | None = None,
        k_sketch: mx.array | None = None,
        valid_lengths: mx.array | Sequence[int] | None = None,
    ) -> mx.array:
        """Write `(k, v)` and execute `fused_quantized_sdpa` (`q8`/`q4_quarot`), quantized 4D gather, or `BF16` Flash SDPA."""
        self._require_open()
        s_len = int(q.shape[2])
        exact_singleton = bool(
            _EXACT_VERIFY_MODE.get()
            and s_len > 1
            and int(q.shape[0]) == 1
            and mask in (None, "causal")
            and valid_lengths is None
        )
        if self._qcache is not None:
            if exact_singleton:
                q_outs: list[mx.array] = []
                for j in range(s_len):
                    q_outs.append(
                        self.attend(
                            q[:, :, j : j + 1, :],
                            k[:, :, j : j + 1, :],
                            v[:, :, j : j + 1, :],
                            scale=scale,
                            mask="causal",
                            use_apple10_force_fused=use_apple10_force_fused,
                            allow_kv_sketch=allow_kv_sketch,
                            q_sketch=(q_sketch[:, :, j : j + 1, :] if q_sketch is not None else None),
                            k_sketch=(k_sketch[:, :, j : j + 1, :] if k_sketch is not None else None),
                        )
                    )
                return mx.concatenate(q_outs, axis=2)
            sparse_state: tuple[Any, ...] | None = None
            eff_valid_lengths: mx.array | Sequence[int] | None = valid_lengths
            if self._qcache.is_placement_sparse:
                b_in = int(k.shape[0])
                parsed_vl: list[int] | None = None
                if valid_lengths is not None:
                    raw_vl = (
                        np.array(valid_lengths).tolist()  # guard: allow-sync
                        if isinstance(valid_lengths, mx.array)
                        else valid_lengths
                    )
                    if (
                        isinstance(raw_vl, (str, bytes, bool, np.bool_, int, float, np.number))
                        or not hasattr(raw_vl, "__iter__")
                        or (isinstance(raw_vl, np.ndarray) and raw_vl.ndim != 1)
                    ):
                        raise ValueError(
                            f"valid_lengths must be a sequence of length {b_in}, got {valid_lengths!r}"
                        )
                    parsed_vl = []
                    for idx_i, raw_vi in enumerate(raw_vl):
                        if isinstance(raw_vi, (bool, np.bool_)) or not isinstance(raw_vi, (int, np.integer)):
                            raise ValueError(f"valid_lengths[{idx_i}] must be an integer, got {raw_vi!r}")
                        vi = int(raw_vi)
                        if vi < 0 or vi > s_len:
                            raise ValueError(
                                f"valid_lengths[{idx_i}]={vi} out of bounds for step width {s_len}"
                            )
                        parsed_vl.append(vi)
                    if len(parsed_vl) != b_in:
                        raise ValueError(
                            f"valid_lengths length {len(parsed_vl)} does not match batch size {b_in}"
                        )
                    eff_valid_lengths = parsed_vl
                is_ragged_ctx = self._qcache.row_ends is not None or parsed_vl is not None
                if self._qcache.defer_seal_active and is_ragged_ctx:
                    seal_state = self._capture_qcache_rollback_state(snapshot_all_pages=True)
                    try:
                        self._qcache.seal_deferred_prefill()
                    except BaseException:
                        self._restore_qcache_on_error(seal_state)
                        raise
                pre_vl = (
                    parsed_vl
                    if (
                        parsed_vl is not None
                        and (self._qcache.row_ends is not None or not isinstance(mask, mx.array))
                    )
                    else None
                )
                sparse_state = self._capture_qcache_rollback_state(snapshot_all_pages=is_ragged_ctx)
                try:
                    self._pre_ensure_sparse_for_write(
                        b_in,
                        s_len,
                        valid_lengths=pre_vl,
                    )
                    self._prepare_sparse_ragged_meta_zeroing(
                        k,
                        pre_vl,
                    )
                except BaseException:
                    self._restore_qcache_on_error(sparse_state)
                    raise
            try:
                q_sk = q if q_sketch is None else q_sketch
                k_sk = k if k_sketch is None else k_sketch
                q_cal = (
                    q_sk
                    if (
                        allow_kv_sketch
                        and self.kv_sketch_k is not None
                        and (self._sketch is None or not self._sketch.calibrated)
                        and s_len > 1
                    )
                    else None
                )
                self._append_sketch_post_rope(k_sk, q_prefill=q_cal)
                if (
                    allow_kv_sketch
                    and self._sketch is not None
                    and (self._sketch.calibrated or self._sketch.offset > 0)
                    and self.kv_sketch_k is not None
                    and s_len == 1
                    and int(q.shape[0]) == 1
                    and (self._qcache.offset + 1) >= max(self.kv_sketch_min_len, self.kv_sketch_k)
                    and not self._qcache.defer_seal_active
                    and mask in (None, "causal")
                    and abs(float(scale) - (1.0 / math.sqrt(int(q.shape[-1])))) < 1e-6
                    and self._qcache.group_size == 64
                    and self._qcache.bits in (4, 8)
                    and not zero_copy_gather_disabled()
                    and mx.metal.is_available()
                    and mx.default_device().type == mx.DeviceType.gpu
                    and q.dtype == mx.bfloat16
                ):
                    self._qcache.write(k, v)
                    assert self._qcache.k_w is not None and self._qcache.k_s is not None and self._qcache.k_b is not None
                    assert self._qcache.v_w is not None and self._qcache.v_s is not None and self._qcache.v_b is not None
                    q_sk_2d = mx.contiguous(q_sk[0, :, 0, :])
                    surv = self._sketch.shortlist(q_sk_2d, k_total=self.kv_sketch_k)
                    q_2d = mx.contiguous(q[0, :, 0, :])
                    k_bank = (self._qcache.k_w, self._qcache.k_s, self._qcache.k_b)
                    v_bank = (self._qcache.v_w, self._qcache.v_s, self._qcache.v_b)
                    if can_use_sparse_gather_4d_quant_ht(
                        q_2d, k_bank, v_bank, surv, bits=self._qcache.bits, group_size=self._qcache.group_size
                    ):
                        out_2d = sparse_gather_sdpa_4d_quant_ht_metal(
                            q_2d,
                            k_bank,
                            v_bank,
                            surv,
                            bits=self._qcache.bits,  # type: ignore[arg-type]
                            slot_id=0,
                            num_splits=4,
                        )
                        return out_2d[None, :, None, :]
                    needed = self._qcache.offset
                    eff_mask_q: str | mx.array | None = None if mask == "causal" else mask
                    from fast_shared.kv_quant import fused_quantized_sdpa  # noqa: PLC0415

                    return fused_quantized_sdpa(
                        q,
                        (k_bank[0][:, :, :needed, :], k_bank[1][:, :, :needed, :], k_bank[2][:, :, :needed, :]),
                        (v_bank[0][:, :, :needed, :], v_bank[1][:, :, :needed, :], v_bank[2][:, :, :needed, :]),
                        scale=scale,
                        mask=eff_mask_q,
                        k_bits=self._qcache.bits,
                        k_group_size=self._qcache.group_size,
                        v_bits=self._qcache.bits,
                        v_group_size=self._qcache.group_size,
                    )
                return self._qcache.attend(
                    q,
                    k,
                    v,
                    scale=scale,
                    mask=mask,
                    use_apple10_force_fused=should_use_apple10_force_fused_sdpa(
                        use_apple10_force_fused, q, k
                    ),
                    valid_lengths=eff_valid_lengths,
                )
            except BaseException:
                if sparse_state is not None:
                    self._restore_qcache_on_error(sparse_state)
                raise
        if exact_singleton:
            if (allow_kv_sketch and self.kv_sketch_k is not None) or self._shared_prefix_bf16 is not None:
                s_outs: list[mx.array] = []
                for j in range(s_len):
                    s_outs.append(
                        self.attend(
                            q[:, :, j : j + 1, :],
                            k[:, :, j : j + 1, :],
                            v[:, :, j : j + 1, :],
                            scale=scale,
                            mask="causal",
                            use_apple10_force_fused=use_apple10_force_fused,
                            allow_kv_sketch=allow_kv_sketch,
                        )
                    )
                return mx.concatenate(s_outs, axis=2)
            k_all, v_all = self.update_and_fetch(k, v, q_prefill=None)
            prev_off = self.offset - s_len
            eff_ff_single = should_use_apple10_force_fused_sdpa(
                use_apple10_force_fused, q[:, :, :1, :], k_all
            )
            step_outs: list[mx.array] = []
            for j in range(s_len):
                end_j = prev_off + j + 1
                qj = q[:, :, j : j + 1, :]
                kj = k_all[:, :, :end_j, :]
                vj = v_all[:, :, :end_j, :]
                if eff_ff_single:
                    step_outs.append(
                        mx.fast.scaled_dot_product_attention(
                            qj, kj, vj, scale=scale, mask=None, force_fused=True
                        )
                    )
                else:
                    step_outs.append(
                        mx.fast.scaled_dot_product_attention(qj, kj, vj, scale=scale, mask=None)
                    )
            return mx.concatenate(step_outs, axis=2)
        q_cal = (
            q
            if (
                allow_kv_sketch
                and self.kv_sketch_k is not None
                and (self._sketch is None or not self._sketch.calibrated)
                and s_len > 1
            )
            else None
        )
        if self._shared_prefix_bf16 is not None:
            needed_loc = self._write_bf16(k, v, q_prefill=q_cal)
            assert self.keys is not None and self.values is not None
            kp, vp = self._shared_prefix_bf16
            pre_len = int(kp.shape[2])
            b, _, _, d = map(int, q.shape)
            h_kv = int(k.shape[1])
            needed_tot = pre_len + needed_loc
            k_loc = self.keys[:, :, :needed_loc, :]
            v_loc = self.values[:, :, :needed_loc, :]
            eff_mask_sp: str | mx.array | None = None if (s_len == 1 and mask == "causal") else mask
            if s_len <= 8:
                if isinstance(eff_mask_sp, mx.array):
                    if int(eff_mask_sp.shape[-1]) == 1:
                        mask_pre: str | mx.array | None = eff_mask_sp
                        mask_loc: str | mx.array | None = eff_mask_sp
                    else:
                        mask_pre = eff_mask_sp[..., :pre_len]
                        mask_loc = eff_mask_sp[..., pre_len : pre_len + needed_loc]
                else:
                    mask_pre = None
                    mask_loc = eff_mask_sp
                o_pre, lse_pre = _bf16_sdpa_with_lse(q, kp, vp, scale=scale, mask=mask_pre)
                o_loc, lse_loc = _bf16_sdpa_with_lse(q, k_loc, v_loc, scale=scale, mask=mask_loc)
                return merge_attention_lse_log2(o_pre, lse_pre, o_loc, lse_loc, out_dtype=q.dtype)
            # Prefill (`s_len > 8`): enforce `B * needed >= 8192` / 32 MiB batch-chunking guard (`fs-iw0g`)
            elem_bytes = 4 if q.dtype == mx.float32 else 2
            mat_nbytes = 2 * b * h_kv * needed_tot * d * elem_bytes
            should_chunk = (
                b > 1
                and (not kv_dequant_eval_disabled())
                and (b * needed_tot >= 8192 or mat_nbytes > 32 * 1024 * 1024)
            )
            force_fused_d256 = should_use_apple10_force_fused_sdpa(use_apple10_force_fused, q, k_loc)
            if should_chunk:
                row_bytes = max(1, 2 * h_kv * needed_tot * d * elem_bytes)
                b_chunk = max(1, (32 * 1024 * 1024) // row_bytes)
                out_chunks: list[mx.array] = []
                for b0 in range(0, b, b_chunk):
                    b1 = min(b, b0 + b_chunk)
                    bc = b1 - b0
                    kp_b = mx.broadcast_to(kp, (bc, h_kv, pre_len, d)) if bc > 1 else kp
                    vp_b = mx.broadcast_to(vp, (bc, h_kv, pre_len, d)) if bc > 1 else vp
                    k_ch = mx.concatenate([kp_b, k_loc[b0:b1]], axis=2)
                    v_ch = mx.concatenate([vp_b, v_loc[b0:b1]], axis=2)
                    mask_ch: str | mx.array | None = (
                        eff_mask_sp[b0:b1]
                        if (
                            isinstance(eff_mask_sp, mx.array)
                            and eff_mask_sp.ndim >= 1
                            and int(eff_mask_sp.shape[0]) == b
                        )
                        else eff_mask_sp
                    )
                    if force_fused_d256:
                        out_ch = mx.fast.scaled_dot_product_attention(
                            q[b0:b1], k_ch, v_ch, scale=scale, mask=mask_ch, force_fused=True
                        )
                    else:
                        out_ch = mx.fast.scaled_dot_product_attention(
                            q[b0:b1], k_ch, v_ch, scale=scale, mask=mask_ch
                        )
                    del k_ch, v_ch
                    mx.eval(out_ch)  # guard: allow-eval
                    out_chunks.append(out_ch)
                return mx.concatenate(out_chunks, axis=0)
            kp_b = mx.broadcast_to(kp, (b, h_kv, pre_len, d)) if b > 1 else kp
            vp_b = mx.broadcast_to(vp, (b, h_kv, pre_len, d)) if b > 1 else vp
            k_all_sp = mx.concatenate([kp_b, k_loc], axis=2)
            v_all_sp = mx.concatenate([vp_b, v_loc], axis=2)
            if force_fused_d256:
                return mx.fast.scaled_dot_product_attention(
                    q, k_all_sp, v_all_sp, scale=scale, mask=eff_mask_sp, force_fused=True
                )
            return mx.fast.scaled_dot_product_attention(q, k_all_sp, v_all_sp, scale=scale, mask=eff_mask_sp)
        k_all, v_all = self.update_and_fetch(k, v, q_prefill=q_cal)
        if (
            allow_kv_sketch
            and self._sketch is not None
            and (self._sketch.calibrated or self._sketch.offset > 0)
            and self.kv_sketch_k is not None
            and s_len == 1
            and int(q.shape[0]) == 1
            and self._offset >= max(self.kv_sketch_min_len, self.kv_sketch_k)
            and mask in (None, "causal")
            and abs(float(scale) - (1.0 / math.sqrt(int(q.shape[-1])))) < 1e-6
            and self.keys is not None
            and self.values is not None
            and not zero_copy_gather_disabled()
            and mx.metal.is_available()
            and mx.default_device().type == mx.DeviceType.gpu
            and q.dtype == self.keys.dtype == self.values.dtype == mx.bfloat16
        ):
            q_2d = mx.contiguous(q[0, :, 0, :])
            surv = self._sketch.shortlist(q_2d, k_total=self.kv_sketch_k)
            if can_use_sparse_gather_4d(q_2d, self.keys, self.values, surv, layout="ht"):
                out_2d = sparse_gather_sdpa_4d_metal(
                    q_2d,
                    self.keys,
                    self.values,
                    surv,
                    layout="ht",
                    slot_id=0,
                    num_splits=4,
                )
                return out_2d[None, :, None, :]
        eff_mask: str | mx.array | None = None if (s_len == 1 and mask == "causal") else mask
        if should_use_apple10_force_fused_sdpa(use_apple10_force_fused, q, k_all):
            return mx.fast.scaled_dot_product_attention(
                q, k_all, v_all, scale=scale, mask=eff_mask, force_fused=True
            )
        return mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=scale, mask=eff_mask)

    def sketch_nbytes(self) -> int:
        return self._sketch.active_nbytes() if self._sketch is not None else 0

    def active_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        if self._qcache is not None:
            return self._qcache.active_nbytes(include_shared_prefix=include_shared_prefix)
        total = self.shared_prefix_nbytes() if include_shared_prefix else 0
        if self.keys is None or self._offset <= 0:
            return total
        off = self._offset
        return total + int(self.keys[:, :, :off, :].nbytes + self.values[:, :, :off, :].nbytes)  # type: ignore[index]

    def allocated_nbytes(self, *, include_shared_prefix: bool = False) -> int:
        if self._qcache is not None:
            return self._qcache.allocated_nbytes(include_shared_prefix=include_shared_prefix)
        total = self.shared_prefix_nbytes() if include_shared_prefix else 0
        if self.keys is not None:
            total += int(self.keys.nbytes)
        if self.values is not None:
            total += int(self.values.nbytes)
        return total

    def rewind_to(self, new_offset: int) -> None:
        self._require_open()
        if self._qcache is not None:
            self._qcache.rewind_to(new_offset)
            if self._qcache.is_placement_sparse:
                self._unmap_trailing_sparse_pages()
            if self._sketch is not None and int(new_offset) < self._sketch.offset:
                self._sketch.rewind_to(int(new_offset))
            return
        pre = self.shared_prefix_len
        cur = pre + self._offset
        if new_offset < pre or new_offset > cur:
            raise ValueError(
                f"Invalid rewind offset {new_offset} for current offset {cur} (shared_prefix_len={pre})"
            )
        self._offset = int(new_offset) - pre
        if self._sketch is not None and new_offset < self._sketch.offset:
            self._sketch.rewind_to(new_offset)

    def trim(self, n_tokens: int) -> int:
        """Roll back up to `n_tokens` local tokens and release any vacated sparse pages."""
        self._require_open()
        if (
            isinstance(n_tokens, (bool, np.bool_))
            or not isinstance(n_tokens, (int, np.integer))
            or int(n_tokens) < 0
        ):
            raise ValueError(f"trim requires a non-negative integer, got {n_tokens!r}")
        n = int(n_tokens)
        pre = self.shared_prefix_len
        cur = self.offset
        taken = min(n, max(0, cur - pre))
        if taken > 0:
            self.rewind_to(cur - taken)
        return taken

    def reset(self, *, keep_shared_prefix: bool = False) -> None:
        """Reset cache contents to empty, unmapping any owned sparse pages cleanly for reuse."""
        self._require_open()
        if not keep_shared_prefix:
            self.detach_shared_prefix()
        if self._qcache is not None:
            if self._qcache.is_placement_sparse:
                self._qcache.close()
            else:
                self._qcache.discard_deferred_prefill()
                self._qcache._set_packed((None,) * 6)
                self._qcache.k_hot = self._qcache.v_hot = None
                self._qcache.k_sink = self._qcache.v_sink = None
                self._qcache.n_sealed = self._qcache.hot_len = self._qcache.sink_len = 0
                self._qcache.offset = self._qcache.shared_prefix_len
                self._qcache.row_ends = self._qcache.row_hot_lens = self._qcache._last_seal_backup = None
        else:
            self.keys = None
            self.values = None
            self.k_scales = None
            self.v_scales = None
            self._offset = 0
        self._sketch = None

    def close(self) -> None:
        """Release all owned sparse virtual buffers/physical pages and local state (idempotent)."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._qcache is not None:
                if self._qcache.is_placement_sparse:
                    self._qcache.close()
                else:
                    self._qcache.discard_deferred_prefill()
                    self._qcache._set_packed((None,) * 6)
                    self._qcache.k_hot = self._qcache.v_hot = None
                    self._qcache.k_sink = self._qcache.v_sink = None
                    self._qcache.n_sealed = self._qcache.hot_len = self._qcache.sink_len = 0
                    self._qcache.offset = 0
                    self._qcache.row_ends = self._qcache.row_hot_lens = self._qcache._last_seal_backup = None
                self._qcache.detach_shared_prefix()
        finally:
            self.keys = None
            self.values = None
            self.k_scales = None
            self.v_scales = None
            self._shared_prefix_bf16 = None
            self._offset = 0
            self._sketch = None


@dataclass(frozen=True)
class HybridPrefixSnapshot:
    """Compressed LCP prefix snapshot (`1/4` KV slices + `3/4` `BF16` conv + block-32 `INT8` GDN state)."""

    prefix_tokens: tuple[int, ...]
    layer_states: tuple[Any, ...]


def snapshot_hybrid_cache(
    prefix_tokens: Sequence[int],
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
    *,
    compress_gdn_int8: bool = False,
    borrow_for_disk: bool = False,
) -> HybridPrefixSnapshot:
    """Snapshot a `B=1` hybrid cache, keeping shared-prefix GDN states in exact `FP32` by default (opt-in `INT8`).

    Always detach-copies `GrowingKVCache` slices (even when `borrow_for_disk=True`) so placement-sparse
    `MTLResourceStorageModePrivate` views never escape into `HybridPrefixSnapshot`, `PrefixTree`, or `PrefixDiskStore`.
    """
    del borrow_for_disk
    saved: list[Any] = []
    for entry in cache:
        if isinstance(entry, DeltaSlotCache):
            conv = mx.contiguous(entry.conv_state) if entry.conv_state is not None else None
            packed = entry._raw_rec_snapshot()
            if isinstance(packed, tuple):
                if compress_gdn_int8:
                    arrs = [mx.contiguous(a) for a in packed]
                    mx.eval(*([conv] if conv is not None else []), *arrs)
                    if len(arrs) == 3:
                        saved.append(("gdn_i8ef4", conv, *arrs))
                    else:
                        saved.append(("gdn_i8", conv, *arrs, mx.float32))
                else:
                    rec = mx.contiguous(dequantize_gdn_state(packed, dtype=mx.float32))
                    if conv is not None:
                        mx.eval(conv, rec)
                    else:
                        mx.eval(rec)
                    saved.append(("gdn_raw", conv, rec))
            elif entry._rec_state is None:
                if conv is not None:
                    mx.eval(conv)
                saved.append(("gdn_none", conv))
            elif compress_gdn_int8 and int(entry._rec_state.shape[-1]) % 32 == 0:
                codes, scales = quantize_gdn_state_int8(entry._rec_state)
                if conv is not None:
                    mx.eval(conv, codes, scales)
                else:
                    mx.eval(codes, scales)
                saved.append(("gdn_i8", conv, codes, scales, entry._rec_state.dtype))
            else:
                rec = mx.contiguous(entry._rec_state)
                if conv is not None:
                    mx.eval(conv, rec)
                else:
                    mx.eval(rec)
                saved.append(("gdn_raw", conv, rec))
        elif isinstance(entry, GrowingKVCache):
            entry._require_open()
            off = entry.offset
            if off > 0 and entry._qcache is not None:
                if entry._qcache.has_bf16_window or entry._qcache.defer_seal_active:
                    pl = _detach_window_payload(entry._qcache.extract_window_payload(0, off))
                    saved.append(("kv_qwin", entry.kv_mode, off, pl))
                elif entry._qcache.k_w is not None:
                    kw, ks, kb, vw, vs, vb = _detach_quant_tuple(entry._qcache.slice_quantized(0, off))
                    saved.append(("kv_q", entry.kv_mode, off, kw, ks, kb, vw, vs, vb))
                else:
                    saved.append(("kv", 0, None, None))
            elif off > 0 and (entry.keys is not None or entry._shared_prefix_bf16 is not None):
                if entry._shared_prefix_bf16 is not None:
                    kp, vp = entry._shared_prefix_bf16
                    if entry._offset > 0 and entry.keys is not None and entry.values is not None:
                        ks = _detach_copy(mx.concatenate([kp, entry.keys[:, :, : entry._offset, :]], axis=2))
                        vs = _detach_copy(mx.concatenate([vp, entry.values[:, :, : entry._offset, :]], axis=2))
                    else:
                        ks = _detach_copy(kp)
                        vs = _detach_copy(vp)
                else:
                    assert entry.keys is not None and entry.values is not None
                    ks = _detach_copy(entry.keys[:, :, :off, :])
                    vs = _detach_copy(entry.values[:, :, :off, :])
                mx.eval(ks, vs)
                saved.append(("kv", off, ks, vs))
            else:
                saved.append(("kv", 0, None, None))
        else:
            raise TypeError(f"Unexpected cache entry {type(entry)}")
    return HybridPrefixSnapshot(prefix_tokens=tuple(int(t) for t in prefix_tokens), layer_states=tuple(saved))


def restore_hybrid_cache(
    snapshot: HybridPrefixSnapshot,
    *,
    batch_size: int = 1,
    kv_step: int = 256,
    kv_i8: bool | str = False,
    gdn_state_mode: str = "auto",
    kv_sketch_k: int | None = None,
    kv_sketch_min_len: int = 16384,
    kv_sketch_n_sinks: int = 16,
    kv_sketch_n_local: int = 128,
    kv_sketch_profile: RoPEProfile = ROPE_QWEN35_D256,
    sparse_pool: SparseKvPagePool | None = None,
    sparse_capacity: int | None = None,
) -> list[DeltaSlotCache | GrowingKVCache]:
    """Materialize an isolated `B=batch_size` hybrid cache from a `HybridPrefixSnapshot`."""
    if (sparse_pool is None) != (sparse_capacity is None):
        raise ValueError("Pass sparse_pool and sparse_capacity together")
    b = max(1, int(batch_size))
    eff_sketch_k = kv_sketch_k if b == 1 else None
    inferred_dk = 128
    for item in snapshot.layer_states:
        if item[0] in ("gdn_i8", "gdn_i8ef4", "gdn_raw"):
            inferred_dk = int(item[2].shape[-1])
            break
    restored: list[DeltaSlotCache | GrowingKVCache] = []
    try:
        for layer_idx, item in enumerate(snapshot.layer_states):
            kind = item[0]
            if kind == "gdn_none":
                conv = item[1]
                c_b = mx.repeat(conv, b, axis=0) if (conv is not None and b > 1) else conv
                eff_mode = gdn_layer_state_mode(
                    resolve_gdn_state_mode(gdn_state_mode, batch_size=b, head_k_dim=inferred_dk), layer_idx
                )
                restored.append(DeltaSlotCache(conv_state=c_b, rec_state=None, state_mode=eff_mode))
            elif kind in ("gdn_i8", "gdn_i8ef4"):
                conv, packed = item[1], (item[2], item[3], item[4] if kind == "gdn_i8ef4" else None)
                orig_dtype = item[4] if kind == "gdn_i8" else mx.float32
                dk_i = int(packed[0].shape[-1])
                eff_mode = gdn_layer_state_mode(
                    resolve_gdn_state_mode(gdn_state_mode, batch_size=b, head_k_dim=dk_i), layer_idx
                )
                c_b = mx.repeat(conv, b, axis=0) if (conv is not None and b > 1) else conv
                if eff_mode in GDN_BLK32_STATE_MODES:
                    codes_b, scales_b, ef_b = (
                        mx.repeat(a, b, axis=0) if (a is not None and b > 1) else a for a in packed
                    )
                    restored.append(
                        DeltaSlotCache(
                            conv_state=c_b,
                            state_mode=eff_mode,
                            rec_codes=codes_b,
                            rec_scales=scales_b,
                            rec_ef=ef_b,
                        )
                    )
                else:
                    target_dt = mx.bfloat16 if eff_mode == "bf16" else orig_dtype
                    rec1 = dequantize_gdn_state(packed, dtype=target_dt)
                    r_b = mx.repeat(rec1, b, axis=0) if b > 1 else rec1
                    restored.append(DeltaSlotCache(conv_state=c_b, rec_state=r_b, state_mode=eff_mode))
            elif kind == "gdn_raw":
                _, conv, rec1 = item
                dk_i = int(rec1.shape[-1])
                eff_mode = gdn_layer_state_mode(
                    resolve_gdn_state_mode(gdn_state_mode, batch_size=b, head_k_dim=dk_i), layer_idx
                )
                c_b = mx.repeat(conv, b, axis=0) if (conv is not None and b > 1) else conv
                if eff_mode in GDN_BLK32_STATE_MODES and dk_i >= 32 and (dk_i % 32 == 0):
                    if eff_mode == "int8_ef4":
                        q_c, q_s, q_ef = quantize_gdn_state_ef4(rec1)
                        codes_b = mx.repeat(q_c, b, axis=0) if b > 1 else q_c
                        scales_b = mx.repeat(q_s, b, axis=0) if b > 1 else q_s
                        ef_b = mx.repeat(q_ef, b, axis=0) if b > 1 else q_ef
                    else:
                        q_c, q_s = quantize_gdn_state_blk32(rec1)
                        codes_b = mx.repeat(q_c, b, axis=0) if b > 1 else q_c
                        scales_b = mx.repeat(q_s, b, axis=0) if b > 1 else q_s
                        ef_b = None
                    restored.append(
                        DeltaSlotCache(
                            conv_state=c_b,
                            state_mode=eff_mode,
                            rec_codes=codes_b,
                            rec_scales=scales_b,
                            rec_ef=ef_b,
                        )
                    )
                else:
                    target_dt = mx.bfloat16 if eff_mode == "bf16" else rec1.dtype
                    r1 = rec1 if rec1.dtype == target_dt else rec1.astype(target_dt)
                    r_b = mx.repeat(r1, b, axis=0) if b > 1 else r1
                    restored.append(DeltaSlotCache(conv_state=c_b, rec_state=r_b, state_mode=eff_mode))
            elif kind == "kv_qwin":
                _, src_mode, off, pl = item
                target_mode = normalize_kv_mode(kv_i8)
                kv = GrowingKVCache(
                    step=kv_step,
                    kv_i8=kv_i8,
                    kv_sketch_k=eff_sketch_k,
                    kv_sketch_min_len=kv_sketch_min_len,
                    kv_sketch_n_sinks=kv_sketch_n_sinks,
                    kv_sketch_n_local=kv_sketch_n_local,
                    kv_sketch_profile=kv_sketch_profile,
                    kv_bf16_window=(target_mode == "q4_quarot" and eff_sketch_k is None),
                    sparse_pool=sparse_pool,
                    sparse_capacity=sparse_capacity,
                )
                restored.append(kv)
                if off > 0:
                    if not (
                        isinstance(pl, tuple)
                        and len(pl) == 3
                        and isinstance(pl[0], (bytes, bytearray))
                        and bytes(pl[0]) == b"kv_win_v1"
                    ):
                        raise ValueError("Unsupported windowed KV payload format")
                    if b > 1:
                        # Zero-copy 1x shared prefix across all B batch slots (`fs-8pru` / `fs-k7w2`)
                        pre_kv = GrowingKVCache(
                            step=max(1, int(off)),
                            kv_i8=kv_i8,
                            kv_bf16_window=(target_mode == "q4_quarot"),
                        )
                        pre_kv.append_chunk_payloads([pl])
                        kv.attach_shared_prefix(pre_kv)
                    else:
                        kv.append_chunk_payloads([pl])
            elif kind == "kv_q":
                _, src_mode, off, kw, ks, kb, vw, vs, vb = item
                kv = GrowingKVCache(
                    step=kv_step,
                    kv_i8=kv_i8,
                    kv_sketch_k=eff_sketch_k,
                    kv_sketch_min_len=kv_sketch_min_len,
                    kv_sketch_n_sinks=kv_sketch_n_sinks,
                    kv_sketch_n_local=kv_sketch_n_local,
                    kv_sketch_profile=kv_sketch_profile,
                    sparse_pool=sparse_pool,
                    sparse_capacity=sparse_capacity,
                )
                restored.append(kv)
                if off > 0:
                    q_chunk = (src_mode, kw, ks, kb, vw, vs, vb)
                    if b > 1:
                        pre_kv = GrowingKVCache(
                            step=max(1, int(off)),
                            kv_i8=kv_i8,
                            kv_bf16_window=(kv._qcache.has_bf16_window if kv._qcache is not None else False),
                        )
                        pre_kv.append_chunk_payloads([q_chunk])
                        kv.attach_shared_prefix(pre_kv)
                    else:
                        kv.append_chunk_payloads([q_chunk])
            elif kind == "kv":
                _, off, ks, vs = item
                kv = GrowingKVCache(
                    step=kv_step,
                    kv_i8=kv_i8,
                    kv_sketch_k=eff_sketch_k,
                    kv_sketch_min_len=kv_sketch_min_len,
                    kv_sketch_n_sinks=kv_sketch_n_sinks,
                    kv_sketch_n_local=kv_sketch_n_local,
                    kv_sketch_profile=kv_sketch_profile,
                    sparse_pool=sparse_pool,
                    sparse_capacity=sparse_capacity,
                )
                restored.append(kv)
                if ks is not None and vs is not None and off > 0:
                    if b > 1:
                        if kv._qcache is not None:
                            pre_kv = GrowingKVCache(
                                step=max(1, int(off)),
                                kv_i8=kv_i8,
                                kv_bf16_window=kv._qcache.has_bf16_window,
                            )
                            pre_kv.append_cached_bf16(ks, vs, src_quarot=False)
                            kv.attach_shared_prefix(pre_kv)
                        else:
                            kv._shared_prefix_bf16 = (ks, vs)
                    else:
                        kv.append_cached_bf16(ks, vs, src_quarot=False)
            else:
                raise ValueError(f"Unknown snapshot kind {kind!r}")
    except BaseException:
        close_hybrid_cache(restored)
        raise
    return restored


def iter_qwen3_sparse_caches(cache: Any) -> list[GrowingKVCache]:
    """Return all open placement-sparse `GrowingKVCache` entries from a hybrid cache sequence."""
    if cache is None:
        return []
    if isinstance(cache, GrowingKVCache):
        return [cache] if (cache.is_placement_sparse and not cache.closed) else []
    if not isinstance(cache, (list, tuple)):
        return []
    return [
        entry
        for entry in cache
        if isinstance(entry, GrowingKVCache) and entry.is_placement_sparse and not entry.closed
    ]


def close_hybrid_cache(
    cache: Sequence[Any] | None,
    *,
    owned_pool: SparseKvPagePool | None = None,
) -> None:
    """Close all `GrowingKVCache` entries in `cache` and any caller-owned `SparseKvPagePool`."""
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
        if cache is not None:
            entries = (cache,) if isinstance(cache, GrowingKVCache) else cache
            for entry in entries:
                if isinstance(entry, GrowingKVCache):
                    try:
                        entry.close()
                    except BaseException as exc:
                        if first_err is None:
                            first_err = exc
    finally:
        if owned_pool is not None:
            try:
                owned_pool.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
    if first_err is not None:
        raise first_err


def compact_hybrid_cache(
    cache: Sequence[DeltaSlotCache | GrowingKVCache],
    keep_rows: Sequence[int],
) -> list[int]:
    """Compact batch axis=0 in-place across all DeltaSlotCache and GrowingKVCache layers."""
    kept = [int(r) for r in keep_rows]
    idx_mx = mx.array(kept, dtype=mx.int32)
    to_eval: list[mx.array] = []
    for entry in cache:
        if isinstance(entry, DeltaSlotCache):
            if entry.conv_state is not None:
                entry.conv_state = mx.take(entry.conv_state, idx_mx, axis=0)
                to_eval.append(entry.conv_state)
            packed = entry._raw_rec_base()
            if isinstance(packed, tuple):
                entry._store_rec_output(tuple(mx.take(a, idx_mx, axis=0) for a in packed))
                to_eval.extend(a for a in (entry.rec_codes, entry.rec_scales, entry.rec_ef) if a is not None)
            elif entry._rec_state is not None:
                entry._rec_state = mx.take(entry._rec_state, idx_mx, axis=0)
                to_eval.append(entry._rec_state)
            if entry._replay_ring is not None and entry._replay_ring.has_pending:
                entry._replay_ring.compact_slots(kept)
                to_eval.extend(entry._replay_ring.arrays())
        elif isinstance(entry, GrowingKVCache):
            if entry.keys is not None:
                entry.keys = mx.take(entry.keys, idx_mx, axis=0)
                to_eval.append(entry.keys)
            if entry.values is not None:
                entry.values = mx.take(entry.values, idx_mx, axis=0)
                to_eval.append(entry.values)
            if entry.k_scales is not None:
                entry.k_scales = mx.take(entry.k_scales, idx_mx, axis=0)
                to_eval.append(entry.k_scales)
            if entry.v_scales is not None:
                entry.v_scales = mx.take(entry.v_scales, idx_mx, axis=0)
                to_eval.append(entry.v_scales)
            qc = entry._qcache
            if qc is not None:
                to_eval.extend(qc.compact_rows(idx_mx))
    if to_eval:
        mx.eval(*to_eval)  # guard: allow-eval
    return kept


def build_linear_from_weights(
    weights: Mapping[str, mx.array],
    stem: str,
    in_dims: int,
    out_dims: int,
    *,
    has_bias: bool = False,
    quantize_bf16_bits: int | None = None,
    quantize_group_size: int = 64,
) -> nn.Module:
    """Build `QuantizedLinear` (when `.scales` present or runtime quant requested) or `Linear`."""
    sc = weights.get(stem + ".scales")
    if sc is not None:
        wq = weights[stem + ".weight"]
        gs = in_dims // int(sc.shape[-1])
        bits = (int(wq.shape[-1]) * 32) // in_dims
        has_qb = (stem + ".biases") in weights
        has_lb = has_bias and ((stem + ".bias") in weights)
        lin = nn.QuantizedLinear(in_dims, out_dims, bias=has_lb, group_size=gs, bits=bits)
        lin.weight = wq
        lin.scales = sc.astype(mx.bfloat16)
        if has_qb:
            lin.biases = weights[stem + ".biases"].astype(mx.bfloat16)
        if has_lb:
            lin.bias = weights[stem + ".bias"].astype(mx.bfloat16)
        return lin

    w_raw = weights[stem + ".weight"].astype(mx.bfloat16)
    has_lb = has_bias and ((stem + ".bias") in weights)
    if quantize_bf16_bits is not None and in_dims % quantize_group_size == 0:
        wq, sc_new, bi_new = mx.quantize(w_raw, group_size=quantize_group_size, bits=quantize_bf16_bits)
        lin_q = nn.QuantizedLinear(
            in_dims, out_dims, bias=has_lb, group_size=quantize_group_size, bits=quantize_bf16_bits
        )
        lin_q.weight = wq
        lin_q.scales = sc_new
        lin_q.biases = bi_new
        if has_lb:
            lin_q.bias = weights[stem + ".bias"].astype(mx.bfloat16)
        return lin_q

    lin_d = nn.Linear(in_dims, out_dims, bias=has_lb)
    lin_d.weight = w_raw
    if has_lb:
        lin_d.bias = weights[stem + ".bias"].astype(mx.bfloat16)
    return lin_d


def _pack_single_lora_entry(
    entry: tuple[mx.array, mx.array, float] | None,
) -> tuple[mx.array, mx.array, float] | None:
    """Pack PEFT `(lora_A[r, in], lora_B[out, r], scale)` for coalesced Apple Silicon MLX GEMV/GEMM.

    Keeps `lora_A` backed by contiguous row-major `(r, in)` BF16 and exposes a zero-copy transposed
    `(in, r)` view (stride-1 along `in`) so both `model.py` and `rolling.py` dispatch MLX's fast
    transposed-RHS path (eliminating the 5.35x col-major `(in, r)` regression) without changing the
    `(la_t, lb_t, scale)` tuple contract. Keeps `lora_B` contiguous `(r, out)` (stride-1 along `out`,
    strictly faster than `(out, r).T` at `B=2..8` on both Apple9 and Apple10).
    """
    if entry is None:
        return None
    la, lb, sc = entry
    if la.ndim != 2 or lb.ndim != 2 or int(la.shape[0]) != int(lb.shape[1]):
        raise ValueError(
            f"Expected 2D LoRA tensors (r, in) and (out, r) with matching rank; "
            f"got A={tuple(la.shape)} and B={tuple(lb.shape)}"
        )
    if int(la.shape[0]) == 0:
        return None
    la_t = mx.contiguous(la.astype(mx.bfloat16)).T
    lb_t = mx.contiguous(lb.astype(mx.bfloat16).T)
    return (la_t, lb_t, float(sc))


class SwiGLUMLP(nn.Module):
    """Spec-bucketed `SwiGLU` MLP (`1` GEMM when `gate/up` match bit-width, `2` GEMMs on mixed `OptiQ`)."""

    def __init__(
        self,
        in_dims: int,
        intermediate_dims: int,
        weights: Mapping[str, mx.array],
        prefix: str,
        *,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
    ) -> None:
        super().__init__()
        l_gate = build_linear_from_weights(
            weights,
            f"{prefix}.gate_proj",
            in_dims,
            intermediate_dims,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
        )
        l_up = build_linear_from_weights(
            weights,
            f"{prefix}.up_proj",
            in_dims,
            intermediate_dims,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
        )
        self.gate_up = SpecBucketedLinearGroup(
            [("gate", l_gate), ("up", l_up)],
            enable_fusion=enable_fusion,
        )
        self.down_proj = build_linear_from_weights(
            weights,
            f"{prefix}.down_proj",
            intermediate_dims,
            in_dims,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
        )
        self._down_lora: tuple[mx.array, mx.array, float] | None = None

    def clear_lora(self) -> None:
        self.gate_up.clear_lora()
        self._down_lora = None

    def set_lora(
        self,
        *,
        gate: tuple[mx.array, mx.array, float] | None = None,
        up: tuple[mx.array, mx.array, float] | None = None,
        down: tuple[mx.array, mx.array, float] | None = None,
    ) -> None:
        slices: list[tuple[str, mx.array, mx.array, float]] = []
        if gate is not None:
            slices.append(("gate", gate[0], gate[1], gate[2]))
        if up is not None:
            slices.append(("up", up[0], up[1], up[2]))
        self.gate_up.set_lora_slices(slices)
        self._down_lora = _pack_single_lora_entry(down)

    def __call__(self, x: mx.array) -> mx.array:
        gu = _apply_maybe_exact_group(self.gate_up, x)
        mid = fused_swiglu(gu["gate"], gu["up"])
        out = _apply_maybe_exact_linear(self.down_proj, mid)
        if self._down_lora is not None:
            la_t, lb_t, sc = self._down_lora
            delta = (mx.matmul(mx.matmul(mid.astype(mx.bfloat16), la_t), lb_t) * sc).astype(out.dtype)
            out = out + delta
        return out


class SparseMoeBlock(nn.Module):
    """Qwen3.5 / Qwen3.6 Sparse MoE (`FP32` top-k softmax over unquantized `gate` + `SwitchGLU` + `shared_expert`)."""

    def __init__(
        self,
        cfg: Qwen3Config,
        weights: Mapping[str, mx.array],
        prefix: str,
        *,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
        fp32_router: bool = True,
        shared_expert: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = int(cfg.num_experts)
        self.top_k = int(cfg.num_experts_per_tok)
        self.hidden_size = int(cfg.hidden_size)
        self.moe_inter = int(cfg.moe_intermediate_size)
        self.fp32_router = bool(fp32_router)

        # Router gates stay unquantized BF16 (never runtime-quantized) per CoreAI & Splash invariants,
        # while still loading pre-quantized `.scales` checkpoints cleanly into `nn.QuantizedLinear`.
        self.gate = build_linear_from_weights(
            weights,
            f"{prefix}.gate",
            self.hidden_size,
            self.num_experts,
            has_bias=True,
            quantize_bf16_bits=None,
        )
        self.shared_expert_gate = build_linear_from_weights(
            weights,
            f"{prefix}.shared_expert_gate",
            self.hidden_size,
            1,
            has_bias=True,
            quantize_bf16_bits=None,
        )

        self.shared_expert: nn.Module = (
            shared_expert
            if shared_expert is not None
            else SwiGLUMLP(
                self.hidden_size,
                int(cfg.shared_expert_intermediate_size),
                weights,
                f"{prefix}.shared_expert",
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
            )
        )

        self._mixed_n_hot: int | None = None
        self._deterministic_dispatch: bool = False
        self.exp_bits: int = 0
        self.exp_gs: int = 64

        # Support `mlx-lm` `switch_mlp.{gate,up,down}_proj`, pre-stacked `switch_mlp.gate_up_proj`,
        # and HF stacked `experts.{gate_up_proj,down_proj}`, storing stacked `gate_up_w` with 0 extra RAM.
        sw_pfx = f"{prefix}.switch_mlp"
        if f"{sw_pfx}.gate_proj.scales" in weights:
            wq_g = weights[f"{sw_pfx}.gate_proj.weight"]
            sc_g = weights[f"{sw_pfx}.gate_proj.scales"].astype(mx.bfloat16)
            wq_u = weights[f"{sw_pfx}.up_proj.weight"]
            sc_u = weights[f"{sw_pfx}.up_proj.scales"].astype(mx.bfloat16)
            b_g = weights.get(f"{sw_pfx}.gate_proj.biases")
            b_u = weights.get(f"{sw_pfx}.up_proj.biases")
            self.exp_bits = (int(wq_g.shape[-1]) * 32) // self.hidden_size
            self.exp_gs = self.hidden_size // int(sc_g.shape[-1])
            self.exp_quant = True
            self.gate_up_w = mx.concatenate([wq_g, wq_u], axis=1)
            self.gate_up_s = mx.concatenate([sc_g, sc_u], axis=1)
            self.gate_up_b = (
                mx.concatenate([b_g.astype(mx.bfloat16), b_u.astype(mx.bfloat16)], axis=1)
                if (b_g is not None and b_u is not None)
                else None
            )
            del wq_g, wq_u, sc_g, sc_u, b_g, b_u
            self.down_w = weights[f"{sw_pfx}.down_proj.weight"]
            self.down_s = weights[f"{sw_pfx}.down_proj.scales"].astype(mx.bfloat16)
            dn_b = weights.get(f"{sw_pfx}.down_proj.biases")
            self.down_b = dn_b.astype(mx.bfloat16) if dn_b is not None else None
        elif f"{sw_pfx}.gate_up_proj.scales" in weights:
            wq_gu = weights[f"{sw_pfx}.gate_up_proj.weight"]
            sc_gu = weights[f"{sw_pfx}.gate_up_proj.scales"].astype(mx.bfloat16)
            b_gu = weights.get(f"{sw_pfx}.gate_up_proj.biases")
            self.exp_bits = (int(wq_gu.shape[-1]) * 32) // self.hidden_size
            self.exp_gs = self.hidden_size // int(sc_gu.shape[-1])
            self.exp_quant = True
            self.gate_up_w = wq_gu
            self.gate_up_s = sc_gu
            self.gate_up_b = b_gu.astype(mx.bfloat16) if b_gu is not None else None
            self.down_w = weights[f"{sw_pfx}.down_proj.weight"]
            self.down_s = weights[f"{sw_pfx}.down_proj.scales"].astype(mx.bfloat16)
            dn_b = weights.get(f"{sw_pfx}.down_proj.biases")
            self.down_b = dn_b.astype(mx.bfloat16) if dn_b is not None else None
        elif f"{sw_pfx}.gate_proj.weight" in weights:
            self.exp_quant = False
            gw = weights[f"{sw_pfx}.gate_proj.weight"].astype(mx.bfloat16)
            uw = weights[f"{sw_pfx}.up_proj.weight"].astype(mx.bfloat16)
            self.gate_up_w = mx.concatenate([gw, uw], axis=1)
            del gw, uw
            self.down_w = weights[f"{sw_pfx}.down_proj.weight"].astype(mx.bfloat16)
        else:
            gu = weights[f"{prefix}.experts.gate_up_proj"].astype(mx.bfloat16)
            dw = weights[f"{prefix}.experts.down_proj"].astype(mx.bfloat16)
            if quantize_bf16_bits is not None and self.hidden_size % quantize_group_size == 0 and self.moe_inter % quantize_group_size == 0:
                self.exp_quant = True
                self.exp_bits = int(quantize_bf16_bits)
                self.exp_gs = int(quantize_group_size)
                gu_w, gu_s, gu_b = mx.quantize(gu, group_size=self.exp_gs, bits=self.exp_bits)
                dn_w, dn_s, dn_b = mx.quantize(dw, group_size=self.exp_gs, bits=self.exp_bits)
                self.gate_up_w = gu_w
                self.gate_up_s = gu_s.astype(mx.bfloat16)
                self.gate_up_b = gu_b.astype(mx.bfloat16)
                self.down_w = dn_w
                self.down_s = dn_s.astype(mx.bfloat16)
                self.down_b = dn_b.astype(mx.bfloat16)
                del gu, dw, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b
            else:
                self.exp_quant = False
                self.gate_up_w, self.down_w = gu, dw

    @property
    def is_mixed_bit(self) -> bool:
        return self._mixed_n_hot is not None

    @property
    def n_hot(self) -> int | None:
        return self._mixed_n_hot

    def configure_mixed_bit(
        self,
        *,
        n_hot: int,
        num_experts: int | None = None,
        gate_up_q4: tuple[mx.array, mx.array, mx.array] | None = None,
        gate_up_q3: tuple[mx.array, mx.array, mx.array] | None = None,
        down_q4: tuple[mx.array, mx.array, mx.array] | None = None,
        down_q3: tuple[mx.array, mx.array, mx.array] | None = None,
    ) -> SparseMoeBlock:
        """Bind offline-permuted `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64` expert projections."""
        total_e = self.num_experts if num_experts is None else int(num_experts)
        n_hot_i = int(n_hot)
        if not 0 <= n_hot_i <= total_e:
            raise ValueError(f"Mixed-bit n_hot={n_hot_i} out of bounds for num_experts={total_e}")
        if total_e <= 0:
            raise ValueError("Mixed-bit SparseMoeBlock requires at least 1 expert")

        def _validate_tuple(
            name: str,
            tup: tuple[mx.array, mx.array, mx.array] | None,
            *,
            expected_e: int,
            expected_n: int,
            expected_k: int,
            bits: int,
        ) -> tuple[mx.array, mx.array, mx.array]:
            if tup is None or len(tup) != 3:
                raise ValueError(f"{name} must be an affine (weight, scales, biases) 3-tuple")
            w_t, s_t, b_t = tup
            if w_t is None or s_t is None or b_t is None:
                raise ValueError(f"{name} requires non-None (weight, scales, biases)")
            if int(w_t.shape[0]) != expected_e or int(w_t.shape[1]) != expected_n:
                raise ValueError(
                    f"{name} weight shape {w_t.shape} does not match expected ({expected_e}, {expected_n}, *)"
                )
            exp_w_k = (expected_k * bits) // 32
            exp_g_k = expected_k // 64
            if int(w_t.shape[2]) != exp_w_k or int(s_t.shape[2]) != exp_g_k or int(b_t.shape[2]) != exp_g_k:
                raise ValueError(
                    f"{name} must be affine Q{bits}_g64 for K={expected_k}, got w={w_t.shape}, s={s_t.shape}, b={b_t.shape}"
                )
            return (
                w_t,
                s_t if s_t.dtype == mx.bfloat16 else s_t.astype(mx.bfloat16),
                b_t if b_t.dtype == mx.bfloat16 else b_t.astype(mx.bfloat16),
            )

        if n_hot_i > 0:
            gu4 = _validate_tuple(
                "gate_up_q4",
                gate_up_q4,
                expected_e=n_hot_i,
                expected_n=2 * self.moe_inter,
                expected_k=self.hidden_size,
                bits=4,
            )
            dn4 = _validate_tuple(
                "down_q4",
                down_q4,
                expected_e=n_hot_i,
                expected_n=self.hidden_size,
                expected_k=self.moe_inter,
                bits=4,
            )
        else:
            gu4 = None
            dn4 = None

        n_cold = total_e - n_hot_i
        if n_cold > 0:
            gu3 = _validate_tuple(
                "gate_up_q3",
                gate_up_q3,
                expected_e=n_cold,
                expected_n=2 * self.moe_inter,
                expected_k=self.hidden_size,
                bits=3,
            )
            dn3 = _validate_tuple(
                "down_q3",
                down_q3,
                expected_e=n_cold,
                expected_n=self.hidden_size,
                expected_k=self.moe_inter,
                bits=3,
            )
        else:
            gu3 = None
            dn3 = None

        for key in (
            "gate_up_w",
            "gate_up_s",
            "gate_up_b",
            "down_w",
            "down_s",
            "down_b",
            "gate_up_q4_w",
            "gate_up_q4_s",
            "gate_up_q4_b",
            "gate_up_q3_w",
            "gate_up_q3_s",
            "gate_up_q3_b",
            "down_q4_w",
            "down_q4_s",
            "down_q4_b",
            "down_q3_w",
            "down_q3_s",
            "down_q3_b",
        ):
            self.pop(key, None)

        if gu4 is not None and dn4 is not None:
            self.gate_up_q4_w, self.gate_up_q4_s, self.gate_up_q4_b = gu4
            self.down_q4_w, self.down_q4_s, self.down_q4_b = dn4
        if gu3 is not None and dn3 is not None:
            self.gate_up_q3_w, self.gate_up_q3_s, self.gate_up_q3_b = gu3
            self.down_q3_w, self.down_q3_s, self.down_q3_b = dn3

        self.num_experts = total_e
        self._mixed_n_hot = n_hot_i
        self.exp_quant = True
        self.exp_gs = 64
        return self

    def _mixed_tuples(
        self,
    ) -> tuple[
        tuple[mx.array, mx.array, mx.array] | None,
        tuple[mx.array, mx.array, mx.array] | None,
        tuple[mx.array, mx.array, mx.array] | None,
        tuple[mx.array, mx.array, mx.array] | None,
    ]:
        h_gu = (
            (self["gate_up_q4_w"], self["gate_up_q4_s"], self["gate_up_q4_b"])
            if "gate_up_q4_w" in self
            else None
        )
        c_gu = (
            (self["gate_up_q3_w"], self["gate_up_q3_s"], self["gate_up_q3_b"])
            if "gate_up_q3_w" in self
            else None
        )
        h_dn = (
            (self["down_q4_w"], self["down_q4_s"], self["down_q4_b"])
            if "down_q4_w" in self
            else None
        )
        c_dn = (
            (self["down_q3_w"], self["down_q3_s"], self["down_q3_b"])
            if "down_q3_w" in self
            else None
        )
        return h_gu, c_gu, h_dn, c_dn

    def _can_qmv_metal(self, x_flat: mx.array, m_tasks: int, *, exact: bool) -> int | None:
        if exact or not self.exp_quant or self._mixed_n_hot is not None:
            return None
        if getattr(self, "_deterministic_dispatch", False):
            return None
        if os.environ.get("FAST_SILICON_DISABLE_MOE_QMV_METAL", "0") == "1":
            return None
        min_m = 1 if os.environ.get("FAST_SILICON_MOE_QMV_B1", "0") == "1" else 16
        if m_tasks < min_m:
            return None
        if self.exp_gs != 64 or self.get("gate_up_b") is None or self.get("down_b") is None:
            return None
        bits = int(self.exp_bits)
        if not (
            supports_moe_qmv_metal(
                bits=bits,
                group_size=64,
                k_dim=self.hidden_size,
                n_dim=2 * self.moe_inter,
                m_tasks=m_tasks,
                dtype=x_flat.dtype,
                num_experts=self.num_experts,
            )
            and supports_moe_qmv_metal(
                bits=bits,
                group_size=64,
                k_dim=self.moe_inter,
                n_dim=self.hidden_size,
                m_tasks=m_tasks,
                dtype=x_flat.dtype,
                num_experts=self.num_experts,
            )
        ):
            return None
        return bits

    def _run_experts(self, x_flat: mx.array, indices: mx.array) -> mx.array:
        n_tok = int(x_flat.shape[0])
        m_tasks = int(indices.size)
        if m_tasks == 0:
            return mx.zeros((n_tok, self.top_k, self.hidden_size), dtype=x_flat.dtype)

        exact = bool(_EXACT_VERIFY_MODE.get() or (_GDN_EXACT_ORDER.get() is True))

        if self._mixed_n_hot is not None:
            h_gu, c_gu, h_dn, c_dn = self._mixed_tuples()
            if (
                not exact
                and not getattr(self, "_deterministic_dispatch", False)
                and os.environ.get("FAST_SILICON_DISABLE_MOE_QMV_METAL", "0") != "1"
            ):
                return moe_qmv_mixed_switch_glu(
                    x_flat,
                    *(h_gu if h_gu is not None else (None, None, None)),
                    *(c_gu if c_gu is not None else (None, None, None)),
                    *(h_dn if h_dn is not None else (None, None, None)),
                    *(c_dn if c_dn is not None else (None, None, None)),
                    indices,
                    n_hot=self._mixed_n_hot,
                    k_dim=self.hidden_size,
                    interm_dim=self.moe_inter,
                    act="silu",
                )
            fl_m = indices.reshape(-1).astype(mx.uint32)
            ord_m = mx.argsort(fl_m)
            inv_m = mx.argsort(ord_m)
            rhs_m = fl_m[ord_m]
            lhs_m = (ord_m // self.top_k).astype(mx.uint32)
            split = (
                compute_mixed_prefill_split(rhs_m, self._mixed_n_hot)
                if 0 < self._mixed_n_hot < self.num_experts
                else None
            )
            gu_m = gather_qmm_mixed_prefill(
                mx.contiguous(x_flat),
                rhs_m,
                lhs_m,
                hot_tuple=h_gu,
                cold_tuple=c_gu,
                n_hot=self._mixed_n_hot,
                num_experts=self.num_experts,
                n_dim=2 * self.moe_inter,
                split=split,
            )
            gm, um = mx.split(gu_m, 2, axis=-1)
            mid_m = fused_swiglu(gm, um)
            dn_m = gather_qmm_mixed_prefill(
                mid_m,
                rhs_m,
                mx.arange(m_tasks, dtype=mx.uint32),
                hot_tuple=h_dn,
                cold_tuple=c_dn,
                n_hot=self._mixed_n_hot,
                num_experts=self.num_experts,
                n_dim=self.hidden_size,
                split=split,
            )
            return dn_m[inv_m].reshape(n_tok, self.top_k, self.hidden_size)

        qmv_bits = self._can_qmv_metal(x_flat, m_tasks, exact=exact)
        if qmv_bits is not None:
            return moe_qmv_uniform_switch_glu(
                x_flat,
                self.gate_up_w,
                self.gate_up_s,
                self.gate_up_b,
                self.down_w,
                self.down_s,
                self.down_b,
                indices,
                bits=qmv_bits,
                k_dim=self.hidden_size,
                interm_dim=self.moe_inter,
                act="silu",
            )

        # Skip `mx.argsort` for exact verify or small decode batches (`m_tasks < 64`, Row 40).
        if exact or m_tasks < 64:
            x_4d = x_flat[:, None, None, :]
            rhs_u32 = indices.astype(mx.uint32)
            if self.exp_quant:
                gu = mx.gather_qmm(  # guard: allow-lhs-indices, guard: allow-unsorted-qmm
                    x_4d,
                    self.gate_up_w,
                    self.gate_up_s,
                    self.gate_up_b,
                    rhs_indices=rhs_u32,
                    transpose=True,
                    group_size=self.exp_gs,
                    bits=self.exp_bits,
                    sorted_indices=False,
                )
                g, u = mx.split(gu, 2, axis=-1)
                act = fused_swiglu(g, u)
                d = mx.gather_qmm(  # guard: allow-lhs-indices, guard: allow-unsorted-qmm
                    act,
                    self.down_w,
                    self.down_s,
                    self.down_b,
                    rhs_indices=rhs_u32,
                    transpose=True,
                    group_size=self.exp_gs,
                    bits=self.exp_bits,
                    sorted_indices=False,
                )
                return d.squeeze(-2)

            gu_wt = mx.swapaxes(self.gate_up_w, -1, -2)
            dn_wt = mx.swapaxes(self.down_w, -1, -2)
            if mx.default_device() == mx.cpu:
                gu_d = mx.gather_mm(
                    x_4d.astype(mx.float32),  # guard: allow-fp32
                    gu_wt.astype(mx.float32),  # guard: allow-fp32
                    rhs_indices=rhs_u32,
                    sorted_indices=False,
                ).astype(x_flat.dtype)
                g_d, u_d = mx.split(gu_d, 2, axis=-1)
                act_d = fused_swiglu(g_d, u_d)
                d_d = mx.gather_mm(
                    act_d.astype(mx.float32),  # guard: allow-fp32
                    dn_wt.astype(mx.float32),  # guard: allow-fp32
                    rhs_indices=rhs_u32,
                    sorted_indices=False,
                ).astype(x_flat.dtype)
            else:
                gu_d = mx.gather_mm(
                    x_4d,
                    gu_wt,
                    rhs_indices=rhs_u32,
                    sorted_indices=False,
                )
                g_d, u_d = mx.split(gu_d, 2, axis=-1)
                act_d = fused_swiglu(g_d, u_d)
                d_d = mx.gather_mm(
                    act_d,
                    dn_wt,
                    rhs_indices=rhs_u32,
                    sorted_indices=False,
                )
            return d_d.squeeze(-2)

        # Sort expert assignments so `gather_qmm` / `gather_mm` coalesces expert weight tiles (`sorted_indices=True`).
        # Pre-gather `x_sorted` with `lhs_indices=None` so MLX 0.32+ takes the fast `right_sorted_` kernel (`fs-dmog`).
        fl = indices.reshape(-1)
        ord_i = mx.argsort(fl)
        inv_i = mx.argsort(ord_i)
        sorted_exp = fl[ord_i].astype(mx.uint32)
        lhs_idx = (ord_i // self.top_k).astype(mx.uint32)
        x_sorted = mx.take(x_flat, lhs_idx, axis=0)[:, None, :]

        if self.exp_quant:
            gu = mx.gather_qmm(
                x_sorted,
                self.gate_up_w,
                self.gate_up_s,
                self.gate_up_b,
                lhs_indices=None,
                rhs_indices=sorted_exp,
                transpose=True,
                group_size=self.exp_gs,
                bits=self.exp_bits,
                sorted_indices=True,
            )
            g, u = mx.split(gu, 2, axis=-1)
            act = fused_swiglu(g, u)
            d = mx.gather_qmm(
                act,
                self.down_w,
                self.down_s,
                self.down_b,
                lhs_indices=None,
                rhs_indices=sorted_exp,
                transpose=True,
                group_size=self.exp_gs,
                bits=self.exp_bits,
                sorted_indices=True,
            )
            return d[inv_i].reshape(n_tok, self.top_k, self.hidden_size)

        gu_wt = mx.swapaxes(self.gate_up_w, -1, -2)
        dn_wt = mx.swapaxes(self.down_w, -1, -2)
        if mx.default_device() == mx.cpu:
            gu_d = mx.gather_mm(
                x_sorted.astype(mx.float32),  # guard: allow-fp32
                gu_wt.astype(mx.float32),  # guard: allow-fp32
                rhs_indices=sorted_exp,
                sorted_indices=True,
            ).astype(x_flat.dtype)
            g_d, u_d = mx.split(gu_d, 2, axis=-1)
            act_d = fused_swiglu(g_d, u_d)
            d_d = mx.gather_mm(
                act_d.astype(mx.float32),  # guard: allow-fp32
                dn_wt.astype(mx.float32),  # guard: allow-fp32
                rhs_indices=sorted_exp,
                sorted_indices=True,
            ).astype(x_flat.dtype)
        else:
            gu_d = mx.gather_mm(
                x_sorted,
                gu_wt,
                rhs_indices=sorted_exp,
                sorted_indices=True,
            )
            g_d, u_d = mx.split(gu_d, 2, axis=-1)
            act_d = fused_swiglu(g_d, u_d)
            d_d = mx.gather_mm(
                act_d,
                dn_wt,
                rhs_indices=sorted_exp,
                sorted_indices=True,
            )
        return d_d[inv_i].reshape(n_tok, self.top_k, self.hidden_size)

    def _project_router_logits(self, proj: nn.Module, x_2d: mx.array) -> mx.array:
        if self.fp32_router:
            if type(proj) is nn.Linear:
                return moe_gate_logits_fp32(
                    x_2d,
                    proj.weight,
                    bias=getattr(proj, "bias", None),
                )
            if type(proj) is nn.QuantizedLinear:
                w_deq = mx.dequantize(
                    proj.weight,
                    proj.scales,
                    getattr(proj, "biases", None),
                    group_size=proj.group_size,
                    bits=proj.bits,
                    mode=proj.mode,
                    dtype=mx.float32,
                )
                return moe_gate_logits_fp32(
                    x_2d,
                    w_deq,
                    bias=getattr(proj, "bias", None),
                )
        return proj(x_2d).astype(mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        orig_shape = x.shape
        n_tok = int(math.prod(orig_shape[:-1]))
        if n_tok == 0:
            return mx.zeros(orig_shape, dtype=x.dtype)
        x_2d = x.reshape(n_tok, self.hidden_size)

        router_logits = self._project_router_logits(self.gate, x_2d)
        if getattr(self, "_deterministic_dispatch", False):
            # Canonical sorted descending top-k order so tie-breaks and FP32 `sum(axis=1)`
            # accumulation order never depend on `argpartition` implementation details.
            neg_idx = mx.argsort(-router_logits, axis=-1)[:, : self.top_k]
        else:
            neg_idx = mx.argpartition(-router_logits, kth=self.top_k - 1, axis=-1)[:, : self.top_k]
        top_logits = mx.take_along_axis(router_logits, neg_idx, axis=-1)
        scores_f32 = mx.softmax(top_logits, axis=-1, precise=True)

        expert_y = self._run_experts(x_2d, neg_idx.astype(mx.uint32))
        routed = mx.sum(expert_y.astype(mx.float32) * scores_f32[:, :, None], axis=1).astype(x.dtype)

        sh_gate = mx.sigmoid(self._project_router_logits(self.shared_expert_gate, x_2d)).astype(x.dtype)
        shared = sh_gate * self.shared_expert(x_2d)
        return (routed + shared).reshape(orig_shape)


class GatedDeltaLayer(nn.Module):
    """`GatedDeltaNet` (`3/4` of layers) with general spec-bucketing, left-pad invariance, and rollback trace."""

    def __init__(
        self,
        layer_idx: int,
        cfg: Qwen3Config,
        weights: Mapping[str, mx.array],
        *,
        prefix: str | None = None,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        px = prefix or f"model.layers.{layer_idx}.linear_attn"
        self.num_k_heads = int(cfg.linear_num_key_heads)
        self.num_v_heads = int(cfg.linear_num_value_heads)
        self.head_k_dim = int(cfg.linear_key_head_dim)
        self.head_v_dim = int(cfg.linear_value_head_dim)
        self.conv_k = int(cfg.linear_conv_kernel_dim)
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self._inv_scale = self.head_k_dim**-0.5
        self._rms_eps = 1e-6 * (self._inv_scale * self._inv_scale)

        hidden = int(cfg.hidden_size)
        l_qkv = build_linear_from_weights(
            weights, f"{px}.in_proj_qkv", hidden, self.conv_dim,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        l_z = build_linear_from_weights(
            weights, f"{px}.in_proj_z", hidden, self.value_dim,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        l_b = build_linear_from_weights(
            weights, f"{px}.in_proj_b", hidden, self.num_v_heads,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        l_a = build_linear_from_weights(
            weights, f"{px}.in_proj_a", hidden, self.num_v_heads,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        self.in_group = SpecBucketedLinearGroup(
            [("qkv", l_qkv), ("z", l_z), ("b", l_b), ("a", l_a)],
            enable_fusion=enable_fusion,
        )
        self.out_proj = build_linear_from_weights(
            weights, f"{px}.out_proj", self.value_dim, hidden,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        self._out_lora: tuple[mx.array, mx.array, float] | None = None

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_k,
            groups=self.conv_dim,
            padding=0,
        )
        cw = weights[f"{px}.conv1d.weight"].astype(mx.bfloat16)
        # MLX Conv1d expects (out_channels, kernel_size, in_channels // groups) = (conv_dim, conv_k, 1)
        if cw.ndim == 3 and int(cw.shape[1]) == 1 and int(cw.shape[2]) == self.conv_k:
            cw = mx.swapaxes(cw, 1, 2)
        self.conv1d.weight = mx.contiguous(cw)
        self.dt_bias = weights[f"{px}.dt_bias"].astype(mx.float32)
        self.A_log = weights[f"{px}.A_log"].astype(mx.float32)
        self.norm = RMSNormGated(weights[f"{px}.norm.weight"], eps=cfg.rms_norm_eps)
        self.gdn_chunkwise_wy: bool | str = "auto"

    def clear_lora(self) -> None:
        self.in_group.clear_lora()
        self._out_lora = None

    def set_lora(
        self,
        *,
        qkv: tuple[mx.array, mx.array, float] | None = None,
        z: tuple[mx.array, mx.array, float] | None = None,
        b: tuple[mx.array, mx.array, float] | None = None,
        a: tuple[mx.array, mx.array, float] | None = None,
        out: tuple[mx.array, mx.array, float] | None = None,
    ) -> None:
        slices: list[tuple[str, mx.array, mx.array, float]] = []
        for nm, entry in (("qkv", qkv), ("z", z), ("b", b), ("a", a)):
            if entry is not None:
                slices.append((nm, entry[0], entry[1], entry[2]))
        self.in_group.set_lora_slices(slices)
        self._out_lora = _pack_single_lora_entry(out)

    def __call__(
        self,
        x: mx.array,
        cache: DeltaSlotCache | None = None,
        *,
        valid_token_scale: mx.array | None = None,
        valid_lengths: mx.array | None = None,
        exact_order: bool | None = None,
        tree_parent_ids: mx.array | Sequence[int] | np.ndarray | None = None,
    ) -> mx.array:
        b_sz, s_len, _ = x.shape
        eff_exact = _resolve_gdn_exact_order(exact_order)
        if (eff_exact is True) and tree_parent_ids is not None:
            raise ValueError("GatedDeltaLayer tree_parent_ids requires exact_order=False")

        ins = _apply_maybe_exact_group(self.in_group, x)
        qkv = ins["qkv"]
        z = ins["z"].reshape(b_sz, s_len, self.num_v_heads, self.head_v_dim)
        b_gate = ins["b"]
        a_gate = ins["a"]

        if valid_token_scale is not None:
            qkv = qkv * valid_token_scale.astype(qkv.dtype)

        use_tree_wy = (eff_exact is not True) and (
            tree_parent_ids is not None
            or (
                cache is not None
                and cache.verify_strategy == "tree_wy_replay"
                and cache.record_verify_trace
            )
        )

        if use_tree_wy:
            orig_conv = None if cache is None else cache.conv_state
            prev_base = None if cache is None else cache._raw_rec_base()
            ring_buf = None if cache is None else cache._replay_ring
            if orig_conv is None:
                conv_in = mx.pad(qkv, [(0, 0), (self.conv_k - 1, 0), (0, 0)])
            else:
                conv_in = mx.concatenate([orig_conv, qkv], axis=1)
            if tree_parent_ids is not None:
                conv_lin = _apply_tree_depthwise_conv1d(
                    conv_in, self.conv1d.weight, tree_parent_ids, self.conv_k
                )
            else:
                conv_lin = self.conv1d(conv_in)
            conv_out = nn.silu(conv_lin)
            if valid_token_scale is not None:
                conv_out = conv_out * valid_token_scale.astype(conv_out.dtype)

            q_raw, k_raw, v_raw = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
            q = q_raw.reshape(b_sz, s_len, self.num_k_heads, self.head_k_dim)
            k = k_raw.reshape(b_sz, s_len, self.num_k_heads, self.head_k_dim)
            v = v_raw.reshape(b_sz, s_len, self.num_v_heads, self.head_v_dim)

            q, k = normalize_gdn_qk(q, k, self._inv_scale, self._rms_eps)
            g, beta = compute_gdn_gates(self.A_log, a_gate, self.dt_bias, b_gate)

            if valid_token_scale is not None:
                vmask = valid_token_scale
                g = mx.where(vmask > 0, g, mx.ones_like(g))
                beta = mx.where(vmask > 0, beta, mx.zeros_like(beta))

            state_mode = cache.state_mode if cache is not None else "fp32"
            y, v_tilde = gdn_tree_wy_verify(
                q,
                k,
                v,
                g,
                beta,
                prev_base,
                tree_parent_ids,
                state_mode=state_mode,
                exact_order=False,
                ring_buffer=ring_buf,
            )
            if cache is not None and (cache.record_verify_trace or tree_parent_ids is not None):
                cache._verify_trace = None
                cache._tree_wy_pending = (conv_in, orig_conv, k, v_tilde, g, tree_parent_ids)
                cache._verify_trace_exact_order = False
        else:
            prev_rec = None if cache is None else cache._raw_rec_snapshot()
            if cache is None or cache.conv_state is None:
                conv_in = mx.pad(qkv, [(0, 0), (self.conv_k - 1, 0), (0, 0)])
            else:
                conv_in = mx.concatenate([cache.conv_state, qkv], axis=1)

            if cache is not None:
                if valid_lengths is not None:
                    # Gather exact last (conv_k - 1) valid tokens per slot (works for len=0, 1..s_len without branching!)
                    tap_offsets = mx.arange(self.conv_k - 1, dtype=mx.int32)[None, :, None]
                    gather_idx = valid_lengths.astype(mx.int32)[:, None, None] + tap_offsets
                    cache.conv_state = mx.contiguous(mx.take_along_axis(conv_in, gather_idx, axis=1))
                else:
                    cache.conv_state = mx.contiguous(conv_in[:, -(self.conv_k - 1) :, :])

            conv_out = nn.silu(self.conv1d(conv_in))
            if valid_token_scale is not None:
                conv_out = conv_out * valid_token_scale.astype(conv_out.dtype)

            q_raw, k_raw, v_raw = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
            q = q_raw.reshape(b_sz, s_len, self.num_k_heads, self.head_k_dim)
            k = k_raw.reshape(b_sz, s_len, self.num_k_heads, self.head_k_dim)
            v = v_raw.reshape(b_sz, s_len, self.num_v_heads, self.head_v_dim)

            q, k = normalize_gdn_qk(q, k, self._inv_scale, self._rms_eps)
            g, beta = compute_gdn_gates(self.A_log, a_gate, self.dt_bias, b_gate)

            if valid_token_scale is not None:
                vmask = valid_token_scale
                g = mx.where(vmask > 0, g, mx.ones_like(g))
                beta = mx.where(vmask > 0, beta, mx.zeros_like(beta))

            if cache is not None and cache.record_verify_trace:
                cache._verify_trace = (conv_in, q, k, v, g, beta, prev_rec)
                cache._tree_wy_pending = None
                cache._verify_trace_exact_order = bool(eff_exact is True)

            state_mode = cache.state_mode if cache is not None else "fp32"
            ctx_wy = _GDN_CHUNKWISE_WY.get()
            eff_wy_arg = ctx_wy if ctx_wy is not None else getattr(self, "gdn_chunkwise_wy", "auto")
            rec_fn = _run_gdn_recurrence
            rec_kw: dict[str, Any] = {
                "state_mode": state_mode,
                "exact_order": eff_exact,
                "chunkwise_wy": eff_wy_arg,
            }
            layer_i = getattr(self, "layer_idx", None)
            is_masked_or_ragged = (valid_token_scale is not None) or (valid_lengths is not None)
            native_override = False if is_masked_or_ragged else None
            if rec_fn is _ORIG_RUN_GDN_RECURRENCE:
                rec_kw["layer_idx"] = layer_i
                rec_kw["native_any_b"] = native_override
            else:
                rec_params = inspect.signature(rec_fn).parameters
                has_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in rec_params.values()
                )
                if has_varkw or "layer_idx" in rec_params:
                    rec_kw["layer_idx"] = layer_i
                if has_varkw or "native_any_b" in rec_params:
                    rec_kw["native_any_b"] = native_override
            y, new_rec = rec_fn(q, k, v, g, beta, prev_rec, **rec_kw)
            if cache is not None:
                cache._store_rec_output(new_rec)

        normed = self.norm(y, z).reshape(b_sz, s_len, self.value_dim)
        res = _apply_maybe_exact_linear(self.out_proj, normed)
        if self._out_lora is not None:
            la_t, lb_t, sc = self._out_lora
            delta = (mx.matmul(mx.matmul(normed.astype(mx.bfloat16), la_t), lb_t) * sc).astype(res.dtype)
            res = res + delta
        return res


class FullAttentionLayer(nn.Module):
    """Gated `GQA` (`1/4` of layers) with `0.0`-ULP `[Q|Gate]` split, spec-bucketing, and autograd VJP guards."""

    def __init__(
        self,
        layer_idx: int,
        cfg: Qwen3Config,
        weights: Mapping[str, mx.array],
        *,
        norm_add_one: bool,
        use_apple10_force_fused: bool = False,
        prefix: str | None = None,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
    ) -> None:
        super().__init__()
        px = prefix or f"model.layers.{layer_idx}.self_attn"
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.q_dim = self.num_q_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.scale = self.head_dim**-0.5
        self.rot_dims = int(cfg.rot_dims)
        self._use_apple10_force_fused = bool(use_apple10_force_fused)

        hidden = int(cfg.hidden_size)
        has_bias = bool(cfg.attention_bias)
        l_q_interleaved = build_linear_from_weights(
            weights, f"{px}.q_proj", hidden, 2 * self.q_dim, has_bias=has_bias,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        l_q_only, l_gate_only = split_linear_q_proj_to_q_gate(
            l_q_interleaved, self.num_q_heads, self.head_dim
        )
        l_k = build_linear_from_weights(
            weights, f"{px}.k_proj", hidden, self.kv_dim, has_bias=has_bias,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        l_v = build_linear_from_weights(
            weights, f"{px}.v_proj", hidden, self.kv_dim, has_bias=has_bias,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        self.qkvg_group = SpecBucketedLinearGroup(
            [("q", l_q_only), ("k", l_k), ("v", l_v), ("gate", l_gate_only)],
            enable_fusion=enable_fusion,
        )
        self.o_proj = build_linear_from_weights(
            weights, f"{px}.o_proj", self.q_dim, hidden, has_bias=has_bias,
            quantize_bf16_bits=quantize_bf16_bits, quantize_group_size=quantize_group_size,
        )
        self._o_lora: tuple[mx.array, mx.array, float] | None = None

        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        qw = weights[f"{px}.q_norm.weight"].astype(mx.float32)
        self.q_norm.weight = (qw + 1.0 if norm_add_one else qw).astype(mx.bfloat16)

        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        kw = weights[f"{px}.k_norm.weight"].astype(mx.float32)
        self.k_norm.weight = (kw + 1.0 if norm_add_one else kw).astype(mx.bfloat16)

        self.rope = nn.RoPE(self.rot_dims, traditional=False, base=cfg.rope_theta)

    def clear_lora(self) -> None:
        self.qkvg_group.clear_lora()
        self._o_lora = None

    def set_lora(
        self,
        *,
        q: tuple[mx.array, mx.array, float] | None = None,
        k: tuple[mx.array, mx.array, float] | None = None,
        v: tuple[mx.array, mx.array, float] | None = None,
        o: tuple[mx.array, mx.array, float] | None = None,
    ) -> None:
        slices: list[tuple[str, mx.array, mx.array, float]] = []
        if q is not None:
            la, lb, sc = q
            bq, bg = permute_q_proj_rows_to_q_gate(lb, self.num_q_heads, self.head_dim)
            slices.append(("q", la, bq, sc))
            slices.append(("gate", la, bg, sc))
        if k is not None:
            slices.append(("k", k[0], k[1], k[2]))
        if v is not None:
            slices.append(("v", v[0], v[1], v[2]))
        self.qkvg_group.set_lora_slices(slices)
        self._o_lora = _pack_single_lora_entry(o)

    def __call__(
        self,
        x: mx.array,
        cache: GrowingKVCache | None = None,
        *,
        attn_mask: str | mx.array = "causal",
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        valid_lengths: mx.array | None = None,
        stateless_flash_sdpa: bool = False,
    ) -> mx.array:
        b_sz, s_len, _ = x.shape
        parts = _apply_maybe_exact_group(self.qkvg_group, x)
        q = self.q_norm(parts["q"].reshape(b_sz, s_len, self.num_q_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(parts["k"].reshape(b_sz, s_len, self.num_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = parts["v"].reshape(b_sz, s_len, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        gate = parts["gate"]

        use_quarot = bool(cache is not None and getattr(cache, "use_quarot", False))
        need_sketch_raw = bool(use_quarot and cache is not None and getattr(cache, "kv_sketch_k", None) is not None)
        q_sketch_raw: mx.array | None = None
        k_sketch_raw: mx.array | None = None
        if rope_trig is not None:
            cos_a, sin_a = rope_trig
            q = apply_partial_rope_trig(q, cos_a, sin_a, self.rot_dims)
            k = apply_partial_rope_trig(k, cos_a, sin_a, self.rot_dims)
            if use_quarot:
                if need_sketch_raw:
                    q_sketch_raw, k_sketch_raw = q, k
                bank = get_hadamard_bank(self.head_dim)
                qkv = bank.transform(mx.concatenate([q, k, v], axis=1), inverse=False)
                q, k, v = mx.split(qkv, [self.num_q_heads, self.num_q_heads + self.num_kv_heads], axis=1)
        elif cache is not None:
            # Cached inference: fuse [Q, K] into 1 RoPE kernel launch (+ [Q, K, V] single-launch FWHT-64 under QuaRot)
            qk = mx.concatenate([q, k], axis=1)
            qk = self.rope(qk, offset=cache.offset + int(rope_offset_delta))
            if use_quarot:
                if need_sketch_raw:
                    q_sketch_raw, k_sketch_raw = mx.split(qk, [self.num_q_heads], axis=1)
                bank = get_hadamard_bank(self.head_dim)
                qkv = bank.transform(mx.concatenate([qk, v], axis=1), inverse=False)
                q, k, v = mx.split(qkv, [self.num_q_heads, self.num_q_heads + self.num_kv_heads], axis=1)
            else:
                q, k = mx.split(qk, [self.num_q_heads], axis=1)
        else:
            # Training / uncached (`cache is None`): keep Q and K RoPE separate to avoid MLX 0.32.4 B=1 split VJP bug
            q = self.rope(q)
            k = self.rope(k)

        if cache is not None:
            attn_out = cache.attend(
                q,
                k,
                v,
                scale=self.scale,
                mask=attn_mask,
                use_apple10_force_fused=self._use_apple10_force_fused,
                allow_kv_sketch=(rope_trig is None and int(rope_offset_delta) == 0),
                q_sketch=q_sketch_raw,
                k_sketch=k_sketch_raw,
                valid_lengths=valid_lengths,
            )
            if use_quarot:
                # CRITICAL ALGEBRAIC INVARIANT: invert V FWHT-64 BEFORE elementwise `fused_sigmoid_attn_gate`!
                attn_out = get_hadamard_bank(self.head_dim).transform(attn_out, inverse=True)
        else:
            if stateless_flash_sdpa:
                # Stateless single-pass inference (`fs-qybv`): bypass O(S^2) safe_training_sdpa
                # with Apple10 D=256 force_fused parity strictly on GPU BF16/FP16 two-regime calls.
                eff_mask: str | mx.array | None = None if (attn_mask == "causal" and s_len <= 1) else attn_mask
                use_ff = should_use_apple10_force_fused_sdpa(self._use_apple10_force_fused, q, k)
                if use_ff:
                    attn_out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=self.scale, mask=eff_mask, force_fused=True
                    )
                else:
                    attn_out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=self.scale, mask=eff_mask
                    )
            elif self.head_dim >= 256:
                # Training / uncached path: bypass Apple10 D=256 SDPA VJP NaNs when head_dim >= 256
                attn_out = safe_training_sdpa(q, k, v, scale=self.scale, mask=attn_mask)
            else:
                attn_out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=self.scale, mask=attn_mask
                )

        attn_flat = attn_out.transpose(0, 2, 1, 3).reshape(b_sz, s_len, self.q_dim)
        gated = fused_sigmoid_attn_gate(attn_flat, gate)
        res = _apply_maybe_exact_linear(self.o_proj, gated)
        if self._o_lora is not None:
            la_t, lb_t, sc = self._o_lora
            delta = (mx.matmul(mx.matmul(gated.astype(mx.bfloat16), la_t), lb_t) * sc).astype(res.dtype)
            res = res + delta
        return res


class Qwen3DecoderBlock(nn.Module):
    """Single hybrid decoder block (`linear_attention` or `full_attention` + `SwiGLUMLP` or `SparseMoeBlock`)."""

    def __init__(
        self,
        layer_idx: int,
        cfg: Qwen3Config,
        weights: Mapping[str, mx.array],
        *,
        norm_add_one: bool,
        use_apple10_force_fused: bool = False,
        layer_prefix: str | None = None,
        force_full_attention: bool = False,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
        fp32_router: bool = True,
    ) -> None:
        super().__init__()
        px = layer_prefix or f"model.layers.{layer_idx}"
        self.layer_type = "full_attention" if force_full_attention else cfg.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        self.fp32_router = bool(fp32_router)

        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        iw = weights[f"{px}.input_layernorm.weight"].astype(mx.float32)
        self.input_layernorm.weight = (iw + 1.0 if norm_add_one else iw).astype(mx.bfloat16)

        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        pw = weights[f"{px}.post_attention_layernorm.weight"].astype(mx.float32)
        self.post_attention_layernorm.weight = (pw + 1.0 if norm_add_one else pw).astype(mx.bfloat16)

        if self.is_linear:
            self.linear_attn = GatedDeltaLayer(
                layer_idx,
                cfg,
                weights,
                prefix=f"{px}.linear_attn",
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
            )
        else:
            self.self_attn = FullAttentionLayer(
                layer_idx,
                cfg,
                weights,
                norm_add_one=norm_add_one,
                use_apple10_force_fused=use_apple10_force_fused,
                prefix=f"{px}.self_attn",
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
            )

        if cfg.is_moe:
            self.mlp: nn.Module = SparseMoeBlock(
                cfg,
                weights,
                f"{px}.mlp",
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
                fp32_router=fp32_router,
            )
        else:
            self.mlp = SwiGLUMLP(
                cfg.hidden_size,
                cfg.intermediate_size,
                weights,
                f"{px}.mlp",
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
            )

    def __call__(
        self,
        x: mx.array,
        cache: DeltaSlotCache | GrowingKVCache | None = None,
        *,
        valid_token_scale: mx.array | None = None,
        valid_lengths: mx.array | None = None,
        attn_mask: str | mx.array = "causal",
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        exact_order: bool | None = None,
        stateless_flash_sdpa: bool = False,
    ) -> mx.array:
        if self.is_linear:
            h = x + self.linear_attn(
                self.input_layernorm(x),
                cache,  # type: ignore[arg-type]
                valid_token_scale=valid_token_scale,
                valid_lengths=valid_lengths,
                exact_order=exact_order,
            )
        else:
            h = x + self.self_attn(
                self.input_layernorm(x),
                cache,  # type: ignore[arg-type]
                attn_mask=attn_mask,
                rope_trig=rope_trig,
                rope_offset_delta=rope_offset_delta,
                valid_lengths=valid_lengths,
                stateless_flash_sdpa=stateless_flash_sdpa,
            )
        return h + self.mlp(self.post_attention_layernorm(h))


class PermutedTiedEmbedding(nn.Module):
    """Zero-extra-RAM row-permuted tied embedding/lm_head supporting full or leading-slice projection."""

    def __init__(
        self,
        orig_emb: nn.Embedding | nn.QuantizedEmbedding,
        perm_to_old: np.ndarray,
        leading_k: int,
    ) -> None:
        super().__init__()
        perm = np.asarray(perm_to_old, dtype=np.int32)
        vocab_sz = int(orig_emb.weight.shape[0])
        if perm.ndim != 1 or perm.size != vocab_sz:
            raise ValueError(f"Expected 1D permutation of length {vocab_sz}, got {perm.shape}")
        if not (0 < int(leading_k) <= vocab_sz):
            raise ValueError(f"leading_k={leading_k} out of bounds for vocab_size={vocab_sz}")

        self.full_vocab = vocab_sz
        self.leading_k = int(leading_k)
        self.perm_to_old = perm
        old_to_perm = np.empty(vocab_sz, dtype=np.int32)
        old_to_perm[perm] = np.arange(vocab_sz, dtype=np.int32)
        self.old_to_perm = old_to_perm
        self.old_to_perm_mx = mx.array(old_to_perm, dtype=mx.int32)
        self.use_leading_slice: bool = False
        self.has_lead_override: bool = False

        perm_mx = mx.array(perm, dtype=mx.int32)
        self.is_quantized = isinstance(orig_emb, nn.QuantizedEmbedding)
        self.weight = mx.contiguous(mx.take(orig_emb.weight, perm_mx, axis=0))
        self.w_lead = self.weight[: self.leading_k]
        if self.is_quantized:
            self.dims = int(orig_emb.dims)
            self.group_size = int(orig_emb.group_size)
            self.bits = int(orig_emb.bits)
            self.mode = orig_emb.mode
            self.scales = mx.contiguous(mx.take(orig_emb.scales, perm_mx, axis=0))
            self.s_lead = self.scales[: self.leading_k]
            orig_biases = getattr(orig_emb, "biases", None)
            self.biases = mx.contiguous(mx.take(orig_biases, perm_mx, axis=0)) if orig_biases is not None else None
            self.b_lead = self.biases[: self.leading_k] if self.biases is not None else None
            mx.eval(self.weight, self.scales, self.old_to_perm_mx)
            if self.biases is not None:
                mx.eval(self.biases)
        else:
            self.dims = int(orig_emb.weight.shape[1])
            mx.eval(self.weight, self.old_to_perm_mx)

    def __call__(self, indices: mx.array) -> mx.array:
        mapped = mx.take(self.old_to_perm_mx, indices, axis=0)
        if self.is_quantized:
            return mx.dequantize(
                mx.take(self.weight, mapped, axis=0),
                mx.take(self.scales, mapped, axis=0),
                mx.take(self.biases, mapped, axis=0) if self.biases is not None else None,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
                dtype=mx.bfloat16,
            )
        return mx.take(self.weight, mapped, axis=0)

    def attach_lead_override(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array,
        *,
        bits: int,
        group_size: int,
        mode: str = "affine",
    ) -> None:
        """Attach a separately quantized copy of the leading-slice rows, used only by the slice projection.

        Token lookup and the full-vocab fallback projection keep the base tensors, so the engine's
        margin / raw-byte verification re-scores suspect steps at the base precision.
        """
        if int(weight.shape[0]) != self.leading_k or int(scales.shape[0]) != self.leading_k:
            raise ValueError(
                f"Lead override rows {int(weight.shape[0])}/{int(scales.shape[0])} != leading_k={self.leading_k}"
            )
        if int(weight.shape[-1]) * 32 != self.dims * int(bits):
            raise ValueError(
                f"Lead override packed width {int(weight.shape[-1])} inconsistent with dims={self.dims}, bits={bits}"
            )
        self.lw = weight
        self.ls = scales
        self.lb = biases
        self.lead_bits = int(bits)
        self.lead_group_size = int(group_size)
        self.lead_mode = str(mode)
        self.has_lead_override = True
        mx.eval(self.lw, self.ls, self.lb)

    def as_linear(self, x: mx.array, *, full_vocab: bool = False) -> mx.array:
        use_slice = self.use_leading_slice and not full_vocab
        if use_slice and self.has_lead_override:
            return mx.quantized_matmul(
                x,
                self.lw,
                scales=self.ls,
                biases=self.lb,
                transpose=True,
                group_size=self.lead_group_size,
                bits=self.lead_bits,
                mode=self.lead_mode,
            )
        if self.is_quantized:
            return mx.quantized_matmul(
                x,
                self.w_lead if use_slice else self.weight,
                scales=self.s_lead if use_slice else self.scales,
                biases=self.b_lead if use_slice else self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        w = self.w_lead if use_slice else self.weight
        return mx.matmul(x, w.T)


def _project_cold_lm_head(cold: ColdLMHead, h: mx.array) -> mx.array:
    """Project `h` (*lead, D) through disk-backed `ColdLMHead` in bounded tiles (`wired_bytes=0`)."""
    orig_shape = tuple(int(d) for d in h.shape)
    h_bf16 = h.astype(mx.bfloat16)
    h_2d = h_bf16.reshape(-1, orig_shape[-1])
    n_rows = int(h_2d.shape[0])
    if n_rows == 0:
        return mx.zeros((*orig_shape[:-1], cold.size), dtype=mx.bfloat16)
    tiles: list[mx.array] = []
    for start in range(0, cold.size, _COLD_LM_HEAD_TILE_ROWS):
        tile = cold.rows(slice(start, start + _COLD_LM_HEAD_TILE_ROWS))
        if tile.spec is not None:
            if tile.scales is not None and tile.scales.dtype != mx.bfloat16:
                tile.scales = tile.scales.astype(mx.bfloat16)
            if tile.biases is not None and tile.biases.dtype != mx.bfloat16:
                tile.biases = tile.biases.astype(mx.bfloat16)
        elif tile.weight.dtype != mx.bfloat16:
            tile.weight = tile.weight.astype(mx.bfloat16)
        if tile.bias is not None and tile.bias.dtype != mx.bfloat16:
            tile.bias = tile.bias.astype(mx.bfloat16)
        if n_rows == 1:
            y = tile.exact_row(h_2d[0]).reshape(1, -1)
        elif _EXACT_VERIFY_MODE.get() and n_rows <= 16:
            y = mx.concatenate([tile.exact_row(h_2d[r]).reshape(1, -1) for r in range(n_rows)], axis=0)
        else:
            y = tile(h_2d)
        mx.eval(y)  # guard: allow-eval
        tiles.append(y)
    return mx.concatenate(tiles, axis=-1).reshape(*orig_shape[:-1], cold.size)


def _try_open_cold_lm_head(
    lm_head_sources: Mapping[str, tuple[str, str]],
    *,
    hidden: int,
    vocab_sz: int,
    raw_cfg: Mapping[str, Any],
) -> ColdLMHead | None:
    """Open a zero-wired-RAM `ColdLMHead` from safetensor shard headers if format is supported."""
    if "weight" not in lm_head_sources:
        return None
    q_cfg = raw_cfg.get("quantization")
    q_mode = str(q_cfg.get("mode", "affine")) if isinstance(q_cfg, Mapping) else "affine"
    if "scales" in lm_head_sources and q_mode != "affine":
        return None
    cold: ColdLMHead | None = None
    try:
        cold = ColdLMHead(lm_head_sources, vocab_sz, spec=None)
        w_t = cold._tensors["weight"]
        if len(w_t.shape) != 2 or int(w_t.shape[0]) < vocab_sz:
            cold.close()
            return None
        if "scales" in cold._tensors:
            sc_t = cold._tensors["scales"]
            if (
                len(sc_t.shape) != 2
                or int(sc_t.shape[0]) < vocab_sz
                or int(sc_t.shape[1]) <= 0
                or hidden % int(sc_t.shape[1]) != 0
                or (int(w_t.shape[1]) * 32) % hidden != 0
            ):
                cold.close()
                return None
            gs = hidden // int(sc_t.shape[1])
            bits = (int(w_t.shape[1]) * 32) // hidden
            cold.spec = {"group_size": gs, "bits": bits, "mode": q_mode}
        elif int(w_t.shape[1]) != hidden:
            cold.close()
            return None
        return cold
    except (ValueError, KeyError, OSError):
        if cold is not None:
            cold.close()
        return None


class FastQwen3Model(nn.Module):
    """Self-contained MLX `Qwen3.5` / `Qwen3.6` causal LM with header-filtered shard loading & `lora_accel`."""

    def __init__(
        self,
        cfg: Qwen3Config,
        weights: Mapping[str, mx.array],
        *,
        norm_add_one: bool = False,
        vocab_remap: QwenVocabRemapper | None = None,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
        model_dir: Path | None = None,
        cold_lm_head: ColdLMHead | None = None,
        enable_mpp_linear: bool | None = None,
        mpp_w8a8: bool | None = None,
        apple10_nax: bool | None = None,
        fp32_router: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.model_dir = model_dir
        self.norm_add_one = bool(norm_add_one)
        self.enable_fusion = bool(enable_fusion)
        self.fp32_router = bool(fp32_router)
        self.vocab_remap = vocab_remap
        self.use_apple10_force_fused = detect_apple10_d256_force_fused()

        hidden = int(cfg.hidden_size)
        vocab_sz = int(cfg.vocab_size)
        emb_sc = weights.get("model.embed_tokens.scales")
        if emb_sc is not None:
            wq = weights["model.embed_tokens.weight"]
            gs = hidden // int(emb_sc.shape[-1])
            bits = (int(wq.shape[-1]) * 32) // hidden
            self.embed_tokens: Any = nn.QuantizedEmbedding(vocab_sz, hidden, group_size=gs, bits=bits)
            self.embed_tokens.weight = wq
            self.embed_tokens.scales = emb_sc.astype(mx.bfloat16)
            if "model.embed_tokens.biases" in weights:
                self.embed_tokens.biases = weights["model.embed_tokens.biases"].astype(mx.bfloat16)
        elif quantize_bf16_bits is not None and hidden % quantize_group_size == 0:
            eb_bits = max(8, int(quantize_bf16_bits))
            wq, sc_e, bi_e = mx.quantize(
                weights["model.embed_tokens.weight"].astype(mx.bfloat16),
                group_size=quantize_group_size,
                bits=eb_bits,
            )
            self.embed_tokens = nn.QuantizedEmbedding(vocab_sz, hidden, group_size=quantize_group_size, bits=eb_bits)
            self.embed_tokens.weight = wq
            self.embed_tokens.scales = sc_e
            self.embed_tokens.biases = bi_e
        else:
            self.embed_tokens = nn.Embedding(vocab_sz, hidden)
            self.embed_tokens.weight = weights["model.embed_tokens.weight"].astype(mx.bfloat16)

        self.layers = [
            Qwen3DecoderBlock(
                i,
                cfg,
                weights,
                norm_add_one=norm_add_one,
                use_apple10_force_fused=self.use_apple10_force_fused,
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
                fp32_router=fp32_router,
            )
            for i in range(cfg.num_hidden_layers)
        ]

        self.norm = nn.RMSNorm(hidden, eps=cfg.rms_norm_eps)
        nw = weights["model.norm.weight"].astype(mx.float32)
        self.norm.weight = (nw + 1.0 if norm_add_one else nw).astype(mx.bfloat16)
        self._gdn_chunkwise_wy: bool | str = "auto"

        self._cold_lm_head: nn.Module | ColdLMHead | None = None
        if (
            not cfg.tie_word_embeddings
            and cold_lm_head is not None
            and vocab_remap is not None
            and vocab_remap.vocab_size < vocab_sz
        ):
            self._cold_lm_head = cold_lm_head
            sub_rows = cold_lm_head.rows(vocab_remap.new_to_old)
            if sub_rows.spec is not None:
                sub = nn.QuantizedLinear(
                    hidden,
                    vocab_remap.vocab_size,
                    bias=False,
                    group_size=int(sub_rows.spec["group_size"]),
                    bits=int(sub_rows.spec["bits"]),
                    mode=str(sub_rows.spec.get("mode", "affine")),
                )
                sub.weight = sub_rows.weight
                if sub_rows.scales is not None:
                    sub.scales = sub_rows.scales.astype(mx.bfloat16)
                if sub_rows.biases is not None:
                    sub.biases = sub_rows.biases.astype(mx.bfloat16)
                self.lm_head: Any = sub
            else:
                sub_d = nn.Linear(hidden, vocab_remap.vocab_size, bias=False)
                sub_d.weight = sub_rows.weight.astype(mx.bfloat16)
                self.lm_head = sub_d
        elif not cfg.tie_word_embeddings and "lm_head.weight" in weights:
            lm_bits = max(8, int(quantize_bf16_bits)) if quantize_bf16_bits is not None else None
            full_head = build_linear_from_weights(
                weights, "lm_head", hidden, vocab_sz,
                quantize_bf16_bits=lm_bits, quantize_group_size=quantize_group_size,
            )
            if vocab_remap is not None and vocab_remap.vocab_size < vocab_sz:
                self._cold_lm_head = full_head
                idx_arr = mx.array(vocab_remap.new_to_old, dtype=mx.int32)
                if isinstance(full_head, nn.QuantizedLinear):
                    sub = nn.QuantizedLinear(
                        hidden, vocab_remap.vocab_size, bias=False,
                        group_size=full_head.group_size, bits=full_head.bits,
                    )
                    sub.weight = mx.take(full_head.weight, idx_arr, axis=0)
                    sub.scales = mx.take(full_head.scales, idx_arr, axis=0)
                    if getattr(full_head, "biases", None) is not None:
                        sub.biases = mx.take(full_head.biases, idx_arr, axis=0)
                    self.lm_head = sub
                else:
                    sub_d = nn.Linear(hidden, vocab_remap.vocab_size, bias=False)
                    sub_d.weight = mx.take(full_head.weight, idx_arr, axis=0)
                    self.lm_head = sub_d
            else:
                self.lm_head = full_head
        elif vocab_remap is not None and vocab_remap.vocab_size < vocab_sz:
            # Slice tied `embed_tokens` rows so `--vocab-out` accelerates tied 0.8B/2B/4B checkpoints too.
            idx_arr = mx.array(vocab_remap.new_to_old, dtype=mx.int32)
            if isinstance(self.embed_tokens, nn.QuantizedEmbedding):
                sub = nn.QuantizedLinear(
                    hidden, vocab_remap.vocab_size, bias=False,
                    group_size=self.embed_tokens.group_size, bits=self.embed_tokens.bits,
                )
                sub.weight = mx.take(self.embed_tokens.weight, idx_arr, axis=0)
                sub.scales = mx.take(self.embed_tokens.scales, idx_arr, axis=0)
                if getattr(self.embed_tokens, "biases", None) is not None:
                    sub.biases = mx.take(self.embed_tokens.biases, idx_arr, axis=0)
                self.lm_head = sub
            else:
                sub_d = nn.Linear(hidden, vocab_remap.vocab_size, bias=False)
                sub_d.weight = mx.take(self.embed_tokens.weight, idx_arr, axis=0)
                self.lm_head = sub_d
        else:
            self.lm_head = None

        rot = cfg.rot_dims
        self._inv_freq = mx.array(
            [1.0 / (cfg.rope_theta ** (float(i) / float(rot))) for i in range(0, rot, 2)],
            dtype=mx.float32,
        )
        self._mpp_state = install_qwen_mpp_linears(
            self,
            enabled=enable_mpp_linear,
            allow_w8a8=mpp_w8a8,
            apple10_nax=apple10_nax,
        )
        self._l5_dir: Path | None = None
        self._l5_backend: str | None = None
        self._l5_load_stats: dict[str, Any] | None = None
        self._xort_dir: Path | None = None
        self._xort_load_stats: dict[str, Any] | None = None
        self._deterministic_dispatch: bool = False

    def set_deterministic_dispatch(self, enabled: bool = True) -> None:
        """Pin single-backend MoE expert dispatch and FP32 routing across all layers."""
        flag = bool(enabled)
        self._deterministic_dispatch = flag
        if flag:
            if not hasattr(self, "_orig_fp32_router"):
                self._orig_fp32_router = bool(getattr(self, "fp32_router", True))
            self.fp32_router = True
        elif hasattr(self, "_orig_fp32_router"):
            self.fp32_router = bool(self._orig_fp32_router)
        for layer in getattr(self, "layers", ()):
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                setattr(mlp, "_deterministic_dispatch", flag)
                if hasattr(mlp, "fp32_router"):
                    if flag:
                        if not hasattr(mlp, "_orig_fp32_router"):
                            mlp._orig_fp32_router = bool(mlp.fp32_router)
                        mlp.fp32_router = True
                    elif hasattr(mlp, "_orig_fp32_router"):
                        mlp.fp32_router = bool(mlp._orig_fp32_router)

    def clear_mpp_packed_weights(self) -> int:
        """Release cached Apple10 NAX packed weight buffers under memory pressure."""
        st = getattr(self, "_mpp_state", None)
        return int(st.clear()) if st is not None else 0

    def close(self) -> None:
        """Release packed MPP caches and close any disk-backed cold LM head handles."""
        try:
            self.clear_mpp_packed_weights()
        finally:
            cold = getattr(self, "_cold_lm_head", None)
            if cold is not None:
                close_cold = getattr(cold, "close", None)
                if callable(close_cold):
                    close_cold()
                    self._cold_lm_head = None

    def __del__(self) -> None:
        try:
            cold = getattr(self, "_cold_lm_head", None)
            if cold is not None:
                close_cold = getattr(cold, "close", None)
                if callable(close_cold):
                    close_cold()
        except Exception:
            pass

    def set_gdn_chunkwise_wy(self, mode: bool | str = "auto") -> None:
        """Set Chunkwise WY GDN prefill mode (`'auto'`, `'on'`, `'off'`, or bool) on all linear layers."""
        norm_mode = normalize_gdn_chunkwise_wy_mode(mode)
        self._gdn_chunkwise_wy = norm_mode
        for layer in self.layers:
            if layer.is_linear:
                layer.linear_attn.gdn_chunkwise_wy = norm_mode

    def mpp_linear_stats(self) -> dict[str, Any]:
        """Return Apple10 NAX prefill MPP activation & lazy-pack telemetry."""
        st = getattr(self, "_mpp_state", None)
        if st is None:
            return {"enabled": False, "packed_modules": 0, "packed_bytes": 0}
        return {
            "enabled": bool(st.enabled),
            "allow_w8a8": bool(st.allow_w8a8),
            "packed_modules": len(st.packed_weights),
            "packed_bytes": int(st.packed_bytes),
            "max_pack_bytes": int(st.max_pack_bytes),
            "w4_calls": int(st.w4_calls),
            "w8_calls": int(st.w8_calls),
            "shared_quant_calls": int(st.shared_quant_calls),
            "budget_skips": int(st.budget_skips),
        }

    @property
    def vocab_n(self) -> int:
        if self.lm_head is not None:
            return int(self.lm_head.weight.shape[0])
        return int(self.cfg.vocab_size)

    def _kv_sketch_rope_profile(self) -> RoPEProfile:
        head_dim = int(self.cfg.head_dim)
        rope_dims = max(2, min(head_dim, int(self.cfg.rot_dims)))
        if rope_dims % 2 != 0:
            rope_dims -= 1
        theta = float(self.cfg.rope_theta)
        if head_dim == 256 and rope_dims == 64 and theta == 10_000_000.0:
            return ROPE_QWEN35_D256
        return RoPEProfile(
            name=f"qwen3_d{head_dim}_r{rope_dims}",
            head_dim=head_dim,
            rope_dims=rope_dims,
            theta=theta,
        )

    def make_cache(
        self,
        *,
        kv_step: int = 256,
        kv_i8: bool | str = False,
        gdn_state_mode: str | None = "auto",
        batch_size: int = 1,
        kv_sketch_k: int | None = None,
        kv_sketch_min_len: int = 16384,
        kv_sketch_n_sinks: int = 16,
        kv_sketch_n_local: int = 128,
        kv_bf16_window: bool | None = None,
        verify_strategy: str = "exact_replay",
        replay_window: int | None = None,
        sparse_pool: SparseKvPagePool | None = None,
        sparse_capacity: int | None = None,
    ) -> list[DeltaSlotCache | GrowingKVCache]:
        if (sparse_pool is None) != (sparse_capacity is None):
            raise ValueError("Pass sparse_pool and sparse_capacity together")
        resolved_gdn = resolve_gdn_state_mode(
            gdn_state_mode,
            batch_size=int(batch_size),
            head_k_dim=int(self.cfg.linear_key_head_dim),
        )
        _, eff_replay_w = resolve_replay_ssm_policy(
            b_slots=int(batch_size),
            has_rollback=(str(verify_strategy) == "tree_wy_replay"),
            window_size=replay_window,
        )
        eff_sketch_k = kv_sketch_k if int(batch_size) == 1 else None
        sketch_profile = self._kv_sketch_rope_profile() if eff_sketch_k is not None else ROPE_QWEN35_D256
        eff_bf16_window = (
            (normalize_kv_mode(kv_i8) == "q4_quarot" and eff_sketch_k is None)
            if kv_bf16_window is None
            else (bool(kv_bf16_window) and eff_sketch_k is None)
        )
        caches: list[DeltaSlotCache | GrowingKVCache] = []
        try:
            for layer_idx, layer in enumerate(self.layers):
                if layer.is_linear:
                    caches.append(
                        DeltaSlotCache(
                            state_mode=gdn_layer_state_mode(resolved_gdn, layer_idx),
                            verify_strategy=verify_strategy,
                            replay_window=eff_replay_w,
                        )
                    )
                else:
                    caches.append(
                        GrowingKVCache(
                            step=kv_step,
                            kv_i8=kv_i8,
                            kv_sketch_k=eff_sketch_k,
                            kv_sketch_min_len=kv_sketch_min_len,
                            kv_sketch_n_sinks=kv_sketch_n_sinks,
                            kv_sketch_n_local=kv_sketch_n_local,
                            kv_sketch_profile=sketch_profile,
                            kv_bf16_window=eff_bf16_window,
                            sparse_pool=sparse_pool,
                            sparse_capacity=sparse_capacity,
                        )
                    )
        except BaseException:
            close_hybrid_cache(caches)
            raise
        return caches

    def precompute_rope_trig(self, pos_2d: mx.array) -> tuple[mx.array, mx.array]:
        if mx.issubdtype(pos_2d.dtype, mx.integer):
            from fast_shared.rope_q064 import (
                build_rope_q064_table,
                build_standard_inv_freq_f64,
                rope_q064_cos_sin,
            )

            cur_inv = getattr(self, "_inv_freq", None)
            w_u32 = getattr(self, "_rope_w_u32", None)
            cached_inv_ref = getattr(self, "_rope_w_u32_inv_freq_ref", None)
            if w_u32 is None or cur_inv is not cached_inv_ref:
                cfg = getattr(self, "cfg", None)
                if (
                    cfg is not None
                    and getattr(cfg, "rot_dims", None) is not None
                    and getattr(cfg, "rope_theta", None) is not None
                ):
                    cfg_inv_f64 = build_standard_inv_freq_f64(int(cfg.rot_dims), float(cfg.rope_theta))
                    if cur_inv is None or (
                        tuple(cur_inv.shape) == cfg_inv_f64.shape
                        and np.allclose(
                            np.asarray(cur_inv, dtype=np.float32),
                            cfg_inv_f64.astype(np.float32),
                            rtol=1e-6,
                            atol=1e-12,
                        )
                    ):
                        inv_f64 = cfg_inv_f64
                    else:
                        inv_f64 = np.asarray(cur_inv, dtype=np.float64)
                elif cur_inv is not None:
                    inv_f64 = np.asarray(cur_inv, dtype=np.float64)
                else:
                    raise ValueError(
                        "precompute_rope_trig requires `_inv_freq` or `cfg` with `rot_dims` and `rope_theta`"
                    )
                _, w_u32_np = build_rope_q064_table(inv_f64, exact_decimal=True)
                w_u32 = mx.array(w_u32_np, dtype=mx.uint32)
                self._rope_w_u32 = w_u32
                self._rope_w_u32_inv_freq_ref = cur_inv
            cos_a, sin_a = rope_q064_cos_sin(pos_2d, w_u32, out_dtype=mx.bfloat16)
            return cos_a[:, None, :, :], sin_a[:, None, :, :]
        angles = (pos_2d.astype(mx.float32)[:, None, :, None]) * self._inv_freq[None, None, None, :]
        return mx.cos(angles).astype(mx.bfloat16), mx.sin(angles).astype(mx.bfloat16)

    def forward_hidden(
        self,
        input_ids: mx.array | None = None,
        cache: Sequence[DeltaSlotCache | GrowingKVCache] | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        valid_token_scale: mx.array | None = None,
        valid_lengths: mx.array | None = None,
        attn_mask: str | mx.array = "causal",
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        exact_order: bool | None = None,
        keep_from_col: int = 0,
    ) -> mx.array:
        if isinstance(keep_from_col, bool) or not isinstance(keep_from_col, (int, np.integer)):
            raise ValueError(f"keep_from_col must be an integer >= 0, got {keep_from_col!r}")
        kfc = int(keep_from_col)
        if kfc < 0:
            raise ValueError(f"keep_from_col must be >= 0, got {kfc}")
        if inputs_embeds is not None:
            if kfc > 0:
                if len(inputs_embeds.shape) != 3:
                    raise ValueError(
                        f"Expected 3D inputs_embeds [B, S, D], got shape {tuple(int(d) for d in inputs_embeds.shape)}"
                    )
                s_len = int(inputs_embeds.shape[1])
                if kfc >= s_len:
                    raise ValueError(f"Expected 0 <= keep_from_col < seq_len ({s_len}), got {kfc}")
            h = inputs_embeds
        elif input_ids is not None:
            if kfc > 0:
                if len(input_ids.shape) != 2:
                    raise ValueError(
                        f"Expected 2D input_ids [B, S], got shape {tuple(int(d) for d in input_ids.shape)}"
                    )
                s_len = int(input_ids.shape[1])
                if kfc >= s_len:
                    raise ValueError(f"Expected 0 <= keep_from_col < seq_len ({s_len}), got {kfc}")
            h = self.embed_tokens(input_ids)
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided")
        if cache is None:
            for layer in self.layers:
                h = layer(
                    h,
                    None,
                    valid_token_scale=valid_token_scale,
                    valid_lengths=valid_lengths,
                    attn_mask=attn_mask,
                    rope_trig=rope_trig,
                    rope_offset_delta=rope_offset_delta,
                    exact_order=exact_order,
                )
        else:
            for layer, c in zip(self.layers, cache):
                h = layer(
                    h,
                    c,
                    valid_token_scale=valid_token_scale,
                    valid_lengths=valid_lengths,
                    attn_mask=attn_mask,
                    rope_trig=rope_trig,
                    rope_offset_delta=rope_offset_delta,
                    exact_order=exact_order,
                )
        if kfc > 0:
            h = h[:, kfc:, :]
        return self.norm(h)

    def forward_hidden_stateless_rk3(
        self,
        input_ids: mx.array | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        start_layer: int = 12,
        end_layer: int = 15,
        k_steps: int = 3,
        beta: float = 0.0,
        keep_from_col: int = 0,
        exact_order: bool = False,
    ) -> mx.array:
        """Stateless FlashSDPA forward pass with RK3 ODE-damped looping across ``start_layer..end_layer``.

        Implements the audited ``fs-6p4x`` / ``fs-qybv`` hook (default ``L12..L15, K=3, beta=0.0``):
        runs every decoder block with ``cache=None``, native FP32 GDN recurrence (``exact_order=False``),
        and direct ``mx.fast.scaled_dot_product_attention`` (bypassing ``safe_training_sdpa`` with
        Apple10 ``D=256`` ``force_fused`` parity) on FullAttention layers.
        """
        n_layers = len(self.layers)
        if (
            isinstance(start_layer, bool)
            or isinstance(end_layer, bool)
            or not isinstance(start_layer, (int, np.integer))
            or not isinstance(end_layer, (int, np.integer))
        ):
            raise ValueError("start_layer and end_layer must be integers")
        s_l = int(start_layer)
        e_l = int(end_layer)
        if not (0 <= s_l <= e_l < n_layers):
            raise ValueError(
                f"Expected 0 <= start_layer ({s_l}) <= end_layer ({e_l}) < num_layers ({n_layers})"
            )
        if isinstance(k_steps, bool) or not isinstance(k_steps, (int, np.integer)) or int(k_steps) < 1:
            raise ValueError(f"k_steps must be an integer >= 1, got {k_steps!r}")
        k_int = int(k_steps)
        if isinstance(beta, bool):
            raise ValueError(f"beta must be a finite float in [0.0, 1.0], got {beta!r}")
        try:
            beta_f = float(beta)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"beta must be a finite float in [0.0, 1.0], got {beta!r}") from exc
        if not math.isfinite(beta_f) or beta_f < 0.0 or beta_f > 1.0:
            raise ValueError(f"beta must be a finite float in [0.0, 1.0], got {beta!r}")
        if isinstance(keep_from_col, bool) or not isinstance(keep_from_col, (int, np.integer)):
            raise ValueError(f"keep_from_col must be an integer >= 0, got {keep_from_col!r}")
        kfc = int(keep_from_col)
        if kfc < 0:
            raise ValueError(f"keep_from_col must be >= 0, got {kfc}")

        if inputs_embeds is not None:
            if inputs_embeds.ndim != 3:
                raise ValueError(
                    f"Expected 3D inputs_embeds [B, S, D], got shape {tuple(int(d) for d in inputs_embeds.shape)}"
                )
            s_len_in = int(inputs_embeds.shape[1])
            if s_len_in < 1:
                raise ValueError("input sequence must be non-empty (seq_len >= 1)")
            if kfc >= s_len_in:
                raise ValueError(f"Expected 0 <= keep_from_col < seq_len ({s_len_in}), got {kfc}")
            h = inputs_embeds
        elif input_ids is not None:
            if input_ids.ndim != 2:
                raise ValueError(
                    f"Expected 2D input_ids [B, S], got shape {tuple(int(d) for d in input_ids.shape)}"
                )
            s_len_in = int(input_ids.shape[1])
            if s_len_in < 1:
                raise ValueError("input sequence must be non-empty (seq_len >= 1)")
            if kfc >= s_len_in:
                raise ValueError(f"Expected 0 <= keep_from_col < seq_len ({s_len_in}), got {kfc}")
            h = self.embed_tokens(input_ids)
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided")

        def _run_window(cur: mx.array) -> mx.array:
            for li in range(s_l, e_l + 1):
                cur = self.layers[li](
                    cur,
                    None,
                    attn_mask="causal",
                    exact_order=exact_order,
                    stateless_flash_sdpa=True,
                )
            return cur

        gdn_tok = _GDN_FORCE_NATIVE.set(True)
        try:
            for i in range(s_l):
                h = self.layers[i](
                    h,
                    None,
                    attn_mask="causal",
                    exact_order=exact_order,
                    stateless_flash_sdpa=True,
                )

            h0 = h
            x_tilde = _run_window(h0)
            if k_int > 1 and beta_f < 1.0:
                step = 1.0 / float(k_int)
                orig_dt = h0.dtype
                h0_f32 = h0.astype(mx.float32)  # guard: allow-fp32
                xt_f32 = x_tilde.astype(mx.float32)  # guard: allow-fp32
                h_cur = (h0_f32 + step * (xt_f32 - h0_f32)).astype(orig_dt)
                for _ in range(k_int - 1):
                    g_h = _run_window(h_cur)
                    hc_f32 = h_cur.astype(mx.float32)  # guard: allow-fp32
                    gh_f32 = g_h.astype(mx.float32)  # guard: allow-fp32
                    h_cur = (hc_f32 + step * (gh_f32 - hc_f32)).astype(orig_dt)
                if beta_f == 0.0:
                    h = h_cur
                else:
                    h = (
                        beta_f * xt_f32
                        + (1.0 - beta_f) * h_cur.astype(mx.float32)  # guard: allow-fp32
                    ).astype(orig_dt)
            else:
                h = x_tilde

            for i in range(e_l + 1, n_layers):
                h = self.layers[i](
                    h,
                    None,
                    attn_mask="causal",
                    exact_order=exact_order,
                    stateless_flash_sdpa=True,
                )
        finally:
            _GDN_FORCE_NATIVE.reset(gdn_tok)

        if kfc > 0:
            h = h[:, kfc:, :]
        return self.norm(h)

    @property
    def leading_vocab_k(self) -> int | None:
        if isinstance(self.embed_tokens, PermutedTiedEmbedding):
            return self.embed_tokens.leading_k
        return None

    def install_leading_vocab_permutation(self, perm_to_old: np.ndarray, leading_k: int) -> None:
        """Permute tied embedding/lm_head rows in place so a leading slice can run with 0 duplicate RAM."""
        if not self.cfg.tie_word_embeddings or self.lm_head is not None or self.vocab_remap is not None:
            raise ValueError("Leading vocab permutation requires full untrimmed tied word embeddings")
        old_emb = self.embed_tokens
        if not isinstance(old_emb, (nn.Embedding, nn.QuantizedEmbedding)):
            raise TypeError(f"Unsupported tied embedding module {type(old_emb).__name__}")
        perm_emb = PermutedTiedEmbedding(old_emb, perm_to_old, leading_k)
        self.embed_tokens = perm_emb
        del old_emb
        gc.collect()
        mx.clear_cache()

    def set_leading_vocab_slice(self, enabled: bool) -> None:
        """Toggle leading-slice projection on an installed `PermutedTiedEmbedding`."""
        if isinstance(self.embed_tokens, PermutedTiedEmbedding):
            self.embed_tokens.use_leading_slice = bool(enabled)

    @property
    def has_full_vocab_fallback(self) -> bool:
        return bool(
            self._cold_lm_head is not None
            or (self.vocab_remap is not None and self.cfg.tie_word_embeddings)
            or isinstance(self.embed_tokens, PermutedTiedEmbedding)
        )

    def project_logits(self, h: mx.array, *, full_vocab: bool = False) -> mx.array:
        exact_multi = bool(
            _EXACT_VERIFY_MODE.get() and h.ndim == 3 and int(h.shape[0]) == 1 and 2 <= int(h.shape[1]) <= 16
        )
        if isinstance(self.embed_tokens, PermutedTiedEmbedding) and self.lm_head is None and not (full_vocab and self._cold_lm_head is not None):
            if exact_multi:
                return _exact_verify_embedding_as_linear(self.embed_tokens, h, full_vocab=full_vocab)
            return self.embed_tokens.as_linear(h, full_vocab=full_vocab)
        if full_vocab:
            if self._cold_lm_head is not None:
                if isinstance(self._cold_lm_head, ColdLMHead):
                    return _project_cold_lm_head(self._cold_lm_head, h)
                return _apply_maybe_exact_linear(self._cold_lm_head, h)
            if self.cfg.tie_word_embeddings:
                if exact_multi:
                    return _exact_verify_embedding_as_linear(self.embed_tokens, h, full_vocab=True)
                if isinstance(self.embed_tokens, nn.QuantizedEmbedding):
                    return self.embed_tokens.as_linear(h)
                return mx.matmul(h, self.embed_tokens.weight.T)
        if self.lm_head is not None:
            return _apply_maybe_exact_linear(self.lm_head, h)
        if exact_multi:
            return _exact_verify_embedding_as_linear(self.embed_tokens, h, full_vocab=False)
        if isinstance(self.embed_tokens, nn.QuantizedEmbedding):
            return self.embed_tokens.as_linear(h)
        return mx.matmul(h, self.embed_tokens.weight.T)

    def _get_uma_head_view(self, proj: Any) -> UmaCandidateHeadView | None:
        cache = getattr(self, "_uma_head_views", None)
        if cache is None:
            cache = {}
            self._uma_head_views = cache
        pid = id(proj)
        w_ref = getattr(proj, "weight", None)
        s_ref = getattr(proj, "scales", None)
        b_ref = getattr(proj, "biases", None)
        entry = cache.get(pid)
        if isinstance(entry, tuple) and len(entry) == 4:
            view, cw, cs, cb = entry
            if view.mod is proj and cw is w_ref and cs is s_ref and cb is b_ref:
                return view if view.supported else None
        view = UmaCandidateHeadView(proj)
        cache[pid] = (view, w_ref, s_ref, b_ref)
        return view if view.supported else None

    def _score_candidate_logits_uma_np(
        self,
        h: mx.array,
        token_ids: Any,
        *,
        precision: Literal["native", "fp32"] = "native",
        full_vocab: bool = False,
    ) -> tuple[np.ndarray, Any] | None:
        """Zero-copy UMA `O(K)` candidate scorer returning `(float32[K], out_dtype)` without MLX wrap."""
        is_single_row = h.ndim == 1 or (h.ndim >= 2 and math.prod(int(d) for d in h.shape[:-1]) == 1)
        if not is_single_row:
            return None
        k_raw = int(token_ids.size) if isinstance(token_ids, mx.array) else int(np.asarray(token_ids).size)
        if not (0 < k_raw <= UMA_CANDIDATE_MAX_K):
            return None

        proj: Any
        if full_vocab and self._cold_lm_head is not None:
            proj = self._cold_lm_head
        elif full_vocab and self.vocab_remap is not None and self.cfg.tie_word_embeddings:
            proj = self.embed_tokens
        elif self.lm_head is not None:
            proj = self.lm_head
        else:
            proj = self.embed_tokens

        softcap = getattr(self.cfg, "final_logit_softcapping", None)
        use_sc = softcap is not None and float(softcap) > 0.0
        tids_np = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        if isinstance(proj, ColdLMHead):
            in_bounds = (tids_np >= 0) & (tids_np < int(proj.size))
            if not bool(np.any(in_bounds)):
                out_dt = mx.float32 if (precision == "fp32" or use_sc) else h.dtype  # guard: allow-fp32
                return np.full(tids_np.size, -np.inf, dtype=np.float32), out_dt
            ids_in = tids_np if bool(np.all(in_bounds)) else tids_np[in_bounds]
            uniq_ids, inv = np.unique(ids_in, return_inverse=True)
            sub_rows = proj.rows(uniq_ids)
            uma_view = UmaCandidateHeadView(sub_rows)
            if not uma_view.supported:
                return None
            proj_bf16 = bool(
                uma_view.s_is_bf16 if uma_view.is_quant else (uma_view.w_dtype == mx.bfloat16)
            )
            sub_scored = score_candidate_rows_1d(
                sub_rows,
                h,
                np.arange(uniq_ids.size, dtype=np.int64),
                uma_view=uma_view,
                softcap=softcap,
                round_to_bf16=(precision == "native" and proj_bf16 and h.dtype == mx.bfloat16),
                max_uma_k=UMA_CANDIDATE_MAX_K,
            )
            if sub_scored is None:
                return None
            lg_in = sub_scored[inv] if uniq_ids.size != ids_in.size else sub_scored
            if bool(np.all(in_bounds)):
                scored_np = lg_in
            else:
                scored_np = np.full(tids_np.size, -np.inf, dtype=np.float32)
                scored_np[in_bounds] = lg_in
        else:
            uma_view = self._get_uma_head_view(proj)
            if uma_view is None or not uma_view.supported:
                return None
            proj_bf16 = bool(
                uma_view.s_is_bf16 if uma_view.is_quant else (uma_view.w_dtype == mx.bfloat16)
            )
            scored_np = score_candidate_rows_1d(
                proj,
                h,
                tids_np,
                uma_view=uma_view,
                softcap=softcap,
                round_to_bf16=(precision == "native" and proj_bf16 and h.dtype == mx.bfloat16),
                max_uma_k=UMA_CANDIDATE_MAX_K,
            )
            if scored_np is None:
                return None

        if precision == "fp32" or use_sc:
            out_dt = mx.float32  # guard: allow-fp32
        elif proj_bf16 and h.dtype == mx.bfloat16:
            out_dt = mx.bfloat16
        elif (not uma_view.is_quant and uma_view.w_dtype == mx.float32) or (
            uma_view.is_quant and not uma_view.s_is_bf16 and not uma_view.s_is_f16
        ):
            out_dt = mx.float32  # guard: allow-fp32
        else:
            out_dt = h.dtype
        return scored_np, out_dt

    def project_candidate_logits(
        self,
        h: mx.array,
        token_ids: mx.array,
        *,
        precision: Literal["native", "fp32"] = "native",
        full_vocab: bool = False,
    ) -> mx.array:
        """Project only the requested `K` candidate token rows in native (`0.0 ULP`) or FP32 precision.

        - `precision="native"` slices only `K` rows of `lm_head` / tied `embed_tokens` and runs the
          exact native-dtype matmul / `quantized_matmul` (matching `project_logits(h) -> mx.take(ids)`
          bit-for-bit at `0.0 ULP` while avoiding the full `248,320`-row GEMM).
        - `precision="fp32"` dequantizes/upcasts only the `K` target rows to FP32 to avoid BF16 ULP binning.
        - Single-row small-`K` (`K <= UMA_CANDIDATE_MAX_K`) dispatches zero-copy via `UmaCandidateHeadView`
          + `score_candidate_rows_1d`, avoiding Metal command-buffer round-trips (`fs-6n66`).
        - Unrecognized custom/wrapped heads safely fall back to `project_logits` + `mx.take`.
        """
        uma_res = self._score_candidate_logits_uma_np(
            h, token_ids, precision=precision, full_vocab=full_vocab
        )
        if uma_res is not None:
            scored_np, out_dt = uma_res
            out_shape = (*tuple(int(d) for d in h.shape[:-1]), int(scored_np.size))
            return mx.array(scored_np, dtype=out_dt).reshape(out_shape)

        proj: Any
        if full_vocab and self._cold_lm_head is not None:
            proj = self._cold_lm_head
        elif full_vocab and self.vocab_remap is not None and self.cfg.tie_word_embeddings:
            proj = self.embed_tokens
        elif self.lm_head is not None:
            proj = self.lm_head
        else:
            proj = self.embed_tokens

        softcap = getattr(self.cfg, "final_logit_softcapping", None)

        sliced = project_candidate_head_rows(
            proj,
            h,
            token_ids,
            precision=precision,
            softcap=softcap,
        )
        if sliced is not None:
            return sliced

        tids = token_ids.astype(mx.int32)
        if isinstance(proj, PermutedTiedEmbedding):
            tids = mx.take(proj.old_to_perm_mx, tids, axis=0)
        sub = mx.take(self.project_logits(h, full_vocab=full_vocab), tids, axis=-1)
        return sub.astype(mx.float32) if precision == "fp32" else sub  # guard: allow-fp32

    def project_candidate_logits_fp32(
        self, h: mx.array, token_ids: mx.array, *, full_vocab: bool = False,
    ) -> mx.array:
        """Project only the requested candidate token rows directly in float32 to avoid full-vocab BF16 ULP binning."""
        return self.project_candidate_logits(
            h,
            token_ids,
            precision="fp32",
            full_vocab=full_vocab,
        )

    def __call__(
        self,
        input_ids: mx.array | None = None,
        cache: Sequence[DeltaSlotCache | GrowingKVCache] | None = None,
        *,
        inputs_embeds: mx.array | None = None,
        valid_token_scale: mx.array | None = None,
        valid_lengths: mx.array | None = None,
        attn_mask: str | mx.array = "causal",
        rope_trig: tuple[mx.array, mx.array] | None = None,
        rope_offset_delta: int = 0,
        exact_order: bool | None = None,
        keep_from_col: int = 0,
    ) -> mx.array:
        h = self.forward_hidden(
            input_ids,
            cache,
            inputs_embeds=inputs_embeds,
            valid_token_scale=valid_token_scale,
            valid_lengths=valid_lengths,
            attn_mask=attn_mask,
            rope_trig=rope_trig,
            rope_offset_delta=rope_offset_delta,
            exact_order=exact_order,
            keep_from_col=keep_from_col,
        )
        return self.project_logits(h)

    def clear_lora_adapters(self) -> None:
        for layer in self.layers:
            if layer.is_linear:
                layer.linear_attn.clear_lora()
            else:
                layer.self_attn.clear_lora()
            if isinstance(layer.mlp, SwiGLUMLP):
                layer.mlp.clear_lora()

    def apply_lora_tensors(
        self,
        lora_map: Mapping[str, tuple[mx.array, mx.array, float]],
    ) -> int:
        """Hot-attach `R1`, `R2`, or `R3` PEFT LoRA tensors (`stem -> (lora_A[r, in], lora_B[out, r], scale)`)."""
        self.clear_lora_adapters()
        applied = 0
        for i, layer in enumerate(self.layers):
            lpx = f"model.layers.{i}"
            if layer.is_linear:
                gpx = f"{lpx}.linear_attn"
                qkv = lora_map.get(f"{gpx}.in_proj_qkv")
                z = lora_map.get(f"{gpx}.in_proj_z")
                b = lora_map.get(f"{gpx}.in_proj_b")
                a = lora_map.get(f"{gpx}.in_proj_a")
                out = lora_map.get(f"{gpx}.out_proj")
                if any(x is not None for x in (qkv, z, b, a, out)):
                    layer.linear_attn.set_lora(qkv=qkv, z=z, b=b, a=a, out=out)
                    applied += sum(1 for x in (qkv, z, b, a, out) if x is not None)
            else:
                apx = f"{lpx}.self_attn"
                q = lora_map.get(f"{apx}.q_proj")
                k = lora_map.get(f"{apx}.k_proj")
                v = lora_map.get(f"{apx}.v_proj")
                o = lora_map.get(f"{apx}.o_proj")
                if any(x is not None for x in (q, k, v, o)):
                    layer.self_attn.set_lora(q=q, k=k, v=v, o=o)
                    applied += sum(1 for x in (q, k, v, o) if x is not None)

            if isinstance(layer.mlp, SwiGLUMLP):
                mpx = f"{lpx}.mlp"
                g = lora_map.get(f"{mpx}.gate_proj")
                u = lora_map.get(f"{mpx}.up_proj")
                d = lora_map.get(f"{mpx}.down_proj")
                if any(x is not None for x in (g, u, d)):
                    layer.mlp.set_lora(gate=g, up=u, down=d)
                    applied += sum(1 for x in (g, u, d) if x is not None)
        return applied

    def _lora_stem_dims(self) -> dict[str, tuple[int, int]]:
        """Expected `(in_features, out_features)` for every linear target that supports hot-swap LoRA."""
        dims: dict[str, tuple[int, int]] = {}
        hidden = int(self.cfg.hidden_size)
        inter = int(self.cfg.intermediate_size)
        for i, layer in enumerate(self.layers):
            lpx = f"model.layers.{i}"
            if layer.is_linear:
                la = layer.linear_attn
                gpx = f"{lpx}.linear_attn"
                dims[f"{gpx}.in_proj_qkv"] = (hidden, int(la.conv_dim))
                dims[f"{gpx}.in_proj_z"] = (hidden, int(la.value_dim))
                dims[f"{gpx}.in_proj_b"] = (hidden, int(la.num_v_heads))
                dims[f"{gpx}.in_proj_a"] = (hidden, int(la.num_v_heads))
                dims[f"{gpx}.out_proj"] = (int(la.value_dim), hidden)
            else:
                sa = layer.self_attn
                apx = f"{lpx}.self_attn"
                dims[f"{apx}.q_proj"] = (hidden, 2 * int(sa.q_dim))
                dims[f"{apx}.k_proj"] = (hidden, int(sa.kv_dim))
                dims[f"{apx}.v_proj"] = (hidden, int(sa.kv_dim))
                dims[f"{apx}.o_proj"] = (int(sa.q_dim), hidden)
            if isinstance(layer.mlp, SwiGLUMLP):
                mpx = f"{lpx}.mlp"
                dims[f"{mpx}.gate_proj"] = (hidden, inter)
                dims[f"{mpx}.up_proj"] = (hidden, inter)
                dims[f"{mpx}.down_proj"] = (inter, hidden)
        return dims

    def load_lora_adapter(self, adapter_dir_or_file: str | Path) -> int:
        """Load a PEFT or MLX LoRA `.safetensors` directory/file onto the frozen fused model."""
        p = Path(adapter_dir_or_file).expanduser()
        scale_default = 2.0
        if p.is_dir():
            cfg_p = p / "adapter_config.json"
            if cfg_p.is_file():
                acfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                r = float(acfg.get("r", 16) or 16)
                alpha = float(acfg.get("lora_alpha", r * 2.0) or (r * 2.0))
                scale_default = alpha / r
            st_files = sorted(p.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No .safetensors found in adapter dir {p}")
            raw_tensors: dict[str, mx.array] = {}
            for sf in st_files:
                raw_tensors.update(mx.load(str(sf)))  # type: ignore[arg-type]
        else:
            raw_tensors = dict(mx.load(str(p)))  # type: ignore[arg-type]

        by_stem: dict[str, dict[str, Any]] = {}
        for rk, val in raw_tensors.items():
            if rk.endswith(".scale"):
                norm_s = normalize_qwen3_weight_key(rk[: -len(".scale")])
                if norm_s:
                    by_stem.setdefault(norm_s, {})["scale"] = float(np.asarray(val.astype(mx.float32)).item())
                continue
            parsed = normalize_lora_stem(rk)
            if parsed is None:
                continue
            stem, tag = parsed
            # MLX LoRALinear stores lora_a as (in, r) and lora_b as (r, out); PEFT stores (r, in) and (out, r)
            entry = by_stem.setdefault(stem, {})
            entry[tag] = val
            if ".lora_a" in rk or ".lora_b" in rk:
                entry["is_mlx"] = True

        expected_dims = self._lora_stem_dims()
        packed: dict[str, tuple[mx.array, mx.array, float]] = {}
        for stem, d in by_stem.items():
            if "lora_A" not in d or "lora_B" not in d:
                continue
            la, lb = d["lora_A"], d["lora_B"]
            la_s = (int(la.shape[0]), int(la.shape[1]))
            lb_s = (int(lb.shape[0]), int(lb.shape[1]))
            exp = expected_dims.get(stem)
            if exp is not None:
                in_d, out_d = exp
                peft_ok = la_s[1] == in_d and lb_s[0] == out_d and la_s[0] == lb_s[1]
                mlx_ok = la_s[0] == in_d and lb_s[1] == out_d and la_s[1] == lb_s[0]
                if mlx_ok and (not peft_ok or d.get("is_mlx")):
                    la = mx.contiguous(la.T)
                    lb = mx.contiguous(lb.T)
                elif not peft_ok:
                    if la_s[0] == in_d and la_s[1] != in_d:
                        la = mx.contiguous(la.T)
                    if lb_s[1] == out_d and lb_s[0] != out_d:
                        lb = mx.contiguous(lb.T)
            else:
                # Normalize by heuristic only when target linear shape is unknown
                if la_s[0] > la_s[1]:
                    la = mx.contiguous(la.T)
                if lb_s[0] < lb_s[1]:
                    lb = mx.contiguous(lb.T)
            sc = float(d.get("scale", scale_default))
            packed[stem] = (la, lb, sc)
        return self.apply_lora_tensors(packed)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        vocab_remap: QwenVocabRemapper | None = None,
        enable_fusion: bool = True,
        quantize_bf16_bits: int | None = None,
        quantize_group_size: int = 64,
        load_mtp_tensors: bool = True,
        allow_oversubscribe: bool = False,
        enable_mpp_linear: bool | None = None,
        mpp_w8a8: bool | None = None,
        apple10_nax: bool | None = None,
        use_cold_lm_head: bool = True,
        l5_dir: str | Path | None = None,
        l5_backend: str = "auto",
        xort_dir: str | Path | None = None,
        fp32_router: bool = True,
    ) -> tuple[FastQwen3Model, dict[str, mx.array]]:
        """Stream-load Qwen3.5/3.6 shards skipping `vision_tower`/`visual` (and optional `l5_dir`/`xort_dir`) tensors."""
        if l5_backend not in ("auto", "nax", "simdgroup"):
            raise ValueError(
                f"Unsupported l5_backend={l5_backend!r}; expected 'auto', 'nax', or 'simdgroup'"
            )
        if l5_dir is not None or xort_dir is not None:
            from ._l5_loader import load_qwen3_model_with_overlays

            return load_qwen3_model_with_overlays(
                model_dir,
                l5_dir=l5_dir,
                l5_backend=l5_backend,
                xort_dir=xort_dir,
                vocab_remap=vocab_remap,
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
                load_mtp_tensors=load_mtp_tensors,
                allow_oversubscribe=allow_oversubscribe,
                enable_mpp_linear=enable_mpp_linear,
                mpp_w8a8=mpp_w8a8,
                apple10_nax=apple10_nax,
                use_cold_lm_head=use_cold_lm_head,
                fp32_router=fp32_router,
            )
        mdir = Path(model_dir).expanduser().resolve()
        raw_cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        cfg = Qwen3Config.from_dict(raw_cfg)

        # Host RAM guard for 30B+ MoE / 27B dense on <= 24 GB machines
        if not allow_oversubscribe and (cfg.num_experts >= 64 or cfg.hidden_size >= 5120):
            try:
                from fast_shared.hw_check import probe_host_hardware

                hw = probe_host_hardware()
                mem_gb = float(hw.get("memory_gb") or hw.get("mem_gb") or 0.0)
                if 0.0 < mem_gb <= 24.5:
                    raise MemoryError(
                        f"Model at {mdir.name!r} exceeds safe 80% working-set ceiling on a {mem_gb:.0f} GB host. "
                        f"Use Qwen3.5-4B / 9B on 24 GB hosts or pass allow_oversubscribe=True."
                    )
            except ImportError:
                pass

        shards = sorted(glob.glob(str(mdir / "*.safetensors")))
        if not shards:
            shards = [
                sp
                for sp in sorted(glob.glob(str(mdir / "optiq" / "*.safetensors")))
                if Path(sp).name != "mtp.safetensors"
            ]
        if not shards:
            raise FileNotFoundError(f"No .safetensors shards found in {mdir}")

        norm_weights: dict[str, mx.array] = {}
        mtp_weights: dict[str, mx.array] = {}
        raw_keys_seen: list[str] = []

        shard_headers: list[tuple[str, set[str]]] = []
        lm_head_sources: dict[str, tuple[str, str]] = {}
        for sp in shards:
            hdr_keys = inspect_safetensor_header_keys(sp)
            shard_headers.append((sp, hdr_keys))
            for rk in hdr_keys:
                nk = normalize_qwen3_weight_key(rk)
                if nk in ("lm_head.weight", "lm_head.scales", "lm_head.biases"):
                    lm_head_sources[nk.split(".", 1)[1]] = (sp, rk)

        cold_lm_head: ColdLMHead | None = None
        if (
            use_cold_lm_head
            and vocab_remap is not None
            and vocab_remap.vocab_size < cfg.vocab_size
            and not cfg.tie_word_embeddings
            and (quantize_bf16_bits is None or "scales" in lm_head_sources)
        ):
            cold_lm_head = _try_open_cold_lm_head(
                lm_head_sources,
                hidden=int(cfg.hidden_size),
                vocab_sz=int(cfg.vocab_size),
                raw_cfg=raw_cfg,
            )

        try:
            for sp, hdr_keys in shard_headers:
                useful = [
                    k
                    for k in hdr_keys
                    if (nk := normalize_qwen3_weight_key(k)) is not None
                    and not (cold_lm_head is not None and nk.startswith("lm_head."))
                ]
                if not useful:
                    continue
                raw_keys_seen.extend(useful)
                loaded: dict[str, mx.array] = mx.load(sp)  # type: ignore[assignment]
                for rk, tensor in loaded.items():
                    nk = normalize_qwen3_weight_key(rk)
                    if nk is None:
                        continue
                    if cold_lm_head is not None and nk.startswith("lm_head."):
                        continue
                    if nk.startswith("mtp."):
                        if load_mtp_tensors:
                            mtp_weights[nk] = tensor
                    else:
                        norm_weights[nk] = tensor
                del loaded
                mx.clear_cache()

            eff_mtp_rel = cfg.mtp_file or ("optiq/mtp.safetensors" if (mdir / "optiq" / "mtp.safetensors").is_file() else None)
            if load_mtp_tensors and eff_mtp_rel:
                mtp_p = mdir / eff_mtp_rel
                if mtp_p.is_file():
                    extra_mtp: dict[str, mx.array] = mx.load(str(mtp_p))  # type: ignore[assignment]
                    for rk, tensor in extra_mtp.items():
                        nk = normalize_qwen3_weight_key(rk)
                        if nk is not None and nk.startswith("mtp."):
                            mtp_weights[nk] = tensor
                        elif rk.startswith("layers.") or rk in ("fc.weight", "fc.scales", "fc.biases", "norm.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight"):
                            mtp_weights["mtp." + rk] = tensor
                    del extra_mtp
                    mx.clear_cache()

            sample_nw = norm_weights.get("model.layers.0.post_attention_layernorm.weight")
            if sample_nw is None:
                sample_nw = norm_weights.get("model.layers.0.input_layernorm.weight")
            if sample_nw is None:
                sample_nw = norm_weights["model.norm.weight"]
            norm_add_one = detect_rmsnorm_add_one(raw_keys_seen, sample_nw)
            model = cls(
                cfg,
                norm_weights,
                norm_add_one=norm_add_one,
                vocab_remap=vocab_remap,
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
                model_dir=mdir,
                cold_lm_head=cold_lm_head,
                enable_mpp_linear=enable_mpp_linear,
                mpp_w8a8=mpp_w8a8,
                apple10_nax=apple10_nax,
                fp32_router=fp32_router,
            )
        except BaseException:
            if cold_lm_head is not None:
                cold_lm_head.close()
            raise
        del norm_weights
        gc.collect()
        mx.clear_cache()
        return model, mtp_weights
