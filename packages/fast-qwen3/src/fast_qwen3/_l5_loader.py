"""Zero-spike shard-skipping ``l5_dir`` / ``xort_dir`` direct loader for `FastQwen3Model`.

Standalone helper module kept cleanly isolated from ``fast_qwen3/model.py``:
  - Inspects `l5_manifest.json` and per-layer L5 safetensors headers (`0` tensor bytes read)
    BEFORE opening any base checkpoint shard.
  - Skips every base checkpoint shard whose non-vision weights are 100% covered by `l5_dir`,
    and within mixed shards (e.g. `embed_tokens` + linear weights) never indexes or materializes
    any base linear tensor covered by `l5_dir`.
  - Constructs a genuine `FastQwen3Model` layer-by-layer with immediate `mx.clear_cache()`,
    fusing compatible `L5Linear` projections inside `in_group` / `qkvg_group` / `gate_up`
    `SpecBucketedLinearGroup` buckets for `0.0 ULP` parity and full single-launch decode speed.
  - Supports full-layer L5, partial-layer hybrid L5, and partial-projection L5 (e.g. MLP-only L5)
    seamlessly.
"""

from __future__ import annotations

from collections.abc import Mapping
import gc
import glob
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from fast_shared.cold_head import ColdLMHead
from fast_shared.kv_quant import SpecBucketedLinearGroup
from fast_shared.l5_io import (
    L5LayerManifest,
    discover_l5_layer_files,
    discover_l5_layer_projections,
    load_l5_layer_tensors,
    load_l5_linear,
    split_l5_q_proj_to_q_gate,
)
from fast_shared.l5_metal import VALID_L5_BACKENDS

from ._mpp_linear import install_qwen_mpp_linears
from .kernels import (
    RMSNormGated,
    detect_apple10_d256_force_fused,
    detect_rmsnorm_add_one,
    split_linear_q_proj_to_q_gate,
)
from .model import (
    FastQwen3Model,
    FullAttentionLayer,
    GatedDeltaLayer,
    Qwen3Config,
    Qwen3DecoderBlock,
    SparseMoeBlock,
    SwiGLUMLP,
    _try_open_cold_lm_head,
    build_linear_from_weights,
    inspect_safetensor_header_keys,
    normalize_qwen3_weight_key,
)
from .tokenizer import QwenVocabRemapper


def _materialize_module(mod: nn.Module) -> None:
    arrs = [v for _, v in tree_flatten(mod.parameters()) if isinstance(v, mx.array)]
    if arrs:
        mx.eval(*arrs)  # guard: allow-eval


def _expected_qwen3_layer_stems(cfg: Qwen3Config, layer_idx: int) -> set[str]:
    lpx = f"layers.{layer_idx}"
    if cfg.layer_types[layer_idx] == "linear_attention":
        stems = {
            f"{lpx}.linear_attn.in_proj_qkv",
            f"{lpx}.linear_attn.in_proj_z",
            f"{lpx}.linear_attn.in_proj_b",
            f"{lpx}.linear_attn.in_proj_a",
            f"{lpx}.linear_attn.out_proj",
        }
    else:
        stems = {
            f"{lpx}.self_attn.q_proj",
            f"{lpx}.self_attn.k_proj",
            f"{lpx}.self_attn.v_proj",
            f"{lpx}.self_attn.o_proj",
        }
    if cfg.is_moe:
        stems.update(
            (
                f"{lpx}.mlp.shared_expert.gate_proj",
                f"{lpx}.mlp.shared_expert.up_proj",
                f"{lpx}.mlp.shared_expert.down_proj",
            )
        )
    else:
        stems.update((f"{lpx}.mlp.gate_proj", f"{lpx}.mlp.up_proj", f"{lpx}.mlp.down_proj"))
    return stems


def _load_or_build_linear(
    norm_weights: Mapping[str, mx.array],
    l5_tensors: Mapping[str, mx.array],
    manifest: L5LayerManifest | None,
    *,
    stem: str,
    in_dims: int,
    out_dims: int,
    has_bias: bool = False,
    quantize_bf16_bits: int | None = None,
    quantize_group_size: int = 64,
    l5_backend: str = "auto",
    xort_tensors: Mapping[str, mx.array] | None = None,
    xort_manifest: Any = None,
    xort_load_fn: Any = None,
) -> tuple[nn.Module, str]:
    """Return ``(module, source)`` where ``source`` is ``'l5'``, ``'xort'``, or ``'base'``."""
    canon_stem = stem[len("model.") :] if stem.startswith("model.") else stem
    if manifest is not None and f"{canon_stem}.fused" in l5_tensors:
        fb_bias = (
            norm_weights[f"{stem}.bias"].astype(mx.bfloat16)
            if (has_bias and f"{canon_stem}.bias" not in l5_tensors and f"{stem}.bias" in norm_weights)
            else None
        )
        return (
            load_l5_linear(
                l5_tensors,
                canon_stem,
                manifest=manifest,
                backend=l5_backend,
                fallback_bias=fb_bias,
            ),
            "l5",
        )
    if (
        xort_manifest is not None
        and xort_tensors
        and xort_load_fn is not None
        and f"{canon_stem}.packed" in xort_tensors
        and f"{canon_stem}.meta" in xort_tensors
    ):
        fb_bias = (
            norm_weights[f"{stem}.bias"].astype(mx.bfloat16)
            if (has_bias and f"{canon_stem}.bias" not in xort_tensors and f"{stem}.bias" in norm_weights)
            else None
        )
        return (
            xort_load_fn(
                xort_tensors,
                canon_stem,
                manifest=xort_manifest,
                fallback_bias=fb_bias,
            ),
            "xort",
        )
    return (
        build_linear_from_weights(
            norm_weights,
            stem,
            in_dims,
            out_dims,
            has_bias=has_bias,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
        ),
        "base",
    )


def _count_sources(*sources: str) -> tuple[int, int]:
    return (
        sum(1 for s in sources if s == "l5"),
        sum(1 for s in sources if s == "xort"),
    )


def _build_l5_swiglu_mlp(
    in_dims: int,
    intermediate_dims: int,
    norm_weights: Mapping[str, mx.array],
    l5_tensors: Mapping[str, mx.array],
    manifest: L5LayerManifest | None,
    prefix: str,
    *,
    enable_fusion: bool,
    quantize_bf16_bits: int | None,
    quantize_group_size: int,
    l5_backend: str,
    xort_tensors: Mapping[str, mx.array] | None = None,
    xort_manifest: Any = None,
    xort_load_fn: Any = None,
) -> tuple[SwiGLUMLP, int, int]:
    mlp = SwiGLUMLP.__new__(SwiGLUMLP)
    nn.Module.__init__(mlp)
    xort_kw = dict(xort_tensors=xort_tensors, xort_manifest=xort_manifest, xort_load_fn=xort_load_fn)
    l_gate, g_src = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.gate_proj",
        in_dims=in_dims,
        out_dims=intermediate_dims,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    l_up, u_src = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.up_proj",
        in_dims=in_dims,
        out_dims=intermediate_dims,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    mlp.gate_up = SpecBucketedLinearGroup(
        [("gate", l_gate), ("up", l_up)],
        enable_fusion=enable_fusion,
    )
    del l_gate, l_up
    mlp.down_proj, d_src = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.down_proj",
        in_dims=intermediate_dims,
        out_dims=in_dims,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    mlp._down_lora = None
    n_l5, n_xort = _count_sources(g_src, u_src, d_src)
    return mlp, n_l5, n_xort


def _build_l5_gated_delta_layer(
    layer_idx: int,
    cfg: Qwen3Config,
    norm_weights: Mapping[str, mx.array],
    l5_tensors: Mapping[str, mx.array],
    manifest: L5LayerManifest | None,
    *,
    prefix: str,
    enable_fusion: bool,
    quantize_bf16_bits: int | None,
    quantize_group_size: int,
    l5_backend: str,
    xort_tensors: Mapping[str, mx.array] | None = None,
    xort_manifest: Any = None,
    xort_load_fn: Any = None,
) -> tuple[GatedDeltaLayer, int, int]:
    del layer_idx
    la = GatedDeltaLayer.__new__(GatedDeltaLayer)
    nn.Module.__init__(la)
    la.num_k_heads = int(cfg.linear_num_key_heads)
    la.num_v_heads = int(cfg.linear_num_value_heads)
    la.head_k_dim = int(cfg.linear_key_head_dim)
    la.head_v_dim = int(cfg.linear_value_head_dim)
    la.conv_k = int(cfg.linear_conv_kernel_dim)
    la.key_dim = la.num_k_heads * la.head_k_dim
    la.value_dim = la.num_v_heads * la.head_v_dim
    la.conv_dim = la.key_dim * 2 + la.value_dim
    la._inv_scale = la.head_k_dim**-0.5
    la._rms_eps = 1e-6 * (la._inv_scale * la._inv_scale)

    hidden = int(cfg.hidden_size)
    xort_kw = dict(xort_tensors=xort_tensors, xort_manifest=xort_manifest, xort_load_fn=xort_load_fn)
    l_qkv, s_qkv = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.in_proj_qkv",
        in_dims=hidden,
        out_dims=la.conv_dim,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    l_z, s_z = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.in_proj_z",
        in_dims=hidden,
        out_dims=la.value_dim,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    l_b, s_b = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.in_proj_b",
        in_dims=hidden,
        out_dims=la.num_v_heads,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    l_a, s_a = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.in_proj_a",
        in_dims=hidden,
        out_dims=la.num_v_heads,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    la.in_group = SpecBucketedLinearGroup(
        [("qkv", l_qkv), ("z", l_z), ("b", l_b), ("a", l_a)],
        enable_fusion=enable_fusion,
    )
    del l_qkv, l_z, l_b, l_a

    la.out_proj, s_out = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.out_proj",
        in_dims=la.value_dim,
        out_dims=hidden,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    la._out_lora = None

    la.conv1d = nn.Conv1d(
        in_channels=la.conv_dim,
        out_channels=la.conv_dim,
        bias=False,
        kernel_size=la.conv_k,
        groups=la.conv_dim,
        padding=0,
    )
    cw = norm_weights[f"{prefix}.conv1d.weight"].astype(mx.bfloat16)
    if cw.ndim == 3 and int(cw.shape[1]) == 1 and int(cw.shape[2]) == la.conv_k:
        cw = mx.swapaxes(cw, 1, 2)
    la.conv1d.weight = mx.contiguous(cw)
    la.dt_bias = norm_weights[f"{prefix}.dt_bias"].astype(mx.float32)  # guard: allow-fp32
    la.A_log = norm_weights[f"{prefix}.A_log"].astype(mx.float32)  # guard: allow-fp32
    la.norm = RMSNormGated(norm_weights[f"{prefix}.norm.weight"], eps=cfg.rms_norm_eps)
    la.gdn_chunkwise_wy = "auto"
    n_l5, n_xort = _count_sources(s_qkv, s_z, s_b, s_a, s_out)
    return la, n_l5, n_xort


def _build_l5_full_attention_layer(
    layer_idx: int,
    cfg: Qwen3Config,
    norm_weights: Mapping[str, mx.array],
    l5_tensors: Mapping[str, mx.array],
    manifest: L5LayerManifest | None,
    *,
    norm_add_one: bool,
    use_apple10_force_fused: bool,
    prefix: str,
    enable_fusion: bool,
    quantize_bf16_bits: int | None,
    quantize_group_size: int,
    l5_backend: str,
    xort_tensors: Mapping[str, mx.array] | None = None,
    xort_manifest: Any = None,
    xort_load_fn: Any = None,
    xort_split_q_fn: Any = None,
) -> tuple[FullAttentionLayer, int, int]:
    del layer_idx
    sa = FullAttentionLayer.__new__(FullAttentionLayer)
    nn.Module.__init__(sa)
    sa.num_q_heads = int(cfg.num_attention_heads)
    sa.num_kv_heads = int(cfg.num_key_value_heads)
    sa.head_dim = int(cfg.head_dim)
    sa.q_dim = sa.num_q_heads * sa.head_dim
    sa.kv_dim = sa.num_kv_heads * sa.head_dim
    sa.scale = sa.head_dim**-0.5
    sa.rot_dims = int(cfg.rot_dims)
    sa._use_apple10_force_fused = bool(use_apple10_force_fused)

    hidden = int(cfg.hidden_size)
    has_bias = bool(cfg.attention_bias)
    xort_kw = dict(xort_tensors=xort_tensors, xort_manifest=xort_manifest, xort_load_fn=xort_load_fn)

    l_q_interleaved, s_q = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.q_proj",
        in_dims=hidden,
        out_dims=2 * sa.q_dim,
        has_bias=has_bias,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    if s_q == "l5":
        l_q_only, l_gate_only = split_l5_q_proj_to_q_gate(
            l_q_interleaved,  # type: ignore[arg-type]
            sa.num_q_heads,
            sa.head_dim,
        )
    elif s_q == "xort":
        l_q_only, l_gate_only = xort_split_q_fn(
            l_q_interleaved,
            sa.num_q_heads,
            sa.head_dim,
        )
    else:
        l_q_only, l_gate_only = split_linear_q_proj_to_q_gate(
            l_q_interleaved, sa.num_q_heads, sa.head_dim
        )
    del l_q_interleaved

    l_k, s_k = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.k_proj",
        in_dims=hidden,
        out_dims=sa.kv_dim,
        has_bias=has_bias,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    l_v, s_v = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.v_proj",
        in_dims=hidden,
        out_dims=sa.kv_dim,
        has_bias=has_bias,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    sa.qkvg_group = SpecBucketedLinearGroup(
        [("q", l_q_only), ("k", l_k), ("v", l_v), ("gate", l_gate_only)],
        enable_fusion=enable_fusion,
    )
    del l_q_only, l_gate_only, l_k, l_v

    sa.o_proj, s_o = _load_or_build_linear(
        norm_weights,
        l5_tensors,
        manifest,
        stem=f"{prefix}.o_proj",
        in_dims=sa.q_dim,
        out_dims=hidden,
        has_bias=has_bias,
        quantize_bf16_bits=quantize_bf16_bits,
        quantize_group_size=quantize_group_size,
        l5_backend=l5_backend,
        **xort_kw,
    )
    sa._o_lora = None

    sa.q_norm = nn.RMSNorm(sa.head_dim, eps=cfg.rms_norm_eps)
    qw = norm_weights[f"{prefix}.q_norm.weight"].astype(mx.float32)  # guard: allow-fp32
    sa.q_norm.weight = (qw + 1.0 if norm_add_one else qw).astype(mx.bfloat16)

    sa.k_norm = nn.RMSNorm(sa.head_dim, eps=cfg.rms_norm_eps)
    kw = norm_weights[f"{prefix}.k_norm.weight"].astype(mx.float32)  # guard: allow-fp32
    sa.k_norm.weight = (kw + 1.0 if norm_add_one else kw).astype(mx.bfloat16)

    sa.rope = nn.RoPE(sa.rot_dims, traditional=False, base=cfg.rope_theta)
    n_l5, n_xort = _count_sources(s_q, s_k, s_v, s_o)
    return sa, n_l5, n_xort


def _build_l5_decoder_block(
    layer_idx: int,
    cfg: Qwen3Config,
    norm_weights: Mapping[str, mx.array],
    l5_tensors: Mapping[str, mx.array],
    manifest: L5LayerManifest | None,
    *,
    norm_add_one: bool,
    use_apple10_force_fused: bool,
    enable_fusion: bool,
    quantize_bf16_bits: int | None,
    quantize_group_size: int,
    l5_backend: str,
    fp32_router: bool = True,
    xort_tensors: Mapping[str, mx.array] | None = None,
    xort_manifest: Any = None,
    xort_load_fn: Any = None,
    xort_split_q_fn: Any = None,
) -> tuple[Qwen3DecoderBlock, int, int]:
    blk = Qwen3DecoderBlock.__new__(Qwen3DecoderBlock)
    nn.Module.__init__(blk)
    px = f"model.layers.{layer_idx}"
    blk.layer_type = cfg.layer_types[layer_idx]
    blk.is_linear = blk.layer_type == "linear_attention"
    blk.fp32_router = bool(fp32_router)

    blk.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    iw = norm_weights[f"{px}.input_layernorm.weight"].astype(mx.float32)  # guard: allow-fp32
    blk.input_layernorm.weight = (iw + 1.0 if norm_add_one else iw).astype(mx.bfloat16)

    blk.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    pw = norm_weights[f"{px}.post_attention_layernorm.weight"].astype(mx.float32)  # guard: allow-fp32
    blk.post_attention_layernorm.weight = (pw + 1.0 if norm_add_one else pw).astype(mx.bfloat16)

    n_l5 = 0
    n_xort = 0
    xort_kw = dict(xort_tensors=xort_tensors, xort_manifest=xort_manifest, xort_load_fn=xort_load_fn)
    if blk.is_linear:
        blk.linear_attn, c_attn_l5, c_attn_x = _build_l5_gated_delta_layer(
            layer_idx,
            cfg,
            norm_weights,
            l5_tensors,
            manifest,
            prefix=f"{px}.linear_attn",
            enable_fusion=enable_fusion,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
            l5_backend=l5_backend,
            **xort_kw,
        )
        n_l5 += c_attn_l5
        n_xort += c_attn_x
    else:
        blk.self_attn, c_attn_l5, c_attn_x = _build_l5_full_attention_layer(
            layer_idx,
            cfg,
            norm_weights,
            l5_tensors,
            manifest,
            norm_add_one=norm_add_one,
            use_apple10_force_fused=use_apple10_force_fused,
            prefix=f"{px}.self_attn",
            enable_fusion=enable_fusion,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
            l5_backend=l5_backend,
            xort_split_q_fn=xort_split_q_fn,
            **xort_kw,
        )
        n_l5 += c_attn_l5
        n_xort += c_attn_x

    if cfg.is_moe:
        sh_pfx = f"layers.{layer_idx}.mlp.shared_expert"
        has_sh_overlay = any(
            k.startswith(f"{sh_pfx}.") and k.endswith(".fused") for k in l5_tensors
        ) or any(
            k.startswith(f"{sh_pfx}.") and k.endswith(".packed") for k in (xort_tensors or ())
        )
        shared_exp: nn.Module | None = None
        if has_sh_overlay:
            shared_exp, c_sh_l5, c_sh_x = _build_l5_swiglu_mlp(
                cfg.hidden_size,
                int(cfg.shared_expert_intermediate_size),
                norm_weights,
                l5_tensors,
                manifest,
                f"{px}.mlp.shared_expert",
                enable_fusion=enable_fusion,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
                l5_backend=l5_backend,
                **xort_kw,
            )
            n_l5 += c_sh_l5
            n_xort += c_sh_x
        blk.mlp = SparseMoeBlock(
            cfg,
            norm_weights,
            f"{px}.mlp",
            enable_fusion=enable_fusion,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
            fp32_router=fp32_router,
            shared_expert=shared_exp,
        )
    else:
        blk.mlp, c_mlp_l5, c_mlp_x = _build_l5_swiglu_mlp(
            cfg.hidden_size,
            cfg.intermediate_size,
            norm_weights,
            l5_tensors,
            manifest,
            f"{px}.mlp",
            enable_fusion=enable_fusion,
            quantize_bf16_bits=quantize_bf16_bits,
            quantize_group_size=quantize_group_size,
            l5_backend=l5_backend,
            **xort_kw,
        )
        n_l5 += c_mlp_l5
        n_xort += c_mlp_x

    return blk, n_l5, n_xort


def load_qwen3_model_with_overlays(
    model_dir: str | Path,
    *,
    l5_dir: str | Path | None = None,
    l5_backend: str = "auto",
    xort_dir: str | Path | None = None,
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
    fp32_router: bool = True,
) -> tuple[FastQwen3Model, dict[str, mx.array]]:
    """Stream-load `FastQwen3Model` from `model_dir` + `l5_dir`/`xort_dir`, skipping covered base weights."""
    if l5_dir is None and xort_dir is None:
        raise ValueError("load_qwen3_model_with_overlays requires at least one of l5_dir or xort_dir")
    if l5_dir is not None and l5_backend not in VALID_L5_BACKENDS:
        raise ValueError(
            f"Unsupported l5_backend={l5_backend!r}; expected one of {VALID_L5_BACKENDS}"
        )

    mdir = Path(model_dir).expanduser().resolve()
    raw_cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    cfg = Qwen3Config.from_dict(raw_cfg)

    l5_manifest: L5LayerManifest | None = None
    fused_by_layer: dict[int, set[str]] = {}
    l5_bias_by_layer: dict[int, set[str]] = {}
    l5_layer_set: set[int] = set()
    if l5_dir is not None:
        l5_manifest = discover_l5_layer_files(l5_dir)
        if not cfg.is_moe and l5_manifest.kind not in ("dense", "mixed"):
            raise ValueError(
                f"Dense Qwen3 direct load requires L5 manifest kind 'dense' or 'mixed', "
                f"got {l5_manifest.kind!r} in {l5_manifest.root}"
            )
        bad_layers = [
            li for li in l5_manifest.layer_files if not (0 <= li < cfg.num_hidden_layers)
        ]
        if bad_layers:
            raise ValueError(
                f"L5 manifest contains layer indices out of range "
                f"[0, {cfg.num_hidden_layers}): {bad_layers}"
            )
        fused_by_layer, l5_bias_by_layer = discover_l5_layer_projections(
            l5_manifest, num_hidden_layers=cfg.num_hidden_layers
        )
        l5_layer_set = set(l5_manifest.layer_files)

    xort_manifest: Any = None
    xort_weight_by_layer: dict[int, set[str]] = {}
    xort_bias_by_layer: dict[int, set[str]] = {}
    xort_layer_set: set[int] = set()
    load_xort_layer_tensors_fn: Any = None
    load_xort_linear_fn: Any = None
    split_xort_q_fn: Any = None
    if xort_dir is not None:
        from fast_shared.xort_io import (
            discover_xort_layer_files,
            discover_xort_layer_projections,
            load_xort_layer_tensors,
            load_xort_linear,
            split_xort_q_proj_to_q_gate,
        )

        xort_manifest = discover_xort_layer_files(
            xort_dir, num_hidden_layers=cfg.num_hidden_layers
        )
        if xort_manifest.kind not in ("dense", "mixed"):
            raise ValueError(
                f"Qwen3 direct load requires XORT manifest kind 'dense' or 'mixed', "
                f"got {xort_manifest.kind!r} in {xort_manifest.root}"
            )
        xort_weight_by_layer, xort_bias_by_layer = discover_xort_layer_projections(
            xort_manifest, num_hidden_layers=cfg.num_hidden_layers
        )
        for li, stems in sorted(xort_weight_by_layer.items()):
            expected = _expected_qwen3_layer_stems(cfg, li)
            unexpected = sorted(stems - expected)
            if unexpected:
                raise ValueError(
                    f"Unsupported Qwen3 XORT projection stem(s) on layer {li} "
                    f"(layer_type={cfg.layer_types[li]!r}, is_moe={cfg.is_moe}): {unexpected}"
                )
        xort_layer_set = set(xort_manifest.layer_files)
        load_xort_layer_tensors_fn = load_xort_layer_tensors
        load_xort_linear_fn = load_xort_linear
        split_xort_q_fn = split_xort_q_proj_to_q_gate

    l5_weight_stems: set[str] = {
        f"model.{stem}" for stems in fused_by_layer.values() for stem in stems
    }
    l5_bias_stems: set[str] = {
        f"model.{stem}" for stems in l5_bias_by_layer.values() for stem in stems
    }
    xort_weight_stems: set[str] = {
        f"model.{stem}" for stems in xort_weight_by_layer.values() for stem in stems
    }
    xort_bias_stems: set[str] = {
        f"model.{stem}" for stems in xort_bias_by_layer.values() for stem in stems
    }
    if l5_weight_stems and xort_weight_stems:
        overlap = sorted(l5_weight_stems & xort_weight_stems)
        if overlap:
            raise ValueError(
                f"Conflicting l5_dir and xort_dir both cover projections: {overlap}"
            )

    all_layers_l5 = l5_manifest is not None and len(l5_layer_set) == cfg.num_hidden_layers
    all_layers_xort_full = (
        xort_manifest is not None
        and not cfg.is_moe
        and all(
            (fused_by_layer.get(li, set()) | xort_weight_by_layer.get(li, set()))
            == _expected_qwen3_layer_stems(cfg, li)
            for li in range(cfg.num_hidden_layers)
        )
    )

    # Relax 24 GB host-RAM guard when full-model L5/XORT checkpoint shrinks footprint to 2-4 bpw.
    if (
        not allow_oversubscribe
        and not (all_layers_l5 or all_layers_xort_full)
        and (cfg.num_experts >= 64 or cfg.hidden_size >= 5120)
    ):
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

    def _skip_overlay_kind(nk: str) -> str | None:
        if nk.endswith((".weight", ".scales", ".biases")):
            stem = nk.rsplit(".", 1)[0]
            if stem in l5_weight_stems:
                return "l5"
            if stem in xort_weight_stems:
                return "xort"
        elif nk.endswith(".bias"):
            stem = nk.rsplit(".", 1)[0]
            if stem in l5_bias_stems:
                return "l5"
            if stem in xort_bias_stems:
                return "xort"
        return None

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

    opened_base_shards: list[str] = []
    skipped_base_shards: list[str] = []
    skipped_base_l5_tensors = 0
    skipped_base_xort_tensors = 0
    loaded_base_tensors = 0

    try:
        for sp, hdr_keys in shard_headers:
            useful_pairs: list[tuple[str, str]] = []
            for rk in hdr_keys:
                nk = normalize_qwen3_weight_key(rk)
                if nk is None:
                    continue
                raw_keys_seen.append(rk)
                if cold_lm_head is not None and nk.startswith("lm_head."):
                    continue
                if nk.startswith("mtp.") and not load_mtp_tensors:
                    continue
                skip_kind = _skip_overlay_kind(nk)
                if skip_kind == "l5":
                    skipped_base_l5_tensors += 1
                    continue
                if skip_kind == "xort":
                    skipped_base_xort_tensors += 1
                    continue
                useful_pairs.append((rk, nk))

            if not useful_pairs:
                skipped_base_shards.append(Path(sp).name)
                continue

            opened_base_shards.append(Path(sp).name)
            loaded: dict[str, mx.array] = mx.load(sp)  # type: ignore[assignment]
            kept_eval: list[mx.array] = []
            for rk, nk in useful_pairs:
                tensor = loaded[rk]
                if nk.startswith("mtp."):
                    mtp_weights[nk] = tensor
                else:
                    norm_weights[nk] = tensor
                    kept_eval.append(tensor)
                    loaded_base_tensors += 1
            del loaded
            if kept_eval:
                mx.eval(*kept_eval)  # guard: allow-eval
            del kept_eval
            mx.clear_cache()

        eff_mtp_rel = cfg.mtp_file or (
            "optiq/mtp.safetensors" if (mdir / "optiq" / "mtp.safetensors").is_file() else None
        )
        if load_mtp_tensors and eff_mtp_rel:
            mtp_p = mdir / eff_mtp_rel
            if mtp_p.is_file():
                extra_mtp: dict[str, mx.array] = mx.load(str(mtp_p))  # type: ignore[assignment]
                for rk, tensor in extra_mtp.items():
                    nk = normalize_qwen3_weight_key(rk)
                    if nk is not None and nk.startswith("mtp."):
                        mtp_weights[nk] = tensor
                    elif rk.startswith("layers.") or rk in (
                        "fc.weight",
                        "fc.scales",
                        "fc.biases",
                        "norm.weight",
                        "pre_fc_norm_embedding.weight",
                        "pre_fc_norm_hidden.weight",
                    ):
                        mtp_weights["mtp." + rk] = tensor
                del extra_mtp
                mx.clear_cache()

        sample_nw = norm_weights.get("model.layers.0.post_attention_layernorm.weight")
        if sample_nw is None:
            sample_nw = norm_weights.get("model.layers.0.input_layernorm.weight")
        if sample_nw is None:
            sample_nw = norm_weights["model.norm.weight"]
        norm_add_one = detect_rmsnorm_add_one(raw_keys_seen, sample_nw)

        # Build authentic `FastQwen3Model` layer-by-layer so peak RAM stays flat
        model = FastQwen3Model.__new__(FastQwen3Model)
        nn.Module.__init__(model)
        model.cfg = cfg
        model.model_dir = mdir
        model.norm_add_one = bool(norm_add_one)
        model.enable_fusion = bool(enable_fusion)
        model.fp32_router = bool(fp32_router)
        model.vocab_remap = vocab_remap
        model.use_apple10_force_fused = detect_apple10_d256_force_fused()

        hidden = int(cfg.hidden_size)
        vocab_sz = int(cfg.vocab_size)
        emb_sc = norm_weights.get("model.embed_tokens.scales")
        if emb_sc is not None:
            wq = norm_weights.pop("model.embed_tokens.weight")
            norm_weights.pop("model.embed_tokens.scales")
            gs = hidden // int(emb_sc.shape[-1])
            bits = (int(wq.shape[-1]) * 32) // hidden
            model.embed_tokens = nn.QuantizedEmbedding(vocab_sz, hidden, group_size=gs, bits=bits)
            model.embed_tokens.weight = wq
            model.embed_tokens.scales = emb_sc.astype(mx.bfloat16)
            if "model.embed_tokens.biases" in norm_weights:
                model.embed_tokens.biases = norm_weights.pop("model.embed_tokens.biases").astype(
                    mx.bfloat16
                )
        elif quantize_bf16_bits is not None and hidden % quantize_group_size == 0:
            eb_bits = max(8, int(quantize_bf16_bits))
            ew = norm_weights.pop("model.embed_tokens.weight").astype(mx.bfloat16)
            wq, sc_e, bi_e = mx.quantize(ew, group_size=quantize_group_size, bits=eb_bits)
            del ew
            model.embed_tokens = nn.QuantizedEmbedding(
                vocab_sz, hidden, group_size=quantize_group_size, bits=eb_bits
            )
            model.embed_tokens.weight = wq
            model.embed_tokens.scales = sc_e
            model.embed_tokens.biases = bi_e
        else:
            model.embed_tokens = nn.Embedding(vocab_sz, hidden)
            model.embed_tokens.weight = norm_weights.pop("model.embed_tokens.weight").astype(
                mx.bfloat16
            )
        _materialize_module(model.embed_tokens)
        mx.clear_cache()

        built_layers: list[Qwen3DecoderBlock] = []
        loaded_l5_projections = 0
        loaded_xort_projections = 0
        overlay_layers = l5_layer_set | xort_layer_set
        for li in range(cfg.num_hidden_layers):
            layer_pfx = f"model.layers.{li}."
            if li in overlay_layers:
                l5_tensors = (
                    load_l5_layer_tensors(l5_manifest.root, li, l5_manifest.layer_files[li])
                    if (l5_manifest is not None and li in l5_layer_set)
                    else {}
                )
                xort_tensors = (
                    load_xort_layer_tensors_fn(
                        xort_manifest.root, li, xort_manifest.layer_files[li]
                    )
                    if (xort_manifest is not None and li in xort_layer_set)
                    else None
                )
                blk, n_proj_l5, n_proj_xort = _build_l5_decoder_block(
                    li,
                    cfg,
                    norm_weights,
                    l5_tensors,
                    l5_manifest,
                    norm_add_one=norm_add_one,
                    use_apple10_force_fused=model.use_apple10_force_fused,
                    enable_fusion=enable_fusion,
                    quantize_bf16_bits=quantize_bf16_bits,
                    quantize_group_size=quantize_group_size,
                    l5_backend=l5_backend,
                    fp32_router=fp32_router,
                    xort_tensors=xort_tensors,
                    xort_manifest=xort_manifest,
                    xort_load_fn=load_xort_linear_fn,
                    xort_split_q_fn=split_xort_q_fn,
                )
                del l5_tensors, xort_tensors
                loaded_l5_projections += n_proj_l5
                loaded_xort_projections += n_proj_xort
            else:
                blk = Qwen3DecoderBlock(
                    li,
                    cfg,
                    norm_weights,
                    norm_add_one=norm_add_one,
                    use_apple10_force_fused=model.use_apple10_force_fused,
                    enable_fusion=enable_fusion,
                    quantize_bf16_bits=quantize_bf16_bits,
                    quantize_group_size=quantize_group_size,
                    fp32_router=fp32_router,
                )
            _materialize_module(blk)
            built_layers.append(blk)
            for k in [k for k in norm_weights if k.startswith(layer_pfx)]:
                del norm_weights[k]
            mx.clear_cache()

        model.layers = built_layers

        model.norm = nn.RMSNorm(hidden, eps=cfg.rms_norm_eps)
        nw = norm_weights.pop("model.norm.weight").astype(mx.float32)  # guard: allow-fp32
        model.norm.weight = (nw + 1.0 if norm_add_one else nw).astype(mx.bfloat16)
        _materialize_module(model.norm)
        model._gdn_chunkwise_wy = "auto"

        model._cold_lm_head = None
        if (
            not cfg.tie_word_embeddings
            and cold_lm_head is not None
            and vocab_remap is not None
            and vocab_remap.vocab_size < vocab_sz
        ):
            model._cold_lm_head = cold_lm_head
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
                model.lm_head = sub
            else:
                sub_d = nn.Linear(hidden, vocab_remap.vocab_size, bias=False)
                sub_d.weight = sub_rows.weight.astype(mx.bfloat16)
                model.lm_head = sub_d
        elif not cfg.tie_word_embeddings and "lm_head.weight" in norm_weights:
            full_head = build_linear_from_weights(
                norm_weights,
                "lm_head",
                hidden,
                vocab_sz,
                quantize_bf16_bits=quantize_bf16_bits,
                quantize_group_size=quantize_group_size,
            )
            if vocab_remap is not None and vocab_remap.vocab_size < vocab_sz:
                model._cold_lm_head = full_head
                idx_arr = mx.array(vocab_remap.new_to_old, dtype=mx.int32)
                if isinstance(full_head, nn.QuantizedLinear):
                    sub = nn.QuantizedLinear(
                        hidden,
                        vocab_remap.vocab_size,
                        bias=False,
                        group_size=full_head.group_size,
                        bits=full_head.bits,
                    )
                    sub.weight = mx.take(full_head.weight, idx_arr, axis=0)
                    sub.scales = mx.take(full_head.scales, idx_arr, axis=0)
                    if getattr(full_head, "biases", None) is not None:
                        sub.biases = mx.take(full_head.biases, idx_arr, axis=0)
                    model.lm_head = sub
                else:
                    sub_d = nn.Linear(hidden, vocab_remap.vocab_size, bias=False)
                    sub_d.weight = mx.take(full_head.weight, idx_arr, axis=0)
                    model.lm_head = sub_d
            else:
                model.lm_head = full_head
        elif vocab_remap is not None and vocab_remap.vocab_size < vocab_sz:
            idx_arr = mx.array(vocab_remap.new_to_old, dtype=mx.int32)
            if isinstance(model.embed_tokens, nn.QuantizedEmbedding):
                sub = nn.QuantizedLinear(
                    hidden,
                    vocab_remap.vocab_size,
                    bias=False,
                    group_size=model.embed_tokens.group_size,
                    bits=model.embed_tokens.bits,
                )
                sub.weight = mx.take(model.embed_tokens.weight, idx_arr, axis=0)
                sub.scales = mx.take(model.embed_tokens.scales, idx_arr, axis=0)
                if getattr(model.embed_tokens, "biases", None) is not None:
                    sub.biases = mx.take(model.embed_tokens.biases, idx_arr, axis=0)
                model.lm_head = sub
            else:
                sub_d = nn.Linear(hidden, vocab_remap.vocab_size, bias=False)
                sub_d.weight = mx.take(model.embed_tokens.weight, idx_arr, axis=0)
                model.lm_head = sub_d
        else:
            model.lm_head = None

        if model.lm_head is not None:
            _materialize_module(model.lm_head)

        rot = cfg.rot_dims
        model._inv_freq = mx.array(
            [1.0 / (cfg.rope_theta ** (float(i) / float(rot))) for i in range(0, rot, 2)],
            dtype=mx.float32,  # guard: allow-fp32
        )
        mx.eval(model._inv_freq)  # guard: allow-eval

        model._mpp_state = install_qwen_mpp_linears(
            model,
            enabled=enable_mpp_linear,
            allow_w8a8=mpp_w8a8,
            apple10_nax=apple10_nax,
        )
        if l5_manifest is not None:
            model._l5_dir = l5_manifest.root
            model._l5_backend = str(l5_backend)
            model._l5_load_stats = {
                "format_version": l5_manifest.format_version,
                "kind": l5_manifest.kind,
                "box_bits": l5_manifest.box_bits,
                "symmetric": l5_manifest.symmetric,
                "use_subgain": l5_manifest.use_subgain,
                "input_transform": l5_manifest.input_transform,
                "backend": str(l5_backend),
                "loaded_l5_layers": sorted(l5_layer_set),
                "loaded_l5_layer_count": len(l5_layer_set),
                "loaded_l5_projection_count": loaded_l5_projections,
                "skipped_base_linear_tensor_count": skipped_base_l5_tensors,
                "loaded_base_tensor_count": loaded_base_tensors,
                "total_base_shards": len(shard_headers),
                "opened_base_shards": len(opened_base_shards),
                "opened_base_shard_names": opened_base_shards,
                "skipped_base_shards": skipped_base_shards,
            }
        else:
            model._l5_dir = None
            model._l5_backend = None
            model._l5_load_stats = None

        if xort_manifest is not None:
            model._xort_dir = xort_manifest.root
            model._xort_load_stats = {
                "format_version": xort_manifest.format_version,
                "codec": xort_manifest.codec,
                "kind": xort_manifest.kind,
                "L": xort_manifest.L,
                "loaded_xort_layers": sorted(xort_layer_set),
                "loaded_xort_layer_count": len(xort_layer_set),
                "loaded_xort_projection_count": loaded_xort_projections,
                "skipped_base_linear_tensor_count": skipped_base_xort_tensors,
                "loaded_base_tensor_count": loaded_base_tensors,
                "total_base_shards": len(shard_headers),
                "opened_base_shards": len(opened_base_shards),
                "opened_base_shard_names": opened_base_shards,
                "skipped_base_shards": skipped_base_shards,
            }
        else:
            model._xort_dir = None
            model._xort_load_stats = None
    except BaseException:
        if cold_lm_head is not None:
            cold_lm_head.close()
        raise

    del norm_weights
    gc.collect()
    mx.clear_cache()
    return model, mtp_weights


def load_qwen3_model_with_l5_dir(
    model_dir: str | Path,
    *,
    l5_dir: str | Path,
    l5_backend: str = "auto",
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
    fp32_router: bool = True,
) -> tuple[FastQwen3Model, dict[str, mx.array]]:
    """Stream-load `FastQwen3Model` from `model_dir` + `l5_dir`, skipping covered base linear weights."""
    return load_qwen3_model_with_overlays(
        model_dir,
        l5_dir=l5_dir,
        l5_backend=l5_backend,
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


def load_qwen3_model_with_xort_dir(
    model_dir: str | Path,
    *,
    xort_dir: str | Path,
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
    fp32_router: bool = True,
) -> tuple[FastQwen3Model, dict[str, mx.array]]:
    """Stream-load `FastQwen3Model` from `model_dir` + `xort_dir`, skipping covered base linear weights."""
    return load_qwen3_model_with_overlays(
        model_dir,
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


__all__ = [
    "load_qwen3_model_with_l5_dir",
    "load_qwen3_model_with_overlays",
    "load_qwen3_model_with_xort_dir",
]
