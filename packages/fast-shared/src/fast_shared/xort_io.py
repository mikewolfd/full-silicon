"""Zero-Spike Safetensors Persistence, Manifest Discovery & Adapters for XOR-Trellis (`xort_g128`).

Production persistence and `nn.Module` inference adapters for `2.250 bpw` XOR-Trellis
weights (`fs-9srx` / `fast_shared.xor_trellis_metal`):

  1. `XortLinear` (`nn.Module`) — drop-in dense linear projection calling `qmm_xor_trellis`,
     with `SpecBucketedLinearGroup` axis-0 fusion (`BucketableLinear`) and
     Qwen3.5 `q_proj` `[Q|Gate]` split/interleave helpers.
  2. `XortExpertProjection` & `FastXortSwitchGLUAdapter` (`nn.Module`) — drop-in MoE
     `_SwitchGLU` / `Gemma4SwitchGLU` replacement calling `gather_qmm_xor_trellis` with the
     OOM-safe `e_dim == 1 or avg_tok_per_exp >= 8.0` prefill/QMV guard, `forward_sorted()`,
     `exact=`, `act='swiglu'|'geglu'`, and Gemma-4 `(h, top_k_idx, top_k_w, singleton=...)`.
  3. Atomic layer-by-layer safetensors persistence (`XortLayerManifest`, `discover_xort_layer_files`,
     `save_xort_layer_safetensors`, `save_xort_model_dir`, `load_xort_layer_tensors`,
     `load_xort_linear`, `load_xort_switch_glu_adapter`, `install_xort_adapters_from_dir`)
     supporting `FastQwen3Model`, `Qwen4LanguageModel`, `FastGemma4Model` dict layers, and
     generic `nn.Module` decoder layers.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import errno
import json
import os
from pathlib import Path
import re
import stat
import struct
from typing import Any
import uuid

import mlx.core as mx
import mlx.nn as nn

from .gdn_kernels import permute_q_proj_rows_to_q_gate
from .kv_quant import (
    SpecBucketedLinearGroup,
    register_bucketable_linear,
)
from .moe_xort_mixed_metal import DEFAULT_FUSED_GU_MAX_M
from .xor_trellis_metal import (
    DEFAULT_XORT_L,
    DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    XORT_VALID_DEPTHS,
    gather_qmm_xor_trellis,
    qmm_xor_trellis,
    quantize_xor_trellis_weights,
    validate_xort_g128_tensors,
)
from .xort3_metal import (
    DEFAULT_XORT3_LDLQ_DAMP_FRAC,
    DEFAULT_XORT3_LDLQ_DIRECTION,
    DEFAULT_XORT3_PREFILL_DEQUANT_MIN_M,
    XORT3_CODEC_TAG,
    XORT3_L,
    _validate_ldlq_direction,
    qmm_xort3,
    quantize_xort3_weights,
    validate_xort3_g128_tensors,
)

XORT_MANIFEST_FILENAME: str = "xort_manifest.json"
XORT_MANIFEST_FORMAT_VERSION: int = 1
VALID_XORT_MANIFEST_KINDS: tuple[str, ...] = ("dense", "moe", "mixed")
XORT_CODEC_XORT2: str = "xort_g128"
XORT_CODEC_XORT3: str = XORT3_CODEC_TAG
VALID_XORT_CODECS: tuple[str, ...] = (XORT_CODEC_XORT2, XORT_CODEC_XORT3)
_MAX_XORT_MANIFEST_BYTES: int = 16 << 20
_MAX_XORT_HEADER_BYTES: int = 64 << 20
_XORT_LAYER_KEY_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")
_XORT_LAYER_STEM_RE = re.compile(r"^layers\.(0|[1-9][0-9]*)\.(.+)$")
_XORT_MOE_SUFFIXES: frozenset[str] = frozenset(
    {
        "mlp.switch_mlp.gate_up_proj",
        "mlp.switch_mlp.down_proj",
    }
)
_VALID_XORT_PROJECTION_SUFFIXES: frozenset[str] = frozenset(
    {
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_b",
        "linear_attn.in_proj_a",
        "linear_attn.out_proj",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "self_attn.qkv_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "mlp.gate_up_proj",
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
        *_XORT_MOE_SUFFIXES,
    }
)
_XORT_TENSOR_SUFFIXES: tuple[str, ...] = (".packed", ".meta", ".bias")


def _normalize_xort_codec(codec: str | None) -> str:
    if codec is None:
        return XORT_CODEC_XORT2
    norm = str(codec).strip().lower()
    if norm in VALID_XORT_CODECS:
        return norm
    raise ValueError(f"Unsupported XOR-Trellis codec={codec!r}; expected one of {VALID_XORT_CODECS}")


def _normalize_xort_glu_act(act: str) -> str:
    norm = str(act).strip().lower()
    if norm in ("swiglu", "silu"):
        return "swiglu"
    if norm in ("geglu", "gelu", "gelu_approx"):
        return "geglu"
    raise ValueError(
        f"Unsupported FastXortSwitchGLUAdapter act={act!r}; expected 'swiglu' or 'geglu'"
    )


def _lookup_xort_h_diag(h_diag_map: Mapping[str, Any] | None, stem: str) -> Any | None:
    if not h_diag_map:
        return None
    val = h_diag_map.get(stem)
    if val is not None:
        return val
    val = h_diag_map.get(f"model.{stem}")
    if val is not None:
        return val
    if stem.startswith("model."):
        val = h_diag_map.get(stem[len("model.") :])
        if val is not None:
            return val
    return None


def _unwrap_linear(mod: Any) -> nn.Module:
    if isinstance(mod, (XortLinear, Xort3Linear)):
        return mod
    return getattr(mod, "linear", mod)


def _extract_weight_and_bias(mod: Any) -> tuple[mx.array, mx.array | None]:
    m = _unwrap_linear(mod)
    bias = getattr(m, "bias", None)
    scales = getattr(m, "scales", None)
    if scales is not None and hasattr(m, "weight"):
        spec = getattr(m, "spec", None)
        if isinstance(spec, Mapping) and "bits" in spec and "group_size" in spec:
            gs = int(spec["group_size"])
            bits = int(spec["bits"])
            mode = str(spec.get("mode", "affine"))
        else:
            gs = int(getattr(m, "group_size", 64))
            bits = int(getattr(m, "bits", 4))
            mode = str(getattr(m, "mode", "affine"))
        w = mx.dequantize(
            m.weight,
            scales,
            getattr(m, "biases", None),
            group_size=gs,
            bits=bits,
            mode=mode,
        )
        return w, bias
    if hasattr(m, "weight"):
        return m.weight, bias
    raise ValueError(f"Unsupported linear/projection module for XOR-Trellis packing: {type(mod)!r}")


def _validate_rel_filename(rel: Any) -> str:
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
        raise ValueError(f"Invalid XOR-Trellis safetensors filename: {rel!r}")
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or p.suffix != ".safetensors" or p.name in ("", ".safetensors"):
        raise ValueError(f"Invalid XOR-Trellis safetensors filename: {rel!r}")
    return rel


def _ensure_within_root(root: Path, rel: str) -> Path:
    validated = _validate_rel_filename(rel)
    root_res = root.expanduser().resolve(strict=False)
    cur = root_res
    for part in Path(validated).parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Symlink rejected for XOR-Trellis safetensors path: {rel!r}")
    target_res = cur.resolve(strict=False)
    if not target_res.is_relative_to(root_res) or target_res == root_res:
        raise ValueError(f"XOR-Trellis safetensors path escapes manifest root: {rel!r}")
    return target_res


class XortLinear(nn.Module):
    """Drop-in dense linear projection backed by ``2.250 bpw`` ``xort_g128`` weights."""

    def __init__(
        self,
        packed: mx.array,
        meta: mx.array,
        *,
        k_dim: int,
        L: int = DEFAULT_XORT_L,
        bias: mx.array | None = None,
        lut_mode: str = "auto",
        prefill_dequant_min_m: int = DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    ) -> None:
        super().__init__()
        self.packed = packed
        self.meta = meta
        self.k_dim = int(k_dim)
        self.L = int(L)
        self.bias = bias
        self.lut_mode = str(lut_mode)
        self.prefill_dequant_min_m = int(prefill_dequant_min_m)

    @property
    def in_features(self) -> int:
        return self.k_dim

    @property
    def out_features(self) -> int:
        return int(self.packed.shape[-2])

    def bucket_spec_key(self) -> tuple[Any, ...]:
        return xort_linear_spec_key(self)

    @classmethod
    def concat_bucket(cls, mods: Sequence[Any]) -> nn.Module:
        return concat_compatible_xort_linears(mods)

    def __call__(self, x: mx.array) -> mx.array:
        y = qmm_xor_trellis(
            x,
            self.packed,
            self.meta,
            K=self.k_dim,
            L=self.L,
            lut_mode=self.lut_mode,
            prefill_dequant_min_m=self.prefill_dequant_min_m,
        )
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y

    @classmethod
    def from_linear(
        cls,
        linear: nn.Module,
        *,
        h_diag: Any | None = None,
        L: int = DEFAULT_XORT_L,
        n_alpha: int = 2,
        alpha_grid: tuple[float, ...] | None = None,
        lut_mode: str = "auto",
        prefill_dequant_min_m: int = DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    ) -> XortLinear:
        w, bias = _extract_weight_and_bias(linear)
        k_dim = int(w.shape[-1])
        packed, meta = quantize_xor_trellis_weights(
            w, h_diag=h_diag, L=L, n_alpha=n_alpha, alpha_grid=alpha_grid, return_stats=False
        )
        p_mx = packed if isinstance(packed, mx.array) else mx.array(packed, dtype=mx.uint32)
        m_mx = meta if isinstance(meta, mx.array) else mx.array(meta, dtype=mx.uint32)
        return cls(
            p_mx,
            m_mx,
            k_dim=k_dim,
            L=L,
            bias=bias,
            lut_mode=lut_mode,
            prefill_dequant_min_m=prefill_dequant_min_m,
        )


class Xort3Linear(nn.Module):
    """Drop-in dense linear projection backed by ``3.250 bpw`` ``xort3_g128`` (``FWHT=0``) weights."""

    def __init__(
        self,
        packed: mx.array,
        meta: mx.array,
        *,
        k_dim: int,
        bias: mx.array | None = None,
        prefill_dequant_min_m: int = DEFAULT_XORT3_PREFILL_DEQUANT_MIN_M,
    ) -> None:
        super().__init__()
        self.packed = packed
        self.meta = meta
        self.k_dim = int(k_dim)
        self.L = XORT3_L
        self.codec = XORT_CODEC_XORT3
        self.bias = bias
        self.prefill_dequant_min_m = int(prefill_dequant_min_m)

    @property
    def in_features(self) -> int:
        return self.k_dim

    @property
    def out_features(self) -> int:
        return int(self.packed.shape[-2])

    def bucket_spec_key(self) -> tuple[Any, ...]:
        return xort_linear_spec_key(self)

    @classmethod
    def concat_bucket(cls, mods: Sequence[Any]) -> nn.Module:
        return concat_compatible_xort_linears(mods)

    def __call__(self, x: mx.array) -> mx.array:
        y = qmm_xort3(
            x,
            self.packed,
            self.meta,
            K=self.k_dim,
            prefill_dequant_min_m=self.prefill_dequant_min_m,
        )
        if self.bias is not None:
            y = y + self.bias.astype(y.dtype)
        return y

    @classmethod
    def from_linear(
        cls,
        linear: nn.Module,
        *,
        H: Any | None = None,
        h_diag: Any | None = None,
        damp_frac: float = DEFAULT_XORT3_LDLQ_DAMP_FRAC,
        ldlq_direction: str | None = None,
        n_alpha: int = 2,
        alpha_grid: tuple[float, ...] | None = None,
        prefill_dequant_min_m: int = DEFAULT_XORT3_PREFILL_DEQUANT_MIN_M,
    ) -> Xort3Linear:
        eff_ldlq_dir = (
            DEFAULT_XORT3_LDLQ_DIRECTION
            if ldlq_direction is None
            else _validate_ldlq_direction(ldlq_direction)
        )
        w, bias = _extract_weight_and_bias(linear)
        k_dim = int(w.shape[-1])
        packed, meta = quantize_xort3_weights(
            w,
            H=H,
            h_diag=h_diag,
            damp_frac=damp_frac,
            n_alpha=n_alpha,
            alpha_grid=alpha_grid,
            return_stats=False,
            ldlq_direction=eff_ldlq_dir,
        )
        p_mx = packed if isinstance(packed, mx.array) else mx.array(packed, dtype=mx.uint32)
        m_mx = meta if isinstance(meta, mx.array) else mx.array(meta, dtype=mx.uint32)
        return cls(
            p_mx,
            m_mx,
            k_dim=k_dim,
            bias=bias,
            prefill_dequant_min_m=prefill_dequant_min_m,
        )


def _xort_linear_out_features(mod: nn.Module) -> int:
    if isinstance(mod, (XortLinear, Xort3Linear)):
        return int(mod.out_features)
    inner = getattr(mod, "linear", mod)
    if isinstance(inner, (XortLinear, Xort3Linear)):
        return int(inner.out_features)
    return int(inner.weight.shape[0])


def _slice_xort_linear_rows(
    lin: XortLinear | Xort3Linear, start: int, end: int
) -> XortLinear | Xort3Linear:
    """Slice contiguous output rows ``[start:end]`` of an ``XortLinear`` / ``Xort3Linear`` (``0.0 ULP``)."""
    p_sl = mx.contiguous(lin.packed[start:end])
    m_sl = mx.contiguous(lin.meta[start:end])
    b_sl = mx.contiguous(lin.bias[start:end]) if lin.bias is not None else None
    if isinstance(lin, Xort3Linear):
        return Xort3Linear(
            p_sl,
            m_sl,
            k_dim=lin.k_dim,
            bias=b_sl,
            prefill_dequant_min_m=lin.prefill_dequant_min_m,
        )
    return XortLinear(
        p_sl,
        m_sl,
        k_dim=lin.k_dim,
        L=lin.L,
        bias=b_sl,
        lut_mode=lin.lut_mode,
        prefill_dequant_min_m=lin.prefill_dequant_min_m,
    )


def _refresh_gemma4_dict_qkv_splits_xort(
    layer: dict[str, Any],
    qkv_xl: XortLinear | Xort3Linear,
    *,
    old_q_split: Any = None,
    old_kv_only: Any = None,
) -> None:
    """Refresh or invalidate Gemma-4 dict-layer ``q_proj_split`` / ``kv_proj_only`` after replacing ``qkv_proj``."""
    has_q_split = "q_proj_split" in layer and layer["q_proj_split"] is not None
    has_kv_only = "kv_proj_only" in layer and layer["kv_proj_only"] is not None
    for stale_cache in ("_mpp_i8_qkv_proj", "_mpp_i8_q_proj_split", "_mpp_i8_kv_proj_only"):
        layer.pop(stale_cache, None)
    if not (has_q_split or has_kv_only):
        return

    q_dim: int | None = None
    if old_q_split is not None:
        q_dim = _xort_linear_out_features(old_q_split)
    elif "n_q_heads" in layer and "head_dim" in layer:
        q_dim = int(layer["n_q_heads"]) * int(layer["head_dim"])
    elif old_kv_only is not None:
        q_dim = int(qkv_xl.out_features) - _xort_linear_out_features(old_kv_only)

    if q_dim is not None and 0 < q_dim < int(qkv_xl.out_features):
        if has_q_split:
            layer["q_proj_split"] = _slice_xort_linear_rows(qkv_xl, 0, q_dim)
        if has_kv_only:
            layer["kv_proj_only"] = _slice_xort_linear_rows(qkv_xl, q_dim, int(qkv_xl.out_features))
    else:
        layer.pop("q_proj_split", None)
        layer.pop("kv_proj_only", None)


def interleave_xort_q_gate_to_q_proj(
    q_rows: mx.array,
    gate_rows: mx.array,
    num_q_heads: int,
    head_dim: int,
) -> mx.array:
    """Exact inverse of `permute_q_proj_rows_to_q_gate`: interleave ``(q, gate)`` rows back to ``q_proj``."""
    out_half = int(num_q_heads) * int(head_dim)
    if int(q_rows.shape[0]) != out_half or int(gate_rows.shape[0]) != out_half:
        raise ValueError(
            f"Expected q/gate leading dim {out_half}, got {q_rows.shape} and {gate_rows.shape}"
        )
    if q_rows.shape != gate_rows.shape:
        raise ValueError(f"Mismatched q/gate shapes: {q_rows.shape} vs {gate_rows.shape}")
    tail = q_rows.shape[1:]
    q_r = q_rows.reshape((int(num_q_heads), 1, int(head_dim), *tail))
    g_r = gate_rows.reshape((int(num_q_heads), 1, int(head_dim), *tail))
    return mx.contiguous(mx.concatenate([q_r, g_r], axis=1).reshape((2 * out_half, *tail)))


def split_xort_q_proj_to_q_gate(
    lin: XortLinear | Xort3Linear,
    num_q_heads: int,
    head_dim: int,
) -> tuple[XortLinear | Xort3Linear, XortLinear | Xort3Linear]:
    """Split an interleaved Qwen3.5 ``XortLinear`` / ``Xort3Linear`` ``q_proj`` into ``(q_only, gate_only)``."""
    out_half = int(num_q_heads) * int(head_dim)
    if int(lin.out_features) != 2 * out_half:
        raise ValueError(
            f"Expected q_proj out_features={2 * out_half}, got {lin.out_features}"
        )
    pq, pg = permute_q_proj_rows_to_q_gate(lin.packed, int(num_q_heads), int(head_dim))
    mq, mg = permute_q_proj_rows_to_q_gate(lin.meta, int(num_q_heads), int(head_dim))
    if lin.bias is not None:
        bq, bg = permute_q_proj_rows_to_q_gate(lin.bias, int(num_q_heads), int(head_dim))
    else:
        bq, bg = None, None
    if isinstance(lin, Xort3Linear):
        return (
            Xort3Linear(
                pq, mq, k_dim=lin.k_dim, bias=bq, prefill_dequant_min_m=lin.prefill_dequant_min_m
            ),
            Xort3Linear(
                pg, mg, k_dim=lin.k_dim, bias=bg, prefill_dequant_min_m=lin.prefill_dequant_min_m
            ),
        )
    common = dict(
        k_dim=lin.k_dim,
        L=lin.L,
        lut_mode=lin.lut_mode,
        prefill_dequant_min_m=lin.prefill_dequant_min_m,
    )
    return XortLinear(pq, mq, bias=bq, **common), XortLinear(pg, mg, bias=bg, **common)


def xort_linear_spec_key(lin: XortLinear | Xort3Linear) -> tuple[Any, ...]:
    """Return a hashable spec key identifying axis-0 fusion compatibility for ``XortLinear`` / ``Xort3Linear``."""
    if isinstance(lin, Xort3Linear):
        return (
            "xort3",
            int(lin.k_dim),
            int(lin.L),
            int(lin.prefill_dequant_min_m),
            lin.bias is not None,
        )
    return (
        "xort",
        int(lin.k_dim),
        int(lin.L),
        str(lin.lut_mode),
        int(lin.prefill_dequant_min_m),
        lin.bias is not None,
    )


def concat_compatible_xort_linears(
    mods: Sequence[XortLinear | Xort3Linear],
) -> XortLinear | Xort3Linear:
    """Horizontally concatenate axis-0 rows of compatible ``XortLinear`` or ``Xort3Linear`` modules."""
    if not mods:
        raise ValueError("mods must be non-empty")
    if len(mods) == 1:
        return mods[0]
    first = mods[0]
    spec0 = xort_linear_spec_key(first)
    for m in mods[1:]:
        if xort_linear_spec_key(m) != spec0:
            raise ValueError("Cannot concatenate XortLinear/Xort3Linear modules with mismatched specs")
        if int(m.in_features) != int(first.in_features):
            raise ValueError(
                f"Cannot concatenate XortLinear/Xort3Linear modules with mismatched in_features: "
                f"{first.in_features} vs {m.in_features}"
            )
    p_cat = mx.contiguous(mx.concatenate([m.packed for m in mods], axis=0))
    m_cat = mx.contiguous(mx.concatenate([m.meta for m in mods], axis=0))
    if first.bias is not None:
        b_cat: mx.array | None = mx.contiguous(
            mx.concatenate([m.bias for m in mods if m.bias is not None], axis=0)
        )
        mx.eval(p_cat, m_cat, b_cat)  # guard: allow-eval
    else:
        b_cat = None
        mx.eval(p_cat, m_cat)  # guard: allow-eval
    if isinstance(first, Xort3Linear):
        return Xort3Linear(
            p_cat,
            m_cat,
            k_dim=first.k_dim,
            bias=b_cat,
            prefill_dequant_min_m=first.prefill_dequant_min_m,
        )
    return XortLinear(
        p_cat,
        m_cat,
        k_dim=first.k_dim,
        L=first.L,
        bias=b_cat,
        lut_mode=first.lut_mode,
        prefill_dequant_min_m=first.prefill_dequant_min_m,
    )


register_bucketable_linear(
    (XortLinear, Xort3Linear),
    spec_key_fn=xort_linear_spec_key,
    concat_fn=concat_compatible_xort_linears,
    out_features_fn=_xort_linear_out_features,
)


def _unwrap_group(grp: Any) -> SpecBucketedLinearGroup:
    inner = getattr(grp, "group", grp)
    if not isinstance(inner, SpecBucketedLinearGroup):
        raise TypeError(f"Expected SpecBucketedLinearGroup, got {type(grp)}")
    return inner


def _split_bucket_module(
    bucket_mod: nn.Module,
    sub_names: Sequence[str],
    stops: Sequence[int],
) -> dict[str, nn.Module]:
    """Split a fused bucket (`XortLinear`, `Xort3Linear`, `Linear`, or `QuantizedLinear`) into named submodules."""
    m = _unwrap_linear(bucket_mod)
    if not stops or len(sub_names) == 1:
        return {sub_names[0]: m}

    edges = [0, *(int(s) for s in stops), _xort_linear_out_features(m)]
    out: dict[str, nn.Module] = {}
    if isinstance(m, (XortLinear, Xort3Linear)):
        for nm, s0, s1 in zip(sub_names, edges[:-1], edges[1:]):
            out[nm] = _slice_xort_linear_rows(m, s0, s1)
        return out

    if isinstance(m, nn.QuantizedLinear):
        in_dims = (int(m.weight.shape[1]) * 32) // int(m.bits)
        has_qb = getattr(m, "biases", None) is not None
        has_lb = getattr(m, "bias", None) is not None
        for nm, s0, s1 in zip(sub_names, edges[:-1], edges[1:]):
            sub = nn.QuantizedLinear(
                in_dims, s1 - s0, bias=has_lb, group_size=int(m.group_size), bits=int(m.bits)
            )
            sub.weight = mx.contiguous(m.weight[s0:s1])
            sub.scales = mx.contiguous(m.scales[s0:s1])
            if has_qb:
                sub.biases = mx.contiguous(m.biases[s0:s1])
            if has_lb:
                sub.bias = mx.contiguous(m.bias[s0:s1])
            out[nm] = sub
        return out

    if isinstance(m, nn.Linear):
        in_dims = int(m.weight.shape[1])
        has_lb = getattr(m, "bias", None) is not None
        for nm, s0, s1 in zip(sub_names, edges[:-1], edges[1:]):
            sub_d = nn.Linear(in_dims, s1 - s0, bias=has_lb)
            sub_d.weight = mx.contiguous(m.weight[s0:s1])
            if has_lb:
                sub_d.bias = mx.contiguous(m.bias[s0:s1])
            out[nm] = sub_d
        return out

    raise TypeError(f"Unsupported bucket module type: {type(m)}")


def _unpack_group_to_named_modules(grp: Any) -> OrderedDict[str, nn.Module]:
    inner = _unwrap_group(grp)
    named: OrderedDict[str, nn.Module] = OrderedDict()
    for bucket_mod, (sub_names, stops) in zip(inner.buckets, inner._bucket_meta):
        parts = _split_bucket_module(bucket_mod, sub_names, stops)
        for nm in sub_names:
            named[nm] = parts[nm]
    ordered: OrderedDict[str, nn.Module] = OrderedDict()
    for nm in inner.names:
        ordered[nm] = named[nm]
    return ordered


class XortExpertProjection(nn.Module):
    """MoE 3D ``(E, N, K)`` expert projection backed by ``xort_g128`` weights."""

    def __init__(
        self,
        packed: mx.array,
        meta: mx.array,
        *,
        k_dim: int,
        L: int = DEFAULT_XORT_L,
        lut_mode: str = "auto",
        prefill_dequant_min_m: int = DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    ) -> None:
        super().__init__()
        self.packed = packed
        self.meta = meta
        self.k_dim = int(k_dim)
        self.L = int(L)
        self.lut_mode = str(lut_mode)
        self.prefill_dequant_min_m = int(prefill_dequant_min_m)

    @property
    def num_experts(self) -> int:
        return int(self.packed.shape[0])

    @property
    def out_features(self) -> int:
        return int(self.packed.shape[1])

    def __call__(
        self,
        x: mx.array,
        rhs_indices: mx.array,
        *,
        lhs_indices: mx.array | None = None,
        sorted_indices: bool = False,
    ) -> mx.array:
        return gather_qmm_xor_trellis(
            x,
            self.packed,
            self.meta,
            rhs_indices,
            K=self.k_dim,
            L=self.L,
            lhs_indices=lhs_indices,
            sorted_indices=sorted_indices,
            lut_mode=self.lut_mode,
            prefill_dequant_min_m=self.prefill_dequant_min_m,
        )

    @classmethod
    def from_weight(
        cls,
        weight: mx.array,
        *,
        h_diag: Any | None = None,
        L: int = DEFAULT_XORT_L,
        n_alpha: int = 2,
        alpha_grid: tuple[float, ...] | None = None,
        lut_mode: str = "auto",
        prefill_dequant_min_m: int = DEFAULT_XORT_PREFILL_DEQUANT_MIN_M,
    ) -> XortExpertProjection:
        k_dim = int(weight.shape[-1])
        packed, meta = quantize_xor_trellis_weights(
            weight, h_diag=h_diag, L=L, n_alpha=n_alpha, alpha_grid=alpha_grid, return_stats=False
        )
        p_mx = packed if isinstance(packed, mx.array) else mx.array(packed, dtype=mx.uint32)
        m_mx = meta if isinstance(meta, mx.array) else mx.array(meta, dtype=mx.uint32)
        return cls(
            p_mx,
            m_mx,
            k_dim=k_dim,
            L=L,
            lut_mode=lut_mode,
            prefill_dequant_min_m=prefill_dequant_min_m,
        )


class FastXortSwitchGLUAdapter(nn.Module):
    """Drop-in ``_SwitchGLU`` / ``Gemma4SwitchGLU`` replacement using ``XortExpertProjection`` (``fs-9srx``)."""

    def __init__(
        self,
        gate_up_proj: XortExpertProjection,
        down_proj: XortExpertProjection,
        *,
        act: str = "swiglu",
    ) -> None:
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj
        self._offload = None
        self.act = _normalize_xort_glu_act(act)

    def _apply_glu(self, gu: mx.array) -> mx.array:
        gate, up = mx.split(gu, 2, axis=-1)
        if self.act == "geglu":
            return (
                nn.gelu_approx(gate.astype(mx.float32)) * up.astype(mx.float32)  # guard: allow-fp32
            ).astype(gu.dtype)
        return (
            nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)  # guard: allow-fp32
        ).astype(gu.dtype)

    def forward_sorted(
        self, x: mx.array, experts: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Exact drop-in for ``_SwitchGLU.forward_sorted(x, experts)`` -> ``(down [M_tasks, 1, H], inv_order)``."""
        m_tasks = int(experts.size)
        if m_tasks == 0:
            return (
                mx.zeros((0, 1, self.down_proj.out_features), dtype=x.dtype),
                mx.zeros((0,), dtype=mx.uint32),
            )
        k_in = int(x.shape[-1])
        x_2d = x if x.ndim == 2 else x.reshape(-1, k_in)
        top_k = int(experts.shape[-1])
        flat_eids = experts.reshape(-1).astype(mx.uint32)
        order = mx.argsort(flat_eids)
        rhs = flat_eids[order].astype(mx.uint32)
        lhs = (order // top_k).astype(mx.uint32)
        gu = self.gate_up_proj(x_2d, rhs, lhs_indices=lhs, sorted_indices=True)
        act = self._apply_glu(gu)
        down_2d = self.down_proj(act, rhs, lhs_indices=None, sorted_indices=True)
        inv_order = mx.argsort(order).astype(mx.uint32)
        return down_2d[:, None, :], inv_order

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None = None,
        *,
        exact: bool = False,
        singleton: bool = False,
    ) -> mx.array:
        """Drop-in for ``_SwitchGLU(x, experts, exact=...)`` and ``Gemma4SwitchGLU(h, idx, w, singleton=...)``."""
        if singleton and x.ndim == 3 and int(x.shape[1]) > 1:
            cols = [
                self(
                    x[:, t : t + 1],
                    indices[:, t : t + 1],
                    None if scores is None else scores[:, t : t + 1],
                    exact=True,
                    singleton=False,
                )
                for t in range(int(x.shape[1]))
            ]
            return mx.concatenate(cols, axis=1)

        if int(indices.size) == 0:
            y = mx.zeros((*indices.shape, self.down_proj.out_features), dtype=x.dtype)
        elif exact or singleton:
            k_in = int(x.shape[-1])
            x_2d = x if x.ndim == 2 else x.reshape(-1, k_in)
            top_k = int(indices.shape[-1])
            idx_2d = indices.reshape(-1, top_k)
            m_tokens = int(idx_2d.shape[0])
            lhs_flat = mx.repeat(mx.arange(m_tokens, dtype=mx.uint32), top_k)
            rhs_flat = idx_2d.reshape(-1).astype(mx.uint32)
            gu = self.gate_up_proj(x_2d, rhs_flat, lhs_indices=lhs_flat, sorted_indices=False)
            act = self._apply_glu(gu)
            out_flat = self.down_proj(act, rhs_flat, lhs_indices=None, sorted_indices=False)
            y = out_flat.reshape(*indices.shape, self.down_proj.out_features)
        else:
            down, inv_order = self.forward_sorted(x, indices)
            y = down[inv_order].reshape(*indices.shape, self.down_proj.out_features)

        if scores is not None:
            return (
                mx.expand_dims(scores.astype(mx.float32), -1) * y.astype(mx.float32)  # guard: allow-fp32
            ).sum(axis=-2).astype(y.dtype)
        return y


_OMX_ADAPTER_TENSOR_FIELDS: tuple[str, ...] = (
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
)


class OmxXortSwitchGLUAdapter(nn.Module):
    """Drop-in ``_SwitchGLU`` / ``Gemma4SwitchGLU`` replacement backed by `oMX-XORT` (`fs-6h8e`).

    When ``prefill_min_toks_per_expert`` is ``None``, mixed / ``xort3_g128`` layers use
    ``eff_min_toks=16`` for per-expert routing (``8`` for uniform ``"none"``) while keeping the
    ``eff_min_m`` entry crossover anchored at ``8`` (``256`` on ``256E, top_k=8``
    ``xort3_g128``); passing an explicit ``int`` also scales ``eff_min_m`` directly (e.g.
    ``10**6`` still raises ``eff_min_m`` unless ``prefill_dequant_min_m`` is set explicitly).
    """

    is_omx_xort: bool = True

    def __init__(
        self,
        *,
        k_dim: int,
        interm_dim: int,
        num_experts: int,
        n_hot: int = 0,
        hot_format: str = "none",
        L: int = DEFAULT_XORT_L,
        act: str = "swiglu",
        gu_layout: str = "split",
        swiglu_limit: float = 7.0,
        swiglu_alpha: float = 1.702,
        gu_w_hot: mx.array | None = None,
        gu_s_hot: mx.array | None = None,
        gu_b_hot: mx.array | None = None,
        gu_xort_packed: mx.array | None = None,
        gu_xort_meta: mx.array | None = None,
        dn_w_hot: mx.array | None = None,
        dn_s_hot: mx.array | None = None,
        dn_b_hot: mx.array | None = None,
        dn_xort_packed: mx.array | None = None,
        dn_xort_meta: mx.array | None = None,
        gu_bias: mx.array | None = None,
        dn_bias: mx.array | None = None,
        prefill_dequant_min_m: int | None = None,
        prefill_min_toks_per_expert: int | None = None,
        prefill_dequant_max_bytes: int | None = None,
        group_decode_tasks: bool = False,
        fused_gu_max_m: int = DEFAULT_FUSED_GU_MAX_M,
    ) -> None:
        super().__init__()
        from .moe_xort_mixed_metal import (
            _validate_int_not_bool,
            can_single_launch_exact_omx,
            normalize_gu_layout,
            normalize_hot_format,
            normalize_moe_act,
            resolve_prefill_dequant_max_bytes,
            validate_prefill_min_toks_per_expert,
        )

        self._offload = None
        self._default_fused_gu_max_m = int(DEFAULT_FUSED_GU_MAX_M)
        self._can_single_launch_exact_omx = can_single_launch_exact_omx
        self.k_dim = int(k_dim)
        self.interm_dim = int(interm_dim)
        self.num_experts = int(num_experts)
        self.n_hot = int(n_hot)
        self.hot_format = normalize_hot_format(hot_format)
        self.L = int(L)
        self.act = normalize_moe_act(act)
        self.gu_layout = normalize_gu_layout(gu_layout)
        self.swiglu_limit = float(swiglu_limit)
        self.swiglu_alpha = float(swiglu_alpha)
        self.prefill_dequant_min_m = prefill_dequant_min_m
        self.prefill_min_toks_per_expert = (
            None
            if prefill_min_toks_per_expert is None
            else validate_prefill_min_toks_per_expert(prefill_min_toks_per_expert)
        )
        self.prefill_dequant_max_bytes = resolve_prefill_dequant_max_bytes(
            prefill_dequant_max_bytes,
            hot_format=self.hot_format,
            n_hot=self.n_hot,
        )
        self.group_decode_tasks = bool(group_decode_tasks)
        fgm = _validate_int_not_bool(fused_gu_max_m, "fused_gu_max_m")
        if fgm < 1:
            raise ValueError(f"fused_gu_max_m must be >= 1, got {fgm}")
        self.fused_gu_max_m = fgm

        tensors = {
            "gu_w_hot": gu_w_hot,
            "gu_s_hot": gu_s_hot,
            "gu_b_hot": gu_b_hot,
            "gu_xort_packed": gu_xort_packed,
            "gu_xort_meta": gu_xort_meta,
            "dn_w_hot": dn_w_hot,
            "dn_s_hot": dn_s_hot,
            "dn_b_hot": dn_b_hot,
            "dn_xort_packed": dn_xort_packed,
            "dn_xort_meta": dn_xort_meta,
            "gu_bias": gu_bias,
            "dn_bias": dn_bias,
        }
        # Store non-None tensors as module attributes so `module.parameters()` materializes them.
        for name in _OMX_ADAPTER_TENSOR_FIELDS:
            val = tensors[name]
            if val is not None:
                self[name] = val
        self._weights_cache: Any | None = None
        self._weights_cache_ids: tuple[int, ...] | None = None

    def as_weights(self) -> Any:
        from .moe_xort_mixed_metal import OmxXortMoEWeights

        vals = {name: self.get(name) for name in _OMX_ADAPTER_TENSOR_FIELDS}
        cur_ids = tuple(id(vals[name]) for name in _OMX_ADAPTER_TENSOR_FIELDS)
        if self._weights_cache is None or self._weights_cache_ids != cur_ids:
            self._weights_cache = OmxXortMoEWeights(
                k_dim=self.k_dim,
                interm_dim=self.interm_dim,
                num_experts=self.num_experts,
                n_hot=self.n_hot,
                hot_format=self.hot_format,
                L=self.L,
                act=self.act,
                gu_layout=self.gu_layout,
                swiglu_limit=self.swiglu_limit,
                swiglu_alpha=self.swiglu_alpha,
                gu_w_hot=vals["gu_w_hot"],
                gu_s_hot=vals["gu_s_hot"],
                gu_b_hot=vals["gu_b_hot"],
                gu_xort_packed=vals["gu_xort_packed"],
                gu_xort_meta=vals["gu_xort_meta"],
                dn_w_hot=vals["dn_w_hot"],
                dn_s_hot=vals["dn_s_hot"],
                dn_b_hot=vals["dn_b_hot"],
                dn_xort_packed=vals["dn_xort_packed"],
                dn_xort_meta=vals["dn_xort_meta"],
                gu_bias=vals["gu_bias"],
                dn_bias=vals["dn_bias"],
            )
            self._weights_cache_ids = cur_ids
        return self._weights_cache

    def forward_sorted(self, x: mx.array, experts: mx.array) -> tuple[mx.array, mx.array]:
        m_tasks = int(experts.size)
        if m_tasks == 0:
            return (
                mx.zeros((0, 1, self.k_dim), dtype=x.dtype),
                mx.zeros((0,), dtype=mx.uint32),
            )
        w = self.as_weights()
        out = w(
            x,
            experts,
            scores=None,
            fused_gu_max_m=self.fused_gu_max_m,
            group_decode_tasks=self.group_decode_tasks,
            prefill_dequant_min_m=self.prefill_dequant_min_m,
            prefill_min_toks_per_expert=self.prefill_min_toks_per_expert,
            prefill_dequant_max_bytes=self.prefill_dequant_max_bytes,
        )
        return out.reshape(m_tasks, 1, self.k_dim), mx.arange(m_tasks, dtype=mx.uint32)

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        scores: mx.array | None = None,
        *,
        exact: bool = False,
        singleton: bool = False,
    ) -> mx.array:
        if int(indices.size) == 0:
            y = mx.zeros((*indices.shape, self.k_dim), dtype=x.dtype)
        else:
            w = self.as_weights()
            top_k = int(indices.shape[-1])
            idx_2d = indices.reshape(-1, top_k)
            m_tokens = int(idx_2d.shape[0])
            if exact or singleton:
                m_tasks = int(idx_2d.size)
                can_single_launch_exact = (
                    exact
                    and not singleton
                    and self._can_single_launch_exact_omx(
                        mx, weights=w, x_dtype=x.dtype, m_tasks=m_tasks
                    )
                )
                if m_tokens > 1 and not can_single_launch_exact:
                    x_2d = x if x.ndim == 2 else x.reshape(-1, self.k_dim)
                    row_fused_gu_max_m = max(self._default_fused_gu_max_m, top_k)
                    rows = [
                        w(
                            x_2d[t : t + 1],
                            idx_2d[t : t + 1],
                            scores=None,
                            fused_gu_max_m=row_fused_gu_max_m,
                            group_decode_tasks=False,
                            prefill_dequant_min_m=m_tokens + 1,
                            prefill_min_toks_per_expert=self.prefill_min_toks_per_expert,
                            prefill_dequant_max_bytes=self.prefill_dequant_max_bytes,
                        )
                        for t in range(m_tokens)
                    ]
                    y = mx.concatenate(rows, axis=0).reshape(*indices.shape, self.k_dim)
                else:
                    # Ungrouped Metal fused-GU + down QMV kernels parallelize independently along
                    # grid.y (decode_routes=None), giving 0.0 ULP parity with the per-row B-loop.
                    y = w(
                        x,
                        indices,
                        scores=None,
                        fused_gu_max_m=max(self._default_fused_gu_max_m, m_tasks),
                        group_decode_tasks=False,
                        prefill_dequant_min_m=m_tokens + 1,
                        prefill_min_toks_per_expert=self.prefill_min_toks_per_expert,
                        prefill_dequant_max_bytes=self.prefill_dequant_max_bytes,
                    )
            else:
                y = w(
                    x,
                    indices,
                    scores=None,
                    fused_gu_max_m=self.fused_gu_max_m,
                    group_decode_tasks=self.group_decode_tasks,
                    prefill_dequant_min_m=self.prefill_dequant_min_m,
                    prefill_min_toks_per_expert=self.prefill_min_toks_per_expert,
                    prefill_dequant_max_bytes=self.prefill_dequant_max_bytes,
                )

        if scores is not None:
            return (
                mx.expand_dims(scores.astype(mx.float32), -1) * y.astype(mx.float32)  # guard: allow-fp32
            ).sum(axis=-2).astype(y.dtype)
        return y


@dataclass(frozen=True)
class XortLayerManifest:
    """Validated metadata and per-layer safetensors map discovered in an ``xort_dir``."""

    root: Path
    format_version: int = XORT_MANIFEST_FORMAT_VERSION
    kind: str = "dense"
    L: int = DEFAULT_XORT_L
    layer_files: dict[int, str] = field(default_factory=dict)
    k_dims: dict[str, int] = field(default_factory=dict)
    extra_metadata: dict[str, Any] = field(default_factory=dict)
    codec: str = XORT_CODEC_XORT2
    codecs: dict[str, str] = field(default_factory=dict)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key {k!r}")
        obj[k] = v
    return obj


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is disallowed")


def _open_regular_nofollow(path: Path, *, label: str) -> tuple[int, int]:
    """Open a regular, non-symlink file with ``O_NOFOLLOW`` and return ``(fd, size_bytes)``."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing {label}: {path}") from exc
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EMLINK):
            raise ValueError(f"Symlink rejected for {label}: {path.name!r}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular file for {label}: {path.name!r}")
        return fd, int(st.st_size)
    except BaseException:
        os.close(fd)
        raise


def _read_xort_manifest_json(root: Path) -> dict[str, Any]:
    mp = root / XORT_MANIFEST_FILENAME
    fd, file_size = _open_regular_nofollow(mp, label=f"{XORT_MANIFEST_FILENAME} in {root}")
    try:
        if file_size > _MAX_XORT_MANIFEST_BYTES:
            raise ValueError(
                f"Manifest {XORT_MANIFEST_FILENAME} in {root} exceeds size limit "
                f"({_MAX_XORT_MANIFEST_BYTES} B)"
            )
        with os.fdopen(fd, "rb") as fp:
            fd = -1
            data = fp.read(_MAX_XORT_MANIFEST_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > _MAX_XORT_MANIFEST_BYTES:
        raise ValueError(
            f"Manifest {XORT_MANIFEST_FILENAME} in {root} exceeds size limit "
            f"({_MAX_XORT_MANIFEST_BYTES} B)"
        )
    try:
        raw = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {mp}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid {XORT_MANIFEST_FILENAME} in {root}: expected JSON object")
    return raw


def _validate_int_not_bool(value: Any, field_name: str, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Invalid {field_name}={value!r} in {context}: expected integer")
    return int(value)


def _parse_xort_layer_index(raw_key: Any, context: str) -> int:
    if isinstance(raw_key, str) and _XORT_LAYER_KEY_RE.fullmatch(raw_key) is not None:
        return int(raw_key)
    raise ValueError(f"Invalid layer index {raw_key!r} in {context}")


def _validate_xort_layer_bounds(
    layer_indices: Iterable[int],
    num_hidden_layers: int | None,
    *,
    label: str = "XOR-Trellis manifest",
) -> None:
    if num_hidden_layers is not None:
        if isinstance(num_hidden_layers, bool) or not isinstance(num_hidden_layers, int) or num_hidden_layers < 0:
            raise ValueError(f"Invalid num_hidden_layers={num_hidden_layers!r}")
    bad: list[int] = []
    for raw_li in layer_indices:
        if isinstance(raw_li, bool) or not isinstance(raw_li, int) or raw_li < 0:
            raise ValueError(f"Invalid layer index {raw_li!r} in {label}")
        if num_hidden_layers is not None and raw_li >= num_hidden_layers:
            bad.append(int(raw_li))
    if bad:
        raise ValueError(
            f"{label} contains layer indices out of range [0, {num_hidden_layers}): {sorted(set(bad))}"
        )


def discover_xort_layer_files(
    xort_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    num_hidden_layers: int | None = None,
) -> XortLayerManifest:
    """Discover and validate ``xort_manifest.json`` and per-layer safetensors files.

    Both the manifest and every referenced layer file must be regular files contained
    within ``xort_dir``; symlinks inside the overlay directory are rejected.
    """
    root = Path(xort_dir).expanduser().resolve()
    mp = root / XORT_MANIFEST_FILENAME
    raw = _read_xort_manifest_json(root)
    fmt_ver = _validate_int_not_bool(
        raw.get("format_version", XORT_MANIFEST_FORMAT_VERSION),
        "format_version",
        str(mp),
    )
    if fmt_ver != XORT_MANIFEST_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported xort manifest format_version={fmt_ver} in {mp}; "
            f"expected {XORT_MANIFEST_FORMAT_VERSION}"
        )
    raw_kind = raw.get("kind", "dense")
    if not isinstance(raw_kind, str) or raw_kind not in VALID_XORT_MANIFEST_KINDS:
        raise ValueError(f"Unsupported xort manifest kind={raw_kind!r}")
    kind = raw_kind
    if "codec" in raw:
        if raw["codec"] is None or not isinstance(raw["codec"], str):
            raise ValueError(f"Invalid 'codec': {raw['codec']!r} in {mp}")
        codec = _normalize_xort_codec(raw["codec"])
    else:
        codec = XORT_CODEC_XORT2
    if "codecs" in raw:
        raw_codecs = raw["codecs"]
        if not isinstance(raw_codecs, dict):
            raise ValueError(f"Invalid 'codecs' field in {mp}: expected JSON object")
        codecs: dict[str, str] = {}
        for k, v in raw_codecs.items():
            if not isinstance(k, str) or not k:
                raise ValueError(f"Invalid codec key {k!r} in {mp}")
            if v is None or not isinstance(v, str):
                raise ValueError(f"Invalid codec entry for {k!r} in {mp}")
            codecs[k] = _normalize_xort_codec(v)
    else:
        codecs = {}
    default_l = XORT3_L if codec == XORT_CODEC_XORT3 else DEFAULT_XORT_L
    depth = _validate_int_not_bool(raw.get("L", default_l), "L", str(mp))
    if codec == XORT_CODEC_XORT3 and depth != XORT3_L:
        raise ValueError(
            f"Unsupported L={depth} for codec={XORT_CODEC_XORT3!r} in {mp}; expected L={XORT3_L}"
        )
    if codec == XORT_CODEC_XORT2 and depth not in XORT_VALID_DEPTHS:
        raise ValueError(
            f"Unsupported L={depth} for codec={XORT_CODEC_XORT2!r} in {mp}; expected one of {XORT_VALID_DEPTHS}"
        )
    raw_files = raw.get("layer_files")
    if not isinstance(raw_files, dict) or not raw_files:
        raise ValueError(f"Missing or empty 'layer_files' map in {mp}")
    parsed_files: dict[int, str] = {}
    for k, v in raw_files.items():
        li = _parse_xort_layer_index(k, str(mp))
        if li in parsed_files:
            raise ValueError(f"Duplicate layer index {li} in {mp}")
        rel = _validate_rel_filename(v)
        fp = _ensure_within_root(root, rel)
        fd, _ = _open_regular_nofollow(fp, label=f"XOR-Trellis layer {li} safetensors file")
        os.close(fd)
        parsed_files[li] = rel
    if layers is not None:
        want = {_validate_int_not_bool(i, "layers", str(mp)) for i in layers}
        parsed_files = {li: rel for li, rel in parsed_files.items() if li in want}
    _validate_xort_layer_bounds(parsed_files.keys(), num_hidden_layers)
    k_dims: dict[str, int] = {}
    if "k_dims" in raw:
        raw_kdims = raw["k_dims"]
        if not isinstance(raw_kdims, dict):
            raise ValueError(f"Invalid 'k_dims' field in {mp}: expected JSON object")
        for k, v in raw_kdims.items():
            if not isinstance(k, str) or not k:
                raise ValueError(f"Invalid k_dims key {k!r} in {mp}")
            kv = _validate_int_not_bool(v, f"k_dims[{k!r}]", str(mp))
            if kv <= 0:
                raise ValueError(f"Invalid k_dims[{k!r}]={kv} in {mp}: expected positive integer")
            k_dims[k] = kv
    raw_extra = raw.get("extra_metadata")
    if raw_extra is None:
        extra_metadata: dict[str, Any] = {}
    elif isinstance(raw_extra, dict):
        extra_metadata = dict(raw_extra)
    else:
        raise ValueError(f"Invalid 'extra_metadata' field in {mp}: expected JSON object")
    return XortLayerManifest(
        root=root,
        format_version=fmt_ver,
        kind=kind,
        L=depth,
        layer_files=dict(sorted(parsed_files.items())),
        k_dims=k_dims,
        extra_metadata=extra_metadata,
        codec=codec,
        codecs=codecs,
    )


def inspect_xort_safetensor_header_keys(
    path: str | Path,
    *,
    root: Path | None = None,
) -> set[str]:
    """Read and validate only the safetensors JSON header via ``O_NOFOLLOW`` (``0`` tensor bytes).

    When ``root`` is given, resolves ``root`` without resolving ``path``'s leaf or in-root
    subdirectories so symlinked/unresolved roots (e.g. ``/tmp``) work while in-root symlinks
    and path escapes are still rejected.
    """
    fp_exp = Path(os.path.abspath(str(Path(path).expanduser())))
    if root is not None:
        root_exp = Path(root).expanduser()
        root_abs = Path(os.path.abspath(str(root_exp)))
        root_res = root_exp.resolve(strict=False)
        rel_obj: Path | None = None
        for base in (root_res, root_abs):
            try:
                rel_obj = fp_exp.relative_to(base)
                break
            except ValueError:
                continue
        if rel_obj is None:
            for anc in reversed(fp_exp.parents):
                if anc.resolve(strict=False) == root_res:
                    rel_obj = fp_exp.relative_to(anc)
                    break
        if rel_obj is None:
            raise ValueError(f"XOR-Trellis safetensors path escapes manifest root: {path}")
        fp = _ensure_within_root(root_res, rel_obj.as_posix())
    else:
        fp = fp_exp
    fd, file_size = _open_regular_nofollow(fp, label="XOR-Trellis safetensors file")
    try:
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw_len = handle.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"Truncated safetensors header in {fp}")
            hdr_len = int(struct.unpack("<Q", raw_len)[0])
            if hdr_len <= 0 or hdr_len > _MAX_XORT_HEADER_BYTES or 8 + hdr_len > file_size:
                raise ValueError(f"Invalid safetensors header length ({hdr_len}) in {fp}")
            hdr_bytes = handle.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                raise ValueError(f"Truncated safetensors header payload in {fp}")
    finally:
        if fd >= 0:
            os.close(fd)
    try:
        hdr = json.loads(
            hdr_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt safetensors header JSON in {fp}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"Invalid safetensors header in {fp}: expected JSON object")
    payload_size = file_size - 8 - hdr_len
    keys: set[str] = set()
    for raw_k, entry in hdr.items():
        if raw_k == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Corrupt safetensors header entry for {raw_k!r} in {fp}")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str) or not dtype:
            raise ValueError(f"Corrupt safetensors dtype for {raw_k!r} in {fp}")
        if not isinstance(shape, list) or any(
            isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape
        ):
            raise ValueError(f"Corrupt safetensors shape for {raw_k!r} in {fp}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > payload_size
        ):
            raise ValueError(f"Corrupt safetensors data_offsets for {raw_k!r} in {fp}")
        keys.add(str(raw_k))
    return keys


def discover_xort_layer_projections(
    manifest: XortLayerManifest,
    *,
    num_hidden_layers: int | None = None,
) -> tuple[dict[int, set[str]], dict[int, set[str]]]:
    """Inspect layer safetensors headers (``0`` tensor bytes) and validate every projection key.

    Returns ``(weight_stems_by_layer, bias_stems_by_layer)`` with canonical ``layers.{li}...``
    stems. Fails closed on out-of-range layers, path escapes/symlinks, corrupt headers,
    unpaired ``.packed``/``.meta`` tensors, orphan ``.bias`` tensors, incomplete ``switch_mlp``
    pairs, unrecognized projection stems (never allowing non-linear tensors such as ``A_log``,
    ``dt_bias``, ``conv1d``, ``norm``, ``router``/``gate``, ``embed_tokens``, or ``lm_head``),
    or mismatched ``k_dims``/``codecs`` entries.
    """
    _validate_xort_layer_bounds(manifest.layer_files.keys(), num_hidden_layers)
    root_res = manifest.root.expanduser().resolve(strict=False)
    weight_by_layer: dict[int, set[str]] = {}
    bias_by_layer: dict[int, set[str]] = {}
    for li, rel in sorted(manifest.layer_files.items()):
        fp = _ensure_within_root(root_res, rel)
        hdr_keys = inspect_xort_safetensor_header_keys(fp, root=root_res)
        expected_pfx = f"layers.{li}."
        packed_stems: set[str] = set()
        meta_stems: set[str] = set()
        bias_stems: set[str] = set()
        for raw_k in hdr_keys:
            if not raw_k.startswith(expected_pfx):
                raise ValueError(
                    f"XOR-Trellis layer {li} safetensors file {fp} contains mismatched key {raw_k!r}"
                )
            matched_suffix: str | None = None
            for suf in _XORT_TENSOR_SUFFIXES:
                if raw_k.endswith(suf):
                    matched_suffix = suf
                    break
            if matched_suffix is None:
                raise ValueError(
                    f"XOR-Trellis layer {li} safetensors file {fp} contains unexpected tensor key "
                    f"{raw_k!r}; expected suffix in {_XORT_TENSOR_SUFFIXES}"
                )
            stem = raw_k[: -len(matched_suffix)]
            rel_stem = stem[len(expected_pfx) :]
            if rel_stem not in _VALID_XORT_PROJECTION_SUFFIXES:
                raise ValueError(
                    f"XOR-Trellis layer {li} safetensors file {fp} contains unsupported projection "
                    f"key {raw_k!r} (stem {stem!r})"
                )
            if matched_suffix == ".packed":
                packed_stems.add(stem)
            elif matched_suffix == ".meta":
                meta_stems.add(stem)
            else:
                bias_stems.add(stem)
        if not packed_stems:
            raise ValueError(f"XOR-Trellis layer {li} safetensors file {fp} has no '*.packed' tensors")
        missing_meta = sorted(packed_stems - meta_stems)
        missing_packed = sorted(meta_stems - packed_stems)
        orphan_bias = sorted(bias_stems - packed_stems)
        if missing_meta or missing_packed or orphan_bias:
            raise ValueError(
                f"XOR-Trellis layer {li} safetensors file {fp} has incomplete projection tensors "
                f"(missing_meta={missing_meta}, missing_packed={missing_packed}, orphan_bias={orphan_bias})"
            )
        gu_stem = f"{expected_pfx}mlp.switch_mlp.gate_up_proj"
        dn_stem = f"{expected_pfx}mlp.switch_mlp.down_proj"
        if (gu_stem in packed_stems) != (dn_stem in packed_stems):
            raise ValueError(
                f"XOR-Trellis layer {li} safetensors file {fp} must provide both "
                f"{gu_stem!r} and {dn_stem!r}"
            )
        if gu_stem in packed_stems:
            gu_codec = _normalize_xort_codec(manifest.codecs.get(gu_stem, manifest.codec))
            dn_codec = _normalize_xort_codec(manifest.codecs.get(dn_stem, manifest.codec))
            if gu_codec != dn_codec:
                raise ValueError(
                    f"Mixed gate_up/down XOR-Trellis codecs on layer {li}: "
                    f"{gu_stem}={gu_codec!r} != {dn_stem}={dn_codec!r}"
                )
            if gu_codec == XORT_CODEC_XORT3 and manifest.kind not in ("moe", "mixed"):
                raise ValueError(
                    f"xort3_g128 is not supported for MoE switch_mlp projection {gu_stem!r} "
                    f"with manifest.kind={manifest.kind!r}; expected 'moe' or 'mixed'"
                )
        weight_by_layer[li] = packed_stems
        bias_by_layer[li] = bias_stems

    for map_name, entries in (("k_dims", manifest.k_dims), ("codecs", manifest.codecs)):
        for raw_stem in entries:
            m = _XORT_LAYER_STEM_RE.fullmatch(str(raw_stem))
            if m is None or m.group(2) not in _VALID_XORT_PROJECTION_SUFFIXES:
                raise ValueError(
                    f"XOR-Trellis manifest {map_name} contains unsupported projection key {raw_stem!r}"
                )
            s_li = int(m.group(1))
            if num_hidden_layers is not None and s_li >= num_hidden_layers:
                raise ValueError(
                    f"XOR-Trellis manifest {map_name} key {raw_stem!r} layer index {s_li} "
                    f"out of range [0, {num_hidden_layers})"
                )
            if s_li in weight_by_layer and raw_stem not in weight_by_layer[s_li]:
                raise ValueError(
                    f"XOR-Trellis manifest {map_name} references missing projection {raw_stem!r} "
                    f"not present in layer {s_li} safetensors file"
                )
    return weight_by_layer, bias_by_layer


def _strip_known_layer_key_prefix(raw_key: str) -> str:
    for pfx in ("language_model.model.", "model.language_model.", "model."):
        if raw_key.startswith(pfx):
            return raw_key[len(pfx) :]
    return raw_key


def _match_overlay_skipped_base_keys(
    weight_by_layer: Mapping[int, set[str]],
    bias_by_layer: Mapping[int, set[str]],
    base_keys: Iterable[str],
    *,
    architecture: str = "generic",
) -> set[str]:
    """Return the exact subset of ``base_keys`` replaced by validated overlay projection stems."""
    if architecture not in ("generic", "qwen3", "qwen4", "gemma4"):
        raise ValueError(
            f"Unsupported architecture={architecture!r}; "
            "expected one of ('generic', 'qwen3', 'qwen4', 'gemma4')"
        )
    weight_suffixes = (
        (".weight", ".scales", ".biases")
        if architecture in ("qwen3", "gemma4")
        else (".weight", ".scales", ".biases", ".weight_scale_inv")
    )
    expanded_weights: dict[int, set[str]] = {}
    expanded_biases: dict[int, set[str]] = {}
    moe_layers: set[int] = set()
    for li, stems in weight_by_layer.items():
        pfx = f"layers.{li}."
        w_fields: set[str] = set()
        for stem in stems:
            if not stem.startswith(pfx):
                continue
            rel = stem[len(pfx) :]
            if rel not in _VALID_XORT_PROJECTION_SUFFIXES:
                continue
            if rel in _XORT_MOE_SUFFIXES:
                if f"{pfx}mlp.switch_mlp.gate_up_proj" in stems and f"{pfx}mlp.switch_mlp.down_proj" in stems:
                    moe_layers.add(li)
                continue
            if architecture == "gemma4":
                if rel == "self_attn.qkv_proj":
                    w_fields.update(("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"))
                elif rel == "mlp.gate_up_proj":
                    w_fields.update(("mlp.gate_proj", "mlp.up_proj"))
                elif rel in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):
                    w_fields.add(rel)
            else:
                w_fields.add(rel)
        expanded_weights[li] = w_fields
        b_fields: set[str] = set()
        for stem in bias_by_layer.get(li, ()):
            if stem.startswith(pfx):
                rel = stem[len(pfx) :]
                if rel in w_fields:
                    b_fields.add(rel)
        expanded_biases[li] = b_fields

    skipped: set[str] = set()
    for raw_key in base_keys:
        canon = _strip_known_layer_key_prefix(raw_key)
        m = _XORT_LAYER_STEM_RE.fullmatch(canon)
        if m is None:
            continue
        li = int(m.group(1))
        field = m.group(2)
        if li in moe_layers:
            if architecture == "gemma4" and field.startswith("experts."):
                skipped.add(raw_key)
                continue
            if architecture in ("generic", "qwen4") and field.startswith(("mlp.switch_mlp.", "mlp.experts.")):
                skipped.add(raw_key)
                continue
        w_fields = expanded_weights.get(li)
        if not w_fields:
            continue
        if field.endswith(weight_suffixes):
            if field.rsplit(".", 1)[0] in w_fields:
                skipped.add(raw_key)
        elif field.endswith(".bias"):
            if field.rsplit(".", 1)[0] in expanded_biases.get(li, ()):
                skipped.add(raw_key)
    return skipped


def xort_manifest_skip_keys(
    manifest: XortLayerManifest,
    base_keys: Iterable[str],
    *,
    num_hidden_layers: int | None = None,
    architecture: str = "generic",
) -> set[str]:
    """Return the exact subset of ``base_keys`` safely skippable because ``manifest`` replaces them.

    Never skips a tensor unless the validated overlay safetensors header contains its complete
    replacement (paired ``.packed`` + ``.meta``, and both ``gate_up_proj`` + ``down_proj`` for
    MoE ``switch_mlp``). Never skips ``A_log``, ``dt_bias``, ``conv1d``, norms, routers/gates,
    ``embed_tokens``, ``lm_head``, or ``shared_expert`` unless explicitly present in the overlay.
    """
    weight_by_layer, bias_by_layer = discover_xort_layer_projections(
        manifest, num_hidden_layers=num_hidden_layers
    )
    return _match_overlay_skipped_base_keys(
        weight_by_layer, bias_by_layer, base_keys, architecture=architecture
    )


def save_xort_layer_safetensors(
    xort_dir: str | Path,
    layer_idx: int,
    tensors: Mapping[str, mx.array],
    *,
    filename: str | None = None,
    codec: str | None = None,
    metadata: Mapping[str, str] | None = None,
) -> str:
    root = Path(xort_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    rel = _validate_rel_filename(filename or f"layer_{int(layer_idx):02d}.safetensors")
    target = _ensure_within_root(root, rel)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp.safetensors")
    meta_dict: dict[str, str] = {}
    if metadata is not None:
        meta_dict.update({str(k): str(v) for k, v in metadata.items()})
    if codec is not None:
        meta_dict["codec"] = _normalize_xort_codec(codec)
    try:
        if meta_dict:
            mx.save_safetensors(str(tmp), dict(tensors), metadata=meta_dict)
        else:
            mx.save_safetensors(str(tmp), dict(tensors))
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return rel


def load_xort_layer_tensors(
    xort_dir: str | Path,
    layer_idx: int,
    rel_file: str,
) -> dict[str, mx.array]:
    li = _validate_int_not_bool(layer_idx, "layer_idx", str(xort_dir))
    if li < 0:
        raise ValueError(f"layer_idx must be >= 0, got {li}")
    fp = _ensure_within_root(Path(xort_dir).expanduser().resolve(), rel_file)
    fd, _ = _open_regular_nofollow(fp, label=f"XOR-Trellis layer {li} safetensors file")
    os.close(fd)
    loaded = mx.load(str(fp))
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid XOR-Trellis safetensors file: {fp}")
    out = dict(loaded)
    if out:
        mx.eval(*out.values())  # guard: allow-eval
    return out


def load_xort_linear(
    tensors: Mapping[str, mx.array],
    key_prefix: str,
    *,
    manifest: XortLayerManifest,
    lut_mode: str = "auto",
    fallback_bias: mx.array | None = None,
    codec: str | None = None,
) -> XortLinear | Xort3Linear:
    p_key = f"{key_prefix}.packed"
    m_key = f"{key_prefix}.meta"
    if p_key not in tensors or m_key not in tensors:
        raise ValueError(f"Missing XOR-Trellis tensors for {key_prefix!r}")
    packed = tensors[p_key]
    meta = tensors[m_key]
    k_dim = manifest.k_dims.get(key_prefix, int(meta.shape[-1]) * 128)
    bias = tensors.get(f"{key_prefix}.bias", fallback_bias)
    eff_codec = _normalize_xort_codec(
        codec if codec is not None else manifest.codecs.get(key_prefix, manifest.codec)
    )
    if eff_codec == XORT_CODEC_XORT3:
        e_dim, _, _, is_2d = validate_xort3_g128_tensors(packed, meta, K=k_dim)
        if e_dim != 1:
            raise ValueError(
                f"load_xort_linear expects dense 2D or E=1 xort3_g128 tensors for {key_prefix!r}, got E={e_dim}"
            )
        if not is_2d:
            packed = packed[0]
            meta = meta[0]
        return Xort3Linear(packed, meta, k_dim=k_dim, bias=bias)
    e_dim, _, _, is_2d = validate_xort_g128_tensors(packed, meta, K=k_dim, L=manifest.L)
    if e_dim != 1:
        raise ValueError(
            f"load_xort_linear expects dense 2D or E=1 xort_g128 tensors for {key_prefix!r}, got E={e_dim}"
        )
    if not is_2d:
        packed = packed[0]
        meta = meta[0]
    return XortLinear(packed, meta, k_dim=k_dim, L=manifest.L, bias=bias, lut_mode=lut_mode)


def _build_xort_switch_glu_from_tensors(
    tensors: Mapping[str, mx.array],
    layer_idx: int,
    *,
    manifest: XortLayerManifest,
    lut_mode: str = "auto",
    act: str = "swiglu",
) -> FastXortSwitchGLUAdapter | OmxXortSwitchGLUAdapter:
    pfx = f"layers.{int(layer_idx)}.mlp.switch_mlp"
    gu_stem = f"{pfx}.gate_up_proj"
    dn_stem = f"{pfx}.down_proj"
    gu_codec = _normalize_xort_codec(manifest.codecs.get(gu_stem, manifest.codec))
    dn_codec = _normalize_xort_codec(manifest.codecs.get(dn_stem, manifest.codec))
    if gu_codec != dn_codec:
        raise ValueError(
            f"Mixed gate_up/down XOR-Trellis codecs on layer {layer_idx}: "
            f"{gu_stem}={gu_codec!r} != {dn_stem}={dn_codec!r}"
        )
    gu_p = tensors[f"{gu_stem}.packed"]
    gu_m = tensors[f"{gu_stem}.meta"]
    dn_p = tensors[f"{dn_stem}.packed"]
    dn_m = tensors[f"{dn_stem}.meta"]
    gu_k = manifest.k_dims.get(gu_stem, int(gu_m.shape[-1]) * 128)
    dn_k = manifest.k_dims.get(dn_stem, int(dn_m.shape[-1]) * 128)
    if gu_codec == XORT_CODEC_XORT3:
        if manifest.kind not in ("moe", "mixed"):
            raise ValueError(
                f"xort3_g128 is not supported for MoE switch_mlp projection {gu_stem!r} "
                f"with manifest.kind={manifest.kind!r}; expected 'moe' or 'mixed'"
            )
        e_gu, n_gu, _, g2d = validate_xort3_g128_tensors(gu_p, gu_m, K=gu_k)
        e_dn, n_dn, _, d2d = validate_xort3_g128_tensors(dn_p, dn_m, K=dn_k)
        if g2d or d2d or e_gu != e_dn or n_gu != 2 * dn_k or n_dn != gu_k:
            raise ValueError(
                f"Incompatible xort3_g128 MoE shapes on layer {layer_idx}: "
                f"gu=({e_gu}, {n_gu}, K={gu_k}), dn=({e_dn}, {n_dn}, K={dn_k})"
            )
        return OmxXortSwitchGLUAdapter(
            k_dim=gu_k,
            interm_dim=dn_k,
            num_experts=e_gu,
            n_hot=e_gu,
            hot_format="xort3_g128",
            L=XORT3_L,
            act=_normalize_xort_glu_act(act),
            gu_layout="split",
            gu_w_hot=gu_p,
            gu_s_hot=gu_m,
            dn_w_hot=dn_p,
            dn_s_hot=dn_m,
        )
    validate_xort_g128_tensors(gu_p, gu_m, K=gu_k, L=manifest.L)
    validate_xort_g128_tensors(dn_p, dn_m, K=dn_k, L=manifest.L)
    gu = XortExpertProjection(gu_p, gu_m, k_dim=gu_k, L=manifest.L, lut_mode=lut_mode)
    dn = XortExpertProjection(dn_p, dn_m, k_dim=dn_k, L=manifest.L, lut_mode=lut_mode)
    return FastXortSwitchGLUAdapter(gu, dn, act=act)


def load_xort_switch_glu_adapter(
    xort_dir: str | Path,
    layer_idx: int,
    rel_file: str,
    *,
    manifest: XortLayerManifest,
    lut_mode: str = "auto",
    act: str = "swiglu",
) -> FastXortSwitchGLUAdapter | OmxXortSwitchGLUAdapter:
    tensors = load_xort_layer_tensors(xort_dir, layer_idx, rel_file)
    return _build_xort_switch_glu_from_tensors(
        tensors, layer_idx, manifest=manifest, lut_mode=lut_mode, act=act
    )


def _pack_xort_linear(
    mod: Any,
    stem: str,
    *,
    h_diag_map: Mapping[str, Any] | None,
    L: int,
    n_alpha: int,
    alpha_grid: tuple[float, ...] | None,
    codec: str = XORT_CODEC_XORT2,
    hessian_map: Mapping[str, Any] | None = None,
    damp_frac: float = DEFAULT_XORT3_LDLQ_DAMP_FRAC,
    ldlq_direction: str | None = None,
) -> XortLinear | Xort3Linear:
    inner = _unwrap_linear(mod)
    if codec == XORT_CODEC_XORT3:
        if isinstance(inner, Xort3Linear):
            return inner
        H = _lookup_xort_h_diag(hessian_map, stem)
        h_d = None if H is not None else _lookup_xort_h_diag(h_diag_map, stem)
        return Xort3Linear.from_linear(
            inner,
            H=H,
            h_diag=h_d,
            damp_frac=damp_frac,
            ldlq_direction=ldlq_direction,
            n_alpha=n_alpha,
            alpha_grid=alpha_grid,
        )
    if isinstance(inner, XortLinear):
        return inner
    return XortLinear.from_linear(
        inner,
        h_diag=_lookup_xort_h_diag(h_diag_map, stem),
        L=L,
        n_alpha=n_alpha,
        alpha_grid=alpha_grid,
    )


def _store_xort_linear_tensors(
    tensors: dict[str, mx.array],
    k_dims: dict[str, int],
    stem: str,
    xl: XortLinear | Xort3Linear,
) -> None:
    tensors[f"{stem}.packed"] = xl.packed
    tensors[f"{stem}.meta"] = xl.meta
    if xl.bias is not None:
        tensors[f"{stem}.bias"] = xl.bias
    k_dims[stem] = xl.k_dim


def _pack_xort_switch_glu(
    sw: Any,
    layer_idx: int,
    *,
    h_diag_map: Mapping[str, Any] | None,
    L: int,
    n_alpha: int,
    alpha_grid: tuple[float, ...] | None,
    act: str,
) -> FastXortSwitchGLUAdapter:
    if isinstance(sw, FastXortSwitchGLUAdapter):
        return sw
    lpx = f"layers.{int(layer_idx)}"
    gu_stem = f"{lpx}.mlp.switch_mlp.gate_up_proj"
    dn_stem = f"{lpx}.mlp.switch_mlp.down_proj"
    if hasattr(sw, "gate_up_proj") and sw.gate_up_proj is not None:
        w_gu, _ = _extract_weight_and_bias(sw.gate_up_proj)
    elif hasattr(sw, "gate_proj") and hasattr(sw, "up_proj"):
        w_g, _ = _extract_weight_and_bias(sw.gate_proj)
        w_u, _ = _extract_weight_and_bias(sw.up_proj)
        w_gu = mx.concatenate([w_g, w_u], axis=1)
    else:
        raise ValueError(
            "Expected switch_mlp with either 'gate_up_proj' or ('gate_proj', 'up_proj')"
        )
    w_dn, _ = _extract_weight_and_bias(sw.down_proj)
    gu_ep = XortExpertProjection.from_weight(
        w_gu,
        h_diag=_lookup_xort_h_diag(h_diag_map, gu_stem),
        L=L,
        n_alpha=n_alpha,
        alpha_grid=alpha_grid,
    )
    dn_ep = XortExpertProjection.from_weight(
        w_dn,
        h_diag=_lookup_xort_h_diag(h_diag_map, dn_stem),
        L=L,
        n_alpha=n_alpha,
        alpha_grid=alpha_grid,
    )
    del w_gu, w_dn
    return FastXortSwitchGLUAdapter(gu_ep, dn_ep, act=act)


def save_xort_model_dir(
    model: Any,
    xort_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    L: int = DEFAULT_XORT_L,
    n_alpha: int = 2,
    alpha_grid: tuple[float, ...] | None = None,
    h_diag_map: Mapping[str, Any] | None = None,
    include_shared_expert: bool = False,
    in_place: bool = False,
    extra_metadata: Mapping[str, Any] | None = None,
    codec: str = XORT_CODEC_XORT2,
    hessian_map: Mapping[str, Any] | None = None,
    damp_frac: float = DEFAULT_XORT3_LDLQ_DAMP_FRAC,
    ldlq_direction: str | None = None,
) -> XortLayerManifest:
    """Quantize dense and/or MoE decoder layers to ``xort_dir`` with flat peak RAM.

    Supports ``codec="xort_g128"`` (``2.250 bpw`` dense + MoE) and ``codec="xort3_g128"``
    (``3.250 bpw`` ``FWHT=0`` dense with optional ``Block-LDLQ(128)`` via ``hessian_map``).

    Supports:
      - ``FastQwen3Model`` dense decoder layers (``linear_attn.in_group``/``out_proj``,
        ``self_attn.qkvg_group``/``o_proj``, ``SwiGLUMLP.gate_up``/``down_proj``),
        preserving canonical per-projection keys (re-interleaving ``q_proj`` rows cleanly).
      - ``Qwen4LanguageModel`` MoE layers (``mlp.switch_mlp`` -> ``FastXortSwitchGLUAdapter``).
      - ``FastGemma4Model`` dict layers (``qkv_proj``, ``q_proj``, ``o_proj``, ``gate_up_proj``,
        ``down_proj``, ``moe_experts``).
      - Generic ``nn.Module`` dense decoder layers (``self_attn.{q,k,v,o}_proj``,
        ``mlp.{gate,up,down}_proj``).
    """
    eff_codec = _normalize_xort_codec(codec)
    if eff_codec == XORT_CODEC_XORT2 and hessian_map is not None:
        raise ValueError(
            "Plain Block-LDLQ(128) is disabled on 2.25 bpw xort_g128; "
            "use codec='xort3_g128' or diagonal h_diag_map"
        )
    eff_ldlq_dir: str | None = None
    if ldlq_direction is not None:
        if eff_codec != XORT_CODEC_XORT3:
            raise ValueError(
                f"ldlq_direction is only supported for codec={XORT_CODEC_XORT3!r}, "
                f"got codec={eff_codec!r}"
            )
        eff_ldlq_dir = _validate_ldlq_direction(ldlq_direction)
    eff_L = XORT3_L if eff_codec == XORT_CODEC_XORT3 else int(L)
    pack_kw = dict(
        h_diag_map=h_diag_map,
        L=eff_L,
        n_alpha=n_alpha,
        alpha_grid=alpha_grid,
        codec=eff_codec,
        hessian_map=hessian_map,
        damp_frac=damp_frac,
        ldlq_direction=eff_ldlq_dir,
    )

    root = Path(xort_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    model_layers = getattr(model, "layers", None)
    if model_layers is None:
        model_layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(model_layers, Sequence) or not model_layers:
        raise ValueError("Model must expose a non-empty 'layers' sequence")

    num_layers = len(model_layers)
    target_layers = list(range(num_layers)) if layers is None else sorted({int(i) for i in layers})
    for li in target_layers:
        if not (0 <= li < num_layers):
            raise ValueError(f"Layer index {li} out of range [0, {num_layers})")

    # Fail-closed pre-scan before any quantization or `in_place=True` mutation when codec='xort3_g128'
    if eff_codec == XORT_CODEC_XORT3:
        for li in target_layers:
            layer = model_layers[li]
            if isinstance(layer, dict) and not isinstance(layer, nn.Module):
                moe_ex = layer.get("moe_experts")
                has_moe = moe_ex is not None and (
                    isinstance(moe_ex, FastXortSwitchGLUAdapter)
                    or (
                        getattr(moe_ex, "gate_up_proj", None) is not None
                        and getattr(moe_ex, "down_proj", None) is not None
                    )
                )
            else:
                mlp = getattr(layer, "mlp", None)
                has_moe = mlp is not None and getattr(mlp, "switch_mlp", None) is not None
            if has_moe:
                raise ValueError(
                    f"xort3_g128 persistence currently supports dense projections only "
                    f"(layer {li} contains MoE experts); use codec='xort_g128' for MoE experts"
                )

    layer_files: dict[int, str] = {}
    k_dims: dict[str, int] = {}
    saw_dense = False
    saw_moe = False
    enable_fusion = bool(getattr(model, "enable_fusion", True))

    for li in target_layers:
        layer = model_layers[li]
        lpx = f"layers.{li}"
        tensors: dict[str, mx.array] = {}

        # 0. Dict-style decoder layers (`FastGemma4Model.layers[li]`, excluding `nn.Module`)
        if isinstance(layer, dict) and not isinstance(layer, nn.Module):
            for key_name, stem in (
                ("qkv_proj", f"{lpx}.self_attn.qkv_proj"),
                ("q_proj", f"{lpx}.self_attn.q_proj"),
                ("o_proj", f"{lpx}.self_attn.o_proj"),
                ("gate_up_proj", f"{lpx}.mlp.gate_up_proj"),
                ("down_proj", f"{lpx}.mlp.down_proj"),
            ):
                sub = layer.get(key_name)
                if sub is not None and isinstance(
                    _unwrap_linear(sub), (nn.Linear, nn.QuantizedLinear, XortLinear, Xort3Linear)
                ):
                    xl = _pack_xort_linear(sub, stem, **pack_kw)
                    _store_xort_linear_tensors(tensors, k_dims, stem, xl)
                    if in_place and sub is not xl:
                        old_q_split = layer.get("q_proj_split") if key_name == "qkv_proj" else None
                        old_kv_only = layer.get("kv_proj_only") if key_name == "qkv_proj" else None
                        layer[key_name] = xl
                        layer.pop(f"_mpp_i8_{key_name}", None)
                        if key_name == "qkv_proj":
                            _refresh_gemma4_dict_qkv_splits_xort(
                                layer,
                                xl,
                                old_q_split=old_q_split,
                                old_kv_only=old_kv_only,
                            )
                        if key_name in ("gate_up_proj", "down_proj"):
                            for mk in ("w_gu", "w_g", "w_u", "w_dn"):
                                layer.pop(mk, None)
                    saw_dense = True

            moe_ex = layer.get("moe_experts")
            if moe_ex is not None and (
                isinstance(moe_ex, FastXortSwitchGLUAdapter)
                or (
                    getattr(moe_ex, "gate_up_proj", None) is not None
                    and getattr(moe_ex, "down_proj", None) is not None
                )
            ):
                if eff_codec == XORT_CODEC_XORT3:
                    raise ValueError(
                        "xort3_g128 persistence currently supports dense projections only; "
                        "use codec='xort_g128' for MoE experts"
                    )
                adapter = _pack_xort_switch_glu(
                    moe_ex,
                    li,
                    h_diag_map=h_diag_map,
                    L=eff_L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                    act="geglu",
                )
                gu_stem = f"{lpx}.mlp.switch_mlp.gate_up_proj"
                dn_stem = f"{lpx}.mlp.switch_mlp.down_proj"
                tensors[f"{gu_stem}.packed"] = adapter.gate_up_proj.packed
                tensors[f"{gu_stem}.meta"] = adapter.gate_up_proj.meta
                tensors[f"{dn_stem}.packed"] = adapter.down_proj.packed
                tensors[f"{dn_stem}.meta"] = adapter.down_proj.meta
                k_dims[gu_stem] = adapter.gate_up_proj.k_dim
                k_dims[dn_stem] = adapter.down_proj.k_dim
                if in_place and layer.get("moe_experts") is not adapter:
                    layer["moe_experts"] = adapter
                saw_moe = True
        else:
            # 1. MoE routed experts (`Qwen4LanguageModel` `_SwitchGLU` or `FastXortSwitchGLUAdapter`)
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and getattr(mlp, "switch_mlp", None) is not None:
                if eff_codec == XORT_CODEC_XORT3:
                    raise ValueError(
                        "xort3_g128 persistence currently supports dense projections only; "
                        "use codec='xort_g128' for MoE experts"
                    )
                adapter = _pack_xort_switch_glu(
                    mlp.switch_mlp,
                    li,
                    h_diag_map=h_diag_map,
                    L=eff_L,
                    n_alpha=n_alpha,
                    alpha_grid=alpha_grid,
                    act="swiglu",
                )
                gu_stem = f"{lpx}.mlp.switch_mlp.gate_up_proj"
                dn_stem = f"{lpx}.mlp.switch_mlp.down_proj"
                tensors[f"{gu_stem}.packed"] = adapter.gate_up_proj.packed
                tensors[f"{gu_stem}.meta"] = adapter.gate_up_proj.meta
                tensors[f"{dn_stem}.packed"] = adapter.down_proj.packed
                tensors[f"{dn_stem}.meta"] = adapter.down_proj.meta
                k_dims[gu_stem] = adapter.gate_up_proj.k_dim
                k_dims[dn_stem] = adapter.down_proj.k_dim
                if in_place and mlp.switch_mlp is not adapter:
                    old_sw = mlp.switch_mlp
                    mlp.switch_mlp = adapter
                    del old_sw
                saw_moe = True

            # 2. FastQwen3 `GatedDeltaLayer` (`linear_attn.in_group` + `out_proj`)
            lin_attn = getattr(layer, "linear_attn", None)
            if lin_attn is not None and hasattr(lin_attn, "in_group") and hasattr(lin_attn, "out_proj"):
                named_in = _unpack_group_to_named_modules(lin_attn.in_group)
                name_to_stem = {
                    "qkv": f"{lpx}.linear_attn.in_proj_qkv",
                    "z": f"{lpx}.linear_attn.in_proj_z",
                    "b": f"{lpx}.linear_attn.in_proj_b",
                    "a": f"{lpx}.linear_attn.in_proj_a",
                }
                new_in_pairs: list[tuple[str, nn.Module]] = []
                for nm, sub_m in named_in.items():
                    stem = name_to_stem[nm]
                    xl = _pack_xort_linear(sub_m, stem, **pack_kw)
                    _store_xort_linear_tensors(tensors, k_dims, stem, xl)
                    new_in_pairs.append((nm, xl))
                if in_place:
                    old_grp = lin_attn.in_group
                    lin_attn.in_group = SpecBucketedLinearGroup(
                        new_in_pairs, enable_fusion=enable_fusion
                    )
                    del old_grp
                del new_in_pairs, named_in

                out_stem = f"{lpx}.linear_attn.out_proj"
                xl_out = _pack_xort_linear(lin_attn.out_proj, out_stem, **pack_kw)
                _store_xort_linear_tensors(tensors, k_dims, out_stem, xl_out)
                if in_place and lin_attn.out_proj is not xl_out:
                    old_o = lin_attn.out_proj
                    lin_attn.out_proj = xl_out
                    del old_o
                del xl_out
                saw_dense = True

            # 3. FastQwen3 `FullAttentionLayer` (`self_attn.qkvg_group` + `o_proj`) or generic `self_attn`
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is not None and hasattr(self_attn, "qkvg_group") and hasattr(self_attn, "o_proj"):
                named_qkvg = _unpack_group_to_named_modules(self_attn.qkvg_group)
                num_qh = int(self_attn.num_q_heads)
                h_dim = int(self_attn.head_dim)

                q_stem = f"{lpx}.self_attn.q_proj"
                xl_q = _pack_xort_linear(named_qkvg["q"], q_stem, **pack_kw)
                xl_g = _pack_xort_linear(named_qkvg["gate"], q_stem, **pack_kw)
                if xort_linear_spec_key(xl_q) != xort_linear_spec_key(xl_g):
                    raise ValueError(
                        f"Layer {li} self_attn q/gate specs diverged; cannot interleave into {q_stem}"
                    )
                tensors[f"{q_stem}.packed"] = interleave_xort_q_gate_to_q_proj(
                    xl_q.packed, xl_g.packed, num_qh, h_dim
                )
                tensors[f"{q_stem}.meta"] = interleave_xort_q_gate_to_q_proj(
                    xl_q.meta, xl_g.meta, num_qh, h_dim
                )
                if xl_q.bias is not None and xl_g.bias is not None:
                    tensors[f"{q_stem}.bias"] = interleave_xort_q_gate_to_q_proj(
                        xl_q.bias, xl_g.bias, num_qh, h_dim
                    )
                k_dims[q_stem] = xl_q.k_dim

                k_stem = f"{lpx}.self_attn.k_proj"
                v_stem = f"{lpx}.self_attn.v_proj"
                xl_k = _pack_xort_linear(named_qkvg["k"], k_stem, **pack_kw)
                xl_v = _pack_xort_linear(named_qkvg["v"], v_stem, **pack_kw)
                _store_xort_linear_tensors(tensors, k_dims, k_stem, xl_k)
                _store_xort_linear_tensors(tensors, k_dims, v_stem, xl_v)

                if in_place:
                    old_qgrp = self_attn.qkvg_group
                    self_attn.qkvg_group = SpecBucketedLinearGroup(
                        [("q", xl_q), ("k", xl_k), ("v", xl_v), ("gate", xl_g)],
                        enable_fusion=enable_fusion,
                    )
                    del old_qgrp
                del xl_q, xl_g, xl_k, xl_v, named_qkvg

                o_stem = f"{lpx}.self_attn.o_proj"
                xl_o = _pack_xort_linear(self_attn.o_proj, o_stem, **pack_kw)
                _store_xort_linear_tensors(tensors, k_dims, o_stem, xl_o)
                if in_place and self_attn.o_proj is not xl_o:
                    old_op = self_attn.o_proj
                    self_attn.o_proj = xl_o
                    del old_op
                del xl_o
                saw_dense = True
            elif self_attn is not None:
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    sub = getattr(self_attn, attr, None)
                    if sub is not None and isinstance(
                        _unwrap_linear(sub), (nn.Linear, nn.QuantizedLinear, XortLinear, Xort3Linear)
                    ):
                        stem = f"{lpx}.self_attn.{attr}"
                        xl = _pack_xort_linear(sub, stem, **pack_kw)
                        _store_xort_linear_tensors(tensors, k_dims, stem, xl)
                        if in_place and sub is not xl:
                            setattr(self_attn, attr, xl)
                        saw_dense = True

            # 4. Dense MLP (`SwiGLUMLP` with `gate_up` + `down_proj`, generic `gate/up/down_proj`, or `shared_expert`)
            dense_mlp_targets: list[tuple[Any, str]] = []
            if mlp is not None and getattr(mlp, "switch_mlp", None) is None:
                if hasattr(mlp, "gate_up") and hasattr(mlp, "down_proj"):
                    dense_mlp_targets.append((mlp, f"{lpx}.mlp"))
                elif hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj"):
                    dense_mlp_targets.append((mlp, f"{lpx}.mlp"))
            if include_shared_expert and mlp is not None and hasattr(mlp, "shared_expert"):
                sh = getattr(mlp, "shared_expert", None)
                if sh is not None and (hasattr(sh, "gate_up") or hasattr(sh, "gate_proj")):
                    dense_mlp_targets.append((sh, f"{lpx}.mlp.shared_expert"))

            for mlp_mod, mpx in dense_mlp_targets:
                if hasattr(mlp_mod, "gate_up"):
                    named_gu = _unpack_group_to_named_modules(mlp_mod.gate_up)
                    g_stem = f"{mpx}.gate_proj"
                    u_stem = f"{mpx}.up_proj"
                    xl_g = _pack_xort_linear(named_gu["gate"], g_stem, **pack_kw)
                    xl_u = _pack_xort_linear(named_gu["up"], u_stem, **pack_kw)
                    _store_xort_linear_tensors(tensors, k_dims, g_stem, xl_g)
                    _store_xort_linear_tensors(tensors, k_dims, u_stem, xl_u)
                    if in_place:
                        old_gu = mlp_mod.gate_up
                        mlp_mod.gate_up = SpecBucketedLinearGroup(
                            [("gate", xl_g), ("up", xl_u)], enable_fusion=enable_fusion
                        )
                        del old_gu
                    del xl_g, xl_u, named_gu
                else:
                    for attr in ("gate_proj", "up_proj"):
                        sub = getattr(mlp_mod, attr, None)
                        if sub is not None and isinstance(
                            _unwrap_linear(sub), (nn.Linear, nn.QuantizedLinear, XortLinear, Xort3Linear)
                        ):
                            stem = f"{mpx}.{attr}"
                            xl = _pack_xort_linear(sub, stem, **pack_kw)
                            _store_xort_linear_tensors(tensors, k_dims, stem, xl)
                            if in_place and sub is not xl:
                                setattr(mlp_mod, attr, xl)

                d_stem = f"{mpx}.down_proj"
                xl_d = _pack_xort_linear(mlp_mod.down_proj, d_stem, **pack_kw)
                _store_xort_linear_tensors(tensors, k_dims, d_stem, xl_d)
                if in_place and mlp_mod.down_proj is not xl_d:
                    old_dn = mlp_mod.down_proj
                    mlp_mod.down_proj = xl_d
                    del old_dn
                del xl_d
                saw_dense = True

        if not tensors:
            raise ValueError(f"No supported XOR-Trellis projections found in model layer {li}")
        layer_files[li] = save_xort_layer_safetensors(root, li, tensors, codec=eff_codec)
        del tensors
        mx.clear_cache()

    kind = "mixed" if (saw_dense and saw_moe) else ("moe" if saw_moe else "dense")
    merged_extra = dict(extra_metadata or {})
    if eff_ldlq_dir is not None:
        merged_extra["ldlq_direction"] = eff_ldlq_dir
    manifest_payload = {
        "format_version": XORT_MANIFEST_FORMAT_VERSION,
        "codec": eff_codec,
        "kind": kind,
        "L": int(eff_L),
        "layer_files": {str(k): v for k, v in sorted(layer_files.items())},
        "k_dims": k_dims,
        "extra_metadata": merged_extra,
    }
    (root / XORT_MANIFEST_FILENAME).write_text(
        json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8"
    )
    return discover_xort_layer_files(root, layers=target_layers)


def _install_dense_xort_layer_from_tensors(
    layer: Any,
    layer_idx: int,
    tensors: Mapping[str, mx.array],
    manifest: XortLayerManifest,
    *,
    lut_mode: str,
    enable_fusion: bool,
) -> int:
    """Install loaded XOR-Trellis dense projections onto one decoder layer; returns count installed."""
    lpx = f"layers.{layer_idx}"
    installed_count = 0

    def _has(stem: str) -> bool:
        return f"{stem}.packed" in tensors and f"{stem}.meta" in tensors

    # 1. FastQwen3 `GatedDeltaLayer`
    lin_attn = getattr(layer, "linear_attn", None)
    if lin_attn is not None and hasattr(lin_attn, "in_group"):
        in_map = (
            ("qkv", f"{lpx}.linear_attn.in_proj_qkv"),
            ("z", f"{lpx}.linear_attn.in_proj_z"),
            ("b", f"{lpx}.linear_attn.in_proj_b"),
            ("a", f"{lpx}.linear_attn.in_proj_a"),
        )
        if any(_has(stem) for _, stem in in_map):
            existing = _unpack_group_to_named_modules(lin_attn.in_group)
            rebuilt: list[tuple[str, nn.Module]] = []
            for nm, stem in in_map:
                if _has(stem):
                    fb_bias = getattr(existing.get(nm), "bias", None)
                    rebuilt.append(
                        (
                            nm,
                            load_xort_linear(
                                tensors,
                                stem,
                                manifest=manifest,
                                lut_mode=lut_mode,
                                fallback_bias=fb_bias,
                            ),
                        )
                    )
                    installed_count += 1
                else:
                    rebuilt.append((nm, existing[nm]))
            lin_attn.in_group = SpecBucketedLinearGroup(
                rebuilt, enable_fusion=enable_fusion
            )
            del existing, rebuilt
        out_stem = f"{lpx}.linear_attn.out_proj"
        if _has(out_stem):
            fb_bias = getattr(_unwrap_linear(lin_attn.out_proj), "bias", None)
            lin_attn.out_proj = load_xort_linear(
                tensors,
                out_stem,
                manifest=manifest,
                lut_mode=lut_mode,
                fallback_bias=fb_bias,
            )
            installed_count += 1

    # 2. FastQwen3 `FullAttentionLayer` or generic `self_attn`
    self_attn = getattr(layer, "self_attn", None)
    if self_attn is not None and hasattr(self_attn, "qkvg_group"):
        q_stem = f"{lpx}.self_attn.q_proj"
        k_stem = f"{lpx}.self_attn.k_proj"
        v_stem = f"{lpx}.self_attn.v_proj"
        if _has(q_stem) or _has(k_stem) or _has(v_stem):
            existing = _unpack_group_to_named_modules(self_attn.qkvg_group)
            if _has(q_stem):
                fb_q = getattr(existing.get("q"), "bias", None)
                fb_g = getattr(existing.get("gate"), "bias", None)
                fb_qg = (
                    interleave_xort_q_gate_to_q_proj(
                        fb_q, fb_g, int(self_attn.num_q_heads), int(self_attn.head_dim)
                    )
                    if (fb_q is not None and fb_g is not None)
                    else None
                )
                xl_q_full = load_xort_linear(
                    tensors,
                    q_stem,
                    manifest=manifest,
                    lut_mode=lut_mode,
                    fallback_bias=fb_qg,
                )
                xl_q, xl_g = split_xort_q_proj_to_q_gate(
                    xl_q_full, int(self_attn.num_q_heads), int(self_attn.head_dim)
                )
                del xl_q_full
                installed_count += 1
            else:
                xl_q, xl_g = existing["q"], existing["gate"]

            if _has(k_stem):
                xl_k: nn.Module = load_xort_linear(
                    tensors,
                    k_stem,
                    manifest=manifest,
                    lut_mode=lut_mode,
                    fallback_bias=getattr(existing.get("k"), "bias", None),
                )
                installed_count += 1
            else:
                xl_k = existing["k"]

            if _has(v_stem):
                xl_v: nn.Module = load_xort_linear(
                    tensors,
                    v_stem,
                    manifest=manifest,
                    lut_mode=lut_mode,
                    fallback_bias=getattr(existing.get("v"), "bias", None),
                )
                installed_count += 1
            else:
                xl_v = existing["v"]

            self_attn.qkvg_group = SpecBucketedLinearGroup(
                [("q", xl_q), ("k", xl_k), ("v", xl_v), ("gate", xl_g)],
                enable_fusion=enable_fusion,
            )
            del existing
        o_stem = f"{lpx}.self_attn.o_proj"
        if _has(o_stem):
            fb_bias = getattr(_unwrap_linear(self_attn.o_proj), "bias", None)
            self_attn.o_proj = load_xort_linear(
                tensors,
                o_stem,
                manifest=manifest,
                lut_mode=lut_mode,
                fallback_bias=fb_bias,
            )
            installed_count += 1
    elif self_attn is not None:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            stem = f"{lpx}.self_attn.{attr}"
            if _has(stem) and hasattr(self_attn, attr):
                fb = getattr(_unwrap_linear(getattr(self_attn, attr)), "bias", None)
                setattr(
                    self_attn,
                    attr,
                    load_xort_linear(
                        tensors, stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb
                    ),
                )
                installed_count += 1

    # 3. Dense MLP (`SwiGLUMLP`, generic MLP, and optional `shared_expert`)
    mlp = getattr(layer, "mlp", None)
    mlp_targets: list[tuple[Any, str]] = []
    if mlp is not None:
        mlp_targets.append((mlp, f"{lpx}.mlp"))
        sh = getattr(mlp, "shared_expert", None)
        if sh is not None:
            mlp_targets.append((sh, f"{lpx}.mlp.shared_expert"))

    for mlp_mod, mpx in mlp_targets:
        if hasattr(mlp_mod, "gate_up"):
            g_stem = f"{mpx}.gate_proj"
            u_stem = f"{mpx}.up_proj"
            if _has(g_stem) or _has(u_stem):
                existing = _unpack_group_to_named_modules(mlp_mod.gate_up)
                xl_g_m: nn.Module = (
                    load_xort_linear(
                        tensors,
                        g_stem,
                        manifest=manifest,
                        lut_mode=lut_mode,
                        fallback_bias=getattr(existing.get("gate"), "bias", None),
                    )
                    if _has(g_stem)
                    else existing["gate"]
                )
                if _has(g_stem):
                    installed_count += 1
                xl_u_m: nn.Module = (
                    load_xort_linear(
                        tensors,
                        u_stem,
                        manifest=manifest,
                        lut_mode=lut_mode,
                        fallback_bias=getattr(existing.get("up"), "bias", None),
                    )
                    if _has(u_stem)
                    else existing["up"]
                )
                if _has(u_stem):
                    installed_count += 1
                mlp_mod.gate_up = SpecBucketedLinearGroup(
                    [("gate", xl_g_m), ("up", xl_u_m)], enable_fusion=enable_fusion
                )
                del existing
        else:
            for attr in ("gate_proj", "up_proj"):
                stem = f"{mpx}.{attr}"
                if _has(stem) and hasattr(mlp_mod, attr):
                    fb = getattr(_unwrap_linear(getattr(mlp_mod, attr)), "bias", None)
                    setattr(
                        mlp_mod,
                        attr,
                        load_xort_linear(
                            tensors, stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb
                        ),
                    )
                    installed_count += 1

        d_stem = f"{mpx}.down_proj"
        if _has(d_stem) and hasattr(mlp_mod, "down_proj"):
            fb = getattr(_unwrap_linear(mlp_mod.down_proj), "bias", None)
            mlp_mod.down_proj = load_xort_linear(
                tensors, d_stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb
            )
            installed_count += 1

    return installed_count


def install_xort_adapters_from_dir(
    model: Any,
    xort_dir: str | Path,
    *,
    layers: Sequence[int] | None = None,
    lut_mode: str = "auto",
    enable_fusion: bool | None = None,
    release_old: bool = True,
) -> list[int]:
    """Install ``XortLinear`` / ``FastXortSwitchGLUAdapter`` layers from ``xort_dir`` onto a model."""
    manifest = discover_xort_layer_files(xort_dir, layers=layers)
    model_layers = getattr(model, "layers", None)
    if model_layers is None:
        model_layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(model_layers, Sequence) or not model_layers:
        raise ValueError("Model must expose a non-empty 'layers' sequence")

    num_layers = len(model_layers)
    bad_layers = [li for li in manifest.layer_files if not (0 <= li < num_layers)]
    if bad_layers:
        raise ValueError(
            f"XOR-Trellis manifest contains layer indices out of range [0, {num_layers}): {bad_layers}"
        )

    eff_fusion = (
        bool(getattr(model, "enable_fusion", True))
        if enable_fusion is None
        else bool(enable_fusion)
    )
    installed: list[int] = []
    for li, rel_file in manifest.layer_files.items():
        tensors = load_xort_layer_tensors(manifest.root, li, rel_file)
        layer = model_layers[li]
        lpx = f"layers.{li}"
        count = 0

        if isinstance(layer, dict) and not isinstance(layer, nn.Module):
            for key_name, stem in (
                ("qkv_proj", f"{lpx}.self_attn.qkv_proj"),
                ("q_proj", f"{lpx}.self_attn.q_proj"),
                ("o_proj", f"{lpx}.self_attn.o_proj"),
                ("gate_up_proj", f"{lpx}.mlp.gate_up_proj"),
                ("down_proj", f"{lpx}.mlp.down_proj"),
            ):
                if f"{stem}.packed" in tensors and layer.get(key_name) is not None:
                    old_q_split = layer.get("q_proj_split") if key_name == "qkv_proj" else None
                    old_kv_only = layer.get("kv_proj_only") if key_name == "qkv_proj" else None
                    fb = getattr(_unwrap_linear(layer[key_name]), "bias", None)
                    xl_mod = load_xort_linear(
                        tensors, stem, manifest=manifest, lut_mode=lut_mode, fallback_bias=fb
                    )
                    layer[key_name] = xl_mod
                    layer.pop(f"_mpp_i8_{key_name}", None)
                    if key_name == "qkv_proj":
                        _refresh_gemma4_dict_qkv_splits_xort(
                            layer,
                            xl_mod,
                            old_q_split=old_q_split,
                            old_kv_only=old_kv_only,
                        )
                    if key_name in ("gate_up_proj", "down_proj"):
                        for mk in ("w_gu", "w_g", "w_u", "w_dn"):
                            layer.pop(mk, None)
                    count += 1

            gu_key = f"{lpx}.mlp.switch_mlp.gate_up_proj.packed"
            if gu_key in tensors and layer.get("moe_experts") is not None:
                old_sw = layer["moe_experts"]
                layer["moe_experts"] = _build_xort_switch_glu_from_tensors(
                    tensors, li, manifest=manifest, lut_mode=lut_mode, act="geglu"
                )
                if release_old:
                    del old_sw
                count += 1
        else:
            mlp = getattr(layer, "mlp", None)
            gu_key = f"{lpx}.mlp.switch_mlp.gate_up_proj.packed"
            if gu_key in tensors and mlp is not None and hasattr(mlp, "switch_mlp"):
                old_sw = mlp.switch_mlp
                mlp.switch_mlp = _build_xort_switch_glu_from_tensors(
                    tensors, li, manifest=manifest, lut_mode=lut_mode, act="swiglu"
                )
                if release_old:
                    del old_sw
                count += 1

            count += _install_dense_xort_layer_from_tensors(
                layer,
                li,
                tensors,
                manifest,
                lut_mode=lut_mode,
                enable_fusion=eff_fusion,
            )

        if count == 0:
            raise ValueError(f"No matching target modules found on layer {li} for XOR-Trellis tensors")
        installed.append(li)
        del tensors
        if release_old:
            mx.clear_cache()

    return installed


__all__ = [
    "FastXortSwitchGLUAdapter",
    "OmxXortSwitchGLUAdapter",
    "VALID_XORT_CODECS",
    "VALID_XORT_MANIFEST_KINDS",
    "XORT_CODEC_XORT2",
    "XORT_CODEC_XORT3",
    "XORT_MANIFEST_FILENAME",
    "XORT_MANIFEST_FORMAT_VERSION",
    "Xort3Linear",
    "XortExpertProjection",
    "XortLayerManifest",
    "XortLinear",
    "concat_compatible_xort_linears",
    "discover_xort_layer_files",
    "discover_xort_layer_projections",
    "inspect_xort_safetensor_header_keys",
    "install_xort_adapters_from_dir",
    "interleave_xort_q_gate_to_q_proj",
    "load_xort_layer_tensors",
    "load_xort_linear",
    "load_xort_switch_glu_adapter",
    "save_xort_layer_safetensors",
    "save_xort_model_dir",
    "split_xort_q_proj_to_q_gate",
    "xort_linear_spec_key",
    "xort_manifest_skip_keys",
]
