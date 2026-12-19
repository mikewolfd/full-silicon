"""Read Qwen4 checkpoint shards and finish each model component as its weights arrive."""

from collections import defaultdict
from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import re
import struct
from threading import Event, Thread
from types import SimpleNamespace
from typing import Any
import warnings

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from fast_shared.hw_check import host_phys_memory_bytes

from ._head import ColdLMHead, HeadRows, restore_fp8
from .hc import (
    clear_qwen4_mpp_pack_states,
    create_qwen4_mpp_pack_state,
    qwen4_mpp_pack_scope,
)
from .expert_offload import (
    ExpertOffloadPool,
    resolve_cold_expert_offload_ratio,
    select_hot_expert_ids,
    slab_capacity_for_ratio,
)
from .model import (
    ColdLMHeadWrapper,
    Qwen4Config,
    Qwen4LanguageModel,
    Qwen4MTPModule,
    _ExpertProjection,
    _SwitchGLU,
)


from .pack_invariants import (
    REQUIRED_MTP_COMPONENTS as _REQUIRED_MTP_COMPONENTS,
    verify_qwen4_pack_invariants,
)


class MTPWeightsMissingError(ValueError):
    """Raised when a checkpoint directory has no `mtp.*` tensors at all."""
from .paths import resolve_ple_path
from .ple import (
    DeviceResidentShardedPLE,
    DiskBackedShardedEmbedding,
    NGramHasher,
    SafeTensorMMap,
    ZipfianPackedPLECache,
    load_preseeded_ple_cache,
    ple_hot_seed_filename,
    ple_two_cap_bytes,
    recommended_ple_cache_bytes,
    should_use_ple_mmap,
    should_use_ple_nocache,
)

_LAYER = re.compile(r"(?:mtp\.)?layers\.\d+\.")
_EXPERT = re.compile(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(.+)")
_MIXED_EXPERT_FIELDS = frozenset(
    {
        "gate_up_proj_q4",
        "gate_up_proj_q3",
        "down_proj_q4",
        "down_proj_q3",
        "gate_proj_q4",
        "up_proj_q4",
        "gate_proj_q3",
        "up_proj_q3",
    }
)


_OMX_EXPERT_SUFFIXES = frozenset(
    {"hot_weight", "hot_scales", "hot_biases", "xort_packed", "xort_meta"}
)
_OMX_COLD_XORT_SUFFIXES = frozenset({"xort_packed", "xort_meta"})

_QWEN4_L5_SHARED_EXPERT_FIELDS = frozenset(
    {
        "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj",
        "mlp.shared_expert.down_proj",
    }
)
_QWEN4_L5_LINEAR_ATTN_FIELDS = frozenset(
    {
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.in_proj_b",
        "linear_attn.in_proj_a",
        "linear_attn.out_proj",
    }
)
_QWEN4_L5_FULL_ATTN_FIELDS = frozenset(
    {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    }
)


def _allowed_qwen4_l5_dense_fields(layer_type: str) -> frozenset[str]:
    attn_fields = (
        _QWEN4_L5_LINEAR_ATTN_FIELDS
        if layer_type == "linear_attention"
        else _QWEN4_L5_FULL_ATTN_FIELDS
    )
    return attn_fields | _QWEN4_L5_SHARED_EXPERT_FIELDS


_QWEN4_XORT_LINEAR_ATTN_FIELDS = frozenset(
    {
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
    }
)
_QWEN4_XORT_FULL_ATTN_FIELDS = frozenset({"self_attn.o_proj"})
_QWEN4_XORT_SHARED_EXPERT_FIELDS = frozenset({"mlp.shared_expert.down_proj"})


def _allowed_qwen4_xort_dense_fields(
    layer_idx: int, layer_type: str
) -> frozenset[str]:
    """Return supported Qwen4 `xort_dir` dense projections for `(layer_idx, layer_type)`.

    Permits Qwen4's 87 `L1..L39` GDN dense stems (`linear_attn.{in_proj_qkv, in_proj_z,
    out_proj}` across the 29 non-`L0` GDN layers per `fs-565t`) plus `self_attn.o_proj`
    (full/QSA layers) and `mlp.shared_expert.down_proj`, while strictly protecting `L0`
    GDN stems, `in_proj_a`/`in_proj_b`, `conv1d`, norms, routers, mHC stems,
    `embed_tokens`, and `lm_head`.
    """
    if layer_type == "linear_attention":
        if int(layer_idx) == 0:
            return _QWEN4_XORT_SHARED_EXPERT_FIELDS
        return _QWEN4_XORT_LINEAR_ATTN_FIELDS | _QWEN4_XORT_SHARED_EXPERT_FIELDS
    return _QWEN4_XORT_FULL_ATTN_FIELDS | _QWEN4_XORT_SHARED_EXPERT_FIELDS


def _resolve_module_attr(root, rel_path: str):
    parts = rel_path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    attr = parts[-1]
    return parent, attr, getattr(parent, attr)


def _pop_retained_biases(module, fields, values, names) -> dict[str, mx.array]:
    retained: dict[str, mx.array] = {}
    if not fields:
        return retained
    for rel in fields:
        bk = f"{rel}.bias"
        if bk in values:
            target = module
            for part in rel.split("."):
                target = getattr(target, part, None)
            if getattr(target, "bias", None) is not None:
                retained[rel] = values.pop(bk)
                names.pop(bk, None)
    return retained


def _is_omx_switch_glu_field(field: str) -> bool:
    for prefix in ("mlp.switch_mlp.", "mlp.experts."):
        if field.startswith(prefix):
            rest = field[len(prefix) :]
            parts = rest.split(".")
            if (
                len(parts) == 2
                and parts[0] in ("gate_up_proj", "down_proj")
                and parts[1] in _OMX_EXPERT_SUFFIXES
            ):
                return True
    return False


def _is_omx_cold_xort_field(field: str) -> bool:
    for prefix in ("mlp.switch_mlp.", "mlp.experts."):
        if field.startswith(prefix):
            rest = field[len(prefix) :]
            parts = rest.split(".")
            if (
                len(parts) == 2
                and parts[0] in ("gate_up_proj", "down_proj")
                and parts[1] in _OMX_COLD_XORT_SUFFIXES
            ):
                return True
    return False


def _bind_omx_switch_glu(
    config: Qwen4Config,
    module,
    layer_idx: int,
    omx_values: dict[str, mx.array],
    omx_meta: dict,
    *,
    offload_pool: Any | None = None,
    offload_sources: dict[str, tuple[Path, str]] | None = None,
    slab_capacity: int | None = None,
    prewarm_cold_ids: np.ndarray | None = None,
) -> None:
    """Validate and bind an `OmxXortSwitchGLUAdapter` on `module.mlp.switch_mlp`."""
    from fast_shared.moe_xort_mixed_metal import (
        _validate_hot_tensors,
        normalize_cold_codec,
    )
    from fast_shared.xor_trellis_metal import validate_xort_g128_tensors
    from fast_shared.xort_io import OmxXortColdLayerStore, OmxXortSwitchGLUAdapter

    prefix = "mlp.switch_mlp."
    n_hot_gu = int(omx_meta["n_hot_per_layer"][layer_idx])
    nh_dn_list = omx_meta.get("n_hot_down_per_layer")
    n_hot_dn = int(nh_dn_list[layer_idx]) if nh_dn_list is not None else n_hot_gu
    hot_format = str(omx_meta["hot_format"])
    cold_codec = normalize_cold_codec(omx_meta.get("cold_codec", "xort_g128"))
    xort_l = int(omx_meta["xort_L"])
    use_fwht = bool(omx_meta.get("use_fwht", cold_codec != "xort_g128"))
    gu_layout = str(omx_meta["gu_layout"])
    act = str(omx_meta["act"])
    e_tot = int(config.num_experts)
    e_cold_gu = e_tot - n_hot_gu
    e_cold_dn = e_tot - n_hot_dn
    h_dim = int(config.hidden_size)
    i_dim = int(config.moe_intermediate_size)
    offload_cold = offload_sources is not None
    if offload_cold and n_hot_gu != n_hot_dn:
        raise ValueError(
            f"Layer {layer_idx}: cold-expert offload is not supported for decoupled oMX-XORT "
            f"(n_hot_gu={n_hot_gu} != n_hot_down={n_hot_dn}); pass cold_expert_offload_ratio=0.0."
        )

    expected_hot_keys: set[str] = set()
    for proj, nh_p in (("gate_up_proj", n_hot_gu), ("down_proj", n_hot_dn)):
        if nh_p > 0:
            expected_hot_keys.add(f"{prefix}{proj}.hot_weight")
            expected_hot_keys.add(f"{prefix}{proj}.hot_scales")
            if hot_format == "affine_q4_g64":
                expected_hot_keys.add(f"{prefix}{proj}.hot_biases")
    expected_cold_keys: set[str] = set()
    for proj, ec_p in (("gate_up_proj", e_cold_gu), ("down_proj", e_cold_dn)):
        if ec_p > 0:
            expected_cold_keys.add(f"{prefix}{proj}.xort_packed")
            expected_cold_keys.add(f"{prefix}{proj}.xort_meta")

    expected_keys = expected_hot_keys if offload_cold else (expected_hot_keys | expected_cold_keys)
    got_keys = set(omx_values.keys())
    if got_keys != expected_keys:
        missing = sorted(expected_keys - got_keys)
        extra = sorted(got_keys - expected_keys)
        raise ValueError(
            f"Layer {layer_idx}: oMX-XORT tensor key mismatch "
            f"(missing={missing}, unexpected={extra})"
        )

    if offload_cold:
        assert offload_pool is not None and offload_sources is not None and slab_capacity is not None
        got_cold_keys = set(offload_sources.keys())
        if got_cold_keys != expected_cold_keys:
            missing = sorted(expected_cold_keys - got_cold_keys)
            extra = sorted(got_cold_keys - expected_cold_keys)
            raise ValueError(
                f"Layer {layer_idx}: oMX-XORT offloaded cold tensor key mismatch "
                f"(missing={missing}, unexpected={extra})"
            )

    gu_wh = omx_values.get(f"{prefix}gate_up_proj.hot_weight")
    gu_sh = omx_values.get(f"{prefix}gate_up_proj.hot_scales")
    gu_bh = omx_values.get(f"{prefix}gate_up_proj.hot_biases")
    dn_wh = omx_values.get(f"{prefix}down_proj.hot_weight")
    dn_sh = omx_values.get(f"{prefix}down_proj.hot_scales")
    dn_bh = omx_values.get(f"{prefix}down_proj.hot_biases")
    gu_xp = None if offload_cold else omx_values.get(f"{prefix}gate_up_proj.xort_packed")
    gu_xm = None if offload_cold else omx_values.get(f"{prefix}gate_up_proj.xort_meta")
    dn_xp = None if offload_cold else omx_values.get(f"{prefix}down_proj.xort_packed")
    dn_xm = None if offload_cold else omx_values.get(f"{prefix}down_proj.xort_meta")

    if n_hot_gu > 0:
        assert gu_wh is not None
        if int(gu_wh.shape[0]) != n_hot_gu:
            raise ValueError(
                f"Layer {layer_idx}: oMX hot gate_up expert count mismatch "
                f"(expected {n_hot_gu}, got {gu_wh.shape[0]})"
            )
        gu_wh, gu_sh, gu_bh = _validate_hot_tensors(
            mx, hot_format, n_hot_gu, 2 * i_dim, h_dim, gu_wh, gu_sh, gu_bh
        )
        if hot_format == "affine_q4_g64":
            # Guard BF16 activations x FP16 scales against silent FP32 upcast in mx.gather_qmm.
            if gu_sh is not None and gu_sh.dtype == mx.float16:
                gu_sh = gu_sh.astype(mx.bfloat16)
            if gu_bh is not None and gu_bh.dtype == mx.float16:
                gu_bh = gu_bh.astype(mx.bfloat16)
    if n_hot_dn > 0:
        assert dn_wh is not None
        if int(dn_wh.shape[0]) != n_hot_dn:
            raise ValueError(
                f"Layer {layer_idx}: oMX hot down expert count mismatch "
                f"(expected {n_hot_dn}, got {dn_wh.shape[0]})"
            )
        dn_wh, dn_sh, dn_bh = _validate_hot_tensors(
            mx, hot_format, n_hot_dn, h_dim, i_dim, dn_wh, dn_sh, dn_bh
        )
        if hot_format == "affine_q4_g64":
            if dn_sh is not None and dn_sh.dtype == mx.float16:
                dn_sh = dn_sh.astype(mx.bfloat16)
            if dn_bh is not None and dn_bh.dtype == mx.float16:
                dn_bh = dn_bh.astype(mx.bfloat16)

    if not offload_cold:
        if e_cold_gu > 0:
            assert gu_xp is not None and gu_xm is not None
            if cold_codec == "xort_g128":
                ge, gn, _, g2d = validate_xort_g128_tensors(gu_xp, gu_xm, K=h_dim, L=xort_l)
            else:
                from fast_shared.sub2_moe_metal import validate_sub2_tensors

                ge, gn, _, g2d = validate_sub2_tensors(gu_xp, gu_xm, K=h_dim, codec=cold_codec)
            if g2d or ge != e_cold_gu or gn != 2 * i_dim:
                raise ValueError(
                    f"Layer {layer_idx}: oMX cold gate_up {cold_codec!r} shape mismatch "
                    f"(expected e_cold={e_cold_gu}, H={h_dim}, I={i_dim})"
                )
        if e_cold_dn > 0:
            assert dn_xp is not None and dn_xm is not None
            if cold_codec == "xort_g128":
                de, dn_n, _, d2d = validate_xort_g128_tensors(dn_xp, dn_xm, K=i_dim, L=xort_l)
            else:
                from fast_shared.sub2_moe_metal import validate_sub2_tensors

                de, dn_n, _, d2d = validate_sub2_tensors(dn_xp, dn_xm, K=i_dim, codec=cold_codec)
            if d2d or de != e_cold_dn or dn_n != h_dim:
                raise ValueError(
                    f"Layer {layer_idx}: oMX cold down {cold_codec!r} shape mismatch "
                    f"(expected e_cold={e_cold_dn}, H={h_dim}, I={i_dim})"
                )

    adapter = OmxXortSwitchGLUAdapter(
        k_dim=h_dim,
        interm_dim=i_dim,
        num_experts=e_tot,
        n_hot=n_hot_gu,
        n_hot_down=n_hot_dn,
        hot_format=hot_format,
        L=xort_l,
        cold_codec=cold_codec,
        use_fwht=use_fwht,
        act=act,
        gu_layout=gu_layout,
        gu_w_hot=gu_wh,
        gu_s_hot=gu_sh,
        gu_b_hot=gu_bh,
        gu_xort_packed=gu_xp,
        gu_xort_meta=gu_xm,
        dn_w_hot=dn_wh,
        dn_s_hot=dn_sh,
        dn_b_hot=dn_bh,
        dn_xort_packed=dn_xp,
        dn_xort_meta=dn_xm,
    )

    if offload_cold:
        assert offload_pool is not None and offload_sources is not None and slab_capacity is not None
        gu_p_path, gu_p_key = offload_sources[f"{prefix}gate_up_proj.xort_packed"]
        gu_m_path, gu_m_key = offload_sources[f"{prefix}gate_up_proj.xort_meta"]
        dn_p_path, dn_p_key = offload_sources[f"{prefix}down_proj.xort_packed"]
        dn_m_path, dn_m_key = offload_sources[f"{prefix}down_proj.xort_meta"]
        store = OmxXortColdLayerStore(
            offload_pool,
            layer_idx,
            n_hot=n_hot_gu,
            e_cold=e_cold_gu,
            k_dim=h_dim,
            interm_dim=i_dim,
            L=xort_l,
            cold_codec=cold_codec,
            slab_capacity=int(slab_capacity),
            gu_packed_range=(gu_p_path, gu_p_key),
            gu_meta_range=(gu_m_path, gu_m_key),
            dn_packed_range=(dn_p_path, dn_p_key),
            dn_meta_range=(dn_m_path, dn_m_key),
        )
        store.allocate_and_bind_slab(adapter, prewarm_cold_ids=prewarm_cold_ids)

    module.mlp.switch_mlp = adapter


def _is_mixed_switch_glu_field(field: str) -> bool:
    for prefix in ("mlp.switch_mlp.", "mlp.experts."):
        if field.startswith(prefix):
            rest = field[len(prefix) :]
            if rest in ("n_hot", "n_hot_down"):
                return True
            head = rest.split(".", 1)[0]
            if head in _MIXED_EXPERT_FIELDS:
                return True
    return False


def _config_layer_mixed_n_hot_pair(
    config: Qwen4Config, layer_idx: int | None
) -> tuple[int | None, int | None]:
    """Resolve optional per-layer `(n_hot_gu, n_hot_down)` metadata from config / quantization dicts."""
    cfg_gu = _config_layer_mixed_n_hot(config, layer_idx)
    if layer_idx is None:
        return cfg_gu, cfg_gu
    idx_str = str(layer_idx)
    tables: list[dict] = []
    for root in (
        getattr(config, "mixed_bit_experts", None),
        config.quantization_config,
        config.quantization,
    ):
        if isinstance(root, dict) and root:
            tables.append(root)
            nested = root.get("mixed_bit_experts")
            if isinstance(nested, dict) and nested:
                tables.append(nested)

    cfg_dn: int | None = None
    for tbl in tables:
        if cfg_gu is None:
            for gu_key in ("n_hot_gu_per_layer",):
                val = tbl.get(gu_key)
                if isinstance(val, (list, tuple)) and 0 <= layer_idx < len(val):
                    cfg_gu = int(val[layer_idx])
                    break
        if cfg_dn is None:
            for dn_key in ("n_hot_down_per_layer", "expert_n_hot_down", "n_hot_down"):
                val = tbl.get(dn_key)
                if isinstance(val, (list, tuple)) and 0 <= layer_idx < len(val):
                    cfg_dn = int(val[layer_idx])
                    break
                if isinstance(val, dict):
                    if idx_str in val:
                        cfg_dn = int(val[idx_str])
                        break
                    if layer_idx in val:
                        cfg_dn = int(val[layer_idx])
                        break
            if cfg_dn is None:
                layers_tbl = tbl.get("layers")
                if isinstance(layers_tbl, dict):
                    entry = layers_tbl.get(idx_str, layers_tbl.get(layer_idx))
                    if isinstance(entry, dict) and "n_hot_down" in entry:
                        cfg_dn = int(entry["n_hot_down"])
            if cfg_dn is None:
                ov = tbl.get(f"layers.{layer_idx}.mlp.switch_mlp")
                if isinstance(ov, dict) and "n_hot_down" in ov:
                    cfg_dn = int(ov["n_hot_down"])
    return cfg_gu, cfg_dn


def _config_layer_mixed_n_hot(config: Qwen4Config, layer_idx: int | None) -> int | None:
    """Resolve optional per-layer `n_hot` metadata from config / quantization dicts."""
    if layer_idx is None:
        return None
    idx_str = str(layer_idx)
    tables: list[dict] = []
    for root in (
        getattr(config, "mixed_bit_experts", None),
        config.quantization_config,
        config.quantization,
    ):
        if isinstance(root, dict) and root:
            tables.append(root)
            nested = root.get("mixed_bit_experts")
            if isinstance(nested, dict) and nested:
                tables.append(nested)

    for tbl in tables:
        for seq_key in ("n_hot_per_layer", "expert_n_hot", "n_hot"):
            val = tbl.get(seq_key)
            if isinstance(val, (list, tuple)) and 0 <= layer_idx < len(val):
                return int(val[layer_idx])
            if isinstance(val, dict):
                if idx_str in val:
                    return int(val[idx_str])
                if layer_idx in val:
                    return int(val[layer_idx])
        layers_tbl = tbl.get("layers")
        if isinstance(layers_tbl, dict):
            entry = layers_tbl.get(idx_str, layers_tbl.get(layer_idx))
            if isinstance(entry, int):
                return int(entry)
            if isinstance(entry, dict) and "n_hot" in entry:
                return int(entry["n_hot"])
        ov = tbl.get(f"layers.{layer_idx}.mlp.switch_mlp")
        if isinstance(ov, dict) and "n_hot" in ov:
            return int(ov["n_hot"])
    return None


def _build_mixed_expert_proj(
    params: dict[str, mx.array],
    original: str,
    *,
    expected_experts: int,
    out_dim: int,
    in_dim: int,
    expected_bits: int,
) -> _ExpertProjection:
    """Validate and construct an affine `Q4_g64` or `Q3_g64` `_ExpertProjection`."""
    expected_keys = {"weight", "scales", "biases"}
    if set(params) != expected_keys:
        raise ValueError(
            f"{original} has parameters {set(params)}, expected {expected_keys}"
        )
    if in_dim % 64 != 0 or (in_dim * expected_bits) % 32 != 0:
        raise ValueError(
            f"Unsupported mixed-bit in_dim={in_dim} for bits={expected_bits} at {original}"
        )
    w, s, b = params["weight"], params["scales"], params["biases"]
    exp_w = (expected_experts, out_dim, (in_dim * expected_bits) // 32)
    exp_s = (expected_experts, out_dim, in_dim // 64)
    if w.shape != exp_w:
        raise ValueError(f"{original}.weight expected {exp_w}, got {w.shape}")
    if s.shape != exp_s:
        raise ValueError(f"{original}.scales expected {exp_s}, got {s.shape}")
    if b.shape != exp_s:
        raise ValueError(f"{original}.biases expected {exp_s}, got {b.shape}")
    if int(expected_bits) <= 4:
        # Guard against mixed bfloat16 activation x float16 scales silently upcasting mx.gather_qmm to float32.
        if s.dtype == mx.float16:
            s = s.astype(mx.bfloat16)
        if b.dtype == mx.float16:
            b = b.astype(mx.bfloat16)
    proj = _ExpertProjection(expected_experts, out_dim, in_dim)
    proj.spec = {"group_size": 64, "bits": int(expected_bits), "mode": "affine"}
    proj.weight = w
    proj.scales = s
    proj.biases = b
    return proj


def _bind_mixed_switch_glu(
    config: Qwen4Config,
    switch_glu: _SwitchGLU,
    layer_idx: int | None,
    values: dict[str, mx.array],
    names: dict[str, str],
) -> None:
    """Populate offline-permuted `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64` projections."""
    prefix = "mlp.switch_mlp."
    for legacy in ("gate_up_proj.weight", "down_proj.weight"):
        if prefix + legacy in values:
            raise ValueError(
                f"Conflicting uniform and mixed-bit SwitchGLU tensors in layer {layer_idx}"
            )

    gu_q4 = _take_fields(values, prefix + "gate_up_proj_q4")
    gu_q3 = _take_fields(values, prefix + "gate_up_proj_q3")
    dn_q4 = _take_fields(values, prefix + "down_proj_q4")
    dn_q3 = _take_fields(values, prefix + "down_proj_q3")
    n_hot_arr = values.pop(prefix + "n_hot", None)
    n_hot_down_arr = values.pop(prefix + "n_hot_down", None)

    # Treat explicit 0-expert empty shards cleanly as absent.
    if gu_q4 and "weight" in gu_q4 and int(gu_q4["weight"].shape[0]) == 0:
        gu_q4 = {}
    if dn_q4 and "weight" in dn_q4 and int(dn_q4["weight"].shape[0]) == 0:
        dn_q4 = {}
    if gu_q3 and "weight" in gu_q3 and int(gu_q3["weight"].shape[0]) == 0:
        gu_q3 = {}
    if dn_q3 and "weight" in dn_q3 and int(dn_q3["weight"].shape[0]) == 0:
        dn_q3 = {}

    if not gu_q4 and not gu_q3:
        raise ValueError(f"Layer {layer_idx}: missing mixed-bit SwitchGLU gate_up expert weights")
    if not dn_q4 and not dn_q3:
        raise ValueError(f"Layer {layer_idx}: missing mixed-bit SwitchGLU down expert weights")

    n_gu_q4 = int(gu_q4["weight"].shape[0]) if gu_q4 else 0
    n_gu_q3 = int(gu_q3["weight"].shape[0]) if gu_q3 else 0
    n_dn_q4 = int(dn_q4["weight"].shape[0]) if dn_q4 else 0
    n_dn_q3 = int(dn_q3["weight"].shape[0]) if dn_q3 else 0
    if n_gu_q4 + n_gu_q3 != config.num_experts:
        raise ValueError(
            f"Layer {layer_idx}: mixed-bit gate_up expert counts Q4({n_gu_q4}) + Q3({n_gu_q3}) != {config.num_experts}"
        )
    if n_dn_q4 + n_dn_q3 != config.num_experts:
        raise ValueError(
            f"Layer {layer_idx}: mixed-bit down expert counts Q4({n_dn_q4}) + Q3({n_dn_q3}) != {config.num_experts}"
        )

    tensor_n_hot_gu: int | None = None
    tensor_n_hot_dn: int | None = None
    if n_hot_arr is not None:
        if int(n_hot_arr.size) == 1:
            tensor_n_hot_gu = int(n_hot_arr.reshape(-1)[0].item())  # guard: allow-eval
        elif int(n_hot_arr.size) == 2:
            vals = [int(v) for v in n_hot_arr.reshape(-1).tolist()]  # guard: allow-eval
            tensor_n_hot_gu, tensor_n_hot_dn = vals[0], vals[1]
        else:
            raise ValueError(
                f"Layer {layer_idx}: mlp.switch_mlp.n_hot must be 1-element or 2-element, got {n_hot_arr.shape}"
            )
    if n_hot_down_arr is not None:
        if int(n_hot_down_arr.size) != 1:
            raise ValueError(
                f"Layer {layer_idx}: mlp.switch_mlp.n_hot_down must be scalar/1-element, got {n_hot_down_arr.shape}"
            )
        val_dn = int(n_hot_down_arr.reshape(-1)[0].item())  # guard: allow-eval
        if tensor_n_hot_dn is not None and tensor_n_hot_dn != val_dn:
            raise ValueError(
                f"Layer {layer_idx}: conflicting n_hot[1]={tensor_n_hot_dn} vs n_hot_down={val_dn}"
            )
        tensor_n_hot_dn = val_dn

    cfg_n_hot_gu, cfg_n_hot_dn = _config_layer_mixed_n_hot_pair(config, layer_idx)
    if tensor_n_hot_gu is not None and cfg_n_hot_gu is not None and tensor_n_hot_gu != cfg_n_hot_gu:
        raise ValueError(
            f"Layer {layer_idx}: checkpoint tensor n_hot={tensor_n_hot_gu} != config n_hot={cfg_n_hot_gu}"
        )
    if tensor_n_hot_dn is not None and cfg_n_hot_dn is not None and tensor_n_hot_dn != cfg_n_hot_dn:
        raise ValueError(
            f"Layer {layer_idx}: checkpoint tensor n_hot_down={tensor_n_hot_dn} != config n_hot_down={cfg_n_hot_dn}"
        )
    meta_n_hot_gu = tensor_n_hot_gu if tensor_n_hot_gu is not None else cfg_n_hot_gu
    meta_n_hot_dn = (
        tensor_n_hot_dn
        if tensor_n_hot_dn is not None
        else (cfg_n_hot_dn if cfg_n_hot_dn is not None else meta_n_hot_gu)
    )
    if meta_n_hot_gu is not None and meta_n_hot_gu != n_gu_q4:
        raise ValueError(
            f"Layer {layer_idx}: metadata n_hot={meta_n_hot_gu} != Q4 expert count {n_gu_q4} (gate_up)"
        )
    if meta_n_hot_dn is not None and meta_n_hot_dn != n_dn_q4:
        raise ValueError(
            f"Layer {layer_idx}: metadata n_hot_down={meta_n_hot_dn} != Q4 expert count {n_dn_q4} (down)"
        )
    n_hot_gu = n_gu_q4
    n_hot_dn = n_dn_q4

    h, i = int(config.hidden_size), int(config.moe_intermediate_size)
    gu_proj_q4 = (
        _build_mixed_expert_proj(
            gu_q4,
            _source_module(names.get(prefix + "gate_up_proj_q4.weight", prefix + "gate_up_proj_q4")),
            expected_experts=n_gu_q4,
            out_dim=2 * i,
            in_dim=h,
            expected_bits=4,
        )
        if gu_q4
        else None
    )
    dn_proj_q4 = (
        _build_mixed_expert_proj(
            dn_q4,
            _source_module(names.get(prefix + "down_proj_q4.weight", prefix + "down_proj_q4")),
            expected_experts=n_dn_q4,
            out_dim=h,
            in_dim=i,
            expected_bits=4,
        )
        if dn_q4
        else None
    )
    gu_proj_q3 = (
        _build_mixed_expert_proj(
            gu_q3,
            _source_module(names.get(prefix + "gate_up_proj_q3.weight", prefix + "gate_up_proj_q3")),
            expected_experts=n_gu_q3,
            out_dim=2 * i,
            in_dim=h,
            expected_bits=3,
        )
        if gu_q3
        else None
    )
    dn_proj_q3 = (
        _build_mixed_expert_proj(
            dn_q3,
            _source_module(names.get(prefix + "down_proj_q3.weight", prefix + "down_proj_q3")),
            expected_experts=n_dn_q3,
            out_dim=h,
            in_dim=i,
            expected_bits=3,
        )
        if dn_q3
        else None
    )
    switch_glu.configure_mixed_bit(
        n_hot=n_hot_gu,
        n_hot_down=n_hot_dn,
        num_experts=config.num_experts,
        gate_up_proj_q4=gu_proj_q4,
        gate_up_proj_q3=gu_proj_q3,
        down_proj_q4=dn_proj_q4,
        down_proj_q3=dn_proj_q3,
    )


def _canonical(key):
    while key.startswith(("language_model.", "model.")):
        key = key.split(".", 1)[1]
    return key


def _index(directory):
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        weights = json.loads(index.read_text())["weight_map"]
        if not weights:
            raise ValueError("Empty Qwen4 checkpoint index")
        for name in set(weights.values()):
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or p.suffix != ".safetensors":
                raise ValueError(f"Invalid checkpoint shard name: {name}")
        return {key: directory / file for key, file in weights.items()}
    files = sorted(directory.glob("*.safetensors"))
    if len(files) != 1:
        raise FileNotFoundError(
            "Expected a safetensors index or exactly one checkpoint file"
        )
    with SafeTensorMMap(files[0], use_mmap=False) as file:
        return {key: files[0] for key in file.tensors if key != "__metadata__"}


def _quant_spec(config, original, weight, scales, logical_width):
    # Shape is authoritative when a converted checkpoint has no override.
    if (
        logical_width % scales.shape[-1]
        or weight.shape[:-1] != scales.shape[:-1]
        or weight.shape[-1] * 32 % logical_width
    ):
        raise ValueError(f"Invalid packed weight layout for {original}")
    inferred = {
        "group_size": logical_width // scales.shape[-1],
        "bits": weight.shape[-1] * 32 // logical_width,
    }
    spec = dict(inferred, mode="affine")
    for table in (config.quantization_config, config.quantization):
        spec.update({k: table[k] for k in spec if k in table})
        for name in (_canonical(original), original):
            override = table.get(name, table.get(f"{name}.weight"))
            if isinstance(override, dict):
                spec.update({k: override[k] for k in spec if k in override})
    if any(spec[key] != val for key, val in inferred.items()):
        raise ValueError(
            f"Quantization settings do not match packed weights for {original}: {spec}"
        )
    return spec


def _fp8_block_size(config):
    shape = config.quantization_config.get("weight_block_size", (128, 128))
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("Invalid FP8 weight block size")
    return tuple(shape)


def _decode_fp8(config, values):
    if "weight_scale_inv" not in values:
        return values
    result = dict(values)
    weight = result["weight"]
    scale = result.pop("weight_scale_inv")
    br, bc = _fp8_block_size(config)
    if weight.dtype != mx.uint8 or scale.shape != (
        *weight.shape[:-2],
        (weight.shape[-2] + br - 1) // br,
        (weight.shape[-1] + bc - 1) // bc,
    ):
        raise ValueError("Invalid FP8 weight or scale grid")
    result["weight"] = restore_fp8(weight, scale, (br, bc))
    return result


def _shape_checked(parameters, name, expected):
    weight = parameters["weight"]
    if weight.shape != expected:
        raise ValueError(f"{name}.weight expected {expected}, got {weight.shape}")


def _replace(config, module, params, original):
    params = _decode_fp8(config, params)
    if "scales" in params:
        q = _quant_spec(
            config,
            original,
            params["weight"],
            params["scales"],
            module.weight.shape[-1],
        )
        if q["mode"] == "affine" and "biases" not in params:
            raise ValueError(f"Missing affine biases for {original}")
        canon = _canonical(original)
        if canon.endswith(".mlp.gate") or canon.endswith(".router.proj"):
            allow_q = os.environ.get("FAST_SILICON_ALLOW_QUANTIZED_ROUTER", "0") == "1"
            strict_q = os.environ.get("FAST_SILICON_STRICT_ROUTER_DTYPE", "0") == "1"
            if not allow_q:
                msg = (
                    f"Quantized MoE router detected at '{original}' ({q['bits']}-bit); "
                    "quantized routers degrade KL up to 1.31x via 3 dB/bit tie flips. "
                    "Use an FP16/BF16 router or set FAST_SILICON_ALLOW_QUANTIZED_ROUTER=1."
                )
                if strict_q:
                    raise ValueError(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)
        if isinstance(module, nn.Linear):
            out_dim, in_dim = module.weight.shape
            module = nn.QuantizedLinear(in_dim, out_dim, bias="bias" in params, **q)
        elif isinstance(module, nn.Embedding):
            module = nn.QuantizedEmbedding(*module.weight.shape, **q)
        elif isinstance(module, _ExpertProjection):
            module.spec = q
            if int(q["bits"]) <= 4:
                # Guard against mixed bfloat16 activation x float16 scales silently upcasting mx.gather_qmm to float32.
                if params["scales"].dtype == mx.float16 or (
                    "biases" in params and params["biases"].dtype == mx.float16
                ):
                    params = dict(params)
                    if params["scales"].dtype == mx.float16:
                        params["scales"] = params["scales"].astype(mx.bfloat16)
                    if "biases" in params and params["biases"].dtype == mx.float16:
                        params["biases"] = params["biases"].astype(mx.bfloat16)
        else:
            raise ValueError(f"Unexpected quantized module: {original}")
        expected = (*module.weight.shape[:-1], params["weight"].shape[-1])
        _shape_checked(params, original, expected)
    else:
        if isinstance(module, nn.Conv1d):
            weight = params["weight"]
            if weight.shape != module.weight.shape and weight.ndim == 3:
                params = dict(params, weight=weight.swapaxes(1, 2))
        _shape_checked(params, original, module.weight.shape)
    expected = set(module.parameters()) - {"spec"}
    if isinstance(module, _ExpertProjection) and module.spec:
        expected |= {"scales"}
        if module.spec["mode"] == "affine":
            expected |= {"biases"}
    if set(params) != expected:
        raise ValueError(
            f"{original} has parameters {set(params)}, expected {expected}"
        )
    for key, value in params.items():
        module[key] = value
    return module


def _expert_layout(config, weights, names, *, expected_experts=None):
    n_expected = config.num_experts if expected_experts is None else int(expected_experts)
    per_expert = defaultdict(dict)
    for name in list(weights):
        match = _EXPERT.fullmatch(name)
        if match:
            idx, projection, field = match.groups()
            per_expert[projection].setdefault(int(idx), {})[field] = weights.pop(name)
    if per_expert:
        if set(per_expert) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError("Missing per-expert SwitchGLU projections")
        for projection, experts in per_expert.items():
            if sorted(experts) != list(range(n_expected)):
                raise ValueError("Qwen4 expert IDs must be contiguous")
            entries = [
                _decode_fp8(config, experts[i]) for i in range(n_expected)
            ]
            if any(set(e) != set(entries[0]) for e in entries):
                raise ValueError("Inconsistent per-expert weight format")
            for field in entries[0]:
                dst = f"mlp.switch_mlp.{projection}.{field}"
                weights[dst] = mx.stack([e[field] for e in entries])
                names[dst] = names.get(f"mlp.experts.0.{projection}.{field}", dst)

    for name in list(weights):
        if name.startswith("mlp.experts."):
            dest = name.replace("mlp.experts.", "mlp.switch_mlp.", 1)
            if dest.rsplit(".", 1)[-1] in ("gate_up_proj", "down_proj"):
                dest += ".weight"
            if dest in weights:
                raise ValueError(f"Conflicting expert tensor {name}")
            weights[dest], names[dest] = weights.pop(name), names[name]

    prefix = "mlp.switch_mlp."
    gate = _take_fields(weights, prefix + "gate_proj")
    up = _take_fields(weights, prefix + "up_proj")
    if gate or up:
        gate_orig = _source_module(names[prefix + "gate_proj.weight"])
        up_orig = _source_module(names[prefix + "up_proj.weight"])
        gate, up = _decode_fp8(config, gate), _decode_fp8(config, up)
        if set(gate) != set(up) or prefix + "gate_up_proj.weight" in weights:
            raise ValueError("Gate and up expert weights must have the same layout")
        if "scales" in gate and _quant_spec(
            config, gate_orig, gate["weight"], gate["scales"], config.hidden_size
        ) != _quant_spec(
            config, up_orig, up["weight"], up["scales"], config.hidden_size
        ):
            raise ValueError("Gate and up expert quantization settings must match")
        for field in gate:
            dest = prefix + "gate_up_proj." + field
            weights[dest] = mx.concatenate((gate[field], up[field]), axis=-2)
            names[dest] = gate_orig + "." + field

    for suffix in ("_q4", "_q3"):
        gate_m = _take_fields(weights, prefix + "gate_proj" + suffix)
        up_m = _take_fields(weights, prefix + "up_proj" + suffix)
        if gate_m or up_m:
            if (
                set(gate_m) != set(up_m)
                or prefix + "gate_up_proj" + suffix + ".weight" in weights
            ):
                raise ValueError(
                    f"Gate and up mixed-bit expert weights ({suffix}) must have the same layout"
                )
            gate_orig = _source_module(names[prefix + "gate_proj" + suffix + ".weight"])
            for field in gate_m:
                dest = prefix + "gate_up_proj" + suffix + "." + field
                weights[dest] = mx.concatenate((gate_m[field], up_m[field]), axis=-2)
                names[dest] = gate_orig + "." + field


def _take_fields(weights, prefix):
    marker = prefix + "."
    return {
        field: weights.pop(marker + field)
        for field in ("weight", "weight_scale_inv", "bias", "scales", "biases")
        if marker + field in weights
    }


def _source_module(name):
    tail = name.rsplit(".", 1)[-1]
    return name.rsplit(".", 1)[0] if tail in ("weight", "weight_scale_inv") else name


def _fill(config, module, weights, names, prefix="", *, skip_paths=None):
    for key, obj in list(module.items()):
        path = prefix + key
        if skip_paths is not None and path in skip_paths:
            continue
        if isinstance(obj, (nn.Linear, nn.Embedding, nn.Conv1d, _ExpertProjection)):
            params = _take_fields(weights, path)
            if "weight" not in params:
                raise ValueError(f"Missing Qwen4 checkpoint tensor {path}.weight")
            module[key] = _replace(
                config, obj, params, _source_module(names[path + ".weight"])
            )
        elif isinstance(obj, _SwitchGLU) and (obj._offload is not None or obj.is_mixed_bit):
            continue
        elif isinstance(obj, nn.Module):
            _fill(config, obj, weights, names, path + ".", skip_paths=skip_paths)
        elif isinstance(obj, mx.array):
            value = weights.pop(path, None)
            if value is None or value.shape != obj.shape:
                raise ValueError(f"Missing or invalid Qwen4 checkpoint tensor {path}")
            module[key] = value


def _materialize(module):
    # Private packed groups are not checkpoint parameters, but must be ready
    # before moving to the next shard. Do not evaluate rotary metadata here.
    pending = [module.parameters()]

    def packed(child):
        groups = getattr(child, "_packed", None)
        if groups is not None:
            pending.extend(group.parameters() for group in groups)

    module.apply_to_modules(lambda _, child: packed(child))
    mx.eval(*pending)  # guard: allow-eval


_OMX_AUTO_8GB_RESERVE_BYTES: int = 512 << 20
_OMX_AUTO_16GB_RESERVE_BYTES: int = 768 << 20
_OMX_AUTO_DEFAULT_RESERVE_BYTES: int = 1 << 30


def _read_safetensors_tensor_sizes(path: Path) -> dict[str, int]:
    """Read raw tensor byte spans (`hi - lo`) from a safetensors header without reading payload data."""
    try:
        file_size = int(path.stat().st_size)
        if file_size <= 8:
            return {}
        with open(path, "rb") as fp:
            raw_len = fp.read(8)
            if len(raw_len) != 8:
                return {}
            (hdr_len,) = struct.unpack("<Q", raw_len)
            if not (0 < hdr_len <= min(file_size - 8, 100_000_000)):
                return {}
            raw_hdr = fp.read(hdr_len)
            if len(raw_hdr) != hdr_len:
                return {}
        header = json.loads(raw_hdr.decode("utf-8"))
        if not isinstance(header, dict):
            return {}
    except (OSError, ValueError, TypeError, struct.error, UnicodeDecodeError):
        return {}
    sizes: dict[str, int] = {}
    for key, info in header.items():
        if key == "__metadata__" or not isinstance(info, dict):
            continue
        offsets = info.get("data_offsets")
        if (
            isinstance(offsets, (list, tuple))
            and len(offsets) == 2
            and isinstance(offsets[0], int)
            and not isinstance(offsets[0], bool)
            and isinstance(offsets[1], int)
            and not isinstance(offsets[1], bool)
        ):
            lo, hi = offsets[0], offsets[1]
            if 0 <= lo <= hi:
                sizes[str(key)] = hi - lo
    return sizes


def _ple_table_nbytes(table: Any) -> int:
    """Return exact raw byte footprint of an open `DiskBackedShardedEmbedding` without reading data."""
    total = 0
    for shard in getattr(table, "_shards", ()):
        for tensor in shard:
            shape = getattr(tensor, "shape", ())
            rows = int(shape[0]) if shape else 1
            total += rows * int(getattr(tensor, "row_bytes", 0))
    if total > 0:
        return total
    return int(getattr(table, "row_count", 0)) * int(getattr(table, "row_stride", 0))


def resolve_omx_auto_offload_ratio(
    *,
    total_memory_bytes: int | None = None,
    resident_bytes: int,
    cold_bytes: int | None = None,
    reserve_bytes: int | None = None,
    max_uma_fraction: float = 0.78,
    wired_limit_bytes: int | None = None,
) -> float:
    """Compute weight/memory-aware `auto` cold-expert offload ratio in `[0.0, 1.0]` for oMX packs.

    Stays `0.0` whenever estimated resident weights fit the Two-Cap UMA budget on `>= 16 GiB`
    hosts, and selects a positive offload ratio in `(0.0, 1.0]` when resident weights exceed
    safe Two-Cap headroom (e.g., an `8 GiB` host loading `~11-16 GB` oMX weights).
    """
    if total_memory_bytes is None:
        mem_b = int(host_phys_memory_bytes(default=0) or 0)
    else:
        if isinstance(total_memory_bytes, (bool, np.bool_)) or not isinstance(
            total_memory_bytes, (int, np.integer)
        ):
            raise ValueError(
                f"total_memory_bytes must be an int or None, got {total_memory_bytes!r}"
            )
        mem_b = int(total_memory_bytes)
    if mem_b <= 0:
        return 0.0
    if isinstance(resident_bytes, (bool, np.bool_)) or not isinstance(
        resident_bytes, (int, np.integer)
    ):
        raise ValueError(f"resident_bytes must be an int, got {resident_bytes!r}")
    res_b = int(resident_bytes)
    if res_b < 0:
        raise ValueError(f"resident_bytes must be non-negative, got {resident_bytes!r}")
    if res_b == 0:
        return 0.0
    eff_cold: int | None = None
    if cold_bytes is not None:
        if isinstance(cold_bytes, (bool, np.bool_)) or not isinstance(
            cold_bytes, (int, np.integer)
        ):
            raise ValueError(f"cold_bytes must be an int or None, got {cold_bytes!r}")
        eff_cold = int(cold_bytes)
        if eff_cold < 0:
            raise ValueError(f"cold_bytes must be non-negative, got {cold_bytes!r}")
    ram_gib = float(mem_b) / float(1 << 30)
    binding_cap, _, _, _ = ple_two_cap_bytes(
        host_ram_gib=ram_gib,
        max_uma_fraction=max_uma_fraction,
        wired_limit_bytes=wired_limit_bytes,
        respect_env=(total_memory_bytes is None),
    )
    if reserve_bytes is None:
        if mem_b <= (10 << 30):
            eff_reserve = _OMX_AUTO_8GB_RESERVE_BYTES
        elif mem_b <= (20 << 30):
            eff_reserve = _OMX_AUTO_16GB_RESERVE_BYTES
        else:
            eff_reserve = _OMX_AUTO_DEFAULT_RESERVE_BYTES
    else:
        if isinstance(reserve_bytes, (bool, np.bool_)) or not isinstance(
            reserve_bytes, (int, np.integer)
        ):
            raise ValueError(f"reserve_bytes must be an int or None, got {reserve_bytes!r}")
        eff_reserve = int(reserve_bytes)
        if eff_reserve < 0:
            raise ValueError(f"reserve_bytes must be non-negative, got {reserve_bytes!r}")
    usable = max(0, int(binding_cap) - eff_reserve)
    if res_b <= usable:
        return 0.0
    excess = res_b - usable
    if eff_cold is not None:
        if eff_cold <= 0:
            return 0.0
        return float(min(1.0, max(0.0, excess / float(eff_cold))))
    return float(min(1.0, max(0.0, excess / float(res_b))))


def _ple_tables(
    model,
    index,
    ple_path,
    ple_mmap,
    profile,
    ple_nocache="auto",
    *,
    weights_bytes: int | None = None,
    mtp_bytes: int = 0,
    reserve_bytes: int | None = None,
    planned_kv_bytes: int = 0,
    wired_limit_bytes: int | None = None,
):
    """Attach PLE tables to `model`, promoting Q4_g32 tables to `DeviceResidentShardedPLE` when unmapped.

    Non-Q4 (e.g., BF16) PLE tables cannot be promoted to `DeviceResidentShardedPLE`; when
    `ple_mmap` resolves to unmapped (`not mapped`), non-Q4 tables stay disk-backed to avoid
    large CPU-bytes copy bloat and emit a `UserWarning`.
    """
    c = model.config
    if not c.ple_layer_ids:
        return
    override = resolve_ple_path(ple_path)
    nocache = should_use_ple_nocache(ple_nocache)
    opened: dict[int, DiskBackedShardedEmbedding] = {}
    try:
        for ordinal, layer_id in enumerate(c.ple_layer_ids):
            layer_idx = layer_id - 1
            prefix = f"layers.{layer_idx}.ple.ple_embedding.ngram_embedding"
            names = [
                (key, path)
                for key, path in index.items()
                if _canonical(key).startswith(prefix + ".")
            ]
            raw_prefix = (
                names[0][0].split(".ngram_embedding.", 1)[0] + ".ngram_embedding"
                if names
                else prefix
            )
            sources = sorted({path for _, path in names})
            sidecar = None
            if override is not None:
                if override.is_dir() or override.suffix == ".safetensors":
                    sources, raw_prefix = override, prefix
                else:
                    sidecar = override
            hasher = NGramHasher(
                vocab_size=c.vocab_size,
                ngram_size=c.ngram_size,
                heads_per_ngram=c.heads_per_ngram,
                vocab_size_base=c.ngram_vocab_size_base,
                ple_layer_index=ordinal,
                eos_token_id=c.eos_id,
                vocab_divisor=c.make_ngram_vocab_size_divisible_by,
            )
            width, remainder = divmod(c.ple_embed_dim, hasher.ngram_heads)
            if not width or remainder:
                raise ValueError("PLE embedding width must cover all N-gram heads")
            # Always open lightweight header-only disk handle first (zero payload read)
            # so Q4_g32 resident promotion streams directly into MLX chunks without a
            # double-copy CPU bytes spike and non-Q4 (BF16) PLE falls back cleanly.
            opened[layer_idx] = DiskBackedShardedEmbedding(
                sources,
                prefix=raw_prefix,
                use_mmap=True,
                nocache=nocache,
                sidecar=sidecar,
                hasher=hasher,
                row_width=width,
                scale_quantized=False,
            )

        total_ple_bytes = sum(_ple_table_nbytes(tbl) for tbl in opened.values())
        should_kw: dict[str, Any] = {
            "weights_bytes": weights_bytes,
            "ple_bytes": total_ple_bytes if weights_bytes is not None else None,
            "mtp_bytes": mtp_bytes,
        }
        if reserve_bytes is not None:
            should_kw["reserve_bytes"] = reserve_bytes
        if planned_kv_bytes != 0:
            should_kw["planned_kv_bytes"] = planned_kv_bytes
        if wired_limit_bytes is not None:
            should_kw["wired_limit_bytes"] = wired_limit_bytes
        mapped = should_use_ple_mmap(
            ple_mmap,
            profile,
            **should_kw,
        )
        for layer_idx in list(opened):
            table = opened.pop(layer_idx)
            if not mapped and getattr(table, "_all_q4", False):
                for sf in getattr(table, "_files", ()):
                    set_nc = getattr(sf, "set_nocache", None)
                    if callable(set_nc):
                        try:
                            set_nc(True)
                        except OSError:
                            pass
                try:
                    resident = DeviceResidentShardedPLE.from_disk_embedding(table)
                finally:
                    table.close()
                model.ple_embeddings[layer_idx] = resident
            else:
                if not mapped and not getattr(table, "_all_q4", False):
                    warnings.warn(
                        f"Layer {layer_idx}: resident PLE selected (ple_mmap={ple_mmap!r}), "
                        "but DeviceResidentShardedPLE GPU promotion supports native affine "
                        "Q4_g32 PLE tables only; keeping non-Q4 PLE disk-backed to avoid "
                        "CPU copy bloat.",
                        UserWarning,
                        stacklevel=2,
                    )
                model.ple_embeddings[layer_idx] = table
    except BaseException:
        for tbl in opened.values():
            try:
                tbl.close()
            except Exception:
                pass
        for tbl in list(model.ple_embeddings.values()):
            try:
                tbl.close()
            except Exception:
                pass
        model.ple_embeddings.clear()
        raise


def _resolve_ple_hot_seed_jobs(
    model: Qwen4LanguageModel,
    directory: Path,
    *,
    ple_hot_seed_path: Any,
    ple_cache_bytes: int | None,
) -> tuple[list[tuple[int, DiskBackedShardedEmbedding, Path, bool]], int]:
    """Select eligible disk-backed Q4 PLE tables and hot-seed paths for async boot overlap."""
    model._ple_cache_bytes = None if ple_cache_bytes is None else int(ple_cache_bytes)
    eff_budget = (
        recommended_ple_cache_bytes()
        if ple_cache_bytes is None
        else int(ple_cache_bytes)
    )
    if eff_budget <= 0 or not model.ple_embeddings:
        return [], 0

    eligible: list[tuple[int, DiskBackedShardedEmbedding]] = [
        (layer_idx, tbl)
        for layer_idx, tbl in sorted(model.ple_embeddings.items())
        if isinstance(tbl, DiskBackedShardedEmbedding)
        and getattr(tbl, "use_mmap", True)
        and not isinstance(tbl, DeviceResidentShardedPLE)
        and not bool(getattr(tbl, "is_device_readable", False))
        and bool(getattr(tbl, "_all_q4", False))
        and int(getattr(tbl, "row_count", 0)) < 0xFFFFFFFF
    ]
    if not eligible:
        return [], 0

    per_table_budget = eff_budget // len(eligible)
    if per_table_budget <= 0:
        return [], 0

    jobs: list[tuple[int, DiskBackedShardedEmbedding, Path, bool]] = []
    if ple_hot_seed_path is None:
        for layer_idx, tbl in eligible:
            cand = directory / ple_hot_seed_filename(layer_idx)
            if os.path.lexists(cand):
                jobs.append((layer_idx, tbl, cand, False))
        return jobs, per_table_budget

    if isinstance(ple_hot_seed_path, Mapping):
        for raw_k in ple_hot_seed_path:
            if (
                isinstance(raw_k, (bool, np.bool_))
                or not isinstance(raw_k, (int, np.integer))
                or int(raw_k) < 0
            ):
                raise ValueError(
                    f"ple_hot_seed_path mapping keys must be non-negative layer indices; got {raw_k!r}"
                )
            k = int(raw_k)
            if k not in model.ple_embeddings:
                raise ValueError(
                    f"ple_hot_seed_path mapping key {k} is not a PLE layer in this checkpoint"
                )
        norm_map = {int(k): Path(v) for k, v in ple_hot_seed_path.items()}
        for layer_idx, tbl in eligible:
            if layer_idx in norm_map:
                jobs.append((layer_idx, tbl, norm_map[layer_idx], True))
        return jobs, per_table_budget

    raw_path = Path(ple_hot_seed_path)
    if raw_path.is_dir() and not os.path.islink(raw_path):
        for layer_idx, tbl in eligible:
            jobs.append((layer_idx, tbl, raw_path / ple_hot_seed_filename(layer_idx), True))
        return jobs, per_table_budget

    if len(eligible) != 1:
        raise ValueError(
            "Single ple_hot_seed_path file is ambiguous for multiple PLE layers; "
            "pass a directory or {layer_idx: path} mapping"
        )
    layer_idx, tbl = eligible[0]
    jobs.append((layer_idx, tbl, raw_path, True))
    return jobs, per_table_budget


def _attach_lru_expert_slab(
    config: Qwen4Config,
    module,
    layer_idx: int,
    layer_sources: dict[str, tuple[Path, str]],
    pool: ExpertOffloadPool,
    slab_capacity: int,
    *,
    prewarm_ids: np.ndarray | None = None,
) -> None:
    """Bind a fixed-capacity `[S, ...]` unified-memory LRU slab using safetensors headers only."""
    per_expert_matches: dict[str, dict[int, dict[str, tuple[Path, str]]]] = {}
    stacked: dict[str, tuple[Path, str]] = {}
    for field, (path, original) in layer_sources.items():
        match = _EXPERT.fullmatch(field)
        if match:
            idx, projection, sub = match.groups()
            per_expert_matches.setdefault(projection, {}).setdefault(
                int(idx), {}
            )[sub] = (path, original)
            continue
        dest = field
        if dest.startswith("mlp.experts."):
            dest = dest.replace("mlp.experts.", "mlp.switch_mlp.", 1)
            if dest.rsplit(".", 1)[-1] in ("gate_up_proj", "down_proj"):
                dest += ".weight"
        if dest in stacked:
            raise ValueError(f"Conflicting expert tensor {field}")
        stacked[dest] = (path, original)

    if per_expert_matches:
        if set(per_expert_matches) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError("Missing per-expert SwitchGLU projections")
        for projection, experts in per_expert_matches.items():
            if sorted(experts) != list(range(config.num_experts)):
                raise ValueError("Qwen4 expert IDs must be contiguous")
        has_fp8 = False
        gate_up_spec = None
        down_spec = None
        for projection, experts in per_expert_matches.items():
            sample = experts[0]
            if "weight_scale_inv" in sample:
                has_fp8 = True
            elif "scales" in sample:
                w_p, w_k = sample["weight"]
                s_p, s_k = sample["scales"]
                logical = (
                    config.moe_intermediate_size
                    if projection == "down_proj"
                    else config.hidden_size
                )
                spec = _quant_spec(
                    config,
                    _source_module(w_k),
                    pool.tensor_range(w_p, w_k),
                    pool.tensor_range(s_p, s_k),
                    logical,
                )
                if projection == "down_proj":
                    down_spec = spec
                else:
                    gate_up_spec = spec
        store = pool.register_layer(
            layer_idx,
            num_experts=config.num_experts,
            slab_capacity=slab_capacity,
            gate_up_mode="per_expert",
            gate_up_sources={
                "gate_proj": per_expert_matches["gate_proj"],
                "up_proj": per_expert_matches["up_proj"],
            },
            down_mode="per_expert",
            down_sources=per_expert_matches["down_proj"],
            gate_up_spec=gate_up_spec,
            down_spec=down_spec,
            fp8_block_size=_fp8_block_size(config) if has_fp8 else None,
        )
    else:
        prefix = "mlp.switch_mlp."
        fields_of = ("weight", "weight_scale_inv", "bias", "scales", "biases")

        def _collect(proj: str):
            return {
                f: stacked[prefix + proj + "." + f]
                for f in fields_of
                if prefix + proj + "." + f in stacked
            }

        gate_src = _collect("gate_proj")
        up_src = _collect("up_proj")
        gu_src = _collect("gate_up_proj")
        down_src = _collect("down_proj")
        if not down_src or (not (gate_src and up_src) and not gu_src):
            raise ValueError(
                f"Layer {layer_idx} missing SwitchGLU tensors for LRU expert offload"
            )

        has_fp8 = any(
            "weight_scale_inv" in d for d in (gate_src, up_src, gu_src, down_src)
        )
        gate_up_spec = None
        down_spec = None

        if gate_src and up_src:
            if set(gate_src) != set(up_src) or gu_src:
                raise ValueError("Gate and up expert weights must have the same layout")
            if "scales" in gate_src:
                gw_p, gw_k = gate_src["weight"]
                gs_p, gs_k = gate_src["scales"]
                uw_p, uw_k = up_src["weight"]
                us_p, us_k = up_src["scales"]
                gate_up_spec = _quant_spec(
                    config,
                    _source_module(gw_k),
                    pool.tensor_range(gw_p, gw_k),
                    pool.tensor_range(gs_p, gs_k),
                    config.hidden_size,
                )
                up_spec = _quant_spec(
                    config,
                    _source_module(uw_k),
                    pool.tensor_range(uw_p, uw_k),
                    pool.tensor_range(us_p, us_k),
                    config.hidden_size,
                )
                if gate_up_spec != up_spec:
                    raise ValueError("Gate and up expert quantization settings must match")
            gu_mode = "split_stacked"
            gu_sources = {"gate_proj": gate_src, "up_proj": up_src}
        else:
            if "scales" in gu_src:
                gw_p, gw_k = gu_src["weight"]
                gs_p, gs_k = gu_src["scales"]
                gate_up_spec = _quant_spec(
                    config,
                    _source_module(gw_k),
                    pool.tensor_range(gw_p, gw_k),
                    pool.tensor_range(gs_p, gs_k),
                    config.hidden_size,
                )
            gu_mode = "fused_stacked"
            gu_sources = gu_src

        if "scales" in down_src:
            dw_p, dw_k = down_src["weight"]
            ds_p, ds_k = down_src["scales"]
            down_spec = _quant_spec(
                config,
                _source_module(dw_k),
                pool.tensor_range(dw_p, dw_k),
                pool.tensor_range(ds_p, ds_k),
                config.moe_intermediate_size,
            )

        store = pool.register_layer(
            layer_idx,
            num_experts=config.num_experts,
            slab_capacity=slab_capacity,
            gate_up_mode=gu_mode,
            gate_up_sources=gu_sources,
            down_mode="stacked",
            down_sources=down_src,
            gate_up_spec=gate_up_spec,
            down_spec=down_spec,
            fp8_block_size=_fp8_block_size(config) if has_fp8 else None,
        )

    switch_glu = _SwitchGLU(config, num_experts=slab_capacity)
    store.allocate_and_bind_slab(switch_glu, prewarm_ids=prewarm_ids)
    switch_glu._offload = store
    module.mlp.switch_mlp = switch_glu


def _complete(
    model,
    component,
    values,
    names,
    *,
    offload_pool=None,
    offload_layer_sources=None,
    offload_layer_caps=None,
    offload_layer_prewarm=None,
    e8_manifest=None,
    e8_layer_set=None,
    e8_backend="auto",
    e8_fused_swiglu_min_rows=256,
    l5_manifest=None,
    l5_moe_layer_set=None,
    l5_dense_fields_by_layer=None,
    l5_backend="auto",
    l5_fused_swiglu_min_rows=128,
    xort_manifest=None,
    xort_moe_layer_set=None,
    xort_dense_fields_by_layer=None,
    omx_meta=None,
    omx_layer_set=None,
    omx_offload_sources=None,
    omx_offload_caps=None,
    omx_offload_prewarm=None,
    mpp_state=None,
):
    c = model.config
    if component == "embed_tokens":
        module = _replace(
            c, model.embed_tokens, values, _source_module(names["weight"])
        )
        model.embed_tokens = module
    else:
        parts = component.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        leaf = parts[-1]
        module = (
            parent[int(leaf)] if isinstance(parent, list) else getattr(parent, leaf)
        )
        if isinstance(module, nn.Linear):
            module = _replace(c, module, values, _source_module(names["weight"]))
            setattr(parent, leaf, module)
        else:
            is_e8_layer = (
                parts == ["layers", leaf]
                and e8_manifest is not None
                and e8_layer_set is not None
                and int(leaf) in e8_layer_set
            )
            is_l5_moe_layer = (
                parts == ["layers", leaf]
                and l5_manifest is not None
                and l5_moe_layer_set is not None
                and int(leaf) in l5_moe_layer_set
            )
            l5_dense_fields = (
                l5_dense_fields_by_layer.get(int(leaf))
                if (
                    parts == ["layers", leaf]
                    and l5_manifest is not None
                    and l5_dense_fields_by_layer
                )
                else None
            )
            is_omx_layer = (
                parts == ["layers", leaf]
                and omx_meta is not None
                and omx_layer_set is not None
                and int(leaf) in omx_layer_set
            )
            is_xort_moe_layer = (
                parts == ["layers", leaf]
                and xort_manifest is not None
                and xort_moe_layer_set is not None
                and int(leaf) in xort_moe_layer_set
            )
            xort_dense_fields = (
                xort_dense_fields_by_layer.get(int(leaf))
                if (
                    parts == ["layers", leaf]
                    and xort_manifest is not None
                    and xort_dense_fields_by_layer
                )
                else None
            )
            is_custom_adapter_layer = (
                is_e8_layer or is_l5_moe_layer or is_omx_layer or is_xort_moe_layer
            )
            omx_values: dict[str, mx.array] = {}
            if is_omx_layer:
                for k in list(values):
                    if _is_omx_switch_glu_field(k):
                        dest = (
                            k.replace("mlp.experts.", "mlp.switch_mlp.", 1)
                            if k.startswith("mlp.experts.")
                            else k
                        )
                        if dest in omx_values:
                            raise ValueError(f"Conflicting oMX-XORT expert tensor {k}")
                        omx_values[dest] = values.pop(k)
                        names.pop(k, None)
                    elif k.startswith(("mlp.switch_mlp.", "mlp.experts.")):
                        raise ValueError(
                            f"Layer {leaf}: conflicting non-oMX SwitchGLU tensor {k} in oMX-XORT layer"
                        )
            if (
                not is_custom_adapter_layer
                and parts == ["layers", leaf]
                and offload_pool is not None
                and offload_layer_caps is not None
                and int(leaf) in offload_layer_caps
            ):
                layer_idx = int(leaf)
                _attach_lru_expert_slab(
                    c,
                    module,
                    layer_idx,
                    offload_layer_sources[layer_idx],
                    offload_pool,
                    offload_layer_caps[layer_idx],
                    prewarm_ids=(
                        offload_layer_prewarm.get(layer_idx)
                        if offload_layer_prewarm
                        else None
                    ),
                )
            elif not is_custom_adapter_layer and parts[-2:-1] == ["layers"]:
                _expert_layout(c, values, names)
                if any(_is_mixed_switch_glu_field(k) for k in values):
                    layer_idx = int(leaf) if parts == ["layers", leaf] else None
                    _bind_mixed_switch_glu(
                        c, module.mlp.switch_mlp, layer_idx, values, names
                    )
            l5_retained_biases = _pop_retained_biases(
                module, l5_dense_fields, values, names
            )
            xort_retained_biases = _pop_retained_biases(
                module, xort_dense_fields, values, names
            )
            skip_dense_fields = (
                (l5_dense_fields | xort_dense_fields)
                if (l5_dense_fields and xort_dense_fields)
                else (l5_dense_fields or xort_dense_fields)
            )
            _fill(c, module, values, names, skip_paths=skip_dense_fields)
            if values:
                raise ValueError(
                    f"Unrecognized tensors in {component}: {sorted(values)}"
                )
            if l5_dense_fields:
                from fast_shared.l5_io import (
                    _build_l5_switch_glu_from_tensors,
                    load_l5_layer_tensors,
                    load_l5_linear,
                )

                layer_idx = int(leaf)
                l5_tensors = load_l5_layer_tensors(
                    l5_manifest.root, layer_idx, l5_manifest.layer_files[layer_idx]
                )
                try:
                    for rel in sorted(l5_dense_fields):
                        stem = f"layers.{layer_idx}.{rel}"
                        parent_mod, attr, target = _resolve_module_attr(module, rel)
                        has_expected_bias = getattr(target, "bias", None) is not None
                        fb_bias = l5_retained_biases.get(rel)
                        if not has_expected_bias and f"{stem}.bias" in l5_tensors:
                            raise ValueError(
                                f"Unexpected L5 overlay bias tensor {stem}.bias "
                                "on no-bias projection"
                            )
                        if (
                            has_expected_bias
                            and fb_bias is None
                            and f"{stem}.bias" not in l5_tensors
                        ):
                            raise ValueError(
                                f"Missing Qwen4 checkpoint tensor {rel}.bias"
                            )
                        l5_mod = load_l5_linear(
                            l5_tensors,
                            stem,
                            manifest=l5_manifest,
                            backend=l5_backend,
                            fallback_bias=fb_bias,
                        )
                        exp_out, exp_in = (
                            int(target.weight.shape[0]),
                            int(target.weight.shape[1]),
                        )
                        if (
                            int(l5_mod.out_features) != exp_out
                            or int(l5_mod.in_features) != exp_in
                        ):
                            raise ValueError(
                                f"L5 projection {stem} expected shape "
                                f"({exp_out}, {exp_in}), got "
                                f"({l5_mod.out_features}, {l5_mod.in_features})"
                            )
                        if l5_mod.bias is not None:
                            if l5_mod.bias.dtype not in (
                                mx.bfloat16,
                                mx.float16,
                                mx.float32,
                            ):
                                raise ValueError(
                                    f"L5 projection {stem}.bias has unsupported dtype "
                                    f"{l5_mod.bias.dtype}; expected bfloat16, float16, "
                                    "or float32"
                                )
                            if tuple(int(d) for d in l5_mod.bias.shape) != (exp_out,):
                                raise ValueError(
                                    f"L5 projection {stem}.bias expected shape "
                                    f"({exp_out},), got "
                                    f"{tuple(int(d) for d in l5_mod.bias.shape)}"
                                )
                        setattr(parent_mod, attr, l5_mod)
                    if is_l5_moe_layer:
                        module.mlp.switch_mlp = _build_l5_switch_glu_from_tensors(
                            l5_tensors,
                            layer_idx,
                            manifest=l5_manifest,
                            fused_swiglu_min_rows=l5_fused_swiglu_min_rows,
                            backend=l5_backend,
                        )
                finally:
                    l5_mod = None
                    del l5_tensors
            if xort_dense_fields:
                from fast_shared.xort_io import (
                    _build_xort_switch_glu_from_tensors,
                    load_xort_layer_tensors,
                    load_xort_linear,
                )

                layer_idx = int(leaf)
                xort_tensors = load_xort_layer_tensors(
                    xort_manifest.root, layer_idx, xort_manifest.layer_files[layer_idx]
                )
                try:
                    for rel in sorted(xort_dense_fields):
                        stem = f"layers.{layer_idx}.{rel}"
                        parent_mod, attr, target = _resolve_module_attr(module, rel)
                        has_expected_bias = getattr(target, "bias", None) is not None
                        fb_bias = xort_retained_biases.get(rel)
                        if not has_expected_bias and f"{stem}.bias" in xort_tensors:
                            raise ValueError(
                                f"Unexpected XORT overlay bias tensor {stem}.bias "
                                "on no-bias projection"
                            )
                        if (
                            has_expected_bias
                            and fb_bias is None
                            and f"{stem}.bias" not in xort_tensors
                        ):
                            raise ValueError(
                                f"Missing Qwen4 checkpoint tensor {rel}.bias"
                            )
                        xort_mod = load_xort_linear(
                            xort_tensors,
                            stem,
                            manifest=xort_manifest,
                            fallback_bias=fb_bias,
                        )
                        exp_out, exp_in = (
                            int(target.weight.shape[0]),
                            int(target.weight.shape[1]),
                        )
                        if (
                            int(xort_mod.out_features) != exp_out
                            or int(xort_mod.in_features) != exp_in
                        ):
                            raise ValueError(
                                f"XORT projection {stem} expected shape "
                                f"({exp_out}, {exp_in}), got "
                                f"({xort_mod.out_features}, {xort_mod.in_features})"
                            )
                        if xort_mod.bias is not None:
                            if xort_mod.bias.dtype not in (
                                mx.bfloat16,
                                mx.float16,
                                mx.float32,
                            ):
                                raise ValueError(
                                    f"XORT projection {stem}.bias has unsupported dtype "
                                    f"{xort_mod.bias.dtype}; expected bfloat16, float16, "
                                    "or float32"
                                )
                            if tuple(int(d) for d in xort_mod.bias.shape) != (exp_out,):
                                raise ValueError(
                                    f"XORT projection {stem}.bias expected shape "
                                    f"({exp_out},), got "
                                    f"{tuple(int(d) for d in xort_mod.bias.shape)}"
                                )
                        setattr(parent_mod, attr, xort_mod)
                    if is_xort_moe_layer:
                        module.mlp.switch_mlp = _build_xort_switch_glu_from_tensors(
                            xort_tensors,
                            layer_idx,
                            manifest=xort_manifest,
                            act="swiglu",
                        )
                finally:
                    xort_mod = None
                    del xort_tensors
            if hasattr(module, "pack"):
                if mpp_state is not None and parts == ["layers", leaf]:
                    with qwen4_mpp_pack_scope(mpp_state):
                        module.pack(release_sources=True)
                else:
                    with qwen4_mpp_pack_scope(enabled=False):
                        module.pack(release_sources=True)
            if is_e8_layer:
                from fast_shared.e8_lattice import load_e8_switch_glu_adapter

                layer_idx = int(leaf)
                module.mlp.switch_mlp = load_e8_switch_glu_adapter(
                    e8_manifest.root,
                    layer_idx,
                    e8_manifest.layer_files[layer_idx],
                    manifest=e8_manifest,
                    fused_swiglu_min_rows=e8_fused_swiglu_min_rows,
                    backend=e8_backend,
                )
            elif is_l5_moe_layer and not l5_dense_fields:
                from fast_shared.l5_io import load_l5_switch_glu_adapter

                layer_idx = int(leaf)
                module.mlp.switch_mlp = load_l5_switch_glu_adapter(
                    l5_manifest.root,
                    layer_idx,
                    l5_manifest.layer_files[layer_idx],
                    manifest=l5_manifest,
                    fused_swiglu_min_rows=l5_fused_swiglu_min_rows,
                    backend=l5_backend,
                )
            elif is_omx_layer:
                layer_idx = int(leaf)
                is_omx_off = (
                    offload_pool is not None
                    and omx_offload_caps is not None
                    and layer_idx in omx_offload_caps
                )
                _bind_omx_switch_glu(
                    c,
                    module,
                    layer_idx,
                    omx_values,
                    omx_meta,
                    offload_pool=(offload_pool if is_omx_off else None),
                    offload_sources=(
                        omx_offload_sources[layer_idx]
                        if (is_omx_off and omx_offload_sources is not None)
                        else None
                    ),
                    slab_capacity=(omx_offload_caps[layer_idx] if is_omx_off else None),
                    prewarm_cold_ids=(
                        omx_offload_prewarm.get(layer_idx)
                        if (is_omx_off and omx_offload_prewarm is not None)
                        else None
                    ),
                )
            if is_xort_moe_layer and not xort_dense_fields:
                from fast_shared.xort_io import (
                    _build_xort_switch_glu_from_tensors,
                    load_xort_layer_tensors,
                )

                layer_idx = int(leaf)
                xort_tensors = load_xort_layer_tensors(
                    xort_manifest.root, layer_idx, xort_manifest.layer_files[layer_idx]
                )
                try:
                    module.mlp.switch_mlp = _build_xort_switch_glu_from_tensors(
                        xort_tensors,
                        layer_idx,
                        manifest=xort_manifest,
                        act="swiglu",
                    )
                finally:
                    del xort_tensors
    _materialize(module)


_ST_FLOAT_MX_DTYPES: dict[str, mx.Dtype] = {
    "BF16": mx.bfloat16,
    "F16": mx.float16,
    "F32": mx.float32,
}


def _resolve_safe_rel_safetensors(
    directory: Path, raw_name: object, *, label: str
) -> Path:
    if (
        not isinstance(raw_name, str)
        or not raw_name
        or "\x00" in raw_name
        or "\\" in raw_name
    ):
        raise ValueError(f"Invalid {label}: {raw_name!r}")
    rel = Path(raw_name)
    if rel.is_absolute() or ".." in rel.parts or rel.suffix != ".safetensors":
        raise ValueError(f"Invalid {label}: {raw_name!r}")
    root = directory.resolve()
    resolved = (root / rel).resolve()
    if os.path.commonpath([str(root), str(resolved)]) != str(root) or resolved == root:
        raise ValueError(f"{label} escapes checkpoint directory: {raw_name!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing {label}: {resolved}")
    return resolved


def _read_st_tensor_info(
    sources: dict[str, tuple[Path, str]],
) -> dict[str, tuple[str, tuple[int, ...]]]:
    by_path: dict[Path, list[tuple[str, str]]] = defaultdict(list)
    for field, (path, key) in sources.items():
        by_path[Path(path)].append((field, key))
    info: dict[str, tuple[str, tuple[int, ...]]] = {}
    for path, items in by_path.items():
        with SafeTensorMMap(path, use_mmap=False, nocache=True) as sf:
            for field, key in items:
                tr = sf.tensor(key)
                info[field] = (tr.kind, tuple(int(d) for d in tr.shape))
    return info


def _read_raw_sources_to_mx(
    sources: dict[str, tuple[Path, str]],
) -> dict[str, mx.array]:
    """Read raw safetensors fields directly into MLX arrays without `mx.load` or NumPy staging."""
    by_path: dict[Path, list[tuple[str, str]]] = defaultdict(list)
    for field, (path, key) in sources.items():
        by_path[Path(path)].append((field, key))
    out: dict[str, mx.array] = {}
    for path, items in by_path.items():
        with SafeTensorMMap(path, use_mmap=False, nocache=True) as sf:
            for field, key in items:
                tr = sf.tensor(key)
                read_to_mx = getattr(tr, "read_all_to_mx", None)
                if callable(read_to_mx):
                    out[field] = read_to_mx()
                else:
                    from fast_shared.cold_head import SAFETENSORS_DTYPES

                    dt = np.dtype(SAFETENSORS_DTYPES[tr.kind])
                    buf = np.empty(tr.shape, dtype=dt)
                    tr.read_all_into(buf)
                    arr = mx.array(buf)
                    del buf
                    out[field] = arr.view(mx.bfloat16) if tr.kind == "BF16" else arr
    return out


def _open_bitwoven_head(
    hi4_path,
    lo4_path,
    active_vocab_size: int,
    *,
    expected_vocab: int,
    hidden_size: int,
    hi4_resident: bool | None,
    tied: bool,
):
    from fast_shared.cold_head import BitWovenQ8ColdLMHead

    eff_hi4_res = (not tied) if hi4_resident is None else bool(hi4_resident)
    bw_head = BitWovenQ8ColdLMHead(
        hi4_path,
        lo4_path,
        active_vocab_size,
        hi4_resident=eff_hi4_res,
        lo4_resident=False,
        tied_embeddings=tied,
    )
    if bw_head.full_vocab_size not in (int(expected_vocab), int(active_vocab_size)):
        got_v = bw_head.full_vocab_size
        bw_head.close()
        raise ValueError(
            f"Bit-woven cold head full_vocab_size={got_v} != expected vocab_size={expected_vocab}"
        )
    if bw_head.hidden_size != int(hidden_size):
        got_h = bw_head.hidden_size
        bw_head.close()
        raise ValueError(
            f"Bit-woven cold head hidden_size={got_h} != model hidden_size={hidden_size}"
        )
    return bw_head


def _infer_cold_head_spec_and_dtype(
    config: Qwen4Config,
    head_sources: dict[str, tuple[Path, str]],
    *,
    expected_hidden: int,
) -> tuple[dict | None, tuple[int, int] | None, mx.Dtype, int]:
    extra = set(head_sources) - {"weight", "scales", "biases", "bias", "weight_scale_inv"}
    if extra:
        raise ValueError(f"Unexpected lm_head checkpoint fields: {sorted(extra)}")
    info = _read_st_tensor_info(head_sources)
    w_kind, w_shape = info["weight"]
    if len(w_shape) != 2:
        raise ValueError(f"lm_head.weight must be 2D, got shape {w_shape}")
    full_vocab = int(w_shape[0])
    w_orig = head_sources["weight"][1]
    spec = None
    block = None
    if "weight_scale_inv" in info:
        block = _fp8_block_size(config)
        if w_shape[1] != int(expected_hidden):
            raise ValueError(
                f"lm_head.weight expected width {expected_hidden}, got {w_shape}"
            )
        out_dtype = mx.bfloat16
    elif "scales" in info:
        s_kind, s_shape = info["scales"]
        spec = _quant_spec(
            config,
            _source_module(w_orig),
            SimpleNamespace(shape=w_shape),
            SimpleNamespace(shape=s_shape),
            int(expected_hidden),
        )
        if spec["mode"] == "affine" and "biases" not in info:
            raise ValueError(f"Missing affine biases for {_source_module(w_orig)}")
        out_dtype = _ST_FLOAT_MX_DTYPES.get(s_kind, mx.bfloat16)
    else:
        if w_shape[1] != int(expected_hidden):
            raise ValueError(
                f"lm_head.weight expected width {expected_hidden}, got {w_shape}"
            )
        out_dtype = _ST_FLOAT_MX_DTYPES.get(w_kind, mx.bfloat16)
    return spec, block, out_dtype, full_vocab


def _validate_bitwoven_head_options(
    *,
    cold_head: bool,
    hi4_path,
    lo4_path,
    hi4_resident,
    tied_embeddings: bool | None = None,
    allow_deferred_paths: bool = False,
) -> None:
    if (hi4_path is None) != (lo4_path is None):
        raise ValueError(
            "cold_head_hi4_path and cold_head_lo4_path must be supplied together"
        )
    if hi4_resident is not None and not isinstance(hi4_resident, bool):
        raise ValueError(
            f"cold_head_hi4_resident must be bool or None, got {type(hi4_resident).__name__}"
        )
    if hi4_path is None:
        if hi4_resident is not None and not allow_deferred_paths:
            raise ValueError(
                "cold_head_hi4_resident requires cold_head_hi4_path and cold_head_lo4_path"
            )
        return
    if not cold_head:
        raise ValueError(
            "cold_head_hi4_path and cold_head_lo4_path require cold_head=True"
        )
    if tied_embeddings is True and hi4_resident is True:
        raise ValueError(
            "Resident Q8 bit-weaving is prohibited on tied-embedding models (Wave-3 guardrail); "
            "use cold_head_hi4_resident=False (Pure-SSD) or an untied lm_head."
        )


def _parse_configured_lm_head_vocab_size(
    raw: Any,
    *,
    label: str,
    max_vocab: int,
) -> int:
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        raise ValueError(f"{label} must be a positive int, got {raw!r}")
    val = int(raw)
    if val <= 0 or val > int(max_vocab):
        raise ValueError(
            f"{label}={val} must be in [1, config.vocab_size={max_vocab}]"
        )
    return val


def _configured_stored_lm_head_vocab_size(
    config: Qwen4Config,
    *,
    include_bitwoven: bool = False,
) -> int | None:
    """Return validated stored LM-head vocab size from `config.json` (`omx_xort.lm_head` / `bitwoven_lm_head`)."""
    max_vocab = int(config.vocab_size)
    omx_sv: int | None = None
    omx_cfg = getattr(config, "omx_xort", None)
    if isinstance(omx_cfg, Mapping):
        lm_cfg = omx_cfg.get("lm_head")
        if isinstance(lm_cfg, Mapping):
            raw_sv = lm_cfg.get("stored_vocab_size")
            if raw_sv is not None:
                omx_sv = _parse_configured_lm_head_vocab_size(
                    raw_sv,
                    label="omx_xort.lm_head.stored_vocab_size",
                    max_vocab=max_vocab,
                )
    bw_sv: int | None = None
    if include_bitwoven:
        bw_cfg = getattr(config, "bitwoven_lm_head", None)
        if isinstance(bw_cfg, Mapping):
            raw_bv = bw_cfg.get("vocab_size")
            if raw_bv is not None:
                bw_sv = _parse_configured_lm_head_vocab_size(
                    raw_bv,
                    label="bitwoven_lm_head.vocab_size",
                    max_vocab=max_vocab,
                )
    if omx_sv is not None and bw_sv is not None and omx_sv != bw_sv:
        raise ValueError(
            f"Conflicting LM-head vocab sizes in config.json: "
            f"omx_xort.lm_head.stored_vocab_size={omx_sv} != bitwoven_lm_head.vocab_size={bw_sv}"
        )
    return omx_sv if omx_sv is not None else bw_sv


def _finish_head(
    model,
    values,
    names,
    files,
    *,
    cold_head,
    cold_head_hi4_path=None,
    cold_head_lo4_path=None,
    cold_head_hi4_resident=None,
):
    c = model.config
    tied = bool(c.tie_word_embeddings) or str(names.get("weight", "")).endswith(
        "embed_tokens.weight"
    )
    _validate_bitwoven_head_options(
        cold_head=bool(cold_head),
        hi4_path=cold_head_hi4_path,
        lo4_path=cold_head_lo4_path,
        hi4_resident=cold_head_hi4_resident,
        tied_embeddings=tied,
    )
    weight = values["weight"]
    spec = None
    if "scales" in values:
        spec = _quant_spec(
            c, _source_module(names["weight"]), weight, values["scales"], c.hidden_size
        )
    if weight.shape[0] < model.active_vocab_size:
        raise ValueError("Checkpoint output head is smaller than the active vocabulary")
    block = _fp8_block_size(c) if "weight_scale_inv" in values else None
    rows = (
        slice(0, model.active_vocab_size)
        if model.sample_indices is None
        else model.sample_indices
    )
    model.lm_head = (
        HeadRows(**_decode_fp8(c, values), spec=spec).select(rows).pad_for_qmv()
    )
    _materialize(model.lm_head)
    if cold_head:
        if cold_head_hi4_path is not None:
            if model.sample_indices is None:
                warnings.warn(
                    "Ignoring cold_head_hi4_path/cold_head_lo4_path because lm_head is already resident "
                    "and sample_indices is None (pass resident_lm_head=False to serve the "
                    "bit-woven cold head directly).",
                    UserWarning,
                    stacklevel=2,
                )
                model._cold_lm_head = None
            else:
                model._cold_lm_head = _open_bitwoven_head(
                    cold_head_hi4_path,
                    cold_head_lo4_path,
                    model.active_vocab_size,
                    expected_vocab=int(weight.shape[0]),
                    hidden_size=int(c.hidden_size),
                    hi4_resident=cold_head_hi4_resident,
                    tied=tied,
                )
        else:
            model._cold_lm_head = ColdLMHead(
                {field: (files[key], key) for field, key in names.items()},
                model.active_vocab_size,
                spec=spec,
                fp8_block_size=block,
            )


def load_qwen4_model(
    model_dir,
    *,
    load_mtp=False,
    reserve_mtp_budget: bool | None = None,
    ple_mmap="auto",
    ple_nocache="auto",
    ple_path=None,
    ple_hot_seed_path=None,
    ple_cache_bytes: int | None = None,
    ple_reserve_bytes: int | None = None,
    ple_planned_kv_bytes: int = 0,
    gdn_chunkwise_wy="auto",
    profile="interactive",
    sample_indices=None,
    vocab_remapper=None,
    vocab_out=None,
    active_vocab_size=None,
    cold_head=True,
    cold_head_hi4_path=None,
    cold_head_lo4_path=None,
    cold_head_hi4_resident=None,
    fp32_router=False,
    cold_expert_offload_ratio="auto",
    cold_expert_hot_ids=None,
    cold_expert_use_mmap=None,
    cold_expert_cache_slots: int | None = None,
    cold_expert_eviction_policy: str = "decaying_lfu",
    e8_dir=None,
    e8_backend="auto",
    e8_fused_swiglu_min_rows=256,
    l5_dir=None,
    l5_backend="auto",
    l5_fused_swiglu_min_rows=128,
    xort_dir=None,
    resident_lm_head: bool | None = None,
    mmap_embeddings: bool | None = None,
    mmap_embeddings_cache_bytes: int = 8 * 1024 * 1024,
    mmap_embeddings_nocache: bool = True,
    mpp_w8a8: bool | None = None,
):
    if reserve_mtp_budget is not None and not isinstance(reserve_mtp_budget, bool):
        raise ValueError(
            f"reserve_mtp_budget must be bool or None, got {type(reserve_mtp_budget).__name__}"
        )
    # Count MTP bytes in Two-Cap PLE & oMX auto-offload budgets when MTP is eagerly loaded
    # (`load_mtp=True`) or when a caller deferring MTP load (`FastQwen4Engine` with
    # `load_mtp="auto"/True`) explicitly passes `reserve_mtp_budget=True`. Direct
    # `load_qwen4_model(..., load_mtp=False)` avoids overcharging unloaded MTP weights.
    eff_reserve_mtp = bool(load_mtp) if reserve_mtp_budget is None else bool(reserve_mtp_budget)
    if ple_reserve_bytes is not None:
        if isinstance(ple_reserve_bytes, (bool, np.bool_)) or int(ple_reserve_bytes) < 0:
            raise ValueError(
                f"ple_reserve_bytes must be a non-negative int or None, got {ple_reserve_bytes!r}"
            )
    if isinstance(ple_planned_kv_bytes, (bool, np.bool_)) or int(ple_planned_kv_bytes) < 0:
        raise ValueError(
            f"ple_planned_kv_bytes must be a non-negative int, got {ple_planned_kv_bytes!r}"
        )
    if resident_lm_head is not None and not isinstance(resident_lm_head, bool):
        raise ValueError(
            f"resident_lm_head must be bool or None, got {type(resident_lm_head).__name__}"
        )
    if mmap_embeddings is not None and not isinstance(mmap_embeddings, bool):
        raise ValueError(
            f"mmap_embeddings must be bool or None, got {type(mmap_embeddings).__name__}"
        )
    if not isinstance(mmap_embeddings_nocache, bool):
        raise ValueError(
            f"mmap_embeddings_nocache must be bool, got {type(mmap_embeddings_nocache).__name__}"
        )
    if isinstance(mmap_embeddings_cache_bytes, bool) or int(mmap_embeddings_cache_bytes) < 0:
        raise ValueError(
            f"mmap_embeddings_cache_bytes must be a non-negative int, got {mmap_embeddings_cache_bytes!r}"
        )
    if ple_cache_bytes is not None:
        if (
            isinstance(ple_cache_bytes, (bool, np.bool_))
            or not isinstance(ple_cache_bytes, (int, np.integer))
            or int(ple_cache_bytes) < 0
        ):
            raise ValueError(
                f"ple_cache_bytes must be None or a non-negative int, got {ple_cache_bytes!r}"
            )
        ple_cache_bytes = int(ple_cache_bytes)
    if ple_hot_seed_path is not None:
        if isinstance(ple_hot_seed_path, Mapping):
            for k, v in ple_hot_seed_path.items():
                if (
                    isinstance(k, (bool, np.bool_))
                    or not isinstance(k, (int, np.integer))
                    or int(k) < 0
                ):
                    raise ValueError(
                        f"ple_hot_seed_path keys must be non-negative ints, got {k!r}"
                    )
                if not isinstance(v, (str, os.PathLike)) or not str(v):
                    raise ValueError(
                        f"ple_hot_seed_path[{k!r}] must be a non-empty path, got {v!r}"
                    )
        elif not isinstance(ple_hot_seed_path, (str, os.PathLike)) or not str(
            ple_hot_seed_path
        ):
            raise ValueError(
                f"ple_hot_seed_path must be None, a non-empty path, or a layer->path mapping; got {ple_hot_seed_path!r}"
            )
    if mpp_w8a8 is not None and not isinstance(mpp_w8a8, bool):
        raise ValueError(
            f"mpp_w8a8 must be bool or None, got {type(mpp_w8a8).__name__}"
        )
    if cold_expert_use_mmap is not None and not isinstance(cold_expert_use_mmap, bool):
        raise ValueError(
            f"cold_expert_use_mmap must be bool or None, got {type(cold_expert_use_mmap).__name__}"
        )
    if cold_expert_eviction_policy not in ("decaying_lfu", "lru"):
        raise ValueError(
            "cold_expert_eviction_policy must be 'decaying_lfu' or 'lru', "
            f"got {cold_expert_eviction_policy!r}"
        )
    eff_cache_slots: int | None = None
    if cold_expert_cache_slots is not None:
        if isinstance(cold_expert_cache_slots, (bool, np.bool_)) or not isinstance(
            cold_expert_cache_slots, (int, np.integer)
        ):
            raise ValueError(
                f"cold_expert_cache_slots must be a non-negative int, got {cold_expert_cache_slots!r}"
            )
        eff_cache_slots = int(cold_expert_cache_slots)
        if eff_cache_slots < 0:
            raise ValueError(
                f"cold_expert_cache_slots must be >= 0, got {eff_cache_slots}"
            )
    if vocab_out is not None:
        from .vocab import normalize_vocab_profile

        norm_vocab_out = normalize_vocab_profile(vocab_out)
        if vocab_remapper is not None or sample_indices is not None:
            raise ValueError(
                "Pass at most one of sample_indices, vocab_remapper, or vocab_out"
            )
    else:
        norm_vocab_out = "full"
    directory = Path(model_dir)
    _validate_bitwoven_head_options(
        cold_head=bool(cold_head),
        hi4_path=cold_head_hi4_path,
        lo4_path=cold_head_lo4_path,
        hi4_resident=cold_head_hi4_resident,
        allow_deferred_paths=(directory / "config.json").is_file(),
    )
    if e8_backend not in ("auto", "nax", "simdgroup"):
        raise ValueError(
            f"Unsupported e8_backend={e8_backend!r}; expected 'auto', 'nax', or 'simdgroup'"
        )
    if e8_fused_swiglu_min_rows < 0:
        raise ValueError(
            f"e8_fused_swiglu_min_rows must be >= 0, got {e8_fused_swiglu_min_rows}"
        )
    if l5_backend not in ("auto", "nax", "simdgroup"):
        raise ValueError(
            f"Unsupported l5_backend={l5_backend!r}; expected 'auto', 'nax', or 'simdgroup'"
        )
    if l5_fused_swiglu_min_rows < 0:
        raise ValueError(
            f"l5_fused_swiglu_min_rows must be >= 0, got {l5_fused_swiglu_min_rows}"
        )
    config = Qwen4Config.from_model_dir(directory)
    has_cfg_bitwoven = bool(config.bitwoven_lm_head)
    if (
        has_cfg_bitwoven
        and bool(cold_head)
        and cold_head_hi4_path is None
        and cold_head_lo4_path is None
    ):
        bw_cfg = config.bitwoven_lm_head
        cold_head_hi4_path = _resolve_safe_rel_safetensors(
            directory, bw_cfg.get("hi4_file"), label="bitwoven_lm_head.hi4_file"
        )
        cold_head_lo4_path = _resolve_safe_rel_safetensors(
            directory, bw_cfg.get("lo4_file"), label="bitwoven_lm_head.lo4_file"
        )
        if cold_head_hi4_resident is None and "hi4_resident" in bw_cfg:
            cfg_hi4_res = bw_cfg["hi4_resident"]
            if not isinstance(cfg_hi4_res, bool):
                raise ValueError(
                    f"bitwoven_lm_head.hi4_resident must be bool, got {type(cfg_hi4_res).__name__}"
                )
            cold_head_hi4_resident = cfg_hi4_res
    if resident_lm_head is not None:
        eff_resident_lm_head = bool(resident_lm_head)
    elif config.cold_head_resident is not None:
        eff_resident_lm_head = bool(config.cold_head_resident)
    elif has_cfg_bitwoven:
        eff_resident_lm_head = False
    else:
        eff_resident_lm_head = True
    if not eff_resident_lm_head and not cold_head:
        raise ValueError("resident_lm_head=False requires cold_head=True")
    eff_mmap_embeddings = (
        bool(mmap_embeddings)
        if mmap_embeddings is not None
        else bool(config.mmap_embeddings)
    )
    _validate_bitwoven_head_options(
        cold_head=bool(cold_head),
        hi4_path=cold_head_hi4_path,
        lo4_path=cold_head_lo4_path,
        hi4_resident=cold_head_hi4_resident,
        tied_embeddings=bool(config.tie_word_embeddings),
    )
    index = _index(directory)

    e8_manifest = None
    e8_layer_set: set[int] = set()
    if e8_dir is not None:
        from fast_shared.e8_lattice import discover_e8_layer_files

        e8_manifest = discover_e8_layer_files(e8_dir)
        bad_layers = [
            li
            for li in e8_manifest.layer_files
            if not (0 <= li < config.num_hidden_layers)
        ]
        if bad_layers:
            raise ValueError(
                f"E8 manifest contains layer indices out of range "
                f"[0, {config.num_hidden_layers}): {bad_layers}"
            )
        e8_layer_set = set(e8_manifest.layer_files)

    l5_manifest = None
    l5_layer_set: set[int] = set()
    l5_moe_layer_set: set[int] = set()
    l5_incomplete_moe_layers: list[tuple[int, str, str]] = []
    l5_dense_fields_by_layer: dict[int, set[str]] = {}
    l5_dense_bias_fields_by_layer: dict[int, set[str]] = {}
    l5_projection_count = 0
    if l5_dir is not None:
        from fast_shared.l5_io import (
            discover_l5_layer_files,
            discover_l5_layer_projections,
        )

        l5_manifest = discover_l5_layer_files(l5_dir)
        if l5_manifest.kind not in ("dense", "moe", "mixed"):
            raise ValueError(
                f"Qwen4 direct load requires L5 manifest kind 'dense', 'moe', or 'mixed', "
                f"got {l5_manifest.kind!r} in {l5_manifest.root}"
            )
        l5_fused_by_layer, l5_bias_by_layer = discover_l5_layer_projections(
            l5_manifest, num_hidden_layers=config.num_hidden_layers
        )
        l5_layer_set = set(l5_manifest.layer_files)
        for li, stems in sorted(l5_fused_by_layer.items()):
            pfx = f"layers.{li}."
            sw_pfx = f"{pfx}mlp.switch_mlp."
            gu_stem = f"{sw_pfx}gate_up_proj"
            dn_stem = f"{sw_pfx}down_proj"
            l5_projection_count += len(stems)
            sw_stems = {s for s in stems if s.startswith(sw_pfx)}
            unexpected_sw = sorted(sw_stems - {gu_stem, dn_stem})
            if unexpected_sw:
                raise ValueError(
                    f"Unsupported Qwen4 L5 SwitchGLU projection(s) on layer {li}: "
                    f"{unexpected_sw}"
                )
            for s in sorted(sw_stems):
                sw_codec = l5_manifest.resolve_projection_spec(s)["codec"]
                if sw_codec != "l5_box_g64":
                    raise ValueError(
                        f"Unsupported L5 SwitchGLU codec {sw_codec!r} for {s!r}; "
                        "expected 'l5_box_g64'"
                    )
            has_gu = gu_stem in sw_stems
            has_dn = dn_stem in sw_stems
            if has_gu or has_dn:
                l5_moe_layer_set.add(li)
                if has_gu != has_dn:
                    l5_incomplete_moe_layers.append((li, gu_stem, dn_stem))
            dense_fields = {
                s[len(pfx) :] for s in stems if not s.startswith(sw_pfx)
            }
            if dense_fields:
                allowed_dense = _allowed_qwen4_l5_dense_fields(config.layer_types[li])
                unexpected_dense = sorted(dense_fields - allowed_dense)
                if unexpected_dense:
                    raise ValueError(
                        f"Unsupported Qwen4 L5 projection(s) on layer {li} "
                        f"(layer_type={config.layer_types[li]!r}): {unexpected_dense}; "
                        f"supported dense fields: {sorted(allowed_dense)}"
                    )
                l5_dense_fields_by_layer[li] = dense_fields
                bias_fields = {
                    s[len(pfx) :]
                    for s in l5_bias_by_layer.get(li, ())
                    if s[len(pfx) :] in dense_fields
                }
                allowed_bias = (
                    _QWEN4_L5_FULL_ATTN_FIELDS if config.attention_bias else frozenset()
                )
                unexpected_bias = sorted(bias_fields - allowed_bias)
                if unexpected_bias:
                    raise ValueError(
                        f"Unexpected L5 overlay bias tensor(s) on layer {li}: "
                        f"{[f'{rel}.bias' for rel in unexpected_bias]}"
                    )
                l5_dense_bias_fields_by_layer[li] = bias_fields
        if l5_manifest.kind == "dense" and l5_moe_layer_set:
            raise ValueError(
                f"L5 manifest kind 'dense' in {l5_manifest.root} cannot contain "
                f"MoE switch_mlp projections (layers {sorted(l5_moe_layer_set)}); "
                "use kind 'moe' or 'mixed'"
            )
        if l5_manifest.kind == "moe" and l5_dense_fields_by_layer:
            raise ValueError(
                f"L5 manifest kind 'moe' in {l5_manifest.root} cannot contain "
                f"dense projections (layers {sorted(l5_dense_fields_by_layer)}); "
                "use kind 'dense' or 'mixed'"
            )

    if e8_layer_set and l5_moe_layer_set:
        overlap = sorted(e8_layer_set & l5_moe_layer_set)
        if overlap:
            raise ValueError(
                f"Conflicting e8_dir and l5_dir both cover layer indices: {overlap}"
            )

    xort_manifest = None
    xort_layer_set: set[int] = set()
    xort_moe_layer_set: set[int] = set()
    xort_dense_fields_by_layer: dict[int, set[str]] = {}
    xort_dense_bias_fields_by_layer: dict[int, set[str]] = {}
    xort_projection_count = 0
    if xort_dir is not None:
        from fast_shared.xort_io import (
            discover_xort_layer_files,
            discover_xort_layer_projections,
        )

        xort_manifest = discover_xort_layer_files(
            xort_dir, num_hidden_layers=config.num_hidden_layers
        )
        xort_weight_by_layer, xort_bias_by_layer = discover_xort_layer_projections(
            xort_manifest, num_hidden_layers=config.num_hidden_layers
        )
        xort_layer_set = set(xort_manifest.layer_files)
        for li, stems in sorted(xort_weight_by_layer.items()):
            pfx = f"layers.{li}."
            xort_projection_count += len(stems)
            if f"{pfx}mlp.switch_mlp.gate_up_proj" in stems:
                xort_moe_layer_set.add(li)
            dense_fields = {
                s[len(pfx) :]
                for s in stems
                if not s.startswith(f"{pfx}mlp.switch_mlp.")
            }
            if dense_fields:
                allowed_dense = _allowed_qwen4_xort_dense_fields(
                    li, config.layer_types[li]
                )
                unexpected_dense = sorted(dense_fields - allowed_dense)
                if unexpected_dense:
                    l0_note = (
                        " (layer 0 GDN stems are protected)"
                        if (
                            li == 0
                            and config.layer_types[li] == "linear_attention"
                            and any(
                                rel in _QWEN4_XORT_LINEAR_ATTN_FIELDS
                                for rel in unexpected_dense
                            )
                        )
                        else ""
                    )
                    raise ValueError(
                        f"Unsupported Qwen4 packed-loader XORT projection(s) on layer {li} "
                        f"(layer_type={config.layer_types[li]!r}){l0_note}: {unexpected_dense}; "
                        f"supported dense fields: {sorted(allowed_dense)}"
                    )
                xort_dense_fields_by_layer[li] = dense_fields
                bias_fields = {
                    s[len(pfx) :]
                    for s in xort_bias_by_layer.get(li, ())
                    if s[len(pfx) :] in dense_fields
                }
                allowed_bias = (
                    _QWEN4_XORT_FULL_ATTN_FIELDS if config.attention_bias else frozenset()
                )
                unexpected_bias = sorted(bias_fields - allowed_bias)
                if unexpected_bias:
                    raise ValueError(
                        f"Unexpected XORT overlay bias tensor(s) on layer {li}: "
                        f"{[f'{rel}.bias' for rel in unexpected_bias]}"
                    )
                xort_dense_bias_fields_by_layer[li] = bias_fields
        if xort_manifest.kind == "dense" and xort_moe_layer_set:
            raise ValueError(
                f"XORT manifest kind 'dense' in {xort_manifest.root} cannot contain "
                f"MoE switch_mlp projections (layers {sorted(xort_moe_layer_set)}); "
                "use kind 'moe' or 'mixed'"
            )
        if xort_manifest.kind == "moe" and xort_dense_fields_by_layer:
            raise ValueError(
                f"XORT manifest kind 'moe' in {xort_manifest.root} cannot contain "
                f"dense projections (layers {sorted(xort_dense_fields_by_layer)}); "
                "use kind 'dense' or 'mixed'"
            )

    if xort_moe_layer_set and e8_layer_set:
        overlap = sorted(xort_moe_layer_set & e8_layer_set)
        if overlap:
            raise ValueError(
                f"Conflicting xort_dir and e8_dir both cover layer indices: {overlap}"
            )
    if xort_moe_layer_set and l5_moe_layer_set:
        overlap = sorted(xort_moe_layer_set & l5_moe_layer_set)
        if overlap:
            raise ValueError(
                f"Conflicting xort_dir and l5_dir both cover layer indices: {overlap}"
            )
    if xort_dense_fields_by_layer and l5_dense_fields_by_layer:
        dense_overlap = sorted(
            f"layers.{li}.{rel}"
            for li in (set(xort_dense_fields_by_layer) & set(l5_dense_fields_by_layer))
            for rel in (xort_dense_fields_by_layer[li] & l5_dense_fields_by_layer[li])
        )
        if dense_overlap:
            raise ValueError(
                f"Conflicting xort_dir and l5_dir both cover dense projections: "
                f"{dense_overlap}"
            )

    omx_meta = None
    if config.omx_xort:
        from fast_shared.moe_xort_mixed_metal import validate_omx_xort_metadata

        omx_meta = validate_omx_xort_metadata(
            {"omx_xort": config.omx_xort},
            num_layers=config.num_hidden_layers,
            num_experts=config.num_experts,
            default_act="swiglu",
        )
        if config.mixed_bit_experts:
            raise ValueError(
                "Conflicting config.json metadata: both 'omx_xort' and 'mixed_bit_experts' are present"
            )

    mixed_layer_set: set[int] = set()
    omx_layer_set: set[int] = set()
    for original in index:
        key = _canonical(original)
        if m_lay := _LAYER.match(key):
            comp = m_lay[0][:-1]
            fld = key[m_lay.end() :]
            if comp.startswith("layers."):
                if _is_mixed_switch_glu_field(fld):
                    mixed_layer_set.add(int(comp.split(".", 1)[1]))
                if _is_omx_switch_glu_field(fld):
                    omx_layer_set.add(int(comp.split(".", 1)[1]))

    if omx_layer_set and omx_meta is None:
        raise ValueError(
            f"Layers {sorted(omx_layer_set)} contain oMX-XORT expert tensors without "
            "config.json['omx_xort'] metadata"
        )
    if omx_layer_set and (e8_layer_set | l5_moe_layer_set | xort_moe_layer_set):
        overlap = sorted(
            omx_layer_set & (e8_layer_set | l5_moe_layer_set | xort_moe_layer_set)
        )
        if overlap:
            raise ValueError(
                f"Conflicting oMX-XORT and e8_dir/l5_dir/xort_dir both cover layer indices: {overlap}"
            )
    if l5_incomplete_moe_layers:
        li, gu_stem, dn_stem = l5_incomplete_moe_layers[0]
        raise ValueError(
            f"L5 layer {li} must provide both {gu_stem!r} and {dn_stem!r}"
        )
    if omx_layer_set and mixed_layer_set:
        overlap = sorted(omx_layer_set & mixed_layer_set)
        if overlap:
            raise ValueError(
                f"Conflicting oMX-XORT and mixed-bit SwitchGLU tensors cover layer indices: {overlap}"
            )

    custom_adapter_layers = e8_layer_set | l5_moe_layer_set | xort_moe_layer_set
    all_layers_resident_custom = (
        len(custom_adapter_layers | mixed_layer_set | omx_layer_set) == config.num_hidden_layers
    )
    standard_moe_layers = (
        set(range(config.num_hidden_layers))
        - (custom_adapter_layers | mixed_layer_set | omx_layer_set)
    )
    if eff_cache_slots is not None:
        if not omx_layer_set:
            raise ValueError(
                "cold_expert_cache_slots is only supported on oMX-XORT checkpoints"
            )
        if eff_cache_slots > int(config.num_experts):
            raise ValueError(
                f"cold_expert_cache_slots ({eff_cache_slots}) exceeds num_experts ({config.num_experts})"
            )
    shard_sizes_cache: dict[Path, dict[str, int]] = {}
    has_lm_head_in_index = any(
        _canonical(original).startswith("lm_head.") for original in index
    )
    tied_mmap_embed_supplies_resident_head = bool(
        eff_mmap_embeddings
        and getattr(config, "tie_word_embeddings", False)
        and eff_resident_lm_head
        and not has_lm_head_in_index
    )

    def _estimate_header_bytes(
        *,
        std_caps: dict[int, int] | None = None,
        omx_caps: dict[int, int] | None = None,
    ) -> tuple[int, int, int]:
        resident_b = 0
        mtp_b = 0
        omx_cold_b = 0
        for original, path in index.items():
            key = _canonical(original)
            if key.startswith(("visual.", "vision_tower.", "vision_model.")):
                continue
            if ".ple.ple_embedding." in key:
                continue
            sizes = shard_sizes_cache.get(path)
            if sizes is None:
                sizes = _read_safetensors_tensor_sizes(path)
                shard_sizes_cache[path] = sizes
            sz = sizes.get(original, 0)
            if key.startswith("mtp."):
                mtp_b += sz
                continue
            if match := _LAYER.match(key):
                component = match[0][:-1]
                field = key[match.end() :]
            else:
                component, _, field = key.partition(".")
            if (
                component == "embed_tokens"
                and eff_mmap_embeddings
                and not tied_mmap_embed_supplies_resident_head
            ):
                continue
            if component == "lm_head" and not eff_resident_lm_head:
                continue
            if component.startswith("layers."):
                layer_idx = int(component.split(".", 1)[1])
                if (
                    layer_idx in e8_layer_set
                    and field.startswith(("mlp.switch_mlp.", "mlp.experts."))
                ):
                    continue
                if layer_idx in l5_layer_set:
                    if layer_idx in l5_moe_layer_set and field.startswith(
                        ("mlp.switch_mlp.", "mlp.experts.")
                    ):
                        continue
                    l5_dense = l5_dense_fields_by_layer.get(layer_idx)
                    if l5_dense and (
                        (
                            field.endswith(
                                (".weight", ".scales", ".biases", ".weight_scale_inv")
                            )
                            and field.rsplit(".", 1)[0] in l5_dense
                        )
                        or (
                            field.endswith(".bias")
                            and field.rsplit(".", 1)[0]
                            in l5_dense_bias_fields_by_layer.get(layer_idx, ())
                        )
                    ):
                        continue
                if layer_idx in xort_layer_set:
                    if layer_idx in xort_moe_layer_set and field.startswith(
                        ("mlp.switch_mlp.", "mlp.experts.")
                    ):
                        continue
                    xort_dense = xort_dense_fields_by_layer.get(layer_idx)
                    if xort_dense and (
                        (
                            field.endswith(
                                (".weight", ".scales", ".biases", ".weight_scale_inv")
                            )
                            and field.rsplit(".", 1)[0] in xort_dense
                        )
                        or (
                            field.endswith(".bias")
                            and field.rsplit(".", 1)[0]
                            in xort_dense_bias_fields_by_layer.get(layer_idx, ())
                        )
                    ):
                        continue
                if layer_idx in omx_layer_set and _is_omx_cold_xort_field(field):
                    nh_dn_list = (
                        omx_meta.get("n_hot_down_per_layer")
                        if omx_meta is not None
                        else None
                    )
                    is_decoupled_omx = (
                        nh_dn_list is not None
                        and omx_meta is not None
                        and int(nh_dn_list[layer_idx])
                        != int(omx_meta["n_hot_per_layer"][layer_idx])
                    )
                    if not is_decoupled_omx:
                        omx_cold_b += sz
                    if omx_caps and layer_idx in omx_caps and omx_meta is not None:
                        e_cold = max(
                            1,
                            int(config.num_experts)
                            - int(omx_meta["n_hot_per_layer"][layer_idx]),
                        )
                        resident_b += (sz * int(omx_caps[layer_idx])) // e_cold
                    else:
                        resident_b += sz
                    continue
                if (
                    std_caps
                    and layer_idx in std_caps
                    and field.startswith(("mlp.switch_mlp.", "mlp.experts."))
                ):
                    resident_b += (sz * int(std_caps[layer_idx])) // max(
                        1, int(config.num_experts)
                    )
                    continue
            resident_b += sz

        seen_overlay: set[Path] = set()
        for manifest in (e8_manifest, l5_manifest, xort_manifest):
            if manifest is None:
                continue
            for ov_path in getattr(manifest, "layer_files", {}).values():
                p = Path(ov_path)
                if p not in seen_overlay:
                    seen_overlay.add(p)
                    try:
                        resident_b += int(p.stat().st_size)
                    except OSError:
                        pass
        if not eff_resident_lm_head and cold_head_hi4_path is not None:
            eff_hi4_res = (
                (not bool(config.tie_word_embeddings))
                if cold_head_hi4_resident is None
                else bool(cold_head_hi4_resident)
            )
            if eff_hi4_res:
                try:
                    resident_b += int(Path(cold_head_hi4_path).stat().st_size)
                except OSError:
                    pass
        return resident_b, mtp_b, omx_cold_b

    is_auto_ratio = (
        isinstance(cold_expert_offload_ratio, str)
        and cold_expert_offload_ratio.strip().lower() == "auto"
    )
    if omx_layer_set and not standard_moe_layers:
        if is_auto_ratio:
            est_res_b, est_mtp_b, est_cold_b = _estimate_header_bytes()
            eff_offload_ratio = resolve_omx_auto_offload_ratio(
                resident_bytes=est_res_b + (est_mtp_b if eff_reserve_mtp else 0),
                cold_bytes=est_cold_b,
            )
        else:
            from fast_shared.xort_io import resolve_omx_cold_expert_offload_ratio

            eff_offload_ratio = resolve_omx_cold_expert_offload_ratio(
                cold_expert_offload_ratio
            )
    elif (
        all_layers_resident_custom
        and is_auto_ratio
        and cold_expert_hot_ids is None
        and eff_cache_slots is None
    ):
        eff_offload_ratio = 0.0
    else:
        est_model_weight_gb: float | None = None
        if is_auto_ratio:
            est_res_b, est_mtp_b, _est_cold_b = _estimate_header_bytes()
            est_tot_b = int(est_res_b) + (int(est_mtp_b) if eff_reserve_mtp else 0)
            if est_tot_b > 0:
                est_model_weight_gb = float(est_tot_b) / float(1 << 30)
        eff_offload_ratio = resolve_cold_expert_offload_ratio(
            cold_expert_offload_ratio,
            num_experts=config.num_experts,
            model_weight_gb=est_model_weight_gb,
        )
    hot_ids_map = (
        {int(k): v for k, v in cold_expert_hot_ids.items()}
        if cold_expert_hot_ids is not None
        else None
    )
    if (
        eff_cache_slots is not None
        and not is_auto_ratio
        and eff_offload_ratio == 0.0
        and hot_ids_map is None
    ):
        raise ValueError(
            "cold_expert_cache_slots requires cold_expert_offload_ratio > 0.0 (or 'auto')"
        )
    if mixed_layer_set and (
        (not is_auto_ratio and eff_offload_ratio > 0.0)
        or (hot_ids_map is not None and any(li in mixed_layer_set for li in hot_ids_map))
    ):
        raise ValueError(
            "Cold-expert LRU offload is not supported on mixed-bit SwitchGLU layers; "
            "pass cold_expert_offload_ratio=0.0."
        )

    offload_layer_caps: dict[int, int] = {}
    offload_layer_prewarm: dict[int, np.ndarray] = {}
    omx_offload_caps: dict[int, int] = {}
    omx_offload_prewarm: dict[int, np.ndarray] = {}
    has_any_omx_cold = False

    if eff_offload_ratio > 0.0 or hot_ids_map is not None or eff_cache_slots is not None:
        for li in range(config.num_hidden_layers):
            if li in custom_adapter_layers or li in mixed_layer_set:
                continue
            if li in omx_layer_set:
                assert omx_meta is not None
                n_hot = int(omx_meta["n_hot_per_layer"][li])
                nh_dn_list = omx_meta.get("n_hot_down_per_layer")
                n_hot_dn = int(nh_dn_list[li]) if nh_dn_list is not None else n_hot
                if n_hot_dn != n_hot:
                    if is_auto_ratio and not (
                        (hot_ids_map is not None and li in hot_ids_map)
                        or eff_cache_slots is not None
                    ):
                        continue
                    raise ValueError(
                        f"Layer {li}: cold-expert offload is not supported for decoupled oMX-XORT "
                        f"(n_hot_gu={n_hot} != n_hot_down={n_hot_dn}); pass cold_expert_offload_ratio=0.0."
                    )
                e_cold = int(config.num_experts) - n_hot
                if e_cold <= 0:
                    continue
                has_any_omx_cold = True
                if hot_ids_map is not None and li in hot_ids_map:
                    sel = select_hot_expert_ids(
                        config.num_experts,
                        eff_offload_ratio,
                        hot_expert_ids=hot_ids_map[li],
                    )
                    prewarm_cold = np.asarray(
                        [int(e) - n_hot for e in sel if int(e) >= n_hot],
                        dtype=np.int32,
                    )
                    cap = int(prewarm_cold.size)
                    if eff_cache_slots is not None:
                        if eff_cache_slots >= e_cold:
                            raise ValueError(
                                f"Layer {li}: cold_expert_cache_slots ({eff_cache_slots}) must be < e_cold ({e_cold})"
                            )
                        cap = min(cap, eff_cache_slots)
                        prewarm_cold = prewarm_cold[:cap]
                    if cap < e_cold:
                        omx_offload_caps[li] = cap
                        omx_offload_prewarm[li] = prewarm_cold
                elif eff_offload_ratio > 0.0 or eff_cache_slots is not None:
                    from fast_shared.xort_io import compute_omx_cold_slab_capacity

                    cap = compute_omx_cold_slab_capacity(
                        e_cold, eff_offload_ratio, cache_slots=eff_cache_slots
                    )
                    if cap < e_cold:
                        omx_offload_caps[li] = cap
                        omx_offload_prewarm[li] = (
                            np.empty((0,), dtype=np.int32)
                            if eff_offload_ratio >= 1.0
                            else np.arange(cap, dtype=np.int32)
                        )
                continue
            if hot_ids_map is not None and li in hot_ids_map:
                prewarm = select_hot_expert_ids(
                    config.num_experts,
                    eff_offload_ratio,
                    hot_expert_ids=hot_ids_map[li],
                )
                if int(prewarm.size) < config.num_experts:
                    offload_layer_caps[li] = int(prewarm.size)
                    offload_layer_prewarm[li] = prewarm
            elif eff_offload_ratio > 0.0:
                cap = slab_capacity_for_ratio(
                    config.num_experts, eff_offload_ratio
                )
                if cap < config.num_experts:
                    offload_layer_caps[li] = cap
        if (
            omx_layer_set
            and eff_cache_slots is not None
            and eff_cache_slots > 0
            and not has_any_omx_cold
        ):
            raise ValueError(
                f"cold_expert_cache_slots={eff_cache_slots} invalid when no oMX-XORT layer has cold experts"
            )

    has_any_offload = bool(offload_layer_caps or omx_offload_caps)
    eff_fp32_router = bool(fp32_router)
    rec_rt = (
        config.omx_xort.get("recommended_runtime")
        if isinstance(config.omx_xort, dict)
        else None
    )
    if not eff_fp32_router and (
        has_cfg_bitwoven
        or (isinstance(rec_rt, dict) and rec_rt.get("fp32_router") is True)
    ):
        warnings.warn(
            "Loading 16 GB residency Qwen4 checkpoint with fp32_router=False; "
            "pass fp32_router=True for qualified routing accuracy.",
            UserWarning,
            stacklevel=2,
        )
    model = Qwen4LanguageModel(config, load_mtp=load_mtp, fp32_router=eff_fp32_router)
    if not eff_resident_lm_head:
        model.lm_head = None
    model._model_dir = directory
    model._fp32_router = eff_fp32_router
    eff_model_offload_ratio = float(eff_offload_ratio) if has_any_offload else 0.0
    if has_any_offload and eff_model_offload_ratio == 0.0 and omx_offload_caps:
        assert omx_meta is not None
        first_li = min(omx_offload_caps)
        first_ec = int(config.num_experts) - int(omx_meta["n_hot_per_layer"][first_li])
        eff_model_offload_ratio = float(first_ec - omx_offload_caps[first_li]) / float(
            max(1, first_ec)
        )
    model._cold_expert_offload_ratio = eff_model_offload_ratio
    model._cold_expert_cache_slots = eff_cache_slots
    model._cold_expert_eviction_policy = str(cold_expert_eviction_policy)
    if has_any_offload:
        pool_use_mmap = (
            None if cold_expert_use_mmap is None else bool(cold_expert_use_mmap)
        )
        if omx_offload_caps and not offload_layer_caps:
            from fast_shared.xort_io import OmxXortOffloadPool

            offload_pool = OmxXortOffloadPool(
                use_mmap=pool_use_mmap,
                nocache=None,
                eviction_policy=cold_expert_eviction_policy,
            )
        else:
            offload_pool = ExpertOffloadPool(
                use_mmap=pool_use_mmap,
                nocache=None,
                eviction_policy=cold_expert_eviction_policy,
            )
    else:
        offload_pool = None
    model._expert_offload_pool = offload_pool
    model._l5_dir = None
    model._l5_backend = None
    model._l5_load_stats = None
    model._xort_dir = None
    model._xort_installed_layers = ()
    model._xort_load_stats = None
    mpp_state = create_qwen4_mpp_pack_state(mpp_w8a8=mpp_w8a8)
    model._mpp_state = mpp_state
    # Release placeholder lazy `_SwitchGLU` tensors on E8/L5/oMX layers BEFORE any shard eval.
    for li in custom_adapter_layers | omx_layer_set:
        model.layers[li].mlp.switch_mlp = None
    for li in mixed_layer_set - custom_adapter_layers:
        model.layers[li].mlp.switch_mlp.pop("gate_up_proj", None)
        model.layers[li].mlp.switch_mlp.pop("down_proj", None)
    cfg_stored_v = _configured_stored_lm_head_vocab_size(
        config,
        include_bitwoven=bool(cold_head_hi4_path is not None or has_cfg_bitwoven),
    )
    if norm_vocab_out != "full":
        from .tokenizer import Qwen4Tokenizer
        from .vocab import Qwen4VocabRemapper

        tok = Qwen4Tokenizer(directory)
        vocab_remapper = Qwen4VocabRemapper(tok, profile=norm_vocab_out)
        if active_vocab_size is None:
            active_vocab_size = min(int(tok.mapped_vocab_size), int(config.vocab_size))
    elif active_vocab_size is None:
        if cfg_stored_v is not None:
            active_vocab_size = min(int(model.active_vocab_size), int(cfg_stored_v))
    if active_vocab_size is not None:
        if not 0 < active_vocab_size <= config.vocab_size:
            raise ValueError("active_vocab_size must fit the configured vocabulary")
        model.active_vocab_size = active_vocab_size
    if vocab_remapper is not None:
        if sample_indices is not None:
            raise ValueError("Pass either sample_indices or a vocabulary remapper")
        sample_indices = vocab_remapper.new_to_old
        model._vocab_profile = str(vocab_remapper.profile)
    elif sample_indices is not None:
        model._vocab_profile = "custom"
    else:
        model._vocab_profile = "full"
    if sample_indices is not None:
        ids = np.asarray(sample_indices)
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= model.active_vocab_size))
            or len(np.unique(ids)) != ids.size
        ):
            raise ValueError(
                "sample_indices must be unique original token IDs in the active vocabulary"
            )
        model.sample_indices = ids.astype(np.int32, copy=True)

    ple_seed_cancel = Event()
    ple_seed_thread: Thread | None = None
    ple_seed_results: dict[int, ZipfianPackedPLECache] = {}
    ple_seed_warnings: list[str] = []
    ple_seed_error: list[BaseException] = []

    try:
        model.set_gdn_chunkwise_wy(gdn_chunkwise_wy)
        est_ple_weights_b: int | None = None
        est_ple_mtp_b = 0
        if config.ple_layer_ids:
            est_ple_weights_b, raw_mtp_b, _ = _estimate_header_bytes(
                std_caps=offload_layer_caps,
                omx_caps=omx_offload_caps,
            )
            est_ple_mtp_b = raw_mtp_b if eff_reserve_mtp else 0
        _ple_tables(
            model,
            index,
            ple_path,
            ple_mmap,
            profile,
            ple_nocache=ple_nocache,
            weights_bytes=est_ple_weights_b,
            mtp_bytes=est_ple_mtp_b,
            reserve_bytes=None if ple_reserve_bytes is None else int(ple_reserve_bytes),
            planned_kv_bytes=int(ple_planned_kv_bytes),
        )
        ple_seed_jobs, ple_seed_budget = _resolve_ple_hot_seed_jobs(
            model,
            directory,
            ple_hot_seed_path=ple_hot_seed_path,
            ple_cache_bytes=ple_cache_bytes,
        )
        if ple_seed_jobs:
            def _ple_seed_worker() -> None:
                local_caches: dict[int, ZipfianPackedPLECache] = {}
                try:
                    for l_idx, tbl, seed_p, is_explicit in ple_seed_jobs:
                        if ple_seed_cancel.is_set():
                            break
                        built = load_preseeded_ple_cache(
                            tbl,
                            budget_bytes=ple_seed_budget,
                            hot_seed_path=seed_p,
                            layer_idx=l_idx,
                            explicit=is_explicit,
                            nocache=True,
                            cancel_event=ple_seed_cancel,
                            warn_out=ple_seed_warnings,
                        )
                        if built is not None:
                            if ple_seed_cancel.is_set():
                                built.clear()
                                break
                            local_caches[l_idx] = built
                    if ple_seed_cancel.is_set():
                        for pc in local_caches.values():
                            pc.clear()
                        local_caches.clear()
                    else:
                        ple_seed_results.update(local_caches)
                except BaseException as exc:
                    for pc in local_caches.values():
                        try:
                            pc.clear()
                        except Exception:
                            pass
                    local_caches.clear()
                    ple_seed_error.append(exc)

            ple_seed_thread = Thread(
                target=_ple_seed_worker,
                name="fast-qwen4-ple-hot-seed",
                daemon=True,
            )
            ple_seed_thread.start()
        offload_layer_sources: dict[int, dict[str, tuple[Path, str]]] = defaultdict(dict)
        omx_offload_sources: dict[int, dict[str, tuple[Path, str]]] = defaultdict(dict)

        by_shard = defaultdict(list)
        remaining = defaultdict(int)
        names = defaultdict(dict)
        pending = defaultdict(dict)
        all_base_shards: set[Path] = set()
        embed_sources: dict[str, tuple[Path, str]] = {}
        lm_head_sources: dict[str, tuple[Path, str]] = {}
        skipped_e8_moe_keys = 0
        skipped_l5_moe_keys = 0
        skipped_l5_dense_keys = 0
        skipped_xort_moe_keys = 0
        skipped_xort_dense_keys = 0
        for original, path in index.items():
            all_base_shards.add(path)
            key = _canonical(original)
            if key.startswith(("visual.", "vision_tower.", "vision_model.")):
                continue
            if key.startswith("mtp.") and not load_mtp:
                continue
            if ".ple.ple_embedding." in key:
                # The table and hash metadata belong to the CPU lookup, not
                # the MLX layer. This also covers the resident CPU profile.
                continue
            if match := _LAYER.match(key):
                component = match[0][:-1]
                field = key[match.end() :]
            elif key.startswith("mtp."):
                scope, leaf, field = key.split(".", 2)
                component = f"{scope}.{leaf}"
            else:
                component, _, field = key.partition(".")
            if (
                e8_layer_set
                and component.startswith("layers.")
                and field.startswith(("mlp.switch_mlp.", "mlp.experts."))
            ):
                layer_idx = int(component.split(".", 1)[1])
                if layer_idx in e8_layer_set:
                    skipped_e8_moe_keys += 1
                    continue
            if l5_layer_set and component.startswith("layers."):
                layer_idx = int(component.split(".", 1)[1])
                if layer_idx in l5_moe_layer_set and field.startswith(
                    ("mlp.switch_mlp.", "mlp.experts.")
                ):
                    skipped_l5_moe_keys += 1
                    continue
                l5_dense = l5_dense_fields_by_layer.get(layer_idx)
                if l5_dense:
                    if (
                        field.endswith(
                            (".weight", ".scales", ".biases", ".weight_scale_inv")
                        )
                        and field.rsplit(".", 1)[0] in l5_dense
                    ):
                        skipped_l5_dense_keys += 1
                        continue
                    if (
                        field.endswith(".bias")
                        and field.rsplit(".", 1)[0]
                        in l5_dense_bias_fields_by_layer.get(layer_idx, ())
                    ):
                        skipped_l5_dense_keys += 1
                        continue
            if xort_layer_set and component.startswith("layers."):
                layer_idx = int(component.split(".", 1)[1])
                if layer_idx in xort_moe_layer_set and field.startswith(
                    ("mlp.switch_mlp.", "mlp.experts.")
                ):
                    skipped_xort_moe_keys += 1
                    continue
                xort_dense = xort_dense_fields_by_layer.get(layer_idx)
                if xort_dense:
                    if (
                        field.endswith(
                            (".weight", ".scales", ".biases", ".weight_scale_inv")
                        )
                        and field.rsplit(".", 1)[0] in xort_dense
                    ):
                        skipped_xort_dense_keys += 1
                        continue
                    if (
                        field.endswith(".bias")
                        and field.rsplit(".", 1)[0]
                        in xort_dense_bias_fields_by_layer.get(layer_idx, ())
                    ):
                        skipped_xort_dense_keys += 1
                        continue
            if (
                offload_layer_caps
                and component.startswith("layers.")
                and field.startswith(("mlp.switch_mlp.", "mlp.experts."))
            ):
                layer_idx = int(component.split(".", 1)[1])
                if layer_idx in offload_layer_caps:
                    if field in offload_layer_sources[layer_idx]:
                        raise ValueError(f"Duplicate checkpoint tensor {key}")
                    offload_layer_sources[layer_idx][field] = (path, original)
                    continue
            if (
                omx_offload_caps
                and component.startswith("layers.")
                and _is_omx_cold_xort_field(field)
            ):
                layer_idx = int(component.split(".", 1)[1])
                if layer_idx in omx_offload_caps:
                    dest = (
                        field.replace("mlp.experts.", "mlp.switch_mlp.", 1)
                        if field.startswith("mlp.experts.")
                        else field
                    )
                    if dest in omx_offload_sources[layer_idx]:
                        raise ValueError(f"Duplicate checkpoint tensor {key}")
                    omx_offload_sources[layer_idx][dest] = (path, original)
                    continue
            if component == "embed_tokens" and eff_mmap_embeddings:
                if field in embed_sources:
                    raise ValueError(f"Duplicate checkpoint tensor {key}")
                embed_sources[field] = (path, original)
                continue
            if component == "lm_head" and not eff_resident_lm_head:
                if field in lm_head_sources:
                    raise ValueError(f"Duplicate checkpoint tensor {key}")
                lm_head_sources[field] = (path, original)
                continue
            if field in names[component]:
                raise ValueError(f"Duplicate checkpoint tensor {key}")
            by_shard[path].append((component, field, original))
            remaining[component] += 1
            names[component][field] = original

        required = {
            "embed_tokens",
            "hyper_connection_mixer",
            *(f"layers.{i}" for i in range(config.num_hidden_layers)),
        }
        if not config.tie_word_embeddings:
            required.add("lm_head")
        if load_mtp:
            required |= _REQUIRED_MTP_COMPONENTS

        if eff_mmap_embeddings:
            if "weight" not in embed_sources:
                raise ValueError("Missing Qwen4 checkpoint components: ['embed_tokens']")
            if "weight_scale_inv" in embed_sources:
                raise ValueError(
                    "FP8 embed_tokens is not supported with mmap_embeddings=True"
                )
            extra_emb = set(embed_sources) - {"weight", "scales", "biases"}
            if extra_emb:
                raise ValueError(
                    f"Unexpected embed_tokens checkpoint fields: {sorted(extra_emb)}"
                )
            emb_info = _read_st_tensor_info(embed_sources)
            if "scales" in emb_info:
                _quant_spec(
                    config,
                    _source_module(embed_sources["weight"][1]),
                    SimpleNamespace(shape=emb_info["weight"][1]),
                    SimpleNamespace(shape=emb_info["scales"][1]),
                    int(config.hidden_size),
                )
                emb_out_dtype = _ST_FLOAT_MX_DTYPES.get(
                    emb_info["scales"][0], mx.bfloat16
                )
            else:
                emb_out_dtype = _ST_FLOAT_MX_DTYPES.get(
                    emb_info["weight"][0], mx.bfloat16
                )
            from fast_shared.cold_head import MMapEmbeddingTable

            w_path, w_orig = embed_sources["weight"]
            s_path, s_orig = embed_sources.get("scales", (None, None))
            b_path, b_orig = embed_sources.get("biases", (None, None))
            mmap_emb = MMapEmbeddingTable(
                w_path,
                weight_key=w_orig,
                scales_key=s_orig,
                biases_key=b_orig,
                scales_path=s_path,
                biases_path=b_path,
                hidden_size=int(config.hidden_size),
                nocache=bool(mmap_embeddings_nocache),
                cache_max_bytes=int(mmap_embeddings_cache_bytes),
                out_dtype=emb_out_dtype,
            )
            if mmap_emb.vocab_size != int(config.vocab_size) or mmap_emb.hidden_size != int(
                config.hidden_size
            ):
                got_shape = (mmap_emb.vocab_size, mmap_emb.hidden_size)
                mmap_emb.close()
                raise ValueError(
                    f"embed_tokens.weight expected {(config.vocab_size, config.hidden_size)}, got {got_shape}"
                )
            model.embed_tokens = mmap_emb
            required.discard("embed_tokens")

        if not eff_resident_lm_head:
            if cold_head_hi4_path is not None:
                if "weight" in lm_head_sources:
                    lm_info = _read_st_tensor_info({"weight": lm_head_sources["weight"]})
                    lm_shape = lm_info["weight"][1]
                    if len(lm_shape) != 2:
                        raise ValueError(
                            f"lm_head.weight must be 2D, got shape {lm_shape}"
                        )
                    expected_vocab = int(lm_shape[0])
                else:
                    cfg_bw_v = _configured_stored_lm_head_vocab_size(
                        config, include_bitwoven=True
                    )
                    expected_vocab = (
                        int(cfg_bw_v)
                        if cfg_bw_v is not None
                        else int(config.vocab_size)
                    )
                bw_head = _open_bitwoven_head(
                    cold_head_hi4_path,
                    cold_head_lo4_path,
                    model.active_vocab_size,
                    expected_vocab=expected_vocab,
                    hidden_size=int(config.hidden_size),
                    hi4_resident=cold_head_hi4_resident,
                    tied=bool(config.tie_word_embeddings),
                )
                model._cold_lm_head = bw_head
                model.lm_head = ColdLMHeadWrapper(
                    bw_head, sample_indices=model.sample_indices
                )
                required.discard("lm_head")
            else:
                if lm_head_sources:
                    head_sources = lm_head_sources
                elif config.tie_word_embeddings:
                    head_sources = (
                        embed_sources
                        if eff_mmap_embeddings
                        else {
                            fld: (index[orig], orig)
                            for fld, orig in names.get("embed_tokens", {}).items()
                        }
                    )
                else:
                    head_sources = {}
                if "weight" not in head_sources:
                    raise ValueError("Missing Qwen4 checkpoint components: ['lm_head']")
                h_spec, h_block, h_out_dtype, h_vocab = _infer_cold_head_spec_and_dtype(
                    config, head_sources, expected_hidden=int(config.hidden_size)
                )
                if h_vocab < model.active_vocab_size:
                    raise ValueError(
                        "Checkpoint output head is smaller than the active vocabulary"
                    )
                cold = ColdLMHead(
                    head_sources,
                    model.active_vocab_size,
                    spec=h_spec,
                    fp8_block_size=h_block,
                )
                model._cold_lm_head = cold
                model.lm_head = ColdLMHeadWrapper(
                    cold,
                    sample_indices=model.sample_indices,
                    out_dtype=h_out_dtype,
                )
                required.discard("lm_head")
        elif (
            eff_mmap_embeddings
            and config.tie_word_embeddings
            and "lm_head" not in names
        ):
            # Tied checkpoint with mmap embeddings + resident head: load head rows via SafeTensorMMap
            # so `embed_tokens` stays out of `mx.load` (Qwen4-35B is untied).
            tied_vals = _read_raw_sources_to_mx(embed_sources)
            tied_names = {fld: orig for fld, (_, orig) in embed_sources.items()}
            _finish_head(
                model,
                tied_vals,
                tied_names,
                index,
                cold_head=cold_head,
                cold_head_hi4_path=cold_head_hi4_path,
                cold_head_lo4_path=cold_head_lo4_path,
                cold_head_hi4_resident=cold_head_hi4_resident,
            )
            del tied_vals

        if missing := required - remaining.keys():
            raise ValueError(f"Missing Qwen4 checkpoint components: {sorted(missing)}")

        for path, entries in sorted(by_shard.items()):
            if ple_seed_error:
                raise ple_seed_error[0]
            # MLX safetensors loads are lazy. Drop skipped tensors before any
            # evaluation and finish complete components before loading more.
            shard = mx.load(str(path))
            touched = set()
            for component, field, original in entries:
                pending[component][field] = shard[original]
                remaining[component] -= 1
                touched.add(component)
            del shard
            for component in sorted(touched):
                if remaining[component] != 0:
                    mx.eval(pending[component])  # guard: allow-eval
                    continue
                values = pending.pop(component)
                if component == "lm_head":
                    _finish_head(
                        model,
                        values,
                        names[component],
                        index,
                        cold_head=cold_head,
                        cold_head_hi4_path=cold_head_hi4_path,
                        cold_head_lo4_path=cold_head_lo4_path,
                        cold_head_hi4_resident=cold_head_hi4_resident,
                    )
                elif component in required:
                    if (
                        component == "embed_tokens"
                        and eff_resident_lm_head
                        and "lm_head" not in names
                        and not lm_head_sources
                    ):
                        _finish_head(
                            model,
                            values,
                            names[component],
                            index,
                            cold_head=cold_head,
                            cold_head_hi4_path=cold_head_hi4_path,
                            cold_head_lo4_path=cold_head_lo4_path,
                            cold_head_hi4_resident=cold_head_hi4_resident,
                        )
                    _complete(
                        model,
                        component,
                        values,
                        names[component],
                        offload_pool=offload_pool,
                        offload_layer_sources=offload_layer_sources,
                        offload_layer_caps=offload_layer_caps,
                        offload_layer_prewarm=offload_layer_prewarm,
                        e8_manifest=e8_manifest,
                        e8_layer_set=e8_layer_set,
                        e8_backend=e8_backend,
                        e8_fused_swiglu_min_rows=e8_fused_swiglu_min_rows,
                        l5_manifest=l5_manifest,
                        l5_moe_layer_set=l5_moe_layer_set,
                        l5_dense_fields_by_layer=l5_dense_fields_by_layer,
                        l5_backend=l5_backend,
                        l5_fused_swiglu_min_rows=l5_fused_swiglu_min_rows,
                        xort_manifest=xort_manifest,
                        xort_moe_layer_set=xort_moe_layer_set,
                        xort_dense_fields_by_layer=xort_dense_fields_by_layer,
                        omx_meta=omx_meta,
                        omx_layer_set=omx_layer_set,
                        omx_offload_sources=omx_offload_sources,
                        omx_offload_caps=omx_offload_caps,
                        omx_offload_prewarm=omx_offload_prewarm,
                        mpp_state=mpp_state,
                    )
                else:
                    raise ValueError(
                        f"Unrecognized Qwen4 checkpoint component: {component}"
                    )
                del values
            mx.clear_cache()

        if e8_manifest is not None:
            opened_base_shards = sorted(p.name for p in by_shard.keys())
            skipped_moe_only_shards = sorted(
                p.name for p in (all_base_shards - set(by_shard.keys()))
            )
            model._e8_dir = e8_manifest.root
            model._e8_backend = str(e8_backend)
            model._e8_load_stats = {
                "bits": e8_manifest.bits,
                "symmetric": e8_manifest.symmetric,
                "backend": str(e8_backend),
                "fused_swiglu_min_rows": int(e8_fused_swiglu_min_rows),
                "loaded_e8_layers": sorted(e8_layer_set),
                "loaded_e8_layer_count": len(e8_layer_set),
                "skipped_moe_tensor_count": skipped_e8_moe_keys,
                "total_base_shards": len(all_base_shards),
                "opened_base_shards": len(opened_base_shards),
                "skipped_moe_only_shards": skipped_moe_only_shards,
            }
        if l5_manifest is not None:
            opened_base_shards = sorted(p.name for p in by_shard.keys())
            skipped_base_shards = sorted(
                p.name for p in (all_base_shards - set(by_shard.keys()))
            )
            model._l5_dir = l5_manifest.root
            model._l5_backend = str(l5_backend)
            model._l5_load_stats = {
                "format_version": l5_manifest.format_version,
                "codec": l5_manifest.codec,
                "kind": l5_manifest.kind,
                "box_bits": l5_manifest.box_bits,
                "symmetric": l5_manifest.symmetric,
                "use_subgain": l5_manifest.use_subgain,
                "input_transform": l5_manifest.input_transform,
                "backend": str(l5_backend),
                "fused_swiglu_min_rows": int(l5_fused_swiglu_min_rows),
                "loaded_l5_layers": sorted(l5_layer_set),
                "loaded_l5_layer_count": len(l5_layer_set),
                "loaded_l5_moe_layers": sorted(l5_moe_layer_set),
                "loaded_l5_dense_layers": sorted(l5_dense_fields_by_layer),
                "loaded_l5_projection_count": l5_projection_count,
                "skipped_moe_tensor_count": skipped_l5_moe_keys,
                "skipped_dense_tensor_count": skipped_l5_dense_keys,
                "skipped_tensor_count": skipped_l5_moe_keys + skipped_l5_dense_keys,
                "total_base_shards": len(all_base_shards),
                "opened_base_shards": len(opened_base_shards),
                "skipped_moe_only_shards": skipped_base_shards,
                "skipped_base_shards": skipped_base_shards,
            }
        if xort_manifest is not None:
            opened_base_shards = sorted(p.name for p in by_shard.keys())
            skipped_base_shards = sorted(
                p.name for p in (all_base_shards - set(by_shard.keys()))
            )
            model._xort_dir = xort_manifest.root
            model._xort_installed_layers = tuple(sorted(xort_layer_set))
            model._xort_load_stats = {
                "format_version": xort_manifest.format_version,
                "codec": xort_manifest.codec,
                "kind": xort_manifest.kind,
                "L": xort_manifest.L,
                "loaded_xort_layers": sorted(xort_layer_set),
                "loaded_xort_layer_count": len(xort_layer_set),
                "loaded_xort_moe_layers": sorted(xort_moe_layer_set),
                "loaded_xort_dense_layers": sorted(xort_dense_fields_by_layer),
                "loaded_xort_projection_count": xort_projection_count,
                "skipped_moe_tensor_count": skipped_xort_moe_keys,
                "skipped_dense_tensor_count": skipped_xort_dense_keys,
                "skipped_tensor_count": skipped_xort_moe_keys + skipped_xort_dense_keys,
                "total_base_shards": len(all_base_shards),
                "opened_base_shards": len(opened_base_shards),
                "skipped_base_shards": skipped_base_shards,
            }
        if ple_seed_thread is not None:
            ple_seed_thread.join()
            ple_seed_thread = None
        for warn_msg in ple_seed_warnings:
            warnings.warn(warn_msg, UserWarning, stacklevel=2)
        if ple_seed_error:
            raise ple_seed_error[0]
        if ple_seed_results:
            model._preseeded_ple_caches = dict(ple_seed_results)
            ple_seed_results.clear()
        return model
    except BaseException:
        ple_seed_cancel.set()
        if ple_seed_thread is not None:
            try:
                ple_seed_thread.join()
            finally:
                ple_seed_thread = None
        for pc in list(ple_seed_results.values()):
            try:
                pc.clear()
            except Exception:
                pass
        ple_seed_results.clear()
        clear_qwen4_mpp_pack_states(model)
        model.close()
        raise


class _MtpLoadProxy:
    def __init__(self, config, mtp):
        self.config = config
        self.mtp = mtp


def load_qwen4_mtp(
    model: Qwen4LanguageModel, model_dir, *, fp32_router: bool = False
) -> Qwen4MTPModule:
    """Lazily load and validate only `mtp.*` tensors from `model_dir`, publishing after completion."""
    if model.mtp is not None:
        return model.mtp
    directory = Path(model_dir)
    index = _index(directory)
    by_shard = defaultdict(list)
    remaining = defaultdict(int)
    names = defaultdict(dict)
    pending = defaultdict(dict)
    for original, path in index.items():
        key = _canonical(original)
        if not key.startswith("mtp."):
            continue
        if match := _LAYER.match(key):
            component = match[0][:-1]
            field = key[match.end() :]
        else:
            parts = key.split(".", 2)
            if len(parts) != 3:
                raise ValueError(f"Malformed Qwen4 MTP tensor name: {key}")
            component = f"{parts[0]}.{parts[1]}"
            field = parts[2]
        if field in names[component]:
            raise ValueError(f"Duplicate checkpoint tensor {key}")
        by_shard[path].append((component, field, original))
        remaining[component] += 1
        names[component][field] = original

    if not remaining:
        raise MTPWeightsMissingError(
            f"No Qwen4 MTP tensors found in checkpoint directory {directory}"
        )
    if unknown := set(remaining.keys()) - _REQUIRED_MTP_COMPONENTS:
        raise ValueError(f"Unrecognized Qwen4 MTP checkpoint components: {sorted(unknown)}")
    if missing := _REQUIRED_MTP_COMPONENTS - set(remaining.keys()):
        raise ValueError(f"Missing Qwen4 MTP checkpoint components: {sorted(missing)}")

    candidate = Qwen4MTPModule(model.config, fp32_router=bool(fp32_router))
    proxy = _MtpLoadProxy(model.config, candidate)
    for path, entries in sorted(by_shard.items()):
        shard = mx.load(str(path))
        touched = set()
        for component, field, original in entries:
            if original not in shard:
                raise ValueError(f"Missing tensor {original} in shard {path}")
            pending[component][field] = shard[original]
            remaining[component] -= 1
            touched.add(component)
        del shard
        for component in sorted(touched):
            if remaining[component] != 0:
                mx.eval(pending[component])  # guard: allow-eval
                continue
            values = pending.pop(component)
            _complete(proxy, component, values, names[component])
            del values
        mx.clear_cache()

    if pending:
        raise ValueError(f"Incomplete Qwen4 MTP components: {sorted(pending)}")
    model.mtp = candidate
    return candidate
