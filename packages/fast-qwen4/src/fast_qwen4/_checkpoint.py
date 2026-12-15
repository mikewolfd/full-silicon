"""Read Qwen4 checkpoint shards and finish each model component as its weights arrive."""

from collections import defaultdict
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import warnings

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ._head import ColdLMHead, HeadRows, restore_fp8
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


class MTPWeightsMissingError(ValueError):
    """Raised when a checkpoint directory has no `mtp.*` tensors at all."""


_REQUIRED_MTP_COMPONENTS = frozenset(
    "mtp." + key
    for key in (
        "pre_fc_norm_embedding",
        "pre_fc_norm_hidden",
        "fc_embedding",
        "fc_hidden",
        "hyper_connection_mixer",
        "layers.0",
    )
)
from .paths import resolve_ple_path
from .ple import (
    DiskBackedShardedEmbedding,
    NGramHasher,
    SafeTensorMMap,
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


def _bind_omx_switch_glu(
    config: Qwen4Config,
    module,
    layer_idx: int,
    omx_values: dict[str, mx.array],
    omx_meta: dict,
) -> None:
    """Validate and bind an `OmxXortSwitchGLUAdapter` on `module.mlp.switch_mlp`."""
    from fast_shared.moe_xort_mixed_metal import _validate_hot_tensors
    from fast_shared.xor_trellis_metal import validate_xort_g128_tensors
    from fast_shared.xort_io import OmxXortSwitchGLUAdapter

    prefix = "mlp.switch_mlp."
    n_hot = int(omx_meta["n_hot_per_layer"][layer_idx])
    hot_format = str(omx_meta["hot_format"])
    xort_l = int(omx_meta["xort_L"])
    gu_layout = str(omx_meta["gu_layout"])
    act = str(omx_meta["act"])
    e_tot = int(config.num_experts)
    e_cold = e_tot - n_hot
    h_dim = int(config.hidden_size)
    i_dim = int(config.moe_intermediate_size)

    expected_keys: set[str] = set()
    if n_hot > 0:
        for proj in ("gate_up_proj", "down_proj"):
            expected_keys.add(f"{prefix}{proj}.hot_weight")
            expected_keys.add(f"{prefix}{proj}.hot_scales")
            if hot_format == "affine_q4_g64":
                expected_keys.add(f"{prefix}{proj}.hot_biases")
    if e_cold > 0:
        for proj in ("gate_up_proj", "down_proj"):
            expected_keys.add(f"{prefix}{proj}.xort_packed")
            expected_keys.add(f"{prefix}{proj}.xort_meta")

    got_keys = set(omx_values.keys())
    if got_keys != expected_keys:
        missing = sorted(expected_keys - got_keys)
        extra = sorted(got_keys - expected_keys)
        raise ValueError(
            f"Layer {layer_idx}: oMX-XORT tensor key mismatch "
            f"(missing={missing}, unexpected={extra})"
        )

    gu_wh = omx_values.get(f"{prefix}gate_up_proj.hot_weight")
    gu_sh = omx_values.get(f"{prefix}gate_up_proj.hot_scales")
    gu_bh = omx_values.get(f"{prefix}gate_up_proj.hot_biases")
    dn_wh = omx_values.get(f"{prefix}down_proj.hot_weight")
    dn_sh = omx_values.get(f"{prefix}down_proj.hot_scales")
    dn_bh = omx_values.get(f"{prefix}down_proj.hot_biases")
    gu_xp = omx_values.get(f"{prefix}gate_up_proj.xort_packed")
    gu_xm = omx_values.get(f"{prefix}gate_up_proj.xort_meta")
    dn_xp = omx_values.get(f"{prefix}down_proj.xort_packed")
    dn_xm = omx_values.get(f"{prefix}down_proj.xort_meta")

    if n_hot > 0:
        assert gu_wh is not None and dn_wh is not None
        if int(gu_wh.shape[0]) != n_hot or int(dn_wh.shape[0]) != n_hot:
            raise ValueError(
                f"Layer {layer_idx}: oMX hot expert count mismatch "
                f"(expected {n_hot}, got gu={gu_wh.shape[0]}, dn={dn_wh.shape[0]})"
            )
        gu_wh, gu_sh, gu_bh = _validate_hot_tensors(
            mx, hot_format, n_hot, 2 * i_dim, h_dim, gu_wh, gu_sh, gu_bh
        )
        dn_wh, dn_sh, dn_bh = _validate_hot_tensors(
            mx, hot_format, n_hot, h_dim, i_dim, dn_wh, dn_sh, dn_bh
        )
        if hot_format == "affine_q4_g64":
            # Guard BF16 activations x FP16 scales against silent FP32 upcast in mx.gather_qmm.
            if gu_sh is not None and gu_sh.dtype == mx.float16:
                gu_sh = gu_sh.astype(mx.bfloat16)
            if gu_bh is not None and gu_bh.dtype == mx.float16:
                gu_bh = gu_bh.astype(mx.bfloat16)
            if dn_sh is not None and dn_sh.dtype == mx.float16:
                dn_sh = dn_sh.astype(mx.bfloat16)
            if dn_bh is not None and dn_bh.dtype == mx.float16:
                dn_bh = dn_bh.astype(mx.bfloat16)

    if e_cold > 0:
        assert gu_xp is not None and gu_xm is not None
        assert dn_xp is not None and dn_xm is not None
        ge, gn, _, g2d = validate_xort_g128_tensors(gu_xp, gu_xm, K=h_dim, L=xort_l)
        de, dn_n, _, d2d = validate_xort_g128_tensors(dn_xp, dn_xm, K=i_dim, L=xort_l)
        if g2d or d2d or ge != e_cold or de != e_cold or gn != 2 * i_dim or dn_n != h_dim:
            raise ValueError(
                f"Layer {layer_idx}: oMX cold XORT shape mismatch "
                f"(expected e_cold={e_cold}, H={h_dim}, I={i_dim})"
            )

    module.mlp.switch_mlp = OmxXortSwitchGLUAdapter(
        k_dim=h_dim,
        interm_dim=i_dim,
        num_experts=e_tot,
        n_hot=n_hot,
        hot_format=hot_format,
        L=xort_l,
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


def _is_mixed_switch_glu_field(field: str) -> bool:
    for prefix in ("mlp.switch_mlp.", "mlp.experts."):
        if field.startswith(prefix):
            rest = field[len(prefix) :]
            if rest == "n_hot":
                return True
            head = rest.split(".", 1)[0]
            if head in _MIXED_EXPERT_FIELDS:
                return True
    return False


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

    # Treat explicit 0-expert empty shards cleanly as absent.
    if gu_q4 and "weight" in gu_q4 and int(gu_q4["weight"].shape[0]) == 0:
        gu_q4 = {}
    if dn_q4 and "weight" in dn_q4 and int(dn_q4["weight"].shape[0]) == 0:
        dn_q4 = {}
    if gu_q3 and "weight" in gu_q3 and int(gu_q3["weight"].shape[0]) == 0:
        gu_q3 = {}
    if dn_q3 and "weight" in dn_q3 and int(dn_q3["weight"].shape[0]) == 0:
        dn_q3 = {}

    if bool(gu_q4) != bool(dn_q4):
        raise ValueError(
            f"Layer {layer_idx}: gate_up_proj_q4 and down_proj_q4 must be present together"
        )
    if bool(gu_q3) != bool(dn_q3):
        raise ValueError(
            f"Layer {layer_idx}: gate_up_proj_q3 and down_proj_q3 must be present together"
        )
    if not gu_q4 and not gu_q3:
        raise ValueError(f"Layer {layer_idx}: missing mixed-bit SwitchGLU expert weights")

    n_q4 = int(gu_q4["weight"].shape[0]) if gu_q4 else 0
    n_q3 = int(gu_q3["weight"].shape[0]) if gu_q3 else 0
    if n_q4 + n_q3 != config.num_experts:
        raise ValueError(
            f"Layer {layer_idx}: mixed-bit expert counts Q4({n_q4}) + Q3({n_q3}) != {config.num_experts}"
        )

    tensor_n_hot: int | None = None
    if n_hot_arr is not None:
        if int(n_hot_arr.size) != 1:
            raise ValueError(
                f"Layer {layer_idx}: mlp.switch_mlp.n_hot must be scalar/1-element, got {n_hot_arr.shape}"
            )
        tensor_n_hot = int(n_hot_arr.reshape(-1)[0].item())  # guard: allow-eval

    cfg_n_hot = _config_layer_mixed_n_hot(config, layer_idx)
    if tensor_n_hot is not None and cfg_n_hot is not None and tensor_n_hot != cfg_n_hot:
        raise ValueError(
            f"Layer {layer_idx}: checkpoint tensor n_hot={tensor_n_hot} != config n_hot={cfg_n_hot}"
        )
    meta_n_hot = tensor_n_hot if tensor_n_hot is not None else cfg_n_hot
    if meta_n_hot is not None and meta_n_hot != n_q4:
        raise ValueError(
            f"Layer {layer_idx}: metadata n_hot={meta_n_hot} != Q4 expert count {n_q4}"
        )
    n_hot = n_q4

    h, i = int(config.hidden_size), int(config.moe_intermediate_size)
    gu_proj_q4 = (
        _build_mixed_expert_proj(
            gu_q4,
            _source_module(names.get(prefix + "gate_up_proj_q4.weight", prefix + "gate_up_proj_q4")),
            expected_experts=n_q4,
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
            expected_experts=n_q4,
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
            expected_experts=n_q3,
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
            expected_experts=n_q3,
            out_dim=h,
            in_dim=i,
            expected_bits=3,
        )
        if dn_q3
        else None
    )
    switch_glu.configure_mixed_bit(
        n_hot=n_hot,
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


def _ple_tables(model, index, ple_path, ple_mmap, profile, ple_nocache="auto"):
    c = model.config
    if not c.ple_layer_ids:
        return
    override = resolve_ple_path(ple_path)
    mapped = should_use_ple_mmap(ple_mmap, profile) or override is not None
    nocache = should_use_ple_nocache(ple_nocache)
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
        table = DiskBackedShardedEmbedding(
            sources,
            prefix=raw_prefix,
            use_mmap=mapped,
            nocache=nocache,
            sidecar=sidecar,
            hasher=hasher,
            row_width=width,
            scale_quantized=False,
        )
        model.ple_embeddings[layer_idx] = table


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
            if hasattr(module, "pack"):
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
                _bind_omx_switch_glu(c, module, int(leaf), omx_values, omx_meta)
            if is_xort_moe_layer or xort_dense_fields:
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
                    if is_xort_moe_layer:
                        module.mlp.switch_mlp = _build_xort_switch_glu_from_tensors(
                            xort_tensors,
                            layer_idx,
                            manifest=xort_manifest,
                            act="swiglu",
                        )
                    if xort_dense_fields:
                        if "self_attn.o_proj" in xort_dense_fields:
                            module.self_attn.o_proj = load_xort_linear(
                                xort_tensors,
                                f"layers.{layer_idx}.self_attn.o_proj",
                                manifest=xort_manifest,
                                fallback_bias=xort_retained_biases.get("self_attn.o_proj"),
                            )
                        if "mlp.shared_expert.down_proj" in xort_dense_fields:
                            module.mlp.shared_expert.down_proj = load_xort_linear(
                                xort_tensors,
                                f"layers.{layer_idx}.mlp.shared_expert.down_proj",
                                manifest=xort_manifest,
                                fallback_bias=xort_retained_biases.get(
                                    "mlp.shared_expert.down_proj"
                                ),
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
    """Read raw safetensors fields directly without `mx.load` (for tied mmap-embed + resident head)."""
    from fast_shared.cold_head import SAFETENSORS_DTYPES

    by_path: dict[Path, list[tuple[str, str]]] = defaultdict(list)
    for field, (path, key) in sources.items():
        by_path[Path(path)].append((field, key))
    out: dict[str, mx.array] = {}
    for path, items in by_path.items():
        with SafeTensorMMap(path, use_mmap=False, nocache=True) as sf:
            for field, key in items:
                tr = sf.tensor(key)
                dt = np.dtype(SAFETENSORS_DTYPES[tr.kind])
                buf = np.empty(tr.shape, dtype=dt)
                tr.read_all_into(buf)
                arr = mx.array(buf)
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
    if bw_head.full_vocab_size != int(expected_vocab):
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
    ple_mmap="auto",
    ple_nocache="auto",
    ple_path=None,
    gdn_chunkwise_wy="auto",
    profile="interactive",
    sample_indices=None,
    vocab_remapper=None,
    active_vocab_size=None,
    cold_head=True,
    cold_head_hi4_path=None,
    cold_head_lo4_path=None,
    cold_head_hi4_resident=None,
    fp32_router=False,
    cold_expert_offload_ratio="auto",
    cold_expert_hot_ids=None,
    cold_expert_use_mmap=None,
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
):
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
                is_lin = config.layer_types[li] == "linear_attention"
                allowed_dense = {"mlp.shared_expert.down_proj"}
                if not is_lin:
                    allowed_dense.add("self_attn.o_proj")
                unexpected_dense = sorted(dense_fields - allowed_dense)
                if unexpected_dense:
                    raise ValueError(
                        f"Unsupported Qwen4 packed-loader XORT projection(s) on layer {li} "
                        f"(layer_type={config.layer_types[li]!r}): {unexpected_dense}; "
                        f"supported dense fields: {sorted(allowed_dense)}"
                    )
                xort_dense_fields_by_layer[li] = dense_fields
                xort_dense_bias_fields_by_layer[li] = {
                    s[len(pfx) :]
                    for s in xort_bias_by_layer.get(li, ())
                    if s[len(pfx) :] in dense_fields
                }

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
    if (
        all_layers_resident_custom
        and cold_expert_offload_ratio == "auto"
        and cold_expert_hot_ids is None
    ):
        eff_offload_ratio = 0.0
    else:
        eff_offload_ratio = resolve_cold_expert_offload_ratio(
            cold_expert_offload_ratio,
            num_experts=config.num_experts,
        )
    hot_ids_map = (
        {int(k): v for k, v in cold_expert_hot_ids.items()}
        if cold_expert_hot_ids is not None
        else None
    )
    if mixed_layer_set and (
        (cold_expert_offload_ratio != "auto" and eff_offload_ratio > 0.0)
        or (hot_ids_map is not None and any(li in mixed_layer_set for li in hot_ids_map))
    ):
        raise ValueError(
            "Cold-expert LRU offload is not supported on mixed-bit SwitchGLU layers; "
            "pass cold_expert_offload_ratio=0.0."
        )
    if omx_layer_set and (
        (cold_expert_offload_ratio != "auto" and eff_offload_ratio > 0.0)
        or (hot_ids_map is not None and any(li in omx_layer_set for li in hot_ids_map))
    ):
        raise ValueError(
            "Cold-expert LRU offload is not supported on oMX-XORT SwitchGLU layers; "
            "pass cold_expert_offload_ratio=0.0."
        )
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
    model._cold_expert_offload_ratio = (
        0.0 if all_layers_resident_custom else float(eff_offload_ratio)
    )
    offload_pool = (
        ExpertOffloadPool(
            use_mmap=(None if cold_expert_use_mmap is None else bool(cold_expert_use_mmap)),
            nocache=None,
        )
        if (
            not all_layers_resident_custom
            and (eff_offload_ratio > 0.0 or hot_ids_map is not None)
        )
        else None
    )
    model._expert_offload_pool = offload_pool
    model._l5_dir = None
    model._l5_backend = None
    model._l5_load_stats = None
    model._xort_dir = None
    model._xort_installed_layers = ()
    model._xort_load_stats = None
    # Release placeholder lazy `_SwitchGLU` tensors on E8/L5/oMX layers BEFORE any shard eval.
    for li in custom_adapter_layers | omx_layer_set:
        model.layers[li].mlp.switch_mlp = None
    for li in mixed_layer_set - custom_adapter_layers:
        model.layers[li].mlp.switch_mlp.pop("gate_up_proj", None)
        model.layers[li].mlp.switch_mlp.pop("down_proj", None)
    if active_vocab_size is not None:
        if not 0 < active_vocab_size <= config.vocab_size:
            raise ValueError("active_vocab_size must fit the configured vocabulary")
        model.active_vocab_size = active_vocab_size
    if vocab_remapper is not None:
        if sample_indices is not None:
            raise ValueError("Pass either sample_indices or a vocabulary remapper")
        sample_indices = vocab_remapper.new_to_old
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

    try:
        model.set_gdn_chunkwise_wy(gdn_chunkwise_wy)
        _ple_tables(model, index, ple_path, ple_mmap, profile, ple_nocache=ple_nocache)
        offload_layer_caps: dict[int, int] = {}
        offload_layer_prewarm: dict[int, np.ndarray] = {}
        offload_layer_sources: dict[int, dict[str, tuple[Path, str]]] = defaultdict(dict)
        if offload_pool is not None:
            for li in range(config.num_hidden_layers):
                if li in custom_adapter_layers or li in mixed_layer_set or li in omx_layer_set:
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
                    expected_vocab = int(config.vocab_size)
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
                "loaded_xort_projection_count": xort_projection_count,
                "skipped_moe_tensor_count": skipped_xort_moe_keys,
                "skipped_dense_tensor_count": skipped_xort_dense_keys,
                "skipped_tensor_count": skipped_xort_moe_keys + skipped_xort_dense_keys,
                "total_base_shards": len(all_base_shards),
                "opened_base_shards": len(opened_base_shards),
                "skipped_base_shards": skipped_base_shards,
            }
        return model
    except BaseException:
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
