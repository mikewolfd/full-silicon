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
        elif isinstance(obj, _SwitchGLU) and obj._offload is not None:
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
            if (
                parts == ["layers", leaf]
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
            elif parts[-2:-1] == ["layers"]:
                _expert_layout(c, values, names)
            _fill(c, module, values, names)
            if values:
                raise ValueError(
                    f"Unrecognized tensors in {component}: {sorted(values)}"
                )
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


def _finish_head(
    model,
    values,
    names,
    files,
    *,
    cold_head,
):
    c = model.config
    tied = bool(c.tie_word_embeddings) or str(names.get("weight", "")).endswith(
        "embed_tokens.weight"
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
    fp32_router=False,
    cold_expert_offload_ratio="auto",
    cold_expert_hot_ids=None,
    cold_expert_use_mmap=None,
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
    config = Qwen4Config.from_model_dir(directory)
    if resident_lm_head is not None:
        eff_resident_lm_head = bool(resident_lm_head)
    elif config.cold_head_resident is not None:
        eff_resident_lm_head = bool(config.cold_head_resident)
    else:
        eff_resident_lm_head = True
    if not eff_resident_lm_head and not cold_head:
        raise ValueError("resident_lm_head=False requires cold_head=True")
    eff_mmap_embeddings = (
        bool(mmap_embeddings)
        if mmap_embeddings is not None
        else bool(config.mmap_embeddings)
    )
    index = _index(directory)

    eff_offload_ratio = resolve_cold_expert_offload_ratio(
        cold_expert_offload_ratio,
        num_experts=config.num_experts,
    )
    hot_ids_map = (
        {int(k): v for k, v in cold_expert_hot_ids.items()}
        if cold_expert_hot_ids is not None
        else None
    )
    eff_fp32_router = bool(fp32_router)
    model = Qwen4LanguageModel(config, load_mtp=load_mtp, fp32_router=eff_fp32_router)
    if not eff_resident_lm_head:
        model.lm_head = None
    model._model_dir = directory
    model._fp32_router = eff_fp32_router
    model._cold_expert_offload_ratio = float(eff_offload_ratio)
    offload_pool = (
        ExpertOffloadPool(
            use_mmap=(None if cold_expert_use_mmap is None else bool(cold_expert_use_mmap)),
            nocache=None,
        )
        if (
            eff_offload_ratio > 0.0 or hot_ids_map is not None
        )
        else None
    )
    model._expert_offload_pool = offload_pool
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
                    )
                else:
                    raise ValueError(
                        f"Unrecognized Qwen4 checkpoint component: {component}"
                    )
                del values
            mx.clear_cache()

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
