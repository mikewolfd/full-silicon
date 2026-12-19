"""Apple Silicon (M4 / M5+) safetensors forensics, silicon ceiling probes, and roofline modeling."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import gc
import json
import math
from pathlib import Path
import struct
import time
from typing import Any

from .agx_telemetry import (
    AgxTelemetryWindow,
    gpu_dvfs_prewarm,
    read_agx_performance_stats,
    warm_agx_telemetry,
)
from .bench import check_roofline_bw_sanity, resolve_host_dram_roofline, wired_limit
from .hw_check import (
    DEFAULT_ELL_MAX_LC_PER_W,
    default_roofline_ceilings,
    probe_host_hardware,
    resolve_chip_slc_mib,
    supports_apple10_nax,
    supports_metal4_bf16,
    supports_metal4_fp16,
    warn_if_untested_hardware,
)

DTYPE_BYTES = {
    "BOOL": 1.0,
    "U8": 1.0,
    "I8": 1.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "U16": 2.0,
    "I16": 2.0,
    "F16": 2.0,
    "BF16": 2.0,
    "U32": 4.0,
    "I32": 4.0,
    "F32": 4.0,
    "U64": 8.0,
    "I64": 8.0,
    "F64": 8.0,
}

_VALID_QUANT_BITS: tuple[int, ...] = (2, 3, 4, 6, 8)
_LINEAR_ATTN_TOKENS: tuple[str, ...] = (
    "linear",
    "deltanet",
    "gdn",
    "mamba",
    "ssm",
    "recurrent",
    "rwkv",
)


def read_safetensors_headers(model_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Parse `*.safetensors` JSON headers on CPU with zero weight allocation."""
    root = Path(model_dir)
    tensors: dict[str, dict[str, Any]] = {}
    st_files = sorted(root.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No *.safetensors files found in {root}")
    for path in st_files:
        with path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            off0, off1 = meta["data_offsets"]
            shape = meta["shape"]
            tensors[k] = {
                "dtype": meta["dtype"],
                "shape": shape,
                "bytes": off1 - off0,
                "elems": math.prod(shape) if shape else 1,
            }
    return tensors


def _categorize_tensor(name: str) -> str:
    low = name.lower()
    if any(t in low for t in ("vision", "visual", "audio", "mm_projector", "multi_modal")):
        return "multimodal_unused"
    if "embed_tokens_per_layer" in low or "per_layer_model_projection" in low or "ple" in low:
        return "ple_per_layer"
    if "lm_head" in low:
        return "lm_head"
    if "embed" in low:
        return "embed_tokens"
    if "router" in low or (".gate." in low and "gate_proj" not in low and "gate_up" not in low):
        return "router"
    if any(t in low for t in ("q_proj", "k_proj", "v_proj", "o_proj", "qkv", "sinks", "q_norm", "k_norm", "v_norm", "linear_attn", "in_proj", "out_proj", "conv1d")):
        return "attention"
    if any(t in low for t in ("mlp", "experts", "gate_proj", "up_proj", "down_proj", "gate_up", "gate_up_proj")):
        return "mlp_or_moe"
    if "norm" in low or "layer_scalar" in low:
        return "norms_scalars"
    return "other"


def _resolve_quant_hint(prefix: str, config: dict[str, Any] | None) -> tuple[int | None, int | None, str | None]:
    """Extract optional `(bits, group_size, mode)` hint for `prefix` from `config.json`."""
    if not isinstance(config, dict):
        return None, None, None
    tc = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    qcfg = config.get("quantization") or config.get("quantization_config") or tc.get("quantization") or tc.get("quantization_config")
    if not isinstance(qcfg, dict):
        return None, None, None

    bits = qcfg.get("bits")
    group_size = qcfg.get("group_size")
    mode = qcfg.get("mode") or qcfg.get("quant_method")

    # Check MLX-LM per-prefix overrides (longest matching prefix wins)
    best_len = -1
    for k, v in qcfg.items():
        if isinstance(v, dict) and (prefix == k or prefix.startswith(k + ".")):
            if len(k) > best_len:
                best_len = len(k)
                if "bits" in v:
                    bits = v["bits"]
                if "group_size" in v:
                    group_size = v["group_size"]
                if "mode" in v:
                    mode = v["mode"]
    eff_bits = int(bits) if isinstance(bits, int) and not isinstance(bits, bool) else None
    eff_gs = int(group_size) if isinstance(group_size, int) and not isinstance(group_size, bool) else None
    eff_mode = str(mode).lower() if mode else None
    return eff_bits, eff_gs, eff_mode


def _infer_packed_quant_bits(
    w_meta: dict[str, Any],
    sc_meta: dict[str, Any] | None,
    *,
    has_biases: bool,
    hint_bits: int | None,
    hint_gs: int | None,
    hint_mode: str | None,
) -> tuple[int, int]:
    """Infer `(bits, group_size)` for a packed `U32` or `U8` quantized weight tensor."""
    w_dtype = str(w_meta["dtype"])
    word_bits = 32 if w_dtype == "U32" else (8 if w_dtype == "U8" else 16)
    if sc_meta is None or sc_meta["elems"] <= 0:
        b = hint_bits if hint_bits in _VALID_QUANT_BITS else 4
        g = hint_gs if hint_gs in (16, 32, 64, 128) else (32 if w_dtype == "U8" else 64)
        return b, g

    bits_per_group = (w_meta["elems"] * word_bits) / float(sc_meta["elems"])
    is_e8m0_u8_scale = (str(sc_meta["dtype"]) == "U8" and not has_biases) or (
        hint_mode is not None and any(tag in hint_mode for tag in ("mxfp", "nvfp", "fp4", "fp8"))
    )

    # 1. MXFP4 / MXFP8 / NVFP4 (`U8` E8M0 scales without affine biases or `.blocks` U8 tensors):
    #    Resolve before generic global affine `group_size` hints (e.g., mixed models with affine g64
    #    attention and MXFP4 g32 MoE experts).
    if is_e8m0_u8_scale or w_dtype == "U8":
        if hint_mode and any(tag in hint_mode for tag in ("mxfp", "nvfp", "fp4", "fp8")):
            if hint_bits in _VALID_QUANT_BITS and hint_gs and abs(bits_per_group - (hint_bits * hint_gs)) < 1e-3:
                return int(hint_bits), int(hint_gs)
        for gs in (32, 16, 64, 128):
            cand_b = round(bits_per_group / gs)
            if cand_b in _VALID_QUANT_BITS and abs(bits_per_group - (cand_b * gs)) < 1e-3:
                return int(cand_b), gs

    # 2. Exact config hint verification (handles e.g. 4-bit g128 vs 8-bit g64, 8-bit g32 vs 4-bit g64)
    if hint_bits in _VALID_QUANT_BITS and hint_gs and abs(bits_per_group - (hint_bits * hint_gs)) < 1e-3:
        return int(hint_bits), int(hint_gs)
    if hint_gs and hint_gs > 0:
        cand_b = round(bits_per_group / hint_gs)
        if cand_b in _VALID_QUANT_BITS and abs(bits_per_group - (cand_b * hint_gs)) < 1e-3:
            return int(cand_b), int(hint_gs)
    if hint_bits in _VALID_QUANT_BITS:
        cand_g = round(bits_per_group / hint_bits)
        if cand_g in (16, 32, 64, 128) and abs(bits_per_group - (hint_bits * cand_g)) < 1e-3:
            return int(hint_bits), int(cand_g)

    # 3. Standard affine U32 MLX quantization: check canonical group sizes (64, 128, 32)
    for gs in (64, 128, 32):
        cand_b = round(bits_per_group / gs)
        if cand_b in _VALID_QUANT_BITS and abs(bits_per_group - (cand_b * gs)) < 1e-3:
            return int(cand_b), gs

    # Fallback: closest valid bit-width assuming default group size 64 (or 32 for U8)
    default_gs = 32 if (w_dtype == "U8" or is_e8m0_u8_scale) else 64
    approx_b = bits_per_group / default_gs
    best_b = min(_VALID_QUANT_BITS, key=lambda b: abs(b - approx_b))
    return best_b, default_gs


def audit_safetensors_weights(
    tensors: dict[str, dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize stored bytes and effective bits/weight per component across a model's tensors.

    Supports dense (`F16`/`BF16`/`F32`), MLX affine `U32` (`2/3/4/6/8-bit` across `g32/g64/g128`),
    and `MXFP4`/`MXFP8`/`NVFP4` (`.weight`/`.blocks` with `U8` `.scales`/`.scales_e8m0`).
    """
    cat_bytes: dict[str, int] = defaultdict(int)
    cat_cnt: dict[str, int] = defaultdict(int)
    base_weights: dict[str, dict[str, Any]] = {}
    aux_bytes_by_prefix: dict[str, int] = defaultdict(int)
    scales_by_prefix: dict[str, dict[str, Any]] = {}
    has_biases_by_prefix: set[str] = set()

    for k, meta in tensors.items():
        cat = _categorize_tensor(k)
        cat_bytes[cat] += meta["bytes"]
        cat_cnt[cat] += 1
        if k.endswith(".weight"):
            prefix = k[: -len(".weight")]
            base_weights[prefix] = {**meta, "cat": cat, "name": k, "kind": "weight"}
        elif k.endswith(".blocks"):
            prefix = k[: -len(".blocks")]
            base_weights[prefix] = {**meta, "cat": cat, "name": k, "kind": "blocks"}
        elif k.endswith(".scales_e8m0"):
            prefix = k[: -len(".scales_e8m0")]
            aux_bytes_by_prefix[prefix] += meta["bytes"]
            scales_by_prefix[prefix] = meta
        elif k.endswith(".scales"):
            prefix = k[: -len(".scales")]
            aux_bytes_by_prefix[prefix] += meta["bytes"]
            scales_by_prefix.setdefault(prefix, meta)
        elif k.endswith(".biases"):
            prefix = k[: -len(".biases")]
            aux_bytes_by_prefix[prefix] += meta["bytes"]
            has_biases_by_prefix.add(prefix)

    cat_logical_elems: dict[str, int] = defaultdict(int)
    cat_quant_bytes: dict[str, int] = defaultdict(int)
    cat_formats: dict[str, set[str]] = defaultdict(set)

    for pref, w in base_weights.items():
        cat = w["cat"]
        aux = aux_bytes_by_prefix.get(pref, 0)
        raw_b = w["bytes"]
        sc_meta = scales_by_prefix.get(pref)
        has_bi = pref in has_biases_by_prefix

        if w["dtype"] in ("F16", "BF16", "F32", "F8_E4M3", "F8_E5M2"):
            elems = int(w["elems"])
            cat_formats[cat].add(str(w["dtype"]))
        elif w["dtype"] == "U32" and (aux > 0 or sc_meta is not None):
            hb, hgs, hmode = _resolve_quant_hint(pref, config)
            bits_est, gs_est = _infer_packed_quant_bits(
                w,
                sc_meta,
                has_biases=has_bi,
                hint_bits=hb,
                hint_gs=hgs,
                hint_mode=hmode,
            )
            elems = int(round((w["elems"] * 32) / bits_est))
            fmt_tag = "mxfp" if (sc_meta is not None and sc_meta["dtype"] == "U8" and not has_bi) else "q"
            cat_formats[cat].add(f"{fmt_tag}{bits_est}_g{gs_est}")
        elif w["dtype"] == "U8" and (w["kind"] == "blocks" or sc_meta is not None or aux > 0):
            hb, hgs, hmode = _resolve_quant_hint(pref, config)
            bits_est, gs_est = _infer_packed_quant_bits(
                w,
                sc_meta,
                has_biases=has_bi,
                hint_bits=hb,
                hint_gs=hgs,
                hint_mode=hmode,
            )
            elems = int(round((w["elems"] * 8) / bits_est))
            fmt_tag = "mxfp" if (bits_est in (4, 8) and not has_bi) else "u8q"
            cat_formats[cat].add(f"{fmt_tag}{bits_est}_g{gs_est}")
        else:
            elems = int(w["elems"])
            cat_formats[cat].add(str(w["dtype"]))
        cat_logical_elems[cat] += elems
        cat_quant_bytes[cat] += raw_b + aux

    eff_bits: dict[str, dict[str, Any]] = {}
    for cat, q_b in cat_quant_bytes.items():
        elems = cat_logical_elems[cat]
        if elems > 0:
            eff_bits[cat] = {
                "params": elems,
                "bytes": q_b,
                "bits_per_elem": round((8.0 * q_b) / elems, 2),
                "formats": sorted(cat_formats[cat]),
            }
    return {
        "tensor_count": len(tensors),
        "total_bytes": sum(cat_bytes.values()),
        "categories": {
            cat: {"count": cat_cnt[cat], "bytes": b}
            for cat, b in sorted(cat_bytes.items(), key=lambda x: -x[1])
        },
        "effective_precision": eff_bits,
    }


def compute_moe_slc_crossover(
    *,
    num_experts: int,
    top_k: int,
    expert_bytes: float,
    slc_mib: float,
    pi_probs: Sequence[float] | None = None,
    zipf_s: float = 1.0,
    max_b: int = 32,
    fixed_layer_bytes: float = 0.0,
) -> dict[str, Any]:
    """Compute the largest batch `B*` whose expected MoE layer working set fits in `slc_mib`.

    When `pi_probs` is omitted, derives mass-conserving top-`k` per-expert inclusion probabilities
    from Zipf(`zipf_s`) via iterative `[0, 1]` water-filling so `sum_e pi_e == top_k`
    (`N_act(1) == top_k`). Evaluates `W(B) = fixed_layer_bytes + expert_bytes * sum_e (1 - (1 - pi_e)^B)`.
    """
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < 1:
        raise ValueError(f"num_experts must be an integer >= 1, got {num_experts!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= num_experts):
        raise ValueError(f"top_k must be an integer in [1, {num_experts}], got {top_k!r}")
    if isinstance(max_b, bool) or not isinstance(max_b, int) or max_b < 1:
        raise ValueError(f"max_b must be an integer >= 1, got {max_b!r}")
    for nm, val, allow_zero in (
        ("expert_bytes", expert_bytes, False),
        ("slc_mib", slc_mib, False),
        ("fixed_layer_bytes", fixed_layer_bytes, True),
        ("zipf_s", zipf_s, True),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{nm} must be a finite number, got {val!r}")
        if (float(val) < 0.0) if allow_zero else (float(val) <= 0.0):
            raise ValueError(f"{nm} must be {'>= 0' if allow_zero else '> 0'}, got {val!r}")

    if pi_probs is not None:
        if isinstance(pi_probs, (str, bytes)):
            raise ValueError("pi_probs must be a sequence of finite numbers, not str/bytes")
        pi: list[float] = []
        for idx, raw_p in enumerate(pi_probs):
            if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)):
                raise ValueError(f"pi_probs[{idx}] must be a finite number in [0, 1], got {raw_p!r}")
            p = float(raw_p)
            if not math.isfinite(p) or not (0.0 <= p <= 1.0):
                raise ValueError(f"pi_probs[{idx}] must be in [0, 1], got {raw_p!r}")
            pi.append(p)
        if len(pi) != num_experts:
            raise ValueError(f"pi_probs length ({len(pi)}) must equal num_experts ({num_experts})")
    else:
        s_val = float(zipf_s)
        weights = [(i + 1.0) ** (-s_val) for i in range(num_experts)]
        pi = [0.0] * num_experts
        free = list(range(num_experts))
        rem_mass = float(top_k)
        while free and rem_mass > 0.0:
            if rem_mass >= len(free):
                for idx in free:
                    pi[idx] = 1.0
                break
            w_sum = sum(weights[idx] for idx in free)
            if w_sum <= 0.0:
                fill = min(1.0, max(0.0, rem_mass / float(len(free))))
                for idx in free:
                    pi[idx] = fill
                break
            scale = rem_mass / w_sum
            next_free: list[int] = []
            clamped_any = False
            for idx in free:
                cand = weights[idx] * scale
                if cand >= 1.0:
                    pi[idx] = 1.0
                    rem_mass -= 1.0
                    clamped_any = True
                else:
                    next_free.append(idx)
            if not clamped_any:
                for idx in free:
                    pi[idx] = min(1.0, max(0.0, weights[idx] * scale))
                break
            free = next_free

    slc_mib_f = float(slc_mib)
    slc_bytes: int | float = (
        int(slc_mib) * 1024 * 1024 if isinstance(slc_mib, int) else slc_mib_f * 1024.0 * 1024.0
    )
    slc_bytes_f = float(slc_bytes)
    exp_b_f = float(expert_bytes)
    fixed_b_f = float(fixed_layer_bytes)
    working_set_mib_by_b: dict[int, float] = {}
    spills_by_b: dict[int, bool] = {}
    b_star = 0
    for b in range(1, max_b + 1):
        exp_active = sum(1.0 - ((1.0 - p) ** b) for p in pi)
        w_bytes = fixed_b_f + exp_b_f * exp_active
        spills = w_bytes > slc_bytes_f
        working_set_mib_by_b[b] = w_bytes / (1024.0 * 1024.0)
        spills_by_b[b] = spills
        if not spills:
            b_star = b

    return {
        "slc_mib": slc_mib_f,
        "slc_bytes": slc_bytes,
        "expert_bytes": exp_b_f,
        "b_star": int(b_star),
        "working_set_mib_by_b": working_set_mib_by_b,
        "spills_by_b": spills_by_b,
    }


def compute_model_roofline(
    config: dict[str, Any],
    total_weight_bytes: int,
    *,
    gpu_tf: float | None = None,
    dram_gbs: float | None = None,
    ctx: int = 2048,
    kv_dtype_bytes: float = 2.0,
    non_expert_weight_bytes: int | None = None,
    slc_mib: float | None = None,
    ell_max_lc_per_w: float | None = None,
) -> dict[str, Any]:
    """Compute first-principles B=1..256 decode and prefill rooflines from config metadata.

    Defaults `gpu_tf` and `dram_gbs` to the local Apple Silicon host profile when omitted,
    separates linear/DeltaNet/SSM layers (`n_gdn` / `linear_own`) from SWA KV layers,
    supports configurable KV bytes/element (`2.0` FP16/BF16, `1.0` int8, `0.5` q4), and
    models MoE active weights using exact non-expert vs routed-expert parameter fractions.
    """
    if gpu_tf is None or dram_gbs is None:
        host_tf, host_bw = default_roofline_ceilings()
        if gpu_tf is None:
            gpu_tf = host_tf
        if dram_gbs is None:
            dram_gbs = host_bw

    tc = config.get("text_config") if isinstance(config.get("text_config"), Mapping) else config
    L = int(tc.get("num_hidden_layers") or 24)
    H = int(tc.get("hidden_size") or 2880)
    d_ff = int(tc.get("intermediate_size") or H)
    n_q = int(tc.get("num_attention_heads") or 32)
    n_kv = int(tc.get("num_key_value_heads") or n_q)
    hd = int(tc.get("head_dim") or (H // max(1, n_q)))
    V = int(tc.get("vocab_size") or 128000)
    tied = bool(tc.get("tie_word_embeddings", True))

    num_exp = int(tc.get("num_local_experts") or tc.get("num_experts") or 1)
    k_top = int(tc.get("num_experts_per_tok") or 1)
    n_shared_exp = int(tc.get("num_shared_experts") or tc.get("n_shared_experts") or 0)
    routed_dff = int(tc.get("moe_intermediate_size") or d_ff)
    shared_dff = int(tc.get("shared_expert_intermediate_size") or d_ff)

    n_kv_shared = int(tc.get("num_kv_shared_layers") or 0)
    n_kv_own = max(1, L - n_kv_shared)

    ltypes = tc.get("layer_types") or []
    swa_win = int(tc.get("sliding_window", 0) or 0)
    n_gdn = 0
    if ltypes:
        own_types = [str(lt).lower() for lt in ltypes[:n_kv_own]]
        n_full_own = sum(1 for lt in own_types if "full" in lt)
        n_gdn = sum(
            1
            for lt in own_types
            if "full" not in lt and any(tok in lt for tok in _LINEAR_ATTN_TOKENS)
        )
        n_swa_own = max(0, n_kv_own - n_full_own - n_gdn)
        # Also count any linear/recurrent layers beyond n_kv_own if present
        total_linear = sum(1 for lt in ltypes if any(tok in str(lt).lower() for tok in _LINEAR_ATTN_TOKENS))
        n_gdn = max(n_gdn, total_linear)
    elif swa_win > 0:
        n_full_own = max(1, n_kv_own // 2)
        n_swa_own = n_kv_own - n_full_own
    else:
        n_full_own = n_kv_own
        n_swa_own = 0

    kv_elem_bytes = float(kv_dtype_bytes)
    kv_b_per_tok_layer = 2 * n_kv * hd * kv_elem_bytes
    kv_kib_per_tok = (n_full_own * kv_b_per_tok_layer) / 1024.0
    swa_fixed_mib = (n_swa_own * min(ctx, swa_win or ctx) * kv_b_per_tok_layer) / (1024.0**2)
    kv_bytes_per_seq_ctx = (n_full_own * ctx + n_swa_own * min(ctx, swa_win or ctx)) * kv_b_per_tok_layer

    gqa_ratio = n_q / max(1, n_kv)
    attn_layers = max(0, L - n_gdn)
    attn_macs_tok = attn_layers * H * (n_q * hd + 2 * n_kv * hd + n_q * hd)
    # Recurrent/linear layers (e.g. Gated DeltaNet) perform ~4*H*H projection MACs + O(H*hd) state update (no O(ctx) SDPA)
    gdn_macs_tok = n_gdn * (4 * H * H + 2 * H * hd)
    sdpa_full_layers = n_full_own + max(0, L - n_kv_own - max(0, n_gdn - (n_kv_own - n_full_own - n_swa_own)))
    sdpa_macs_tok = (
        max(0, sdpa_full_layers) * n_q * ctx * hd
        + n_swa_own * n_q * min(ctx, swa_win or ctx) * hd
    )
    double_wide = bool(tc.get("use_double_wide_mlp", False))
    avg_dff = d_ff * (1.0 + 0.5 * (n_kv_shared / max(1, L))) if double_wide else d_ff
    if num_exp > 1:
        mlp_macs_tok = L * (k_top * 3 * H * routed_dff + n_shared_exp * 3 * H * shared_dff)
    else:
        mlp_macs_tok = L * 3 * H * avg_dff
    head_macs_tok = V * H
    flops_per_tok = 2.0 * (attn_macs_tok + gdn_macs_tok + sdpa_macs_tok + mlp_macs_tok + head_macs_tok)
    ridge = (gpu_tf * 1000.0) / max(1.0, dram_gbs)

    # Calibrated MoE fixed vs routed weight partition
    if num_exp > 1:
        if non_expert_weight_bytes is not None:
            fixed_bytes = min(float(total_weight_bytes), max(0.0, float(non_expert_weight_bytes)))
            routed_bytes = max(0.0, float(total_weight_bytes) - fixed_bytes)
        else:
            attn_params = attn_layers * H * (n_q * hd + 2 * n_kv * hd + n_q * hd) + n_gdn * 4 * H * H
            shared_mlp_params = L * n_shared_exp * 3 * H * shared_dff
            embed_head_params = V * H * (1 if tied else 2)
            router_params = L * H * num_exp
            fixed_params = float(attn_params + shared_mlp_params + embed_head_params + router_params)
            routed_params = float(L * num_exp * 3 * H * routed_dff)
            fixed_frac = fixed_params / max(1.0, fixed_params + routed_params)
            fixed_bytes = float(total_weight_bytes) * fixed_frac
            routed_bytes = float(total_weight_bytes) * (1.0 - fixed_frac)
    else:
        fixed_bytes = float(total_weight_bytes)
        routed_bytes = 0.0

    decode_rows = []
    for B in (1, 4, 8, 16, 32, 64, 128, 256):
        if num_exp > 1:
            p_miss = max(0.0, (num_exp - k_top) / num_exp)
            u_frac = 1.0 - (p_miss**B)
            act_w = fixed_bytes + routed_bytes * u_frac
        else:
            act_w = float(total_weight_bytes)
        kv_b = B * kv_bytes_per_seq_ctx
        tot_b = act_w + kv_b
        step_f = B * flops_per_tok
        ai = step_f / max(1.0, tot_b)
        bw_tps = B / (tot_b / (dram_gbs * 1e9))
        cmp_tps = B / (step_f / (gpu_tf * 1e12))
        decode_rows.append({
            "B": B,
            "act_wt_gb": round(act_w / 1e9, 2),
            "kv_gb": round(kv_b / 1e9, 2),
            "ai": round(ai, 2),
            "bw_ceil_tps": round(bw_tps, 1),
            "cmp_ceil_tps": round(cmp_tps, 1),
            "regime": "COMPUTE" if ai > ridge else "MEM-BW",
        })

    prefill_rows = []
    for m_pref in (512, 4096):
        pf_flops = m_pref * (2.0 * (attn_macs_tok + gdn_macs_tok + mlp_macs_tok))
        pf_ms = max((pf_flops / (gpu_tf * 1e12)) * 1000.0, (total_weight_bytes / (dram_gbs * 1e9)) * 1000.0)
        prefill_rows.append({
            "M": m_pref,
            "gflops": round(pf_flops / 1e9, 1),
            "floor_ms": round(pf_ms, 1),
            "tok_per_sec": round(m_pref / (pf_ms / 1000.0), 1),
        })

    eff_slc: float | None
    if slc_mib is None:
        detected_slc = resolve_chip_slc_mib()
        eff_slc = None if detected_slc is None else float(detected_slc)
    else:
        if isinstance(slc_mib, bool) or not isinstance(slc_mib, (int, float)) or not math.isfinite(float(slc_mib)) or float(slc_mib) <= 0.0:
            raise ValueError(f"slc_mib must be a positive finite number when provided, got {slc_mib!r}")
        eff_slc = float(slc_mib)
    if ell_max_lc_per_w is None:
        eff_ell: float | None = DEFAULT_ELL_MAX_LC_PER_W
    else:
        if isinstance(ell_max_lc_per_w, bool) or not isinstance(ell_max_lc_per_w, (int, float)) or not math.isfinite(float(ell_max_lc_per_w)) or float(ell_max_lc_per_w) <= 0.0:
            raise ValueError(
                f"ell_max_lc_per_w must be a positive finite number when provided, got {ell_max_lc_per_w!r}"
            )
        eff_ell = float(ell_max_lc_per_w)

    out: dict[str, Any] = {
        "layers": L,
        "own_kv": n_kv_own,
        "full_own": n_full_own,
        "swa_own": n_swa_own,
        "linear_own": n_gdn,
        "n_gdn": n_gdn,
        "swa_win": swa_win,
        "kv_shared": n_kv_shared,
        "kv_dtype_bytes": kv_elem_bytes,
        "H": H,
        "d_ff": d_ff,
        "double_wide": double_wide,
        "n_q": n_q,
        "n_kv": n_kv,
        "gqa_ratio": round(gqa_ratio, 1),
        "hd": hd,
        "tied": tied,
        "vocab": V,
        "num_experts": num_exp,
        "top_k": k_top,
        "num_shared_experts": n_shared_exp,
        "moe_fixed_weight_frac": round(fixed_bytes / max(1.0, float(total_weight_bytes)), 4),
        "gpu_tf": float(gpu_tf),
        "dram_gbs": float(dram_gbs),
        "slc_mib": eff_slc,
        "ell_max_lc_per_w": eff_ell,
        "kv_kib_per_tok": round(kv_kib_per_tok, 1),
        "swa_fixed_mib": round(swa_fixed_mib, 2),
        "kv_mib_per_seq_ctx": round(kv_bytes_per_seq_ctx / (1024**2), 2),
        "gflops_per_tok": round(flops_per_tok / 1e9, 2),
        "ridge_flop_per_byte": round(ridge, 1),
        "decode": decode_rows,
        "prefill": prefill_rows,
    }
    if num_exp > 1 and eff_slc is not None and routed_bytes > 0.0 and L > 0:
        est_expert_bytes = routed_bytes / float(L * num_exp)
        if est_expert_bytes > 0.0:
            out["moe_slc_crossover_b_star"] = compute_moe_slc_crossover(
                num_experts=num_exp,
                top_k=max(1, min(k_top, num_exp)),
                expert_bytes=est_expert_bytes,
                slc_mib=eff_slc,
            )["b_star"]
    return out


def probe_hardware_identity() -> dict[str, Any]:
    """Return Apple Silicon chip brand, OS/SDK/MLX versions, GPU family, NAX/TF32 flags, and UMA limits."""
    import mlx.core as mx

    host = probe_host_hardware()
    dev = mx.device_info()
    return {
        "brand": str(host["brand"]),
        "chip_family": host.get("chip_family"),
        "hw_model": str(host["hw_model"]),
        "machine": str(host["machine"]),
        "macos_version": host.get("macos_version"),
        "macos_build": host.get("macos_build"),
        "xcode_sdk_version": host.get("xcode_sdk_version"),
        "mlx_version": host.get("mlx_version") or str(getattr(mx, "__version__", "")),
        "mlx_enable_tf32": host.get("mlx_enable_tf32"),
        "mlx_enable_tf32_env": host.get("mlx_enable_tf32_env"),
        "mlx_metal_no_nax": host.get("mlx_metal_no_nax"),
        "ncpu": str(host["cpu_cores"]),
        "perf_cores": "" if host["perf_cores"] is None else str(host["perf_cores"]),
        "eff_cores": "" if host["eff_cores"] is None else str(host["eff_cores"]),
        "perflevel0_name": host.get("perflevel0_name"),
        "perflevel1_name": host.get("perflevel1_name"),
        "cpu_topology": host.get("cpu_topology"),
        "gpu_cores": host["gpu_cores"],
        "gpu_family": host.get("gpu_family"),
        "supports_apple9": host.get("supports_apple9"),
        "supports_apple10": host.get("supports_apple10"),
        "supports_apple10_nax": supports_apple10_nax(host),
        "supports_metal4": host.get("supports_metal4"),
        "supports_metal4_fp16": supports_metal4_fp16(host),
        "supports_metal4_bf16": supports_metal4_bf16(host),
        "supports_placement_sparse": host.get("supports_placement_sparse"),
        "ane_cores": host["ane_cores"],
        "thunderbolt": host.get("thunderbolt"),
        "arm_features": host.get("arm_features"),
        "mem_gib": round(int(dev.get("memory_size", 0)) / (1024**3), 2),
        "device_name": str(dev.get("device_name", "")),
        "architecture": str(dev.get("architecture", "")),
        "max_recommended_working_set_bytes": int(dev.get("max_recommended_working_set_size", 0)),
    }


def _bench_ms(fn: Any, *, warmup: int = 5, iters: int = 20) -> float:
    import mlx.core as mx

    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / max(1, iters)


def _bench_pipe_ms(fn: Any, *, warmup: int = 5, iters: int = 25) -> float:
    import mlx.core as mx

    if warmup > 0:
        warm_outs = [fn() for _ in range(warmup)]
        mx.eval(*warm_outs)
        mx.synchronize()
    t0 = time.perf_counter()
    outs = [fn() for _ in range(iters)]
    mx.eval(*outs)
    mx.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / max(1, iters)


_DEFAULT_SLC_BYTES_FALLBACK: int = 24 * 1024 * 1024
_DEFAULT_SLC_MULTIPLIER: float = 3.0
_MIN_DVFS_PREWARM_MS: float = 15.0

_M1_M3_SLC_BYTES: tuple[tuple[str, int], ...] = (
    ("m3 max", 48 * 1024 * 1024),
    ("m3 pro", 24 * 1024 * 1024),
    ("m3", 16 * 1024 * 1024),
    ("m2 ultra", 96 * 1024 * 1024),
    ("m2 max", 48 * 1024 * 1024),
    ("m2 pro", 24 * 1024 * 1024),
    ("m2", 16 * 1024 * 1024),
    ("m1 ultra", 96 * 1024 * 1024),
    ("m1 max", 48 * 1024 * 1024),
    ("m1 pro", 24 * 1024 * 1024),
    ("m1", 16 * 1024 * 1024),
)


def resolve_slc_rotation_policy(
    hw: Mapping[str, Any] | None = None,
    *,
    min_slc_multiplier: float = _DEFAULT_SLC_MULTIPLIER,
) -> dict[str, Any]:
    """Resolve chip L2/SLC bytes and >=3x SLC minimum out-of-cache DRAM buffer size (MiB)."""
    mult = max(1.0, float(min_slc_multiplier))
    peak_gbs, slc_bytes = resolve_host_dram_roofline(hw)
    if slc_bytes is None and isinstance(hw, Mapping):
        brand_low = str(hw.get("brand") or "").lower()
        for tok, sz in _M1_M3_SLC_BYTES:
            if tok in brand_low:
                slc_bytes = sz
                break
    eff_slc = int(slc_bytes) if (slc_bytes is not None and int(slc_bytes) > 0) else _DEFAULT_SLC_BYTES_FALLBACK
    min_bytes = int(math.ceil(mult * float(eff_slc)))
    min_mb = max(48, int(math.ceil(min_bytes / (1024.0 * 1024.0))))
    return {
        "host_peak_dram_gb_s": peak_gbs,
        "slc_bytes": eff_slc,
        "slc_mib": round(eff_slc / (1024.0 * 1024.0), 1),
        "min_slc_multiplier": round(mult, 2),
        "min_out_of_cache_bytes": min_bytes,
        "min_out_of_cache_mb": min_mb,
    }


def plan_dram_bw_probe_sizes(
    sizes_mb: list[int],
    *,
    min_out_of_cache_mb: int,
    enforce_slc_rotation: bool = True,
) -> list[dict[str, Any]]:
    """Plan DRAM probe buffer sizes + multi-buffer rotation slots to defeat L2/SLC single-buffer mirages."""
    eff_min = max(1, int(min_out_of_cache_mb))
    cleaned: list[int] = [max(1, int(mb)) for mb in sizes_mb] if sizes_mb else [eff_min]
    if enforce_slc_rotation and max(cleaned) < eff_min:
        cleaned.append(eff_min)

    plan: list[dict[str, Any]] = []
    for mb in cleaned:
        if enforce_slc_rotation and mb < eff_min:
            slots = min(16, max(2, int(math.ceil(float(eff_min) / float(mb)))))
        else:
            slots = 1
        ws_mb = mb * slots
        plan.append(
            {
                "mb": mb,
                "rotation_slots": slots,
                "working_set_mb": ws_mb,
                "working_set_bytes": ws_mb * 1024 * 1024,
                "exceeds_3x_slc": ws_mb >= eff_min,
            }
        )
    return plan


def build_engine_rooflines(hw: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build distinctly tagged GPU unified-DRAM vs ANE dual-ridge roofline descriptors."""
    info = dict(hw) if hw is not None else probe_host_hardware()
    gpu_tf, dram_gbs = default_roofline_ceilings(info)
    slc_pol = resolve_slc_rotation_policy(info)
    ane_cores = info.get("ane_cores")
    ane_avail = bool(isinstance(ane_cores, int) and ane_cores > 0)
    return {
        "gpu": {
            "engine": "gpu",
            "roofline_domain": "gpu_unified_dram",
            "gpu_family": str(info.get("gpu_family") or "Unknown"),
            "gpu_cores": int(gpu_c) if isinstance((gpu_c := info.get("gpu_cores")), int) else None,
            "empirical_gpu_tf": round(float(gpu_tf), 2),
            "empirical_dram_gbs": round(float(dram_gbs), 2),
            "slc_mib": slc_pol["slc_mib"],
            "min_out_of_cache_mb": slc_pol["min_out_of_cache_mb"],
        },
        "ane": {
            "engine": "ane",
            "roofline_domain": "ane_dual_ridge",
            "ridge_model": "dual_ridge_activation_vs_weight_stream",
            "available": ane_avail,
            "ane_cores": int(ane_cores) if isinstance(ane_cores, int) else None,
            "ane_arch": str(info.get("ane_arch")) if info.get("ane_arch") else None,
        },
    }


def measure_dram_bw(
    sizes_mb: list[int],
    *,
    dvfs_prewarm_ms: float = _MIN_DVFS_PREWARM_MS,
    enforce_slc_rotation: bool = True,
    collect_agx_telemetry: bool = True,
    host: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure empirical GPU streaming read & copy DRAM bandwidth via bare-metal 128-bit Metal `uint4`.

    Applies a sustained ``>= 15 ms`` bubble-free GPU DVFS pre-warm before timing, enforces
    ``>= 3x`` chip L2/SLC working-set sizing/rotation to prevent single-buffer cache mirages,
    validates out-of-cache readings with ``fast_shared.bench.check_roofline_bw_sanity``, and
    records zero-sudo AGX GPU + total-SoC energy/DVFS telemetry.
    """
    import mlx.core as mx

    hw_info = dict(host) if host is not None else probe_host_hardware()
    slc_pol = resolve_slc_rotation_policy(hw_info)
    min_ooc_mb = int(slc_pol["min_out_of_cache_mb"])
    slc_bytes = int(slc_pol["slc_bytes"])
    host_peak_dram_gb_s = slc_pol["host_peak_dram_gb_s"]
    probe_plan = plan_dram_bw_probe_sizes(
        sizes_mb,
        min_out_of_cache_mb=min_ooc_mb,
        enforce_slc_rotation=enforce_slc_rotation,
    )

    if collect_agx_telemetry:
        warm_agx_telemetry()

    raw_prewarm = float(dvfs_prewarm_ms)
    eff_prewarm_ms = max(_MIN_DVFS_PREWARM_MS, raw_prewarm) if raw_prewarm > 0.0 else 0.0
    dvfs_prewarm_ran = False

    stream_hdr = """#include <metal_stdlib>
using namespace metal;
inline uint4 _rf_ld_u4(const device uint* p, uint idx) { return ((const device uint4*)p)[idx]; }
inline uint4 _rf_ld_u4(const constant uint* p, uint idx) { return ((const constant uint4*)p)[idx]; }
"""
    stream_read = mx.fast.metal_kernel(
        name="fs_probe_stream_read_u4",
        input_names=["src"],
        output_names=["dst"],
        header=stream_hdr,
        source="""
            uint gid = thread_position_in_grid.x;
            uint4 v0 = _rf_ld_u4(src, gid * 4 + 0);
            uint4 v1 = _rf_ld_u4(src, gid * 4 + 1);
            uint4 v2 = _rf_ld_u4(src, gid * 4 + 2);
            uint4 v3 = _rf_ld_u4(src, gid * 4 + 3);
            uint s = (v0.x ^ v0.y ^ v0.z ^ v0.w) ^ (v1.x ^ v1.y ^ v1.z ^ v1.w)
                   ^ (v2.x ^ v2.y ^ v2.z ^ v2.w) ^ (v3.x ^ v3.y ^ v3.z ^ v3.w);
            if (s == 0xFFFFFFFFu) dst[0] = s;
        """,
    )
    stream_copy = mx.fast.metal_kernel(
        name="fs_probe_stream_copy_u4",
        input_names=["src"],
        output_names=["dst"],
        header=stream_hdr,
        source="""
            device uint4* d4 = (device uint4*)dst;
            uint gid = thread_position_in_grid.x;
            d4[gid] = _rf_ld_u4(src, gid);
        """,
    )

    rows = []
    peak_read_gbs = 0.0
    peak_copy_gbs = 0.0
    sanity_checks: list[dict[str, Any]] = []
    sanity_warnings: list[str] = []

    agx_win = AgxTelemetryWindow(include_soc_energy=True).start() if collect_agx_telemetry else None
    try:
        for spec in probe_plan:
            mb = int(spec["mb"])
            slots = int(spec["rotation_slots"])
            ws_bytes_read = int(spec["working_set_bytes"])
            ws_bytes_copy = 2 * ws_bytes_read
            n_u32 = (mb * 1024 * 1024) // 4
            n_u4 = n_u32 // 4
            n_threads_r = n_u4 // 4

            a_ring = [mx.ones((n_u32,), dtype=mx.float32) for _ in range(slots)]
            u4_ring = [mx.ones((n_u4, 4), dtype=mx.uint32) for _ in range(slots)]
            mx.eval(*a_ring, *u4_ring)
            mx.synchronize()
            # Bubble-free >=15 ms DVFS pre-warm immediately before timed reads/copies (zero alloc/GC gap)
            if eff_prewarm_ms > 0.0 and gpu_dvfs_prewarm(eff_prewarm_ms):
                dvfs_prewarm_ran = True

            sum_idx = [0]

            def _run_sum() -> Any:
                buf = a_ring[sum_idx[0] % slots]
                sum_idx[0] += 1
                return mx.sum(buf)

            read_idx = [0]

            def _run_read() -> Any:
                buf = u4_ring[read_idx[0] % slots]
                read_idx[0] += 1
                return stream_read(
                    inputs=[buf],
                    output_shapes=[(1,)],
                    output_dtypes=[mx.uint32],
                    grid=(n_threads_r, 1, 1),
                    threadgroup=(256, 1, 1),
                )[0]

            copy_idx = [0]

            def _run_copy() -> Any:
                buf = u4_ring[copy_idx[0] % slots]
                copy_idx[0] += 1
                return stream_copy(
                    inputs=[buf],
                    output_shapes=[(n_u4, 4)],
                    output_dtypes=[mx.uint32],
                    grid=(n_u4, 1, 1),
                    threadgroup=(256, 1, 1),
                )[0]

            ms_sum = _bench_ms(_run_sum)
            bw_sum = (mb * 1048576.0 / 1e9) / max(ms_sum / 1000.0, 1e-9)
            ms_read = _bench_ms(_run_read)
            bw_read = (mb * 1048576.0 / 1e9) / max(ms_read / 1000.0, 1e-9)
            ms_copy = _bench_ms(_run_copy)
            bw_copy = (2.0 * mb * 1048576.0 / 1e9) / max(ms_copy / 1000.0, 1e-9)

            chk_read = check_roofline_bw_sanity(
                bw_read,
                ws_bytes_read,
                host_peak_dram_gb_s=host_peak_dram_gb_s,
                l2_slc_bytes=slc_bytes,
                label=f"metal_u4_read_{mb}MB_x{slots}",
                hw=hw_info,
            )
            chk_copy = check_roofline_bw_sanity(
                bw_copy,
                ws_bytes_copy,
                host_peak_dram_gb_s=host_peak_dram_gb_s,
                l2_slc_bytes=slc_bytes,
                label=f"metal_u4_copy_{mb}MB_x{slots}",
                hw=hw_info,
            )
            sanity_checks.extend([chk_read, chk_copy])
            for chk in (chk_read, chk_copy):
                if chk.get("suspect") and chk.get("warning"):
                    sanity_warnings.append(str(chk["warning"]))

            if spec["exceeds_3x_slc"]:
                peak_read_gbs = max(peak_read_gbs, bw_read)
                peak_copy_gbs = max(peak_copy_gbs, bw_copy)
            rows.append({
                "mb": mb,
                "rotation_slots": slots,
                "working_set_mb": int(spec["working_set_mb"]),
                "exceeds_3x_slc": bool(spec["exceeds_3x_slc"]),
                "mx_sum_gbs": round(bw_sum, 1),
                "metal_f4_read_gbs": round(bw_read, 1),
                "metal_f4_copy_gbs": round(bw_copy, 1),
                "bw_sanity_ok": bool(chk_read["ok"] and chk_copy["ok"]),
            })
            del a_ring, u4_ring
            gc.collect()
            mx.clear_cache()
    finally:
        agx_tel = agx_win.stop() if agx_win is not None else None

    if peak_read_gbs == 0.0 and rows:
        peak_read_gbs = max(r["metal_f4_read_gbs"] for r in rows)
        peak_copy_gbs = max(r["metal_f4_copy_gbs"] for r in rows)

    bw_sanity_summary = {
        "ok": all(bool(c.get("ok", True)) for c in sanity_checks),
        "suspect": any(bool(c.get("suspect", False)) for c in sanity_checks),
        "warnings": sanity_warnings,
        "checks_count": len(sanity_checks),
    }

    return {
        "engine": "gpu",
        "roofline_domain": "gpu_unified_dram",
        "slc_bytes": slc_bytes,
        "min_out_of_cache_mb": min_ooc_mb,
        "dvfs_prewarm_ms": round(eff_prewarm_ms, 2),
        "dvfs_prewarm_ran": dvfs_prewarm_ran,
        "bw_sanity": bw_sanity_summary,
        "agx_telemetry": agx_tel if isinstance(agx_tel, dict) else {"available": False},
        "rows": rows,
        "peak_read_gbs": round(peak_read_gbs, 1),
        "peak_copy_gbs": round(peak_copy_gbs, 1),
    }


def _build_mpp_64x64(dtype_str: str) -> Any:
    import mlx.core as mx

    tname = "bfloat" if dtype_str == "bfloat16" else "half"
    hdr = f"""#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline void _rf_mpp_64x64_dispatch(
    const device {tname}* A,
    const device {tname}* B,
    device {tname}* C,
    uint M, uint K, uint N, uint m_off, uint n_off, uint tid
) {{
    (void)tid;
    auto tA = tensor<device {tname}, dextents<int32_t, 2>, tensor_inline>(const_cast<device {tname}*>(A), dextents<int32_t, 2>(K, M));
    auto tB = tensor<device {tname}, dextents<int32_t, 2>, tensor_inline>(const_cast<device {tname}*>(B), dextents<int32_t, 2>(K, N));
    auto tC = tensor<device {tname}, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(N, M));
    auto mA = tA.slice(0, int(m_off));
    auto mB = tB.slice(0, int(n_off));
    auto mC = tC.slice(int(n_off), int(m_off));
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(mA, mB, mC);
}}

template <typename PtrA, typename PtrB>
inline void _rf_mpp_64x64_dispatch(
    PtrA A,
    PtrB B,
    device {tname}* C,
    uint M, uint K, uint N, uint m_off, uint n_off, uint tid
) {{
    for (uint idx = tid; idx < 64u * 64u; idx += 128u) {{
        uint r = m_off + (idx >> 6);
        uint c = n_off + (idx & 63u);
        if (r < M && c < N) {{
            float acc = 0.0f;
            for (uint k = 0u; k < K; ++k) {{
                acc = fma(float(A[(size_t)r * K + k]), float(B[(size_t)c * K + k]), acc);
            }}
            C[(size_t)r * N + c] = static_cast<{tname}>(acc);
        }}
    }}
}}
"""
    src = """
const uint M = Dims[0], K = Dims[1], N = Dims[2];
const uint n_off = threadgroup_position_in_grid.x * 64u;
const uint m_off = threadgroup_position_in_grid.y * 64u;
if (m_off >= M || n_off >= N) return;
_rf_mpp_64x64_dispatch(A, B, C, M, K, N, m_off, n_off, thread_index_in_threadgroup);
"""
    return mx.fast.metal_kernel(
        name=f"fs_probe_mpp_64x64_{dtype_str}",
        input_names=["A", "B", "Dims"],
        output_names=["C"],
        header=hdr,
        source=src,
    )


def measure_gemm_ceilings(
    ms: list[int],
    k_dim: int = 2048,
    n_dim: int = 8192,
    *,
    dvfs_prewarm_ms: float = 15.0,
    collect_agx_telemetry: bool = True,
) -> dict[str, Any]:
    """Measure MLX `matmul`/`quantized_matmul` and OS-gated Metal 4 `MPP::matmul2d` TFLOPS across M.

    Applies a sustained ``>= 15 ms`` GPU DVFS pre-warm before small ``M <= 32`` ceilings (escaping
    idle P3 collapse) and records zero-sudo ``GPUPH`` active MHz + ``GPU_CLTM`` clamp telemetry.
    """
    import mlx.core as mx

    host = probe_host_hardware()
    if collect_agx_telemetry:
        warm_agx_telemetry()

    eff_prewarm_ms = max(0.0, float(dvfs_prewarm_ms))
    mpp_fp = None
    mpp_bf = None
    mpp_fp_status = "skipped (requires macOS >= 26.0 Metal 4)"
    mpp_bf_status = "skipped (requires macOS >= 26.1 Metal 4 BF16)"

    if supports_metal4_fp16(host):
        try:
            mpp_fp = _build_mpp_64x64("float16")
            mpp_fp_status = "ok"
        except Exception as exc:
            mpp_fp_status = f"unavailable ({type(exc).__name__}: {exc})"

    if supports_metal4_bf16(host):
        try:
            mpp_bf = _build_mpp_64x64("bfloat16")
            mpp_bf_status = "ok"
        except Exception as exc:
            mpp_bf_status = f"unavailable ({type(exc).__name__}: {exc})"

    # Keep activations and quantized scales/biases strictly dtype-matched (zero silent FP32 upcast!)
    w_f32 = mx.random.normal((n_dim, k_dim)).astype(mx.float32)
    w_bf = w_f32.astype(mx.bfloat16)
    w_fp = w_f32.astype(mx.float16)
    wq8, sc8, bi8 = mx.quantize(w_bf, group_size=64, bits=8)
    wq4_fp, sc4_fp, bi4_fp = mx.quantize(w_fp, group_size=64, bits=4)
    pw_a = mx.ones((2048, 2048), dtype=mx.float16) if eff_prewarm_ms > 0.0 else None
    pw_b = mx.ones((2048, 2048), dtype=mx.float16) if eff_prewarm_ms > 0.0 else None
    if pw_a is not None and pw_b is not None:
        mx.eval(w_f32, w_bf, w_fp, wq8, sc8, bi8, wq4_fp, sc4_fp, bi4_fp, pw_a, pw_b, mx.matmul(pw_a, pw_b))
    else:
        mx.eval(w_f32, w_bf, w_fp, wq8, sc8, bi8, wq4_fp, sc4_fp, bi4_fp)
    mx.synchronize()

    rows = []
    peak_tf = 0.0
    row_tels: list[dict[str, Any]] = []
    for idx, M in enumerate(ms):
        flops = 2.0 * M * k_dim * n_dim
        x_f32 = mx.random.normal((M, k_dim)).astype(mx.float32)
        x_bf = x_f32.astype(mx.bfloat16)
        x_fp = x_f32.astype(mx.float16)
        dims = mx.array([M, k_dim, n_dim], dtype=mx.uint32)
        mx.eval(x_f32, x_bf, x_fp, dims)
        mx.synchronize()

        if eff_prewarm_ms > 0.0 and (M <= 32 or idx == 0):
            gpu_dvfs_prewarm(eff_prewarm_ms, mat_a=pw_a, mat_b=pw_b)

        agx_win = AgxTelemetryWindow().start() if collect_agx_telemetry else None
        t_bf = _bench_pipe_ms(lambda: mx.matmul(x_bf, w_bf.T)) / 1000.0
        t_fp = _bench_pipe_ms(lambda: mx.matmul(x_fp, w_fp.T)) / 1000.0
        t_f32 = _bench_pipe_ms(lambda: mx.matmul(x_f32, w_f32.T)) / 1000.0
        t_q8 = _bench_pipe_ms(lambda: mx.quantized_matmul(x_bf, wq8, sc8, bi8, transpose=True, group_size=64, bits=8)) / 1000.0
        t_q4 = _bench_pipe_ms(lambda: mx.quantized_matmul(x_fp, wq4_fp, sc4_fp, bi4_fp, transpose=True, group_size=64, bits=4)) / 1000.0

        row: dict[str, Any] = {
            "M": M,
            "mlx_bf16_tf": round(flops / t_bf / 1e12, 2),
            "mlx_fp16_tf": round(flops / t_fp / 1e12, 2),
            "mlx_fp32_tf": round(flops / t_f32 / 1e12, 2),
            "mlx_q8_tf": round(flops / t_q8 / 1e12, 2),
            "mlx_q4_tf": round(flops / t_q4 / 1e12, 2),
            "ms_bf16": round(t_bf * 1000.0, 3),
            "ms_q4": round(t_q4 * 1000.0, 3),
        }
        shape_ok = M >= 64 and M % 64 == 0 and k_dim % 32 == 0 and n_dim % 64 == 0
        gx = ((n_dim + 63) // 64) * 128
        gy = (M + 63) // 64
        if mpp_bf is not None and shape_ok:
            try:
                t_mpp_bf = _bench_pipe_ms(
                    lambda: mpp_bf(
                        inputs=[x_bf, w_bf, dims],
                        grid=(gx, gy, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(M, n_dim)],
                        output_dtypes=[mx.bfloat16],
                    )[0]
                ) / 1000.0
                row["mpp_bf16_tf"] = round(flops / t_mpp_bf / 1e12, 2)
                peak_tf = max(peak_tf, row["mpp_bf16_tf"])
            except Exception as exc:
                mpp_bf_status = f"runtime_err ({type(exc).__name__}: {exc})"
        if mpp_fp is not None and shape_ok:
            try:
                t_mpp_fp = _bench_pipe_ms(
                    lambda: mpp_fp(
                        inputs=[x_fp, w_fp, dims],
                        grid=(gx, gy, 1),
                        threadgroup=(128, 1, 1),
                        output_shapes=[(M, n_dim)],
                        output_dtypes=[mx.float16],
                    )[0]
                ) / 1000.0
                row["mpp_fp16_tf"] = round(flops / t_mpp_fp / 1e12, 2)
                peak_tf = max(peak_tf, row["mpp_fp16_tf"])
            except Exception as exc:
                mpp_fp_status = f"runtime_err ({type(exc).__name__}: {exc})"

        tel = agx_win.stop() if agx_win is not None else None
        if isinstance(tel, dict) and tel.get("available"):
            row["gpuph_active_mhz"] = tel.get("active_mhz")
            row["gpuph_active_mhz_pct_of_peak"] = tel.get("active_mhz_pct_of_peak")
            row["gpu_cltm_clamped_frac"] = tel.get("cltm_clamped_frac")
            row["gpu_cltm_clamped"] = tel.get("cltm_clamped")
            row["gpu_energy_j"] = tel.get("gpu_energy_j")
            row["spill_events"] = tel.get("spill_events")
            row["recovery_delta"] = tel.get("recovery_delta")
            row_tels.append(tel)

        peak_tf = max(peak_tf, row["mlx_bf16_tf"], row["mlx_fp16_tf"])
        rows.append(row)
        del x_f32, x_bf, x_fp
        gc.collect()
    if pw_a is not None or pw_b is not None:
        del pw_a, pw_b
    mx.clear_cache()

    if mpp_fp_status == "ok" and mpp_bf_status == "ok":
        mpp_status = "ok"
    elif mpp_fp_status == "ok":
        mpp_status = f"fp16=ok, bf16={mpp_bf_status}"
    elif mpp_bf_status == "ok":
        mpp_status = f"fp16={mpp_fp_status}, bf16=ok"
    else:
        mpp_status = f"fp16={mpp_fp_status}; bf16={mpp_bf_status}"

    agx_summary: dict[str, Any] = {"available": False, "dvfs_prewarm_ms": round(eff_prewarm_ms, 2)}
    if row_tels:
        act_mhzs = sorted(
            float(t["active_mhz"])
            for t in row_tels
            if isinstance(t.get("active_mhz"), (int, float))
        )
        cltm_fracs = [
            float(t["cltm_clamped_frac"])
            for t in row_tels
            if isinstance(t.get("cltm_clamped_frac"), (int, float))
        ]
        energies = [
            float(t["gpu_energy_j"])
            for t in row_tels
            if isinstance(t.get("gpu_energy_j"), (int, float))
        ]
        peak_mhz_val = next((float(t["peak_mhz"]) for t in row_tels if isinstance(t.get("peak_mhz"), (int, float))), None)
        mid = len(act_mhzs) // 2
        med_mhz = (
            round(act_mhzs[mid], 2)
            if (len(act_mhzs) % 2 == 1)
            else (round((act_mhzs[mid - 1] + act_mhzs[mid]) / 2.0, 2) if act_mhzs else None)
        )
        agx_summary = {
            "available": True,
            "dvfs_prewarm_ms": round(eff_prewarm_ms, 2),
            "peak_mhz": peak_mhz_val,
            "median_active_mhz": med_mhz,
            "min_active_mhz": round(act_mhzs[0], 2) if act_mhzs else None,
            "max_cltm_clamped_frac": round(max(cltm_fracs), 4) if cltm_fracs else None,
            "any_cltm_clamped": any(bool(t.get("cltm_clamped")) for t in row_tels),
            "total_recovery_delta": sum(int(t.get("recovery_delta") or 0) for t in row_tels),
            "total_spill_events": sum(int(t.get("spill_events") or 0) for t in row_tels),
            "total_gpu_energy_j": round(sum(energies), 6) if energies else None,
        }

    return {
        "engine": "gpu",
        "roofline_domain": "gpu_compute_gemm",
        "K": k_dim,
        "N": n_dim,
        "mlx_enable_tf32": host.get("mlx_enable_tf32"),
        "mlx_metal_no_nax": host.get("mlx_metal_no_nax"),
        "mpp_status": mpp_status,
        "mpp_fp16_status": mpp_fp_status,
        "mpp_bf16_status": mpp_bf_status,
        "peak_tf": round(peak_tf, 2),
        "dvfs_prewarm_ms": round(eff_prewarm_ms, 2),
        "agx_telemetry": agx_summary,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 5-Pipe AGX Execution-Roof & Pairwise Contention Probe (`fs-cu00`)
# ---------------------------------------------------------------------------

_AGX_PIPE_HEADER = """#include <metal_stdlib>
using namespace metal;
"""


_AGX_PIPE_COMPAT_ALIASES: dict[str, str] = {
    "fma32": "fma32_8",
    "imul32": "imul32_8",
    "bitop32": "xor32_16",
    "cvt_u8_fma": "cvt_u8_k1_fma_8",
    "tg_lsu_u32": "tg_lsu_coalesced_8",
    "dual_fma_imul": "dual_fma_imul_8",
    "dual_fma_bitop": "dual_fma_xor_16",
    "dual_fma_lsu": "dual_fma_lsu_coal_8",
}


_AGX_PIPE_LUT_OFFSETS: tuple[int, ...] = (11, 37, 73, 109, 149, 181, 211, 241)
_AGX_PIPE_PRNG_SEED: int = 20261218


def _make_agx_pipe_seed_table() -> Any:
    """Return a deterministic non-bijective `uint32[256]` PRNG table for realistic random LUT gather collisions."""
    import numpy as np  # noqa: PLC0415

    rng = np.random.default_rng(_AGX_PIPE_PRNG_SEED)
    return rng.integers(0, 1 << 32, size=256, dtype=np.uint32)


def _compute_agx_gather_collision_stats(seed_u32: Any | None = None) -> dict[str, Any]:
    """Compute exact mod-32 bank-collision statistics for `perm_gather` (bijection) vs. `lut_gather_rand` (PRNG)."""
    import numpy as np  # noqa: PLC0415

    tbl = _make_agx_pipe_seed_table() if seed_u32 is None else np.asarray(seed_u32, dtype=np.uint32)
    perm_max_lanes: list[int] = []
    rand_max_lanes: list[int] = []
    rand_max_distinct_words: list[int] = []
    for sg in range(8):
        lids = np.arange(sg * 32, (sg + 1) * 32, dtype=np.uint32)
        for off in _AGX_PIPE_LUT_OFFSETS:
            # Explicit bijective permutation: gcd(17, 32) == 1 -> strictly 1 lane per mod-32 bank
            p_perm = (lids * np.uint32(17) + np.uint32(off)) & np.uint32(255)
            perm_counts = np.bincount((p_perm & np.uint32(31)).astype(np.int64), minlength=32)
            perm_max_lanes.append(int(perm_counts.max()))

            # True i.i.d. PRNG LUT gather: birthday-paradox collisions on distinct words in same mod-32 bank
            p_rand = tbl[(lids + np.uint32(off)) & np.uint32(255)] & np.uint32(255)
            rand_counts = np.bincount((p_rand & np.uint32(31)).astype(np.int64), minlength=32)
            rand_max_lanes.append(int(rand_counts.max()))
            by_bank: dict[int, set[int]] = {}
            for w in p_rand.tolist():
                by_bank.setdefault(w & 31, set()).add(w)
            rand_max_distinct_words.append(max(len(v) for v in by_bank.values()))

    return {
        "prng_seed": _AGX_PIPE_PRNG_SEED,
        "perm_gather_max_lanes_per_mod32_bank": int(max(perm_max_lanes)),
        "rand_gather_mean_max_lanes_per_mod32_bank": round(float(np.mean(rand_max_lanes)), 3),
        "rand_gather_mean_max_distinct_words_per_mod32_bank": round(float(np.mean(rand_max_distinct_words)), 3),
        "rand_gather_p90_distinct_words_per_mod32_bank": round(float(np.percentile(rand_max_distinct_words, 90)), 3),
    }


def _build_agx_pipe_probe_sources() -> dict[str, tuple[str, int]]:
    """Return `{kernel_name: (msl_source, unit_ops_per_iter_per_thread)}` for the 20 V2 unconfounded AGX pipe probes."""

    def _fma_src(unroll: int) -> str:
        decl = "\n    ".join(f"float a{i} = float((s + {i}u) & 255u) * 0.00390625f;" for i in range(unroll))
        body = "\n        ".join(f"a{i} = fma(a{i}, k0, k1);" for i in range(unroll))
        red = " + ".join(f"a{i}" for i in range(unroll))
        return f"""
    uint gid = thread_position_in_grid.x;
    uint n = params[0];
    float k0 = fparams[0];
    float k1 = fparams[1];
    uint s = seed[gid & 255u] ^ gid;
    {decl}
    for (uint it = 0u; it < n; ++it) {{
        {body}
    }}
    out[gid] = {red};
"""

    def _imul_src(unroll: int) -> str:
        decl = "\n    ".join(f"uint u{i} = (s + {i}u * 0x9E3779B9u) | 1u;" for i in range(unroll))
        body = "\n        ".join(f"u{i} = u{i} * m + c;" for i in range(unroll))
        red = " ^ ".join(f"u{i}" for i in range(unroll))
        return f"""
    uint gid = thread_position_in_grid.x;
    uint n = params[0];
    uint m = params[1] | 1u;
    uint c = params[2];
    uint s = seed[gid & 255u] ^ gid;
    {decl}
    for (uint it = 0u; it < n; ++it) {{
        {body}
    }}
    out[gid] = float(({red}) & 0xFFFFu);
"""

    # Unfused pure XOR (16-reg irreducible GF(2) lattice, 8-way ILP, zero shifted-iadd fusion)
    src_xor32_16 = """
    uint gid = thread_position_in_grid.x;
    uint n = params[0];
    uint s = seed[gid & 255u] ^ gid;
    uint u0 = s ^ 0x11111111u, u1 = s ^ 0x22222222u, u2 = s ^ 0x33333333u, u3 = s ^ 0x44444444u;
    uint u4 = s ^ 0x55555555u, u5 = s ^ 0x66666666u, u6 = s ^ 0x77777777u, u7 = s ^ 0x88888888u;
    uint u8 = s ^ 0x99999999u, u9 = s ^ 0xAAAAAAAAu, u10 = s ^ 0xBBBBBBBBu, u11 = s ^ 0xCCCCCCCCu;
    uint u12 = s ^ 0xDDDDDDDDu, u13 = s ^ 0xEEEEEEEEu, u14 = s ^ 0x12345678u, u15 = s ^ 0x87654321u;
    for (uint it = 0u; it < n; ++it) {
        u0 ^= u8;  u1 ^= u9;  u2 ^= u10; u3 ^= u11;
        u4 ^= u12; u5 ^= u13; u6 ^= u14; u7 ^= u15;
        u8 ^= u1;  u9 ^= u2;  u10 ^= u3; u11 ^= u4;
        u12 ^= u5; u13 ^= u6; u14 ^= u7; u15 ^= u0;
    }
    uint r = (u0^u1^u2^u3) ^ (u4^u5^u6^u7) ^ (u8^u9^u10^u11) ^ (u12^u13^u14^u15);
    out[gid] = float(r & 0xFFFFu);
"""

    # Unfused pure IADD (16-reg Fibonacci lattice, 8-way ILP, zero shifted-iadd fusion)
    src_iadd32_16 = """
    uint gid = thread_position_in_grid.x;
    uint n = params[0];
    uint s = seed[gid & 255u] ^ gid;
    uint u0 = s + 1u, u1 = s + 3u, u2 = s + 5u, u3 = s + 7u;
    uint u4 = s + 11u, u5 = s + 13u, u6 = s + 17u, u7 = s + 19u;
    uint u8 = s + 23u, u9 = s + 29u, u10 = s + 31u, u11 = s + 37u;
    uint u12 = s + 41u, u13 = s + 43u, u14 = s + 47u, u15 = s + 53u;
    for (uint it = 0u; it < n; ++it) {
        u0 += u8;  u1 += u9;  u2 += u10; u3 += u11;
        u4 += u12; u5 += u13; u6 += u14; u7 += u15;
        u8 += u1;  u9 += u2;  u10 += u3; u11 += u4;
        u12 += u5; u13 += u6; u14 += u7; u15 += u0;
    }
    uint r = (u0+u1+u2+u3) ^ (u4+u5+u6+u7) ^ (u8+u9+u10+u11) ^ (u12+u13+u14+u15);
    out[gid] = float(r & 0xFFFFu);
"""

    # TG-SRAM Regime A: conflict-free coalesced unit-stride tile staging (0 bank conflicts)
    src_tg_coalesced_8 = """
    uint gid = thread_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint n = params[0];
    threadgroup uint tg[512];
    tg[lid] = seed[lid] ^ (lid * 2654435761u);
    tg[lid + 256u] = seed[(lid + 137u) & 255u] ^ ((lid + 256u) * 2654435761u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = lid & 31u;
    uint s0 = 0u, s1 = 1u, s2 = 2u, s3 = 3u, s4 = 4u, s5 = 5u, s6 = 6u, s7 = 7u;
    for (uint it = 0u; it < n; ++it) {
        uint b = (it & 1u) << 8u;
        s0 += tg[b + lane + 0u];   s1 += tg[b + lane + 32u];
        s2 += tg[b + lane + 64u];  s3 += tg[b + lane + 96u];
        s4 += tg[b + lane + 128u]; s5 += tg[b + lane + 160u];
        s6 += tg[b + lane + 192u]; s7 += tg[b + lane + 224u];
    }
    out[gid] = float((s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7) & 0xFFFFu);
"""

    # Distinct-word 2-way bank conflict control (same bank mod 32, distinct words -> no broadcast)
    src_tg_2way_real_8 = """
    uint gid = thread_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint n = params[0];
    threadgroup uint tg[1024];
    for (uint j = 0u; j < 4u; ++j) {
        tg[j * 256u + lid] = seed[(lid + j * 53u) & 255u] ^ ((j * 256u + lid) * 2654435761u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint idx = ((lid & 15u) << 1u) + (((lid >> 4u) & 1u) << 5u);
    uint s0 = 0u, s1 = 1u, s2 = 2u, s3 = 3u, s4 = 4u, s5 = 5u, s6 = 6u, s7 = 7u;
    for (uint it = 0u; it < n; ++it) {
        uint b = (it & 1u) << 9u;
        s0 += tg[b + idx + 0u];   s1 += tg[b + idx + 64u];
        s2 += tg[b + idx + 128u]; s3 += tg[b + idx + 192u];
        s4 += tg[b + idx + 256u]; s5 += tg[b + idx + 320u];
        s6 += tg[b + idx + 384u]; s7 += tg[b + idx + 448u];
    }
    out[gid] = float((s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7) & 0xFFFFu);
"""

    # Distinct-word 4-way bank conflict control (4 distinct words in same bank mod 32)
    src_tg_4way_real_8 = """
    uint gid = thread_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint n = params[0];
    threadgroup uint tg[2048];
    for (uint j = 0u; j < 8u; ++j) {
        tg[j * 256u + lid] = seed[(lid + j * 41u) & 255u] ^ ((j * 256u + lid) * 2654435761u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint idx = ((lid & 7u) << 2u) + (((lid >> 3u) & 3u) << 5u);
    uint s0 = 0u, s1 = 1u, s2 = 2u, s3 = 3u, s4 = 4u, s5 = 5u, s6 = 6u, s7 = 7u;
    for (uint it = 0u; it < n; ++it) {
        uint b = (it & 1u) << 10u;
        s0 += tg[b + idx + 0u];   s1 += tg[b + idx + 128u];
        s2 += tg[b + idx + 256u]; s3 += tg[b + idx + 384u];
        s4 += tg[b + idx + 512u]; s5 += tg[b + idx + 640u];
        s6 += tg[b + idx + 768u]; s7 += tg[b + idx + 896u];
    }
    out[gid] = float((s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7) & 0xFFFFu);
"""

    # TG-SRAM Regime B1: provably 0-mod-32-bank-conflict non-coalesced permutation gather (gcd(17, 32) == 1)
    src_tg_perm_gather_8 = """
    uint gid = thread_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint n = params[0];
    threadgroup uint tg[512];
    tg[lid] = seed[lid] ^ (lid * 2654435761u);
    tg[lid + 256u] = seed[(lid + 137u) & 255u] ^ ((lid + 256u) * 2654435761u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint p0 = (lid * 17u + 11u) & 255u;
    uint p1 = (lid * 17u + 37u) & 255u;
    uint p2 = (lid * 17u + 73u) & 255u;
    uint p3 = (lid * 17u + 109u) & 255u;
    uint p4 = (lid * 17u + 149u) & 255u;
    uint p5 = (lid * 17u + 181u) & 255u;
    uint p6 = (lid * 17u + 211u) & 255u;
    uint p7 = (lid * 17u + 241u) & 255u;
    uint s0 = 0u, s1 = 1u, s2 = 2u, s3 = 3u, s4 = 4u, s5 = 5u, s6 = 6u, s7 = 7u;
    for (uint it = 0u; it < n; ++it) {
        uint b = (it & 1u) << 8u;
        uint x = (it * 17u) & 255u;
        s0 += tg[b + (p0 ^ x)]; s1 += tg[b + (p1 ^ x)];
        s2 += tg[b + (p2 ^ x)]; s3 += tg[b + (p3 ^ x)];
        s4 += tg[b + (p4 ^ x)]; s5 += tg[b + (p5 ^ x)];
        s6 += tg[b + (p6 ^ x)]; s7 += tg[b + (p7 ^ x)];
    }
    out[gid] = float((s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7) & 0xFFFFu);
"""

    # TG-SRAM Regime B2: TRUE i.i.d. PRNG random LUT gather (birthday-paradox ~3.1-3.5 distinct words/bank)
    src_tg_lut_gather_rand_8 = """
    uint gid = thread_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint n = params[0];
    threadgroup uint tg[512];
    tg[lid] = seed[lid] ^ (lid * 2654435761u);
    tg[lid + 256u] = seed[(lid + 137u) & 255u] ^ ((lid + 256u) * 2654435761u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint p0 = seed[(lid + 11u) & 255u] & 255u;
    uint p1 = seed[(lid + 37u) & 255u] & 255u;
    uint p2 = seed[(lid + 73u) & 255u] & 255u;
    uint p3 = seed[(lid + 109u) & 255u] & 255u;
    uint p4 = seed[(lid + 149u) & 255u] & 255u;
    uint p5 = seed[(lid + 181u) & 255u] & 255u;
    uint p6 = seed[(lid + 211u) & 255u] & 255u;
    uint p7 = seed[(lid + 241u) & 255u] & 255u;
    uint s0 = 0u, s1 = 1u, s2 = 2u, s3 = 3u, s4 = 4u, s5 = 5u, s6 = 6u, s7 = 7u;
    for (uint it = 0u; it < n; ++it) {
        uint b = (it & 1u) << 8u;
        uint x = (it * 17u) & 255u;
        s0 += tg[b + (p0 ^ x)]; s1 += tg[b + (p1 ^ x)];
        s2 += tg[b + (p2 ^ x)]; s3 += tg[b + (p3 ^ x)];
        s4 += tg[b + (p4 ^ x)]; s5 += tg[b + (p5 ^ x)];
        s6 += tg[b + (p6 ^ x)]; s7 += tg[b + (p7 ^ x)];
    }
    out[gid] = float((s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7) & 0xFFFFu);
"""

    # CVT_U8 XOR-sink control (cvt + 1.0 XOR32/byte; upper bound, NOT zero-ALU k=0!)
    src_cvt_xor_sink_8 = """
    uint gid = thread_position_in_grid.x;
    uint n = params[0];
    uint m = params[1];
    uint r0 = seed[gid & 255u] ^ gid;
    uint r1 = seed[(gid + 97u) & 255u] ^ (gid * 3u);
    uint x0 = r0 ^ 1u, x1 = r0 ^ 2u, x2 = r0 ^ 3u, x3 = r0 ^ 4u;
    uint x4 = r1 ^ 5u, x5 = r1 ^ 6u, x6 = r1 ^ 7u, x7 = r1 ^ 8u;
    for (uint it = 0u; it < n; ++it) {
        x0 ^= as_type<uint>(float(uchar(r0)));
        x1 ^= as_type<uint>(float(uchar(r0 >> 8u)));
        x2 ^= as_type<uint>(float(uchar(r0 >> 16u)));
        x3 ^= as_type<uint>(float(uchar(r0 >> 24u)));
        x4 ^= as_type<uint>(float(uchar(r1)));
        x5 ^= as_type<uint>(float(uchar(r1 >> 8u)));
        x6 ^= as_type<uint>(float(uchar(r1 >> 16u)));
        x7 ^= as_type<uint>(float(uchar(r1 >> 24u)));
        r0 += m;
        r1 += m;
    }
    out[gid] = float((x0 ^ x1 ^ x2 ^ x3 ^ x4 ^ x5 ^ x6 ^ x7) & 0xFFFFu);
"""

    # CVT_U8 matched-FMA 3-point sweep k in {1, 2, 3} FP32 FMAs/byte with thread-varying accumulators
    src_cvt_k1_fma_8 = """
    uint gid = thread_position_in_grid.x;
    uint n = params[0];
    uint m = params[1];
    float k0 = fparams[0];
    uint r0 = seed[gid & 255u] ^ gid;
    uint r1 = seed[(gid + 97u) & 255u] ^ (gid * 3u);
    float fs = float(r0 & 255u) * 0.00390625f;
    float a0 = fs + 0.01f, a1 = fs + 0.02f, a2 = fs + 0.03f, a3 = fs + 0.04f;
    float a4 = fs + 0.05f, a5 = fs + 0.06f, a6 = fs + 0.07f, a7 = fs + 0.08f;
    for (uint it = 0u; it < n; ++it) {
        a0 = fma(float(uchar(r0)), k0, a0);
        a1 = fma(float(uchar(r0 >> 8u)), k0, a1);
        a2 = fma(float(uchar(r0 >> 16u)), k0, a2);
        a3 = fma(float(uchar(r0 >> 24u)), k0, a3);
        a4 = fma(float(uchar(r1)), k0, a4);
        a5 = fma(float(uchar(r1 >> 8u)), k0, a5);
        a6 = fma(float(uchar(r1 >> 16u)), k0, a6);
        a7 = fma(float(uchar(r1 >> 24u)), k0, a7);
        r0 += m;
        r1 += m;
    }
    out[gid] = (a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7) * 1e-4f;
"""

    src_cvt_k2_fma_8 = """
    uint gid = thread_position_in_grid.x;
    uint n = params[0];
    uint m = params[1];
    float k0 = fparams[0];
    float k1 = fparams[1];
    uint r0 = seed[gid & 255u] ^ gid;
    uint r1 = seed[(gid + 97u) & 255u] ^ (gid * 3u);
    float fs = float(r0 & 255u) * 0.00390625f;
    float a0 = fs + 0.01f, a1 = fs + 0.02f, a2 = fs + 0.03f, a3 = fs + 0.04f;
    float a4 = fs + 0.05f, a5 = fs + 0.06f, a6 = fs + 0.07f, a7 = fs + 0.08f;
    float b0 = fs + 0.11f, b1 = fs + 0.21f, b2 = fs + 0.31f, b3 = fs + 0.41f;
    float b4 = fs + 0.51f, b5 = fs + 0.61f, b6 = fs + 0.71f, b7 = fs + 0.81f;
    for (uint it = 0u; it < n; ++it) {
        a0 = fma(float(uchar(r0)), k0, a0);
        a1 = fma(float(uchar(r0 >> 8u)), k0, a1);
        a2 = fma(float(uchar(r0 >> 16u)), k0, a2);
        a3 = fma(float(uchar(r0 >> 24u)), k0, a3);
        a4 = fma(float(uchar(r1)), k0, a4);
        a5 = fma(float(uchar(r1 >> 8u)), k0, a5);
        a6 = fma(float(uchar(r1 >> 16u)), k0, a6);
        a7 = fma(float(uchar(r1 >> 24u)), k0, a7);
        b0 = fma(b0, k0, k1); b1 = fma(b1, k0, k1); b2 = fma(b2, k0, k1); b3 = fma(b3, k0, k1);
        b4 = fma(b4, k0, k1); b5 = fma(b5, k0, k1); b6 = fma(b6, k0, k1); b7 = fma(b7, k0, k1);
        r0 += m;
        r1 += m;
    }
    out[gid] = (a0+a1+a2+a3+a4+a5+a6+a7)*1e-4f + (b0+b1+b2+b3+b4+b5+b6+b7);
"""

    src_cvt_k3_fma_8 = """
    uint gid = thread_position_in_grid.x;
    uint n = params[0];
    uint m = params[1];
    float k0 = fparams[0];
    float k1 = fparams[1];
    uint r0 = seed[gid & 255u] ^ gid;
    uint r1 = seed[(gid + 97u) & 255u] ^ (gid * 3u);
    float fs = float(r0 & 255u) * 0.00390625f;
    float a0 = fs + 0.01f, a1 = fs + 0.02f, a2 = fs + 0.03f, a3 = fs + 0.04f;
    float a4 = fs + 0.05f, a5 = fs + 0.06f, a6 = fs + 0.07f, a7 = fs + 0.08f;
    float b0 = fs + 0.11f, b1 = fs + 0.21f, b2 = fs + 0.31f, b3 = fs + 0.41f;
    float b4 = fs + 0.51f, b5 = fs + 0.61f, b6 = fs + 0.71f, b7 = fs + 0.81f;
    for (uint it = 0u; it < n; ++it) {
        a0 = fma(float(uchar(r0)), k0, a0);
        a1 = fma(float(uchar(r0 >> 8u)), k0, a1);
        a2 = fma(float(uchar(r0 >> 16u)), k0, a2);
        a3 = fma(float(uchar(r0 >> 24u)), k0, a3);
        a4 = fma(float(uchar(r1)), k0, a4);
        a5 = fma(float(uchar(r1 >> 8u)), k0, a5);
        a6 = fma(float(uchar(r1 >> 16u)), k0, a6);
        a7 = fma(float(uchar(r1 >> 24u)), k0, a7);
        b0 = fma(b0, k0, k1); b1 = fma(b1, k0, k1); b2 = fma(b2, k0, k1); b3 = fma(b3, k0, k1);
        b4 = fma(b4, k0, k1); b5 = fma(b5, k0, k1); b6 = fma(b6, k0, k1); b7 = fma(b7, k0, k1);
        a0 = fma(a0, k0, k1); a1 = fma(a1, k0, k1); a2 = fma(a2, k0, k1); a3 = fma(a3, k0, k1);
        a4 = fma(a4, k0, k1); a5 = fma(a5, k0, k1); a6 = fma(a6, k0, k1); a7 = fma(a7, k0, k1);
        r0 += m;
        r1 += m;
    }
    out[gid] = (a0+a1+a2+a3+a4+a5+a6+a7)*1e-4f + (b0+b1+b2+b3+b4+b5+b6+b7);
"""

    def _dual_fma_imul(unroll: int) -> str:
        decl_f = "\n    ".join(f"float a{i} = float((s + {i}u) & 255u) * 0.00390625f;" for i in range(unroll))
        decl_u = "\n    ".join(f"uint u{i} = (s + {i}u * 0x9E3779B9u) | 1u;" for i in range(unroll))
        body = "\n        ".join(f"a{i} = fma(a{i}, k0, k1); u{i} = u{i} * m + c;" for i in range(unroll))
        red_f = " + ".join(f"a{i}" for i in range(unroll))
        red_u = " ^ ".join(f"u{i}" for i in range(unroll))
        return f"""
    uint gid = thread_position_in_grid.x;
    uint n = params[0];
    uint m = params[1] | 1u;
    uint c = params[2];
    float k0 = fparams[0];
    float k1 = fparams[1];
    uint s = seed[gid & 255u] ^ gid;
    {decl_f}
    {decl_u}
    for (uint it = 0u; it < n; ++it) {{
        {body}
    }}
    out[gid] = ({red_f}) + float(({red_u}) & 255u) * 1e-4f;
"""

    src_dual_fma_xor_16 = """
    uint gid = thread_position_in_grid.x;
    uint n = params[0];
    float k0 = fparams[0];
    float k1 = fparams[1];
    uint s = seed[gid & 255u] ^ gid;
    float fs = float(s & 255u) * 0.00390625f;
    float a0=fs+0.1f,a1=fs+0.2f,a2=fs+0.3f,a3=fs+0.4f,a4=fs+0.5f,a5=fs+0.6f,a6=fs+0.7f,a7=fs+0.8f;
    float a8=fs+0.11f,a9=fs+0.21f,a10=fs+0.31f,a11=fs+0.41f,a12=fs+0.51f,a13=fs+0.61f,a14=fs+0.71f,a15=fs+0.81f;
    uint u0=s^0x11111111u,u1=s^0x22222222u,u2=s^0x33333333u,u3=s^0x44444444u;
    uint u4=s^0x55555555u,u5=s^0x66666666u,u6=s^0x77777777u,u7=s^0x88888888u;
    uint u8=s^0x99999999u,u9=s^0xAAAAAAAAu,u10=s^0xBBBBBBBBu,u11=s^0xCCCCCCCCu;
    uint u12=s^0xDDDDDDDDu,u13=s^0xEEEEEEEEu,u14=s^0x12345678u,u15=s^0x87654321u;
    for (uint it = 0u; it < n; ++it) {
        a0=fma(a0,k0,k1); u0^=u8;   a1=fma(a1,k0,k1); u1^=u9;
        a2=fma(a2,k0,k1); u2^=u10;  a3=fma(a3,k0,k1); u3^=u11;
        a4=fma(a4,k0,k1); u4^=u12;  a5=fma(a5,k0,k1); u5^=u13;
        a6=fma(a6,k0,k1); u6^=u14;  a7=fma(a7,k0,k1); u7^=u15;
        a8=fma(a8,k0,k1); u8^=u1;   a9=fma(a9,k0,k1); u9^=u2;
        a10=fma(a10,k0,k1); u10^=u3; a11=fma(a11,k0,k1); u11^=u4;
        a12=fma(a12,k0,k1); u12^=u5; a13=fma(a13,k0,k1); u13^=u6;
        a14=fma(a14,k0,k1); u14^=u7; a15=fma(a15,k0,k1); u15^=u0;
    }
    uint r = (u0^u1^u2^u3)^(u4^u5^u6^u7)^(u8^u9^u10^u11)^(u12^u13^u14^u15);
    out[gid] = (a0+a1+a2+a3+a4+a5+a6+a7+a8+a9+a10+a11+a12+a13+a14+a15) + float(r & 255u)*1e-4f;
"""

    src_dual_fma_lsu_coal_8 = """
    uint gid = thread_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint n = params[0];
    float k0 = fparams[0];
    float k1 = fparams[1];
    threadgroup uint tg[512];
    tg[lid] = seed[lid] ^ (lid * 2654435761u);
    tg[lid + 256u] = seed[(lid + 137u) & 255u] ^ ((lid + 256u) * 2654435761u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = lid & 31u;
    float fs = float((seed[gid & 255u] ^ gid) & 255u) * 0.00390625f;
    float a0=fs+0.1f,a1=fs+0.2f,a2=fs+0.3f,a3=fs+0.4f,a4=fs+0.5f,a5=fs+0.6f,a6=fs+0.7f,a7=fs+0.8f;
    uint s0=0u,s1=1u,s2=2u,s3=3u,s4=4u,s5=5u,s6=6u,s7=7u;
    for (uint it = 0u; it < n; ++it) {
        uint b = (it & 1u) << 8u;
        s0 += tg[b + lane + 0u];   a0 = fma(a0, k0, k1);
        s1 += tg[b + lane + 32u];  a1 = fma(a1, k0, k1);
        s2 += tg[b + lane + 64u];  a2 = fma(a2, k0, k1);
        s3 += tg[b + lane + 96u];  a3 = fma(a3, k0, k1);
        s4 += tg[b + lane + 128u]; a4 = fma(a4, k0, k1);
        s5 += tg[b + lane + 160u]; a5 = fma(a5, k0, k1);
        s6 += tg[b + lane + 192u]; a6 = fma(a6, k0, k1);
        s7 += tg[b + lane + 224u]; a7 = fma(a7, k0, k1);
    }
    out[gid] = (a0+a1+a2+a3+a4+a5+a6+a7) + float((s0^s1^s2^s3^s4^s5^s6^s7) & 255u) * 1e-4f;
"""

    src_dual_imul_lsu_coal_8 = """
    uint gid = thread_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint n = params[0];
    uint m = params[1] | 1u;
    uint c = params[2];
    threadgroup uint tg[512];
    tg[lid] = seed[lid] ^ (lid * 2654435761u);
    tg[lid + 256u] = seed[(lid + 137u) & 255u] ^ ((lid + 256u) * 2654435761u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = lid & 31u;
    uint u0=lid+1u,u1=lid+2u,u2=lid+3u,u3=lid+4u,u4=lid+5u,u5=lid+6u,u6=lid+7u,u7=lid+8u;
    uint s0=0u,s1=1u,s2=2u,s3=3u,s4=4u,s5=5u,s6=6u,s7=7u;
    for (uint it = 0u; it < n; ++it) {
        uint b = (it & 1u) << 8u;
        s0 += tg[b + lane + 0u];   u0 = u0 * m + c;
        s1 += tg[b + lane + 32u];  u1 = u1 * m + c;
        s2 += tg[b + lane + 64u];  u2 = u2 * m + c;
        s3 += tg[b + lane + 96u];  u3 = u3 * m + c;
        s4 += tg[b + lane + 128u]; u4 = u4 * m + c;
        s5 += tg[b + lane + 160u]; u5 = u5 * m + c;
        s6 += tg[b + lane + 192u]; u6 = u6 * m + c;
        s7 += tg[b + lane + 224u]; u7 = u7 * m + c;
    }
    out[gid] = float(((s0^s1^s2^s3^s4^s5^s6^s7) ^ (u0^u1^u2^u3^u4^u5^u6^u7)) & 0xFFFFu);
"""

    src_dual_fma_perm_gather_8 = """
    uint gid = thread_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint n = params[0];
    float k0 = fparams[0];
    float k1 = fparams[1];
    threadgroup uint tg[512];
    tg[lid] = seed[lid] ^ (lid * 2654435761u);
    tg[lid + 256u] = seed[(lid + 137u) & 255u] ^ ((lid + 256u) * 2654435761u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint p0 = (lid * 17u + 11u) & 255u;
    uint p1 = (lid * 17u + 37u) & 255u;
    uint p2 = (lid * 17u + 73u) & 255u;
    uint p3 = (lid * 17u + 109u) & 255u;
    uint p4 = (lid * 17u + 149u) & 255u;
    uint p5 = (lid * 17u + 181u) & 255u;
    uint p6 = (lid * 17u + 211u) & 255u;
    uint p7 = (lid * 17u + 241u) & 255u;
    float fs = float((seed[gid & 255u] ^ gid) & 255u) * 0.00390625f;
    float a0=fs+0.1f,a1=fs+0.2f,a2=fs+0.3f,a3=fs+0.4f,a4=fs+0.5f,a5=fs+0.6f,a6=fs+0.7f,a7=fs+0.8f;
    uint s0=0u,s1=1u,s2=2u,s3=3u,s4=4u,s5=5u,s6=6u,s7=7u;
    for (uint it = 0u; it < n; ++it) {
        uint b = (it & 1u) << 8u;
        uint x = (it * 17u) & 255u;
        s0 += tg[b + (p0 ^ x)]; a0 = fma(a0, k0, k1);
        s1 += tg[b + (p1 ^ x)]; a1 = fma(a1, k0, k1);
        s2 += tg[b + (p2 ^ x)]; a2 = fma(a2, k0, k1);
        s3 += tg[b + (p3 ^ x)]; a3 = fma(a3, k0, k1);
        s4 += tg[b + (p4 ^ x)]; a4 = fma(a4, k0, k1);
        s5 += tg[b + (p5 ^ x)]; a5 = fma(a5, k0, k1);
        s6 += tg[b + (p6 ^ x)]; a6 = fma(a6, k0, k1);
        s7 += tg[b + (p7 ^ x)]; a7 = fma(a7, k0, k1);
    }
    out[gid] = (a0+a1+a2+a3+a4+a5+a6+a7) + float((s0^s1^s2^s3^s4^s5^s6^s7) & 255u) * 1e-4f;
"""

    src_dual_fma_lut_gather_rand_8 = """
    uint gid = thread_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint n = params[0];
    float k0 = fparams[0];
    float k1 = fparams[1];
    threadgroup uint tg[512];
    tg[lid] = seed[lid] ^ (lid * 2654435761u);
    tg[lid + 256u] = seed[(lid + 137u) & 255u] ^ ((lid + 256u) * 2654435761u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint p0 = seed[(lid + 11u) & 255u] & 255u;
    uint p1 = seed[(lid + 37u) & 255u] & 255u;
    uint p2 = seed[(lid + 73u) & 255u] & 255u;
    uint p3 = seed[(lid + 109u) & 255u] & 255u;
    uint p4 = seed[(lid + 149u) & 255u] & 255u;
    uint p5 = seed[(lid + 181u) & 255u] & 255u;
    uint p6 = seed[(lid + 211u) & 255u] & 255u;
    uint p7 = seed[(lid + 241u) & 255u] & 255u;
    float fs = float((seed[gid & 255u] ^ gid) & 255u) * 0.00390625f;
    float a0=fs+0.1f,a1=fs+0.2f,a2=fs+0.3f,a3=fs+0.4f,a4=fs+0.5f,a5=fs+0.6f,a6=fs+0.7f,a7=fs+0.8f;
    uint s0=0u,s1=1u,s2=2u,s3=3u,s4=4u,s5=5u,s6=6u,s7=7u;
    for (uint it = 0u; it < n; ++it) {
        uint b = (it & 1u) << 8u;
        uint x = (it * 17u) & 255u;
        s0 += tg[b + (p0 ^ x)]; a0 = fma(a0, k0, k1);
        s1 += tg[b + (p1 ^ x)]; a1 = fma(a1, k0, k1);
        s2 += tg[b + (p2 ^ x)]; a2 = fma(a2, k0, k1);
        s3 += tg[b + (p3 ^ x)]; a3 = fma(a3, k0, k1);
        s4 += tg[b + (p4 ^ x)]; a4 = fma(a4, k0, k1);
        s5 += tg[b + (p5 ^ x)]; a5 = fma(a5, k0, k1);
        s6 += tg[b + (p6 ^ x)]; a6 = fma(a6, k0, k1);
        s7 += tg[b + (p7 ^ x)]; a7 = fma(a7, k0, k1);
    }
    out[gid] = (a0+a1+a2+a3+a4+a5+a6+a7) + float((s0^s1^s2^s3^s4^s5^s6^s7) & 255u) * 1e-4f;
"""

    return {
        "fma32_8": (_fma_src(8), 8),
        "fma32_16": (_fma_src(16), 16),
        "imul32_8": (_imul_src(8), 8),
        "xor32_16": (src_xor32_16, 16),
        "iadd32_16": (src_iadd32_16, 16),
        "tg_lsu_coalesced_8": (src_tg_coalesced_8, 8),
        "tg_lsu_2way_real_8": (src_tg_2way_real_8, 8),
        "tg_lsu_4way_real_8": (src_tg_4way_real_8, 8),
        "tg_lsu_perm_gather_8": (src_tg_perm_gather_8, 8),
        "tg_lsu_lut_gather_rand_8": (src_tg_lut_gather_rand_8, 8),
        "cvt_u8_xor_sink_8": (src_cvt_xor_sink_8, 8),
        "cvt_u8_k1_fma_8": (src_cvt_k1_fma_8, 8),
        "cvt_u8_k2_fma_8": (src_cvt_k2_fma_8, 8),
        "cvt_u8_k3_fma_8": (src_cvt_k3_fma_8, 8),
        "dual_fma_imul_8": (_dual_fma_imul(8), 8),
        "dual_fma_xor_16": (src_dual_fma_xor_16, 16),
        "dual_fma_lsu_coal_8": (src_dual_fma_lsu_coal_8, 8),
        "dual_imul_lsu_coal_8": (src_dual_imul_lsu_coal_8, 8),
        "dual_fma_perm_gather_8": (src_dual_fma_perm_gather_8, 8),
        "dual_fma_lut_gather_rand_8": (src_dual_fma_lut_gather_rand_8, 8),
    }


AGX_PIPE_PROBE_SOURCES: dict[str, tuple[str, int]] = _build_agx_pipe_probe_sources()
_AGX_PIPE_KERNELS: dict[str, Any] = {}


def _inspect_agx_pipe_macho_metadata(
    sources: Mapping[str, tuple[str, int]],
) -> dict[str, dict[str, Any]]:
    """Compile each AGX pipe probe via `spill_guard` to extract true Mach-O `spill_bytes` (`f14`) & `f0_regs`."""
    from . import spill_guard as sg  # noqa: PLC0415

    host = sg.detect_host_metal_info()
    if not host.available:
        return {
            name: {
                "compile_ok": False,
                "spill_bytes": None,
                "f0_regs": None,
                "max_threads": None,
                "tg_sram_bytes": None,
                "text_bytes": None,
                "error": "Metal offline compiler unavailable",
            }
            for name in sources
        }

    bridge = sg._get_bridge()
    out: dict[str, dict[str, Any]] = {}
    for name, (src, _) in sources.items():
        fn_name = f"fs_probe_agx_pipe_{name}"
        full_msl = f"""{_AGX_PIPE_HEADER}
kernel void {fn_name}(
    const device uint* seed [[buffer(0)]],
    const device uint* params [[buffer(1)]],
    const device float* fparams [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{
{src}
}}
"""
        comp = bridge.compile_to_archive(full_msl, fn_name, math_mode="fast")
        if not comp.get("ok"):
            out[name] = {
                "compile_ok": False,
                "spill_bytes": None,
                "f0_regs": None,
                "max_threads": None,
                "tg_sram_bytes": None,
                "text_bytes": None,
                "error": str(comp.get("error", ""))[:200],
            }
            continue
        meta = sg.parse_agx_binary_metadata(comp["archive_bytes"])
        f0 = meta.inner_fields.get(0)
        out[name] = {
            "compile_ok": True,
            "spill_bytes": int(meta.stack_spill_bytes),
            "f0_regs": int(f0) if f0 is not None else None,
            "max_threads": int(comp["max_threads"]),
            "tg_sram_bytes": int(comp["tg_sram_bytes"]),
            "text_bytes": int(meta.text_bytes),
        }
    return out


def _build_agx_pipe_kernel(name: str) -> Any:
    """Compile and cache one register-resident AGX execution-pipe probe kernel."""
    import mlx.core as mx  # noqa: PLC0415

    if name not in AGX_PIPE_PROBE_SOURCES:
        raise ValueError(f"Unknown AGX pipe probe {name!r}; expected one of {sorted(AGX_PIPE_PROBE_SOURCES)}")
    kern = _AGX_PIPE_KERNELS.get(name)
    if kern is None:
        src, _ = AGX_PIPE_PROBE_SOURCES[name]
        kern = mx.fast.metal_kernel(
            name=f"fs_probe_agx_pipe_{name}",
            input_names=["seed", "params", "fparams"],
            output_names=["out"],
            header=_AGX_PIPE_HEADER,
            source=src,
            ensure_row_contiguous=True,
        )
        _AGX_PIPE_KERNELS[name] = kern
    return kern


def _nominal_gpu_clock_ghz(gpu_generation: str) -> float:
    gen = str(gpu_generation or "").lower()
    if gen == "apple9":
        return 1.58
    if gen == "apple10":
        return 1.62
    if gen == "apple11":
        return 1.72
    return 1.50


def measure_agx_pipe_ceilings(
    *,
    host: Mapping[str, Any] | None = None,
    iters_triplet: tuple[int, int, int] = (2048, 4096, 8192),
    iters_pair: tuple[int, int] | None = None,
    reps: int = 7,
    dvfs_prewarm_ms: float = 250.0,
    collect_agx_telemetry: bool = True,
) -> dict[str, Any]:
    """Measure V2 unconfounded 5-pipe AGX execution roofs & pairwise contention (`agx_pipes_v2`).

    Enforces:
      - Pre-prewarm quiescence capture (`read_agx_performance_stats` BEFORE `gpu_dvfs_prewarm`).
      - Real Mach-O binary inspection (`spill_bytes` via `f14`, `f0_regs`, `max_threads`, `text_bytes`).
      - Per-kernel `AgxTelemetryWindow` active MHz (`clock_lc_per_op`) + 3-point ABBA slope-drift check.
      - Backwards-compatible V1 kernel aliases so `fast_codecs.agx_pipe_roofline.pipe_profile_from_probe_json`
        consumes the emitted JSON directly.
    """
    import platform  # noqa: PLC0415
    import statistics  # noqa: PLC0415
    import mlx.core as mx  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from .spill_guard import detect_host_metal_info  # noqa: PLC0415

    # 1. Capture quiescence BEFORE any GPU prewarm or telemetry warmup
    pre_perf = read_agx_performance_stats() or {}
    pre_perf_summary = {
        "device_utilization_pct": pre_perf.get("device_utilization_pct"),
        "renderer_utilization_pct": pre_perf.get("renderer_utilization_pct"),
        "tiler_utilization_pct": pre_perf.get("tiler_utilization_pct"),
    }

    hw = dict(probe_host_hardware() if host is None else host)
    metal_info = detect_host_metal_info()
    gpu_gen = str(metal_info.gpu_generation or hw.get("gpu_family") or "unknown").lower()
    gpu_cores = int(hw.get("gpu_cores") or (20 if gpu_gen == "apple9" else 10))
    clock_ghz = _nominal_gpu_clock_ghz(gpu_gen)
    nom_mlc_per_us = (gpu_cores * 128.0 * clock_ghz) / 1000.0

    if iters_pair is not None:
        n1, n2 = int(iters_pair[0]), int(iters_pair[1])
        n0 = max(1, n1 // 2)
    else:
        n0, n1, n2 = int(iters_triplet[0]), int(iters_triplet[1]), int(iters_triplet[2])
    if not (0 < n0 < n1 < n2):
        raise ValueError(f"iters_triplet must satisfy 0 < n0 < n1 < n2, got {(n0, n1, n2)!r}")
    n_lo_delta = n1 - n0
    n_hi_delta = n2 - n1
    tg = 256
    n_threads = gpu_cores * 64 * tg
    n_reps = max(3, int(reps))

    # 2. Extract real Mach-O spill & register metadata via spill_guard
    macho_map = _inspect_agx_pipe_macho_metadata(AGX_PIPE_PROBE_SOURCES)

    if collect_agx_telemetry:
        warm_agx_telemetry()
    if dvfs_prewarm_ms > 0.0:
        gpu_dvfs_prewarm(float(dvfs_prewarm_ms))

    seed_np = _make_agx_pipe_seed_table()
    gather_collision_stats = _compute_agx_gather_collision_stats(seed_np)
    seed = mx.array(seed_np, dtype=mx.uint32)
    fparams = mx.array([0.999987, 0.000123], dtype=mx.float32)
    p_arrs = {
        n: mx.array([n, 0x9E3779B1, 0xA5A5A5A5], dtype=mx.uint32)
        for n in (n0, n1, n2)
    }
    mx.eval(seed, fparams, *p_arrs.values())

    kernels_out: dict[str, Any] = {}
    agx_summary: dict[str, Any] | None = None
    agx_win = AgxTelemetryWindow().start() if collect_agx_telemetry else None
    try:
        for name, (_, ops_per_iter) in AGX_PIPE_PROBE_SOURCES.items():
            kern = _build_agx_pipe_kernel(name)
            for _ in range(2):
                (y,) = kern(  # guard: allow-fp32 (offline synthetic AGX pipe micro-probe)
                    inputs=[seed, p_arrs[n1], fparams],
                    grid=(n_threads, 1, 1),
                    threadgroup=(tg, 1, 1),
                    output_shapes=[(n_threads,)],
                    output_dtypes=[mx.float32],
                )
                mx.eval(y)

            k_win = AgxTelemetryWindow().start() if collect_agx_telemetry else None
            samples: dict[int, list[float]] = {n0: [], n1: [], n2: []}
            try:
                for rep in range(n_reps):
                    seq = (n0, n1, n2) if (rep % 2 == 0) else (n2, n1, n0)
                    for n in seq:
                        t0 = time.perf_counter()
                        (y,) = kern(  # guard: allow-fp32 (offline synthetic AGX pipe micro-probe)
                            inputs=[seed, p_arrs[n], fparams],
                            grid=(n_threads, 1, 1),
                            threadgroup=(tg, 1, 1),
                            output_shapes=[(n_threads,)],
                            output_dtypes=[mx.float32],
                        )
                        mx.eval(y)
                        samples[n].append((time.perf_counter() - t0) * 1e6)
            finally:
                k_tel = (k_win.stop() or {}) if k_win is not None else {}

            active_mhz = float(k_tel.get("active_mhz") or k_tel.get("peak_mhz") or (clock_ghz * 1000.0))
            peak_mhz = float(k_tel.get("peak_mhz") or active_mhz)
            act_mlc_per_us = (gpu_cores * 128.0 * (active_mhz / 1000.0)) / 1000.0

            t0_us = float(statistics.median(samples[n0]))
            t1_us = float(statistics.median(samples[n1]))
            t2_us = float(statistics.median(samples[n2]))
            dt_us = max(t2_us - t1_us, 1e-6)
            ratio_2x = t2_us / max(t1_us, 1e-9)

            total_ops_lo = float(n_threads) * float(n_lo_delta) * float(ops_per_iter)
            total_ops_hi = float(n_threads) * float(n_hi_delta) * float(ops_per_iter)
            gops_s = total_ops_hi / (dt_us * 1e3)
            gops_per_core = gops_s / float(gpu_cores)
            nom_lc_per_op = (nom_mlc_per_us * dt_us * 1e6) / total_ops_hi

            lc_lo_reps = [
                (act_mlc_per_us * max(samples[n1][r] - samples[n0][r], 1e-6) * 1e6) / total_ops_lo
                for r in range(n_reps)
            ]
            lc_hi_reps = [
                (act_mlc_per_us * max(samples[n2][r] - samples[n1][r], 1e-6) * 1e6) / total_ops_hi
                for r in range(n_reps)
            ]
            clock_lc_lo = float(statistics.median(lc_lo_reps))
            clock_lc_hi = float(statistics.median(lc_hi_reps))
            slope_drift_pct = 100.0 * (clock_lc_hi - clock_lc_lo) / max(clock_lc_lo, 1e-9)

            macho = macho_map.get(name, {})
            kernels_out[name] = {
                "compile_ok": bool(macho.get("compile_ok", False)),
                "spill_bytes": macho.get("spill_bytes"),
                "f0_regs": macho.get("f0_regs"),
                "max_threads": macho.get("max_threads"),
                "tg_sram_bytes": macho.get("tg_sram_bytes"),
                "text_bytes": macho.get("text_bytes"),
                "active_mhz": round(active_mhz, 2),
                "active_pct_peak": round(100.0 * active_mhz / max(peak_mhz, 1e-6), 2),
                "cltm_frac": k_tel.get("cltm_clamped_frac"),
                "t0_us": round(t0_us, 1),
                "t1_us": round(t1_us, 1),
                "t2_us": round(t2_us, 1),
                "dt_us": round(dt_us, 1),
                "ratio_2x": round(ratio_2x, 3),
                "slope_drift_pct": round(slope_drift_pct, 2),
                "gops_s": round(gops_s, 1),
                "gops_per_core": round(gops_per_core, 2),
                "nom_lc_per_op": round(nom_lc_per_op, 4),
                "clock_lc_2k4k": round(clock_lc_lo, 4),
                "clock_lc_per_op": round(clock_lc_hi, 4),
            }
    finally:
        if agx_win is not None:
            agx_summary = agx_win.stop()

    primary_names = tuple(AGX_PIPE_PROBE_SOURCES.keys())
    fma8_nom = float(kernels_out["fma32_8"]["nom_lc_per_op"])
    fma8_clk = float(kernels_out["fma32_8"]["clock_lc_per_op"])
    for k in primary_names:
        rec = kernels_out[k]
        rec["true_lc_per_op"] = round(float(rec["clock_lc_per_op"]) / max(fma8_clk, 1e-9), 4)

    def _clk(k: str) -> float:
        return float(kernels_out[k]["clock_lc_per_op"])

    def _pair(dual_key: str, key_a: str, key_b: str) -> tuple[float, float]:
        ta, tb, tab = _clk(key_a), _clk(key_b), _clk(dual_key)
        extra = tab - max(ta, tb)
        alpha = extra / max(min(ta, tb), 1e-9)
        return round(alpha, 4), round(extra, 4)

    alpha_fma_imul, delta_fma_imul = _pair("dual_fma_imul_8", "fma32_8", "imul32_8")
    alpha_fma_xor, delta_fma_xor = _pair("dual_fma_xor_16", "fma32_16", "xor32_16")
    alpha_fma_lsu_coal, delta_fma_lsu_coal = _pair("dual_fma_lsu_coal_8", "fma32_8", "tg_lsu_coalesced_8")
    alpha_imul_lsu_coal, delta_imul_lsu_coal = _pair("dual_imul_lsu_coal_8", "imul32_8", "tg_lsu_coalesced_8")
    alpha_fma_perm_gather, delta_fma_perm_gather = _pair("dual_fma_perm_gather_8", "fma32_8", "tg_lsu_perm_gather_8")
    alpha_fma_lut_gather_rand, delta_fma_lut_gather_rand = _pair(
        "dual_fma_lut_gather_rand_8", "fma32_8", "tg_lsu_lut_gather_rand_8"
    )

    cvt_xor_sink = _clk("cvt_u8_xor_sink_8")
    cvt_k1 = _clk("cvt_u8_k1_fma_8")
    cvt_k2 = _clk("cvt_u8_k2_fma_8")
    cvt_k3 = _clk("cvt_u8_k3_fma_8")
    cvt_slope_12 = cvt_k2 - cvt_k1
    cvt_slope_23 = cvt_k3 - cvt_k2
    cvt_extrap_12 = cvt_k1 - cvt_slope_12
    cvt_extrap_23 = cvt_k2 - 2.0 * cvt_slope_23

    max_abs_drift = round(max(abs(float(kernels_out[k]["slope_drift_pct"])) for k in primary_names), 2)
    all_zero_spill = all(
        kernels_out[k].get("compile_ok") is True and kernels_out[k].get("spill_bytes") == 0
        for k in primary_names
    )
    cltm_vals = [
        float(kernels_out[k]["cltm_frac"])
        for k in primary_names
        if kernels_out[k].get("cltm_frac") is not None
    ]
    max_cltm_frac = round(max(cltm_vals), 4) if cltm_vals else 0.0
    total_throttles = (agx_summary or {}).get("total_throttles")
    pre_dev = pre_perf_summary["device_utilization_pct"]
    pre_ren = pre_perf_summary["renderer_utilization_pct"]
    quiescent_clean = bool(
        pre_dev == 0
        and pre_ren in (0, None)
        and max_abs_drift <= 5.0
        and max_cltm_frac == 0.0
        and (total_throttles in (0, None))
        and all_zero_spill
    )
    med_active_mhz = float(statistics.median(float(kernels_out[k]["active_mhz"]) for k in primary_names))

    # Populate V1 backwards-compatibility aliases so fast_codecs.agx_pipe_roofline works directly
    for alias, src_key in _AGX_PIPE_COMPAT_ALIASES.items():
        kernels_out[alias] = dict(kernels_out[src_key])

    return {
        "schema_version": "agx_pipes_v2",
        "engine": "gpu",
        "roofline_domain": "gpu_agx_execution_pipes",
        "chip": hw.get("brand") or hw.get("chip_name") or metal_info.device_name,
        "gpu_generation": gpu_gen,
        "gpu_cores": gpu_cores,
        "macos_version": platform.mac_ver()[0],
        "mlx_version": getattr(mx, "__version__", "unknown"),
        "nom_clock_ghz": clock_ghz,
        "nom_mlc_per_us": round(nom_mlc_per_us, 4),
        "n_threads": n_threads,
        "iters_triplet": [n0, n1, n2],
        "iters_pair": [n1, n2],
        "dvfs_prewarm_ms": round(float(dvfs_prewarm_ms), 2),
        "pre_prewarm_perf_stats": pre_perf_summary,
        "gather_collision_stats": gather_collision_stats,
        "max_abs_slope_drift_pct": max_abs_drift,
        "max_cltm_clamped_frac": max_cltm_frac,
        "all_zero_spill": all_zero_spill,
        "quiescent_clean": quiescent_clean,
        "agx_telemetry": agx_summary,
        "kernels": kernels_out,
        "derived": {
            "active_clock_ghz": round(med_active_mhz / 1000.0, 3),
            "effective_clock_ghz": round(clock_ghz / max(fma8_nom, 1e-9), 3),
            "sustained_alu_clock_frac": round(1.0 / max(fma8_nom, 1e-9), 3),
            "lc_fma32": 1.0,
            "lc_fma32_8_clock": round(fma8_clk, 4),
            "lc_fma32_16_clock": round(_clk("fma32_16"), 4),
            "lc_imul32": kernels_out["imul32_8"]["true_lc_per_op"],
            "lc_xor32_16": kernels_out["xor32_16"]["true_lc_per_op"],
            "lc_iadd32_16": kernels_out["iadd32_16"]["true_lc_per_op"],
            "lc_bitop32": kernels_out["xor32_16"]["true_lc_per_op"],
            "lc_cvt_u8_fma_per_w": kernels_out["cvt_u8_k1_fma_8"]["true_lc_per_op"],
            "cvt_u8_xor_sink_clock_lc": round(cvt_xor_sink, 4),
            "cvt_u8_k1_fma_clock_lc": round(cvt_k1, 4),
            "cvt_u8_k2_fma_clock_lc": round(cvt_k2, 4),
            "cvt_u8_k3_fma_clock_lc": round(cvt_k3, 4),
            "cvt_u8_slope_k1_k2": round(cvt_slope_12, 4),
            "cvt_u8_slope_k2_k3": round(cvt_slope_23, 4),
            "cvt_u8_extrap_from_k1_k2": round(cvt_extrap_12, 4),
            "cvt_u8_extrap_from_k2_k3": round(cvt_extrap_23, 4),
            "lc_tg_lsu_coalesced": kernels_out["tg_lsu_coalesced_8"]["true_lc_per_op"],
            "lc_tg_lsu_2way_real": kernels_out["tg_lsu_2way_real_8"]["true_lc_per_op"],
            "lc_tg_lsu_4way_real": kernels_out["tg_lsu_4way_real_8"]["true_lc_per_op"],
            "lc_tg_lsu_perm_gather": kernels_out["tg_lsu_perm_gather_8"]["true_lc_per_op"],
            "lc_tg_lsu_lut_gather_rand": kernels_out["tg_lsu_lut_gather_rand_8"]["true_lc_per_op"],
            "lc_tg_lsu_u32": kernels_out["tg_lsu_coalesced_8"]["true_lc_per_op"],
            "alpha_fma_imul": alpha_fma_imul,
            "delta_lc_fma_imul": delta_fma_imul,
            "alpha_fma_xor": alpha_fma_xor,
            "alpha_fma_bitop": alpha_fma_xor,
            "delta_lc_fma_xor": delta_fma_xor,
            "alpha_fma_lsu_coal": alpha_fma_lsu_coal,
            "alpha_fma_lsu": alpha_fma_lsu_coal,
            "delta_lc_fma_lsu_coal": delta_fma_lsu_coal,
            "alpha_imul_lsu_coal": alpha_imul_lsu_coal,
            "delta_lc_imul_lsu_coal": delta_imul_lsu_coal,
            "alpha_fma_perm_gather": alpha_fma_perm_gather,
            "delta_lc_fma_perm_gather": delta_fma_perm_gather,
            "alpha_fma_lut_gather_rand": alpha_fma_lut_gather_rand,
            "delta_lc_fma_lut_gather_rand": delta_fma_lut_gather_rand,
        },
    }


def _print_agx_pipes_summary(pipes: Mapping[str, Any]) -> None:
    d = pipes["derived"]
    pre = pipes.get("pre_prewarm_perf_stats") or {}
    print(
        f"\nAGX 5-Pipe Roofs V2 ({pipes['chip']}, {pipes['gpu_generation']}, "
        f"{pipes['gpu_cores']}c, act_clk={d.get('active_clock_ghz', d.get('effective_clock_ghz'))} GHz, "
        f"quiescent_clean={pipes.get('quiescent_clean')}, pre_util={pre.get('device_utilization_pct')}%, "
        f"max_drift={pipes.get('max_abs_slope_drift_pct')}%):"
    )
    ordered = (
        "fma32_8",
        "fma32_16",
        "imul32_8",
        "xor32_16",
        "iadd32_16",
        "tg_lsu_coalesced_8",
        "tg_lsu_2way_real_8",
        "tg_lsu_4way_real_8",
        "tg_lsu_perm_gather_8",
        "tg_lsu_lut_gather_rand_8",
        "cvt_u8_xor_sink_8",
        "cvt_u8_k1_fma_8",
        "cvt_u8_k2_fma_8",
        "cvt_u8_k3_fma_8",
        "dual_fma_imul_8",
        "dual_fma_xor_16",
        "dual_fma_lsu_coal_8",
        "dual_imul_lsu_coal_8",
        "dual_fma_perm_gather_8",
        "dual_fma_lut_gather_rand_8",
    )
    kernels = pipes["kernels"]
    for k in ordered:
        if k not in kernels:
            continue
        r = kernels[k]
        clk_lc = float(r.get("clock_lc_per_op", r.get("nom_lc_per_op", 0.0)))
        drift = float(r.get("slope_drift_pct", 0.0))
        f0 = r.get("f0_regs")
        spill = r.get("spill_bytes")
        print(
            f"  {k:26s} | clk_lc={clk_lc:6.3f} | true={r['true_lc_per_op']:5.3f} | "
            f"f0={str(f0):>3s} | spill={spill}B | drift={drift:+5.2f}% | ratio2x={r['ratio_2x']:.3f}"
        )
    print(
        f"  Contention alpha: FMA<->IMUL={d.get('alpha_fma_imul', 0.0):.3f} | "
        f"FMA<->XOR={d.get('alpha_fma_xor', d.get('alpha_fma_bitop', 0.0)):.3f} | "
        f"FMA<->LSU_coal={d.get('alpha_fma_lsu_coal', d.get('alpha_fma_lsu', 0.0)):.3f} | "
        f"IMUL<->LSU_coal={d.get('alpha_imul_lsu_coal', 0.0):.3f} | "
        f"FMA<->PERM={d.get('alpha_fma_perm_gather', 0.0):.3f} | "
        f"FMA<->LUT_rand={d.get('alpha_fma_lut_gather_rand', 0.0):.3f}"
    )


def main_probe(argv: list[str] | None = None) -> None:
    """CLI entrypoint for `fast-silicon-probe` / `probe_silicon_ceilings.py`."""
    p = argparse.ArgumentParser(description="Probe Apple Silicon M4/M5+ empirical DRAM BW, GEMM ceilings, and ridge.")
    p.add_argument("--k", type=int, default=2048)
    p.add_argument("--n", type=int, default=8192)
    p.add_argument("--quick", action="store_true", help="Run minimal fast smoke sweep")
    p.add_argument("--pipes", action="store_true", help="Also run 3s 5-pipe AGX execution-roof & contention probe")
    p.add_argument("--pipes-only", action="store_true", help="Run strictly the 3s 5-pipe AGX execution-roof probe")
    p.add_argument("--json-out", type=str, default="", help="Optional path to save JSON results")
    args = p.parse_args(argv)
    warn_if_untested_hardware()

    hw = probe_hardware_identity()
    if args.pipes_only:
        with wired_limit():
            pipes = measure_agx_pipe_ceilings(host=hw)
        _print_agx_pipes_summary(pipes)
        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8") as f:
                json.dump(pipes, f, indent=2)
        return

    slc_pol = resolve_slc_rotation_policy(hw)
    min_ooc_mb = int(slc_pol["min_out_of_cache_mb"])
    sizes = [min_ooc_mb, max(256, min_ooc_mb)] if args.quick else [min_ooc_mb, max(256, min_ooc_mb), 512]
    sizes = list(dict.fromkeys(sizes))
    ms = [1, 16, 32, 64, 512] if args.quick else [1, 8, 16, 24, 32, 48, 64, 128, 512, 2048]
    with wired_limit():
        bw = measure_dram_bw(sizes, host=hw)
        gemm = measure_gemm_ceilings(ms, args.k, args.n)
        pipes_res = measure_agx_pipe_ceilings(host=hw) if args.pipes else None
    ridge = round((gemm["peak_tf"] * 1000.0) / max(bw["peak_read_gbs"], 1.0), 1)
    out: dict[str, Any] = {
        "hardware": hw,
        "engine_rooflines": build_engine_rooflines(hw),
        "dram_bw": bw,
        "gemm": gemm,
        "empirical_ridge_flop_per_byte": ridge,
    }
    if pipes_res is not None:
        out["agx_pipes"] = pipes_res

    print(
        f"Hardware: {hw['brand']} | {hw['architecture']} ({hw.get('gpu_family')}) | "
        f"{hw['mem_gib']} GiB | CPU={hw.get('cpu_topology')} | GPU={hw['gpu_cores']} | ANE={hw['ane_cores']}"
    )
    print(
        f"Runtime : macOS {hw.get('macos_version')} ({hw.get('macos_build')}) | "
        f"SDK {hw.get('xcode_sdk_version')} | MLX {hw.get('mlx_version')} | "
        f"NAX={hw.get('supports_apple10_nax')} | Sparse={hw.get('supports_placement_sparse')} | "
        f"TF32={hw.get('mlx_enable_tf32')} | NO_NAX={hw.get('mlx_metal_no_nax')}"
    )
    print(f"Empirical GPU DRAM Ceiling: read={bw['peak_read_gbs']} GB/s | copy(2x)={bw['peak_copy_gbs']} GB/s")
    for r in bw["rows"]:
        print(f"  {r['mb']:3d} MB | mx.sum={r['mx_sum_gbs']:5.1f} GB/s | metal_u4_read={r['metal_f4_read_gbs']:5.1f} GB/s | metal_u4_copy={r['metal_f4_copy_gbs']:5.1f} GB/s")
    print(f"\nGEMM Ceilings (K={args.k}, N={args.n}, MPP={gemm['mpp_status']}):")
    for r in gemm["rows"]:
        mpp_parts = []
        if "mpp_bf16_tf" in r:
            mpp_parts.append(f"mpp_bf={r['mpp_bf16_tf']}")
        if "mpp_fp16_tf" in r:
            mpp_parts.append(f"mpp_fp={r['mpp_fp16_tf']}")
        mpp_s = f" | {' '.join(mpp_parts)}" if mpp_parts else ""
        fp32_lbl = "TF32/FP32" if gemm.get("mlx_enable_tf32") else "FP32"
        print(
            f"  M={r['M']:4d} | BF16={r['mlx_bf16_tf']:5.2f} TF ({r['ms_bf16']:6.3f}ms) | "
            f"FP16={r['mlx_fp16_tf']:5.2f} | {fp32_lbl}={r['mlx_fp32_tf']:5.2f} | "
            f"Q8={r['mlx_q8_tf']:5.2f} | Q4={r['mlx_q4_tf']:5.2f} ({r['ms_q4']:6.3f}ms){mpp_s}"
        )
    print(f"\nPeak GPU TFLOPS={gemm['peak_tf']} TF | Effective DRAM={bw['peak_read_gbs']} GB/s => Empirical Ridge = {ridge} FLOP/B")
    if pipes_res is not None:
        _print_agx_pipes_summary(pipes_res)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


def main_audit(argv: list[str] | None = None) -> None:
    """CLI entrypoint for `fast-silicon-audit` / `audit_safetensors_model.py`."""
    p = argparse.ArgumentParser(description="Audit safetensors weights & compute M4/M5 roofline on CPU.")
    p.add_argument("model_dir", type=Path, help="Path to local HF/MLX model snapshot directory")
    p.add_argument("--gpu-tf", type=float, default=None, help="Empirical peak GPU TFLOPS (default: probed host SKU)")
    p.add_argument("--dram-gbs", type=float, default=None, help="Empirical GPU DRAM BW GB/s (default: probed host SKU)")
    p.add_argument("--ctx", type=int, default=2048, help="Effective Full-attention context length")
    p.add_argument("--kv-bytes", type=float, default=2.0, help="KV cache bytes per element (2.0=FP16/BF16, 1.0=int8, 0.5=q4)")
    p.add_argument(
        "--check-embedding-rank",
        type=Path,
        default=None,
        help="Optional .npy/.npz embedding matrix (or {ref, cand} archive) to run spectral rank / collapse check",
    )
    args = p.parse_args(argv)
    warn_if_untested_hardware()

    cfg_path = args.model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {args.model_dir}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tensors = read_safetensors_headers(args.model_dir)
    anatomy = audit_safetensors_weights(tensors, config=raw_cfg)
    mlp_bytes = anatomy["categories"].get("mlp_or_moe", {}).get("bytes", 0)
    non_expert_bytes = max(0, anatomy["total_bytes"] - mlp_bytes) if mlp_bytes > 0 else None
    roof = compute_model_roofline(
        raw_cfg,
        anatomy["total_bytes"],
        gpu_tf=args.gpu_tf,
        dram_gbs=args.dram_gbs,
        ctx=args.ctx,
        kv_dtype_bytes=args.kv_bytes,
        non_expert_weight_bytes=non_expert_bytes,
    )

    tot_b = anatomy["total_bytes"]
    print(f"=== SAFETENSORS ANATOMY ({anatomy['tensor_count']} tensors, {tot_b / (1024**3):.3f} GiB / {tot_b / 1e9:.3f} GB) ===")
    for cat, info in anatomy["categories"].items():
        b = info["bytes"]
        print(f"  {cat:20s}: {info['count']:4d} tensors | {b / (1024**3):6.3f} GiB ({100.0 * b / max(1, tot_b):5.1f}%)")
    print("\nEstimated Effective Storage Bits / Weight (incl. scales + biases):")
    for cat, info in sorted(anatomy["effective_precision"].items(), key=lambda x: -x[1]["bytes"]):
        fmts = f" [{','.join(info.get('formats', []))}]" if info.get("formats") else ""
        print(f"  {cat:20s}: ~{info['params'] / 1e6:8.1f}M params | {info['bytes'] / 1e6:8.1f} MB | ~{info['bits_per_elem']:4.2f} bits/elem{fmts}")

    print("\n=== ARCHITECTURE & ROOFLINE PROFILE ===")
    print(
        f"Layers={roof['layers']} (own_kv={roof['own_kv']}: full={roof['full_own']}, "
        f"swa={roof['swa_own']} win={roof['swa_win']}, linear/gdn={roof['n_gdn']}, kv_shared={roof['kv_shared']})"
    )
    print(f"H={roof['H']}, d_ff={roof['d_ff']} (double_wide={roof['double_wide']}), n_q={roof['n_q']}, n_kv={roof['n_kv']} (GQA {roof['gqa_ratio']}:1), hd={roof['hd']}, tied={roof['tied']}, vocab={roof['vocab']}")
    if roof["num_experts"] > 1:
        print(f"Sparse MoE: {roof['num_experts']} experts, top-{roof['top_k']} (fixed_wt_frac={roof['moe_fixed_weight_frac']:.2f})")
    print(f"KV ({roof['kv_dtype_bytes']:g}B/el @ ctx={args.ctx}): {roof['kv_kib_per_tok']} KiB/tok full + {roof['swa_fixed_mib']} MiB/seq SWA = {roof['kv_mib_per_seq_ctx']} MiB/seq")
    print(f"Compute/tok @ ctx={args.ctx}: {roof['gflops_per_tok']} GFLOPs | Target: {roof['gpu_tf']} TF, {roof['dram_gbs']} GB/s (Ridge={roof['ridge_flop_per_byte']} FLOP/B)")
    print(f"\n{'B':>4s} | {'ActWt(GB)':>9s} | {'KV(GB)':>7s} | {'AI(F/B)':>7s} | {'BW_Ceil(t/s)':>12s} | {'Cmp_Ceil(t/s)':>13s} | {'Regime':>9s}")
    for r in roof["decode"]:
        print(f"{r['B']:4d} | {r['act_wt_gb']:9.2f} | {r['kv_gb']:7.2f} | {r['ai']:7.2f} | {r['bw_ceil_tps']:12.1f} | {r['cmp_ceil_tps']:13.1f} | {r['regime']:>9s}")
    for r in roof["prefill"]:
        print(f"Prefill M={r['M']:4d}: {r['gflops']:7.1f} GF => Roofline floor = {r['floor_ms']:6.1f} ms ({r['tok_per_sec']:7.1f} tok/s)")

    if getattr(args, "check_embedding_rank", None) is not None:
        import numpy as np
        from .embedding_rank import compute_spectral_effective_rank, evaluate_embedding_drift

        emb_p = Path(args.check_embedding_rank)
        if emb_p.suffix.lower() == ".npz":
            z = np.load(emb_p, allow_pickle=False)
            if "ref" in z.files and "cand" in z.files:
                dr = evaluate_embedding_drift(z["ref"], z["cand"], include_spectral_rank=True)
                mc = float(dr.mean_cosine) if dr.mean_cosine is not None else float("nan")
                print(
                    f"\n=== EMBEDDING RANK DRIFT GATE ===\n"
                    f"  passed={dr.passed} | EmbeddingRank={dr.embedding_rank:.4f} | mean_cos={mc:.4f}"
                )
            else:
                mat = np.asarray(z[z.files[0]], dtype=np.float32)
                sp = compute_spectral_effective_rank(mat, l2_normalize=True)
                print(f"\n=== EMBEDDING SPECTRAL RANK ===\n  effective_rank={sp.effective_rank:.2f} (norm={sp.normalized_rank:.4f})")
        else:
            mat = np.asarray(np.load(emb_p, allow_pickle=False), dtype=np.float32)
            sp = compute_spectral_effective_rank(mat, l2_normalize=True)
            print(f"\n=== EMBEDDING SPECTRAL RANK ===\n  effective_rank={sp.effective_rank:.2f} (norm={sp.normalized_rank:.4f})")
