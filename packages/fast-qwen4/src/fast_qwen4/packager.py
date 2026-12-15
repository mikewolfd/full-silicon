"""Streaming offline `oQ3.25e` Zipf-KKT mixed-bit checkpoint packager for Qwen4 (`fs-oskt`).

Converts a uniform `Q4_g64` (e.g. `Qwen4-35B-A3B-oQ4e-mtp`) or dense `BF16`/`FP16` Qwen4
checkpoint into a resident offline-permuted `[0, n_hot[l]) Q4_g64 | [n_hot[l], E) Q3_g64`
checkpoint loadable directly by `fast_qwen4._checkpoint.load_qwen4_model` and executed at
full Metal bandwidth by `fast_shared.moe_qmv_metal.moe_qmv_mixed_switch_glu`.

Key guarantees:
  1. **Zero double-quantization on hot Q4 experts:** When source MoE experts are already
     affine `Q4_g64`, hot experts `[0, n_hot[l])` are gathered directly in packed `uint32`
     + `scales` + `biases` form with 0 bits of drift; ONLY cold experts `[n_hot[l], E)` are
     dequantized and re-quantized to affine `Q3_g64`.
  2. **Bit-exact router invariance (`max_abs_diff == 0.0`):** `layers.{l}.mlp.gate.weight`
     (and `.bias` if present) rows are permuted by the exact same `perm[l] = new_to_old[l]`
     ordering as the experts, verified per layer via :func:`verify_permutation_invariance`.
  3. **Router precision floor (`mlp.gate >= BF16`):** Refuses to pack checkpoints with
     quantized MoE routers unless `allow_quantized_router=True` is explicitly set.
  4. **DuoRate / RTAQ / Task-Phase sharpened allocation:** Delegates to
     `fast_shared.mixed_bit_calibrator.allocate_moe_zipf_kkt`, enforcing per-expert
     quantization distortion, `L24-25` factual floor (`DEFAULT_FACTUAL_FLOOR_LAYERS`),
     `DuoRate` p.156 median imputation for unvisited experts, storage vs decode-read
     regimes, and optional `RTAQ` `</think>`-termination expert reserve.
  5. **Streaming bounded memory (`< 24 GiB` peak RAM):** Reads source safetensors tensors
     on demand by raw byte offset, processes one decoder layer at a time, and flushes
     bounded output shards (`max_shard_bytes`) directly to disk.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import threading
from typing import TYPE_CHECKING, Any
import urllib.error
import uuid
import warnings

import numpy as np

from fast_shared.bench import optional_locked_swap_window
from fast_shared.moe_router_preprocess import (
    ALLOWED_QUANT_BITS,
    center_softmax_moe_router_weights,
    resolve_router_activation,
)
from fast_shared.safetensors_stream import (
    DEFAULT_MAX_SHARD_BYTES,
    DirectHttpShardStreamer,
    PACK_MANIFEST_SCHEMA_VERSION,
    PackManifest,
    PackResumeIntegrityError,
    PackResumeMismatchError,
    PackShardRecord,
    SAFETENSORS_DTYPE_ITEMSIZE as _DTYPE_ITEMSIZE,
    SAFETENSORS_FLOAT_DTYPES as _FLOAT_DTYPES,
    SAFETENSORS_NP_DTYPES as _NP_DTYPES,
    StreamingSafetensorsWriter as _StreamingSafetensorsWriter,
    TensorLocation as _TensorLocation,
    bf16_u16_to_f32 as _bf16_u16_to_f32,
    compute_file_sha256 as _compute_file_sha256,
    load_and_validate_pack_manifest_for_resume,
    load_safetensors_file,
    mx_to_wire as _mx_to_wire,
    np_f32_to_bf16_bytes as _np_f32_to_bf16_bytes,
    read_raw_tensor_bytes as _read_raw_bytes,
    read_safetensors_header as _read_safetensors_header,
    read_tensor_mx as _read_tensor_mx,
    save_pack_manifest_atomic,
    scan_checkpoint_tensors as _scan_checkpoint_tensors,
    write_safetensors_index,
    write_safetensors_raw_atomic,
)

if TYPE_CHECKING:
    from .model import Qwen4Config

DEFAULT_TARGET_AVG_BITS: float = 3.25
DEFAULT_GROUP_SIZE: int = 64
DEFAULT_FACTUAL_FLOOR_LAYERS: tuple[int, ...] = (24, 25)
DEFAULT_PI_GAMMA: float = 0.5
DEFAULT_RTAQ_RESERVE_FRAC: float = 0.02
FP16_SCALE_MAX_ABS: float = 32768.0
DEFAULT_GPTQ_DAMP_RATIO: float = 0.20  # synced with fast_gemma4.packager & fast_shared.gptq_mlx_packer (fs-s7j4, fs-3mre)

DEFAULT_MULTIDOMAIN_CALIBRATION_PROMPTS: tuple[str, ...] = (
    # Domain 1: Math / CoT with explicit <think>...</think> boundary for RTAQ reserve
    "<|im_start|>user\nSolve step by step: Find all real x such that x^2 - 7x + 12 = 0.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nFactor as (x - 3)(x - 4) = 0, yielding x = 3 or x = 4.\n"
    "</think>\nFinal Answer: \\boxed{3, 4}<|im_end|>",
    "<|im_start|>user\nSolve step by step: Compute the remainder when 3^12 is divided by 7.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nBy Fermat's Little Theorem, 3^6 = 1 (mod 7), so 3^12 = (3^6)^2 = 1 (mod 7).\n"
    "</think>\nFinal Answer: \\boxed{1}<|im_end|>",
    # Domain 2: Systems / Python coding
    "<|im_start|>user\nWrite a Python function merge_intervals(intervals) in O(n log n) time.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nSort intervals by start time, then scan linearly merging overlaps.\n"
    "</think>\n```python\ndef merge_intervals(intervals):\n"
    "    if not intervals:\n        return []\n"
    "    intervals = sorted(intervals)\n    out = [list(intervals[0])]\n"
    "    for s, e in intervals[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n"
    "        else:\n            out.append([s, e])\n    return out\n```<|im_end|>",
    # Domain 3: Structured JSON extraction & tool-call formatting
    "<|im_start|>user\nExtract JSON {\"vendor\": str, \"invoice\": str, \"total\": float} from: "
    "\"Invoice #8841 from Northstar Cloud LLC, Total: $1,420.50.\"\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nIdentify vendor Northstar Cloud LLC, invoice 8841, total 1420.50.\n"
    "</think>\n{\"vendor\": \"Northstar Cloud LLC\", \"invoice\": \"8841\", \"total\": 1420.5}<|im_end|>",
    # Domain 4: Factual / technical architecture recall
    "<|im_start|>user\nExplain the difference between linear Gated DeltaNet layers and sparse full attention layers.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nLinear GDN maintains a fixed-size recurrent state matrix per head with O(1) decode cost, "
    "while sparse attention indexes historical KV blocks for exact long-range retrieval.\n"
    "</think>\nGated DeltaNet layers maintain a constant-size recurrent state for O(1) per-token memory bandwidth, "
    "whereas sparse attention layers retrieve exact KV cache blocks for long-context recall.<|im_end|>",
    # Domain 5: Associative long-context retrieval & tool-use / document reasoning
    "<|im_start|>user\nNotes: Clara works near the Danube Bridge in Budapest; Owen manages the warehouse in Porto; "
    "Priya audited the ledger in Osaka. Which person has visited Hungary?\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nBudapest is the capital of Hungary, and Clara works near the Danube Bridge in Budapest.\n"
    "</think>\nClara has visited Hungary because she works in Budapest.<|im_end|>",
    "<|im_start|>user\nCall the weather API for Seattle on 2026-06-15 using Celsius units.\n<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nSelect get_weather with city='Seattle', date='2026-06-15', unit='celsius'.\n"
    "</think>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Seattle\", \"date\": \"2026-06-15\", \"unit\": \"celsius\"}}\n</tool_call><|im_end|>",
)

_LAYER_KEY_RE = re.compile(r"^(?P<prefix>(?:language_model\.)?(?:model\.)?)layers\.(?P<layer>\d+)\.(?P<field>.+)$")
_PER_EXPERT_RE = re.compile(r"^mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(.+)$")


@dataclass(frozen=True)
class MixedBitCalibration:
    """Per-layer / per-expert calibration signals consumed by `allocate_moe_zipf_kkt`."""

    traffic_counts: np.ndarray
    expert_distortion: np.ndarray | None
    kl_frozen_layer: np.ndarray | None = None
    rtaq_mask: np.ndarray | None = None
    rtaq_scores: np.ndarray | None = None
    source: str = "calibrated"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source": self.source,
            "traffic_counts": np.asarray(self.traffic_counts, dtype=np.float64).tolist(),
            "metadata": dict(self.metadata),
        }
        if self.expert_distortion is not None:
            out["expert_distortion"] = np.asarray(self.expert_distortion, dtype=np.float64).tolist()
        if self.kl_frozen_layer is not None:
            out["kl_frozen_layer"] = np.asarray(self.kl_frozen_layer, dtype=np.float64).tolist()
        if self.rtaq_mask is not None:
            out["rtaq_mask"] = np.asarray(self.rtaq_mask, dtype=bool).tolist()
        if self.rtaq_scores is not None:
            out["rtaq_scores"] = np.asarray(self.rtaq_scores, dtype=np.float64).tolist()
        return out

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        num_layers: int | None = None,
        num_experts: int | None = None,
        source: str = "json",
    ) -> "MixedBitCalibration":
        traffic_raw = None
        for k in ("traffic_counts", "pi_counts", "pi_probs", "traffic"):
            if k in data and data[k] is not None:
                traffic_raw = data[k]
                break
        if traffic_raw is None:
            raise ValueError(
                "Calibration payload must provide 'traffic_counts' (or 'pi_counts'/'pi_probs')"
            )
        traffic = np.asarray(traffic_raw, dtype=np.float64)
        if traffic.ndim != 2:
            raise ValueError(f"traffic_counts must be 2D [L, E], got shape {traffic.shape}")
        if not np.all(np.isfinite(traffic)) or np.any(traffic < 0.0):
            raise ValueError("traffic_counts must be finite and non-negative")
        l_cnt, e_cnt = int(traffic.shape[0]), int(traffic.shape[1])
        if num_layers is not None and l_cnt != int(num_layers):
            raise ValueError(f"traffic_counts layer dim {l_cnt} != expected {num_layers}")
        if num_experts is not None and e_cnt != int(num_experts):
            raise ValueError(f"traffic_counts expert dim {e_cnt} != expected {num_experts}")

        dist: np.ndarray | None = None
        for k in ("expert_distortion", "distortion", "mse_delta"):
            if k in data and data[k] is not None:
                dist = np.asarray(data[k], dtype=np.float64)
                break
        if dist is not None:
            if dist.shape != (l_cnt, e_cnt):
                raise ValueError(f"expert_distortion shape {dist.shape} != {(l_cnt, e_cnt)}")
            if not np.all(np.isfinite(dist)) or np.any(dist < 0.0):
                raise ValueError("expert_distortion must be finite and non-negative")

        kl_l: np.ndarray | None = None
        for k in ("kl_frozen_layer", "layer_kl", "kl_layer"):
            if k in data and data[k] is not None:
                kl_l = np.asarray(data[k], dtype=np.float64)
                break
        if kl_l is not None:
            if kl_l.shape != (l_cnt,):
                raise ValueError(f"kl_frozen_layer shape {kl_l.shape} != {(l_cnt,)}")
            if not np.all(np.isfinite(kl_l)) or np.any(kl_l < 0.0):
                raise ValueError("kl_frozen_layer must be finite and non-negative")

        rtaq_mask: np.ndarray | None = None
        for k in ("rtaq_mask", "rtaq_reserve_mask"):
            if k in data and data[k] is not None:
                rtaq_mask = np.asarray(data[k], dtype=bool)
                break
        if rtaq_mask is not None and rtaq_mask.shape != (l_cnt, e_cnt):
            raise ValueError(f"rtaq_mask shape {rtaq_mask.shape} != {(l_cnt, e_cnt)}")

        rtaq_scores: np.ndarray | None = None
        for k in ("rtaq_scores", "think_end_counts"):
            if k in data and data[k] is not None:
                rtaq_scores = np.asarray(data[k], dtype=np.float64)
                break
        if rtaq_scores is not None:
            if rtaq_scores.shape != (l_cnt, e_cnt):
                raise ValueError(f"rtaq_scores shape {rtaq_scores.shape} != {(l_cnt, e_cnt)}")
            if not np.all(np.isfinite(rtaq_scores)) or np.any(rtaq_scores < 0.0):
                raise ValueError("rtaq_scores must be finite and non-negative")

        meta = dict(data.get("metadata") or {}) if isinstance(data.get("metadata"), Mapping) else {}
        return cls(
            traffic_counts=traffic,
            expert_distortion=dist,
            kl_frozen_layer=kl_l,
            rtaq_mask=rtaq_mask,
            rtaq_scores=rtaq_scores,
            source=str(data.get("source") or source),
            metadata=meta,
        )

    @classmethod
    def from_json_file(
        cls,
        path: str | Path,
        *,
        num_layers: int | None = None,
        num_experts: int | None = None,
    ) -> "MixedBitCalibration":
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Calibration JSON {p} must contain a JSON object")
        return cls.from_dict(
            raw,
            num_layers=num_layers,
            num_experts=num_experts,
            source=f"file:{p.name}",
        )


@dataclass(frozen=True)
class PermutationVerificationReport:
    """Bit-exact router permutation invariance verification receipt."""

    layer_idx: int
    num_experts: int
    n_hot: int
    top_k: int
    num_probes: int
    max_full_logit_abs_diff: float
    max_topk_logit_abs_diff: float
    exact_mapped_id_match_rate: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "num_experts": self.num_experts,
            "n_hot": self.n_hot,
            "top_k": self.top_k,
            "num_probes": self.num_probes,
            "max_full_logit_abs_diff": self.max_full_logit_abs_diff,
            "max_topk_logit_abs_diff": self.max_topk_logit_abs_diff,
            "exact_mapped_id_match_rate": self.exact_mapped_id_match_rate,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class PackMixedReport:
    """Summary receipt returned by :func:`pack_mixed_bit_checkpoint`."""

    source_dir: str
    output_dir: str
    num_layers: int
    num_experts: int
    target_avg_bits: float
    achieved_avg_bits: float
    budget_regime: str
    pi_gamma: float
    impute_unvisited: str
    force_full_layers: list[int]
    rtaq_reserve_count: int
    n_hot_per_layer: list[int]
    hot_q4_preserved_bit_exact_layers: int
    cold_q3_requantized_experts: int
    output_shards: list[str]
    output_total_bytes: int
    source_total_bytes: int
    bytes_saved: int
    permutation_max_abs_diff: float
    all_routers_verified_exact: bool
    calibration_source: str
    manifest_path: str
    router_centering_applied_layers: int = 0
    quantize_router_bits: int | None = None
    lock_telemetry: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source_dir": self.source_dir,
            "output_dir": self.output_dir,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "target_avg_bits": self.target_avg_bits,
            "achieved_avg_bits": self.achieved_avg_bits,
            "budget_regime": self.budget_regime,
            "pi_gamma": self.pi_gamma,
            "impute_unvisited": self.impute_unvisited,
            "force_full_layers": list(self.force_full_layers),
            "rtaq_reserve_count": self.rtaq_reserve_count,
            "n_hot_per_layer": list(self.n_hot_per_layer),
            "hot_q4_preserved_bit_exact_layers": self.hot_q4_preserved_bit_exact_layers,
            "cold_q3_requantized_experts": self.cold_q3_requantized_experts,
            "output_shards": list(self.output_shards),
            "output_total_bytes": self.output_total_bytes,
            "source_total_bytes": self.source_total_bytes,
            "bytes_saved": self.bytes_saved,
            "permutation_max_abs_diff": self.permutation_max_abs_diff,
            "all_routers_verified_exact": self.all_routers_verified_exact,
            "calibration_source": self.calibration_source,
            "manifest_path": self.manifest_path,
            "router_centering_applied_layers": self.router_centering_applied_layers,
            "quantize_router_bits": self.quantize_router_bits,
        }
        if self.lock_telemetry is not None:
            out["lock_telemetry"] = dict(self.lock_telemetry)
        return out


# ---------------------------------------------------------------------------
# Raw safetensors streaming reader & writer (lifted to fast_shared.safetensors_stream)
# ---------------------------------------------------------------------------


def _mx_float_to_np_f32(arr, *, wire_dtype: str | None = None) -> np.ndarray:
    """Bit-exact float MLX array (`bfloat16`/`float16`/`float32`) -> NumPy `float32`."""
    import mlx.core as mx

    if wire_dtype is not None and wire_dtype not in _FLOAT_DTYPES:
        raise TypeError(f"Expected floating-point router tensor, got wire_dtype={wire_dtype!r}")
    if arr.dtype == mx.bfloat16:
        u16 = np.asarray(arr.view(mx.uint16), dtype=np.uint16)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).copy()
    raw_np = np.asarray(arr)
    if not np.issubdtype(raw_np.dtype, np.floating):
        raise TypeError(f"Expected floating-point router tensor, got dtype={arr.dtype}")
    return np.asarray(raw_np, dtype=np.float32).copy()


# ---------------------------------------------------------------------------
# Bit-exact router permutation invariance verifier
# ---------------------------------------------------------------------------


def _as_np_f32_and_mx(arr):
    import mlx.core as mx

    if isinstance(arr, mx.array):
        mx.eval(arr)  # guard: allow-eval
        return arr, np.asarray(arr.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    np_arr = np.asarray(arr, dtype=np.float32)
    return mx.array(np_arr, dtype=mx.float32), np_arr  # guard: allow-fp32


def verify_permutation_invariance(
    w_gate_orig,
    w_gate_perm,
    perm_new_to_old: Sequence[int] | np.ndarray,
    *,
    bias_orig=None,
    bias_perm=None,
    top_k: int = 8,
    num_probes: int = 16,
    seed: int = 20261207,
    layer_idx: int = 0,
    n_hot: int = 0,
) -> PermutationVerificationReport:
    """Prove `W_gate_perm @ x` produces bit-identical sorted top-k logits & mapped expert IDs (`max_abs_diff == 0.0`)."""
    import mlx.core as mx

    perm = np.asarray(perm_new_to_old, dtype=np.int32).reshape(-1)
    w_orig_mx, w_orig_np = _as_np_f32_and_mx(w_gate_orig)
    w_perm_mx, w_perm_np = _as_np_f32_and_mx(w_gate_perm)
    if w_orig_np.ndim != 2 or w_perm_np.shape != w_orig_np.shape:
        raise ValueError(
            f"Router weights must share 2D shape [E, H]; got {w_orig_np.shape} vs {w_perm_np.shape}"
        )
    e_cnt, h_dim = int(w_orig_np.shape[0]), int(w_orig_np.shape[1])
    if perm.shape != (e_cnt,) or not np.array_equal(np.sort(perm), np.arange(e_cnt, dtype=np.int32)):
        raise ValueError(f"perm_new_to_old must be a bijection of 0..{e_cnt - 1}")
    k_eff = min(int(top_k), e_cnt)
    if k_eff < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    old_to_new = np.argsort(perm).astype(np.int32)

    rng = np.random.default_rng(int(seed) + int(layer_idx) * 997)
    x_np = (rng.standard_normal((int(num_probes), h_dim)) * 0.5).astype(np.float32)

    # Evaluate in the router's actual wire dtype (BF16/F16/F32) on MLX so BF16 router
    # matmul invariance is certified directly alongside FP32.
    eval_dtype = w_orig_mx.dtype if w_orig_mx.dtype in (mx.bfloat16, mx.float16, mx.float32) else mx.float32  # guard: allow-fp32
    x_mx = mx.array(x_np, dtype=eval_dtype)
    wo = w_orig_mx.astype(eval_dtype)
    wp = w_perm_mx.astype(eval_dtype)
    logits_orig_mx = x_mx @ wo.T
    logits_perm_mx = x_mx @ wp.T
    if bias_orig is not None:
        bo_mx, _ = _as_np_f32_and_mx(bias_orig)
        logits_orig_mx = logits_orig_mx + bo_mx.astype(eval_dtype)
    if bias_perm is not None:
        bp_mx, _ = _as_np_f32_and_mx(bias_perm)
        logits_perm_mx = logits_perm_mx + bp_mx.astype(eval_dtype)
    mx.eval(logits_orig_mx, logits_perm_mx)  # guard: allow-eval

    lo = np.asarray(logits_orig_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32
    lp = np.asarray(logits_perm_mx.astype(mx.float32), dtype=np.float32)  # guard: allow-fp32

    lp_unperm = lp[:, old_to_new]
    max_full_diff = float(np.max(np.abs(lp_unperm - lo)))

    max_topk_diff = 0.0
    matched_slots = 0
    total_slots = int(num_probes) * k_eff
    for row in range(int(num_probes)):
        # Stable canonical order: descending logit, ascending original expert ID
        ord_o = sorted(range(e_cnt), key=lambda eid: (-float(lo[row, eid]), int(eid)))[:k_eff]
        ord_p = sorted(range(e_cnt), key=lambda new_id: (-float(lp[row, new_id]), int(perm[new_id])))[:k_eff]
        vals_o = np.asarray([lo[row, eid] for eid in ord_o], dtype=np.float32)
        vals_p = np.asarray([lp[row, nid] for nid in ord_p], dtype=np.float32)
        max_topk_diff = max(max_topk_diff, float(np.max(np.abs(vals_p - vals_o))))
        mapped_p = [int(perm[nid]) for nid in ord_p]
        matched_slots += sum(1 for a, b in zip(ord_o, mapped_p) if a == b)

    match_rate = matched_slots / float(max(1, total_slots))
    passed = (max_full_diff == 0.0) and (max_topk_diff == 0.0) and (match_rate == 1.0)
    return PermutationVerificationReport(
        layer_idx=int(layer_idx),
        num_experts=e_cnt,
        n_hot=int(n_hot),
        top_k=k_eff,
        num_probes=int(num_probes),
        max_full_logit_abs_diff=max_full_diff,
        max_topk_logit_abs_diff=max_topk_diff,
        exact_mapped_id_match_rate=match_rate,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Layer source parsing, router guard, and distortion / calibration helpers
# ---------------------------------------------------------------------------


def _group_layer_tensors(
    locations: Mapping[str, _TensorLocation],
    num_layers: int,
) -> tuple[dict[int, str], dict[int, dict[str, _TensorLocation]], dict[int, dict[str, _TensorLocation]], list[str]]:
    """Split checkpoint tensors into per-layer router, per-layer MoE expert, and pass-through keys."""
    prefixes: dict[int, str] = {}
    router_by_layer: dict[int, dict[str, _TensorLocation]] = defaultdict(dict)
    moe_by_layer: dict[int, dict[str, _TensorLocation]] = defaultdict(dict)
    passthrough_keys: list[str] = []

    for orig_key, loc in locations.items():
        m = _LAYER_KEY_RE.match(orig_key)
        if m is not None:
            li = int(m.group("layer"))
            if 0 <= li < int(num_layers):
                fld = m.group("field")
                prefixes.setdefault(li, m.group("prefix"))
                if fld.startswith("mlp.gate."):
                    router_by_layer[li][fld[len("mlp.gate.") :]] = loc
                    continue
                if fld.startswith(("mlp.switch_mlp.", "mlp.experts.")):
                    moe_by_layer[li][fld] = loc
                    continue
        passthrough_keys.append(orig_key)

    return prefixes, router_by_layer, moe_by_layer, passthrough_keys


def _validate_routers(
    router_by_layer: Mapping[int, Mapping[str, _TensorLocation]],
    num_layers: int,
    *,
    allow_quantized_router: bool,
) -> None:
    """Enforce `mlp.gate >= BF16` across all decoder layers before packing starts."""
    for li in range(int(num_layers)):
        r_map = router_by_layer.get(li)
        if not r_map or "weight" not in r_map:
            raise ValueError(f"Layer {li}: missing required router tensor mlp.gate.weight")
        w_loc = r_map["weight"]
        has_quant_aux = any(k in r_map for k in ("scales", "biases", "weight_scale_inv"))
        is_float_weight = w_loc.dtype in _FLOAT_DTYPES
        if has_quant_aux or not is_float_weight:
            if not allow_quantized_router:
                raise ValueError(
                    f"Layer {li}: quantized MoE router detected at {w_loc.key!r} "
                    f"(dtype={w_loc.dtype}, fields={sorted(r_map)}); "
                    "mlp.gate must be >= BF16 (never quantize MoE routers). "
                    "Pass allow_quantized_router=True only if explicitly overriding."
                )


def _infer_affine_spec(
    w_loc: _TensorLocation,
    s_loc: _TensorLocation,
    b_loc: _TensorLocation | None,
    logical_in_dim: int,
) -> dict[str, Any]:
    if (
        b_loc is None
        or logical_in_dim % s_loc.shape[-1] != 0
        or w_loc.shape[:-1] != s_loc.shape[:-1]
        or b_loc.shape != s_loc.shape
        or (w_loc.shape[-1] * 32) % logical_in_dim != 0
    ):
        raise ValueError(f"Invalid quantized expert layout for {w_loc.key!r}")
    return {
        "group_size": int(logical_in_dim // s_loc.shape[-1]),
        "bits": int((w_loc.shape[-1] * 32) // logical_in_dim),
        "mode": "affine",
    }


def _load_layer_experts(
    config: Qwen4Config,
    layer_idx: int,
    moe_locs: Mapping[str, _TensorLocation],
    fp_cache: dict[Path, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load ONE layer's `(gate_up_src, down_src)` into `{weight[,scales,biases], spec}` dicts.

    Supports fused stacked (`gate_up_proj`), split stacked (`gate_proj` + `up_proj`), and
    per-expert (`mlp.experts.{e}.{gate,up,down}_proj`) layouts in both affine quantized and dense formats.
    """
    import mlx.core as mx

    e_cnt = int(config.num_experts)
    h_dim = int(config.hidden_size)
    i_dim = int(config.moe_intermediate_size)

    # Reject already-mixed source layers clearly
    if any(
        k.endswith("_q4.weight") or k.endswith("_q3.weight") or k.endswith(".n_hot")
        for k in moe_locs
    ):
        raise ValueError(
            f"Layer {layer_idx}: source checkpoint already contains mixed-bit SwitchGLU tensors; "
            "re-pack from the uniform Q4 or BF16 base checkpoint to avoid double quantization."
        )

    # Check per-expert unstacked layout first
    per_exp: dict[str, dict[int, dict[str, _TensorLocation]]] = defaultdict(lambda: defaultdict(dict))
    stacked: dict[str, _TensorLocation] = {}
    for fld, loc in moe_locs.items():
        m = _PER_EXPERT_RE.fullmatch(fld)
        if m is not None:
            idx_s, proj, sub = m.groups()
            per_exp[proj][int(idx_s)][sub] = loc
            continue
        dest = fld
        if dest.startswith("mlp.experts."):
            dest = dest.replace("mlp.experts.", "mlp.switch_mlp.", 1)
            if dest.rsplit(".", 1)[-1] in ("gate_up_proj", "down_proj"):
                dest += ".weight"
        stacked[dest] = loc

    if per_exp:
        if set(per_exp) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError(f"Layer {layer_idx}: incomplete per-expert SwitchGLU projections")

        def _stack_proj(proj_name: str, logical_in: int) -> dict[str, Any]:
            exps = per_exp[proj_name]
            if sorted(exps) != list(range(e_cnt)):
                raise ValueError(f"Layer {layer_idx}: non-contiguous per-expert IDs for {proj_name}")
            first = exps[0]
            if "weight_scale_inv" in first:
                raise ValueError(f"Layer {layer_idx}: FP8 per-expert source packing is not yet supported")
            fields_set = set(first)
            out: dict[str, Any] = {}
            for sub in ("weight", "scales", "biases"):
                if sub in fields_set:
                    out[sub] = mx.stack([_read_tensor_mx(exps[e][sub], fp_cache) for e in range(e_cnt)], axis=0)
            if "scales" in out:
                spec = _infer_affine_spec(first["weight"], first["scales"], first.get("biases"), logical_in)
                out["spec"] = spec
                out["scale_dtype"] = first["scales"].dtype
            else:
                out["spec"] = None
            return out

        gate_d = _stack_proj("gate_proj", h_dim)
        up_d = _stack_proj("up_proj", h_dim)
        if gate_d["spec"] != up_d["spec"]:
            raise ValueError(f"Layer {layer_idx}: gate_proj and up_proj quantization mismatch")
        gu_d: dict[str, Any] = {"spec": gate_d["spec"]}
        if "scale_dtype" in gate_d:
            gu_d["scale_dtype"] = gate_d["scale_dtype"]
        for sub in ("weight", "scales", "biases"):
            if sub in gate_d:
                gu_d[sub] = mx.concatenate([gate_d[sub], up_d[sub]], axis=-2)
        dn_d = _stack_proj("down_proj", i_dim)
        return gu_d, dn_d

    prefix = "mlp.switch_mlp."

    def _collect_stacked(proj_name: str, logical_in: int) -> dict[str, Any] | None:
        sub_locs = {
            sub: stacked[prefix + proj_name + "." + sub]
            for sub in ("weight", "scales", "biases", "weight_scale_inv")
            if prefix + proj_name + "." + sub in stacked
        }
        if not sub_locs:
            return None
        if "weight_scale_inv" in sub_locs:
            raise ValueError(f"Layer {layer_idx}: FP8 source packing is not yet supported")
        out: dict[str, Any] = {
            sub: _read_tensor_mx(loc, fp_cache) for sub, loc in sub_locs.items()
        }
        if "scales" in sub_locs:
            out["spec"] = _infer_affine_spec(
                sub_locs["weight"], sub_locs["scales"], sub_locs.get("biases"), logical_in
            )
            out["scale_dtype"] = sub_locs["scales"].dtype
        else:
            out["spec"] = None
        return out

    gu_d = _collect_stacked("gate_up_proj", h_dim)
    if gu_d is None:
        gate_d = _collect_stacked("gate_proj", h_dim)
        up_d = _collect_stacked("up_proj", h_dim)
        if gate_d is None or up_d is None:
            raise ValueError(f"Layer {layer_idx}: missing gate_up_proj or gate_proj+up_proj tensors")
        if gate_d["spec"] != up_d["spec"]:
            raise ValueError(f"Layer {layer_idx}: gate_proj and up_proj quantization settings differ")
        gu_d = {"spec": gate_d["spec"]}
        if "scale_dtype" in gate_d:
            gu_d["scale_dtype"] = gate_d["scale_dtype"]
        for sub in ("weight", "scales", "biases"):
            if sub in gate_d:
                gu_d[sub] = mx.concatenate([gate_d[sub], up_d[sub]], axis=-2)
    dn_d = _collect_stacked("down_proj", i_dim)
    if dn_d is None:
        raise ValueError(f"Layer {layer_idx}: missing down_proj tensors")
    return gu_d, dn_d


def _is_bit_exact_q4_g64(proj: Mapping[str, Any]) -> bool:
    spec = proj.get("spec")
    return (
        isinstance(spec, Mapping)
        and spec.get("mode") == "affine"
        and int(spec.get("bits", 0)) == 4
        and int(spec.get("group_size", 0)) == DEFAULT_GROUP_SIZE
        and "biases" in proj
        and proj.get("scale_dtype", "BF16") == "BF16"
    )


def _dequantize_subset_bf16(proj: Mapping[str, Any], indices):
    import mlx.core as mx

    spec = proj.get("spec")
    if spec is None:
        w = proj["weight"][indices]
        return w if w.dtype == mx.bfloat16 else w.astype(mx.bfloat16)
    return mx.dequantize(
        proj["weight"][indices],
        proj["scales"][indices],
        proj.get("biases")[indices] if proj.get("biases") is not None else None,
        group_size=int(spec["group_size"]),
        bits=int(spec["bits"]),
        mode=str(spec["mode"]),
        dtype=mx.bfloat16,
    )


def _slice_or_quantize_experts(
    proj: Mapping[str, Any],
    indices_np: np.ndarray,
    *,
    target_bits: int,
    scale_dtype: str = "bfloat16",
) -> tuple[tuple[Any, Any, Any], bool]:
    """Return `((weight, scales, biases), preserved_bit_exact)` for selected experts.

    Defaults to `scale_dtype='bfloat16'` on newly quantized `bits <= 4` BF16-activation MoE
    experts (keeping `float16` scales strictly for `bits >= 6` tables or explicit opt-in, with
    safe `max(|w|) > FP16_SCALE_MAX_ABS` fallback), while preserving bit-exact hot Q4_g64
    tensors verbatim (0 double-quantization drift).
    """
    import mlx.core as mx

    idx_mx = mx.array(indices_np.astype(np.int32), dtype=mx.int32)
    if int(target_bits) == 4 and _is_bit_exact_q4_g64(proj):
        # ZERO double-quantization: gather packed Q4_g64 tensors verbatim!
        w_hot = proj["weight"][idx_mx]
        s_hot = proj["scales"][idx_mx]
        b_hot = proj["biases"][idx_mx]
        mx.eval(w_hot, s_hot, b_hot)  # guard: allow-eval
        return (w_hot, s_hot, b_hot), True

    w_bf16 = _dequantize_subset_bf16(proj, idx_mx)
    dt_norm = str(scale_dtype).strip().lower()
    want_fp16 = dt_norm in ("float16", "f16", "fp16") or (
        dt_norm == "auto" and int(target_bits) >= 6
    )
    q_in = w_bf16
    if want_fp16 and w_bf16.size > 0:
        max_abs = float(mx.max(mx.abs(w_bf16.astype(mx.float32))).item())  # guard: allow-fp32
        if math.isfinite(max_abs) and max_abs <= FP16_SCALE_MAX_ABS:
            q_in = w_bf16.astype(mx.float16)
    wq, sq, bq = mx.quantize(
        q_in,
        group_size=DEFAULT_GROUP_SIZE,
        bits=int(target_bits),
        mode="affine",
    )
    mx.eval(wq, sq, bq)  # guard: allow-eval
    return (wq, sq, bq), False


def _validate_min_free_mem_gib_arg(min_free_mem_gib: float | None) -> float | None:
    if isinstance(min_free_mem_gib, bool):
        raise ValueError(
            f"min_free_mem_gib must be a finite float >= 0.0 or None, not bool ({min_free_mem_gib!r})"
        )
    return min_free_mem_gib


def compute_expert_distortion_from_shards(
    source_dir: str | Path,
    *,
    device: str = "cpu",
    lock_path: str | Path | None = None,
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
) -> np.ndarray:
    """Stream source shards layer-by-layer to compute exact `[L, E]` `(Q4 -> Q3)` distortion.

    Peak RAM is bounded to a single decoder layer (~400 MiB on Qwen4-35B).
    """
    _validate_min_free_mem_gib_arg(min_free_mem_gib)
    with optional_locked_swap_window(
        lock_path,
        label="fast_qwen4_distortion",
        min_free_mem_gib=min_free_mem_gib,
        free_mem_reader=free_mem_reader,
    ):
        return _compute_expert_distortion_from_shards_guarded(source_dir, device=device)


def _compute_expert_distortion_from_shards_guarded(
    source_dir: str | Path,
    *,
    device: str = "cpu",
) -> np.ndarray:
    import mlx.core as mx

    from .model import Qwen4Config

    sdir = Path(source_dir)
    config = Qwen4Config.from_model_dir(sdir)
    locations, _ = _scan_checkpoint_tensors(sdir)
    _, _, moe_by_layer, _ = _group_layer_tensors(locations, config.num_hidden_layers)

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu if device == "gpu" and mx.metal.is_available() else mx.cpu)
    distortion = np.zeros((config.num_hidden_layers, config.num_experts), dtype=np.float64)
    all_idx = mx.arange(config.num_experts, dtype=mx.int32)

    try:
        with ExitStack() as stack:
            fp_cache = {
                sp: stack.enter_context(sp.open("rb"))
                for sp in sorted({loc.shard for loc in locations.values()})
            }
            for li in range(config.num_hidden_layers):
                gu_src, dn_src = _load_layer_experts(config, li, moe_by_layer[li], fp_cache)
                layer_err = np.zeros((config.num_experts,), dtype=np.float64)
                for proj in (gu_src, dn_src):
                    w_ref_bf16 = _dequantize_subset_bf16(proj, all_idx)
                    w_ref_f32 = w_ref_bf16.astype(mx.float32)  # guard: allow-fp32
                    q3_w, q3_s, q3_b = mx.quantize(
                        w_ref_bf16, group_size=DEFAULT_GROUP_SIZE, bits=3, mode="affine"
                    )
                    w_q3_f32 = mx.dequantize(
                        q3_w,
                        q3_s,
                        q3_b,
                        group_size=DEFAULT_GROUP_SIZE,
                        bits=3,
                        mode="affine",
                        dtype=mx.float32,  # guard: allow-fp32
                    )
                    err_q3 = mx.sum(mx.square(w_ref_f32 - w_q3_f32), axis=(-2, -1))
                    if _is_bit_exact_q4_g64(proj):
                        # Source is already Q4_g64, so err_q4 == 0.0 relative to source.
                        delta = err_q3
                    else:
                        q4_w, q4_s, q4_b = mx.quantize(
                            w_ref_bf16, group_size=DEFAULT_GROUP_SIZE, bits=4, mode="affine"
                        )
                        w_q4_f32 = mx.dequantize(
                            q4_w,
                            q4_s,
                            q4_b,
                            group_size=DEFAULT_GROUP_SIZE,
                            bits=4,
                            mode="affine",
                            dtype=mx.float32,  # guard: allow-fp32
                        )
                        err_q4 = mx.sum(mx.square(w_ref_f32 - w_q4_f32), axis=(-2, -1))
                        delta = mx.maximum(err_q3 - err_q4, 0.0)
                    mx.eval(delta)  # guard: allow-eval
                    layer_err += np.asarray(delta, dtype=np.float64)
                distortion[li] = np.maximum(layer_err, 1e-12)
                del gu_src, dn_src
                mx.clear_cache()
    finally:
        mx.set_default_device(prev_dev)
    return distortion


def _build_rtaq_mask_from_scores(
    rtaq_scores: np.ndarray,
    *,
    reserve_count: int,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Pin the top `reserve_count` `</think>`-termination experts (`RTAQ`)."""
    scores = np.asarray(rtaq_scores, dtype=np.float64)
    mask = np.zeros(scores.shape, dtype=bool)
    k = int(reserve_count)
    if k <= 0 or float(np.max(scores)) <= 0.0:
        return mask
    cand = scores.copy()
    if exclude_mask is not None:
        cand = np.where(exclude_mask, -1.0, cand)
    flat = cand.reshape(-1)
    pos_idx = np.where(flat > 0.0)[0]
    if pos_idx.size == 0:
        return mask
    k = min(k, int(pos_idx.size))
    top_local = pos_idx[np.argsort(flat[pos_idx])[::-1][:k]]
    mask.reshape(-1)[top_local] = True
    return mask


def calibrate_qwen4_mixed_bit(
    model_dir: str | Path,
    *,
    prompts: Sequence[str] | None = None,
    token_sequences: Sequence[Sequence[int]] | None = None,
    max_seq_len: int = 192,
    rtaq_reserve_frac: float = DEFAULT_RTAQ_RESERVE_FRAC,
    ple_mmap: str = "auto",
    device: str = "cpu",
    fp32_router: bool = True,
    lock_path: str | Path | None = None,
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
) -> MixedBitCalibration:
    """Lightweight multi-domain Zipf traffic, `</think>` RTAQ, and shard distortion calibrator.

    Hooks `layer.mlp.route` across all decoder layers on multi-domain prompts (math CoT with
    `</think>`, coding, structured JSON, factual prose) to measure `(traffic_counts[L, E],
    think_end_counts[L, E])`, then streams source shards layer-by-layer for exact `(Q4 -> Q3)`
    distortion `expert_distortion[L, E]`.
    """
    if not isinstance(fp32_router, bool):
        raise ValueError(f"fp32_router must be a bool, got {type(fp32_router).__name__}")
    if isinstance(max_seq_len, (bool, np.bool_)) or not isinstance(max_seq_len, (int, np.integer)) or int(max_seq_len) <= 0:
        raise ValueError(f"max_seq_len must be a positive int, got {max_seq_len!r}")
    _validate_min_free_mem_gib_arg(min_free_mem_gib)
    with optional_locked_swap_window(
        lock_path,
        label="fast_qwen4_calibrate",
        min_free_mem_gib=min_free_mem_gib,
        free_mem_reader=free_mem_reader,
    ):
        return _calibrate_qwen4_mixed_bit_guarded(
            model_dir,
            prompts=prompts,
            token_sequences=token_sequences,
            max_seq_len=max_seq_len,
            rtaq_reserve_frac=rtaq_reserve_frac,
            ple_mmap=ple_mmap,
            device=device,
            fp32_router=fp32_router,
        )


def _calibrate_qwen4_mixed_bit_guarded(
    model_dir: str | Path,
    *,
    prompts: Sequence[str] | None = None,
    token_sequences: Sequence[Sequence[int]] | None = None,
    max_seq_len: int = 192,
    rtaq_reserve_frac: float = DEFAULT_RTAQ_RESERVE_FRAC,
    ple_mmap: str = "auto",
    device: str = "cpu",
    fp32_router: bool = True,
) -> MixedBitCalibration:
    import mlx.core as mx

    from . import _decode_kernels as decode_kernels
    from ._checkpoint import load_qwen4_model
    from .chat import THINK_C
    from .model import Qwen4Config
    from .tokenizer import Qwen4Tokenizer

    if not isinstance(fp32_router, bool):
        raise ValueError(f"fp32_router must be a bool, got {type(fp32_router).__name__}")
    if isinstance(max_seq_len, (bool, np.bool_)) or not isinstance(max_seq_len, (int, np.integer)) or int(max_seq_len) <= 0:
        raise ValueError(f"max_seq_len must be a positive int, got {max_seq_len!r}")
    max_len_i = int(max_seq_len)
    sdir = Path(model_dir)
    config = Qwen4Config.from_model_dir(sdir)
    l_cnt = int(config.num_hidden_layers)
    e_cnt = int(config.num_experts)

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu if device == "gpu" and mx.metal.is_available() else mx.cpu)

    traffic = np.zeros((l_cnt, e_cnt), dtype=np.float64)
    think_end_counts = np.zeros((l_cnt, e_cnt), dtype=np.float64)
    think_close_ids: set[int] = set()

    try:
        if token_sequences is not None:
            encoded_seqs = [
                trimmed
                for seq in token_sequences
                if len(seq) > 0 and len(trimmed := list(seq)[:max_len_i]) > 0
            ]
            if not encoded_seqs:
                raise ValueError("Calibration requires at least one non-empty prompt or token sequence")
            if (sdir / "tiktoken.model").is_file() and (sdir / "tokenizer_config.json").is_file():
                try:
                    tok = Qwen4Tokenizer(sdir)
                    think_close_ids = set(tok.encode(THINK_C, allow_special=True))
                except (OSError, ValueError, KeyError) as exc:
                    warnings.warn(
                        f"Failed to load Qwen4Tokenizer from {sdir} while resolving RTAQ "
                        f"</think> token IDs ({exc}); proceeding with empty think_close_ids.",
                        UserWarning,
                        stacklevel=2,
                    )
                    think_close_ids = set()
        else:
            tok = Qwen4Tokenizer(sdir)
            think_close_ids = set(tok.encode(THINK_C, allow_special=True))
            prompt_list = list(prompts) if prompts is not None else list(DEFAULT_MULTIDOMAIN_CALIBRATION_PROMPTS)
            encoded_seqs = [
                trimmed
                for p in prompt_list
                if len(trimmed := tok.encode(p, allow_special=True)[:max_len_i]) > 0
            ]
            if not encoded_seqs:
                raise ValueError("Calibration requires at least one non-empty prompt or token sequence")

        model = load_qwen4_model(
            sdir,
            load_mtp=False,
            ple_mmap=ple_mmap,
            cold_head=False,
            cold_expert_offload_ratio=0.0,
            fp32_router=fp32_router,
        )
        try:
            captured_indices: list[list[Any]] = [[] for _ in range(l_cnt)]
            hook_state = threading.local()
            hook_state.active = False
            hook_state.active_layer = -1
            hook_state.in_route_hook = False
            patched_attrs: list[tuple[Any, str, bool, Any]] = []

            def _patch_attr(obj: Any, attr: str, value: Any) -> None:
                obj_dict = getattr(obj, "__dict__", None)
                if obj_dict is not None:
                    had = attr in obj_dict
                    prev = obj_dict[attr] if had else None
                else:
                    had = hasattr(obj, attr)
                    prev = getattr(obj, attr) if had else None
                object.__setattr__(obj, attr, value)
                patched_attrs.append((obj, attr, had, prev))

            def _make_route_hook(layer_i: int, fn: Any) -> Any:
                def _hooked_route(x: Any, *, exact: bool = False) -> Any:
                    if not getattr(hook_state, "active", False):
                        return fn(x, exact=exact)
                    prev_l = int(getattr(hook_state, "active_layer", -1))
                    prev_in = bool(getattr(hook_state, "in_route_hook", False))
                    hook_state.active_layer = layer_i
                    hook_state.in_route_hook = True
                    try:
                        indices, scores = fn(x, exact=exact)
                    finally:
                        hook_state.in_route_hook = prev_in
                        hook_state.active_layer = prev_l
                    captured_indices[layer_i].append(indices.astype(mx.int32))
                    return indices, scores

                return _hooked_route

            def _make_layer_scope(layer_i: int, fn: Any) -> Any:
                def _scoped(*args: Any, **kwargs: Any) -> Any:
                    if not getattr(hook_state, "active", False):
                        return fn(*args, **kwargs)
                    prev_l = int(getattr(hook_state, "active_layer", -1))
                    hook_state.active_layer = layer_i
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        hook_state.active_layer = prev_l

                return _scoped

            def _make_kernel_hook(fn: Any) -> Any:
                def _hooked_kernel(*args: Any, **kwargs: Any) -> Any:
                    if not getattr(hook_state, "active", False):
                        return fn(*args, **kwargs)
                    out = fn(*args, **kwargs)
                    if not getattr(hook_state, "in_route_hook", False):
                        target_l = int(getattr(hook_state, "active_layer", -1))
                        if not (0 <= target_l < l_cnt):
                            target_l = next(
                                (i for i, chunks in enumerate(captured_indices) if not chunks),
                                -1,
                            )
                        if 0 <= target_l < l_cnt:
                            captured_indices[target_l].append(out[0].astype(mx.int32))
                    return out

                return _hooked_kernel

            try:
                for li, layer in enumerate(model.layers):
                    mlp = layer.mlp
                    # Bypass `mlx.nn.Module.__setattr__` (dict subclass) via `object.__setattr__`
                    # so `self.route(...)` resolves the hook, and scope `components*` so fused
                    # `_decode_kernels.moe_route_{fp32,b1}` calls attribute to the active layer.
                    _patch_attr(mlp, "route", _make_route_hook(li, mlp.route))
                    for scope_name in ("components", "components_sorted"):
                        if hasattr(mlp, scope_name):
                            _patch_attr(mlp, scope_name, _make_layer_scope(li, getattr(mlp, scope_name)))
                for kname in ("moe_route_fp32", "moe_route_b1"):
                    if hasattr(decode_kernels, kname):
                        _patch_attr(decode_kernels, kname, _make_kernel_hook(getattr(decode_kernels, kname)))

                for seq in encoded_seqs:
                    think_pos: list[int] = []
                    if think_close_ids:
                        for pos, tid in enumerate(seq):
                            if tid in think_close_ids:
                                # Mark </think> token and immediate neighbor tokens (RTAQ termination window)
                                for off in (-1, 0, 1):
                                    if 0 <= pos + off < len(seq):
                                        think_pos.append(pos + off)
                    for chunks in captured_indices:
                        chunks.clear()
                    tok_mx = mx.array(np.asarray([seq], dtype=np.int32), dtype=mx.int32)
                    hook_state.active_layer = -1
                    hook_state.in_route_hook = False
                    hook_state.active = True
                    try:
                        h = model.forward_hidden(tok_mx)
                    finally:
                        hook_state.active = False
                    eval_targets = [h, *(arr for chunks in captured_indices for arr in chunks)]
                    mx.eval(*eval_targets)  # guard: allow-eval
                    for li, chunks in enumerate(captured_indices):
                        if not chunks:
                            continue
                        if len(chunks) == 1:
                            idx_np = np.asarray(chunks[0])  # guard: allow-sync
                            rows = idx_np.reshape(-1, idx_np.shape[-1])
                        else:
                            rows = np.concatenate(
                                [np.asarray(arr).reshape(-1, arr.shape[-1]) for arr in chunks],  # guard: allow-sync
                                axis=0,
                            )
                        np.add.at(traffic[li], rows.reshape(-1), 1.0)
                        if think_pos:
                            for pos in think_pos:
                                if 0 <= pos < rows.shape[0]:
                                    np.add.at(think_end_counts[li], rows[pos], 1.0)
                        chunks.clear()
                    del h
                    mx.clear_cache()
            finally:
                hook_state.active = False
                for obj, attr, had, prev in reversed(patched_attrs):
                    if had:
                        object.__setattr__(obj, attr, prev)
                    else:
                        object.__delattr__(obj, attr)
        finally:
            model.close()
            del model
            gc.collect()
            mx.clear_cache()
    finally:
        mx.set_default_device(prev_dev)

    distortion = compute_expert_distortion_from_shards(sdir, device=device)
    # Layer sensitivity weight proportional to expected Q4->Q3 distortion under empirical routing
    pi_norm = traffic / np.maximum(np.sum(traffic, axis=1, keepdims=True), 1.0)
    kl_layer = np.maximum(np.sum(pi_norm * distortion, axis=1), 1e-12)

    reserve_n = int(round(max(0.0, float(rtaq_reserve_frac)) * float(l_cnt * e_cnt)))
    rtaq_mask = _build_rtaq_mask_from_scores(think_end_counts, reserve_count=reserve_n)

    return MixedBitCalibration(
        traffic_counts=traffic,
        expert_distortion=distortion,
        kl_frozen_layer=kl_layer,
        rtaq_mask=rtaq_mask if np.any(rtaq_mask) else None,
        rtaq_scores=think_end_counts if np.any(think_end_counts > 0.0) else None,
        source="multidomain_calibrated",
        metadata={
            "num_sequences": len(encoded_seqs),
            "total_tokens": int(sum(len(s) for s in encoded_seqs)),
            "max_seq_len": int(max_seq_len),
            "rtaq_reserve_frac": float(rtaq_reserve_frac),
            "rtaq_pinned": int(np.sum(rtaq_mask)),
            "fp32_router": bool(fp32_router),
        },
    )


def _solve_allocation_plan(
    config: Qwen4Config,
    cal: MixedBitCalibration,
    *,
    target_avg_bits: float,
    budget_regime: str,
    pi_gamma: float,
    impute_unvisited: str,
    force_full_layers: Sequence[int] | None,
    rtaq_reserve_frac: float,
    n_hot_per_layer: Sequence[int] | None,
    permutations: Sequence[Sequence[int]] | np.ndarray | None,
) -> dict[str, Any]:
    l_cnt = int(config.num_hidden_layers)
    e_cnt = int(config.num_experts)

    if not (3.0 <= float(target_avg_bits) <= 4.0):
        raise ValueError(f"target_avg_bits must be in [3.0, 4.0], got {target_avg_bits}")

    # Direct explicit plan (n_hot_per_layer + permutations)
    if n_hot_per_layer is not None and permutations is not None:
        n_hot = np.asarray(n_hot_per_layer, dtype=np.int32).reshape(-1)
        perm = np.asarray(permutations, dtype=np.int32)
        if n_hot.shape != (l_cnt,) or np.any((n_hot < 0) | (n_hot > e_cnt)):
            raise ValueError(f"Invalid n_hot_per_layer {n_hot.tolist()} for L={l_cnt}, E={e_cnt}")
        if perm.shape != (l_cnt, e_cnt):
            raise ValueError(f"permutations shape {perm.shape} != {(l_cnt, e_cnt)}")
        old_to_new = np.zeros_like(perm)
        for li in range(l_cnt):
            if not np.array_equal(np.sort(perm[li]), np.arange(e_cnt, dtype=np.int32)):
                raise ValueError(f"Layer {li}: invalid expert permutation")
            old_to_new[li] = np.argsort(perm[li]).astype(np.int32)
        return {
            "n_hot": n_hot,
            "new_to_old": perm,
            "old_to_new": old_to_new,
            "avg_bits": round(3.0 + float(np.sum(n_hot)) / float(l_cnt * e_cnt), 4),
            "force_full_layers": [int(li) for li in range(l_cnt) if int(n_hot[li]) == e_cnt],
            "rtaq_reserve_count": 0,
            "budget_regime": budget_regime,
        }

    if cal.expert_distortion is None:
        raise ValueError("expert_distortion must be computed before solving Zipf-KKT allocation")

    kl_layer = (
        cal.kl_frozen_layer
        if cal.kl_frozen_layer is not None
        else np.maximum(np.mean(cal.expert_distortion, axis=1), 1e-12)
    )

    # Resolve factual floor layers (default L24-25 when checkpoint has >= 26 layers)
    if force_full_layers is None:
        default_floor = [li for li in DEFAULT_FACTUAL_FLOOR_LAYERS if 0 <= li < l_cnt]
        total_slots_cand = (
            int(sum(int(v) for v in n_hot_per_layer))
            if n_hot_per_layer is not None
            else int(round((float(target_avg_bits) - 3.0) * float(l_cnt * e_cnt)))
        )
        eff_floor = (
            default_floor
            if (default_floor and n_hot_per_layer is None and len(default_floor) * e_cnt <= total_slots_cand)
            else []
        )
    else:
        eff_floor = sorted({int(li) for li in force_full_layers})
        for li in eff_floor:
            if not 0 <= li < l_cnt:
                raise ValueError(f"force_full_layers index {li} out of range [0, {l_cnt})")

    # Resolve total_hot_slots and RTAQ reserve mask
    from fast_shared.mixed_bit_calibrator import allocate_moe_zipf_kkt

    if n_hot_per_layer is not None:
        n_hot_override = [int(v) for v in n_hot_per_layer]
        if len(n_hot_override) != l_cnt or any(v < 0 or v > e_cnt for v in n_hot_override):
            raise ValueError(f"Invalid n_hot_per_layer={n_hot_override} for L={l_cnt}, E={e_cnt}")
        # Rank experts within each layer using canonical Zipf-KKT scores
        alloc_full = allocate_moe_zipf_kkt(
            cal.traffic_counts,
            kl_layer,
            cal.expert_distortion,
            total_hot_slots=sum(n_hot_override),
            budget_regime=budget_regime,
            pi_gamma=pi_gamma,
            impute_unvisited=impute_unvisited,
            force_full_layers=(),
            rtaq_reserve_mask=None,
        )
        scores = alloc_full["scores"]
        n_hot = np.asarray(n_hot_override, dtype=np.int32)
        new_to_old = np.zeros((l_cnt, e_cnt), dtype=np.int32)
        old_to_new = np.zeros((l_cnt, e_cnt), dtype=np.int32)
        for li in range(l_cnt):
            order = np.argsort(scores[li])[::-1].astype(np.int32)
            new_to_old[li] = order
            old_to_new[li] = np.argsort(order).astype(np.int32)
        return {
            "n_hot": n_hot,
            "new_to_old": new_to_old,
            "old_to_new": old_to_new,
            "avg_bits": round(3.0 + float(np.sum(n_hot)) / float(l_cnt * e_cnt), 4),
            "force_full_layers": eff_floor,
            "rtaq_reserve_count": 0,
            "budget_regime": budget_regime,
        }

    total_hot_slots = int(round((float(target_avg_bits) - 3.0) * float(l_cnt * e_cnt)))
    total_hot_slots = max(0, min(l_cnt * e_cnt, total_hot_slots))

    floor_mask = np.zeros((l_cnt, e_cnt), dtype=bool)
    for li in eff_floor:
        floor_mask[li, :] = True

    rtaq_mask: np.ndarray | None = None
    if cal.rtaq_mask is not None:
        rtaq_mask = np.asarray(cal.rtaq_mask, dtype=bool)
    elif cal.rtaq_scores is not None and float(rtaq_reserve_frac) > 0.0:
        rem_after_floor = max(0, total_hot_slots - int(np.sum(floor_mask)))
        req_rtaq = min(rem_after_floor, int(round(float(rtaq_reserve_frac) * float(l_cnt * e_cnt))))
        rtaq_mask = _build_rtaq_mask_from_scores(
            cal.rtaq_scores, reserve_count=req_rtaq, exclude_mask=floor_mask
        )

    # Guard against auto-calibrated RTAQ overflow when total_hot_slots is tight (e.g. target=3.0)
    if rtaq_mask is not None and cal.source == "multidomain_calibrated":
        rem_after_floor = max(0, total_hot_slots - int(np.sum(floor_mask)))
        extra_rtaq = rtaq_mask & (~floor_mask)
        if int(np.sum(extra_rtaq)) > rem_after_floor:
            if cal.rtaq_scores is not None and rem_after_floor > 0:
                rtaq_mask = _build_rtaq_mask_from_scores(
                    cal.rtaq_scores, reserve_count=rem_after_floor, exclude_mask=floor_mask
                )
            else:
                rtaq_mask = None

    alloc = allocate_moe_zipf_kkt(
        cal.traffic_counts,
        kl_layer,
        cal.expert_distortion,
        total_hot_slots=total_hot_slots,
        budget_regime=budget_regime,
        pi_gamma=pi_gamma,
        impute_unvisited=impute_unvisited,
        force_full_layers=eff_floor,
        rtaq_reserve_mask=rtaq_mask,
    )
    rtaq_count = int(np.sum(rtaq_mask)) if rtaq_mask is not None else 0
    return {
        "n_hot": alloc["n_hot"],
        "new_to_old": alloc["new_to_old"],
        "old_to_new": alloc["old_to_new"],
        "avg_bits": alloc["avg_bits"],
        "force_full_layers": eff_floor,
        "rtaq_reserve_count": rtaq_count,
        "budget_regime": budget_regime,
    }


def _clean_config_quantization_overrides(cfg_raw: dict[str, Any], num_layers: int) -> None:
    """Drop stale per-layer `switch_mlp` quantization overrides replaced by mixed-bit tensors."""
    replaced_suffixes = (
        ".mlp.switch_mlp.gate_proj",
        ".mlp.switch_mlp.up_proj",
        ".mlp.switch_mlp.gate_up_proj",
        ".mlp.switch_mlp.down_proj",
        ".mlp.experts.gate_proj",
        ".mlp.experts.up_proj",
        ".mlp.experts.gate_up_proj",
        ".mlp.experts.down_proj",
    )
    for tbl_key in ("quantization", "quantization_config"):
        tbl = cfg_raw.get(tbl_key)
        if not isinstance(tbl, dict):
            continue
        for k in list(tbl.keys()):
            if any(k.endswith(sfx) or k.endswith(sfx + ".weight") for sfx in replaced_suffixes):
                m = _LAYER_KEY_RE.match(k)
                if m is not None and 0 <= int(m.group("layer")) < int(num_layers):
                    tbl.pop(k, None)


def _copy_auxiliary_files(source_dir: Path, output_dir: Path) -> None:
    """Copy tokenizer, chat template, and auxiliary JSON/Python metadata files verbatim."""
    skip_exact = {"config.json", "model.safetensors.index.json", "expert_permutation.json", "pack_manifest.json"}
    for item in sorted(source_dir.iterdir()):
        if item.name in skip_exact or item.name.endswith(".safetensors") or item.name.startswith("."):
            continue
        if item.is_file():
            shutil.copy2(item, output_dir / item.name)


def pack_mixed_bit_checkpoint(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    target_avg_bits: float = DEFAULT_TARGET_AVG_BITS,
    calibration_path: str | Path | None = None,
    calibration: MixedBitCalibration | Mapping[str, Any] | None = None,
    run_calibration: bool | None = None,
    calibration_prompts: Sequence[str] | None = None,
    n_hot_per_layer: Sequence[int] | None = None,
    permutations: Sequence[Sequence[int]] | np.ndarray | None = None,
    budget_regime: str = "storage",
    pi_gamma: float = DEFAULT_PI_GAMMA,
    impute_unvisited: str = "median",
    force_full_layers: Sequence[int] | None = None,
    rtaq_reserve_frac: float = DEFAULT_RTAQ_RESERVE_FRAC,
    allow_quantized_router: bool = False,
    quantize_router_bits: int | None = None,
    center_quantized_router: bool = True,
    center_router_for_bf16_output: bool = False,
    min_router_common_mode_energy_frac: float | None = None,
    strip_vision: bool = False,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    verify_routing: bool = True,
    device: str = "cpu",
    scale_dtype: str = "bfloat16",
    gptq_damp_ratio: float = DEFAULT_GPTQ_DAMP_RATIO,
    lock_path: str | Path | None = None,
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
) -> PackMixedReport:
    """Stream-pack a Qwen4 checkpoint into offline-permuted `[0, n_hot) Q4_g64 | [n_hot, E) Q3_g64`."""
    sdir = Path(source_dir).resolve()
    odir = Path(output_dir).resolve()
    if sdir == odir:
        raise ValueError("output_dir must differ from source_dir (never overwrite source in place)")
    if not (sdir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {sdir}")
    if calibration_path is not None and calibration is not None:
        raise ValueError("Provide at most one of calibration_path or calibration")
    if quantize_router_bits is not None:
        if not allow_quantized_router:
            raise ValueError(
                "quantize_router_bits requires allow_quantized_router=True "
                "(default mlp.gate floor is unquantized >= BF16)."
            )
        if isinstance(quantize_router_bits, bool) or not isinstance(quantize_router_bits, int):
            raise ValueError(
                f"quantize_router_bits must be an int in {sorted(ALLOWED_QUANT_BITS)}, got {quantize_router_bits!r}"
            )
        if quantize_router_bits not in ALLOWED_QUANT_BITS:
            raise ValueError(
                f"Unsupported quantize_router_bits={quantize_router_bits}; expected one of {sorted(ALLOWED_QUANT_BITS)}"
            )
        if center_router_for_bf16_output:
            raise ValueError(
                "quantize_router_bits and center_router_for_bf16_output=True are mutually exclusive."
            )

    _validate_min_free_mem_gib_arg(min_free_mem_gib)
    with optional_locked_swap_window(
        lock_path,
        label="fast_qwen4_pack_mixed",
        min_free_mem_gib=min_free_mem_gib,
        free_mem_reader=free_mem_reader,
    ) as lock_info:
        return _pack_mixed_bit_checkpoint_guarded(
            sdir=sdir,
            odir=odir,
            target_avg_bits=target_avg_bits,
            calibration_path=calibration_path,
            calibration=calibration,
            run_calibration=run_calibration,
            calibration_prompts=calibration_prompts,
            n_hot_per_layer=n_hot_per_layer,
            permutations=permutations,
            budget_regime=budget_regime,
            pi_gamma=pi_gamma,
            impute_unvisited=impute_unvisited,
            force_full_layers=force_full_layers,
            rtaq_reserve_frac=rtaq_reserve_frac,
            allow_quantized_router=allow_quantized_router,
            quantize_router_bits=quantize_router_bits,
            center_quantized_router=center_quantized_router,
            center_router_for_bf16_output=center_router_for_bf16_output,
            min_router_common_mode_energy_frac=min_router_common_mode_energy_frac,
            strip_vision=strip_vision,
            max_shard_bytes=max_shard_bytes,
            verify_routing=verify_routing,
            device=device,
            scale_dtype=scale_dtype,
            gptq_damp_ratio=gptq_damp_ratio,
            lock_info=lock_info,
        )


def _pack_mixed_bit_checkpoint_guarded(
    *,
    sdir: Path,
    odir: Path,
    target_avg_bits: float,
    calibration_path: str | Path | None,
    calibration: MixedBitCalibration | Mapping[str, Any] | None,
    run_calibration: bool | None,
    calibration_prompts: Sequence[str] | None,
    n_hot_per_layer: Sequence[int] | None,
    permutations: Sequence[Sequence[int]] | np.ndarray | None,
    budget_regime: str,
    pi_gamma: float,
    impute_unvisited: str,
    force_full_layers: Sequence[int] | None,
    rtaq_reserve_frac: float,
    allow_quantized_router: bool,
    quantize_router_bits: int | None,
    center_quantized_router: bool,
    center_router_for_bf16_output: bool,
    min_router_common_mode_energy_frac: float | None,
    strip_vision: bool,
    max_shard_bytes: int,
    verify_routing: bool,
    device: str,
    scale_dtype: str,
    gptq_damp_ratio: float,
    lock_info: Any,
) -> PackMixedReport:
    import mlx.core as mx

    from .model import Qwen4Config

    cfg_raw = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    eff_scale_dtype = (
        "float16"
        if str(scale_dtype).strip().lower() in ("float16", "f16", "fp16")
        else "bfloat16"
    )
    config = Qwen4Config.from_model_dir(sdir)
    l_cnt = int(config.num_hidden_layers)
    e_cnt = int(config.num_experts)

    locations, src_meta = _scan_checkpoint_tensors(sdir)
    source_total_bytes = sum(loc.nbytes for loc in locations.values())
    prefixes, router_by_layer, moe_by_layer, passthrough_keys = _group_layer_tensors(locations, l_cnt)

    # 1. Fail-fast router precision check (`mlp.gate >= BF16`!) + S2 opt-in pre-flight checks
    _validate_routers(router_by_layer, l_cnt, allow_quantized_router=allow_quantized_router)
    if min_router_common_mode_energy_frac is not None:
        if isinstance(min_router_common_mode_energy_frac, bool):
            raise ValueError(
                "min_router_common_mode_energy_frac must be a float in [0.0, 1.0], not bool"
            )
        min_cm_val = float(min_router_common_mode_energy_frac)
        if not math.isfinite(min_cm_val) or not (0.0 <= min_cm_val <= 1.0):
            raise ValueError(
                f"min_router_common_mode_energy_frac must be finite in [0.0, 1.0], got {min_router_common_mode_energy_frac!r}"
            )
    if quantize_router_bits is not None or center_router_for_bf16_output:
        if (quantize_router_bits is not None and center_quantized_router) or center_router_for_bf16_output:
            # Fail-fast G3 config guard BEFORE calibration or output_dir creation!
            resolve_router_activation(cfg_raw, explicit_activation="softmax")
        for li in range(l_cnt):
            r_map = router_by_layer[li]
            w_loc = r_map["weight"]
            has_quant_aux = any(k in r_map for k in ("scales", "biases", "weight_scale_inv"))
            if has_quant_aux or w_loc.dtype not in _FLOAT_DTYPES:
                raise ValueError(
                    f"Layer {li}: refusing router centering/re-quantization on already-quantized "
                    f"or non-float router {w_loc.key!r} (dtype={w_loc.dtype}, fields={sorted(r_map)}; "
                    "no double quantization)."
                )
            if len(w_loc.shape) != 2 or int(w_loc.shape[0]) < 2:
                raise ValueError(
                    f"Layer {li}: invalid MoE router shape {w_loc.shape} for {w_loc.key!r} (expected 2D with E >= 2)"
                )
            if quantize_router_bits is not None and int(w_loc.shape[1]) % DEFAULT_GROUP_SIZE != 0:
                raise ValueError(
                    f"Layer {li}: router hidden_size={int(w_loc.shape[1])} not divisible by group_size={DEFAULT_GROUP_SIZE}"
                )

    # 2. Resolve calibration & Zipf-KKT allocation plan
    eff_regime = str(budget_regime)
    if n_hot_per_layer is not None and permutations is not None:
        cal = MixedBitCalibration(
            traffic_counts=np.ones((l_cnt, e_cnt), dtype=np.float64),
            expert_distortion=np.ones((l_cnt, e_cnt), dtype=np.float64),
            source="explicit_plan",
        )
    elif calibration_path is not None:
        cal = MixedBitCalibration.from_json_file(
            calibration_path, num_layers=l_cnt, num_experts=e_cnt
        )
        if cal.expert_distortion is None:
            dist = compute_expert_distortion_from_shards(sdir, device=device)
            cal = MixedBitCalibration(
                traffic_counts=cal.traffic_counts,
                expert_distortion=dist,
                kl_frozen_layer=cal.kl_frozen_layer,
                rtaq_mask=cal.rtaq_mask,
                rtaq_scores=cal.rtaq_scores,
                source=f"{cal.source}+shard_distortion",
                metadata=cal.metadata,
            )
    elif calibration is not None:
        cal = (
            calibration
            if isinstance(calibration, MixedBitCalibration)
            else MixedBitCalibration.from_dict(
                calibration, num_layers=l_cnt, num_experts=e_cnt, source="in_memory"
            )
        )
        if cal.expert_distortion is None:
            dist = compute_expert_distortion_from_shards(sdir, device=device)
            cal = MixedBitCalibration(
                traffic_counts=cal.traffic_counts,
                expert_distortion=dist,
                kl_frozen_layer=cal.kl_frozen_layer,
                rtaq_mask=cal.rtaq_mask,
                rtaq_scores=cal.rtaq_scores,
                source=f"{cal.source}+shard_distortion",
                metadata=cal.metadata,
            )
    elif run_calibration is True or (
        run_calibration is None
        and n_hot_per_layer is None
        and (sdir / "tiktoken.model").is_file()
        and (sdir / "tokenizer_config.json").is_file()
    ):
        cal = calibrate_qwen4_mixed_bit(
            sdir,
            prompts=calibration_prompts,
            rtaq_reserve_frac=rtaq_reserve_frac,
            device=device,
        )
    else:
        # Distortion-only shard streaming (DuoRate decode-read regime: never raw frequency without distortion!)
        dist = compute_expert_distortion_from_shards(sdir, device=device)
        cal = MixedBitCalibration(
            traffic_counts=np.ones((l_cnt, e_cnt), dtype=np.float64),
            expert_distortion=dist,
            kl_frozen_layer=np.maximum(np.mean(dist, axis=1), 1e-12),
            source="shard_distortion_only",
        )
        eff_regime = "decode_read"

    plan = _solve_allocation_plan(
        config,
        cal,
        target_avg_bits=target_avg_bits,
        budget_regime=eff_regime,
        pi_gamma=pi_gamma,
        impute_unvisited=impute_unvisited,
        force_full_layers=force_full_layers,
        rtaq_reserve_frac=rtaq_reserve_frac,
        n_hot_per_layer=n_hot_per_layer,
        permutations=permutations,
    )
    n_hot_arr: np.ndarray = plan["n_hot"]
    new_to_old: np.ndarray = plan["new_to_old"]
    old_to_new: np.ndarray = plan["old_to_new"]

    # 3. Stream pass-through tensors and layer-by-layer permuted mixed-bit MoE layers
    odir.mkdir(parents=True, exist_ok=True)
    out_meta = dict(src_meta)
    out_meta["format"] = "pt"
    out_meta["fast_qwen4_mixed_bit_format"] = "qwen4_mixed_q4_q3_g64_v1"
    writer = _StreamingSafetensorsWriter(
        odir, max_shard_bytes=max_shard_bytes, metadata=out_meta
    )

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu if device == "gpu" and mx.metal.is_available() else mx.cpu)

    hot_bit_exact_layers = 0
    cold_requant_experts = 0
    perm_reports: list[PermutationVerificationReport] = []
    router_centering_receipts: list[dict[str, Any]] = []
    router_centering_applied = 0
    max_perm_diff = 0.0

    if quantize_router_bits is not None:
        from fast_shared.gptq_mlx_packer import _quantize_gptq_arrays_core, pack_q_int_u32

    try:
        with ExitStack() as stack:
            fp_cache = {
                sp: stack.enter_context(sp.open("rb"))
                for sp in sorted({loc.shard for loc in locations.values()})
            }

            # Stream pass-through tensors in shard/offset order for sequential disk I/O
            ordered_pt = sorted(
                passthrough_keys,
                key=lambda k: (str(locations[k].shard), locations[k].data_start),
            )
            for k in ordered_pt:
                if strip_vision and k.startswith(("visual.", "vision_tower.", "vision_model.")):
                    continue
                loc = locations[k]
                writer.add_raw(loc.key, loc.dtype, loc.shape, _read_raw_bytes(loc, fp_cache))

            # Stream decoder layers one at a time (peak ~1 layer in RAM)
            for li in range(l_cnt):
                prefix = prefixes.get(li, "")
                perm_l = new_to_old[li]
                n_hot_l = int(n_hot_arr[li])
                perm_mx = mx.array(perm_l, dtype=mx.int32)

                # 3a. Permute router (`mlp.gate`) rows by exact `perm_l`
                r_locs = router_by_layer[li]
                r_w_loc = r_locs["weight"]
                w_gate_orig = _read_tensor_mx(r_w_loc, fp_cache)
                w_gate_perm = w_gate_orig[perm_mx]
                mx.eval(w_gate_orig, w_gate_perm)  # guard: allow-eval

                b_gate_orig = None
                b_gate_perm = None
                if "bias" in r_locs:
                    b_gate_orig = _read_tensor_mx(r_locs["bias"], fp_cache)
                    b_gate_perm = b_gate_orig[perm_mx]
                    mx.eval(b_gate_orig, b_gate_perm)  # guard: allow-eval

                if "scales" in r_locs or r_w_loc.dtype not in _FLOAT_DTYPES:
                    if quantize_router_bits is not None or center_router_for_bf16_output:
                        raise ValueError(
                            f"Layer {li}: refusing router centering/re-quantization on already-quantized "
                            f"or non-float router {r_w_loc.key!r} (dtype={r_w_loc.dtype}; no double quantization)."
                        )
                    # Only reachable when allow_quantized_router=True
                    if "scales" in r_locs:
                        s_perm = _read_tensor_mx(r_locs["scales"], fp_cache)[perm_mx]
                        writer.add_mx(r_locs["scales"].key, s_perm)
                    if "biases" in r_locs:
                        bi_perm = _read_tensor_mx(r_locs["biases"], fp_cache)[perm_mx]
                        writer.add_mx(r_locs["biases"].key, bi_perm)
                    writer.add_mx(r_w_loc.key, w_gate_perm)
                else:
                    if verify_routing:
                        rep = verify_permutation_invariance(
                            w_gate_orig,
                            w_gate_perm,
                            perm_l,
                            bias_orig=b_gate_orig,
                            bias_perm=b_gate_perm,
                            top_k=config.num_experts_per_tok,
                            layer_idx=li,
                            n_hot=n_hot_l,
                        )
                        perm_reports.append(rep)
                        max_perm_diff = max(
                            max_perm_diff, rep.max_full_logit_abs_diff, rep.max_topk_logit_abs_diff
                        )
                        if not rep.passed:
                            raise RuntimeError(
                                f"Layer {li}: router permutation invariance check failed: {rep.to_dict()}"
                            )

                    if quantize_router_bits is not None:
                        w_gate_perm_np = _mx_float_to_np_f32(w_gate_perm, wire_dtype=r_w_loc.dtype)
                        b_gate_perm_np = (
                            _mx_float_to_np_f32(b_gate_perm, wire_dtype=r_locs["bias"].dtype)
                            if b_gate_perm is not None
                            else None
                        )
                        if center_quantized_router:
                            c_res = center_softmax_moe_router_weights(
                                w_gate_perm_np,
                                bias=b_gate_perm_np,
                                router_activation="softmax",
                                target_path="quantized",
                                tensor_key=r_w_loc.key,
                                model_config=cfg_raw,
                                min_common_mode_energy_frac=min_router_common_mode_energy_frac,
                                bits=int(quantize_router_bits),
                            )
                            w_for_quant_np = c_res.weight.astype(np.float32, copy=False)
                            router_centering_receipts.append(
                                {"layer_idx": li, "key": r_w_loc.key, **c_res.to_receipt_dict()}
                            )
                            if c_res.applied:
                                router_centering_applied += 1
                        else:
                            w_for_quant_np = w_gate_perm_np

                        q_int, q_sc_f32, q_bi_f32, _, used_q_dtype, _ = _quantize_gptq_arrays_core(
                            w_for_quant_np,
                            None,
                            bits=int(quantize_router_bits),
                            group_size=DEFAULT_GROUP_SIZE,
                            scale_dtype=eff_scale_dtype,
                        )
                        w_packed_u32 = pack_q_int_u32(q_int, bits=int(quantize_router_bits))
                        r_prefix = r_w_loc.key[: -len(".weight")]
                        writer.add_raw(
                            r_w_loc.key,
                            "U32",
                            tuple(int(d) for d in w_packed_u32.shape),
                            np.ascontiguousarray(w_packed_u32, dtype=np.dtype("<u4")).tobytes(order="C"),
                        )
                        if used_q_dtype == mx.float16:
                            sc_wire = np.ascontiguousarray(q_sc_f32, dtype=np.dtype("<f2")).tobytes(order="C")
                            bi_wire = np.ascontiguousarray(q_bi_f32, dtype=np.dtype("<f2")).tobytes(order="C")
                            sc_dt = "F16"
                        else:
                            sc_wire = _np_f32_to_bf16_bytes(q_sc_f32)
                            bi_wire = _np_f32_to_bf16_bytes(q_bi_f32)
                            sc_dt = "BF16"
                        writer.add_raw(
                            f"{r_prefix}.scales",
                            sc_dt,
                            tuple(int(d) for d in q_sc_f32.shape),
                            sc_wire,
                        )
                        writer.add_raw(
                            f"{r_prefix}.biases",
                            sc_dt,
                            tuple(int(d) for d in q_bi_f32.shape),
                            bi_wire,
                        )
                    elif center_router_for_bf16_output:
                        w_gate_perm_np = _mx_float_to_np_f32(w_gate_perm, wire_dtype=r_w_loc.dtype)
                        b_gate_perm_np = (
                            _mx_float_to_np_f32(b_gate_perm, wire_dtype=r_locs["bias"].dtype)
                            if b_gate_perm is not None
                            else None
                        )
                        c_res = center_softmax_moe_router_weights(
                            w_gate_perm_np,
                            bias=b_gate_perm_np,
                            router_activation="softmax",
                            target_path="bf16_output_export",
                            tensor_key=r_w_loc.key,
                            model_config=cfg_raw,
                            min_common_mode_energy_frac=min_router_common_mode_energy_frac,
                        )
                        router_centering_receipts.append(
                            {"layer_idx": li, "key": r_w_loc.key, **c_res.to_receipt_dict()}
                        )
                        if c_res.applied:
                            router_centering_applied += 1
                            writer.add_raw(
                                r_w_loc.key,
                                "BF16",
                                tuple(int(d) for d in c_res.weight.shape),
                                _np_f32_to_bf16_bytes(c_res.weight),
                            )
                        else:
                            writer.add_mx(r_w_loc.key, w_gate_perm)
                    else:
                        # Default path: bit-exact uncentered BF16 router (fs-n9uj exclusion fence!)
                        writer.add_mx(r_w_loc.key, w_gate_perm)

                if b_gate_perm is not None:
                    writer.add_mx(r_locs["bias"].key, b_gate_perm)
                del w_gate_orig, w_gate_perm, b_gate_orig, b_gate_perm

                # 3b. Permute & pack SwitchGLU experts: [0, n_hot) Q4_g64 | [n_hot, E) Q3_g64
                gu_src, dn_src = _load_layer_experts(config, li, moe_by_layer[li], fp_cache)
                sw_prefix = f"{prefix}layers.{li}.mlp.switch_mlp."

                hot_ids = perm_l[:n_hot_l]
                cold_ids = perm_l[n_hot_l:]
                layer_hot_exact = True

                if n_hot_l > 0:
                    (gu4_w, gu4_s, gu4_b), gu_exact = _slice_or_quantize_experts(
                        gu_src, hot_ids, target_bits=4, scale_dtype=scale_dtype
                    )
                    (dn4_w, dn4_s, dn4_b), dn_exact = _slice_or_quantize_experts(
                        dn_src, hot_ids, target_bits=4, scale_dtype=scale_dtype
                    )
                    layer_hot_exact = bool(gu_exact and dn_exact)
                    if layer_hot_exact:
                        hot_bit_exact_layers += 1
                    writer.add_mx(sw_prefix + "gate_up_proj_q4.weight", gu4_w)
                    writer.add_mx(sw_prefix + "gate_up_proj_q4.scales", gu4_s)
                    writer.add_mx(sw_prefix + "gate_up_proj_q4.biases", gu4_b)
                    writer.add_mx(sw_prefix + "down_proj_q4.weight", dn4_w)
                    writer.add_mx(sw_prefix + "down_proj_q4.scales", dn4_s)
                    writer.add_mx(sw_prefix + "down_proj_q4.biases", dn4_b)
                    del gu4_w, gu4_s, gu4_b, dn4_w, dn4_s, dn4_b

                if n_hot_l < e_cnt:
                    (gu3_w, gu3_s, gu3_b), _ = _slice_or_quantize_experts(
                        gu_src, cold_ids, target_bits=3, scale_dtype=scale_dtype
                    )
                    (dn3_w, dn3_s, dn3_b), _ = _slice_or_quantize_experts(
                        dn_src, cold_ids, target_bits=3, scale_dtype=scale_dtype
                    )
                    cold_requant_experts += int(cold_ids.size)
                    writer.add_mx(sw_prefix + "gate_up_proj_q3.weight", gu3_w)
                    writer.add_mx(sw_prefix + "gate_up_proj_q3.scales", gu3_s)
                    writer.add_mx(sw_prefix + "gate_up_proj_q3.biases", gu3_b)
                    writer.add_mx(sw_prefix + "down_proj_q3.weight", dn3_w)
                    writer.add_mx(sw_prefix + "down_proj_q3.scales", dn3_s)
                    writer.add_mx(sw_prefix + "down_proj_q3.biases", dn3_b)
                    del gu3_w, gu3_s, gu3_b, dn3_w, dn3_s, dn3_b

                writer.add_mx(sw_prefix + "n_hot", mx.array([n_hot_l], dtype=mx.uint32))
                del gu_src, dn_src
                mx.clear_cache()

        shard_names, _, output_total_bytes = writer.finalize()
    except Exception:
        writer.cleanup()
        raise
    finally:
        mx.set_default_device(prev_dev)
        gc.collect()
        mx.clear_cache()

    # 4. Copy auxiliary files + write config.json (`mixed_bit_experts`) & `expert_permutation.json`
    _copy_auxiliary_files(sdir, odir)

    n_hot_list = [int(v) for v in n_hot_arr.tolist()]
    new_to_old_list = [[int(x) for x in row] for row in new_to_old.tolist()]
    old_to_new_list = [[int(x) for x in row] for row in old_to_new.tolist()]
    created_utc = datetime.now(timezone.utc).isoformat()

    manifest: dict[str, Any] = {
        "format": "qwen4_mixed_q4_q3_g64_v1",
        "created_utc": created_utc,
        "source_dir": str(sdir),
        "num_layers": l_cnt,
        "num_experts": e_cnt,
        "hot_bits": 4,
        "cold_bits": 3,
        "group_size": DEFAULT_GROUP_SIZE,
        "mode": "affine",
        "scale_dtype": eff_scale_dtype,
        "gptq_damp_ratio": float(gptq_damp_ratio),
        "target_avg_bits": float(target_avg_bits),
        "achieved_avg_bits": float(plan["avg_bits"]),
        "budget_regime": str(plan["budget_regime"]),
        "pi_gamma": float(pi_gamma),
        "impute_unvisited": str(impute_unvisited),
        "force_full_layers": list(plan["force_full_layers"]),
        "rtaq_reserve_count": int(plan["rtaq_reserve_count"]),
        "calibration_source": cal.source,
        "n_hot_per_layer": n_hot_list,
        "new_to_old": new_to_old_list,
        "old_to_new": old_to_new_list,
        "router_verification": [r.to_dict() for r in perm_reports],
    }
    if router_centering_receipts or quantize_router_bits is not None or center_router_for_bf16_output:
        manifest["router_centering"] = router_centering_receipts
        manifest["quantize_router_bits"] = (
            int(quantize_router_bits) if quantize_router_bits is not None else None
        )
    final_lock_telemetry = lock_info.finalize() if lock_info is not None else None
    if final_lock_telemetry is not None:
        manifest["lock_telemetry"] = final_lock_telemetry
    manifest_path = odir / "expert_permutation.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    _clean_config_quantization_overrides(cfg_raw, l_cnt)
    if quantize_router_bits is not None:
        r_override = {
            "group_size": DEFAULT_GROUP_SIZE,
            "bits": int(quantize_router_bits),
            "mode": "affine",
        }
        q_tables: list[dict[str, Any]] = []
        for tbl_src in (cfg_raw, cfg_raw.get("text_config")):
            if isinstance(tbl_src, dict):
                for qk in ("quantization", "quantization_config"):
                    if isinstance(tbl_src.get(qk), dict):
                        q_tables.append(tbl_src[qk])
        for tbl in q_tables:
            for li in range(l_cnt):
                r_prefix = router_by_layer[li]["weight"].key[: -len(".weight")]
                r_canon = f"layers.{li}.mlp.gate"
                tbl.pop(f"{r_prefix}.weight", None)
                if r_canon != r_prefix:
                    tbl.pop(r_canon, None)
                    tbl.pop(f"{r_canon}.weight", None)
                tbl[r_prefix] = dict(r_override)
    mixed_meta = {
        "format": "qwen4_mixed_q4_q3_g64_v1",
        "hot_bits": 4,
        "cold_bits": 3,
        "group_size": DEFAULT_GROUP_SIZE,
        "mode": "affine",
        "scale_dtype": eff_scale_dtype,
        "gptq_damp_ratio": float(gptq_damp_ratio),
        "target_avg_bits": float(target_avg_bits),
        "achieved_avg_bits": float(plan["avg_bits"]),
        "budget_regime": str(plan["budget_regime"]),
        "pi_gamma": float(pi_gamma),
        "impute_unvisited": str(impute_unvisited),
        "force_full_layers": list(plan["force_full_layers"]),
        "rtaq_reserve_count": int(plan["rtaq_reserve_count"]),
        "n_hot_per_layer": n_hot_list,
        "expert_permutation": new_to_old_list,
        "expert_permutation_file": manifest_path.name,
        "cascaded_repack": {
            "hot_q4_preserved_bit_exact_layers": int(hot_bit_exact_layers),
            "cold_q3_requantized_experts": int(cold_requant_experts),
            "lossy_transitions": (
                ["q4_g64->q3_g64"] if int(cold_requant_experts) > 0 else []
            ),
        },
    }
    cfg_raw["mixed_bit_experts"] = mixed_meta
    if isinstance(cfg_raw.get("text_config"), dict):
        cfg_raw["text_config"]["mixed_bit_experts"] = mixed_meta
    (odir / "config.json").write_text(json.dumps(cfg_raw, indent=2) + "\n", encoding="utf-8")

    all_verified = bool(perm_reports) and all(r.passed for r in perm_reports)
    return PackMixedReport(
        source_dir=str(sdir),
        output_dir=str(odir),
        num_layers=l_cnt,
        num_experts=e_cnt,
        target_avg_bits=float(target_avg_bits),
        achieved_avg_bits=float(plan["avg_bits"]),
        budget_regime=str(plan["budget_regime"]),
        pi_gamma=float(pi_gamma),
        impute_unvisited=str(impute_unvisited),
        force_full_layers=list(plan["force_full_layers"]),
        rtaq_reserve_count=int(plan["rtaq_reserve_count"]),
        n_hot_per_layer=n_hot_list,
        hot_q4_preserved_bit_exact_layers=hot_bit_exact_layers,
        cold_q3_requantized_experts=cold_requant_experts,
        output_shards=shard_names,
        output_total_bytes=output_total_bytes,
        source_total_bytes=source_total_bytes,
        bytes_saved=int(source_total_bytes - output_total_bytes),
        permutation_max_abs_diff=max_perm_diff,
        all_routers_verified_exact=all_verified,
        calibration_source=cal.source,
        manifest_path=str(manifest_path),
        router_centering_applied_layers=router_centering_applied,
        quantize_router_bits=(int(quantize_router_bits) if quantize_router_bits is not None else None),
        lock_telemetry=final_lock_telemetry,
    )


# ---------------------------------------------------------------------------
# oMX-Q4X2 / oMX-XORT32 / uniform-xort Packager (Wave 0B BF16 streaming)
# ---------------------------------------------------------------------------

_OMX_LAYER_KEY_RE = re.compile(
    r"^(?P<prefix>(?:model\.language_model\.|language_model\.model\.|language_model\.|model\.)?)"
    r"layers\.(?P<layer>\d+)\.(?P<field>.+)$"
)
# Strictly anchored so `mtp.layers.0.mlp.experts.*` (e.g. Qwen4 shard 31) can NEVER match text layers.
_OMX_BF16_EXPERT_KEY_RE = re.compile(
    r"^(?:model\.language_model\.|language_model\.model\.|language_model\.|model\.)?"
    r"layers\.(?P<layer>\d+)\.mlp\.(?:experts|switch_mlp)\.(?P<proj>gate_up_proj|down_proj)(?:\.weight)?$"
)
_OMX_BF16_LM_HEAD_KEY_RE = re.compile(
    r"^(?:model\.language_model\.|language_model\.model\.|language_model\.|model\.)?lm_head\.weight$"
)
_OMX_VISION_PREFIXES: tuple[str, ...] = ("visual.", "vision_tower.", "vision_model.")
_OMX_ALLOWED_HOT_FORMATS: tuple[str, ...] = ("none", "affine_q4_g64", "xort3_g128")


def _canonical_omx_key(key: str) -> str:
    out = str(key)
    while out.startswith(("language_model.", "model.")):
        out = out.split(".", 1)[1]
    return out


def _is_mtp_or_vision_key(key: str) -> bool:
    if key.startswith("mtp.") or ".mtp." in key:
        return True
    canon = _canonical_omx_key(key)
    return canon.startswith("mtp.") or canon.startswith(_OMX_VISION_PREFIXES)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    text = json.dumps(dict(payload), indent=2) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def _group_omx_base_tensors(
    locations: Mapping[str, _TensorLocation],
    num_layers: int,
    *,
    strip_vision: bool,
    strip_mtp: bool,
    strip_ple: bool,
    drop_lm_head: bool,
) -> tuple[
    dict[int, str],
    dict[int, dict[str, _TensorLocation]],
    dict[int, dict[str, _TensorLocation]],
    dict[int, list[str]],
    list[str],
    str,
]:
    """Partition `source_dir` keys for oMX packing, handling `model.language_model.` & stripping."""
    prefixes: dict[int, str] = {}
    router_by_layer: dict[int, dict[str, _TensorLocation]] = defaultdict(dict)
    moe_by_layer: dict[int, dict[str, _TensorLocation]] = defaultdict(dict)
    layer_non_expert: dict[int, list[str]] = defaultdict(list)
    aux_keys: list[str] = []
    lm_head_weight_key = "lm_head.weight"

    for orig_key, loc in locations.items():
        canon = _canonical_omx_key(orig_key)
        if canon == "lm_head.weight":
            lm_head_weight_key = orig_key
        if strip_vision and canon.startswith(_OMX_VISION_PREFIXES):
            continue
        if strip_mtp and (orig_key.startswith("mtp.") or ".mtp." in orig_key or canon.startswith("mtp.")):
            continue
        if strip_ple and ".ple.ple_embedding." in canon:
            continue
        if drop_lm_head and canon.startswith("lm_head."):
            continue

        if not _is_mtp_or_vision_key(orig_key):
            m = _OMX_LAYER_KEY_RE.match(orig_key)
            if m is not None:
                li = int(m.group("layer"))
                if 0 <= li < int(num_layers):
                    fld = m.group("field")
                    prefixes.setdefault(li, m.group("prefix"))
                    if fld.startswith("mlp.gate."):
                        router_by_layer[li][fld[len("mlp.gate.") :]] = loc
                        continue
                    if fld.startswith(("mlp.switch_mlp.", "mlp.experts.")):
                        moe_by_layer[li][fld] = loc
                        continue
                    if ".ple.ple_embedding." in canon or fld.startswith("ple.ple_embedding."):
                        # Chunk large PLE tables into bounded aux shards rather than one layer shard.
                        aux_keys.append(orig_key)
                        continue
                    layer_non_expert[li].append(orig_key)
                    continue
        aux_keys.append(orig_key)

    return prefixes, router_by_layer, moe_by_layer, layer_non_expert, aux_keys, lm_head_weight_key


def _inspect_base_expert_format(
    config: Qwen4Config,
    moe_by_layer: Mapping[int, Mapping[str, _TensorLocation]],
) -> tuple[bool, bool, bool]:
    """Return `(has_experts, is_quantized, is_bit_exact_q4_g64)` from headers only (0 tensor bytes read)."""
    l_cnt = int(config.num_hidden_layers)
    if not all(moe_by_layer.get(li) for li in range(l_cnt)):
        if any(moe_by_layer.get(li) for li in range(l_cnt)):
            raise ValueError("Base checkpoint has MoE expert tensors on only a subset of layers")
        return False, False, False

    any_quant = False
    all_q4_g64_bf16 = True
    h_dim = int(config.hidden_size)
    i_dim = int(config.moe_intermediate_size)
    for li in range(l_cnt):
        locs = moe_by_layer[li]
        norm: dict[str, _TensorLocation] = {}
        for fld, loc in locs.items():
            dest = fld.replace("mlp.experts.", "mlp.switch_mlp.", 1) if fld.startswith("mlp.experts.") else fld
            if dest.rsplit(".", 1)[-1] in ("gate_up_proj", "down_proj"):
                dest += ".weight"
            norm[dest] = loc
        layer_has_q = any(
            k.endswith((".scales", ".biases", ".weight_scale_inv")) or loc.dtype not in _FLOAT_DTYPES
            for k, loc in norm.items()
        )
        if layer_has_q:
            any_quant = True
        pfx = "mlp.switch_mlp."
        proj_checks: list[tuple[str, int]] = []
        if f"{pfx}gate_up_proj.weight" in norm:
            proj_checks.append(("gate_up_proj", h_dim))
        elif f"{pfx}gate_proj.weight" in norm and f"{pfx}up_proj.weight" in norm:
            proj_checks.extend([("gate_proj", h_dim), ("up_proj", h_dim)])
        else:
            all_q4_g64_bf16 = False
        if f"{pfx}down_proj.weight" in norm:
            proj_checks.append(("down_proj", i_dim))
        else:
            all_q4_g64_bf16 = False
        if all_q4_g64_bf16:
            for pname, in_d in proj_checks:
                wl = norm.get(f"{pfx}{pname}.weight")
                sl = norm.get(f"{pfx}{pname}.scales")
                bl = norm.get(f"{pfx}{pname}.biases")
                if wl is None or sl is None or bl is None or f"{pfx}{pname}.weight_scale_inv" in norm:
                    all_q4_g64_bf16 = False
                    break
                spec = _infer_affine_spec(wl, sl, bl, in_d)
                if not (
                    spec.get("mode") == "affine"
                    and int(spec.get("bits", 0)) == 4
                    and int(spec.get("group_size", 0)) == DEFAULT_GROUP_SIZE
                    and sl.dtype == "BF16"
                    and bl.dtype == "BF16"
                ):
                    all_q4_g64_bf16 = False
                    break
    return True, any_quant, bool(any_quant and all_q4_g64_bf16)


def _read_expert_slice_f32(
    fp: Any,
    *,
    data_base: int,
    b0: int,
    dtype: str,
    shape: tuple[int, ...],
    expert_ids: Sequence[int],
) -> np.ndarray:
    """Read only selected expert indices from a 3D `(E, N, K)` float tensor in a safetensors file."""
    e_cnt, n_dim, k_dim = int(shape[0]), int(shape[1]), int(shape[2])
    itemsize = _DTYPE_ITEMSIZE[dtype]
    stride = n_dim * k_dim * itemsize
    out = np.empty((len(expert_ids), n_dim, k_dim), dtype=np.float32)
    for out_i, raw_eid in enumerate(expert_ids):
        eid = int(raw_eid)
        if not (0 <= eid < e_cnt):
            raise IndexError(f"Expert index {eid} out of range [0, {e_cnt})")
        fp.seek(data_base + b0 + eid * stride)
        buf = fp.read(stride)
        if len(buf) != stride:
            raise IOError(f"Truncated expert slice {eid}: got {len(buf)} B, expected {stride} B")
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype=np.dtype("<u2")).reshape(n_dim, k_dim)
            out[out_i] = _bf16_u16_to_f32(u16)
        elif dtype == "F16":
            out[out_i] = np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(n_dim, k_dim).astype(np.float32)
        elif dtype == "F32":
            out[out_i] = np.frombuffer(buf, dtype=np.dtype("<f4")).reshape(n_dim, k_dim)
        else:
            raise ValueError(f"Expected dense float BF16/F16/F32 expert tensor, got dtype={dtype!r}")
    return out


def _encode_omx_proj_from_reader(
    read_chunk_f32: Callable[[np.ndarray], np.ndarray],
    *,
    proj_prefix: str,
    n_dim: int,
    k_dim: int,
    hot_ids: np.ndarray,
    cold_ids: np.ndarray,
    encode_hot: bool,
    hot_format: str,
    xort_L: int,
    n_alpha: int,
    expert_chunk: int,
    scale_dtype: str,
) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """Encode hot (`xort3_g128` or `affine_q4_g64`) and/or cold (`xort_g128`) expert chunks to wire tuples."""
    import mlx.core as mx
    from fast_shared.xor_trellis_metal import (
        XORT_G128_PACKED_WORDS,
        XORT_GROUP_SIZE,
        quantize_xor_trellis_weights,
    )
    from fast_shared.xort3_metal import XORT3_G128_PACKED_WORDS, quantize_xort3_weights

    wire: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    step = max(1, int(expert_chunk))
    n_g128 = (k_dim + XORT_GROUP_SIZE - 1) // XORT_GROUP_SIZE

    if encode_hot and int(hot_ids.size) > 0:
        n_hot = int(hot_ids.size)
        if hot_format == "xort3_g128":
            hp = np.empty((n_hot, n_dim, n_g128 * XORT3_G128_PACKED_WORDS), dtype=np.dtype("<u4"))
            hm = np.empty((n_hot, n_dim, n_g128), dtype=np.dtype("<u4"))
            for s0 in range(0, n_hot, step):
                s1 = min(n_hot, s0 + step)
                w_c = read_chunk_f32(hot_ids[s0:s1])
                p_mx, m_mx = quantize_xort3_weights(w_c, n_alpha=int(n_alpha))
                mx.eval(p_mx, m_mx)  # guard: allow-eval
                hp[s0:s1] = np.asarray(p_mx, dtype=np.dtype("<u4"))
                hm[s0:s1] = np.asarray(m_mx, dtype=np.dtype("<u4"))
                del w_c, p_mx, m_mx
                mx.clear_cache()
            wire[f"{proj_prefix}.hot_weight"] = ("U32", tuple(int(d) for d in hp.shape), hp.tobytes(order="C"))
            wire[f"{proj_prefix}.hot_scales"] = ("U32", tuple(int(d) for d in hm.shape), hm.tobytes(order="C"))
            del hp, hm
        elif hot_format == "affine_q4_g64":
            if k_dim % DEFAULT_GROUP_SIZE != 0:
                raise ValueError(f"affine_q4_g64 requires K % {DEFAULT_GROUP_SIZE} == 0, got K={k_dim}")
            dt_norm = str(scale_dtype).strip().lower()
            want_fp16 = dt_norm in ("float16", "f16", "fp16")
            w_parts: list[Any] = []
            s_parts: list[Any] = []
            b_parts: list[Any] = []
            for s0 in range(0, n_hot, step):
                s1 = min(n_hot, s0 + step)
                w_c = read_chunk_f32(hot_ids[s0:s1])
                w_mx = mx.array(w_c, dtype=mx.bfloat16)
                if want_fp16 and w_c.size > 0:
                    max_abs = float(np.max(np.abs(w_c)))
                    if math.isfinite(max_abs) and max_abs <= FP16_SCALE_MAX_ABS:
                        w_mx = mx.array(w_c, dtype=mx.float16)
                wq, sq, bq = mx.quantize(w_mx, group_size=DEFAULT_GROUP_SIZE, bits=4, mode="affine")
                mx.eval(wq, sq, bq)  # guard: allow-eval
                w_parts.append(wq)
                s_parts.append(sq)
                b_parts.append(bq)
                del w_c, w_mx
            w_all = w_parts[0] if len(w_parts) == 1 else mx.concatenate(w_parts, axis=0)
            s_all = s_parts[0] if len(s_parts) == 1 else mx.concatenate(s_parts, axis=0)
            b_all = b_parts[0] if len(b_parts) == 1 else mx.concatenate(b_parts, axis=0)
            wire[f"{proj_prefix}.hot_weight"] = _mx_to_wire(w_all)
            wire[f"{proj_prefix}.hot_scales"] = _mx_to_wire(s_all)
            wire[f"{proj_prefix}.hot_biases"] = _mx_to_wire(b_all)
            del w_parts, s_parts, b_parts, w_all, s_all, b_all
        else:
            raise ValueError(f"Unsupported hot_format={hot_format!r} for encode_hot=True")

    if int(cold_ids.size) > 0:
        e_cold = int(cold_ids.size)
        cp = np.empty((e_cold, n_dim, n_g128 * XORT_G128_PACKED_WORDS), dtype=np.dtype("<u4"))
        cm = np.empty((e_cold, n_dim, n_g128), dtype=np.dtype("<u4"))
        for s0 in range(0, e_cold, step):
            s1 = min(e_cold, s0 + step)
            w_c = read_chunk_f32(cold_ids[s0:s1])
            p_mx, m_mx = quantize_xor_trellis_weights(w_c, L=int(xort_L), n_alpha=int(n_alpha))
            mx.eval(p_mx, m_mx)  # guard: allow-eval
            cp[s0:s1] = np.asarray(p_mx, dtype=np.dtype("<u4"))
            cm[s0:s1] = np.asarray(m_mx, dtype=np.dtype("<u4"))
            del w_c, p_mx, m_mx
            mx.clear_cache()
        wire[f"{proj_prefix}.xort_packed"] = ("U32", tuple(int(d) for d in cp.shape), cp.tobytes(order="C"))
        wire[f"{proj_prefix}.xort_meta"] = ("U32", tuple(int(d) for d in cm.shape), cm.tobytes(order="C"))
        del cp, cm

    return wire


_BITWOVEN_AUX_KEYS: frozenset[str] = frozenset({"aux_lm_head_hi4", "aux_lm_head_lo4"})
_DEFAULT_TRUNK_OPTIONS_BPW: tuple[float, ...] = (4.5, 6.5, 8.5)
# Final-readout hyper-connection mixer stays pinned even when `allow_low_bit_mhc=True`;
# per-layer `{attn,mlp}_hyper_connection.input_mix_weight_{down,up}` stems are pinned via
# `classify_protected_trunk_tensor(..., mhc_pin=not allow_low_bit_mhc)` (`fs-sv1g` Part A).
_DEFAULT_EXTRA_PINNED_TRUNK: tuple[str, ...] = (
    "hyper_connection_mixer.input_mix_weight_down",
    "hyper_connection_mixer.input_mix_weight_up",
)
_BPW_TO_AFFINE_SPEC: tuple[tuple[float, tuple[int, int]], ...] = (
    (4.25, (4, 128)),
    (4.5, (4, 64)),
    (6.5, (6, 64)),
    (8.25, (8, 128)),
    (8.5, (8, 64)),
)
_AFFINE_SPEC_TO_BPW: dict[tuple[int, int], float] = {
    spec: bpw for bpw, spec in _BPW_TO_AFFINE_SPEC
}
_TRUNK_FIELD_SUFFIXES: tuple[str, ...] = (
    ".weight_scale_inv",
    ".weight",
    ".scales",
    ".biases",
    ".bias",
)


def _bpw_to_affine_spec(bpw: float) -> tuple[int, int]:
    if isinstance(bpw, bool) or not isinstance(bpw, (int, float, np.number)):
        raise ValueError(f"Expected finite numeric bpw, got {bpw!r}")
    val = float(bpw)
    if not math.isfinite(val):
        raise ValueError(f"Expected finite numeric bpw, got {bpw!r}")
    for known_bpw, spec in _BPW_TO_AFFINE_SPEC:
        if math.isclose(val, known_bpw, rel_tol=0.0, abs_tol=1e-9):
            return spec
    supported = [b for b, _ in _BPW_TO_AFFINE_SPEC]
    raise ValueError(f"Unsupported trunk bpw={bpw!r}; expected one of {supported}")


def _canonical_bpw(bpw: float) -> float:
    return _AFFINE_SPEC_TO_BPW[_bpw_to_affine_spec(bpw)]


def _affine_tensor_bytes(
    n_out: int, k_in: int, bits: int, group_size: int, *, scale_itemsize: int = 2
) -> int:
    if k_in % group_size != 0 or (k_in * bits) % 32 != 0:
        raise ValueError(
            f"Incompatible affine shape ({n_out}, {k_in}) for Q{bits}_g{group_size}"
        )
    w_bytes = int(n_out) * ((int(k_in) * int(bits)) // 32) * 4
    sb_bytes = 2 * int(n_out) * (int(k_in) // int(group_size)) * int(scale_itemsize)
    return int(w_bytes + sb_bytes)


def _split_trunk_stem_field(key: str) -> tuple[str, str]:
    for sfx in _TRUNK_FIELD_SUFFIXES:
        if key.endswith(sfx):
            return key[: -len(sfx)], sfx[1:]
    return key, ""


def _write_bitwoven_pair_atomic(
    odir: Path, packed: Mapping[str, Any]
) -> tuple[PackShardRecord, PackShardRecord]:
    """Write `lm_head_{hi4,lo4}.safetensors` via `.partial/*.tmp` + atomic `os.replace`."""
    from fast_shared.cold_head import save_q8_g64_bitwoven_safetensors

    partial_dir = odir / ".partial"
    partial_dir.mkdir(parents=True, exist_ok=True)
    hi_tmp = partial_dir / "lm_head_hi4.safetensors.tmp"
    lo_tmp = partial_dir / "lm_head_lo4.safetensors.tmp"
    hi_dst = odir / "lm_head_hi4.safetensors"
    lo_dst = odir / "lm_head_lo4.safetensors"
    hi_replaced = False
    try:
        hi_payload, lo_payload = save_q8_g64_bitwoven_safetensors(hi_tmp, lo_tmp, packed)
        os.replace(hi_tmp, hi_dst)
        hi_replaced = True
        os.replace(lo_tmp, lo_dst)
    except BaseException:
        if hi_replaced:
            try:
                hi_dst.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        hi_tmp.unlink(missing_ok=True)
        lo_tmp.unlink(missing_ok=True)
    hi_rec = PackShardRecord(
        shard_file=hi_dst.name,
        byte_size=int(hi_dst.stat().st_size),
        sha256=_compute_file_sha256(hi_dst),
        tensor_keys=[
            "lm_head.w_hi4",
            "lm_head.s_hi4",
            "lm_head.b_hi4",
            "lm_head.r_norm_ceil_f16",
        ],
        tensor_payload_bytes=int(hi_payload),
    )
    lo_rec = PackShardRecord(
        shard_file=lo_dst.name,
        byte_size=int(lo_dst.stat().st_size),
        sha256=_compute_file_sha256(lo_dst),
        tensor_keys=["lm_head.w_lo4", "lm_head.scales", "lm_head.biases"],
        tensor_payload_bytes=int(lo_payload),
    )
    return hi_rec, lo_rec


def _pack_streamed_bf16_lm_head_bitwoven(
    sfp: Any,
    *,
    data_base: int,
    b0: int,
    dtype: str,
    shape: tuple[int, ...],
    odir: Path,
    chunk_rows: int = 4096,
) -> tuple[PackShardRecord, PackShardRecord]:
    """Quantize a dense float `lm_head.weight` in bounded row chunks into atomic `hi4`/`lo4` files."""
    import mlx.core as mx
    from fast_shared.cold_head import pack_q8_g64_to_hi4_lo4

    if dtype not in _FLOAT_DTYPES:
        raise ValueError(
            f"Expected dense float BF16/F16/F32 lm_head.weight, got dtype={dtype!r}"
        )
    if len(shape) != 2 or int(shape[0]) <= 0 or int(shape[1]) <= 0:
        raise ValueError(f"Expected 2D non-empty lm_head.weight shape, got {shape}")
    v_dim, d_dim = int(shape[0]), int(shape[1])
    if d_dim % 64 != 0:
        raise ValueError(
            f"Bit-woven Q8_g64 lm_head requires hidden_size % 64 == 0, got {d_dim}"
        )
    itemsize = _DTYPE_ITEMSIZE[dtype]
    row_bytes = d_dim * itemsize
    step = max(1, int(chunk_rows))

    arrays: dict[str, np.ndarray] = {}
    scale_kind: str | None = None
    pack_keys = (
        "w_hi4",
        "s_hi4",
        "b_hi4",
        "r_norm_ceil_f16",
        "w_lo4",
        "scales",
        "biases",
    )
    for r0 in range(0, v_dim, step):
        r1 = min(v_dim, r0 + step)
        cnt = r1 - r0
        nbytes = cnt * row_bytes
        sfp.seek(int(data_base) + int(b0) + r0 * row_bytes)
        buf = sfp.read(nbytes)
        if len(buf) != nbytes:
            raise IOError(
                f"Truncated lm_head chunk [{r0}:{r1}]: got {len(buf)} B, expected {nbytes} B"
            )
        if dtype == "BF16":
            raw_np = np.frombuffer(buf, dtype=np.dtype("<u2")).reshape(cnt, d_dim).copy()
            w_mx = mx.array(raw_np).view(mx.bfloat16)
        elif dtype == "F16":
            raw_np = np.frombuffer(buf, dtype=np.dtype("<f2")).reshape(cnt, d_dim).copy()
            w_mx = mx.array(raw_np)
        else:
            raw_np = np.frombuffer(buf, dtype=np.dtype("<f4")).reshape(cnt, d_dim).copy()
            w_mx = mx.array(raw_np)
        wq, sq, bq = mx.quantize(w_mx, group_size=64, bits=8, mode="affine")
        mx.eval(wq, sq, bq)  # guard: allow-eval
        part = pack_q8_g64_to_hi4_lo4(wq, sq, bq, group_size=64, chunk_rows=step)
        if not arrays:
            scale_kind = str(part["scale_kind"])
            for pk in pack_keys:
                arr = part[pk]
                arrays[pk] = np.empty((v_dim, *arr.shape[1:]), dtype=arr.dtype)
        for pk in pack_keys:
            arrays[pk][r0:r1] = part[pk]
        del buf, raw_np, w_mx, wq, sq, bq, part
        mx.clear_cache()

    assert scale_kind is not None
    packed: dict[str, Any] = {
        **arrays,
        "scale_kind": scale_kind,
        "vocab_size": v_dim,
        "hidden_size": d_dim,
        "group_size": 64,
    }
    try:
        return _write_bitwoven_pair_atomic(odir, packed)
    finally:
        arrays.clear()
        packed.clear()


def _pack_local_q8_lm_head_bitwoven(
    w_loc: _TensorLocation,
    s_loc: _TensorLocation,
    b_loc: _TensorLocation,
    fp_cache: Mapping[Path, Any],
    *,
    odir: Path,
    chunk_rows: int = 4096,
) -> tuple[PackShardRecord, PackShardRecord]:
    """Split an existing local `Q8_g64` `lm_head` in bounded row chunks into atomic `hi4`/`lo4` files."""
    from fast_shared.cold_head import pack_q8_g64_to_hi4_lo4

    v_dim, w_cols = int(w_loc.shape[0]), int(w_loc.shape[1])
    d_dim = w_cols * 4
    s_cols = int(s_loc.shape[1])
    w_fp = fp_cache[w_loc.shard]
    s_fp = fp_cache[s_loc.shard]
    b_fp = fp_cache[b_loc.shard]
    s_kind = str(s_loc.dtype)
    s_dt = np.dtype("<u2") if s_kind == "BF16" else np.dtype(_NP_DTYPES[s_kind])
    w_rb = w_cols * 4
    s_rb = s_cols * s_dt.itemsize
    step = max(1, int(chunk_rows))

    arrays: dict[str, np.ndarray] = {}
    pack_keys = (
        "w_hi4",
        "s_hi4",
        "b_hi4",
        "r_norm_ceil_f16",
        "w_lo4",
        "scales",
        "biases",
    )
    for r0 in range(0, v_dim, step):
        r1 = min(v_dim, r0 + step)
        cnt = r1 - r0
        w_fp.seek(w_loc.data_start + r0 * w_rb)
        w_buf = w_fp.read(cnt * w_rb)
        s_fp.seek(s_loc.data_start + r0 * s_rb)
        s_buf = s_fp.read(cnt * s_rb)
        b_fp.seek(b_loc.data_start + r0 * s_rb)
        b_buf = b_fp.read(cnt * s_rb)
        if len(w_buf) != cnt * w_rb or len(s_buf) != cnt * s_rb or len(b_buf) != cnt * s_rb:
            raise IOError(f"Truncated local Q8 lm_head chunk [{r0}:{r1}]")
        w_np = np.frombuffer(w_buf, dtype=np.dtype("<u4")).reshape(cnt, w_cols).copy()
        s_np = np.frombuffer(s_buf, dtype=s_dt).reshape(cnt, s_cols).copy()
        b_np = np.frombuffer(b_buf, dtype=s_dt).reshape(cnt, s_cols).copy()
        part = pack_q8_g64_to_hi4_lo4(
            w_np, s_np, b_np, group_size=64, scale_kind=s_kind, chunk_rows=step
        )
        if not arrays:
            for pk in pack_keys:
                arr = part[pk]
                arrays[pk] = np.empty((v_dim, *arr.shape[1:]), dtype=arr.dtype)
        for pk in pack_keys:
            arrays[pk][r0:r1] = part[pk]
        del w_buf, s_buf, b_buf, w_np, s_np, b_np, part

    packed: dict[str, Any] = {
        **arrays,
        "scale_kind": s_kind,
        "vocab_size": v_dim,
        "hidden_size": d_dim,
        "group_size": 64,
    }
    try:
        return _write_bitwoven_pair_atomic(odir, packed)
    finally:
        arrays.clear()
        packed.clear()


def _inspect_trunk_stem_spec(
    config: Qwen4Config,
    raw_stem: str,
    canon_stem: str,
    fields: Mapping[str, _TensorLocation],
) -> dict[str, Any]:
    w_loc = fields["weight"]
    n_out = int(w_loc.shape[0])
    if "weight_scale_inv" in fields:
        return {
            "is_quantized": True,
            "bits": 8,
            "group_size": None,
            "mode": "fp8",
            "shape": (n_out, int(w_loc.shape[1])),
            "bpw": 8.0,
            "scale_dtype": "F32",
        }
    if "scales" in fields:
        s_loc = fields["scales"]
        b_loc = fields.get("biases")
        w_cols = int(w_loc.shape[1])
        s_cols = int(s_loc.shape[1])
        if len(s_loc.shape) != 2 or int(s_loc.shape[0]) != n_out or s_cols <= 0:
            raise ValueError(f"Invalid quantized trunk scales shape for {raw_stem!r}: {s_loc.shape}")
        spec_cfg: dict[str, Any] = {}
        for table in (config.quantization_config, config.quantization):
            if not isinstance(table, Mapping):
                continue
            for k in ("group_size", "bits", "mode"):
                if k in table:
                    spec_cfg[k] = table[k]
            for nm in (canon_stem, raw_stem):
                ov = table.get(nm, table.get(f"{nm}.weight"))
                if isinstance(ov, Mapping):
                    for k in ("group_size", "bits", "mode"):
                        if k in ov:
                            spec_cfg[k] = ov[k]
        if "group_size" in spec_cfg:
            gs = int(spec_cfg["group_size"])
            k_in = s_cols * gs
            if k_in <= 0 or (w_cols * 32) % k_in != 0:
                raise ValueError(
                    f"Invalid quantized trunk layout for {raw_stem!r}: "
                    f"weight={w_loc.shape}, scales={s_loc.shape}, group_size={gs}"
                )
            bits = (w_cols * 32) // k_in
        else:
            matches: list[tuple[int, int, int]] = []
            for cand_gs in (64, 128, 32):
                cand_k = s_cols * cand_gs
                if (w_cols * 32) % cand_k == 0:
                    cand_b = (w_cols * 32) // cand_k
                    if cand_b in (2, 3, 4, 6, 8):
                        matches.append((cand_b, cand_gs, cand_k))
            if len(matches) != 1:
                raise ValueError(
                    f"Cannot uniquely infer affine spec for trunk stem {raw_stem!r}: "
                    f"weight={w_loc.shape}, scales={s_loc.shape}, candidates={matches}"
                )
            bits, gs, k_in = matches[0]
        if "bits" in spec_cfg and int(spec_cfg["bits"]) != bits:
            raise ValueError(
                f"Quantization config mismatch for trunk stem {raw_stem!r}: "
                f"config bits={spec_cfg['bits']} vs packed bits={bits} (group_size={gs})"
            )
        mode = str(spec_cfg.get("mode", "affine"))
        if mode == "affine" and b_loc is None:
            raise ValueError(f"Missing affine biases for trunk stem {raw_stem!r}")
        s_item = _DTYPE_ITEMSIZE.get(s_loc.dtype, 2)
        src_bpw = float(bits) + (16.0 * float(s_item)) / float(gs)
        return {
            "is_quantized": True,
            "bits": int(bits),
            "group_size": int(gs),
            "mode": mode,
            "shape": (n_out, int(k_in)),
            "bpw": float(src_bpw),
            "scale_dtype": str(s_loc.dtype),
        }
    if w_loc.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"Unsupported non-float trunk weight dtype for {raw_stem!r}: {w_loc.dtype}")
    bits = 16 if w_loc.dtype in ("BF16", "F16") else 32
    return {
        "is_quantized": False,
        "bits": bits,
        "group_size": None,
        "mode": None,
        "shape": (n_out, int(w_loc.shape[1])),
        "bpw": float(bits),
        "scale_dtype": str(w_loc.dtype),
    }


def _requantize_trunk_stem_to_wire(
    raw_stem: str,
    fields: Mapping[str, _TensorLocation],
    src_info: Mapping[str, Any],
    *,
    target_bits: int,
    target_group_size: int,
    scale_dtype: str,
    fp_cache: dict[Path, Any],
) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    import mlx.core as mx

    w_src = _read_tensor_mx(fields["weight"], fp_cache)
    if src_info["is_quantized"]:
        s_src = _read_tensor_mx(fields["scales"], fp_cache)
        b_src = _read_tensor_mx(fields["biases"], fp_cache) if "biases" in fields else None
        w_bf16 = mx.dequantize(
            w_src,
            s_src,
            b_src,
            group_size=int(src_info["group_size"]),
            bits=int(src_info["bits"]),
            mode=str(src_info["mode"]),
            dtype=mx.bfloat16,
        )
        del s_src, b_src
    else:
        w_bf16 = w_src if w_src.dtype == mx.bfloat16 else w_src.astype(mx.bfloat16)
    del w_src

    dt_norm = str(scale_dtype).strip().lower()
    q_in = w_bf16
    if dt_norm in ("float16", "f16", "fp16") and w_bf16.size > 0:
        max_abs = float(mx.max(mx.abs(w_bf16.astype(mx.float32))).item())  # guard: allow-fp32
        if math.isfinite(max_abs) and max_abs <= FP16_SCALE_MAX_ABS:
            q_in = w_bf16.astype(mx.float16)
    elif dt_norm in ("float32", "f32", "fp32"):
        q_in = w_bf16.astype(mx.float32)  # guard: allow-fp32

    wq, sq, bq = mx.quantize(
        q_in,
        group_size=int(target_group_size),
        bits=int(target_bits),
        mode="affine",
    )
    mx.eval(wq, sq, bq)  # guard: allow-eval
    out: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        f"{raw_stem}.weight": _mx_to_wire(wq),
        f"{raw_stem}.scales": _mx_to_wire(sq),
        f"{raw_stem}.biases": _mx_to_wire(bq),
    }
    if "bias" in fields:
        bl = fields["bias"]
        out[bl.key] = (bl.dtype, bl.shape, _read_raw_bytes(bl, fp_cache))
    del w_bf16, q_in, wq, sq, bq
    return out


def _compute_trunk_plan_digest(
    plan_targets: Mapping[str, Sequence[int]],
) -> tuple[dict[str, list[int]], str]:
    canon = {str(k): [int(v[0]), int(v[1])] for k, v in sorted(plan_targets.items())}
    digest = hashlib.sha256(
        json.dumps(canon, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return canon, digest


def _recompute_trunk_bytes(
    solved_targets: Mapping[str, tuple[int, int]],
    solved_bytes: int,
    restored_targets: Mapping[str, tuple[int, int]],
    stem_src_map: Mapping[str, Mapping[str, Any]],
    *,
    scale_itemsize: int,
) -> int:
    total = int(solved_bytes)
    for raw_stem in set(solved_targets) | set(restored_targets):
        info = stem_src_map[raw_stem]
        n_out, k_in = int(info["shape"][0]), int(info["shape"][1])
        src_nb = int(info["src_nbytes"])
        old_spec = solved_targets.get(raw_stem)
        new_spec = restored_targets.get(raw_stem)
        old_nb = (
            src_nb
            if old_spec is None
            else _affine_tensor_bytes(n_out, k_in, old_spec[0], old_spec[1], scale_itemsize=scale_itemsize)
        )
        new_nb = (
            src_nb
            if new_spec is None
            else _affine_tensor_bytes(n_out, k_in, new_spec[0], new_spec[1], scale_itemsize=scale_itemsize)
        )
        total += new_nb - old_nb
    return int(total)


def _dist_maps_isclose(a: Mapping[float, float], b: Mapping[float, float]) -> bool:
    if len(a) != len(b):
        return False
    used: set[float] = set()
    for ka, va in a.items():
        hit = next(
            (kb for kb in b if kb not in used and math.isclose(ka, kb, rel_tol=0.0, abs_tol=1e-12)),
            None,
        )
        if hit is None or not math.isclose(va, b[hit], rel_tol=0.0, abs_tol=1e-12):
            return False
        used.add(hit)
    return True


def _normalize_trunk_lambda_base(trunk_lambda_base: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(trunk_lambda_base, Mapping):
        raise ValueError("trunk_lambda_base must be a mapping of stem -> non-negative float")
    out: dict[str, float] = {}
    for raw_k, raw_v in trunk_lambda_base.items():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise ValueError(f"trunk_lambda_base keys must be non-empty str, got {raw_k!r}")
        if isinstance(raw_v, (bool, np.bool_, complex, np.complexfloating)) or not isinstance(
            raw_v, (int, float, np.number)
        ):
            raise ValueError(f"trunk_lambda_base[{raw_k!r}] must be finite numeric, got {raw_v!r}")
        fv = float(raw_v)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(f"trunk_lambda_base[{raw_k!r}] must be finite and >= 0, got {raw_v!r}")
        ck = _canonical_omx_key(raw_k.strip())
        if ck in out and not math.isclose(out[ck], fv, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Conflicting trunk_lambda_base entries for canonical stem {ck!r}")
        out[ck] = fv
    return out


def _normalize_trunk_distortions(
    trunk_distortions: Mapping[str, Mapping[float, float]],
) -> dict[str, dict[float, float]]:
    if not isinstance(trunk_distortions, Mapping):
        raise ValueError("trunk_distortions must be a mapping of stem -> {bpw: distortion}")
    out: dict[str, dict[float, float]] = {}
    for raw_k, raw_map in trunk_distortions.items():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise ValueError(f"trunk_distortions keys must be non-empty str, got {raw_k!r}")
        if not isinstance(raw_map, Mapping):
            raise ValueError(f"trunk_distortions[{raw_k!r}] must be a mapping")
        ck = _canonical_omx_key(raw_k.strip())
        parsed: dict[float, float] = {}
        for dk, dv in raw_map.items():
            if isinstance(dk, (bool, np.bool_, complex, np.complexfloating)) or not isinstance(
                dk, (int, float, np.number)
            ):
                raise ValueError(
                    f"trunk_distortions[{raw_k!r}] key must be positive finite numeric, got {dk!r}"
                )
            fk = float(dk)
            if not math.isfinite(fk) or fk <= 0.0:
                raise ValueError(
                    f"trunk_distortions[{raw_k!r}] key must be positive finite numeric, got {dk!r}"
                )
            if isinstance(dv, (bool, np.bool_, complex, np.complexfloating)) or not isinstance(
                dv, (int, float, np.number)
            ):
                raise ValueError(
                    f"trunk_distortions[{raw_k!r}][{dk!r}] must be non-negative finite numeric, got {dv!r}"
                )
            fdv = float(dv)
            if not math.isfinite(fdv) or fdv < 0.0:
                raise ValueError(
                    f"trunk_distortions[{raw_k!r}][{dk!r}] must be non-negative finite numeric, got {dv!r}"
                )
            dup_k = next(
                (ek for ek in parsed if math.isclose(ek, fk, rel_tol=0.0, abs_tol=1e-12)),
                None,
            )
            if dup_k is not None:
                if not math.isclose(parsed[dup_k], fdv, rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(
                        f"Conflicting trunk_distortions entries for {raw_k!r} at bpw={fk}: "
                        f"{parsed[dup_k]} vs {fdv}"
                    )
                continue
            parsed[fk] = fdv
        if ck in out and not _dist_maps_isclose(out[ck], parsed):
            raise ValueError(f"Conflicting trunk_distortions entries for canonical stem {ck!r}")
        out[ck] = parsed
    return out


def _plan_protected_trunk_compression(
    *,
    config: Qwen4Config,
    locations: Mapping[str, _TensorLocation],
    layer_non_expert: Mapping[int, Sequence[str]],
    router_by_layer: Mapping[int, Mapping[str, _TensorLocation]],
    aux_keys: Sequence[str],
    num_layers: int,
    norm_trunk_plan: Mapping[str, tuple[int, int]],
    use_rushton_trunk: bool,
    trunk_target_bpw: float | None,
    trunk_budget_bytes: int | None,
    norm_trunk_opts: Sequence[float],
    extra_pinned_canon: frozenset[str],
    allow_lossy_trunk_repack: bool,
    allow_low_bit_mhc: bool = False,
    has_bf16_source: bool,
    base_is_quantized: bool,
    base_is_bit_exact_q4_g64: bool,
    allow_lossy_cold_repack: bool,
    scale_dtype: str,
    kl_frozen_layer: np.ndarray | None,
    trunk_lambda_base: Mapping[str, float] | None = None,
    trunk_distortions: Mapping[str, Mapping[float, float]] | None = None,
    budget_regime: str = "storage",
    trunk_solver: str = "rushton",
    pi_counts_or_probs: np.ndarray | None = None,
    expert_distortion: np.ndarray | None = None,
    top_k: int | None = None,
    expert_params: int = 0,
    expert_hot_bpw: float = 3.25,
    expert_cold_bpw: float = 2.25,
    joint_uma_budget_bytes: int | None = None,
) -> tuple[
    dict[str, tuple[int, int]],
    dict[str, dict[str, Any]],
    int,
    int,
]:
    """Plan protected trunk requantization using `2A` classifier + optional Rushton allocator."""
    from fast_shared.mixed_bit_calibrator import (
        allocate_joint_trunk_moe_rushton,
        classify_protected_trunk_tensor,
    )

    if not isinstance(trunk_solver, str) or trunk_solver not in ("rushton", "rco"):
        raise ValueError(f"trunk_solver must be 'rushton' or 'rco', got {trunk_solver!r}")
    if not isinstance(budget_regime, str) or budget_regime not in ("storage", "decode_read"):
        raise ValueError(f"budget_regime must be 'storage' or 'decode_read', got {budget_regime!r}")
    if (
        isinstance(expert_params, (bool, np.bool_))
        or not isinstance(expert_params, (int, np.integer))
        or int(expert_params) < 0
    ):
        raise ValueError(f"expert_params must be a non-negative int, got {expert_params!r}")
    has_joint_moe = pi_counts_or_probs is not None
    if joint_uma_budget_bytes is not None:
        if not has_joint_moe:
            raise ValueError("joint_uma_budget_bytes requires pi_counts_or_probs")
        if trunk_budget_bytes is not None or trunk_target_bpw is not None:
            raise ValueError(
                "Specify either joint_uma_budget_bytes or trunk_budget_bytes/trunk_target_bpw, not both"
            )
        if (
            isinstance(joint_uma_budget_bytes, (bool, np.bool_))
            or not isinstance(joint_uma_budget_bytes, (int, np.integer))
            or int(joint_uma_budget_bytes) < 0
        ):
            raise ValueError(
                f"joint_uma_budget_bytes must be a non-negative int, got {joint_uma_budget_bytes!r}"
            )
    elif has_joint_moe and int(expert_params) > 0 and (
        trunk_budget_bytes is not None or trunk_target_bpw is not None
    ):
        bad_arg = "trunk_budget_bytes" if trunk_budget_bytes is not None else "trunk_target_bpw"
        raise ValueError(
            f"Pass joint_uma_budget_bytes (not trunk-only {bad_arg}) when "
            "supplying pi_counts_or_probs with expert_params > 0"
        )

    norm_lambda_base = (
        _normalize_trunk_lambda_base(trunk_lambda_base) if trunk_lambda_base is not None else {}
    )
    norm_trunk_dist = (
        _normalize_trunk_distortions(trunk_distortions) if trunk_distortions is not None else {}
    )

    dt_norm = str(scale_dtype).strip().lower()
    target_scale_itemsize = 4 if dt_norm in ("float32", "f32", "fp32") else 2
    stems_by_raw: dict[str, tuple[int, dict[str, _TensorLocation], bool]] = {}
    non2d_trunk_bytes = 0

    for li in range(num_layers):
        grouped: dict[str, dict[str, _TensorLocation]] = defaultdict(dict)
        for k in sorted(layer_non_expert.get(li, ())):
            stem, fld = _split_trunk_stem_field(k)
            if fld:
                grouped[stem][fld] = locations[k]
            else:
                non2d_trunk_bytes += int(locations[k].nbytes)
        for stem, flds in grouped.items():
            wl = flds.get("weight")
            if wl is None or len(wl.shape) != 2:
                non2d_trunk_bytes += sum(int(loc.nbytes) for loc in flds.values())
                continue
            stems_by_raw[stem] = (li, flds, False)
        r_flds = router_by_layer.get(li)
        if r_flds and "weight" in r_flds:
            rw = r_flds["weight"]
            r_stem, _ = _split_trunk_stem_field(rw.key)
            if len(rw.shape) == 2:
                stems_by_raw[r_stem] = (li, dict(r_flds), True)
            else:
                non2d_trunk_bytes += sum(int(loc.nbytes) for loc in r_flds.values())

    aux_grouped: dict[str, dict[str, _TensorLocation]] = defaultdict(dict)
    for k in sorted(aux_keys):
        if _is_mtp_or_vision_key(k):
            continue
        ck = _canonical_omx_key(k)
        if (
            ck.startswith("embed_tokens.")
            or ck.startswith("lm_head.")
            or ".ple.ple_embedding." in ck
        ):
            continue
        stem, fld = _split_trunk_stem_field(k)
        if fld:
            aux_grouped[stem][fld] = locations[k]
        else:
            non2d_trunk_bytes += int(locations[k].nbytes)
    for stem, flds in aux_grouped.items():
        wl = flds.get("weight")
        if wl is None or len(wl.shape) != 2:
            non2d_trunk_bytes += sum(int(loc.nbytes) for loc in flds.values())
            continue
        stems_by_raw[stem] = (num_layers, flds, False)

    records: list[dict[str, Any]] = []
    seen_plan_keys: set[str] = set()
    pinned_count = 0
    for raw_stem in sorted(stems_by_raw):
        li, flds, is_router = stems_by_raw[raw_stem]
        canon_stem = _canonical_omx_key(raw_stem)
        src_info = _inspect_trunk_stem_spec(config, raw_stem, canon_stem, flds)
        n_out, k_in = int(src_info["shape"][0]), int(src_info["shape"][1])
        cat = classify_protected_trunk_tensor(
            canon_stem, shape=(n_out, k_in), mhc_pin=not allow_low_bit_mhc
        )
        if is_router and cat is None:
            cat = "router"
        is_extra_pin = canon_stem in extra_pinned_canon
        is_pinned = (cat is not None) or is_extra_pin
        if is_pinned:
            pinned_count += 1
        src_nbytes = sum(
            int(loc.nbytes) for fld, loc in flds.items() if fld != "bias"
        )
        bias_bytes = int(flds["bias"].nbytes) if "bias" in flds else 0
        non2d_trunk_bytes += bias_bytes

        explicit_spec = norm_trunk_plan.get(canon_stem)
        if explicit_spec is not None:
            seen_plan_keys.add(canon_stem)
            req_b, req_gs = explicit_spec
            if is_pinned:
                if req_b < int(src_info["bits"]):
                    hint = (
                        "; pass allow_low_bit_mhc=True strictly for ablation runs."
                        if cat == "mhc"
                        else ""
                    )
                    raise ValueError(
                        f"Refusing to downgrade protected trunk stem {raw_stem!r} "
                        f"(category={cat or 'extra_pinned'}) from {src_info['bits']}-bit to {req_b}-bit"
                        f"{hint}"
                    )
                if req_b > int(src_info["bits"]) or (
                    src_info["is_quantized"] and req_gs != src_info["group_size"]
                ):
                    raise ValueError(
                        f"Refusing to modify protected trunk stem {raw_stem!r} "
                        f"(category={cat or 'extra_pinned'})"
                    )
            if src_info["mode"] == "fp8":
                raise ValueError(
                    f"Cannot affine-requantize FP8 trunk stem {raw_stem!r} via trunk_quant_plan"
                )
            if k_in % req_gs != 0 or (k_in * req_b) % 32 != 0:
                raise ValueError(
                    f"Trunk stem {raw_stem!r} shape {(n_out, k_in)} incompatible with Q{req_b}_g{req_gs}"
                )

        if not is_pinned and src_info["mode"] != "fp8":
            if (use_rushton_trunk or trunk_target_bpw is not None or explicit_spec is not None) and (
                src_info["is_quantized"]
                and int(src_info["bits"]) < 8
                and not allow_lossy_trunk_repack
            ):
                raise ValueError(
                    f"Refusing lossy trunk repack of unpinned stem {raw_stem!r} from "
                    f"Q{src_info['bits']}_g{src_info['group_size']} (bits < 8); "
                    "pass allow_lossy_trunk_repack=True strictly for ablation runs."
                )

        records.append(
            {
                "raw_stem": raw_stem,
                "canon_stem": canon_stem,
                "layer": li,
                "fields": flds,
                "src_info": src_info,
                "n_out": n_out,
                "k_in": k_in,
                "src_nbytes": src_nbytes,
                "is_pinned": is_pinned,
                "category": cat or ("extra_pinned" if is_extra_pin else None),
                "explicit_spec": explicit_spec,
            }
        )

    unknown_plan = sorted(set(norm_trunk_plan) - seen_plan_keys)
    if unknown_plan:
        for uk in unknown_plan:
            if (
                uk in extra_pinned_canon
                or classify_protected_trunk_tensor(uk, mhc_pin=not allow_low_bit_mhc) is not None
            ):
                raise ValueError(
                    f"Refusing to modify protected trunk stem {uk!r} (not found as an eligible 2D stem)"
                )
        raise ValueError(f"Unknown trunk stems in trunk_quant_plan: {unknown_plan}")

    chosen_specs: dict[str, tuple[int, int] | None] = {
        rec["raw_stem"]: rec["explicit_spec"] for rec in records
    }

    if use_rushton_trunk and records:
        trunk_blocks: list[dict[str, Any]] = []
        free_recs: list[tuple[dict[str, Any], list[float], dict[float, int]]] = []
        pinned_bytes_est = 0
        for rec in records:
            n_out, k_in = rec["n_out"], rec["k_in"]
            src_info = rec["src_info"]
            src_bpw = float(src_info["bpw"])
            src_nb = int(rec["src_nbytes"])
            exp_spec = rec["explicit_spec"]
            lam_base = norm_lambda_base.get(rec["canon_stem"], 1.0)
            if rec["is_pinned"] or src_info["mode"] == "fp8":
                trunk_blocks.append(
                    {
                        "name": rec["canon_stem"],
                        "layer": rec["layer"],
                        "n_params": n_out * k_in,
                        "lambda_base": lam_base,
                        "current_bpw": src_bpw,
                        "shape": (n_out, k_in),
                        "pinned": True,
                        "pinned_bpw": src_bpw,
                        "bytes_by_bpw": {src_bpw: src_nb},
                    }
                )
                pinned_bytes_est += src_nb
                continue
            if exp_spec is not None:
                eb = _AFFINE_SPEC_TO_BPW[exp_spec]
                en = (
                    src_nb
                    if (
                        src_info["is_quantized"]
                        and (src_info["bits"], src_info["group_size"]) == exp_spec
                    )
                    else _affine_tensor_bytes(
                        n_out, k_in, exp_spec[0], exp_spec[1], scale_itemsize=target_scale_itemsize
                    )
                )
                trunk_blocks.append(
                    {
                        "name": rec["canon_stem"],
                        "layer": rec["layer"],
                        "n_params": n_out * k_in,
                        "lambda_base": lam_base,
                        "current_bpw": eb,
                        "shape": (n_out, k_in),
                        "pinned": True,
                        "pinned_bpw": eb,
                        "bytes_by_bpw": {eb: en},
                    }
                )
                pinned_bytes_est += en
                continue
            valid_bpws = [
                float(b)
                for b in norm_trunk_opts
                if k_in % _bpw_to_affine_spec(b)[1] == 0
                and (k_in * _bpw_to_affine_spec(b)[0]) % 32 == 0
            ]
            if not valid_bpws:
                trunk_blocks.append(
                    {
                        "name": rec["canon_stem"],
                        "layer": rec["layer"],
                        "n_params": n_out * k_in,
                        "lambda_base": lam_base,
                        "current_bpw": src_bpw,
                        "shape": (n_out, k_in),
                        "pinned": True,
                        "pinned_bpw": src_bpw,
                        "bytes_by_bpw": {src_bpw: src_nb},
                    }
                )
                pinned_bytes_est += src_nb
                continue
            bytes_map: dict[float, int] = {src_bpw: src_nb}
            for b in valid_bpws:
                sb, sgs = _bpw_to_affine_spec(b)
                if src_info["is_quantized"] and (src_info["bits"], src_info["group_size"]) == (sb, sgs):
                    bytes_map[b] = src_nb
                else:
                    bytes_map[b] = _affine_tensor_bytes(
                        n_out, k_in, sb, sgs, scale_itemsize=target_scale_itemsize
                    )
            blk: dict[str, Any] = {
                "name": rec["canon_stem"],
                "layer": rec["layer"],
                "n_params": n_out * k_in,
                "lambda_base": lam_base,
                "current_bpw": src_bpw,
                "shape": (n_out, k_in),
                "pinned": False,
                "bytes_by_bpw": bytes_map,
            }
            stem_dist = norm_trunk_dist.get(rec["canon_stem"])
            eff_bpws = valid_bpws
            if stem_dist is not None:
                matched_dist: dict[float, float] = {}
                for b in valid_bpws:
                    for dk, dv in stem_dist.items():
                        if math.isclose(dk, b, rel_tol=0.0, abs_tol=1e-9):
                            if b in matched_dist and not math.isclose(
                                matched_dist[b], dv, rel_tol=0.0, abs_tol=1e-12
                            ):
                                raise ValueError(
                                    f"Conflicting trunk_distortions entries for stem "
                                    f"{rec['canon_stem']!r} at bpw={b}: {matched_dist[b]} vs {dv}"
                                )
                            matched_dist[b] = dv
                if not matched_dist:
                    raise ValueError(
                        f"trunk_distortions[{rec['canon_stem']!r}] has no entries matching "
                        f"valid candidate bpw values {valid_bpws}"
                    )
                blk["distortions"] = matched_dist
                eff_bpws = sorted(matched_dist)
            elif len(valid_bpws) != len(norm_trunk_opts):
                blk["distortions"] = {b: float(2.0 ** (-2.0 * b)) for b in valid_bpws}
            trunk_blocks.append(blk)
            free_recs.append((rec, eff_bpws, bytes_map))

        if free_recs:
            if has_joint_moe and joint_uma_budget_bytes is not None:
                if int(joint_uma_budget_bytes) < int(non2d_trunk_bytes):
                    raise ValueError(
                        f"Infeasible joint_uma_budget_bytes={int(joint_uma_budget_bytes)}: "
                        f"below fixed non-2D trunk floor ({int(non2d_trunk_bytes)} B)."
                    )
                eff_budget: int | None = int(joint_uma_budget_bytes) - int(non2d_trunk_bytes)
            elif trunk_budget_bytes is not None:
                if int(trunk_budget_bytes) < int(non2d_trunk_bytes):
                    raise ValueError(
                        f"Infeasible trunk_budget_bytes={int(trunk_budget_bytes)}: "
                        f"below fixed non-2D trunk floor ({int(non2d_trunk_bytes)} B) "
                        f"by {int(non2d_trunk_bytes) - int(trunk_budget_bytes)} B."
                    )
                min_free_2d = sum(min(int(bmap[b]) for b in vbpws) for _rec, vbpws, bmap in free_recs)
                eff_budget = int(trunk_budget_bytes) - int(non2d_trunk_bytes)
                if eff_budget < int(pinned_bytes_est) + int(min_free_2d):
                    min_tot = int(non2d_trunk_bytes) + int(pinned_bytes_est) + int(min_free_2d)
                    raise ValueError(
                        f"Infeasible trunk_budget_bytes={int(trunk_budget_bytes)}: "
                        f"non-2D ({int(non2d_trunk_bytes)} B) + pinned 2D ({int(pinned_bytes_est)} B) + "
                        f"min unpinned 2D ({int(min_free_2d)} B) = {min_tot} B "
                        f"exceeds budget by {min_tot - int(trunk_budget_bytes)} B."
                    )
            elif trunk_target_bpw is not None:
                tb_canon = _canonical_bpw(trunk_target_bpw)
                free_target = 0
                for _rec, vbpws, bmap in free_recs:
                    pick = tb_canon if tb_canon in vbpws else min(vbpws, key=lambda x: abs(x - tb_canon))
                    free_target += int(bmap[pick])
                eff_budget = int(pinned_bytes_est + free_target)
            else:
                eff_budget = None
            n_moe_l = 0
            if has_joint_moe:
                pi_arr = np.asarray(pi_counts_or_probs)
                if pi_arr.ndim >= 1:
                    n_moe_l = int(pi_arr.shape[0])
            n_lay_tot = max(max(int(b["layer"]) for b in trunk_blocks) + 1, n_moe_l)
            coupling = np.zeros((n_lay_tot,), dtype=np.float64)
            if kl_frozen_layer is not None and kl_frozen_layer.size >= num_layers:
                coupling[:num_layers] = np.maximum(
                    np.asarray(kl_frozen_layer[:num_layers], dtype=np.float64), 0.0
                )
            else:
                coupling[:num_layers] = 1.0
            src_fmt = (
                "bf16"
                if (has_bf16_source or not base_is_quantized)
                else ("oQ4e" if base_is_bit_exact_q4_g64 else None)
            )
            moe_kwargs: dict[str, Any] = {}
            if has_joint_moe:
                if kl_frozen_layer is not None and kl_frozen_layer.size >= n_moe_l:
                    kl_moe = np.maximum(np.asarray(kl_frozen_layer[:n_moe_l], dtype=np.float64), 0.0)
                else:
                    kl_moe = np.ones((n_moe_l,), dtype=np.float64)
                    copy_n = min(n_moe_l, num_layers)
                    if copy_n > 0:
                        kl_moe[:copy_n] = coupling[:copy_n]
                eff_top_k = (
                    top_k
                    if top_k is not None
                    else int(getattr(config, "num_experts_per_tok", 1) or 1)
                )
                moe_kwargs = {
                    "pi_counts_or_probs": pi_counts_or_probs,
                    "kl_frozen_moe": kl_moe,
                    "expert_distortion": expert_distortion,
                    "top_k": eff_top_k,
                    "expert_params": expert_params,
                    "expert_hot_bpw": expert_hot_bpw,
                    "expert_cold_bpw": expert_cold_bpw,
                }
            # When `pi_counts_or_probs is None`, this is a trunk-only solve (MoE `n_hot` is solved
            # separately in `pack_omx_xort_checkpoint` under its own budget, and Wave 0B lossy MoE
            # repacks are already gated upstream by `_check_omx_lossy_fences`).
            rushton_res = allocate_joint_trunk_moe_rushton(
                trunk_blocks,
                moe_coupling=coupling,
                router_aware=True,
                uma_budget_bytes=eff_budget,
                budget_regime=budget_regime,
                solver=trunk_solver,
                trunk_options_bpw=tuple(float(b) for b in norm_trunk_opts),
                r_min_trunk=min(4.0, float(min(norm_trunk_opts))),
                r_max_trunk=max(8.5, float(max(norm_trunk_opts))),
                dense_collinearity_warn=False,
                expert_source_format=src_fmt,
                allow_lossy_cold_repack=allow_lossy_cold_repack,
                mhc_pin=not allow_low_bit_mhc,
                **moe_kwargs,
            )
            solved_bpw = rushton_res["trunk_bpw"]
            for rec, _vbpws, _bmap in free_recs:
                chosen_specs[rec["raw_stem"]] = _bpw_to_affine_spec(
                    float(solved_bpw[rec["canon_stem"]])
                )
    elif trunk_target_bpw is not None:
        t_bits, t_gs = _bpw_to_affine_spec(trunk_target_bpw)
        for rec in records:
            if rec["is_pinned"] or rec["explicit_spec"] is not None or rec["src_info"]["mode"] == "fp8":
                continue
            k_in = rec["k_in"]
            if k_in % t_gs != 0 or (k_in * t_bits) % 32 != 0:
                continue
            chosen_specs[rec["raw_stem"]] = (t_bits, t_gs)

    targets: dict[str, tuple[int, int]] = {}
    stem_src_map: dict[str, dict[str, Any]] = {}
    total_trunk_bytes = int(non2d_trunk_bytes)
    for rec in records:
        raw_stem = rec["raw_stem"]
        src_info = rec["src_info"]
        stem_src_map[raw_stem] = {
            **src_info,
            "src_nbytes": int(rec["src_nbytes"]),
            "is_pinned": bool(rec["is_pinned"]),
        }
        spec = chosen_specs.get(raw_stem)
        if spec is None or rec["is_pinned"]:
            total_trunk_bytes += int(rec["src_nbytes"])
            continue
        t_bits, t_gs = spec
        if (
            src_info["is_quantized"]
            and int(src_info["bits"]) == t_bits
            and int(src_info["group_size"]) == t_gs
            and src_info["mode"] == "affine"
        ):
            total_trunk_bytes += int(rec["src_nbytes"])
            continue
        targets[raw_stem] = (t_bits, t_gs)
        total_trunk_bytes += _affine_tensor_bytes(
            rec["n_out"], rec["k_in"], t_bits, t_gs, scale_itemsize=target_scale_itemsize
        )

    if trunk_budget_bytes is not None and int(total_trunk_bytes) > int(trunk_budget_bytes):
        raise ValueError(
            f"Infeasible trunk_budget_bytes={int(trunk_budget_bytes)}: "
            f"planned trunk_bytes ({int(total_trunk_bytes)} B, incl. {int(non2d_trunk_bytes)} B non-2D) "
            f"exceeds budget by {int(total_trunk_bytes) - int(trunk_budget_bytes)} B."
        )

    return targets, stem_src_map, int(pinned_count), int(total_trunk_bytes)


@dataclass(frozen=True)
class PackOmxReport:
    """Summary receipt returned by :func:`pack_omx_xort_checkpoint`."""

    source_dir: str
    output_dir: str
    bf16_expert_source: str | None
    hot_format: str
    xort_L: int
    num_layers: int
    num_experts: int
    n_hot_per_layer: list[int]
    hot_from_base: bool
    stream_bf16_lm_head: bool
    strip_vision: bool
    strip_mtp: bool
    strip_ple: bool
    output_shards: list[str]
    output_total_bytes: int
    source_total_bytes: int
    layers_packed_this_run: list[int]
    layers_resumed: list[int]
    bf16_shards_streamed: int
    streamed_bytes_downloaded: int
    streamed_bytes_unlinked: int
    permutation_max_abs_diff: float
    all_routers_verified_exact: bool
    calibration_source: str
    manifest_path: str
    cascaded_repack: dict[str, Any] = field(default_factory=dict)
    lock_telemetry: dict[str, Any] | None = None
    bitwoven_lm_head: bool = False
    mmap_embeddings_default: bool = False
    trunk_requantized_stems: int = 0
    trunk_pinned_stems: int = 0
    trunk_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source_dir": self.source_dir,
            "output_dir": self.output_dir,
            "bf16_expert_source": self.bf16_expert_source,
            "hot_format": self.hot_format,
            "xort_L": self.xort_L,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "n_hot_per_layer": list(self.n_hot_per_layer),
            "hot_from_base": self.hot_from_base,
            "stream_bf16_lm_head": self.stream_bf16_lm_head,
            "strip_vision": self.strip_vision,
            "strip_mtp": self.strip_mtp,
            "strip_ple": self.strip_ple,
            "output_shards": list(self.output_shards),
            "output_total_bytes": self.output_total_bytes,
            "source_total_bytes": self.source_total_bytes,
            "layers_packed_this_run": list(self.layers_packed_this_run),
            "layers_resumed": list(self.layers_resumed),
            "bf16_shards_streamed": self.bf16_shards_streamed,
            "streamed_bytes_downloaded": self.streamed_bytes_downloaded,
            "streamed_bytes_unlinked": self.streamed_bytes_unlinked,
            "permutation_max_abs_diff": self.permutation_max_abs_diff,
            "all_routers_verified_exact": self.all_routers_verified_exact,
            "calibration_source": self.calibration_source,
            "manifest_path": self.manifest_path,
            "cascaded_repack": dict(self.cascaded_repack),
            "bitwoven_lm_head": self.bitwoven_lm_head,
            "mmap_embeddings_default": self.mmap_embeddings_default,
            "trunk_requantized_stems": self.trunk_requantized_stems,
            "trunk_pinned_stems": self.trunk_pinned_stems,
            "trunk_bytes": self.trunk_bytes,
        }
        if self.lock_telemetry is not None:
            out["lock_telemetry"] = dict(self.lock_telemetry)
        return out


def pack_omx_xort_checkpoint(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    hot_format: str = "affine_q4_g64",
    xort_L: int = 12,
    n_hot: int | Sequence[int] | None = None,
    target_avg_bits: float | None = None,
    bf16_expert_source: str | Path | None = None,
    stream_hf_shards: bool = False,
    bf16_revision: str = "main",
    bf16_base_url: str | None = None,
    bf16_url_map: Mapping[str, str] | None = None,
    hf_token: str | None = None,
    temp_parent: str | Path | None = None,
    hot_from_base: bool | None = None,
    stream_bf16_lm_head: bool = False,
    resume: bool = False,
    calibration_path: str | Path | None = None,
    calibration: MixedBitCalibration | Mapping[str, Any] | None = None,
    run_calibration: bool | None = None,
    calibration_prompts: Sequence[str] | None = None,
    permutations: Sequence[Sequence[int]] | np.ndarray | None = None,
    budget_regime: str = "storage",
    pi_gamma: float = DEFAULT_PI_GAMMA,
    impute_unvisited: str = "median",
    force_full_layers: Sequence[int] | None = None,
    rtaq_reserve_frac: float = DEFAULT_RTAQ_RESERVE_FRAC,
    n_alpha: int = 2,
    expert_chunk: int = 8,
    allow_lossy_hot_repack: bool = False,
    allow_lossy_cold_repack: bool = False,
    allow_quantized_router: bool = False,
    strip_vision: bool = False,
    strip_mtp: bool = False,
    strip_ple: bool = False,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    verify_routing: bool = True,
    device: str = "cpu",
    scale_dtype: str = "bfloat16",
    lock_path: str | Path | None = None,
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
    bitwoven_lm_head: bool = False,
    bitwoven_hi4_resident: bool = True,
    bitwoven_chunk_rows: int = 4096,
    mmap_embeddings_default: bool = False,
    trunk_quant_plan: Mapping[str, Mapping[str, Any]] | None = None,
    use_rushton_trunk: bool = False,
    trunk_target_bpw: float | None = None,
    trunk_budget_bytes: int | None = None,
    trunk_options_bpw: Sequence[float] = _DEFAULT_TRUNK_OPTIONS_BPW,
    extra_pinned_trunk: Sequence[str] = _DEFAULT_EXTRA_PINNED_TRUNK,
    allow_lossy_trunk_repack: bool = False,
    allow_low_bit_mhc: bool = False,
    trunk_solver: str = "rushton",
    trunk_lambda_base: Mapping[str, float] | None = None,
    trunk_distortions: Mapping[str, Mapping[float, float]] | None = None,
) -> PackOmxReport:
    """Stream-pack a Qwen4 checkpoint into `omx_xort_v1` (`oMX-Q4X2`, `oMX-XORT32`, or uniform `xort`).

    Supports Mode A (verbatim `oQ4e` hot + BF16-streamed `xort2` cold), Mode B (BF16-streamed
    `xort3_g128` hot + `xort2` cold, plus optional `stream_bf16_lm_head=True`), and Mode C
    (single local dense BF16 `source_dir`). Refuses lossy `oQ4e -> xort2` cold repacking by
    default (`allow_lossy_cold_repack=False`, Wave 0B `FAIL_ROUTE_TO_BF16_STREAM`).
    """
    from fast_shared.moe_xort_mixed_metal import normalize_hot_format
    from fast_shared.xor_trellis_metal import XORT_VALID_DEPTHS

    sdir = Path(source_dir).expanduser().resolve()
    odir = Path(output_dir).expanduser().resolve()
    if sdir == odir:
        raise ValueError("output_dir must differ from source_dir (never overwrite source in place)")
    if not (sdir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {sdir}")
    if calibration_path is not None and calibration is not None:
        raise ValueError("Provide at most one of calibration_path or calibration")
    if n_hot is not None and target_avg_bits is not None:
        raise ValueError("Provide at most one of n_hot or target_avg_bits")
    if isinstance(xort_L, bool) or int(xort_L) not in XORT_VALID_DEPTHS:
        raise ValueError(f"Unsupported xort_L={xort_L!r}; expected one of {XORT_VALID_DEPTHS}")
    hfmt = normalize_hot_format(hot_format)
    if hfmt not in _OMX_ALLOWED_HOT_FORMATS:
        raise ValueError(f"Unsupported Qwen4 oMX hot_format={hot_format!r}; expected one of {_OMX_ALLOWED_HOT_FORMATS}")
    if int(expert_chunk) < 1:
        raise ValueError(f"expert_chunk must be >= 1, got {expert_chunk}")
    if int(n_alpha) < 1:
        raise ValueError(f"n_alpha must be >= 1, got {n_alpha}")
    if stream_bf16_lm_head and not (bf16_expert_source is not None or bf16_base_url or bf16_url_map):
        raise ValueError("stream_bf16_lm_head=True requires bf16_expert_source (or bf16_base_url/bf16_url_map)")
    if stream_hf_shards and bf16_expert_source is None and not bf16_base_url and not bf16_url_map:
        raise ValueError("stream_hf_shards=True requires bf16_expert_source (or bf16_base_url/bf16_url_map)")
    for bname, bval in (
        ("bitwoven_lm_head", bitwoven_lm_head),
        ("bitwoven_hi4_resident", bitwoven_hi4_resident),
        ("mmap_embeddings_default", mmap_embeddings_default),
        ("use_rushton_trunk", use_rushton_trunk),
        ("allow_lossy_trunk_repack", allow_lossy_trunk_repack),
        ("allow_low_bit_mhc", allow_low_bit_mhc),
    ):
        if not isinstance(bval, bool):
            raise ValueError(f"{bname} must be a bool, got {type(bval).__name__}")
    if not isinstance(trunk_solver, str) or trunk_solver not in ("rushton", "rco"):
        raise ValueError(f"trunk_solver must be 'rushton' or 'rco', got {trunk_solver!r}")
    if not isinstance(budget_regime, str) or budget_regime not in ("storage", "decode_read"):
        raise ValueError(f"budget_regime must be 'storage' or 'decode_read', got {budget_regime!r}")
    norm_trunk_lambda_base = (
        _normalize_trunk_lambda_base(trunk_lambda_base) if trunk_lambda_base is not None else None
    )
    norm_trunk_distortions = (
        _normalize_trunk_distortions(trunk_distortions) if trunk_distortions is not None else None
    )
    if isinstance(bitwoven_chunk_rows, bool) or int(bitwoven_chunk_rows) < 1:
        raise ValueError(f"bitwoven_chunk_rows must be a positive int, got {bitwoven_chunk_rows!r}")
    norm_trunk_target_bpw: float | None = None
    if trunk_target_bpw is not None:
        norm_trunk_target_bpw = _canonical_bpw(trunk_target_bpw)
    norm_trunk_budget: int | None = None
    if trunk_budget_bytes is not None:
        if isinstance(trunk_budget_bytes, bool) or not isinstance(trunk_budget_bytes, (int, np.integer)) or int(trunk_budget_bytes) < 0:
            raise ValueError(
                f"trunk_budget_bytes must be a non-negative int or None, got {trunk_budget_bytes!r}"
            )
        norm_trunk_budget = int(trunk_budget_bytes)
    if isinstance(trunk_options_bpw, (str, bytes, bytearray)) or not isinstance(trunk_options_bpw, Sequence):
        raise ValueError("trunk_options_bpw must be a sequence of bpw floats")
    norm_trunk_opts = tuple(sorted({_canonical_bpw(b) for b in trunk_options_bpw}))
    if not norm_trunk_opts:
        raise ValueError("trunk_options_bpw must be non-empty")
    if isinstance(extra_pinned_trunk, (str, bytes, bytearray)) or not isinstance(extra_pinned_trunk, Sequence):
        raise ValueError("extra_pinned_trunk must be a sequence of stem strings")
    extra_pinned_list: list[str] = []
    for item in extra_pinned_trunk:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"extra_pinned_trunk elements must be non-empty str, got {item!r}")
        extra_pinned_list.append(_canonical_omx_key(item.strip()))
    extra_pinned_canon = frozenset(extra_pinned_list)
    norm_trunk_plan: dict[str, tuple[int, int]] = {}
    if trunk_quant_plan is not None:
        if not isinstance(trunk_quant_plan, Mapping):
            raise ValueError("trunk_quant_plan must be a mapping of stem -> {'bits', 'group_size'}")
        for raw_k, spec_v in trunk_quant_plan.items():
            if not isinstance(raw_k, str) or not raw_k.strip():
                raise ValueError(f"trunk_quant_plan keys must be non-empty str, got {raw_k!r}")
            if not isinstance(spec_v, Mapping):
                raise ValueError(f"trunk_quant_plan[{raw_k!r}] must be a mapping")
            bits_v = spec_v.get("bits")
            gs_v = spec_v.get("group_size")
            mode_v = spec_v.get("mode", "affine")
            if isinstance(bits_v, bool) or bits_v not in (4, 6, 8):
                raise ValueError(f"trunk_quant_plan[{raw_k!r}]['bits'] must be 4, 6, or 8, got {bits_v!r}")
            if isinstance(gs_v, bool) or gs_v not in (64, 128):
                raise ValueError(f"trunk_quant_plan[{raw_k!r}]['group_size'] must be 64 or 128, got {gs_v!r}")
            if mode_v != "affine":
                raise ValueError(f"trunk_quant_plan[{raw_k!r}]['mode'] must be 'affine', got {mode_v!r}")
            if (int(bits_v), int(gs_v)) not in _AFFINE_SPEC_TO_BPW:
                raise ValueError(
                    f"trunk_quant_plan[{raw_k!r}] unsupported (bits={bits_v}, group_size={gs_v}); "
                    f"expected one of {sorted(_AFFINE_SPEC_TO_BPW)}"
                )
            ck = _canonical_omx_key(raw_k.strip())
            if ck in norm_trunk_plan:
                raise ValueError(f"Duplicate canonical stem in trunk_quant_plan: {ck!r}")
            norm_trunk_plan[ck] = (int(bits_v), int(gs_v))

    _validate_min_free_mem_gib_arg(min_free_mem_gib)
    with optional_locked_swap_window(
        lock_path,
        label="fast_qwen4_pack_omx",
        min_free_mem_gib=min_free_mem_gib,
        free_mem_reader=free_mem_reader,
    ) as lock_info:
        return _pack_omx_xort_checkpoint_guarded(
            sdir=sdir,
            odir=odir,
            hfmt=hfmt,
            xort_L=int(xort_L),
            n_hot=n_hot,
            target_avg_bits=target_avg_bits,
            bf16_expert_source=bf16_expert_source,
            stream_hf_shards=bool(stream_hf_shards),
            bf16_revision=str(bf16_revision),
            bf16_base_url=bf16_base_url,
            bf16_url_map=bf16_url_map,
            hf_token=hf_token,
            temp_parent=temp_parent,
            hot_from_base=hot_from_base,
            stream_bf16_lm_head=bool(stream_bf16_lm_head),
            resume=bool(resume),
            calibration_path=calibration_path,
            calibration=calibration,
            run_calibration=run_calibration,
            calibration_prompts=calibration_prompts,
            permutations=permutations,
            budget_regime=budget_regime,
            pi_gamma=float(pi_gamma),
            impute_unvisited=impute_unvisited,
            force_full_layers=force_full_layers,
            rtaq_reserve_frac=float(rtaq_reserve_frac),
            n_alpha=int(n_alpha),
            expert_chunk=int(expert_chunk),
            allow_lossy_hot_repack=bool(allow_lossy_hot_repack),
            allow_lossy_cold_repack=bool(allow_lossy_cold_repack),
            allow_quantized_router=bool(allow_quantized_router),
            strip_vision=bool(strip_vision),
            strip_mtp=bool(strip_mtp),
            strip_ple=bool(strip_ple),
            max_shard_bytes=max(1, int(max_shard_bytes)),
            verify_routing=bool(verify_routing),
            device=str(device),
            scale_dtype=str(scale_dtype),
            lock_info=lock_info,
            bitwoven_lm_head=bool(bitwoven_lm_head),
            bitwoven_hi4_resident=bool(bitwoven_hi4_resident),
            bitwoven_chunk_rows=int(bitwoven_chunk_rows),
            mmap_embeddings_default=bool(mmap_embeddings_default),
            norm_trunk_plan=norm_trunk_plan,
            use_rushton_trunk=bool(use_rushton_trunk),
            trunk_target_bpw=norm_trunk_target_bpw,
            trunk_budget_bytes=norm_trunk_budget,
            norm_trunk_opts=norm_trunk_opts,
            extra_pinned_canon=extra_pinned_canon,
            allow_lossy_trunk_repack=bool(allow_lossy_trunk_repack),
            allow_low_bit_mhc=bool(allow_low_bit_mhc),
            trunk_solver=trunk_solver,
            trunk_lambda_base=norm_trunk_lambda_base,
            trunk_distortions=norm_trunk_distortions,
        )


def _pack_omx_xort_checkpoint_guarded(
    *,
    sdir: Path,
    odir: Path,
    hfmt: str,
    xort_L: int,
    n_hot: int | Sequence[int] | None,
    target_avg_bits: float | None,
    bf16_expert_source: str | Path | None,
    stream_hf_shards: bool,
    bf16_revision: str,
    bf16_base_url: str | None,
    bf16_url_map: Mapping[str, str] | None,
    hf_token: str | None,
    temp_parent: str | Path | None,
    hot_from_base: bool | None,
    stream_bf16_lm_head: bool,
    resume: bool,
    calibration_path: str | Path | None,
    calibration: MixedBitCalibration | Mapping[str, Any] | None,
    run_calibration: bool | None,
    calibration_prompts: Sequence[str] | None,
    permutations: Sequence[Sequence[int]] | np.ndarray | None,
    budget_regime: str,
    pi_gamma: float,
    impute_unvisited: str,
    force_full_layers: Sequence[int] | None,
    rtaq_reserve_frac: float,
    n_alpha: int,
    expert_chunk: int,
    allow_lossy_hot_repack: bool,
    allow_lossy_cold_repack: bool,
    allow_quantized_router: bool,
    strip_vision: bool,
    strip_mtp: bool,
    strip_ple: bool,
    max_shard_bytes: int,
    verify_routing: bool,
    device: str,
    scale_dtype: str,
    lock_info: Any,
    bitwoven_lm_head: bool,
    bitwoven_hi4_resident: bool,
    bitwoven_chunk_rows: int,
    mmap_embeddings_default: bool,
    norm_trunk_plan: Mapping[str, tuple[int, int]],
    use_rushton_trunk: bool,
    trunk_target_bpw: float | None,
    trunk_budget_bytes: int | None,
    norm_trunk_opts: tuple[float, ...],
    extra_pinned_canon: frozenset[str],
    allow_lossy_trunk_repack: bool,
    allow_low_bit_mhc: bool,
    trunk_solver: str = "rushton",
    trunk_lambda_base: Mapping[str, float] | None = None,
    trunk_distortions: Mapping[str, Mapping[float, float]] | None = None,
) -> PackOmxReport:
    import mlx.core as mx
    from .model import Qwen4Config

    cfg_bytes = (sdir / "config.json").read_bytes()
    config_sha256 = hashlib.sha256(cfg_bytes).hexdigest()
    cfg_raw = json.loads(cfg_bytes.decode("utf-8"))
    config = Qwen4Config.from_dict(cfg_raw)
    l_cnt = int(config.num_hidden_layers)
    e_cnt = int(config.num_experts)
    h_dim = int(config.hidden_size)
    i_dim = int(config.moe_intermediate_size)

    locations, src_meta = _scan_checkpoint_tensors(sdir)
    source_total_bytes = sum(loc.nbytes for loc in locations.values())
    base_fp_payload = [
        [k, loc.dtype, list(loc.shape), int(loc.nbytes)] for k, loc in sorted(locations.items())
    ]
    base_model_fingerprint = hashlib.sha256(
        json.dumps(base_fp_payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    has_bf16_source = bf16_expert_source is not None or bool(bf16_base_url) or bool(bf16_url_map)
    stream_bitwoven_lm = bool(bitwoven_lm_head and stream_bf16_lm_head and has_bf16_source)
    local_lm_locs: dict[str, _TensorLocation] = {}
    if bitwoven_lm_head:
        if config.tie_word_embeddings:
            raise ValueError(
                "bitwoven_lm_head=True requires an untied lm_head (tie_word_embeddings=False; "
                "Wave-3 guardrail prohibits resident bit-weaving on tied embeddings)"
            )
        if h_dim % 64 != 0:
            raise ValueError(
                f"bitwoven_lm_head=True requires hidden_size % 64 == 0, got {h_dim}"
            )
        if not stream_bitwoven_lm:
            for orig_k, loc in locations.items():
                if _is_mtp_or_vision_key(orig_k):
                    continue
                ck = _canonical_omx_key(orig_k)
                if ck.startswith("lm_head."):
                    local_lm_locs[ck[len("lm_head.") :]] = loc
            if "weight" not in local_lm_locs:
                raise ValueError(
                    "bitwoven_lm_head=True without stream_bf16_lm_head requires lm_head.weight in source_dir"
                )
            if "bias" in local_lm_locs:
                raise ValueError(
                    "bitwoven_lm_head=True does not support an additive lm_head.bias tensor"
                )
            if "weight_scale_inv" in local_lm_locs:
                raise ValueError(
                    "bitwoven_lm_head=True does not support FP8 local lm_head without stream_bf16_lm_head=True"
                )
            if "scales" in local_lm_locs:
                lm_spec = _infer_affine_spec(
                    local_lm_locs["weight"],
                    local_lm_locs["scales"],
                    local_lm_locs.get("biases"),
                    h_dim,
                )
                s_dt = local_lm_locs["scales"].dtype
                b_dt = local_lm_locs["biases"].dtype
                if (
                    int(lm_spec["bits"]) != 8
                    or int(lm_spec["group_size"]) != 64
                    or lm_spec["mode"] != "affine"
                    or s_dt != b_dt
                    or s_dt not in _FLOAT_DTYPES
                ):
                    raise ValueError(
                        f"Refusing bitwoven_lm_head=True from local Q{lm_spec['bits']}_g{lm_spec['group_size']} "
                        "lm_head without stream_bf16_lm_head=True; pass bf16_expert_source with "
                        "stream_bf16_lm_head=True (or a dense BF16/F16/F32 or Q8_g64 source_dir)."
                    )
            else:
                wl = local_lm_locs["weight"]
                if wl.dtype not in _FLOAT_DTYPES or len(wl.shape) != 2 or int(wl.shape[1]) != h_dim:
                    raise ValueError(
                        f"bitwoven_lm_head=True requires dense BF16/F16/F32 lm_head [V, {h_dim}] or Q8_g64; "
                        f"got dtype={wl.dtype!r}, shape={wl.shape}"
                    )

    prefixes, router_by_layer, moe_by_layer, layer_non_expert, aux_keys, lm_head_out_key = (
        _group_omx_base_tensors(
            locations,
            l_cnt,
            strip_vision=strip_vision,
            strip_mtp=strip_mtp,
            strip_ple=strip_ple,
            drop_lm_head=((stream_bf16_lm_head and has_bf16_source) or bitwoven_lm_head),
        )
    )
    _validate_routers(router_by_layer, l_cnt, allow_quantized_router=allow_quantized_router)
    base_has_experts, base_is_quantized, base_is_bit_exact_q4_g64 = _inspect_base_expert_format(
        config, moe_by_layer
    )

    if hot_from_base is None:
        if not has_bf16_source:
            eff_hot_from_base = True
        elif hfmt == "affine_q4_g64" and base_is_bit_exact_q4_g64:
            eff_hot_from_base = True
        else:
            eff_hot_from_base = False
    else:
        eff_hot_from_base = bool(hot_from_base)

    # Resolve per-layer n_hot & permutations (never scan remote BF16 shards for distortion!)
    saved_perm_path = odir / "expert_permutation.json"
    saved_perm_data: dict[str, Any] | None = None
    if resume and saved_perm_path.is_file():
        saved_perm_data = json.loads(saved_perm_path.read_text(encoding="utf-8"))

    def _check_omx_lossy_fences(check_hot: bool, check_cold: bool) -> None:
        if eff_hot_from_base and check_hot:
            if not base_has_experts:
                raise ValueError(
                    "hot_from_base=True requires expert tensors in source_dir; pass --no-hot-from-base with bf16_expert_source"
                )
            if base_is_quantized and (hfmt == "xort3_g128" or not base_is_bit_exact_q4_g64) and not allow_lossy_hot_repack:
                raise ValueError(
                    f"Refusing lossy cascaded hot-expert repack from quantized base checkpoint to "
                    f"hot_format={hfmt!r} (fs-bgpy / Wave 0B). Pass bf16_expert_source with "
                    "hot_from_base=False (or a dense BF16 source_dir), or pass allow_lossy_hot_repack=True "
                    "strictly for ablation runs."
                )
        if (not has_bf16_source) and check_cold:
            if not base_has_experts:
                raise ValueError("source_dir lacks expert tensors and bf16_expert_source was not provided")
            if base_is_quantized and not allow_lossy_cold_repack:
                raise ValueError(
                    "Refusing lossy cascaded cold-expert repack oQ4e/quantized -> xort2 "
                    "(Wave 0B FAIL_ROUTE_TO_BF16_STREAM: E4/E2 = 0.1169, +10.57% excess MSE at L=12; "
                    "E4/E2 = 0.1211, +11.01% excess MSE at L=14). Pass bf16_expert_source "
                    "(with stream_hf_shards=True for HF repos) or a dense BF16 source_dir, or pass "
                    "allow_lossy_cold_repack=True strictly for synthetic/ablation runs."
                )

    n_hot_seq: list[int] | None = None
    proxy_target_bits: float = DEFAULT_TARGET_AVG_BITS
    early_slots: int | None = None
    if n_hot is not None:
        if isinstance(n_hot, (int, np.integer)) and not isinstance(n_hot, bool):
            n_hot_seq = [int(n_hot)] * l_cnt
        elif isinstance(n_hot, Sequence) and not isinstance(n_hot, (str, bytes, bytearray)):
            raw_nh = list(n_hot)
            if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in raw_nh):
                raise ValueError(f"n_hot sequence elements must be ints (not bool), got {n_hot!r}")
            n_hot_seq = [int(v) for v in raw_nh]
            if len(n_hot_seq) != l_cnt:
                raise ValueError(f"len(n_hot)={len(n_hot_seq)} != num_layers={l_cnt}")
        else:
            raise ValueError(f"n_hot must be an int, sequence of ints, or None, got {n_hot!r}")
        for li, v in enumerate(n_hot_seq):
            if v < 0 or v > e_cnt:
                raise ValueError(f"Layer {li}: n_hot={v} out of range [0, {e_cnt}]")
        if any(v > 0 for v in n_hot_seq) and hfmt == "none":
            raise ValueError("hot_format='none' requires n_hot == 0 on every layer")
        if all(v == 0 for v in n_hot_seq):
            hfmt = "none"
    elif target_avg_bits is not None:
        if hfmt == "none":
            n_hot_seq = [0] * l_cnt
        else:
            cold_bpw = 2.25
            hot_bpw = 4.50 if hfmt == "affine_q4_g64" else 3.25
            tb = float(target_avg_bits)
            if not math.isfinite(tb) or not (cold_bpw <= tb <= hot_bpw):
                raise ValueError(
                    f"target_avg_bits={target_avg_bits!r} must be in [{cold_bpw}, {hot_bpw}] for hot_format={hfmt!r}"
                )
            frac = (tb - cold_bpw) / (hot_bpw - cold_bpw)
            slots = int(round(frac * float(l_cnt * e_cnt)))
            early_slots = slots
            proxy_target_bits = 3.0 + float(slots) / float(max(1, l_cnt * e_cnt))
    elif hfmt == "none":
        n_hot_seq = [0] * l_cnt
    elif saved_perm_data is not None and isinstance(saved_perm_data.get("n_hot_per_layer"), list):
        n_hot_seq = [int(v) for v in saved_perm_data["n_hot_per_layer"]]
    else:
        raise ValueError(f"Specify n_hot or target_avg_bits when hot_format={hfmt!r}")

    # Fail-closed Wave 0B / lossy-hot check BEFORE loading the 35B model for calibration or scanning shards!
    if n_hot_seq is not None:
        _check_omx_lossy_fences(any(v > 0 for v in n_hot_seq), any(v < e_cnt for v in n_hot_seq))
    elif early_slots is not None:
        _check_omx_lossy_fences(hfmt != "none" and early_slots > 0, hfmt == "none" or early_slots < l_cnt * e_cnt)

    eff_permutations = permutations
    if (
        eff_permutations is None
        and calibration is None
        and calibration_path is None
        and saved_perm_data is not None
        and isinstance(saved_perm_data.get("new_to_old"), list)
    ):
        eff_permutations = saved_perm_data["new_to_old"]

    cal_source = "explicit_plan"
    cal_kl_frozen: np.ndarray | None = None
    if eff_permutations is not None and n_hot_seq is not None:
        dummy_cal = MixedBitCalibration(
            traffic_counts=np.ones((l_cnt, e_cnt), dtype=np.float64),
            expert_distortion=np.ones((l_cnt, e_cnt), dtype=np.float64),
            source="explicit_plan" if saved_perm_data is None else "resumed_plan",
        )
        plan = _solve_allocation_plan(
            config,
            dummy_cal,
            target_avg_bits=DEFAULT_TARGET_AVG_BITS,
            budget_regime=budget_regime,
            pi_gamma=pi_gamma,
            impute_unvisited=impute_unvisited,
            force_full_layers=force_full_layers,
            rtaq_reserve_frac=rtaq_reserve_frac,
            n_hot_per_layer=n_hot_seq,
            permutations=eff_permutations,
        )
        cal_source = dummy_cal.source
        if use_rushton_trunk and (calibration is not None or calibration_path is not None):
            if calibration_path is not None:
                _cal_tmp = MixedBitCalibration.from_json_file(
                    calibration_path, num_layers=l_cnt, num_experts=e_cnt
                )
            else:
                _cal_tmp = (
                    calibration
                    if isinstance(calibration, MixedBitCalibration)
                    else MixedBitCalibration.from_dict(
                        calibration, num_layers=l_cnt, num_experts=e_cnt, source="in_memory"
                    )
                )
            cal_kl_frozen = _cal_tmp.kl_frozen_layer
    elif (
        n_hot_seq is not None
        and calibration is None
        and calibration_path is None
        and run_calibration is not True
    ):
        ident = np.tile(np.arange(e_cnt, dtype=np.int32), (l_cnt, 1))
        dummy_cal = MixedBitCalibration(
            traffic_counts=np.ones((l_cnt, e_cnt), dtype=np.float64),
            expert_distortion=np.ones((l_cnt, e_cnt), dtype=np.float64),
            source="explicit_n_hot_identity",
        )
        plan = _solve_allocation_plan(
            config,
            dummy_cal,
            target_avg_bits=DEFAULT_TARGET_AVG_BITS,
            budget_regime=budget_regime,
            pi_gamma=pi_gamma,
            impute_unvisited=impute_unvisited,
            force_full_layers=force_full_layers,
            rtaq_reserve_frac=rtaq_reserve_frac,
            n_hot_per_layer=n_hot_seq,
            permutations=ident,
        )
        cal_source = dummy_cal.source
    else:
        if calibration_path is not None:
            cal = MixedBitCalibration.from_json_file(
                calibration_path, num_layers=l_cnt, num_experts=e_cnt
            )
        elif calibration is not None:
            cal = (
                calibration
                if isinstance(calibration, MixedBitCalibration)
                else MixedBitCalibration.from_dict(
                    calibration, num_layers=l_cnt, num_experts=e_cnt, source="in_memory"
                )
            )
        elif run_calibration is True or (
            run_calibration is None
            and n_hot_seq is None
            and (sdir / "tiktoken.model").is_file()
            and (sdir / "tokenizer_config.json").is_file()
        ):
            cal = calibrate_qwen4_mixed_bit(
                sdir,
                prompts=calibration_prompts,
                rtaq_reserve_frac=rtaq_reserve_frac,
                device=device,
            )
        else:
            if not base_has_experts:
                raise ValueError(
                    "Base checkpoint lacks expert tensors; pass explicit calibration or n_hot + permutations"
                )
            dist = compute_expert_distortion_from_shards(sdir, device=device)
            cal = MixedBitCalibration(
                traffic_counts=np.ones((l_cnt, e_cnt), dtype=np.float64),
                expert_distortion=dist,
                kl_frozen_layer=np.maximum(np.mean(dist, axis=1), 1e-12),
                source="shard_distortion_only",
            )
        if cal.expert_distortion is None:
            if n_hot_seq is None and base_has_experts:
                dist = compute_expert_distortion_from_shards(sdir, device=device)
                cal = MixedBitCalibration(
                    traffic_counts=cal.traffic_counts,
                    expert_distortion=dist,
                    kl_frozen_layer=cal.kl_frozen_layer,
                    rtaq_mask=cal.rtaq_mask,
                    rtaq_scores=cal.rtaq_scores,
                    source=f"{cal.source}+shard_distortion",
                    metadata=cal.metadata,
                )
            else:
                warnings.warn(
                    "Calibration supplied without expert_distortion; ranking by traffic alone "
                    "(arXiv:2610.20826v1).",
                    UserWarning,
                    stacklevel=2,
                )
                cal = MixedBitCalibration(
                    traffic_counts=cal.traffic_counts,
                    expert_distortion=np.ones((l_cnt, e_cnt), dtype=np.float64),
                    kl_frozen_layer=cal.kl_frozen_layer,
                    rtaq_mask=cal.rtaq_mask,
                    rtaq_scores=cal.rtaq_scores,
                    source=cal.source,
                    metadata=cal.metadata,
                )
        plan = _solve_allocation_plan(
            config,
            cal,
            target_avg_bits=proxy_target_bits,
            budget_regime=budget_regime,
            pi_gamma=pi_gamma,
            impute_unvisited=impute_unvisited,
            force_full_layers=force_full_layers,
            rtaq_reserve_frac=rtaq_reserve_frac,
            n_hot_per_layer=n_hot_seq,
            permutations=None,
        )
        cal_source = cal.source
        cal_kl_frozen = cal.kl_frozen_layer

    n_hot_arr: np.ndarray = plan["n_hot"]
    new_to_old: np.ndarray = plan["new_to_old"]
    old_to_new: np.ndarray = plan["old_to_new"]
    n_hot_list = [int(v) for v in n_hot_arr.tolist()]
    new_to_old_list = [[int(x) for x in row] for row in new_to_old.tolist()]
    old_to_new_list = [[int(x) for x in row] for row in old_to_new.tolist()]
    if all(v == 0 for v in n_hot_list):
        hfmt = "none"

    any_hot = any(v > 0 for v in n_hot_list)
    any_cold = any(v < e_cnt for v in n_hot_list)

    # Re-check Wave 0B + fs-bgpy fences on the final solved allocation BEFORE creating `odir` or downloading shards!
    _check_omx_lossy_fences(any_hot, any_cold)

    trunk_active = bool(use_rushton_trunk or trunk_target_bpw is not None or norm_trunk_plan)
    is_16gb_residency_pack = bool(bitwoven_lm_head or mmap_embeddings_default or trunk_active)
    if is_16gb_residency_pack and allow_quantized_router:
        warnings.warn(
            "16 GB residency packs require fp32_router=True and unquantized (>= BF16) routers; "
            "allow_quantized_router=True is strictly for ablation runs.",
            UserWarning,
            stacklevel=2,
        )
    trunk_targets: dict[str, tuple[int, int]] = {}
    trunk_stem_src_map: dict[str, dict[str, Any]] = {}
    trunk_pinned_stems = 0
    trunk_bytes: int | None = None
    if trunk_active:
        trunk_targets, trunk_stem_src_map, trunk_pinned_stems, trunk_bytes = (
            _plan_protected_trunk_compression(
                config=config,
                locations=locations,
                layer_non_expert=layer_non_expert,
                router_by_layer=router_by_layer,
                aux_keys=aux_keys,
                num_layers=l_cnt,
                norm_trunk_plan=norm_trunk_plan,
                use_rushton_trunk=use_rushton_trunk,
                trunk_target_bpw=trunk_target_bpw,
                trunk_budget_bytes=trunk_budget_bytes,
                norm_trunk_opts=norm_trunk_opts,
                extra_pinned_canon=extra_pinned_canon,
                allow_lossy_trunk_repack=allow_lossy_trunk_repack,
                allow_low_bit_mhc=allow_low_bit_mhc,
                has_bf16_source=has_bf16_source,
                base_is_quantized=base_is_quantized,
                base_is_bit_exact_q4_g64=base_is_bit_exact_q4_g64,
                allow_lossy_cold_repack=allow_lossy_cold_repack,
                scale_dtype=scale_dtype,
                kl_frozen_layer=cal_kl_frozen,
                trunk_lambda_base=trunk_lambda_base,
                trunk_distortions=trunk_distortions,
                budget_regime=budget_regime,
                trunk_solver=trunk_solver,
            )
        )

    perm_sha256 = hashlib.sha256(
        json.dumps(new_to_old_list, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    preset_name = f"qwen4_omx_{hfmt}_l{xort_L}"
    source_repo_id = (
        str(bf16_expert_source)
        if bf16_expert_source is not None
        else (bf16_base_url if bf16_base_url else ("url_map" if bf16_url_map else sdir.name))
    )
    source_rev_id = bf16_revision if has_bf16_source else "local"
    pack_options: dict[str, Any] = {
        "hot_format": hfmt,
        "xort_L": int(xort_L),
        "n_hot_per_layer": n_hot_list,
        "perm_sha256": perm_sha256,
        "hot_from_base": bool(eff_hot_from_base),
        "base_model_fingerprint": base_model_fingerprint,
        "stream_bf16_lm_head": bool(stream_bf16_lm_head),
        "strip_ple": bool(strip_ple),
        "strip_mtp": bool(strip_mtp),
        "strip_vision": bool(strip_vision),
        "n_alpha": int(n_alpha),
        "scale_dtype": str(scale_dtype),
        "max_shard_bytes": int(max_shard_bytes),
        "allow_lossy_hot_repack": bool(allow_lossy_hot_repack),
        "allow_lossy_cold_repack": bool(allow_lossy_cold_repack),
        "bitwoven_lm_head": bool(bitwoven_lm_head),
        "bitwoven_hi4_resident": bool(bitwoven_hi4_resident),
        "bitwoven_chunk_rows": int(bitwoven_chunk_rows),
        "mmap_embeddings_default": bool(mmap_embeddings_default),
        "use_rushton_trunk": bool(use_rushton_trunk),
        "trunk_target_bpw": trunk_target_bpw,
        "trunk_budget_bytes": trunk_budget_bytes,
        "trunk_options_bpw": [float(b) for b in norm_trunk_opts],
        "extra_pinned_trunk": sorted(extra_pinned_canon),
        "trunk_quant_plan": {
            k: {"bits": v[0], "group_size": v[1], "mode": "affine"}
            for k, v in sorted(norm_trunk_plan.items())
        },
        "allow_lossy_trunk_repack": bool(allow_lossy_trunk_repack),
        "allow_low_bit_mhc": bool(allow_low_bit_mhc),
    }
    if use_rushton_trunk and trunk_solver != "rushton":
        pack_options["trunk_solver"] = trunk_solver

    plan_targets_json, plan_targets_sha = _compute_trunk_plan_digest(trunk_targets)
    if resume:
        manifest = load_and_validate_pack_manifest_for_resume(
            odir,
            expected_preset=preset_name,
            expected_source_repo=source_repo_id,
            expected_source_revision=source_rev_id,
            expected_config_sha256=config_sha256,
            expected_num_layers=l_cnt,
            expected_pack_options=pack_options,
        )
        if trunk_active or "trunk_plan_targets" in manifest.extra or "trunk_plan_sha256" in manifest.extra:
            saved_raw_targets = manifest.extra.get("trunk_plan_targets")
            saved_raw_sha = manifest.extra.get("trunk_plan_sha256")
            if not isinstance(saved_raw_targets, Mapping) or not isinstance(saved_raw_sha, str) or not saved_raw_sha:
                raise PackResumeIntegrityError(
                    "Cannot --resume: missing or malformed trunk_plan_targets / trunk_plan_sha256 in pack_manifest.json"
                )
            restored_targets: dict[str, tuple[int, int]] = {}
            for rk, rv in saved_raw_targets.items():
                if (
                    not isinstance(rk, str)
                    or not isinstance(rv, Sequence)
                    or isinstance(rv, (str, bytes, bytearray))
                    or len(rv) != 2
                    or isinstance(rv[0], bool)
                    or isinstance(rv[1], bool)
                    or not isinstance(rv[0], (int, np.integer))
                    or not isinstance(rv[1], (int, np.integer))
                ):
                    raise PackResumeIntegrityError(
                        f"Cannot --resume: malformed trunk_plan_targets entry for {rk!r}: {rv!r}"
                    )
                spec_pair = (int(rv[0]), int(rv[1]))
                if spec_pair not in _AFFINE_SPEC_TO_BPW:
                    raise PackResumeIntegrityError(
                        f"Cannot --resume: unsupported trunk_plan_targets spec {spec_pair!r} for {rk!r}"
                    )
                if trunk_active:
                    if rk not in trunk_stem_src_map:
                        raise PackResumeIntegrityError(
                            f"Cannot --resume: trunk_plan_targets references unknown stem {rk!r}"
                        )
                    if trunk_stem_src_map[rk].get("is_pinned"):
                        raise PackResumeIntegrityError(
                            f"Cannot --resume: trunk_plan_targets references pinned stem {rk!r}"
                        )
                restored_targets[rk] = spec_pair
            saved_canon, saved_sha_calc = _compute_trunk_plan_digest(restored_targets)
            if saved_sha_calc != saved_raw_sha:
                raise PackResumeIntegrityError(
                    "Cannot --resume: trunk_plan_targets SHA-256 mismatch in pack_manifest.json "
                    f"(expected {saved_raw_sha}, computed {saved_sha_calc})"
                )
            if (
                calibration is None
                and calibration_path is None
                and run_calibration is not True
                and trunk_lambda_base is None
                and trunk_distortions is None
            ):
                if trunk_active and trunk_bytes is not None:
                    dt_norm = str(scale_dtype).strip().lower()
                    s_item = 4 if dt_norm in ("float32", "f32", "fp32") else 2
                    trunk_bytes = _recompute_trunk_bytes(
                        trunk_targets,
                        trunk_bytes,
                        restored_targets,
                        trunk_stem_src_map,
                        scale_itemsize=s_item,
                    )
                    if trunk_budget_bytes is not None and int(trunk_bytes) > int(trunk_budget_bytes):
                        raise PackResumeIntegrityError(
                            f"Cannot --resume: restored trunk plan ({trunk_bytes} B) exceeds "
                            f"trunk_budget_bytes ({trunk_budget_bytes} B)"
                        )
                trunk_targets = restored_targets
            elif saved_sha_calc != plan_targets_sha or saved_canon != plan_targets_json:
                raise PackResumeMismatchError(
                    "Cannot --resume: solved trunk plan mismatch "
                    f"(manifest sha={saved_sha_calc[:12]} != requested sha={plan_targets_sha[:12]}; "
                    "calibration kl_frozen_layer, trunk_lambda_base/trunk_distortions, or trunk allocation changed)"
                )
        layers_resumed = sorted(int(li) for li in manifest.completed_layers)
    else:
        odir.mkdir(parents=True, exist_ok=True)
        manifest = PackManifest(
            schema_version=PACK_MANIFEST_SCHEMA_VERSION,
            preset=preset_name,
            source_repo=source_repo_id,
            source_revision=source_rev_id,
            config_sha256=config_sha256,
            num_layers=l_cnt,
            pack_options=pack_options,
            extra={
                "partial_shards": {},
                "bf16_shards_streamed": 0,
                "hot_preserved_bit_exact_layers": 0,
                "hot_cascaded_experts": 0,
                "cold_xort_experts": 0,
                "max_perm_diff": 0.0,
                "routers_verified": True,
                "router_verification": {},
                "trunk_requant_overrides": {},
                "trunk_requant_sources": {},
                "trunk_plan_targets": plan_targets_json,
                "trunk_plan_sha256": plan_targets_sha,
            },
        )
        _write_json_atomic(
            saved_perm_path,
            {
                "format": "omx_xort_v1",
                "num_layers": l_cnt,
                "num_experts": e_cnt,
                "hot_format": hfmt,
                "xort_L": int(xort_L),
                "n_hot_per_layer": n_hot_list,
                "new_to_old": new_to_old_list,
                "old_to_new": old_to_new_list,
                "perm_sha256": perm_sha256,
                "calibration_source": cal_source,
            },
        )
        save_pack_manifest_atomic(odir, manifest)
        layers_resumed = []

    partial_dir = odir / ".partial"
    partial_meta: dict[str, dict[str, Any]] = manifest.extra.setdefault("partial_shards", {})

    def _partial_path(li: int, proj: str) -> Path:
        return partial_dir / f"layer_{li:02d}_{proj}.safetensors"

    def _has_valid_partial(li: int, proj: str) -> bool:
        pkey = f"{li}:{proj}"
        p = _partial_path(li, proj)
        rec = partial_meta.get(pkey)
        if not p.is_file():
            return False
        if not isinstance(rec, Mapping):
            p.unlink(missing_ok=True)
            return False
        if int(p.stat().st_size) != int(rec["byte_size"]) or _compute_file_sha256(p) != str(rec["sha256"]):
            raise PackResumeIntegrityError(f"Corrupted partial staging shard: {p.name}")
        return True

    def _load_partial_wire(li: int, proj: str) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
        rt_map, _ = load_safetensors_file(_partial_path(li, proj))
        return {k: (rt.dtype, tuple(int(d) for d in rt.shape), rt.to_bytes()) for k, rt in rt_map.items()}

    def _has_completed_bitwoven_lm_head() -> bool:
        return (
            "aux_lm_head_hi4" in manifest.completed_aux
            and "aux_lm_head_lo4" in manifest.completed_aux
        )

    def _has_completed_streamed_lm_head() -> bool:
        return (
            _has_completed_bitwoven_lm_head()
            if bitwoven_lm_head
            else ("aux_lm_head" in manifest.completed_aux)
        )

    out_meta = dict(src_meta)
    out_meta["format"] = "pt"
    out_meta["omx_xort_format"] = "omx_xort_v1"
    out_meta["omx_xort_hot_format"] = hfmt
    out_meta["omx_xort_L"] = str(xort_L)

    layers_packed_this_run: list[int] = []
    bf16_shards_streamed_this_run = 0
    streamed_down = 0
    streamed_unlinked = 0
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu if device == "gpu" and mx.metal.is_available() else mx.cpu)

    try:
        with ExitStack() as stack:
            fp_cache = {
                sp: stack.enter_context(sp.open("rb"))
                for sp in sorted({loc.shard for loc in locations.values()})
            }

            def _finalize_layer(
                li: int,
                encoded_experts: dict[str, tuple[str, tuple[int, ...], bytes]],
            ) -> None:
                if li in manifest.completed_layers:
                    return
                prefix = prefixes.get(li, "")
                sw_prefix = f"{prefix}layers.{li}.mlp.switch_mlp."
                perm_l = new_to_old[li]
                n_hot_l = int(n_hot_list[li])
                e_cold_l = e_cnt - n_hot_l
                layer_wire: dict[str, tuple[str, tuple[int, ...], bytes]] = dict(encoded_experts)

                # Slice hot experts verbatim from `source_dir` when `eff_hot_from_base` is True
                hot_exact_layer = False
                if eff_hot_from_base and n_hot_l > 0 and f"{sw_prefix}gate_up_proj.hot_weight" not in layer_wire:
                    gu_src, dn_src = _load_layer_experts(config, li, moe_by_layer[li], fp_cache)
                    hot_ids = perm_l[:n_hot_l]
                    if hfmt == "affine_q4_g64":
                        (gw, gs, gb), gu_ex = _slice_or_quantize_experts(
                            gu_src, hot_ids, target_bits=4, scale_dtype=scale_dtype
                        )
                        (dw, ds, db), dn_ex = _slice_or_quantize_experts(
                            dn_src, hot_ids, target_bits=4, scale_dtype=scale_dtype
                        )
                        hot_exact_layer = bool(gu_ex and dn_ex)
                        layer_wire[f"{sw_prefix}gate_up_proj.hot_weight"] = _mx_to_wire(gw)
                        layer_wire[f"{sw_prefix}gate_up_proj.hot_scales"] = _mx_to_wire(gs)
                        layer_wire[f"{sw_prefix}gate_up_proj.hot_biases"] = _mx_to_wire(gb)
                        layer_wire[f"{sw_prefix}down_proj.hot_weight"] = _mx_to_wire(dw)
                        layer_wire[f"{sw_prefix}down_proj.hot_scales"] = _mx_to_wire(ds)
                        layer_wire[f"{sw_prefix}down_proj.hot_biases"] = _mx_to_wire(db)
                        del gw, gs, gb, dw, ds, db
                    else:
                        for pname, src_d, nd, kd in (
                            ("gate_up_proj", gu_src, 2 * i_dim, h_dim),
                            ("down_proj", dn_src, h_dim, i_dim),
                        ):
                            def _read_src(ids: np.ndarray, _sd: Mapping[str, Any] = src_d) -> np.ndarray:
                                idx_m = mx.array(ids.astype(np.int32), dtype=mx.int32)
                                wb = _dequantize_subset_bf16(_sd, idx_m)
                                mx.eval(wb)  # guard: allow-eval
                                return _mx_float_to_np_f32(wb, wire_dtype="BF16")

                            layer_wire.update(
                                _encode_omx_proj_from_reader(
                                    _read_src,
                                    proj_prefix=f"{sw_prefix}{pname}",
                                    n_dim=nd,
                                    k_dim=kd,
                                    hot_ids=hot_ids,
                                    cold_ids=np.empty((0,), dtype=np.int32),
                                    encode_hot=True,
                                    hot_format=hfmt,
                                    xort_L=xort_L,
                                    n_alpha=n_alpha,
                                    expert_chunk=expert_chunk,
                                    scale_dtype=scale_dtype,
                                )
                            )
                    del gu_src, dn_src

                # Permute & verify router (`mlp.gate`)
                perm_mx = mx.array(perm_l, dtype=mx.int32)
                r_locs = router_by_layer[li]
                r_w_loc = r_locs["weight"]
                w_gate_orig = _read_tensor_mx(r_w_loc, fp_cache)
                w_gate_perm = w_gate_orig[perm_mx]
                mx.eval(w_gate_orig, w_gate_perm)  # guard: allow-eval
                b_gate_orig = b_gate_perm = None
                if "bias" in r_locs:
                    b_gate_orig = _read_tensor_mx(r_locs["bias"], fp_cache)
                    b_gate_perm = b_gate_orig[perm_mx]
                    mx.eval(b_gate_orig, b_gate_perm)  # guard: allow-eval
                if "scales" in r_locs or r_w_loc.dtype not in _FLOAT_DTYPES:
                    if "scales" in r_locs:
                        layer_wire[r_locs["scales"].key] = _mx_to_wire(
                            _read_tensor_mx(r_locs["scales"], fp_cache)[perm_mx]
                        )
                    if "biases" in r_locs:
                        layer_wire[r_locs["biases"].key] = _mx_to_wire(
                            _read_tensor_mx(r_locs["biases"], fp_cache)[perm_mx]
                        )
                elif verify_routing:
                    rep = verify_permutation_invariance(
                        w_gate_orig,
                        w_gate_perm,
                        perm_l,
                        bias_orig=b_gate_orig,
                        bias_perm=b_gate_perm,
                        top_k=config.num_experts_per_tok,
                        layer_idx=li,
                        n_hot=n_hot_l,
                    )
                    manifest.extra["max_perm_diff"] = max(
                        float(manifest.extra.get("max_perm_diff", 0.0)),
                        rep.max_full_logit_abs_diff,
                        rep.max_topk_logit_abs_diff,
                    )
                    manifest.extra.setdefault("router_verification", {})[str(li)] = rep.to_dict()
                    if not rep.passed:
                        raise RuntimeError(f"Layer {li}: router permutation invariance failed: {rep.to_dict()}")
                layer_wire[r_w_loc.key] = _mx_to_wire(w_gate_perm)
                if b_gate_perm is not None:
                    layer_wire[r_locs["bias"].key] = _mx_to_wire(b_gate_perm)
                del w_gate_orig, w_gate_perm, b_gate_orig, b_gate_perm

                # Include base non-expert tensors belonging to layer `li` (verbatim or requantized per trunk plan)
                layer_keys = sorted(layer_non_expert.get(li, ()))
                if trunk_targets:
                    grouped_ne: dict[str, dict[str, _TensorLocation]] = defaultdict(dict)
                    verbatim_ne: list[str] = []
                    for k in layer_keys:
                        stem, fld = _split_trunk_stem_field(k)
                        if stem in trunk_targets and fld:
                            grouped_ne[stem][fld] = locations[k]
                        else:
                            verbatim_ne.append(k)
                    for k in verbatim_ne:
                        loc = locations[k]
                        layer_wire[k] = (loc.dtype, loc.shape, _read_raw_bytes(loc, fp_cache))
                    req_overrides = manifest.extra.setdefault("trunk_requant_overrides", {})
                    req_sources = manifest.extra.setdefault("trunk_requant_sources", {})
                    for raw_stem in sorted(grouped_ne):
                        t_bits, t_gs = trunk_targets[raw_stem]
                        src_info = trunk_stem_src_map[raw_stem]
                        layer_wire.update(
                            _requantize_trunk_stem_to_wire(
                                raw_stem,
                                grouped_ne[raw_stem],
                                src_info,
                                target_bits=t_bits,
                                target_group_size=t_gs,
                                scale_dtype=scale_dtype,
                                fp_cache=fp_cache,
                            )
                        )
                        req_overrides[raw_stem] = {
                            "group_size": int(t_gs),
                            "bits": int(t_bits),
                            "mode": "affine",
                        }
                        req_sources[raw_stem] = (
                            f"q{src_info['bits']}" if src_info["is_quantized"] else "bf16"
                        )
                else:
                    for k in layer_keys:
                        loc = locations[k]
                        layer_wire[k] = (loc.dtype, loc.shape, _read_raw_bytes(loc, fp_cache))

                sname = f"layer_{li:02d}.safetensors"
                fbytes, sha = write_safetensors_raw_atomic(odir / sname, layer_wire, metadata=out_meta)
                payload_bytes = sum(len(v[2]) for v in layer_wire.values())
                manifest.completed_layers[li] = PackShardRecord(
                    shard_file=sname,
                    byte_size=fbytes,
                    sha256=sha,
                    tensor_keys=sorted(layer_wire.keys()),
                    tensor_payload_bytes=payload_bytes,
                )
                if hot_exact_layer:
                    manifest.extra["hot_preserved_bit_exact_layers"] = (
                        int(manifest.extra.get("hot_preserved_bit_exact_layers", 0)) + 1
                    )
                if eff_hot_from_base and base_is_quantized and not hot_exact_layer and n_hot_l > 0:
                    manifest.extra["hot_cascaded_experts"] = (
                        int(manifest.extra.get("hot_cascaded_experts", 0)) + n_hot_l
                    )
                if e_cold_l > 0:
                    manifest.extra["cold_xort_experts"] = (
                        int(manifest.extra.get("cold_xort_experts", 0)) + e_cold_l
                    )
                for pnm in ("gate_up_proj", "down_proj"):
                    partial_meta.pop(f"{li}:{pnm}", None)
                save_pack_manifest_atomic(odir, manifest)
                for pnm in ("gate_up_proj", "down_proj"):
                    _partial_path(li, pnm).unlink(missing_ok=True)
                layers_packed_this_run.append(li)
                del layer_wire
                mx.clear_cache()

            # 1. Write bounded non-layer aux pass-through shards from `source_dir`
            aux_requant_stems: dict[str, dict[str, _TensorLocation]] = defaultdict(dict)
            aux_passthrough: list[str] = []
            for k in aux_keys:
                stem, fld = _split_trunk_stem_field(k)
                if trunk_targets and stem in trunk_targets and fld:
                    aux_requant_stems[stem][fld] = locations[k]
                else:
                    aux_passthrough.append(k)
            ordered_aux = sorted(
                aux_passthrough,
                key=lambda k: (str(locations[k].shard), locations[k].data_start, k),
            )
            aux_groups: list[list[str]] = []
            cur_g: list[str] = []
            cur_b = 0
            for k in ordered_aux:
                kb = int(locations[k].nbytes)
                if cur_g and (cur_b + kb) > max_shard_bytes:
                    aux_groups.append(cur_g)
                    cur_g = []
                    cur_b = 0
                cur_g.append(k)
                cur_b += kb
            if cur_g:
                aux_groups.append(cur_g)
            for idx, keys_g in enumerate(aux_groups):
                aux_id = f"aux_{idx:03d}"
                if aux_id in manifest.completed_aux:
                    continue
                aux_wire = {
                    k: (locations[k].dtype, locations[k].shape, _read_raw_bytes(locations[k], fp_cache))
                    for k in keys_g
                }
                sname = f"{aux_id}.safetensors"
                fbytes, sha = write_safetensors_raw_atomic(odir / sname, aux_wire, metadata=out_meta)
                manifest.completed_aux[aux_id] = PackShardRecord(
                    shard_file=sname,
                    byte_size=fbytes,
                    sha256=sha,
                    tensor_keys=sorted(aux_wire.keys()),
                    tensor_payload_bytes=sum(len(v[2]) for v in aux_wire.values()),
                )
                save_pack_manifest_atomic(odir, manifest)
                del aux_wire

            if aux_requant_stems and "aux_trunk_requant" not in manifest.completed_aux:
                tr_wire: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
                req_overrides = manifest.extra.setdefault("trunk_requant_overrides", {})
                req_sources = manifest.extra.setdefault("trunk_requant_sources", {})
                for raw_stem in sorted(aux_requant_stems):
                    t_bits, t_gs = trunk_targets[raw_stem]
                    src_info = trunk_stem_src_map[raw_stem]
                    tr_wire.update(
                        _requantize_trunk_stem_to_wire(
                            raw_stem,
                            aux_requant_stems[raw_stem],
                            src_info,
                            target_bits=t_bits,
                            target_group_size=t_gs,
                            scale_dtype=scale_dtype,
                            fp_cache=fp_cache,
                        )
                    )
                    req_overrides[raw_stem] = {
                        "group_size": int(t_gs),
                        "bits": int(t_bits),
                        "mode": "affine",
                    }
                    req_sources[raw_stem] = (
                        f"q{src_info['bits']}" if src_info["is_quantized"] else "bf16"
                    )
                sname = "aux_trunk_requant.safetensors"
                fbytes, sha = write_safetensors_raw_atomic(odir / sname, tr_wire, metadata=out_meta)
                manifest.completed_aux["aux_trunk_requant"] = PackShardRecord(
                    shard_file=sname,
                    byte_size=fbytes,
                    sha256=sha,
                    tensor_keys=sorted(tr_wire.keys()),
                    tensor_payload_bytes=sum(len(v[2]) for v in tr_wire.values()),
                )
                save_pack_manifest_atomic(odir, manifest)
                del tr_wire
                mx.clear_cache()

            # 1b. Local dense or Q8_g64 `lm_head` -> atomic bit-woven `hi4`/`lo4`
            if bitwoven_lm_head and not stream_bitwoven_lm and not _has_completed_bitwoven_lm_head():
                wl = local_lm_locs["weight"]
                if "scales" in local_lm_locs:
                    sl = local_lm_locs["scales"]
                    bl = local_lm_locs["biases"]
                    hi_rec, lo_rec = _pack_local_q8_lm_head_bitwoven(
                        wl, sl, bl, fp_cache, odir=odir, chunk_rows=bitwoven_chunk_rows
                    )
                    lm_scale_kind = str(sl.dtype)
                else:
                    hi_rec, lo_rec = _pack_streamed_bf16_lm_head_bitwoven(
                        fp_cache[wl.shard],
                        data_base=0,
                        b0=wl.data_start,
                        dtype=wl.dtype,
                        shape=wl.shape,
                        odir=odir,
                        chunk_rows=bitwoven_chunk_rows,
                    )
                    lm_scale_kind = str(wl.dtype)
                manifest.completed_aux["aux_lm_head_hi4"] = hi_rec
                manifest.completed_aux["aux_lm_head_lo4"] = lo_rec
                manifest.extra["bitwoven_lm_head_info"] = {
                    "vocab_size": int(wl.shape[0]),
                    "hidden_size": int(h_dim),
                    "scale_kind": lm_scale_kind,
                }
                save_pack_manifest_atomic(odir, manifest)

            # 2. Layers requiring NO BF16 source (all hot verbatim from base)
            layers_needing_bf16: set[int] = set()
            if has_bf16_source:
                for li in range(l_cnt):
                    n_hot_l = n_hot_list[li]
                    needs_cold = n_hot_l < e_cnt
                    needs_hot = n_hot_l > 0 and not eff_hot_from_base
                    if needs_cold or needs_hot:
                        layers_needing_bf16.add(li)
                    elif li not in manifest.completed_layers:
                        _finalize_layer(li, {})

            # 3. Stream BF16 shards (Modes A & B) or encode local `source_dir` (Mode C)
            if has_bf16_source and (layers_needing_bf16 or stream_bf16_lm_head):
                streamer: DirectHttpShardStreamer | None = None
                bf16_dir: Path | None = None
                if stream_hf_shards:
                    streamer = stack.enter_context(
                        DirectHttpShardStreamer(
                            repo_id=None if (bf16_base_url or bf16_url_map) else str(bf16_expert_source),
                            revision=bf16_revision,
                            base_url=bf16_base_url,
                            url_map=bf16_url_map,
                            token=hf_token,
                            temp_parent=temp_parent,
                        )
                    )
                    try:
                        idx_obj = streamer.fetch_json("model.safetensors.index.json")
                        remote_weight_map = {str(k): str(v) for k, v in idx_obj["weight_map"].items()}
                    except urllib.error.HTTPError as exc:
                        if exc.code != 404:
                            raise
                        remote_weight_map = {}
                else:
                    assert bf16_expert_source is not None
                    bf16_dir = Path(bf16_expert_source).expanduser().resolve()
                    bf16_locs, _ = _scan_checkpoint_tensors(bf16_dir)
                    remote_weight_map = {k: loc.shard.name for k, loc in bf16_locs.items()}

                needed_shards: dict[str, list[tuple[str, int, str, str]]] = defaultdict(list)
                if remote_weight_map:
                    matched_exp: dict[tuple[int, str], str] = {}
                    matched_lm: str | None = None
                    for rk, sname in sorted(remote_weight_map.items()):
                        if _is_mtp_or_vision_key(rk):
                            continue
                        em = _OMX_BF16_EXPERT_KEY_RE.fullmatch(rk)
                        if em is not None:
                            li = int(em.group("layer"))
                            proj = em.group("proj")
                            if li in layers_needing_bf16:
                                if (li, proj) in matched_exp:
                                    raise ValueError(
                                        f"Duplicate BF16 expert tensor for layer {li} {proj}: "
                                        f"{matched_exp[(li, proj)]!r} vs {rk!r}"
                                    )
                                matched_exp[(li, proj)] = rk
                                needed_shards[sname].append(("expert", li, proj, rk))
                            continue
                        if stream_bf16_lm_head and _OMX_BF16_LM_HEAD_KEY_RE.fullmatch(rk):
                            if matched_lm is not None:
                                raise ValueError(f"Duplicate BF16 lm_head.weight: {matched_lm!r} vs {rk!r}")
                            matched_lm = rk
                            needed_shards[sname].append(("lm_head", -1, "lm_head", rk))
                    for li in sorted(layers_needing_bf16):
                        for proj in ("gate_up_proj", "down_proj"):
                            if (li, proj) not in matched_exp:
                                raise ValueError(
                                    f"Missing BF16 expert tensor for layer {li} {proj} in {source_repo_id!r}"
                                )
                    if stream_bf16_lm_head and matched_lm is None:
                        raise ValueError(f"Missing BF16 lm_head.weight in {source_repo_id!r}")
                else:
                    # Single-shard fallback (`model.safetensors`) when no remote index exists
                    needed_shards["model.safetensors"].append(("discover_single", -1, "", ""))

                for shard_name in sorted(needed_shards):
                    items = needed_shards[shard_name]
                    pending_items: list[tuple[str, int, str, str]] = []
                    for kind, li, proj, rk in items:
                        if kind == "expert":
                            if li not in manifest.completed_layers and not _has_valid_partial(li, proj):
                                pending_items.append((kind, li, proj, rk))
                        elif kind == "lm_head":
                            if not _has_completed_streamed_lm_head():
                                pending_items.append((kind, li, proj, rk))
                        elif kind == "discover_single":
                            if any(l_i not in manifest.completed_layers for l_i in layers_needing_bf16) or (
                                stream_bf16_lm_head and not _has_completed_streamed_lm_head()
                            ):
                                pending_items.append((kind, li, proj, rk))
                    if not pending_items:
                        continue

                    shard_ctx = (
                        streamer.stream_shard(shard_name)
                        if streamer is not None
                        else nullcontext(bf16_dir / shard_name)  # type: ignore[operator]
                    )
                    with shard_ctx as local_shard:
                        hdr, data_base = _read_safetensors_header(local_shard)
                        if pending_items[0][0] == "discover_single":
                            pending_items = []
                            for rk in sorted(hdr):
                                if rk == "__metadata__" or _is_mtp_or_vision_key(rk):
                                    continue
                                em = _OMX_BF16_EXPERT_KEY_RE.fullmatch(rk)
                                if em is not None:
                                    li = int(em.group("layer"))
                                    proj = em.group("proj")
                                    if li in layers_needing_bf16 and li not in manifest.completed_layers:
                                        pending_items.append(("expert", li, proj, rk))
                                elif stream_bf16_lm_head and _OMX_BF16_LM_HEAD_KEY_RE.fullmatch(rk):
                                    if not _has_completed_streamed_lm_head():
                                        pending_items.append(("lm_head", -1, "lm_head", rk))

                        in_mem: dict[int, dict[str, dict[str, tuple[str, tuple[int, ...], bytes]]]] = defaultdict(dict)
                        with local_shard.open("rb") as sfp:
                            for kind, li, proj, rk in pending_items:
                                if rk not in hdr:
                                    raise ValueError(f"Tensor {rk!r} missing from shard {shard_name!r}")
                                info = hdr[rk]
                                dt = str(info["dtype"])
                                shape = tuple(int(d) for d in info["shape"])
                                b0, b1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                                if kind == "lm_head":
                                    if bitwoven_lm_head:
                                        if len(shape) != 2 or int(shape[1]) != h_dim:
                                            raise ValueError(
                                                f"Streamed BF16 lm_head {rk!r} shape {shape} != [V, {h_dim}]"
                                            )
                                        if int(shape[0]) != int(config.vocab_size):
                                            raise ValueError(
                                                f"Streamed BF16 lm_head {rk!r} vocab={shape[0]} != "
                                                f"config.vocab_size={config.vocab_size}"
                                            )
                                        if dt in _FLOAT_DTYPES and (b1 - b0) != int(shape[0]) * int(shape[1]) * _DTYPE_ITEMSIZE[dt]:
                                            raise ValueError(
                                                f"Streamed BF16 lm_head {rk!r} byte span {b1 - b0} != "
                                                f"expected {int(shape[0]) * int(shape[1]) * _DTYPE_ITEMSIZE[dt]}"
                                            )
                                        hi_rec, lo_rec = _pack_streamed_bf16_lm_head_bitwoven(
                                            sfp,
                                            data_base=data_base,
                                            b0=b0,
                                            dtype=dt,
                                            shape=shape,
                                            odir=odir,
                                            chunk_rows=bitwoven_chunk_rows,
                                        )
                                        manifest.completed_aux["aux_lm_head_hi4"] = hi_rec
                                        manifest.completed_aux["aux_lm_head_lo4"] = lo_rec
                                        manifest.extra["bitwoven_lm_head_info"] = {
                                            "vocab_size": int(shape[0]),
                                            "hidden_size": int(shape[1]),
                                            "scale_kind": str(dt),
                                        }
                                        save_pack_manifest_atomic(odir, manifest)
                                        continue
                                    sfp.seek(data_base + b0)
                                    raw_lm = sfp.read(b1 - b0)
                                    lm_wire = {lm_head_out_key: (dt, shape, raw_lm)}
                                    fb, sha = write_safetensors_raw_atomic(
                                        odir / "aux_lm_head.safetensors", lm_wire, metadata=out_meta
                                    )
                                    manifest.completed_aux["aux_lm_head"] = PackShardRecord(
                                        shard_file="aux_lm_head.safetensors",
                                        byte_size=fb,
                                        sha256=sha,
                                        tensor_keys=[lm_head_out_key],
                                        tensor_payload_bytes=len(raw_lm),
                                    )
                                    save_pack_manifest_atomic(odir, manifest)
                                    del raw_lm, lm_wire
                                    continue

                                exp_shape = (e_cnt, 2 * i_dim, h_dim) if proj == "gate_up_proj" else (e_cnt, h_dim, i_dim)
                                if shape != exp_shape:
                                    raise ValueError(
                                        f"BF16 tensor {rk!r} shape {shape} != expected {exp_shape} (no transpose/deinterleave)"
                                    )
                                if dt not in _FLOAT_DTYPES:
                                    raise ValueError(f"BF16 tensor {rk!r} expected float dtype, got {dt!r}")
                                perm_l = new_to_old[li]
                                n_hot_l = int(n_hot_list[li])
                                prefix = prefixes.get(li, "")
                                proj_pfx = f"{prefix}layers.{li}.mlp.switch_mlp.{proj}"
                                enc = _encode_omx_proj_from_reader(
                                    lambda ids, _b0=b0, _dt=dt, _sh=shape: _read_expert_slice_f32(
                                        sfp, data_base=data_base, b0=_b0, dtype=_dt, shape=_sh, expert_ids=ids
                                    ),
                                    proj_prefix=proj_pfx,
                                    n_dim=exp_shape[1],
                                    k_dim=exp_shape[2],
                                    hot_ids=perm_l[:n_hot_l],
                                    cold_ids=perm_l[n_hot_l:],
                                    encode_hot=(not eff_hot_from_base),
                                    hot_format=hfmt,
                                    xort_L=xort_L,
                                    n_alpha=n_alpha,
                                    expert_chunk=expert_chunk,
                                    scale_dtype=scale_dtype,
                                )
                                in_mem[li][proj] = enc
                                mx.clear_cache()

                        # Finalize any layer with both projections ready; stage half-layers to `.partial/`
                        # BEFORE unlinking the `local_shard` so 2 BF16 shards are never on disk simultaneously!
                        for li in sorted(list(in_mem)):
                            projs_now = in_mem.pop(li)
                            combined: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
                            for pnm in ("gate_up_proj", "down_proj"):
                                if pnm in projs_now:
                                    combined.update(projs_now[pnm])
                                elif _has_valid_partial(li, pnm):
                                    combined.update(_load_partial_wire(li, pnm))
                            have_both = all(
                                (pnm in projs_now or _has_valid_partial(li, pnm))
                                for pnm in ("gate_up_proj", "down_proj")
                            )
                            if have_both:
                                _finalize_layer(li, combined)
                            else:
                                for pnm, p_wire in projs_now.items():
                                    pp = _partial_path(li, pnm)
                                    fb, sha = write_safetensors_raw_atomic(pp, p_wire, metadata=out_meta)
                                    partial_meta[f"{li}:{pnm}"] = {
                                        "shard_file": pp.name,
                                        "byte_size": fb,
                                        "sha256": sha,
                                    }
                                    save_pack_manifest_atomic(odir, manifest)
                            del projs_now, combined

                    bf16_shards_streamed_this_run += 1
                    manifest.extra["bf16_shards_streamed"] = (
                        int(manifest.extra.get("bf16_shards_streamed", 0)) + 1
                    )
                    save_pack_manifest_atomic(odir, manifest)

                if streamer is not None:
                    streamed_down = int(streamer.total_bytes_downloaded)
                    streamed_unlinked = int(streamer.total_bytes_unlinked)

                # Edge case: resume where both `.partial/` halves of a layer already existed on disk
                for li in sorted(layers_needing_bf16):
                    if li not in manifest.completed_layers:
                        if _has_valid_partial(li, "gate_up_proj") and _has_valid_partial(li, "down_proj"):
                            comb = _load_partial_wire(li, "gate_up_proj")
                            comb.update(_load_partial_wire(li, "down_proj"))
                            _finalize_layer(li, comb)
                            del comb
            elif not has_bf16_source:
                # Mode C (local dense BF16) or explicit `allow_lossy_cold_repack=True`
                for li in range(l_cnt):
                    if li in manifest.completed_layers:
                        continue
                    gu_src, dn_src = _load_layer_experts(config, li, moe_by_layer[li], fp_cache)
                    perm_l = new_to_old[li]
                    n_hot_l = int(n_hot_list[li])
                    prefix = prefixes.get(li, "")
                    sw_prefix = f"{prefix}layers.{li}.mlp.switch_mlp."
                    enc_all: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
                    for pname, src_d, nd, kd in (
                        ("gate_up_proj", gu_src, 2 * i_dim, h_dim),
                        ("down_proj", dn_src, h_dim, i_dim),
                    ):
                        if n_hot_l < e_cnt:
                            def _read_local(ids: np.ndarray, _sd: Mapping[str, Any] = src_d) -> np.ndarray:
                                idx_m = mx.array(ids.astype(np.int32), dtype=mx.int32)
                                wb = _dequantize_subset_bf16(_sd, idx_m)
                                mx.eval(wb)  # guard: allow-eval
                                return _mx_float_to_np_f32(wb, wire_dtype="BF16")

                            enc_all.update(
                                _encode_omx_proj_from_reader(
                                    _read_local,
                                    proj_prefix=f"{sw_prefix}{pname}",
                                    n_dim=nd,
                                    k_dim=kd,
                                    hot_ids=np.empty((0,), dtype=np.int32),
                                    cold_ids=perm_l[n_hot_l:],
                                    encode_hot=False,
                                    hot_format=hfmt,
                                    xort_L=xort_L,
                                    n_alpha=n_alpha,
                                    expert_chunk=expert_chunk,
                                    scale_dtype=scale_dtype,
                                )
                            )
                    del gu_src, dn_src
                    _finalize_layer(li, enc_all)
                    del enc_all
    finally:
        mx.set_default_device(prev_dev)
        gc.collect()
        mx.clear_cache()

    if partial_dir.is_dir():
        try:
            partial_dir.rmdir()
        except OSError:
            pass

    if len(manifest.completed_layers) != l_cnt:
        missing_l = sorted(set(range(l_cnt)) - set(manifest.completed_layers))
        raise RuntimeError(f"Incomplete oMX pack: missing layers {missing_l}")
    if stream_bf16_lm_head and has_bf16_source and not _has_completed_streamed_lm_head():
        raise RuntimeError(
            f"Incomplete oMX pack: missing streamed BF16 lm_head from {source_repo_id!r}"
        )
    if bitwoven_lm_head and not _has_completed_bitwoven_lm_head():
        raise RuntimeError(
            "Incomplete oMX pack: missing bit-woven lm_head_{hi4,lo4}.safetensors"
        )

    # Finalize index, auxiliary files, expert_permutation.json, config.json, pack_manifest.json
    weight_map_out: dict[str, str] = {}
    output_shards: list[str] = []
    output_total_bytes = 0
    for aux_k in sorted(manifest.completed_aux):
        rec = manifest.completed_aux[aux_k]
        output_shards.append(rec.shard_file)
        output_total_bytes += int(rec.tensor_payload_bytes)
        if aux_k in _BITWOVEN_AUX_KEYS:
            continue
        for tk in rec.tensor_keys:
            weight_map_out[tk] = rec.shard_file
    for li in range(l_cnt):
        rec = manifest.completed_layers[li]
        output_shards.append(rec.shard_file)
        output_total_bytes += int(rec.tensor_payload_bytes)
        for tk in rec.tensor_keys:
            weight_map_out[tk] = rec.shard_file
    write_safetensors_index(odir, weight_map_out, total_bytes=output_total_bytes)

    _copy_auxiliary_files(sdir, odir)

    hot_exact_layers = int(manifest.extra.get("hot_preserved_bit_exact_layers", 0))
    hot_cascaded = int(manifest.extra.get("hot_cascaded_experts", 0))
    cold_xort_experts = int(manifest.extra.get("cold_xort_experts", 0))
    total_bf16_streamed = int(manifest.extra.get("bf16_shards_streamed", bf16_shards_streamed_this_run))
    lossy_transitions: list[str] = []
    if hot_cascaded > 0:
        lossy_transitions.append(f"base_quantized->{hfmt}")
    if (not has_bf16_source) and base_is_quantized and cold_xort_experts > 0:
        lossy_transitions.append("base_quantized->xort_g128_v1")

    if has_bf16_source:
        src_exp_fmt = "hybrid_base_q4_bf16_stream" if base_is_bit_exact_q4_g64 else (
            "hybrid_base_quantized_bf16_stream" if base_is_quantized else "hybrid_base_bf16_stream"
        )
    else:
        src_exp_fmt = "local_quantized" if base_is_quantized else "local_bf16"

    if not any_hot:
        hot_src_label = "none"
    elif eff_hot_from_base:
        if hot_exact_layers == sum(1 for v in n_hot_list if v > 0) and base_is_bit_exact_q4_g64:
            hot_src_label = "base_bit_exact_q4_g64"
        elif base_is_quantized:
            hot_src_label = "base_lossy_repack"
        else:
            hot_src_label = "local_bf16"
    else:
        hot_src_label = "bf16_stream" if stream_hf_shards else "local_bf16"

    if not any_cold:
        cold_src_label = "none"
    elif has_bf16_source:
        cold_src_label = "bf16_stream" if stream_hf_shards else "local_bf16"
    elif base_is_quantized:
        cold_src_label = "base_lossy_repack"
    else:
        cold_src_label = "local_bf16"

    trunk_overrides_raw = manifest.extra.get("trunk_requant_overrides") or {}
    trunk_overrides: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in trunk_overrides_raw.items()
    }
    trunk_sources_raw = manifest.extra.get("trunk_requant_sources") or {}
    trunk_requantized_stems = len(trunk_overrides)
    if trunk_requantized_stems == 0:
        trunk_source_label = "verbatim"
    elif any(str(v).startswith("q") for v in trunk_sources_raw.values()):
        trunk_source_label = "base_q8_requant"
    else:
        trunk_source_label = "base_bf16"

    cascaded_meta: dict[str, Any] = {
        "source_expert_format": src_exp_fmt,
        "hot_source": hot_src_label,
        "cold_source": cold_src_label,
        "bf16_expert_source": str(bf16_expert_source) if bf16_expert_source is not None else None,
        "bf16_revision": bf16_revision if has_bf16_source else None,
        "bf16_shards_streamed": total_bf16_streamed,
        "hot_preserved_bit_exact_layers": hot_exact_layers,
        "hot_cascaded_experts": hot_cascaded,
        "cold_xort_experts": cold_xort_experts,
        "lossy_transitions": lossy_transitions,
        "trunk_source": trunk_source_label,
        "trunk_requantized_stems": int(trunk_requantized_stems),
        "trunk_pinned_stems": int(trunk_pinned_stems),
        "trunk_bytes": trunk_bytes,
    }
    if trunk_source_label == "base_q8_requant":
        cascaded_meta["trunk_q8_to_q4_note"] = "E8/E4 ~ 2e-3 (48 dB -> 21 dB)"
    if is_16gb_residency_pack:
        cascaded_meta["fp32_router_required"] = True

    router_verif_map = manifest.extra.get("router_verification") or {}
    router_verif_list = [router_verif_map[str(li)] for li in range(l_cnt) if str(li) in router_verif_map]
    max_perm_diff = float(manifest.extra.get("max_perm_diff", 0.0))
    all_verified = bool(router_verif_list) and len(router_verif_list) == l_cnt and all(
        bool(r.get("passed")) for r in router_verif_list
    )

    final_lock_telemetry = lock_info.finalize() if lock_info is not None else None
    perm_doc: dict[str, Any] = {
        "format": "omx_xort_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "num_layers": l_cnt,
        "num_experts": e_cnt,
        "hot_format": hfmt,
        "xort_L": int(xort_L),
        "n_hot_per_layer": n_hot_list,
        "new_to_old": new_to_old_list,
        "old_to_new": old_to_new_list,
        "perm_sha256": perm_sha256,
        "calibration_source": cal_source,
        "cascaded_repack": cascaded_meta,
        "router_verification": router_verif_list,
    }
    if final_lock_telemetry is not None:
        perm_doc["lock_telemetry"] = final_lock_telemetry
    _write_json_atomic(saved_perm_path, perm_doc)

    # Clean stale quantization overrides for replaced switch_mlp (and streamed lm_head)
    out_cfg = json.loads(cfg_bytes.decode("utf-8"))
    omx_replaced_suffixes = (
        ".mlp.switch_mlp.gate_proj",
        ".mlp.switch_mlp.up_proj",
        ".mlp.switch_mlp.gate_up_proj",
        ".mlp.switch_mlp.down_proj",
        ".mlp.experts.gate_proj",
        ".mlp.experts.up_proj",
        ".mlp.experts.gate_up_proj",
        ".mlp.experts.down_proj",
    )
    for tbl_root in (out_cfg, out_cfg.get("text_config")):
        if isinstance(tbl_root, dict):
            _clean_config_quantization_overrides(tbl_root, l_cnt)
            for qk in ("quantization", "quantization_config"):
                qtbl = tbl_root.get(qk)
                if not isinstance(qtbl, dict):
                    continue
                for key_k in list(qtbl):
                    if any(key_k.endswith(s) or key_k.endswith(s + ".weight") for s in omx_replaced_suffixes):
                        lm = _OMX_LAYER_KEY_RE.match(key_k)
                        if lm is not None and 0 <= int(lm.group("layer")) < l_cnt:
                            qtbl.pop(key_k, None)
                            continue
                    if (stream_bf16_lm_head and has_bf16_source) or bitwoven_lm_head:
                        ck = _canonical_omx_key(key_k)
                        if ck in ("lm_head", "lm_head.weight"):
                            qtbl.pop(key_k, None)
            tbl_root.pop("mixed_bit_experts", None)
    if trunk_overrides:
        # Only update already-present quantization dicts; never synthesize an empty
        # `text_config["quantization"]` because `Qwen4Config.from_dict` shallow-merges
        # `{**raw, **text_config}` and would shadow top-level quantization overrides.
        tc_cfg = out_cfg.get("text_config") if isinstance(out_cfg.get("text_config"), dict) else None
        q_targets: list[dict[str, Any]] = []
        for tbl_root in (out_cfg, tc_cfg):
            if tbl_root is None:
                continue
            for qk in ("quantization", "quantization_config"):
                if isinstance(tbl_root.get(qk), dict):
                    q_targets.append(tbl_root[qk])
        has_quant_dict = isinstance(out_cfg.get("quantization"), dict) or (
            tc_cfg is not None and isinstance(tc_cfg.get("quantization"), dict)
        )
        if not has_quant_dict:
            out_cfg["quantization"] = {}
            q_targets.append(out_cfg["quantization"])
        for qtbl in q_targets:
            for raw_stem, ov in sorted(trunk_overrides.items()):
                canon_stem = _canonical_omx_key(raw_stem)
                for existing_k in list(qtbl):
                    if _canonical_omx_key(existing_k) in (canon_stem, f"{canon_stem}.weight"):
                        qtbl.pop(existing_k, None)
                qtbl[raw_stem] = dict(ov)
    omx_meta: dict[str, Any] = {
        "format": "omx_xort_v1",
        "xort_L": int(xort_L),
        "hot_format": hfmt,
        "gu_layout": "split",
        "act": "swiglu",
        "n_hot_per_layer": n_hot_list,
        "expert_permutation_file": saved_perm_path.name,
        "cascaded_repack": cascaded_meta,
    }
    if is_16gb_residency_pack:
        omx_meta["recommended_runtime"] = {
            "fp32_router": True,
            "kv_mode": "q4_quarot",
            "gdn_state_mode": "int8_ef4",
        }
    out_cfg["omx_xort"] = omx_meta
    if isinstance(out_cfg.get("text_config"), dict):
        out_cfg["text_config"]["omx_xort"] = omx_meta
    if bitwoven_lm_head:
        bw_info = manifest.extra.get("bitwoven_lm_head_info") or {}
        if not bw_info:
            hi_hdr, _ = _read_safetensors_header(odir / "lm_head_hi4.safetensors")
            lo_hdr, _ = _read_safetensors_header(odir / "lm_head_lo4.safetensors")
            bw_info = {
                "vocab_size": int(hi_hdr["lm_head.w_hi4"]["shape"][0]),
                "hidden_size": int(hi_hdr["lm_head.w_hi4"]["shape"][1]) * 8,
                "scale_kind": str(lo_hdr["lm_head.scales"]["dtype"]),
            }
        bw_cfg: dict[str, Any] = {
            "hi4_file": "lm_head_hi4.safetensors",
            "lo4_file": "lm_head_lo4.safetensors",
            "hi4_resident": bool(bitwoven_hi4_resident),
            "lo4_resident": False,
            "vocab_size": int(bw_info["vocab_size"]),
            "hidden_size": int(bw_info["hidden_size"]),
            "group_size": 64,
            "scale_dtype": str(bw_info["scale_kind"]),
            "source": "bf16_stream" if stream_bitwoven_lm else "local_base",
        }
        out_cfg["bitwoven_lm_head"] = bw_cfg
        out_cfg["cold_head_resident"] = False
        if isinstance(out_cfg.get("text_config"), dict):
            out_cfg["text_config"]["bitwoven_lm_head"] = dict(bw_cfg)
            out_cfg["text_config"]["cold_head_resident"] = False
    if mmap_embeddings_default:
        out_cfg["mmap_embeddings"] = True
        if isinstance(out_cfg.get("text_config"), dict):
            out_cfg["text_config"]["mmap_embeddings"] = True
    _write_json_atomic(odir / "config.json", out_cfg)

    manifest.finalized = True
    save_pack_manifest_atomic(odir, manifest)

    return PackOmxReport(
        source_dir=str(sdir),
        output_dir=str(odir),
        bf16_expert_source=str(bf16_expert_source) if bf16_expert_source is not None else None,
        hot_format=hfmt,
        xort_L=int(xort_L),
        num_layers=l_cnt,
        num_experts=e_cnt,
        n_hot_per_layer=n_hot_list,
        hot_from_base=bool(eff_hot_from_base),
        stream_bf16_lm_head=bool(stream_bf16_lm_head),
        strip_vision=bool(strip_vision),
        strip_mtp=bool(strip_mtp),
        strip_ple=bool(strip_ple),
        output_shards=output_shards,
        output_total_bytes=output_total_bytes,
        source_total_bytes=source_total_bytes,
        layers_packed_this_run=layers_packed_this_run,
        layers_resumed=layers_resumed,
        bf16_shards_streamed=total_bf16_streamed,
        streamed_bytes_downloaded=streamed_down,
        streamed_bytes_unlinked=streamed_unlinked,
        permutation_max_abs_diff=max_perm_diff,
        all_routers_verified_exact=all_verified,
        calibration_source=cal_source,
        manifest_path=str(saved_perm_path),
        cascaded_repack=cascaded_meta,
        lock_telemetry=final_lock_telemetry,
        bitwoven_lm_head=bool(bitwoven_lm_head),
        mmap_embeddings_default=bool(mmap_embeddings_default),
        trunk_requantized_stems=int(trunk_requantized_stems),
        trunk_pinned_stems=int(trunk_pinned_stems),
        trunk_bytes=trunk_bytes,
    )


__all__ = [
    "DEFAULT_FACTUAL_FLOOR_LAYERS",
    "DEFAULT_GROUP_SIZE",
    "DEFAULT_MAX_SHARD_BYTES",
    "DEFAULT_MULTIDOMAIN_CALIBRATION_PROMPTS",
    "DEFAULT_PI_GAMMA",
    "DEFAULT_RTAQ_RESERVE_FRAC",
    "DEFAULT_TARGET_AVG_BITS",
    "MixedBitCalibration",
    "PackMixedReport",
    "PackOmxReport",
    "PermutationVerificationReport",
    "calibrate_qwen4_mixed_bit",
    "compute_expert_distortion_from_shards",
    "pack_mixed_bit_checkpoint",
    "pack_omx_xort_checkpoint",
    "verify_permutation_invariance",
]
