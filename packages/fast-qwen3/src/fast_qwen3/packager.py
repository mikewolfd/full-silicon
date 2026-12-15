"""Mixed-bit RTN checkpoint packager for Qwen3.5 / Qwen3.6 consuming `fast-hutchinson-kkt` JSON (`fs-3mre`).

Applies per-layer MLP bit allocations produced by `fast-hutchinson-kkt` (`fs-2994`) via
round-to-nearest (RTN) affine packing, defaulting to `bfloat16` scales for `bits <= 4`
BF16-activation linears (reserving `float16` scales for `bits >= 6` embedding/PLE tables
or explicit opt-in with safe `max(|W|) <= 32768.0` BF16 fallback).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
from typing import Any
import warnings

import mlx.core as mx
import numpy as np

from fast_shared.bench import optional_locked_swap_window
from fast_shared.mixed_bit_calibrator import solve_hutchinson_kkt_allocation

DEFAULT_GROUP_SIZE: int = 64
FP16_SCALE_MAX_ABS: float = 32768.0
DEFAULT_GPTQ_DAMP_RATIO: float = 0.20  # synced with fast_shared.gptq_mlx_packer (fs-s7j4)
_MLP_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")


@dataclass(frozen=True)
class Qwen3KktPackReport:
    source_dir: str
    output_dir: str
    layers_4b: tuple[int, ...]
    layers_3b: tuple[int, ...]
    group_size: int
    scale_dtype: str
    tensors_requantized: int
    tensors_copied: int
    quant_method: str = "rtn"
    lock_telemetry: dict[str, Any] | None = None
    tensors_preserved_verbatim: int = 0
    cascaded_repack: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source_dir": self.source_dir,
            "output_dir": self.output_dir,
            "quant_method": self.quant_method,
            "layers_4b": list(self.layers_4b),
            "layers_3b": list(self.layers_3b),
            "group_size": self.group_size,
            "scale_dtype": self.scale_dtype,
            "tensors_requantized": self.tensors_requantized,
            "tensors_copied": self.tensors_copied,
            "tensors_preserved_verbatim": self.tensors_preserved_verbatim,
        }
        if self.lock_telemetry is not None:
            out["lock_telemetry"] = dict(self.lock_telemetry)
        if self.cascaded_repack is not None:
            out["cascaded_repack"] = dict(self.cascaded_repack)
        return out


def load_hutchinson_kkt_allocation(
    kkt_json_path: str | Path,
    *,
    target_bpw: float | None = None,
) -> tuple[set[int], dict[str, Any]]:
    """Parse a `fast-hutchinson-kkt` JSON receipt into the set of 4-bit MLP layer indices."""
    p = Path(kkt_json_path).expanduser().resolve()
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected JSON object in {p}")
    kkt = raw.get("kkt_allocation")
    if isinstance(kkt, Mapping) and "layers_4b" in kkt and target_bpw is None:
        return {int(x) for x in kkt["layers_4b"]}, dict(kkt)
    calib = raw.get("calibration")
    if isinstance(calib, Mapping) and "lambda_mlp" in calib:
        solved = solve_hutchinson_kkt_allocation(
            np.asarray(calib["lambda_mlp"], dtype=np.float64),
            target_bpw=float(target_bpw if target_bpw is not None else 3.5),
        )
        return {int(x) for x in solved["layers_4b"]}, dict(solved)
    if "layers_4b" in raw:
        return {int(x) for x in raw["layers_4b"]}, dict(raw)
    raise ValueError(
        f"Unrecognized fast-hutchinson-kkt JSON schema in {p}: expected 'kkt_allocation.layers_4b' or 'calibration.lambda_mlp'"
    )


def _quantize_affine_safe_scale(
    w: mx.array,
    *,
    bits: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_dtype: str = "bfloat16",
) -> tuple[mx.array, mx.array, mx.array, str]:
    dt_norm = str(scale_dtype).strip().lower()
    want_fp16 = dt_norm in ("float16", "f16", "fp16") or (
        dt_norm == "auto" and int(bits) >= 6
    )
    if want_fp16:
        w_f32 = w.astype(mx.float32)  # guard: allow-fp32
        max_abs = float(mx.max(mx.abs(w_f32)).item()) if w.size > 0 else 0.0
        if np.isfinite(max_abs) and max_abs <= FP16_SCALE_MAX_ABS:
            wq, sq, bq = mx.quantize(w.astype(mx.float16), group_size=group_size, bits=int(bits), mode="affine")
            mx.eval(wq, sq, bq)  # guard: allow-eval
            return wq, sq, bq, "float16"
    wq, sq, bq = mx.quantize(w.astype(mx.bfloat16), group_size=group_size, bits=int(bits), mode="affine")
    mx.eval(wq, sq, bq)  # guard: allow-eval
    return wq, sq, bq, "bfloat16"


def pack_qwen3_hutchinson_kkt_checkpoint(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    kkt_json: str | Path,
    target_bpw: float | None = None,
    group_size: int = DEFAULT_GROUP_SIZE,
    scale_dtype: str = "bfloat16",
    gptq_damp_ratio: float | None = None,
    device: str = "cpu",
    lock_path: str | Path | None = None,
    min_free_mem_gib: float | None = None,
    free_mem_reader: Callable[[], float | None] | None = None,
) -> Qwen3KktPackReport:
    """Pack a Qwen3.5/3.6 checkpoint using per-layer 4b/3b MLP bitwidths from `fast-hutchinson-kkt` JSON.

    Uses RTN affine quantization (`quant_method="rtn"`); `gptq_damp_ratio` is accepted for CLI
    backwards compatibility only and is not applied or stamped as GPTQ metadata.
    """
    del gptq_damp_ratio
    sdir = Path(source_dir).expanduser().resolve()
    odir = Path(output_dir).expanduser().resolve()
    if sdir == odir:
        raise ValueError("output_dir must differ from source_dir")
    if not (sdir / "config.json").is_file():
        raise FileNotFoundError(f"Missing config.json in {sdir}")

    with optional_locked_swap_window(
        lock_path,
        label="fast_qwen3_pack_kkt",
        min_free_mem_gib=min_free_mem_gib,
        free_mem_reader=free_mem_reader,
    ) as lock_info:
        odir.mkdir(parents=True, exist_ok=True)
        layers_4b_set, kkt_meta = load_hutchinson_kkt_allocation(kkt_json, target_bpw=target_bpw)
        cfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
        qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
        src_bits = int(qcfg.get("bits", 4))
        src_gs = int(qcfg.get("group_size", group_size))

        prev_dev = mx.default_device()
        mx.set_default_device(mx.gpu if (device == "gpu" and mx.metal.is_available()) else mx.cpu)
        requantized = 0
        copied = 0
        preserved_verbatim = 0
        cascaded_repack_projections = 0
        cascaded_transitions: set[str] = set()
        same_group_boundaries = False
        repack_rel_rms_sum = 0.0
        seen_layers: set[int] = set()
        used_scale_dtypes: set[str] = set()
        quant_overrides: dict[str, dict[str, Any]] = {}

        def _resolve_stem_src_quant(stem_name: str, w_arr: mx.array, s_arr: mx.array) -> tuple[int, int]:
            stem_cfg = qcfg.get(stem_name)
            if isinstance(stem_cfg, Mapping) and ("bits" in stem_cfg or "group_size" in stem_cfg):
                return int(stem_cfg.get("bits", src_bits)), int(stem_cfg.get("group_size", src_gs))
            if "bits" in qcfg or "group_size" in qcfg:
                return int(src_bits), int(src_gs)
            # Infer from packed uint32 weight & scale column ratio when config lacks quantization block.
            if w_arr.ndim >= 2 and s_arr.ndim >= 2:
                w_cols = int(w_arr.shape[-1])
                s_cols = int(s_arr.shape[-1])
                for gs_cand in (int(group_size), 64, 32, 128):
                    in_f = s_cols * gs_cand
                    for b_cand in (4, 8, 3, 2, 6):
                        if (in_f * b_cand) == (w_cols * 32):
                            return b_cand, gs_cand
            return int(src_bits), int(src_gs)

        try:
            shard_paths = sorted(sdir.glob("*.safetensors"))
            if not shard_paths:
                raise FileNotFoundError(f"No .safetensors shards found in {sdir}")
            for sp in shard_paths:
                tensors: dict[str, mx.array] = mx.load(str(sp))  # type: ignore[assignment]
                out_tensors: dict[str, mx.array] = {}
                # Pre-index MLP stems & their .scales/.biases before iterating so alphabetical
                # ordering never copies/counts .biases or .scales ahead of .weight (fs-bgpy).
                mlp_stems: dict[str, tuple[int, int]] = {}
                mlp_aux_keys: set[str] = set()
                for k in tensors:
                    m = _MLP_LAYER_RE.search(k)
                    if m is not None:
                        li = int(m.group(1))
                        stem = k[: -len(".weight")]
                        mlp_stems[stem] = (li, 4 if li in layers_4b_set else 3)
                        mlp_aux_keys.add(f"{stem}.scales")
                        mlp_aux_keys.add(f"{stem}.biases")

                for k, arr in tensors.items():
                    if k in mlp_aux_keys:
                        continue
                    stem = k[: -len(".weight")] if k.endswith(".weight") else ""
                    if stem not in mlp_stems:
                        out_tensors[k] = arr
                        copied += 1
                        continue
                    li, target_bits = mlp_stems[stem]
                    seen_layers.add(li)
                    s_key = f"{stem}.scales"
                    b_key = f"{stem}.biases"
                    if s_key in tensors:
                        s_arr = tensors[s_key]
                        layer_src_bits, layer_src_gs = _resolve_stem_src_quant(stem, arr, s_arr)
                        if target_bits == layer_src_bits and int(group_size) == layer_src_gs:
                            # Bit-exact verbatim copy: zero double-quantization, zero code flips,
                            # zero scale drift (fs-bgpy / Paper 10 Thm 7(i)).
                            out_tensors[k] = arr
                            out_tensors[s_key] = s_arr
                            copied += 2
                            if b_key in tensors:
                                out_tensors[b_key] = tensors[b_key]
                                copied += 1
                            used_scale_dtypes.add("float16" if s_arr.dtype == mx.float16 else "bfloat16")
                            quant_overrides[stem] = {"group_size": int(layer_src_gs), "bits": int(target_bits)}
                            preserved_verbatim += 1
                            continue
                        w_dense = mx.dequantize(
                            arr,
                            s_arr,
                            tensors.get(b_key),
                            group_size=layer_src_gs,
                            bits=layer_src_bits,
                            mode="affine",
                        )
                        wq, sq, bq, used_dt = _quantize_affine_safe_scale(
                            w_dense, bits=target_bits, group_size=group_size, scale_dtype=scale_dtype
                        )
                        w_re = mx.dequantize(
                            wq,
                            sq,
                            bq,
                            group_size=group_size,
                            bits=target_bits,
                            mode="affine",
                        )
                        w_src_f32 = w_dense.astype(mx.float32)  # guard: allow-fp32
                        w_re_f32 = w_re.astype(mx.float32)  # guard: allow-fp32
                        err_rms = mx.sqrt(mx.mean(mx.square(w_re_f32 - w_src_f32)))
                        src_rms = mx.sqrt(mx.mean(mx.square(w_src_f32)))
                        mx.eval(err_rms, src_rms)  # guard: allow-eval
                        repack_rel_rms_sum += float(err_rms.item()) / max(float(src_rms.item()), 1e-12)
                        cascaded_repack_projections += 1
                        cascaded_transitions.add(
                            f"affine_q{layer_src_bits}_g{layer_src_gs}->affine_q{target_bits}_g{int(group_size)}"
                        )
                        if int(group_size) == layer_src_gs:
                            same_group_boundaries = True
                    else:
                        wq, sq, bq, used_dt = _quantize_affine_safe_scale(
                            arr, bits=target_bits, group_size=group_size, scale_dtype=scale_dtype
                        )
                    used_scale_dtypes.add(used_dt)
                    out_tensors[f"{stem}.weight"] = wq
                    out_tensors[f"{stem}.scales"] = sq
                    out_tensors[f"{stem}.biases"] = bq
                    quant_overrides[stem] = {"group_size": int(group_size), "bits": int(target_bits)}
                    requantized += 1
                mx.save_safetensors(str(odir / sp.name), out_tensors)
                del tensors, out_tensors
                mx.clear_cache()
        finally:
            mx.set_default_device(prev_dev)

        if "bfloat16" in used_scale_dtypes:
            eff_scale_dtype = "bfloat16"
        elif "float16" in used_scale_dtypes:
            eff_scale_dtype = "float16"
        else:
            dt_norm = str(scale_dtype).strip().lower()
            eff_scale_dtype = "float16" if dt_norm in ("float16", "f16", "fp16") else "bfloat16"

        # Copy non-safetensors metadata/tokenizer files and update config.json quantization overrides
        for aux in sdir.iterdir():
            if aux.is_file() and aux.suffix != ".safetensors" and aux.name != "config.json":
                shutil.copy2(aux, odir / aux.name)

        collinearity_risk = "none"
        if cascaded_repack_projections > 0:
            collinearity_risk = "moderate" if same_group_boundaries else "low"
        cascaded_warning: str | None = None
        if cascaded_repack_projections > 0:
            trans_str = ", ".join(sorted(cascaded_transitions))
            cascaded_warning = (
                f"Cascaded lossy repack on {cascaded_repack_projections} MLP projection(s) ({trans_str}): "
                "re-quantizing from a pre-quantized affine source adds +12-13% excess MSE (-0.54 dB) "
                "from positive error collinearity (Paper 10 Thm 7(i)); prefer a BF16 source when available."
            )
            warnings.warn(cascaded_warning, UserWarning, stacklevel=2)
        cascaded_repack_meta: dict[str, Any] = {
            "is_cascaded_repack": bool(cascaded_repack_projections > 0),
            "cascaded_repack_projections": int(cascaded_repack_projections),
            "preserved_verbatim_projections": int(preserved_verbatim),
            "transitions": sorted(cascaded_transitions),
            "collinearity_check": {
                "same_group_boundaries": bool(same_group_boundaries),
                "collinearity_risk": collinearity_risk,
                "expected_rho_h_sign": "positive" if same_group_boundaries else "none",
                "mean_repack_rel_rms": (
                    round(float(repack_rel_rms_sum / cascaded_repack_projections), 6)
                    if cascaded_repack_projections > 0
                    else 0.0
                ),
            },
            "warning": cascaded_warning,
        }

        q_out = dict(cfg.get("quantization") or {"group_size": int(group_size), "bits": 4})
        q_out.update(quant_overrides)
        cfg["quantization"] = q_out
        cfg["fast_silicon_kkt_pack"] = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "quant_method": "rtn",
            "layers_4b": sorted(layers_4b_set),
            "scale_dtype": eff_scale_dtype,
            "kkt_allocation": kkt_meta,
            "cascaded_repack": cascaded_repack_meta,
        }
        (odir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        layers_4b_t = tuple(sorted(li for li in seen_layers if li in layers_4b_set))
        layers_3b_t = tuple(sorted(li for li in seen_layers if li not in layers_4b_set))
        final_lock_telemetry = lock_info.finalize() if lock_info is not None else None
        report = Qwen3KktPackReport(
            source_dir=str(sdir),
            output_dir=str(odir),
            layers_4b=layers_4b_t,
            layers_3b=layers_3b_t,
            group_size=int(group_size),
            scale_dtype=eff_scale_dtype,
            tensors_requantized=requantized,
            tensors_copied=copied,
            quant_method="rtn",
            lock_telemetry=final_lock_telemetry,
            tensors_preserved_verbatim=preserved_verbatim,
            cascaded_repack=cascaded_repack_meta,
        )
        (odir / "kkt_pack_report.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
        return report


__all__ = [
    "DEFAULT_GPTQ_DAMP_RATIO",
    "DEFAULT_GROUP_SIZE",
    "FP16_SCALE_MAX_ABS",
    "Qwen3KktPackReport",
    "load_hutchinson_kkt_allocation",
    "pack_qwen3_hutchinson_kkt_checkpoint",
]
