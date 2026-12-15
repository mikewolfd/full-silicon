"""Pure-CPU regression tests for `fs-bgpy`: fast-qwen3 packager bit-exact Q4->Q4 preservation,
skip_keys accounting, and cascaded-repack telemetry.
"""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import mlx.core as mx
import numpy as np
import pytest

from fast_qwen3.packager import pack_qwen3_hutchinson_kkt_checkpoint


def _pack_u32_affine_4b(q_int: np.ndarray) -> np.ndarray:
    """Pack uint32 codes in [0..15] into MLX affine uint32 words."""
    q = np.ascontiguousarray(q_int, dtype=np.uint32)
    rows, cols = q.shape
    q8 = q.reshape(rows, cols // 8, 8) & np.uint32(0xF)
    out = np.zeros((rows, cols // 8), dtype=np.uint32)
    for k in range(8):
        out |= q8[:, :, k] << np.uint32(4 * k)
    return out


def _build_q4_checkpoint_with_interior_codes(src: Path) -> dict[str, mx.array]:
    """Create a 2-layer synthetic Q4_g64 checkpoint with interior-rounded [1..14] GPTQ-like codes."""
    src.mkdir(parents=True, exist_ok=True)
    (src / "config.json").write_text(
        json.dumps({"quantization": {"bits": 4, "group_size": 64}}),
        encoding="utf-8",
    )
    rng = np.random.default_rng(20261215)
    tensors: dict[str, mx.array] = {
        "model.norm.weight": mx.array(rng.normal(1.0, 0.02, (128,)).astype(np.float32), dtype=mx.bfloat16),
    }
    for li in (0, 1):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            # GPTQ/AWQ interior-rounded codes in [1..14]: naive dequant->RTN re-quantize would
            # shrink scales and flip ~35% of codes (+47-52% MSE) if not copied bit-exact!
            q_interior = rng.integers(1, 15, size=(64, 128), dtype=np.uint32)
            wq = mx.array(_pack_u32_affine_4b(q_interior), dtype=mx.uint32)
            sc = mx.array(rng.uniform(0.015, 0.045, size=(64, 2)).astype(np.float32), dtype=mx.bfloat16)
            bi = mx.array(rng.uniform(-0.30, -0.10, size=(64, 2)).astype(np.float32), dtype=mx.bfloat16)
            stem = f"model.layers.{li}.mlp.{proj}"
            # Deliberately insert alphabetically (.biases, .scales, .weight) to stress skip_keys!
            tensors[f"{stem}.biases"] = bi
            tensors[f"{stem}.scales"] = sc
            tensors[f"{stem}.weight"] = wq
    mx.save_safetensors(str(src / "model.safetensors"), tensors)
    return tensors


def test_q4_preserved_bit_exact_and_skip_keys_accounting_cpu(tmp_path: Path) -> None:
    """Matching Q4_g64 layers copy bit-identically (0 flips, 0 scale drift) and skip_keys never double-counts."""
    src = tmp_path / "src_q4"
    src_tensors = _build_q4_checkpoint_with_interior_codes(src)

    # Layer 0 preserved at 4-bit; Layer 1 repacked Q4_g64 -> Q3_g64
    kkt = tmp_path / "kkt.json"
    kkt.write_text(json.dumps({"layers_4b": [0]}), encoding="utf-8")

    out_dir = tmp_path / "out_mixed"
    with pytest.warns(UserWarning, match="Cascaded lossy repack"):
        report = pack_qwen3_hutchinson_kkt_checkpoint(
            src,
            out_dir,
            kkt_json=kkt,
            group_size=64,
            device="cpu",
        )

    out_tensors: dict[str, mx.array] = mx.load(str(out_dir / "model.safetensors"))  # type: ignore[assignment]

    # 1. Layer 0 (4b -> 4b, g=64): BIT-EXACT verbatim copy (0 code flips, 0 scale/bias drift!)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        stem = f"model.layers.0.mlp.{proj}"
        for suf in (".weight", ".scales", ".biases"):
            k = f"{stem}{suf}"
            src_np = np.asarray(src_tensors[k].astype(mx.float32) if suf != ".weight" else src_tensors[k])
            out_np = np.asarray(out_tensors[k].astype(mx.float32) if suf != ".weight" else out_tensors[k])
            assert np.array_equal(out_np, src_np), f"Bit-exact drift on preserved Q4 tensor {k}"

    # 2. Exact skip_keys tensor accounting (no alphabetical double-counting of L1 .biases/.scales!):
    #    1 non-MLP norm + 3 preserved L0 projections * 3 tensors (w, s, b) = 10 copied tensors;
    #    3 requantized L1 projections (their L1 .scales/.biases must NOT increment tensors_copied!).
    assert report.tensors_preserved_verbatim == 3
    assert report.tensors_requantized == 3
    assert report.tensors_copied == 10
    assert report.layers_4b == (0,)
    assert report.layers_3b == (1,)

    # 3. Cascaded repack telemetry stamped in both report JSON and config.json
    assert report.cascaded_repack is not None
    cr = report.cascaded_repack
    assert cr["is_cascaded_repack"] is True
    assert cr["cascaded_repack_projections"] == 3
    assert cr["preserved_verbatim_projections"] == 3
    assert cr["transitions"] == ["affine_q4_g64->affine_q3_g64"]
    assert cr["collinearity_check"]["same_group_boundaries"] is True
    assert cr["collinearity_check"]["collinearity_risk"] == "moderate"
    assert cr["collinearity_check"]["mean_repack_rel_rms"] > 0.0
    assert cr["warning"] is not None

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["fast_silicon_kkt_pack"]["cascaded_repack"] == cr
    saved_rep = json.loads((out_dir / "kkt_pack_report.json").read_text(encoding="utf-8"))
    assert saved_rep["cascaded_repack"] == cr
    assert saved_rep["tensors_copied"] == 10
    assert saved_rep["tensors_preserved_verbatim"] == 3


def test_all_preserved_q4_and_direct_bf16_emit_no_cascaded_warning_cpu(tmp_path: Path) -> None:
    """All-preserved Q4->Q4 and direct BF16->Q4/Q3 repacks set is_cascaded_repack=False with zero warning."""
    # Case A: All layers preserved Q4 -> Q4
    src_q4 = tmp_path / "src_q4_all"
    _build_q4_checkpoint_with_interior_codes(src_q4)
    kkt_all4 = tmp_path / "kkt_all4.json"
    kkt_all4.write_text(json.dumps({"layers_4b": [0, 1]}), encoding="utf-8")

    with warnings.catch_warnings(record=True) as rec_a:
        warnings.simplefilter("always")
        rep_a = pack_qwen3_hutchinson_kkt_checkpoint(
            src_q4, tmp_path / "out_all4", kkt_json=kkt_all4, group_size=64, device="cpu"
        )
    assert not [w for w in rec_a if "Cascaded lossy repack" in str(w.message)]
    assert rep_a.tensors_preserved_verbatim == 6
    assert rep_a.tensors_requantized == 0
    assert rep_a.tensors_copied == 1 + 6 * 3
    assert rep_a.cascaded_repack is not None
    assert rep_a.cascaded_repack["is_cascaded_repack"] is False
    assert rep_a.cascaded_repack["warning"] is None

    # Case B: Direct BF16 -> mixed 4b/3b
    src_bf16 = tmp_path / "src_bf16"
    src_bf16.mkdir()
    (src_bf16 / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}), encoding="utf-8")
    rng = np.random.default_rng(77)
    mx.save_safetensors(
        str(src_bf16 / "model.safetensors"),
        {
            "model.norm.weight": mx.ones((128,), dtype=mx.bfloat16),
            "model.layers.0.mlp.gate_proj.weight": mx.array(
                rng.normal(0.0, 0.05, (64, 128)).astype(np.float32), dtype=mx.bfloat16
            ),
            "model.layers.1.mlp.gate_proj.weight": mx.array(
                rng.normal(0.0, 0.05, (64, 128)).astype(np.float32), dtype=mx.bfloat16
            ),
        },
    )
    kkt_mix = tmp_path / "kkt_mix.json"
    kkt_mix.write_text(json.dumps({"layers_4b": [0]}), encoding="utf-8")
    with warnings.catch_warnings(record=True) as rec_b:
        warnings.simplefilter("always")
        rep_b = pack_qwen3_hutchinson_kkt_checkpoint(
            src_bf16, tmp_path / "out_bf16", kkt_json=kkt_mix, group_size=64, device="cpu"
        )
    assert not [w for w in rec_b if "Cascaded lossy repack" in str(w.message)]
    assert rep_b.tensors_copied == 1
    assert rep_b.tensors_requantized == 2
    assert rep_b.tensors_preserved_verbatim == 0
    assert rep_b.cascaded_repack is not None
    assert rep_b.cascaded_repack["is_cascaded_repack"] is False
    assert rep_b.cascaded_repack["warning"] is None
