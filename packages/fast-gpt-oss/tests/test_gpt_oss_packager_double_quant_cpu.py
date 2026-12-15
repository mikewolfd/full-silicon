"""Pure-CPU regression tests for `fs-bgpy`: fast-gpt-oss packager rejects MXFP4->affine_q4_g64
by default and stamps cascaded_repack warning/collinearity telemetry on lossy repacks.
"""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pytest

from fast_gpt_oss.packager import (
    pack_gpt_oss_checkpoint,
    quantize_mxfp4_np,
)
from fast_shared.safetensors_stream import (
    RawTensor,
    array_to_raw_tensor,
    write_safetensors_raw_atomic,
)


def _write_synthetic_gpt_oss_dir(
    root: Path,
    *,
    expert_format: str = "mxfp4",
    num_layers: int = 1,
    num_experts: int = 2,
    hidden_size: int = 64,
    intermediate_size: int = 64,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "gpt_oss",
        "num_hidden_layers": num_layers,
        "num_local_experts": num_experts,
        "num_experts_per_tok": 1,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    rng = np.random.default_rng(20261215)
    raw: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def _put(name: str, rt: RawTensor) -> None:
        raw[name] = (rt.dtype, rt.shape, rt.to_bytes())

    _put("model.embed_tokens.weight", array_to_raw_tensor(rng.standard_normal((32, hidden_size)).astype(np.float32) * 0.05, "BF16"))
    _put("model.norm.weight", array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16"))
    _put("lm_head.weight", array_to_raw_tensor(rng.standard_normal((32, hidden_size)).astype(np.float32) * 0.05, "BF16"))

    for li in range(num_layers):
        p = f"model.layers.{li}."
        _put(f"{p}input_layernorm.weight", array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16"))
        _put(f"{p}post_attention_layernorm.weight", array_to_raw_tensor(np.ones((hidden_size,), dtype=np.float32), "BF16"))
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            _put(
                f"{p}self_attn.{proj}.weight",
                array_to_raw_tensor(rng.standard_normal((hidden_size, hidden_size)).astype(np.float32) * 0.04, "BF16"),
            )
        _put(
            f"{p}mlp.router.weight",
            array_to_raw_tensor(rng.standard_normal((num_experts, hidden_size)).astype(np.float32) * 0.08, "BF16"),
        )
        g_w = (rng.standard_normal((num_experts, intermediate_size, hidden_size)) * 0.05).astype(np.float32)
        u_w = (rng.standard_normal((num_experts, intermediate_size, hidden_size)) * 0.05).astype(np.float32)
        d_w = (rng.standard_normal((num_experts, hidden_size, intermediate_size)) * 0.05).astype(np.float32)
        if expert_format == "mxfp4":
            gw_q, gw_s = quantize_mxfp4_np(g_w)
            uw_q, uw_s = quantize_mxfp4_np(u_w)
            dw_q, dw_s = quantize_mxfp4_np(d_w)
            _put(f"{p}mlp.experts.gate_proj.weight", gw_q)
            _put(f"{p}mlp.experts.gate_proj.scales", gw_s)
            _put(f"{p}mlp.experts.up_proj.weight", uw_q)
            _put(f"{p}mlp.experts.up_proj.scales", uw_s)
            _put(f"{p}mlp.experts.down_proj.weight", dw_q)
            _put(f"{p}mlp.experts.down_proj.scales", dw_s)
        else:
            _put(f"{p}mlp.experts.gate_proj.weight", array_to_raw_tensor(g_w, "BF16"))
            _put(f"{p}mlp.experts.up_proj.weight", array_to_raw_tensor(u_w, "BF16"))
            _put(f"{p}mlp.experts.down_proj.weight", array_to_raw_tensor(d_w, "BF16"))

    write_safetensors_raw_atomic(root / "model.safetensors", raw)
    return root


def test_mxfp4_to_affine_q4_g64_rejected_by_default_and_allowed_with_opt_in_cpu(tmp_path: Path) -> None:
    """MXFP4 -> affine_q4_g64 fails closed by default; explicit opt-in succeeds & stamps critical telemetry."""
    src = _write_synthetic_gpt_oss_dir(tmp_path / "src_mxfp4", expert_format="mxfp4")

    with pytest.raises(ValueError, match=r"MXFP4 -> affine_q4_g64"):
        pack_gpt_oss_checkpoint(
            src,
            tmp_path / "out_rejected",
            preset="omx-xort",
            n_hot=1,
            hot_format="affine_q4_g64",
            xort_L=12,
            n_alpha=1,
            force_cpu=True,
        )

    out_optin = tmp_path / "out_optin"
    with pytest.warns(UserWarning, match=r"MXFP4->affine_q4_g64"):
        rep = pack_gpt_oss_checkpoint(
            src,
            out_optin,
            preset="omx-xort",
            n_hot=1,
            hot_format="affine_q4_g64",
            xort_L=12,
            n_alpha=1,
            allow_lossy_hot_repack=True,
            force_cpu=True,
        )

    cr = rep.cascaded_repack
    assert cr["is_cascaded_repack"] is True
    assert cr["source_expert_format"] == "mxfp4"
    assert "mxfp4->affine_q4_g64" in cr["transitions"]
    assert "mxfp4->xort_g128_v1" in cr["transitions"]
    assert cr["hot_affine_q4_cascaded_layers"] == 1
    assert cr["cold_xort_cascaded_layers"] == 1
    assert cr["allow_lossy_hot_repack"] is True
    assert cr["collinearity_check"]["collinearity_risk"] == "critical"
    assert cr["warning"] is not None

    cfg = json.loads((out_optin / "config.json").read_text(encoding="utf-8"))
    assert cfg["omx_xort"]["cascaded_repack"] == cr
    assert rep.to_dict()["cascaded_repack"] == cr


def test_mxfp4_to_xort_stamps_positive_collinearity_and_dense_source_is_clean_cpu(tmp_path: Path) -> None:
    """MXFP4->xort2 stamps high-risk positive collinearity telemetry; dense BF16->affine_q4/xort2 is clean."""
    # 1. MXFP4 -> omx-xort (hot mxfp4 exact + cold xort2 cascaded)
    src_mx = _write_synthetic_gpt_oss_dir(tmp_path / "src_mx", expert_format="mxfp4")
    out_mx = tmp_path / "out_mx"
    with pytest.warns(UserWarning, match=r"MXFP4->xort_g128_v1"):
        rep_mx = pack_gpt_oss_checkpoint(
            src_mx,
            out_mx,
            preset="omx-xort",
            n_hot=1,
            hot_format="mxfp4",
            xort_L=12,
            n_alpha=1,
            force_cpu=True,
        )
    cr_mx = rep_mx.cascaded_repack
    assert cr_mx["is_cascaded_repack"] is True
    assert cr_mx["transitions"] == ["mxfp4->xort_g128_v1"]
    assert cr_mx["hot_mxfp4_preserved_bit_exact_layers"] == 1
    assert cr_mx["hot_affine_q4_cascaded_layers"] == 0
    assert cr_mx["cold_xort_cascaded_layers"] == 1
    assert cr_mx["collinearity_check"]["shared_e2m1_palette"] is True
    assert cr_mx["collinearity_check"]["expected_rho_h_sign"] == "positive"
    assert cr_mx["collinearity_check"]["reference_rho_h"] == pytest.approx(0.1082)
    assert cr_mx["collinearity_check"]["collinearity_risk"] == "high"
    cfg_mx = json.loads((out_mx / "config.json").read_text(encoding="utf-8"))
    assert cfg_mx["omx_xort"]["cascaded_repack"] == cr_mx

    # 2. Dense BF16 source -> hot affine_q4_g64 + cold xort2 allowed by default with zero cascaded warning
    src_bf16 = _write_synthetic_gpt_oss_dir(tmp_path / "src_bf16", expert_format="dense")
    out_bf16 = tmp_path / "out_bf16"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        rep_bf16 = pack_gpt_oss_checkpoint(
            src_bf16,
            out_bf16,
            preset="omx-xort",
            n_hot=1,
            hot_format="affine_q4_g64",
            xort_L=12,
            n_alpha=1,
            force_cpu=True,
        )
    assert not [w for w in rec if "Cascaded lossy repack" in str(w.message)]
    cr_bf16 = rep_bf16.cascaded_repack
    assert cr_bf16["is_cascaded_repack"] is False
    assert cr_bf16["source_expert_format"] == "dense"
    assert cr_bf16["transitions"] == []
    assert cr_bf16["collinearity_check"]["collinearity_risk"] == "none"
    assert cr_bf16["warning"] is None
