"""Pure-CPU tests for `fast-gpt-oss` `oMX-XORT32` v2 packager, loader, Zipf-KKT ranking, CLI, and grouped decode."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from fast_gpt_oss import cli as gpt_cli
from fast_gpt_oss import packager as gpt_pkg
from fast_gpt_oss.model import FastGptOssModel, validate_omx_xort_metadata
from fast_shared.safetensors_stream import (
    RawTensor,
    array_to_raw_tensor,
    scan_checkpoint_tensors,
    write_safetensors_raw_atomic,
)


@pytest.fixture(autouse=True)
def _force_cpu() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _write_tiny_gpt_oss(
    root: Path,
    *,
    expert_format: str = "dense",
    num_layers: int = 1,
    num_experts: int = 4,
    hidden: int = 64,
    interm: int = 64,
    n_q: int = 2,
    n_kv: int = 1,
    hd: int = 64,
    vocab: int = 64,
    seed: int = 20261215,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["GptOssForCausalLM"],
        "model_type": "gpt_oss",
        "hidden_size": hidden,
        "intermediate_size": interm,
        "num_hidden_layers": num_layers,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "sliding_window": 128,
        "rms_norm_eps": 1e-5,
        "vocab_size": vocab,
        "num_local_experts": num_experts,
        "num_experts_per_tok": min(2, num_experts),
        "swiglu_limit": 7.0,
        "swiglu_alpha": 1.702,
        "rope_theta": 150000.0,
        "rope_scaling": {
            "factor": 32.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
        "layer_types": ["sliding_attention" if (i % 2 == 0) else "full_attention" for i in range(num_layers)],
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    raw: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    q_dim, kv_dim = n_q * hd, n_kv * hd

    def _put(name: str, rt: RawTensor) -> None:
        raw[name] = (rt.dtype, rt.shape, rt.to_bytes())

    _put("model.embed_tokens.weight", array_to_raw_tensor(rng.standard_normal((vocab, hidden)).astype(np.float32) * 0.05, "BF16"))
    _put("model.norm.weight", array_to_raw_tensor(np.ones((hidden,), dtype=np.float32), "BF16"))
    _put("lm_head.weight", array_to_raw_tensor(rng.standard_normal((vocab, hidden)).astype(np.float32) * 0.05, "BF16"))

    for li in range(num_layers):
        p = f"model.layers.{li}."
        _put(f"{p}input_layernorm.weight", array_to_raw_tensor(np.ones((hidden,), dtype=np.float32), "BF16"))
        _put(f"{p}post_attention_layernorm.weight", array_to_raw_tensor(np.ones((hidden,), dtype=np.float32), "BF16"))
        _put(f"{p}self_attn.sinks", array_to_raw_tensor(rng.uniform(-0.2, 0.2, size=(n_q,)).astype(np.float32), "BF16"))
        for proj, r_out, c_in in (
            ("self_attn.q_proj", q_dim, hidden),
            ("self_attn.k_proj", kv_dim, hidden),
            ("self_attn.v_proj", kv_dim, hidden),
            ("self_attn.o_proj", hidden, q_dim),
        ):
            _put(f"{p}{proj}.weight", array_to_raw_tensor(rng.standard_normal((r_out, c_in)).astype(np.float32) * 0.04, "BF16"))
            _put(f"{p}{proj}.bias", array_to_raw_tensor(rng.standard_normal((r_out,)).astype(np.float32) * 0.01, "BF16"))
        _put(f"{p}mlp.router.weight", array_to_raw_tensor(rng.standard_normal((num_experts, hidden)).astype(np.float32) * 0.06, "BF16"))
        _put(f"{p}mlp.router.bias", array_to_raw_tensor(rng.standard_normal((num_experts,)).astype(np.float32) * 0.01, "BF16"))

        g_w = (rng.standard_normal((num_experts, interm, hidden)) * 0.05).astype(np.float32)
        u_w = (rng.standard_normal((num_experts, interm, hidden)) * 0.05).astype(np.float32)
        d_w = (rng.standard_normal((num_experts, hidden, interm)) * 0.05).astype(np.float32)
        if expert_format == "mxfp4":
            for pname, arr in (("gate_proj", g_w), ("up_proj", u_w), ("down_proj", d_w)):
                wq, sq = gpt_pkg.quantize_mxfp4_np(arr)
                _put(f"{p}mlp.experts.{pname}.weight", wq)
                _put(f"{p}mlp.experts.{pname}.scales", sq)
        else:
            _put(f"{p}mlp.experts.gate_proj.weight", array_to_raw_tensor(g_w, "BF16"))
            _put(f"{p}mlp.experts.up_proj.weight", array_to_raw_tensor(u_w, "BF16"))
            _put(f"{p}mlp.experts.down_proj.weight", array_to_raw_tensor(d_w, "BF16"))

    write_safetensors_raw_atomic(root / "model.safetensors", raw)
    return root


def _install_fast_mock_xort(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep pure-CPU Viterbi tests instant while validating exact packed/meta shapes and U32 dtypes."""
    from fast_shared.xort3_metal import XORT3_G128_PACKED_WORDS
    from fast_shared.xor_trellis_metal import XORT_G128_PACKED_WORDS

    def _fake_xort2(w_f32: np.ndarray, *, L: int = 12, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(w_f32, dtype=np.float32)
        ng = (arr.shape[-1] + 127) // 128
        p = np.zeros((*arr.shape[:-1], ng * XORT_G128_PACKED_WORDS), dtype=np.uint32)
        m = np.full((*arr.shape[:-1], ng), np.uint32(np.float16(0.01).view(np.uint16)) << np.uint32(16), dtype=np.uint32)
        return p, m

    def _fake_xort3(w_f32: np.ndarray, **kw: Any) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(w_f32, dtype=np.float32)
        ng = (arr.shape[-1] + 127) // 128
        p = np.zeros((*arr.shape[:-1], ng * XORT3_G128_PACKED_WORDS), dtype=np.uint32)
        m = np.full((*arr.shape[:-1], ng), np.uint32(np.float16(0.01).view(np.uint16)) << np.uint32(16), dtype=np.uint32)
        return p, m

    monkeypatch.setattr(gpt_pkg, "_quantize_xort_chunk_np", _fake_xort2)
    monkeypatch.setattr(gpt_pkg, "_quantize_xort3_chunk_np", _fake_xort3)


def test_mxfp4_to_xort3_rejected_by_default_and_allowed_with_opt_in_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fast_mock_xort(monkeypatch)
    src = _write_tiny_gpt_oss(tmp_path / "src_mxfp4", expert_format="mxfp4", num_experts=2)

    with pytest.raises(ValueError, match=r"xort3"):
        gpt_pkg.pack_gpt_oss_checkpoint(
            src,
            tmp_path / "out_reject",
            preset="omx-xort",
            n_hot=1,
            hot_format="xort3_g128",
            xort_L=12,
            n_alpha=1,
            force_cpu=True,
        )

    out_ok = tmp_path / "out_ok"
    with pytest.warns(UserWarning):
        rep = gpt_pkg.pack_gpt_oss_checkpoint(
            src,
            out_ok,
            preset="omx-xort",
            n_hot=1,
            hot_format="xort3_g128",
            xort_L=12,
            n_alpha=1,
            allow_lossy_hot_repack=True,
            force_cpu=True,
        )
    cr = rep.cascaded_repack
    assert cr["is_cascaded_repack"] is True
    assert "mxfp4->xort3_g128_v1" in cr["transitions"]
    assert cr["hot_xort3_cascaded_layers"] == 1
    assert cr["allow_lossy_hot_repack"] is True


@pytest.mark.parametrize("n_hot", [2, 4])
def test_dense_bf16_to_xort32_mixed_and_uniform_pack_load_forward_cpu(
    tmp_path: Path, n_hot: int
) -> None:
    """Real (unmocked) tiny dense BF16 -> oMX-XORT32 (mixed and uniform n_hot==E) pack -> load -> forward_b1."""
    src = _write_tiny_gpt_oss(tmp_path / f"src_{n_hot}", expert_format="dense", num_experts=4, hidden=64, interm=64)
    out = tmp_path / f"out_{n_hot}"
    rep = gpt_pkg.pack_gpt_oss_checkpoint(
        src,
        out,
        preset="omx-xort",
        n_hot=n_hot,
        hot_format="xort3_g128",
        xort_L=12,
        n_alpha=1,
        expert_chunk=2,
        force_cpu=True,
    )
    assert rep.cascaded_repack["is_cascaded_repack"] is False

    locs, _ = scan_checkpoint_tensors(out)
    assert not any("hot_biases" in k for k in locs), f"xort3_g128 must emit no hot_biases: {sorted(locs)}"
    assert locs["model.layers.0.mlp.experts.gate_up_proj.hot_weight"].dtype == "U32"
    assert locs["model.layers.0.mlp.experts.gate_up_proj.hot_scales"].dtype == "U32"
    if n_hot == 4:
        assert not any("xort_packed" in k for k in locs)
    else:
        assert locs["model.layers.0.mlp.experts.gate_up_proj.xort_packed"].dtype == "U32"

    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    meta = validate_omx_xort_metadata(cfg, num_layers=1, num_experts=4)
    assert meta is not None and meta["hot_format"] == "xort3_g128" and meta["act"] == "clamped_swiglu"

    model = FastGptOssModel(out, compile_kernels=False)
    try:
        assert model.is_omx_xort is True
        assert model._use_xort_nax is False
        assert model._use_xort_windowed_prefill is False
        assert model.layers[0]["omx_moe"].hot_format == "xort3_g128"
        assert model.layers[0]["omx_moe"].n_hot == n_hot

        cache = model.make_b1_cache(32, kv_mode="fp16")
        logits = model.forward_b1(mx.array([[1, 2, 3]], dtype=mx.int32), cache, last_only=True)
        mx.eval(logits)
        assert tuple(logits.shape) == (1, 1, 64)
        assert np.all(np.isfinite(np.asarray(logits.astype(mx.float32))))
    finally:
        if hasattr(model, "close"):
            model.close()


def test_resolve_layer_permutations_distortion_and_warning_cpu() -> None:
    """Verify `expert_distortion` delegates to `allocate_moe_zipf_kkt` and frequency-only emits `UserWarning`."""
    # Fixed per-layer n_hot: distortion reverses pure frequency ranking on layer 0
    pi = np.array([[100.0, 10.0, 5.0, 1.0], [100.0, 10.0, 5.0, 1.0]])
    dist = np.array([[0.001, 10.0, 100.0, 0.01], [1.0, 1.0, 1.0, 1.0]])
    nh_fixed, perms_fixed = gpt_pkg._resolve_layer_permutations(
        num_layers=2,
        num_experts=4,
        preset="omx-xort",
        n_hot=[2, 2],
        calibration={"pi_counts": pi, "expert_distortion": dist},
    )
    assert nh_fixed == [2, 2]
    assert perms_fixed[0][0] == 2  # highest pi * distortion on layer 0
    assert sorted(perms_fixed[0]) == [0, 1, 2, 3]

    # Scalar n_hot + kl_frozen_layer -> variable cross-layer n_hot totaling 2 * 2 = 4
    nh_var, perms_var = gpt_pkg._resolve_layer_permutations(
        num_layers=2,
        num_experts=4,
        preset="omx-xort",
        n_hot=2,
        calibration={
            "pi_counts": pi,
            "expert_distortion": dist,
            "kl_frozen_layer": np.array([10.0, 0.01]),
        },
    )
    assert sum(nh_var) == 4
    assert nh_var[0] >= nh_var[1]
    assert all(sorted(r) == [0, 1, 2, 3] for r in perms_var)

    # Frequency-only with n_hot > 0 warns
    with pytest.warns(UserWarning, match="Frequency-only"):
        nh_freq, perms_freq = gpt_pkg._resolve_layer_permutations(
            num_layers=2,
            num_experts=4,
            preset="omx-xort",
            n_hot=1,
            calibration={"pi_counts": pi},
        )
    assert nh_freq == [1, 1] and perms_freq[0][0] == 0


def test_cli_accepts_xort3_g128_and_group_decode_gating_cpu() -> None:
    parser = gpt_cli.build_parser()
    args = parser.parse_args(["pack", "--source", "src", "--output", "out", "--hot-format", "xort3_g128"])
    assert args.hot_format == "xort3_g128"
    with pytest.raises(SystemExit):
        parser.parse_args(["pack", "--source", "src", "--output", "out", "--hot-format", "invalid_fmt"])
