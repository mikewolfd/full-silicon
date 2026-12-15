"""Pure-CPU tests for `fs-sv1g` Part A: default >= Q8 pinning of per-layer mHC stems."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_qwen4 import Qwen4Config, Qwen4LanguageModel
from fast_qwen4.packager import (
    _DEFAULT_EXTRA_PINNED_TRUNK,
    _canonical_omx_key,
    _plan_protected_trunk_compression,
    pack_omx_xort_checkpoint,
)
from fast_shared.mixed_bit_calibrator import (
    PROTECTED_TRUNK_CATEGORIES,
    QWEN4_PROTECTED_FLOOR_BYTES_REF,
    allocate_joint_trunk_moe_rushton,
    build_protected_trunk_mask,
    classify_protected_trunk_tensor,
)
from fast_shared.safetensors_stream import PackResumeMismatchError, TensorLocation


_ALL_KEY_PREFIXES: tuple[str, ...] = (
    "language_model.model.",
    "model.language_model.",
    "model.",
    "language_model.",
    "",
)
_QWEN4_KEY_PREFIX_VARIANTS: tuple[str, str] = (
    "language_model.model.",
    "model.language_model.",
)


@pytest.fixture(autouse=True)
def _cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


def _q8_g64_bytes(n_rows: int, n_cols: int) -> int:
    return n_rows * n_cols + 2 * (n_rows * (n_cols // 64) * 2)


def _q4_g64_bytes(n_rows: int, n_cols: int) -> int:
    return (n_rows * n_cols) // 2 + 2 * (n_rows * (n_cols // 64) * 2)


def _add_q8_stem(
    locations: dict[str, TensorLocation],
    raw_stem: str,
    n_out: int,
    k_in: int,
    *,
    shard: Path,
    group_size: int = 64,
) -> None:
    w_cols = (k_in * 8) // 32
    s_cols = k_in // group_size
    locations[f"{raw_stem}.weight"] = TensorLocation(
        shard=shard, key=f"{raw_stem}.weight", dtype="U32", shape=(n_out, w_cols), data_start=0, data_end=n_out * w_cols * 4
    )
    locations[f"{raw_stem}.scales"] = TensorLocation(
        shard=shard, key=f"{raw_stem}.scales", dtype="BF16", shape=(n_out, s_cols), data_start=0, data_end=n_out * s_cols * 2
    )
    locations[f"{raw_stem}.biases"] = TensorLocation(
        shard=shard, key=f"{raw_stem}.biases", dtype="BF16", shape=(n_out, s_cols), data_start=0, data_end=n_out * s_cols * 2
    )


def _mini_cfg(*, num_layers: int = 2) -> Qwen4Config:
    return Qwen4Config(
        hidden_size=128,
        vocab_size=64,
        num_hidden_layers=num_layers,
        layer_types=["linear_attention"] * num_layers,
        hc_lowrank=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        indexer_head_dim=32,
        indexer_n_heads=2,
        indexer_budget=16,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        eos_token_id=0,
        bos_token_id=0,
        tie_word_embeddings=False,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        ple_layer_ids=[],
    )


def _write_mini_qwen4(
    directory: Path,
    cfg: Qwen4Config,
    *,
    key_prefix: str,
    trunk_q8: bool = True,
    seed: int = 2026,
) -> None:
    rng = np.random.default_rng(seed)
    model = Qwen4LanguageModel(cfg)
    model.apply(
        lambda w: mx.array((rng.standard_normal(w.shape) * 0.04).astype(np.float16), dtype=mx.bfloat16)
        if w.dtype in (mx.float32, mx.bfloat16, mx.float16)
        else w
    )
    flat = dict(tree_flatten(model.parameters()))
    raw_tensors: dict[str, mx.array] = {}
    q_overrides: dict[str, dict[str, Any]] = {}
    for rel_k, val in flat.items():
        full_k = f"{key_prefix}{rel_k}"
        if ".mlp.switch_mlp." in rel_k and rel_k.endswith(".weight"):
            stem = full_k[: -len(".weight")]
            wq, sq, bq = mx.quantize(val, group_size=64, bits=4, mode="affine")
            raw_tensors[f"{stem}.weight"] = wq
            raw_tensors[f"{stem}.scales"] = sq
            raw_tensors[f"{stem}.biases"] = bq
            q_overrides[stem] = {"bits": 4, "group_size": 64, "mode": "affine"}
            continue
        if rel_k.endswith(".mlp.gate.weight"):
            raw_tensors[full_k] = val
            continue
        if (
            trunk_q8
            and rel_k.endswith(".weight")
            and val.ndim == 2
            and int(val.shape[1]) % 64 == 0
        ):
            stem = full_k[: -len(".weight")]
            wq, sq, bq = mx.quantize(val, group_size=64, bits=8, mode="affine")
            raw_tensors[f"{stem}.weight"] = wq
            raw_tensors[f"{stem}.scales"] = sq
            raw_tensors[f"{stem}.biases"] = bq
            q_overrides[stem] = {"bits": 8, "group_size": 64, "mode": "affine"}
            continue
        raw_tensors[full_k] = val

    mx.eval(raw_tensors)
    directory.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(directory / "model.safetensors"), raw_tensors)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {k: "model.safetensors" for k in raw_tensors},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_dict = asdict(cfg)
    qtbl: dict[str, Any] = {"group_size": 64, "bits": 4, "mode": "affine"}
    qtbl.update(q_overrides)
    cfg_dict["quantization"] = qtbl
    (directory / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")


@pytest.mark.parametrize("prefix", _ALL_KEY_PREFIXES)
@pytest.mark.parametrize("suffix", ("", ".weight", ".scales", ".biases"))
def test_classify_pins_all_160_per_layer_mhc_stems_and_honors_opt_out(prefix: str, suffix: str) -> None:
    assert "mhc" in PROTECTED_TRUNK_CATEGORIES
    matched = 0
    for layer in range(40):
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            for direction, shape in (("down", (256, 8192)), ("up", (8192, 256))):
                name = f"{prefix}layers.{layer}.{hc}.input_mix_weight_{direction}{suffix}"
                assert classify_protected_trunk_tensor(name, shape=shape) == "mhc"
                assert classify_protected_trunk_tensor(name, shape=shape, mhc_pin=False) is None
                if not suffix:
                    assert _canonical_omx_key(name) == f"layers.{layer}.{hc}.input_mix_weight_{direction}"
                matched += 1
    assert matched == 160


def test_classify_leaves_non_mhc_trunk_moe_and_mtp_unchanged() -> None:
    unchanged_none = (
        "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        "layers.0.attn_hyper_connection.hc_norm.weight",
        "layers.1.mlp_hyper_connection.hc_norm.weight",
        "layers.1.linear_attn.in_proj_qkv.weight",
        "layers.1.linear_attn.in_proj_z.weight",
        "layers.1.linear_attn.out_proj.weight",
        "layers.1.mlp.switch_mlp.down_proj.weight",
        "model.language_model.layers.1.mlp.experts.gate_up_proj",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "language_model.mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "vision_tower.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "layers.2.my_attn_hyper_connection.input_mix_weight_down.weight",
        "layers.2.attn_hyper_connection.input_mix_weight_down_aux.weight",
        "layers.2.attn_hyper_connection.input_mix_weight_mid.weight",
    )
    for name in unchanged_none:
        assert classify_protected_trunk_tensor(name, shape=(256, 8192)) is None

    # Other protected categories remain intact regardless of mhc_pin.
    for mhc_pin in (True, False):
        assert classify_protected_trunk_tensor("layers.0.attn_hyper_connection.block_inject_weight.weight", shape=(4, 8192), mhc_pin=mhc_pin) == "tiny_n"
        assert classify_protected_trunk_tensor("layers.0.linear_attn.in_proj_qkv.weight", shape=(8192, 2048), mhc_pin=mhc_pin) == "l0_gdn"
        assert classify_protected_trunk_tensor("layers.1.mlp.gate.weight", shape=(256, 2048), mhc_pin=mhc_pin) == "router"
        assert classify_protected_trunk_tensor("layers.1.mlp.shared_expert.down_proj.weight", shape=(2048, 512), mhc_pin=mhc_pin) == "shared_expert"
        assert classify_protected_trunk_tensor("layers.3.self_attn.q_proj.weight", shape=(8192, 2048), mhc_pin=mhc_pin) == "qsa"
        assert classify_protected_trunk_tensor("layers.1.ple.key_proj.weight", shape=(8192, 2048), mhc_pin=mhc_pin) == "ple_proj"

    with pytest.raises(TypeError, match="mhc_pin"):
        classify_protected_trunk_tensor("layers.0.attn_hyper_connection.input_mix_weight_down", mhc_pin=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mhc_pin"):
        allocate_joint_trunk_moe_rushton(
            [{"name": "layers.1.linear_attn.out_proj", "layer": 1, "n_params": 64, "lambda_base": 1.0}],
            dense_collinearity_warn=False,
            mhc_pin=1,  # type: ignore[arg-type]
        )


def test_qwen4_exact_protected_floor_1p449gb_with_160_mhc_and_mixer() -> None:
    mhc_names = [
        f"language_model.model.layers.{li}.{hc}.input_mix_weight_{d}.weight"
        for li in range(40)
        for hc in ("attn_hyper_connection", "mlp_hyper_connection")
        for d in ("down", "up")
    ]
    mhc_shapes = [(256, 8192) if nm.endswith("_down.weight") else (8192, 256) for nm in mhc_names]
    mixer_names = [f"language_model.model.{stem}.weight" for stem in _DEFAULT_EXTRA_PINNED_TRUNK]
    mixer_shapes = [(256, 8192), (8192, 256)]

    mask, cats = build_protected_trunk_mask(
        mhc_names + mixer_names,
        shapes=mhc_shapes + mixer_shapes,
        extra_pinned=mixer_names,
    )
    assert bool(np.all(mask))
    assert len(cats["mhc"]) == 160
    assert len(cats["extra"]) == 2

    mhc_160_q8 = 40 * 2 * (_q8_g64_bytes(256, 8192) + _q8_g64_bytes(8192, 256))
    mhc_160_q4 = 40 * 2 * (_q4_g64_bytes(256, 8192) + _q4_g64_bytes(8192, 256))
    mixer_2_q8 = _q8_g64_bytes(256, 8192) + _q8_g64_bytes(8192, 256)
    gdn_29_q4 = 29 * (_q4_g64_bytes(8192, 2048) + _q4_g64_bytes(4096, 2048) + _q4_g64_bytes(2048, 4096))
    assert QWEN4_PROTECTED_FLOOR_BYTES_REF["mhc"] == mhc_160_q8 == 356_515_840
    assert mhc_160_q8 - mhc_160_q4 == 167_772_160

    protected_incl_mixer = sum(QWEN4_PROTECTED_FLOOR_BYTES_REF.values()) + mixer_2_q8
    assert protected_incl_mixer == 901_436_800
    assert protected_incl_mixer + gdn_29_q4 == 1_448_793_472  # ~1.449 GB 2D-only
    assert protected_incl_mixer + gdn_29_q4 + 3_254_144 == 1_452_047_616  # ~1.452 GB incl. unpinned 1D/3D


@pytest.mark.parametrize("prefix", _QWEN4_KEY_PREFIX_VARIANTS)
@pytest.mark.parametrize("use_rushton", (False, True))
def test_planner_40_layers_160_mhc_stems_pinned_and_opt_in(
    tmp_path: Path, prefix: str, use_rushton: bool
) -> None:
    cfg = Qwen4Config(num_hidden_layers=40, quantization={"group_size": 64, "bits": 8, "mode": "affine"})
    shard = tmp_path / "dummy.safetensors"
    locations: dict[str, TensorLocation] = {}
    layer_non_expert: dict[int, list[str]] = {}
    mhc_raw_stems: list[str] = []
    unpinned_gdn_raw_stems: list[str] = []

    for li in range(40):
        keys: list[str] = []
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            for d, (nr, nc) in (("down", (256, 8192)), ("up", (8192, 256))):
                stem = f"{prefix}layers.{li}.{hc}.input_mix_weight_{d}"
                _add_q8_stem(locations, stem, nr, nc, shard=shard)
                keys.extend((f"{stem}.weight", f"{stem}.scales", f"{stem}.biases"))
                mhc_raw_stems.append(stem)
        gdn_stem = f"{prefix}layers.{li}.linear_attn.out_proj"
        _add_q8_stem(locations, gdn_stem, 2048, 4096, shard=shard)
        keys.extend((f"{gdn_stem}.weight", f"{gdn_stem}.scales", f"{gdn_stem}.biases"))
        if li > 0:
            unpinned_gdn_raw_stems.append(gdn_stem)
        layer_non_expert[li] = keys

    aux_keys: list[str] = []
    mixer_raw_stems: list[str] = []
    for d, (nr, nc) in (("down", (256, 8192)), ("up", (8192, 256))):
        stem = f"{prefix}hyper_connection_mixer.input_mix_weight_{d}"
        _add_q8_stem(locations, stem, nr, nc, shard=shard)
        aux_keys.extend((f"{stem}.weight", f"{stem}.scales", f"{stem}.biases"))
        mixer_raw_stems.append(stem)

    common = dict(
        config=cfg,
        locations=locations,
        layer_non_expert=layer_non_expert,
        router_by_layer={},
        aux_keys=aux_keys,
        num_layers=40,
        norm_trunk_plan={},
        use_rushton_trunk=use_rushton,
        trunk_target_bpw=4.5,
        trunk_budget_bytes=None,
        norm_trunk_opts=(4.5, 6.5, 8.5),
        extra_pinned_canon=frozenset(_DEFAULT_EXTRA_PINNED_TRUNK),
        allow_lossy_trunk_repack=False,
        has_bf16_source=False,
        base_is_quantized=True,
        base_is_bit_exact_q4_g64=True,
        allow_lossy_cold_repack=False,
        scale_dtype="bfloat16",
        kl_frozen_layer=None,
    )
    targets_def, _, pinned_def, _ = _plan_protected_trunk_compression(**common, allow_low_bit_mhc=False)
    assert len(mhc_raw_stems) == 160
    assert pinned_def == 160 + 2 + 1  # 160 mHC + 2 final mixer + L0 GDN
    assert set(targets_def) == set(unpinned_gdn_raw_stems)
    assert all(spec == (4, 64) for spec in targets_def.values())

    targets_opt, _, pinned_opt, _ = _plan_protected_trunk_compression(**common, allow_low_bit_mhc=True)
    assert pinned_opt == 2 + 1  # final mixer + L0 GDN stay pinned
    assert set(targets_opt) == set(unpinned_gdn_raw_stems) | set(mhc_raw_stems)
    assert not (set(targets_opt) & set(mixer_raw_stems))
    assert all(spec == (4, 64) for spec in targets_opt.values())


@pytest.mark.parametrize("prefix", _QWEN4_KEY_PREFIX_VARIANTS)
def test_pack_omx_mhc_pin_default_opt_in_and_resume_guard(tmp_path: Path, prefix: str) -> None:
    cfg = _mini_cfg(num_layers=2)
    base = tmp_path / "base"
    _write_mini_qwen4(base, cfg, key_prefix=prefix, trunk_q8=True, seed=42)

    mhc_stems = [
        f"{prefix}layers.{li}.{hc}.input_mix_weight_{d}"
        for li in range(2)
        for hc in ("attn_hyper_connection", "mlp_hyper_connection")
        for d in ("down", "up")
    ]
    assert len(mhc_stems) == 8

    # Default: Rushton @ 4.5 bpw pins all 8 per-layer mHC stems + final mixer + L0 GDN,
    # while shrinking L1 linear_attn to Q4_g64 and leaving MoE switch_mlp untouched.
    out_def = tmp_path / "out_def"
    rep_def = pack_omx_xort_checkpoint(
        base,
        out_def,
        hot_format="affine_q4_g64",
        n_hot=2,
        use_rushton_trunk=True,
        trunk_target_bpw=4.5,
        device="cpu",
    )
    cfg_def = json.loads((out_def / "config.json").read_text(encoding="utf-8"))
    q_def = cfg_def["quantization"]
    for stem in mhc_stems:
        assert q_def[stem]["bits"] == 8
    for stem in _DEFAULT_EXTRA_PINNED_TRUNK:
        assert q_def[f"{prefix}{stem}"]["bits"] == 8
    for proj in ("in_proj_qkv", "in_proj_z", "out_proj"):
        assert q_def[f"{prefix}layers.0.linear_attn.{proj}"]["bits"] == 8
        assert q_def[f"{prefix}layers.1.linear_attn.{proj}"] == {"bits": 4, "group_size": 64, "mode": "affine"}
    assert f"{prefix}layers.1.mlp.gate" not in q_def
    assert q_def[f"{prefix}layers.1.mlp.shared_expert.down_proj"]["bits"] == 8
    assert cfg_def["omx_xort"]["hot_format"] == "affine_q4_g64"
    assert rep_def.trunk_requantized_stems == 3

    # Explicit trunk_quant_plan downgrade refuses without allow_low_bit_mhc=True.
    target_stem = f"{prefix}layers.1.attn_hyper_connection.input_mix_weight_down"
    for bad_bits in (4, 6):
        with pytest.raises(ValueError, match=r"protected trunk.*allow_low_bit_mhc"):
            pack_omx_xort_checkpoint(
                base,
                tmp_path / f"fail_q{bad_bits}",
                hot_format="affine_q4_g64",
                n_hot=2,
                trunk_quant_plan={target_stem: {"bits": bad_bits, "group_size": 64}},
                device="cpu",
            )

    # Non-bool allow_low_bit_mhc rejected.
    with pytest.raises(ValueError, match="allow_low_bit_mhc must be a bool"):
        pack_omx_xort_checkpoint(
            base,
            tmp_path / "fail_type",
            hot_format="affine_q4_g64",
            n_hot=2,
            allow_low_bit_mhc=1,  # type: ignore[arg-type]
            device="cpu",
        )

    # Matching source Q8_g64 is accepted even with allow_low_bit_mhc=False.
    out_q8 = tmp_path / "out_q8"
    rep_q8 = pack_omx_xort_checkpoint(
        base,
        out_q8,
        hot_format="affine_q4_g64",
        n_hot=2,
        trunk_quant_plan={target_stem: {"bits": 8, "group_size": 64}},
        device="cpu",
    )
    assert rep_q8.trunk_requantized_stems == 0

    # Opt-in allows explicit Q6_g64 downgrade and Rushton 4.5 bpw, keeping non-mHC protected intact.
    out_q6 = tmp_path / "out_q6"
    rep_q6 = pack_omx_xort_checkpoint(
        base,
        out_q6,
        hot_format="affine_q4_g64",
        n_hot=2,
        trunk_quant_plan={target_stem: {"bits": 6, "group_size": 64}},
        allow_low_bit_mhc=True,
        device="cpu",
    )
    q_q6 = json.loads((out_q6 / "config.json").read_text(encoding="utf-8"))["quantization"]
    assert rep_q6.trunk_requantized_stems == 1
    assert q_q6[target_stem] == {"bits": 6, "group_size": 64, "mode": "affine"}
    assert q_q6[f"{prefix}layers.1.attn_hyper_connection.input_mix_weight_up"]["bits"] == 8

    out_opt = tmp_path / "out_opt"
    rep_opt = pack_omx_xort_checkpoint(
        base,
        out_opt,
        hot_format="affine_q4_g64",
        n_hot=2,
        use_rushton_trunk=True,
        trunk_target_bpw=4.5,
        allow_low_bit_mhc=True,
        device="cpu",
    )
    q_opt = json.loads((out_opt / "config.json").read_text(encoding="utf-8"))["quantization"]
    for stem in mhc_stems:
        assert q_opt[stem] == {"bits": 4, "group_size": 64, "mode": "affine"}
    for stem in _DEFAULT_EXTRA_PINNED_TRUNK:
        assert q_opt[f"{prefix}{stem}"]["bits"] == 8
    assert q_opt[f"{prefix}layers.0.linear_attn.out_proj"]["bits"] == 8
    assert rep_opt.trunk_requantized_stems == 11
    idx_def = json.loads((out_def / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    idx_opt = json.loads((out_opt / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    moe_key = next(k for k in idx_def if k.endswith(".mlp.switch_mlp.down_proj.hot_weight"))
    assert mx.array_equal(
        mx.load(str(out_def / idx_def[moe_key]))[moe_key],
        mx.load(str(out_opt / idx_opt[moe_key]))[moe_key],
    ).item()

    # Resume refuses flipping allow_low_bit_mhc.
    with pytest.raises(PackResumeMismatchError):
        pack_omx_xort_checkpoint(
            base,
            out_def,
            hot_format="affine_q4_g64",
            n_hot=2,
            use_rushton_trunk=True,
            trunk_target_bpw=4.5,
            allow_low_bit_mhc=True,
            resume=True,
            device="cpu",
        )


def test_pack_omx_bf16_mhc_stays_unquantized_by_default(tmp_path: Path) -> None:
    prefix = "language_model.model."
    base = tmp_path / "base_bf16"
    _write_mini_qwen4(base, _mini_cfg(num_layers=2), key_prefix=prefix, trunk_q8=False, seed=77)
    out = tmp_path / "out_bf16"
    rep = pack_omx_xort_checkpoint(
        base, out, hot_format="affine_q4_g64", n_hot=2, trunk_target_bpw=4.5, device="cpu"
    )
    q_out = json.loads((out / "config.json").read_text(encoding="utf-8"))["quantization"]
    assert rep.trunk_requantized_stems == 3
    for li in range(2):
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            for d in ("down", "up"):
                assert f"{prefix}layers.{li}.{hc}.input_mix_weight_{d}" not in q_out
