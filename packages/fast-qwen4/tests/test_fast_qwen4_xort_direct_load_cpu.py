"""100% CPU-only unit tests for zero-spike direct `xort_dir` loading in `fast-qwen4` (fs-cjbb)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

import fast_qwen4._checkpoint as ckpt_mod
from fast_qwen4 import FastQwen4Engine, Qwen4Config, Qwen4LanguageModel, load_qwen4_model
from fast_qwen4.model import _SwitchGLU
from fast_shared.l5_io import (
    install_l5_adapters_from_dir,
    save_l5_layer_safetensors,
    write_l5_manifest,
)
from fast_shared.l5_metal import FastL5SwitchGLUAdapter, quantize_l5_layer_weights
from fast_shared.xort_io import (
    XORT_CODEC_XORT2,
    FastXortSwitchGLUAdapter,
    XortLinear,
    install_xort_adapters_from_dir,
    save_xort_layer_safetensors,
    save_xort_model_dir,
)


@pytest.fixture(autouse=True)
def _force_cpu() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _tiny_qwen4_cfg(*, num_experts: int = 4, top_k: int = 2) -> Qwen4Config:
    return Qwen4Config(
        hidden_size=128,
        vocab_size=128,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        hc_lowrank=32,
        ple_layer_ids=[],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        eos_token_id=0,
        bos_token_id=0,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )


def _save_base_and_xort(
    base_dir: Path,
    cfg: Qwen4Config,
    *,
    single_mixed_shard: bool = False,
    quantize_dense: bool = False,
    seed: int = 61,
) -> tuple[str, str | None]:
    base_dir.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)
    model = Qwen4LanguageModel(cfg)
    model.apply(
        lambda w: mx.random.normal(w.shape, dtype=mx.bfloat16) * 0.06
        if w.dtype == mx.float32
        else w
    )
    params = dict(tree_flatten(model.parameters()))
    params["layers.0.linear_attn.conv1d.weight"] = params[
        "layers.0.linear_attn.conv1d.weight"
    ].swapaxes(1, 2)

    quant = {"group_size": 64, "bits": 4}
    non_moe: dict[str, mx.array] = {}
    moe_only: dict[str, mx.array] = {}
    for li in range(cfg.num_hidden_layers):
        gu = params.pop(f"layers.{li}.mlp.switch_mlp.gate_up_proj.weight")
        dn = params.pop(f"layers.{li}.mlp.switch_mlp.down_proj.weight")
        gate, up = mx.split(gu, 2, axis=-2)
        for pname, tensor in (("gate_proj", gate), ("up_proj", up), ("down_proj", dn)):
            qw, qs, qb = mx.quantize(tensor, group_size=64, bits=4)
            bk = f"language_model.model.layers.{li}.mlp.switch_mlp.{pname}"
            moe_only[f"{bk}.weight"] = qw
            moe_only[f"{bk}.scales"] = qs
            moe_only[f"{bk}.biases"] = qb

    for k, arr in sorted(params.items()):
        fk = f"language_model.model.{k}"
        if (
            quantize_dense
            and k.endswith((".self_attn.o_proj.weight", ".mlp.shared_expert.down_proj.weight"))
            and int(arr.shape[-1]) % 64 == 0
        ):
            stem = fk[: -len(".weight")]
            qw, qs, qb = mx.quantize(arr, group_size=64, bits=4)
            non_moe[f"{stem}.weight"] = qw
            non_moe[f"{stem}.scales"] = qs
            non_moe[f"{stem}.biases"] = qb
        else:
            non_moe[fk] = arr

    data = asdict(cfg)
    data["quantization"] = quant
    (base_dir / "config.json").write_text(
        json.dumps({"text_config": data, "quantization": quant}),
        encoding="utf-8",
    )
    (base_dir / "tiktoken.model").write_text("", encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    if single_mixed_shard:
        sname = "model.safetensors"
        combined = {**non_moe, **moe_only}
        mx.save_safetensors(str(base_dir / sname), combined)
        return sname, None

    shared_name = "model-00001-of-00002.safetensors"
    moe_name = "model-00002-of-00002.safetensors"
    mx.save_safetensors(str(base_dir / shared_name), non_moe)
    mx.save_safetensors(str(base_dir / moe_name), moe_only)
    wmap = {k: shared_name for k in non_moe}
    wmap.update({k: moe_name for k in moe_only})
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wmap}), encoding="utf-8"
    )
    return shared_name, moe_name


class _SpyDict(dict):
    def __init__(self, inner: dict[str, Any], accessed: list[str]) -> None:
        super().__init__(inner)
        self._accessed = accessed

    def __getitem__(self, key: str) -> Any:
        self._accessed.append(key)
        return super().__getitem__(key)


class _DummyTokenizer:
    mapped_vocab_size = 128
    eos_token_id = 0
    endoftext_id = 0


def _bf16_u16(arr: mx.array) -> np.ndarray:
    a = arr.astype(mx.bfloat16)
    mx.eval(a)  # guard: allow-eval
    return np.asarray(a.view(mx.uint16))


def test_qwen4_xort_direct_load_skips_moe_shard_zero_ulp_and_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen4_cfg()
    base_dir = tmp_path / "base"
    xort_dir = tmp_path / "xort"
    shared_shard, moe_shard = _save_base_and_xort(base_dir, cfg)
    assert moe_shard is not None

    ref = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
    try:
        assert ref._xort_dir is None and ref._xort_load_stats is None
        # Save MoE + unpacked o_proj via production save_xort_model_dir (include_shared_expert=False)
        man = save_xort_model_dir(ref, xort_dir, codec=XORT_CODEC_XORT2, L=12, n_alpha=1, include_shared_expert=False, in_place=True)
        assert sorted(man.layer_files) == [0, 1]
        assert isinstance(ref.layers[0].mlp.switch_mlp, FastXortSwitchGLUAdapter)
        assert isinstance(ref.layers[1].self_attn.o_proj, XortLinear)

        monkeypatch.setattr(
            ckpt_mod,
            "resolve_cold_expert_offload_ratio",
            lambda ratio, *, num_experts, **kw: 0.5 if ratio == "auto" else 0.0,
        )
        opened_base: list[str] = []
        accessed_base: list[str] = []
        real_load = ckpt_mod.mx.load
        base_res = base_dir.resolve()

        def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
            p = Path(path).resolve()
            res = real_load(path, *args, **kwargs)
            if p.parent == base_res:
                opened_base.append(p.name)
                return _SpyDict(res, accessed_base)
            return res

        monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
        direct = load_qwen4_model(base_dir, xort_dir=xort_dir)
        try:
            assert opened_base == [shared_shard]
            assert moe_shard not in opened_base
            acc = set(accessed_base)
            assert not any(".mlp.switch_mlp." in k for k in acc)
            assert "language_model.model.layers.1.self_attn.o_proj.weight" not in acc
            # Protected and non-replaced shared_expert tensors MUST still be loaded
            assert "language_model.model.layers.0.mlp.gate.weight" in acc
            assert "language_model.model.layers.0.mlp.shared_expert.down_proj.weight" in acc
            assert "language_model.model.layers.0.mlp.shared_expert_gate.weight" in acc
            assert "language_model.model.layers.0.linear_attn.A_log" in acc
            assert "language_model.model.layers.0.linear_attn.dt_bias" in acc
            assert direct._expert_offload_pool is None
            assert direct._cold_expert_offload_ratio == 0.0
            assert direct._xort_dir == xort_dir.resolve()
            assert direct._xort_installed_layers == (0, 1)
            assert direct._xort_load_stats is not None
            assert direct._xort_load_stats["skipped_moe_tensor_count"] == 18
            assert direct._xort_load_stats["skipped_dense_tensor_count"] == 1

            toks_b1 = mx.array([[5, 11, 23]], dtype=mx.int32)
            toks_b2 = mx.array([[1, 7], [2, 9]], dtype=mx.int32)
            assert np.array_equal(_bf16_u16(direct(toks_b1)), _bf16_u16(ref(toks_b1)))
            assert np.array_equal(_bf16_u16(direct(toks_b2)), _bf16_u16(ref(toks_b2)))
        finally:
            direct.close()

        # Engine with model=None forwards xort_dir and skips MoE shard
        opened_base.clear()
        accessed_base.clear()
        with FastQwen4Engine(base_dir, tokenizer=_DummyTokenizer(), xort_dir=xort_dir) as eng:
            assert opened_base == [shared_shard]
            assert eng._xort_dir == xort_dir.resolve()
            assert eng._xort_installed_layers == (0, 1)
            assert np.array_equal(_bf16_u16(eng.model(mx.array([[5, 11]], dtype=mx.int32))), _bf16_u16(ref(mx.array([[5, 11]], dtype=mx.int32))))

        # Engine with prebuilt model still installs xort_dir without double-loading
        monkeypatch.setattr(ckpt_mod.mx, "load", real_load)
        prebuilt = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
        with FastQwen4Engine(model=prebuilt, tokenizer=_DummyTokenizer(), xort_dir=xort_dir) as eng_pre:
            assert eng_pre._xort_dir == xort_dir.resolve()
            assert eng_pre._xort_installed_layers == (0, 1)
            assert isinstance(eng_pre.model.layers[0].mlp.switch_mlp, FastXortSwitchGLUAdapter)

        # Prebuilt model already loaded with same xort_dir (via symlink alias) skips double-install
        import fast_shared.xort_io as xort_io_mod

        xort_alias = tmp_path / "xort_alias"
        xort_alias.symlink_to(xort_dir, target_is_directory=True)
        prebuilt_loaded = load_qwen4_model(base_dir, xort_dir=xort_dir, cold_expert_offload_ratio=0.0)

        def _forbid_install(*_a: Any, **_k: Any) -> Any:
            raise AssertionError("install_xort_adapters_from_dir must not run twice for same xort_dir")

        monkeypatch.setattr(xort_io_mod, "install_xort_adapters_from_dir", _forbid_install)
        with FastQwen4Engine(model=prebuilt_loaded, tokenizer=_DummyTokenizer(), xort_dir=xort_alias) as eng_same:
            assert eng_same._xort_dir == xort_dir.resolve()
            assert eng_same._xort_installed_layers == (0, 1)
    finally:
        ref.close()


def test_qwen4_xort_quantized_mixed_shard_shared_expert_and_disjoint_l5(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen4_cfg()
    base_dir = tmp_path / "base_mixed"
    _save_base_and_xort(base_dir, cfg, single_mixed_shard=True, quantize_dense=True, seed=79)

    ref = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
    try:
        # XORT on layer 1 (switch_mlp + o_proj + shared_expert.down_proj)
        xort_dir = tmp_path / "xort_l1"
        save_xort_model_dir(ref, xort_dir, layers=[1], codec=XORT_CODEC_XORT2, L=12, n_alpha=1, include_shared_expert=True, in_place=False)

        # L5 on layer 0 switch_mlp (disjoint)
        l5_dir = tmp_path / "l5_l0"
        sw0 = ref.layers[0].mlp.switch_mlp
        gu0 = mx.dequantize(sw0.gate_up_proj.weight, sw0.gate_up_proj.scales, sw0.gate_up_proj.biases, group_size=64, bits=4)
        dn0 = mx.dequantize(sw0.down_proj.weight, sw0.down_proj.scales, sw0.down_proj.biases, group_size=64, bits=4)
        gu0_f = quantize_l5_layer_weights(gu0, box_bits=4, encoder_mode="fast", input_transform="fwht64", alpha_grid=(3.50,))
        dn0_f = quantize_l5_layer_weights(dn0, box_bits=4, encoder_mode="fast", input_transform="fwht64", alpha_grid=(3.50,))
        assert isinstance(gu0_f, mx.array) and isinstance(dn0_f, mx.array)
        rel_l5 = save_l5_layer_safetensors(
            l5_dir,
            0,
            {
                "layers.0.mlp.switch_mlp.gate_up_proj.fused": gu0_f,
                "layers.0.mlp.switch_mlp.down_proj.fused": dn0_f,
            },
        )
        write_l5_manifest(l5_dir, kind="moe", layer_files={0: rel_l5}, box_bits=4, input_transform="fwht64")

        install_l5_adapters_from_dir(ref, l5_dir, backend="simdgroup")
        install_xort_adapters_from_dir(ref, xort_dir)

        accessed: list[str] = []
        real_load = ckpt_mod.mx.load
        base_res = base_dir.resolve()

        def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
            res = real_load(path, *args, **kwargs)
            if Path(path).resolve().parent == base_res:
                return _SpyDict(res, accessed)
            return res

        monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
        direct = load_qwen4_model(
            base_dir,
            l5_dir=l5_dir,
            l5_backend="simdgroup",
            xort_dir=xort_dir,
            cold_expert_offload_ratio=0.0,
        )
        monkeypatch.setattr(ckpt_mod.mx, "load", real_load)
        try:
            acc = set(accessed)
            for suf in (".weight", ".scales", ".biases"):
                assert f"language_model.model.layers.1.self_attn.o_proj{suf}" not in acc
                assert f"language_model.model.layers.1.mlp.shared_expert.down_proj{suf}" not in acc
                assert f"language_model.model.layers.1.mlp.switch_mlp.gate_proj{suf}" not in acc
                assert f"language_model.model.layers.0.mlp.switch_mlp.gate_proj{suf}" not in acc
            assert "language_model.model.layers.1.mlp.shared_expert.gate_proj.weight" in acc
            assert "language_model.model.layers.1.mlp.shared_expert.up_proj.weight" in acc
            assert "language_model.model.layers.1.mlp.gate.weight" in acc
            assert isinstance(direct.layers[0].mlp.switch_mlp, FastL5SwitchGLUAdapter)
            assert isinstance(direct.layers[1].mlp.switch_mlp, FastXortSwitchGLUAdapter)
            assert isinstance(direct.layers[1].mlp.shared_expert.down_proj, XortLinear)
            toks = mx.array([[3, 14]], dtype=mx.int32)
            assert np.array_equal(_bf16_u16(direct(toks)), _bf16_u16(ref(toks)))
        finally:
            direct.close()
    finally:
        ref.close()

    # Partial XORT (only layer 1) leaves layer 0 switch_mlp as _SwitchGLU
    partial = load_qwen4_model(base_dir, xort_dir=tmp_path / "xort_l1", cold_expert_offload_ratio=0.0)
    try:
        assert isinstance(partial.layers[0].mlp.switch_mlp, _SwitchGLU)
        assert isinstance(partial.layers[1].mlp.switch_mlp, FastXortSwitchGLUAdapter)
    finally:
        partial.close()


def test_qwen4_xort_fail_closed_before_opening_base_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen4_cfg()
    base_dir = tmp_path / "base_err"
    _save_base_and_xort(base_dir, cfg, seed=113)

    opened_base: list[str] = []
    real_load = ckpt_mod.mx.load
    base_res = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        if Path(path).resolve().parent == base_res:
            opened_base.append(path)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)

    with pytest.raises(FileNotFoundError):
        load_qwen4_model(base_dir, xort_dir=tmp_path / "missing")

    def mk_x(name: str, li: int, tensors: dict[str, mx.array], *, kind: str = "moe") -> Path:
        d = tmp_path / name
        rel = save_xort_layer_safetensors(d, li, tensors)
        (d / "xort_manifest.json").write_text(
            json.dumps({"format_version": 1, "codec": "xort_g128", "kind": kind, "L": 12, "layer_files": {str(li): rel}}),
            encoding="utf-8",
        )
        return d

    sw_pair = {
        "layers.0.mlp.switch_mlp.gate_up_proj.packed": mx.zeros((2, 4, 8), dtype=mx.uint32),
        "layers.0.mlp.switch_mlp.gate_up_proj.meta": mx.zeros((2, 4, 1), dtype=mx.uint32),
        "layers.0.mlp.switch_mlp.down_proj.packed": mx.zeros((2, 4, 8), dtype=mx.uint32),
        "layers.0.mlp.switch_mlp.down_proj.meta": mx.zeros((2, 4, 1), dtype=mx.uint32),
    }
    sw_pair_9 = {k.replace("layers.0.", "layers.9."): v for k, v in sw_pair.items()}
    o0_pair = {
        "layers.0.self_attn.o_proj.packed": mx.zeros((4, 8), dtype=mx.uint32),
        "layers.0.self_attn.o_proj.meta": mx.zeros((4, 1), dtype=mx.uint32),
    }
    q1_pair = {
        "layers.1.self_attn.q_proj.packed": mx.zeros((4, 8), dtype=mx.uint32),
        "layers.1.self_attn.q_proj.meta": mx.zeros((4, 1), dtype=mx.uint32),
    }
    sh_g_pair = {
        "layers.0.mlp.shared_expert.gate_proj.packed": mx.zeros((4, 8), dtype=mx.uint32),
        "layers.0.mlp.shared_expert.gate_proj.meta": mx.zeros((4, 1), dtype=mx.uint32),
    }
    half_sw = {k: v for k, v in sw_pair.items() if "gate_up_proj" in k}
    for bd in (
        mk_x("bad_range", 9, sw_pair_9),
        mk_x("bad_o_on_linear", 0, o0_pair, kind="dense"),
        mk_x("bad_q_packed", 1, q1_pair, kind="dense"),
        mk_x("bad_sh_gate", 0, sh_g_pair, kind="dense"),
        mk_x("bad_half_sw", 0, half_sw),
        mk_x("bad_unpaired", 0, {"layers.0.mlp.switch_mlp.gate_up_proj.packed": mx.zeros((2, 4, 8), dtype=mx.uint32)}),
    ):
        with pytest.raises(ValueError):
            load_qwen4_model(base_dir, xort_dir=bd, cold_expert_offload_ratio=0.0)

    miss_sf = mk_x("miss_sf", 0, sw_pair)
    (miss_sf / "layer_00.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        load_qwen4_model(base_dir, xort_dir=miss_sf, cold_expert_offload_ratio=0.0)

    # Overlapping l5_dir + xort_dir on layer 0 MoE
    l5_ov = tmp_path / "l5_ov"
    rel_l5 = save_l5_layer_safetensors(
        l5_ov, 0, {"layers.0.mlp.switch_mlp.gate_up_proj.fused": mx.zeros((2, 4, 6), dtype=mx.uint32)}
    )
    write_l5_manifest(l5_ov, kind="moe", layer_files={0: rel_l5})
    with pytest.raises(ValueError, match="Conflicting xort_dir and l5_dir"):
        load_qwen4_model(base_dir, l5_dir=l5_ov, xort_dir=mk_x("x_ov", 0, sw_pair), cold_expert_offload_ratio=0.0)

    assert opened_base == []

    # Unexpected bias on a no-bias replaced dense projection is still rejected (not silently popped).
    monkeypatch.setattr(ckpt_mod.mx, "load", real_load)
    bias_dir = tmp_path / "base_unexpected_bias"
    _save_base_and_xort(bias_dir, cfg, single_mixed_shard=True, seed=127)
    sf_p = bias_dir / "model.safetensors"
    tensors_b = dict(mx.load(str(sf_p)))
    tensors_b["language_model.model.layers.1.self_attn.o_proj.bias"] = mx.zeros((cfg.hidden_size,), dtype=mx.bfloat16)
    mx.eval(*tensors_b.values())  # guard: allow-eval
    mx.save_safetensors(str(sf_p), tensors_b)
    o1_pair = {
        "layers.1.self_attn.o_proj.packed": mx.zeros((cfg.hidden_size, 8), dtype=mx.uint32),
        "layers.1.self_attn.o_proj.meta": mx.zeros((cfg.hidden_size, 1), dtype=mx.uint32),
    }
    x_o1 = mk_x("x_o1_bias", 1, o1_pair, kind="dense")
    with pytest.raises(ValueError, match="Unrecognized tensors"):
        load_qwen4_model(bias_dir, xort_dir=x_o1, cold_expert_offload_ratio=0.0)
