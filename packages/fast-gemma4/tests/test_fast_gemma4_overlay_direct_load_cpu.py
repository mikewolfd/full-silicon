"""100% CPU-only unit tests for zero-spike `l5_dir` and `xort_dir` loading in `fast-gemma4` (fs-cjbb)."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import pytest

import fast_gemma4.model as g4_mod
from fast_gemma4.model import FastGemma4Model
from fast_shared.l5_io import (
    install_l5_adapters_from_dir,
    save_l5_layer_safetensors,
    save_l5_model_dir,
    write_l5_manifest,
)
from fast_shared.l5_metal import FastL5SwitchGLUAdapter, L5Linear
from fast_shared.xort_io import (
    XORT_CODEC_XORT2,
    XORT_CODEC_XORT3,
    FastXortSwitchGLUAdapter,
    Xort3Linear,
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


def _write_gemma4_ckpt(
    dst: Path,
    *,
    prefix: str = "language_model.model",
    quantize_linears: bool = False,
    enable_moe: bool = False,
    attention_k_eq_v: bool = False,
    include_v_proj_on_full: bool = True,
    split_replaced_shard: bool = True,
    seed: int = 41,
) -> tuple[Path, set[str], set[str], set[str]]:
    """Write a tiny 3-layer Gemma-4 checkpoint (0: sliding, 1: full/last-KV, 2: shared full)."""
    dst.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)
    num_layers = 3
    num_kv_shared = 1
    first_kv_shared = num_layers - num_kv_shared
    h = 128
    inter = 128
    vocab = 128
    n_q = 4
    n_kv = 2
    head_dim = 32
    q_dim = n_q * head_dim
    kv_dim = n_kv * head_dim
    layer_types = ["sliding_attention", "full_attention", "full_attention"]
    tcfg: dict[str, Any] = {
        "num_hidden_layers": num_layers,
        "num_kv_shared_layers": num_kv_shared,
        "layer_types": layer_types,
        "vocab_size": vocab,
        "hidden_size": h,
        "intermediate_size": inter,
        "hidden_size_per_layer_input": 0,
        "head_dim": head_dim,
        "global_head_dim": head_dim,
        "num_attention_heads": n_q,
        "num_key_value_heads": n_kv,
        "num_global_key_value_heads": n_kv,
        "attention_k_eq_v": attention_k_eq_v,
        "sliding_window": 16,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "tie_word_embeddings": True,
        "enable_moe_block": enable_moe,
        "num_experts": 4 if enable_moe else 0,
        "top_k_experts": 2 if enable_moe else 0,
        "moe_intermediate_size": 128 if enable_moe else 0,
    }
    cfg: dict[str, Any] = {"model_type": "gemma4", "tie_word_embeddings": True, "text_config": tcfg}
    if quantize_linears:
        cfg["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.05).astype(mx.bfloat16)

    def put_lin(buf: dict[str, mx.array], stem: str, out_d: int, in_d: int) -> None:
        w = r_w(out_d, in_d)
        if quantize_linears and in_d % 64 == 0:
            qw, qs, qb = mx.quantize(w, group_size=64, bits=4)
            buf[f"{stem}.weight"] = qw
            buf[f"{stem}.scales"] = qs
            buf[f"{stem}.biases"] = qb
        else:
            buf[f"{stem}.weight"] = w

    keep_buf: dict[str, mx.array] = {
        f"{prefix}.embed_tokens.weight": r_w(vocab, h),
        f"{prefix}.norm.weight": mx.ones((h,), dtype=mx.bfloat16),
    }
    dense_buf: dict[str, mx.array] = {}
    moe_buf: dict[str, mx.array] = {}

    for i in range(num_layers):
        lp = f"{prefix}.layers.{i}"
        is_full = layer_types[i] == "full_attention"
        is_shared = i >= first_kv_shared
        for nk in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ):
            keep_buf[f"{lp}.{nk}"] = mx.ones((h,), dtype=mx.bfloat16)
        keep_buf[f"{lp}.layer_scalar"] = mx.ones((1,), dtype=mx.bfloat16)
        keep_buf[f"{lp}.self_attn.q_norm.weight"] = mx.ones((head_dim,), dtype=mx.bfloat16)
        put_lin(dense_buf, f"{lp}.self_attn.q_proj", q_dim, h)
        if not is_shared:
            keep_buf[f"{lp}.self_attn.k_norm.weight"] = mx.ones((head_dim,), dtype=mx.bfloat16)
            put_lin(dense_buf, f"{lp}.self_attn.k_proj", kv_dim, h)
            if not (attention_k_eq_v and is_full and not include_v_proj_on_full):
                put_lin(dense_buf, f"{lp}.self_attn.v_proj", kv_dim, h)
        put_lin(dense_buf, f"{lp}.self_attn.o_proj", h, q_dim)
        put_lin(dense_buf, f"{lp}.mlp.gate_proj", inter, h)
        put_lin(dense_buf, f"{lp}.mlp.up_proj", inter, h)
        put_lin(dense_buf, f"{lp}.mlp.down_proj", h, inter)
        if enable_moe:
            keep_buf[f"{lp}.router.proj.weight"] = r_w(4, h)
            keep_buf[f"{lp}.router.scale"] = mx.ones((h,), dtype=mx.bfloat16)
            keep_buf[f"{lp}.router.per_expert_scale"] = mx.ones((4,), dtype=mx.bfloat16)
            keep_buf[f"{lp}.post_feedforward_layernorm_1.weight"] = mx.ones((h,), dtype=mx.bfloat16)
            keep_buf[f"{lp}.pre_feedforward_layernorm_2.weight"] = mx.ones((h,), dtype=mx.bfloat16)
            keep_buf[f"{lp}.post_feedforward_layernorm_2.weight"] = mx.ones((h,), dtype=mx.bfloat16)
            for pname, od, id_ in (("gate_proj", 128, h), ("up_proj", 128, h), ("down_proj", h, 128)):
                w3 = (mx.random.normal((4, od, id_)) * 0.04).astype(mx.bfloat16)
                stem = f"{lp}.experts.switch_glu.{pname}"
                if quantize_linears:
                    qw, qs, qb = mx.quantize(w3, group_size=64, bits=4)
                    moe_buf[f"{stem}.weight"] = qw
                    moe_buf[f"{stem}.scales"] = qs
                    moe_buf[f"{stem}.biases"] = qb
                else:
                    moe_buf[f"{stem}.weight"] = w3

    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (dst / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"vocab": {"<pad>": 0}}}), encoding="utf-8"
    )
    if split_replaced_shard:
        mx.save_safetensors(str(dst / "model-00001-keep.safetensors"), keep_buf)
        mx.save_safetensors(str(dst / "model-00002-dense.safetensors"), dense_buf)
        if moe_buf:
            mx.save_safetensors(str(dst / "model-00003-moe.safetensors"), moe_buf)
    else:
        mx.save_safetensors(str(dst / "model.safetensors"), {**keep_buf, **dense_buf, **moe_buf})
    return dst, set(keep_buf), set(dense_buf), set(moe_buf)


class _SpyDict(dict):
    def __init__(self, inner: dict[str, Any], accessed: list[str]) -> None:
        super().__init__(inner)
        self._accessed = accessed

    def __getitem__(self, key: str) -> Any:
        self._accessed.append(key)
        return super().__getitem__(key)


def _assert_models_bit_identical(a: FastGemma4Model, b: FastGemma4Model) -> None:
    ta = tree_flatten(a._eval_targets())
    tb = tree_flatten(b._eval_targets())
    assert len(ta) == len(tb)
    for (ka, va), (kb, vb) in zip(ta, tb):
        assert ka == kb
        assert va.dtype == vb.dtype and va.shape == vb.shape
        mx.eval(va, vb)  # guard: allow-eval
        if va.dtype == mx.bfloat16:
            assert np.array_equal(np.asarray(va.view(mx.uint16)), np.asarray(vb.view(mx.uint16))), ka
        else:
            assert np.array_equal(np.asarray(va), np.asarray(vb)), ka
    for i, (la, lb) in enumerate(zip(a.layers, b.layers)):
        assert la["k_eq_v"] == lb["k_eq_v"], f"layer {i} k_eq_v mismatch"
        assert ("q_proj_split" in la) == ("q_proj_split" in lb)
        assert ("kv_proj_only" in la) == ("kv_proj_only" in lb)


def _run_forward_u16(m: FastGemma4Model, toks: list[int]) -> np.ndarray:
    pkv = m.prefill_prefix([])
    cache = m.make_batch_cache(pkv, batch_size=1, doc_cap_full=16)
    lg = m.forward_step_ragged(mx.array([toks], dtype=mx.int32), cache, mx.array([0], dtype=mx.int32))
    lg_bf = lg.astype(mx.bfloat16)
    mx.eval(lg_bf)  # guard: allow-eval
    return np.asarray(lg_bf.view(mx.uint16))


@pytest.mark.parametrize(
    ("mode", "prefix", "quantize_linears"),
    [
        ("l5", "language_model.model", False),
        ("xort2", "model.language_model", True),
        ("xort3", "model", True),
    ],
)
def test_gemma4_dense_l5_and_xort_direct_load_skips_shards_and_matches_zero_ulp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    prefix: str,
    quantize_linears: bool,
) -> None:
    base_dir, keep_keys, dense_keys, _ = _write_gemma4_ckpt(
        tmp_path / f"base_{mode}",
        prefix=prefix,
        quantize_linears=quantize_linears,
        split_replaced_shard=True,
    )
    ref = FastGemma4Model(model_dir=base_dir, local_files_only=True, use_mpp=False, allow_mpp_on_apple10=False, ple_mmap=False)
    ov_dir = tmp_path / f"ov_{mode}"
    load_kw: dict[str, Any] = dict(model_dir=base_dir, local_files_only=True, use_mpp=False, allow_mpp_on_apple10=False, ple_mmap=False)
    if mode == "l5":
        save_l5_model_dir(ref, ov_dir, box_bits=4, input_transform="fwht64", alpha_grid=(3.50,), backend="simdgroup", in_place=True)
        load_kw.update(l5_dir=ov_dir, l5_backend="simdgroup")
        exp_cls: type[Any] = L5Linear
    elif mode == "xort2":
        save_xort_model_dir(ref, ov_dir, codec=XORT_CODEC_XORT2, L=12, n_alpha=1, in_place=True)
        load_kw.update(xort_dir=ov_dir)
        exp_cls = XortLinear
    else:
        save_xort_model_dir(ref, ov_dir, codec=XORT_CODEC_XORT3, L=12, n_alpha=1, in_place=True)
        load_kw.update(xort_dir=ov_dir)
        exp_cls = Xort3Linear

    opened: list[str] = []
    accessed: list[str] = []
    real_load = g4_mod.mx.load
    base_res = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        res = real_load(path, *args, **kwargs)
        if p.parent == base_res:
            opened.append(p.name)
            return _SpyDict(res, accessed)
        return res

    monkeypatch.setattr(g4_mod.mx, "load", spy_load)
    direct = FastGemma4Model(**load_kw)
    monkeypatch.setattr(g4_mod.mx, "load", real_load)

    assert opened == ["model-00001-keep.safetensors"]
    assert set(accessed) == keep_keys
    assert not any(k in accessed for k in dense_keys)
    assert isinstance(direct.layers[0]["qkv_proj"], exp_cls)
    assert isinstance(direct.layers[1]["q_proj_split"], exp_cls)
    assert isinstance(direct.layers[1]["kv_proj_only"], exp_cls)
    assert isinstance(direct.layers[2]["q_proj"], exp_cls)
    assert direct.layers[2]["qkv_proj"] is None
    _assert_models_bit_identical(direct, ref)
    assert np.array_equal(_run_forward_u16(direct, [2, 7, 15]), _run_forward_u16(ref, [2, 7, 15]))


@pytest.mark.parametrize("include_v_proj_on_full", [False, True])
def test_gemma4_keqv_preserved_and_disjoint_l5_plus_xort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_v_proj_on_full: bool,
) -> None:
    base_dir, keep_keys, _, _ = _write_gemma4_ckpt(
        tmp_path / f"base_keqv_{include_v_proj_on_full}",
        prefix="model",
        attention_k_eq_v=True,
        include_v_proj_on_full=include_v_proj_on_full,
        split_replaced_shard=False,
        seed=55,
    )
    ref = FastGemma4Model(model_dir=base_dir, local_files_only=True, use_mpp=False, allow_mpp_on_apple10=False, ple_mmap=False)
    l5_dir = tmp_path / "l5_l0"
    xort_dir = tmp_path / "xort_l1"
    save_l5_model_dir(ref, l5_dir, layers=[0], box_bits=4, input_transform="fwht64", alpha_grid=(3.50,), backend="simdgroup", in_place=False)
    save_xort_model_dir(ref, xort_dir, layers=[1], codec=XORT_CODEC_XORT3, L=12, n_alpha=1, in_place=False)
    install_l5_adapters_from_dir(ref, l5_dir, backend="simdgroup")
    install_xort_adapters_from_dir(ref, xort_dir)

    accessed: list[str] = []
    real_load = g4_mod.mx.load
    base_res = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        res = real_load(path, *args, **kwargs)
        if Path(path).resolve().parent == base_res:
            return _SpyDict(res, accessed)
        return res

    monkeypatch.setattr(g4_mod.mx, "load", spy_load)
    direct = FastGemma4Model(
        model_dir=base_dir,
        local_files_only=True,
        use_mpp=False,
        allow_mpp_on_apple10=False,
        ple_mmap=False,
        l5_dir=l5_dir,
        l5_backend="simdgroup",
        xort_dir=xort_dir,
    )
    monkeypatch.setattr(g4_mod.mx, "load", real_load)

    acc = set(accessed)
    assert keep_keys <= acc
    assert "model.layers.0.self_attn.q_proj.weight" not in acc
    assert "model.layers.1.self_attn.q_proj.weight" not in acc
    assert "model.layers.2.self_attn.q_proj.weight" in acc
    assert direct.layers[1]["k_eq_v"] is (not include_v_proj_on_full)
    _assert_models_bit_identical(direct, ref)
    assert np.array_equal(_run_forward_u16(direct, [1, 4]), _run_forward_u16(ref, [1, 4]))


@pytest.mark.parametrize("mode", ["l5", "xort"])
def test_gemma4_moe_direct_load_skips_experts_preserves_router(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    base_dir, keep_keys, _, moe_keys = _write_gemma4_ckpt(
        tmp_path / f"base_moe_{mode}",
        prefix="language_model.model",
        quantize_linears=True,
        enable_moe=True,
        split_replaced_shard=True,
        seed=73,
    )
    ref = FastGemma4Model(model_dir=base_dir, local_files_only=True, use_mpp=False, allow_mpp_on_apple10=False, ple_mmap=False)
    ov_dir = tmp_path / f"ov_moe_{mode}"
    load_kw: dict[str, Any] = dict(model_dir=base_dir, local_files_only=True, use_mpp=False, allow_mpp_on_apple10=False, ple_mmap=False)
    if mode == "l5":
        save_l5_model_dir(ref, ov_dir, box_bits=4, input_transform="fwht64", alpha_grid=(3.50,), backend="simdgroup", in_place=True)
        load_kw.update(l5_dir=ov_dir, l5_backend="simdgroup")
        exp_sw: type[Any] = FastL5SwitchGLUAdapter
    else:
        save_xort_model_dir(ref, ov_dir, codec=XORT_CODEC_XORT2, L=12, n_alpha=1, in_place=True)
        load_kw.update(xort_dir=ov_dir)
        exp_sw = FastXortSwitchGLUAdapter

    opened: list[str] = []
    accessed: list[str] = []
    real_load = g4_mod.mx.load
    base_res = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        res = real_load(path, *args, **kwargs)
        if p.parent == base_res:
            opened.append(p.name)
            return _SpyDict(res, accessed)
        return res

    monkeypatch.setattr(g4_mod.mx, "load", spy_load)
    direct = FastGemma4Model(**load_kw)
    monkeypatch.setattr(g4_mod.mx, "load", real_load)

    assert opened == ["model-00001-keep.safetensors"]
    assert set(accessed) == keep_keys
    assert not any(k in accessed for k in moe_keys)
    assert "language_model.model.layers.0.router.proj.weight" in accessed
    assert isinstance(direct.layers[0]["moe_experts"], exp_sw)
    assert direct.layers[0]["moe_experts"].act == "geglu"
    _assert_models_bit_identical(direct, ref)
    assert np.array_equal(_run_forward_u16(direct, [3, 9]), _run_forward_u16(ref, [3, 9]))


def test_gemma4_overlay_fail_closed_before_opening_base_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_dir, _, _, _ = _write_gemma4_ckpt(tmp_path / "base_err", split_replaced_shard=True, seed=91)
    opened: list[str] = []
    real_load = g4_mod.mx.load
    base_res = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        if Path(path).resolve().parent == base_res:
            opened.append(path)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(g4_mod.mx, "load", spy_load)
    common = dict(model_dir=base_dir, local_files_only=True, use_mpp=False, allow_mpp_on_apple10=False, ple_mmap=False)

    with pytest.raises(FileNotFoundError):
        FastGemma4Model(**common, xort_dir=tmp_path / "missing_xort")
    with pytest.raises(FileNotFoundError):
        FastGemma4Model(**common, l5_dir=tmp_path / "missing_l5")

    def mk_x(name: str, li: int, stems: list[str], **extra: Any) -> Path:
        d = tmp_path / name
        tensors: dict[str, mx.array] = {}
        for s in stems:
            tensors[f"{s}.packed"] = mx.zeros((4, 12), dtype=mx.uint32)
            tensors[f"{s}.meta"] = mx.zeros((4, 1), dtype=mx.uint32)
        rel = save_xort_layer_safetensors(d, li, tensors)
        payload = {"format_version": 1, "codec": "xort3_g128", "kind": "dense", "L": 12, "layer_files": {str(li): rel}, **extra}
        (d / "xort_manifest.json").write_text(json.dumps(payload), encoding="utf-8")
        return d

    def mk_l5(name: str, li: int, stems: list[str]) -> Path:
        d = tmp_path / name
        tensors = {f"{s}.fused": mx.zeros((4, 6), dtype=mx.uint32) for s in stems}
        rel = save_l5_layer_safetensors(d, li, tensors)
        write_l5_manifest(d, kind="dense", layer_files={li: rel})
        return d

    for bad_x in (
        mk_x("x_range", 9, ["layers.9.mlp.down_proj"]),
        mk_x("x_q_on_nonshared", 0, ["layers.0.self_attn.q_proj"]),
        mk_x("x_qkv_on_shared", 2, ["layers.2.self_attn.qkv_proj"]),
        mk_x("x_gate_unfused", 0, ["layers.0.mlp.gate_proj"]),
        mk_x("x_moe_on_dense", 0, ["layers.0.mlp.switch_mlp.gate_up_proj", "layers.0.mlp.switch_mlp.down_proj"], codec="xort_g128", kind="moe"),
        mk_x("x_protected", 0, ["layers.0.linear_attn.A_log"]),
    ):
        with pytest.raises(ValueError):
            FastGemma4Model(**common, xort_dir=bad_x)

    for bad_l5 in (
        mk_l5("l5_range", 9, ["layers.9.mlp.down_proj"]),
        mk_l5("l5_q_on_nonshared", 0, ["layers.0.self_attn.q_proj"]),
        mk_l5("l5_qkv_on_shared", 2, ["layers.2.self_attn.qkv_proj"]),
        mk_l5("l5_gate_unfused", 0, ["layers.0.mlp.gate_proj"]),
        mk_l5("l5_moe_on_dense", 0, ["layers.0.mlp.switch_mlp.gate_up_proj", "layers.0.mlp.switch_mlp.down_proj"]),
    ):
        with pytest.raises(ValueError):
            FastGemma4Model(**common, l5_dir=bad_l5)

    # Missing layer file and symlink escape fail closed for both overlays
    miss_x = mk_x("miss_x_sf", 0, ["layers.0.mlp.down_proj"])
    (miss_x / "layer_00.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        FastGemma4Model(**common, xort_dir=miss_x)
    miss_l5 = mk_l5("miss_l5_sf", 0, ["layers.0.mlp.down_proj"])
    next(miss_l5.glob("*.safetensors")).unlink()
    with pytest.raises(FileNotFoundError):
        FastGemma4Model(**common, l5_dir=miss_l5)

    sym_x = mk_x("sym_x_sf", 0, ["layers.0.mlp.down_proj"])
    real_x = tmp_path / "real_x.safetensors"
    (sym_x / "layer_00.safetensors").rename(real_x)
    (sym_x / "layer_00.safetensors").symlink_to(real_x)
    with pytest.raises(ValueError, match="Symlink"):
        FastGemma4Model(**common, xort_dir=sym_x)

    # Overlapping l5_dir + xort_dir
    with pytest.raises(ValueError, match="Conflicting l5_dir and xort_dir"):
        FastGemma4Model(
            **common,
            l5_dir=mk_l5("l5_ov", 0, ["layers.0.mlp.down_proj"]),
            xort_dir=mk_x("x_ov", 0, ["layers.0.mlp.down_proj"]),
        )

    assert opened == []


def test_gemma4_overlay_excludes_multimodal_towers_keeps_ple_lazy_and_allows_symlinked_base_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_gemma4.model as g4_m

    # Name dir with `qat-q4_0` so a stray `audio_tower.scales` would flip `has_any_scales` if not excluded.
    base_dir = tmp_path / "gemma4-qat-q4_0-mm"
    blobs_dir = tmp_path / "hf_blobs"
    base_dir.mkdir()
    blobs_dir.mkdir()

    _, _, _, _ = _write_gemma4_ckpt(
        base_dir, prefix="model", quantize_linears=False, split_replaced_shard=True, seed=131
    )
    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    cfg["text_config"]["hidden_size_per_layer_input"] = 64
    (base_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    h, vocab, ple_dim, num_layers = 128, 128, 64, 3
    ple_tensors: dict[str, mx.array] = {
        "model.embed_tokens_per_layer.weight": mx.ones((vocab, num_layers * ple_dim), dtype=mx.bfloat16) * 0.05,
        "model.per_layer_projection_norm.weight": mx.ones((ple_dim,), dtype=mx.bfloat16),
        "model.per_layer_model_projection.weight": mx.ones((num_layers * ple_dim, h), dtype=mx.bfloat16) * 0.01,
    }
    for i in range(num_layers):
        lp = f"model.layers.{i}"
        ple_tensors[f"{lp}.per_layer_input_gate.weight"] = mx.ones((ple_dim, h), dtype=mx.bfloat16) * 0.01
        ple_tensors[f"{lp}.per_layer_projection.weight"] = mx.ones((h, ple_dim), dtype=mx.bfloat16) * 0.01
        ple_tensors[f"{lp}.post_per_layer_input_norm.weight"] = mx.ones((h,), dtype=mx.bfloat16)
    # Mix a quantized multimodal tower tensor into the PLE shard AND add a multimodal-only shard.
    ple_tensors["model.embed_vision.patch.weight"] = mx.zeros((4, 4), dtype=mx.bfloat16)
    ple_tensors["model.audio_tower.enc.scales"] = mx.ones((4, 1), dtype=mx.bfloat16)
    mx.save_safetensors(str(base_dir / "model-00003-ple-mm.safetensors"), ple_tensors)
    mm_only = {
        "model.audio_tower.layers.0.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "model.multi_modal_projector.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "model.vision_model.blocks.0.scales": mx.ones((4, 1), dtype=mx.bfloat16),
    }
    mx.save_safetensors(str(base_dir / "model-00004-mm-only.safetensors"), mm_only)

    # Symlink base shards into `hf_blobs/` (HF Hub snapshot layout) — must still load cleanly.
    for sf_name in ("model-00001-keep.safetensors", "model-00002-dense.safetensors"):
        blob = blobs_dir / sf_name
        (base_dir / sf_name).rename(blob)
        (base_dir / sf_name).symlink_to(blob)

    # Partial XORT overlay on layer 0 only (leaves layers 1-2 base weights to exercise per-layer materialization).
    ref = FastGemma4Model(model_dir=base_dir, local_files_only=True, use_mpp=False, allow_mpp_on_apple10=False, ple_mmap=False)
    xort_dir = tmp_path / "xort_partial_mm"
    save_xort_model_dir(ref, xort_dir, layers=[0], codec=XORT_CODEC_XORT3, L=12, n_alpha=1, in_place=True)

    # Also build a minimal PLE memmap sidecar so `embed_tokens_per_layer` stays un-materialized via sidecar path.
    opened: list[str] = []
    accessed: list[str] = []
    eval_shapes_during_load: list[tuple[int, ...]] = []
    real_load = g4_m.mx.load
    real_eval = g4_m.mx.eval
    base_res = base_dir.resolve()
    blobs_res = blobs_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path)
        res = real_load(path, *args, **kwargs)
        if p.parent.resolve() in (base_res, blobs_res):
            opened.append(p.name)
            return _SpyDict(res, accessed)
        return res

    in_shard_loop = [True]

    def spy_eval(*args: Any, **kwargs: Any) -> Any:
        if in_shard_loop[0]:
            for _, a in tree_flatten(args):
                if isinstance(a, mx.array):
                    eval_shapes_during_load.append(tuple(int(d) for d in a.shape))
        return real_eval(*args, **kwargs)

    # Write a sidecar so `ple_mmap=True` pops `embed_tokens_per_layer.weight` without ever eval'ing it.
    np.zeros((vocab, num_layers * ple_dim), dtype=np.int8).tofile(base_dir / "embed_tokens_per_layer_i8.bin")
    np.ones((vocab,), dtype=np.float16).tofile(base_dir / "embed_tokens_per_layer_scales.bin")
    (base_dir / "embed_tokens_per_layer_i8.json").write_text(
        json.dumps(
            {
                "shape": [vocab, num_layers * ple_dim],
                "dtype": "int8",
                "data_file": "embed_tokens_per_layer_i8.bin",
                "scales_file": "embed_tokens_per_layer_scales.bin",
                "scales_dtype": "float16",
                "scale_mode": "per_row_fp16",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(g4_m.mx, "load", spy_load)
    monkeypatch.setattr(g4_m.mx, "eval", spy_eval)
    direct = FastGemma4Model(
        model_dir=base_dir,
        local_files_only=True,
        use_mpp=False,
        allow_mpp_on_apple10=False,
        ple_mmap=True,
        xort_dir=xort_dir,
    )
    in_shard_loop[0] = False
    monkeypatch.setattr(g4_m.mx, "load", real_load)
    monkeypatch.setattr(g4_m.mx, "eval", real_eval)

    assert "model-00004-mm-only.safetensors" not in opened
    assert "model.embed_vision.patch.weight" not in accessed
    assert "model.audio_tower.enc.scales" not in accessed
    assert "model.layers.0.mlp.down_proj.weight" not in accessed
    assert "model.layers.1.mlp.down_proj.weight" in accessed
    assert direct.ple_mmap_enabled is True
    # Because `audio_tower.scales` was excluded, `has_any_scales` stayed False and `qat-q4_0` auto-quantized base linears identically to `ref`.
    import mlx.nn as nn

    assert (vocab, num_layers * ple_dim) not in eval_shapes_during_load
    assert isinstance(ref.layers[1]["down_proj"], nn.QuantizedLinear)
    assert isinstance(direct.layers[1]["down_proj"], nn.QuantizedLinear)
    assert isinstance(direct.layers[0]["down_proj"], Xort3Linear)

