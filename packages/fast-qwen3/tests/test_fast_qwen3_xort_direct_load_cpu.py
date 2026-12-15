"""100% CPU-only unit tests for zero-spike shard-skipping `xort_dir` loading in `fast-qwen3` (fs-cjbb)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import fast_qwen3._l5_loader as loader_mod
from fast_qwen3.engine import FastQwen3Engine
from fast_qwen3.model import FastQwen3Model, Qwen3Config
from fast_qwen3.tokenizer import FastQwen3Tokenizer
from fast_shared.l5_io import install_l5_adapters_from_dir, save_l5_model_dir
from fast_shared.xort_io import (
    XORT_CODEC_XORT2,
    XORT_CODEC_XORT3,
    Xort3Linear,
    XortLinear,
    install_xort_adapters_from_dir,
    save_xort_layer_safetensors,
    save_xort_model_dir,
)
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel


@pytest.fixture(autouse=True)
def _force_cpu() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _tiny_cfg(
    *,
    attention_bias: bool = False,
    is_moe: bool = False,
    tie_word_embeddings: bool = True,
) -> Qwen3Config:
    kw: dict[str, Any] = dict(
        model_type="qwen3_5_moe_text" if is_moe else "qwen3_5_text",
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        vocab_size=128,
        tie_word_embeddings=tie_word_embeddings,
        full_attention_interval=2,
        layer_types=("linear_attention", "full_attention"),
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        attention_bias=attention_bias,
    )
    if is_moe:
        kw.update(
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
        )
    return Qwen3Config(**kw)


def _make_weights(
    cfg: Qwen3Config,
    *,
    seed: int = 31,
    quantize_linears: bool = False,
) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
    mx.random.seed(seed)
    h = cfg.hidden_size
    v = cfg.vocab_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    conv_dim = 2 * k_dim + v_dim
    pfx = "language_model.model."

    def r_w(out_d: int, in_d: int) -> mx.array:
        return (mx.random.normal((out_d, in_d)) * 0.05).astype(mx.bfloat16)

    def r_n(dim: int) -> mx.array:
        return (mx.ones((dim,), dtype=mx.bfloat16) + (mx.random.normal((dim,)) * 0.02).astype(mx.bfloat16))

    def put_lin(dst: dict[str, mx.array], stem: str, out_d: int, in_d: int, *, bias: bool = False) -> None:
        w = r_w(out_d, in_d)
        if quantize_linears and in_d % 64 == 0:
            qw, qs, qb = mx.quantize(w, group_size=64, bits=4)
            dst[f"{stem}.weight"] = qw
            dst[f"{stem}.scales"] = qs
            dst[f"{stem}.biases"] = qb
        else:
            dst[f"{stem}.weight"] = w
        if bias:
            dst[f"{stem}.bias"] = (mx.random.normal((out_d,)) * 0.02).astype(mx.bfloat16)

    non_lin: dict[str, mx.array] = {
        f"{pfx}embed_tokens.weight": r_w(v, h),
        f"{pfx}norm.weight": r_n(h),
    }
    if not cfg.tie_word_embeddings:
        non_lin["language_model.lm_head.weight"] = r_w(v, h)
    lin: dict[str, mx.array] = {}
    for i in range(cfg.num_hidden_layers):
        lpx = f"{pfx}layers.{i}"
        non_lin[f"{lpx}.input_layernorm.weight"] = r_n(h)
        non_lin[f"{lpx}.post_attention_layernorm.weight"] = r_n(h)
        if cfg.layer_types[i] == "linear_attention":
            gpx = f"{lpx}.linear_attn"
            put_lin(lin, f"{gpx}.in_proj_qkv", conv_dim, h)
            put_lin(lin, f"{gpx}.in_proj_z", v_dim, h)
            put_lin(lin, f"{gpx}.in_proj_b", cfg.linear_num_value_heads, h)
            put_lin(lin, f"{gpx}.in_proj_a", cfg.linear_num_value_heads, h)
            put_lin(lin, f"{gpx}.out_proj", h, v_dim)
            non_lin[f"{gpx}.conv1d.weight"] = (mx.random.normal((conv_dim, 1, cfg.linear_conv_kernel_dim)) * 0.04).astype(mx.bfloat16)
            non_lin[f"{gpx}.dt_bias"] = mx.ones((cfg.linear_num_value_heads,), dtype=mx.bfloat16) * 0.5
            non_lin[f"{gpx}.A_log"] = mx.zeros((cfg.linear_num_value_heads,), dtype=mx.bfloat16)
            non_lin[f"{gpx}.norm.weight"] = mx.ones((cfg.linear_value_head_dim,), dtype=mx.bfloat16)
        else:
            apx = f"{lpx}.self_attn"
            put_lin(lin, f"{apx}.q_proj", 2 * q_dim, h, bias=cfg.attention_bias)
            put_lin(lin, f"{apx}.k_proj", kv_dim, h, bias=cfg.attention_bias)
            put_lin(lin, f"{apx}.v_proj", kv_dim, h, bias=cfg.attention_bias)
            put_lin(lin, f"{apx}.o_proj", h, q_dim, bias=cfg.attention_bias)
            non_lin[f"{apx}.q_norm.weight"] = r_n(cfg.head_dim)
            non_lin[f"{apx}.k_norm.weight"] = r_n(cfg.head_dim)
        mpx = f"{lpx}.mlp"
        if cfg.is_moe:
            non_lin[f"{mpx}.gate.weight"] = r_w(cfg.num_experts, h)
            non_lin[f"{mpx}.shared_expert_gate.weight"] = r_w(1, h)
            non_lin[f"{mpx}.switch_mlp.gate_proj.weight"] = (mx.random.normal((cfg.num_experts, cfg.moe_intermediate_size, h)) * 0.04).astype(mx.bfloat16)
            non_lin[f"{mpx}.switch_mlp.up_proj.weight"] = (mx.random.normal((cfg.num_experts, cfg.moe_intermediate_size, h)) * 0.04).astype(mx.bfloat16)
            non_lin[f"{mpx}.switch_mlp.down_proj.weight"] = (mx.random.normal((cfg.num_experts, h, cfg.moe_intermediate_size)) * 0.04).astype(mx.bfloat16)
            sh_i = int(cfg.shared_expert_intermediate_size)
            put_lin(lin, f"{mpx}.shared_expert.gate_proj", sh_i, h)
            put_lin(lin, f"{mpx}.shared_expert.up_proj", sh_i, h)
            put_lin(lin, f"{mpx}.shared_expert.down_proj", h, sh_i)
        else:
            put_lin(lin, f"{mpx}.gate_proj", inter, h)
            put_lin(lin, f"{mpx}.up_proj", inter, h)
            put_lin(lin, f"{mpx}.down_proj", h, inter)
    return non_lin, lin


def _write_ckpt(base_dir: Path, cfg: Qwen3Config, shards: dict[str, dict[str, mx.array]]) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = {"text_config": asdict(cfg)}
    raw_cfg["text_config"]["layer_types"] = list(cfg.layer_types)
    (base_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    for fname, tensors in shards.items():
        mx.save_safetensors(str(base_dir / fname), tensors)


def _make_tok(base_dir: Path, vocab_size: int = 128) -> FastQwen3Tokenizer:
    vocab: dict[str, int] = {}
    for ch in sorted(ByteLevel.alphabet())[: max(1, vocab_size - 5)]:
        vocab.setdefault(ch, len(vocab))
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder(add_prefix_space=False)
    tok.add_special_tokens(
        [AddedToken(t, special=True) for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")]
    )
    tp = base_dir / "tokenizer.json"
    tok.save(str(tp))
    return FastQwen3Tokenizer(tp, full_vocab_size=vocab_size)


class _SpyDict(dict):
    def __init__(self, inner: dict[str, Any], accessed: list[str]) -> None:
        super().__init__(inner)
        self._accessed = accessed

    def __getitem__(self, key: str) -> Any:
        self._accessed.append(key)
        return super().__getitem__(key)


def _bf16_u16(arr: mx.array) -> np.ndarray:
    a = arr.astype(mx.bfloat16)
    mx.eval(a)  # guard: allow-eval
    return np.asarray(a.view(mx.uint16))


@pytest.mark.parametrize(
    ("codec", "expected_cls"),
    [(XORT_CODEC_XORT2, XortLinear), (XORT_CODEC_XORT3, Xort3Linear)],
)
def test_qwen3_xort_direct_load_skips_shards_zero_ulp_and_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    codec: str,
    expected_cls: type[nn.Module],
) -> None:
    cfg = _tiny_cfg()
    non_lin, lin = _make_weights(cfg, seed=71)
    vis = {"model.visual.patch_embed.weight": mx.zeros((4, 4), dtype=mx.bfloat16)}
    base_dir = tmp_path / f"base_{codec}"
    xort_dir = tmp_path / f"xort_{codec}"
    _write_ckpt(
        base_dir,
        cfg,
        {
            "model-00001-of-00003.safetensors": non_lin,
            "model-00002-of-00003.safetensors": lin,
            "model-00003-of-00003.safetensors": vis,
        },
    )
    tok = _make_tok(base_dir, vocab_size=cfg.vocab_size)

    ref, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    assert ref._xort_dir is None and ref._xort_load_stats is None
    save_xort_model_dir(ref, xort_dir, codec=codec, L=12, n_alpha=1, in_place=True)

    opened_base: list[str] = []
    accessed_base: list[str] = []
    real_load = loader_mod.mx.load
    base_res = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        res = real_load(path, *args, **kwargs)
        if p.parent == base_res:
            opened_base.append(p.name)
            return _SpyDict(res, accessed_base)
        return res

    monkeypatch.setattr(loader_mod.mx, "load", spy_load)
    direct, _ = FastQwen3Model.from_pretrained(
        base_dir, xort_dir=xort_dir, load_mtp_tensors=False, enable_mpp_linear=False
    )
    assert opened_base == ["model-00001-of-00003.safetensors"]
    assert set(accessed_base) == set(non_lin.keys())
    assert not any(k in accessed_base for k in lin)
    assert isinstance(direct.layers[0].mlp.down_proj, expected_cls)
    assert direct._xort_dir == xort_dir.resolve()
    assert direct._xort_load_stats is not None
    assert direct._xort_load_stats["codec"] == codec
    assert direct._xort_load_stats["skipped_base_linear_tensor_count"] == len(lin)

    toks_b1 = mx.array([[3, 11, 27]], dtype=mx.int32)
    toks_b2 = mx.array([[3, 11], [5, 19]], dtype=mx.int32)
    assert np.array_equal(_bf16_u16(direct(toks_b1)), _bf16_u16(ref(toks_b1)))
    assert np.array_equal(_bf16_u16(direct(toks_b2)), _bf16_u16(ref(toks_b2)))

    # Engine direct pass-through (model=None) skips linear shard
    opened_base.clear()
    accessed_base.clear()
    with FastQwen3Engine(
        model_dir=base_dir, tokenizer=tok, mtp_drafter=False, xort_dir=xort_dir, warmup=False
    ) as eng:
        assert opened_base == ["model-00001-of-00003.safetensors"]
        assert eng._xort_dir == xort_dir.resolve()
        assert np.array_equal(_bf16_u16(eng.model(toks_b1)), _bf16_u16(ref(toks_b1)))

    # Prebuilt model still installs xort_dir cleanly
    monkeypatch.setattr(loader_mod.mx, "load", real_load)
    prebuilt, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    with FastQwen3Engine(
        model=prebuilt, tokenizer=tok, mtp_drafter=False, xort_dir=xort_dir, warmup=False
    ) as eng_pre:
        assert eng_pre._xort_dir == xort_dir.resolve()
        assert isinstance(eng_pre.model.layers[0].mlp.down_proj, expected_cls)
        assert np.array_equal(_bf16_u16(eng_pre.model(toks_b1)), _bf16_u16(ref(toks_b1)))

    # Prebuilt model already loaded with the same xort_dir (via symlink alias) skips double-install
    import fast_shared.xort_io as xort_io_mod

    xort_alias = tmp_path / f"xort_alias_{codec}"
    xort_alias.symlink_to(xort_dir, target_is_directory=True)
    def _forbid_install(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("install_xort_adapters_from_dir must not run twice for same xort_dir")

    monkeypatch.setattr(xort_io_mod, "install_xort_adapters_from_dir", _forbid_install)
    with FastQwen3Engine(
        model=direct, tokenizer=tok, mtp_drafter=False, xort_dir=xort_alias, warmup=False
    ) as eng_same:
        assert eng_same._xort_dir == xort_dir.resolve()


def test_qwen3_xort_quantized_mixed_shard_bias_fallback_and_disjoint_l5(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_cfg(attention_bias=True)
    non_lin, lin = _make_weights(cfg, seed=83, quantize_linears=True)
    base_dir = tmp_path / "base_q4"
    _write_ckpt(base_dir, cfg, {"model.safetensors": {**non_lin, **lin}})

    ref, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    xort_dir = tmp_path / "xort_l1"
    save_xort_model_dir(ref, xort_dir, layers=[1], codec=XORT_CODEC_XORT3, n_alpha=1, in_place=False)

    # Drop q_proj.bias from overlay so fallback_bias MUST come from base shard while k_proj.bias stays skipped
    sf_p = xort_dir / "layer_01.safetensors"
    ov_tensors = dict(mx.load(str(sf_p)))
    ov_tensors.pop("layers.1.self_attn.q_proj.bias")
    mx.eval(*ov_tensors.values())  # guard: allow-eval
    mx.save_safetensors(str(sf_p), ov_tensors)

    # Disjoint L5 on layer 0
    l5_dir = tmp_path / "l5_l0"
    save_l5_model_dir(
        ref, l5_dir, layers=[0], box_bits=4, input_transform="fwht64", alpha_grid=(3.50,), backend="simdgroup", in_place=False
    )
    install_l5_adapters_from_dir(ref, l5_dir, backend="simdgroup")
    install_xort_adapters_from_dir(ref, xort_dir)

    accessed_base: list[str] = []
    real_load = loader_mod.mx.load
    base_res = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        res = real_load(path, *args, **kwargs)
        if p.parent == base_res:
            return _SpyDict(res, accessed_base)
        return res

    monkeypatch.setattr(loader_mod.mx, "load", spy_load)
    direct, _ = FastQwen3Model.from_pretrained(
        base_dir,
        l5_dir=l5_dir,
        l5_backend="simdgroup",
        xort_dir=xort_dir,
        load_mtp_tensors=False,
        enable_mpp_linear=False,
    )
    monkeypatch.setattr(loader_mod.mx, "load", real_load)

    acc = set(accessed_base)
    assert set(non_lin.keys()) <= acc
    assert "language_model.model.layers.1.self_attn.q_proj.bias" in acc
    assert "language_model.model.layers.1.self_attn.k_proj.bias" not in acc
    for suf in (".weight", ".scales", ".biases"):
        assert f"language_model.model.layers.1.self_attn.q_proj{suf}" not in acc
        assert f"language_model.model.layers.1.mlp.down_proj{suf}" not in acc
        assert f"language_model.model.layers.0.linear_attn.in_proj_qkv{suf}" not in acc
    assert "language_model.model.layers.0.linear_attn.A_log" in acc
    assert "language_model.model.layers.0.linear_attn.dt_bias" in acc
    assert "language_model.model.layers.0.linear_attn.conv1d.weight" in acc

    toks = mx.array([[4, 9, 17]], dtype=mx.int32)
    assert np.array_equal(_bf16_u16(direct(toks)), _bf16_u16(ref(toks)))


def test_qwen3_moe_shared_expert_skip_and_preserve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_cfg(is_moe=True)
    non_lin, lin = _make_weights(cfg, seed=97, quantize_linears=True)
    base_dir = tmp_path / "base_moe"
    _write_ckpt(base_dir, cfg, {"model.safetensors": {**non_lin, **lin}})

    ref_with, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    xort_with = tmp_path / "xort_with_sh"
    save_xort_model_dir(ref_with, xort_with, layers=[0], codec=XORT_CODEC_XORT3, include_shared_expert=True, n_alpha=1, in_place=True)

    ref_no, _ = FastQwen3Model.from_pretrained(base_dir, load_mtp_tensors=False, enable_mpp_linear=False)
    xort_no = tmp_path / "xort_no_sh"
    save_xort_model_dir(ref_no, xort_no, layers=[0], codec=XORT_CODEC_XORT3, include_shared_expert=False, n_alpha=1, in_place=True)

    real_load = loader_mod.mx.load
    base_res = base_dir.resolve()
    toks = mx.array([[1, 6]], dtype=mx.int32)

    for xdir, ref, expect_sh_skipped in ((xort_with, ref_with, True), (xort_no, ref_no, False)):
        accessed: list[str] = []

        def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
            p = Path(path).resolve()
            res = real_load(path, *args, **kwargs)
            if p.parent == base_res:
                return _SpyDict(res, accessed)
            return res

        monkeypatch.setattr(loader_mod.mx, "load", spy_load)
        direct, _ = FastQwen3Model.from_pretrained(
            base_dir, xort_dir=xdir, load_mtp_tensors=False, enable_mpp_linear=False
        )
        monkeypatch.setattr(loader_mod.mx, "load", real_load)
        acc = set(accessed)
        assert "language_model.model.layers.0.mlp.gate.weight" in acc
        assert "language_model.model.layers.0.mlp.shared_expert_gate.weight" in acc
        assert "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight" in acc
        sh_key = "language_model.model.layers.0.mlp.shared_expert.down_proj.weight"
        assert (sh_key not in acc) is expect_sh_skipped
        assert np.array_equal(_bf16_u16(direct(toks)), _bf16_u16(ref(toks)))


def test_qwen3_xort_fail_closed_before_opening_base_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_cfg()
    non_lin, lin = _make_weights(cfg, seed=109)
    base_dir = tmp_path / "base_err"
    _write_ckpt(base_dir, cfg, {"model.safetensors": {**non_lin, **lin}})

    opened_base: list[str] = []
    real_load = loader_mod.mx.load
    base_res = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        if Path(path).resolve().parent == base_res:
            opened_base.append(path)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(loader_mod.mx, "load", spy_load)

    with pytest.raises(FileNotFoundError):
        FastQwen3Model.from_pretrained(base_dir, xort_dir=tmp_path / "missing")

    def mk_bad(name: str, li: int, tensors: dict[str, mx.array], **extra: Any) -> Path:
        d = tmp_path / name
        rel = save_xort_layer_safetensors(d, li, tensors)
        payload = {"format_version": 1, "codec": "xort3_g128", "kind": "dense", "L": 12, "layer_files": {str(li): rel}, **extra}
        (d / "xort_manifest.json").write_text(json.dumps(payload), encoding="utf-8")
        return d

    pair_q0 = {
        "layers.0.self_attn.q_proj.packed": mx.zeros((4, 12), dtype=mx.uint32),
        "layers.0.self_attn.q_proj.meta": mx.zeros((4, 1), dtype=mx.uint32),
    }
    pair_d9 = {
        "layers.9.mlp.down_proj.packed": mx.zeros((4, 12), dtype=mx.uint32),
        "layers.9.mlp.down_proj.meta": mx.zeros((4, 1), dtype=mx.uint32),
    }
    pair_d0 = {
        "layers.0.mlp.down_proj.packed": mx.zeros((4, 12), dtype=mx.uint32),
        "layers.0.mlp.down_proj.meta": mx.zeros((4, 1), dtype=mx.uint32),
    }
    pair_sw0 = {
        "layers.0.mlp.switch_mlp.gate_up_proj.packed": mx.zeros((2, 4, 12), dtype=mx.uint32),
        "layers.0.mlp.switch_mlp.gate_up_proj.meta": mx.zeros((2, 4, 1), dtype=mx.uint32),
        "layers.0.mlp.switch_mlp.down_proj.packed": mx.zeros((2, 4, 12), dtype=mx.uint32),
        "layers.0.mlp.switch_mlp.down_proj.meta": mx.zeros((2, 4, 1), dtype=mx.uint32),
    }
    for bad_dir in (
        mk_bad("bad_range", 9, pair_d9),
        mk_bad("bad_wrong_attn", 0, pair_q0),
        mk_bad("bad_moe_kind", 0, pair_sw0, codec="xort_g128", kind="moe"),
        mk_bad("bad_unpaired", 0, {"layers.0.mlp.down_proj.packed": mx.zeros((4, 12), dtype=mx.uint32)}),
        mk_bad("bad_protected", 0, {"layers.0.linear_attn.A_log.packed": mx.zeros((4, 12), dtype=mx.uint32), "layers.0.linear_attn.A_log.meta": mx.zeros((4, 1), dtype=mx.uint32)}),
    ):
        with pytest.raises(ValueError):
            FastQwen3Model.from_pretrained(base_dir, xort_dir=bad_dir)

    miss_sf = mk_bad("miss_sf", 0, pair_d0)
    (miss_sf / "layer_00.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        FastQwen3Model.from_pretrained(base_dir, xort_dir=miss_sf)

    # Overlapping l5_dir + xort_dir
    from fast_shared.l5_io import save_l5_layer_safetensors, write_l5_manifest

    l5_ov = tmp_path / "l5_ov"
    rel_l5 = save_l5_layer_safetensors(l5_ov, 0, {"layers.0.mlp.down_proj.fused": mx.zeros((4, 6), dtype=mx.uint32)})
    write_l5_manifest(l5_ov, kind="dense", layer_files={0: rel_l5})
    with pytest.raises(ValueError, match="Conflicting l5_dir and xort_dir"):
        FastQwen3Model.from_pretrained(base_dir, l5_dir=l5_ov, xort_dir=mk_bad("x_ov", 0, pair_d0))

    assert opened_base == []
