"""100% CPU-only unit tests for fs-565t Part A: `hc.py` non-affine packed guard and dense `l5_dir` loading.

Strictly forces `mx.set_default_device(mx.cpu)` across every test so Metal GPU is never touched.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

import fast_qwen4._checkpoint as ckpt_mod
from fast_qwen4 import Qwen4Config, Qwen4LanguageModel, load_qwen4_model
from fast_qwen4.hc import (
    Qwen4GatedResidual,
    _exact_linear,
    _linear_rows,
    _pack_into,
    _pack_projections,
    _project,
)
from fast_qwen4.model import _SwitchGLU
from fast_shared.kv_quant import SpecBucketedLinearGroup
from fast_shared.l5_d8 import (
    L5_D8_CODEC_4BPW,
    L5D8Linear,
    quantize_l5_d8_layer_weights,
)
from fast_shared.l5_io import (
    L5LayerManifest,
    load_l5_layer_tensors,
    load_l5_linear,
    save_l5_layer_safetensors,
    write_l5_manifest,
)
from fast_shared.l5_metal import (
    FastL5SwitchGLUAdapter,
    L5Linear,
    quantize_l5_layer_weights,
)
from fast_shared.xort_io import (
    XORT_CODEC_XORT2,
    FastXortSwitchGLUAdapter,
    Xort3Linear,
    XortLinear,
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


def _bf16_u16(arr: mx.array) -> np.ndarray:
    a = arr.astype(mx.bfloat16)
    mx.eval(a)  # guard: allow-eval
    return np.asarray(a.view(mx.uint16))


def _make_dense_linear(
    in_dim: int, out_dim: int, *, bias: bool = False, seed: int = 0
) -> nn.Linear:
    mx.random.seed(seed)
    lin = nn.Linear(in_dim, out_dim, bias=bias)
    lin.weight = (mx.random.normal((out_dim, in_dim)) * 0.08).astype(mx.bfloat16)
    if bias:
        lin.bias = (mx.random.normal((out_dim,)) * 0.02).astype(mx.bfloat16)
    return lin


def _make_quant_linear(
    in_dim: int, out_dim: int, *, bits: int, group_size: int = 64, seed: int = 0
) -> nn.QuantizedLinear:
    base = _make_dense_linear(in_dim, out_dim, bias=False, seed=seed)
    return nn.QuantizedLinear.from_linear(base, group_size=group_size, bits=bits)


def _make_non_affine_pair(
    kind: str, *, in_dim: int = 128, out_a: int = 16, out_b: int = 24, seed: int = 10
) -> tuple[nn.Module, nn.Module]:
    la = _make_dense_linear(in_dim, out_a, seed=seed)
    lb = _make_dense_linear(in_dim, out_b, seed=seed + 1)
    if kind == "xort":
        return (
            XortLinear.from_linear(la, L=12, n_alpha=1),
            XortLinear.from_linear(lb, L=12, n_alpha=1),
        )
    if kind == "xort3":
        return (
            Xort3Linear.from_linear(la, n_alpha=1),
            Xort3Linear.from_linear(lb, n_alpha=1),
        )
    if kind == "l5":
        return (
            L5Linear.from_linear(
                la,
                box_bits=4,
                input_transform="fwht64",
                backend="simdgroup",
                alpha_grid=(3.50,),
            ),
            L5Linear.from_linear(
                lb,
                box_bits=4,
                input_transform="fwht64",
                backend="simdgroup",
                alpha_grid=(3.50,),
            ),
        )
    if kind == "l5_d8":
        return (
            L5D8Linear.from_linear(
                la,
                bpw=4,
                input_transform="fwht64",
                backend="simdgroup",
                encoder_mode="fast",
            ),
            L5D8Linear.from_linear(
                lb,
                bpw=4,
                input_transform="fwht64",
                backend="simdgroup",
                encoder_mode="fast",
            ),
        )
    raise AssertionError(f"Unknown kind: {kind}")


def _assert_close_bf16(got: mx.array, ref: mx.array, *, max_ulp: int = 1) -> None:
    g_u = _bf16_u16(got)
    r_u = _bf16_u16(ref)
    assert g_u.shape == r_u.shape
    assert got.dtype == ref.dtype
    if max_ulp == 0:
        assert np.array_equal(g_u, r_u)
        return
    diff = np.abs(g_u.astype(np.int32) - r_u.astype(np.int32))
    assert int(diff.max()) <= max_ulp if diff.size else True


class _ProtoBucketLinear(nn.Module):
    """Custom `BucketableLinear` without `.weight` and not in `_BUCKETABLE_REGISTRY`."""

    def __init__(self, mat: mx.array) -> None:
        super().__init__()
        self.payload = mat

    @property
    def out_features(self) -> int:
        return int(self.payload.shape[0])

    def bucket_spec_key(self) -> tuple[Any, ...]:
        return ("proto_test", int(self.payload.shape[1]), str(self.payload.dtype))

    @classmethod
    def concat_bucket(cls, mods: Sequence[_ProtoBucketLinear]) -> _ProtoBucketLinear:
        return cls(mx.contiguous(mx.concatenate([m.payload for m in mods], axis=0)))

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.payload.T


class _BrokenConcatProtoLinear(_ProtoBucketLinear):
    @classmethod
    def concat_bucket(cls, mods: Sequence[_ProtoBucketLinear]) -> _ProtoBucketLinear:
        raise TypeError("intentional internal concat TypeError")


class _UnregisteredNonAffine(nn.Module):
    """Custom non-affine `nn.Module` exposing neither `.weight` nor `BucketableLinear`."""

    def __init__(self, mat: mx.array) -> None:
        super().__init__()
        self.table = mat
        self.call_shapes: list[tuple[int, ...]] = []

    def __call__(self, x: mx.array) -> mx.array:
        self.call_shapes.append(tuple(int(d) for d in x.shape))
        return x @ self.table.T


class _BiasOffsetSubLinear(nn.Linear):
    """`nn.Linear` subclass overriding `__call__`; must never be bypassed or merged."""

    def __init__(self, in_dim: int, out_dim: int, offset: float) -> None:
        super().__init__(in_dim, out_dim, bias=False)
        self.weight = mx.zeros((out_dim, in_dim), dtype=mx.bfloat16)
        self._offset = offset

    def __call__(self, x: mx.array) -> mx.array:
        return super().__call__(x) + mx.array(self._offset, dtype=x.dtype)


class _SpyDict(dict):
    def __init__(self, inner: dict[str, Any], accessed: list[str]) -> None:
        super().__init__(inner)
        self._accessed = accessed

    def __getitem__(self, key: str) -> Any:
        self._accessed.append(key)
        return super().__getitem__(key)


def _tiny_qwen4_cfg(
    *,
    num_experts: int = 4,
    top_k: int = 2,
    attention_bias: bool = False,
) -> Qwen4Config:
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
        attention_bias=attention_bias,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_budget=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        eos_token_id=0,
        bos_token_id=0,
        tie_word_embeddings=False,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )


def _save_three_shard_base(
    base_dir: Path,
    cfg: Qwen4Config,
    *,
    dense_shard_stems: set[str],
    quantize_stems: set[str] | None = None,
    extra_keys: dict[str, mx.array] | None = None,
    seed: int = 97,
) -> tuple[str, str, str, dict[str, mx.array]]:
    """Save 3 base shards: shared/protected, MoE-only, and replaced-dense-only."""
    base_dir.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)
    model = Qwen4LanguageModel(cfg)
    model.apply(
        lambda w: (mx.random.normal(w.shape) * 0.06).astype(mx.bfloat16)
        if w.dtype == mx.float32  # guard: allow-fp32
        else w
    )
    params = dict(tree_flatten(model.parameters()))
    raw_weights = dict(params)
    params["layers.0.linear_attn.conv1d.weight"] = params[
        "layers.0.linear_attn.conv1d.weight"
    ].swapaxes(1, 2)

    quant = {"group_size": 64, "bits": 4}
    q_stems = quantize_stems or set()
    shared_shard: dict[str, mx.array] = {}
    moe_shard: dict[str, mx.array] = {}
    dense_shard: dict[str, mx.array] = {}

    for li in range(cfg.num_hidden_layers):
        gu = params.pop(f"layers.{li}.mlp.switch_mlp.gate_up_proj.weight")
        dn = params.pop(f"layers.{li}.mlp.switch_mlp.down_proj.weight")
        gate, up = mx.split(gu, 2, axis=-2)
        for pname, tensor in (("gate_proj", gate), ("up_proj", up), ("down_proj", dn)):
            qw, qs, qb = mx.quantize(tensor, group_size=64, bits=4)
            bk = f"language_model.model.layers.{li}.mlp.switch_mlp.{pname}"
            moe_shard[f"{bk}.weight"] = qw
            moe_shard[f"{bk}.scales"] = qs
            moe_shard[f"{bk}.biases"] = qb

    for k, arr in sorted(params.items()):
        fk = f"language_model.model.{k}"
        if k.endswith(".weight"):
            stem = k[: -len(".weight")]
            target = dense_shard if stem in dense_shard_stems else shared_shard
            if stem in q_stems and int(arr.shape[-1]) % 64 == 0:
                qw, qs, qb = mx.quantize(arr, group_size=64, bits=4)
                fstem = f"language_model.model.{stem}"
                target[f"{fstem}.weight"] = qw
                target[f"{fstem}.scales"] = qs
                target[f"{fstem}.biases"] = qb
                continue
            target[fk] = arr
        else:
            shared_shard[fk] = arr

    if extra_keys:
        shared_shard.update(extra_keys)

    data = asdict(cfg)
    data["quantization"] = quant
    (base_dir / "config.json").write_text(
        json.dumps({"text_config": data, "quantization": quant}),
        encoding="utf-8",
    )

    s_shared = "model-00001-of-00003.safetensors"
    s_moe = "model-00002-of-00003.safetensors"
    s_dense = "model-00003-of-00003.safetensors"
    mx.save_safetensors(str(base_dir / s_shared), shared_shard)
    mx.save_safetensors(str(base_dir / s_moe), moe_shard)
    if dense_shard:
        mx.save_safetensors(str(base_dir / s_dense), dense_shard)
    wmap = {k: s_shared for k in shared_shard}
    wmap.update({k: s_moe for k in moe_shard})
    wmap.update({k: s_dense for k in dense_shard})
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wmap}), encoding="utf-8"
    )
    return s_shared, s_moe, s_dense, raw_weights


@pytest.mark.parametrize("kind", ["xort", "xort3", "l5", "l5_d8"])
def test_hc_non_affine_standalone_and_mixed_packing_parity(kind: str) -> None:
    in_dim = 128
    qkv, z = _make_non_affine_pair(kind, in_dim=in_dim, out_a=32, out_b=24, seed=21)
    assert not hasattr(qkv, "weight")
    q8_b = _make_quant_linear(in_dim, 8, bits=8, seed=31)
    q8_a = _make_quant_linear(in_dim, 8, bits=8, seed=32)

    mx.random.seed(41)
    x_1d = (mx.random.normal((in_dim,)) * 0.25).astype(mx.bfloat16)
    x_b1 = (mx.random.normal((1, 1, in_dim)) * 0.25).astype(mx.bfloat16)
    x_ver = (mx.random.normal((1, 4, in_dim)) * 0.25).astype(mx.bfloat16)
    x_pre = (mx.random.normal((2, 3, in_dim)) * 0.25).astype(mx.bfloat16)
    x_empty = mx.zeros((1, 0, in_dim), dtype=mx.bfloat16)
    sub = slice(6, 18)

    # Standalone `_linear_rows` and `_exact_linear`
    for x in (x_1d, x_b1, x_ver, x_pre):
        _assert_close_bf16(_linear_rows(qkv, x), qkv(x), max_ulp=0)
        _assert_close_bf16(_linear_rows(qkv, x, slice(0, qkv.out_features)), qkv(x), max_ulp=0)
        _assert_close_bf16(_linear_rows(qkv, x, sub), qkv(x)[..., sub], max_ulp=0)

    for x in (x_1d, x_b1, x_ver, x_pre):
        flat = x.reshape(-1, in_dim)
        ref_all = mx.concatenate(
            [qkv(flat[j : j + 1]) for j in range(int(flat.shape[0]))], axis=0
        ).reshape(*x.shape[:-1], qkv.out_features)
        ref_sub = ref_all[..., sub]
        _assert_close_bf16(_exact_linear(qkv, x), ref_all, max_ulp=0)
        _assert_close_bf16(_exact_linear(qkv, x, sub), ref_sub, max_ulp=0)

    y_empty = _exact_linear(qkv, x_empty)
    assert y_empty.shape == (1, 0, qkv.out_features)
    assert y_empty.dtype == mx.bfloat16

    # Mixed GDN-style packing: 2 compatible non-affine + 2 affine Q8
    host = SimpleNamespace(
        in_proj_qkv=qkv, in_proj_z=z, in_proj_b=q8_b, in_proj_a=q8_a, _packed=None
    )
    projs = [("qkv", qkv), ("z", z), ("b", q8_b), ("a", q8_a)]
    _pack_into(
        host,
        projs,
        release_sources=True,
        sources=[(host, f"in_proj_{n}") for n in ("qkv", "z", "b", "a")],
    )
    packed = host._packed
    assert packed is not None and len(packed) == 2
    assert all(getattr(host, f"in_proj_{n}") is None for n in ("qkv", "z", "b", "a"))
    # Compatible non-affine pair fused into 1 bucket of the same concrete class; Q8 pair fused into 1 bucket
    assert packed[0].num_gemms == 1 and type(packed[0].buckets[0]) is type(qkv)
    assert packed[1].num_gemms == 1 and type(packed[1].buckets[0]) is nn.QuantizedLinear

    # Re-packing after release keeps `_packed` untouched
    _pack_into(
        host,
        [(n, getattr(host, f"in_proj_{n}")) for n in ("qkv", "z", "b", "a")],
        release_sources=False,
        sources=[],
    )
    assert host._packed is packed

    # Parity across B=1 decode, prefill, empty, and exact multi-row verify
    for x, exact in ((x_b1, False), (x_pre, False), (x_empty, False), (x_b1, True), (x_ver, True)):
        got = _project(x, [], packed, exact=exact)
        ref = _project(x, projs, None, exact=exact)
        assert set(got) == {"qkv", "z", "b", "a"}
        for name in ("qkv", "z", "b", "a"):
            _assert_close_bf16(got[name], ref[name], max_ulp=1 if (kind in ("xort", "xort3", "l5", "l5_d8") and not exact) else 0)


def test_hc_mixed_incompatible_families_protocols_and_affine_regression() -> None:
    in_dim = 128
    xort2 = XortLinear.from_linear(_make_dense_linear(in_dim, 16, seed=1), L=12, n_alpha=1)
    xort3 = Xort3Linear.from_linear(_make_dense_linear(in_dim, 16, seed=2), n_alpha=1)
    l5_b4 = L5Linear.from_linear(
        _make_dense_linear(in_dim, 16, seed=3),
        box_bits=4,
        input_transform="fwht64",
        backend="simdgroup",
        alpha_grid=(3.50,),
    )
    l5_b3 = L5Linear.from_linear(
        _make_dense_linear(in_dim, 16, seed=4),
        box_bits=3,
        input_transform="fwht64",
        backend="simdgroup",
        alpha_grid=(2.10,),
    )
    l5_d8 = L5D8Linear.from_linear(
        _make_dense_linear(in_dim, 16, seed=5),
        bpw=4,
        input_transform="fwht64",
        backend="simdgroup",
        encoder_mode="fast",
    )
    dense = _make_dense_linear(in_dim, 16, seed=6)
    q4 = _make_quant_linear(in_dim, 16, bits=4, seed=7)

    mx.random.seed(8)
    proto_a = _ProtoBucketLinear((mx.random.normal((12, in_dim)) * 0.05).astype(mx.bfloat16))
    proto_b = _ProtoBucketLinear((mx.random.normal((20, in_dim)) * 0.05).astype(mx.bfloat16))
    unreg_a = _UnregisteredNonAffine((mx.random.normal((10, in_dim)) * 0.05).astype(mx.bfloat16))
    unreg_b = _UnregisteredNonAffine((mx.random.normal((14, in_dim)) * 0.05).astype(mx.bfloat16))
    sub_a = _BiasOffsetSubLinear(in_dim, 8, 1.5)
    sub_b = _BiasOffsetSubLinear(in_dim, 8, -2.0)

    projs = [
        ("xort2", xort2),
        ("xort3", xort3),
        ("l5_b4", l5_b4),
        ("l5_b3", l5_b3),
        ("l5_d8", l5_d8),
        ("dense", dense),
        ("q4", q4),
        ("proto_a", proto_a),
        ("proto_b", proto_b),
        ("unreg_a", unreg_a),
        ("unreg_b", unreg_b),
        ("sub_a", sub_a),
        ("sub_b", sub_b),
    ]
    packed = _pack_projections(projs)
    bucket_counts = [g.num_gemms for g in packed]
    # L5 b4/b3 share a group split into 2 buckets; proto_a/proto_b fuse into 1 bucket; all others stay isolated
    assert sum(bucket_counts) == len(projs) - 1

    x_pre = (mx.random.normal((2, 3, in_dim)) * 0.2).astype(mx.bfloat16)
    got_pre = _project(x_pre, [], packed, exact=False)
    ref_pre = _project(x_pre, projs, None, exact=False)
    for name, _ in projs:
        _assert_close_bf16(got_pre[name], ref_pre[name], max_ulp=1 if name.startswith("proto") else 0)
    # Verify custom `nn.Linear` subclass overrides were preserved
    assert float(mx.min(got_pre["sub_a"])) == pytest.approx(1.5)
    assert float(mx.max(got_pre["sub_b"])) == pytest.approx(-2.0)

    # Verify `_exact_linear` invokes unregistered non-affine module one row at a time
    unreg_a.call_shapes.clear()
    x_ver = (mx.random.normal((1, 3, in_dim)) * 0.2).astype(mx.bfloat16)
    got_ver = _project(x_ver, [], packed, exact=True)
    assert unreg_a.call_shapes == [(1, in_dim), (1, in_dim), (1, in_dim)]
    unreg_a.call_shapes.clear()
    ref_ver = _project(x_ver, projs, None, exact=True)
    assert unreg_a.call_shapes == [(1, in_dim), (1, in_dim), (1, in_dim)]
    for name, _ in projs:
        _assert_close_bf16(got_ver[name], ref_ver[name], max_ulp=0 if name != "proto_b" else 1)

    # Mixed bias.dtype on compatible custom linears stays split so bf16 is not promoted to fp32
    l5_bf_a = L5Linear(
        l5_b4.fused,
        bias=mx.zeros((16,), dtype=mx.bfloat16),
        box_bits=4,
        input_transform="fwht64",
        backend="simdgroup",
    )
    l5_bf_b = L5Linear(
        l5_b4.fused,
        bias=mx.zeros((16,), dtype=mx.bfloat16),
        box_bits=4,
        input_transform="fwht64",
        backend="simdgroup",
    )
    l5_fp16 = L5Linear(
        l5_b4.fused,
        bias=mx.zeros((16,), dtype=mx.float16),
        box_bits=4,
        input_transform="fwht64",
        backend="simdgroup",
    )
    bias_packed = _pack_projections([("bf_a", l5_bf_a), ("fp16", l5_fp16), ("bf_b", l5_bf_b)])
    assert len(bias_packed) == 2
    assert sum(g.num_gemms for g in bias_packed) == 2
    bias_out = _project(x_pre[:1, :1], [], bias_packed, exact=False)
    assert bias_out["bf_a"].dtype == mx.bfloat16
    assert bias_out["bf_b"].dtype == mx.bfloat16
    assert bias_out["fp16"].dtype != mx.bfloat16

    # Internal `TypeError` inside `concat_bucket` must NOT be swallowed
    bad_a = _BrokenConcatProtoLinear(proto_a.payload)
    bad_b = _BrokenConcatProtoLinear(proto_b.payload)
    with pytest.raises(TypeError, match="intentional internal concat TypeError"):
        _pack_projections([("a", bad_a), ("b", bad_b)])

    # Affine-only regression: Q4+Q4+Q8+Q8 stays 1 group with 2 buckets, Qwen4GatedResidual Q8 stays 1 group/1 bucket
    q4_1 = _make_quant_linear(in_dim, 16, bits=4, seed=50)
    q4_2 = _make_quant_linear(in_dim, 24, bits=4, seed=51)
    q8_1 = _make_quant_linear(in_dim, 8, bits=8, seed=52)
    q8_2 = _make_quant_linear(in_dim, 8, bits=8, seed=53)
    aff_packed = _pack_projections([("qkv", q4_1), ("z", q4_2), ("b", q8_1), ("a", q8_2)])
    assert len(aff_packed) == 1
    assert isinstance(aff_packed[0], SpecBucketedLinearGroup)
    assert aff_packed[0].num_gemms == 2
    assert aff_packed[0].names == ("qkv", "z", "b", "a")
    for x, exact in ((x_pre, False), (x_ver, True)):
        g_aff = _project(x, [], aff_packed, exact=exact)
        r_aff = _project(x, [("qkv", q4_1), ("z", q4_2), ("b", q8_1), ("a", q8_2)], None, exact=exact)
        for nm in ("qkv", "z", "b", "a"):
            _assert_close_bf16(g_aff[nm], r_aff[nm], max_ulp=0)

    hc = Qwen4GatedResidual(hidden_size=32, hc_count=4, hc_lowrank=16, use_combine=True)
    hc.input_mix_weight_down = _make_quant_linear(128, 16, bits=8, seed=60)
    hc.block_inject_weight = _make_quant_linear(128, 4, bits=8, seed=61)
    hc.pack(release_sources=False)
    assert len(hc._packed) == 1 and hc._packed[0].num_gemms == 1
    assert hc._packed[0].names == ("down", "inject")


def test_checkpoint_l5_dense_kind_zero_spike_skip_and_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen4_cfg()
    replaced_stems = {
        "layers.0.linear_attn.in_proj_qkv",
        "layers.0.linear_attn.in_proj_z",
        "layers.0.linear_attn.out_proj",
        "layers.1.self_attn.q_proj",
        "layers.1.self_attn.k_proj",
        "layers.1.self_attn.o_proj",
        "layers.1.mlp.shared_expert.gate_proj",
        "layers.1.mlp.shared_expert.down_proj",
    }
    quant_stems = {
        "layers.0.linear_attn.in_proj_qkv",
        "layers.0.linear_attn.in_proj_z",
        "layers.1.mlp.shared_expert.down_proj",
    }
    extra = {
        "visual.patch_embed.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "mtp.fc_embedding.weight": mx.zeros((cfg.hidden_size, cfg.hidden_size), dtype=mx.bfloat16),
    }
    base_dir = tmp_path / "base"
    l5_dir = tmp_path / "l5_dense"
    s_shared, s_moe, s_dense, raw_weights = _save_three_shard_base(
        base_dir,
        cfg,
        dense_shard_stems=replaced_stems,
        quantize_stems=quant_stems,
        extra_keys=extra,
        seed=101,
    )

    proj_specs = {"layers.0.linear_attn.in_proj_z": {"box_bits": 3, "input_transform": "none"}}
    layer_tensors: dict[int, dict[str, mx.array]] = {0: {}, 1: {}}
    for stem in sorted(replaced_stems):
        li = int(stem.split(".")[1])
        w = raw_weights[f"{stem}.weight"]
        spec = proj_specs.get(stem, {})
        bb = int(spec.get("box_bits", 4))
        tf = str(spec.get("input_transform", "fwht64"))
        fused = quantize_l5_layer_weights(
            w,
            box_bits=bb,
            encoder_mode="fast",
            input_transform=tf,
            use_subgain=True,
            symmetric=True,
            alpha_grid=(3.50,) if bb == 4 else (2.10,),
        )
        assert isinstance(fused, mx.array)
        layer_tensors[li][f"{stem}.fused"] = fused

    l5_files = {
        li: save_l5_layer_safetensors(l5_dir, li, tensors)
        for li, tensors in layer_tensors.items()
    }
    write_l5_manifest(
        l5_dir,
        kind="dense",
        layer_files=l5_files,
        box_bits=4,
        input_transform="fwht64",
        projection_specs=proj_specs,
    )

    # Dense-only L5 must NOT force cold_expert_offload_ratio to 0.0
    monkeypatch.setattr(
        ckpt_mod,
        "resolve_cold_expert_offload_ratio",
        lambda ratio, *, num_experts, **kw: 0.5 if ratio == "auto" else float(ratio),
    )

    opened_base: list[str] = []
    opened_l5: list[str] = []
    accessed_base: list[str] = []
    real_load = ckpt_mod.mx.load
    base_res = base_dir.resolve()
    l5_res = l5_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        res = real_load(path, *args, **kwargs)
        if p.parent == base_res:
            opened_base.append(p.name)
            return _SpyDict(res, accessed_base)
        if p.parent == l5_res:
            opened_l5.append(p.name)
        return res

    monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
    direct = load_qwen4_model(
        base_dir,
        l5_dir=l5_dir,
        l5_backend="simdgroup",
        cold_expert_offload_ratio="auto",
    )
    monkeypatch.setattr(ckpt_mod.mx, "load", real_load)

    try:
        # Dense-only base shard NEVER opened; MoE shard skipped by offload or opened without MoE bypass
        assert s_dense not in opened_base
        assert s_shared in opened_base
        assert sorted(opened_l5) == ["l5_layer_00.safetensors", "l5_layer_01.safetensors"]
        assert direct._cold_expert_offload_ratio == pytest.approx(0.5)
        assert direct._expert_offload_pool is not None

        acc = set(accessed_base)
        for stem in replaced_stems:
            for suf in (".weight", ".scales", ".biases", ".weight_scale_inv"):
                assert f"language_model.model.{stem}{suf}" not in acc
        # Protected & unreplaced trunk tensors remain loaded
        for keep in (
            "language_model.model.embed_tokens.weight",
            "language_model.model.lm_head.weight",
            "language_model.model.layers.0.linear_attn.in_proj_a.weight",
            "language_model.model.layers.0.linear_attn.in_proj_b.weight",
            "language_model.model.layers.0.linear_attn.A_log",
            "language_model.model.layers.0.linear_attn.dt_bias",
            "language_model.model.layers.0.linear_attn.conv1d.weight",
            "language_model.model.layers.0.mlp.gate.weight",
            "language_model.model.layers.0.mlp.shared_expert_gate.weight",
            "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "language_model.model.layers.1.self_attn.v_proj.weight",
            "language_model.model.layers.1.self_attn.indexer.index_qk_proj.weight",
            "language_model.model.layers.1.mlp.shared_expert.up_proj.weight",
        ):
            assert keep in acc
        assert "visual.patch_embed.weight" not in acc
        assert "mtp.fc_embedding.weight" not in acc

        # 3 quantized stems * 3 tensors + 5 bf16 stems * 1 tensor = 14 skipped base dense tensors
        stats = direct._l5_load_stats
        assert stats is not None
        assert stats["kind"] == "dense"
        assert stats["loaded_l5_layers"] == [0, 1]
        assert stats["loaded_l5_moe_layers"] == []
        assert stats["loaded_l5_dense_layers"] == [0, 1]
        assert stats["loaded_l5_projection_count"] == len(replaced_stems)
        assert stats["skipped_moe_tensor_count"] == 0
        assert stats["skipped_dense_tensor_count"] == 14
        assert stats["skipped_tensor_count"] == 14
        assert s_dense in stats["skipped_base_shards"]

        # Packed GDN/QSA/shared_expert hosts stay non-None with unpacked sources released
        la0 = direct.layers[0].linear_attn
        assert la0._packed is not None and len(la0._packed) == 2
        assert la0._packed[0].num_gemms == 2  # box_bits=4 (qkv) vs box_bits=3 (z)
        assert la0.in_proj_qkv is None and la0.in_proj_z is None
        assert isinstance(la0.out_proj, L5Linear)
        sa1 = direct.layers[1].self_attn
        assert sa1._packed is not None and sa1._packed[0].num_gemms == 1  # q_proj + k_proj fused
        assert isinstance(sa1.o_proj, L5Linear)
        sh1 = direct.layers[1].mlp.shared_expert
        assert sh1._packed is not None and sh1.gate_proj is None and sh1.up_proj is None
        assert isinstance(sh1.down_proj, L5Linear)
        assert isinstance(direct.layers[0].mlp.switch_mlp, _SwitchGLU)
        assert isinstance(direct.layers[1].mlp.switch_mlp, _SwitchGLU)

        # Now load without offload so we also verify moe_shard stays opened and exact logit parity vs base+manual L5
        opened_base.clear()
        monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
        direct_res = load_qwen4_model(
            base_dir,
            l5_dir=l5_dir,
            l5_backend="simdgroup",
            cold_expert_offload_ratio=0.0,
        )
        monkeypatch.setattr(ckpt_mod.mx, "load", real_load)
        try:
            assert s_dense not in opened_base
            assert s_moe in opened_base

            # Cosine check against unquantized base `out_proj` (guards against garbage==garbage)
            base_ref = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
            try:
                x_o = (mx.random.normal((2, cfg.hidden_size)) * 0.25).astype(mx.bfloat16)
                y_l5 = direct_res.layers[0].linear_attn.out_proj(x_o)
                y_b = base_ref.layers[0].linear_attn.out_proj(x_o)
                mx.eval(y_l5, y_b)  # guard: allow-eval
                a = np.asarray(y_l5.astype(mx.float32), dtype=np.float64).ravel()  # guard: allow-fp32
                b = np.asarray(y_b.astype(mx.float32), dtype=np.float64).ravel()  # guard: allow-fp32
                assert float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)) > 0.95
            finally:
                base_ref.close()

            # Build unpacked reference model with identical L5Linear modules installed before packing
            ref = Qwen4LanguageModel(cfg)
            try:
                ref.update(tree_flatten_to_nested(raw_weights))
                from fast_shared.l5_io import discover_l5_layer_files

                man = discover_l5_layer_files(l5_dir)
                t0 = load_l5_layer_tensors(man.root, 0, man.layer_files[0])
                t1 = load_l5_layer_tensors(man.root, 1, man.layer_files[1])
                ref.layers[0].linear_attn.in_proj_qkv = load_l5_linear(t0, "layers.0.linear_attn.in_proj_qkv", manifest=man, backend="simdgroup")
                ref.layers[0].linear_attn.in_proj_z = load_l5_linear(t0, "layers.0.linear_attn.in_proj_z", manifest=man, backend="simdgroup")
                ref.layers[0].linear_attn.out_proj = load_l5_linear(t0, "layers.0.linear_attn.out_proj", manifest=man, backend="simdgroup")
                ref.layers[1].self_attn.q_proj = load_l5_linear(t1, "layers.1.self_attn.q_proj", manifest=man, backend="simdgroup")
                ref.layers[1].self_attn.k_proj = load_l5_linear(t1, "layers.1.self_attn.k_proj", manifest=man, backend="simdgroup")
                ref.layers[1].self_attn.o_proj = load_l5_linear(t1, "layers.1.self_attn.o_proj", manifest=man, backend="simdgroup")
                ref.layers[1].mlp.shared_expert.gate_proj = load_l5_linear(t1, "layers.1.mlp.shared_expert.gate_proj", manifest=man, backend="simdgroup")
                ref.layers[1].mlp.shared_expert.down_proj = load_l5_linear(t1, "layers.1.mlp.shared_expert.down_proj", manifest=man, backend="simdgroup")
                # Match base Q4 switch_mlp weights from `direct_res` so only L5 packing differs
                for li in (0, 1):
                    ref.layers[li].mlp.switch_mlp = direct_res.layers[li].mlp.switch_mlp
                ref.pack(release_sources=False)

                toks_b1 = mx.array([[3, 17, 42]], dtype=mx.int32)
                c_d1 = direct_res.make_cache(16, batch_size=1)
                c_r1 = ref.make_cache(16, batch_size=1)
                _assert_close_bf16(direct_res(toks_b1, cache=c_d1), ref(toks_b1, cache=c_r1), max_ulp=0)
                _assert_close_bf16(
                    direct_res(mx.array([[9]], dtype=mx.int32), cache=c_d1),
                    ref(mx.array([[9]], dtype=mx.int32), cache=c_r1),
                    max_ulp=0,
                )

                toks_b2 = mx.array([[1, 5], [2, 6]], dtype=mx.int32)
                c_d2 = direct_res.make_cache(16, batch_size=2)
                c_r2 = ref.make_cache(16, batch_size=2)
                _assert_close_bf16(direct_res(toks_b2, cache=c_d2), ref(toks_b2, cache=c_r2), max_ulp=0)

                # Exercise GDN `exact_verify=True` (calls `_project(..., exact=True)` + `_exact_linear(out_proj)`)
                x_gdn = (mx.random.normal((1, 3, cfg.hidden_size)) * 0.1).astype(mx.bfloat16)
                _assert_close_bf16(
                    direct_res.layers[0].linear_attn(x_gdn, exact_verify=True),
                    ref.layers[0].linear_attn(x_gdn, exact_verify=True),
                    max_ulp=0,
                )
            finally:
                ref.close()
        finally:
            direct_res.close()
    finally:
        direct.close()


def tree_flatten_to_nested(flat: dict[str, mx.array]) -> dict[str, Any]:
    from mlx.utils import tree_unflatten

    return tree_unflatten(list(flat.items()))


def test_checkpoint_l5_d8_v2_mixed_kind_and_disjoint_xort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen4_cfg()
    d8_stems = {
        "layers.0.linear_attn.in_proj_qkv",
        "layers.0.linear_attn.in_proj_z",
        "layers.0.linear_attn.out_proj",
    }
    base_dir = tmp_path / "base"
    _, _, s_dense, raw_weights = _save_three_shard_base(
        base_dir, cfg, dense_shard_stems=d8_stems, seed=131
    )

    # 1. `l5_d8_g128_4bpw` v2 manifest (`kind="dense"`)
    d8_dir = tmp_path / "l5_d8"
    d8_tensors = {
        f"{stem}.fused": quantize_l5_d8_layer_weights(
            raw_weights[f"{stem}.weight"], bpw=4, input_transform="fwht64", encoder_mode="fast"
        )
        for stem in sorted(d8_stems)
    }
    rel_d8 = save_l5_layer_safetensors(d8_dir, 0, d8_tensors)
    write_l5_manifest(
        d8_dir,
        kind="dense",
        layer_files={0: rel_d8},
        codec=L5_D8_CODEC_4BPW,
        input_transform="fwht64",
    )
    opened_base: list[str] = []
    real_load = ckpt_mod.mx.load
    base_res = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        if p.parent == base_res:
            opened_base.append(p.name)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
    m_d8 = load_qwen4_model(base_dir, l5_dir=d8_dir, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)
    monkeypatch.setattr(ckpt_mod.mx, "load", real_load)
    try:
        assert s_dense not in opened_base
        la0 = m_d8.layers[0].linear_attn
        assert la0._packed is not None and la0._packed[0].num_gemms == 1
        assert isinstance(la0._packed[0].buckets[0], L5D8Linear)
        assert isinstance(la0.out_proj, L5D8Linear)
        assert m_d8._l5_load_stats["codec"] == L5_D8_CODEC_4BPW
        assert m_d8._l5_load_stats["format_version"] == 2
        out = m_d8(mx.array([[1, 2, 3]], dtype=mx.int32))
        mx.eval(out)  # guard: allow-eval
        assert out.shape == (1, 3, cfg.vocab_size)
    finally:
        m_d8.close()

    # 2. `kind="mixed"` with MoE + dense in the same layer file -> opened once
    mixed_dir = tmp_path / "l5_mixed"
    gu0 = quantize_l5_layer_weights(
        raw_weights["layers.0.mlp.switch_mlp.gate_up_proj.weight"],
        box_bits=4,
        encoder_mode="fast",
        input_transform="fwht64",
        alpha_grid=(3.50,),
    )
    dn0 = quantize_l5_layer_weights(
        raw_weights["layers.0.mlp.switch_mlp.down_proj.weight"],
        box_bits=4,
        encoder_mode="fast",
        input_transform="fwht64",
        alpha_grid=(3.50,),
    )
    qkv0 = quantize_l5_layer_weights(
        raw_weights["layers.0.linear_attn.in_proj_qkv.weight"],
        box_bits=4,
        encoder_mode="fast",
        input_transform="fwht64",
        alpha_grid=(3.50,),
    )
    assert isinstance(gu0, mx.array) and isinstance(dn0, mx.array) and isinstance(qkv0, mx.array)
    rel_mix = save_l5_layer_safetensors(
        mixed_dir,
        0,
        {
            "layers.0.mlp.switch_mlp.gate_up_proj.fused": gu0,
            "layers.0.mlp.switch_mlp.down_proj.fused": dn0,
            "layers.0.linear_attn.in_proj_qkv.fused": qkv0,
        },
    )
    write_l5_manifest(mixed_dir, kind="mixed", layer_files={0: rel_mix}, box_bits=4, input_transform="fwht64")
    opened_mix: list[str] = []
    mix_res = mixed_dir.resolve()

    def spy_mix(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        if p.parent == mix_res:
            opened_mix.append(p.name)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(ckpt_mod.mx, "load", spy_mix)
    m_mix = load_qwen4_model(base_dir, l5_dir=mixed_dir, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)
    monkeypatch.setattr(ckpt_mod.mx, "load", real_load)
    try:
        assert opened_mix == ["l5_layer_00.safetensors"]
        assert isinstance(m_mix.layers[0].mlp.switch_mlp, FastL5SwitchGLUAdapter)
        assert isinstance(m_mix.layers[0].linear_attn._packed[0].buckets[0], L5Linear)
        assert m_mix._l5_load_stats["kind"] == "mixed"
        assert m_mix._l5_load_stats["loaded_l5_moe_layers"] == [0]
        assert m_mix._l5_load_stats["loaded_l5_dense_layers"] == [0]
        assert m_mix._l5_load_stats["skipped_moe_tensor_count"] == 9
        assert m_mix._l5_load_stats["skipped_dense_tensor_count"] == 1
        out = m_mix(mx.array([[4, 8]], dtype=mx.int32))
        mx.eval(out)  # guard: allow-eval
        assert out.shape == (1, 2, cfg.vocab_size)
    finally:
        m_mix.close()

    # 2b. v2 `kind="mixed"` with D8 default + `l5_box_g64` `projection_specs` on `switch_mlp` passes
    mixed_v2_dir = tmp_path / "l5_mixed_v2_box_moe"
    rel_mix_v2 = save_l5_layer_safetensors(
        mixed_v2_dir,
        0,
        {
            "layers.0.mlp.switch_mlp.gate_up_proj.fused": gu0,
            "layers.0.mlp.switch_mlp.down_proj.fused": dn0,
            "layers.0.linear_attn.in_proj_qkv.fused": d8_tensors["layers.0.linear_attn.in_proj_qkv.fused"],
        },
    )
    box_sw_spec = {"codec": "l5_box_g64", "box_bits": 4, "input_transform": "fwht64"}
    write_l5_manifest(
        mixed_v2_dir,
        kind="mixed",
        layer_files={0: rel_mix_v2},
        codec=L5_D8_CODEC_4BPW,
        input_transform="fwht64",
        projection_specs={
            "layers.0.mlp.switch_mlp.gate_up_proj": box_sw_spec,
            "layers.0.mlp.switch_mlp.down_proj": box_sw_spec,
        },
    )
    m_mix_v2 = load_qwen4_model(
        base_dir, l5_dir=mixed_v2_dir, l5_backend="simdgroup", cold_expert_offload_ratio=0.0
    )
    try:
        assert isinstance(m_mix_v2.layers[0].mlp.switch_mlp, FastL5SwitchGLUAdapter)
        assert isinstance(m_mix_v2.layers[0].linear_attn._packed[0].buckets[0], L5D8Linear)
        out_v2 = m_mix_v2(mx.array([[4, 8]], dtype=mx.int32))
        mx.eval(out_v2)  # guard: allow-eval
        assert out_v2.shape == (1, 2, cfg.vocab_size)
    finally:
        m_mix_v2.close()

    # 3. Same-layer disjoint `l5_dir` (dense GDN) + `xort_dir` (MoE + shared_expert.down_proj)
    xort_dir = tmp_path / "xort_l0"
    base_m = load_qwen4_model(base_dir, cold_expert_offload_ratio=0.0)
    try:
        save_xort_model_dir(
            base_m,
            xort_dir,
            layers=[0],
            codec=XORT_CODEC_XORT2,
            L=12,
            n_alpha=1,
            include_shared_expert=True,
            in_place=False,
        )
    finally:
        base_m.close()
    m_both = load_qwen4_model(
        base_dir,
        l5_dir=d8_dir,
        l5_backend="simdgroup",
        xort_dir=xort_dir,
        cold_expert_offload_ratio=0.0,
    )
    try:
        assert isinstance(m_both.layers[0].mlp.switch_mlp, FastXortSwitchGLUAdapter)
        assert isinstance(m_both.layers[0].mlp.shared_expert.down_proj, XortLinear)
        assert isinstance(m_both.layers[0].linear_attn.out_proj, L5D8Linear)
        out = m_both(mx.array([[2, 7]], dtype=mx.int32))
        mx.eval(out)  # guard: allow-eval
        assert out.shape == (1, 2, cfg.vocab_size)
    finally:
        m_both.close()


def test_checkpoint_l5_dense_bias_retention_override_and_unexpected_bias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stem = "layers.1.self_attn.o_proj"

    # A. Unexpected base bias on `attention_bias=False` MUST fail closed
    cfg_nb = _tiny_qwen4_cfg(attention_bias=False)
    base_nb = tmp_path / "base_nb"
    _, _, _, raw_nb = _save_three_shard_base(
        base_nb,
        cfg_nb,
        dense_shard_stems={stem},
        extra_keys={f"language_model.model.{stem}.bias": mx.zeros((cfg_nb.hidden_size,), dtype=mx.bfloat16)},
        seed=151,
    )
    l5_nb = tmp_path / "l5_nb"
    f_nb = quantize_l5_layer_weights(
        raw_nb[f"{stem}.weight"], box_bits=4, encoder_mode="fast", input_transform="fwht64", alpha_grid=(3.50,)
    )
    assert isinstance(f_nb, mx.array)
    write_l5_manifest(l5_nb, kind="dense", layer_files={1: save_l5_layer_safetensors(l5_nb, 1, {f"{stem}.fused": f_nb})})
    with pytest.raises(ValueError, match="Unrecognized tensors"):
        load_qwen4_model(base_nb, l5_dir=l5_nb, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)

    # A2. Unexpected overlay `.bias` on `attention_bias=False` (even alongside base `.bias`) fails before opening base shards
    l5_nb_ov_bias = tmp_path / "l5_nb_ov_bias"
    write_l5_manifest(
        l5_nb_ov_bias,
        kind="dense",
        layer_files={
            1: save_l5_layer_safetensors(
                l5_nb_ov_bias,
                1,
                {f"{stem}.fused": f_nb, f"{stem}.bias": mx.zeros((cfg_nb.hidden_size,), dtype=mx.bfloat16)},
            )
        },
    )
    opened_nb: list[str] = []
    real_load_nb = ckpt_mod.mx.load
    base_nb_res = base_nb.resolve()

    def spy_nb(path: str, *args: Any, **kwargs: Any) -> Any:
        if Path(path).resolve().parent == base_nb_res:
            opened_nb.append(path)
        return real_load_nb(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(ckpt_mod.mx, "load", spy_nb)
        with pytest.raises(ValueError, match="Unexpected L5 overlay bias"):
            load_qwen4_model(base_nb, l5_dir=l5_nb_ov_bias, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)
    assert opened_nb == []

    # A3. Defense-in-depth: TOCTOU overlay `.bias` injected after header discovery still fails in `_complete`
    base_nb_clean = tmp_path / "base_nb_clean"
    _save_three_shard_base(base_nb_clean, cfg_nb, dense_shard_stems={stem}, seed=151)
    import fast_shared.l5_io as l5_io_mod

    real_disc = l5_io_mod.discover_l5_layer_projections
    with monkeypatch.context() as mp:
        mp.setattr(
            l5_io_mod,
            "discover_l5_layer_projections",
            lambda manifest, **kw: (real_disc(manifest, **kw)[0], {1: set()}),
        )
        with pytest.raises(ValueError, match="Unexpected L5 overlay bias tensor"):
            load_qwen4_model(base_nb_clean, l5_dir=l5_nb_ov_bias, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)

    # B. `attention_bias=True`: fallback bias retained when overlay omits `.bias`, skipped when overlay supplies `.bias`
    cfg_b = _tiny_qwen4_cfg(attention_bias=True)
    base_b = tmp_path / "base_b"
    s_shared, _, _, raw_b = _save_three_shard_base(
        base_b, cfg_b, dense_shard_stems={stem}, seed=157
    )
    f_b = quantize_l5_layer_weights(
        raw_b[f"{stem}.weight"], box_bits=4, encoder_mode="fast", input_transform="fwht64", alpha_grid=(3.50,)
    )
    assert isinstance(f_b, mx.array)

    l5_no_bias = tmp_path / "l5_no_bias"
    write_l5_manifest(
        l5_no_bias,
        kind="dense",
        layer_files={1: save_l5_layer_safetensors(l5_no_bias, 1, {f"{stem}.fused": f_b})},
    )
    m_fb = load_qwen4_model(base_b, l5_dir=l5_no_bias, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)
    try:
        assert isinstance(m_fb.layers[1].self_attn.o_proj, L5Linear)
        _assert_close_bf16(m_fb.layers[1].self_attn.o_proj.bias, raw_b[f"{stem}.bias"], max_ulp=0)
    finally:
        m_fb.close()

    ov_bias = mx.full((cfg_b.hidden_size,), 0.25, dtype=mx.bfloat16)
    l5_with_bias = tmp_path / "l5_with_bias"
    write_l5_manifest(
        l5_with_bias,
        kind="dense",
        layer_files={
            1: save_l5_layer_safetensors(l5_with_bias, 1, {f"{stem}.fused": f_b, f"{stem}.bias": ov_bias})
        },
    )
    accessed: list[str] = []
    real_load = ckpt_mod.mx.load
    base_res = base_b.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        p = Path(path).resolve()
        res = real_load(path, *args, **kwargs)
        if p.parent == base_res:
            return _SpyDict(res, accessed)
        return res

    monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
    m_ov = load_qwen4_model(base_b, l5_dir=l5_with_bias, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)
    monkeypatch.setattr(ckpt_mod.mx, "load", real_load)
    try:
        assert f"language_model.model.{stem}.bias" not in accessed
        assert m_ov._l5_load_stats["skipped_dense_tensor_count"] == 2
        _assert_close_bf16(m_ov.layers[1].self_attn.o_proj.bias, ov_bias, max_ulp=0)
    finally:
        m_ov.close()

    # B2. Non-floating (`uint32`) overlay bias dtype MUST fail closed on `attention_bias=True`
    l5_u32_bias = tmp_path / "l5_u32_bias"
    write_l5_manifest(
        l5_u32_bias,
        kind="dense",
        layer_files={
            1: save_l5_layer_safetensors(
                l5_u32_bias,
                1,
                {f"{stem}.fused": f_b, f"{stem}.bias": mx.zeros((cfg_b.hidden_size,), dtype=mx.uint32)},
            )
        },
    )
    with pytest.raises(ValueError, match="unsupported dtype"):
        load_qwen4_model(base_b, l5_dir=l5_u32_bias, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)

    # B3. Non-attention overlay `.bias` (e.g. `linear_attn`) rejected even when `attention_bias=True`
    lin_stem = "layers.0.linear_attn.in_proj_qkv"
    l5_lin_bias = tmp_path / "l5_lin_bias"
    write_l5_manifest(
        l5_lin_bias,
        kind="dense",
        layer_files={
            0: save_l5_layer_safetensors(
                l5_lin_bias,
                0,
                {f"{lin_stem}.fused": mx.zeros((4, 12), dtype=mx.uint32), f"{lin_stem}.bias": mx.zeros((4,), dtype=mx.bfloat16)},
            )
        },
    )
    with pytest.raises(ValueError, match="Unexpected L5 overlay bias"):
        load_qwen4_model(base_b, l5_dir=l5_lin_bias, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)

    # C. `attention_bias=True` with `.bias` missing from both base and overlay MUST fail closed
    idx_p = base_b / "model.safetensors.index.json"
    idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
    idx_obj["weight_map"].pop(f"language_model.model.{stem}.bias")
    idx_p.write_text(json.dumps(idx_obj), encoding="utf-8")
    sh_p = base_b / s_shared
    sh_t = dict(mx.load(str(sh_p)))
    sh_t.pop(f"language_model.model.{stem}.bias")
    mx.eval(*sh_t.values())  # guard: allow-eval
    mx.save_safetensors(str(sh_p), sh_t)
    with pytest.raises(ValueError, match=r"Missing Qwen4 checkpoint tensor self_attn\.o_proj\.bias"):
        load_qwen4_model(base_b, l5_dir=l5_no_bias, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)


def test_checkpoint_l5_dense_fail_closed_before_opening_base_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_qwen4_cfg()
    base_dir = tmp_path / "base"
    _save_three_shard_base(base_dir, cfg, dense_shard_stems=set(), seed=173)

    opened_base: list[str] = []
    real_load = ckpt_mod.mx.load
    base_res = base_dir.resolve()

    def spy_load(path: str, *args: Any, **kwargs: Any) -> Any:
        if Path(path).resolve().parent == base_res:
            opened_base.append(path)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)

    def mk_l5(name: str, li: int, tensors: dict[str, mx.array], *, kind: str = "dense") -> Path:
        d = tmp_path / name
        rel = save_l5_layer_safetensors(d, li, tensors)
        write_l5_manifest(d, kind=kind, layer_files={li: rel})
        return d

    z2 = mx.zeros((4, 12), dtype=mx.uint32)
    z3 = mx.zeros((2, 4, 12), dtype=mx.uint32)

    # Invalid kind in JSON
    bad_kind = mk_l5("bad_kind", 0, {"layers.0.linear_attn.in_proj_qkv.fused": z2}, kind="dense")
    mp = bad_kind / "l5_manifest.json"
    mo = json.loads(mp.read_text(encoding="utf-8"))
    mo["kind"] = "bogus"
    mp.write_text(json.dumps(mo), encoding="utf-8")
    with pytest.raises(ValueError, match="kind"):
        load_qwen4_model(base_dir, l5_dir=bad_kind, cold_expert_offload_ratio=0.0)

    # Invalid kind returned from `discover_l5_layer_files` (defense in depth)
    import fast_shared.l5_io as l5_io_mod

    monkeypatch.setattr(
        l5_io_mod,
        "discover_l5_layer_files",
        lambda _d: L5LayerManifest(root=bad_kind, kind="bogus", layer_files={0: "l5_layer_00.safetensors"}),
    )
    with pytest.raises(ValueError, match="requires L5 manifest kind"):
        load_qwen4_model(base_dir, l5_dir=bad_kind, cold_expert_offload_ratio=0.0)
    monkeypatch.undo()
    monkeypatch.setattr(ckpt_mod.mx, "load", spy_load)
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)

    try:
        # Missing layer shard
        miss = mk_l5("miss_shard", 0, {"layers.0.linear_attn.in_proj_qkv.fused": z2})
        (miss / "l5_layer_00.safetensors").unlink()
        with pytest.raises(FileNotFoundError):
            load_qwen4_model(base_dir, l5_dir=miss, cold_expert_offload_ratio=0.0)

        # Truncated/corrupt safetensors header
        corrupt = mk_l5("corrupt_hdr", 0, {"layers.0.linear_attn.in_proj_qkv.fused": z2})
        (corrupt / "l5_layer_00.safetensors").write_bytes(b"\x10\x00")
        with pytest.raises(ValueError, match="header"):
            load_qwen4_model(base_dir, l5_dir=corrupt, cold_expert_offload_ratio=0.0)

        # Mismatched layer prefix key inside shard header
        mismatch = mk_l5("mismatch_key", 0, {"layers.0.linear_attn.in_proj_qkv.fused": z2})
        mx.save_safetensors(
            str(mismatch / "l5_layer_00.safetensors"),
            {"layers.1.self_attn.o_proj.fused": z2},
        )
        with pytest.raises(ValueError, match="mismatched key"):
            load_qwen4_model(base_dir, l5_dir=mismatch, cold_expert_offload_ratio=0.0)

        # Orphan bias without `.fused`
        orphan = mk_l5("orphan_bias", 0, {"layers.0.linear_attn.in_proj_qkv.fused": z2})
        mx.save_safetensors(
            str(orphan / "l5_layer_00.safetensors"),
            {
                "layers.0.linear_attn.in_proj_qkv.fused": z2,
                "layers.0.linear_attn.out_proj.bias": mx.zeros((4,), dtype=mx.bfloat16),
            },
        )
        with pytest.raises(ValueError, match="orphan"):
            load_qwen4_model(base_dir, l5_dir=orphan, cold_expert_offload_ratio=0.0)

        # Unsupported projections, kind mismatches, incomplete MoE pair, out-of-range layer
        bad_cases = [
            mk_l5("bad_mlp_down", 0, {"layers.0.mlp.down_proj.fused": z2}),
            mk_l5("bad_router", 0, {"layers.0.mlp.gate.fused": z2}),
            mk_l5("bad_sh_gate", 0, {"layers.0.mlp.shared_expert_gate.fused": z2}),
            mk_l5("bad_mhc", 0, {"layers.0.attn_hyper_connection.input_mix_weight_down.fused": z2}),
            mk_l5("bad_conv1d", 0, {"layers.0.linear_attn.conv1d.fused": z2}),
            mk_l5("bad_q_on_lin", 0, {"layers.0.self_attn.q_proj.fused": z2}),
            mk_l5("bad_gdn_on_full", 1, {"layers.1.linear_attn.in_proj_qkv.fused": z2}),
            mk_l5("bad_sw_suf", 0, {"layers.0.mlp.switch_mlp.bogus.fused": z3}, kind="moe"),
            mk_l5(
                "bad_dense_has_moe",
                0,
                {
                    "layers.0.mlp.switch_mlp.gate_up_proj.fused": z3,
                    "layers.0.mlp.switch_mlp.down_proj.fused": z3,
                },
                kind="dense",
            ),
            mk_l5("bad_moe_has_dense", 0, {"layers.0.linear_attn.in_proj_qkv.fused": z2}, kind="moe"),
            mk_l5("bad_half_moe", 0, {"layers.0.mlp.switch_mlp.gate_up_proj.fused": z3}, kind="moe"),
            mk_l5(
                "bad_half_mixed",
                0,
                {
                    "layers.0.mlp.switch_mlp.gate_up_proj.fused": z3,
                    "layers.0.linear_attn.in_proj_qkv.fused": z2,
                },
                kind="mixed",
            ),
            mk_l5("bad_range", 9, {"layers.9.linear_attn.in_proj_qkv.fused": z2}),
        ]
        for bd in bad_cases:
            with pytest.raises(ValueError):
                load_qwen4_model(base_dir, l5_dir=bd, cold_expert_offload_ratio=0.0)

        # v2 `kind="mixed"` with D8 codec on `switch_mlp` MUST fail closed before opening base shards
        d8_moe_dir = tmp_path / "bad_d8_switch_mlp"
        rel_d8_moe = save_l5_layer_safetensors(
            d8_moe_dir,
            0,
            {
                "layers.0.mlp.switch_mlp.gate_up_proj.fused": z3,
                "layers.0.mlp.switch_mlp.down_proj.fused": z3,
                "layers.0.linear_attn.in_proj_qkv.fused": z2,
            },
        )
        write_l5_manifest(
            d8_moe_dir,
            kind="mixed",
            layer_files={0: rel_d8_moe},
            codec=L5_D8_CODEC_4BPW,
            input_transform="fwht64",
        )
        with pytest.raises(ValueError, match="Unsupported L5 SwitchGLU codec"):
            load_qwen4_model(base_dir, l5_dir=d8_moe_dir, cold_expert_offload_ratio=0.0)

        # Overlapping dense projection between `l5_dir` and `xort_dir`
        l5_o1 = mk_l5("l5_o1", 1, {"layers.1.self_attn.o_proj.fused": z2})
        x_o1 = tmp_path / "x_o1"
        rel_x = save_xort_layer_safetensors(
            x_o1,
            1,
            {
                "layers.1.self_attn.o_proj.packed": mx.zeros((4, 8), dtype=mx.uint32),
                "layers.1.self_attn.o_proj.meta": mx.zeros((4, 1), dtype=mx.uint32),
            },
        )
        (x_o1 / "xort_manifest.json").write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "codec": "xort_g128",
                    "kind": "dense",
                    "L": 12,
                    "layer_files": {"1": rel_x},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Conflicting xort_dir and l5_dir both cover dense projections"):
            load_qwen4_model(base_dir, l5_dir=l5_o1, xort_dir=x_o1, cold_expert_offload_ratio=0.0)

        assert opened_base == []

        # Wrong-shape dense L5 tensor fails closed on load
        monkeypatch.setattr(ckpt_mod.mx, "load", real_load)
        wrong_shape = mk_l5("wrong_shape", 0, {"layers.0.linear_attn.out_proj.fused": mx.zeros((4, 12), dtype=mx.uint32)})
        with pytest.raises(ValueError, match="expected shape"):
            load_qwen4_model(base_dir, l5_dir=wrong_shape, l5_backend="simdgroup", cold_expert_offload_ratio=0.0)
    finally:
        mx.set_default_device(prev_dev)
