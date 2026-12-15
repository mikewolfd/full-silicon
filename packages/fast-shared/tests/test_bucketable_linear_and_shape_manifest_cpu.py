"""100% CPU-only tests for `BucketableLinear`, unified `SpecBucketedLinearGroup`, and `ShapeManifestIR v2`.

Strictly forces `mx.set_default_device(mx.cpu)` across every test so Metal GPU is never touched.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from fast_shared.kv_quant import (
    _BUCKETABLE_REGISTRY,
    BucketableLinear,
    SpecBucketedLinearGroup,
    register_bucketable_linear,
)
from fast_shared.shape_manifest import (
    DECIMAL_UMA_BUCKETS_GB,
    DEFAULT_UMA_POLICY_PCTS,
    KILLED_CODECS,
    SHAPE_MANIFEST_FILENAME,
    SHAPE_MANIFEST_FORMAT_VERSION,
    ShapeManifestIR,
    decimal_uma_cap_bytes,
    discover_shape_manifest,
    evaluate_decimal_uma_buckets,
    load_shape_layer_files,
    load_shape_projection,
    write_shape_manifest,
)

_FAST_SHARED_SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _u16_bits(arr: mx.array) -> np.ndarray:
    bf = arr.astype(mx.bfloat16)
    mx.eval(bf)  # guard: allow-eval
    return np.asarray(bf.view(mx.uint16))


def _make_bf16_linear(rng: np.random.Generator, k_in: int, n_out: int, *, bias: bool = False) -> nn.Linear:
    lin = nn.Linear(k_in, n_out, bias=bias)
    lin.weight = mx.array((rng.standard_normal((n_out, k_in)) * 0.08).astype(np.float32), dtype=mx.bfloat16)
    if bias:
        lin.bias = mx.array((rng.standard_normal((n_out,)) * 0.02).astype(np.float32), dtype=mx.bfloat16)
    return lin


# ---------------------------------------------------------------------------
# 1. BucketableLinear Protocol, Registry, Lazy Guard & Mixed L5+XORT+Q4 Fusion
# ---------------------------------------------------------------------------


def test_bucketable_protocol_and_registry_guards() -> None:
    from fast_shared.xort_io import Xort3Linear, XortLinear
    import fast_shared.xort_io as xort_io

    # Legacy XORT monkey-patch builder is deleted outright.
    assert not hasattr(xort_io, "build_xort_bucketed_linear_group")
    assert "build_xort_bucketed_linear_group" not in xort_io.__all__

    class _ProtoScaleLinear(nn.Module):
        def __init__(self, w: mx.array, tag: str) -> None:
            super().__init__()
            self.w = w
            self.tag = tag

        @property
        def out_features(self) -> int:
            return int(self.w.shape[0])

        def bucket_spec_key(self) -> tuple[Any, ...]:
            return (self.tag, int(self.w.shape[1]))

        @classmethod
        def concat_bucket(cls, mods: Sequence[Any]) -> nn.Module:
            return cls(mx.concatenate([m.w for m in mods], axis=0), mods[0].tag)

        def __call__(self, x: mx.array) -> mx.array:
            return mx.matmul(x, self.w.T)

    class _NotBucketable(nn.Module):
        def __call__(self, x: mx.array) -> mx.array:
            return x

    rng = np.random.default_rng(11)
    p_a = _ProtoScaleLinear(mx.array(rng.standard_normal((8, 16)), dtype=mx.bfloat16), "t0")
    p_b = _ProtoScaleLinear(mx.array(rng.standard_normal((12, 16)), dtype=mx.bfloat16), "t0")
    p_c = _ProtoScaleLinear(mx.array(rng.standard_normal((4, 16)), dtype=mx.bfloat16), "t1")
    assert isinstance(p_a, BucketableLinear)
    assert not isinstance(_NotBucketable(), BucketableLinear)

    base = _make_bf16_linear(rng, 128, 16)
    xl2 = XortLinear.from_linear(base, L=12, n_alpha=1)
    xl3 = Xort3Linear.from_linear(base, n_alpha=1)
    assert isinstance(xl2, BucketableLinear)
    assert isinstance(xl3, BucketableLinear)

    grp = SpecBucketedLinearGroup([("a", p_a), ("c", p_c), ("b", p_b)], enable_fusion=True)
    assert grp.num_gemms == 2
    assert grp.names == ("a", "c", "b")
    assert grp._bucket_meta == [(["a", "b"], [8]), (["c"], [])]
    x = mx.array(rng.standard_normal((2, 16)), dtype=mx.bfloat16)
    out = grp(x)
    assert np.array_equal(_u16_bits(out["a"]), _u16_bits(p_a(x)))
    assert np.array_equal(_u16_bits(out["b"]), _u16_bits(p_b(x)))
    assert np.array_equal(_u16_bits(out["c"]), _u16_bits(p_c(x)))

    # Empty, duplicate names, unsupported type, and MRO-registered adapter cleanup.
    with pytest.raises(ValueError, match="non-empty"):
        SpecBucketedLinearGroup([])
    with pytest.raises(ValueError, match="Duplicate"):
        SpecBucketedLinearGroup([("dup", p_a), ("dup", p_b)])
    with pytest.raises(ValueError, match="Duplicate"):
        SpecBucketedLinearGroup([("dup", p_a), ("dup", p_b)], enable_fusion=False)
    with pytest.raises(TypeError, match="Unsupported linear module"):
        SpecBucketedLinearGroup([("bad", _NotBucketable())], enable_fusion=True)
    # enable_fusion=False leaves arbitrary callables unwrapped.
    unfused_bad = SpecBucketedLinearGroup([("ok", _NotBucketable())], enable_fusion=False)
    assert unfused_bad.num_gemms == 1

    # Mismatched in_features cleanly rejected for nn.Linear & nn.QuantizedLinear.
    l_64 = _make_bf16_linear(rng, 64, 16)
    l_128 = _make_bf16_linear(rng, 128, 16)
    with pytest.raises(ValueError, match="mismatched in_features"):
        SpecBucketedLinearGroup([("a", l_64), ("b", l_128)], enable_fusion=True)
    q_64 = nn.QuantizedLinear.from_linear(l_64, group_size=64, bits=4)
    q_128 = nn.QuantizedLinear.from_linear(l_128, group_size=64, bits=4)
    with pytest.raises(ValueError, match="mismatched in_features"):
        SpecBucketedLinearGroup([("a", q_64), ("b", q_128)], enable_fusion=True)

    # MRO registry lookup + restore after test.
    class _RegBase(nn.Module):
        def __init__(self, w: mx.array) -> None:
            super().__init__()
            self.w = w

        def __call__(self, x: mx.array) -> mx.array:
            return mx.matmul(x, self.w.T)

    class _RegSub(_RegBase):
        pass

    try:
        register_bucketable_linear(
            _RegBase,
            spec_key_fn=lambda m: ("reg_test", int(m.w.shape[1])),
            concat_fn=lambda ms: _RegBase(mx.concatenate([m.w for m in ms], axis=0)),
            out_features_fn=lambda m: int(m.w.shape[0]),
        )
        r0 = _RegSub(mx.array(rng.standard_normal((6, 16)), dtype=mx.bfloat16))
        r1 = _RegSub(mx.array(rng.standard_normal((10, 16)), dtype=mx.bfloat16))
        rgrp = SpecBucketedLinearGroup([("r0", r0), ("r1", r1)], enable_fusion=True)
        assert rgrp.num_gemms == 1
        rout = rgrp(x)
        assert np.array_equal(_u16_bits(rout["r0"]), _u16_bits(r0(x)))
        assert np.array_equal(_u16_bits(rout["r1"]), _u16_bits(r1(x)))
    finally:
        _BUCKETABLE_REGISTRY.pop(_RegBase, None)


def test_mixed_l5_xort_q4_sibling_fusion_zero_ulp() -> None:
    from fast_shared.l5_d8 import L5D8Linear
    from fast_shared.xort_io import Xort3Linear

    rng = np.random.default_rng(2026)
    k_in = 128
    l5_d8_a = L5D8Linear.from_linear(_make_bf16_linear(rng, k_in, 16), bpw=4, input_transform="fwht64")
    l5_d8_b = L5D8Linear.from_linear(_make_bf16_linear(rng, k_in, 24), bpw=4, input_transform="fwht64")
    xort3_a = Xort3Linear.from_linear(_make_bf16_linear(rng, k_in, 16), n_alpha=1)
    xort3_b = Xort3Linear.from_linear(_make_bf16_linear(rng, k_in, 32), n_alpha=1)
    q4_a = nn.QuantizedLinear.from_linear(_make_bf16_linear(rng, k_in, 20), group_size=64, bits=4)

    entries = [
        ("q", l5_d8_a),
        ("k", xort3_a),
        ("v", l5_d8_b),
        ("gate", q4_a),
        ("aux", xort3_b),
    ]
    grp = SpecBucketedLinearGroup(entries, enable_fusion=True)
    assert grp.num_gemms == 3
    assert grp.names == ("q", "k", "v", "gate", "aux")
    assert isinstance(grp.buckets[0], L5D8Linear)
    assert isinstance(grp.buckets[1], Xort3Linear)
    assert isinstance(grp.buckets[2], nn.QuantizedLinear)
    assert grp._bucket_meta == [(["q", "v"], [16]), (["k", "aux"], [16]), (["gate"], [])]

    x = mx.array((rng.standard_normal((1, 3, k_in)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
    out = grp(x)
    refs = {"q": l5_d8_a(x), "k": xort3_a(x), "v": l5_d8_b(x), "gate": q4_a(x), "aux": xort3_b(x)}
    for nm, ref in refs.items():
        assert np.array_equal(_u16_bits(out[nm]), _u16_bits(ref)), f"0.0 ULP mismatch on {nm}"

    # Mismatched in_features across L5D8Linear fails cleanly.
    l5_d8_256 = L5D8Linear.from_linear(_make_bf16_linear(rng, 256, 16), bpw=4, input_transform="fwht64")
    with pytest.raises(ValueError, match="mismatched in_features"):
        SpecBucketedLinearGroup([("a", l5_d8_a), ("b", l5_d8_256)], enable_fusion=True)


def test_l5_lazy_import_order_guard_fresh_subprocess() -> None:
    """Import L5Linear directly without fast_shared.l5_io; SpecBucketedLinearGroup must still fuse it."""
    code = """
import sys
import mlx.core as mx
import mlx.nn as nn
import numpy as np
mx.set_default_device(mx.cpu)
from fast_shared.l5_metal import L5Linear
from fast_shared.kv_quant import SpecBucketedLinearGroup
assert "fast_shared.l5_io" not in sys.modules
rng = np.random.default_rng(7)
def mk(n):
    l = nn.Linear(64, n, bias=False)
    l.weight = mx.array(rng.standard_normal((n, 64)) * 0.05, dtype=mx.bfloat16)
    return L5Linear.from_linear(l, box_bits=4, input_transform="fwht64")
a, b = mk(16), mk(8)
g = SpecBucketedLinearGroup([("a", a), ("b", b)], enable_fusion=True)
assert g.num_gemms == 1
assert "fast_shared.l5_io" in sys.modules
x = mx.array(rng.standard_normal((2, 64)) * 0.2, dtype=mx.bfloat16)
out = g(x)
assert out["a"].shape == (2, 16) and out["b"].shape == (2, 8)
"""
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    env["PYTHONPATH"] = _FAST_SHARED_SRC
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Zero-MLX Import Isolation & Decimal UMA Bucket Caps
# ---------------------------------------------------------------------------


def test_shape_manifest_zero_mlx_import_isolation() -> None:
    code = """
import sys
class _BlockMlx:
    def find_spec(self, fullname, path, target=None):
        if fullname == "mlx" or fullname.startswith("mlx."):
            raise ImportError(f"blocked {fullname}")
        return None
sys.meta_path.insert(0, _BlockMlx())
import fast_shared.shape_manifest as sm
assert sm.SHAPE_MANIFEST_FORMAT_VERSION == 2
assert sm.decimal_uma_cap_bytes(16, 78) == 12_480_000_000
assert "mlx" not in sys.modules
assert "mlx.core" not in sys.modules
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = _FAST_SHARED_SRC
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_decimal_uma_cap_bytes_and_gb_vs_gib_safety() -> None:
    expected = {
        (8, 78): 6_240_000_000,
        (8, 80): 6_400_000_000,
        (16, 78): 12_480_000_000,
        (16, 80): 12_800_000_000,
        (24, 78): 18_720_000_000,
        (24, 80): 19_200_000_000,
        (36, 78): 28_080_000_000,
        (36, 80): 28_800_000_000,
        (48, 78): 37_440_000_000,
        (48, 80): 38_400_000_000,
    }
    assert DECIMAL_UMA_BUCKETS_GB == (8, 16, 24, 36, 48)
    assert DEFAULT_UMA_POLICY_PCTS == (78, 80)
    for (gb, pct), cap in expected.items():
        got = decimal_uma_cap_bytes(gb, pct)
        assert type(got) is int and got == cap

    # Boundary between 78% and 80% decimal 16 GB.
    ev_exact = evaluate_decimal_uma_buckets(12_480_000_000)
    assert ev_exact["16GB"]["policies"]["78%"]["fits"] is True
    assert ev_exact["16GB"]["policies"]["78%"]["headroom_bytes"] == 0
    assert ev_exact["16GB"]["bucket_bytes"] == 16_000_000_000
    assert ev_exact["16GB"]["binary_gib_bytes"] == 16 << 30

    ev_over_78 = evaluate_decimal_uma_buckets(12_480_000_001)
    assert ev_over_78["16GB"]["policies"]["78%"]["fits"] is False
    assert ev_over_78["16GB"]["policies"]["78%"]["headroom_bytes"] == -1
    assert ev_over_78["16GB"]["policies"]["80%"]["fits"] is True

    # 16 GiB * 0.78 = 13,400,297,963 B must NOT fit decimal 16 GB @ 80% (12,800,000,000 B)!
    gib_78 = (16 << 30) * 78 // 100
    ev_gib = evaluate_decimal_uma_buckets(gib_78)
    assert ev_gib["16GB"]["policies"]["80%"]["fits"] is False
    assert ev_gib["24GB"]["policies"]["78%"]["fits"] is True

    for bad_gb in (True, False, 0, -16, 16.0):
        with pytest.raises(ValueError):
            decimal_uma_cap_bytes(bad_gb)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        decimal_uma_cap_bytes(16, 75)
    assert decimal_uma_cap_bytes(16, 75, allow_custom_pct=True) == 12_000_000_000
    with pytest.raises(ValueError):
        decimal_uma_cap_bytes(16, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_decimal_uma_buckets(-1)


# ---------------------------------------------------------------------------
# 3. ShapeManifestIR v2 Round-Trip, Guards & Legacy 0.0 ULP Round-Trips
# ---------------------------------------------------------------------------


def test_shape_manifest_v2_roundtrip_and_fail_closed_guards(tmp_path: Path) -> None:
    d = tmp_path / "model_v2"
    d.mkdir()
    layer_p = d / "layer_00.safetensors"
    mx.save_safetensors(str(layer_p), {"layers.0.mlp.down_proj.weight": mx.zeros((4, 8), dtype=mx.bfloat16)})

    ir = ShapeManifestIR(
        root=d,
        format_version=SHAPE_MANIFEST_FORMAT_VERSION,
        source_kind="shape_v2",
        kind="mixed",
        default_codec="bf16",
        layer_files={0: "layer_00.safetensors"},
        projection_specs={
            "model.layers.0.mlp.gate_proj": {"codec": "xort3_g128", "k_dim": 128},
            "layers.0.mlp.up_proj": {"codec": "affine_q4_g64"},
        },
        layer_kv_modes={0: "q4_quarot"},
        layer_gdn_modes={0: "int8_ef4"},
        byte_accounting={"wired_weights_bytes": 12_000_000_000},
    )
    as_dict = ir.to_dict()
    assert "root" not in as_dict
    assert str(d) not in json.dumps(as_dict)
    assert list(as_dict.keys()) == sorted(as_dict.keys())
    # Prefix stripping
    assert ir.resolve_projection_spec("language_model.model.layers.0.mlp.gate_proj")["codec"] == "xort3_g128"
    assert ir.resolve_projection_spec("model.language_model.layers.0.mlp.up_proj")["codec"] == "affine_q4_g64"
    assert ir.resolve_projection_spec("model.layers.0.mlp.down_proj")["codec"] == "bf16"

    written = write_shape_manifest(ir)
    assert written == d / SHAPE_MANIFEST_FILENAME
    assert sorted(p.name for p in d.iterdir()) == ["layer_00.safetensors", SHAPE_MANIFEST_FILENAME]

    reloaded = discover_shape_manifest(d)
    assert reloaded.to_dict() == as_dict
    assert load_shape_layer_files(reloaded) == {0: layer_p.resolve()}
    assert load_shape_layer_files(reloaded, layers=[99]) == {}

    mp = d / SHAPE_MANIFEST_FILENAME
    # Invalid format_version
    for bad_fv in (1, 3, True, "2"):
        mp.write_text(json.dumps({"format_version": bad_fv, "layer_files": {"0": "layer_00.safetensors"}}), encoding="utf-8")
        with pytest.raises(ValueError, match="format_version"):
            discover_shape_manifest(d)
    mp.write_text(json.dumps({"layer_files": {"0": "layer_00.safetensors"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="format_version"):
        discover_shape_manifest(d)

    # Killed codecs fail closed even with allow_experimental=True
    for killed in sorted(KILLED_CODECS):
        mp.write_text(
            json.dumps({"format_version": 2, "default_codec": killed, "layer_files": {"0": "layer_00.safetensors"}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Row 267"):
            discover_shape_manifest(d, allow_experimental=True)

    # Unshipped codec requires allow_experimental=True
    mp.write_text(
        json.dumps({"format_version": 2, "default_codec": "future_codec_v9", "layer_files": {"0": "layer_00.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unshipped codec"):
        discover_shape_manifest(d, allow_experimental=False)
    assert discover_shape_manifest(d, allow_experimental=True).default_codec == "future_codec_v9"

    # KV mode < q4 rejected; q3_lm / carrier_kv behind allow_experimental only
    for bad_kv in ("q2", "q3", "int3", "q3_lm", "carrier_kv"):
        mp.write_text(
            json.dumps({"format_version": 2, "layer_files": {"0": "layer_00.safetensors"}, "layer_kv_modes": {"0": bad_kv}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="kv_mode"):
            discover_shape_manifest(d, allow_experimental=False)
    mp.write_text(
        json.dumps({"format_version": 2, "layer_files": {"0": "layer_00.safetensors"}, "layer_kv_modes": {"0": "q3_lm"}}),
        encoding="utf-8",
    )
    assert discover_shape_manifest(d, allow_experimental=True).layer_kv_modes == {0: "q3_lm"}
    mp.write_text(
        json.dumps({"format_version": 2, "layer_files": {"0": "layer_00.safetensors"}, "layer_kv_modes": {"0": "q2"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="kv_mode"):
        discover_shape_manifest(d, allow_experimental=True)

    # Path traversal & symlink escape
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"nope")
    link = d / "escape.safetensors"
    link.symlink_to(outside)
    for bad_rel in ("../outside.safetensors", str(outside), "sub\\layer.safetensors", "bad\x00.safetensors", "layer.bin", "escape.safetensors"):
        mp.write_text(
            json.dumps({"format_version": 2, "layer_files": {"0": bad_rel}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            discover_shape_manifest(d)

    # permutation_file traversal
    mp.write_text(
        json.dumps({"format_version": 2, "moe_tiers": {"0": {"permutation_file": "../p.npy"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        discover_shape_manifest(d)


def test_legacy_l5_xort_e8_omx_discovery_and_zero_ulp_roundtrip(tmp_path: Path) -> None:
    from fast_shared.e8_lattice import (
        discover_e8_layer_files,
        load_e8_switch_glu_adapter,
        quantize_e8_layer_weights,
    )
    from fast_shared.l5_d8 import L5D8Linear
    from fast_shared.l5_metal import L5Linear
    from fast_shared.l5_io import (
        discover_l5_layer_files,
        extract_l5_linear_tensors,
        load_l5_layer_tensors,
        load_l5_linear,
        save_l5_layer_safetensors,
        write_l5_manifest,
    )
    from fast_shared.xort_io import (
        XORT_CODEC_XORT2,
        XORT_CODEC_XORT3,
        Xort3Linear,
        XortLayerManifest,
        XortLinear,
        discover_xort_layer_files,
        load_xort_layer_tensors,
        load_xort_linear,
        save_xort_layer_safetensors,
    )

    rng = np.random.default_rng(99)
    k_in = 128
    x = mx.array((rng.standard_normal((2, k_in)) * 0.2).astype(np.float32), dtype=mx.bfloat16)

    # 1. Legacy L5 (v2 l5_d8_g128_4bpw)
    l5_dir = tmp_path / "l5"
    l5_dir.mkdir()
    l5_mod = L5D8Linear.from_linear(_make_bf16_linear(rng, k_in, 16, bias=True), bpw=4, input_transform="fwht64")
    stem_l5 = "layers.0.mlp.gate_proj"
    rel_l5 = save_l5_layer_safetensors(l5_dir, 0, extract_l5_linear_tensors(l5_mod, stem_l5))
    write_l5_manifest(
        l5_dir,
        kind="dense",
        layer_files={0: rel_l5},
        codec="l5_d8_g128_4bpw",
        input_transform="fwht64",
        format_version=2,
    )
    l5_man = discover_l5_layer_files(l5_dir)
    sm_l5 = discover_shape_manifest(l5_dir)
    assert sm_l5.source_kind == "legacy_l5"
    l5_tensors = load_l5_layer_tensors(l5_dir, 0, rel_l5)
    ref_l5 = load_l5_linear(l5_tensors, stem_l5, manifest=l5_man)
    got_l5 = load_shape_projection(sm_l5, l5_tensors, f"language_model.model.{stem_l5}")
    assert np.array_equal(_u16_bits(got_l5(x)), _u16_bits(ref_l5(x)))
    # Writing discovered legacy IR to shape_manifest.json also round-trips 0.0 ULP and takes priority over l5_manifest.json.
    write_shape_manifest(sm_l5)
    sm_l5_v2 = discover_shape_manifest(l5_dir)
    assert sm_l5_v2.source_kind == "legacy_l5"
    got_l5_v2 = load_shape_projection(sm_l5_v2, l5_tensors, stem_l5)
    assert np.array_equal(_u16_bits(got_l5_v2(x)), _u16_bits(ref_l5(x)))

    # 1b. Legacy L5 v1 (l5_box_g64) round-trip (preserving dual_grid=l5_box.dual_grid)
    l5_v1_dir = tmp_path / "l5_v1"
    l5_v1_dir.mkdir()
    l5_box = L5Linear.from_linear(_make_bf16_linear(rng, k_in, 16, bias=False), box_bits=4, input_transform="fwht64")
    rel_l5_v1 = save_l5_layer_safetensors(l5_v1_dir, 0, extract_l5_linear_tensors(l5_box, stem_l5))
    write_l5_manifest(
        l5_v1_dir,
        kind="dense",
        layer_files={0: rel_l5_v1},
        box_bits=4,
        input_transform="fwht64",
        dual_grid=l5_box.dual_grid,
    )
    l5_v1_man = discover_l5_layer_files(l5_v1_dir)
    sm_l5_v1 = discover_shape_manifest(l5_v1_dir)
    assert sm_l5_v1.source_kind == "legacy_l5" and sm_l5_v1.default_codec == "l5_box_g64"
    t_l5_v1 = load_l5_layer_tensors(l5_v1_dir, 0, rel_l5_v1)
    ref_l5_v1 = load_l5_linear(t_l5_v1, stem_l5, manifest=l5_v1_man)
    got_l5_v1 = load_shape_projection(sm_l5_v1, t_l5_v1, stem_l5)
    assert np.array_equal(_u16_bits(got_l5_v1(x)), _u16_bits(ref_l5_v1(x)))
    assert np.array_equal(_u16_bits(got_l5_v1(x)), _u16_bits(l5_box(x)))

    # 2. Legacy XORT (xort3_g128)
    xort_dir = tmp_path / "xort"
    xort_dir.mkdir()
    x3_mod = Xort3Linear.from_linear(_make_bf16_linear(rng, k_in, 16, bias=True), n_alpha=1)
    stem_x = "layers.0.self_attn.k_proj"
    rel_x = save_xort_layer_safetensors(
        xort_dir,
        0,
        {f"{stem_x}.packed": x3_mod.packed, f"{stem_x}.meta": x3_mod.meta, f"{stem_x}.bias": x3_mod.bias},
        codec=XORT_CODEC_XORT3,
    )
    (xort_dir / "xort_manifest.json").write_text(
        json.dumps({"format_version": 1, "kind": "dense", "codec": XORT_CODEC_XORT3, "L": x3_mod.L, "layer_files": {"0": rel_x}, "k_dims": {stem_x: k_in}}),
        encoding="utf-8",
    )
    xm = discover_xort_layer_files(xort_dir)
    assert isinstance(xm, XortLayerManifest)
    sm_x = discover_shape_manifest(xort_dir)
    assert sm_x.source_kind == "legacy_xort"
    x_tensors = load_xort_layer_tensors(xort_dir, 0, rel_x)
    ref_x = load_xort_linear(x_tensors, stem_x, manifest=xm)
    got_x = load_shape_projection(sm_x, x_tensors, f"model.{stem_x}")
    assert np.array_equal(_u16_bits(got_x(x)), _u16_bits(ref_x(x)))

    # 2b. Legacy XORT2 (xort_g128) round-trip
    x2_dir = tmp_path / "xort2"
    x2_dir.mkdir()
    x2_mod = XortLinear.from_linear(_make_bf16_linear(rng, k_in, 16, bias=False), L=12, n_alpha=1)
    rel_x2 = save_xort_layer_safetensors(
        x2_dir, 0, {f"{stem_x}.packed": x2_mod.packed, f"{stem_x}.meta": x2_mod.meta}, codec=XORT_CODEC_XORT2
    )
    (x2_dir / "xort_manifest.json").write_text(
        json.dumps({"format_version": 1, "kind": "dense", "codec": XORT_CODEC_XORT2, "L": 12, "layer_files": {"0": rel_x2}, "k_dims": {stem_x: k_in}}),
        encoding="utf-8",
    )
    sm_x2 = discover_shape_manifest(x2_dir)
    t_x2 = load_xort_layer_tensors(x2_dir, 0, rel_x2)
    assert np.array_equal(_u16_bits(load_shape_projection(sm_x2, t_x2, stem_x)(x)), _u16_bits(x2_mod(x)))

    # 3. Legacy E8
    e8_dir = tmp_path / "e8"
    e8_dir.mkdir()
    w_gu = (rng.standard_normal((2, 128, k_in)) * 0.08).astype(np.float32)
    w_dn = (rng.standard_normal((2, k_in, 64)) * 0.08).astype(np.float32)
    gu_c, gu_s = quantize_e8_layer_weights(w_gu, bits=2, apply_fwht=True, compand_mode="wc1_c")
    dn_c, dn_s = quantize_e8_layer_weights(w_dn, bits=2, apply_fwht=True, compand_mode="wc1_c")
    mx.eval(gu_c, gu_s, dn_c, dn_s)  # guard: allow-eval
    rel_e8 = "layer_00.safetensors"
    mx.save_safetensors(
        str(e8_dir / rel_e8),
        {
            "layers.0.mlp.switch_mlp.gate_up_proj.codes": gu_c,
            "layers.0.mlp.switch_mlp.gate_up_proj.scales": gu_s,
            "layers.0.mlp.switch_mlp.down_proj.codes": dn_c,
            "layers.0.mlp.switch_mlp.down_proj.scales": dn_s,
        },
    )
    (e8_dir / "e8_manifest.json").write_text(
        json.dumps({"bits": 2, "symmetric": True, "compand_mode": "wc1_c", "input_transform": "fwht64", "layer_files": {"0": rel_e8}}),
        encoding="utf-8",
    )
    em = discover_e8_layer_files(e8_dir)
    sm_e8 = discover_shape_manifest(e8_dir)
    assert sm_e8.source_kind == "legacy_e8"
    ref_e8 = load_e8_switch_glu_adapter(e8_dir, 0, rel_e8, manifest=em, inline_2b=False)
    raw_e8 = dict(mx.load(str(e8_dir / rel_e8)))
    got_gu = load_shape_projection(sm_e8, raw_e8, "layers.0.mlp.switch_mlp.gate_up_proj")
    assert np.array_equal(np.asarray(got_gu.codes), np.asarray(ref_e8.gate_up_proj.codes))
    assert np.array_equal(np.asarray(got_gu.scales), np.asarray(ref_e8.gate_up_proj.scales))

    # 4. Legacy config.json["omx_xort"] + plain config.json miss
    omx_dir = tmp_path / "omx"
    omx_dir.mkdir()
    (omx_dir / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 2,
                "num_experts": 16,
                "omx_xort": {
                    "format": "omx_xort_v1",
                    "xort_L": 12,
                    "hot_format": "xort3_g128",
                    "gu_layout": "split",
                    "act": "swiglu",
                    "n_hot_per_layer": [4, 2],
                },
            }
        ),
        encoding="utf-8",
    )
    sm_omx = discover_shape_manifest(omx_dir)
    assert sm_omx.source_kind == "legacy_omx"
    assert sm_omx.default_codec == "omx_xort_v1"
    assert sm_omx.moe_tiers[0]["n_hot"] == 4 and sm_omx.moe_tiers[1]["n_hot"] == 2
    assert list(discover_shape_manifest(omx_dir, layers=[1]).moe_tiers.keys()) == [1]

    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    (plain_dir / "config.json").write_text(json.dumps({"hidden_size": 128}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match=SHAPE_MANIFEST_FILENAME):
        discover_shape_manifest(plain_dir)

    # 5. Standard bf16 & affine_q4_g64 projections via load_shape_projection
    bf_lin = _make_bf16_linear(rng, k_in, 16, bias=True)
    q4_lin = nn.QuantizedLinear.from_linear(_make_bf16_linear(rng, k_in, 16, bias=True), group_size=64, bits=4)
    mix_ir = ShapeManifestIR(
        root=tmp_path,
        projection_specs={
            "layers.0.bf": {"codec": "bf16"},
            "layers.0.q4": {"codec": "affine_q4_g64"},
        },
    )
    std_tensors = {
        "layers.0.bf.weight": bf_lin.weight,
        "layers.0.bf.bias": bf_lin.bias,
        "layers.0.q4.weight": q4_lin.weight,
        "layers.0.q4.scales": q4_lin.scales,
        "layers.0.q4.biases": q4_lin.biases,
        "layers.0.q4.bias": q4_lin.bias,
    }
    assert np.array_equal(_u16_bits(load_shape_projection(mix_ir, std_tensors, "layers.0.bf")(x)), _u16_bits(bf_lin(x)))
    assert np.array_equal(_u16_bits(load_shape_projection(mix_ir, std_tensors, "layers.0.q4")(x)), _u16_bits(q4_lin(x)))

    # 6. Auto-discovery priority: shape_manifest > l5 > xort > e8 > config.json["omx_xort"]
    prio = tmp_path / "prio"
    prio.mkdir()
    mx.save_safetensors(str(prio / "l0.safetensors"), {"dummy": mx.zeros((1,), dtype=mx.uint32)})
    (prio / "config.json").write_text((omx_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    assert discover_shape_manifest(prio).source_kind == "legacy_omx"
    (prio / "e8_manifest.json").write_text(
        json.dumps({"bits": 2, "symmetric": True, "layer_files": {"0": "l0.safetensors"}}), encoding="utf-8"
    )
    assert discover_shape_manifest(prio).source_kind == "legacy_e8"
    (prio / "xort_manifest.json").write_text(
        json.dumps({"format_version": 1, "kind": "dense", "codec": XORT_CODEC_XORT2, "L": 12, "layer_files": {"0": "l0.safetensors"}}),
        encoding="utf-8",
    )
    assert discover_shape_manifest(prio).source_kind == "legacy_xort"
    write_l5_manifest(prio, kind="dense", layer_files={0: "l0.safetensors"}, box_bits=4)
    assert discover_shape_manifest(prio).source_kind == "legacy_l5"
    write_shape_manifest(ShapeManifestIR(root=prio, source_kind="shape_v2", layer_files={0: "l0.safetensors"}))
    assert discover_shape_manifest(prio).source_kind == "shape_v2"


# ---------------------------------------------------------------------------
# 4. Blind-Review Hardening Regressions (P1-3, P2-4, P2-5, P2-9)
# ---------------------------------------------------------------------------


def test_shape_manifest_strict_json_symlink_and_codec_regressions(tmp_path: Path) -> None:
    import fast_shared.shape_manifest as sm
    from fast_shared.kv_quant import concat_compatible_linears, linear_quant_spec_key
    from fast_shared.l5_d8 import L5D8Linear
    from fast_shared.l5_io import extract_l5_linear_tensors

    d = tmp_path / "hardened"
    d.mkdir()
    l0 = d / "l0.safetensors"
    mx.save_safetensors(str(l0), {"x": mx.zeros((1,), dtype=mx.uint32)})
    mp = d / SHAPE_MANIFEST_FILENAME

    # Duplicate JSON keys rejected.
    mp.write_text('{"format_version": 2, "format_version": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        discover_shape_manifest(d)

    # NaN / Infinity / -Infinity rejected on read and write.
    for tok in ("NaN", "Infinity", "-Infinity"):
        mp.write_text(f'{{"format_version": 2, "extra_metadata": {{"v": {tok}}}}}', encoding="utf-8")
        with pytest.raises(ValueError, match="Non-standard JSON constant"):
            discover_shape_manifest(d)
    for bad_f in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            write_shape_manifest(ShapeManifestIR(root=d, extra_metadata={"v": bad_f}))

    # Oversized manifest cap (both explicit max_bytes and default 16 MiB via sparse file).
    mp.write_text(json.dumps({"format_version": 2, "extra_metadata": {"pad": "a" * 512}}), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds limit"):
        sm._read_json_object_strict(d, SHAPE_MANIFEST_FILENAME, max_bytes=128)
    with open(mp, "wb") as fp:
        fp.truncate((16 << 20) + 1)
    with pytest.raises(ValueError, match="exceeds limit"):
        discover_shape_manifest(d)

    # Post-normalization duplicate keys & strict ASCII uint layer indices.
    for bad_idx in ("00", "01", "0_1", " 0", "0 ", "+0", "-1", "\u0660"):
        mp.write_text(json.dumps({"format_version": 2, "layer_kv_modes": {bad_idx: "q8"}}), encoding="utf-8")
        with pytest.raises(ValueError, match="layer index"):
            discover_shape_manifest(d)
    mp.write_text(
        json.dumps(
            {
                "format_version": 2,
                "projection_specs": {
                    "model.layers.0.q": {"codec": "bf16"},
                    "layers.0.q": {"codec": "bf16"},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate normalized projection_specs"):
        discover_shape_manifest(d)

    # Symlink escape (outside root), in-root symlink (O_NOFOLLOW), and dangling symlink.
    outside_m = tmp_path / "ext_manifest.json"
    outside_m.write_text('{"format_version": 2}', encoding="utf-8")
    mp.unlink()
    mp.symlink_to(outside_m)
    with pytest.raises(ValueError, match="escapes manifest root"):
        discover_shape_manifest(d)

    inside_m = d / "real_manifest.json"
    inside_m.write_text('{"format_version": 2}', encoding="utf-8")
    mp.unlink()
    mp.symlink_to(inside_m)
    with pytest.raises(ValueError, match="Symlink rejected"):
        discover_shape_manifest(d)

    mp.unlink()
    mp.symlink_to(d / "does_not_exist.json")
    with pytest.raises(ValueError, match="Symlink rejected"):
        discover_shape_manifest(d)
    mp.unlink()

    # Symlinked legacy manifest also rejected.
    l5_link = d / "l5_manifest.json"
    l5_link.symlink_to(inside_m)
    with pytest.raises(ValueError, match="Symlink rejected"):
        discover_shape_manifest(d)
    l5_link.unlink()

    # Nested head_spec["bitwoven_lm_head"] traversal.
    mp.write_text(
        json.dumps({"format_version": 2, "head_spec": {"bitwoven_lm_head": {"hi4_file": "../x.safetensors"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        discover_shape_manifest(d)
    mp.write_text(
        json.dumps({"format_version": 2, "head_spec": {"bitwoven_lm_head": "bad"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bitwoven_lm_head"):
        discover_shape_manifest(d)

    # moe_tiers format & integer validations (P2-5).
    for bad_tier in (
        {"hot_format": ""},
        {"hot_format": 123},
        {"cold_format": "bw16_r3"},
        {"cold_format": "none"},
        {"n_hot": 5, "num_experts": 4},
        {"n_hot": True},
        {"xort_L": True},
        {"xort_L": 0},
    ):
        mp.write_text(json.dumps({"format_version": 2, "moe_tiers": {"0": bad_tier}}), encoding="utf-8")
        with pytest.raises(ValueError):
            discover_shape_manifest(d)
    mp.unlink()

    # Empty "omx_xort": {} treated as absent -> FileNotFoundError; bool num_hidden_layers rejected.
    empty_omx = tmp_path / "empty_omx"
    empty_omx.mkdir()
    (empty_omx / "config.json").write_text(json.dumps({"hidden_size": 128, "omx_xort": {}}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        discover_shape_manifest(empty_omx)
    (empty_omx / "config.json").write_text(
        json.dumps({"num_hidden_layers": True, "num_experts": 4, "omx_xort": {"format": "omx_xort_v1", "xort_L": 12, "n_hot_per_layer": []}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="num_hidden_layers"):
        discover_shape_manifest(empty_omx)

    # Mixed L5 dual_grid=True legacy default + l5_d8 override (P2-4).
    rng = np.random.default_rng(123)
    d8_mod = L5D8Linear.from_linear(_make_bf16_linear(rng, 128, 16), bpw=4, input_transform="fwht64")
    d8_tensors = extract_l5_linear_tensors(d8_mod, "layers.0.mlp.up")
    mix_l5 = ShapeManifestIR(
        root=d,
        source_kind="legacy_l5",
        default_codec="l5_box_g64",
        projection_specs={"layers.0.mlp.up": {"codec": "l5_d8_g128_4bpw"}},
        extra_metadata={"legacy_l5_defaults": {"box_bits": 4, "dual_grid": True, "input_transform": "fwht64"}},
    )
    spec_up = mix_l5.resolve_projection_spec("layers.0.mlp.up")
    assert "dual_grid" not in spec_up
    loaded_d8 = load_shape_projection(mix_l5, d8_tensors, "layers.0.mlp.up")
    assert isinstance(loaded_d8, L5D8Linear)

    bad_d8 = ShapeManifestIR(
        root=d,
        default_codec="l5_box_g64",
        projection_specs={"layers.0.mlp.up": {"codec": "l5_d8_g128_4bpw", "dual_grid": True}},
    )
    with pytest.raises(ValueError, match="dual_grid=True"):
        load_shape_projection(bad_d8, d8_tensors, "layers.0.mlp.up")

    # Legacy XORT mixed-prefix merge (P2-4).
    xmix = tmp_path / "xmix"
    xmix.mkdir()
    mx.save_safetensors(str(xmix / "l0.safetensors"), {"dummy": mx.zeros((1,), dtype=mx.uint32)})
    (xmix / "xort_manifest.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "kind": "dense",
                "codec": "xort_g128",
                "L": 12,
                "layer_files": {"0": "l0.safetensors"},
                "codecs": {"layers.0.q": "xort3_g128"},
                "k_dims": {"model.layers.0.q": 128},
            }
        ),
        encoding="utf-8",
    )
    sm_xmix = discover_shape_manifest(xmix)
    assert sm_xmix.projection_specs["layers.0.q"] == {"codec": "xort3_g128", "k_dim": 128}
    (xmix / "xort_manifest.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "kind": "dense",
                "codec": "xort_g128",
                "L": 12,
                "layer_files": {"0": "l0.safetensors"},
                "codecs": {"layers.0.q": "xort3_g128", "model.layers.0.q": "xort_g128"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting normalized codec"):
        discover_shape_manifest(xmix)

    # E8 cl1152_weights-only prefixed lookup (P2-4).
    e8_ir = ShapeManifestIR(root=d, default_codec="e8")
    cl_arr = mx.zeros((2, 16, 36), dtype=mx.uint32)
    e8_mod = load_shape_projection(
        e8_ir,
        {"model.layers.0.e8.cl1152_weights": cl_arr},
        "layers.0.e8",
        bits=2,
        out_dim=16,
        in_dim=128,
    )
    assert e8_mod.cl1152_weights is not None

    # Missing affine biases & non-2D weight validation (P2-4).
    q4 = nn.QuantizedLinear.from_linear(_make_bf16_linear(rng, 128, 16), group_size=64, bits=4)
    q_ir = ShapeManifestIR(root=d, projection_specs={"layers.0.q": {"codec": "affine_q4_g64"}, "layers.0.b": {"codec": "bf16"}})
    with pytest.raises(ValueError, match="biases"):
        load_shape_projection(q_ir, {"layers.0.q.weight": q4.weight, "layers.0.q.scales": q4.scales}, "layers.0.q")
    with pytest.raises(ValueError, match="Incompatible quantized"):
        load_shape_projection(
            q_ir,
            {"layers.0.q.weight": q4.weight[None], "layers.0.q.scales": q4.scales, "layers.0.q.biases": q4.biases},
            "layers.0.q",
        )
    with pytest.raises(ValueError, match="2D dense"):
        load_shape_projection(q_ir, {"layers.0.b.weight": mx.zeros((4,), dtype=mx.bfloat16)}, "layers.0.b")

    # P2-9: concat_compatible_linears preserves mxfp4 mode & rejects mixed modes; spec key remains 5-tuple.
    mxfp_a = nn.QuantizedLinear.from_linear(_make_bf16_linear(rng, 128, 16), group_size=32, bits=4, mode="mxfp4")
    mxfp_b = nn.QuantizedLinear.from_linear(_make_bf16_linear(rng, 128, 24), group_size=32, bits=4, mode="mxfp4")
    assert len(linear_quant_spec_key(mxfp_a)) == 5
    fused_mx = concat_compatible_linears([mxfp_a, mxfp_b])
    assert getattr(fused_mx, "mode", None) == "mxfp4"
    x_in = mx.array((rng.standard_normal((2, 128)) * 0.2).astype(np.float32), dtype=mx.bfloat16)
    y_cat = fused_mx(x_in)
    y_ref = mx.concatenate([mxfp_a(x_in), mxfp_b(x_in)], axis=-1)
    assert np.array_equal(_u16_bits(y_cat), _u16_bits(y_ref))

    aff_nob = nn.QuantizedLinear(128, 16, bias=False, group_size=32, bits=4, mode="affine")
    aff_nob.biases = None
    with pytest.raises(ValueError, match="mismatched modes"):
        concat_compatible_linears([mxfp_a, aff_nob])
