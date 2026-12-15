"""Pure-CPU unit tests for fail-closed XORT/L5 manifest discovery and skip-key helpers (fs-cjbb)."""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from fast_shared.l5_io import (
    L5_MANIFEST_FILENAME,
    discover_l5_layer_files,
    discover_l5_layer_projections,
    l5_manifest_skip_keys,
    save_l5_layer_safetensors,
    write_l5_manifest,
)
from fast_shared.xort_io import (
    XORT_MANIFEST_FILENAME,
    discover_xort_layer_files,
    discover_xort_layer_projections,
    inspect_xort_safetensor_header_keys,
    save_xort_layer_safetensors,
    xort_manifest_skip_keys,
)


@pytest.fixture(autouse=True)
def _force_cpu() -> Iterator[None]:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _write_xort_dir(
    root: Path,
    layer_tensors: dict[int, dict[str, mx.array]],
    *,
    manifest_overrides: dict[str, Any] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    layer_files: dict[str, str] = {}
    for li, tensors in sorted(layer_tensors.items()):
        rel = save_xort_layer_safetensors(root, li, tensors)
        layer_files[str(li)] = rel
    payload: dict[str, Any] = {
        "format_version": 1,
        "codec": "xort3_g128",
        "kind": "dense",
        "L": 12,
        "layer_files": layer_files,
    }
    if manifest_overrides:
        payload.update(manifest_overrides)
    (root / XORT_MANIFEST_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
    return root


def _pair(stem: str, *, include_bias: bool = False, moe: bool = False) -> dict[str, mx.array]:
    out = {
        f"{stem}.packed": mx.zeros((2, 4, 12) if moe else (4, 12), dtype=mx.uint32),
        f"{stem}.meta": mx.zeros((2, 4, 1) if moe else (4, 1), dtype=mx.uint32),
    }
    if include_bias:
        out[f"{stem}.bias"] = mx.zeros((4,), dtype=mx.bfloat16)
    return out


def test_xort_skip_keys_exact_and_never_skips_protected_tensors(tmp_path: Path) -> None:
    xdir = _write_xort_dir(
        tmp_path / "xort",
        {
            0: {
                **_pair("layers.0.linear_attn.in_proj_qkv"),
                **_pair("layers.0.linear_attn.out_proj", include_bias=True),
                **_pair("layers.0.mlp.down_proj"),
            },
        },
        manifest_overrides={
            "k_dims": {
                "layers.0.linear_attn.in_proj_qkv": 128,
                "layers.0.linear_attn.out_proj": 128,
                "layers.0.mlp.down_proj": 128,
            }
        },
    )
    manifest = discover_xort_layer_files(xdir, num_hidden_layers=2)
    w_map, b_map = discover_xort_layer_projections(manifest, num_hidden_layers=2)
    assert w_map == {
        0: {
            "layers.0.linear_attn.in_proj_qkv",
            "layers.0.linear_attn.out_proj",
            "layers.0.mlp.down_proj",
        }
    }
    assert b_map == {0: {"layers.0.linear_attn.out_proj"}}

    must_skip = {
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.in_proj_qkv.scales",
        "model.layers.0.linear_attn.in_proj_qkv.biases",
        "language_model.model.layers.0.linear_attn.out_proj.weight",
        "language_model.model.layers.0.linear_attn.out_proj.bias",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "layers.0.mlp.down_proj.scales",
    }
    must_keep = {
        "model.layers.0.linear_attn.in_proj_qkv.bias",  # overlay omitted bias
        "model.layers.0.linear_attn.in_proj_z.weight",
        "model.layers.0.linear_attn.A_log",
        "model.layers.0.linear_attn.dt_bias",
        "model.layers.0.linear_attn.conv1d.weight",
        "model.layers.0.linear_attn.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.layers.0.mlp.shared_expert_gate.weight",
        "model.layers.1.mlp.down_proj.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.norm.weight",
        "mtp.layers.0.mlp.down_proj.weight",
        "model.visual.blocks.0.mlp.down_proj.weight",
    }
    skipped = xort_manifest_skip_keys(
        manifest, must_skip | must_keep, num_hidden_layers=2, architecture="qwen3"
    )
    assert skipped == must_skip


def test_xort_skip_keys_moe_shared_expert_and_gemma4_expansions(tmp_path: Path) -> None:
    q4_dir = _write_xort_dir(
        tmp_path / "xort_q4",
        {
            0: {
                **_pair("layers.0.mlp.switch_mlp.gate_up_proj", moe=True),
                **_pair("layers.0.mlp.switch_mlp.down_proj", moe=True),
                **_pair("layers.0.mlp.shared_expert.down_proj"),
            },
        },
        manifest_overrides={"codec": "xort_g128", "kind": "mixed"},
    )
    q4_man = discover_xort_layer_files(q4_dir, num_hidden_layers=2)
    q4_skip_expected = {
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales",
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.biases",
        "language_model.model.layers.0.mlp.experts.0.gate_proj.weight",
        "language_model.model.layers.0.mlp.experts.gate_up_proj",
        "language_model.model.layers.0.mlp.shared_expert.down_proj.weight",
        "language_model.model.layers.0.mlp.shared_expert.down_proj.weight_scale_inv",
    }
    q4_keep_expected = {
        "language_model.model.layers.0.mlp.gate.weight",
        "language_model.model.layers.0.mlp.shared_expert.gate_proj.weight",
        "language_model.model.layers.0.mlp.shared_expert_gate.weight",
        "language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight",
    }
    assert (
        xort_manifest_skip_keys(
            q4_man, q4_skip_expected | q4_keep_expected, num_hidden_layers=2, architecture="qwen4"
        )
        == q4_skip_expected
    )

    g4_dir = _write_xort_dir(
        tmp_path / "xort_g4",
        {
            0: {
                **_pair("layers.0.self_attn.qkv_proj"),
                **_pair("layers.0.mlp.gate_up_proj"),
                **_pair("layers.0.mlp.switch_mlp.gate_up_proj", moe=True),
                **_pair("layers.0.mlp.switch_mlp.down_proj", moe=True),
            },
        },
        manifest_overrides={"codec": "xort_g128", "kind": "mixed"},
    )
    g4_man = discover_xort_layer_files(g4_dir, num_hidden_layers=2)
    g4_skip_expected = {
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.k_proj.scales",
        "model.language_model.layers.0.self_attn.v_proj.biases",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.0.mlp.up_proj.weight",
        "model.language_model.layers.0.experts.switch_glu.gate_proj.weight",
        "model.language_model.layers.0.experts.0.down_proj.scales",
    }
    g4_keep_expected = {
        "model.language_model.layers.0.self_attn.o_proj.weight",
        "model.language_model.layers.0.self_attn.k_norm.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.language_model.layers.0.router.proj.weight",
        "model.language_model.layers.0.router.scale",
        "model.language_model.layers.0.per_layer_input_gate.weight",
    }
    assert (
        xort_manifest_skip_keys(
            g4_man, g4_skip_expected | g4_keep_expected, num_hidden_layers=2, architecture="gemma4"
        )
        == g4_skip_expected
    )

    # Matching L5 helper skips only verified projections and excludes protected keys.
    l5_dir = tmp_path / "l5_g4"
    rel = save_l5_layer_safetensors(
        l5_dir, 0, {"layers.0.mlp.gate_up_proj.fused": mx.zeros((4, 6), dtype=mx.uint32)}
    )
    write_l5_manifest(l5_dir, kind="dense", layer_files={0: rel})
    l5_man = discover_l5_layer_files(l5_dir)
    assert l5_manifest_skip_keys(
        l5_man,
        {
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.scales",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.router.proj.weight",
        },
        num_hidden_layers=1,
        architecture="gemma4",
    ) == {"model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.scales"}


def test_xort_layer_subset_allows_other_layer_k_dims_when_in_range(tmp_path: Path) -> None:
    xdir = _write_xort_dir(
        tmp_path / "xort_sub",
        {
            0: _pair("layers.0.mlp.down_proj"),
            1: _pair("layers.1.mlp.down_proj"),
        },
        manifest_overrides={
            "k_dims": {
                "layers.0.mlp.down_proj": 128,
                "layers.1.mlp.down_proj": 128,
            }
        },
    )
    man = discover_xort_layer_files(xdir, layers=[0], num_hidden_layers=2)
    w_map, _ = discover_xort_layer_projections(man, num_hidden_layers=2)
    assert w_map == {0: {"layers.0.mlp.down_proj"}}


def test_xort_and_l5_fail_closed_validation_and_symlinks(tmp_path: Path) -> None:
    # Missing manifest and missing layer file
    with pytest.raises(FileNotFoundError, match=XORT_MANIFEST_FILENAME):
        discover_xort_layer_files(tmp_path / "does_not_exist")

    missing_layer = tmp_path / "missing_layer"
    missing_layer.mkdir()
    (missing_layer / XORT_MANIFEST_FILENAME).write_text(
        json.dumps({"format_version": 1, "kind": "dense", "L": 12, "layer_files": {"0": "layer_00.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="layer 0"):
        discover_xort_layer_files(missing_layer)

    # Out-of-range, negative, duplicate, non-string layer file, bool L, bad format_version, duplicate JSON keys, NaN
    valid = _write_xort_dir(tmp_path / "valid", {0: _pair("layers.0.mlp.down_proj")})
    with pytest.raises(ValueError, match="out of range"):
        discover_xort_layer_files(valid, num_hidden_layers=0)

    mp = valid / XORT_MANIFEST_FILENAME
    orig_text = mp.read_text(encoding="utf-8")
    for raw_text in (
        "[]",
        '{"format_version": 1, "format_version": 1, "layer_files": {"0": "layer_00.safetensors"}}',
        '{"format_version": 1, "L": 12, "layer_files": {"0": "layer_00.safetensors"}, "extra_metadata": {"x": NaN}}',
        json.dumps({"format_version": 2, "layer_files": {"0": "layer_00.safetensors"}}),
        json.dumps({"format_version": True, "layer_files": {"0": "layer_00.safetensors"}}),
        json.dumps({"format_version": 1, "L": True, "layer_files": {"0": "layer_00.safetensors"}}),
        json.dumps({"format_version": 1, "layer_files": {"-1": "layer_00.safetensors"}}),
        json.dumps({"format_version": 1, "layer_files": {"00": "layer_00.safetensors"}}),
        json.dumps({"format_version": 1, "layer_files": {"0": "../escape.safetensors"}}),
        json.dumps({"format_version": 1, "layer_files": {"0": "/tmp/abs.safetensors"}}),
        json.dumps({"format_version": 1, "layer_files": {"0": "sub\\layer_00.safetensors"}}),
        json.dumps({"format_version": 1, "layer_files": {"0": 123}}),
        json.dumps({"format_version": 1, "layer_files": {"0": "layer_00.safetensors"}, "k_dims": None}),
        json.dumps({"format_version": 1, "layer_files": {"0": "layer_00.safetensors"}, "k_dims": {"layers.0.mlp.down_proj": True}}),
        json.dumps({"format_version": 1, "layer_files": {"0": "layer_00.safetensors"}, "k_dims": {"layers.0.mlp.down_proj": 0}}),
    ):
        mp.write_text(raw_text, encoding="utf-8")
        with pytest.raises(ValueError):
            discover_xort_layer_files(valid)
    mp.write_text(orig_text, encoding="utf-8")

    # Symlink rejection (in-root and outside-root) on XORT manifest & layer file & intermediate dir
    outside = tmp_path / "outside.safetensors"
    mx.save_safetensors(str(outside), _pair("layers.0.mlp.down_proj"))
    sym_layer_dir = tmp_path / "sym_layer"
    sym_layer_dir.mkdir()
    (sym_layer_dir / "layer_00.safetensors").symlink_to(outside)
    (sym_layer_dir / XORT_MANIFEST_FILENAME).write_text(orig_text, encoding="utf-8")
    with pytest.raises(ValueError, match="Symlink"):
        discover_xort_layer_files(sym_layer_dir)

    sym_inroot = tmp_path / "sym_inroot"
    sym_inroot.mkdir()
    real_in = sym_inroot / "real.safetensors"
    mx.save_safetensors(str(real_in), _pair("layers.0.mlp.down_proj"))
    (sym_inroot / "layer_00.safetensors").symlink_to(real_in)
    (sym_inroot / XORT_MANIFEST_FILENAME).write_text(orig_text, encoding="utf-8")
    with pytest.raises(ValueError, match="Symlink"):
        discover_xort_layer_files(sym_inroot)

    sym_sub = tmp_path / "sym_sub"
    sym_sub.mkdir()
    real_sub = sym_sub / "real_dir"
    real_sub.mkdir()
    mx.save_safetensors(str(real_sub / "layer_00.safetensors"), _pair("layers.0.mlp.down_proj"))
    (sym_sub / "link_dir").symlink_to(real_sub, target_is_directory=True)
    (sym_sub / XORT_MANIFEST_FILENAME).write_text(
        json.dumps({"format_version": 1, "layer_files": {"0": "link_dir/layer_00.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Symlink"):
        discover_xort_layer_files(sym_sub)

    sym_mp_dir = tmp_path / "sym_mp"
    sym_mp_dir.mkdir()
    (sym_mp_dir / "real.json").write_text(orig_text, encoding="utf-8")
    (sym_mp_dir / XORT_MANIFEST_FILENAME).symlink_to(sym_mp_dir / "real.json")
    with pytest.raises(ValueError, match="Symlink"):
        discover_xort_layer_files(sym_mp_dir)

    # L5 symlink rejection (manifest & layer file) and out-of-range check
    l5_sym = tmp_path / "l5_sym"
    rel_l5 = save_l5_layer_safetensors(
        l5_sym, 0, {"layers.0.mlp.down_proj.fused": mx.zeros((4, 6), dtype=mx.uint32)}
    )
    write_l5_manifest(l5_sym, kind="dense", layer_files={0: rel_l5})
    with pytest.raises(ValueError, match="out of range"):
        discover_l5_layer_projections(discover_l5_layer_files(l5_sym), num_hidden_layers=0)
    (l5_sym / rel_l5).unlink()
    (l5_sym / rel_l5).symlink_to(outside)
    with pytest.raises(ValueError, match="Symlink"):
        discover_l5_layer_files(l5_sym)

    l5_sym_m = tmp_path / "l5_sym_m"
    l5_sym_m.mkdir()
    (l5_sym_m / L5_MANIFEST_FILENAME).symlink_to(l5_sym / L5_MANIFEST_FILENAME)
    with pytest.raises(ValueError, match="Symlink"):
        discover_l5_layer_files(l5_sym_m)

    # Corrupt safetensors header
    corrupt_sf = tmp_path / "corrupt.safetensors"
    corrupt_sf.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="Truncated"):
        inspect_xort_safetensor_header_keys(corrupt_sf)
    corrupt_hdr = json.dumps({"layers.0.mlp.down_proj.packed": {"dtype": "U32", "shape": [4], "data_offsets": [0, 99999]}}).encode()
    corrupt_sf.write_bytes(len(corrupt_hdr).to_bytes(8, "little") + corrupt_hdr)
    with pytest.raises(ValueError, match="data_offsets"):
        inspect_xort_safetensor_header_keys(corrupt_sf)

    # Header-level projection mismatches / unpaired / protected / incomplete switch_mlp / bad k_dims
    bad_cases: list[tuple[dict[str, mx.array], dict[str, Any]]] = [
        ({"layers.0.mlp.down_proj.packed": mx.zeros((4, 12), dtype=mx.uint32)}, {}),
        ({"layers.0.mlp.down_proj.meta": mx.zeros((4, 1), dtype=mx.uint32)}, {}),
        ({**_pair("layers.0.mlp.down_proj"), "layers.0.mlp.up_proj.bias": mx.zeros((4,), dtype=mx.bfloat16)}, {}),
        ({"layers.0.mlp.down_proj.weight": mx.zeros((4, 4), dtype=mx.bfloat16)}, {}),
        (_pair("layers.1.mlp.down_proj"), {}),
        (_pair("layers.0.linear_attn.A_log"), {}),
        (_pair("layers.0.mlp.gate"), {}),
        (_pair("layers.0.input_layernorm"), {}),
        (_pair("layers.0.mlp.bogus_proj"), {}),
        (_pair("layers.0.mlp.switch_mlp.gate_up_proj", moe=True), {"codec": "xort_g128", "kind": "moe"}),
        (
            {
                **_pair("layers.0.mlp.switch_mlp.gate_up_proj", moe=True),
                **_pair("layers.0.mlp.switch_mlp.down_proj", moe=True),
            },
            {
                "codec": "xort_g128",
                "kind": "moe",
                "codecs": {"layers.0.mlp.switch_mlp.gate_up_proj": "xort3_g128"},
            },
        ),
        (
            {
                **_pair("layers.0.mlp.switch_mlp.gate_up_proj", moe=True),
                **_pair("layers.0.mlp.switch_mlp.down_proj", moe=True),
            },
            {"codec": "xort3_g128", "kind": "dense"},
        ),
        (_pair("layers.0.mlp.down_proj"), {"k_dims": {"layers.0.mlp.up_proj": 128}}),
        (_pair("layers.0.mlp.down_proj"), {"k_dims": {"not_a_layer": 128}}),
        (_pair("layers.0.mlp.down_proj"), {"k_dims": {"layers.9.mlp.down_proj": 128}}),
    ]
    for idx, (tensors, overrides) in enumerate(bad_cases):
        bd = _write_xort_dir(tmp_path / f"bad_case_{idx}", {0: tensors}, manifest_overrides=overrides)
        man = discover_xort_layer_files(bd, num_hidden_layers=2)
        with pytest.raises(ValueError):
            discover_xort_layer_projections(man, num_hidden_layers=2)


def test_inspect_xort_header_unresolved_tmp_relative_symlink_root_and_inroot_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_root = (tmp_path / "real_xort").resolve()
    real_root.mkdir()
    sf = real_root / "layer_00.safetensors"
    mx.save_safetensors(str(sf), _pair("layers.0.mlp.down_proj"))
    expected = {"layers.0.mlp.down_proj.packed", "layers.0.mlp.down_proj.meta"}

    # Symlinked root (both as `root` and via `path`) works for regular children
    sym_root = tmp_path / "sym_xort"
    sym_root.symlink_to(real_root, target_is_directory=True)
    assert inspect_xort_safetensor_header_keys(sym_root / "layer_00.safetensors", root=sym_root) == expected
    assert inspect_xort_safetensor_header_keys(sf, root=sym_root) == expected
    assert inspect_xort_safetensor_header_keys(sym_root / "layer_00.safetensors", root=real_root) == expected

    # Unresolved `/tmp/...` alias against resolved `/private/tmp/...` root on macOS
    real_str = str(real_root)
    if real_str.startswith("/private/tmp/"):
        tmp_alias = Path("/tmp/" + real_str[len("/private/tmp/") :])
        assert inspect_xort_safetensor_header_keys(tmp_alias / "layer_00.safetensors", root=real_root) == expected
        assert inspect_xort_safetensor_header_keys(sf, root=tmp_alias) == expected

    # Relative paths and `~/` expansion
    monkeypatch.chdir(tmp_path)
    assert inspect_xort_safetensor_header_keys(Path("sym_xort/layer_00.safetensors"), root=Path("real_xort")) == expected
    monkeypatch.chdir(real_root)
    assert inspect_xort_safetensor_header_keys(Path("layer_00.safetensors"), root=Path(".")) == expected
    monkeypatch.setenv("HOME", str(tmp_path))
    assert inspect_xort_safetensor_header_keys(Path("~/sym_xort/layer_00.safetensors"), root=Path("~/real_xort")) == expected

    # In-root leaf symlink, in-root dir symlink, in-root self-loop symlink, and root escape MUST fail
    leaf_link = real_root / "alias.safetensors"
    leaf_link.symlink_to(sf)
    with pytest.raises(ValueError, match="Symlink"):
        inspect_xort_safetensor_header_keys(leaf_link, root=real_root)
    with pytest.raises(ValueError, match="Symlink"):
        inspect_xort_safetensor_header_keys(sym_root / "alias.safetensors", root=real_root)

    sub_real = real_root / "sub_real"
    sub_real.mkdir()
    mx.save_safetensors(str(sub_real / "layer_01.safetensors"), _pair("layers.1.mlp.down_proj"))
    (real_root / "sub_link").symlink_to(sub_real, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        inspect_xort_safetensor_header_keys(sym_root / "sub_link/layer_01.safetensors", root=real_root)

    (real_root / "self_link").symlink_to(real_root, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        inspect_xort_safetensor_header_keys(sym_root / "self_link/layer_00.safetensors", root=real_root)

    outside = tmp_path / "outside_hdr.safetensors"
    mx.save_safetensors(str(outside), _pair("layers.0.mlp.down_proj"))
    with pytest.raises(ValueError, match="escapes"):
        inspect_xort_safetensor_header_keys(outside, root=real_root)
    with pytest.raises(ValueError, match="escapes"):
        inspect_xort_safetensor_header_keys(real_root / "../outside_hdr.safetensors", root=real_root)


def test_l5_io_strict_json_header_and_layer_validation(tmp_path: Path) -> None:
    from fast_shared.l5_io import inspect_l5_safetensor_header_keys

    d = tmp_path / "l5_strict"
    rel = save_l5_layer_safetensors(
        d, 0, {"layers.0.mlp.down_proj.fused": mx.zeros((4, 6), dtype=mx.uint32)}
    )
    write_l5_manifest(d, kind="dense", layer_files={0: rel})
    man = discover_l5_layer_files(d)

    # Bool and negative num_hidden_layers rejected; bool in layers filter rejected
    with pytest.raises(ValueError, match="num_hidden_layers"):
        discover_l5_layer_projections(man, num_hidden_layers=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_hidden_layers"):
        discover_l5_layer_projections(man, num_hidden_layers=-1)
    with pytest.raises(ValueError, match="layers"):
        discover_l5_layer_files(d, layers=[True])  # type: ignore[list-item]

    mp = d / L5_MANIFEST_FILENAME
    for raw_text in (
        f'{{"format_version": 1, "format_version": 1, "layer_files": {{"0": "{rel}"}}}}',
        f'{{"format_version": 1, "layer_files": {{"0": "{rel}"}}, "extra": NaN}}',
        f'{{"format_version": 1, "layer_files": {{"0": "{rel}"}}, "extra": Infinity}}',
        json.dumps({"format_version": 1, "layer_files": {"00": rel}}),
        json.dumps({"format_version": 1, "layer_files": {"+0": rel}}),
        json.dumps({"format_version": 1, "layer_files": {" 0 ": rel}}),
    ):
        mp.write_text(raw_text, encoding="utf-8")
        with pytest.raises(ValueError):
            discover_l5_layer_files(d)

    mp.write_text(json.dumps({"format_version": 1, "layer_files": {"-1": rel}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Negative layer index"):
        discover_l5_layer_files(d)

    # Corrupt L5 safetensors headers (duplicate keys, NaN, bad dtype/shape/data_offsets)
    bad_sf = tmp_path / "bad_l5.safetensors"
    for hdr_raw in (
        b'{"a": {"dtype": "U32", "shape": [1], "data_offsets": [0, 0]}, "a": {"dtype": "U32", "shape": [1], "data_offsets": [0, 0]}}',
        b'{"__metadata__": {"x": NaN}}',
        json.dumps({"a": {"dtype": "", "shape": [1], "data_offsets": [0, 0]}}).encode(),
        json.dumps({"a": {"dtype": "U32", "shape": [True], "data_offsets": [0, 0]}}).encode(),
        json.dumps({"a": {"dtype": "U32", "shape": [1], "data_offsets": [0, 999]}}).encode(),
    ):
        bad_sf.write_bytes(len(hdr_raw).to_bytes(8, "little") + hdr_raw)
        with pytest.raises(ValueError):
            inspect_l5_safetensor_header_keys(bad_sf)

