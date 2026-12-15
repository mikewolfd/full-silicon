"""Hermetic pure-CPU tests for safetensors bijection, reversible zero-probe & BF16 max-abs (`fs-2d07`)."""

from __future__ import annotations

import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import tracemalloc
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from fast_shared.safetensors_stream import (
    MAX_BF16_SCAN_CHUNK_BYTES,
    MAX_SAFETENSORS_HEADER_BYTES,
    RawTensor,
    SplitRule,
    TensorLocation,
    array_to_raw_tensor,
    bf16_u16_to_f32,
    default_family_split_hook,
    f32_to_bf16_u16,
    make_qwen3_split_hook,
    make_qwen4_split_hook,
    register_family_split_hook,
    run_reversible_zero_probe,
    scan_safetensors_file,
    stream_bf16_max_abs,
    verify_safetensors_module_bijection,
    write_safetensors_file,
    write_safetensors_index,
)


def _write_raw_st(path: Path, header_obj: dict[str, object], payload: bytes) -> Path:
    hdr_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload)
    return path


def test_bijection_and_scan_stay_mlx_free_in_fresh_subprocess_cpu(tmp_path: Path) -> None:
    arr_u16 = f32_to_bf16_u16(np.array([-3.5, 0.25, 2.0, -7.0], dtype=np.float32))
    st_path = tmp_path / "m.safetensors"
    write_safetensors_file(st_path, {"layers.0.w": RawTensor("BF16", (2, 2), arr_u16.reshape(2, 2))})

    code = (
        "import sys, numpy as np\n"
        "sys.modules['mlx'] = None\n"
        "sys.modules['mlx.core'] = None\n"
        "import fast_shared.safetensors_stream as ss\n"
        f"p = {str(st_path)!r}\n"
        "scan = ss.stream_bf16_max_abs(p)\n"
        "assert scan['max_abs'] == 7.0 and scan['n_elements'] == 4\n"
        "w_rt = ss.RawTensor('BF16', (2, 2), ss.f32_to_bf16_u16(np.array([-3.5, 0.25, 2.0, -7.0], dtype=np.float32)).reshape(2, 2))\n"
        "rep = ss.verify_safetensors_module_bijection(p, {'layers.0.w': w_rt}, verify_hashes=True)\n"
        "assert rep['ok'] and rep['n_mappings'] == 1\n"
        "buf = np.array([1.0, 2.0], dtype=np.float32)\n"
        "pr = ss.run_reversible_zero_probe(lambda: buf * 2.0, {'a': buf}, check_swap=False)\n"
        "assert pr['all_restored'] and pr['all_changed']\n"
        "assert sys.modules['mlx'] is None and sys.modules['mlx.core'] is None\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"


def test_qwen3_q_proj_chunked_and_interleaved_bijection_cpu(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    # 2 full-attn heads * 2 (Q/Gate) * head_dim=4 = 16 rows, hidden=8
    q_proj = rng.standard_normal((16, 8)).astype(np.float32)
    gate_a = rng.standard_normal((4, 8)).astype(np.float32)
    gate_b = rng.standard_normal((4, 8)).astype(np.float32)
    st_path = tmp_path / "qwen3.safetensors"
    write_safetensors_file(
        st_path,
        {
            "model.language_model.layers.0.linear_attn.in_proj_a.weight": array_to_raw_tensor(gate_a, "F32"),
            "model.language_model.layers.0.linear_attn.in_proj_b.weight": array_to_raw_tensor(gate_b, "F32"),
            "model.language_model.layers.1.self_attn.q_proj.weight": array_to_raw_tensor(q_proj, "F32"),
            "model.visual.blocks.0.attn.proj.weight": array_to_raw_tensor(np.ones((2, 2), dtype=np.float32), "F32"),
        },
    )

    # 1. Default chunked split [0:8], [8:16]
    rt_chunked = {
        "layers.0.linear_attn.in_proj_a.weight": SimpleNamespace(weight=gate_a.copy()),
        "layers.0.linear_attn.in_proj_b.weight": SimpleNamespace(weight=gate_b.copy()),
        "layers.1.self_attn.q_proj_query.weight": q_proj[:8].copy(),
        "layers.1.self_attn.q_proj_gate.weight": q_proj[8:].copy(),
    }
    rep = verify_safetensors_module_bijection(
        st_path,
        rt_chunked,
        family="qwen3",
        expected_layers=2,
        excluded_keys=("model.visual.blocks.0.attn.proj.weight",),
        verify_hashes=True,
    )
    assert rep["ok"] is True
    assert rep["n_source_tensors"] == 4
    assert rep["n_active_source_tensors"] == 3
    assert rep["n_excluded_source_tensors"] == 1
    assert rep["n_mappings"] == 4
    assert rep["n_splits"] == 1

    # Omitting a single linear_attn gate fails closed!
    rt_missing_gate = {k: v for k, v in rt_chunked.items() if k != "layers.0.linear_attn.in_proj_a.weight"}
    with pytest.raises(ValueError, match="uncovered_source_targets=.*in_proj_a"):
        verify_safetensors_module_bijection(
            st_path,
            rt_missing_gate,
            family="qwen3",
            excluded_keys=("model.visual.blocks.0.attn.proj.weight",),
        )

    # 2. Interleaved Qwen3.5 [num_heads, 2, head_dim, hidden] split
    reshaped = q_proj.reshape(2, 2, 4, 8)
    q_int = np.ascontiguousarray(reshaped[:, 0].reshape(8, 8))
    g_int = np.ascontiguousarray(reshaped[:, 1].reshape(8, 8))
    rt_interleaved = dict(rt_chunked)
    rt_interleaved["layers.1.self_attn.q_proj_query.weight"] = q_int
    rt_interleaved["layers.1.self_attn.q_proj_gate.weight"] = g_int
    rep_i = verify_safetensors_module_bijection(
        st_path,
        rt_interleaved,
        split_hook=make_qwen3_split_hook(head_dim=4),
        expected_layers=2,
        excluded_keys=("model.visual.blocks.0.attn.proj.weight",),
        verify_hashes=True,
    )
    assert rep_i["ok"] is True

    # Chunked runtime fails SHA-256 against interleaved hook
    with pytest.raises(ValueError, match="hash_mismatches"):
        verify_safetensors_module_bijection(
            st_path,
            rt_chunked,
            split_hook=make_qwen3_split_hook(head_dim=4),
            excluded_keys=("model.visual.blocks.0.attn.proj.weight",),
            verify_hashes=True,
        )


def test_qwen4_three_schema_bijection_and_mtp_isolation_cpu(tmp_path: Path) -> None:
    """Verify Qwen4 BF16 fused, FP8 unfused, MLX oQ4e-mtp schemas & W2-S5 MTP namespace isolation."""
    rng = np.random.default_rng(42)
    e, inter, hidden = 4, 6, 8

    # Shared logical BF16 expert weights across 2 trunk layers (0, 1) + 1 MTP layer (0)
    def _rand_bf16(shape: tuple[int, ...]) -> np.ndarray:
        return f32_to_bf16_u16(rng.standard_normal(shape).astype(np.float32))

    # Schema 1: BF16 fused (NO .weight suffix, NO transpose)
    # Co-locate layers.1 AND mtp.layers.0 in shard 2 (mirroring model-00031-of-00033.safetensors!)
    gu_l0 = _rand_bf16((e, 2 * inter, hidden))
    dn_l0 = _rand_bf16((e, hidden, inter))
    gu_l1 = _rand_bf16((e, 2 * inter, hidden))
    dn_l1 = _rand_bf16((e, hidden, inter))
    gu_mtp0 = _rand_bf16((e, 2 * inter, hidden))
    dn_mtp0 = _rand_bf16((e, hidden, inter))
    lm_head = _rand_bf16((16, hidden))
    vis_w = _rand_bf16((4, 4))

    bf16_dir = tmp_path / "qwen4_bf16"
    bf16_dir.mkdir()
    s1_map = {
        "lm_head.weight": RawTensor("BF16", lm_head.shape, lm_head),
        "model.visual.blocks.0.attn.proj.weight": RawTensor("BF16", vis_w.shape, vis_w),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": RawTensor("BF16", gu_l0.shape, gu_l0),
        "model.language_model.layers.0.mlp.experts.down_proj": RawTensor("BF16", dn_l0.shape, dn_l0),
    }
    s2_map = {
        "model.language_model.layers.1.mlp.experts.gate_up_proj": RawTensor("BF16", gu_l1.shape, gu_l1),
        "model.language_model.layers.1.mlp.experts.down_proj": RawTensor("BF16", dn_l1.shape, dn_l1),
        "mtp.layers.0.mlp.experts.gate_up_proj": RawTensor("BF16", gu_mtp0.shape, gu_mtp0),
        "mtp.layers.0.mlp.experts.down_proj": RawTensor("BF16", dn_mtp0.shape, dn_mtp0),
    }
    b1 = write_safetensors_file(bf16_dir / "model-00001-of-00002.safetensors", s1_map)
    b2 = write_safetensors_file(bf16_dir / "model-00002-of-00002.safetensors", s2_map)
    wm_bf16 = {k: "model-00001-of-00002.safetensors" for k in s1_map}
    wm_bf16.update({k: "model-00002-of-00002.safetensors" for k in s2_map})
    write_safetensors_index(bf16_dir, wm_bf16, total_bytes=b1 + b2)

    rt_bf16 = {
        "lm_head.weight": RawTensor("BF16", lm_head.shape, lm_head),
        "visual.blocks.0.attn.proj.weight": RawTensor("BF16", vis_w.shape, vis_w),
        "layers.0.mlp.switch_mlp.gate_proj.weight": RawTensor("BF16", (e, inter, hidden), np.ascontiguousarray(gu_l0[:, :inter, :])),
        "layers.0.mlp.switch_mlp.up_proj.weight": RawTensor("BF16", (e, inter, hidden), np.ascontiguousarray(gu_l0[:, inter:, :])),
        "layers.0.mlp.switch_mlp.down_proj.weight": RawTensor("BF16", dn_l0.shape, dn_l0),
        "layers.1.mlp.switch_mlp.gate_proj.weight": RawTensor("BF16", (e, inter, hidden), np.ascontiguousarray(gu_l1[:, :inter, :])),
        "layers.1.mlp.switch_mlp.up_proj.weight": RawTensor("BF16", (e, inter, hidden), np.ascontiguousarray(gu_l1[:, inter:, :])),
        "layers.1.mlp.switch_mlp.down_proj.weight": RawTensor("BF16", dn_l1.shape, dn_l1),
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight": RawTensor("BF16", (e, inter, hidden), np.ascontiguousarray(gu_mtp0[:, :inter, :])),
        "mtp.layers.0.mlp.switch_mlp.up_proj.weight": RawTensor("BF16", (e, inter, hidden), np.ascontiguousarray(gu_mtp0[:, inter:, :])),
        "mtp.layers.0.mlp.switch_mlp.down_proj.weight": RawTensor("BF16", dn_mtp0.shape, dn_mtp0),
    }
    rep_bf16 = verify_safetensors_module_bijection(
        bf16_dir, rt_bf16, family="qwen4", expected_layers=2, verify_hashes=True
    )
    assert rep_bf16["ok"] is True
    assert rep_bf16["observed_layers"] == [0, 1]
    assert rep_bf16["observed_mtp_layers"] == [0]
    assert rep_bf16["n_splits"] == 3
    assert "qwen4_bf16_fused" in rep_bf16["schemas_seen"]
    assert "qwen4_mtp_bf16_fused" in rep_bf16["schemas_seen"]
    assert (
        rep_bf16["mappings"]["layers.0.mlp.switch_mlp.gate_proj.weight"]["sha256"]
        != rep_bf16["mappings"]["mtp.layers.0.mlp.switch_mlp.gate_proj.weight"]["sha256"]
    )

    # W2-S5 guard: dropping trunk layers.0 while keeping mtp.layers.0 MUST report missing_layers=[0]!
    s2_only_rt = {k: v for k, v in rt_bf16.items() if not k.startswith("layers.0.") and k not in ("lm_head.weight", "visual.blocks.0.attn.proj.weight")}
    with pytest.raises(ValueError, match=r"missing_layers=\[0\]"):
        verify_safetensors_module_bijection(
            bf16_dir / "model-00002-of-00002.safetensors",
            s2_only_rt,
            family="qwen4",
            expected_layers=2,
            verify_hashes=True,
        )

    # Swapping gate and up halves fails SHA-256 verification (verifies [0:I]=gate, [I:2*I]=up, no transpose)
    rt_swapped = dict(rt_bf16)
    rt_swapped["layers.0.mlp.switch_mlp.gate_proj.weight"] = rt_bf16["layers.0.mlp.switch_mlp.up_proj.weight"]
    rt_swapped["layers.0.mlp.switch_mlp.up_proj.weight"] = rt_bf16["layers.0.mlp.switch_mlp.gate_proj.weight"]
    with pytest.raises(ValueError, match="hash_mismatches"):
        verify_safetensors_module_bijection(bf16_dir, rt_swapped, family="qwen4", verify_hashes=True)

    # Schema 2: FP8 unfused experts.{0..E-1}.{gate,up,down}_proj.{weight,weight_scale_inv}
    fp8_gate = rng.integers(0, 255, size=(e, inter, hidden), dtype=np.uint8)
    fp8_up = rng.integers(0, 255, size=(e, inter, hidden), dtype=np.uint8)
    fp8_dn = rng.integers(0, 255, size=(e, hidden, inter), dtype=np.uint8)
    fp8_sc = rng.standard_normal((e, 1, 1)).astype(np.float32)
    fp8_src: dict[str, RawTensor] = {}
    for ei in range(e):
        fp8_src[f"model.language_model.layers.0.mlp.experts.{ei}.gate_proj.weight"] = RawTensor("F8_E4M3", (inter, hidden), fp8_gate[ei])
        fp8_src[f"model.language_model.layers.0.mlp.experts.{ei}.gate_proj.weight_scale_inv"] = RawTensor("F32", (1, 1), fp8_sc[ei])
        fp8_src[f"model.language_model.layers.0.mlp.experts.{ei}.up_proj.weight"] = RawTensor("F8_E4M3", (inter, hidden), fp8_up[ei])
        fp8_src[f"model.language_model.layers.0.mlp.experts.{ei}.down_proj.weight"] = RawTensor("F8_E4M3", (hidden, inter), fp8_dn[ei])
    rt_fp8 = {
        "layers.0.mlp.switch_mlp.gate_proj.weight": RawTensor("F8_E4M3", fp8_gate.shape, fp8_gate),
        "layers.0.mlp.switch_mlp.gate_proj.weight_scale_inv": RawTensor("F32", fp8_sc.shape, fp8_sc),
        "layers.0.mlp.switch_mlp.up_proj.weight": RawTensor("F8_E4M3", fp8_up.shape, fp8_up),
        "layers.0.mlp.switch_mlp.down_proj.weight": RawTensor("F8_E4M3", fp8_dn.shape, fp8_dn),
    }
    rep_fp8 = verify_safetensors_module_bijection(
        fp8_src, rt_fp8, family="qwen4", expected_layers=1, verify_hashes=True
    )
    assert rep_fp8["ok"] is True and rep_fp8["n_expert_stacks"] == 4

    # Sparse expert ID (missing expert 1) fails closed!
    fp8_sparse = {k: v for k, v in fp8_src.items() if ".experts.1.gate_proj.weight" != k[-len(".experts.1.gate_proj.weight"):]}
    with pytest.raises(ValueError, match="sparse_expert_targets"):
        verify_safetensors_module_bijection(fp8_sparse, rt_fp8, family="qwen4", verify_hashes=True)

    # Unstacked FP8 option maps 1:1
    rt_fp8_unstacked = {k.removeprefix("model.language_model."): v for k, v in fp8_src.items()}
    rep_u = verify_safetensors_module_bijection(
        fp8_src, rt_fp8_unstacked, split_hook=make_qwen4_split_hook(stack_unfused_experts=False), verify_hashes=True
    )
    assert rep_u["ok"] is True and rep_u["n_expert_stacks"] == 0

    # Schema 3: MLX oQ4e-mtp switch_mlp + language_model.lm_head + vision_tower
    oq4_src = {
        "language_model.lm_head.weight": RawTensor("U32", (16, 1), np.ones((16, 1), dtype=np.uint32)),
        "vision_tower.blocks.0.attn.proj.weight": RawTensor("BF16", vis_w.shape, vis_w),
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": RawTensor("U32", (e, inter, 1), np.zeros((e, inter, 1), dtype=np.uint32)),
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales": RawTensor("BF16", (e, inter, 1), _rand_bf16((e, inter, 1))),
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.biases": RawTensor("BF16", (e, inter, 1), _rand_bf16((e, inter, 1))),
    }
    rt_oq4 = {
        "lm_head.weight": oq4_src["language_model.lm_head.weight"],
        "visual.blocks.0.attn.proj.weight": oq4_src["vision_tower.blocks.0.attn.proj.weight"],
        "layers.0.mlp.switch_mlp.gate_proj.weight": oq4_src["language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"],
        "layers.0.mlp.switch_mlp.gate_proj.scales": oq4_src["language_model.model.layers.0.mlp.switch_mlp.gate_proj.scales"],
        "layers.0.mlp.switch_mlp.gate_proj.biases": oq4_src["language_model.model.layers.0.mlp.switch_mlp.gate_proj.biases"],
    }
    rep_oq4 = verify_safetensors_module_bijection(oq4_src, rt_oq4, family="qwen4", expected_layers=1, verify_hashes=True)
    assert rep_oq4["ok"] is True and "qwen4_mlx_switch_mlp" in rep_oq4["schemas_seen"]

    # Header-only index.json bijection smoke across all 3 schemas onto one canonical runtime keyset
    canon_rt = {k: None for k in (
        "lm_head.weight",
        "visual.blocks.0.attn.proj.weight",
        "layers.0.mlp.switch_mlp.gate_proj.weight",
        "layers.0.mlp.switch_mlp.up_proj.weight",
        "layers.0.mlp.switch_mlp.down_proj.weight",
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
        "mtp.layers.0.mlp.switch_mlp.up_proj.weight",
        "mtp.layers.0.mlp.switch_mlp.down_proj.weight",
    )}
    idx_bf = tmp_path / "bf.index.json"
    idx_bf.write_text(json.dumps({"weight_map": {
        "lm_head.weight": "s.safetensors",
        "model.visual.blocks.0.attn.proj.weight": "s.safetensors",
        "model.language_model.layers.0.mlp.experts.gate_up_proj": "s.safetensors",
        "model.language_model.layers.0.mlp.experts.down_proj": "s.safetensors",
        "mtp.layers.0.mlp.experts.gate_up_proj": "s.safetensors",
        "mtp.layers.0.mlp.experts.down_proj": "s.safetensors",
    }}))
    idx_fp = tmp_path / "fp.index.json"
    wm_fp = {"lm_head.weight": "s.safetensors", "model.visual.blocks.0.attn.proj.weight": "s.safetensors"}
    for pfx in ("model.language_model.layers.0", "mtp.layers.0"):
        for ei in range(2):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                wm_fp[f"{pfx}.mlp.experts.{ei}.{proj}.weight"] = "s.safetensors"
    idx_fp.write_text(json.dumps({"weight_map": wm_fp}))
    idx_oq = tmp_path / "oq.index.json"
    idx_oq.write_text(json.dumps({"weight_map": {
        "language_model.lm_head.weight": "s.safetensors",
        "vision_tower.blocks.0.attn.proj.weight": "s.safetensors",
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight": "s.safetensors",
        "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight": "s.safetensors",
        "language_model.model.layers.0.mlp.switch_mlp.down_proj.weight": "s.safetensors",
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight": "s.safetensors",
        "mtp.layers.0.mlp.switch_mlp.up_proj.weight": "s.safetensors",
        "mtp.layers.0.mlp.switch_mlp.down_proj.weight": "s.safetensors",
    }}))
    for p in (idx_bf, idx_fp, idx_oq):
        r = verify_safetensors_module_bijection(p, canon_rt, family="qwen4", expected_layers=1, verify_hashes=False)
        assert r["ok"] is True and r["observed_layers"] == [0] and r["observed_mtp_layers"] == [0]

    # Unrelated custom prefix does not collide with layers.0
    hook = default_family_split_hook("qwen4")
    assert hook is not None
    rules = hook("foo_adapter.layers.0.mlp.experts.gate_up_proj", None, None)
    assert rules is not None and len(rules) == 1 and rules[0].target_key == "foo_adapter.layers.0.mlp.experts.gate_up_proj"


def test_gemma4_and_custom_split_hook_registry_cpu() -> None:
    rng = np.random.default_rng(5)
    gu_dense = rng.standard_normal((8, 4)).astype(np.float32)
    gu_sw = rng.standard_normal((2, 6, 4)).astype(np.float32)
    q = rng.standard_normal((4, 4)).astype(np.float32)
    src = {
        "model.language_model.layers.0.mlp.gate_up_proj.weight": gu_dense,
        "model.language_model.layers.0.mlp.switch_mlp.gate_up_proj.weight": gu_sw,
        "model.language_model.layers.0.self_attn.q_proj.weight": q,
    }
    rt = {
        "layers.0.mlp.gate_proj.weight": gu_dense[:4],
        "layers.0.mlp.up_proj.weight": gu_dense[4:],
        "layers.0.mlp.switch_mlp.gate_proj.weight": np.ascontiguousarray(gu_sw[:, :3, :]),
        "layers.0.mlp.switch_mlp.up_proj.weight": np.ascontiguousarray(gu_sw[:, 3:, :]),
        "layers.0.self_attn.q_proj.weight": q,
    }
    rep = verify_safetensors_module_bijection(src, rt, family="gemma4", expected_layers=1, verify_hashes=True)
    assert rep["ok"] is True and rep["n_splits"] == 2

    assert default_family_split_hook("nonexistent_family_xyz") is None
    with pytest.raises(ValueError, match="Unknown model family"):
        verify_safetensors_module_bijection({"a": q}, {"a": q}, family="nonexistent_family_xyz")

    with pytest.raises(ValueError, match="already registered"):
        register_family_split_hook("qwen4", lambda k, s, d: (SplitRule(k, s),))

    # Empty split hook drop is rejected
    with pytest.raises(ValueError, match="silently dropped"):
        verify_safetensors_module_bijection({"a": q}, {}, split_hook=lambda k, s, d: ())


def test_malformed_manifests_and_bijection_errors_refused_cpu(tmp_path: Path) -> None:
    # 1. Truncated < 8 B
    p1 = tmp_path / "trunc.safetensors"
    p1.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="Truncated"):
        verify_safetensors_module_bijection(p1, {})

    # 2. Header length past EOF
    p2 = tmp_path / "badlen.safetensors"
    p2.write_bytes(struct.pack("<Q", 9999) + b"{}")
    with pytest.raises(ValueError, match="header length"):
        verify_safetensors_module_bijection(p2, {})

    # 3. Invalid JSON
    p3 = tmp_path / "badjson.safetensors"
    raw_bad = b"{not json"
    p3.write_bytes(struct.pack("<Q", len(raw_bad)) + raw_bad)
    with pytest.raises(ValueError, match="Malformed safetensors header"):
        verify_safetensors_module_bijection(p3, {})

    # 4. Out-of-bounds data_offsets
    p4 = _write_raw_st(tmp_path / "oob.safetensors", {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}, b"\x00" * 8)
    with pytest.raises(ValueError, match="Out-of-bounds"):
        verify_safetensors_module_bijection(p4, {"a": None}, verify_hashes=False)

    # 5. Overlapping data_offsets
    p5 = _write_raw_st(
        tmp_path / "overlap.safetensors",
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
        },
        b"\x00" * 16,
    )
    with pytest.raises(ValueError, match="Overlapping"):
        verify_safetensors_module_bijection(p5, {"a": None, "b": None}, verify_hashes=False)

    # 6. Byte-size mismatch
    p6 = _write_raw_st(tmp_path / "sz.safetensors", {"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"\x00" * 16)
    with pytest.raises(ValueError, match="Byte size mismatch"):
        verify_safetensors_module_bijection(p6, {"a": None}, verify_hashes=False)

    # 7. Index pointing to missing shard & path traversal & unindexed key
    d7 = tmp_path / "idx_missing"
    d7.mkdir()
    (d7 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "nope.safetensors"}}))
    with pytest.raises(ValueError, match="Missing safetensors shard"):
        verify_safetensors_module_bijection(d7, {"a": None}, verify_hashes=False)

    d7b = tmp_path / "idx_trav"
    d7b.mkdir()
    (d7b / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "../escape.safetensors"}}))
    with pytest.raises(ValueError, match="Invalid shard name"):
        verify_safetensors_module_bijection(d7b, {"a": None}, verify_hashes=False)

    d7c = tmp_path / "idx_unindexed"
    d7c.mkdir()
    write_safetensors_file(
        d7c / "s.safetensors",
        {"a": array_to_raw_tensor(np.zeros(2, dtype=np.float32), "F32"), "extra": array_to_raw_tensor(np.zeros(2, dtype=np.float32), "F32")},
    )
    (d7c / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "s.safetensors"}}))
    with pytest.raises(ValueError, match="Unindexed tensor key"):
        verify_safetensors_module_bijection(d7c, {"a": None}, verify_hashes=False)

    # 8. Duplicate target, uncovered runtime, shape mismatch, 1-bit SHA-256 flip, bare excluded_keys
    a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    with pytest.raises(ValueError, match="duplicate_targets"):
        verify_safetensors_module_bijection(
            {"model.layers.0.w": a, "language_model.model.layers.0.w": a},
            {"layers.0.w": a},
            family="qwen4",
        )
    with pytest.raises(ValueError, match="uncovered_runtime_modules"):
        verify_safetensors_module_bijection({"a": a}, {"a": a, "orphan": a})
    with pytest.raises(ValueError, match="shape_mismatches"):
        verify_safetensors_module_bijection({"a": a}, {"a": a.reshape(2, 2)})
    b = a.copy()
    b[0] = np.float32(1.0 + 1e-6)
    with pytest.raises(ValueError, match="hash_mismatches"):
        verify_safetensors_module_bijection({"a": a}, {"a": b}, verify_hashes=True)
    with pytest.raises(TypeError, match="bare string"):
        verify_safetensors_module_bijection({"a": a}, {"a": a}, excluded_keys="a")  # type: ignore[arg-type]


def test_reversible_zero_probe_restore_exception_and_swap_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    w_live = np.array([2.0, -3.0, 4.0], dtype=np.float32)
    w_orig = w_live.copy()
    w_dead = np.array([5.0, 6.0], dtype=np.float32)
    w_bf16 = RawTensor("BF16", (2,), f32_to_bf16_u16(np.array([1.5, -2.5], dtype=np.float32)))
    w_ro = np.array([7.0, 8.0], dtype=np.float32)
    w_ro.setflags(write=False)

    mod_live = SimpleNamespace(weight=w_live)
    modules: dict[str, object] = {"live": mod_live, "dead": w_dead, "bf16": w_bf16, "ro": w_ro}

    def _fwd() -> np.ndarray:
        return np.array([
            float(np.sum(mod_live.weight)),
            float(np.sum(w_bf16.to_float32())),
            float(np.sum(modules["ro"])),  # type: ignore[arg-type]
        ])

    import fast_shared.bench as bench_mod

    swap_vals = iter([10.0, 10.0])
    monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", lambda: next(swap_vals))
    rep = run_reversible_zero_probe(_fwd, modules, check_swap=True)
    assert rep["ok"] is True
    assert rep["all_restored"] is True
    assert rep["all_changed"] is False
    assert rep["unchanged_targets"] == ["dead"]
    assert set(rep["changed_targets"]) == {"live", "bf16", "ro"}
    assert rep["swap_delta_mib"] == 0.0 and rep["swap_ok"] is True
    np.testing.assert_array_equal(mod_live.weight, w_orig)

    # Swap growth warns and reports swap_ok=False
    swap_grow = iter([10.0, 16.5])
    monkeypatch.setattr(bench_mod, "read_host_swap_used_mib", lambda: next(swap_grow))
    with pytest.warns(RuntimeWarning, match="swap growth"):
        rep_sw = run_reversible_zero_probe(_fwd, modules, target_names=["live"], check_swap=True)
    assert rep_sw["swap_ok"] is False and rep_sw["swap_delta_mib"] == 6.5

    # Exception inside forward_fn STILL restores exact original bytes
    calls = 0

    def _fwd_boom() -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("boom during probe")
        return np.array([float(np.sum(mod_live.weight))])

    with pytest.raises(ValueError, match="boom during probe"):
        run_reversible_zero_probe(_fwd_boom, {"live": mod_live}, check_swap=False)
    np.testing.assert_array_equal(mod_live.weight, w_orig)

    # Restore mismatch raises RuntimeError
    class _CorruptOnRestore:
        def __init__(self) -> None:
            self._w = np.array([1.0, 2.0], dtype=np.float32)
            self._w.setflags(write=False)

        @property
        def weight(self) -> np.ndarray:
            return self._w

        @weight.setter
        def weight(self, val: np.ndarray) -> None:
            bad = val.copy()
            if float(np.sum(np.abs(bad))) > 0:
                bad[0] = 999.0
            bad.setflags(write=False)
            self._w = bad

    bad_mod = _CorruptOnRestore()
    with pytest.raises(RuntimeError, match="restore mismatch"):
        run_reversible_zero_probe(lambda: np.array([float(bad_mod.weight[0])]), {"bad": bad_mod}, check_swap=False)


def test_stream_bf16_max_abs_exact_0ulp_specials_and_mem_cap_cpu(tmp_path: Path) -> None:
    # Exhaustive all 65,536 BF16 bit-patterns!
    all_u16 = np.arange(65536, dtype=np.uint16)
    f32_all = bf16_u16_to_f32(all_u16)
    finite_u16 = all_u16[np.isfinite(f32_all)]
    p_fin = tmp_path / "all_finite.safetensors"
    write_safetensors_file(p_fin, {"w": RawTensor("BF16", finite_u16.shape, finite_u16)})
    res_fin = stream_bf16_max_abs(p_fin, chunk_bytes=1025)  # odd -> rounded down to 1024
    ref_fin = float(np.max(np.abs(bf16_u16_to_f32(finite_u16))))
    assert res_fin["max_abs"] == ref_fin  # 0.0 ULP exact!
    assert res_fin["max_finite_abs"] == ref_fin
    assert res_fin["max_abs_u16"] == 0x7F7F
    assert res_fin["n_elements"] == len(finite_u16)
    assert res_fin["n_nan"] == 0 and res_fin["n_inf"] == 0
    assert not res_fin["has_nan"] and not res_fin["has_inf"]

    # Mixed NaN + Inf + finite + subnormal + negative zero with tiny chunk_bytes=2
    special = np.array(
        [0x8000, 0x0001, 0x8001, 0xBF80, 0xC120, 0x7F80, 0xFF80, 0x7FC0, 0xFFFF],
        dtype=np.uint16,
    )
    p_sp = tmp_path / "special.safetensors"
    write_safetensors_file(p_sp, {"w": RawTensor("BF16", special.shape, special)})
    res_sp = stream_bf16_max_abs(p_sp, chunk_bytes=2)
    assert np.isnan(res_sp["max_abs"])
    assert res_sp["max_abs_u16"] == 0x7FFF
    assert res_sp["max_finite_abs"] == float(bf16_u16_to_f32(np.array([0x4120], dtype=np.uint16))[0])
    assert res_sp["n_nan"] == 2 and res_sp["n_inf"] == 2
    assert res_sp["has_nan"] and res_sp["has_inf"]

    # Inf without NaN
    inf_arr = np.array([0x4000, 0xFF80, 0xC040], dtype=np.uint16)
    p_inf = tmp_path / "inf.safetensors"
    write_safetensors_file(p_inf, {"w": RawTensor("BF16", inf_arr.shape, inf_arr)})
    locs, _ = scan_safetensors_file(p_inf)
    res_inf = stream_bf16_max_abs(locs["w"])
    assert np.isinf(res_inf["max_abs"]) and res_inf["max_abs_u16"] == 0x7F80
    assert res_inf["max_finite_abs"] == 3.0 and res_inf["n_inf"] == 1 and res_inf["n_nan"] == 0

    # Empty BF16 tensor
    p_emp = tmp_path / "empty.safetensors"
    write_safetensors_file(p_emp, {"w": RawTensor("BF16", (0, 4), np.zeros((0, 4), dtype=np.uint16))})
    res_emp = stream_bf16_max_abs(p_emp)
    assert res_emp["n_elements"] == 0 and res_emp["max_abs"] == 0.0

    # Peak buffer <= 16 MiB on a 32 MiB BF16 tensor (even when requesting chunk_bytes=64 MiB!)
    n_elems = 16 * 1024 * 1024  # 32 MiB BF16 payload (would be 64 MiB in FP32!)
    p_big = tmp_path / "big32.safetensors"
    hdr = json.dumps({"w": {"dtype": "BF16", "shape": [n_elems], "data_offsets": [0, n_elems * 2]}}, separators=(",", ":")).encode("utf-8")
    one_mib = (np.full(512 * 1024, 0x3F80, dtype=np.dtype("<u2"))).tobytes()
    with p_big.open("wb") as fp:
        fp.write(struct.pack("<Q", len(hdr)))
        fp.write(hdr)
        for _ in range(32):
            fp.write(one_mib)
        # Plant -16.0 (0xC180) near the end of the 32 MiB payload
        fp.seek(8 + len(hdr) + (n_elems - 7) * 2)
        fp.write(struct.pack("<H", 0xC180))

    del one_mib
    tracemalloc.start()
    try:
        res_big = stream_bf16_max_abs(p_big, chunk_bytes=64 * 1024 * 1024)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert res_big["max_abs"] == 16.0
    assert res_big["n_elements"] == n_elems
    assert MAX_BF16_SCAN_CHUNK_BYTES == 4 * 1024 * 1024
    assert peak_bytes <= 16 * 1024 * 1024, f"peak traced bytes {peak_bytes} exceeded 16 MiB"

    # P1-1: peak buffer stays <= 16 MiB even when EVERY chunk contains Inf/NaN!
    p_big_sp = tmp_path / "big32_nan_inf.safetensors"
    chunk_u16 = np.full(512 * 1024, 0x4000, dtype=np.dtype("<u2"))  # 2.0
    chunk_u16[0] = 0x7FC0  # NaN
    chunk_u16[1] = 0xFF80  # -Inf
    chunk_u16[2] = 0xC100  # -8.0
    chunk_bytes_sp = chunk_u16.tobytes()
    with p_big_sp.open("wb") as fp:
        fp.write(struct.pack("<Q", len(hdr)))
        fp.write(hdr)
        for _ in range(32):
            fp.write(chunk_bytes_sp)
    del chunk_u16, chunk_bytes_sp
    tracemalloc.start()
    try:
        res_big_sp = stream_bf16_max_abs(p_big_sp, chunk_bytes=64 * 1024 * 1024)
        _, peak_sp = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert np.isnan(res_big_sp["max_abs"])
    assert res_big_sp["max_finite_abs"] == 8.0
    assert res_big_sp["n_nan"] == 32 and res_big_sp["n_inf"] == 32
    assert peak_sp <= 16 * 1024 * 1024, f"Inf/NaN peak traced bytes {peak_sp} exceeded 16 MiB"

    # Error paths
    p_f32 = tmp_path / "f32.safetensors"
    write_safetensors_file(p_f32, {"w": array_to_raw_tensor(np.ones(4, dtype=np.float32), "F32")})
    with pytest.raises(ValueError, match="requires dtype 'BF16'"):
        stream_bf16_max_abs(p_f32)
    with pytest.raises(ValueError, match="chunk_bytes"):
        stream_bf16_max_abs(p_fin, chunk_bytes=1)
    bad_loc_neg = TensorLocation(shard=p_fin, key="w", dtype="BF16", shape=(2,), data_start=-2, data_end=2)
    with pytest.raises(ValueError, match="Invalid BF16 tensor span"):
        stream_bf16_max_abs(bad_loc_neg)
    bad_loc_len = TensorLocation(shard=p_fin, key="w", dtype="BF16", shape=(10,), data_start=0, data_end=4)
    with pytest.raises(ValueError, match="Invalid BF16 tensor span"):
        stream_bf16_max_abs(bad_loc_len)


def test_review_p1_and_p2_bijection_and_mmap_regressions_cpu(tmp_path: Path) -> None:
    """Regression tests for P1-2 (dup JSON keys + header cap), P1-3 (mmap), P1-4 (huge ID), and P2s."""
    # P1-2: Duplicate JSON keys in shard header, standalone index JSON, and directory index JSON
    dup_hdr = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    p_duph = tmp_path / "dup_hdr.safetensors"
    p_duph.write_bytes(struct.pack("<Q", len(dup_hdr)) + dup_hdr + b"\x00" * 4)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        verify_safetensors_module_bijection(p_duph, {"a": None}, verify_hashes=False)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        stream_bf16_max_abs(p_duph, key="a")

    dup_idx = '{"weight_map":{"a":"s.safetensors","a":"t.safetensors"}}'
    p_dupi = tmp_path / "dup.index.json"
    p_dupi.write_text(dup_idx, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        verify_safetensors_module_bijection(p_dupi, {"a": None}, verify_hashes=False)

    d_dupi = tmp_path / "dup_dir"
    d_dupi.mkdir()
    (d_dupi / "model.safetensors.index.json").write_text(dup_idx, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        verify_safetensors_module_bijection(d_dupi, {"a": None}, verify_hashes=False)

    # P2: Header length cap > MAX_SAFETENSORS_HEADER_BYTES (100 MiB)
    p_huge_hdr = tmp_path / "huge_hdr.safetensors"
    p_huge_hdr.write_bytes(struct.pack("<Q", MAX_SAFETENSORS_HEADER_BYTES + 8) + b"{}")
    with pytest.raises(ValueError, match="exceeds max"):
        verify_safetensors_module_bijection(p_huge_hdr, {})

    # P2: Zero-length tensor strictly inside an enclosing non-empty tensor interval is rejected
    p_z_in = _write_raw_st(
        tmp_path / "zero_inside.safetensors",
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "z": {"dtype": "F32", "shape": [0], "data_offsets": [4, 4]},
        },
        b"\x00" * 8,
    )
    with pytest.raises(ValueError, match="Zero-length tensor.*strictly inside"):
        verify_safetensors_module_bijection(p_z_in, {"a": None, "z": None}, verify_hashes=False)

    # P1-4: Huge sparse expert ID fails immediately without OOM
    huge_src = {
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": None,
        "model.language_model.layers.0.mlp.experts.9999999999.gate_proj.weight": None,
    }
    with pytest.raises(ValueError, match=r"missing \[1, 2, 3, 4, 5, 6, 7, 8\]"):
        verify_safetensors_module_bijection(
            huge_src,
            {"layers.0.mlp.switch_mlp.gate_proj.weight": None},
            family="qwen4",
            verify_hashes=False,
        )

    # P2: Dtype mismatch caught even when verify_hashes=False (single-source and expert stack)
    with pytest.raises(ValueError, match="dtype_mismatches"):
        verify_safetensors_module_bijection(
            {"a": {"shape": [4], "dtype": "BF16"}},
            {"a": {"shape": [4], "dtype": "F32"}},
            verify_hashes=False,
        )

    # P1-3: Writable mode="r+" np.memmap, slice, mmap.mmap, and RawTensor MUST NEVER mutate backing file!
    mm_path = tmp_path / "weights.bin"
    orig_vals = np.array([1.5, -2.5, 3.5, 4.5], dtype=np.float32)
    orig_bytes = orig_vals.tobytes()
    mm_path.write_bytes(orig_bytes)

    mm = np.memmap(mm_path, dtype=np.float32, mode="r+", shape=(4,))
    mm_view = mm[1:3]
    mm_mod = SimpleNamespace(weight=mm_view)
    rt_ro_arr = orig_vals.copy()
    rt_ro_arr.setflags(write=False)
    rt_ro = RawTensor("F32", (4,), rt_ro_arr)
    mods: dict[str, object] = {"mm": mm, "mm_mod": mm_mod, "rt": rt_ro}
    observed_file_bytes: list[bytes] = []

    def _fwd_check_disk() -> np.ndarray:
        observed_file_bytes.append(mm_path.read_bytes())
        return np.array([
            float(np.sum(mods["mm"])),  # type: ignore[arg-type]
            float(np.sum(mm_mod.weight)),
            float(np.sum(rt_ro.to_float32())),
        ])

    rep = run_reversible_zero_probe(_fwd_check_disk, mods, check_swap=False)
    assert rep["all_restored"] is True and rep["all_changed"] is True
    assert all(b == orig_bytes for b in observed_file_bytes), "Backing memmap file was mutated on disk!"
    assert mm_path.read_bytes() == orig_bytes
    assert rt_ro.array is rt_ro_arr and not rt_ro.array.flags.writeable

    # Immutable mapping holding mmap-backed array raises TypeError rather than mutating in place
    with pytest.raises(TypeError, match="mmap-backed"):
        run_reversible_zero_probe(lambda: np.array([1.0]), MappingProxyType({"mm": mm}), check_swap=False)

    # Raw mmap.mmap-backed ndarray also never mutates backing file
    with mm_path.open("r+b") as fp:
        raw_mm = mmap.mmap(fp.fileno(), 0)
        try:
            buf_arr = np.frombuffer(raw_mm, dtype=np.float32)
            raw_mods: dict[str, object] = {"b": buf_arr}
            disk_seen: list[bytes] = []

            def _fwd_raw() -> np.ndarray:
                disk_seen.append(mm_path.read_bytes())
                return np.array([float(np.sum(raw_mods["b"]))])  # type: ignore[arg-type]

            run_reversible_zero_probe(_fwd_raw, raw_mods, check_swap=False)
            assert all(b == orig_bytes for b in disk_seen)
            del buf_arr, raw_mods
        finally:
            raw_mm.close()
    del mm, mm_view, mm_mod

    # P2: Equal Inf in baseline and probe output does NOT produce NaN mean_abs_delta
    w = np.array([2.0], dtype=np.float32)
    rep_inf = run_reversible_zero_probe(
        lambda: np.array([np.inf, float(w[0])], dtype=np.float64),
        {"w": w},
        check_swap=False,
    )
    assert rep_inf["results"][0]["max_abs_delta"] == 2.0
    assert rep_inf["results"][0]["mean_abs_delta"] == 1.0
