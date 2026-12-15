"""Pure-CPU unit tests for `fs-0big` Part A allocator, manifest, stream, rolling, and packager fixes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from fast_qwen4 import Qwen4Config, Qwen4LanguageModel
import fast_qwen4._decode_kernels as decode_kernels
from fast_qwen4.packager import (
    _DEFAULT_EXTRA_PINNED_TRUNK,
    _plan_protected_trunk_compression,
    calibrate_qwen4_mixed_bit,
    pack_omx_xort_checkpoint,
)
from fast_qwen4.rolling import _resolve_slc_b_star
import fast_shared.mixed_bit_calibrator as mbc
from fast_shared.mixed_bit_calibrator import allocate_joint_trunk_moe_rushton
from fast_shared.safetensors_stream import (
    PackResumeMismatchError,
    TensorLocation,
    _inspect_runtime_entry,
    array_to_raw_tensor,
    verify_safetensors_module_bijection,
    write_safetensors_file,
)
from fast_shared.shape_manifest import (
    SHAPE_MANIFEST_FILENAME,
    ShapeManifestIR,
    _hf_snapshot_blobs_dir,
    discover_shape_manifest,
    load_shape_layer_files,
    load_shape_projection,
)
from fast_shared.xort_io import XortLinear


@pytest.fixture(autouse=True)
def _cpu_device() -> Any:
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.synchronize()
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. mixed_bit_calibrator: pi_raw top_k normalization & budget_regime
# ---------------------------------------------------------------------------


def test_rushton_pi_raw_top_k_normalization_matches_probs_no_double_scale() -> None:
    rng = np.random.default_rng(7)
    n_layers, n_exp, top_k, n_tokens = 2, 64, 8, 10_000
    # Construct exact per-token routing histogram: every token picks top_k distinct experts.
    ranks = np.arange(1, n_exp + 1, dtype=np.float64)
    w = ranks ** (-0.7)
    probs = top_k * w / w.sum()
    assert float(probs.max()) < 0.95
    assert math.isclose(float(probs.sum()), float(top_k), rel_tol=1e-12)
    counts_row = np.round(probs * n_tokens)
    # Adjust exact row sum to n_tokens * top_k while keeping max <= n_tokens.
    diff = int(n_tokens * top_k - counts_row.sum())
    counts_row[-1] += diff
    assert counts_row.max() <= n_tokens
    pi_counts = np.tile(counts_row[None, :], (n_layers, 1))
    pi_probs = pi_counts / float(n_tokens)
    assert float(pi_probs.max()) <= 1.0
    assert np.allclose(pi_probs.sum(axis=1), float(top_k), rtol=1e-12)

    kl_m = np.array([1.5, 2.0], dtype=np.float64)
    exp_d = rng.uniform(0.5, 1.5, size=(n_layers, n_exp))
    exp_params = 8000
    cold_slot = 2250
    trunk = [{"name": "layers.1.linear_attn.out_proj.weight", "layer": 0, "n_params": 8000, "lambda_base": 1.0}]
    budget = 4000 + n_layers * n_exp * cold_slot + 10 * 1000

    res_counts_k8 = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi_counts,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=exp_params,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        top_k=top_k,
        uma_budget_bytes=budget,
        lambda_t=0.05,
        dram_bw_gbs=200.0,
        trunk_options_bpw=(4.0, 8.0),
    )
    res_probs_k8 = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi_probs,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=exp_params,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        top_k=top_k,
        uma_budget_bytes=budget,
        lambda_t=0.05,
        dram_bw_gbs=200.0,
        trunk_options_bpw=(4.0, 8.0),
    )
    res_probs_k1 = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi_probs,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=exp_params,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        top_k=1,
        uma_budget_bytes=budget,
        lambda_t=0.05,
        dram_bw_gbs=200.0,
        trunk_options_bpw=(4.0, 8.0),
    )
    assert res_counts_k8["top_k"] == top_k
    assert res_counts_k8["budget_regime"] == "storage"
    # Raw counts with top_k=8 match probabilities exactly; probabilities are NOT double-scaled.
    for b_sz in (1, 2, 4, 8, 16):
        assert math.isclose(res_counts_k8["active_bytes_by_b"][b_sz], res_probs_k8["active_bytes_by_b"][b_sz], rel_tol=1e-12)
        assert math.isclose(res_probs_k8["active_bytes_by_b"][b_sz], res_probs_k1["active_bytes_by_b"][b_sz], rel_tol=1e-12)
        assert math.isclose(res_counts_k8["est_latency_ms_by_b"][b_sz], res_probs_k8["est_latency_ms_by_b"][b_sz], rel_tol=1e-12)
    assert np.array_equal(res_counts_k8["moe_allocation"]["hot_mask"], res_probs_k8["moe_allocation"]["hot_mask"])

    # Uniform slot size confirms B=1 active MoE bytes equal L * top_k * cold_slot (8x over top_k=1).
    res_k1_counts = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi_counts,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=exp_params,
        expert_hot_bpw=2.25,
        expert_cold_bpw=2.25,
        top_k=1,
        uma_budget_bytes=4000 + n_layers * n_exp * cold_slot,
        trunk_options_bpw=(4.0,),
    )
    res_k8_counts = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi_counts,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=exp_params,
        expert_hot_bpw=2.25,
        expert_cold_bpw=2.25,
        top_k=top_k,
        uma_budget_bytes=4000 + n_layers * n_exp * cold_slot,
        trunk_options_bpw=(4.0,),
    )
    moe_b1_k1 = res_k1_counts["active_bytes_by_b"][1] - 4000.0
    moe_b1_k8 = res_k8_counts["active_bytes_by_b"][1] - 4000.0
    assert math.isclose(moe_b1_k1, float(n_layers * 1 * cold_slot), rel_tol=1e-12)
    assert math.isclose(moe_b1_k8, float(n_layers * top_k * cold_slot), rel_tol=1e-12)

    # Skewed counts with max * top_k > row_sum water-fill inside [0, 1] preserving mass & zeros.
    skew = np.array([[90.0, 6.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    res_skew = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=skew,
        kl_frozen_moe=np.array([1.0, 1.0]),
        expert_distortion=np.ones((2, 4)),
        expert_params=8000,
        expert_hot_bpw=2.25,
        expert_cold_bpw=2.25,
        top_k=2,
        uma_budget_bytes=4000 + 8 * 2250,
        trunk_options_bpw=(4.0,),
    )
    # Row 0: [1.0, 0.6, 0.4, 0.0] (sum=2), Row 1 (all-zero): [0.5, 0.5, 0.5, 0.5] (sum=2).
    assert math.isclose(res_skew["active_bytes_by_b"][1] - 4000.0, 4.0 * 2250.0, rel_tol=1e-12)
    # At B=2, row 0 gives 1 + 0.84 + 0.64 + 0 = 2.48; row 1 gives 4 * 0.75 = 3.0 -> 5.48.
    assert math.isclose(res_skew["active_bytes_by_b"][2] - 4000.0, 5.48 * 2250.0, rel_tol=1e-12)

    # nnz < top_k caps at min(top_k, nnz) without activating zero-count experts.
    sparse = np.array([[90.0, 10.0, 0.0, 0.0]], dtype=np.float64)
    res_sparse = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=sparse,
        kl_frozen_moe=np.array([1.0]),
        expert_distortion=np.ones((1, 4)),
        expert_params=8000,
        expert_hot_bpw=2.25,
        expert_cold_bpw=2.25,
        top_k=3,
        uma_budget_bytes=4000 + 4 * 2250,
        trunk_options_bpw=(4.0,),
    )
    assert math.isclose(res_sparse["active_bytes_by_b"][1] - 4000.0, 2.0 * 2250.0, rel_tol=1e-12)

    # Validation guards for top_k and budget_regime.
    for bad_k in (0, -1, True, 1.5, n_exp + 1):
        with pytest.raises((TypeError, ValueError)):
            allocate_joint_trunk_moe_rushton(
                trunk,
                pi_counts_or_probs=pi_counts,
                kl_frozen_moe=kl_m,
                expert_distortion=exp_d,
                top_k=bad_k,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="budget_regime"):
        allocate_joint_trunk_moe_rushton(trunk, budget_regime="invalid", dense_collinearity_warn=False)


def test_rushton_budget_regime_storage_vs_decode_read() -> None:
    # Expert 0 is 100x more frequent; expert 1 has 10x larger distortion.
    # storage prefers expert 0 (100 * 1 > 1 * 10); decode_read cancels pi and prefers expert 1 (10 > 1).
    pi = np.array([[1000.0, 10.0]], dtype=np.float64)
    exp_d = np.array([[1.0, 10.0]], dtype=np.float64)
    kl_m = np.array([2.0], dtype=np.float64)
    trunk = [{"name": "layers.1.linear_attn.out_proj.weight", "layer": 0, "n_params": 8000, "lambda_base": 0.0}]
    budget_1 = 4000 + 2 * 2250 + 1000

    res_store = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=8000,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        uma_budget_bytes=budget_1,
        trunk_options_bpw=(4.0,),
    )
    res_read = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=8000,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        uma_budget_bytes=budget_1,
        budget_regime="decode_read",
        trunk_options_bpw=(4.0,),
    )
    assert res_store["budget_regime"] == "storage"
    assert res_read["budget_regime"] == "decode_read"
    assert res_store["moe_allocation"]["budget_regime"] == "storage"
    assert res_read["moe_allocation"]["budget_regime"] == "decode_read"
    assert res_store["moe_allocation"]["hot_mask"].tolist() == [[True, False]]
    assert res_read["moe_allocation"]["hot_mask"].tolist() == [[False, True]]

    # lambda_t > 0 preserves reported budget_regime instead of leaking internal "decode_read" helper tag.
    res_store_lt = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=8000,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        uma_budget_bytes=budget_1,
        lambda_t=1e-9,
        budget_regime="storage",
        trunk_options_bpw=(4.0,),
    )
    assert res_store_lt["moe_allocation"]["budget_regime"] == "storage"


# ---------------------------------------------------------------------------
# 2. shape_manifest: xort2_g128 alias & HF-snapshot sibling blobs/ symlinks
# ---------------------------------------------------------------------------


def test_shape_manifest_xort2_g128_alias_and_hf_snapshot_symlinks(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    lin = nn.Linear(128, 16, bias=False)
    lin.weight = mx.array((rng.standard_normal((16, 128)) * 0.05).astype(np.float16), dtype=mx.bfloat16)
    x2 = XortLinear.from_linear(lin, L=12, n_alpha=1)
    stem = "layers.0.mlp.gate_proj"

    # Build realistic HF cache layout: <repo>/blobs/<hash> + <repo>/snapshots/<rev>/...
    repo = tmp_path / "models--org--demo"
    blobs = repo / "blobs"
    snap = repo / "snapshots" / "deadbeef"
    other_snap = repo / "snapshots" / "cafebabe"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    other_snap.mkdir(parents=True)

    layer_blob = blobs / "a1b2c3d4"  # HF blobs omit the .safetensors suffix.
    layer_tmp = blobs / "a1b2c3d4.safetensors"
    mx.save_safetensors(str(layer_tmp), {f"{stem}.packed": x2.packed, f"{stem}.meta": x2.meta})
    layer_tmp.rename(layer_blob)
    manifest_blob = blobs / "e5f60718"
    manifest_blob.write_text(
        json.dumps(
            {
                "format_version": 2,
                "kind": "dense",
                "default_codec": "xort2_g128",
                "layer_files": {"0": "layer_00.safetensors"},
                "projection_specs": {f"model.{stem}": {"codec": "xort2_g128", "k_dim": 128, "L": 12}},
            }
        ),
        encoding="utf-8",
    )
    (snap / "layer_00.safetensors").symlink_to(Path("../../blobs/a1b2c3d4"))
    (snap / SHAPE_MANIFEST_FILENAME).symlink_to(Path("../../blobs/e5f60718"))

    ir = discover_shape_manifest(snap)
    assert ir.default_codec == "xort_g128"
    assert ir.projection_specs[stem]["codec"] == "xort_g128"
    assert ir.resolve_projection_spec(stem)["codec"] == "xort_g128"
    files = load_shape_layer_files(ir)
    assert files == {0: layer_blob.resolve()}
    loaded = load_shape_projection(
        ShapeManifestIR(root=snap, default_codec="xort2_g128", projection_specs={stem: {"k_dim": 128}}),
        {f"{stem}.packed": x2.packed, f"{stem}.meta": x2.meta},
        stem,
        codec="xort2_g128",
        L=12,
    )
    assert isinstance(loaded, XortLinear)

    # Legacy config.json['omx_xort'] symlinked into sibling blobs/ also works.
    omx_snap = repo / "snapshots" / "11223344"
    omx_snap.mkdir()
    cfg_blob = blobs / "99887766"
    cfg_blob.write_text(
        json.dumps(
            {
                "num_hidden_layers": 1,
                "num_experts": 4,
                "omx_xort": {
                    "format": "omx_xort_v1",
                    "hot_format": "affine_q4_g64",
                    "xort_L": 12,
                    "n_hot_per_layer": [2],
                },
            }
        ),
        encoding="utf-8",
    )
    (omx_snap / "config.json").symlink_to(Path("../../blobs/99887766"))
    assert discover_shape_manifest(omx_snap).source_kind == "legacy_omx"

    # Security boundaries inside snapshots/:
    # (a) in-snapshot symlink rejected unless allow_symlinks=True.
    in_snap_real = snap / "real.json"
    in_snap_real.write_text('{"format_version": 2}', encoding="utf-8")
    (snap / SHAPE_MANIFEST_FILENAME).unlink()
    (snap / SHAPE_MANIFEST_FILENAME).symlink_to(in_snap_real)
    with pytest.raises(ValueError, match="Symlink rejected"):
        discover_shape_manifest(snap)
    assert discover_shape_manifest(snap, allow_symlinks=True).format_version == 2

    # (b) sibling snapshot symlink rejected even with allow_symlinks=True.
    secret_other = other_snap / "secret.json"
    secret_other.write_text('{"format_version": 2}', encoding="utf-8")
    (snap / SHAPE_MANIFEST_FILENAME).unlink()
    (snap / SHAPE_MANIFEST_FILENAME).symlink_to(secret_other)
    with pytest.raises(ValueError, match="escapes manifest root"):
        discover_shape_manifest(snap, allow_symlinks=True)

    # (c) symlink escape via blobs/ -> outside rejected.
    outside = tmp_path / "outside.json"
    outside.write_text('{"format_version": 2}', encoding="utf-8")
    evil_blob = blobs / "evil"
    evil_blob.symlink_to(outside)
    (snap / SHAPE_MANIFEST_FILENAME).unlink()
    (snap / SHAPE_MANIFEST_FILENAME).symlink_to(Path("../../blobs/evil"))
    with pytest.raises(ValueError, match="escapes manifest root"):
        discover_shape_manifest(snap, allow_symlinks=True)

    # (d) direct '..' path traversal in layer_files stays rejected even into blobs/.
    traversal_blob = blobs / "trav"
    traversal_blob.write_text(
        json.dumps({"format_version": 2, "layer_files": {"0": "../../blobs/a1b2c3d4.safetensors"}}),
        encoding="utf-8",
    )
    (snap / SHAPE_MANIFEST_FILENAME).unlink()
    (snap / SHAPE_MANIFEST_FILENAME).symlink_to(Path("../../blobs/trav"))
    with pytest.raises(ValueError, match="Path traversal"):
        discover_shape_manifest(snap)

    # (e) symlinked blobs/ directory itself is rejected.
    bad_repo = tmp_path / "models--org--bad"
    bad_snap = bad_repo / "snapshots" / "rev1"
    bad_snap.mkdir(parents=True)
    ext_dir = tmp_path / "ext_dir"
    ext_dir.mkdir()
    (ext_dir / "obj").write_text('{"format_version": 2}', encoding="utf-8")
    (bad_repo / "blobs").symlink_to(ext_dir)
    (bad_snap / SHAPE_MANIFEST_FILENAME).symlink_to(Path("../../blobs/obj"))
    with pytest.raises(ValueError, match="escapes manifest root"):
        discover_shape_manifest(bad_snap)

    # (f) non-bool allow_symlinks rejected.
    with pytest.raises(TypeError, match="allow_symlinks"):
        discover_shape_manifest(snap, allow_symlinks=1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. safetensors_stream: _inspect_runtime_entry handles nn.Module dict subclasses
# ---------------------------------------------------------------------------


def test_inspect_runtime_entry_unwraps_mapping_module_before_dict_metadata(tmp_path: Path) -> None:
    lin = nn.Linear(8, 4, bias=False)
    assert isinstance(lin, Mapping) and hasattr(lin, "weight")
    w_np = np.arange(32, dtype=np.float32).reshape(4, 8)
    lin.weight = mx.array(w_np, dtype=mx.float32)

    sh, dt, obj, sha = _inspect_runtime_entry("layers.0.proj.weight", lin)
    assert sh == (4, 8)
    assert dt is None
    assert obj is lin.weight
    assert sha is None

    # End-to-end bijection verification with SHA-256 hashing succeeds directly on nn.Linear.
    st_path = tmp_path / "mod.safetensors"
    write_safetensors_file(st_path, {"layers.0.proj.weight": array_to_raw_tensor(w_np, "F32")})
    rep = verify_safetensors_module_bijection(st_path, {"layers.0.proj.weight": lin}, verify_hashes=True)
    assert rep["ok"] is True

    # Plain metadata dict (even containing a "weight" key) still parses as a descriptor mapping.
    meta = {"shape": [4, 8], "dtype": "F32", "sha256": "abc123", "weight": "ignored"}
    assert _inspect_runtime_entry("layers.0.proj.weight", meta) == ((4, 8), "F32", None, "abc123")


# ---------------------------------------------------------------------------
# 4. rolling._resolve_slc_b_star: mass-weighted bpw for omx_xort
# ---------------------------------------------------------------------------


def test_resolve_slc_b_star_omx_xort_mass_weighted_bpw(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_shared.roofline as roofline_mod

    seen_eb: list[float] = []
    orig_fn = roofline_mod.compute_moe_slc_crossover

    def _spy(**kwargs: Any) -> dict[str, Any]:
        seen_eb.append(float(kwargs["expert_bytes"]))
        return orig_fn(**kwargs)

    monkeypatch.setattr(roofline_mod, "compute_moe_slc_crossover", _spy)
    expert_params = 3 * 2048 * 512

    def _model(omx: Any) -> Any:
        return SimpleNamespace(
            config=SimpleNamespace(
                num_experts=256,
                num_experts_per_tok=8,
                hidden_size=2048,
                moe_intermediate_size=512,
                omx_xort=omx,
            )
        )

    # oMX-Q4X2 112h: Zipf(1.0) mass-weighted bpw (~4.18, matching ~4.11 empirical hit-rate B*).
    seen_eb.clear()
    b_112 = _resolve_slc_b_star(
        _model({"format": "omx_xort_v1", "hot_format": "affine_q4_g64", "n_hot_per_layer": [112] * 40}),
        slc_mib=24,
    )
    bpw_112 = seen_eb[-1] * 8.0 / expert_params
    assert 4.05 <= bpw_112 <= 4.25
    assert b_112 == 2  # Was 5 under hardcoded 2.25 bpw!

    # Uniform xort2 (0 hot) -> exact 2.25 bpw; all-hot xort3 (256/256) -> exact 3.25 bpw.
    seen_eb.clear()
    b_0 = _resolve_slc_b_star(
        _model({"hot_format": "affine_q4_g64", "n_hot_per_layer": [0] * 40}),
        slc_mib=24,
    )
    assert math.isclose(seen_eb[-1] * 8.0 / expert_params, 2.25, rel_tol=1e-12)
    assert b_0 == 5

    seen_eb.clear()
    _resolve_slc_b_star(_model({"hot_format": "xort3_g128", "n_hot_per_layer": [256] * 40}), slc_mib=24)
    assert math.isclose(seen_eb[-1] * 8.0 / expert_params, 3.25, rel_tol=1e-12)

    # Unknown / malformed omx_xort safely falls back to 2.25 bpw.
    for bad_omx in (
        True,
        {"hot_format": "unknown_fmt", "n_hot_per_layer": [112]},
        {"hot_format": "affine_q4_g64", "n_hot_per_layer": []},
        {"hot_format": "affine_q4_g64", "n_hot_per_layer": [300]},
        {"hot_format": "affine_q4_g64", "n_hot_per_layer": [True]},
    ):
        seen_eb.clear()
        _resolve_slc_b_star(_model(bad_omx), slc_mib=24)
        assert math.isclose(seen_eb[-1] * 8.0 / expert_params, 2.25, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 5. packager: route hook (object.__setattr__ + moe_route_fp32) & planner wiring
# ---------------------------------------------------------------------------


def _mini_qwen4_cfg(*, num_layers: int = 2, num_experts: int = 8, top_k: int = 2) -> Qwen4Config:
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
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        ple_layer_ids=[],
    )


def _write_mini_qwen4_ckpt(directory: Path, cfg: Qwen4Config, *, seed: int = 19) -> None:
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
    pfx = "language_model.model."
    for rel_k, val in flat.items():
        full_k = f"{pfx}{rel_k}"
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
        if rel_k.endswith(".weight") and val.ndim == 2 and int(val.shape[1]) % 64 == 0:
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
        json.dumps({"metadata": {"total_size": 0}, "weight_map": {k: "model.safetensors" for k in raw_tensors}}),
        encoding="utf-8",
    )
    cfg_dict = asdict(cfg)
    qtbl: dict[str, Any] = {"group_size": 64, "bits": 4, "mode": "affine"}
    qtbl.update(q_overrides)
    cfg_dict["quantization"] = qtbl
    (directory / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")


def test_calibrate_route_hook_captures_fast_fp32_bypass_dict_shadow_and_think_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_qwen4._checkpoint as ckpt_mod
    import fast_qwen4.packager as pkg_mod
    import fast_qwen4.tokenizer as tok_mod

    cfg = _mini_qwen4_cfg(num_layers=2, num_experts=8, top_k=2)
    src = tmp_path / "src_cal"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(asdict(cfg)), encoding="utf-8")
    (src / "tiktoken.model").write_bytes(b"stub")
    (src / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    # Layer 0 uses a dict-subclass whose __setattr__ traps callables inside the dict instead of
    # __dict__ (so naive `mlp.route = hook` fails to shadow `self.route`!), AND delegates to
    # `decode_kernels.moe_route_fp32` inside `route()` (must NOT double-count).
    # Layer 1 bypasses `self.route()` completely via `decode_kernels.moe_route_fp32` inside
    # `components_sorted()` (reproducing model.py:1720 under fp32_router=True).
    class _StubKernelMlp(dict):
        def __init__(self, layer_i: int, bypass_route: bool) -> None:
            super().__init__()
            object.__setattr__(self, "_layer_i", layer_i)
            object.__setattr__(self, "_bypass", bypass_route)

        def __setattr__(self, key: str, value: Any) -> None:
            self[key] = value  # Deliberately shadows into dict, NOT __dict__!

        def route(self, x: mx.array, *, exact: bool = False) -> tuple[mx.array, mx.array]:
            idx, sc, _ = decode_kernels.moe_route_fp32(x, x, None)
            return idx, sc

        def components_sorted(self, x: mx.array) -> mx.array:
            if self._bypass:
                idx, _, _ = decode_kernels.moe_route_fp32(x, x, None)
                return idx
            idx, _ = self.route(x)
            return idx

    seen_fp32_flag: list[bool] = []
    call_seq = {"n": 0}

    def _fake_moe_route_fp32(logits: mx.array, x: mx.array, sg: Any) -> tuple[mx.array, mx.array, mx.array]:
        t_len = int(x.shape[1])
        # Layer 0 picks experts (0, 1); layer 1 picks experts (6, 7).
        base = 0 if (call_seq["n"] % 2 == 0) else 6
        call_seq["n"] += 1
        idx = mx.array(np.tile(np.array([[base, base + 1]], dtype=np.int32), (t_len, 1)), dtype=mx.int32)
        sc = mx.full((t_len, 2), 0.5, dtype=mx.bfloat16)
        sg_out = mx.zeros((t_len, 1), dtype=mx.bfloat16)
        return idx, sc, sg_out

    monkeypatch.setattr(decode_kernels, "moe_route_fp32", _fake_moe_route_fp32)

    class _FakeModel:
        def __init__(self) -> None:
            self.layers = [
                SimpleNamespace(mlp=_StubKernelMlp(0, bypass_route=False)),
                SimpleNamespace(mlp=_StubKernelMlp(1, bypass_route=True)),
            ]

        def forward_hidden(self, tok_mx: mx.array) -> mx.array:
            for layer in self.layers:
                layer.mlp.components_sorted(tok_mx)
            return tok_mx

        def close(self) -> None:
            pass

    def _fake_load(model_dir: Any, **kwargs: Any) -> _FakeModel:
        seen_fp32_flag.append(bool(kwargs.get("fp32_router")))
        return _FakeModel()

    class _FakeTok:
        def __init__(self, _dir: Any) -> None:
            pass

        def encode(self, _text: str, *, allow_special: bool = True) -> list[int]:
            return [42]

    monkeypatch.setattr(ckpt_mod, "load_qwen4_model", _fake_load)
    monkeypatch.setattr(tok_mod, "Qwen4Tokenizer", _FakeTok)
    monkeypatch.setattr(pkg_mod, "compute_expert_distortion_from_shards", lambda *a, **kw: np.ones((2, 8)))

    cal = calibrate_qwen4_mixed_bit(src, token_sequences=[[1, 2, 42, 3, 4]], device="cpu")
    assert seen_fp32_flag == [True]
    assert cal.metadata["fp32_router"] is True
    # 5 tokens * top_k=2 = 10 activations per layer (no double-counting on L0, no miss on L1).
    assert cal.traffic_counts[0].tolist() == [5.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert cal.traffic_counts[1].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 5.0]
    # </think> token id 42 at pos 2 marks window [1, 2, 3] = 3 tokens per layer for RTAQ.
    assert cal.rtaq_scores is not None
    assert cal.rtaq_scores[0, 0] == 3.0 and cal.rtaq_scores[1, 7] == 3.0
    # Global kernel hook restored after calibration.
    assert decode_kernels.moe_route_fp32 is _fake_moe_route_fp32

    # Hooks are restored even when forward_hidden raises.
    class _BoomModel(_FakeModel):
        def forward_hidden(self, tok_mx: mx.array) -> mx.array:
            raise RuntimeError("boom")

    monkeypatch.setattr(ckpt_mod, "load_qwen4_model", lambda *a, **kw: _BoomModel())
    with pytest.raises(RuntimeError, match="boom"):
        calibrate_qwen4_mixed_bit(src, token_sequences=[[1, 2]], device="cpu")
    assert decode_kernels.moe_route_fp32 is _fake_moe_route_fp32


def test_packager_trunk_planner_lambda_base_distortions_solver_and_joint_moe_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Qwen4Config(
        num_hidden_layers=3,
        num_experts=4,
        num_experts_per_tok=2,
        quantization={"group_size": 64, "bits": 8, "mode": "affine"},
    )
    shard = tmp_path / "dummy.safetensors"
    locations: dict[str, TensorLocation] = {}
    layer_non_expert: dict[int, list[str]] = {}
    pfx = "language_model.model."
    for li in range(3):
        stem = f"{pfx}layers.{li}.linear_attn.out_proj"
        locations[f"{stem}.weight"] = TensorLocation(shard, f"{stem}.weight", "U32", (128, 32), 0, 128 * 32 * 4)
        locations[f"{stem}.scales"] = TensorLocation(shard, f"{stem}.scales", "BF16", (128, 2), 0, 128 * 2 * 2)
        locations[f"{stem}.biases"] = TensorLocation(shard, f"{stem}.biases", "BF16", (128, 2), 0, 128 * 2 * 2)
        layer_non_expert[li] = [f"{stem}.weight", f"{stem}.scales", f"{stem}.biases"]

    captured: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
    orig_alloc = mbc.allocate_joint_trunk_moe_rushton

    def _spy_alloc(blocks: Any, **kwargs: Any) -> dict[str, Any]:
        captured.append((list(blocks), dict(kwargs)))
        return orig_alloc(blocks, **kwargs)

    monkeypatch.setattr(mbc, "allocate_joint_trunk_moe_rushton", _spy_alloc)

    common: dict[str, Any] = dict(
        config=cfg,
        locations=locations,
        layer_non_expert=layer_non_expert,
        router_by_layer={},
        aux_keys=[],
        num_layers=3,
        norm_trunk_plan={},
        use_rushton_trunk=True,
        trunk_target_bpw=None,
        trunk_budget_bytes=None,
        norm_trunk_opts=(4.5, 6.5, 8.5),
        extra_pinned_canon=frozenset(_DEFAULT_EXTRA_PINNED_TRUNK),
        allow_lossy_trunk_repack=False,
        has_bf16_source=True,
        base_is_quantized=True,
        base_is_bit_exact_q4_g64=False,
        allow_lossy_cold_repack=False,
        scale_dtype="bfloat16",
        kl_frozen_layer=np.array([1.0, 1.0, 1.0], dtype=np.float64),
    )

    pi = np.full((3, 4), 25.0, dtype=np.float64)
    exp_d = np.ones((3, 4), dtype=np.float64)
    l2_raw = f"{pfx}layers.2.linear_attn.out_proj"
    _plan_protected_trunk_compression(
        **common,
        trunk_lambda_base={l2_raw: 1e4},
        trunk_distortions={"layers.2.linear_attn.out_proj": {4.5: 0.9, 6.5: 0.2, 8.5: 0.01}},
        budget_regime="decode_read",
        trunk_solver="rco",
        pi_counts_or_probs=pi,
        expert_distortion=exp_d,
        expert_params=0,
    )
    blocks_seen, kw_seen = captured[-1]
    by_name = {b["name"]: b for b in blocks_seen}
    assert by_name["layers.1.linear_attn.out_proj"]["lambda_base"] == 1.0
    assert by_name["layers.2.linear_attn.out_proj"]["lambda_base"] == 1e4
    assert by_name["layers.2.linear_attn.out_proj"]["distortions"] == {4.5: 0.9, 6.5: 0.2, 8.5: 0.01}
    assert kw_seen["budget_regime"] == "decode_read"
    assert kw_seen["solver"] == "rco"
    assert kw_seen["top_k"] == 2
    assert kw_seen["mhc_pin"] is True
    assert kw_seen["pi_counts_or_probs"] is pi

    # Tight budget flips L2 to Q8 and L1 to Q4 when L2 has much larger lambda_base.
    # Each stem: Q8_g64 = 17,408 B; Q4_g64 = 9,216 B. L0 is pinned (17,408 B).
    # Budget for L0(Q8) + L1(Q4) + L2(Q8) = 44,032 B.
    monkeypatch.setattr(mbc, "allocate_joint_trunk_moe_rushton", orig_alloc)
    targets, _, _, _ = _plan_protected_trunk_compression(
        **{**common, "trunk_budget_bytes": 17_408 + 9_216 + 17_408},
        trunk_lambda_base={"layers.1.linear_attn.out_proj": 1.0, "layers.2.linear_attn.out_proj": 1e6},
    )
    assert targets[f"{pfx}layers.1.linear_attn.out_proj"] == (4, 64)
    assert f"{pfx}layers.2.linear_attn.out_proj" not in targets  # Stays Q8_g64!

    # Rejects mixing trunk-only budget with pi_counts_or_probs when expert_params > 0.
    with pytest.raises(ValueError, match="joint_uma_budget_bytes"):
        _plan_protected_trunk_compression(
            **{**common, "trunk_budget_bytes": 100_000},
            pi_counts_or_probs=pi,
            expert_distortion=exp_d,
            expert_params=8000,
        )

    # Rejects invalid trunk_solver & conflicting canonical trunk_lambda_base keys.
    with pytest.raises(ValueError, match="trunk_solver"):
        _plan_protected_trunk_compression(**common, trunk_solver="bogus")
    with pytest.raises(ValueError, match="Conflicting trunk_lambda_base"):
        _plan_protected_trunk_compression(
            **common,
            trunk_lambda_base={l2_raw: 1.0, "layers.2.linear_attn.out_proj": 2.0},
        )

    # pack_omx_xort_checkpoint forwards trunk_solver="rco" & trunk_lambda_base end-to-end.
    base = tmp_path / "base_omx"
    mini_cfg = _mini_qwen4_cfg(num_layers=2, num_experts=2, top_k=1)
    _write_mini_qwen4_ckpt(base, mini_cfg, seed=31)
    out = tmp_path / "out_omx"
    rep = pack_omx_xort_checkpoint(
        base,
        out,
        hot_format="affine_q4_g64",
        n_hot=2,
        use_rushton_trunk=True,
        trunk_target_bpw=4.5,
        trunk_solver="rco",
        budget_regime="decode_read",
        trunk_lambda_base={"layers.1.linear_attn.out_proj": 5.0},
        device="cpu",
    )
    assert rep.trunk_requantized_stems == 3
    man = json.loads((out / "pack_manifest.json").read_text(encoding="utf-8"))
    assert man["pack_options"]["trunk_solver"] == "rco"
    # Omitted for trunk-only pack_omx_xort_checkpoint to preserve pre-Lane-M resume compat.
    assert "trunk_budget_regime" not in man["pack_options"]

    # trunk_solver is omitted from pack_options when use_rushton_trunk=False.
    out_norush = tmp_path / "out_norush"
    pack_omx_xort_checkpoint(
        base,
        out_norush,
        hot_format="affine_q4_g64",
        n_hot=2,
        use_rushton_trunk=False,
        trunk_solver="rco",
        device="cpu",
    )
    man_norush = json.loads((out_norush / "pack_manifest.json").read_text(encoding="utf-8"))
    assert "trunk_solver" not in man_norush["pack_options"]
    assert "trunk_budget_regime" not in man_norush["pack_options"]


# ---------------------------------------------------------------------------
# 6. Blind-review regression coverage (P1-1..P1-2, P2-3..P2-9)
# ---------------------------------------------------------------------------


def _build_q8_stem_locations(tmp_path: Path, num_layers: int) -> tuple[dict[str, TensorLocation], dict[int, list[str]]]:
    shard = tmp_path / "dummy.safetensors"
    locations: dict[str, TensorLocation] = {}
    layer_non_expert: dict[int, list[str]] = {}
    pfx = "language_model.model."
    for li in range(num_layers):
        stem = f"{pfx}layers.{li}.linear_attn.out_proj"
        locations[f"{stem}.weight"] = TensorLocation(shard, f"{stem}.weight", "U32", (128, 32), 0, 128 * 32 * 4)
        locations[f"{stem}.scales"] = TensorLocation(shard, f"{stem}.scales", "BF16", (128, 2), 0, 128 * 2 * 2)
        locations[f"{stem}.biases"] = TensorLocation(shard, f"{stem}.biases", "BF16", (128, 2), 0, 128 * 2 * 2)
        layer_non_expert[li] = [f"{stem}.weight", f"{stem}.scales", f"{stem}.biases"]
    return locations, layer_non_expert


def test_p1_resume_guards_changed_trunk_overrides_and_pre_lane_m_compat(tmp_path: Path) -> None:
    cfg = _mini_qwen4_cfg(num_layers=3, num_experts=2, top_k=1)
    base = tmp_path / "base_res"
    _write_mini_qwen4_ckpt(base, cfg, seed=41)

    r45 = pack_omx_xort_checkpoint(
        base, tmp_path / "r45", hot_format="affine_q4_g64", n_hot=2, use_rushton_trunk=True, trunk_target_bpw=4.5, device="cpu"
    )
    r85 = pack_omx_xort_checkpoint(
        base, tmp_path / "r85", hot_format="affine_q4_g64", n_hot=2, use_rushton_trunk=True, trunk_target_bpw=8.5, device="cpu"
    )
    assert r45.trunk_bytes is not None and r85.trunk_bytes is not None
    mid_b = r45.trunk_bytes + (r85.trunk_bytes - r45.trunk_bytes) // 2

    l1_stem = "layers.1.linear_attn.out_proj"
    l2_stem = "layers.2.linear_attn.out_proj"
    out = tmp_path / "out_res"
    pack_omx_xort_checkpoint(
        base,
        out,
        hot_format="affine_q4_g64",
        n_hot=2,
        use_rushton_trunk=True,
        trunk_budget_bytes=mid_b,
        budget_regime="decode_read",
        trunk_lambda_base={l1_stem: 1e6, l2_stem: 1.0},
        device="cpu",
    )
    saved_man = json.loads((out / "pack_manifest.json").read_text(encoding="utf-8"))
    saved_sha = saved_man["extra"]["trunk_plan_sha256"]
    assert "trunk_budget_regime" not in saved_man["pack_options"]

    # Bare resume=True (and pre-Lane-M manifest without trunk_budget_regime) succeeds and keeps saved plan.
    pack_omx_xort_checkpoint(
        base,
        out,
        hot_format="affine_q4_g64",
        n_hot=2,
        use_rushton_trunk=True,
        trunk_budget_bytes=mid_b,
        budget_regime="decode_read",
        resume=True,
        device="cpu",
    )
    assert json.loads((out / "pack_manifest.json").read_text(encoding="utf-8"))["extra"]["trunk_plan_sha256"] == saved_sha

    # Matching trunk_lambda_base succeeds on resume.
    pack_omx_xort_checkpoint(
        base,
        out,
        hot_format="affine_q4_g64",
        n_hot=2,
        use_rushton_trunk=True,
        trunk_budget_bytes=mid_b,
        budget_regime="decode_read",
        trunk_lambda_base={l1_stem: 1e6, l2_stem: 1.0},
        resume=True,
        device="cpu",
    )

    # Changed trunk_lambda_base raises PackResumeMismatchError naming trunk_lambda_base/trunk_distortions.
    with pytest.raises(PackResumeMismatchError, match="trunk_lambda_base/trunk_distortions"):
        pack_omx_xort_checkpoint(
            base,
            out,
            hot_format="affine_q4_g64",
            n_hot=2,
            use_rushton_trunk=True,
            trunk_budget_bytes=mid_b,
            budget_regime="decode_read",
            trunk_lambda_base={l1_stem: 1.0, l2_stem: 1e6},
            resume=True,
            device="cpu",
        )

    # Changed trunk_distortions raises PackResumeMismatchError.
    with pytest.raises(PackResumeMismatchError, match="trunk_lambda_base/trunk_distortions"):
        pack_omx_xort_checkpoint(
            base,
            out,
            hot_format="affine_q4_g64",
            n_hot=2,
            use_rushton_trunk=True,
            trunk_budget_bytes=mid_b,
            budget_regime="decode_read",
            trunk_distortions={l2_stem: {4.5: 1e6, 6.5: 1e5, 8.5: 0.0}},
            resume=True,
            device="cpu",
        )


def test_p1_subset_trunk_distortions_and_p2_planner_validations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_qwen4.packager as pkg_mod

    cfg = Qwen4Config(
        num_hidden_layers=3,
        num_experts=4,
        num_experts_per_tok=2,
        quantization={"group_size": 64, "bits": 8, "mode": "affine"},
    )
    locations, layer_non_expert = _build_q8_stem_locations(tmp_path, 3)
    pfx = "language_model.model."
    common: dict[str, Any] = dict(
        config=cfg,
        locations=locations,
        layer_non_expert=layer_non_expert,
        router_by_layer={},
        aux_keys=[],
        num_layers=3,
        norm_trunk_plan={},
        use_rushton_trunk=True,
        trunk_target_bpw=None,
        trunk_budget_bytes=None,
        norm_trunk_opts=(4.5, 6.5, 8.5),
        extra_pinned_canon=frozenset(_DEFAULT_EXTRA_PINNED_TRUNK),
        allow_lossy_trunk_repack=False,
        has_bf16_source=True,
        base_is_quantized=True,
        base_is_bit_exact_q4_g64=False,
        allow_lossy_cold_repack=False,
        scale_dtype="bfloat16",
        kl_frozen_layer=np.array([1.0, 1.0, 1.0], dtype=np.float64),
    )

    # P1-2: Subset trunk_distortions ({8.5} only on L2) + trunk_target_bpw=4.5 stays feasible and keeps L2 at Q8.
    targets, _, _, _ = _plan_protected_trunk_compression(
        **{**common, "trunk_target_bpw": 4.5},
        trunk_distortions={"layers.2.linear_attn.out_proj": {8.5: 0.01}},
    )
    assert targets[f"{pfx}layers.1.linear_attn.out_proj"] == (4, 64)
    assert f"{pfx}layers.2.linear_attn.out_proj" not in targets

    # Empty matched_dist raises ValueError.
    with pytest.raises(ValueError, match="no entries matching valid candidate bpw"):
        _plan_protected_trunk_compression(
            **{**common, "trunk_target_bpw": 4.5},
            trunk_distortions={"layers.2.linear_attn.out_proj": {5.5: 0.2}},
        )

    # Conflicting BPW keys within 1e-12 and 1e-9 candidate collapse raise ValueError.
    with pytest.raises(ValueError, match="Conflicting trunk_distortions"):
        _plan_protected_trunk_compression(
            **common,
            trunk_distortions={"layers.2.linear_attn.out_proj": {4.5: 0.1, 4.5 + 1e-13: 0.2}},
        )
    with pytest.raises(ValueError, match="Conflicting trunk_distortions"):
        _plan_protected_trunk_compression(
            **common,
            trunk_distortions={"layers.2.linear_attn.out_proj": {4.5: 0.1, 4.5 + 1e-10: 0.2}},
        )

    # Duplicate canonical stems agreeing within isclose succeed; differing values raise.
    _plan_protected_trunk_compression(
        **common,
        trunk_distortions={
            f"{pfx}layers.2.linear_attn.out_proj": {4.5: 0.1 + 0.2, 8.5: 0.01},
            "layers.2.linear_attn.out_proj": {4.5 + 1e-15: 0.3, 8.5: 0.01},
        },
    )
    with pytest.raises(ValueError, match="Conflicting trunk_distortions"):
        _plan_protected_trunk_compression(
            **common,
            trunk_distortions={
                f"{pfx}layers.2.linear_attn.out_proj": {4.5: 0.3, 8.5: 0.01},
                "layers.2.linear_attn.out_proj": {4.5: 0.4, 8.5: 0.01},
            },
        )

    # Complex values rejected with ValueError.
    with pytest.raises(ValueError, match="finite numeric"):
        _plan_protected_trunk_compression(**common, trunk_lambda_base={"layers.1.linear_attn.out_proj": np.complex128(1.0)})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="finite numeric"):
        _plan_protected_trunk_compression(**common, trunk_distortions={"layers.1.linear_attn.out_proj": {np.complex128(4.5): 0.1}})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="finite numeric"):
        _plan_protected_trunk_compression(**common, trunk_distortions={"layers.1.linear_attn.out_proj": {4.5: np.complex128(0.1)}})  # type: ignore[dict-item]

    # P2-3: expert_params=True & joint_uma_budget_bytes="invalid" caught even when num_layers=1 (no free_recs) or use_rushton_trunk=False.
    locs_1, lne_1 = _build_q8_stem_locations(tmp_path, 1)
    cfg_1 = Qwen4Config(num_hidden_layers=1, num_experts=4, num_experts_per_tok=2, quantization={"group_size": 64, "bits": 8, "mode": "affine"})
    common_1 = {**common, "config": cfg_1, "locations": locs_1, "layer_non_expert": lne_1, "num_layers": 1, "kl_frozen_layer": None}
    pi_1 = np.full((1, 4), 10.0)
    with pytest.raises(ValueError, match="expert_params"):
        _plan_protected_trunk_compression(**common_1, pi_counts_or_probs=pi_1, expert_distortion=np.ones((1, 4)), expert_params=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="joint_uma_budget_bytes"):
        _plan_protected_trunk_compression(**common_1, pi_counts_or_probs=pi_1, expert_distortion=np.ones((1, 4)), joint_uma_budget_bytes="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not both"):
        _plan_protected_trunk_compression(**{**common_1, "use_rushton_trunk": False, "trunk_budget_bytes": 100_000}, pi_counts_or_probs=pi_1, joint_uma_budget_bytes=200_000)

    # expert_hot_bpw / expert_cold_bpw are forwarded uncoerced so allocator rejects bool/str.
    with pytest.raises(TypeError, match="expert_hot_bpw"):
        _plan_protected_trunk_compression(
            **common,
            pi_counts_or_probs=np.full((3, 4), 10.0),
            expert_distortion=np.ones((3, 4)),
            expert_hot_bpw=True,  # type: ignore[arg-type]
        )

    # n_moe_l > max_trunk_layer + 1 succeeds with matching coupling length.
    locs_2, lne_2 = _build_q8_stem_locations(tmp_path, 2)
    cfg_2 = Qwen4Config(num_hidden_layers=2, num_experts=4, num_experts_per_tok=2, quantization={"group_size": 64, "bits": 8, "mode": "affine"})
    seen_coupling_shape: list[tuple[int, ...]] = []
    orig_alloc = mbc.allocate_joint_trunk_moe_rushton

    def _spy(blocks: Any, **kw: Any) -> dict[str, Any]:
        seen_coupling_shape.append(tuple(kw["moe_coupling"].shape))
        return orig_alloc(blocks, **kw)

    monkeypatch.setattr(mbc, "allocate_joint_trunk_moe_rushton", _spy)
    _plan_protected_trunk_compression(
        **{**common, "config": cfg_2, "locations": locs_2, "layer_non_expert": lne_2, "num_layers": 2, "kl_frozen_layer": None},
        pi_counts_or_probs=np.full((5, 4), 10.0),
        expert_distortion=np.ones((5, 4)),
        expert_params=0,
    )
    assert seen_coupling_shape == [(5,)]

    # Eager validation in pack_omx_xort_checkpoint fires BEFORE calibration/checkpoint scan.
    stub_src = tmp_path / "stub_src"
    stub_src.mkdir()
    (stub_src / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(pkg_mod, "calibrate_qwen4_mixed_bit", lambda *a, **kw: pytest.fail("should fail before calibrate"))
    with pytest.raises(ValueError, match="budget_regime"):
        pack_omx_xort_checkpoint(stub_src, tmp_path / "o1", n_hot=1, budget_regime="bogus", run_calibration=True)
    with pytest.raises(ValueError, match="trunk_lambda_base"):
        pack_omx_xort_checkpoint(stub_src, tmp_path / "o2", n_hot=1, trunk_lambda_base={"x": -1.0}, run_calibration=True)
    with pytest.raises(ValueError, match="trunk_distortions"):
        pack_omx_xort_checkpoint(stub_src, tmp_path / "o3", n_hot=1, trunk_distortions={"x": {0.0: 0.1}}, run_calibration=True)


def test_p2_rushton_extreme_row_scaling_and_rco_decode_read() -> None:
    trunk = [{"name": "layers.1.linear_attn.out_proj.weight", "layer": 0, "n_params": 8000, "lambda_base": 0.0}]
    # 1e308 overflow row + 1e-320 subnormal row alongside >1 row + huge-ratio water-fill row.
    pi_ext = np.array(
        [
            [1e308, 1e308, 1e308, 1e308],
            [1e-320, 1e-320, 1e-320, 1e-320],
            [1.0, 1e-320, 1e-320, 0.0],
        ],
        dtype=np.float64,
    )
    res_ext = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi_ext,
        kl_frozen_moe=np.ones(3),
        expert_distortion=np.ones((3, 4)),
        expert_params=8000,
        expert_hot_bpw=2.25,
        expert_cold_bpw=2.25,
        top_k=2,
        uma_budget_bytes=4000 + 12 * 2250,
        trunk_options_bpw=(4.0,),
    )
    # Row 0: [0.5]*4 (B=2 -> 3.0), Row 1: [0.5]*4 (B=2 -> 3.0), Row 2: [1.0, 0.5, 0.5, 0.0] (B=2 -> 2.5).
    assert math.isclose(res_ext["active_bytes_by_b"][1] - 4000.0, 6.0 * 2250.0, rel_tol=1e-12)
    assert math.isclose(res_ext["active_bytes_by_b"][2] - 4000.0, 8.5 * 2250.0, rel_tol=1e-12)

    # budget_regime="decode_read" with solver="rco" and lambda_t > 0.
    pi = np.array([[1000.0, 10.0]], dtype=np.float64)
    exp_d = np.array([[1.0, 10.0]], dtype=np.float64)
    budget_1 = 4000 + 2 * 2250 + 1000
    res_rco_store = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=np.array([2.0]),
        expert_distortion=exp_d,
        expert_params=8000,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        uma_budget_bytes=budget_1,
        lambda_t=1e-9,
        budget_regime="storage",
        solver="rco",
        trunk_options_bpw=(4.0,),
    )
    res_rco_read = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=np.array([2.0]),
        expert_distortion=exp_d,
        expert_params=8000,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        uma_budget_bytes=budget_1,
        lambda_t=1e-9,
        budget_regime="decode_read",
        solver="rco",
        trunk_options_bpw=(4.0,),
    )
    assert res_rco_store["moe_allocation"]["hot_mask"].tolist() == [[True, False]]
    assert res_rco_read["moe_allocation"]["hot_mask"].tolist() == [[False, True]]
    assert res_rco_read["budget_regime"] == "decode_read"


def test_p2_stream_attrdict_descriptor_and_user_module_subclass() -> None:
    class _AttrDict(dict):
        def __getattr__(self, key: str) -> Any:
            try:
                return self[key]
            except KeyError as exc:
                raise AttributeError(key) from exc

    desc = _AttrDict(shape=[4, 8], dtype="F32", sha256="dead", weight="not-a-tensor")
    assert hasattr(desc, "weight")
    assert _inspect_runtime_entry("layers.0.w", desc) == ((4, 8), "F32", None, "dead")

    # User-defined mlx.nn.Module subclass outside `mlx.*` still unwraps `.weight`.
    class _UserLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = mx.zeros((2, 4), dtype=mx.float32)

    mod = _UserLinear()
    assert not type(mod).__module__.startswith("mlx.")
    sh, dt, obj, sha = _inspect_runtime_entry("layers.0.w", mod)
    assert sh == (2, 4) and dt is None and obj is mod.weight and sha is None


def test_p2_shape_manifest_mx_load_nested_chained_blobs_and_uppercase_alias(tmp_path: Path) -> None:
    # Reject filesystem root as repo_root (`/snapshots/rev`).
    assert _hf_snapshot_blobs_dir(Path("/snapshots/rev")) is None

    repo = tmp_path / "models--org--demo2"
    blobs = repo / "blobs"
    snap = repo / "snapshots" / "rev0"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)

    blob_file = blobs / "ff00aa11"
    tmp_st = blobs / "ff00aa11.safetensors"
    arr = mx.arange(16, dtype=mx.uint32)
    mx.save_safetensors(str(tmp_st), {"w": arr})
    tmp_st.rename(blob_file)

    man_blob = blobs / "00112233"
    man_blob.write_text(
        json.dumps(
            {
                "format_version": 2,
                "default_codec": "XORT2_G128",
                "layer_files": {"0": "layer_00.safetensors"},
            }
        ),
        encoding="utf-8",
    )
    (snap / "layer_00.safetensors").symlink_to(Path("../../blobs/ff00aa11"))
    (snap / SHAPE_MANIFEST_FILENAME).symlink_to(Path("../../blobs/00112233"))

    ir = discover_shape_manifest(snap)
    assert ir.default_codec == "xort_g128"
    files = load_shape_layer_files(ir)
    loaded_tensors = mx.load(str(files[0]), format="safetensors")
    assert mx.array_equal(loaded_tensors["w"], arr).item()

    # Nested subdir inside blobs/ rejected.
    nested = blobs / "sub"
    nested.mkdir()
    (nested / "obj").write_text('{"format_version": 2}', encoding="utf-8")
    (snap / SHAPE_MANIFEST_FILENAME).unlink()
    (snap / SHAPE_MANIFEST_FILENAME).symlink_to(Path("../../blobs/sub/obj"))
    with pytest.raises(ValueError, match="escapes manifest root"):
        discover_shape_manifest(snap, allow_symlinks=True)

    # Chained symlink inside blobs/ rejected.
    (blobs / "chain").symlink_to("00112233")
    (snap / SHAPE_MANIFEST_FILENAME).unlink()
    (snap / SHAPE_MANIFEST_FILENAME).symlink_to(Path("../../blobs/chain"))
    with pytest.raises(ValueError, match="Chained or nested symlink"):
        discover_shape_manifest(snap, allow_symlinks=True)

    # Symlinked intermediate subdir inside snapshot rejected.
    (snap / "sub").symlink_to(Path("../../blobs"))
    (snap / SHAPE_MANIFEST_FILENAME).unlink()
    man_blob2 = blobs / "44556677"
    man_blob2.write_text(
        json.dumps({"format_version": 2, "layer_files": {"0": "sub/ff00aa11.safetensors"}}),
        encoding="utf-8",
    )
    (snap / SHAPE_MANIFEST_FILENAME).symlink_to(Path("../../blobs/44556677"))
    (blobs / "ff00aa11.safetensors").write_bytes(blob_file.read_bytes())
    with pytest.raises(ValueError, match="escapes manifest root"):
        discover_shape_manifest(snap, allow_symlinks=True)


def test_p2_rolling_cold_format_none_hot_and_ndarray_n_hot(monkeypatch: pytest.MonkeyPatch) -> None:
    import fast_shared.roofline as roofline_mod

    seen_eb: list[float] = []
    orig_fn = roofline_mod.compute_moe_slc_crossover

    def _spy(**kw: Any) -> dict[str, Any]:
        seen_eb.append(float(kw["expert_bytes"]))
        return orig_fn(**kw)

    monkeypatch.setattr(roofline_mod, "compute_moe_slc_crossover", _spy)
    expert_params = 3 * 2048 * 512

    def _m(omx: Any) -> Any:
        return SimpleNamespace(
            config=SimpleNamespace(
                num_experts=256,
                num_experts_per_tok=8,
                hidden_size=2048,
                moe_intermediate_size=512,
                omx_xort=omx,
            )
        )

    for hf in ("none", None, "", "uniform"):
        seen_eb.clear()
        _resolve_slc_b_star(_m({"cold_format": "xort3_g128", "hot_format": hf, "n_hot_per_layer": [0] * 40}), slc_mib=24)
        assert math.isclose(seen_eb[-1] * 8.0 / expert_params, 3.25, rel_tol=1e-12)

    seen_eb.clear()
    _resolve_slc_b_star(
        _m({"hot_format": "affine_q4_g64", "n_hot_per_layer": np.array([112] * 40, dtype=np.int32)}),
        slc_mib=24,
    )
    assert 4.05 <= seen_eb[-1] * 8.0 / expert_params <= 4.25


def test_p2_calibrate_corrupt_tokenizer_thread_isolation_and_real_nn_module_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fast_qwen4._checkpoint as ckpt_mod
    import fast_qwen4.packager as pkg_mod
    import fast_qwen4.tokenizer as tok_mod

    cfg = _mini_qwen4_cfg(num_layers=1, num_experts=4, top_k=2)
    src = tmp_path / "src_real"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(asdict(cfg)), encoding="utf-8")
    (src / "tiktoken.model").write_bytes(b"corrupt")
    (src / "tokenizer_config.json").write_text("{not-json", encoding="utf-8")

    # Strict validation of fp32_router and max_seq_len.
    with pytest.raises(ValueError, match="fp32_router must be a bool"):
        calibrate_qwen4_mixed_bit(src, token_sequences=[[1, 2]], fp32_router=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_seq_len must be a positive int"):
        calibrate_qwen4_mixed_bit(src, token_sequences=[[1, 2]], max_seq_len=0)

    # Empty token_sequences fails BEFORE touching Qwen4Tokenizer.
    monkeypatch.setattr(tok_mod, "Qwen4Tokenizer", lambda *a, **kw: pytest.fail("tokenizer should not be loaded"))
    with pytest.raises(ValueError, match="non-empty"):
        calibrate_qwen4_mixed_bit(src, token_sequences=[[]])
    monkeypatch.undo()

    # Real mlx.nn.Module subclass + concurrent unrelated thread calling decode_kernels.moe_route_fp32.
    class _RealMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(4, 4, bias=False)

        def route(self, x: mx.array, *, exact: bool = False) -> tuple[mx.array, mx.array]:
            idx = mx.array([[0, 1], [0, 1]], dtype=mx.int32)
            sc = mx.full((2, 2), 0.5, dtype=mx.bfloat16)
            return idx, sc

    def _fake_kernel(logits: mx.array, x: mx.array, sg: Any) -> tuple[mx.array, mx.array, mx.array]:
        return mx.array([[2, 3], [2, 3]], dtype=mx.int32), mx.full((2, 2), 0.5, dtype=mx.bfloat16), mx.zeros((2, 1), dtype=mx.bfloat16)

    monkeypatch.setattr(decode_kernels, "moe_route_fp32", _fake_kernel)
    mlp = _RealMlp()
    assert "route" not in mlp.__dict__ and "route" not in mlp.keys()

    class _Model:
        def __init__(self, boom: bool = False) -> None:
            self.layers = [SimpleNamespace(mlp=mlp)]
            self._boom = boom

        def forward_hidden(self, tok_mx: mx.array) -> mx.array:
            # Unrelated thread calls moe_route_fp32 while calibration hook is installed; must be ignored.
            bg_err: list[BaseException] = []

            def _bg() -> None:
                try:
                    decode_kernels.moe_route_fp32(tok_mx, tok_mx, None)
                except BaseException as exc:
                    bg_err.append(exc)

            t = threading.Thread(target=_bg)
            t.start()
            t.join()
            assert not bg_err
            if self._boom:
                raise RuntimeError("boom")
            self.layers[0].mlp.route(tok_mx)
            return tok_mx

        def close(self) -> None:
            pass

    monkeypatch.setattr(ckpt_mod, "load_qwen4_model", lambda *a, **kw: _Model(boom=False))
    monkeypatch.setattr(pkg_mod, "compute_expert_distortion_from_shards", lambda *a, **kw: np.ones((1, 4)))

    with pytest.warns(UserWarning, match="Failed to load Qwen4Tokenizer"):
        cal = calibrate_qwen4_mixed_bit(src, token_sequences=[[1, 2]], device="cpu")
    # Background thread's (2, 3) was ignored; only main thread's (0, 1) x 2 tokens counted.
    assert cal.traffic_counts[0].tolist() == [2.0, 2.0, 0.0, 0.0]
    assert cal.rtaq_scores is None
    assert "route" not in mlp.__dict__ and "route" not in mlp.keys()
    assert mlp.route.__func__ is _RealMlp.route
    assert decode_kernels.moe_route_fp32 is _fake_kernel

    # Also verify restoration on exception (suppress corrupt-tokenizer warning cleanly).
    monkeypatch.setattr(ckpt_mod, "load_qwen4_model", lambda *a, **kw: _Model(boom=True))
    with pytest.warns(UserWarning, match="Failed to load Qwen4Tokenizer"), pytest.raises(RuntimeError, match="boom"):
        calibrate_qwen4_mixed_bit(src, token_sequences=[[1, 2]], device="cpu")
    assert "route" not in mlp.__dict__ and "route" not in mlp.keys()
    assert mlp.route.__func__ is _RealMlp.route
    assert decode_kernels.moe_route_fp32 is _fake_kernel
