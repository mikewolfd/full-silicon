"""Pure-CPU unit tests for Wave 2A (`fs-b06y`) Concave MM Router-Aware Rushton allocator."""

from __future__ import annotations

from fractions import Fraction
import math
import sys
import warnings

import numpy as np
import pytest

from fast_shared.mixed_bit_calibrator import (
    DEFAULT_ALPHAQ_BETA,
    DEFAULT_ALPHAQ_REF,
    DEFAULT_RUSHTON_CONCAVITY_F,
    DEFAULT_RUSHTON_ETA,
    DEFAULT_RUSHTON_MM_ITERS,
    DEFAULT_RUSHTON_TOL,
    DEFAULT_TINY_N_THRESHOLD,
    PROTECTED_TRUNK_CATEGORIES,
    QWEN4_PROTECTED_FLOOR_BYTES_REF,
    allocate_joint_trunk_moe_rushton,
    build_protected_trunk_mask,
    classify_protected_trunk_tensor,
    compute_alphaq_htsr_prior,
    compute_mm_router_pullback,
    compute_router_margin_fragility,
    estimate_rushton_coupling_prior,
)


def _q8_g64_bytes(n_rows: int, n_cols: int) -> int:
    """Exact MLX affine Q8_g64 bytes: uint32 weights (1 B/w) + BF16 scales + BF16 biases."""
    assert n_cols % 64 == 0
    return n_rows * n_cols + 2 * (n_rows * (n_cols // 64) * 2)


def _q8_g128_bytes(n_rows: int, n_cols: int) -> int:
    """Exact MLX affine Q8_g128 bytes: uint32 weights (1 B/w) + BF16 scales + BF16 biases."""
    assert n_cols % 128 == 0
    return n_rows * n_cols + 2 * (n_rows * (n_cols // 128) * 2)


def _q4_g64_bytes(n_rows: int, n_cols: int) -> int:
    """Exact MLX affine Q4_g64 bytes: 0.5 B/w + BF16 scales + BF16 biases (4.5 bpw)."""
    assert n_cols % 64 == 0 and (n_rows * n_cols) % 2 == 0
    return (n_rows * n_cols) // 2 + 2 * (n_rows * (n_cols // 64) * 2)


def _build_synthetic_qwen4_header_spec() -> list[tuple[str, tuple[int, ...], int, int, float]]:
    """Return ``(name, shape, n_params, oq4e_bytes, current_bpw)`` matching Qwen4-35B-A3B oQ4e-mtp."""
    entries: list[tuple[str, tuple[int, ...], int, int, float]] = []
    full_attn_layers = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}

    for layer in range(40):
        pfx = f"language_model.model.layers.{layer}"
        # Hyper-connections (attn + mlp)
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            entries.append((f"{pfx}.{hc}.block_inject_weight.weight", (4, 8192), 4 * 8192, _q8_g64_bytes(4, 8192), 8.5))
            entries.append((f"{pfx}.{hc}.hc_norm.weight", (8192,), 8192, 8192 * 2, 16.0))
            entries.append(
                (f"{pfx}.{hc}.input_mix_weight_down.weight", (256, 8192), 256 * 8192, _q8_g64_bytes(256, 8192), 8.5)
            )
            entries.append(
                (f"{pfx}.{hc}.input_mix_weight_up.weight", (8192, 256), 8192 * 256, _q8_g64_bytes(8192, 256), 8.5)
            )

        if layer in full_attn_layers:
            for proj, nr, nc in (
                ("q_proj", 8192, 2048),
                ("k_proj", 512, 2048),
                ("v_proj", 512, 2048),
                ("o_proj", 2048, 4096),
                ("indexer.index_qk_proj", 640, 2048),
            ):
                entries.append((f"{pfx}.self_attn.{proj}.weight", (nr, nc), nr * nc, _q8_g64_bytes(nr, nc), 8.5))
            entries.append((f"{pfx}.self_attn.q_norm.weight", (256,), 256, 512, 16.0))
            entries.append((f"{pfx}.self_attn.k_norm.weight", (256,), 256, 512, 16.0))
            entries.append((f"{pfx}.self_attn.indexer.q_layernorm.weight", (128,), 128, 256, 16.0))
            entries.append((f"{pfx}.self_attn.indexer.k_layernorm.weight", (128,), 128, 256, 16.0))
        else:
            entries.append((f"{pfx}.linear_attn.A_log", (32,), 32, 64, 16.0))
            entries.append((f"{pfx}.linear_attn.dt_bias", (32,), 32, 64, 16.0))
            entries.append((f"{pfx}.linear_attn.conv1d.weight", (8192, 4, 1), 32768, 65536, 16.0))
            entries.append((f"{pfx}.linear_attn.norm.weight", (128,), 128, 256, 16.0))
            for proj, nr, nc in (
                ("in_proj_a", 32, 2048),
                ("in_proj_b", 32, 2048),
                ("in_proj_qkv", 8192, 2048),
                ("in_proj_z", 4096, 2048),
                ("out_proj", 2048, 4096),
            ):
                entries.append((f"{pfx}.linear_attn.{proj}.weight", (nr, nc), nr * nc, _q8_g64_bytes(nr, nc), 8.5))

        if layer == 1:
            entries.append((f"{pfx}.ple.key_proj.weight", (8192, 2048), 8192 * 2048, _q8_g64_bytes(8192, 2048), 8.5))
            entries.append((f"{pfx}.ple.value_proj.weight", (2048, 2048), 2048 * 2048, _q8_g64_bytes(2048, 2048), 8.5))
            entries.append((f"{pfx}.ple.conv1d.weight", (8192, 4, 1), 32768, 65536, 16.0))
            for nm in ("norm_conv", "norm_key", "norm_query"):
                entries.append((f"{pfx}.ple.{nm}.weight", (8192,), 8192, 16384, 16.0))
            # mmap PLE embedding shards (must be skipped)
            entries.append(
                (f"{pfx}.ple.ple_embedding.ngram_embedding.shards.0.weight", (78125, 256), 20_000_000, 12_500_000, 5.0)
            )

        # Router (BF16), shared expert (Q8_g128), shared expert gate (Q8_g64), routed experts (skipped)
        entries.append((f"{pfx}.mlp.gate.weight", (256, 2048), 256 * 2048, 256 * 2048 * 2, 16.0))
        for proj, nr, nc in (("down_proj", 2048, 512), ("gate_proj", 512, 2048), ("up_proj", 512, 2048)):
            entries.append((f"{pfx}.mlp.shared_expert.{proj}.weight", (nr, nc), nr * nc, _q8_g128_bytes(nr, nc), 8.25))
            entries.append((f"{pfx}.mlp.switch_mlp.{proj}.weight", (256, nr, nc), 256 * nr * nc, 150_994_944, 4.5))
        entries.append((f"{pfx}.mlp.shared_expert_gate.weight", (1, 2048), 2048, _q8_g64_bytes(1, 2048), 8.5))

    # Top-level hyper_connection_mixer, embed_tokens, lm_head, and isolated MTP namespace
    entries.append(("language_model.model.hyper_connection_mixer.hc_norm.weight", (8192,), 8192, 16384, 16.0))
    entries.append(
        (
            "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight",
            (256, 8192),
            256 * 8192,
            _q8_g64_bytes(256, 8192),
            8.5,
        )
    )
    entries.append(
        (
            "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight",
            (8192, 256),
            8192 * 256,
            _q8_g64_bytes(8192, 256),
            8.5,
        )
    )
    entries.append(("language_model.model.embed_tokens.weight", (248320, 2048), 248320 * 2048, 540_344_320, 8.5))
    entries.append(("language_model.lm_head.weight", (248320, 2048), 248320 * 2048, 413_204_480, 6.5))
    entries.append(("mtp.layers.0.mlp.gate.weight", (256, 2048), 256 * 2048, 1_048_576, 16.0))
    entries.append(("mtp.layers.0.mlp.shared_expert.down_proj.weight", (2048, 512), 1_048_576, 1_081_344, 8.25))
    entries.append(("mtp.layers.0.self_attn.q_proj.weight", (8192, 2048), 16_777_216, 17_825_792, 8.5))
    entries.append(("mtp.layers.0.linear_attn.in_proj_qkv.weight", (8192, 2048), 16_777_216, 17_825_792, 8.5))
    entries.append(("model.mtp.layers.0.mlp.experts.down_proj", (256, 2048, 512), 268_435_456, 536_870_912, 16.0))
    entries.append(("language_model.mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", (4, 8192), 32768, 34816, 8.5))
    entries.append(("model.language_model.layers.0.mlp.experts.gate_up_proj", (256, 1024, 2048), 536_870_912, 1_073_741_824, 16.0))
    return entries


def test_constants_and_qwen4_ref_table_cpu() -> None:
    """Verify frozen default constants and reference Qwen4 floor dictionary keys/sum."""
    assert DEFAULT_RUSHTON_ETA == 1.2
    assert DEFAULT_RUSHTON_CONCAVITY_F == 0.55
    assert DEFAULT_RUSHTON_MM_ITERS == 8
    assert DEFAULT_RUSHTON_TOL == 1e-4
    assert DEFAULT_TINY_N_THRESHOLD == 64
    assert DEFAULT_ALPHAQ_REF == 2.0
    assert DEFAULT_ALPHAQ_BETA == 0.5
    assert PROTECTED_TRUNK_CATEGORIES == ("router", "shared_expert", "qsa", "ple_proj", "tiny_n", "l0_gdn", "mhc")
    assert set(QWEN4_PROTECTED_FLOOR_BYTES_REF.keys()) == set(PROTECTED_TRUNK_CATEGORIES)
    assert all(type(v) is int and v > 0 for v in QWEN4_PROTECTED_FLOOR_BYTES_REF.values())
    assert QWEN4_PROTECTED_FLOOR_BYTES_REF["mhc"] == 356_515_840
    ref_total = sum(QWEN4_PROTECTED_FLOOR_BYTES_REF.values())
    assert ref_total == 896_980_352  # 540,464,512 B legacy 6-cat + 356,515,840 B (160 per-layer mHC, fs-sv1g)
    assert abs((ref_total - QWEN4_PROTECTED_FLOOR_BYTES_REF["mhc"]) - 540_700_000) < 300_000


def test_classify_protected_trunk_tensor_categories_and_skips_cpu() -> None:
    """Check all 6 categories, prefix canonicalization, precedence, skips, and MTP isolation."""
    assert classify_protected_trunk_tensor("model.language_model.layers.2.mlp.gate.weight") == "router"
    assert classify_protected_trunk_tensor("language_model.model.layers.2.mlp.router.weight") == "router"
    assert classify_protected_trunk_tensor("model.layers.2.router.proj.weight") == "router"
    assert classify_protected_trunk_tensor("router.proj.weight") == "router"
    assert classify_protected_trunk_tensor("layers.2.mlp.router_weight") == "router"
    assert classify_protected_trunk_tensor("layers.2.mlp.gate_proj.weight") is None
    assert classify_protected_trunk_tensor("layers.2.mlp.gate_up_proj.weight") is None
    assert classify_protected_trunk_tensor("layers.2.mlp.gate_up.weight") is None

    assert classify_protected_trunk_tensor("layers.5.mlp.shared_expert.down_proj.weight") == "shared_expert"
    assert classify_protected_trunk_tensor("layers.5.mlp.shared_experts.gate_proj.weight") == "shared_expert"
    assert classify_protected_trunk_tensor("layers.5.mlp.shared_expert_gate.weight") == "tiny_n"

    for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"):
        assert classify_protected_trunk_tensor(f"layers.3.self_attn.{proj}.weight") == "qsa"

    assert classify_protected_trunk_tensor("layers.1.ple.key_proj.weight") == "ple_proj"
    assert classify_protected_trunk_tensor("layers.1.ple.value_proj.weight") == "ple_proj"
    assert classify_protected_trunk_tensor("layers.1.ple.ple_embedding.weight") is None

    assert classify_protected_trunk_tensor("layers.9.attn_hyper_connection.block_inject_weight.weight") == "tiny_n"
    assert classify_protected_trunk_tensor("layers.9.linear_attn.in_proj_a.weight") == "tiny_n"
    assert classify_protected_trunk_tensor("layers.9.linear_attn.in_proj_b.weight") == "tiny_n"
    assert classify_protected_trunk_tensor("layers.9.linear_attn.in_proj_alpha.weight") is None
    assert classify_protected_trunk_tensor("layers.9.custom_proj.weight", shape=(64, 2048)) == "tiny_n"
    assert classify_protected_trunk_tensor("layers.9.custom_proj.weight", shape=(65, 2048)) is None
    assert classify_protected_trunk_tensor("layers.9.custom_proj.weight", shape=(4, 32, 2048)) == "tiny_n"
    assert classify_protected_trunk_tensor("layers.9.linear_attn.conv1d.weight", shape=(8192, 4, 1)) is None

    # Precedence: tiny_n before l0_gdn on layer 0 in_proj_a/b; l0_gdn toggleable
    assert classify_protected_trunk_tensor("layers.0.linear_attn.in_proj_a.weight") == "tiny_n"
    assert classify_protected_trunk_tensor("layers.0.linear_attn.in_proj_qkv.weight") == "l0_gdn"
    assert classify_protected_trunk_tensor("layers.0.gdn.out_proj.weight") == "l0_gdn"
    assert classify_protected_trunk_tensor("layers.0.linear_attn.in_proj_qkv.weight", l0_gdn_pin=False) is None
    assert classify_protected_trunk_tensor("layers.1.linear_attn.in_proj_qkv.weight") is None

    # Mandatory skips (including mtp.layers.0 under any prefix and BF16 fused experts)
    for skipped in (
        "layers.0.mlp.switch_mlp.gate_proj.weight",
        "layers.0.mlp.experts.down_proj",
        "layers.0.mlp.experts.0.gate_proj.weight",
        "layers.0.experts.gate_up_proj",
        "language_model.model.embed_tokens.weight",
        "language_model.lm_head.weight",
        "layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
        "mtp.layers.0.mlp.gate.weight",
        "mtp.layers.0.linear_attn.in_proj_qkv.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        "model.mtp.layers.0.mlp.gate.weight",
        "language_model.mtp.layers.0.linear_attn.in_proj_qkv.weight",
        "",
    ):
        assert classify_protected_trunk_tensor(skipped, shape=(4, 2048)) is None

    # Input type guards
    with pytest.raises(TypeError):
        classify_protected_trunk_tensor(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        classify_protected_trunk_tensor("layers.0.mlp.gate.weight", tiny_n_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        classify_protected_trunk_tensor("layers.0.mlp.gate.weight", l0_gdn_pin=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        classify_protected_trunk_tensor("layers.0.mlp.gate.weight", shape="64")  # type: ignore[arg-type]


def test_qwen4_synthetic_header_floor_and_protected_4p5b_trunk_cpu() -> None:
    """Synthetic Qwen4-35B-A3B header test: ~0.897 GB floor (incl. 160 mHC) and ~1.450 GB at 4.5 bpw."""
    spec = _build_synthetic_qwen4_header_spec()
    names = [row[0] for row in spec]
    shapes = [row[1] for row in spec]
    mask, cats = build_protected_trunk_mask(names, shapes=shapes)
    assert mask.shape == (len(spec),)

    cat_bytes: dict[str, int] = {c: 0 for c in PROTECTED_TRUNK_CATEGORIES}
    for cat, nm_list in cats.items():
        by_name = {row[0]: row[3] for row in spec}
        cat_bytes[cat] = sum(by_name[nm] for nm in nm_list)

    # Exact match to QWEN4_PROTECTED_FLOOR_BYTES_REF (incl. 160 per-layer mHC stems, fs-sv1g Part A)
    assert cat_bytes == QWEN4_PROTECTED_FLOOR_BYTES_REF
    pinned_total = sum(cat_bytes.values())
    assert pinned_total == 896_980_352
    assert 0.896e9 <= pinned_total <= 0.898e9
    assert len(cats["mhc"]) == 160
    assert all("mtp." not in nm for nm_list in cats.values() for nm in nm_list)

    # Build allocator trunk_blocks for all non-skipped text trunk tensors (excluding embed/head/experts/mtp/ple_emb)
    skip_tokens = ("ple_embedding", "switch_mlp", "mlp.experts", "embed_tokens", "lm_head", "mtp.")
    trunk_blocks = []
    unpinned_q8_bytes = 0
    unpinned_bf16_bytes = 0
    unprotected_4p5_total = 0
    for nm, shp, n_params, oq4_b, cur_bpw in spec:
        if any(tok in nm for tok in skip_tokens):
            continue
        layer = 0
        if ".layers." in nm:
            layer = int(nm.split(".layers.", 1)[1].split(".", 1)[0])
        is_1d_or_conv = len(shp) != 2
        if is_1d_or_conv:
            # 1D norms & 3D conv1d stay at BF16; pin non-categorized ones explicitly so allocator matches real pack
            unprotected_4p5_total += oq4_b
            if classify_protected_trunk_tensor(nm, shape=shp) is None:
                unpinned_bf16_bytes += oq4_b
            trunk_blocks.append(
                {
                    "name": nm,
                    "layer": layer,
                    "n_params": n_params,
                    "lambda_base": 1.0,
                    "current_bpw": 16.0,
                    "shape": shp,
                    "pinned": True,
                    "pinned_bpw": 16.0,
                    "bytes_by_bpw": {16.0: oq4_b},
                }
            )
            continue

        b_4p5 = _q4_g64_bytes(shp[0], shp[1])
        cat = classify_protected_trunk_tensor(nm, shape=shp)
        if cat == "router":
            unprotected_4p5_total += oq4_b
        else:
            unprotected_4p5_total += b_4p5
        if cat is None:
            unpinned_q8_bytes += oq4_b
        trunk_blocks.append(
            {
                "name": nm,
                "layer": layer,
                "n_params": n_params,
                "lambda_base": 1.0,
                "current_bpw": cur_bpw,
                "shape": shp,
                "bytes_by_bpw": {cur_bpw: oq4_b, 4.5: b_4p5},
            }
        )

    assert unpinned_q8_bytes == 1_038_352_384  # 29 GDN layers + 2 final hyper_connection_mixer stems
    assert unpinned_bf16_bytes == 3_254_144

    # Tightest feasible budget forcing every unpinned 2D block down to 4.5 bpw
    compressed_unpinned = sum(_q4_g64_bytes(shp[0], shp[1]) for nm, shp, *_ in spec if len(shp) == 2 and not any(t in nm for t in skip_tokens) and classify_protected_trunk_tensor(nm, shape=shp) is None)
    tight_budget = pinned_total + unpinned_bf16_bytes + compressed_unpinned
    res = allocate_joint_trunk_moe_rushton(
        trunk_blocks,
        uma_budget_bytes=tight_budget,
        trunk_options_bpw=(4.5, 8.5),
        r_min_trunk=4.5,
        r_max_trunk=8.5,
        dense_collinearity_warn=False,
    )
    assert res["total_bytes"] == tight_budget == 1_449_950_464  # +167,772,160 B vs mhc_pin=False (1,282,178,304 B)
    assert 1.448e9 <= res["total_bytes"] <= 1.453e9
    assert res["total_bytes"] - unprotected_4p5_total > 395_000_000

    # Verify shared_expert, QSA q/k/v/o/index_qk_proj, routers, and 160 per-layer mHC are NEVER downgraded
    for nm in res["pinned_categories"]["shared_expert"]:
        assert res["trunk_bpw"][nm] == 8.25
    for nm in res["pinned_categories"]["qsa"]:
        assert res["trunk_bpw"][nm] == 8.5
    for nm in res["pinned_categories"]["router"]:
        assert res["trunk_bpw"][nm] == 16.0
    for nm in res["pinned_categories"]["mhc"]:
        assert res["trunk_bpw"][nm] == 8.5
    assert len(res["pinned_categories"]["shared_expert"]) == 40 * 3
    assert len(res["pinned_categories"]["qsa"]) == 10 * 5
    assert len(res["pinned_categories"]["mhc"]) == 40 * 4

    # Explicit opt-out (mhc_pin=False) recovers the legacy 6-category 1,282,178,304 B floor
    res_legacy = allocate_joint_trunk_moe_rushton(
        trunk_blocks,
        uma_budget_bytes=1_282_178_304,
        trunk_options_bpw=(4.5, 8.5),
        r_min_trunk=4.5,
        r_max_trunk=8.5,
        dense_collinearity_warn=False,
        mhc_pin=False,
    )
    assert res_legacy["total_bytes"] == 1_282_178_304
    assert res_legacy["pinned_categories"]["mhc"] == []

    # One byte below the floor must fail closed
    with pytest.raises(ValueError, match="Infeasible uma_budget_bytes"):
        allocate_joint_trunk_moe_rushton(
            trunk_blocks,
            uma_budget_bytes=tight_budget - 1,
            trunk_options_bpw=(4.5, 8.5),
            r_min_trunk=4.5,
            r_max_trunk=8.5,
            dense_collinearity_warn=False,
        )


def test_mm_router_pullback_matches_lean_and_inverts_depth_cpu() -> None:
    """Verify exact Lean parity at f=1.0, strict monotonicity, and RA-R2 vs AddR2 inversion."""
    w_rat = [Fraction(3, 10), Fraction(1, 2), Fraction(7, 10), Fraction(11, 10), Fraction(13, 10), Fraction(2, 1)]
    c_rat = [Fraction(5, 1), Fraction(1, 4), Fraction(3, 4), Fraction(2, 5), Fraction(9, 10), Fraction(6, 5)]
    eta_rat = Fraction(6, 5)
    w_np = np.array([float(x) for x in w_rat], dtype=np.float64)
    c_np = np.array([float(x) for x in c_rat], dtype=np.float64)
    d_np = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05], dtype=np.float64)

    eff, pb = compute_mm_router_pullback(w_np, c_np, d_np, eta=float(eta_rat), concavity_f=1.0)
    # Exact Lean HeteroCascadeDefs.lean:64-70 reference
    for idx in range(len(w_rat)):
        downstream = sum((c_rat[j] for j in range(idx + 1, len(w_rat))), Fraction(0))
        expected_eff = float(w_rat[idx] + eta_rat * downstream)
        expected_pb = float(eta_rat * downstream)
        assert abs(eff[idx] - expected_eff) < 1e-14
        assert abs(pb[idx] - expected_pb) < 1e-14
    assert pb[-1] == 0.0
    assert all(pb[i] > pb[i + 1] for i in range(len(pb) - 1))

    # Concave f=0.55 preserves strict monotonicity and zero terminal pullback (even with d_prev=0 at L0)
    eff_c, pb_c = compute_mm_router_pullback(w_np, c_np, d_np, eta=1.2, concavity_f=0.55)
    assert pb_c[-1] == 0.0
    assert all(pb_c[i] > pb_c[i + 1] for i in range(len(pb_c) - 1))
    assert np.all(eff_c >= w_np)

    # Empty & length-1 edge cases
    e0, p0 = compute_mm_router_pullback(np.array([]), np.array([]), np.array([]))
    assert e0.size == 0 and p0.size == 0
    e1, p1 = compute_mm_router_pullback(np.array([2.5]), np.array([9.0]), np.array([0.1]))
    assert e1.tolist() == [2.5] and p1.tolist() == [0.0]

    # Invalid arguments
    with pytest.raises(ValueError):
        compute_mm_router_pullback(w_np, c_np, d_np, eta=-0.1)
    with pytest.raises(ValueError):
        compute_mm_router_pullback(w_np, c_np, d_np, concavity_f=0.0)
    with pytest.raises(ValueError):
        compute_mm_router_pullback(w_np, c_np, d_np, concavity_f=1.1)
    with pytest.raises(ValueError):
        compute_mm_router_pullback(w_np, c_np[:-1], d_np)

    # AddR2 (router_aware=False) reproduces naive inversion; RA-R2 (router_aware=True) gives Early > Late
    n_layers = 8
    blocks = [
        {
            "name": f"layers.{l + 1}.linear_attn.in_proj_qkv.weight",
            "layer": l,
            "n_params": 1_000_000,
            "lambda_base": 1.0 + 0.5 * l,  # late-heavy isolated sensitivity -> naive AddR2 inverts
            "current_bpw": 8.0,
        }
        for l in range(n_layers)
    ]
    coupling = np.ones((n_layers,), dtype=np.float64)
    # Budget for average 5.0 bpw across 8 blocks of 1M params = 5,000,000 B (4 of 8 upgraded 4 -> 6)
    budget = 5_000_000
    add_r2 = allocate_joint_trunk_moe_rushton(
        blocks,
        moe_coupling=coupling,
        router_aware=False,
        uma_budget_bytes=budget,
        trunk_options_bpw=(4.0, 6.0, 8.0),
        r_min_trunk=4.0,
        r_max_trunk=8.0,
        dense_collinearity_warn=False,
    )
    ra_r2 = allocate_joint_trunk_moe_rushton(
        blocks,
        moe_coupling=coupling,
        router_aware=True,
        eta=1.2,
        concavity_f=0.55,
        uma_budget_bytes=budget,
        trunk_options_bpw=(4.0, 6.0, 8.0),
        r_min_trunk=4.0,
        r_max_trunk=8.0,
        dense_collinearity_warn=False,
    )
    assert add_r2["mm_iters_run"] == 1
    assert add_r2["early_gt_late_bpw_delta"] < 0.0
    assert ra_r2["early_gt_late_bpw_delta"] > 0.0
    assert ra_r2["mm_converged"] is True
    assert ra_r2["router_pullback"][-1] == 0.0
    assert all(ra_r2["router_pullback"][i] > ra_r2["router_pullback"][i + 1] for i in range(n_layers - 1))


def test_dense_collinearity_and_moe_batch_transfer_cpu() -> None:
    """Verify dense collinearity (speedup == 1.0) and B=1->16 zero-regression speedup on sparse MoE."""
    dense_blocks = [
        {"name": f"layers.{l + 1}.linear_attn.out_proj.weight", "layer": l, "n_params": 2_000_000, "lambda_base": 1.0 + l}
        for l in range(4)
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dense_res = allocate_joint_trunk_moe_rushton(
            dense_blocks,
            uma_budget_bytes=6_000_000,
            lambda_t=0.05,
            chip_name="Apple M5",
        )
    assert dense_res["is_dense_collinear"] is True
    assert any("dense collinearity" in str(w.message).lower() for w in caught)
    assert dense_res["moe_allocation"] is None
    assert dense_res["moe_bytes"] == 0
    assert dense_res["total_hot_slots"] == 0
    for b_sz in (1, 2, 4, 8, 16):
        assert dense_res["est_speedup_vs_q8_trunk_by_b"][b_sz] == 1.0
        assert dense_res["active_bytes_by_b"][b_sz] == float(dense_res["total_bytes"])

    # Sparse MoE: B=1 -> B=16 zero-regression transfer when lambda_t > 0
    rng = np.random.default_rng(42)
    n_layers, n_exp = 8, 128
    ranks = np.arange(1, n_exp + 1, dtype=np.float64)
    zipf = ranks ** (-0.8)
    zipf = 4.0 * zipf / zipf.sum()  # top-4 per-token probabilities, max << 1
    assert float(zipf.max()) < 0.8
    pi = np.tile(zipf[None, :], (n_layers, 1))
    kl_moe = np.full((n_layers,), 2.0, dtype=np.float64)
    exp_d = rng.uniform(0.8, 1.2, size=(n_layers, n_exp))
    exp_params = 2_000_000
    hot_bpw, cold_bpw = 3.25, 2.25
    cold_total = n_layers * n_exp * int(math.ceil(exp_params * cold_bpw / 8.0))
    delta_slot = int(math.ceil(exp_params * hot_bpw / 8.0)) - int(math.ceil(exp_params * cold_bpw / 8.0))

    moe_trunk = [
        {"name": f"layers.{l + 1}.linear_attn.in_proj_qkv.weight", "layer": l, "n_params": 8_000_000, "lambda_base": 0.5}
        for l in range(n_layers)
    ]
    q8_trunk = n_layers * 8_000_000
    # Budget fits full Q8 trunk + 50 hot slots (plenty of room for trunk->MoE trade)
    budget = q8_trunk + cold_total + 50 * delta_slot

    # Choose lambda_t strong enough to downgrade trunk (p=1) while preserving sparse MoE hot upgrades
    res_moe = allocate_joint_trunk_moe_rushton(
        moe_trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=kl_moe,
        expert_distortion=exp_d,
        expert_params=exp_params,
        expert_hot_bpw=hot_bpw,
        expert_cold_bpw=cold_bpw,
        router_aware=False,
        uma_budget_bytes=budget,
        batch_size=1,
        lambda_t=0.05,
        chip_name="Apple M5",
        trunk_options_bpw=(4.0, 4.5, 6.0, 8.0),
    )
    assert res_moe["is_dense_collinear"] is False
    assert res_moe["trunk_bytes"] < q8_trunk
    assert res_moe["total_hot_slots"] > 50
    for b_sz in (1, 2, 4, 8, 16):
        assert res_moe["est_speedup_vs_q8_trunk_by_b"][b_sz] > 1.0
    # Speedup is highest at B=1 and declines gracefully as active MoE fraction grows
    assert res_moe["est_speedup_vs_q8_trunk_by_b"][1] > res_moe["est_speedup_vs_q8_trunk_by_b"][16]

    # Verify M4 Pro (>200 GB/s nominal -> 0.85 hot_bw_scale) vs M5 (<=180 -> 1.0) via lazy hw_check
    res_m4p = allocate_joint_trunk_moe_rushton(
        moe_trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=kl_moe,
        expert_distortion=exp_d,
        expert_params=exp_params,
        router_aware=False,
        uma_budget_bytes=budget,
        lambda_t=0.0,
        chip_name="M4 Pro",
        trunk_options_bpw=(4.0, 8.0),
    )
    assert res_m4p["est_latency_ms_by_b"][1] < res_moe["est_latency_ms_by_b"][1]
    res_m4p_no_pen = allocate_joint_trunk_moe_rushton(
        moe_trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=kl_moe,
        expert_distortion=exp_d,
        expert_params=exp_params,
        expert_hot_bw_scale=1.0,
        router_aware=False,
        uma_budget_bytes=budget,
        lambda_t=0.0,
        chip_name="Apple M4 Pro",
        trunk_options_bpw=(4.0, 8.0),
    )
    assert res_m4p["est_latency_ms_by_b"][1] > res_m4p_no_pen["est_latency_ms_by_b"][1]


def test_storage_active_lambda_t_crit_rtaq_buckets_and_wave0b_guard_cpu() -> None:
    """Verify lambda_t_crit transition, RTAQ/force_full_layers, integer bucket fits, and Wave 0B guard."""
    blocks = [
        {"name": f"layers.{l + 1}.linear_attn.in_proj_z.weight", "layer": l, "n_params": 4_000_000, "lambda_base": 1.0}
        for l in range(4)
    ]
    # Min = 8 MB, Max = 16 MB; cap = 12 MB
    cap = 12_000_000
    r0 = allocate_joint_trunk_moe_rushton(
        blocks,
        router_aware=False,
        uma_budget_bytes=cap,
        lambda_t=0.0,
        dram_bw_gbs=123.4,
        dense_collinearity_warn=False,
    )
    lt_crit = r0["lambda_t_crit"]
    assert lt_crit > 0.0 and math.isfinite(lt_crit)
    assert r0["storage_active"] is True and r0["mu_star"] > 0.0

    r_lo = allocate_joint_trunk_moe_rushton(
        blocks,
        router_aware=False,
        uma_budget_bytes=cap,
        lambda_t=0.5 * lt_crit,
        dram_bw_gbs=123.4,
        dense_collinearity_warn=False,
    )
    r_hi = allocate_joint_trunk_moe_rushton(
        blocks,
        router_aware=False,
        uma_budget_bytes=cap,
        lambda_t=2.0 * lt_crit,
        dram_bw_gbs=123.4,
        dense_collinearity_warn=False,
    )
    assert r_lo["storage_active"] is True and r_lo["mu_star"] > 0.0
    assert r_lo["mu_star"] < r0["mu_star"]
    assert r_hi["storage_active"] is False and r_hi["mu_star"] == 0.0
    assert r_hi["slack_bytes"] >= 0

    # Strict lambda_t typing (reject "auto")
    with pytest.raises(TypeError):
        allocate_joint_trunk_moe_rushton(blocks, lambda_t="auto", dense_collinearity_warn=False)  # type: ignore[arg-type]

    # Exact integer-byte 5-bucket boundary (16 GB @ 78% = 12,480,000,000 B)
    cap_16_78 = (16 * 1_000_000_000 * 78) // 100
    exact_blk = [
        {
            "name": "layers.1.linear_attn.in_proj_qkv.weight",
            "layer": 0,
            "n_params": cap_16_78,
            "lambda_base": 1.0,
            "bytes_by_bpw": {8.0: cap_16_78},
        }
    ]
    res_eq = allocate_joint_trunk_moe_rushton(
        exact_blk, trunk_options_bpw=(8.0,), r_min_trunk=8.0, r_max_trunk=8.0, dense_collinearity_warn=False
    )
    assert res_eq["bucket_fits"]["8GB"]["80%"] is False
    assert res_eq["bucket_fits"]["16GB"]["78%"] is True
    assert res_eq["bucket_fits"]["16GB"]["80%"] is True
    assert res_eq["bucket_fits"]["24GB"]["78%"] is True

    exact_blk[0]["bytes_by_bpw"] = {8.0: cap_16_78 + 1}
    res_over = allocate_joint_trunk_moe_rushton(
        exact_blk, trunk_options_bpw=(8.0,), r_min_trunk=8.0, r_max_trunk=8.0, dense_collinearity_warn=False
    )
    assert res_over["bucket_fits"]["16GB"]["78%"] is False
    assert res_over["bucket_fits"]["16GB"]["80%"] is True

    # RTAQ reserve mask, force_full_layers, alphaq_prior, and Wave 0B oQ4e -> xort2 guard
    pi = np.full((3, 8), 0.1, dtype=np.float64)
    kl_m = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    exp_d = np.ones((3, 8), dtype=np.float64)
    rtaq = np.zeros((3, 8), dtype=bool)
    rtaq[2, 7] = True
    aq = np.ones((3, 8), dtype=np.float64)
    aq[1, 3] = 50.0  # force expert (1, 3) to win the single free hot slot
    min_moe = 3 * 8 * 2250 + 9 * 1000  # 8 pinned in layer 0 + 1 RTAQ in layer 2
    tiny_trunk = [{"name": "layers.1.linear_attn.out_proj.weight", "layer": 0, "n_params": 1000, "lambda_base": 0.0}]
    res_rtaq = allocate_joint_trunk_moe_rushton(
        tiny_trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=8000,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        force_full_layers=(0,),
        rtaq_reserve_mask=rtaq,
        alphaq_prior=aq,
        uma_budget_bytes=500 + min_moe + 1000,  # exactly 1 extra hot slot
        trunk_options_bpw=(4.0,),
        r_min_trunk=4.0,
        r_max_trunk=4.0,
        expert_source_format="bf16",
    )
    assert res_rtaq["total_hot_slots"] == 10
    hm = res_rtaq["moe_allocation"]["hot_mask"]
    assert bool(np.all(hm[0, :]))
    assert bool(hm[2, 7]) is True
    assert bool(hm[1, 3]) is True

    # Wave 0B guard rejects quantized oQ4e -> xort2 (2.25 bpw) when cold experts > 0
    with pytest.raises(ValueError, match="Wave 0B guard"):
        allocate_joint_trunk_moe_rushton(
            tiny_trunk,
            pi_counts_or_probs=pi,
            kl_frozen_moe=kl_m,
            expert_distortion=exp_d,
            expert_params=8000,
            expert_hot_bpw=4.5,
            expert_cold_bpw=2.25,
            uma_budget_bytes=500 + 3 * 8 * 2250,
            trunk_options_bpw=(4.0,),
            r_min_trunk=4.0,
            r_max_trunk=4.0,
            expert_source_format="oQ4e",
        )
    # Explicit ablation opt-in succeeds
    res_abl = allocate_joint_trunk_moe_rushton(
        tiny_trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=8000,
        expert_hot_bpw=4.5,
        expert_cold_bpw=2.25,
        uma_budget_bytes=500 + 3 * 8 * 2250,
        trunk_options_bpw=(4.0,),
        r_min_trunk=4.0,
        r_max_trunk=4.0,
        expert_source_format="oQ4e",
        allow_lossy_cold_repack=True,
    )
    assert res_abl["total_hot_slots"] == 0


def test_alphaq_htsr_prior_heavy_vs_gaussian_and_fallbacks_cpu() -> None:
    """Verify pure-NumPy AlphaQ HT-SR prior: alpha_heavy < alpha_gauss, w_heavy > w_gauss, safe fallbacks."""
    rng = np.random.default_rng(1234)
    w_gauss = rng.normal(0.0, 1.0, size=(128, 128))
    w_heavy = rng.standard_t(df=1.8, size=(128, 128))
    w_small = rng.normal(0.0, 1.0, size=(6, 6))
    w_zero = np.zeros((32, 32), dtype=np.float64)
    w_ident = np.eye(32, dtype=np.float64)
    w_rank2 = rng.normal(0.0, 1.0, size=(64, 2)) @ rng.normal(0.0, 1.0, size=(2, 64))

    res = compute_alphaq_htsr_prior([w_heavy, w_gauss, w_small, w_zero, w_ident, w_rank2])
    assert "scipy" not in sys.modules
    assert res["fallback_mask"].tolist() == [False, False, True, True, True, True]
    assert res["alphas"][0] < res["alphas"][1]
    assert res["prior_weights"][0] > res["prior_weights"][1]
    assert np.all((res["prior_weights"][:2] >= 0.5) & (res["prior_weights"][:2] <= 2.0))
    assert np.all(res["alphas"][2:] == DEFAULT_ALPHAQ_REF)
    assert np.all(res["prior_weights"][2:] == 1.0)
    assert np.all(np.isfinite(res["alphas"]))
    assert np.all(np.isfinite(res["ks_stats"]))

    # Scale invariance on extreme matrix scale + direct eigenvalue mode
    u = (np.arange(1, 101, dtype=np.float64) - 0.5) / 100.0
    eigs_pareto = (1.0 - u) ** (-1.0 / (2.5 - 1.0))  # exact alpha = 2.5
    res_e = compute_alphaq_htsr_prior([eigs_pareto, eigs_pareto * 1e-10], is_eigenvalues=True)
    assert math.isclose(res_e["alphas"][0], res_e["alphas"][1], rel_tol=1e-10)
    assert abs(res_e["alphas"][0] - 2.5) < 0.25

    # Empty input & NaN guard
    empty = compute_alphaq_htsr_prior([])
    assert empty["alphas"].size == 0 and empty["fallback_mask"].dtype == np.bool_
    with pytest.raises(ValueError, match="finite"):
        compute_alphaq_htsr_prior([np.array([[1.0, np.nan], [0.0, 1.0]])])


def test_router_margin_fragility_and_coupling_prior_estimator_cpu() -> None:
    """Verify exact router-margin fragility formula, monotonicity, and coupling prior estimator."""
    # Exact 2D check: ties -> margin 0 -> Phi(0) = 0.5 per pair
    ties = np.ones((5, 6), dtype=np.float64)
    val_tie = compute_router_margin_fragility(ties, top_k=2, noise_std=1.0)
    assert isinstance(val_tie, float)
    assert math.isclose(val_tie, 2 * 4 * 0.5, rel_tol=1e-14)

    # Strict monotone decrease as margin widens
    z_narrow = np.array([[1.0, 0.9, 0.8, 0.7], [2.0, 1.8, 1.6, 1.4]], dtype=np.float64)
    z_wide = z_narrow * 4.0
    f_narrow = compute_router_margin_fragility(z_narrow, top_k=2, noise_std=0.5)
    f_wide = compute_router_margin_fragility(z_wide, top_k=2, noise_std=0.5)
    assert 0.0 < f_wide < f_narrow < 2 * 2 * 0.5

    # 3D (L, T, E) returns (L,) float64 and matches manual erfc
    z3 = np.stack([z_narrow, z_wide], axis=0)
    f3 = compute_router_margin_fragility(z3, top_k=2, noise_std=np.array([0.5, 0.5]))
    assert isinstance(f3, np.ndarray) and f3.shape == (2,) and f3.dtype == np.float64
    assert np.allclose(f3, [f_narrow, f_wide], rtol=1e-14, atol=1e-15)

    # runner_up_cap + invalid top_k / noise_std
    f_cap1 = compute_router_margin_fragility(z_narrow, top_k=2, noise_std=0.5, runner_up_cap=1)
    assert 0.0 < f_cap1 < f_narrow
    with pytest.raises(ValueError):
        compute_router_margin_fragility(z_narrow, top_k=0)
    with pytest.raises(ValueError):
        compute_router_margin_fragility(z_narrow, top_k=4)
    with pytest.raises(ValueError):
        compute_router_margin_fragility(z_narrow, top_k=2, noise_std=0.0)
    with pytest.raises(TypeError):
        compute_router_margin_fragility(z_narrow, top_k=True)  # type: ignore[arg-type]

    # Coupling prior estimator: exact recovery + nominal fallback
    rng = np.random.default_rng(99)
    d_mat = rng.uniform(0.01, 0.2, size=(10, 6))
    c_vec = rng.uniform(0.5, 1.5, size=(6,))
    d_prev = np.concatenate([np.zeros((10, 1)), np.cumsum(d_mat[:, :-1], axis=1)], axis=1)
    kl_frozen = rng.uniform(0.5, 1.0, size=(10,))
    kl_free = kl_frozen + 1.8 * np.sum(c_vec[None, :] * (d_prev ** 0.35), axis=1)
    fit = estimate_rushton_coupling_prior(d_mat, kl_free, kl_frozen, c_vec)
    assert fit["used_nominal"] is False
    assert fit["eta"] == 1.8
    assert fit["f"] == 0.35
    assert math.isclose(fit["r2"], 1.0, rel_tol=1e-12)

    # Fallback on < 2 obs and kl_free <= kl_frozen
    fb1 = estimate_rushton_coupling_prior(d_mat[:1], kl_free[:1], kl_frozen[:1], c_vec)
    assert fb1 == {"eta": DEFAULT_RUSHTON_ETA, "f": DEFAULT_RUSHTON_CONCAVITY_F, "r2": 0.0, "used_nominal": True}
    fb2 = estimate_rushton_coupling_prior(d_mat, kl_frozen - 0.01, kl_frozen, c_vec)
    assert fb2["used_nominal"] is True and fb2["eta"] == DEFAULT_RUSHTON_ETA


def test_edge_cases_and_validation_guards_cpu() -> None:
    """Cover extra_pinned, count pi normalization, custom distortions, extreme scales, and invalid inputs."""
    mask, cats = build_protected_trunk_mask(
        ["layers.1.linear_attn.out_proj.weight", "layers.3.self_attn.q_proj.weight"],
        extra_pinned=["layers.1.linear_attn.out_proj.weight", "layers.3.self_attn.q_proj.weight"],
    )
    assert mask.tolist() == [True, True]
    assert cats["qsa"] == ["layers.3.self_attn.q_proj.weight"]
    assert cats["extra"] == ["layers.1.linear_attn.out_proj.weight"]

    with pytest.raises(ValueError, match="shapes length"):
        build_protected_trunk_mask(["a", "b"], shapes=[(4, 4)])

    # Raw count pi (max > 1.0), unvisited count preserved at lambda_t > 0, unconstrained budget
    pi_counts = np.array([[0.0, 10.0, 90.0, 100.0], [5.0, 5.0, 0.0, 40.0]], dtype=np.float64)
    kl_m = np.array([2.0, 3.0], dtype=np.float64)
    exp_d = np.ones((2, 4), dtype=np.float64)
    rtaq = np.zeros((2, 4), dtype=bool)
    rtaq[0, 0] = True
    blk = [
        {
            "name": "layers.1.linear_attn.out_proj.weight",
            "layer": 0,
            "n_params": 8000,
            "lambda_base": 1.0,
            "distortions": {4.0: 0.1, 8.0: 0.01},
        }
    ]
    res_unb = allocate_joint_trunk_moe_rushton(
        blk,
        pi_counts_or_probs=pi_counts,
        kl_frozen_moe=kl_m,
        expert_distortion=exp_d,
        expert_params=8000,
        rtaq_reserve_mask=rtaq,
        uma_budget_bytes=10_000_000,
        lambda_t=1e-6,
        concavity_f=1.0,
    )
    assert res_unb["storage_active"] is False
    assert res_unb["lambda_t_crit"] == 0.0
    assert res_unb["mu_star"] == 0.0
    assert res_unb["mm_converged"] is True
    assert res_unb["mm_iters_run"] == 1
    assert res_unb["moe_allocation"]["unvisited_count"] == 2
    assert bool(res_unb["moe_allocation"]["hot_mask"][0, 0]) is True

    # Invalid allocator inputs fail closed
    with pytest.raises(ValueError, match="Duplicate"):
        allocate_joint_trunk_moe_rushton([blk[0], blk[0]], dense_collinearity_warn=False)
    with pytest.raises(ValueError, match="Unknown chip_name"):
        allocate_joint_trunk_moe_rushton(blk, chip_name="Apple M99", dense_collinearity_warn=False)
    with pytest.raises(ValueError, match="missing required key"):
        allocate_joint_trunk_moe_rushton([{"name": "x"}], dense_collinearity_warn=False)
    with pytest.raises(ValueError, match="Unsupported expert_source_format"):
        allocate_joint_trunk_moe_rushton(blk, expert_source_format="bogus", dense_collinearity_warn=False)

    # Router margin fragility: per-expert & pairwise noise_std and E > 256 cap
    z2 = np.array([[2.0, 1.0, 0.0, -1.0]], dtype=np.float64)
    sig_e = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    f_pe = compute_router_margin_fragility(z2, top_k=1, noise_std=sig_e)
    f_sc = compute_router_margin_fragility(z2, top_k=1, noise_std=math.sqrt(0.5))
    assert math.isclose(f_pe, f_sc, rel_tol=1e-13)
    sig_mat = np.full((4, 4), math.sqrt(0.5), dtype=np.float64)
    assert math.isclose(compute_router_margin_fragility(z2, top_k=1, noise_std=sig_mat), f_sc, rel_tol=1e-13)
    z_big = np.zeros((2, 300), dtype=np.float64)
    assert math.isclose(compute_router_margin_fragility(z_big, top_k=2), 2 * 32 * 0.5, rel_tol=1e-13)

    # AlphaQ extreme matrix scale (1e200) does not overflow SVD
    rng = np.random.default_rng(7)
    w_huge = rng.standard_t(df=2.0, size=(64, 64)) * 1e200
    res_h = compute_alphaq_htsr_prior([w_huge])
    assert bool(res_h["fallback_mask"][0]) is False
    assert math.isfinite(float(res_h["alphas"][0]))
    assert math.isfinite(float(res_h["prior_weights"][0]))
    assert 0.0 < float(res_h["xmins"][0]) <= 1.0  # unit-normalized when top_orig >= 1e154


def test_wave0b_guard_per_format_native_bpw_and_hot_tier_cpu() -> None:
    """P1-1: Per-format native bpw thresholds and rejection of lossy hot- or cold-tier repacks."""
    pi = np.full((1, 4), 0.25, dtype=np.float64)
    kl_m = np.array([2.0], dtype=np.float64)
    exp_d = np.ones((1, 4), dtype=np.float64)
    trunk = [{"name": "layers.1.linear_attn.out_proj.weight", "layer": 0, "n_params": 8000, "lambda_base": 0.0}]

    def _run(fmt: str, hot: float, cold: float, *, all_hot: bool = True, allow: bool = False) -> dict:
        slot_b = int(math.ceil(8000 * (hot if all_hot else cold) / 8.0))
        return allocate_joint_trunk_moe_rushton(
            trunk,
            pi_counts_or_probs=pi,
            kl_frozen_moe=kl_m,
            expert_distortion=exp_d,
            expert_params=8000,
            expert_hot_bpw=hot,
            expert_cold_bpw=cold,
            uma_budget_bytes=4000 + 4 * slot_b,
            trunk_options_bpw=(4.0,),
            r_min_trunk=4.0,
            r_max_trunk=4.0,
            expert_source_format=fmt,
            allow_lossy_cold_repack=allow,
        )

    # oQ4e all-hot 4.5 (pass, even though cold_bpw=2.25 because n_cold == 0)
    res_ok_hot = _run("oQ4e", 4.5, 2.25, all_hot=True)
    assert res_ok_hot["total_hot_slots"] == 4

    # oQ4e and mxfp4 all-hot 3.25 (raise naming hot tier)
    with pytest.raises(ValueError, match="hot tier.*Wave 0B guard"):
        _run("oQ4e", 3.25, 2.25, all_hot=True)
    with pytest.raises(ValueError, match="hot tier.*Wave 0B guard"):
        _run("mxfp4", 3.25, 2.25, all_hot=True)

    # Verbatim cold tiers matching native bpw (pass, including n_cold > 0)
    assert _run("oQ4e", 4.5, 4.5, all_hot=False)["total_hot_slots"] == 4
    assert _run("oQ4e", 6.5, 4.5, all_hot=False)["total_hot_slots"] == 0
    assert _run("mxfp4", 4.25, 4.25, all_hot=False)["total_hot_slots"] == 4
    assert _run("oq3e", 3.5, 3.5, all_hot=False)["total_hot_slots"] == 4
    assert _run("oq3e", 4.5, 3.5, all_hot=False)["total_hot_slots"] == 0
    assert _run("mxfp4", 4.5, 4.25, all_hot=False)["total_hot_slots"] == 0

    # Lossy cold tiers below native bpw (raise naming cold tier)
    with pytest.raises(ValueError, match="cold tier.*Wave 0B guard"):
        _run("mxfp4", 4.25, 3.25, all_hot=False)
    with pytest.raises(ValueError, match="cold tier.*Wave 0B guard"):
        _run("oq3e", 3.5, 2.25, all_hot=False)

    # Explicit opt-in still allows synthetic ablation
    assert _run("mxfp4", 3.25, 2.25, all_hot=True, allow=True)["total_hot_slots"] == 4


def test_unvisited_expert_median_imputation_latency_symmetry_cpu() -> None:
    """P1-2: Unvisited experts under median imputation must not leapfrog pi=0.55 or yield inf lambda_t_crit."""
    pi = np.array([[0.0, 0.0, 0.45, 0.55]], dtype=np.float64)
    exp_d = np.ones((1, 4), dtype=np.float64)
    exp_params = 8_000_000
    cold_slot = 2_250_000
    delta_slot = 1_000_000
    trunk = [{"name": "layers.1.linear_attn.out_proj.weight", "layer": 0, "n_params": 8000, "lambda_base": 0.0}]
    # Budget for exactly 1 hot slot
    budget_1 = 4000 + 4 * cold_slot + delta_slot

    # Case 1: lambda_t = 10000.0 with kl_m = 200.0 (all experts profitable; pi=0.55 must beat unvisited 0/1)
    res_hi_kl = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=np.array([200.0]),
        expert_distortion=exp_d,
        expert_params=exp_params,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        uma_budget_bytes=budget_1,
        batch_size=1,
        lambda_t=10_000.0,
        dram_bw_gbs=123.4,
        impute_unvisited="median",
        trunk_options_bpw=(4.0,),
        r_min_trunk=4.0,
        r_max_trunk=4.0,
    )
    assert math.isfinite(res_hi_kl["lambda_t_crit"])
    assert res_hi_kl["total_hot_slots"] == 1
    assert res_hi_kl["moe_allocation"]["hot_mask"].tolist() == [[False, False, False, True]]
    # active_bytes_by_b reporting must still use un-imputed pi_prob
    expected_act_b1 = 4000.0 + 0.45 * cold_slot + 0.55 * (cold_slot + delta_slot)
    assert math.isclose(res_hi_kl["active_bytes_by_b"][1], expected_act_b1, rel_tol=1e-12)

    # Case 2: lambda_t = 10000.0 with kl_m = 100.0 (unprofitable -> 0 hot slots, unvisited does NOT leapfrog)
    res_lo_kl = allocate_joint_trunk_moe_rushton(
        trunk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=np.array([100.0]),
        expert_distortion=exp_d,
        expert_params=exp_params,
        expert_hot_bpw=3.25,
        expert_cold_bpw=2.25,
        uma_budget_bytes=budget_1,
        batch_size=1,
        lambda_t=10_000.0,
        dram_bw_gbs=123.4,
        impute_unvisited="median",
        trunk_options_bpw=(4.0,),
        r_min_trunk=4.0,
        r_max_trunk=4.0,
    )
    assert math.isfinite(res_lo_kl["lambda_t_crit"])
    assert res_lo_kl["total_hot_slots"] == 0
    assert not bool(np.any(res_lo_kl["moe_allocation"]["hot_mask"]))


def test_p2_review_regressions_cpu() -> None:
    """P2-1..P2-6 regressions: Q8_g64 baseline 1.0x, overflow guards, monotonic bytes, anchored classifier."""
    # P2-1: full Q8_g64 (8.5 bpw) trunk reports exact 1.0x speedup against Q8 baseline
    pi = np.full((1, 4), 0.25, dtype=np.float64)
    q85_blk = [
        {
            "name": "layers.1.linear_attn.out_proj.weight",
            "layer": 0,
            "n_params": 8_000_000,
            "lambda_base": 1.0,
            "current_bpw": 8.5,
            "bytes_by_bpw": {4.5: 4_500_000, 8.5: 8_500_000},
        }
    ]
    res_q85 = allocate_joint_trunk_moe_rushton(
        q85_blk,
        pi_counts_or_probs=pi,
        kl_frozen_moe=np.array([1.0]),
        expert_distortion=np.ones((1, 4)),
        expert_params=8000,
        uma_budget_bytes=100_000_000,
        trunk_options_bpw=(4.5, 8.5),
        r_min_trunk=4.5,
        r_max_trunk=8.5,
    )
    assert all(math.isclose(v, 1.0, rel_tol=1e-12) for v in res_q85["est_speedup_vs_q8_trunk_by_b"].values())

    # P2-2: estimate_rushton_coupling_prior scales cleanly at 1e200 and falls back on non-finite overflow
    d_ok = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float64)
    c_huge = np.array([1e200, 1e200], dtype=np.float64)
    y_huge = 1.2 * np.sum(c_huge[None, :] * np.array([[0.0, 0.1], [0.0, 0.3], [0.0, 0.5]]) ** 0.55, axis=1)
    fit_huge = estimate_rushton_coupling_prior(d_ok, y_huge, np.zeros(3), c_huge)
    assert fit_huge["used_nominal"] is False
    assert fit_huge["eta"] == 1.2 and fit_huge["f"] == 0.55
    assert math.isfinite(fit_huge["r2"]) and math.isclose(fit_huge["r2"], 1.0, rel_tol=1e-12)

    fit_ovf = estimate_rushton_coupling_prior(d_ok, np.array([1e308, 1e308, 1e308]), np.array([-1e308, -1e308, -1e308]), np.ones(2))
    assert fit_ovf["used_nominal"] is True
    fit_x_ovf = estimate_rushton_coupling_prior(np.full((3, 2), 1e200), np.array([1.0, 2.0, 3.0]), np.zeros(3), np.full(2, 1e200))
    assert fit_x_ovf["used_nominal"] is True

    # P2-3: compute_mm_router_pullback rejects suffix-sum overflow
    with pytest.raises(ValueError, match="Non-finite effective lambda"):
        compute_mm_router_pullback(
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 1e308, 1e308]),
            np.array([0.1, 0.1, 0.1]),
            eta=1.0,
            concavity_f=1.0,
        )

    # P2-4: AlphaQ near-equal tail eigenvalues yield finite exact non-cancelled Hill sum
    eigs_tight = 100.0 * (1.0 + np.linspace(0.0, 1e-6, 64))
    res_t = compute_alphaq_htsr_prior([eigs_tight], is_eigenvalues=True)
    assert bool(res_t["fallback_mask"][0]) is False
    assert math.isfinite(float(res_t["alphas"][0])) and float(res_t["alphas"][0]) > 1e5

    # P2-5: strictly decreasing bytes_by_bpw raises ValueError
    bad_blk = [
        {
            "name": "layers.1.linear_attn.out_proj.weight",
            "layer": 0,
            "n_params": 8000,
            "lambda_base": 1.0,
            "bytes_by_bpw": {4.0: 5000, 8.0: 4000},
        }
    ]
    with pytest.raises(ValueError, match="strictly decreasing byte cost"):
        allocate_joint_trunk_moe_rushton(bad_blk, trunk_options_bpw=(4.0, 8.0), dense_collinearity_warn=False)

    # P2-6: anchored router/QSA regexes, vision_tower/visual exclusions, convNd 3D guard
    assert classify_protected_trunk_tensor("layers.2.mlp.gate_norm.weight") is None
    assert classify_protected_trunk_tensor("layers.2.my_mlp.gate.weight") is None
    assert classify_protected_trunk_tensor("layers.3.self_attn.q_proj_aux.weight") is None
    assert classify_protected_trunk_tensor("layers.3.self_attn.my_o_proj.weight") is None
    assert classify_protected_trunk_tensor("layers.3.cross_self_attn.q_proj.weight") is None
    assert classify_protected_trunk_tensor("layers.3.self_attn.indexer.index_qk_proj.weight") == "qsa"
    assert classify_protected_trunk_tensor("vision_tower.encoder.layers.0.self_attn.q_proj.weight") is None
    assert classify_protected_trunk_tensor("model.visual.blocks.0.mlp.gate.weight") is None
    assert classify_protected_trunk_tensor("layers.5.linear_attn.conv2d.weight", shape=(128, 3, 3)) is None
    assert classify_protected_trunk_tensor("layers.5.converged_linear.weight", shape=(2, 32, 2048)) == "tiny_n"
