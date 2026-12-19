"""Pure-CPU regression tests for fs-tnko + 128E generalization (gpt-oss-120b):
- KernelSpec defaults (moe_hot_threshold=4) & E <= 256 validation (E=32, 128, 256)
- Sharp combinatorial tile bounds (max_hot_tiles, max_cold_tiles, max_total_moe_tiles, max_nax_tiles)
- Parallel 256t E <= 256 tile-builder MSL invariants (1-level & 2-level SIMD prefix scan)
- Half-M guard (has_m0/has_m1) & dead-cold-else elimination at moe_hot_threshold <= 4
- Full 32-thread SIMD moe_reduce4_resid_bf16 & _moe_tile_mpp_chunk / _moe_nax_tile wiring
- Low-B Hydragen Split-K scheduling (hydragen_num_splits) & decode_step_batch dispatch
- Pure-CPU AGX Mach-O 0 B spill & zero const_device violation verification across E=32 & E=128
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from fast_gpt_oss.kernels import (
    MOE_NAX_BM64_MIN_TOKENS,
    MOE_NAX_MIN_TOKENS,
    KernelSpec,
    build_apple10_nax_header,
    build_metal_header,
    hydragen_num_splits,
    max_cold_tiles,
    max_hot_tiles,
    max_nax_tiles,
    max_total_moe_tiles,
    render_apple10_nax_kernel_sources,
    render_kernel_sources,
)
from fast_gpt_oss.model import FastGptOssModel, GptOssConfig


def test_kernel_spec_defaults_and_128e_256e_validation_cpu() -> None:
    """Default `moe_hot_threshold=4` and `num_local_experts` generalizes cleanly up to 256 (gpt-oss-120b E=128)."""
    default_spec = KernelSpec()
    assert default_spec.moe_hot_threshold == 4
    assert default_spec.num_local_experts == 32
    default_spec.validate()

    cfg = GptOssConfig()
    assert cfg.to_kernel_spec().moe_hot_threshold == 4
    cfg_120b = GptOssConfig.from_dict({"num_local_experts": 128, "num_hidden_layers": 36})
    spec_120b = cfg_120b.to_kernel_spec()
    assert spec_120b.num_local_experts == 128
    assert spec_120b.moe_hot_threshold == 4
    spec_120b.validate()

    for valid_e in (1, 8, 32, 33, 64, 128, 256):
        KernelSpec(num_local_experts=valid_e).validate()
    for bad_e in (0, -1, 257):
        with pytest.raises(ValueError, match="num_local_experts"):
            KernelSpec(num_local_experts=bad_e).validate()


def test_sharp_moe_tile_bounds_exactness_and_tightness_cpu() -> None:
    """`max_hot_tiles`, `max_cold_tiles`, and `max_total_moe_tiles` are exact achievable upper bounds across E=1..256."""
    rng = np.random.default_rng(202612)
    assert max_hot_tiles(0, 32, 4) == 0
    assert max_cold_tiles(0, 32) == 0
    assert max_total_moe_tiles(0, 32, 32) == 1

    # Tightness at M=2048, E=32, T=4: 287 total vs stale 942 (>3.2x tighter!)
    assert max_hot_tiles(2048 * 4, 32, 4) == 283
    assert max_total_moe_tiles(2048 * 4, 32, 32) == 287
    assert max_total_moe_tiles(2048 * 4, 32, 32) < (2048 * 4 // 9) + 32

    for num_experts in (1, 8, 32, 64, 128, 256):
        for hot_thresh in (1, 4, 8, 16):
            t1 = hot_thresh + 1
            for n_tok in (1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256, 512, 2048):
                n_assign = n_tok * 4
                mh = max_hot_tiles(n_assign, num_experts, hot_thresh)
                mc = max_cold_tiles(n_assign, num_experts)
                mt = max_total_moe_tiles(n_assign, num_experts, 32)
                assert mh >= 0 and mc >= 0 and mt >= 1

                # Adversarial 1: pack (T+1) tokens per expert then dump remainder on expert 0 -> achieves mh EXACTLY!
                a = min(num_experts, n_assign // t1)
                counts_hot = np.zeros(num_experts, dtype=np.int64)
                if a > 0:
                    counts_hot[:a] = t1
                    rem = n_assign - a * t1
                    if a < num_experts and rem > 0:
                        counts_hot[a] = rem
                    else:
                        counts_hot[0] += rem
                else:
                    counts_hot[0] = n_assign
                exact_nh = int(sum((int(c) >> 5) + (1 if (int(c) & 31) > hot_thresh else 0) for c in counts_hot))
                exact_nc = int(sum(1 for c in counts_hot if 0 < (int(c) & 31) <= hot_thresh))
                assert exact_nh == mh, f"Bound not sharp: E={num_experts} T={hot_thresh} N={n_assign}: {exact_nh} != {mh}"
                assert exact_nc <= mc
                assert exact_nh + exact_nc <= mt

                # Adversarial 2: pack 1 token on min(E, N)-1 experts + remainder on expert 0 -> achieves mt EXACTLY!
                a_tot = min(num_experts, n_assign)
                counts_tot = np.zeros(num_experts, dtype=np.int64)
                counts_tot[:a_tot] = 1
                counts_tot[0] += n_assign - a_tot
                exact_tot = int(sum((int(c) + 31) // 32 for c in counts_tot if c > 0))
                assert exact_tot == mt, f"Total bound not sharp: E={num_experts} N={n_assign}: {exact_tot} != {mt}"

                # NAX bm=64 adversarial check
                mt64 = max_nax_tiles(n_assign, num_experts, 64)
                exact_tot64 = int(sum((int(c) + 63) // 64 for c in counts_tot if c > 0))
                assert exact_tot64 == mt64

        # Monte Carlo Zipf-0.8 & Zipf-1.1
        for alpha in (0.8, 1.1):
            probs = 1.0 / (np.arange(1, num_experts + 1, dtype=np.float64) ** alpha)
            probs /= probs.sum()
            for n_tok in (16, 48, 256):
                n_assign = n_tok * 4
                draws = rng.choice(num_experts, size=n_assign, p=probs)
                counts = np.bincount(draws, minlength=num_experts)
                nh = int(sum((int(c) >> 5) + (1 if (int(c) & 31) > 4 else 0) for c in counts))
                nc = int(sum(1 for c in counts if 0 < (int(c) & 31) <= 4))
                assert nh <= max_hot_tiles(n_assign, num_experts, 4)
                assert nc <= max_cold_tiles(n_assign, num_experts)
                assert nh + nc <= max_total_moe_tiles(n_assign, num_experts, 32)


def test_msl_parallel_128e_halfm_splitk_and_const_device_invariants_cpu() -> None:
    """Verify rendered MSL invariants for E=32, E=128, E=256, half-M guard, Split-K, and zero raw const device casts."""
    for n_exp, expect_two_level in ((8, False), (32, False), (33, True), (128, True), (256, True)):
        spec = KernelSpec(num_local_experts=n_exp, moe_hot_threshold=4)
        srcs = render_kernel_sources(spec, include_apple10_nax=True)
        assert len(srcs) == 18

        bt_src = srcs["moe_build_tiles"]["source"]
        bt_nax = srcs["moe_build_nax_tiles"]["source"]
        for label, s in (("moe_build_tiles", bt_src), ("moe_build_nax_tiles", bt_nax)):
            assert "threads_per_threadgroup.x" in s, f"{label} must use dynamic threadgroup size"
            assert "simdgroups_per_threadgroup" in s
            assert "if (lane == 0u)" not in s, f"{label} must NOT have serial lane==0 loop"
            if expect_two_level:
                assert "sg_sum_c[" in s, f"{label} E={n_exp} must emit 2-level SIMD prefix scan"
            else:
                assert "sg_sum_c[" not in s, f"{label} E={n_exp} should use compact 1-level scan"

        # Half-M guard & dead cold-else elimination at moe_hot_threshold=4
        for nm in ("moe_batch_gu_unified", "moe_batch_dn_unified"):
            s = srcs[nm]["source"]
            assert "const bool has_m0 = (sg_r < m_cnt);" in s
            assert "const bool has_m1 = (sg_r + 8u < m_cnt);" in s
            assert "cold_acc" not in s, f"{nm} at thresh=4 must omit dead S_tg cold_acc fallback"

        # Split-K presence
        assert "threadgroups_per_grid.z" in srcs["hydragen_p1_mma"]["source"]
        assert "threadgroups_per_grid.z" in srcs["hydragen_p1_nax"]["source"]
        assert "HasSys > 1u" in srcs["hydragen_p2_varlen"]["source"]

        # Zero raw `const device` casts in ANY kernel body
        for nm, cfg in srcs.items():
            src = cfg["source"]
            assert src.count("{") == src.count("}"), f"Unbalanced braces in {nm}"
            assert src.count("(") == src.count(")"), f"Unbalanced parens in {nm}"
            assert "const device" not in src, f"Raw `const device` found in kernel body {nm}"

    # Verify custom moe_hot_threshold=8 retains the S_tg cold_acc fallback cleanly
    srcs_t8 = render_kernel_sources(KernelSpec(moe_hot_threshold=8), include_apple10_nax=False)
    assert "cold_acc" in srcs_t8["moe_batch_gu_unified"]["source"]
    assert "cold_acc" in srcs_t8["moe_batch_dn_unified"]["source"]


def test_hydragen_num_splits_policy_and_dispatch_wiring_cpu() -> None:
    """Verify Split-K policy (`B <= 8, L_sys >= 512` splits; `B > 8` stays `S=1`) and `decode_step_batch` dispatch."""
    import mlx.core as mx

    # Policy checks
    for is_nax in (False, True):
        assert hydragen_num_splits(1, 0, is_nax=is_nax) == 1
        assert hydragen_num_splits(1, 256, is_nax=is_nax) == 1
        assert hydragen_num_splits(1, 512, is_nax=is_nax) == 2
        assert hydragen_num_splits(1, 4096, is_nax=is_nax) >= 8
        assert hydragen_num_splits(4, 16384, is_nax=is_nax) == 16
        assert hydragen_num_splits(8, 4096, is_nax=is_nax) == 8
        assert hydragen_num_splits(8, 32768, is_nax=is_nax) == 16
        for high_b in (9, 16, 32, 64, 128):
            assert hydragen_num_splits(high_b, 4096, is_nax=is_nax) == 1
            assert hydragen_num_splits(high_b, 32768, is_nax=is_nax) == 1

    # Mock `decode_step_batch` dispatch wiring for B=1/4/8 (Split-K) vs B=32 (S=1) on both Apple9 and Apple10
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        for is_m5, b_sz, l_sys in (
            (False, 1, 4096),
            (False, 4, 8192),
            (False, 8, 16384),
            (False, 32, 4096),
            (True, 1, 4096),
            (True, 8, 16384),
            (True, 32, 4096),
        ):
            expected_s = hydragen_num_splits(b_sz, l_sys, is_nax=is_m5)
            p1_name = "hydragen_p1_nax" if is_m5 else "hydragen_p1_mma"
            recorded: dict[str, dict[str, Any]] = {}

            def _stub(kname: str):
                def _run(*, inputs, grid, threadgroup, output_shapes, output_dtypes):
                    recorded[kname] = {
                        "grid": grid,
                        "tg": threadgroup,
                        "out_shapes": output_shapes,
                        "params": inputs[-1].tolist() if kname.startswith("hydragen_") else None,
                    }
                    return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]

                return _run

            h_dim, n_q, n_kv, hd = 256, 8, 1, 64
            m = FastGptOssModel.__new__(FastGptOssModel)
            m.H, m.n_q, m.n_kv, m.hd, m.q_dim, m.swa, m.num_layers = h_dim, n_q, n_kv, hd, n_q * hd, 128, 1
            m.scale_u32 = 0x3E000000
            m.rope_freqs = mx.ones((hd // 2,), dtype=mx.float32)
            m.mscale_arr = mx.array([1.0], dtype=mx.float32)
            m._is_m5_nax_moe = is_m5
            m._empty_o_sys = mx.zeros((1, n_q, hd), dtype=mx.float16)
            m._empty_lse_sys = mx.zeros((1, n_q), dtype=mx.float32)
            m.final_norm = mx.ones((h_dim,), dtype=mx.bfloat16)
            m.lm_w = mx.zeros((16, h_dim), dtype=mx.float16)
            m.lm_s = m.lm_b = None
            m.lm_quant, m.lm_bits, m.lm_gs = False, 16, 64
            m._kernels = {k: _stub(k) for k in ("yarn_rope_split_b", "hydragen_p1_nax", "hydragen_p1_mma", "hydragen_p2_varlen")}
            m.layers = [{
                "in_ln": mx.ones((h_dim,), dtype=mx.bfloat16),
                "qkv_w": None, "qkv_s": None, "qkv_b": None, "qkv_quant": False, "qkv_bits": 16, "qkv_gs": 64, "qkv_bias": None,
                "sinks_f32": mx.zeros((n_q,), dtype=mx.float32),
                "o_w": None, "o_s": None, "o_b": None, "o_quant": False, "o_bits": 16, "o_gs": 64, "o_bias": None,
            }]
            m.embed = lambda toks: mx.zeros((b_sz, h_dim), dtype=mx.bfloat16)  # type: ignore[method-assign]
            m.rms_f16 = lambda x, w: mx.zeros_like(x, dtype=mx.float16)  # type: ignore[method-assign]
            m._linear = lambda x, *a, **kw: mx.zeros((b_sz, 16 if a[0] is m.lm_w else (n_q + 2 * n_kv) * hd if int(x.shape[-1]) == h_dim else h_dim), dtype=mx.float16)  # type: ignore[method-assign]
            m._add_resid_bf16_c = lambda a, b: a  # type: ignore[assignment]
            m._route_f32 = lambda h, ld: (mx.zeros((b_sz, h_dim), dtype=mx.float16), mx.zeros((b_sz, 4), dtype=mx.int32), mx.full((b_sz, 4), 0.25, dtype=mx.float32))  # type: ignore[method-assign]
            m._moe_forward = lambda pn, h, inds, scores, ld: h  # type: ignore[method-assign]

            bc = {
                "B": b_sz, "L_sys": l_sys, "suf_max": 4, "cap_full": 16, "dec_cnt": 0, "swa_write": 4,
                "suf_lens_arr": mx.full((b_sz,), 4, dtype=mx.uint32),
                "swa_init_lens_arr": mx.full((b_sz,), 4, dtype=mx.uint32),
                "rope_pos_arr": mx.full((b_sz,), l_sys + 4, dtype=mx.int32),
                "layers": [{"is_full": True, "k_sys": mx.zeros((n_kv, l_sys, hd), dtype=mx.float16), "v_sys": mx.zeros((n_kv, l_sys, hd), dtype=mx.float16), "k_suf": mx.zeros((b_sz, n_kv, 16, hd), dtype=mx.float16), "v_suf": mx.zeros((b_sz, n_kv, 16, hd), dtype=mx.float16)}],
            }
            m.decode_step_batch(mx.zeros((b_sz,), dtype=mx.int32), bc)
            assert recorded[p1_name]["grid"][2] == expected_s
            assert recorded["hydragen_p2_varlen"]["params"][4] == expected_s
            if expected_s == 1:
                assert recorded[p1_name]["out_shapes"] == [(b_sz, n_q, hd), (b_sz, n_q)]
            else:
                assert recorded[p1_name]["out_shapes"] == [(b_sz, expected_s, n_q, hd), (b_sz, expected_s, n_q)]
    finally:
        mx.set_default_device(prev_dev)


def test_moe_dispatch_256t_32t_reduce_and_128e_nax_cpu() -> None:
    """Verify `_moe_tile_mpp_chunk` and `_moe_nax_tile` launch 256t tiles, tight bounds, 32t reduce, and accept E=128."""
    import mlx.core as mx

    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        recorded: list[tuple[str, dict[str, Any]]] = []

        def _stub(name: str):
            def _run(*, inputs, grid, threadgroup, output_shapes, output_dtypes):
                recorded.append((name, {"grid": grid, "tg": threadgroup, "out_shapes": output_shapes}))
                return [mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes)]

            return _run

        m = FastGptOssModel.__new__(FastGptOssModel)
        m.H = 2880
        m.d_ff = 2880
        m.num_local_experts = 128
        m.num_experts_per_tok = 4
        m._is_m5_nax_moe = True
        m._moe_hot_threshold = 4
        m._moe_tile_chunk_tokens = 2048
        m._moe_nax_min_tokens = MOE_NAX_MIN_TOKENS
        m._moe_nax_bm64_min_tokens = MOE_NAX_BM64_MIN_TOKENS
        m._nax_params_cache = {}
        m._kernels = {
            k: _stub(k)
            for k in (
                "moe_build_tiles",
                "moe_batch_gu_unified",
                "moe_batch_dn_unified",
                "moe_build_nax_tiles",
                "moe_gu_swiglu_nax_bm32_bn16",
                "moe_dn_nax_bm32",
                "moe_gu_swiglu_nax_bm64_bn32",
                "moe_dn_nax_bm64",
                "moe_reduce4_resid_bf16",
            )
        }
        # 128 experts accepted by `_can_use_nax_moe`, 257 rejected
        assert m._can_use_nax_moe(64) is True
        m.num_local_experts = 257
        assert m._can_use_nax_moe(64) is False
        m.num_local_experts = 128

        ld = {k: mx.zeros((1,), dtype=mx.uint32) for k in ("gu_w", "gu_s", "gu_bias", "dn_w", "dn_s", "dn_bias")}

        # 1. `_moe_nax_tile` at M=64, E=128 -> 256t builder, 32t reduce (grid_x=736 for H=2880!)
        recorded.clear()
        m._moe_nax_tile(
            mx.zeros((64, 2880), dtype=mx.bfloat16),
            mx.zeros((64, 2880), dtype=mx.bfloat16),
            mx.zeros((64, 4), dtype=mx.uint32),
            mx.full((64, 4), 0.25, dtype=mx.float32),
            ld,
        )
        assert recorded[0][0] == "moe_build_nax_tiles" and recorded[0][1]["tg"] == (256, 1, 1)
        assert recorded[3][0] == "moe_reduce4_resid_bf16"
        assert recorded[3][1]["tg"] == (32, 1, 1)
        assert recorded[3][1]["grid"] == (736, 64, 1)

        # 2. `_moe_tile_mpp_chunk` at M=48, E=128 -> 256t builder, tight max_hot/grid_y, 32t reduce
        recorded.clear()
        m._moe_tile_mpp_chunk(
            mx.zeros((48, 2880), dtype=mx.float16),
            mx.zeros((48, 2880), dtype=mx.bfloat16),
            mx.zeros((48, 4), dtype=mx.uint32),
            mx.full((48, 4), 0.25, dtype=mx.float32),
            ld,
        )
        assert recorded[0][0] == "moe_build_tiles" and recorded[0][1]["tg"] == (256, 1, 1)
        assert recorded[0][1]["out_shapes"][3] == (max_hot_tiles(192, 128, 4) * 3,)
        assert recorded[1][1]["grid"][1] == max_total_moe_tiles(192, 128, 32)
        assert recorded[3][1]["tg"] == (32, 1, 1)
        assert recorded[3][1]["grid"] == (736, 48, 1)

        # 3. Tiny M=1, E=32 uses fast 32t tile builder + 32t reduce
        m.num_local_experts = 32
        recorded.clear()
        m._moe_tile_mpp_chunk(
            mx.zeros((1, 2880), dtype=mx.float16),
            mx.zeros((1, 2880), dtype=mx.bfloat16),
            mx.zeros((1, 4), dtype=mx.uint32),
            mx.full((1, 4), 0.25, dtype=mx.float32),
            ld,
        )
        assert recorded[0][1]["tg"] == (32, 1, 1)
        assert recorded[3][1]["tg"] == (32, 1, 1)
    finally:
        mx.set_default_device(prev_dev)


def test_spill_guard_zero_spill_zero_const_device_e32_and_e128_cpu() -> None:
    """Pure-CPU Mach-O audit: 0 B spill and 0 const_device violations on host GPU family for E=32 and E=128."""
    from pathlib import Path
    from fast_shared import spill_guard as sg

    host_info = sg.detect_host_metal_info()
    if not host_info.available:
        pytest.skip("Metal.framework CPU compiler unavailable on this platform")

    repo_root = Path(__file__).resolve().parents[3]
    specs = sg.collect_repo_kernels(repo_root, modules=["fast_gpt_oss.kernels"])
    # Also add E=128 tile builders explicitly
    srcs_128 = render_kernel_sources(KernelSpec(num_local_experts=128), include_apple10_nax=True)
    specs.append(
        sg.KernelAuditSpec(
            key="fast_gpt_oss.kernels::moe_build_tiles_e128",
            package="fast-gpt-oss",
            module="fast_gpt_oss.kernels",
            label="moe_build_tiles_e128",
            header=srcs_128["moe_build_tiles"]["header"],
            source=srcs_128["moe_build_tiles"]["source"],
            input_names=srcs_128["moe_build_tiles"]["input_names"],
            output_names=srcs_128["moe_build_tiles"]["output_names"],
            t_metal="int",
            buf_overrides={
                "Inds": "const device int*",
                "Scores": "const device float*",
                "NTokArr": "const device int*",
                "TokIdx": "device int*",
                "SlotIdx": "device int*",
                "RWeights": "device float*",
                "HotMeta": "device int*",
                "ColdMeta": "device int*",
                "MetaCounts": "device int*",
            },
        )
    )
    specs.append(
        sg.KernelAuditSpec(
            key="fast_gpt_oss.kernels::moe_build_nax_tiles_e128",
            package="fast-gpt-oss",
            module="fast_gpt_oss.kernels",
            label="moe_build_nax_tiles_e128",
            header=srcs_128["moe_build_nax_tiles"]["header"],
            source=srcs_128["moe_build_nax_tiles"]["source"],
            input_names=srcs_128["moe_build_nax_tiles"]["input_names"],
            output_names=srcs_128["moe_build_nax_tiles"]["output_names"],
            t_metal="uint",
            buf_overrides={
                "Inds": "const device uint*",
                "Scores": "const device float*",
                "Params": "const device uint*",
                "TokIdx": "device uint*",
                "SlotIdx": "device uint*",
                "RWeights": "device float*",
                "TileMeta": "device uint*",
                "TileCount": "device uint*",
            },
            min_gpu_generation="apple10",
            requires_metal4=True,
        )
    )

    results = sg.audit_kernel_specs(specs, max_workers=4, host_info=host_info)
    for r in results:
        if r.status == "skipped":
            continue
        assert r.status == "ok", f"{r.key} failed: {r.compile_error}"
        assert r.spill_bytes == 0, f"{r.key} spilled {r.spill_bytes} B on {host_info.gpu_generation}"
        assert not r.const_device_violation, f"{r.key} has const_device violation: {r.const_device_error}"
