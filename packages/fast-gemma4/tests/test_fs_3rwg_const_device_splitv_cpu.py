"""Pure-CPU MSL/spill-guard/Split-V tests and guarded GPU B=1 <=4 KiB + Split-V parity tests for fast-gemma4 (fs-3rwg)."""

from __future__ import annotations

import os
from pathlib import Path
import re

import mlx.core as mx
import numpy as np
import pytest

from fast_gemma4 import block_isolated as bi
from fast_gemma4 import kernels as g4k


FLAGGED_G4_KERNELS = (
    "g4_mqa_sdpa_keqv_v_only_slot_d512",
    "g4_prefix_ragged_part_d256",
    "g4_prefix_slot_part_d256_bf16",
    "g4_prefix_slot_part_d256_i8",
    "g4_prefix_slot_part_d512_i8",
    "g4_quantize_kv_pair_d256",
    "g4_ragged_kv_only_d256",
    "g4_ragged_q_d256",
    "g4_ragged_qkv_d256",
    "g4_softcap_argmax",
)

FLAGGED_BI_KERNELS = (
    "bi_pos_kv_only_d256_kv1",
    "bi_pos_q_d256_q8",
    "bi_pos_qkv_d256_q8_kv1",
)


def _cpu_only_requested() -> bool:
    return (
        os.environ.get("FAST_SILICON_CPU_ONLY") == "1"
        or os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu"
    )


def _has_metal() -> bool:
    return (not _cpu_only_requested()) and mx.metal.is_available()


def test_gemma4_kernels_and_block_isolated_zero_hardcoded_const_device_cpu() -> None:
    """Verify helper overloads exist and no kernel bodies cast inputs to hardcoded `const device`."""
    hdr = g4k._G4_ADDR_HELPERS_HEADER
    for helper in ("_g4_as_bf4", "_g4_as_i8x4", "_g4_as_f4"):
        assert f"{helper}(const device " in hdr
        assert f"{helper}(const constant " in hdr

    # Inspect kernel-body source strings (excluding _G4_ADDR_HELPERS_HEADER itself)
    kernels_src = Path(g4k.__file__).read_text(encoding="utf-8")
    bi_src = Path(bi.__file__).read_text(encoding="utf-8")
    kernels_no_hdr = kernels_src.replace(hdr, "")
    assert not re.search(r"\b(?:const\s+device|device\s+const)\b", kernels_no_hdr), (
        "Found hardcoded `const device` in fast_gemma4/kernels.py outside _G4_ADDR_HELPERS_HEADER"
    )
    assert not re.search(r"\b(?:const\s+device|device\s+const)\b", bi_src), (
        "Found hardcoded `const device` in fast_gemma4/block_isolated.py"
    )
    # Block-isolated kernels must not unify distinct `wq` / `wk` pointers across mixed address spaces
    assert "is_q ? wq : wk" not in bi_src


def test_softcap_splitv_selector_and_msl_invariants_cpu() -> None:
    """Verify Split-V partition selector thresholds and MSL safety invariants (pure CPU)."""
    # Below 8192 vocab or B >= 32 must stay single-stage (P == 1)
    assert g4k._select_softcap_splitv_parts(1, 256) == 1
    assert g4k._select_softcap_splitv_parts(1, 8191) == 1
    assert g4k._select_softcap_splitv_parts(32, 262144) == 1
    assert g4k._select_softcap_splitv_parts(64, 262144) == 1

    # Low-B high-V engages Split-V targeting ~64 total TGs capped at P <= 64
    assert g4k._select_softcap_splitv_parts(1, 262144) == 64
    assert g4k._select_softcap_splitv_parts(4, 262144) == 16
    assert g4k._select_softcap_splitv_parts(8, 262144) == 8
    assert g4k._select_softcap_splitv_parts(16, 262144) == 4
    assert g4k._select_softcap_splitv_parts(31, 262144) == 3

    # Check Stage-1 MSL invariants: ulong row indexing, vec4 vs scalar fallback, empty-partition guard, NaN sentinel
    s1_vec4 = g4k._build_softcap_argmax_scan_source(
        stride=262144, v_lim=262144, softcap=30.0, want_telem=False, has_mask=False, split_v=True
    )
    assert "(ulong)row * (ulong)STRIDE" in s1_vec4
    assert "_g4_as_bf4(" in s1_vec4
    assert "if (p_start < p_end)" in s1_vec4
    assert "part_idx[pi] = fnan ? -2 : fi;" in s1_vec4

    s1_odd = g4k._build_softcap_argmax_scan_source(
        stride=8195, v_lim=8193, softcap=30.0, want_telem=True, has_mask=True, split_v=True
    )
    assert "_g4_as_bf4(" not in s1_odd
    assert "(ulong)row * (ulong)STRIDE" in s1_odd
    assert "for (uint j = p_start + tid; j < p_end; j += 256u)" in s1_odd


def test_gemma4_spill_guard_zero_spill_and_const_device_cpu() -> None:
    """Pure-CPU Metal.framework Mach-O audit: 0 B spill & 0 const_device violations across registered + Part B kernels."""
    from fast_shared import spill_guard as sg  # noqa: PLC0415

    host_info = sg.detect_host_metal_info()
    if not host_info.available:
        pytest.skip("Metal.framework CPU compiler unavailable on this host")

    repo_root = Path(g4k.__file__).resolve().parents[3]
    reg_specs = sg.collect_repo_kernels(
        repo_root,
        modules=["fast_gemma4.kernels", "fast_gemma4.block_isolated"],
    )

    # Also capture all new Part B Split-V Stage-1/Stage-2 & plain/masked variants
    ctx = sg._CollectorCtx(package="fast-gemma4", module="fast_gemma4.kernels", repo_root=repo_root)
    ov_sv1 = {
        "raw_lg": "const device bfloat16_t*",
        "valid_mask": "const device uint*",
        "part_idx": "device int*",
        "part_val": "device float*",
        "part_stats": "device float*",
    }
    ov_sv2 = {
        "part_idx": "const device int*",
        "part_val": "const device float*",
        "part_stats": "const device float*",
        "out_idx": "device int*",
        "stats": "device float*",
    }
    part_b_variants = [
        (
            "g4_softcap_argmax_plain",
            lambda: g4k._get_softcap_argmax_plain_kernel(262144, 262144, 30.0),
            {"raw_lg": "const device bfloat16_t*", "out_idx": "device int*"},
        ),
        (
            "g4_softcap_argmax_telem_m1",
            lambda: g4k._get_softcap_argmax_telem_kernel(262144, 262144, 30.0, True),
            {
                "raw_lg": "const device bfloat16_t*",
                "valid_mask": "const device uint*",
                "out_idx": "device int*",
                "stats": "device float*",
            },
        ),
        (
            "g4_softcap_argmax_sv1_plain",
            lambda: g4k._get_softcap_argmax_splitv_stage1_kernel(
                262144, 262144, 30.0, want_telem=False, has_mask=False
            ),
            ov_sv1,
        ),
        (
            "g4_softcap_argmax_sv1_telem_m0",
            lambda: g4k._get_softcap_argmax_splitv_stage1_kernel(
                262144, 262144, 30.0, want_telem=True, has_mask=False
            ),
            ov_sv1,
        ),
        (
            "g4_softcap_argmax_sv1_telem_m1",
            lambda: g4k._get_softcap_argmax_splitv_stage1_kernel(
                262144, 262144, 30.0, want_telem=True, has_mask=True
            ),
            ov_sv1,
        ),
        (
            "g4_softcap_argmax_sv2_plain",
            lambda: g4k._get_softcap_argmax_splitv_stage2_kernel(want_telem=False, has_mask=False),
            ov_sv2,
        ),
        (
            "g4_softcap_argmax_sv2_telem_m0",
            lambda: g4k._get_softcap_argmax_splitv_stage2_kernel(want_telem=True, has_mask=False),
            ov_sv2,
        ),
        (
            "g4_softcap_argmax_sv2_telem_m1",
            lambda: g4k._get_softcap_argmax_splitv_stage2_kernel(want_telem=True, has_mask=True),
            ov_sv2,
        ),
    ]
    for label, fn_call, ov in part_b_variants:
        ctx.capture_one(
            label,
            g4k,
            fn_call,
            hot_path="fs-3rwg Part B Split-V softcap argmax",
            t_metal="bfloat16_t",
            template_defs={"T": "bfloat16_t"},
            buf_overrides=ov,
        )

    results = sg.audit_kernel_specs(reg_specs + ctx.specs, max_workers=8, host_info=host_info)
    by_label = {r.label: r for r in results}
    for lbl in FLAGGED_G4_KERNELS + FLAGGED_BI_KERNELS:
        assert lbl in by_label, f"Missing audited flagged kernel {lbl}"

    for res in results:
        assert res.status == "ok", f"{res.key} failed: {res.compile_error}"
        assert res.spill_bytes == 0, f"{res.key} spilled {res.spill_bytes} B"
        assert res.const_device_violation is False, f"{res.key} const_device failure: {res.const_device_error}"


def test_gemma4_small_buffer_le_4kib_gpu_smoke_and_parity() -> None:
    """Execute all fixed fast_gemma4.kernels + block_isolated kernels on GPU with <= 4,096 B promoted inputs."""
    if not _has_metal():
        pytest.skip("Requires Metal GPU (FAST_SILICON_CPU_ONLY=1 or Metal unavailable)")

    rng = np.random.default_rng(20260402)
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        D = 256
        wq = mx.array(rng.uniform(0.5, 1.5, size=(D,)).astype(np.float32), dtype=mx.bfloat16)
        wk = mx.array(rng.uniform(0.5, 1.5, size=(D,)).astype(np.float32), dtype=mx.bfloat16)
        inv_f = mx.array(
            (1.0 / (10000.0 ** (np.arange(0, D, 2) / D))).astype(np.float32),
            dtype=mx.float32,  # guard: allow-fp32
        )
        pos_ids = mx.array([5], dtype=mx.int32)
        qkv_s = mx.array(rng.standard_normal((1, 1, 4 * D)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        q_s = mx.array(rng.standard_normal((1, 1, 8 * D)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        kv_s = mx.array(rng.standard_normal((1, 1, 2 * D)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        assert qkv_s.nbytes == 2048 and q_s.nbytes == 4096 and kv_s.nbytes == 1024

        # 1. block_isolated (all 3 kernels with <= 4 KiB inputs)
        qb1, kb1, vb1 = bi.fused_qkv_norm_rope_pos_ids(qkv_s, wq, wk, inv_f, pos_ids, 1e-6, n_q=2, n_kv=1)
        qb2 = bi.fused_q_norm_rope_pos_ids(q_s, wq, inv_f, pos_ids, 1e-6, n_q=8)
        kb3, vb3 = bi.fused_kv_only_norm_rope_pos_ids(kv_s, wk, inv_f, pos_ids, 1e-6, n_kv=1)
        rt = bi.Gemma4RopeTable(
            cos=mx.cos(pos_ids.astype(mx.float32)[None, None, :, None] * inv_f[None, None, None, :]),  # guard: allow-fp32
            sin=mx.sin(pos_ids.astype(mx.float32)[None, None, :, None] * inv_f[None, None, None, :]),  # guard: allow-fp32
        )
        ref_q, ref_k, ref_v = bi._norm_rope_qkv_table(qkv_s, wq, wk, rt, 1e-6, n_q=2, n_kv=1, head_dim=D)
        mx.eval(qb1, kb1, vb1, qb2, kb3, vb3, ref_q, ref_k, ref_v)
        assert float(mx.max(mx.abs(qb1.astype(mx.float32) - ref_q.astype(mx.float32))).item()) < 2e-2  # guard: allow-fp32
        assert float(mx.max(mx.abs(kb1.astype(mx.float32) - ref_k.astype(mx.float32))).item()) < 2e-2  # guard: allow-fp32

        # 2. fast_gemma4.kernels ragged + packed norm/RoPE, PLE, quantize/dequant/gather, SDPA, keqv, softcap
        off_b = mx.array([3], dtype=mx.int32)
        rq, rk, rv = g4k.fused_qkv_packed_norm_rope_ragged(qkv_s, wq, wk, inv_f, off_b, 1e-6, n_q=2, n_kv=1)
        rq2 = g4k.fused_q_norm_rope_ragged(q_s, wq, inv_f, off_b, 1e-6, n_q=8)
        rk3, rv3 = g4k.fused_kv_only_norm_rope_ragged(kv_s, wk, inv_f, off_b, 1e-6, n_kv=1)
        pq, pk, pv = g4k.fused_qkv_packed_norm_rope(qkv_s, wq, wk, inv_f, 3, 1e-6, n_q=2, n_kv=1)

        gate_s = mx.array(rng.standard_normal((1, 1, 256)).astype(np.float32), dtype=mx.bfloat16)
        pli_s = mx.array(rng.standard_normal((1, 1, 2, 256)).astype(np.float32), dtype=mx.bfloat16)
        ple_o = g4k.fused_ple_geglu_indexed(gate_s, pli_s, mx.array([1], dtype=mx.int32))

        kq, ks, vq, vs = g4k.quantize_kv_pair_i8(rk3, rv3)
        vq1, vs1 = g4k.quantize_v_only_i8(rv3)
        dk, dv = g4k.dequant_kv_pair_i8_bf16(kq, ks, vq, vs)
        gdk, gdv = g4k.gather_dequant_kv_pair_i8_bf16(
            kq, ks, vq, vs, mx.array([0], dtype=mx.int32), mx.array([0], dtype=mx.int32)
        )
        gdv1 = g4k.gather_dequant_v_only_i8_bf16(
            vq1, vs1, mx.array([0], dtype=mx.int32), mx.array([0], dtype=mx.int32)
        )

        # Tiny B=1 SDPA (q=4096 B, k_sys=2048 B, k_doc=2048 B)
        q_sd = mx.array(rng.standard_normal((1, 1, 8, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        ks_sd = mx.array(rng.standard_normal((4, 1, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        vs_sd = mx.array(rng.standard_normal((4, 1, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        kd_sd = mx.array(rng.standard_normal((1, 4, 1, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        vd_sd = mx.array(rng.standard_normal((1, 4, 1, 256)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        kd_i8, kds_i8, vd_i8, vds_i8 = g4k.quantize_kv_pair_i8(kd_sd, vd_sd)
        off_sd = mx.array([5], dtype=mx.int32)
        slot_sd = mx.array([0], dtype=mx.int32)
        meta_sd = mx.array([4, 4, 0, 0, 2, -1], dtype=mx.int32)
        assert q_sd.nbytes == 4096 and ks_sd.nbytes == 2048 and kd_sd.nbytes == 2048
        o_rag = g4k.mqa8_sdpa_prefix_ragged(q_sd, ks_sd, vs_sd, kd_sd, vd_sd, off_sd, n_splits=2)
        o_sl_bf = g4k.mqa8_sdpa_prefix_ragged_slot(q_sd, ks_sd, vs_sd, kd_sd, vd_sd, off_sd, slot_sd, 2, meta_sd)
        o_sl_i8 = g4k.mqa8_sdpa_prefix_ragged_slot(
            q_sd, ks_sd, vs_sd, kd_i8, vd_i8, off_sd, slot_sd, 2, meta_sd, k_s_doc=kds_i8, v_s_doc=vds_i8
        )

        # Tiny B=1 keqv v_only (v_sys=4096 B, v_doc=4096 B, w_kn=1024 B, inv_freq=1024 B)
        q_512 = mx.array(rng.standard_normal((1, 1, 8, 512)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        vs_512 = mx.array(rng.standard_normal((4, 1, 512)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        vd_512 = mx.array(rng.standard_normal((1, 4, 1, 512)).astype(np.float32) * 0.2, dtype=mx.bfloat16)
        w_kn5 = mx.array(rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32), dtype=mx.bfloat16)
        inv_f5 = mx.array(
            np.concatenate([1.0 / (1e6 ** (np.arange(0, 128, 2) / 128.0)), np.zeros(192)]).astype(np.float32),
            dtype=mx.float32,  # guard: allow-fp32
        )
        vd_512_i8, vds_512_i8 = g4k.quantize_v_only_i8(vd_512)
        assert vs_512.nbytes == 4096 and vd_512.nbytes == 4096 and w_kn5.nbytes == 1024 and inv_f5.nbytes == 1024
        o_kv_bf = g4k.mqa_sdpa_keqv_v_only_slot(q_512, vs_512, vd_512, w_kn5, inv_f5, off_sd, slot_sd, 2, meta_sd)
        o_kv_i8 = g4k.mqa_sdpa_keqv_v_only_slot(
            q_512, vs_512, vd_512_i8, w_kn5, inv_f5, off_sd, slot_sd, 2, meta_sd, v_s_doc=vds_512_i8
        )

        # Tiny B=1 softcap argmax (512 B)
        lg_tiny = mx.array(rng.standard_normal((1, 256)).astype(np.float32) * 10.0, dtype=mx.bfloat16)
        assert lg_tiny.nbytes == 512
        am_t = g4k.fused_softcap_argmax_bf16(lg_tiny, 30.0)
        am_tm, st_tm = g4k.fused_softcap_argmax_bf16(lg_tiny, 30.0, collect_telemetry=True)

        mx.eval(
            rq, rk, rv, rq2, rk3, rv3, pq, pk, pv, ple_o,
            kq, ks, vq, vs, vq1, vs1, dk, dv, gdk, gdv, gdv1,
            o_rag, o_sl_bf, o_sl_i8, o_kv_bf, o_kv_i8, am_t, am_tm, st_tm,
        )
        assert int(am_t[0].item()) == int(am_tm[0].item())
        assert bool(mx.all(mx.isfinite(o_rag)).item())
        assert bool(mx.all(mx.isfinite(o_sl_bf)).item())
        assert bool(mx.all(mx.isfinite(o_kv_bf)).item())
    finally:
        mx.set_default_device(prev)


def test_softcap_argmax_splitv_parity_gpu() -> None:
    """Verify bit-exact argmax and <=1e-6 relative conf parity across B=1..64, V=262144, ties/NaN/Inf/mask."""
    if not _has_metal():
        pytest.skip("Requires Metal GPU (FAST_SILICON_CPU_ONLY=1 or Metal unavailable)")

    rng = np.random.default_rng(20260403)
    V = 262144
    softcap = 30.0
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        # 1. Edge cases at V=262144 (Split-V active for B=8): cross-partition ties, saturation ties,
        # near-boundary ordering, single NaN, all-NaN, +Inf, and valid_mask_u32
        B_edge = 8
        raw_np = rng.normal(0.0, 12.0, size=(B_edge, V)).astype(np.float32)
        raw_np[1, :] = -20.0
        raw_np[1, 137] = 14.5
        raw_np[1, 200137] = 14.5
        raw_np[2, :] = -20.0
        raw_np[2, 512] = 350.0
        raw_np[2, 150000] = 450.0
        raw_np[3, :] = -20.0
        raw_np[3, 1000] = 100.0
        raw_np[3, 180000] = 104.0
        raw_np[4, 262140] = np.nan
        raw_np[5, :] = np.nan
        raw_np[6, 12345] = np.inf

        raw_mx = mx.array(raw_np, dtype=mx.bfloat16)
        words = (V + 31) // 32
        mask_u32 = mx.array(rng.integers(0, 2**32, size=(B_edge, words), dtype=np.uint32), dtype=mx.uint32)

        got_p = g4k.fused_softcap_argmax_bf16(raw_mx, softcap)
        got_t, got_st = g4k.fused_softcap_argmax_bf16(raw_mx, softcap, collect_telemetry=True)
        got_m, got_stm = g4k.fused_softcap_argmax_bf16(
            raw_mx, softcap, collect_telemetry=True, valid_mask_u32=mask_u32
        )

        # Compare against single-stage reference kernels
        ref_pk = g4k._get_softcap_argmax_plain_kernel(V, V, softcap)
        ref_tk = g4k._get_softcap_argmax_telem_kernel(V, V, softcap, False)
        ref_mk = g4k._get_softcap_argmax_telem_kernel(V, V, softcap, True)
        ref_p = ref_pk(
            inputs=[raw_mx],
            output_shapes=[(B_edge,)],
            output_dtypes=[mx.int32],
            grid=(B_edge * 256, 1, 1),
            threadgroup=(256, 1, 1),
        )[0]
        ref_t, ref_st = ref_tk(  # guard: allow-fp32
            inputs=[raw_mx],
            output_shapes=[(B_edge,), (B_edge, 3)],
            output_dtypes=[mx.int32, mx.float32],
            grid=(B_edge * 256, 1, 1),
            threadgroup=(256, 1, 1),
        )
        ref_m, ref_stm = ref_mk(  # guard: allow-fp32
            inputs=[raw_mx, mask_u32],
            output_shapes=[(B_edge,), (B_edge, 4)],
            output_dtypes=[mx.int32, mx.float32],
            grid=(B_edge * 256, 1, 1),
            threadgroup=(256, 1, 1),
        )
        mx.eval(got_p, got_t, got_st, got_m, got_stm, ref_p, ref_t, ref_st, ref_m, ref_stm)

        assert got_p.tolist() == ref_p.tolist()
        assert got_t.tolist() == ref_t.tolist()
        assert got_m.tolist() == ref_m.tolist()
        assert got_p[1].item() == 137
        assert got_p[2].item() == 512
        assert got_p[3].item() == 180000
        assert got_p[4].item() == -1 and got_p[5].item() == -1 and got_p[6].item() == -1
        good = [0, 1, 2, 3, 7]
        assert float(np.max(np.abs(np.asarray(got_st)[good] - np.asarray(ref_st)[good]))) <= 2e-6
        assert float(np.max(np.abs(np.asarray(got_stm)[good] - np.asarray(ref_stm)[good]))) <= 2e-6
        assert np.all(np.isnan(np.asarray(got_st)[[4, 5, 6]]))

        # 2. Odd V / non-multiple-of-4 stride (scalar fallback inside Split-V)
        raw_odd = mx.array(rng.normal(0.0, 10.0, size=(3, 8195)).astype(np.float32), dtype=mx.bfloat16)
        o_p = g4k.fused_softcap_argmax_bf16(raw_odd, softcap, vocab_limit=8193)
        o_t, o_st = g4k.fused_softcap_argmax_bf16(raw_odd, softcap, vocab_limit=8193, collect_telemetry=True)
        tk_odd = g4k._get_softcap_argmax_telem_kernel(8195, 8193, softcap, False)
        r_t, r_st = tk_odd(  # guard: allow-fp32
            inputs=[raw_odd],
            output_shapes=[(3,), (3, 3)],
            output_dtypes=[mx.int32, mx.float32],
            grid=(3 * 256, 1, 1),
            threadgroup=(256, 1, 1),
        )
        mx.eval(o_p, o_t, o_st, r_t, r_st)
        assert o_p.tolist() == r_t.tolist() and o_t.tolist() == r_t.tolist()
        assert float(np.max(np.abs(np.asarray(o_st) - np.asarray(r_st)))) <= 1e-6

        # 3. Sweep B in {1, 4, 16, 32, 64} at V=262144
        for B_chk in (1, 4, 16, 32, 64):
            x_chk = mx.array(rng.normal(0.0, 8.0, size=(B_chk, V)).astype(np.float32), dtype=mx.bfloat16)
            gp = g4k.fused_softcap_argmax_bf16(x_chk, softcap)
            gt, gst = g4k.fused_softcap_argmax_bf16(x_chk, softcap, collect_telemetry=True)
            rt, rst = ref_tk(  # guard: allow-fp32
                inputs=[x_chk],
                output_shapes=[(B_chk,), (B_chk, 3)],
                output_dtypes=[mx.int32, mx.float32],
                grid=(B_chk * 256, 1, 1),
                threadgroup=(256, 1, 1),
            )
            mx.eval(gp, gt, gst, rt, rst)
            assert gp.tolist() == rt.tolist() and gt.tolist() == rt.tolist()
            gst_np = np.asarray(gst)
            rst_np = np.asarray(rst)
            rel_diff = float(np.max(np.abs(gst_np - rst_np) / np.maximum(1.0, np.abs(rst_np))))
            margin_diff = float(np.max(np.abs(gst_np[:, 2] - rst_np[:, 2])))
            assert rel_diff <= 1e-6 and margin_diff == 0.0
    finally:
        mx.set_default_device(prev)
