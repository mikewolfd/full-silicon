"""Pure-CPU regression tests for fs-l8nf (const_device & spill reductions) and fs-4fkm (metal_mpp_int8 const_device).

Compiles MSL strictly via macOS Metal.framework CPU compiler (`fast_shared.spill_guard`)
with zero GPU dispatches and zero GPU lock acquisition.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

from fast_shared import metal_mpp
from fast_shared import spill_guard as sg


REPO_ROOT = Path(__file__).resolve().parents[3]
_REQUIRES_METAL = pytest.mark.skipif(
    not sg.is_metal_compiler_available(),
    reason="macOS Metal.framework CPU compiler unavailable",
)

_OWNED_APPLE9_KEYS = (
    "fast_shared.xor_trellis_metal::xort_qmv_L14_rn1_bf16",
    "fast_shared.xor_trellis_metal::xort_qmv_L14_rn1_fp16",
    "fast_shared.xor_trellis_metal::xort_qmv_L14_rn2_bf16",
    "fast_shared.xor_trellis_metal::xort_qmv_L14_rn2_fp16",
    "fast_shared.xor_trellis_metal::xort_viterbi_L12",
    "fast_shared.xor_trellis_metal::xort_viterbi_L14",
    "fast_shared.metal_mpp_bf16::mpp_bf16_linear_32x32",
    "fast_shared.metal_mpp_bf16::mpp_bf16_geglu_64x32",
    "fast_shared.weighted_cvp::e8_weighted_cvp_2b",
    "fast_shared.weighted_cvp::e8_weighted_cvp_3b",
    "fast_shared.roofline::probe_mpp_64x64_fp16",
    "fast_shared.roofline::probe_mpp_64x64_bf16",
    "fast_shared.metal_mpp_int8::mpp_qx_i8_k64_bf16_2048",
    "fast_bge_small.gpu::bge_embed_packed_ln_f16",
    "fast_bge_small.gpu::bge_fast_ln_384_f16",
    "fast_bge_small.gpu::bge_final_ln_l2_f32",
    "fast_bge_small.gpu::bge_varlen_fa32_d32_opt",
    "fast_bge_small.gpu::bge_cls_attn_d32_f16",
    "fast_embeddinggemma_2.gpu::emb2_qknr_256_bhld",
    "fast_embeddinggemma_2.gpu::emb2_qknr_512_bhld",
    "fast_embeddinggemma_2.gpu::emb2_fused_res_rms_512_f16",
    "fast_embeddinggemma_2.gpu::emb2_fused_res_add_512_f16",
    "fast_embeddinggemma_2.gpu::emb2_fused_res_rms_sc_512_f16",
    "fast_embeddinggemma_2.gpu::emb2_fused_res_add_sc_512_f16",
    "fast_embeddinggemma_2.gpu::emb2_seg_mean_pool_512_f32",
    "fast_pplx.gpu::pplx_qkv_norm_rope",
)

_OWNED_APPLE10_ONLY_KEYS = (
    "fast_bge_small.gpu::bge_varlen_fa32_mpp_32x64",
    "fast_shared.metal_mpp_int8::mpp_int8_gemm_w8_inline_bf16",
)


def test_metal_mpp_headers_export_const_and_device_load_helpers_cpu() -> None:
    for hdr in (metal_mpp.HEADER_STD, metal_mpp.HEADER_SIMDGROUP, metal_mpp.HEADER_MPP):
        for fn in ("_fs_ld_h4", "_fs_ld_h4_f32", "_fs_ld_f4", "_fs_ld_u4", "_fs_ld_v4"):
            assert f"{fn}(const device" in hdr, f"Missing device overload of {fn}"
            assert f"{fn}(const constant" in hdr, f"Missing constant overload of {fn}"


def test_xor_trellis_headers_export_constant_overloads_cpu() -> None:
    from fast_shared import xor_trellis_metal as xort

    dec_hdr = xort._get_decode_header()
    assert "load_x4(const constant half*" in dec_hdr
    assert "load_x4(const constant bfloat16_t*" in dec_hdr
    assert "load_x4(const constant float*" in dec_hdr
    assert "load_x4_masked(const constant T*" in dec_hdr
    assert "xort_load_u4(const constant uint*" in dec_hdr
    assert "xort_load_h2(const constant half*" in dec_hdr
    assert "xort_load_h2(const constant half2*" in dec_hdr
    assert "xort_load_f4(const constant float*" in xort._VITERBI_HEADER


@_REQUIRES_METAL
def test_all_28_owned_kernels_const_device_and_spill_budgets_cpu() -> None:
    host = sg.detect_host_metal_info()
    modules = [
        "fast_shared.xor_trellis_metal",
        "fast_shared.metal_mpp_bf16",
        "fast_shared.metal_mpp_int8",
        "fast_shared.weighted_cvp",
        "fast_shared.roofline",
        "fast_bge_small.gpu",
        "fast_embeddinggemma_2.gpu",
        "fast_pplx.gpu",
    ]
    before_mods = set(sys.modules)
    try:
        specs = sg.collect_repo_kernels(REPO_ROOT, modules=modules)
    finally:
        # Remove any encoder modules transitively imported while spill_guard stubbed
        # mx.fast.metal_kernel so subsequent GPU tests in the same process get real kernels.
        for mod_name in list(sys.modules):
            if mod_name not in before_mods and mod_name.startswith(
                ("fast_bge_small", "fast_embeddinggemma_2", "fast_pplx")
            ):
                sys.modules.pop(mod_name, None)
    results = sg.audit_kernel_specs(specs, max_workers=4, host_info=host)
    by_key = {r.key: r for r in results}

    expected_keys = list(_OWNED_APPLE9_KEYS)
    if host.gpu_generation in ("apple10", "apple11"):
        expected_keys.extend(_OWNED_APPLE10_ONLY_KEYS)

    for key in expected_keys:
        assert key in by_key, f"Missing audited kernel {key}"
        res = by_key[key]
        assert res.status == "ok", f"{key}: status={res.status} err={res.compile_error}"
        assert res.compile_ok is True
        assert res.const_device_violation is False, f"{key}: const_device error={res.const_device_error}"
        if key == "fast_shared.metal_mpp_bf16::mpp_bf16_geglu_64x32":
            assert res.spill_bytes is not None and res.spill_bytes <= 144, f"{key}: spill={res.spill_bytes}"
        elif key == "fast_bge_small.gpu::bge_varlen_fa32_mpp_32x64":
            assert res.spill_bytes is not None and res.spill_bytes <= 48, f"{key}: spill={res.spill_bytes}"
            assert res.tg_sram_bytes is not None and res.tg_sram_bytes <= 18688, f"{key}: tg={res.tg_sram_bytes}"
        elif key == "fast_shared.xor_trellis_metal::xort_viterbi_L14":
            cap = 112 if host.gpu_generation in ("apple10", "apple11") else 240
            assert res.spill_bytes is not None and res.spill_bytes <= cap, f"{key}: spill={res.spill_bytes}"
        else:
            assert res.spill_bytes == 0, f"{key}: expected 0 B spill, got {res.spill_bytes} B"


@_REQUIRES_METAL
def test_metal_mpp_int8_all_variants_zero_spill_and_const_device_cpu() -> None:
    host = sg.detect_host_metal_info()
    if host.gpu_generation not in ("apple10", "apple11"):
        pytest.skip("metal_mpp_int8 GEMM requires Apple10+ Metal 4 NAX compiler")

    import fast_shared.metal_mpp_int8 as mppi

    for bits in (4, 8):
        for inline_unpack in (True, False):
            for has_bias in (False, True):
                captured: list[dict[str, object]] = []
                orig = mppi.mx.fast.metal_kernel

                def _spy(*args, **kwargs):
                    captured.append({"args": args, "kwargs": kwargs})
                    return orig(*args, **kwargs)

                mppi._GEMM_KERNELS.clear()
                mppi.mx.fast.metal_kernel = _spy
                try:
                    mppi._get_gemm_kernel(
                        bits=bits,
                        k=2048,
                        n=4096,
                        tm=64,
                        tn=64,
                        sgs=4,
                        has_bias=has_bias,
                        out_dtype_name="bf16",
                        inline_weight_unpack=inline_unpack,
                    )
                finally:
                    mppi.mx.fast.metal_kernel = orig
                assert len(captured) == 1
                a = captured[0]["args"]
                kw = captured[0]["kwargs"]
                name = str(a[0]) if len(a) > 0 else str(kw["name"])
                in_names = list(a[1]) if len(a) > 1 else list(kw["input_names"])
                out_names = list(a[2]) if len(a) > 2 else list(kw["output_names"])
                hdr = str(kw.get("header", ""))
                src = str(kw["source"])
                ov = {
                    "x_q": "const device int8_t*",
                    "x_meta": "const device uint*",
                    "wq": "const device uint*",
                    "w_i8": "const device int8_t*",
                    "w_i4": "const device uint*",
                    "w_meta": "const device uint*",
                    "bias": "const device bfloat*",
                    "out": "device bfloat*",
                }
                msl_d = sg.build_standalone_msl(name, hdr, src, in_names, out_names, t_metal="bfloat", buf_overrides=ov)
                msl_c = sg.build_standalone_msl(
                    name, hdr, src, in_names, out_names, t_metal="bfloat", buf_overrides=ov, input_address_space="constant"
                )
                res = sg.compile_and_inspect_msl(msl_d, name, const_msl_source=msl_c)
                assert res.status == "ok", f"{name}: {res.compile_error}"
                assert res.spill_bytes == 0, f"{name}: spill={res.spill_bytes}"
                assert res.const_device_violation is False, f"{name}: {res.const_device_error}"
