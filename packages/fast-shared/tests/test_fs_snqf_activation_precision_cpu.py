"""Pure-CPU tests for `fs-snqf`: SwiGLU/clamped-SwiGLU/GeGLU fast-math NaN safety & opt-in `spill_guard` contracts."""

from __future__ import annotations

from dataclasses import fields
import glob
import os
from pathlib import Path
import re
import shutil
import site
import subprocess
import sys

import pytest

from fast_shared import spill_guard as sg


REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_PATH = REPO_ROOT / "configs" / "metal_spill_baseline.json"

_REQUIRES_METAL = pytest.mark.skipif(
    not sg.is_metal_compiler_available(),
    reason="macOS Metal.framework CPU compiler unavailable",
)


# ---------------------------------------------------------------------------
# Synthetic LLVM Bitcode Helpers (no Metal / MLX needed)
# ---------------------------------------------------------------------------


def _bw_vbr(bits: list[int], val: int, width: int) -> None:
    mask = (1 << (width - 1)) - 1
    cont = 1 << (width - 1)
    while True:
        piece = val & mask
        val >>= width - 1
        if val:
            piece |= cont
        for i in range(width):
            bits.append((piece >> i) & 1)
        if not val:
            break


def _bw_fixed(bits: list[int], val: int, width: int) -> None:
    for i in range(width):
        bits.append((val >> i) & 1)


def _bw_align32(bits: list[int]) -> None:
    rem = len(bits) & 31
    if rem:
        bits.extend([0] * (32 - rem))


def _bw_bytes(bits: list[int]) -> bytes:
    rem = len(bits) & 7
    if rem:
        bits = bits + [0] * (8 - rem)
    out = bytearray(len(bits) // 8)
    for idx, b in enumerate(bits):
        if b:
            out[idx >> 3] |= 1 << (idx & 7)
    return bytes(out)


def _wrap_subblock(block_id: int, aw: int, body: list[int]) -> list[int]:
    padded = list(body)
    _bw_fixed(padded, 0, aw)  # END_BLOCK
    _bw_align32(padded)
    sub_words = len(padded) // 32

    blk: list[int] = []
    _bw_fixed(blk, 1, 2)  # ENTER_SUBBLOCK (root aw=2)
    _bw_vbr(blk, block_id, 8)
    _bw_vbr(blk, aw, 4)
    _bw_align32(blk)
    _bw_fixed(blk, sub_words, 32)
    blk.extend(padded)
    return blk


def _synthetic_strtab_block(payload: bytes) -> list[int]:
    sb: list[int] = []
    aw = 3
    _bw_fixed(sb, 2, aw)  # DEFINE_ABBREV
    _bw_vbr(sb, 2, 5)
    _bw_fixed(sb, 1, 1)
    _bw_vbr(sb, 1, 8)
    _bw_fixed(sb, 0, 1)
    _bw_fixed(sb, 5, 3)  # Blob
    _bw_fixed(sb, 4, aw)  # Record aid=4
    _bw_vbr(sb, len(payload), 6)
    _bw_align32(sb)
    for byte in payload:
        _bw_fixed(sb, byte, 8)
    _bw_align32(sb)
    return _wrap_subblock(23, aw, sb)


def _synthetic_strtab_bc(payload: bytes) -> bytes:
    return b"BC\xc0\xde" + _bw_bytes(_synthetic_strtab_block(payload))


def _synthetic_module_fn_bc(symbols: list[bytes]) -> bytes:
    strtab = bytearray()
    spans: list[tuple[int, int]] = []
    for sym in symbols:
        off = len(strtab)
        strtab.extend(sym)
        spans.append((off, len(sym)))

    mod_body: list[int] = []
    aw = 3
    for off, sz in spans:
        _bw_fixed(mod_body, 3, aw)  # UNABBREV_RECORD
        _bw_vbr(mod_body, 8, 6)  # MODULE_CODE_FUNCTION
        _bw_vbr(mod_body, 2, 6)
        _bw_vbr(mod_body, off, 6)
        _bw_vbr(mod_body, sz, 6)

    root: list[int] = []
    root.extend(_wrap_subblock(8, aw, mod_body))
    root.extend(_synthetic_strtab_block(bytes(strtab)))
    return b"BC\xc0\xde" + _bw_bytes(root)


def _find_llvm_dis() -> str | None:
    found = shutil.which("llvm-dis")
    if found:
        return found
    for pattern in (
        "/opt/homebrew/opt/llvm/bin/llvm-dis",
        "/opt/homebrew/Cellar/llvm/*/bin/llvm-dis",
        "/usr/local/opt/llvm/bin/llvm-dis",
    ):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]
    return None


# ---------------------------------------------------------------------------
# 1. Zero-MLX Import Isolation & Opt-In Contract Defaults
# ---------------------------------------------------------------------------


def test_zero_mlx_import_isolation_and_contract_defaults() -> None:
    """`spill_guard` and `moe_xort_mixed_metal` stay MLX-free; `no_fast_exp` stays opt-in."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    path_entries = [str(src_dir), *site.getsitepackages()]
    code = (
        "import sys\n"
        f"sys.path[:0] = {path_entries!r}\n"
        "import fast_shared.spill_guard as sg\n"
        "import fast_shared.moe_xort_mixed_metal as omx\n"
        "for c in ('no_fast_exp', 'no_fast_fmin', 'no_fast_clamp'):\n"
        "    assert c in sg.VALID_PRECISION_CONTRACTS\n"
        "assert sg.DEFAULT_REPO_PRECISION_CONTRACTS == ('no_fast_tanh',)\n"
        "assert 'no_fast_exp' not in sg.DEFAULT_REPO_PRECISION_CONTRACTS\n"
        "assert 'min(g, limit)' not in omx._OMX_XORT_HEADER\n"
        "assert 'clamp(u, -limit, limit)' not in omx._OMX_XORT_HEADER\n"
        "assert '< -80.0f' in omx._OMX_XORT_HEADER\n"
        "mlx_mods = [k for k in sys.modules if k == 'mlx' or k.startswith('mlx.')]\n"
        "assert not mlx_mods, f'unexpected mlx import: {mlx_mods}'\n"
    )
    env = dict(os.environ)
    env["FAST_SILICON_CPU_ONLY"] = "1"
    proc = subprocess.run(
        [sys.executable, "-S", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Synthetic Bitcode Parsing & Precision Contract Semantics
# ---------------------------------------------------------------------------


def test_synthetic_bitcode_no_fast_exp_fmin_clamp_contracts() -> None:
    """Exact symbol + STRTAB fallback detection for `air.fast_exp*`, `air.fast_clamp*`, `air.fast_fmin*`."""
    # Positional backward compatibility: new fields appended after `fast_tanh_intrinsics`
    fnames = [f.name for f in fields(sg.AirPrecisionMetadata)]
    tanh_idx = fnames.index("fast_tanh_intrinsics")
    assert fnames[tanh_idx + 1 : tanh_idx + 5] == [
        "has_fast_exp",
        "fast_exp_intrinsics",
        "has_fast_clamp",
        "fast_clamp_intrinsics",
    ]

    # Path A: Exact MODULE_CODE_FUNCTION decoding for fast_exp
    for bad_exp in (
        b"air.fast_exp.f32",
        b"air.fast_exp2.f32",
        b"air.fast_exp10.f32",
        b"air.fast_exp.v4f32",
        b"air.fast_exp.f16",
        b"air.fast_exp2.v2f16",
        b"air.fast_exp",
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_module_fn_bc([b"k_user", bad_exp]))
        assert pa.available is True
        assert pa.has_fast_exp is True, f"{bad_exp!r} missed has_fast_exp"
        assert pa.fast_exp_intrinsics == (bad_exp.decode("ascii"),)
        assert "fast_exp" in pa.flags
        assert "strict_ieee" not in pa.flags
        assert pa.to_dict()["has_fast_exp"] is True
        assert pa.to_dict()["fast_exp_intrinsics"] == [bad_exp.decode("ascii")]
        viol, reasons = sg.check_precision_contract(pa, ("no_fast_exp", "strict_ieee"))
        assert set(viol) == {"no_fast_exp", "strict_ieee"}
        assert f"no_fast_exp:has_fast_exp({bad_exp.decode('ascii')})" in reasons

    for ok_exp in (b"air.exp.f32", b"air.exp2.f32", b"air.exp10.f32", b"air.fast_exp_custom", b"air.fast_expm1.f32"):
        pa = sg.parse_air_precision_metadata(_synthetic_module_fn_bc([b"k_user", ok_exp]))
        assert pa.has_fast_exp is False, f"{ok_exp!r} falsely set has_fast_exp"
        assert sg.check_precision_contract(pa, "no_fast_exp") == ([], [])

    # Path A: Exact MODULE_CODE_FUNCTION decoding for fast_clamp
    for bad_clamp in (b"air.fast_clamp.f32", b"air.fast_clamp.v4f32", b"air.fast_clamp.f16", b"air.fast_clamp"):
        pa = sg.parse_air_precision_metadata(_synthetic_module_fn_bc([b"k_user", bad_clamp]))
        assert pa.available is True
        assert pa.has_fast_clamp is True, f"{bad_clamp!r} missed has_fast_clamp"
        assert pa.fast_clamp_intrinsics == (bad_clamp.decode("ascii"),)
        assert "fast_clamp" in pa.flags
        assert "strict_ieee" not in pa.flags
        assert pa.to_dict()["has_fast_clamp"] is True
        assert pa.to_dict()["fast_clamp_intrinsics"] == [bad_clamp.decode("ascii")]
        viol, reasons = sg.check_precision_contract(pa, ("no_fast_clamp", "strict_ieee"))
        assert set(viol) == {"no_fast_clamp", "strict_ieee"}
        assert f"no_fast_clamp:has_fast_clamp({bad_clamp.decode('ascii')})" in reasons

    for ok_clamp in (b"air.clamp.f32", b"air.clamp.s.i32", b"air.clamp.u.i32", b"air.fast_clamp_custom"):
        pa = sg.parse_air_precision_metadata(_synthetic_module_fn_bc([b"k_user", ok_clamp]))
        assert pa.has_fast_clamp is False, f"{ok_clamp!r} falsely set has_fast_clamp"
        assert sg.check_precision_contract(pa, "no_fast_clamp") == ([], [])

    # Path A: Exact MODULE_CODE_FUNCTION decoding for fast_fmin
    for bad_fmin in (b"air.fast_fmin.f32", b"air.fast_fmin3.f32", b"air.fminnm.f32", b"llvm.minnum.f32"):
        pa = sg.parse_air_precision_metadata(_synthetic_module_fn_bc([b"k_user", bad_fmin]))
        assert pa.has_fast_fmin is True
        viol, reasons = sg.check_precision_contract(pa, ("no_fast_fmin", "strict_ieee"))
        assert set(viol) == {"no_fast_fmin", "strict_ieee"}
        assert f"no_fast_fmin:has_fast_fmin({bad_fmin.decode('ascii')})" in reasons

    for ok_fmin in (b"air.fmin.f32", b"air.min.s.i32", b"air.min.u.i32"):
        pa = sg.parse_air_precision_metadata(_synthetic_module_fn_bc([b"k_user", ok_fmin]))
        assert pa.has_fast_fmin is False
        assert sg.check_precision_contract(pa, "no_fast_fmin") == ([], [])

    # Path B: STRTAB-only fallback
    for raw_bytes, attr, expected in (
        (b"air.fast_exp.f3232023.886.1", "fast_exp_intrinsics", ("air.fast_exp.f32",)),
        (b"kair.fast_exp2.v4f32k_next", "fast_exp_intrinsics", ("air.fast_exp2.v4f32",)),
        (b"air.fast_exp10.f16\x00", "fast_exp_intrinsics", ("air.fast_exp10.f16",)),
        (b"air.fast_clamp.f3232023", "fast_clamp_intrinsics", ("air.fast_clamp.f32",)),
        (b"air.fast_clamp.v2f16\x00", "fast_clamp_intrinsics", ("air.fast_clamp.v2f16",)),
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_strtab_bc(raw_bytes))
        assert pa.available is True
        assert getattr(pa, attr) == expected, f"{raw_bytes!r}: got {getattr(pa, attr)!r}"

    # Fail-closed when AIR audit is unavailable
    pa_unavail = sg.AirPrecisionMetadata(available=False)
    for c in ("no_fast_exp", "no_fast_fmin", "no_fast_clamp"):
        assert sg.check_precision_contract(pa_unavail, c) == ([c], ["air_precision_audit_unavailable"])

    # Online softmax (`air.fast_exp2.f32`) MUST NOT be blocked by DEFAULT_REPO_PRECISION_CONTRACTS
    softmax_res = sg.KernelAuditResult(
        key="m::online_softmax_safe_exp2",
        package="fast-shared",
        module="m",
        label="online_softmax_safe_exp2",
        status="ok",
        compile_ok=True,
        spill_bytes=0,
        tg_sram_bytes=0,
        max_threads=1024,
        thread_execution_width=32,
        text_bytes=64,
        const_device_violation=False,
        precision_audit=sg.AirPrecisionMetadata(
            available=True,
            compiled_math_mode="fast",
            has_fast_transcendental=True,
            has_fast_exp=True,
            fast_exp_intrinsics=("air.fast_exp2.f32",),
            declared_intrinsics=("air.fast_exp2.f32",),
            flags=("math:fast", "fast_transcendental", "fast_exp"),
        ),
        precision_contract=sg.DEFAULT_REPO_PRECISION_CONTRACTS,
    )
    assert sg.evaluate_ratchet([softmax_res], mode="strict").passed is True
    assert sg.evaluate_ratchet(
        [softmax_res], mode="baseline", baseline={"apple9": {}}, gpu_generation="apple9"
    ).passed is True


# ---------------------------------------------------------------------------
# 3. Live CPU Metal Compile Tests (Contracts + Online Softmax Non-Blocking)
# ---------------------------------------------------------------------------


@_REQUIRES_METAL
def test_live_cpu_metal_contracts_and_online_softmax_allowed() -> None:
    """Live CPU Metal compile rejects bare exp/min/clamp/maxnum while allowing safe online softmax & fixed activations."""
    msl_bare_exp = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_bare_exp(const device float* g [[buffer(0)]], const device float* u [[buffer(1)]],
                       device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = (g[i] / (1.0f + exp(-g[i]))) * u[i];
}
"""
    r_exp = sg.compile_and_inspect_msl(msl_bare_exp, "k_bare_exp", math_mode="fast", precision_contract="no_fast_exp")
    assert r_exp.status == "ok" and r_exp.precision_audit is not None
    assert r_exp.precision_audit.has_fast_exp is True
    assert "air.fast_exp.f32" in r_exp.precision_audit.fast_exp_intrinsics
    assert sg.evaluate_ratchet([r_exp], mode="strict").passed is False

    # Online softmax `exp2(s - m)` emits `air.fast_exp2.f32` and MUST PASS DEFAULT_REPO_PRECISION_CONTRACTS
    msl_softmax_exp2 = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_softmax(const device float* s [[buffer(0)]], const device float* m [[buffer(1)]],
                      device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = exp2((s[i] - m[i]) * 1.44269504f);
}
"""
    r_sm_default = sg.compile_and_inspect_msl(
        msl_softmax_exp2, "k_softmax", math_mode="fast", precision_contract=sg.DEFAULT_REPO_PRECISION_CONTRACTS
    )
    assert r_sm_default.status == "ok" and r_sm_default.precision_audit is not None
    assert r_sm_default.precision_audit.has_fast_exp is True
    assert "air.fast_exp2.f32" in r_sm_default.precision_audit.fast_exp_intrinsics
    assert sg.evaluate_ratchet([r_sm_default], mode="strict").passed is True
    # Opting into `no_fast_exp` blocks it cleanly
    assert sg.evaluate_ratchet([r_sm_default], mode="strict", precision_contracts={r_sm_default.key: "no_fast_exp"}).passed is False

    # Bare min() and clamp() emit air.fast_fmin.f32 and air.fast_clamp.f32
    msl_bare_clamp = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_bare_clamp(const device float* g [[buffer(0)]], const device float* u [[buffer(1)]],
                         device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float gc = min(g[i], 7.0f);
    float uc = clamp(u[i], -7.0f, 7.0f);
    out[i] = (uc + 1.0f) * (gc / (1.0f + metal::precise::exp(-gc * 1.702f)));
}
"""
    r_bc = sg.compile_and_inspect_msl(
        msl_bare_clamp,
        "k_bare_clamp",
        math_mode="fast",
        precision_contract=("no_fast_fmin", "no_fast_clamp"),
    )
    assert r_bc.status == "ok" and r_bc.precision_audit is not None
    assert r_bc.precision_audit.has_fast_fmin is True
    assert r_bc.precision_audit.has_fast_clamp is True
    v_bc = sg.evaluate_ratchet([r_bc], mode="strict")
    assert v_bc.passed is False
    assert set(v_bc.failures[0]["violated_contracts"]) == {"no_fast_fmin", "no_fast_clamp"}

    # Bit-guarded ordered clamped SwiGLU + metal::precise::exp passes ALL activation contracts with 0 B spill
    msl_fixed_cswiglu = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_fixed_cswiglu(const device float* g_in [[buffer(0)]], const device float* u_in [[buffer(1)]],
                            device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float g = g_in[i];
    float u = u_in[i];
    bool g_ord = (as_type<uint>(g) & 0x7fffffffu) <= 0x7f800000u;
    bool u_ord = (as_type<uint>(u) & 0x7fffffffu) <= 0x7f800000u;
    float gc = (g_ord && (g > 7.0f)) ? 7.0f : g;
    float uc = (u_ord && (u > 7.0f)) ? 7.0f : ((u_ord && (u < -7.0f)) ? -7.0f : u);
    float silu_g = (g_ord && (gc * 1.702f < -80.0f)) ? 0.0f : (gc / (1.0f + metal::precise::exp(-gc * 1.702f)));
    out[i] = (uc + 1.0f) * silu_g;
}
"""
    r_ok = sg.compile_and_inspect_msl(
        msl_fixed_cswiglu,
        "k_fixed_cswiglu",
        math_mode="fast",
        precision_contract=("no_fast_exp", "no_fast_fmin", "no_fast_fmax", "no_fast_clamp", "no_fast_tanh"),
    )
    assert r_ok.status == "ok" and r_ok.spill_bytes == 0 and r_ok.precision_audit is not None
    assert "air.exp.f32" in r_ok.precision_audit.declared_intrinsics
    assert not r_ok.precision_audit.has_fast_exp
    assert not r_ok.precision_audit.has_fast_fmin
    assert not r_ok.precision_audit.has_fast_fmax
    assert not r_ok.precision_audit.has_fast_clamp
    assert sg.evaluate_ratchet([r_ok], mode="strict").passed is True


# ---------------------------------------------------------------------------
# 4. Live Offline Metal Audit Across All 6 Modified Modules + Emb2 Fallbacks
# ---------------------------------------------------------------------------


@_REQUIRES_METAL
def test_live_offline_metal_audit_all_six_modified_modules_and_emb2_fallback() -> None:
    """All 6 modified modules pass baseline ratchet with 0 B new spill and 0 precision contract violations."""
    host_info = sg.detect_host_metal_info()
    baseline = sg.load_baseline(BASELINE_PATH)
    target_modules = [
        "fast_shared.moe_qmv_metal",
        "fast_shared.moe_xort_mixed_metal",
        "fast_shared.e8_lattice",
        "fast_gpt_oss.kernels",
        "fast_pplx.gpu",
        "fast_embeddinggemma_2.gpu",
    ]
    specs = sg.collect_repo_kernels(REPO_ROOT, modules=target_modules)
    assert len(specs) >= 600

    # Confirm activation specs carry the opt-in contracts
    by_key = {s.key: s for s in specs}
    for must_have_act in (
        "fast_shared.moe_qmv_metal::moe_qmv_unif_gu_4b_2048x512",
        "fast_shared.moe_qmv_metal::moe_bt4_gu_qwen4_q4",
        "fast_shared.moe_xort_mixed_metal::omx_xort_fgu_L12_mxfp4_clamped_swiglu_split_bf16",
        "fast_shared.moe_xort_mixed_metal::omx_xort_fgu_L12_mxfp4_swiglu_split_bf16",
        "fast_shared.e8_lattice::e8_swiglu_fwht64_bf16",
        "fast_gpt_oss.kernels::moe_batch_gu_unified",
        "fast_gpt_oss.kernels::moe_gu_swiglu_nax_bm32_bn16",
        "fast_pplx.gpu::pplx_conv_silu_qknorm",
        "fast_pplx.gpu::pplx_gated_rms_norm_f32",
        "fast_pplx.gpu::pplx_swiglu_split_x4",
    ):
        assert must_have_act in by_key, f"Missing expected spec: {must_have_act}"
        for c in ("no_fast_exp", "no_fast_fmin", "no_fast_fmax", "no_fast_clamp"):
            assert c in by_key[must_have_act].precision_contract, f"{must_have_act} missing {c}"

    results = sg.audit_kernel_specs(specs, max_workers=8, host_info=host_info)
    verdict = sg.evaluate_ratchet(
        results,
        mode="baseline",
        baseline=baseline,
        gpu_generation=host_info.gpu_generation,
    )
    assert verdict.passed is True, verdict.failures
    assert verdict.compile_error_count == 0
    assert verdict.precision_contract_violation_count == 0
    assert verdict.failures == []

    # Also directly verify the fallback EmbeddingGemma-2 Metal 4 kernels (`emb2_geglu_tanh64`, `emb2_pg_tanh64`)
    if host_info.supports_metal4:
        from fast_embeddinggemma_2 import gpu as emb2_gpu

        orig_src = emb2_gpu.make_mpp_gemm_source
        orig_mm = emb2_gpu.make_mpp_matmul_kernel
        orig_mk = emb2_gpu.mx.fast.metal_kernel
        try:
            emb2_gpu.make_mpp_gemm_source = None
            emb2_gpu.make_mpp_matmul_kernel = lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("force fallback"))
            emb2_gpu.mx.fast.metal_kernel = lambda **kw: kw
            k_fb_g, k_fb_p, ok_fb = emb2_gpu._probe_tanh_mpp_kernels({"metal4": True, "macos_version": (26, 2)})
        finally:
            emb2_gpu.make_mpp_gemm_source = orig_src
            emb2_gpu.make_mpp_matmul_kernel = orig_mm
            emb2_gpu.mx.fast.metal_kernel = orig_mk

        assert ok_fb is True
        for rec in (k_fb_g, k_fb_p):
            assert "clamp(" not in rec["source"]
            assert "exp2(" not in rec["source"]
            assert "metal::precise::tanh(inner)" in rec["source"]
            msl = sg.build_standalone_msl(
                rec["name"],
                rec["header"],
                rec["source"],
                rec["input_names"],
                rec["output_names"],
                t_metal="half",
                buf_overrides={
                    "A": "const device half*",
                    "B": "const device half*",
                    "PLI": "const device half*",
                    "C": "device half*",
                },
            )
            res = sg.compile_and_inspect_msl(
                msl,
                rec["name"],
                math_mode="fast",
                precision_contract=("no_fast_exp", "no_fast_fmin", "no_fast_fmax", "no_fast_clamp", "no_fast_tanh"),
            )
            assert res.status == "ok" and res.precision_audit is not None
            assert "air.tanh.f32" in res.precision_audit.declared_intrinsics
            assert not res.precision_audit.has_fast_exp
            assert not res.precision_audit.has_fast_clamp
            assert not res.precision_audit.has_fast_tanh
            assert not res.precision_audit.has_fast_fmin
            assert not res.precision_audit.has_fast_fmax
            viol, reasons = sg.check_precision_contract(res.precision_audit, res.precision_contract)
            assert viol == [] and reasons == []


# ---------------------------------------------------------------------------
# 5. Live `llvm-dis` AIR Verification of Guarded `fdiv` + Zero Reassociation
# ---------------------------------------------------------------------------


@_REQUIRES_METAL
def test_air_disassembly_proves_fdiv_reassociation_broken_on_production_kernels() -> None:
    """Disassemble compiled AIR of `moe_qmv_metal`, `moe_xort_mixed_metal`, and `fast_gpt_oss` activation kernels."""
    llvm_dis = _find_llvm_dis()
    if llvm_dis is None:
        pytest.skip("llvm-dis binary not available on host")

    host_info = sg.detect_host_metal_info()
    bridge = sg._get_bridge()
    specs = sg.collect_repo_kernels(
        REPO_ROOT,
        modules=[
            "fast_shared.moe_qmv_metal",
            "fast_shared.moe_xort_mixed_metal",
            "fast_gpt_oss.kernels",
        ],
    )
    by_key = {s.key: s for s in specs}
    targets = [
        ("fast_shared.moe_qmv_metal::moe_qmv_unif_gu_4b_2048x512", False),
        ("fast_shared.moe_xort_mixed_metal::omx_xort_fgu_L12_mxfp4_clamped_swiglu_split_bf16", False),
        ("fast_gpt_oss.kernels::moe_batch_gu_unified", True),
    ]

    forbidden_ir_tokens = (
        "@air.fast_exp",
        "@air.fast_fmin",
        "@air.fast_fmax",
        "@air.fast_clamp",
        "@llvm.maxnum",
        "@llvm.minnum",
    )

    for key, needs_m4 in targets:
        if needs_m4 and not host_info.supports_metal4:
            continue
        sp = by_key[key]
        fn = "k_" + re.sub(r"[^A-Za-z0-9_]", "_", sp.label)
        msl = sg.build_standalone_msl(
            fn,
            sp.header,
            sp.source,
            sp.input_names,
            sp.output_names,
            t_metal=sp.t_metal,
            template_defs=sp.template_defs,
            buf_overrides=sp.buf_overrides,
            atomic_outputs=sp.atomic_outputs,
        )
        lang_ver = sg._MTL_LANG_VERSION_4_0 if ("<MetalPerformancePrimitives/" in msl) else None
        out = bridge.compile_to_archive(msl, fn, math_mode=sp.math_mode, language_version=lang_ver)
        assert out.get("ok") is True, f"{key} failed compile: {out}"
        arch = out["archive_bytes"]
        agx = sg.parse_agx_binary_metadata(arch)
        assert agx.stack_spill_bytes == 0, f"{key} spilled {agx.stack_spill_bytes} B"

        bcs = sg._extract_metallib_bitcodes(arch)
        assert bcs, f"No AIR bitcodes extracted for {key}"
        ir_parts: list[str] = []
        for bc in bcs:
            proc = subprocess.run([llvm_dis, "-", "-o", "-"], input=bc, capture_output=True, check=False)
            assert proc.returncode == 0, f"llvm-dis failed on {key}: {proc.stderr.decode()}"
            ir_parts.append(proc.stdout.decode("utf-8", errors="replace"))
        ir = "\n".join(ir_parts)

        for tok in forbidden_ir_tokens:
            assert tok not in ir, f"Forbidden fast intrinsic {tok} found in AIR of {key}"
        assert "@air.exp.f32" in ir, f"Missing precise @air.exp.f32 in {key}"
        assert "-8.000000e+01" in ir, f"Missing -80.0f negative-gate floor in {key}"
        assert "2139095041" in ir, f"Missing bit-level NaN-ordered guard (0x7f800000+1) in {key}"

        # Every fdiv in these activation epilogues must be inside a guarded block feeding a `phi ... [ %div, ... ], [ 0.0, ... ]`
        lines = ir.splitlines()
        fdiv_idxs = [i for i, ln in enumerate(lines) if "fdiv " in ln]
        assert fdiv_idxs, f"Expected guarded fdiv in {key}"
        for idx in fdiv_idxs:
            window_after = "\n".join(lines[idx : min(len(lines), idx + 8)])
            assert "phi " in window_after and "0.000000e+00" in window_after, (
                f"fdiv in {key} was not guarded by a 0.0f phi barrier (possible fast-math reassociation):\n{window_after}"
            )
