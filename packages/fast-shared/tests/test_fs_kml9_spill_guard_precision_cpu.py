"""Pure-CPU tests for `fs-kml9` Part A: `atoms`-style blocking Metal AIR precision contracts in `spill_guard`."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from fast_shared import spill_guard as sg


REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_PATH = REPO_ROOT / "configs" / "metal_spill_baseline.json"

_REQUIRES_METAL = pytest.mark.skipif(
    not sg.is_metal_compiler_available(),
    reason="macOS Metal.framework CPU compiler unavailable",
)


# ---------------------------------------------------------------------------
# Synthetic LLVM Bitcode Helpers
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
    # DEFINE_ABBREV (aid=2): [Lit(1), Blob]
    _bw_fixed(sb, 2, aw)
    _bw_vbr(sb, 2, 5)
    _bw_fixed(sb, 1, 1)
    _bw_vbr(sb, 1, 8)
    _bw_fixed(sb, 0, 1)
    _bw_fixed(sb, 5, 3)  # blob
    # Record aid=4 + VBR6(len) + align32 + raw bytes + align32
    _bw_fixed(sb, 4, aw)
    _bw_vbr(sb, len(payload), 6)
    _bw_align32(sb)
    for byte in payload:
        _bw_fixed(sb, byte, 8)
    _bw_align32(sb)
    return _wrap_subblock(23, aw, sb)


def _synthetic_strtab_bc(payload: bytes) -> bytes:
    return b"BC\xc0\xde" + _bw_bytes(_synthetic_strtab_block(payload))


def _synthetic_module_fn_bc(symbols: list[bytes]) -> bytes:
    """Build synthetic LLVM bitcode with MODULE_BLOCK (bid=8, MODULE_CODE_FUNCTION=8) + STRTAB (bid=23)."""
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
        _bw_vbr(mod_body, 2, 6)  # 2 ops: [strtab_offset, strtab_size]
        _bw_vbr(mod_body, off, 6)
        _bw_vbr(mod_body, sz, 6)

    root: list[int] = []
    root.extend(_wrap_subblock(8, aw, mod_body))
    root.extend(_synthetic_strtab_block(bytes(strtab)))
    return b"BC\xc0\xde" + _bw_bytes(root)


# ---------------------------------------------------------------------------
# 1. Exact MODULE_CODE_FUNCTION + Boundary-Safe STRTAB Fallback Tests
# ---------------------------------------------------------------------------


def test_exact_module_code_function_symbol_decoding_and_strtab_fallback() -> None:
    """`air.fast_fmax`/`air.fmax`/`air.fmaxnm`/`llvm.maxnum` NEVER trip `has_explicit_fma`, and fast fmax/fmin block `strict_ieee`."""
    # Path A: Exact MODULE_CODE_FUNCTION + STRTAB decoding (even with adjacent non-NUL-terminated symbols!)
    bc_mod_fmax = _synthetic_module_fn_bc([b"k_user", b"air.fast_fmax.f32", b"air.fmax.f32", b"32023.886.1"])
    pa_mod = sg.parse_air_precision_metadata(bc_mod_fmax)
    assert pa_mod.available is True
    assert pa_mod.declared_intrinsics == ("air.fast_fmax.f32", "air.fmax.f32")
    assert pa_mod.has_explicit_fma is False
    assert pa_mod.has_fast_fmax is True
    assert pa_mod.fast_fmax_intrinsics == ("air.fast_fmax.f32",)
    assert "explicit_fma" not in pa_mod.flags
    assert "fast_fmax" in pa_mod.flags
    assert "strict_ieee" not in pa_mod.flags

    # Exact MODULE_CODE_FUNCTION with air.fmax.f32 only (metal::precise::fmax) -> no explicit_fma, no fast_fmax
    pa_prec = sg.parse_air_precision_metadata(_synthetic_module_fn_bc([b"k_user", b"air.fmax.f32"]))
    assert pa_prec.has_explicit_fma is False
    assert pa_prec.has_fast_fmax is False
    assert pa_prec.declared_intrinsics == ("air.fmax.f32",)
    assert "strict_ieee" in pa_prec.flags

    # Exact MODULE_CODE_FUNCTION with true FMA + FP16 transcendental
    pa_mod_fma = _synthetic_module_fn_bc([b"k_user", b"air.fma.f32", b"air.exp.v2f16"])
    pa_fma = sg.parse_air_precision_metadata(pa_mod_fma)
    assert pa_fma.has_explicit_fma is True
    assert pa_fma.has_fast_fmax is False
    assert pa_fma.has_fp16_transcendental is True
    assert pa_fma.fp16_transcendentals == ("air.exp.v2f16",)
    assert "strict_ieee" not in pa_fma.flags

    # Exact MODULE_CODE_FUNCTION with anonymous function (sz == 0) is allowed cleanly
    mod_anon: list[int] = []
    aw = 3
    for off, sz in ((0, 0), (0, 6), (6, 11)):
        _bw_fixed(mod_anon, 3, aw)
        _bw_vbr(mod_anon, 8, 6)  # MODULE_CODE_FUNCTION
        _bw_vbr(mod_anon, 2, 6)
        _bw_vbr(mod_anon, off, 6)
        _bw_vbr(mod_anon, sz, 6)
    bc_anon = b"BC\xc0\xde" + _bw_bytes(
        _wrap_subblock(8, aw, mod_anon) + _synthetic_strtab_block(b"k_userair.fma.f32")
    )
    pa_anon = sg.parse_air_precision_metadata(bc_anon)
    assert pa_anon.available is True
    assert pa_anon.has_explicit_fma is True
    assert pa_anon.declared_intrinsics == ("air.fma.f32",)

    # Finding 4a: Truncated or oversized MODULE_CODE_FUNCTION spans MUST fail closed (available=False)
    for bad_off, bad_sz in ((0, 99), (15, 5), (0, 5000)):
        mod_bad: list[int] = []
        _bw_fixed(mod_bad, 3, aw)
        _bw_vbr(mod_bad, 8, 6)
        _bw_vbr(mod_bad, 2, 6)
        _bw_vbr(mod_bad, bad_off, 6)
        _bw_vbr(mod_bad, bad_sz, 6)
        bc_bad = b"BC\xc0\xde" + _bw_bytes(
            _wrap_subblock(8, aw, mod_bad) + _synthetic_strtab_block(b"air.fast_fmax.f32")
        )
        pa_bad = sg.parse_air_precision_metadata(bc_bad)
        assert pa_bad.available is False, f"Truncated/oversized span ({bad_off}, {bad_sz}) failed open!"

    # Path B: STRTAB-only fallback (no MODULE_CODE_FUNCTION records)
    for bad_fmax in (
        b"air.fast_fmax.f3232023.886.1",
        b"air.fmaxnm.f32\x00",
        b"llvm.maxnum.f32\x00",
        b"air.fast_fmax3.f32\x00",
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_strtab_bc(bad_fmax))
        assert pa.available is True
        assert pa.has_explicit_fma is False, f"{bad_fmax!r} falsely set has_explicit_fma"
        assert pa.has_fast_fmax is True, f"{bad_fmax!r} missed has_fast_fmax"
        assert "explicit_fma" not in pa.flags
        assert "fast_fmax" in pa.flags
        assert "strict_ieee" not in pa.flags

    for bad_fmin in (
        b"air.fast_fmin.f3232023.886.1",
        b"air.fminnm.f32\x00",
        b"llvm.minnum.f32\x00",
        b"air.fast_fmin3.f32\x00",
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_strtab_bc(bad_fmin))
        assert pa.has_explicit_fma is False
        assert pa.has_fast_fmin is True, f"{bad_fmin!r} missed has_fast_fmin"
        assert "fast_fmin" in pa.flags
        assert "strict_ieee" not in pa.flags

    # air.fmax.f32 in STRTAB-only fallback must NOT trip explicit_fma or fast_fmax
    pa_fmax_st = sg.parse_air_precision_metadata(_synthetic_strtab_bc(b"air.fmax.f32\x00"))
    assert pa_fmax_st.has_explicit_fma is False
    assert pa_fmax_st.has_fast_fmax is False

    # True FMA symbols MUST still set has_explicit_fma=True and has_fast_fmax=False
    for fma_sym in (
        b"kair.fma.f3232023",
        b"air.fast_fma.f32\x00",
        b"air.fast_fma\x00",
        b"llvm.fma.v4f32\x00",
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_strtab_bc(fma_sym))
        assert pa.has_explicit_fma is True, f"{fma_sym!r} missed has_explicit_fma"
        assert pa.has_fast_fmax is False, f"{fma_sym!r} falsely set has_fast_fmax"
        assert "explicit_fma" in pa.flags

    # Legacy test payload remains 100% compatible
    pa_legacy = sg.parse_air_precision_metadata(
        _synthetic_strtab_bc(b"air.fast_max\x00air.fast_fabs\x00air.fast_clamp\x00air.fast_fma\x00")
    )
    assert pa_legacy.has_fast_transcendental is False
    assert pa_legacy.has_explicit_fma is True


def test_fp16_transcendental_narrowing_detection() -> None:
    """`.f16` / `.vNf16` transcendentals are detected (incl. letter- & digit-adjacent STRTAB) and block `strict_ieee`."""
    for sym in (
        b"kair.exp.f1632023",
        b"air.exp.f16air.log.f32",
        b"air.exp.f16k_user",
        b"air.fast_exp.v2f16k_user",
        b"air.log.f16_next",
        b"air.log.f16\x00",
        b"air.fast_exp2.f16\x00",
        b"air.tanh.v2f16\x00",
        b"air.rsqrt.v4f16\x00",
        b"llvm.sin.f16\x00",
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_strtab_bc(sym))
        assert pa.has_fp16_transcendental is True, f"{sym!r} missed has_fp16_transcendental"
        assert "fp16_transcendental" in pa.flags
        assert "strict_ieee" not in pa.flags

    for clean_sym in (
        b"kair.exp.f3232023",
        b"air.log.f32\x00",
        b"air.exp.bf16\x00",
        b"air.exp.v4bf16\x00",
        b"air.fma.f16\x00",
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_strtab_bc(clean_sym))
        assert pa.has_fp16_transcendental is False, f"{clean_sym!r} false-triggered has_fp16_transcendental"


def test_strict_ieee_checks_all_fmf_flags_and_positional_compat() -> None:
    """Finding 5 & 8: `strict_ieee` rejects every non-IEEE FMF flag; new fields sit at the end of `AirPrecisionMetadata`."""
    # Every single FMF relaxation must fail `strict_ieee` individually
    for field_name in (
        "fp_no_nans",
        "fp_no_infs",
        "fp_no_signed_zeros",
        "fp_allow_reciprocal",
        "fp_approx_func",
        "fp_unsafe_algebra",
    ):
        pa = sg.AirPrecisionMetadata(
            available=True,
            compiled_math_mode="safe",
            **{field_name: True},
        )
        violated, reasons = sg.check_precision_contract(pa, "strict_ieee")
        assert violated == ["strict_ieee"], f"{field_name}=True failed to violate strict_ieee"
        assert any(field_name in r for r in reasons), f"Missing {field_name} reason: {reasons}"

    # Verify parse_air_precision_metadata omits `strict_ieee` when a single FMF bit (e.g. arcp=0x10) is present
    fn_arcp: list[int] = []
    _bw_fixed(fn_arcp, 3, 3)  # UNABBREV_RECORD
    _bw_vbr(fn_arcp, 34, 6)  # FUNC_CODE_INST_CALL
    _bw_vbr(fn_arcp, 3, 6)
    _bw_vbr(fn_arcp, 0, 6)
    _bw_vbr(fn_arcp, 1 << 17, 6)  # CALL_FMF_BIT
    _bw_vbr(fn_arcp, 0x10, 6)  # ALLOW_RECIPROCAL only
    bc_arcp = b"BC\xc0\xde" + _bw_bytes(_wrap_subblock(12, 3, fn_arcp))
    pa_arcp = sg.parse_air_precision_metadata(bc_arcp)
    assert pa_arcp.available is True
    assert pa_arcp.fp_allow_reciprocal is True
    assert "strict_ieee" not in pa_arcp.flags
    assert sg.check_precision_contract(pa_arcp, "strict_ieee")[0] == ["strict_ieee"]

    # Metal unconditionally emits `air.compile.denorms_disable` even under `MTLMathModeSafe`;
    # verify it is surfaced in `denorms_disabled` / `flags` without falsely breaking `strict_ieee`.
    md_denorm: list[int] = []
    for raw_flag in (b"air.compile.fast_math_disable", b"air.compile.denorms_disable"):
        _bw_fixed(md_denorm, 3, 3)
        _bw_vbr(md_denorm, 1, 6)
        _bw_vbr(md_denorm, len(raw_flag), 6)
        for ch in raw_flag:
            _bw_vbr(md_denorm, ch, 6)
    bc_denorm = b"BC\xc0\xde" + _bw_bytes(_wrap_subblock(15, 3, md_denorm))
    pa_denorm = sg.parse_air_precision_metadata(bc_denorm)
    assert pa_denorm.available is True
    assert pa_denorm.compiled_math_mode == "safe"
    assert pa_denorm.denorms_disabled is True
    assert "denorms_disable" in pa_denorm.flags
    assert "strict_ieee" in pa_denorm.flags
    assert sg.check_precision_contract(pa_denorm, "strict_ieee") == ([], [])

    # Positional backward compatibility: new fields appended after `hints`
    from dataclasses import fields

    fnames = [f.name for f in fields(sg.AirPrecisionMetadata)]
    hints_idx = fnames.index("hints")
    assert hints_idx < fnames.index("has_fast_fmax")
    assert fnames[hints_idx + 1 : hints_idx + 8] == [
        "has_fast_fmax",
        "has_fast_fmin",
        "has_fp16_transcendental",
        "fast_fmax_intrinsics",
        "fast_fmin_intrinsics",
        "fp16_transcendentals",
        "declared_intrinsics",
    ]


# ---------------------------------------------------------------------------
# 2. Exact Kahan `log1p` Stub Injection & Numerical Parity
# ---------------------------------------------------------------------------


def _kahan_log1p_f32_sim(x: float) -> float:
    """Bit-accurate FP32 Python/NumPy simulation of `spill_guard.KAHAN_LOG1P_MSL`."""
    with np.errstate(divide="ignore", invalid="ignore"):
        xf = np.float32(x)
        one = np.float32(1.0)
        u = np.float32(one + xf)
        if u == one:
            return float(xf)
        if u == xf:
            return float(np.log(u, dtype=np.float32))
        denom = np.float32(u - one)
        ratio = np.float32(xf / denom)
        return float(np.float32(np.log(u, dtype=np.float32) * ratio))


def test_kahan_log1p_stub_replaces_barron_collapsing_stub() -> None:
    """Verify `build_standalone_msl` injects exact Kahan `log1p` (<= 2 ULP vs naive 100% Barron collapse)."""
    src = "uint i = thread_position_in_grid.x; out[i] = log1p(x[i]);"
    msl = sg.build_standalone_msl("k_log1p", "", src, ("x",), ("out",), t_metal="float")

    assert "return metal::log(1.0f + x);" not in msl
    assert "if (u == 1.0f) return x;" in msl
    assert "if (u == x) return metal::precise::log(u);" in msl
    assert "metal::precise::log(u) * (x / (u - 1.0f))" in msl

    # Custom user-provided log1p header is never duplicated
    custom_hdr = "#include <metal_stdlib>\nusing namespace metal;\ninline float log1p(float x) { return x; }\n"
    msl_custom = sg.build_standalone_msl("k_log1p", custom_hdr, src, ("x",), ("out",), t_metal="float")
    assert msl_custom.count("log1p(float x)") == 1

    # Numerical parity across Barron collapse, Sterbenz cancellation, normal, huge, and edge cases
    for x in (1e-12, 1e-10, -1e-10, 1e-7, 1e-5, -1e-5, 1e-3, 0.5, -0.5, 10.0, 1e20):
        ref = math.log1p(x)
        got = _kahan_log1p_f32_sim(x)
        ulp_tol = max(2.0 * abs(float(np.spacing(np.float32(ref)))), 1e-37)
        assert abs(got - ref) <= ulp_tol, f"x={x}: got={got}, ref={ref}"

    # Confirm naive `log(1.0f + x)` suffers 100% Barron collapse at x = 1e-10 while Kahan is exact
    x_barron = np.float32(1e-10)
    naive = float(np.log(np.float32(np.float32(1.0) + x_barron), dtype=np.float32))
    assert naive == 0.0
    assert abs(_kahan_log1p_f32_sim(float(x_barron)) - math.log1p(float(x_barron))) <= 1e-17

    # Edge cases: -0.0, +inf, -1.0, -2.0, NaN
    neg_zero = _kahan_log1p_f32_sim(-0.0)
    assert neg_zero == 0.0 and math.copysign(1.0, neg_zero) == -1.0
    assert math.isinf(_kahan_log1p_f32_sim(float("inf"))) and _kahan_log1p_f32_sim(float("inf")) > 0
    assert math.isinf(_kahan_log1p_f32_sim(-1.0)) and _kahan_log1p_f32_sim(-1.0) < 0
    assert math.isnan(_kahan_log1p_f32_sim(-2.0))
    assert math.isnan(_kahan_log1p_f32_sim(float("nan")))


# ---------------------------------------------------------------------------
# 3. Fail-Closed Contract Validation & Non-Contract Zero-FP Semantics
# ---------------------------------------------------------------------------


def test_precision_contract_fail_closed_validation_and_zero_false_positives() -> None:
    """Unknown contract names raise ValueError; unavailable AIR fails closed; non-contract kernels pass."""
    with pytest.raises(ValueError, match="Unknown precision_contract"):
        sg.normalize_precision_contract("strict_iee_typo")
    with pytest.raises(ValueError, match="precision_contract"):
        sg.normalize_precision_contract(b"strict_ieee")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown precision_contract"):
        sg.evaluate_ratchet([], precision_contracts={"k": "not_a_real_contract"})
    with pytest.raises(ValueError, match="Unknown precision_contract"):
        sg.KernelAuditSpec(key="m::k", package="fast-shared", module="m", label="k", precision_contract=("bad",))
    with pytest.raises(ValueError, match="Unknown precision_contract"):
        sg.compile_and_inspect_msl(sg.SYNTHETIC_ZERO_SPILL_MSL, "ctrl_zero_spill", precision_contract="bogus")

    # Unavailable AIR audit MUST fail closed when a contract is opted in
    unavail_res = sg.KernelAuditResult(
        key="m::k_unavail",
        package="fast-shared",
        module="m",
        label="k_unavail",
        status="ok",
        compile_ok=True,
        spill_bytes=0,
        tg_sram_bytes=0,
        max_threads=1024,
        thread_execution_width=32,
        text_bytes=64,
        const_device_violation=False,
        precision_audit=sg.AirPrecisionMetadata(available=False),
        precision_contract=("strict_ieee",),
    )
    v_unavail = sg.evaluate_ratchet([unavail_res], mode="strict")
    assert v_unavail.passed is False
    assert v_unavail.precision_contract_violation_count == 1
    assert v_unavail.failures[0]["kind"] == "precision_contract_violation"
    assert v_unavail.failures[0]["reasons"] == ["air_precision_audit_unavailable"]
    assert v_unavail.to_dict()["precision_contract_violation_count"] == 1
    assert unavail_res.to_dict()["precision_contract"] == ["strict_ieee"]

    rep_unavail = sg.format_audit_report(
        [unavail_res],
        v_unavail,
        host_info=sg.HostMetalInfo(True, "Apple M4 Pro", "apple9", "26.6", True, False),
    )
    assert "precision_contract viol: 1" in rep_unavail
    assert "FAIL [precision_contract:strict_ieee] m::k_unavail" in rep_unavail

    # Non-contract kernel with fast_fmax, reassoc, and fp16_transcendental MUST NOT fail (0 false positives)
    fast_non_contract = sg.KernelAuditResult(
        key="m::k_fast_normal",
        package="fast-shared",
        module="m",
        label="k_fast_normal",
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
            fp_contract_allowed=True,
            fp_reassociate_allowed=True,
            has_fast_fmax=True,
            has_fp16_transcendental=True,
            fast_fmax_intrinsics=("air.fast_fmax.f32",),
            fp16_transcendentals=("air.exp.f16",),
        ),
        precision_contract=(),
    )
    assert sg.evaluate_ratchet([fast_non_contract], mode="strict").passed is True
    assert sg.evaluate_ratchet(
        [fast_non_contract], mode="baseline", baseline={"apple9": {}}, gpu_generation="apple9"
    ).passed is True

    # Adding an external precision_contracts override blocks in BOTH strict and baseline modes
    for mode, base in (("strict", None), ("baseline", {"apple9": {}})):
        v_ext = sg.evaluate_ratchet(
            [fast_non_contract],
            mode=mode,
            baseline=base,
            gpu_generation="apple9",
            precision_contracts={"m::k_fast_normal": ("no_fast_fmax", "no_fp16_transcendental")},
        )
        assert v_ext.passed is False
        assert v_ext.precision_contract_violation_count == 1
        assert v_ext.failures[0]["violated_contracts"] == ["no_fast_fmax", "no_fp16_transcendental"]


# ---------------------------------------------------------------------------
# 4. Live CPU `MTLBinaryArchive` Verification (0 GPU Locks)
# ---------------------------------------------------------------------------


@_REQUIRES_METAL
def test_live_cpu_metal_precision_contracts_and_fixes() -> None:
    """Compile real MSL kernels on CPU (`MTLBinaryArchive`, 0 GPU locks) and prove all 4 fixes + blocking contracts."""
    msl_max = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_max(const device float* a [[buffer(0)]], const device float* b [[buffer(1)]],
                  device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = max(a[i], b[i]);
}
"""
    msl_min = msl_max.replace("max(a[i], b[i])", "min(a[i], b[i])").replace("k_max", "k_min")
    msl_precise_fmax = msl_max.replace("max(a[i], b[i])", "metal::precise::fmax(a[i], b[i])")
    msl_nan_prop_max = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_nan_max(const device float* a [[buffer(0)]], const device float* b [[buffer(1)]],
                      device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float x = a[i], y = b[i];
    out[i] = (isnan(x) || isnan(y)) ? NAN : ((x > y) ? x : y);
}
"""
    msl_real_fma = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_fma(const device float* a [[buffer(0)]], const device float* b [[buffer(1)]],
                  const device float* c [[buffer(2)]], device float* out [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    out[i] = fma(a[i], b[i], c[i]);
}
"""
    msl_half_exp = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_hexp(const device half* a [[buffer(0)]], device half* out [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    out[i] = exp(a[i]);
}
"""
    msl_half_promoted_exp = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_hexp_f32(const device half* a [[buffer(0)]], device half* out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    out[i] = half(metal::precise::exp(float(a[i])));
}
"""
    msl_log1p_body = "uint i = thread_position_in_grid.x; out[i] = log1p(x[i]);"
    msl_log1p_safe = sg.build_standalone_msl(
        "k_log1p_safe",
        "#include <metal_stdlib>\nusing namespace metal;\n#pragma clang fp contract(off) reassociate(off)\n",
        msl_log1p_body,
        ("x",),
        ("out",),
        t_metal="float",
    )
    msl_log1p_fast = sg.build_standalone_msl(
        "k_log1p_fast",
        "",
        msl_log1p_body,
        ("x",),
        ("out",),
        t_metal="float",
    )

    # 1. metal::max compiles to air.fast_fmax.f32 even under safe mode -> never trips explicit_fma, blocks strict_ieee & no_fast_fmax
    r_max_safe = sg.compile_and_inspect_msl(
        msl_max, "k_max", math_mode="safe", precision_contract=("strict_ieee", "no_fast_fmax")
    )
    assert r_max_safe.status == "ok" and r_max_safe.precision_audit is not None
    assert r_max_safe.precision_audit.has_explicit_fma is False
    assert r_max_safe.precision_audit.has_fast_fmax is True
    assert "air.fast_fmax.f32" in r_max_safe.precision_audit.fast_fmax_intrinsics
    assert "strict_ieee" not in r_max_safe.precision_flags
    v_max_fail = sg.evaluate_ratchet([r_max_safe], mode="strict")
    assert v_max_fail.passed is False
    assert v_max_fail.precision_contract_violation_count == 1
    assert set(v_max_fail.failures[0]["violated_contracts"]) == {"strict_ieee", "no_fast_fmax"}

    # metal::min under safe mode emits air.fast_fmin.f32 -> blocks strict_ieee
    r_min_safe = sg.compile_and_inspect_msl(msl_min, "k_min", math_mode="safe", precision_contract="strict_ieee")
    assert r_min_safe.status == "ok" and r_min_safe.precision_audit is not None
    assert r_min_safe.precision_audit.has_fast_fmin is True
    assert "strict_ieee" not in r_min_safe.precision_flags
    assert sg.evaluate_ratchet([r_min_safe], mode="strict").passed is False

    # Compliant NaN-propagating max passes BOTH strict_ieee and no_fast_fmax
    r_nan_max = sg.compile_and_inspect_msl(
        msl_nan_prop_max, "k_nan_max", math_mode="safe", precision_contract=("strict_ieee", "no_fast_fmax")
    )
    assert r_nan_max.precision_audit is not None
    assert r_nan_max.precision_audit.has_fast_fmax is False
    assert r_nan_max.precision_audit.has_explicit_fma is False
    assert "strict_ieee" in r_nan_max.precision_flags
    assert sg.evaluate_ratchet([r_nan_max], mode="strict").passed is True

    # metal::precise::fmax emits air.fmax.f32 -> passes no_fast_fmax and never trips explicit_fma
    r_prec_fmax = sg.compile_and_inspect_msl(
        msl_precise_fmax, "k_max", math_mode="safe", precision_contract="no_fast_fmax"
    )
    assert r_prec_fmax.precision_audit is not None
    assert r_prec_fmax.precision_audit.has_explicit_fma is False
    assert r_prec_fmax.precision_audit.has_fast_fmax is False
    assert "air.fmax.f32" in r_prec_fmax.precision_audit.declared_intrinsics
    assert sg.evaluate_ratchet([r_prec_fmax], mode="strict").passed is True

    # Real metal::fma still sets has_explicit_fma=True
    r_fma = sg.compile_and_inspect_msl(msl_real_fma, "k_fma", math_mode="safe")
    assert r_fma.precision_audit is not None
    assert r_fma.precision_audit.has_explicit_fma is True
    assert r_fma.precision_audit.has_fast_fmax is False

    # 2. FP16 transcendental narrowing (`air.exp.f16`) detected & blocked in safe and fast modes
    r_hexp_safe = sg.compile_and_inspect_msl(
        msl_half_exp, "k_hexp", math_mode="safe", precision_contract=("no_fp16_transcendental", "strict_ieee")
    )
    assert r_hexp_safe.precision_audit is not None
    assert r_hexp_safe.precision_audit.has_fp16_transcendental is True
    assert "air.exp.f16" in r_hexp_safe.precision_audit.fp16_transcendentals
    assert "strict_ieee" not in r_hexp_safe.precision_flags
    v_hexp = sg.evaluate_ratchet([r_hexp_safe], mode="strict")
    assert v_hexp.passed is False
    assert set(v_hexp.failures[0]["violated_contracts"]) == {"no_fp16_transcendental", "strict_ieee"}

    r_hexp_f32 = sg.compile_and_inspect_msl(
        msl_half_promoted_exp,
        "k_hexp_f32",
        math_mode="safe",
        precision_contract=("no_fp16_transcendental", "strict_ieee"),
    )
    assert r_hexp_f32.precision_audit is not None
    assert r_hexp_f32.precision_audit.has_fp16_transcendental is False
    assert "strict_ieee" in r_hexp_f32.precision_flags
    assert sg.evaluate_ratchet([r_hexp_f32], mode="strict").passed is True

    # 3 + 4. Kahan log1p safe passes all 4 contracts; fast violates no_reassoc & strict_ieee in baseline mode too
    r_log1p_safe = sg.compile_and_inspect_msl(
        msl_log1p_safe,
        "k_log1p_safe",
        math_mode="safe",
        precision_contract=("strict_ieee", "no_reassoc", "no_fast_fmax", "no_fp16_transcendental"),
    )
    assert r_log1p_safe.status == "ok" and r_log1p_safe.spill_bytes == 0
    assert r_log1p_safe.precision_audit is not None
    assert "air.log.f32" in r_log1p_safe.precision_audit.declared_intrinsics
    assert r_log1p_safe.precision_audit.has_fast_transcendental is False
    assert "strict_ieee" in r_log1p_safe.precision_flags
    assert sg.evaluate_ratchet([r_log1p_safe], mode="strict").passed is True

    r_log1p_fast = sg.compile_and_inspect_msl(
        msl_log1p_fast,
        "k_log1p_fast",
        math_mode="fast",
        precision_contract=("no_reassoc", "strict_ieee"),
    )
    assert r_log1p_fast.status == "ok"
    v_log1p_fast = sg.evaluate_ratchet(
        [r_log1p_fast], mode="baseline", baseline={"apple9": {}}, gpu_generation="apple9"
    )
    assert v_log1p_fast.passed is False
    assert v_log1p_fast.precision_contract_violation_count == 1
    assert set(v_log1p_fast.failures[0]["violated_contracts"]) == {"no_reassoc", "strict_ieee"}

    # Spec-level precision_contract propagates end-to-end through audit_kernel_specs -> evaluate_ratchet
    spec_bad = sg.KernelAuditSpec(
        key="synthetic::spec_max_safe",
        package="synthetic",
        module="synthetic",
        label="spec_max_safe",
        raw_msl=msl_max,
        func_name="k_max",
        math_mode="safe",
        precision_contract=("no_fast_fmax",),
    )
    spec_results = sg.audit_kernel_specs([spec_bad], max_workers=1)
    assert spec_results[0].precision_contract == ("no_fast_fmax",)
    assert sg.evaluate_ratchet(spec_results, mode="strict").passed is False


@_REQUIRES_METAL
def test_live_spill_guard_registry_slice_zero_false_positives() -> None:
    """Representative multi-package live `spill_guard` registry slice passes baseline ratchet with 0 false positives."""
    host_info = sg.detect_host_metal_info()
    baseline = sg.load_baseline(BASELINE_PATH)
    specs = sg.collect_repo_kernels(
        REPO_ROOT,
        modules=[
            "fast_shared.l5_metal",
            "fast_shared.xor_trellis_metal",
            "fast_shared.gdn_kernels",
            "fast_shared.moe_router_metal",
            "fast_search.backends.metal_topk",
            "fast_gpt_oss.kernels",
        ],
    )
    results = sg.audit_kernel_specs(specs, max_workers=4, host_info=host_info)
    verdict = sg.evaluate_ratchet(
        results,
        mode="baseline",
        baseline=baseline,
        gpu_generation=host_info.gpu_generation,
    )
    assert verdict.total_audited >= 20
    assert verdict.passed is True, verdict.failures
    assert verdict.precision_contract_violation_count == 0
    assert verdict.failures == []
