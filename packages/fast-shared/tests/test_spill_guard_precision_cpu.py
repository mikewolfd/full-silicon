"""Pure-CPU unit tests for ``spill_guard`` compiled AIR precision / mathMode audit (`fs-ummu` Part B)."""

from __future__ import annotations

from pathlib import Path
import struct

import pytest

from fast_shared import spill_guard as sg


REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_PATH = REPO_ROOT / "configs" / "metal_spill_baseline.json"

_REQUIRES_METAL = pytest.mark.skipif(
    not sg.is_metal_compiler_available(),
    reason="macOS Metal.framework CPU compiler unavailable",
)

_FP_PROBE_MSL = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_fp_probe(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    const device float* c [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    float x = a[tid];
    float y = b[tid];
    float z = c[tid];
    out[tid] = (x * y + z) + (x + y + z);
}
"""

_INT_ONLY_MSL = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_int_only(
    const device int* a [[buffer(0)]],
    const device int* b [[buffer(1)]],
    device int* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    int v = a[tid] + b[tid];
    out[tid] = v * 3 + 1;
}
"""


def _bitwriter_pack_vbr(bits: list[int], val: int, width: int) -> None:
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


def _bitwriter_pack_fixed(bits: list[int], val: int, width: int) -> None:
    for i in range(width):
        bits.append((val >> i) & 1)


def _bitwriter_align32(bits: list[int]) -> None:
    rem = len(bits) & 31
    if rem:
        bits.extend([0] * (32 - rem))


def _bitwriter_to_bytes(bits: list[int]) -> bytes:
    rem = len(bits) & 7
    if rem:
        bits = bits + [0] * (8 - rem)
    out = bytearray(len(bits) // 8)
    for idx, b in enumerate(bits):
        if b:
            out[idx >> 3] |= 1 << (idx & 7)
    return bytes(out)


def _build_synthetic_bitcode_block(block_id: int, sub_aw: int, body_bits: list[int]) -> bytes:
    """Wrap ``body_bits`` inside a minimal valid ``BC\\xc0\\xde`` module/subblock bitstream."""
    padded = list(body_bits)
    # END_BLOCK (aid=0) + align32 inside subblock
    _bitwriter_pack_fixed(padded, 0, sub_aw)
    _bitwriter_align32(padded)
    sub_words = len(padded) // 32

    root: list[int] = []
    # ENTER_SUBBLOCK (aid=1, root aw=2)
    _bitwriter_pack_fixed(root, 1, 2)
    _bitwriter_pack_vbr(root, block_id, 8)
    _bitwriter_pack_vbr(root, sub_aw, 4)
    _bitwriter_align32(root)
    _bitwriter_pack_fixed(root, sub_words, 32)
    root.extend(padded)
    return b"BC\xc0\xde" + _bitwriter_to_bytes(root)


def _pack_unabbrev_record(bits: list[int], aw: int, code: int, ops: list[int]) -> None:
    _bitwriter_pack_fixed(bits, 3, aw)  # UNABBREV_RECORD
    _bitwriter_pack_vbr(bits, code, 6)
    _bitwriter_pack_vbr(bits, len(ops), 6)
    for op in ops:
        _bitwriter_pack_vbr(bits, op, 6)


def test_parse_air_precision_metadata_fail_closed_and_pragmas() -> None:
    """Malformed/empty archives fail cleanly without raising; source pragmas ignore comments & support multi-clause/STDC."""
    src_with_pragmas = (
        "// #pragma clang fp contract(fast)\n"
        "/* #pragma clang fp reassociate(on) */\n"
        "#pragma clang fp contract(off) reassociate(off)\n"
        "#pragma STDC FP_CONTRACT OFF\n"
    )
    assert sg._extract_msl_fp_pragmas(src_with_pragmas) == (
        "contract(off)",
        "reassociate(off)",
        "stdc_fp_contract(off)",
    )
    assert sg._extract_msl_fp_pragmas("#pragma STDC FP_CONTRACT ON\n") == ("stdc_fp_contract(on)",)
    assert sg._extract_msl_fp_pragmas(None) == ()

    # Empty, garbage, truncated MTLB, truncated bitcode wrapper, and corrupt bitcode stream
    for bad in (
        b"",
        b"not-an-archive",
        b"MTLB" + b"\x00" * 16,
        b"MTLB" + b"\x00" * 68 + struct.pack("<QQ", 88, 99999),
        b"\xde\xc0\x17\x0b" + struct.pack("<IIII", 0, 20, 400, 0),
        b"BC\xc0\xde\xff\xff\xff\xff",
    ):
        pa = sg.parse_air_precision_metadata(bad, msl_source=src_with_pragmas)
        assert pa.available is False
        assert pa.compiled_math_mode == "unknown"
        assert pa.source_pragmas == ("contract(off)", "reassociate(off)", "stdc_fp_contract(off)")


def test_bitcode_parser_hardening_array_dos_vbr64_depth_and_wrappers() -> None:
    """Verify Findings 4, 5, 6, 7, 8, 9, 10 hardening in pure-Python AIR bitcode parser (no Metal/MLX needed)."""
    import time

    # Finding 5: 64-bit VBR(2) and VBR(3) round-trip without silent truncation, plus unbounded VBR rejection.
    for width in (2, 3, 4, 6):
        for val in (0, 1, 63, (1 << 31) - 1, (1 << 40) + 7, 0x123456789ABCDEF0, (1 << 63) - 1):
            bits: list[int] = []
            _bitwriter_pack_vbr(bits, val, width)
            reader = sg._LlvmBitReader(_bitwriter_to_bytes(bits))
            assert reader.read_vbr(width) == val
    with pytest.raises(ValueError, match="Unbounded VBR"):
        sg._LlvmBitReader(b"\xff" * 32).read_vbr(2)

    # Finding 4: Malformed [Array, Literal(0)] and [Array, Fixed(0)] with huge count must fail-closed fast (no OOM/hang).
    for is_lit in (True, False):
        body: list[int] = []
        aw = 3
        # DEFINE_ABBREV (aid=2): 3 ops -> [Lit(1), Array, Lit(0) or Fixed(0)]
        _bitwriter_pack_fixed(body, 2, aw)
        _bitwriter_pack_vbr(body, 3, 5)
        # op 0: Lit(1)
        _bitwriter_pack_fixed(body, 1, 1)
        _bitwriter_pack_vbr(body, 1, 8)
        # op 1: Array (enc=3)
        _bitwriter_pack_fixed(body, 0, 1)
        _bitwriter_pack_fixed(body, 3, 3)
        # op 2: Lit(0) or Fixed(0)
        if is_lit:
            _bitwriter_pack_fixed(body, 1, 1)
            _bitwriter_pack_vbr(body, 0, 8)
        else:
            _bitwriter_pack_fixed(body, 0, 1)
            _bitwriter_pack_fixed(body, 1, 3)
            _bitwriter_pack_vbr(body, 0, 5)
        # Emit record using abbrev id 4 with huge array count 10_000_000
        _bitwriter_pack_fixed(body, 4, aw)
        _bitwriter_pack_vbr(body, 10_000_000, 6)
        malformed_bc = _build_synthetic_bitcode_block(8, aw, body)
        t0 = time.perf_counter()
        pa = sg.parse_air_precision_metadata(malformed_bc)
        elapsed = time.perf_counter() - t0
        assert pa.available is False
        assert elapsed < 0.5, f"Malformed Array abbrev took {elapsed:.2f}s"

    # Finding 10 (depth guard): Deeply nested blocks (> 16) fail-closed cleanly without RecursionError.
    nested: list[int] = []
    # Build 20 nested MODULE (bid=8) subblocks inside out
    inner: list[int] = []
    for _ in range(20):
        b: list[int] = []
        _bitwriter_pack_fixed(b, 1, 2)  # ENTER_SUBBLOCK
        _bitwriter_pack_vbr(b, 8, 8)
        _bitwriter_pack_vbr(b, 2, 4)
        _bitwriter_align32(b)
        padded = list(inner)
        _bitwriter_pack_fixed(padded, 0, 2)  # END_BLOCK
        _bitwriter_align32(padded)
        _bitwriter_pack_fixed(b, len(padded) // 32, 32)
        b.extend(padded)
        inner = b
    deep_bc = b"BC\xc0\xde" + _bitwriter_to_bytes(inner)
    assert sg.parse_air_precision_metadata(deep_bc).available is False

    # Finding 6: PARAMATTR_GROUP kinds 5 and 6 skip cleanly, and "true" stays sticky across later "false" groups.
    pbody: list[int] = []
    k_nnan = [ord(c) for c in "no-nans-fp-math"] + [0]
    v_true = [ord(c) for c in "true"] + [0]
    v_false = [ord(c) for c in "false"] + [0]
    # Group 1: kind=5 (1 arg), kind=6 (2 args), kind=4 ("no-nans-fp-math"="true")
    _pack_unabbrev_record(pbody, 3, 3, [1, 0xFFFFFFFF, 5, 7, 6, 8, 9, 4, *k_nnan, *v_true])
    # Group 2: kind=4 ("no-nans-fp-math"="false") — must NOT overwrite sticky "true"!
    _pack_unabbrev_record(pbody, 3, 3, [2, 0xFFFFFFFF, 4, *k_nnan, *v_false])
    bc_attr = _build_synthetic_bitcode_block(10, 3, pbody)
    pa_attr = sg.parse_air_precision_metadata(bc_attr)
    assert pa_attr.available is True
    assert pa_attr.fp_no_nans is True

    # Finding 7: BINOP/CALL validate 0 <= fl <= 0xFF (out-of-range flag values are ignored).
    fbody: list[int] = []
    # Invalid out-of-range BINOP flag 0x1FF -> ignored; valid BINOP flag 0xA0 (contract=0x20 | reassoc=0x80) -> counted
    _pack_unabbrev_record(fbody, 3, 2, [1, 2, 0, 0x1FF])
    _pack_unabbrev_record(fbody, 3, 2, [1, 2, 0, 0xA0])
    # Invalid out-of-range CALL FMF 0x1FF -> ignored; valid CALL FMF 0x20 (contract) -> counted
    _pack_unabbrev_record(fbody, 3, 34, [0, 1 << 17, 0x1FF])
    _pack_unabbrev_record(fbody, 3, 34, [0, 1 << 17, 0x20])
    bc_fn = _build_synthetic_bitcode_block(12, 3, fbody)
    pa_fn = sg.parse_air_precision_metadata(bc_fn)
    assert pa_fn.available is True
    assert pa_fn.fmf_mask == 0xA0
    assert pa_fn.binop_fmf_mask == 0xA0
    assert pa_fn.call_fmf_mask == 0x20
    assert pa_fn.fp_flagged_ops == 2
    assert pa_fn.fp_contract_ops == 2
    assert pa_fn.fp_reassoc_ops == 1
    assert pa_fn.binop_flagged_ops == 1
    assert pa_fn.binop_contract_ops == 1
    assert pa_fn.binop_reassoc_ops == 1
    assert pa_fn.call_flagged_ops == 1
    assert pa_fn.call_contract_ops == 1
    assert pa_fn.call_reassoc_ops == 0

    # Finding 9: Pragmas distinguishing ineffective opt-out vs explicit opt-in vs unguarded.
    pa_ineff = sg.parse_air_precision_metadata(
        bc_fn, msl_source="#pragma clang fp contract(off) reassociate(off)\n"
    )
    assert "contraction_pragma_ineffective" in pa_ineff.flags
    assert "reassoc_pragma_ineffective" in pa_ineff.flags
    assert "user_binop_pragma_ineffective" in pa_ineff.flags
    assert "stdlib_call_fmf_retained" in pa_ineff.flags
    assert "unguarded_contraction" not in pa_ineff.flags
    assert "unguarded_reassoc" not in pa_ineff.flags
    pa_stdc_ineff = sg.parse_air_precision_metadata(bc_fn, msl_source="#pragma STDC FP_CONTRACT OFF\n")
    assert "contraction_pragma_ineffective" in pa_stdc_ineff.flags
    assert "unguarded_contraction" not in pa_stdc_ineff.flags
    pa_optin = sg.parse_air_precision_metadata(
        bc_fn, msl_source="#pragma clang fp contract(fast) reassociate(on)\n"
    )
    assert "unguarded_contraction" not in pa_optin.flags
    assert "contraction_pragma_ineffective" not in pa_optin.flags
    assert "unguarded_reassoc" not in pa_optin.flags
    assert "reassoc_pragma_ineffective" not in pa_optin.flags

    # Finding 8: `air.fast_max`/`air.fast_fabs`/`air.fast_clamp` are NOT transcendentals; `air.fast_exp` IS; `air.fast_fma` sets explicit_fma.
    def _strtab_bc(payload: bytes) -> bytes:
        sb: list[int] = []
        aw = 3
        # DEFINE_ABBREV (aid=2): [Lit(1), Blob]
        _bitwriter_pack_fixed(sb, 2, aw)
        _bitwriter_pack_vbr(sb, 2, 5)
        _bitwriter_pack_fixed(sb, 1, 1)
        _bitwriter_pack_vbr(sb, 1, 8)
        _bitwriter_pack_fixed(sb, 0, 1)
        _bitwriter_pack_fixed(sb, 5, 3)  # blob
        # Record aid=4 + VBR6(len) + align32 + raw bytes + align32
        _bitwriter_pack_fixed(sb, 4, aw)
        _bitwriter_pack_vbr(sb, len(payload), 6)
        _bitwriter_align32(sb)
        for byte in payload:
            _bitwriter_pack_fixed(sb, byte, 8)
        _bitwriter_align32(sb)
        return _build_synthetic_bitcode_block(23, aw, sb)

    pa_non_trans = sg.parse_air_precision_metadata(
        _strtab_bc(b"air.fast_max\x00air.fast_fabs\x00air.fast_clamp\x00air.fast_fma\x00")
    )
    assert pa_non_trans.available is True
    assert pa_non_trans.has_fast_transcendental is False
    assert pa_non_trans.has_explicit_fma is True
    assert "fast_transcendental" not in pa_non_trans.flags
    assert "explicit_fma" in pa_non_trans.flags

    pa_trans = sg.parse_air_precision_metadata(_strtab_bc(b"air.fast_exp\x00"))
    assert pa_trans.available is True
    assert pa_trans.has_fast_transcendental is True
    assert "fast_transcendental" in pa_trans.flags

    # Finding 10 (concatenated 0x0B17C0DE wrappers in MTLB): both slices extracted & merged.
    def _wrap_bc(bc: bytes) -> bytes:
        pad = (-len(bc)) & 3
        return struct.pack("<IIIII", 0x0B17C0DE, 0, 20, len(bc), 0) + bc + (b"\x00" * pad)

    sec_concat = _wrap_bc(bc_attr) + _wrap_bc(bc_fn)
    mlib = b"MTLB" + b"\x00" * 68 + struct.pack("<QQ", 88, len(sec_concat)) + sec_concat
    slices = sg._extract_bitcodes_from_metallib(mlib)
    assert len(slices) == 2
    pa_merged = sg.parse_air_precision_metadata(mlib)
    assert pa_merged.available is True
    assert pa_merged.fp_no_nans is True
    assert pa_merged.fp_contract_ops == 2

    # Finding 10 (audit_kernel_spec early returns preserve math_mode, and format_audit_report prints unknown=).
    cap_err_spec = sg.KernelAuditSpec(
        key="test_mod::k_cap_err",
        package="fast-shared",
        module="test_mod",
        label="k_cap_err",
        capture_error="unit_test_capture_error",
        math_mode="safe",
    )
    cap_err_res = sg.audit_kernel_spec(cap_err_spec)
    assert cap_err_res.status == "capture_error"
    assert cap_err_res.math_mode == "safe"

    skipped_spec = sg.KernelAuditSpec(
        key="test_mod::k_skip",
        package="fast-shared",
        module="test_mod",
        label="k_skip",
        requires_metal4=True,
        math_mode="relaxed",
    )
    skipped_res = sg.audit_kernel_spec(
        skipped_spec,
        host_info=sg.HostMetalInfo(True, "Apple M3", "apple9", "15.0", False, False),
    )
    assert skipped_res.status == "skipped"
    assert skipped_res.math_mode == "relaxed"

    unk_res = sg.KernelAuditResult(
        key="test_mod::k_unk",
        package="fast-shared",
        module="test_mod",
        label="k_unk",
        status="ok",
        compile_ok=True,
        spill_bytes=0,
        tg_sram_bytes=0,
        max_threads=1024,
        thread_execution_width=32,
        text_bytes=64,
        const_device_violation=False,
        math_mode="fast",
        compiled_math_mode="unknown",
        precision_flags=("math:unknown",),
        precision_audit=sg.AirPrecisionMetadata(available=True, compiled_math_mode="unknown", flags=("math:unknown",)),
    )
    unk_rep = sg.format_audit_report(
        [unk_res],
        sg.evaluate_ratchet([unk_res], mode="strict", gpu_generation="apple9"),
        host_info=sg.HostMetalInfo(True, "Apple M4 Pro", "apple9", "26.6", True, False),
    )
    assert "mathMode[fast=0, relaxed=0, safe=0, unknown=1]" in unk_rep


def test_kernel_audit_result_to_dict_and_report_formatting_with_precision() -> None:
    """Verify precision fields serialize in `to_dict()` and appear in `format_audit_report()`."""
    pa = sg.AirPrecisionMetadata(
        available=True,
        compiled_math_mode="fast",
        fast_math_enabled=True,
        denorms_disabled=True,
        fp_contract_allowed=True,
        fp_reassociate_allowed=True,
        fp_no_nans=True,
        fp_no_infs=True,
        fp_no_signed_zeros=True,
        fp_allow_reciprocal=True,
        fp_approx_func=True,
        fp_unsafe_algebra=True,
        fmf_mask=0xFE,
        fp_contract_ops=4,
        fp_reassoc_ops=4,
        fp_flagged_ops=4,
        flags=("math:fast", "contract", "reassoc", "unguarded_contraction", "unguarded_reassoc"),
    )
    res = sg.KernelAuditResult(
        key="test_mod::k_fast",
        package="fast-shared",
        module="test_mod",
        label="k_fast",
        status="ok",
        compile_ok=True,
        spill_bytes=0,
        tg_sram_bytes=0,
        max_threads=1024,
        thread_execution_width=32,
        text_bytes=128,
        const_device_violation=False,
        math_mode="fast",
        compiled_math_mode="fast",
        precision_flags=pa.flags,
        precision_audit=pa,
    )
    d = res.to_dict()
    assert d["math_mode"] == "fast"
    assert d["compiled_math_mode"] == "fast"
    assert "unguarded_contraction" in d["precision_flags"]
    assert d["precision_audit"]["fmf_mask"] == 0xFE

    verdict = sg.evaluate_ratchet([res], mode="strict", gpu_generation="apple9")
    assert verdict.passed is True
    rep = sg.format_audit_report(
        [res],
        verdict,
        host_info=sg.HostMetalInfo(True, "Apple M4 Pro", "apple9", "26.6", True, False),
        verbose=True,
    )
    assert "Precision (AIR): 1/1 parsed | mathMode[fast=1, relaxed=0, safe=0]" in rep
    assert "fp_contract=1 (unguarded=1, fmuladd=0) | fp_reassoc=1" in rep
    assert "fast[contract,reassoc]" in rep


@_REQUIRES_METAL
def test_compile_and_inspect_msl_distinguishes_math_modes_and_fp_pragmas() -> None:
    """Verify compiled AIR bitcode distinguishes fast/relaxed/safe mathMode, contraction, reassociation, and int-only ops."""
    r_fast = sg.compile_and_inspect_msl(_FP_PROBE_MSL, "k_fp_probe", math_mode="fast")
    assert r_fast.status == "ok" and r_fast.precision_audit is not None
    pa_fast = r_fast.precision_audit
    assert pa_fast.available is True
    assert r_fast.compiled_math_mode == "fast"
    assert pa_fast.fast_math_enabled is True
    assert pa_fast.fp_contract_allowed is True
    assert pa_fast.fp_reassociate_allowed is True
    assert pa_fast.fp_no_nans is True
    assert pa_fast.fp_no_infs is True
    assert "unguarded_contraction" in r_fast.precision_flags
    assert "unguarded_reassoc" in r_fast.precision_flags

    r_relaxed = sg.compile_and_inspect_msl(_FP_PROBE_MSL, "k_fp_probe", math_mode="relaxed")
    assert r_relaxed.status == "ok" and r_relaxed.precision_audit is not None
    pa_rel = r_relaxed.precision_audit
    assert pa_rel.available is True
    assert r_relaxed.compiled_math_mode == "relaxed"
    assert pa_rel.fast_math_enabled is False
    assert pa_rel.fp_no_nans is False
    assert pa_rel.fp_no_infs is False
    assert pa_rel.fp_no_signed_zeros is True
    assert pa_rel.fp_approx_func is True
    assert pa_rel.fp_contract_allowed is True
    assert pa_rel.fp_reassociate_allowed is True

    # Under MTLMathModeSafe without `#pragma clang fp contract(off)`, Metal still emits implicit `llvm.fmuladd`!
    r_safe = sg.compile_and_inspect_msl(_FP_PROBE_MSL, "k_fp_probe", math_mode="safe")
    assert r_safe.status == "ok" and r_safe.precision_audit is not None
    pa_safe = r_safe.precision_audit
    assert pa_safe.available is True
    assert r_safe.compiled_math_mode == "safe"
    assert pa_safe.fp_reassociate_allowed is False
    assert pa_safe.has_implicit_fmuladd is True
    assert pa_safe.fp_contract_allowed is True
    assert "fmuladd" in r_safe.precision_flags
    assert "unguarded_contraction" in r_safe.precision_flags
    assert "safe_mode_implicit_fmuladd" in r_safe.precision_flags
    assert any("contract(off)" in h for h in pa_safe.hints)
    assert "strict_ieee" not in r_safe.precision_flags

    # Adding `#pragma clang fp contract(off)` in safe mode removes implicit `llvm.fmuladd` -> strict IEEE!
    r_strict = sg.compile_and_inspect_msl(
        "#pragma clang fp contract(off)\n" + _FP_PROBE_MSL,
        "k_fp_probe",
        math_mode="safe",
    )
    assert r_strict.status == "ok" and r_strict.precision_audit is not None
    pa_strict = r_strict.precision_audit
    assert r_strict.compiled_math_mode == "safe"
    assert pa_strict.has_implicit_fmuladd is False
    assert pa_strict.fp_contract_allowed is False
    assert pa_strict.fp_reassociate_allowed is False
    assert pa_strict.source_pragmas == ("contract(off)",)
    assert "strict_ieee" in r_strict.precision_flags
    assert "safe_mode_implicit_fmuladd" not in r_strict.precision_flags
    assert pa_strict.hints == ()
    assert "unguarded_contraction" not in r_strict.precision_flags

    # Pragmas in fast mode clear the corresponding instruction-level FMF bits
    r_fast_guarded = sg.compile_and_inspect_msl(
        "#pragma clang fp contract(off)\n#pragma clang fp reassociate(off)\n" + _FP_PROBE_MSL,
        "k_fp_probe",
        math_mode="fast",
    )
    assert r_fast_guarded.status == "ok" and r_fast_guarded.precision_audit is not None
    pa_fg = r_fast_guarded.precision_audit
    assert r_fast_guarded.compiled_math_mode == "fast"
    assert pa_fg.fp_contract_allowed is False
    assert pa_fg.fp_reassociate_allowed is False
    assert pa_fg.fp_contract_ops == 0
    assert pa_fg.fp_reassoc_ops == 0
    assert pa_fg.source_pragmas == ("contract(off)", "reassociate(off)")

    # Integer-only kernel under safe mode must NEVER confuse int `nsw` (0x02) with FP `nnan`!
    r_int = sg.compile_and_inspect_msl(_INT_ONLY_MSL, "k_int_only", math_mode="safe")
    assert r_int.status == "ok" and r_int.precision_audit is not None
    pa_int = r_int.precision_audit
    assert r_int.compiled_math_mode == "safe"
    assert pa_int.fmf_mask == 0
    assert pa_int.fp_flagged_ops == 0
    assert pa_int.fp_no_nans is False
    assert pa_int.fp_contract_allowed is False
    assert pa_int.fp_reassociate_allowed is False


@_REQUIRES_METAL
def test_compile_and_inspect_msl_transcendentals_and_l5_xort_honest_reporting() -> None:
    """Verify fast vs precise transcendentals and honest precision audit of `l5_metal` / `xor_trellis_metal`."""
    msl_fast_exp = (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void k_e(const device float* a [[buffer(0)]], device float* out [[buffer(1)]], "
        "uint tid [[thread_position_in_grid]]) { out[tid] = exp(a[tid]); }\n"
    )
    msl_prec_exp = msl_fast_exp.replace("exp(a[tid])", "metal::precise::exp(a[tid])")
    msl_fast_max = msl_fast_exp.replace("exp(a[tid])", "max(fabs(a[tid]), 1.0f)")
    r_fe = sg.compile_and_inspect_msl(msl_fast_exp, "k_e", math_mode="fast")
    r_pe = sg.compile_and_inspect_msl(msl_prec_exp, "k_e", math_mode="fast")
    r_fm = sg.compile_and_inspect_msl(msl_fast_max, "k_e", math_mode="fast")
    assert r_fe.precision_audit is not None and r_fe.precision_audit.has_fast_transcendental is True
    assert r_pe.precision_audit is not None and r_pe.precision_audit.has_fast_transcendental is False
    assert r_fm.precision_audit is not None and r_fm.precision_audit.has_fast_transcendental is False

    # Inspect live kernels from l5_metal and xor_trellis_metal honestly without false ratchet failures
    specs = sg.collect_repo_kernels(
        REPO_ROOT,
        modules=["fast_shared.l5_metal", "fast_shared.xor_trellis_metal"],
    )
    wanted = {
        "fast_shared.l5_metal::rht64_bf16",
        "fast_shared.l5_metal::l5_bsep_r4_kl8_rn2_bf16",
        "fast_shared.xor_trellis_metal::xort_qmv_L14_rn1_bf16",
        "fast_shared.xor_trellis_metal::xort_viterbi_L14",
    }
    subset = [s for s in specs if s.key in wanted]
    assert {s.key for s in subset} == wanted

    results = sg.audit_kernel_specs(subset, max_workers=4)
    for res in results:
        assert res.status == "ok", f"{res.key} failed: {res.compile_error}"
        assert res.precision_audit is not None and res.precision_audit.available is True
        assert res.compiled_math_mode == "fast"
        assert res.precision_audit.fp_contract_allowed is True
        assert "unguarded_contraction" in res.precision_flags

    baseline = sg.load_baseline(BASELINE_PATH)
    host_info = sg.detect_host_metal_info()
    verdict = sg.evaluate_ratchet(
        results,
        mode="baseline",
        baseline=baseline,
        gpu_generation=host_info.gpu_generation,
    )
    assert verdict.passed is True, verdict.failures


@_REQUIRES_METAL
def test_metal_mpp_fixed_64bit_epilogues_compile_cleanly() -> None:
    """Verify fixed 64-bit `bias_res` and `gelu_tanh_mul_pli` kernels in `metal_mpp.py` compile cleanly on Metal 4."""
    info = sg.detect_host_metal_info()
    if not info.supports_metal4:
        pytest.skip("Metal 4 host required for MPP::matmul2d compilation")

    from fast_shared import metal_mpp

    for ep, inputs, extra_bufs in (
        ("bias_res", ("A", "B", "Bias", "Res"), {"Bias": "const device half*", "Res": "const device half*"}),
        ("gelu_tanh_mul_pli", ("A", "B", "PLI"), {"PLI": "const device half*"}),
    ):
        src = metal_mpp.make_mpp_gemm_source(epilogue=ep, tm=64, tn=64, sgs=4)
        assert "(size_t)r * (size_t)N + (size_t)c" in src
        msl = sg.build_standalone_msl(
            f"test_mpp_{ep}",
            metal_mpp.HEADER_MPP,
            src,
            inputs,
            ("C",),
            t_metal="half",
            buf_overrides={"A": "const device half*", "B": "const device half*", "C": "device half*", **extra_bufs},
        )
        res = sg.compile_and_inspect_msl(msl, f"test_mpp_{ep}", math_mode="fast")
        assert res.status == "ok", f"{ep} compile failed: {res.compile_error}"
        assert res.compile_ok is True
        assert res.precision_audit is not None and res.precision_audit.available is True
        assert res.compiled_math_mode == "fast"
