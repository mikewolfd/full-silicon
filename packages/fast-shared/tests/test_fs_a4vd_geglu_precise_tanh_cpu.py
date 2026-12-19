"""Pure-CPU tests for `fs-a4vd`: `metal::precise::tanh` in MoE GeGLU kernels & `spill_guard` `no_fast_tanh` contract."""

from __future__ import annotations

from dataclasses import fields
import os
from pathlib import Path
import re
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


def _extract_c_function_body(msl: str, fn_sig_prefix: str) -> str:
    idx = msl.index(fn_sig_prefix)
    open_brace = msl.index("{", idx)
    depth = 0
    for pos in range(open_brace, len(msl)):
        ch = msl[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return msl[idx : pos + 1]
    raise AssertionError(f"Unclosed brace for {fn_sig_prefix}")


def _strip_msl_comments(text: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


# ---------------------------------------------------------------------------
# 1. Zero-MLX Import Isolation & Generated MSL Invariants
# ---------------------------------------------------------------------------


def test_zero_mlx_import_isolation_cpu_only() -> None:
    """`spill_guard` and `moe_xort_mixed_metal` stay MLX-free under `FAST_SILICON_CPU_ONLY=1`."""
    src_dir = Path(__file__).resolve().parents[1] / "src"
    path_entries = [str(src_dir), *site.getsitepackages()]
    code = (
        "import sys\n"
        f"sys.path[:0] = {path_entries!r}\n"
        "import fast_shared.spill_guard as sg\n"
        "import fast_shared.moe_xort_mixed_metal as omx\n"
        "assert 'no_fast_tanh' in sg.VALID_PRECISION_CONTRACTS\n"
        "assert 'no_fast_tanh' in sg.DEFAULT_REPO_PRECISION_CONTRACTS\n"
        "assert 'metal::precise::tanh(inner)' in omx._OMX_XORT_HEADER\n"
        "assert 'metal::tanh(' not in omx._OMX_XORT_HEADER\n"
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


def test_generated_msl_uses_precise_tanh_and_no_inner_clamp() -> None:
    """All `moe_qmv_metal` (4 builders) & `moe_xort_mixed_metal` GeGLU MSL uses `metal::precise::tanh(inner)` with 0 clamp."""
    specs = sg.collect_repo_kernels(
        REPO_ROOT,
        modules=["fast_shared.moe_qmv_metal", "fast_shared.moe_xort_mixed_metal"],
    )
    by_key = {s.key: s for s in specs}

    # Verify all 4 moe_qmv_metal GeGLU builders (incl. newly registered m <= 16 fused GeGLU) are collected
    required_mq_geglu_keys = (
        "fast_shared.moe_qmv_metal::moe_qmv_unif_gu_geglu_3b_2816x704",
        "fast_shared.moe_qmv_metal::moe_qmv_unif_gu_geglu_4b_2816x704",
        "fast_shared.moe_qmv_metal::moe_qmv_mixed_gu_geglu_2816x704",
        "fast_shared.moe_qmv_metal::moe_bt4_gu_gemma4_q4",
        "fast_shared.moe_qmv_metal::moe_bt4_gu_gemma4_q3",
        "fast_shared.moe_qmv_metal::moe_bt4_gu_gemma4_mix",
        "fast_shared.moe_qmv_metal::moe_zsplit_gu_gemma4_q4",
        "fast_shared.moe_qmv_metal::moe_zsplit_gu_gemma4_q3",
        "fast_shared.moe_qmv_metal::moe_zsplit_gu_gemma4_mix",
    )
    for key in required_mq_geglu_keys:
        assert key in by_key, f"Missing moe_qmv_metal GeGLU spec: {key}"
        spec = by_key[key]
        assert "no_fast_tanh" in spec.precision_contract
        assert "act_gelu_tanh_f32" in spec.source
        combined = _strip_msl_comments(spec.header + "\n" + spec.source)
        assert "metal::tanh(" not in combined, f"Bare metal::tanh( found in {key}"
        assert "metal::precise::tanh(inner)" in combined, f"Missing metal::precise::tanh(inner) in {key}"
        helper_body = _extract_c_function_body(spec.header, "inline float act_gelu_tanh_f32")
        assert "clamp" not in helper_body.lower(), f"Forbidden clamp found in act_gelu_tanh_f32: {helper_body}"

    # Verify all moe_xort_mixed_metal GeGLU specs use _act_geglu_f32 with metal::precise::tanh(inner) and 0 clamp
    omx_geglu_specs = [
        s for s in specs if s.module == "fast_shared.moe_xort_mixed_metal" and "geglu" in s.key
    ]
    assert len(omx_geglu_specs) >= 20, f"Expected >=20 oMX-XORT GeGLU specs, got {len(omx_geglu_specs)}"
    for spec in omx_geglu_specs:
        assert "no_fast_tanh" in spec.precision_contract
        assert "_act_geglu_f32" in spec.source
        combined = _strip_msl_comments(spec.header + "\n" + spec.source)
        assert "metal::tanh(" not in combined, f"Bare metal::tanh( found in {spec.key}"
        assert "metal::precise::tanh(inner)" in combined, f"Missing metal::precise::tanh(inner) in {spec.key}"
        helper_body = _extract_c_function_body(spec.header, "inline float _act_geglu_f32")
        assert "clamp" not in helper_body.lower(), f"Forbidden clamp found in _act_geglu_f32: {helper_body}"

    # Repo-wide source guard: zero bare `metal::tanh(` anywhere under packages/*/src/
    offenders: list[str] = []
    for py_path in sorted((REPO_ROOT / "packages").glob("*/src/**/*.py")):
        txt = py_path.read_text(encoding="utf-8")
        if "metal::tanh(" in txt:
            offenders.append(str(py_path.relative_to(REPO_ROOT)))
    assert offenders == [], f"Remaining bare metal::tanh( calls in packages/*/src/: {offenders}"


# ---------------------------------------------------------------------------
# 2. `no_fast_tanh` Contract & Synthetic Bitcode Parsing (No Metal Needed)
# ---------------------------------------------------------------------------


def test_no_fast_tanh_synthetic_bitcode_and_contract_semantics() -> None:
    """Verify exact symbol-boundary matching, STRTAB fallback, positional compat, and blocking semantics."""
    assert "no_fast_tanh" in sg.VALID_PRECISION_CONTRACTS
    assert "no_fast_tanh" in sg.DEFAULT_REPO_PRECISION_CONTRACTS
    assert sg.normalize_precision_contract("no_fast_tanh") == ("no_fast_tanh",)

    # Positional backward compatibility: new fields appended after `declared_intrinsics`
    fnames = [f.name for f in fields(sg.AirPrecisionMetadata)]
    decl_idx = fnames.index("declared_intrinsics")
    assert fnames[decl_idx + 1 : decl_idx + 3] == ["has_fast_tanh", "fast_tanh_intrinsics"]

    # Path A: Exact MODULE_CODE_FUNCTION + STRTAB decoding
    for bad_sym in (
        b"air.fast_tanh.f32",
        b"air.fast_tanh.v4f32",
        b"air.fast_tanh.f16",
        b"air.fast_tanh.v2f16",
        b"air.fast_tanh",
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_module_fn_bc([b"k_user", bad_sym]))
        assert pa.available is True
        assert pa.has_fast_tanh is True, f"{bad_sym!r} missed has_fast_tanh"
        assert pa.fast_tanh_intrinsics == (bad_sym.decode("ascii"),)
        assert "fast_tanh" in pa.flags
        assert "strict_ieee" not in pa.flags
        assert pa.to_dict()["has_fast_tanh"] is True
        assert pa.to_dict()["fast_tanh_intrinsics"] == [bad_sym.decode("ascii")]
        violated, reasons = sg.check_precision_contract(pa, ("no_fast_tanh", "strict_ieee"))
        assert set(violated) == {"no_fast_tanh", "strict_ieee"}
        assert any(f"no_fast_tanh:has_fast_tanh({bad_sym.decode('ascii')})" == r for r in reasons)

    for ok_sym in (
        b"air.tanh.f32",
        b"air.tanh.v4f32",
        b"air.fast_tan.f32",
        b"air.fast_atanh.f32",
        b"air.fast_tanh_custom",
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_module_fn_bc([b"k_user", ok_sym]))
        assert pa.available is True
        assert pa.has_fast_tanh is False, f"{ok_sym!r} falsely set has_fast_tanh"
        assert pa.fast_tanh_intrinsics == ()
        assert "fast_tanh" not in pa.flags
        assert sg.check_precision_contract(pa, "no_fast_tanh") == ([], [])

    # Path B: STRTAB-only fallback (no MODULE_CODE_FUNCTION records)
    for bad_raw, expected in (
        (b"air.fast_tanh.f3232023.886.1", "air.fast_tanh.f32"),
        (b"kair.fast_tanh.f16\x00", "air.fast_tanh.f16"),
        (b"air.fast_tanh.v4f32k_user", "air.fast_tanh.v4f32"),
        (b"air.fast_tanh\x00", "air.fast_tanh"),
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_strtab_bc(bad_raw))
        assert pa.available is True
        assert pa.has_fast_tanh is True, f"{bad_raw!r} missed has_fast_tanh"
        assert pa.fast_tanh_intrinsics == (expected,)
        assert sg.check_precision_contract(pa, "no_fast_tanh")[0] == ["no_fast_tanh"]

    for clean_raw in (
        b"air.tanh.f32\x00",
        b"air.tanh.v4f32\x00",
        b"air.fast_tanh_helper\x00",
        b"air.fast_tan.f32\x00",
    ):
        pa = sg.parse_air_precision_metadata(_synthetic_strtab_bc(clean_raw))
        assert pa.has_fast_tanh is False, f"{clean_raw!r} falsely set has_fast_tanh"
        assert sg.check_precision_contract(pa, "no_fast_tanh") == ([], [])

    # Direct AirPrecisionMetadata fallback via declared_intrinsics and fail-closed on available=False
    pa_decl = sg.AirPrecisionMetadata(available=True, declared_intrinsics=("air.fast_tanh.f32",))
    viol_d, reas_d = sg.check_precision_contract(pa_decl, "no_fast_tanh")
    assert viol_d == ["no_fast_tanh"]
    assert reas_d == ["no_fast_tanh:has_fast_tanh(air.fast_tanh.f32)"]

    pa_unavail = sg.AirPrecisionMetadata(available=False)
    assert sg.check_precision_contract(pa_unavail, "no_fast_tanh") == (
        ["no_fast_tanh"],
        ["air_precision_audit_unavailable"],
    )

    # evaluate_ratchet enforces no_fast_tanh in BOTH strict and baseline modes
    bad_res = sg.KernelAuditResult(
        key="m::k_bad_tanh",
        package="fast-shared",
        module="m",
        label="k_bad_tanh",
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
            has_fast_tanh=True,
            fast_tanh_intrinsics=("air.fast_tanh.f32",),
            flags=("math:fast", "fast_tanh"),
        ),
        precision_contract=("no_fast_tanh",),
    )
    for mode, base in (("strict", None), ("baseline", {"apple9": {}})):
        v = sg.evaluate_ratchet([bad_res], mode=mode, baseline=base, gpu_generation="apple9")
        assert v.passed is False
        assert v.precision_contract_violation_count == 1
        assert v.failures[0]["violated_contracts"] == ["no_fast_tanh"]


# ---------------------------------------------------------------------------
# 3. Live CPU `MTLBinaryArchive` Verification (0 GPU Locks)
# ---------------------------------------------------------------------------


@_REQUIRES_METAL
def test_live_cpu_metal_no_fast_tanh_contract_and_geglu_kernels() -> None:
    """Live CPU Metal compile rejects bare `metal::tanh`, passes `metal::precise::tanh`, and verifies all MoE GeGLU specs."""
    msl_bare_tanh = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_bare_tanh(
    const device float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    float x = a[i];
    float inner = 0.7978845608028654f * metal::fma(0.044715f, x * x * x, x);
    out[i] = 0.5f * x * (1.0f + metal::tanh(inner));
}
"""
    msl_precise_tanh = msl_bare_tanh.replace("metal::tanh(inner)", "metal::precise::tanh(inner)").replace(
        "k_bare_tanh", "k_precise_tanh"
    )

    # Bare metal::tanh emits air.fast_tanh.f32 in BOTH fast and safe modes and fails `no_fast_tanh`
    for mm in ("fast", "safe"):
        r_bad = sg.compile_and_inspect_msl(
            msl_bare_tanh, "k_bare_tanh", math_mode=mm, precision_contract="no_fast_tanh"
        )
        assert r_bad.status == "ok" and r_bad.precision_audit is not None
        assert r_bad.precision_audit.has_fast_tanh is True
        assert "air.fast_tanh.f32" in r_bad.precision_audit.fast_tanh_intrinsics
        assert "fast_tanh" in r_bad.precision_flags
        v_bad = sg.evaluate_ratchet([r_bad], mode="strict")
        assert v_bad.passed is False
        assert v_bad.precision_contract_violation_count == 1
        assert v_bad.failures[0]["violated_contracts"] == ["no_fast_tanh"]

    # metal::precise::tanh emits air.tanh.f32 (zero air.fast_tanh.*) and passes `no_fast_tanh`
    for mm in ("fast", "safe"):
        r_ok = sg.compile_and_inspect_msl(
            msl_precise_tanh, "k_precise_tanh", math_mode=mm, precision_contract="no_fast_tanh"
        )
        assert r_ok.status == "ok" and r_ok.spill_bytes == 0 and r_ok.precision_audit is not None
        assert r_ok.precision_audit.has_fast_tanh is False
        assert r_ok.precision_audit.fast_tanh_intrinsics == ()
        assert "air.tanh.f32" in r_ok.precision_audit.declared_intrinsics
        assert sg.evaluate_ratchet([r_ok], mode="strict").passed is True

    # Audit every GeGLU spec from moe_qmv_metal (including m <= 16 fused) and moe_xort_mixed_metal
    host_info = sg.detect_host_metal_info()
    baseline = sg.load_baseline(BASELINE_PATH)
    all_specs = sg.collect_repo_kernels(
        REPO_ROOT,
        modules=["fast_shared.moe_qmv_metal", "fast_shared.moe_xort_mixed_metal"],
    )
    geglu_specs = [
        s for s in all_specs if ("geglu" in s.key or "gemma4" in s.key) and "_dn_" not in s.key
    ]
    assert len(geglu_specs) >= 30

    results = sg.audit_kernel_specs(geglu_specs, max_workers=8, host_info=host_info)
    ok_results = [r for r in results if r.status == "ok"]
    assert len(ok_results) >= 30
    for r in ok_results:
        assert r.spill_bytes == 0, f"Unexpected spill in {r.key}: {r.spill_bytes} B"
        assert r.const_device_violation is False, f"const_device violation in {r.key}: {r.const_device_error}"
        assert r.precision_audit is not None and r.precision_audit.available is True
        assert r.precision_audit.has_fast_tanh is False, (
            f"{r.key} emitted air.fast_tanh: {r.precision_audit.fast_tanh_intrinsics}"
        )
        assert "air.tanh.f32" in r.precision_audit.declared_intrinsics, (
            f"{r.key} missing expected air.tanh.f32: {r.precision_audit.declared_intrinsics}"
        )
        assert "no_fast_tanh" in r.precision_contract

    verdict = sg.evaluate_ratchet(
        results,
        mode="baseline",
        baseline=baseline,
        gpu_generation=host_info.gpu_generation,
    )
    assert verdict.passed is True, verdict.failures
    assert verdict.precision_contract_violation_count == 0
    assert verdict.failures == []
