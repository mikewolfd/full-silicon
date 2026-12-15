"""Pure-CPU tests for Lane 9 (`fs-0wu9` AIR BINOP/CALL split & B1-B3 precision fixes; `fs-gzap` function-level AST coverage & zero-spill `l5_b_sep_mt`)."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

from fast_shared import spill_guard as sg


REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_PATH = REPO_ROOT / "configs" / "metal_spill_baseline.json"

_REQUIRES_METAL = pytest.mark.skipif(
    not sg.is_metal_compiler_available(),
    reason="macOS Metal.framework CPU compiler unavailable",
)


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


def _build_fn_bitcode(records: list[tuple[int, list[int]]]) -> bytes:
    body: list[int] = []
    aw = 3
    for code, ops in records:
        _bitwriter_pack_fixed(body, 3, aw)  # UNABBREV_RECORD
        _bitwriter_pack_vbr(body, code, 6)
        _bitwriter_pack_vbr(body, len(ops), 6)
        for op in ops:
            _bitwriter_pack_vbr(body, op, 6)
    _bitwriter_pack_fixed(body, 0, aw)  # END_BLOCK
    _bitwriter_align32(body)
    sub_words = len(body) // 32

    root: list[int] = []
    _bitwriter_pack_fixed(root, 1, 2)  # ENTER_SUBBLOCK
    _bitwriter_pack_vbr(root, 12, 8)  # FUNCTION_BLOCK_ID
    _bitwriter_pack_vbr(root, aw, 4)
    _bitwriter_align32(root)
    _bitwriter_pack_fixed(root, sub_words, 32)
    root.extend(body)
    return b"BC\xc0\xde" + _bitwriter_to_bytes(root)


def test_air_binop_vs_call_fmf_split_synthetic() -> None:
    """Synthetic bitcode: stdlib CALL_FMF alone must NOT trigger `user_binop_pragma_ineffective`, while user BINOP must."""
    # Case 1: Only CALL_FMF (code==34) has contract|reassoc (0xFE) — e.g. Metal stdlib simd_shuffle_xor
    bc_call_only = _build_fn_bitcode([
        (34, [0, 1 << 17, 0xFE]),
        (34, [0, 1 << 17, 0xA0]),
    ])
    pa_call = sg.parse_air_precision_metadata(
        bc_call_only,
        msl_source="#pragma clang fp contract(off) reassociate(off)\n",
    )
    assert pa_call.available is True
    assert pa_call.binop_flagged_ops == 0
    assert pa_call.binop_contract_ops == 0
    assert pa_call.binop_reassoc_ops == 0
    assert pa_call.call_flagged_ops == 2
    assert pa_call.call_contract_ops == 2
    assert pa_call.call_reassoc_ops == 2
    assert "stdlib_call_fmf_retained" in pa_call.flags
    assert "user_binop_pragma_ineffective" not in pa_call.flags
    assert "reassoc_pragma_ineffective" not in pa_call.flags
    assert "contraction_pragma_ineffective" not in pa_call.flags

    # Case 2: User FP BINOP (code==2) escapes reassociate(off) -> actionable user_binop_pragma_ineffective
    bc_binop_leak = _build_fn_bitcode([
        (2, [1, 2, 0, 0x80]),  # FAdd with reassoc
    ])
    pa_leak = sg.parse_air_precision_metadata(
        bc_binop_leak,
        msl_source="#pragma clang fp reassociate(off)\n",
    )
    assert pa_leak.binop_reassoc_ops == 1
    assert pa_leak.call_reassoc_ops == 0
    assert "user_binop_pragma_ineffective" in pa_leak.flags
    assert "reassoc_pragma_ineffective" in pa_leak.flags
    assert "stdlib_call_fmf_retained" not in pa_leak.flags

    # Verify serialized dict exposes split counters and hints
    d = pa_call.to_dict()
    assert d["binop_reassoc_ops"] == 0
    assert d["call_reassoc_ops"] == 2
    assert d["binop_contract_ops"] == 0
    assert d["call_contract_ops"] == 2
    assert isinstance(d["hints"], list)


@_REQUIRES_METAL
def test_air_binop_vs_call_fmf_real_simd_pragma_vs_narrow_block_and_safe_hint() -> None:
    """Real Metal CPU compile: function-scope pragma + simd_sum/simd_shuffle_xor clears false alarms; narrow block catches leak; safe mode hints."""
    clean_simd_msl = """\
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
kernel void k_clean_simd_pragma(
    const device float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    #pragma clang fp reassociate(off)
    float s = a[tid] + a[tid + 1u] + a[tid + 2u];
    s += simd_shuffle_xor(s, 1u);
    float tot = simd_sum(s);
    out[tid] = tot * 0.5f;
}
"""
    narrow_leak_msl = """\
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
kernel void k_narrow_block_leak(
    const device float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    float s = 0.0f;
    {
        #pragma clang fp reassociate(off)
        s = a[tid] + a[tid + 1u];
    }
    // Unguarded FP BINOP outside narrow block!
    float leaked = (s + a[tid + 2u]) + (a[tid + 3u] + a[tid + 4u]);
    out[tid] = leaked;
}
"""
    r_clean = sg.compile_and_inspect_msl(clean_simd_msl, "k_clean_simd_pragma", math_mode="fast")
    assert r_clean.status == "ok" and r_clean.precision_audit is not None
    pa_c = r_clean.precision_audit
    assert pa_c.binop_reassoc_ops == 0
    assert pa_c.call_reassoc_ops > 0
    assert "user_binop_pragma_ineffective" not in pa_c.flags
    assert "reassoc_pragma_ineffective" not in pa_c.flags
    assert "stdlib_call_fmf_retained" in pa_c.flags

    r_leak = sg.compile_and_inspect_msl(narrow_leak_msl, "k_narrow_block_leak", math_mode="fast")
    assert r_leak.status == "ok" and r_leak.precision_audit is not None
    pa_l = r_leak.precision_audit
    assert pa_l.binop_reassoc_ops > 0
    assert "user_binop_pragma_ineffective" in pa_l.flags
    assert "reassoc_pragma_ineffective" in pa_l.flags

    # Safe mode without contract(off) must emit explicit hint and surface in formatted report
    fma_msl = """\
#include <metal_stdlib>
using namespace metal;
kernel void k_safe_fma(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    const device float* c [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    out[tid] = a[tid] * b[tid] + c[tid];
}
"""
    r_safe = sg.compile_and_inspect_msl(fma_msl, "k_safe_fma", math_mode="safe")
    assert r_safe.status == "ok" and r_safe.precision_audit is not None
    pa_s = r_safe.precision_audit
    assert pa_s.compiled_math_mode == "safe"
    assert pa_s.has_implicit_fmuladd is True
    assert "safe_mode_implicit_fmuladd" in pa_s.flags
    assert any("#pragma clang fp contract(off)" in h for h in pa_s.hints)
    rep = sg.format_audit_report(
        [r_safe],
        sg.evaluate_ratchet([r_safe], mode="strict", gpu_generation="apple9"),
        host_info=sg.HostMetalInfo(True, "Apple M4 Pro", "apple9", "26.6", True, False),
        verbose=True,
    )
    assert "Precision hint:" in rep
    assert "#pragma clang fp contract(off)" in rep
    assert "safe_fmuladd_hint" in rep


@_REQUIRES_METAL
def test_fs0wu9_b1_b2_b3_zero_precision_leaks_and_zero_spill() -> None:
    """Verify B1 (fast-gpt-oss rmsnorm), B2 (metal_mpp_int8 qx), and B3 (gdn_fused_pre & gdn_replay_flush) AIR & 0 B spill."""
    targets = [
        ("fast_gpt_oss.kernels", {"rmsnorm_bf16_to_f16", "rmsnorm_bf16_to_f16_f32", "rmsnorm_bf16_to_bf16_f32"}),
        ("fast_shared.metal_mpp_int8", {"mpp_qx_i8_k64_bf16_2048"}),
        ("fast_shared.gdn_kernels", {"gdn_fused_pre", "gdn_replay_flush_i8_ef4"}),
    ]
    bridge = sg._get_bridge()
    checked = 0
    for mod, labels in targets:
        specs = [s for s in sg.collect_repo_kernels(REPO_ROOT, modules=[mod]) if s.label in labels]
        assert {s.label for s in specs} == labels
        results = sg.audit_kernel_specs(specs, max_workers=4)
        for spec, res in zip(specs, results):
            checked += 1
            assert res.status == "ok", f"{res.key} failed: {res.compile_error}"
            assert res.spill_bytes == 0, f"{res.key} spilled {res.spill_bytes} B"
            assert res.const_device_violation is False
            pa = res.precision_audit
            assert pa is not None and pa.available is True
            assert pa.binop_reassoc_ops == 0, f"{res.key} leaked {pa.binop_reassoc_ops} user BINOP reassoc ops"
            assert "user_binop_pragma_ineffective" not in pa.flags
            assert "reassoc_pragma_ineffective" not in pa.flags
            assert pa.has_fast_transcendental is False, f"{res.key} retained fast transcendental"

            fn = spec.func_name or re.sub(r"[^A-Za-z0-9_]", "_", spec.label)
            msl = spec.raw_msl or sg.build_standalone_msl(
                fn,
                spec.header,
                spec.source,
                spec.input_names,
                spec.output_names,
                t_metal=spec.t_metal,
                template_defs=spec.template_defs,
                buf_overrides=spec.buf_overrides,
                atomic_outputs=spec.atomic_outputs,
            )
            lang_ver = sg._MTL_LANG_VERSION_4_0 if sg._needs_metal4_lang_version(msl) else None
            comp = bridge.compile_to_archive(msl, fn, math_mode=spec.math_mode, language_version=lang_ver)
            assert comp.get("ok"), comp.get("error")
            raw_bc = b"".join(sg._extract_metallib_bitcodes(comp["archive_bytes"]))
            bad_fast = re.findall(rb"air\.fast_(?:rsqrt|rint|exp|log)\.[a-z0-9_]+", raw_bc)
            assert bad_fast == [], f"{res.key} emitted fast AIR intrinsics: {bad_fast}"
    assert checked == 6


def test_fsgzap_part_a_function_level_ast_coverage_and_offline_hot_path_flags(tmp_path: Path) -> None:
    """Function-level AST check reports 0 uncollected repo builders, catches sneaky builders in registered modules, and marks offline encoders."""
    builders = sg.discover_metal_kernel_builders(REPO_ROOT)
    assert len(builders) >= 45
    assert sum(len(b) for _, b in builders.values()) >= 220
    assert sg.check_registry_coverage(REPO_ROOT) == []

    # Sneaky uncollected builder added inside an ALREADY-REGISTERED module (`fast_shared.argmax`) must be caught!
    fake_argmax = tmp_path / "packages" / "fast-shared" / "src" / "fast_shared" / "argmax.py"
    fake_argmax.parent.mkdir(parents=True)
    fake_argmax.write_text(
        "import mlx.core as mx\n"
        "def _get_argmax_conf_kernel():\n"
        "    return mx.fast.metal_kernel(name='ok', input_names=['x'], output_names=['y'], source='')\n"
        "def _sneaky_unregistered_builder():\n"
        "    return mx.fast.metal_kernel(name='sneaky', input_names=['x'], output_names=['y'], source='')\n",
        encoding="utf-8",
    )
    missing = sg.check_registry_coverage(tmp_path)
    assert missing == ["fast_shared.argmax:_sneaky_unregistered_builder"]

    # Verify evaluate_ratchet labels builder-level gaps as unregistered_builder
    verdict = sg.evaluate_ratchet([], mode="strict", gpu_generation="apple9", unregistered_modules=missing)
    assert verdict.passed is False
    assert verdict.failures[0]["kind"] == "unregistered_builder"
    assert verdict.failures[0]["builder"] == "fast_shared.argmax:_sneaky_unregistered_builder"

    # Verify offline encoders are marked is_hot_path=False while hot kernels default to is_hot_path=True
    specs = sg.collect_repo_kernels(
        REPO_ROOT,
        modules=["fast_shared.l5_metal", "fast_shared.l5_d8", "fast_search.vpack"],
    )
    by_key = {s.key: s for s in specs}
    for offline_key in (
        "fast_shared.l5_metal::l5_enc_fast_r4_dg1",
        "fast_shared.l5_d8::l5_d8_enc_3bpw_fast_fwht128",
        "fast_search.vpack::vpack_l5_r4_block_encoder",
        "fast_search.vpack::vpack_l5_r4_warped_block_encoder",
    ):
        assert offline_key in by_key, f"Missing expected offline encoder spec: {offline_key}"
        assert by_key[offline_key].is_hot_path is False
    assert by_key["fast_shared.l5_metal::l5_bsep_mt_bm8_r4_rn2_dg1_bf16"].is_hot_path is True


@_REQUIRES_METAL
def test_fsgzap_part_b_l5_b_sep_mt_zero_spill_all_variants() -> None:
    """Verify `l5_metal._get_l5_b_sep_mt_kernel` compiles with 0 B Mach-O stack spill across bm=2/4/8, r=3/4/5, rn=1/2."""
    from fast_shared import l5_metal as lm

    ctx = sg._CollectorCtx(REPO_ROOT, "fast-shared", "fast_shared.l5_metal")
    for bm in (2, 4, 8):
        for r, rn in ((3, 2), (4, 2), (5, 1), (5, 2)):
            for dt, tm in (("bf16", "bfloat16_t"), ("f16", "half"), ("f32", "float")):
                if bm == 2 and dt != "bf16":
                    continue
                ctx.capture_one(
                    f"l5_bsep_mt_bm{bm}_r{r}_rn{rn}_{dt}",
                    lm,
                    lambda bm=bm, r=r, rn=rn: lm._get_l5_b_sep_mt_kernel(
                        bm=bm,
                        box_bits=r,
                        k_lanes=8,
                        rn=rn,
                        tg_simds=4,
                        symmetric=True,
                        use_subgain=True,
                        dual_grid=(r >= 4),
                    ),
                    t_metal=tm,
                )
    results = sg.audit_kernel_specs(ctx.specs, max_workers=8)
    for res in results:
        assert res.status == "ok", f"{res.key} failed: {res.compile_error}"
        assert res.spill_bytes == 0, f"{res.key} spilled {res.spill_bytes} B"
        assert res.const_device_violation is False, f"{res.key} const_device violation: {res.const_device_error}"
