#!/usr/bin/env python3
"""Zero-Float Exact-Q Replay Checker for Package 4 (`fs-bnu8`):
BellowsKV Cross-Layer Hidden-State Sharing Capacity & Decode-Compute Impossibility Theorem
(+ Low-Rank `xKV` Separation Boundary).

Executes under `python3 -S -B` with pure stdlib only (`ast`, `fractions`, `pathlib`, `sys`),
ZERO float literals, ZERO `float()` calls, AST self-audit, exact rational verification of
all 4 Gemma-4 + Llama-3.1-8B + Qwen2.5-7B capacity ratios, idealized single-query (q = 1)
decode MAC blowups, Apple9/Apple10 ridge-point comparisons, iso-regime & factored cross-regime
low-rank `xKV` reconstruction-FLOP separation bounds (omitting SVD build cost), and deliberate
negative controls.
"""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import sys


def fmt_dec(x: Fraction, places: int = 3) -> str:
    """Format an exact Fraction as a fixed-point decimal string using pure integer arithmetic."""
    neg = x < 0
    ax = -x if neg else x
    scale = 10 ** places
    scaled = (ax.numerator * scale + ax.denominator // 2) // ax.denominator
    whole, frac = divmod(scaled, scale)
    sign = "-" if neg and (whole != 0 or frac != 0) else ""
    return f"{sign}{whole}.{frac:0{places}d}"


def ast_audit_zero_float(script_path: Path) -> None:
    """AST-audit this script to certify zero float literals, zero float() casts, and pure stdlib imports."""
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    allowed_imports = {"__future__", "ast", "fractions", "pathlib", "sys"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Forbidden float literal found at line {node.lineno}: {node.value!r}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            raise AssertionError(f"Forbidden float() call found at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in allowed_imports:
                    raise AssertionError(f"Disallowed import at line {node.lineno}: {alias.name}")
        if isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in allowed_imports:
                raise AssertionError(f"Disallowed from-import at line {node.lineno}: {node.module}")


def bellows_ratio(n: int, kappa: int, n_kv: int, d_head: int, H: int) -> Fraction:
    return Fraction(n * kappa * n_kv * d_head, H)


def sdpa_flops(L: int, n_q: int, d_head: int) -> Fraction:
    return Fraction(4 * L * n_q * d_head)


def sdpa_key_only_flops(L: int, n_q: int, d_head: int) -> Fraction:
    return Fraction(2 * L * n_q * d_head)


def expand_flops(L: int, kappa: int, H: int, n_kv: int, d_head: int) -> Fraction:
    return Fraction(2 * L * kappa * H * n_kv * d_head)


def fused_ai(n: int, L: int, D_kv: int, H: int, b_x: Fraction, b_w: Fraction) -> Fraction:
    return Fraction(2 * n * L * H * D_kv) / (Fraction(L * H) * b_x + Fraction(n * H * D_kv) * b_w)


def xkv_ratio(n: int, kappa: int, n_kv: int, d_head: int, r: int) -> Fraction:
    return Fraction(n * kappa * n_kv * d_head, r)


def xkv_finite_ratio(L: int, n: int, kappa: int, n_kv: int, d_head: int, r: int) -> Fraction:
    return Fraction(L * n * kappa * n_kv * d_head, r * (L + n * kappa * n_kv * d_head))


def xkv_reload_flops(L: int, n: int, kappa: int, n_kv: int, d_head: int, r: int) -> Fraction:
    return Fraction(2 * L * r * n * kappa * n_kv * d_head)


def check_models_and_rooflines() -> None:
    # (name, kappa, n_kv, d_head, H, n_q, full_stride, exp_n2, exp_n_min_1p8x, exp_full_blowup, exp_konly_blowup)
    models = [
        ("Gemma-4-E2B",     2, 1, 512, 1536,  8, 5, Fraction(4, 3),   3, Fraction(192),  Fraction(192)),
        ("Gemma-4-E4B",     2, 2, 512, 2560,  8, 6, Fraction(8, 5),   3, Fraction(640),  Fraction(640)),
        ("Gemma-4-26B-A4B", 1, 2, 512, 2816, 16, 6, Fraction(8, 11),  5, Fraction(176),  Fraction(352)),
        ("Gemma-4-31B",     1, 4, 512, 5376, 32, 6, Fraction(16, 21), 5, Fraction(336),  Fraction(672)),
        ("Llama-3.1-8B",    2, 8, 128, 4096, 32, 1, Fraction(1, 1),   4, Fraction(1024), Fraction(1024)),
        ("Qwen2.5-7B",      2, 4, 128, 3584, 28, 1, Fraction(4, 7),   7, Fraction(512),  Fraction(512)),
    ]

    # Exact Apple Silicon ridges (FLOP/byte) from m4-vs-m5-architecture.md:
    #   M4 Pro empirical: 7.38 TF / 192 GB/s = 7380 / 192 = 615/16 (38.4375 FLOP/B)
    #   Base M5 empirical: 11.66 TF / 123.4 GB/s = 116600 / 1234 = 58300/617 (94.489 FLOP/B)
    #   Generous upper ceiling: 180 FLOP/B
    ridge_m4_pro = Fraction(7380, 192)
    ridge_m5_base = Fraction(116600, 1234)
    ridge_upper = Fraction(180, 1)
    assert ridge_m4_pro < ridge_m5_base < ridge_upper

    gate_1p8 = Fraction(9, 5)
    L_ref = 32768

    print("[PASS] Exact BellowsKV Capacity, Minimum 1.8x Span, Apples-to-Apples MAC Blowup & Apple Silicon Compute-Wall:")
    for name, kappa, n_kv, d_head, H, n_q, stride, exp_n2, exp_n_min, exp_full, exp_konly in models:
        G = n_q // n_kv
        assert G * n_kv == n_q
        r_n2 = bellows_ratio(2, kappa, n_kv, d_head, H)
        assert r_n2 == exp_n2

        # Exact minimum span for 1.8x gate
        for n_small in range(exp_n_min):
            assert bellows_ratio(n_small, kappa, n_kv, d_head, H) < gate_1p8
        r_min = bellows_ratio(exp_n_min, kappa, n_kv, d_head, H)
        assert r_min >= gate_1p8
        layer_span = (exp_n_min - 1) * stride

        # Exact single-query (q=1) full SDPA MAC blowup: W_K(+W_V) / (Q·K^T + P·V) = kappa * H / (2 * G)
        blowup_full = expand_flops(L_ref, kappa, H, n_kv, d_head) / sdpa_flops(L_ref, n_q, d_head)
        blowup_gqa = Fraction(kappa * H, 2 * G)
        assert blowup_full == blowup_gqa == exp_full

        # Exact apples-to-apples K-only MAC blowup: W_K (kappa=1) / Q·K^T = H / G
        blowup_konly = expand_flops(L_ref, 1, H, n_kv, d_head) / sdpa_key_only_flops(L_ref, n_q, d_head)
        assert blowup_konly == Fraction(H, G) == exp_konly

        # Compute-wall vs KV-bandwidth-wall slowdown: (2 * H / b_kv) / ridge
        D_kv = kappa * n_kv * d_head
        slow_bf16_m4 = Fraction(2 * H, 2) / ridge_m4_pro
        slow_bf16_m5 = Fraction(2 * H, 2) / ridge_m5_base
        slow_q4_m5 = (Fraction(2 * H) / Fraction(1, 2)) / ridge_m5_base
        slow_fp32_upper = Fraction(2 * H, 4) / ridge_upper
        assert slow_fp32_upper >= Fraction(64, 15)
        assert Fraction(2 * H, 2) / ridge_upper >= Fraction(128, 15)
        assert (Fraction(2 * H) / Fraction(1, 2)) / ridge_upper >= Fraction(512, 15)

        # Fused zero-writeback AI at L = 32768, n = 2, BF16 X and BF16 W
        ai_fused_n2 = fused_ai(2, L_ref, D_kv, H, Fraction(2), Fraction(2))
        assert ai_fused_n2 >= Fraction(2 * D_kv, 2)
        assert ai_fused_n2 > Fraction(5) * ridge_upper

        print(
            f"       {name:15s}: n2={str(r_n2):5s} ({fmt_dec(r_n2)}x), "
            f"n_min(1.8x)={exp_n_min} (span={layer_span:2d}L), "
            f"MAC_full={blowup_full}x (K-only={blowup_konly}x), "
            f"slowdown[BF16@M4Pro={fmt_dec(slow_bf16_m4, 1)}x, BF16@M5={fmt_dec(slow_bf16_m5, 1)}x, "
            f"Q4@M5={fmt_dec(slow_q4_m5, 1)}x], AI_fused={fmt_dec(ai_fused_n2, 1)} FLOP/B"
        )

    # Specifically certify Gemma-4-26B-A4B & 31B n=2 expansion + Qwen2.5-7B expansion + Llama break-even
    assert bellows_ratio(2, 1, 2, 512, 2816) == Fraction(8, 11) < Fraction(1)
    assert bellows_ratio(2, 1, 4, 512, 5376) == Fraction(16, 21) < Fraction(1)
    assert bellows_ratio(2, 2, 4, 128, 3584) == Fraction(4, 7) < Fraction(1)
    assert bellows_ratio(2, 2, 8, 128, 4096) == Fraction(1)


def check_xkv_separation() -> None:
    # Low-rank xKV on resting .pfxd disk (fs-7dpm):
    # Example: Gemma-4-31B 5 global layers (D_kv = 2048, n = 5 -> total width 10240), L = 32768, M = 100 decode steps
    L, n, kappa, n_kv, d_head, H, M = 32768, 5, 1, 4, 512, 5376, 100
    rho = Fraction(4, 1)  # 4x compression target
    total_width = n * kappa * n_kv * d_head  # 10240
    # Asymptotic max rank r <= 10240 / 4 = 2560
    r_asym_max = int(Fraction(total_width) / rho)
    assert r_asym_max == 2560
    assert xkv_ratio(n, kappa, n_kv, d_head, r_asym_max) == rho
    assert xkv_ratio(n, kappa, n_kv, d_head, r_asym_max + 1) < rho

    # Finite-context max rank including basis matrix U of size r * 10240 at L = 32768
    r_fin_exact = Fraction(L * total_width) / (rho * Fraction(L + total_width))
    r_fin = r_fin_exact.numerator // r_fin_exact.denominator  # floor = 1950
    assert xkv_finite_ratio(L, n, kappa, n_kv, d_head, r_fin) >= rho
    assert xkv_finite_ratio(L, n, kappa, n_kv, d_head, r_fin + 1) < rho

    # Iso-regime single-pass reconstruction GEMM ratio = r / H (intrinsic rank separation; omits SVD build cost)
    r_test = 256
    xkv_single_pass = xkv_reload_flops(L, n, kappa, n_kv, d_head, r_test)
    bellows_single_pass = Fraction(n) * expand_flops(L, kappa, H, n_kv, d_head)
    iso_ratio = xkv_single_pass / bellows_single_pass
    assert iso_ratio == Fraction(r_test, H) == Fraction(1, 21)

    # Cross-regime resting-disk .pfxd one-shot reload amortized across M = 100 steps vs online per-step BellowsKV:
    # Explicitly factored into intrinsic rank factor (r / H = 1/21) * serving-regime factor (1 / M = 1/100)
    # where the 1/M factor comes strictly from holding reconstructed KV uncompressed in live RAM during decode.
    xkv_amortized_per_step = xkv_single_pass / Fraction(M)
    cross_regime_ratio = xkv_amortized_per_step / bellows_single_pass
    assert cross_regime_ratio == Fraction(r_test, H) * Fraction(1, M) == Fraction(1, 2100)

    print(
        f"[PASS] Low-rank xKV separation (Gemma-4-31B 5 global layers, rho=4x, L={L}, M={M}): "
        f"r_asym_max={r_asym_max}, r_finite_max={r_fin} (exact {fmt_dec(r_fin_exact, 2)}); "
        f"iso-regime single-pass compute ratio r/H = {iso_ratio} (21x intrinsic); "
        f"cross-regime resting-disk .pfxd reload vs online BellowsKV = (r/H)*(1/M) = {iso_ratio}*(1/{M}) = {cross_regime_ratio}."
    )


def check_negative_controls() -> None:
    """Deliberate negative controls that MUST fail their false assertions."""
    neg_passed = 0

    # Negative Control 1: Falsely claiming BellowsKV compresses RAM (>= 1x) at n = 2 on Gemma-4-26B-A4B
    try:
        assert bellows_ratio(2, 1, 2, 512, 2816) >= Fraction(1)
        raise RuntimeError("NEGATIVE CONTROL 1 UNEXPECTEDLY PASSED!")
    except AssertionError:
        neg_passed += 1

    # Negative Control 2: Falsely claiming n = 4 meets the 1.8x gate on Gemma-4-31B
    try:
        assert bellows_ratio(4, 1, 4, 512, 5376) >= Fraction(9, 5)
        raise RuntimeError("NEGATIVE CONTROL 2 UNEXPECTEDLY PASSED!")
    except AssertionError:
        neg_passed += 1

    # Negative Control 3: Falsely claiming BellowsKV compute time beats BF16 KV DRAM time on Base M5 (ridge 94.5 FLOP/B)
    try:
        ridge_m5 = Fraction(116600, 1234)
        H_e2b = 1536
        assert Fraction(2 * H_e2b, 2) <= ridge_m5
        raise RuntimeError("NEGATIVE CONTROL 3 UNEXPECTEDLY PASSED!")
    except AssertionError:
        neg_passed += 1

    # Negative Control 4: Falsely claiming xKV with rank r above (n * D_kv) / rho still reaches compression >= rho
    try:
        assert xkv_ratio(5, 1, 4, 512, 2561) >= Fraction(4, 1)
        raise RuntimeError("NEGATIVE CONTROL 4 UNEXPECTEDLY PASSED!")
    except AssertionError:
        neg_passed += 1

    # Negative Control 5: Falsely claiming iso-regime xKV beats BellowsKV FLOPs when rank r >= H
    try:
        assert xkv_reload_flops(32768, 5, 1, 4, 512, 5376) < Fraction(5) * expand_flops(32768, 1, 5376, 4, 512)
        raise RuntimeError("NEGATIVE CONTROL 5 UNEXPECTEDLY PASSED!")
    except AssertionError:
        neg_passed += 1

    assert neg_passed == 5
    print(f"[PASS] All {neg_passed}/5 deliberate negative controls failed as required.")


def main() -> int:
    ast_audit_zero_float(Path(__file__))
    print("[PASS] AST zero-float & pure-stdlib audit passed.")
    check_models_and_rooflines()
    check_xkv_separation()
    check_negative_controls()
    print("ALL PACKAGE 4 (fs-bnu8) EXACT-Q REPLAY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
