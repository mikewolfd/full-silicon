#!/usr/bin/env python3
"""Zero-Float Pure-Stdlib Exact-Q Replay Checker for Package 2 (fs-ppfk & fs-8mfo).

Runs under `python3 -S -B` with ZERO float/complex literals, ZERO `/` operators
(all rational division via exact `qdiv`), ZERO `float()`/`round()`/`from_float` calls,
and ZERO third-party imports (self-audited via Python `ast` before execution).

Verifies:
  1. GAAC blk64 framed bit-budget thresholds (B <= 787 <-> bw <= 227/64; exact 1.30x <-> bw <= 185/52)
     on real Qwen3.5-4B (K=1.349, V=1.347) and all 8 real Gemma-4-E2B K/V slabs, plus power-of-two bw.
  2. GAAC blk64 zero-exponent cliff (minE=0, bw >= 7 -> B >= 1008; exp >= 128 -> bw = 8 -> B >= 1072 > 1024)
     and exact critical contamination fractions under i.i.d. uniform zero placement for BOTH:
       - bwZero = 8 (exp >= 128 per zero block): q* = 179/5629, killed at p >= 1/1600;
       - bwZero = 7 (exp >= 120 per zero block): q* = 179/4329, PASSES at p = 1/1600 (1.3007x),
         killed at p >= 1/1500 exact and p >= 1/1450 via Bernoulli bound.
  3. SplitZip Top-16 vs LoomKV v1 exact asymptotic storage crossover (e7 - 3*e16 > 1/8) on real
     Qwen3.5-4B, all 8 real Gemma-4-E2B layers, and broad-exponent MoE slabs.
  4. Steady-state pipelined NVMe (4.1 GB/s) E2E Dominance on real M5 Qwen3.5-4B K/V slabs (showing
     SplitZip is strictly slower > 1.06x even at R_dec2 = 10^9 GB/s!) AND exact Converse in both
     broad-slab and L1-RAM / fast-SSD-1T regimes.
  5. Five deliberate negative controls (including bwZero = 7 at p = 1/1600 boundary check) that MUST fail.
"""
from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import sys


ALLOWED_IMPORTS = {"__future__", "ast", "fractions", "pathlib", "sys"}


def audit_self_zero_float_and_stdlib() -> None:
    """AST-audit this script: reject floats, complex, `/`, float/round/from_float, and non-stdlib imports."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(Path(__file__).name))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise AssertionError(f"Forbidden float/complex literal {node.value!r} at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            raise AssertionError(f"Forbidden `/` operator at line {node.lineno}; use qdiv() or Fraction()")
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            raise AssertionError(f"Forbidden `/=` operator at line {node.lineno}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("float", "round", "complex"):
                raise AssertionError(f"Forbidden call {node.func.id}() at line {node.lineno}")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "from_float":
                raise AssertionError(f"Forbidden call .from_float() at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    raise AssertionError(f"Forbidden import {alias.name!r} at line {node.lineno}")
        if isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                raise AssertionError(f"Forbidden import-from {node.module!r} at line {node.lineno}")


def qdiv(a: Fraction, b: Fraction) -> Fraction:
    """Exact rational division without `/` syntax (guaranteed zero float coercion)."""
    assert type(a) is Fraction and type(b) is Fraction and b != 0
    return Fraction(a.numerator * b.denominator, a.denominator * b.numerator)


def fmt_dec(x: Fraction, digits: int = 6) -> str:
    """Format an exact Fraction to a decimal string using pure integer arithmetic (zero floats)."""
    assert type(x) is Fraction
    neg = x < 0
    ax = -x if neg else x
    scale = 10 ** digits
    scaled = (ax.numerator * scale) // ax.denominator
    whole = scaled // scale
    frac = scaled % scale
    sign = "-" if neg else ""
    return f"{sign}{whole}.{frac:0{digits}d}"


def gaac_blk_bits(bw: Fraction, hdr: int, off: int) -> Fraction:
    return Fraction(hdr + off, 1) + Fraction(64, 1) * (bw + Fraction(8, 1))


def loom_bytes(e7: Fraction) -> Fraction:
    return Fraction(11, 8) + e7


def splitzip_bytes(e16: Fraction) -> Fraction:
    return Fraction(3, 2) + Fraction(3, 1) * e16


def t_pipe(n_bytes: Fraction, ratio: Fraction, r_src: Fraction, r_dec: Fraction) -> Fraction:
    t_io = qdiv(n_bytes, ratio * r_src)
    t_cpu = qdiv(n_bytes, r_dec)
    return t_io if t_io >= t_cpu else t_cpu


# Real Stage-0 probe receipts expressed as exact Fractions (zero floats):
# From receipt_gpu_qwen35_kv_gdn.json and receipt_gpu_gemma4_bellows.json
QWEN35_GAAC_PROBES = [
    ("Qwen3.5-4B mean K", Fraction(1349, 1000)),
    ("Qwen3.5-4B mean V", Fraction(1347, 1000)),
]

GEMMA4_E2B_SLABS = [
    # (label, top7_cov, top16_cov, gaac_12b_probe_ratio)
    ("L0 SWA K", Fraction(9427, 10000), Fraction(9996, 10000), Fraction(1332, 1000)),
    ("L0 SWA V", Fraction(9526, 10000), Fraction(9999, 10000), Fraction(1343, 1000)),
    ("L4 Full K", Fraction(9745, 10000), Fraction(9999, 10000), Fraction(1366, 1000)),
    ("L4 Full V", Fraction(9695, 10000), Fraction(9996, 10000), Fraction(1357, 1000)),
    ("L9 Full K", Fraction(9670, 10000), Fraction(9998, 10000), Fraction(1357, 1000)),
    ("L9 Full V", Fraction(9624, 10000), Fraction(9997, 10000), Fraction(1346, 1000)),
    ("L14 Full K", Fraction(9459, 10000), Fraction(9997, 10000), Fraction(1353, 1000)),
    ("L14 Full V", Fraction(9704, 10000), Fraction(9998, 10000), Fraction(1357, 1000)),
]


def run_positive_checks() -> None:
    gate_1p30 = Fraction(13, 10)
    b1024 = Fraction(1024, 1)

    # Check 1: GAAC blk64 framed bit-budget & 1.30x kill gate
    assert 13 * 787 <= 10240 < 13 * 788
    assert gaac_blk_bits(Fraction(227, 64), 16, 32) == Fraction(787, 1)
    assert qdiv(b1024, gaac_blk_bits(Fraction(185, 52), 16, 32)) == gate_1p30
    assert qdiv(b1024, gaac_blk_bits(Fraction(367, 100), 16, 32)) < gate_1p30
    assert qdiv(b1024, gaac_blk_bits(Fraction(386, 100), 16, 32)) < gate_1p30

    qwen_lines = []
    for label, r_probe in QWEN35_GAAC_PROBES:
        b_probe = qdiv(b1024, r_probe)
        bw_inferred = qdiv(b_probe - Fraction(524, 1), Fraction(64, 1))
        b_48 = b_probe + Fraction(36, 1)
        r_48 = qdiv(b1024, b_48)
        b_32 = b_probe + Fraction(20, 1)
        r_32 = qdiv(b1024, b_32)
        assert bw_inferred > Fraction(185, 52)
        assert b_48 > Fraction(787, 1)
        assert r_48 < gate_1p30
        assert r_32 > gate_1p30  # Only 32b superblock framing clears 1.30x when zero-free!
        qwen_lines.append(
            f"  {label}: bw={fmt_dec(bw_inferred)}, r_48={fmt_dec(r_48)} < 1.30 (FAIL), "
            f"r_32={fmt_dec(r_32)} > 1.30 (zero-free only)"
        )

    gemma_fail_48 = 0
    for _, _, _, r_probe in GEMMA4_E2B_SLABS:
        b_48 = qdiv(b1024, r_probe) + Fraction(36, 1)
        if qdiv(b1024, b_48) < gate_1p30:
            gemma_fail_48 += 1
    assert gemma_fail_48 == 7  # 7/8 Gemma-4-E2B slabs fail 1.30x under 48b framing!

    b_p2_48 = gaac_blk_bits(Fraction(4, 1), 16, 32)
    b_p2_32 = gaac_blk_bits(Fraction(4, 1), 16, 16)
    assert b_p2_48 == Fraction(816, 1) and qdiv(b1024, b_p2_48) == Fraction(64, 51) < gate_1p30
    assert b_p2_32 == Fraction(800, 1) and qdiv(b1024, b_p2_32) == Fraction(32, 25) < gate_1p30
    print("[PASS 1/5] GAAC blk64 framed bit-budget exact Q:\n" + "\n".join(qwen_lines))
    print(f"  Gemma-4-E2B: {gemma_fail_48}/8 layers fail 1.30x with 48b framing; pow2 bw>=4 fails even at 32b ({fmt_dec(Fraction(32, 25))})")

    # Check 2: GAAC blk64 zero-exponent cliff & critical contamination fraction (i.i.d. uniform zeros)
    b_zero_bw7 = gaac_blk_bits(Fraction(7, 1), 16, 32)
    b_zero_bw8 = gaac_blk_bits(Fraction(8, 1), 16, 32)
    b_zero_bw8_ideal = gaac_blk_bits(Fraction(8, 1), 12, 0)
    assert b_zero_bw7 == Fraction(1008, 1) and qdiv(b1024, b_zero_bw7) == Fraction(64, 63)
    assert b_zero_bw8 == Fraction(1072, 1) > b1024
    assert b_zero_bw8_ideal == Fraction(1036, 1) > b1024

    bw0 = Fraction(367, 100)
    # Regime A: bwZero = 8 (each zero block contains exp >= 128, i.e. |x| >= 2.0)
    q_star_8 = qdiv(
        Fraction(10240, 1) - Fraction(13, 1) * (Fraction(32 + 512, 1) + Fraction(64, 1) * bw0),
        Fraction(832, 1) * (Fraction(8, 1) - bw0),
    )
    assert q_star_8 == Fraction(179, 5629)
    for p_zero in (Fraction(1, 1600), Fraction(1, 1000), Fraction(1, 200)):
        q_bern = qdiv(Fraction(64, 1) * p_zero, Fraction(1, 1) + Fraction(64, 1) * p_zero)
        q_exact = Fraction(1, 1) - (Fraction(1, 1) - p_zero) ** 64
        assert q_star_8 < q_bern <= q_exact
        mean_b_exact = Fraction(32 + 512, 1) + Fraction(64, 1) * ((Fraction(1, 1) - q_exact) * bw0 + q_exact * Fraction(8, 1))
        assert qdiv(b1024, mean_b_exact) < gate_1p30

    # Regime B: bwZero = 7 (weaker cliff: each zero block only guaranteed exp >= 120, i.e. |x| >= 2^-7)
    q_star_7 = qdiv(
        Fraction(10240, 1) - Fraction(13, 1) * (Fraction(32 + 512, 1) + Fraction(64, 1) * bw0),
        Fraction(832, 1) * (Fraction(7, 1) - bw0),
    )
    assert q_star_7 == Fraction(179, 4329)
    # Sharp boundary check: at p = 1/1600 with bwZero = 7, exact ratio PASSES 1.30x (1.300748x)!
    q_ex_1600 = Fraction(1, 1) - (Fraction(1, 1) - Fraction(1, 1600)) ** 64
    r_bw7_1600 = qdiv(b1024, Fraction(32 + 512, 1) + Fraction(64, 1) * ((Fraction(1, 1) - q_ex_1600) * bw0 + q_ex_1600 * Fraction(7, 1)))
    assert q_ex_1600 < q_star_7 and r_bw7_1600 > gate_1p30
    # At p = 1/1500 exact kills 1.30x; at p = 1/1450 even the Bernoulli lower bound kills 1.30x!
    q_ex_1500 = Fraction(1, 1) - (Fraction(1, 1) - Fraction(1, 1500)) ** 64
    r_bw7_1500 = qdiv(b1024, Fraction(32 + 512, 1) + Fraction(64, 1) * ((Fraction(1, 1) - q_ex_1500) * bw0 + q_ex_1500 * Fraction(7, 1)))
    assert q_star_7 < q_ex_1500 and r_bw7_1500 < gate_1p30
    q_bern_1450 = qdiv(Fraction(64, 1450), Fraction(1, 1) + Fraction(64, 1450))
    assert q_star_7 < q_bern_1450
    print(
        f"[PASS 2/5] GAAC zero-exponent cliff exact Q (i.i.d. zero placement):\n"
        f"  bw>=7 -> 1008b ({fmt_dec(Fraction(64, 63))}x), bw=8 -> 1072b (expansion)\n"
        f"  bwZero=8 (exp>=128): q*=179/5629 ({fmt_dec(q_star_8)}), killed at p >= 1/1600\n"
        f"  bwZero=7 (exp>=120): q*=179/4329 ({fmt_dec(q_star_7)}), passes at p=1/1600 ({fmt_dec(r_bw7_1600)}x), "
        f"killed at p>=1/1500 exact ({fmt_dec(r_bw7_1500)}x) & p>=1/1450 Bernoulli"
    )

    # Check 3: SplitZip Top-16 vs LoomKV v1 asymptotic storage crossover
    qwen_k_e7 = Fraction(1, 1) - Fraction(9588, 10000)
    qwen_k_e16 = Fraction(1, 1) - Fraction(9998, 10000)
    qwen_v_e7 = Fraction(1, 1) - Fraction(9573, 10000)
    qwen_v_e16 = Fraction(1, 1) - Fraction(9998, 10000)
    for _, e7, e16 in [
        ("Qwen3.5-4B K", qwen_k_e7, qwen_k_e16),
        ("Qwen3.5-4B V", qwen_v_e7, qwen_v_e16),
    ] + [(lbl, Fraction(1, 1) - t7, Fraction(1, 1) - t16) for lbl, t7, t16, _ in GEMMA4_E2B_SLABS]:
        lb = loom_bytes(e7)
        sb = splitzip_bytes(e16)
        assert e7 - Fraction(3, 1) * e16 < Fraction(1, 8)
        assert lb < sb
        assert qdiv(Fraction(2, 1), sb) < qdiv(Fraction(2, 1), lb)

    moe_e7 = Fraction(1, 1) - Fraction(755, 1000)
    moe_e16 = Fraction(1, 1) - Fraction(990, 1000)
    assert moe_e7 - Fraction(3, 1) * moe_e16 == Fraction(215, 1000) > Fraction(1, 8)
    assert splitzip_bytes(moe_e16) < loom_bytes(moe_e7)
    print(
        f"[PASS 3/5] Storage crossover exact Q: LoomKV v1 beats SplitZip on 2/2 Qwen3.5-4B & 8/8 Gemma-4-E2B "
        f"(e7 <= 5.73% < 12.5%); SplitZip beats LoomKV v1 on broad MoE (e7-3*e16={fmt_dec(moe_e7 - 3*moe_e16)} > 0.125)"
    )

    # Check 4: Steady-state pipelined NVMe (4.1 GB/s) E2E Dominance & Converse
    n_slab = Fraction(8 * 1024 * 1024, 1)
    r_ssd = Fraction(41, 10)
    for _, c1, r_dec1, c2, r_dec2 in [
        ("Qwen3.5-4B K (1T)", Fraction(1414, 1000), Fraction(615, 100), Fraction(1332, 1000), Fraction(3031, 100)),
        ("Qwen3.5-4B V (1T)", Fraction(1425, 1000), Fraction(716, 100), Fraction(1333, 1000), Fraction(3041, 100)),
        ("Qwen3.5-4B K (MT)", Fraction(1414, 1000), Fraction(2241, 100), Fraction(1332, 1000), Fraction(3031, 100)),
        ("Qwen3.5-4B K (inf CPU)", Fraction(1414, 1000), Fraction(615, 100), Fraction(1332, 1000), Fraction(10 ** 9, 1)),
    ]:
        assert c1 * r_ssd <= r_dec1
        assert c2 < c1
        t1 = t_pipe(n_slab, c1, r_ssd, r_dec1)
        t2 = t_pipe(n_slab, c2, r_ssd, r_dec2)
        slowdown = qdiv(t2, t1)
        assert t1 < t2
        assert slowdown > Fraction(102, 100)

    c1_moe = qdiv(Fraction(2, 1), loom_bytes(moe_e7))
    c2_moe = qdiv(Fraction(2, 1), splitzip_bytes(moe_e16))
    t1_moe = t_pipe(n_slab, c1_moe, r_ssd, Fraction(294, 100))
    t2_moe = t_pipe(n_slab, c2_moe, r_ssd, Fraction(2012, 100))
    assert c1_moe < c2_moe and c1_moe * r_ssd < Fraction(2012, 100)
    assert t2_moe < t1_moe

    r_ram = Fraction(100, 1)
    t1_ram = t_pipe(n_slab, Fraction(1414, 1000), r_ram, Fraction(615, 100))
    t2_ram = t_pipe(n_slab, Fraction(1332, 1000), r_ram, Fraction(3031, 100))
    assert t2_ram < t1_ram
    speedup_ram = qdiv(t1_ram, t2_ram)
    assert speedup_ram == Fraction(3031, 615) > Fraction(49, 10)

    r_fast_ssd = Fraction(6, 1)
    t1_fssd = t_pipe(n_slab, Fraction(1414, 1000), r_fast_ssd, Fraction(615, 100))
    t2_fssd = t_pipe(n_slab, Fraction(1332, 1000), r_fast_ssd, Fraction(3031, 100))
    assert t2_fssd < t1_fssd
    print(
        f"[PASS 4/5] Pipelined NVMe Dominance & Converse exact Q:\n"
        f"  4.1 GB/s NVMe narrow Qwen3.5-4B K: SplitZip is {fmt_dec(Fraction(1414, 1332))}x SLOWER (> 1.02x KILL) even at 10^9 GB/s CPU\n"
        f"  Converse (i) broad MoE NVMe: SplitZip wins ({fmt_dec(qdiv(t1_moe, t2_moe))}x faster)\n"
        f"  Converse (ii) L1 RAM 1T: SplitZip wins ({fmt_dec(speedup_ram)}x faster); 6 GB/s SSD 1T: SplitZip wins ({fmt_dec(qdiv(t1_fssd, t2_fssd))}x faster)"
    )


def run_negative_controls() -> None:
    """Deliberate negative controls: EVERY check below MUST raise AssertionError."""
    controls_failed_as_expected = 0
    b1024 = Fraction(1024, 1)

    # Negative Control 1: Falsely claim Qwen3.5-4B K GAAC clears 1.30x with 48b framing
    try:
        b_48 = qdiv(b1024, Fraction(1349, 1000)) + Fraction(36, 1)
        assert qdiv(b1024, b_48) >= Fraction(13, 10), "NegCtrl1 rejected false GAAC 48b >= 1.30x claim"
    except AssertionError:
        controls_failed_as_expected += 1
    else:
        raise RuntimeError("Negative Control 1 unexpectedly PASSED!")

    # Negative Control 2: Falsely claim SplitZip beats LoomKV v1 E2E on 4.1 GB/s NVMe narrow slab via huge CPU speed
    try:
        n_slab = Fraction(8 * 1024 * 1024, 1)
        t1 = t_pipe(n_slab, Fraction(1414, 1000), Fraction(41, 10), Fraction(615, 100))
        t2 = t_pipe(n_slab, Fraction(1332, 1000), Fraction(41, 10), Fraction(10 ** 9, 1))
        assert t2 <= t1, "NegCtrl2 rejected false SplitZip NVMe speedup on narrow slab"
    except AssertionError:
        controls_failed_as_expected += 1
    else:
        raise RuntimeError("Negative Control 2 unexpectedly PASSED!")

    # Negative Control 3: Falsely claim GAAC with 32b framing, bwZero=8, and p_0 = 1/1000 zeros clears 1.30x
    try:
        p0 = Fraction(1, 1000)
        q = Fraction(1, 1) - (Fraction(1, 1) - p0) ** 64
        bw0 = Fraction(367, 100)
        b_mean = Fraction(32 + 512, 1) + Fraction(64, 1) * ((Fraction(1, 1) - q) * bw0 + q * Fraction(8, 1))
        assert qdiv(b1024, b_mean) >= Fraction(13, 10), "NegCtrl3 rejected false zero-contaminated GAAC >= 1.30x"
    except AssertionError:
        controls_failed_as_expected += 1
    else:
        raise RuntimeError("Negative Control 3 unexpectedly PASSED!")

    # Negative Control 4: Falsely claim SplitZip uses fewer bytes than LoomKV v1 on narrow Gemma-4-E2B L0 K
    try:
        e7 = Fraction(1, 1) - Fraction(9427, 10000)
        e16 = Fraction(1, 1) - Fraction(9996, 10000)
        assert splitzip_bytes(e16) <= loom_bytes(e7), "NegCtrl4 rejected false SplitZip narrow-slab size win"
    except AssertionError:
        controls_failed_as_expected += 1
    else:
        raise RuntimeError("Negative Control 4 unexpectedly PASSED!")

    # Negative Control 5: Falsely claim bwZero=7 is already killed at p_0 = 1/1600 (it actually PASSES at 1.300748x!)
    try:
        p0 = Fraction(1, 1600)
        q = Fraction(1, 1) - (Fraction(1, 1) - p0) ** 64
        bw0 = Fraction(367, 100)
        b_mean = Fraction(32 + 512, 1) + Fraction(64, 1) * ((Fraction(1, 1) - q) * bw0 + q * Fraction(7, 1))
        assert qdiv(b1024, b_mean) < Fraction(13, 10), "NegCtrl5 rejected overclaimed bwZero=7 kill at p=1/1600"
    except AssertionError:
        controls_failed_as_expected += 1
    else:
        raise RuntimeError("Negative Control 5 unexpectedly PASSED!")

    assert controls_failed_as_expected == 5
    print(f"[PASS 5/5] All {controls_failed_as_expected}/5 deliberate negative controls FAILED as expected")


def main() -> int:
    audit_self_zero_float_and_stdlib()
    print("[PASS 0/5] Self-AST audit: 0 float/complex literals, 0 `/` ops, 0 float/round/from_float calls, pure stdlib")
    run_positive_checks()
    run_negative_controls()
    print("ALL PACKAGE 2 (GAAC & SplitZip/LoomKV Roofline) EXACT-Q CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
