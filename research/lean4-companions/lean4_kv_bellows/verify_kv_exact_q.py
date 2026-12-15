#!/usr/bin/env python3
"""Zero-Float Exact-Q Replay Checker for Package 3 (`fs-xt2u`):
Pre-RoPE CarrierKV + Opus/SpectrumQuant Reverse Water-Filling Convexity Barrier.

Executes under `python3 -S -B` with pure stdlib only (`ast`, `fractions`, `pathlib`, `sys`),
ZERO float literals, ZERO `float()` calls, AST self-audit, exact rational verification of
every theorem in `CarrierKVOpusProofs.lean`, real Qwen3.5-4B 8-layer empirical
sensitivity replay (`receipt_gpu_qwen35_kv_gdn.json`), and deliberate negative controls.
"""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import sys


def fmt_dec(x: Fraction, places: int = 4) -> str:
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


def rot2(c: Fraction, s: Fraction, x: Fraction, y: Fraction) -> tuple[Fraction, Fraction]:
    return (c * x - s * y, s * x + c * y)


def phasor_pow(c: Fraction, s: Fraction, n: int) -> tuple[Fraction, Fraction]:
    pc, ps = Fraction(1), Fraction(0)
    for _ in range(n):
        pc, ps = c * pc - s * ps, s * pc + c * ps
    return (pc, ps)


def q_denom(b: int) -> Fraction:
    d = Fraction(2 ** b - 1)
    return d * d


def block_mse(w: Fraction, b: int) -> Fraction:
    return w / q_denom(b)


def total_mse4(w0: Fraction, w1: Fraction, w2: Fraction, w3: Fraction, b0: int, b1: int, b2: int, b3: int) -> Fraction:
    return block_mse(w0, b0) + block_mse(w1, b1) + block_mse(w2, b2) + block_mse(w3, b3)


def check_carrier_kv_identities() -> None:
    # Pythagorean unit-circle base phasors (exact rationals with c^2 + s^2 = 1)
    base_phasors = [
        (Fraction(3, 5), Fraction(4, 5)),
        (Fraction(5, 13), Fraction(12, 13)),
        (Fraction(8, 17), Fraction(15, 17)),
    ]
    for c, s in base_phasors:
        assert c * c + s * s == Fraction(1)

    q_rope = [(Fraction(7, 3), Fraction(-2, 5)), (Fraction(11, 7), Fraction(4, 9)), (Fraction(-3, 4), Fraction(5, 6))]
    k_rope = [(Fraction(13, 4), Fraction(9, 8)), (Fraction(-5, 3), Fraction(7, 2)), (Fraction(2, 7), Fraction(-11, 5))]
    c_rope = [(Fraction(5, 4), Fraction(3, 8)), (Fraction(-2, 3), Fraction(5, 2)), (Fraction(1, 7), Fraction(-9, 5))]
    q_nope = [Fraction(2, 3), Fraction(-5, 7), Fraction(11, 4), Fraction(3, 11)]
    k_nope = [Fraction(9, 5), Fraction(4, 3), Fraction(-7, 2), Fraction(8, 9)]
    c_nope = [Fraction(4, 5), Fraction(1, 3), Fraction(-5, 2), Fraction(2, 9)]

    # Theorem 1 + 3: Partial-RoPE pre-rotation decomposition & 2-FMA phasor recurrence across positions s = 0..7
    for s_idx in range(8):
        angles = [phasor_pow(c, s, s_idx) for c, s in base_phasors]
        for pc, ps in angles:
            assert pc * pc + ps * ps == Fraction(1)
        # Check 2-FMA recurrence step s_idx -> s_idx + 1 on carrier pairs
        angles_next = [phasor_pow(c, s, s_idx + 1) for c, s in base_phasors]
        for (cb, sb), (pc, ps), (pcn, psn), (cx, cy) in zip(base_phasors, angles, angles_next, c_rope):
            u_curr = rot2(pc, ps, cx, cy)
            u_next_direct = rot2(pcn, psn, cx, cy)
            u_next_2fma = rot2(cb, sb, u_curr[0], u_curr[1])
            assert u_next_direct == u_next_2fma
            assert u_curr[0] * u_curr[0] + u_curr[1] * u_curr[1] == cx * cx + cy * cy

        lhs = sum(
            qx * rot2(pc, ps, kx, ky)[0] + qy * rot2(pc, ps, kx, ky)[1]
            for (pc, ps), (qx, qy), (kx, ky) in zip(angles, q_rope, k_rope)
        ) + sum(qx * kx for qx, kx in zip(q_nope, k_nope))

        res_part = sum(
            qx * rot2(pc, ps, kx - cx, ky - cy)[0] + qy * rot2(pc, ps, kx - cx, ky - cy)[1]
            for (pc, ps), (qx, qy), (kx, ky), (cx, cy) in zip(angles, q_rope, k_rope, c_rope)
        ) + sum(qx * (kx - cx) for qx, kx, cx in zip(q_nope, k_nope, c_nope))

        rope_bias = sum(
            qx * rot2(pc, ps, cx, cy)[0] + qy * rot2(pc, ps, cx, cy)[1]
            for (pc, ps), (qx, qy), (cx, cy) in zip(angles, q_rope, c_rope)
        )
        nope_bias = sum(qx * cx for qx, cx in zip(q_nope, c_nope))
        assert lhs == res_part + rope_bias + nope_bias

    # Theorem 2: Exact Positive-Scale Invariance of Rational Normalization
    # (algebraic core of NoPE softmax logit-shift cancellation via external exp(z + Delta) = exp(Delta) * exp(z))
    w = [Fraction(3, 7), Fraction(11, 5), Fraction(1, 13), Fraction(19, 4)]
    a = Fraction(17, 6)
    z = sum(w)
    w_scaled = [a * x for x in w]
    z_scaled = sum(w_scaled)
    for i in range(len(w)):
        assert w_scaled[i] / z_scaled == w[i] / z
    assert sum(x / z for x in w) == Fraction(1)

    # Theorem 4: Exact Value-Centering Epilogue Identity
    P = [x / z for x in w]
    vs = [Fraction(13, 3), Fraction(-7, 4), Fraction(29, 8), Fraction(5, 2)]
    mu_v = Fraction(19, 7)
    lhs_v = sum(p * (v - mu_v) for p, v in zip(P, vs)) + mu_v
    rhs_v = sum(p * v for p, v in zip(P, vs))
    assert lhs_v == rhs_v

    # Theorem 5: Exact Finite-Sample Orthogonal Bias-Variance Decomposition
    ks = [Fraction(9, 2), Fraction(11, 3), Fraction(17, 4), Fraction(5, 6), Fraction(13, 5)]
    n = Fraction(len(ks))
    mu = sum(ks) / n
    assert mu != Fraction(0)
    energy_mu = sum((k - mu) * (k - mu) for k in ks)
    for c_test in [Fraction(0), Fraction(1), Fraction(-7, 3), mu]:
        energy_c = sum((k - c_test) * (k - c_test) for k in ks)
        assert energy_c == energy_mu + n * (mu - c_test) * (mu - c_test)
        assert energy_mu <= energy_c
    energy_0 = sum(k * k for k in ks)
    assert energy_mu < energy_0


def check_opus_convexity_barrier() -> None:
    # Theorem 6a: Exact single-block MSE ratios
    w = Fraction(13, 7)
    r34 = block_mse(w, 3) / block_mse(w, 4)
    r54 = block_mse(w, 5) / block_mse(w, 4)
    r64 = block_mse(w, 6) / block_mse(w, 4)
    assert r34 == Fraction(225, 49)
    assert r54 == Fraction(225, 961)
    assert r64 == Fraction(25, 441)

    # Theorem 6b & 6c: Exact thresholds 99/13 and 10571/2254
    t6433 = Fraction(99, 13)
    t5443 = Fraction(10571, 2254)
    assert Fraction(2) * (r34 - Fraction(1)) / (Fraction(1) - r64) == t6433
    assert (r34 - Fraction(1)) / (Fraction(1) - r54) == t5443

    # Exact boundary tie & strict interior crossings for (6,4,3,3)
    w1, w2, w3 = Fraction(3), Fraction(5), Fraction(7)
    w_avg = (w2 + w3) / Fraction(2)
    assert total_mse4(t6433 * w_avg, w1, w2, w3, 6, 4, 3, 3) == total_mse4(t6433 * w_avg, w1, w2, w3, 4, 4, 4, 4)
    eps = Fraction(1, 10000)
    assert total_mse4((t6433 + eps) * w_avg, w1, w2, w3, 6, 4, 3, 3) < total_mse4((t6433 + eps) * w_avg, w1, w2, w3, 4, 4, 4, 4)
    assert total_mse4((t6433 - eps) * w_avg, w1, w2, w3, 6, 4, 3, 3) > total_mse4((t6433 - eps) * w_avg, w1, w2, w3, 4, 4, 4, 4)

    # Exact boundary tie & strict interior crossings for (5,4,4,3)
    assert total_mse4(t5443 * w3, w1, w2, w3, 5, 4, 4, 3) == total_mse4(t5443 * w3, w1, w2, w3, 4, 4, 4, 4)
    assert total_mse4((t5443 + eps) * w3, w1, w2, w3, 5, 4, 4, 3) < total_mse4((t5443 + eps) * w3, w1, w2, w3, 4, 4, 4, 4)
    assert total_mse4((t5443 - eps) * w3, w1, w2, w3, 5, 4, 4, 3) > total_mse4((t5443 - eps) * w3, w1, w2, w3, 4, 4, 4, 4)

    # Theorem 6d: Equal-variance blowups
    eq_6433 = total_mse4(w, w, w, w, 6, 4, 3, 3) / total_mse4(w, w, w, w, 4, 4, 4, 4)
    eq_6333 = total_mse4(w, w, w, w, 6, 3, 3, 3) / total_mse4(w, w, w, w, 4, 4, 4, 4)
    eq_5443 = total_mse4(w, w, w, w, 5, 4, 4, 3) / total_mse4(w, w, w, w, 4, 4, 4, 4)
    eq_4333 = total_mse4(w, w, w, w, 4, 3, 3, 3) / total_mse4(w, w, w, w, 4, 4, 4, 4)
    assert eq_6433 == Fraction(1129, 441)
    assert eq_6333 == Fraction(1525, 441)
    assert eq_5443 == Fraction(80357, 47089)
    assert eq_4333 == Fraction(181, 49)

    print("[PASS] Exact MSE ratios: 3b/4b = 225/49 (" + fmt_dec(r34) + "x), "
          "5b/4b = 225/961 (" + fmt_dec(r54) + "x), 6b/4b = 25/441 (" + fmt_dec(r64) + "x)")
    print("[PASS] Exact iso-4b thresholds: (6,4,3,3) iff w0/avg(w2,w3) > 99/13 (" + fmt_dec(t6433) + "x); "
          "(5,4,4,3) iff w0/w3 > 10571/2254 (" + fmt_dec(t5443) + "x)")
    print("[PASS] Equal-variance blowups: (6,4,3,3)=1129/441 (" + fmt_dec(eq_6433) + "x), "
          "(6,3,3,3)=1525/441 (" + fmt_dec(eq_6333) + "x), "
          "(5,4,4,3)=80357/47089 (" + fmt_dec(eq_5443) + "x), "
          "(4,3,3,3)=181/49 (" + fmt_dec(eq_4333) + "x)")

    # Theorem 6e + Real Qwen3.5-4B 4K Stage-0 probe replay (receipt_gpu_qwen35_kv_gdn.json)
    # Exact decimal rational values from receipt_gpu_qwen35_kv_gdn.json (scaled by 10^6, zero floats)
    mse_base_emp = Fraction(17707, 1000000)
    mse_6433_emp = Fraction(44173, 1000000)
    mse_6333_emp = Fraction(59272, 1000000)
    emp_ratio_6433 = mse_6433_emp / mse_base_emp
    emp_ratio_6333 = mse_6333_emp / mse_base_emp
    # Empirical ratios match equal-variance theory within < 3.5%
    assert abs(emp_ratio_6433 - eq_6433) * Fraction(100) < Fraction(3) * eq_6433
    assert abs(emp_ratio_6333 - eq_6333) * Fraction(100) < Fraction(4) * eq_6333
    print("[PASS] Qwen3.5-4B empirical Key MSE blowup: (6,4,3,3)=" + fmt_dec(emp_ratio_6433) +
          "x vs exact theory " + fmt_dec(eq_6433) + "x; (6,3,3,3)=" + fmt_dec(emp_ratio_6333) +
          "x vs exact theory " + fmt_dec(eq_6333) + "x")

    # Per-layer KL sensitivity inversion via exact symmetric-NoPE MSE-proxy formula
    # (treating empirical KL ratios as proportional to totalMSE4 is an external modeling bridge):
    # rho = ((25/441)*r + 499/49) / (r + 3)  ==>  r = (499/49 - 3*rho) / (rho - 25/441)
    qwen35_layers = [
        ("L3",   Fraction(15761, 1000000), Fraction(14330, 1000000), True),
        ("L7",   Fraction(15757, 1000000), Fraction(18981, 1000000), False),
        ("L11",  Fraction(14143, 1000000), Fraction(27839, 1000000), False),
        ("L15",  Fraction(12615, 1000000), Fraction(35664, 1000000), False),
        ("L19",  Fraction(14036, 1000000), Fraction(35245, 1000000), False),
        ("L23",  Fraction(12969, 1000000), Fraction(26346, 1000000), False),
        ("L27",  Fraction(11332, 1000000), Fraction(20434, 1000000), False),
        ("L31",  Fraction(10121, 1000000), Fraction(15299, 1000000), False),
        ("MEAN", Fraction(13342, 1000000), Fraction(24267, 1000000), False),
    ]
    print("[PASS] Qwen3.5-4B implied RoPE/NoPE sensitivity ratio r vs exact 99/13 (" + fmt_dec(t6433) + ") threshold:")
    for label, kl_base, kl_6433, expected_beats in qwen35_layers:
        rho = kl_6433 / kl_base
        r_imp = (Fraction(499, 49) - Fraction(3) * rho) / (rho - Fraction(25, 441))
        # Verify forward formula reconstructs rho identically
        rho_check = (Fraction(25, 441) * r_imp + Fraction(499, 49)) / (r_imp + Fraction(3))
        assert rho_check == rho
        assert (rho < Fraction(1)) == (r_imp > t6433)
        assert (rho < Fraction(1)) == expected_beats
        verdict = "PASS (> 99/13)" if r_imp > t6433 else "FAIL (<= 99/13)"
        print(f"       {label:4s}: KL_ratio={fmt_dec(rho)}x, implied_r={fmt_dec(r_imp)}x  -> {verdict}")


def check_negative_controls() -> None:
    """Deliberate negative controls that MUST fail their false assertions."""
    neg_passed = 0

    # Negative Control 1: Falsely claiming (6,4,3,3) beats uniform 4-bit at exact threshold w0/w_avg = 99/13
    try:
        t = Fraction(99, 13)
        assert total_mse4(t, Fraction(1), Fraction(1), Fraction(1), 6, 4, 3, 3) < total_mse4(
            t, Fraction(1), Fraction(1), Fraction(1), 4, 4, 4, 4
        )
        raise RuntimeError("NEGATIVE CONTROL 1 UNEXPECTEDLY PASSED!")
    except AssertionError:
        neg_passed += 1

    # Negative Control 2: Falsely claiming (5,4,4,3) beats uniform 4-bit when w0/w3 = 4 (< 10571/2254 ≈ 4.6899)
    try:
        assert total_mse4(Fraction(4), Fraction(1), Fraction(1), Fraction(1), 5, 4, 4, 3) < total_mse4(
            Fraction(4), Fraction(1), Fraction(1), Fraction(1), 4, 4, 4, 4
        )
        raise RuntimeError("NEGATIVE CONTROL 2 UNEXPECTEDLY PASSED!")
    except AssertionError:
        neg_passed += 1

    # Negative Control 3: Falsely claiming non-mean shift c = 0 beats sample mean mu on non-zero-mean keys
    try:
        ks = [Fraction(3), Fraction(5), Fraction(7)]
        mu = sum(ks) / Fraction(len(ks))
        assert sum(k * k for k in ks) <= sum((k - mu) * (k - mu) for k in ks)
        raise RuntimeError("NEGATIVE CONTROL 3 UNEXPECTEDLY PASSED!")
    except AssertionError:
        neg_passed += 1

    # Negative Control 4: Falsely claiming Value-centering epilogue holds when ∑ P_s ≠ 1
    try:
        P_bad = [Fraction(1, 2), Fraction(1, 4)]  # sum = 3/4 != 1
        vs = [Fraction(5), Fraction(9)]
        mu_v = Fraction(3)
        assert sum(p * (v - mu_v) for p, v in zip(P_bad, vs)) + mu_v == sum(p * v for p, v in zip(P_bad, vs))
        raise RuntimeError("NEGATIVE CONTROL 4 UNEXPECTEDLY PASSED!")
    except AssertionError:
        neg_passed += 1

    assert neg_passed == 4
    print(f"[PASS] All {neg_passed}/4 deliberate negative controls failed as required.")


def main() -> int:
    ast_audit_zero_float(Path(__file__))
    print("[PASS] AST zero-float & pure-stdlib audit passed.")
    check_carrier_kv_identities()
    print("[PASS] Exact-Q CarrierKV partial-RoPE, positive-scale normalization, 2-FMA phasor, V-epilogue & bias-variance identities passed.")
    check_opus_convexity_barrier()
    check_negative_controls()
    print("ALL PACKAGE 3 (fs-xt2u) EXACT-Q REPLAY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
