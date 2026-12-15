#!/usr/bin/env python3
"""Zero-Float Pure-Stdlib Exact-Q Replay Checker for Package 6 (fs-sh6e).

Verifies in exact Python `int` and `fractions.Fraction` arithmetic (ZERO `float`
literals, ZERO runtime `float` objects, ZERO third-party dependencies; runs under
`python3 -S -B`):
  1. Self-AST & bytecode zero-float, zero-int-div, & pure-stdlib audit.
  2. Exact rational vector identities (Theorem 6.1 `centered_cone_alpha_identity` +
     `vadd (vsub q (vscale alpha mu)) (vscale alpha mu) = q`, Theorem 6.2
     `alpha_star_minimizes_query_energy` & FiQA-median / sharp narrow-cone drops,
     Theorem 6.3 `zero_mask_preserves_exact_zero` & exact unmasked leakages).
  3. Exact FP16 LUT footprints (`256 B`, `1024 B`, `< 0.2%` / `< 0.8%` of `128 KiB`
     L1D), exact sign-XOR error preservation (Theorem 6.4c) comparing honest FP16
     half-ULP error (`<= 1/512`, trading tiny storage rounding for `2.45x-2.62x` speedup
     over scalar Horner and eliminating `probe`'s `0.1345` `erf` tail bug) AND FP32 LUT
     (`512 B` / `2 KiB`, `< 1.6%` L1D, `< 3e-7` ULP error, `> 200x` better than all four
     `horner_max_err` bounds), and single-code storage dominance (`D = 1024` and
     `D = 16*m`, `m = 1..128`) cross-checked across ALL datasets in ALL THREE receipts:
     `receipt_fs_sh6e.json`, `audit_3_sh6e_tae7.json` (including `fiqa_pplx_1024d`
     unmasked zero-norm collapse), and `blind_audit_bcde_receipt.json` (noting
     `fiqa_pplx_1024d` avoided collapse only because `alpha*(q) < 1` shrank the unmasked
     `alpha/2` leak below `gt_top10_min`, so explicit `zero_mask` remains mandatory, plus
     honest `cohere_100k_1024d` MMSE vs unbiased scaling).
  4. Unconditional zero-float exact rational interval proof (outward-rounded `[LB, UB]`
     alternating-series bounds + envelope-theorem monotonicity + dyadic branch-and-bound)
     proving that BOTH the explicit 6-decimal 16-level codebook `(c_lm, b_lm)` AND
     optimal 16-level Lloyd-Max (`NTQ-4b`, `D_LM* <= D(c_lm, b_lm)`) strictly beat
     EVERY 16-level symmetric uniform quantizer (`osq_4b`, `inf_Delta D_unif(Delta)`)
     on `Z ~ N(0, 1)` by `> 0.83 dB` SQNR; and separately proving for the explicit
     evaluated codebook `(c_lm, b_lm)` itself that `inf_Delta D_unif(Delta) / D(c_lm, b_lm)`
     lies strictly inside `(0.83, 0.85) dB`.
  5. Four deliberate negative controls that MUST fail and be caught.
"""

from __future__ import annotations

import ast
import json
import sys
from fractions import Fraction
from pathlib import Path


ALLOWED_STDLIB_IMPORTS = frozenset({"__future__", "ast", "fractions", "json", "pathlib", "sys"})
SCALE_OUTWARD = 10**14


def _check_code_consts(code_obj: object) -> None:
    for const in getattr(code_obj, "co_consts", ()):
        if isinstance(const, (float, complex)):
            raise AssertionError(f"Forbidden float/complex bytecode constant: {const!r}")
        if hasattr(const, "co_consts"):
            _check_code_consts(const)


def audit_self_zero_float() -> None:
    """AST + bytecode audit certifying zero float/complex literals, zero float/complex calls
    (direct or attribute), zero raw int-constant `/` divisions, zero `/=`, zero negative
    exponents, and pure-stdlib imports only."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(Path(__file__).name))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            raise AssertionError(f"Forbidden float/complex literal at line {node.lineno}: {node.value!r}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("float", "complex"):
                raise AssertionError(f"Forbidden {node.func.id}() call at line {node.lineno}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("float", "complex", "from_float"):
                raise AssertionError(f"Forbidden .{node.func.attr}() call at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if (
                isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, int)
                and isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, int)
            ):
                raise AssertionError(f"Forbidden int / int division at line {node.lineno}")
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            raise AssertionError(f"Forbidden `/=` augmented division at line {node.lineno}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.op, ast.USub):
                raise AssertionError(f"Forbidden negative exponent at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_STDLIB_IMPORTS:
                    raise AssertionError(f"Forbidden import {alias.name!r} at line {node.lineno}")
        if isinstance(node, ast.ImportFrom):
            if node.module is None or node.module.split(".")[0] not in ALLOWED_STDLIB_IMPORTS:
                raise AssertionError(f"Forbidden import-from {node.module!r} at line {node.lineno}")
    _check_code_consts(compile(tree, str(Path(__file__).name), "exec"))


def assert_no_runtime_floats(obj: object, ctx: str) -> None:
    if isinstance(obj, (float, complex)):
        raise AssertionError(f"Runtime float/complex detected in {ctx}: {obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_runtime_floats(k, ctx)
            assert_no_runtime_floats(v, ctx)
    elif isinstance(obj, list):
        for item in obj:
            assert_no_runtime_floats(item, ctx)


def load_json_exact_q(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"), parse_float=Fraction, parse_int=int)
    assert_no_runtime_floats(data, str(path.name))
    return data


def round_down_q(x: Fraction, denom: int = SCALE_OUTWARD) -> Fraction:
    n = (x.numerator * denom) // x.denominator
    res = Fraction(n, denom)
    assert res <= x
    return res


def round_up_q(x: Fraction, denom: int = SCALE_OUTWARD) -> Fraction:
    n = -((-x.numerator * denom) // x.denominator)
    res = Fraction(n, denom)
    assert res >= x
    return res


# ---------------------------------------------------------------------------
# Exact Rational Vector Primitives (matching NTQConeLUTSpec.lean)
# ---------------------------------------------------------------------------

def vdot(x: list[Fraction], y: list[Fraction]) -> Fraction:
    assert len(x) == len(y)
    acc = Fraction(0)
    for a, b in zip(x, y):
        acc += a * b
    return acc


def vnorm2(x: list[Fraction]) -> Fraction:
    return vdot(x, x)


def vadd(x: list[Fraction], y: list[Fraction]) -> list[Fraction]:
    assert len(x) == len(y)
    return [a + b for a, b in zip(x, y)]


def vsub(x: list[Fraction], y: list[Fraction]) -> list[Fraction]:
    assert len(x) == len(y)
    return [a - b for a, b in zip(x, y)]


def vscale(c: Fraction, x: list[Fraction]) -> list[Fraction]:
    return [c * a for a in x]


def vzero(n: int) -> list[Fraction]:
    return [Fraction(0)] * n


def raw_centered_score(
    q_const: Fraction, alpha: Fraction, bias_d: Fraction, scale_d: Fraction, dot_qc: Fraction
) -> Fraction:
    return q_const + alpha * bias_d + scale_d * dot_qc


def masked_centered_score(
    is_zero: bool, q_const: Fraction, alpha: Fraction, bias_d: Fraction, scale_d: Fraction, dot_qc: Fraction
) -> Fraction:
    if is_zero:
        return Fraction(0)
    return raw_centered_score(q_const, alpha, bias_d, scale_d, dot_qc)


def ntq_reconstruct(neg: bool, c: Fraction) -> Fraction:
    return -c if neg else c


def exact_codebook_val(neg: bool, c: Fraction) -> Fraction:
    return (Fraction(-1) if neg else Fraction(1)) * c


def check_exact_vector_identities() -> int:
    checks = 0
    unit_sets: list[tuple[list[list[Fraction]], list[list[Fraction]]]] = [
        (
            [
                [Fraction(1), Fraction(0)],
                [Fraction(3, 5), Fraction(4, 5)],
                [Fraction(5, 13), Fraction(-12, 13)],
                [Fraction(-8, 17), Fraction(15, 17)],
            ],
            [
                [Fraction(3, 4), Fraction(0)],
                [Fraction(7, 10), Fraction(1, 5)],
                [Fraction(1, 2), Fraction(3, 5)],  # FiQA-median operating point: <q,mu>=0.5, ||mu||^2=61/100
                [Fraction(1, 3), Fraction(1, 5)],
                [Fraction(-2, 5), Fraction(3, 10)],
            ],
        ),
        (
            [
                [Fraction(1, 3), Fraction(2, 3), Fraction(2, 3)],
                [Fraction(2, 7), Fraction(3, 7), Fraction(6, 7)],
                [Fraction(2, 3), Fraction(-2, 3), Fraction(1, 3)],
            ],
            [
                [Fraction(1, 2), Fraction(1, 2), Fraction(1, 4)],
                [Fraction(2, 5), Fraction(2, 5), Fraction(2, 5)],
                [Fraction(0), Fraction(3, 4), Fraction(0)],
            ],
        ),
        (
            [
                [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
                [Fraction(1, 5), Fraction(2, 5), Fraction(2, 5), Fraction(4, 5)],
                [Fraction(3, 5), Fraction(0), Fraction(-4, 5), Fraction(0)],
            ],
            [
                [Fraction(3, 8), Fraction(3, 8), Fraction(3, 8), Fraction(3, 8)],
                [Fraction(1, 4), Fraction(-1, 4), Fraction(1, 2), Fraction(1, 4)],
            ],
        ),
    ]
    alphas = [Fraction(0), Fraction(1), Fraction(-3, 7), Fraction(17, 5)]

    for units, mus in unit_sets:
        for q in units:
            assert vnorm2(q) == Fraction(1)
            for d in units:
                assert vnorm2(d) == Fraction(1)
                for mu in mus:
                    n2_mu = vnorm2(mu)
                    assert n2_mu > 0
                    astar = vdot(q, mu) / n2_mu
                    for alpha in alphas + [astar]:
                        # Theorem 6.1: exact vector decomposition + centered-cone identity
                        assert vadd(vsub(q, vscale(alpha, mu)), vscale(alpha, mu)) == q
                        rhs = (
                            (vdot(q, mu) + (alpha / 2) * (1 - n2_mu))
                            + alpha * (Fraction(-1, 2) * vnorm2(vsub(d, mu)))
                            + vdot(vsub(q, vscale(alpha, mu)), vsub(d, mu))
                        )
                        assert rhs == vdot(q, d)
                        if alpha == Fraction(1):
                            rhs_osq = (
                                (1 - Fraction(1, 2) * vnorm2(vsub(q, mu)))
                                + (Fraction(-1, 2) * vnorm2(vsub(d, mu)))
                                + vdot(vsub(q, mu), vsub(d, mu))
                            )
                            assert rhs_osq == vdot(q, d)
                        if alpha != Fraction(0):
                            q_eff = vsub(vscale(Fraction(1) / alpha, q), mu)
                            rhs_eff = (vdot(q, mu) + (alpha / 2) * (1 - n2_mu)) + alpha * (
                                vdot(q_eff, vsub(d, mu)) - Fraction(1, 2) * vnorm2(vsub(d, mu))
                            )
                            assert rhs_eff == vdot(q, d)

                        # Theorem 6.2a: orthogonal projection identity
                        e_alpha = vnorm2(vsub(q, vscale(alpha, mu)))
                        e_star = vnorm2(vsub(q, vscale(astar, mu)))
                        assert e_alpha == e_star + (alpha - astar) * (alpha - astar) * n2_mu
                        assert e_star <= e_alpha
                        assert e_star <= vnorm2(vsub(q, mu))

                        # Theorem 6.3: zero-norm sentinel conservation & exact leakages
                        z = vzero(len(q))
                        assert vdot(q, z) == Fraction(0)
                        q_const = vdot(q, mu)
                        assert masked_centered_score(True, q_const, alpha, Fraction(0), Fraction(0), Fraction(13, 7)) == Fraction(0)
                        assert raw_centered_score(q_const, alpha, Fraction(0), Fraction(0), Fraction(13, 7)) == q_const
                        if q_const != Fraction(0):
                            assert raw_centered_score(q_const, alpha, Fraction(0), Fraction(0), Fraction(13, 7)) != Fraction(0)
                        unit_formula_zero = (
                            (vdot(q, mu) + (alpha / 2) * (1 - n2_mu))
                            + alpha * (Fraction(-1, 2) * vnorm2(vsub(z, mu)))
                            + vdot(vsub(q, vscale(alpha, mu)), vsub(z, mu))
                        )
                        assert unit_formula_zero == alpha / 2
                        checks += 1

                    # Theorem 6.2b: general, FiQA-median, and high-alignment energy drops
                    e_star = vnorm2(vsub(q, vscale(astar, mu)))
                    assert e_star <= vnorm2(q)
                    if vdot(q, mu) != Fraction(0):
                        assert e_star < vnorm2(q)
                    if vdot(q, mu) >= Fraction(1, 2) and n2_mu <= Fraction(61, 100):
                        assert e_star <= Fraction(36, 61)
                    if vdot(q, mu) >= Fraction(7, 10) and n2_mu <= Fraction(6, 10):
                        assert e_star <= Fraction(11, 60)
                        checks += 1

    # Sharp equality witnesses for BOTH quantitative operating-point regimes in Theorem 6.2b:
    # 1) FiQA-median operating point: q=[1,0], mu=[1/2, 3/5] => ||mu||^2 = 61/100, e_star = 36/61 (exact equality!)
    q_med = [Fraction(1), Fraction(0)]
    mu_med = [Fraction(1, 2), Fraction(3, 5)]
    assert vnorm2(mu_med) == Fraction(61, 100)
    assert vnorm2(vsub(q_med, vscale(vdot(q_med, mu_med) / vnorm2(mu_med), mu_med))) == Fraction(36, 61)

    # 2) Sharp high-alignment witness: q=[1,0,0,0], mu=[7/10, 3/10, 1/10, 1/10] => ||mu||^2=60/100, e_star=11/60 (exact equality!)
    q_hi = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
    mu_hi = [Fraction(7, 10), Fraction(3, 10), Fraction(1, 10), Fraction(1, 10)]
    assert vnorm2(mu_hi) == Fraction(6, 10)
    assert vnorm2(vsub(q_hi, vscale(vdot(q_hi, mu_hi) / vnorm2(mu_hi), mu_hi))) == Fraction(11, 60)
    checks += 2
    return checks


# ---------------------------------------------------------------------------
# Exact LUT Footprints, Sign-XOR Zero Poly Error, FP16 ULP Bound, & Storage Ratios
# ---------------------------------------------------------------------------

def ntq_pos_table_bytes(k_fine: int) -> int:
    return 8 * (1 << k_fine) * 2


def osq4b_bytes(D: int) -> int:
    return D // 2 + 4


def grouped9_bytes(D: int) -> int:
    return D + D // 8 + 2 * (D // 16)


def pq4d_bytes(D: int) -> int:
    return D // 8 + 8


def ntq44_bytes(D: int) -> int:
    return D // 2 + D // 2 + 8


def ntq46_bytes(D: int) -> int:
    return D // 2 + 3 * (D // 4) + 8


def osq_fp16_bytes(D: int) -> int:
    return osq4b_bytes(D) + 2 * D


def osq_g9_bytes(D: int) -> int:
    return osq4b_bytes(D) + grouped9_bytes(D)


def pq4d_g9_bytes(D: int) -> int:
    return pq4d_bytes(D) + grouped9_bytes(D)


def ieee_round_exact_q(x: Fraction, mant_bits: int, min_exp: int) -> Fraction:
    """Exact IEEE-754 round-half-to-even over positive normal rationals with `mant_bits`
    explicit significand bits (`mant_bits=10` for FP16, `mant_bits=23` for FP32)."""
    assert x > 0
    e = 0
    pow2 = Fraction(1)
    while pow2 * 2 <= x:
        pow2 *= 2
        e += 1
    while x < pow2:
        pow2 = pow2 / 2
        e -= 1
    assert e >= min_exp and pow2 <= x < pow2 * 2
    step = pow2 / (1 << mant_bits)
    scaled = x / step
    q_floor = scaled.numerator // scaled.denominator
    rem = scaled - q_floor
    if rem > Fraction(1, 2):
        m = q_floor + 1
    elif rem < Fraction(1, 2):
        m = q_floor
    else:
        m = q_floor + 1 if (q_floor % 2 == 1) else q_floor
    res = m * step
    assert abs(res - x) <= step / 2
    return res


def fp16_round_exact_q(x: Fraction) -> Fraction:
    return ieee_round_exact_q(x, mant_bits=10, min_exp=-14)


def fp32_round_exact_q(x: Fraction) -> Fraction:
    return ieee_round_exact_q(x, mant_bits=23, min_exp=-126)


def check_lut_and_storage(receipts_dir: Path) -> dict[str, str]:
    l1d = 131072
    b4 = ntq_pos_table_bytes(4)
    b6 = ntq_pos_table_bytes(6)
    assert b4 == 256
    assert b6 == 1024
    assert Fraction(b4, l1d) == Fraction(1, 512) < Fraction(2, 1000)
    assert Fraction(b6, l1d) == Fraction(1, 128) < Fraction(8, 1000) < Fraction(1, 100)
    # FP32 LUT footprints: 512 B (NTQ 4+4, <0.4% L1D) and 2048 B (NTQ 4+6, <1.6% L1D)
    assert Fraction(2 * b4, l1d) == Fraction(1, 256) < Fraction(4, 1000)
    assert Fraction(2 * b6, l1d) == Fraction(1, 64) < Fraction(16, 1000)

    # Receipt 1: receipt_fs_sh6e.json (loaded first so FP16/FP32 LUT vs Horner comparison is apples-to-apples!)
    sh6e_receipt = load_json_exact_q(receipts_dir / "receipt_fs_sh6e.json")
    horner_err = sh6e_receipt["horner_max_err"]
    min_horner_err = min(horner_err[k] for k in ("ntq_4_4_bounded", "ntq_4_4_tail", "ntq_4_6_bounded", "ntq_4_6_tail"))
    max_horner_err = max(horner_err[k] for k in ("ntq_4_4_bounded", "ntq_4_4_tail", "ntq_4_6_bounded", "ntq_4_6_tail"))
    assert min_horner_err > 0

    # Exact Theorem 6.4c sign-XOR error preservation comparing FP16 LUT, FP32 LUT, and Horner against exact `c`:
    c_lm_sample = [
        Fraction(128395, 1000000),
        Fraction(388048, 1000000),
        Fraction(656759, 1000000),
        Fraction(942341, 1000000),
        Fraction(1256231, 1000000),
        Fraction(1618047, 1000000),
        Fraction(2069018, 1000000),
        Fraction(2732590, 1000000),
        Fraction(4808727, 1000000),  # k=6 terminal tail bin 63 (~4.8087)
    ]
    max_fp16_err = Fraction(0)
    max_fp32_err = Fraction(0)
    for c in c_lm_sample:
        c_f16 = fp16_round_exact_q(c)
        c_f32 = fp32_round_exact_q(c)
        err_f16 = abs(c_f16 - c)
        err_f32 = abs(c_f32 - c)
        if err_f16 > max_fp16_err:
            max_fp16_err = err_f16
        if err_f32 > max_fp32_err:
            max_fp32_err = err_f32
        for neg in (False, True):
            # Theorem 6.4c(1): sign-XOR preserves exact storage error without amplification
            assert abs(ntq_reconstruct(neg, c_f16) - exact_codebook_val(neg, c)) == err_f16
            assert abs(ntq_reconstruct(neg, c_f32) - exact_codebook_val(neg, c)) == err_f32
            # Theorem 6.4c(2): zero polynomial-fit error when stored == exact
            assert ntq_reconstruct(neg, c) - exact_codebook_val(neg, c) == Fraction(0)
            # Theorem 6.4c(3): FP32 LUT beats every Horner residual on every centroid (> 200x margin)
            poly_pert = c + min_horner_err
            assert abs(ntq_reconstruct(neg, c_f32) - exact_codebook_val(neg, c)) < abs(
                ntq_reconstruct(neg, poly_pert) - exact_codebook_val(neg, c)
            )
    # Universal binade worst-case half-ULP bounds for ALL positive LUT entries in (0, 8):
    # - For x in (0, 8), normal IEEE exponent e <= 2, so half-ULP <= 2^(2 - mant_bits - 1):
    #   FP16 (mant_bits=10): <= 2^-9 = 1/512; FP32 (mant_bits=23): <= 2^-22 = 1/4194304 < 3e-7.
    fp16_half_ulp_lt8 = Fraction(1, 1 << 9)
    fp32_half_ulp_lt8 = Fraction(1, 1 << 22)
    assert max(c_lm_sample) < Fraction(8, 1)
    assert max_fp16_err <= fp16_half_ulp_lt8
    assert max_fp16_err > max_horner_err  # Honest explicit acknowledgment for FP16 LUT!
    assert max_fp32_err <= fp32_half_ulp_lt8 < Fraction(3, 10**7)
    assert 200 * fp32_half_ulp_lt8 < min_horner_err  # Universal > 200x win for ALL entries in (0, 8)!

    # Exact D=1024 storage checks (Theorem 6.5)
    assert ntq44_bytes(1024) == 1032
    assert ntq46_bytes(1024) == 1288
    assert pq4d_g9_bytes(1024) == 1416
    assert osq_g9_bytes(1024) == 1796
    assert osq_fp16_bytes(1024) == 2564

    sav_44_g9 = Fraction(osq_g9_bytes(1024) - ntq44_bytes(1024), osq_g9_bytes(1024))
    sav_44_pq = Fraction(pq4d_g9_bytes(1024) - ntq44_bytes(1024), pq4d_g9_bytes(1024))
    sav_46_g9 = Fraction(osq_g9_bytes(1024) - ntq46_bytes(1024), osq_g9_bytes(1024))
    sav_46_pq = Fraction(pq4d_g9_bytes(1024) - ntq46_bytes(1024), pq4d_g9_bytes(1024))
    ratio_fp16_46 = Fraction(osq_fp16_bytes(1024), ntq46_bytes(1024))

    assert sav_44_g9 == Fraction(191, 449) > Fraction(42, 100)
    assert sav_44_pq == Fraction(16, 59) > Fraction(27, 100)
    assert sav_46_g9 == Fraction(127, 449) > Fraction(28, 100)
    assert sav_46_pq == Fraction(16, 177) > Fraction(9, 100)
    assert ratio_fp16_46 == Fraction(641, 322) >= Fraction(199, 100)

    for m in range(1, 129):
        D = 16 * m
        assert ntq44_bytes(D) < ntq46_bytes(D) < pq4d_g9_bytes(D) < osq_g9_bytes(D) < osq_fp16_bytes(D)

    for ds in sh6e_receipt["datasets"]:
        D = ds["D"]
        if "osq_4b_bytes_per_vec" in ds:
            assert ds["osq_4b_bytes_per_vec"] == osq4b_bytes(D)
            assert ds["osq_fp16_bytes_per_vec"] == osq_fp16_bytes(D)
            assert ds["osq_g9_bytes_per_vec"] == osq_g9_bytes(D)
            assert ds["pq4d_g9_bytes_per_vec"] == pq4d_g9_bytes(D)
        assert ds["ntq_4_4_bytes_per_vec"] == ntq44_bytes(D)
        assert ds["ntq_4_6_bytes_per_vec"] == ntq46_bytes(D)

    # Receipt 2: audit_3_sh6e_tae7.json — check ALL 4 datasets + 50-dps erf tail bug + 2.45x-2.62x LUT speedup!
    audit3 = load_json_exact_q(receipts_dir / "audit_3_sh6e_tae7.json")
    assert audit3["lloyd_max_50dps"]["k6_tail_j7_max_abs_err_vs_50dps"] > Fraction(13, 100)  # probe float64-erf tail bug (>0.134)
    assert len(audit3["datasets"]) == 4
    seen_audit3: set[str] = set()
    for ds in audit3["datasets"]:
        name = ds["name"]
        seen_audit3.add(name)
        if name == "fiqa_pplx_1024d":
            # Corroborates Theorem 6.3b: omitting zero_mask at alpha=1 leaks +0.5 on 35 zero-norm
            # interior docs, collapsing osq_4b (56.602%), unbiased NTQ-4b (57.266%), and R32 (58.32%),
            # while R64 (>35 slots) recovers 99.961%!
            assert ds["ntq_4b_fixed_unbiased_f32_r10"] == Fraction(57266, 1000) > ds["osq_4b_r10"]
            assert ds["osq_4b_grouped9_r10"]["R32"] == Fraction(5832, 100) < Fraction(60, 1)
            assert ds["osq_4b_grouped9_r10"]["R64"] == Fraction(99961, 1000) > Fraction(999, 10)
        else:
            assert ds["ntq_4b_fixed_unbiased_f32_r10"] > ds["ntq_4b_orig_f32_r10"]
            assert ds["ntq_4b_fixed_unbiased_f32_r10"] > ds["osq_4b_r10"]
        if name == "msmarco_cohere_100k_1024d":
            s2 = ds["stage2_bench"]
            assert s2["B1_R64_us"]["lut_speedup_vs_horner"] == Fraction(245, 100) > Fraction(24, 10)
            assert s2["B4_R64_us"]["lut_speedup_vs_horner"] == Fraction(246, 100) > Fraction(24, 10)
            assert s2["B16_R64_us"]["lut_speedup_vs_horner"] == Fraction(262, 100) > Fraction(26, 10)
    assert seen_audit3 == {"fiqa_bge_384d", "fiqa_eg2_512d", "fiqa_pplx_1024d", "msmarco_cohere_100k_1024d"}

    # Receipt 3: blind_audit_bcde_receipt.json (probe_d_sh6e) — check ALL 4 datasets explicitly!
    bcde = load_json_exact_q(receipts_dir / "blind_audit_bcde_receipt.json")
    probe_d_ds = bcde["probe_d_sh6e"]["datasets"]
    assert len(probe_d_ds) == 4
    seen_bcde: set[str] = set()
    for ds in probe_d_ds:
        name = ds["name"]
        seen_bcde.add(name)
        assert ds["ntq46_alpha_R64"] >= ds["osq4b_g9_R64"]
        if name == "cohere_100k_1024d":
            assert ds["ntq4b_alpha_r0"] == Fraction(95898, 1000) < ds["osq4b_alpha_r0"]
            assert ds["ntq46_alpha_R64"] == Fraction(100, 1) > ds["osq4b_g9_R64"]
            spd = ds["stage2_speed_us"]
            assert spd["B1_R64_fp16_neon_us"] < spd["B1_R64_osq44_zerolut_us"] < spd["B1_R64_grouped9_shipped_1t_us"]
            assert spd["B1_R64_grouped9_shipped_1t_us"] < spd["B1_R64_ntq44_512B_lut_us"] < spd["B1_R64_ntq46_1KiB_lut_us"]
        else:
            # Note on fiqa_pplx_1024d: run_probes_bcde.py still omitted zero_mask, avoiding collapse
            # only because alpha*(q) < 1 shrank the unmasked alpha/2 leak below gt_top10_min on
            # those 256 queries; explicit zero_mask (Theorem 6.3a) remains mandatory whenever
            # gt_top10_min < alpha*(q)/2!
            assert ds["ntq4b_alpha_r0"] > ds["osq4b_alpha_r0"]
    assert seen_bcde == {"fiqa_bge_384d", "fiqa_eg2_512d", "fiqa_pplx_1024d", "cohere_100k_1024d"}

    return {
        "sav_44_vs_osq_g9": str(sav_44_g9),
        "sav_44_vs_pq4d_g9": str(sav_44_pq),
        "sav_46_vs_osq_g9": str(sav_46_g9),
        "sav_46_vs_pq4d_g9": str(sav_46_pq),
        "ratio_osq_fp16_vs_ntq46": str(ratio_fp16_46),
        "max_fp16_err_sample": str(round_up_q(max_fp16_err, 10**6)),
        "max_fp32_err_sample": str(round_up_q(max_fp32_err, 10**9)),
    }


# ---------------------------------------------------------------------------
# Zero-Float Outward-Rounded Exact Rational Interval Gaussian SQNR Proof
# ---------------------------------------------------------------------------

def integer_isqrt(n: int) -> int:
    assert n >= 0
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + 1) // 2)
    while True:
        y = (x + n // x) // 2
        if y >= x:
            assert x * x <= n < (x + 1) * (x + 1)
            return x
        x = y


def atan_unit_inv_iv(m: int, pairs: int) -> tuple[Fraction, Fraction]:
    """Exact alternating-series bracket for atan(1/m), m >= 2."""
    assert m >= 2
    s = Fraction(0)
    m2 = m * m
    pow_inv = Fraction(1, m)
    last_even = Fraction(0)
    last_odd = Fraction(0)
    for k in range(2 * pairs):
        term = pow_inv / (2 * k + 1)
        if k % 2 == 0:
            s += term
            last_even = s
        else:
            s -= term
            last_odd = s
        pow_inv = pow_inv / m2
    assert last_odd < last_even
    return round_down_q(last_odd), round_up_q(last_even)


def sqrt2pi_iv() -> tuple[Fraction, Fraction]:
    """Rigorous exact rational bracket [LB, UB] for sqrt(2*pi) via Machin's formula."""
    a5_lo, a5_hi = atan_unit_inv_iv(5, 14)
    a239_lo, a239_hi = atan_unit_inv_iv(239, 6)
    pi_lo = 4 * (4 * a5_lo - a239_hi)
    pi_hi = 4 * (4 * a5_hi - a239_lo)
    two_pi_lo = 2 * pi_lo
    two_pi_hi = 2 * pi_hi
    S = 10**13
    lo_int = int((two_pi_lo.numerator * S * S) // two_pi_lo.denominator)
    hi_int = -((-two_pi_hi.numerator * S * S) // two_pi_hi.denominator)
    r_lo = integer_isqrt(lo_int)
    r_hi = integer_isqrt(hi_int) + 1
    lb = Fraction(r_lo, S)
    ub = Fraction(r_hi, S)
    assert lb * lb <= two_pi_lo < two_pi_hi <= ub * ub
    return lb, ub


def exp_neg_iv(t: Fraction) -> tuple[Fraction, Fraction]:
    """Rigorous alternating-series bracket [LB, UB] for exp(-t), t >= 0."""
    assert t >= 0
    if t == 0:
        return Fraction(1), Fraction(1)
    t_ceil = (t.numerator + t.denominator - 1) // t.denominator
    m = max(14, t_ceil + 22)
    s = Fraction(0)
    term = Fraction(1)
    prev_term = Fraction(0)
    lo = Fraction(0)
    hi = Fraction(1)
    for k in range(2 * m):
        if k > 0:
            prev_term = term
            term = term * t / k
        if k % 2 == 0:
            s += term
            hi = s
        else:
            s -= term
            lo = s
    next_term = term * t / (2 * m)
    assert next_term < term < prev_term
    if lo < 0:
        lo = Fraction(0)
    assert lo <= hi
    return round_down_q(lo), round_up_q(hi)


def normal_integral_iv(x: Fraction) -> tuple[Fraction, Fraction]:
    """Rigorous alternating-series bracket [LB, UB] for int_0^x exp(-u^2/2) du, x >= 0."""
    assert x >= 0
    if x == 0:
        return Fraction(0), Fraction(0)
    x2_half = (x * x) / 2
    t_ceil = (x2_half.numerator + x2_half.denominator - 1) // x2_half.denominator
    m = max(14, t_ceil + 24)
    s = Fraction(0)
    base = x
    prev_term = Fraction(0)
    term = x
    lo = Fraction(0)
    hi = x
    for k in range(2 * m):
        if k > 0:
            prev_term = term
            base = base * x2_half / k
            term = base / (2 * k + 1)
        if k % 2 == 0:
            s += term
            hi = s
        else:
            s -= term
            lo = s
    next_term = (base * x2_half / (2 * m)) / (4 * m + 1)
    assert next_term < term < prev_term
    assert Fraction(0) <= lo <= hi
    return round_down_q(lo), round_up_q(hi)


def phi_iv(x: Fraction, s2pi: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    e_lo, e_hi = exp_neg_iv((x * x) / 2)
    return round_down_q(e_lo / s2pi[1]), round_up_q(e_hi / s2pi[0])


def tail_prob_iv(x: Fraction, s2pi: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    """Rigorous bracket [LB, UB] for 1 - Phi(x) = 1/2 - (1/sqrt(2*pi)) * int_0^x exp(-u^2/2) du."""
    i_lo, i_hi = normal_integral_iv(x)
    lb = Fraction(1, 2) - i_hi / s2pi[0]
    ub = Fraction(1, 2) - i_lo / s2pi[1]
    if lb < 0:
        lb = Fraction(0)
    assert lb <= ub
    return round_down_q(lb), round_up_q(ub)


def check_gaussian_sqnr_advantage() -> dict[str, object]:
    """Prove unconditionally in zero-float exact rational interval arithmetic that
    16-level Lloyd-Max (NTQ-4b) strictly beats EVERY 16-level symmetric uniform
    quantizer (osq_4b) on Z ~ N(0,1) by > 0.83 dB SQNR."""
    s2pi = sqrt2pi_iv()
    phi0_lo, phi0_hi = phi_iv(Fraction(0), s2pi)

    # 1. Exact upper bound on optimal 16-level Lloyd-Max (NTQ-4b) MSE via explicit rational codebook
    c_lm = [
        Fraction(128395, 1000000),
        Fraction(388048, 1000000),
        Fraction(656759, 1000000),
        Fraction(942341, 1000000),
        Fraction(1256231, 1000000),
        Fraction(1618047, 1000000),
        Fraction(2069018, 1000000),
        Fraction(2732590, 1000000),
    ]
    b_lm = [
        Fraction(258222, 1000000),
        Fraction(522404, 1000000),
        Fraction(799550, 1000000),
        Fraction(1099286, 1000000),
        Fraction(1437139, 1000000),
        Fraction(1843532, 1000000),
        Fraction(2400804, 1000000),
    ]
    for i in range(7):
        assert c_lm[i] < b_lm[i] < c_lm[i + 1]

    pos_sum_ub = c_lm[0] * c_lm[0]
    pos_sum_lb = c_lm[0] * c_lm[0]
    neg_sum_lb = c_lm[0] * phi0_lo
    neg_sum_ub = c_lm[0] * phi0_hi
    for k in range(1, 8):
        t_lo, t_ub = tail_prob_iv(b_lm[k - 1], s2pi)
        p_lo, p_hi = phi_iv(b_lm[k - 1], s2pi)
        dc2 = 2 * (c_lm[k] * c_lm[k] - c_lm[k - 1] * c_lm[k - 1])
        dc = c_lm[k] - c_lm[k - 1]
        pos_sum_ub += dc2 * t_ub
        pos_sum_lb += dc2 * t_lo
        neg_sum_lb += dc * p_lo
        neg_sum_ub += dc * p_hi
    d_lm_ub = round_up_q(Fraction(1) + pos_sum_ub - 4 * neg_sum_lb)
    d_lm_lb = round_down_q(Fraction(1) + pos_sum_lb - 4 * neg_sum_ub)
    assert d_lm_lb < d_lm_ub < Fraction(951, 100000)

    # 2. Unconditional global lower bound on EVERY 16-level symmetric uniform quantizer (Delta > 0)
    def eval_A_B(delta: Fraction) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
        a_lo = Fraction(1, 4)
        a_hi = Fraction(1, 4)
        b_lo = phi0_lo / 2
        b_hi = phi0_hi / 2
        for k in range(1, 8):
            x = k * delta
            t_lo, t_hi = tail_prob_iv(x, s2pi)
            p_lo, p_hi = phi_iv(x, s2pi)
            a_lo += 4 * k * t_lo
            a_hi += 4 * k * t_hi
            b_lo += p_lo
            b_hi += p_hi
        return (round_down_q(a_lo), round_up_q(a_hi)), (round_down_q(b_lo), round_up_q(b_hi))

    # Region I: Delta <= 24/100
    a_cut = Fraction(9, 5)
    t_cut_lo, _ = tail_prob_iv(a_cut, s2pi)
    _, p_cut_hi = phi_iv(a_cut, s2pi)
    lb_small_delta = round_down_q(2 * ((1 + a_cut * a_cut) * t_cut_lo - a_cut * p_cut_hi))
    assert lb_small_delta > Fraction(2, 100)

    # Region III: Delta >= 7/10
    L_cut = Fraction(7, 10)
    p_L_lo, _ = phi_iv(L_cut, s2pi)
    lb_large_delta = round_down_q((L_cut * L_cut * L_cut * p_L_lo) / 6)
    assert lb_large_delta > Fraction(17, 1000)

    # Region II: Delta in [24/100, 70/100] via exact adaptive branch-and-bound
    target_lb = Fraction(1152, 100000)
    eval_cache: dict[Fraction, tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]] = {}

    def cached_AB(d: Fraction) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
        res = eval_cache.get(d)
        if res is None:
            res = eval_A_B(d)
            eval_cache[d] = res
        return res

    stack: list[tuple[Fraction, Fraction]] = [(Fraction(24, 100), Fraction(70, 100))]
    covered_width = Fraction(0)
    n_leaves = 0
    lb_mid_region = Fraction(1)
    while stack:
        lo, hi = stack.pop()
        (a_lo_lo, a_hi_lo), (b_lo_lo, b_hi_lo) = cached_AB(lo)
        (a_lo_hi, a_hi_hi), (b_lo_hi, b_hi_hi) = cached_AB(hi)
        deriv_ub = 2 * hi * a_hi_lo - 4 * b_lo_hi
        deriv_lb = 2 * lo * a_lo_hi - 4 * b_hi_lo
        if deriv_ub <= 0:
            box_lb = round_down_q(Fraction(1) + hi * hi * a_lo_hi - 4 * hi * b_hi_hi)
            if box_lb >= target_lb:
                lb_mid_region = min(lb_mid_region, box_lb)
                covered_width += hi - lo
                n_leaves += 1
                continue
        if deriv_lb >= 0:
            box_lb = round_down_q(Fraction(1) + lo * lo * a_lo_lo - 4 * lo * b_hi_lo)
            if box_lb >= target_lb:
                lb_mid_region = min(lb_mid_region, box_lb)
                covered_width += hi - lo
                n_leaves += 1
                continue
        direct_lb = round_down_q(Fraction(1) + lo * lo * a_lo_hi - 4 * hi * b_hi_lo)
        if direct_lb >= target_lb:
            lb_mid_region = min(lb_mid_region, direct_lb)
            covered_width += hi - lo
            n_leaves += 1
            continue
        assert hi - lo > Fraction(1, 10**9), f"Failed to certify [{lo}, {hi}]"
        mid = (lo + hi) / 2
        stack.append((mid, hi))
        stack.append((lo, mid))

    assert covered_width == Fraction(70, 100) - Fraction(24, 100)
    d_unif_global_lb = min(lb_small_delta, lb_mid_region, lb_large_delta)
    assert d_unif_global_lb >= target_lb

    # Upper bound on D_unif_min via explicit witness Delta = 3352/10000
    d_star = Fraction(3352, 10000)
    (_, a_hi_star), (b_lo_star, _) = cached_AB(d_star)
    d_unif_min_ub = round_up_q(Fraction(1) + d_star * d_star * a_hi_star - 4 * d_star * b_lo_star)
    assert d_unif_global_lb <= d_unif_min_ub < Fraction(1155, 100000)

    # Unconditional lower bound on BOTH explicit codebook (c_lm, b_lm) AND optimal 16-level
    # Lloyd-Max D_LM* <= D(c_lm, b_lm) <= d_lm_ub:
    #   inf_Delta D_unif(Delta) / D_LM* >= inf_Delta D_unif(Delta) / D(c_lm, b_lm)
    #                                   >= d_unif_global_lb / d_lm_ub > 10^(83/1000) (> 0.83 dB).
    mse_ratio_lb = d_unif_global_lb / d_lm_ub
    assert mse_ratio_lb > Fraction(121, 100)
    assert (mse_ratio_lb ** 1000) > (10 ** 83)

    # Separate upper bound specifically for the EXPLICIT 6-decimal codebook (c_lm, b_lm) against
    # inf_Delta D_unif(Delta) <= D_unif(3352/10000) <= d_unif_min_ub:
    #   inf_Delta D_unif(Delta) / D(c_lm, b_lm) <= d_unif_min_ub / d_lm_lb < 10^(85/1000) (< 0.85 dB).
    # (Scoped strictly to the explicit codebook (c_lm, b_lm), NOT claiming a global infimum lower bound on D_LM*.)
    codebook_ratio_ub = d_unif_min_ub / d_lm_lb
    assert (codebook_ratio_ub ** 1000) < (10 ** 85)

    return {
        "d_lm_codebook_lb": d_lm_lb,
        "d_lm_codebook_ub": d_lm_ub,
        "d_unif_global_lb": d_unif_global_lb,
        "d_unif_min_ub": d_unif_min_ub,
        "mse_ratio_lb": round_down_q(mse_ratio_lb, 10**6),
        "codebook_ratio_ub": round_up_q(codebook_ratio_ub, 10**6),
        "n_leaves": n_leaves,
        "sqnr_gain_db_cert": "unconditional > 0.83 dB for D_LM* and (c_lm,b_lm); explicit codebook (c_lm,b_lm) strictly in (0.83, 0.85) dB",
    }


def run_negative_controls(
    d_unif_global_lb: Fraction, d_unif_min_ub: Fraction, d_lm_codebook_lb: Fraction, d_lm_codebook_ub: Fraction
) -> list[str]:
    caught: list[str] = []

    # Negative Control 1: Claiming unmasked zero-norm interior doc achieves 0 score MUST FAIL
    try:
        q = [Fraction(3, 5), Fraction(4, 5)]
        mu = [Fraction(3, 4), Fraction(0)]
        sc = raw_centered_score(vdot(q, mu), Fraction(1), Fraction(0), Fraction(0), Fraction(0))
        if sc != Fraction(0):
            raise ValueError(f"unmasked zero doc leaked exact q_const={sc} != 0")
        raise AssertionError("Negative Control 1 unexpectedly succeeded!")
    except ValueError as exc:
        caught.append(f"NC1_CAUGHT: {exc}")

    # Negative Control 2: Claiming alpha=1 centering beats alpha*(q) when <q,mu> != ||mu||^2 MUST FAIL
    try:
        q = [Fraction(1), Fraction(0)]
        mu = [Fraction(1, 2), Fraction(0)]
        astar = vdot(q, mu) / vnorm2(mu)
        e_unit = vnorm2(vsub(q, mu))
        e_star = vnorm2(vsub(q, vscale(astar, mu)))
        if not (e_unit < e_star):
            raise ValueError(f"alpha=1 energy={e_unit} >= alpha*({astar}) energy={e_star}")
        raise AssertionError("Negative Control 2 unexpectedly succeeded!")
    except ValueError as exc:
        caught.append(f"NC2_CAUGHT: {exc}")

    # Negative Control 3: Claiming the explicit 6-decimal codebook (c_lm, b_lm) achieves > 0.85 dB
    # over optimal 16-level uniform quantization MUST FAIL!
    try:
        ratio_ub = d_unif_min_ub / d_lm_codebook_lb
        if not ((ratio_ub ** 1000) > (10 ** 85)):
            raise ValueError(
                f"overstated >0.85 dB claim for explicit codebook (c_lm,b_lm) rejected: "
                f"(D_unif_ub/D_codebook_lb)^1000 <= 10^85 (ratio_ub={round_up_q(ratio_ub, 10**6)})"
            )
        raise AssertionError("Negative Control 3 unexpectedly succeeded!")
    except ValueError as exc:
        caught.append(f"NC3_CAUGHT: {exc}")

    # Negative Control 4: Claiming FP16 LUT beats FP32 Horner max error on c_lm[6] = 2.069018 MUST FAIL
    try:
        c6 = Fraction(2069018, 1000000)
        err_fp16 = abs(fp16_round_exact_q(c6) - c6)
        horner_ub = Fraction(6582, 10000000)  # 6.582e-4
        if not (err_fp16 < horner_ub):
            raise ValueError(
                f"FP16 LUT err {err_fp16} >= Horner max err {horner_ub} "
                "(FP32 LUT is required for strict accuracy dominance)"
            )
        raise AssertionError("Negative Control 4 unexpectedly succeeded!")
    except ValueError as exc:
        caught.append(f"NC4_CAUGHT: {exc}")

    assert len(caught) == 4
    return caught


def main() -> int:
    audit_self_zero_float()
    receipts_dir = Path(__file__).resolve().parent / "receipts"
    n_vec = check_exact_vector_identities()
    storage_summary = check_lut_and_storage(receipts_dir)
    sqnr_res = check_gaussian_sqnr_advantage()
    assert_no_runtime_floats(storage_summary, "storage_summary")
    assert_no_runtime_floats(sqnr_res, "sqnr_res")
    nc = run_negative_controls(
        sqnr_res["d_unif_global_lb"],
        sqnr_res["d_unif_min_ub"],
        sqnr_res["d_lm_codebook_lb"],
        sqnr_res["d_lm_codebook_ub"],
    )

    print("PACKAGE 6 (fs-sh6e) ZERO-FLOAT EXACT-Q REPLAY: PASS")
    print(f"  AST + bytecode zero-float & stdlib-only check: PASS (imports={sorted(ALLOWED_STDLIB_IMPORTS)})")
    print(f"  Exact rational vector checks:                  {n_vec} PASS")
    print(f"  Exact storage, LUT & 3-receipt summary:        {storage_summary}")
    print(
        f"  Exact Gaussian SQNR bracket proof:             D(c_lm,b_lm) in [{sqnr_res['d_lm_codebook_lb']}, {sqnr_res['d_lm_codebook_ub']}], "
        f"D_unif_min in [{sqnr_res['d_unif_global_lb']}, {sqnr_res['d_unif_min_ub']}], "
        f"ratio_lb={sqnr_res['mse_ratio_lb']}, codebook_ratio_ub={sqnr_res['codebook_ratio_ub']} "
        f"({sqnr_res['n_leaves']} leaves; {sqnr_res['sqnr_gain_db_cert']})"
    )
    for line in nc:
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
