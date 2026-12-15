#!/usr/bin/env python3
"""Zero-Float Pure-Stdlib Exact-Q Replay Checker for Package 5 (fs-u9va).

Verifies in exact Python `int` and `fractions.Fraction` arithmetic (ZERO `float`
literals, ZERO runtime `float` objects, ZERO third-party dependencies; runs under
`python3 -S -B`):
  1. Self-AST & bytecode zero-float, zero-int-div, & pure-stdlib audit.
  2. Exact per-list block-padding waste identity and VByte `<16` short-list dominance.
  3. Real FiQA corpus exact integer histogram (`N_terms=78280`, `N_short=66373`,
     `P_short=170499`, `N_long=11907`, `P_tot=4849319`) cross-checked with exact
     half-ULP (`<= 1/200`) rounding against `audit_2_u9va.json`,
     `blind_audit_bcde_receipt.json`, `u9va_wire_check.json`, and
     `fiqa_exact_histogram.json` (parsed strictly via `parse_float=Fraction`).
  4. Exhaustive exact grid verification of `OptPFD128` vs `BP128` vs `AdaptiveGap-16`
     cluster-jump dominance (both symmetric equal-skip and asymmetric +32b skip).
  5. Four deliberate negative controls that MUST fail and be caught.
"""

from __future__ import annotations

import ast
import json
import sys
from fractions import Fraction
from pathlib import Path


ALLOWED_STDLIB_IMPORTS = frozenset({"__future__", "ast", "fractions", "json", "pathlib", "sys"})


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


def pad_block_bits(B: int, h: int, b: int) -> int:
    return h + B * b


def exact_payload_bits(df: int, b: int) -> int:
    return df * b


def pad_waste_bits(B: int, h: int, df: int, b: int) -> int:
    assert df < B
    return h + (B - df) * b


def vbyte_bits(b: int) -> int:
    assert b >= 1
    return 8 * ((b + 6) // 7)


def bp128_bits(b_out: int) -> int:
    return 8 + 128 * b_out


def ag16_bits(b: int, b_out: int, s: int) -> int:
    assert 0 <= s <= 8
    return 32 + 16 * s * b_out + 16 * (8 - s) * b


def ag16_with_skip_bits(b: int, b_out: int, s: int, skip_bits: int) -> int:
    return ag16_bits(b, b_out, s) + skip_bits


def optpfd128_bits(b: int, b_exc: int, e: int) -> int:
    return 16 + 128 * b + e * (8 + b_exc)


def check_perlist_padding_and_vbyte() -> int:
    checks = 0
    for B in (16, 32, 128):
        for h in (4, 8):
            for df in range(1, B):
                for b in range(2, 33):
                    exact_p = exact_payload_bits(df, b)
                    waste = pad_waste_bits(B, h, df, b)
                    block = pad_block_bits(B, h, b)
                    assert exact_p + waste == block
                    assert block - exact_p == waste
                    assert waste >= h + 2 * (B - df)
                    assert waste >= h + b
                    assert waste <= pad_waste_bits(B, h, 1, b)
                    assert pad_waste_bits(B, h, 1, b) == h + (B - 1) * b
                    checks += 1

    # VByte <16 dominance checks matching Lean theorem 5.1d
    for b in range(2, 65):
        for df in range(1, 5):
            assert df * vbyte_bits(b) < pad_block_bits(16, 4, b)
            checks += 1
    for b in range(8, 65):
        for df in range(1, 9):
            assert df * vbyte_bits(b) < pad_block_bits(16, 4, b)
            checks += 1
    return checks


def check_fiqa_real_receipts(receipts_dir: Path) -> dict[str, str]:
    hist_path = Path(__file__).resolve().parent / "fiqa_exact_histogram.json"
    audit2_path = receipts_dir / "audit_2_u9va.json"
    wire_path = receipts_dir / "u9va_wire_check.json"
    bcde_path = receipts_dir / "blind_audit_bcde_receipt.json"

    hist = load_json_exact_q(hist_path)
    audit2 = load_json_exact_q(audit2_path)
    wire = load_json_exact_q(wire_path)
    bcde = load_json_exact_q(bcde_path)

    # Exact FiQA corpus integer parameters (verified directly from BM25Index on vpack_fiqa)
    N_terms = hist["n_terms"]
    N_short = hist["n_short"]
    P_short = hist["p_short"]
    N_long = hist["n_long"]
    P_tot = hist["p_tot"]
    assert (N_terms, N_short, P_short, N_long, P_tot) == (78280, 66373, 170499, 11907, 4849319)
    assert N_short + N_long == N_terms
    assert P_short + hist["p_long"] == P_tot

    # Cross-check exact integers against real audit receipts
    rgp_acct = audit2["per_list_accounting"]["rgp_ginger"]
    probe_c = bcde["probe_c_u9va"]
    assert rgp_acct["n_terms"] == N_terms == probe_c["n_terms"]
    assert rgp_acct["n_postings"] == P_tot == probe_c["n_postings"]

    # Confirm exact 2-decimal-place half-ULP rounding (<= 1/200 = 0.005) against both receipts
    pct_short_terms = Fraction(N_short * 100, N_terms)
    pct_short_post = Fraction(P_short * 100, P_tot)
    assert abs(pct_short_terms - rgp_acct["df_stats"]["pct_terms_lt16"]) <= Fraction(1, 200)
    assert abs(pct_short_terms - probe_c["pct_terms_df_lt_16"]) <= Fraction(1, 200)
    assert abs(pct_short_post - rgp_acct["df_stats"]["pct_postings_in_df_lt16"]) <= Fraction(1, 200)
    assert abs(pct_short_post - probe_c["pct_postings_df_lt_16"]) <= Fraction(1, 200)

    # Verify exact histogram conservation identities for both original & rgp_ginger
    dummy_slots = 16 * N_short - P_short
    assert dummy_slots == 891469 == hist["short_dummy_slots"]
    assert P_short <= 15 * N_short

    for order_key in ("original", "rgp_ginger"):
        entry = hist[order_key]
        lists_by_b = {int(k): v for k, v in entry["short_lists_by_b"].items()}
        dummy_by_b = {int(k): v for k, v in entry["short_dummy_by_b"].items()}
        post_by_b = {int(k): v for k, v in entry["short_post_by_b"].items()}
        assert sum(lists_by_b.values()) == N_short
        assert sum(dummy_by_b.values()) == dummy_slots
        assert sum(post_by_b.values()) == P_short
        for b_val in lists_by_b:
            assert 16 * lists_by_b[b_val] - post_by_b[b_val] == dummy_by_b[b_val]
        pay_waste = sum(b_val * cnt for b_val, cnt in dummy_by_b.items())
        assert pay_waste == entry["short_pay_waste_bits"]
        assert 4 * N_short + pay_waste == entry["short_pad_h4_waste_bits"]
        assert 8 * N_short + pay_waste == entry["short_pad_h8_waste_bits"]
        assert entry["short_pad_h8_waste_bits"] + entry["long_tail_waste_bits"] == entry["total_pad_waste_h8_bits"]
        assert 8 * N_short + sum(16 * b_val * n_l for b_val, n_l in lists_by_b.items()) == entry["short_pad16_total_h8_bits"]
        # Dummy-slot-weighted average bitwidth strictly exceeds 15 (>= 12 and >= 6)
        assert Fraction(pay_waste, dummy_slots) > Fraction(15, 1)

    # Exact Theorem 5.1c rational certificates
    w_b6 = Fraction(dummy_slots * 6, P_tot)
    w_b12 = Fraction(dummy_slots * 12, P_tot)
    rgp_h = hist["rgp_ginger"]
    orig_h = hist["original"]
    w_rgp_b16_sub = Fraction(8 * 64285 + (16 * 64285 - 166339) * 16, P_tot)
    w_rgp_short_h8 = Fraction(rgp_h["short_pad_h8_waste_bits"], P_tot)
    w_orig_short_h8 = Fraction(orig_h["short_pad_h8_waste_bits"], P_tot)
    w_rgp_total_h8 = Fraction(rgp_h["total_pad_waste_h8_bits"], P_tot)
    w_orig_total_h8 = Fraction(orig_h["total_pad_waste_h8_bits"], P_tot)

    assert w_b6 > Fraction(11, 10)
    assert w_b12 > Fraction(22, 10)
    assert w_rgp_b16_sub > Fraction(295, 100)
    assert w_rgp_short_h8 > Fraction(302, 100)
    assert w_orig_short_h8 > Fraction(300, 100)
    assert w_rgp_total_h8 > Fraction(327, 100) > Fraction(32, 10)
    assert w_orig_total_h8 > Fraction(323, 100) > Fraction(32, 10)

    # Exact Theorem 5.1d VByte <16 short-list savings over naive 16-pad
    vbyte_short_ub = Fraction(24 * P_short, P_tot)
    pad16_rgp_b16_sub = Fraction(8 * 64285 + 16 * 64285 * 16, P_tot)
    assert vbyte_short_ub + Fraction(265, 100) < pad16_rgp_b16_sub
    assert Fraction(rgp_h["short_vbyte_bits"], P_tot) + Fraction(297, 100) < Fraction(rgp_h["short_pad16_total_h8_bits"], P_tot)

    # Empirical FiQA payload & skip exact-Q checks across ALL 3 orderings in audit_2_u9va.json
    # (original, bp_rgb, rgp_ginger) and BOTH orderings in blind_audit_bcde_receipt.json!
    orig_pay = audit2["per_list_accounting"]["original"]["bits_per_id_payload_only"]
    bp_pay = audit2["per_list_accounting"]["bp_rgb"]["bits_per_id_payload_only"]
    rgp_pay = rgp_acct["bits_per_id_payload_only"]

    assert orig_pay["perlist_ag_naive_pad16"] - orig_pay["flat_ag_probe"] == Fraction(3198, 1000)
    assert bp_pay["perlist_ag_naive_pad16"] - bp_pay["flat_ag_probe"] == Fraction(3206, 1000)

    flat_ag = rgp_pay["flat_ag_probe"]
    naive_pad16 = rgp_pay["perlist_ag_naive_pad16"]
    ag_hybrid = rgp_pay["perlist_ag_hybrid_vbyte_lt16"]
    assert flat_ag == Fraction(7384, 1000)
    assert naive_pad16 == Fraction(10629, 1000)
    assert ag_hybrid == Fraction(7397, 1000)

    bloat_vs_flat = naive_pad16 - flat_ag
    bloat_rel_flat = bloat_vs_flat / flat_ag
    bloat_vs_hybrid = naive_pad16 - ag_hybrid
    assert bloat_vs_flat == Fraction(3245, 1000) > Fraction(32, 10)
    assert bloat_vs_hybrid == Fraction(3232, 1000) > Fraction(32, 10)
    assert bloat_rel_flat > Fraction(439, 1000)  # +43.95% (~+44% bloat)

    # Probe C per-list RAM ordering for BOTH original and rgp_ginger
    orig_c = probe_c["per_list"]["original"]
    rgp_c = probe_c["per_list"]["rgp_ginger"]
    assert orig_c["pfor128_perlist_b_per_id"] == Fraction(7169, 1000)
    assert orig_c["bp128_perlist_b_per_id"] == Fraction(754, 100)
    assert orig_c["ag_hybrid_vbyte_b_per_id"] == Fraction(7608, 1000)
    assert orig_c["pfor128_perlist_b_per_id"] < orig_c["bp128_perlist_b_per_id"] < orig_c["ag_hybrid_vbyte_b_per_id"]
    assert orig_c["pfor128_plus_w128_off_b_per_id"] < orig_c["ag_hybrid_plus_w128_off_b_per_id"]

    # Direct empirical corroboration of Theorems 5.2a-5.2b: under RGP cluster reordering,
    # BP128 regresses (+0.181 b/id) due to cluster-jump amplification, while OptPFD128 improves (-0.059 b/id)!
    assert rgp_c["bp128_perlist_b_per_id"] - orig_c["bp128_perlist_b_per_id"] == Fraction(181, 1000) > 0
    assert orig_c["pfor128_perlist_b_per_id"] - rgp_c["pfor128_perlist_b_per_id"] == Fraction(59, 1000) > 0

    assert rgp_c["pfor128_perlist_b_per_id"] == Fraction(711, 100)
    assert rgp_c["ag_hybrid_vbyte_b_per_id"] == Fraction(7397, 1000)
    assert rgp_c["bp128_perlist_b_per_id"] == Fraction(7721, 1000)
    assert rgp_c["ag_padded16_b_per_id"] == Fraction(10629, 1000)
    assert rgp_c["svb_perlist_b_per_id"] == Fraction(10903, 1000)
    assert (
        rgp_c["pfor128_perlist_b_per_id"]
        < rgp_c["ag_hybrid_vbyte_b_per_id"]
        < rgp_c["bp128_perlist_b_per_id"]
        < rgp_c["ag_padded16_b_per_id"]
        < rgp_c["svb_perlist_b_per_id"]
    )
    assert rgp_c["pfor128_plus_w128_off_b_per_id"] == Fraction(7344, 1000)
    assert rgp_c["ag_hybrid_plus_w128_off_b_per_id"] == Fraction(7631, 1000)
    assert rgp_c["pfor128_plus_w128_off_b_per_id"] < rgp_c["ag_hybrid_plus_w128_off_b_per_id"]

    # Wire check (honest RAM vs Zstd-19 wire boundary from u9va_wire_check.json)
    assert (
        wire["optpfd128_perlist"]["ram_b_per_id"]
        < wire["ag_hybrid_perlist"]["ram_b_per_id"]
        < wire["svb_perlist"]["ram_b_per_id"]
    )
    assert (
        wire["svb_perlist"]["wire_zstd19_b_per_id"]
        < wire["optpfd128_perlist"]["wire_zstd19_b_per_id"]
        < wire["ag_hybrid_perlist"]["wire_zstd19_b_per_id"]
    )

    return {
        "N_short_P_short": f"({N_short}, {P_short})",
        "dummy_slots": str(dummy_slots),
        "w_rgp_b16_sub": str(w_rgp_b16_sub),
        "w_rgp_short_h8": str(w_rgp_short_h8),
        "w_rgp_total_h8": str(w_rgp_total_h8),
        "w_orig_total_h8": str(w_orig_total_h8),
        "bloat_vs_flat": str(bloat_vs_flat),
        "bloat_rel_flat": str(bloat_rel_flat),
    }


def check_cluster_jump_dominance_grid() -> int:
    checks = 0
    for b in range(0, 17):
        for b_out in range(b + 1, 33):
            diff = b_out - b
            assert bp128_bits(b_out) == bp128_bits(b) + 128 * diff
            assert bp128_bits(b_out) - (8 + 127 * b + b_out) == 127 * diff
            for b_exc in (diff, 8 * ((diff + 7) // 8), 16, 32):
                if b_exc <= 32:
                    savings = bp128_bits(b_out) - optpfd128_bits(b, b_exc, 1)
                    assert savings >= 128 * diff - 48 >= 80
                    checks += 1
            for e in range(1, 9):
                for s in range(1, e + 1):
                    for b_exc in (diff, 8 * ((diff + 7) // 8), 16):
                        lhs_bp = optpfd128_bits(b, b_exc, e) < bp128_bits(b_out)
                        rhs_bp = e * (8 + b_exc) + 8 < 128 * diff
                        assert lhs_bp == rhs_bp

                        # Symmetric equal-skip comparison (skip_bits = 0 and 32)
                        for skip_bits in (0, 32):
                            lhs_sym = (
                                optpfd128_bits(b, b_exc, e) + skip_bits
                                < ag16_with_skip_bits(b, b_out, s, skip_bits)
                            )
                            rhs_sym = e * (8 + b_exc) < 16 + 16 * s * diff
                            assert lhs_sym == rhs_sym

                        # Asymmetric external +32b skip comparison
                        lhs_asym = optpfd128_bits(b, b_exc, e) < ag16_with_skip_bits(b, b_out, s, 32)
                        rhs_asym = e * (8 + b_exc) < 48 + 16 * s * diff
                        assert lhs_asym == rhs_asym
                        checks += 1
                # Universal dominance when s = e with byte-aligned high bits
                b_exc_ba = 8 * ((diff + 7) // 8)
                for skip_bits in (0, 32):
                    assert optpfd128_bits(b, b_exc_ba, e) + skip_bits < ag16_with_skip_bits(b, b_out, e, skip_bits)
                    if diff >= 2:
                        assert (
                            optpfd128_bits(b, 16, e) + skip_bits + 16 + 8 * e
                            <= ag16_with_skip_bits(b, b_out, e, skip_bits)
                        )
                assert optpfd128_bits(b, b_exc_ba, e) < ag16_with_skip_bits(b, b_out, e, 32)
                checks += 1
    return checks


def run_negative_controls() -> list[str]:
    caught: list[str] = []

    # Negative Control 1: Claiming VByte beats naive 16-pad for ALL 1 <= df < 16 and b >= 2 MUST FAIL
    try:
        for df in range(1, 16):
            for b in range(2, 16):
                if not (df * vbyte_bits(b) < pad_block_bits(16, 4, b)):
                    raise ValueError(
                        f"counterexample df={df}, b={b}: vbyte={df * vbyte_bits(b)} >= pad16={pad_block_bits(16, 4, b)}"
                    )
        raise AssertionError("Negative Control 1 unexpectedly succeeded!")
    except ValueError as exc:
        caught.append(f"NC1_CAUGHT: {exc}")

    # Negative Control 2: Claiming OptPFD128 ALWAYS beats AG16 when 8 exceptions pack into s=1 sub-block
    try:
        b, b_out, b_exc, e, s = 4, 5, 8, 8, 1
        if not (optpfd128_bits(b, b_exc, e) < ag16_bits(b, b_out, s)):
            raise ValueError(
                f"counterexample e={e}, s={s}, b_out-b={b_out - b}: "
                f"optpfd128={optpfd128_bits(b, b_exc, e)} >= ag16={ag16_bits(b, b_out, s)}"
            )
        raise AssertionError("Negative Control 2 unexpectedly succeeded!")
    except ValueError as exc:
        caught.append(f"NC2_CAUGHT: {exc}")

    # Negative Control 3: Claiming FiQA b_avg=6 payload-only pad16 waste already exceeds 2.2 b/id MUST FAIL
    try:
        w_b6 = Fraction((16 * 66373 - 170499) * 6, 4849319)
        if not (w_b6 > Fraction(22, 10)):
            raise ValueError(f"counterexample b_avg=6 waste={w_b6} <= 22/10")
        raise AssertionError("Negative Control 3 unexpectedly succeeded!")
    except ValueError as exc:
        caught.append(f"NC3_CAUGHT: {exc}")

    # Negative Control 4: Claiming FiQA short-list-only RGP waste exceeds 3.05 b/id MUST FAIL
    try:
        w_rgp_short = Fraction(8 * 66373 + 14133328, 4849319)
        if not (w_rgp_short > Fraction(305, 100)):
            raise ValueError(f"counterexample RGP short-list waste={w_rgp_short} <= 305/100")
        raise AssertionError("Negative Control 4 unexpectedly succeeded!")
    except ValueError as exc:
        caught.append(f"NC4_CAUGHT: {exc}")

    assert len(caught) == 4
    return caught


def main() -> int:
    audit_self_zero_float()
    receipts_dir = Path(__file__).resolve().parent / "receipts"
    n_pad = check_perlist_padding_and_vbyte()
    fiqa_summary = check_fiqa_real_receipts(receipts_dir)
    n_jump = check_cluster_jump_dominance_grid()
    nc = run_negative_controls()

    print("PACKAGE 5 (fs-u9va) ZERO-FLOAT EXACT-Q REPLAY: PASS")
    print(f"  AST + bytecode zero-float & stdlib-only check: PASS (imports={sorted(ALLOWED_STDLIB_IMPORTS)})")
    print(f"  Per-list padding + VByte grid checks:          {n_pad} PASS")
    print(f"  Cluster-jump dominance grid checks:            {n_jump} PASS")
    print(f"  FiQA exact integer summary:                    {fiqa_summary}")
    for line in nc:
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
