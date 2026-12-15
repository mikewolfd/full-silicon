#!/usr/bin/env python3
"""Run all mandatory Lean 4.36 soundness, signature, axiom, vacuity, leanchecker, and
independent exact-Q / numerical / negative-control gates for Suite 2 (`SparsityBPEDefs`,
`SparsityBPESpec`, `SparsityBPEProofs`).

Read-only by default (does NOT mutate tracked `verification_receipt.json` during
`verify_all_lean.py` runs). Pass `--write-receipt` to regenerate `verification_receipt.json`.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
AUDIT_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "packages/fast-shared/skills/frontier-math-prover/scripts/audit_lean_proof.py"
)
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

THEOREMS = [
    "thm_6a_amdahl_requirement",
    "thm_6a_gemma4_qwen35_amdahl_gates",
    "thm_6a_dram_subadditivity_wall",
    "thm_6a_balanced_cluster_roofline_hierarchy",
    "thm_6a_mixed_topic_threshold_and_m5_max_impossibility",
    "thm_6a_pigeonhole_topic_capacity",
    "thm_5b_sentinel_unique_suffix_array",
    "thm_5b_r_psi_eq_r_bwt",
    "thm_5b_alternating_chain_lower_bound",
    "thm_5b_fibonacci_bpe_omega_m_growth",
    "thm_5b_fibonacci_bpe_exact_witnesses",
    "thm_5c_batch_union_monotonicity_and_bounds",
    "thm_5c_batch_union_convexity_and_exp_lower_bound",
    "thm_5c_batch16_collapse_and_ivf_floor",
]


def run_timed(cmd: list[str], cwd: Path = SUITE_DIR) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    dt = round(time.perf_counter() - t0, 3)
    return {
        "cmd": " ".join(cmd),
        "rc": proc.returncode,
        "wall_s": dt,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def run_numerical_and_exact_q_checks() -> dict:
    """Independent pure-stdlib exact-Q, randomized property, and negative-control checks."""
    t0 = time.perf_counter()
    checks_passed: list[str] = []
    neg_controls_passed: list[str] = []

    # --- Group 6A: Exact-Q Amdahl gates, M5 Max / M4 Pro thresholds, randomized roofline ---
    def amdahl_e2e(f: Fraction, s: Fraction) -> Fraction:
        return Fraction(1, 1) / (1 - f * (1 - Fraction(1, 1) / s))

    def amdahl_req(f: Fraction, st: Fraction) -> Fraction:
        return f / (f - (1 - Fraction(1, 1) / st))

    g_req = amdahl_req(Fraction(269, 1000), Fraction(115, 100))
    q_req = amdahl_req(Fraction(189, 1000), Fraction(115, 100))
    assert g_req == Fraction(6187, 3187)
    assert amdahl_e2e(Fraction(269, 1000), g_req) == Fraction(115, 100)
    assert q_req == Fraction(1449, 449)
    assert amdahl_e2e(Fraction(189, 1000), q_req) == Fraction(115, 100)
    assert Fraction(128, 66) < g_req
    assert amdahl_e2e(Fraction(269, 1000), Fraction(128, 66)) < Fraction(115, 100)
    assert Fraction(320, 227) < g_req
    assert amdahl_e2e(Fraction(269, 1000), Fraction(320, 227)) < Fraction(115, 100)
    checks_passed.append("6a_exact_q_amdahl_and_m5max_m4pro_gates")

    # Negative controls for 6A boundary sensitivity
    assert Fraction(129, 66) > g_req and amdahl_e2e(Fraction(269, 1000), Fraction(129, 66)) > Fraction(115, 100)
    neg_controls_passed.append("6a_negctrl_m5max_B129_clears_gate")
    # Without U = 1 saturation (e.g., U = 1/2), B = 128 on M5 Max is NOT blocked
    assert (Fraction(128, 66) / Fraction(1, 2)) > g_req
    neg_controls_passed.append("6a_negctrl_unsaturated_U_half_not_blocked")
    # Padded B_tilde > B can exceed unpadded 1 / p_bar ceiling
    # B = 1, I = 2, |M_0| = 1 => p_bar = 1/2, U = 1/2, M_ridge = 1, B_tilde = 3, b_tilde = [1]
    # tDense(3, 1) = 3, tGlobal(S_hot=empty) = max(1/2, 1/2) = 1/2 => sDownGlobal = 6 > 1/p_bar = 2
    assert Fraction(3, 1) / Fraction(1, 2) > Fraction(2, 1)
    neg_controls_passed.append("6a_negctrl_padded_B_tilde_exceeds_inv_p_bar")

    rng = random.Random(42)
    for _ in range(2000):
        B = rng.choice([1, 2, 4, 8, 9, 16, 32])
        I = rng.choice([1, 2, 5, 16, 48])
        G = rng.choice([1, 2, 4, B])
        M = [set(i for i in range(I) if rng.random() < rng.uniform(0.05, 0.8)) for _ in range(B)]
        if not any(M):
            M[0].add(0)
        C = [set() for _ in range(G)]
        for b in range(B):
            C[rng.randrange(G)].add(b)
            if rng.random() < 0.2:
                C[rng.randrange(G)].add(b)
        S_hot = set(i for i in range(I) if rng.random() < rng.uniform(0.0, 0.6))
        M_ridge = rng.choice([Fraction(1, 1), Fraction(227, 10), Fraction(66, 1)])
        B_tilde = Fraction(B, 1) + rng.choice([Fraction(0, 1), Fraction(1, 2), Fraction(4, 1)])
        b_tilde = [Fraction(len(C[g]), 1) + rng.choice([Fraction(0, 1), Fraction(1, 1)]) for g in range(G)]

        U_set = set().union(*M)
        U = Fraction(len(U_set), I)
        p_bar = Fraction(sum(len(m) for m in M), B * I)
        cold = [set().union(*(M[b] - S_hot for b in C[g])) if C[g] else set() for g in range(G)]
        h = Fraction(len(S_hot), I)
        u_cold = [Fraction(len(c), I) for c in cold]

        assert len(U_set) <= len(S_hot) + sum(len(c) for c in cold)
        assert sum(len(m) for m in M) <= B * len(S_hot) + sum(len(C[g]) * len(cold[g]) for g in range(G))
        assert p_bar <= U

        t_dense_pad = max(Fraction(1, 1), B_tilde / M_ridge)
        t_dense_unpad = max(Fraction(1, 1), Fraction(B, 1) / M_ridge)
        t_serial = h * max(Fraction(1, 1), B_tilde / M_ridge) + sum(
            u_cold[g] * max(Fraction(1, 1), b_tilde[g] / M_ridge) for g in range(G)
        )
        t_global_pad = max(
            h + sum(u_cold),
            (B_tilde * h + sum(b_tilde[g] * u_cold[g] for g in range(G))) / M_ridge,
        )
        t_global_unpad = max(
            h + sum(u_cold),
            (Fraction(B, 1) * h + sum(b_tilde[g] * u_cold[g] for g in range(G))) / M_ridge,
        )
        assert t_global_pad <= t_serial
        assert U <= t_global_pad
        assert Fraction(B, 1) * p_bar / M_ridge <= t_global_pad
        assert t_dense_pad / t_global_pad <= min(t_dense_pad / U, t_dense_pad / (Fraction(B, 1) * p_bar / M_ridge))
        assert t_dense_unpad / t_global_unpad <= min(t_dense_unpad / U, Fraction(1, 1) / p_bar)
    checks_passed.append("6a_2000_exact_q_roofline_trials")

    # Pigeonhole topic capacity exact check (tight witness)
    # I=10, K=2, |S_core|=2, |P_0|=4, |P_1|=4 => omega=1/5, p_bar=3/5, (1-omega)/(p_bar-omega)=2=K
    omega, p_bar_t = Fraction(2, 10), Fraction(6, 10)
    assert p_bar_t == omega + (1 - omega) / 2
    assert Fraction(2, 1) == (1 - omega) / (p_bar_t - omega)
    checks_passed.append("6a_pigeonhole_tight_witness")

    # --- Group 5B: Exact Fibonacci BWT / Psi / BPE replay + negative controls ---
    def fib_word(k: int) -> list[int]:
        if k == 0:
            return [1]
        if k == 1:
            return [1, 2]
        a, b = [1], [1, 2]
        for _ in range(2, k + 1):
            a, b = b, b + a
        return b

    def merge_pair(x: int, y: int, merged: int, w: list[int]) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(w):
            if i + 1 < len(w) and w[i] == x and w[i + 1] == y:
                out.append(merged)
                i += 2
            else:
                out.append(w[i])
                i += 1
        return out

    def bpe_single_utf8_lex(w: list[int]) -> list[int]:
        return [3 if c == 2 else (2 if c == 3 else c) for c in w]

    def bpe4_merge_rank(w: list[int]) -> list[int]:
        w = merge_pair(2, 1, 3, w)
        w = merge_pair(1, 3, 4, w)
        w = merge_pair(4, 3, 5, w)
        w = merge_pair(4, 5, 6, w)
        return w

    def bpe4_utf8_lex(w: list[int]) -> list[int]:
        return [6 if c == 5 else (5 if c == 6 else c) for c in bpe4_merge_rank(w)]

    def bwt_psi_runs(w: list[int]) -> tuple[int, int]:
        s = w + [0]
        n = len(s)
        rots = [tuple(s[p:] + s[:p]) for p in range(n)]
        sa = sorted(range(n), key=lambda p: rots[p])
        isa = [0] * n
        for r, p in enumerate(sa):
            isa[p] = r
        F = [s[sa[r]] for r in range(n)]
        L = [s[(sa[r] - 1) % n] for r in range(n)]
        psi = [isa[(sa[r] + 1) % n] for r in range(n)]
        r_bwt = 1 + sum(1 for r in range(n - 1) if L[r] != L[r + 1])
        r_psi = 1 + sum(1 for i in range(n - 1) if not (F[i] == F[i + 1] and psi[i + 1] == psi[i] + 1))
        assert r_bwt == r_psi
        return r_bwt, r_psi

    expected_witnesses = [
        ("fib4", fib_word(4), 4),
        ("fib6", fib_word(6), 4),
        ("fib8", fib_word(8), 4),
        ("fib4_aa_rank", merge_pair(1, 1, 3, fib_word(4)), 7),
        ("fib6_aa_rank", merge_pair(1, 1, 3, fib_word(6)), 10),
        ("fib8_aa_rank", merge_pair(1, 1, 3, fib_word(8)), 12),
        ("fib6_aa_lex", bpe_single_utf8_lex(merge_pair(1, 1, 3, fib_word(6))), 9),
        ("fib8_aa_lex", bpe_single_utf8_lex(merge_pair(1, 1, 3, fib_word(8))), 11),
        ("fib8_4m_rank", bpe4_merge_rank(fib_word(8)), 6),
        ("fib8_4m_lex", bpe4_utf8_lex(fib_word(8)), 4),
        ("fib10_4m_rank", bpe4_merge_rank(fib_word(10)), 8),
        ("fib10_4m_lex", bpe4_utf8_lex(fib_word(10)), 4),
    ]
    for name, word, exp in expected_witnesses:
        r_bwt, r_psi = bwt_psi_runs(word)
        assert r_bwt == exp and r_psi == exp, f"{name}: got {r_psi}, expected {exp}"
    for m in range(1, 7):
        w_m = merge_pair(1, 1, 3, fib_word(2 * m))
        _, rp = bwt_psi_runs(w_m)
        assert rp >= 2 * m + 2
    # Verify bpe4 alphabet on fibWord(8..12) is strictly {5, 6} so swap matches UTF-8 lex
    for k in (8, 10, 12):
        assert sorted(set(bpe4_merge_rank(fib_word(k)))) == [5, 6]
    checks_passed.append("5b_12_witnesses_and_m1_to_6_growth")

    # Negative controls for 5B: most-frequent single merges (1,2->3) and (2,1->3) do NOT blow up
    for m in (2, 3, 4, 5):
        assert bwt_psi_runs(merge_pair(1, 2, 3, fib_word(2 * m)))[1] == 4
        assert bwt_psi_runs(merge_pair(2, 1, 3, fib_word(2 * m)))[1] == 4
    neg_controls_passed.append("5b_negctrl_single_merge_12_21_stay_rPsi_4")

    # --- Group 5C: Exact-Q fUnion, IVF floor, Shannon RD monotonicity + negative control ---
    assert 1 - Fraction(1, 2) ** 16 == Fraction(65535, 65536) > Fraction(99998, 100000)
    assert 1 - Fraction(3, 4) ** 16 > Fraction(9899, 10000)
    # Negative control: f = 49/100 < 1/2 fails the 65535/65536 floor
    assert 1 - Fraction(51, 100) ** 16 < Fraction(65535, 65536)
    neg_controls_passed.append("5c_negctrl_f_0p49_fails_b16_floor")

    for f_num, f_den in ((0, 1), (1, 100), (1, 4), (1, 2), (1, 1)):
        f_q = Fraction(f_num, f_den)
        f_fl = float(f_q)
        for B in (0, 1, 2, 8, 16):
            fu_q = 1 - (1 - f_q) ** B
            assert 0 <= fu_q <= 1
            assert fu_q <= B * f_q
            assert 1.0 - math.exp(-B * f_fl) <= float(fu_q) + 1e-15
            d1 = (1 - (1 - f_q) ** (B + 1)) - fu_q
            d2 = (1 - (1 - f_q) ** (B + 2)) - (1 - (1 - f_q) ** (B + 1))
            assert d2 <= d1
    for Kc in (1, 16, 256, 4096):
        prev = 1.0
        for D in (1.0, 16.0, 64.0, 768.0):
            rho2 = 1.0 - Kc ** (-2.0 / D)
            assert 0.0 <= rho2 <= prev and rho2 < 1.0
            prev = rho2
    checks_passed.append("5c_exact_q_union_ivf_shannon_checks")

    dt = round(time.perf_counter() - t0, 3)
    return {
        "rc": 0,
        "wall_s": dt,
        "checks_passed": checks_passed,
        "negative_controls_passed": neg_controls_passed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--write-receipt",
        action="store_true",
        help="Write/update tracked verification_receipt.json (default: read-only).",
    )
    ap.add_argument(
        "--only-numerical",
        action="store_true",
        help="Run only the fast independent exact-Q / numerical / negative-control gate.",
    )
    args = ap.parse_args(argv)

    num_res = run_numerical_and_exact_q_checks()
    if args.only_numerical:
        print(
            f"NUMERICAL/EXACT-Q STATUS: PASS (wall_s={num_res['wall_s']}, "
            f"checks={len(num_res['checks_passed'])}, neg_controls={len(num_res['negative_controls_passed'])})"
        )
        return 0

    receipt: dict = {
        "ticket": "fs-ohy7",
        "suite": "sparsity_bpe",
        "toolchain": (SUITE_DIR / "lean-toolchain").read_text(encoding="utf-8").strip(),
        "modules": ["SparsityBPEDefs", "SparsityBPESpec", "SparsityBPEProofs"],
        "theorem_count": len(THEOREMS),
        "theorems": THEOREMS,
        "gates": {
            "numerical_and_exact_q": num_res,
        },
    }

    # Gate 1: Official audit_lean_proof.py (Defs static + Proofs vs Spec --run-lean)
    defs_audit = run_timed([sys.executable, str(AUDIT_SCRIPT), "SparsityBPEDefs.lean"])
    proofs_audit = run_timed(
        [
            sys.executable,
            str(AUDIT_SCRIPT),
            "SparsityBPEProofs.lean",
            "--spec",
            "SparsityBPESpec.lean",
            "--run-lean",
            "--lake-dir",
            ".",
        ]
    )
    receipt["gates"]["static_defs_audit"] = defs_audit
    receipt["gates"]["official_audit_run_lean"] = proofs_audit

    # Gate 2: Explicit #print axioms capture for all 14 theorems
    src = (SUITE_DIR / "SparsityBPEProofs.lean").read_text(encoding="utf-8")
    ax_lines = "\n".join(f"#print axioms {t}" for t in THEOREMS)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".lean", dir=str(SUITE_DIR), delete=False, encoding="utf-8"
    ) as tf:
        tf.write(src + "\n\n-- Axiom verification\n" + ax_lines + "\n")
        ax_path = Path(tf.name)
    try:
        ax_res = run_timed(["lake", "env", "lean", "-j1", str(ax_path)])
    finally:
        ax_path.unlink(missing_ok=True)

    axioms_map: dict[str, list[str]] = {}
    disallowed: dict[str, list[str]] = {}
    for line in (ax_res["stdout"] + "\n" + ax_res["stderr"]).splitlines():
        m = re.search(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", line)
        if m:
            thm = m.group(1)
            axs = sorted({a.strip() for a in m.group(2).split(",") if a.strip()})
            axioms_map[thm] = axs
            bad = sorted(set(axs) - STANDARD_AXIOMS)
            if bad:
                disallowed[thm] = bad
        else:
            m0 = re.search(r"'([^']+)'\s+does not depend on any axioms", line)
            if m0:
                axioms_map[m0.group(1)] = []
    receipt["gates"]["print_axioms"] = {
        "rc": ax_res["rc"],
        "wall_s": ax_res["wall_s"],
        "checked_count": len(axioms_map),
        "all_standard": (len(axioms_map) == len(THEOREMS)) and (len(disallowed) == 0),
        "disallowed": disallowed,
        "axioms_by_theorem": axioms_map,
    }

    # Gate 3: Exhaustive --emit-vacuity-probe check across ALL 14 theorems
    vacuity_results: dict[str, dict] = {}
    all_vacuity_rejected = True
    for thm in THEOREMS:
        probe_path = SUITE_DIR / f"_tmp_vacuity_{thm}.lean"
        try:
            emit_res = run_timed(
                [
                    sys.executable,
                    str(AUDIT_SCRIPT),
                    "SparsityBPEProofs.lean",
                    "--theorem",
                    thm,
                    "--emit-vacuity-probe",
                    str(probe_path),
                ]
            )
            if emit_res["rc"] != 0:
                vacuity_results[thm] = {"emit_rc": emit_res["rc"], "rejected": False}
                all_vacuity_rejected = False
                continue
            lean_res = run_timed(["lake", "env", "lean", "-j1", str(probe_path)])
            rejected = lean_res["rc"] != 0
            if not rejected:
                all_vacuity_rejected = False
            vacuity_results[thm] = {
                "emit_rc": emit_res["rc"],
                "compile_rc": lean_res["rc"],
                "wall_s": lean_res["wall_s"],
                "rejected_opaque_conclusion": rejected,
            }
        finally:
            probe_path.unlink(missing_ok=True)
    receipt["gates"]["exhaustive_vacuity_probe"] = {
        "checked": len(THEOREMS),
        "rejected_count": sum(1 for v in vacuity_results.values() if v.get("rejected_opaque_conclusion")),
        "all_rejected": all_vacuity_rejected,
        "per_theorem": vacuity_results,
    }

    # Gate 4: Independent kernel replay via `lake env leanchecker SparsityBPEProofs`
    lc_res = run_timed(["lake", "env", "leanchecker", "SparsityBPEProofs"])
    receipt["gates"]["leanchecker"] = lc_res

    # Optional bonus: `leanchecker-paranoid` if present in toolchain
    lcp_res = run_timed(["lake", "env", "leanchecker-paranoid", "SparsityBPEProofs"])
    receipt["gates"]["leanchecker_paranoid"] = lcp_res

    # Overall verdict
    overall_pass = (
        num_res["rc"] == 0
        and defs_audit["rc"] == 0
        and proofs_audit["rc"] == 0
        and ax_res["rc"] == 0
        and receipt["gates"]["print_axioms"]["all_standard"]
        and all_vacuity_rejected
        and lc_res["rc"] == 0
    )
    receipt["status"] = "PASS" if overall_pass else "FAIL"

    if args.write_receipt:
        out_path = SUITE_DIR / "verification_receipt.json"
        text = json.dumps(receipt, indent=2) + "\n"
        # keep the tracked receipt free of host-specific absolute paths (repo leak-check invariant)
        repo_root = str(AUDIT_SCRIPT.parents[5])
        text = text.replace(repo_root, "<repo>").replace(str(Path.home()), "$HOME")
        out_path.write_text(text, encoding="utf-8")
    print(f"VERIFICATION STATUS: {receipt['status']}")
    print(
        f"  numerical_and_exact_q: rc={num_res['rc']} checks={len(num_res['checks_passed'])} "
        f"neg_controls={len(num_res['negative_controls_passed'])} wall_s={num_res['wall_s']}"
    )
    print(f"  static_defs_audit: rc={defs_audit['rc']} ({defs_audit['stdout']})")
    print(f"  official_audit_run_lean: rc={proofs_audit['rc']} ({proofs_audit['stdout']})")
    print(f"  print_axioms: checked={len(axioms_map)}/{len(THEOREMS)} all_standard={receipt['gates']['print_axioms']['all_standard']}")
    print(f"  exhaustive_vacuity_probe: rejected={receipt['gates']['exhaustive_vacuity_probe']['rejected_count']}/{len(THEOREMS)}")
    print(f"  leanchecker: rc={lc_res['rc']} wall_s={lc_res['wall_s']}")
    print(f"  leanchecker_paranoid: rc={lcp_res['rc']} wall_s={lcp_res['wall_s']}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
