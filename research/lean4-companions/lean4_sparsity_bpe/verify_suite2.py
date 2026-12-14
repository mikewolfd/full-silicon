#!/usr/bin/env python3
"""Run all mandatory Lean 4.36 soundness, signature, axiom, vacuity, and leanchecker gates
for Suite 2 (`SparsityBPEDefs`, `SparsityBPESpec`, `SparsityBPEProofs`) and write
`verification_receipt.json`.
"""
from __future__ import annotations

import json
import os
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


def main() -> int:
    receipt: dict = {
        "ticket": "fs-ohy7",
        "suite": "sparsity_bpe",
        "toolchain": (SUITE_DIR / "lean-toolchain").read_text(encoding="utf-8").strip(),
        "modules": ["SparsityBPEDefs", "SparsityBPESpec", "SparsityBPEProofs"],
        "theorem_count": len(THEOREMS),
        "theorems": THEOREMS,
        "gates": {},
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
        defs_audit["rc"] == 0
        and proofs_audit["rc"] == 0
        and ax_res["rc"] == 0
        and receipt["gates"]["print_axioms"]["all_standard"]
        and all_vacuity_rejected
        and lc_res["rc"] == 0
    )
    receipt["status"] = "PASS" if overall_pass else "FAIL"

    out_path = SUITE_DIR / "verification_receipt.json"
    text = json.dumps(receipt, indent=2) + "\n"
    # keep the tracked receipt free of host-specific absolute paths (repo leak-check invariant)
    repo_root = str(AUDIT_SCRIPT.parents[5])
    text = text.replace(repo_root, "<repo>").replace(str(Path.home()), "$HOME")
    out_path.write_text(text, encoding="utf-8")
    print(f"VERIFICATION STATUS: {receipt['status']}")
    print(f"  static_defs_audit: rc={defs_audit['rc']} ({defs_audit['stdout']})")
    print(f"  official_audit_run_lean: rc={proofs_audit['rc']} ({proofs_audit['stdout']})")
    print(f"  print_axioms: checked={len(axioms_map)}/{len(THEOREMS)} all_standard={receipt['gates']['print_axioms']['all_standard']}")
    print(f"  exhaustive_vacuity_probe: rejected={receipt['gates']['exhaustive_vacuity_probe']['rejected_count']}/{len(THEOREMS)}")
    print(f"  leanchecker: rc={lc_res['rc']} wall_s={lc_res['wall_s']}")
    print(f"  leanchecker_paranoid: rc={lcp_res['rc']} wall_s={lcp_res['wall_s']}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
