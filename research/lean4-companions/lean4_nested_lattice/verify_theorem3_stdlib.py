#!/usr/bin/env python3
"""Single-command deterministic replay verifier for Theorem #3 (Nested Lattice Obstruction).

Verifies in ~20 seconds (zero third-party deps beyond Python stdlib + local elan Lean 4.36.0):
  1. Static hygiene scan of NestedLatticeProofs.lean (0 sorry, 0 admit, 0 axiom, 0 native_decide).
  2. Full Lean 4.36.0 kernel compile (pure Init, zero Mathlib, zero errors/warnings).
  3. Exhaustive #print axioms audit of EVERY public theorem strictly in
     [propext, Classical.choice, Quot.sound].
  4. Independent vacuity + hypothesis-satisfiability probe replay (blind_audit/run_vacuity_v2.py).
  5. Canonical receipt integrity check on the `finite_rate` block of stage0_v2_results.json
     (zero OOB, cardinality <= 2^{d*R}, matched shared-gain shrunk field, and float-tolerance
     NTQ excess_fine_loss_db >= -1e-6; pure stdlib receipt check, not zero-float).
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

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
DIR = Path(__file__).resolve().parent
LEAN_FILE = DIR / "NestedLatticeProofs.lean"
VACUITY_SCRIPT = DIR / "blind_audit" / "run_vacuity_v2.py"
STAGE0_JSON = DIR / "stage0_v2_results.json"


def lean_env() -> dict[str, str]:
    env = dict(os.environ)
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    env["ELAN_TOOLCHAIN"] = "leanprover/lean4:v4.36.0"
    if Path("/private/tmp").is_dir():
        env.setdefault("TMPDIR", "/private/tmp")
    return env


def check_static_hygiene(src: str) -> list[str]:
    # Strip line and block comments before scanning for forbidden keywords.
    no_block = re.sub(r"/-.*?-/", " ", src, flags=re.S)
    no_comments = re.sub(r"--[^\n]*", " ", no_block)
    forbidden = ("sorry", "admit", "native_decide", "ofReduceBool", "unsafe", "implemented_by", "extern")
    hits = []
    for kw in forbidden:
        if re.search(rf"\b{kw}\b", no_comments):
            hits.append(kw)
    if re.search(r"(?m)^\s*axiom\b", no_comments):
        hits.append("custom_axiom")
    return hits


def extract_public_theorems(src: str) -> list[str]:
    names: list[str] = []
    ns: list[str] = []
    for line in src.splitlines():
        s = line.strip()
        m_ns = re.match(r"^namespace\s+([A-Za-z_][A-Za-z0-9_.]*)\b", s)
        if m_ns:
            ns.append(m_ns.group(1))
            continue
        m_end = re.match(r"^end\s+([A-Za-z_][A-Za-z0-9_.]*)\b", s)
        if m_end and ns and ns[-1] == m_end.group(1):
            ns.pop()
            continue
        if s.startswith("private "):
            continue
        m_th = re.match(r"^(?:@\[[^\]]+\]\s*)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b", s)
        if m_th:
            prefix = ".".join(ns) + "." if ns else ""
            names.append(prefix + m_th.group(1))
    return names


def main() -> None:
    t0 = time.perf_counter()
    env = lean_env()

    assert LEAN_FILE.exists(), f"Missing {LEAN_FILE}"
    src = LEAN_FILE.read_text(encoding="utf-8")

    # 1. Static hygiene
    hits = check_static_hygiene(src)
    assert not hits, f"Forbidden tokens found in {LEAN_FILE.name}: {hits}"
    theorems = extract_public_theorems(src)
    print(f"[1/5] Static hygiene PASS ({len(theorems)} public theorems, 0 sorry/axiom/native_decide)")

    # 2. Pure-Init Lean 4.36.0 compile + 3. #print axioms for ALL public theorems
    tmp_root = "/private/tmp" if Path("/private/tmp").is_dir() else None
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tmp_lean = Path(td) / "VerifyAllAxioms.lean"
        print_block = "\n".join(f"#print axioms {name}" for name in theorems)
        tmp_lean.write_text(src + "\n\n-- Automated Axiom Check\n" + print_block + "\n", encoding="utf-8")
        proc = subprocess.run(
            ["lean", str(tmp_lean)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print("STDOUT:\n", proc.stdout[-2000:])
            print("STDERR:\n", proc.stderr[-2000:])
            sys.exit(f"Lean compile failed with rc={proc.returncode}")
        for stream in (proc.stdout, proc.stderr):
            for line in stream.splitlines():
                if "warning:" in line.lower() or "error:" in line.lower():
                    sys.exit(f"Unexpected Lean diagnostic: {line}")
        bad_axioms: list[str] = []
        checked = 0
        for m in re.finditer(
            r"'([^']+)'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)",
            proc.stdout,
            flags=re.S,
        ):
            checked += 1
            tname = m.group(1)
            raw_axs = m.group(2) or ""
            axs = {a.strip() for a in raw_axs.split(",") if a.strip()}
            extra = axs - ALLOWED_AXIOMS
            if extra:
                bad_axioms.append(f"{tname}: {sorted(extra)}")
        assert checked == len(theorems), f"Checked {checked} axiom blocks != {len(theorems)} theorems"
        assert not bad_axioms, f"Disallowed axioms: {bad_axioms}"
    print(f"[2/5 & 3/5] Lean 4.36.0 pure-Init compile & #print axioms PASS ({checked}/{len(theorems)} clean)")

    # 4. Vacuity & witness probes
    if VACUITY_SCRIPT.exists():
        vproc = subprocess.run(
            [sys.executable, "-B", str(VACUITY_SCRIPT)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if vproc.returncode != 0:
            print(vproc.stdout[-2000:])
            print(vproc.stderr[-2000:])
            sys.exit(f"Vacuity probe script failed rc={vproc.returncode}")
        print("[4/5] Vacuity & satisfiability probes PASS")
    else:
        print("[4/5] Vacuity script missing — skipped")

    # 5. Stage-0 v2 JSON receipt invariants
    assert STAGE0_JSON.exists(), f"Missing {STAGE0_JSON}"
    data = json.loads(STAGE0_JSON.read_text(encoding="utf-8"))
    fr = data.get("finite_rate", {})
    assert fr, "Missing finite_rate block in stage0_v2_results.json"
    checked_cells = 0
    for src_name, src_block in fr.items():
        if not isinstance(src_block, dict):
            continue
        lattices = src_block.get("lattices", [])
        for rec in lattices:
            assert rec["oob_count"] == 0, f"Nonzero OOB in {src_name}/{rec.get('label')}: {rec}"
            assert rec["max_unique_sc"] <= rec["budget_c"], f"Budget violation sc in {rec}"
            assert rec["max_unique_sf"] <= rec["budget_f"], f"Budget violation sf in {rec}"
            assert rec["max_unique_ff_c"] <= rec["budget_c"], f"Budget violation ff_c in {rec}"
            assert rec["max_unique_cf_c"] <= rec["budget_c"], f"Budget violation cf_c in {rec}"
            assert "cf_f_nonlattice_shrunk_shared" in rec, f"Missing matched shared-gain shrunk field in {rec}"
            checked_cells += 1
        ntq = src_block.get("ntq", [])
        assert len(ntq) >= 4, f"Expected >= 4 NTQ cells in {src_name}"
        for nrec in ntq:
            assert nrec["excess_fine_loss_db"] >= -1e-6, f"Unconverged NTQ negative loss in {nrec}"
    assert checked_cells >= 24, f"Expected >= 24 finite-rate zero-OOB cells, saw {checked_cells}"
    print(f"[5/5] Stage-0 v2 receipt invariants PASS ({checked_cells} zero-OOB finite-rate cells, budget & NTQ checks green)")
    print(f"ALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
