#!/usr/bin/env python3
"""Layer A/B vacuity probes AND explicit pure-Init hypothesis-satisfiability witnesses for ALL 6 NEW Lean theorems."""
import concurrent.futures
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
SUITE_DIR = OUT_DIR.parent
ROOT = SUITE_DIR.parents[2]
AUDIT_SCRIPT = ROOT / "packages/fast-shared/skills/frontier-math-prover/scripts/audit_lean_proof.py"
CAND = SUITE_DIR / "NestedLatticeProofs.lean"
TMP_ROOT = "/private/tmp" if Path("/private/tmp").is_dir() else None

sys.path.insert(0, str(AUDIT_SCRIPT.parent))
import audit_lean_proof as alp

ENV = os.environ.copy()
ENV["ELAN_TOOLCHAIN"] = "leanprover/lean4:v4.36.0"
ENV["PATH"] = f"{Path.home() / '.elan/bin'}:{ENV.get('PATH', '')}"
if TMP_ROOT:
    ENV.setdefault("TMPDIR", TMP_ROOT)

NEW_THEOREMS = [
    "zd_dyadic_voronoi_reptile_disjoint",
    "d4_4pt_variance_ge_three_fourths",
    "D4_any_sqrt2_sim_not_voronoi_reptile",
    "E8_any_sqrt2_sim_not_voronoi_reptile",
    "e8_16pt_variance_ge_one",
    "phi8_E8_sharp_excess_mse",
]

def run_single_probe(thm: str, src: str) -> dict:
    probe = alp.build_vacuity_probe(src, thm)
    probe_decls = alp.find_decl_spans(probe)
    span = probe_decls.get(thm) or probe_decls[f"NestedLatticeObstruction.{thm}"]
    end_pos = int(span["end"])
    truncated = probe[:end_pos].rstrip() + "\nend NestedLatticeObstruction\n"
    with tempfile.TemporaryDirectory(dir=TMP_ROOT) as td:
        probe_path = Path(td) / f"vac_v2_{thm}.lean"
        probe_path.write_text(truncated, encoding="utf-8")
        t0 = time.time()
        p = subprocess.run(["lean", str(probe_path)], env=ENV, capture_output=True, text=True)
        dt = time.time() - t0
    out = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
    return {
        "theorem": thm,
        "rc": p.returncode,
        "elapsed": round(dt, 2),
        "first_err": out.splitlines()[0] if out else "",
        "passed_nonvacuous": p.returncode != 0,
    }

def main():
    src = CAND.read_text(encoding="utf-8")
    print("=== 1. Opaque-Conclusion Vacuity Probes (6 New Theorems) ===", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_single_probe, t, src) for t in NEW_THEOREMS]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            status = "PASS (probe failed as expected)" if r["passed_nonvacuous"] else "FAIL (VACUOUS!)"
            print(f"  {r['theorem']:40s} rc={r['rc']} ({r['elapsed']:5.2f}s) -> {status} | {r['first_err'][:90]}", flush=True)

    print("\n=== 2. Explicit Pure-Init Hypothesis-Satisfiability Witnesses (6 New Theorems) ===", flush=True)
    witness_code = src + """
namespace AuditWitnessesV2
open NestedLatticeObstruction

-- 1. Witness hypotheses of zd_dyadic_voronoi_reptile_disjoint are satisfiable (d=2, x=(0,0), r1=r2=false)
theorem witness_zd_disjoint :
    ∃ (x : Vec 2) (r1 r2 : Fin 2 → Bool),
      StrictVoronoiCell (InZ 2) (fun i => x i - (if r1 i then 1 else 0)) ∧
      StrictVoronoiCell (InZ 2) (fun i => x i - (if r2 i then 1 else 0)) := by
  refine ⟨vzero 2, fun _ => false, fun _ => false, ?_, ?_⟩ <;>
  · intro v hv hne
    have hzero : (fun i : Fin 2 => vzero 2 i - (if false then (1 : Rat) else 0)) = vzero 2 := by
      funext i; unfold vzero; simp; grind
    rw [hzero]
    have h0 : normSq (vzero 2) = 0 := by
      unfold normSq dot vzero; rw [sumFin, sumFin, sumFin]; grind
    have hpos : 0 < distSq (vzero 2) v := by
      unfold distSq normSq dot vsub vzero
      have hsq : ∀ i : Fin 2, 0 ≤ (0 - v i) * (0 - v i) := fun i => rat_sq_nonneg (0 - v i)
      have hne_coord : v 0 ≠ 0 ∨ v 1 ≠ 0 := by
        exact Classical.byContradiction (fun h => hne (by
          funext ⟨k, hk⟩
          match k, hk with
          | 0, _ => exact Classical.byContradiction (fun h0 => h (Or.inl h0))
          | 1, _ => exact Classical.byContradiction (fun h1 => h (Or.inr h1))))
      rw [sumFin, sumFin, sumFin]
      simp only [Fin.castSucc, Fin.last]
      rcases hne_coord with h0' | h1'
      · have hp : 0 < (0 - v 0) * (0 - v 0) := by
          by_cases hs : 0 < -v 0
          · have := Rat.mul_pos hs hs; grind
          · have := Rat.mul_pos (show 0 < v 0 by grind) (show 0 < v 0 by grind); grind
        have h1nn := hsq 1; grind
      · have hp : 0 < (0 - v 1) * (0 - v 1) := by
          by_cases hs : 0 < -v 1
          · have := Rat.mul_pos hs hs; grind
          · have := Rat.mul_pos (show 0 < v 1 by grind) (show 0 < v 1 by grind); grind
        have h0nn := hsq 0; grind
    grind

-- 2. Witness hypotheses of d4_4pt_variance_ge_three_fourths
theorem witness_d4_4pt :
    ∃ C : Fin 4 → Vec4, (∀ i, InD4 (C i)) ∧ (∀ i j, i ≠ j → C i ≠ C j) := by
  refine ⟨d4CosetRep, phi4_D4_coset_index_eq_4.1, ?_⟩
  intro i j hij heq
  have h0 : InPhi4D4 (vsub (d4CosetRep i) (d4CosetRep j)) := by
    rw [heq]; refine ⟨vzero 4, ⟨fun _ => 0, fun _ => rfl, by decide⟩, ?_⟩
    funext ⟨k, hk⟩; match k, hk with | 0, _ | 1, _ | 2, _ | 3, _ => simp [phi4, vzero, vsub]; grind
  exact phi4_D4_coset_index_eq_4.2.1 i j hij h0

-- 3. Witness hypotheses of e8_16pt_variance_ge_one & phi8_E8_sharp_excess_mse
theorem witness_e8_16pt :
    ∃ C : Fin 16 → Vec8, (∀ i, InE8 (C i)) ∧ (∀ i j, i ≠ j → C i ≠ C j) := by
  refine ⟨e8CosetRep, phi8_E8_coset_index_eq_16.1, ?_⟩
  intro i j hij heq
  have h0 : InPhi8E8 (vsub (e8CosetRep i) (e8CosetRep j)) := by
    rw [heq]; refine ⟨vzero 8, Or.inl ⟨fun _ => 0, fun _ => rfl, by decide⟩, ?_⟩
    funext ⟨k, hk⟩
    match k, hk with | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _ => simp [phi8, vzero, vsub]; grind
  exact phi8_E8_coset_index_eq_16.2.1 i j hij h0

-- 4. Witness hypotheses of D4_any_sqrt2_sim_not_voronoi_reptile (instantiated at phi4, phi4Inv)
theorem witness_D4_any_sqrt2 :
    (∀ x y, phi4 (vsub x y) = vsub (phi4 x) (phi4 y)) ∧
    (∀ x y, dot (phi4 x) (phi4 y) = 2 * dot x y) ∧
    (∀ x, phi4 (phi4Inv x) = x) ∧
    (∀ x, InD4 x → InD4 (phi4 x)) :=
  ⟨phi4_sub, phi4_dot, phi4_left_inv, phi4_preserves_D4⟩

-- 5. Witness hypotheses of E8_any_sqrt2_sim_not_voronoi_reptile (instantiated at phi8, phi8Inv)
theorem witness_E8_any_sqrt2 :
    (∀ x y, phi8 (vsub x y) = vsub (phi8 x) (phi8 y)) ∧
    (∀ x y, dot (phi8 x) (phi8 y) = 2 * dot x y) ∧
    (∀ x, phi8 (phi8Inv x) = x) ∧
    (∀ x, InE8 x → InE8 (phi8 x)) :=
  ⟨phi8_sub, phi8_dot, phi8_left_inv, phi8_preserves_E8⟩

end AuditWitnessesV2
"""
    with tempfile.TemporaryDirectory(dir=TMP_ROOT) as td:
        wpath = Path(td) / "check_witnesses_v2.lean"
        wpath.write_text(witness_code, encoding="utf-8")
        t0 = time.time()
        p = subprocess.run(["lean", str(wpath)], env=ENV, capture_output=True, text=True)
        dt = time.time() - t0
    print(f"  Witness file rc={p.returncode} in {dt:.2f}s", flush=True)
    if p.returncode != 0:
        print("  WITNESS ERROR:\n", (p.stdout + "\n" + p.stderr)[:2500])
    else:
        print("  ALL NEW HYPOTHESIS-SATISFIABILITY WITNESSES COMPILED CLEANLY!", flush=True)

    all_ok = all(r["passed_nonvacuous"] for r in results) and p.returncode == 0
    sys.exit(0 if all_ok else 1)

if __name__ == "__main__":
    main()
