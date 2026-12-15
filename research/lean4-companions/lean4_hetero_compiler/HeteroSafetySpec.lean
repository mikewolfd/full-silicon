import HeteroSafetyDefs

/-!
# HeteroSafetySpec
Frozen challenge signatures for `fs-yyqg` Cluster A:
  1. `slq_ear_tv_pinsker_fisher_rao_rtaq_chain`
  2. `anti_lobotomy_anchor_weight_alpha_star_and_negctrl`
  3. `domain_divergence_gm_phase_boundary`

Matches `HeteroSafetyProofs.lean` declaration-for-declaration up to `:=`.
-/

open scoped BigOperators

namespace HeteroCompiler.Safety

/-- **Theorem A1 (`SLQ` `EAR`–`TV`–Pinsker–Fisher–Rao–`RTAQ` Termination Survival Chain):**
    For any discrete distributions `P, Q` on `Fin V` with `P ≪ Q` (`P v = 0 ∨ 0 < Q v`),
    any token subset `T` (such as `</think>`), and any `c_H, E_F` obeying Paper #2's
    singularity-free Fisher–Rao chord bound (`klDiv P Q ≤ c_H * E_F`):
      (i) exact optimal-coupling identity `exactEAR P Q = 1 - dTV P Q`;
      (ii) exact subset-mass Lipschitz bound `|subsetMass P T - subsetMass Q T| ≤ dTV P Q`;
      (iii) proved discrete Pinsker inequality `dTV P Q ^ 2 ≤ klDiv P Q / 2`;
      (iv) termination survival `subsetMass P T - (1 - exactEAR P Q) ≤ subsetMass Q T`;
      (v) chained Fisher–Rao bound `1 - exactEAR P Q ≤ √(c_H * E_F / 2)` and
          `subsetMass P T - √(c_H * E_F / 2) ≤ subsetMass Q T`. -/
theorem slq_ear_tv_pinsker_fisher_rao_rtaq_chain {V : ℕ}
    (P Q : Fin V → ℝ) (hP : IsProbDist P) (hQ : IsProbDist Q)
    (hAC : ∀ v : Fin V, P v = 0 ∨ 0 < Q v)
    (T : Finset (Fin V))
    (c_H E_F : ℝ)
    (hFR : klDiv P Q ≤ c_H * E_F) :
    exactEAR P Q = 1 - dTV P Q ∧
    |subsetMass P T - subsetMass Q T| ≤ dTV P Q ∧
    dTV P Q ^ 2 ≤ klDiv P Q / 2 ∧
    subsetMass P T - (1 - exactEAR P Q) ≤ subsetMass Q T ∧
    1 - exactEAR P Q ≤ Real.sqrt (c_H * E_F / 2) ∧
    subsetMass P T - Real.sqrt (c_H * E_F / 2) ≤ subsetMass Q T := by sorry

/-- **Theorem A2 (`DRQ` Anti-Lobotomy Anchor Law `α*` & `α = 0` Nullspace Lobotomy Control):**
    For mixed calibration loss `E_cal = (1 - α) E_dom + α E_gen` (`α ∈ (0, 1]`, `E_dom, E_gen ≥ 0`)
    and `DRQ` worst-case OOD activation shift `0 ≤ E_ood ≤ κ_shift * E_gen`:
      (i) `E_ood ≤ (κ_shift / α) * E_cal`;
      (ii) whenever `alphaStar c_H κ_shift E_cal ε_OOD ≤ α`, we obtain
           `√(c_H * E_ood / 2) ≤ ε_OOD` (certifying both `EAR ≥ 1 - ε_OOD` and
           `</think>` termination `Q(T) ≥ P(T) - ε_OOD`);
      (iii) operating-point evaluation at `c_H = 1, κ_shift = 2, E_cal = 1/2000, ε_OOD = 1/20`
            gives exact `alphaStar = 1/5` (`20%` general anchor, matching `fs-u0nb`'s `15–25%`);
      (iv) **Negative Control (`α = 0` Lobotomy):** for every target `M : ℝ`, there exist
           `e_dom, e_gen ≥ 0` giving `E_cal(α = 0) = 0` while `M < e_gen` (unbounded OOD bound). -/
theorem anti_lobotomy_anchor_weight_alpha_star_and_negctrl
    (α E_dom E_gen E_ood c_H kappa_shift eps_OOD : ℝ)
    (hα0 : 0 < α) (hα1 : α ≤ 1)
    (hdom : 0 ≤ E_dom) (hgen : 0 ≤ E_gen)
    (h_ood_nn : 0 ≤ E_ood)
    (hood : E_ood ≤ kappa_shift * E_gen)
    (hcH : 0 < c_H) (hkap : 0 < kappa_shift) (heps : 0 < eps_OOD) :
    let E_cal := (1 - α) * E_dom + α * E_gen
    E_ood ≤ (kappa_shift / α) * E_cal ∧
    (alphaStar c_H kappa_shift E_cal eps_OOD ≤ α →
      Real.sqrt (c_H * E_ood / 2) ≤ eps_OOD) ∧
    alphaStar 1 2 (1 / 2000) (1 / 20) = (1 / 5 : ℝ) ∧
    (∀ M : ℝ, ∃ e_dom e_gen : ℝ,
      0 ≤ e_dom ∧ 0 ≤ e_gen ∧ (1 - (0 : ℝ)) * e_dom + (0 : ℝ) * e_gen = 0 ∧ M < e_gen) := by sorry

/-- **Theorem A3 (Domain-Divergence Geometric-Mean Phase Boundary & Exact 2-Domain Threshold):**
    For `L ≥ 1` layers, `M ≥ 1` domains, and strictly positive sensitivity profiles
    `s : Fin M → Fin L → ℝ`:
      (i) **Exact Unconstrained KKT Waterfilling Lower Bound & Attainment:** for every `w > 0`
          and `B : ℝ`, `waterfillMin w B ≤ rdDistortion w R` for all `R : Fin L → ℝ` (`∑ R = B`), attained;
      (ii) **Universal-vs-Specialized Concavity Inequality:**
           `(1/M) ∑_m waterfillMin (s m) B ≤ waterfillMin (avgDomainSens s) B`, with exact
           equality (`0` specialization gain!) whenever domains are proportional (`s m l = c m * s0 l`);
      (iii) **Exact 2-Domain Symmetric Phase Boundary (`s_sym m l = if m = l then 1+η else 1-η`):**
            for `0 ≤ η < 1` and gain target `δ > 0`, the exact universal-to-specialized waterfill
            distortion ratio equals `1 / √(1 - η²)`, and exceeds `1 + δ` iff
            `1 - 1 / (1 + δ)² < η²` (at `δ = 1/20`, `η = 3/10` fails while `η = 31/100` clears). -/
theorem domain_divergence_gm_phase_boundary
    {M L : ℕ} (hM : 1 ≤ M) (hL : 1 ≤ L)
    (s : Fin M → Fin L → ℝ) (hs : ∀ m l, 0 < s m l)
    (B : ℝ) :
    (∀ (w : Fin L → ℝ), (∀ l, 0 < w l) →
      (∀ R : Fin L → ℝ, (∑ l : Fin L, R l = B) → waterfillMin w B ≤ rdDistortion w R) ∧
      (∃ R_opt : Fin L → ℝ, (∑ l : Fin L, R_opt l = B) ∧ rdDistortion w R_opt = waterfillMin w B)) ∧
    ((1 / (M : ℝ)) * ∑ m : Fin M, waterfillMin (s m) B ≤
      waterfillMin (avgDomainSens s) B) ∧
    (∀ (c : Fin M → ℝ) (s0 : Fin L → ℝ),
      (∀ m, 0 < c m) → (∀ l, 0 < s0 l) →
      (∀ m l, s m l = c m * s0 l) →
      (1 / (M : ℝ)) * ∑ m : Fin M, waterfillMin (s m) B =
        waterfillMin (avgDomainSens s) B) ∧
    (∀ (η δ : ℝ), 0 ≤ η → η < 1 → 0 < δ →
      let s_sym : Fin 2 → Fin 2 → ℝ := fun m l => if m = l then 1 + η else 1 - η
      waterfillMin (avgDomainSens s_sym) B / ((1 / 2 : ℝ) * ∑ m : Fin 2, waterfillMin (s_sym m) B) =
        1 / Real.sqrt (1 - η ^ 2) ∧
      (1 + δ < waterfillMin (avgDomainSens s_sym) B /
          ((1 / 2 : ℝ) * ∑ m : Fin 2, waterfillMin (s_sym m) B) ↔
        1 - 1 / (1 + δ) ^ 2 < η ^ 2)) ∧
    (¬ (1 - 1 / (1 + (1 / 20 : ℝ)) ^ 2 < (3 / 10 : ℝ) ^ 2) ∧
      (1 - 1 / (1 + (1 / 20 : ℝ)) ^ 2 < (31 / 100 : ℝ) ^ 2)) := by sorry

end HeteroCompiler.Safety
