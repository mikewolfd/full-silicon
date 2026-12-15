/-
  D4LiuMinkowski.lean
  ===================
  Complete pure-kernel Lean 4.36 proof of the Minkowski lower Voronoi facet bound
  `2 * d ≤ voronoiFacetCount B` (closing the open lower half of
  `minkowski_voronoi_facet_bound` in `D4LiuSpec.lean`) together with the finite
  facet-halfspace characterization `voronoiCell_eq_iInter_relevant` needed for
  Tianle Liu's Theorem B.

  ZERO `sorry`, ZERO `admit`, ZERO `native_decide`, ZERO custom axioms.
-/

import D4LiuDefs
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.InnerProductSpace.Projection.Submodule
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.Data.Set.Finite.Lattice

open scoped BigOperators Matrix RealInnerProductSpace
open Set

/-! ### 1. Basic Lattice & Halfspace Algebra -/

lemma norm_le_norm_sub_iff_inner_le {d : ℕ} (x v : EuclideanSpace ℝ (Fin d)) :
    ‖x‖ ≤ ‖x - v‖ ↔ 2 * ⟪x, v⟫ ≤ ‖v‖ ^ 2 := by
  have hsq : ‖x‖ ≤ ‖x - v‖ ↔ ‖x‖ ^ 2 ≤ ‖x - v‖ ^ 2 := by
    constructor
    · intro h; nlinarith [norm_nonneg x, norm_nonneg (x - v)]
    · intro h; nlinarith [norm_nonneg x, norm_nonneg (x - v)]
  rw [hsq, norm_sub_sq_real]
  constructor <;> intro h <;> linarith

lemma norm_lt_norm_sub_iff_inner_lt {d : ℕ} (x v : EuclideanSpace ℝ (Fin d)) :
    ‖x‖ < ‖x - v‖ ↔ 2 * ⟪x, v⟫ < ‖v‖ ^ 2 := by
  have hsq : ‖x‖ < ‖x - v‖ ↔ ‖x‖ ^ 2 < ‖x - v‖ ^ 2 := by
    constructor
    · intro h; nlinarith [norm_nonneg x, norm_nonneg (x - v)]
    · intro h; nlinarith [norm_nonneg x, norm_nonneg (x - v)]
  rw [hsq, norm_sub_sq_real]
  constructor <;> intro h <;> linarith

lemma norm_eq_norm_sub_iff_inner_eq {d : ℕ} (x v : EuclideanSpace ℝ (Fin d)) :
    ‖x‖ = ‖x - v‖ ↔ 2 * ⟪x, v⟫ = ‖v‖ ^ 2 := by
  have hsq : ‖x‖ = ‖x - v‖ ↔ ‖x‖ ^ 2 = ‖x - v‖ ^ 2 := by
    constructor
    · intro h; rw [h]
    · intro h; nlinarith [norm_nonneg x, norm_nonneg (x - v)]
  rw [hsq, norm_sub_sq_real]
  constructor <;> intro h <;> linarith

lemma zero_mem_latticePoints {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) :
    (0 : EuclideanSpace ℝ (Fin d)) ∈ latticePoints B := by
  refine ⟨fun _ => 0, fun i => ?_⟩
  simp

lemma neg_mem_latticePoints {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ)
    {v : EuclideanSpace ℝ (Fin d)} (hv : v ∈ latticePoints B) :
    -v ∈ latticePoints B := by
  rcases hv with ⟨z, hz⟩
  refine ⟨fun j => -z j, fun i => ?_⟩
  change -(v i) = _
  rw [hz i]
  simp [Finset.sum_neg_distrib]

lemma add_mem_latticePoints {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ)
    {v w : EuclideanSpace ℝ (Fin d)}
    (hv : v ∈ latticePoints B) (hw : w ∈ latticePoints B) :
    v + w ∈ latticePoints B := by
  rcases hv with ⟨z₁, hz₁⟩
  rcases hw with ⟨z₂, hz₂⟩
  refine ⟨fun j => z₁ j + z₂ j, fun i => ?_⟩
  change v i + w i = _
  rw [hz₁ i, hz₂ i]
  simp [mul_add, Finset.sum_add_distrib]

lemma sub_mem_latticePoints {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ)
    {v w : EuclideanSpace ℝ (Fin d)}
    (hv : v ∈ latticePoints B) (hw : w ∈ latticePoints B) :
    v - w ∈ latticePoints B := by
  rw [sub_eq_add_neg]
  exact add_mem_latticePoints B hv (neg_mem_latticePoints B hw)

lemma isVoronoiRelevant_neg {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ)
    {v : EuclideanSpace ℝ (Fin d)} (hv : IsVoronoiRelevant B v) :
    IsVoronoiRelevant B (-v) := by
  rcases hv with ⟨hL, hne, x, hxeq, hxstrict⟩
  refine ⟨neg_mem_latticePoints B hL, neg_ne_zero.mpr hne, -x, ?_, ?_⟩
  · calc ‖-x‖ = ‖x‖ := norm_neg x
      _ = ‖x - v‖ := hxeq
      _ = ‖-(x - v)‖ := (norm_neg _).symm
      _ = ‖-x - -v‖ := by congr 1; abel
  · intro w hw hw0 hwnv
    have hmwL : -w ∈ latticePoints B := neg_mem_latticePoints B hw
    have hmw0 : -w ≠ 0 := neg_ne_zero.mpr hw0
    have hmwv : -w ≠ v := by
      intro h
      apply hwnv
      calc w = -(-w) := (neg_neg w).symm
        _ = -v := by rw [h]
    have hlt := hxstrict (-w) hmwL hmw0 hmwv
    calc ‖-x‖ = ‖x‖ := norm_neg x
      _ < ‖x - -w‖ := hlt
      _ = ‖-(x - -w)‖ := (norm_neg _).symm
      _ = ‖-x - w‖ := by congr 1; abel

/-! ### 2. Covering Radius, Boundedness, and Finite Lattice Shells -/

lemma lattice_covering_radius {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    ∃ R : ℝ, 0 < R ∧ ∀ y : EuclideanSpace ℝ (Fin d), ∃ w ∈ latticePoints B, ‖y - w‖ ≤ R := by
  have hu : IsUnit B.det := isUnit_iff_ne_zero.mpr hdet
  let M : ℝ := Real.sqrt (∑ i : Fin d, (∑ j : Fin d, |B i j|) ^ 2)
  refine ⟨M + 1, by positivity, fun y => ?_⟩
  let c : Fin d → ℝ := B⁻¹.mulVec (fun i => y i)
  let z : Fin d → ℤ := fun j => ⌊c j⌋
  let w : EuclideanSpace ℝ (Fin d) :=
    (EuclideanSpace.equiv (Fin d) ℝ).symm (fun i => ∑ j : Fin d, B i j * (z j : ℝ))
  have hwL : w ∈ latticePoints B := ⟨z, fun i => rfl⟩
  refine ⟨w, hwL, ?_⟩
  have hBc : ∀ i : Fin d, ∑ j : Fin d, B i j * c j = y i := by
    intro i
    have hmul : B.mulVec c = fun k => y k := by
      simp only [c, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv B hu, Matrix.one_mulVec]
    simpa [Matrix.mulVec, dotProduct] using congrFun hmul i
  have hcoord : ∀ i : Fin d, |(y - w) i| ≤ ∑ j : Fin d, |B i j| := by
    intro i
    have hdiff : (y - w) i = ∑ j : Fin d, B i j * (c j - (z j : ℝ)) := by
      change y i - ∑ j : Fin d, B i j * (z j : ℝ) = _
      rw [← hBc i, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    rw [hdiff]
    calc |∑ j : Fin d, B i j * (c j - (z j : ℝ))|
        ≤ ∑ j : Fin d, |B i j * (c j - (z j : ℝ))| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j : Fin d, |B i j| * |c j - (z j : ℝ)| := by
          refine Finset.sum_congr rfl fun j _ => abs_mul _ _
      _ ≤ ∑ j : Fin d, |B i j| * 1 := by
          refine Finset.sum_le_sum fun j _ => ?_
          have hlo : (0 : ℝ) ≤ c j - (z j : ℝ) := sub_nonneg.mpr (Int.floor_le (c j))
          have hhi : c j - (z j : ℝ) ≤ 1 := by
            have := Int.lt_floor_add_one (c j)
            linarith
          have habs : |c j - (z j : ℝ)| ≤ 1 := by
            rw [abs_of_nonneg hlo]; exact hhi
          exact mul_le_mul_of_nonneg_left habs (abs_nonneg _)
      _ = ∑ j : Fin d, |B i j| := by simp
  have hsq : ‖y - w‖ ^ 2 ≤ M ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, Real.sq_sqrt (Finset.sum_nonneg fun i _ => sq_nonneg _)]
    refine Finset.sum_le_sum fun i _ => ?_
    have h1 := hcoord i
    have h2 : 0 ≤ ∑ j : Fin d, |B i j| := Finset.sum_nonneg fun j _ => abs_nonneg _
    have h3 : ((y - w) i) ^ 2 = |(y - w) i| ^ 2 := (sq_abs _).symm
    rw [Real.norm_eq_abs]
    nlinarith [abs_nonneg ((y - w) i)]
  have hleM : ‖y - w‖ ≤ M := by
    have hM0 : 0 ≤ M := Real.sqrt_nonneg _
    nlinarith [norm_nonneg (y - w)]
  linarith

lemma voronoiCell_norm_le {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) {R : ℝ}
    (hcov : ∀ y : EuclideanSpace ℝ (Fin d), ∃ w ∈ latticePoints B, ‖y - w‖ ≤ R)
    {x : EuclideanSpace ℝ (Fin d)} (hx : x ∈ voronoiCell B) :
    ‖x‖ ≤ R := by
  obtain ⟨w, hwL, hdist⟩ := hcov x
  exact (hx w hwL).trans hdist

lemma latticePoints_inter_ball_finite {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ)
    (hdet : B.det ≠ 0) (M : ℝ) :
    { w : EuclideanSpace ℝ (Fin d) | w ∈ latticePoints B ∧ ‖w‖ ≤ M }.Finite := by
  have hu : IsUnit B.det := isUnit_iff_ne_zero.mpr hdet
  let K : ℝ := (∑ j : Fin d, ∑ i : Fin d, |B⁻¹ j i|) * max M 0
  let Zbox : Set (Fin d → ℤ) := Set.univ.pi (fun _ => Set.Icc (⌈-K⌉ : ℤ) (⌊K⌋ : ℤ))
  have hZfin : Zbox.Finite := Set.Finite.pi (fun _ => Set.finite_Icc _ _)
  let f : (Fin d → ℤ) → EuclideanSpace ℝ (Fin d) := fun z =>
    (EuclideanSpace.equiv (Fin d) ℝ).symm (fun i => ∑ j : Fin d, B i j * (z j : ℝ))
  refine (hZfin.image f).subset ?_
  intro w ⟨⟨z, hz⟩, hnorm⟩
  refine ⟨z, ?_, ?_⟩
  · intro j _
    have hBinv : ∀ k : Fin d, (z k : ℝ) = ∑ i : Fin d, B⁻¹ k i * w i := by
      have hmul : B.mulVec (fun r => (z r : ℝ)) = fun i => w i := by
        ext i; simpa [Matrix.mulVec, dotProduct] using (hz i).symm
      have hinv := congrArg (B⁻¹).mulVec hmul
      rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul B hu, Matrix.one_mulVec] at hinv
      intro k
      simpa [Matrix.mulVec, dotProduct] using congrFun hinv k
    have habs_z : |(z j : ℝ)| ≤ K := by
      rw [hBinv j]
      have hM0 : 0 ≤ max M 0 := le_max_right M 0
      calc |∑ i : Fin d, B⁻¹ j i * w i|
          ≤ ∑ i : Fin d, |B⁻¹ j i * w i| := Finset.abs_sum_le_sum_abs _ _
        _ = ∑ i : Fin d, |B⁻¹ j i| * |w i| := by
            refine Finset.sum_congr rfl fun i _ => abs_mul _ _
        _ ≤ ∑ i : Fin d, |B⁻¹ j i| * max M 0 := by
            refine Finset.sum_le_sum fun i _ => ?_
            have hwi : |w i| ≤ max M 0 := by
              have h1 : |w i| ≤ ‖w‖ := by
                simpa [Real.norm_eq_abs] using PiLp.norm_apply_le w i
              exact h1.trans (hnorm.trans (le_max_left M 0))
            exact mul_le_mul_of_nonneg_left hwi (abs_nonneg _)
        _ = (∑ i : Fin d, |B⁻¹ j i|) * max M 0 := (Finset.sum_mul _ _ _).symm
        _ ≤ K := by
            refine mul_le_mul_of_nonneg_right ?_ hM0
            exact Finset.single_le_sum (f := fun k => ∑ i : Fin d, |B⁻¹ k i|)
              (fun k _ => Finset.sum_nonneg fun i _ => abs_nonneg _) (Finset.mem_univ j)
    have hbounds := abs_le.mp habs_z
    exact ⟨Int.ceil_le.mpr hbounds.1, Int.le_floor.mpr hbounds.2⟩
  · ext i
    exact (hz i).symm

lemma voronoiRelevant_subset_ball {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) {R : ℝ}
    (hcov : ∀ y : EuclideanSpace ℝ (Fin d), ∃ w ∈ latticePoints B, ‖y - w‖ ≤ R) :
    { v : EuclideanSpace ℝ (Fin d) | IsVoronoiRelevant B v } ⊆
      { w : EuclideanSpace ℝ (Fin d) | w ∈ latticePoints B ∧ ‖w‖ ≤ 2 * R } := by
  intro v ⟨hL, _, x, hxeq, hxstrict⟩
  have hxV : x ∈ voronoiCell B := by
    intro w hw
    by_cases hw0 : w = 0
    · simp [hw0]
    · by_cases hwv : w = v
      · rw [hwv]; exact le_of_eq hxeq
      · exact le_of_lt (hxstrict w hw hw0 hwv)
  have hxR : ‖x‖ ≤ R := voronoiCell_norm_le B hcov hxV
  refine ⟨hL, ?_⟩
  calc ‖v‖ = ‖x - (x - v)‖ := by abel_nf
    _ ≤ ‖x‖ + ‖x - v‖ := norm_sub_le x (x - v)
    _ = ‖x‖ + ‖x‖ := by rw [← hxeq]
    _ ≤ 2 * R := by linarith

lemma voronoiRelevant_finite {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    { v : EuclideanSpace ℝ (Fin d) | IsVoronoiRelevant B v }.Finite := by
  obtain ⟨R, _, hcov⟩ := lattice_covering_radius B hdet
  exact (latticePoints_inter_ball_finite B hdet (2 * R)).subset
    (voronoiRelevant_subset_ball B hcov)

/-! ### 3. Finite Halfspace Representation & Minimal Facet Reduction -/

lemma voronoiCell_eq_iInter_ball {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) {R : ℝ}
    (hR : 0 < R)
    (hcov : ∀ y : EuclideanSpace ℝ (Fin d), ∃ w ∈ latticePoints B, ‖y - w‖ ≤ R) :
    voronoiCell B =
      ⋂ w ∈ ({ w : EuclideanSpace ℝ (Fin d) | w ∈ latticePoints B ∧ w ≠ 0 ∧ ‖w‖ ≤ 2 * R + 1 }),
        { x | ‖x‖ ≤ ‖x - w‖ } := by
  ext x
  simp only [voronoiCell, Set.mem_setOf_eq, Set.mem_iInter]
  constructor
  · intro hx w hw
    exact hx w hw.1
  · intro hx
    -- Step 1: Show `‖x‖ ≤ R + 1 / 4` by radially scaling down any large `x`.
    have hx_bound : ‖x‖ ≤ R + 1 / 4 := by
      by_contra hgt
      push_neg at hgt
      have hxpos : 0 < ‖x‖ := by linarith
      let t : ℝ := (R + 1 / 4) / ‖x‖
      have ht0 : 0 < t := div_pos (by linarith) hxpos
      have ht1 : t < 1 := (div_lt_one hxpos).mpr hgt
      let y : EuclideanSpace ℝ (Fin d) := t • x
      have hy_norm : ‖y‖ = R + 1 / 4 := by
        rw [norm_smul, Real.norm_of_nonneg ht0.le]
        dsimp only [t]
        field_simp [hxpos.ne']
      obtain ⟨w, hwL, hdist⟩ := hcov y
      have hw0 : w ≠ 0 := by
        intro h0
        rw [h0, sub_zero, hy_norm] at hdist
        linarith
      have hwnorm : ‖w‖ ≤ 2 * R + 1 := by
        calc ‖w‖ = ‖y - (y - w)‖ := by abel_nf
          _ ≤ ‖y‖ + ‖y - w‖ := norm_sub_le y (y - w)
          _ ≤ (R + 1 / 4) + R := by rw [hy_norm]; linarith
          _ ≤ 2 * R + 1 := by linarith
      have hxw : 2 * ⟪x, w⟫ ≤ ‖w‖ ^ 2 :=
        (norm_le_norm_sub_iff_inner_le x w).mp (hx w ⟨hwL, hw0, hwnorm⟩)
      have hyw : 2 * ⟪y, w⟫ ≤ ‖w‖ ^ 2 := by
        have h1 : 2 * ⟪y, w⟫ = t * (2 * ⟪x, w⟫) := by
          simp only [y, real_inner_smul_left]; ring
        rw [h1]
        calc t * (2 * ⟪x, w⟫) ≤ t * ‖w‖ ^ 2 := mul_le_mul_of_nonneg_left hxw ht0.le
          _ ≤ 1 * ‖w‖ ^ 2 := mul_le_mul_of_nonneg_right ht1.le (sq_nonneg _)
          _ = ‖w‖ ^ 2 := one_mul _
      have hy_le : ‖y‖ ≤ ‖y - w‖ := (norm_le_norm_sub_iff_inner_le y w).mpr hyw
      linarith
    -- Step 2: Every lattice point strictly closer to `x` than `0` must lie in the ball `2R + 1`.
    intro w hwL
    by_contra hlt
    push_neg at hlt
    have hw0 : w ≠ 0 := by
      intro h0; rw [h0, sub_zero] at hlt; exact lt_irrefl _ hlt
    have hwnorm : ‖w‖ ≤ 2 * R + 1 := by
      calc ‖w‖ = ‖x - (x - w)‖ := by abel_nf
        _ ≤ ‖x‖ + ‖x - w‖ := norm_sub_le x (x - w)
        _ ≤ ‖x‖ + ‖x‖ := by linarith
        _ ≤ 2 * (R + 1 / 4) := by linarith
        _ ≤ 2 * R + 1 := by linarith
    exact not_le_of_gt hlt (hx w ⟨hwL, hw0, hwnorm⟩)

private lemma exists_orth_avoiding_finset {d : ℕ} (v : EuclideanSpace ℝ (Fin d))
    (A : Finset (EuclideanSpace ℝ (Fin d)))
    (hA : ∀ a ∈ A, ⟪a, v⟫ = 0 ∧ a ≠ 0) :
    ∃ u : EuclideanSpace ℝ (Fin d), ⟪u, v⟫ = 0 ∧ ∀ a ∈ A, ⟪u, a⟫ ≠ 0 := by
  classical
  induction A using Finset.induction_on with
  | empty =>
    exact ⟨0, inner_zero_left v, fun _ h => absurd h (Finset.notMem_empty _)⟩
  | @insert a s has ih =>
    have hs : ∀ b ∈ s, ⟪b, v⟫ = 0 ∧ b ≠ 0 := fun b hb => hA b (Finset.mem_insert_of_mem hb)
    obtain ⟨hav, ha0⟩ := hA a (Finset.mem_insert_self a s)
    obtain ⟨u, huv, hu_avoid⟩ := ih hs
    -- For each `b ∈ insert a s`, the set of `t : ℝ` where `⟪u + t • a, b⟫ = 0` is finite.
    let bad : EuclideanSpace ℝ (Fin d) → Set ℝ := fun b => { t : ℝ | ⟪u + t • a, b⟫ = 0 }
    have hbad_fin : ∀ b ∈ insert a s, (bad b).Finite := by
      intro b hb
      rcases Finset.mem_insert.mp hb with hba | hbs
      · subst hba
        have han2 : ‖b‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr ha0)
        refine (Set.finite_singleton (-⟪u, b⟫ / ‖b‖ ^ 2)).subset ?_
        intro t ht
        simp only [bad, Set.mem_ofPred_eq, inner_add_left, real_inner_smul_left,
          real_inner_self_eq_norm_sq] at ht
        simp only [Set.mem_singleton_iff]
        field_simp [han2]
        linarith
      · by_cases hab : ⟪a, b⟫ = 0
        · have hempty : bad b = ∅ := by
            ext t
            simp only [bad, Set.mem_setOf_eq, inner_add_left, real_inner_smul_left, hab, mul_zero,
              add_zero, Set.mem_empty_iff_false, iff_false]
            exact hu_avoid b hbs
          rw [hempty]
          exact Set.finite_empty
        · refine (Set.finite_singleton (-⟪u, b⟫ / ⟪a, b⟫)).subset ?_
          intro t ht
          simp only [bad, Set.mem_setOf_eq, inner_add_left, real_inner_smul_left] at ht
          simp only [Set.mem_singleton_iff]
          field_simp [hab]
          linarith
    have hunion_fin : (⋃ b ∈ insert a s, bad b).Finite :=
      (insert a s).finite_toSet.biUnion hbad_fin
    obtain ⟨t, ht⟩ := (Set.infinite_univ.diff hunion_fin).nonempty
    refine ⟨u + t • a, ?_, ?_⟩
    · rw [inner_add_left, real_inner_smul_left, huv, hav, mul_zero, add_zero]
    · intro b hb heq
      apply ht.2
      exact Set.mem_biUnion hb heq

/-- Every full-rank lattice Voronoi cell equals the intersection of the closed halfspaces
defined by its Voronoi-relevant vectors (`IsVoronoiRelevant B`). -/
theorem voronoiCell_eq_iInter_relevant {d : ℕ} (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    voronoiCell B = ⋂ v ∈ { v | IsVoronoiRelevant B v }, { x | ‖x‖ ≤ ‖x - v‖ } := by
  classical
  obtain ⟨R, hR, hcov⟩ := lattice_covering_radius B hdet
  let Fset : Set (EuclideanSpace ℝ (Fin d)) :=
    { w | w ∈ latticePoints B ∧ w ≠ 0 ∧ ‖w‖ ≤ 2 * R + 1 }
  have hFfin : Fset.Finite :=
    (latticePoints_inter_ball_finite B hdet (2 * R + 1)).subset (fun w hw => ⟨hw.1, hw.2.2⟩)
  let F : Finset (EuclideanSpace ℝ (Fin d)) := hFfin.toFinset
  have hFmem : ∀ w, w ∈ F ↔ w ∈ latticePoints B ∧ w ≠ 0 ∧ ‖w‖ ≤ 2 * R + 1 := fun w =>
    Set.Finite.mem_toFinset hFfin
  have hVF : voronoiCell B = ⋂ w ∈ F, { x | ‖x‖ ≤ ‖x - w‖ } := by
    rw [voronoiCell_eq_iInter_ball B hR hcov]
    ext x
    simp only [Set.mem_iInter, Set.mem_ofPred_eq, hFmem]
  -- Pick a cardinality-minimal subset `Fmin ⊆ F` whose halfspace intersection equals `voronoiCell B`.
  let valid : Finset (Finset (EuclideanSpace ℝ (Fin d))) :=
    F.powerset.filter (fun T => voronoiCell B = ⋂ w ∈ T, { x | ‖x‖ ≤ ‖x - w‖ })
  have hFvalid : F ∈ valid := by
    simp only [valid, Finset.mem_filter, Finset.mem_powerset]
    exact ⟨Finset.Subset.refl F, hVF⟩
  obtain ⟨Fmin, hFmin_mem, hFmin_min⟩ :=
    Finset.exists_min_image valid Finset.card ⟨F, hFvalid⟩
  have hFmin_sub : Fmin ⊆ F := Finset.mem_powerset.mp (Finset.mem_filter.mp hFmin_mem).1
  have hVFmin : voronoiCell B = ⋂ w ∈ Fmin, { x | ‖x‖ ≤ ‖x - w‖ } :=
    (Finset.mem_filter.mp hFmin_mem).2
  -- Prove that every `v ∈ Fmin` is Voronoi-relevant.
  have hFmin_rel : ∀ v ∈ Fmin, IsVoronoiRelevant B v := by
    intro v hv_min
    have hvF : v ∈ F := hFmin_sub hv_min
    obtain ⟨hvL, hv0, _⟩ := (hFmem v).mp hvF
    have hv_norm_pos : 0 < ‖v‖ := norm_pos_iff.mpr hv0
    have hv_sq_pos : 0 < ‖v‖ ^ 2 := sq_pos_of_pos hv_norm_pos
    -- Strict minimality: `Fmin.erase v` strictly enlarges the intersection beyond `voronoiCell B`.
    have hnot_eq : voronoiCell B ≠ ⋂ w ∈ Fmin.erase v, { x | ‖x‖ ≤ ‖x - w‖ } := by
      intro heq
      have her_valid : Fmin.erase v ∈ valid := by
        simp only [valid, Finset.mem_filter, Finset.mem_powerset]
        exact ⟨(Finset.erase_subset v Fmin).trans hFmin_sub, heq⟩
      have hcard_le := hFmin_min (Fmin.erase v) her_valid
      have hcard_lt : (Fmin.erase v).card < Fmin.card := Finset.card_erase_lt_of_mem hv_min
      omega
    have hsub : voronoiCell B ⊆ ⋂ w ∈ Fmin.erase v, { x | ‖x‖ ≤ ‖x - w‖ } := by
      rw [hVFmin]
      intro x hx
      simp only [Set.mem_iInter, Set.mem_setOf_eq] at hx ⊢
      intro w hw
      exact hx w (Finset.mem_of_mem_erase hw)
    have hssub : voronoiCell B ⊂ ⋂ w ∈ Fmin.erase v, { x | ‖x‖ ≤ ‖x - w‖ } :=
      lt_of_le_of_ne hsub hnot_eq
    obtain ⟨z, hz_er, hz_notV⟩ := Set.exists_of_ssubset hssub
    have hz_not_v : ¬ (‖z‖ ≤ ‖z - v‖) := by
      intro hzv
      apply hz_notV
      rw [hVFmin]
      simp only [Set.mem_iInter, Set.mem_setOf_eq] at hz_er ⊢
      intro w hw
      by_cases hwv : w = v
      · rw [hwv]; exact hzv
      · exact hz_er w (Finset.mem_erase.mpr ⟨hwv, hw⟩)
    have hzv_gt : ‖v‖ ^ 2 < 2 * ⟪z, v⟫ := by
      have := not_le.mp ((not_congr (norm_le_norm_sub_iff_inner_le z v)).mp hz_not_v)
      exact this
    -- Rescale `z` radially to `x₀ = t₀ • z` lying on the `v`-bisector and strictly inside all others.
    let t₀ : ℝ := ‖v‖ ^ 2 / (2 * ⟪z, v⟫)
    have ht₀_pos : 0 < t₀ := div_pos hv_sq_pos (by linarith)
    have ht₀_lt1 : t₀ < 1 := (div_lt_one (by linarith)).mpr hzv_gt
    let x₀ : EuclideanSpace ℝ (Fin d) := t₀ • z
    have hx₀_v : 2 * ⟪x₀, v⟫ = ‖v‖ ^ 2 := by
      simp only [x₀, real_inner_smul_left]
      have hne : ⟪z, v⟫ ≠ 0 := by linarith
      dsimp only [t₀]
      field_simp [hne]
    have hx₀_er_strict : ∀ w ∈ Fmin.erase v, 2 * ⟪x₀, w⟫ < ‖w‖ ^ 2 := by
      intro w hw
      have hwF : w ∈ F := hFmin_sub (Finset.mem_of_mem_erase hw)
      have hw0 : w ≠ 0 := ((hFmem w).mp hwF).2.1
      have hw_sq_pos : 0 < ‖w‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hw0)
      have hzw : 2 * ⟪z, w⟫ ≤ ‖w‖ ^ 2 := by
        simp only [Set.mem_iInter, Set.mem_setOf_eq] at hz_er
        exact (norm_le_norm_sub_iff_inner_le z w).mp (hz_er w hw)
      have h1 : 2 * ⟪x₀, w⟫ = t₀ * (2 * ⟪z, w⟫) := by
        simp only [x₀, real_inner_smul_left]; ring
      rw [h1]
      calc t₀ * (2 * ⟪z, w⟫) ≤ t₀ * ‖w‖ ^ 2 := mul_le_mul_of_nonneg_left hzw ht₀_pos.le
        _ < 1 * ‖w‖ ^ 2 := mul_lt_mul_of_pos_right ht₀_lt1 hw_sq_pos
        _ = ‖w‖ ^ 2 := one_mul _
    -- Positive slack radius `δ` keeping `x₀ + u` strictly inside every `w ∈ Fmin.erase v`.
    have hδ_exists : ∃ δ : ℝ, 0 < δ ∧
        ∀ w ∈ Fmin.erase v, 2 * δ * ‖w‖ ≤ ‖w‖ ^ 2 - 2 * ⟪x₀, w⟫ := by
      by_cases hne : (Fmin.erase v).Nonempty
      · let gap : EuclideanSpace ℝ (Fin d) → ℝ := fun w => (‖w‖ ^ 2 - 2 * ⟪x₀, w⟫) / (2 * ‖w‖)
        obtain ⟨w₀, hw₀_mem, hw₀_min⟩ := Finset.exists_min_image (Fmin.erase v) gap hne
        have hw₀_pos : 0 < ‖w₀‖ :=
          norm_pos_iff.mpr ((hFmem w₀).mp (hFmin_sub (Finset.mem_of_mem_erase hw₀_mem))).2.1
        have hgap_pos : 0 < gap w₀ :=
          div_pos (sub_pos.mpr (hx₀_er_strict w₀ hw₀_mem)) (by positivity)
        refine ⟨gap w₀, hgap_pos, fun w hw => ?_⟩
        have hw_pos : 0 < ‖w‖ :=
          norm_pos_iff.mpr ((hFmem w).mp (hFmin_sub (Finset.mem_of_mem_erase hw))).2.1
        have hle := hw₀_min w hw
        have h2w : 0 < 2 * ‖w‖ := by positivity
        calc 2 * gap w₀ * ‖w‖ = gap w₀ * (2 * ‖w‖) := by ring
          _ ≤ gap w * (2 * ‖w‖) := mul_le_mul_of_nonneg_right hle h2w.le
          _ = ‖w‖ ^ 2 - 2 * ⟪x₀, w⟫ := div_mul_cancel₀ _ h2w.ne'
      · rw [Finset.not_nonempty_iff_eq_empty] at hne
        exact ⟨1, zero_lt_one, fun w hw => by simp [hne] at hw⟩
    obtain ⟨δ, hδ_pos, hδ_gap⟩ := hδ_exists
    -- Project every `w ∈ F.erase v` orthogonally to `v`, collect nonzero projections, and pick `u₀ ⊥ v`.
    let proj : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) :=
      fun w => w - (⟪w, v⟫ / ‖v‖ ^ 2) • v
    have hproj_orth : ∀ w, ⟪proj w, v⟫ = 0 := by
      intro w
      simp only [proj, inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
      rw [div_mul_cancel₀ _ hv_sq_pos.ne', sub_self]
    let A : Finset (EuclideanSpace ℝ (Fin d)) := ((F.erase v).image proj).filter (· ≠ 0)
    have hA : ∀ a ∈ A, ⟪a, v⟫ = 0 ∧ a ≠ 0 := by
      intro a ha
      obtain ⟨hmem, ha0⟩ := Finset.mem_filter.mp ha
      obtain ⟨w, _, rfl⟩ := Finset.mem_image.mp hmem
      exact ⟨hproj_orth w, ha0⟩
    obtain ⟨u₀, hu₀_v, hu₀_avoid⟩ := exists_orth_avoiding_finset v A hA
    -- Along `t ↦ x₀ + t • u₀`, every `w ∈ F.erase v` hits equality `2⟪x₀ + t•u₀, w⟫ = ‖w‖²` at most once.
    let hit : EuclideanSpace ℝ (Fin d) → Set ℝ :=
      fun w => { t : ℝ | 2 * ⟪x₀ + t • u₀, w⟫ = ‖w‖ ^ 2 }
    have hhit_fin : ∀ w ∈ F.erase v, (hit w).Finite := by
      intro w hw
      have hw_ne_v : w ≠ v := (Finset.mem_erase.mp hw).1
      have hwF : w ∈ F := Finset.mem_of_mem_erase hw
      have hw0 : w ≠ 0 := ((hFmem w).mp hwF).2.1
      by_cases hp0 : proj w = 0
      · -- `w` is collinear with `v`, so `w = c • v` with `c ≠ 0, 1`, hence never hits equality!
        have hw_col : w = (⟪w, v⟫ / ‖v‖ ^ 2) • v := sub_eq_zero.mp hp0
        let c : ℝ := ⟪w, v⟫ / ‖v‖ ^ 2
        have hc0 : c ≠ 0 := by
          intro h; apply hw0; rw [hw_col, show ⟪w, v⟫ / ‖v‖ ^ 2 = c from rfl, h, zero_smul]
        have hc1 : c ≠ 1 := by
          intro h; apply hw_ne_v; rw [hw_col, show ⟪w, v⟫ / ‖v‖ ^ 2 = c from rfl, h, one_smul]
        have hempty : hit w = ∅ := by
          ext t
          simp only [hit, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]
          intro heq
          have hinner : 2 * ⟪x₀ + t • u₀, w⟫ = c * ‖v‖ ^ 2 := by
            rw [hw_col]
            change 2 * ⟪x₀ + t • u₀, c • v⟫ = c * ‖v‖ ^ 2
            rw [real_inner_smul_right, inner_add_left, real_inner_smul_left u₀ v t, hu₀_v, mul_zero,
              add_zero]
            calc 2 * (c * ⟪x₀, v⟫) = c * (2 * ⟪x₀, v⟫) := by ring
              _ = c * ‖v‖ ^ 2 := by rw [hx₀_v]
          have hnormw : ‖w‖ ^ 2 = c ^ 2 * ‖v‖ ^ 2 := by
            rw [hw_col]
            change ‖c • v‖ ^ 2 = c ^ 2 * ‖v‖ ^ 2
            rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
          rw [hinner, hnormw] at heq
          have hfac : c * (c - 1) * ‖v‖ ^ 2 = 0 := by linarith
          rcases mul_eq_zero.mp hfac with hcc | hvz
          · rcases mul_eq_zero.mp hcc with hc_z | hc_one
            · exact hc0 hc_z
            · exact hc1 (sub_eq_zero.mp hc_one)
          · exact hv_sq_pos.ne' hvz
        rw [hempty]
        exact Set.finite_empty
      · -- `proj w ∈ A`, so `⟪u₀, w⟫ = ⟪u₀, proj w⟫ ≠ 0`, yielding at most one root `t`.
        have hpA : proj w ∈ A :=
          Finset.mem_filter.mpr ⟨Finset.mem_image.mpr ⟨w, hw, rfl⟩, hp0⟩
        have hslope_ne : ⟪u₀, w⟫ ≠ 0 := by
          have hproj_eq : ⟪u₀, proj w⟫ = ⟪u₀, w⟫ := by
            simp only [proj, inner_sub_right, real_inner_smul_right, hu₀_v, mul_zero, sub_zero]
          rw [← hproj_eq]
          exact hu₀_avoid (proj w) hpA
        refine (Set.finite_singleton ((‖w‖ ^ 2 - 2 * ⟪x₀, w⟫) / (2 * ⟪u₀, w⟫))).subset ?_
        intro t ht
        simp only [hit, Set.mem_setOf_eq, inner_add_left, real_inner_smul_left] at ht
        simp only [Set.mem_singleton_iff]
        have h2s : 2 * ⟪u₀, w⟫ ≠ 0 := mul_ne_zero two_ne_zero hslope_ne
        field_simp [h2s]
        linarith
    have hbad_fin : (⋃ w ∈ F.erase v, hit w).Finite :=
      (F.erase v).finite_toSet.biUnion hhit_fin
    have heps_pos : 0 < δ / (‖u₀‖ + 1) := div_pos hδ_pos (by positivity)
    obtain ⟨t, ht_Ioo, ht_good⟩ := ((Set.Ioo_infinite heps_pos).diff hbad_fin).nonempty
    let x : EuclideanSpace ℝ (Fin d) := x₀ + t • u₀
    have htu_lt_δ : ‖t • u₀‖ < δ := by
      rw [norm_smul, Real.norm_of_nonneg ht_Ioo.1.le]
      have hdenom : 0 < ‖u₀‖ + 1 := by positivity
      calc t * ‖u₀‖ < (δ / (‖u₀‖ + 1)) * (‖u₀‖ + 1) := by
            have h1 : t * ‖u₀‖ ≤ t * (‖u₀‖ + 1) :=
              mul_le_mul_of_nonneg_left (by linarith) ht_Ioo.1.le
            have h2 : t * (‖u₀‖ + 1) < (δ / (‖u₀‖ + 1)) * (‖u₀‖ + 1) :=
              mul_lt_mul_of_pos_right ht_Ioo.2 hdenom
            linarith
        _ = δ := div_mul_cancel₀ _ hdenom.ne'
    have hx_v_inner : 2 * ⟪x, v⟫ = ‖v‖ ^ 2 := by
      simp only [x, inner_add_left, real_inner_smul_left, hu₀_v, mul_zero, add_zero]
      exact hx₀_v
    have hx_V : x ∈ voronoiCell B := by
      rw [hVFmin]
      simp only [Set.mem_iInter, Set.mem_setOf_eq]
      intro w hw
      by_cases hwv : w = v
      · rw [hwv]; exact (norm_le_norm_sub_iff_inner_le x v).mpr (le_of_eq hx_v_inner)
      · have hw_er : w ∈ Fmin.erase v := Finset.mem_erase.mpr ⟨hwv, hw⟩
        have hw_pos : 0 < ‖w‖ :=
          norm_pos_iff.mpr ((hFmem w).mp (hFmin_sub hw)).2.1
        have hcs : ⟪t • u₀, w⟫ ≤ ‖t • u₀‖ * ‖w‖ := real_inner_le_norm _ _
        have hgap := hδ_gap w hw_er
        have hstrict : 2 * ⟪x, w⟫ < ‖w‖ ^ 2 := by
          have h1 : 2 * ⟪x, w⟫ = 2 * ⟪x₀, w⟫ + 2 * ⟪t • u₀, w⟫ := by
            simp only [x, inner_add_left]; ring
          have h2 : 2 * ‖t • u₀‖ * ‖w‖ < 2 * δ * ‖w‖ := by
            nlinarith [hw_pos]
          linarith
        exact (norm_le_norm_sub_iff_inner_le x w).mpr hstrict.le
    -- Assemble `IsVoronoiRelevant B v` with witness `x`.
    refine ⟨hvL, hv0, x, (norm_eq_norm_sub_iff_inner_eq x v).mpr hx_v_inner, ?_⟩
    intro w hwL hw0 hwv
    by_cases hwnorm : ‖w‖ ≤ 2 * R + 1
    · have hwF_er : w ∈ F.erase v := Finset.mem_erase.mpr ⟨hwv, (hFmem w).mpr ⟨hwL, hw0, hwnorm⟩⟩
      have hle : 2 * ⟪x, w⟫ ≤ ‖w‖ ^ 2 := (norm_le_norm_sub_iff_inner_le x w).mp (hx_V w hwL)
      have hne : 2 * ⟪x, w⟫ ≠ ‖w‖ ^ 2 := fun heq => ht_good (Set.mem_biUnion hwF_er heq)
      exact (norm_lt_norm_sub_iff_inner_lt x w).mpr (lt_of_le_of_ne hle hne)
    · push_neg at hwnorm
      have hxR : ‖x‖ ≤ R := voronoiCell_norm_le B hcov hx_V
      have htri : ‖w‖ - ‖x‖ ≤ ‖x - w‖ := by
        have h1 := norm_sub_le (x - w) x
        have h2 : (x - w) - x = -w := by abel
        rw [h2, norm_neg] at h1
        linarith
      linarith
  -- Conclude `voronoiCell B = ⋂ v ∈ {v | IsVoronoiRelevant B v}, {x | ‖x‖ ≤ ‖x - v‖}`.
  ext x
  simp only [Set.mem_iInter, Set.mem_setOf_eq]
  constructor
  · intro hx v hv
    exact hx v hv.1
  · intro hx
    rw [hVFmin]
    simp only [Set.mem_iInter, Set.mem_setOf_eq]
    intro v hv
    exact hx v (hFmin_rel v hv)

/-! ### 4. Lower Minkowski Facet Bound: `2 * d ≤ voronoiFacetCount B` -/

/-- Lexicographic positivity in `ℝ^d`: the first nonzero coordinate is strictly positive. -/
private def lexPos {d : ℕ} (v : EuclideanSpace ℝ (Fin d)) : Prop :=
  ∃ i : Fin d, (∀ j : Fin d, j < i → v j = 0) ∧ 0 < v i

private lemma lexPos_not_and_neg {d : ℕ} {v : EuclideanSpace ℝ (Fin d)}
    (h1 : lexPos v) (h2 : lexPos (-v)) : False := by
  rcases h1 with ⟨i₁, hz₁, hp₁⟩
  rcases h2 with ⟨i₂, hz₂, hp₂⟩
  rcases lt_trichotomy i₁ i₂ with hlt | rfl | hgt
  · have h0 : (-v) i₁ = 0 := hz₂ i₁ hlt
    change -(v i₁) = 0 at h0
    linarith
  · change 0 < -(v i₁) at hp₂
    linarith
  · have h0 : v i₂ = 0 := hz₁ i₂ hgt
    change 0 < -(v i₂) at hp₂
    linarith

private lemma lexPos_or_neg {d : ℕ} {v : EuclideanSpace ℝ (Fin d)} (hv : v ≠ 0) :
    lexPos v ∨ lexPos (-v) := by
  classical
  let nz : Finset (Fin d) := Finset.univ.filter (fun i => v i ≠ 0)
  have hne : nz.Nonempty := by
    by_contra hempty
    rw [Finset.not_nonempty_iff_eq_empty] at hempty
    apply hv
    ext i
    by_contra hvi
    have : i ∈ nz := Finset.mem_filter.mpr ⟨Finset.mem_univ i, hvi⟩
    simp [hempty] at this
  let i₀ : Fin d := nz.min' hne
  have hi₀_mem : i₀ ∈ nz := Finset.min'_mem nz hne
  have hi₀_ne : v i₀ ≠ 0 := (Finset.mem_filter.mp hi₀_mem).2
  have hz : ∀ j : Fin d, j < i₀ → v j = 0 := by
    intro j hj
    by_contra hvj
    have hj_mem : j ∈ nz := Finset.mem_filter.mpr ⟨Finset.mem_univ j, hvj⟩
    have hle : i₀ ≤ j := Finset.min'_le nz j hj_mem
    exact not_lt_of_ge hle hj
  rcases lt_or_gt_of_ne hi₀_ne with hneg | hpos
  · right
    refine ⟨i₀, fun j hj => ?_, ?_⟩
    · change -(v j) = 0; rw [hz j hj, neg_zero]
    · change 0 < -(v i₀); linarith
  · left
    exact ⟨i₀, hz, hpos⟩

/-- **Lower Half of Minkowski's Voronoi Facet Bound:**
Every full-rank `d`-dimensional lattice (`d ≥ 1`) has at least `2 d` Voronoi-relevant vectors. -/
theorem minkowski_voronoi_facet_lower_bound (d : ℕ) (_hd : 1 ≤ d)
    (B : Matrix (Fin d) (Fin d) ℝ) (hdet : B.det ≠ 0) :
    2 * d ≤ voronoiFacetCount B := by
  classical
  let S : Set (EuclideanSpace ℝ (Fin d)) := { v | IsVoronoiRelevant B v }
  have hSfin : S.Finite := voronoiRelevant_finite B hdet
  let Spos : Set (EuclideanSpace ℝ (Fin d)) := { v ∈ S | lexPos v }
  let Sneg : Set (EuclideanSpace ℝ (Fin d)) := { v ∈ S | lexPos (-v) }
  have hSpos_fin : Spos.Finite := hSfin.subset (fun _ hv => hv.1)
  have hSneg_fin : Sneg.Finite := hSfin.subset (fun _ hv => hv.1)
  have hdisj : Disjoint Spos Sneg := by
    rw [Set.disjoint_left]
    intro v h1 h2
    exact lexPos_not_and_neg h1.2 h2.2
  have hunion : S = Spos ∪ Sneg := by
    ext v
    constructor
    · intro hv
      rcases lexPos_or_neg hv.2.1 with hp | hn
      · exact Or.inl ⟨hv, hp⟩
      · exact Or.inr ⟨hv, hn⟩
    · rintro (⟨hv, _⟩ | ⟨hv, _⟩) <;> exact hv
  have hneg_bij : Sneg = Neg.neg '' Spos := by
    ext v
    constructor
    · intro ⟨hv, hlp⟩
      refine ⟨-v, ⟨isVoronoiRelevant_neg B hv, hlp⟩, neg_neg v⟩
    · rintro ⟨w, ⟨hw, hlp⟩, rfl⟩
      exact ⟨isVoronoiRelevant_neg B hw, by simpa using hlp⟩
  have hcard_eq : Sneg.ncard = Spos.ncard := by
    rw [hneg_bij]
    exact Set.ncard_image_of_injective Spos neg_injective
  have hS_ncard : S.ncard = 2 * Spos.ncard := by
    rw [hunion, Set.ncard_union_eq hdisj hSpos_fin hSneg_fin, hcard_eq]
    omega
  -- If `Spos.ncard < d`, find a nonzero vector `u` orthogonal to `Spos` (hence all of `S`),
  -- contradicting boundedness of `voronoiCell B`.
  by_contra hlt
  push_neg at hlt
  change S.ncard < 2 * d at hlt
  have hSpos_lt : Spos.ncard < d := by omega
  let K : Submodule ℝ (EuclideanSpace ℝ (Fin d)) := Submodule.span ℝ Spos
  haveI : Fintype Spos := hSpos_fin.fintype
  have hfinrank_K : Module.finrank ℝ K ≤ Spos.ncard := by
    calc Module.finrank ℝ K ≤ Spos.toFinset.card := finrank_span_le_card Spos
      _ = Spos.ncard := (Set.ncard_eq_toFinset_card' Spos).symm
  have hfinrank_E : Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = d := by
    simp [finrank_euclideanSpace_fin]
  have hK_ne_top : K ≠ ⊤ := by
    intro htop
    have h1 : Module.finrank ℝ K = d := by
      rw [htop, finrank_top, hfinrank_E]
    omega
  have hKorth_ne_bot : Kᗮ ≠ ⊥ := by
    intro hbot
    exact hK_ne_top ((Submodule.orthogonal_eq_bot_iff).mp hbot)
  obtain ⟨u, hu_mem, hu_ne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hKorth_ne_bot
  have hu_orth_S : ∀ v ∈ S, ⟪u, v⟫ = 0 := by
    intro v hv
    rcases lexPos_or_neg hv.2.1 with hp | hn
    · have hvK : v ∈ K := Submodule.subset_span ⟨hv, hp⟩
      rw [real_inner_comm]
      exact (Submodule.mem_orthogonal K u).mp hu_mem v hvK
    · have hnvK : -v ∈ K := Submodule.subset_span ⟨isVoronoiRelevant_neg B hv, hn⟩
      have h0 : ⟪-v, u⟫ = 0 := (Submodule.mem_orthogonal K u).mp hu_mem (-v) hnvK
      rw [real_inner_comm, inner_neg_right] at h0
      linarith
  obtain ⟨R, hR, hcov⟩ := lattice_covering_radius B hdet
  have hu_pos : 0 < ‖u‖ := norm_pos_iff.mpr hu_ne
  let y : EuclideanSpace ℝ (Fin d) := ((R + 1) / ‖u‖) • u
  have hy_norm : ‖y‖ = R + 1 := by
    rw [norm_smul, Real.norm_of_nonneg (div_nonneg (by linarith) hu_pos.le)]
    field_simp [hu_pos.ne']
  have hy_V : y ∈ voronoiCell B := by
    rw [voronoiCell_eq_iInter_relevant B hdet]
    simp only [Set.mem_iInter, Set.mem_setOf_eq]
    intro v hv
    apply (norm_le_norm_sub_iff_inner_le y v).mpr
    have h0 : ⟪y, v⟫ = 0 := by
      simp only [y, real_inner_smul_left, hu_orth_S v hv, mul_zero]
    rw [h0, mul_zero]
    exact sq_nonneg _
  have hy_le : ‖y‖ ≤ R := voronoiCell_norm_le B hcov hy_V
  linarith
