/-
  NestedLatticeRealProofs.lean
  ============================
  Pure-kernel Lean 4.36 machine-checked proofs for all 20 frozen theorems in
  `NestedLatticeRealSpec.lean` (fs-bfbm Item 6b):
    Part A — Full-ℝ Hexagonal Lattice `A_2`:
      - `phiA2_normSq`, `phiA2_preserves_A2`, `phiA2_A2_coset_index_eq_3`
      - `a2_min_normSq`, `a2_3pt_variance_ge_two_thirds`, `a2_3pt_variance_sharp`
      - `A2_phiA2_not_voronoi_reptile` (every real shift `s ∈ ℝ^3`, every nonempty finite `C ⊆ ℝ^3`)
      - `A2_real_scaled_not_voronoi_reptile` (every real `α > 1`, every real shift `s ∈ H_2`,
        every pairwise-interior-disjoint finite `C ⊆ H_2`, NO lattice-alignment precondition!)
    Part B — Full-`ℝ^{32}` `BW_32` and `L_5` via Exact `GF(32)`:
      - `ebch32_min_weight_ge_6`, `rm25_subset_ebch32`, `bw32_subset_l5`
      - `phi32_normSq`, `phi32_preserves_L5`, `phi32_preserves_BW32`, `l5_min_normSq`
      - `L5_phi32_not_voronoi_reptile`, `BW32_phi32_not_voronoi_reptile`
    Part C — True Mathlib Lebesgue-Measure Continuous Excess Distortion on `ℝ^d`:
      - `continuous_parallel_axis_identity`
      - `continuous_symm_diff_excess_identity`
      - `continuous_voronoi_folding_strict_excess`

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Group.Measure
import Mathlib.MeasureTheory.Group.MeasurableEquiv
import Mathlib.MeasureTheory.Group.Arithmetic
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

open scoped BigOperators
open MeasureTheory

namespace BFBMNestedLattice

/-! ### Core Real Vector & Voronoi Definitions -/

def normSq {d : ℕ} (x : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, x i ^ 2

def dotR {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, x i * y i

def distSq {d : ℕ} (x y : Fin d → ℝ) : ℝ :=
  normSq (fun i => x i - y i)

def VoronoiCell {d : ℕ} (L : (Fin d → ℝ) → Prop) (x : Fin d → ℝ) : Prop :=
  ∀ v : Fin d → ℝ, L v → normSq x ≤ distSq x v

def StrictVoronoiCell {d : ℕ} (L : (Fin d → ℝ) → Prop) (x : Fin d → ℝ) : Prop :=
  ∀ v : Fin d → ℝ, L v → v ≠ 0 → normSq x < distSq x v

def InScaled {d : ℕ} (α : ℝ) (L : (Fin d → ℝ) → Prop) (y : Fin d → ℝ) : Prop :=
  ∃ x : Fin d → ℝ, L x ∧ (fun i => α * x i) = y

noncomputable def centroid {M d : ℕ} (C : Fin M → (Fin d → ℝ)) : Fin d → ℝ :=
  fun j => (∑ i : Fin M, C i j) / (M : ℝ)

noncomputable def variance {M d : ℕ} (C : Fin M → (Fin d → ℝ)) : ℝ :=
  (∑ i : Fin M, distSq (C i) (centroid C)) / (M : ℝ)

private lemma distSq_expand {d : ℕ} (x y : Fin d → ℝ) :
    distSq x y = normSq x - 2 * dotR x y + normSq y := by
  simp only [distSq, normSq, dotR]
  have hpt : ∀ i : Fin d, (x i - y i) ^ 2 = x i ^ 2 - 2 * (x i * y i) + y i ^ 2 :=
    fun i => by ring
  simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]

private lemma normSq_le_distSq_iff {d : ℕ} (x v : Fin d → ℝ) :
    normSq x ≤ distSq x v ↔ 2 * dotR x v ≤ normSq v := by
  rw [distSq_expand]; constructor <;> intro h <;> linarith

private lemma normSq_lt_distSq_iff {d : ℕ} (x v : Fin d → ℝ) :
    normSq x < distSq x v ↔ 2 * dotR x v < normSq v := by
  rw [distSq_expand]; constructor <;> intro h <;> linarith

/-! ### Part A: Hexagonal Lattice `A_2` in the Hyperplane `H_2 = {x ∈ ℝ^3 : x_0 + x_1 + x_2 = 0}` -/

def InH2 (x : Fin 3 → ℝ) : Prop :=
  x 0 + x 1 + x 2 = 0

def InA2 (x : Fin 3 → ℝ) : Prop :=
  InH2 x ∧ ∀ i : Fin 3, ∃ z : ℤ, x i = (z : ℝ)

def phiA2 (x : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun i => match i.val with
  | 0 => x 0 - x 1
  | 1 => x 1 - x 2
  | _ => x 2 - x 0

def InPhiA2 (y : Fin 3 → ℝ) : Prop :=
  ∃ x : Fin 3 → ℝ, InA2 x ∧ phiA2 x = y

def VoronoiA2 (x : Fin 3 → ℝ) : Prop :=
  InH2 x ∧ VoronoiCell InA2 x

def StrictVoronoiA2 (x : Fin 3 → ℝ) : Prop :=
  InH2 x ∧ StrictVoronoiCell InA2 x

def VoronoiPhiA2 (x : Fin 3 → ℝ) : Prop :=
  InH2 x ∧ VoronoiCell InPhiA2 x

def VoronoiScaledA2 (α : ℝ) (x : Fin 3 → ℝ) : Prop :=
  InH2 x ∧ VoronoiCell (InScaled α InA2) x

def a2CosetTriple : Fin 3 → (Fin 3 → ℝ) := fun k =>
  match k.val with
  | 0 => fun _ => 0
  | 1 => fun i => match i.val with | 0 => 1 | 1 => -1 | _ => 0
  | _ => fun i => match i.val with | 0 => 1 | 1 => 0 | _ => -1

private lemma fin3_cases : ∀ i : Fin 3, i = 0 ∨ i = 1 ∨ i = 2 := by decide

private lemma phiA2_0 (x : Fin 3 → ℝ) : phiA2 x 0 = x 0 - x 1 := rfl
private lemma phiA2_1 (x : Fin 3 → ℝ) : phiA2 x 1 = x 1 - x 2 := rfl
private lemma phiA2_2 (x : Fin 3 → ℝ) : phiA2 x 2 = x 2 - x 0 := rfl

private lemma phiA2_inH2 (x : Fin 3 → ℝ) : InH2 (phiA2 x) := by
  simp only [InH2, phiA2_0, phiA2_1, phiA2_2]; ring

private lemma phiA2_sub (x y : Fin 3 → ℝ) :
    phiA2 (fun i => x i - y i) = fun i => phiA2 x i - phiA2 y i := by
  funext i
  rcases fin3_cases i with rfl | rfl | rfl <;>
    simp only [phiA2_0, phiA2_1, phiA2_2] <;> ring

private noncomputable def phiA2Inv (y : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun i => match i.val with
  | 0 => (y 0 - y 2) / 3
  | 1 => (y 1 - y 0) / 3
  | _ => (y 2 - y 1) / 3

private lemma phiA2Inv_0 (y : Fin 3 → ℝ) : phiA2Inv y 0 = (y 0 - y 2) / 3 := rfl
private lemma phiA2Inv_1 (y : Fin 3 → ℝ) : phiA2Inv y 1 = (y 1 - y 0) / 3 := rfl
private lemma phiA2Inv_2 (y : Fin 3 → ℝ) : phiA2Inv y 2 = (y 2 - y 1) / 3 := rfl

private lemma phiA2Inv_inH2 (y : Fin 3 → ℝ) : InH2 (phiA2Inv y) := by
  simp only [InH2, phiA2Inv_0, phiA2Inv_1, phiA2Inv_2]; ring

private lemma phiA2_left_inv (y : Fin 3 → ℝ) (hy : InH2 y) :
    phiA2 (phiA2Inv y) = y := by
  funext i; simp only [InH2] at hy
  rcases fin3_cases i with rfl | rfl | rfl <;>
    simp only [phiA2_0, phiA2_1, phiA2_2, phiA2Inv_0, phiA2Inv_1, phiA2Inv_2] <;> linarith

private lemma phiA2_right_inv (x : Fin 3 → ℝ) (hx : InH2 x) :
    phiA2Inv (phiA2 x) = x := by
  funext i; simp only [InH2] at hx
  rcases fin3_cases i with rfl | rfl | rfl <;>
    simp only [phiA2_0, phiA2_1, phiA2_2, phiA2Inv_0, phiA2Inv_1, phiA2Inv_2] <;> linarith

theorem phiA2_normSq (x : Fin 3 → ℝ) (hx : InH2 x) :
    normSq (phiA2 x) = 3 * normSq x := by
  simp only [InH2] at hx
  simp only [normSq, Fin.sum_univ_three, phiA2_0, phiA2_1, phiA2_2]
  nlinarith only [hx]

theorem phiA2_preserves_A2 (x : Fin 3 → ℝ) (hx : InA2 x) :
    InA2 (phiA2 x) := by
  refine ⟨phiA2_inH2 x, fun i => ?_⟩
  obtain ⟨z0, hz0⟩ := hx.2 0
  obtain ⟨z1, hz1⟩ := hx.2 1
  obtain ⟨z2, hz2⟩ := hx.2 2
  rcases fin3_cases i with rfl | rfl | rfl
  · exact ⟨z0 - z1, by simp [phiA2_0, hz0, hz1]⟩
  · exact ⟨z1 - z2, by simp [phiA2_1, hz1, hz2]⟩
  · exact ⟨z2 - z0, by simp [phiA2_2, hz2, hz0]⟩

private lemma inPhiA2_iff_mod3 (y : Fin 3 → ℝ) (hy : InA2 y) :
    InPhiA2 y ↔ ∃ z : Fin 3 → ℤ, (∀ i, y i = (z i : ℝ)) ∧ (z 0 - z 2) % 3 = 0 := by
  obtain ⟨hyH, hyZ⟩ := hy
  simp only [InH2] at hyH
  obtain ⟨z0, hz0⟩ := hyZ 0; obtain ⟨z1, hz1⟩ := hyZ 1; obtain ⟨z2, hz2⟩ := hyZ 2
  have hzsum : z0 + z1 + z2 = 0 := by
    have : ((z0 + z1 + z2 : ℤ) : ℝ) = 0 := by push_cast; linarith
    exact_mod_cast this
  constructor
  · rintro ⟨x, hx, hxy⟩
    have hxH : x 0 + x 1 + x 2 = 0 := hx.1
    obtain ⟨w0, hw0⟩ := hx.2 0; obtain ⟨w1, hw1⟩ := hx.2 1; obtain ⟨w2, hw2⟩ := hx.2 2
    have hwsum : w0 + w1 + w2 = 0 := by
      have : ((w0 + w1 + w2 : ℤ) : ℝ) = 0 := by push_cast; linarith
      exact_mod_cast this
    have h0 : z0 = w0 - w1 := by
      have := congr_fun hxy 0; rw [phiA2_0] at this
      have : (z0 : ℝ) = ((w0 - w1 : ℤ) : ℝ) := by push_cast; linarith
      exact_mod_cast this
    have h2 : z2 = w2 - w0 := by
      have := congr_fun hxy 2; rw [phiA2_2] at this
      have : (z2 : ℝ) = ((w2 - w0 : ℤ) : ℝ) := by push_cast; linarith
      exact_mod_cast this
    refine ⟨![z0, z1, z2], fun i => by
      rcases fin3_cases i with rfl | rfl | rfl <;> simp [hz0, hz1, hz2], ?_⟩
    simp only [Matrix.cons_val_zero, Matrix.cons_val]
    omega
  · rintro ⟨z, hz, hmod⟩
    have hzs : z 0 + z 1 + z 2 = 0 := by
      have : ((z 0 + z 1 + z 2 : ℤ) : ℝ) = 0 := by push_cast; linarith [hz 0, hz 1, hz 2]
      exact_mod_cast this
    have h10 : (z 1 - z 0) % 3 = 0 := by omega
    have h21 : (z 2 - z 1) % 3 = 0 := by omega
    refine ⟨phiA2Inv y, ⟨phiA2Inv_inH2 y, fun i => ?_⟩, phiA2_left_inv y hyH⟩
    rcases fin3_cases i with rfl | rfl | rfl
    · refine ⟨(z 0 - z 2) / 3, ?_⟩
      rw [phiA2Inv_0, hz 0, hz 2]
      have hdiv : 3 * ((z 0 - z 2) / 3) = z 0 - z 2 := by omega
      have hr : (3 : ℝ) * (((z 0 - z 2) / 3 : ℤ) : ℝ) = (z 0 : ℝ) - (z 2 : ℝ) := by
        exact_mod_cast hdiv
      linarith
    · refine ⟨(z 1 - z 0) / 3, ?_⟩
      rw [phiA2Inv_1, hz 1, hz 0]
      have hdiv : 3 * ((z 1 - z 0) / 3) = z 1 - z 0 := by omega
      have hr : (3 : ℝ) * (((z 1 - z 0) / 3 : ℤ) : ℝ) = (z 1 : ℝ) - (z 0 : ℝ) := by
        exact_mod_cast hdiv
      linarith
    · refine ⟨(z 2 - z 1) / 3, ?_⟩
      rw [phiA2Inv_2, hz 2, hz 1]
      have hdiv : 3 * ((z 2 - z 1) / 3) = z 2 - z 1 := by omega
      have hr : (3 : ℝ) * (((z 2 - z 1) / 3 : ℤ) : ℝ) = (z 2 : ℝ) - (z 1 : ℝ) := by
        exact_mod_cast hdiv
      linarith

theorem phiA2_A2_coset_index_eq_3 :
    (∀ i : Fin 3, InA2 (a2CosetTriple i)) ∧
    (∀ i j : Fin 3, i ≠ j → ¬ InPhiA2 (fun k => a2CosetTriple i k - a2CosetTriple j k)) ∧
    (∀ x : Fin 3 → ℝ, InA2 x →
      ∃ i : Fin 3, InPhiA2 (fun k => x k - a2CosetTriple i k)) := by
  have h3 : ∀ x : Fin 3, x = 0 ∨ x = 1 ∨ x = 2 := by decide
  have ha2 : ∀ i : Fin 3, InA2 (a2CosetTriple i) := fun i => by
    rcases h3 i with rfl | rfl | rfl
    · exact ⟨by simp [InH2, a2CosetTriple], fun j => ⟨0, by simp [a2CosetTriple]⟩⟩
    · refine ⟨by simp [InH2, a2CosetTriple], fun j => ?_⟩
      rcases h3 j with rfl | rfl | rfl
      · exact ⟨1, by simp [a2CosetTriple]⟩
      · exact ⟨-1, by simp [a2CosetTriple]⟩
      · exact ⟨0, by simp [a2CosetTriple]⟩
    · refine ⟨by simp [InH2, a2CosetTriple], fun j => ?_⟩
      rcases h3 j with rfl | rfl | rfl
      · exact ⟨1, by simp [a2CosetTriple]⟩
      · exact ⟨0, by simp [a2CosetTriple]⟩
      · exact ⟨-1, by simp [a2CosetTriple]⟩
  have hsubA2 : ∀ x y : Fin 3 → ℝ, InA2 x → InA2 y → InA2 (fun k => x k - y k) := by
    intro x y hx hy
    have hxH : x 0 + x 1 + x 2 = 0 := hx.1
    have hyH : y 0 + y 1 + y 2 = 0 := hy.1
    refine ⟨by simp only [InH2]; linarith, fun k => ?_⟩
    obtain ⟨a, ha⟩ := hx.2 k; obtain ⟨b, hb⟩ := hy.2 k
    exact ⟨a - b, by push_cast; linarith⟩
  refine ⟨ha2, ?_, ?_⟩
  · intro i j hij hmem
    rw [inPhiA2_iff_mod3 _ (hsubA2 _ _ (ha2 i) (ha2 j))] at hmem
    obtain ⟨z, hz, hmod⟩ := hmem
    have h0 := hz 0; have h2 := hz 2
    rcases h3 i with rfl | rfl | rfl <;> rcases h3 j with rfl | rfl | rfl
    · exact (hij rfl).elim
    · simp only [a2CosetTriple, Fin.val_zero, Fin.val_one, Fin.val_two] at h0 h2
      have hz0 : z 0 = -1 := by exact_mod_cast (show (z 0 : ℝ) = ((-1 : ℤ) : ℝ) by push_cast; linarith)
      have hz2 : z 2 = 0 := by exact_mod_cast (show (z 2 : ℝ) = ((0 : ℤ) : ℝ) by push_cast; linarith)
      omega
    · simp only [a2CosetTriple, Fin.val_zero, Fin.val_two] at h0 h2
      have hz0 : z 0 = -1 := by exact_mod_cast (show (z 0 : ℝ) = ((-1 : ℤ) : ℝ) by push_cast; linarith)
      have hz2 : z 2 = 1 := by exact_mod_cast (show (z 2 : ℝ) = ((1 : ℤ) : ℝ) by push_cast; linarith)
      omega
    · simp only [a2CosetTriple, Fin.val_zero, Fin.val_one, Fin.val_two] at h0 h2
      have hz0 : z 0 = 1 := by exact_mod_cast (show (z 0 : ℝ) = ((1 : ℤ) : ℝ) by push_cast; linarith)
      have hz2 : z 2 = 0 := by exact_mod_cast (show (z 2 : ℝ) = ((0 : ℤ) : ℝ) by push_cast; linarith)
      omega
    · exact (hij rfl).elim
    · simp only [a2CosetTriple, Fin.val_zero, Fin.val_one, Fin.val_two] at h0 h2
      have hz0 : z 0 = 0 := by exact_mod_cast (show (z 0 : ℝ) = ((0 : ℤ) : ℝ) by push_cast; linarith)
      have hz2 : z 2 = 1 := by exact_mod_cast (show (z 2 : ℝ) = ((1 : ℤ) : ℝ) by push_cast; linarith)
      omega
    · simp only [a2CosetTriple, Fin.val_zero, Fin.val_two] at h0 h2
      have hz0 : z 0 = 1 := by exact_mod_cast (show (z 0 : ℝ) = ((1 : ℤ) : ℝ) by push_cast; linarith)
      have hz2 : z 2 = -1 := by exact_mod_cast (show (z 2 : ℝ) = ((-1 : ℤ) : ℝ) by push_cast; linarith)
      omega
    · simp only [a2CosetTriple, Fin.val_zero, Fin.val_one, Fin.val_two] at h0 h2
      have hz0 : z 0 = 0 := by exact_mod_cast (show (z 0 : ℝ) = ((0 : ℤ) : ℝ) by push_cast; linarith)
      have hz2 : z 2 = -1 := by exact_mod_cast (show (z 2 : ℝ) = ((-1 : ℤ) : ℝ) by push_cast; linarith)
      omega
    · exact (hij rfl).elim
  · intro x hx
    obtain ⟨z0, hz0⟩ := hx.2 0; obtain ⟨z1, hz1⟩ := hx.2 1; obtain ⟨z2, hz2⟩ := hx.2 2
    have hrem : (z0 - z2) % 3 = 0 ∨ (z0 - z2) % 3 = 1 ∨ (z0 - z2) % 3 = 2 := by omega
    rcases hrem with h0 | h1 | h2
    · refine ⟨0, (inPhiA2_iff_mod3 _ (hsubA2 x _ hx (ha2 0))).mpr ?_⟩
      refine ⟨![z0, z1, z2], fun k => ?_, by simpa using h0⟩
      rcases h3 k with rfl | rfl | rfl <;> simp [a2CosetTriple, hz0, hz1, hz2]
    · refine ⟨1, (inPhiA2_iff_mod3 _ (hsubA2 x _ hx (ha2 1))).mpr ?_⟩
      refine ⟨![z0 - 1, z1 + 1, z2], fun k => ?_, by simp; omega⟩
      rcases h3 k with rfl | rfl | rfl <;> simp [a2CosetTriple, hz0, hz1, hz2]
    · refine ⟨2, (inPhiA2_iff_mod3 _ (hsubA2 x _ hx (ha2 2))).mpr ?_⟩
      refine ⟨![z0 - 1, z1, z2 + 1], fun k => ?_, by simp; omega⟩
      rcases h3 k with rfl | rfl | rfl <;> simp [a2CosetTriple, hz0, hz1, hz2]

theorem a2_min_normSq (v : Fin 3 → ℝ) (hv : InA2 v) (hne : v ≠ 0) :
    (2 : ℝ) ≤ normSq v := by
  have hvH : v 0 + v 1 + v 2 = 0 := hv.1
  obtain ⟨z0, hz0⟩ := hv.2 0; obtain ⟨z1, hz1⟩ := hv.2 1; obtain ⟨z2, hz2⟩ := hv.2 2
  have hzsum : z0 + z1 + z2 = 0 := by
    have : ((z0 + z1 + z2 : ℤ) : ℝ) = 0 := by push_cast; linarith
    exact_mod_cast this
  have hznz : z0 ≠ 0 ∨ z1 ≠ 0 ∨ z2 ≠ 0 := by
    by_contra hall; push Not at hall
    apply hne; funext i
    rcases fin3_cases i with rfl | rfl | rfl <;> simp [hz0, hz1, hz2, hall]
  have hsq1 : ∀ t : ℤ, t ≠ 0 → 1 ≤ t ^ 2 := fun t ht => by
    rcases (show 1 ≤ t ∨ t ≤ -1 by omega) with h | h <;> nlinarith only [h]
  have hint : (2 : ℤ) ≤ z0 ^ 2 + z1 ^ 2 + z2 ^ 2 := by
    by_cases h0 : z0 = 0
    · have hz12 : z1 = -z2 := by omega
      have h1 := hsq1 z2 (by omega)
      rw [h0, hz12]; nlinarith only [h1]
    · by_cases h1 : z1 = 0
      · have hz02 : z0 = -z2 := by omega
        have h2 := hsq1 z2 (by omega)
        rw [h1, hz02]; nlinarith only [h2]
      · have ha := hsq1 z0 h0
        have hb := hsq1 z1 h1
        have hc : 0 ≤ z2 ^ 2 := sq_nonneg z2
        linarith
  have hr : ((2 : ℤ) : ℝ) ≤ ((z0 ^ 2 + z1 ^ 2 + z2 ^ 2 : ℤ) : ℝ) := by exact_mod_cast hint
  simp only [normSq, Fin.sum_univ_three, hz0, hz1, hz2]
  push_cast at hr; linarith

theorem a2_3pt_variance_ge_two_thirds (C : Fin 3 → (Fin 3 → ℝ))
    (hC : ∀ i : Fin 3, InA2 (C i))
    (hinj : Function.Injective C) :
    (2 / 3 : ℝ) ≤ variance C := by
  have hident : 9 * variance C =
      distSq (C 0) (C 1) + distSq (C 0) (C 2) + distSq (C 1) (C 2) := by
    simp only [variance, distSq, normSq, centroid, Fin.sum_univ_three]
    ring
  have hpair : ∀ i j : Fin 3, i ≠ j → (2 : ℝ) ≤ distSq (C i) (C j) := fun i j hij => by
    have hiH : C i 0 + C i 1 + C i 2 = 0 := (hC i).1
    have hjH : C j 0 + C j 1 + C j 2 = 0 := (hC j).1
    have hdiff : InA2 (fun k => C i k - C j k) := by
      refine ⟨by simp only [InH2]; linarith, fun k => ?_⟩
      obtain ⟨a, ha⟩ := (hC i).2 k; obtain ⟨b, hb⟩ := (hC j).2 k
      exact ⟨a - b, by push_cast; linarith⟩
    have hne : (fun k => C i k - C j k) ≠ 0 := fun h => hij (hinj (funext fun k => by
      have := congr_fun h k; simp at this; linarith))
    exact a2_min_normSq _ hdiff hne
  have h01 := hpair 0 1 (by decide)
  have h02 := hpair 0 2 (by decide)
  have h12 := hpair 1 2 (by decide)
  linarith

theorem a2_3pt_variance_sharp :
    variance a2CosetTriple = (2 / 3 : ℝ) := by
  simp only [variance, distSq, normSq, centroid, Fin.sum_univ_three, a2CosetTriple]
  norm_num

/-- Exact 6-root characterization of `VoronoiA2` and `StrictVoronoiA2` on `H_2`. -/
private lemma voronoiA2_iff_roots (u : Fin 3 → ℝ) (hu : InH2 u) :
    VoronoiA2 u ↔ (|u 0 - u 1| ≤ 1 ∧ |u 1 - u 2| ≤ 1 ∧ |u 2 - u 0| ≤ 1) := by
  constructor
  · rintro ⟨_, hV⟩
    have hroot : ∀ a b c : ℤ, a + b + c = 0 → a ^ 2 + b ^ 2 + c ^ 2 = 2 →
        (a : ℝ) * u 0 + (b : ℝ) * u 1 + (c : ℝ) * u 2 ≤ 1 := by
      intro a b c hs hsq
      let v : Fin 3 → ℝ := ![(a : ℝ), (b : ℝ), (c : ℝ)]
      have hv : InA2 v := ⟨by simp only [InH2, v, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; exact_mod_cast hs,
        fun i => by rcases fin3_cases i with rfl | rfl | rfl <;> [exact ⟨a, rfl⟩; exact ⟨b, rfl⟩; exact ⟨c, rfl⟩]⟩
      have hle := (normSq_le_distSq_iff u v).mp (hV v hv)
      have hvn : normSq v = 2 := by
        simp only [normSq, Fin.sum_univ_three, v, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
        exact_mod_cast hsq
      have hdv : dotR u v = (a : ℝ) * u 0 + (b : ℝ) * u 1 + (c : ℝ) * u 2 := by
        simp only [dotR, Fin.sum_univ_three, v, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]; ring
      linarith
    refine ⟨abs_le.mpr ⟨?_, ?_⟩, abs_le.mpr ⟨?_, ?_⟩, abs_le.mpr ⟨?_, ?_⟩⟩
    · have := hroot (-1) 1 0 (by decide) (by decide); push_cast at this; linarith
    · have := hroot 1 (-1) 0 (by decide) (by decide); push_cast at this; linarith
    · have := hroot 0 (-1) 1 (by decide) (by decide); push_cast at this; linarith
    · have := hroot 0 1 (-1) (by decide) (by decide); push_cast at this; linarith
    · have := hroot 1 0 (-1) (by decide) (by decide); push_cast at this; linarith
    · have := hroot (-1) 0 1 (by decide) (by decide); push_cast at this; linarith
  · rintro ⟨h01, h12, h20⟩
    refine ⟨hu, fun v hv => (normSq_le_distSq_iff u v).mpr ?_⟩
    have hvH : v 0 + v 1 + v 2 = 0 := hv.1
    obtain ⟨z0, hz0⟩ := hv.2 0; obtain ⟨z1, hz1⟩ := hv.2 1; obtain ⟨z2, hz2⟩ := hv.2 2
    have hzs : z0 + z1 + z2 = 0 := by
      have : ((z0 + z1 + z2 : ℤ) : ℝ) = 0 := by push_cast; linarith
      exact_mod_cast this
    simp only [dotR, normSq, Fin.sum_univ_three, hz0, hz1, hz2]
    have h01' := abs_le.mp h01; have h12' := abs_le.mp h12; have h20' := abs_le.mp h20
    have hkey : ∀ (x y : ℤ) (d1 d2 : ℝ), 0 ≤ x → 0 ≤ y → d1 ≤ 1 → d2 ≤ 1 →
        2 * ((x : ℝ) * d1 + (y : ℝ) * d2) ≤ (x : ℝ) ^ 2 + (y : ℝ) ^ 2 + (-(x : ℝ) - (y : ℝ)) ^ 2 := by
      intro x y d1 d2 hx hy hd1 hd2
      have hxr : (0 : ℝ) ≤ (x : ℝ) := by exact_mod_cast hx
      have hyr : (0 : ℝ) ≤ (y : ℝ) := by exact_mod_cast hy
      have hx2 : (x : ℝ) ≤ (x : ℝ) ^ 2 := by
        have : x ≤ x ^ 2 := by
          rcases (show x = 0 ∨ 1 ≤ x by omega) with rfl | h
          · norm_num
          · nlinarith only [h]
        exact_mod_cast this
      have hy2 : (y : ℝ) ≤ (y : ℝ) ^ 2 := by
        have : y ≤ y ^ 2 := by
          rcases (show y = 0 ∨ 1 ≤ y by omega) with rfl | h
          · norm_num
          · nlinarith only [h]
        exact_mod_cast this
      nlinarith only [hxr, hyr, hx2, hy2, hd1, hd2]
    by_cases h0 : 0 ≤ z0 <;> by_cases h1 : 0 ≤ z1 <;> by_cases h2 : 0 ≤ z2
    · have : z0 = 0 ∧ z1 = 0 ∧ z2 = 0 := by omega
      simp [this]
    · have hz2eq : (z2 : ℝ) = -(z0 : ℝ) - (z1 : ℝ) := by exact_mod_cast (show z2 = -z0 - z1 by omega)
      rw [hz2eq]
      have h := hkey z0 z1 (u 0 - u 2) (u 1 - u 2) h0 h1 (by linarith) (by linarith)
      linarith
    · have hz1eq : (z1 : ℝ) = -(z0 : ℝ) - (z2 : ℝ) := by exact_mod_cast (show z1 = -z0 - z2 by omega)
      rw [hz1eq]
      have h := hkey z0 z2 (u 0 - u 1) (u 2 - u 1) h0 h2 (by linarith) (by linarith)
      linarith
    · have h := hkey (-z1) (-z2) (u 0 - u 1) (u 0 - u 2) (by omega) (by omega) (by linarith) (by linarith)
      push_cast at h
      have hze : (z0 : ℝ) = -(z1 : ℝ) - (z2 : ℝ) := by exact_mod_cast (show z0 = -z1 - z2 by omega)
      rw [hze]; linarith
    · have hz0eq : (z0 : ℝ) = -(z1 : ℝ) - (z2 : ℝ) := by exact_mod_cast (show z0 = -z1 - z2 by omega)
      rw [hz0eq]
      have h := hkey z1 z2 (u 1 - u 0) (u 2 - u 0) h1 h2 (by linarith) (by linarith)
      linarith
    · have h := hkey (-z0) (-z2) (u 1 - u 0) (u 1 - u 2) (by omega) (by omega) (by linarith) (by linarith)
      push_cast at h
      have hze : (z1 : ℝ) = -(z0 : ℝ) - (z2 : ℝ) := by exact_mod_cast (show z1 = -z0 - z2 by omega)
      rw [hze]; linarith
    · have h := hkey (-z0) (-z1) (u 2 - u 0) (u 2 - u 1) (by omega) (by omega) (by linarith) (by linarith)
      push_cast at h
      have hze : (z2 : ℝ) = -(z0 : ℝ) - (z1 : ℝ) := by exact_mod_cast (show z2 = -z0 - z1 by omega)
      rw [hze]; linarith
    · omega

private lemma strictVoronoiA2_of_roots (u : Fin 3 → ℝ) (hu : InH2 u)
    (h01 : |u 0 - u 1| < 1) (h12 : |u 1 - u 2| < 1) (h20 : |u 2 - u 0| < 1) :
    StrictVoronoiA2 u := by
  refine ⟨hu, fun v hv hne => (normSq_lt_distSq_iff u v).mpr ?_⟩
  have hvH : v 0 + v 1 + v 2 = 0 := hv.1
  obtain ⟨z0, hz0⟩ := hv.2 0; obtain ⟨z1, hz1⟩ := hv.2 1; obtain ⟨z2, hz2⟩ := hv.2 2
  have hzs : z0 + z1 + z2 = 0 := by
    have : ((z0 + z1 + z2 : ℤ) : ℝ) = 0 := by push_cast; linarith
    exact_mod_cast this
  have hznz : z0 ≠ 0 ∨ z1 ≠ 0 ∨ z2 ≠ 0 := by
    by_contra hall; push Not at hall
    apply hne; funext i
    rcases fin3_cases i with rfl | rfl | rfl <;> simp [hz0, hz1, hz2, hall]
  simp only [dotR, normSq, Fin.sum_univ_three, hz0, hz1, hz2]
  have h01' := abs_lt.mp h01; have h12' := abs_lt.mp h12; have h20' := abs_lt.mp h20
  have hkey : ∀ (x y : ℤ) (d1 d2 : ℝ), 0 ≤ x → 0 ≤ y → (x ≠ 0 ∨ y ≠ 0) → d1 < 1 → d2 < 1 →
      2 * ((x : ℝ) * d1 + (y : ℝ) * d2) < (x : ℝ) ^ 2 + (y : ℝ) ^ 2 + (-(x : ℝ) - (y : ℝ)) ^ 2 := by
    intro x y d1 d2 hx hy hxy hd1 hd2
    have hxr : (0 : ℝ) ≤ (x : ℝ) := by exact_mod_cast hx
    have hyr : (0 : ℝ) ≤ (y : ℝ) := by exact_mod_cast hy
    have hx2 : (x : ℝ) ≤ (x : ℝ) ^ 2 := by
      have : x ≤ x ^ 2 := by
        rcases (show x = 0 ∨ 1 ≤ x by omega) with rfl | h
        · norm_num
        · nlinarith only [h]
      exact_mod_cast this
    have hy2 : (y : ℝ) ≤ (y : ℝ) ^ 2 := by
      have : y ≤ y ^ 2 := by
        rcases (show y = 0 ∨ 1 ≤ y by omega) with rfl | h
        · norm_num
        · nlinarith only [h]
      exact_mod_cast this
    rcases hxy with hxne | hyne
    · have hxpos : (0 : ℝ) < (x : ℝ) := by exact_mod_cast (show (0 : ℤ) < x by omega)
      nlinarith only [hxpos, hyr, hx2, hy2, hd1, hd2]
    · have hypos : (0 : ℝ) < (y : ℝ) := by exact_mod_cast (show (0 : ℤ) < y by omega)
      nlinarith only [hxr, hypos, hx2, hy2, hd1, hd2]
  by_cases h0 : 0 ≤ z0 <;> by_cases h1 : 0 ≤ z1 <;> by_cases h2 : 0 ≤ z2
  · omega
  · have hze : (z2 : ℝ) = -(z0 : ℝ) - (z1 : ℝ) := by exact_mod_cast (show z2 = -z0 - z1 by omega)
    rw [hze]; have := hkey z0 z1 (u 0 - u 2) (u 1 - u 2) h0 h1 (by omega) (by linarith) (by linarith); linarith
  · have hze : (z1 : ℝ) = -(z0 : ℝ) - (z2 : ℝ) := by exact_mod_cast (show z1 = -z0 - z2 by omega)
    rw [hze]; have := hkey z0 z2 (u 0 - u 1) (u 2 - u 1) h0 h2 (by omega) (by linarith) (by linarith); linarith
  · have hze : (z0 : ℝ) = -(z1 : ℝ) - (z2 : ℝ) := by exact_mod_cast (show z0 = -z1 - z2 by omega)
    have h := hkey (-z1) (-z2) (u 0 - u 1) (u 0 - u 2) (by omega) (by omega) (by omega) (by linarith) (by linarith)
    push_cast at h; rw [hze]; linarith
  · have hze : (z0 : ℝ) = -(z1 : ℝ) - (z2 : ℝ) := by exact_mod_cast (show z0 = -z1 - z2 by omega)
    rw [hze]; have := hkey z1 z2 (u 1 - u 0) (u 2 - u 0) h1 h2 (by omega) (by linarith) (by linarith); linarith
  · have hze : (z1 : ℝ) = -(z0 : ℝ) - (z2 : ℝ) := by exact_mod_cast (show z1 = -z0 - z2 by omega)
    have h := hkey (-z0) (-z2) (u 1 - u 0) (u 1 - u 2) (by omega) (by omega) (by omega) (by linarith) (by linarith)
    push_cast at h; rw [hze]; linarith
  · have hze : (z2 : ℝ) = -(z0 : ℝ) - (z1 : ℝ) := by exact_mod_cast (show z2 = -z0 - z1 by omega)
    have h := hkey (-z0) (-z1) (u 2 - u 0) (u 2 - u 1) (by omega) (by omega) (by omega) (by linarith) (by linarith)
    push_cast at h; rw [hze]; linarith
  · omega

theorem A2_phiA2_not_voronoi_reptile (s : Fin 3 → ℝ)
    (C : Finset (Fin 3 → ℝ)) (hCne : C.Nonempty) :
    ¬ (∀ x : Fin 3 → ℝ, VoronoiPhiA2 (fun i => x i - s i) ↔
        ∃ r ∈ C, VoronoiA2 (fun i => x i - r i)) := by
  intro htile
  have hphi_vor : ∀ y : Fin 3 → ℝ, InH2 y → (VoronoiPhiA2 y ↔ VoronoiA2 (phiA2Inv y)) := by
    intro y hy
    refine ⟨fun h => ⟨phiA2Inv_inH2 y, fun v hv => ?_⟩, fun h => ⟨hy, ?_⟩⟩
    · have h2 := h.2 (phiA2 v) ⟨v, hv, rfl⟩
      have hn : normSq y = 3 * normSq (phiA2Inv y) := by
        rw [← phiA2_normSq (phiA2Inv y) (phiA2Inv_inH2 y), phiA2_left_inv y hy]
      have hd : distSq y (phiA2 v) = 3 * distSq (phiA2Inv y) v := by
        simp only [distSq]
        have hsub : (fun i => y i - phiA2 v i) = phiA2 (fun i => phiA2Inv y i - v i) := by
          rw [phiA2_sub, phiA2_left_inv y hy]
        have h1 : phiA2Inv y 0 + phiA2Inv y 1 + phiA2Inv y 2 = 0 := phiA2Inv_inH2 y
        have h2v : v 0 + v 1 + v 2 = 0 := hv.1
        rw [hsub, phiA2_normSq _ (by simp only [InH2]; linarith)]
      linarith
    · rintro _ ⟨v, hv, rfl⟩
      have h1 := h.2 v hv
      have hn : normSq y = 3 * normSq (phiA2Inv y) := by
        rw [← phiA2_normSq (phiA2Inv y) (phiA2Inv_inH2 y), phiA2_left_inv y hy]
      have hd : distSq y (phiA2 v) = 3 * distSq (phiA2Inv y) v := by
        simp only [distSq]
        have hsub : (fun i => y i - phiA2 v i) = phiA2 (fun i => phiA2Inv y i - v i) := by
          rw [phiA2_sub, phiA2_left_inv y hy]
        have h1y : phiA2Inv y 0 + phiA2Inv y 1 + phiA2Inv y 2 = 0 := phiA2Inv_inH2 y
        have h2v : v 0 + v 1 + v 2 = 0 := hv.1
        rw [hsub, phiA2_normSq _ (by simp only [InH2]; linarith)]
      linarith
  obtain ⟨rm, hrm_mem, hrm_max⟩ := Finset.exists_max_image C (fun r => r 0 - r 1) hCne
  let hA : Fin 3 → ℝ := ![(2 / 3 : ℝ), -(1 / 3), -(1 / 3)]
  let hB : Fin 3 → ℝ := ![(1 / 3 : ℝ), -(2 / 3), 1 / 3]
  have hhA : VoronoiA2 hA := (voronoiA2_iff_roots hA (by simp [InH2, hA]; ring)).mpr (by
    simp [hA]; norm_num)
  have hhB : VoronoiA2 hB := (voronoiA2_iff_roots hB (by simp [InH2, hB]; ring)).mpr (by
    simp [hB]; norm_num)
  let pA : Fin 3 → ℝ := fun i => rm i + hA i
  let pB : Fin 3 → ℝ := fun i => rm i + hB i
  have hpA_phi : VoronoiPhiA2 (fun i => pA i - s i) := (htile pA).mpr ⟨rm, hrm_mem, by
    convert hhA using 1; funext i; simp [pA]⟩
  have hpB_phi : VoronoiPhiA2 (fun i => pB i - s i) := (htile pB).mpr ⟨rm, hrm_mem, by
    convert hhB using 1; funext i; simp [pB]⟩
  let w : Fin 3 → ℝ := ![(1 : ℝ), -1, 0]
  let qtop : Fin 3 → ℝ := fun i => s i + w i
  have hqtop_phi : VoronoiPhiA2 (fun i => qtop i - s i) := by
    rw [hphi_vor _ (by simp [InH2, qtop, w])]
    convert hhB using 1
    funext i
    rcases fin3_cases i with rfl | rfl | rfl <;>
      simp only [phiA2Inv_0, phiA2Inv_1, phiA2Inv_2, qtop, w, hB,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] <;> norm_num
  obtain ⟨r', hr'_mem, hr'_V⟩ := (htile qtop).mp hqtop_phi
  have hr'_r := (voronoiA2_iff_roots _ hr'_V.1).mp hr'_V
  have hrm_ge : s 0 - s 1 + 1 ≤ rm 0 - rm 1 := by
    have h1 := (abs_le.mp hr'_r.1).2
    have h2 := hrm_max r' hr'_mem
    simp only [qtop, w, Matrix.cons_val_zero, Matrix.cons_val_one] at h1; linarith
  have huniq : ∀ p : Fin 3 → ℝ, VoronoiPhiA2 (fun i => p i - s i) →
      2 ≤ (p 0 - s 0) - (p 1 - s 1) → p 2 - s 2 = 0 := by
    intro p hp hge2
    have hu : VoronoiA2 (phiA2Inv (fun i => p i - s i)) := (hphi_vor _ hp.1).mp hp
    have hr := (voronoiA2_iff_roots _ hu.1).mp hu
    have h1 := (abs_le.mp hr.1).2
    have h2 := (abs_le.mp hr.2.1).1
    have hH := hp.1
    simp only [InH2] at hH
    simp only [phiA2Inv_0, phiA2Inv_1, phiA2Inv_2] at h1 h2
    linarith
  have hA0 : pA 2 - s 2 = 0 := huniq pA hpA_phi (by simp only [pA, hA, Matrix.cons_val_zero, Matrix.cons_val_one]; linarith)
  have hB0 : pB 2 - s 2 = 0 := huniq pB hpB_phi (by simp only [pB, hB, Matrix.cons_val_zero, Matrix.cons_val_one]; linarith)
  simp only [pA, pB, hA, hB, Matrix.cons_val] at hA0 hB0
  linarith

theorem A2_real_scaled_not_voronoi_reptile (α : ℝ) (hα : 1 < α)
    (s : Fin 3 → ℝ) (hs : InH2 s)
    (C : Finset (Fin 3 → ℝ)) (hCH : ∀ r ∈ C, InH2 r)
    (hdisj : ∀ r1 ∈ C, ∀ r2 ∈ C, r1 ≠ r2 →
      ∀ x : Fin 3 → ℝ, ¬ (StrictVoronoiA2 (fun i => x i - r1 i) ∧
                          StrictVoronoiA2 (fun i => x i - r2 i))) :
    ¬ (∀ x : Fin 3 → ℝ, VoronoiScaledA2 α (fun i => x i - s i) ↔
        ∃ r ∈ C, VoronoiA2 (fun i => x i - r i)) := by
  intro htile
  have hαpos : 0 < α := by linarith
  have hscaled_iff : ∀ u : Fin 3 → ℝ, InH2 u →
      (VoronoiScaledA2 α u ↔ (|u 0 - u 1| ≤ α ∧ |u 1 - u 2| ≤ α ∧ |u 2 - u 0| ≤ α)) := by
    intro u hu
    have huH : u 0 + u 1 + u 2 = 0 := hu
    have hu' : InH2 (fun i => u i / α) := by
      simp only [InH2]
      have : u 0 / α + u 1 / α + u 2 / α = (u 0 + u 1 + u 2) / α := by ring
      rw [this, huH, zero_div]
    have h1 : VoronoiScaledA2 α u ↔ VoronoiA2 (fun i => u i / α) := by
      constructor
      · rintro ⟨_, hV⟩
        refine ⟨hu', fun v hv => ?_⟩
        have h2 := hV (fun i => α * v i) ⟨v, hv, rfl⟩
        rw [normSq_le_distSq_iff] at h2 ⊢
        have hdot : dotR u (fun i => α * v i) = α ^ 2 * dotR (fun i => u i / α) v := by
          simp only [dotR, Fin.sum_univ_three]; field_simp [ne_of_gt hαpos]
        have hn : normSq (fun i => α * v i) = α ^ 2 * normSq v := by
          simp only [normSq, Fin.sum_univ_three]; ring
        rw [hdot, hn] at h2
        have hα2 : 0 < α ^ 2 := sq_pos_of_pos hαpos
        nlinarith only [hα2, h2]
      · rintro ⟨_, hV⟩
        refine ⟨hu, fun y hy => ?_⟩
        obtain ⟨v, hv, rfl⟩ := hy
        have h2 := hV v hv
        rw [normSq_le_distSq_iff] at h2 ⊢
        have hdot : dotR u (fun i => α * v i) = α ^ 2 * dotR (fun i => u i / α) v := by
          simp only [dotR, Fin.sum_univ_three]; field_simp [ne_of_gt hαpos]
        have hn : normSq (fun i => α * v i) = α ^ 2 * normSq v := by
          simp only [normSq, Fin.sum_univ_three]; ring
        rw [hdot, hn]
        have hα2 : 0 < α ^ 2 := sq_pos_of_pos hαpos
        nlinarith only [hα2, h2]
    rw [h1, voronoiA2_iff_roots _ hu']
    have hdiv : ∀ a b : ℝ, |a / α - b / α| ≤ 1 ↔ |a - b| ≤ α := fun a b => by
      rw [← sub_div, abs_div, abs_of_pos hαpos, div_le_one hαpos]
    simp only [hdiv]
  let ptE : ℝ → Fin 3 → ℝ := fun t => fun i => s i + ![α / 2 + t, -(α / 2) + t, -(2 * t)] i
  have hptE_in : ∀ t : ℝ, |t| ≤ α / 6 → VoronoiScaledA2 α (fun i => ptE t i - s i) := fun t ht => by
    have hH : InH2 (fun i => ptE t i - s i) := by simp [InH2, ptE]; ring
    rw [hscaled_iff _ hH]
    have ht' := abs_le.mp ht
    refine ⟨?_, ?_, ?_⟩
    · simp only [ptE, Matrix.cons_val_zero, Matrix.cons_val_one]
      rw [show s 0 + (α / 2 + t) - s 0 - (s 1 + (-(α / 2) + t) - s 1) = α by ring, abs_of_pos hαpos]
    · simp only [ptE, Matrix.cons_val_one, Matrix.cons_val]; rw [abs_le]; constructor <;> linarith
    · simp only [ptE, Matrix.cons_val_zero, Matrix.cons_val]; rw [abs_le]; constructor <;> linarith
  have htile_edge : ∀ r ∈ C, ∀ t : ℝ, VoronoiA2 (fun i => ptE t i - r i) →
      r 0 - r 1 = s 0 - s 1 + α - 1 ∧ |t + (r 2 - s 2) / 2| ≤ 1 / 6 := by
    intro r hr t hV
    have hrH : r 0 + r 1 + r 2 = 0 := hCH r hr
    have hsH : s 0 + s 1 + s 2 = 0 := hs
    let topR : Fin 3 → ℝ := fun i => r i + ![(1 / 2 : ℝ), -(1 / 2), 0] i
    have htopR_in : VoronoiA2 (fun i => topR i - r i) :=
      (voronoiA2_iff_roots _ (by simp [InH2, topR])).mpr (by simp [topR]; norm_num)
    have htopR_sc := (htile topR).mpr ⟨r, hr, htopR_in⟩
    have hsc_r := (hscaled_iff _ htopR_sc.1).mp htopR_sc
    have hupper : r 0 - r 1 ≤ s 0 - s 1 + α - 1 := by
      have := (abs_le.mp hsc_r.1).2
      simp only [topR, Matrix.cons_val_zero, Matrix.cons_val_one] at this; linarith
    have hV_r := (voronoiA2_iff_roots _ hV.1).mp hV
    have hlower : s 0 - s 1 + α - 1 ≤ r 0 - r 1 := by
      have := (abs_le.mp hV_r.1).2
      simp only [ptE, Matrix.cons_val_zero, Matrix.cons_val_one] at this; linarith
    have heq : r 0 - r 1 = s 0 - s 1 + α - 1 := le_antisymm hupper hlower
    have h12 := abs_le.mp hV_r.2.1
    have h20 := abs_le.mp hV_r.2.2
    simp only [ptE, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at h12 h20
    refine ⟨heq, abs_le.mpr ⟨by linarith, by linarith⟩⟩
  obtain ⟨r1, hr1_mem, hr1_V⟩ := (htile (ptE (-(α / 6)))).mp (hptE_in (-(α / 6)) (by rw [abs_neg, abs_of_pos (by linarith)]))
  obtain ⟨hr1_eq, hr1_int⟩ := htile_edge r1 hr1_mem (-(α / 6)) hr1_V
  let c1 : ℝ := -(r1 2 - s 2) / 2
  let tR : ℝ := c1 + 1 / 6
  have htR_ge : -(α / 6) ≤ tR := by have := abs_le.mp hr1_int; dsimp only [c1, tR]; linarith
  have htR_lt : tR < α / 6 := by have := abs_le.mp hr1_int; dsimp only [c1, tR]; linarith
  classical
  let C_after : Finset (Fin 3 → ℝ) :=
    C.filter (fun r => r ≠ r1 ∧ r 0 - r 1 = s 0 - s 1 + α - 1 ∧
      tR < -(r 2 - s 2) / 2 + 1 / 6)
  have hex_r2 : ∃ r2 ∈ C, r2 ≠ r1 ∧ r2 0 - r2 1 = s 0 - s 1 + α - 1 ∧
      |tR + (r2 2 - s 2) / 2| ≤ 1 / 6 := by
    by_contra hno
    push Not at hno
    have hgap : ∀ r ∈ C_after, tR < -(r 2 - s 2) / 2 - 1 / 6 := by
      intro r hr
      simp only [C_after, Finset.mem_filter] at hr
      have hnotle := hno r hr.1 hr.2.1 hr.2.2.1
      rw [lt_abs] at hnotle
      rcases hnotle with h | h <;> linarith
    have hex_t : ∃ t_test : ℝ, tR < t_test ∧ t_test < α / 6 ∧
        ∀ r ∈ C_after, t_test < -(r 2 - s 2) / 2 - 1 / 6 := by
      by_cases hne : C_after.Nonempty
      · obtain ⟨rmin, hrmin_mem, hrmin_le⟩ :=
          Finset.exists_min_image C_after (fun r => -(r 2 - s 2) / 2 - 1 / 6) hne
        let m := min (α / 6) (-(rmin 2 - s 2) / 2 - 1 / 6)
        have hm_gt : tR < m := lt_min htR_lt (hgap rmin hrmin_mem)
        have hm_le_a : m ≤ α / 6 := min_le_left _ _
        have hm_le_r : m ≤ -(rmin 2 - s 2) / 2 - 1 / 6 := min_le_right _ _
        refine ⟨(tR + m) / 2, by linarith, by linarith, fun r hr => ?_⟩
        have h2 := hrmin_le r hr
        linarith
      · exact ⟨(tR + α / 6) / 2, by linarith, by linarith, fun r hr => (hne ⟨r, hr⟩).elim⟩
    obtain ⟨t_test, ht1, ht2, ht3⟩ := hex_t
    have ht_abs : |t_test| ≤ α / 6 := abs_le.mpr ⟨by linarith, by linarith⟩
    obtain ⟨r, hr_mem, hr_V⟩ := (htile (ptE t_test)).mp (hptE_in t_test ht_abs)
    obtain ⟨hr_eq, hr_int⟩ := htile_edge r hr_mem t_test hr_V
    have hr_ne1 : r ≠ r1 := by
      intro heq; subst heq
      have := (abs_le.mp hr_int).2; dsimp only [c1, tR] at ht1; linarith
    have hr_in : r ∈ C_after := by
      simp only [C_after, Finset.mem_filter]
      have := (abs_le.mp hr_int).2
      exact ⟨hr_mem, hr_ne1, hr_eq, by linarith⟩
    have hlt := ht3 r hr_in
    have := (abs_le.mp hr_int).1
    linarith
  obtain ⟨r2, hr2_mem, hr2_ne1, hr2_eq, hr2_int⟩ := hex_r2
  let q : Fin 3 → ℝ := fun i => ptE tR i - ![(1 / 6 : ℝ), -(1 / 6), 0] i
  have hstrict_at : ∀ r ∈ C, r 0 - r 1 = s 0 - s 1 + α - 1 → |tR + (r 2 - s 2) / 2| ≤ 1 / 6 →
      StrictVoronoiA2 (fun i => q i - r i) := by
    intro r hr heq hint
    have hrH : r 0 + r 1 + r 2 = 0 := hCH r hr
    have hsH : s 0 + s 1 + s 2 = 0 := hs
    have hi := abs_le.mp hint
    refine strictVoronoiA2_of_roots _ (by simp [InH2, q, ptE]; linarith) ?_ ?_ ?_
    · rw [abs_lt]; simp only [q, ptE, Matrix.cons_val_zero, Matrix.cons_val_one]; constructor <;> linarith
    · rw [abs_lt]; simp only [q, ptE, Matrix.cons_val_one, Matrix.cons_val]; constructor <;> linarith
    · rw [abs_lt]; simp only [q, ptE, Matrix.cons_val_zero, Matrix.cons_val]; constructor <;> linarith
  have hq1 : StrictVoronoiA2 (fun i => q i - r1 i) :=
    hstrict_at r1 hr1_mem hr1_eq (by
      have : tR + (r1 2 - s 2) / 2 = 1 / 6 := by dsimp only [c1, tR]; ring
      rw [this]; norm_num)
  have hq2 : StrictVoronoiA2 (fun i => q i - r2 i) :=
    hstrict_at r2 hr2_mem hr2_eq hr2_int
  exact hdisj r1 hr1_mem r2 hr2_mem hr2_ne1.symm q ⟨hq1, hq2⟩

/-! ### Part B: Full-`ℝ^{32}` `BW_32` and `L_5` via Exact `GF(32)` & `phi32` Similarity -/

def gf32Mul (a b : Fin 32) : Fin 32 :=
  let av := a.val
  let bv := b.val
  let p0 := if (bv &&& 1) != 0 then av else 0
  let p1 := if (bv &&& 2) != 0 then av <<< 1 else 0
  let p2 := if (bv &&& 4) != 0 then av <<< 2 else 0
  let p3 := if (bv &&& 8) != 0 then av <<< 3 else 0
  let p4 := if (bv &&& 16) != 0 then av <<< 4 else 0
  let r0 := p0 ^^^ p1 ^^^ p2 ^^^ p3 ^^^ p4
  let r1 := if (r0 &&& 256) != 0 then r0 ^^^ (37 <<< 3) else r0
  let r2 := if (r1 &&& 128) != 0 then r1 ^^^ (37 <<< 2) else r1
  let r3 := if (r2 &&& 64) != 0 then r2 ^^^ (37 <<< 1) else r2
  let r4 := if (r3 &&& 32) != 0 then r3 ^^^ 37 else r3
  ⟨r4 % 32, Nat.mod_lt _ (by decide)⟩

def gf32Add (a b : Fin 32) : Fin 32 :=
  ⟨(a.val ^^^ b.val) % 32, Nat.mod_lt _ (by decide)⟩

def gf32Cube (a : Fin 32) : Fin 32 :=
  gf32Mul a (gf32Mul a a)

def gf32Sum (f : Fin 32 → Fin 32) : Fin 32 :=
  (List.finRange 32).foldl (fun acc x => gf32Add acc (f x)) ⟨0, by decide⟩

def xorSum32 (b : Fin 32 → Bool) : Bool :=
  (List.finRange 32).foldl (fun acc x => xor acc (b x)) false

def InEBCH32 (b : Fin 32 → Bool) : Prop :=
  xorSum32 b = false ∧
  gf32Sum (fun x => if b x then x else ⟨0, by decide⟩) = ⟨0, by decide⟩ ∧
  gf32Sum (fun x => if b x then gf32Cube x else ⟨0, by decide⟩) = ⟨0, by decide⟩

def anf32 (b : Fin 32 → Bool) (mask : Fin 32) : Bool :=
  (List.finRange 32).foldl
    (fun acc x => if (x.val &&& mask.val) == x.val then xor acc (b x) else acc) false

def popcount5 (n : Nat) : Nat :=
  (n &&& 1) + ((n >>> 1) &&& 1) + ((n >>> 2) &&& 1) + ((n >>> 3) &&& 1) + ((n >>> 4) &&& 1)

def InRM25 (b : Fin 32 → Bool) : Prop :=
  ∀ mask : Fin 32, 3 ≤ popcount5 mask.val → anf32 b mask = false

def InL5 (x : Fin 32 → ℝ) : Prop :=
  ∃ (z : Fin 32 → ℤ) (h : ℤ),
    (h = 0 ∨ h = 1) ∧
    (∀ i : Fin 32, x i = (z i : ℝ)) ∧
    (∀ i : Fin 32, z i % 2 = h) ∧
    InEBCH32 (fun i => decide (((z i - h) / 2) % 2 = 1)) ∧
    (∑ i : Fin 32, z i) % 8 = 0

def InBW32 (x : Fin 32 → ℝ) : Prop :=
  ∃ (z : Fin 32 → ℤ) (h : ℤ),
    (h = 0 ∨ h = 1) ∧
    (∀ i : Fin 32, x i = (z i : ℝ)) ∧
    (∀ i : Fin 32, z i % 2 = h) ∧
    InRM25 (fun i => decide (((z i - h) / 2) % 2 = 1)) ∧
    (∑ i : Fin 32, z i) % 8 = 0

def phi32 (x : Fin 32 → ℝ) : Fin 32 → ℝ :=
  fun i =>
    let k := i.val / 2
    let e0 : Fin 32 := ⟨2 * k, by omega⟩
    let e1 : Fin 32 := ⟨2 * k + 1, by omega⟩
    if i.val % 2 = 0 then x e0 - x e1 else x e0 + x e1

def InPhi32L5 (y : Fin 32 → ℝ) : Prop :=
  ∃ x : Fin 32 → ℝ, InL5 x ∧ phi32 x = y

def InPhi32BW32 (y : Fin 32 → ℝ) : Prop :=
  ∃ x : Fin 32 → ℝ, InBW32 x ∧ phi32 x = y

/-! #### Elementary `GF(32)` Axioms (discharged purely in kernel by `decide`) -/

private lemma gf32Add_comm : ∀ a b : Fin 32, gf32Add a b = gf32Add b a := by decide
private lemma gf32Add_val (a b : Fin 32) : (gf32Add a b).val = a.val ^^^ b.val := by
  have hlt : a.val ^^^ b.val < 32 := by
    have : ∀ x y : Fin 32, x.val ^^^ y.val < 32 := by decide
    exact this a b
  simp only [gf32Add, Nat.mod_eq_of_lt hlt]
private lemma gf32Add_assoc (a b c : Fin 32) :
    gf32Add (gf32Add a b) c = gf32Add a (gf32Add b c) := by
  ext; simp only [gf32Add_val, Nat.xor_assoc]
private lemma gf32Add_zero : ∀ a : Fin 32, gf32Add a ⟨0, by decide⟩ = a := by decide
private lemma gf32Zero_add : ∀ a : Fin 32, gf32Add ⟨0, by decide⟩ a = a := by decide
private lemma gf32Add_self : ∀ a : Fin 32, gf32Add a a = ⟨0, by decide⟩ := by decide
private lemma gf32Add_eq_zero_iff : ∀ a b : Fin 32, gf32Add a b = ⟨0, by decide⟩ ↔ a = b := by decide

private lemma gf32Mul_bit_decomp : ∀ a b : Fin 32,
    gf32Mul a b =
      gf32Add
        (gf32Add
          (gf32Add
            (gf32Add
              (if (b.val &&& 1) != 0 then gf32Mul a ⟨1, by decide⟩ else ⟨0, by decide⟩)
              (if (b.val &&& 2) != 0 then gf32Mul a ⟨2, by decide⟩ else ⟨0, by decide⟩))
            (if (b.val &&& 4) != 0 then gf32Mul a ⟨4, by decide⟩ else ⟨0, by decide⟩))
          (if (b.val &&& 8) != 0 then gf32Mul a ⟨8, by decide⟩ else ⟨0, by decide⟩))
        (if (b.val &&& 16) != 0 then gf32Mul a ⟨16, by decide⟩ else ⟨0, by decide⟩) := by
  decide

private lemma gf32_bit_xor_if (c : Fin 32) (b1 b2 : Bool) :
    (if xor b1 b2 then c else ⟨0, by decide⟩) =
      gf32Add (if b1 then c else ⟨0, by decide⟩) (if b2 then c else ⟨0, by decide⟩) := by
  cases b1 <;> cases b2 <;> simp only [Bool.xor_false, Bool.false_xor, Bool.xor_self, Bool.false_eq_true, ↓reduceIte]
  · exact (gf32Add_zero _).symm
  · exact (gf32Zero_add c).symm
  · exact (gf32Add_zero c).symm
  · exact (gf32Add_self c).symm

private lemma gf32_bit_test_xor : ∀ x y : Fin 32,
    (((gf32Add x y).val &&& 1) != 0) = xor ((x.val &&& 1) != 0) ((y.val &&& 1) != 0) ∧
    (((gf32Add x y).val &&& 2) != 0) = xor ((x.val &&& 2) != 0) ((y.val &&& 2) != 0) ∧
    (((gf32Add x y).val &&& 4) != 0) = xor ((x.val &&& 4) != 0) ((y.val &&& 4) != 0) ∧
    (((gf32Add x y).val &&& 8) != 0) = xor ((x.val &&& 8) != 0) ((y.val &&& 8) != 0) ∧
    (((gf32Add x y).val &&& 16) != 0) = xor ((x.val &&& 16) != 0) ((y.val &&& 16) != 0) := by
  decide

private lemma gf32Add_four_shuffle (p q r s : Fin 32) :
    gf32Add (gf32Add p q) (gf32Add r s) = gf32Add (gf32Add p r) (gf32Add q s) := by
  ext; simp only [gf32Add_val]
  calc (p.val ^^^ q.val) ^^^ (r.val ^^^ s.val)
      = p.val ^^^ (q.val ^^^ (r.val ^^^ s.val)) := by rw [Nat.xor_assoc]
    _ = p.val ^^^ (r.val ^^^ (q.val ^^^ s.val)) := by rw [← Nat.xor_assoc q.val, Nat.xor_comm q.val r.val, Nat.xor_assoc]
    _ = (p.val ^^^ r.val) ^^^ (q.val ^^^ s.val) := by rw [Nat.xor_assoc]

private lemma gf32Mul_add_right (a x y : Fin 32) :
    gf32Mul a (gf32Add x y) = gf32Add (gf32Mul a x) (gf32Mul a y) := by
  rw [gf32Mul_bit_decomp a (gf32Add x y), gf32Mul_bit_decomp a x, gf32Mul_bit_decomp a y]
  obtain ⟨h1, h2, h4, h8, h16⟩ := gf32_bit_test_xor x y
  rw [h1, h2, h4, h8, h16]
  simp_rw [gf32_bit_xor_if]
  ext; simp only [gf32Add_val]; ac_rfl

private lemma gf32_cube_expand : ∀ a x : Fin 32,
    gf32Cube (gf32Add a x) =
      gf32Add (gf32Cube a)
        (gf32Add (gf32Mul (gf32Mul a a) x)
          (gf32Add (gf32Mul a (gf32Mul x x)) (gf32Cube x))) := by
  decide

private lemma gf32_sq_add : ∀ a b : Fin 32,
    gf32Mul (gf32Add a b) (gf32Add a b) = gf32Add (gf32Mul a a) (gf32Mul b b) := by decide

private lemma gf32_two_distinct_cubes_ne_zero : ∀ u v : Fin 32,
    u ≠ ⟨0, by decide⟩ → v ≠ ⟨0, by decide⟩ → u ≠ v →
      gf32Add (gf32Add (gf32Cube u) (gf32Cube v)) (gf32Cube (gf32Add u v)) ≠ ⟨0, by decide⟩ := by
  decide

/-- Exact char-2 Vandermonde/cube identity on `GF(32)`:
    if `a, b, c` are pairwise distinct, then `a^3 + b^3 + c^3 + (a + b + c)^3 ≠ 0`!
    Proved with zero `32^3` enumeration via translation-invariance `(a, a+u, a+u+v, a+v)`. -/
private lemma gf32_four_distinct_cubes_ne_zero
    (a b c : Fin 32) (hab : a ≠ b) (hbc : b ≠ c) (hac : a ≠ c) :
    gf32Add (gf32Add (gf32Add (gf32Cube a) (gf32Cube b)) (gf32Cube c))
      (gf32Cube (gf32Add (gf32Add a b) c)) ≠ ⟨0, by decide⟩ := by
  let u : Fin 32 := gf32Add a b
  let v : Fin 32 := gf32Add a c
  have hu0 : u ≠ ⟨0, by decide⟩ := fun h => hab ((gf32Add_eq_zero_iff a b).mp h)
  have hv0 : v ≠ ⟨0, by decide⟩ := fun h => hac ((gf32Add_eq_zero_iff a c).mp h)
  have huv : u ≠ v := fun h => hbc (by
    have h1 : gf32Add u v = ⟨0, by decide⟩ := (gf32Add_eq_zero_iff u v).mpr h
    have h2 : gf32Add u v = gf32Add b c := by
      simp only [u, v]
      rw [gf32Add_four_shuffle, gf32Add_self, gf32Zero_add]
    rw [h2] at h1
    exact (gf32Add_eq_zero_iff b c).mp h1)
  have hb_eq : b = gf32Add a u := by simp only [u, ← gf32Add_assoc, gf32Add_self, gf32Zero_add]
  have hc_eq : c = gf32Add a v := by simp only [v, ← gf32Add_assoc, gf32Add_self, gf32Zero_add]
  have habc_eq : gf32Add (gf32Add a b) c = gf32Add a (gf32Add u v) := by
    rw [hb_eq, hc_eq]
    ext; simp only [gf32Add_val]
    have h1 : a.val ^^^ (a.val ^^^ u.val) = u.val := by rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    rw [h1, ← Nat.xor_assoc, Nat.xor_comm u.val a.val, Nat.xor_assoc]
  rw [habc_eq, hb_eq, hc_eq, gf32_cube_expand a u, gf32_cube_expand a v,
      gf32_cube_expand a (gf32Add u v),
      gf32Mul_add_right (gf32Mul a a) u v, gf32_sq_add u v,
      gf32Mul_add_right a (gf32Mul u u) (gf32Mul v v)]
  intro heq
  apply gf32_two_distinct_cubes_ne_zero u v hu0 hv0 huv
  rw [← heq]
  symm
  ext; simp only [gf32Add_val]
  set A := (gf32Cube a).val
  set X1 := (gf32Mul (gf32Mul a a) u).val
  set Y1 := (gf32Mul a (gf32Mul u u)).val
  set U := (gf32Cube u).val
  set X2 := (gf32Mul (gf32Mul a a) v).val
  set Y2 := (gf32Mul a (gf32Mul v v)).val
  set V := (gf32Cube v).val
  set W := (gf32Cube (gf32Add u v)).val
  calc _ = (A ^^^ A) ^^^ ((A ^^^ A) ^^^ ((X1 ^^^ X1) ^^^ ((X2 ^^^ X2) ^^^
            ((Y1 ^^^ Y1) ^^^ ((Y2 ^^^ Y2) ^^^ ((U ^^^ V) ^^^ W)))))) := by ac_rfl
    _ = (U ^^^ V) ^^^ W := by simp only [Nat.xor_self, Nat.zero_xor]

/-- Frobenius pair identity in `GF(32)`: for every `k : Fin 16`,
    `(2k)^3 + (2k+1)^3 = (2k)^2 + (2k) + 1 = (2k+1)^2 + (2k+1) + 1`! -/
private lemma gf32_pair_cube_eq : ∀ k : Fin 16,
    let e0 : Fin 32 := ⟨2 * k.val, by omega⟩
    let e1 : Fin 32 := ⟨2 * k.val + 1, by omega⟩
    gf32Add (gf32Cube e0) (gf32Cube e1) = gf32Add (gf32Add (gf32Mul e0 e0) e0) ⟨1, by decide⟩ ∧
    gf32Add (gf32Cube e0) (gf32Cube e1) = gf32Add (gf32Add (gf32Mul e1 e1) e1) ⟨1, by decide⟩ := by
  decide

private lemma gf32_pair_xor_one : ∀ k : Fin 16,
    gf32Add ⟨2 * k.val, by omega⟩ ⟨2 * k.val + 1, by omega⟩ = ⟨1, by decide⟩ := by decide

private lemma gf32_sum_odd_x :
    gf32Sum (fun x => if x.val % 2 = 1 then x else ⟨0, by decide⟩) = ⟨0, by decide⟩ := by decide

private lemma gf32_sum_odd_cube :
    gf32Sum (fun x => if x.val % 2 = 1 then gf32Cube x else ⟨0, by decide⟩) = ⟨0, by decide⟩ := by decide

/-- Helper: foldl-linearity of `gf32Sum` and `xorSum32`. -/
private lemma foldl_gf32Add_shift (l : List (Fin 32)) (f : Fin 32 → Fin 32) (init : Fin 32) :
    l.foldl (fun acc x => gf32Add acc (f x)) init =
      gf32Add init (l.foldl (fun acc x => gf32Add acc (f x)) ⟨0, by decide⟩) := by
  induction l generalizing init with
  | nil => exact (gf32Add_zero init).symm
  | cons a t ih =>
    simp only [List.foldl_cons]
    rw [ih (gf32Add init (f a)), ih (gf32Add ⟨0, by decide⟩ (f a)), gf32Zero_add, gf32Add_assoc]

private lemma foldl_xor_shift (l : List (Fin 32)) (f : Fin 32 → Bool) (init : Bool) :
    l.foldl (fun acc x => xor acc (f x)) init =
      xor init (l.foldl (fun acc x => xor acc (f x)) false) := by
  induction l generalizing init with
  | nil => cases init <;> rfl
  | cons a t ih =>
    simp only [List.foldl_cons, Bool.false_xor]
    rw [ih (xor init (f a)), ih (f a), Bool.xor_assoc]

private lemma gf32Sum_add (f g : Fin 32 → Fin 32) :
    gf32Sum (fun x => gf32Add (f x) (g x)) = gf32Add (gf32Sum f) (gf32Sum g) := by
  suffices ∀ l : List (Fin 32),
      l.foldl (fun acc x => gf32Add acc (gf32Add (f x) (g x))) ⟨0, by decide⟩ =
      gf32Add (l.foldl (fun acc x => gf32Add acc (f x)) ⟨0, by decide⟩)
              (l.foldl (fun acc x => gf32Add acc (g x)) ⟨0, by decide⟩) from this (List.finRange 32)
  intro l; induction l with
  | nil => exact (gf32Add_zero ⟨0, by decide⟩).symm
  | cons a t ih =>
    simp only [List.foldl_cons, gf32Zero_add]
    rw [foldl_gf32Add_shift t (fun x => gf32Add (f x) (g x)),
        foldl_gf32Add_shift t f, foldl_gf32Add_shift t g, ih]
    rw [gf32Add_assoc, gf32Add_assoc]
    congr 1
    rw [← gf32Add_assoc (g a), gf32Add_comm (g a), gf32Add_assoc]

private lemma gf32Sum_sq (f : Fin 32 → Fin 32) :
    gf32Sum (fun x => gf32Mul (f x) (f x)) = gf32Mul (gf32Sum f) (gf32Sum f) := by
  suffices ∀ l : List (Fin 32),
      l.foldl (fun acc x => gf32Add acc (gf32Mul (f x) (f x))) ⟨0, by decide⟩ =
      gf32Mul (l.foldl (fun acc x => gf32Add acc (f x)) ⟨0, by decide⟩)
              (l.foldl (fun acc x => gf32Add acc (f x)) ⟨0, by decide⟩) from this (List.finRange 32)
  intro l; induction l with
  | nil => exact (by decide : gf32Mul ⟨0, by decide⟩ ⟨0, by decide⟩ = ⟨0, by decide⟩).symm
  | cons a t ih =>
    simp only [List.foldl_cons, gf32Zero_add]
    rw [foldl_gf32Add_shift t (fun x => gf32Mul (f x) (f x)), foldl_gf32Add_shift t f, ih, gf32_sq_add]

private lemma xorSum32_eq_card_mod2 (b : Fin 32 → Bool) :
    xorSum32 b = decide ((Finset.univ.filter (fun x : Fin 32 => b x = true)).card % 2 = 1) := by
  -- Prove for any nodup list `l : List (Fin 32)`
  suffices ∀ l : List (Fin 32), l.Nodup →
      l.foldl (fun acc x => xor acc (b x)) false =
      decide ((l.filter (fun x => b x)).length % 2 = 1) by
    have h := this (List.finRange 32) (List.nodup_finRange 32)
    have hlen : ((List.finRange 32).filter (fun x => b x)).length =
        (Finset.univ.filter (fun x : Fin 32 => b x = true)).card := by
      have h1 : (Finset.univ.filter (fun x : Fin 32 => b x = true)) =
          ((List.finRange 32).filter (fun x => b x)).toFinset := by
        ext x; simp
      rw [h1, List.toFinset_card_of_nodup ((List.nodup_finRange 32).filter _)]
    rw [← hlen]; exact h
  intro l hnd; induction l with
  | nil => rfl
  | cons a t ih =>
    simp only [List.foldl_cons, Bool.false_xor]
    rw [foldl_xor_shift t b (b a), ih (List.nodup_cons.mp hnd).2]
    cases hba : b a
    · simp [hba]
    · simp only [List.filter_cons, hba, ↓reduceIte, List.length_cons, Bool.true_xor]
      rcases Nat.mod_two_eq_zero_or_one (List.filter (fun x => b x) t).length with h | h
      · have h1 : ((List.filter (fun x => b x) t).length + 1) % 2 = 1 := by omega
        simp [h, h1]
      · have h1 : ((List.filter (fun x => b x) t).length + 1) % 2 = 0 := by omega
        simp [h, h1]

private lemma gf32Sum_eq_fold_filter (b : Fin 32 → Bool) (f : Fin 32 → Fin 32) :
    gf32Sum (fun x => if b x then f x else ⟨0, by decide⟩) =
      ((List.finRange 32).filter (fun x => b x)).foldl (fun acc x => gf32Add acc (f x)) ⟨0, by decide⟩ := by
  suffices ∀ l : List (Fin 32), ∀ init : Fin 32,
      l.foldl (fun acc x => gf32Add acc (if b x then f x else ⟨0, by decide⟩)) init =
      (l.filter (fun x => b x)).foldl (fun acc x => gf32Add acc (f x)) init from
    this (List.finRange 32) ⟨0, by decide⟩
  intro l; induction l with
  | nil => intro init; rfl
  | cons a t ih =>
    intro init
    cases hba : b a
    · rw [List.foldl_cons, List.filter_cons, hba]
      simp only [Bool.false_eq_true, ↓reduceIte, gf32Add_zero]
      exact ih init
    · rw [List.foldl_cons, List.filter_cons, hba]
      simp only [↓reduceIte]
      exact ih (gf32Add init (f a))

/-- **Exact Algebraic Proof of `d_min(eBCH[32, 21, 6]) ≥ 6` (zero 2M-codeword enumeration!):** -/
theorem ebch32_min_weight_ge_6 (b : Fin 32 → Bool) (hb : InEBCH32 b)
    (hnz : ∃ x : Fin 32, b x = true) :
    6 ≤ (Finset.univ.filter (fun x : Fin 32 => b x = true)).card := by
  obtain ⟨hpar, hlin, hcub⟩ := hb
  have heven : (Finset.univ.filter (fun x : Fin 32 => b x = true)).card % 2 = 0 := by
    rw [xorSum32_eq_card_mod2] at hpar
    have : ¬ ((Finset.univ.filter (fun x : Fin 32 => b x = true)).card % 2 = 1) := by
      simpa using hpar
    omega
  rw [gf32Sum_eq_fold_filter] at hlin hcub
  set L := (List.finRange 32).filter (fun x => b x)
  have hL_nd : L.Nodup := (List.nodup_finRange 32).filter _
  have hL_len : L.length = (Finset.univ.filter (fun x : Fin 32 => b x = true)).card := by
    have h1 : (Finset.univ.filter (fun x : Fin 32 => b x = true)) = L.toFinset := by
      ext x; simp [L]
    rw [h1, List.toFinset_card_of_nodup hL_nd]
  have hpos : 0 < L.length := by
    rw [hL_len]; exact Finset.card_pos.mpr ⟨Classical.choose hnz, by
      simp [Classical.choose_spec hnz]⟩
  by_contra hlt6
  have hcases : L.length = 2 ∨ L.length = 4 := by omega
  rcases hcases with h2 | h4
  · -- Weight 2: `L = [a, c]` with `a ≠ c`, `a + c = 0 ⇒ a = c`, contradiction!
    rcases List.length_eq_two.mp h2 with ⟨a, c, hLeq⟩
    rw [hLeq] at hL_nd hlin
    have hne : a ≠ c := by simp [List.nodup_cons] at hL_nd; exact hL_nd
    simp only [List.foldl_cons, List.foldl_nil, gf32Zero_add] at hlin
    exact hne ((gf32Add_eq_zero_iff a c).mp hlin)
  · -- Weight 4: `L = [x0, x1, x2, x3]` pairwise distinct, `x3 = x0 + x1 + x2`, contradicting `gf32_four_distinct_cubes_ne_zero`!
    rcases List.length_eq_four.mp h4 with ⟨x0, x1, x2, x3, hLeq⟩
    rw [hLeq] at hL_nd hlin hcub
    simp only [List.nodup_cons, List.mem_cons, not_or, List.not_mem_nil, not_false_eq_true, and_true] at hL_nd
    obtain ⟨⟨h01, h02, _⟩, ⟨h12, _⟩, _, _⟩ := hL_nd
    simp only [List.foldl_cons, List.foldl_nil, gf32Zero_add] at hlin hcub
    have hx3 : x3 = gf32Add (gf32Add x0 x1) x2 :=
      ((gf32Add_eq_zero_iff _ _).mp hlin).symm
    rw [hx3] at hcub
    exact gf32_four_distinct_cubes_ne_zero x0 x1 x2 h01 h12 h02 hcub

/-- Exact Möbius inversion on `Fin 32`: for any `b, f : Fin 32 → Bool`,
    `xorSum32 (fun x => b x && f x) = xorSum32 (fun y => anf32 b y && dualAnf f y)`. -/
private def dualAnf32 (f : Fin 32 → Bool) (y : Fin 32) : Bool :=
  (List.finRange 32).foldl
    (fun acc x => if (x.val &&& y.val) == y.val then xor acc (f x) else acc) false

private lemma bit_submask_involutive (x z : Fin 32) :
    (List.finRange 32).foldl
      (fun acc y => if (x.val &&& y.val) == y.val && (y.val &&& z.val) == z.val then xor acc true else acc) false =
    decide (x = z) := by
  revert x z; decide

/-- All 11 bit-projections of `(1, x, x^3)` in `GF(32)` have algebraic degree `≤ 2` (`dualAnf = false` for `pop5 ≤ 2`). -/
private def cubeBitMask : Fin 5 → Nat
  | ⟨0, _⟩ => 4240463466
  | ⟨1, _⟩ => 763833720
  | ⟨2, _⟩ => 2991450344
  | ⟨3, _⟩ => 2526622524
  | ⟨4, _⟩ => 3405161312

private lemma gf32Cube_bit_eq_mask (r : Fin 5) :
    (fun x : Fin 32 => (((gf32Cube x).val >>> r.val) &&& 1) != 0) =
    (fun x : Fin 32 => (((cubeBitMask r >>> x.val) &&& 1) != 0)) := by
  funext x
  have h5 : ∀ r' : Fin 5, r' = 0 ∨ r' = 1 ∨ r' = 2 ∨ r' = 3 ∨ r' = 4 := by decide
  rcases h5 r with rfl | rfl | rfl | rfl | rfl
  · exact (by decide : ∀ x' : Fin 32, ((((gf32Cube x').val >>> (0 : Fin 5).val) &&& 1) != 0) = (((cubeBitMask 0 >>> x'.val) &&& 1) != 0)) x
  · exact (by decide : ∀ x' : Fin 32, ((((gf32Cube x').val >>> (1 : Fin 5).val) &&& 1) != 0) = (((cubeBitMask 1 >>> x'.val) &&& 1) != 0)) x
  · exact (by decide : ∀ x' : Fin 32, ((((gf32Cube x').val >>> (2 : Fin 5).val) &&& 1) != 0) = (((cubeBitMask 2 >>> x'.val) &&& 1) != 0)) x
  · exact (by decide : ∀ x' : Fin 32, ((((gf32Cube x').val >>> (3 : Fin 5).val) &&& 1) != 0) = (((cubeBitMask 3 >>> x'.val) &&& 1) != 0)) x
  · exact (by decide : ∀ x' : Fin 32, ((((gf32Cube x').val >>> (4 : Fin 5).val) &&& 1) != 0) = (((cubeBitMask 4 >>> x'.val) &&& 1) != 0)) x

private lemma ebch_checks_deg_le_2 :
    (∀ y : Fin 32, popcount5 y.val ≤ 2 → dualAnf32 (fun _ => true) y = false) ∧
    (∀ r : Fin 5, ∀ y : Fin 32, popcount5 y.val ≤ 2 →
      dualAnf32 (fun x => ((x.val >>> r.val) &&& 1) != 0) y = false) ∧
    (∀ r : Fin 5, ∀ y : Fin 32, popcount5 y.val ≤ 2 →
      dualAnf32 (fun x => (((gf32Cube x).val >>> r.val) &&& 1) != 0) y = false) := by
  have h5 : ∀ r : Fin 5, r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 ∨ r = 4 := by decide
  refine ⟨by decide, fun r => ?_, fun r => ?_⟩
  · rcases h5 r with rfl | rfl | rfl | rfl | rfl <;> decide
  · rw [gf32Cube_bit_eq_mask r]
    rcases h5 r with rfl | rfl | rfl | rfl | rfl <;> decide

private lemma xorSum32_swap (g : Fin 32 → Fin 32 → Bool) :
    xorSum32 (fun x => xorSum32 (fun y => g x y)) =
    xorSum32 (fun y => xorSum32 (fun x => g x y)) := by
  -- Prove for arbitrary lists `l1, l2 : List (Fin 32)` by induction on `l1`
  have hadd : ∀ (l : List (Fin 32)) (f1 f2 : Fin 32 → Bool),
      l.foldl (fun acc y => xor acc (xor (f1 y) (f2 y))) false =
      xor (l.foldl (fun acc y => xor acc (f1 y)) false)
          (l.foldl (fun acc y => xor acc (f2 y)) false) := by
    intro l f1 f2; induction l with
    | nil => rfl
    | cons a t ih =>
      simp only [List.foldl_cons, Bool.false_xor]
      rw [foldl_xor_shift t (fun y => xor (f1 y) (f2 y)), foldl_xor_shift t f1, foldl_xor_shift t f2, ih]
      cases f1 a <;> cases f2 a <;>
        cases t.foldl (fun acc y => xor acc (f1 y)) false <;>
        cases t.foldl (fun acc y => xor acc (f2 y)) false <;> rfl
  have hzero : ∀ l : List (Fin 32), l.foldl (fun acc _ => xor acc false) false = false := by
    intro l; induction l with
    | nil => rfl
    | cons _ _ _ => simp [List.foldl_cons]
  suffices ∀ l1 l2 : List (Fin 32),
      l1.foldl (fun acc x => xor acc (l2.foldl (fun a y => xor a (g x y)) false)) false =
      l2.foldl (fun acc y => xor acc (l1.foldl (fun a x => xor a (g x y)) false)) false from
    this (List.finRange 32) (List.finRange 32)
  intro l1 l2; induction l1 with
  | nil => simp
  | cons a t ih =>
    simp only [List.foldl_cons, Bool.false_xor]
    rw [foldl_xor_shift t (fun x => l2.foldl (fun a y => xor a (g x y)) false), ih]
    have hshift : ∀ y : Fin 32,
        t.foldl (fun acc x => xor acc (g x y)) (g a y) =
        xor (g a y) (t.foldl (fun acc x => xor acc (g x y)) false) :=
      fun y => foldl_xor_shift t (fun x => g x y) (g a y)
    simp_rw [hshift]
    rw [hadd l2 (fun y => g a y) (fun y => t.foldl (fun acc x => xor acc (g x y)) false)]

private lemma xorSum32_and_eq_mobius (b f : Fin 32 → Bool) :
    xorSum32 (fun x => b x && f x) = xorSum32 (fun y => anf32 b y && dualAnf32 f y) := by
  -- Express both sides as `xorSum32 (fun x => xorSum32 (fun y => ...))`
  have h_anf : ∀ y, anf32 b y = xorSum32 (fun z => if (z.val &&& y.val) == z.val then b z else false) := by
    intro y; unfold anf32 xorSum32
    suffices ∀ l : List (Fin 32), ∀ init : Bool,
        l.foldl (fun acc x => if (x.val &&& y.val) == x.val then xor acc (b x) else acc) init =
        l.foldl (fun acc x => xor acc (if (x.val &&& y.val) == x.val then b x else false)) init from
      this (List.finRange 32) false
    intro l; induction l with
    | nil => intro init; rfl
    | cons a t ih =>
      intro init; simp only [List.foldl_cons]
      by_cases h : ((a.val &&& y.val) == a.val) = true
      · simp only [h, ↓reduceIte]; simpa using ih (xor init (b a))
      · simp only [h]; simpa using ih init
  have h_dual : ∀ y, dualAnf32 f y = xorSum32 (fun x => if (x.val &&& y.val) == y.val then f x else false) := by
    intro y; unfold dualAnf32 xorSum32
    suffices ∀ l : List (Fin 32), ∀ init : Bool,
        l.foldl (fun acc x => if (x.val &&& y.val) == y.val then xor acc (f x) else acc) init =
        l.foldl (fun acc x => xor acc (if (x.val &&& y.val) == y.val then f x else false)) init from
      this (List.finRange 32) false
    intro l; induction l with
    | nil => intro init; rfl
    | cons a t ih =>
      intro init; simp only [List.foldl_cons]
      by_cases h : ((a.val &&& y.val) == y.val) = true
      · simp only [h, ↓reduceIte]; simpa using ih (xor init (f a))
      · simp only [h]; simpa using ih init
  have hdist_l : ∀ (c : Bool) (g : Fin 32 → Bool),
      (c && xorSum32 g) = xorSum32 (fun x => c && g x) := by
    intro c g; cases c
    · suffices ∀ l : List (Fin 32), l.foldl (fun acc _ => xor acc false) false = false from
        (this (List.finRange 32)).symm
      intro l; induction l with | nil => rfl | cons _ _ _ => simp [List.foldl_cons]
    · rfl
  have hdist_r : ∀ (g : Fin 32 → Bool) (c : Bool),
      (xorSum32 g && c) = xorSum32 (fun x => g x && c) := by
    intro g c; rw [Bool.and_comm, hdist_l]; exact congrArg xorSum32 (funext fun x => Bool.and_comm _ _)
  have h_rhs : xorSum32 (fun y => anf32 b y && dualAnf32 f y) =
      xorSum32 (fun z => xorSum32 (fun x => xorSum32 (fun y =>
        if (x.val &&& y.val) == y.val && (y.val &&& z.val) == z.val then (b z && f x) else false))) := by
    have h1 : (fun y => anf32 b y && dualAnf32 f y) =
        fun y => xorSum32 (fun z => xorSum32 (fun x =>
          if (x.val &&& y.val) == y.val && (y.val &&& z.val) == z.val then (b z && f x) else false)) := by
      funext y
      rw [h_anf y, h_dual y, hdist_r]
      refine congrArg xorSum32 (funext fun z => ?_)
      rw [hdist_l]
      refine congrArg xorSum32 (funext fun x => ?_)
      have hsym : ((z.val &&& y.val) == z.val) = ((y.val &&& z.val) == z.val) := by
        congr 1; exact Nat.and_comm z.val y.val
      rw [hsym]
      cases ((x.val &&& y.val) == y.val) <;> cases ((y.val &&& z.val) == z.val) <;> simp
    rw [h1, xorSum32_swap]
    exact congrArg xorSum32 (funext fun z => xorSum32_swap _)
  rw [h_rhs]
  -- Evaluate the inner `y`-sum using `bit_submask_involutive`!
  have h_inner : ∀ z x : Fin 32,
      xorSum32 (fun y => if (x.val &&& y.val) == y.val && (y.val &&& z.val) == z.val then (b z && f x) else false) =
      (decide (x = z) && (b z && f x)) := by
    intro z x
    have hpt : (fun y : Fin 32 =>
        if (x.val &&& y.val) == y.val && (y.val &&& z.val) == z.val then (b z && f x) else false) =
        fun y => (if (x.val &&& y.val) == y.val && (y.val &&& z.val) == z.val then true else false) && (b z && f x) := by
      funext y; split_ifs <;> simp
    rw [hpt, ← hdist_r]
    congr 1
    unfold xorSum32
    suffices ∀ l : List (Fin 32), ∀ init : Bool,
        l.foldl (fun acc y => xor acc (if (x.val &&& y.val) == y.val && (y.val &&& z.val) == z.val then true else false)) init =
        l.foldl (fun acc y => if (x.val &&& y.val) == y.val && (y.val &&& z.val) == z.val then xor acc true else acc) init by
      rw [this (List.finRange 32) false, bit_submask_involutive]
    intro l; induction l with
    | nil => intro init; rfl
    | cons a t ih =>
      intro init; simp only [List.foldl_cons]
      by_cases h : ((x.val &&& a.val) == a.val && (a.val &&& z.val) == z.val) = true
      · simp only [h, ↓reduceIte]; simpa using ih (xor init true)
      · simp only [h]; simpa using ih init
  simp_rw [h_inner]
  have h_single : ∀ z : Fin 32, ∀ c : Fin 32 → Bool,
      xorSum32 (fun x => decide (x = z) && c x) = c z := by
    intro z c
    have hmem : z ∈ List.finRange 32 := List.mem_finRange z
    have hnd : (List.finRange 32).Nodup := List.nodup_finRange 32
    suffices ∀ l : List (Fin 32), l.Nodup →
        l.foldl (fun acc x => xor acc (decide (x = z) && c x)) false =
        if z ∈ l then c z else false by
      unfold xorSum32; rw [this (List.finRange 32) hnd]; simp [hmem]
    intro l hndl; induction l with
    | nil => rfl
    | cons a t ih =>
      simp only [List.foldl_cons, Bool.false_xor]
      rw [foldl_xor_shift t (fun x => decide (x = z) && c x), ih (List.nodup_cons.mp hndl).2]
      by_cases haz : a = z
      · subst haz
        have hnot : a ∉ t := (List.nodup_cons.mp hndl).1
        simp [hnot]
      · have hne : z ≠ a := Ne.symm haz
        simp [haz, hne]
  congr 1; funext z
  exact (h_single z (fun x => b z && f x)).symm

private lemma gf32Sum_bit (f : Fin 32 → Fin 32) (r : Fin 5) :
    (((gf32Sum f).val >>> r.val) &&& 1 != 0) =
    xorSum32 (fun x => ((f x).val >>> r.val) &&& 1 != 0) := by
  have hbit_add : ∀ a b : Fin 32,
      (((gf32Add a b).val >>> r.val) &&& 1 != 0) =
      xor (((a.val >>> r.val) &&& 1) != 0) (((b.val >>> r.val) &&& 1) != 0) := by
    revert r; decide
  suffices ∀ l : List (Fin 32), ∀ init : Fin 32,
      (((l.foldl (fun acc x => gf32Add acc (f x)) init).val >>> r.val) &&& 1 != 0) =
      l.foldl (fun acc x => xor acc (((f x).val >>> r.val) &&& 1 != 0))
        (((init.val >>> r.val) &&& 1) != 0) by
    simpa [gf32Sum, xorSum32] using this (List.finRange 32) ⟨0, by decide⟩
  intro l; induction l with
  | nil => intro init; rfl
  | cons a t ih =>
    intro init; simp only [List.foldl_cons]
    rw [ih, hbit_add]

private lemma gf32_eq_zero_of_bits (a : Fin 32)
    (h : ∀ r : Fin 5, ((a.val >>> r.val) &&& 1 != 0) = false) : a = ⟨0, by decide⟩ := by
  revert a; decide

theorem rm25_subset_ebch32 (b : Fin 32 → Bool) (hb : InRM25 b) :
    InEBCH32 b := by
  have hdeg2_orth : ∀ f : Fin 32 → Bool,
      (∀ y : Fin 32, popcount5 y.val ≤ 2 → dualAnf32 f y = false) →
      xorSum32 (fun x => b x && f x) = false := by
    intro f hf
    rw [xorSum32_and_eq_mobius]
    have hzero : (fun y : Fin 32 => anf32 b y && dualAnf32 f y) = fun _ => false := by
      funext y
      by_cases hp : popcount5 y.val ≤ 2
      · rw [hf y hp, Bool.and_false]
      · rw [hb y (by omega), Bool.false_and]
    rw [hzero]; decide
  refine ⟨?_, ?_, ?_⟩
  · have h1 := hdeg2_orth (fun _ => true) ebch_checks_deg_le_2.1
    simpa using h1
  · apply gf32_eq_zero_of_bits; intro r
    rw [gf32Sum_bit]
    have hpt : (fun x : Fin 32 => (((if b x then x else ⟨0, by decide⟩).val >>> r.val) &&& 1 != 0)) =
        fun x => b x && (((x.val >>> r.val) &&& 1) != 0) := by
      funext x; cases b x <;> simp
    rw [hpt]
    exact hdeg2_orth _ (ebch_checks_deg_le_2.2.1 r)
  · apply gf32_eq_zero_of_bits; intro r
    rw [gf32Sum_bit]
    have hpt : (fun x : Fin 32 => (((if b x then gf32Cube x else ⟨0, by decide⟩).val >>> r.val) &&& 1 != 0)) =
        fun x => b x && ((((gf32Cube x).val >>> r.val) &&& 1) != 0) := by
      funext x; cases b x <;> simp
    rw [hpt]
    exact hdeg2_orth _ (ebch_checks_deg_le_2.2.2 r)

theorem bw32_subset_l5 (x : Fin 32 → ℝ) (hx : InBW32 x) :
    InL5 x := by
  obtain ⟨z, h, hh, hxz, hpar, hrm, hsum⟩ := hx
  exact ⟨z, h, hh, hxz, hpar, rm25_subset_ebch32 _ hrm, hsum⟩

/-- Helper: pair-splitting `∑ i : Fin 32, f i = ∑ k : Fin 16, (f (2k) + f (2k+1))`. -/
private lemma sum_fin32_pairs (f : Fin 32 → ℝ) :
    ∑ i : Fin 32, f i = ∑ k : Fin 16, (f ⟨2 * k.val, by omega⟩ + f ⟨2 * k.val + 1, by omega⟩) := by
  let e : Fin 16 × Fin 2 ≃ Fin 32 :=
    { toFun := fun p => ⟨2 * p.1.val + p.2.val, by omega⟩
      invFun := fun i => (⟨i.val / 2, by omega⟩, ⟨i.val % 2, by omega⟩)
      left_inv := fun ⟨k, b⟩ => by
        ext
        · simp; omega
        · simp; omega
      right_inv := fun i => by ext; simp; omega }
  rw [← Equiv.sum_comp e f, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Fin.sum_univ_two]; simp [e]

private lemma sum_fin32_pairs_int (f : Fin 32 → ℤ) :
    ∑ i : Fin 32, f i = ∑ k : Fin 16, (f ⟨2 * k.val, by omega⟩ + f ⟨2 * k.val + 1, by omega⟩) := by
  let e : Fin 16 × Fin 2 ≃ Fin 32 :=
    { toFun := fun p => ⟨2 * p.1.val + p.2.val, by omega⟩
      invFun := fun i => (⟨i.val / 2, by omega⟩, ⟨i.val % 2, by omega⟩)
      left_inv := fun ⟨k, b⟩ => by ext <;> simp <;> omega
      right_inv := fun i => by ext; simp; omega }
  rw [← Equiv.sum_comp e f, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Fin.sum_univ_two]; simp [e]

theorem phi32_normSq (x : Fin 32 → ℝ) :
    normSq (phi32 x) = 2 * normSq x := by
  simp only [normSq, sum_fin32_pairs]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  have h0 : (2 * k.val) / 2 = k.val := by omega
  have h1 : (2 * k.val + 1) / 2 = k.val := by omega
  have hm0 : (2 * k.val) % 2 = 0 := by omega
  have hm1 : (2 * k.val + 1) % 2 = 1 := by omega
  simp only [phi32, h0, h1, hm0, hm1, ↓reduceIte, show (1 : ℕ) ≠ 0 by decide]
  ring

private lemma phi32_sub (x y : Fin 32 → ℝ) :
    phi32 (fun i => x i - y i) = fun i => phi32 x i - phi32 y i := by
  funext i; simp only [phi32]; split_ifs <;> ring

private noncomputable def phi32Inv (y : Fin 32 → ℝ) : Fin 32 → ℝ :=
  fun i =>
    let k := i.val / 2
    let e0 : Fin 32 := ⟨2 * k, by omega⟩
    let e1 : Fin 32 := ⟨2 * k + 1, by omega⟩
    if i.val % 2 = 0 then (y e0 + y e1) / 2 else (y e1 - y e0) / 2

private lemma phi32_left_inv (y : Fin 32 → ℝ) :
    phi32 (phi32Inv y) = y := by
  funext i
  simp only [phi32, phi32Inv]
  have h0 : (2 * (i.val / 2)) / 2 = i.val / 2 := by omega
  have h1 : (2 * (i.val / 2) + 1) / 2 = i.val / 2 := by omega
  have hm0 : (2 * (i.val / 2)) % 2 = 0 := by omega
  have hm1 : (2 * (i.val / 2) + 1) % 2 = 1 := by omega
  simp only [h0, h1, hm0, hm1, ↓reduceIte, show (1 : ℕ) ≠ 0 by decide]
  split_ifs with hp
  · have he : y ⟨2 * (i.val / 2), by omega⟩ = y i := congrArg y (Fin.ext (by dsimp only; omega))
    rw [he]; ring
  · have ho : y ⟨2 * (i.val / 2) + 1, by omega⟩ = y i := congrArg y (Fin.ext (by dsimp only; omega))
    rw [ho]; ring

private lemma phi32_right_inv (x : Fin 32 → ℝ) :
    phi32Inv (phi32 x) = x := by
  funext i
  simp only [phi32Inv, phi32]
  have h0 : (2 * (i.val / 2)) / 2 = i.val / 2 := by omega
  have h1 : (2 * (i.val / 2) + 1) / 2 = i.val / 2 := by omega
  have hm0 : (2 * (i.val / 2)) % 2 = 0 := by omega
  have hm1 : (2 * (i.val / 2) + 1) % 2 = 1 := by omega
  simp only [h0, h1, hm0, hm1, ↓reduceIte, show (1 : ℕ) ≠ 0 by decide]
  split_ifs with hp
  · have he : x ⟨2 * (i.val / 2), by omega⟩ = x i := congrArg x (Fin.ext (by dsimp only; omega))
    rw [he]; ring
  · have ho : x ⟨2 * (i.val / 2) + 1, by omega⟩ = x i := congrArg x (Fin.ext (by dsimp only; omega))
    rw [ho]; ring

/-- Pair-splitting of `gf32Sum` and `xorSum32` over `Fin 16`. -/
private lemma gf32Sum_pairs (f : Fin 32 → Fin 32) :
    gf32Sum f = (List.finRange 16).foldl (fun acc k =>
      gf32Add acc (gf32Add (f ⟨2 * k.val, by omega⟩) (f ⟨2 * k.val + 1, by omega⟩))) ⟨0, by decide⟩ := by
  have hfin : List.finRange 32 = (List.finRange 16).flatMap
      (fun k => [⟨2 * k.val, by omega⟩, ⟨2 * k.val + 1, by omega⟩]) := by decide
  unfold gf32Sum; rw [hfin]
  suffices ∀ l : List (Fin 16), ∀ init : Fin 32,
      (l.flatMap (fun k => [⟨2 * k.val, by omega⟩, ⟨2 * k.val + 1, by omega⟩])).foldl
        (fun acc x => gf32Add acc (f x)) init =
      l.foldl (fun acc k => gf32Add acc (gf32Add (f ⟨2 * k.val, by omega⟩) (f ⟨2 * k.val + 1, by omega⟩))) init from
    this (List.finRange 16) ⟨0, by decide⟩
  intro l; induction l with
  | nil => intro init; rfl
  | cons a t ih =>
    intro init
    simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.foldl_cons]
    rw [gf32Add_assoc]; exact ih _

private lemma xorSum32_pairs (f : Fin 32 → Bool) :
    xorSum32 f = (List.finRange 16).foldl (fun acc k =>
      xor acc (xor (f ⟨2 * k.val, by omega⟩) (f ⟨2 * k.val + 1, by omega⟩))) false := by
  have hfin : List.finRange 32 = (List.finRange 16).flatMap
      (fun k => [⟨2 * k.val, by omega⟩, ⟨2 * k.val + 1, by omega⟩]) := by decide
  unfold xorSum32; rw [hfin]
  suffices ∀ l : List (Fin 16), ∀ init : Bool,
      (l.flatMap (fun k => [⟨2 * k.val, by omega⟩, ⟨2 * k.val + 1, by omega⟩])).foldl
        (fun acc x => xor acc (f x)) init =
      l.foldl (fun acc k => xor acc (xor (f ⟨2 * k.val, by omega⟩) (f ⟨2 * k.val + 1, by omega⟩))) init from
    this (List.finRange 16) false
  intro l; induction l with
  | nil => intro init; rfl
  | cons a t ih =>
    intro init
    simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.foldl_cons]
    rw [Bool.xor_assoc]; exact ih _

/-- Core `GF(32)` Frobenius proof that `phi32` preserves `InEBCH32`! -/
private lemma phi32_ebch_code_preserve (b : Fin 32 → Bool) (hb : InEBCH32 b) (hb_h : Bool) :
    InEBCH32 (fun i =>
      let k := i.val / 2
      let d := xor (b ⟨2 * k, by omega⟩) (b ⟨2 * k + 1, by omega⟩)
      if i.val % 2 = 0 then d else xor hb_h d) := by
  obtain ⟨hpar, hlin, hcub⟩ := hb
  let bp : Fin 32 → Bool := fun i =>
    let k := i.val / 2
    let d := xor (b ⟨2 * k, by omega⟩) (b ⟨2 * k + 1, by omega⟩)
    if i.val % 2 = 0 then d else xor hb_h d
  have hbp_even : ∀ k : Fin 16,
      bp ⟨2 * k.val, by omega⟩ = xor (b ⟨2 * k.val, by omega⟩) (b ⟨2 * k.val + 1, by omega⟩) := by
    intro k; simp only [bp, show (2 * k.val) / 2 = k.val by omega, show (2 * k.val) % 2 = 0 by omega, ↓reduceIte]
  have hbp_odd : ∀ k : Fin 16,
      bp ⟨2 * k.val + 1, by omega⟩ = xor hb_h (xor (b ⟨2 * k.val, by omega⟩) (b ⟨2 * k.val + 1, by omega⟩)) := by
    intro k; simp only [bp, show (2 * k.val + 1) / 2 = k.val by omega, show (2 * k.val + 1) % 2 = 1 by omega,
      show (1 : ℕ) ≠ 0 by decide, ↓reduceIte]
  have hzero16_bool : ∀ c : Bool,
      (List.finRange 16).foldl (fun acc (_ : Fin 16) => xor acc c) false = false := by
    intro c; cases c <;> decide
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Weight parity: `xor (d) (hb_h ^^ d) = hb_h`, folded 16 times = `false`!
    change xorSum32 bp = false
    rw [xorSum32_pairs]
    have hpt : ∀ k : Fin 16, xor (bp ⟨2 * k.val, by omega⟩) (bp ⟨2 * k.val + 1, by omega⟩) = hb_h := by
      intro k; rw [hbp_even k, hbp_odd k]
      cases hb_h <;> cases b ⟨2 * k.val, by omega⟩ <;> cases b ⟨2 * k.val + 1, by omega⟩ <;> rfl
    simp_rw [hpt]; exact hzero16_bool hb_h
  · -- (2) Linear check `∑ bp_x * x = (∑ b_x) * 1 + hb_h * ∑ (2k+1) = 0`!
    change gf32Sum (fun x => if bp x then x else ⟨0, by decide⟩) = ⟨0, by decide⟩
    have hsplit : (fun x : Fin 32 => if bp x then x else ⟨0, by decide⟩) =
        fun x => gf32Add
          (if xor (b ⟨2 * (x.val / 2), by omega⟩) (b ⟨2 * (x.val / 2) + 1, by omega⟩) then x else ⟨0, by decide⟩)
          (if hb_h && decide (x.val % 2 = 1) then x else ⟨0, by decide⟩) := by
      funext x; dsimp only [bp]
      by_cases hp : x.val % 2 = 0
      · simp only [hp, ↓reduceIte, show decide (0 = 1) = false by decide, Bool.and_false, Bool.false_eq_true, gf32Add_zero]
      · have hp1 : x.val % 2 = 1 := by omega
        simp only [hp, ↓reduceIte]
        simp only [hp1, decide_true, Bool.and_true]
        cases hb_h <;> cases xor (b ⟨2 * (x.val / 2), by omega⟩) (b ⟨2 * (x.val / 2) + 1, by omega⟩) <;>
          simp only [Bool.false_xor, Bool.true_xor, Bool.false_eq_true, ↓reduceIte]
        · exact (gf32Add_zero _).symm
        · exact (gf32Add_zero _).symm
        · exact (gf32Zero_add _).symm
        · exact (gf32Add_self _).symm
    rw [hsplit, gf32Sum_add]
    have h2 : gf32Sum (fun x => if hb_h && decide (x.val % 2 = 1) then x else ⟨0, by decide⟩) = ⟨0, by decide⟩ := by
      cases hb_h
      · decide
      · simpa using gf32_sum_odd_x
    rw [h2, gf32Add_zero, gf32Sum_pairs]
    have hpt16 : ∀ k : Fin 16,
        gf32Add
          (if xor (b ⟨2 * ((2 * k.val) / 2), by omega⟩) (b ⟨2 * ((2 * k.val) / 2) + 1, by omega⟩) then ⟨2 * k.val, by omega⟩ else ⟨0, by decide⟩)
          (if xor (b ⟨2 * ((2 * k.val + 1) / 2), by omega⟩) (b ⟨2 * ((2 * k.val + 1) / 2) + 1, by omega⟩) then ⟨2 * k.val + 1, by omega⟩ else ⟨0, by decide⟩) =
        gf32Add
          (if b ⟨2 * k.val, by omega⟩ then ⟨1, by decide⟩ else ⟨0, by decide⟩)
          (if b ⟨2 * k.val + 1, by omega⟩ then ⟨1, by decide⟩ else ⟨0, by decide⟩) := by
      intro k
      have he0 : b ⟨2 * ((2 * k.val) / 2), by omega⟩ = b ⟨2 * k.val, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
      have he1 : b ⟨2 * ((2 * k.val) / 2) + 1, by omega⟩ = b ⟨2 * k.val + 1, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
      have ho0 : b ⟨2 * ((2 * k.val + 1) / 2), by omega⟩ = b ⟨2 * k.val, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
      have ho1 : b ⟨2 * ((2 * k.val + 1) / 2) + 1, by omega⟩ = b ⟨2 * k.val + 1, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
      rw [he0, he1, ho0, ho1]
      cases b ⟨2 * k.val, by omega⟩ <;> cases b ⟨2 * k.val + 1, by omega⟩
      · rfl
      · simp only [Bool.false_xor, Bool.false_eq_true, ↓reduceIte, gf32Zero_add]; exact gf32_pair_xor_one k
      · simp only [Bool.xor_false, Bool.false_eq_true, ↓reduceIte, gf32Add_zero]; exact gf32_pair_xor_one k
      · simp only [Bool.xor_self, Bool.false_eq_true, ↓reduceIte, gf32Add_self]
    simp_rw [hpt16]
    rw [← gf32Sum_pairs (fun x => if b x then ⟨1, by decide⟩ else ⟨0, by decide⟩)]
    have hbool1 : ∀ l : List (Fin 32),
        l.foldl (fun acc x => gf32Add acc (if b x then ⟨1, by decide⟩ else ⟨0, by decide⟩)) ⟨0, by decide⟩ =
        if l.foldl (fun acc x => xor acc (b x)) false then ⟨1, by decide⟩ else ⟨0, by decide⟩ := by
      intro l; induction l with
      | nil => rfl
      | cons a t ih =>
        simp only [List.foldl_cons, Bool.false_xor]
        rw [foldl_gf32Add_shift t (fun x => if b x then ⟨1, by decide⟩ else ⟨0, by decide⟩),
            foldl_xor_shift t b (b a), ih]
        cases b a <;> cases t.foldl (fun acc x => xor acc (b x)) false <;> decide
    unfold gf32Sum; rw [hbool1]; unfold xorSum32 at hpar; rw [hpar]; rfl
  · -- (3) Cubic check `∑ bp_x * x^3 = ∑ b_x * (x^2 + x + 1) + hb_h * ∑ (2k+1)^3 = 0`!
    change gf32Sum (fun x => if bp x then gf32Cube x else ⟨0, by decide⟩) = ⟨0, by decide⟩
    have hsplit : (fun x : Fin 32 => if bp x then gf32Cube x else ⟨0, by decide⟩) =
        fun x => gf32Add
          (if xor (b ⟨2 * (x.val / 2), by omega⟩) (b ⟨2 * (x.val / 2) + 1, by omega⟩) then gf32Cube x else ⟨0, by decide⟩)
          (if hb_h && decide (x.val % 2 = 1) then gf32Cube x else ⟨0, by decide⟩) := by
      funext x; dsimp only [bp]
      by_cases hp : x.val % 2 = 0
      · simp only [hp, ↓reduceIte, show decide (0 = 1) = false by decide, Bool.and_false, Bool.false_eq_true, gf32Add_zero]
      · have hp1 : x.val % 2 = 1 := by omega
        simp only [hp, ↓reduceIte]
        simp only [hp1, decide_true, Bool.and_true]
        cases hb_h <;> cases xor (b ⟨2 * (x.val / 2), by omega⟩) (b ⟨2 * (x.val / 2) + 1, by omega⟩) <;>
          simp only [Bool.false_xor, Bool.true_xor, Bool.false_eq_true, ↓reduceIte]
        · exact (gf32Add_zero _).symm
        · exact (gf32Add_zero _).symm
        · exact (gf32Zero_add _).symm
        · exact (gf32Add_self _).symm
    rw [hsplit, gf32Sum_add]
    have h2 : gf32Sum (fun x => if hb_h && decide (x.val % 2 = 1) then gf32Cube x else ⟨0, by decide⟩) = ⟨0, by decide⟩ := by
      cases hb_h
      · decide
      · simpa using gf32_sum_odd_cube
    rw [h2, gf32Add_zero, gf32Sum_pairs]
    let g_quad : Fin 32 → Fin 32 := fun x => gf32Add (gf32Add (gf32Mul x x) x) ⟨1, by decide⟩
    have hpt16 : ∀ k : Fin 16,
        gf32Add
          (if xor (b ⟨2 * ((2 * k.val) / 2), by omega⟩) (b ⟨2 * ((2 * k.val) / 2) + 1, by omega⟩)
            then gf32Cube ⟨2 * k.val, by omega⟩ else ⟨0, by decide⟩)
          (if xor (b ⟨2 * ((2 * k.val + 1) / 2), by omega⟩) (b ⟨2 * ((2 * k.val + 1) / 2) + 1, by omega⟩)
            then gf32Cube ⟨2 * k.val + 1, by omega⟩ else ⟨0, by decide⟩) =
        gf32Add
          (if b ⟨2 * k.val, by omega⟩ then g_quad ⟨2 * k.val, by omega⟩ else ⟨0, by decide⟩)
          (if b ⟨2 * k.val + 1, by omega⟩ then g_quad ⟨2 * k.val + 1, by omega⟩ else ⟨0, by decide⟩) := by
      intro k
      have he0 : b ⟨2 * ((2 * k.val) / 2), by omega⟩ = b ⟨2 * k.val, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
      have he1 : b ⟨2 * ((2 * k.val) / 2) + 1, by omega⟩ = b ⟨2 * k.val + 1, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
      have ho0 : b ⟨2 * ((2 * k.val + 1) / 2), by omega⟩ = b ⟨2 * k.val, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
      have ho1 : b ⟨2 * ((2 * k.val + 1) / 2) + 1, by omega⟩ = b ⟨2 * k.val + 1, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
      rw [he0, he1, ho0, ho1]
      have ⟨hpe0, hpe1⟩ := gf32_pair_cube_eq k
      have heq01 : g_quad ⟨2 * k.val, by omega⟩ = g_quad ⟨2 * k.val + 1, by omega⟩ := by
        dsimp only [g_quad]; rw [← hpe0, ← hpe1]
      cases b ⟨2 * k.val, by omega⟩ <;> cases b ⟨2 * k.val + 1, by omega⟩
      · rfl
      · simp only [Bool.false_xor, Bool.false_eq_true, ↓reduceIte, gf32Zero_add]; exact hpe1
      · simp only [Bool.xor_false, Bool.false_eq_true, ↓reduceIte, gf32Add_zero]; exact hpe0
      · simp only [Bool.xor_self, Bool.false_eq_true, ↓reduceIte, heq01, gf32Add_self]
    simp_rw [hpt16]
    rw [← gf32Sum_pairs (fun x => if b x then g_quad x else ⟨0, by decide⟩)]
    have hsplit_q : (fun x : Fin 32 => if b x then g_quad x else ⟨0, by decide⟩) =
        fun x => gf32Add
          (gf32Add (gf32Mul (if b x then x else ⟨0, by decide⟩) (if b x then x else ⟨0, by decide⟩))
                   (if b x then x else ⟨0, by decide⟩))
          (if b x then ⟨1, by decide⟩ else ⟨0, by decide⟩) := by
      funext x; cases b x
      · exact (by decide : (⟨0, by decide⟩ : Fin 32) = gf32Add (gf32Add (gf32Mul ⟨0, by decide⟩ ⟨0, by decide⟩) ⟨0, by decide⟩) ⟨0, by decide⟩)
      · rfl
    rw [hsplit_q, gf32Sum_add, gf32Sum_add, gf32Sum_sq, hlin]
    have hbool1 : gf32Sum (fun x => if b x then ⟨1, by decide⟩ else ⟨0, by decide⟩) = ⟨0, by decide⟩ := by
      have h1 : ∀ l : List (Fin 32),
          l.foldl (fun acc x => gf32Add acc (if b x then ⟨1, by decide⟩ else ⟨0, by decide⟩)) ⟨0, by decide⟩ =
          if l.foldl (fun acc x => xor acc (b x)) false then ⟨1, by decide⟩ else ⟨0, by decide⟩ := by
        intro l; induction l with
        | nil => rfl
        | cons a t ih =>
          simp only [List.foldl_cons, Bool.false_xor]
          rw [foldl_gf32Add_shift t (fun x => if b x then ⟨1, by decide⟩ else ⟨0, by decide⟩),
              foldl_xor_shift t b (b a), ih]
          cases b a <;> cases t.foldl (fun acc x => xor acc (b x)) false <;> decide
      unfold gf32Sum; rw [h1]; unfold xorSum32 at hpar; rw [hpar]; rfl
    rw [hbool1]; decide

/-- Helper: integer `phi32` sum mod 8 equals `0` whenever `b ∈ InEBCH32`! -/
private lemma phi32_int_sum_mod8 (z : Fin 32 → ℤ) (h : ℤ) (_hh : h = 0 ∨ h = 1)
    (hpar : ∀ i, z i % 2 = h)
    (hb : InEBCH32 (fun i => decide (((z i - h) / 2) % 2 = 1))) :
    (∑ i : Fin 32,
      let k := i.val / 2
      if i.val % 2 = 0 then z ⟨2 * k, by omega⟩ - z ⟨2 * k + 1, by omega⟩
      else z ⟨2 * k, by omega⟩ + z ⟨2 * k + 1, by omega⟩) % 8 = 0 := by
  let b : Fin 32 → Bool := fun i => decide (((z i - h) / 2) % 2 = 1)
  -- `∑ y_i = 2 * ∑_{k=0..15} z (2k)`. Need `(∑_{k=0..15} z (2k)) % 4 = 0`!
  have hsum2 : (∑ i : Fin 32,
      let k := i.val / 2
      if i.val % 2 = 0 then z ⟨2 * k, by omega⟩ - z ⟨2 * k + 1, by omega⟩
      else z ⟨2 * k, by omega⟩ + z ⟨2 * k + 1, by omega⟩) =
      2 * ∑ k : Fin 16, z ⟨2 * k.val, by omega⟩ := by
    rw [sum_fin32_pairs_int, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [show (2 * k.val) / 2 = k.val by omega, show (2 * k.val + 1) / 2 = k.val by omega,
      show (2 * k.val) % 2 = 0 by omega, show (2 * k.val + 1) % 2 = 1 by omega, ↓reduceIte,
      show (1 : ℕ) ≠ 0 by decide]
    ring
  rw [hsum2]
  -- Each `z i = h + 2 * (if b i then 1 else 0) + 4 * q_i`, so `z i % 4 = (h + 2 * (if b i then 1 else 0)) % 4`!
  -- Thus `∑_{k} z (2k) ≡ 16*h + 2 * (#{k : b (2k) = true}) (mod 4)`!
  -- And bit 0 of `∑ b_x * x = 0` gives `xorSum_odd b = false`, combined with `xorSum32 b = false` gives `xorSum_even b = false`!
  have hbit0 : xorSum32 (fun x => b x && decide (x.val % 2 = 1)) = false := by
    have h0 := gf32Sum_bit (fun x : Fin 32 => if b x then x else ⟨0, by decide⟩) ⟨0, by decide⟩
    rw [hb.2.1] at h0
    have hpt : (fun x : Fin 32 => (((if b x then x else ⟨0, by decide⟩).val >>> 0) &&& 1 != 0)) =
        fun x => b x && decide (x.val % 2 = 1) := by
      funext x
      have hbit : ∀ t : Fin 32, (((t.val >>> 0) &&& 1) != 0) = decide (t.val % 2 = 1) := by decide
      cases b x
      · simp
      · simpa using hbit x
    rw [hpt] at h0; simpa using h0.symm
  have hs16 : ∀ (l : List (Fin 16)) (g : Fin 16 → Bool) (init : Bool),
      l.foldl (fun acc k => xor acc (g k)) init =
      xor init (l.foldl (fun acc k => xor acc (g k)) false) := by
    intro l g; induction l with
    | nil => intro init; cases init <;> rfl
    | cons a' t' ih' =>
      intro init; simp only [List.foldl_cons, Bool.false_xor]
      rw [ih' (xor init (g a')), ih' (g a'), Bool.xor_assoc]
  have heven_xor : (List.finRange 16).foldl (fun acc k => xor acc (b ⟨2 * k.val, by omega⟩)) false = false := by
    have h1 := hb.1
    rw [xorSum32_pairs] at h1 hbit0
    have hpt0 : ∀ k : Fin 16,
        xor (b ⟨2 * k.val, by omega⟩ && decide ((2 * k.val) % 2 = 1))
            (b ⟨2 * k.val + 1, by omega⟩ && decide ((2 * k.val + 1) % 2 = 1)) =
        b ⟨2 * k.val + 1, by omega⟩ := by
      intro k
      have hm1 : (2 * k.val + 1) % 2 = 1 := by omega
      simp [hm1]
    simp_rw [hpt0] at hbit0
    have hadd16 : ∀ (l : List (Fin 16)) (f1 f2 : Fin 16 → Bool),
        l.foldl (fun acc k => xor acc (xor (f1 k) (f2 k))) false =
        xor (l.foldl (fun acc k => xor acc (f1 k)) false)
            (l.foldl (fun acc k => xor acc (f2 k)) false) := by
      intro l f1 f2; induction l with
      | nil => rfl
      | cons a t ih =>
        simp only [List.foldl_cons, Bool.false_xor]
        rw [hs16 t (fun k => xor (f1 k) (f2 k)), hs16 t f1, hs16 t f2, ih]
        cases f1 a <;> cases f2 a <;>
          cases t.foldl (fun acc k => xor acc (f1 k)) false <;>
          cases t.foldl (fun acc k => xor acc (f2 k)) false <;> rfl
    rw [hadd16] at h1
    rw [hbit0, Bool.xor_false] at h1
    exact h1
  have hsum_b_even : (∑ k : Fin 16, (if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0)) % 2 = 0 := by
    have hfold_mod : ∀ (l : List (Fin 16)),
        l.foldl (fun acc k => xor acc (b ⟨2 * k.val, by omega⟩)) false =
        decide ((l.map (fun k => if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0)).sum % 2 = 1) := by
      intro l; induction l with
      | nil => rfl
      | cons a t ih =>
        simp only [List.foldl_cons, Bool.false_xor, List.map_cons, List.sum_cons]
        rw [hs16 t (fun k => b ⟨2 * k.val, by omega⟩), ih]
        cases b ⟨2 * a.val, by omega⟩
        · simp
        · simp only [↓reduceIte, Bool.true_xor]
          have hrem : (t.map (fun k => if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0)).sum % 2 = 0 ∨
              (t.map (fun k => if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0)).sum % 2 = 1 := by omega
          rcases hrem with h0 | h1
          · have h1' : (1 + (t.map (fun k => if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0)).sum) % 2 = 1 := by omega
            simp [h0, h1']
          · have h0' : (1 + (t.map (fun k => if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0)).sum) % 2 = 0 := by omega
            simp [h1, h0']
    have hlist_eq : ((List.finRange 16).map (fun k => if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0)).sum =
        ∑ k : Fin 16, (if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0) := by
      rw [← Fin.sum_univ_def]
    rw [hfold_mod, hlist_eq] at heven_xor
    have : ¬ ((∑ k : Fin 16, (if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0)) % 2 = 1) := by
      simpa using heven_xor
    omega
  have hmod4 : ∀ k : Fin 16,
      (z ⟨2 * k.val, by omega⟩ - h - 2 * (if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0)) % 4 = 0 := by
    intro k
    have hp := hpar ⟨2 * k.val, by omega⟩
    simp only [b]
    split_ifs with h1
    · have h1' : ((z ⟨2 * k.val, by omega⟩ - h) / 2) % 2 = 1 := of_decide_eq_true h1
      omega
    · have h1' : ((z ⟨2 * k.val, by omega⟩ - h) / 2) % 2 ≠ 1 := by
        simpa [decide_eq_true_eq] using h1
      omega
  have hdiff4 : (∑ k : Fin 16, (z ⟨2 * k.val, by omega⟩ - h - 2 * (if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0))) % 4 = 0 := by
    rw [Finset.sum_int_mod]
    simp_rw [hmod4]
    simp
  have hexp : ∑ k : Fin 16, (z ⟨2 * k.val, by omega⟩ - h - 2 * (if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0)) =
      (∑ k : Fin 16, z ⟨2 * k.val, by omega⟩) - 16 * h -
      2 * ∑ k : Fin 16, (if b ⟨2 * k.val, by omega⟩ then (1 : ℤ) else 0) := by
    simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, ← Finset.mul_sum]
    push_cast; ring
  rw [hexp] at hdiff4
  omega

private lemma phi32_bit_step (a b h : ℤ) (hh : h = 0 ∨ h = 1) (ha : a % 2 = h) (hb : b % 2 = h) :
    decide (((a - b) / 2) % 2 = 1) = xor (decide (((a - h) / 2) % 2 = 1)) (decide (((b - h) / 2) % 2 = 1)) ∧
    decide (((a + b) / 2) % 2 = 1) = xor (decide (h = 1)) (xor (decide (((a - h) / 2) % 2 = 1)) (decide (((b - h) / 2) % 2 = 1))) := by
  constructor
  · by_cases h0 : ((a - b) / 2) % 2 = 1 <;>
    by_cases h1 : ((a - h) / 2) % 2 = 1 <;>
    by_cases h2 : ((b - h) / 2) % 2 = 1 <;>
    rcases hh with rfl | rfl <;>
    first | (simp [h0, h1, h2]; done) | (simp [h0, h1, h2]; omega)
  · by_cases h0 : ((a + b) / 2) % 2 = 1 <;>
    by_cases h1 : ((a - h) / 2) % 2 = 1 <;>
    by_cases h2 : ((b - h) / 2) % 2 = 1 <;>
    rcases hh with rfl | rfl <;>
    first | (simp [h0, h1, h2]; done) | (simp [h0, h1, h2]; omega)

theorem phi32_preserves_L5 (x : Fin 32 → ℝ) (hx : InL5 x) :
    InL5 (phi32 x) := by
  obtain ⟨z, h, hh, hxz, hpar, hebch, _⟩ := hx
  let zp : Fin 32 → ℤ := fun i =>
    let k := i.val / 2
    if i.val % 2 = 0 then z ⟨2 * k, by omega⟩ - z ⟨2 * k + 1, by omega⟩
    else z ⟨2 * k, by omega⟩ + z ⟨2 * k + 1, by omega⟩
  refine ⟨zp, 0, Or.inl rfl, fun i => ?_, fun i => ?_, ?_, phi32_int_sum_mod8 z h hh hpar hebch⟩
  · simp only [phi32, zp]; split_ifs <;> simp [hxz]
  · simp only [zp]
    have h0 := hpar ⟨2 * (i.val / 2), by omega⟩
    have h1 := hpar ⟨2 * (i.val / 2) + 1, by omega⟩
    split_ifs <;> omega
  · have hbit_eq : (fun i : Fin 32 => decide (((zp i - 0) / 2) % 2 = 1)) =
        fun i : Fin 32 =>
          let k := i.val / 2
          let d := xor (decide (((z ⟨2 * k, by omega⟩ - h) / 2) % 2 = 1))
                       (decide (((z ⟨2 * k + 1, by omega⟩ - h) / 2) % 2 = 1))
          if i.val % 2 = 0 then d else xor (decide (h = 1)) d := by
      funext i
      have hst := phi32_bit_step (z ⟨2 * (i.val / 2), by omega⟩) (z ⟨2 * (i.val / 2) + 1, by omega⟩) h hh
        (hpar _) (hpar _)
      simp only [zp, sub_zero]
      split_ifs
      · exact hst.1
      · exact hst.2
    rw [hbit_eq]
    exact phi32_ebch_code_preserve _ hebch (decide (h = 1))

theorem phi32_preserves_BW32 (x : Fin 32 → ℝ) (hx : InBW32 x) :
    InBW32 (phi32 x) := by
  obtain ⟨z, h, hh, hxz, hpar, hrm, _⟩ := hx
  have hebch := rm25_subset_ebch32 _ hrm
  let zp : Fin 32 → ℤ := fun i =>
    let k := i.val / 2
    if i.val % 2 = 0 then z ⟨2 * k, by omega⟩ - z ⟨2 * k + 1, by omega⟩
    else z ⟨2 * k, by omega⟩ + z ⟨2 * k + 1, by omega⟩
  refine ⟨zp, 0, Or.inl rfl, fun i => ?_, fun i => ?_, ?_, phi32_int_sum_mod8 z h hh hpar hebch⟩
  · simp only [phi32, zp]; split_ifs <;> simp [hxz]
  · simp only [zp]
    have h0 := hpar ⟨2 * (i.val / 2), by omega⟩
    have h1 := hpar ⟨2 * (i.val / 2) + 1, by omega⟩
    split_ifs <;> omega
  · let b : Fin 32 → Bool := fun i => decide (((z i - h) / 2) % 2 = 1)
    let hb_h : Bool := decide (h = 1)
    have hbit_eq : (fun i : Fin 32 => decide (((zp i - 0) / 2) % 2 = 1)) =
        fun i : Fin 32 =>
          let k := i.val / 2
          let d := xor (b ⟨2 * k, by omega⟩) (b ⟨2 * k + 1, by omega⟩)
          if i.val % 2 = 0 then d else xor hb_h d := by
      funext i
      have hst := phi32_bit_step (z ⟨2 * (i.val / 2), by omega⟩) (z ⟨2 * (i.val / 2) + 1, by omega⟩) h hh
        (hpar _) (hpar _)
      simp only [zp, sub_zero, b, hb_h]
      split_ifs
      · exact hst.1
      · exact hst.2
    rw [hbit_eq]
    intro mask hpop
    let bp : Fin 32 → Bool := fun i =>
      let k := i.val / 2
      let d := xor (b ⟨2 * k, by omega⟩) (b ⟨2 * k + 1, by omega⟩)
      if i.val % 2 = 0 then d else xor hb_h d
    have h_anf_eq : ∀ f : Fin 32 → Bool, ∀ m : Fin 32,
        anf32 f m = xorSum32 (fun i => if (i.val &&& m.val) == i.val then f i else false) := by
      intro f m; unfold anf32 xorSum32
      suffices ∀ l : List (Fin 32), ∀ init : Bool,
          l.foldl (fun acc x => if (x.val &&& m.val) == x.val then xor acc (f x) else acc) init =
          l.foldl (fun acc x => xor acc (if (x.val &&& m.val) == x.val then f x else false)) init from
        this (List.finRange 32) false
      intro l; induction l with
      | nil => intro init; rfl
      | cons a t ih =>
        intro init; simp only [List.foldl_cons]
        by_cases h' : ((a.val &&& m.val) == a.val) = true
        · simp only [h', ↓reduceIte]; simpa using ih (xor init (f a))
        · simp only [h']; simpa using ih init
    change anf32 bp mask = false
    rw [h_anf_eq bp mask, xorSum32_pairs]
    by_cases hmask_even : mask.val % 2 = 0
    · let mask1 : Fin 32 := ⟨mask.val + 1, by omega⟩
      have hsub_pair : ∀ m : Fin 32, m.val % 2 = 0 → ∀ k : Fin 16,
          (((2 * k.val) &&& m.val) == 2 * k.val) = (((2 * k.val) &&& (m.val + 1)) == 2 * k.val) ∧
          (((2 * k.val + 1) &&& m.val) == 2 * k.val + 1) = false ∧
          (((2 * k.val + 1) &&& (m.val + 1)) == 2 * k.val + 1) = (((2 * k.val) &&& m.val) == 2 * k.val) := by
        decide
      have hpop1 : 3 ≤ popcount5 mask1.val := by
        have : ∀ m : Fin 32, m.val % 2 = 0 → 3 ≤ popcount5 m.val → 3 ≤ popcount5 (m.val + 1) := by decide
        exact this mask hmask_even hpop
      have htarget := hrm mask1 hpop1
      rw [h_anf_eq b mask1, xorSum32_pairs] at htarget
      have hpt : ∀ k : Fin 16,
          xor (if ((2 * k.val) &&& mask.val) == 2 * k.val then bp ⟨2 * k.val, by omega⟩ else false)
              (if ((2 * k.val + 1) &&& mask.val) == 2 * k.val + 1 then bp ⟨2 * k.val + 1, by omega⟩ else false) =
          xor (if ((2 * k.val) &&& mask1.val) == 2 * k.val then b ⟨2 * k.val, by omega⟩ else false)
              (if ((2 * k.val + 1) &&& mask1.val) == 2 * k.val + 1 then b ⟨2 * k.val + 1, by omega⟩ else false) := by
        intro k
        have ⟨hs1, hs2, hs3⟩ := hsub_pair mask hmask_even k
        have hbp0 : bp ⟨2 * k.val, by omega⟩ = xor (b ⟨2 * k.val, by omega⟩) (b ⟨2 * k.val + 1, by omega⟩) := by
          dsimp only [bp]
          have h0 : (2 * k.val) % 2 = 0 := by omega
          simp only [h0, ↓reduceIte]
          have he0 : b ⟨2 * ((2 * k.val) / 2), by omega⟩ = b ⟨2 * k.val, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
          have he1 : b ⟨2 * ((2 * k.val) / 2) + 1, by omega⟩ = b ⟨2 * k.val + 1, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
          rw [he0, he1]
        dsimp only [mask1]
        rw [hbp0, hs2, hs3, hs1]
        cases (((2 * k.val) &&& (mask.val + 1)) == 2 * k.val) <;> simp
      refine Eq.trans ?_ htarget
      exact congrArg (fun fn => (List.finRange 16).foldl fn false)
        (funext fun acc => funext fun k => congrArg (xor acc) (hpt k))
    · have hodd_pair : ∀ m : Fin 32, m.val % 2 = 1 → ∀ k : Fin 16,
          (((2 * k.val + 1) &&& m.val) == 2 * k.val + 1) = (((2 * k.val) &&& m.val) == 2 * k.val) := by
        decide
      have hpt : ∀ k : Fin 16,
          xor (if ((2 * k.val) &&& mask.val) == 2 * k.val then bp ⟨2 * k.val, by omega⟩ else false)
              (if ((2 * k.val + 1) &&& mask.val) == 2 * k.val + 1 then bp ⟨2 * k.val + 1, by omega⟩ else false) =
          (if ((2 * k.val) &&& mask.val) == 2 * k.val then hb_h else false) := by
        intro k
        rw [hodd_pair mask (by omega) k]
        have hbp0 : bp ⟨2 * k.val, by omega⟩ = xor (b ⟨2 * k.val, by omega⟩) (b ⟨2 * k.val + 1, by omega⟩) := by
          dsimp only [bp]
          have h0 : (2 * k.val) % 2 = 0 := by omega
          simp only [h0, ↓reduceIte]
          have he0 : b ⟨2 * ((2 * k.val) / 2), by omega⟩ = b ⟨2 * k.val, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
          have he1 : b ⟨2 * ((2 * k.val) / 2) + 1, by omega⟩ = b ⟨2 * k.val + 1, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
          rw [he0, he1]
        have hbp1 : bp ⟨2 * k.val + 1, by omega⟩ = xor hb_h (xor (b ⟨2 * k.val, by omega⟩) (b ⟨2 * k.val + 1, by omega⟩)) := by
          dsimp only [bp]
          have h1 : (2 * k.val + 1) % 2 ≠ 0 := by omega
          simp only [h1, ↓reduceIte]
          have ho0 : b ⟨2 * ((2 * k.val + 1) / 2), by omega⟩ = b ⟨2 * k.val, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
          have ho1 : b ⟨2 * ((2 * k.val + 1) / 2) + 1, by omega⟩ = b ⟨2 * k.val + 1, by omega⟩ := congrArg b (Fin.ext (by dsimp only; omega))
          rw [ho0, ho1]
        rw [hbp0, hbp1]
        cases (((2 * k.val) &&& mask.val) == 2 * k.val)
        · rfl
        · cases hb_h <;> cases b ⟨2 * k.val, by omega⟩ <;> cases b ⟨2 * k.val + 1, by omega⟩ <;> rfl
      simp_rw [hpt]
      have heven_cnt : ∀ m : Fin 32, m.val % 2 = 1 → 3 ≤ popcount5 m.val → ∀ c : Bool,
          (List.finRange 16).foldl
            (fun acc k => xor acc (if ((2 * k.val) &&& m.val) == 2 * k.val then c else false)) false = false := by
        decide
      exact heven_cnt mask (by omega) hpop hb_h

theorem l5_min_normSq (v : Fin 32 → ℝ) (hv : InL5 v) (hne : v ≠ 0) :
    (24 : ℝ) ≤ normSq v := by
  obtain ⟨z, h, hh, hvz, hpar, hebch, hsum8⟩ := hv
  have hznz : ∃ i : Fin 32, z i ≠ 0 := by
    by_contra hall; push Not at hall
    apply hne; funext i; rw [hvz i, hall i]; simp
  rcases hh with rfl | rfl
  · let b : Fin 32 → Bool := fun i => decide ((z i / 2) % 2 = 1)
    have hbeq : (fun i : Fin 32 => decide (((z i - 0) / 2) % 2 = 1)) = b := by
      funext i; simp [b]
    rw [hbeq] at hebch
    by_cases hbnz : ∃ i : Fin 32, b i = true
    · have hcard6 := ebch32_min_weight_ge_6 b hebch hbnz
      have hge4 : ∀ i ∈ Finset.univ.filter (fun j : Fin 32 => b j = true), (4 : ℝ) ≤ v i ^ 2 := by
        intro i hi
        have hbi : (z i / 2) % 2 = 1 := of_decide_eq_true (Finset.mem_filter.mp hi).2
        have hpi := hpar i
        have hsq : (4 : ℤ) ≤ z i ^ 2 := by
          rcases (show z i ≥ 2 ∨ z i ≤ -2 by omega) with h | h <;> nlinarith only [h]
        rw [hvz i]; exact_mod_cast hsq
      calc (24 : ℝ) = 6 * 4 := by norm_num
        _ ≤ ((Finset.univ.filter (fun j : Fin 32 => b j = true)).card : ℝ) * 4 := by
            have : (6 : ℝ) ≤ ((Finset.univ.filter (fun j : Fin 32 => b j = true)).card : ℝ) := by exact_mod_cast hcard6
            linarith
        _ = ∑ _i ∈ Finset.univ.filter (fun j : Fin 32 => b j = true), (4 : ℝ) := by
            rw [Finset.sum_const, nsmul_eq_mul]
        _ ≤ ∑ i ∈ Finset.univ.filter (fun j : Fin 32 => b j = true), v i ^ 2 := Finset.sum_le_sum hge4
        _ ≤ ∑ i : Fin 32, v i ^ 2 :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) (fun i _ _ => sq_nonneg _)
    · push Not at hbnz
      have hdiv4 : ∀ i : Fin 32, z i % 4 = 0 := fun i => by
        have hp := hpar i
        have hb0 : (z i / 2) % 2 ≠ 1 := fun h1 => hbnz i (by simp [b, h1])
        omega
      obtain ⟨i0, hi0⟩ := hznz
      by_cases hbig : 8 ≤ |z i0|
      · have hsq : (64 : ℤ) ≤ z i0 ^ 2 := by
          rcases le_or_gt 0 (z i0) with h | h
          · rw [abs_of_nonneg h] at hbig; nlinarith only [hbig]
          · rw [abs_of_neg h] at hbig; nlinarith only [hbig]
        have h1 : (64 : ℝ) ≤ v i0 ^ 2 := by rw [hvz i0]; exact_mod_cast hsq
        have h2 : v i0 ^ 2 ≤ ∑ i : Fin 32, v i ^ 2 :=
          Finset.single_le_sum (fun i _ => sq_nonneg (v i)) (Finset.mem_univ i0)
        change (24 : ℝ) ≤ ∑ i : Fin 32, v i ^ 2
        linarith
      · have hlt8 : -8 < z i0 ∧ z i0 < 8 := abs_lt.mp (not_le.mp hbig)
        have hi0_4 : z i0 = 4 ∨ z i0 = -4 := by
          have h4 := hdiv4 i0; omega
        have hex_i1 : ∃ i1 : Fin 32, i1 ≠ i0 ∧ z i1 ≠ 0 := by
          by_contra hno; push Not at hno
          have hsum_eq : ∑ i : Fin 32, z i = z i0 := by
            have := Finset.add_sum_erase Finset.univ z (Finset.mem_univ i0)
            have hrest : ∑ i ∈ Finset.univ.erase i0, z i = 0 :=
              Finset.sum_eq_zero fun i hi => hno i (Finset.mem_erase.mp hi).1
            linarith
          rw [hsum_eq] at hsum8; omega
        obtain ⟨i1, hi1ne, hi1nz⟩ := hex_i1
        have h4_1 := hdiv4 i1
        have hsq0 : (16 : ℤ) ≤ z i0 ^ 2 := by
          rcases hi0_4 with h | h <;> rw [h] <;> norm_num
        have hsq1 : (16 : ℤ) ≤ z i1 ^ 2 := by
          rcases (show z i1 ≥ 4 ∨ z i1 ≤ -4 by omega) with h | h <;> nlinarith only [h]
        have hv0 : (16 : ℝ) ≤ v i0 ^ 2 := by rw [hvz i0]; exact_mod_cast hsq0
        have hv1 : (16 : ℝ) ≤ v i1 ^ 2 := by rw [hvz i1]; exact_mod_cast hsq1
        have hpair : v i0 ^ 2 + v i1 ^ 2 ≤ ∑ i : Fin 32, v i ^ 2 := by
          have hsub : ({i0, i1} : Finset (Fin 32)) ⊆ Finset.univ := Finset.subset_univ _
          have h1 := Finset.sum_le_sum_of_subset_of_nonneg hsub (fun i _ _ => sq_nonneg (v i))
          rw [Finset.sum_pair hi1ne.symm] at h1; exact h1
        change (24 : ℝ) ≤ ∑ i : Fin 32, v i ^ 2
        linarith
  · have hge1 : ∀ i : Fin 32, (1 : ℝ) ≤ v i ^ 2 := fun i => by
      have hp := hpar i
      have hsq : (1 : ℤ) ≤ z i ^ 2 := by
        rcases (show z i ≥ 1 ∨ z i ≤ -1 by omega) with h | h <;> nlinarith only [h]
      rw [hvz i]; exact_mod_cast hsq
    calc (24 : ℝ) ≤ 32 := by norm_num
      _ = ∑ _i : Fin 32, (1 : ℝ) := by simp
      _ ≤ ∑ i : Fin 32, v i ^ 2 := Finset.sum_le_sum fun i _ => hge1 i

private lemma four_basis_in_voronoi_L5 (j : Fin 32) :
    VoronoiCell InL5 (fun i => if i = j then (4 : ℝ) else 0) := by
  intro v hv
  rw [normSq_le_distSq_iff]
  obtain ⟨z, h, hh, hvz, hpar, hebch, hsum8⟩ := hv
  have hdot : dotR (fun i => if i = j then (4 : ℝ) else 0) v = 4 * v j := by
    simp [dotR]
  rw [hdot]
  suffices hint : 8 * z j ≤ ∑ i : Fin 32, z i ^ 2 by
    have hr : ((8 * z j : ℤ) : ℝ) ≤ ((∑ i : Fin 32, z i ^ 2 : ℤ) : ℝ) := by exact_mod_cast hint
    simp only [normSq, hvz]; push_cast at hr ⊢; linarith
  by_cases hrange : 1 ≤ z j ∧ z j ≤ 7
  · rcases hh with rfl | rfl
    · let b : Fin 32 → Bool := fun i => decide ((z i / 2) % 2 = 1)
      have hbeq : (fun i : Fin 32 => decide (((z i - 0) / 2) % 2 = 1)) = b := by funext i; simp [b]
      rw [hbeq] at hebch
      have hzj_even := hpar j
      by_cases hzj4 : z j = 4
      · by_cases hbnz : ∃ i : Fin 32, b i = true
        · have hcard6 := ebch32_min_weight_ge_6 b hebch hbnz
          have hbj_f : b j = false := by simp [b, hzj4]
          have hsub_er : Finset.univ.filter (fun i : Fin 32 => b i = true) ⊆ Finset.univ.erase j := by
            intro i hi; refine Finset.mem_erase.mpr ⟨?_, Finset.mem_univ _⟩
            intro heq; subst heq; have := (Finset.mem_filter.mp hi).2; rw [hbj_f] at this; exact Bool.false_ne_true this
          have hrest : 24 ≤ ∑ i ∈ Finset.univ.erase j, z i ^ 2 := by
            calc (24 : ℤ) = 6 * 4 := by norm_num
              _ ≤ ((Finset.univ.filter (fun i : Fin 32 => b i = true)).card : ℤ) * 4 := by
                  have : (6 : ℤ) ≤ ((Finset.univ.filter (fun i : Fin 32 => b i = true)).card : ℤ) := by exact_mod_cast hcard6
                  linarith
              _ = ∑ _i ∈ Finset.univ.filter (fun i : Fin 32 => b i = true), (4 : ℤ) := by
                  rw [Finset.sum_const, nsmul_eq_mul]
              _ ≤ ∑ i ∈ Finset.univ.filter (fun i : Fin 32 => b i = true), z i ^ 2 :=
                  Finset.sum_le_sum fun i hi => by
                    have hbi : (z i / 2) % 2 = 1 := of_decide_eq_true (Finset.mem_filter.mp hi).2
                    have hpi := hpar i
                    rcases (show z i ≥ 2 ∨ z i ≤ -2 by omega) with h | h <;> nlinarith only [h]
              _ ≤ ∑ i ∈ Finset.univ.erase j, z i ^ 2 :=
                  Finset.sum_le_sum_of_subset_of_nonneg hsub_er fun i _ _ => sq_nonneg _
          have hsp := Finset.add_sum_erase Finset.univ (fun i => z i ^ 2) (Finset.mem_univ j)
          rw [hzj4] at hsp ⊢; linarith
        · push Not at hbnz
          have hdiv4 : ∀ i : Fin 32, z i % 4 = 0 := fun i => by
            have hp := hpar i
            have hb0 : (z i / 2) % 2 ≠ 1 := fun h1 => hbnz i (by simp [b, h1])
            omega
          have hex1 : ∃ i1 : Fin 32, i1 ≠ j ∧ z i1 ≠ 0 := by
            by_contra hno; push Not at hno
            have h1 := Finset.add_sum_erase Finset.univ z (Finset.mem_univ j)
            have h2 : ∑ i ∈ Finset.univ.erase j, z i = 0 :=
              Finset.sum_eq_zero fun i hi => hno i (Finset.mem_erase.mp hi).1
            omega
          obtain ⟨i1, hi1ne, hi1nz⟩ := hex1
          have h4_1 := hdiv4 i1
          have hsq1 : (16 : ℤ) ≤ z i1 ^ 2 := by
            rcases (show z i1 ≥ 4 ∨ z i1 ≤ -4 by omega) with h | h <;> nlinarith only [h]
          have hpair : z j ^ 2 + z i1 ^ 2 ≤ ∑ i : Fin 32, z i ^ 2 := by
            have h1 := Finset.sum_le_sum_of_subset_of_nonneg
              (Finset.subset_univ ({j, i1} : Finset (Fin 32))) (fun i _ _ => sq_nonneg (z i))
            rw [Finset.sum_pair hi1ne.symm] at h1; exact h1
          rw [hzj4] at hpair ⊢; linarith
      · have hbj_t : b j = true := by simp only [b, decide_eq_true_eq]; omega
        have hcard6 := ebch32_min_weight_ge_6 b hebch ⟨j, hbj_t⟩
        have hcard5 : 5 ≤ ((Finset.univ.filter (fun i : Fin 32 => b i = true)).erase j).card := by
          rw [Finset.card_erase_of_mem (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hbj_t⟩)]; omega
        have hrest : 20 ≤ ∑ i ∈ Finset.univ.erase j, z i ^ 2 := by
          calc (20 : ℤ) = 5 * 4 := by norm_num
            _ ≤ (((Finset.univ.filter (fun i : Fin 32 => b i = true)).erase j).card : ℤ) * 4 := by
                have : (5 : ℤ) ≤ (((Finset.univ.filter (fun i : Fin 32 => b i = true)).erase j).card : ℤ) := by exact_mod_cast hcard5
                linarith
            _ = ∑ _i ∈ (Finset.univ.filter (fun i : Fin 32 => b i = true)).erase j, (4 : ℤ) := by
                rw [Finset.sum_const, nsmul_eq_mul]
            _ ≤ ∑ i ∈ (Finset.univ.filter (fun i : Fin 32 => b i = true)).erase j, z i ^ 2 :=
                Finset.sum_le_sum fun i hi => by
                  have hbi : (z i / 2) % 2 = 1 := of_decide_eq_true (Finset.mem_filter.mp (Finset.mem_of_mem_erase hi)).2
                  have hpi := hpar i
                  rcases (show z i ≥ 2 ∨ z i ≤ -2 by omega) with h | h <;> nlinarith only [h]
            _ ≤ ∑ i ∈ Finset.univ.erase j, z i ^ 2 :=
                Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset_erase j (Finset.filter_subset _ _))
                  fun i _ _ => sq_nonneg _
        have hsp := Finset.add_sum_erase Finset.univ (fun i => z i ^ 2) (Finset.mem_univ j)
        have hzj26 : z j = 2 ∨ z j = 6 := by omega
        rcases hzj26 with h | h <;> rw [h] at hsp ⊢ <;> linarith
    · have hrest : 31 ≤ ∑ i ∈ Finset.univ.erase j, z i ^ 2 := by
        calc (31 : ℤ) = ((Finset.univ.erase j : Finset (Fin 32)).card : ℤ) := by
              rw [Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, Fintype.card_fin]; norm_num
          _ = ∑ _i ∈ Finset.univ.erase j, (1 : ℤ) := by simp
          _ ≤ ∑ i ∈ Finset.univ.erase j, z i ^ 2 := Finset.sum_le_sum fun i _ => by
              have hp := hpar i
              rcases (show z i ≥ 1 ∨ z i ≤ -1 by omega) with h | h <;> nlinarith only [h]
      have hsp := Finset.add_sum_erase Finset.univ (fun i => z i ^ 2) (Finset.mem_univ j)
      have hsq_nn : 0 ≤ (z j - 4) ^ 2 := sq_nonneg _
      linarith
  · have h1 : 8 * z j ≤ z j ^ 2 := by
      rcases (show z j ≤ 0 ∨ 8 ≤ z j by omega) with h | h <;> nlinarith only [h]
    have h2 : z j ^ 2 ≤ ∑ i : Fin 32, z i ^ 2 :=
      Finset.single_le_sum (fun i _ => sq_nonneg (z i)) (Finset.mem_univ j)
    linarith

/-- Helper: `±4 e_j ± 4 e_k ∈ BW_32 ⊆ L_5` for all distinct `j ≠ k`! -/
private lemma four_pair_in_BW32 (j k : Fin 32) (hjk : j ≠ k) (s1 s2 : ℤ)
    (hs1 : s1 = 4 ∨ s1 = -4) (hs2 : s2 = 4 ∨ s2 = -4) :
    InBW32 (fun i => if i = j then (s1 : ℝ) else if i = k then (s2 : ℝ) else 0) := by
  let z : Fin 32 → ℤ := fun i => if i = j then s1 else if i = k then s2 else 0
  refine ⟨z, 0, Or.inl rfl, fun i => by simp only [z]; split_ifs <;> simp, fun i => ?_, ?_, ?_⟩
  · simp only [z]; rcases hs1 with rfl | rfl <;> rcases hs2 with rfl | rfl <;> split_ifs <;> decide
  · have hb0 : (fun i : Fin 32 => decide (((z i - 0) / 2) % 2 = 1)) = fun _ => false := by
      funext i; simp only [z, sub_zero]
      rcases hs1 with rfl | rfl <;> rcases hs2 with rfl | rfl <;> split_ifs <;> decide
    rw [hb0]; intro mask _
    have : ∀ m : Fin 32, anf32 (fun _ => false) m = false := by decide
    exact this mask
  · have hsum : ∑ i : Fin 32, z i = s1 + s2 := by
      have h1 := Finset.add_sum_erase Finset.univ z (Finset.mem_univ j)
      have h2 := Finset.add_sum_erase (Finset.univ.erase j) z
        (Finset.mem_erase.mpr ⟨hjk.symm, Finset.mem_univ k⟩)
      have hrest : ∑ i ∈ (Finset.univ.erase j).erase k, z i = 0 :=
        Finset.sum_eq_zero fun i hi => by
          have hnk := (Finset.mem_erase.mp hi).1
          have hnj := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
          simp [z, hnj, hnk]
      have hzj : z j = s1 := by simp [z]
      have hzk : z k = s2 := by simp [z, hjk.symm]
      linarith
    rw [hsum]; rcases hs1 with rfl | rfl <;> rcases hs2 with rfl | rfl <;> decide

/-- Unified non-rep-tile core for any lattice `L` with `InBW32 ⊆ L ⊆ InL5` preserved by `phi32`:
    maximizing `dot x (4, 4, 0, ..., 0)` hits a UNIQUE point `s + (4, 4, 0, ..., 0)` on `s + V(phi32 L)`,
    whereas on `⋃_{r ∈ C} (r + V(L))` it contains BOTH `r_max + (4, 0, ...)` and `r_max + (0, 4, ...)`! -/
private lemma phi32_lattice_not_voronoi_reptile
    (L : (Fin 32 → ℝ) → Prop)
    (hBW_sub : ∀ x, InBW32 x → L x)
    (hL_sub : ∀ x, L x → InL5 x)
    (s : Fin 32 → ℝ) (C : Finset (Fin 32 → ℝ)) (hCne : C.Nonempty) :
    ¬ (∀ x : Fin 32 → ℝ, VoronoiCell (fun y => ∃ u, L u ∧ phi32 u = y) (fun i => x i - s i) ↔
        ∃ r ∈ C, VoronoiCell L (fun i => x i - r i)) := by
  intro htile
  have hphi_vor : ∀ y : Fin 32 → ℝ,
      VoronoiCell (fun z => ∃ u, L u ∧ phi32 u = z) y ↔ VoronoiCell L (phi32Inv y) := by
    intro y; constructor
    · intro h v hv
      have h2 := h (phi32 v) ⟨v, hv, rfl⟩
      have hn : normSq y = 2 * normSq (phi32Inv y) := by rw [← phi32_normSq (phi32Inv y), phi32_left_inv]
      have hd : distSq y (phi32 v) = 2 * distSq (phi32Inv y) v := by
        simp only [distSq]
        rw [show (fun i => y i - phi32 v i) = phi32 (fun i => phi32Inv y i - v i) by
          rw [phi32_sub, phi32_left_inv], phi32_normSq]
      linarith
    · rintro h _ ⟨v, hv, rfl⟩
      have h1 := h v hv
      have hn : normSq y = 2 * normSq (phi32Inv y) := by rw [← phi32_normSq (phi32Inv y), phi32_left_inv]
      have hd : distSq y (phi32 v) = 2 * distSq (phi32Inv y) v := by
        simp only [distSq]
        rw [show (fun i => y i - phi32 v i) = phi32 (fun i => phi32Inv y i - v i) by
          rw [phi32_sub, phi32_left_inv], phi32_normSq]
      linarith
  let e0 : Fin 32 → ℝ := fun i => if i = 0 then 4 else 0
  let e1 : Fin 32 → ℝ := fun i => if i = 1 then 4 else 0
  let w : Fin 32 → ℝ := fun i => if i = 0 then 4 else if i = 1 then 4 else 0
  have hw_L : L w := hBW_sub w (four_pair_in_BW32 0 1 (by decide) 4 4 (Or.inl rfl) (Or.inl rfl))
  have he0_V : VoronoiCell L e0 := fun v hv => four_basis_in_voronoi_L5 0 v (hL_sub v hv)
  have he1_V : VoronoiCell L e1 := fun v hv => four_basis_in_voronoi_L5 1 v (hL_sub v hv)
  obtain ⟨rm, hrm_mem, hrm_max⟩ := Finset.exists_max_image C (fun r => r 0 + r 1) hCne
  let p0 : Fin 32 → ℝ := fun i => rm i + e0 i
  let p1 : Fin 32 → ℝ := fun i => rm i + e1 i
  have hp0_phi : VoronoiCell L (phi32Inv (fun i => p0 i - s i)) :=
    (hphi_vor _).mp ((htile p0).mpr ⟨rm, hrm_mem, by convert he0_V using 1; funext i; simp [p0]⟩)
  have hp1_phi : VoronoiCell L (phi32Inv (fun i => p1 i - s i)) :=
    (hphi_vor _).mp ((htile p1).mpr ⟨rm, hrm_mem, by convert he1_V using 1; funext i; simp [p1]⟩)
  -- `qtop = s + w` lies in `s + V(phi32 L)` because `phi32Inv w = e0 ∈ V(L)`!
  let qtop : Fin 32 → ℝ := fun i => s i + w i
  have hqtop_in : VoronoiCell (fun z => ∃ u, L u ∧ phi32 u = z) (fun i => qtop i - s i) := by
    rw [hphi_vor]
    convert he0_V using 1
    funext i
    simp only [phi32Inv, qtop, w, e0]
    by_cases h0 : i = 0
    · subst h0; norm_num
    · by_cases h1 : i = 1
      · subst h1; norm_num
      · have h2k : (⟨2 * (i.val / 2), by omega⟩ : Fin 32) ≠ 0 ∧ (⟨2 * (i.val / 2), by omega⟩ : Fin 32) ≠ 1 := by
          constructor <;> (intro heq; exact absurd (congr_arg Fin.val heq) (by dsimp only; omega))
        have h2k1 : (⟨2 * (i.val / 2) + 1, by omega⟩ : Fin 32) ≠ 0 ∧ (⟨2 * (i.val / 2) + 1, by omega⟩ : Fin 32) ≠ 1 := by
          constructor <;> (intro heq; exact absurd (congr_arg Fin.val heq) (by dsimp only; omega))
        simp [h0, h2k.1, h2k.2, h2k1.1, h2k1.2]
  obtain ⟨r', hr'_mem, hr'_V⟩ := (htile qtop).mp hqtop_in
  have hr'_le : (qtop 0 - r' 0) + (qtop 1 - r' 1) ≤ 4 := by
    have h1 := (normSq_le_distSq_iff (fun i => qtop i - r' i) w).mp (hr'_V w hw_L)
    have hwn : normSq w = 32 := by
      simp only [normSq, w]
      have hsp0 := Finset.add_sum_erase Finset.univ (fun i : Fin 32 => (if i = 0 then (4 : ℝ) else if i = 1 then 4 else 0) ^ 2) (Finset.mem_univ 0)
      have hsp1 := Finset.add_sum_erase (Finset.univ.erase 0) (fun i : Fin 32 => (if i = 0 then (4 : ℝ) else if i = 1 then 4 else 0) ^ 2)
        (Finset.mem_erase.mpr ⟨by decide, Finset.mem_univ 1⟩)
      have hrest : ∑ i ∈ ((Finset.univ : Finset (Fin 32)).erase 0).erase 1, (if i = 0 then (4 : ℝ) else if i = 1 then 4 else 0) ^ 2 = 0 :=
        Finset.sum_eq_zero fun i hi => by
          have h1' := (Finset.mem_erase.mp hi).1
          have h0' := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
          simp [h0', h1']
      simp only [↓reduceIte, show (1 : Fin 32) ≠ 0 by decide] at hsp0 hsp1
      linarith
    have hdw : dotR (fun i => qtop i - r' i) w = 4 * (qtop 0 - r' 0) + 4 * (qtop 1 - r' 1) := by
      simp only [dotR, w]
      have hsp0 := Finset.add_sum_erase Finset.univ (fun i : Fin 32 => (qtop i - r' i) * (if i = 0 then (4 : ℝ) else if i = 1 then 4 else 0)) (Finset.mem_univ 0)
      have hsp1 := Finset.add_sum_erase (Finset.univ.erase 0) (fun i : Fin 32 => (qtop i - r' i) * (if i = 0 then (4 : ℝ) else if i = 1 then 4 else 0))
        (Finset.mem_erase.mpr ⟨by decide, Finset.mem_univ 1⟩)
      have hrest : ∑ i ∈ ((Finset.univ : Finset (Fin 32)).erase 0).erase 1, (qtop i - r' i) * (if i = 0 then (4 : ℝ) else if i = 1 then 4 else 0) = 0 :=
        Finset.sum_eq_zero fun i hi => by
          have h1' := (Finset.mem_erase.mp hi).1
          have h0' := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
          simp [h0', h1']
      simp only [↓reduceIte, show (1 : Fin 32) ≠ 0 by decide] at hsp0 hsp1
      linarith
    linarith
  have hrm_ge : s 0 + s 1 + 4 ≤ rm 0 + rm 1 := by
    have := hrm_max r' hr'_mem
    simp only [qtop, w, ↓reduceIte, show (1 : Fin 32) ≠ 0 by decide] at hr'_le
    linarith
  -- For any `u ∈ V(L)` with `u 0 ≥ 4`, testing `u` against `4 e_0 + 4 e_1` and `4 e_0 - 4 e_1` forces `u 1 = 0`!
  have hu1_zero : ∀ u : Fin 32 → ℝ, VoronoiCell L u → 4 ≤ u 0 → u 1 = 0 := by
    intro u hu hu0
    have htest : ∀ s2 : ℤ, s2 = 4 ∨ s2 = -4 → 4 * u 0 + (s2 : ℝ) * u 1 ≤ 16 := by
      intro s2 hs2
      let v : Fin 32 → ℝ := fun i => if i = 0 then 4 else if i = 1 then (s2 : ℝ) else 0
      have hvL : L v := hBW_sub v (four_pair_in_BW32 0 1 (by decide) 4 s2 (Or.inl rfl) hs2)
      have h1 := (normSq_le_distSq_iff u v).mp (hu v hvL)
      have hvn : normSq v = 32 := by
        simp only [normSq, v]
        have hsp0 := Finset.add_sum_erase Finset.univ (fun i : Fin 32 => (if i = 0 then (4 : ℝ) else if i = 1 then (s2 : ℝ) else 0) ^ 2) (Finset.mem_univ 0)
        have hsp1 := Finset.add_sum_erase (Finset.univ.erase 0) (fun i : Fin 32 => (if i = 0 then (4 : ℝ) else if i = 1 then (s2 : ℝ) else 0) ^ 2)
          (Finset.mem_erase.mpr ⟨by decide, Finset.mem_univ 1⟩)
        have hrest : ∑ i ∈ ((Finset.univ : Finset (Fin 32)).erase 0).erase 1, (if i = 0 then (4 : ℝ) else if i = 1 then (s2 : ℝ) else 0) ^ 2 = 0 :=
          Finset.sum_eq_zero fun i hi => by
            have h1' := (Finset.mem_erase.mp hi).1
            have h0' := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
            simp [h0', h1']
        simp only [↓reduceIte, show (1 : Fin 32) ≠ 0 by decide] at hsp0 hsp1
        rw [hrest, add_zero] at hsp1
        rw [← hsp1] at hsp0
        rw [← hsp0]
        rcases hs2 with rfl | rfl <;> norm_num
      have hdv : dotR u v = 4 * u 0 + (s2 : ℝ) * u 1 := by
        simp only [dotR, v]
        have hsp0 := Finset.add_sum_erase Finset.univ (fun i : Fin 32 => u i * (if i = 0 then (4 : ℝ) else if i = 1 then (s2 : ℝ) else 0)) (Finset.mem_univ 0)
        have hsp1 := Finset.add_sum_erase (Finset.univ.erase 0) (fun i : Fin 32 => u i * (if i = 0 then (4 : ℝ) else if i = 1 then (s2 : ℝ) else 0))
          (Finset.mem_erase.mpr ⟨by decide, Finset.mem_univ 1⟩)
        have hrest : ∑ i ∈ ((Finset.univ : Finset (Fin 32)).erase 0).erase 1, u i * (if i = 0 then (4 : ℝ) else if i = 1 then (s2 : ℝ) else 0) = 0 :=
          Finset.sum_eq_zero fun i hi => by
            have h1' := (Finset.mem_erase.mp hi).1
            have h0' := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
            simp [h0', h1']
        simp only [↓reduceIte, show (1 : Fin 32) ≠ 0 by decide] at hsp0 hsp1
        linarith
      linarith
    have hp := htest 4 (Or.inl rfl); push_cast at hp
    have hm := htest (-4) (Or.inr rfl); push_cast at hm
    linarith
  have h0_z := hu1_zero _ hp0_phi (by simp only [phi32Inv, p0, e0]; norm_num; linarith)
  have h1_z := hu1_zero _ hp1_phi (by simp only [phi32Inv, p1, e1]; norm_num; linarith)
  simp only [phi32Inv, p0, p1, e0, e1] at h0_z h1_z
  norm_num at h0_z h1_z
  linarith

theorem L5_phi32_not_voronoi_reptile (s : Fin 32 → ℝ)
    (C : Finset (Fin 32 → ℝ)) (hCne : C.Nonempty) :
    ¬ (∀ x : Fin 32 → ℝ, VoronoiCell InPhi32L5 (fun i => x i - s i) ↔
        ∃ r ∈ C, VoronoiCell InL5 (fun i => x i - r i)) :=
  phi32_lattice_not_voronoi_reptile InL5 bw32_subset_l5 (fun _ h => h) s C hCne

theorem BW32_phi32_not_voronoi_reptile (s : Fin 32 → ℝ)
    (C : Finset (Fin 32 → ℝ)) (hCne : C.Nonempty) :
    ¬ (∀ x : Fin 32 → ℝ, VoronoiCell InPhi32BW32 (fun i => x i - s i) ↔
        ∃ r ∈ C, VoronoiCell InBW32 (fun i => x i - r i)) :=
  phi32_lattice_not_voronoi_reptile InBW32 (fun _ h => h) bw32_subset_l5 s C hCne

/-! ### Part C: Continuous Lebesgue-Measure Parallel-Axis & Symmetric-Difference Excess Formulas -/

open scoped Pointwise

/-- Helper: translation-invariance of Lebesgue set integral on `Fin d → ℝ`. -/
private lemma setIntegral_add_left_image {d : ℕ} (r : Fin d → ℝ) (V : Set (Fin d → ℝ))
    (f : (Fin d → ℝ) → ℝ) :
    ∫ x in (fun u => r + u) '' V, f x ∂volume = ∫ u in V, f (r + u) ∂volume := by
  have hmp : MeasurePreserving (fun u : Fin d → ℝ => r + u) volume volume :=
    measurePreserving_add_left volume r
  have hemb : MeasurableEmbedding (fun u : Fin d → ℝ => r + u) :=
    measurableEmbedding_addLeft r
  exact hmp.setIntegral_image_emb hemb f V

private lemma setIntegral_sub_right_image {d : ℕ} (c : Fin d → ℝ) (A : Set (Fin d → ℝ))
    (f : (Fin d → ℝ) → ℝ) :
    ∫ x in (fun y => y - c) '' A, f x ∂volume = ∫ y in A, f (y - c) ∂volume := by
  have hmp : MeasurePreserving (fun y : Fin d → ℝ => y - c) volume volume := by
    simpa [sub_eq_add_neg] using measurePreserving_add_right volume (-c)
  have hemb : MeasurableEmbedding (fun y : Fin d → ℝ => y - c) := by
    simpa [sub_eq_add_neg] using measurableEmbedding_addRight (-c)
  exact hmp.setIntegral_image_emb hemb f A

/-- Helper: central symmetry `(-·) '' V = V` forces `∫_V u_i = 0` for every coordinate `i`. -/
private lemma setIntegral_coord_eq_zero_of_symm {d : ℕ} (V : Set (Fin d → ℝ))
    (hVsymm : (fun u => -u) '' V = V) (i : Fin d) :
    ∫ u in V, u i ∂volume = 0 := by
  have hmp : MeasurePreserving (fun u : Fin d → ℝ => -u) volume volume := by
    refine ⟨measurable_neg, Measure.ext fun s hs => ?_⟩
    rw [Measure.map_apply measurable_neg hs]
    have hpre : (fun u : Fin d → ℝ => -u) ⁻¹' s = (-1 : ℝ) • s := by
      ext u
      simp only [Set.mem_preimage, Set.mem_smul_set, neg_smul, one_smul]
      exact ⟨fun h => ⟨-u, h, neg_neg u⟩, fun ⟨v, hv, hvu⟩ => by rw [← hvu, neg_neg]; exact hv⟩
    rw [hpre, Measure.addHaar_smul]
    simp
  have hemb : MeasurableEmbedding (fun u : Fin d → ℝ => -u) :=
    measurableEmbedding_neg
  have h1 : ∫ u in V, u i ∂volume = ∫ u in V, -(u i) ∂volume := by
    conv_lhs => rw [← hVsymm]
    rw [hmp.setIntegral_image_emb hemb (fun u => u i) V]
    rfl
  rw [integral_neg] at h1
  linarith

/-- **Continuous Lebesgue-Measure Parallel-Axis Identity on `ℝ^d`:** -/
theorem continuous_parallel_axis_identity {d : ℕ}
    (V : Set (Fin d → ℝ)) (hVm : MeasurableSet V)
    (hVfin : volume V ≠ ⊤)
    (hVsymm : (fun u => -u) '' V = V)
    (hVint : IntegrableOn (fun u => normSq u) V volume)
    (hVcoord : ∀ i : Fin d, IntegrableOn (fun u => u i) V volume)
    (C : Finset (Fin d → ℝ))
    (hdisj : Set.Pairwise (C : Set (Fin d → ℝ)) (fun r1 r2 =>
      Disjoint ((fun u => r1 + u) '' V) ((fun u => r2 + u) '' V)))
    (μC : Fin d → ℝ) :
    ∫ x in (⋃ r ∈ C, (fun u => r + u) '' V), distSq x μC ∂volume =
      (volume V).toReal * (∑ r ∈ C, distSq r μC) +
      (C.card : ℝ) * ∫ u in V, normSq u ∂volume := by
  -- For each `r ∈ C`, `(r + ·) '' V` is measurable and `distSq · μC` is integrable on it
  have hmeas : ∀ r ∈ C, MeasurableSet ((fun u => r + u) '' V) := fun r _ =>
    (measurableEmbedding_addLeft r).measurableSet_image.mpr hVm
  have h_expand : ∀ (r u : Fin d → ℝ),
      distSq (r + u) μC = distSq r μC + 2 * (∑ i : Fin d, (r i - μC i) * u i) + normSq u := by
    intro r u
    simp only [distSq, normSq, Pi.add_apply]
    have hpt : ∀ i : Fin d, (r i + u i - μC i) ^ 2 =
        (r i - μC i) ^ 2 + 2 * ((r i - μC i) * u i) + u i ^ 2 := fun i => by ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hint_shift : ∀ r : Fin d → ℝ,
      IntegrableOn (fun u => distSq (r + u) μC) V volume := by
    intro r
    simp_rw [h_expand r]
    have hconst : IntegrableOn (fun _ : Fin d → ℝ => distSq r μC) V volume :=
      integrableOn_const hVfin
    have hlin : IntegrableOn (fun u : Fin d → ℝ => 2 * ∑ i : Fin d, (r i - μC i) * u i) V volume := by
      refine Integrable.const_mul ?_ 2
      refine integrable_finsetSum Finset.univ fun i _ => ?_
      exact (hVcoord i).const_mul (r i - μC i)
    exact (hconst.add hlin).add hVint
  have hint_tile : ∀ r ∈ C, IntegrableOn (fun x => distSq x μC) ((fun u => r + u) '' V) volume := by
    intro r _
    have hmp : MeasurePreserving (fun u : Fin d → ℝ => r + u) volume volume :=
      measurePreserving_add_left volume r
    have hemb : MeasurableEmbedding (fun u : Fin d → ℝ => r + u) :=
      measurableEmbedding_addLeft r
    exact (hmp.integrableOn_image hemb).mpr (hint_shift r)
  rw [integral_biUnion_finset C hmeas hdisj hint_tile]
  have htile_eval : ∀ r ∈ C,
      ∫ x in (fun u => r + u) '' V, distSq x μC ∂volume =
      (volume V).toReal * distSq r μC + ∫ u in V, normSq u ∂volume := by
    intro r _
    rw [setIntegral_add_left_image r V (fun x => distSq x μC)]
    simp_rw [h_expand r]
    have hconst : IntegrableOn (fun _ : Fin d → ℝ => distSq r μC) V volume :=
      integrableOn_const hVfin
    have hlin : IntegrableOn (fun u : Fin d → ℝ => 2 * ∑ i : Fin d, (r i - μC i) * u i) V volume := by
      refine Integrable.const_mul ?_ 2
      refine integrable_finsetSum Finset.univ fun i _ => (hVcoord i).const_mul (r i - μC i)
    have hconst_lin : IntegrableOn (fun u : Fin d → ℝ => distSq r μC + 2 * ∑ i : Fin d, (r i - μC i) * u i) V volume :=
      hconst.add hlin
    rw [integral_add hconst_lin hVint, integral_add hconst hlin]
    have hlin0 : ∫ u in V, (2 * ∑ i : Fin d, (r i - μC i) * u i) ∂volume = 0 := by
      rw [integral_const_mul, integral_finsetSum Finset.univ (fun i _ => (hVcoord i).const_mul (r i - μC i))]
      have hterm0 : ∀ i : Fin d, ∫ u in V, (r i - μC i) * u i ∂volume = 0 := fun i => by
        rw [integral_const_mul, setIntegral_coord_eq_zero_of_symm V hVsymm i, mul_zero]
      simp_rw [hterm0]; simp
    rw [hlin0, add_zero, setIntegral_const, smul_eq_mul, Measure.real_def]
  rw [Finset.sum_congr rfl htile_eval, Finset.sum_add_distrib, ← Finset.mul_sum,
      Finset.sum_const, nsmul_eq_mul]

/-- **Continuous Symmetric-Difference Excess Distortion Identity on `ℝ^d`:** -/
theorem continuous_symm_diff_excess_identity {d : ℕ}
    (S0 Vc : Set (Fin d → ℝ))
    (hS0m : MeasurableSet S0) (hVcm : MeasurableSet Vc)
    (hS0i : IntegrableOn (fun x => normSq x) S0 volume)
    (hVci : IntegrableOn (fun x => normSq x) Vc volume) :
    (∫ x in S0, normSq x ∂volume) - (∫ x in Vc, normSq x ∂volume) =
      (∫ x in S0 \ Vc, normSq x ∂volume) - (∫ x in Vc \ S0, normSq x ∂volume) := by
  have h1 := integral_inter_add_sdiff hVcm hS0i
  have h2 := integral_inter_add_sdiff hS0m hVci
  rw [Set.inter_comm Vc S0] at h2
  linarith

/-- **Strict Continuous Voronoi-Folding Excess Distortion (`ΔD_nest > 0`) on `ℝ^d`:** -/
theorem continuous_voronoi_folding_strict_excess {d : ℕ} {ι : Type*} [DecidableEq ι]
    (I : Finset ι) (c : ι → (Fin d → ℝ)) (A : ι → Set (Fin d → ℝ))
    (hAm : ∀ k ∈ I, MeasurableSet (A k))
    (hdisjS : Set.Pairwise (I : Set ι) (fun k1 k2 => Disjoint (A k1) (A k2)))
    (hdisjV : Set.Pairwise (I : Set ι) (fun k1 k2 =>
      Disjoint ((fun x => x - c k1) '' A k1) ((fun x => x - c k2) '' A k2)))
    (hAi : ∀ k ∈ I, IntegrableOn (fun x => normSq x) (A k) volume)
    (hVi : ∀ k ∈ I, IntegrableOn (fun x => normSq x) ((fun x => x - c k) '' A k) volume)
    (hle : ∀ k ∈ I, ∀ x ∈ A k, normSq (x - c k) ≤ normSq x)
    (k0 : ι) (hk0 : k0 ∈ I)
    (hpos : 0 < volume (A k0))
    (hstrict : ∀ x ∈ A k0, normSq (x - c k0) < normSq x) :
    ∫ x in (⋃ k ∈ I, (fun y => y - c k) '' A k), normSq x ∂volume <
      ∫ x in (⋃ k ∈ I, A k), normSq x ∂volume := by
  have hVm : ∀ k ∈ I, MeasurableSet ((fun y => y - c k) '' A k) := fun k hk => by
    have hemb : MeasurableEmbedding (fun y : Fin d → ℝ => y - c k) := by
      simpa [sub_eq_add_neg] using measurableEmbedding_addRight (-c k)
    exact hemb.measurableSet_image.mpr (hAm k hk)
  rw [integral_biUnion_finset I hVm hdisjV hVi, integral_biUnion_finset I hAm hdisjS hAi]
  have hpiece_eq : ∀ k ∈ I,
      ∫ x in (fun y => y - c k) '' A k, normSq x ∂volume =
      ∫ y in A k, normSq (y - c k) ∂volume := fun k _ =>
    setIntegral_sub_right_image (c k) (A k) normSq
  rw [Finset.sum_congr rfl hpiece_eq]
  have hshift_int : ∀ k ∈ I, IntegrableOn (fun y => normSq (y - c k)) (A k) volume := by
    intro k hk
    have hmp : MeasurePreserving (fun y : Fin d → ℝ => y - c k) volume volume := by
      simpa [sub_eq_add_neg] using measurePreserving_add_right volume (-c k)
    have hemb : MeasurableEmbedding (fun y : Fin d → ℝ => y - c k) := by
      simpa [sub_eq_add_neg] using measurableEmbedding_addRight (-c k)
    exact (hmp.integrableOn_image hemb).mp (hVi k hk)
  refine Finset.sum_lt_sum ?_ ⟨k0, hk0, ?_⟩
  · intro k hk
    exact setIntegral_mono_on (hshift_int k hk) (hAi k hk) (hAm k hk) (hle k hk)
  · -- Strict inequality on piece `k0`: `0 < ∫_{A k0} (normSq y - normSq (y - c k0))`!
    have hdiff_int : IntegrableOn (fun y => normSq y - normSq (y - c k0)) (A k0) volume :=
      (hAi k0 hk0).sub (hshift_int k0 hk0)
    have hdiff_nn : 0 ≤ᵐ[volume.restrict (A k0)] (fun y => normSq y - normSq (y - c k0)) :=
      (ae_restrict_iff' (hAm k0 hk0)).mpr (Filter.Eventually.of_forall fun y hy => sub_nonneg.mpr (hle k0 hk0 y hy))
    have hsupp : Function.support (fun y => normSq y - normSq (y - c k0)) ∩ A k0 = A k0 := by
      ext y; simp only [Set.mem_inter_iff, Function.mem_support, ne_eq, and_iff_right_iff_imp]
      intro hy; linarith [hstrict y hy]
    have hpos_int : 0 < ∫ y in A k0, (normSq y - normSq (y - c k0)) ∂volume := by
      rw [setIntegral_pos_iff_support_of_nonneg_ae hdiff_nn hdiff_int, hsupp]
      exact hpos
    rw [integral_sub (hAi k0 hk0) (hshift_int k0 hk0)] at hpos_int
    linarith

end BFBMNestedLattice
