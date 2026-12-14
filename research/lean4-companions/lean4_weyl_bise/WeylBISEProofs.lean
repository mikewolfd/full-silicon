/-
  WeylBISEProofs.lean
  ===================
  Complete pure-kernel Lean 4.36 machine-checked proofs for all 18 frozen theorems in
  `WeylBISESpec.lean` (Suite 3 `fs-ohy7`, Open-Math Cluster 1):
    - Group 1A-(i): Abstract 4-Step Affine Weyl Alcove Global Optimality Theorem
    - Group 1A-(ii): Infinite Voronoi Characterizations of `D_d` and `E_8`, coset partitions,
      orbit covering, and unconditional global optimality certificates for `2D_4 ⊂ D_4`,
      `4D_4 ⊂ D_4`, and `2E_8 ⊂ E_8` (including deep-hole distance `1` and refutation
      `9231/4096 < 19/8 < 195/64`)
    - Group 1B-a: Even-cardinality Construction-A parity-decoupling bijection and pure-kernel
      ASTC `BISE` Diophantine minimality (`q = 3, 5, 7`)
    - Group 1C-alg: Depth-3 `16D` `HiDM` (`Full E_8 ⊕ E_8`) exact disjointness, `2^40`
      cardinality, schedule-derived zero-remainder L1/L2/honest-L0 table budget, and formal
      `D_4^* / D_4` glue-coset `E_8 ⊕ E_8` embedding with concrete `2^40`-element witness

  Zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms.
-/

import WeylBISEDefs
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Lattice
import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Data.List.Nodup
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Tauto

open scoped BigOperators Matrix
open WeylBISE

/-! ### Private Algebraic Primitives on `Vec d` -/

private lemma int_ediv_eq (a b : ℤ) : a.ediv b = a / b := rfl
private lemma int_emod_eq (a b : ℤ) : a.emod b = a % b := rfl

private lemma dvd4_mul_even (a b : ℤ) (ha : a % 2 = 0) (hb : b % 2 = 0) : (4 : ℤ) ∣ a * b :=
  ⟨(a / 2) * (b / 2), by
    have h1 : a = 2 * (a / 2) := by omega
    have h2 : b = 2 * (b / 2) := by omega
    calc a * b = (2 * (a / 2)) * (2 * (b / 2)) := by rw [← h1, ← h2]
      _ = 4 * ((a / 2) * (b / 2)) := by ring⟩

private lemma eq_of_sub_eq_mul_of_lt (s a b : ℕ) (ha : a < s) (hb : b < s) (q : ℤ)
    (h : (b : ℤ) - (a : ℤ) = (s : ℤ) * q) : a = b := by
  have hq0 : q = 0 := by nlinarith
  rw [hq0, mul_zero] at h
  omega

private lemma fin4_mk_eq :
    (⟨0, by decide⟩ : Fin 4) = 0 ∧ (⟨1, by decide⟩ : Fin 4) = 1 ∧
    (⟨2, by decide⟩ : Fin 4) = 2 ∧ (⟨3, by decide⟩ : Fin 4) = 3 :=
  ⟨rfl, rfl, rfl, rfl⟩

private lemma fin8_mk_eq :
    (⟨0, by decide⟩ : Fin 8) = 0 ∧ (⟨1, by decide⟩ : Fin 8) = 1 ∧
    (⟨2, by decide⟩ : Fin 8) = 2 ∧ (⟨3, by decide⟩ : Fin 8) = 3 ∧
    (⟨4, by decide⟩ : Fin 8) = 4 ∧ (⟨5, by decide⟩ : Fin 8) = 5 ∧
    (⟨6, by decide⟩ : Fin 8) = 6 ∧ (⟨7, by decide⟩ : Fin 8) = 7 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

private lemma vdot_comm {d : ℕ} (u v : Vec d) : vdot u v = vdot v u := by
  simp only [vdot, mul_comm]

private lemma vdot_add_left {d : ℕ} (u v w : Vec d) :
    vdot (u + v) w = vdot u w + vdot v w := by
  simp only [vdot, Pi.add_apply, add_mul, Finset.sum_add_distrib]

private lemma vdot_add_right {d : ℕ} (u v w : Vec d) :
    vdot u (v + w) = vdot u v + vdot u w := by
  simp only [vdot, Pi.add_apply, mul_add, Finset.sum_add_distrib]

private lemma vdot_sub_left {d : ℕ} (u v w : Vec d) :
    vdot (u - v) w = vdot u w - vdot v w := by
  simp only [vdot, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]

private lemma vdot_sub_right {d : ℕ} (u v w : Vec d) :
    vdot u (v - w) = vdot u v - vdot u w := by
  simp only [vdot, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]

private lemma vdot_smul_left {d : ℕ} (c : ℝ) (u v : Vec d) :
    vdot (c • u) v = c * vdot u v := by
  simp only [vdot, Pi.smul_apply, smul_eq_mul, mul_assoc, Finset.mul_sum]

private lemma vdot_smul_right {d : ℕ} (c : ℝ) (u v : Vec d) :
    vdot u (c • v) = c * vdot u v := by
  rw [vdot_comm, vdot_smul_left, vdot_comm]

private lemma vdot_neg_left {d : ℕ} (u v : Vec d) : vdot (-u) v = -vdot u v := by
  simp only [vdot, Pi.neg_apply, neg_mul, Finset.sum_neg_distrib]

private lemma vdot_self {d : ℕ} (u : Vec d) : vdot u u = vnormSq u := by
  simp only [vdot, vnormSq, sq]

private lemma vnormSq_nonneg {d : ℕ} (u : Vec d) : 0 ≤ vnormSq u :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

private lemma vnormSq_eq_zero_iff {d : ℕ} (u : Vec d) : vnormSq u = 0 ↔ u = 0 := by
  constructor
  · intro h
    unfold vnormSq at h
    funext i
    have h0 : (u i) ^ 2 = 0 := by
      have hle := Finset.single_le_sum (f := fun j : Fin d => (u j) ^ 2)
        (fun j _ => sq_nonneg (u j)) (Finset.mem_univ i)
      linarith [sq_nonneg (u i)]
    exact sq_eq_zero_iff.mp h0
  · intro h
    subst h
    simp [vnormSq]

private lemma vnormSq_add {d : ℕ} (u v : Vec d) :
    vnormSq (u + v) = vnormSq u + 2 * vdot u v + vnormSq v := by
  simp only [vnormSq, vdot, Pi.add_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

private lemma vnormSq_sub {d : ℕ} (u v : Vec d) :
    vnormSq (u - v) = vnormSq u - 2 * vdot u v + vnormSq v := by
  simp only [vnormSq, vdot, Pi.sub_apply, Finset.mul_sum, ← Finset.sum_sub_distrib,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

private lemma vnormSq_smul {d : ℕ} (c : ℝ) (u : Vec d) :
    vnormSq (c • u) = c ^ 2 * vnormSq u := by
  simp only [vnormSq, Pi.smul_apply, smul_eq_mul, mul_pow, Finset.mul_sum]

private lemma vdistSq_comm {d : ℕ} (u v : Vec d) : vdistSq u v = vdistSq v u := by
  simp only [vdistSq, vnormSq, Pi.sub_apply]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

private lemma vdistSq_expand {d : ℕ} (u v : Vec d) :
    vdistSq u v = vnormSq u - 2 * vdot u v + vnormSq v :=
  vnormSq_sub u v

private lemma vdistSq_sub_eq {d : ℕ} (u v t : Vec d) :
    vdistSq v t - vdistSq u t = vnormSq v - vnormSq u - 2 * vdot (v - u) t := by
  rw [vdistSq_expand, vdistSq_expand, vdot_sub_left]
  ring

private lemma vdistSq_zero {d : ℕ} (u : Vec d) : vdistSq u 0 = vnormSq u := by
  simp [vdistSq]

private lemma WeylBISE.IntegralLattice.sub_mem {d : ℕ} (L : IntegralLattice d)
    {u v : Vec d} (hu : u ∈ L.mem) (hv : v ∈ L.mem) : u - v ∈ L.mem := by
  rw [sub_eq_add_neg]
  exact L.add_mem hu (L.neg_mem hv)

private lemma WeylBISE.IntegralLattice.nsmul_mem {d : ℕ} (L : IntegralLattice d)
    (n : ℕ) {u : Vec d} (hu : u ∈ L.mem) : (n : ℝ) • u ∈ L.mem := by
  induction n with
  | zero => simpa using L.zero_mem
  | succ k ih =>
    have h : ((k + 1 : ℕ) : ℝ) • u = (k : ℝ) • u + u := by
      funext i; simp only [Pi.smul_apply, Pi.add_apply, smul_eq_mul]; push_cast; ring
    rw [h]
    exact L.add_mem ih hu

private lemma WeylBISE.IntegralLattice.zsmul_mem {d : ℕ} (L : IntegralLattice d)
    (z : ℤ) {u : Vec d} (hu : u ∈ L.mem) : (z : ℝ) • u ∈ L.mem := by
  cases z with
  | ofNat n =>
    simpa using L.nsmul_mem n hu
  | negSucc n =>
    have h : (Int.negSucc n : ℝ) • u = -(((n + 1 : ℕ) : ℝ) • u) := by
      funext i; simp [Int.cast_negSucc]; ring
    rw [h]
    exact L.neg_mem (L.nsmul_mem (n + 1) hu)

/-! ### Group 1A-(i): Abstract 4-Step Affine Weyl Alcove Global Optimality Theorem -/

theorem fdVar_paraboloid_identity {d : ℕ} {ι : Type*} [Fintype ι] [Nonempty ι]
    (R : ι → Vec d) (t : Vec d) :
    avgDistSq R t = fdVar R + vnormSq (t - fdCentroid R) ∧
    fdVar R ≤ avgDistSq R t ∧
    (fdVar R = avgDistSq R t ↔ t = fdCentroid R) := by
  have hMpos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hMne : (Fintype.card ι : ℝ) ≠ 0 := hMpos.ne'
  have hparab : avgDistSq R t = fdVar R + vnormSq (t - fdCentroid R) := by
    unfold fdVar avgDistSq
    have hsum :
        (∑ c : ι, vdistSq (R c) t) =
          (∑ c : ι, vdistSq (R c) (fdCentroid R)) +
            (Fintype.card ι : ℝ) * vnormSq (t - fdCentroid R) := by
      have hterm : ∀ c : ι,
          vdistSq (R c) t =
            vdistSq (R c) (fdCentroid R) -
              2 * vdot (R c - fdCentroid R) (t - fdCentroid R) +
              vnormSq (t - fdCentroid R) := by
        intro c
        have hsplit : R c - t = (R c - fdCentroid R) - (t - fdCentroid R) := by
          funext i; simp
        rw [vdistSq, hsplit, vnormSq_sub, vdistSq]
      simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      have hcross : (∑ c : ι, vdot (R c - fdCentroid R) (t - fdCentroid R)) = 0 := by
        simp only [vdot, Pi.sub_apply]
        rw [Finset.sum_comm]
        refine Finset.sum_eq_zero (fun j _ => ?_)
        rw [← Finset.sum_mul]
        have hzero : (∑ c : ι, (R c j - fdCentroid R j)) = 0 := by
          rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
          unfold fdCentroid
          field_simp [hMne]
          ring
        rw [hzero, zero_mul]
      rw [hcross, mul_zero, sub_zero, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    rw [hsum, add_div, mul_div_cancel_left₀ _ hMne]
  refine ⟨hparab, ?_, ?_⟩
  · linarith [vnormSq_nonneg (t - fdCentroid R)]
  · rw [hparab]
    constructor
    · intro heq
      have h0 : vnormSq (t - fdCentroid R) = 0 := by linarith
      have hsub := (vnormSq_eq_zero_iff (t - fdCentroid R)).mp h0
      exact sub_eq_zero.mp hsub
    · intro ht
      subst ht
      simp [vnormSq]

theorem cosetEnergy_exists_unique {d : ℕ} {ι : Type*} [Fintype ι]
    (C : ι → Set (Vec d))
    (hmin : ∀ c : ι, ∀ t : Vec d, ∃ v ∈ C c, ∀ w ∈ C c, vdistSq v t ≤ vdistSq w t) :
    (∃ F : Vec d → ℝ, IsCosetEnergy C F) ∧
    (∀ F₁ F₂ : Vec d → ℝ, IsCosetEnergy C F₁ → IsCosetEnergy C F₂ → F₁ = F₂) := by
  constructor
  · let sel : Vec d → ι → Vec d := fun t c => Classical.choose (hmin c t)
    have hsel_mem : ∀ t c, sel t c ∈ C c := fun t c => (Classical.choose_spec (hmin c t)).1
    have hsel_min : ∀ t c w, w ∈ C c → vdistSq (sel t c) t ≤ vdistSq w t :=
      fun t c => (Classical.choose_spec (hmin c t)).2
    refine ⟨fun t => avgDistSq (sel t) t, ?_, ?_⟩
    · intro t R hR
      unfold avgDistSq
      by_cases hcard : Fintype.card ι = 0
      · simp [hcard]
      · have hpos : (0 : ℝ) ≤ (Fintype.card ι : ℝ) := Nat.cast_nonneg _
        exact div_le_div_of_nonneg_right
          (Finset.sum_le_sum (fun c _ => hsel_min t c (R c) (hR c))) hpos
    · intro t
      exact ⟨sel t, hsel_mem t, rfl⟩
  · intro F₁ F₂ hF₁ hF₂
    funext t
    rcases hF₁.2 t with ⟨R₁, hR₁, hEq₁⟩
    rcases hF₂.2 t with ⟨R₂, hR₂, hEq₂⟩
    have h12 : F₁ t ≤ F₂ t := by rw [hEq₂]; exact hF₁.1 t R₂ hR₂
    have h21 : F₂ t ≤ F₁ t := by rw [hEq₁]; exact hF₂.1 t R₁ hR₁
    linarith

theorem min_fdVar_eq_min_cosetEnergy {d : ℕ} {ι : Type*} [Fintype ι] [Nonempty ι]
    (C : ι → Set (Vec d)) (F : Vec d → ℝ) (hF : IsCosetEnergy C F) :
    (∀ R : ι → Vec d, IsFD C R → F (fdCentroid R) ≤ fdVar R) ∧
    (∀ t : Vec d, ∃ R : ι → Vec d, IsFD C R ∧ fdVar R ≤ F t) ∧
    (∀ tStar : Vec d, ∀ RStar : ι → Vec d,
      (∀ t : Vec d, F tStar ≤ F t) →
      IsFD C RStar →
      F tStar = avgDistSq RStar tStar →
      fdVar RStar = F tStar ∧ ∀ R : ι → Vec d, IsFD C R → fdVar RStar ≤ fdVar R) := by
  refine ⟨?_, ?_, ?_⟩
  · intro R hR
    exact hF.1 (fdCentroid R) R hR
  · intro t
    rcases hF.2 t with ⟨R, hR, hEq⟩
    refine ⟨R, hR, ?_⟩
    rw [hEq]
    exact (fdVar_paraboloid_identity R t).2.1
  · intro tStar RStar hmin hRStar hEq
    have h1 : fdVar RStar ≤ F tStar := by
      rw [hEq]
      exact (fdVar_paraboloid_identity RStar tStar).2.1
    have h2 : F tStar ≤ fdVar RStar :=
      le_trans (hmin (fdCentroid RStar)) (hF.1 (fdCentroid RStar) RStar hRStar)
    have hEqV : fdVar RStar = F tStar := le_antisymm h1 h2
    refine ⟨hEqV, ?_⟩
    intro R hR
    calc fdVar RStar = F tStar := hEqV
      _ ≤ F (fdCentroid R) := hmin (fdCentroid R)
      _ ≤ fdVar R := hF.1 (fdCentroid R) R hR

theorem voronoi_bisector_integral_root {d : ℕ}
    (L : IntegralLattice d) (s : ℤ) (hs : s ≠ 0)
    (v₂ α t : Vec d) (hv₂ : v₂ ∈ L.mem) (hα : α ∈ L.mem) (hα2 : vnormSq α = 2) :
    (vdistSq t v₂ = vdistSq t (v₂ + (s : ℝ) • α) ↔ vdot t α = vdot v₂ α + (s : ℝ)) ∧
    (∃ k : ℤ, vdot v₂ α + (s : ℝ) = (k : ℝ)) := by
  have hsR : (s : ℝ) ≠ 0 := Int.cast_ne_zero.mpr hs
  constructor
  · have hexp : vdistSq t (v₂ + (s : ℝ) • α) - vdistSq t v₂ =
        2 * (s : ℝ) * (vdot v₂ α + (s : ℝ) - vdot t α) := by
      have hsub : t - (v₂ + (s : ℝ) • α) = (t - v₂) - (s : ℝ) • α := by
        funext i; simp; ring
      rw [vdistSq, hsub, vnormSq_sub, vdistSq, vnormSq_smul, hα2, vdot_smul_right, vdot_sub_left]
      ring
    constructor
    · intro h
      have h0 : 2 * (s : ℝ) * (vdot v₂ α + (s : ℝ) - vdot t α) = 0 := by linarith
      have h2s : 2 * (s : ℝ) ≠ 0 := mul_ne_zero (by norm_num) hsR
      have hdiff : vdot v₂ α + (s : ℝ) - vdot t α = 0 := (mul_eq_zero.mp h0).resolve_left h2s
      linarith
    · intro h
      have h0 : 2 * (s : ℝ) * (vdot v₂ α + (s : ℝ) - vdot t α) = 0 := by
        rw [h]; ring
      linarith
  · rcases L.integral_dot hv₂ hα with ⟨z, hz⟩
    refine ⟨z + s, ?_⟩
    push_cast
    linarith

private lemma reflectWall_invol {d : ℕ} (n : Vec d) (b : ℝ) (hn : vnormSq n ≠ 0) (x : Vec d) :
    reflectWall n b (reflectWall n b x) = x := by
  unfold reflectWall
  have hd : vdot (x - ((2 * (vdot x n - b)) / vnormSq n) • n) n =
      2 * b - vdot x n := by
    rw [vdot_sub_left, vdot_smul_left, vdot_self]
    field_simp [hn]
    ring
  rw [hd]
  funext i
  simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  field_simp [hn]
  ring

private lemma reflectWall_isom {d : ℕ} (n : Vec d) (b : ℝ) (hn : vnormSq n ≠ 0) (x y : Vec d) :
    vdistSq (reflectWall n b x) (reflectWall n b y) = vdistSq x y := by
  have hdiff : reflectWall n b x - reflectWall n b y =
      (x - y) - ((2 * vdot (x - y) n) / vnormSq n) • n := by
    unfold reflectWall
    rw [vdot_sub_left]
    funext i
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    ring
  rw [vdistSq, hdiff, vnormSq_sub, vnormSq_smul, vdot_smul_right, vdistSq]
  field_simp [hn]
  ring

theorem affine_root_reflection_preserves_cosetEnergy {d : ℕ} {ι : Type*} [Fintype ι]
    (L : IntegralLattice d) (s : ℕ) (C : ι → Set (Vec d)) (F : Vec d → ℝ)
    (hpart : IsLatticeCosetPartition L s C) (hF : IsCosetEnergy C F)
    (α : Vec d) (hα : α ∈ L.mem) (hα2 : vnormSq α = 2) (k : ℤ) :
    (∀ x : Vec d, reflectWall α (k : ℝ) (reflectWall α (k : ℝ) x) = x) ∧
    (∀ x y : Vec d, vdistSq (reflectWall α (k : ℝ) x) (reflectWall α (k : ℝ) y) = vdistSq x y) ∧
    (∀ t : Vec d, F (reflectWall α (k : ℝ) t) = F t) := by
  have hαne : vnormSq α ≠ 0 := by rw [hα2]; norm_num
  have hinvol : ∀ x, reflectWall α (k : ℝ) (reflectWall α (k : ℝ) x) = x :=
    reflectWall_invol α (k : ℝ) hαne
  have hisom : ∀ x y, vdistSq (reflectWall α (k : ℝ) x) (reflectWall α (k : ℝ) y) = vdistSq x y :=
    reflectWall_isom α (k : ℝ) hαne
  refine ⟨hinvol, hisom, ?_⟩
  let σ : Vec d → Vec d := reflectWall α (k : ℝ)
  have hσ_eq : ∀ x, σ x = x - (vdot x α - (k : ℝ)) • α := by
    intro x
    unfold σ reflectWall
    rw [hα2]
    funext i
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hσ_mem : ∀ {x}, x ∈ L.mem → σ x ∈ L.mem := by
    intro x hx
    rcases L.integral_dot hx hα with ⟨z, hz⟩
    rw [hσ_eq x, hz]
    have hcoeff : (z : ℝ) - (k : ℝ) = ((z - k : ℤ) : ℝ) := by push_cast; ring
    rw [hcoeff]
    exact L.sub_mem hx (L.zsmul_mem (z - k) hα)
  have hσ_diff : ∀ {x y}, x ∈ L.mem → y ∈ L.mem →
      (∃ w ∈ L.mem, x - y = (s : ℝ) • w) →
      (∃ w' ∈ L.mem, σ x - σ y = (s : ℝ) • w') := by
    intro x y _ _ ⟨w, hw, hxy⟩
    rcases L.integral_dot hw hα with ⟨z, hz⟩
    refine ⟨w - (z : ℝ) • α, L.sub_mem hw (L.zsmul_mem z hα), ?_⟩
    have hsub : σ x - σ y = (x - y) - vdot (x - y) α • α := by
      rw [hσ_eq x, hσ_eq y, vdot_sub_left]
      funext i; simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
    rw [hsub, hxy, vdot_smul_left, hz]
    funext i; simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
  -- Induce an involution `π : ι → ι` permuting the cosets `C`
  have hcoset_map : ∀ c : ι, ∃ c' : ι, ∀ v : Vec d, v ∈ C c → σ v ∈ C c' := by
    intro c
    rcases hpart.1 c with ⟨u, hu, hCc⟩
    rcases hpart.2.1 (σ u) (hσ_mem hu) with ⟨c', hc'⟩
    refine ⟨c', ?_⟩
    intro v hv
    rw [hCc] at hv
    rcases hpart.1 c' with ⟨u', hu', hCc'⟩
    rw [hCc'] at hc' ⊢
    rcases hσ_diff hv.1 hu hv.2 with ⟨w₁, hw₁, h1⟩
    rcases hc'.2 with ⟨w₂, hw₂, h2⟩
    refine ⟨hσ_mem hv.1, w₁ + w₂, L.add_mem hw₁ hw₂, ?_⟩
    have hsum : σ v - u' = (σ v - σ u) + (σ u - u') := by funext i; simp
    rw [hsum, h1, h2]
    funext i; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  let π : ι → ι := fun c => Classical.choose (hcoset_map c)
  have hπ_maps : ∀ c v, v ∈ C c → σ v ∈ C (π c) :=
    fun c => Classical.choose_spec (hcoset_map c)
  have hσ_invol : ∀ x, σ (σ x) = x := hinvol
  have hπ_invol : ∀ c, π (π c) = c := by
    intro c
    rcases hpart.1 c with ⟨u, hu, hCc⟩
    have hu_in : u ∈ C c := by
      rw [hCc]
      exact ⟨hu, 0, L.zero_mem, by funext i; simp⟩
    have h1 : σ u ∈ C (π c) := hπ_maps c u hu_in
    have h2 : σ (σ u) ∈ C (π (π c)) := hπ_maps (π c) (σ u) h1
    rw [hσ_invol u] at h2
    exact hpart.2.2 (π (π c)) c u h2 hu_in
  let eπ : ι ≃ ι := ⟨π, π, hπ_invol, hπ_invol⟩
  have hle : ∀ t : Vec d, F (σ t) ≤ F t := by
    intro t
    rcases hF.2 t with ⟨R, hR, hEq⟩
    let R' : ι → Vec d := fun c => σ (R (π c))
    have hR' : IsFD C R' := by
      intro c
      have hmem := hπ_maps (π c) (R (π c)) (hR (π c))
      rwa [hπ_invol c] at hmem
    have havg : avgDistSq R' (σ t) = avgDistSq R t := by
      unfold avgDistSq
      congr 1
      have hterm : ∀ c, vdistSq (R' c) (σ t) = vdistSq (R (π c)) t :=
        fun c => hisom (R (π c)) t
      simp_rw [hterm]
      exact Fintype.sum_equiv eπ (fun c => vdistSq (R (eπ c)) t) (fun c => vdistSq (R c) t)
        (fun _ => rfl)
    calc F (σ t) ≤ avgDistSq R' (σ t) := hF.1 (σ t) R' hR'
      _ = avgDistSq R t := havg
      _ = F t := hEq.symm
  intro t
  have h1 := hle t
  have h2 := hle (σ t)
  rw [hσ_invol t] at h2
  linarith

theorem alcove_wall_centroid_ineq {d : ℕ} {ι : Type*} [Fintype ι] [Nonempty ι]
    (C : ι → Set (Vec d)) (F : Vec d → ℝ) (hF : IsCosetEnergy C F)
    (RΔ : ι → Vec d) (hRΔ : IsFD C RΔ)
    (n t₀ : Vec d) (b ε : ℝ)
    (hn : 0 < vnormSq n) (ht₀ : vdot t₀ n = b) (hε : 0 < ε)
    (hparab : F (t₀ + ε • n) = avgDistSq RΔ (t₀ + ε • n))
    (hrefl : F (reflectWall n b (t₀ + ε • n)) = F (t₀ + ε • n)) :
    b ≤ vdot (fdCentroid RΔ) n ∧ 0 ≤ vdot (fdCentroid RΔ - t₀) n := by
  have hn_ne : vnormSq n ≠ 0 := hn.ne'
  have hrefl_pt : reflectWall n b (t₀ + ε • n) = t₀ - ε • n := by
    unfold reflectWall
    rw [vdot_add_left, ht₀, vdot_smul_left, vdot_self]
    funext i
    simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    field_simp [hn_ne]
    ring
  have hle_minus : F (t₀ - ε • n) ≤ avgDistSq RΔ (t₀ - ε • n) :=
    hF.1 (t₀ - ε • n) RΔ hRΔ
  have hcomp : avgDistSq RΔ (t₀ + ε • n) ≤ avgDistSq RΔ (t₀ - ε • n) := by
    rw [← hparab, ← hrefl, hrefl_pt]
    exact hle_minus
  rw [(fdVar_paraboloid_identity RΔ (t₀ + ε • n)).1,
      (fdVar_paraboloid_identity RΔ (t₀ - ε • n)).1] at hcomp
  have hplus : t₀ + ε • n - fdCentroid RΔ = (t₀ - fdCentroid RΔ) + ε • n := by
    funext i; simp; ring
  have hminus : t₀ - ε • n - fdCentroid RΔ = (t₀ - fdCentroid RΔ) - ε • n := by
    funext i; simp; ring
  rw [hplus, hminus, vnormSq_add, vnormSq_sub (t₀ - fdCentroid RΔ) (ε • n), vdot_smul_right] at hcomp
  have h4 : 4 * ε * vdot (t₀ - fdCentroid RΔ) n ≤ 0 := by linarith
  have hneg : vdot (t₀ - fdCentroid RΔ) n ≤ 0 := by nlinarith
  rw [vdot_sub_left, ht₀] at hneg
  have h1 : b ≤ vdot (fdCentroid RΔ) n := by linarith
  have h2 : 0 ≤ vdot (fdCentroid RΔ - t₀) n := by
    rw [vdot_sub_left, ht₀]; linarith
  exact ⟨h1, h2⟩

/-- Elementary affine-limit helper: if an affine function on `(0, 1]` is nonnegative,
    its value at `0` is nonnegative. -/
private lemma affine_nonneg_at_zero (a b : ℝ)
    (h : ∀ lam : ℝ, 0 < lam → lam ≤ 1 → 0 ≤ (1 - lam) * a + lam * b) : 0 ≤ a := by
  by_contra ha
  push Not at ha
  set lam : ℝ := min 1 ((-a) / (2 * (|b - a| + 1))) with hlam_def
  have hden : 0 < 2 * (|b - a| + 1) := by positivity
  have hpos1 : 0 < (-a) / (2 * (|b - a| + 1)) := div_pos (by linarith) hden
  have hlam_pos : 0 < lam := lt_min one_pos hpos1
  have hlam_le1 : lam ≤ 1 := min_le_left _ _
  have hlam_le2 : lam ≤ (-a) / (2 * (|b - a| + 1)) := min_le_right _ _
  have h0 := h lam hlam_pos hlam_le1
  have hba : lam * (b - a) ≤ lam * |b - a| :=
    mul_le_mul_of_nonneg_left (le_abs_self _) hlam_pos.le
  have hbound : lam * |b - a| ≤ (-a) / 2 := by
    have hmul : lam * (2 * (|b - a| + 1)) ≤ -a :=
      (le_div_iff₀ hden).mp hlam_le2
    nlinarith [abs_nonneg (b - a)]
  have heq : (1 - lam) * a + lam * b = a + lam * (b - a) := by ring
  linarith

private lemma isNearestOn_open_to_closed {d : ℕ} {ι K : Type*}
    (C : ι → Set (Vec d)) (n : K → Vec d) (b : K → ℝ)
    (hopen_ne : (openAlcove n b).Nonempty)
    (RΔ : ι → Vec d) (hnear : IsNearestOn C RΔ (openAlcove n b)) :
    IsNearestOn C RΔ (closedAlcove n b) := by
  rcases hopen_ne with ⟨t_int, ht_int⟩
  intro t ht c v hv
  have hdiff : ∀ lam : ℝ, 0 < lam → lam ≤ 1 →
      0 ≤ (1 - lam) * (vdistSq v t - vdistSq (RΔ c) t) +
          lam * (vdistSq v t_int - vdistSq (RΔ c) t_int) := by
    intro lam hpos hle1
    let tlam : Vec d := (1 - lam) • t + lam • t_int
    have htlam_mem : tlam ∈ openAlcove n b := by
      intro k
      have hk1 : b k ≤ vdot t (n k) := ht k
      have hk2 : b k < vdot t_int (n k) := ht_int k
      have hdot : vdot tlam (n k) = (1 - lam) * vdot t (n k) + lam * vdot t_int (n k) := by
        simp only [tlam, vdot_add_left, vdot_smul_left]
      rw [hdot]
      nlinarith
    have hopt := hnear tlam htlam_mem c v hv
    have hlin : vdistSq v tlam - vdistSq (RΔ c) tlam =
        (1 - lam) * (vdistSq v t - vdistSq (RΔ c) t) +
        lam * (vdistSq v t_int - vdistSq (RΔ c) t_int) := by
      rw [vdistSq_sub_eq, vdistSq_sub_eq, vdistSq_sub_eq]
      simp only [tlam, vdot_add_right, vdot_smul_right]
      ring
    linarith
  have h0 := affine_nonneg_at_zero _ _ hdiff
  linarith

private lemma cosetEnergy_eq_of_isNearest {d : ℕ} {ι : Type*} [Fintype ι]
    (C : ι → Set (Vec d)) (F : Vec d → ℝ) (hF : IsCosetEnergy C F)
    (RΔ : ι → Vec d) (hRΔ : IsFD C RΔ) (t : Vec d)
    (ht : ∀ c : ι, ∀ v ∈ C c, vdistSq (RΔ c) t ≤ vdistSq v t) :
    F t = avgDistSq RΔ t := by
  have hle : F t ≤ avgDistSq RΔ t := hF.1 t RΔ hRΔ
  rcases hF.2 t with ⟨R, hR, hEq⟩
  have hge : avgDistSq RΔ t ≤ avgDistSq R t := by
    unfold avgDistSq
    exact div_le_div_of_nonneg_right
      (Finset.sum_le_sum (fun c _ => ht c (R c) (hR c))) (Nat.cast_nonneg _)
  linarith

theorem affine_weyl_alcove_global_optimality {d : ℕ} {ι K : Type*} [Fintype ι] [Nonempty ι]
    (C : ι → Set (Vec d)) (F : Vec d → ℝ) (hF : IsCosetEnergy C F)
    (n : K → Vec d) (b : K → ℝ)
    (hn : ∀ k : K, 0 < vnormSq (n k))
    (hopen_ne : (openAlcove n b).Nonempty)
    (RΔ : ι → Vec d) (hRΔ : IsFD C RΔ)
    (hnear : IsNearestOn C RΔ (openAlcove n b))
    (hwalls : ∀ k : K, ∃ t₀ : Vec d, ∃ ε : ℝ,
      vdot t₀ (n k) = b k ∧ 0 < ε ∧ t₀ + ε • n k ∈ openAlcove n b ∧
      F (reflectWall (n k) (b k) (t₀ + ε • n k)) = F (t₀ + ε • n k))
    (hfund : ∀ t : Vec d, ∃ t' ∈ closedAlcove n b, F t = F t') :
    (∀ t ∈ closedAlcove n b, F t = fdVar RΔ + vnormSq (t - fdCentroid RΔ)) ∧
    fdCentroid RΔ ∈ closedAlcove n b ∧
    F (fdCentroid RΔ) = fdVar RΔ ∧
    (∀ t : Vec d, fdVar RΔ ≤ F t) ∧
    (∀ R : ι → Vec d, IsFD C R → fdVar RΔ ≤ fdVar R) := by
  have hnear_cl : IsNearestOn C RΔ (closedAlcove n b) :=
    isNearestOn_open_to_closed C n b hopen_ne RΔ hnear
  have hF_cl : ∀ t ∈ closedAlcove n b, F t = avgDistSq RΔ t :=
    fun t ht => cosetEnergy_eq_of_isNearest C F hF RΔ hRΔ t (hnear_cl t ht)
  have hparab_cl : ∀ t ∈ closedAlcove n b, F t = fdVar RΔ + vnormSq (t - fdCentroid RΔ) :=
    fun t ht => by rw [hF_cl t ht]; exact (fdVar_paraboloid_identity RΔ t).1
  have hμ_mem : fdCentroid RΔ ∈ closedAlcove n b := by
    intro k
    rcases hwalls k with ⟨t₀, ε, ht₀, hε, hmem, hrefl⟩
    have hparab : F (t₀ + ε • n k) = avgDistSq RΔ (t₀ + ε • n k) :=
      cosetEnergy_eq_of_isNearest C F hF RΔ hRΔ _ (hnear _ hmem)
    exact (alcove_wall_centroid_ineq C F hF RΔ hRΔ (n k) t₀ (b k) ε
      (hn k) ht₀ hε hparab hrefl).1
  have hFμ : F (fdCentroid RΔ) = fdVar RΔ := hF_cl (fdCentroid RΔ) hμ_mem
  have hglobalF : ∀ t : Vec d, fdVar RΔ ≤ F t := by
    intro t
    rcases hfund t with ⟨t', ht', heq⟩
    rw [heq, hF_cl t' ht']
    exact (fdVar_paraboloid_identity RΔ t').2.1
  have hglobalFD : ∀ R : ι → Vec d, IsFD C R → fdVar RΔ ≤ fdVar R := by
    intro R hR
    exact le_trans (hglobalF (fdCentroid R)) (hF.1 (fdCentroid R) R hR)
  exact ⟨hparab_cl, hμ_mem, hFμ, hglobalF, hglobalFD⟩

/-! ### Group 1A-(ii): Infinite Voronoi Characterizations of `D_d` and `E_8` -/

private lemma abs_sum_le_half_card {d : ℕ} (y : Vec d) (S : Finset (Fin d))
    (h1 : ∀ i j : Fin d, i ≠ j → |y i| + |y j| ≤ 1) (hS : 2 ≤ S.card) :
    2 * (∑ i ∈ S, |y i|) ≤ (S.card : ℝ) := by
  have hdouble :
      (∑ i ∈ S, ∑ j ∈ S.erase i, (|y i| + |y j|)) ≤
        (S.card : ℝ) * ((S.card : ℝ) - 1) := by
    calc (∑ i ∈ S, ∑ j ∈ S.erase i, (|y i| + |y j|))
        ≤ ∑ i ∈ S, ∑ j ∈ S.erase i, (1 : ℝ) := by
          refine Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j hj => ?_))
          exact h1 i j (Finset.ne_of_mem_erase hj).symm
      _ = (S.card : ℝ) * ((S.card : ℝ) - 1) := by
          have hcard : ∀ i ∈ S, (S.erase i).card = S.card - 1 := fun i hi =>
            Finset.card_erase_of_mem hi
          have h1S : 1 ≤ S.card := by omega
          simp only [Finset.sum_const, nsmul_eq_mul, mul_one]
          calc ∑ i ∈ S, ((S.erase i).card : ℝ)
              = ∑ _i ∈ S, ((S.card - 1 : ℕ) : ℝ) :=
                Finset.sum_congr rfl (fun i hi => by rw [hcard i hi])
            _ = (S.card : ℝ) * ((S.card - 1 : ℕ) : ℝ) := by
                rw [Finset.sum_const, nsmul_eq_mul]
            _ = (S.card : ℝ) * ((S.card : ℝ) - 1) := by
                rw [Nat.cast_sub h1S, Nat.cast_one]
  have hsum_eq :
      (∑ i ∈ S, ∑ j ∈ S.erase i, (|y i| + |y j|)) =
        2 * ((S.card : ℝ) - 1) * (∑ i ∈ S, |y i|) := by
    have hsplit :
        (∑ i ∈ S, ∑ j ∈ S.erase i, (|y i| + |y j|)) =
          (∑ i ∈ S, ∑ _j ∈ S.erase i, |y i|) + (∑ i ∈ S, ∑ j ∈ S.erase i, |y j|) := by
      simp_rw [Finset.sum_add_distrib]
    have hA : (∑ i ∈ S, ∑ _j ∈ S.erase i, |y i|) = ((S.card : ℝ) - 1) * (∑ i ∈ S, |y i|) := by
      have h1S : 1 ≤ S.card := by omega
      calc (∑ i ∈ S, ∑ _j ∈ S.erase i, |y i|)
          = ∑ i ∈ S, ((S.erase i).card : ℝ) * |y i| := by
            refine Finset.sum_congr rfl (fun i _ => by rw [Finset.sum_const, nsmul_eq_mul])
        _ = ∑ i ∈ S, ((S.card : ℝ) - 1) * |y i| := by
            refine Finset.sum_congr rfl (fun i hi => ?_)
            rw [Finset.card_erase_of_mem hi, Nat.cast_sub h1S, Nat.cast_one]
        _ = ((S.card : ℝ) - 1) * (∑ i ∈ S, |y i|) := by rw [← Finset.mul_sum]
    have hB : (∑ i ∈ S, ∑ j ∈ S.erase i, |y j|) = ((S.card : ℝ) - 1) * (∑ i ∈ S, |y i|) := by
      have hinner : ∀ i ∈ S, (∑ j ∈ S.erase i, |y j|) = (∑ j ∈ S, |y j|) - |y i| := by
        intro i hi
        have := Finset.add_sum_erase S (fun j => |y j|) hi
        linarith
      calc (∑ i ∈ S, ∑ j ∈ S.erase i, |y j|)
          = ∑ i ∈ S, ((∑ j ∈ S, |y j|) - |y i|) := Finset.sum_congr rfl hinner
        _ = (∑ _i ∈ S, ∑ j ∈ S, |y j|) - ∑ i ∈ S, |y i| := Finset.sum_sub_distrib _ _
        _ = (S.card : ℝ) * (∑ j ∈ S, |y j|) - ∑ i ∈ S, |y i| := by
            rw [Finset.sum_const, nsmul_eq_mul]
        _ = ((S.card : ℝ) - 1) * (∑ i ∈ S, |y i|) := by ring
    rw [hsplit, hA, hB]
    ring
  have hpos : (0 : ℝ) < (S.card : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (S.card : ℝ) := by exact_mod_cast hS
    linarith
  nlinarith

private lemma int_parity_natAbs (z : ℤ) : z % 2 = (z.natAbs % 2 : ℤ) := by
  omega

private lemma even_sum_natAbs_of_even_sum {d : ℕ} (z : Fin d → ℤ)
    (he : Even (∑ i : Fin d, z i)) : Even (∑ i : Fin d, (z i).natAbs) := by
  rcases he with ⟨k, hk⟩
  have hmod : ((∑ i : Fin d, (z i).natAbs : ℕ) : ℤ) % 2 = (∑ i : Fin d, z i) % 2 := by
    have hdiff : ((∑ i : Fin d, (z i).natAbs : ℕ) : ℤ) - (∑ i : Fin d, z i) =
        ∑ i : Fin d, (((z i).natAbs : ℤ) - z i) := by
      rw [Nat.cast_sum, Finset.sum_sub_distrib]
    have hdvd : (2 : ℤ) ∣ ∑ i : Fin d, (((z i).natAbs : ℤ) - z i) := by
      refine Finset.dvd_sum (fun i _ => ?_)
      omega
    rcases hdvd with ⟨m, hm⟩
    omega
  rw [hk] at hmod
  have h0 : (∑ i : Fin d, (z i).natAbs) % 2 = 0 := by omega
  exact Nat.even_iff.mpr h0

theorem voronoi_D_lattice {d : ℕ} (hd : 2 ≤ d) (y : Vec d) :
    (∀ i j : Fin d, i ≠ j → |y i| + |y j| ≤ 1) ↔
    (∀ w : Vec d, IsDn w → 2 * vdot y w ≤ vnormSq w) := by
  constructor
  · intro h1 w hw
    rcases hw with ⟨z, hz, heven⟩
    have hy_le1 : ∀ i : Fin d, |y i| ≤ 1 := by
      intro i
      have hex : ∃ j : Fin d, i ≠ j := by
        by_cases h0 : i.val = 0
        · refine ⟨⟨1, by omega⟩, ?_⟩
          intro heq; have hval : i.val = 1 := congrArg Fin.val heq; omega
        · refine ⟨⟨0, by omega⟩, ?_⟩
          intro heq; have hval : i.val = 0 := congrArg Fin.val heq; omega
      rcases hex with ⟨j, hij⟩
      linarith [h1 i j hij, abs_nonneg (y j)]
    have hdot_le : 2 * vdot y w ≤ ∑ i : Fin d, 2 * |y i| * |(z i : ℝ)| := by
      rw [vdot, Finset.mul_sum]
      refine Finset.sum_le_sum (fun i _ => ?_)
      rw [hz i]
      have habs : y i * (z i : ℝ) ≤ |y i| * |(z i : ℝ)| := by
        rw [← abs_mul]; exact le_abs_self _
      linarith
    have hnorm : vnormSq w = ∑ i : Fin d, (z i : ℝ) ^ 2 := by
      simp only [vnormSq, hz]
    rw [hnorm]
    refine le_trans hdot_le ?_
    let S : Finset (Fin d) := Finset.univ.filter (fun i => (z i).natAbs = 1)
    let T : Finset (Fin d) := Finset.univ.filter (fun i => (z i).natAbs ≠ 1)
    have hpart : ∀ f : Fin d → ℝ, (∑ i : Fin d, f i) = (∑ i ∈ S, f i) + (∑ i ∈ T, f i) := by
      intro f
      exact (Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => (z i).natAbs = 1) f).symm
    have hT_term : ∀ i ∈ T, 2 * |y i| * |(z i : ℝ)| ≤ (z i : ℝ) ^ 2 := by
      intro i hi
      have hne1 : (z i).natAbs ≠ 1 := (Finset.mem_filter.mp hi).2
      have habs_eq : |(z i : ℝ)| = ((z i).natAbs : ℝ) := by
        rw [← Int.cast_abs, Int.abs_eq_natAbs]; rfl
      have hsq_eq : (z i : ℝ) ^ 2 = ((z i).natAbs : ℝ) ^ 2 := by
        rw [← sq_abs, habs_eq]
      rw [habs_eq, hsq_eq]
      by_cases h0 : (z i).natAbs = 0
      · simp [h0]
      · have hge2 : (2 : ℝ) ≤ ((z i).natAbs : ℝ) := by
          have : 2 ≤ (z i).natAbs := by omega
          exact_mod_cast this
        nlinarith [hy_le1 i, abs_nonneg (y i)]
    rw [hpart (fun i => 2 * |y i| * |(z i : ℝ)|), hpart (fun i => (z i : ℝ) ^ 2)]
    have hT_le : (∑ i ∈ T, 2 * |y i| * |(z i : ℝ)|) ≤ ∑ i ∈ T, (z i : ℝ) ^ 2 :=
      Finset.sum_le_sum hT_term
    by_cases hS0 : S.card = 0
    · have hSe : S = ∅ := Finset.card_eq_zero.mp hS0
      simp only [hSe, Finset.sum_empty, zero_add]
      exact hT_le
    · by_cases hS1 : S.card = 1
      · rcases Finset.card_eq_one.mp hS1 with ⟨i₀, hi₀⟩
        have hnat_even := even_sum_natAbs_of_even_sum z heven
        have hex_odd : ∃ j ∈ T, Odd (z j).natAbs := by
          by_contra hno
          push Not at hno
          have hTeven : Even (∑ j ∈ T, (z j).natAbs) := by
            have hall : ∀ j ∈ T, (z j).natAbs % 2 = 0 := fun j hj =>
              Nat.even_iff.mp (hno j hj)
            have hsum0 : (∑ j ∈ T, (z j).natAbs) % 2 = 0 := by
              rw [Finset.sum_nat_mod]
              have : ∑ j ∈ T, (z j).natAbs % 2 = 0 := Finset.sum_eq_zero hall
              simp [this]
            exact Nat.even_iff.mpr hsum0
          have htot : (∑ i : Fin d, (z i).natAbs) =
              (∑ i ∈ S, (z i).natAbs) + (∑ j ∈ T, (z j).natAbs) :=
            (Finset.sum_filter_add_sum_filter_not _ _ _).symm
          have hSsum : (∑ i ∈ S, (z i).natAbs) = 1 := by
            rw [hi₀, Finset.sum_singleton]
            have hm : i₀ ∈ S := by rw [hi₀]; exact Finset.mem_singleton_self _
            exact (Finset.mem_filter.mp hm).2
          rw [htot, hSsum] at hnat_even
          rcases hnat_even with ⟨a, ha⟩
          rcases hTeven with ⟨b, hb⟩
          omega
        rcases hex_odd with ⟨j, hjT, hjodd⟩
        have hjne1 : (z j).natAbs ≠ 1 := (Finset.mem_filter.mp hjT).2
        have hjge3 : 3 ≤ (z j).natAbs := by
          rcases hjodd with ⟨k, hk⟩
          omega
        have hi₀_abs : (z i₀).natAbs = 1 := by
          have hm : i₀ ∈ S := by rw [hi₀]; exact Finset.mem_singleton_self _
          exact (Finset.mem_filter.mp hm).2
        have hi₀_cast : |(z i₀ : ℝ)| = 1 ∧ (z i₀ : ℝ) ^ 2 = 1 := by
          have h1' : |(z i₀ : ℝ)| = ((z i₀).natAbs : ℝ) := by
            rw [← Int.cast_abs, Int.abs_eq_natAbs]; rfl
          rw [h1', hi₀_abs]
          refine ⟨by norm_num, ?_⟩
          rw [← sq_abs, h1', hi₀_abs]; norm_num
        have hj_cast : |(z j : ℝ)| = ((z j).natAbs : ℝ) ∧ (z j : ℝ) ^ 2 = ((z j).natAbs : ℝ) ^ 2 := by
          have h1' : |(z j : ℝ)| = ((z j).natAbs : ℝ) := by
            rw [← Int.cast_abs, Int.abs_eq_natAbs]; rfl
          exact ⟨h1', by rw [← sq_abs, h1']⟩
        have hpair : 2 * |y i₀| * |(z i₀ : ℝ)| + 2 * |y j| * |(z j : ℝ)| ≤
            (z i₀ : ℝ) ^ 2 + (z j : ℝ) ^ 2 := by
          rw [hi₀_cast.1, hi₀_cast.2, hj_cast.1, hj_cast.2]
          have h3 : (3 : ℝ) ≤ ((z j).natAbs : ℝ) := by exact_mod_cast hjge3
          nlinarith [hy_le1 i₀, hy_le1 j, abs_nonneg (y i₀), abs_nonneg (y j)]
        have hrest : (∑ k ∈ T.erase j, 2 * |y k| * |(z k : ℝ)|) ≤
            ∑ k ∈ T.erase j, (z k : ℝ) ^ 2 :=
          Finset.sum_le_sum (fun k hk => hT_term k (Finset.mem_of_mem_erase hk))
        rw [hi₀, Finset.sum_singleton, Finset.sum_singleton,
            ← Finset.add_sum_erase T (fun k => 2 * |y k| * |(z k : ℝ)|) hjT,
            ← Finset.add_sum_erase T (fun k => (z k : ℝ) ^ 2) hjT]
        linarith
      · have hS2 : 2 ≤ S.card := by omega
        have hS_le : (∑ i ∈ S, 2 * |y i| * |(z i : ℝ)|) ≤ ∑ i ∈ S, (z i : ℝ) ^ 2 := by
          have hL : (∑ i ∈ S, 2 * |y i| * |(z i : ℝ)|) = 2 * ∑ i ∈ S, |y i| := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun i hi => ?_)
            have hi1 : (z i).natAbs = 1 := (Finset.mem_filter.mp hi).2
            have habs : |(z i : ℝ)| = 1 := by
              rw [← Int.cast_abs, Int.abs_eq_natAbs, hi1]; norm_num
            rw [habs, mul_one]
          have hR : (∑ i ∈ S, (z i : ℝ) ^ 2) = (S.card : ℝ) := by
            have h1s : ∀ i ∈ S, (z i : ℝ) ^ 2 = 1 := by
              intro i hi
              have hi1 : (z i).natAbs = 1 := (Finset.mem_filter.mp hi).2
              rw [← sq_abs, ← Int.cast_abs, Int.abs_eq_natAbs, hi1]; norm_num
            rw [Finset.sum_congr rfl h1s, Finset.sum_const, nsmul_eq_mul, mul_one]
          rw [hL, hR]
          exact abs_sum_le_half_card y S h1 hS2
        linarith
  · intro hV i j hij
    let s1 : ℤ := if y i < 0 then -1 else 1
    let s2 : ℤ := if y j < 0 then -1 else 1
    let z : Fin d → ℤ := fun k => if k = i then s1 else if k = j then s2 else 0
    let w : Vec d := fun k => (z k : ℝ)
    have hw : IsDn w := by
      refine ⟨z, fun _ => rfl, ?_⟩
      have hsum : (∑ k : Fin d, z k) = s1 + s2 := by
        rw [← Finset.add_sum_erase Finset.univ z (Finset.mem_univ i)]
        have hj_in : j ∈ Finset.univ.erase i := Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩
        rw [← Finset.add_sum_erase (Finset.univ.erase i) z hj_in]
        have hzero : ∑ k ∈ (Finset.univ.erase i).erase j, z k = 0 := by
          refine Finset.sum_eq_zero (fun k hk => ?_)
          have hkj : k ≠ j := (Finset.mem_erase.mp hk).1
          have hki : k ≠ i := (Finset.mem_erase.mp (Finset.mem_of_mem_erase hk)).1
          simp [z, hki, hkj]
        simp [z, hij.symm, hzero]
      rw [hsum]
      simp only [s1, s2]
      split_ifs <;> decide
    have hdot : vdot y w = |y i| + |y j| := by
      unfold vdot
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i)]
      have hj_in : j ∈ Finset.univ.erase i := Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩
      rw [← Finset.add_sum_erase (Finset.univ.erase i) _ hj_in]
      have hzero : ∑ k ∈ (Finset.univ.erase i).erase j, y k * w k = 0 := by
        refine Finset.sum_eq_zero (fun k hk => ?_)
        have hkj : k ≠ j := (Finset.mem_erase.mp hk).1
        have hki : k ≠ i := (Finset.mem_erase.mp (Finset.mem_of_mem_erase hk)).1
        simp [w, z, hki, hkj]
      rw [hzero, add_zero]
      have hi_eq : y i * w i = |y i| := by
        simp only [w, z, ite_true, s1]
        split_ifs with h
        · rw [abs_of_neg h]; push_cast; ring
        · rw [abs_of_nonneg (not_lt.mp h)]; push_cast; ring
      have hj_eq : y j * w j = |y j| := by
        simp only [w, z, hij.symm, ite_false, ite_true, s2]
        split_ifs with h
        · rw [abs_of_neg h]; push_cast; ring
        · rw [abs_of_nonneg (not_lt.mp h)]; push_cast; ring
      rw [hi_eq, hj_eq]
    have hnorm : vnormSq w = 2 := by
      unfold vnormSq
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i)]
      have hj_in : j ∈ Finset.univ.erase i := Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩
      rw [← Finset.add_sum_erase (Finset.univ.erase i) _ hj_in]
      have hzero : ∑ k ∈ (Finset.univ.erase i).erase j, (w k) ^ 2 = 0 := by
        refine Finset.sum_eq_zero (fun k hk => ?_)
        have hkj : k ≠ j := (Finset.mem_erase.mp hk).1
        have hki : k ≠ i := (Finset.mem_erase.mp (Finset.mem_of_mem_erase hk)).1
        simp [w, z, hki, hkj]
      rw [hzero, add_zero]
      have hi2 : (w i) ^ 2 = 1 := by
        simp only [w, z, ite_true, s1]; split_ifs <;> norm_num
      have hj2 : (w j) ^ 2 = 1 := by
        simp only [w, z, hij.symm, ite_false, ite_true, s2]; split_ifs <;> norm_num
      rw [hi2, hj2]; norm_num
    have hbound := hV w hw
    rw [hdot, hnorm] at hbound
    linarith

private lemma countTrue_flip {d : ℕ} (τ : Fin d → Bool) (k : Fin d) :
    let σ := fun i => if i = k then !(τ i) else τ i
    (τ k = true → countTrue σ + 1 = countTrue τ) ∧
    (τ k = false → countTrue σ = countTrue τ + 1) := by
  intro σ
  have heq_erase : (Finset.univ.filter (fun i => σ i = true)).erase k =
      (Finset.univ.filter (fun i => τ i = true)).erase k := by
    ext i
    simp only [Finset.mem_erase, Finset.mem_filter, Finset.mem_univ, true_and, σ]
    constructor <;> rintro ⟨hik, h⟩ <;> exact ⟨hik, by simpa [hik] using h⟩
  constructor
  · intro hk
    have hk_in : k ∈ Finset.univ.filter (fun i => τ i = true) := by simp [hk]
    have hk_notin : k ∉ Finset.univ.filter (fun i => σ i = true) := by simp [σ, hk]
    unfold countTrue
    have h1 := Finset.card_erase_add_one hk_in
    have h2 : ((Finset.univ.filter (fun i => σ i = true)).erase k).card =
        (Finset.univ.filter (fun i => σ i = true)).card := by
      rw [Finset.erase_eq_of_notMem hk_notin]
    rw [← h2, heq_erase, h1]
  · intro hk
    have hk_notin : k ∉ Finset.univ.filter (fun i => τ i = true) := by simp [hk]
    have hk_in : k ∈ Finset.univ.filter (fun i => σ i = true) := by simp [σ, hk]
    unfold countTrue
    have h1 := Finset.card_erase_add_one hk_in
    have h2 : ((Finset.univ.filter (fun i => τ i = true)).erase k).card =
        (Finset.univ.filter (fun i => τ i = true)).card := by
      rw [Finset.erase_eq_of_notMem hk_notin]
    rw [← h1, heq_erase, h2]

private lemma isE8_of_isDn (w : Vec 8) (hw : IsDn w) : IsE8 w := by
  rcases hw with ⟨z, hz, heven⟩
  refine ⟨fun i => 2 * z i, ?_, ?_, ?_⟩
  · intro i; rw [hz i]; push_cast; ring
  · intro i; simp only [int_emod_eq]; omega
  · simp only [← Finset.mul_sum, int_emod_eq]
    rcases heven with ⟨k, hk⟩
    rw [hk]; omega

theorem voronoi_E8_lattice (y : Vec 8) :
    ((∀ i j : Fin 8, i ≠ j → |y i| + |y j| ≤ 1) ∧
     (∀ σ : Fin 8 → Bool, Even (countTrue σ) → (∑ i : Fin 8, signBool (σ i) * y i) ≤ 2)) ↔
    (∀ w : Vec 8, IsE8 w → 2 * vdot y w ≤ vnormSq w) := by
  constructor
  · rintro ⟨h1, h2⟩ w hw
    rcases hw with ⟨u, hu, hpar, hsum4⟩
    simp only [int_emod_eq] at hpar hsum4
    have hmod_cases : u 0 % 2 = 0 ∨ u 0 % 2 = 1 := by omega
    rcases hmod_cases with heven0 | hodd0
    · -- Case 1: w ∈ D_8
      have hw_dn : IsDn w := by
        refine ⟨fun i => u i / 2, ?_, ?_⟩
        · intro i
          have hi : u i % 2 = 0 := by rw [hpar i, heven0]
          have heq : u i = 2 * (u i / 2) := by omega
          rw [hu i, heq]
          push_cast
          ring
        · have hsum_eq : (∑ i : Fin 8, u i) = 2 * ∑ i : Fin 8, u i / 2 := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl (fun i _ => ?_)
            have hi : u i % 2 = 0 := by rw [hpar i, heven0]
            omega
          rw [hsum_eq] at hsum4
          set s := ∑ i : Fin 8, u i / 2
          exact ⟨s / 2, by omega⟩
      exact (voronoi_D_lattice (by decide) y).mp h1 w hw_dn
    · -- Case 2: w ∈ D_8 + (1/2)^8 (all u_i odd)
      have hu_odd : ∀ i : Fin 8, u i % 2 = 1 := fun i => by rw [hpar i, hodd0]
      have h4_equiv : 2 * vdot y w ≤ vnormSq w ↔
          4 * (∑ i : Fin 8, y i * (u i : ℝ)) ≤ ∑ i : Fin 8, (u i : ℝ) ^ 2 := by
        have hdot : vdot y w = (∑ i : Fin 8, y i * (u i : ℝ)) / 2 := by
          simp only [vdot, hu, ← mul_div_assoc, ← Finset.sum_div]
        have hnsq : vnormSq w = (∑ i : Fin 8, (u i : ℝ) ^ 2) / 4 := by
          simp only [vnormSq, hu, div_pow, ← Finset.sum_div]
          norm_num
        rw [hdot, hnsq]
        constructor <;> intro h <;> linarith
      rw [h4_equiv]
      by_cases hall1 : ∀ i : Fin 8, (u i).natAbs = 1
      · -- Subcase 2a: all |u_i| = 1
        let σ : Fin 8 → Bool := fun i => decide (u i < 0)
        have hu_sign : ∀ i : Fin 8, (u i : ℝ) = signBool (σ i) := by
          intro i
          have hi := hall1 i
          simp only [σ, signBool]
          by_cases hlt : u i < 0
          · simp only [hlt, decide_true, ite_true]
            have : u i = -1 := by omega
            rw [this]; norm_num
          · simp only [hlt, decide_false, Bool.false_eq_true, ite_false]
            have : u i = 1 := by omega
            rw [this]; norm_num
        have hσ_even : Even (countTrue σ) := by
          have hsum_u : (∑ i : Fin 8, u i) = 8 - 2 * (countTrue σ : ℤ) := by
            have hterm : ∀ i : Fin 8, u i = 1 - 2 * (if σ i = true then (1 : ℤ) else 0) := by
              intro i
              have hi := hall1 i
              simp only [σ, decide_eq_true_eq]
              split_ifs with h <;> omega
            simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum]
            have h1s : (∑ _i : Fin 8, (1 : ℤ)) = 8 := by decide
            have hcnt : (∑ i : Fin 8, if σ i = true then (1 : ℤ) else 0) = (countTrue σ : ℤ) := by
              unfold countTrue
              rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
            rw [h1s, hcnt]
          rw [hsum_u] at hsum4
          exact Nat.even_iff.mpr (by omega)
        have hbound := h2 σ hσ_even
        have hL : (∑ i : Fin 8, y i * (u i : ℝ)) = ∑ i : Fin 8, signBool (σ i) * y i :=
          Finset.sum_congr rfl (fun i _ => by rw [hu_sign i, mul_comm])
        have hR : (∑ i : Fin 8, (u i : ℝ) ^ 2) = 8 := by
          have hsq : ∀ i : Fin 8, (u i : ℝ) ^ 2 = 1 := by
            intro i; rw [hu_sign i]; unfold signBool; split_ifs <;> norm_num
          rw [Finset.sum_congr rfl (fun i _ => hsq i)]
          norm_num
        rw [hL, hR]
        linarith
      · -- Subcase 2b: some |u_{i₀}| ≥ 3
        push Not at hall1
        rcases hall1 with ⟨i₀, hi₀_ne1⟩
        have hi₀_ge3 : 3 ≤ (u i₀).natAbs := by
          have := hu_odd i₀
          omega
        have hy_le1 : ∀ i : Fin 8, |y i| ≤ 1 := by
          intro i
          let j : Fin 8 := if i = 0 then 1 else 0
          have hij : i ≠ j := by
            simp only [j]; split_ifs with h
            · rw [h]; decide
            · exact h
          linarith [h1 i j hij, abs_nonneg (y j)]
        rcases Finite.exists_min (fun k : Fin 8 => |y k|) with ⟨kmin, hkmin⟩
        have hi₀_kmin : |y i₀| + |y kmin| ≤ 1 := by
          by_cases hsame : i₀ = kmin
          · subst hsame
            let j : Fin 8 := if i₀ = 0 then 1 else 0
            have hij : i₀ ≠ j := by
              simp only [j]; split_ifs with h
              · rw [h]; decide
              · exact h
            have hj_ge : |y i₀| ≤ |y j| := hkmin j
            linarith [h1 i₀ j hij]
          · exact h1 i₀ kmin hsame
        have hsum_abs : (∑ i : Fin 8, |y i|) ≤ 2 + 2 * |y kmin| := by
          let τ : Fin 8 → Bool := fun i => decide (y i < 0)
          have hτ_abs : ∀ i : Fin 8, signBool (τ i) * y i = |y i| := by
            intro i
            simp only [τ, signBool, decide_eq_true_eq]
            split_ifs with h
            · rw [abs_of_neg h]; ring
            · rw [abs_of_nonneg (not_lt.mp h)]; ring
          by_cases hev : Even (countTrue τ)
          · have hb := h2 τ hev
            simp_rw [hτ_abs] at hb
            linarith [abs_nonneg (y kmin)]
          · let σ : Fin 8 → Bool := fun i => if i = kmin then !(τ i) else τ i
            have hσ_ev : Even (countTrue σ) := by
              have hfl := countTrue_flip τ kmin
              dsimp only at hfl
              cases htk : τ kmin with
              | true =>
                have h : countTrue σ + 1 = countTrue τ := hfl.1 htk
                have hodd : Odd (countTrue τ) := Nat.not_even_iff_odd.mp hev
                rcases hodd with ⟨m, hm⟩
                exact ⟨m, by omega⟩
              | false =>
                have h : countTrue σ = countTrue τ + 1 := hfl.2 htk
                have hodd : Odd (countTrue τ) := Nat.not_even_iff_odd.mp hev
                rcases hodd with ⟨m, hm⟩
                exact ⟨m + 1, by omega⟩
            have hσ_sum : (∑ i : Fin 8, signBool (σ i) * y i) =
                (∑ i : Fin 8, |y i|) - 2 * |y kmin| := by
              rw [← Finset.add_sum_erase Finset.univ (fun i => signBool (σ i) * y i) (Finset.mem_univ kmin),
                  ← Finset.add_sum_erase Finset.univ (fun i => |y i|) (Finset.mem_univ kmin)]
              have hrest : (∑ i ∈ Finset.univ.erase kmin, signBool (σ i) * y i) =
                  ∑ i ∈ Finset.univ.erase kmin, |y i| := by
                refine Finset.sum_congr rfl (fun i hi => ?_)
                have hne : i ≠ kmin := (Finset.mem_erase.mp hi).1
                simp only [σ, hne, ite_false, hτ_abs]
              have hk_term : signBool (σ kmin) * y kmin = -|y kmin| := by
                have hflip_s : signBool (!(τ kmin)) = -signBool (τ kmin) := by
                  cases τ kmin <;> simp [signBool]
                simp only [σ, ite_true, hflip_s, neg_mul, hτ_abs]
              rw [hrest, hk_term]
              ring
            have hb := h2 σ hσ_ev
            linarith
        have hterm_ge : ∀ i : Fin 8,
            1 - 4 * |y i| ≤ (u i : ℝ) ^ 2 - 4 * y i * (u i : ℝ) := by
          intro i
          have hi_pos : (1 : ℝ) ≤ |(u i : ℝ)| := by
            have : 1 ≤ (u i).natAbs := by have := hu_odd i; omega
            rw [← Int.cast_abs, Int.abs_eq_natAbs]
            exact_mod_cast this
          have hdot_le : y i * (u i : ℝ) ≤ |y i| * |(u i : ℝ)| := by
            rw [← abs_mul]; exact le_abs_self _
          have hsq : (u i : ℝ) ^ 2 = |(u i : ℝ)| ^ 2 := (sq_abs _).symm
          by_cases h1i : (u i).natAbs = 1
          · have habs1 : |(u i : ℝ)| = 1 := by
              rw [← Int.cast_abs, Int.abs_eq_natAbs, h1i]; norm_num
            rw [hsq, habs1]
            rw [habs1] at hdot_le
            nlinarith
          · have h3i : (3 : ℝ) ≤ |(u i : ℝ)| := by
              have : 3 ≤ (u i).natAbs := by have := hu_odd i; omega
              rw [← Int.cast_abs, Int.abs_eq_natAbs]; exact_mod_cast this
            rw [hsq]
            nlinarith [hy_le1 i, abs_nonneg (y i)]
        have hi₀_extra :
            (1 - 4 * |y i₀|) + (8 - 8 * |y i₀|) ≤ (u i₀ : ℝ) ^ 2 - 4 * y i₀ * (u i₀ : ℝ) := by
          have h3i : (3 : ℝ) ≤ |(u i₀ : ℝ)| := by
            rw [← Int.cast_abs, Int.abs_eq_natAbs]; exact_mod_cast hi₀_ge3
          have hdot_le : y i₀ * (u i₀ : ℝ) ≤ |y i₀| * |(u i₀ : ℝ)| := by
            rw [← abs_mul]; exact le_abs_self _
          have hsq : (u i₀ : ℝ) ^ 2 = |(u i₀ : ℝ)| ^ 2 := (sq_abs _).symm
          rw [hsq]
          nlinarith [hy_le1 i₀, abs_nonneg (y i₀)]
        have htot :
            (8 - 4 * (∑ i : Fin 8, |y i|)) + (8 - 8 * |y i₀|) ≤
              ∑ i : Fin 8, ((u i : ℝ) ^ 2 - 4 * y i * (u i : ℝ)) := by
          have hsplit1 := (Finset.add_sum_erase Finset.univ
            (fun i => (u i : ℝ) ^ 2 - 4 * y i * (u i : ℝ)) (Finset.mem_univ i₀)).symm
          have hsplit2 := (Finset.add_sum_erase Finset.univ
            (fun i => 1 - 4 * |y i|) (Finset.mem_univ i₀)).symm
          have hrest : (∑ i ∈ Finset.univ.erase i₀, (1 - 4 * |y i|)) ≤
              ∑ i ∈ Finset.univ.erase i₀, ((u i : ℝ) ^ 2 - 4 * y i * (u i : ℝ)) :=
            Finset.sum_le_sum (fun i _ => hterm_ge i)
          have hsum_id : (∑ i : Fin 8, (1 - 4 * |y i|)) = 8 - 4 * ∑ i : Fin 8, |y i| := by
            rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
            norm_num
          linarith
        have hfinal : 0 ≤ ∑ i : Fin 8, ((u i : ℝ) ^ 2 - 4 * y i * (u i : ℝ)) := by
          linarith
        rw [Finset.sum_sub_distrib] at hfinal
        have h4sum : (∑ i : Fin 8, 4 * y i * (u i : ℝ)) = 4 * ∑ i : Fin 8, y i * (u i : ℝ) := by
          simp_rw [mul_assoc, ← Finset.mul_sum]
        linarith
  · intro hV
    refine ⟨(voronoi_D_lattice (by decide) y).mpr (fun w hw => hV w (isE8_of_isDn w hw)), ?_⟩
    intro σ hσ
    let u : Fin 8 → ℤ := fun i => if σ i then -1 else 1
    let w : Vec 8 := fun i => (u i : ℝ) / 2
    have hw : IsE8 w := by
      refine ⟨u, fun _ => rfl, ?_, ?_⟩
      · intro i; simp only [u, int_emod_eq]; cases σ i <;> cases σ 0 <;> decide
      · have hsum_u : (∑ i : Fin 8, u i) = 8 - 2 * (countTrue σ : ℤ) := by
          have hterm : ∀ i : Fin 8, u i = 1 - 2 * (if σ i = true then (1 : ℤ) else 0) := by
            intro i; simp only [u]; cases σ i <;> decide
          simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum]
          have h1s : (∑ _i : Fin 8, (1 : ℤ)) = 8 := by decide
          have hcnt : (∑ i : Fin 8, if σ i = true then (1 : ℤ) else 0) = (countTrue σ : ℤ) := by
            unfold countTrue
            rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
          rw [h1s, hcnt]
        simp only [int_emod_eq, hsum_u]
        rcases hσ with ⟨k, hk⟩
        rw [hk]; omega
    have hdot : 2 * vdot y w = ∑ i : Fin 8, signBool (σ i) * y i := by
      rw [vdot, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      simp only [w, u, signBool]
      cases σ i <;> norm_num <;> ring
    have hnorm : vnormSq w = 2 := by
      unfold vnormSq
      have hterm : ∀ i : Fin 8, (w i) ^ 2 = (1 / 4 : ℝ) := by
        intro i; simp only [w, u]; cases σ i <;> norm_num
      rw [Finset.sum_congr rfl (fun i _ => hterm i)]
      norm_num
    have hb := hV w hw
    rw [hdot, hnorm] at hb
    exact hb

/-! ### Private General Discrete Minimization & Lattice Automorphism Orbit Covering -/

private lemma exists_min_of_int_scaled {d : ℕ} (m : ℕ) (hm : 0 < m)
    (S : Set (Vec d)) (hne : S.Nonempty)
    (hgrid : ∀ v ∈ S, ∃ z : Fin d → ℤ, ∀ i, v i = (z i : ℝ) / (m : ℝ))
    (p : Vec d) :
    ∃ v₀ ∈ S, ∀ v ∈ S, vdistSq v₀ p ≤ vdistSq v p := by
  rcases hne with ⟨x₀, hx₀⟩
  set R : ℝ := vdistSq x₀ p
  let B := {v : Vec d // v ∈ S ∧ vdistSq v p ≤ R}
  have hBne : Nonempty B := ⟨⟨x₀, hx₀, le_rfl⟩⟩
  have hBfin : Finite B := by
    let Pmax : ℝ := ∑ i : Fin d, |p i|
    rcases exists_nat_gt ((m : ℝ) * (Pmax + R + 1)) with ⟨N, hN_ge⟩
    have hbounds : ∀ (x : B) (i : Fin d),
        -(N : ℤ) < Classical.choose (hgrid x.val x.property.1) i ∧
        Classical.choose (hgrid x.val x.property.1) i < (N : ℤ) := by
      intro x i
      set z := Classical.choose (hgrid x.val x.property.1)
      have hz : ∀ j, x.val j = (z j : ℝ) / (m : ℝ) :=
        Classical.choose_spec (hgrid x.val x.property.1)
      have hsq : (x.val i - p i) ^ 2 ≤ R :=
        le_trans (Finset.single_le_sum (f := fun j : Fin d => (x.val j - p j) ^ 2)
          (fun j _ => sq_nonneg _) (Finset.mem_univ i)) x.property.2
      have hdiff : |x.val i - p i| ≤ R + 1 := by
        by_contra hgt
        push Not at hgt
        have hR0 : 0 ≤ R := vnormSq_nonneg (x₀ - p)
        have h1 : 1 ≤ |x.val i - p i| := by linarith
        have h2 : |x.val i - p i| ≤ (x.val i - p i) ^ 2 := by rw [← sq_abs]; nlinarith
        linarith
      have hpi : |p i| ≤ Pmax :=
        Finset.single_le_sum (f := fun j => |p j|) (fun j _ => abs_nonneg _) (Finset.mem_univ i)
      have hxi : |x.val i| ≤ Pmax + R + 1 := by
        linarith [abs_sub_abs_le_abs_sub (x.val i) (p i)]
      have hmpos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
      have hzi : |(z i : ℝ)| ≤ (m : ℝ) * (Pmax + R + 1) := by
        have heq : |(z i : ℝ)| = (m : ℝ) * |x.val i| := by
          rw [hz i, abs_div, abs_of_pos hmpos]
          field_simp [hmpos.ne']
        rw [heq]
        exact mul_le_mul_of_nonneg_left hxi hmpos.le
      have hzi_lt : |(z i : ℝ)| < (N : ℝ) := lt_of_le_of_lt hzi hN_ge
      have hb := abs_lt.mp hzi_lt
      exact ⟨by exact_mod_cast hb.1, by exact_mod_cast hb.2⟩
    let f : B → (Fin d → Fin (2 * N + 1)) := fun x i =>
      ⟨(Classical.choose (hgrid x.val x.property.1) i + (N : ℤ)).toNat, by
        have hb := hbounds x i; omega⟩
    have hf_inj : Function.Injective f := by
      intro x y hxy
      apply Subtype.ext
      funext i
      have hxi := Classical.choose_spec (hgrid x.val x.property.1) i
      have hyi := Classical.choose_spec (hgrid y.val y.property.1) i
      have hbx := hbounds x i
      have hby := hbounds y i
      have hfi := congrArg (fun g => (g i).val) hxy
      simp only [f] at hfi
      have heq_z : Classical.choose (hgrid x.val x.property.1) i =
          Classical.choose (hgrid y.val y.property.1) i := by omega
      rw [hxi, hyi, heq_z]
    exact Finite.of_injective f hf_inj
  rcases Finite.exists_min (fun x : B => vdistSq x.val p) with ⟨bmin, hbmin⟩
  refine ⟨bmin.val, bmin.property.1, ?_⟩
  intro v hv
  by_cases hle : vdistSq v p ≤ R
  · exact hbmin ⟨v, hv, hle⟩
  · linarith [bmin.property.2]

private lemma ortho_vdot {d : ℕ} (g : Matrix (Fin d) (Fin d) ℝ)
    (hg : gᵀ * g = 1) (x y : Vec d) :
    vdot (g.mulVec x) (g.mulVec y) = vdot x y := by
  have h1 : vdot (g.mulVec x) (g.mulVec y) =
      ∑ j : Fin d, ∑ k : Fin d, (gᵀ * g) j k * (x j * y k) := by
    simp only [vdot, Matrix.mulVec, dotProduct, Matrix.mul_apply, Matrix.transpose_apply]
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    refine Finset.sum_congr rfl (fun i _ => ?_)
    ring
  rw [h1, hg]
  simp only [Matrix.one_apply, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq,
    Finset.mem_univ, ite_true, vdot]

private lemma ortho_vdistSq {d : ℕ} (g : Matrix (Fin d) (Fin d) ℝ)
    (hg : gᵀ * g = 1) (x y : Vec d) :
    vdistSq (g.mulVec x) (g.mulVec y) = vdistSq x y := by
  have hsub : g.mulVec x - g.mulVec y = g.mulVec (x - y) := by
    rw [Matrix.mulVec_sub]
  rw [vdistSq, hsub, ← vdot_self, ortho_vdot g hg, vdot_self, vdistSq]

private def AutL {d : ℕ} (L : IntegralLattice d) : Type :=
  {g : Matrix (Fin d) (Fin d) ℝ //
    gᵀ * g = 1 ∧ g * gᵀ = 1 ∧ ∀ v : Vec d, v ∈ L.mem ↔ g.mulVec v ∈ L.mem}

private def rootReflMat {d : ℕ} (α : Vec d) : Matrix (Fin d) (Fin d) ℝ :=
  1 - Matrix.of (fun i j => α i * α j)

private lemma rootReflMat_mulVec {d : ℕ} (α x : Vec d) :
    (rootReflMat α).mulVec x = x - vdot x α • α := by
  funext i
  simp only [rootReflMat, Matrix.mulVec, dotProduct, Matrix.sub_apply, Matrix.one_apply,
    Matrix.of_apply, sub_mul, Finset.sum_sub_distrib, ite_mul, one_mul, zero_mul,
    Finset.sum_ite_eq, Finset.mem_univ, ite_true, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, vdot]
  congr 1
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl (fun j _ => ?_)
  ring

private lemma rootReflMat_mem_AutL {d : ℕ} (L : IntegralLattice d)
    (α : Vec d) (hα : α ∈ L.mem) (hα2 : vnormSq α = 2) :
    ∃ g : AutL L, g.val = rootReflMat α := by
  have hT : (rootReflMat α)ᵀ = rootReflMat α := by
    ext i j
    simp only [rootReflMat, Matrix.sub_apply, Matrix.transpose_apply, Matrix.of_apply,
      Matrix.one_apply, eq_comm, mul_comm]
  have hsq : rootReflMat α * rootReflMat α = 1 := by
    ext i j
    simp only [Matrix.mul_apply, rootReflMat, Matrix.sub_apply, Matrix.one_apply, Matrix.of_apply]
    simp_rw [sub_mul, mul_sub, Finset.sum_sub_distrib]
    simp only [ite_mul, one_mul, zero_mul, mul_ite, mul_one, mul_zero,
      Finset.sum_ite_eq, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    have hprod : (∑ k : Fin d, α i * α k * (α k * α j)) = α i * α j * vnormSq α := by
      rw [vnormSq, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun k _ => ?_)
      ring
    rw [hprod, hα2]
    ring
  have hpres : ∀ v : Vec d, v ∈ L.mem → (rootReflMat α).mulVec v ∈ L.mem := by
    intro v hv
    rw [rootReflMat_mulVec]
    rcases L.integral_dot hv hα with ⟨z, hz⟩
    rw [hz]
    exact L.sub_mem hv (L.zsmul_mem z hα)
  refine ⟨⟨rootReflMat α, by rw [hT, hsq], by rw [hT, hsq], ?_⟩, rfl⟩
  intro v
  constructor
  · exact hpres v
  · intro hv
    have hback := hpres _ hv
    rw [Matrix.mulVec_mulVec, hsq, Matrix.one_mulVec] at hback
    exact hback

private lemma autL_affine_preserves_cosetEnergy {d : ℕ} {ι : Type*} [Fintype ι]
    (L : IntegralLattice d) (s : ℕ) (C : ι → Set (Vec d)) (F : Vec d → ℝ)
    (hpart : IsLatticeCosetPartition L s C) (hF : IsCosetEnergy C F)
    (g : AutL L) (u₀ : Vec d) (hu₀ : u₀ ∈ L.mem) :
    ∀ t : Vec d, F (g.val.mulVec t + u₀) = F t := by
  let ψ : Vec d → Vec d := fun x => g.val.mulVec x + u₀
  let ψinv : Vec d → Vec d := fun x => g.valᵀ.mulVec (x - u₀)
  have hleft : ∀ x, ψinv (ψ x) = x := by
    intro x
    simp only [ψ, ψinv, add_sub_cancel_right, Matrix.mulVec_mulVec, g.property.1, Matrix.one_mulVec]
  have hright : ∀ x, ψ (ψinv x) = x := by
    intro x
    simp only [ψ, ψinv, Matrix.mulVec_mulVec, g.property.2.1, Matrix.one_mulVec, sub_add_cancel]
  have hisom : ∀ x y, vdistSq (ψ x) (ψ y) = vdistSq x y := by
    intro x y
    have hsub : ψ x - ψ y = g.val.mulVec x - g.val.mulVec y := by
      funext i; simp [ψ]
    rw [vdistSq, hsub, ← vdistSq, ortho_vdistSq g.val g.property.1]
  have hψ_mem : ∀ {x}, x ∈ L.mem → ψ x ∈ L.mem :=
    fun hx => L.add_mem ((g.property.2.2 _).mp hx) hu₀
  have hψinv_mem : ∀ {x}, x ∈ L.mem → ψinv x ∈ L.mem := by
    intro x hx
    have hsub : x - u₀ ∈ L.mem := L.sub_mem hx hu₀
    rw [g.property.2.2]
    simpa [ψinv, Matrix.mulVec_mulVec, g.property.2.1] using hsub
  have hψ_diff : ∀ {x y}, (∃ w ∈ L.mem, x - y = (s : ℝ) • w) →
      ∃ w' ∈ L.mem, ψ x - ψ y = (s : ℝ) • w' := by
    rintro x y ⟨w, hw, hxy⟩
    refine ⟨g.val.mulVec w, (g.property.2.2 w).mp hw, ?_⟩
    have hsub : ψ x - ψ y = g.val.mulVec (x - y) := by
      rw [Matrix.mulVec_sub]; funext i; simp [ψ]
    rw [hsub, hxy, Matrix.mulVec_smul]
  have hψinv_diff : ∀ {x y}, (∃ w ∈ L.mem, x - y = (s : ℝ) • w) →
      ∃ w' ∈ L.mem, ψinv x - ψinv y = (s : ℝ) • w' := by
    rintro x y ⟨w, hw, hxy⟩
    have hw' : g.valᵀ.mulVec w ∈ L.mem := by
      rw [g.property.2.2]; simpa [Matrix.mulVec_mulVec, g.property.2.1] using hw
    refine ⟨g.valᵀ.mulVec w, hw', ?_⟩
    have hsub : ψinv x - ψinv y = g.valᵀ.mulVec (x - y) := by
      simp only [ψinv, ← Matrix.mulVec_sub]
      congr 1; funext i; simp
    rw [hsub, hxy, Matrix.mulVec_smul]
  have hmap_fwd : ∀ c : ι, ∃ c' : ι, ∀ v ∈ C c, ψ v ∈ C c' := by
    intro c
    rcases hpart.1 c with ⟨u, hu, hCc⟩
    rcases hpart.2.1 (ψ u) (hψ_mem hu) with ⟨c', hc'⟩
    refine ⟨c', fun v hv => ?_⟩
    rw [hCc] at hv
    rcases hpart.1 c' with ⟨u', hu', hCc'⟩
    rw [hCc'] at hc' ⊢
    rcases hψ_diff hv.2 with ⟨w₁, hw₁, h1⟩
    rcases hc'.2 with ⟨w₂, hw₂, h2⟩
    refine ⟨hψ_mem hv.1, w₁ + w₂, L.add_mem hw₁ hw₂, ?_⟩
    have hsum : ψ v - u' = (ψ v - ψ u) + (ψ u - u') := by funext i; simp
    rw [hsum, h1, h2]; funext i; simp; ring
  have hmap_bwd : ∀ c : ι, ∃ c' : ι, ∀ v ∈ C c, ψinv v ∈ C c' := by
    intro c
    rcases hpart.1 c with ⟨u, hu, hCc⟩
    rcases hpart.2.1 (ψinv u) (hψinv_mem hu) with ⟨c', hc'⟩
    refine ⟨c', fun v hv => ?_⟩
    rw [hCc] at hv
    rcases hpart.1 c' with ⟨u', hu', hCc'⟩
    rw [hCc'] at hc' ⊢
    rcases hψinv_diff hv.2 with ⟨w₁, hw₁, h1⟩
    rcases hc'.2 with ⟨w₂, hw₂, h2⟩
    refine ⟨hψinv_mem hv.1, w₁ + w₂, L.add_mem hw₁ hw₂, ?_⟩
    have hsum : ψinv v - u' = (ψinv v - ψinv u) + (ψinv u - u') := by funext i; simp
    rw [hsum, h1, h2]; funext i; simp; ring
  let π : ι → ι := fun c => Classical.choose (hmap_fwd c)
  let πinv : ι → ι := fun c => Classical.choose (hmap_bwd c)
  have hπ : ∀ c v, v ∈ C c → ψ v ∈ C (π c) := fun c => Classical.choose_spec (hmap_fwd c)
  have hπinv : ∀ c v, v ∈ C c → ψinv v ∈ C (πinv c) := fun c => Classical.choose_spec (hmap_bwd c)
  have hli : ∀ c, πinv (π c) = c := by
    intro c
    rcases hpart.1 c with ⟨u, hu, hCc⟩
    have hu_in : u ∈ C c := by rw [hCc]; exact ⟨hu, 0, L.zero_mem, by funext i; simp⟩
    have h2 := hπinv (π c) (ψ u) (hπ c u hu_in)
    rw [hleft u] at h2
    exact hpart.2.2 _ _ u h2 hu_in
  have hri : ∀ c, π (πinv c) = c := by
    intro c
    rcases hpart.1 c with ⟨u, hu, hCc⟩
    have hu_in : u ∈ C c := by rw [hCc]; exact ⟨hu, 0, L.zero_mem, by funext i; simp⟩
    have h2 := hπ (πinv c) (ψinv u) (hπinv c u hu_in)
    rw [hright u] at h2
    exact hpart.2.2 _ _ u h2 hu_in
  let eπ : ι ≃ ι := ⟨π, πinv, hli, hri⟩
  intro t
  have hle1 : F (ψ t) ≤ F t := by
    rcases hF.2 t with ⟨R, hR, hEq⟩
    let R' : ι → Vec d := fun c => ψ (R (πinv c))
    have hR' : IsFD C R' := fun c => by
      have hm := hπ (πinv c) (R (πinv c)) (hR (πinv c))
      rwa [hri c] at hm
    have havg : avgDistSq R' (ψ t) = avgDistSq R t := by
      unfold avgDistSq; congr 1
      simp_rw [show ∀ c, vdistSq (R' c) (ψ t) = vdistSq (R (πinv c)) t from fun c => hisom _ _]
      exact Fintype.sum_equiv eπ.symm (fun c => vdistSq (R (eπ.symm c)) t)
        (fun c => vdistSq (R c) t) (fun _ => rfl)
    calc F (ψ t) ≤ avgDistSq R' (ψ t) := hF.1 (ψ t) R' hR'
      _ = avgDistSq R t := havg
      _ = F t := hEq.symm
  have hle2 : F t ≤ F (ψ t) := by
    rcases hF.2 (ψ t) with ⟨R, hR, hEq⟩
    let R' : ι → Vec d := fun c => ψinv (R (π c))
    have hR' : IsFD C R' := fun c => by
      have hm := hπinv (π c) (R (π c)) (hR (π c))
      rwa [hli c] at hm
    have havg : avgDistSq R' t = avgDistSq R (ψ t) := by
      unfold avgDistSq; congr 1
      have hterm : ∀ c, vdistSq (R' c) t = vdistSq (R (π c)) (ψ t) := fun c => by
        rw [← hisom (R' c) t, show ψ (R' c) = R (π c) from hright _]
      simp_rw [hterm]
      exact Fintype.sum_equiv eπ (fun c => vdistSq (R (eπ c)) (ψ t))
        (fun c => vdistSq (R c) (ψ t)) (fun _ => rfl)
    calc F t ≤ avgDistSq R' t := hF.1 t R' hR'
      _ = avgDistSq R (ψ t) := havg
      _ = F (ψ t) := hEq.symm
  linarith

private lemma orbit_covers_alcove {d : ℕ} {ι K : Type*} [Fintype ι]
    (L : IntegralLattice d) (s m : ℕ) (hm : 0 < m)
    (C : ι → Set (Vec d)) (F : Vec d → ℝ)
    (hpart : IsLatticeCosetPartition L s C) (hF : IsCosetEnergy C F)
    (hAut_fin : Finite (AutL L))
    (hgrid : ∀ v ∈ L.mem, ∃ z : Fin d → ℤ, ∀ i, v i = (z i : ℝ) / (m : ℝ))
    (α : K → Vec d) (koff : K → ℤ) (sgn : K → ℝ)
    (hα_mem : ∀ k, α k ∈ L.mem) (hα2 : ∀ k, vnormSq (α k) = 2)
    (hsgn : ∀ k, sgn k = 1 ∨ sgn k = -1)
    (p₀ : Vec d) (hp₀ : ∀ k, sgn k * (koff k : ℝ) < vdot p₀ (sgn k • α k)) :
    ∀ t : Vec d, ∃ t' ∈ closedAlcove (fun k => sgn k • α k) (fun k => sgn k * (koff k : ℝ)),
      F t = F t' := by
  intro t
  -- For each fixed `g : AutL L`, the shifted lattice `{g t + u | u ∈ L}` attains min distance to `p₀`
  have hmin_g : ∀ g : AutL L, ∃ u ∈ L.mem,
      ∀ u' ∈ L.mem, vdistSq (g.val.mulVec t + u) p₀ ≤ vdistSq (g.val.mulVec t + u') p₀ := by
    intro g
    have h := exists_min_of_int_scaled m hm L.mem ⟨0, L.zero_mem⟩ hgrid (p₀ - g.val.mulVec t)
    rcases h with ⟨u, hu, hmin⟩
    refine ⟨u, hu, fun u' hu' => ?_⟩
    have heq : ∀ x : Vec d, vdistSq (g.val.mulVec t + x) p₀ = vdistSq x (p₀ - g.val.mulVec t) := by
      intro x; simp only [vdistSq, vnormSq, Pi.add_apply, Pi.sub_apply]
      refine Finset.sum_congr rfl (fun i _ => ?_); ring
    rw [heq u, heq u']
    exact hmin u' hu'
  have hAut_ne : Nonempty (AutL L) :=
    ⟨⟨1, by simp, by simp, fun v => by simp⟩⟩
  let uOf : AutL L → Vec d := fun g => Classical.choose (hmin_g g)
  have huOf_mem : ∀ g, uOf g ∈ L.mem := fun g => (Classical.choose_spec (hmin_g g)).1
  have huOf_min : ∀ g u', u' ∈ L.mem →
      vdistSq (g.val.mulVec t + uOf g) p₀ ≤ vdistSq (g.val.mulVec t + u') p₀ :=
    fun g => (Classical.choose_spec (hmin_g g)).2
  rcases Finite.exists_min (fun g : AutL L => vdistSq (g.val.mulVec t + uOf g) p₀) with ⟨g₀, hg₀⟩
  let t' : Vec d := g₀.val.mulVec t + uOf g₀
  have hmin_orb : ∀ (g : AutL L) (u : Vec d), u ∈ L.mem →
      vdistSq t' p₀ ≤ vdistSq (g.val.mulVec t + u) p₀ := by
    intro g u hu
    exact le_trans (hg₀ g) (huOf_min g u hu)
  refine ⟨t', ?_, (autL_affine_preserves_cosetEnergy L s C F hpart hF g₀ (uOf g₀) (huOf_mem g₀) t).symm⟩
  intro k
  rcases rootReflMat_mem_AutL L (α k) (hα_mem k) (hα2 k) with ⟨sg, hsg⟩
  let g1 : AutL L :=
    ⟨sg.val * g₀.val,
     by rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc sg.valᵀ,
            sg.property.1, Matrix.one_mul, g₀.property.1],
     by rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc g₀.val,
            g₀.property.2.1, Matrix.one_mul, sg.property.2.1],
     fun v => by rw [← Matrix.mulVec_mulVec, ← sg.property.2.2, ← g₀.property.2.2]⟩
  let u1 : Vec d := sg.val.mulVec (uOf g₀) + (koff k : ℝ) • α k
  have hu1 : u1 ∈ L.mem :=
    L.add_mem ((sg.property.2.2 _).mp (huOf_mem g₀)) (L.zsmul_mem (koff k) (hα_mem k))
  have hrefl_t' : reflectWall (α k) (koff k : ℝ) t' = g1.val.mulVec t + u1 := by
    unfold reflectWall
    rw [hα2 k]
    have hsg_mv : ∀ x, sg.val.mulVec x = x - vdot x (α k) • α k := by
      intro x; rw [hsg, rootReflMat_mulVec]
    have h1 : g1.val.mulVec t + u1 = sg.val.mulVec t' + (koff k : ℝ) • α k := by
      simp only [g1, u1, t', Matrix.mulVec_add, ← Matrix.mulVec_mulVec]
      funext i; simp; ring
    rw [h1, hsg_mv t']
    funext i; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  have hle := hmin_orb g1 u1 hu1
  rw [← hrefl_t'] at hle
  have hα_ne : vnormSq (α k) ≠ 0 := by rw [hα2 k]; norm_num
  have hisom := reflectWall_isom (α k) (koff k : ℝ) hα_ne
  have hinvol := reflectWall_invol (α k) (koff k : ℝ) hα_ne
  have hstep : vdistSq (reflectWall (α k) (koff k : ℝ) t') p₀ =
      vdistSq t' (reflectWall (α k) (koff k : ℝ) p₀) := by
    rw [← hisom t' (reflectWall (α k) (koff k : ℝ) p₀), hinvol]
  rw [hstep] at hle
  -- Expand vdistSq t' (reflectWall (α k) (koff k) p₀) - vdistSq t' p₀
  have hexp : vdistSq t' (reflectWall (α k) (koff k : ℝ) p₀) - vdistSq t' p₀ =
      2 * (vdot t' (α k) - (koff k : ℝ)) * (vdot p₀ (α k) - (koff k : ℝ)) := by
    have hsub : t' - reflectWall (α k) (koff k : ℝ) p₀ =
        (t' - p₀) + (vdot p₀ (α k) - (koff k : ℝ)) • α k := by
      unfold reflectWall; rw [hα2 k]
      funext i; simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    rw [vdistSq, hsub, vnormSq_add, vnormSq_smul, hα2 k, vdot_smul_right, vdot_sub_left, vdistSq]
    ring
  have hprod : 0 ≤ (vdot t' (α k) - (koff k : ℝ)) * (vdot p₀ (α k) - (koff k : ℝ)) := by linarith
  have hp₀k := hp₀ k
  dsimp only
  rw [vdot_smul_right] at hp₀k ⊢
  rcases hsgn k with hs1 | hs2
  · rw [hs1] at hp₀k ⊢
    have hpos : 0 < vdot p₀ (α k) - (koff k : ℝ) := by linarith
    have : 0 ≤ vdot t' (α k) - (koff k : ℝ) := nonneg_of_mul_nonneg_left hprod hpos
    linarith
  · rw [hs2] at hp₀k ⊢
    have hneg : vdot p₀ (α k) - (koff k : ℝ) < 0 := by linarith
    have : vdot t' (α k) - (koff k : ℝ) ≤ 0 := nonpos_of_mul_nonneg_left hprod hneg
    linarith

/-! ### Private Bridges from `WeylBISECert` Lists to Real Sums & Exact `D_4` / `E_8` Certificates -/

private lemma fin_sum_list_int {α : Type} (f : α → ℤ) :
    ∀ (xs : List α),
      (∑ k : Fin xs.length, ((f xs[k.val] : ℤ) : ℝ)) = ((WeylBISECert.sumInt f xs : ℤ) : ℝ)
  | [] => by simp [WeylBISECert.sumInt]
  | x :: xs => by
    change (∑ k : Fin (xs.length + 1), ((f (x :: xs)[k.val] : ℤ) : ℝ)) = _
    rw [Fin.sum_univ_succ]
    simp only [WeylBISECert.sumInt, Int.cast_add, Fin.val_zero, Fin.val_succ,
      List.getElem_cons_zero, List.getElem_cons_succ]
    rw [fin_sum_list_int f xs]

private lemma fin_sum_cast_eq {α : Type} {M : ℕ} (f : α → ℤ) (xs : List α) (hlen : xs.length = M) :
    (∑ k : Fin M, ((f (xs[k.val]'(by rw [hlen]; exact k.isLt)) : ℤ) : ℝ)) =
      ((WeylBISECert.sumInt f xs : ℤ) : ℝ) := by
  subst hlen
  exact fin_sum_list_int f xs

private lemma d4Basis_equiv (z : Fin 4 → ℤ) (he : Even (∑ i : Fin 4, z i)) :
    let w0 := z 0
    let w1 := z 0 + z 1
    let w2 := (z 0 + z 1 + z 2 - z 3).ediv 2
    let w3 := (z 0 + z 1 + z 2 + z 3).ediv 2
    z 0 = w0 ∧ z 1 = -w0 + w1 ∧ z 2 = -w1 + w2 + w3 ∧ z 3 = -w2 + w3 := by
  have hsum : ∑ i : Fin 4, z i = z 0 + z 1 + z 2 + z 3 := Fin.sum_univ_four z
  rw [hsum] at he
  rcases he with ⟨k, hk⟩
  dsimp only
  simp only [int_ediv_eq]
  refine ⟨trivial, by ring, by omega, by omega⟩

private lemma base_s_reconstruct_4 (s : ℕ) (hs : 1 ≤ s) (c : Fin (s ^ 4)) :
    c.val = ((((c.val / (s * s * s)) % s) * s + ((c.val / (s * s)) % s)) * s +
      ((c.val / s) % s)) * s + (c.val % s) := by
  have hs0 : 0 < s := by omega
  have hlt : c.val / (s * s * s) < s := by
    rw [Nat.div_lt_iff_lt_mul (by positivity)]
    have h4 : s ^ 4 = s * (s * s * s) := by ring
    linarith [c.isLt]
  rw [Nat.mod_eq_of_lt hlt]
  have h1 := Nat.div_add_mod c.val s
  have h2 := Nat.div_add_mod (c.val / s) s
  have h3 := Nat.div_add_mod (c.val / (s * s)) s
  have hd2 : c.val / s / s = c.val / (s * s) := Nat.div_div_eq_div_mul _ _ _
  have hd3 : c.val / (s * s) / s = c.val / (s * s * s) := Nat.div_div_eq_div_mul _ _ _
  rw [hd2] at h2; rw [hd3] at h3
  set q1 := c.val / s
  set q2 := c.val / (s * s)
  set q3 := c.val / (s * s * s)
  calc c.val = s * q1 + c.val % s := h1.symm
    _ = s * (s * q2 + q1 % s) + c.val % s := by conv_lhs => rw [← h2]
    _ = s * (s * (s * q3 + q2 % s) + q1 % s) + c.val % s := by conv_lhs => rw [← h3]
    _ = (((q3 * s + q2 % s) * s + q1 % s) * s) + c.val % s := by ring

private lemma d4Coset_partition (s : ℕ) (hs : 1 ≤ s) :
    IsLatticeCosetPartition D4Lattice s (d4Coset s) := by
  have hbase_mem : ∀ k : Fin (s ^ 4), d4CosetBase s k ∈ D4Lattice.mem := by
    intro k
    rw [mem_D4Lattice]
    let m3 : ℤ := (k.val % s : ℕ)
    let m2 : ℤ := ((k.val / s) % s : ℕ)
    let m1 : ℤ := ((k.val / (s * s)) % s : ℕ)
    let m0 : ℤ := ((k.val / (s * s * s)) % s : ℕ)
    refine ⟨![m0, -m0 + m1, -m1 + m2 + m3, -m2 + m3], ?_, ?_⟩
    · intro i; fin_cases i <;> simp [d4CosetBase, m0, m1, m2, m3]
    · rw [Fin.sum_univ_four]
      exact ⟨m3, by simp; ring⟩
  refine ⟨fun k => ⟨d4CosetBase s k, hbase_mem k, rfl⟩, ?_, ?_⟩
  · rintro u hu
    rw [mem_D4Lattice] at hu
    rcases hu with ⟨z, hz, he⟩
    have hrec := d4Basis_equiv z he
    set w0 := z 0
    set w1 := z 0 + z 1
    set w2 := (z 0 + z 1 + z 2 - z 3).ediv 2
    set w3 := (z 0 + z 1 + z 2 + z 3).ediv 2
    let m0 := (w0.emod s).toNat
    let m1 := (w1.emod s).toNat
    let m2 := (w2.emod s).toNat
    let m3 := (w3.emod s).toNat
    have hm0 : m0 < s := by
      have hlt := Int.emod_lt_of_pos w0 (by omega : (0 : ℤ) < s)
      simp only [m0, int_emod_eq] at hlt ⊢; omega
    have hm1 : m1 < s := by
      have hlt := Int.emod_lt_of_pos w1 (by omega : (0 : ℤ) < s)
      simp only [m1, int_emod_eq] at hlt ⊢; omega
    have hm2 : m2 < s := by
      have hlt := Int.emod_lt_of_pos w2 (by omega : (0 : ℤ) < s)
      simp only [m2, int_emod_eq] at hlt ⊢; omega
    have hm3 : m3 < s := by
      have hlt := Int.emod_lt_of_pos w3 (by omega : (0 : ℤ) < s)
      simp only [m3, int_emod_eq] at hlt ⊢; omega
    let idx : ℕ := ((m0 * s + m1) * s + m2) * s + m3
    have hidx_lt : idx < s ^ 4 := by
      have h1 : m0 * s + m1 < s * s := by nlinarith
      have h2 : (m0 * s + m1) * s + m2 < s * s * s := by nlinarith
      have h3 : ((m0 * s + m1) * s + m2) * s + m3 < s * s * s * s := by nlinarith
      have h4 : s ^ 4 = s * s * s * s := by ring
      simpa [idx, h4] using h3
    refine ⟨⟨idx, hidx_lt⟩, ⟨z, hz, he⟩, ?_⟩
    have hd3 : idx % s = m3 := by
      have : idx = ((m0 * s + m1) * s + m2) * s + m3 := rfl
      rw [this, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hm3]
    have hd2 : (idx / s) % s = m2 := by
      have hdiv : idx / s = (m0 * s + m1) * s + m2 := by
        have : idx = m3 + ((m0 * s + m1) * s + m2) * s := by dsimp [idx]; ring
        rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm3, zero_add]
      rw [hdiv, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hm2]
    have hd1 : (idx / (s * s)) % s = m1 := by
      have hdiv : idx / (s * s) = m0 * s + m1 := by
        rw [← Nat.div_div_eq_div_mul]
        have hdiv1 : idx / s = (m0 * s + m1) * s + m2 := by
          have : idx = m3 + ((m0 * s + m1) * s + m2) * s := by dsimp [idx]; ring
          rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm3, zero_add]
        rw [hdiv1]
        have : (m0 * s + m1) * s + m2 = m2 + (m0 * s + m1) * s := by ring
        rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm2, zero_add]
      rw [hdiv, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hm1]
    have hd0 : (idx / (s * s * s)) % s = m0 := by
      have hdiv : idx / (s * s * s) = m0 := by
        rw [← Nat.div_div_eq_div_mul]
        have hdiv2 : idx / (s * s) = m0 * s + m1 := by
          rw [← Nat.div_div_eq_div_mul]
          have hdiv1 : idx / s = (m0 * s + m1) * s + m2 := by
            have : idx = m3 + ((m0 * s + m1) * s + m2) * s := by dsimp [idx]; ring
            rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm3, zero_add]
          rw [hdiv1]
          have : (m0 * s + m1) * s + m2 = m2 + (m0 * s + m1) * s := by ring
          rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm2, zero_add]
        rw [hdiv2]
        have : m0 * s + m1 = m1 + m0 * s := by ring
        rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm1, zero_add]
      rw [hdiv, Nat.mod_eq_of_lt hm0]
    let q0 : ℤ := w0.ediv s
    let q1 : ℤ := w1.ediv s
    let q2 : ℤ := w2.ediv s
    let q3 : ℤ := w3.ediv s
    have hq0 : w0 - (m0 : ℤ) = (s : ℤ) * q0 := by
      have h1 := Int.mul_ediv_add_emod w0 s
      have h2 : 0 ≤ w0 % (s : ℤ) := Int.emod_nonneg w0 (by omega)
      have h3 : (m0 : ℤ) = w0 % (s : ℤ) := Int.toNat_of_nonneg h2
      dsimp only [q0, int_ediv_eq]; linarith
    have hq1 : w1 - (m1 : ℤ) = (s : ℤ) * q1 := by
      have h1 := Int.mul_ediv_add_emod w1 s
      have h2 : 0 ≤ w1 % (s : ℤ) := Int.emod_nonneg w1 (by omega)
      have h3 : (m1 : ℤ) = w1 % (s : ℤ) := Int.toNat_of_nonneg h2
      dsimp only [q1, int_ediv_eq]; linarith
    have hq2 : w2 - (m2 : ℤ) = (s : ℤ) * q2 := by
      have h1 := Int.mul_ediv_add_emod w2 s
      have h2 : 0 ≤ w2 % (s : ℤ) := Int.emod_nonneg w2 (by omega)
      have h3 : (m2 : ℤ) = w2 % (s : ℤ) := Int.toNat_of_nonneg h2
      dsimp only [q2, int_ediv_eq]; linarith
    have hq3 : w3 - (m3 : ℤ) = (s : ℤ) * q3 := by
      have h1 := Int.mul_ediv_add_emod w3 s
      have h2 : 0 ≤ w3 % (s : ℤ) := Int.emod_nonneg w3 (by omega)
      have h3 : (m3 : ℤ) = w3 % (s : ℤ) := Int.toNat_of_nonneg h2
      dsimp only [q3, int_ediv_eq]; linarith
    let zw : Fin 4 → ℤ := ![q0, -q0 + q1, -q1 + q2 + q3, -q2 + q3]
    refine ⟨fun i => (zw i : ℝ), ⟨zw, fun _ => rfl, ?_⟩, ?_⟩
    · rw [Fin.sum_univ_four]; exact ⟨q3, by simp [zw]; ring⟩
    · funext i
      fin_cases i <;>
        simp only [fin4_mk_eq.1, fin4_mk_eq.2.1, fin4_mk_eq.2.2.1, fin4_mk_eq.2.2.2,
          Pi.sub_apply, Pi.smul_apply, smul_eq_mul, d4CosetBase, hz, zw,
          hd0, hd1, hd2, hd3, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      · have : z 0 - (m0 : ℤ) = (s : ℤ) * q0 := by linarith [hrec.1]
        have hc : ((z 0 - (m0 : ℤ) : ℤ) : ℝ) = (((s : ℤ) * q0 : ℤ) : ℝ) := by exact_mod_cast this
        push_cast at hc ⊢; linarith
      · have : z 1 - (-(m0 : ℤ) + (m1 : ℤ)) = (s : ℤ) * (-q0 + q1) := by linarith [hrec.2.1]
        have hc : ((z 1 - (-(m0 : ℤ) + (m1 : ℤ)) : ℤ) : ℝ) = (((s : ℤ) * (-q0 + q1) : ℤ) : ℝ) := by
          exact_mod_cast this
        push_cast at hc ⊢; linarith
      · have : z 2 - (-(m1 : ℤ) + (m2 : ℤ) + (m3 : ℤ)) = (s : ℤ) * (-q1 + q2 + q3) := by
          linarith [hrec.2.2.1]
        have hc : ((z 2 - (-(m1 : ℤ) + (m2 : ℤ) + (m3 : ℤ)) : ℤ) : ℝ) =
            (((s : ℤ) * (-q1 + q2 + q3) : ℤ) : ℝ) := by exact_mod_cast this
        push_cast at hc ⊢; linarith
      · have : z 3 - (-(m2 : ℤ) + (m3 : ℤ)) = (s : ℤ) * (-q2 + q3) := by linarith [hrec.2.2.2]
        have hc : ((z 3 - (-(m2 : ℤ) + (m3 : ℤ)) : ℤ) : ℝ) = (((s : ℤ) * (-q2 + q3) : ℤ) : ℝ) := by
          exact_mod_cast this
        push_cast at hc ⊢; linarith
  · intro c₁ c₂ u hu₁ hu₂
    rcases hu₁ with ⟨_, w₁, ⟨zw₁, hzw₁, he₁⟩, hdiff₁⟩
    rcases hu₂ with ⟨_, w₂, ⟨zw₂, hzw₂, he₂⟩, hdiff₂⟩
    have hsub : d4CosetBase s c₂ - d4CosetBase s c₁ = (s : ℝ) • (w₁ - w₂) := by
      funext i
      have h1 := congrFun hdiff₁ i
      have h2 := congrFun hdiff₂ i
      simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at h1 h2 ⊢
      linarith
    have hzd : ∀ i : Fin 4,
        ∃ z : ℤ, (w₁ - w₂) i = (z : ℝ) := fun i => ⟨zw₁ i - zw₂ i, by simp [hzw₁ i, hzw₂ i]⟩
    have hzw_ev : Even (∑ i : Fin 4, (zw₁ i - zw₂ i)) := by
      simpa [Finset.sum_sub_distrib] using he₁.sub he₂
    have hrec := d4Basis_equiv (fun i => zw₁ i - zw₂ i) hzw_ev
    -- Recover each base-s digit equality from `hsub`
    let a3 : ℕ := c₁.val % s; let b3 : ℕ := c₂.val % s
    let a2 : ℕ := (c₁.val / s) % s; let b2 : ℕ := (c₂.val / s) % s
    let a1 : ℕ := (c₁.val / (s * s)) % s; let b1 : ℕ := (c₂.val / (s * s)) % s
    let a0 : ℕ := (c₁.val / (s * s * s)) % s; let b0 : ℕ := (c₂.val / (s * s * s)) % s
    have h0 := congrFun hsub 0
    have h1 := congrFun hsub 1
    have h2 := congrFun hsub 2
    have h3 := congrFun hsub 3
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, d4CosetBase, hzw₁, hzw₂,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at h0 h1 h2 h3
    push_cast at h0 h1 h2 h3
    have hi0 : (b0 : ℤ) - (a0 : ℤ) = (s : ℤ) * (zw₁ 0 - zw₂ 0) := by
      have : (((b0 : ℤ) - (a0 : ℤ) : ℤ) : ℝ) = (((s : ℤ) * (zw₁ 0 - zw₂ 0) : ℤ) : ℝ) := by
        dsimp only [a0, b0]; push_cast; linarith
      exact_mod_cast this
    have hi1 : (-(b0 : ℤ) + b1) - (-(a0 : ℤ) + a1) = (s : ℤ) * (zw₁ 1 - zw₂ 1) := by
      have : (((-(b0 : ℤ) + b1) - (-(a0 : ℤ) + a1) : ℤ) : ℝ) =
          (((s : ℤ) * (zw₁ 1 - zw₂ 1) : ℤ) : ℝ) := by dsimp only [a0, a1, b0, b1]; push_cast; linarith
      exact_mod_cast this
    have hi2 : (-(b1 : ℤ) + b2 + b3) - (-(a1 : ℤ) + a2 + a3) = (s : ℤ) * (zw₁ 2 - zw₂ 2) := by
      have : (((-(b1 : ℤ) + b2 + b3) - (-(a1 : ℤ) + a2 + a3) : ℤ) : ℝ) =
          (((s : ℤ) * (zw₁ 2 - zw₂ 2) : ℤ) : ℝ) := by
        dsimp only [a1, a2, a3, b1, b2, b3]; push_cast; linarith
      exact_mod_cast this
    have hi3 : (-(b2 : ℤ) + b3) - (-(a2 : ℤ) + a3) = (s : ℤ) * (zw₁ 3 - zw₂ 3) := by
      have : (((-(b2 : ℤ) + b3) - (-(a2 : ℤ) + a3) : ℤ) : ℝ) =
          (((s : ℤ) * (zw₁ 3 - zw₂ 3) : ℤ) : ℝ) := by dsimp only [a2, a3, b2, b3]; push_cast; linarith
      exact_mod_cast this
    have ha0 : a0 < s := Nat.mod_lt _ (by omega)
    have hb0 : b0 < s := Nat.mod_lt _ (by omega)
    have ha1 : a1 < s := Nat.mod_lt _ (by omega)
    have hb1 : b1 < s := Nat.mod_lt _ (by omega)
    have ha2 : a2 < s := Nat.mod_lt _ (by omega)
    have hb2 : b2 < s := Nat.mod_lt _ (by omega)
    have ha3 : a3 < s := Nat.mod_lt _ (by omega)
    have hb3 : b3 < s := Nat.mod_lt _ (by omega)
    have heq0 : a0 = b0 := eq_of_sub_eq_mul_of_lt s a0 b0 ha0 hb0 _ hi0
    have heq1 : a1 = b1 := eq_of_sub_eq_mul_of_lt s a1 b1 ha1 hb1
      ((zw₁ 0 - zw₂ 0) + (zw₁ 1 - zw₂ 1)) (by linarith)
    have hsum_d23 : (b2 : ℤ) - (a2 : ℤ) =
        (s : ℤ) * ((zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) - (zw₁ 3 - zw₂ 3)).ediv 2) := by
      have hcomb : 2 * ((b2 : ℤ) - (a2 : ℤ)) =
          (s : ℤ) * (zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) - (zw₁ 3 - zw₂ 3)) := by
        linarith
      have hev2 : (zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) - (zw₁ 3 - zw₂ 3)) =
          2 * ((zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) - (zw₁ 3 - zw₂ 3)).ediv 2) := by
        linarith [hrec.1, hrec.2.1, hrec.2.2.1, hrec.2.2.2]
      have h2eq : 2 * ((b2 : ℤ) - (a2 : ℤ)) =
          2 * ((s : ℤ) * ((zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) - (zw₁ 3 - zw₂ 3)).ediv 2)) := by
        rw [hev2] at hcomb
        calc 2 * ((b2 : ℤ) - (a2 : ℤ))
            = (s : ℤ) * (2 * ((zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) - (zw₁ 3 - zw₂ 3)).ediv 2)) := hcomb
          _ = 2 * ((s : ℤ) * ((zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) - (zw₁ 3 - zw₂ 3)).ediv 2)) := by ring
      omega
    have heq2 : a2 = b2 := eq_of_sub_eq_mul_of_lt s a2 b2 ha2 hb2 _ hsum_d23
    have hsum_d3 : (b3 : ℤ) - (a3 : ℤ) =
        (s : ℤ) * ((zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) + (zw₁ 3 - zw₂ 3)).ediv 2) := by
      have hcomb : 2 * ((b3 : ℤ) - (a3 : ℤ)) =
          (s : ℤ) * (zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) + (zw₁ 3 - zw₂ 3)) := by
        linarith
      have hev3 : (zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) + (zw₁ 3 - zw₂ 3)) =
          2 * ((zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) + (zw₁ 3 - zw₂ 3)).ediv 2) := by
        linarith [hrec.1, hrec.2.1, hrec.2.2.1, hrec.2.2.2]
      have h2eq : 2 * ((b3 : ℤ) - (a3 : ℤ)) =
          2 * ((s : ℤ) * ((zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) + (zw₁ 3 - zw₂ 3)).ediv 2)) := by
        rw [hev3] at hcomb
        calc 2 * ((b3 : ℤ) - (a3 : ℤ))
            = (s : ℤ) * (2 * ((zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) + (zw₁ 3 - zw₂ 3)).ediv 2)) := hcomb
          _ = 2 * ((s : ℤ) * ((zw₁ 0 - zw₂ 0 + (zw₁ 1 - zw₂ 1) + (zw₁ 2 - zw₂ 2) + (zw₁ 3 - zw₂ 3)).ediv 2)) := by ring
      omega
    have heq3 : a3 = b3 := eq_of_sub_eq_mul_of_lt s a3 b3 ha3 hb3 _ hsum_d3
    apply Fin.ext
    rw [base_s_reconstruct_4 s hs c₁, base_s_reconstruct_4 s hs c₂]
    dsimp only [a0, a1, a2, a3, b0, b1, b2, b3] at heq0 heq1 heq2 heq3
    rw [heq0, heq1, heq2, heq3]

private lemma d4_cosetEnergy_exists (s : ℕ) (hs : 1 ≤ s) :
    ∃ F : Vec 4 → ℝ, IsCosetEnergy (d4Coset s) F := by
  refine (cosetEnergy_exists_unique (d4Coset s) ?_).1
  intro k t
  have hpart := d4Coset_partition s hs
  rcases hpart.1 k with ⟨u, hu, hCk⟩
  have hne : (d4Coset s k).Nonempty := ⟨u, by rw [hCk]; exact ⟨hu, 0, D4Lattice.zero_mem, by funext i; simp⟩⟩
  exact exists_min_of_int_scaled 1 one_pos (d4Coset s k) hne
    (fun v hv => by rcases hv.1 with ⟨z, hz, _⟩; exact ⟨z, fun i => by simp [hz i]⟩) t

private lemma autL_D4_finite : Finite (AutL D4Lattice) := by
  let e2 : Fin 4 → Vec 4 := fun j k => if k = j then 2 else 0
  have he2_dn : ∀ j : Fin 4, IsDn (e2 j) := by
    intro j
    refine ⟨fun k => if k = j then 2 else 0, fun k => by simp [e2], ?_⟩
    simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true]; exact ⟨1, by ring⟩
  have hge2 : ∀ (g : AutL D4Lattice) (j : Fin 4), IsDn (g.val.mulVec (e2 j)) := fun g j =>
    (mem_D4Lattice _).mp ((g.property.2.2 _).mp ((mem_D4Lattice _).mpr (he2_dn j)))
  have hbound : ∀ (g : AutL D4Lattice) (i j : Fin 4),
      -2 ≤ Classical.choose (hge2 g j) i ∧ Classical.choose (hge2 g j) i ≤ 2 := by
    intro g i j
    have hz := (Classical.choose_spec (hge2 g j)).1
    have hnorm : vnormSq (g.val.mulVec (e2 j)) = 4 := by
      rw [← vdot_self, ortho_vdot g.val g.property.1, vdot_self]
      simp only [vnormSq, e2]
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ j)]
      have hrest : ∑ k ∈ Finset.univ.erase j, (if k = j then (2 : ℝ) else 0) ^ 2 = 0 :=
        Finset.sum_eq_zero (fun k hk => by simp [(Finset.mem_erase.mp hk).1])
      rw [hrest]; norm_num
    have hsq : (Classical.choose (hge2 g j) i : ℝ) ^ 2 ≤ 4 := by
      rw [← hz i]
      have := Finset.single_le_sum (f := fun k => (g.val.mulVec (e2 j) k) ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
      unfold vnormSq at hnorm
      linarith
    have hlt : |(Classical.choose (hge2 g j) i : ℝ)| ≤ 2 := by
      nlinarith [sq_abs (Classical.choose (hge2 g j) i : ℝ)]
    have hb := abs_le.mp hlt
    exact ⟨by exact_mod_cast hb.1, by exact_mod_cast hb.2⟩
  let f : AutL D4Lattice → (Fin 4 → Fin 4 → Fin 5) := fun g i j =>
    ⟨(Classical.choose (hge2 g j) i + 2).toNat, by have hb := hbound g i j; omega⟩
  refine Finite.of_injective f ?_
  intro g₁ g₂ heq
  apply Subtype.ext
  ext i j
  have h1 := (Classical.choose_spec (hge2 g₁ j)).1 i
  have h2 := (Classical.choose_spec (hge2 g₂ j)).1 i
  have hmv : ∀ g : AutL D4Lattice, g.val.mulVec (e2 j) i = 2 * g.val i j := by
    intro g
    simp only [Matrix.mulVec, dotProduct, e2, mul_ite, mul_zero, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring
  have hfi := congrArg (fun h => (h i j).val) heq
  simp only [f] at hfi
  have hb1 := hbound g₁ i j
  have hb2 := hbound g₂ i j
  have hzeq : Classical.choose (hge2 g₁ j) i = Classical.choose (hge2 g₂ j) i := by omega
  rw [hmv g₁] at h1
  rw [hmv g₂] at h2
  have hcast : (Classical.choose (hge2 g₁ j) i : ℝ) = (Classical.choose (hge2 g₂ j) i : ℝ) := by
    exact_mod_cast hzeq
  linarith

private lemma d4_vec4Z_in_coset (s : ℕ) (hs : 1 ≤ s) (k : Fin (s ^ 4))
    (v : WeylBISECert.Vec4Z) (hvD4 : v.isD4 = true) (hidx : v.d4CosetIdx s = k.val) :
    vec4ZToReal v ∈ d4Coset s k := by
  have hsum_ev : v.coordSum % 2 = 0 := by
    simpa [WeylBISECert.Vec4Z.isD4, int_emod_eq] using hvD4
  let z : Fin 4 → ℤ := ![v.x0, v.x1, v.x2, v.x3]
  have hz_ev : Even (∑ i : Fin 4, z i) := by
    rw [Fin.sum_univ_four]
    simp only [z, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    unfold WeylBISECert.Vec4Z.coordSum at hsum_ev
    exact Int.even_iff.mpr (by omega)
  have hmem : IsDn (vec4ZToReal v) :=
    ⟨z, fun i => by fin_cases i <;> simp [vec4ZToReal, z], hz_ev⟩
  let w0 := v.x0
  let w1 := v.x0 + v.x1
  let w2 := (v.x0 + v.x1 + v.x2 - v.x3).ediv 2
  let w3 := (v.x0 + v.x1 + v.x2 + v.x3).ediv 2
  let m0 := (w0.emod s).toNat
  let m1 := (w1.emod s).toNat
  let m2 := (w2.emod s).toNat
  let m3 := (w3.emod s).toNat
  have hm0 : m0 < s := by
    have hlt := Int.emod_lt_of_pos w0 (by omega : (0 : ℤ) < s)
    simp only [m0, int_emod_eq] at hlt ⊢; omega
  have hm1 : m1 < s := by
    have hlt := Int.emod_lt_of_pos w1 (by omega : (0 : ℤ) < s)
    simp only [m1, int_emod_eq] at hlt ⊢; omega
  have hm2 : m2 < s := by
    have hlt := Int.emod_lt_of_pos w2 (by omega : (0 : ℤ) < s)
    simp only [m2, int_emod_eq] at hlt ⊢; omega
  have hm3 : m3 < s := by
    have hlt := Int.emod_lt_of_pos w3 (by omega : (0 : ℤ) < s)
    simp only [m3, int_emod_eq] at hlt ⊢; omega
  have hk_eq : k.val = ((m0 * s + m1) * s + m2) * s + m3 := by
    simpa [WeylBISECert.Vec4Z.d4CosetIdx, WeylBISECert.Vec4Z.d4BasisCoords, w0, w1, w2, w3,
      m0, m1, m2, m3] using hidx.symm
  have hd3 : k.val % s = m3 := by
    rw [hk_eq, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hm3]
  have hd2 : (k.val / s) % s = m2 := by
    have hdiv : k.val / s = (m0 * s + m1) * s + m2 := by
      have : k.val = m3 + ((m0 * s + m1) * s + m2) * s := by rw [hk_eq]; ring
      rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm3, zero_add]
    rw [hdiv, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hm2]
  have hd1 : (k.val / (s * s)) % s = m1 := by
    have hdiv : k.val / (s * s) = m0 * s + m1 := by
      rw [← Nat.div_div_eq_div_mul]
      have hdiv1 : k.val / s = (m0 * s + m1) * s + m2 := by
        have : k.val = m3 + ((m0 * s + m1) * s + m2) * s := by rw [hk_eq]; ring
        rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm3, zero_add]
      rw [hdiv1]
      have : (m0 * s + m1) * s + m2 = m2 + (m0 * s + m1) * s := by ring
      rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm2, zero_add]
    rw [hdiv, Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hm1]
  have hd0 : (k.val / (s * s * s)) % s = m0 := by
    have hdiv : k.val / (s * s * s) = m0 := by
      rw [← Nat.div_div_eq_div_mul]
      have hdiv2 : k.val / (s * s) = m0 * s + m1 := by
        rw [← Nat.div_div_eq_div_mul]
        have hdiv1 : k.val / s = (m0 * s + m1) * s + m2 := by
          have : k.val = m3 + ((m0 * s + m1) * s + m2) * s := by rw [hk_eq]; ring
          rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm3, zero_add]
        rw [hdiv1]
        have : (m0 * s + m1) * s + m2 = m2 + (m0 * s + m1) * s := by ring
        rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm2, zero_add]
      rw [hdiv2]
      have : m0 * s + m1 = m1 + m0 * s := by ring
      rw [this, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hm1, zero_add]
    rw [hdiv, Nat.mod_eq_of_lt hm0]
  have hrec := d4Basis_equiv z hz_ev
  simp only [z, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at hrec
  let q0 := w0.ediv s; let q1 := w1.ediv s; let q2 := w2.ediv s; let q3 := w3.ediv s
  have hq0 : w0 - (m0 : ℤ) = (s : ℤ) * q0 := by
    have := Int.mul_ediv_add_emod w0 s; have h2 := Int.emod_nonneg w0 (by omega : (s : ℤ) ≠ 0)
    have h3 : (m0 : ℤ) = w0 % (s : ℤ) := Int.toNat_of_nonneg h2
    dsimp only [q0, int_ediv_eq]; linarith
  have hq1 : w1 - (m1 : ℤ) = (s : ℤ) * q1 := by
    have := Int.mul_ediv_add_emod w1 s; have h2 := Int.emod_nonneg w1 (by omega : (s : ℤ) ≠ 0)
    have h3 : (m1 : ℤ) = w1 % (s : ℤ) := Int.toNat_of_nonneg h2
    dsimp only [q1, int_ediv_eq]; linarith
  have hq2 : w2 - (m2 : ℤ) = (s : ℤ) * q2 := by
    have := Int.mul_ediv_add_emod w2 s; have h2 := Int.emod_nonneg w2 (by omega : (s : ℤ) ≠ 0)
    have h3 : (m2 : ℤ) = w2 % (s : ℤ) := Int.toNat_of_nonneg h2
    dsimp only [q2, int_ediv_eq]; linarith
  have hq3 : w3 - (m3 : ℤ) = (s : ℤ) * q3 := by
    have := Int.mul_ediv_add_emod w3 s; have h2 := Int.emod_nonneg w3 (by omega : (s : ℤ) ≠ 0)
    have h3 : (m3 : ℤ) = w3 % (s : ℤ) := Int.toNat_of_nonneg h2
    dsimp only [q3, int_ediv_eq]; linarith
  let zw : Fin 4 → ℤ := ![q0, -q0 + q1, -q1 + q2 + q3, -q2 + q3]
  refine ⟨hmem, fun i => (zw i : ℝ), ⟨zw, fun _ => rfl, ?_⟩, ?_⟩
  · rw [Fin.sum_univ_four]; exact ⟨q3, by simp [zw]; ring⟩
  · funext i
    fin_cases i <;>
      simp only [fin4_mk_eq.1, fin4_mk_eq.2.1, fin4_mk_eq.2.2.1, fin4_mk_eq.2.2.2,
        Pi.sub_apply, Pi.smul_apply, smul_eq_mul, vec4ZToReal, d4CosetBase, zw,
        hd0, hd1, hd2, hd3, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    · have : v.x0 - (m0 : ℤ) = (s : ℤ) * q0 := by linarith [hrec.1]
      have hc : ((v.x0 - (m0 : ℤ) : ℤ) : ℝ) = (((s : ℤ) * q0 : ℤ) : ℝ) := by exact_mod_cast this
      push_cast at hc ⊢; linarith
    · have : v.x1 - (-(m0 : ℤ) + (m1 : ℤ)) = (s : ℤ) * (-q0 + q1) := by linarith [hrec.2.1]
      have hc : ((v.x1 - (-(m0 : ℤ) + (m1 : ℤ)) : ℤ) : ℝ) =
          (((s : ℤ) * (-q0 + q1) : ℤ) : ℝ) := by exact_mod_cast this
      push_cast at hc ⊢; linarith
    · have : v.x2 - (-(m1 : ℤ) + (m2 : ℤ) + (m3 : ℤ)) = (s : ℤ) * (-q1 + q2 + q3) := by
        linarith [hrec.2.2.1]
      have hc : ((v.x2 - (-(m1 : ℤ) + (m2 : ℤ) + (m3 : ℤ)) : ℤ) : ℝ) =
          (((s : ℤ) * (-q1 + q2 + q3) : ℤ) : ℝ) := by exact_mod_cast this
      push_cast at hc ⊢; linarith
    · have : v.x3 - (-(m2 : ℤ) + (m3 : ℤ)) = (s : ℤ) * (-q2 + q3) := by linarith [hrec.2.2.2]
      have hc : ((v.x3 - (-(m2 : ℤ) + (m3 : ℤ)) : ℤ) : ℝ) =
          (((s : ℤ) * (-q2 + q3) : ℤ) : ℝ) := by exact_mod_cast this
      push_cast at hc ⊢; linarith

private def d4WallRoot : Fin 5 → Vec 4
  | 0 => ![1, -1, 0, 0]
  | 1 => ![0, 1, -1, 0]
  | 2 => ![0, 0, 1, -1]
  | 3 => ![0, 0, 1, 1]
  | 4 => ![1, 1, 0, 0]

private def d4WallK : Fin 5 → ℤ
  | 4 => 1
  | _ => 0

private def d4WallSgn : Fin 5 → ℝ
  | 4 => -1
  | _ => 1

private def d4WallNormal (k : Fin 5) : Vec 4 := d4WallSgn k • d4WallRoot k
private def d4WallOffset (k : Fin 5) : ℝ := d4WallSgn k * (d4WallK k : ℝ)

private lemma d4_nearest_of_voronoi (s : ℕ) (hs : 1 ≤ s) (k : Fin (s ^ 4)) (r t : Vec 4)
    (hr : r ∈ d4Coset s k)
    (hvor : ∀ i j : Fin 4, i ≠ j → |t i - r i| + |t j - r j| ≤ (s : ℝ)) :
    ∀ v ∈ d4Coset s k, vdistSq r t ≤ vdistSq v t := by
  intro v hv
  rcases hr with ⟨_, wr, hwr, hdiff_r⟩
  rcases hv with ⟨_, wv, hwv, hdiff_v⟩
  let w : Vec 4 := wv - wr
  have hw : IsDn w := D4Lattice.sub_mem hwv hwr
  have hvr : v - r = (s : ℝ) • w := by
    funext i
    have h1 := congrFun hdiff_r i
    have h2 := congrFun hdiff_v i
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, w] at h1 h2 ⊢
    linarith
  have hspos : (0 : ℝ) < (s : ℝ) := Nat.cast_pos.mpr (by omega)
  let y : Vec 4 := ((s : ℝ)⁻¹) • (t - r)
  have hy : ∀ i j : Fin 4, i ≠ j → |y i| + |y j| ≤ 1 := by
    intro i j hij
    simp only [y, Pi.smul_apply, smul_eq_mul, Pi.sub_apply, abs_mul, abs_inv, abs_of_pos hspos]
    have h := hvor i j hij
    rw [← mul_add, inv_mul_le_iff₀ hspos, mul_one]
    exact h
  have hV := (voronoi_D_lattice (by decide) y).mp hy w hw
  have hv_eq : v - t = (s : ℝ) • w - (t - r) := by
    funext i
    have h1 := congrFun hvr i
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at h1 ⊢
    linarith
  rw [vdistSq_comm r t]; simp only [vdistSq]
  rw [hv_eq, vnormSq_sub ((s : ℝ) • w) (t - r), vnormSq_smul, vdot_smul_left]
  have hy_dot : vdot w (t - r) = (s : ℝ) * vdot y w := by
    rw [vdot_comm, show t - r = (s : ℝ) • y by
      funext i; simp only [y, Pi.smul_apply, smul_eq_mul]; field_simp [hspos.ne'],
      vdot_smul_left]
  rw [hy_dot]
  have hs2 : 0 ≤ (s : ℝ) ^ 2 := sq_nonneg _
  nlinarith

private lemma d4_alcove_global_cert_helper (s : ℕ) (hs : 1 ≤ s)
    (xs : List WeylBISECert.Vec4Z) (hlen : xs.length = s ^ 4)
    (hidx_ok : WeylBISECert.checkIndexed
      (fun idx v => v.isD4 && decide (v.d4CosetIdx s = idx) && v.inD4AlcoveBounds s) 0 xs = true)
    (origXs : List WeylBISECert.Vec4Z) (horig_len : origXs.length = s ^ 4)
    (horig_ok : WeylBISECert.checkIndexed
      (fun idx v => v.isD4 && decide (v.d4CosetIdx s = idx) && v.inD4Voronoi s) 0 origXs = true) :
    let RAlc : Fin (s ^ 4) → Vec 4 := fun k =>
      vec4ZToReal (xs[k.val]'(by rw [hlen]; exact k.isLt))
    IsFD (d4Coset s) RAlc ∧
    (∃ F : Vec 4 → ℝ, IsCosetEnergy (d4Coset s) F ∧
      F 0 = ((WeylBISECert.sumInt WeylBISECert.Vec4Z.normSq origXs : ℤ) : ℝ) / ((s ^ 4 : ℕ) : ℝ) ∧
      (∀ t : Vec 4, fdVar RAlc ≤ F t)) ∧
    (∀ R : Fin (s ^ 4) → Vec 4, IsFD (d4Coset s) R → fdVar RAlc ≤ fdVar R) := by
  intro RAlc
  have : Nonempty (Fin (s ^ 4)) := ⟨⟨0, by positivity⟩⟩
  have hpart := d4Coset_partition s hs
  rcases d4_cosetEnergy_exists s hs with ⟨F, hF⟩
  have hRAlc_FD : IsFD (d4Coset s) RAlc := by
    intro k
    have hk := WeylBISECert.checkIndexed_getElem _ 0 xs hidx_ok k.val (by rw [hlen]; exact k.isLt)
    simp only [zero_add, Bool.and_eq_true, decide_eq_true_eq] at hk
    exact d4_vec4Z_in_coset s hs k _ hk.1.1 hk.1.2
  have hnear : IsNearestOn (d4Coset s) RAlc (openAlcove d4WallNormal d4WallOffset) := by
    intro t ht k v hv
    have hk := WeylBISECert.checkIndexed_getElem _ 0 xs hidx_ok k.val (by rw [hlen]; exact k.isLt)
    simp only [zero_add, Bool.and_eq_true, decide_eq_true_eq] at hk
    have hbounds := hk.2
    have ht0 := ht 0; have ht1 := ht 1; have ht2 := ht 2; have ht3 := ht 3; have ht4 := ht 4
    simp only [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four,
      Pi.smul_apply, smul_eq_mul, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val,
      Int.cast_zero, Int.cast_one] at ht0 ht1 ht2 ht3 ht4
    have hpair_ok : ∀ (a b : ℤ) (ta tb : ℝ),
        WeylBISECert.pairInAlcove s a b = true →
        0 ≤ ta - tb → ta - tb ≤ 1 → 0 ≤ ta + tb → ta + tb ≤ 1 →
        |ta - (a : ℝ)| + |tb - (b : ℝ)| ≤ (s : ℝ) := by
      intro a b ta tb hp h1 h2 h3 h4
      simp only [WeylBISECert.pairInAlcove, Bool.and_eq_true, decide_eq_true_eq] at hp
      have ha1 : (1 : ℝ) - (s : ℝ) ≤ (a : ℝ) - (b : ℝ) := by exact_mod_cast hp.1.1.1
      have ha2 : (a : ℝ) - (b : ℝ) ≤ (s : ℝ) := by exact_mod_cast hp.1.1.2
      have ha3 : (1 : ℝ) - (s : ℝ) ≤ (a : ℝ) + (b : ℝ) := by exact_mod_cast hp.1.2
      have ha4 : (a : ℝ) + (b : ℝ) ≤ (s : ℝ) := by exact_mod_cast hp.2
      rcases abs_cases (ta - (a : ℝ)) with ⟨hA, _⟩ | ⟨hA, _⟩ <;>
        rcases abs_cases (tb - (b : ℝ)) with ⟨hB, _⟩ | ⟨hB, _⟩ <;> linarith
    simp only [WeylBISECert.Vec4Z.inD4AlcoveBounds, Bool.and_eq_true] at hbounds
    refine d4_nearest_of_voronoi s hs k (RAlc k) t (hRAlc_FD k) ?_ v hv
    intro i j hij
    have hsym : ∀ a b : Fin 4,
        |t a - RAlc k a| + |t b - RAlc k b| ≤ (s : ℝ) →
        |t b - RAlc k b| + |t a - RAlc k a| ≤ (s : ℝ) := fun _ _ h => by linarith
    fin_cases i <;> fin_cases j <;> simp at hij <;>
      simp only [fin4_mk_eq.1, fin4_mk_eq.2.1, fin4_mk_eq.2.2.1, fin4_mk_eq.2.2.2,
        RAlc, vec4ZToReal, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    · exact hpair_ok _ _ _ _ hbounds.1.1.1.1.1 (by linarith) (by linarith) (by linarith) (by linarith)
    · exact hpair_ok _ _ _ _ hbounds.1.1.1.1.2 (by linarith) (by linarith) (by linarith) (by linarith)
    · exact hpair_ok _ _ _ _ hbounds.1.1.1.2 (by linarith) (by linarith) (by linarith) (by linarith)
    · exact hsym 0 1 (hpair_ok _ _ _ _ hbounds.1.1.1.1.1 (by linarith) (by linarith) (by linarith) (by linarith))
    · exact hpair_ok _ _ _ _ hbounds.1.1.2 (by linarith) (by linarith) (by linarith) (by linarith)
    · exact hpair_ok _ _ _ _ hbounds.1.2 (by linarith) (by linarith) (by linarith) (by linarith)
    · exact hsym 0 2 (hpair_ok _ _ _ _ hbounds.1.1.1.1.2 (by linarith) (by linarith) (by linarith) (by linarith))
    · exact hsym 1 2 (hpair_ok _ _ _ _ hbounds.1.1.2 (by linarith) (by linarith) (by linarith) (by linarith))
    · exact hpair_ok _ _ _ _ hbounds.2 (by linarith) (by linarith) (by linarith) (by linarith)
    · exact hsym 0 3 (hpair_ok _ _ _ _ hbounds.1.1.1.2 (by linarith) (by linarith) (by linarith) (by linarith))
    · exact hsym 1 3 (hpair_ok _ _ _ _ hbounds.1.2 (by linarith) (by linarith) (by linarith) (by linarith))
    · exact hsym 2 3 (hpair_ok _ _ _ _ hbounds.2 (by linarith) (by linarith) (by linarith) (by linarith))
  have hroot_mem : ∀ k : Fin 5, d4WallRoot k ∈ D4Lattice.mem := by
    intro k; rw [mem_D4Lattice]; fin_cases k
    · exact ⟨![1, -1, 0, 0], fun i => by fin_cases i <;> rfl, ⟨0, by decide⟩⟩
    · exact ⟨![0, 1, -1, 0], fun i => by fin_cases i <;> rfl, ⟨0, by decide⟩⟩
    · exact ⟨![0, 0, 1, -1], fun i => by fin_cases i <;> rfl, ⟨0, by decide⟩⟩
    · exact ⟨![0, 0, 1, 1], fun i => by fin_cases i <;> rfl, ⟨1, by decide⟩⟩
    · exact ⟨![1, 1, 0, 0], fun i => by fin_cases i <;> rfl, ⟨1, by decide⟩⟩
  have hroot_n2 : ∀ k : Fin 5, vnormSq (d4WallRoot k) = 2 := by
    intro k; fin_cases k <;> simp [d4WallRoot, vnormSq, Fin.sum_univ_four] <;> norm_num
  have hp0 : ∀ k : Fin 5, d4WallOffset k < vdot (![(2 / 5 : ℝ), 1 / 4, 3 / 25, 3 / 100]) (d4WallNormal k) := by
    intro k; fin_cases k <;>
      simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four] <;>
      norm_num
  have hopen_ne : (openAlcove d4WallNormal d4WallOffset).Nonempty := ⟨![2 / 5, 1 / 4, 3 / 25, 3 / 100], hp0⟩
  have hn_pos : ∀ k : Fin 5, 0 < vnormSq (d4WallNormal k) := by
    intro k; unfold d4WallNormal; rw [vnormSq_smul, hroot_n2 k]
    fin_cases k <;> simp [d4WallSgn]
  have hrefl_same : ∀ k : Fin 5, ∀ x : Vec 4,
      reflectWall (d4WallNormal k) (d4WallOffset k) x =
        reflectWall (d4WallRoot k) (d4WallK k : ℝ) x := by
    intro k x
    unfold reflectWall d4WallNormal d4WallOffset
    rw [vdot_smul_right, vnormSq_smul]
    have hs2 : (d4WallSgn k) ^ 2 = 1 := by fin_cases k <;> simp [d4WallSgn]
    rw [hs2, one_mul]
    funext i; simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    fin_cases k <;> simp [d4WallSgn]
    ring
  have hwalls : ∀ k : Fin 5, ∃ t₀ : Vec 4, ∃ ε : ℝ,
      vdot t₀ (d4WallNormal k) = d4WallOffset k ∧ 0 < ε ∧
      t₀ + ε • d4WallNormal k ∈ openAlcove d4WallNormal d4WallOffset ∧
      F (reflectWall (d4WallNormal k) (d4WallOffset k) (t₀ + ε • d4WallNormal k)) =
        F (t₀ + ε • d4WallNormal k) := by
    intro k
    have hF_inv : ∀ x, F (reflectWall (d4WallNormal k) (d4WallOffset k) x) = F x := by
      intro x; rw [hrefl_same k x]
      exact (affine_root_reflection_preserves_cosetEnergy D4Lattice s (d4Coset s) F hpart hF
        (d4WallRoot k) (hroot_mem k) (hroot_n2 k) (d4WallK k)).2.2 x
    fin_cases k
    · refine ⟨![3 / 10, 3 / 10, 1 / 10, 0], 1 / 20, ?_, by norm_num, ?_, hF_inv _⟩
      · simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four]
      · intro j; fin_cases j <;>
          simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four] <;>
          norm_num
    · refine ⟨![2 / 5, 1 / 5, 1 / 5, 0], 1 / 20, ?_, by norm_num, ?_, hF_inv _⟩
      · simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four]
      · intro j; fin_cases j <;>
          simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four] <;>
          norm_num
    · refine ⟨![2 / 5, 1 / 4, 1 / 10, 1 / 10], 1 / 40, ?_, by norm_num, ?_, hF_inv _⟩
      · simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four]
      · intro j; fin_cases j <;>
          simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four] <;>
          norm_num
    · refine ⟨![2 / 5, 1 / 4, 1 / 10, -(1 / 10)], 1 / 40, ?_, by norm_num, ?_, hF_inv _⟩
      · simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four]
      · intro j; fin_cases j <;>
          simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four] <;>
          norm_num
    · refine ⟨![3 / 5, 2 / 5, 1 / 5, 0], 1 / 20, ?_, by norm_num, ?_, hF_inv _⟩
      · simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four]
        norm_num
      · intro j; fin_cases j <;>
          simp [d4WallNormal, d4WallOffset, d4WallRoot, d4WallSgn, d4WallK, vdot, Fin.sum_univ_four] <;>
          norm_num
  have hfund : ∀ t : Vec 4, ∃ t' ∈ closedAlcove d4WallNormal d4WallOffset, F t = F t' :=
    orbit_covers_alcove D4Lattice s 1 one_pos (d4Coset s) F hpart hF autL_D4_finite
      (fun v hv => by rcases hv with ⟨z, hz, _⟩; exact ⟨z, fun i => by simp [hz i]⟩)
      d4WallRoot d4WallK d4WallSgn hroot_mem hroot_n2
      (fun k => by fin_cases k <;> simp [d4WallSgn])
      ![2 / 5, 1 / 4, 3 / 25, 3 / 100] hp0
  have hglob := affine_weyl_alcove_global_optimality (d4Coset s) F hF
    d4WallNormal d4WallOffset hn_pos hopen_ne RAlc hRAlc_FD hnear hwalls hfund
  -- Compute exact `F 0` from `origXs`
  let ROrig : Fin (s ^ 4) → Vec 4 := fun k =>
    vec4ZToReal (origXs[k.val]'(by rw [horig_len]; exact k.isLt))
  have hROrig_FD : IsFD (d4Coset s) ROrig := by
    intro k
    have hk := WeylBISECert.checkIndexed_getElem _ 0 origXs horig_ok k.val
      (by rw [horig_len]; exact k.isLt)
    simp only [zero_add, Bool.and_eq_true, decide_eq_true_eq] at hk
    exact d4_vec4Z_in_coset s hs k _ hk.1.1 hk.1.2
  have hF0 : F 0 = avgDistSq ROrig 0 := by
    refine cosetEnergy_eq_of_isNearest (d4Coset s) F hF ROrig hROrig_FD 0 ?_
    intro k v hv
    have hk := WeylBISECert.checkIndexed_getElem _ 0 origXs horig_ok k.val
      (by rw [horig_len]; exact k.isLt)
    simp only [zero_add, Bool.and_eq_true, decide_eq_true_eq] at hk
    have hvor := hk.2
    simp only [WeylBISECert.Vec4Z.inD4Voronoi, Bool.and_eq_true, decide_eq_true_eq] at hvor
    have habsI : ∀ x : ℤ, |(0 : ℝ) - (x : ℝ)| = ((WeylBISECert.absI x : ℤ) : ℝ) := by
      intro x; unfold WeylBISECert.absI; split_ifs with h
      · rw [zero_sub, abs_neg, abs_of_neg (by exact_mod_cast h : (x : ℝ) < 0)]; push_cast; rfl
      · rw [zero_sub, abs_neg, abs_of_nonneg (by exact_mod_cast not_lt.mp h : (0 : ℝ) ≤ x)]
    refine d4_nearest_of_voronoi s hs k (ROrig k) 0 (hROrig_FD k) ?_ v hv
    intro i j hij
    fin_cases i <;> fin_cases j <;> simp at hij <;>
      simp only [fin4_mk_eq.1, fin4_mk_eq.2.1, fin4_mk_eq.2.2.1, fin4_mk_eq.2.2.2,
        ROrig, vec4ZToReal, Pi.zero_apply, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val, habsI]
    · exact_mod_cast hvor.1.1.1.1.1
    · exact_mod_cast hvor.1.1.1.1.2
    · exact_mod_cast hvor.1.1.1.2
    · exact_mod_cast (by linarith [hvor.1.1.1.1.1] : _ ≤ (s : ℤ))
    · exact_mod_cast hvor.1.1.2
    · exact_mod_cast hvor.1.2
    · exact_mod_cast (by linarith [hvor.1.1.1.1.2] : _ ≤ (s : ℤ))
    · exact_mod_cast (by linarith [hvor.1.1.2] : _ ≤ (s : ℤ))
    · exact_mod_cast hvor.2
    · exact_mod_cast (by linarith [hvor.1.1.1.2] : _ ≤ (s : ℤ))
    · exact_mod_cast (by linarith [hvor.1.2] : _ ≤ (s : ℤ))
    · exact_mod_cast (by linarith [hvor.2] : _ ≤ (s : ℤ))
  have havg0 : avgDistSq ROrig 0 =
      ((WeylBISECert.sumInt WeylBISECert.Vec4Z.normSq origXs : ℤ) : ℝ) / ((s ^ 4 : ℕ) : ℝ) := by
    unfold avgDistSq
    rw [Fintype.card_fin]
    congr 1
    have hterm : ∀ k : Fin (s ^ 4),
        vdistSq (ROrig k) 0 =
          ((WeylBISECert.Vec4Z.normSq (origXs[k.val]'(by rw [horig_len]; exact k.isLt)) : ℤ) : ℝ) := by
      intro k
      simp only [ROrig, vdistSq_zero, vnormSq, vec4ZToReal, Fin.sum_univ_four,
        WeylBISECert.Vec4Z.normSq, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      push_cast; ring
    simp_rw [hterm]
    exact fin_sum_cast_eq WeylBISECert.Vec4Z.normSq origXs horig_len
  rw [havg0] at hF0
  exact ⟨hRAlc_FD, ⟨F, hF, hF0, hglob.2.2.2.1⟩, hglob.2.2.2.2⟩

private lemma fdVar_of_vec4Z_list {M : ℕ} [NeZero M] (xs : List WeylBISECert.Vec4Z)
    (hlen : xs.length = M) :
    let R : Fin M → Vec 4 := fun k => vec4ZToReal (xs[k.val]'(by rw [hlen]; exact k.isLt))
    fdVar R =
      ((WeylBISECert.sumInt WeylBISECert.Vec4Z.normSq xs : ℤ) : ℝ) / (M : ℝ) -
        ((((WeylBISECert.sumInt WeylBISECert.Vec4Z.x0 xs : ℤ) : ℝ) ^ 2 +
          ((WeylBISECert.sumInt WeylBISECert.Vec4Z.x1 xs : ℤ) : ℝ) ^ 2 +
          ((WeylBISECert.sumInt WeylBISECert.Vec4Z.x2 xs : ℤ) : ℝ) ^ 2 +
          ((WeylBISECert.sumInt WeylBISECert.Vec4Z.x3 xs : ℤ) : ℝ) ^ 2) / ((M : ℝ) ^ 2)) := by
  intro R
  have : Nonempty (Fin M) := ⟨⟨0, NeZero.pos M⟩⟩
  have hpar := (fdVar_paraboloid_identity R 0).1
  have havg : avgDistSq R 0 =
      ((WeylBISECert.sumInt WeylBISECert.Vec4Z.normSq xs : ℤ) : ℝ) / (M : ℝ) := by
    unfold avgDistSq; rw [Fintype.card_fin]; congr 1
    have hterm : ∀ k : Fin M,
        vdistSq (R k) 0 =
          ((WeylBISECert.Vec4Z.normSq (xs[k.val]'(by rw [hlen]; exact k.isLt)) : ℤ) : ℝ) := by
      intro k
      simp only [R, vdistSq_zero, vnormSq, vec4ZToReal, Fin.sum_univ_four,
        WeylBISECert.Vec4Z.normSq, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      push_cast; ring
    simp_rw [hterm]
    exact fin_sum_cast_eq WeylBISECert.Vec4Z.normSq xs hlen
  have hmu : vnormSq (0 - fdCentroid R) =
      (((WeylBISECert.sumInt WeylBISECert.Vec4Z.x0 xs : ℤ) : ℝ) ^ 2 +
        ((WeylBISECert.sumInt WeylBISECert.Vec4Z.x1 xs : ℤ) : ℝ) ^ 2 +
        ((WeylBISECert.sumInt WeylBISECert.Vec4Z.x2 xs : ℤ) : ℝ) ^ 2 +
        ((WeylBISECert.sumInt WeylBISECert.Vec4Z.x3 xs : ℤ) : ℝ) ^ 2) / ((M : ℝ) ^ 2) := by
    simp only [vnormSq, Pi.sub_apply, Pi.zero_apply, zero_sub, neg_sq, fdCentroid,
      Fintype.card_fin, Fin.sum_univ_four]
    have h0 := fin_sum_cast_eq WeylBISECert.Vec4Z.x0 xs hlen
    have h1 := fin_sum_cast_eq WeylBISECert.Vec4Z.x1 xs hlen
    have h2 := fin_sum_cast_eq WeylBISECert.Vec4Z.x2 xs hlen
    have h3 := fin_sum_cast_eq WeylBISECert.Vec4Z.x3 xs hlen
    simp only [R, vec4ZToReal, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    rw [h0, h1, h2, h3]
    ring
  linarith

theorem d4_s2_global_optimality_cert :
    IsLatticeCosetPartition D4Lattice 2 (d4Coset 2) ∧
    IsFD (d4Coset 2) d4s2AlcoveFD ∧
    fdVar d4s2AlcoveFD = 53 / 32 ∧
    (53 / 32 : ℝ) < 9 / 4 ∧
    (∃ F : Vec 4 → ℝ, IsCosetEnergy (d4Coset 2) F ∧ F 0 = 9 / 4 ∧ ∀ t : Vec 4, 53 / 32 ≤ F t) ∧
    (∀ R : Fin 16 → Vec 4, IsFD (d4Coset 2) R → 53 / 32 ≤ fdVar R) := by
  have hpart := d4Coset_partition 2 (by decide)
  have hcert := d4_alcove_global_cert_helper 2 (by decide)
    WeylBISECert.d4s2AlcoveList WeylBISECert.d4s2AlcoveList_len WeylBISECert.d4s2Alcove_indexed_ok
    WeylBISECert.d4s2OrigList WeylBISECert.d4s2OrigList_len WeylBISECert.d4s2Orig_indexed_ok
  have hvar : fdVar d4s2AlcoveFD = 53 / 32 := by
    have hv := fdVar_of_vec4Z_list WeylBISECert.d4s2AlcoveList WeylBISECert.d4s2AlcoveList_len
    rcases WeylBISECert.d4s2Alcove_sums with ⟨hn2, hx0, hx1, hx2, hx3⟩
    change fdVar d4s2AlcoveFD = _ at hv
    rw [hv, hn2, hx0, hx1, hx2, hx3]
    norm_num
  rcases hcert with ⟨hFD, ⟨F, hF, hF0, hFmin⟩, hglob⟩
  rw [WeylBISECert.d4s2Orig_sumNormSq] at hF0
  have hF0' : F 0 = 9 / 4 := by rw [hF0]; norm_num
  refine ⟨hpart, hFD, hvar, by norm_num, ⟨F, hF, hF0', ?_⟩, ?_⟩
  · intro t; rw [← hvar]; exact hFmin t
  · intro R hR; rw [← hvar]; exact hglob R hR

theorem d4_s4_global_optimality_cert :
    IsLatticeCosetPartition D4Lattice 4 (d4Coset 4) ∧
    IsFD (d4Coset 4) d4s4AlcoveFD ∧
    fdVar d4s4AlcoveFD = 3521 / 512 ∧
    (3521 / 512 : ℝ) < 117 / 16 ∧
    (∃ F : Vec 4 → ℝ, IsCosetEnergy (d4Coset 4) F ∧ F 0 = 117 / 16 ∧ ∀ t : Vec 4, 3521 / 512 ≤ F t) ∧
    (∀ R : Fin 256 → Vec 4, IsFD (d4Coset 4) R → 3521 / 512 ≤ fdVar R) := by
  have hpart := d4Coset_partition 4 (by decide)
  have hcert := d4_alcove_global_cert_helper 4 (by decide)
    WeylBISECert.d4s4AlcoveList WeylBISECert.d4s4AlcoveList_len WeylBISECert.d4s4Alcove_indexed_ok
    WeylBISECert.d4s4OrigList WeylBISECert.d4s4OrigList_len WeylBISECert.d4s4Orig_indexed_ok
  have hvar : fdVar d4s4AlcoveFD = 3521 / 512 := by
    have hv := fdVar_of_vec4Z_list WeylBISECert.d4s4AlcoveList WeylBISECert.d4s4AlcoveList_len
    rcases WeylBISECert.d4s4Alcove_sums with ⟨hn2, hx0, hx1, hx2, hx3⟩
    change fdVar d4s4AlcoveFD = _ at hv
    rw [hv, hn2, hx0, hx1, hx2, hx3]
    norm_num
  rcases hcert with ⟨hFD, ⟨F, hF, hF0, hFmin⟩, hglob⟩
  rw [WeylBISECert.d4s4Orig_sumNormSq] at hF0
  have hF0' : F 0 = 117 / 16 := by rw [hF0]; norm_num
  refine ⟨hpart, hFD, hvar, by norm_num, ⟨F, hF, hF0', ?_⟩, ?_⟩
  · intro t; rw [← hvar]; exact hFmin t
  · intro R hR; rw [← hvar]; exact hglob R hR

/-! ### Private `E_8` Coset Partition & `2E_8 ⊂ E_8` Global Optimality -/

private lemma e8Basis_equiv (w : Fin 8 → ℤ)
    (hpar : ∀ i : Fin 8, (w i).emod 2 = (w 0).emod 2)
    (hsum4 : (∑ i : Fin 8, w i).emod 4 = 0)
    (z0 z1 z2 z3 z4 z5 z6 z7 : ℤ)
    (hz7 : z7 = w 7)
    (hz6 : z6 = (w 6 - w 7).ediv 2)
    (hz5 : z5 = (w 5 - w 7).ediv 2 + z6)
    (hz4 : z4 = (w 4 - w 7).ediv 2 + z5)
    (hz3 : z3 = (w 3 - w 7).ediv 2 + z4)
    (hz2 : z2 = (w 2 - w 7).ediv 2 + z3)
    (hz1 : z1 = (w 1 - w 7).ediv 2 + z2)
    (hz0 : z0 = ((w 0 - w 7).ediv 2 + z1).ediv 2) :
    w 0 = 4 * z0 - 2 * z1 + z7 ∧
    w 1 = 2 * z1 - 2 * z2 + z7 ∧
    w 2 = 2 * z2 - 2 * z3 + z7 ∧
    w 3 = 2 * z3 - 2 * z4 + z7 ∧
    w 4 = 2 * z4 - 2 * z5 + z7 ∧
    w 5 = 2 * z5 - 2 * z6 + z7 ∧
    w 6 = 2 * z6 + z7 ∧
    w 7 = z7 := by
  have hsum : ∑ i : Fin 8, w i = w 0 + w 1 + w 2 + w 3 + w 4 + w 5 + w 6 + w 7 :=
    Fin.sum_univ_eight w
  rw [hsum] at hsum4
  have h1 := hpar 1; have h2 := hpar 2; have h3 := hpar 3
  have h4 := hpar 4; have h5 := hpar 5; have h6 := hpar 6; have h7 := hpar 7
  simp only [int_emod_eq] at h1 h2 h3 h4 h5 h6 h7 hsum4
  have hd0 : w 0 - w 7 = 2 * ((w 0 - w 7).ediv 2) := by simp only [int_ediv_eq]; omega
  have hd1 : w 1 - w 7 = 2 * ((w 1 - w 7).ediv 2) := by simp only [int_ediv_eq]; omega
  have hd2 : w 2 - w 7 = 2 * ((w 2 - w 7).ediv 2) := by simp only [int_ediv_eq]; omega
  have hd3 : w 3 - w 7 = 2 * ((w 3 - w 7).ediv 2) := by simp only [int_ediv_eq]; omega
  have hd4 : w 4 - w 7 = 2 * ((w 4 - w 7).ediv 2) := by simp only [int_ediv_eq]; omega
  have hd5 : w 5 - w 7 = 2 * ((w 5 - w 7).ediv 2) := by simp only [int_ediv_eq]; omega
  have hd6 : w 6 - w 7 = 2 * ((w 6 - w 7).ediv 2) := by simp only [int_ediv_eq]; omega
  have hsum_d : 2 * ((w 0 - w 7).ediv 2 + z1) =
      (w 0 + w 1 + w 2 + w 3 + w 4 + w 5 + w 6 + w 7) - 8 * w 7 := by
    linarith [hd0, hd1, hd2, hd3, hd4, hd5, hd6, hz1, hz2, hz3, hz4, hz5, hz6]
  have hz0_eq : (w 0 - w 7).ediv 2 + z1 = 2 * z0 := by
    have h4div : (2 * ((w 0 - w 7).ediv 2 + z1)) % 4 = 0 := by rw [hsum_d]; omega
    rw [hz0]; simp only [int_ediv_eq] at h4div ⊢; omega
  refine ⟨by linarith only [hd0, hz0_eq, hz7], by linarith only [hd1, hz1, hz7],
    by linarith only [hd2, hz2, hz7], by linarith only [hd3, hz3, hz7],
    by linarith only [hd4, hz4, hz7], by linarith only [hd5, hz5, hz7],
    by linarith only [hd6, hz6, hz7], hz7.symm⟩

private lemma int_mod2_toNat_lt (z : ℤ) : (z.emod 2).toNat < 2 := by
  simp only [int_emod_eq]; omega

private lemma int_sub_mod2_toNat (z : ℤ) :
    z - ((z.emod 2).toNat : ℤ) = 2 * z.ediv 2 := by
  simp only [int_ediv_eq, int_emod_eq]; omega

private lemma bits8_extract (b0 b1 b2 b3 b4 b5 b6 b7 : ℕ)
    (h0 : b0 < 2) (h1 : b1 < 2) (h2 : b2 < 2) (h3 : b3 < 2)
    (h4 : b4 < 2) (h5 : b5 < 2) (h6 : b6 < 2) (h7 : b7 < 2) :
    let idx := b0 + 2 * b1 + 4 * b2 + 8 * b3 + 16 * b4 + 32 * b5 + 64 * b6 + 128 * b7
    idx < 256 ∧ idx % 2 = b0 ∧ (idx / 2) % 2 = b1 ∧ (idx / 4) % 2 = b2 ∧
    (idx / 8) % 2 = b3 ∧ (idx / 16) % 2 = b4 ∧ (idx / 32) % 2 = b5 ∧
    (idx / 64) % 2 = b6 ∧ (idx / 128) % 2 = b7 := by
  dsimp only
  refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega⟩

private lemma half_sub_eq_two_mul_half (a b c : ℤ) (h : a - b = 2 * c) :
    (a : ℝ) / 2 - (b : ℝ) / 2 = 2 * ((c : ℝ) / 2) := by
  have hc : ((a - b : ℤ) : ℝ) = ((2 * c : ℤ) : ℝ) := by exact_mod_cast h
  push_cast at hc; linarith

private lemma e8_mem_coset2_of_basis (u : Vec 8) (w : Fin 8 → ℤ) (hw : ∀ i, u i = (w i : ℝ) / 2)
    (z0 z1 z2 z3 z4 z5 z6 z7 : ℤ)
    (hrec : w 0 = 4 * z0 - 2 * z1 + z7 ∧ w 1 = 2 * z1 - 2 * z2 + z7 ∧
      w 2 = 2 * z2 - 2 * z3 + z7 ∧ w 3 = 2 * z3 - 2 * z4 + z7 ∧
      w 4 = 2 * z4 - 2 * z5 + z7 ∧ w 5 = 2 * z5 - 2 * z6 + z7 ∧
      w 6 = 2 * z6 + z7 ∧ w 7 = z7)
    (k : Fin 256)
    (hk : k.val = (z0.emod 2).toNat + 2 * (z1.emod 2).toNat + 4 * (z2.emod 2).toNat +
      8 * (z3.emod 2).toNat + 16 * (z4.emod 2).toNat + 32 * (z5.emod 2).toNat +
      64 * (z6.emod 2).toNat + 128 * (z7.emod 2).toNat) :
    ∃ qv : Vec 8, IsE8 qv ∧ u - e8CosetBase2 k = (2 : ℝ) • qv := by
  set b0 := (z0.emod 2).toNat; set b1 := (z1.emod 2).toNat
  set b2 := (z2.emod 2).toNat; set b3 := (z3.emod 2).toNat
  set b4 := (z4.emod 2).toNat; set b5 := (z5.emod 2).toNat
  set b6 := (z6.emod 2).toNat; set b7 := (z7.emod 2).toNat
  have hbits := (bits8_extract b0 b1 b2 b3 b4 b5 b6 b7
    (int_mod2_toNat_lt z0) (int_mod2_toNat_lt z1) (int_mod2_toNat_lt z2) (int_mod2_toNat_lt z3)
    (int_mod2_toNat_lt z4) (int_mod2_toNat_lt z5) (int_mod2_toNat_lt z6) (int_mod2_toNat_lt z7)).2
  rw [← hk] at hbits
  set q0 := z0.ediv 2; set q1 := z1.ediv 2; set q2 := z2.ediv 2; set q3 := z3.ediv 2
  set q4 := z4.ediv 2; set q5 := z5.ediv 2; set q6 := z6.ediv 2; set q7 := z7.ediv 2
  have hq0 : z0 - b0 = 2 * q0 := int_sub_mod2_toNat z0
  have hq1 : z1 - b1 = 2 * q1 := int_sub_mod2_toNat z1
  have hq2 : z2 - b2 = 2 * q2 := int_sub_mod2_toNat z2
  have hq3 : z3 - b3 = 2 * q3 := int_sub_mod2_toNat z3
  have hq4 : z4 - b4 = 2 * q4 := int_sub_mod2_toNat z4
  have hq5 : z5 - b5 = 2 * q5 := int_sub_mod2_toNat z5
  have hq6 : z6 - b6 = 2 * q6 := int_sub_mod2_toNat z6
  have hq7 : z7 - b7 = 2 * q7 := int_sub_mod2_toNat z7
  let qw : Fin 8 → ℤ :=
    ![4 * q0 - 2 * q1 + q7, 2 * q1 - 2 * q2 + q7, 2 * q2 - 2 * q3 + q7,
      2 * q3 - 2 * q4 + q7, 2 * q4 - 2 * q5 + q7, 2 * q5 - 2 * q6 + q7,
      2 * q6 + q7, q7]
  refine ⟨fun i => (qw i : ℝ) / 2, ⟨qw, fun _ => rfl,
    fun i => by
      fin_cases i <;>
        simp [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
          fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
          fin8_mk_eq.2.2.2.2.2.2.2, qw, int_emod_eq] <;> omega, ?_⟩, ?_⟩
  · rw [Fin.sum_univ_eight]
    simp only [qw, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, int_emod_eq]; omega
  · funext i
    fin_cases i <;>
      simp only [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
        fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
        fin8_mk_eq.2.2.2.2.2.2.2,
        Pi.sub_apply, Pi.smul_apply, smul_eq_mul, hw, e8CosetBase2, qw,
        hbits.1, hbits.2.1, hbits.2.2.1, hbits.2.2.2.1, hbits.2.2.2.2.1,
        hbits.2.2.2.2.2.1, hbits.2.2.2.2.2.2.1, hbits.2.2.2.2.2.2.2,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    · exact half_sub_eq_two_mul_half _ _ _ (by linarith [hrec.1, hq0, hq1, hq7])
    · exact half_sub_eq_two_mul_half _ _ _ (by linarith [hrec.2.1, hq1, hq2, hq7])
    · exact half_sub_eq_two_mul_half _ _ _ (by linarith [hrec.2.2.1, hq2, hq3, hq7])
    · exact half_sub_eq_two_mul_half _ _ _ (by linarith [hrec.2.2.2.1, hq3, hq4, hq7])
    · exact half_sub_eq_two_mul_half _ _ _ (by linarith [hrec.2.2.2.2.1, hq4, hq5, hq7])
    · exact half_sub_eq_two_mul_half _ _ _ (by linarith [hrec.2.2.2.2.2.1, hq5, hq6, hq7])
    · exact half_sub_eq_two_mul_half _ _ _ (by linarith [hrec.2.2.2.2.2.2.1, hq6, hq7])
    · exact half_sub_eq_two_mul_half _ _ _ (by linarith [hrec.2.2.2.2.2.2.2, hq7])

private lemma e8Basis_unique (z : Fin 8 → ℤ)
    (w : Fin 8 → ℤ)
    (hw0 : w 0 = 4 * z 0 - 2 * z 1 + z 7)
    (hw1 : w 1 = 2 * z 1 - 2 * z 2 + z 7)
    (hw2 : w 2 = 2 * z 2 - 2 * z 3 + z 7)
    (hw3 : w 3 = 2 * z 3 - 2 * z 4 + z 7)
    (hw4 : w 4 = 2 * z 4 - 2 * z 5 + z 7)
    (hw5 : w 5 = 2 * z 5 - 2 * z 6 + z 7)
    (hw6 : w 6 = 2 * z 6 + z 7)
    (hw7 : w 7 = z 7) :
    z 7 = w 7 ∧
    z 6 = (w 6 - w 7).ediv 2 ∧
    z 5 = (w 5 - w 7).ediv 2 + z 6 ∧
    z 4 = (w 4 - w 7).ediv 2 + z 5 ∧
    z 3 = (w 3 - w 7).ediv 2 + z 4 ∧
    z 2 = (w 2 - w 7).ediv 2 + z 3 ∧
    z 1 = (w 1 - w 7).ediv 2 + z 2 ∧
    z 0 = ((w 0 - w 7).ediv 2 + z 1).ediv 2 := by
  simp only [int_ediv_eq]
  omega

private lemma bit_eq_of_sub_eq_two_mul (a b : ℕ) (ha : a < 2) (hb : b < 2) (w : ℤ)
    (h : (b : ℤ) - (a : ℤ) = 2 * w) : a = b ∧ w = 0 := by
  constructor <;> omega

private lemma bit_eq_of_two_sub_eq_two_mul_even (a b : ℕ) (ha : a < 2) (hb : b < 2) (w : ℤ)
    (hw : w % 2 = 0) (h : 2 * (b : ℤ) - 2 * (a : ℤ) = 2 * w) : a = b ∧ w = 0 := by
  constructor <;> omega

private lemma bit_eq_of_four_sub_eq_two_mul_mod4 (a b : ℕ) (ha : a < 2) (hb : b < 2) (w : ℤ)
    (hw : w % 4 = 0) (h : 4 * (b : ℤ) - 4 * (a : ℤ) = 2 * w) : a = b := by
  omega

private lemma nat_eq_of_bits8 (c₁ c₂ : ℕ) (hc1 : c₁ < 256) (hc2 : c₂ < 256)
    (h0 : c₁ % 2 = c₂ % 2) (h1 : c₁ / 2 % 2 = c₂ / 2 % 2)
    (h2 : c₁ / 4 % 2 = c₂ / 4 % 2) (h3 : c₁ / 8 % 2 = c₂ / 8 % 2)
    (h4 : c₁ / 16 % 2 = c₂ / 16 % 2) (h5 : c₁ / 32 % 2 = c₂ / 32 % 2)
    (h6 : c₁ / 64 % 2 = c₂ / 64 % 2) (h7 : c₁ / 128 % 2 = c₂ / 128 % 2) : c₁ = c₂ := by
  have hrec : ∀ c : ℕ, c < 256 →
      c = c % 2 + 2 * (c / 2 % 2) + 4 * (c / 4 % 2) + 8 * (c / 8 % 2) +
          16 * (c / 16 % 2) + 32 * (c / 32 % 2) + 64 * (c / 64 % 2) + 128 * (c / 128 % 2) := by
    intro c hc; omega
  rw [hrec c₁ hc1, hrec c₂ hc2, h0, h1, h2, h3, h4, h5, h6, h7]

private lemma e8Coset2_inj_arith (c₁ c₂ : ℕ) (hc1 : c₁ < 256) (hc2 : c₂ < 256)
    (w0 w1 w2 w3 w4 w5 w6 w7 : ℤ)
    (hz0 : (4 * ((c₂ % 2 : ℕ) : ℤ) - 2 * ((c₂ / 2 % 2 : ℕ) : ℤ) + ((c₂ / 128 % 2 : ℕ) : ℤ)) -
      (4 * ((c₁ % 2 : ℕ) : ℤ) - 2 * ((c₁ / 2 % 2 : ℕ) : ℤ) + ((c₁ / 128 % 2 : ℕ) : ℤ)) = 2 * w0)
    (hz1 : (2 * ((c₂ / 2 % 2 : ℕ) : ℤ) - 2 * ((c₂ / 4 % 2 : ℕ) : ℤ) + ((c₂ / 128 % 2 : ℕ) : ℤ)) -
      (2 * ((c₁ / 2 % 2 : ℕ) : ℤ) - 2 * ((c₁ / 4 % 2 : ℕ) : ℤ) + ((c₁ / 128 % 2 : ℕ) : ℤ)) = 2 * w1)
    (hz2 : (2 * ((c₂ / 4 % 2 : ℕ) : ℤ) - 2 * ((c₂ / 8 % 2 : ℕ) : ℤ) + ((c₂ / 128 % 2 : ℕ) : ℤ)) -
      (2 * ((c₁ / 4 % 2 : ℕ) : ℤ) - 2 * ((c₁ / 8 % 2 : ℕ) : ℤ) + ((c₁ / 128 % 2 : ℕ) : ℤ)) = 2 * w2)
    (hz3 : (2 * ((c₂ / 8 % 2 : ℕ) : ℤ) - 2 * ((c₂ / 16 % 2 : ℕ) : ℤ) + ((c₂ / 128 % 2 : ℕ) : ℤ)) -
      (2 * ((c₁ / 8 % 2 : ℕ) : ℤ) - 2 * ((c₁ / 16 % 2 : ℕ) : ℤ) + ((c₁ / 128 % 2 : ℕ) : ℤ)) = 2 * w3)
    (hz4 : (2 * ((c₂ / 16 % 2 : ℕ) : ℤ) - 2 * ((c₂ / 32 % 2 : ℕ) : ℤ) + ((c₂ / 128 % 2 : ℕ) : ℤ)) -
      (2 * ((c₁ / 16 % 2 : ℕ) : ℤ) - 2 * ((c₁ / 32 % 2 : ℕ) : ℤ) + ((c₁ / 128 % 2 : ℕ) : ℤ)) = 2 * w4)
    (hz5 : (2 * ((c₂ / 32 % 2 : ℕ) : ℤ) - 2 * ((c₂ / 64 % 2 : ℕ) : ℤ) + ((c₂ / 128 % 2 : ℕ) : ℤ)) -
      (2 * ((c₁ / 32 % 2 : ℕ) : ℤ) - 2 * ((c₁ / 64 % 2 : ℕ) : ℤ) + ((c₁ / 128 % 2 : ℕ) : ℤ)) = 2 * w5)
    (hz6 : (2 * ((c₂ / 64 % 2 : ℕ) : ℤ) + ((c₂ / 128 % 2 : ℕ) : ℤ)) -
      (2 * ((c₁ / 64 % 2 : ℕ) : ℤ) + ((c₁ / 128 % 2 : ℕ) : ℤ)) = 2 * w6)
    (hz7 : ((c₂ / 128 % 2 : ℕ) : ℤ) - ((c₁ / 128 % 2 : ℕ) : ℤ) = 2 * w7)
    (hp1 : w1 % 2 = w0 % 2) (hp2 : w2 % 2 = w0 % 2) (hp3 : w3 % 2 = w0 % 2)
    (hp4 : w4 % 2 = w0 % 2) (hp5 : w5 % 2 = w0 % 2) (hp6 : w6 % 2 = w0 % 2) (hp7 : w7 % 2 = w0 % 2)
    (hsum4 : (w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7) % 4 = 0) :
    c₁ = c₂ := by
  obtain ⟨h7, hw7⟩ := bit_eq_of_sub_eq_two_mul (c₁ / 128 % 2) (c₂ / 128 % 2)
    (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) w7 hz7
  have hw0p : w0 % 2 = 0 := by rw [← hp7, hw7]; decide
  obtain ⟨h6, hw6⟩ := bit_eq_of_two_sub_eq_two_mul_even (c₁ / 64 % 2) (c₂ / 64 % 2)
    (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) w6 (by rw [hp6, hw0p])
    (by rw [h7] at hz6; linarith only [hz6])
  obtain ⟨h5, hw5⟩ := bit_eq_of_two_sub_eq_two_mul_even (c₁ / 32 % 2) (c₂ / 32 % 2)
    (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) w5 (by rw [hp5, hw0p])
    (by rw [h6, h7] at hz5; linarith only [hz5])
  obtain ⟨h4, hw4⟩ := bit_eq_of_two_sub_eq_two_mul_even (c₁ / 16 % 2) (c₂ / 16 % 2)
    (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) w4 (by rw [hp4, hw0p])
    (by rw [h5, h7] at hz4; linarith only [hz4])
  obtain ⟨h3, hw3⟩ := bit_eq_of_two_sub_eq_two_mul_even (c₁ / 8 % 2) (c₂ / 8 % 2)
    (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) w3 (by rw [hp3, hw0p])
    (by rw [h4, h7] at hz3; linarith only [hz3])
  obtain ⟨h2, hw2⟩ := bit_eq_of_two_sub_eq_two_mul_even (c₁ / 4 % 2) (c₂ / 4 % 2)
    (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) w2 (by rw [hp2, hw0p])
    (by rw [h3, h7] at hz2; linarith only [hz2])
  obtain ⟨h1, hw1⟩ := bit_eq_of_two_sub_eq_two_mul_even (c₁ / 2 % 2) (c₂ / 2 % 2)
    (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) w1 (by rw [hp1, hw0p])
    (by rw [h2, h7] at hz1; linarith only [hz1])
  have hw0_mod4 : w0 % 4 = 0 := by
    rw [hw1, hw2, hw3, hw4, hw5, hw6, hw7] at hsum4
    simpa using hsum4
  have h0 : c₁ % 2 = c₂ % 2 := bit_eq_of_four_sub_eq_two_mul_mod4 (c₁ % 2) (c₂ % 2)
    (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) w0 hw0_mod4
    (by rw [h1, h7] at hz0; linarith only [hz0])
  exact nat_eq_of_bits8 c₁ c₂ hc1 hc2 h0 h1 h2 h3 h4 h5 h6 h7

private lemma e8Coset2_partition :
    IsLatticeCosetPartition E8Lattice 2 e8Coset2 := by
  have hbase_mem : ∀ k : Fin 256, e8CosetBase2 k ∈ E8Lattice.mem := by
    intro k
    rw [mem_E8Lattice]
    let b0 : ℤ := (k.val % 2 : ℕ)
    let b1 : ℤ := ((k.val / 2) % 2 : ℕ)
    let b2 : ℤ := ((k.val / 4) % 2 : ℕ)
    let b3 : ℤ := ((k.val / 8) % 2 : ℕ)
    let b4 : ℤ := ((k.val / 16) % 2 : ℕ)
    let b5 : ℤ := ((k.val / 32) % 2 : ℕ)
    let b6 : ℤ := ((k.val / 64) % 2 : ℕ)
    let b7 : ℤ := ((k.val / 128) % 2 : ℕ)
    let w : Fin 8 → ℤ :=
      ![4 * b0 - 2 * b1 + b7, 2 * b1 - 2 * b2 + b7, 2 * b2 - 2 * b3 + b7,
        2 * b3 - 2 * b4 + b7, 2 * b4 - 2 * b5 + b7, 2 * b5 - 2 * b6 + b7,
        2 * b6 + b7, b7]
    refine ⟨w, fun i => by
        fin_cases i <;>
          simp [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
            fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
            fin8_mk_eq.2.2.2.2.2.2.2, e8CosetBase2, w, b0, b1, b2, b3, b4, b5, b6, b7],
      fun i => by
        fin_cases i <;>
          simp [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
            fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
            fin8_mk_eq.2.2.2.2.2.2.2, w, int_emod_eq] <;> omega, ?_⟩
    rw [Fin.sum_univ_eight]
    simp only [w, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, int_emod_eq]
    omega
  refine ⟨fun k => ⟨e8CosetBase2 k, hbase_mem k, rfl⟩, ?_, ?_⟩
  · rintro u hu
    rw [mem_E8Lattice] at hu
    rcases hu with ⟨w, hw, hpar, hsum4⟩
    obtain ⟨z7, hz7⟩ : ∃ x : ℤ, x = w 7 := ⟨_, rfl⟩
    obtain ⟨z6, hz6⟩ : ∃ x : ℤ, x = (w 6 - w 7).ediv 2 := ⟨_, rfl⟩
    obtain ⟨z5, hz5⟩ : ∃ x : ℤ, x = (w 5 - w 7).ediv 2 + z6 := ⟨_, rfl⟩
    obtain ⟨z4, hz4⟩ : ∃ x : ℤ, x = (w 4 - w 7).ediv 2 + z5 := ⟨_, rfl⟩
    obtain ⟨z3, hz3⟩ : ∃ x : ℤ, x = (w 3 - w 7).ediv 2 + z4 := ⟨_, rfl⟩
    obtain ⟨z2, hz2⟩ : ∃ x : ℤ, x = (w 2 - w 7).ediv 2 + z3 := ⟨_, rfl⟩
    obtain ⟨z1, hz1⟩ : ∃ x : ℤ, x = (w 1 - w 7).ediv 2 + z2 := ⟨_, rfl⟩
    obtain ⟨z0, hz0⟩ : ∃ x : ℤ, x = ((w 0 - w 7).ediv 2 + z1).ediv 2 := ⟨_, rfl⟩
    have hrec := e8Basis_equiv w hpar hsum4 z0 z1 z2 z3 z4 z5 z6 z7
      hz7 hz6 hz5 hz4 hz3 hz2 hz1 hz0
    let idx := (z0.emod 2).toNat + 2 * (z1.emod 2).toNat + 4 * (z2.emod 2).toNat +
      8 * (z3.emod 2).toNat + 16 * (z4.emod 2).toNat + 32 * (z5.emod 2).toNat +
      64 * (z6.emod 2).toNat + 128 * (z7.emod 2).toNat
    have hidx : idx < 256 := (bits8_extract _ _ _ _ _ _ _ _
      (int_mod2_toNat_lt z0) (int_mod2_toNat_lt z1) (int_mod2_toNat_lt z2) (int_mod2_toNat_lt z3)
      (int_mod2_toNat_lt z4) (int_mod2_toNat_lt z5) (int_mod2_toNat_lt z6) (int_mod2_toNat_lt z7)).1
    refine ⟨⟨idx, hidx⟩, ⟨w, hw, hpar, hsum4⟩,
      e8_mem_coset2_of_basis u w hw z0 z1 z2 z3 z4 z5 z6 z7 hrec ⟨idx, hidx⟩ rfl⟩
  · intro c₁ c₂ u hu₁ hu₂
    rcases hu₁ with ⟨_, w₁, hw₁, hdiff₁⟩
    rcases hu₂ with ⟨_, w₂, hw₂, hdiff₂⟩
    have hw_sub : w₁ - w₂ ∈ E8Lattice.mem := E8Lattice.sub_mem hw₁ hw₂
    rw [mem_E8Lattice] at hw_sub
    rcases hw_sub with ⟨wd, hwd, hpar_d, hsum4_d⟩
    have hsub : e8CosetBase2 c₂ - e8CosetBase2 c₁ = (2 : ℝ) • (w₁ - w₂) := by
      funext i
      have h1 := congrFun hdiff₁ i; have h2 := congrFun hdiff₂ i
      simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at h1 h2 ⊢
      linarith
    have hcoord : ∀ i : Fin 8, 2 * (e8CosetBase2 c₂ i - e8CosetBase2 c₁ i) = (2 * wd i : ℝ) := by
      intro i
      have hi := congrFun hsub i
      simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, hwd i] at hi
      linarith
    have hi0 := hcoord 0; have hi1 := hcoord 1; have hi2 := hcoord 2; have hi3 := hcoord 3
    have hi4 := hcoord 4; have hi5 := hcoord 5; have hi6 := hcoord 6; have hi7 := hcoord 7
    simp only [e8CosetBase2, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at hi0 hi1 hi2 hi3 hi4 hi5 hi6 hi7
    push_cast at hi0 hi1 hi2 hi3 hi4 hi5 hi6 hi7
    have hz0 : (4 * ((c₂.val % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 2 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ)) -
        (4 * ((c₁.val % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 2 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) = 2 * wd 0 := by
      have : ((4 * ((c₂.val % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 2 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ) -
          (4 * ((c₁.val % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 2 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) : ℤ) : ℝ) =
          ((2 * wd 0 : ℤ) : ℝ) := by push_cast; linarith
      exact_mod_cast this
    have hz1 : (2 * ((c₂.val / 2 % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 4 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ)) -
        (2 * ((c₁.val / 2 % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 4 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) = 2 * wd 1 := by
      have : ((2 * ((c₂.val / 2 % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 4 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ) -
          (2 * ((c₁.val / 2 % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 4 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) : ℤ) : ℝ) =
          ((2 * wd 1 : ℤ) : ℝ) := by push_cast; linarith
      exact_mod_cast this
    have hz2 : (2 * ((c₂.val / 4 % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 8 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ)) -
        (2 * ((c₁.val / 4 % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 8 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) = 2 * wd 2 := by
      have : ((2 * ((c₂.val / 4 % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 8 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ) -
          (2 * ((c₁.val / 4 % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 8 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) : ℤ) : ℝ) =
          ((2 * wd 2 : ℤ) : ℝ) := by push_cast; linarith
      exact_mod_cast this
    have hz3 : (2 * ((c₂.val / 8 % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 16 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ)) -
        (2 * ((c₁.val / 8 % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 16 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) = 2 * wd 3 := by
      have : ((2 * ((c₂.val / 8 % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 16 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ) -
          (2 * ((c₁.val / 8 % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 16 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) : ℤ) : ℝ) =
          ((2 * wd 3 : ℤ) : ℝ) := by push_cast; linarith
      exact_mod_cast this
    have hz4 : (2 * ((c₂.val / 16 % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 32 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ)) -
        (2 * ((c₁.val / 16 % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 32 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) = 2 * wd 4 := by
      have : ((2 * ((c₂.val / 16 % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 32 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ) -
          (2 * ((c₁.val / 16 % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 32 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) : ℤ) : ℝ) =
          ((2 * wd 4 : ℤ) : ℝ) := by push_cast; linarith
      exact_mod_cast this
    have hz5 : (2 * ((c₂.val / 32 % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 64 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ)) -
        (2 * ((c₁.val / 32 % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 64 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) = 2 * wd 5 := by
      have : ((2 * ((c₂.val / 32 % 2 : ℕ) : ℤ) - 2 * ((c₂.val / 64 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ) -
          (2 * ((c₁.val / 32 % 2 : ℕ) : ℤ) - 2 * ((c₁.val / 64 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) : ℤ) : ℝ) =
          ((2 * wd 5 : ℤ) : ℝ) := by push_cast; linarith
      exact_mod_cast this
    have hz6 : (2 * ((c₂.val / 64 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ)) -
        (2 * ((c₁.val / 64 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) = 2 * wd 6 := by
      have : ((2 * ((c₂.val / 64 % 2 : ℕ) : ℤ) + ((c₂.val / 128 % 2 : ℕ) : ℤ) -
          (2 * ((c₁.val / 64 % 2 : ℕ) : ℤ) + ((c₁.val / 128 % 2 : ℕ) : ℤ)) : ℤ) : ℝ) =
          ((2 * wd 6 : ℤ) : ℝ) := by push_cast; linarith
      exact_mod_cast this
    have hz7 : ((c₂.val / 128 % 2 : ℕ) : ℤ) - ((c₁.val / 128 % 2 : ℕ) : ℤ) = 2 * wd 7 := by
      have : ((((c₂.val / 128 % 2 : ℕ) : ℤ) - ((c₁.val / 128 % 2 : ℕ) : ℤ) : ℤ) : ℝ) =
          ((2 * wd 7 : ℤ) : ℝ) := by push_cast; linarith
      exact_mod_cast this
    have hp1 := hpar_d 1; have hp2 := hpar_d 2; have hp3 := hpar_d 3
    have hp4 := hpar_d 4; have hp5 := hpar_d 5; have hp6 := hpar_d 6; have hp7 := hpar_d 7
    rw [Fin.sum_univ_eight] at hsum4_d
    simp only [int_emod_eq] at hp1 hp2 hp3 hp4 hp5 hp6 hp7 hsum4_d
    exact Fin.ext (e8Coset2_inj_arith c₁.val c₂.val c₁.isLt c₂.isLt
      (wd 0) (wd 1) (wd 2) (wd 3) (wd 4) (wd 5) (wd 6) (wd 7)
      hz0 hz1 hz2 hz3 hz4 hz5 hz6 hz7 hp1 hp2 hp3 hp4 hp5 hp6 hp7 hsum4_d)

private lemma e8_cosetEnergy_exists : ∃ F : Vec 8 → ℝ, IsCosetEnergy e8Coset2 F := by
  refine (cosetEnergy_exists_unique e8Coset2 ?_).1
  intro k t
  rcases e8Coset2_partition.1 k with ⟨u, hu, hCk⟩
  have hne : (e8Coset2 k).Nonempty := ⟨u, by rw [hCk]; exact ⟨hu, 0, E8Lattice.zero_mem, by funext i; simp⟩⟩
  exact exists_min_of_int_scaled 2 (by decide) (e8Coset2 k) hne
    (fun v hv => by rcases hv.1 with ⟨w, hw, _, _⟩; exact ⟨w, fun i => by simpa using hw i⟩) t

private lemma autL_E8_finite : Finite (AutL E8Lattice) := by
  -- `2 e_j ∈ E_8` has `‖2 e_j‖² = 4`, so `g(2 e_j) = w / 2` with `‖w‖² = 16`, hence `w_i ∈ {-4..4}`.
  let e2 : Fin 8 → Vec 8 := fun j k => if k = j then 2 else 0
  have he2 : ∀ j : Fin 8, e2 j ∈ E8Lattice.mem := by
    intro j
    rw [mem_E8Lattice]
    refine ⟨fun k => if k = j then 4 else 0,
      fun k => by simp only [e2]; split_ifs <;> norm_num,
      fun k => by simp only [int_emod_eq]; split_ifs <;> omega, ?_⟩
    simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true]; decide
  have hge2 : ∀ (g : AutL E8Lattice) (j : Fin 8), IsE8 (g.val.mulVec (e2 j)) :=
    fun g j => (mem_E8Lattice _).mp ((g.property.2.2 (e2 j)).mp (he2 j))
  have hbound : ∀ (g : AutL E8Lattice) (i j : Fin 8),
      -4 ≤ Classical.choose (hge2 g j) i ∧ Classical.choose (hge2 g j) i ≤ 4 := by
    intro g i j
    have hw := (Classical.choose_spec (hge2 g j)).1
    have hnorm : vnormSq (g.val.mulVec (e2 j)) = 4 := by
      rw [← vdot_self, ortho_vdot g.val g.property.1, vdot_self]
      simp only [vnormSq, e2]
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ j)]
      have hrest : ∑ k ∈ Finset.univ.erase j, (if k = j then (2 : ℝ) else 0) ^ 2 = 0 :=
        Finset.sum_eq_zero (fun k hk => by simp [(Finset.mem_erase.mp hk).1])
      rw [hrest]; norm_num
    have hsq : ((Classical.choose (hge2 g j) i : ℝ) / 2) ^ 2 ≤ 4 := by
      rw [← hw i]
      have := Finset.single_le_sum (f := fun k => (g.val.mulVec (e2 j) k) ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
      unfold vnormSq at hnorm
      linarith
    have hlt : |(Classical.choose (hge2 g j) i : ℝ)| ≤ 4 := by
      nlinarith [sq_abs (Classical.choose (hge2 g j) i : ℝ)]
    have hb := abs_le.mp hlt
    exact ⟨by exact_mod_cast hb.1, by exact_mod_cast hb.2⟩
  let f : AutL E8Lattice → (Fin 8 → Fin 8 → Fin 9) := fun g i j =>
    ⟨(Classical.choose (hge2 g j) i + 4).toNat, by
      have hb := hbound g i j; omega⟩
  refine Finite.of_injective f ?_
  intro g₁ g₂ heq
  apply Subtype.ext
  ext i j
  have h1 := (Classical.choose_spec (hge2 g₁ j)).1 i
  have h2 := (Classical.choose_spec (hge2 g₂ j)).1 i
  have hmv : ∀ g : AutL E8Lattice, g.val.mulVec (e2 j) i = 2 * g.val i j := by
    intro g
    simp only [Matrix.mulVec, dotProduct, e2, mul_ite, mul_zero, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring
  have hfi : (Classical.choose (hge2 g₁ j) i + 4).toNat =
      (Classical.choose (hge2 g₂ j) i + 4).toNat :=
    congrArg (fun h => (h i j).val) heq
  have hb1 := (hbound g₁ i j).1; have hb2 := (hbound g₂ i j).1
  have hweq : Classical.choose (hge2 g₁ j) i = Classical.choose (hge2 g₂ j) i := by omega
  rw [hmv g₁] at h1; rw [hmv g₂] at h2
  have hcast : (Classical.choose (hge2 g₁ j) i : ℝ) =
      (Classical.choose (hge2 g₂ j) i : ℝ) := by exact_mod_cast hweq
  linarith

private lemma e8_vec8Z_in_coset (k : Fin 256) (v : WeylBISECert.Vec8Z)
    (hvE8 : v.isE8Int2 = true) (hidx : v.e8CosetIdx2 = k.val) :
    vec8ZToHalfReal v ∈ e8Coset2 k := by
  simp only [WeylBISECert.Vec8Z.isE8Int2, Bool.and_eq_true, decide_eq_true_eq] at hvE8
  let w : Fin 8 → ℤ := ![v.x0, v.x1, v.x2, v.x3, v.x4, v.x5, v.x6, v.x7]
  have hpar : ∀ i : Fin 8, (w i).emod 2 = (w 0).emod 2 := by
    intro i; fin_cases i <;>
      simp only [w, fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
        fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
        fin8_mk_eq.2.2.2.2.2.2.2, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] <;>
      tauto
  have hsum4 : (∑ i : Fin 8, w i).emod 4 = 0 := by
    have hs : ∑ i : Fin 8, w i = v.coordSum := by
      rw [Fin.sum_univ_eight]
      simp only [w, WeylBISECert.Vec8Z.coordSum, Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val]
    rw [hs]; exact hvE8.2
  have hw_half : ∀ i : Fin 8, vec8ZToHalfReal v i = (w i : ℝ) / 2 := fun i => by
    fin_cases i <;>
      simp [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
        fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
        fin8_mk_eq.2.2.2.2.2.2.2, vec8ZToHalfReal, w]
  have hmem : IsE8 (vec8ZToHalfReal v) := ⟨w, hw_half, hpar, hsum4⟩
  let z := v.e8BasisCoords
  have hrec := e8Basis_equiv w hpar hsum4 z.x0 z.x1 z.x2 z.x3 z.x4 z.x5 z.x6 z.x7
    rfl rfl rfl rfl rfl rfl rfl rfl
  exact ⟨hmem, e8_mem_coset2_of_basis (vec8ZToHalfReal v) w hw_half
    z.x0 z.x1 z.x2 z.x3 z.x4 z.x5 z.x6 z.x7 hrec k hidx.symm⟩

private lemma e8_nearest_of_voronoi (k : Fin 256) (r t : Vec 8)
    (hr : r ∈ e8Coset2 k)
    (h1 : ∀ i j : Fin 8, i ≠ j → |t i - r i| + |t j - r j| ≤ 2)
    (h2 : ∀ σ : Fin 8 → Bool, Even (countTrue σ) →
      (∑ i : Fin 8, signBool (σ i) * (t i - r i)) ≤ 4) :
    ∀ v ∈ e8Coset2 k, vdistSq r t ≤ vdistSq v t := by
  intro v hv
  rcases hr with ⟨_, wr, hwr, hdiff_r⟩
  rcases hv with ⟨_, wv, hwv, hdiff_v⟩
  let w : Vec 8 := wv - wr
  have hw : IsE8 w := E8Lattice.sub_mem hwv hwr
  have hvr : v - r = (2 : ℝ) • w := by
    funext i
    have h1' := congrFun hdiff_r i; have h2' := congrFun hdiff_v i
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, w] at h1' h2' ⊢
    linarith
  let y : Vec 8 := ((1 / 2 : ℝ)) • (t - r)
  have hy1 : ∀ i j : Fin 8, i ≠ j → |y i| + |y j| ≤ 1 := by
    intro i j hij
    have h := h1 i j hij
    simp only [y, Pi.smul_apply, smul_eq_mul, Pi.sub_apply, abs_mul,
      abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    linarith
  have hy2 : ∀ σ : Fin 8 → Bool, Even (countTrue σ) →
      (∑ i : Fin 8, signBool (σ i) * y i) ≤ 2 := by
    intro σ hσ
    have h := h2 σ hσ
    have heq : (∑ i : Fin 8, signBool (σ i) * y i) =
        (1 / 2 : ℝ) * (∑ i : Fin 8, signBool (σ i) * (t i - r i)) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      simp only [y, Pi.smul_apply, smul_eq_mul, Pi.sub_apply]; ring
    rw [heq]; linarith
  have hV := (voronoi_E8_lattice y).mp ⟨hy1, hy2⟩ w hw
  have hv_eq : v - t = (2 : ℝ) • w - (t - r) := by
    funext i; have h1' := congrFun hvr i
    simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul] at h1' ⊢; linarith
  rw [vdistSq_comm r t]; simp only [vdistSq]
  rw [hv_eq, vnormSq_sub ((2 : ℝ) • w) (t - r), vnormSq_smul, vdot_smul_left]
  have hy_dot : vdot w (t - r) = 2 * vdot y w := by
    rw [vdot_comm, show t - r = (2 : ℝ) • y by
      funext i; simp only [y, Pi.smul_apply, smul_eq_mul]; ring, vdot_smul_left]
  rw [hy_dot]
  linarith

private lemma absI_eq_abs_cast (x : ℤ) : ((WeylBISECert.absI x : ℤ) : ℝ) = |(x : ℝ)| := by
  unfold WeylBISECert.absI
  split_ifs with h
  · rw [abs_of_neg (by exact_mod_cast h : (x : ℝ) < 0)]; push_cast; rfl
  · rw [abs_of_nonneg (by exact_mod_cast not_lt.mp h : (0 : ℝ) ≤ x)]

private lemma even_sign_sum_le_evenMax {n : ℕ} (v : Fin n → ℤ) (σ : Fin n → Bool)
    (hσ : Even (countTrue σ))
    (m : ℤ) (hm : ∀ i : Fin n, m ≤ WeylBISECert.absI (v i)) :
    let s : ℤ := ∑ i : Fin n, WeylBISECert.absI (v i)
    let np : ℕ := (∑ i : Fin n, WeylBISECert.negBit (v i)) % 2
    (∑ i : Fin n, signBool (σ i) * (v i : ℝ)) ≤
      ((if np == 0 then s else s - 2 * m : ℤ) : ℝ) := by
  intro s np
  have hterm_le : ∀ i : Fin n, signBool (σ i) * (v i : ℝ) ≤ ((WeylBISECert.absI (v i) : ℤ) : ℝ) := by
    intro i; rw [absI_eq_abs_cast]
    unfold signBool; split_ifs
    · linarith [neg_le_abs (v i : ℝ)]
    · linarith [le_abs_self (v i : ℝ)]
  by_cases hnp : np == 0
  · simp only [hnp, ite_true, s, Int.cast_sum]
    exact Finset.sum_le_sum (fun i _ => hterm_le i)
  · simp only [hnp, Bool.false_eq_true, ite_false]
    -- Since np = 1 (odd) and countTrue σ is even, σ differs from (v i < 0) at some index k
    have hneg_cnt : (∑ i : Fin n, WeylBISECert.negBit (v i)) =
        (Finset.univ.filter (fun i : Fin n => decide (v i < 0) = true)).card := by
      have hterm : ∀ i : Fin n, WeylBISECert.negBit (v i) =
          if decide (v i < 0) = true then 1 else 0 := by
        intro i; unfold WeylBISECert.negBit; split_ifs <;> simp_all
        omega
      simp_rw [hterm, ← Finset.sum_filter, Finset.sum_const, smul_eq_mul, mul_one]
    have hneq_fun : ∃ k : Fin n, σ k ≠ decide (v k < 0) := by
      by_contra hall
      push Not at hall
      have hsame : countTrue σ = ∑ i : Fin n, WeylBISECert.negBit (v i) := by
        rw [hneg_cnt]; unfold countTrue; congr 1; ext i; simp [hall i]
      have hmod0 : np = 0 := by
        dsimp only [np]; rw [← hsame]; exact Nat.even_iff.mp hσ
      exact hnp (by simp [hmod0])
    rcases hneq_fun with ⟨k, hk⟩
    have hk_eq : signBool (σ k) * (v k : ℝ) = -((WeylBISECert.absI (v k) : ℤ) : ℝ) := by
      rw [absI_eq_abs_cast]
      cases hσk : σ k with
      | true =>
        have hge : ¬ (v k < 0) := by
          intro hlt; apply hk; simp [hσk, hlt]
        have hgeR : (0 : ℝ) ≤ (v k : ℝ) := by exact_mod_cast (not_lt.mp hge)
        simp [signBool, abs_of_nonneg hgeR]
      | false =>
        have hlt : v k < 0 := by
          by_contra hge; apply hk; simp [hσk, hge]
        have hltR : (v k : ℝ) < 0 := by exact_mod_cast hlt
        simp [signBool, abs_of_neg hltR]
    have hmk : (m : ℝ) ≤ ((WeylBISECert.absI (v k) : ℤ) : ℝ) := by exact_mod_cast hm k
    have hsplit1 := (Finset.add_sum_erase Finset.univ
      (fun i => signBool (σ i) * (v i : ℝ)) (Finset.mem_univ k)).symm
    have hsplit2 := (Finset.add_sum_erase Finset.univ
      (fun i => ((WeylBISECert.absI (v i) : ℤ) : ℝ)) (Finset.mem_univ k)).symm
    have hrest : (∑ i ∈ Finset.univ.erase k, signBool (σ i) * (v i : ℝ)) ≤
        ∑ i ∈ Finset.univ.erase k, ((WeylBISECert.absI (v i) : ℤ) : ℝ) :=
      Finset.sum_le_sum (fun i _ => hterm_le i)
    have hs_cast : (s : ℝ) = ∑ i : Fin n, ((WeylBISECert.absI (v i) : ℤ) : ℝ) := by
      simp [s]
    push_cast
    linarith

private lemma inV2E8Int2_sound (y : WeylBISECert.Vec8Z) (h : y.inV2E8Int2 = true) :
    let yv : Vec 8 := ![((y.x0 : ℝ) / 2), ((y.x1 : ℝ) / 2), ((y.x2 : ℝ) / 2), ((y.x3 : ℝ) / 2),
      ((y.x4 : ℝ) / 2), ((y.x5 : ℝ) / 2), ((y.x6 : ℝ) / 2), ((y.x7 : ℝ) / 2)]
    (∀ i j : Fin 8, i ≠ j → |yv i| + |yv j| ≤ 2) ∧
    (∀ σ : Fin 8 → Bool, Even (countTrue σ) → (∑ i : Fin 8, signBool (σ i) * yv i) ≤ 4) := by
  intro yv
  unfold WeylBISECert.Vec8Z.inV2E8Int2 at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨ht1, hmax⟩
  let yi : Fin 8 → ℤ := ![y.x0, y.x1, y.x2, y.x3, y.x4, y.x5, y.x6, y.x7]
  have hy_pair : ∀ i j : Fin 8, i.val < j.val →
      WeylBISECert.absI (yi i) + WeylBISECert.absI (yi j) ≤ 4 := by
    intro i j hij
    fin_cases i <;> fin_cases j <;> simp at hij <;>
      simp only [yi, fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
        fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
        fin8_mk_eq.2.2.2.2.2.2.2, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] <;>
      tauto
  have hyv_eq : ∀ i : Fin 8, yv i = (yi i : ℝ) / 2 := fun i => by fin_cases i <;> rfl
  constructor
  · intro i j hij
    have habs : ∀ k : Fin 8, |yv k| = ((WeylBISECert.absI (yi k) : ℤ) : ℝ) / 2 := by
      intro k; rw [hyv_eq k, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2), absI_eq_abs_cast]
    rw [habs i, habs j]
    rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hij) with hlt | hgt
    · have hp : ((WeylBISECert.absI (yi i) + WeylBISECert.absI (yi j) : ℤ) : ℝ) ≤ 4 := by
        exact_mod_cast hy_pair i j hlt
      push_cast at hp; linarith
    · have hp : ((WeylBISECert.absI (yi j) + WeylBISECert.absI (yi i) : ℤ) : ℝ) ≤ 4 := by
        exact_mod_cast hy_pair j i hgt
      push_cast at hp; linarith
  · intro σ hσ
    let m8 := WeylBISECert.min8I (WeylBISECert.absI y.x0) (WeylBISECert.absI y.x1)
      (WeylBISECert.absI y.x2) (WeylBISECert.absI y.x3) (WeylBISECert.absI y.x4)
      (WeylBISECert.absI y.x5) (WeylBISECert.absI y.x6) (WeylBISECert.absI y.x7)
    have hm8 : ∀ i : Fin 8, m8 ≤ WeylBISECert.absI (yi i) := by
      intro i; fin_cases i <;>
        simp [m8, yi, fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
          fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
          fin8_mk_eq.2.2.2.2.2.2.2, WeylBISECert.min8I, WeylBISECert.min7I, min_le_iff]
    have hbound := even_sign_sum_le_evenMax yi σ hσ m8 hm8
    have hs_eq : (∑ i : Fin 8, WeylBISECert.absI (yi i)) =
        WeylBISECert.absI y.x0 + WeylBISECert.absI y.x1 + WeylBISECert.absI y.x2 +
        WeylBISECert.absI y.x3 + WeylBISECert.absI y.x4 + WeylBISECert.absI y.x5 +
        WeylBISECert.absI y.x6 + WeylBISECert.absI y.x7 := by
      rw [Fin.sum_univ_eight]; simp [yi]
    have hnp_eq : (∑ i : Fin 8, WeylBISECert.negBit (yi i)) =
        WeylBISECert.negBit y.x0 + WeylBISECert.negBit y.x1 + WeylBISECert.negBit y.x2 +
        WeylBISECert.negBit y.x3 + WeylBISECert.negBit y.x4 + WeylBISECert.negBit y.x5 +
        WeylBISECert.negBit y.x6 + WeylBISECert.negBit y.x7 := by
      rw [Fin.sum_univ_eight]; simp [yi]
    have hle8 : (∑ i : Fin 8, signBool (σ i) * (yi i : ℝ)) ≤ 8 := by
      have hmaxR : ((if (WeylBISECert.negBit y.x0 + WeylBISECert.negBit y.x1 +
          WeylBISECert.negBit y.x2 + WeylBISECert.negBit y.x3 +
          WeylBISECert.negBit y.x4 + WeylBISECert.negBit y.x5 +
          WeylBISECert.negBit y.x6 + WeylBISECert.negBit y.x7) % 2 == 0
          then WeylBISECert.absI y.x0 + WeylBISECert.absI y.x1 + WeylBISECert.absI y.x2 +
            WeylBISECert.absI y.x3 + WeylBISECert.absI y.x4 + WeylBISECert.absI y.x5 +
            WeylBISECert.absI y.x6 + WeylBISECert.absI y.x7
          else WeylBISECert.absI y.x0 + WeylBISECert.absI y.x1 + WeylBISECert.absI y.x2 +
            WeylBISECert.absI y.x3 + WeylBISECert.absI y.x4 + WeylBISECert.absI y.x5 +
            WeylBISECert.absI y.x6 + WeylBISECert.absI y.x7 - 2 * m8 : ℤ) : ℝ) ≤ 8 := by
        exact_mod_cast hmax
      rw [hs_eq, hnp_eq] at hbound
      linarith
    have hsum_half : (∑ i : Fin 8, signBool (σ i) * yv i) =
        (∑ i : Fin 8, signBool (σ i) * (yi i : ℝ)) / 2 := by
      simp_rw [hyv_eq, ← mul_div_assoc, ← Finset.sum_div]
    rw [hsum_half]
    linarith

private noncomputable def e8WallRoot : Fin 9 → Vec 8
  | 0 => ![1 / 2, -(1 / 2), -(1 / 2), -(1 / 2), -(1 / 2), -(1 / 2), -(1 / 2), 1 / 2]
  | 1 => ![1, 1, 0, 0, 0, 0, 0, 0]
  | 2 => ![-1, 1, 0, 0, 0, 0, 0, 0]
  | 3 => ![0, -1, 1, 0, 0, 0, 0, 0]
  | 4 => ![0, 0, -1, 1, 0, 0, 0, 0]
  | 5 => ![0, 0, 0, -1, 1, 0, 0, 0]
  | 6 => ![0, 0, 0, 0, -1, 1, 0, 0]
  | 7 => ![0, 0, 0, 0, 0, -1, 1, 0]
  | 8 => ![0, 0, 0, 0, 0, 0, 1, 1]

private def e8WallK : Fin 9 → ℤ
  | 8 => 1
  | _ => 0

private def e8WallSgn : Fin 9 → ℝ
  | 8 => -1
  | _ => 1

private noncomputable def e8WallNormal (k : Fin 9) : Vec 8 := e8WallSgn k • e8WallRoot k
private def e8WallOffset (k : Fin 9) : ℝ := e8WallSgn k * (e8WallK k : ℝ)

private lemma e8_openAlcove_type2_bounds (t : Vec 8)
    (ht : t ∈ openAlcove e8WallNormal e8WallOffset)
    (σ : Fin 8 → Bool) (hσ : Even (countTrue σ)) (hσ7 : σ 7 = false) :
    0 ≤ (∑ i : Fin 8, signBool (σ i) * t i) ∧ (∑ i : Fin 8, signBool (σ i) * t i) ≤ 2 := by
  have h0 := ht 0; have h1 := ht 1; have h2 := ht 2; have h3 := ht 3
  have h4 := ht 4; have h5 := ht 5; have h6 := ht 6; have h7 := ht 7; have h8 := ht 8
  simp only [e8WallNormal, e8WallOffset, e8WallRoot, e8WallSgn, e8WallK, vdot, Fin.sum_univ_eight,
    Pi.smul_apply, smul_eq_mul, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val,
    Int.cast_zero, Int.cast_one] at h0 h1 h2 h3 h4 h5 h6 h7 h8
  -- From alcove walls: |t 0| ≤ t 1 ≤ t 2 ≤ t 3 ≤ t 4 ≤ t 5 ≤ t 6, t 6 + t 7 ≤ 1,
  -- and t 1 + t 2 + t 3 + t 4 + t 5 + t 6 ≤ t 0 + t 7
  have ht_nonneg : 0 ≤ t 1 ∧ 0 ≤ t 2 ∧ 0 ≤ t 3 ∧ 0 ≤ t 4 ∧ 0 ≤ t 5 ∧ 0 ≤ t 6 := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> linarith
  have hupper : (∑ i : Fin 8, signBool (σ i) * t i) ≤ 2 := by
    have hle_abs : ∀ i : Fin 8, signBool (σ i) * t i ≤ |t i| := by
      intro i; unfold signBool; split_ifs
      · linarith [neg_le_abs (t i)]
      · linarith [le_abs_self (t i)]
    have hsum_le : (∑ i : Fin 8, signBool (σ i) * t i) ≤ ∑ i : Fin 8, |t i| :=
      Finset.sum_le_sum (fun i _ => hle_abs i)
    simp only [Fin.sum_univ_eight] at hsum_le ⊢
    have ha1 : |t 1| = t 1 := abs_of_nonneg ht_nonneg.1
    have ha2 : |t 2| = t 2 := abs_of_nonneg ht_nonneg.2.1
    have ha3 : |t 3| = t 3 := abs_of_nonneg ht_nonneg.2.2.1
    have ha4 : |t 4| = t 4 := abs_of_nonneg ht_nonneg.2.2.2.1
    have ha5 : |t 5| = t 5 := abs_of_nonneg ht_nonneg.2.2.2.2.1
    have ha6 : |t 6| = t 6 := abs_of_nonneg ht_nonneg.2.2.2.2.2
    have ha7 : |t 7| = t 7 := abs_of_nonneg (by linarith)
    rcases abs_cases (t 0) with ⟨ha0, _⟩ | ⟨ha0, _⟩ <;> linarith
  have hlower : 0 ≤ (∑ i : Fin 8, signBool (σ i) * t i) := by
    rw [Fin.sum_univ_eight]
    have h7s : signBool (σ 7) = 1 := by simp [signBool, hσ7]
    rw [h7s, one_mul]
    have hge_neg : ∀ i : Fin 8, 0 ≤ t i → -t i ≤ signBool (σ i) * t i := by
      intro i hi; unfold signBool; split_ifs <;> linarith
    cases hσ0 : σ 0 with
    | false =>
      have h0f : signBool false = 1 := rfl
      rw [h0f, one_mul]
      linarith [hge_neg 1 ht_nonneg.1, hge_neg 2 ht_nonneg.2.1, hge_neg 3 ht_nonneg.2.2.1,
        hge_neg 4 ht_nonneg.2.2.2.1, hge_neg 5 ht_nonneg.2.2.2.2.1, hge_neg 6 ht_nonneg.2.2.2.2.2]
    | true =>
      -- Since σ 0 = true, σ 7 = false, and countTrue σ is even, at least one of σ 1..σ 6 is false!
      have hex_false : σ 1 = false ∨ σ 2 = false ∨ σ 3 = false ∨
          σ 4 = false ∨ σ 5 = false ∨ σ 6 = false := by
        by_contra hall
        push Not at hall
        have h1t : σ 1 = true := by cases h : σ 1 <;> simp_all
        have h2t : σ 2 = true := by cases h : σ 2 <;> simp_all
        have h3t : σ 3 = true := by cases h : σ 3 <;> simp_all
        have h4t : σ 4 = true := by cases h : σ 4 <;> simp_all
        have h5t : σ 5 = true := by cases h : σ 5 <;> simp_all
        have h6t : σ 6 = true := by cases h : σ 6 <;> simp_all
        have hcnt : countTrue σ = 7 := by
          unfold countTrue
          have hflt : Finset.univ.filter (fun i : Fin 8 => σ i = true) =
              {0, 1, 2, 3, 4, 5, 6} := by
            ext i; fin_cases i <;>
              simp [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
                fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
                fin8_mk_eq.2.2.2.2.2.2.2, hσ0, h1t, h2t, h3t, h4t, h5t, h6t, hσ7]
          rw [hflt]; decide
        rw [hcnt] at hσ
        rcases hσ with ⟨m, hm⟩; omega
      have h0t : signBool true = -1 := rfl
      have h0f : signBool false = 1 := rfl
      rw [h0t]
      rcases hex_false with hf | hf | hf | hf | hf | hf <;>
        (rw [hf, h0f, one_mul];
         linarith [hge_neg 1 ht_nonneg.1, hge_neg 2 ht_nonneg.2.1, hge_neg 3 ht_nonneg.2.2.1,
           hge_neg 4 ht_nonneg.2.2.2.1, hge_neg 5 ht_nonneg.2.2.2.2.1, hge_neg 6 ht_nonneg.2.2.2.2.2])
  exact ⟨hlower, hupper⟩

private lemma e8_alcove_pair_bounds (t : Vec 8)
    (hord : |t 0| ≤ t 1 ∧ t 1 ≤ t 2 ∧ t 2 ≤ t 3 ∧ t 3 ≤ t 4 ∧
      t 4 ≤ t 5 ∧ t 5 ≤ t 6 ∧ t 6 ≤ t 7 ∧ t 6 + t 7 ≤ 1)
    (i j : Fin 8) (hij : i.val < j.val) :
    0 ≤ t j - t i ∧ t j - t i ≤ 1 ∧ 0 ≤ t j + t i ∧ t j + t i ≤ 1 := by
  have habs0 : -t 1 ≤ t 0 ∧ t 0 ≤ t 1 := abs_le.mp hord.1
  rcases hord with ⟨_, h12, h23, h34, h45, h56, h67, hsum67⟩
  fin_cases i <;> fin_cases j <;> simp at hij <;>
    simp only [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
      fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
      fin8_mk_eq.2.2.2.2.2.2.2] <;>
    refine ⟨by linarith, by linarith, by linarith, by linarith⟩

private lemma inE8s2AlcoveBounds_sound (v : WeylBISECert.Vec8Z) (hv : v.inE8s2AlcoveBounds = true)
    (t : Vec 8) (ht : t ∈ openAlcove e8WallNormal e8WallOffset) :
    let r := vec8ZToHalfReal v
    (∀ i j : Fin 8, i ≠ j → |t i - r i| + |t j - r j| ≤ 2) ∧
    (∀ σ : Fin 8 → Bool, Even (countTrue σ) → (∑ i : Fin 8, signBool (σ i) * (t i - r i)) ≤ 4) := by
  intro r
  unfold WeylBISECert.Vec8Z.inE8s2AlcoveBounds at hv
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hv
  rcases hv with ⟨⟨ht1, hmin7⟩, hmax7⟩
  let vi : Fin 8 → ℤ := ![v.x0, v.x1, v.x2, v.x3, v.x4, v.x5, v.x6, v.x7]
  have hr_eq : ∀ i : Fin 8, r i = (vi i : ℝ) / 2 := fun i => by fin_cases i <;> rfl
  have h0 := ht 0; have h1 := ht 1; have h2 := ht 2; have h3 := ht 3
  have h4 := ht 4; have h5 := ht 5; have h6 := ht 6; have h7 := ht 7; have h8 := ht 8
  simp only [e8WallNormal, e8WallOffset, e8WallRoot, e8WallSgn, e8WallK, vdot, Fin.sum_univ_eight,
    Pi.smul_apply, smul_eq_mul, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val,
    Int.cast_zero, Int.cast_one] at h0 h1 h2 h3 h4 h5 h6 h7 h8
  have hord : |t 0| ≤ t 1 ∧ t 1 ≤ t 2 ∧ t 2 ≤ t 3 ∧ t 3 ≤ t 4 ∧
      t 4 ≤ t 5 ∧ t 5 ≤ t 6 ∧ t 6 ≤ t 7 ∧ t 6 + t 7 ≤ 1 := by
    refine ⟨abs_le.mpr ⟨by linarith, by linarith⟩, by linarith, by linarith, by linarith,
      by linarith, by linarith, by linarith, by linarith⟩
  have ht_pair : ∀ i j : Fin 8, i.val < j.val →
      0 ≤ t j - t i ∧ t j - t i ≤ 1 ∧ 0 ≤ t j + t i ∧ t j + t i ≤ 1 :=
    e8_alcove_pair_bounds t hord
  have hv_pair : ∀ i j : Fin 8, i.val < j.val →
      WeylBISECert.pairE8Alc (vi i) (vi j) = true := by
    intro i j hij
    fin_cases i <;> fin_cases j <;> simp at hij <;>
      simp only [vi, fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
        fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
        fin8_mk_eq.2.2.2.2.2.2.2, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] <;>
      tauto
  constructor
  · intro i j hij
    have hlt_case : ∀ a b : Fin 8, a.val < b.val → |t a - r a| + |t b - r b| ≤ 2 := by
      intro a b hab
      have hp := hv_pair a b hab
      simp only [WeylBISECert.pairE8Alc, Bool.and_eq_true, decide_eq_true_eq] at hp
      have ha1 : (-2 : ℝ) ≤ (vi b : ℝ) - (vi a : ℝ) := by exact_mod_cast hp.1.1.1
      have ha2 : (vi b : ℝ) - (vi a : ℝ) ≤ 4 := by exact_mod_cast hp.1.1.2
      have ha3 : (-2 : ℝ) ≤ (vi b : ℝ) + (vi a : ℝ) := by exact_mod_cast hp.1.2
      have ha4 : (vi b : ℝ) + (vi a : ℝ) ≤ 4 := by exact_mod_cast hp.2
      rcases ht_pair a b hab with ⟨ht1', ht2', ht3', ht4'⟩
      rw [hr_eq a, hr_eq b]
      rcases abs_cases (t a - (vi a : ℝ) / 2) with ⟨hA, _⟩ | ⟨hA, _⟩ <;>
        rcases abs_cases (t b - (vi b : ℝ) / 2) with ⟨hB, _⟩ | ⟨hB, _⟩ <;> linarith
    rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hij) with hlt | hgt
    · exact hlt_case i j hlt
    · linarith [hlt_case j i hgt]
  · -- Type-2 check for all even-parity σ : Fin 8 → Bool
    have hr_bound7 : ∀ τ : Fin 8 → Bool, Even (countTrue τ) → τ 7 = false →
        (-2 : ℝ) ≤ (∑ i : Fin 8, signBool (τ i) * r i) ∧
        (∑ i : Fin 8, signBool (τ i) * r i) ≤ 4 := by
      intro τ hτ hτ7
      let v7 : Fin 7 → ℤ := fun i => vi i.castSucc
      let τ7 : Fin 7 → Bool := fun i => τ i.castSucc
      have hτ7_even : Even (countTrue τ7) := by
        have hcard : countTrue τ7 = countTrue τ := by
          unfold countTrue
          refine Finset.card_bij (fun i _ => i.castSucc) ?_ ?_ ?_
          · intro i hi; simp only [Finset.mem_filter, Finset.mem_univ, true_and, τ7] at hi ⊢; exact hi
          · intro i _ j _ h; exact Fin.castSucc_inj.mp h
          · intro j hj
            simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj
            have hj7 : j ≠ 7 := by intro heq; subst heq; rw [hτ7] at hj; cases hj
            refine ⟨⟨j.val, by have := j.isLt; have : j.val ≠ 7 := fun h => hj7 (Fin.ext h); omega⟩,
              ?_, by apply Fin.ext; rfl⟩
            simp only [Finset.mem_filter, Finset.mem_univ, true_and, τ7]
            have hcast_eq : (⟨j.val, by have := j.isLt; have : j.val ≠ 7 := fun h => hj7 (Fin.ext h); omega⟩ : Fin 7).castSucc = j :=
              Fin.ext rfl
            rw [hcast_eq]; exact hj
        rw [hcard]; exact hτ
      let m7 := WeylBISECert.min7I (WeylBISECert.absI v.x0) (WeylBISECert.absI v.x1)
        (WeylBISECert.absI v.x2) (WeylBISECert.absI v.x3) (WeylBISECert.absI v.x4)
        (WeylBISECert.absI v.x5) (WeylBISECert.absI v.x6)
      have hm7 : ∀ i : Fin 7, m7 ≤ WeylBISECert.absI (v7 i) := by
        intro i; fin_cases i <;>
          simp [m7, v7, vi, WeylBISECert.min7I, min_le_iff]
      have hmax := even_sign_sum_le_evenMax v7 τ7 hτ7_even m7 hm7
      -- Lower bound via negating v7
      let nv7 : Fin 7 → ℤ := fun i => -(v7 i)
      have hnm7 : ∀ i : Fin 7, m7 ≤ WeylBISECert.absI (nv7 i) := by
        intro i
        have habs_neg : WeylBISECert.absI (-(v7 i)) = WeylBISECert.absI (v7 i) := by
          unfold WeylBISECert.absI; split_ifs <;> omega
        rw [show nv7 i = -(v7 i) from rfl, habs_neg]; exact hm7 i
      have hmin := even_sign_sum_le_evenMax nv7 τ7 hτ7_even m7 hnm7
      have hsum_split : (∑ i : Fin 8, signBool (τ i) * r i) =
          ((v.x7 : ℝ) + ∑ i : Fin 7, signBool (τ7 i) * (v7 i : ℝ)) / 2 := by
        rw [Fin.sum_univ_castSucc]
        have hlast : Fin.last 7 = (7 : Fin 8) := rfl
        rw [hlast]
        simp only [hr_eq, vi, v7, τ7, hτ7, signBool, Bool.false_eq_true, ite_false, one_mul,
          Matrix.cons_val]
        simp_rw [← mul_div_assoc, ← Finset.sum_div]
        ring
      have hs7_eq : (∑ i : Fin 7, WeylBISECert.absI (v7 i)) =
          WeylBISECert.absI v.x0 + WeylBISECert.absI v.x1 + WeylBISECert.absI v.x2 +
          WeylBISECert.absI v.x3 + WeylBISECert.absI v.x4 + WeylBISECert.absI v.x5 +
          WeylBISECert.absI v.x6 := by
        rw [Fin.sum_univ_seven]
        simp [v7, vi]
      have hns7_eq : (∑ i : Fin 7, WeylBISECert.absI (nv7 i)) =
          WeylBISECert.absI v.x0 + WeylBISECert.absI v.x1 + WeylBISECert.absI v.x2 +
          WeylBISECert.absI v.x3 + WeylBISECert.absI v.x4 + WeylBISECert.absI v.x5 +
          WeylBISECert.absI v.x6 := by
        have hneg_abs : ∀ i : Fin 7, WeylBISECert.absI (nv7 i) = WeylBISECert.absI (v7 i) := by
          intro i; unfold nv7 WeylBISECert.absI; split_ifs <;> omega
        simp_rw [hneg_abs]; exact hs7_eq
      have hnp7_eq : (∑ i : Fin 7, WeylBISECert.negBit (v7 i)) =
          WeylBISECert.negBit v.x0 + WeylBISECert.negBit v.x1 + WeylBISECert.negBit v.x2 +
          WeylBISECert.negBit v.x3 + WeylBISECert.negBit v.x4 + WeylBISECert.negBit v.x5 +
          WeylBISECert.negBit v.x6 := by
        rw [Fin.sum_univ_seven]
        simp [v7, vi]
      have hpp7_eq : (∑ i : Fin 7, WeylBISECert.negBit (nv7 i)) =
          WeylBISECert.posBit v.x0 + WeylBISECert.posBit v.x1 + WeylBISECert.posBit v.x2 +
          WeylBISECert.posBit v.x3 + WeylBISECert.posBit v.x4 + WeylBISECert.posBit v.x5 +
          WeylBISECert.posBit v.x6 := by
        have hnb : ∀ x : ℤ, WeylBISECert.negBit (-x) = WeylBISECert.posBit x := by
          intro x; unfold WeylBISECert.negBit WeylBISECert.posBit; split_ifs <;> omega
        simp_rw [show ∀ i, WeylBISECert.negBit (nv7 i) = WeylBISECert.posBit (v7 i) from fun i => hnb _]
        rw [Fin.sum_univ_seven]
        simp [v7, vi]
      have hnv_sum : (∑ i : Fin 7, signBool (τ7 i) * (nv7 i : ℝ)) =
          -(∑ i : Fin 7, signBool (τ7 i) * (v7 i : ℝ)) := by
        simp only [nv7, Int.cast_neg, mul_neg, Finset.sum_neg_distrib]
      rw [hs7_eq, hnp7_eq] at hmax
      rw [hns7_eq, hpp7_eq, hnv_sum] at hmin
      have hmaxR : (v.x7 : ℝ) + ((if (WeylBISECert.negBit v.x0 + WeylBISECert.negBit v.x1 +
          WeylBISECert.negBit v.x2 + WeylBISECert.negBit v.x3 +
          WeylBISECert.negBit v.x4 + WeylBISECert.negBit v.x5 +
          WeylBISECert.negBit v.x6) % 2 == 0
          then WeylBISECert.absI v.x0 + WeylBISECert.absI v.x1 + WeylBISECert.absI v.x2 +
            WeylBISECert.absI v.x3 + WeylBISECert.absI v.x4 + WeylBISECert.absI v.x5 +
            WeylBISECert.absI v.x6
          else WeylBISECert.absI v.x0 + WeylBISECert.absI v.x1 + WeylBISECert.absI v.x2 +
            WeylBISECert.absI v.x3 + WeylBISECert.absI v.x4 + WeylBISECert.absI v.x5 +
            WeylBISECert.absI v.x6 - 2 * m7 : ℤ) : ℝ) ≤ 8 := by exact_mod_cast hmax7
      have hminR : (-4 : ℝ) ≤ (v.x7 : ℝ) - ((if (WeylBISECert.posBit v.x0 + WeylBISECert.posBit v.x1 +
          WeylBISECert.posBit v.x2 + WeylBISECert.posBit v.x3 +
          WeylBISECert.posBit v.x4 + WeylBISECert.posBit v.x5 +
          WeylBISECert.posBit v.x6) % 2 == 0
          then WeylBISECert.absI v.x0 + WeylBISECert.absI v.x1 + WeylBISECert.absI v.x2 +
            WeylBISECert.absI v.x3 + WeylBISECert.absI v.x4 + WeylBISECert.absI v.x5 +
            WeylBISECert.absI v.x6
          else WeylBISECert.absI v.x0 + WeylBISECert.absI v.x1 + WeylBISECert.absI v.x2 +
            WeylBISECert.absI v.x3 + WeylBISECert.absI v.x4 + WeylBISECert.absI v.x5 +
            WeylBISECert.absI v.x6 - 2 * m7 : ℤ) : ℝ) := by
        have h1' : (-4 : ℤ) ≤ v.x7 + (if (WeylBISECert.posBit v.x0 + WeylBISECert.posBit v.x1 +
            WeylBISECert.posBit v.x2 + WeylBISECert.posBit v.x3 +
            WeylBISECert.posBit v.x4 + WeylBISECert.posBit v.x5 +
            WeylBISECert.posBit v.x6) % 2 == 0
            then -(WeylBISECert.absI v.x0 + WeylBISECert.absI v.x1 + WeylBISECert.absI v.x2 +
              WeylBISECert.absI v.x3 + WeylBISECert.absI v.x4 + WeylBISECert.absI v.x5 +
              WeylBISECert.absI v.x6)
            else -(WeylBISECert.absI v.x0 + WeylBISECert.absI v.x1 + WeylBISECert.absI v.x2 +
              WeylBISECert.absI v.x3 + WeylBISECert.absI v.x4 + WeylBISECert.absI v.x5 +
              WeylBISECert.absI v.x6) + 2 * m7) := hmin7
        have h2' : (-4 : ℝ) ≤ (v.x7 : ℝ) + ((if (WeylBISECert.posBit v.x0 + WeylBISECert.posBit v.x1 +
            WeylBISECert.posBit v.x2 + WeylBISECert.posBit v.x3 +
            WeylBISECert.posBit v.x4 + WeylBISECert.posBit v.x5 +
            WeylBISECert.posBit v.x6) % 2 == 0
            then -(WeylBISECert.absI v.x0 + WeylBISECert.absI v.x1 + WeylBISECert.absI v.x2 +
              WeylBISECert.absI v.x3 + WeylBISECert.absI v.x4 + WeylBISECert.absI v.x5 +
              WeylBISECert.absI v.x6)
            else -(WeylBISECert.absI v.x0 + WeylBISECert.absI v.x1 + WeylBISECert.absI v.x2 +
              WeylBISECert.absI v.x3 + WeylBISECert.absI v.x4 + WeylBISECert.absI v.x5 +
              WeylBISECert.absI v.x6) + 2 * m7 : ℤ) : ℝ) := by exact_mod_cast h1'
        split_ifs at h2' ⊢ <;> push_cast at h2' ⊢ <;> linarith
      rw [hsum_split]
      constructor <;> linarith
    intro σ hσ
    have hsplit : (∑ i : Fin 8, signBool (σ i) * (t i - r i)) =
        (∑ i : Fin 8, signBool (σ i) * t i) - (∑ i : Fin 8, signBool (σ i) * r i) := by
      simp_rw [mul_sub, Finset.sum_sub_distrib]
    rw [hsplit]
    cases hσ7 : σ 7 with
    | false =>
      have ht_b := (e8_openAlcove_type2_bounds t ht σ hσ hσ7).2
      have hr_b := (hr_bound7 σ hσ hσ7).1
      linarith
    | true =>
      let σ' : Fin 8 → Bool := fun i => !(σ i)
      have hσ'_even : Even (countTrue σ') := by
        have hcomp : countTrue σ' + countTrue σ = 8 := by
          unfold countTrue
          have hdisj : Disjoint (Finset.univ.filter (fun i : Fin 8 => σ' i = true))
              (Finset.univ.filter (fun i : Fin 8 => σ i = true)) := by
            rw [Finset.disjoint_filter]; intro i _ h1' h2'; simp [σ', h2'] at h1'
          have hunion : (Finset.univ.filter (fun i : Fin 8 => σ' i = true)) ∪
              (Finset.univ.filter (fun i : Fin 8 => σ i = true)) = Finset.univ := by
            ext i; simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and, σ']
            cases σ i <;> simp
          rw [← Finset.card_union_of_disjoint hdisj, hunion, Finset.card_fin]
        rcases hσ with ⟨m, hm⟩
        exact ⟨4 - m, by omega⟩
      have hσ'7 : σ' 7 = false := by simp [σ', hσ7]
      have hneg_t : (∑ i : Fin 8, signBool (σ i) * t i) = -(∑ i : Fin 8, signBool (σ' i) * t i) := by
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        cases h : σ i <;> simp [σ', signBool, h]
      have hneg_r : (∑ i : Fin 8, signBool (σ i) * r i) = -(∑ i : Fin 8, signBool (σ' i) * r i) := by
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        cases h : σ i <;> simp [σ', signBool, h]
      have ht_b := (e8_openAlcove_type2_bounds t ht σ' hσ'_even hσ'7).1
      have hr_b := (hr_bound7 σ' hσ'_even hσ'7).2
      linarith

private lemma e8DeepHole_dist_ge_one :
    (∀ w : Vec 8, IsE8 w → 1 ≤ vdistSq e8DeepHole w) ∧ vdistSq e8DeepHole 0 = 1 := by
  constructor
  · intro w hw
    rcases hw with ⟨u, hu, hpar, hsum4⟩
    simp only [int_emod_eq] at hpar hsum4
    have hdist : vdistSq e8DeepHole w =
        (((2 - u 0 : ℤ) : ℝ) ^ 2 + ((u 1 : ℤ) : ℝ) ^ 2 + ((u 2 : ℤ) : ℝ) ^ 2 +
          ((u 3 : ℤ) : ℝ) ^ 2 + ((u 4 : ℤ) : ℝ) ^ 2 + ((u 5 : ℤ) : ℝ) ^ 2 +
          ((u 6 : ℤ) : ℝ) ^ 2 + ((u 7 : ℤ) : ℝ) ^ 2) / 4 := by
      simp only [vdistSq, vnormSq, Pi.sub_apply, Fin.sum_univ_eight, e8DeepHole, hu,
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      push_cast; ring
    rw [hdist]
    suffices hint : (4 : ℤ) ≤
        (2 - u 0) ^ 2 + (u 1) ^ 2 + (u 2) ^ 2 + (u 3) ^ 2 +
          (u 4) ^ 2 + (u 5) ^ 2 + (u 6) ^ 2 + (u 7) ^ 2 by
      have hreal : (4 : ℝ) ≤
          ((2 - u 0 : ℤ) : ℝ) ^ 2 + ((u 1 : ℤ) : ℝ) ^ 2 + ((u 2 : ℤ) : ℝ) ^ 2 +
            ((u 3 : ℤ) : ℝ) ^ 2 + ((u 4 : ℤ) : ℝ) ^ 2 + ((u 5 : ℤ) : ℝ) ^ 2 +
            ((u 6 : ℤ) : ℝ) ^ 2 + ((u 7 : ℤ) : ℝ) ^ 2 := by exact_mod_cast hint
      linarith
    have hodd_sq : ∀ x : ℤ, x % 2 = 1 → (1 : ℤ) ≤ x ^ 2 := by
      intro x hx
      have : x ≤ -1 ∨ 1 ≤ x := by omega
      rcases this with h | h <;> nlinarith
    have hmod_cases : u 0 % 2 = 0 ∨ u 0 % 2 = 1 := by omega
    rcases hmod_cases with hev | hodd
    · have hu_even : ∀ i : Fin 8, u i = 2 * (u i / 2) := by
        intro i; have := hpar i; omega
      have hsum8 : u 0 + u 1 + u 2 + u 3 + u 4 + u 5 + u 6 + u 7 = ∑ i : Fin 8, u i :=
        (Fin.sum_univ_eight u).symm
      set z0 := u 0 / 2; set z1 := u 1 / 2; set z2 := u 2 / 2; set z3 := u 3 / 2
      set z4 := u 4 / 2; set z5 := u 5 / 2; set z6 := u 6 / 2; set z7 := u 7 / 2
      have h0 := hu_even 0; have h1 := hu_even 1; have h2 := hu_even 2; have h3 := hu_even 3
      have h4 := hu_even 4; have h5 := hu_even 5; have h6 := hu_even 6; have h7 := hu_even 7
      have hpar_z : (z0 + z1 + z2 + z3 + z4 + z5 + z6 + z7) % 2 = 0 := by omega
      have hne_sq : ∀ x : ℤ, x ≠ 0 → (1 : ℤ) ≤ x ^ 2 := by
        intro x hx
        have : x ≤ -1 ∨ 1 ≤ x := by omega
        rcases this with h | h <;> nlinarith
      have hsum_ge1 : (1 : ℤ) ≤ (1 - z0) ^ 2 + z1 ^ 2 + z2 ^ 2 + z3 ^ 2 +
          z4 ^ 2 + z5 ^ 2 + z6 ^ 2 + z7 ^ 2 := by
        by_cases hz0 : z0 ≠ 1
        · have : 1 ≤ (1 - z0) ^ 2 := hne_sq (1 - z0) (by omega)
          linarith only [this, sq_nonneg z1, sq_nonneg z2, sq_nonneg z3, sq_nonneg z4,
            sq_nonneg z5, sq_nonneg z6, sq_nonneg z7]
        · push Not at hz0
          by_cases hall0 : z1 = 0 ∧ z2 = 0 ∧ z3 = 0 ∧ z4 = 0 ∧ z5 = 0 ∧ z6 = 0 ∧ z7 = 0
          · rcases hall0 with ⟨hz1, hz2, hz3, hz4, hz5, hz6, hz7⟩
            omega
          · have hsq_ge : 1 ≤ z1 ^ 2 ∨ 1 ≤ z2 ^ 2 ∨ 1 ≤ z3 ^ 2 ∨ 1 ≤ z4 ^ 2 ∨
                1 ≤ z5 ^ 2 ∨ 1 ≤ z6 ^ 2 ∨ 1 ≤ z7 ^ 2 := by
              by_cases h1' : z1 ≠ 0; · exact Or.inl (hne_sq z1 h1')
              by_cases h2' : z2 ≠ 0; · exact Or.inr (Or.inl (hne_sq z2 h2'))
              by_cases h3' : z3 ≠ 0; · exact Or.inr (Or.inr (Or.inl (hne_sq z3 h3')))
              by_cases h4' : z4 ≠ 0; · exact Or.inr (Or.inr (Or.inr (Or.inl (hne_sq z4 h4'))))
              by_cases h5' : z5 ≠ 0; · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (hne_sq z5 h5')))))
              by_cases h6' : z6 ≠ 0; · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (hne_sq z6 h6'))))))
              by_cases h7' : z7 ≠ 0; · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (hne_sq z7 h7'))))))
              push Not at h1' h2' h3' h4' h5' h6' h7'
              exact absurd ⟨h1', h2', h3', h4', h5', h6', h7'⟩ hall0
            rcases hsq_ge with h | h | h | h | h | h | h <;>
              linarith only [h, sq_nonneg (1 - z0), sq_nonneg z1, sq_nonneg z2, sq_nonneg z3,
                sq_nonneg z4, sq_nonneg z5, sq_nonneg z6, sq_nonneg z7]
      have hscale : (2 - u 0) ^ 2 + (u 1) ^ 2 + (u 2) ^ 2 + (u 3) ^ 2 +
          (u 4) ^ 2 + (u 5) ^ 2 + (u 6) ^ 2 + (u 7) ^ 2 =
          4 * ((1 - z0) ^ 2 + z1 ^ 2 + z2 ^ 2 + z3 ^ 2 +
            z4 ^ 2 + z5 ^ 2 + z6 ^ 2 + z7 ^ 2) := by
        rw [h0, h1, h2, h3, h4, h5, h6, h7]; ring
      linarith only [hscale, hsum_ge1]
    · have h0 := hodd_sq (2 - u 0) (by omega)
      have h1 := hodd_sq (u 1) (by have := hpar 1; omega)
      have h2 := hodd_sq (u 2) (by have := hpar 2; omega)
      have h3 := hodd_sq (u 3) (by have := hpar 3; omega)
      have h4 := hodd_sq (u 4) (by have := hpar 4; omega)
      have h5 := hodd_sq (u 5) (by have := hpar 5; omega)
      have h6 := hodd_sq (u 6) (by have := hpar 6; omega)
      have h7 := hodd_sq (u 7) (by have := hpar 7; omega)
      linarith
  · simp only [vdistSq_zero, vnormSq, Fin.sum_univ_eight, e8DeepHole,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    norm_num

theorem e8_s2_global_optimality_and_deep_hole_cert :
    IsLatticeCosetPartition E8Lattice 2 e8Coset2 ∧
    (∀ w : Vec 8, IsE8 w → 1 ≤ vdistSq e8DeepHole w) ∧
    vdistSq e8DeepHole 0 = 1 ∧
    IsFD e8Coset2 e8s2AlcoveFD ∧
    avgDistSq e8s2AlcoveFD 0 = 195 / 64 ∧
    vnormSq (fdCentroid e8s2AlcoveFD) = (57 / 64 : ℝ) ^ 2 ∧
    vnormSq (fdCentroid e8s2AlcoveFD) = 3249 / 4096 ∧
    fdVar e8s2AlcoveFD = 9231 / 4096 ∧
    (9231 / 4096 : ℝ) < 19 / 8 ∧
    (19 / 8 : ℝ) < 195 / 64 ∧
    (∃ F : Vec 8 → ℝ, IsCosetEnergy e8Coset2 F ∧
      F 0 = 195 / 64 ∧ F e8DeepHole = 19 / 8 ∧ ∀ t : Vec 8, 9231 / 4096 ≤ F t) ∧
    (∀ R : Fin 256 → Vec 8, IsFD e8Coset2 R → 9231 / 4096 ≤ fdVar R) := by
  have hpart := e8Coset2_partition
  rcases e8_cosetEnergy_exists with ⟨F, hF⟩
  have hFD : IsFD e8Coset2 e8s2AlcoveFD := by
    intro k
    have hk := WeylBISECert.checkIndexed_getElem _ 0 WeylBISECert.e8s2AlcoveList
      WeylBISECert.e8s2Alcove_indexed_ok k.val (by rw [WeylBISECert.e8s2AlcoveList_len]; exact k.isLt)
    simp only [zero_add, Bool.and_eq_true, decide_eq_true_eq] at hk
    exact e8_vec8Z_in_coset k _ hk.1.1 hk.1.2
  have havg0 : avgDistSq e8s2AlcoveFD 0 = 195 / 64 := by
    unfold avgDistSq; rw [Fintype.card_fin]
    have hterm : ∀ k : Fin 256,
        vdistSq (e8s2AlcoveFD k) 0 =
          ((WeylBISECert.Vec8Z.normSq (WeylBISECert.e8s2AlcoveList[k.val]'(by
            rw [WeylBISECert.e8s2AlcoveList_len]; exact k.isLt)) : ℤ) : ℝ) / 4 := by
      intro k
      simp only [e8s2AlcoveFD, vdistSq_zero, vnormSq, vec8ZToHalfReal, Fin.sum_univ_eight,
        WeylBISECert.Vec8Z.normSq, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      push_cast; ring
    simp_rw [hterm, ← Finset.sum_div]
    rw [fin_sum_cast_eq WeylBISECert.Vec8Z.normSq WeylBISECert.e8s2AlcoveList
      WeylBISECert.e8s2AlcoveList_len, WeylBISECert.e8s2Alcove_sums.1]
    norm_num
  have hmu_sq : vnormSq (fdCentroid e8s2AlcoveFD) = 3249 / 4096 := by
    simp only [vnormSq, fdCentroid, Fintype.card_fin, Fin.sum_univ_eight]
    have hcoord : ∀ (proj : WeylBISECert.Vec8Z → ℤ) (idx : Fin 8),
        (∀ v : WeylBISECert.Vec8Z, vec8ZToHalfReal v idx = (proj v : ℝ) / 2) →
        (∑ k : Fin 256, e8s2AlcoveFD k idx) =
          ((WeylBISECert.sumInt proj WeylBISECert.e8s2AlcoveList : ℤ) : ℝ) / 2 := by
      intro proj idx hproj
      simp_rw [e8s2AlcoveFD, hproj, ← Finset.sum_div]
      rw [fin_sum_cast_eq proj WeylBISECert.e8s2AlcoveList WeylBISECert.e8s2AlcoveList_len]
    have hc0 := hcoord WeylBISECert.Vec8Z.x0 0 (fun _ => by simp [vec8ZToHalfReal])
    have hc1 := hcoord WeylBISECert.Vec8Z.x1 1 (fun _ => by simp [vec8ZToHalfReal])
    have hc2 := hcoord WeylBISECert.Vec8Z.x2 2 (fun _ => by simp [vec8ZToHalfReal])
    have hc3 := hcoord WeylBISECert.Vec8Z.x3 3 (fun _ => by simp [vec8ZToHalfReal])
    have hc4 := hcoord WeylBISECert.Vec8Z.x4 4 (fun _ => by simp [vec8ZToHalfReal])
    have hc5 := hcoord WeylBISECert.Vec8Z.x5 5 (fun _ => by simp [vec8ZToHalfReal])
    have hc6 := hcoord WeylBISECert.Vec8Z.x6 6 (fun _ => by simp [vec8ZToHalfReal])
    have hc7 := hcoord WeylBISECert.Vec8Z.x7 7 (fun _ => by simp [vec8ZToHalfReal])
    rw [hc0, hc1, hc2, hc3, hc4, hc5, hc6, hc7]
    rcases WeylBISECert.e8s2Alcove_sums with ⟨_, s0, s1, s2, s3, s4, s5, s6, s7⟩
    rw [s0, s1, s2, s3, s4, s5, s6, s7]
    norm_num
  have hmu_sq_57 : vnormSq (fdCentroid e8s2AlcoveFD) = (57 / 64 : ℝ) ^ 2 := by
    rw [hmu_sq]; norm_num
  have hvar : fdVar e8s2AlcoveFD = 9231 / 4096 := by
    have hpar := (fdVar_paraboloid_identity e8s2AlcoveFD 0).1
    have hzero : vnormSq (0 - fdCentroid e8s2AlcoveFD) = vnormSq (fdCentroid e8s2AlcoveFD) := by
      simp [vnormSq]
    rw [havg0, hzero, hmu_sq] at hpar
    linarith
  -- Apply the Affine Weyl Alcove Global Optimality Theorem to `2E_8 ⊂ E_8`
  have hroot_mem : ∀ k : Fin 9, e8WallRoot k ∈ E8Lattice.mem := by
    intro k; rw [mem_E8Lattice]; fin_cases k
    · exact ⟨![1, -1, -1, -1, -1, -1, -1, 1],
        fun i => by fin_cases i <;> simp [e8WallRoot] <;> norm_num,
        fun i => by fin_cases i <;> decide, by decide⟩
    · exact ⟨![2, 2, 0, 0, 0, 0, 0, 0],
        fun i => by fin_cases i <;> simp [e8WallRoot],
        fun i => by fin_cases i <;> decide, by decide⟩
    · exact ⟨![-2, 2, 0, 0, 0, 0, 0, 0],
        fun i => by fin_cases i <;> simp [e8WallRoot],
        fun i => by fin_cases i <;> decide, by decide⟩
    · exact ⟨![0, -2, 2, 0, 0, 0, 0, 0],
        fun i => by fin_cases i <;> simp [e8WallRoot],
        fun i => by fin_cases i <;> decide, by decide⟩
    · exact ⟨![0, 0, -2, 2, 0, 0, 0, 0],
        fun i => by fin_cases i <;> simp [e8WallRoot],
        fun i => by fin_cases i <;> decide, by decide⟩
    · exact ⟨![0, 0, 0, -2, 2, 0, 0, 0],
        fun i => by fin_cases i <;> simp [e8WallRoot],
        fun i => by fin_cases i <;> decide, by decide⟩
    · exact ⟨![0, 0, 0, 0, -2, 2, 0, 0],
        fun i => by fin_cases i <;> simp [e8WallRoot],
        fun i => by fin_cases i <;> decide, by decide⟩
    · exact ⟨![0, 0, 0, 0, 0, -2, 2, 0],
        fun i => by fin_cases i <;> simp [e8WallRoot],
        fun i => by fin_cases i <;> decide, by decide⟩
    · exact ⟨![0, 0, 0, 0, 0, 0, 2, 2],
        fun i => by fin_cases i <;> simp [e8WallRoot],
        fun i => by fin_cases i <;> decide, by decide⟩
  have hroot_n2 : ∀ k : Fin 9, vnormSq (e8WallRoot k) = 2 := by
    intro k; fin_cases k <;> simp [e8WallRoot, vnormSq, Fin.sum_univ_eight] <;> norm_num
  let pE8 : Vec 8 := ![0, 1 / 30, 2 / 30, 3 / 30, 4 / 30, 5 / 30, 6 / 30, 22 / 30]
  have hpE8 : ∀ k : Fin 9, e8WallOffset k < vdot pE8 (e8WallNormal k) := by
    intro k; fin_cases k <;>
      simp [pE8, e8WallNormal, e8WallOffset, e8WallRoot, e8WallSgn, e8WallK, vdot,
        Fin.sum_univ_eight] <;> norm_num
  have hopen_ne : (openAlcove e8WallNormal e8WallOffset).Nonempty := ⟨pE8, hpE8⟩
  have hn_pos : ∀ k : Fin 9, 0 < vnormSq (e8WallNormal k) := by
    intro k; unfold e8WallNormal; rw [vnormSq_smul, hroot_n2 k]
    fin_cases k <;> simp [e8WallSgn]
  have hnear : IsNearestOn e8Coset2 e8s2AlcoveFD (openAlcove e8WallNormal e8WallOffset) := by
    intro t ht k v hv
    have hk := WeylBISECert.checkIndexed_getElem _ 0 WeylBISECert.e8s2AlcoveList
      WeylBISECert.e8s2Alcove_indexed_ok k.val (by rw [WeylBISECert.e8s2AlcoveList_len]; exact k.isLt)
    simp only [zero_add, Bool.and_eq_true, decide_eq_true_eq] at hk
    have hs := inE8s2AlcoveBounds_sound _ hk.2 t ht
    exact e8_nearest_of_voronoi k (e8s2AlcoveFD k) t (hFD k) hs.1 hs.2 v hv
  have hrefl_same : ∀ k : Fin 9, ∀ x : Vec 8,
      reflectWall (e8WallNormal k) (e8WallOffset k) x =
        reflectWall (e8WallRoot k) (e8WallK k : ℝ) x := by
    intro k x
    unfold reflectWall e8WallNormal e8WallOffset
    rw [vdot_smul_right, vnormSq_smul]
    have hs2 : (e8WallSgn k) ^ 2 = 1 := by fin_cases k <;> simp [e8WallSgn]
    rw [hs2, one_mul]
    funext i; simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    fin_cases k <;> simp [e8WallSgn]
    ring
  have hwalls : ∀ k : Fin 9, ∃ t₀ : Vec 8, ∃ ε : ℝ,
      vdot t₀ (e8WallNormal k) = e8WallOffset k ∧ 0 < ε ∧
      t₀ + ε • e8WallNormal k ∈ openAlcove e8WallNormal e8WallOffset ∧
      F (reflectWall (e8WallNormal k) (e8WallOffset k) (t₀ + ε • e8WallNormal k)) =
        F (t₀ + ε • e8WallNormal k) := by
    intro k
    have hF_inv : ∀ x, F (reflectWall (e8WallNormal k) (e8WallOffset k) x) = F x := by
      intro x; rw [hrefl_same k x]
      exact (affine_root_reflection_preserves_cosetEnergy E8Lattice 2 e8Coset2 F hpart hF
        (e8WallRoot k) (hroot_mem k) (hroot_n2 k) (e8WallK k)).2.2 x
    -- Project `pE8` orthogonally onto wall `k`! Since `pE8` is deep inside, check `t₀ := pE8 - ε n_k`
    -- Wait: let `ε := (vdot pE8 (e8WallNormal k) - e8WallOffset k) / 2 > 0`, `t₀ := pE8 - ε • e8WallNormal k`!
    -- Then `vdot t₀ (e8WallNormal k) = e8WallOffset k` AND `t₀ + ε • e8WallNormal k = pE8 ∈ openAlcove`!!
    let ε : ℝ := (vdot pE8 (e8WallNormal k) - e8WallOffset k) / vnormSq (e8WallNormal k)
    let t₀ : Vec 8 := pE8 - ε • e8WallNormal k
    have hε : 0 < ε := div_pos (by linarith [hpE8 k]) (hn_pos k)
    have ht₀_eq : vdot t₀ (e8WallNormal k) = e8WallOffset k := by
      simp only [t₀, vdot_sub_left, vdot_smul_left, vdot_self, ε]
      have hne : vnormSq (e8WallNormal k) ≠ 0 := (hn_pos k).ne'
      field_simp [hne]; ring
    have hadd : t₀ + ε • e8WallNormal k = pE8 := by
      funext i; simp [t₀]
    refine ⟨t₀, ε, ht₀_eq, hε, ?_, hF_inv _⟩
    rw [hadd]
    exact hpE8
  have hfund : ∀ t : Vec 8, ∃ t' ∈ closedAlcove e8WallNormal e8WallOffset, F t = F t' :=
    orbit_covers_alcove E8Lattice 2 2 (by decide) e8Coset2 F hpart hF autL_E8_finite
      (fun v hv => by rw [mem_E8Lattice] at hv; rcases hv with ⟨w, hw, _, _⟩; exact ⟨w, fun i => by simpa using hw i⟩)
      e8WallRoot e8WallK e8WallSgn hroot_mem hroot_n2
      (fun k => by fin_cases k <;> simp [e8WallSgn])
      pE8 hpE8
  have hglob := affine_weyl_alcove_global_optimality e8Coset2 F hF
    e8WallNormal e8WallOffset hn_pos hopen_ne e8s2AlcoveFD hFD hnear hwalls hfund
  -- Exact `F 0 = 195 / 64` from `e8s2OrigList`
  let ROrig : Fin 256 → Vec 8 := fun k =>
    vec8ZToHalfReal (WeylBISECert.e8s2OrigList[k.val]'(by
      rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt))
  have hROrig_FD : IsFD e8Coset2 ROrig := by
    intro k
    have hk := WeylBISECert.checkIndexed_getElem _ 0 WeylBISECert.e8s2OrigList
      WeylBISECert.e8s2Orig_indexed_ok k.val (by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)
    simp only [zero_add, Bool.and_eq_true, decide_eq_true_eq] at hk
    exact e8_vec8Z_in_coset k _ hk.1.1 hk.1.2
  have hF0 : F 0 = 195 / 64 := by
    have hEq := cosetEnergy_eq_of_isNearest e8Coset2 F hF ROrig hROrig_FD 0 (fun k v hv => by
      have hk := WeylBISECert.checkIndexed_getElem _ 0 WeylBISECert.e8s2OrigList
        WeylBISECert.e8s2Orig_indexed_ok k.val (by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)
      simp only [zero_add, Bool.and_eq_true, decide_eq_true_eq] at hk
      have hs := inV2E8Int2_sound _ hk.2
      refine e8_nearest_of_voronoi k (ROrig k) 0 (hROrig_FD k) ?_ ?_ v hv
      · intro i j hij
        have heq : ∀ idx : Fin 8, (0 : Vec 8) idx - ROrig k idx =
            (![((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x0 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x1 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x2 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x3 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x4 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x5 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x6 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x7 : ℝ) / 2]) idx := by
          intro idx; fin_cases idx <;>
            simp [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
              fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
              fin8_mk_eq.2.2.2.2.2.2.2, ROrig, vec8ZToHalfReal, WeylBISECert.Vec8Z.neg] <;>
            ring
        rw [heq i, heq j]; exact hs.1 i j hij
      · intro σ hσ
        have heq : ∀ idx : Fin 8, (0 : Vec 8) idx - ROrig k idx =
            (![((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x0 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x1 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x2 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x3 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x4 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x5 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x6 : ℝ) / 2,
               ((WeylBISECert.e8s2OrigList[k.val]'(by rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)).neg.x7 : ℝ) / 2]) idx := by
          intro idx; fin_cases idx <;>
            simp [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
              fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
              fin8_mk_eq.2.2.2.2.2.2.2, ROrig, vec8ZToHalfReal, WeylBISECert.Vec8Z.neg] <;>
            ring
        simp_rw [heq]; exact hs.2 σ hσ)
    rw [hEq]
    unfold avgDistSq; rw [Fintype.card_fin]
    have hterm : ∀ k : Fin 256,
        vdistSq (ROrig k) 0 =
          ((WeylBISECert.Vec8Z.normSq (WeylBISECert.e8s2OrigList[k.val]'(by
            rw [WeylBISECert.e8s2OrigList_len]; exact k.isLt)) : ℤ) : ℝ) / 4 := by
      intro k
      simp only [ROrig, vdistSq_zero, vnormSq, vec8ZToHalfReal, Fin.sum_univ_eight,
        WeylBISECert.Vec8Z.normSq, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      push_cast; ring
    simp_rw [hterm, ← Finset.sum_div]
    rw [fin_sum_cast_eq WeylBISECert.Vec8Z.normSq WeylBISECert.e8s2OrigList
      WeylBISECert.e8s2OrigList_len, WeylBISECert.e8s2Orig_sumNormSq]
    norm_num
  -- Exact `F e8DeepHole = 19 / 8` from `e8s2DeepHoleList`
  let RDH : Fin 256 → Vec 8 := fun k =>
    vec8ZToHalfReal (WeylBISECert.e8s2DeepHoleList[k.val]'(by
      rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt))
  have hRDH_FD : IsFD e8Coset2 RDH := by
    intro k
    have hk := WeylBISECert.checkIndexed_getElem _ 0 WeylBISECert.e8s2DeepHoleList
      WeylBISECert.e8s2DeepHole_indexed_ok k.val
      (by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)
    simp only [zero_add, Bool.and_eq_true, decide_eq_true_eq] at hk
    exact e8_vec8Z_in_coset k _ hk.1.1 hk.1.2
  have hFDH : F e8DeepHole = 19 / 8 := by
    have hEq := cosetEnergy_eq_of_isNearest e8Coset2 F hF RDH hRDH_FD e8DeepHole (fun k v hv => by
      have hk := WeylBISECert.checkIndexed_getElem _ 0 WeylBISECert.e8s2DeepHoleList
        WeylBISECert.e8s2DeepHole_indexed_ok k.val
        (by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)
      simp only [zero_add, Bool.and_eq_true, decide_eq_true_eq] at hk
      have hs := inV2E8Int2_sound _ hk.2
      refine e8_nearest_of_voronoi k (RDH k) e8DeepHole (hRDH_FD k) ?_ ?_ v hv
      · intro i j hij
        have heq : ∀ idx : Fin 8, e8DeepHole idx - RDH k idx =
            (![((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x0 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x1 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x2 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x3 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x4 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x5 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x6 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x7 : ℝ) / 2]) idx := by
          intro idx; fin_cases idx <;>
            simp [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
              fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
              fin8_mk_eq.2.2.2.2.2.2.2, RDH, e8DeepHole, vec8ZToHalfReal, WeylBISECert.Vec8Z.dhDiff] <;>
            ring
        rw [heq i, heq j]; exact hs.1 i j hij
      · intro σ hσ
        have heq : ∀ idx : Fin 8, e8DeepHole idx - RDH k idx =
            (![((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x0 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x1 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x2 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x3 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x4 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x5 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x6 : ℝ) / 2,
               ((WeylBISECert.e8s2DeepHoleList[k.val]'(by rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)).dhDiff.x7 : ℝ) / 2]) idx := by
          intro idx; fin_cases idx <;>
            simp [fin8_mk_eq.1, fin8_mk_eq.2.1, fin8_mk_eq.2.2.1, fin8_mk_eq.2.2.2.1,
              fin8_mk_eq.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.1, fin8_mk_eq.2.2.2.2.2.2.1,
              fin8_mk_eq.2.2.2.2.2.2.2, RDH, e8DeepHole, vec8ZToHalfReal, WeylBISECert.Vec8Z.dhDiff] <;>
            ring
        simp_rw [heq]; exact hs.2 σ hσ)
    rw [hEq]
    unfold avgDistSq; rw [Fintype.card_fin]
    have hterm : ∀ k : Fin 256,
        vdistSq (RDH k) e8DeepHole =
          ((WeylBISECert.Vec8Z.distSqDeepHole (WeylBISECert.e8s2DeepHoleList[k.val]'(by
            rw [WeylBISECert.e8s2DeepHoleList_len]; exact k.isLt)) : ℤ) : ℝ) / 4 := by
      intro k
      simp only [RDH, e8DeepHole, vdistSq, vnormSq, vec8ZToHalfReal, Pi.sub_apply, Fin.sum_univ_eight,
        WeylBISECert.Vec8Z.distSqDeepHole, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      push_cast; ring
    simp_rw [hterm, ← Finset.sum_div]
    rw [fin_sum_cast_eq WeylBISECert.Vec8Z.distSqDeepHole WeylBISECert.e8s2DeepHoleList
      WeylBISECert.e8s2DeepHoleList_len, WeylBISECert.e8s2DeepHole_sumDistSq]
    norm_num
  refine ⟨hpart, e8DeepHole_dist_ge_one.1, e8DeepHole_dist_ge_one.2,
    hFD, havg0, hmu_sq_57, hmu_sq, hvar, by norm_num, by norm_num,
    ⟨F, hF, hF0, hFDH, ?_⟩, ?_⟩
  · intro t; rw [← hvar]; exact hglob.2.2.2.1 t
  · intro R hR; rw [← hvar]; exact hglob.2.2.2.2 R hR

/-! ### Group 1B-a: Construction-A Parity-Decoupling Bijection & BISE Diophantine Minimality -/

theorem constructionA_parity_decoupling_bijection {d q : ℕ}
    (C : Set (Fin d → ZMod 2)) [DecidablePred (· ∈ C)] :
    (∃ e : ConstructionABox C q ≃ {p : Fin d → ZMod 2 // p ∈ C} × (Fin d → Fin q),
      ∀ x : ConstructionABox C q, ∀ i : Fin d,
        (x.val i).val = ((e x).1.val i).val + 2 * ((e x).2 i).val) ∧
    Fintype.card (ConstructionABox C q) =
      Fintype.card {p : Fin d → ZMod 2 // p ∈ C} * q ^ d := by
  let toFun : ConstructionABox C q → {p : Fin d → ZMod 2 // p ∈ C} × (Fin d → Fin q) :=
    fun x =>
      (⟨fun i => ((x.val i).val : ZMod 2), x.property⟩,
       fun i => ⟨(x.val i).val / 2, by have := (x.val i).isLt; omega⟩)
  let invFun : {p : Fin d → ZMod 2 // p ∈ C} × (Fin d → Fin q) → ConstructionABox C q :=
    fun ⟨⟨p, hp⟩, u⟩ =>
      ⟨fun i => ⟨(p i).val + 2 * (u i).val, by
          have hp2 : (p i).val < 2 := ZMod.val_lt (p i)
          have huq : (u i).val < q := (u i).isLt
          omega⟩,
       by
        have hmod : (fun i : Fin d => (((p i).val + 2 * (u i).val : ℕ) : ZMod 2)) = p := by
          funext i
          push_cast
          have h2 : (2 : ZMod 2) = 0 := by decide
          rw [ZMod.natCast_zmod_val, h2, zero_mul, add_zero]
        rw [hmod]; exact hp⟩
  have hleft : Function.LeftInverse invFun toFun := by
    intro ⟨c, hc⟩
    apply Subtype.ext
    funext i
    apply Fin.ext
    simp only [invFun, toFun, ZMod.val_natCast]
    omega
  have hright : Function.RightInverse invFun toFun := by
    rintro ⟨⟨p, hp⟩, u⟩
    apply Prod.ext
    · apply Subtype.ext
      funext i
      simp only [toFun, invFun]
      push_cast
      have h2 : (2 : ZMod 2) = 0 := by decide
      rw [ZMod.natCast_zmod_val, h2, zero_mul, add_zero]
    · funext i
      apply Fin.ext
      simp only [toFun, invFun]
      have hp2 : (p i).val < 2 := ZMod.val_lt (p i)
      omega
  let e : ConstructionABox C q ≃ {p : Fin d → ZMod 2 // p ∈ C} × (Fin d → Fin q) :=
    ⟨toFun, invFun, hleft, hright⟩
  refine ⟨⟨e, ?_⟩, ?_⟩
  · intro x i
    simp only [e, toFun, Equiv.coe_fn_mk, ZMod.val_natCast]
    omega
  · rw [Fintype.card_congr e, Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin]

private lemma bise_rate_lb_of_range (q a b maxW : ℕ) (hq : 1 ≤ q) (_ha : 0 < a) (hb : 0 < b)
    (hcheck : WeylBISECert.checkBiseRange q a b maxW = true) :
    ∀ m W : ℕ, biseFeasible q m W → W ≤ maxW → ((a : ℚ) / (b : ℚ)) ≤ biseRate m W := by
  intro m W ⟨hm1, hW1, hpow⟩ hWmax
  have hcross : a * m ≤ b * W := by
    by_contra hlt
    push Not at hlt
    have hm_ge : b * W / a + 1 ≤ m := by
      by_contra hle
      have hml : m ≤ b * W / a := by omega
      have hmul : a * m ≤ a * (b * W / a) := Nat.mul_le_mul_left a hml
      have hdiv := Nat.div_add_mod (b * W) a
      omega
    have hpow_ge : q ^ (b * W / a + 1) ≤ q ^ m := Nat.pow_le_pow_right hq hm_ge
    have hstrict := WeylBISECert.checkBiseRange_sound q a b maxW hcheck W hW1 hWmax
    omega
  unfold biseRate
  have hmpos : (0 : ℚ) < (m : ℚ) := Nat.cast_pos.mpr (by omega)
  have hbpos : (0 : ℚ) < (b : ℚ) := Nat.cast_pos.mpr hb
  rw [div_le_div_iff₀ hbpos hmpos, mul_comm (W : ℚ) (b : ℚ)]
  exact_mod_cast hcross

theorem bise_diophantine_q3_unique_min :
    biseFeasible 3 5 8 ∧
    biseGpuLutBytes 3 5 8 = 512 ∧
    biseGpuLutBytes 3 5 8 ≤ 1024 ∧
    (∀ m W : ℕ, biseFeasible 3 m W → W ≤ 10 →
      (8 / 5 : ℚ) ≤ biseRate m W ∧ (biseRate m W = 8 / 5 ↔ m = 5 ∧ W = 8)) ∧
    (∀ m W : ℕ, biseFeasible 3 m W → W ≤ 26 → (8 / 5 : ℚ) ≤ biseRate m W) ∧
    biseFeasible 3 17 27 ∧
    biseRate 17 27 < 8 / 5 := by
  have hlb26 := bise_rate_lb_of_range 3 8 5 26 (by decide) (by decide) (by decide)
    WeylBISECert.bise_q3_bound_w26
  refine ⟨⟨by decide, by decide, WeylBISECert.bise_witnesses.1⟩,
    by decide, by decide, ?_, ?_,
    ⟨by decide, by decide, WeylBISECert.bise_witnesses.2.1⟩,
    by norm_num [biseRate]⟩
  · intro m W hfeas hW10
    have hle : (8 / 5 : ℚ) ≤ biseRate m W := by
      simpa using hlb26 m W hfeas (by omega)
    refine ⟨hle, ?_⟩
    constructor
    · intro heq
      unfold biseRate at heq
      have hmpos : (m : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (by have := hfeas.1; omega)
      have hmul : (W : ℚ) * 5 = 8 * (m : ℚ) := by field_simp [hmpos] at heq; linarith
      have hnat : W * 5 = 8 * m := by exact_mod_cast hmul
      have hW1 := hfeas.2.1
      omega
    · rintro ⟨rfl, rfl⟩; norm_num [biseRate]
  · intro m W hfeas hW26
    simpa using hlb26 m W hfeas hW26

theorem bise_diophantine_q5_unique_min :
    biseFeasible 5 3 7 ∧
    biseGpuLutBytes 5 3 7 = 256 ∧
    biseGpuLutBytes 5 3 7 ≤ 1024 ∧
    (∀ m W : ℕ, biseFeasible 5 m W → W ≤ 10 →
      (7 / 3 : ℚ) ≤ biseRate m W ∧ (biseRate m W = 7 / 3 ↔ m = 3 ∧ W = 7)) := by
  have hlb10 := bise_rate_lb_of_range 5 7 3 10 (by decide) (by decide) (by decide)
    WeylBISECert.bise_q5_bound_w10
  refine ⟨⟨by decide, by decide, WeylBISECert.bise_witnesses.2.2.1⟩,
    by decide, by decide, ?_⟩
  intro m W hfeas hW10
  have hle : (7 / 3 : ℚ) ≤ biseRate m W := by simpa using hlb10 m W hfeas hW10
  refine ⟨hle, ?_⟩
  constructor
  · intro heq
    unfold biseRate at heq
    have hmpos : (m : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (by have := hfeas.1; omega)
    have hmul : (W : ℚ) * 3 = 7 * (m : ℚ) := by field_simp [hmpos] at heq; linarith
    have hnat : W * 3 = 7 * m := by exact_mod_cast hmul
    have hW1 := hfeas.2.1
    omega
  · rintro ⟨rfl, rfl⟩; norm_num [biseRate]

theorem bise_diophantine_q7_no_beat_le_16 :
    (∀ m W : ℕ, biseFeasible 7 m W → W ≤ 16 → (3 : ℚ) ≤ biseRate m W) ∧
    biseFeasible 7 6 17 ∧
    biseRate 6 17 < 3 := by
  have hlb16 := bise_rate_lb_of_range 7 3 1 16 (by decide) (by decide) (by decide)
    WeylBISECert.bise_q7_bound_w16
  refine ⟨?_, ⟨by decide, by decide, WeylBISECert.bise_witnesses.2.2.2⟩, by norm_num [biseRate]⟩
  intro m W hfeas hW16
  simpa using hlb16 m W hfeas hW16

/-! ### Group 1C-alg: Exact Depth-3 `16D` `HiDM` Disjointness, `2^40` Cardinality & SRAM Budget -/

private lemma list_nodup_of_strictlyInc_map {α : Type*} (key : α → ℕ) (xs : List α)
    (h : WeylBISECert.strictlyIncNat (xs.map key) = true) : xs.Nodup := by
  rw [List.nodup_iff_injective_getElem]
  intro i j heq
  dsimp only at heq
  apply Fin.ext
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have hkl := WeylBISECert.strictlyIncNat_lt (xs.map key) h i.val j.val
      (by simp) (by simp) hlt
    simp only [List.getElem_map] at hkl
    rw [heq] at hkl
    exact Nat.lt_irrefl _ hkl
  · have hkl := WeylBISECert.strictlyIncNat_lt (xs.map key) h j.val i.val
      (by simp) (by simp) hgt
    simp only [List.getElem_map] at hkl
    rw [heq] at hkl
    exact Nat.lt_irrefl _ hkl

private lemma sum_toFinset_eq_sumNat {α : Type} [DecidableEq α] (f : α → ℕ) :
    ∀ (xs : List α), xs.Nodup → (∑ x ∈ xs.toFinset, f x) = WeylBISECert.sumNat f xs
  | [], _ => by simp [WeylBISECert.sumNat]
  | x :: xs, hnd => by
    rw [List.nodup_cons] at hnd
    have hnotin : x ∉ xs.toFinset := by simpa using hnd.1
    rw [List.toFinset_cons, Finset.sum_insert hnotin, sum_toFinset_eq_sumNat f xs hnd.2]
    rfl

theorem hidm_depth3_16d_exact_cardinality_and_sram {α : Type*} [DecidableEq α]
    (Shell : Fin 4 → Fin 8 → Finset α)
    (hdisj : ∀ c₁ c₂ : Fin 4, ∀ i₁ i₂ : Fin 8,
      (c₁, i₁) ≠ (c₂, i₂) → Disjoint (Shell c₁ i₁) (Shell c₂ i₂))
    (hcard : ∀ c : Fin 4, ∀ i : Fin 8, (Shell c i).card = WeylBISECert.hidmShSize i.val) :
    (∀ u₁ u₂ : Fin 9, u₁ ≠ u₂ → Disjoint (hidmSuperShell Shell u₁) (hidmSuperShell Shell u₂)) ∧
    (∀ u : Fin 9, (hidmSuperShell Shell u).card = 2 ^ WeylBISECert.hidmL1Bit u.val) ∧
    (hidmCodebook16 Shell).card = 2 ^ 40 ∧
    (∀ u : Fin 9,
      0 < WeylBISECert.hidmL1MinSz u.val ∧
      WeylBISECert.hidmL1MinSz u.val ∣ (hidmSuperShell Shell u).card ∧
      (∃ t ∈ WeylBISECert.hidmL1Schedule.getD u.val [],
        WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2 =
          WeylBISECert.hidmL1MinSz u.val) ∧
      (∀ t ∈ WeylBISECert.hidmL1Schedule.getD u.val [],
        WeylBISECert.hidmL1MinSz u.val ≤
          WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2 ∧
        WeylBISECert.hidmL1MinSz u.val ∣
          WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2)) ∧
    (0 < WeylBISECert.hidmL2MinSz ∧
      WeylBISECert.hidmL2MinSz = 2 ^ 32 ∧
      WeylBISECert.hidmL2MinSz ∣ (hidmCodebook16 Shell).card ∧
      (∃ p ∈ WeylBISECert.hidmL2Schedule,
        2 ^ WeylBISECert.hidmL1Bit p.1 * 2 ^ WeylBISECert.hidmL1Bit p.2 =
          WeylBISECert.hidmL2MinSz) ∧
      (∀ p ∈ WeylBISECert.hidmL2Schedule,
        WeylBISECert.hidmL2MinSz ≤
          2 ^ WeylBISECert.hidmL1Bit p.1 * 2 ^ WeylBISECert.hidmL1Bit p.2 ∧
        WeylBISECert.hidmL2MinSz ∣
          2 ^ WeylBISECert.hidmL1Bit p.1 * 2 ^ WeylBISECert.hidmL1Bit p.2)) ∧
    (WeylBISECert.hidmPtsPerGlue = 960 ∧
      8 ∣ WeylBISECert.hidmPtsPerGlue ∧
      WeylBISECert.hidmT1Entries = 352 ∧
      WeylBISECert.hidmT2Entries = 256 ∧
      WeylBISECert.hidmT1Bytes = 704 ∧
      WeylBISECert.hidmT2Bytes = 512 ∧
      WeylBISECert.hidmT1Bytes + WeylBISECert.hidmT2Bytes = 1216 ∧
      WeylBISECert.hidmL0HonestSignedBytes = 4080 ∧
      WeylBISECert.hidmTotalHonestBytes = 5296 ∧
      4096 < WeylBISECert.hidmTotalHonestBytes) := by
  have hL1_ok : ∀ u : Fin 9,
      let ts := WeylBISECert.hidmL1Schedule[u.val]'(by
        rw [WeylBISECert.hidmL1Schedule_len]; exact u.isLt)
      WeylBISECert.strictlyIncNat (ts.map WeylBISECert.hidmTripleKey) = true ∧
      (∀ t ∈ ts, t.1 < 4 ∧ t.2.1 < 8 ∧ t.2.2 < 8 ∧
        WeylBISECert.hidmL1Owner.getD (WeylBISECert.hidmTripleKey t) 9 = u.val) ∧
      WeylBISECert.sumNat (fun t => WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2) ts =
        2 ^ WeylBISECert.hidmL1Bit u.val := by
    intro u
    have hu := WeylBISECert.checkIndexed_getElem _ 0 WeylBISECert.hidmL1Schedule
      WeylBISECert.hidmL1_all_ok u.val (by rw [WeylBISECert.hidmL1Schedule_len]; exact u.isLt)
    simp only [zero_add, WeylBISECert.hidmCheckL1Super, Bool.and_eq_true, decide_eq_true_eq,
      List.all_eq_true] at hu
    refine ⟨hu.1.1, fun t ht => ?_, hu.2⟩
    have hmem := hu.1.2 t ht
    exact ⟨hmem.1.1.1, hmem.1.1.2, hmem.1.2, hmem.2⟩
  have htriple_disj : ∀ t₁ t₂ : ℕ × ℕ × ℕ,
      t₁.1 < 4 → t₁.2.1 < 8 → t₁.2.2 < 8 →
      t₂.1 < 4 → t₂.2.1 < 8 → t₂.2.2 < 8 →
      t₁ ≠ t₂ →
      Disjoint (hidmShellAt Shell t₁.1 t₁.2.1 ×ˢ hidmShellAt Shell t₁.1 t₁.2.2)
               (hidmShellAt Shell t₂.1 t₂.2.1 ×ˢ hidmShellAt Shell t₂.1 t₂.2.2) := by
    intro t₁ t₂ hc1 hi1 hj1 hc2 hi2 hj2 hne
    rw [Finset.disjoint_product]
    simp only [hidmShellAt, hc1, hi1, hj1, hc2, hi2, hj2, dite_true]
    by_cases h1 : (t₁.1, t₁.2.1) ≠ (t₂.1, t₂.2.1)
    · left
      apply hdisj
      intro heq; apply h1
      have hA := congrArg (fun p : Fin 4 × Fin 8 => p.1.val) heq
      have hB := congrArg (fun p : Fin 4 × Fin 8 => p.2.val) heq
      exact Prod.ext hA hB
    · right
      push Not at h1
      apply hdisj
      intro heq; apply hne
      have hA := congrArg Prod.fst h1
      have hB := congrArg Prod.snd h1
      have hC := congrArg (fun p : Fin 4 × Fin 8 => p.2.val) heq
      exact Prod.ext hA (Prod.ext hB hC)
  have hsuper_disj : ∀ u₁ u₂ : Fin 9, u₁ ≠ u₂ →
      Disjoint (hidmSuperShell Shell u₁) (hidmSuperShell Shell u₂) := by
    intro u₁ u₂ hne
    unfold hidmSuperShell
    rw [Finset.disjoint_biUnion_left]
    intro t₁ ht₁
    rw [Finset.disjoint_biUnion_right]
    intro t₂ ht₂
    have hm1 := (hL1_ok u₁).2.1 t₁ (List.mem_toFinset.mp ht₁)
    have hm2 := (hL1_ok u₂).2.1 t₂ (List.mem_toFinset.mp ht₂)
    have htne : t₁ ≠ t₂ := by
      intro heq; subst heq
      have : u₁.val = u₂.val := by rw [← hm1.2.2.2, hm2.2.2.2]
      exact hne (Fin.ext this)
    exact htriple_disj t₁ t₂ hm1.1 hm1.2.1 hm1.2.2.1 hm2.1 hm2.2.1 hm2.2.2.1 htne
  have hsuper_card : ∀ u : Fin 9,
      (hidmSuperShell Shell u).card = 2 ^ WeylBISECert.hidmL1Bit u.val := by
    intro u
    unfold hidmSuperShell
    set ts := WeylBISECert.hidmL1Schedule[u.val]'(by
      rw [WeylBISECert.hidmL1Schedule_len]; exact u.isLt)
    have hpw : (ts.toFinset : Set (ℕ × ℕ × ℕ)).PairwiseDisjoint
        (fun t => hidmShellAt Shell t.1 t.2.1 ×ˢ hidmShellAt Shell t.1 t.2.2) := by
      intro t₁ ht₁ t₂ ht₂ hne
      have hm1 := (hL1_ok u).2.1 t₁ (List.mem_toFinset.mp ht₁)
      have hm2 := (hL1_ok u).2.1 t₂ (List.mem_toFinset.mp ht₂)
      exact htriple_disj t₁ t₂ hm1.1 hm1.2.1 hm1.2.2.1 hm2.1 hm2.2.1 hm2.2.2.1 hne
    rw [Finset.card_biUnion hpw]
    have hterm : ∀ t ∈ ts.toFinset,
        (hidmShellAt Shell t.1 t.2.1 ×ˢ hidmShellAt Shell t.1 t.2.2).card =
          WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2 := by
      intro t ht
      have hm := (hL1_ok u).2.1 t (List.mem_toFinset.mp ht)
      rw [Finset.card_product]
      simp only [hidmShellAt, hm.1, hm.2.1, hm.2.2.1, dite_true, hcard]
    rw [Finset.sum_congr rfl hterm]
    have hnd : ts.Nodup := list_nodup_of_strictlyInc_map WeylBISECert.hidmTripleKey ts (hL1_ok u).1
    rw [sum_toFinset_eq_sumNat _ ts hnd]
    exact (hL1_ok u).2.2
  have hcb_card : (hidmCodebook16 Shell).card = 2 ^ 40 := by
    unfold hidmCodebook16
    have hL2_bounds : ∀ p ∈ WeylBISECert.hidmL2Schedule, p.1 < 9 ∧ p.2 < 9 := by
      intro p hp
      have hb := List.all_eq_true.mp WeylBISECert.hidmL2_bounds p hp
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hb
      exact ⟨hb.1.1, hb.1.2⟩
    have hpw : (WeylBISECert.hidmL2Schedule.toFinset : Set (ℕ × ℕ)).PairwiseDisjoint
        (fun p => if hu : p.1 < 9 then if hv : p.2 < 9 then
          hidmSuperShell Shell ⟨p.1, hu⟩ ×ˢ hidmSuperShell Shell ⟨p.2, hv⟩ else ∅ else ∅) := by
      intro p₁ hp₁ p₂ hp₂ hne
      have hb1 := hL2_bounds p₁ (List.mem_toFinset.mp hp₁)
      have hb2 := hL2_bounds p₂ (List.mem_toFinset.mp hp₂)
      simp only [Function.onFun, hb1.1, hb1.2, hb2.1, hb2.2, dite_true]
      rw [Finset.disjoint_product]
      by_cases h1 : p₁.1 ≠ p₂.1
      · left; exact hsuper_disj ⟨p₁.1, hb1.1⟩ ⟨p₂.1, hb2.1⟩ (fun h => h1 (congrArg Fin.val h))
      · right
        push Not at h1
        have h2 : p₁.2 ≠ p₂.2 := fun heq => hne (Prod.ext h1 heq)
        exact hsuper_disj ⟨p₁.2, hb1.2⟩ ⟨p₂.2, hb2.2⟩ (fun h => h2 (congrArg Fin.val h))
    rw [Finset.card_biUnion hpw]
    have hterm : ∀ p ∈ WeylBISECert.hidmL2Schedule.toFinset,
        (if hu : p.1 < 9 then if hv : p.2 < 9 then
          hidmSuperShell Shell ⟨p.1, hu⟩ ×ˢ hidmSuperShell Shell ⟨p.2, hv⟩ else ∅ else ∅).card =
          2 ^ WeylBISECert.hidmL1Bit p.1 * 2 ^ WeylBISECert.hidmL1Bit p.2 := by
      intro p hp
      have hb := hL2_bounds p (List.mem_toFinset.mp hp)
      simp only [hb.1, hb.2, dite_true, Finset.card_product, hsuper_card]
    rw [Finset.sum_congr rfl hterm]
    have hnd : WeylBISECert.hidmL2Schedule.Nodup :=
      list_nodup_of_strictlyInc_map WeylBISECert.hidmPairKey WeylBISECert.hidmL2Schedule
        WeylBISECert.hidmL2_strictlyInc
    rw [sum_toFinset_eq_sumNat _ WeylBISECert.hidmL2Schedule hnd]
    exact WeylBISECert.hidmL2_total_card
  have hL1_div : ∀ u : Fin 9,
      0 < WeylBISECert.hidmL1MinSz u.val ∧
      WeylBISECert.hidmL1MinSz u.val ∣ (hidmSuperShell Shell u).card ∧
      (∃ t ∈ WeylBISECert.hidmL1Schedule.getD u.val [],
        WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2 =
          WeylBISECert.hidmL1MinSz u.val) ∧
      (∀ t ∈ WeylBISECert.hidmL1Schedule.getD u.val [],
        WeylBISECert.hidmL1MinSz u.val ≤
          WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2 ∧
        WeylBISECert.hidmL1MinSz u.val ∣
          WeylBISECert.hidmShSize t.2.1 * WeylBISECert.hidmShSize t.2.2) := by
    intro u
    have hlt : u.val < WeylBISECert.hidmL1Schedule.length := by
      rw [WeylBISECert.hidmL1Schedule_len]; exact u.isLt
    have hgetD : WeylBISECert.hidmL1Schedule.getD u.val [] = WeylBISECert.hidmL1Schedule[u.val]'hlt := by
      fin_cases u <;> rfl
    have hu := WeylBISECert.checkIndexed_getElem _ 0 WeylBISECert.hidmL1Schedule
      WeylBISECert.hidmL1_div_ok u.val hlt
    simp only [zero_add, WeylBISECert.hidmCheckL1Div, Bool.and_eq_true, decide_eq_true_eq,
      List.any_eq_true, List.all_eq_true] at hu
    rw [hsuper_card u, hgetD]
    refine ⟨hu.1.1.1, Nat.dvd_of_mod_eq_zero hu.1.1.2, hu.1.2, fun t ht => ?_⟩
    have hm := hu.2 t ht
    exact ⟨hm.1, Nat.dvd_of_mod_eq_zero hm.2⟩
  have hL2_div :
      0 < WeylBISECert.hidmL2MinSz ∧
      WeylBISECert.hidmL2MinSz = 2 ^ 32 ∧
      WeylBISECert.hidmL2MinSz ∣ (hidmCodebook16 Shell).card ∧
      (∃ p ∈ WeylBISECert.hidmL2Schedule,
        2 ^ WeylBISECert.hidmL1Bit p.1 * 2 ^ WeylBISECert.hidmL1Bit p.2 =
          WeylBISECert.hidmL2MinSz) ∧
      (∀ p ∈ WeylBISECert.hidmL2Schedule,
        WeylBISECert.hidmL2MinSz ≤
          2 ^ WeylBISECert.hidmL1Bit p.1 * 2 ^ WeylBISECert.hidmL1Bit p.2 ∧
        WeylBISECert.hidmL2MinSz ∣
          2 ^ WeylBISECert.hidmL1Bit p.1 * 2 ^ WeylBISECert.hidmL1Bit p.2) := by
    rcases WeylBISECert.hidmL2_div_ok with ⟨hpos, hmin, htot, hmod, hany, hall⟩
    rw [hcb_card, ← htot]
    refine ⟨hpos, hmin, Nat.dvd_of_mod_eq_zero hmod, ?_, ?_⟩
    · simp only [List.any_eq_true, decide_eq_true_eq] at hany
      exact hany
    · intro p hp
      have hm := List.all_eq_true.mp hall p hp
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hm
      exact ⟨hm.1, Nat.dvd_of_mod_eq_zero hm.2⟩
  rcases WeylBISECert.hidm_sram_budget with
    ⟨hpts, hpts8, ht1e, ht2e, ht1b, ht2b, ht12, hl0b, htotb, hgt4k⟩
  exact ⟨hsuper_disj, hsuper_card, hcb_card, hL1_div, hL2_div,
    ⟨hpts, Nat.dvd_of_mod_eq_zero hpts8, ht1e, ht2e, ht1b, ht2b, ht12, hl0b, htotb, hgt4k⟩⟩

private lemma mem_hidmCodebook16_iff {α : Type*} [DecidableEq α]
    (Shell : Fin 4 → Fin 8 → Finset α) (q : (α × α) × (α × α)) :
    q ∈ hidmCodebook16 Shell ↔
      ∃ p ∈ WeylBISECert.hidmL2Schedule, ∃ (hu : p.1 < 9) (hv : p.2 < 9),
        (∃ t₁ ∈ WeylBISECert.hidmL1Schedule[p.1]'(by rw [WeylBISECert.hidmL1Schedule_len]; exact hu),
          q.1.1 ∈ hidmShellAt Shell t₁.1 t₁.2.1 ∧ q.1.2 ∈ hidmShellAt Shell t₁.1 t₁.2.2) ∧
        (∃ t₂ ∈ WeylBISECert.hidmL1Schedule[p.2]'(by rw [WeylBISECert.hidmL1Schedule_len]; exact hv),
          q.2.1 ∈ hidmShellAt Shell t₂.1 t₂.2.1 ∧ q.2.2 ∈ hidmShellAt Shell t₂.1 t₂.2.2) := by
  simp only [hidmCodebook16, hidmSuperShell, Finset.mem_biUnion, List.mem_toFinset]
  constructor
  · rintro ⟨p, hp, hq⟩
    by_cases hu : p.1 < 9
    · by_cases hv : p.2 < 9
      · simp only [hu, hv, dite_true, Finset.mem_product, Finset.mem_biUnion,
          List.mem_toFinset] at hq
        exact ⟨p, hp, hu, hv, hq⟩
      · simp [hu, hv] at hq
    · simp [hu] at hq
  · rintro ⟨p, hp, hu, hv, h1, h2⟩
    refine ⟨p, hp, ?_⟩
    simp only [hu, hv, dite_true, Finset.mem_product, Finset.mem_biUnion, List.mem_toFinset]
    exact ⟨h1, h2⟩

private noncomputable def glueBase : Fin 4 → Vec 4
  | ⟨0, _⟩ => ![0, 0, 0, 0]
  | ⟨1, _⟩ => ![1, 0, 0, 0]
  | ⟨2, _⟩ => ![(1 : ℝ) / 2, (1 : ℝ) / 2, (1 : ℝ) / 2, (1 : ℝ) / 2]
  | ⟨3, _⟩ => ![-(1 : ℝ) / 2, (1 : ℝ) / 2, (1 : ℝ) / 2, (1 : ℝ) / 2]

private noncomputable def gluePt (c : Fin 4) (k : ℕ) : Vec 4 :=
  fun i => glueBase c i + if i = 0 then 2 * (k : ℝ) else 0

private lemma gluePt_inj (c : Fin 4) : Function.Injective (gluePt c) := by
  intro k₁ k₂ h
  have h0 := congrFun h 0
  simp only [gluePt, ite_true] at h0
  have hreal : (k₁ : ℝ) = (k₂ : ℝ) := by linarith
  exact_mod_cast hreal

private lemma gluePt_mem (c : Fin 4) (k : ℕ) : gluePt c k ∈ d4GlueCoset c := by
  fin_cases c
  · refine ⟨![4 * (k : ℤ), 0, 0, 0], ?_, ?_, ?_⟩
    · intro i; fin_cases i
      · simp [fin4_mk_eq.1, gluePt, glueBase]; ring
      · simp [fin4_mk_eq.2.1, gluePt, glueBase]
      · simp [fin4_mk_eq.2.2.1, gluePt, glueBase]
      · simp [fin4_mk_eq.2.2.2, gluePt, glueBase]
    · intro i; fin_cases i
      · simp [fin4_mk_eq.1, int_emod_eq]; omega
      · simp [fin4_mk_eq.2.1, int_emod_eq]
      · simp [fin4_mk_eq.2.2.1, int_emod_eq]
      · simp [fin4_mk_eq.2.2.2, int_emod_eq]
    · rw [Fin.sum_univ_four]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, int_emod_eq]; omega
  · refine ⟨![4 * (k : ℤ) + 2, 0, 0, 0], ?_, ?_, ?_⟩
    · intro i; fin_cases i
      · simp [fin4_mk_eq.1, gluePt, glueBase]; ring
      · simp [fin4_mk_eq.2.1, gluePt, glueBase]
      · simp [fin4_mk_eq.2.2.1, gluePt, glueBase]
      · simp [fin4_mk_eq.2.2.2, gluePt, glueBase]
    · intro i; fin_cases i
      · simp [fin4_mk_eq.1, int_emod_eq]; omega
      · simp [fin4_mk_eq.2.1, int_emod_eq]
      · simp [fin4_mk_eq.2.2.1, int_emod_eq]
      · simp [fin4_mk_eq.2.2.2, int_emod_eq]
    · rw [Fin.sum_univ_four]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, int_emod_eq]; omega
  · refine ⟨![4 * (k : ℤ) + 1, 1, 1, 1], ?_, ?_, ?_⟩
    · intro i; fin_cases i
      · simp [fin4_mk_eq.1, gluePt, glueBase]; ring
      · simp [fin4_mk_eq.2.1, gluePt, glueBase]
      · simp [fin4_mk_eq.2.2.1, gluePt, glueBase]
      · simp [fin4_mk_eq.2.2.2, gluePt, glueBase]
    · intro i; fin_cases i
      · simp [fin4_mk_eq.1, int_emod_eq]; omega
      · simp [fin4_mk_eq.2.1, int_emod_eq]
      · simp [fin4_mk_eq.2.2.1, int_emod_eq]
      · simp [fin4_mk_eq.2.2.2, int_emod_eq]
    · rw [Fin.sum_univ_four]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, int_emod_eq]; omega
  · refine ⟨![4 * (k : ℤ) - 1, 1, 1, 1], ?_, ?_, ?_⟩
    · intro i; fin_cases i
      · simp [fin4_mk_eq.1, gluePt, glueBase]; ring
      · simp [fin4_mk_eq.2.1, gluePt, glueBase]
      · simp [fin4_mk_eq.2.2.1, gluePt, glueBase]
      · simp [fin4_mk_eq.2.2.2, gluePt, glueBase]
    · intro i; fin_cases i
      · simp [fin4_mk_eq.1, int_emod_eq]; omega
      · simp [fin4_mk_eq.2.1, int_emod_eq]
      · simp [fin4_mk_eq.2.2.1, int_emod_eq]
      · simp [fin4_mk_eq.2.2.2, int_emod_eq]
    · rw [Fin.sum_univ_four]
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, int_emod_eq]; omega

private def hidmOff : Fin 8 → ℕ
  | ⟨0, _⟩ => 0
  | ⟨1, _⟩ => 32
  | ⟨2, _⟩ => 64
  | ⟨3, _⟩ => 128
  | ⟨4, _⟩ => 192
  | ⟨5, _⟩ => 320
  | ⟨6, _⟩ => 448
  | ⟨7, _⟩ => 704

private noncomputable def hidmWitnessShell (c : Fin 4) (i : Fin 8) : Finset (Vec 4) :=
  (Finset.Ico (hidmOff i) (hidmOff i + WeylBISECert.hidmShSize i.val)).map
    ⟨gluePt c, gluePt_inj c⟩

private lemma hidm_e8_map_witness
    (Shell : Fin 4 → Fin 8 → Finset (Vec 4))
    (hdisj : ∀ c₁ c₂ : Fin 4, ∀ i₁ i₂ : Fin 8,
      (c₁, i₁) ≠ (c₂, i₂) → Disjoint (Shell c₁ i₁) (Shell c₂ i₂))
    (hcard : ∀ c : Fin 4, ∀ i : Fin 8, (Shell c i).card = WeylBISECert.hidmShSize i.val)
    (hconcat16_inj : Function.Injective (fun q : (Vec 4 × Vec 4) × (Vec 4 × Vec 4) =>
      (concat44 q.1.1 q.1.2, concat44 q.2.1 q.2.2)))
    (hcb_e8 : ∀ (inst : DecidableEq (Vec 4)), ∀ q ∈ @hidmCodebook16 (Vec 4) inst Shell,
      IsE8 (concat44 q.1.1 q.1.2) ∧ IsE8 (concat44 q.2.1 q.2.2)) :
    ∃ S : Finset (Vec 8 × Vec 8),
      S.card = 2 ^ 40 ∧
      (∀ w ∈ S, IsE8 w.1 ∧ IsE8 w.2) ∧
      (∀ [DecidableEq (Vec 4)], ∀ w : Vec 8 × Vec 8,
        w ∈ S ↔ ∃ q ∈ hidmCodebook16 Shell,
          w = (concat44 q.1.1 q.1.2, concat44 q.2.1 q.2.2)) := by
  let dec0 : DecidableEq (Vec 4) := Classical.decEq (Vec 4)
  let emb16 : ((Vec 4 × Vec 4) × (Vec 4 × Vec 4)) ↪ (Vec 8 × Vec 8) :=
    ⟨fun q => (concat44 q.1.1 q.1.2, concat44 q.2.1 q.2.2), hconcat16_inj⟩
  let S : Finset (Vec 8 × Vec 8) := (@hidmCodebook16 (Vec 4) dec0 Shell).map emb16
  refine ⟨S, ?_, ?_, ?_⟩
  · rw [Finset.card_map]
    exact (@hidm_depth3_16d_exact_cardinality_and_sram (Vec 4) dec0 Shell hdisj hcard).2.2.1
  · intro w hw
    simp only [S, emb16, Finset.mem_map, Function.Embedding.coeFn_mk] at hw
    rcases hw with ⟨q, hq, rfl⟩
    exact hcb_e8 dec0 q hq
  · intro inst w
    simp only [S, emb16, Finset.mem_map, Function.Embedding.coeFn_mk]
    constructor
    · rintro ⟨q, hq, rfl⟩
      exact ⟨q, (@mem_hidmCodebook16_iff (Vec 4) inst Shell q).mpr
        ((@mem_hidmCodebook16_iff (Vec 4) dec0 Shell q).mp hq), rfl⟩
    · rintro ⟨q, hq, rfl⟩
      exact ⟨q, (@mem_hidmCodebook16_iff (Vec 4) dec0 Shell q).mpr
        ((@mem_hidmCodebook16_iff (Vec 4) inst Shell q).mp hq), rfl⟩

theorem hidm_e8_glue_embedding_and_witness :
    (∀ c₁ c₂ : Fin 4, ∀ v : Vec 4,
      v ∈ d4GlueCoset c₁ → v ∈ d4GlueCoset c₂ → c₁ = c₂) ∧
    (∀ x y : Vec 4,
      IsE8 (concat44 x y) ↔ ∃ c : Fin 4, x ∈ d4GlueCoset c ∧ y ∈ d4GlueCoset c) ∧
    (∀ a : Fin 4 → ℤ, (∀ i : Fin 4, a i % 2 = 1) →
      let pt : (Fin 4 → Bool) → Vec 4 := fun σ i => (signBool (σ i) * (a i : ℝ)) / 2
      Function.Injective pt ∧
      (Finset.univ.filter (fun σ : Fin 4 → Bool =>
        (∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 0)).card = 8 ∧
      (Finset.univ.filter (fun σ : Fin 4 → Bool =>
        (∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 2)).card = 8 ∧
      (∀ σ : Fin 4 → Bool,
        ((∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 0 ↔ pt σ ∈ d4GlueCoset 2) ∧
        ((∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 2 ↔ pt σ ∈ d4GlueCoset 3))) ∧
    Function.Injective (fun q : (Vec 4 × Vec 4) × (Vec 4 × Vec 4) =>
      (concat44 q.1.1 q.1.2, concat44 q.2.1 q.2.2)) ∧
    (∀ [DecidableEq (Vec 4)] (Shell : Fin 4 → Fin 8 → Finset (Vec 4)),
      (∀ c : Fin 4, ∀ i : Fin 8, ∀ v ∈ Shell c i, v ∈ d4GlueCoset c) →
      (∀ c : Fin 4, ∀ i₁ i₂ : Fin 8, i₁ ≠ i₂ → Disjoint (Shell c i₁) (Shell c i₂)) →
      (∀ c₁ c₂ : Fin 4, ∀ i₁ i₂ : Fin 8,
        (c₁, i₁) ≠ (c₂, i₂) → Disjoint (Shell c₁ i₁) (Shell c₂ i₂)) ∧
      (∀ u : Fin 9, ∀ p ∈ hidmSuperShell Shell u, IsE8 (concat44 p.1 p.2)) ∧
      (∀ q ∈ hidmCodebook16 Shell,
        IsE8 (concat44 q.1.1 q.1.2) ∧ IsE8 (concat44 q.2.1 q.2.2))) ∧
    (∃ Shell : Fin 4 → Fin 8 → Finset (Vec 4),
      (∀ c : Fin 4, ∀ i : Fin 8, ∀ v ∈ Shell c i, v ∈ d4GlueCoset c) ∧
      (∀ c₁ c₂ : Fin 4, ∀ i₁ i₂ : Fin 8,
        (c₁, i₁) ≠ (c₂, i₂) → Disjoint (Shell c₁ i₁) (Shell c₂ i₂)) ∧
      (∀ c : Fin 4, ∀ i : Fin 8, (Shell c i).card = WeylBISECert.hidmShSize i.val) ∧
      (∃ S : Finset (Vec 8 × Vec 8),
        S.card = 2 ^ 40 ∧
        (∀ w ∈ S, IsE8 w.1 ∧ IsE8 w.2) ∧
        (∀ [DecidableEq (Vec 4)], ∀ w : Vec 8 × Vec 8,
          w ∈ S ↔ ∃ q ∈ hidmCodebook16 Shell,
            w = (concat44 q.1.1 q.1.2, concat44 q.2.1 q.2.2)))) := by
  have hglue_disj : ∀ c₁ c₂ : Fin 4, ∀ v : Vec 4,
      v ∈ d4GlueCoset c₁ → v ∈ d4GlueCoset c₂ → c₁ = c₂ := by
    rintro c₁ c₂ v ⟨w₁, hw₁, hp₁, hs₁⟩ ⟨w₂, hw₂, hp₂, hs₂⟩
    have hweq : w₁ = w₂ := by
      funext i
      have h : (w₁ i : ℝ) / 2 = (w₂ i : ℝ) / 2 := by rw [← hw₁ i, hw₂ i]
      have h' : (w₁ i : ℝ) = (w₂ i : ℝ) := by linarith
      exact_mod_cast h'
    subst hweq
    have hdiv : ((c₁.val / 2 : ℕ) : ℤ) = ((c₂.val / 2 : ℕ) : ℤ) := by rw [← hp₁ 0, hp₂ 0]
    have hmod : ((2 * (c₁.val % 2) : ℕ) : ℤ) = ((2 * (c₂.val % 2) : ℕ) : ℤ) := by
      rw [← hs₁, hs₂]
    have h1 : c₁.val / 2 = c₂.val / 2 := by exact_mod_cast hdiv
    have h2 : 2 * (c₁.val % 2) = 2 * (c₂.val % 2) := by exact_mod_cast hmod
    exact Fin.ext (by have := c₁.isLt; have := c₂.isLt; omega)
  have hglue_iff : ∀ x y : Vec 4,
      IsE8 (concat44 x y) ↔ ∃ c : Fin 4, x ∈ d4GlueCoset c ∧ y ∈ d4GlueCoset c := by
    intro x y
    constructor
    · rintro ⟨w, hw, hpar, hsum4⟩
      let wx : Fin 4 → ℤ := fun i => w ⟨i.val, by omega⟩
      let wy : Fin 4 → ℤ := fun i => w ⟨i.val + 4, by omega⟩
      simp only [int_emod_eq] at hpar hsum4
      have hwx_par : ∀ i : Fin 4, wx i % 2 = w 0 % 2 := fun i => hpar ⟨i.val, by omega⟩
      have hwy_par : ∀ i : Fin 4, wy i % 2 = w 0 % 2 := fun i => hpar ⟨i.val + 4, by omega⟩
      have hsum_split : (∑ i : Fin 8, w i) = (∑ i : Fin 4, wx i) + (∑ i : Fin 4, wy i) := by
        rw [Fin.sum_univ_eight, Fin.sum_univ_four, Fin.sum_univ_four]
        change w 0 + w 1 + w 2 + w 3 + w 4 + w 5 + w 6 + w 7 =
          (w 0 + w 1 + w 2 + w 3) + (w 4 + w 5 + w 6 + w 7)
        ring
      have hsx_even : (∑ i : Fin 4, wx i) % 2 = 0 := by
        rw [Fin.sum_univ_four]
        have := hwx_par 0; have := hwx_par 1; have := hwx_par 2; have := hwx_par 3
        omega
      let p : ℕ := (w 0 % 2).toNat
      let q : ℕ := ((∑ i : Fin 4, wx i) % 4 / 2).toNat
      have hp_lt : p < 2 := by omega
      have hq_lt : q < 2 := by omega
      have hp_eq : (p : ℤ) = w 0 % 2 := by omega
      have hqx_eq : ((2 * q : ℕ) : ℤ) = (∑ i : Fin 4, wx i) % 4 := by omega
      have hqy_eq : ((2 * q : ℕ) : ℤ) = (∑ i : Fin 4, wy i) % 4 := by omega
      let c : Fin 4 := ⟨2 * p + q, by omega⟩
      have hc_div : c.val / 2 = p := by simp only [c]; omega
      have hc_mod : c.val % 2 = q := by simp only [c]; omega
      refine ⟨c, ?_, ?_⟩
      · refine ⟨wx, ?_, ?_, ?_⟩
        · intro i
          have hi := hw ⟨i.val, by omega⟩
          simp only [concat44, i.isLt, dite_true, Fin.eta] at hi
          exact hi
        · intro i; rw [hc_div]; simp only [int_emod_eq, hwx_par i, hp_eq]
        · rw [hc_mod]; simp only [int_emod_eq, hqx_eq]
      · refine ⟨wy, ?_, ?_, ?_⟩
        · intro i
          have hi := hw ⟨i.val + 4, by omega⟩
          have hnot : ¬ (i.val + 4 < 4) := by omega
          simp only [concat44, hnot, dite_false] at hi
          have heta : (⟨i.val + 4 - 4, by omega⟩ : Fin 4) = i :=
            Fin.ext (Nat.add_sub_cancel i.val 4)
          rw [heta] at hi
          exact hi
        · intro i; rw [hc_div]; simp only [int_emod_eq, hwy_par i, hp_eq]
        · rw [hc_mod]; simp only [int_emod_eq, hqy_eq]
    · rintro ⟨c, ⟨wx, hwx, hpx, hsx⟩, ⟨wy, hwy, hpy, hsy⟩⟩
      let w : Fin 8 → ℤ := fun i => if h : i.val < 4 then wx ⟨i.val, h⟩ else wy ⟨i.val - 4, by omega⟩
      refine ⟨w, ?_, ?_, ?_⟩
      · intro i
        by_cases h : i.val < 4
        · simp only [concat44, w, h, dite_true, hwx]
        · simp only [concat44, w, h, dite_false, hwy]
      · intro i
        have hw0 : (w 0).emod 2 = ((c.val / 2 : ℕ) : ℤ) := by
          simp only [w, Fin.val_zero, show (0 : ℕ) < 4 by decide, dite_true]; exact hpx 0
        rw [hw0]
        by_cases h : i.val < 4
        · simp only [w, h, dite_true]; exact hpx _
        · simp only [w, h, dite_false]; exact hpy _
      · have hsum_split : (∑ i : Fin 8, w i) = (∑ i : Fin 4, wx i) + (∑ i : Fin 4, wy i) := by
          rw [Fin.sum_univ_eight, Fin.sum_univ_four, Fin.sum_univ_four]
          change wx 0 + wx 1 + wx 2 + wx 3 + wy 0 + wy 1 + wy 2 + wy 3 =
            (wx 0 + wx 1 + wx 2 + wx 3) + (wy 0 + wy 1 + wy 2 + wy 3)
          ring
        rw [hsum_split]
        simp only [int_emod_eq] at hsx hsy ⊢
        omega
  have horbit : ∀ a : Fin 4 → ℤ, (∀ i : Fin 4, a i % 2 = 1) →
      let pt : (Fin 4 → Bool) → Vec 4 := fun σ i => (signBool (σ i) * (a i : ℝ)) / 2
      Function.Injective pt ∧
      (Finset.univ.filter (fun σ : Fin 4 → Bool =>
        (∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 0)).card = 8 ∧
      (Finset.univ.filter (fun σ : Fin 4 → Bool =>
        (∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 2)).card = 8 ∧
      (∀ σ : Fin 4 → Bool,
        ((∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 0 ↔ pt σ ∈ d4GlueCoset 2) ∧
        ((∑ i : Fin 4, (if σ i then -(a i) else a i)).emod 4 = 2 ↔ pt σ ∈ d4GlueCoset 3)) := by
    intro a ha pt
    have hinj : Function.Injective pt := by
      intro σ₁ σ₂ heq
      funext i
      have hi := congrFun heq i
      simp only [pt] at hi
      have hane : (a i : ℝ) ≠ 0 := by
        have : a i ≠ 0 := by have := ha i; omega
        exact_mod_cast this
      have hseq : signBool (σ₁ i) = signBool (σ₂ i) := by
        have hmul : signBool (σ₁ i) * (a i : ℝ) = signBool (σ₂ i) * (a i : ℝ) := by linarith
        exact mul_right_cancel₀ hane hmul
      cases h1 : σ₁ i <;> cases h2 : σ₂ i <;> simp [signBool, h1, h2] at hseq ⊢
      · linarith
      · linarith
    let ssum : (Fin 4 → Bool) → ℤ := fun σ => ∑ i : Fin 4, (if σ i then -(a i) else a i)
    let flip0 : (Fin 4 → Bool) → (Fin 4 → Bool) := fun σ i => if i = 0 then !(σ 0) else σ i
    have hflip_invol : ∀ σ, flip0 (flip0 σ) = σ := by
      intro σ; funext i; by_cases h : i = 0 <;> simp [flip0, h]
    have hssum_even : ∀ σ, ssum σ % 2 = 0 := by
      intro σ
      simp only [ssum, Fin.sum_univ_four]
      have h0 := ha 0; have h1 := ha 1; have h2 := ha 2; have h3 := ha 3
      cases σ 0 <;> cases σ 1 <;> cases σ 2 <;> cases σ 3 <;> simp <;> omega
    have hflip_mod : ∀ σ, (ssum σ % 4 = 0 ↔ ssum (flip0 σ) % 4 = 2) := by
      intro σ
      have hdiff : ssum (flip0 σ) - ssum σ = if σ 0 then 2 * a 0 else -(2 * a 0) := by
        simp only [ssum, Fin.sum_univ_four, flip0]
        have h10 : (1 : Fin 4) ≠ 0 := by decide
        have h20 : (2 : Fin 4) ≠ 0 := by decide
        have h30 : (3 : Fin 4) ≠ 0 := by decide
        simp only [ite_true, h10, h20, h30, ite_false]
        cases σ 0 <;> simp <;> ring
      have h0 := ha 0
      cases hσ0 : σ 0 <;> simp only [hσ0, ite_true, Bool.false_eq_true, ite_false] at hdiff <;> omega
    let S0 := Finset.univ.filter (fun σ : Fin 4 → Bool => (ssum σ).emod 4 = 0)
    let S2 := Finset.univ.filter (fun σ : Fin 4 → Bool => (ssum σ).emod 4 = 2)
    have hcard_eq : S0.card = S2.card := by
      refine Finset.card_bij (fun σ _ => flip0 σ) ?_ ?_ ?_
      · intro σ hσ
        simp only [S0, S2, Finset.mem_filter, Finset.mem_univ, true_and, int_emod_eq] at hσ ⊢
        exact (hflip_mod σ).mp hσ
      · intro σ₁ _ σ₂ _ heq
        have := congrArg flip0 heq
        rwa [hflip_invol, hflip_invol] at this
      · intro τ hτ
        refine ⟨flip0 τ, ?_, hflip_invol τ⟩
        simp only [S0, S2, Finset.mem_filter, Finset.mem_univ, true_and, int_emod_eq] at hτ ⊢
        rw [hflip_mod (flip0 τ), hflip_invol]
        exact hτ
    have hdisj02 : Disjoint S0 S2 := by
      rw [Finset.disjoint_filter]
      intro σ _ h0 h2; rw [h0] at h2; norm_num at h2
    have hunion02 : S0 ∪ S2 = Finset.univ := by
      ext σ
      simp only [S0, S2, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and,
        iff_true, int_emod_eq]
      have := hssum_even σ; omega
    have hsum16 : S0.card + S2.card = 16 := by
      rw [← Finset.card_union_of_disjoint hdisj02, hunion02]
      decide
    have hS0 : S0.card = 8 := by omega
    have hS2 : S2.card = 8 := by omega
    have hmem_glue : ∀ σ : Fin 4 → Bool,
        ((ssum σ).emod 4 = 0 ↔ pt σ ∈ d4GlueCoset 2) ∧
        ((ssum σ).emod 4 = 2 ↔ pt σ ∈ d4GlueCoset 3) := by
      intro σ
      let w : Fin 4 → ℤ := fun i => if σ i then -(a i) else a i
      have hpt_w : ∀ i : Fin 4, pt σ i = (w i : ℝ) / 2 := by
        intro i; simp only [pt, w, signBool]; cases σ i <;> simp
      have hw_odd : ∀ i : Fin 4, (w i).emod 2 = 1 := by
        intro i; simp only [w, int_emod_eq]; have := ha i; cases σ i <;> simp <;> omega
      constructor
      · constructor
        · intro h0
          exact ⟨w, hpt_w, fun i => by simpa using hw_odd i, by simpa [ssum, w] using h0⟩
        · rintro ⟨w', hw', _, hs'⟩
          have hweq : w' = w := by
            funext i
            have h : (w' i : ℝ) / 2 = (w i : ℝ) / 2 := by rw [← hw' i, hpt_w i]
            have h' : (w' i : ℝ) = (w i : ℝ) := by linarith
            exact_mod_cast h'
          subst hweq; simpa [ssum, w] using hs'
      · constructor
        · intro h2
          exact ⟨w, hpt_w, fun i => by simpa using hw_odd i, by simpa [ssum, w] using h2⟩
        · rintro ⟨w', hw', _, hs'⟩
          have hweq : w' = w := by
            funext i
            have h : (w' i : ℝ) / 2 = (w i : ℝ) / 2 := by rw [← hw' i, hpt_w i]
            have h' : (w' i : ℝ) = (w i : ℝ) := by linarith
            exact_mod_cast h'
          subst hweq; simpa [ssum, w] using hs'
    exact ⟨hinj, hS0, hS2, hmem_glue⟩
  have hconcat44_inj : ∀ x₁ y₁ x₂ y₂ : Vec 4, concat44 x₁ y₁ = concat44 x₂ y₂ → x₁ = x₂ ∧ y₁ = y₂ := by
    intro x₁ y₁ x₂ y₂ heq
    constructor
    · funext i
      have hi := congrFun heq ⟨i.val, by omega⟩
      simp only [concat44, i.isLt, dite_true, Fin.eta] at hi
      exact hi
    · funext i
      have hi := congrFun heq ⟨i.val + 4, by omega⟩
      have hnot : ¬ (i.val + 4 < 4) := by omega
      simp only [concat44, hnot, dite_false] at hi
      have heta : (⟨i.val + 4 - 4, by omega⟩ : Fin 4) = i :=
        Fin.ext (Nat.add_sub_cancel i.val 4)
      rw [heta] at hi
      exact hi
  have hconcat16_inj : Function.Injective (fun q : (Vec 4 × Vec 4) × (Vec 4 × Vec 4) =>
      (concat44 q.1.1 q.1.2, concat44 q.2.1 q.2.2)) := by
    rintro ⟨⟨a₁, b₁⟩, ⟨c₁, d₁⟩⟩ ⟨⟨a₂, b₂⟩, ⟨c₂, d₂⟩⟩ heq
    have h1 := congrArg Prod.fst heq
    have h2 := congrArg Prod.snd heq
    rcases hconcat44_inj a₁ b₁ a₂ b₂ h1 with ⟨rfl, rfl⟩
    rcases hconcat44_inj c₁ d₁ c₂ d₂ h2 with ⟨rfl, rfl⟩
    rfl
  have hembed : ∀ [DecidableEq (Vec 4)] (Shell : Fin 4 → Fin 8 → Finset (Vec 4)),
      (∀ c : Fin 4, ∀ i : Fin 8, ∀ v ∈ Shell c i, v ∈ d4GlueCoset c) →
      (∀ c : Fin 4, ∀ i₁ i₂ : Fin 8, i₁ ≠ i₂ → Disjoint (Shell c i₁) (Shell c i₂)) →
      (∀ c₁ c₂ : Fin 4, ∀ i₁ i₂ : Fin 8,
        (c₁, i₁) ≠ (c₂, i₂) → Disjoint (Shell c₁ i₁) (Shell c₂ i₂)) ∧
      (∀ u : Fin 9, ∀ p ∈ hidmSuperShell Shell u, IsE8 (concat44 p.1 p.2)) ∧
      (∀ q ∈ hidmCodebook16 Shell,
        IsE8 (concat44 q.1.1 q.1.2) ∧ IsE8 (concat44 q.2.1 q.2.2)) := by
    intro _ Shell hsub hwithin
    have hcross : ∀ c₁ c₂ : Fin 4, ∀ i₁ i₂ : Fin 8,
        (c₁, i₁) ≠ (c₂, i₂) → Disjoint (Shell c₁ i₁) (Shell c₂ i₂) := by
      intro c₁ c₂ i₁ i₂ hne
      by_cases hc : c₁ = c₂
      · subst hc
        exact hwithin c₁ i₁ i₂ (fun hi => hne (by rw [hi]))
      · exact Finset.disjoint_left.mpr (fun v hv₁ hv₂ =>
          hc (hglue_disj c₁ c₂ v (hsub c₁ i₁ v hv₁) (hsub c₂ i₂ v hv₂)))
    have hsuper_e8 : ∀ u : Fin 9, ∀ p ∈ hidmSuperShell Shell u, IsE8 (concat44 p.1 p.2) := by
      intro u p hp
      simp only [hidmSuperShell, Finset.mem_biUnion, List.mem_toFinset, Finset.mem_product] at hp
      rcases hp with ⟨t, ht, hp1, hp2⟩
      have hu := WeylBISECert.checkIndexed_getElem _ 0 WeylBISECert.hidmL1Schedule
        WeylBISECert.hidmL1_all_ok u.val (by rw [WeylBISECert.hidmL1Schedule_len]; exact u.isLt)
      simp only [zero_add, WeylBISECert.hidmCheckL1Super, Bool.and_eq_true, decide_eq_true_eq,
        List.all_eq_true] at hu
      have htb := hu.1.2 t ht
      have hc : t.1 < 4 := htb.1.1.1
      have hi1 : t.2.1 < 8 := htb.1.1.2
      have hi2 : t.2.2 < 8 := htb.1.2
      simp only [hidmShellAt, hc, hi1, hi2, dite_true] at hp1 hp2
      exact (hglue_iff p.1 p.2).mpr
        ⟨⟨t.1, hc⟩, hsub ⟨t.1, hc⟩ ⟨t.2.1, hi1⟩ p.1 hp1, hsub ⟨t.1, hc⟩ ⟨t.2.2, hi2⟩ p.2 hp2⟩
    have hcb_e8 : ∀ q ∈ hidmCodebook16 Shell,
        IsE8 (concat44 q.1.1 q.1.2) ∧ IsE8 (concat44 q.2.1 q.2.2) := by
      intro q hq
      simp only [hidmCodebook16, Finset.mem_biUnion, List.mem_toFinset] at hq
      rcases hq with ⟨p, _, hqp⟩
      by_cases hu : p.1 < 9
      · by_cases hv : p.2 < 9
        · simp only [hu, hv, dite_true, Finset.mem_product] at hqp
          exact ⟨hsuper_e8 ⟨p.1, hu⟩ q.1 hqp.1, hsuper_e8 ⟨p.2, hv⟩ q.2 hqp.2⟩
        · simp [hu, hv] at hqp
      · simp [hu] at hqp
    exact ⟨hcross, hsuper_e8, hcb_e8⟩
  have hShell_sub : ∀ c : Fin 4, ∀ i : Fin 8, ∀ v ∈ hidmWitnessShell c i, v ∈ d4GlueCoset c := by
    intro c i v hv
    simp only [hidmWitnessShell, Finset.mem_map, Function.Embedding.coeFn_mk] at hv
    rcases hv with ⟨k, _, rfl⟩
    exact gluePt_mem c k
  have hShell_within : ∀ c : Fin 4, ∀ i₁ i₂ : Fin 8,
      i₁ ≠ i₂ → Disjoint (hidmWitnessShell c i₁) (hidmWitnessShell c i₂) := by
    intro c i₁ i₂ hne
    rw [Finset.disjoint_left]
    intro v hv₁ hv₂
    simp only [hidmWitnessShell, Finset.mem_map, Finset.mem_Ico, Function.Embedding.coeFn_mk] at hv₁ hv₂
    rcases hv₁ with ⟨k₁, hk₁, rfl⟩
    rcases hv₂ with ⟨k₂, hk₂, hkeq⟩
    have hke : k₂ = k₁ := gluePt_inj c hkeq
    subst hke
    fin_cases i₁ <;> fin_cases i₂ <;> simp at hne <;>
      simp [hidmOff, WeylBISECert.hidmShSize] at hk₁ hk₂ <;> omega
  have hShell_card : ∀ c : Fin 4, ∀ i : Fin 8,
      (hidmWitnessShell c i).card = WeylBISECert.hidmShSize i.val := by
    intro c i
    simp only [hidmWitnessShell, Finset.card_map, Nat.card_Ico]
    omega
  have hShell_disj : ∀ c₁ c₂ : Fin 4, ∀ i₁ i₂ : Fin 8,
      (c₁, i₁) ≠ (c₂, i₂) → Disjoint (hidmWitnessShell c₁ i₁) (hidmWitnessShell c₂ i₂) :=
    (@hembed (Classical.decEq (Vec 4)) hidmWitnessShell hShell_sub hShell_within).1
  have hShell_cb_e8 : ∀ (inst : DecidableEq (Vec 4)),
      ∀ q ∈ @hidmCodebook16 (Vec 4) inst hidmWitnessShell,
        IsE8 (concat44 q.1.1 q.1.2) ∧ IsE8 (concat44 q.2.1 q.2.2) :=
    fun inst => (@hembed inst hidmWitnessShell hShell_sub hShell_within).2.2
  have hS := hidm_e8_map_witness hidmWitnessShell hShell_disj hShell_card hconcat16_inj hShell_cb_e8
  exact ⟨hglue_disj, hglue_iff, horbit, hconcat16_inj, hembed,
    ⟨hidmWitnessShell, hShell_sub, hShell_disj, hShell_card, hS⟩⟩
